"""Shared lane map (src/pokezero/set_lanes.py): where each set-list version's sets sit among a species' belief lanes.

Independent oracles, none computed by the module under test:
- hand-written lanes for a small example, worked out on paper from the rules in the module docstring;
- today's default set source and K1 prior, from the builders every current consumer calls (not set_versions and not
  set_lanes): the default version's rows in today's order and which of them the default version weights;
- the December head's recorded enumeration file, read as plain JSON;
- set descriptions computed by this file's own ``description`` (species, sorted move ids, ability, item), never by the
  module's;
- an earlier census of the real generator (a separate tool): per species, the default version's row count and the number
  of distinct level-free sets in the union of the default and December generators. Under the rules, a species' lane
  count is the larger of the two.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace as NS
import unittest

from pokezero import set_lanes as L

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / 'tests' / 'fixtures' / 'set_versions' / 'enumeration-24c80eef.json'
ROOT = os.environ.get('POKEZERO_SHOWDOWN_ROOT')

# The earlier census (oracle): per species max(default rows, |default-generated ∪ December-generated| without level),
# as sha256 of the sorted [species, lanes] list in compact JSON, and its total and largest entries.
CENSUS_DEFAULT_ROWS_SHA256 = '6595eefb259149ac3ae1da8127d0324dd8eb75d9e640d677552885426f117ca4'
CENSUS_TWO_VERSION_LANES_SHA256 = 'fb4087dc20ca05b125127fabb9bbb11e37df9d1f6adefdbf1d90cfe36f6de0d0'
CENSUS_TWO_VERSION_TOTAL = 1731
CENSUS_TWO_VERSION_LARGEST = (44, 'swalot')
DEFAULT_ROWS = 1682
DECEMBER = '24c80eef'


def ident(value) -> str:
    return re.sub('[^a-z0-9]', '', str(value).lower())


def description(species, moves, ability, item) -> tuple:
    """This file's own level-free set description (the oracle's, not the module's)."""
    return (ident(species), tuple(sorted(ident(m) for m in moves)), ident(ability), ident(item))


def module_key_as_description(key: str) -> tuple:
    species, moves, ability, item = json.loads(key)
    return (species, tuple(moves), ability, item)


def listed(species, level, moves, ability='pressure', item='leftovers'):
    return NS(species=species, level=level, moves=tuple(moves), ability=ability, item=item)


def anchor_list(sets, prior, name='anchor'):
    return NS(version=NS(name=name, origin='port'), sets=sets, prior=prior)


def other_list(name, sets):
    return NS(version=NS(name=name, origin='enumeration'), sets=sets, prior=None)


def widths_sha256(widths) -> str:
    return hashlib.sha256(json.dumps(sorted(widths.items()), separators=(',', ':')).encode()).hexdigest()


class Builds:
    def build(self, *lists):
        """A refusal of valid inputs is a failed assertion, not an error."""
        try:
            return L.build_lane_map(*lists)
        except L.LaneMapError as error:
            self.fail(f'the builder refused valid set lists: {error}')


# The worked example. Default rows of species x (level 80), with the default version's weight:
#   0 A weighted   1 B zero (another version lists B)   2 C weighted (no other version lists C)
#   3 D zero       4 A again, zero (a repeat)            5 E zero
# v2 lists A and B at level 82, then F, G. v3 lists H, F, I, J at level 80.
# Idle default lanes: 3, 4, 5 (zero weight, set listed by no other version or a repeat). New sets in version order then
# list order: F->3, G->4, H->5, I->6 (appended), J->7. A and B keep lanes 0 and 1; C keeps lane 2.
MOVES = {name: ('tackle', move) for name, move in zip('ABCDEFGHIJ', ('growl', 'leer', 'swift', 'bite', 'ember', 'surf',
                                                                       'roar', 'haze', 'mist', 'rest'))}


def example():
    rows = tuple(listed('x', 80, MOVES[n]) for n in 'ABCDAE')
    anchor = anchor_list({'x': rows}, {'x': (Fraction(1, 2), Fraction(0), Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0))})
    v2 = other_list('v2', {'x': tuple(listed('x', 82, MOVES[n]) for n in 'ABFG')})
    v3 = other_list('v3', {'x': tuple(listed('x', 80, MOVES[n]) for n in 'HFIJ')})
    return anchor, v2, v3


class LaneRuleTests(Builds, unittest.TestCase):
    """The rules on a worked example and on hand-built lists, each against values written out by hand."""

    def test_worked_example_lanes_by_set(self):
        m = self.build(*example())
        x = m.species['x']
        self.assertEqual(m.versions, ('anchor', 'v2', 'v3'))
        self.assertEqual([module_key_as_description(k) for k in x.keys],
                         [description('x', MOVES[n], 'pressure', 'leftovers') for n in 'ABCFGHIJ'])
        self.assertEqual(x.lanes, ((0, 1, 2, 3, 4, 5), (0, 1, 3, 4), (5, 3, 6, 7)))
        self.assertEqual(x.reused, (3, 4, 5))
        self.assertEqual(x.width, 8)
        self.assertEqual(m.listed('v3', 'x'), (None, None, None, 1, None, 0, 2, 3))
        self.assertEqual(m.lane('v2', 'x', 2), 3)

    def test_level_is_not_part_of_a_lanes_set(self):
        m = self.build(*example())
        # v2's A and B differ from the default rows only in level (82 against 80): they sit on the default lanes 0 and 1.
        self.assertEqual(m.lanes('v2', 'x')[:2], (0, 1))
        self.assertEqual(m.species['x'].width, 8)

    def test_a_lane_the_default_version_weights_is_never_reused(self):
        m = self.build(*example())
        x = m.species['x']
        self.assertNotIn(2, x.reused)
        self.assertEqual(module_key_as_description(x.keys[2]), description('x', MOVES['C'], 'pressure', 'leftovers'))
        self.assertNotIn(2, m.lanes('v2', 'x') + m.lanes('v3', 'x'))

    def test_a_zero_weight_row_another_version_lists_keeps_its_lane(self):
        m = self.build(*example())
        self.assertNotIn(1, m.species['x'].reused)
        self.assertEqual(module_key_as_description(m.species['x'].keys[1]), description('x', MOVES['B'], 'pressure', 'leftovers'))
        self.assertEqual(m.lane('v2', 'x', 1), 1)

    def test_idle_lanes_are_taken_lowest_first_then_lanes_are_appended(self):
        m = self.build(*example())
        self.assertEqual(m.lanes('v2', 'x')[2:], (3, 4))
        self.assertEqual(m.lanes('v3', 'x'), (5, 3, 6, 7))

    def test_a_species_only_other_versions_list(self):
        anchor, v2, _ = example()
        v4 = other_list('v4', {'y': (listed('y', 70, ('surf',)), listed('y', 70, ('haze',)))})
        m = self.build(anchor, v2, v4)
        self.assertEqual(m.lanes('anchor', 'y'), ())
        self.assertEqual(m.lanes('v2', 'y'), ())
        self.assertEqual(m.lanes('v4', 'y'), (0, 1))
        self.assertEqual(m.species['y'].width, 2)

    def test_two_sets_of_one_version_that_differ_only_in_level_refuse(self):
        anchor, v2, _ = example()
        bad = other_list('v4', {'x': (listed('x', 80, MOVES['F']), listed('x', 81, MOVES['F']))})
        with self.assertRaises(Exception) as caught:
            L.build_lane_map(anchor, v2, bad)
        self.assertIn('two listed sets of x differ only in level', str(caught.exception))

    def test_a_record_with_two_sets_of_one_version_on_one_lane_refuses(self):
        with self.assertRaises(Exception) as caught:
            L.SpeciesLanes(('a', 'b'), ((0, 1), (1, 1)), ())
        self.assertIn('two sets of one version on one lane', str(caught.exception))

    def test_more_than_64_lanes_refuse(self):
        rows = tuple(listed('x', 80, ('tackle', f'hiddenpower{i:02d}')) for i in range(64))
        anchor = anchor_list({'x': rows}, {'x': (Fraction(1, 64),) * 64})
        extra = other_list('v2', {'x': (listed('x', 80, ('surf',)),)})
        with self.assertRaises(Exception) as caught:
            L.build_lane_map(anchor, extra)
        self.assertIn('a species uses 1..64 lanes, not 65', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            L.SpeciesLanes(tuple(str(i) for i in range(65)), (tuple(range(65)),), ())
        self.assertIn('a species uses 1..64 lanes, not 65', str(caught.exception))

    def test_exactly_64_lanes_build_and_idle_lanes_keep_a_full_species_within_64(self):
        rows = tuple(listed('x', 80, ('tackle', f'hiddenpower{i:02d}')) for i in range(63))
        anchor = anchor_list({'x': rows}, {'x': (Fraction(1, 63),) * 63})
        m = self.build(anchor, other_list('v2', {'x': (listed('x', 80, ('surf',)),)}))
        self.assertEqual(m.species['x'].width, 64)
        self.assertEqual(m.lanes('v2', 'x'), (63,))
        rows = tuple(listed('x', 80, ('tackle', f'hiddenpower{i:02d}')) for i in range(64))
        anchor = anchor_list({'x': rows}, {'x': (Fraction(1, 63),) * 63 + (Fraction(0),)})
        m = self.build(anchor, other_list('v2', {'x': (listed('x', 80, ('surf',)),)}))
        self.assertEqual(m.species['x'].width, 64)
        self.assertEqual(m.lanes('v2', 'x'), (63,))
        self.assertEqual(m.species['x'].reused, (63,))

    def test_a_record_whose_anchor_lanes_are_not_its_rows_in_order_refuses(self):
        with self.assertRaises(Exception) as caught:
            L.SpeciesLanes(('a', 'b'), ((1, 0),), ())
        self.assertIn('the anchor version\'s lanes are not its rows in order', str(caught.exception))

    def test_malformed_inputs_refuse(self):
        anchor, v2, v3 = example()
        cases = (
            (lambda: L.build_lane_map(NS(version=NS(name='anchor', origin='enumeration'), sets=anchor.sets, prior=anchor.prior), v2),
             'the anchor is the default version built by the rule port'),
            (lambda: L.build_lane_map(anchor, v2, other_list('v2', v3.sets)), 'a version appears once in a lane map'),
            (lambda: L.build_lane_map(anchor_list(anchor.sets, {'x': (Fraction(1),)}), v2), 'one prior weight per listed set'),
            (lambda: L.build_lane_map(anchor).lanes('v9', 'x'), 'not in the lane map'),
        )
        for build, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(Exception) as caught:
                    build()
                self.assertIn(message, str(caught.exception))

    def test_the_default_version_alone_is_the_identity(self):
        anchor, _, _ = example()
        m = self.build(anchor)
        self.assertEqual(m.species['x'].lanes, ((0, 1, 2, 3, 4, 5),))
        self.assertEqual([module_key_as_description(k) for k in m.species['x'].keys],
                         [description('x', MOVES[n], 'pressure', 'leftovers') for n in 'ABCDAE'])
        self.assertEqual(m.species['x'].reused, ())


class PlainPathTests(unittest.TestCase):
    def test_no_existing_module_imports_the_lane_map(self):
        """The plain path cannot reach the new module: no other source file imports it (import statements, parsed)."""
        import ast
        found = []
        for folder in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / folder).rglob('*.py')):
                if path.name == 'set_lanes.py':
                    continue
                tree = ast.parse(path.read_text(encoding='utf-8', errors='replace'))
                for node in ast.walk(tree):
                    names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                             [node.module or ''] + [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else [])
                    if any('set_lanes' in name for name in names):
                        found.append(str(path.relative_to(REPO)))
        self.assertEqual(found, [])


@unittest.skipUnless(ROOT, 'needs a built Showdown checkout at the default pin (POKEZERO_SHOWDOWN_ROOT)')
class RealListTests(Builds, unittest.TestCase):
    """The default version alone, and the default version with the December head, against today's rows and the census."""

    @classmethod
    def setUpClass(cls):
        from pokezero import search_tables as ST
        from pokezero import set_versions as V
        from pokezero.generator_weights import load_generator_weights
        from pokezero.randbat import Gen3RandbatSource
        from pokezero.set_posterior_tables import k1_prior
        cls.cache = tempfile.TemporaryDirectory()
        # The oracle: today's rows and weights, by today's builders.
        source = Gen3RandbatSource.from_showdown_root(ROOT, cache_dir=cls.cache.name, use_cache=False)
        prior = k1_prior(source, table=load_generator_weights(source))
        cls.rows = {k: [description(k, v.moves, v.ability, v.item) for v in u.variants] for k, u in source.universes.items()}
        cls.weighted = {k: [p > 0 for p in prior[k]] for k in source.universes}
        payload = json.loads(FIXTURE.read_text())
        cls.december = {k: [description(k, moves, ability, item) for _level, moves, ability, item in row['sets']]
                        for k, row in payload['species'].items()}
        cls.december_levels = {k: [s[0] for s in row['sets']] for k, row in payload['species'].items()}
        cls.default_level = {k: u.level for k, u in source.universes.items()}
        # The inputs: the set lists, built by the registry module.
        contexts = ST.pack_payload('sets-24c80eef', 'p1_contexts')
        contexts.pop('sha256', None)
        entry = V.enumeration_version(2, DECEMBER, FIXTURE, contexts)
        registry = V.SetVersionRegistry((V.APRIL, entry))
        cls.lists = (V.build_set_list(registry, 1, showdown_root=ROOT, cache_dir=Path(cls.cache.name) / 'registry'),
                     V.build_set_list(registry, 2, enumeration=FIXTURE, contexts=contexts))

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def canonical_lane(self, species, key):
        """The oracle's lane for a set the default rows describe: the first weighted row with it, else the first row."""
        rows, weighted = self.rows[species], self.weighted[species]
        hits = [i for i, row in enumerate(rows) if row == key]
        return next((i for i in hits if weighted[i]), hits[0]) if hits else None

    def test_the_default_version_alone_is_the_identity_by_set(self):
        m = self.build(self.lists[0])
        self.assertEqual(list(m.species), list(self.rows))
        compared = 0
        for name, rows in self.rows.items():
            lanes = m.species[name]
            self.assertEqual(m.lanes(m.versions[0], name), tuple(range(len(rows))), name)
            self.assertEqual([module_key_as_description(k) for k in lanes.keys], rows, name)
            self.assertEqual(lanes.reused, (), name)
            compared += len(rows)
        self.assertEqual((len(self.rows), compared), (220, DEFAULT_ROWS))
        self.assertEqual(widths_sha256(m.widths()), CENSUS_DEFAULT_ROWS_SHA256)

    def test_with_december_the_default_rows_keep_their_lanes_by_set(self):
        m = self.build(*self.lists)
        compared = 0
        for name, rows in self.rows.items():
            lanes = m.species[name]
            self.assertEqual(m.lanes(m.versions[0], name), tuple(range(len(rows))), name)
            for i, row in enumerate(rows):
                if i in lanes.reused:
                    self.assertFalse(self.weighted[name][i], (name, i))
                else:
                    self.assertEqual(module_key_as_description(lanes.keys[i]), row, (name, i))
                compared += 1
        self.assertEqual(compared, DEFAULT_ROWS)

    def test_each_december_set_lands_on_its_own_lane_by_set(self):
        m = self.build(*self.lists)
        self.assertEqual(m.versions[1], DECEMBER)
        placed = shared = new = 0
        for name, sets in self.december.items():
            lanes, keys = m.lanes(DECEMBER, name), m.species[name].keys
            self.assertEqual(len(lanes), len(sets), name)
            self.assertEqual(len(set(lanes)), len(lanes), name)
            rows, weighted = self.rows[name], self.weighted[name]
            listed_by_december = set(sets)
            for j, key in enumerate(sets):
                lane = lanes[j]
                self.assertEqual(module_key_as_description(keys[lane]), key, (name, j))
                expected = self.canonical_lane(name, key)
                if expected is not None:
                    self.assertEqual(lane, expected, (name, j))
                    shared += 1
                elif lane < len(rows):   # a reused default lane: zero weight; its row is a repeat or not a December set
                    self.assertFalse(weighted[lane], (name, j))
                    self.assertTrue(rows[lane] not in listed_by_december or self.canonical_lane(name, rows[lane]) != lane,
                                    (name, j))
                    self.assertIn(lane, m.species[name].reused, (name, j))
                    new += 1
                else:
                    new += 1
                placed += 1
        self.assertEqual(placed, 1178)
        self.assertGreater(shared, 0)
        self.assertGreater(new, 0)

    def test_reuse_never_moves_a_row_the_default_version_weights(self):
        m = self.build(*self.lists)
        for name, rows in self.rows.items():
            on = dict(zip(m.lanes(DECEMBER, name), self.december[name]))
            for i, row in enumerate(rows):
                if self.weighted[name][i]:
                    self.assertNotIn(i, m.species[name].reused, (name, i))
                    self.assertEqual(module_key_as_description(m.species[name].keys[i]), row, (name, i))
                    if i in on:
                        self.assertEqual(on[i], row, (name, i))

    def test_sets_that_changed_only_level_keep_their_default_lane(self):
        m = self.build(*self.lists)
        moved = 0
        for name, sets in self.december.items():
            for j, key in enumerate(sets):
                if self.december_levels[name][j] != self.default_level[name] and self.canonical_lane(name, key) is not None:
                    self.assertEqual(m.lane(DECEMBER, name, j), self.canonical_lane(name, key), (name, j))
                    moved += 1
        self.assertGreater(moved, 0)

    def test_lane_counts_match_the_census(self):
        m = self.build(*self.lists)
        widths = m.widths()
        for name, rows in self.rows.items():   # the rule's count, from the oracle lists
            union = {r for r, w in zip(rows, self.weighted[name]) if w} | set(self.december[name])
            self.assertEqual(widths[name], max(len(rows), len(union)), name)
        self.assertEqual(sum(widths.values()), CENSUS_TWO_VERSION_TOTAL)
        self.assertEqual(max((w, n) for n, w in widths.items()), CENSUS_TWO_VERSION_LARGEST)
        self.assertEqual(widths_sha256(widths), CENSUS_TWO_VERSION_LANES_SHA256)
        self.assertLessEqual(max(widths.values()), 64)


if __name__ == '__main__':
    unittest.main()
