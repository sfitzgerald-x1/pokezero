"""The table byte-identity gate's nightly subset: the comparator, its profiles and the command line; the full-gate rule;
and the encoder-only check over a stored fixture of recorded decision states.

tests/test_table_gate_full.py replays whole games through the public engine step, which a hosted runner cannot compile;
it also writes and checks this fixture (tests/fixtures/table_gate/states.npz): the engine states and public tracker
carries of eight recorded games at a few steps. Here the fixture is encoded without the engine step, so the tables
covered are the ones the encoder, the calculator and the actor read (the belief fold's tables are covered by the full
gate only). Bundle A comes from the unchanged production preparation (gpu_engine/table_gate_world.py).

Without a Showdown checkout (ComparatorTests, CommandLineTests, RuleTests):
- one flipped byte in every field the 'complete' profile admits is found in its channel, counted once and located;
  0.0 against -0.0 is a difference; a comparison of nothing is never identical;
- the command line's compare refuses, through main(), absent arrays, a missing channel or field, a row count that
  differs from the state count, duplicate or malformed decision coordinates, zero states and headers that do not name
  the same states and actor parameters;
- the full-gate rule classifies every belief-table field (a new or unclassified field fails closed, a contradicted
  classification is refused); the PATH rule's static closure follows nested, relative and submodule imports, holds
  src/pokezero/belief.py (Pressure's import-time constant) and exempts exactly the listed files; the cross-check refuses
  a traced file outside the closure, a run or imported exemption and an unlisted or unused data file; the VALUE rule
  requires the full gate for a differing fold-read or unclassified leaf; the leaf manifest agrees with the rule.

With the pinned Showdown checkout (TablesProfileTests, leg 1): this tree's compiled tables built twice, each in its own
interpreter, are identical leaf for leaf and match the manifest; one changed byte, a dtype changed with the same bytes,
a scalar against a one-element vector and a changed K1 padding row are each caught; a leaf removed on one side, a
fold-read or calculator field omitted on both sides, six leaves, zero-byte leaves and a zero-length species axis are
each refused; the dump's shapes equal the production tables' own (an independent oracle); and Pressure's never-pressured
set changed in a copy of the tree makes leg 1 find public_foe_targeted differing and the VALUE rule fire.

With the pinned Showdown checkout (TableGateTests):
- the fixture is the pinned games, and its measured coverage is the one the documentation states;
- independent oracles: the production encoder, calculator and actor called directly on the stored states equal the
  gate's rows byte for byte, and the encoder rows' digest equals the one pinned when the fixture was written;
- the determinism control (bundle A against an independently compiled bundle that shares no array with it) is 0
  differing bytes in every channel;
- the gate can fail: one K1 prior lane, one species pool-mask bit, one calculator class-table entry and one category
  vocabulary row, each changed in bundle B only, each give differing bytes in the channel that reads it;
- the full-gate rule agrees with the measured reads: the fields the traced initialisation and encoder read, and every
  file they and the table and game build touch is in the static closure (the measurement cross-checks the closure).
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from _showdown_root import requires_showdown
from gpu_engine import table_gate as G
from gpu_engine import table_gate_rule as rule
from gpu_engine.table_gate_world import World, _emit

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / 'fixtures' / 'table_gate' / 'states.npz'
# sha256 of bundle A's encoder outputs on the fixture (table_gate.digest) on CPU, recorded once from the committed fixture.
PINNED_OBSERVATION_SHA256 = 'fb3934a832439b7f4c046614e219d13695c866710622f6ac6a929f6d8dfac6fc'
# What the fixture's states contain (table_gate_world.coverage), as docs/table_gate.md states it.
# The committed leaf manifest's version and its leaves per family (gpu_engine/table_gate_manifest.json).
MANIFEST_VERSION = 1
MANIFEST_COUNTS = {'binding': 1, 'calculator': 129, 'observation': 175}
PINNED_COVERAGE = {'abilities': 46, 'abilities_shown': 2, 'decision_states': 124, 'evidence': {'ability_shown': 29, 'belief_conflicts': 0, 'belief_pin': 0, 'damage_dealt': 44, 'damage_taken': 50, 'excluded_abilities': 0, 'excluded_items': 35, 'item_removed': 4, 'item_shown': 49, 'law_conflict': 0, 'law_evidence': 64, 'law_stay_move': 55, 'move_revealed': 55, 'nonproc_item': 11, 'port_known': 0, 'visible_pin': 0}, 'features': {'charge': 0, 'encore': 0, 'fainted': 35, 'hp_at_most_half': 40, 'hp_at_most_quarter': 19, 'hp_at_most_third': 28, 'hp_below_max': 51, 'recharge': 0, 'spikes': 4, 'status': 22, 'substitute': 0, 'transformed': 0, 'weather': 0, 'wish': 1}, 'items': 8, 'items_shown': 3, 'moves': 76, 'moves_revealed': 52, 'source_species': 79, 'source_species_total': 220, 'species': 79, 'stored_rows': 64, 'weather_values': [0]}


# ------------------------------------------------------------------------------------------------ synthetic encodings

def _groups():
    return dict(observation=G.OBSERVATION_SCHEMA, calc=G.CALC_SCHEMA, outputs=G.OUTPUT_SCHEMA)


def _channel(group, name):
    if group == 'calc':
        return 'calc_features'
    if group == 'outputs':
        return name
    return next(c for c, fields in G.CHANNELS.items() if name in fields)


def synthetic(n=3, seed=0):
    """An encoding of n decision states that the 'complete' profile admits, with arbitrary contents."""
    rng = np.random.default_rng(seed)
    groups = {}
    for group, schema in _groups().items():
        groups[group] = {}
        for name, (dtype, trailing) in schema.items():
            dtype = np.dtype(dtype)
            shape = (n,) + tuple(trailing)
            if dtype.kind == 'b':
                value = rng.integers(0, 2, shape).astype(bool)
            elif dtype.kind == 'f':
                value = rng.standard_normal(shape).astype(dtype)
            else:
                value = rng.integers(0, 50, shape).astype(dtype)
            groups[group][name] = value
    steps = np.arange(n, dtype=np.int32)
    return G.Encoded(np.zeros(n, np.int32), steps, np.zeros(n, np.int32), groups['observation'], groups['calc'],
                     groups['outputs'], dict(belief_tokens_known=0), dict(kind='fixture', states_from='s' * 64, params='p' * 64))


def copy(e, **changes):
    out = G.Encoded(e.game.copy(), e.step.copy(), e.seat.copy(), {k: v.copy() for k, v in e.observation.items()},
                    None if e.calc is None else {k: v.copy() for k, v in e.calc.items()},
                    None if e.outputs is None else {k: v.copy() for k, v in e.outputs.items()}, dict(e.census), dict(e.header))
    for k, v in changes.items():
        setattr(out, k, v)
    return out


class ComparatorTests(unittest.TestCase):
    """table_gate.compare on synthetic encodings (no engine, no tables)."""

    def test_every_field_one_flipped_byte_is_found_counted_and_located(self):
        a = synthetic(n=3)
        fields = 0
        for group, schema in _groups().items():
            for name in schema:
                b = copy(a)
                value = getattr(b, group)[name]
                element = tuple(s // 2 for s in value.shape[1:])
                position = (2,) + element
                flat = np.ascontiguousarray(value)
                view = flat.view(np.uint8).reshape(flat.shape + (flat.dtype.itemsize,))
                view[position + (flat.dtype.itemsize - 1,)] ^= 1
                getattr(b, group)[name] = flat
                report = G.compare(a, b, profile='complete')
                channel = _channel(group, name)
                self.assertEqual(report.differing_bytes, 1, name)
                self.assertEqual(report.channels[channel]['differing_bytes'], 1, name)
                self.assertEqual(report.channels[channel]['differing_states'], 1, name)
                for other, c in report.channels.items():
                    if other != channel:
                        self.assertEqual(c['differing_bytes'], 0, (name, other))
                self.assertEqual(len(report.differences), 1, name)
                first = report.differences[0]
                self.assertEqual((first['channel'], first['field'], first['state']), (channel, name, 2))
                self.assertEqual(first['position'], list(element), name)
                self.assertFalse(report.identical, name)
                fields += 1
        self.assertEqual(fields, len(G.OBSERVATION_SCHEMA) + len(G.CALC_SCHEMA) + len(G.OUTPUT_SCHEMA))
        self.assertEqual(fields, 29)

    def test_negative_zero_is_a_difference(self):
        a = synthetic(n=2)
        a.observation['numeric_features'][1, 3, 7] = np.float32(0.0)
        b = copy(a)
        b.observation['numeric_features'][1, 3, 7] = np.float32(-0.0)
        self.assertTrue(np.array_equal(a.observation['numeric_features'], b.observation['numeric_features']))
        report = G.compare(a, b, profile='complete')
        self.assertEqual(report.channels['numeric_features']['differing_bytes'], 1)
        self.assertEqual(report.differences[0]['position'], [3, 7])
        self.assertFalse(report.identical)

    def test_identical_needs_a_measurement(self):
        a = synthetic(n=2)
        self.assertTrue(G.compare(a, copy(a), profile='complete').identical)
        self.assertFalse(G.Report(0, {}, [], {}).identical)
        self.assertFalse(G.Report(3, dict(x=dict(bytes=0, differing_bytes=0, differing_states=0)), [], {}).identical)

    def test_encoder_only_profile_takes_the_observation_alone(self):
        a = synthetic(n=2)
        with self.assertRaises(Exception) as caught:
            G.compare(a, copy(a), profile='encoder-only')
        self.assertIn('the profile takes no calculator channel', str(caught.exception))
        bare = copy(a, calc=None, outputs=None)
        report = G.compare(bare, copy(bare), profile='encoder-only')
        self.assertEqual(set(report.channels), set(G.CHANNELS))
        self.assertTrue(report.identical)

    def test_profiles_cover_the_whole_encoder_output(self):
        """The observation schema is every field of engine_device_observation.Observation except error_counts (a
        per-call diagnostic count, not a model input); a new encoder output fails here until a profile names it."""
        tree = ast.parse((ROOT / 'gpu_engine' / 'engine_device_observation.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Observation')
        fields = {s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)}
        self.assertEqual(set(G.OBSERVATION_SCHEMA), fields - {'error_counts'})
        self.assertEqual(set(G.OBSERVATION_SCHEMA), {f for fields in G.CHANNELS.values() for f in fields})
        self.assertEqual(set(G.OUTPUT_SCHEMA), set(G.OUTPUT_FIELDS))
        self.assertEqual(len(G.CALC_SCHEMA), 18)


# ------------------------------------------------------------------------------------------------ the command line

class CommandLineTests(unittest.TestCase):
    """``python -m gpu_engine.table_gate_world compare`` through main(), on files written as the command writes them."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.k = 0

    def write(self, encoded=None, *, raw=None):
        self.k += 1
        path = Path(self.folder.name) / f'{self.k}.npz'
        if raw is not None:
            with open(path, 'wb') as stream:
                np.savez_compressed(stream, **raw)
        else:
            G.save_encoded(path, encoded)
        return str(path)

    def compare(self, a, b):
        from gpu_engine.table_gate_world import main
        return main(['compare', self.write(a), self.write(b)])

    def refused(self, a, b, message):
        with self.assertRaises(Exception) as caught:
            self.compare(a, b)
        self.assertIn(message, str(caught.exception))

    def test_compare_measures_valid_encodings(self):
        a = synthetic(n=3)
        self.assertEqual(self.compare(a, copy(a)), 0)
        b = copy(a)
        b.outputs['value'][1] += 1
        self.assertEqual(self.compare(a, b), 1)
        from gpu_engine.table_gate_world import _entry
        empty = copy(a, game=a.game[:0], step=a.step[:0], seat=a.seat[:0])
        self.assertEqual(_entry(['compare', self.write(empty), self.write(empty)]), 2)

    def test_refuses_absent_arrays(self):
        a = synthetic(n=3)
        bare = copy(a, observation={}, calc=None, outputs=None)
        self.refused(bare, copy(bare), 'the observation channel is missing')

    def test_refuses_a_missing_channel_or_field(self):
        a = synthetic(n=3)
        for group, name, message in (('observation', 'move_targets', 'missing observation field(s): move_targets'),
                                     ('observation', 'legal_action_mask', 'missing observation field(s): legal_action_mask'),
                                     ('calc', "['theirs']", "missing calculator field(s): ['theirs']"),
                                     ('outputs', 'value_logits', 'missing actor output field(s): value_logits')):
            b = copy(a)
            del getattr(b, group)[name]
            self.refused(b, copy(b), message)
        self.refused(copy(a, calc=None), copy(a, calc=None), 'the calculator channel is missing')
        self.refused(copy(a, outputs=None), copy(a, outputs=None), 'the actor output channel is missing')
        self.refused(copy(a, calc=None, outputs=None), copy(a, calc=None, outputs=None), 'the calculator channel is missing')

    def test_refuses_a_row_count_other_than_the_state_count(self):
        a = synthetic(n=3)
        one = copy(a)
        one.observation = {k: v[:1] for k, v in a.observation.items()}
        self.refused(one, copy(one), 'has 1 rows for 3 states')
        short = copy(a)
        short.calc["['mon']"] = short.calc["['mon']"][:2]
        self.refused(short, copy(short), "calculator field ['mon'] has 2 rows for 3 states")
        wrong = copy(a)
        wrong.observation['numeric_features'] = wrong.observation['numeric_features'][:, :, :100]
        self.refused(wrong, copy(wrong), 'the profile requires float32[29, 132]')

    def test_refuses_duplicate_or_malformed_coordinates(self):
        a = synthetic(n=3)
        duplicate = copy(a, step=np.asarray([0, 1, 1], np.int32))
        self.refused(duplicate, copy(duplicate), 'duplicate or out-of-order decision coordinates')
        unordered = copy(a, step=np.asarray([2, 1, 0], np.int32))
        self.refused(unordered, copy(unordered), 'duplicate or out-of-order decision coordinates')
        seat = copy(a, seat=np.asarray([0, 2, 0], np.int32))
        self.refused(seat, copy(seat), 'malformed decision coordinates')
        floating = copy(a, game=np.zeros(3, np.float32))
        self.refused(floating, copy(floating), 'malformed decision coordinates')
        lengths = copy(a, seat=np.zeros(2, np.int32))
        self.refused(lengths, copy(lengths), 'malformed decision coordinates')
        raw = dict(game=a.game, step=a.step)
        with self.assertRaises(Exception) as caught:
            from gpu_engine.table_gate_world import main
            main(['compare', self.write(raw=raw), self.write(raw=raw)])
        self.assertIn('no decision coordinates', str(caught.exception))
        other = copy(a, step=np.asarray([0, 1, 3], np.int32))
        self.refused(a, other, 'not of the same decision states')

    def test_refuses_zero_states(self):
        a = synthetic(n=3)
        empty = copy(a, game=a.game[:0], step=a.step[:0], seat=a.seat[:0])
        empty.observation = {k: v[:0] for k, v in a.observation.items()}
        empty.calc = {k: v[:0] for k, v in a.calc.items()}
        empty.outputs = {k: v[:0] for k, v in a.outputs.items()}
        self.refused(empty, copy(empty), 'zero decision states')

    def test_refuses_headers_that_do_not_name_the_same_states_and_actor(self):
        a = synthetic(n=3)
        self.refused(a, copy(a, header=dict(a.header, params='q' * 64)), 'not the same states and actor parameters')
        self.refused(a, copy(a, header=dict(a.header, states_from='t' * 64)), 'not the same states and actor parameters')
        self.refused(copy(a, header={}), copy(a, header={}), 'the header does not name its kind')


# ------------------------------------------------------------------------------------------------ the full-gate rule

class RuleTests(unittest.TestCase):
    """The full-gate rule's classification, read from the source (AST), its two rules and its refusals."""

    def admitted(self, check, *args, **kwargs):
        try:
            check(*args, **kwargs)
        except rule.Refused as refusal:
            self.fail(str(refusal))

    @classmethod
    def closure(cls):
        if not hasattr(cls, '_closure'):
            cls._closure = rule.static_closure()
        return cls._closure

    def test_every_belief_table_field_is_classified(self):
        schema = rule.schema_fields()
        self.assertEqual(len(schema), 41)
        self.admitted(rule.check_fields, schema, rule.BELIEF_FIELDS)
        self.admitted(rule.check_closure, self.closure())
        print('TABLE_GATE ' + json.dumps(dict(case='rule:counts', closure=len(self.closure()), **rule.counts()), sort_keys=True),
              file=sys.stderr, flush=True)

    def test_a_new_field_fails_closed(self):
        schema = rule.schema_fields() + ('new_lane_table',)
        with self.assertRaises(Exception) as caught:
            rule.check_fields(schema, rule.BELIEF_FIELDS)
        self.assertIn('unclassified belief-table field(s): new_lane_table', str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'schema.py'
            path.write_text('class Tables:\n    first: object\n    # second: object (a comment is not a field)\n'
                            '    third: object = None\n')
            self.assertEqual(rule.schema_fields(folder, 'schema.py'), ('first', 'third'))

    def test_a_removed_classification_fails_closed(self):
        classes = {k: v for k, v in rule.BELIEF_FIELDS.items() if k != 'source_move_evidence'}
        with self.assertRaises(Exception) as caught:
            rule.check_fields(rule.schema_fields(), classes)
        self.assertIn('unclassified belief-table field(s): source_move_evidence', str(caught.exception))

    def test_a_contradicted_classification_is_refused(self):
        schema = rule.schema_fields()
        fold = {f for f, (c, _) in rule.BELIEF_FIELDS.items() if c == rule.FOLD}
        encoder = {f for f, (c, _) in rule.BELIEF_FIELDS.items() if c == rule.ENCODER_ONLY}
        self.admitted(rule.check_fields, schema, rule.BELIEF_FIELDS, fold_reads=fold, encoder_reads=encoder | fold)
        classes = dict(rule.BELIEF_FIELDS, source_move_evidence=(rule.ENCODER_ONLY, ''))
        with self.assertRaises(Exception) as caught:
            rule.check_fields(schema, classes, fold_reads=fold, encoder_reads=encoder)
        self.assertIn('source_move_evidence: classified encoder-only, measured fold-read', str(caught.exception))

    def test_the_closure_follows_nested_relative_and_submodule_imports(self):
        """A synthetic tree: imports nested in a function, relative imports one and two levels up, 'from P import name'
        resolving to the submodule P.name, parent packages; a comment, a string and an unimported file add nothing."""
        files = {
            'gpu_engine/__init__.py': '',
            'gpu_engine/entry.py': ('import numpy\nfrom .sub import deep\n# import gpu_engine.commented\n'
                                    'TEXT = "import gpu_engine.in_string"\n'
                                    'def later():\n    if True:\n        from . import nested\n    return nested\n'),
            'gpu_engine/nested.py': 'from pokezero.belief_like import NEVER\n',
            'gpu_engine/sub/__init__.py': '',
            'gpu_engine/sub/deep.py': 'from .. import parent_rel\nfrom ..pkg2 import thing\n',
            'gpu_engine/parent_rel.py': '',
            'gpu_engine/pkg2/__init__.py': '',
            'gpu_engine/pkg2/thing.py': 'class C:\n    def m(self):\n        import gpu_engine.method_nested\n',
            'gpu_engine/method_nested.py': '',
            'gpu_engine/commented.py': '', 'gpu_engine/in_string.py': '', 'gpu_engine/outside.py': '',
            'src/pokezero/__init__.py': '',
            'src/pokezero/belief_like.py': 'NEVER = frozenset({"protect"})\n',
        }
        with tempfile.TemporaryDirectory() as folder:
            for path, text in files.items():
                (Path(folder) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(folder) / path).write_text(text)
            closure = rule.static_closure(('gpu_engine/entry.py',), tree=rule._Tree(folder))
        self.assertEqual(set(closure), {
            'gpu_engine/entry.py', 'gpu_engine/__init__.py', 'gpu_engine/sub/__init__.py', 'gpu_engine/sub/deep.py',
            'gpu_engine/nested.py', 'gpu_engine/parent_rel.py', 'gpu_engine/pkg2/__init__.py', 'gpu_engine/pkg2/thing.py',
            'gpu_engine/method_nested.py', 'src/pokezero/__init__.py', 'src/pokezero/belief_like.py'})
        self.assertEqual(rule.chain(closure, 'src/pokezero/belief_like.py'),
                         ['gpu_engine/entry.py', 'gpu_engine/nested.py', 'src/pokezero/belief_like.py'])
        self.assertEqual(rule.chain(closure, 'gpu_engine/method_nested.py'),
                         ['gpu_engine/entry.py', 'gpu_engine/sub/deep.py', 'gpu_engine/pkg2/thing.py',
                          'gpu_engine/method_nested.py'])

    def test_the_pressure_constant_needs_the_full_gate_by_path(self):
        """(b) on the case the measured rule missed: src/pokezero/belief.py binds _NEVER_PRESSURED_POOL_MOVES at import
        time and gpu_engine/public_moves.py turns it into the fold-read field public_foe_targeted; a measured trace does
        not see an import-time constant, the static closure does."""
        closure = self.closure()
        self.assertEqual(rule.BELIEF_FIELDS['public_foe_targeted'][0], rule.FOLD)
        for path in ('src/pokezero/belief.py', 'gpu_engine/public_moves.py'):
            self.assertIn(path, closure)
            self.assertIn(rule.chain(closure, path)[0], rule.CLOSURE_ENTRIES)
        required = rule.path_rule(['src/pokezero/belief.py', 'README.md', 'tests/test_table_gate.py'], [closure])
        self.assertEqual(sorted(required), ['src/pokezero/belief.py'])
        self.assertIn('static import closure', required['src/pokezero/belief.py'])
        self.assertEqual(rule.full_gate_required(['src/pokezero/belief.py'], closures=[closure]), ['src/pokezero/belief.py'])

    def test_path_rule_is_the_closure_less_exact_exemptions(self):
        closure = self.closure()
        self.assertGreater(len(rule.CLOSURE_EXEMPT), 0)
        required = rule.path_rule(sorted(closure), [closure])
        self.assertEqual(set(required), set(closure) - set(rule.CLOSURE_EXEMPT))
        self.assertEqual(rule.path_rule(sorted(rule.CLOSURE_EXEMPT), [closure]), {})
        # Exact paths only: every unexempted closure file beside an exemption, in its folder, still requires the gate.
        for exempt in rule.CLOSURE_EXEMPT:
            folder = exempt.rpartition('/')[0]
            siblings = [p for p in closure if p.rpartition('/')[0] == folder and p not in rule.CLOSURE_EXEMPT]
            self.assertTrue(siblings, exempt)
            self.assertEqual(sorted(rule.path_rule(siblings, [closure])), sorted(siblings), exempt)
        self.assertEqual(sorted(rule.path_rule(list(rule.BUILD_DATA), [closure])), sorted(rule.BUILD_DATA))
        # A file only one revision's closure holds (deleted or added by the change) is still required.
        self.assertEqual(sorted(rule.path_rule(['gpu_engine/gone.py'], [{'gpu_engine/gone.py': None}, closure])),
                         ['gpu_engine/gone.py'])
        self.assertEqual(rule.path_rule(['gpu_engine/table_gate.py', 'docs/table_gate.md'], [closure]), {})

    def test_the_cross_check_refuses_what_the_closure_misses(self):
        closure = self.closure()
        inside = 'gpu_engine/engine_device_law.py'
        self.admitted(rule.check_closure, closure, traced={inside, 'gpu_engine/table_gate_world.py'},
                      imported={inside}, opened=set(rule.BUILD_DATA))
        cases = [
            (dict(traced={'gpu_engine/not_in_the_closure.py'}), 'gpu_engine/not_in_the_closure.py: a measured run executes it'),
            (dict(traced={next(iter(rule.CLOSURE_EXEMPT))}), 'exempt, but a measured run executes it'),
            (dict(imported={next(iter(rule.CLOSURE_EXEMPT))}), 'exempt, but a measured run imports it'),
            (dict(opened=set(rule.BUILD_DATA) | {'src/pokezero/data/new_table.json'}),
             'src/pokezero/data/new_table.json: the build opens or runs it, but it is not listed'),
            (dict(opened=set(list(rule.BUILD_DATA)[1:])), 'listed as build data, but the build neither opens nor runs it'),
            (dict(exempt=dict(rule.CLOSURE_EXEMPT, **{'gpu_engine/not_in_the_closure.py': 'x'})), 'a stale exemption'),
            (dict(exempt=dict(rule.CLOSURE_EXEMPT, **{inside: ' '})), 'an exemption needs a reason'),
            (dict(exempt=dict(rule.CLOSURE_EXEMPT, **{rule.CLOSURE_ENTRIES[0]: 'x'})), 'an entry of the closure cannot be exempt'),
        ]
        for kwargs, message in cases:
            with self.assertRaises(rule.Refused, msg=message) as caught:
                rule.check_closure(closure, **kwargs)
            self.assertIn(message, str(caught.exception))

    def test_the_build_measurement_counts_only_files_opened(self):
        """An attempt to open a missing file or a folder (as the import system does with a path entry that is not a
        folder, e.g. a missing directory on PYTHONPATH) is not build data; a data file read is."""
        data = 'src/pokezero/data/gen3_generator_weights.json'
        with rule.watch_build() as seen:
            for attempt in (ROOT / 'gpu_engine' / 'no_such_table.json', ROOT / 'tests', ROOT / 'no_such_folder'):
                try:
                    open(attempt, 'rb').close()
                except OSError:
                    pass
            (ROOT / data).read_bytes()
        self.assertEqual(rule.build_data(seen), {data})

    def test_the_value_rule_requires_the_full_gate_for_fold_read_and_unclassified_leaves(self):
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        report = dict(differing=[dict(family='observation', path='.belief.public_foe_targeted'),
                                 dict(family='observation', path='.belief.law_strike.gap'),
                                 dict(family='observation', path='.belief.law_logp'),
                                 dict(family='calculator', path='c.mv_bp'),
                                 dict(family='observation', path='.belief.a_new_field'),
                                 dict(family='novel', path='.x')])
        self.assertEqual(sorted(rule.value_rule(report, manifest)),
                         ['novel:.x', 'observation:.belief.a_new_field', 'observation:.belief.law_strike.gap',
                          'observation:.belief.public_foe_targeted'])
        self.assertEqual(rule.value_rule(dict(differing=report['differing'][2:4]), manifest), {})

    def test_the_manifest_is_versioned_and_classified_by_the_rule(self):
        from gpu_engine import table_gate_tables as tt
        manifest = tt.load_manifest()
        self.assertEqual(manifest['version'], MANIFEST_VERSION)
        self.assertEqual(manifest['counts'], MANIFEST_COUNTS)
        self.assertEqual({f: len(g) for f, g in manifest['leaves'].items()}, MANIFEST_COUNTS)
        for family, leaves in manifest['leaves'].items():
            for path, entry in leaves.items():
                self.assertEqual(entry['class'], rule.leaf_class(family, path), (family, path))
        fold = {p for p, e in manifest['leaves']['observation'].items() if e['class'] == rule.FOLD}
        self.assertIn('.belief.public_foe_targeted', fold)
        self.assertEqual({p.split('.')[2] for p in fold},
                         {f for f, (c, _) in rule.BELIEF_FIELDS.items() if c == rule.FOLD} - {'posterior'})
        self.assertEqual(manifest['leaves']['observation']['.belief.law']['rank'], 0)
        self.assertEqual(manifest['species_axis']['rows'], 221)


# ------------------------------------------------------------------------------------------------ leg 1: the tables profile

@requires_showdown('the tables are compiled from the pinned generator\'s source')
class TablesProfileTests(unittest.TestCase):
    """The 'tables' profile (gpu_engine/table_gate_tables.py): this tree's compiled tables built twice, each in its own
    interpreter, are identical leaf for leaf; and one byte, one removed leaf, a dtype with the same bytes and a K1
    padding row are each caught."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import table_gate_tables as tt
        from pokezero.local_showdown import default_showdown_root
        cls.tt = tt
        cls.folder = tempfile.TemporaryDirectory()
        root = cls.root = str(default_showdown_root())
        for name in ('a', 'b'):
            tt.dump_tree(ROOT, Path(cls.folder.name) / f'{name}.npz', showdown_root=root)
        (cls.a, cls.meta), (cls.b, _) = (tt.load(Path(cls.folder.name) / f'{n}.npz') for n in ('a', 'b'))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def copy(self):
        return {family: {k: v.copy() for k, v in group.items()} for family, group in self.b.items()}

    def test_two_interpreters_build_identical_tables(self):
        report = self.tt.compare(self.a, self.b)
        print('TABLE_GATE ' + json.dumps(dict(case='tables:self', families=report['families'], k1=report['k1'],
                                              leaves=report['leaves']), sort_keys=True), file=sys.stderr, flush=True)
        self.assertTrue(report['identical'])
        self.assertEqual(report['differing_leaves'], 0)
        self.assertEqual({f: s['leaves'] for f, s in report['families'].items()}, MANIFEST_COUNTS)
        self.assertEqual(report['manifest_version'], MANIFEST_VERSION)
        self.assertEqual(report['k1']['rows'], 221)
        self.assertGreaterEqual(report['k1']['leaves'], 5)
        self.assertEqual(report['value_rule'], {})

    def test_one_byte_in_one_leaf_is_found(self):
        b = self.copy()
        leaf = b['calculator']['k.def_max_hp']
        flat = leaf.reshape(-1).view(np.uint8)
        flat[flat.size // 2] ^= 1
        report = self.tt.compare(self.a, b)
        self.assertFalse(report['identical'])
        self.assertEqual(report['differing_leaves'], 1)
        self.assertEqual(report['families']['calculator']['differing_bytes'], 1)
        self.assertEqual(report['k1']['differing_leaves'], 1)
        self.assertEqual((report['differences'][0]['path'], report['differences'][0]['kinds']), ('k.def_max_hp', ['bytes']))

    def test_one_leaf_removed_is_refused(self):
        b = self.copy()
        del b['observation']['.belief.species_types']
        with self.assertRaises(Exception) as caught:
            self.tt.compare(self.a, b)
        self.assertIn("head: the leaves are not the manifest's", str(caught.exception))
        self.assertIn('observation: 1 manifest leaves missing (.belief.species_types)', str(caught.exception))
        with self.assertRaises(Exception) as caught:
            self.tt.compare(b, self.a)
        self.assertIn("base: the leaves are not the manifest's", str(caught.exception))

    def test_a_dtype_changed_with_the_same_bytes_is_found(self):
        b = self.copy()
        leaf = b['observation']['.belief.law_logp']
        self.assertEqual(leaf.dtype, np.int32)
        b['observation']['.belief.law_logp'] = leaf.view(np.uint32)
        self.assertEqual(b['observation']['.belief.law_logp'].tobytes(), self.a['observation']['.belief.law_logp'].tobytes())
        kinds, differing, _, _ = self.tt.compare_leaf(self.a['observation']['.belief.law_logp'], b['observation']['.belief.law_logp'])
        self.assertEqual((kinds, differing), (['dtype'], 0))
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(self.a, b)
        self.assertIn('.belief.law_logp is uint32 of rank 2 [221, 64], the manifest says int32', str(caught.exception))

    def test_a_padding_row_changed_is_found(self):
        b = self.copy()
        leaf = b['observation']['.belief.law_p1']
        self.assertEqual(leaf.shape[0], 221)
        leaf[0, 5] += np.float32(1)
        report = self.tt.compare(self.a, b)
        self.assertFalse(report['identical'])
        self.assertEqual(report['k1']['differing_leaves'], 1)
        self.assertEqual(report['differences'][0]['entry'], [0, 5])

    def test_a_scalar_against_a_one_element_vector_differs(self):
        """The rank is compared on the original leaves: shape () against (1,) with the same bytes is a shape difference
        (compare_leaf), and a dump whose rank-0 leaf became a vector is refused by the manifest on that side."""
        law = self.a['observation']['.belief.law']
        self.assertEqual(law.shape, ())
        vector = law.reshape(1)
        self.assertEqual(vector.tobytes(), law.tobytes())
        kinds, _, _, _ = self.tt.compare_leaf(law, vector)
        self.assertEqual(kinds, ['shape'])
        b = self.copy()
        b['observation']['.belief.law'] = vector
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(self.a, b)
        self.assertIn('.belief.law is int32 of rank 1', str(caught.exception))

    def test_the_dump_keeps_the_production_shapes(self):
        """Independent oracle: the production tables built in this process (build_production) and read on device, leaf
        by leaf (jax's own paths, shapes and dtypes, without the dump's host copy), equal the dump's paths, shapes and
        dtypes, and the manifest's ranks and dtypes."""
        import jax
        with tempfile.TemporaryDirectory() as folder:
            prepared, calc, catalog = self.tt.build_production(self.root, folder)
        oracle = dict(observation={jax.tree_util.keystr(p): (tuple(x.shape), str(x.dtype))
                                   for p, x in jax.tree_util.tree_leaves_with_path(prepared.observation_tables)},
                      calculator={k: (tuple(v.shape), str(v.dtype)) for k, v in calc.items()},
                      binding={'.binding': (tuple(catalog.binding.shape), str(catalog.binding.dtype))})
        dumped = {f: {k: (v.shape, str(v.dtype)) for k, v in g.items()} for f, g in self.a.items()}
        self.assertEqual(dumped, oracle)
        manifest = self.tt.load_manifest()
        listed = {f: {k: (e['rank'], e['dtype']) for k, e in g.items()} for f, g in manifest['leaves'].items()}
        self.assertEqual({f: {k: (len(s), d) for k, (s, d) in g.items()} for f, g in oracle.items()}, listed)
        self.assertGreater(sum(1 for g in oracle.values() for s, _ in g.values() if s == ()), 0)

    def test_symmetric_omission_of_a_fold_read_field_is_refused(self):
        a, b = self.copy(), self.copy()
        for side in (a, b):
            del side['observation']['.belief.public_foe_targeted']
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(a, b)
        self.assertIn('manifest leaves missing (.belief.public_foe_targeted)', str(caught.exception))

    def test_symmetric_omission_of_a_calculator_field_is_refused(self):
        a, b = self.copy(), self.copy()
        for side in (a, b):
            del side['calculator']['c.mv_bp']
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(a, b)
        self.assertIn('calculator: 1 manifest leaves missing (c.mv_bp)', str(caught.exception))

    def test_six_leaves_on_both_sides_are_refused(self):
        keep = ('.belief.law_valid', '.belief.law_logp', '.belief.law_p1', '.belief.law_count')
        a = dict(observation={k: v for k, v in self.a['observation'].items() if k in keep},
                 calculator={'k.def_max_hp': self.a['calculator']['k.def_max_hp']}, binding=dict(self.a['binding']))
        self.assertEqual(sum(len(g) for g in a.values()), 6)
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(a, {f: dict(g) for f, g in a.items()})
        self.assertIn('manifest leaves missing', str(caught.exception))

    def test_zero_byte_and_zero_length_species_axes_are_refused(self):
        zero = {f: {k: (v[:0] if v.ndim else v) for k, v in g.items()} for f, g in self.copy().items()}
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(zero, {f: dict(g) for f, g in zero.items()})
        self.assertIn('empty required leaves', str(caught.exception))
        rows = self.a['observation']['.belief.law_count'].shape[0]
        padding = {f: {k: (v[:1] if v.ndim and v.shape[0] == rows else v) for k, v in g.items()} for f, g in self.copy().items()}
        with self.assertRaises(self.tt.Refused) as caught:
            self.tt.compare(padding, {f: dict(g) for f, g in padding.items()})
        self.assertIn('zero-length species axis', str(caught.exception))

    def test_the_pressure_constant_needs_the_full_gate_by_value(self):
        """(a) on the case the measured rule missed: Protect removed from src/pokezero/belief.py's never-pressured set
        (bound at import time) in a copy of this tree; leg 1 finds the fold-read leaf public_foe_targeted differing,
        and the VALUE rule requires the full gate. (b), the PATH rule, flags the same file (RuleTests)."""
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            tree = Path(folder) / 'tree'
            for part in ('src', 'gpu_engine'):
                shutil.copytree(ROOT / part, tree / part, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            belief = tree / 'src' / 'pokezero' / 'belief.py'
            text = belief.read_text()
            old = '"moonlight", "morningsun", "protect", "recover",'
            self.assertEqual(text.count(old), 1)
            belief.write_text(text.replace(old, '"moonlight", "morningsun", "recover",'))
            self.tt.dump_tree(tree, Path(folder) / 'pressure.npz', showdown_root=self.root)
            changed, _ = self.tt.load(Path(folder) / 'pressure.npz')
        report = self.tt.compare(self.a, changed)
        self.assertFalse(report['identical'])
        differing = {(d['family'], d['path']) for d in report['differing']}
        self.assertIn(('observation', '.belief.public_foe_targeted'), differing)
        self.assertIn('observation:.belief.public_foe_targeted', report['value_rule'])
        print('TABLE_GATE ' + json.dumps(dict(case='rule:pressure_value', differing=sorted(map(list, differing)),
                                              value_rule=sorted(report['value_rule'])), sort_keys=True), file=sys.stderr, flush=True)
        self.assertIn('src/pokezero/belief.py', rule.path_rule(['src/pokezero/belief.py'], [rule.static_closure()]))

    def test_vacuous_comparisons_are_refused(self):
        empty = dict(self.copy(), calculator={})
        with self.assertRaises(Exception) as caught:
            self.tt.compare(self.a, empty)
        self.assertIn('calculator: 129 manifest leaves missing', str(caught.exception))
        short = self.copy()
        short['observation']['.belief.law_count'] = short['observation']['.belief.law_count'][:-1]
        with self.assertRaises(Exception) as caught:
            self.tt.compare(self.a, short)
        self.assertIn('disagree on their row count', str(caught.exception))
        path = Path(self.folder.name) / 'tampered.npz'
        arrays = {f'{f}/{k}': v for f, g in self.a.items() for k, v in g.items() if k != '.binding'}
        np.savez(path, meta=np.frombuffer(json.dumps(dict(counts={f: len(g) for f, g in self.a.items()})).encode(), np.uint8),
                 **arrays)
        with self.assertRaises(Exception) as caught:
            self.tt.load(path)
        self.assertIn('disagree with the dump', str(caught.exception))


# ------------------------------------------------------------------------------------------------ the stored fixture

@requires_showdown('the fixture is bound to the pinned generator\'s teams and tables')
class TableGateTests(World, unittest.TestCase):
    _cache = {}

    @classmethod
    def setUpClass(cls):
        cls.build()
        cls.snap, cls.stored_identity = cls.gate.load_snapshot(FIXTURE, *cls.templates())

    @classmethod
    def tearDownClass(cls):
        cls.cleanup()

    @classmethod
    def encoded(cls, name, bundle, *, full):
        key = ('encoded', name, full)
        if key not in cls._cache:
            options = dict(params=cls.params(), config=cls.config()) if full else {}
            cls._cache[key] = cls.gate.encode_snapshot(cls.snap, cls.engine_tables, bundle, **options)
        return cls._cache[key]

    @classmethod
    def bundle_b(cls):
        if 'bundle_b' not in cls._cache:
            cls._cache['bundle_b'] = cls.independent_bundle()
        return cls._cache['bundle_b']

    def gate_against_a(self, name, bundle_b, *, full):
        a = self.encoded('a', self.full_bundle_a() if full else self.bundle_a, full=full)
        b = self.gate.encode_snapshot(self.snap, self.engine_tables, bundle_b,
                                      **(dict(params=self.params(), config=self.config()) if full else {}))
        report = self.gate.compare(a, b, profile='complete' if full else 'encoder-only')
        _emit('fixture:' + name, report)
        return report

    # ------------------------------------------------------------------------------------------- the rule, measured

    def test_full_gate_rule_matches_the_measured_reads(self):
        """The measurements cross-check the rule; they do not decide it. Trace the engine step's initialisation and the
        encoder with the belief tables wrapped (attribute reads) and labelled (jaxpr data flow): the fields read must
        agree with the field classification. Every file the traces find and every Python file the table and game build
        runs must be in the static closure (or be the gate's own); every data file or script the build opens or runs
        must be listed build data, and every listed one opened; no exempt file is run or imported. The engine step
        itself is traced in tests/test_table_gate_full.py (minutes and several GB)."""
        measured = self.measure_reads(self.snap.states[1], self.snap.publics[1], step=False)
        built = self.measure_build()
        closure = rule.static_closure()
        traced = (measured['step_files'] | measured['encoder_files']
                  | {p for p in built['build'] | built['calculator'] if p.endswith('.py')})
        print('TABLE_GATE ' + json.dumps(dict(case='rule:measured', fold_at_initialisation=sorted(measured['fold']),
                                              encoder=sorted(measured['encoder']), seconds=measured['seconds'],
                                              closure=len(closure), traced=len(traced), imported=len(built['imported']),
                                              opened=sorted(built['opened'])), sort_keys=True),
              file=sys.stderr, flush=True)
        self.assertEqual(measured['state_outputs_on_tables'], dict(init=0))
        try:
            rule.check_fields(rule.schema_fields(), rule.BELIEF_FIELDS, fold_reads=measured['fold'],
                              encoder_reads=measured['encoder'], fold_complete=False)
            rule.check_closure(closure, traced=traced, imported=built['imported'], opened=built['opened'])
        except rule.Refused as refusal:
            self.fail(str(refusal))

    def test_mutation_table_sites_are_unique(self):
        from gpu_engine import table_gate_mutations as mutations
        for m in mutations.MUTATIONS:
            for edit in mutations.edits(m):
                self.assertGreater(mutations.site_line(edit), 0)
            for test in m['tests']:
                name, cls, method = test.rsplit('.', 2)
                owner = getattr(importlib.import_module(name), cls, None)
                self.assertTrue(callable(getattr(owner, method, None)), test)
            self.assertTrue(set(m['expect']) <= set(m['tests']))

    # ------------------------------------------------------------------------------------------- the fixture

    def test_fixture_is_the_pinned_games(self):
        from gpu_engine.table_gate_world import coverage
        self.assertEqual(self.mismatches(self.stored_identity), [])
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:header', metadata_equal=self.stored_identity['metadata_sha256']
                                              == self.identity()['metadata_sha256'], header=self.stored_identity),
                                         sort_keys=True), file=sys.stderr, flush=True)
        self.assertEqual(self.stored_identity['provenance']['tables']['observation_tables_sha256'],
                         self.gate._digest(self.bundle_a.observation))
        encoded = self.encoded('a', self.bundle_a, full=False)
        self.assertGreaterEqual(encoded.states, 60)
        rows = {hashlib.sha256(encoded.observation['numeric_features'][n].tobytes()
                               + encoded.observation['categorical_ids'][n].tobytes()).hexdigest() for n in range(encoded.states)}
        self.assertGreaterEqual(len(rows), int(0.9 * encoded.states))
        self.assertGreater(encoded.census['belief_tokens_known'], 0)
        measured = coverage(self.snap, self)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:coverage', **measured), sort_keys=True), file=sys.stderr, flush=True)
        self.assertEqual(measured, PINNED_COVERAGE)

    def test_oracles_direct_encoder_calculator_actor_and_pinned_digest(self):
        """The production encoder, calculator (v5_model.calc_features) and actor (v5_model.forward) called directly on
        the stored states, compiled here and not through the gate's programs, equal the gate's rows byte for byte; the
        calculator and actor run on every decision state in the gate's 16-row batches."""
        import jax
        import jax.numpy as j
        from pokezero import v5_calc_model as cm
        from gpu_engine import benchmark_device_selfplay as sampling, engine_device_observation as encoder
        from gpu_engine import engine_device_trackers as trackers, transition, v5_model
        tables, table = self.prepared.observation_tables, self.engine_tables

        @jax.jit
        def observe(state, public):
            b = state.hp.shape[0]
            masks = transition.action_mask(state, table)
            return sampling.request_seats(state), [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,
                                                                  observer_sides=j.full(b, s, j.int32),
                                                                  legal_action_mask=masks[:, s]) for s in range(2)]
        encoded = self.encoded('a', self.full_bundle_a(), full=True)
        fields = tuple(G.OBSERVATION_SCHEMA)
        seen = {f: [] for f in fields}
        for state, public in zip(self.snap.states, self.snap.publics):
            asked, views = observe(jax.tree.map(j.asarray, state), jax.tree.map(j.asarray, public))
            for row, seat in np.argwhere(np.asarray(asked)):
                for f in fields:
                    seen[f].append(np.asarray(getattr(views[seat], f))[row])
        mine = {f: np.stack(v) for f, v in seen.items()}
        for f in fields:
            self.assertEqual(mine[f].tobytes(), np.ascontiguousarray(encoded.observation[f]).tobytes(), f)
        found = self.gate.digest(self.encoded('a', self.bundle_a, full=False))
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:digest', observation_sha256=found)), file=sys.stderr, flush=True)
        self.assertEqual(found, PINNED_OBSERVATION_SHA256)
        # The calculator and the actor, from the oracle's own rows.
        config, calc = self.config(), self.full_bundle_a().calc
        params = dict(self.params(), **{cm.TABLE_PREFIX + k: v for k, v in calc.items()})
        features_of = jax.jit(lambda p, x: v5_model.calc_features(p, x, config))
        forward = jax.jit(lambda p, x: v5_model.forward(p, x, config, compute_dtype='bfloat16'))
        n, rows = len(mine['numeric_features']), 16
        compared = 0
        for start in range(0, n, rows):
            index = np.arange(start, start + rows)
            index = np.where(index < n, index, start)
            keep = min(rows, n - start)
            inputs = dict(numeric_features=j.asarray(mine['numeric_features'][index][:, None]),
                          categorical_ids=j.asarray(mine['categorical_ids'][index][:, None]),
                          token_type_ids=j.asarray(mine['token_type_ids'][index][:, None]),
                          attention_mask=j.asarray(mine['attention_mask'][index][:, None]),
                          history_mask=j.ones((rows, 1), bool))
            try:
                features = features_of(params, inputs)
                output = forward(params, inputs)
            except Exception as error:   # noqa: BLE001 - the oracle must produce a result; anything else fails it
                self.fail(f'the production calculator or actor raised: {error!r}')
            flat = {jax.tree_util.keystr(k): np.asarray(v)[:keep] for k, v in jax.tree_util.tree_leaves_with_path(features)}
            self.assertEqual(set(flat), set(encoded.calc))
            for k, v in flat.items():
                self.assertEqual(v.tobytes(), np.ascontiguousarray(encoded.calc[k][start:start + keep]).tobytes(), k)
            for name in G.OUTPUT_FIELDS:
                self.assertEqual(np.asarray(getattr(output, name))[:keep].tobytes(),
                                 np.ascontiguousarray(encoded.outputs[name][start:start + keep]).tobytes(), name)
            compared += keep
        self.assertEqual(compared, encoded.states)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:production_oracle', states=compared, calculator_fields=len(encoded.calc),
                                              outputs=list(G.OUTPUT_FIELDS))), file=sys.stderr, flush=True)

    # ------------------------------------------------------------------------------------------- determinism control

    def test_bundles_share_no_array(self):
        """Bundle B of the determinism control shares no array with bundle A: no leaf object and no buffer (a bundle
        reused for both sides would make the control vacuous)."""
        import jax
        a, b = self.full_bundle_a(), self.bundle_b()

        def leaves(tree):
            return [x for x in jax.tree.leaves(tree) if isinstance(x, (jax.Array, np.ndarray)) and x.size]

        def buffer(x):
            return x.unsafe_buffer_pointer() if isinstance(x, jax.Array) else x.__array_interface__['data'][0]
        counts = {}
        for part in ('observation', 'calc'):
            x, y = leaves(getattr(a, part)), leaves(getattr(b, part))
            self.assertGreater(len(x), 100, part)
            self.assertEqual(len(x), len(y), part)
            same = sum(1 for u in x for v in y if u is v)
            shared = len({buffer(u) for u in x} & {buffer(v) for v in y})
            counts[part] = dict(leaves=len(x), same_objects=same, shared_buffers=shared)
        print('TABLE_GATE ' + json.dumps(dict(case='fixture:disjoint', **counts), sort_keys=True), file=sys.stderr, flush=True)
        for part, c in counts.items():
            self.assertEqual(c['same_objects'], 0, part)
            self.assertEqual(c['shared_buffers'], 0, part)

    def test_self_gate_is_byte_identical_in_every_channel(self):
        report = self.gate_against_a('self', self.bundle_b(), full=True)
        self.assertEqual(set(report.channels), {'categorical_ids', 'numeric_features', 'structure', 'calc_features',
                                                'policy_logits', 'value', 'value_logits'})
        n = report.states
        expected = dict(categorical_ids=n * 29 * 41 * 4, numeric_features=n * 29 * 132 * 4, policy_logits=n * 9 * 4, value=n * 4,
                        value_logits=n * self.config().value_bins * 4)
        for channel, size in expected.items():
            self.assertEqual(report.channels[channel]['bytes'], size, channel)
        self.assertGreater(report.channels['calc_features']['bytes'], 0)
        for channel, c in report.channels.items():
            self.assertEqual(c['differing_bytes'], 0, channel)
        self.assertTrue(report.identical)

    # ------------------------------------------------------------------------------------------- the gate can fail

    def test_fail_one_k1_prior_lane(self):
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        sid = int(np.asarray(belief.source_species)[lead])
        p1 = np.array(belief.law_p1)
        lane = int(np.argmax(p1[sid]))
        p1[sid, lane] *= np.float32(0.5)
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(law_p1=self.j.asarray(p1))))
        report = self.gate_against_a('k1_prior_lane', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)
        self.assertEqual(report.channels['categorical_ids']['differing_bytes'], 0)

    def test_fail_one_species_pool_mask_bit(self):
        """One bit of the species pool mask (the belief tables' species_initial_mask) for the true set of game 0's
        second-seat lead: the encoder's support and its uncertainty denominator read it."""
        belief = self.bundle_a.observation.belief
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        variant = self.true_variant(0, 1, 0)
        mask = np.array(belief.species_initial_mask)
        bit = np.uint32(1 << (variant % 32))
        self.assertTrue(mask[lead, variant // 32] & bit)
        mask[lead, variant // 32] &= ~bit
        bundle = self.gate.Bundle(self.bundle_a.observation._replace(belief=belief._replace(species_initial_mask=self.j.asarray(mask))))
        report = self.gate_against_a('pool_mask_bit', bundle, full=False)
        self.assertGreater(report.channels['numeric_features']['differing_bytes'], 0)

    def test_fail_one_calculator_class_table_entry(self):
        from pokezero.randbat import canonical_gen3_randbat_species_id
        lead = int(np.asarray(self.initial.species)[0, 1, 0])
        name = canonical_gen3_randbat_species_id(self.metadata['vocabulary']['species'][lead])
        s = sorted(self.k1()['species']).index(name) + 1
        calc = {k: np.array(v, copy=True) for k, v in self.full_bundle_a().calc.items()}
        d = int(calc['k.var_def'][s, self.true_variant(0, 1, 0)])
        self.assertGreaterEqual(d, 0)
        calc['k.def_max_hp'][s, d] += 37
        report = self.gate_against_a('calc_class_entry', self.bundle_a._replace(calc=calc), full=True)
        self.assertIn('calc_features', report.channels)
        self.assertGreater(report.channels['calc_features']['differing_bytes'], 0)
        for channel in ('categorical_ids', 'numeric_features', 'structure'):
            self.assertEqual(report.channels[channel]['differing_bytes'], 0, channel)

    def test_fail_one_category_vocabulary_row_and_the_actor_sees_it(self):
        observation = self.bundle_a.observation
        own, foe = (int(np.asarray(self.initial.species)[0, side, 0]) for side in (0, 1))
        rows = np.array(observation.species)
        other = foe if rows[foe] != rows[own] else next(i for i in range(1, len(rows)) if rows[i] and rows[i] != rows[own])
        rows[own] = rows[other]
        bundle = self.full_bundle_a()._replace(observation=observation._replace(species=self.j.asarray(rows)))
        report = self.gate_against_a('category_row', bundle, full=True)
        self.assertTrue({'policy_logits', 'value'} <= set(report.channels), sorted(report.channels))
        self.assertGreater(report.channels['categorical_ids']['differing_bytes'], 0)
        self.assertGreater(report.channels['policy_logits']['differing_bytes'], 0)
        self.assertGreater(report.channels['value']['differing_bytes'], 0)


if __name__ == '__main__':
    unittest.main()
