"""Schema and citation check of the hand-authored witness expectations (`*.a2_expect.json`).

Each expectation file lives in gpu_engine/a2_expect/<dir>/, mirroring its scenario directory (effect_probes or
pin_gate_scenarios), never inside a scenario directory, and holds
sparse expected public facts at the scenario's consequential request boundaries. The values are written by hand from
the December simulator source and the scenario's actions; every fact cites the simulator source lines it rests on.
This test checks the structure and the citations only (stdlib, no simulator run). When POKEZERO_ENGINE_SHOWDOWN_ROOT
names a checkout of the cited simulator, every cited line must exist in the cited file.

Field meanings (step = the index of the request decided at the boundary: 0 initial, k+1 after script row k):
- seat: requested, wait, force_switch, kind (none | wait | force_switch | active), legal (sorted 'move:<id>' and
  'switch:<species>'), trainable and aux_targets (stated only where the request alone settles them);
- sleep: status; sleep_raw.sleep_turns, the public count of blocked sleep attempts minus the Sleep Talk/Snore
  attempts refunded at a departure; sleep_raw.rest, Rest origin; wake_known, whether the observer can know the wake
  attempt from public lines; sleep_clause_holder and sleep_clause_victims (side-scoped, physical null: the stable
  index of the living Pokemon on that side asleep from a foe or -1, and six bools by stable index marking each such
  Pokemon); and expectation-only simulator facts: sleep.timer (the remaining timer),
  sleep.attempts (blocked attempts, refunds not subtracted) and sleep.units (timer units consumed net of refunds);
- pp: per revealed slot {move_id: value}: moves.charged (raw charge, unclamped), pp.remaining (clamped at 0), pp.max;
  copied (move ids in copied slots);
- forme: forme (the simulator's current species/forme id, e.g. castformsunny) and types (lowercase simulator types,
  in order), stated only where that side's active is the Pokemon named;
- item: item.possession (current possession), item.removed (publicly lost), item.knocked (the knocked-off mark),
  item.revealed (the revealed item history);
- encore: encore_turns (the elapsed Encore turns on the observer's channel), encore_state (the simulator's
  volatiles.encore {move, duration}, or null).
"""
import itertools
import json
import os
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIRS = ('effect_probes', 'pin_gate_scenarios', 'a2_witnesses/guard')
# expectation files live outside the scenario directories (the effect probe loads every *.json in those)
EXPECT_ROOT = ROOT / 'gpu_engine' / 'a2_expect'
DIRS = tuple(EXPECT_ROOT / d for d in SCENARIO_DIRS)
SCHEMA = 'pokezero.a2.expect.v1'
SIMULATOR = '24c80eef'
AUTHORED_BY = 'hand-authored from simulator source'
FIELDS = {
    'seat': {'requested', 'wait', 'force_switch', 'kind', 'trainable', 'aux_targets', 'legal'},
    'sleep': {'status', 'sleep_raw.sleep_turns', 'sleep_raw.rest', 'wake_known', 'sleep.timer', 'sleep.attempts', 'sleep.units',
              'sleep_clause_holder', 'sleep_clause_victims'},
    'pp': {'moves.charged', 'pp.remaining', 'pp.max', 'copied'},
    'item': {'item.possession', 'item.removed', 'item.knocked', 'item.revealed'},
    'attract': {'attract', 'attract_source'},
    'belief': {'belief_hard', 'visible_hard', 'belief_pin', 'visible_pin', 'belief_effective', 'belief_conflicts',
               'law_posterior'},
    'field': {'present', 'species'},
    'forme': {'forme', 'types'},
    'encore': {'encore_turns', 'encore_state'},
}
SIM_KINDS = ('none', 'wait', 'force_switch', 'active')
SIDE_SCOPED = {'sleep_clause_holder', 'sleep_clause_victims'}
CITE = re.compile(r'((?:sim|data)/[A-Za-z0-9_./-]+\.ts):(\d+)(?:-(\d+))?((?:,\d+(?:-\d+)?)*)')


def case_labels(scenario):
    """The effect probe's case labels: the Cartesian product of the axes in axis order, 'base' with none."""
    axes = scenario.get('axes', [])
    return [','.join(f"{a['name']}={v}" for a, v in zip(axes, values)) or 'base'
            for values in itertools.product(*(a['values'] for a in axes))]


def expectation_files():
    return sorted(p for d in DIRS for p in d.glob('*.a2_expect.json'))


def cited_lines(citation):
    """(path, [line, ...]) for every simulator source citation in one citation string."""
    out = []
    for m in CITE.finditer(citation):
        lines = []
        spans = [m.group(2) + (f'-{m.group(3)}' if m.group(3) else '')] + [s for s in m.group(4).split(',') if s]
        for span in spans:
            lo, _, hi = span.partition('-')
            lines += [int(lo), int(hi or lo)]
        out.append((m.group(1), lines))
    return out


class A2WitnessExpectationTest(unittest.TestCase):
    def test_files_exist(self):
        self.assertTrue(expectation_files(), 'no expectation files found')

    def test_no_expectation_file_in_a_scenario_directory(self):
        for d in SCENARIO_DIRS:
            self.assertEqual(sorted((ROOT / 'gpu_engine' / d).glob('*.a2_expect.json')), [])

    def test_schema_and_scenario_binding(self):
        for path in expectation_files():
            with self.subTest(path=path.name):
                doc = json.loads(path.read_text())
                self.assertTrue({'schema', 'dir', 'scenario', 'case_id', 'simulator', 'facts', 'authored_by'} <= set(doc)
                                <= {'schema', 'dir', 'scenario', 'case_id', 'simulator', 'facts', 'authored_by', 'randbat_variants'})
                if 'randbat_variants' in doc:
                    # one random-battle source variant id per team member, by side
                    self.assertEqual([len(t) for t in doc['randbat_variants']], [6, 6])
                # the case key is '<dir>/<scenario>/<case_id>': scenario names repeat across directories
                self.assertEqual(doc['dir'], path.parent.name)
                self.assertEqual(doc['schema'], SCHEMA)
                self.assertEqual(doc['simulator'], SIMULATOR)
                self.assertEqual(doc['authored_by'], AUTHORED_BY)
                scenario_path = ROOT / 'gpu_engine' / doc['dir'] / f"{doc['scenario']}.json"
                self.assertTrue(scenario_path.exists(), scenario_path)
                scenario = json.loads(scenario_path.read_text())
                self.assertEqual(scenario['move'], doc['scenario'])
                labels = case_labels(scenario)
                self.assertIn(doc['case_id'], labels)
                expected_name = (f"{doc['scenario']}.a2_expect.json" if labels == ['base']
                                 else f"{doc['scenario']}.{doc['case_id']}.a2_expect.json")
                self.assertEqual(path.name, expected_name)
                self.assertTrue(doc['facts'])
                last_step = len(scenario['script'])
                seen = set()
                for fact in doc['facts']:
                    # no exclusion markers: every authored cell is expected exactly
                    self.assertEqual(set(fact), {'step', 'seat_observer', 'side', 'physical', 'family', 'field', 'value',
                                                 'citation'}, fact)
                    self.assertIn(fact['family'], FIELDS, fact)
                    self.assertIn(fact['field'], FIELDS[fact['family']], fact)
                    self.assertIs(type(fact['step']), int)
                    self.assertTrue(0 <= fact['step'] <= last_step, fact)
                    self.assertIn(fact['seat_observer'], (0, 1))
                    self.assertIn(fact['side'], (0, 1))
                    if fact['field'] in SIDE_SCOPED:
                        self.assertIsNone(fact['physical'])
                        if fact['field'] == 'sleep_clause_holder':
                            self.assertIn(fact['value'], range(-1, 6))
                        else:
                            self.assertEqual([type(v) for v in fact['value']], [bool] * 6)
                    elif fact['family'] == 'seat':
                        self.assertIsNone(fact['physical'])
                        self.assertEqual(fact['side'], fact['seat_observer'])
                    else:
                        self.assertIn(fact['physical'], range(6), fact)
                    if fact['field'] == 'kind':
                        self.assertIn(fact['value'], SIM_KINDS)
                    if fact['field'] == 'legal':
                        self.assertEqual(fact['value'], sorted(fact['value']))
                    if fact['field'] in ('moves.charged', 'pp.remaining', 'pp.max'):
                        # per-slot values of one Pokemon: {move_id: int}
                        self.assertIsInstance(fact['value'], dict, fact)
                        self.assertTrue(all(type(v) is int and v >= 0 for v in fact['value'].values()), fact)
                    if fact['field'] == 'copied':
                        self.assertEqual(fact['value'], sorted(fact['value']))
                    key = (fact['step'], fact['seat_observer'], fact['side'], fact['physical'], fact['field'])
                    self.assertNotIn(key, seen, f'duplicate fact {key}')
                    seen.add(key)

    def test_every_fact_cites_simulator_source(self):
        for path in expectation_files():
            doc = json.loads(path.read_text())
            for fact in doc['facts']:
                with self.subTest(path=path.name, step=fact['step'], field=fact['field']):
                    self.assertTrue(cited_lines(fact['citation']), fact['citation'])

    def test_cited_lines_exist(self):
        root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        if not root or not (Path(root) / 'sim' / 'battle.ts').exists():
            self.skipTest('POKEZERO_ENGINE_SHOWDOWN_ROOT does not name a simulator source checkout')
        lengths = {}
        for path in expectation_files():
            doc = json.loads(path.read_text())
            for fact in doc['facts']:
                for rel, lines in cited_lines(fact['citation']):
                    with self.subTest(path=path.name, cite=rel):
                        source = Path(root) / rel
                        self.assertTrue(source.exists(), source)
                        if rel not in lengths:
                            lengths[rel] = len(source.read_text().splitlines())
                        self.assertTrue(all(1 <= n <= lengths[rel] for n in lines), (rel, lines))


RANDBAT_PIN = 'sets-24c80eef'
RANDBAT_SOURCE_HASH = 'c77b19b6990ed2e5'   # the registered lineage randbat-24c80eef-1 (src/pokezero/set_source.py)


def _load_legality():
    import importlib.util
    spec = importlib.util.spec_from_file_location('check_a2_legality', ROOT / 'scripts' / 'check_a2_legality.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LEGALITY = _load_legality()


class A2LegalityCheckerCopyTest(unittest.TestCase):
    def test_the_held_copy_is_byte_identical(self):
        # held-runner archives carry gpu_engine/ but not scripts/: the checker ships in both, byte for byte
        self.assertEqual((ROOT / 'scripts' / 'check_a2_legality.py').read_bytes(),
                         (ROOT / 'gpu_engine' / 'check_a2_legality.py').read_bytes())


class A2ExactVariantMatchTest(unittest.TestCase):
    """The exact-variant rule, pure: the member's move list equals the variant's, whatever its length."""

    class V:
        def __init__(self, vid, moves, ability, item, level):
            self.variant_id, self.moves, self.ability, self.item, self.level = vid, moves, ability, item, level

    VARIANTS = [V('ditto-1-variant-1', ['transform'], 'Limber', 'Leftovers', 100),
                V('zapdos-1-variant-1', ['hiddenpowerice', 'protect', 'thunderbolt', 'toxic'], 'Pressure', 'Leftovers', 73)]

    def match(self, **member):
        return LEGALITY.exact_matches(member, self.VARIANTS)

    def test_a_one_move_variant_matches_exactly(self):
        self.assertEqual(self.match(moves=['transform'], ability='Limber', item='Leftovers', level=100), ['ditto-1-variant-1'])

    def test_a_subset_or_superset_of_moves_does_not_match(self):
        self.assertEqual(self.match(moves=['thunderbolt', 'toxic', 'protect'], ability='Pressure', item='Leftovers', level=73), [])
        self.assertEqual(self.match(moves=['transform', 'splash'], ability='Limber', item='Leftovers', level=100), [])

    def test_order_and_spelling_do_not_matter_but_ability_item_level_do(self):
        moves = ['Toxic', 'Thunderbolt', 'Protect', 'Hidden Power Ice']
        self.assertEqual(self.match(moves=moves, ability='Pressure', item='Leftovers', level=73), ['zapdos-1-variant-1'])
        self.assertEqual(self.match(moves=moves, ability='Pressure', item='Leftovers', level=74), [])
        self.assertEqual(self.match(moves=moves, ability='Static', item='Leftovers', level=73), [])
        self.assertEqual(self.match(moves=moves, ability='Pressure', item='Choice Band', level=73), [])


class A2RandbatLegalWitnessTest(unittest.TestCase):
    """Random-battle-legal witnesses: every member is exactly one variant of the recipe's bound set source."""

    def test_members_are_exact_source_variants(self):
        docs = [json.loads(p.read_text()) for p in expectation_files()]
        docs = [d for d in docs if 'randbat_variants' in d]
        if not docs:
            self.skipTest('no random-battle-legal witnesses')
        root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        if not root or not (Path(root) / 'data' / 'random-battles' / 'gen3' / 'sets.json').exists():
            self.skipTest('POKEZERO_ENGINE_SHOWDOWN_ROOT does not name the December simulator checkout')
        from pokezero import set_source
        self.assertEqual(set_source.lineage(RANDBAT_PIN).source_hash, RANDBAT_SOURCE_HASH)
        source = set_source.load_source(RANDBAT_PIN, root)
        self.assertEqual(source.metadata.source_hash, RANDBAT_SOURCE_HASH, 'not the recipe-bound set source')
        for doc in docs:
            scenario = json.loads((ROOT / 'gpu_engine' / doc['dir'] / f"{doc['scenario']}.json").read_text())
            for side, team in enumerate(scenario['teams']):
                self.assertEqual(len({m['species'] for m in team}), len(team), 'species repeat on one side')
                for index, member in enumerate(team):
                    with self.subTest(scenario=doc['scenario'], side=side, index=index):
                        universe = source.universes[member['species'].lower().replace(' ', '').replace('-', '')]
                        matches = LEGALITY.exact_matches(member, universe.variants)
                        self.assertIn(doc['randbat_variants'][side][index], matches)


# The guard_d_only witness scenarios' shape is checked in tests/test_a2_guard_witnesses.py.


if __name__ == '__main__':
    unittest.main()
