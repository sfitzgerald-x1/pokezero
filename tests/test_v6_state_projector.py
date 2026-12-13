"""The v6 STATE projector (pokezero.v6_state_projector, gpu_engine.v6_state_projector): a fact table over the contract's
STATE blocks, a reference projector and a device projector. Nothing reads them; every block stays DECLARED_ONLY.

Three of the six STATE blocks are closed and projectable today (hail, side timers, stockpile). The other three await
their divisors; the mechanism is tested on them through test-local FILLED copies of their descriptors, whose divisors
below are placeholders chosen for the test, not durations.

Oracles: the contract's own descriptors (columns, tokens, divisors), the expected writes spelled out here per scope, the
v4 device projector's fact names (gpu_engine.engine_device_features), the recorded golden states used by the contract's
test, and the pinned simulator's own durations read through Node.
"""
import ast
import dataclasses
import importlib.util
import json
import re
import unittest
from pathlib import Path

import numpy as np

from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref
from _showdown_root import showdown_root

HAS_JAX = importlib.util.find_spec('jax') is not None
ROOT = showdown_root()
HAS_SHOWDOWN = (ROOT / 'dist' / 'sim' / 'index.js').exists()
REPO = Path(__file__).resolve().parent.parent
CLOSED = ('state.hail.v1', 'state.side_timers.v1', 'state.stockpile.v1')
OPEN = ('state.delayed.v1', 'state.restrict.v1', 'state.locked.v1')
# Placeholder divisors for the test-local filled copies (NOT durations; the real values await the simulator pin).
PLACEHOLDER_DIVISORS = {'state.delayed.v1': (2.0, 2.0), 'state.restrict.v1': (4.0, 6.0, 1.0),
                        'state.locked.v1': (3.0, 5.0)}
EXPECTED_SCOPES = {'state.hail.v1': ('tendency',), 'state.side_timers.v1': ('field',) * 8,
                   'state.delayed.v1': ('field', 'field'), 'state.restrict.v1': ('mon', 'mon', 'move'),
                   'state.locked.v1': ('mon', 'mon'), 'state.stockpile.v1': ('mon',)}
TOKENS = {'field': (0,), 'tendency': (22,), 'mon': tuple(range(1, 13)), 'move': (13, 14, 15, 16)}


def filled(key):
    block = v6.v0_catalogue_block(key)
    return dataclasses.replace(block, v6_divisors=PLACEHOLDER_DIVISORS[key], v6_open=()) if block.v6_is_open else block


def all_tables():
    return tuple(ref.block_table(filled(key)) for key in ref.STATE_BLOCKS)


def shape_of(column, batch):
    return (batch,) + ref.SCOPE_SHAPES[column.scope]


def random_facts(rng, tables, batch, *, include=0.7, bad=0.1):
    facts = {}
    for table in tables:
        for column in table.columns:
            if rng.random() > include:
                continue
            size = shape_of(column, batch)
            value = rng.integers(0, int(column.divisor) + 1, size).astype(np.float32)
            value = np.where(rng.random(size) < 0.3, rng.random(size).astype(np.float32) * np.float32(column.divisor), value)
            poison = rng.random(size) < bad
            choices = np.array([np.nan, np.inf, -np.inf, -1.0, column.divisor + 1.0, column.divisor * 3.0], np.float32)
            value = np.where(poison, choices[rng.integers(0, len(choices), size)], value).astype(np.float32)
            facts[column.fact] = value
    return facts


def random_active(rng, batch):
    active = np.zeros((batch, 12), bool)
    for row in range(batch):
        active[row, rng.integers(0, 6)] = rng.random() < 0.95
        active[row, 6 + rng.integers(0, 6)] = rng.random() < 0.95
    return active


class RefusalAssertions:
    def built(self, call, *args, **kwargs):
        """The value of a call that must succeed; any exception fails the test by assertion, not as an error."""
        try:
            return call(*args, **kwargs)
        except Exception as error:   # noqa: BLE001  (reported, never swallowed)
            self.fail(f'{getattr(call, "__name__", call)} raised {error!r}')

    def assertRefuses(self, error, message, call, *args, **kwargs):
        with self.assertRaises(Exception) as caught:
            call(*args, **kwargs)
        self.assertIsInstance(caught.exception, error, repr(caught.exception))
        self.assertIn(message, str(caught.exception))


class TableTests(RefusalAssertions, unittest.TestCase):
    def test_catalogue_tables_are_the_three_closed_blocks(self):
        tables, open_facts = self.built(ref.catalogue_tables)
        self.assertEqual([t.key for t in tables], list(CLOSED))
        self.assertEqual(open_facts, frozenset(fact for key in OPEN for _, fact, _ in ref.FACTS[key]))
        self.assertEqual(set(ref.STATE_BLOCKS), {b.v6_key for b in v6.V0_CATALOGUE if b.v6_kind == 'STATE'})
        for key in OPEN:
            self.assertTrue(v6.v0_catalogue_block(key).v6_is_open, key)

    def test_tables_are_the_contract_descriptors(self):
        for table in self.built(all_tables):
            block = filled(table.key)
            self.assertEqual(table.width, len(block.v6_columns))
            self.assertEqual(tuple(c.divisor for c in table.columns), block.v6_divisors)
            self.assertEqual(tuple(c.index for c in table.columns), tuple(range(table.width)))
            self.assertEqual(tuple(column for column, _, _ in ref.FACTS[table.key]), block.v6_columns)
            self.assertEqual(tuple(c.scope for c in table.columns), EXPECTED_SCOPES[table.key])
            for column in table.columns:
                self.assertTrue(set(TOKENS[column.scope]) <= set(block.v6_tokens), (table.key, column.fact))
        self.assertEqual(ref.block_table(v6.v0_catalogue_block('state.side_timers.v1')).columns[0].divisor, 5.0)
        self.assertEqual(ref.block_table(v6.v0_catalogue_block('state.stockpile.v1')).columns[0].divisor, 3.0)

    def test_fact_names_are_unique(self):
        names = [fact for facts in ref.FACTS.values() for _, fact, _ in facts]
        self.assertEqual(len(names), len(set(names)))

    def test_block_table_refusals(self):
        for key in OPEN:
            self.assertRefuses(ValueError, 'a block with an open field has no fact table', ref.block_table,
                               v6.v0_catalogue_block(key))
        self.assertRefuses(ValueError, 'a STATE block descriptor is required', ref.block_table,
                           v6.v0_catalogue_block('slot.v1'))
        renamed = dataclasses.replace(v6.v0_catalogue_block('state.hail.v1'), v6_columns=('renamed',))
        self.assertRefuses(ValueError, 'the fact names do not match the declared columns', ref.block_table, renamed)
        moved = dataclasses.replace(v6.v0_catalogue_block('state.hail.v1'), v6_tokens=(0,))
        self.assertRefuses(ValueError, 'a fact scope writes no declared token', ref.block_table, moved)
        self.assertRefuses(ValueError, 'a STATE block descriptor is required', ref.block_table,
                           v6.v0_catalogue_block('state.hail.v1').v6_payload())
        for divisor in (2.5, 0.5, 65.0):
            self.assertRefuses(ValueError, 'projector divisors are whole numbers', ref.block_table,
                               dataclasses.replace(v6.v0_catalogue_block('state.hail.v1'), v6_divisors=(divisor,)))


class ReferenceSemanticsTests(RefusalAssertions, unittest.TestCase):
    def test_no_facts_is_all_zero(self):
        for tables, open_facts in (ref.catalogue_tables(), (all_tables(), frozenset())):
            blocks, bad = ref.project({}, batch=3, tables=tables, open_facts=open_facts)
            self.assertEqual(list(blocks), [t.key for t in tables])
            for table in tables:
                self.assertEqual(blocks[table.key].shape, (3, 29, table.width))
                self.assertEqual(blocks[table.key].dtype, np.float32)
                self.assertFalse(blocks[table.key].any(), table.key)
            self.assertFalse(bad.any())

    def test_each_fact_writes_only_its_column_and_tokens(self):
        tables = all_tables()
        active = np.zeros((2, 12), bool)
        active[0, 2] = active[0, 8] = True
        active[1, 0] = active[1, 6] = True
        for table in tables:
            for column in table.columns:
                value = np.full(shape_of(column, 2), column.divisor, np.float32)
                blocks, bad = ref.project({column.fact: value}, batch=2, tables=tables, active=active)
                self.assertFalse(bad.any(), column.fact)
                expected = np.zeros((2, 29, table.width), np.float32)
                if column.scope == 'mon':
                    expected[:, 1:13, column.index] = np.where(active, 1.0, 0.0)
                else:
                    for token in TOKENS[column.scope]:
                        expected[:, token, column.index] = 1.0
                self.assertEqual(blocks[table.key].tobytes(), expected.tobytes(), column.fact)
                for other in tables:
                    if other.key != table.key:
                        self.assertFalse(blocks[other.key].any(), (column.fact, other.key))

    def test_values_are_divided_by_the_contract_divisor(self):
        from fractions import Fraction
        timers = ref.block_table(v6.v0_catalogue_block('state.side_timers.v1'))
        values = np.array([0, 1, 2, 3, 4, 5, 0.7, 2.3], np.float32)
        blocks, bad = ref.project({'self_reflect_turns': values}, batch=8, tables=(timers,))
        written = blocks['state.side_timers.v1'][:, 0, 0]
        for value, got in zip(values.tolist(), written.tolist()):
            exact = Fraction(value) / 5
            neighbours = np.nextafter(np.float32(got), np.float32([-np.inf, np.inf]))
            # the nearest float32: no float32 neighbour is closer to the exact quotient
            self.assertTrue(all(abs(Fraction(float(n)) - exact) >= abs(Fraction(got) - exact) for n in neighbours),
                            (value, got))
        self.assertFalse(bad.any())

    def test_bad_values_mark_only_their_row(self):
        timers = ref.block_table(v6.v0_catalogue_block('state.side_timers.v1'))
        for poison, written in ((np.nan, 0.0), (np.inf, 0.0), (-np.inf, 0.0), (-1.0, 0.0), (6.0, 1.0), (5.5, 1.0)):
            values = np.array([3.0, poison, 5.0], np.float32)
            blocks, bad = ref.project({'opp_mist_turns': values}, batch=3, tables=(timers,))
            self.assertEqual(bad.tolist(), [False, True, False], poison)
            self.assertEqual(blocks['state.side_timers.v1'][1, 0, 7], np.float32(written), poison)
            self.assertEqual(blocks['state.side_timers.v1'][0, 0, 7], np.float32(3.0) / np.float32(5.0))

    def test_mon_facts_count_only_active_tokens(self):
        stockpile = ref.block_table(v6.v0_catalogue_block('state.stockpile.v1'))
        value = np.zeros((1, 12), np.float32)
        value[0, 4] = np.nan   # inactive: neither written nor bad
        value[0, 3] = 1.0      # inactive and valid: not written
        value[0, 7] = 2.0
        active = np.zeros((1, 12), bool)
        active[0, 7] = True
        blocks, bad = ref.project({'stockpile_count': value}, batch=1, tables=(stockpile,), active=active)
        self.assertFalse(bad.any())
        expected = np.zeros((1, 29, 1), np.float32)
        expected[0, 8, 0] = np.float32(2.0) / np.float32(3.0)
        self.assertEqual(blocks['state.stockpile.v1'].tobytes(), expected.tobytes())
        active[0, 4] = True
        self.assertTrue(ref.project({'stockpile_count': value}, batch=1, tables=(stockpile,), active=active)[1][0])

    def test_input_refusals(self):
        self.assertRefuses(ValueError, ref.OPEN_REFUSAL, ref.project, {'taunt_turns': np.zeros((1, 12), np.float32)},
                           batch=1)
        self.assertRefuses(ValueError, ref.OPEN_REFUSAL, ref.project, {'self_delayed_attack_turns': np.zeros(1)}, batch=1)
        self.assertRefuses(ValueError, 'state fact shape: self_reflect_turns', ref.project,
                           {'self_reflect_turns': np.zeros((2, 1))}, batch=2)
        self.assertRefuses(ValueError, 'an active mask [B, 12] is required', ref.project,
                           {'stockpile_count': np.zeros((2, 12))}, batch=2)
        self.assertRefuses(ValueError, 'active mask [B, 12] bool required', ref.project,
                           {'stockpile_count': np.zeros((2, 12))}, batch=2, active=np.ones((2, 12), np.int32))
        self.assertRefuses(ValueError, 'a positive batch size is required', ref.project, {}, batch=0)
        blocks, _ = ref.project({'self_reflect_turns': np.ones(1)}, batch=1)   # control: a closed block's fact
        self.assertEqual(blocks['state.side_timers.v1'][0, 0, 0], np.float32(0.2))

    def test_projected_blocks_are_v6_observation_data(self):
        import test_v6_contract as contract
        blocks, _ = ref.project({'self_reflect_turns': np.array([5.0], np.float32), 'opp_set_hail': np.ones(1)}, batch=1)
        base = contract.v5_observation()
        observation = v6.V6Observation(base, v6.V6Declaration(v6.V0_CATALOGUE),
                                       {key: value[0] for key, value in blocks.items()})
        self.assertEqual(observation.v6_present, CLOSED)
        self.assertFalse(observation.v6_all_zero)
        with self.assertRaises(ValueError):
            v6.v6_project_v5(observation)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceEqualityTests(RefusalAssertions, unittest.TestCase):
    """Reference and device in the same process: bitwise equal floats, equal masks."""

    def run_both(self, facts, active, tables, batch, *, jit=True):
        import jax
        from gpu_engine import v6_state_projector as device
        if jit:
            fn = jax.jit(lambda f, a: device.project(f, a, batch=batch, tables=tables))
            got, bad = fn(facts, active)
        else:
            got, bad = device.project(facts, active, batch=batch, tables=tables)
        want, want_bad = ref.project(facts, batch=batch, tables=tables, active=active)
        return {k: np.asarray(v) for k, v in got.items()}, np.asarray(bad), want, want_bad

    def test_random_batches_equal(self):
        rng = np.random.default_rng(20261213)
        tables = all_tables()
        trials = 0
        for trial in range(60):
            batch = int(rng.integers(1, 9))
            facts = random_facts(rng, tables, batch, include=rng.random(), bad=0.15 if trial % 2 else 0.0)
            active = random_active(rng, batch)
            got, bad, want, want_bad = self.run_both(facts, active, tables, batch, jit=trial % 3 != 0)
            self.assertEqual(sorted(got), sorted(want))   # jit returns the dict with its keys sorted
            for key in want:
                self.assertEqual(got[key].dtype, np.float32)
                self.assertEqual(got[key].tobytes(), want[key].tobytes(), (trial, key))
            self.assertEqual(bad.tolist(), want_bad.tolist(), trial)
            trials += 1
        self.assertEqual(trials, 60)

    def test_catalogue_tables_and_open_refusal(self):
        from gpu_engine import v6_state_projector as device
        tables, open_facts = ref.catalogue_tables()
        got, bad = device.project({}, None, batch=2, tables=tables, open_facts=open_facts)
        self.assertEqual(list(got), list(CLOSED))
        self.assertFalse(any(np.asarray(v).any() for v in got.values()))
        with self.assertRaises(ValueError) as caught:
            device.project({'chain_count': np.zeros((2, 12))}, None, batch=2, tables=tables, open_facts=open_facts)
        self.assertIn(ref.OPEN_REFUSAL, str(caught.exception))

    def test_v4_fact_names_are_disjoint_and_produce_nothing(self):
        from gpu_engine import engine_device_features as features
        from gpu_engine import v6_state_projector as device
        v4 = set(features.MON_FIELDS) | set(features.FIELD_FIELDS) | set(features.STATS_FIELDS)
        names = {fact for facts in ref.FACTS.values() for _, fact, _ in facts}
        self.assertEqual(v4 & names, set())
        tables = all_tables()
        facts = {key: np.full((2, 12), 3.0, np.float32) for key in features.MON_FIELDS}
        facts.update({key: np.full(2, 1.0, np.float32) for key in (*features.FIELD_FIELDS, *features.STATS_FIELDS)})
        active = np.ones((2, 12), bool)
        for blocks, bad in (ref.project(facts, batch=2, tables=tables, active=active),
                            device.project(facts, active, batch=2, tables=tables)):
            self.assertFalse(any(np.asarray(v).any() for v in blocks.values()))
            self.assertFalse(np.asarray(bad).any())


class RecordedStateZeroTests(unittest.TestCase):
    """With no state facts, every block is zero and the recorded v5 observation is returned unchanged. The states are
    the contract test's recorded set (test_v6_contract.recorded_v5_states: five recorded golden states lifted to v5);
    HOOK: when the corpus fixture of PR #2093 is on main, add its loader there and this test covers it."""

    def test_zero_blocks_and_unchanged_v5_on_recorded_states(self):
        import test_v6_contract as contract
        source, states = contract.recorded_v5_states()
        self.assertGreaterEqual(len(states), 5, source)
        declaration = v6.V6Declaration(v6.V0_CATALOGUE)
        blocks, bad = ref.project({}, batch=len(states))
        self.assertFalse(bad.any())
        for row, (old, v5) in enumerate(states):
            data = {key: value[row] for key, value in blocks.items()}
            observation = v6.V6Observation(v5, declaration, data)
            self.assertEqual(observation.v6_present, CLOSED)
            self.assertTrue(observation.v6_all_zero)
            projected = v6.v6_project_v5(observation)
            self.assertIs(projected, v5)
            self.assertEqual(np.asarray(projected.model_inputs()['numeric_features'], np.float64)[:23].tobytes(),
                             np.asarray(old.numeric_features, np.float64).tobytes())


@unittest.skipUnless(HAS_SHOWDOWN, f'needs a built Showdown checkout under {ROOT}')
class SimulatorBoundTests(unittest.TestCase):
    """The over-divisor rule cannot fire on a legitimate state of a projectable block: each divisor is the most the
    pinned simulator allows. Screens: Gen 3 Reflect, Light Screen, Safeguard and Mist last 5 turns, so the largest
    remaining value (at the turn of setting, before the end-of-turn decrement) is 5; the only extension in the simulator
    is Light Clay, which is not a Gen 3 item. (The screens proof, PR #2094, counted each countdown value against the
    simulator.) Stockpile stops at 3 layers. The hail fact is a 0/1 flag."""

    @classmethod
    def setUpClass(cls):
        cls.durations = ref.simulator_durations(ROOT)
        print('pinned simulator durations (the open divisors are read from here at the chosen pin):')
        for name in ref.DURATION_IDS:
            entry = cls.durations[name]
            print(f'  {name}: duration={entry["duration"]} callback={bool(entry["durationCallback"])}')

    def test_side_timers_never_exceed_five(self):
        timers = ref.block_table(v6.v0_catalogue_block('state.side_timers.v1'))
        self.assertEqual({c.divisor for c in timers.columns}, {5.0})
        from pokezero.gen3_universe import load_gen3_universe
        universe = load_gen3_universe(ROOT)
        for name in ('reflect', 'lightscreen', 'safeguard', 'mist'):
            entry = self.durations[name]
            self.assertEqual(entry['duration'], 5, name)
            callback = entry['durationCallback']
            if callback is not None:
                # Every extension the callback grants hangs on an item or ability that Gen 3 does not have.
                items = re.findall(r"hasItem\(\s*['\"]([a-z]+)['\"]", callback)
                abilities = re.findall(r"hasAbility\(\s*['\"]([a-z]+)['\"]", callback)
                self.assertTrue(items or abilities, (name, callback))
                self.assertFalse(set(items) & set(universe.battle_items), (name, items))
                self.assertFalse(set(abilities) & set(universe.abilities), (name, abilities))
        self.assertGreater(self.durations['_lightclay']['gen'], 3)

    def test_stockpile_never_exceeds_three(self):
        stockpile = ref.block_table(v6.v0_catalogue_block('state.stockpile.v1'))
        self.assertEqual(stockpile.columns[0].divisor, 3.0)
        self.assertRegex(self.durations['stockpile']['onRestart'], r'layers\s*>=\s*3')

    def test_hail_flag_is_at_most_one(self):
        hail = ref.block_table(v6.v0_catalogue_block('state.hail.v1'))
        self.assertEqual(hail.columns[0].divisor, 1.0)
        for value, row_bad in ((0.0, False), (1.0, False), (2.0, True)):
            self.assertEqual(ref.project({'opp_set_hail': np.array([value], np.float32)}, batch=1)[1][0], row_bad)

    def test_the_duration_tool_reports_every_open_divisor_source(self):
        self.assertEqual(set(self.durations) - {'_lightclay'}, set(ref.DURATION_IDS))
        self.assertEqual(ref.main(['--bad']), 2)


class SourceTests(unittest.TestCase):
    def test_only_the_device_projector_imports_the_reference(self):
        hits = []
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name == 'v6_state_projector.py' and path.parent.name == 'pokezero':
                    continue
                if re.search(r'v6_state_projector', path.read_text(errors='replace')):
                    hits.append(str(path.relative_to(REPO)))
        self.assertEqual(hits, ['gpu_engine/v6_state_projector.py'])

    def test_imports_are_minimal(self):
        def imported(path):
            names = set()
            for node in ast.walk(ast.parse((REPO / path).read_text())):
                if isinstance(node, ast.Import):
                    names.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.add(('.' * node.level) + (node.module or ''))
            return names
        self.assertEqual(imported('src/pokezero/v6_state_projector.py'),
                         {'__future__', 'json', 'sys', 'types', 'typing', 'numpy', '.', '.node_json'})
        self.assertEqual(imported('gpu_engine/v6_state_projector.py'),
                         {'__future__', 'jax.numpy', 'pokezero', 'pokezero.v6_state_projector', '.'})


if __name__ == '__main__':
    unittest.main()
