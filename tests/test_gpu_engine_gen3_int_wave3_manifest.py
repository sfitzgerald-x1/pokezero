"""Gen 3 wave-3 integration manifest: the W05 -> W08 (delayed attacks) -> W12 (gated moves) steps (WIRE-RULINGS, Waves
item 5: every complete intermediate layout decodes, round-trips and refuses partials; predecessor digests, planner
partitions and conditioned identities checked at every step).

The base is origin/main: W05, then the Rage / Leppa batch (MoveTable 41 `power_markers`, 42 `berries`; modules `berries`
and `power_markers`) and W20 (Lansat, Starf: no field, no module, no coordinate). Neither moves any other structure.

The wave-1 and wave-2 manifests keep their frozen steps and verify the UNCHANGED PREFIX through K and through W05. This
module establishes what follows W05, with their readers and checkers:

- W08: BattleState 84-88 (the four slot leaves, then `delayed_accuracy_draws`), ChanceInputs 11 `delayed_accuracy`,
  MoveTable 43 `future_attack`, coordinates `delayed_accuracy.{0,1}` (bound 100), the Baton suspension field, one storage
  generation (all five leaves together), the third required keyword of `_complete_key`, JAX_ONLY_CHANCE, both planners'
  declared coordinates;
- W12: BattleState 89 `active_move_actions`, MoveTable 44 `gated_moves`, one storage generation. No stream, no saved
  chance bank, no coordinate;
- forward composition and latest-first restoration; wrong-order, dropped-edit and planted-source negatives;
- the 84 / 89 / 90 storage decode, round trip and partial-layout refusals;
- named refusals and their homes; enrolment 40 -> 42 (domain / kernel) and 103 -> 105 (frame witness);
- step records chained from the accepted wave-2 digest.

Expectations are restated from the ruling, never computed from the implementation under test. The values only a commit or a
run can produce are in ONE placeholder block below, and each test that needs one FAILS while it is None. Nothing in this
file has been run by its author.
"""
import itertools
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
# Modules only (never TestCase classes), so the earlier waves' tests are not re-collected here.
import test_gpu_engine_gen3_int_wave1_manifest as manifest  # noqa: E402
import test_gpu_engine_gen3_int_wave2_manifest as wave2  # noqa: E402
from tests import _source_pins as pins  # noqa: E402  (stdlib only)

DIGEST_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave3_manifest --print-digests'

# =====================================================================================================================
# PLACEHOLDERS, installed by hand after review: never computed or guessed here.
W3_STEP_COMMITS: dict[str, str | None] = {'W08': 'e3729e34b5442ed5540486b3976800c3c8b089ea', 'W12': 'e3729e34b5442ed5540486b3976800c3c8b089ea'}
FROZEN_W3_STEP_DIGESTS: dict[str, str | None] = {
    'W08': '2870d7122e7244233f6f8aab1005ce266316f25a832cbb724e3f4733f5a3c91c',
    'W12': 'c66e187a23cccdad3a094db95cecef753c6a6197bf7f4bd4d58fd4e0f69259c2',
}
# =====================================================================================================================

BASE_COMMIT = '80391ef01'      # origin/main with waves 1 and 2, the Rage / Leppa batch and W20: what this wave is stacked on
PLANNER, PLANNER_D = wave2.PLANNER, wave2.PLANNER_D
W08_LEAVES = ('future_counter', 'future_move', 'future_damage', 'future_source', 'delayed_accuracy_draws')
W12_LEAVES = ('active_move_actions',)
DELAYED_COORDINATES = ('delayed_accuracy.0:100', 'delayed_accuracy.1:100')
W3_EXTRA = 'planner_delayed_accuracy_coordinates'
W3_STRUCTURES = (*wave2.W2_STRUCTURES, W3_EXTRA)
# W05's layout, then the only structure the Rage / Leppa batch appended to (W20 appended to none).
W3_BASE = {**wave2.W05_LAYOUT, 'move_table': (*wave2.W05_LAYOUT['move_table'], *wave2.POST_W2_MOVE_TABLE), W3_EXTRA: ()}

W08_DELTA = {
    'battle_state': W08_LEAVES,
    'chance_inputs': ('delayed_accuracy',),
    'move_table': ('future_attack',),
    'coordinates': DELAYED_COORDINATES,
    'suspension_fields': ('delayed_accuracy_draws',),
    'storage_generations': ('delayed_accuracy_draws+future_counter+future_damage+future_move+future_source',),
    'key_banks': ('delayed_accuracy_draws',),
    'complete_key_kwonly': ('saved_delayed_accuracy',),
    'jax_only_chance': ('delayed_accuracy',),
    W3_EXTRA: DELAYED_COORDINATES,
}
W12_DELTA = {
    'battle_state': W12_LEAVES,
    'move_table': ('gated_moves',),
    'storage_generations': ('active_move_actions',),
}
W3_ORDER = ('W08', 'W12')
W3_DELTAS = {'W08': W08_DELTA, 'W12': W12_DELTA}
W05_FIELDS = frozenset(W3_BASE['battle_state'])
W08_FIELDS = W05_FIELDS | frozenset(W08_LEAVES)
W12_FIELDS = W08_FIELDS | frozenset(W12_LEAVES)

# Every named refusal the wave adds, with the files (under gpu_engine/) that hold it. None is retired.
W3_REFUSAL_HOMES = {
    'DELAYED_IMPACT_UNPLANNED': ('chance_consumers.py', 'phase_d_chance.py'),
    'SAVED_DELAYED_ACCURACY_UNBOUND': ('conditional_law.py',),
    'MISSING_SAVED_DELAYED_ACCURACY_BLOCK': ('conditioned_future.py',),
    'INVALID_SAVED_DELAYED_ACCURACY_BLOCK': ('conditioned_future.py',),
    'ORDINARY_NATIVE_DELAYED_ACCURACY_CONSUMER': ('ordinary_law.py',),
    'PARTIAL_FUTURE_SLOT_LAYOUT': ('future_state.py',),
    'INVALID_FUTURE_SLOT_COUNTER': ('future_state.py',),
    'FUTURE_SLOT_UNREPRESENTED': ('future_state.py',),
    'STALE_FUTURE_SLOT': ('future_state.py',),
    'PARTIAL_WAVE3_LAYOUT': ('future_state.py',),
    'INVALID_ACTIVE_MOVE_ACTIONS': ('future_state.py',),
    'ACTIVE_MOVE_ACTIONS_UNREPRESENTED': ('future_state.py',),
}
W3_CODE_FAMILIES = ('DELAYED_', 'FUTURE_SLOT', 'WAVE3', 'ACTIVE_MOVE_ACTIONS')

W3_MODULES = ('future_attack', 'gated_moves')
RAGE_LEPPA_MODULES = ('berries', 'power_markers')      # enrolled on origin/main before this wave
W3_DOMAIN_MODULES = tuple(sorted((*wave2.K_DOMAIN_MODULES, *wave2.W05_MODULES, *RAGE_LEPPA_MODULES, *W3_MODULES)))
W3_DOMAIN_COUNT, W3_WITNESS_COUNT = 42, 105
POST_W3_MODULES = ('stockpile', 'locked_moves', 'two_turn', 'restrictions', 'party_order', 'special_damage', 'item_transfer', 'copy_moves', 'reflect_steal', 'caller_wire', 'callers')   # enrolled after wave 3 (waves 4..13)
ENROLLED_DOMAIN_MODULES = tuple(sorted((*W3_DOMAIN_MODULES, *POST_W3_MODULES)))
ENROLLED_DOMAIN_COUNT, ENROLLED_WITNESS_COUNT = 53, 116
W3_LAYOUT = manifest.forward(W3_BASE, W3_ORDER, W3_DELTAS)[-1]


def prefix_layout3(layout):
    """The part of a later layout that W12 declared: each appendable structure must BEGIN with W3_LAYOUT's and is cut
    to that length; an invariant must be equal whole. An edit inside the prefix raises LayoutError."""
    out = {}
    for key in W3_STRUCTURES:
        present, want = tuple(layout[key]), tuple(W3_LAYOUT[key])
        if (present != want) if key in manifest.INVARIANT else (present[:len(want)] != want):
            raise manifest.LayoutError(f'{key}: the tree does not keep the W12 layout {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def planner_delayed_coordinates(text):
    """A planner's DELAYED_ACCURACY_COORDINATES as 'name:bound', () when the constant is absent (as at W05)."""
    declared = wave2.planner_constants(text).get('DELAYED_ACCURACY_COORDINATES', ())
    return tuple(f'{name}:{bound}' for name, bound in declared)


def extract3(read):
    out = wave2.extract2(read)
    out[W3_EXTRA] = planner_delayed_coordinates(read(PLANNER))
    return out


def w3_tree_problems(read):
    """Everything the two steps require of one tree (forward, latest-first on the W12 prefix, planner mirror, no keyword default)."""
    try:
        problems = manifest.chain_problems(W3_BASE, prefix_layout3(extract3(read)), W3_ORDER, W3_DELTAS)
        problems += wave2.mirror_problems(read(PLANNER), read(PLANNER_D))
        if planner_delayed_coordinates(read(PLANNER)) != planner_delayed_coordinates(read(PLANNER_D)):
            problems.append('the planners declare different delayed_accuracy coordinates')
        return problems + wave2.complete_key_default_problems(read(manifest.CONDITIONED))
    except (manifest.LayoutError, LookupError, SyntaxError, AttributeError, TypeError, ValueError) as error:
        return [f'unreadable structure: {error!r}']


TEXT_MUTATIONS = (
    ('W08 leaf renamed', manifest.STATE, '    future_source: jax.Array ', '    future_origin: jax.Array '),
    ('W12 leaf renamed', manifest.STATE, '    active_move_actions: jax.Array ', '    active_actions: jax.Array '),
    ('stream renamed', manifest.TRANSITION, '    delayed_accuracy: jax.Array | None = None', '    delayed: jax.Array | None = None'),
    ('W12 table row dropped', manifest.TRANSITION, '    gated_moves: gated.GatedMoveTable | None = None\n', ''),
    ('W08 table row dropped', manifest.TRANSITION, '    future_attack: delayed.FutureTable | None = None\n', ''),
    ('finite-law bound', manifest.FINITE_LAW, 'DELAYED_ACCURACY_BOUND = 100', 'DELAYED_ACCURACY_BOUND = 99'),
    ('suspension field dropped', manifest.BATON, ",'delayed_accuracy_draws','lock_fatigue_draws','item_pick_draws','quick_claw_draw','held_extra_draws','crit_third_draws','conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')\n", ",'lock_fatigue_draws','item_pick_draws','quick_claw_draw','held_extra_draws','crit_third_draws','conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')\n"),
    ('storage generations merged', manifest.STORAGE, 'PRE_STOCKPILE_FIELDS,\n                 PRE_ACTIVE_MOVE_ACTIONS_FIELDS,', 'PRE_STOCKPILE_FIELDS,'),
    ('W05 generation dropped', manifest.STORAGE, 'PRE_ACTIVE_MOVE_ACTIONS_FIELDS, PRE_FUTURE_ATTACK_FIELDS, PRE_MULTIHIT_FIELDS,',
     'PRE_ACTIVE_MOVE_ACTIONS_FIELDS, PRE_MULTIHIT_FIELDS,'),
    ('key keyword defaulted', manifest.CONDITIONED, '\n                  saved_delayed_accuracy, saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy):',
     '\n                  saved_delayed_accuracy=(0, 0), saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy):'),
    ('bank not keyed', manifest.CONDITIONED,
     ',\n' + ' ' * 60 + 'SAVED_DELAYED_ACCURACY: saved_delayed_accuracy,\n' + ' ' * 60 + 'SAVED_LOCK_FATIGUE: saved_lock_fatigue,\n' + ' ' * 60 + 'SAVED_ITEM_PICK: saved_item_pick,',
     ',\n' + ' ' * 60 + 'SAVED_LOCK_FATIGUE: saved_lock_fatigue,\n' + ' ' * 60 + 'SAVED_ITEM_PICK: saved_item_pick,'),
    ('JAX-only stream dropped', manifest.ORDINARY, "'multihit','delayed_accuracy','lock_fatigue',\n    'item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')", "'multihit','lock_fatigue',\n    'item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')"),
    ('planner bound', PLANNER, '(f"delayed_accuracy.{s}", 100)', '(f"delayed_accuracy.{s}", 99)'),
    ('mirror planner bound', PLANNER_D, '(f"delayed_accuracy.{s}", 100)', '(f"delayed_accuracy.{s}", 99)'),
)


class LayoutTests(unittest.TestCase):
    def test_live_tree_is_w05_plus_the_two_deltas(self):
        live = prefix_layout3(extract3(manifest.read_tree))
        self.assertEqual(w3_tree_problems(manifest.read_tree), [])
        self.assertEqual(manifest.forward(W3_BASE, W3_ORDER, W3_DELTAS)[-1], live)
        self.assertEqual(manifest.latest_first(live, W3_ORDER, W3_DELTAS)[0], W3_BASE)
        self.assertEqual(wave2.prefix_layout2(live), wave2.W05_LAYOUT)

    def test_frozen_positions(self):
        live = prefix_layout3(extract3(manifest.read_tree))
        self.assertEqual({k: len(live[k]) for k in ('battle_state', 'chance_inputs', 'move_table', 'coordinates')},
                         {'battle_state': 90, 'chance_inputs': 12, 'move_table': 45, 'coordinates': 97})
        self.assertEqual(live['battle_state'][84:], (*W08_LEAVES, *W12_LEAVES))
        self.assertEqual(live['chance_inputs'][11], 'delayed_accuracy')
        self.assertEqual(live['move_table'][41:43], wave2.POST_W2_MOVE_TABLE)
        self.assertEqual(live['move_table'][43:], W3_MODULES)
        self.assertEqual(live['coordinates'][95:], DELAYED_COORDINATES)
        self.assertEqual(live['complete_key_kwonly'], ('saved_residual_ties', 'saved_multihit', 'saved_delayed_accuracy'))
        for key in manifest.INVARIANT:      # the version-1 native wire and the six-field request are not widened
            with self.subTest(invariant=key):
                self.assertEqual(live[key], manifest.BASE[key])

    def test_wrong_order_dropped_edits_and_undeclared_appends_are_rejected(self):
        live = prefix_layout3(extract3(manifest.read_tree))
        for order in ((), ('W08',), ('W12',), ('W12', 'W08')):
            with self.subTest(order=order):
                self.assertNotEqual(manifest.chain_problems(W3_BASE, live, order, W3_DELTAS), [])
        for step, delta in W3_DELTAS.items():
            for key, names in delta.items():
                for name in names:
                    kept = {**delta, key: tuple(n for n in names if n != name)}
                    if not kept[key]:
                        del kept[key]
                    with self.subTest(step=step, key=key, dropped=name):
                        self.assertNotEqual(manifest.chain_problems(W3_BASE, live, W3_ORDER, {**W3_DELTAS, step: kept}), [])
        for key in W3_STRUCTURES:
            with self.subTest(append=key):
                self.assertNotEqual(manifest.chain_problems(W3_BASE, {**live, key: (*live[key], 'undeclared')},
                                                            W3_ORDER, W3_DELTAS), [])

    def test_wave3_before_any_earlier_step_is_rejected(self):
        live = prefix_layout3(extract3(manifest.read_tree))
        base = {**wave2.W2_BASE, W3_EXTRA: ()}
        # The Rage / Leppa batch's two fields ride on the W05 step here: they directly follow W05's, and only this wave's
        # position after every earlier step is under test.
        w05 = {**wave2.W05_DELTA, 'move_table': (*wave2.W05_DELTA['move_table'], *wave2.POST_W2_MOVE_TABLE)}
        deltas = {**manifest.DELTAS, 'W05': w05, **W3_DELTAS}
        accepted = (*manifest.ORDER, 'W05', *W3_ORDER)
        self.assertEqual(manifest.chain_problems(base, live, accepted, deltas), [])
        for order in itertools.permutations(accepted):
            if order[-2:] == W3_ORDER:
                continue      # a reorder inside the earlier waves is the earlier manifests' to reject
            with self.subTest(order=order):
                self.assertNotEqual(manifest.chain_problems(base, live, order, deltas), [])

    def test_planted_source_mutations_are_rejected(self):
        for name, path, old, new in TEXT_MUTATIONS:
            with self.subTest(mutation=name):
                self.assertNotEqual(w3_tree_problems(wave2.mutated_reader(path, old, new)), [])


class StorageGenerationTests(unittest.TestCase):
    def test_the_three_newest_generations_and_every_partial(self):
        accepted = manifest.accepted_storage_sets(manifest.read_tree(manifest.STORAGE))
        # Waves 4-13 append twelve generations (W16, W06, W19, W10, W11, W17, W21, W18, W24, W26, W27, W25) after W12.
        self.assertEqual(accepted[-15:-12], [W05_FIELDS, W08_FIELDS, W12_FIELDS])
        self.assertEqual([len(s) for s in accepted[-15:-12]], [84, 89, 90])
        self.assertEqual(len(accepted), 22)
        for size in range(1, 7):
            for leaves in itertools.combinations((*W08_LEAVES, *W12_LEAVES), size):
                fields = W05_FIELDS | set(leaves)
                with self.subTest(leaves=leaves):
                    self.assertEqual(fields in accepted, fields in (W08_FIELDS, W12_FIELDS))
        for older in accepted[:-15]:         # no wave-3 leaf on a layout from before W05
            for leaves in (W08_LEAVES, W12_LEAVES, (*W08_LEAVES, *W12_LEAVES)):
                self.assertNotIn(older | set(leaves), accepted)


@unittest.skipUnless(manifest.HAS_JAX, 'requires JAX (finite_gameplay_comparison.decode_state)')
class StorageDecodeTests(unittest.TestCase):
    """The [84, 89, 90] decode: each complete layout decodes and round-trips; partial, malformed and contradictory ones
    refuse and are never read as an older generation."""

    LIVE = {'future_counter': [[2, 0]], 'future_move': [[7, 0]], 'future_damage': [[91, 0]], 'future_source': [[3, -1]],
            'delayed_accuracy_draws': [[99, 0]], 'active_move_actions': [[0, 4]]}
    NEUTRAL = {**{name: [[-1, -1]] if name == 'future_source' else [[0, 0]] for name in LIVE},
               'stockpile_layers': [[[0] * 6] * 2],
               **{name: [[[[0] * 5 for _ in range(6)] for _ in range(2)]] for name in ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp')},
               **{name: [[[-1 if name == 'bide_source' else 0] * 6 for _ in range(2)]] for name in ('bide_damage', 'bide_source', 'lock_clock', 'charge_stamp', 'recharge_stamp')},
               'lock_fatigue_draws': [[0, 0]],
               'nature': [[[0] * 6] * 2], 'item_pick_draws': [[0, 0]],
               'taunt_counter': [[[0] * 6] * 2], 'disable_counter': [[[0] * 6] * 2], 'disable_move': [[[0] * 6] * 2],
               'lock_on_counter': [[[0] * 6] * 2], 'lock_on_target': [[[-1] * 6] * 2],
               'fury_cutter_mult': [[[0] * 6] * 2], 'fury_cutter_turns': [[[0] * 6] * 2],
               'party_order': [[list(range(6)), list(range(6))]],
               'quick_claw_draw': [-1], 'held_extra_draws': [[[0] * 15] * 2], 'crit_third_draws': [[[0] * 6] * 2],
               'last_item': [[0, 0]], 'mimic_restore': [[[[-1] * 4] * 6] * 2], 'pp_ups': [[[[0] * 4] * 6] * 2],
               'last_used_move': [[[0] * 6] * 2], 'last_used_type': [[[0] * 6] * 2], 'conversion_type_draws': [[0, 0]],
               'bounce_accuracy_draws': [[0, 0]],
               'last_attacked_move': [[[0] * 6] * 2], 'last_attacker': [[[-1] * 6] * 2],
               'prev_attacked_move': [[[0] * 6] * 2], 'prev_attacker': [[[-1] * 6] * 2],
               'caller_pick_draws': [[0, 0]], 'metronome_draws': [[0, 0]]}

    def arrays(self):
        import numpy as np
        from gpu_engine.state import empty_state
        arrays = {k: np.asarray(v) for k, v in empty_state(1, seed=7)._asdict().items()}
        return {**arrays, **{k: np.asarray(v, np.int32) for k, v in self.LIVE.items()}}

    packet = staticmethod(wave2.StorageDecodeTests.packet)

    def test_each_complete_layout_decodes_and_round_trips(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        from gpu_engine.state import BattleState
        arrays = self.arrays()
        for fields in (W05_FIELDS, W08_FIELDS, W12_FIELDS):
            with self.subTest(fields=len(fields)):
                state = g.decode_state(*self.packet(arrays, fields), installations=g.FRESH_CONSTRUCTION)
                for name in BattleState._fields:
                    want = arrays[name] if name in fields else np.asarray(self.NEUTRAL[name], np.int32)
                    np.testing.assert_array_equal(np.asarray(getattr(state, name)), want, err_msg=name)
                again = {name: np.asarray(getattr(state, name)) for name in BattleState._fields}
                restored = g.decode_state(*self.packet(again, BattleState._fields))
                for name in BattleState._fields:
                    np.testing.assert_array_equal(np.asarray(getattr(restored, name)), again[name], err_msg=name)

    def test_partial_layouts_refuse(self):
        from gpu_engine import finite_gameplay_comparison as g
        arrays = self.arrays()
        partial = [W12_FIELDS - {leaf} for leaf in W08_LEAVES] + [W08_FIELDS - {leaf} for leaf in W08_LEAVES]
        partial += [W05_FIELDS | set(W12_LEAVES), W12_FIELDS - {'multihit_draws'}, W08_FIELDS - {'multihit_draws'}]
        for fields in partial:
            with self.subTest(missing=sorted(W12_FIELDS - fields)), \
                    self.assertRaisesRegex(ValueError, 'literal complete actual state packet required'):
                g.decode_state(*self.packet(arrays, fields))

    def test_malformed_and_contradictory_leaves_refuse(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        arrays = self.arrays()
        slot = 'contradictory saved delayed-attack slot'
        for name, value, message in (
                ('delayed_accuracy_draws', [[100, 0]], 'delayed_accuracy_draws'), ('future_counter', [[4, 0]], 'future_counter'),
                ('future_source', [[6, -1]], 'future_source'), ('active_move_actions', [[-1, 0]], 'active_move_actions'),
                ('active_move_actions', [[0]], 'active_move_actions'), ('future_source', [[3, 0]], slot),
                ('future_source', [[-1, -1]], slot), ('future_move', [[0, 0]], slot), ('future_damage', [[91, 5]], slot)):
            bad = {**arrays, name: np.asarray(value, np.int32)}
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, message):
                g.decode_state(*self.packet(bad, W12_FIELDS))


class RefusalTests(unittest.TestCase):
    def test_every_added_refusal_has_its_home_and_nothing_else_is_named(self):
        by_file = wave2.tree_codes_by_file()
        for code, homes in W3_REFUSAL_HOMES.items():
            with self.subTest(code=code):
                self.assertEqual(sorted(name for name, codes in by_file.items() if code in codes), sorted(homes))
        family = {code for codes in by_file.values() for code in codes if any(word in code for word in W3_CODE_FAMILIES)}
        self.assertEqual(family, set(W3_REFUSAL_HOMES))


class EnrolmentTests(unittest.TestCase):
    """Names and counts only: the two new pin VALUES stay None (stale, so every gate refuses) until the pin step."""

    def state(self):
        return wave2.read_enrolment(lambda name: (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'), pins.PIN_COUNTS)

    def test_the_two_modules_are_enrolled_at_every_site(self):
        state = self.state()
        for site, names in state['lists'].items():
            with self.subTest(site=site):
                self.assertEqual(names, ENROLLED_DOMAIN_MODULES)
        for site in wave2.DOMAIN_TABLES:
            with self.subTest(site=site):
                self.assertEqual(state['tables'][site], tuple(n + '.py' for n in ENROLLED_DOMAIN_MODULES))
                self.assertEqual(state['pin_counts'][site], ENROLLED_DOMAIN_COUNT)
        witness = state['tables'][wave2.WITNESS_TABLE]
        self.assertEqual((len(witness), state['pin_counts'][wave2.WITNESS_TABLE]), (ENROLLED_WITNESS_COUNT, ENROLLED_WITNESS_COUNT))
        self.assertTrue({n + '.py' for n in W3_MODULES} <= set(witness))
        self.assertEqual(set(wave2.POST_W2_MODULES), {*RAGE_LEPPA_MODULES, *W3_MODULES, *POST_W3_MODULES})
        self.assertEqual(wave2.enrolment_problems(state), [])

    def test_import_census(self):
        state = self.state()
        self.assertTrue(set(W3_MODULES) <= state['imports']['transition.py'])
        for module in W3_MODULES:
            imports = wave2.engine_imports(manifest.read_tree(f'gpu_engine/{module}.py'))
            with self.subTest(module=module):
                self.assertEqual(imports - set(W3_DOMAIN_MODULES), frozenset())
        for planner, site in wave2.PLANNER_SOURCE_TABLES.items():     # not imported by a planner, so not in its SOURCE_PINS
            with self.subTest(planner=planner):
                self.assertEqual(state['imports'][planner] & set(W3_MODULES), frozenset())
                self.assertEqual(set(state['tables'][site]) & {n + '.py' for n in W3_MODULES}, set())

    def test_no_pin_value_is_a_placeholder(self):
        """PLACEHOLDER: FAILS until scripts/refresh_source_pins.py has measured the two new modules' pins."""
        missing = [(site, name) for site in (*wave2.DOMAIN_TABLES, wave2.WITNESS_TABLE)
                   for name, value in pins.table(*site).items() if value is None]
        self.assertEqual(missing, [], 'unmeasured pins: run scripts/refresh_source_pins.py at the reviewed pin step')


def w3_step_records(commits=None):
    """[W08, W12] records; the first one's predecessor is the ACCEPTED wave-2 digest (that wave is not recalculated)."""
    commits = W3_STEP_COMMITS if commits is None else commits
    records, previous = [], wave2.FROZEN_W2_STEP_DIGESTS['W05']
    for step, layout in zip(W3_ORDER, manifest.forward(W3_BASE, W3_ORDER, W3_DELTAS)[1:]):
        body = {'wave': 3, 'step': step, 'commit': commits.get(step), 'predecessor': previous,
                'layout': {k: list(v) for k, v in layout.items()}, 'partitions': manifest.partition_summary(layout),
                'conditioned_identity': manifest.conditioned_identity(layout)}
        previous = manifest.digest(body)
        records.append({**body, 'digest': previous})
    return records


def w3_link_problems(records):
    problems, previous = [], wave2.FROZEN_W2_STEP_DIGESTS['W05']
    for record in records:
        body = {k: v for k, v in record.items() if k != 'digest'}
        if manifest.digest(body) != record['digest']:
            problems.append(f'{record["step"]}: digest does not match its body')
        if record['predecessor'] != previous:
            problems.append(f'{record["step"]}: predecessor digest is not the previous record\'s')
        previous = record['digest']
    return problems


class StepRecordTests(unittest.TestCase):
    def test_records_chain_from_the_accepted_wave2_digest(self):
        records = w3_step_records()
        self.assertEqual([r['step'] for r in records], ['W08', 'W12'])
        self.assertEqual(w3_link_problems(records), [])
        self.assertEqual(records[-1]['layout'], {k: list(v) for k, v in prefix_layout3(extract3(manifest.read_tree)).items()})
        # The planner partitions and, after W08, the conditioned identity do not move: W08's coordinates stay inactive
        # (its roots are refused whole) and W12 adds no bank.
        self.assertEqual(records[0]['partitions'], manifest.partition_summary(W3_BASE))
        self.assertEqual(records[1]['partitions'], records[0]['partitions'])
        self.assertEqual(records[1]['conditioned_identity'], records[0]['conditioned_identity'])
        self.assertEqual(records[0]['conditioned_identity']['saved_banks'][-1], 'delayed_accuracy_draws')

    def test_broken_links_are_rejected(self):
        records = w3_step_records()
        self.assertNotEqual(w3_link_problems(records[::-1]), [])
        edited = [dict(r) for r in records]
        edited[0]['layout'] = {**edited[0]['layout'], 'move_table': edited[0]['layout']['move_table'][:-1]}
        self.assertNotEqual(w3_link_problems(edited), [])
        self.assertNotEqual(w3_step_records({'W08': 'f' * 40, 'W12': None})[1]['digest'], records[1]['digest'])

    def test_frozen_w3_step_digests(self):
        """PLACEHOLDER: FAILS until the structural commit ids and the accepted DIGEST_COMMAND output are installed."""
        missing = [f'{table}[{step!r}]' for table, values in (('W3_STEP_COMMITS', W3_STEP_COMMITS),
                                                              ('FROZEN_W3_STEP_DIGESTS', FROZEN_W3_STEP_DIGESTS))
                   for step, value in values.items() if value is None]
        if missing:
            self.fail(f'PLACEHOLDER NOT INSTALLED: {missing}; then {DIGEST_COMMAND}')
        self.assertEqual({r['step']: r['digest'] for r in w3_step_records()}, FROZEN_W3_STEP_DIGESTS)


class GitHistoryTests(unittest.TestCase):
    """The wave-1 convention: without history this SKIPS (not evidence); POKEZERO_REQUIRE_GIT_HISTORY=1 makes it FAIL."""

    def test_the_base_commit_is_exactly_the_base_layout(self):
        try:
            wave2._git('rev-parse', '--verify', '--quiet', BASE_COMMIT + '^{commit}')
            history = True
        except (OSError, subprocess.CalledProcessError):
            history = False
        gate = manifest.git_history_gate(history, os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing: {BASE_COMMIT} does not resolve here')
        if gate == 'skip':
            self.skipTest(f'GIT HISTORY REQUIRED ({BASE_COMMIT}); a skip is not evidence')
        self.assertEqual(extract3(lambda path: wave2.show(BASE_COMMIT, path)), W3_BASE)
        base = manifest.module_constants(wave2.show(BASE_COMMIT, manifest.STORAGE))['STATE_SCHEMAS']
        live = manifest.module_constants(manifest.read_tree(manifest.STORAGE))['STATE_SCHEMAS']
        self.assertEqual(live[-len(base):], base)            # every generation the base accepted is still accepted, unchanged
        dropped = wave2.codes_at(BASE_COMMIT) - manifest.tree_codes()
        self.assertEqual(dropped, frozenset(), 'a named refusal of the base tree was silently dropped')


if __name__ == '__main__':
    if '--print-digests' in sys.argv:
        if None in W3_STEP_COMMITS.values():
            raise SystemExit('W3_STEP_COMMITS holds None: install the structural commit ids first (the records carry them)')
        print(json.dumps({r['step']: r['digest'] for r in w3_step_records()}, indent=1))
    else:
        unittest.main()
