"""Gen 3 batch W26 (M13: Mimic, Sketch, Role Play, Skill Swap, Conversion, Conversion 2, Camouflage, Psych Up), PROVISIONAL.

Written from the rulings (docs/gen3/WIRE-RULINGS.md M13.R1-R8) and the Showdown source.
W26's leaves follow last_item and its stream follows crit_third.

This file: the fragment, the allocation (leaf names, dtypes, defaults, append positions, no position reads), the
conversion_type stream (distinct salt, exact sample, None equivalence, suspended save / replay, repeated suspension, mixed
with residual_ties and multihit), Mimic / Sketch (restore records, written-slot clears, Hidden Power canonical slot,
departure and faint revert after Transform's), Conversion / Conversion 2 / Camouflage (anchors, last_used vs last_move) and
the last_used history. Ability members and Psych Up: test_gpu_engine_gen3_w26_abilities.py; public projection and planners:
test_gpu_engine_gen3_w26_public.py; storage and registries: test_gpu_engine_gen3_w26_storage.py.
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import test_gpu_engine_gen3_w13 as w13  # noqa: E402
import test_gpu_engine_gen3_copy_moves as cm  # noqa: E402

ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))
TYPES = w13.TYPES
NORMAL, FIRE, WATER, ELECTRIC, GRASS = 1, 2, 3, 4, 5
GROUND, ROCK, GHOST, DRAGON, STEEL = 9, 13, 14, 15, 17
MEMBERS = ('mimic', 'sketch', 'roleplay', 'skillswap', 'conversion', 'conversion2', 'camouflage', 'psychup')
EXTRA_MOVES = ['thunderbolt', 'ember', *MEMBERS]
MOVES = w13.TRANSITION_MOVES + EXTRA_MOVES
MV = {name: i for i, name in enumerate(MOVES)}
SPLASH, TACKLE, BATONPASS, PROTECT = MV['splash'], MV['tackle'], MV['batonpass'], MV['protect']
THUNDERBOLT, EMBER = MV['thunderbolt'], MV['ember']
MIMIC, SKETCH, ROLEPLAY, SKILLSWAP = MV['mimic'], MV['sketch'], MV['roleplay'], MV['skillswap']
CONVERSION, CONVERSION2, CAMOUFLAGE, PSYCHUP = MV['conversion'], MV['conversion2'], MV['camouflage'], MV['psychup']
ABILITIES = w13.T_ABILITIES + ['flashfire', 'airlock', 'wonderguard', 'truant', 'intimidate', 'immunity', 'insomnia']
ITEMS = w13.T_ITEMS + ['choiceband']
AB = {name: i for i, name in enumerate(ABILITIES)}
THICKFAT = AB['thickfat']
W26_STATE_LEAVES = ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws')
CONVERSION_TYPE_BOUND, CONVERSION_TYPE_SALT = 12252240, 4472135
# multihit.MULTIHIT_BOUNDS, restated literally (W05's frozen column bounds).
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4


def metadata():
    """W13's transition metadata plus Thunderbolt, Ember and the eight members (their Gen 3 rows as
    tests/test_gpu_engine_gen3_copy_moves.py SIMULATOR records them), and the Conversion 2 anchor chart cells."""
    meta = w13.transition_metadata()
    rows = list(meta['moves'])
    rows.append(dict(id='thunderbolt', base_power=95, type=ELECTRIC, source_type='Electric', category='Special', pp=15,
                     accuracy=100, priority=0, flags={'protect': 1, 'mirror': 1}))
    rows.append(dict(id='ember', base_power=40, type=FIRE, source_type='Fire', category='Special', pp=25,
                     accuracy=100, priority=0, flags={'protect': 1, 'mirror': 1}))
    for name in MEMBERS:
        want = cm.SIMULATOR[name]
        typ = TYPES.index(want['type'].lower())
        rows.append(dict(id=name, base_power=0, type=typ, source_type=want['type'], category='Status', pp=want['pp'],
                         accuracy=True, priority=0, flags={f: 1 for f in want['flags']}))
    chart = np.asarray(meta['type_chart'], dtype=float)
    # The M13 reviewer's anchors (cm.SIM_CHART_CELLS): Electric is resisted by Electric, Grass, Dragon and Ground (0);
    # Normal by Steel, Rock and Ghost (0).
    for attack, defend, value in ((ELECTRIC, ELECTRIC, .5), (ELECTRIC, GRASS, .5), (ELECTRIC, DRAGON, .5),
                                  (ELECTRIC, GROUND, 0), (NORMAL, ROCK, .5), (NORMAL, STEEL, .5), (NORMAL, GHOST, 0)):
        chart[attack - 1, defend - 1] = value
    meta['vocabulary'] = dict(meta['vocabulary'], moves=list(MOVES), abilities=list(ABILITIES), items=list(ITEMS))
    meta['moves'] = rows
    meta['type_chart'] = chart.tolist()
    return meta


def slots(side, moves, mon=0):
    return {'moves': [((side, mon, i), m) for i, m in enumerate(moves)]}


class W26Harness(w13.StepHarness):
    """W13's step harness with this batch's table and the conversion_type stream (side 0 Speed 301, side 1 200)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.meta = metadata()
        cls.table = transition.tables_from_metadata(cls.meta)
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def chance(self, n, accuracy=0, crit=15, roll=15, ties=None, conversion=None, multihit=None):
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll, ties=ties)
        value = np.zeros((n, 2), np.int32) if conversion is None else np.asarray(conversion, np.int32).reshape(n, 2)
        hits = np.zeros((n, 2, 20), np.int32) if multihit is None else np.asarray(multihit, np.int32).reshape(n, 2, 20)
        return base._replace(conversion_type=j.asarray(value), multihit=j.asarray(hits))


class FragmentTests(unittest.TestCase):
    def test_the_fragment_admits_exactly_the_eight_members(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm13.json').read_text(encoding='utf-8'))
        self.assertEqual(doc['batch'], 'W26')
        self.assertEqual(sorted(row['id'] for row in doc['moves']), sorted(MEMBERS))
        self.assertEqual((doc['abilities'], doc['items'], doc['conditional'], doc['retires']), ([], [], [], []))
        self.assertEqual(doc['noop'], {'moves': [], 'abilities': [], 'items': []})
        for row in doc['moves']:
            with self.subTest(move=row['id']):
                self.assertEqual(row['family'], 'SG-' + row['id'])
                self.assertIn('PROVISIONAL', row['note'])

    def test_stolen_camouflage_requires_snatch_admission_in_w27(self):
        from gpu_engine import ported
        import test_gpu_engine_ported_refusal as refusal

        plist = ported.load()
        pool = refusal.Pool(plist)
        pool.vocabulary = refusal.vocabulary_for(plist, ('moves', 'snatch'))
        members = [pool.member(0, 0, moves=('camouflage',)), pool.member(1, 0, moves=('snatch',))]
        self.assertEqual(ported.unported(members, pool.vocabulary, ported=plist, require_complete=True),
                         (ported.Finding(1, 0, 'move', 'snatch', 'unported'),))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AllocationSourceTests(unittest.TestCase):
    """The five leaves and the one stream, by name, appended after everything that predates W26 (no position read)."""

    def test_state_leaves_are_appended_after_multihit_draws(self):
        source = (ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8')
        at = source.index('multihit_draws: jax.Array')
        positions = [source.index(f'    {name}: jax.Array') for name in W26_STATE_LEAVES]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(at, positions[0])
        from gpu_engine.state import BattleState
        # P5: one per-slot record replaces the scalar design (disable_move is W10's leaf, allocated in wave 7).
        for absent in ('mimic_slot', 'mimic_pp'):
            self.assertNotIn(absent, BattleState._fields)

    def test_w13_and_w05_frozen_prefix_still_holds(self):
        from gpu_engine.state import BattleState
        self.assertEqual(w13.appended_layout_problems(BattleState._fields, w13.PRE_W13_BATTLE_STATE,
                                                      w13.W13_STATE_LEAVES, w13.LATER_STATE_LEAVES), [])
        fields = list(BattleState._fields)
        at = fields.index('residual_tie_draws')
        self.assertEqual(fields[at + 1], 'multihit_draws')                        # W05's leaf keeps position 83
        self.assertEqual(at + 1, 83)
        self.assertEqual(tuple(fields[-len(W26_STATE_LEAVES):]), W26_STATE_LEAVES)
        self.assertEqual(fields[fields.index('last_item') + 1:], list(W26_STATE_LEAVES))

    def test_chance_inputs_append(self):
        from gpu_engine import transition
        fields = transition.ChanceInputs._fields
        at = fields.index('crit_third')
        self.assertEqual(fields[at:at + 2], ('crit_third', 'conversion_type'))
        self.assertEqual(fields[-1], 'conversion_type')
        self.assertIsNone(transition.ChanceInputs._field_defaults.get('conversion_type', 'missing'))

    def test_move_table_appends_copy_after_w05(self):
        from gpu_engine import transition
        fields = transition.MoveTable._fields
        at = fields.index('special_damage')
        self.assertEqual(fields[at:at + 2], ('special_damage', 'copy'))
        self.assertEqual(fields[-1], 'copy')
        self.assertEqual(w13.appended_layout_problems(fields, w13.PRE_W13_MOVE_TABLE,
                                                      w13.W13_TABLE_FIELDS, w13.LATER_TABLE_FIELDS), [])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AllocationTests(unittest.TestCase):
    def test_defaults_and_dtypes(self):
        from gpu_engine.state import empty_state
        s = empty_state(3, seed=26)
        want = dict(mimic_restore=((3, 2, 6, 4), np.int8, -1), pp_ups=((3, 2, 6, 4), np.int8, 0),
                    last_used_move=((3, 2, 6), np.int32, 0), last_used_type=((3, 2, 6), np.int8, 0),
                    conversion_type_draws=((3, 2), np.int32, 0))
        for name, (shape, dtype, fill) in want.items():
            with self.subTest(leaf=name):
                value = np.asarray(getattr(s, name))
                self.assertEqual((value.shape, value.dtype), (shape, np.dtype(dtype)))
                self.assertTrue((value == fill).all())

    def test_table_is_none_without_members(self):
        from gpu_engine import transition
        self.assertIsNone(transition.tables_from_metadata(w13.transition_metadata()).copy)
        self.assertIsNotNone(transition.tables_from_metadata(metadata()).copy)

    def test_constructor_pp_ups(self):
        """P6 (conditional on W09): 3 per set slot, 0 for Sketch (noPPBoosts) and empty slots, written once. The NumPy
        constructor (team_pool) and the engine's own rule (copy_moves) agree."""
        from gpu_engine import copy_moves, team_pool, transition
        table = transition.tables_from_metadata(metadata())
        got = np.asarray(copy_moves.constructor_pp_ups(table.copy, np.asarray([[SKETCH, TACKLE, 0, MIMIC]], np.int32)))
        self.assertEqual(got.tolist(), [[0, 3, 0, 3]])
        self.assertEqual(got.dtype, np.int8)
        packed = np.zeros((1, 6, 4), np.int32)
        packed[0, 0] = [SKETCH, TACKLE, 0, MIMIC]
        host = team_pool.constructor_pp_ups(packed, MOVES)
        self.assertEqual(host[0, 0].tolist(), [0, 3, 0, 3])
        self.assertFalse(host[0, 1:].any())
        self.assertEqual(host.dtype, np.int8)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConversionTypeStreamTests(W26Harness, unittest.TestCase):
    def test_distinct_salt_and_exact_sample(self):
        import jax
        from gpu_engine import copy_moves
        self.assertEqual((self.t.CONVERSION_TYPE_SALT, self.t.CONVERSION_TYPE_BOUND),
                         (CONVERSION_TYPE_SALT, CONVERSION_TYPE_BOUND))
        self.assertNotIn(CONVERSION_TYPE_SALT, cm.OTHER_SALTS)
        state = self.build([(SPLASH, {})] * 4)
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(state.keys)[:, 1]
        want = np.asarray(jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, CONVERSION_TYPE_SALT), (2,), 0,
                                                                  CONVERSION_TYPE_BOUND))(keys))
        np.testing.assert_array_equal(np.asarray(copy_moves.conversion_type_chance(keys)), want)
        sampled = self.t.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(sampled.conversion_type), want)
        self.assertEqual(np.asarray(sampled.conversion_type).dtype, np.int32)
        # The earlier streams are still sampled; their VALUES are pinned by W13's PredecessorStreamInvarianceTests.
        for field in w13.PREDECESSOR_STREAM_FIELDS + ('residual_ties', 'multihit'):
            self.assertIsNotNone(getattr(sampled, field), field)

    def test_none_equals_the_sampled_value(self):
        import jax
        from gpu_engine import copy_moves
        lanes = [(CONVERSION, slots(0, [CONVERSION, THUNDERBOLT, EMBER, TACKLE]))] * 4
        state = self.build(lanes)
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(state.keys)[:, 1]
        sampled = np.asarray(copy_moves.conversion_type_chance(keys))
        a = self.play(state, self.chance(4, conversion=sampled))
        b = self.play(state, self.chance(4)._replace(conversion_type=None))
        np.testing.assert_array_equal(np.asarray(a.types), np.asarray(b.types))

    def test_the_actor_reads_its_own_column(self):
        """Conversion on side 0 reads column 0 only; column 1 is side 1's."""
        lanes = [(CONVERSION, slots(0, [CONVERSION, THUNDERBOLT, EMBER, TACKLE]))] * 2
        state = self.build(lanes)
        s = self.play(state, self.chance(2, conversion=[[0, 1], [0, 0]]))
        t = self.play(state, self.chance(2, conversion=[[0, 0], [0, 1]]))
        np.testing.assert_array_equal(np.asarray(s.types)[:, 0, 0], np.asarray(t.types)[:, 0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedConversionTests(W26Harness, unittest.TestCase):
    """Side 0 (Speed 301) Baton Passes; side 1's Conversion stays queued and the turn pauses. The saved copy is the step's
    input on paused lanes only; the resumed Conversion reads the SAVED column 1, never the fresh one. Side 1 knows
    Conversion, Thunderbolt, Ember, Tackle and is Normal: candidates [Electric, Fire], draw % 2."""
    BASE = slots(1, [CONVERSION, THUNDERBOLT, EMBER, TACKLE])
    LANES = [(BATONPASS, BASE), (BATONPASS, BASE), (SPLASH, BASE)]
    C = np.asarray([[5, 0], [7, 1], [9, 1]], np.int32)
    PAUSED = np.asarray([[True], [True], [False]])

    def pause(self):
        return self.play(self.build(self.LANES), self.chance(3, conversion=self.C))

    def test_the_saved_copy_is_the_input_on_paused_lanes_only(self):
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(paused.conversion_type_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.conversion_type_draws), np.where(self.PAUSED, self.C, 0))

    def test_the_resumed_conversion_reads_the_saved_copy(self):
        import jax.numpy as j
        paused = self.pause()
        actions = [[4, 0], [4, 0], [0, 0]]
        fresh = 1 - self.C % 2
        resumed = self.play(paused, self.chance(3, conversion=fresh), actions=actions)
        self.assertEqual(np.asarray(resumed.types)[:2, 1, 0, 0].tolist(), [ELECTRIC, FIRE])
        # Negative control ("conversion_type_draws not restored on resume"): a swapped saved copy flips both lanes.
        swapped = self.play(paused._replace(conversion_type_draws=j.asarray(np.where(self.PAUSED, fresh, 0), j.int32)),
                            self.chance(3, conversion=self.C), actions=actions)
        self.assertEqual(np.asarray(swapped.types)[:2, 1, 0, 0].tolist(), [FIRE, ELECTRIC])
        self.assertEqual(np.asarray(resumed.conversion_type_draws).tolist(), [[0, 0]] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RepeatedAndMixedSuspensionTests(W26Harness, unittest.TestCase):
    """The amended "saved" policy: a REPEATED pause of one turn keeps the ORIGINAL conversion_type copy, and the
    residual_ties (W13) and multihit (W05) copies saved beside it are kept the same way (mixed suspension: all three saved
    streams at once, each from its own input)."""
    BASE = w13.merge(slots(1, [TACKLE, THUNDERBOLT, EMBER, CONVERSION]), {'hp': [((0, 1), 1)]})
    LANES = [(BATONPASS, BASE), (BATONPASS, BASE), (SPLASH, BASE)]
    C = SuspendedConversionTests.C
    A = w13.SuspendedReplayTests.A
    PAUSED = SuspendedConversionTests.PAUSED
    # A lawful bank whose cells differ by lane, seat and column, and a fresh one that differs in every cell.
    M = np.asarray([[[(3 * lane + 5 * seat + c + 1) % bound for c, bound in enumerate(MULTIHIT_BOUNDS)]
                     for seat in range(2)] for lane in range(3)], np.int32)

    def saved(self, state, conversion, ties, hits):
        np.testing.assert_array_equal(np.asarray(state.conversion_type_draws), np.where(self.PAUSED, conversion, 0))
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), np.where(self.PAUSED, ties, 0))
        np.testing.assert_array_equal(np.asarray(state.multihit_draws), np.where(self.PAUSED[..., None], hits, 0))

    def test_the_second_pause_keeps_all_three_original_copies(self):
        import jax.numpy as j
        first = self.play(self.build(self.LANES), self.chance(3, ties=self.A, conversion=self.C, multihit=self.M))
        self.assertEqual(np.asarray(first.pending_residual).tolist(), [True, True, False])
        self.saved(first, self.C, self.A, self.M)
        resume = [[4, 0], [4, 0], [0, 0]]
        fresh_c, fresh_a = self.C + 2, 1 - self.A
        fresh_m = (self.M + 1) % np.asarray(MULTIHIT_BOUNDS, np.int32)
        fresh = self.chance(3, ties=fresh_a, conversion=fresh_c, multihit=fresh_m)
        second = self.play(first, fresh, actions=resume)
        # Side 1's queued Tackle KOs the 1-HP recipient: a second pause inside the same suspended turn.
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True, False])
        self.saved(second, self.C, self.A, self.M)
        # Negative control: only the replaced copy changes; the other two are carried from the state independently.
        swapped = self.play(first._replace(conversion_type_draws=j.asarray(np.where(self.PAUSED, fresh_c, 0), j.int32)),
                            fresh, actions=resume)
        self.saved(swapped, fresh_c, self.A, self.M)
        third = self.play(second, fresh, actions=[[5, 0], [5, 0], [0, 0]])
        self.assertEqual(np.asarray(third.pending_residual).tolist(), [False] * 3)
        for name in ('conversion_type_draws', 'residual_tie_draws', 'multihit_draws'):
            self.assertFalse(np.asarray(getattr(third, name)).any(), name)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConversionTests(W26Harness, unittest.TestCase):
    def test_conversion_candidates_in_slot_order(self):
        """Normal user knowing Conversion, Thunderbolt, Ember, Tackle: Conversion and Tackle are Normal (the user's own
        type), so [Electric, Fire]; draw % 2. A user knowing only Normal moves fails (types unchanged)."""
        lanes = [(CONVERSION, slots(0, [CONVERSION, THUNDERBOLT, EMBER, TACKLE]))] * 3
        lanes.append((CONVERSION, slots(0, [CONVERSION, TACKLE, SPLASH, SPLASH])))
        s = self.play(self.build(lanes), self.chance(4, conversion=[[0, 0], [1, 0], [2, 0], [0, 0]]))
        self.assertEqual(np.asarray(s.types)[:, 0, 0].tolist(), [[ELECTRIC, 0], [FIRE, 0], [ELECTRIC, 0], [NORMAL, 0]])

    def test_conversion2_anchors_read_last_used_not_last_move(self):
        """Side 1's lastMoveUsed Thunderbolt (last_used_move / last_used_type Electric) while its last_move is Tackle:
        candidates Electric, Grass, Dragon, Ground (GEN3_TYPE_NAMES order). Lastmoveused Tackle (Normal): Steel, Ghost,
        Rock. Struggle counts as Normal. No lastMoveUsed: fails."""
        used = lambda move, typ: {'last_used_move': [((1, 0), move)], 'last_used_type': [((1, 0), typ)],
                                  'last_move': [((1, 0), TACKLE)]}
        electric = used(THUNDERBOLT, ELECTRIC)
        normal = used(TACKLE, NORMAL)
        lanes = [(CONVERSION2, electric)] * 4 + [(CONVERSION2, normal)] * 3
        lanes += [(CONVERSION2, used(MV['struggle'], 0)), (CONVERSION2, {'last_move': [((1, 0), TACKLE)]})]
        draws = [[k, 0] for k in range(4)] + [[k, 0] for k in range(3)] + [[0, 0], [0, 0]]
        s = self.play(self.build(lanes), self.chance(len(lanes), conversion=draws))
        got = np.asarray(s.types)[:, 0, 0, 0].tolist()
        self.assertEqual(got[:4], [ELECTRIC, GRASS, DRAGON, GROUND])
        self.assertEqual(got[4:7], [STEEL, GHOST, ROCK])
        self.assertEqual(got[7], STEEL)
        self.assertEqual(got[8], NORMAL)

    def test_camouflage(self):
        lanes = [(CAMOUFLAGE, {'types': [((0, 0, 0), FIRE)]}), (CAMOUFLAGE, {})]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(np.asarray(s.types)[:, 0, 0].tolist(), [[NORMAL, 0], [NORMAL, 0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LastUsedTests(W26Harness, unittest.TestCase):
    def test_recorded_at_use_and_cleared_at_switch(self):
        lanes = [(TACKLE, {}), (SPLASH, {})]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(np.asarray(s.last_used_move)[:, 0, 0].tolist(), [TACKLE, SPLASH])
        self.assertEqual(np.asarray(s.last_used_type)[:, 0, 0].tolist(), [NORMAL, NORMAL])
        self.assertEqual(np.asarray(s.last_used_type).dtype, np.int8)
        out = self.play(s, self.chance(2), actions=[[4, 0], [4, 0]])
        self.assertEqual(np.asarray(out.last_used_move)[:, 0, 0].tolist(), [0, 0])
        self.assertEqual(np.asarray(out.last_used_type)[:, 0, 0].tolist(), [0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MimicSketchTests(W26Harness, unittest.TestCase):
    FOE_LAST = {'last_move': [((1, 0), THUNDERBOLT)]}

    def test_choice_band_checks_all_slots_after_mimic_or_sketch(self):
        from gpu_engine.state import usable_moves
        band = {'item': [((0, 0), ITEMS.index('choiceband'))]}
        lanes = [(move, w13.merge(self.FOE_LAST, band, slots(0, [move, second, EMBER, SPLASH])))
                 for move, second in ((MIMIC, TACKLE), (SKETCH, TACKLE), (MIMIC, MIMIC))]
        s = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(self.at(s, 'moves', 0)[:, :2].tolist(),
                         [[THUNDERBOLT, TACKLE], [THUNDERBOLT, TACKLE], [THUNDERBOLT, MIMIC]])
        self.assertEqual(self.at(s, 'choice_move', 0).tolist(), [0, 0, MIMIC])
        self.assertEqual(np.asarray(usable_moves(s))[:, 0].tolist(),
                         [[True] * 4, [True] * 4, [False, True, False, False]])
        next_turn = self.play(s, self.chance(3), actions=[[0, 0], [0, 0], [1, 0]])
        self.assertEqual(self.at(next_turn, 'last_move', 0)[:2].tolist(), [THUNDERBOLT, THUNDERBOLT])

    def test_mimic_writes_the_first_mimic_slot_and_its_record(self):
        lanes = [(MIMIC, w13.merge(self.FOE_LAST, slots(0, [MIMIC, TACKLE, EMBER, SPLASH]))),
                 (MIMIC, w13.merge(self.FOE_LAST, slots(0, [MIMIC, TACKLE, EMBER, THUNDERBOLT]))),   # known: fails
                 (MIMIC, w13.merge(self.FOE_LAST, slots(0, [MIMIC, TACKLE, EMBER, SPLASH]), w13.SUB(1, 50))),
                 (MIMIC, slots(0, [MIMIC, TACKLE, EMBER, SPLASH]))]                                   # no last move
        s = self.play(self.build(lanes), self.chance(4))
        moves, pp, restore = np.asarray(s.moves)[:, 0, 0], np.asarray(s.pp)[:, 0, 0], np.asarray(s.mimic_restore)[:, 0, 0]
        self.assertEqual(moves[:, 0].tolist(), [THUNDERBOLT, MIMIC, MIMIC, MIMIC])
        self.assertEqual(pp[0, 0], 5)                     # min(5, 15)
        self.assertEqual(restore[0].tolist(), [9, -1, -1, -1])   # Mimic's own PP after its deduction (10 - 1)
        self.assertEqual(restore[1:].tolist(), [[-1] * 4] * 3)
        self.assertEqual(restore.dtype, np.int8)

    def test_two_restore_records(self):
        """A sketched second Mimic: both temporary overwrites keep their own record (P5)."""
        state = w13.merge(self.FOE_LAST, slots(0, [MIMIC, MIMIC, EMBER, SPLASH]),
                          {'mimic_restore': [((0, 0, 0), 7)], 'moves': [((0, 0, 0), TACKLE)]})
        s = self.play(self.build([(MIMIC, state)]), self.chance(1), actions=[[1, 0]])
        self.assertEqual(np.asarray(s.moves)[0, 0, 0].tolist()[:2], [TACKLE, THUNDERBOLT])
        self.assertEqual(np.asarray(s.mimic_restore)[0, 0, 0].tolist(), [7, 9, -1, -1])

    def test_written_slot_clears_disabled_and_history_slot(self):
        """Lane 0: two Mimic slots, slot 0 disabled; slot 1 is used (action 1), so the FIRST Mimic slot (0) is written:
        its disabled bit clears, its record is its untouched PP 10, and the history slot (1, not overwritten) stays.
        Lane 1: the used slot itself is overwritten, so the action-history slot is invalidated (-1)."""
        lanes = [(MIMIC, w13.merge(self.FOE_LAST, slots(0, [MIMIC, MIMIC, EMBER, SPLASH]),
                                   {'disabled': [((0, 0, 0), True)]})),
                 (MIMIC, w13.merge(self.FOE_LAST, slots(0, [MIMIC, TACKLE, EMBER, SPLASH])))]
        s = self.play(self.build(lanes), self.chance(2), actions=[[1, 0], [0, 0]])
        self.assertEqual(np.asarray(s.moves)[:, 0, 0, 0].tolist(), [THUNDERBOLT, THUNDERBOLT])
        self.assertFalse(bool(np.asarray(s.disabled)[0, 0, 0, 0]))
        self.assertEqual(int(np.asarray(s.mimic_restore)[0, 0, 0, 0]), 10)
        self.assertEqual(np.asarray(s.last_action_index)[:, 0].tolist(), [1, -1])

    def test_written_slot_preserves_the_recorded_disable_identity(self):
        """X16/P11: isolate the write after BeforeMove and before the residual Disable tick."""
        import jax.numpy as j
        from gpu_engine import restrictions

        # A second Mimic remains disabled and provides a positive control for the recomputed mask.
        edits = w13.merge(self.FOE_LAST, slots(0, [MIMIC, MIMIC, EMBER, SPLASH]),
                          {'disabled': [((0, 0, 0), True), ((0, 0, 1), True)], 'disable_move': [((0, 0), MIMIC)],
                           'disable_counter': [((0, 0), 3)]})
        state = self.build([(MIMIC, edits)])
        s, _, _, _ = self.t._copy_and_change(
            state, self.table, j.array([0]), j.array([MIMIC]), acts=j.array([True]), hit=j.array([True]), draw=j.array([0]))
        self.assertEqual(int(s.moves[0, 0, 0, 0]), THUNDERBOLT)
        self.assertFalse(bool(s.disabled[0, 0, 0, 0]))
        self.assertEqual(int(s.disable_move[0, 0, 0]), MIMIC)
        self.assertEqual(int(s.disable_counter[0, 0, 0]), 3)
        mask = restrictions.disable_mask(self.table.restrictions, s.moves, disable_move=s.disable_move,
                                         counter=s.disable_counter)
        self.assertEqual(mask[0, 0, 0].tolist(), [False, True, False, False])
        np.testing.assert_array_equal(s.disabled[0, 0, 0], mask[0, 0, 0])

    def test_sketch_is_permanent_with_full_pp_and_keeps_pp_ups(self):
        lanes = [(SKETCH, w13.merge(self.FOE_LAST, slots(0, [SKETCH, TACKLE, EMBER, SPLASH])))]
        state = self.build(lanes)
        s = self.play(state, self.chance(1))
        self.assertEqual(int(np.asarray(s.moves)[0, 0, 0, 0]), THUNDERBOLT)
        self.assertEqual(int(np.asarray(s.pp)[0, 0, 0, 0]), 15)
        self.assertEqual(np.asarray(s.mimic_restore)[0, 0, 0].tolist(), [-1] * 4)
        np.testing.assert_array_equal(np.asarray(s.pp_ups), np.asarray(state.pp_ups))

    def test_departure_reverts_mimic_after_transform(self):
        """Lane 0: a mimicked slot (Thunderbolt, PP 5, record 9) switches out: slot 0 returns to Mimic with PP 9.
        Lane 1: the same user then Transformed (transform_moves hold the mimicked set): Transform's revert runs FIRST, then
        the Mimic revert, so slot 0 is still Mimic with PP 9 (reversed order would leave Thunderbolt)."""
        mimicked = w13.merge(slots(0, [THUNDERBOLT, TACKLE, EMBER, SPLASH]), {'pp': [((0, 0, 0), 5)],
                                                                               'mimic_restore': [((0, 0, 0), 9)]})
        transformed = w13.merge(mimicked, {'transformed': [((0,), True)],
                                           'transform_moves': [((0, i), m) for i, m in
                                                               enumerate([THUNDERBOLT, TACKLE, EMBER, SPLASH])],
                                           'transform_pp': [((0, i), p) for i, p in enumerate([5, 10, 10, 10])],
                                           'moves': [((0, 0, i), TACKLE) for i in range(4)]})
        state = self.build([(THUNDERBOLT, mimicked), (TACKLE, transformed)])
        s = self.play(state, self.chance(2), actions=[[4, 0], [4, 0]])
        self.assertEqual(np.asarray(s.moves)[:, 0, 0, 0].tolist(), [MIMIC, MIMIC])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9, 9])
        self.assertEqual(np.asarray(s.mimic_restore)[:, 0, 0].tolist(), [[-1] * 4] * 2)

    def test_faint_reverts_mimic(self):
        from gpu_engine import transform
        state = self.build([(THUNDERBOLT, w13.merge(slots(0, [THUNDERBOLT, TACKLE, EMBER, SPLASH]),
                                                    {'pp': [((0, 0, 0), 5)], 'mimic_restore': [((0, 0, 0), 9)],
                                                     'last_used_move': [((0, 0), TACKLE)], 'hp': [((0, 0), 0)]}))])
        out = transform.faint_mimic_departure(state, self.table.copy)
        self.assertEqual(int(np.asarray(out.moves)[0, 0, 0, 0]), MIMIC)
        self.assertEqual(int(np.asarray(out.pp)[0, 0, 0, 0]), 9)
        self.assertEqual(np.asarray(out.mimic_restore)[0, 0, 0].tolist(), [-1] * 4)
        self.assertEqual(int(np.asarray(out.last_used_move)[0, 0, 0]), 0)


if __name__ == '__main__':
    unittest.main()
