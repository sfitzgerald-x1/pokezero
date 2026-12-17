"""Gen 3 batch M11b-mod: the gated-move module gpu_engine/gated_moves.py (Dream Eater, Snore, Fake Out, Smelling
Salts, Revenge, Weather Ball).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator, written here as literals with their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts;
- behaviour: each gate against the simulator handler, worked by hand from the cited lines.
"""
import collections
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('dreameater', 'snore', 'fakeout', 'smellingsalts', 'revenge', 'weatherball')
OTHER_MOVES = ('tackle', 'sleeptalk', 'headbutt', 'gigadrain', 'counter', 'hiddenpower', 'surf', 'facade')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

FLINCH = lambda chance: dict(chance=chance, status=None, volatileStatus='flinch', boosts=None, self=None)
# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones). Gen 3's
# category comes from the type (data/mods/gen3/scripts.ts:4-15: Fire, Water, Grass, Ice, Electric, Dark, Psychic and
# Dragon are Special, every other type Physical).
SIMULATOR = {
    # data/moves.ts:4256-4272 (accuracy 100 :4258, basePower 100 :4259, pp 15 :4262, drain [1, 2] :4265, type Psychic
    # :4270) + data/mods/gen5/moves.ts:202-205 (flags :204) + data/mods/gen4/moves.ts:375-380 (onTryImmunity :377-379).
    'dreameater': dict(accuracy=100, basePower=100, type='Psychic', category='Special', pp=15, priority=0,
                       target='normal', flags={'protect': 1, 'mirror': 1, 'metronome': 1}, drain=[1, 2],
                       secondaries=[], fns=['onTryImmunity']),
    # data/moves.ts:17156-17176 (accuracy 100 :17158, pp 15 :17162, onTry :17166-17168, secondary :17169-17172, type
    # Normal :17174) + data/mods/gen5/moves.ts:811-815 (basePower 40 :813) + data/mods/gen4/moves.ts:1259-1262 (flags).
    'snore': dict(accuracy=100, basePower=40, type='Normal', category='Physical', pp=15, priority=0, target='normal',
                  flags={'protect': 1, 'mirror': 1, 'sound': 1, 'metronome': 1}, drain=None,
                  secondaries=[FLINCH(30)], fns=['onTry']),
    # data/moves.ts:5093-5115 (accuracy 100 :5095, basePower 40 :5096, pp 10 :5099, onTry :5102-5107, secondary
    # :5108-5111, type Normal :5113) + data/mods/gen4/moves.ts:446-449 (priority 1) + data/mods/gen3/moves.ts:265-268
    # (flags without contact).
    'fakeout': dict(accuracy=100, basePower=40, type='Normal', category='Physical', pp=10, priority=1,
                    target='normal', flags={'protect': 1, 'mirror': 1, 'metronome': 1}, drain=None,
                    secondaries=[FLINCH(100)], fns=['onTry']),
    # data/moves.ts:17017-17040 (accuracy 100 :17019, basePowerCallback :17021-17027, pp 10 :17031, flags :17033, onHit
    # :17034-17036, type Normal :17038) + data/mods/gen5/moves.ts:799-802 (basePower 60) + data/mods/gen7/moves.ts:883-886.
    'smellingsalts': dict(accuracy=100, basePower=60, type='Normal', category='Physical', pp=10, priority=0,
                          target='normal', flags={'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1}, drain=None,
                          secondaries=[], fns=['basePowerCallback', 'onHit']),
    # data/moves.ts:15058-15081 (accuracy 100 :15060, basePower 60 :15061, basePowerCallback :15062-15071, pp 10 :15075,
    # priority -4 :15076, flags :15077, type Fighting :15079) + data/mods/gen8/moves.ts:585-588 (isNonstandard null).
    'revenge': dict(accuracy=100, basePower=60, type='Fighting', category='Physical', pp=10, priority=-4,
                    target='normal', flags={'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1}, drain=None,
                    secondaries=[], fns=['basePowerCallback']),
    # data/moves.ts:20699-20750 (accuracy 100 :20701, basePower 50 :20702, pp 10 :20705, flags :20707, onModifyType
    # :20708-20726, type Normal :20748) + data/mods/gen3/moves.ts:664-686 (onModifyMove :666-685).
    'weatherball': dict(accuracy=100, basePower=50, type='Normal', category='Physical', pp=10, priority=0,
                        target='normal', flags={'protect': 1, 'mirror': 1, 'metronome': 1, 'bullet': 1}, drain=None,
                        secondaries=[], fns=['onModifyMove', 'onModifyType']),
}
# Boolean [M] field each member sets (gpu_engine/gated_moves.GatedMoveTable).
FIELD_OF = {'dreameater': 'dream_eater', 'snore': 'snore', 'fakeout': 'fake_out', 'smellingsalts': 'smelling_salts',
            'revenge': 'revenge', 'weatherball': 'weather_ball'}
MOVE_FIELDS = (*FIELD_OF.values(), 'flinch_chance')
TYPE_FIELDS = ('weather_type', 'special_type')
# Flinch secondary chance: data/moves.ts:5108-5111 (Fake Out), :17169-17172 (Snore).
FLINCH_CHANCE = {'fakeout': 100, 'snore': 30}
# Weather Ball's type by gpu_engine/weather.py id (NONE, RAIN, SUN, SAND, HAIL = 0..4): data/mods/gen3/moves.ts:667-683.
WEATHER_BALL_TYPE = ['_none', 'water', 'fire', 'rock', 'ice']
# data/mods/gen3/scripts.ts:5.
SPECIAL = {'fire', 'water', 'grass', 'ice', 'electric', 'dark', 'psychic', 'dragon'}


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Physical', pp=5,
                          accuracy=100, priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'innerfocus'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cell against the literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import gated_moves
        cls.gm = gated_moves
        cls.t = gated_moves.from_metadata(metadata(MOVES))

    def test_fields(self):
        self.assertEqual(set(self.t._fields), set(MOVE_FIELDS) | set(TYPE_FIELDS))

    def test_boolean_rows(self):
        for field in FIELD_OF.values():
            row = np.asarray(getattr(self.t, field))
            self.assertEqual(row.dtype, np.bool_, field)
            self.assertEqual(row.shape, (len(MOVES),), field)
            for move in MOVES:
                with self.subTest(field=field, move=move):
                    self.assertEqual(bool(row[MOVES.index(move)]), FIELD_OF.get(move) == field)

    def test_each_member_sets_exactly_one_boolean_field(self):
        for move in BATCH_MOVES:
            set_fields = [f for f in FIELD_OF.values() if bool(np.asarray(getattr(self.t, f))[MOVES.index(move)])]
            self.assertEqual(set_fields, [FIELD_OF[move]], move)

    def test_flinch_chance_row(self):
        row = np.asarray(self.t.flinch_chance)
        self.assertEqual(row.dtype, np.int32)
        self.assertEqual(row.tolist(), [FLINCH_CHANCE.get(m, 0) for m in MOVES])

    def test_weather_type_and_special_type(self):
        self.assertEqual(np.asarray(self.t.weather_type).tolist(), [0, 3, 2, 13, 6])   # water, fire, rock, ice
        self.assertEqual(np.asarray(self.t.weather_type).tolist(),
                         [0] + [TYPES.index(t) for t in WEATHER_BALL_TYPE[1:]])
        self.assertEqual(np.asarray(self.t.special_type).tolist(), [t in SPECIAL for t in TYPES])

    def test_module_constants_equal_the_simulator(self):
        gm = self.gm
        from gpu_engine import weather
        self.assertEqual((gm.DREAM_EATER, gm.SNORE, gm.FAKE_OUT, gm.SMELLING_SALTS, gm.REVENGE, gm.WEATHER_BALL),
                         BATCH_MOVES)
        self.assertEqual(gm.DREAM_EATER_DRAIN, (1, 2))                      # data/moves.ts:4265
        self.assertEqual(gm.FLINCH_CHANCE, FLINCH_CHANCE)
        self.assertEqual(gm.WEATHER_BALL_FACTOR, 2)                         # data/mods/gen3/moves.ts:684
        self.assertEqual(gm.DOUBLED_FACTOR, 2)                              # data/moves.ts:17024, :15068
        self.assertEqual(set(gm.SPECIAL_TYPES), SPECIAL)
        self.assertEqual({k: v for k, v in gm.WEATHER_BALL_TYPE.items()},
                         {weather.RAIN: 'water', weather.SUN: 'fire', weather.SAND: 'rock', weather.HAIL: 'ice'})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import gated_moves
        named = gated_moves.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = gated_moves.from_metadata(metadata(renamed))
        allowed = {field: {MOVES.index(m) for m in BATCH_MOVES if FIELD_OF[m] == field} for field in FIELD_OF.values()}
        allowed['flinch_chance'] = {MOVES.index(m) for m in FLINCH_CHANCE}
        for field in MOVE_FIELDS:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no gated cell
        for field in TYPE_FIELDS:                                    # type-indexed: independent of move names
            self.assertEqual(np.asarray(getattr(named, field)).tolist(), np.asarray(getattr(other, field)).tolist())


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    if key == 'fns':
                        self.assertEqual(sorted(f['fns']['move']), value)
                    else:
                        self.assertEqual(f[key], value, key)
                self.assertIsNone(f['damage'])
                self.assertFalse(f['ohko'])
                self.assertIsNone(f['multihit'])

    def test_flinch_rows_equal_the_simulator_secondaries(self):
        for move in BATCH_MOVES:
            with self.subTest(move=move):
                secs = self.facts[move]['secondaries']
                want = [FLINCH(FLINCH_CHANCE[move])] if move in FLINCH_CHANCE else []
                self.assertEqual(secs, want)

    def test_dream_eater_drain_equals_the_simulator(self):
        from gpu_engine import gated_moves
        self.assertEqual(list(gated_moves.DREAM_EATER_DRAIN), self.facts['dreameater']['drain'])

    def test_table_over_the_gen3_move_list(self):
        from gpu_engine import gated_moves
        moves = ['_none'] + sorted(self.facts)
        t = gated_moves.from_metadata(metadata(moves))
        for field in FIELD_OF.values():
            got = {moves[i] for i in np.flatnonzero(np.asarray(getattr(t, field)))}
            self.assertEqual(got, {m for m, f in FIELD_OF.items() if f == field}, field)
        got = {moves[i]: int(v) for i, v in enumerate(np.asarray(t.flinch_chance)) if v}
        self.assertEqual(got, FLINCH_CHANCE)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case, against the simulator handlers worked by hand."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import gated_moves, mechanics, weather
        cls.j, cls.gm, cls.m, cls.w = j, gated_moves, mechanics, weather
        cls.t = gated_moves.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def bools(self, values):
        return self.j.asarray(values, bool)

    # Snore: sleepUsable data/moves.ts:17165; onTry :17166-17168.
    def test_snore_is_sleep_usable_and_sleep_talk_is_not_added(self):
        got = np.asarray(self.gm.sleep_usable(self.t, self.mv('snore', 'sleeptalk', 'tackle', 'fakeout')))
        self.assertEqual(got.tolist(), [True, False, False, False])

    def test_snore_fails_unless_the_user_sleeps(self):
        m = self.m
        moves = self.mv('snore', 'snore', 'snore', 'snore', 'tackle')
        status = self.arr([m.SLP, m.NONE, m.PAR, m.FRZ, m.NONE])
        got = np.asarray(self.gm.snore_fails(self.t, moves, status))
        self.assertEqual(got.tolist(), [False, True, True, True, False])

    # Fake Out: data/moves.ts:5103 `activeMoveActions > 1`; reset sim/battle-actions.ts:158, increment :274.
    def test_fake_out_fails_after_the_first_move_action(self):
        moves = self.mv('fakeout', 'fakeout', 'fakeout', 'tackle')
        got = np.asarray(self.gm.fake_out_fails(self.t, moves, self.arr([1, 2, 5, 9])))
        self.assertEqual(got.tolist(), [False, True, True, False])

    def test_move_action_count_follows_run_move_not_turns(self):
        """Lane 0: enters, moves on turn 1 (Fake Out works), turn 2 fails. Lane 1: enters, its turn-1 move is cancelled
        by a Gen 3 faint (sim/battle.ts:2655-2664, no runMove), so on turn 2 (active_turns 2) Fake Out still works.
        Lane 2: a fully paralysed turn 1 is still a runMove (the increment precedes BeforeMove), so turn 2 fails."""
        gm = self.gm
        count = gm.reset_move_actions(self.arr([7, 7, 7]), self.bools([True, True, True]))
        self.assertEqual(np.asarray(count).tolist(), [0, 0, 0])
        count = gm.count_move_action(count, self.bools([True, False, True]))          # turn 1
        self.assertEqual(np.asarray(gm.fake_out_fails(self.t, self.mv('fakeout', 'fakeout', 'fakeout'),
                                                      count)).tolist()[0], False)
        count = gm.count_move_action(count, self.bools([True, True, True]))           # turn 2
        self.assertEqual(np.asarray(count).tolist(), [2, 1, 2])
        got = np.asarray(gm.fake_out_fails(self.t, self.mv('fakeout', 'fakeout', 'fakeout'), count))
        self.assertEqual(got.tolist(), [True, False, True])

    def test_intercepted_pursuit_does_not_count_so_fake_out_then_works(self):
        """Gen 3 switch-time Pursuit is NOT a runMove: the gen3 condition's onFoeBeforeSwitchOut cancels the user's
        queued move (data/mods/gen3/moves.ts:494, sim/battle-queue.ts:345-353) and runs Pursuit through useMove
        (data/mods/gen3/moves.ts:513-519), so runMove's increment (sim/battle-actions.ts:274) never happens for it.

        Both lanes: the user enters (switchIn sets 0, sim/battle-actions.ts:158) and on turn 1 selects Pursuit.
        Lane 0: the foe switches out, Pursuit intercepts (useMove only): ran=False, count stays 0. On turn 2 Fake Out's
        runMove makes it 1, and onTry `activeMoveActions > 1` (data/moves.ts:5103) is 1 > 1 = false: Fake Out WORKS.
        Lane 1 (control): the foe stays in, Pursuit runs as an ordinary runMove: count 1; turn 2's Fake Out makes it 2,
        2 > 1: Fake Out FAILS. Counting the interception (the retracted ruling) would make lane 0 fail as well."""
        gm = self.gm
        count = gm.reset_move_actions(self.arr([4, 4]), self.bools([True, True]))      # switch-in
        count = gm.count_move_action(count, self.bools([False, True]))                # turn 1: intercepted / ordinary
        self.assertEqual(np.asarray(count).tolist(), [0, 1])
        count = gm.count_move_action(count, self.bools([True, True]))                 # turn 2: Fake Out's runMove
        self.assertEqual(np.asarray(count).tolist(), [1, 2])
        got = np.asarray(gm.fake_out_fails(self.t, self.mv('fakeout', 'fakeout'), count))
        self.assertEqual(got.tolist(), [False, True])

    def test_reset_only_touches_entrants(self):
        got = np.asarray(self.gm.reset_move_actions(self.arr([[3, 1], [2, 0]]), self.bools([[False, True], [True, False]])))
        self.assertEqual(got.tolist(), [[3, 0], [0, 0]])

    def test_try_fails_combines_both_gates(self):
        m = self.m
        moves = self.mv('snore', 'snore', 'fakeout', 'fakeout', 'tackle')
        got = np.asarray(self.gm.try_fails(self.t, moves, user_status=self.arr([m.NONE, m.SLP, m.SLP, m.NONE, m.NONE]),
                                           move_actions=self.arr([1, 2, 1, 2, 2])))
        self.assertEqual(got.tolist(), [True, False, False, True, False])

    # Dream Eater: data/mods/gen4/moves.ts:377-379.
    def test_dream_eater_needs_a_sleeping_target_without_substitute(self):
        m = self.m
        moves = self.mv('dreameater', 'dreameater', 'dreameater', 'dreameater', 'tackle', 'gigadrain')
        status = self.arr([m.SLP, m.NONE, m.SLP, m.PAR, m.NONE, m.NONE])
        sub = self.arr([0, 0, 25, 0, 0, 0])
        got = np.asarray(self.gm.dream_eater_immune(self.t, moves, status, sub))
        self.assertEqual(got.tolist(), [False, True, True, True, False, False])

    def test_dream_eater_drain_denominator(self):
        """The denominator alone (data/moves.ts:4265); the HP direction is tested in the Liquid Ooze tests below."""
        moves = self.mv('dreameater', 'gigadrain', 'tackle')
        got = np.asarray(self.gm.drain_den(self.t, moves, self.arr([0, 2, 0])))
        self.assertEqual(got.tolist(), [2, 2, 0])
        self.assertEqual(got.dtype, np.int32)

    # Liquid Ooze: data/mods/gen4/abilities.ts:276-282, `this.activeMove?.id !== 'dreameater'` at :279.
    def test_liquid_ooze_exempt_marks_only_dream_eater(self):
        got = np.asarray(self.gm.liquid_ooze_exempt(self.t, self.mv('dreameater', 'gigadrain', 'tackle', 'snore')))
        self.assertEqual(got.tolist(), [True, False, False, False])

    def test_dream_eater_heals_against_liquid_ooze_and_other_drains_are_reversed(self):
        """Each lane: user HP / max HP, drain amount, target has Liquid Ooze. Dream Eater heals (capped at max HP);
        Giga Drain against Liquid Ooze loses the same amount (floored at 0, even at full HP)."""
        m = self.m
        from gpu_engine import damage_moves
        # 80 damage dealt to the Pokemon: drain floor(80 / 2) = 40 (damage_moves.drain_amount, sim/battle.ts gen<=4).
        self.assertEqual(int(damage_moves.drain_amount(self.arr(80), self.j.asarray(False))), 40)
        # The Dream Eater lanes' target sleeps with no Substitute, so the move is not immune (it lands and drains).
        self.assertEqual(np.asarray(self.gm.dream_eater_immune(self.t, self.mv('dreameater'), self.arr([m.SLP]),
                                                               self.arr([0]))).tolist(), [False])
        moves = self.mv('dreameater', 'gigadrain', 'gigadrain', 'dreameater', 'dreameater', 'gigadrain',
                        'dreameater', 'gigadrain')
        hp = self.arr([100, 100, 100, 100, 190, 30, 100, 200])
        max_hp = self.arr([200] * 8)
        drain = self.arr([40] * 8)
        drained = self.bools([True, True, True, True, True, True, False, True])
        ooze = self.bools([True, True, False, False, True, True, True, True])
        new_hp, reversed_ = self.gm.drain_hp(self.t, moves, hp, max_hp, drain, drained=drained,
                                             target_liquid_ooze=ooze)
        # lane 0 Dream Eater vs Ooze heals 100 -> 140; lane 1 Giga Drain vs Ooze 100 -> 60; lane 2 Giga Drain no Ooze
        # 100 -> 140; lane 3 Dream Eater no Ooze 100 -> 140; lane 4 Dream Eater vs Ooze capped 190 -> 200; lane 5
        # Giga Drain vs Ooze floored 30 -> 0; lane 6 no drain (e.g. immune) unchanged; lane 7 Giga Drain vs Ooze at
        # full HP 200 -> 160.
        self.assertEqual(np.asarray(new_hp).tolist(), [140, 60, 140, 140, 200, 0, 100, 160])
        self.assertEqual(np.asarray(reversed_).tolist(), [False, True, False, False, False, True, False, True])
        self.assertEqual(np.asarray(new_hp).dtype, np.int32)
        got = self.gm.ooze_reverses(self.t, self.mv('dreameater', 'gigadrain'), self.bools([True, True]),
                                    self.bools([True, True]))
        self.assertEqual(np.asarray(got).tolist(), [False, True])

    # Smelling Salts data/moves.ts:17022-17025; Revenge data/moves.ts:15063-15069.
    def test_power_doubles_on_the_gate(self):
        m = self.m
        moves = self.mv('smellingsalts', 'smellingsalts', 'smellingsalts', 'revenge', 'revenge', 'tackle', 'facade')
        base = self.arr([60, 60, 60, 60, 60, 40, 70])
        status = self.arr([m.PAR, m.NONE, m.SLP, m.PAR, m.NONE, m.PAR, m.PAR])
        damaged = self.bools([True, True, False, False, True, True, True])
        got = np.asarray(self.gm.power(self.t, moves, base, target_status=status, damaged_by_target=damaged))
        self.assertEqual(got.tolist(), [120, 60, 60, 60, 120, 40, 70])
        self.assertEqual(got.dtype, np.int32)

    def test_revenge_record(self):
        """attackedBy damage > 0 (data/moves.ts:15064): HP lost on the Pokemon by the last hit; a Substitute hit records
        0 (sim/battle-actions.ts:1123-1125, :1436; sim/pokemon.ts:939), as does a landed hit taking no HP (Endure)."""
        gm = self.gm
        landed = self.bools([True, True, True, False, True])
        hits_sub = self.bools([False, True, False, False, False])
        dealt = self.arr([30, 30, 0, 30, 1])
        mask = gm.damaged_by_move(landed, hits_sub, dealt)
        self.assertEqual(np.asarray(mask).tolist(), [True, False, False, False, True])
        record = self.j.zeros((5, 2), bool)
        record = gm.record_damage(record, self.arr([1, 1, 0, 0, 0]), mask)
        self.assertEqual(np.asarray(record).tolist(),
                         [[False, True], [False, False], [False, False], [False, False], [True, False]])
        # A later non-damaging entry never clears an earlier one (attackedBy.some).
        record = gm.record_damage(record, self.arr([1, 1, 0, 0, 0]), self.bools([False] * 5))
        self.assertEqual(np.asarray(record)[:, 1].tolist(), [True, False, False, False, False])
        record = gm.record_damage(record, 0, self.bools([True, False, False, False, False]))   # scalar side
        self.assertEqual(np.asarray(record)[0].tolist(), [True, True])

    def test_smelling_salts_cures_paralysis_on_the_pokemon(self):
        m = self.m
        moves = self.mv('smellingsalts', 'smellingsalts', 'smellingsalts', 'smellingsalts', 'smellingsalts',
                        'smellingsalts', 'tackle')
        status = self.arr([m.PAR, m.PAR, m.PAR, m.PAR, m.SLP, m.PAR, m.PAR])
        counter = self.arr([0, 0, 0, 0, 3, 0, 0])
        landed = self.bools([True, True, True, False, True, True, True])
        hits_sub = self.bools([False, True, False, False, False, False, False])
        hp = self.arr([50, 50, 0, 50, 50, 1, 50])
        new_status, new_counter, cured = self.gm.smelling_salts_cure(self.t, moves, status, counter, landed=landed,
                                                                     hits_sub=hits_sub, target_hp=hp)
        # lane 1 Substitute, lane 2 KO (cureStatus needs hp), lane 3 missed, lane 4 not par, lane 5 Endure-held 1 HP.
        self.assertEqual(np.asarray(cured).tolist(), [True, False, False, False, False, True, False])
        self.assertEqual(np.asarray(new_status).tolist(), [m.NONE, m.PAR, m.PAR, m.PAR, m.SLP, m.NONE, m.PAR])
        self.assertEqual(np.asarray(new_counter).tolist(), [0, 0, 0, 0, 3, 0, 0])

    # Weather Ball: data/mods/gen3/moves.ts:666-685.
    def test_weather_ball_type_category_and_power(self):
        w = self.w
        weathers = [w.NONE, w.RAIN, w.SUN, w.SAND, w.HAIL]
        moves = self.mv(*['weatherball'] * 5)
        power, typ, physical = self.gm.weather_ball(self.t, moves, self.arr([50] * 5), self.arr([1] * 5),
                                                    self.bools([True] * 5), self.arr(weathers))
        self.assertEqual(np.asarray(power).tolist(), [50, 100, 100, 100, 100])
        self.assertEqual([TYPES[i] for i in np.asarray(typ)], ['normal', 'water', 'fire', 'rock', 'ice'])
        self.assertEqual(np.asarray(physical).tolist(), [True, False, False, True, False])

    def test_weather_ball_leaves_other_moves(self):
        w = self.w
        moves = self.mv('surf', 'tackle', 'hiddenpower')
        power, typ, physical = self.gm.weather_ball(self.t, moves, self.arr([95, 35, 70]), self.arr([3, 1, 2]),
                                                    self.bools([False, True, False]), self.arr([w.RAIN, w.SUN, w.HAIL]))
        self.assertEqual(np.asarray(power).tolist(), [95, 35, 70])
        self.assertEqual(np.asarray(typ).tolist(), [3, 1, 2])
        self.assertEqual(np.asarray(physical).tolist(), [False, True, False])

    def test_with_flinch_rows(self):
        Sec = collections.namedtuple('Sec', ['chance', 'status', 'flinch'])
        n = len(MOVES)
        chance = np.zeros(n, np.int32); chance[MOVES.index('headbutt')] = 30
        flinch = np.zeros(n, bool); flinch[MOVES.index('headbutt')] = True
        sec = Sec(self.j.asarray(chance), self.j.zeros(n, self.j.int32), self.j.asarray(flinch))
        got = self.gm.with_flinch_rows(sec, self.t)
        want_chance = chance.copy(); want_chance[MOVES.index('fakeout')] = 100; want_chance[MOVES.index('snore')] = 30
        want_flinch = flinch.copy(); want_flinch[MOVES.index('fakeout')] = True; want_flinch[MOVES.index('snore')] = True
        self.assertEqual(np.asarray(got.chance).tolist(), want_chance.tolist())
        self.assertEqual(np.asarray(got.flinch).tolist(), want_flinch.tolist())
        self.assertEqual(np.asarray(got.status).tolist(), [0] * n)          # other fields untouched
        clash = chance.copy(); clash[MOVES.index('snore')] = 10
        with self.assertRaises(ValueError):
            self.gm.with_flinch_rows(Sec(self.j.asarray(clash), self.j.zeros(n, self.j.int32),
                                         self.j.asarray(flinch)), self.t)

    def test_jit_and_batched_shapes(self):
        import jax
        m, w = self.m, self.w
        fn = jax.jit(lambda mv, bp, ty, ph, we, st, dm: (
            self.gm.weather_ball(self.t, mv, self.gm.power(self.t, mv, bp, target_status=st, damaged_by_target=dm),
                                 ty, ph, we)))
        power, typ, physical = fn(self.mv('weatherball', 'smellingsalts', 'revenge'), self.arr([50, 60, 60]),
                                  self.arr([1, 1, 7]), self.bools([True, True, True]),
                                  self.arr([w.SUN, w.SUN, w.NONE]), self.arr([m.NONE, m.PAR, m.NONE]),
                                  self.bools([False, False, True]))
        self.assertEqual(np.asarray(power).tolist(), [100, 120, 120])
        self.assertEqual(np.asarray(typ).tolist(), [2, 1, 7])
        self.assertEqual(np.asarray(physical).tolist(), [False, True, True])
        self.assertEqual(power.shape, (3,))


if __name__ == '__main__':
    unittest.main()
