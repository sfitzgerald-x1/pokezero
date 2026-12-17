"""Gen 3 batch M05-mod: the side-condition module gpu_engine/side_conditions.py (Reflect, Light Screen, Mist,
Safeguard; Brick Break's screen removal).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module constants against the simulator's numbers, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  side-condition rows over the whole Gen 3 move list;
- behaviour: 5-turn counters including the setting turn, failure on re-use, the Gen 3 halving through
  mechanics.gen3_damage(screen=...), the crit and self-hit bypass, Brick Break's removal before its own damage,
  the Safeguard status / confusion gates and Mist's negative-only drop gate.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('reflect', 'lightscreen', 'mist', 'safeguard', 'brickbreak')
OTHER_MOVES = ('tackle', 'crosschop', 'thunderwave', 'growl', 'wish', 'spikes', 'protect')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

_STATUS_FLAGS = {'snatch': 1, 'metronome': 1}
# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones; an inherited
# `condition` is merged field by field, sim/dex.ts:737-744).
SIMULATOR = {
    # data/moves.ts:14847-14887 (accuracy true :14849, pp 20 :14853, flags :14855, sideCondition :14856, target
    # :14883, type :14884); condition: data/mods/gen5/moves.ts:703 then data/mods/gen4/moves.ts:1126-1143
    # (onAnyModifyDamage undefined :1130, onAnyModifyDamagePhase1 :1131).
    'reflect': dict(sideCondition='reflect', category='Status', basePower=0, accuracy=True, pp=20, priority=0,
                    target='allySide', type='Psychic', flags=_STATUS_FLAGS,
                    condition_fns=['durationCallback', 'onAnyModifyDamagePhase1', 'onSideEnd', 'onSideStart'],
                    move_fns=[]),
    # data/moves.ts:10322-10361 (pp 30 :10328, sideCondition :10331, type :10359); data/mods/gen4/moves.ts:745-762.
    'lightscreen': dict(sideCondition='lightscreen', category='Status', basePower=0, accuracy=True, pp=30,
                        priority=0, target='allySide', type='Psychic', flags=_STATUS_FLAGS,
                        condition_fns=['durationCallback', 'onAnyModifyDamagePhase1', 'onSideEnd', 'onSideStart'],
                        move_fns=[]),
    # data/moves.ts:12081-12122 (pp 30 :12087, sideCondition :12090, onTryBoost :12093, type :12119);
    # data/mods/gen4/moves.ts:934-941 (residual order only).
    'mist': dict(sideCondition='mist', category='Status', basePower=0, accuracy=True, pp=30, priority=0,
                 target='allySide', type='Ice', flags=_STATUS_FLAGS,
                 condition_fns=['onSideEnd', 'onSideStart', 'onTryBoost'], move_fns=[]),
    # data/moves.ts:15579-15634 (pp 25 :15585, sideCondition :15588, onSetStatus :15598, onTryAddVolatile :15610,
    # type :15632); data/mods/gen4/moves.ts:1174-1181 (residual order only).
    'safeguard': dict(sideCondition='safeguard', category='Status', basePower=0, accuracy=True, pp=25, priority=0,
                      target='allySide', type='Normal', flags=_STATUS_FLAGS,
                      condition_fns=['durationCallback', 'onSetStatus', 'onSideEnd', 'onSideStart',
                                     'onTryAddVolatile'], move_fns=[]),
    # data/moves.ts:1825-1843 (accuracy 100 :1827, basePower 75 :1828, pp 15 :1831, flags :1833, target :1840,
    # type :1841); onTryHit replaced by data/mods/gen3/moves.ts:107-115 (no Aurora Veil).
    'brickbreak': dict(sideCondition=None, category='Physical', basePower=75, accuracy=100, pp=15, priority=0,
                       target='normal', type='Fighting',
                       flags={'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1},
                       condition_fns=[], move_fns=['onTryHit']),
}
# condition.duration: data/moves.ts:14858, :10333, :12092, :15590 (Light Clay and Persistent do not exist in Gen 3:
# data/items.ts:3472 gen 4; data/abilities.ts:5711 CAP).
DURATION = 5
# onSideResidualOrder: data/mods/gen4/moves.ts:1140 (Reflect 1), :759 (Light Screen 2), :938 (Mist 3),
# :1178 (Safeguard 4).
RESIDUAL_ORDER = {'reflect': 1, 'lightscreen': 2, 'mist': 3, 'safeguard': 4}


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=20,
                          accuracy=100, priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import side_conditions as sc
        cls.sc = sc
        cls.t = sc.from_metadata(metadata(MOVES))

    def test_set_rows(self):
        sc = self.sc
        code = {'reflect': sc.REFLECT, 'lightscreen': sc.LIGHT_SCREEN, 'mist': sc.MIST, 'safeguard': sc.SAFEGUARD}
        row = np.asarray(self.t.sets)
        for move in MOVES:
            with self.subTest(move=move):
                side = SIMULATOR.get(move, {}).get('sideCondition')
                self.assertEqual(int(row[MOVES.index(move)]), code[side] if side else sc.NONE)
        self.assertEqual(row.dtype, np.int32)
        self.assertEqual(row.shape, (len(MOVES),))

    def test_brick_break_row(self):
        row = np.asarray(self.t.brick_break)
        self.assertEqual(row.tolist(), [m == 'brickbreak' for m in MOVES])
        self.assertEqual(row.dtype, np.bool_)

    def test_module_constants_equal_the_simulator(self):
        sc = self.sc
        self.assertEqual(sc.DURATION, DURATION)
        self.assertEqual({k: v for k, v in sc.SET_MOVES.items()},
                         {'reflect': sc.REFLECT, 'lightscreen': sc.LIGHT_SCREEN, 'mist': sc.MIST,
                          'safeguard': sc.SAFEGUARD})
        self.assertEqual(set(sc.SET_MOVES), {m for m, f in SIMULATOR.items() if f['sideCondition']})
        self.assertEqual(sc.BRICK_BREAK, 'brickbreak')
        self.assertEqual({name: sc.RESIDUAL_ORDER[code] for name, code in sc.SET_MOVES.items()}, RESIDUAL_ORDER)
        # The counters tick in residual order: SideCounters' field order is Reflect, Light Screen, Mist, Safeguard.
        self.assertEqual(sc.SideCounters._fields, ('reflect', 'light_screen', 'mist', 'safeguard'))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import side_conditions as sc
        named = sc.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = sc.from_metadata(metadata(renamed))
        allowed = {'sets': {MOVES.index(m) for m in ('reflect', 'lightscreen', 'mist', 'safeguard')},
                   'brick_break': {MOVES.index('brickbreak')}}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                 # unknown names carry no side-condition cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals and rows against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof, side_conditions as sc
        cls.sc = sc
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = sc.from_metadata(metadata(cls.moves))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key in ('sideCondition', 'category', 'basePower', 'accuracy', 'pp', 'priority', 'target', 'type',
                            'flags'):
                    self.assertEqual(f[key], want[key], key)
                self.assertEqual(f['fns']['condition'], want['condition_fns'])
                self.assertEqual(f['fns']['move'], want['move_fns'])

    def test_set_row_is_exactly_the_four_side_conditions(self):
        """Over the whole Gen 3 move list, `sets` is nonzero exactly for these four of the simulator's
        sideCondition moves; the others (Spikes, which the engine already has) stay NONE."""
        sc = self.sc
        row = np.asarray(self.all.sets)
        for i, move in enumerate(self.moves[1:], start=1):
            with self.subTest(move=move):
                side = self.facts[move]['sideCondition']
                want = sc.SET_MOVES.get(side, sc.NONE) if side else sc.NONE
                self.assertEqual(int(row[i]), want)
        with_side = {m for m, f in self.facts.items() if f['sideCondition']}
        self.assertTrue(set(sc.SET_MOVES) <= with_side)
        self.assertEqual(with_side - set(sc.SET_MOVES), {'spikes'})

    def test_brick_break_is_the_only_screen_breaker(self):
        row = np.asarray(self.all.brick_break)
        self.assertEqual([m for i, m in enumerate(self.moves) if row[i]], ['brickbreak'])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one battle per lane."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics, side_conditions as sc
        cls.j, cls.m, cls.sc = j, mechanics, sc
        cls.t = sc.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def counters(self, reflect=None, light_screen=None, mist=None, safeguard=None, *, b):
        z = [[0, 0]] * b
        return self.sc.SideCounters(*(self.arr(v if v is not None else z)
                                      for v in (reflect, light_screen, mist, safeguard)))

    def lists(self, counters):
        return [np.asarray(c).tolist() for c in counters]

    # ---- set and expiry ----------------------------------------------------------------------------------------

    def test_set_starts_at_five_on_the_users_side(self):
        sc = self.sc
        c = sc.empty_counters(4)
        out = sc.set_condition(self.t, c, self.mv('reflect', 'lightscreen', 'mist', 'safeguard'), 1,
                               eligible=self.arr([True] * 4, bool))
        self.assertEqual(self.lists(out.counters), [
            [[0, 5], [0, 0], [0, 0], [0, 0]],
            [[0, 0], [0, 5], [0, 0], [0, 0]],
            [[0, 0], [0, 0], [0, 5], [0, 0]],
            [[0, 0], [0, 0], [0, 0], [0, 5]]])
        self.assertEqual(np.asarray(out.started).tolist(), [True] * 4)
        self.assertFalse(np.asarray(out.failed).any())

    def test_set_with_per_lane_side(self):
        sc = self.sc
        out = sc.set_condition(self.t, sc.empty_counters(2), self.mv('reflect', 'reflect'), self.arr([0, 1]),
                               eligible=self.arr([True, True], bool))
        self.assertEqual(np.asarray(out.counters.reflect).tolist(), [[5, 0], [0, 5]])

    def test_reuse_while_active_fails_and_keeps_the_counter(self):
        """No onSideRestart: addSideCondition returns false (sim/side.ts:424-425); the duration is not refreshed."""
        sc = self.sc
        c = self.counters(reflect=[[2, 0], [0, 0], [0, 3]], mist=[[0, 0], [1, 0], [0, 0]], b=3)
        out = sc.set_condition(self.t, c, self.mv('reflect', 'reflect', 'reflect'), 0,
                               eligible=self.arr([True, True, True], bool))
        self.assertEqual(np.asarray(out.counters.reflect).tolist(), [[2, 0], [5, 0], [5, 3]])
        self.assertEqual(np.asarray(out.counters.mist).tolist(), [[0, 0], [1, 0], [0, 0]])  # other kinds untouched
        self.assertEqual(np.asarray(out.started).tolist(), [False, True, True])
        self.assertEqual(np.asarray(out.failed).tolist(), [True, False, False])

    def test_ineligible_and_other_moves_change_nothing(self):
        sc = self.sc
        c = sc.empty_counters(3)
        out = sc.set_condition(self.t, c, self.mv('reflect', 'tackle', 'brickbreak'), 0,
                               eligible=self.arr([False, True, True], bool))
        self.assertEqual(self.lists(out.counters), self.lists(c))
        self.assertFalse(np.asarray(out.started).any())
        self.assertFalse(np.asarray(out.failed).any())

    def test_lasts_the_setting_turn_and_four_more(self):
        """duration 5 at set; each Residual decrements and removes at 0 (sim/battle.ts:530-537): up during the
        setting turn's and the next four turns' moves, gone after the fifth residual."""
        sc = self.sc
        c = sc.set_condition(self.t, sc.empty_counters(1), self.mv('lightscreen'), 0,
                             eligible=self.arr([True], bool)).counters
        on = self.arr([True], bool)
        seen = []
        for turn in range(5):
            seen.append(bool(np.asarray(sc.screen_flag(c, 0, self.arr([False], bool)))[0]))
            tick = sc.residual_tick(c, eligible=on)
            c = tick.counters
            self.assertEqual(bool(np.asarray(tick.ended.light_screen)[0, 0]), turn == 4, turn)
        self.assertEqual(seen, [True] * 5)
        self.assertEqual(np.asarray(c.light_screen).tolist(), [[0, 0]])
        self.assertFalse(bool(np.asarray(sc.screen_flag(c, 0, self.arr([False], bool)))[0]))
        # A further residual does nothing (no negative counter, no second -sideend).
        tick = sc.residual_tick(c, eligible=on)
        self.assertEqual(np.asarray(tick.counters.light_screen).tolist(), [[0, 0]])
        self.assertFalse(np.asarray(tick.ended.light_screen).any())

    def test_residual_ticks_all_four_on_both_sides_and_respects_eligible(self):
        sc = self.sc
        c = self.counters(reflect=[[5, 1], [5, 1]], light_screen=[[0, 2], [0, 2]], mist=[[1, 0], [1, 0]],
                          safeguard=[[3, 4], [3, 4]], b=2)
        tick = sc.residual_tick(c, eligible=self.arr([True, False], bool))
        self.assertEqual(self.lists(tick.counters), [
            [[4, 0], [5, 1]], [[0, 1], [0, 2]], [[0, 0], [1, 0]], [[2, 3], [3, 4]]])
        self.assertEqual(self.lists(tick.ended), [
            [[False, True], [False, False]], [[False, False], [False, False]],
            [[True, False], [False, False]], [[False, False], [False, False]]])

    # ---- screens in the damage formula ---------------------------------------------------------------------------

    def damage(self, *, physical, critical, screen):
        """Level 50, 80 BP, Atk/SpA 100 vs Def/SpD 100, neutral, no STAB, top roll. Base damage
        floor(floor(22*80*100/100)/50) = 35 (odd, so the halving's floor shows)."""
        j, m = self.j, self.m
        n = len(physical)
        return np.asarray(m.gen3_damage(level=j.asarray([50] * n), power=j.asarray([80] * n),
                                        attack=j.asarray([100] * n), defense=j.asarray([100] * n),
                                        physical=j.asarray(physical), critical=j.asarray(critical),
                                        screen=screen, roll=j.asarray([100] * n))).tolist()

    def test_gen3_halving_through_gen3_damage(self):
        """ModifyDamagePhase1 x0.5 (data/mods/gen4/moves.ts:1136, :755) before +2 (data/mods/gen3/scripts.ts:64,82):
        35 -> 17 (Q12 0.5 rounds 17.5 down), +2 = 19; unscreened 35 + 2 = 37."""
        sc = self.sc
        c = self.counters(reflect=[[0, 3], [0, 3], [0, 0], [0, 0]], light_screen=[[0, 0], [0, 0], [0, 3], [0, 3]], b=4)
        physical = [True, False, False, True]
        flag = sc.screen_flag(c, 1, self.arr(physical, bool))
        self.assertEqual(np.asarray(flag).tolist(), [True, False, True, False])  # Reflect: Physical; LS: Special
        self.assertEqual(self.damage(physical=physical, critical=[False] * 4, screen=flag), [19, 37, 19, 37])

    def test_screen_is_the_defenders_side_only(self):
        sc = self.sc
        c = self.counters(reflect=[[5, 0]], light_screen=[[5, 0]], b=1)
        self.assertEqual(np.asarray(sc.screen_flag(c, 1, self.arr([True], bool))).tolist(), [False])
        self.assertEqual(np.asarray(sc.screen_flag(c, 0, self.arr([True], bool))).tolist(), [True])

    def test_crit_ignores_the_screen(self):
        """`!target.getMoveHitData(move).crit` (data/mods/gen4/moves.ts:1133, :752): 35 + 2 = 37, x2 = 74 either way."""
        sc = self.sc
        c = self.counters(reflect=[[0, 5], [0, 0]], b=2)
        flag = sc.screen_flag(c, 1, self.arr([True, True], bool))
        self.assertEqual(np.asarray(flag).tolist(), [True, False])
        self.assertEqual(self.damage(physical=[True, True], critical=[True, True], screen=flag), [74, 74])

    def test_confusion_self_hit_is_not_halved(self):
        """target === source fails the screen's first test (data/mods/gen4/moves.ts:1132)."""
        sc = self.sc
        c = self.counters(reflect=[[5, 5]], b=1)
        got = sc.screen_flag(c, 0, self.arr([True], bool), self_hit=self.arr([True], bool))
        self.assertEqual(np.asarray(got).tolist(), [False])

    # ---- Brick Break ---------------------------------------------------------------------------------------------

    def test_brick_break_removes_both_screens_on_the_foe_side_only(self):
        """data/mods/gen3/moves.ts:111-113: Reflect and Light Screen of source.side.foe; Mist and Safeguard stay."""
        sc = self.sc
        c = self.counters(reflect=[[3, 4], [0, 0]], light_screen=[[2, 5], [0, 1]], mist=[[0, 5], [0, 0]],
                          safeguard=[[0, 2], [0, 0]], b=2)
        out = sc.brick_break(self.t, c, self.mv('brickbreak', 'brickbreak'), 1, eligible=self.arr([True, True], bool))
        self.assertEqual(self.lists(out.counters), [
            [[3, 0], [0, 0]], [[2, 0], [0, 0]], [[0, 5], [0, 0]], [[0, 2], [0, 0]]])
        self.assertEqual(np.asarray(out.removed_reflect).tolist(), [True, False])
        self.assertEqual(np.asarray(out.removed_light_screen).tolist(), [True, True])

    def test_brick_break_needs_a_landed_non_immune_hit(self):
        """Its own onTryHit runs in spreadMoveHit (sim/battle-actions.ts:1105) after accuracy, Protect / Wonder Guard
        (runEvent TryHit) and the Ghost immunity return (data/mods/gen3/scripts.ts:386-401): ineligible lanes keep
        the screens; other moves never remove them."""
        sc = self.sc
        c = self.counters(reflect=[[0, 5]] * 3, light_screen=[[0, 5]] * 3, b=3)
        out = sc.brick_break(self.t, c, self.mv('brickbreak', 'crosschop', 'tackle'), 1,
                             eligible=self.arr([False, True, True], bool))
        self.assertEqual(self.lists(out.counters), self.lists(c))
        self.assertFalse(np.asarray(out.removed_reflect).any())
        self.assertFalse(np.asarray(out.removed_light_screen).any())

    def test_brick_breaks_own_hit_is_not_halved(self):
        """The removal precedes damage, so the step's damage screen is off for Brick Break (and on for Cross Chop)."""
        sc = self.sc
        c = self.counters(reflect=[[0, 5], [0, 5]], b=2)
        flag = sc.damage_screen(self.t, c, self.mv('brickbreak', 'crosschop'), 1, self.arr([True, True], bool))
        self.assertEqual(np.asarray(flag).tolist(), [False, True])
        self.assertEqual(self.damage(physical=[True, True], critical=[False, False], screen=flag), [37, 19])

    # ---- Safeguard -----------------------------------------------------------------------------------------------

    def test_safeguard_blocks_foe_caused_status(self):
        """onSetStatus returns null when target !== source (data/moves.ts:15602-15607); message only for Synchronize
        or a move without secondaries (:15604)."""
        sc = self.sc
        kinds = [sc.EFFECT_MOVE, sc.EFFECT_MOVE_SECONDARY, sc.EFFECT_SYNCHRONIZE, sc.EFFECT_ABILITY]
        c = self.counters(safeguard=[[4, 0]] * 4, b=4)
        g = sc.status_gate(c, 0, other_mon=self.arr([True] * 4, bool), effect_kind=self.arr(kinds))
        self.assertEqual(np.asarray(g.blocked).tolist(), [True] * 4)
        self.assertEqual(np.asarray(g.announced).tolist(), [True, False, True, False])

    def test_safeguard_does_not_block_self_caused_yawn_sleep_or_the_other_side(self):
        """Self-caused (Rest: target === source), the Yawn condition's sleep (:15600), and a target on the side
        without Safeguard are not blocked."""
        sc = self.sc
        c = self.counters(safeguard=[[4, 0]] * 3, b=3)
        g = sc.status_gate(c, self.arr([0, 0, 1]), other_mon=self.arr([False, True, True], bool),
                           effect_kind=self.arr([sc.EFFECT_MOVE, sc.EFFECT_YAWN, sc.EFFECT_MOVE]))
        self.assertFalse(np.asarray(g.blocked).any())
        self.assertFalse(np.asarray(g.announced).any())

    def test_safeguard_blocks_foe_caused_confusion_and_yawn_volatiles(self):
        """onTryAddVolatile (data/moves.ts:15610-15617): confusion and yawn when target !== source; message only for
        a move without secondaries; a self-caused confusion (lock-move fatigue) is not blocked."""
        sc = self.sc
        c = self.counters(safeguard=[[0, 1]] * 3, b=3)
        g = sc.volatile_gate(c, 1, other_mon=self.arr([True, True, False], bool),
                             effect_kind=self.arr([sc.EFFECT_MOVE, sc.EFFECT_MOVE_SECONDARY, sc.EFFECT_MOVE]))
        self.assertEqual(np.asarray(g.blocked).tolist(), [True, True, False])
        self.assertEqual(np.asarray(g.announced).tolist(), [True, False, False])

    def test_no_safeguard_no_block(self):
        sc = self.sc
        c = sc.empty_counters(1)
        g = sc.status_gate(c, 0, other_mon=self.arr([True], bool), effect_kind=self.arr([sc.EFFECT_MOVE]))
        self.assertFalse(np.asarray(g.blocked).any())

    # ---- Mist ----------------------------------------------------------------------------------------------------

    def test_mist_deletes_only_negative_foe_caused_entries(self):
        """onTryBoost deletes each boost[i] < 0 when source && target !== source (data/moves.ts:12095-12103):
        Growl's -1 Atk and Tickle's -1/-1 go; Swagger's +2 stays; a self-drop (Overheat) is untouched; message only
        for an effect without secondaries (:12104)."""
        sc = self.sc
        boosts = self.arr([[-1, 0, 0, 0, 0, 0, 0],      # Growl (move, no secondaries)
                           [-1, -1, 0, 0, 0, 0, 0],     # Tickle
                           [2, 0, 0, 0, 0, 0, 0],       # Swagger's boost
                           [0, 0, 0, -1, 0, 0, 0],      # Psychic's SpD drop (secondary)
                           [0, 0, -2, 0, 0, 0, 0],      # Overheat on the user itself
                           [-1, 0, 0, 0, 0, 0, 0]])     # Intimidate (ability)
        kinds = [sc.EFFECT_MOVE, sc.EFFECT_MOVE, sc.EFFECT_MOVE, sc.EFFECT_MOVE_SECONDARY, sc.EFFECT_MOVE,
                 sc.EFFECT_ABILITY]
        c = self.counters(mist=[[0, 2]] * 6, b=6)
        out = sc.mist_gate(c, 1, boosts, target_stages=self.arr([[0] * 7] * 6),
                           other_mon=self.arr([True, True, True, True, False, True], bool),
                           effect_kind=self.arr(kinds))
        self.assertEqual(np.asarray(out.boosts).tolist(), [
            [0] * 7, [0] * 7, [2, 0, 0, 0, 0, 0, 0], [0] * 7, [0, 0, -2, 0, 0, 0, 0], [0] * 7])
        self.assertEqual(np.asarray(out.activated).tolist(), [True, True, False, True, False, True])
        self.assertEqual(np.asarray(out.announced).tolist(), [True, True, False, False, False, True])

    def test_mist_keeps_positive_entries_of_a_mixed_boost(self):
        sc = self.sc
        c = self.counters(mist=[[1, 0]], b=1)
        out = sc.mist_gate(c, 0, self.arr([[2, -1, 0, 0, 0, 0, 0]]), target_stages=self.arr([[0] * 7]),
                           other_mon=self.arr([True], bool), effect_kind=self.arr([sc.EFFECT_MOVE]))
        self.assertEqual(np.asarray(out.boosts).tolist(), [[2, 0, 0, 0, 0, 0, 0]])

    def test_no_mist_or_other_side_passes_through(self):
        sc = self.sc
        c = self.counters(mist=[[3, 0], [0, 0]], b=2)
        boosts = self.arr([[-1, 0, 0, 0, 0, 0, 0]] * 2)
        out = sc.mist_gate(c, 1, boosts, target_stages=self.arr([[0] * 7] * 2),
                           other_mon=self.arr([True, True], bool),
                           effect_kind=self.arr([sc.EFFECT_MOVE, sc.EFFECT_MOVE]))
        self.assertEqual(np.asarray(out.boosts).tolist(), [[-1, 0, 0, 0, 0, 0, 0]] * 2)
        self.assertFalse(np.asarray(out.activated).any())

    def test_mist_at_a_fully_capped_stat_does_not_activate(self):
        """sim/battle.ts:2067 caps before TryBoost (:2068): getCappedBoost (sim/pokemon.ts:1237) turns Growl's -1 on
        an Atk already at -6 into clamp(-6 - 1, -6, 6) - (-6) = 0, which Mist's `boost[i] < 0` (data/moves.ts:12099)
        does not delete: no activation, no -activate|move: Mist. Same with a Psychic SpD drop at -6."""
        sc = self.sc
        c = self.counters(mist=[[0, 4]] * 2, b=2)
        boosts = self.arr([[-1, 0, 0, 0, 0, 0, 0], [0, 0, 0, -1, 0, 0, 0]])
        stages = self.arr([[-6, 0, 0, 0, 0, 0, 0], [0, 0, 0, -6, 0, 0, 0]])
        out = sc.mist_gate(c, 1, boosts, target_stages=stages, other_mon=self.arr([True, True], bool),
                           effect_kind=self.arr([sc.EFFECT_MOVE, sc.EFFECT_MOVE_SECONDARY]))
        self.assertEqual(np.asarray(out.capped).tolist(), [[0] * 7, [0] * 7])
        self.assertEqual(np.asarray(out.boosts).tolist(), [[0] * 7, [0] * 7])
        self.assertEqual(np.asarray(out.activated).tolist(), [False, False])
        self.assertEqual(np.asarray(out.announced).tolist(), [False, False])

    def test_mist_at_a_partially_capped_stat_still_activates(self):
        """Lane 0: Screech-style -2 Def at Def -5 caps to clamp(-7, -6, 6) + 5 = -1 < 0: Mist deletes it and
        announces. Lane 1: Tickle -1/-1 with Atk at -6 and Def at 0 caps to [0, -1]; the Def entry still activates
        Mist. Lane 2: the same partial cap without Mist (side 0 holds none) reaches the stats as the capped -1.
        Lane 3: Swagger's +2 at Atk +5 caps to +1 and passes Mist."""
        sc = self.sc
        c = self.counters(mist=[[0, 4], [0, 4], [0, 4], [0, 4]], b=4)
        boosts = self.arr([[0, -2, 0, 0, 0, 0, 0], [-1, -1, 0, 0, 0, 0, 0], [0, -2, 0, 0, 0, 0, 0],
                           [2, 0, 0, 0, 0, 0, 0]])
        stages = self.arr([[0, -5, 0, 0, 0, 0, 0], [-6, 0, 0, 0, 0, 0, 0], [0, -5, 0, 0, 0, 0, 0],
                           [5, 0, 0, 0, 0, 0, 0]])
        out = sc.mist_gate(c, self.arr([1, 1, 0, 1]), boosts, target_stages=stages,
                           other_mon=self.arr([True] * 4, bool), effect_kind=self.arr([sc.EFFECT_MOVE] * 4))
        self.assertEqual(np.asarray(out.capped).tolist(), [
            [0, -1, 0, 0, 0, 0, 0], [0, -1, 0, 0, 0, 0, 0], [0, -1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(np.asarray(out.boosts).tolist(), [
            [0] * 7, [0] * 7, [0, -1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(np.asarray(out.activated).tolist(), [True, True, False, False])
        self.assertEqual(np.asarray(out.announced).tolist(), [True, True, False, False])

    # ---- counters by name ------------------------------------------------------------------------------------------

    def test_state_fields_are_mapped_by_name(self):
        """The proposed BattleState order (reflect, light_screen, safeguard, mist; the M05 author's proposed wiring) differs
        from SideCounters' order: from_state / to_state must route each leaf by name."""
        from typing import NamedTuple
        sc = self.sc
        self.assertEqual(sc.STATE_FIELDS, {'reflect': 'reflect_counter', 'light_screen': 'light_screen_counter',
                                           'mist': 'mist_counter', 'safeguard': 'safeguard_counter'})
        self.assertEqual(sc.CODE_FIELD, {sc.REFLECT: 'reflect', sc.LIGHT_SCREEN: 'light_screen', sc.MIST: 'mist',
                                         sc.SAFEGUARD: 'safeguard'})

        class FakeState(NamedTuple):
            hp: object
            reflect_counter: object
            light_screen_counter: object
            safeguard_counter: object
            mist_counter: object

        state = FakeState(0, self.arr([[1, 0]]), self.arr([[2, 0]]), self.arr([[3, 0]]), self.arr([[4, 0]]))
        c = sc.from_state(state)
        self.assertEqual(self.lists(c), [[[1, 0]], [[2, 0]], [[4, 0]], [[3, 0]]])   # SideCounters order R, LS, M, S
        # Mist set on side 1 lands in mist_counter, not in the 4th BattleState leaf position (safeguard_counter).
        out = sc.set_condition(self.t, c, self.mv('mist'), 1, eligible=self.arr([True], bool)).counters
        back = sc.to_state(state, out)
        self.assertEqual(np.asarray(back.mist_counter).tolist(), [[4, 5]])
        self.assertEqual(np.asarray(back.safeguard_counter).tolist(), [[3, 0]])
        self.assertEqual(np.asarray(back.reflect_counter).tolist(), [[1, 0]])
        self.assertEqual(np.asarray(back.light_screen_counter).tolist(), [[2, 0]])
        self.assertEqual(back.hp, 0)
        # A residual tick ends Reflect on side 0 (1 -> 0) and writes it back to reflect_counter by name.
        tick = sc.residual_tick(sc.from_state(back), eligible=self.arr([True], bool))
        again = sc.to_state(back, tick.counters)
        self.assertEqual(np.asarray(again.reflect_counter).tolist(), [[0, 0]])
        self.assertEqual(np.asarray(again.safeguard_counter).tolist(), [[2, 0]])
        self.assertEqual(np.asarray(again.mist_counter).tolist(), [[3, 4]])
        self.assertEqual(np.asarray(tick.ended.reflect).tolist(), [[True, False]])

    # ---- shapes --------------------------------------------------------------------------------------------------

    def test_jit_and_batched_shapes(self):
        import jax
        sc = self.sc

        def step(c, move):
            c = sc.set_condition(self.t, c, move, 0, eligible=self.j.ones(move.shape, bool)).counters
            return sc.residual_tick(c, eligible=self.j.ones(move.shape, bool)).counters

        out = jax.jit(step)(sc.empty_counters(2), self.mv('safeguard', 'tackle'))
        self.assertEqual(np.asarray(out.safeguard).tolist(), [[4, 0], [0, 0]])
        self.assertEqual(out.safeguard.shape, (2, 2))
        self.assertEqual(np.asarray(out.safeguard).dtype, np.int32)


if __name__ == '__main__':
    unittest.main()
