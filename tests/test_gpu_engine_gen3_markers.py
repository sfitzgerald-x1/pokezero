"""Gen 3 batch M09a-mod: the marker-volatile module gpu_engine/markers.py (Lock-On, Mind Reader, Foresight, Odor Sleuth,
Minimize; Minimize's doubling for Astonish, Extrasensory, Needle Arm and Stomp).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module constants against the simulator's numbers, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  flags.minimize column over the whole Gen 3 move list;
- behaviour: Lock-On's set / fail / two-residual lifetime and its per-target sure hit, Foresight's evasion and
  Ghost-immunity rules, Minimize's evasion +1 and the final-stage doubling before the roll, and the faint, departure
  and Baton Pass bookkeeping.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('lockon', 'mindreader', 'foresight', 'odorsleuth', 'minimize')
DOUBLED_MOVES = ('astonish', 'extrasensory', 'needlearm', 'stomp')
OTHER_MOVES = ('tackle', 'bodyslam', 'swift', 'crosschop', 'shadowball', 'fissure')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *DOUBLED_MOVES, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones; an inherited
# `condition` is merged field by field, sim/dex.ts:737-744).
SIMULATOR = {
    # data/moves.ts:10401-10432 (pp 5 :10407, flags :10409, onTryHit :10410, onHit :10413, condition :10417-10427,
    # target :10428, type :10429); accuracy 100: data/mods/gen3/moves.ts:387-390; noCopy false:
    # data/mods/gen4/moves.ts:763-768.
    'lockon': dict(category='Status', basePower=0, accuracy=100, pp=5, priority=0, target='normal', type='Normal',
                   flags={'protect': 1, 'mirror': 1, 'metronome': 1}, volatileStatus=None, boosts=None,
                   move_fns=['onHit', 'onTryHit'], condition_fns=['onSourceAccuracy', 'onSourceInvulnerability']),
    # data/moves.ts:11905-11926 (pp 5 :11912, flags :11914, onTryHit :11915, onHit :11918 adds 'lockon');
    # accuracy 100: data/mods/gen3/moves.ts:399-402.
    'mindreader': dict(category='Status', basePower=0, accuracy=100, pp=5, priority=0, target='normal', type='Normal',
                       flags={'protect': 1, 'mirror': 1, 'metronome': 1}, volatileStatus=None, boosts=None,
                       move_fns=['onHit', 'onTryHit'], condition_fns=[]),
    # data/moves.ts:6098-6130 (pp 40 :6105, volatileStatus :6108, onTryHit :6109, condition :6112-6125);
    # accuracy 100: data/mods/gen3/moves.ts:321-324; flags: data/mods/gen4/moves.ts:536-539.
    'foresight': dict(category='Status', basePower=0, accuracy=100, pp=40, priority=0, target='normal', type='Normal',
                      flags={'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1}, volatileStatus='foresight',
                      boosts=None, move_fns=['onTryHit'],
                      condition_fns=['onModifyBoost', 'onNegateImmunity', 'onStart']),
    # data/moves.ts:13000-13018 (pp 40 :13007, volatileStatus 'foresight' :13010); accuracy 100:
    # data/mods/gen3/moves.ts:462-465; flags: data/mods/gen4/moves.ts:995-998.
    'odorsleuth': dict(category='Status', basePower=0, accuracy=100, pp=40, priority=0, target='normal', type='Normal',
                       flags={'protect': 1, 'mirror': 1, 'bypasssub': 1, 'metronome': 1}, volatileStatus='foresight',
                       boosts=None, move_fns=['onTryHit'], condition_fns=[]),
    # data/moves.ts:11927-11954 (accuracy true :11929, flags :11935, volatileStatus :11936, condition :11937-11951,
    # target self :11955); evasion +1: data/mods/gen4/moves.ts:906-911; pp 20 and onAccuracy deleted:
    # data/mods/gen5/moves.ts:563-570.
    'minimize': dict(category='Status', basePower=0, accuracy=True, pp=20, priority=0, target='self', type='Normal',
                     flags={'snatch': 1, 'metronome': 1}, volatileStatus='minimize', boosts={'evasion': 1},
                     move_fns=[], condition_fns=['onRestart', 'onSourceModifyDamage']),
}
# The Gen 3 flags of the four moves Minimize doubles: data/mods/gen3/moves.ts:29 (Astonish), :263 (Extrasensory),
# :456 (Needle Arm); data/moves.ts:18047 (Stomp, no mod override).
DOUBLED_FLAGS = {
    'astonish': {'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1, 'minimize': 1},
    'extrasensory': {'protect': 1, 'mirror': 1, 'metronome': 1, 'minimize': 1},
    'needlearm': {'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1, 'minimize': 1},
    'stomp': {'contact': 1, 'protect': 1, 'mirror': 1, 'nonsky': 1, 'metronome': 1, 'minimize': 1},
}
# Body Slam's base minimize flag (data/moves.ts:1596) is removed for Gen 3 by data/mods/gen5/moves.ts:80-83.
BODY_SLAM_FLAGS = {'contact': 1, 'protect': 1, 'mirror': 1, 'nonsky': 1, 'metronome': 1}
LOCK_ON_DURATION = 2              # data/moves.ts:10419
MINIMIZE_BOOSTS = [0, 0, 0, 0, 0, 0, 1]  # data/mods/gen4/moves.ts:908-910, stage order Atk,Def,SpA,SpD,Spe,Acc,Eva
MINIMIZE_DAMAGE = (2, 1)          # chainModify(2), data/moves.ts:11942
# docs/gen3/g07_volatile_bits.md section 1.1.
BITS = {'MINIMIZE': 1 << 10, 'FORESIGHT': 1 << 12, 'LOCK_ON': 1 << 13}


def metadata(moves, flags=None):
    flags = flags or {}
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10,
                          accuracy=100, priority=0, flags=dict(flags.get(name, {'protect': 1})))
                     for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


FLAGS = dict(DOUBLED_FLAGS, bodyslam=BODY_SLAM_FLAGS,
             **{name: dict(SIMULATOR[name]['flags']) for name in BATCH_MOVES})


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import markers as mk
        cls.mk = mk
        cls.t = mk.from_metadata(metadata(MOVES, FLAGS))

    def test_set_rows(self):
        t = self.t
        self.assertEqual(np.asarray(t.lock_on).tolist(), [m in ('lockon', 'mindreader') for m in MOVES])
        self.assertEqual(np.asarray(t.foresight).tolist(),
                         [SIMULATOR.get(m, {}).get('volatileStatus') == 'foresight' for m in MOVES])
        self.assertEqual(np.asarray(t.minimize).tolist(),
                         [SIMULATOR.get(m, {}).get('volatileStatus') == 'minimize' for m in MOVES])
        for field in ('lock_on', 'foresight', 'minimize', 'minimize_flag'):
            a = np.asarray(getattr(t, field))
            self.assertEqual((a.shape, a.dtype), ((len(MOVES),), np.bool_), field)

    def test_minimize_boost_row(self):
        rows = np.asarray(self.t.self_boosts)
        self.assertEqual(rows.shape, (len(MOVES), 7))
        self.assertEqual(rows.dtype, np.int32)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(rows[i].tolist(), MINIMIZE_BOOSTS if move == 'minimize' else [0] * 7)

    def test_minimize_flag_column_reads_the_metadata_flag(self):
        self.assertEqual(np.asarray(self.t.minimize_flag).tolist(),
                         [bool(FLAGS.get(m, {}).get('minimize')) for m in MOVES])
        self.assertEqual([m for i, m in enumerate(MOVES) if np.asarray(self.t.minimize_flag)[i]], list(DOUBLED_MOVES))

    def test_type_rows(self):
        self.assertEqual(np.asarray(self.t.negated_attack).tolist(), [t in ('normal', 'fighting') for t in TYPES])
        self.assertEqual(int(self.t.ghost_type), TYPES.index('ghost'))

    def test_module_constants_equal_the_simulator(self):
        mk = self.mk
        self.assertEqual(mk.LOCK_ON_DURATION, LOCK_ON_DURATION)
        self.assertEqual(list(mk.MINIMIZE_BOOSTS), MINIMIZE_BOOSTS)
        self.assertEqual(mk.MINIMIZE_DAMAGE, MINIMIZE_DAMAGE)
        self.assertEqual(set(mk.LOCK_ON_MOVES), {'lockon', 'mindreader'})
        self.assertEqual(set(mk.FORESIGHT_MOVES), {'foresight', 'odorsleuth'})
        self.assertEqual(mk.MINIMIZE_MOVE, 'minimize')
        self.assertEqual(mk.NO_TARGET, -1)

    def test_bits_follow_the_allocation_table(self):
        mk = self.mk
        from gpu_engine import state
        for name, value in BITS.items():
            self.assertEqual(getattr(mk, name), value, name)
        self.assertEqual(mk.MARKER_BITS, sum(BITS.values()))
        self.assertEqual(mk.BATON_BITS, BITS['LOCK_ON'])  # only lockon lacks noCopy
        taken = (state.FLINCH | state.LEECH_SEED | state.ROOTED | state.FOCUS_PUNCH | state.FOCUS_LOST
                 | state.DESTINY_BOND | state.ATTRACT | state.TRUANT | 2)  # bit 1: absorption.FLASH_FIRE
        self.assertEqual(mk.MARKER_BITS & taken, 0)
        self.assertLess(mk.MARKER_BITS, 2 ** 31)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import markers as mk
        named = mk.from_metadata(metadata(MOVES, FLAGS))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        renamed_flags = {renamed[MOVES.index(m)]: f for m, f in FLAGS.items()}
        other = mk.from_metadata(metadata(renamed, renamed_flags))
        allowed = {'lock_on': {MOVES.index(m) for m in ('lockon', 'mindreader')},
                   'foresight': {MOVES.index(m) for m in ('foresight', 'odorsleuth')},
                   'minimize': {MOVES.index('minimize')}, 'self_boosts': {MOVES.index('minimize')},
                   'minimize_flag': set(), 'negated_attack': set(), 'ghost_type': set()}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            self.assertEqual(rows, allowed[field], field)
        for field in ('lock_on', 'foresight', 'minimize', 'self_boosts'):
            self.assertFalse(np.asarray(getattr(other, field)).any(), field)  # unknown names carry no member cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals and rows against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import markers as mk, move_proof
        cls.mk = mk
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = mk.from_metadata(metadata(cls.moves, {m: f['flags'] for m, f in cls.facts.items()}))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key in ('category', 'basePower', 'accuracy', 'pp', 'priority', 'target', 'type', 'flags',
                            'volatileStatus', 'boosts'):
                    self.assertEqual(f[key], want[key], key)
                self.assertEqual(f['fns']['move'], want['move_fns'])
                self.assertEqual(f['fns']['condition'], want['condition_fns'])

    def test_gen3_minimize_has_no_accuracy_handler(self):
        """data/mods/gen5/moves.ts:566-569 deletes onAccuracy (Gen 3 inherits it): no sure hit, only the doubling."""
        self.assertNotIn('onAccuracy', self.facts['minimize']['fns']['condition'])
        self.assertIn('onSourceModifyDamage', self.facts['minimize']['fns']['condition'])

    def test_doubled_move_flags(self):
        for move, want in DOUBLED_FLAGS.items():
            with self.subTest(move=move):
                self.assertEqual(self.facts[move]['flags'], want)
        self.assertEqual(self.facts['bodyslam']['flags'], BODY_SLAM_FLAGS)

    def test_minimize_flag_is_exactly_the_four_doubled_moves(self):
        """Over the whole Gen 3 move list, flags.minimize (and so the table column) is set for exactly these four."""
        with_flag = {m for m, f in self.facts.items() if f['flags'].get('minimize')}
        self.assertEqual(with_flag, set(DOUBLED_MOVES))
        row = np.asarray(self.all.minimize_flag)
        self.assertEqual({m for i, m in enumerate(self.moves) if row[i]}, set(DOUBLED_MOVES))

    def test_set_rows_over_the_whole_list(self):
        """lock_on is exactly the moves whose onHit adds lockon (the two members); foresight and minimize equal the
        simulator's volatileStatus over every Gen 3 move."""
        lock = np.asarray(self.all.lock_on)
        fore = np.asarray(self.all.foresight)
        mini = np.asarray(self.all.minimize)
        self.assertEqual({m for i, m in enumerate(self.moves) if lock[i]}, {'lockon', 'mindreader'})
        self.assertEqual({m for i, m in enumerate(self.moves) if fore[i]},
                         {m for m, f in self.facts.items() if f['volatileStatus'] == 'foresight'})
        self.assertEqual({m for i, m in enumerate(self.moves) if mini[i]},
                         {m for m, f in self.facts.items() if f['volatileStatus'] == 'minimize'})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one battle per lane."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import markers as mk, mechanics
        cls.j, cls.m, cls.mk = j, mechanics, mk
        cls.t = mk.from_metadata(metadata(MOVES, FLAGS))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def vol(self, values):
        return self.j.asarray(values, self.j.uint32)

    def ls(self, x):
        return np.asarray(x).tolist()

    # ---- Lock-On / Mind Reader -----------------------------------------------------------------------------------

    def test_lock_on_sets_duration_two_and_the_target(self):
        """onHit: source.addVolatile('lockon', target) (data/moves.ts:10414), duration 2 (:10419)."""
        mk = self.mk
        out = mk.set_lock_on(self.t, self.mv('lockon', 'mindreader'), self.vol([0, 4]), self.arr([0, 0]),
                             self.arr([-1, -1]), self.arr([3, 5]), eligible=self.arr([True, True], bool))
        self.assertEqual(self.ls(out.volatile), [mk.LOCK_ON, mk.LOCK_ON | 4])  # other bits kept
        self.assertEqual(self.ls(out.counter), [2, 2])
        self.assertEqual(self.ls(out.target), [3, 5])
        self.assertEqual(self.ls(out.started), [True, True])
        self.assertFalse(np.asarray(out.failed).any())

    def test_lock_on_fails_while_the_user_holds_one(self):
        """onTryHit: `if (source.volatiles['lockon']) return false` (data/moves.ts:10410-10412), whatever the target:
        the old lock, its counter and its target stay."""
        mk = self.mk
        out = mk.set_lock_on(self.t, self.mv('lockon', 'mindreader'), self.vol([mk.LOCK_ON] * 2), self.arr([1, 2]),
                             self.arr([2, 2]), self.arr([4, 2]), eligible=self.arr([True, True], bool))
        self.assertEqual(self.ls(out.volatile), [mk.LOCK_ON] * 2)
        self.assertEqual(self.ls(out.counter), [1, 2])
        self.assertEqual(self.ls(out.target), [2, 2])
        self.assertEqual(self.ls(out.failed), [True, True])
        self.assertFalse(np.asarray(out.started).any())

    def test_lock_on_ineligible_or_other_moves_change_nothing(self):
        mk = self.mk
        out = mk.set_lock_on(self.t, self.mv('lockon', 'foresight', 'tackle'), self.vol([0, 0, 0]),
                             self.arr([0, 0, 0]), self.arr([-1, -1, -1]), self.arr([1, 1, 1]),
                             eligible=self.arr([False, True, True], bool))
        self.assertEqual(self.ls(out.volatile), [0, 0, 0])
        self.assertEqual(self.ls(out.counter), [0, 0, 0])
        self.assertEqual(self.ls(out.target), [-1, -1, -1])
        self.assertFalse(np.asarray(out.started).any() or np.asarray(out.failed).any())

    def test_sure_hit_only_against_the_locked_pokemon(self):
        """onSourceAccuracy / onSourceInvulnerability test `target === this.effectState.source`
        (data/moves.ts:10422, :10425): a different foe (a switch-in), no lock, or an untargeted move get nothing."""
        mk = self.mk
        got = mk.sure_hit(self.vol([mk.LOCK_ON, mk.LOCK_ON, 0, mk.LOCK_ON]), self.arr([2, 2, 2, 2]),
                          self.arr([2, 4, 2, 2]), targeted=self.arr([True, True, True, False], bool))
        self.assertEqual(self.ls(got), [True, False, False, False])

    def test_sure_hit_overrides_the_accuracy_roll(self):
        """The Accuracy event returns true (data/mods/gen3/scripts.ts:384), so no roll is compared (:386): a 30%
        move into evasion +6 hits on the worst roll; without the lock it misses."""
        mk, m = self.mk, self.m
        sure = mk.sure_hit(self.vol([mk.LOCK_ON, 0]), self.arr([1, -1]), self.arr([1, 1]))
        hit = m.accuracy_hit(self.arr([30, 30]), self.arr([0, 0]), self.arr([6, 6]), self.arr([99, 99]),
                             always_hit=sure)
        self.assertEqual(self.ls(hit), [True, False])

    def test_lock_covers_exactly_the_next_turn(self):
        """Set during turn T: T's residual takes duration 2 -> 1 (the lock holds for the user's move in T+1),
        T+1's residual 1 -> 0 ends it silently (bit cleared, target -1); a further residual does nothing."""
        mk = self.mk
        counter, target = mk.empty_leaves(1)
        volatile = self.j.zeros((1, 2, 6), self.j.uint32)
        lane = mk.set_lock_on(self.t, self.mv('lockon'), volatile[:, 0, 0], counter[:, 0, 0], target[:, 0, 0],
                              self.arr([0]), eligible=self.arr([True], bool))
        volatile = volatile.at[:, 0, 0].set(lane.volatile)
        counter = counter.at[:, 0, 0].set(lane.counter)
        target = target.at[:, 0, 0].set(lane.target)
        on = self.arr([True], bool)
        tick = mk.residual_tick(volatile, counter, target, eligible=on)            # end of turn T
        self.assertEqual(int(tick.counter[0, 0, 0]), 1)
        self.assertFalse(np.asarray(tick.ended).any())
        self.assertTrue(bool(mk.sure_hit(tick.volatile[:, 0, 0], tick.target[:, 0, 0], self.arr([0]))[0]))  # turn T+1
        tick = mk.residual_tick(tick.volatile, tick.counter, tick.target, eligible=on)  # end of turn T+1
        self.assertEqual(self.ls(tick.counter[0, 0]), [0] * 6)
        self.assertEqual(int(tick.volatile[0, 0, 0]), 0)
        self.assertEqual(int(tick.target[0, 0, 0]), -1)
        self.assertTrue(bool(tick.ended[0, 0, 0]))
        self.assertFalse(bool(mk.sure_hit(tick.volatile[:, 0, 0], tick.target[:, 0, 0], self.arr([0]))[0]))
        again = mk.residual_tick(tick.volatile, tick.counter, tick.target, eligible=on)
        self.assertEqual(self.ls(again.counter), self.ls(tick.counter))
        self.assertFalse(np.asarray(again.ended).any())

    def test_residual_respects_eligible_and_keeps_other_bits(self):
        mk = self.mk
        volatile = self.j.zeros((2, 2, 6), self.j.uint32).at[:, 1, 3].set(mk.LOCK_ON | mk.MINIMIZE | 4)
        counter = self.j.zeros((2, 2, 6), self.j.int32).at[:, 1, 3].set(1)
        target = self.j.full((2, 2, 6), -1, self.j.int32).at[:, 1, 3].set(5)
        tick = mk.residual_tick(volatile, counter, target, eligible=self.arr([True, False], bool))
        self.assertEqual([int(tick.volatile[b, 1, 3]) for b in range(2)],
                         [mk.MINIMIZE | 4, mk.LOCK_ON | mk.MINIMIZE | 4])
        self.assertEqual([int(tick.counter[b, 1, 3]) for b in range(2)], [0, 1])
        self.assertEqual([int(tick.target[b, 1, 3]) for b in range(2)], [-1, 5])

    # ---- Foresight / Odor Sleuth ---------------------------------------------------------------------------------

    def test_foresight_and_odor_sleuth_set_the_targets_bit(self):
        mk = self.mk
        out = mk.set_foresight(self.t, self.mv('foresight', 'odorsleuth', 'foresight', 'lockon'),
                               self.vol([0, 8, mk.FORESIGHT, 0]), eligible=self.arr([True] * 4, bool))
        self.assertEqual(self.ls(out.volatile), [mk.FORESIGHT, mk.FORESIGHT | 8, mk.FORESIGHT, 0])
        self.assertEqual(self.ls(out.started), [True, True, False, False])
        self.assertEqual(self.ls(out.failed), [False, False, True, False])  # no onRestart: addVolatile false

    def test_foresight_zeroes_only_positive_evasion(self):
        """onModifyBoost: `if (boosts.evasion && boosts.evasion > 0) boosts.evasion = 0` (data/moves.ts:6121-6123)."""
        mk = self.mk
        got = mk.evasion_stage(self.vol([mk.FORESIGHT, mk.FORESIGHT, mk.FORESIGHT, 0, mk.MINIMIZE]),
                               self.arr([3, -2, 0, 3, 1]))
        self.assertEqual(self.ls(got), [0, -2, 0, 3, 1])

    def test_foresight_evasion_in_the_accuracy_check(self):
        """Accuracy 100 into evasion +6 is ceil(100/3) = 34 of 100 rolls (mechanics.accuracy_count); with foresight
        the stage reads 0 and roll 99 hits."""
        mk, m = self.mk, self.m
        eva = mk.evasion_stage(self.vol([mk.FORESIGHT, 0]), self.arr([6, 6]))
        hit = m.accuracy_hit(self.arr([100, 100]), self.arr([0, 0]), eva, self.arr([99, 99]))
        self.assertEqual(self.ls(hit), [True, False])
        self.assertEqual(m.accuracy_count(100, 0, 6), 34)

    def chart(self):
        """Gen 3 type pairs used below (data/typechart.ts): Normal and Fighting do nothing to Ghost, Fighting is
        resisted by Poison, Ghost does nothing to Normal and is super effective on Ghost."""
        j = self.j
        n, d = np.ones((18, 18), np.int32), np.ones((18, 18), np.int32)
        T = TYPES.index
        n[T('normal'), T('ghost')] = 0
        n[T('fighting'), T('ghost')] = 0
        d[T('fighting'), T('poison')] = 2
        n[T('ghost'), T('normal')] = 0
        n[T('ghost'), T('ghost')] = 2
        return j.asarray(n), j.asarray(d)

    def test_foresight_removes_ghost_immunity_to_normal_and_fighting(self):
        """onNegateImmunity (data/moves.ts:6117-6119) then getEffectiveness's immune pairing counts as neutral
        (sim/dex.ts:287-292): Normal into Ghost 1/1, Fighting into Ghost/Poison 1/2."""
        mk = self.mk
        n, d = self.chart()
        T = TYPES.index
        typ = self.arr([T('normal'), T('fighting'), T('normal'), T('fighting')])
        defender = self.arr([[T('ghost'), 0], [T('ghost'), T('poison')], [T('ghost'), 0], [T('ghost'), T('poison')]])
        num, den = mk.effectiveness(self.t, n, d, typ, defender,
                                    self.vol([mk.FORESIGHT, mk.FORESIGHT, 0, 0]))
        self.assertEqual(self.ls(num), [1, 1, 0, 0])
        self.assertEqual(self.ls(den), [1, 2, 1, 2])

    def test_foresight_leaves_every_other_pairing(self):
        """Only Normal/Fighting into a Ghost type: a Ghost move into a Normal foresight holder stays immune, Ghost
        into Ghost stays 2x, a non-Ghost Normal-type holder is neutral either way."""
        mk = self.mk
        n, d = self.chart()
        T = TYPES.index
        typ = self.arr([T('ghost'), T('ghost'), T('normal')])
        defender = self.arr([[T('normal'), 0], [T('ghost'), 0], [T('normal'), T('flying')]])
        num, den = mk.effectiveness(self.t, n, d, typ, defender, self.vol([mk.FORESIGHT] * 3))
        self.assertEqual(self.ls(num), [0, 2, 1])
        self.assertEqual(self.ls(den), [1, 1, 1])

    # ---- Minimize ------------------------------------------------------------------------------------------------

    def test_minimize_raises_evasion_and_sets_the_bit(self):
        """boosts evasion +1 (data/mods/gen4/moves.ts:908-910) and volatileStatus minimize; at +6 the stage stays
        and an existing volatile stays (onRestart null, data/moves.ts:11939)."""
        mk = self.mk
        boosts = self.arr([[0] * 7, [0, 0, 0, 0, 0, 0, 6], [1, 0, 0, 0, 0, 0, 2], [0] * 7])
        out = mk.set_minimize(self.t, self.mv('minimize', 'minimize', 'minimize', 'tackle'),
                              self.vol([0, 0, mk.MINIMIZE, 0]), boosts, eligible=self.arr([True] * 4, bool))
        self.assertEqual(self.ls(out.boosts), [[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 6],
                                               [1, 0, 0, 0, 0, 0, 3], [0] * 7])
        self.assertEqual(self.ls(out.volatile), [mk.MINIMIZE, mk.MINIMIZE, mk.MINIMIZE, 0])
        self.assertEqual(self.ls(out.started), [True, True, False, False])
        self.assertEqual(self.ls(out.boosted), [True, False, True, False])

    def test_minimize_doubles_only_flagged_moves_into_a_minimized_target(self):
        """onSourceModifyDamage chainModify(2) when move.flags['minimize'] (data/moves.ts:11940-11944): Astonish,
        Extrasensory, Needle Arm and Stomp; Body Slam (no Gen 3 flag) and Tackle are not doubled."""
        mk = self.mk
        names = ('astonish', 'extrasensory', 'needlearm', 'stomp', 'bodyslam', 'tackle', 'stomp')
        num, den = mk.damage_factor(self.t, self.mv(*names), self.vol([mk.MINIMIZE] * 6 + [mk.FORESIGHT]))
        self.assertEqual(self.ls(num), [2, 2, 2, 2, 1, 1, 1])
        self.assertEqual(self.ls(den), [1] * 7)

    def test_minimize_does_not_make_moves_sure_hit_in_gen3(self):
        """data/mods/gen5/moves.ts:566-569 deletes onAccuracy, inherited by Gen 3: a minimized target's evasion
        (+1 here) still counts against Stomp; nothing in the module turns MINIMIZE into a sure hit."""
        mk, m = self.mk, self.m
        eva = mk.evasion_stage(self.vol([mk.MINIMIZE]), self.arr([1]))
        sure = mk.sure_hit(self.vol([mk.MINIMIZE]), self.arr([-1]), self.arr([0]))
        hit = m.accuracy_hit(self.arr([100]), self.arr([0]), eva, self.arr([99]), always_hit=sure)
        self.assertEqual((self.ls(eva), self.ls(sure), self.ls(hit)), ([1], [False], [False]))  # 75 of 100 rolls

    def test_doubling_is_a_final_stage_factor_before_the_roll(self):
        """Final ModifyDamage (data/mods/gen3/scripts.ts:127) then the roll (:130). Level 50, 80 BP, 100 vs 100,
        neutral, no STAB: 35 + 2 = 37 before the final event. At roll 86, 1/1 gives floor(37*86/100) = 31; the 2/1
        factor inside the final event gives floor(74*86/100) = 63, whereas doubling the finished damage would give
        2 * 31 = 62. The module therefore returns only the factor (2, 1) and no damage helper."""
        mk, m, j = self.mk, self.m, self.j
        plain = m.gen3_damage(level=j.asarray([50]), power=j.asarray([80]), attack=j.asarray([100]),
                              defense=j.asarray([100]), roll=j.asarray([86]))
        self.assertEqual(self.ls(plain), [31])
        num, den = mk.damage_factor(self.t, self.mv('stomp', 'stomp'), self.vol([0, mk.MINIMIZE]))
        self.assertEqual((self.ls(num), self.ls(den)), ([1, 2], [1, 1]))
        self.assertEqual(self.ls(m.modify(self.arr([37]), 2, 1)), [74])      # the shared final event, Q12 2/1
        self.assertEqual(74 * 86 // 100, 63)

    def test_no_second_pass_damage_helper(self):
        """Reviewer M09a item 2: the factor joins the one shared final-stage multiplier; the module must not offer a
        helper that applies it (with its own roll) to a damage value."""
        self.assertFalse(hasattr(self.mk, 'final_damage'))

    def test_final_factor_chains_into_the_shared_pair(self):
        """final_factor multiplies Minimize's 2/1 into an incoming final-stage pair: 1/1 in gives 2/1 for Stomp into a
        minimized target (data/moves.ts:11940-11944); a non-flagged move or an unminimized target passes the incoming
        pair through unchanged (Earthquake into Dig arrives as 2/1, data/moves.ts:3622-3626); Body Slam has no Gen 3
        flag (data/mods/gen5/moves.ts:80-83). The last lane is a generic composition check: 2/1 in, Stomp minimized,
        4/1 out."""
        mk = self.mk
        names = ('stomp', 'stomp', 'tackle', 'bodyslam', 'stomp')
        vol = self.vol([mk.MINIMIZE, 0, mk.MINIMIZE, mk.MINIMIZE, mk.MINIMIZE])
        num, den = mk.final_factor(self.t, self.mv(*names), vol, self.arr([1, 1, 2, 1, 2]), self.arr([1, 1, 1, 1, 1]))
        self.assertEqual(self.ls(num), [2, 1, 2, 1, 4])
        self.assertEqual(self.ls(den), [1, 1, 1, 1, 1])
        dnum, dden = mk.final_factor(self.t, self.mv('needlearm'), self.vol([mk.MINIMIZE]))
        self.assertEqual((self.ls(dnum), self.ls(dden)), ([2], [1]))      # default incoming pair 1/1

    # ---- per-pair sure hit ---------------------------------------------------------------------------------------

    def leaves(self, entries):
        """[B,2,6] volatile / lock_on_target with (lane, side, index, mask, target) entries set."""
        j = self.j
        b = 1 + max(e[0] for e in entries)
        volatile = j.zeros((b, 2, 6), j.uint32)
        target = j.full((b, 2, 6), -1, j.int32)
        for lane, side, index, mask, locked in entries:
            volatile = volatile.at[lane, side, index].set(mask)
            target = target.at[lane, side, index].set(locked)
        return volatile, target

    def test_sure_hit_pair_reads_the_source_and_target(self):
        """`source === effectState.target && target === effectState.source` (data/moves.ts:10422, :10425):
        lane 0 the holder (side 0, party 2) hits its locked foe (party 4): covered; lane 1 the same holder hits the
        Pokemon now in the slot (party 3, a replacement): not covered; lane 2 the source is party 1 while party 2 of
        the SAME side holds the lock (a side-wide flag would wrongly say covered): not covered; lane 3 side 1 holder;
        lane 4 an untargeted move."""
        mk = self.mk
        L = mk.LOCK_ON
        volatile, target = self.leaves([(0, 0, 2, L, 4), (1, 0, 2, L, 4), (2, 0, 2, L, 4), (3, 1, 5, L | 4, 0),
                                        (4, 0, 2, L, 4)])
        got = mk.sure_hit_pair(volatile, target, self.arr([0, 0, 0, 1, 0]), self.arr([2, 2, 1, 5, 2]),
                               self.arr([4, 3, 4, 0, 4]), targeted=self.arr([True, True, True, True, False], bool))
        self.assertEqual(self.ls(got), [True, False, False, True, False])

    def test_sure_hit_pair_delayed_impact_and_baton_pass(self):
        """A delayed impact names its source by party identity. Lane 0: the source is still active with its lock on
        the current target: covered. Lane 1: the source left the field (departure zeroed its mask, depart_clear reset
        its leaves): not covered. Lane 2: after Baton Pass the recipient (party 4) holds the copied lock on the same
        foe (sim/pokemon.ts:1274 sets `target: this`): the recipient's pair is covered and the passer's (party 1)
        is not."""
        mk = self.mk
        L = mk.LOCK_ON
        volatile, target = self.leaves([(0, 0, 3, L, 2), (1, 0, 3, L, 2), (2, 0, 1, L, 5), (3, 0, 1, L, 5)])
        counter = self.j.zeros((4, 2, 6), self.j.int32).at[:, 0, 3].set(1).at[:, 0, 1].set(1)
        # lane 1: departure of party 3
        volatile = volatile.at[1, 0, 3].set(0)
        counter, target = mk.depart_clear(counter, target, 0, self.arr([3, 3, 3, 3]),
                                          eligible=self.arr([False, True, False, False], bool))
        # lanes 2 and 3: Baton Pass party 1 -> party 4
        counter, target = mk.baton_copy(counter, target, 0, self.arr([1, 1, 1, 1]), self.arr([4, 4, 4, 4]),
                                        eligible=self.arr([False, False, True, True], bool))
        volatile = volatile.at[2:, 0, 4].set(L).at[2:, 0, 1].set(0)
        got = mk.sure_hit_pair(volatile, target, 0, self.arr([3, 3, 4, 1]), self.arr([2, 2, 5, 5]))
        self.assertEqual(self.ls(got), [True, False, True, False])

    def test_sure_hit_pair_feeds_the_ohko_semi_invulnerable_exception(self):
        """Reviewer M02/M09a: a level-40 locked-on Fissure user against a level-60 Dig target hits
        (gen3/scripts.ts:369 skips the level rule; Lock-On's Accuracy is true); without the lock it does not."""
        from gpu_engine import ohko
        mk = self.mk
        volatile, target = self.leaves([(0, 0, 0, mk.LOCK_ON, 1), (1, 0, 0, 0, -1)])
        sure = mk.sure_hit_pair(volatile, target, 0, self.arr([0, 0]), self.arr([1, 1]))
        table = ohko.OhkoTable(self.j.asarray([m == 'fissure' for m in MOVES]), self.j.asarray([False]))
        out = ohko.accuracy(table, self.mv('fissure', 'fissure'), self.arr([40, 40]), self.arr([60, 60]),
                            self.arr([99, 99]), ordinary_hit=self.arr([False, False], bool), sure_hit=sure,
                            semi_invulnerable=self.arr([True, True], bool))
        self.assertEqual(self.ls(out.hit), [True, False])
        self.assertEqual(self.ls(out.level_fail), [False, False])

    # ---- faint, departure, Baton Pass ----------------------------------------------------------------------------

    def test_faint_clears_the_three_markers_and_the_lock(self):
        """clearVolatile (sim/pokemon.ts:1549-1558); a living mon and the other bits are untouched."""
        mk = self.mk
        volatile = self.j.zeros((1, 2, 6), self.j.uint32).at[0, 0, 0].set(mk.MARKER_BITS | 4).at[0, 1, 0].set(
            mk.MARKER_BITS)
        counter = self.j.zeros((1, 2, 6), self.j.int32).at[0, 0, 0].set(1).at[0, 1, 0].set(2)
        target = self.j.full((1, 2, 6), -1, self.j.int32).at[0, 0, 0].set(3).at[0, 1, 0].set(0)
        hp = self.j.ones((1, 2, 6), self.j.int32).at[0, 0, 0].set(0)
        v, c, t = mk.faint_clear(volatile, counter, target, hp)
        self.assertEqual((int(v[0, 0, 0]), int(c[0, 0, 0]), int(t[0, 0, 0])), (4, 0, -1))
        self.assertEqual((int(v[0, 1, 0]), int(c[0, 1, 0]), int(t[0, 1, 0])), (mk.MARKER_BITS, 2, 0))

    def test_departure_resets_the_lock_leaves(self):
        mk = self.mk
        counter = self.j.zeros((2, 2, 6), self.j.int32).at[:, 1, 2].set(1)
        target = self.j.full((2, 2, 6), -1, self.j.int32).at[:, 1, 2].set(4)
        c, t = mk.depart_clear(counter, target, 1, self.arr([2, 2]), eligible=self.arr([True, False], bool))
        self.assertEqual([int(c[b, 1, 2]) for b in range(2)], [0, 1])
        self.assertEqual([int(t[b, 1, 2]) for b in range(2)], [-1, 4])

    def test_baton_pass_copies_the_lock_with_duration_and_source(self):
        """Gen 4 lockon noCopy false (data/mods/gen4/moves.ts:767): copyVolatileFrom shallow-clones its state
        (sim/pokemon.ts:1274), so the recipient keeps duration and the same foe; minimize and foresight are noCopy."""
        mk = self.mk
        counter = self.j.zeros((1, 2, 6), self.j.int32).at[0, 0, 1].set(1)
        target = self.j.full((1, 2, 6), -1, self.j.int32).at[0, 0, 1].set(3)
        c, t = mk.baton_copy(counter, target, 0, self.arr([1]), self.arr([4]), eligible=self.arr([True], bool))
        self.assertEqual((int(c[0, 0, 4]), int(t[0, 0, 4])), (1, 3))
        self.assertEqual(mk.MARKER_BITS & mk.BATON_BITS, mk.LOCK_ON)
        self.assertEqual(mk.BATON_BITS & (mk.MINIMIZE | mk.FORESIGHT), 0)

    # ---- shapes --------------------------------------------------------------------------------------------------

    def test_jit_and_batched_shapes(self):
        import jax
        mk = self.mk

        def step(volatile, counter, target, move):
            lane = mk.set_lock_on(self.t, move, volatile[:, 0, 0], counter[:, 0, 0], target[:, 0, 0],
                                  self.j.zeros(move.shape, self.j.int32), eligible=self.j.ones(move.shape, bool))
            volatile = volatile.at[:, 0, 0].set(lane.volatile)
            counter = counter.at[:, 0, 0].set(lane.counter)
            target = target.at[:, 0, 0].set(lane.target)
            return mk.residual_tick(volatile, counter, target, eligible=self.j.ones(move.shape, bool))

        counter, target = mk.empty_leaves(2)
        out = jax.jit(step)(self.j.zeros((2, 2, 6), self.j.uint32), counter, target, self.mv('lockon', 'tackle'))
        self.assertEqual(self.ls(out.counter[:, 0, 0]), [1, 0])
        self.assertEqual(self.ls(out.volatile[:, 0, 0]), [mk.LOCK_ON, 0])
        self.assertEqual(out.counter.shape, (2, 2, 6))
        self.assertEqual(np.asarray(out.counter).dtype, np.int32)
        self.assertEqual(np.asarray(out.volatile).dtype, np.uint32)


if __name__ == '__main__':
    unittest.main()
