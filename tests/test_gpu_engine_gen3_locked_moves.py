"""Gen 3 batch M03-mod: the locked-move module gpu_engine/locked_moves.py (Thrash, Outrage, Petal Dance, Rollout,
Ice Ball, Defense Curl, Uproar, Bide).

Module only: nothing here runs the step (the wire batch W06 connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator's numbers, written here as literals with their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, the
  handler inventory of each member, and the lockedmove family over the whole Gen 3 move list;
- behaviour: lock durations and fatigue confusion, Protect's reset, Rollout doubling and Defense Curl, Uproar's
  duration, upkeep and sleep block, Bide's charge, accumulation and release, the request mask and PP exemption.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('thrash', 'outrage', 'petaldance', 'rollout', 'iceball', 'defensecurl', 'uproar', 'bide')
OTHER_MOVES = ('tackle', 'struggle', 'protect', 'hyperbeam', 'solarbeam', 'harden', 'sleeptalk')
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones; Gen 3
# category by type, data/mods/gen3/scripts.ts:5-14; ignoreImmunity defaults to category === 'Status',
# sim/dex-moves.ts:501).
SIMULATOR = {
    # data/moves.ts:19380-19395 over data/mods/gen4/moves.ts:1431-1435 (basePower 90, pp 20).
    'thrash': dict(basePower=90, pp=20, accuracy=100, priority=0, type='Normal', category='Physical',
                   target='randomNormal', volatileStatus=None, ignoreImmunity=False),
    # data/moves.ts:13087-13102; data/mods/gen3/moves.ts:466-469 basePower 90; data/mods/gen4/moves.ts:999-1002 pp 15.
    'outrage': dict(basePower=90, pp=15, accuracy=100, priority=0, type='Dragon', category='Special',
                    target='randomNormal', volatileStatus=None, ignoreImmunity=False),
    # data/moves.ts:13296-13311; data/mods/gen3/moves.ts:474-477 basePower 70; data/mods/gen4/moves.ts:1026-1030 pp 20.
    'petaldance': dict(basePower=70, pp=20, accuracy=100, priority=0, type='Grass', category='Special',
                       target='randomNormal', volatileStatus=None, ignoreImmunity=False),
    # data/moves.ts:15368-15431; no Gen 3-8 mod entry.
    'rollout': dict(basePower=30, pp=20, accuracy=90, priority=0, type='Rock', category='Physical',
                    target='normal', volatileStatus=None, ignoreImmunity=False),
    # data/moves.ts:9241-9306; data/mods/gen7/moves.ts:468-471 isNonstandard only.
    'iceball': dict(basePower=30, pp=20, accuracy=90, priority=0, type='Ice', category='Special',
                    target='normal', volatileStatus=None, ignoreImmunity=False),
    # data/moves.ts:3428-3449 (boosts def +1 :3437-3439, volatileStatus :3440); no Gen 3-8 mod entry.
    'defensecurl': dict(basePower=0, pp=40, accuracy=True, priority=0, type='Normal', category='Status',
                        target='self', volatileStatus='defensecurl', ignoreImmunity=True),
    # data/moves.ts:20217-20274; data/mods/gen4/moves.ts:1478-1490 basePower 50; data/mods/gen5/moves.ts:943-946 flags.
    'uproar': dict(basePower=50, pp=10, accuracy=100, priority=0, type='Normal', category='Physical',
                   target='randomNormal', volatileStatus=None, ignoreImmunity=False),
    # data/moves.ts:1264-1336 (ignoreImmunity :1275); data/mods/gen3/moves.ts:57-60 accuracy 100, priority 0.
    'bide': dict(basePower=0, pp=10, accuracy=100, priority=0, type='Normal', category='Physical',
                 target='self', volatileStatus='bide', ignoreImmunity=True),
}
# self.volatileStatus: data/moves.ts:19389-19391, :13096-13098, :13305-13307 (lockedmove); :20226-20228 (uproar).
SELF_VOLATILE = {'thrash': 'lockedmove', 'outrage': 'lockedmove', 'petaldance': 'lockedmove', 'uproar': 'uproar'}
# Function-valued fields (load_facts `fns`): move / condition / self.
HANDLERS = {
    'thrash': ([], [], []), 'outrage': ([], [], []), 'petaldance': ([], [], []),
    # data/moves.ts:15372 basePowerCallback, :15396 onModifyMove, :15401 onAfterMove; condition :15417 onStart,
    # :15421 onResidual (onLockMove is a string).
    'rollout': (['basePowerCallback', 'onAfterMove', 'onModifyMove'], ['onResidual', 'onStart'], []),
    'iceball': (['basePowerCallback', 'onAfterMove', 'onModifyMove'], ['onResidual', 'onStart'], []),
    # data/moves.ts:3443 onRestart.
    'defensecurl': ([], ['onRestart'], []),
    # data/moves.ts:20229 onTryHit; condition :20240 onStart, :20243 onResidual, :20256 onEnd, :20260 onAnySetStatus;
    # data/mods/gen3/moves.ts:647 durationCallback.
    'uproar': (['onTryHit'], ['durationCallback', 'onAnySetStatus', 'onEnd', 'onResidual', 'onStart'], []),
    # data/moves.ts:1276 beforeMoveCallback; condition :1282 onStart, :1287 onDamage, :1326 onMoveAborted, :1329
    # onEnd; data/mods/gen3/moves.ts:64 onBeforeMove; :63 removes gen4's onAfterSetStatus.
    'bide': (['beforeMoveCallback'], ['onBeforeMove', 'onDamage', 'onEnd', 'onMoveAborted', 'onStart'], []),
}
KINDS = {'thrash': 1, 'outrage': 1, 'petaldance': 1, 'rollout': 2, 'iceball': 2, 'uproar': 3, 'bide': 4}
# data/conditions.ts:256 duration 2; :265 random(2,4).
LOCKEDMOVE_DURATION, TRUE_DURATION_MIN = 2, 2
# data/moves.ts:15381-15383; :15415 duration 1.
ROLLOUT_MAX_HITS, ROLLOUT_DURATION, ROLLOUT_START_DURATION = 5, 2, 1
# data/mods/gen3/moves.ts:647-649 random(2,6).
UPROAR_DURATION_MIN = 2
# data/moves.ts:1280 duration 3; data/mods/gen3/moves.ts:88 totalDamage * 2.
BIDE_DURATION, BIDE_MULTIPLIER = 3, 2
# docs/gen3/g07_volatile_bits.md 1.1 bit 11.
DEFENSE_CURL_BIT = 2048


def metadata(moves):
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=['_none', 'a'],
                               types=['_none', 'normal'])}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import locked_moves
        cls.lm = locked_moves
        cls.t = locked_moves.from_metadata(metadata(MOVES))

    def test_kind_rows(self):
        row = np.asarray(self.t.kind)
        self.assertEqual(row.dtype, np.int32)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(int(row[i]), KINDS.get(move, 0))

    def test_defense_curl_row(self):
        row = np.asarray(self.t.defense_curl)
        self.assertEqual(row.dtype, np.bool_)
        self.assertEqual(row.tolist(), [m == 'defensecurl' for m in MOVES])

    def test_module_constants_equal_the_simulator(self):
        lm = self.lm
        self.assertEqual(lm.LOCK_KIND, KINDS)
        self.assertEqual((lm.KIND_LOCKEDMOVE, lm.KIND_ROLLOUT, lm.KIND_UPROAR, lm.KIND_BIDE), (1, 2, 3, 4))
        self.assertEqual((lm.LOCKEDMOVE_DURATION, lm.TRUE_DURATION_MIN), (LOCKEDMOVE_DURATION, TRUE_DURATION_MIN))
        self.assertEqual((lm.ROLLOUT_MAX_HITS, lm.ROLLOUT_DURATION, lm.ROLLOUT_START_DURATION),
                         (ROLLOUT_MAX_HITS, ROLLOUT_DURATION, ROLLOUT_START_DURATION))
        self.assertEqual(lm.UPROAR_DURATION_MIN, UPROAR_DURATION_MIN)
        self.assertEqual((lm.BIDE_DURATION, lm.BIDE_MULTIPLIER), (BIDE_DURATION, BIDE_MULTIPLIER))
        self.assertEqual(lm.DEFENSE_CURL, DEFENSE_CURL_BIT)
        self.assertEqual(tuple(lm.DEFENSE_CURL_BOOSTS), (0, 1, 0, 0, 0, 0, 0))   # data/moves.ts:3437-3439 def +1
        self.assertEqual(lm.BIDE_SOURCE_NONE, -1)
        self.assertNotIn(lm.BIDE_SOURCE_SELF, range(6))

    def test_defense_curl_bit_is_free_in_state(self):
        """Bit 11 is not one of the existing bits 0-8 (gpu_engine/state.py:15-29) and is below the reserved bit 31."""
        from gpu_engine import state
        used = (state.FLINCH, 2, state.LEECH_SEED, state.ROOTED, state.FOCUS_PUNCH, state.FOCUS_LOST,
                state.DESTINY_BOND, state.ATTRACT, state.TRUANT)
        for bit in used:
            self.assertEqual(bit & DEFENSE_CURL_BIT, 0)
        self.assertLess(DEFENSE_CURL_BIT, 2 ** 31)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import locked_moves
        named = locked_moves.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = locked_moves.from_metadata(metadata(renamed))
        allowed = {'kind': {MOVES.index(m) for m in KINDS}, 'defense_curl': {MOVES.index('defensecurl')}}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            self.assertEqual({int(i) for i in np.argwhere(a != b)[:, 0]}, allowed[field], field)
            self.assertFalse(b.any(), field)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertEqual((f['self'] or {}).get('volatileStatus'), SELF_VOLATILE.get(move))

    def test_defense_curl_boost(self):
        self.assertEqual(self.facts['defensecurl']['boosts'], {'def': 1})

    def test_uproar_flags(self):
        """data/mods/gen5/moves.ts:945: sound, no bypasssub in Gen 3 (the sound flag is W01's Soundproof gate)."""
        flags = self.facts['uproar']['flags']
        self.assertEqual(flags.get('sound'), 1)
        self.assertNotIn('bypasssub', flags)

    def test_handler_inventory(self):
        for move, (own, condition, self_fns) in HANDLERS.items():
            with self.subTest(move=move):
                fns = self.facts[move]['fns']
                self.assertEqual(fns['move'], own)
                self.assertEqual(fns['condition'], condition)
                self.assertEqual(fns['self'], self_fns)

    def test_lockedmove_family_over_the_gen3_list(self):
        got = {m for m, f in self.facts.items() if f['self'] and f['self']['volatileStatus'] == 'lockedmove'}
        self.assertEqual(got, {'thrash', 'outrage', 'petaldance'})
        got = {m for m, f in self.facts.items() if f['self'] and f['self']['volatileStatus'] == 'uproar'}
        self.assertEqual(got, {'uproar'})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import locked_moves
        cls.j, cls.lm = j, locked_moves
        cls.t = locked_moves.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def b(self, *values):
        return self.j.asarray(values, bool)

    def lock(self, move=(0,), counter=None, aux=None, damage=None, source=None):
        """A [n] Lock, n = len(move). An omitted leaf is filled per lane with its empty value (0, bide_source -1, as
        empty_lock), so every leaf has the same shape and an unchanged lock compares equal lane by lane."""
        n = len(move)
        ids = [MOVES.index(m) if isinstance(m, str) else m for m in move]
        leaves = [counter or (0,) * n, aux or (0,) * n, damage or (0,) * n, source or (-1,) * n]
        for leaf in leaves:
            self.assertEqual(len(leaf), n, 'every Lock leaf needs one value per lane')
        return self.lm.Lock(self.arr(ids), *(self.arr(leaf) for leaf in leaves))

    def rows(self, lock):
        return [np.asarray(x).tolist() for x in lock]

    def tick(self, lock, asleep=False, struggle=False):
        n = lock.locked_move.shape[0]
        return self.lm.tail_residual(self.t, lock, eligible=self.b(*[True] * n), asleep=self.b(*[asleep] * n),
                                     used_struggle=self.b(*[struggle] * n))

    def hit(self, move, lock, roll=0, uproar_roll=0, landed=True):
        return self.lm.after_hit(self.t, self.mv(move), lock, landed=self.b(landed), true_roll=self.arr([roll]),
                                 uproar_roll=self.arr([uproar_roll]))

    # ------------------------------------------------------------------------------------------ Thrash family

    def test_thrash_two_turns_then_fatigue(self):
        """trueDuration 2 (roll even): moves on T and T+1, confusion at the T+1 residual (data/conditions.ts:253-281,
        sim/battle.ts:530-538)."""
        for roll in (0, 2):
            lock = self.hit('thrash', self.lm.empty_lock((1,)), roll=roll)
            self.assertEqual(self.rows(lock), [[MOVES.index('thrash')], [2], [2], [0], [-1]])
            lock, r = self.tick(lock)
            self.assertEqual(self.rows(lock)[:3], [[MOVES.index('thrash')], [1], [1]])
            self.assertFalse(bool(r.removed[0]))
            lock = self.hit('thrash', lock, roll=3)            # onRestart: trueDuration 1 < 2, no reset; no new roll
            self.assertEqual(self.rows(lock)[:3], [[MOVES.index('thrash')], [1], [1]])
            lock, r = self.tick(lock)
            self.assertEqual(np.asarray(r.ended).tolist(), [True])
            self.assertEqual(np.asarray(r.fatigue).tolist(), [True])
            self.assertEqual(self.rows(lock), [[0], [0], [0], [0], [-1]])

    def test_outrage_three_turns_then_fatigue(self):
        """trueDuration 3 (roll odd): T, T+1 (restart to 2), T+2, confusion at the T+2 residual."""
        for move, roll in (('outrage', 1), ('petaldance', 3)):
            lock = self.hit(move, self.lm.empty_lock((1,)), roll=roll)
            self.assertEqual(self.rows(lock)[1:3], [[2], [3]])
            lock, _ = self.tick(lock)
            self.assertEqual(self.rows(lock)[1:3], [[1], [2]])
            lock = self.hit(move, lock)
            self.assertEqual(self.rows(lock)[1:3], [[2], [2]])
            lock, r = self.tick(lock)
            self.assertEqual(self.rows(lock)[1:3], [[1], [1]])
            self.assertFalse(bool(r.removed[0]))
            lock = self.hit(move, lock)
            lock, r = self.tick(lock)
            self.assertEqual((bool(r.ended[0]), bool(r.fatigue[0]), int(lock.locked_move[0])), (True, True, 0))

    def test_miss_ends_the_lock_and_confuses_only_when_true_duration_spent(self):
        """A miss skips `self` (sim/battle-actions.ts:1381-1392): no restart, the lock ends at that residual; the
        fatigue confusion follows only when trueDuration has already fallen to 1."""
        lock = self.hit('thrash', self.lm.empty_lock((1,)), roll=1)   # trueDuration 3
        lock, _ = self.tick(lock)                                      # duration 1, trueDuration 2
        lock = self.hit('thrash', lock, landed=False)
        lock, r = self.tick(lock)
        self.assertEqual((bool(r.ended[0]), bool(r.fatigue[0]), int(lock.locked_move[0])), (True, False, 0))

    def test_sleep_deletes_without_confusion_unless_the_duration_expires(self):
        """onResidual's sleep delete has no onEnd (data/conditions.ts:258-261), but an expiring duration runs onEnd
        before onResidual (sim/battle.ts:530-538), so a sleeping holder whose lock expires is still confused."""
        lock = self.lock(move=('thrash', 'thrash'), counter=(2, 1), aux=(2, 1))
        lock, r = self.lm.tail_residual(self.t, lock, eligible=self.b(True, True), asleep=self.b(True, True),
                                        used_struggle=self.b(False, False))
        self.assertEqual(np.asarray(r.ended).tolist(), [False, True])
        self.assertEqual(np.asarray(r.removed).tolist(), [True, True])
        self.assertEqual(np.asarray(r.fatigue).tolist(), [False, True])
        self.assertEqual(np.asarray(lock.locked_move).tolist(), [0, 0])

    def test_protect_resets_duration_when_true_duration_at_least_two(self):
        """data/mods/gen4/moves.ts:1048-1054: duration = 2 if trueDuration >= 2; trueDuration unchanged."""
        lock = self.lock(move=('thrash', 'outrage', 'rollout', 0), counter=(1, 1, 1, 0), aux=(2, 1, 2, 0))
        out = self.lm.protect_blocked(self.t, lock, blocked=self.b(True, True, True, True))
        self.assertEqual(np.asarray(out.locked_counter).tolist(), [2, 1, 1, 0])
        self.assertEqual(np.asarray(out.locked_aux).tolist(), [2, 1, 2, 0])
        out = self.lm.protect_blocked(self.t, lock, blocked=self.b(False, False, False, False))
        self.assertEqual(np.asarray(out.locked_counter).tolist(), [1, 1, 1, 0])

    def test_fatigue_confusion(self):
        """addVolatile('confusion'): fails if already confused or on Own Tempo (data/abilities.ts:3151-3153);
        time = random(2,6) = 2 + roll (data/conditions.ts:173-174)."""
        got = self.lm.fatigue_confusion(self.b(True, True, True, False), self.arr([0, 0, 3, 0]),
                                        own_tempo=self.b(False, True, False, False), roll=self.arr([3, 0, 0, 1]))
        self.assertEqual(np.asarray(got).tolist(), [5, 0, 3, 0])

    def test_non_members_do_not_lock(self):
        lock = self.lm.after_hit(self.t, self.mv('tackle', 'hyperbeam', 'rollout', 'bide'), self.lm.empty_lock((4,)),
                                 landed=self.b(True, True, True, True), true_roll=self.arr([1, 1, 1, 1]),
                                 uproar_roll=self.arr([3, 3, 3, 3]))
        self.assertEqual(self.rows(lock), self.rows(self.lm.empty_lock((4,))))

    # ---------------------------------------------------------------------------------------- Rollout family

    def rollout_turn(self, move, lock, curl=False, power=30):
        lock = self.lm.modify_move(self.t, self.mv(move), lock, acts=self.b(True), asleep=self.b(False),
                                   has_target=self.b(True))
        bp, lock = self.lm.rollout_base_power(self.t, self.mv(move), lock, power=self.arr([power]),
                                              asleep=self.b(False), defense_curl=self.b(curl), eligible=self.b(True))
        locked_before_tick = int(lock.locked_counter[0])
        lock, r = self.tick(lock)
        return int(bp[0]), locked_before_tick, lock, r

    def test_rollout_doubles_five_times_then_ends(self):
        """data/moves.ts:15372-15390: 30, 60, 120, 240, 480; duration 2 after hits 1-4, 1 after hit 5."""
        for move in ('rollout', 'iceball'):
            lock = self.lm.empty_lock((1,))
            powers, durations = [], []
            for turn in range(5):
                bp, duration, lock, r = self.rollout_turn(move, lock)
                powers.append(bp)
                durations.append(duration)
                self.assertEqual(bool(r.removed[0]), turn == 4, (move, turn))
            self.assertEqual(powers, [30, 60, 120, 240, 480], move)
            self.assertEqual(durations, [2, 2, 2, 2, 1], move)
            self.assertEqual(self.rows(lock), self.rows(self.lm.empty_lock((1,))))

    def test_defense_curl_doubles_rollout(self):
        """data/moves.ts:15385-15387: x2 after the hit-count doubling."""
        lock = self.lm.empty_lock((1,))
        powers = []
        for _ in range(5):
            bp, _, lock, _ = self.rollout_turn('rollout', lock, curl=True)
            powers.append(bp)
        self.assertEqual(powers, [60, 120, 240, 480, 960])

    def test_rollout_miss_ends_at_the_residual(self):
        """onModifyMove adds the duration-1 volatile before accuracy; a miss never reaches basePowerCallback, so
        the duration is not raised and the lock ends at this residual (gen3/scripts.ts:163, 386-410)."""
        lock = self.lm.modify_move(self.t, self.mv('rollout'), self.lm.empty_lock((1,)), acts=self.b(True),
                                   asleep=self.b(False), has_target=self.b(True))
        self.assertEqual(self.rows(lock)[:3], [[MOVES.index('rollout')], [1], [0]])
        lock, r = self.tick(lock)
        self.assertEqual((bool(r.ended[0]), bool(r.removed[0]), int(lock.locked_move[0])), (True, True, 0))
        # A miss mid-sequence: after two hits (duration 1 after the residual), no callback -> the lock ends.
        lock = self.lm.empty_lock((1,))
        for _ in range(2):
            _, _, lock, _ = self.rollout_turn('rollout', lock)
        self.assertEqual(self.rows(lock)[1:3], [[1], [2]])
        lock, r = self.tick(lock)
        self.assertEqual(int(lock.locked_move[0]), 0)

    def test_rollout_asleep_or_targetless_does_not_lock(self):
        """onModifyMove returns for a sleeping user or no target; basePowerCallback then gives the base power
        (x2 under Defense Curl) without a hit count (Sleep Talk calling Rollout)."""
        lock = self.lm.modify_move(self.t, self.mv('rollout', 'iceball'), self.lm.empty_lock((2,)),
                                   acts=self.b(True, True), asleep=self.b(True, False), has_target=self.b(True, False))
        self.assertEqual(np.asarray(lock.locked_move).tolist(), [0, 0])
        bp, lock = self.lm.rollout_base_power(self.t, self.mv('rollout', 'iceball'), lock, power=self.arr([30, 30]),
                                              asleep=self.b(True, False), defense_curl=self.b(True, False),
                                              eligible=self.b(True, True))
        self.assertEqual(np.asarray(bp).tolist(), [60, 30])
        self.assertEqual(np.asarray(lock.locked_aux).tolist(), [0, 0])

    def test_rollout_struggle_drops_the_lock(self):
        """onResidual: lastMove Struggle deletes the volatile (data/moves.ts:15421-15426)."""
        lock = self.lock(move=('rollout',), counter=(2,), aux=(2,))
        lock, r = self.tick(lock, struggle=True)
        self.assertEqual((bool(r.ended[0]), bool(r.removed[0]), int(lock.locked_move[0])), (False, True, 0))

    def test_other_moves_keep_their_power(self):
        lock = self.lock(move=('rollout', 'rollout'), counter=(1, 1), aux=(3, 3))
        bp, out = self.lm.rollout_base_power(self.t, self.mv('tackle', 'rollout'), lock, power=self.arr([40, 30]),
                                             asleep=self.b(False, False), defense_curl=self.b(True, False),
                                             eligible=self.b(True, False))
        self.assertEqual(np.asarray(bp).tolist(), [40, 30])
        self.assertEqual(self.rows(out), self.rows(lock))

    # --------------------------------------------------------------------------------------------------- Uproar

    def test_uproar_duration_and_upkeep(self):
        """duration random(2,6) = 2 + roll (data/mods/gen3/moves.ts:647-649); order-10 residual: -1, upkeep while
        alive, onEnd at 0; no onRestart."""
        for roll in range(4):
            lock = self.hit('uproar', self.lm.empty_lock((1,)), uproar_roll=roll)
            self.assertEqual(self.rows(lock)[:3], [[MOVES.index('uproar')], [2 + roll], [0]])
            lock = self.hit('uproar', lock, uproar_roll=(roll + 1) % 4)   # a later hit changes nothing
            self.assertEqual(int(lock.locked_counter[0]), 2 + roll)
            upkeeps = 0
            for _ in range(2 + roll):
                self.assertNotEqual(int(lock.locked_move[0]), 0)
                lock, r = self.lm.uproar_residual(self.t, lock, eligible=self.b(True), used_struggle=self.b(False))
                upkeeps += int(r.upkeep[0])
            self.assertEqual((bool(r.ended[0]), int(lock.locked_move[0]), upkeeps), (True, 0, 1 + roll))

    def test_uproar_struggle_deletes_but_still_prints_upkeep(self):
        lock = self.lock(move=('uproar',), counter=(3,))
        lock, r = self.lm.uproar_residual(self.t, lock, eligible=self.b(True), used_struggle=self.b(True))
        self.assertEqual((bool(r.ended[0]), bool(r.removed[0]), bool(r.upkeep[0]), int(lock.locked_move[0])),
                         (False, True, True, 0))

    def test_residual_passes_are_disjoint(self):
        """Uproar ticks only at order 10/11; the tail pass ticks lockedmove, rollout, iceball and bide only."""
        lock = self.lock(move=('uproar', 'thrash', 'rollout', 'bide'), counter=(3, 2, 2, 3), aux=(0, 2, 1, 0))
        tail, _ = self.lm.tail_residual(self.t, lock, eligible=self.b(True, True, True, True),
                                        asleep=self.b(False, False, False, False),
                                        used_struggle=self.b(False, False, False, False))
        self.assertEqual(np.asarray(tail.locked_counter).tolist(), [3, 1, 1, 2])
        upro, _ = self.lm.uproar_residual(self.t, lock, eligible=self.b(True, True, True, True),
                                          used_struggle=self.b(False, False, False, False))
        self.assertEqual(np.asarray(upro.locked_counter).tolist(), [2, 2, 2, 3])
        # A holder the Residual event skips (fainted / not eligible) keeps its leaves.
        same, _ = self.lm.tail_residual(self.t, lock, eligible=self.b(False, False, False, False),
                                        asleep=self.b(True, True, True, True),
                                        used_struggle=self.b(True, True, True, True))
        self.assertEqual(self.rows(same), self.rows(lock))

    def test_uproar_sleep_block_and_wake(self):
        """onAnySetStatus blocks slp while any active holds uproar (data/moves.ts:20260-20269); onTryHit wakes on a
        landed Uproar only (singleEvent TryHit inside moveHit, sim/battle-actions.ts:1104-1106)."""
        up, th = MOVES.index('uproar'), MOVES.index('thrash')
        got = self.lm.sleep_blocked(self.t, self.arr([[up, 0], [0, up], [th, 0], [0, 0]]))
        self.assertEqual(np.asarray(got).tolist(), [True, True, False, False])
        got = self.lm.uproar_wakes(self.t, self.mv('uproar', 'uproar', 'thrash'), landed=self.b(True, False, True))
        self.assertEqual(np.asarray(got).tolist(), [True, False, False])

    # ----------------------------------------------------------------------------------------------------- Bide

    def bide_turn(self, lock, can_act=True):
        return self.lm.bide_before_move(self.t, lock, eligible=self.b(True), can_act=self.b(can_act))

    def accumulate(self, lock, damage, source):
        return self.lm.bide_accumulate(self.t, lock, damage=self.arr([damage]), source=self.arr([source]),
                                       landed=self.b(True))

    def test_bide_charges_two_turns_and_releases_double(self):
        """duration 3 (data/moves.ts:1280); the middle turn ends before PP (beforeMoveCallback); at duration 1 the
        release deals 2 x totalDamage (data/mods/gen3/moves.ts:64-98)."""
        lock = self.lm.bide_start(self.t, self.mv('bide'), self.lm.empty_lock((1,)), landed=self.b(True))
        self.assertEqual(self.rows(lock), [[MOVES.index('bide')], [3], [0], [0], [-1]])
        lock = self.accumulate(lock, 40, 2)                        # a later attacker hit on the start turn
        lock, r = self.tick(lock)
        self.assertEqual((int(lock.locked_counter[0]), bool(r.removed[0])), (2, False))
        lock, turn = self.bide_turn(lock)
        self.assertEqual([bool(turn.charging[0]), bool(turn.release[0]), bool(turn.fail[0])], [True, False, False])
        self.assertEqual(int(lock.locked_move[0]), MOVES.index('bide'))
        lock = self.accumulate(lock, 25, 3)                        # the foe switched; last source wins
        self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (65, 3))
        lock, _ = self.tick(lock)
        self.assertEqual(int(lock.locked_counter[0]), 1)
        lock, turn = self.bide_turn(lock)
        self.assertEqual([bool(turn.release[0]), int(turn.damage[0]), bool(turn.at_self[0])], [True, 130, False])
        self.assertEqual(self.rows(lock), self.rows(self.lm.empty_lock((1,))))

    def test_bide_fails_without_damage_or_source(self):
        lock = self.lock(move=('bide', 'bide'), counter=(1, 1), damage=(0, 50), source=(4, -1))
        lock, turn = self.lm.bide_before_move(self.t, lock, eligible=self.b(True, True), can_act=self.b(True, True))
        self.assertEqual(np.asarray(turn.fail).tolist(), [True, True])
        self.assertEqual(np.asarray(turn.release).tolist(), [False, False])
        self.assertEqual(np.asarray(turn.damage).tolist(), [0, 0])
        self.assertEqual(np.asarray(lock.locked_move).tolist(), [0, 0])

    def test_bide_aborted_turn_removes_it(self):
        """onMoveAborted (data/moves.ts:1326-1328): sleep, paralysis, flinch or a confusion self-hit ends Bide."""
        lock = self.lock(move=('bide', 'bide'), counter=(2, 1), damage=(30, 30), source=(1, 1))
        lock, turn = self.lm.bide_before_move(self.t, lock, eligible=self.b(True, True), can_act=self.b(False, False))
        self.assertEqual(np.asarray(turn.aborted).tolist(), [True, True])
        self.assertFalse(np.asarray(turn.release).any())
        self.assertEqual(np.asarray(lock.locked_move).tolist(), [0, 0])

    def test_bide_counts_a_confusion_self_hit_as_its_own_source(self):
        """Gen 3 confusion damages with effectType 'Move' and source = the holder (data/mods/gen4/conditions.ts:
        79-83), which Bide's onDamage counts (data/moves.ts:1287-1291): the release then targets the holder."""
        lock = self.lock(move=('bide',), counter=(1,), damage=(20,), source=(2,))
        lock = self.accumulate(lock, 12, self.lm.BIDE_SOURCE_SELF)
        lock, turn = self.bide_turn(lock)
        self.assertEqual([bool(turn.release[0]), int(turn.damage[0]), bool(turn.at_self[0])], [True, 64, True])

    def test_bide_accumulate_ignores_other_holders(self):
        lock = self.lock(move=(0, 'thrash'), counter=(0, 2), aux=(0, 2))
        out = self.lm.bide_accumulate(self.t, lock, damage=self.arr([50, 50]), source=self.arr([1, 1]),
                                      landed=self.b(True, True))
        self.assertEqual(self.rows(out), self.rows(lock))

    def test_bide_expires_silently_if_it_never_released(self):
        lock = self.lock(move=('bide',), counter=(1,), damage=(10,), source=(0,))
        lock, r = self.tick(lock)
        self.assertEqual((bool(r.ended[0]), bool(r.fatigue[0]), int(lock.locked_move[0])), (True, False, 0))

    # -------------------------------------------------------------------------------------- request, PP, curl

    def test_request_slots(self):
        """getMoves(lockedMove): only the locked slot (sim/pokemon.ts:994-1000), else the move by name (slot 0 here,
        as the Solar Beam lock does); unlocked lanes report no lock."""
        th = MOVES.index('thrash')
        slots, held = self.lm.request_slots(self.arr([th, th, 0]),
                                            self.arr([[1, th, 3, 4], [1, 2, 3, 4], [1, th, 3, 4]]))
        self.assertEqual(np.asarray(slots).tolist(), [[False, True, False, False], [True, False, False, False],
                                                      [False, False, False, False]])
        self.assertEqual(np.asarray(held).tolist(), [True, True, False])

    def test_pp_exempt_only_while_locked(self):
        """sim/battle-actions.ts:336-347: deductPP only when getLockedMove() is unset."""
        got = self.lm.pp_exempt(self.arr([0, MOVES.index('thrash'), MOVES.index('bide')]))
        self.assertEqual(np.asarray(got).tolist(), [False, True, True])

    def test_defense_curl_volatile(self):
        """volatileStatus defensecurl on every execution; onRestart null keeps it (data/moves.ts:3440-3444)."""
        j = self.j
        vol = j.asarray([0, 4, DEFENSE_CURL_BIT, 0], j.uint32)
        out = self.lm.set_defense_curl(self.t, self.mv('defensecurl', 'defensecurl', 'defensecurl', 'harden'), vol,
                                       acts=self.b(True, True, True, True))
        self.assertEqual(np.asarray(out).tolist(), [DEFENSE_CURL_BIT, 4 | DEFENSE_CURL_BIT, DEFENSE_CURL_BIT, 0])
        self.assertEqual(out.dtype, j.uint32)
        out = self.lm.set_defense_curl(self.t, self.mv('defensecurl'), j.asarray([0], j.uint32), acts=self.b(False))
        self.assertEqual(np.asarray(out).tolist(), [0])
        self.assertEqual(np.asarray(self.lm.defense_curl_active(vol)).tolist(), [False, False, True, False])

    def test_clear_and_empty(self):
        lock = self.lock(move=('bide', 'thrash'), counter=(2, 1), aux=(0, 2), damage=(9, 0), source=(3, -1))
        out = self.lm.clear(lock, self.b(True, False))
        self.assertEqual(self.rows(out), [[0, MOVES.index('thrash')], [0, 1], [0, 2], [0, 0], [-1, -1]])
        self.assertEqual(self.rows(self.lm.empty_lock((2,))), [[0, 0], [0, 0], [0, 0], [0, 0], [-1, -1]])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda lock, landed, roll: self.lm.after_hit(self.t, self.mv('thrash', 'uproar'), lock,
                                                                  landed=landed, true_roll=roll, uproar_roll=roll))
        out = fn(self.lm.empty_lock((2,)), self.b(True, True), self.arr([1, 3]))
        self.assertEqual(np.asarray(out.locked_counter).tolist(), [2, 5])
        self.assertEqual(np.asarray(out.locked_aux).tolist(), [3, 0])
        self.assertEqual(out.locked_move.shape, (2,))


if __name__ == '__main__':
    unittest.main()
