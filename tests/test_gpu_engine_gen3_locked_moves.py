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
  duration, upkeep and sleep block, Bide's charge, accumulation and release, the request mask and PP exemption;
  M03-amend: concurrent lock volatiles (one slot per volatile id, oldest decides LockMove), the Encore/Metronome
  counterexample, the confusion self-hit abort that clears Bide, Bide's release target and the one locked choice;
  M03-amend2: Bide's source domain (opposing, invalid, self), the kick-crash self source (both kicks, Focus Band,
  later foe damage, ordinary abort) and the self-target release.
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
OTHER_MOVES = ('tackle', 'struggle', 'protect', 'hyperbeam', 'solarbeam', 'harden', 'sleeptalk', 'metronome',
               'encore')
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
# One slot per independently keyed volatile id: 'lockedmove' (data/conditions.ts:253), 'rollout' (data/moves.ts:
# 15398), 'iceball' (:9272), 'uproar' (:20227), 'bide' (:1274).
L, R, I, U, BI = 0, 1, 2, 3, 4
SLOTS = {'thrash': L, 'outrage': L, 'petaldance': L, 'rollout': R, 'iceball': I, 'uproar': U, 'bide': BI}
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

    def test_slot_rows(self):
        row = np.asarray(self.t.slot)
        self.assertEqual(row.dtype, np.int32)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(int(row[i]), SLOTS.get(move, -1))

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
        # M03-amend2: a surviving kick crash persists the holder as lastDamageSource (data/mods/gen3/moves.ts:357-380,
        # data/moves.ts:1286-1291); encoded as 6 in the same int32 leaf, beside -1 and opposing 0..5.
        self.assertEqual(lm.BIDE_SOURCE_SELF, 6)
        self.assertEqual(lm.LOCK_SLOT, SLOTS)
        self.assertEqual((lm.SLOT_LOCKEDMOVE, lm.SLOT_ROLLOUT, lm.SLOT_ICEBALL, lm.SLOT_UPROAR, lm.SLOT_BIDE,
                          lm.N_SLOTS, lm.SLOT_NONE), (L, R, I, U, BI, 5, -1))
        self.assertEqual(tuple(lm.TAIL_SLOTS), (L, R, I, BI))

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
        allowed = {'kind': {MOVES.index(m) for m in KINDS}, 'slot': {MOVES.index(m) for m in SLOTS},
                   'defense_curl': {MOVES.index('defensecurl')}}
        empty = {'kind': 0, 'slot': -1, 'defense_curl': False}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            self.assertEqual({int(i) for i in np.argwhere(a != b)[:, 0]}, allowed[field], field)
            self.assertTrue((b == empty[field]).all(), field)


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

    def test_metronome_can_call_every_lock_member_and_lacks_failencore(self):
        """The concurrent-lock counterexample needs: Gen 3 Metronome without `failencore` (data/mods/gen4/moves.ts:
        861), and the metronome flag on Uproar (data/mods/gen5/moves.ts:945), Rollout (data/moves.ts:15395) and
        Thrash (:19388)."""
        self.assertNotIn('failencore', self.facts['metronome']['flags'])
        for move in ('uproar', 'rollout', 'iceball', 'thrash', 'outrage', 'petaldance', 'bide'):
            with self.subTest(move=move):
                self.assertEqual(self.facts[move]['flags'].get('metronome'), 1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case. Expected values are literals traced to the simulator lines in
    each docstring, never computed by the module."""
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

    def lock(self, *lanes):
        """A [n] Lock, one dict per lane: {slot: (move name, counter, aux, stamp)} plus optional 'damage', 'source'
        and 'clock' (default: the largest stamp). Omitted slots are absent (all zero)."""
        n = len(lanes)
        leaves = {k: [[0] * 5 for _ in range(n)] for k in ('move', 'counter', 'aux', 'stamp')}
        clock, damage, source = [], [], []
        for i, lane in enumerate(lanes):
            lane = dict(lane)
            damage.append(lane.pop('damage', 0))
            source.append(lane.pop('source', -1))
            explicit = lane.pop('clock', None)
            for s, (name, counter, aux, stamp) in lane.items():
                leaves['move'][i][s] = MOVES.index(name)
                leaves['counter'][i][s] = counter
                leaves['aux'][i][s] = aux
                leaves['stamp'][i][s] = stamp
            clock.append(max(leaves['stamp'][i]) if explicit is None else explicit)
        return self.lm.Lock(*(self.arr(leaves[k]) for k in ('move', 'counter', 'aux', 'stamp')),
                            self.arr(clock), self.arr(damage), self.arr(source))

    def rows(self, lock):
        return [np.asarray(x).tolist() for x in lock]

    def slot(self, lock, s, lane=0):
        """[move id, duration, aux] of one slot."""
        return [int(lock.locked_move[lane, s]), int(lock.locked_counter[lane, s]), int(lock.locked_aux[lane, s])]

    def assert_no_lock(self, lock, lane=0):
        self.assertEqual(np.asarray(lock.locked_move[lane]).tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(np.asarray(lock.locked_counter[lane]).tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(np.asarray(lock.locked_stamp[lane]).tolist(), [0, 0, 0, 0, 0])
        self.assertEqual((int(lock.bide_damage[lane]), int(lock.bide_source[lane])), (0, -1))

    def tick(self, lock, asleep=False, struggle=False):
        n = lock.lock_clock.shape[0]
        return self.lm.tail_residual(self.t, lock, eligible=self.b(*[True] * n), asleep=self.b(*[asleep] * n),
                                     used_struggle=self.b(*[struggle] * n))

    def uproar_tick(self, lock, struggle=False):
        n = lock.lock_clock.shape[0]
        return self.lm.uproar_residual(self.t, lock, eligible=self.b(*[True] * n),
                                       used_struggle=self.b(*[struggle] * n))

    def hit(self, move, lock, roll=0, uproar_roll=0, landed=True):
        return self.lm.after_hit(self.t, self.mv(move), lock, landed=self.b(landed), true_roll=self.arr([roll]),
                                 uproar_roll=self.arr([uproar_roll]))

    # ------------------------------------------------------------------------------------------ Thrash family

    def test_thrash_two_turns_then_fatigue(self):
        """trueDuration 2 (roll even): moves on T and T+1, confusion at the T+1 residual (data/conditions.ts:253-281,
        sim/battle.ts:530-538)."""
        th = MOVES.index('thrash')
        for roll in (0, 2):
            lock = self.hit('thrash', self.lm.empty_lock((1,)), roll=roll)
            self.assertEqual(self.rows(lock), [[[th, 0, 0, 0, 0]], [[2, 0, 0, 0, 0]], [[2, 0, 0, 0, 0]],
                                               [[1, 0, 0, 0, 0]], [1], [0], [-1]])
            lock, r = self.tick(lock)
            self.assertEqual(self.slot(lock, L), [th, 1, 1])
            self.assertFalse(bool(r.removed[0, L]))
            lock = self.hit('thrash', lock, roll=3)            # onRestart: trueDuration 1 < 2, no reset; no new roll
            self.assertEqual(self.slot(lock, L), [th, 1, 1])
            lock, r = self.tick(lock)
            self.assertEqual(np.asarray(r.ended).tolist(), [[True, False, False, False, False]])
            self.assertEqual(np.asarray(r.fatigue).tolist(), [True])
            self.assert_no_lock(lock)

    def test_outrage_three_turns_then_fatigue(self):
        """trueDuration 3 (roll odd): T, T+1 (restart to 2), T+2, confusion at the T+2 residual."""
        for move, roll in (('outrage', 1), ('petaldance', 3)):
            lock = self.hit(move, self.lm.empty_lock((1,)), roll=roll)
            self.assertEqual(self.slot(lock, L)[1:], [2, 3])
            lock, _ = self.tick(lock)
            self.assertEqual(self.slot(lock, L)[1:], [1, 2])
            lock = self.hit(move, lock)
            self.assertEqual(self.slot(lock, L)[1:], [2, 2])
            lock, r = self.tick(lock)
            self.assertEqual(self.slot(lock, L)[1:], [1, 1])
            self.assertFalse(bool(r.removed[0, L]))
            lock = self.hit(move, lock)
            lock, r = self.tick(lock)
            self.assertEqual((bool(r.ended[0, L]), bool(r.fatigue[0]), int(lock.locked_move[0, L])), (True, True, 0))

    def test_restart_keeps_the_first_thrash_family_move(self):
        """onRestart (data/conditions.ts:268-272) does not touch effectState.move (set only in onStart, :266): a
        called Outrage restarts a Thrash lockedmove, and LockMove still returns thrash (:282-285)."""
        lock = self.lock({L: ('thrash', 1, 2, 1)})
        lock = self.hit('outrage', lock)
        self.assertEqual(self.slot(lock, L), [MOVES.index('thrash'), 2, 2])

    def test_miss_ends_the_lock_and_confuses_only_when_true_duration_spent(self):
        """A miss skips `self` (sim/battle-actions.ts:1381-1392): no restart, the lock ends at that residual; the
        fatigue confusion follows only when trueDuration has already fallen to 1."""
        lock = self.hit('thrash', self.lm.empty_lock((1,)), roll=1)   # trueDuration 3
        lock, _ = self.tick(lock)                                      # duration 1, trueDuration 2
        lock = self.hit('thrash', lock, landed=False)
        lock, r = self.tick(lock)
        self.assertEqual((bool(r.ended[0, L]), bool(r.fatigue[0]), int(lock.locked_move[0, L])), (True, False, 0))

    def test_sleep_deletes_without_confusion_unless_the_duration_expires(self):
        """onResidual's sleep delete has no onEnd (data/conditions.ts:258-261), but an expiring duration runs onEnd
        before onResidual (sim/battle.ts:530-538), so a sleeping holder whose lock expires is still confused."""
        lock = self.lock({L: ('thrash', 2, 2, 1)}, {L: ('thrash', 1, 1, 1)})
        lock, r = self.lm.tail_residual(self.t, lock, eligible=self.b(True, True), asleep=self.b(True, True),
                                        used_struggle=self.b(False, False))
        self.assertEqual(np.asarray(r.ended[:, L]).tolist(), [False, True])
        self.assertEqual(np.asarray(r.removed[:, L]).tolist(), [True, True])
        self.assertEqual(np.asarray(r.fatigue).tolist(), [False, True])
        self.assertEqual(np.asarray(lock.locked_move[:, L]).tolist(), [0, 0])

    def test_protect_resets_duration_when_true_duration_at_least_two(self):
        """data/mods/gen4/moves.ts:1048-1054: duration = 2 if trueDuration >= 2; trueDuration unchanged. It reads
        source.volatiles['lockedmove'] only, so it applies even when an older uproar decides the forced move (lane 4)
        and never touches the other slots."""
        lock = self.lock({L: ('thrash', 1, 2, 1)}, {L: ('outrage', 1, 1, 1)}, {R: ('rollout', 1, 2, 1)}, {},
                         {U: ('uproar', 3, 0, 1), L: ('thrash', 1, 2, 2)})
        out = self.lm.protect_blocked(self.t, lock, blocked=self.b(True, True, True, True, True))
        self.assertEqual(np.asarray(out.locked_counter).tolist(),
                         [[2, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [2, 0, 0, 3, 0]])
        self.assertEqual(np.asarray(out.locked_aux).tolist(), np.asarray(lock.locked_aux).tolist())
        out = self.lm.protect_blocked(self.t, lock, blocked=self.b(False, False, False, False, False))
        self.assertEqual(self.rows(out), self.rows(lock))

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
        locked_before_tick = int(lock.locked_counter[0, SLOTS[move]])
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
                self.assertEqual(bool(r.removed[0, SLOTS[move]]), turn == 4, (move, turn))
            self.assertEqual(powers, [30, 60, 120, 240, 480], move)
            self.assertEqual(durations, [2, 2, 2, 2, 1], move)
            self.assert_no_lock(lock)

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
        self.assertEqual(self.slot(lock, R), [MOVES.index('rollout'), 1, 0])
        lock, r = self.tick(lock)
        self.assertEqual((bool(r.ended[0, R]), bool(r.removed[0, R]), int(lock.locked_move[0, R])), (True, True, 0))
        # A miss mid-sequence: after two hits (duration 1 after the residual), no callback -> the lock ends.
        lock = self.lm.empty_lock((1,))
        for _ in range(2):
            _, _, lock, _ = self.rollout_turn('rollout', lock)
        self.assertEqual(self.slot(lock, R)[1:], [1, 2])
        lock, r = self.tick(lock)
        self.assertEqual(int(lock.locked_move[0, R]), 0)

    def test_rollout_asleep_or_targetless_does_not_lock(self):
        """onModifyMove returns for a sleeping user or no target; basePowerCallback then gives the base power
        (x2 under Defense Curl) without a hit count (Sleep Talk calling Rollout)."""
        lock = self.lm.modify_move(self.t, self.mv('rollout', 'iceball'), self.lm.empty_lock((2,)),
                                   acts=self.b(True, True), asleep=self.b(True, False), has_target=self.b(True, False))
        self.assertEqual(np.asarray(lock.locked_move).tolist(), [[0] * 5, [0] * 5])
        bp, lock = self.lm.rollout_base_power(self.t, self.mv('rollout', 'iceball'), lock, power=self.arr([30, 30]),
                                              asleep=self.b(True, False), defense_curl=self.b(True, False),
                                              eligible=self.b(True, True))
        self.assertEqual(np.asarray(bp).tolist(), [60, 30])
        self.assertEqual(np.asarray(lock.locked_aux).tolist(), [[0] * 5, [0] * 5])

    def test_rollout_and_ice_ball_are_separate_volatiles(self):
        """onModifyMove checks only its own key (data/moves.ts:15397 'rollout', :9271 'iceball'): an Ice Ball called
        while a rollout volatile exists adds 'iceball' and leaves 'rollout' as it was; its power uses its own
        hitCount (0 -> 30, :9245-9250)."""
        lock = self.lock({R: ('rollout', 2, 1, 1)})
        lock = self.lm.modify_move(self.t, self.mv('iceball'), lock, acts=self.b(True), asleep=self.b(False),
                                   has_target=self.b(True))
        self.assertEqual(self.slot(lock, I), [MOVES.index('iceball'), 1, 0])
        self.assertEqual(np.asarray(lock.locked_stamp).tolist(), [[0, 1, 2, 0, 0]])
        bp, lock = self.lm.rollout_base_power(self.t, self.mv('iceball'), lock, power=self.arr([30]),
                                              asleep=self.b(False), defense_curl=self.b(False), eligible=self.b(True))
        self.assertEqual(int(bp[0]), 30)
        self.assertEqual(self.slot(lock, I), [MOVES.index('iceball'), 2, 1])
        self.assertEqual(self.slot(lock, R), [MOVES.index('rollout'), 2, 1])
        # A second Rollout start while its own volatile exists changes nothing (addVolatile, no onRestart).
        again = self.lm.modify_move(self.t, self.mv('rollout'), lock, acts=self.b(True), asleep=self.b(False),
                                    has_target=self.b(True))
        self.assertEqual(self.rows(again), self.rows(lock))

    def test_rollout_struggle_drops_the_lock(self):
        """onResidual: lastMove Struggle deletes the volatile (data/moves.ts:15421-15426)."""
        lock = self.lock({R: ('rollout', 2, 2, 1)})
        lock, r = self.tick(lock, struggle=True)
        self.assertEqual((bool(r.ended[0, R]), bool(r.removed[0, R]), int(lock.locked_move[0, R])), (False, True, 0))

    def test_other_moves_keep_their_power(self):
        lock = self.lock({R: ('rollout', 1, 3, 1)}, {R: ('rollout', 1, 3, 1)})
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
            self.assertEqual(self.slot(lock, U), [MOVES.index('uproar'), 2 + roll, 0])
            lock = self.hit('uproar', lock, uproar_roll=(roll + 1) % 4)   # a later hit changes nothing
            self.assertEqual(int(lock.locked_counter[0, U]), 2 + roll)
            upkeeps = 0
            for _ in range(2 + roll):
                self.assertNotEqual(int(lock.locked_move[0, U]), 0)
                lock, r = self.uproar_tick(lock)
                upkeeps += int(r.upkeep[0])
            self.assertEqual((bool(r.ended[0, U]), int(lock.locked_move[0, U]), upkeeps), (True, 0, 1 + roll))

    def test_uproar_struggle_deletes_but_still_prints_upkeep(self):
        lock = self.lock({U: ('uproar', 3, 0, 1)})
        lock, r = self.uproar_tick(lock, struggle=True)
        self.assertEqual((bool(r.ended[0, U]), bool(r.removed[0, U]), bool(r.upkeep[0]), int(lock.locked_move[0, U])),
                         (False, True, True, 0))

    def test_residual_passes_are_disjoint(self):
        """Uproar ticks only at order 10/11; the tail pass ticks lockedmove, rollout, iceball and bide only. One
        holder with all five volatiles: each slot ticks once in its own pass."""
        lock = self.lock({L: ('thrash', 2, 2, 1), R: ('rollout', 2, 1, 2), I: ('iceball', 2, 1, 3),
                          U: ('uproar', 3, 0, 4), BI: ('bide', 3, 0, 5)})
        tail, r = self.lm.tail_residual(self.t, lock, eligible=self.b(True), asleep=self.b(False),
                                        used_struggle=self.b(False))
        self.assertEqual(np.asarray(tail.locked_counter).tolist(), [[1, 1, 1, 3, 2]])
        self.assertFalse(np.asarray(r.removed).any())
        upro, r = self.lm.uproar_residual(self.t, lock, eligible=self.b(True), used_struggle=self.b(False))
        self.assertEqual(np.asarray(upro.locked_counter).tolist(), [[2, 2, 2, 2, 3]])
        self.assertEqual(np.asarray(r.upkeep).tolist(), [True])
        # A holder the Residual event skips (fainted / not eligible) keeps its leaves.
        same, _ = self.lm.tail_residual(self.t, lock, eligible=self.b(False), asleep=self.b(True),
                                        used_struggle=self.b(True))
        self.assertEqual(self.rows(same), self.rows(lock))

    def test_uproar_sleep_block_and_wake(self):
        """onAnySetStatus blocks slp while any active holds uproar (data/moves.ts:20260-20269), whichever lock decides
        the holder's forced move; onTryHit wakes after a passed TryHit/immunity check only (singleEvent TryHit inside
        moveHit, sim/battle-actions.ts:1104-1106, before the Substitute check at :1115-1120)."""
        lock = self.lock({U: ('uproar', 2, 0, 1)}, {L: ('thrash', 2, 2, 1), U: ('uproar', 3, 0, 2)},
                         {L: ('thrash', 2, 2, 1)}, {})
        holds = self.lm.holds_uproar(lock)
        self.assertEqual(np.asarray(holds).tolist(), [True, True, False, False])
        got = self.lm.sleep_blocked(self.b([True, False], [False, True], [False, False]))
        self.assertEqual(np.asarray(got).tolist(), [True, True, False])
        got = self.lm.uproar_wakes(self.t, self.mv('uproar', 'uproar', 'thrash'),
                                   try_hit_passed=self.b(True, False, True))
        self.assertEqual(np.asarray(got).tolist(), [True, False, False])

    def test_uproar_starts_beside_an_existing_lockedmove(self):
        """self volatileStatus 'uproar' is its own key (data/moves.ts:20226-20228): it is added with lockedmove
        present, which is left as it was (sim/pokemon.ts:2006-2031 writes only status.id)."""
        lock = self.lock({L: ('thrash', 2, 3, 1)})
        lock = self.hit('uproar', lock, uproar_roll=1)
        self.assertEqual(self.slot(lock, L), [MOVES.index('thrash'), 2, 3])
        self.assertEqual(self.slot(lock, U), [MOVES.index('uproar'), 3, 0])
        self.assertEqual(np.asarray(lock.locked_stamp).tolist(), [[1, 0, 0, 2, 0]])

    # ----------------------------------------------------------------------------------------- concurrent locks

    def test_locked_choice_is_the_oldest_answerer(self):
        """getLockedMove = priorityEvent('LockMove') (sim/pokemon.ts:970-973): stable compareRedirectOrder sort
        (sim/battle.ts:808-809, 428-434) keeps volatile insertion order (:1131-1140), first value wins (:929-937).
        twoturnmove (data/conditions.ts:317-319) and mustrecharge (:377, the engine's move 0) enter as external."""
        up, th, sb = MOVES.index('uproar'), MOVES.index('thrash'), MOVES.index('solarbeam')
        lock = self.lock({U: ('uproar', 3, 0, 1), R: ('rollout', 2, 1, 2)},
                         {L: ('thrash', 2, 3, 1), U: ('uproar', 4, 0, 2)},
                         {R: ('rollout', 1, 0, 5), I: ('iceball', 2, 1, 4)},
                         {})
        got = self.lm.locked_choice(lock)
        self.assertEqual(np.asarray(got.move).tolist(), [up, th, MOVES.index('iceball'), 0])
        self.assertEqual(np.asarray(got.held).tolist(), [True, True, True, False])
        self.assertEqual(np.asarray(got.source).tolist(), [U, L, I, -1])
        charge = (self.b(True, False, False, True), self.arr([sb, 0, 0, sb]), self.arr([3, 0, 0, 7]))
        recharge = (self.b(False, False, True, False), self.arr([0, 0, 0, 0]), self.arr([0, 0, 3, 0]))
        got = self.lm.locked_choice(lock, external=(charge, recharge))
        self.assertEqual(np.asarray(got.move).tolist(), [up, th, 0, sb])
        self.assertEqual(np.asarray(got.held).tolist(), [True, True, True, True])
        self.assertEqual(np.asarray(got.source).tolist(), [U, L, 6, 5])

    def test_take_stamp(self):
        lock = self.lock({U: ('uproar', 3, 0, 2)}, {U: ('uproar', 3, 0, 2)})
        out, stamp = self.lm.take_stamp(lock, self.b(True, False))
        self.assertEqual(np.asarray(stamp).tolist(), [3, 0])
        self.assertEqual(np.asarray(out.lock_clock).tolist(), [3, 2])

    def test_encore_metronome_concurrent_lock_counterexample(self):
        """The reviewer's sequence (M03 item 1), traced in the simulator:
        T1 Metronome calls Uproar: self 'uproar' (data/moves.ts:20226-20228), duration 2 + roll 2 = 4; the slower foe
           Encores Metronome (lastMove = Metronome, sim/pokemon.ts:925-935; no failencore, gen4/moves.ts:861).
        T2 LockMove gives uproar; OverrideAction turns it into Metronome (data/moves.ts:4760-4762,
           sim/battle-actions.ts:284-292); no PP (getLockedMove set, :336-347); Metronome calls Rollout: 'rollout'
           is added beside 'uproar' (data/moves.ts:15396-15398), BP 30, hitCount 1, duration 2.
        T3 Metronome calls Thrash: 'lockedmove' added (trueDuration 2 + (1 & 1) = 3); Rollout was not used, so its
           duration 1 runs out at the residual.
        T4 Metronome calls Thrash again: onRestart (trueDuration 2 >= 2 -> duration 2); Uproar's duration reaches 0.
        T5 the forced move is thrash, the actual locked identity, not the transport slot 0 (Metronome).
        """
        up, ro, th = MOVES.index('uproar'), MOVES.index('rollout'), MOVES.index('thrash')
        lock = self.lm.empty_lock((1,))
        # T1
        lock = self.hit('uproar', lock, uproar_roll=2)
        self.assertEqual(self.slot(lock, U), [up, 4, 0])
        lock, _ = self.uproar_tick(lock)
        lock, _ = self.tick(lock)
        self.assertEqual(self.slot(lock, U), [up, 3, 0])
        # T2
        choice = self.lm.locked_choice(lock)
        self.assertEqual((int(choice.move[0]), int(choice.source[0])), (up, U))
        self.assertEqual(np.asarray(self.lm.pp_exempt(lock)).tolist(), [True])
        lock = self.lm.modify_move(self.t, self.mv('rollout'), lock, acts=self.b(True), asleep=self.b(False),
                                   has_target=self.b(True))
        bp, lock = self.lm.rollout_base_power(self.t, self.mv('rollout'), lock, power=self.arr([30]),
                                              asleep=self.b(False), defense_curl=self.b(False), eligible=self.b(True))
        self.assertEqual(int(bp[0]), 30)
        self.assertEqual(self.slot(lock, R), [ro, 2, 1])
        self.assertEqual(self.slot(lock, U), [up, 3, 0])            # the first volatile is not removed
        self.assertEqual(int(self.lm.locked_choice(lock).move[0]), up)
        lock, _ = self.uproar_tick(lock)
        lock, _ = self.tick(lock)
        self.assertEqual((self.slot(lock, U), self.slot(lock, R)), ([up, 2, 0], [ro, 1, 1]))
        # T3
        lock = self.hit('thrash', lock, roll=1)
        self.assertEqual(self.slot(lock, L), [th, 2, 3])
        self.assertEqual(np.asarray(lock.locked_stamp).tolist(), [[3, 2, 0, 1, 0]])
        self.assertEqual(int(self.lm.locked_choice(lock).move[0]), up)
        lock, _ = self.uproar_tick(lock)
        lock, r = self.tick(lock)
        self.assertEqual(np.asarray(r.ended).tolist(), [[False, True, False, False, False]])
        self.assertEqual((self.slot(lock, U), self.slot(lock, R), self.slot(lock, L)),
                         ([up, 1, 0], [0, 0, 0], [th, 1, 2]))
        # T4
        lock = self.hit('thrash', lock)
        self.assertEqual(self.slot(lock, L), [th, 2, 2])
        lock, r = self.uproar_tick(lock)
        self.assertEqual(np.asarray(r.ended).tolist(), [[False, False, False, True, False]])
        lock, r = self.tick(lock)
        self.assertEqual(self.slot(lock, L), [th, 1, 1])
        # T5
        choice = self.lm.locked_choice(lock)
        self.assertEqual((int(choice.move[0]), bool(choice.held[0]), int(choice.source[0])), (th, True, L))
        met = MOVES.index('metronome')
        slots, held = self.lm.request_slots(choice.move, self.arr([[met, MOVES.index('tackle'), 3, 4]]))
        self.assertEqual(np.asarray(slots).tolist(), [[True, False, False, False]])   # transport only
        self.assertEqual(np.asarray(held).tolist(), [True])
        lock, r = self.tick(lock)                                   # no Thrash hit on T5 -> fatigue (trueDuration 1)
        self.assertEqual((bool(r.ended[0, L]), bool(r.fatigue[0])), (True, True))
        self.assert_no_lock(lock)

    # ----------------------------------------------------------------------------------------------------- Bide

    def bide_turn(self, lock, can_act=True, executing_bide=True, foe=3):
        return self.lm.bide_before_move(self.t, lock, eligible=self.b(True), can_act=self.b(can_act),
                                        executing_bide=self.b(executing_bide), foe_active=self.arr([foe]))

    def accumulate(self, lock, damage, source):
        return self.lm.bide_accumulate(self.t, lock, damage=self.arr([damage]), source=self.arr([source]),
                                       landed=self.b(True))

    def test_bide_charges_two_turns_and_releases_double(self):
        """duration 3 (data/moves.ts:1280); the middle turn ends before PP (beforeMoveCallback); at duration 1 the
        release deals 2 x totalDamage at the foe active (data/mods/gen3/moves.ts:64-98)."""
        bi = MOVES.index('bide')
        lock = self.lm.bide_start(self.t, self.mv('bide'), self.lm.empty_lock((1,)), landed=self.b(True))
        self.assertEqual(self.rows(lock), [[[0, 0, 0, 0, bi]], [[0, 0, 0, 0, 3]], [[0] * 5], [[0, 0, 0, 0, 1]], [1],
                                           [0], [-1]])
        lock = self.accumulate(lock, 40, 2)                        # a later attacker hit on the start turn
        lock, r = self.tick(lock)
        self.assertEqual((int(lock.locked_counter[0, BI]), bool(r.removed[0, BI])), (2, False))
        lock, turn = self.bide_turn(lock, foe=3)
        self.assertEqual([bool(turn.activate[0]), bool(turn.stops_move[0]), bool(turn.release[0]),
                          bool(turn.fail[0])], [True, True, False, False])
        self.assertEqual(int(lock.locked_move[0, BI]), bi)
        lock = self.accumulate(lock, 25, 3)                        # the foe switched; last source wins
        self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (65, 3))
        lock, _ = self.tick(lock)
        self.assertEqual(int(lock.locked_counter[0, BI]), 1)
        lock, turn = self.bide_turn(lock, foe=3)
        self.assertEqual([bool(turn.release[0]), int(turn.damage[0]), int(turn.target[0]), bool(turn.retargeted[0])],
                         [True, 130, 3, False])
        self.assert_no_lock(lock)

    def test_bide_release_retargets_an_inactive_source(self):
        """`if (!target.isActive)` -> getRandomTarget(pokemon, pound) (data/mods/gen3/moves.ts:76-83), which in
        singles is foe.active[0] (sim/battle.ts:2542): the release hits the current foe active."""
        lock = self.lock({BI: ('bide', 1, 0, 1), 'damage': 50, 'source': 1})
        lock, turn = self.bide_turn(lock, foe=4)
        self.assertEqual([bool(turn.release[0]), int(turn.damage[0]), int(turn.target[0]), bool(turn.retargeted[0])],
                         [True, 100, 4, True])
        self.assert_no_lock(lock)

    def test_bide_fails_without_damage_or_source(self):
        lock = self.lock({BI: ('bide', 1, 0, 1), 'damage': 0, 'source': 4}, {BI: ('bide', 1, 0, 1), 'damage': 50})
        lock, turn = self.lm.bide_before_move(self.t, lock, eligible=self.b(True, True), can_act=self.b(True, True),
                                              executing_bide=self.b(True, True), foe_active=self.arr([4, 4]))
        self.assertEqual(np.asarray(turn.fail).tolist(), [True, True])
        self.assertEqual(np.asarray(turn.release).tolist(), [False, False])
        self.assertEqual(np.asarray(turn.damage).tolist(), [0, 0])
        self.assertEqual(np.asarray(turn.target).tolist(), [-1, -1])
        self.assertEqual(np.asarray(lock.locked_move[:, BI]).tolist(), [0, 0])

    def test_bide_aborted_turn_removes_it(self):
        """onMoveAborted (data/moves.ts:1326-1328): sleep, paralysis, flinch or a confusion self-hit ends Bide."""
        lock = self.lock({BI: ('bide', 2, 0, 1), 'damage': 30, 'source': 1},
                         {BI: ('bide', 1, 0, 1), 'damage': 30, 'source': 1})
        lock, turn = self.lm.bide_before_move(self.t, lock, eligible=self.b(True, True), can_act=self.b(False, False),
                                              executing_bide=self.b(True, True), foe_active=self.arr([1, 1]))
        self.assertEqual(np.asarray(turn.aborted).tolist(), [True, True])
        self.assertFalse(np.asarray(turn.release).any())
        self.assertEqual(np.asarray(lock.locked_move[:, BI]).tolist(), [0, 0])
        self.assertEqual(np.asarray(lock.bide_damage).tolist(), [0, 0])

    def test_bide_confusion_self_hit_accumulates_then_aborts_and_clears(self):
        """M03-amend item 2. Confusion's onBeforeMove (priority 3, data/conditions.ts:179; Gen 3 body
        data/mods/gen4/conditions.ts:67-85) damages the holder with effectType 'Move', so Bide's onDamage adds 12
        (data/moves.ts:1286-1291): 20 + 12 = 32, transiently. Confusion then returns false before Bide's own
        onBeforeMove (priority 0), BeforeMove is false, MoveAborted runs and Bide is REMOVED
        (sim/battle-actions.ts:312-320, data/moves.ts:1326-1328): no release, no damage, no self-source left."""
        for counter in (1, 2):
            lock = self.lock({BI: ('bide', counter, 0, 1), 'damage': 20, 'source': 2})
            transient = self.lm.bide_self_hit(lock, damage=self.arr([12]), self_hit=self.b(True))
            self.assertEqual(int(transient[0]), 32)
            self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (20, 2))   # nothing written
            lock, turn = self.bide_turn(lock, can_act=False)
            self.assertEqual([bool(turn.aborted[0]), bool(turn.release[0]), bool(turn.fail[0]), int(turn.damage[0]),
                              int(turn.target[0])], [True, False, False, 0, -1])
            self.assert_no_lock(lock)

    def test_bide_accumulate_source_domain(self):
        """M03-amend2 source domain: -1 none, 0..5 opposing party index, 6 = the holder itself. Lanes: opposing 2
        and 5 are stored (last source wins, data/moves.ts:1289-1290); the legitimate self source 6 is stored; the
        invalid values 7, -1 and -2 are ignored (nothing written)."""
        base = {BI: ('bide', 2, 0, 1), 'damage': 10, 'source': 0}
        lock = self.lock(*[base] * 6)
        out = self.lm.bide_accumulate(self.t, lock, damage=self.arr([7] * 6), source=self.arr([2, 5, 6, 7, -1, -2]),
                                      landed=self.b(*[True] * 6))
        self.assertEqual(np.asarray(out.bide_damage).tolist(), [17, 17, 17, 10, 10, 10])
        self.assertEqual(np.asarray(out.bide_source).tolist(), [2, 5, 6, 0, 0, 0])
        self.assertEqual(np.asarray(out.locked_move).tolist(), np.asarray(lock.locked_move).tolist())
        self.assertEqual(np.asarray(out.bide_source).dtype, np.int32)

    def crash(self, lock, crash, hp=100, band=False, crashed=True):
        return self.lm.bide_crash(self.t, lock, crash=self.arr([crash]), hp=self.arr([hp]),
                                  focus_band=self.b(band), crashed=self.b(crashed))

    def test_bide_kick_crash_leaves_a_self_source_both_variants(self):
        """The reviewer's M03-amend2 counterexample, for Jump Kick and High Jump Kick (identical onMoveFail bodies,
        data/mods/gen3/moves.ts:360-365 and :375-380, so the module is move-agnostic; the two lanes use the crash
        amounts 23 and 31 only to tell them apart).
        T1 Metronome calls Bide: duration 3, residual -> 2; the slower foe Encores Metronome.
        T2 Bide's non-final onBeforeMove: -activate; the executing move is Metronome, so beforeMoveCallback does not
           stop it (data/moves.ts:1276-1278); Metronome calls the kick, it misses a non-immune target, the user
           survives the crash: Bide stores the crash and SELF (data/moves.ts:1286-1291); no MoveAborted. Residual
           -> 1.
        T3 duration 1: target = lastDamageSource = the holder, active, not replaced (data/mods/gen3/moves.ts:71-83):
           2 x crash at the holder itself."""
        bi = MOVES.index('bide')
        for variant, amount in (('jumpkick', 23), ('highjumpkick', 31)):
            with self.subTest(variant=variant):
                lock = self.lm.bide_start(self.t, self.mv('bide'), self.lm.empty_lock((1,)), landed=self.b(True))
                lock, _ = self.tick(lock)
                self.assertEqual(int(lock.locked_counter[0, BI]), 2)
                lock, turn = self.bide_turn(lock, executing_bide=False, foe=3)
                self.assertEqual([bool(turn.activate[0]), bool(turn.stops_move[0]), bool(turn.aborted[0])],
                                 [True, False, False])
                lock = self.crash(lock, amount, hp=100)
                self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (amount, 6))
                self.assertEqual(int(lock.locked_move[0, BI]), bi)            # not aborted
                lock, _ = self.tick(lock)
                self.assertEqual(int(lock.locked_counter[0, BI]), 1)
                lock, turn = self.bide_turn(lock, executing_bide=False, foe=3)
                self.assertEqual([bool(turn.release[0]), bool(turn.fail[0]), int(turn.damage[0]), int(turn.target[0]),
                                  bool(turn.self_target[0]), bool(turn.retargeted[0])],
                                 [True, False, 2 * amount, 6, True, False])
                self.assert_no_lock(lock)

    def test_bide_later_opponent_damage_replaces_the_self_source(self):
        """Last source wins (data/moves.ts:1290): a foe hit after the crash makes the release hit the foe; a crash
        after a foe hit makes it hit the holder. Damage adds up either way."""
        start = self.lock({BI: ('bide', 2, 0, 1)})
        lock = self.accumulate(self.crash(start, 20), 25, 2)
        self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (45, 2))
        lock = lock._replace(locked_counter=lock.locked_counter.at[0, BI].set(1))
        _, turn = self.bide_turn(lock, foe=2)
        self.assertEqual([bool(turn.release[0]), int(turn.damage[0]), int(turn.target[0]), bool(turn.self_target[0]),
                          bool(turn.retargeted[0])], [True, 90, 2, False, False])
        lock = self.crash(self.accumulate(start, 25, 2), 20)
        self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (45, 6))
        lock = lock._replace(locked_counter=lock.locked_counter.at[0, BI].set(1))
        _, turn = self.bide_turn(lock, foe=2)
        self.assertEqual([bool(turn.release[0]), int(turn.damage[0]), int(turn.target[0]), bool(turn.self_target[0]),
                          bool(turn.retargeted[0])], [True, 90, 6, True, False])

    def test_bide_crash_survived_through_focus_band(self):
        """Focus Band (onDamagePriority -40, data/items.ts:2271-2277) runs before Bide (-101) and relays hp - 1, so
        Bide stores the relay, not the crash. Lanes: hp 30, crash 45, Band -> 29 stored, source 6; hp 30, crash 12,
        no Band -> 12; hp 1, crash 9, Band -> relay 0 is falsy and stops the event before Bide (sim/battle.ts:929-937):
        nothing stored; no crash (the kick hit, or the target was Fighting-immune) -> nothing stored."""
        lock = self.lock(*[{BI: ('bide', 2, 0, 1), 'damage': 5, 'source': 1}] * 4)
        out = self.lm.bide_crash(self.t, lock, crash=self.arr([45, 12, 9, 40]), hp=self.arr([30, 30, 1, 30]),
                                 focus_band=self.b(True, False, True, False), crashed=self.b(True, True, True, False))
        self.assertEqual(np.asarray(out.bide_damage).tolist(), [34, 17, 5, 5])
        self.assertEqual(np.asarray(out.bide_source).tolist(), [6, 6, 1, 1])
        relay, reaches = self.lm.kick_crash_relay(self.arr([45, 12, 9]), self.arr([30, 30, 1]),
                                                  focus_band=self.b(True, False, True))
        self.assertEqual(np.asarray(relay).tolist(), [29, 12, 0])
        self.assertEqual(np.asarray(reaches).tolist(), [True, True, False])
        # A non-holder is untouched.
        none = self.lm.bide_crash(self.t, self.lock({L: ('thrash', 2, 2, 1)}), crash=self.arr([10]),
                                  hp=self.arr([50]), focus_band=self.b(False), crashed=self.b(True))
        self.assertEqual((int(none.bide_damage[0]), int(none.bide_source[0])), (0, -1))

    def test_bide_zero_amount_kick_crash_takes_the_self_source(self):
        """M03-amend3, two different zeroes. Lane 0: a holder with 20 stored from opposing source 2 suffers a crash
        whose INITIAL amount is 0 (cap floor(target.maxhp / 2) = 0, special_damage.crash_damage). spreadDamage lets 0
        through (sim/battle.ts:2135, 2147) into runEvent('Damage') (:2155), which stops only on a handler's RETURNED
        falsy value (:929-937), so Bide's onDamage adds 0 and records the holder (data/moves.ts:1286-1291): total 20,
        source 6, and with no later damage the release is 40 at the holder itself.
        Lane 1 (control): an activated Focus Band at hp 1 RETURNS 0 and stops the event before Bide: nothing recorded,
        the opposing source stays."""
        lock = self.lock(*[{BI: ('bide', 2, 0, 1), 'damage': 20, 'source': 2}] * 2)
        relay, reaches = self.lm.kick_crash_relay(self.arr([0, 9]), self.arr([100, 1]), focus_band=self.b(False, True))
        self.assertEqual(np.asarray(relay).tolist(), [0, 0])
        self.assertEqual(np.asarray(reaches).tolist(), [True, False])
        out = self.lm.bide_crash(self.t, lock, crash=self.arr([0, 9]), hp=self.arr([100, 1]),
                                 focus_band=self.b(False, True), crashed=self.b(True, True))
        self.assertEqual(np.asarray(out.bide_damage).tolist(), [20, 20])
        self.assertEqual(np.asarray(out.bide_source).tolist(), [6, 2])
        out = out._replace(locked_counter=out.locked_counter.at[:, BI].set(1))
        out, turn = self.lm.bide_before_move(self.t, out, eligible=self.b(True, True), can_act=self.b(True, True),
                                             executing_bide=self.b(True, True), foe_active=self.arr([2, 2]))
        self.assertEqual(np.asarray(turn.release).tolist(), [True, True])
        self.assertEqual(np.asarray(turn.damage).tolist(), [40, 40])
        self.assertEqual(np.asarray(turn.target).tolist(), [6, 2])
        self.assertEqual(np.asarray(turn.self_target).tolist(), [True, False])
        self.assertEqual(np.asarray(turn.retargeted).tolist(), [False, False])
        for lane in (0, 1):
            self.assert_no_lock(out, lane)

    def test_bide_self_source_ordinary_abort(self):
        """A self-sourced Bide is still removed by an ordinary abort (sleep, paralysis, flinch, a confusion
        self-hit: onMoveAborted, data/moves.ts:1326-1328), at either duration: no release, no self hit."""
        lock = self.lock({BI: ('bide', 2, 0, 1), 'damage': 30, 'source': 6},
                         {BI: ('bide', 1, 0, 1), 'damage': 30, 'source': 6})
        lock, turn = self.lm.bide_before_move(self.t, lock, eligible=self.b(True, True), can_act=self.b(False, False),
                                              executing_bide=self.b(False, False), foe_active=self.arr([2, 2]))
        self.assertEqual(np.asarray(turn.aborted).tolist(), [True, True])
        self.assertEqual(np.asarray(turn.release).tolist(), [False, False])
        self.assertEqual(np.asarray(turn.self_target).tolist(), [False, False])
        self.assertEqual(np.asarray(turn.target).tolist(), [-1, -1])
        for lane in (0, 1):
            self.assert_no_lock(lock, lane)

    def test_bide_self_target_release(self):
        """data/mods/gen3/moves.ts:64-97 with lastDamageSource = the holder: isActive, so no getRandomTarget;
        tryMoveHit(holder, holder, {damage: 2 x totalDamage}) deals 80 to the HOLDER (lane 0). Lane 1, the same
        totals with an opposing source 4 while foe 4 is active, hits the foe; lane 2, an inactive opposing source, is
        retargeted to the foe active. Bide is removed on every lane."""
        lock = self.lock({BI: ('bide', 1, 0, 1), 'damage': 40, 'source': 6},
                         {BI: ('bide', 1, 0, 1), 'damage': 40, 'source': 4},
                         {BI: ('bide', 1, 0, 1), 'damage': 40, 'source': 1})
        lock, turn = self.lm.bide_before_move(self.t, lock, eligible=self.b(True, True, True),
                                              can_act=self.b(True, True, True),
                                              executing_bide=self.b(True, False, True), foe_active=self.arr([4, 4, 4]))
        self.assertEqual(np.asarray(turn.release).tolist(), [True, True, True])
        self.assertEqual(np.asarray(turn.damage).tolist(), [80, 80, 80])
        self.assertEqual(np.asarray(turn.target).tolist(), [6, 4, 4])
        self.assertEqual(np.asarray(turn.self_target).tolist(), [True, False, False])
        self.assertEqual(np.asarray(turn.retargeted).tolist(), [False, False, True])
        for lane in (0, 1, 2):
            self.assert_no_lock(lock, lane)

    def test_bide_charge_turn_under_an_encored_metronome(self):
        """Bide's onBeforeMove is on the volatile, so it runs for an Encore-overridden Metronome too: -activate only;
        beforeMoveCallback belongs to the Bide move (data/moves.ts:1276-1278), so Metronome is not stopped. The older
        uproar still decides the forced move."""
        lock = self.lock({U: ('uproar', 3, 0, 1), BI: ('bide', 2, 0, 2), 'damage': 30, 'source': 1})
        out, turn = self.bide_turn(lock, executing_bide=False, foe=1)
        self.assertEqual([bool(turn.activate[0]), bool(turn.stops_move[0]), bool(turn.release[0])],
                         [True, False, False])
        self.assertEqual(self.rows(out), self.rows(lock))
        self.assertEqual(int(self.lm.locked_choice(lock).move[0]), MOVES.index('uproar'))

    def test_bide_accumulate_ignores_other_holders(self):
        lock = self.lock({}, {L: ('thrash', 2, 2, 1)})
        out = self.lm.bide_accumulate(self.t, lock, damage=self.arr([50, 50]), source=self.arr([1, 1]),
                                      landed=self.b(True, True))
        self.assertEqual(self.rows(out), self.rows(lock))

    def test_bide_expires_silently_if_it_never_released(self):
        lock = self.lock({BI: ('bide', 1, 0, 1), 'damage': 10, 'source': 0})
        lock, r = self.tick(lock)
        self.assertEqual((bool(r.ended[0, BI]), bool(r.fatigue[0]), int(lock.locked_move[0, BI])), (True, False, 0))
        self.assertEqual((int(lock.bide_damage[0]), int(lock.bide_source[0])), (0, -1))

    # -------------------------------------------------------------------------------------- request, PP, curl

    def test_request_slots(self):
        """getMoves(lockedMove): only the FIRST matching slot (the loop returns, sim/pokemon.ts:994-1000), else the
        move by name (slot 0 here, transport only); unlocked lanes report no lock."""
        th = MOVES.index('thrash')
        slots, held = self.lm.request_slots(self.arr([th, th, 0, th]),
                                            self.arr([[1, th, 3, 4], [1, 2, 3, 4], [1, th, 3, 4], [1, th, 3, th]]))
        self.assertEqual(np.asarray(slots).tolist(), [[False, True, False, False], [True, False, False, False],
                                                      [False, False, False, False], [False, True, False, False]])
        self.assertEqual(np.asarray(held).tolist(), [True, True, False, True])

    def test_pp_exempt_while_any_lock_volatile_exists(self):
        """sim/battle-actions.ts:336-347: deductPP only when getLockedMove() is unset, whatever move executes."""
        lock = self.lock({}, {L: ('thrash', 2, 2, 1)}, {BI: ('bide', 2, 0, 1)},
                         {U: ('uproar', 3, 0, 1), R: ('rollout', 2, 1, 2)})
        self.assertEqual(np.asarray(self.lm.pp_exempt(lock)).tolist(), [False, True, True, True])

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
        th = MOVES.index('thrash')
        lock = self.lock({BI: ('bide', 2, 0, 1), U: ('uproar', 3, 0, 2), 'damage': 9, 'source': 3},
                         {L: ('thrash', 1, 2, 1)})
        out = self.lm.clear(lock, self.b(True, False))
        self.assertEqual(self.rows(out), [[[0] * 5, [th, 0, 0, 0, 0]], [[0] * 5, [1, 0, 0, 0, 0]],
                                          [[0] * 5, [2, 0, 0, 0, 0]], [[0] * 5, [1, 0, 0, 0, 0]], [0, 1], [0, 0],
                                          [-1, -1]])
        self.assertEqual(self.rows(self.lm.empty_lock((2,))),
                         [[[0] * 5] * 2, [[0] * 5] * 2, [[0] * 5] * 2, [[0] * 5] * 2, [0, 0], [0, 0], [-1, -1]])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda lock, landed, roll: self.lm.after_hit(self.t, self.mv('thrash', 'uproar'), lock,
                                                                  landed=landed, true_roll=roll, uproar_roll=roll))
        out = fn(self.lm.empty_lock((2,)), self.b(True, True), self.arr([1, 3]))
        self.assertEqual(np.asarray(out.locked_counter).tolist(), [[2, 0, 0, 0, 0], [0, 0, 0, 5, 0]])
        self.assertEqual(np.asarray(out.locked_aux).tolist(), [[3, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        self.assertEqual(out.locked_move.shape, (2, 5))
        choice = jax.jit(self.lm.locked_choice)(out)
        self.assertEqual(np.asarray(choice.source).tolist(), [L, U])


if __name__ == '__main__':
    unittest.main()
