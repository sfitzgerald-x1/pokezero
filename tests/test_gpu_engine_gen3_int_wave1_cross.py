"""Gen 3 wave-1 closure gate "Cross-batch proof" (W13 x W15), through BOTH the real step (transition.step_with_chance)
and the real public step (transition.step_with_public), each case with a mutation negative.

The existing controls in tests/test_gpu_engine_gen3_int_wave1.py (MixedSuspensionTests, CrossTests,
W13PublicHooksUnchangedTests) are kept as they are; this file adds the four clauses the closure verdict lists:

1. BankRestore*: independent single-bank fresh-restore mutations with an observable consumer. A Baton Pass pauses the
   turn with side 1's Magnitude / Tri Attack still queued; the resumed step runs that move on the SAVED random_power and
   secondary banks and sorts the Curse pair on the SAVED residual_ties bank (transition.py:761-794: `resuming` selects
   state.*_draws). One bank at a time is replaced by the fresh input (what a fresh restore would read) and the consumer
   that reads it moves: the recipient's HP (Magnitude power, Curse order) or its status (Tri Attack's chance roll and
   v % 3); the consumers of the other banks do not.
2. KeyAdvance*: the actual post-step key equals the advance law (transition.py:762, 806-809): an ordinary step stores
   split(key, 2)[0], a resumed step keeps its key. The wave-1 streams do not move it. Negatives: the chance half
   split(key, 2)[1], no advance, and an advance on resume are each rejected; the next sampled block reads the new key.
3. PresentIngrain*: Present's heal (v % 10 < 2: floor(320 / 4) = 80) takes a ROOTED holder at 240 to full; the order-10
   Ingrain heal that follows is SILENT. Simulator: Ingrain's onResidual is `this.heal(pokemon.baseMaxhp / 16)`
   (data/moves.ts:9629-9631; 10/1 at data/mods/gen4/moves.ts:703-704); battle.heal returns false at
   `if (target.hp >= target.maxhp) return false;` (sim/battle.ts:2308) BEFORE any `this.add('-heal', ...)`
   (sim/battle.ts:2310-2333), and pokemon.heal does the same (sim/pokemon.ts:1668): no HP change and no line. The engine
   emits the residual's HP line with use `_ingrain.amount > 0` (transition.py:3459), so the line record must show no
   pre-item line for the full holder, and one for a holder Present left at 310 (Ingrain +10, final HP also 320).
   Negative: a "loud" Ingrain that reports a heal at full HP (HP still capped, so HP alone cannot see it).
4. KoResidual*: Magnitude and Tri Attack knock out a Curse + Nightmare holder (side 1, asleep, 1 HP, bench alive) while
   the survivor (side 0, faster) holds Ingrain + Curse at full HP. Simulator (Gen 3 singles): a faint cancels every
   queued action (sim/battle.ts:2655-2665) and the replacement is requested before the residual
   (sim/battle.ts:2919-2927), so the residual runs after the switch-in: the fainted holder's Curse / Nightmare never
   fire (its bits are cleared, transition.py:3570-3571, residual_volatiles.FAINT_CLEAR) and the newcomer holds none;
   the survivor's Ingrain (10/1, silent at full) runs before its Curse (10/8; gen4 moves.ts:284-285; comparePriority
   sorts subOrder low to high for one holder, sim/battle.ts:411-425): 320 -> 240, where Curse-before-Ingrain would
   give 260. Controls: the holder surviving to its own Nightmare residual (no pause), and the last-mon KO (the battle
   ends, no residual). Negatives: Curse sorted before Ingrain (the subOrders swapped, with POSITIONS recomputed), and a
   faint that keeps the residual bits.

States: tests/test_gpu_engine_gen3_w13.py's StepHarness lanes (320-HP level-100 lanes, side 0 faster at Speed 301 uses
its slot-0 move) with tests/test_gpu_engine_gen3_int_wave1.py's MixedHarness chance (explicit random_power, secondary,
residual_ties) and its cross table, plus Magnitude's row from tests/test_gpu_engine_gen3_w15.py. The public leg is
tests/test_gpu_engine_gen3_w13_public.py's DeviceHarness (EAGER, jax.disable_jit), whose readers (bag, departed_bag,
public_hp) are reused; per-lane carries use tests/test_gpu_engine_gen3_w03b_public.py's lane_carry.

Compiled programs: every *StepTests class shares ONE compiled step (jax.jit of step_with_chance from
w13.StepHarness.setUpClass) over the same shapes (4 lanes, this file's table, the MixedHarness chance pytree); their
mutation runs are eager (jax.disable_jit), as is every *PublicTests class (no compiled step program).

Nothing in this file has been run by its author.
"""
import contextlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# Module attribute access only: no TestCase class is bound at this module's top level, so none is re-collected here.
import test_gpu_engine_gen3_w13 as w13  # noqa: E402
import test_gpu_engine_gen3_w13_public as w13p  # noqa: E402
import test_gpu_engine_gen3_w15 as w15  # noqa: E402
import test_gpu_engine_gen3_w03b_public as w03bp  # noqa: E402
import test_gpu_engine_gen3_int_wave1 as wave1  # noqa: E402

HAS_JAX = w13.HAS_JAX
merge, bits, HP, FOE, ASLEEP, LAST_MON, has = w13.merge, w13.bits, w13.HP, w13.FOE, w13.ASLEEP, w13.LAST_MON, w13.has
ROOTED, NIGHTMARE, CURSED = w13.ROOTED, w13.NIGHTMARE, w13.CURSED
SPLASH, BATONPASS = w13.SPLASH, w13.BATONPASS
PRESENT, TRIATTACK = wave1.PRESENT, wave1.TRIATTACK
NONE_, BRN, FRZ = wave1.NONE_, wave1.BRN, wave1.FRZ
MOVES = [*wave1.CROSS_MOVES, 'magnitude']
MAGNITUDE = MOVES.index('magnitude')
HELD = ROOTED | NIGHTMARE | CURSED


def cross_metadata():
    """tests/test_gpu_engine_gen3_int_wave1.py's cross metadata (W13's plus Tri Attack and Present) plus W15's Magnitude
    row (tests/test_gpu_engine_gen3_w15.py transition_metadata; data/moves.ts:10897-10940). Both files use the same TYPES
    list, so the row's Ground index is valid here (MetadataTests)."""
    meta = wave1.cross_metadata()
    row = next(r for r in w15.transition_metadata()['moves'] if r and r['id'] == 'magnitude')
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES)
    meta['moves'] = [*meta['moves'], dict(row)]
    return meta


class MetadataTests(unittest.TestCase):
    """No JAX: the appended row and the shared constants this file relies on."""

    def test_rows(self):
        meta = cross_metadata()
        self.assertEqual(meta['vocabulary']['moves'], MOVES)
        self.assertEqual(len(meta['moves']), len(MOVES))
        self.assertEqual([r['id'] if r else '_none' for r in meta['moves']], MOVES)
        self.assertEqual(meta['moves'][MAGNITUDE]['type'], w13.TYPES.index('ground'))
        self.assertEqual(w15.GROUND, w13.TYPES.index('ground'))
        self.assertEqual((MOVES[PRESENT], MOVES[TRIATTACK], MOVES[BATONPASS], MOVES[SPLASH]),
                         ('present', 'triattack', 'batonpass', 'splash'))


# ---------------------------------------------------------------------------------------------------------------------
# Shared helpers.

def split_keys(keys):
    """[B,2,2]: jax.random.split(key, 2) per lane, the law of transition.py:762 (`splits`)."""
    import jax
    return np.asarray(jax.vmap(lambda key: jax.random.split(key, 2))(np.asarray(keys)))


@contextlib.contextmanager
def recorded_hp_lines():
    """Record every engine_device_public_hooks.hp_line call (eager runs only): (source_class, side [B], use [B]) in call
    order. transition.py calls it as `device_public.hp_line(...)`, a module-attribute lookup, so the patch sees each
    HP-line cutpoint; the recorder passes through to the real hook."""
    from gpu_engine import engine_device_public_hooks as hooks
    real = hooks.hp_line
    lines = []

    def recorder(c, state, side, use, *, source_class, **kwargs):
        n = state.hp.shape[0]
        lines.append((int(source_class), np.broadcast_to(np.asarray(side), (n,)).copy(),
                      np.broadcast_to(np.asarray(use, bool), (n,)).copy()))
        return real(c, state, side, use, source_class=source_class, **kwargs)

    with mock.patch.object(hooks, 'hp_line', recorder):
        yield lines


def residual_lines(lines, n):
    """Per lane, the emitted (use true) residual-phase HP lines in order: (class, side) for HP_PRE_ITEM / HP_POST_ITEM."""
    from gpu_engine import engine_device_public_hooks as hooks
    keep = (hooks.HP_PRE_ITEM, hooks.HP_POST_ITEM)
    out = [[] for _ in range(n)]
    for source_class, side, use in lines:
        if source_class in keep:
            for lane in range(n):
                if use[lane]:
                    out[lane].append((source_class, int(side[lane])))
    return out


def action_lines(lines, n, side):
    """Per lane, whether an action-phase (HP_ACTION) HP line was emitted for `side`."""
    from gpu_engine import engine_device_public_hooks as hooks
    return [any(c == hooks.HP_ACTION and s[lane] == side and u[lane] for c, s, u in lines) for lane in range(n)]


@contextlib.contextmanager
def recorded_ingrain_amounts():
    """Record each residual_volatiles.ingrain_residual result's `amount` [B] (eager runs only): the residual's heal, and
    the HP line's emission flag (transition.py:3459 passes `_ingrain.amount > 0`)."""
    from gpu_engine import residual_volatiles as rv
    real = rv.ingrain_residual
    amounts = []

    def recorder(volatile, hp, max_hp, *, eligible):
        out = real(volatile, hp, max_hp, eligible=eligible)
        amounts.append(np.asarray(out.amount).copy())
        return out

    with mock.patch.object(rv, 'ingrain_residual', recorder):
        yield amounts


def total(amounts):
    return np.sum(np.stack(amounts), axis=0).tolist()


@contextlib.contextmanager
def loud_ingrain():
    """Mutation "Ingrain heals at full HP": a ROOTED living holder AT max HP reports max(1, maxhp // 16) healed (the HP stays
    capped, exactly as before). The simulator forbids it: sim/battle.ts:2308 returns before any -heal line."""
    from gpu_engine import residual_volatiles as rv
    real = rv.ingrain_residual

    def loud(volatile, hp, max_hp, *, eligible):
        import jax.numpy as jnp
        out = real(volatile, hp, max_hp, eligible=eligible)
        now, top = jnp.asarray(hp, jnp.int32), jnp.asarray(max_hp, jnp.int32)
        rooted = (jnp.asarray(volatile, jnp.uint32) & jnp.uint32(rv.ROOTED)) != 0
        full = jnp.asarray(eligible, bool) & rooted & (now > 0) & (now >= top)
        return out._replace(amount=jnp.where(full, jnp.maximum(1, top // rv.INGRAIN_HEAL_DEN), out.amount))

    with mock.patch.object(rv, 'ingrain_residual', loud):
        yield


@contextlib.contextmanager
def curse_before_ingrain():
    """Mutation "Curse sorts before Ingrain": the two kinds' subOrders swapped (Ingrain 8, Curse 1) and the gating POSITIONS
    recomputed from the swapped table (residual_order.reachable_positions reads EVENT_SUBORDER at call time), so the
    wrong order runs coherently. transition.py reads both attributes at trace time (:3112, :3448-3471)."""
    from gpu_engine import residual_order as ro
    ingrain, curse = ro.kind_events('ingrain'), ro.kind_events('curse')
    suborder = list(ro.EVENT_SUBORDER)
    for event in range(*ingrain):
        suborder[event] = ro.EVENT_SUBORDER[curse[0]]
    for event in range(*curse):
        suborder[event] = ro.EVENT_SUBORDER[ingrain[0]]
    with mock.patch.object(ro, 'EVENT_SUBORDER', tuple(suborder)):
        positions = types.MappingProxyType(ro.reachable_positions())
        with mock.patch.object(ro, 'POSITIONS', positions):
            yield


class CrossHarness(wave1.MixedHarness):
    """The real step (one compiled program per class: w13.StepHarness.setUpClass's jax.jit) over this file's table."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(cross_metadata())

    def eager_play(self, state, chance, actions=None):
        """The same real step, eagerly (mutation runs patch module attributes; no new compiled program)."""
        import jax
        with jax.disable_jit():
            return self.play(state, chance, actions=actions)


class CrossDeviceHarness(wave1.MixedHarness, w13p.DeviceHarness):
    """The real public step (eager) over this file's table; DeviceHarness.device draws its chance from MixedHarness.chance
    (random_power 0, secondary 99, the given residual_ties)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(cross_metadata())

    def lane_carry(self, trackers, lane, n):
        return w03bp.DeviceHarness.lane_carry(self, trackers, lane, n)

    def active_public(self, out, side, name):
        """The carry's [B,2,6] leaf `name` at side `side`'s ACTIVE public slot (a Baton recipient or a replacement holds a
        later slot than the lead's 0)."""
        t = out.trackers
        rows = np.arange(len(self.a(t.error)))
        slot = self.a(t.active_slot)[:, side]
        return self.a(getattr(t, name))[rows, side, slot]

    def public_begin(self, lanes):
        import jax
        with jax.disable_jit():
            return self.t.initialize_with_public(self.build(lanes), self.table)

    def public_step(self, state, trackers, chance, actions):
        import jax
        import jax.numpy as j
        with jax.disable_jit():
            out = self.t.step_with_public(state, j.asarray(actions, j.int32), self.table, trackers, chance_inputs=chance)
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
        return out


# ---------------------------------------------------------------------------------------------------------------------
# 1. Independent single-bank fresh-restore mutations.
#
# Lanes 0-2: W13's SuspendedReplayTests BASE (side 0, Speed 301, CURSED, Baton Passes; bench slot 1 at Speed 200 and
# 300 HP; side 1 its last living member, CURSED, 50 HP, Speed 200) with side 1's slot-0 move Magnitude (lanes 0, 1) or
# Tri Attack (lane 2), queued behind the pass. The turn pauses; resuming (side 0 passes to slot 1, action 4) runs side 1's
# move on the recipient (it inherits CURSED), then the Curse pair at Speed 200 / 200 sorts on residual_ties column 2:
# v = 0 hits the recipient first (-80) and side 1 then faints; v = 1 KOs side 1 first and the battle ends.
# Lane 3 (control, no pause): side 0 Splash, side 1 at 300 HP, Magnitude: its second step is an ordinary turn and reads
# the FRESH inputs.
# Saved at the pause: power R (side 1's column: 0 -> base power 10, 99 -> 150, 2 -> frz), ties A (column 2: 0, 1, 0),
# secondary roll 0 (Tri Attack's 20% passes). Fresh on resume: R2, 1 - A, 99.

BANK_BASE = w13.SuspendedReplayTests.BASE
BANK_LANES = [(BATONPASS, merge(BANK_BASE, FOE(MAGNITUDE))), (BATONPASS, merge(BANK_BASE, FOE(MAGNITUDE))),
              (BATONPASS, merge(BANK_BASE, FOE(TRIATTACK))), (SPLASH, merge(BANK_BASE, HP(1, 300), FOE(MAGNITUDE)))]
BANK_A = np.asarray([[0, 0, 0, 1, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0, 0, 1], [1, 1, 0, 1, 0, 0, 1, 1],
                     [1, 1, 1, 1, 1, 1, 1, 1]], np.int32)
BANK_R = np.asarray([[0, 0], [0, 99], [0, 2], [0, 0]], np.int32)
BANK_R2 = np.asarray([[0, 99], [0, 0], [0, 0], [0, 99]], np.int32)
BANK_PAUSED = np.asarray([[True], [True], [True], [False]])
STAY = [[0, 0]] * 4
RESUME = [[4, 0], [4, 0], [4, 0], [0, 0]]
# (bank, the fresh value a fresh restore would read on the paused lanes, per resumed lane (recipient HP moves, recipient
# status moves): True must differ, False must not, None not asserted; and the lane-2 status under the mutation).
BANK_MUTATIONS = (
    ('random_power_draws', np.where(BANK_PAUSED, BANK_R2, 0), ((True, False), (True, False), (None, True)), BRN),
    ('residual_tie_draws', np.where(BANK_PAUSED, 1 - BANK_A, 0), ((True, False), (True, False), (True, False)), FRZ),
    ('secondary_draws', np.where(BANK_PAUSED, np.full((4, 2), 99), 0), ((False, False), (False, False), (None, True)),
     NONE_),
)


def bank_chance(case, saved):
    if saved:
        return case.chance(4, ties=BANK_A, power=BANK_R, secondary=0)
    return case.chance(4, ties=1 - BANK_A, power=BANK_R2, secondary=99)


def check_pause(case, paused):
    case.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, True, False])
    np.testing.assert_array_equal(np.asarray(paused.random_power_draws), np.where(BANK_PAUSED, BANK_R, 0))
    np.testing.assert_array_equal(np.asarray(paused.residual_tie_draws), np.where(BANK_PAUSED, BANK_A, 0))
    np.testing.assert_array_equal(np.asarray(paused.secondary_draws), np.zeros((4, 2), np.int32))


def check_consumers(case, bank, base, got, expect):
    """base / got: (recipient HP [B], recipient status [B]) without and with the one-bank mutation."""
    for lane, moves in enumerate(expect):
        for k, name in enumerate(('hp', 'status')):
            if moves[k] is None:
                continue
            with case.subTest(bank=bank, lane=lane, consumer=name):
                if moves[k]:
                    case.assertNotEqual(base[k][lane], got[k][lane], f'{bank}: a fresh restore is invisible to {name}')
                else:
                    case.assertEqual(base[k][lane], got[k][lane], f'{bank}: moved another bank\'s consumer ({name})')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BankRestoreStepTests(CrossHarness, unittest.TestCase):
    """Real step; one compiled program."""

    def recipient(self, state):
        return np.asarray(state.hp)[:, 0, 1].tolist(), np.asarray(state.status)[:, 0, 1].tolist()

    def test_each_saved_bank_alone_moves_only_its_consumer(self):
        import jax.numpy as j
        paused = self.play(self.build(BANK_LANES), bank_chance(self, saved=True))
        check_pause(self, paused)
        resumed = self.play(paused, bank_chance(self, saved=False), actions=RESUME)
        same = self.play(paused, bank_chance(self, saved=True), actions=RESUME)
        # The resumed lanes read only the saved banks: the fresh inputs do not matter there ...
        for field in resumed._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(resumed, field))[:3], np.asarray(getattr(same, field))[:3])
        # ... while the ordinary lane does read them (power 150 vs 10 on side 0's mon 0).
        self.assertNotEqual(int(np.asarray(resumed.hp)[3, 0, 0]), int(np.asarray(same.hp)[3, 0, 0]))
        self.assertEqual(np.asarray(resumed.active)[:3, 0].tolist(), [1, 1, 1])
        self.assertEqual(np.asarray(resumed.done)[:3].tolist(), [True] * 3)           # side 1 (50 HP) dies to Curse
        self.assertEqual(np.asarray(resumed.winner)[:3].tolist(), [0] * 3)
        base = self.recipient(resumed)
        self.assertEqual(base[1][:3], [NONE_, NONE_, FRZ])                            # saved roll 0 < 20, v 2 % 3
        for bank, value, expect, lane2_status in BANK_MUTATIONS:
            mutated = paused._replace(**{bank: j.asarray(value, getattr(paused, bank).dtype)})
            for field in paused._fields:
                if field != bank:
                    np.testing.assert_array_equal(np.asarray(getattr(mutated, field)), np.asarray(getattr(paused, field)))
            self.assertFalse(np.array_equal(np.asarray(getattr(mutated, bank)), np.asarray(getattr(paused, bank))), bank)
            got = self.recipient(self.play(mutated, bank_chance(self, saved=False), actions=RESUME))
            check_consumers(self, bank, base, got, expect)
            self.assertEqual(got[1][2], lane2_status, bank)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BankRestorePublicTests(CrossDeviceHarness, unittest.TestCase):
    """Real public step (eager); no compiled step program. The consumer is the recipient's public HP percent and status
    at its active slot, read from the carry; the paused step runs once and each variant resumes from its output."""

    def recipient(self, out):
        return self.active_public(out, 0, 'hp_percent').tolist(), self.active_public(out, 0, 'status').tolist()

    def test_each_saved_bank_alone_moves_only_its_consumer(self):
        import jax.numpy as j
        init = self.public_begin(BANK_LANES)
        one = self.public_step(init.state, init.trackers, bank_chance(self, saved=True), STAY)
        paused = one.step.state
        check_pause(self, paused)
        resumed = self.public_step(paused, one.trackers, bank_chance(self, saved=False), RESUME)
        same = self.public_step(paused, one.trackers, bank_chance(self, saved=True), RESUME)
        for lane in range(3):
            for k, (x, y) in enumerate(zip(self.lane_carry(resumed.trackers, lane, 4),
                                           self.lane_carry(same.trackers, lane, 4))):
                with self.subTest(lane=lane, leaf=k):
                    np.testing.assert_array_equal(x, y)
        self.assertTrue(any(not np.array_equal(x, y) for x, y in zip(self.lane_carry(resumed.trackers, 3, 4),
                                                                       self.lane_carry(same.trackers, 3, 4))))
        base = self.recipient(resumed)
        self.assertEqual(base[1][:3], [NONE_, NONE_, FRZ])
        for bank, value, expect, lane2_status in BANK_MUTATIONS:
            mutated = paused._replace(**{bank: j.asarray(value, getattr(paused, bank).dtype)})
            got = self.recipient(self.public_step(mutated, one.trackers, bank_chance(self, saved=False), RESUME))
            check_consumers(self, bank, base, got, expect)
            self.assertEqual(got[1][2], lane2_status, bank)


# ---------------------------------------------------------------------------------------------------------------------
# 2. Actual post-step key advance.

def check_key_advance(case, before, after, resumed):
    """after == split(before)[0] on an ordinary lane, == before on a resumed lane (transition.py:806-809), and each wrong
    variant is rejected on the lanes where it differs from the law."""
    before, after = np.asarray(before), np.asarray(after)
    resumed = np.asarray(resumed, bool)
    halves = split_keys(before)
    np.testing.assert_array_equal(after, np.where(resumed[:, None], before, halves[:, 0]))

    def matches(wrong, lanes):
        return bool(lanes.any()) and bool(np.all(after[lanes] == wrong[lanes], axis=1).any())

    ordinary = ~resumed
    case.assertFalse(matches(halves[:, 1], ordinary), 'mutation "the stored key is the chance half split[1]" not caught')
    case.assertFalse(matches(before, ordinary), 'mutation "no key advance" not caught')
    case.assertFalse(matches(halves[:, 0], resumed), 'mutation "a resumed turn advances its key" not caught')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KeyAdvanceStepTests(CrossHarness, unittest.TestCase):
    """Real step; one compiled program (the same shapes as BankRestoreStepTests)."""

    def test_actual_post_step_key_advance(self):
        import jax
        from gpu_engine import transition
        state = self.build(BANK_LANES)
        # The base keys are the independent predecessor reference's (empty_state(4, seed=1313)).
        np.testing.assert_array_equal(np.asarray(state.keys),
                                      np.asarray(w13.PREDECESSOR_STREAM_REFERENCE['keys'], np.asarray(state.keys).dtype))
        one = self.play(state, bank_chance(self, saved=True))
        other = self.play(state, bank_chance(self, saved=False))
        for out in (one, other):
            check_key_advance(self, state.keys, out.keys, np.zeros(4, bool))
        # The wave-1 streams (random_power, residual_ties) and the secondary roll do not move the key.
        np.testing.assert_array_equal(np.asarray(one.keys), np.asarray(other.keys))
        self.assertEqual(np.asarray(one.pending_residual).tolist(), [True, True, True, False])
        two = self.play(one, bank_chance(self, saved=False), actions=RESUME)
        check_key_advance(self, one.keys, two.keys, BANK_PAUSED[:, 0])
        # Consumer: the next sampled block reads the advanced key (its residual_ties is the law copy from split(new)[1])
        # and differs from a block sampled from the stale key (mutation "sample from the pre-step key").
        following = transition.sample_chance_inputs(one)
        copy = jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, transition.RESIDUAL_TIES_SALT), (8,), 0, 2))(
            split_keys(one.keys)[:, 1])
        np.testing.assert_array_equal(np.asarray(following.residual_ties), np.asarray(copy))
        stale = transition.sample_chance_inputs(state)
        self.assertFalse(np.array_equal(np.asarray(following.draws), np.asarray(stale.draws)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KeyAdvancePublicTests(CrossDeviceHarness, unittest.TestCase):
    """Real public step (eager); no compiled step program."""

    def test_actual_post_step_key_advance(self):
        init = self.public_begin(BANK_LANES)
        before = init.state
        one = self.public_step(before, init.trackers, bank_chance(self, saved=True), STAY)
        other = self.public_step(before, init.trackers, bank_chance(self, saved=False), STAY)
        for out in (one, other):
            check_key_advance(self, before.keys, out.step.state.keys, np.zeros(4, bool))
        np.testing.assert_array_equal(np.asarray(one.step.state.keys), np.asarray(other.step.state.keys))
        two = self.public_step(one.step.state, one.trackers, bank_chance(self, saved=False), RESUME)
        check_key_advance(self, one.step.state.keys, two.step.state.keys, BANK_PAUSED[:, 0])


# ---------------------------------------------------------------------------------------------------------------------
# 3. Present heals an Ingrain holder to full; the Ingrain heal that follows is silent.
#
# Side 0 Present (random_power 0: the heal band; accuracy draw 0 < 90) into side 1. 0 ROOTED at 240: +80 -> 320, Ingrain
# silent. 1 the same without ROOTED (the twin). 2 ROOTED at 230: +80 -> 310, Ingrain +10 -> 320 (a heal line, the same
# final HP as lane 0). 3 ROOTED at 100: +80 -> 180, Ingrain +20 -> 200.

PRESENT_LANES = [(PRESENT, merge(HP(1, 240), bits(1, ROOTED))), (PRESENT, HP(1, 240)),
                 (PRESENT, merge(HP(1, 230), bits(1, ROOTED))), (PRESENT, merge(HP(1, 100), bits(1, ROOTED)))]
PRESENT_HP = [320, 320, 320, 200]
INGRAIN_HEALED = [0, 0, 10, 20]
LOUD_HEALED = [20, 0, 10, 20]          # the mutation's report: max(1, 320 // 16) at full HP on lane 0


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PresentIngrainStepTests(CrossHarness, unittest.TestCase):
    """Real step; one compiled program; the recorder and mutation runs are eager."""

    def chance4(self, t=0):
        return self.chance(4, ties=np.full((4, 8), t), power=[[0, 0]] * 4)

    def test_present_to_full_then_a_silent_ingrain(self):
        state = self.build(PRESENT_LANES)
        for t in (0, 1):                      # each holder is alone in its Ingrain pair: residual_ties cannot matter
            out = self.play(state, self.chance4(t))
            with self.subTest(ties=t):
                self.assertEqual(self.at(out, 'hp', 1).tolist(), PRESENT_HP)
                self.assertEqual(self.at(out, 'hp', 0).tolist(), [320] * 4)
                self.assertEqual(has(self.at(out, 'volatile', 1), ROOTED), [True, False, True, True])
        with recorded_ingrain_amounts() as amounts:
            eager = self.eager_play(state, self.chance4())
        self.assertEqual(self.at(eager, 'hp', 1).tolist(), PRESENT_HP)
        self.assertEqual(total(amounts), INGRAIN_HEALED)

    def test_mutation_a_heal_reported_at_full_hp_is_caught(self):
        state = self.build(PRESENT_LANES)
        with loud_ingrain(), recorded_ingrain_amounts() as amounts:
            out = self.eager_play(state, self.chance4())
        self.assertEqual(self.at(out, 'hp', 1).tolist(), PRESENT_HP)        # HP alone cannot see the mutation
        self.assertEqual(total(amounts), LOUD_HEALED)
        with self.assertRaises(AssertionError):
            self.assertEqual(total(amounts), INGRAIN_HEALED)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PresentIngrainPublicTests(CrossDeviceHarness, unittest.TestCase):
    """Real public step (eager); no compiled step program. The HP-line record is the device's line emissions
    (engine_device_public_hooks.hp_line calls with use true)."""

    def check_silent(self, lines):
        from gpu_engine import engine_device_public_hooks as hooks
        pre = (hooks.HP_PRE_ITEM, 1)
        self.assertEqual(residual_lines(lines, 4), [[], [], [pre], [pre]])

    def test_present_to_full_then_a_silent_ingrain(self):
        with recorded_hp_lines() as lines:
            _, out, _ = self.device(PRESENT_LANES)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), PRESENT_HP)
        self.assertEqual(self.public_hp(out, 1), [100, 100, 100, w13p.percent(200)])
        self.assertEqual(action_lines(lines, 4, 1), [True] * 4)               # Present's -heal on every lane
        self.check_silent(lines)
        # The silent Ingrain leaves nothing public: the holder's lane carry equals its non-holder twin's.
        for k, (x, y) in enumerate(zip(self.lane_carry(out.trackers, 0, 4), self.lane_carry(out.trackers, 1, 4))):
            with self.subTest(leaf=k):
                np.testing.assert_array_equal(x, y)

    def test_mutation_a_heal_line_at_full_hp_is_caught(self):
        from gpu_engine import engine_device_public_hooks as hooks
        with loud_ingrain(), recorded_hp_lines() as lines:
            _, out, _ = self.device(PRESENT_LANES)
        self.assertEqual(self.public_hp(out, 1), [100, 100, 100, w13p.percent(200)])   # the shown HP cannot see it
        self.assertEqual(residual_lines(lines, 4)[0], [(hooks.HP_PRE_ITEM, 1)])
        with self.assertRaises(AssertionError):
            self.check_silent(lines)


# ---------------------------------------------------------------------------------------------------------------------
# 4. Magnitude / Tri Attack KO of a Curse + Nightmare holder: the residual order afterwards.
#
# Side 1's active: CURSED | NIGHTMARE, asleep, 1 HP, its bench alive (the holder). Side 0's active: ROOTED | CURSED at
# full HP (the survivor), Speed 301. Random power 0 (Magnitude base power 10), secondary 99 (no Tri Attack status).
# Step 1: 0 Magnitude and 1 Tri Attack KO the holder: the turn pauses for the replacement (pending_residual), no residual
# yet, the holder's bits are cleared. 2 Splash (control): the holder lives to the residual; side 0's events first
# (Speed): Ingrain silent at full, Curse -80 -> 240; then side 1's Nightmare takes its last HP (Curse then skips a 0-HP
# holder). 3 Magnitude KOs a LAST-mon holder: the battle ends, no residual (the survivor keeps 320).
# Step 2 (side 1 sends bench slot 1, action 4): 0-1 the resumed residual: survivor Ingrain silent, Curse -> 240; the
# newcomer holds nothing and keeps 320. 2 a replacement-only step (no residual). 3 done.

HOLDER = merge(bits(1, CURSED | NIGHTMARE), ASLEEP(1), HP(1, 1))
SURVIVOR = bits(0, ROOTED | CURSED)
KO_LANES = [(MAGNITUDE, merge(SURVIVOR, HOLDER)), (TRIATTACK, merge(SURVIVOR, HOLDER)), (SPLASH, merge(SURVIVOR, HOLDER)),
            (MAGNITUDE, merge(SURVIVOR, HOLDER, LAST_MON(1)))]
KO_PAUSED = np.asarray([[True], [True], [False], [False]])
REPLACE = [[0, 4]] * 4


def mon_bits(state, side, mon):
    return (np.asarray(state.volatile)[:, side, mon].astype(np.uint64) & np.uint64(HELD)).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KoResidualStepTests(CrossHarness, unittest.TestCase):
    """Real step; one compiled program; the mutation runs are eager."""

    def run_two(self, ties, play=None):
        play = play or self.play
        one = play(self.build(KO_LANES), self.chance(4, ties=ties))
        two = play(one, self.chance(4, ties=1 - ties), actions=REPLACE)
        return one, two

    def check_ko_step(self, one, ties):
        self.assertEqual(self.at(one, 'hp', 1).tolist(), [0] * 4)
        self.assertEqual(self.at(one, 'hp', 0).tolist(), [320, 320, 240, 320])
        self.assertEqual(np.asarray(one.pending_residual).tolist(), [True, True, False, False])
        self.assertEqual(np.asarray(one.done).tolist(), [False, False, False, True])
        self.assertEqual(int(np.asarray(one.winner)[3]), 0)
        self.assertEqual(mon_bits(one, 1, 0), [0] * 4)                                 # the fainted holder: cleared
        self.assertEqual(mon_bits(one, 0, 0), [ROOTED | CURSED] * 4)                   # the survivor keeps its bits
        np.testing.assert_array_equal(np.asarray(one.residual_tie_draws), np.where(KO_PAUSED, ties, 0))

    def check_after(self, two):
        self.assertEqual(np.asarray(two.active)[:, 1].tolist(), [1, 1, 1, 0])
        self.assertEqual(self.at(two, 'hp', 1, mon=1).tolist()[:3], [320] * 3)       # the newcomer: no residual hits it
        self.assertEqual(mon_bits(two, 1, 1)[:3], [0] * 3)
        self.assertEqual(self.at(two, 'hp', 0).tolist(), [240, 240, 240, 320])         # Ingrain (silent) then Curse
        self.assertEqual(np.asarray(two.pending_residual).tolist(), [False] * 4)
        self.assertEqual(np.asarray(two.residual_tie_draws).tolist(), [[0] * 8] * 4)

    def test_ko_then_the_residual_order(self):
        outs = []
        for t in (0, 1):
            ties = np.full((4, 8), t, np.int32)
            one, two = self.run_two(ties)
            with self.subTest(ties=t):
                self.check_ko_step(one, ties)
                self.check_after(two)
            outs.append((one, two))
        # No residual here depends on a tie column (the order is by Speed and by subOrder on one holder).
        for field in ('hp', 'volatile', 'active', 'done', 'winner', 'status'):
            for k in (0, 1):
                with self.subTest(field=field, step=k + 1):
                    np.testing.assert_array_equal(np.asarray(getattr(outs[0][k], field)),
                                                  np.asarray(getattr(outs[1][k], field)))

    def test_mutation_curse_before_ingrain_is_caught(self):
        ties = np.zeros((4, 8), np.int32)
        with curse_before_ingrain():
            one, two = self.run_two(ties, play=self.eager_play)
        # Curse first (320 -> 240), then a no-longer-silent Ingrain (+20): 260 (INFERRED), never 240.
        self.assertNotEqual(int(self.at(one, 'hp', 0)[2]), 240)
        self.assertNotEqual(self.at(two, 'hp', 0).tolist()[:2], [240, 240])
        with self.assertRaises(AssertionError):
            self.check_after(two)

    def test_mutation_a_faint_that_keeps_the_residual_bits_is_caught(self):
        from gpu_engine import residual_volatiles as rv
        ties = np.zeros((4, 8), np.int32)
        with mock.patch.object(rv, 'FAINT_CLEAR', 0):
            one = self.eager_play(self.build(KO_LANES), self.chance(4, ties=ties))
        self.assertTrue(all(v != 0 for v in mon_bits(one, 1, 0)), mon_bits(one, 1, 0))
        with self.assertRaises(AssertionError):
            self.check_ko_step(one, ties)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KoResidualPublicTests(CrossDeviceHarness, unittest.TestCase):
    """Real public step (eager); no compiled step program. Lanes 0-2 of KO_LANES (each replaced at step 2)."""

    LANES = KO_LANES[:3]
    STEPS = ((0, 0), (0, 4))

    def want(self):
        from gpu_engine import engine_device_public_hooks as hooks
        post = hooks.HP_POST_ITEM
        # Every emitted residual HP line, in order, over both steps: the survivor's Curse only (its Ingrain is silent at
        # full; the fainted holder fires nothing; the newcomer holds nothing); on the control lane the survivor's Curse,
        # then the holder's Nightmare (Speed order).
        return [[(post, 0)], [(post, 0)], [(post, 0), (post, 1)]]

    def test_ko_then_the_residual_order(self):
        with recorded_hp_lines() as lines:
            _, out, views = self.device(self.LANES, steps=self.STEPS)
        state = out.step.state
        self.assertEqual(self.a(state.active)[:, 1].tolist(), [1, 1, 1])
        self.assertEqual(self.a(state.hp)[:, 0, 0].tolist(), [240] * 3)
        self.assertEqual(residual_lines(lines, 3), self.want())
        self.assertEqual(self.public_hp(out, 0), [w13p.percent(240)] * 3)
        self.assertEqual(self.public_hp(out, 1), [0] * 3)                               # the fainted holder's slot
        self.assertEqual(self.active_public(out, 1, 'hp_percent').tolist(), [100] * 3)  # the newcomer
        for name in ('curse', 'nightmare'):
            self.assertEqual(self.bag(out, views, 1, name), [False] * 3, name)
            self.assertEqual(self.departed_bag(out, views, 1, 0, name), [False] * 3, name)

    def test_mutation_curse_before_ingrain_is_caught(self):
        from gpu_engine import engine_device_public_hooks as hooks
        with curse_before_ingrain(), recorded_hp_lines() as lines:
            self.device(self.LANES, steps=self.STEPS)
        got = residual_lines(lines, 3)
        self.assertNotEqual(got, self.want())
        for lane in range(3):
            with self.subTest(lane=lane):
                self.assertIn((hooks.HP_PRE_ITEM, 0), got[lane])      # the survivor's Ingrain now prints after Curse


if __name__ == '__main__':
    unittest.main()
