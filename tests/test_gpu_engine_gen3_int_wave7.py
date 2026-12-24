"""Gen 3 wave 7 integration: W10 (Taunt, Torment, Disable, Imprison, Spite, Grudge) and W11 (Lock-On, Mind Reader,
Foresight, Odor Sleuth, Minimize) composed on wave 6 (main after PR #2159).

Two parts:
- Manifest (pure Python). The live layout is exactly wave 6's layout plus the W10 delta plus the W11 delta, appends
  only, in that order; nothing else the wave-3 manifest reads has moved (no chance stream, no planner tie kind);
  the storage generations go 103 -> 106 -> 108 fields; restrictions.py is enrolled once per module list (46 modules, 109
  frame-witness sources) and removing it restores wave 2's enrolment.
- Cross-batch behaviour through the real step: W10 x W11, W10 x W05, W11 x W05 and W11 x W08. The per-batch rules are tested in
  tests/test_gpu_engine_gen3_w10.py, _w11.py and _w05.py; the storage decoders in _w10_storage.py and _w11_storage.py.

Harness: tests/test_gpu_engine_gen3_w05.py's lanes (320 HP, level 100, every stat 200, side 0 faster at Speed 301 using its
slot 0, side 1 Splash unless stated, both Normal, no crit, maximum damage roll), with the union of the three batches' move
rows. Every step runs the same padded batch size, so the class compiles the step once.
"""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
# Modules only (never TestCase classes), so their tests are not collected again here.
import test_gpu_engine_gen3_int_wave2_manifest as wave2  # noqa: E402
import test_gpu_engine_gen3_int_wave3_manifest as wave3  # noqa: E402
import test_gpu_engine_gen3_int_wave6_manifest as wave6  # noqa: E402
import test_gpu_engine_gen3_w03 as w03  # noqa: E402
import test_gpu_engine_gen3_w05 as w05  # noqa: E402
import test_gpu_engine_gen3_w08 as w08  # noqa: E402

manifest, pins = wave2.manifest, wave2.pins
HAS_JAX = bool(importlib.util.find_spec('jax'))

# ---------------------------------------------------------------------------------------------------------------------
# The declared wave-7 deltas on top of Wave 6, in integration order. A storage generation's identifier is its added
# names, sorted.

W10_DELTA = {
    'battle_state': ('taunt_counter', 'disable_counter', 'disable_move'),        # BS 103-105
    'move_table': ('restrictions',),                                             # MT 49
    'storage_generations': ('disable_counter+disable_move+taunt_counter',),
}
W11_DELTA = {
    'battle_state': ('lock_on_counter', 'lock_on_target'),                       # BS 106-107
    'move_table': ('markers',),                                                  # MT 50
    'storage_generations': ('lock_on_counter+lock_on_target',),
}
ORDER = ('W10', 'W11')
DELTAS = {'W10': W10_DELTA, 'W11': W11_DELTA}
BASE = wave6.WAVE6_LAYOUT
WAVE7_LAYOUT = manifest.forward(BASE, ORDER, DELTAS)[-1]
ENROLLED_DOMAIN_COUNT, ENROLLED_WITNESS_COUNT = 53, 116


def prefix_layout7(layout, target=None):
    """The part of a later layout that wave 7 declared: each appendable structure must BEGIN with target's and is cut
    to that length; an invariant must be equal whole."""
    target = WAVE7_LAYOUT if target is None else target
    out = {}
    for key in wave3.W3_STRUCTURES:
        present, want = tuple(layout[key]), tuple(target[key])
        if (present != want) if key in manifest.INVARIANT else (present[:len(want)] != want):
            raise manifest.LayoutError(f'{key}: the tree does not keep the wave-7 layout {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def live_layout():
    return prefix_layout7(wave3.extract3(manifest.read_tree))


def full_enrolment():
    """The live enrolment with wave 7's module still in it (wave2.live_enrolment removes it)."""
    return wave2.read_enrolment(lambda name: (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'), pins.PIN_COUNTS)


class ManifestTests(unittest.TestCase):
    def test_live_tree_is_wave6_plus_w10_plus_w11(self):
        live = live_layout()
        self.assertEqual(manifest.chain_problems(BASE, live, ORDER, DELTAS), [])
        self.assertEqual((len(live['battle_state']), len(live['move_table']), len(live['chance_inputs'])), (108, 51, 14))
        self.assertEqual(live['battle_state'][103:], W10_DELTA['battle_state'] + W11_DELTA['battle_state'])
        self.assertEqual(live['move_table'][49:], ('restrictions', 'markers'))
        moved = {key for key in wave3.W3_STRUCTURES if tuple(live[key]) != tuple(BASE[key])}
        self.assertEqual(moved, {'battle_state', 'move_table', 'storage_generations'})

    def test_reversed_order_and_every_dropped_name_are_rejected(self):
        live = live_layout()
        self.assertNotEqual(manifest.chain_problems(BASE, live, ('W11', 'W10'), DELTAS), [])
        for step in ORDER:
            for key, names in DELTAS[step].items():
                for dropped in names:
                    delta = {k: v for k, v in DELTAS[step].items() if k != key}
                    kept = tuple(n for n in names if n != dropped)
                    if kept:
                        delta[key] = kept
                    with self.subTest(step=step, key=key, dropped=dropped):
                        self.assertNotEqual(
                            manifest.chain_problems(BASE, live, ORDER, {**DELTAS, step: delta}), [])

    def test_storage_generations(self):
        text = manifest.read_tree(manifest.STORAGE)
        oldest, _ = manifest.storage_layout(text)
        live, accepted = live_layout(), manifest.accepted_storage_sets(text)
        self.assertTrue(manifest.storage_complete(live, oldest))
        self.assertEqual(len(accepted), 22)
        self.assertEqual([len(fields) for fields in accepted[-10:-6]], [103, 106, 108, 111])
        wave7, w17, w21, w18, w24, w26, w27, w25 = accepted[-8:]
        self.assertEqual(len(w25), 127)
        self.assertEqual(w25, w27 | set(wave2.W25_DELTA['battle_state']))
        self.assertEqual(len(w27), 121)
        self.assertEqual(w27, w26 | set(wave2.W27_DELTA['battle_state']))
        self.assertEqual(len(w26), 120)
        self.assertEqual(w26, w24 | set(wave2.W26_DELTA['battle_state']))
        self.assertEqual(len(w24), 115)
        self.assertEqual(w24, w18 | {'last_item'})
        self.assertEqual(len(w18), 114)
        self.assertEqual(w18, w21 | {'crit_third_draws'})
        self.assertEqual(len(w21), 113)
        self.assertEqual(w21, w17 | {'quick_claw_draw', 'held_extra_draws'})
        self.assertEqual(wave7, frozenset(live['battle_state']))
        # Each batch's leaves come together or not at all, and W11's never without W10's.
        for name in W10_DELTA['battle_state'] + W11_DELTA['battle_state']:
            with self.subTest(without=name):
                self.assertNotIn(wave7 - {name}, accepted)
        self.assertNotIn(wave7 - set(W10_DELTA['battle_state']), accepted)

    def test_restrictions_enrolment(self):
        state = full_enrolment()
        for site, names in state['lists'].items():
            with self.subTest(site=site):
                self.assertEqual((len(names), names.count('restrictions')), (ENROLLED_DOMAIN_COUNT, 1))
                self.assertEqual(names[names.index('restrictions') - 1], 'residual_volatiles')
        for site in wave2.DOMAIN_TABLES:
            with self.subTest(table=site):
                self.assertEqual((len(state['tables'][site]), state['pin_counts'][site]), (ENROLLED_DOMAIN_COUNT,) * 2)
                self.assertIn('restrictions.py', state['tables'][site])
        witness = state['tables'][wave2.WITNESS_TABLE]
        self.assertEqual((len(witness), state['pin_counts'][wave2.WITNESS_TABLE]), (ENROLLED_WITNESS_COUNT,) * 2)
        self.assertIn('restrictions.py', witness)
        self.assertLessEqual({'restrictions', 'markers'}, state['imports']['transition.py'])
        # With restrictions enrolled, wave 2's enrolment passes; removing restrictions fails it (its control).
        self.assertEqual(wave2.enrolment_problems(state), [])
        self.assertNotEqual(wave2.enrolment_problems(wave2.without_later_modules(state)), [])


# ---------------------------------------------------------------------------------------------------------------------
# The step.

NEW_MOVES = ['taunt', 'torment', 'disable', 'imprison', 'spite', 'grudge', 'lockon', 'foresight', 'minimize']
MOVES = w05.MOVES + NEW_MOVES
TAUNT, TORMENT_MOVE, DISABLE, IMPRISON_MOVE, SPITE, GRUDGE_MOVE, LOCKON, FORESIGHT, MINIMIZE = (
    MOVES.index(name) for name in NEW_MOVES)
SPLASH, TACKLE, ARMTHRUST, BARRAGE, TRIPLEKICK = w05.SPLASH, w05.TACKLE, w05.ARMTHRUST, w05.BARRAGE, w05.TRIPLEKICK
NORMAL, PSYCHIC, GHOST, DARK = 1, 11, 14, 16
MINIMIZE_BIT, FORESIGHT_BIT, LOCK_ON_BIT = 1 << 10, 1 << 12, 1 << 13
TORMENT_BIT, IMPRISON_BIT, GRUDGE_BIT = 1 << 20, 1 << 21, 1 << 22
ALL_BITS = MINIMIZE_BIT | FORESIGHT_BIT | LOCK_ON_BIT | TORMENT_BIT | IMPRISON_BIT | GRUDGE_BIT
N = 5   # every step's batch size
ARM_THRUST_NEUTRAL = 14   # w05.ARM_THRUST (28) is super effective on Normal; an identified Ghost takes it at x1


def transition_metadata():
    """W05's rows (every index unchanged) plus the W10 and W11 rows this file uses (values as in their own tests)."""
    def row(name, typ, accuracy, flags, pp):
        return dict(id=name, base_power=0, type=typ, source_type=w05.TYPES[typ].title(), category='Status', pp=pp,
                    accuracy=accuracy, priority=0, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    pmb = dict(pm, bypasssub=1)
    rows = [row('taunt', DARK, 100, pmb, 20), row('torment', DARK, 100, pmb, 15), row('disable', NORMAL, 55, pmb, 20),
            row('imprison', PSYCHIC, True, {'bypasssub': 1}, 10), row('spite', GHOST, 100, pmb, 10),
            row('grudge', GHOST, True, {'bypasssub': 1}, 5), row('lockon', NORMAL, 100, pm, 5),
            row('foresight', NORMAL, 100, pmb, 40), row('minimize', NORMAL, True, {'snatch': 1}, 20)]
    base = w05.transition_metadata()
    return dict(base, moves=base['moves'] + rows, vocabulary=dict(base['vocabulary'], moves=MOVES))


merge = w05.merge


def moves(side, *ids):
    """The first slots of (side, party 0)."""
    return {'moves': [((side, 0, k), move) for k, move in enumerate(ids)]}


def leaf(name, side, value):
    return {name: [((side, 0), value)]}


def lock(side, target, counter=2, extra=0):
    return merge(leaf('volatile', side, LOCK_ON_BIT | extra), leaf('lock_on_counter', side, counter),
                 leaf('lock_on_target', side, target))


FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
GHOST_FOE = {'types': [((1, 0, 0), GHOST)]}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CrossBatchStepTests(w03.StepHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import jax
        cls.table = cls.t.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(lambda s, a, t, c: cls.t.step_with_chance(s, a, t, c)))

    @classmethod
    def tearDownClass(cls):
        import gc
        import jax
        cls.step = None
        jax.clear_caches()
        gc.collect()

    def run_lanes(self, lanes, *, accuracy=0, roll7=0, mh=None, actions=None):
        """One step of `lanes`, padded with Splash lanes to N. `accuracy` (side 0's draws 6) and the multihit columns `mh`
        (side 0's row; w05.multihit_rows) are an int or one value per lane; `roll7` is draws 7 of both seats."""
        import jax.numpy as j
        used = len(lanes)
        self.assertLessEqual(used, N)
        pad = lambda v, fill: v if np.ndim(v) == 0 else [*v, *[fill] * (N - used)]
        state = self.build([*lanes, *[(SPLASH, {})] * (N - used)])
        d = np.zeros((N, 2, 12), np.int32)
        d[:, :, 1:3] = 99;d[:, :, 4:6] = 15
        d[:, 0, 6] = pad(accuracy, 0);d[:, :, 7] = roll7
        e = np.zeros((N, 2, 4), np.int32);e[:, :, 0:2] = 15
        z = j.zeros((N, 2), j.int32)
        rows = w05.multihit_rows(N, {col: pad(v, 0) for col, v in (mh or {}).items()})
        chance = self.t.ChanceInputs(
            draws=j.asarray(d), phazing=j.full((N, 2), 59, j.int32), secondary=j.full((N, 2), 99, j.int32), sleep_talk=z,
            entry_ties=z, initial_tie=j.zeros(N, j.int32), effect=j.asarray(e), shed_skin=z, random_power=z,
            residual_ties=j.zeros((N, 8), j.int32), multihit=j.asarray(rows))
        acts = np.zeros((N, 2), np.int32)
        if actions is not None:
            acts[:used] = actions
        out = self.step(state, j.asarray(acts), self.table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions)[:used].any()), np.asarray(out.invalid_actions))
        return type(out.state)(*(np.asarray(value)[:used] for value in out.state))

    @staticmethod
    def of(state, name, side, mon=0):
        return np.asarray(getattr(state, name))[:, side, mon].tolist()

    @staticmethod
    def bit(state, side, value, mon=0):
        return ((np.asarray(state.volatile)[:, side, mon].astype(np.uint64) & value) != 0).tolist()

    def lost(self, state, side):
        return (320 - np.asarray(state.hp)[:, side, 0]).tolist()

    # ------------------------------------------------------------------ W10 x W11

    def test_taunt_blocks_the_markers_status_moves(self):
        """Side 0 Taunts first. The foe's Lock-On (0), Foresight (1) and Minimize (2) are Status: blocked, no PP and no
        effect. 3 and 4 are controls without Taunt: Lock-On and Minimize take effect."""
        out = self.run_lanes([(TAUNT, moves(1, LOCKON)), (TAUNT, moves(1, FORESIGHT)), (TAUNT, moves(1, MINIMIZE)),
                              (SPLASH, moves(1, LOCKON)), (SPLASH, moves(1, MINIMIZE))])
        self.assertEqual(out.pp[:, 1, 0, 0].tolist(), [10, 10, 10, 9, 9])
        self.assertEqual(self.bit(out, 1, LOCK_ON_BIT), [False, False, False, True, False])
        self.assertEqual(self.of(out, 'lock_on_target', 1), [-1, -1, -1, 0, -1])
        self.assertEqual(self.bit(out, 0, FORESIGHT_BIT), [False] * 5)
        self.assertEqual(out.boosts[:, 1, 0, 6].tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(self.of(out, 'taunt_counter', 1), [1, 1, 1, 0, 0])

    def test_disable_spite_and_imprison_against_lock_on(self):
        """Lanes 0-1: the faster foe used Lock-On this turn, so its record is Lock-On. 0 Disable (draw 1): 2+1+1 ticked to
        3 on Lock-On. 1 Spite (draw 1): 9 PP less 3. Neither removes the lock already held. 2 Imprison by a user that
        knows Lock-On: the foe's Lock-On fails before it runs."""
        out = self.run_lanes([(DISABLE, merge(FASTER_FOE, moves(1, LOCKON))), (SPITE, merge(FASTER_FOE, moves(1, LOCKON))),
                              (IMPRISON_MOVE, merge(moves(0, IMPRISON_MOVE, LOCKON), moves(1, LOCKON)))], roll7=1)
        self.assertEqual((self.of(out, 'disable_counter', 1), self.of(out, 'disable_move', 1)), ([3, 0, 0], [LOCKON, 0, 0]))
        self.assertEqual(out.disabled[0, 1, 0].tolist(), [True, False, False, False])
        self.assertEqual(out.pp[:, 1, 0, 0].tolist(), [9, 6, 10])
        self.assertEqual(self.bit(out, 1, LOCK_ON_BIT), [True, True, False])
        self.assertEqual((self.of(out, 'lock_on_counter', 1), self.of(out, 'lock_on_target', 1)), ([1, 1, 0], [0, 0, -1]))

    def test_torment_removes_a_recorded_lock_on_from_the_next_request(self):
        """A tormented holder whose record is Lock-On cannot choose it again; the lock itself is untouched by the mask."""
        lane = merge(lock(0, 0, extra=TORMENT_BIT), leaf('last_move', 0, LOCKON), moves(0, LOCKON, TACKLE))
        state = self.build([(LOCKON, lane), (LOCKON, merge(lane, leaf('volatile', 0, LOCK_ON_BIT)))])
        mask = np.asarray(self.t.action_mask(state, self.table))[:, 0, :2]
        self.assertEqual(mask.tolist(), [[False, True], [True, True]])

    def test_baton_pass_carries_exactly_the_union_of_both_batches(self):
        """The recipient gets GRUDGE, LOCK_ON, taunt_counter and the Lock-On pair; not Torment, Imprison, Foresight,
        Minimize or either Disable leaf."""
        import jax.numpy as j
        from gpu_engine import baton
        lane = merge(lock(0, 3, extra=ALL_BITS), leaf('taunt_counter', 0, 2), leaf('disable_counter', 0, 3),
                     leaf('disable_move', 0, TACKLE))
        out = baton.copy_to_recipient(self.build([(SPLASH, lane)]), 0, j.asarray([1]), eligible=j.asarray([True]))
        self.assertEqual(int(np.asarray(out.volatile)[0, 0, 1]), GRUDGE_BIT | LOCK_ON_BIT)
        got = {name: int(np.asarray(getattr(out, name))[0, 0, 1])
               for name in W10_DELTA['battle_state'] + W11_DELTA['battle_state']}
        self.assertEqual(got, dict(taunt_counter=2, disable_counter=0, disable_move=0, lock_on_counter=2, lock_on_target=3))

    def test_departure_and_faint_clear_both_batches(self):
        """Side 1 holds every wave-7 bit and leaf. 0 it switches out; 1 it is KO'd: all are neutral afterwards."""
        held = merge(lock(1, 0, extra=ALL_BITS), leaf('taunt_counter', 1, 2), leaf('disable_counter', 1, 3),
                     leaf('disable_move', 1, ARMTHRUST))
        out = self.run_lanes([(TACKLE, held), (TACKLE, merge(held, leaf('hp', 1, 1)))], actions=[[0, 4], [0, 0]])
        self.assertEqual((int(out.active[0, 1]), int(out.hp[1, 1, 0])), (1, 0))
        self.assertEqual((np.asarray(out.volatile)[:, 1, 0].astype(np.int64) & ALL_BITS).tolist(), [0, 0])
        for name in W10_DELTA['battle_state'] + ('lock_on_counter',):
            self.assertEqual(self.of(out, name, 1), [0, 0], name)
        self.assertEqual(self.of(out, 'lock_on_target', 1), [-1, -1])

    def test_a_locked_on_ko_of_a_grudge_holder_empties_the_move(self):
        """Tackle (95) with draw 99 into a 1-HP Grudge holder. 0 locked on: a sure hit, the KO takes all of Tackle's PP. 1 no
        lock: a miss, an ordinary use (9)."""
        holder = merge(leaf('hp', 1, 1), leaf('volatile', 1, GRUDGE_BIT))
        out = self.run_lanes([(TACKLE, merge(holder, lock(0, 0))), (TACKLE, holder)], accuracy=99)
        self.assertEqual(self.of(out, 'hp', 1), [0, 1])
        self.assertEqual(out.pp[:, 0, 0, 0].tolist(), [0, 9])

    # ------------------------------------------------------------------ W10 x W05

    def test_a_multihit_ko_of_a_grudge_holder_empties_the_move_once(self):
        """Arm Thrust (28 a hit). The Grudge holder falls on hit 2 (0) or hit 1 (1): the move goes to 0 PP. 2 the same KO
        without Grudge: 9. 3 the holder survives all five hits: 9."""
        grudge = leaf('volatile', 1, GRUDGE_BIT)
        out = self.run_lanes([(ARMTHRUST, merge(grudge, leaf('hp', 1, w05.ARM_THRUST + 1))),
                              (ARMTHRUST, merge(grudge, leaf('hp', 1, w05.ARM_THRUST))),
                              (ARMTHRUST, leaf('hp', 1, w05.ARM_THRUST + 1)), (ARMTHRUST, grudge)])
        self.assertEqual(self.of(out, 'hp', 1), [0, 0, 0, 320 - 5 * w05.ARM_THRUST])
        self.assertEqual(out.pp[:, 0, 0, 0].tolist(), [0, 0, 9, 9])
        self.assertEqual(self.of(out, 'last_move', 0), [ARMTHRUST] * 4)

    def test_disable_and_spite_read_one_multihit_use(self):
        """The faster foe used Arm Thrust (five hits, one PP: 10 -> 9). 0 Disable (draw 1) records Arm Thrust, 2+1+1 ticked
        to 3. 1 Spite (draw 1): 9 less 3."""
        foe = merge(FASTER_FOE, moves(1, ARMTHRUST))
        out = self.run_lanes([(DISABLE, foe), (SPITE, foe)], roll7=1)
        self.assertEqual(self.lost(out, 0), [5 * w05.ARM_THRUST] * 2)
        self.assertEqual(out.pp[:, 1, 0, 0].tolist(), [9, 6])
        self.assertEqual((self.of(out, 'disable_counter', 1), self.of(out, 'disable_move', 1)), ([3, 0], [ARMTHRUST, 0]))

    def test_a_blocked_multihit_move_runs_no_hit_and_taunt_does_not_block_it(self):
        """The foe chose Arm Thrust and side 0 moves first. 0 Disable on a recorded Arm Thrust and 1 Imprison with Arm
        Thrust known: no hit, no PP. 2 Taunt: Arm Thrust is not Status, so all five hits land."""
        foe = moves(1, ARMTHRUST)
        out = self.run_lanes([(DISABLE, merge(foe, leaf('last_move', 1, ARMTHRUST))),
                              (IMPRISON_MOVE, merge(foe, moves(0, IMPRISON_MOVE, ARMTHRUST))), (TAUNT, foe)], roll7=1)
        self.assertEqual(self.lost(out, 0), [0, 0, 5 * w05.ARM_THRUST])
        self.assertEqual(out.pp[:, 1, 0, 0].tolist(), [10, 10, 9])

    # ------------------------------------------------------------------ W11 x W05

    def test_lock_on_covers_triple_kicks_later_hits(self):
        """Both later accuracy re-rolls are 99 (a miss at 90). 0 locked on the target: all three hits. 1 no lock and 2 a lock
        on another party member: one hit. 3 locked with the first roll 99 too: three hits; 4 unlocked, the same: none."""
        out = self.run_lanes([(TRIPLEKICK, lock(0, 0)), (TRIPLEKICK, {}), (TRIPLEKICK, lock(0, 2)),
                              (TRIPLEKICK, lock(0, 0)), (TRIPLEKICK, {})], accuracy=[0, 0, 0, 99, 99], mh={9: 99, 10: 99})
        every, first = sum(w05.TRIPLE_KICK), w05.TRIPLE_KICK[0]
        self.assertEqual(self.lost(out, 1), [every, first, first, every, 0])

    def test_foresight_reaches_a_ghost_with_every_hit(self):
        """A Ghost foe, Fighting and Normal members. 0 identified, five Arm Thrusts; 1 identified, two; 2 not identified:
        immune. 3 identified, five Barrages; 4 not identified: immune."""
        seen = merge(GHOST_FOE, leaf('volatile', 1, FORESIGHT_BIT))
        out = self.run_lanes([(ARMTHRUST, seen), (ARMTHRUST, seen), (ARMTHRUST, GHOST_FOE), (BARRAGE, seen),
                              (BARRAGE, GHOST_FOE)], mh={0: [7, 0, 7, 7, 7]})
        self.assertEqual(self.lost(out, 1), [5 * ARM_THRUST_NEUTRAL, 2 * ARM_THRUST_NEUTRAL, 0, 5 * w05.BARRAGE_HIT, 0])


FLY = len(w08.MOVES)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LockOnDelayedImpactTests(w08.W08Harness, unittest.TestCase):
    """W11 x W08 (x W07): the STORED source's Lock-On on a delayed impact (WIRE-RULINGS M09a.R1, X11), on W08's harness
    (Future Sight 90, stored damage 69, due at this step's residual) with Fly appended to its vocabulary."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        meta = w08.transition_metadata()
        flying = w03.TYPES.index('flying')
        meta['moves'] = [*meta['moves'], dict(id='fly', base_power=70, type=flying, source_type='Flying',
                                              category='Physical', pp=15, accuracy=95, priority=0,
                                              flags={'protect': 1, 'mirror': 1, 'contact': 1, 'charge': 1, 'nosleeptalk': 1})]
        meta['vocabulary'] = dict(meta['vocabulary'], moves=[*w08.MOVES, 'fly'])
        cls.table = cls.t.tables_from_metadata(meta)

    def test_the_stored_sources_lock_covers_the_occupant(self):
        """Side 0's party 0 is the source unless stated; roll 99 misses 90, roll 0 hits.
        0 locked on the occupant, 99: hits. 1 no lock, 99: misses. 2 locked on party 2, 99: misses. 3 the active holds the
        lock but the source is the benched party 2, 99: misses. 4 the occupant flies this turn, locked, 99: hits. 5 the same
        without the lock, 0: misses (Invulnerability). 6 the locked source faints to poison at order 10, 99: misses (its
        lock ended with the faint, before order 11)."""
        flies = moves(1, FLY)
        dying = merge(w08.hp(user=1), {'status': [((0, 0), self.m.PSN)]})
        edits = [lock(0, 0), {}, lock(0, 2), lock(0, 0), merge(flies, lock(0, 0)), flies, merge(dying, lock(0, 0))]
        lanes = [(w08.SPLASH, merge(w08.slot(1, source=2 if k == 3 else 0), edit)) for k, edit in enumerate(edits)]
        out = self.play(self.build(lanes), self.chance(7, delayed=[99, 99, 99, 99, 99, 0, 99]))
        hit = 320 - w08.FS_DAMAGE
        self.assertEqual(self.at(out, 'charge_move', 1).tolist(), [0, 0, 0, 0, FLY, FLY, 0])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320] * 6 + [0])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [hit, 320, 320, 320, hit, 320, 320])
        self.assertEqual(np.asarray(out.future_counter)[:, 1].tolist(), [0] * 7)


if __name__ == '__main__':
    unittest.main()
