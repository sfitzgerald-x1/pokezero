"""Gen 3 batch M07-mod: the delayed-attack module gpu_engine/future_attack.py (Future Sight, Doom Desire).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator's numbers, written here as literals with their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  futuremove flag over the whole Gen 3 move list;
- behaviour: the two-turn delay (hit at the end of turn T+2), damage fixed at use (typeless, no crit, use-time stats),
  the failure on an occupied slot, accuracy at hit time (stored 90 / 85 with the source's accuracy and the target's
  evasion stages, Compound Eyes, Sand Veil, never Hustle), no hit into a fainted slot, Substitute absorption.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('futuresight', 'doomdesire')
OTHER_MOVES = ('tackle', 'psychic', 'metalclaw', 'seismictoss', 'wish', 'splash')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones).
SIMULATOR = {
    # data/mods/gen4/moves.ts:553-588 (accuracy 90 :555, basePower 80 :556, pp 15 :557, onTry :558);
    # flags data/mods/gen8/moves.ts:174; type Psychic data/moves.ts:6429, target normal :6428, ignoreImmunity :6406.
    # Category Special: Psychic is a Gen 3 special type (data/mods/gen3/scripts.ts:5-13).
    'futuresight': dict(accuracy=90, basePower=80, pp=15, priority=0, type='Psychic', category='Special',
                        target='normal', flags={'metronome': 1, 'futuremove': 1}, ignoreImmunity=True),
    # data/mods/gen3/moves.ts:218-250 (onTry); accuracy 85 data/mods/gen4/moves.ts:333, basePower 120 :334;
    # pp 5 data/moves.ts:3858, flags :3860, target normal :3881, type Steel :3882. Category Physical: Steel is not a
    # Gen 3 special type (data/mods/gen3/scripts.ts:5-13). ignoreImmunity is unset in the data, so the Move
    # constructor gives category === 'Status', i.e. false (sim/dex-moves.ts:501).
    'doomdesire': dict(accuracy=85, basePower=120, pp=5, priority=0, type='Steel', category='Physical',
                       target='normal', flags={'metronome': 1, 'futuremove': 1}, ignoreImmunity=False),
}
# The stored moveData / getDamage arguments inside each onTry (what the module actually uses).
STORED = {
    # data/mods/gen4/moves.ts:562 basePower 80, :563 "Special", :570 duration 3, :576 accuracy 90.
    'futuresight': dict(power=80, physical=False, duration=3, accuracy=90),
    # data/mods/gen3/moves.ts:224 basePower 120, :225 "Physical", :232 duration 3, :238 accuracy 85.
    'doomdesire': dict(power=120, physical=True, duration=3, accuracy=85),
}
# data/mods/gen4/conditions.ts:136 onResidualOrder 11 (overrides data/conditions.ts:395).
RESIDUAL_ORDER = 11


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=100,
                          priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=['_none', 'a'],
                               types=TYPES), 'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import future_attack
        cls.fa = future_attack
        cls.t = future_attack.from_metadata(metadata(MOVES))

    def test_rows(self):
        future, power = np.asarray(self.t.future), np.asarray(self.t.power)
        physical, accuracy = np.asarray(self.t.physical), np.asarray(self.t.accuracy)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                want = STORED.get(move)
                self.assertEqual(bool(future[i]), want is not None)
                self.assertEqual(int(power[i]), want['power'] if want else 0)
                self.assertEqual(bool(physical[i]), want['physical'] if want else False)
                self.assertEqual(int(accuracy[i]), want['accuracy'] if want else 0)
        self.assertEqual((future.dtype, power.dtype, physical.dtype, accuracy.dtype),
                         (np.bool_, np.int32, np.bool_, np.int32))
        self.assertEqual(future.shape, (len(MOVES),))

    def test_module_constants_equal_the_simulator(self):
        self.assertEqual(set(self.fa.FUTURE_MOVES), set(BATCH_MOVES))
        self.assertEqual(self.fa.DURATION, 3)
        self.assertEqual(self.fa.RESIDUAL_ORDER, RESIDUAL_ORDER)
        for move, want in STORED.items():
            with self.subTest(move=move):
                self.assertEqual(self.fa.BASE_POWER[move], want['power'])
                self.assertEqual(move in self.fa.PHYSICAL, want['physical'])
                self.assertEqual(self.fa.HIT_ACCURACY[move], want['accuracy'])
                self.assertEqual(want['duration'], self.fa.DURATION)
                # The stored numbers equal the move's own Gen 3 accuracy, base power and category.
                self.assertEqual(want['accuracy'], SIMULATOR[move]['accuracy'])
                self.assertEqual(want['power'], SIMULATOR[move]['basePower'])
                self.assertEqual(want['physical'], SIMULATOR[move]['category'] == 'Physical')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import future_attack
        named = future_attack.from_metadata(metadata(MOVES))
        renamed = [mv if mv not in BATCH_MOVES else f'unknown{i}' for i, mv in enumerate(MOVES)]
        other = future_attack.from_metadata(metadata(renamed))
        members = {MOVES.index(mv) for mv in BATCH_MOVES}
        allowed = {'future': members, 'power': members, 'physical': {MOVES.index('doomdesire')},
                   'accuracy': members}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            self.assertEqual({int(i) for i in np.argwhere(a != b)[:, 0]}, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import future_attack, move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = future_attack.from_metadata(metadata(cls.moves))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertEqual(f['fns']['move'], ['onTry'])        # the whole mechanism lives in onTry
                self.assertEqual(f['secondaries'], [])
                self.assertIsNone(f['damage'])

    def test_every_futuremove_row_matches_the_simulator(self):
        """Over the whole Gen 3 move list the table's future row is set exactly for flags.futuremove."""
        row = np.asarray(self.all.future)
        for i, move in enumerate(self.moves[1:], start=1):
            with self.subTest(move=move):
                self.assertEqual(bool(row[i]), bool((self.facts[move]['flags'] or {}).get('futuremove')))
        self.assertEqual({mv for mv, f in self.facts.items() if (f['flags'] or {}).get('futuremove')},
                         set(BATCH_MOVES))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import future_attack, mechanics
        cls.j, cls.m, cls.fa = j, mechanics, future_attack
        cls.t = future_attack.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def tf(self, *values):
        return self.j.asarray(values, bool)

    # Stats [HP, Atk, Def, SpA, SpD, Spe]; boosts [Atk, Def, SpA, SpD, Spe, Acc, Eva].
    FS_USER = [250, 100, 100, 300, 100, 100]
    FS_TARGET = [250, 100, 100, 100, 250, 100]
    DD_USER = [250, 350, 100, 100, 100, 100]
    DD_TARGET = [250, 100, 200, 100, 100, 100]
    ZERO = [0] * 7

    def damage(self, moves, users, targets, **kw):
        n = len(moves)
        kw.setdefault('attacker_boosts', self.arr([self.ZERO] * n))
        kw.setdefault('defender_boosts', self.arr([self.ZERO] * n))
        kw.setdefault('level', self.arr([100] * n))
        return np.asarray(self.fa.use_damage(self.t, self.mv(*moves), attacker_stats=self.arr(users),
                                             defender_stats=self.arr(targets), **kw)).tolist()

    # ------------------------------------------------------------------ damage stored at use

    def test_future_sight_damage_uses_spa_spd_typeless_no_crit(self):
        """Level 100, BP 80, SpA 300 vs SpD 250: floor(floor(42*80*300/250)/50) = 80, +2 = 82 (data/mods/gen3/
        scripts.ts:82); no STAB or effectiveness for '???' (:97, :106); roll 100 -> 82, roll 85 -> floor(82*85/100) =
        69 (sim/battle.ts:2424-2427). The user's Atk and the target's Def are not read (Special, gen4/moves.ts:563)."""
        got = self.damage(['futuresight', 'futuresight'], [self.FS_USER] * 2, [self.FS_TARGET] * 2,
                          roll=self.arr([100, 85]))
        self.assertEqual(got, [82, 69])

    def test_doom_desire_is_physical_in_gen3(self):
        """BP 120, Atk 350 vs Def 200: floor(floor(42*120*350/200)/50) = 176, +2 = 178; roll 85 -> 151. Burn halves the
        Physical Doom Desire before +2 (scripts.ts:59): 88 + 2 = 90; Guts cancels the halving."""
        got = self.damage(['doomdesire'] * 4, [self.DD_USER] * 4, [self.DD_TARGET] * 4,
                          roll=self.arr([100, 85, 100, 100]), burned=self.tf(False, False, True, True),
                          guts=self.tf(False, False, False, True))
        self.assertEqual(got, [178, 151, 90, 178])

    def test_burn_and_hustle_do_not_touch_future_sight(self):
        """Burn's halving and Hustle's Atk factor are Physical-only: Future Sight keeps 82. Hustle's Atk x1.5
        (data/abilities.ts:1911-1914) applies to Doom Desire: Atk 525 -> floor(floor(42*120*525/200)/50) = 264, +2."""
        got = self.damage(['futuresight', 'doomdesire'], [self.FS_USER, self.DD_USER], [self.FS_TARGET, self.DD_TARGET],
                          burned=self.tf(True, False), hustle=self.tf(True, True))
        self.assertEqual(got, [82, 266])

    def test_use_time_stages_and_screen(self):
        """SpA +2 (600): floor(floor(42*80*600/250)/50) = 161, +2 = 163. A Light Screen at use halves in Phase1:
        80 -> 40, +2 = 42 (the `screen` input, wired by the screens batch)."""
        boosts = [[0, 0, 2, 0, 0, 0, 0], self.ZERO]
        got = self.damage(['futuresight'] * 2, [self.FS_USER] * 2, [self.FS_TARGET] * 2,
                          attacker_boosts=self.arr(boosts), screen=self.tf(False, True))
        self.assertEqual(got, [163, 42])

    def test_damage_differs_from_a_typed_stab_hit(self):
        """The same numbers as a typed STAB hit would give 123 (x1.5): '???' never gets STAB (scripts.ts:93-104)."""
        typed = self.m.gen3_damage(level=100, power=80, attack=300, defense=250, physical=False, stab=True,
                                   typeless=False, roll=100)
        self.assertEqual(int(typed), 123)
        self.assertEqual(self.damage(['futuresight'], [self.FS_USER], [self.FS_TARGET]), [82])

    def test_other_moves_store_nothing(self):
        self.assertEqual(self.damage(['tackle', 'psychic', '_none'], [self.FS_USER] * 3, [self.FS_TARGET] * 3),
                         [0, 0, 0])

    def test_damage_depends_on_use_time_target_stats(self):
        """SpD 300 instead of 250: floor(floor(42*80*300/300)/50) = 67, +2 = 69."""
        target = [250, 100, 100, 100, 300, 100]
        self.assertEqual(self.damage(['futuresight'], [self.FS_USER], [target]), [69])

    # ------------------------------------------------------------------ start / tick

    def test_start_sets_the_slot_or_fails_on_an_occupied_one(self):
        """onTry: addSlotCondition fails when the slot already holds futuremove (gen4/moves.ts:559, onRestart false at
        data/conditions.ts:389-394); else duration 3, move, stored damage and source (gen4/moves.ts:569-584)."""
        fsi, ddi = MOVES.index('futuresight'), MOVES.index('doomdesire')
        out = self.fa.start(self.t, self.mv('futuresight', 'doomdesire', 'doomdesire', 'tackle', 'futuresight'),
                            self.arr([82, 178, 178, 50, 82]), self.arr([2, 4, 4, 1, 0]),
                            counter=self.arr([0, 0, 2, 0, 0]), stored_move=self.arr([0, 0, fsi, 0, 0]),
                            stored_damage=self.arr([0, 0, 70, 0, 0]), stored_source=self.arr([-1, -1, 3, -1, -1]),
                            acts=self.tf(True, True, True, True, False))
        self.assertEqual(np.asarray(out.started).tolist(), [True, True, False, False, False])
        self.assertEqual(np.asarray(out.failed).tolist(), [False, False, True, False, False])
        self.assertEqual(np.asarray(out.counter).tolist(), [3, 3, 2, 0, 0])
        self.assertEqual(np.asarray(out.move).tolist(), [fsi, ddi, fsi, 0, 0])
        self.assertEqual(np.asarray(out.damage).tolist(), [82, 178, 70, 0, 0])
        self.assertEqual(np.asarray(out.source).tolist(), [2, 4, 3, -1, -1])

    def test_tick_reaches_due_on_the_third_residual(self):
        """Use in turn T sets duration 3; the Residual decrements it at T, T+1, T+2 and the end handler runs at 0
        (sim/battle.ts:530-537): the hit is at the end of turn T+2."""
        counter, dues = self.arr([3]), []
        for _ in range(4):
            out = self.fa.tick(counter, eligible=self.tf(True))
            counter = out.counter
            dues.append((int(counter[0]), bool(out.due[0])))
        self.assertEqual(dues, [(2, False), (1, False), (0, True), (0, False)])

    def test_tick_needs_eligibility_only(self):
        got = self.fa.tick(self.arr([3, 1, 1, 0]), eligible=self.tf(False, False, True, True))
        self.assertEqual(np.asarray(got.counter).tolist(), [3, 1, 0, 0])
        self.assertEqual(np.asarray(got.due).tolist(), [False, False, True, False])

    # ------------------------------------------------------------------ hit-time accuracy

    def hit(self, moves, rolls, **kw):
        n = len(moves)
        kw.setdefault('due', self.tf(*([True] * n)))
        kw.setdefault('target_hp', self.arr([100] * n))
        return self.fa.hit(self.t, self.mv(*moves), self.arr(rolls), **kw)

    def test_stored_accuracy_boundary(self):
        """randomChance(acc, 100) is random(100) < acc (sim/prng.ts): Future Sight 90, Doom Desire 85."""
        out = self.hit(['futuresight', 'futuresight', 'doomdesire', 'doomdesire'], [89, 90, 84, 85])
        self.assertEqual(np.asarray(out.lands).tolist(), [True, False, True, False])
        self.assertEqual(np.asarray(out.missed).tolist(), [False, True, False, True])
        self.assertFalse(np.asarray(out.wasted).any())

    def test_source_accuracy_and_target_evasion_stages_apply(self):
        """gen4/scripts.ts:142-161: 90 / (4/3) = 67.5 for the source at -1 accuracy or the target at +1 evasion, so roll
        67 hits and 68 misses (binary64, mechanics.accuracy_count)."""
        out = self.hit(['futuresight'] * 4, [67, 68, 67, 68], source_accuracy_stage=self.arr([-1, -1, 0, 0]),
                       target_evasion_stage=self.arr([0, 0, 1, 1]))
        self.assertEqual(np.asarray(out.lands).tolist(), [True, False, True, False])

    def test_compound_eyes_and_sand_veil(self):
        """The source's Compound Eyes x1.3 lifts 90 past 100 (roll 99 hits); the target's Sand Veil in sandstorm gives
        floor((90*3276+2047)/4096) = 72: roll 71 hits, 72 misses (gen4/abilities.ts:66-74, :395-405)."""
        out = self.hit(['futuresight'] * 3, [99, 71, 72], compound_eyes=self.tf(True, False, False),
                       sand_veil=self.tf(False, True, True))
        self.assertEqual(np.asarray(out.lands).tolist(), [True, True, False])

    def test_hustle_never_lowers_a_future_hit(self):
        """Gen 3 Hustle keys on the move's type and '???' is not listed (data/mods/gen3/abilities.ts:91-95): Doom
        Desire roll 70 hits, where a Hustle-lowered 85 (68) would miss."""
        lowered = self.m.accuracy_hit(self.arr([85]), self.arr([0]), self.arr([0]), self.arr([70]),
                                      hustle=self.tf(True))
        self.assertFalse(bool(np.asarray(lowered)[0]))
        self.assertTrue(bool(np.asarray(self.hit(['doomdesire'], [70]).lands)[0]))

    def test_no_hit_into_a_fainted_slot(self):
        """onEnd returns before trySpreadMoveHit when the slot's Pokemon has fainted (data/conditions.ts:404-407)."""
        out = self.hit(['futuresight', 'doomdesire'], [0, 0], target_hp=self.arr([0, 0]),
                       sure_hit=self.tf(False, True))
        self.assertEqual(np.asarray(out.lands).tolist(), [False, False])
        self.assertEqual(np.asarray(out.wasted).tolist(), [True, True])
        self.assertEqual(np.asarray(out.missed).tolist(), [False, False])

    def test_invulnerable_and_sure_hit(self):
        """Invulnerability runs before accuracy (sim/battle-actions.ts:622): a semi-invulnerable occupant is missed
        even at roll 0. A sure hit (Accuracy event true) hits at roll 99."""
        out = self.hit(['futuresight', 'futuresight', 'doomdesire'], [0, 99, 99],
                       invulnerable=self.tf(True, False, False), sure_hit=self.tf(False, True, False))
        self.assertEqual(np.asarray(out.lands).tolist(), [False, True, False])
        self.assertEqual(np.asarray(out.missed).tolist(), [True, False, True])

    def test_not_due_does_nothing(self):
        out = self.hit(['futuresight'], [0], due=self.tf(False), target_hp=self.arr([0]))
        self.assertFalse(np.asarray(out.lands).any() or np.asarray(out.missed).any() or np.asarray(out.wasted).any())

    # ------------------------------------------------------------------ fixed damage at the hit

    def test_apply_damage_substitute_and_hp_cap(self):
        """The stored damage, no roll: capped at the HP (no Endure cap, gen4/moves.ts:435); a Substitute absorbs it,
        capped at its HP (gen4/moves.ts:1309-1340)."""
        out = self.fa.apply_damage(self.arr([82, 82, 82, 40]), lands=self.tf(True, True, True, False),
                                   target_hp=self.arr([300, 50, 300, 300]),
                                   target_substitute_hp=self.arr([0, 0, 60, 60]))
        self.assertEqual(np.asarray(out.hp).tolist(), [218, 0, 300, 300])
        self.assertEqual(np.asarray(out.substitute_hp).tolist(), [0, 0, 0, 60])
        self.assertEqual(np.asarray(out.dealt).tolist(), [82, 50, 60, 0])
        self.assertEqual(np.asarray(out.hits_sub).tolist(), [False, False, True, False])

    def test_full_sequence_two_turn_delay_and_clear(self):
        """Lane 0 hits at T+2 for the stored 82 whatever the occupant (a switch-in with other stats takes the same 82);
        lane 1's occupant has fainted by T+2 (wasted); lane 2 misses (roll 95 >= 90). Each lane's leaves are cleared
        when the condition ends (data/conditions.ts:398), and a second use before then fails."""
        fsi = MOVES.index('futuresight')
        slot = self.fa.start(self.t, self.mv(*['futuresight'] * 3), self.arr([82, 82, 82]), self.arr([1, 1, 1]),
                             counter=self.arr([0, 0, 0]), stored_move=self.arr([0, 0, 0]),
                             stored_damage=self.arr([0, 0, 0]), stored_source=self.arr([-1, -1, -1]),
                             acts=self.tf(True, True, True))
        leaves = dict(counter=slot.counter, stored_move=slot.move, stored_damage=slot.damage, stored_source=slot.source)
        again = self.fa.start(self.t, self.mv(*['futuresight'] * 3), self.arr([99, 99, 99]), self.arr([2, 2, 2]),
                              acts=self.tf(True, True, True), counter=leaves['counter'], stored_move=leaves['stored_move'],
                              stored_damage=leaves['stored_damage'], stored_source=leaves['stored_source'])
        self.assertTrue(np.asarray(again.failed).all())
        self.assertEqual(np.asarray(again.damage).tolist(), [82, 82, 82])
        hp, sub = self.arr([200, 200, 200]), self.arr([0, 0, 0])
        for turn in range(3):
            if turn == 2:
                hp = self.arr([150, 0, 150])                     # lane 1's occupant fainted before the T+2 residual
            out = self.fa.residual(self.t, self.arr([0, 0, 95]), target_hp=hp, target_substitute_hp=sub,
                                   eligible=self.tf(True, True, True), **leaves)
            leaves = dict(counter=out.counter, stored_move=out.move, stored_damage=out.damage, stored_source=out.source)
            if turn < 2:
                self.assertFalse(np.asarray(out.due).any())
                self.assertEqual(np.asarray(out.hp).tolist(), np.asarray(hp).tolist())
                self.assertEqual(np.asarray(out.move).tolist(), [fsi] * 3)
        self.assertEqual(np.asarray(out.due).tolist(), [True, True, True])
        self.assertEqual(np.asarray(out.lands).tolist(), [True, False, False])
        self.assertEqual(np.asarray(out.wasted).tolist(), [False, True, False])
        self.assertEqual(np.asarray(out.missed).tolist(), [False, False, True])
        self.assertEqual(np.asarray(out.hp).tolist(), [68, 0, 150])
        self.assertEqual(np.asarray(out.dealt).tolist(), [82, 0, 0])
        self.assertEqual(np.asarray(out.counter).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(out.move).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(out.damage).tolist(), [0, 0, 0])
        self.assertEqual(np.asarray(out.source).tolist(), [-1, -1, -1])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda r, c, mvs, d, s, hp, sub: self.fa.residual(
            self.t, r, counter=c, stored_move=mvs, stored_damage=d, stored_source=s, target_hp=hp,
            target_substitute_hp=sub, eligible=self.j.ones(c.shape, bool)))
        out = fn(self.arr([84, 85]), self.arr([1, 1]), self.mv('doomdesire', 'doomdesire'), self.arr([178, 178]),
                 self.arr([0, 0]), self.arr([300, 300]), self.arr([0, 0]))
        self.assertEqual(np.asarray(out.lands).tolist(), [True, False])
        self.assertEqual(np.asarray(out.hp).tolist(), [122, 300])
        self.assertEqual(out.hp.shape, (2,))


if __name__ == '__main__':
    unittest.main()
