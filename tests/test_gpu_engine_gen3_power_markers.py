"""Gen 3 batch M09c-mod: the power-marker module gpu_engine/power_markers.py (Charge, Mud Sport, Water Sport, Rage).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module constants against the simulator's numbers, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts;
- behaviour: setting (Charge restarts, a Sport fails on re-use), Rage's BeforeMove clear, Charge's AfterMove /
  MoveAborted clear, the BasePower Q12 chain (Charge x2, each living Sport holder x0.5, composed with an existing
  factor), and Rage's per-hit Atk +1 with the +6 cap and the fainted-holder rule.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('charge', 'mudsport', 'watersport', 'rage')
OTHER_MOVES = ('thunderbolt', 'flamethrower', 'surf', 'tackle', 'batonpass', 'sleeptalk', 'substitute', 'focuspunch')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]
ELECTRIC, FIRE, WATER, NORMAL = TYPES.index('electric'), TYPES.index('fire'), TYPES.index('water'), TYPES.index('normal')

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones; an inherited
# `condition` is merged field by field, sim/dex.ts:737-744, and a `condition` without `inherit` replaces the parent's).
SIMULATOR = {
    # data/moves.ts:2267-2320 (accuracy true :2269, basePower 0 :2270, Status :2271, pp 20 :2273, priority 0 :2274,
    # flags :2275, volatileStatus :2276, target :2316, type :2317); boosts deleted by data/mods/gen3/moves.ts:116-119;
    # condition onAfterMove / onMoveAborted replaced by data/mods/gen8/moves.ts:59-73 (inherit: merged).
    'charge': dict(type='Electric', category='Status', basePower=0, accuracy=True, pp=20, priority=0, target='self',
                   flags={'snatch': 1, 'metronome': 1}, volatileStatus='charge', self_volatile=None, boosts=None,
                   pseudoWeather=None,
                   condition_fns=['onAfterMove', 'onBasePower', 'onEnd', 'onMoveAborted', 'onRestart', 'onStart']),
    # data/moves.ts:12465-12498 (accuracy true :12467, pp 15 :12472, flags :12474, target 'all' :12494, Ground :12495);
    # data/mods/gen5/moves.ts:579-596 (pseudoWeather undefined :581, volatileStatus :582, condition replaced :583-595);
    # data/mods/gen4/moves.ts:966-979 (condition inherit: noCopy false, onAnyBasePowerPriority 3, chainModify(0.5)).
    'mudsport': dict(type='Ground', category='Status', basePower=0, accuracy=True, pp=15, priority=0, target='all',
                     flags={'nonsky': 1, 'metronome': 1}, volatileStatus='mudsport', self_volatile=None, boosts=None,
                     pseudoWeather=None, condition_fns=['onAnyBasePower', 'onStart']),
    # data/moves.ts:20634-20667 (pp 15 :20641, flags :20643, target :20663, Water :20664);
    # data/mods/gen5/moves.ts:967-984; data/mods/gen4/moves.ts:1495-1508.
    'watersport': dict(type='Water', category='Status', basePower=0, accuracy=True, pp=15, priority=0, target='all',
                       flags={'nonsky': 1, 'metronome': 1}, volatileStatus='watersport', self_volatile=None,
                       boosts=None, pseudoWeather=None, condition_fns=['onAnyBasePower', 'onStart']),
    # data/moves.ts:14556-14587 (accuracy 100 :14558, basePower 20 :14559, Physical :14560, pp 20 :14563, flags :14565,
    # self.volatileStatus :14566-14568, condition :14569-14583, target :14584, Normal :14585);
    # data/mods/gen7/moves.ts:768-771 only clears isNonstandard.
    'rage': dict(type='Normal', category='Physical', basePower=20, accuracy=100, pp=20, priority=0, target='normal',
                 flags={'contact': 1, 'protect': 1, 'mirror': 1, 'metronome': 1}, volatileStatus=None,
                 self_volatile='rage', boosts=None, pseudoWeather=None,
                 condition_fns=['onBeforeMove', 'onHit', 'onStart']),
}
# docs/gen3/g07_volatile_bits.md section 1.1 (binding allocation): bits 14-17.
BITS = {'charge': 16384, 'mudsport': 32768, 'watersport': 65536, 'rage': 131072}
# chainModify(2): data/moves.ts:2296; chainModify(0.5): data/mods/gen4/moves.ts:975 and :1504; Q12 trunc(x*4096)
# (sim/battle.ts:2361).
CHARGE_Q, SPORT_Q = 8192, 2048
# The bits that exist before this batch (gpu_engine/state.py:15-29, gpu_engine/absorption.py:13): 0-8.
EXISTING_BITS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=20,
                          accuracy=100, priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def showdown_modify(value, q):
    """sim/battle.ts:2365-2376 with a Q12 modifier: trunc((trunc(value*q) + 2048 - 1) / 4096)."""
    return (value * q + 2047) // 4096


def showdown_chain(*factors):
    """sim/battle.ts:2354-2363: each chainModify folds ((prev*next + 2048) >> 12) into the event modifier."""
    q = 4096
    for f in factors:
        q = (q * f + 2048) >> 12
    return q


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import power_markers as pm
        cls.pm = pm
        cls.t = pm.from_metadata(metadata(MOVES))

    def test_bit_constants_follow_the_allocation_note(self):
        pm = self.pm
        self.assertEqual((pm.CHARGE, pm.MUD_SPORT, pm.WATER_SPORT, pm.RAGE),
                         (BITS['charge'], BITS['mudsport'], BITS['watersport'], BITS['rage']))
        self.assertEqual(pm.ALL_BITS, sum(BITS.values()))
        for bit in BITS.values():
            self.assertLess(bit, 2 ** 31)  # bit 31 reserved (g07 1.1)
            self.assertFalse(any(bit & e for e in EXISTING_BITS))
        # copyVolatileFrom copies every volatile without noCopy (sim/pokemon.ts:1270-1272); none of the four has it.
        self.assertEqual(pm.BATON_COPY, pm.ALL_BITS)

    def test_q12_factors(self):
        self.assertEqual((self.pm.CHARGE_Q, self.pm.SPORT_Q, self.pm.IDENTITY_Q), (CHARGE_Q, SPORT_Q, 4096))

    def test_set_rows(self):
        row = np.asarray(self.t.sets)
        self.assertEqual(row.dtype, np.uint32)
        self.assertEqual(row.shape, (len(MOVES),))
        for move in MOVES:
            with self.subTest(move=move):
                vol = SIMULATOR.get(move, {}).get('volatileStatus')
                self.assertEqual(int(row[MOVES.index(move)]), BITS[vol] if vol else 0)

    def test_rage_row(self):
        want = [SIMULATOR.get(m, {}).get('self_volatile') == 'rage' for m in MOVES]
        self.assertEqual(np.asarray(self.t.rage).tolist(), want)

    def test_charge_row(self):
        self.assertEqual(np.asarray(self.t.is_charge).tolist(), [m == 'charge' for m in MOVES])

    def test_type_ids(self):
        self.assertEqual(int(self.t.electric_type), ELECTRIC)
        self.assertEqual(int(self.t.fire_type), FIRE)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import power_markers as pm
        named = pm.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = pm.from_metadata(metadata(renamed))
        batch_rows = {MOVES.index(m) for m in BATCH_MOVES}
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            self.assertTrue(rows <= batch_rows, (field, sorted(rows - batch_rows)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SettingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp
        from gpu_engine import power_markers as pm
        cls.pm, cls.jnp = pm, jnp
        cls.t = pm.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.jnp.asarray([MOVES.index(n) for n in names], self.jnp.int32)

    def vol(self, *values):
        return self.jnp.asarray(values, self.jnp.uint32)

    def test_start_restart_and_fail(self):
        pm = self.pm
        moves = self.mv('charge', 'charge', 'mudsport', 'mudsport', 'watersport', 'tackle', 'charge')
        before = self.vol(0, pm.CHARGE, 0, pm.MUD_SPORT, pm.MUD_SPORT, 0, 0)
        eligible = self.jnp.asarray([True, True, True, True, True, True, False])
        r = pm.set_user_volatile(self.t, before, moves, eligible=eligible)
        self.assertEqual(np.asarray(r.volatile).tolist(),
                         [pm.CHARGE, pm.CHARGE, pm.MUD_SPORT, pm.MUD_SPORT, pm.MUD_SPORT | pm.WATER_SPORT, 0, 0])
        self.assertEqual(np.asarray(r.started).tolist(), [True, False, True, False, True, False, False])
        # Charge's condition has onRestart (data/moves.ts:2285-2291): re-use succeeds, mask unchanged.
        self.assertEqual(np.asarray(r.restarted).tolist(), [False, True, False, False, False, False, False])
        # The Sports have no onRestart: addVolatile returns false (sim/pokemon.ts:2006-2007).
        self.assertEqual(np.asarray(r.failed).tolist(), [False, False, False, True, False, False, False])

    def test_other_bits_untouched(self):
        pm = self.pm
        r = pm.set_user_volatile(self.t, self.vol(4 | 256), self.mv('charge'), eligible=self.jnp.asarray([True]))
        self.assertEqual(int(r.volatile[0]), 4 | 256 | pm.CHARGE)

    def test_rage_sets_on_landed_hit_only(self):
        pm = self.pm
        r = pm.set_rage(self.t, self.vol(0, 0, 0), self.mv('rage', 'rage', 'tackle'),
                        landed=self.jnp.asarray([True, False, True]))
        self.assertEqual(np.asarray(r.volatile).tolist(), [pm.RAGE, 0, 0])
        self.assertEqual(np.asarray(r.started).tolist(), [True, False, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ClearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp
        from gpu_engine import power_markers as pm
        cls.pm, cls.jnp = pm, jnp
        cls.t = pm.from_metadata(metadata(MOVES))

    def test_rage_ends_at_any_move_attempt(self):
        """onBeforeMovePriority 100 (data/moves.ts:14578-14582): before sleep, paralysis, flinch and the rest."""
        pm, jnp = self.pm, self.jnp
        v = jnp.asarray([pm.RAGE | pm.CHARGE, pm.RAGE, 0], jnp.uint32)
        r = pm.clear_before_move(v, attempted=jnp.asarray([True, False, True]))
        self.assertEqual(np.asarray(r.volatile).tolist(), [pm.CHARGE, pm.RAGE, 0])
        self.assertEqual(np.asarray(r.ended).tolist(), [True, False, False])

    def test_charge_ends_after_any_other_move(self):
        """Gen 8 rule (data/mods/gen8/moves.ts:63-72), the nearest override for Gen 3: any move but Charge, any type."""
        pm, jnp = self.pm, self.jnp
        names = ('thunderbolt', 'tackle', 'charge', 'tackle', 'charge', 'tackle', 'tackle')
        moves = jnp.asarray([MOVES.index(n) for n in names], jnp.int32)
        c = pm.CHARGE
        v = jnp.asarray([c, c, c, c, c, c, 0], jnp.uint32)
        after = jnp.asarray([True, True, True, False, False, False, True])
        aborted = jnp.asarray([False, False, False, True, True, False, False])
        r = pm.clear_after_move(self.t, v, moves, after_move=after, aborted=aborted)
        # thunderbolt / tackle after AfterMove: cleared; Charge itself: kept; tackle aborted (MoveAborted): cleared;
        # Charge aborted: kept; neither event (the no-PP return, sim/battle-actions.ts:339-344): kept; no Charge:
        # nothing. (A Focus Punch that lost focus is NOT a neither-event case: see the test below.)
        self.assertEqual(np.asarray(r.volatile).tolist(), [0, 0, c, 0, c, c, 0])
        self.assertEqual(np.asarray(r.ended).tolist(), [True, True, False, True, False, False, False])

    def test_focus_punch_lost_focus_clears_charge(self):
        """Gen 3 lost focus is Focus Punch's onTry returning null inside useMove (data/mods/gen4/moves.ts:521-534,
        beforeMoveCallback removed at :527), so runMove reaches AfterMove (sim/battle-actions.ts:365-369) and Charge's
        AfterMove handler (data/mods/gen8/moves.ts:59-73) removes it: after_move=True, aborted=False.

        Limit: this pins the mask the caller must SUPPLY, not a derivation. clear_after_move takes after_move/aborted
        as arguments and the module has no function that derives them from a lost-focus state (the caller, W14, does),
        so no module-level test can fail on a wrong derivation; a discriminating check belongs to the wire batch."""
        pm, jnp = self.pm, self.jnp
        c = pm.CHARGE
        moves = jnp.asarray([MOVES.index('focuspunch'), MOVES.index('focuspunch')], jnp.int32)
        v = jnp.asarray([c | 4, c], jnp.uint32)
        # Lane 0: lost focus (after_move). Lane 1: the no-PP return, which runs neither event.
        r = pm.clear_after_move(self.t, v, moves, after_move=jnp.asarray([True, False]),
                                aborted=jnp.asarray([False, False]))
        self.assertEqual(np.asarray(r.volatile).tolist(), [4, c])
        self.assertEqual(np.asarray(r.ended).tolist(), [True, False])

    def test_charge_clear_keeps_other_bits(self):
        pm, jnp = self.pm, self.jnp
        v = jnp.asarray([pm.CHARGE | pm.MUD_SPORT | 4], jnp.uint32)
        r = pm.clear_after_move(self.t, v, jnp.asarray([MOVES.index('tackle')]), after_move=jnp.asarray([True]),
                                aborted=jnp.asarray([False]))
        self.assertEqual(int(r.volatile[0]), pm.MUD_SPORT | 4)

    def test_clear_all(self):
        pm, jnp = self.pm, self.jnp
        v = jnp.asarray([pm.ALL_BITS | 4, pm.ALL_BITS | 4], jnp.uint32)
        out = pm.clear_all(v, where=jnp.asarray([True, False]))
        self.assertEqual(np.asarray(out).tolist(), [4, pm.ALL_BITS | 4])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BasePowerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp
        from gpu_engine import power_markers as pm
        cls.pm, cls.jnp = pm, jnp
        cls.t = pm.from_metadata(metadata(MOVES))

    def q(self, types, attacker, foe, foe_hp, previous=4096):
        jnp = self.jnp
        return np.asarray(self.pm.base_power_q(self.t, jnp.asarray(types, jnp.int32),
            attacker_volatile=jnp.asarray(attacker, jnp.uint32), foe_volatile=jnp.asarray(foe, jnp.uint32),
            foe_hp=jnp.asarray(foe_hp, jnp.int32), previous_q=previous)).tolist()

    def test_factors(self):
        pm = self.pm
        c, mud, water = pm.CHARGE, pm.MUD_SPORT, pm.WATER_SPORT
        cases = [
            # (type, attacker mask, foe mask, foe hp) -> expected Q12
            ((ELECTRIC, c, 0, 100), showdown_chain(CHARGE_Q)),                 # Charge doubles Electric
            ((NORMAL, c, 0, 100), 4096),                                       # only Electric
            ((ELECTRIC, 0, c, 100), 4096),                                     # the foe's Charge is not the attacker's
            ((ELECTRIC, mud, 0, 100), showdown_chain(SPORT_Q)),                # own Mud Sport halves own Electric
            ((ELECTRIC, 0, mud, 100), showdown_chain(SPORT_Q)),                # the foe's Mud Sport too (onAny)
            ((ELECTRIC, 0, mud, 0), 4096),                                     # a fainted holder is not collected
            ((ELECTRIC, mud, mud, 100), showdown_chain(SPORT_Q, SPORT_Q)),     # two holders: x0.25
            ((ELECTRIC, c | mud, 0, 100), showdown_chain(CHARGE_Q, SPORT_Q)),  # x2 then x0.5: identity
            ((FIRE, 0, water, 100), showdown_chain(SPORT_Q)),                  # Water Sport halves Fire
            ((FIRE, mud, 0, 100), 4096),                                       # Mud Sport does not touch Fire
            ((ELECTRIC, water, 0, 100), 4096),                                 # Water Sport does not touch Electric
            ((WATER, water, water, 100), 4096),                                # nor Water
            ((0, c | mud | water, mud | water, 100), 4096),                    # typeless (Struggle, self-hit)
        ]
        got = self.q([x[0][0] for x in cases], [x[0][1] for x in cases], [x[0][2] for x in cases],
                     [x[0][3] for x in cases])
        self.assertEqual(got, [x[1] for x in cases])

    def test_chains_onto_an_existing_factor(self):
        """Blaze's 6144 (gpu_engine/combat.py:120) with Water Sport: one chain, 3072, as Showdown's runEvent."""
        got = self.q([FIRE], [0], [self.pm.WATER_SPORT], [100], previous=6144)
        self.assertEqual(got, [showdown_chain(6144, SPORT_Q)])
        self.assertEqual(got, [3072])

    def test_applied_power_matches_showdown_modify(self):
        pm, jnp = self.pm, self.jnp
        # Odd and even powers exercise modify's round-half-down (95*0.5 = 47.5 -> 47; 69*0.75 = 51.75 -> 52).
        # Power 1 halved is 0: getDamage then returns 0 (sim/battle-actions.ts:1710); no Gen 3 Electric or Fire move
        # is that weak, and the step's existing BasePower path does not clamp either.
        powers = [95, 95, 95, 95, 40, 69, 120, 1]
        qs = [8192, 2048, 1024, 4096, 1024, 3072, 2048, 2048]
        got = np.asarray(pm.apply_base_power(jnp.asarray(powers, jnp.int32), jnp.asarray(qs, jnp.int32))).tolist()
        self.assertEqual(got, [showdown_modify(p, q) for p, q in zip(powers, qs)])
        self.assertEqual(got, [190, 47, 24, 95, 10, 52, 60, 0])

    def test_chain_is_order_free_for_every_engine_factor(self):
        """Every product of the factors that can meet on one move (Charge 8192, Sport 2048 twice, pinch 6144, Thick
        Fat 2048) is exact, so the handler order cannot change the result."""
        import itertools
        pm = self.pm
        for factors in ([8192, 2048, 2048], [2048, 2048, 6144, 2048], [6144, 2048], [8192, 2048]):
            results = set()
            for order in itertools.permutations(factors):
                q = 4096
                for f in order:
                    q = int(pm.chain(q, f))
                results.add(q)
            self.assertEqual(len(results), 1, factors)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageHitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as jnp
        from gpu_engine import power_markers as pm
        cls.pm, cls.jnp = pm, jnp

    def test_single_hits(self):
        pm, jnp = self.pm, self.jnp
        r = pm.rage_hit(jnp.asarray([pm.RAGE, pm.RAGE, pm.RAGE, 0, pm.RAGE], jnp.uint32),
                        jnp.asarray([0, 6, 2, 0, -1], jnp.int32),
                        hit=jnp.asarray([True, True, True, True, False]),
                        holder_hp=jnp.asarray([10, 10, 0, 10, 10], jnp.int32))
        # +1; capped at +6 (handler runs, nothing rises); a KO'd holder gets nothing (sim/battle.ts:2063);
        # no Rage: nothing; no qualifying hit: nothing.
        self.assertEqual(np.asarray(r.atk_stage).tolist(), [1, 6, 2, 0, -1])
        self.assertEqual(np.asarray(r.raised).tolist(), [True, False, False, False, False])
        self.assertEqual(np.asarray(r.triggered).tolist(), [True, True, False, False, False])

    def test_once_per_hit(self):
        """Each hit runs moveHit and so the Hit event (data/mods/gen3/scripts.ts:465; sim/battle-actions.ts:1342)."""
        pm, jnp = self.pm, self.jnp
        v = jnp.asarray([pm.RAGE], jnp.uint32)
        stage = jnp.asarray([4], jnp.int32)
        for hp in (50, 30, 10):
            stage = pm.rage_hit(v, stage, hit=jnp.asarray([True]), holder_hp=jnp.asarray([hp])).atk_stage
        self.assertEqual(int(stage[0]), 6)

    def test_lifecycle(self):
        """Rage lands (volatile set), a foe hit raises Atk, the holder's next move attempt clears it."""
        pm, jnp = self.pm, self.jnp
        t = pm.from_metadata(metadata(MOVES))
        v = pm.set_rage(t, jnp.asarray([0], jnp.uint32), jnp.asarray([MOVES.index('rage')]),
                        landed=jnp.asarray([True])).volatile
        stage = pm.rage_hit(v, jnp.asarray([0]), hit=jnp.asarray([True]), holder_hp=jnp.asarray([5])).atk_stage
        v = pm.clear_before_move(v, attempted=jnp.asarray([True])).volatile
        after = pm.rage_hit(v, stage, hit=jnp.asarray([True]), holder_hp=jnp.asarray([5])).atk_stage
        self.assertEqual((int(stage[0]), int(v[0]), int(after[0])), (1, 0, 1))


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals above against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_member_facts(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key in ('type', 'category', 'basePower', 'accuracy', 'pp', 'priority', 'target', 'flags',
                            'volatileStatus', 'boosts', 'pseudoWeather'):
                    self.assertEqual(f[key], want[key], key)
                self.assertEqual((f['self'] or {}).get('volatileStatus'), want['self_volatile'])
                self.assertEqual(f['fns']['condition'], want['condition_fns'])
                self.assertEqual(f['fns']['move'], [])

    def test_table_rows_from_facts(self):
        from gpu_engine import power_markers as pm
        t = pm.from_metadata(metadata(MOVES))
        for move in MOVES[1:]:
            with self.subTest(move=move):
                f = self.facts[move]
                vol = f['volatileStatus']
                self.assertEqual(int(np.asarray(t.sets)[MOVES.index(move)]),
                                 BITS[vol] if vol in ('charge', 'mudsport', 'watersport') else 0)
                self.assertEqual(bool(np.asarray(t.rage)[MOVES.index(move)]),
                                 (f['self'] or {}).get('volatileStatus') == 'rage')


if __name__ == '__main__':
    unittest.main()
