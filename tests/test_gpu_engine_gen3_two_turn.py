"""Gen 3 batch M04-mod: the two-turn module gpu_engine/two_turn.py (Fly, Dig, Dive, Bounce, Skull Bash, Razor Wind,
Sky Attack) and the semi-invulnerable hit-through and doubling tables.

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells against the simulator's numbers, written here as literals with their source lines;
- identity: with the members (or the hitting moves) named, the table equals the one where their slots hold unknown
  names, except their own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  charge and semi-invulnerable sets over the whole Gen 3 move list;
- behaviour: charge start and release, Skull Bash's Def +1, the invulnerability gate (hit lists, Lock-On, field and
  self targets), both doubling stages, the sand/hail immunity, and the existing Solar Beam leaves (residual, abort
  clear, request lock and trap) carrying a generic charge move unchanged.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('fly', 'dig', 'dive', 'bounce', 'skullbash', 'razorwind', 'skyattack')
HITTERS = ('gust', 'twister', 'skyuppercut', 'thunder', 'earthquake', 'magnitude', 'surf', 'whirlpool')
OTHER_MOVES = ('tackle', 'splash', 'haze', 'spikes', 'roar', 'solarbeam', 'fissure')
MOVES = ['_none', *OTHER_MOVES, *HITTERS, *BATCH_MOVES]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones), in
# gpu_engine/move_proof.load_facts' field names.
NO_SECONDARY = []
SIMULATOR = {
    # data/mods/gen3/moves.ts:299-302 basePower 70 over data/moves.ts:5900-5940 (accuracy 95 :5902, pp 15 :5906,
    # target any :5937); flags data/mods/gen5/moves.ts:254-257; onTryMove data/mods/gen7/moves.ts:235-245.
    'fly': dict(basePower=70, accuracy=95, pp=15, type='Flying', target='any', critRatio=1, secondaries=NO_SECONDARY),
    # data/mods/gen3/moves.ts:197-200 basePower 60 over data/moves.ts:3588-3631 (accuracy 100 :3590, pp 10 :3594,
    # target normal :3628); flags data/mods/gen5/moves.ts:178-181.
    'dig': dict(basePower=60, accuracy=100, pp=10, type='Ground', target='normal', critRatio=1,
                secondaries=NO_SECONDARY),
    # data/mods/gen3/moves.ts:214-217 basePower 60 over data/moves.ts:3753-3800 (accuracy 100 :3755, pp 10 :3759,
    # target normal :3797); flags data/mods/gen7/moves.ts:152-157.
    'dive': dict(basePower=60, accuracy=100, pp=10, type='Water', target='normal', critRatio=1,
                 secondaries=NO_SECONDARY),
    # data/mods/gen5/moves.ts:84-87 (flags only) over data/moves.ts:1706-1750 (accuracy 85 :1708, basePower 85 :1709,
    # pp 5 :1712, secondary {chance: 30, status: 'par'} :1743-1746, target any :1747).
    'bounce': dict(basePower=85, accuracy=85, pp=5, type='Flying', target='any', critRatio=1,
                   secondaries=[dict(chance=30, status='par', volatileStatus=None, boosts=None, self=None)]),
    # data/mods/gen5/moves.ts:766-770 basePower 100, pp 15 over data/moves.ts:16629-16654 (accuracy 100 :16631,
    # target normal :16651); data/mods/gen8/moves.ts:621-624 sets only isNonstandard.
    'skullbash': dict(basePower=100, accuracy=100, pp=15, type='Normal', target='normal', critRatio=1,
                      secondaries=NO_SECONDARY),
    # data/mods/gen7/moves.ts:777-780 (isNonstandard only) over data/moves.ts:14785-14810 (accuracy 100 :14787,
    # basePower 80 :14788, pp 10 :14792, critRatio 2 :14806, target allAdjacentFoes :14807).
    'razorwind': dict(basePower=80, accuracy=100, pp=10, type='Normal', target='allAdjacentFoes', critRatio=2,
                      secondaries=NO_SECONDARY),
    # data/moves.ts:16655-16683, no gen3-gen8 mod entry (accuracy 90 :16657, basePower 140 :16658, pp 5 :16661,
    # critRatio 2 :16664, secondary {chance: 30, volatileStatus: 'flinch'} :16676-16679, target any :16680).
    'skyattack': dict(basePower=140, accuracy=90, pp=5, type='Flying', target='any', critRatio=2,
                      secondaries=[dict(chance=30, status=None, volatileStatus='flinch', boosts=None, self=None)]),
}
# Function-valued fields (load_facts `fns`): every member has only onTryMove; the condition handlers per member.
CONDITION_FNS = {
    'fly': ['onInvulnerability', 'onSourceModifyDamage'],                   # data/moves.ts:5925-5935
    'bounce': ['onInvulnerability', 'onSourceBasePower'],                   # data/moves.ts:1731-1741
    'dig': ['onImmunity', 'onInvulnerability', 'onSourceModifyDamage'],     # data/moves.ts:3613-3626
    'dive': ['onImmunity', 'onInvulnerability', 'onSourceModifyDamage'],    # data/moves.ts:3782-3794
    'skullbash': [], 'razorwind': [], 'skyattack': [],                      # no condition object
}
# onInvulnerability lists (Gen 3 names only; Hurricane, Smack Down, Thousand Arrows are later moves).
HIT_LIST = {
    'fly': {'gust', 'twister', 'skyuppercut', 'thunder'},   # data/moves.ts:5926
    'bounce': {'gust', 'twister', 'skyuppercut', 'thunder'},  # data/moves.ts:1732
    'dig': {'earthquake', 'magnitude'},                     # data/moves.ts:3617
    'dive': {'surf', 'whirlpool'},                          # data/moves.ts:3786
}
# Final ModifyDamage x2 (onSourceModifyDamage) and BasePower x2 (onSourceBasePower).
FINAL_X2 = {'fly': {'gust', 'twister'}, 'dig': {'earthquake', 'magnitude'}, 'dive': {'surf', 'whirlpool'}}
POWER_X2 = {'bounce': {'gust', 'twister'}}
KIND = {'fly': 1, 'bounce': 1, 'dig': 2, 'dive': 3}            # design note g03 section 2: air 1, ground 2, water 3
SKULL_BASH_DEF = 1                                             # data/moves.ts:16644 this.boost({def: 1})
WEATHER_IMMUNE = {'dig', 'dive'}                               # data/moves.ts:3613-3615, :3782-3784
CHARGE_DURATION = 2                                            # data/conditions.ts:290 twoturnmove duration 2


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
        from gpu_engine import two_turn
        cls.tt = two_turn
        cls.t = two_turn.from_metadata(metadata(MOVES))

    def test_charge_row(self):
        row = np.asarray(self.t.charge)
        self.assertEqual(row.tolist(), [m in BATCH_MOVES for m in MOVES])
        self.assertEqual(row.dtype, np.bool_)
        self.assertFalse(row[MOVES.index('solarbeam')])           # Solar Beam stays in solar_beam.py

    def test_volatile_and_kind_rows(self):
        vol, kind = np.asarray(self.t.volatile), np.asarray(self.t.kind)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(int(kind[i]), KIND.get(move, 0))
                self.assertEqual(int(vol[i]) > 0, move in KIND)
        self.assertNotEqual(int(vol[MOVES.index('fly')]), int(vol[MOVES.index('bounce')]))  # different stages

    def test_hit_through_rows(self):
        hit = np.asarray(self.t.hit_through)
        self.assertEqual(hit.shape, (5, len(MOVES)))
        self.assertFalse(hit[0].any())
        for holder, names in HIT_LIST.items():
            v = int(self.t.volatile[MOVES.index(holder)])
            with self.subTest(holder=holder):
                self.assertEqual({MOVES[i] for i in np.flatnonzero(hit[v])}, names)

    def test_doubling_rows(self):
        final, power = np.asarray(self.t.final_double), np.asarray(self.t.power_double)
        for holder in KIND:
            v = int(self.t.volatile[MOVES.index(holder)])
            with self.subTest(holder=holder):
                self.assertEqual({MOVES[i] for i in np.flatnonzero(final[v])}, FINAL_X2.get(holder, set()))
                self.assertEqual({MOVES[i] for i in np.flatnonzero(power[v])}, POWER_X2.get(holder, set()))
        self.assertFalse(final[0].any() or power[0].any())

    def test_skull_bash_and_weather_rows(self):
        self.assertEqual(np.asarray(self.t.skull_bash).tolist(), [m == 'skullbash' for m in MOVES])
        self.assertEqual(np.asarray(self.t.weather_immune).tolist(), [m in WEATHER_IMMUNE for m in MOVES])

    def test_module_constants_equal_the_simulator(self):
        tt = self.tt
        self.assertEqual(set(tt.TWO_TURN_MOVES), set(BATCH_MOVES))
        self.assertEqual(tt.CHARGE_DURATION, CHARGE_DURATION)
        self.assertEqual(tt.SKULL_BASH_DEF, SKULL_BASH_DEF)
        self.assertEqual(set(tt.WEATHER_IMMUNE), WEATHER_IMMUNE)
        for holder, names in HIT_LIST.items():
            listed = set(tt.HIT_THROUGH[tt.VOLATILE_OF[holder]])
            self.assertEqual(listed & set(MOVES), names, holder)
        for holder in ('fly', 'bounce'):
            self.assertEqual(set(tt.HIT_THROUGH[tt.VOLATILE_OF[holder]]) - HIT_LIST[holder],
                             {'hurricane', 'smackdown', 'thousandarrows'}, holder)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def _diff(self, renamed_set):
        from gpu_engine import two_turn
        named = two_turn.from_metadata(metadata(MOVES))
        renamed = [m if m not in renamed_set else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = two_turn.from_metadata(metadata(renamed))
        out = {}
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            cols = {int(i) for i in np.argwhere(a != b)[:, -1]}
            out[field] = (cols, b)
        return out

    def test_only_the_member_cells_change(self):
        members = {MOVES.index(m) for m in BATCH_MOVES}
        semi = {MOVES.index(m) for m in KIND}
        allowed = {'charge': members, 'volatile': semi, 'kind': semi, 'hit_through': set(), 'final_double': set(),
                   'power_double': set(), 'skull_bash': {MOVES.index('skullbash')},
                   'weather_immune': {MOVES.index('dig'), MOVES.index('dive')}}
        diff = self._diff(set(BATCH_MOVES))
        self.assertEqual(set(diff), set(allowed))
        for field, (cols, other) in diff.items():
            self.assertEqual(cols, allowed[field], field)
            if field not in ('hit_through', 'final_double', 'power_double'):
                self.assertFalse(other.any(), field)               # unknown names carry no two-turn cell

    def test_only_the_hitter_columns_change(self):
        diff = self._diff(set(HITTERS))
        hitters = {MOVES.index(m) for m in HITTERS}
        doubled = {MOVES.index(m) for m in ('gust', 'twister', 'earthquake', 'magnitude', 'surf', 'whirlpool')}
        self.assertEqual(diff['hit_through'][0], hitters)
        self.assertEqual(diff['final_double'][0], doubled)
        self.assertEqual(diff['power_double'][0], {MOVES.index('gust'), MOVES.index('twister')})
        for field in ('charge', 'volatile', 'kind', 'skull_bash', 'weather_immune'):
            self.assertEqual(diff[field][0], set(), field)
        for field in ('hit_through', 'final_double', 'power_double'):
            self.assertFalse(diff[field][1].any(), field)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals and rows against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof, two_turn
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = two_turn.from_metadata(metadata(cls.moves))
        cls.tt = two_turn

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertTrue(f['flags'].get('charge'))
                self.assertEqual(f['fns']['move'], ['onTryMove'])
                self.assertEqual(f['fns']['condition'], CONDITION_FNS[move])

    def test_charge_flag_set(self):
        """Every Gen 3 charge-flag move is a member or Solar Beam (gpu_engine/solar_beam.py)."""
        charged = {m for m, f in self.facts.items() if f['flags'].get('charge')}
        self.assertEqual(charged, set(BATCH_MOVES) | {'solarbeam'})
        row = np.asarray(self.all.charge)
        self.assertEqual({self.moves[i] for i in np.flatnonzero(row)}, set(BATCH_MOVES))

    def test_semi_invulnerable_set(self):
        """The Gen 3 moves whose condition has onInvulnerability are exactly the four volatile rows."""
        semi = {m for m, f in self.facts.items() if 'onInvulnerability' in f['fns']['condition']}
        self.assertEqual(semi, set(KIND))
        vol = np.asarray(self.all.volatile)
        self.assertEqual({self.moves[i] for i in np.flatnonzero(vol)}, set(KIND))

    def test_hit_lists_name_gen3_moves(self):
        for holder, names in HIT_LIST.items():
            listed = set(self.tt.HIT_THROUGH[self.tt.VOLATILE_OF[holder]])
            self.assertEqual(listed & set(self.facts), names, holder)

    def test_every_gen3_target_is_classified(self):
        """foe_targeted refuses an unknown target string; the Gen 3 list must contain none."""
        targets = [None] + [self.facts[m]['target'] for m in self.moves[1:]]
        row = np.asarray(self.tt.foe_targeted(targets, names=self.moves))   # raises if any real move lacks a target
        self.assertEqual(row.shape, (len(self.moves),))
        for move in BATCH_MOVES + HITTERS:
            self.assertTrue(row[self.moves.index(move)], move)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics, two_turn
        cls.j, cls.m, cls.tt = j, mechanics, two_turn
        cls.t = two_turn.from_metadata(metadata(MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def test_charge_turn_starts_every_member(self):
        n = len(BATCH_MOVES)
        out = self.tt.try_move(self.t, self.arr([0] * n), self.arr([0] * n), self.mv(*BATCH_MOVES),
                               eligible=self.arr([True] * n, bool))
        self.assertEqual(np.asarray(out.charge_move).tolist(), [MOVES.index(m) for m in BATCH_MOVES])
        self.assertEqual(np.asarray(out.charge_counter).tolist(), [CHARGE_DURATION] * n)
        self.assertTrue(np.asarray(out.starts).all())
        self.assertFalse(np.asarray(out.release).any())

    def test_release_turn_clears_and_proceeds(self):
        """removeVolatile(move.id) succeeds: the move proceeds and both leaves clear (twoturnmove's onEnd follows)."""
        moves = self.mv('fly', 'dig', 'skullbash', 'skyattack')
        out = self.tt.try_move(self.t, moves, self.arr([1, 1, 1, 1]), moves, eligible=self.arr([True] * 4, bool))
        self.assertEqual(np.asarray(out.charge_move).tolist(), [0] * 4)
        self.assertEqual(np.asarray(out.charge_counter).tolist(), [0] * 4)
        self.assertTrue(np.asarray(out.release).all())
        self.assertFalse(np.asarray(out.starts).any())

    def test_other_moves_and_ineligible_lanes_unchanged(self):
        moves = self.mv('tackle', 'solarbeam', 'gust', 'fly', 'dive')
        old_move = self.mv('_none', 'solarbeam', '_none', '_none', 'dive')
        old_counter = self.arr([0, 2, 0, 0, 1])
        eligible = self.arr([True, True, True, False, False], bool)
        out = self.tt.try_move(self.t, old_move, old_counter, moves, eligible=eligible)
        self.assertEqual(np.asarray(out.charge_move).tolist(), np.asarray(old_move).tolist())
        self.assertEqual(np.asarray(out.charge_counter).tolist(), [0, 2, 0, 0, 1])
        self.assertFalse(np.asarray(out.starts).any() or np.asarray(out.release).any())

    def test_skull_bash_def_boost_on_the_charge_turn(self):
        """data/moves.ts:16644: Def +1 at the charge, capped at +6; no boost on the release or for other members."""
        moves = self.mv('skullbash', 'skullbash', 'skullbash', 'skullbash', 'fly')
        out = self.tt.skull_bash_boost(self.t, moves, self.arr([0, 5, 6, -2, 0]),
                                       starts=self.arr([True, True, True, False, True], bool))
        self.assertEqual(np.asarray(out.stage).tolist(), [1, 6, 6, -2, 0])
        self.assertEqual(np.asarray(out.attempted).tolist(), [True, True, True, False, False])
        self.assertEqual(np.asarray(out.raised).tolist(), [True, True, False, False, False])

    def test_invulnerability_hit_lists(self):
        cases = [  # (target's charge move, attacking move, misses)
            ('fly', 'gust', False), ('fly', 'twister', False), ('fly', 'skyuppercut', False), ('fly', 'thunder', False),
            ('fly', 'tackle', True), ('fly', 'earthquake', True), ('fly', 'surf', True), ('fly', 'fissure', True),
            ('bounce', 'gust', False), ('bounce', 'thunder', False), ('bounce', 'tackle', True),
            ('dig', 'earthquake', False), ('dig', 'magnitude', False), ('dig', 'fissure', True),
            ('dig', 'gust', True), ('dig', 'surf', True),
            ('dive', 'surf', False), ('dive', 'whirlpool', False), ('dive', 'earthquake', True),
            ('dive', 'thunder', True), ('dive', 'roar', True),
            ('skullbash', 'tackle', False), ('razorwind', 'tackle', False), ('skyattack', 'tackle', False),
            ('solarbeam', 'tackle', False), ('_none', 'tackle', False),
        ]
        target = self.mv(*[c[0] for c in cases])
        move = self.mv(*[c[1] for c in cases])
        got = self.tt.invulnerable_miss(self.t, target, move, targeted=self.arr([True] * len(cases), bool))
        self.assertEqual(np.asarray(got).tolist(), [c[2] for c in cases])

    # Gen 3 declared targets (no gen3-gen8 mod entry changes them): Tackle data/moves.ts:18828, Splash :17711, Haze
    # :8177, Spikes :17534, Roar :15172, Curse :3307 (data/mods/gen7/moves.ts:117-120 keeps "normal").
    SMALL = ['_none', 'tackle', 'splash', 'haze', 'spikes', 'roar', 'curse']
    SMALL_TARGETS = [None, 'normal', 'self', 'all', 'foeSide', 'normal', 'normal']

    def test_field_side_and_self_moves_bypass(self):
        """gen3/scripts.ts:306-320: field and side targets skip the Invulnerability event. The column is complete:
        every real move of the (small) vocabulary has its simulator target."""
        column = np.asarray(self.tt.foe_targeted(self.SMALL_TARGETS, names=self.SMALL))
        self.assertEqual(column.tolist(), [False, True, False, False, False, True, True])
        names = ('tackle', 'splash', 'haze', 'spikes', 'roar')
        targeted = self.arr([bool(column[self.SMALL.index(n)]) for n in names], bool)
        got = self.tt.invulnerable_miss(self.t, self.mv(*['fly'] * 5), self.mv(*names), targeted=targeted)
        self.assertEqual(np.asarray(got).tolist(), [True, False, False, False, True])

    def test_absent_target_for_a_real_move_is_rejected(self):
        """Reviewer M04 item 1: an absent target would read as non-foe and silently disable the invulnerability check,
        so a missing entry for any real move raises at table build; only the '_none' placeholder may be absent."""
        tt = self.tt
        with self.assertRaises(ValueError):            # Tackle (a real move) with no target, names given
            tt.foe_targeted([None, None, 'self'], names=['_none', 'tackle', 'splash'])
        with self.assertRaises(ValueError):            # empty string is absent too
            tt.foe_targeted([None, '', 'self'], names=['_none', 'tackle', 'splash'])
        with self.assertRaises(ValueError):            # without names only index 0 may be absent
            tt.foe_targeted([None, 'normal', None])
        with self.assertRaises(ValueError):            # the column must cover the whole vocabulary
            tt.foe_targeted([None, 'normal'], names=['_none', 'tackle', 'splash'])
        ok = tt.foe_targeted([None, 'normal', 'self'], names=['_none', 'tackle', 'splash'])
        self.assertEqual(np.asarray(ok).tolist(), [False, True, False])

    def test_non_ghost_curse_is_retargeted_to_the_user(self):
        """Curse is declared "normal", but the Gen 4 onModifyMove inherited by Gen 3 sets target 'self' for a
        non-Ghost user (data/mods/gen4/moves.ts:271-276) and useMoveInner re-picks the user (data/mods/gen3/
        scripts.ts:163-169, sim/battle.ts:2535-2536): it never meets a Flying foe's Invulnerability event. Ghost Curse
        keeps the foe target and misses the Flying foe; Tackle is unaffected by the user's type."""
        tt = self.tt
        self.assertEqual(tt.RETARGET_SELF_UNLESS_GHOST, ('curse',))
        column = tt.foe_targeted(self.SMALL_TARGETS, names=self.SMALL)
        retarget = tt.retarget_self_unless_ghost(self.SMALL)
        self.assertEqual(np.asarray(retarget).tolist(), [False] * 6 + [True])
        small_moves = self.arr([self.SMALL.index(n) for n in ('curse', 'curse', 'tackle', 'tackle')])
        ghost = self.arr([False, True, False, True], bool)
        targeted = tt.effective_targeted(column, retarget, small_moves, ghost)
        self.assertEqual(np.asarray(targeted).tolist(), [False, True, True, True])
        # Curse is not a row of the main test vocabulary; its hit-through cell against Fly is False like Tackle's,
        # so Tackle stands in for the move index in the Invulnerability table.
        got = tt.invulnerable_miss(self.t, self.mv(*['fly'] * 4), self.mv(*['tackle'] * 4), targeted=targeted)
        self.assertEqual(np.asarray(got).tolist(), [False, True, True, True])

    def test_foe_targeted_classifies_and_refuses_unknown(self):
        got = self.tt.foe_targeted([None, 'normal', 'any', 'allAdjacentFoes', 'allAdjacent', 'randomNormal',
                                    'scripted', 'self', 'all', 'foeSide', 'allySide', 'allies'])
        self.assertEqual(np.asarray(got).tolist(), [False] + [True] * 6 + [False] * 5)
        with self.assertRaises(ValueError):
            self.tt.foe_targeted(['normal', 'everywhere'])

    def test_lock_on_hits_through(self):
        """Lock-On's onSourceInvulnerability (priority 1) returns 0 first; 0 is not === false (gen3/scripts.ts:323)."""
        got = self.tt.invulnerable_miss(self.t, self.mv('fly', 'dig', 'dive', 'fly'),
                                        self.mv('tackle', 'tackle', 'tackle', 'tackle'),
                                        targeted=self.arr([True] * 4, bool),
                                        sure_hit=self.arr([True, True, True, False], bool))
        self.assertEqual(np.asarray(got).tolist(), [False, False, False, True])

    def test_semi_invulnerable(self):
        got = self.tt.semi_invulnerable(self.t, self.mv('fly', 'bounce', 'dig', 'dive', 'skullbash', 'razorwind',
                                                        'skyattack', 'solarbeam', '_none'))
        self.assertEqual(np.asarray(got).tolist(), [True] * 4 + [False] * 5)

    def test_bounce_doubles_base_power_only(self):
        """Bounce: onSourceBasePower x2 for Gust/Twister (data/moves.ts:1737-1741); Fly's x2 is at the final stage."""
        got = self.tt.base_power(self.t, self.mv('bounce', 'bounce', 'bounce', 'fly', 'dig', '_none'),
                                 self.mv('gust', 'twister', 'thunder', 'gust', 'earthquake', 'gust'),
                                 self.arr([40, 40, 120, 40, 100, 40]))
        self.assertEqual(np.asarray(got).tolist(), [80, 80, 120, 40, 100, 40])
        self.assertEqual(np.asarray(got).dtype, np.int32)

    def test_final_stage_doubling(self):
        cases = [('fly', 'gust', 2), ('fly', 'twister', 2), ('fly', 'thunder', 1), ('fly', 'skyuppercut', 1),
                 ('dig', 'earthquake', 2), ('dig', 'magnitude', 2), ('dive', 'surf', 2), ('dive', 'whirlpool', 2),
                 ('bounce', 'gust', 1), ('dive', 'earthquake', 1), ('skyattack', 'gust', 1), ('_none', 'surf', 1)]
        num, den = self.tt.damage_modifier(self.t, self.mv(*[c[0] for c in cases]), self.mv(*[c[1] for c in cases]))
        self.assertEqual(np.asarray(num).tolist(), [c[2] for c in cases])
        self.assertEqual(np.asarray(den).tolist(), [1] * len(cases))

    def test_final_double_is_exact_in_q12(self):
        """chainModify(2) at the ModifyDamage event: the Q12 modify by 2/1 is an exact doubling for damage values."""
        base = self.j.arange(0, 4096, dtype=self.j.int32)
        self.assertEqual(np.asarray(self.m.modify(base, 2, 1)).tolist(), (np.arange(4096) * 2).tolist())

    def test_weather_immunity(self):
        got = self.tt.weather_immune(self.t, self.mv('dig', 'dive', 'fly', 'bounce', 'skullbash', 'solarbeam', '_none'))
        self.assertEqual(np.asarray(got).tolist(), [True, True, False, False, False, False, False])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda cm, cc, mv, el: self.tt.try_move(self.t, cm, cc, mv, eligible=el))
        out = fn(self.mv('_none', 'fly'), self.arr([0, 1]), self.mv('fly', 'fly'), self.arr([True, True], bool))
        self.assertEqual(np.asarray(out.starts).tolist(), [True, False])
        self.assertEqual(np.asarray(out.release).tolist(), [False, True])
        self.assertEqual(out.charge_move.shape, (2,))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ExistingChargeLeavesTests(unittest.TestCase):
    """The Solar Beam leaves the wire batch reuses already carry a generic charge move: residual duration 2, the abort
    clear, the request hard lock and the switch trap (twoturnmove, data/conditions.ts:287-323)."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import solar_beam, state, two_turn
        cls.j, cls.sb, cls.st, cls.tt = j, solar_beam, state, two_turn

    def charging_state(self, move='fly', counter=CHARGE_DURATION):
        j = self.j
        s = self.st.empty_state(1)
        slots = j.asarray([MOVES.index(m) for m in ('tackle', move, 'gust', 'earthquake')], j.int32)
        return s._replace(moves=s.moves.at[0, 0, 0].set(slots), pp=s.pp.at[0, 0, 0].set(10),
                          hp=s.hp.at[0].set(100), done=j.zeros((1,), bool),
                          charge_move=s.charge_move.at[0, 0, 0].set(MOVES.index(move)),
                          charge_counter=s.charge_counter.at[0, 0, 0].set(counter))

    def test_residual_lasts_through_the_charge_turn_only(self):
        s = self.charging_state()
        ordinary = self.j.asarray([True])
        s = self.sb.residual(s, eligible=ordinary)
        self.assertEqual((int(s.charge_move[0, 0, 0]), int(s.charge_counter[0, 0, 0])), (MOVES.index('fly'), 1))
        s = self.sb.residual(s, eligible=ordinary)
        self.assertEqual((int(s.charge_move[0, 0, 0]), int(s.charge_counter[0, 0, 0])), (0, 0))

    def test_abort_clear_removes_any_charge(self):
        """twoturnmove onMoveAborted: solar_beam.clear has no move filter."""
        s = self.sb.clear(self.charging_state('dig'), 0, eligible=self.j.asarray([True]))
        self.assertEqual((int(s.charge_move[0, 0, 0]), int(s.charge_counter[0, 0, 0])), (0, 0))

    def test_request_locks_the_charge_slot_and_traps(self):
        s = self.charging_state('bounce', 1)
        self.assertEqual(np.asarray(self.st.usable_moves(s))[0, 0].tolist(), [False, True, False, False])
        legal = np.asarray(self.st.legal_actions(s))[0, 0]
        self.assertEqual(legal[:4].tolist(), [False, True, False, False])
        self.assertFalse(legal[4:].any())                          # onLockMove sets trapped (sim/pokemon.ts:1105-1108)

    def test_module_release_matches_the_leaf(self):
        s = self.charging_state('dive', 1)
        t = self.tt.from_metadata(metadata(MOVES))
        out = self.tt.try_move(t, s.charge_move[:, 0, 0], s.charge_counter[:, 0, 0],
                               self.j.asarray([MOVES.index('dive')]), eligible=self.j.asarray([True]))
        self.assertTrue(bool(out.release[0]))
        self.assertEqual((int(out.charge_move[0]), int(out.charge_counter[0])), (0, 0))


if __name__ == '__main__':
    unittest.main()
