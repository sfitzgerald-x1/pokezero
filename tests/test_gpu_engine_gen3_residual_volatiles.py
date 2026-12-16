"""Gen 3 batch M09b-mod: the residual-volatile module gpu_engine/residual_volatiles.py (Ingrain, Nightmare, Curse's
Ghost form, Memento).

Module only: nothing here runs the step (the wire batch connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module constants against the simulator's numbers, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts;
- behaviour: each use rule (start, fail, Substitute, Protect lane, HP cost, self-faint), each residual amount and its
  clamps, the Nightmare clear on a sleep change, the faint clear and the Baton Pass mask.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('ingrain', 'nightmare', 'curse', 'memento')
OTHER_MOVES = ('tackle', 'charm', 'leechseed', 'explosion', 'splash')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
GHOST = TYPES.index('ghost')
NORMAL = TYPES.index('normal')
DARK = TYPES.index('dark')
MOVES = ['_none', *OTHER_MOVES, *BATCH_MOVES]
NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)   # gpu_engine/mechanics.py:16
LEECH_SEED = 4                                   # gpu_engine/state.py:16, an unrelated bit that must survive

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones).
SIMULATOR = {
    # data/moves.ts:9614-9645: accuracy true :9616, basePower 0 :9617, Status :9618, pp 20 :9620, priority 0 :9621,
    # flags :9622, volatileStatus :9623, target self :9641, type Grass :9642. data/mods/gen4/moves.ts:699-706 changes
    # only the residual order.
    'ingrain': dict(accuracy=True, basePower=0, pp=20, priority=0, type='Grass', category='Status', target='self',
                    flags={'snatch': 1, 'nonsky': 1, 'metronome': 1}, volatileStatus='ingrain', boosts=None),
    # data/moves.ts:12706-12734 (pp 15 :12713, flags :12715, volatileStatus :12716, target normal :12730, type Ghost
    # :12731); accuracy true data/mods/gen3/moves.ts:458-461.
    'nightmare': dict(accuracy=True, basePower=0, pp=15, priority=0, type='Ghost', category='Status',
                      target='normal', flags={'protect': 1, 'mirror': 1, 'metronome': 1},
                      volatileStatus='nightmare', boosts=None),
    # data/moves.ts:3269-3311 (accuracy true :3271, pp 10 :3275, volatileStatus :3278, target normal :3307);
    # data/mods/gen4/moves.ts:268-288 (flags {metronome} :270, type ??? :287); target normal also
    # data/mods/gen7/moves.ts:117-120.
    'curse': dict(accuracy=True, basePower=0, pp=10, priority=0, type='???', category='Status', target='normal',
                  flags={'metronome': 1}, volatileStatus='curse', boosts=None),
    # data/moves.ts:11630-11648 (pp 10 :11636, flags :11638, boosts :11639-11642, target normal :11644, type Dark
    # :11645); accuracy true data/mods/gen3/moves.ts:395-398.
    'memento': dict(accuracy=True, basePower=0, pp=10, priority=0, type='Dark', category='Status', target='normal',
                    flags={'protect': 1, 'mirror': 1, 'metronome': 1}, volatileStatus=None,
                    boosts={'atk': -2, 'spa': -2}),
}
# Function-valued fields (move, condition) of the merged Gen 3 entries.
FUNCTIONS = {
    'ingrain': ([], ['onDragOut', 'onResidual', 'onStart', 'onTrapPokemon']),   # data/moves.ts:9624-9640
    'nightmare': ([], ['onResidual', 'onStart']),                               # data/moves.ts:12717-12729
    # data/mods/gen4/moves.ts:271 onModifyMove; data/moves.ts:3286 onTryHit, :3295 onHit; condition :3299, :3303.
    'curse': (['onHit', 'onModifyMove', 'onTryHit'], ['onResidual', 'onStart']),
    'memento': ([], []),                                                        # data/moves.ts:11630-11648
}
# Residual subOrders at order 10: data/mods/gen4/moves.ts:703-704 (ingrain 1), :991-992 (nightmare 7), :284-285
# (curse 8).
SUBORDER = {'ingrain': 1, 'nightmare': 7, 'curse': 8}
# Fractions: data/moves.ts:9630 baseMaxhp/16 heal; :12727 baseMaxhp/4; :3304 baseMaxhp/4; :3296 source.maxhp/2 cost.
DENS = dict(ingrain=16, nightmare=4, curse=4, curse_cost=2)
# Memento boosts in the engine's stage order Atk,Def,SpA,SpD,Spe,Acc,Eva (data/moves.ts:11639-11642).
MEMENTO_ROW = [-2, 0, -2, 0, 0, 0, 0]
# docs/gen3/g07_volatile_bits.md section 1.1: bit 3 ROOTED (existing, gpu_engine/state.py:17), 18 NIGHTMARE, 19 CURSED.
BITS = dict(ROOTED=8, NIGHTMARE=262144, CURSED=524288)


def metadata(moves, types=TYPES):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=['_none', 'a'],
                               types=list(types)), 'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import residual_volatiles
        cls.rv = residual_volatiles
        cls.t = residual_volatiles.from_metadata(metadata(MOVES))

    def test_rows(self):
        for field in ('ingrain', 'nightmare', 'curse', 'memento'):
            row = np.asarray(getattr(self.t, field))
            self.assertEqual((row.dtype, row.shape), (np.bool_, (len(MOVES),)), field)
            for i, move in enumerate(MOVES):
                with self.subTest(field=field, move=move):
                    self.assertEqual(bool(row[i]), move == field)
        boosts = np.asarray(self.t.memento_boosts)
        self.assertEqual((boosts.dtype, boosts.shape), (np.int32, (len(MOVES), 7)))
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(boosts[i].tolist(), MEMENTO_ROW if move == 'memento' else [0] * 7)
        self.assertEqual(int(self.t.ghost_type), GHOST)

    def test_memento_row_equals_the_simulator_boosts(self):
        stats = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion']
        want = [SIMULATOR['memento']['boosts'].get(s, 0) for s in stats]
        self.assertEqual(list(self.rv.MEMENTO_BOOSTS), want)
        self.assertEqual(want, MEMENTO_ROW)

    def test_module_constants_equal_the_simulator(self):
        self.assertEqual(set(self.rv.MEMBERS), set(BATCH_MOVES))
        self.assertEqual(self.rv.RESIDUAL_ORDER, 10)
        self.assertEqual(dict(self.rv.RESIDUAL_SUBORDER), SUBORDER)
        self.assertEqual((self.rv.INGRAIN_HEAL_DEN, self.rv.NIGHTMARE_DEN, self.rv.CURSE_DEN, self.rv.CURSE_COST_DEN),
                         (DENS['ingrain'], DENS['nightmare'], DENS['curse'], DENS['curse_cost']))

    def test_bits_follow_the_allocation_table(self):
        from gpu_engine import state
        self.assertEqual((self.rv.ROOTED, self.rv.NIGHTMARE, self.rv.CURSED),
                         (BITS['ROOTED'], BITS['NIGHTMARE'], BITS['CURSED']))
        self.assertEqual(self.rv.ROOTED, state.ROOTED)                 # imported, not redefined (g07 rule 5)
        self.assertFalse(hasattr(state, 'NIGHTMARE') or hasattr(state, 'CURSED'))
        taken = 0
        for name in ('FLINCH', 'LEECH_SEED', 'FOCUS_PUNCH', 'FOCUS_LOST', 'DESTINY_BOND', 'ATTRACT', 'TRUANT'):
            taken |= getattr(state, name)
        self.assertEqual((self.rv.NIGHTMARE | self.rv.CURSED) & taken, 0)
        self.assertLess(self.rv.CURSED, 2 ** 31)                         # bit 31 reserved (g07 1.1)

    def test_baton_and_faint_masks(self):
        """copyVolatileFrom skips noCopy only (sim/pokemon.ts:1267-1274): ingrain and curse pass, nightmare is noCopy
        (data/moves.ts:12718). clearVolatile empties all three."""
        self.assertEqual(self.rv.BATON_COPY, BITS['ROOTED'] | BITS['CURSED'])
        self.assertEqual(self.rv.FAINT_CLEAR, BITS['ROOTED'] | BITS['NIGHTMARE'] | BITS['CURSED'])

    def test_no_ghost_type_in_the_vocabulary(self):
        t = self.rv.from_metadata(metadata(MOVES, [x for x in TYPES if x != 'ghost']))
        self.assertEqual(int(t.ghost_type), -1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import residual_volatiles
        named = residual_volatiles.from_metadata(metadata(MOVES))
        renamed = [mv if mv not in BATCH_MOVES else f'unknown{i}' for i, mv in enumerate(MOVES)]
        other = residual_volatiles.from_metadata(metadata(renamed))
        allowed = {'ingrain': {MOVES.index('ingrain')}, 'nightmare': {MOVES.index('nightmare')},
                   'curse': {MOVES.index('curse')}, 'memento': {MOVES.index('memento')},
                   'memento_boosts': {MOVES.index('memento')}, 'ghost_type': set()}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            if field == 'ghost_type':
                self.assertEqual(int(a), int(b))
                continue
            self.assertEqual({int(i) for i in np.argwhere(a != b)[:, 0]}, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no cell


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
                self.assertEqual(f['secondaries'], [])
                self.assertIsNone(f['damage'])
                self.assertIsNone(f['heal'])

    def test_handlers_equal_the_simulator(self):
        for move, (on_move, on_condition) in FUNCTIONS.items():
            with self.subTest(move=move):
                self.assertEqual(self.facts[move]['fns']['move'], on_move)
                self.assertEqual(self.facts[move]['fns']['condition'], on_condition)

    def test_volatile_names_are_the_comparator_names(self):
        """g07 rule 6: the comparator name of each bit is the simulator volatile name."""
        self.assertEqual({mv: self.facts[mv]['volatileStatus'] for mv in ('ingrain', 'nightmare', 'curse')},
                         {'ingrain': 'ingrain', 'nightmare': 'nightmare', 'curse': 'curse'})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import residual_volatiles
        cls.j, cls.rv = j, residual_volatiles
        cls.t = residual_volatiles.from_metadata(metadata(MOVES))
        cls.R, cls.N, cls.C = BITS['ROOTED'], BITS['NIGHTMARE'], BITS['CURSED']

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names], self.j.int32)

    def arr(self, values):
        return self.j.asarray(values, self.j.int32)

    def u32(self, values):
        return self.j.asarray(values, self.j.uint32)

    def tf(self, *values):
        return self.j.asarray(values, bool)

    def ls(self, x):
        return np.asarray(x).tolist()

    # ------------------------------------------------------------------ Ingrain

    def test_ingrain_use_sets_or_fails(self):
        """volatileStatus ingrain on the user (target self, accuracy true, data/moves.ts:9616-9641); a second use fails
        (addVolatile without onRestart, sim/pokemon.ts:2006-2008). Other bits survive."""
        R = self.R
        out = self.rv.ingrain_use(self.t, self.mv('ingrain', 'ingrain', 'tackle', 'ingrain'),
                                  volatile=self.u32([LEECH_SEED, R, 0, 0]), acts=self.tf(True, True, True, False))
        self.assertEqual(self.ls(out.volatile), [LEECH_SEED | R, R, 0, 0])
        self.assertEqual(self.ls(out.started), [True, False, False, False])
        self.assertEqual(self.ls(out.failed), [False, True, False, False])

    def test_ingrain_residual_amounts(self):
        """heal(baseMaxhp/16): 300 -> 18; capped at max HP (290 -> 300 heals 10); nothing at full HP or for a fainted
        or un-rooted holder; max HP 15 -> 15/16 <= 1 becomes 1 (sim/battle.ts:2301-2302, :2308; sim/pokemon.ts:
        1668-1673)."""
        R = self.R
        out = self.rv.ingrain_residual(self.u32([R, R, R, R, R, 0, R]), self.arr([100, 290, 300, 10, 0, 100, 100]),
                                       self.arr([300, 300, 300, 15, 300, 300, 300]),
                                       eligible=self.tf(True, True, True, True, True, True, False))
        self.assertEqual(self.ls(out.hp), [118, 300, 300, 11, 0, 100, 100])
        self.assertEqual(self.ls(out.amount), [18, 10, 0, 1, 0, 0, 0])

    # ------------------------------------------------------------------ Nightmare

    def test_nightmare_use_needs_sleep_and_no_substitute(self):
        """onStart fails unless slp (data/moves.ts:12719-12722); a Substitute fails a Status move without bypasssub
        (data/mods/gen4/moves.ts:1309-1318); an existing nightmare fails (no onRestart). A lane whose `hit` is false
        (Protect) or whose target has fainted neither starts nor counts as this effect's failure."""
        N = self.N
        out = self.rv.nightmare_use(
            self.t, self.mv('nightmare', 'nightmare', 'nightmare', 'nightmare', 'nightmare', 'nightmare', 'tackle'),
            target_volatile=self.u32([LEECH_SEED, 0, 0, N, 0, 0, 0]),
            target_status=self.arr([SLP, NONE, SLP, SLP, SLP, SLP, SLP]),
            target_hp=self.arr([100, 100, 100, 100, 100, 0, 100]),
            target_substitute_hp=self.arr([0, 0, 50, 0, 0, 0, 0]),
            hit=self.tf(True, True, True, True, False, True, True), acts=self.tf(*[True] * 7))
        self.assertEqual(self.ls(out.volatile), [LEECH_SEED | N, 0, 0, N, 0, 0, 0])
        self.assertEqual(self.ls(out.started), [True, False, False, False, False, False, False])
        self.assertEqual(self.ls(out.failed), [False, True, True, True, False, False, False])

    def test_nightmare_residual_amounts(self):
        """damage(baseMaxhp/4): 301 -> 75; capped at the HP (50 -> 0); max HP 3 -> 0.75 clamps to 1 (sim/battle.ts:
        2147, :2162); only NIGHTMARE holders that are alive and eligible. The residual does not re-check sleep."""
        N = self.N
        out = self.rv.nightmare_residual(self.u32([N, N, N, N, self.C, N]), self.arr([200, 50, 3, 0, 200, 200]),
                                         self.arr([301, 301, 3, 301, 301, 301]),
                                         eligible=self.tf(True, True, True, True, True, False))
        self.assertEqual(self.ls(out.hp), [125, 0, 2, 0, 200, 200])
        self.assertEqual(self.ls(out.amount), [75, 50, 1, 0, 0, 0])

    def test_nightmare_ends_with_the_sleep(self):
        """cureStatus / clearStatus of slp remove nightmare (sim/pokemon.ts:1700, :1780); a new sleep's onStart removes
        it (data/mods/gen3/conditions.ts:16-18). An unbroken sleep keeps it; other bits survive."""
        N, C = self.N, self.C
        out = self.rv.nightmare_after_status(self.u32([N | C, N, N, N | LEECH_SEED]), self.arr([SLP, NONE, SLP, PAR]),
                                             sleep_started=self.tf(False, False, True, False))
        self.assertEqual(self.ls(out), [N | C, 0, 0, LEECH_SEED])

    # ------------------------------------------------------------------ Curse

    def curse(self, n, **kw):
        kw.setdefault('user_types', self.arr([[GHOST, 0]] * n))
        kw.setdefault('user_hp', self.arr([301] * n))
        kw.setdefault('user_max_hp', self.arr([301] * n))
        kw.setdefault('target_volatile', self.u32([0] * n))
        kw.setdefault('target_hp', self.arr([200] * n))
        kw.setdefault('target_substitute_hp', self.arr([0] * n))
        kw.setdefault('hit', self.tf(*[True] * n))
        kw.setdefault('acts', self.tf(*[True] * n))
        return kw

    def test_curse_ghost_form_curses_and_costs_half(self):
        """Ghost user: volatile on the target, then directDamage(maxhp/2) = 150 of 301 (data/moves.ts:3295-3297;
        sim/battle.ts:2249). A dual type with Ghost second (Dark/Ghost) is Ghost too (hasType)."""
        C = self.C
        out = self.rv.curse_use(self.t, self.mv('curse', 'curse'), **self.curse(
            2, user_types=self.arr([[GHOST, 0], [DARK, GHOST]]), target_volatile=self.u32([0, LEECH_SEED])))
        self.assertEqual(self.ls(out.ghost), [True, True])
        self.assertEqual(self.ls(out.started), [True, True])
        self.assertEqual(self.ls(out.target_volatile), [C, C | LEECH_SEED])
        self.assertEqual(self.ls(out.user_hp), [151, 151])
        self.assertEqual(self.ls(out.cost), [150, 150])
        self.assertFalse(np.asarray(out.failed).any())

    def test_curse_cost_can_faint_the_user_and_the_curse_stays(self):
        """The volatile is added before onHit (sim/battle-actions.ts:1295-1298, :1337-1340): a user at 100 HP pays 100
        and faints, the target stays cursed. maxhp 1: 0.5 clamps to 1."""
        out = self.rv.curse_use(self.t, self.mv('curse', 'curse'), **self.curse(
            2, user_hp=self.arr([100, 1]), user_max_hp=self.arr([301, 1])))
        self.assertEqual(self.ls(out.user_hp), [0, 0])
        self.assertEqual(self.ls(out.cost), [100, 1])
        self.assertEqual(self.ls(out.target_volatile), [self.C, self.C])

    def test_curse_failures_cost_nothing(self):
        """Already cursed: onTryHit returns false (data/moves.ts:3291-3293). Substitute: gen4 onModifyMove deletes the
        volatile and onHit (data/mods/gen4/moves.ts:277-280) and the Substitute fails the move. Neither pays HP."""
        C = self.C
        out = self.rv.curse_use(self.t, self.mv('curse', 'curse'), **self.curse(
            2, target_volatile=self.u32([C, 0]), target_substitute_hp=self.arr([0, 40])))
        self.assertEqual(self.ls(out.started), [False, False])
        self.assertEqual(self.ls(out.failed), [True, True])
        self.assertEqual(self.ls(out.user_hp), [301, 301])
        self.assertEqual(self.ls(out.target_volatile), [C, 0])

    def test_curse_non_ghost_and_inactive_lanes_do_nothing_here(self):
        """A non-Ghost user's Curse is the self-boost form (data/mods/gen4/moves.ts:272-276, effects.py's row): the
        module leaves it alone (ghost false). Other moves, non-executing lanes and a false `hit` lane do nothing."""
        out = self.rv.curse_use(self.t, self.mv('curse', 'tackle', 'curse', 'curse'), **self.curse(
            4, user_types=self.arr([[NORMAL, 0], [GHOST, 0], [GHOST, 0], [GHOST, 0]]),
            acts=self.tf(True, True, False, True), hit=self.tf(True, True, True, False)))
        self.assertEqual(self.ls(out.ghost), [False, False, False, True])
        self.assertFalse(np.asarray(out.started).any() or np.asarray(out.failed).any())
        self.assertEqual(self.ls(out.user_hp), [301] * 4)
        self.assertEqual(self.ls(out.target_volatile), [0] * 4)

    def test_curse_without_a_ghost_type_vocabulary(self):
        t = self.rv.from_metadata(metadata(MOVES, [x for x in TYPES if x != 'ghost']))
        out = self.rv.curse_use(t, self.mv('curse'), **self.curse(1, user_types=self.arr([[0, 0]])))
        self.assertFalse(bool(np.asarray(out.ghost)[0]))

    def test_curse_residual_amounts(self):
        """damage(baseMaxhp/4) at 10/8 (data/moves.ts:3303-3305, data/mods/gen4/moves.ts:283-286): 301 -> 75; capped
        at the HP; max HP 2 -> 1."""
        C = self.C
        out = self.rv.curse_residual(self.u32([C, C, C, self.N]), self.arr([301, 40, 2, 301]),
                                     self.arr([301, 301, 2, 301]), eligible=self.tf(True, True, True, True))
        self.assertEqual(self.ls(out.hp), [226, 0, 1, 301])
        self.assertEqual(self.ls(out.amount), [75, 40, 1, 0])

    # ------------------------------------------------------------------ Memento

    def memento(self, n, **kw):
        kw.setdefault('target_boosts', self.arr([[0] * 7] * n))
        kw.setdefault('drop_block', self.j.zeros((n, 7), bool))
        kw.setdefault('target_hp', self.arr([200] * n))
        kw.setdefault('target_substitute_hp', self.arr([0] * n))
        kw.setdefault('user_hp', self.arr([150] * n))
        kw.setdefault('hit', self.tf(*[True] * n))
        kw.setdefault('acts', self.tf(*[True] * n))
        return kw

    def test_memento_drops_and_faints(self):
        """atk -2, spa -2 (data/moves.ts:11639-11642), capped at -6, then selfdestruct ifHit (sim/battle-actions.ts:
        1346-1348). A target already at -6 in both still costs the user."""
        boosts = [[0] * 7, [-5, 1, -3, 0, 0, 0, 0], [-6, 0, -6, 0, 0, 0, 0]]
        out = self.rv.memento_use(self.t, self.mv('memento', 'memento', 'memento'),
                                  **self.memento(3, target_boosts=self.arr(boosts)))
        self.assertEqual(self.ls(out.target_boosts), [MEMENTO_ROW, [-6, 1, -5, 0, 0, 0, 0], [-6, 0, -6, 0, 0, 0, 0]])
        self.assertEqual(self.ls(out.user_hp), [0, 0, 0])
        self.assertEqual(self.ls(out.lands), [True, True, True])
        self.assertFalse(np.asarray(out.blocked).any())

    def test_memento_ability_and_mist_blocks_still_faint(self):
        """Clear Body (every stage) and Hyper Cutter (Attack only) delete the drop (effects.DROP_BLOCK); Mist deletes
        every negative foe boost (data/moves.ts:12093-12107). The user faints in every lane; only an ability block of a
        nonzero capped drop is reported (the -fail [from] ability reveal)."""
        clear_body, hyper_cutter, none = [True] * 7, [True] + [False] * 6, [False] * 7
        out = self.rv.memento_use(self.t, self.mv('memento', 'memento', 'memento'), **self.memento(
            3, drop_block=self.j.asarray([clear_body, hyper_cutter, none], bool), mist=self.tf(False, False, True)))
        self.assertEqual(self.ls(out.target_boosts), [[0] * 7, [0, 0, -2, 0, 0, 0, 0], [0] * 7])
        self.assertEqual(self.ls(out.user_hp), [0, 0, 0])
        self.assertEqual(self.ls(out.blocked), [True, True, False])

    def test_memento_substitute_protect_and_other_moves(self):
        """A Substitute fails the move, so the target is skipped and the user survives (sim/battle-actions.ts:1130,
        :1250-1251); a false `hit` (Protect) and other moves do nothing."""
        out = self.rv.memento_use(self.t, self.mv('memento', 'memento', 'charm', 'memento'), **self.memento(
            4, target_substitute_hp=self.arr([30, 0, 0, 0]), hit=self.tf(True, False, True, True),
            target_hp=self.arr([200, 200, 200, 0])))
        self.assertEqual(self.ls(out.lands), [False, False, False, False])
        self.assertEqual(self.ls(out.user_hp), [150] * 4)
        self.assertEqual(self.ls(out.target_boosts), [[0] * 7] * 4)

    # ------------------------------------------------------------------ clears and composition

    def test_clear_fainted_only_touches_this_groups_bits_of_fainted_holders(self):
        R, N, C = self.R, self.N, self.C
        out = self.rv.clear_fainted(self.u32([R | N | C | LEECH_SEED, R | N | C]), self.arr([0, 1]))
        self.assertEqual(self.ls(out), [LEECH_SEED, R | N | C])

    def test_three_turn_sequence(self):
        """A Ghost Curse (user 301 -> 151) and then a Nightmare on the same sleeping 301-HP foe: each residual takes
        75 (subOrder 7) then 75 (subOrder 8), so 301 -> 151 -> 1 -> 0 over three residuals."""
        cur = self.rv.curse_use(self.t, self.mv('curse'), **self.curse(1, user_hp=self.arr([301])))
        night = self.rv.nightmare_use(self.t, self.mv('nightmare'), target_volatile=cur.target_volatile,
                                      target_status=self.arr([SLP]), target_hp=self.arr([301]),
                                      target_substitute_hp=self.arr([0]), hit=self.tf(True), acts=self.tf(True))
        self.assertEqual(self.ls(night.volatile), [self.N | self.C])
        hp, seen = self.arr([301]), []
        for _ in range(3):
            hp = self.rv.nightmare_residual(night.volatile, hp, self.arr([301]), eligible=self.tf(True)).hp
            hp = self.rv.curse_residual(night.volatile, hp, self.arr([301]), eligible=self.tf(True)).hp
            seen.append(int(hp[0]))
        self.assertEqual(seen, [151, 1, 0])
        self.assertEqual(self.ls(cur.user_hp), [151])

    def test_jit_and_batched_shapes(self):
        import jax
        fn = jax.jit(lambda v, hp, top: self.rv.ingrain_residual(v, hp, top, eligible=self.j.ones(hp.shape, bool)))
        out = fn(self.u32([self.R, 0]), self.arr([100, 100]), self.arr([160, 160]))
        self.assertEqual(self.ls(out.hp), [110, 100])
        self.assertEqual(out.hp.shape, (2,))
        mem = jax.jit(lambda b, hp: self.rv.memento_use(
            self.t, self.mv('memento', 'memento'), target_boosts=b, drop_block=self.j.zeros((2, 7), bool),
            target_hp=self.arr([1, 1]), target_substitute_hp=self.arr([0, 0]), user_hp=hp, hit=self.tf(True, True),
            acts=self.tf(True, False)))(self.arr([[0] * 7] * 2), self.arr([90, 90]))
        self.assertEqual(self.ls(mem.user_hp), [0, 90])
        self.assertEqual(mem.target_boosts.shape, (2, 7))


if __name__ == '__main__':
    unittest.main()
