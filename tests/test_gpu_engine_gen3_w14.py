"""Gen 3 batch W14 (M09c wire): Charge, Mud Sport, Water Sport and Rage through the real step.

PROVISIONAL, written ahead from the authorship base A2 (3acb1b27c), refitted onto waves 1 and 2 at the wave-4
integration; nothing here was run by its author. Each mutation negative names the test that fails.

Engine changes under test (the module gpu_engine/power_markers.py is batch M09c-mod's, frozen, tested by its own module
tests, tests/test_gpu_engine_gen3_power_markers.py):
- gpu_engine/transition.py: MoveTable.power_markers (appended after W09's berries); Rage's BeforeMove clear at
  every move attempt (the Destiny Bond mask); the executed move for AfterMove (_w14_executed: a Sleep Talk call only when
  it executes, X3); the M09c factor heading the one BasePower chain (M09c.R3), hit 1 and each later W05 hit; the
  defender's Rage Hit per hit (first hit, Bonemerang's second, and each later hit of W05's loop); Rage's self volatile;
  the Charge / Sport effect site; Charge's AfterMove / MoveAborted removal (M09c.R1, R2); the faint block's clear of bits
  14-17 (M09c.R4); device public writes.
- gpu_engine/combat.py: base_power(..., marker_q=) chains the M09c factor before pinch and Thick Fat, rounded once.
- gpu_engine/baton.py: BATON_VOLATILE_COPY gains power_markers.BATON_COPY (X8 union).
- gpu_engine/device_set_posterior.py / engine_device_law.py: the EXISTING codes unmodelled:charge and
  unmodelled:mud/water-sport raised from the actual volatile masks (power_marker_refusals).
- src/pokezero/set_posterior_law.py: the mixed-run unreachable list drops both codes (identity regenerated).
- src/pokezero/set_posterior.py: a Baton Pass switch keeps the passed Charge / Sport refusal facts.
- gpu_engine/chance_consumers.py, phase_d_chance.py, conditional_law.py: power_markers joins the domain / kernel lists.
- gpu_engine/ported/m09c.json: charge, mudsport, watersport admitted (each Sport refused beside Baton Pass); rage not.
- gpu_engine/entry.py: unchanged by W14; entry.depart already zeroes the departing mask (bits 14-17 included).

M09c *Proof* (WIRE-RULINGS.md:55) -> tests:
- Charge into Electric and non-Electric attacks: PowerStepTests.test_charge_and_both_sports, ChargeLifecycleTests.
- into immobilization: ChargeLifecycleTests.test_immobilization_clears_it_by_move_aborted.
- into lost focus: ChargeLifecycleTests.test_lost_focus_clears_it (M09c.R1).
- Both Sports, on either side and on both sides: PowerStepTests.test_charge_and_both_sports, SportUseTests.
- Odd BP with Thick Fat and pinch: CombatChainTests, OddPowerStepTests.
- Switch and Baton Pass: BatonSwitchFaintTests.
- Rage into Substitute, KO, repeated hits, the +6 cap, the holder's next failed move attempt: RageSelfTests,
  RageHitTests, RageClearTests; the per-hit contract: PerHitContractTests (the helper) and
  tests/test_gpu_engine_gen3_int_wave4.py (through W05's hit loop).
- X3 (executed move) and X21 (switch-time Pursuit): ChargeLifecycleTests.test_sleep_talk_counts_only_an_executed_call,
  InterceptTests.

Harness: as tests/test_gpu_engine_gen3_w13.py (320-HP level-100 lanes, every stat 200, side 0 faster at Speed 301 uses
its slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll), with SpA 400 / SpD 100 on every mon so
that neighbouring base powers give different damage, no ability unless stated, and this batch's metadata.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w14.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, FIRE, WATER, ELECTRIC, GROUND, FIGHTING, GHOST, DARK = 1, 2, 3, 4, 9, 7, 14, 16

# Bits (g07_volatile_bits.md table 1.1): CHARGE 14, MUD_SPORT 15, WATER_SPORT 16, RAGE 17.
CHARGE, MUD, WATERSP, RAGE = 1 << 14, 1 << 15, 1 << 16, 1 << 17
ALL = CHARGE | MUD | WATERSP | RAGE
ROOTED, CURSED = 1 << 3, 1 << 19
SLP = 5

TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'charge', 'mudsport', 'watersport', 'rage',
                    'volt20', 'volt40', 'volt80', 'ember75', 'ember56', 'ember55', 'ember37', 'ember19', 'ember18',
                    'focuspunch', 'sleeptalk', 'pursuit', 'bonemerang', 'batonpass', 'growl', 'protect']
(STRUGGLE, SPLASH, TACKLE, CHARGE_MOVE, MUDSPORT, WATERSPORT, RAGE_MOVE, VOLT20, VOLT40, VOLT80, EMBER75, EMBER56,
 EMBER55, EMBER37, EMBER19, EMBER18, FOCUSPUNCH, SLEEPTALK, PURSUIT, BONEMERANG, BATONPASS, GROWL,
 PROTECT) = range(1, 24)
T_ABILITIES = ['_none', 'thickfat', 'blaze']
THICKFAT, BLAZE = 1, 2
T_ITEMS = ['_none']


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm09c.json').read_text(encoding='utf-8'))


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    special = lambda name, power, typ: row(name, power, typ, 'Special', True, dict(pm))
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', True, dict(pm, contact=1)),
            row('charge', 0, ELECTRIC, 'Status', True, {'snatch': 1, 'metronome': 1}, pp=20),    # data/moves.ts:2267-2276
            row('mudsport', 0, GROUND, 'Status', True, {'nonsky': 1, 'metronome': 1}, pp=15),    # gen5 :579-596
            row('watersport', 0, WATER, 'Status', True, {'nonsky': 1, 'metronome': 1}, pp=15),  # gen5 :967-984
            row('rage', 20, NORMAL, 'Physical', 100, dict(pm, contact=1, metronome=1), pp=20),   # data/moves.ts:14556-14565
            special('volt20', 20, ELECTRIC), special('volt40', 40, ELECTRIC), special('volt80', 80, ELECTRIC),
            special('ember75', 75, FIRE), special('ember56', 56, FIRE), special('ember55', 55, FIRE),
            special('ember37', 37, FIRE), special('ember19', 19, FIRE), special('ember18', 18, FIRE),
            row('focuspunch', 150, FIGHTING, 'Physical', True, dict(pm, contact=1), priority=-3, pp=20),
            row('sleeptalk', 0, NORMAL, 'Status', True, {}),
            row('pursuit', 40, DARK, 'Special', True, dict(pm, contact=1), pp=20),
            row('bonemerang', 50, GROUND, 'Physical', True, dict(pm)),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            row('growl', 0, NORMAL, 'Status', True, pm),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3)]
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=T_ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def bits(side, value, mon=0):
    return {'volatile': [((side, mon), value)]}


FOE = lambda move: {'moves': [((1, 0, 0), move)]}
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
ASLEEP = lambda side, counter=5: {'status': [((side, 0), SLP)], 'status_counter': [((side, 0), counter)]}
SUB = lambda side, hp: {'substitute_hp': [((side, 0), hp)]}
HP = lambda side, hp: {'hp': [((side, 0), hp)]}
ABILITY = lambda side, ability: {'ability': [((side, 0), ability)]}
SLOTS = lambda side, *moves: {'moves': [((side, 0, k), mv) for k, mv in enumerate(moves)]}


def has(volatile, bit):
    return ((np.asarray(volatile).astype(np.uint64) & bit) != 0).tolist()


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m09c.json (no JAX). Mutation negatives: 'admitting rage' and 'dropping the Baton Pass rule'."""

    def test_schema_members_conditionals(self):
        d = fragment_doc()
        self.assertEqual((d['schema'], d['batch']), ('pokezero.ported.fragment.v1', 'W14'))
        self.assertEqual({e['id']: e['source'] for e in d['moves']},
                         {'charge': 'data/moves.ts:2267', 'mudsport': 'data/mods/gen5/moves.ts:579',
                          'watersport': 'data/mods/gen5/moves.ts:967'})
        for e in d['moves']:
            self.assertEqual(e['test'], TEST)
        self.assertNotIn('rage', {e['id'] for e in d['moves']} | {c['id'] for c in d['conditional']}
                         | set(d['noop']['moves']))
        self.assertEqual({c['id']: c['invalid_with'] for c in d['conditional']},
                         {'mudsport': {'moves': ['batonpass']}, 'watersport': {'moves': ['batonpass']}})
        self.assertEqual((d['abilities'], d['items'], d['retires']), ([], [], []))

    def test_the_loader_accepts_the_union(self):
        from gpu_engine import ported
        listed = ported.load()
        self.assertTrue({'charge', 'mudsport', 'watersport', 'rage'} <= listed.moves)


class SourceTests(unittest.TestCase):
    """Layouts and wiring as source text (AST; no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.transition = ast.parse(cls.source)
        cls.state = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))

    @staticmethod
    def fields(tree, name):
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
        return [s.target.id for s in node.body if isinstance(s, ast.AnnAssign)]

    def test_move_table_field_appended_after_berries(self):
        """On origin/main, Rage / Leppa placed power_markers (41) and berries (42) after held_extra (40)."""
        names = self.fields(self.transition, 'MoveTable')
        self.assertEqual(names.count('power_markers'), 1)
        self.assertEqual((names.index('power_markers'), names.index('berries')), (41, 42))

    def test_no_state_leaf_and_no_chance_stream(self):
        """Wave plan v3.1 section 4, wave 4: W14 adds no BattleState leaf and no ChanceInputs stream. The layouts are W13's
        frozen ones plus the later batches' declared leaves (tests/test_gpu_engine_gen3_w13.py LATER_STATE_LEAVES: W05's
        multihit_draws, Wave 3's six leaves, W16's stockpile_layers); W14 adds none."""
        import test_gpu_engine_gen3_w13 as w13
        self.assertEqual(self.fields(self.state, 'BattleState'),
                         list(w13.PRE_W13_BATTLE_STATE) + list(w13.W13_STATE_LEAVES) + list(w13.LATER_STATE_LEAVES))
        self.assertEqual(w13.LATER_STATE_LEAVES, ('multihit_draws', 'future_counter', 'future_move', 'future_damage',
                                                  'future_source', 'delayed_accuracy_draws', 'active_move_actions',
                                                  'stockpile_layers', 'locked_move', 'locked_counter', 'locked_aux',
                                                  'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
                                                  'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws',
                                                  'nature', 'item_pick_draws'))
        self.assertEqual(self.fields(self.transition, 'ChanceInputs')[9:],
                         ['residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick'])

    def test_one_rounding_and_the_stand_alone_branch(self):
        """M09c.R3. Mutation negative 'apply_base_power beside the combat chain' fails here and in
        OddPowerStepTests / CombatChainTests. Two sites on W05: hit 1's BasePower event and each later hit's; each has the
        chained form and the stand-alone form only on the branch without the combat table."""
        self.assertEqual(self.source.count('marker_q=_w14_marker_q)'), 2)
        parts = self.source.split('power_markers.apply_base_power(')
        self.assertEqual(len(parts), 3)
        for before in parts[:-1]:
            branch = before.rindex('elif _w14_marker_q is not None:')
            self.assertGreater(branch, before.rindex('marker_q=_w14_marker_q)'))
            self.assertLess(before[branch:].count('\n'), 4)

    def test_executed_move_and_aborted_masks(self):
        """X3. Mutation negative 'clearing by the Sleep Talk selection' fails here and in
        ChargeLifecycleTests.test_sleep_talk_counts_only_an_executed_call."""
        self.assertIn('_w14_executed=jnp.where(sleep_usable & executes,called,caller_move)', self.source)
        self.assertIn('_w14_named=jnp.where(caller_acts,_w14_executed,caller_move)', self.source)
        self.assertIn('after_move=caller_acts,aborted=_w14_aborted', self.source)

    def test_the_faint_block_and_w13_line(self):
        """M09c.R4 / X8 union. Mutation negative 'faint block not clearing bits 14-17' fails here and in
        BatonSwitchFaintTests.test_faint_clears_all_four."""
        self.assertIn('work=work._replace(volatile=power_markers.clear_all(work.volatile,where=work.hp<=0))', self.source)
        self.assertIn('~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR)', self.source)

    def test_the_intercept_does_not_touch_the_markers(self):
        """X21: the switch-time Pursuit is useMove only; pursuit.py runs no AfterMove / BeforeMove marker hook."""
        self.assertNotIn('power_markers', (ROOT / 'gpu_engine' / 'pursuit.py').read_text(encoding='utf-8'))

    def test_planner_module_lists(self):
        for name, attr in (('chance_consumers', 'DOMAIN_MODULES'), ('phase_d_chance', 'DOMAIN_MODULES'),
                           ('conditional_law', 'KERNEL_MODULES')):
            tree = ast.parse((ROOT / 'gpu_engine' / (name + '.py')).read_text(encoding='utf-8'))
            node = next(n for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == attr for t in n.targets))
            modules = node.value.args[0].func.value.value.split()
            self.assertIn('power_markers', modules, name)
            self.assertEqual(modules, sorted(modules), name)


class ModuleLiteralTests(unittest.TestCase):
    def test_constants_and_the_baton_union(self):
        from gpu_engine import baton, power_markers as pm
        from gpu_engine.state import LEECH_SEED, TRUANT
        self.assertEqual((pm.CHARGE, pm.MUD_SPORT, pm.WATER_SPORT, pm.RAGE), (CHARGE, MUD, WATERSP, RAGE))
        self.assertEqual((pm.CHARGE_Q, pm.SPORT_Q), (8192, 2048))      # data/moves.ts:2296; gen4 :975, :1504
        # X8: this group's bits added, every earlier group's still copied (W13: ROOTED, CURSED; existing LEECH_SEED, TRUANT).
        self.assertEqual(baton.BATON_VOLATILE_COPY, LEECH_SEED | TRUANT | ROOTED | CURSED | ALL)
        self.assertEqual(baton.BATON_VOLATILE_COPY & ALL, ALL)    # mutation negative 'Baton dropping the Sports'


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CombatChainTests(unittest.TestCase):
    """combat.base_power with marker_q (M09c.R3): one chain, one rounding. The hand arithmetic, with mechanics.modify's
    round-half-down: 75 x (2048 * 2048 -> 1024) = 76800 -> 18 r 3072 -> 19; the two-rounding mutation is
    modify(75, 2048) = 37 (r 2048, down), then modify(37, 2048) = 18 (r 2048, down). Blaze in a pinch with a Sport:
    2048 * 6144 -> 3072, 75 x 3072 = 230400 -> 56 r 1024 -> 56; the mutation 37 then modify(37, 6144) = 55 (r 2048)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import combat, power_markers, transition
        cls.combat, cls.pm = combat, power_markers
        cls.table = transition.tables_from_metadata(transition_metadata()).combat

    def bp(self, power, typ, *, defender=0, attacker=0, hp=320, marker_q=None):
        import jax.numpy as j
        return int(np.asarray(self.combat.base_power(self.table, j.asarray([defender]), j.asarray([typ]), j.asarray([power]),
            attacker_ability=j.asarray([attacker]), hp=j.asarray([hp]), max_hp=j.asarray([320]),
            marker_q=None if marker_q is None else j.asarray([marker_q])))[0])

    def test_marker_none_and_identity_change_nothing(self):
        for power in (1, 19, 37, 69, 75, 150):
            for defender in (0, THICKFAT):
                for attacker, hp in ((0, 320), (BLAZE, 100), (BLAZE, 320)):
                    for typ in (FIRE, ELECTRIC, NORMAL):
                        with self.subTest(power=power, defender=defender, attacker=attacker, hp=hp, typ=typ):
                            plain = self.bp(power, typ, defender=defender, attacker=attacker, hp=hp)
                            self.assertEqual(self.bp(power, typ, defender=defender, attacker=attacker, hp=hp,
                                                     marker_q=4096), plain)

    def test_single_rounding_with_thick_fat_and_pinch(self):
        self.assertEqual(self.bp(75, FIRE, defender=THICKFAT, marker_q=2048), 19)
        self.assertEqual(self.bp(int(np.asarray(self.pm.apply_base_power(75, 2048))), FIRE, defender=THICKFAT), 18)
        self.assertEqual(self.bp(75, FIRE, attacker=BLAZE, hp=100, marker_q=2048), 56)
        self.assertEqual(self.bp(int(np.asarray(self.pm.apply_base_power(75, 2048))), FIRE, attacker=BLAZE, hp=100), 55)
        self.assertEqual(self.bp(75, ELECTRIC, marker_q=8192), 150)


class StepHarness:
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=1414)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[..., 3].set(400).at[..., 4].set(100)
                .at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            ability=j.zeros_like(s.ability), base_ability=j.zeros_like(s.base_ability),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        d[:, 0, 6] = np.broadcast_to(np.asarray(accuracy, np.int32), (n,))
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15;e[:, :, 1] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.zeros((n, 8), j.int32))

    def play(self, s, chance=None, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table, self.chance(n) if chance is None else chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    def dealt(self, s, side=1):
        return (320 - self.at(s, 'hp', side)).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(StepHarness, unittest.TestCase):
    def test_rows(self):
        pmt = self.table.power_markers
        self.assertIsNotNone(pmt)
        self.assertEqual(np.asarray(pmt.sets).tolist(),
                         [{'charge': CHARGE, 'mudsport': MUD, 'watersport': WATERSP}.get(m, 0) for m in TRANSITION_MOVES])
        self.assertEqual(np.asarray(pmt.rage).tolist(), [m == 'rage' for m in TRANSITION_MOVES])
        self.assertEqual((int(pmt.electric_type), int(pmt.fire_type)), (ELECTRIC, FIRE))
        self.assertIsNone(self.t.MoveTable._field_defaults['power_markers'])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PowerStepTests(StepHarness, unittest.TestCase):
    def test_charge_and_both_sports(self):
        """Damage to side 1 (Normal, SpD 100) from side 0's special move (SpA 400), compared with the plain move of the
        expected effective power. Lanes: 0 Charge + 40 Electric (= 80); 2 Mud Sport on the attacker, 3 on the foe (80 ->
        40); 4 on both (-> 20); 7 Water Sport on the foe, Fire 75 (-> 37); 9 Mud Sport does not touch Fire; 11 Charge
        does not touch Tackle; 13 Water Sport does not touch Electric; 14 Charge + Mud Sport, Electric 40 (8192 x 2048 ->
        4096: 40). Mutation negatives 'Sport read on the attacker only' (lane 3) and 'Charge on every type' (lane 11)."""
        lanes = [(VOLT40, bits(0, CHARGE)), (VOLT80, {}), (VOLT80, bits(0, MUD)), (VOLT80, bits(1, MUD)),
                 (VOLT80, merge(bits(0, MUD), bits(1, MUD))), (VOLT40, {}), (VOLT20, {}),
                 (EMBER75, bits(1, WATERSP)), (EMBER37, {}), (EMBER75, bits(1, MUD)), (EMBER75, {}),
                 (TACKLE, bits(0, CHARGE)), (TACKLE, {}), (VOLT80, merge(bits(0, WATERSP), bits(1, WATERSP))),
                 (VOLT40, merge(bits(0, CHARGE), bits(1, MUD)))]
        s = self.play(self.build(lanes))
        d = self.dealt(s)
        self.assertEqual(len(set((d[1], d[5], d[6]))), 3, d)      # the baselines are distinguishable
        self.assertEqual((d[0], d[2], d[3], d[4]), (d[1], d[5], d[5], d[6]))
        self.assertEqual((d[7], d[9], d[11], d[13], d[14]), (d[8], d[10], d[12], d[1], d[5]))
        # Charge's AfterMove removal (any move but Charge); the Sports stay.
        self.assertEqual(has(self.at(s, 'volatile', 0), CHARGE), [False] * len(lanes))
        self.assertEqual(has(self.at(s, 'volatile', 0), MUD)[2], True)
        self.assertEqual(has(self.at(s, 'volatile', 1), MUD)[3:5], [True, True])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OddPowerStepTests(StepHarness, unittest.TestCase):
    def test_thick_fat_and_pinch_round_once(self):
        """Fire 75 + Water Sport on the foe: 0 against Thick Fat equals plain power 19 (one rounding; two would give 18);
        2 Blaze at 100/320 HP equals plain 56 (two roundings: 55). Lanes 1, 3, 4, 5 are the plain baselines 19, 56, 18,
        55, and the pairs differ, so the mutation 'separate apply_base_power' is visible in damage."""
        lanes = [(EMBER75, merge(bits(1, WATERSP), ABILITY(1, THICKFAT))), (EMBER19, {}),
                 (EMBER75, merge(bits(1, WATERSP), ABILITY(0, BLAZE), HP(0, 100))), (EMBER56, {}), (EMBER18, {}),
                 (EMBER55, {})]
        d = self.dealt(self.play(self.build(lanes)))
        self.assertNotEqual(d[1], d[4]);self.assertNotEqual(d[3], d[5])
        self.assertEqual((d[0], d[2]), (d[1], d[3]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChargeLifecycleTests(StepHarness, unittest.TestCase):
    def test_use_restart_and_its_own_after_move(self):
        """0 Charge: CHARGE set, kept through its own AfterMove (move id 'charge' is exempt). 1 Charge already up: onRestart,
        kept. Both pay PP."""
        s = self.play(self.build([(CHARGE_MOVE, {}), (CHARGE_MOVE, bits(0, CHARGE))]))
        self.assertEqual(has(self.at(s, 'volatile', 0), CHARGE), [True, True])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9, 9])

    def test_charge_then_electric_over_two_turns(self):
        """Turn 1 Charge (lane 0) or Splash (lane 1); turn 2 slot 1: Electric 40 (lane 0) equals Electric 80 (lane 1); the
        charge is gone after turn 2."""
        lanes = [(CHARGE_MOVE, SLOTS(0, CHARGE_MOVE, VOLT40)), (SPLASH, SLOTS(0, SPLASH, VOLT80))]
        one = self.play(self.build(lanes))
        self.assertEqual(has(self.at(one, 'volatile', 0), CHARGE), [True, False])
        two = self.play(one, actions=[[1, 0], [1, 0]])
        self.assertEqual(self.dealt(two)[0], self.dealt(two)[1])
        self.assertEqual(has(self.at(two, 'volatile', 0), CHARGE), [False, False])

    def test_immobilization_clears_it_by_move_aborted(self):
        """CHARGE on a sleeper (counter 3): 0 its chosen Electric move is stopped at BeforeMove -> MoveAborted removes it;
        1 its chosen Charge is stopped -> MoveAborted names 'charge', kept (data/mods/gen8/moves.ts:63-67)."""
        lanes = [(VOLT40, merge(bits(0, CHARGE), ASLEEP(0, 3))), (CHARGE_MOVE, merge(bits(0, CHARGE), ASLEEP(0, 3)))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.dealt(s), [0, 0])
        self.assertEqual(has(self.at(s, 'volatile', 0), CHARGE), [False, True])

    def test_lost_focus_clears_it(self):
        """M09c.R1: Focus Punch (priority -3) with CHARGE. 0 the faster foe's Tackle hits first: focus lost, the move fails
        at onTry inside useMove, AfterMove still runs and removes CHARGE (no damage dealt). 1 the foe Splashes: Focus Punch
        hits and AfterMove removes CHARGE too. Mutation negative 'lost focus treated as a BeforeMove stop' keeps lane 0."""
        lanes = [(FOCUSPUNCH, merge(bits(0, CHARGE), FOE(TACKLE), FASTER_FOE)), (FOCUSPUNCH, merge(bits(0, CHARGE), FASTER_FOE))]
        s = self.play(self.build(lanes))
        self.assertEqual(self.dealt(s)[0], 0);self.assertGreater(self.dealt(s)[1], 0)
        self.assertEqual(has(self.at(s, 'volatile', 0), CHARGE), [False, False])

    def test_sleep_talk_counts_only_an_executed_call(self):
        """X3 / M09c.R2: moves [Sleep Talk, Charge x3], CHARGE up. 0 asleep (counter 5): Sleep Talk executes Charge, the
        executed move is 'charge', kept. 1 awake: Sleep Talk fails (its selection Charge never executes), the executed move
        is Sleep Talk, removed. Mutation negative 'clearing by the selected candidate' keeps lane 1."""
        slots = SLOTS(0, SLEEPTALK, CHARGE_MOVE, CHARGE_MOVE, CHARGE_MOVE)
        lanes = [(SLEEPTALK, merge(slots, bits(0, CHARGE), ASLEEP(0))), (SLEEPTALK, merge(slots, bits(0, CHARGE)))]
        s = self.play(self.build(lanes))
        self.assertEqual(has(self.at(s, 'volatile', 0), CHARGE), [True, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class InterceptTests(StepHarness, unittest.TestCase):
    def test_switch_time_pursuit_keeps_charge_and_rage(self):
        """X21: 0 side 1 switches out (action 4) and side 0's Pursuit intercepts it: useMove only, so neither Rage's
        BeforeMove nor Charge's AfterMove runs; CHARGE and RAGE stay. 1 control, no switch: an ordinary Pursuit runMove
        removes both (RAGE at BeforeMove; Rage re-sets only on a Rage hit). Mutation negative 'clearing at the intercept'."""
        held = merge(SLOTS(0, PURSUIT), bits(0, CHARGE | RAGE))
        s = self.play(self.build([(PURSUIT, held), (PURSUIT, held)]), actions=[[0, 4], [0, 0]])
        self.assertLess(int(np.asarray(s.hp)[0, 1, 0]), 320)                  # the outgoing mon was hit
        self.assertEqual(np.asarray(s.active)[:, 1].tolist(), [1, 0])
        v = self.at(s, 'volatile', 0)
        self.assertEqual(has(v, CHARGE), [True, False]);self.assertEqual(has(v, RAGE), [True, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SportUseTests(StepHarness, unittest.TestCase):
    def test_use_and_duplicate(self):
        """0 Mud Sport: MUD_SPORT on the user. 1 again while up: fails, kept. 2 Water Sport. 3 again: fails. A Ground Status
        move into a foe needs no immunity check (target 'all'). PP paid in every lane."""
        lanes = [(MUDSPORT, {}), (MUDSPORT, bits(0, MUD)), (WATERSPORT, {}), (WATERSPORT, bits(0, WATERSP))]
        s = self.play(self.build(lanes))
        v = self.at(s, 'volatile', 0)
        self.assertEqual(has(v, MUD), [True, True, False, False]);self.assertEqual(has(v, WATERSP), [False, False, True, True])
        self.assertEqual(has(self.at(s, 'volatile', 1), MUD | WATERSP), [False] * 4)
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * 4)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageSelfTests(StepHarness, unittest.TestCase):
    def test_rage_sets_unless_the_hit_never_landed(self):
        """Side 0 uses Rage. 0 plain: RAGE. 1 into an 80-HP Substitute: RAGE (target not false). 2 a KO (foe at 1 HP): RAGE.
        3 a Ghost foe: immune, none. 4 the foe's Protect: none. 5 a miss (foe evasion +6, draw 99): none."""
        lanes = [(RAGE_MOVE, {}), (RAGE_MOVE, SUB(1, 80)), (RAGE_MOVE, HP(1, 1)),
                 (RAGE_MOVE, {'types': [((1, 0, 0), GHOST)]}), (RAGE_MOVE, FOE(PROTECT)),
                 (RAGE_MOVE, {'boosts': [((1, 0, 6), 6)]})]
        s = self.play(self.build(lanes), self.chance(len(lanes), accuracy=[0, 0, 0, 0, 0, 99]))
        self.assertEqual(has(self.at(s, 'volatile', 0), RAGE), [True, True, True, False, False, False])
        self.assertLess(int(self.at(s, 'substitute_hp', 1)[1]), 80)
        self.assertEqual(int(self.at(s, 'hp', 1)[2]), 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageHitTests(StepHarness, unittest.TestCase):
    def test_hits_raise_attack(self):
        """Side 0 (faster) uses Rage, then side 1 moves. 0 Tackle: +1. 1 Growl (Status): no rise, Growl's own -1. 2
        Bonemerang: +2 (one per hit). 3 at +6: stays +6. 4 behind side 0's 80-HP Substitute: no rise. 5 side 0 at 1 HP: the
        Tackle KOs it, no rise, and the faint clears RAGE. 6 control, side 0 Tackles: no RAGE, no rise."""
        lanes = [(RAGE_MOVE, FOE(TACKLE)), (RAGE_MOVE, FOE(GROWL)), (RAGE_MOVE, FOE(BONEMERANG)),
                 (RAGE_MOVE, merge(FOE(TACKLE), {'boosts': [((0, 0, 0), 6)]})), (RAGE_MOVE, merge(FOE(TACKLE), SUB(0, 80))),
                 (RAGE_MOVE, merge(FOE(TACKLE), HP(0, 1))), (TACKLE, FOE(TACKLE))]
        s = self.play(self.build(lanes))
        atk = np.asarray(s.boosts)[:, 0, 0, 0].tolist()
        self.assertEqual(atk[:5] + atk[6:], [1, -1, 2, 6, 0, 0])
        self.assertEqual(int(self.at(s, 'hp', 0)[5]), 0)
        self.assertEqual(has(self.at(s, 'volatile', 0), RAGE), [True] * 5 + [False, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PerHitContractTests(unittest.TestCase):
    """The per-hit contract W05's hit loop calls (the helper alone; the step-level proof through the loop is
    tests/test_gpu_engine_gen3_int_wave4.py): rage_hit once per hit raises once per hit reaching the holder, a
    Substitute-absorbed hit raises nothing, a hit after which the holder is at 0 HP raises nothing while earlier hits keep
    their rise, and +6 caps. Mutation negative 'one rage_hit per move instead of per hit' fails test_five_hits."""

    def run_hits(self, hits, hp_after, start=0, volatile=RAGE):
        import jax.numpy as j
        from gpu_engine import power_markers as pm
        stage = j.asarray([start], j.int32)
        for landed, hp in zip(hits, hp_after):
            stage = pm.rage_hit(j.asarray([volatile], j.uint32), stage, hit=j.asarray([landed]),
                                holder_hp=j.asarray([hp])).atk_stage
        return int(np.asarray(stage)[0])

    def test_five_hits(self):
        self.assertEqual(self.run_hits([True] * 5, [300, 280, 260, 240, 220]), 5)

    def test_substitute_ko_and_cap(self):
        self.assertEqual(self.run_hits([True, False, True], [300, 300, 280]), 2)     # hit 2 into a Substitute
        self.assertEqual(self.run_hits([True, True, True], [200, 100, 0]), 2)        # the third hit KOs the holder
        self.assertEqual(self.run_hits([True] * 4, [300] * 4, start=4), 6)
        self.assertEqual(self.run_hits([True] * 3, [300] * 3, volatile=0), 0)        # no RAGE, no rise

    def test_marker_factor_is_fixed_for_the_move(self):
        """The factor W05's per-hit base_power receives is the move's (type and both actives' bits fixed for the move):
        Charge x Sport on Electric is one Q12 product applied per hit to that hit's own power, one rounding each."""
        import jax.numpy as j
        from gpu_engine import power_markers as pm, transition
        table = transition.tables_from_metadata(transition_metadata()).power_markers
        q = pm.base_power_q(table, j.asarray([ELECTRIC]), attacker_volatile=j.asarray([CHARGE], j.uint32),
                            foe_volatile=j.asarray([MUD], j.uint32), foe_hp=j.asarray([320]))
        self.assertEqual(int(np.asarray(q)[0]), 4096)
        for power in (10, 20, 30):
            self.assertEqual(np.asarray(pm.apply_base_power(power, q)).tolist(), [power])   # q is [B] = [1]


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageClearTests(StepHarness, unittest.TestCase):
    def test_the_next_move_attempt_clears_it(self):
        """RAGE authored on side 0. 0 asleep (counter 3, its Rage stopped): BeforeMove still removed RAGE first, so the
        foe's later Tackle raises nothing. 1 the foe is faster: its Tackle lands before side 0's attempt (+1), then side 0's
        Splash attempt removes RAGE. 2 side 0 faster Splashes first: removed, then the Tackle raises nothing. Mutation
        negative 'Rage cleared only on an executed move' fails lane 0."""
        lanes = [(RAGE_MOVE, merge(bits(0, RAGE), ASLEEP(0, 3), FOE(TACKLE))),
                 (SPLASH, merge(bits(0, RAGE), FOE(TACKLE), FASTER_FOE)), (SPLASH, merge(bits(0, RAGE), FOE(TACKLE)))]
        s = self.play(self.build(lanes))
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 0].tolist(), [0, 1, 0])
        self.assertEqual(has(self.at(s, 'volatile', 0), RAGE), [False] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BatonSwitchFaintTests(StepHarness, unittest.TestCase):
    def test_copy_to_recipient_masks(self):
        import jax.numpy as j
        from gpu_engine import baton
        s = self.build([(SPLASH, bits(0, ALL | ROOTED | CURSED))])
        out = baton.copy_to_recipient(s, 0, j.asarray([1]), eligible=j.asarray([True]))
        self.assertEqual(int(np.asarray(out.volatile)[0, 0, 1]) & (ALL | ROOTED | CURSED), ALL | ROOTED | CURSED)

    def test_a_real_pass_carries_the_sports_only(self):
        """All four on the passer: Baton Pass's BeforeMove removes RAGE and its AfterMove CHARGE before the switch, so the
        recipient receives MUD_SPORT | WATER_SPORT; departure zeroes the passer."""
        paused = self.play(self.build([(BATONPASS, bits(0, ALL))]))
        self.assertTrue(bool(np.asarray(paused.pending_residual)[0]))
        resumed = self.play(paused, actions=[[4, 0]])
        self.assertEqual(int(np.asarray(resumed.active)[0, 0]), 1)
        self.assertEqual(int(np.asarray(resumed.volatile)[0, 0, 1]) & ALL, MUD | WATERSP)
        self.assertEqual(int(np.asarray(resumed.volatile)[0, 0, 0]), 0)

    def test_a_switch_clears_all_four(self):
        s = self.play(self.build([(SPLASH, bits(1, ALL))]), actions=[[0, 4]])
        self.assertEqual(int(np.asarray(s.volatile)[0, 1, 0]) & ALL, 0)
        self.assertEqual(int(np.asarray(s.volatile)[0, 1, 1]) & ALL, 0)

    def test_faint_clears_all_four(self):
        """0 side 1 holds all four and is KO'd before it moves: the faint clears them. 1 control survives: its own Splash
        attempt removes RAGE (BeforeMove) and CHARGE (AfterMove); both Sports stay."""
        s = self.play(self.build([(TACKLE, merge(bits(1, ALL), HP(1, 1))), (SPLASH, bits(1, ALL))]))
        self.assertEqual(self.at(s, 'hp', 1).tolist()[0], 0)
        v = self.at(s, 'volatile', 1).astype(np.uint64)
        self.assertEqual((int(v[0]) & ALL, int(v[1]) & ALL), (0, MUD | WATERSP))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceRefusalTests(StepHarness, unittest.TestCase):
    """device_set_posterior.power_marker_refusals from the actual masks (existing codes only): the attacker's Charge, either
    active's Sport; the defender's Charge refuses nothing."""

    def test_bits(self):
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        lanes = [(SPLASH, bits(0, CHARGE)), (SPLASH, bits(1, CHARGE)), (SPLASH, bits(0, MUD)), (SPLASH, bits(1, WATERSP)),
                 (SPLASH, bits(0, RAGE)), (SPLASH, bits(0, CHARGE | WATERSP)), (SPLASH, {})]
        s = self.build(lanes)
        r = j.arange(len(lanes));side = j.zeros(len(lanes), j.int32)
        got = np.asarray(dsp.power_marker_refusals(s, r, side, 1 - side)).tolist()
        c, w = dsp.bit('unmodelled:charge'), dsp.bit('unmodelled:mud/water-sport')
        self.assertEqual(got, [c, 0, w, w, 0, c | w, 0])
        self.assertLess(dsp.CODE['unmodelled:charge'], dsp.CODE['unmodelled:mud/water-sport'])
        self.assertLess(dsp.CODE['unmodelled:mud/water-sport'], dsp.CODE['unvalidated:screen'])


class MixedRunLawTests(unittest.TestCase):
    """src/pokezero/set_posterior_law.py (no JAX): the historical declaration is untouched; the mixed-run list now drops
    the screen and both power-marker codes; its identity is regenerated (differs from W04's mixed-run identity)."""

    @staticmethod
    def document_sha(LAW, law, unreachable):
        import hashlib
        document = dict(spec=LAW.LAW_SPEC, law=law, q=LAW.Q, log_q=LAW.LOG_Q[1:], floor=LAW.FLOOR, refusals=LAW.REFUSALS,
                        unreachable=sorted(unreachable), hard_rules=LAW.HARD_RULES, h6=LAW.H6_RULES if law == 3 else (),
                        soft_rules=LAW.SOFT_RULES if law == 3 else (), engine_gap_items=sorted(LAW.ENGINE_GAP_ITEMS),
                        engine_gap_abilities=sorted(LAW.ENGINE_GAP_ABILITIES), engine_gap_item_types=LAW.ENGINE_GAP_ITEM_TYPES,
                        prior_sha256='p' * 64, source_binding='s')
        return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def test_lists_and_identity(self):
        from pokezero import set_posterior_law as LAW
        codes = {'unvalidated:screen', 'unmodelled:charge', 'unmodelled:mud/water-sport'}
        self.assertEqual(LAW.UNREACHABLE_REFUSALS, frozenset({'ohko'}) | codes)
        self.assertEqual(LAW.MIXED_RUN_UNREACHABLE_REFUSALS, frozenset({'ohko'}))
        self.assertTrue(codes <= set(LAW.PRECONDITION_REFUSALS))
        for law in LAW.LAWS:
            with self.subTest(law=law):
                mixed = LAW.law_sha256(law=law, prior_sha256='p' * 64, source_binding='s', mixed_run=True)
                self.assertEqual(mixed, self.document_sha(LAW, law, {'ohko'}))
                self.assertNotEqual(mixed, self.document_sha(LAW, law, LAW.UNREACHABLE_REFUSALS - {'unvalidated:screen'}))
                self.assertEqual(LAW.law_sha256(law=law, prior_sha256='p' * 64, source_binding='s'),
                                 self.document_sha(LAW, law, LAW.UNREACHABLE_REFUSALS))


class HostBatonSourceTests(unittest.TestCase):
    """src/pokezero/set_posterior.py as source (no JAX). PENDING: a protocol-level host test of a Baton-passed Sport
    (the depthn fixture's harness) is owed."""

    def test_the_baton_switch_keeps_only_the_marker_facts(self):
        from pokezero import set_posterior as sp
        self.assertEqual(sp.BATON_KEPT_EFFECTS, frozenset({'mudsport', 'watersport', 'charge'}))
        source = (ROOT / 'src' / 'pokezero' / 'set_posterior.py').read_text(encoding='utf-8')
        self.assertIn("effects[side] = effects[side] & BATON_KEPT_EFFECTS if kind == 'switch' and baton[side] else set()",
                      source)
        self.assertIn("baton[mover] = move == 'batonpass'", source)


if __name__ == '__main__':
    unittest.main()
