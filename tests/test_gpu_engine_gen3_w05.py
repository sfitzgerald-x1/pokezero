"""Gen 3 batch W05 (M01 multi-hit wire): Arm Thrust, Barrage, Bone Rush, Bullet Seed, Comet Punch, Double Slap, Fury
Attack, Fury Swipes, Icicle Spear, Pin Missile, Rock Blast, Spike Cannon, Triple Kick and Twineedle through the real step,
with Double Kick's per-hit contact and Bonemerang's unchanged second hit.

Engine changes under test (the module gpu_engine/multihit.py is batch M01-mod's, frozen, tested in
tests/test_gpu_engine_gen3_multihit.py):
- gpu_engine/transition.py: MoveTable.multihit / held_extra (positions 39 and 40, after random_power at 38, default None);
  ChanceInputs.multihit [B,2,20] (position 10, after residual_ties at 9; salt 2645751), resumed from and saved to
  BattleState.multihit_draws (position 83, W05's last field, after residual_tie_draws at 82) like random_power_draws; the
  W05 hit loop (hits 2-5) after the Bonemerang block, with per-hit secondary (Twineedle), DamagingHit (contact
  abilities, Color Change) and Update (`_w05_update`); the post-move secondaries.apply / apply_contact /
  apply_color_change exclude W05 lanes;
- gpu_engine/damage_moves.py: `hits` is the multihit count (2 / 3 fixed, -1 = [2,5]), Bonemerang and Double Kick 2;
- gpu_engine/finite_law.py, gpu_engine/chance_consumers.py and gpu_engine/phase_d_chance.py (wave-2 integration on K,
  VERDICT-W05-DESIGN Q2): the forty multihit.{seat}.{column} coordinates are REGISTERED after the eight residual_ties.*
  coordinates and a seat whose closed selected set holds a W05 row declares its reachable readers (no whole-seat
  refusal; MULTIHIT_COORDINATE_UNDECLARED is retired); a mis-registered layout refuses as MULTIHIT_COORDINATE_LAYOUT, an
  over-cap root as CHANCE_CARDINALITY_CAP; the CONTACT_MULTIHIT table refusal is amended, not deleted;
  gpu_engine/ordinary_law.py: an active multihit axis refuses the native ordinary step (ORDINARY_NATIVE_MULTIHIT_CONSUMER);
- gpu_engine/conditional_law.py: SAVED_MULTIHIT_QUEUED_MEMBER; gpu_engine/future_state.py: the multihit_draws policy and
  MULTIHIT_DRAWS_UNREPRESENTED; gpu_engine/fidelity.py and gpu_engine/v2e_regress.py: the sampler mirrors.

Simulator (Showdown 24c80eef, Gen 3 view; data/mods/gen3/scripts.ts:412-476 tryMoveHit):
- hit count sample([2, 2, 2, 3, 3, 3, 4, 5]) :419-420, fixed count :425; loop guard `i < hits && target.hp && pokemon.hp`
  and the sleep break :431-432; Triple Kick's per-hit accuracy :436-462; eachEvent('Update') after each hit :472.
- Members (data/moves.ts): Arm Thrust :542-555 (15, Fighting, accuracy 100, contact); Barrage :1059-1073 (15, Normal,
  85); Bone Rush :1677-1692 (25, Ground; accuracy 80 by data/mods/gen4/moves.ts:156-159); Bullet Seed :2007-2022 (25;
  basePower 10 by gen4 :164-167; Grass); Comet Punch :2668-2683 (18, Normal, 85, contact); Double Kick :3936-3950 (30,
  Fighting, 100, contact, multihit 2); Double Slap :3976-3990 (15, Normal, 85, contact); Fury Attack :6297-6310 (15,
  Normal, 85, contact); Fury Swipes :6344-6358 (18, Normal, 80, contact); Icicle Spear :9459-9474 (25; basePower 10 by
  gen4 :683-686; Ice); Pin Missile :13377-13392 (25, 95; accuracy 85 / basePower 14 by data/mods/gen5/moves.ts:613-617;
  Bug); Rock Blast :15193-15208 (25, Rock; accuracy 80 by gen4 :1170-1173); Spike Cannon :17491-17506 (20, Normal, 100);
  Triple Kick :20044-20060 (basePowerCallback 10 * move.hit, multihit 3, multiaccuracy, accuracy 90, contact);
  Twineedle :20142-20158 (25, Bug, 100, multihit 2, secondary {chance 20, status psn}); Bonemerang :1661-1676 (50,
  Ground, 90, multihit 2, no contact). The gen4 / gen5 override lines are as cited in gpu_engine/multihit.py's docstring.
- Gen 3 damage (as tests/test_gpu_engine_gen3_w03_public.py states it): tr(tr(tr(2L/5+2) * BP * A / D) / 50) + 2, STAB
  x1.5, effectiveness, roll 100 here. At L100 and A = D = 200: Arm Thrust (no STAB, 2x on Normal) 28 per hit, 14 on a
  Fighting target; Triple Kick 20 / 36 / 54; Twineedle 23; Barrage (STAB) 21; Bonemerang 44.

Harness: the W03 step harness (tests/test_gpu_engine_gen3_w03.py StepHarness.build: 320-HP level-100 lanes, every stat
200, side 0 faster at Speed 301, Normal types; side 0 uses its slot-0 move, side 1 Splash unless stated) over this file's
own metadata. The per-hit Update and Twineedle's draw predicate are observed by recorders around transition._w05_update
and multihit.secondary_event (jax.debug.callback; production code unchanged), active for each class's lifetime and
traced into that class's own jitted step.

W05 amendment (input VERDICT-W05): F1 the per-hit Update now runs the existing infatuation Update (Cute Charm x Mental
Herb, MentalHerbBetweenHitsTests); Twineedle's row is secondary.EFFECTS['twineedle'] (TwineedleRowTests); controls the
verdict listed (PinchBerryResidualTests, MidLoopStatusModifierTests, LaterHitAndCounterTests, PressureTests,
RepeatedSuspensionColumnTests). F2 (Rough Skin's HP line) and the public controls are in the _public file. The end-of-turn
poison tick (PSN_TICK) is now included where a target ends poisoned (TwineedleTests' original HP literal omitted it).

Wave-2 integration on K (VERDICT-W05-DESIGN ruling 4(d)): ColorChangeRebaseTests witnesses, per hit, that the type a
Color Change gives on hit 1 is the type hit 2's damage reads (against the stale-type counterfactual, with controlled
rolls), with a no-trigger control and the observer-visible type line.

Planner tests (PlannerTests, SuspensionPlannerTests.test_plan_for_suspension_refuses_a_queued_member) go through the real
plan_for_state / plan_for_suspension and return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT / CONDITIONAL_PLAN_REFUSED
until the pin step refreshes the planners' source and domain pins for this batch's edits. (The suspension test checks the
named refusal with the source gate stubbed, and accepts the wrapped refusal through the real gate only when it carries
that gate's own drift message.)
"""
import ast
from fractions import Fraction
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03 as w03  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TYPES = w03.TYPES
NORMAL, FIRE, WATER, ELECTRIC, GRASS, ICE, FIGHTING, POISON, GROUND = 1, 2, 3, 4, 5, 6, 7, 8, 9
BUG, ROCK, GHOST = 12, 13, 14

W05_MOVES = ('armthrust', 'barrage', 'bonerush', 'bulletseed', 'cometpunch', 'doubleslap', 'furyattack', 'furyswipes',
             'iciclespear', 'pinmissile', 'rockblast', 'spikecannon', 'triplekick', 'twineedle')
RANGE_MOVES = W05_MOVES[:12]
CONTACT_ROWS = ('armthrust', 'cometpunch', 'doubleslap', 'furyattack', 'furyswipes', 'triplekick', 'doublekick')
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'armthrust', 'barrage', 'bonerush', 'bulletseed', 'cometpunch',
         'doublekick', 'doubleslap', 'furyattack', 'furyswipes', 'iciclespear', 'pinmissile', 'rockblast', 'spikecannon',
         'triplekick', 'twineedle', 'bonemerang', 'protect', 'endure', 'sleeptalk', 'batonpass']
(STRUGGLE, SPLASH, TACKLE, ARMTHRUST, BARRAGE, BONERUSH, BULLETSEED, COMETPUNCH, DOUBLEKICK, DOUBLESLAP, FURYATTACK,
 FURYSWIPES, ICICLESPEAR, PINMISSILE, ROCKBLAST, SPIKECANNON, TRIPLEKICK, TWINEEDLE, BONEMERANG, PROTECT, ENDURE,
 SLEEPTALK, BATONPASS) = range(1, len(MOVES))
# W05 amendment controls: appended (every earlier index unchanged).
MOVES = MOVES + ['counter', 'mirrorcoat', 'substitute']
COUNTER, MIRRORCOAT, SUBSTITUTE = (MOVES.index(n) for n in ('counter', 'mirrorcoat', 'substitute'))
PSYCHIC = 11
ABILITIES = ['_none', 'roughskin', 'static', 'effectspore', 'colorchange', 'shielddust', 'thickfat',
             'cutecharm', 'guts', 'flamebody', 'synchronize', 'marvelscale', 'pressure']
ROUGHSKIN, STATIC, EFFECTSPORE, COLORCHANGE, SHIELDDUST, THICKFAT = range(1, 7)
CUTECHARM, GUTS, FLAMEBODY, SYNCHRONIZE, MARVELSCALE, PRESSURE = range(7, 13)
ITEMS = ['_none', 'leftovers', 'lumberry', 'mentalherb', 'ganlonberry', 'apicotberry']
LEFTOVERS, LUM, MENTALHERB, GANLON, APICOT = range(1, 6)
N = 8
# data/mods/gen3/scripts.ts:420.
HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)
# The allocation row (WAVE-PLAN-v3 section 4): salt and per-column bounds of ChanceInputs.multihit.
MULTIHIT_SALT = 2645751
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
# The frozen registration (VERDICT-W05-DESIGN Q2): seat-major, column-minor, each column's bound, after residual_ties.*.
MULTIHIT_LAYOUT = tuple((f'multihit.{s}.{c}', bound) for s in range(2) for c, bound in enumerate(MULTIHIT_BOUNDS))
MULTIHIT_NAMES = tuple(name for name, _ in MULTIHIT_LAYOUT)
# Gen 3 batch W26 (P7b): the two conversion_type coordinates registered right after the multihit tail, bound lcm(1..17).
CONVERSION_TYPE_LAYOUT = (('conversion_type.0', 12252240), ('conversion_type.1', 12252240))
RESIDUAL_TIES_NAMES = tuple(f'residual_ties.{c}' for c in range(8))
HELD_WIDTH = 1 + 2 * 15   # Gen 3 batch W21's coordinates after the forty: quick_claw, then held_extra.{seat}.{column}
# Per-hit literals (module docstring arithmetic).
ARM_THRUST = 28
TRIPLE_KICK = (20, 36, 54)
TWINEEDLE_HIT = 23
BARRAGE_HIT = 21
BONEMERANG_HIT = 44
ROUGH = 320 // 16      # Rough Skin: max(1, baseMaxhp / 16) (secondary.apply_contact)
PSN_TICK = 320 // 8    # the end-of-turn poison residual (mechanics.major_status_residual: floor(max HP / 8))


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    c = dict(pm, contact=1)
    # Gen 3 splits physical / special by type: Normal, Fighting, Ground, Bug, Rock Physical; Grass, Ice Special.
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, c),
            row('armthrust', 15, FIGHTING, 'Physical', 100, c, pp=20),        # data/moves.ts:542-555
            row('barrage', 15, NORMAL, 'Physical', 85, pm, pp=20),            # :1059-1073
            row('bonerush', 25, GROUND, 'Physical', 80, pm, pp=10),           # :1677-1692, gen4 :156-159
            row('bulletseed', 10, GRASS, 'Special', 100, pm, pp=30),          # :2007-2022, gen4 :164-167
            row('cometpunch', 18, NORMAL, 'Physical', 85, c, pp=15),          # :2668-2683
            row('doublekick', 30, FIGHTING, 'Physical', 100, c, pp=30),       # :3936-3950
            row('doubleslap', 15, NORMAL, 'Physical', 85, c, pp=10),          # :3976-3990
            row('furyattack', 15, NORMAL, 'Physical', 85, c, pp=20),          # :6297-6310
            row('furyswipes', 18, NORMAL, 'Physical', 80, c, pp=15),          # :6344-6358
            row('iciclespear', 10, ICE, 'Special', 100, pm, pp=30),           # :9459-9474, gen4 :683-686
            row('pinmissile', 14, BUG, 'Physical', 85, pm, pp=20),            # :13377-13392, gen5 :613-617
            row('rockblast', 25, ROCK, 'Physical', 80, pm, pp=10),            # :15193-15208, gen4 :1170-1173
            row('spikecannon', 20, NORMAL, 'Physical', 100, pm, pp=15),       # :17491-17506
            row('triplekick', 10, FIGHTING, 'Physical', 90, c, pp=10),        # :20044-20060
            row('twineedle', 25, BUG, 'Physical', 100, pm, pp=20),            # :20142-20158
            row('bonemerang', 50, GROUND, 'Physical', 90, pm, pp=10),         # :1661-1676
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('endure', 0, NORMAL, 'Status', True, {}, priority=3),
            row('sleeptalk', 0, NORMAL, 'Status', True, {}),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            # Amendment controls. Counter: data/mods/gen3/moves.ts counter (priority -5, Physical record); Mirror Coat:
            # the Special record; Substitute: a quarter of max HP (data/moves.ts substitute).
            row('counter', 0, FIGHTING, 'Physical', 100, c, priority=-5, pp=20),
            row('mirrorcoat', 0, PSYCHIC, 'Special', 100, pm, priority=-5, pp=20),
            row('substitute', 0, NORMAL, 'Status', True, {}, pp=10)]
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[FIGHTING - 1, GHOST - 1] = 0
    chart[FIGHTING - 1, NORMAL - 1] = 2
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


def multihit_rows(n, cols=None, side=0):
    """ChanceInputs.multihit [n,2,20]: count col0 7 (five hits on a [2,5] row), hits 3-6 no crit (15) and the maximum
    roll (15), Triple Kick's re-rolls 0 (hit), Twineedle hit 2 99 (no poison), contact rolls 59 (no proc), sleep 0, for
    both sides; `cols` {column: int or per-lane list} overrides `side`'s row."""
    m = np.zeros((n, 2, 20), np.int32)
    m[:, :, 0] = 7
    m[:, :, 1:9] = 15
    m[:, :, 11] = 99
    m[:, :, 12:16] = 59
    for col, values in (cols or {}).items():
        m[:, side, col] = np.broadcast_to(np.asarray(values, np.int32), (n,))
    return m


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def foe_ability(a):
    return {'ability': [((1, 0), a)]}


def sub(h):
    return {'substitute_hp': [((1, 0), h)]}


ENDURES = {'moves': [((1, 0, 0), ENDURE)]}
PROTECTS = {'moves': [((1, 0, 0), PROTECT)]}
hp = w03.hp


class W05Harness(w03.StepHarness):
    """The W03 harness over this file's table, with ChanceInputs.multihit and two recorders: the per-hit Update calls
    (transition._w05_update's `eligible` per call) and Twineedle's `drawn` mask per hit (multihit.secondary_event)."""
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jnp
        from gpu_engine import mechanics, multihit, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty, cls.mh = transition, mechanics, BattleState, staticmethod(empty_state), multihit
        cls.table = transition.tables_from_metadata(transition_metadata())
        updates, drawn = [], []
        cls.updates, cls.drawn = updates, drawn
        original_update, original_event = transition._w05_update, multihit.secondary_event

        def update(state, table, eligible, *, _device_public=None):
            jax.debug.callback(lambda e:updates.append(np.asarray(e).copy()),
                               jnp.broadcast_to(jnp.asarray(eligible, bool), state.hp.shape[:1]))
            return original_update(state, table, eligible, _device_public=_device_public)

        def event(table, move, hit, ran, substitute_hit, secondary, rows, *, shield_dust):
            out = original_event(table, move, hit, ran, substitute_hit, secondary, rows, shield_dust=shield_dust)
            jax.debug.callback(lambda d, h=hit:drawn.append((h, np.asarray(d).copy())), out.drawn)
            return out
        cls._patches = [mock.patch.object(transition, '_w05_update', update),
                        mock.patch.object(multihit, 'secondary_event', event)]
        for p in cls._patches:
            p.start()
        # A step function of this class's own (a fresh callable, so no trace is shared with another class), traced with
        # the recorders in place.
        cls.step = staticmethod(jax.jit(lambda s, a, t, c:transition.step_with_chance(s, a, t, c)))

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls._patches):
            p.stop()
        # Release this class's compiled step before the next class traces its own: every class jits a fresh callable,
        # and a process that keeps them all grows by several GiB over the module.
        import gc
        import jax
        cls.step = None
        jax.clear_caches()
        gc.collect()

    def chance(self, n, accuracy=0, crit=15, roll=15, *, mh=None, secondary=99, phazing=59, effect0=15, effect2=0,
               sleep_talk=0):
        """Side 0's accuracy roll, hit-1 crit / roll, secondary[0], phazing[0] (hit-1 contact roll), effect[0][0] (hit-2
        crit) and effect[0][2] (hit-1 Effect Spore sleep), per lane (int or list); hit 2's damage roll effect[s][1] is 15
        (the maximum, as hit 1's); side 1's rows never proc; `mh` the multihit stream (default multihit_rows(n))."""
        import jax.numpy as j
        lane = lambda v:np.broadcast_to(np.asarray(v, np.int32), (n,))
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = lane(accuracy)
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15;e[:, :, 1] = 15
        e[:, 0, 0] = lane(effect0);e[:, 0, 2] = lane(effect2)
        sec = np.full((n, 2), 99, np.int32);sec[:, 0] = lane(secondary)
        ph = np.full((n, 2), 59, np.int32);ph[:, 0] = lane(phazing)
        st = np.zeros((n, 2), np.int32);st[:, 0] = lane(sleep_talk)
        m = multihit_rows(n) if mh is None else np.asarray(mh, np.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=j.asarray(ph), secondary=j.asarray(sec),
                                   sleep_talk=j.asarray(st), entry_ties=j.zeros((n, 2), j.int32),
                                   initial_tie=j.zeros(n, j.int32), effect=j.asarray(e), multihit=j.asarray(m))

    def play(self, s, chance, table=None, actions=None):
        import jax
        import jax.numpy as j
        del self.updates[:];del self.drawn[:]
        a = j.zeros((s.hp.shape[0], 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, a, self.table if table is None else table, chance)
        jax.block_until_ready(out.state.hp)
        jax.effects_barrier()
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    def update_counts(self, n):
        """Per lane, the number of per-hit Update calls whose hit ran (the hits run) in the last play."""
        if not self.updates:
            return [0] * n
        return np.sum(np.stack(self.updates), axis=0).astype(int).tolist()

    def drawn_by_hit(self, n):
        out = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
        for h, d in self.drawn:
            out[h] |= np.broadcast_to(d, (n,))
        return out

    def single_hit_table(self):
        """The same table with no multihit rows and every damage_moves.hits 1: each member is an ordinary one-hit move
        (the reference for one hit's damage through the step's ordinary path)."""
        import jax.numpy as j
        dm = self.table.damage_moves
        return self.table._replace(multihit=None, damage_moves=dm._replace(hits=j.ones_like(dm.hits)))

    def loss(self, s, side=1):
        return (320 - self.at(s, 'hp', side)).tolist()


# ---------------------------------------------------------------------------------------------------------- layout
class LayoutTests(unittest.TestCase):
    """The appended state leaf (no JAX)."""
    def test_multihit_draws_ends_the_w05_battle_state_prefix(self):
        """Frozen layout (wave-2 integration on K): multihit_draws is position 83, the last of W05's 84 fields, right after
        residual_tie_draws (82, K's W13 leaf), which follows random_power_draws (81). Waves 3..13 append 43
        leaves after it (127 total)."""
        tree = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        state = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in state.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual(len(fields), 127)
        self.assertEqual(fields.index('multihit_draws'), 83)
        self.assertEqual(fields[81:84], ['random_power_draws', 'residual_tie_draws', 'multihit_draws'])
        self.assertEqual(fields[84:], ['future_counter', 'future_move', 'future_damage', 'future_source',
                                       'delayed_accuracy_draws', 'active_move_actions', 'stockpile_layers',
                                       'locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source',
                                       'locked_stamp', 'lock_clock', 'charge_stamp', 'recharge_stamp',
                                       'lock_fatigue_draws', 'nature', 'item_pick_draws',
                                       'taunt_counter', 'disable_counter', 'disable_move',
                                       'lock_on_counter', 'lock_on_target',
                                       'fury_cutter_mult', 'fury_cutter_turns', 'party_order',
                                       'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'last_item',
                                       'mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type',
                                       'conversion_type_draws', 'bounce_accuracy_draws',
                                       'last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker',
                                       'caller_pick_draws', 'metronome_draws'])
        self.assertEqual(fields.count('multihit_draws'), 1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import damage_moves, multihit, transition
        cls.t, cls.dm, cls.mh = transition, damage_moves, multihit
        cls.table = transition.tables_from_metadata(transition_metadata())

    def test_appended_fields(self):
        """Frozen layout through wave 13 (W25): MoveTable 55 fields ending with callers (54); ChanceInputs 21 fields ending with caller_pick, metronome (19, 20)."""
        self.assertEqual(len(self.t.MoveTable._fields), 55)
        self.assertEqual(self.t.MoveTable._fields[37:], ('residual_volatiles', 'random_power', 'multihit', 'held_extra',
                                                         'power_markers', 'berries', 'future_attack', 'gated_moves',
                                                         'stockpile', 'locked_moves', 'two_turn', 'move_targets',
                                                         'restrictions', 'markers', 'special_damage', 'copy',
                                                         'reflect_steal', 'callers'))
        self.assertEqual((self.t.MoveTable._fields.index('multihit'), self.t.MoveTable._fields.index('held_extra')),
                         (39, 40))
        self.assertIsNone(self.t.MoveTable._field_defaults['multihit'])
        self.assertIsNone(self.t.MoveTable._field_defaults['held_extra'])
        self.assertEqual(len(self.t.ChanceInputs._fields), 21)
        self.assertEqual(self.t.ChanceInputs._fields[9:],
                         ('residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw',
                          'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(self.t.ChanceInputs._fields.index('multihit'), 10)
        self.assertIsNone(self.t.ChanceInputs._field_defaults['multihit'])
        self.assertIsNotNone(self.table.multihit)
        self.assertIsNotNone(self.table.held_extra)

    def test_damage_moves_hits_new_meaning(self):
        """G01 section 2: 2 / 3 fixed, -1 the [2,5] sample, Bonemerang and Double Kick 2, every other move 1."""
        want = {name: -1 for name in RANGE_MOVES}
        want.update(twineedle=2, triplekick=3, doublekick=2, bonemerang=2)
        hits = np.asarray(self.table.damage_moves.hits).tolist()
        self.assertEqual(hits, [want.get(name, 1) for name in MOVES])
        self.assertEqual([self.dm.hit_row(name) for name in MOVES], hits)
        # Controls: Bonemerang keeps its old fixed 2; a single-hit move keeps 1.
        self.assertEqual((hits[BONEMERANG], hits[TACKLE], hits[SPLASH]), (2, 1, 1))

    def test_hit_count_decodes_the_sample_and_agrees_with_the_module(self):
        import jax.numpy as j
        moves = j.asarray(np.repeat(np.arange(len(MOVES)), 8), j.int32)
        draws = j.asarray(np.tile(np.arange(8), len(MOVES)), j.int32)
        own = np.asarray(self.dm.hit_count(self.table.damage_moves, moves, draws)).reshape(len(MOVES), 8)
        module = np.asarray(self.mh.hit_count(self.table.multihit, moves, draws,
                                              default=self.table.damage_moves.hits[moves])).reshape(len(MOVES), 8)
        np.testing.assert_array_equal(own, module)
        for name in RANGE_MOVES:
            self.assertEqual(own[MOVES.index(name)].tolist(), list(HIT_SAMPLE))
        self.assertEqual(own[TWINEEDLE].tolist(), [2] * 8)
        self.assertEqual(own[TRIPLEKICK].tolist(), [3] * 8)
        self.assertEqual(own[BONEMERANG].tolist(), [2] * 8)
        self.assertEqual(own[TACKLE].tolist(), [1] * 8)
        # Negative control: a uniform random(2, 6) reading of col0 (2 + draw) is not the table.
        self.assertNotEqual(own[ARMTHRUST].tolist(), [min(2 + d, 5) for d in range(8)])

    def test_multihit_rows(self):
        mt = self.table.multihit
        self.assertEqual(np.asarray(mt.contact_per_hit).tolist(), [n in CONTACT_ROWS for n in MOVES])
        self.assertEqual(np.asarray(mt.hits).tolist(), [self.mh.MEMBERS[n][0] if n in self.mh.MEMBERS else 0 for n in MOVES])
        self.assertEqual(set(self.mh.MEMBERS), set(W05_MOVES))


# ----------------------------------------------------------------------------------------------- the hit loop
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HitCountTests(W05Harness, unittest.TestCase):
    def test_all_eight_count_samples(self):
        """col0 0..7 gives 2, 2, 2, 3, 3, 3, 4, 5 hits (scripts.ts:419-420): the HP lost is the count times one hit's
        damage through the ordinary path (the single-hit table), 28 each; the Update ran once per hit."""
        lanes = [(ARMTHRUST, {})] * 8
        state = self.build(lanes)
        out = self.play(state, self.chance(8, mh=multihit_rows(8, {0: list(range(8))})))
        counts = self.update_counts(8)
        reference = self.play(state, self.chance(8), table=self.single_hit_table())
        one = self.loss(reference)
        self.assertEqual(one, [ARM_THRUST] * 8)
        self.assertEqual(self.loss(out), [h * ARM_THRUST for h in HIT_SAMPLE])
        self.assertEqual(counts, list(HIT_SAMPLE))

    def test_no_update_is_added_to_a_single_hit_move(self):
        """Tackle, Splash, Bonemerang (its own second-hit path) and a missed Arm Thrust run no per-hit Update."""
        lanes = [(TACKLE, {}), (SPLASH, {}), (BONEMERANG, {}), (ARMTHRUST, {})] * 2
        out = self.play(self.build(lanes), self.chance(8, accuracy=[0, 0, 0, 0, 0, 0, 0, 100]))
        self.assertEqual(self.update_counts(8), [0, 0, 0, 5, 0, 0, 0, 0])
        self.assertEqual(self.loss(out)[:4], [46, 0, 2 * BONEMERANG_HIT, 5 * ARM_THRUST])
        self.assertEqual(self.loss(out)[7], 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ContactClassificationTests(W05Harness, unittest.TestCase):
    LANES = [ARMTHRUST, BARRAGE, BONERUSH, BULLETSEED, COMETPUNCH, DOUBLESLAP, FURYATTACK, FURYSWIPES, ICICLESPEAR,
             PINMISSILE, ROCKBLAST, SPIKECANNON, TRIPLEKICK, TWINEEDLE, DOUBLEKICK, BONEMERANG]

    def hits(self, move):
        return {TRIPLEKICK: 3, TWINEEDLE: 2, DOUBLEKICK: 2, BONEMERANG: 2}.get(move, 5)

    def test_each_rows_contact_runs_once_per_hit(self):
        """Against Rough Skin (no draw, max(1, 320 / 16) = 20 per contact hit, data/mods/gen3/abilities.ts:202): the six
        contact members and Double Kick cost 20 per hit; the eight non-contact members and Bonemerang cost nothing. The
        target's loss is hits x one hit (Triple Kick 20 + 36 + 54)."""
        n = len(self.LANES)
        state = self.build([(move, foe_ability(ROUGHSKIN)) for move in self.LANES])
        out = self.play(state, self.chance(n))
        counts = self.update_counts(n)
        one = self.loss(self.play(state, self.chance(n), table=self.single_hit_table()))
        want_user = [320 - ROUGH * self.hits(m) * (MOVES[m] in CONTACT_ROWS) for m in self.LANES]
        self.assertEqual(self.at(out, 'hp', 0).tolist(), want_user)
        for i, move in enumerate(self.LANES):
            with self.subTest(move=MOVES[move]):
                want = sum(TRIPLE_KICK) if move == TRIPLEKICK else self.hits(move) * one[i]
                self.assertEqual(self.loss(out)[i], want)
        # Bonemerang keeps its own path (no per-hit Update); every W05 lane runs one Update per hit.
        self.assertEqual(counts, [self.hits(m) if m != BONEMERANG else 0 for m in self.LANES])
        # Double Kick's two contact events (PER_HIT_CONTACT_ROWS) replace the old single post-move one (20).
        self.assertEqual(int(self.at(out, 'hp', 0)[self.LANES.index(DOUBLEKICK)]), 320 - 2 * ROUGH)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StopRuleTests(W05Harness, unittest.TestCase):
    def test_early_ko_of_either_side(self):
        """0: the target at 60 falls on hit 3 (28, 28, 4): the loop stops there (3 Updates). 1: the user at 30 against
        Rough Skin: 10 after hit 1, 0 after hit 2: two hits (the user's own KO stops it). 2: the same user with Barrage
        (no contact): all five hits, 5 x 21. 3: Twineedle into 60: 23 + 23, 14 left."""
        lanes = [(ARMTHRUST, hp(target=60)), (ARMTHRUST, merge(hp(user=30), foe_ability(ROUGHSKIN))),
                 (BARRAGE, merge(hp(user=30), foe_ability(ROUGHSKIN))), (TWINEEDLE, hp(target=60))]
        out = self.play(self.build(lanes), self.chance(4))
        self.assertEqual(self.at(out, 'hp', 1).tolist(),
                         [0, 320 - 2 * ARM_THRUST, 320 - 5 * BARRAGE_HIT, 60 - 2 * TWINEEDLE_HIT])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320, 0, 30, 320])
        self.assertEqual(self.update_counts(4), [3, 2, 5, 2])

    def test_effect_spore_sleep_stops_the_loop_and_sleep_talk_does_not(self):
        """0: Effect Spore, hit 1's contact roll 0 (< 6, slp; effect[0][2] = 1: 3 turns): asleep after hit 1, one hit.
        1: hit 2's roll (multihit col 12) 0, sleep length col 16 = 3 (5 turns): two hits. 2: no proc: five hits. 3: the
        user already asleep (5 turns) uses Sleep Talk, which calls Arm Thrust (sleep_talk 0: the first callable slot):
        the sleep-usable source keeps the loop going (scripts.ts:429, :432), five hits, and Effect Spore cannot status a
        sleeping attacker."""
        from gpu_engine import secondary
        self.assertEqual(secondary.EFFECT_SPORE_STATUS[0], self.m.SLP)
        spore = foe_ability(EFFECTSPORE)
        asleep = merge(spore, {'status': [((0, 0), self.m.SLP)], 'status_counter': [((0, 0), 5)],
                               'moves': [((0, 0, 1), ARMTHRUST)]})
        lanes = [(ARMTHRUST, spore), (ARMTHRUST, spore), (ARMTHRUST, spore), (SLEEPTALK, asleep)]
        mh = multihit_rows(4, {12: [59, 0, 59, 59], 16: [0, 3, 0, 0]})
        out = self.play(self.build(lanes), self.chance(4, mh=mh, phazing=[0, 59, 59, 0], effect2=[1, 0, 0, 0]))
        self.assertEqual(self.loss(out), [ARM_THRUST, 2 * ARM_THRUST, 5 * ARM_THRUST, 5 * ARM_THRUST])
        self.assertEqual(self.update_counts(4), [1, 2, 5, 5])
        self.assertEqual(self.at(out, 'status', 0).tolist(), [self.m.SLP, self.m.SLP, self.m.NONE, self.m.SLP])
        self.assertEqual(self.at(out, 'status_counter', 0)[:2].tolist(), [3, 5])

    def test_substitute_breaking_midway_and_endure(self):
        """Rough Skin targets. 0: a 40-HP Substitute takes 28 and 12 (broken), hits 3-5 reach the Pokemon (84): the loop
        continues past the Substitute hits, and only the three real hits draw Rough Skin (60). 1: a 200-HP Substitute
        takes all five (60 left): no contact at all. 2: Endure at 30: 28, then 1 (hp - 1), then three 0s: the loop runs
        all five hits (the target is at 1 HP), contact only on the two positive hits (40)."""
        rough = foe_ability(ROUGHSKIN)
        lanes = [(ARMTHRUST, merge(rough, sub(40))), (ARMTHRUST, merge(rough, sub(200))),
                 (ARMTHRUST, merge(rough, ENDURES, hp(target=30)))]
        out = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [320 - 3 * ARM_THRUST, 320, 1])
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist(), [0, 200 - 5 * ARM_THRUST, 0])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320 - 3 * ROUGH, 320, 320 - 2 * ROUGH])
        self.assertEqual(self.update_counts(3), [5, 5, 5])

    def test_color_change_between_hits(self):
        """Kecleon (Color Change, Normal): hit 1 (2x, 28) turns it Fighting (data/mods/gen4/abilities.ts:54-65), and hits
        2-5 read the new type: 14 each (84 in all). Control without the ability: 5 x 28."""
        lanes = [(ARMTHRUST, foe_ability(COLORCHANGE)), (ARMTHRUST, {})]
        out = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.loss(out), [ARM_THRUST + 4 * (ARM_THRUST // 2), 5 * ARM_THRUST])
        self.assertEqual(np.asarray(out.types)[:, 1, 0].tolist(), [[FIGHTING, 0], [NORMAL, 0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ColorChangeRebaseTests(W05Harness, unittest.TestCase):
    """VERDICT-W05-DESIGN ruling 4(d): the Color Change rebase witness, per hit (not only the move's aggregate loss).

    Gen 3 DamagingHit runs after each hit (data/mods/gen3/scripts.ts:466-472; Color Change data/mods/gen4/abilities.ts
    colorchange onDamagingHit: the target, still standing and hit by real damage of a type it does not have, becomes that
    type), and getDamage reads the target's CURRENT type (transition.py's hit loop `_w05_types`). A third recorder around
    transition._w05_update records, at each hit's Update (after that hit's damage and its Color Change, before the next
    hit's damage computation), the target's HP and types. The expected per-hit damages are this file's own single-hit
    references through the step (the single-hit table) against the two typings, Normal and Fighting, at the controlled
    rolls: never a literal taken from the hit loop under test."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import jax
        import jax.numpy as jnp
        from gpu_engine import transition
        seen = []
        cls.seen = seen
        inner = transition._w05_update       # W05Harness's Update recorder, already in place

        def update(state, table, eligible, *, _device_public=None):
            rows = jnp.arange(state.hp.shape[0])
            target = state.active[:, 1]
            jax.debug.callback(lambda e, h, ty:seen.append((np.asarray(e).copy(), np.asarray(h).copy(),
                                                            np.asarray(ty).copy())),
                               jnp.broadcast_to(jnp.asarray(eligible, bool), state.hp.shape[:1]),
                               state.hp[rows, 1, target], state.types[rows, 1, target])
            return inner(state, table, eligible, _device_public=_device_public)
        cls._rebase_patch = mock.patch.object(transition, '_w05_update', update)
        cls._rebase_patch.start()

    @classmethod
    def tearDownClass(cls):
        cls._rebase_patch.stop()
        super().tearDownClass()

    def sequence(self, n):
        """Per lane, the (target HP, target types) recorded at each Update whose hit ran, in hit order. The callbacks of a
        jitted step are unordered, so the hits are ordered by the target's HP (it never rises within the loop; equal HP
        only on Substitute hits, whose records are equal)."""
        out = []
        for lane in range(n):
            rows = [(int(h[lane]), tuple(int(x) for x in ty[lane])) for e, h, ty in self.seen
                    if bool(np.broadcast_to(e, (n,))[lane])]
            out.append(sorted(rows, key=lambda r:-r[0]))
        return out

    def test_hit_two_reads_the_type_hit_one_gave(self):
        """Arm Thrust (Fighting) into a Normal target, two hits (col0 0) unless stated; hit 2's damage roll is
        effect[0][1] (multihit.hit_rolls). Lanes: 0 Color Change, maximum rolls; 1 Color Change, hit 2's roll 0 (the
        controlled low roll); 2 no ability (no-trigger control: Normal throughout); 3 Color Change behind a Substitute of
        exactly one Normal-typed hit, three hits (col0 3): hit 1 breaks the Substitute and changes nothing (no real
        damage), hit 2 is the first real hit (Normal damage) and changes the type, hit 3 reads Fighting; 4 Color Change
        behind a 200-HP Substitute (no-trigger control: every hit absorbed, the type never changes)."""
        import jax
        import jax.numpy as j
        n = 5
        fighting = {'types': [((1, 0, 0), FIGHTING)]}
        single = self.single_hit_table()
        # References: one hit through the ordinary path against each typing, at the maximum roll and at roll 0.
        refs = self.build([(ARMTHRUST, {}), (ARMTHRUST, fighting)])
        dn, df = self.loss(self.play(refs, self.chance(2), table=single))
        _, dl = self.loss(self.play(refs, self.chance(2, roll=0), table=single))
        self.assertEqual(dn, ARM_THRUST)
        self.assertLess(df, dn)            # the stale (Normal) typing would give hit 2 more damage
        self.assertLess(dl, df)            # the controlled roll is visible in hit 2's damage
        change = foe_ability(COLORCHANGE)
        lanes = [(ARMTHRUST, change), (ARMTHRUST, change), (ARMTHRUST, {}), (ARMTHRUST, merge(change, sub(dn))),
                 (ARMTHRUST, merge(change, sub(200)))]
        state = self.build(lanes)
        normal, fight = (NORMAL, 0), (FIGHTING, 0)
        # The original type, before the move.
        self.assertEqual(np.asarray(state.types)[:, 1, 0].tolist(), [list(normal)] * n)
        chance = self.chance(n, mh=multihit_rows(n, {0: [0, 0, 0, 3, 0]}))
        effect = np.asarray(chance.effect).copy()
        effect[1, 0, 1] = 0
        chance = chance._replace(effect=j.asarray(effect))
        del self.seen[:]
        out = self.play(state, chance)
        # Per hit: hit 1's damage against the original type, the changed type recorded at hit 1's Update (before hit 2's
        # damage computation), and hit 2's damage computed against the changed type.
        self.assertEqual(self.sequence(n), [
            [(320 - dn, fight), (320 - dn - df, fight)],
            [(320 - dn, fight), (320 - dn - dl, fight)],
            [(320 - dn, normal), (320 - 2 * dn, normal)],
            [(320, normal), (320 - dn, fight), (320 - dn - df, fight)],
            [(320, normal), (320, normal)]])
        self.assertEqual(self.update_counts(n), [2, 2, 2, 3, 2])
        # The stale-type counterfactual (hit 2 against Normal) is a different total.
        self.assertNotEqual(320 - dn - df, 320 - 2 * dn)
        self.assertEqual(self.at(out, 'hp', 1).tolist(),
                         [320 - dn - df, 320 - dn - dl, 320 - 2 * dn, 320 - dn - df, 320])
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 200 - 2 * dn])
        self.assertEqual(np.asarray(out.types)[:, 1, 0].tolist(),
                         [list(fight), list(fight), list(normal), list(fight), list(normal)])
        # The observer-visible consequence: the same step through step_with_public (eager) ends in the same target HP and
        # types, and publishes the type line (shown types, the revealed Color Change, the typechange history) exactly on
        # the changed lanes; the no-trigger lanes keep their initial public view.
        with jax.disable_jit():
            init = self.t.initialize_with_public(state, self.table)
            public = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                             chance_inputs=chance)
        self.assertFalse(bool(np.asarray(public.step.invalid_actions).any()), np.asarray(public.step.invalid_actions))
        np.testing.assert_array_equal(np.asarray(public.step.state.hp)[:, 1, 0], np.asarray(out.hp)[:, 1, 0])
        np.testing.assert_array_equal(np.asarray(public.step.state.types)[:, 1, 0], np.asarray(out.types)[:, 1, 0])
        before, after = init.trackers, public.trackers
        self.assertIsNotNone(after.type_changed)
        shown = np.asarray(after.shown_types)[:, 1, 0].tolist()
        shown_before = np.asarray(before.shown_types)[:, 1, 0].tolist()
        ability = np.asarray(after.shown_ability)[:, 1, 0].tolist()
        ability_before = np.asarray(before.shown_ability)[:, 1, 0].tolist()
        changed = np.asarray(after.type_changed)[:, 1].tolist()
        changed_before = ([False] * n if before.type_changed is None
                          else np.asarray(before.type_changed)[:, 1].tolist())
        for lane, triggered in enumerate((True, True, False, True, False)):
            with self.subTest(lane=lane):
                if triggered:
                    self.assertEqual(shown[lane], list(fight))
                    self.assertEqual(ability[lane], COLORCHANGE)
                    self.assertTrue(changed[lane])
                else:
                    self.assertEqual(shown[lane], shown_before[lane])
                    self.assertEqual(ability[lane], ability_before[lane])
                    self.assertEqual(changed[lane], changed_before[lane])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PerHitContactTests(W05Harness, unittest.TestCase):
    def test_contact_rolls_per_hit_and_lum_between_hits(self):
        """Two hits (col0 0) on Static: 0 hit 2's roll (col 12) 0: paralysed; 1 hit 1's roll (phazing[0]) 0: paralysed;
        2 neither: unharmed. The attacker holding Lum (existing berry, consumed in the status event): 3 both rolls 0: the
        first paralysis is cured and eats the berry, the second stays; 4 only hit 1: cured, berry gone; 5 neither: berry
        kept. 6 Effect Spore, hit 2 col 12 = 4 (< 6, roll // 2 = 2: psn); 7 col 12 = 6 (no proc)."""
        lum = {'item': [((0, 0), LUM)]}
        static = foe_ability(STATIC)
        lanes = [(ARMTHRUST, static)] * 3 + [(ARMTHRUST, merge(static, lum))] * 3 + [(ARMTHRUST, foe_ability(EFFECTSPORE))] * 2
        mh = multihit_rows(8, {0: 0, 12: [0, 59, 59, 0, 59, 59, 4, 6]})
        out = self.play(self.build(lanes), self.chance(8, mh=mh, phazing=[59, 0, 59, 0, 0, 59, 59, 59]))
        m = self.m
        self.assertEqual(self.at(out, 'status', 0).tolist(), [m.PAR, m.PAR, m.NONE, m.PAR, m.NONE, m.NONE, m.PSN, m.NONE])
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, 0, 0, 0, 0, LUM, 0, 0])
        self.assertEqual(self.loss(out), [2 * ARM_THRUST] * 8)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TwineedleTests(W05Harness, unittest.TestCase):
    def test_both_poison_positions_shield_dust_and_substitute(self):
        """0 hit 1's roll (secondary[0]) 0: poisoned; 1 hit 2's roll (col 11) 0: poisoned; 2 neither; 3 Shield Dust, both
        rolls 0: no roll drawn on either hit (data/abilities.ts:4229-4234), no poison; 4 a 200-HP Substitute, both 0: both
        rolls drawn, nothing lands (sim/battle-actions.ts:1122-1126); 5 a 20-HP Substitute broken by hit 1 (roll 0), hit 2
        (roll 99) on the Pokemon: no poison, and the post-move secondaries.apply does not re-run the row (it would poison
        with secondary[0] = 0 and the last hit not on a Substitute); 6 the same Substitute, hit 2 roll 0: poisoned;
        7 Tackle: no Twineedle draw."""
        lanes = [(TWINEEDLE, {})] * 3 + [(TWINEEDLE, foe_ability(SHIELDDUST)), (TWINEEDLE, sub(200)), (TWINEEDLE, sub(20)),
                                         (TWINEEDLE, sub(20)), (TACKLE, {})]
        mh = multihit_rows(8, {11: [99, 0, 99, 0, 0, 99, 0, 0]})
        out = self.play(self.build(lanes), self.chance(8, mh=mh, secondary=[0, 99, 99, 0, 0, 0, 99, 0]))
        m = self.m
        self.assertEqual(self.at(out, 'status', 1).tolist(), [m.PSN, m.PSN, m.NONE, m.NONE, m.NONE, m.NONE, m.PSN, m.NONE])
        drawn = self.drawn_by_hit(8)
        self.assertEqual(drawn[1].tolist(), [True, True, True, False, True, True, True, False])
        self.assertEqual(drawn[2].tolist(), [True, True, True, False, True, True, True, False])
        # W05 amendment: the poisoned lanes (0, 1, 6) also lose the end-of-turn poison tick (PSN_TICK); the original
        # assertion omitted it.
        two, p = 320 - 2 * TWINEEDLE_HIT, PSN_TICK
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [two - p, two - p, two, two, 320, 320 - TWINEEDLE_HIT,
                                                          320 - TWINEEDLE_HIT - p, 320 - 46])
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist()[4:7], [200 - 2 * TWINEEDLE_HIT, 0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TripleKickTests(W05Harness, unittest.TestCase):
    def test_power_steps_and_both_later_misses(self):
        """Accuracy 90 re-rolled on hits 2 and 3 (cols 9, 10; held_extra.accuracy_hit, roll < 90). 0 both pass: 20 + 36 +
        54; 1 hit 2 misses (99): one hit, and hit 3 is never tried although col 10 would pass; 2 hit 3 misses: two hits;
        3 the boundary 89 passes, 90 fails: two hits; 4 89 / 89: three hits."""
        lanes = [(TRIPLEKICK, {})] * 5
        mh = multihit_rows(5, {9: [0, 99, 0, 89, 89], 10: [0, 0, 99, 90, 89]})
        out = self.play(self.build(lanes), self.chance(5, mh=mh))
        a, b, c = TRIPLE_KICK
        self.assertEqual(self.loss(out), [a + b + c, a, a + b, a + b, a + b + c])
        self.assertEqual(self.update_counts(5), [3, 1, 2, 2, 3])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DamageColumnTests(W05Harness, unittest.TestCase):
    def test_hit_three_reads_multihit_column_one(self):
        """Three hits (col0 3). The crit roll of hit 2 is effect[0][0], of hit 3 multihit col 1 (crit at 0). Lanes:
        0 hit 3 crits; 1 hit 2 crits; 2 both; 3 neither. Hit 3 reading effect[0][0] would give lane 0 three ordinary
        hits."""
        state = self.build([(ARMTHRUST, {})] * 4)
        d = self.loss(self.play(state, self.chance(4), table=self.single_hit_table()))[0]
        dc = self.loss(self.play(state, self.chance(4, crit=0), table=self.single_hit_table()))[0]
        self.assertGreater(dc, d)
        mh = multihit_rows(4, {0: 3, 1: [0, 15, 0, 15]})
        out = self.play(state, self.chance(4, mh=mh, effect0=[15, 0, 0, 15]))
        self.assertEqual(self.loss(out), [2 * d + dc, 2 * d + dc, d + 2 * dc, 3 * d])

    def test_reflect_halves_every_hit(self):
        """Reflect on the target's side (reflect_counter) applies to every hit: the loss is the count times the
        single-hit loss under Reflect, which is below the unscreened single hit."""
        screen = {'reflect_counter': [((1,), 5)]}
        state = self.build([(ARMTHRUST, screen)] * 4)
        plain = self.loss(self.play(self.build([(ARMTHRUST, {})] * 4), self.chance(4), table=self.single_hit_table()))[0]
        one = self.loss(self.play(state, self.chance(4), table=self.single_hit_table()))[0]
        self.assertLess(one, plain)
        out = self.play(state, self.chance(4, mh=multihit_rows(4, {0: [0, 3, 6, 7]})))
        self.assertEqual(self.loss(out), [2 * one, 3 * one, 4 * one, 5 * one])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UnchangedTests(W05Harness, unittest.TestCase):
    LANES = [(TACKLE, {}), (BONEMERANG, {}), (SPLASH, {}), (TACKLE, sub(30)), (BONEMERANG, sub(30)),
             (BONEMERANG, hp(target=40)), (TACKLE, foe_ability(ROUGHSKIN)), (BONEMERANG, {'types': [((1, 0, 0), GHOST)]})]

    def test_bonemerang_and_single_hit_trajectories_equal_the_table_without_multihit(self):
        """Every field of every lane equals the step with MoveTable.multihit None (no W05 loop at all), and the multihit
        stream's values change nothing on these lanes (its saved copy is the input exactly where the turn paused)."""
        state = self.build(self.LANES)
        a = self.play(state, self.chance(N))
        b = self.play(state, self.chance(N), table=self.table._replace(multihit=None))
        other = np.random.default_rng(5).integers(0, MULTIHIT_BOUNDS, size=(N, 2, 20)).astype(np.int32)
        c = self.play(state, self.chance(N, mh=other))
        self.assertEqual(self.loss(a)[:3], [46, 2 * BONEMERANG_HIT, 0])
        self.assertEqual(self.at(a, 'hp', 1).tolist()[3:6], [320, 320 - BONEMERANG_HIT, 0])
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))
                if field != 'multihit_draws':
                    np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(c, field)))
        paused = np.asarray(c.pending_residual)
        np.testing.assert_array_equal(np.asarray(c.multihit_draws), np.where(paused[:, None, None], other, 0))

    def test_negative_control_the_stream_changes_a_member(self):
        state = self.build([(ARMTHRUST, {})] * 2)
        x = self.play(state, self.chance(2, mh=multihit_rows(2, {0: 0})))
        y = self.play(state, self.chance(2, mh=multihit_rows(2, {0: 7})))
        self.assertEqual((self.loss(x), self.loss(y)), ([2 * ARM_THRUST] * 2, [5 * ARM_THRUST] * 2))


# -------------------------------------------------------------------------------------------- stream and resume
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(W05Harness, unittest.TestCase):
    def test_sampled_stream_and_bounds(self):
        """sample_chance_inputs draws multihit from the split key by fold_in(2645751) with the allocation row's bounds;
        a caller passing None gets exactly that value."""
        import jax
        state = self.build([(ARMTHRUST, {})] * N)
        keys = jax.vmap(lambda key:jax.random.split(key, 2))(state.keys)[:, 1]
        sampled = np.asarray(self.mh.multihit_chance(keys))
        self.assertEqual(sampled.shape, (N, 2, 20))
        self.assertTrue(((sampled >= 0) & (sampled < np.asarray(MULTIHIT_BOUNDS))).all())
        self.assertEqual((self.mh.MULTIHIT_SALT, self.mh.MULTIHIT_BOUNDS), (MULTIHIT_SALT, MULTIHIT_BOUNDS))
        full = self.t.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(full.multihit), sampled)
        explicit = self.play(state, self.chance(N, mh=sampled))
        implicit = self.play(state, self.chance(N)._replace(multihit=None))
        np.testing.assert_array_equal(np.asarray(explicit.hp), np.asarray(implicit.hp))
        # Hits 3-5 read the sampled crit / roll columns too, so the count is read through the Update recorder.
        self.play(state, self.chance(N, mh=sampled))
        self.assertEqual(self.update_counts(N), [HIT_SAMPLE[int(v)] for v in sampled[:, 0, 0]])
        # The keys advance exactly as with an explicit stream (the sampled one adds no split): both leave the same keys.
        np.testing.assert_array_equal(np.asarray(explicit.keys), np.asarray(implicit.keys))


class _Suspension(W05Harness):
    """Lanes 0-3: side 0 (faster) Baton Passes, side 1's Arm Thrust stays queued, the turn pauses; side 0 passes to bench
    slot 1 (action 4) and the resuming step runs the queued Arm Thrust into the entrant. Lane 4: side 1's queued move is
    Tackle (planner control). Lane 5: side 0 Splash, no pause (control)."""
    LANES = [(BATONPASS, {'moves': [((1, 0, 0), ARMTHRUST)]})] * 4 + [(BATONPASS, {'moves': [((1, 0, 0), TACKLE)]}),
                                                                       (SPLASH, {'moves': [((1, 0, 0), ARMTHRUST)]})]
    A0 = [7, 0, 3, 6, 7, 3]     # side 1's col0 at the pausing step: 5, 2, 3, 4 hits
    B0 = [0, 7, 6, 3, 0, 0]     # the fresh input at the resuming step: 2, 5, 4, 3 hits
    PAUSED = [True] * 5 + [False]

    def streams(self):
        return multihit_rows(6, {0: self.A0}, side=1), multihit_rows(6, {0: self.B0}, side=1)

    def pause(self):
        a, _ = self.streams()
        return self.play(self.build(self.LANES), self.chance(6, mh=a))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedReplayTests(_Suspension, unittest.TestCase):
    def test_the_saved_copy_is_the_input_on_paused_lanes_only(self):
        a, _ = self.streams()
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), self.PAUSED)
        self.assertEqual(np.asarray(paused.multihit_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.multihit_draws),
                                      np.where(np.asarray(self.PAUSED)[:, None, None], a, 0))
        # The control lane's Arm Thrust ran on the first step with col0 3: three hits on side 0's active.
        self.assertEqual(int(self.at(paused, 'hp', 0)[5]), 320 - 3 * ARM_THRUST)

    def test_the_resumed_loop_replays_the_saved_copy_not_the_fresh_draw(self):
        import jax.numpy as j
        a, b = self.streams()
        paused = self.pause()
        actions = [[4, 0]] * 5 + [[0, 0]]
        resumed = self.play(paused, self.chance(6, mh=b), actions=actions)
        self.assertFalse(np.asarray(resumed.pending_residual)[:5].any())
        self.assertEqual(np.asarray(resumed.active)[:4, 0].tolist(), [1] * 4)
        want = [320 - HIT_SAMPLE[v] * ARM_THRUST for v in self.A0[:4]]
        self.assertEqual(want, [180, 264, 236, 208])
        self.assertEqual(np.asarray(resumed.hp)[:4, 0, 1].tolist(), want)
        # Negative control: the saved copy replaced by B (fresh input A) makes the queued Arm Thrust follow B.
        swapped = self.play(paused._replace(multihit_draws=j.asarray(np.where(np.asarray(self.PAUSED)[:, None, None], b, 0))),
                            self.chance(6, mh=a), actions=actions)
        self.assertEqual(np.asarray(swapped.hp)[:4, 0, 1].tolist(), [320 - HIT_SAMPLE[v] * ARM_THRUST for v in self.B0[:4]])
        self.assertEqual(np.asarray(resumed.multihit_draws)[:5].tolist(), np.zeros((5, 2, 20), int).tolist())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspensionPlannerTests(_Suspension, unittest.TestCase):
    def test_plan_for_suspension_refuses_a_queued_member(self):
        """conditional_law.plan_for_suspension on the paused state: a queued Arm Thrust (lane 0) is refused by name; the
        queued Tackle (lane 4) passes both named predicates.

        plan_for_suspension admits its sources (_source_certificate) BEFORE the named queued-move / multi-hit refusals,
        and a kernel-pin drift raises ValueError('CONSUMER_DOMAIN_DRIFT: ...'), which its own handler wraps as
        CONDITIONAL_PLAN_REFUSED (on K the sibling refusals SAVED_RANDOM_POWER_QUEUED_MOVE and
        SAVED_RESIDUAL_TIES_NATIVE_ORDER have the same order and precede it). So:
        (1) with the source gate stubbed and action_mask (the first call after the named predicates) replaced by a sentinel
        error, lane 0 must refuse by name and lane 4 must reach the sentinel, exactly; this holds whatever the pins say;
        (2) through the real source gate the result is the named refusal when the pins admit the tree, else exactly
        CONDITIONAL_PLAN_REFUSED carrying the gate's own drift message (a held pin, refreshed by the pin step)."""
        import json
        from gpu_engine import conditional_law, transition
        paused = self.pause()
        meta = transition_metadata()
        plan = lambda lane:conditional_law.plan_for_suspension(paused, lane, (4, 0), self.table, meta, certificate=None,
                                                               cap=10 ** 15)
        sentinel = 'W05_PAST_THE_NAMED_PREDICATES'
        with mock.patch.object(conditional_law, '_source_certificate', return_value=()), \
                mock.patch.object(transition, 'action_mask', side_effect=ValueError(sentinel)):
            refused, control = plan(0), plan(4)
        self.assertEqual([g.code for g in refused.gaps], ['SAVED_MULTIHIT_QUEUED_MEMBER'])
        self.assertEqual([g.code for g in control.gaps], ['CONDITIONAL_PLAN_REFUSED'])
        self.assertEqual(json.loads(control.gaps[0].detail)['reason'], sentinel)
        # (2) the real source gate.
        try:
            conditional_law._source_certificate()
            drift = None
        except ValueError as error:
            drift = str(error)
        real = plan(0)
        if drift is None:
            self.assertEqual([g.code for g in real.gaps], ['SAVED_MULTIHIT_QUEUED_MEMBER'])
        else:
            self.assertRegex(drift, r'^CONSUMER_(DOMAIN|MAPPING)_DRIFT: ')
            self.assertEqual([g.code for g in real.gaps], ['CONDITIONAL_PLAN_REFUSED'])
            self.assertEqual(json.loads(real.gaps[0].detail)['reason'], drift)


class SuspensionPredicateTests(unittest.TestCase):
    """conditional_law's queued-member predicate on host tables (no pins, no JAX)."""
    def test_queued_member_predicate(self):
        from gpu_engine import conditional_law
        party = lambda move:[[move, 0, 0, 0]] + [[1, 0, 0, 0]] * 5
        queued = lambda actor, active, moves:{'queued_actor': actor, 'active': active, 'moves': moves}
        # Moves: 1 Tackle, 2 a [2,5] member, 3 Double Kick (contact_per_hit only), 4 Bonemerang (neither).
        t = {'multihit': {'hits': [0, 0, -1, 0, 0], 'contact_per_hit': [False, False, False, True, False]}}
        self.assertEqual(conditional_law._multihit_flags(t), (False, False, True, True, False))
        self.assertTrue(conditional_law._queued_multihit_reachable(t, queued(1, [0, 0], [party(1), party(2)])))
        self.assertTrue(conditional_law._queued_multihit_reachable(t, queued(0, [0, 0], [party(3), party(1)])))
        # Negative controls: Bonemerang, no queued actor, the wrong seat, a bench member, a table without the group.
        self.assertFalse(conditional_law._queued_multihit_reachable(t, queued(1, [0, 0], [party(1), party(4)])))
        self.assertFalse(conditional_law._queued_multihit_reachable(t, queued(-1, [0, 0], [party(2), party(2)])))
        self.assertFalse(conditional_law._queued_multihit_reachable(t, queued(0, [0, 0], [party(1), party(2)])))
        bench = [[1, 0, 0, 0]] + [[1, 2, 0, 0]] + [[1, 0, 0, 0]] * 4
        self.assertFalse(conditional_law._queued_multihit_reachable(t, queued(1, [0, 0], [party(1), bench])))
        self.assertTrue(conditional_law._queued_multihit_reachable(t, queued(1, [0, 1], [party(1), bench])))
        self.assertFalse(conditional_law._queued_multihit_reachable({}, queued(1, [0, 0], [party(1), party(2)])))
        # K's order (W15 renamed W03b's Psywave refusal to SAVED_RANDOM_POWER_QUEUED_MOVE; W13 added the residual-ties
        # refusal): random power, residual ties, then the W05 multi-hit refusal, all before action_mask.
        source = (ROOT / 'gpu_engine' / 'conditional_law.py').read_text(encoding='utf-8')
        self.assertIn('refuse("SAVED_MULTIHIT_QUEUED_MEMBER"', source)
        self.assertNotIn('refuse("SAVED_RANDOM_POWER_QUEUED_PSYWAVE"', source)
        order = [source.index('refuse("SAVED_RANDOM_POWER_QUEUED_MOVE"'),
                 source.index('refuse(SAVED_RESIDUAL_TIES_NATIVE_ORDER,'),
                 source.index('refuse("SAVED_MULTIHIT_QUEUED_MEMBER"'),
                 source.index('from .transition import action_mask')]
        self.assertEqual(order, sorted(order))


# -------------------------------------------------------------------------------------------------- planners
def _cells(bound, observations):
    """Test-side partition of 0..bound-1 by every declared observation's reading (less_than: the comparison; identity:
    the value): the sorted cell masses."""
    groups = {}
    for value in range(bound):
        key = tuple(value < o.argument if o.kind == 'less_than' else value for o in observations)
        groups[key] = groups.get(key, 0) + 1
    return sorted(Fraction(count, bound) for count in groups.values())


def _multihit_plan(*active):
    """A complete finite_law plan whose only active axes are the named multihit coordinates (one less_than-1 read each:
    two cells)."""
    from gpu_engine.finite_law import Axis, COORDINATES, Observation, Plan
    return Plan(tuple(Axis(name, (Observation('less_than', 1),), ('authored W05 hit-loop reader',)) if name in active
                      else Axis(name, (), inactive_reason='authored inactive consumer') for name, _ in COORDINATES))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(unittest.TestCase):
    """Through the real plan_for_state of both planners on the chance-consumer fixture (W03b's construction). Wave-2
    integration on K (VERDICT-W05-DESIGN Q2): the forty multihit coordinates are registered, so a seat whose closed
    selected set holds a W05 row PLANS and declares exactly its reachable readers, in both speed orders and on either seat
    (MULTIHIT_COORDINATE_UNDECLARED is retired); the count column is the exact 3/8, 3/8, 1/8, 1/8 partition of the
    simulator's sample; an over-cap root refuses as CHANCE_CARDINALITY_CAP; Bonemerang and Tackle still plan and declare
    no multihit reader; Sleep Talk with a callable member declares through the closure; a mis-registered layout, the
    amended contact refusal and a malformed multihit group refuse by name.
    Expected to return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until the pin step refreshes the planners' pins."""
    EXTRA = ('armthrust', 'doublekick', 'bonemerang', 'triplekick', 'twineedle', 'pinmissile')
    POWER = {'armthrust': (15, 100), 'doublekick': (30, 100), 'bonemerang': (50, 90), 'triplekick': (10, 90),
             'twineedle': (25, 100), 'pinmissile': (14, 85)}
    # The multihit columns each member's seat reads on this fixture (no contact ability, no critical group): a [2,5]
    # member the count (0) and hits 3-5's crit / damage (1-6); Twineedle (2 fixed) its hit-2 secondary (11); Triple Kick
    # (3 fixed) hit 3's crit / damage (1, 2) and its hit 2 / 3 accuracy (9, 10); Double Kick (damage_moves.hits 2) none.
    MEMBER_COLUMNS = {'armthrust': set(range(7)), 'pinmissile': set(range(7)), 'twineedle': {11},
                      'triplekick': {1, 2, 9, 10}, 'doublekick': set()}
    BIG = 10 ** 18

    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, damage_moves, future_state, multihit, phase_d_chance
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.dm, cls.mh, cls.mapping = damage_moves, multihit, future_state
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, side0, side1='splash', *, slot1_0=None, slot1_1=None, callable_member=True,
             swap_speed=False, with_multihit=True, per_hit_contact=True, cap=100_000_000, edit=None):
        """side0 / side1: the move each seat's active uses; slot1_0 / slot1_1 put a second move in seat 0's /
        seat 1's slot 1 (the Sleep Talk callable), written before the selected move is placed. Every fixture
        active holds tackle / splash / growl / recover (tests/test_gpu_engine_future_state.py action_fixture),
        and future_state's DUPLICATE_MOVE_ID guard refuses an action whose public move string names more than
        one slot. So, as W03b's PlannerDeclarationTests does, a move the active already holds (seat 0's Tackle
        in slot 0, seat 1's Splash in slot 1) is selected from that slot; any other move is written into slot 0
        and selected there. Each selected move is asserted to occupy exactly one slot, and the actions tuple is
        built from the chosen slots (the planners read the selected move by slot index)."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        for name in self.EXTRA:
            if name not in names:
                names.append(name)
        actions = []
        for seat, move, second in ((0, side0, slot1_0), (1, side1, slot1_1)):
            slots = data['moves'][seat][0]
            if second is not None:
                slots[1] = names.index(second)
            held = [names[m] for m in slots]
            if move in held:
                actions.append(held.index(move))
            else:
                slots[0] = names.index(move)
                actions.append(0)
            held = [names[m] for m in slots]
            self.assertEqual(held.count(move), 1, (seat, held))
        if swap_speed:
            for s in range(2):
                for p in range(6):
                    data['stats'][s][p][5] = 199 if s == 0 else 301
        t = self.table(meta)
        for name, (power, accuracy) in self.POWER.items():
            t['power'][names.index(name)] = power
            t['accuracy'][names.index(name)] = accuracy
        for name in CONTACT_ROWS:
            if name in names:
                t['secondary']['contact'][names.index(name)] = True
        if not callable_member:
            t['sleep_talk']['callable'][names.index('armthrust')] = False
        t['damage_moves'] = {'hits': [self.dm.hit_row(n) for n in names]}
        if with_multihit:
            rows = [None if n == '_none' else {'flags': {'contact': 1} if n in CONTACT_ROWS else {}} for n in names]
            real = self.mh.from_metadata({'vocabulary': {'moves': names}, 'moves': rows})
            t['multihit'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
            if not per_hit_contact:
                t['multihit']['contact_per_hit'] = [False] * len(names)
        if edit is not None:
            edit(t)
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            return planner.plan_for_state(data, None, tuple(actions), t, meta, cap=cap)

    @staticmethod
    def codes(result):
        return [g.code for g in getattr(result, 'gaps', ())]

    @staticmethod
    def multihit_axes(result):
        return [a for a in result.axes if a.coordinate.startswith('multihit.')]

    def active_columns(self, result, seat):
        return {int(a.coordinate.split('.')[2]) for a in self.multihit_axes(result)
                if a.coordinate.startswith(f'multihit.{seat}.') and a.observations}

    @staticmethod
    def axis(result, name):
        return next(a for a in result.axes if a.coordinate == name)

    def test_a_reachable_member_is_registered_in_both_speed_orders_and_seats(self):
        """Registration and partition positives, and the budget negative. Every member plans on either seat in both speed
        orders, the forty multihit axes come in the frozen order, the executing seat declares exactly its row's reachable
        columns and the other seat none; hit 2 keeps its effect.{s}.0 crit declaration. Arm Thrust's cells: the count is
        the exact partition of sample([2,2,2,3,3,3,4,5]) (3/8, 3/8, 1/8, 1/8), each later crit column the 1/16 crit cut,
        each later damage column the sixteen rolls; Twineedle's hit-2 roll the 20 / 40 Serene Grace cuts. One cell fewer
        of budget than the root's cardinality refuses (CHANCE_CARDINALITY_CAP, zero cases); exactly the cardinality plans."""
        for planner in self.planners:
            for swap in (False, True):
                for move, columns in self.MEMBER_COLUMNS.items():
                    for seat in (0, 1):
                        with self.subTest(planner=planner.__name__, swap=swap, move=move, seat=seat):
                            result = (self.plan(planner, move, swap_speed=swap, cap=self.BIG) if seat == 0 else
                                      self.plan(planner, 'tackle', move, swap_speed=swap, cap=self.BIG))
                            self.assertIsInstance(result, planner.ConsumerPlan, result)
                            self.assertEqual(tuple(a.coordinate for a in self.multihit_axes(result)), MULTIHIT_NAMES)
                            self.assertEqual(self.active_columns(result, seat), columns)
                            self.assertEqual(self.active_columns(result, 1 - seat), set())
                            self.assertTrue(self.axis(result, f'effect.{seat}.0').observations)
            with self.subTest(planner=planner.__name__, partition='armthrust'):
                result = self.plan(planner, 'armthrust', cap=self.BIG)
                bounds = dict(MULTIHIT_LAYOUT)
                cells = {a.coordinate: _cells(bounds[a.coordinate], a.observations) for a in self.multihit_axes(result)
                         if a.observations}
                self.assertEqual(cells['multihit.0.0'], sorted([Fraction(3, 8), Fraction(3, 8), Fraction(1, 8),
                                                                Fraction(1, 8)]))
                for column in (1, 3, 5):
                    self.assertEqual(cells[f'multihit.0.{column}'], [Fraction(1, 16), Fraction(15, 16)])
                for column in (2, 4, 6):
                    self.assertEqual(cells[f'multihit.0.{column}'], [Fraction(1, 16)] * 16)
                product = 1
                for masses in cells.values():
                    product *= len(masses)
                self.assertEqual(product, 4 * 2 ** 3 * 16 ** 3)
                cardinality = result.cardinality
                self.assertEqual(cardinality % product, 0)
                refused = self.plan(planner, 'armthrust', cap=cardinality - 1)
                self.assertEqual(self.codes(refused), ['CHANCE_CARDINALITY_CAP'])
                self.assertEqual(refused.gaps[0].detail,
                                 f'required={cardinality}; cap={cardinality - 1}; zero cases emitted')
                self.assertIsInstance(self.plan(planner, 'armthrust', cap=cardinality), planner.ConsumerPlan)
            with self.subTest(planner=planner.__name__, partition='twineedle'):
                result = self.plan(planner, 'twineedle', cap=self.BIG)
                axis = self.axis(result, 'multihit.0.11')
                self.assertEqual(_cells(100, axis.observations), [Fraction(1, 5), Fraction(1, 5), Fraction(3, 5)])

    def test_controls_still_plan(self):
        """Tackle and Bonemerang plan (Bonemerang's second hit keeps its effect.{s}.0 declaration) and declare no multihit
        reader on either seat; a table carrying the contact members does not refuse a root that cannot reach them."""
        for planner in self.planners:
            for swap in (False, True):
                with self.subTest(planner=planner.__name__, swap=swap):
                    tackle = self.plan(planner, 'tackle', swap_speed=swap)
                    self.assertIsInstance(tackle, planner.ConsumerPlan, tackle)
                    bone = self.plan(planner, 'bonemerang', swap_speed=swap)
                    self.assertIsInstance(bone, planner.ConsumerPlan, bone)
                    axis = next(a for a in bone.axes if a.coordinate == 'effect.0.0')
                    self.assertTrue(axis.observations)
                    for result in (tackle, bone):
                        self.assertEqual(tuple(a.coordinate for a in self.multihit_axes(result)), MULTIHIT_NAMES)
                        self.assertFalse(any(a.observations for a in self.multihit_axes(result)))

    def test_sleep_talk_closure(self):
        """Sleep Talk with a callable Arm Thrust declares the called member's columns on the caller's seat (either seat);
        with Arm Thrust not callable, no multihit reader at all."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                own = self.plan(planner, 'sleeptalk', slot1_0='armthrust', cap=self.BIG)
                self.assertIsInstance(own, planner.ConsumerPlan, own)
                self.assertEqual((self.active_columns(own, 0), self.active_columns(own, 1)), (set(range(7)), set()))
                foe = self.plan(planner, 'tackle', 'sleeptalk', slot1_1='armthrust', cap=self.BIG)
                self.assertIsInstance(foe, planner.ConsumerPlan, foe)
                self.assertEqual((self.active_columns(foe, 0), self.active_columns(foe, 1)), (set(), set(range(7))))
                uncalled = self.plan(planner, 'sleeptalk', slot1_0='armthrust', callable_member=False)
                self.assertIsInstance(uncalled, planner.ConsumerPlan, uncalled)
                self.assertFalse(any(a.observations for a in self.multihit_axes(uncalled)))

    def test_amended_contact_refusal(self):
        """The old CONTACT_MULTIHIT refusal is amended, not deleted: a contact row with a multi-hit count that the W05 loop
        does NOT run per hit (contact_per_hit cleared) still refuses the table, even on a Tackle root. Layout negatives:
        finite_law's COORDINATES as each planner reads it, mis-registered (the multihit block or any wave-3..wave-9 tail
        missing, a wrong last bound, the residual_ties block not right before the multihit block, or an extra coordinate
        elsewhere), refuses every root as MULTIHIT_COORDINATE_LAYOUT.
        Malformed-table negatives: a multihit group whose rows are shorter than the vocabulary refuses as INVALID_CONSUMER_DOMAIN."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                self.assertEqual(self.codes(self.plan(planner, 'tackle', per_hit_contact=False)), ['CONTACT_MULTIHIT'])
                self.assertEqual(self.codes(self.plan(planner, 'tackle', with_multihit=False)), ['CONTACT_MULTIHIT'])
                real = tuple(planner.COORDINATES)
                # Wave 3 (W08) delayed_accuracy, Wave 5 (W06) lock_fatigue, Wave 6 (W19) item_pick, Wave 8 (W21) quick_claw + held_extra, Wave 9 (W18) crit_third, Wave 11 (W26) conversion_type.
                later, before_conv = real[-2:], real[:-2]
                third = before_conv[-12:]
                before_third = before_conv[:-12]
                held = before_third[-HELD_WIDTH:]
                item_pick = before_third[-HELD_WIDTH - 2:-HELD_WIDTH]
                fatigue = before_third[-HELD_WIDTH - 4:-HELD_WIDTH - 2]
                last = before_third[-HELD_WIDTH - 6:-HELD_WIDTH - 4]
                tail = before_third[-HELD_WIDTH - 46:-HELD_WIDTH - 6]
                head = before_third[:-HELD_WIDTH - 46]
                residual, before = head[-8:], head[:-8]
                self.assertEqual(third, tuple((f'crit_third.{s}.{h}', 3) for s in range(2) for h in range(1, 7)))
                self.assertEqual(fatigue, (('lock_fatigue.0', 4), ('lock_fatigue.1', 4)))
                self.assertEqual(tail, MULTIHIT_LAYOUT)
                self.assertEqual(last, (('delayed_accuracy.0', 100), ('delayed_accuracy.1', 100)))
                self.assertEqual(held[0], ('quick_claw', 5))
                self.assertEqual(later, CONVERSION_TYPE_LAYOUT)   # Gen 3 batch W26
                self.assertEqual(tuple(name for name, _ in residual), RESIDUAL_TIES_NAMES)
                after_tail = last + fatigue + item_pick + held + third + later
                mutants = {'tail missing': (head + after_tail, 'do not precede the delayed_accuracy'),
                           'wrong last bound': (head + tail[:-1] + ((tail[-1][0], 5),) + after_tail,
                                                'do not precede the delayed_accuracy'),
                           'residual_ties moved': (residual + before + tail + after_tail,
                                                   'do not follow the eight residual_ties'),
                           'extra multihit': ((('multihit.2.0', 8),) + real, 'outside the frozen block'),
                           'delayed_accuracy missing': (head + tail + fatigue + item_pick + held + third + later, 'does not hold the two delayed_accuracy'),
                           'delayed_accuracy first': (head + last + tail + fatigue + item_pick + held + third + later, 'does not hold the two delayed_accuracy'),
                           'extra delayed_accuracy': ((('delayed_accuracy.2', 100),) + real, 'outside the frozen tail'),
                           'lock_fatigue missing': (head + tail + last + item_pick + held + third + later, 'does not hold the two lock_fatigue'),
                           'lock_fatigue before multihit': (head + fatigue + tail + last + item_pick + held + third + later,
                                                            'does not hold the two lock_fatigue'),
                           'extra lock_fatigue': ((('lock_fatigue.2', 4),) + real, 'outside the frozen tail'),
                           'held tail missing': (head + tail + last + fatigue + item_pick + third + later, 'does not hold quick_claw'),
                           'crit_third missing': (before_third + later, 'does not hold the twelve crit_third'),
                           'wrong last crit_third bound': (before_third + third[:-1] + ((third[-1][0], 16),) + later,
                                                           'does not hold the twelve crit_third'),
                           'extra crit_third': ((('crit_third.2.1', 3),) + real, 'crit_third coordinate outside the tail'),
                           'conversion_type missing': (before_conv, 'does not end with the two conversion_type'),
                           'extra conversion_type': ((('conversion_type.2', 12252240),) + real, 'conversion_type coordinate outside the tail')}
                for label, (coordinates, message) in mutants.items():
                    with self.subTest(layout=label), mock.patch.object(planner, 'COORDINATES', coordinates):
                        refused = self.plan(planner, 'tackle')
                        self.assertEqual(self.codes(refused), ['MULTIHIT_COORDINATE_LAYOUT'])
                        self.assertIn(message, refused.gaps[0].detail)
                self.assertIsInstance(self.plan(planner, 'tackle'), planner.ConsumerPlan)

                def short_hits(t):
                    t['multihit']['hits'] = t['multihit']['hits'][:1]

                def short_contact(t):
                    t['multihit']['contact_per_hit'] = t['multihit']['contact_per_hit'][:1]
                self.assertEqual(self.codes(self.plan(planner, 'armthrust', edit=short_hits, cap=self.BIG)),
                                 ['INVALID_CONSUMER_DOMAIN'])
                self.assertEqual(self.codes(self.plan(planner, 'tackle', edit=short_contact)), ['INVALID_CONSUMER_DOMAIN'])


class PlannerPredicateTests(unittest.TestCase):
    """The per-seat predicate and the registration on host tables, and the ordinary native step's refusal of an active
    multihit consumer (no pins, no JAX)."""
    def test_seats_and_count(self):
        from gpu_engine import chance_consumers, finite_law, ordinary_law as law, phase_d_chance
        from test_gpu_engine_gen3_w03b_ordinary import _stub, _values
        # Moves: 1 Tackle, 2 a [2,5] member, 3 Double Kick, 4 Bonemerang.
        t = {'multihit': {'hits': [0, 0, -1, 0, 0], 'contact_per_hit': [False, False, False, True, False]},
             'damage_moves': {'hits': [1, 1, -1, 2, 2]}}
        names = [name for name, _ in finite_law.COORDINATES]
        self.assertEqual(tuple(finite_law.COORDINATES[55:95]), MULTIHIT_LAYOUT)
        self.assertEqual(tuple(names[47:55]), RESIDUAL_TIES_NAMES)
        self.assertEqual(names[95:97], ['delayed_accuracy.0', 'delayed_accuracy.1'])                                 # W08
        self.assertEqual(tuple(names[97:99]), ('lock_fatigue.0', 'lock_fatigue.1'))                                  # W06
        self.assertEqual(tuple(finite_law.COORDINATES[99:101]), (('item_pick.0', 60), ('item_pick.1', 60)))          # W19
        self.assertEqual(names[101], 'quick_claw')                                                                   # W21
        self.assertEqual(tuple(finite_law.COORDINATES[132:144]),
                         tuple((f'crit_third.{s}.{h}', 3) for s in range(2) for h in range(1, 7)))                   # W18
        self.assertEqual(tuple(finite_law.COORDINATES[144:146]), CONVERSION_TYPE_LAYOUT)                             # W26
        self.assertEqual(names[146:], ['bounce_accuracy.0', 'bounce_accuracy.1'])                                    # W27
        self.assertEqual(tuple(finite_law.MULTIHIT_COORDINATES), MULTIHIT_NAMES)
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner._multihit_seats(t, [{2}, set()]), ((2,), ()))
                self.assertEqual(planner._multihit_seats(t, [{1, 4}, {3, 1}]), ((), (3,)))
                self.assertEqual(planner._multihit_seats(t, [{4}, {4}]), ((), ()))
                self.assertEqual(planner._multihit_seats({}, [{2}, {3}]), ((), ()))
                self.assertEqual([planner._multihit_count(t, m) for m in range(5)], [False, False, True, True, True])
                self.assertEqual(planner.MULTIHIT_LAYOUT_REFUSAL, 'MULTIHIT_COORDINATE_LAYOUT')
                self.assertEqual(tuple(planner.MULTIHIT_COORDINATES), MULTIHIT_LAYOUT)
                self.assertIsNone(planner._multihit_layout_problem())
                source = Path(planner.__file__).read_text(encoding='utf-8')
                closure_end = source.index('changed = before != tuple(tuple(sorted(x)) for x in selected)')
                predicate = source.index('multihit_seats = _multihit_seats(t, selected)')
                self.assertGreater(predicate, closure_end)
                self.assertNotIn('refuse("MULTIHIT_COORDINATE_UNDECLARED"', source)
                self.assertIn("return refuse('CONTACT_MULTIHIT'", source)
                self.assertIn('return refuse(MULTIHIT_LAYOUT_REFUSAL, layout)', source)
        # Unsupported native: the version-1 ordinary step names six chance fields; multihit is JAX-only, so an active
        # multihit axis refuses by name (never a silent strip), and an inactive one leaves the six-field request.
        fields = finite_law.chance_fields(_values())
        self.assertEqual(fields['multihit'], [[0] * 20] * 2)
        self.assertEqual(law.MULTIHIT_REFUSAL, 'ORDINARY_NATIVE_MULTIHIT_CONSUMER')
        self.assertIn('multihit', law.JAX_ONLY_CHANCE)
        self.assertNotIn('multihit', law.NATIVE_STEP_CHANCE)
        self.assertEqual(law._multihit_consumers(_multihit_plan()), ())
        request = law._native_request(_stub(_multihit_plan()), fields)
        self.assertEqual(tuple(request['chance']), law.NATIVE_STEP_CHANCE)
        for active in (('multihit.0.0',), ('multihit.1.11',), ('multihit.0.0', 'multihit.1.12')):
            with self.subTest(active=active):
                plan = _multihit_plan(*active)
                self.assertEqual(law._multihit_consumers(plan), active)
                refined = law.refine(plan, [], cap=4 ** len(active))
                self.assertEqual(law._multihit_consumers(refined), active)
                with self.assertRaisesRegex(ValueError, '^ORDINARY_NATIVE_MULTIHIT_CONSUMER: ' + ','.join(active) + '$'):
                    law._native_request(_stub(refined), fields)


# ------------------------------------------------------------------------------------- state mapping and mirrors
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FutureStateTests(unittest.TestCase):
    def test_policy_and_refusal(self):
        from gpu_engine import future_state as f
        from test_gpu_engine_future_state import FAKE, fixture
        self.assertEqual(f.MULTIHIT_FIELD, 'multihit_draws')
        self.assertIn('multihit', f.FIELD_POLICY['multihit_draws'])
        self.assertIn('multihit', f.NATIVE_PATHS['multihit_draws'][0])
        self.assertEqual(f.SHAPES['multihit_draws'], (2, 20))
        data, meta = fixture()
        data['multihit_draws'][1][3] = 5
        refused = f.native_input_from_jax(data, None, meta, module=FAKE)
        self.assertIsInstance(refused, f.Refused)
        self.assertIn('MULTIHIT_DRAWS_UNREPRESENTED', {g.code for g in refused.gaps})
        data['multihit_draws'][1][3] = 0
        control = f.native_input_from_jax(data, None, meta, module=FAKE)
        self.assertNotIn('MULTIHIT_DRAWS_UNREPRESENTED', {g.code for g in getattr(control, 'gaps', ())})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MirrorTests(unittest.TestCase):
    def test_fidelity_tape_matches_the_stream_and_replays_the_saved_copy(self):
        import jax.numpy as j
        from gpu_engine import fidelity, transition
        from gpu_engine.state import empty_state
        self.assertEqual((fidelity.MULTIHIT_SALT, fidelity.MULTIHIT_BOUNDS), (MULTIHIT_SALT, MULTIHIT_BOUNDS))
        state = empty_state(1, seed=11)
        sampled = np.asarray(transition.sample_chance_inputs(state).multihit)[0].tolist()
        self.assertEqual(fidelity.chance_tape(state, 0, 0)['multihit'], sampled)
        saved = np.arange(40, dtype=np.int32).reshape(1, 2, 20) % np.asarray(MULTIHIT_BOUNDS, np.int32)
        paused = state._replace(pending_residual=j.ones(1, bool), multihit_draws=j.asarray(saved))
        self.assertEqual(fidelity.chance_tape(paused, 0, 1)['multihit'], saved[0].tolist())

    def test_v2e_constants(self):
        from gpu_engine import v2e_regress
        self.assertEqual((v2e_regress.MULTIHIT_SALT, v2e_regress.MULTIHIT_BOUNDS), (MULTIHIT_SALT, MULTIHIT_BOUNDS))
        self.assertEqual(v2e_regress.MULTIHIT_DRAWS, 'state.multihit_draws')


# ============================================================================ W05 amendment (VERDICT-W05 F1, F2, Twineedle)
MALE_FEMALE = {'gender': [((0, 0), 1), ((1, 0), 2)]}     # infatuation.apply: opposite M (1) / F (2)


def status(side, value):
    return {'status': [((side, 0), value)]}


def ability(side, value):
    return {'ability': [((side, 0), value)]}


def item(side, value):
    return {'item': [((side, 0), value)]}


def foe_moves(move):
    return {'moves': [((1, 0, 0), move)]}


class _Amend(W05Harness):
    def references(self, lanes, **chance):
        """Per-lane single-hit losses (the same lanes through the table with no multihit rows: each move one ordinary
        hit), measured from each lane's starting target HP."""
        state = self.build(lanes)
        start = self.at(state, 'hp', 1)
        out = self.play(state, self.chance(len(lanes), **chance), table=self.single_hit_table())
        return (start - self.at(out, 'hp', 1)).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MentalHerbBetweenHitsTests(_Amend, unittest.TestCase):
    def test_cute_charm_and_mental_herb_at_each_hits_update(self):
        """F1 (data/mods/gen3/abilities.ts:18-26 Cute Charm; data/mods/gen4/items.ts:303-319 Mental Herb; the per-hit
        Update data/mods/gen3/scripts.ts:472). Arm Thrust, two hits (col0 0); a male user holding Mental Herb, a female
        Cute Charm target; hit 1's contact roll is phazing[0], hit 2's multihit col 12 (< 20 infatuates).
        0 both succeed: infatuated at hit 1, the herb cures it AND is consumed at hit 1's Update, hit 2 infatuates again:
          the move ends infatuated with no herb (before the amendment: the herb cured the single relation after the move);
        1 first only: cured at hit 1's Update, herb gone, not infatuated;
        2 failed first, second succeeds: cured at hit 2's Update, herb gone;
        3 neither: herb kept;
        4 same gender (both male), both rolls 0: no relation, herb kept;
        5 behind a 200-HP Substitute, both rolls 0: no contact event, herb kept;
        6 target at 50: hit 1 (28) infatuates and the herb is consumed, hit 2 (22) KOs the target and infatuates again (a
          KO of the ability holder still triggers, secondary.apply_contact); the source is still installed (infatuation.py
          source_inactive), so the relation stays;
        7 no herb, both rolls 0: infatuated at hit 1; hit 2 finds the volatile present (no second application)."""
        from gpu_engine.state import ATTRACT
        herb, charm = item(0, MENTALHERB), ability(1, CUTECHARM)
        base = merge(MALE_FEMALE, herb, charm)
        same = merge({'gender': [((0, 0), 1), ((1, 0), 1)]}, herb, charm)
        lanes = [(ARMTHRUST, base)] * 4 + [(ARMTHRUST, same), (ARMTHRUST, merge(base, sub(200))),
                                           (ARMTHRUST, merge(base, hp(target=50))), (ARMTHRUST, merge(MALE_FEMALE, charm))]
        hit1 = [0, 0, 59, 59, 0, 0, 0, 0]
        hit2 = [0, 59, 0, 59, 0, 0, 0, 0]
        out = self.play(self.build(lanes), self.chance(8, mh=multihit_rows(8, {0: 0, 12: hit2}), phazing=hit1))
        attracted = ((np.asarray(out.volatile)[:, 0, 0] & np.uint32(ATTRACT)) != 0).tolist()
        self.assertEqual(attracted, [True, False, False, False, False, False, True, True])
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, 0, 0, MENTALHERB, MENTALHERB, MENTALHERB, 0, 0])
        source = self.at(out, 'attract_source', 0).tolist()
        self.assertEqual([source[i] for i in (0, 6, 7)], [0, 0, 0])
        self.assertEqual([source[i] for i in (1, 2)], [-1, -1])        # the herb's cure clears the recorded source
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [320 - 2 * ARM_THRUST] * 5 + [320, 0, 320 - 2 * ARM_THRUST])
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist()[5], 200 - 2 * ARM_THRUST)
        self.assertEqual(self.update_counts(8), [2] * 8)
        # The target never holds a relation (Cute Charm infatuates the attacker).
        self.assertFalse(((np.asarray(out.volatile)[:, 1, 0] & np.uint32(ATTRACT)) != 0).any())

    def test_the_post_move_update_and_its_source_test_are_kept(self):
        """The separate post-move infatuation Update (transition.py, after recoil, source_update=_move_action_ran) is
        kept, and the per-hit one passes its own `ran` mask as the source test (source code, no JAX trace needed)."""
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        start = source.index('def _w05_update(')
        body = source[start:source.index('\ndef ', start + 1)]
        self.assertIn('_infatuation_update=True', body)
        self.assertIn('_source_update=eligible', body)
        self.assertNotIn('_infatuation_update=False', body)
        self.assertIn('work=infatuation.update(work,table.infatuation,eligible=live & move_context,'
                      'source_update=_move_action_ran,', source)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TwineedleRowTests(_Amend, unittest.TestCase):
    def test_effects_row_equals_the_module_row(self):
        from gpu_engine import multihit, secondary
        self.assertEqual(secondary.EFFECTS['twineedle'], (20, self.m.PSN, False, False))
        self.assertEqual({name: secondary.EFFECTS[name] for name in multihit.SECONDARY_ROWS}, multihit.SECONDARY_ROWS)
        self.assertEqual((int(self.table.secondary.chance[TWINEEDLE]), int(self.table.secondary.status[TWINEEDLE])),
                         (20, self.m.PSN))
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        self.assertNotIn('_w05_sec', source)
        self.assertIn('eligible=_ev.reaches_target', source)
        self.assertIn('multihit_rules.secondary_event(', source)          # the per-hit event selector is kept

    def test_poison_is_never_applied_twice(self):
        """The target holds Lum (consumed at its first status, secondary.after_status_event), so a second application
        is visible. 0 hit 1's roll 0, hit 2's 99: poisoned, cured, berry gone, NOT poisoned again (a post-move re-run of
        the row, which reads secondary[0] = 0 against the last, real hit, would poison it); 1 hit 2's roll 0 as well:
        hit 2 poisons the berry-less target (one application per hit); 2 neither: berry kept; 3 the single-hit table
        (no multihit rows): Twineedle is an ordinary move with its EFFECTS row, secondary[0] 0 poisons once (Lum)."""
        lum = item(1, LUM)
        lanes = [(TWINEEDLE, lum)] * 4
        mh = multihit_rows(4, {11: [99, 0, 99, 99]})
        chance = self.chance(4, mh=mh, secondary=[0, 0, 99, 0])
        state = self.build(lanes)
        out = self.play(state, chance)
        # Read the draw recorder BEFORE the second play. play() empties it (del self.drawn[:]) and the
        # single-hit table (multihit None) never reaches multihit.secondary_event (transition.py's W05 block is guarded by
        # `table.multihit is not None`), so reading it after `single` saw an empty recorder (all False), not this play.
        drawn = self.drawn_by_hit(4)
        single = self.play(state, chance, table=self.single_hit_table())
        self.assertEqual(self.drawn, [])       # the single-hit table records no per-hit Twineedle draw
        m = self.m
        self.assertEqual(self.at(out, 'status', 1).tolist()[:3], [m.NONE, m.PSN, m.NONE])
        self.assertEqual(self.at(out, 'item', 1).tolist()[:3], [0, 0, LUM])
        # Lane 1 ends poisoned: the residual's floor(320 / 8) (mechanics.major_status_residual) comes off too.
        self.assertEqual(self.at(out, 'hp', 1).tolist()[:3], [320 - 2 * TWINEEDLE_HIT, 320 - 2 * TWINEEDLE_HIT - PSN_TICK,
                                                               320 - 2 * TWINEEDLE_HIT])
        self.assertEqual((int(self.at(single, 'status', 1)[3]), int(self.at(single, 'item', 1)[3])), (m.NONE, 0))
        # Both hits draw on every lane (sim/battle-actions.ts:1398-1403 rolls random(100) whatever the target's status;
        # lane 0's hit 2 and lane 2's hits draw and fail or miss the chance, lane 1's hit 2 lands on the cured target).
        self.assertEqual(drawn[1][:3].tolist(), [True] * 3)
        self.assertEqual(drawn[2][:3].tolist(), [True] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PinchBerryResidualTests(_Amend, unittest.TestCase):
    def test_ganlon_and_apicot_crossing_mid_loop_give_later_hits_no_boost(self):
        """Gen 3 pinch berries are residual (data/mods/gen3/items.ts:13-23 apicot, :102-112 ganlon: onUpdate removed,
        onResidual order 10 sub 4). 0 Ganlon at 160: Arm Thrust x5 (28 each) crosses 80 (a quarter) after hit 3, and
        hits 4-5 still deal 28 (no early Def +1): 20 left; the berry is eaten at the residual (Def +1, item gone). 1 the
        same without the berry. 2 Apicot at 90: Icicle Spear x5 (Special) crosses 80 after hit 1, every hit the same
        (no early SpD +1); eaten at the residual (SpD +1). 3 the same without the berry."""
        lanes = [(ARMTHRUST, merge(hp(target=160), item(1, GANLON))), (ARMTHRUST, hp(target=160)),
                 (ICICLESPEAR, merge(hp(target=90), item(1, APICOT))), (ICICLESPEAR, hp(target=90))]
        one = self.references(lanes)
        self.assertEqual(one[:2], [ARM_THRUST] * 2)
        state = self.build(lanes)
        out = self.play(state, self.chance(4))
        start = self.at(state, 'hp', 1)
        loss = (start - self.at(out, 'hp', 1)).tolist()
        self.assertEqual(loss, [5 * h for h in one])
        self.assertEqual(loss[0], loss[1])
        self.assertEqual(loss[2], loss[3])
        self.assertLessEqual(160 - 3 * ARM_THRUST, 320 // 4)
        self.assertLessEqual(90 - one[2], 320 // 4)
        boosts = np.asarray(out.boosts)[:, 1, 0]
        self.assertEqual(boosts[:, 1].tolist(), [1, 0, 0, 0])            # Def (items.PINCH_STAGES ganlonberry 1)
        self.assertEqual(boosts[:, 3].tolist(), [0, 0, 1, 0])            # SpD (apicotberry 3)
        self.assertEqual(self.at(out, 'item', 1).tolist(), [0, 0, 0, 0])
        self.assertEqual(self.update_counts(4), [5] * 4)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MidLoopStatusModifierTests(_Amend, unittest.TestCase):
    def test_guts_burn_lum_synchronize_and_marvel_scale(self):
        """traits.attack_modifier / defense_modifier and gen3_damage's burn re-read the CURRENT status per hit
        (transition.py hit loop; combat.py). Arm Thrust x5 (col0 7) against Flame Body (hit 1's roll phazing[0] 0 burns
        the attacker): 0 Guts: hits 2-5 at Guts x1.5 with no burn halving; 1 no Guts: hits 2-5 burned (halved); 2 Guts,
        no proc: 5 ordinary hits; 3 no Guts holding Lum: the burn is cured at once (secondary.after_status_event), all
        five hits ordinary. Twineedle x2 (secondary[0] 0 poisons the target on hit 1): 4 a Guts user against
        Synchronize (the poison is reflected to the user, so hit 2 is at Guts x1.5); 5 the same without Guts; 6 against
        Marvel Scale (hit 2 meets Def x1.5); 7 Marvel Scale, no poison. References: one hit through the single-hit table
        with the status already in place."""
        m = self.m
        flame, sync, scale = ability(1, FLAMEBODY), ability(1, SYNCHRONIZE), ability(1, MARVELSCALE)
        guts = ability(0, GUTS)
        lanes = [(ARMTHRUST, merge(guts, flame)), (ARMTHRUST, flame), (ARMTHRUST, merge(guts, flame)),
                 (ARMTHRUST, merge(flame, item(0, LUM))), (TWINEEDLE, merge(guts, sync)), (TWINEEDLE, sync),
                 (TWINEEDLE, scale), (TWINEEDLE, scale)]
        ref = self.references([(ARMTHRUST, merge(guts, status(0, m.BRN))), (ARMTHRUST, status(0, m.BRN)),
                               (TWINEEDLE, merge(guts, status(0, m.PSN))),
                               (TWINEEDLE, merge(scale, status(1, m.PSN)))])
        guts_burned, burned, guts_tw, scale_tw = ref
        # The Marvel Scale reference target is poisoned before the step: its residual tick is not hit damage.
        scale_tw -= PSN_TICK
        self.assertGreater(guts_burned, ARM_THRUST)
        self.assertLess(burned, ARM_THRUST)
        self.assertGreater(guts_tw, TWINEEDLE_HIT)
        self.assertLess(scale_tw, TWINEEDLE_HIT)
        out = self.play(self.build(lanes), self.chance(8, phazing=[0, 0, 59, 0, 59, 59, 59, 59],
                                                        secondary=[99, 99, 99, 99, 0, 0, 0, 99]))
        d, tw, p = ARM_THRUST, TWINEEDLE_HIT, PSN_TICK
        # Lanes 4-6 end with a poisoned target: the end-of-turn residual takes floor(320 / 8) more.
        self.assertEqual(self.loss(out), [d + 4 * guts_burned, d + 4 * burned, 5 * d, 5 * d,
                                          tw + guts_tw + p, 2 * tw + p, tw + scale_tw + p, 2 * tw])
        self.assertEqual(self.at(out, 'status', 0).tolist(),
                         [m.BRN, m.BRN, m.NONE, m.NONE, m.PSN, m.PSN, m.NONE, m.NONE])
        self.assertEqual(self.at(out, 'status', 1).tolist()[4:], [m.PSN, m.PSN, m.PSN, m.NONE])
        self.assertEqual(int(self.at(out, 'item', 0)[3]), 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LaterHitAndCounterTests(_Amend, unittest.TestCase):
    def test_hits_four_and_five_mutate_independently_and_counter_reads_the_last_qualifying_hit(self):
        """Arm Thrust x5 into Counter (side 1, priority -5): hit 4 reads crit col 3 / roll col 4, hit 5 crit col 5 / roll
        col 6 (multihit.hit_rolls, 2h-5 / 2h-4). 0 none; 1 hit 4 crits; 2 hit 5 crits; 3 hit 4 rolls 0 (85%); 4 hit 5
        rolls 0. Counter replies twice the LAST hit that reached the Pokemon (transition.py :2003, last write wins;
        data/mods/gen3/moves.ts counter): 2d, 2d, 2 crit, 2d, 2 low. 5 a 200-HP Substitute takes all five: nothing reached
        the Pokemon, Counter fails. 6 Mirror Coat against the physical hits fails. 7 Icicle Spear x5 (Special), hit 5's
        roll 0, into Mirror Coat: twice the low last hit."""
        counter, coat = foe_moves(COUNTER), foe_moves(MIRRORCOAT)
        lanes = [(ARMTHRUST, counter)] * 5 + [(ARMTHRUST, merge(counter, sub(200))), (ARMTHRUST, coat),
                                              (ICICLESPEAR, coat)]
        refs = self.build([(ARMTHRUST, {}), (ICICLESPEAR, {})])
        single = self.single_hit_table()
        plain = self.loss(self.play(refs, self.chance(2), table=single))
        crit = self.loss(self.play(refs, self.chance(2, crit=0), table=single))
        low = self.loss(self.play(refs, self.chance(2, roll=0), table=single))
        d, dc, dl = plain[0], crit[0], low[0]
        ice, ice_low = plain[1], low[1]
        self.assertEqual(d, ARM_THRUST)
        self.assertGreater(dc, d)
        self.assertLess(dl, d)
        self.assertLess(ice_low, ice)
        cols = {3: [15, 0, 15, 15, 15, 15, 15, 15], 4: [15, 15, 15, 0, 15, 15, 15, 15],
                5: [15, 15, 0, 15, 15, 15, 15, 15], 6: [15, 15, 15, 15, 0, 15, 15, 0]}
        out = self.play(self.build(lanes), self.chance(8, mh=multihit_rows(8, cols)))
        self.assertEqual(self.at(out, 'hp', 1).tolist(),
                         [320 - 5 * d, 320 - 4 * d - dc, 320 - 4 * d - dc, 320 - 4 * d - dl, 320 - 4 * d - dl,
                          320, 320 - 5 * d, 320 - 4 * ice - ice_low])
        self.assertEqual(self.at(out, 'hp', 0).tolist(),
                         [320 - 2 * d, 320 - 2 * d, 320 - 2 * dc, 320 - 2 * d, 320 - 2 * dl, 320, 320, 320 - 2 * ice_low])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PressureTests(_Amend, unittest.TestCase):
    def test_pressure_charges_once_outside_the_loop(self):
        """Pressure (pressure.cost; transition.py PP charge before the loop, the Sleep Talk caller's extra after the call,
        data/mods/gen3/scripts.ts:198-210). Against Pressure: 0 five hits; 1 an early stop (target at 30: two hits); 2 a
        first-roll miss (evasion +1, roll 99); all three pay 2 PP on Arm Thrust's slot. 3 an asleep Sleep Talk user
        calling Arm Thrust: Sleep Talk's slot pays 1 + 1, the called slot nothing. Without Pressure: 4 Arm Thrust pays 1;
        5 the Sleep Talk caller pays 1."""
        m = self.m
        pressure = ability(1, PRESSURE)
        asleep = {'status': [((0, 0), m.SLP)], 'status_counter': [((0, 0), 5)], 'moves': [((0, 0, 1), ARMTHRUST)]}
        lanes = [(ARMTHRUST, pressure), (ARMTHRUST, merge(pressure, hp(target=30))),
                 (ARMTHRUST, merge(pressure, {'boosts': [((1, 0, 6), 1)]})), (SLEEPTALK, merge(pressure, asleep)),
                 (ARMTHRUST, {}), (SLEEPTALK, asleep)]
        out = self.play(self.build(lanes), self.chance(6, accuracy=[0, 0, 99, 0, 0, 0]))
        pp = np.asarray(out.pp)[:, 0, 0]
        self.assertEqual(pp[:, 0].tolist(), [8, 8, 8, 8, 9, 9])
        self.assertEqual(pp[[3, 5], 1].tolist(), [10, 10])
        self.assertEqual(self.loss(out), [5 * ARM_THRUST, 320, 0, 5 * ARM_THRUST, 5 * ARM_THRUST, 5 * ARM_THRUST])
        self.assertEqual(self.update_counts(6), [5, 2, 0, 5, 5, 5])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RepeatedSuspensionColumnTests(_Amend, unittest.TestCase):
    """Two suspensions in a row. Lanes: side 0's party all Baton Pass; side 1's queued move: 0 Triple Kick (accuracy
    and contact columns), 1 Arm Thrust (damage columns), 2 Arm Thrust (contact column), 3 Tackle (control). Side 0's
    party holds Static in lanes 0 and 2 (the queued move's hit-2 contact roll, col 12 < 20, paralyses side 1).
    Pause 1 saves A; resume 1 gets the contradicting fresh B and must replay A. Then the entrant Baton Passes again:
    pause 2 saves C (= B's values); resume 2 gets the fresh D (= A's values) and must replay C."""
    A = {0: {9: 0, 10: 99, 12: 0}, 1: {1: 0, 4: 0}, 2: {0: 0, 12: 0}}
    B = {0: {9: 99, 10: 0, 12: 59}, 1: {1: 15, 4: 15}, 2: {0: 0, 12: 59}}

    def stream(self, spec):
        mh = multihit_rows(4)
        for lane, cols in spec.items():
            for col, value in cols.items():
                mh[lane, 1, col] = value
        return mh

    def test_saved_contact_damage_and_accuracy_columns_replay_through_two_suspensions(self):
        import jax.numpy as j
        m = self.m
        static_party = {'ability': [((0, p), STATIC) for p in range(6)]}
        lanes = [(BATONPASS, merge(foe_moves(TRIPLEKICK), static_party)), (BATONPASS, foe_moves(ARMTHRUST)),
                 (BATONPASS, merge(foe_moves(ARMTHRUST), static_party)), (BATONPASS, foe_moves(TACKLE))]
        refs = self.build([(ARMTHRUST, {})])
        single = self.single_hit_table()
        d = self.loss(self.play(refs, self.chance(1), table=single))[0]
        dc = self.loss(self.play(refs, self.chance(1, crit=0), table=single))[0]
        dl = self.loss(self.play(refs, self.chance(1, roll=0), table=single))[0]
        a, b = self.stream(self.A), self.stream(self.B)
        self.assertTrue((a[:3] != b[:3]).any(axis=(1, 2)).all())
        paused = self.play(self.build(lanes), self.chance(4, mh=a))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True] * 4)
        np.testing.assert_array_equal(np.asarray(paused.multihit_draws), a)
        resumed = self.play(paused, self.chance(4, mh=b), actions=[[4, 0]] * 4)
        self.assertFalse(np.asarray(resumed.pending_residual).any())
        self.assertEqual(np.asarray(resumed.active)[:, 0].tolist(), [1] * 4)
        a1, b1, _ = TRIPLE_KICK
        # A: Triple Kick hits twice (col 9 passes, col 10 fails) and hit 2's contact paralyses; Arm Thrust hit 3 crits
        # (col 1) and hit 4 rolls 0 (col 4); lane 2's hit-2 contact paralyses.
        self.assertEqual(np.asarray(resumed.hp)[:, 0, 1].tolist(),
                         [320 - a1 - b1, 320 - 3 * d - dc - dl, 320 - 2 * d, 320 - 46])
        self.assertEqual(self.at(resumed, 'status', 1).tolist(), [m.PAR, m.NONE, m.PAR, m.NONE])
        self.assertEqual(np.asarray(resumed.multihit_draws).tolist(), np.zeros((4, 2, 20), int).tolist())
        # Second suspension: C = B's values saved, D = A's values fresh.
        c, dstream = b, a
        paused2 = self.play(resumed, self.chance(4, mh=c))
        self.assertEqual(np.asarray(paused2.pending_residual).tolist(), [True] * 4)
        np.testing.assert_array_equal(np.asarray(paused2.multihit_draws), c)
        resumed2 = self.play(paused2, self.chance(4, mh=dstream), actions=[[4, 0]] * 4)
        active = np.asarray(resumed2.active)[:, 0]
        self.assertEqual(active.tolist(), [0] * 4)       # state.bench_indices: action 4 from active 1 is party slot 0
        # C: Triple Kick's hit 2 fails (col 9 99): one hit; Arm Thrust five ordinary hits; lane 2 two hits.
        self.assertEqual(np.asarray(resumed2.hp)[:, 0, 0].tolist(), [320 - a1, 320 - 5 * d, 320 - 2 * d, 320 - 46])
        # Negative control: the second saved copy replaced by D makes the queued moves follow D.
        swapped = self.play(paused2._replace(multihit_draws=j.asarray(dstream)), self.chance(4, mh=c),
                            actions=[[4, 0]] * 4)
        self.assertEqual(np.asarray(swapped.hp)[:, 0, 0].tolist(),
                         [320 - a1 - b1, 320 - 3 * d - dc - dl, 320 - 2 * d, 320 - 46])


if __name__ == '__main__':
    unittest.main()
