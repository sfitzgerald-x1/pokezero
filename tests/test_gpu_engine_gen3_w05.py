"""Gen 3 batch W05 (M01 multi-hit wire): Arm Thrust, Barrage, Bone Rush, Bullet Seed, Comet Punch, Double Slap, Fury
Attack, Fury Swipes, Icicle Spear, Pin Missile, Rock Blast, Spike Cannon, Triple Kick and Twineedle through the real step,
with Double Kick's per-hit contact and Bonemerang's unchanged second hit.

Engine changes under test (the module gpu_engine/multihit.py is batch M01-mod's, frozen, tested in
tests/test_gpu_engine_gen3_multihit.py):
- gpu_engine/transition.py: MoveTable.multihit / held_extra (appended, default None); ChanceInputs.multihit [B,2,20]
  (appended, salt 2645751), resumed from and saved to BattleState.multihit_draws like random_power_draws; the W05 hit loop
  (hits 2-5) after the Bonemerang block, with per-hit secondary (Twineedle), DamagingHit (contact abilities, Color
  Change) and Update (`_w05_update`); the post-move secondaries.apply / apply_contact / apply_color_change exclude W05
  lanes;
- gpu_engine/damage_moves.py: `hits` is the multihit count (2 / 3 fixed, -1 = [2,5]), Bonemerang and Double Kick 2;
- gpu_engine/chance_consumers.py and gpu_engine/phase_d_chance.py: a seat whose closed selected set holds a W05 row is
  refused whole (MULTIHIT_COORDINATE_UNDECLARED); the CONTACT_MULTIHIT table refusal is amended, not deleted;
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

Planner tests (PlannerTests, SuspensionPlannerTests.test_plan_for_suspension_refuses_a_queued_member) go through the real
plan_for_state / plan_for_suspension and return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT / CONDITIONAL_PLAN_REFUSED
until the integration session refreshes the planners' source and domain pins for this batch's edits.
"""
import ast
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
ABILITIES = ['_none', 'roughskin', 'static', 'effectspore', 'colorchange', 'shielddust', 'thickfat']
ROUGHSKIN, STATIC, EFFECTSPORE, COLORCHANGE, SHIELDDUST, THICKFAT = range(1, 7)
ITEMS = ['_none', 'leftovers', 'lumberry']
LUM = 2
N = 8
# data/mods/gen3/scripts.ts:420.
HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)
# The allocation row (WAVE-PLAN-v3 section 4): salt and per-column bounds of ChanceInputs.multihit.
MULTIHIT_SALT = 2645751
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
# Per-hit literals (module docstring arithmetic).
ARM_THRUST = 28
TRIPLE_KICK = (20, 36, 54)
TWINEEDLE_HIT = 23
BARRAGE_HIT = 21
BONEMERANG_HIT = 44
ROUGH = 320 // 16      # Rough Skin: max(1, baseMaxhp / 16) (secondary.apply_contact)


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
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40)]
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
    def test_multihit_draws_is_the_last_battle_state_field(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        state = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in state.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual(fields[-2:], ['random_power_draws', 'multihit_draws'])
        self.assertEqual(fields.count('multihit_draws'), 1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import damage_moves, multihit, transition
        cls.t, cls.dm, cls.mh = transition, damage_moves, multihit
        cls.table = transition.tables_from_metadata(transition_metadata())

    def test_appended_fields(self):
        self.assertEqual(self.t.MoveTable._fields[-2:], ('multihit', 'held_extra'))
        self.assertIsNone(self.t.MoveTable._field_defaults['multihit'])
        self.assertIsNone(self.t.MoveTable._field_defaults['held_extra'])
        self.assertEqual(self.t.ChanceInputs._fields[-2:], ('random_power', 'multihit'))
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
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [320 - 2 * TWINEEDLE_HIT] * 4 + [320, 320 - TWINEEDLE_HIT,
                                                                                        320 - TWINEEDLE_HIT, 320 - 46])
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
        queued Tackle (lane 4) is not refused for it. Expected to return CONDITIONAL_PLAN_REFUSED (CONSUMER_DOMAIN_DRIFT)
        until the integration session refreshes conditional_law's kernel pins."""
        from gpu_engine import conditional_law
        paused = self.pause()
        meta = transition_metadata()
        refused = conditional_law.plan_for_suspension(paused, 0, (4, 0), self.table, meta, certificate=None,
                                                      cap=10 ** 15)
        self.assertEqual([g.code for g in refused.gaps], ['SAVED_MULTIHIT_QUEUED_MEMBER'])
        control = conditional_law.plan_for_suspension(paused, 4, (4, 0), self.table, meta, certificate=None,
                                                      cap=10 ** 15)
        self.assertNotIn('SAVED_MULTIHIT_QUEUED_MEMBER', [g.code for g in getattr(control, 'gaps', ())])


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
        source = (ROOT / 'gpu_engine' / 'conditional_law.py').read_text(encoding='utf-8')
        self.assertIn('refuse("SAVED_MULTIHIT_QUEUED_MEMBER"', source)
        self.assertLess(source.index('refuse("SAVED_RANDOM_POWER_QUEUED_PSYWAVE"'),
                        source.index('refuse("SAVED_MULTIHIT_QUEUED_MEMBER"'))


# -------------------------------------------------------------------------------------------------- planners
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(unittest.TestCase):
    """Through the real plan_for_state of both planners on the chance-consumer fixture (W03b's construction): a seat whose
    closed selected set holds a W05 row is refused whole (MULTIHIT_COORDINATE_UNDECLARED), in both speed orders and on
    either seat; Bonemerang and Tackle still plan; Sleep Talk with a callable member is refused through the closure.
    Expected to return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until the planners' pins are refreshed."""
    EXTRA = ('armthrust', 'doublekick', 'bonemerang', 'triplekick', 'twineedle', 'pinmissile')
    POWER = {'armthrust': (15, 100), 'doublekick': (30, 100), 'bonemerang': (50, 90), 'triplekick': (10, 90),
             'twineedle': (25, 100), 'pinmissile': (14, 85)}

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
             swap_speed=False, with_multihit=True, per_hit_contact=True):
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        for name in self.EXTRA:
            if name not in names:
                names.append(name)
        data['moves'][0][0][0] = names.index(side0)
        data['moves'][1][0][0] = names.index(side1)
        if slot1_0 is not None:
            data['moves'][0][0][1] = names.index(slot1_0)
        if slot1_1 is not None:
            data['moves'][1][0][1] = names.index(slot1_1)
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
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            return planner.plan_for_state(data, None, (0, 0), t, meta, cap=100_000_000)

    @staticmethod
    def codes(result):
        return [g.code for g in getattr(result, 'gaps', ())]

    def test_a_reachable_member_is_refused_in_both_speed_orders_and_seats(self):
        for planner in self.planners:
            for swap in (False, True):
                for move in ('armthrust', 'twineedle', 'triplekick', 'pinmissile', 'doublekick'):
                    with self.subTest(planner=planner.__name__, swap=swap, move=move):
                        self.assertEqual(self.codes(self.plan(planner, move, swap_speed=swap)),
                                         ['MULTIHIT_COORDINATE_UNDECLARED'])
                        self.assertEqual(self.codes(self.plan(planner, 'tackle', move, swap_speed=swap)),
                                         ['MULTIHIT_COORDINATE_UNDECLARED'])

    def test_controls_still_plan(self):
        """Tackle and Bonemerang plan (Bonemerang's second hit keeps its effect.{s}.0 declaration); a table carrying the
        contact members does not refuse a root that cannot reach them."""
        for planner in self.planners:
            for swap in (False, True):
                with self.subTest(planner=planner.__name__, swap=swap):
                    tackle = self.plan(planner, 'tackle', swap_speed=swap)
                    self.assertIsInstance(tackle, planner.ConsumerPlan, tackle)
                    bone = self.plan(planner, 'bonemerang', swap_speed=swap)
                    self.assertIsInstance(bone, planner.ConsumerPlan, bone)
                    axis = next(a for a in bone.axes if a.coordinate == 'effect.0.0')
                    self.assertTrue(axis.observations)

    def test_sleep_talk_closure(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                self.assertEqual(self.codes(self.plan(planner, 'sleeptalk', slot1_0='armthrust')),
                                 ['MULTIHIT_COORDINATE_UNDECLARED'])
                self.assertEqual(self.codes(self.plan(planner, 'tackle', 'sleeptalk', slot1_1='armthrust')),
                                 ['MULTIHIT_COORDINATE_UNDECLARED'])
                uncalled = self.plan(planner, 'sleeptalk', slot1_0='armthrust', callable_member=False)
                self.assertIsInstance(uncalled, planner.ConsumerPlan, uncalled)

    def test_amended_contact_refusal(self):
        """The old CONTACT_MULTIHIT refusal is amended, not deleted: a contact row with a multi-hit count that the W05 loop
        does NOT run per hit (contact_per_hit cleared) still refuses the table, even on a Tackle root."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                self.assertEqual(self.codes(self.plan(planner, 'tackle', per_hit_contact=False)), ['CONTACT_MULTIHIT'])
                self.assertEqual(self.codes(self.plan(planner, 'tackle', with_multihit=False)), ['CONTACT_MULTIHIT'])


class PlannerPredicateTests(unittest.TestCase):
    """The per-seat predicate on host tables (no pins, no JAX)."""
    def test_seats_and_count(self):
        from gpu_engine import chance_consumers, phase_d_chance
        # Moves: 1 Tackle, 2 a [2,5] member, 3 Double Kick, 4 Bonemerang.
        t = {'multihit': {'hits': [0, 0, -1, 0, 0], 'contact_per_hit': [False, False, False, True, False]},
             'damage_moves': {'hits': [1, 1, -1, 2, 2]}}
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner._multihit_seats(t, [{2}, set()]), ((2,), ()))
                self.assertEqual(planner._multihit_seats(t, [{1, 4}, {3, 1}]), ((), (3,)))
                self.assertEqual(planner._multihit_seats(t, [{4}, {4}]), ((), ()))
                self.assertEqual(planner._multihit_seats({}, [{2}, {3}]), ((), ()))
                self.assertEqual([planner._multihit_count(t, m) for m in range(5)], [False, False, True, True, True])
                source = Path(planner.__file__).read_text(encoding='utf-8')
                closure_end = source.index('changed = before != tuple(tuple(sorted(x)) for x in selected)')
                predicate = source.index('multihit_seats = _multihit_seats(t, selected)')
                self.assertGreater(predicate, closure_end)
                self.assertIn('return refuse("MULTIHIT_COORDINATE_UNDECLARED"', source)
                self.assertIn("return refuse('CONTACT_MULTIHIT'", source)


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


if __name__ == '__main__':
    unittest.main()
