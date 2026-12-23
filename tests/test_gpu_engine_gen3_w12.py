"""Gen 3 batch W12 (M11b wire): Dream Eater, Snore, Fake Out, Smelling Salts, Revenge and Weather Ball through the real
step, the new `active_move_actions` leaf, both chance planners and the native correspondence.

Engine changes under test (the module gpu_engine/gated_moves.py is batch M11b-mod's, frozen, tested in
tests/test_gpu_engine_gen3_gated_moves.py):
- gpu_engine/state.py: BattleState.active_move_actions [B,2] int32, appended after W08's delayed_accuracy_draws (position
  89), default 0;
- gpu_engine/entry.py: depart() zeroes it for every entrant (voluntary, Baton, faint replacement, drag);
- gpu_engine/transition.py: MoveTable.gated_moves; the flinch rows of Fake Out / Snore in the secondary table; the runMove
  increment; Snore's sleep eligibility (separate from the Sleep Talk dispatch); the Try gates; Weather Ball and the
  basePowerCallbacks before BasePower; Dream Eater's TryImmunity; the drain path's Liquid Ooze exemption; the Revenge
  last-hit record (after W05's hit loop, so it holds the last EXECUTED hit); Smelling Salts' cure;
- gpu_engine/chance_consumers.py, gpu_engine/phase_d_chance.py: the gated flinch declaration;
- gpu_engine/future_state.py: the FIELD_POLICY row and the ACTIVE_MOVE_ACTIONS_UNREPRESENTED refusal.

Simulator (Showdown 24c80eef, Gen 3 view):
- runMove `pokemon.activeMoveActions++` sim/battle-actions.ts:274; switchIn `activeMoveActions = 0` :158; Gen 3 Pursuit
  interception is a useMove data/mods/gen3/moves.ts:513-519; a Gen 3 faint cancels the queue sim/battle.ts:2655-2664;
- Fake Out data/moves.ts:5093-5115 (onTry :5102-5107, secondary 100 flinch :5108-5111), priority 1
  data/mods/gen4/moves.ts:446-449, no contact data/mods/gen3/moves.ts:265-268;
- Dream Eater data/moves.ts:4256-4272 (drain [1, 2] :4265), onTryImmunity data/mods/gen4/moves.ts:375-380, Liquid Ooze
  data/mods/gen4/abilities.ts:274-283 (exempts 'dreameater' :279);
- Snore data/moves.ts:17156-17176 (sleepUsable :17165, onTry :17166-17168, 30 flinch :17169-17172), BP 40
  data/mods/gen5/moves.ts:811-815, no bypasssub data/mods/gen4/moves.ts:1259-1262; slp onBeforeMove
  data/mods/gen3/conditions.ts:24-41 (skippedTime :35-38), refund on switch-out :20-23;
- Smelling Salts data/moves.ts:17017-17040 (x2 :17021-17027, cure :17034-17036), BP 60 data/mods/gen5/moves.ts:799-802;
- Revenge data/moves.ts:15058-15081 (x2 :15062-15071, priority -4 :15076); attackedBy damage = the last hit's
  return data/mods/gen3/scripts.ts:470, :478;
- Weather Ball data/mods/gen3/moves.ts:664-686; frz thaw by catalog type data/mods/gen3/conditions.ts:45-49;
- Gen 3 tryMoveHit data/mods/gen3/scripts.ts:287-412 (Try :302, immunity / TryImmunity :333-340, accuracy :386,
  TryHit :391, -immune :398-404).

Every class with JAX runs the jitted step_with_chance on authored lanes (320 HP, level 100, every stat 200, side 0 faster at
Speed 301, both Normal type; side 0 uses its slot-0 move, side 1 Splash unless stated; no crit, maximum roll). The planner
classes return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until scripts/refresh_source_pins.py has refreshed the
planners' source and domain pins for the wave-3 edits.

W12 amendment (reviewer's verdict, section 4):
- item 2: Weather Ball's weather-resolved type in both planners' Hustle accuracy closures (chance_consumers.py and
  phase_d_chance.py, beside Hidden Power's actor type), against the step's hustle_accuracy (which reads `typ` after the
  gated block): WeatherBallHustleStepTests (the step) and WeatherBallHustlePlannerTests (both planners, both seats);
- item 3: engine_whirlwind_callbacks._departed clears active_move_actions as entry.depart does (phazing.drag):
  WhirlwindReceiptMirrorTests (which also covers W16's stockpile_layers, cleared there for the outgoing member only).
"""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))

TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
TY = {name: i for i, name in enumerate(TYPES)}
NORMAL, FIRE, WATER, ICE, ROCK, GHOST, DARK = TY['normal'], TY['fire'], TY['water'], TY['ice'], TY['rock'], TY['ghost'], TY['dark']

MOVES = ['_none', 'struggle', 'splash', 'tackle', 'dreameater', 'snore', 'fakeout', 'smellingsalts', 'revenge',
         'weatherball', 'gigadrain', 'sleeptalk', 'protect', 'endure', 'pursuit', 'bonemerang', 'batonpass', 'ember', 'roar']
MV = {name: i for i, name in enumerate(MOVES)}
(SPLASH, TACKLE, DREAMEATER, SNORE, FAKEOUT, SMELLINGSALTS, REVENGE, WEATHERBALL, GIGADRAIN, SLEEPTALK, PROTECT, ENDURE,
 PURSUIT, BONEMERANG, BATONPASS, EMBER, ROAR) = (MV[n] for n in MOVES[2:])
ABILITIES = ['_none', 'innerfocus', 'liquidooze', 'cloudnine', 'airlock', 'soundproof', 'wonderguard', 'hustle']
AB = {name: i for i, name in enumerate(ABILITIES)}
INNERFOCUS, LIQUIDOOZE, CLOUDNINE, AIRLOCK, SOUNDPROOF = (AB[n] for n in ABILITIES[1:6])
HUSTLE = AB['hustle']   # W12 amend: appended last, so every earlier ability id is unchanged
# combat.from_metadata's Gen 3 physical types (gpu_engine/combat.py), for the authored planner tables.
PHYSICAL_TYPES = frozenset({'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel'})
NONE_S, PAR, SLP, FRZ = 0, 1, 5, 6                      # mechanics status ids (future_state.STATUS_NAMES order)
W_NONE, W_RAIN, W_SUN, W_SAND, W_HAIL = range(5)        # gpu_engine/weather.py
N = 8
# Wave-3 integration: active_move_actions exists only in the layout that also carries W08's five leaves (future_state
# refuses it alone as PARTIAL_WAVE3_LAYOUT), so a host fixture that adds the count adds these empty-slot values too.
W08_EMPTY = {'future_counter': (0, 0), 'future_move': (0, 0), 'future_damage': (0, 0), 'future_source': (-1, -1),
             'delayed_accuracy_draws': (0, 0)}


def with_count(data, count):
    """`data` (a host fixture) in the complete wave-3 layout, with the given active_move_actions."""
    for name, value in W08_EMPTY.items():
        data[name] = list(value)
    data['active_move_actions'] = list(count)
    return data


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    # Gen 3 categories follow the type (data/mods/gen3/scripts.ts:4-15): Normal, Fighting, Ground Physical; Psychic, Grass,
    # Fire, Dark Special.
    rows = [None,
            row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1), pp=35),
            row('dreameater', 100, TY['psychic'], 'Special', 100, pm, pp=15),          # data/moves.ts:4256-4272
            row('snore', 40, NORMAL, 'Physical', 100, dict(pm, sound=1), pp=15),       # gen5 BP 40; gen4: no bypasssub
            row('fakeout', 40, NORMAL, 'Physical', 100, pm, priority=1),             # gen4 priority 1; gen3 no contact
            row('smellingsalts', 60, NORMAL, 'Physical', 100, dict(pm, contact=1)),   # gen5 BP 60
            row('revenge', 60, TY['fighting'], 'Physical', 100, dict(pm, contact=1), priority=-4),
            row('weatherball', 50, NORMAL, 'Physical', 100, pm),                       # data/moves.ts:20699-20750
            row('gigadrain', 60, TY['grass'], 'Special', 100, pm, pp=5),
            row('sleeptalk', 0, NORMAL, 'Status', True, {}),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('endure', 0, NORMAL, 'Status', True, {}, priority=3),
            row('pursuit', 40, DARK, 'Special', 100, dict(pm, contact=1), pp=20),
            row('bonemerang', 50, TY['ground'], 'Physical', 90, pm),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            row('ember', 40, FIRE, 'Special', 100, pm, pp=25),
            row('roar', 0, NORMAL, 'Status', True, {'sound': 1, 'bypasssub': 1}, priority=-6, pp=20)]
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[TY['fighting'] - 1, GHOST - 1] = 0;chart[TY['psychic'] - 1, DARK - 1] = 0
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def at(field, index, value):
    return {field: [(index, value)]}


FOE = lambda move: at('moves', (1, 0, 0), move)
SLOT = lambda slot, move, side=0, mon=0: at('moves', (side, mon, slot), move)
FOE_FASTER = at('stats', (1, 0, 5), 400)
ASLEEP = lambda side=0, turns=3: merge(at('status', (side, 0), SLP), at('status_counter', (side, 0), turns))
PARALYSED = lambda side=1: at('status', (side, 0), PAR)
FROZEN = lambda side=1: at('status', (side, 0), FRZ)
SUB = lambda h, side=1: at('substitute_hp', (side, 0), h)
HP = lambda h, side=0: at('hp', (side, 0), h)
ABILITY = lambda a, side=1: at('ability', (side, 0), a)
WEATHER = lambda w: merge(at('weather', (), w), at('weather_counter', (), 0))   # JAX 0: permanent
COUNT = lambda c, side=0: at('active_move_actions', (side,), c)
AGE = lambda a, side=0: at('active_turns', (side,), a)
EVADES = at('boosts', (1, 0, 6), 1)    # evasion +1: an accuracy-100 move hits rolls < 75, so roll 99 misses


class W12Harness:
    """step_with_chance on authored states (the W03 / W04 harness) with per-lane chance overrides."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import gated_moves, mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.g, cls.State, cls.empty = transition, mechanics, gated_moves, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=4312)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0, crit=15, roll=15, secondary=99, sleep_talk=0, draws=()):
        """Side 0's accuracy / secondary / Sleep Talk rolls per lane (int or list); no thaw, paralysis or confusion
        self-hit; no crit, maximum roll; `draws`: (lane, side, column, value) overrides of the ordinary block."""
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy
        for lane, side, column, value in draws:d[lane, side, column] = value
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        sec = np.full((n, 2), 99, np.int32);sec[:, 0] = secondary
        talk = np.zeros((n, 2), np.int32);talk[:, 0] = sleep_talk
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.asarray(sec), sleep_talk=j.asarray(talk),
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    def reference(self, move, power=None, typ=None, physical=None):
        """The same table with `move` an ordinary move of the given power / type / category and no gated rows."""
        t = self.table
        return t._replace(power=t.power if power is None else t.power.at[move].set(power),
                          type=t.type if typ is None else t.type.at[move].set(typ),
                          physical=t.physical if physical is None else t.physical.at[move].set(physical),
                          gated_moves=None)

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    @staticmethod
    def side(s, name, side):
        return np.asarray(getattr(s, name))[:, side]


# ------------------------------------------------------------------------------------------------ tables and layout

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableAndLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import gated_moves, secondary, transition
        from gpu_engine.state import BattleState, empty_state
        # staticmethod: a plain function stored on the class binds `self` as batch_size (as W12Harness and W01-W04 do).
        cls.t, cls.g, cls.sec, cls.State, cls.empty = (transition, gated_moves, secondary, BattleState,
                                                       staticmethod(empty_state))
        cls.table = transition.tables_from_metadata(transition_metadata())

    def test_move_table_appends_gated_moves_with_default_none(self):
        # Fixed positions: W08's future_attack at 43, W12's gated_moves at 44 (after the Rage / Leppa batch's 41, 42).
        self.assertEqual(self.t.MoveTable._fields[43:], ('future_attack', 'gated_moves'))
        self.assertIsNone(self.t.MoveTable._field_defaults['gated_moves'])
        g = self.table.gated_moves
        for field, name in (('dream_eater', 'dreameater'), ('snore', 'snore'), ('fake_out', 'fakeout'),
                            ('smelling_salts', 'smellingsalts'), ('revenge', 'revenge'), ('weather_ball', 'weatherball')):
            self.assertEqual(np.asarray(getattr(g, field)).tolist(), [n == name for n in MOVES], field)

    def test_flinch_rows_join_the_secondary_table(self):
        """data/moves.ts:5108-5111 (Fake Out 100) and :17169-17172 (Snore 30): the same chance / flinch columns as
        Headbutt's, so secondary.apply rolls them on the existing secondary coordinate."""
        s = self.table.secondary
        chance, flinch = np.asarray(s.chance), np.asarray(s.flinch)
        self.assertEqual((int(chance[FAKEOUT]), bool(flinch[FAKEOUT])), (100, True))
        self.assertEqual((int(chance[SNORE]), bool(flinch[SNORE])), (30, True))
        base = self.sec.from_metadata(transition_metadata())
        others = [i for i in range(len(MOVES)) if i not in (FAKEOUT, SNORE)]
        self.assertEqual(chance[others].tolist(), np.asarray(base.chance)[others].tolist())
        self.assertEqual(flinch[others].tolist(), np.asarray(base.flinch)[others].tolist())

    def test_a_vocabulary_without_the_six_is_unchanged(self):
        from test_gpu_engine_gen3_w03 import transition_metadata as w03_metadata
        table = self.t.tables_from_metadata(w03_metadata())
        self.assertIsNone(table.gated_moves)
        base = self.sec.from_metadata(w03_metadata())
        for field in base._fields:
            a, b = getattr(table.secondary, field), getattr(base, field)
            if a is None:
                self.assertIsNone(b)
            else:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_state_appends_active_move_actions_last(self):
        self.assertEqual(self.State._fields[88:], ('delayed_accuracy_draws', 'active_move_actions'))
        s = self.empty(3)
        self.assertEqual(s.active_move_actions.shape, (3, 2))
        self.assertEqual(str(s.active_move_actions.dtype), 'int32')
        self.assertFalse(np.asarray(s.active_move_actions).any())


class StepSourceTests(unittest.TestCase):
    """The step's code (no JAX): one increment, at the runMove mask; Sleep Talk's dispatch keyed on Sleep Talk only; the
    gates never read active_turns."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)

    def calls(self, attr):
        return [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name) and n.func.value.id == 'gated' and n.func.attr == attr]

    def test_one_increment_at_the_run_move_mask(self):
        calls = self.calls('count_move_action')
        self.assertEqual(len(calls), 1)
        self.assertEqual(ast.unparse(calls[0].args[1]), '_move_action_ran')
        self.assertIn('active_move_actions', ast.unparse(calls[0].args[0]))
        # The mask is the move loop's eligibility, before the recharge / BeforeMove gates narrow it.
        self.assertIn('_move_action_ran = eligible', self.source)

    def test_sleep_talk_dispatch_is_keyed_on_sleep_talk_only(self):
        self.assertIn('move=jnp.where(sleep_usable,called,move)', self.source)
        self.assertIn('acts &= ~sleep_usable | executes', self.source)
        self.assertNotIn('jnp.where(_sleep_eligible,called', self.source)
        self.assertIn('_sleep_eligible=sleep_usable | _snore_usable', self.source)

    def test_no_gate_reads_active_turns(self):
        for name in ('count_move_action', 'try_fails', 'fake_out_fails'):
            for call in self.calls(name):
                self.assertNotIn('active_turns', ast.unparse(call))

    def test_entry_depart_resets_the_count(self):
        text = (ROOT / 'gpu_engine' / 'entry.py').read_text(encoding='utf-8')
        self.assertIn("state._replace(active_move_actions=state.active_move_actions.at[rows,side].set(", text)
        baton = (ROOT / 'gpu_engine' / 'baton.py').read_text(encoding='utf-8')
        self.assertNotIn('active_move_actions', baton)


# ------------------------------------------------------------------------------------------------ the counter

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CounterTests(W12Harness, unittest.TestCase):
    def test_every_run_move_counts_including_immobilised_turns(self):
        """Lanes: 0 Tackle; 1 full paralysis (draw 2 = 0); 2 asleep; 3 a recharge turn; 4 a confusion self-hit; 5 Sleep Talk
        calling Tackle (one runMove: the called move is a useMove); 6 Splash; 7 a Fake Out that fails its Try (count 1).
        Every acting side adds exactly one (sim/battle-actions.ts:274), side 1 (Splash) too."""
        lanes = [(TACKLE, {}), (TACKLE, PARALYSED(0)), (TACKLE, ASLEEP()), (TACKLE, at('recharge_counter', (0, 0), 1)),
                 (TACKLE, at('confusion_counter', (0, 0), 3)), (SLEEPTALK, merge(ASLEEP(), SLOT(1, TACKLE))),
                 (SPLASH, {}), (FAKEOUT, COUNT(1))]
        chance = self.chance(N, draws=[(1, 0, 2, 0), (4, 0, 3, 99)])
        s = self.play(self.build(lanes), chance)
        self.assertEqual(self.side(s, 'active_move_actions', 0).tolist(), [1, 1, 1, 1, 1, 1, 1, 2])
        self.assertEqual(self.side(s, 'active_move_actions', 1).tolist(), [1] * N)

    def test_a_faint_cancelled_turn_adds_nothing_and_differs_from_active_turns(self):
        """Side 1 (faster, confused, 1 HP) KOs itself (draw 3 = 99): Gen 3 cancels side 0's queued Tackle
        (sim/battle.ts:2655-2664), so no runMove: active_move_actions stays 0 while active_turns is 1. Control lane: no
        self-hit, both act."""
        lanes = [(TACKLE, merge(FOE_FASTER, HP(1, 1), at('confusion_counter', (1, 0), 3))),
                 (TACKLE, merge(FOE_FASTER, at('confusion_counter', (1, 0), 3)))]
        chance = self.chance(2, draws=[(0, 1, 3, 99)])
        s = self.play(self.build(lanes), chance)
        self.assertEqual(self.at(s, 'hp', 1).tolist()[0], 0)
        self.assertEqual(self.side(s, 'active_move_actions', 0).tolist(), [0, 1])
        self.assertEqual(self.side(s, 'active_turns', 0).tolist(), [1, 1])
        self.assertEqual(self.side(s, 'active_move_actions', 1).tolist(), [1, 1])

    def test_reset_on_every_switch_in_and_never_baton_copied(self):
        """0 a voluntary switch (side 1 action 4) from count 4; 1 Roar drags side 1 from count 4; 2 a Baton Pass from side 0's
        count 2 (pause, then the passer's choice action 4 on resume; side 1's queued Splash runs once, on resume: 2 -> 3);
        3 a KO by side 0's Tackle (side 1 count 5, 1 HP), then the replacement (side 1 action 4) while side 0 waits."""
        lanes = [(SPLASH, COUNT(4, 1)), (ROAR, COUNT(4, 1)), (BATONPASS, merge(COUNT(2), COUNT(2, 1))),
                 (TACKLE, merge(COUNT(5, 1), HP(1, 1)))]
        chance = self.chance(4)
        first = self.play(self.build(lanes), chance, actions=[[0, 4], [0, 0], [0, 0], [0, 0]])
        self.assertEqual(self.side(first, 'active', 1).tolist(), [1, 1, 0, 0])
        self.assertEqual(self.side(first, 'active_move_actions', 1).tolist()[:2], [0, 0])
        self.assertEqual(np.asarray(first.pending_residual).tolist()[2:], [True, True])
        # The pause keeps the counts: the passer ran once (3), the waiting side 1 ran nothing yet (2); the KO lane's
        # side 0 ran once (1), side 1 fainted before its move, which Gen 3 cancels (still 5).
        self.assertEqual(self.side(first, 'active_move_actions', 0).tolist()[2:], [3, 1])
        self.assertEqual(self.side(first, 'active_move_actions', 1).tolist()[2:], [2, 5])
        resumed = self.play(first, chance, actions=[[0, 0], [0, 0], [4, 0], [0, 4]])
        self.assertEqual(self.side(resumed, 'active', 0).tolist()[2], 1)
        self.assertEqual(self.side(resumed, 'active', 1).tolist()[3], 1)
        # Baton: the entrant starts at 0 (no copy); side 1's queued Splash is its one runMove of that turn.
        self.assertEqual(int(self.side(resumed, 'active_move_actions', 0)[2]), 0)
        self.assertEqual(int(self.side(resumed, 'active_move_actions', 1)[2]), 3)
        # KO replacement: the entrant starts at 0; side 0 runs no move in the replacement step (still 1).
        self.assertEqual(int(self.side(resumed, 'active_move_actions', 1)[3]), 0)
        self.assertEqual(int(self.side(resumed, 'active_move_actions', 0)[3]), 1)


# ------------------------------------------------------------------------------------------------ Fake Out

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FakeOutTests(W12Harness, unittest.TestCase):
    def test_first_run_move_only_with_flinch_and_inner_focus(self):
        """0 count 0: hits and flinches the slower Tackler (side 0 keeps 320); 1 count 1 (a second runMove): Try fails
        (data/moves.ts:5103), no damage, PP spent, the foe's Tackle lands; 2 active_turns 2 but count 0 (after a
        faint-cancelled turn): hits; 3 Inner Focus: hit, no flinch; 4 Protect: blocked; 5 a miss (evasion +1, roll 99)."""
        lanes = [(FAKEOUT, FOE(TACKLE)), (FAKEOUT, merge(FOE(TACKLE), COUNT(1))),
                 (FAKEOUT, merge(FOE(TACKLE), AGE(2))), (FAKEOUT, merge(FOE(TACKLE), ABILITY(INNERFOCUS))),
                 (FAKEOUT, FOE(PROTECT)), (FAKEOUT, merge(FOE(TACKLE), EVADES))]
        s = self.play(self.build(lanes), self.chance(6, accuracy=[0, 0, 0, 0, 0, 99]))
        foe, own = self.at(s, 'hp', 1), self.at(s, 'hp', 0)
        self.assertEqual([bool(x < 320) for x in foe], [True, False, True, True, False, False])
        self.assertEqual([bool(x < 320) for x in own], [False, True, False, True, False, True])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * 6)
        self.assertEqual(self.side(s, 'active_move_actions', 0).tolist(), [1, 2, 1, 1, 1, 1])
        self.assertEqual(foe[0], foe[2])

    def test_two_turns_in_a_row(self):
        lanes = [(FAKEOUT, FOE(TACKLE))]
        chance = self.chance(1)
        s1 = self.play(self.build(lanes), chance)
        s2 = self.play(s1, chance)
        self.assertLess(int(self.at(s1, 'hp', 1)[0]), 320)
        self.assertEqual(int(self.at(s2, 'hp', 1)[0]), int(self.at(s1, 'hp', 1)[0]))   # turn 2: fails
        self.assertLess(int(self.at(s2, 'hp', 0)[0]), 320)                              # and the foe is not flinched

    def test_an_immobilised_first_turn_still_counts(self):
        """Turn 1: full paralysis (lane 0) or sleep (lane 1, 2 turns) stops Fake Out after runMove's increment; turn 2 the
        user acts and Fake Out fails (count 2)."""
        lanes = [(FAKEOUT, merge(PARALYSED(0), FOE(TACKLE))), (FAKEOUT, merge(ASLEEP(turns=2), FOE(TACKLE)))]
        s1 = self.play(self.build(lanes), self.chance(2, draws=[(0, 0, 2, 0)]))
        self.assertEqual(self.at(s1, 'hp', 1).tolist(), [320, 320])
        self.assertEqual(self.side(s1, 'active_move_actions', 0).tolist(), [1, 1])
        s2 = self.play(s1, self.chance(2))
        self.assertEqual(self.at(s2, 'status', 0).tolist()[1], NONE_S)                 # woke at turn 2's check
        self.assertEqual(self.at(s2, 'hp', 1).tolist(), [320, 320])
        self.assertEqual(self.side(s2, 'active_move_actions', 0).tolist(), [2, 2])

    def test_after_a_faint_cancelled_turn_fake_out_still_works(self):
        """Turn 1: side 1 (faster, confused, 1 HP) KOs itself before side 0's Tackle (slot 1) runs: no runMove. Turn 2: the
        replacement (side 1 action 4). Turn 3: Fake Out (count 0 -> 1) hits the entrant and flinches its Tackle."""
        lanes = [(FAKEOUT, merge(SLOT(1, TACKLE), FOE_FASTER, HP(1, 1), at('confusion_counter', (1, 0), 3),
                                 at('moves', (1, 1, 0), TACKLE)))]
        s1 = self.play(self.build(lanes), self.chance(1, draws=[(0, 1, 3, 99)]), actions=[[1, 0]])
        self.assertEqual((int(self.side(s1, 'active_move_actions', 0)[0]), int(self.side(s1, 'active_turns', 0)[0])), (0, 1))
        s2 = self.play(s1, self.chance(1), actions=[[0, 4]])
        self.assertEqual(int(self.side(s2, 'active', 1)[0]), 1)
        self.assertEqual(int(self.side(s2, 'active_move_actions', 0)[0]), 0)
        s3 = self.play(s2, self.chance(1))
        self.assertLess(int(self.at(s3, 'hp', 1, mon=1)[0]), 320)
        self.assertEqual(int(self.at(s3, 'hp', 0)[0]), int(self.at(s2, 'hp', 0)[0]))     # flinched: no Tackle

    def test_pursuit_interception_then_fake_out(self):
        """WIRE-RULINGS M11b.R2 regression: turn 1 side 0's Pursuit intercepts side 1's switch (a useMove,
        data/mods/gen3/moves.ts:513-519): side 0's count stays 0 and the entrant's is 0. Turn 2: side 0's Fake Out
        (slot 1) is its first runMove and flinches the entrant. Control lane 1: an ordinary Pursuit (no switch) counts."""
        edits = merge(SLOT(1, FAKEOUT), COUNT(3, 1), at('moves', (1, 1, 0), TACKLE))
        lanes = [(PURSUIT, edits), (PURSUIT, edits)]
        s1 = self.play(self.build(lanes), self.chance(2), actions=[[0, 4], [0, 0]])
        self.assertEqual(self.side(s1, 'active', 1).tolist(), [1, 0])
        self.assertLess(int(self.at(s1, 'hp', 1, mon=0)[0]), 320)                        # the interception hit
        self.assertEqual(self.side(s1, 'active_move_actions', 0).tolist(), [0, 1])
        self.assertEqual(self.side(s1, 'active_move_actions', 1).tolist(), [0, 4])
        s2 = self.play(s1, self.chance(2), actions=[[1, 0], [1, 0]])
        self.assertLess(int(self.at(s2, 'hp', 1, mon=1)[0]), 320)
        self.assertEqual(int(self.at(s2, 'hp', 0)[0]), int(self.at(s1, 'hp', 0)[0]))     # the entrant flinched
        self.assertEqual(int(self.at(s2, 'hp', 1, mon=0)[1]), int(self.at(s1, 'hp', 1, mon=0)[1]))   # control: fails


# ------------------------------------------------------------------------------------------------ Dream Eater

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DreamEaterTests(W12Harness, unittest.TestCase):
    def test_sleep_substitute_ooze_and_giga_drain(self):
        """User at 100 HP. 0 an asleep target: hit, heals max(1, dealt / 2); 1 awake: -immune, nothing; 2 asleep behind an
        80-HP Substitute: nothing (data/mods/gen4/moves.ts:377-379); 3 an asleep Liquid Ooze target: heals NORMALLY
        (data/mods/gen4/abilities.ts:279); 4 Giga Drain on a Liquid Ooze target: the drainer LOSES max(1, dealt / 2);
        5 Giga Drain on an ordinary target: heals; 6 an asleep Dark target: type immunity; 7 asleep, a miss."""
        user = HP(100)
        lanes = [(DREAMEATER, merge(user, ASLEEP(1))), (DREAMEATER, user), (DREAMEATER, merge(user, ASLEEP(1), SUB(80))),
                 (DREAMEATER, merge(user, ASLEEP(1), ABILITY(LIQUIDOOZE))), (GIGADRAIN, merge(user, ABILITY(LIQUIDOOZE))),
                 (GIGADRAIN, user), (DREAMEATER, merge(user, ASLEEP(1), at('types', (1, 0, 0), DARK))),
                 (DREAMEATER, merge(user, ASLEEP(1), EVADES))]
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0] * 7 + [99]))
        foe, own = self.at(s, 'hp', 1), self.at(s, 'hp', 0)
        dealt = 320 - foe
        self.assertTrue((dealt[[0, 3, 4, 5]] > 0).all(), dealt)
        self.assertEqual(dealt[[1, 2, 6, 7]].tolist(), [0, 0, 0, 0])
        self.assertEqual(int(self.at(s, 'substitute_hp', 1)[2]), 80)
        heal = lambda d:max(1, int(d) // 2)
        self.assertEqual(int(own[0]), 100 + heal(dealt[0]))
        self.assertEqual(int(own[3]), 100 + heal(dealt[3]))       # Dream Eater against Liquid Ooze heals
        self.assertEqual(int(own[4]), 100 - heal(dealt[4]))       # Giga Drain against Liquid Ooze is reversed
        self.assertEqual(int(own[5]), 100 + heal(dealt[5]))
        self.assertEqual(own[[1, 2, 6, 7]].tolist(), [100] * 4)


# ------------------------------------------------------------------------------------------------ Snore

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SnoreTests(W12Harness, unittest.TestCase):
    def test_sleep_eligibility_wake_and_soundproof(self):
        """0 asleep (3): hits; skippedTime counts the turn (sleep_skipped 1, counter 2); 1 awake: Try fails, PP spent;
        2 asleep with 1 turn left: wakes at its own check, then Try fails; 3 a Soundproof target: blocked (TryHit);
        4 asleep, Sleep Talk draw 1 (which would pick Splash): Snore itself still hits (never dispatches Sleep Talk);
        5 Sleep Talk calling Snore (slot 1; callable slots Snore, Splash, Splash; draw 0): the called Snore hits."""
        lanes = [(SNORE, ASLEEP()), (SNORE, {}), (SNORE, ASLEEP(turns=1)), (SNORE, merge(ASLEEP(), ABILITY(SOUNDPROOF))),
                 (SNORE, ASLEEP()), (SLEEPTALK, merge(ASLEEP(), SLOT(1, SNORE)))]
        s = self.play(self.build(lanes), self.chance(6, sleep_talk=[0, 0, 0, 0, 1, 0]))
        foe = self.at(s, 'hp', 1)
        self.assertEqual([bool(x < 320) for x in foe], [True, False, False, False, True, True])
        self.assertEqual(foe[0], foe[4])
        self.assertEqual(foe[0], foe[5])
        self.assertEqual(self.at(s, 'status', 0).tolist(), [SLP, NONE_S, NONE_S, SLP, SLP, SLP])
        self.assertEqual(self.at(s, 'sleep_skipped', 0).tolist(), [1, 0, 0, 1, 1, 1])
        self.assertEqual(self.at(s, 'status_counter', 0).tolist()[0], 2)
        pp = np.asarray(s.pp)[:, 0, 0]
        self.assertEqual(pp[:, 0].tolist(), [9] * 6)
        self.assertEqual(int(pp[5, 1]), 10)                     # the called Snore spends no PP of its own

    def test_snore_never_dispatches_sleep_talk(self):
        """Mutation negative: ORing Snore into the Sleep Talk dispatch would make lane 0 call Splash (slot 1, draw 1)."""
        lanes = [(SNORE, ASLEEP())]
        s = self.play(self.build(lanes), self.chance(1, sleep_talk=1))
        self.assertLess(int(self.at(s, 'hp', 1)[0]), 320)
        self.assertEqual(np.asarray(s.last_move)[0, 0, 0], SNORE)

    def test_flinch_on_the_secondary_coordinate(self):
        """The asleep user Snores before the foe's Tackle. 0 secondary draw 0 (< 30): flinch, side 0 keeps 320; 1 draw 99:
        no flinch; 2 draw 29: flinch; 3 draw 30: none; 4 Inner Focus, draw 0: none; 5 behind a Substitute, draw 0: none."""
        lanes = [(SNORE, merge(ASLEEP(), FOE(TACKLE)))] * 4 + [(SNORE, merge(ASLEEP(), FOE(TACKLE), ABILITY(INNERFOCUS))),
                                                              (SNORE, merge(ASLEEP(), FOE(TACKLE), SUB(80)))]
        s = self.play(self.build(lanes), self.chance(6, secondary=[0, 99, 29, 30, 0, 0]))
        self.assertEqual([bool(x < 320) for x in self.at(s, 'hp', 0)], [False, True, False, True, True, True])

    def test_switch_out_refunds_the_skipped_turn(self):
        """data/mods/gen3/conditions.ts:20-23: a living sleeper's switch-out adds skippedTime back. Turn 1 Snore asleep (3 ->
        2, skipped 1); turn 2 switch out (action 4): counter 3, skipped 0."""
        s1 = self.play(self.build([(SNORE, ASLEEP())]), self.chance(1))
        self.assertEqual((int(self.at(s1, 'status_counter', 0)[0]), int(self.at(s1, 'sleep_skipped', 0)[0])), (2, 1))
        s2 = self.play(s1, self.chance(1), actions=[[4, 0]])
        self.assertEqual(int(self.side(s2, 'active', 0)[0]), 1)
        self.assertEqual((int(self.at(s2, 'status_counter', 0)[0]), int(self.at(s2, 'sleep_skipped', 0)[0])), (3, 0))


# ------------------------------------------------------------------------------------------------ Smelling Salts

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SmellingSaltsTests(W12Harness, unittest.TestCase):
    def test_power_cure_substitute_miss_and_ko(self):
        """0 paralysed: x2 (= an ordinary 120) and cured; 1 not paralysed: 60; 2 paralysed behind an 80-HP Substitute: x2
        into the Substitute, NOT cured; 3 paralysed, a miss: not cured; 4 paralysed at 1 HP: KO, no cure (hp 0)."""
        lanes = [(SMELLINGSALTS, PARALYSED()), (SMELLINGSALTS, {}), (SMELLINGSALTS, merge(PARALYSED(), SUB(80))),
                 (SMELLINGSALTS, merge(PARALYSED(), EVADES)), (SMELLINGSALTS, merge(PARALYSED(), HP(1, 1)))]
        state, chance = self.build(lanes), self.chance(5, accuracy=[0, 0, 0, 99, 0])
        s = self.play(state, chance)
        doubled = self.play(state, chance, self.reference(SMELLINGSALTS, power=120))
        single = self.play(state, chance, self.reference(SMELLINGSALTS, power=60))
        foe = self.at(s, 'hp', 1)
        self.assertEqual(int(foe[0]), int(self.at(doubled, 'hp', 1)[0]))
        self.assertEqual(int(foe[1]), int(self.at(single, 'hp', 1)[1]))
        self.assertNotEqual(int(self.at(doubled, 'hp', 1)[0]), int(self.at(single, 'hp', 1)[0]))
        self.assertEqual(int(self.at(s, 'substitute_hp', 1)[2]), int(self.at(doubled, 'substitute_hp', 1)[2]))
        self.assertEqual(self.at(s, 'status', 1).tolist()[:4], [NONE_S, NONE_S, PAR, PAR])
        self.assertEqual(int(foe[3]), 320)
        self.assertEqual(int(foe[4]), 0)


# ------------------------------------------------------------------------------------------------ Revenge

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RevengeTests(W12Harness, unittest.TestCase):
    def test_last_hit_record(self):
        """Revenge (priority -4) after the foe's move. 0 the foe's Tackle took HP: x2; 1 the foe Splashed: 60; 2 the foe's
        Tackle hit side 0's 80-HP Substitute: 60; 3 the foe's Bonemerang broke side 0's 20-HP Substitute with hit 1 and hit
        the Pokemon with hit 2: x2 (the LAST hit's record, data/mods/gen3/scripts.ts:470); 4 both Bonemerang hits into a
        200-HP Substitute: 60; 5 the foe's Tackle missed (its roll 99): 60; 6 the foe Endured at 50 HP: 60 and the foe keeps
        1; 7 Revenge moves first is impossible (priority -4), so: the foe Protects: blocked, nothing."""
        lanes = [(REVENGE, FOE(TACKLE)), (REVENGE, {}), (REVENGE, merge(FOE(TACKLE), SUB(80, 0))),
                 (REVENGE, merge(FOE(BONEMERANG), SUB(20, 0))), (REVENGE, merge(FOE(BONEMERANG), SUB(200, 0))),
                 (REVENGE, FOE(TACKLE)), (REVENGE, merge(FOE(ENDURE), HP(50, 1))), (REVENGE, FOE(PROTECT))]
        state = self.build(lanes)
        chance = self.chance(N, draws=[(5, 1, 6, 99)])
        s = self.play(state, chance)
        doubled = self.play(state, chance, self.reference(REVENGE, power=120))
        single = self.play(state, chance, self.reference(REVENGE, power=60))
        foe, d, o = self.at(s, 'hp', 1), self.at(doubled, 'hp', 1), self.at(single, 'hp', 1)
        self.assertNotEqual(int(d[0]), int(o[0]))
        for lane, want in ((0, d), (1, o), (2, o), (3, d), (4, o), (5, o)):
            with self.subTest(lane=lane):
                self.assertEqual(int(foe[lane]), int(want[lane]))
        self.assertLess(int(self.at(s, 'hp', 0)[3]), 320)        # hit 2 reached the Pokemon
        self.assertEqual(int(self.at(s, 'substitute_hp', 0)[3]), 0)
        self.assertEqual(int(self.at(s, 'hp', 0)[4]), 320)
        self.assertEqual(int(foe[6]), 1)
        self.assertEqual(int(foe[7]), 320)


# ------------------------------------------------------------------------------------------------ Weather Ball

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WeatherBallTests(W12Harness, unittest.TestCase):
    CASES = [  # (edits, reference (power, type, physical) or None for an immunity)
        (WEATHER(W_NONE), (50, NORMAL, True)),
        (WEATHER(W_RAIN), (100, WATER, False)),
        (WEATHER(W_SUN), (100, FIRE, False)),
        (WEATHER(W_SAND), (100, ROCK, True)),
        (WEATHER(W_HAIL), (100, ICE, False)),
        (merge(WEATHER(W_RAIN), ABILITY(CLOUDNINE)), (50, NORMAL, True)),
        (merge(WEATHER(W_SUN), ABILITY(AIRLOCK, 0)), (50, NORMAL, True)),
        (merge(WEATHER(W_RAIN), at('types', (1, 0, 0), GHOST)), (100, WATER, False)),
    ]

    def test_type_power_and_category_from_the_effective_weather(self):
        """data/mods/gen3/moves.ts:667-684; Cloud Nine / Air Lock (either side) leave it Normal 50 (weather.effective)."""
        lanes = [(WEATHERBALL, edits) for edits, _ in self.CASES]
        state, chance = self.build(lanes), self.chance(len(lanes))
        s = self.play(state, chance)
        foe = self.at(s, 'hp', 1)
        for lane, (_, (power, typ, physical)) in enumerate(self.CASES):
            ref = self.play(state, chance, self.reference(WEATHERBALL, power=power, typ=typ, physical=physical))
            with self.subTest(lane=lane):
                self.assertLess(int(foe[lane]), 320)
                self.assertEqual(int(foe[lane]), int(self.at(ref, 'hp', 1)[lane]))

    def test_rain_turns_it_water_against_a_ghost(self):
        """Mutation negative: Weather Ball kept Normal in rain would be immune here (lane 1); lane 0 (no weather) is."""
        lanes = [(WEATHERBALL, at('types', (1, 0, 0), GHOST)), (WEATHERBALL, merge(WEATHER(W_RAIN), at('types', (1, 0, 0), GHOST)))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(int(self.at(s, 'hp', 1)[0]), 320)
        self.assertLess(int(self.at(s, 'hp', 1)[1]), 320)

    def test_a_fire_weather_ball_does_not_thaw(self):
        """data/mods/gen3/conditions.ts:46-49: the thaw reads the dex type. In sun: 0 Weather Ball (Fire) leaves the frozen
        target frozen; 1 Ember (catalog Fire) thaws it."""
        lanes = [(WEATHERBALL, merge(WEATHER(W_SUN), FROZEN())), (EMBER, merge(WEATHER(W_SUN), FROZEN()))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertTrue((self.at(s, 'hp', 1) < 320).all())
        self.assertEqual(self.at(s, 'status', 1).tolist(), [FRZ, NONE_S])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WeatherBallHustleStepTests(W12Harness, unittest.TestCase):
    """W12 amend item 2, the step side. Gen 3 Hustle's accuracy handler multiplies by 3277/4096 when the move's TYPE is a
    physical type (`hustle_accuracy = hustle & table.combat.physical_type[typ]` in transition.py), and `typ` there is
    Weather Ball's effective type (gated.weather_ball; data/mods/gen3/moves.ts:664-686): Water, Fire and Ice are Special
    types (no Hustle cut), Rock and the unchanged Normal are physical (Hustle cut). Side 0 holds Hustle; side 1 has
    evasion +1 (a non-trivial stage: accuracy 100 -> 75 without Hustle, lower with it); a hit is a lower foe HP than the
    same lane with roll 99 (every lane misses at 99), so sand / hail chip does not count."""
    CASES = [  # (label, edits, the step's effective type is physical)
        ('none', WEATHER(W_NONE), True), ('rain', WEATHER(W_RAIN), False), ('sun', WEATHER(W_SUN), False),
        ('hail', WEATHER(W_HAIL), False), ('sand', WEATHER(W_SAND), True),
        ('rain, Cloud Nine', merge(WEATHER(W_RAIN), ABILITY(CLOUDNINE)), True),
        ('sun, Air Lock', merge(WEATHER(W_SUN), ABILITY(AIRLOCK)), True)]

    def thresholds(self):
        hustle = self.m.accuracy_count(100, 0, 1, hustle=True)
        plain = self.m.accuracy_count(100, 0, 1)
        self.assertLess(hustle + 1, plain)    # the fixture discriminates: a roll strictly between the two cuts exists
        return hustle, plain

    def hits(self, lanes, roll, *, swap=False):
        n = len(lanes)
        state, test, miss = self.build(lanes), self.chance(n, accuracy=roll), self.chance(n, accuracy=99)
        foe = 1
        if swap:
            state, test, miss = (SeatOrderTests.swap(x) for x in (state, test, miss))
            foe = 0
        hit = self.at(self.play(state, test), 'hp', foe) < self.at(self.play(state, miss), 'hp', foe)
        return hit.tolist()

    def test_hustle_reads_the_weather_resolved_type_in_both_seats(self):
        hustle, plain = self.thresholds()
        roll = (hustle + plain) // 2
        lanes = [(WEATHERBALL, merge(edits, ABILITY(HUSTLE, 0), EVADES)) for _, edits, _ in self.CASES]
        want = [not physical for _, _, physical in self.CASES]
        for swap in (False, True):
            with self.subTest(mirrored=swap):
                self.assertEqual(self.hits(lanes, roll, swap=swap), want)
        # Below the Hustle cut every lane hits; at the plain cut none does (the cut moves, nothing else).
        self.assertEqual(self.hits(lanes, hustle - 1), [True] * len(lanes))
        self.assertEqual(self.hits(lanes, plain), [False] * len(lanes))

    def test_without_hustle_every_weather_hits_at_the_same_roll(self):
        hustle, plain = self.thresholds()
        lanes = [(WEATHERBALL, merge(edits, EVADES)) for _, edits, _ in self.CASES]
        self.assertEqual(self.hits(lanes, (hustle + plain) // 2), [True] * len(lanes))


class WeatherBallHustlePlannerTests(unittest.TestCase):
    """W12 amend item 2, the planner side: both planners (chance_consumers, phase_d_chance) through plan_for_state, both
    seats. The seat holding Hustle uses Weather Ball (static Normal 50, accuracy 100) against evasion +1; its accuracy
    axis draws.{seat}.6 must hold every cut the step can read: the Hustle cut when Weather Ball is Normal (no effective
    weather, or suppressed) or Rock (sand), the plain cut when it is Water / Fire / Ice (rain / sun / hail). The planners'
    weather closure always holds 0 (`weather = {data["weather"], 0}`), which is what covers Cloud Nine / Air Lock.
    Like PlannerTests, these return CONSUMER_SOURCE_DRIFT until the planners' pins are refreshed for wave 3."""
    WEATHERS = {'none': W_NONE, 'rain': W_RAIN, 'sun': W_SUN, 'sand': W_SAND, 'hail': W_HAIL}

    @classmethod
    def setUpClass(cls):
        from functools import partial
        from fractions import Fraction
        from gpu_engine import chance_consumers, future_state, mechanics, phase_d_chance
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners, cls.mapping = (chance_consumers, phase_d_chance), future_state
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))
        cls.hustle = Fraction(mechanics.accuracy_count(100, 0, 1, hustle=True))
        cls.plain = Fraction(mechanics.accuracy_count(100, 0, 1))

    @staticmethod
    def gated_rows(names, types):
        """Host rows equal to gated_moves.from_metadata's (checked against it in test_host_rows_equal_the_module's)."""
        weather_type = [0] * 5
        for weather, name in ((W_RAIN, 'water'), (W_SUN, 'fire'), (W_SAND, 'rock'), (W_HAIL, 'ice')):
            weather_type[weather] = types.index(name)
        return {'weather_ball': [n == 'weatherball' for n in names], 'weather_type': weather_type,
                'flinch_chance': [{'fakeout': 100, 'snore': 30}.get(n, 0) for n in names]}

    def vocabulary(self):
        data, meta = self.fixture()
        v = meta['vocabulary']
        v['types'] += ['water', 'rock']
        v['moves'].append('weatherball')
        v['abilities'] += ['hustle', 'cloudnine', 'airlock']
        return data, meta

    def plan(self, planner, seat, weather, *, foe_ability=None, gated=True):
        from unittest.mock import patch
        data, meta = self.vocabulary()
        v = meta['vocabulary']
        names, types, abilities = v['moves'], v['types'], v['abilities']
        move = names.index('weatherball')
        t = self.table(meta)
        t['type'] = [types.index('normal')] * len(names)
        t['power'][move] = 50
        t['combat'] = {'hustle': [a == 'hustle' for a in abilities],
                       'physical_type': [n in PHYSICAL_TYPES for n in types]}
        t['entry'] = {'trace': [False] * len(abilities), 'weather_ability': [0] * len(abilities)}
        if gated:
            t['gated_moves'] = self.gated_rows(names, types)
        data['moves'][seat][0][0] = move
        data['ability'][seat][0] = data['base_ability'][seat][0] = abilities.index('hustle')
        if foe_ability is not None:
            data['ability'][1 - seat][0] = data['base_ability'][1 - seat][0] = abilities.index(foe_ability)
        data['boosts'][1 - seat][0][6] = 1
        data['weather'] = weather
        data['weather_counter'] = 5 if weather else 0
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            plan = planner.plan_for_state(data, None, (0, 0), t, meta, cap=100_000_000)
        self.assertIsInstance(plan, planner.ConsumerPlan, plan)
        return plan

    @staticmethod
    def cuts(plan, seat):
        axis = next(a for a in plan.axes if a.coordinate == f'draws.{seat}.6')
        return {o.argument for o in axis.observations}

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_host_rows_equal_the_module(self):
        from gpu_engine import gated_moves
        _, meta = self.vocabulary()
        names, types = meta['vocabulary']['moves'], meta['vocabulary']['types']
        real = gated_moves.from_metadata({'vocabulary': dict(moves=names, types=types)})
        rows = self.gated_rows(names, types)
        for field in rows:
            self.assertEqual(np.asarray(getattr(real, field)).tolist(), rows[field], field)

    def test_weather_resolved_cuts_in_both_planners_and_both_seats(self):
        """Mutation negative: a planner that keeps Weather Ball's static Normal type (the pre-amend closure) declares only
        the Hustle cut in rain / sun / hail, where the step reads the plain cut (WeatherBallHustleStepTests)."""
        both = {self.hustle, self.plain}
        want = {'none': {self.hustle}, 'sand': {self.hustle}, 'rain': both, 'sun': both, 'hail': both}
        for planner in self.planners:
            for seat in (0, 1):
                for label, weather in self.WEATHERS.items():
                    with self.subTest(planner=planner.__name__, seat=seat, weather=label):
                        self.assertEqual(self.cuts(self.plan(planner, seat, weather), seat), want[label])

    def test_suppressed_weather_keeps_the_normal_hustle_cut(self):
        """Cloud Nine / Air Lock (on the foe: the Hustle holder has its own ability): the step's Weather Ball is Normal,
        so the Hustle cut must be declared; the raw weather's cut may be declared too (over-declaring splits a cell)."""
        for planner in self.planners:
            for seat in (0, 1):
                for ability, weather in (('cloudnine', W_RAIN), ('airlock', W_SUN), ('cloudnine', W_SAND)):
                    with self.subTest(planner=planner.__name__, seat=seat, ability=ability, weather=weather):
                        got = self.cuts(self.plan(planner, seat, weather, foe_ability=ability), seat)
                        self.assertIn(self.hustle, got)
                        self.assertLessEqual(got, {self.hustle, self.plain})

    def test_without_the_gated_row_only_the_static_cut(self):
        """Control: a table without gated_moves (a vocabulary without the six) keeps the static-type closure."""
        for planner in self.planners:
            for seat in (0, 1):
                with self.subTest(planner=planner.__name__, seat=seat):
                    self.assertEqual(self.cuts(self.plan(planner, seat, W_RAIN, gated=False), seat), {self.hustle})


# ------------------------------------------------------------------------------------------------ Whirlwind mirror

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WhirlwindReceiptMirrorTests(W12Harness, unittest.TestCase):
    """W12 amend item 3. phazing.drag calls entry.depart, which zeroes the dragged side's active_move_actions;
    engine_whirlwind_callbacks.install then compares its own reconstruction _departed(...) with that post-install state
    leaf by leaf (engine_whirlwind_callbacks.equal), and owned() repeats the comparison. The reconstruction must clear the
    count too."""

    def test_departed_reconstruction_clears_the_count_as_the_drag_does(self):
        """The actual post-install, pre-entry state is captured where phazing.drag hands it to install (patched to
        record it; finish patched out; no entry table). Both seats act: lanes 0 and 2 side 0 drags side 1, lanes 1 and 3
        side 1 drags side 0. Mutation control: the pre-amend reconstruction (count kept) differs exactly on the lanes
        whose dragged side had a nonzero count (lane 1's dragged side 0 had 0)."""
        from types import SimpleNamespace
        from unittest import mock
        import jax.numpy as j
        from gpu_engine import engine_whirlwind_callbacks as cb, phazing
        lanes = [(ROAR, merge(COUNT(2), COUNT(3, 1))), (ROAR, merge(COUNT(0), COUNT(2, 1))),
                 (ROAR, merge(COUNT(4), COUNT(5, 1))), (ROAR, merge(COUNT(6), COUNT(1, 1)))]
        n = len(lanes)
        s = self.build(lanes)
        actor = j.asarray([0, 1, 0, 1], j.int32)
        dragged = 1 - actor
        captured = {}

        def install(tape, pending, state, changed):
            captured['after'], captured['changed'] = state, changed
            return tape, None
        with mock.patch.object(cb, 'install', install), mock.patch.object(cb, 'finish', lambda tape, rec, state: tape):
            phazing.drag(s, dragged, j.full((n,), ROAR, j.int32), j.zeros(n, j.int32), self.table.phazing, None,
                         eligible=j.ones(n, bool), _public_trace=object(), _whirlwind_pending=None)
        after = captured['after']
        self.assertEqual(np.asarray(captured['changed']).tolist(), [True] * n)
        r = np.arange(n)
        counts = np.asarray(after.active_move_actions)
        self.assertEqual(counts[r, np.asarray(dragged)].tolist(), [0] * n)
        self.assertEqual(counts[r, np.asarray(actor)].tolist(), [2, 2, 4, 1])
        departed = cb._departed(SimpleNamespace(before=s, side=actor), after.active[j.arange(n), dragged])
        self.assertEqual(np.asarray(cb.equal(departed, after)).tolist(), [True] * n)
        stale = departed._replace(active_move_actions=s.active_move_actions)
        self.assertEqual(np.asarray(cb.equal(stale, after)).tolist(), [False, True, False, False])

    def test_departed_reconstruction_clears_only_the_outgoing_members_stockpile_layers(self):
        """W16 leaf, same capture. entry.depart (gpu_engine/entry.py:144-149) zeroes the outgoing member's Stockpile
        layers and no other member's. Every lane holds layers on benched members of both sides and on the acting side's
        active; lanes 0 and 2 drag side 1, lanes 1 and 3 side 0. Mutation controls: without the clear the reconstruction
        differs exactly where the outgoing member had layers (not lane 3), and clearing the whole side differs in
        every lane."""
        from types import SimpleNamespace
        from unittest import mock
        import jax.numpy as j
        from gpu_engine import engine_whirlwind_callbacks as cb, phazing
        layers = [[[3, 1, 2, 0, 0, 1], [2, 3, 0, 1, 0, 0]], [[1, 2, 0, 0, 3, 0], [3, 0, 1, 0, 0, 2]],
                  [[2, 0, 0, 3, 0, 0], [3, 1, 1, 0, 2, 0]], [[0, 1, 3, 0, 0, 0], [2, 0, 2, 0, 0, 1]]]
        n = len(layers)
        lanes = [(ROAR, {'stockpile_layers': [((side, mon), lane[side][mon]) for side in range(2) for mon in range(6)]})
                 for lane in layers]
        s = self.build(lanes)
        actor = j.asarray([0, 1, 0, 1], j.int32)
        dragged = 1 - actor
        captured = {}

        def install(tape, pending, state, changed):
            captured['after'], captured['changed'] = state, changed
            return tape, None
        with mock.patch.object(cb, 'install', install), mock.patch.object(cb, 'finish', lambda tape, rec, state: tape):
            phazing.drag(s, dragged, j.full((n,), ROAR, j.int32), j.zeros(n, j.int32), self.table.phazing, None,
                         eligible=j.ones(n, bool), _public_trace=object(), _whirlwind_pending=None)
        after = captured['after']
        self.assertEqual(np.asarray(captured['changed']).tolist(), [True] * n)
        want = np.asarray(layers)
        want[np.arange(n), np.asarray(dragged), 0] = 0        # the outgoing member is slot 0 in every lane
        np.testing.assert_array_equal(np.asarray(after.stockpile_layers), want)
        departed = cb._departed(SimpleNamespace(before=s, side=actor), after.active[j.arange(n), dragged])
        np.testing.assert_array_equal(np.asarray(departed.stockpile_layers), want)
        self.assertEqual(np.asarray(cb.equal(departed, after)).tolist(), [True] * n)
        omitted = departed._replace(stockpile_layers=s.stockpile_layers)
        self.assertEqual(np.asarray(cb.equal(omitted, after)).tolist(), [False, False, False, True])
        whole_side = departed._replace(stockpile_layers=departed.stockpile_layers.at[j.arange(n), dragged].set(0))
        self.assertEqual(np.asarray(cb.equal(whole_side, after)).tolist(), [False] * n)

    def test_a_forced_switch_resets_the_count_and_fake_out_then_works(self):
        """Lane 0: turn 1 side 1 Splashes (count 3 -> 4), then side 0's Roar (priority -6) drags in side 1's mon 1 with
        count 0; turn 2 the entrant's Fake Out (count 0 -> 1, data/moves.ts:5103) hits and flinches side 0's Roar, so side
        1 keeps mon 1 and side 0's count still rises (a flinched runMove counts). Lane 1 (control): side 1's own active,
        count 3, uses Fake Out on turn 1 and fails its Try (count 4 > 1)."""
        lanes = [(ROAR, merge(COUNT(3, 1), at('moves', (1, 1, 0), FAKEOUT))), (SPLASH, merge(COUNT(3, 1), FOE(FAKEOUT)))]
        s1 = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.side(s1, 'active', 1).tolist(), [1, 0])
        self.assertEqual(self.side(s1, 'active_move_actions', 1).tolist(), [0, 4])
        self.assertEqual(self.at(s1, 'hp', 0).tolist(), [320, 320])
        s2 = self.play(s1, self.chance(2))
        self.assertLess(int(self.at(s2, 'hp', 0)[0]), 320)
        self.assertEqual(int(self.side(s2, 'active', 1)[0]), 1)
        self.assertEqual(self.side(s2, 'active_move_actions', 1).tolist(), [1, 5])
        self.assertEqual(self.side(s2, 'active_move_actions', 0).tolist(), [2, 2])
        self.assertEqual(int(self.at(s2, 'hp', 0)[1]), 320)


# ------------------------------------------------------------------------------------------------ seat order

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SeatOrderTests(W12Harness, unittest.TestCase):
    LANES = [(FAKEOUT, FOE(TACKLE)), (DREAMEATER, merge(HP(100), ASLEEP(1))), (SNORE, merge(ASLEEP(), FOE(TACKLE))),
             (SMELLINGSALTS, PARALYSED()), (REVENGE, FOE(TACKLE)), (WEATHERBALL, WEATHER(W_RAIN)),
             (FAKEOUT, merge(FOE(TACKLE), COUNT(1))), (DREAMEATER, ABILITY(LIQUIDOOZE))]

    @staticmethod
    def swap(tree):
        import jax
        import jax.numpy as j
        return jax.tree_util.tree_map(lambda x:j.flip(x, axis=1) if x.ndim >= 2 and x.shape[1] == 2 else x, tree)

    def test_mirrored_seats_give_the_mirrored_result(self):
        state, chance = self.build(self.LANES), self.chance(N, secondary=[99, 99, 0, 99, 99, 99, 99, 99])
        s = self.play(state, chance)
        m = self.play(self.swap(state), self.swap(chance))
        for name in ('hp', 'status', 'status_counter', 'substitute_hp', 'sleep_skipped', 'active_move_actions', 'pp',
                     'volatile'):
            with self.subTest(field=name):
                np.testing.assert_array_equal(np.flip(np.asarray(getattr(m, name)), axis=1), np.asarray(getattr(s, name)))


# ------------------------------------------------------------------------------------------------ planners (X20)

class PlannerTests(unittest.TestCase):
    """Through each planner's real plan_for_state (the W03b PlannerDeclarationTests construction). Like those tests,
    these return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until the planners' pins are refreshed for wave 3."""
    NEW = ['fakeout', 'snore', 'smellingsalts', 'weatherball', 'dreameater', 'revenge']

    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from gpu_engine.finite_law import Observation
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.Observation = future_state, Observation
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def gated_rows(self, names):
        """The real module rows (gated_moves.from_metadata) as host lists; types from the full Gen 3 list."""
        if not HAS_JAX:
            # Host literals equal to gated_moves.FLINCH_CHANCE (data/moves.ts:5108-5111, :17169-17172).
            return {'flinch_chance': [{'fakeout': 100, 'snore': 30}.get(n, 0) for n in names]}
        from gpu_engine import gated_moves
        real = gated_moves.from_metadata({'vocabulary': dict(moves=names, types=TYPES)})
        return {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}

    def plan(self, planner, side0, side1='tackle', *, gated=True, merged=False, faster=0, foe_ability=None, count=(0, 0),
             bench_fakeout=False):
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        for name in self.NEW:
            if name not in names:
                names.append(name)
        if 'innerfocus' not in meta['vocabulary']['abilities']:
            meta['vocabulary']['abilities'].append('innerfocus')
        data['moves'][0][0][0] = names.index(side0)
        data['moves'][1][0][0] = names.index(side1)
        if bench_fakeout:
            data['moves'][0][1][0] = names.index('fakeout')
        if faster == 1:
            for p in range(6):
                data['stats'][1][p][5] = 400
        if foe_ability is not None:
            data['ability'][1][0] = meta['vocabulary']['abilities'].index(foe_ability)
        with_count(data, count)
        t = self.table(meta)
        for name in self.NEW:
            t['power'][names.index(name)] = 40
        t['priority'][names.index('fakeout')] = 1
        rows = self.gated_rows(names)
        if gated:
            t['gated_moves'] = rows
        if merged:
            t['secondary']['chance'] = [c or f for c, f in zip(t['secondary']['chance'], rows['flinch_chance'])]
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            return planner.plan_for_state(data, None, (0, 0), t, meta, cap=100_000_000)

    def axis(self, plan, name):
        return next(a for a in plan.axes if a.coordinate == name)

    def declared(self, plan, name):
        return set(self.axis(plan, name).observations)

    def test_fake_out_flinch_declared_from_the_gated_row_in_both_speed_orders(self):
        """Mutation negative: either planner not declaring Fake Out's flinch fails here (the host secondary row is NOT
        merged, so only the W12 predicate declares it)."""
        lt = lambda v:self.Observation('less_than', v)
        for planner in self.planners:
            for faster in (0, 1):
                with self.subTest(planner=planner.__name__, faster=faster):
                    plan = self.plan(planner, 'fakeout', faster=faster)
                    self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                    self.assertLessEqual({lt(100), lt(200)}, self.declared(plan, 'secondary.0'))
                    self.assertEqual(self.declared(plan, 'secondary.1'), set())
                    # Seat 1's Fake Out declares seat 1's column.
                    other = self.plan(planner, 'tackle', 'fakeout', faster=faster)
                    self.assertIsInstance(other, planner.ConsumerPlan, other)
                    self.assertLessEqual({lt(100), lt(200)}, self.declared(other, 'secondary.1'))

    def test_merged_secondary_row_declares_it_too_and_snore_declares_30(self):
        lt = lambda v:self.Observation('less_than', v)
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                merged = self.plan(planner, 'fakeout', gated=False, merged=True)
                self.assertIsInstance(merged, planner.ConsumerPlan, merged)
                self.assertLessEqual({lt(100), lt(200)}, self.declared(merged, 'secondary.0'))
                snore = self.plan(planner, 'snore')
                self.assertIsInstance(snore, planner.ConsumerPlan, snore)
                self.assertLessEqual({lt(30), lt(60)}, self.declared(snore, 'secondary.0'))

    def test_failure_and_inner_focus_controls(self):
        """Failure control: Tackle (no flinch row) declares nothing on secondary.0; Smelling Salts, Weather Ball, Dream
        Eater and Revenge add no coordinate. Inner Focus control: the declaration is unchanged (the step's Inner Focus
        removes the flinch, never a read, so the planner over-declares)."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                for move in ('tackle', 'smellingsalts', 'weatherball', 'dreameater', 'revenge'):
                    plan = self.plan(planner, move)
                    self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                    self.assertEqual(self.declared(plan, 'secondary.0'), set(), move)
                focus = self.plan(planner, 'fakeout', foe_ability='innerfocus')
                plain = self.plan(planner, 'fakeout')
                self.assertIsInstance(focus, planner.ConsumerPlan, focus)
                self.assertEqual(self.declared(focus, 'secondary.0'), self.declared(plain, 'secondary.0'))

    def test_active_move_actions_is_part_of_the_conditioned_identity(self):
        """A nonzero count beside the active's Fake Out refuses the whole root (future_state's native gap), so no plan can
        merge roots that differ in it where Fake Out is usable; with Fake Out only on the bench the count is inert."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                fresh = self.plan(planner, 'fakeout', count=(0, 0))
                self.assertIsInstance(fresh, planner.ConsumerPlan, fresh)
                used = self.plan(planner, 'fakeout', count=(1, 0))
                self.assertIsInstance(used, self.mapping.Refused)
                self.assertIn('ACTIVE_MOVE_ACTIONS_UNREPRESENTED', {g.code for g in used.gaps})
                inert = self.plan(planner, 'tackle', count=(1, 3), bench_fakeout=True)
                self.assertIsInstance(inert, planner.ConsumerPlan, inert)


# ------------------------------------------------------------------------------------------------ native mapping

class NativeMappingTests(unittest.TestCase):
    """future_state's FIELD_POLICY row and refusal (no planner pin involved)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import future_state
        from test_gpu_engine_future_state import FAKE, action_fixture
        cls.f, cls.FAKE, cls.action_fixture = future_state, FAKE, staticmethod(action_fixture)

    def native(self, count, moves0=None, moves_bench=None):
        data, meta = self.action_fixture()
        meta['vocabulary']['moves'] += ['fakeout']
        fo = meta['vocabulary']['moves'].index('fakeout')
        if moves0 is not None:
            data['moves'][0][0] = [fo if m == 'fakeout' else 1 for m in moves0]
        if moves_bench is not None:
            data['moves'][0][1] = [fo if m == 'fakeout' else 1 for m in moves_bench]
        with_count(data, count)
        # The public entry: _sample freezes the fixture's nested lists to tuples before _prepare (_shape accepts only
        # int/bool or tuples). The private _native_input_from_data expects an already-sampled record.
        return self.f.native_input_from_jax(data, None, meta, module=self.FAKE)

    def test_the_row(self):
        name = 'active_move_actions'
        self.assertEqual(self.f.ACTIVE_MOVE_ACTIONS_FIELD, name)
        self.assertIn(name, self.f.FIELD_POLICY)
        self.assertIn('NO_NATIVE_FIELD', self.f.NATIVE_PATHS[name][0])
        self.assertEqual(self.f.SHAPES[name], (2,))

    def test_refused_only_beside_a_usable_fake_out(self):
        refused = self.native((1, 0), moves0=['fakeout', 'x', 'x', 'x'])
        self.assertIsInstance(refused, self.f.Refused)
        gaps = {(g.field, g.code, g.detail) for g in refused.gaps}
        self.assertIn(('side_one.active_move_actions', 'ACTIVE_MOVE_ACTIONS_UNREPRESENTED', self.f.ACTIVE_MOVE_ACTIONS_REASON),
                      gaps)
        self.assertIsInstance(self.native((0, 0), moves0=['fakeout', 'x', 'x', 'x']), self.f.NativeInput)
        self.assertIsInstance(self.native((2, 2)), self.f.NativeInput)                     # no Fake Out anywhere
        self.assertIsInstance(self.native((2, 0), moves_bench=['fakeout', 'x', 'x', 'x']), self.f.NativeInput)
        bad = self.native((-1, 0))
        self.assertIsInstance(bad, self.f.Refused)
        self.assertIn('INVALID_ACTIVE_MOVE_ACTIONS', {g.code for g in bad.gaps})

    def test_a_historical_state_without_the_leaf_maps(self):
        data, meta = self.action_fixture()
        for name in (*W08_EMPTY, 'active_move_actions'):
            data.pop(name, None)
        out = self.f.native_input_from_jax(data, None, meta, module=self.FAKE)
        self.assertIsInstance(out, self.f.NativeInput, out)
        self.assertNotIn('active_move_actions', dict(out.certificate.input_fields))

    def test_the_count_without_the_w08_leaves_is_a_partial_layout(self):
        """Wave-3 integration (§Waves item 5): no engine wrote active_move_actions without W08's five leaves."""
        data, meta = self.action_fixture()
        for name in W08_EMPTY:
            data.pop(name, None)
        data['active_move_actions'] = [0, 0]
        out = self.f.native_input_from_jax(data, None, meta, module=self.FAKE)
        self.assertIsInstance(out, self.f.Refused)
        self.assertIn('PARTIAL_WAVE3_LAYOUT', {g.code for g in out.gaps})


# ------------------------------------------------------------------------------------------------ fragment

class FragmentTests(unittest.TestCase):
    def test_m11b_fragment(self):
        import json
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm11b.json').read_text(encoding='utf-8'))
        members = {'dreameater', 'fakeout', 'revenge', 'smellingsalts', 'snore', 'weatherball'}
        self.assertEqual(doc['batch'], 'W12')
        self.assertEqual({e['id'] for e in doc['moves']}, members)
        self.assertEqual(doc['retires'], [])
        rules = {c['id']: c['invalid_with'] for c in doc['conditional']}
        self.assertEqual(set(rules), members)
        for move in members:
            self.assertEqual(rules[move], {'items': ['focusband', 'kingsrock']}, move)
        # Mutation negative: the King's Rock refusal on snore (M11b.R4, data/mods/gen3/items.ts:142).
        self.assertIn('kingsrock', rules['snore']['items'])


if __name__ == '__main__':
    unittest.main()
