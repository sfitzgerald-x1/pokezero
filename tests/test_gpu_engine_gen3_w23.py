"""Gen 3 batch W23 (A2 wire): Rain Dish in the existing order-10 / subOrder-3 "ability" residual event.

Wave-6 integration over W05, W07 and W19 (WIRE-RULINGS "W23: A2", X12 row "Rain Dish, 10/3").

Engine changes under test:
- gpu_engine/entry.py: EntryTable.rain_dish, APPENDED after shed_skin (default None), built by from_metadata as
  rain_dish=flag({'raindish'});
- gpu_engine/transition.py: inside the existing ability gate of the order-10 loop, after Shed Skin: weather.effective on
  the CURRENT actives at the handler == RAIN, a living holder heals min(missing, max(1, max_hp // 16)), none at full HP,
  no active_turns gate; the loop's local `hp` is refreshed so the shared heal/status HP write keeps the heal; lifecycle
  mode records Site.RAIN_DISH unhandled (fail closed); the device public leg reveals the ability and writes the HP line
  (pre-item) on a positive heal only;
- gpu_engine/engine_execution_completeness.py: Site.RAIN_DISH = 46;
- gpu_engine/chance_hooks.cjs: raindish joins speedboost / shedskin in the draws[1][0] 'ability_tie' row;
- gpu_engine/ported/a2.json: admits ability raindish, retires nothing.
No residual event, tie, chance stream or state leaf is added (residual_order.py is unchanged).

Simulator (Showdown 24c80eef): data/mods/gen3/abilities.ts:189-199 (raindish: onWeather undefined, onResidualOrder 10,
onResidualSubOrder 3, heal(baseMaxhp / 16) when effectiveWeather() is raindance or primordialsea); sim/battle.ts:2294-2336
(heal: a fraction in (0, 1] becomes 1, truncation, false at 0 HP / full HP, -heal ... [from] ability: Rain Dish with no
[of]); Speed Boost and Shed Skin 10/3 (data/mods/gen4/abilities.ts:417-421, 451-455).

Not here: the W19 x W23 test "Rain Dish 10/3 -> berry 10/4 threshold crossing" with W19's half-HP berries (WIRE-RULINGS
W23 proof and "Same-wave cross tests" item 8) is in tests/test_gpu_engine_gen3_int_wave6_cross.py. PinchCrossingTests below
exercises the same mechanism (the 10/4 item event reads the HP Rain Dish left) with the older quarter-HP pinch berries.

The 0-HP gate is checked on the source (SourceTests): in rain no residual before 10/3 can bring a living holder to 0 HP
without ending the step first (a mid-turn KO pauses for the replacement before any residual).

Harness: tests/test_gpu_engine_gen3_w13.py's (320-HP level-100 lanes, every stat 200, side 0 faster at Speed 301 uses
its slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll), with this batch's own metadata.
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
TEST = 'tests/test_gpu_engine_gen3_w23.py'

TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, FIRE, WATER = 1, 2, 3
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'raindance', 'sunnyday']
STRUGGLE, SPLASH, TACKLE, RAINDANCE, SUNNYDAY = range(1, 6)
ABILITIES = ['_none', 'thickfat', 'raindish', 'speedboost', 'shedskin', 'airlock', 'cloudnine', 'trace']
THICKFAT, RAINDISH, SPEEDBOOST, SHEDSKIN, AIRLOCK, CLOUDNINE, TRACE = range(1, 8)
ITEMS = ['_none', 'leftovers', 'liechiberry']
LEFTOVERS, LIECHI = 1, 2
NONE_WEATHER, RAIN, SUN = 0, 1, 2           # gpu_engine/weather.py:12 (checked in ConstantTests)

RAIN_DISH_GATE = ("table.entry is not None and table.entry.rain_dish is not None and table.weather is not None")
# The live ability gate, wave 1's position-zero lifecycle anchor included (tests/test_gpu_engine_residual_order.py
# ANCHOR_GATE).
ABILITY_GATE = "order in residual_order.POSITIONS['ability'] or _all_positions or (_lifecycle_trace and order == 0)"


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, {'protect': 1, 'mirror': 1, 'contact': 1}),
            row('raindance', 0, WATER, 'Status', True, {'metronome': 1}, pp=5),
            row('sunnyday', 0, FIRE, 'Status', True, {'metronome': 1}, pp=5)]
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


HP = lambda side, hp, max_hp=None: merge({'hp': [((side, 0), hp)]}, {} if max_hp is None else {'max_hp': [((side, 0), max_hp)]})
ABILITY = lambda side, ability: {'ability': [((side, 0), ability)]}
BASE_ABILITY = lambda side, ability: {'base_ability': [((side, 0), ability)]}   # applied after the base copy
ITEM = lambda side, item: {'item': [((side, 0), item)]}
WEATHER = lambda weather, counter=0: {'weather': [((), weather)], 'weather_counter': [((), counter)]}
ACTIVE_TURNS = lambda side, turns: {'active_turns': [((side,), turns)]}
STATUS = lambda side, status: {'status': [((side, 0), status)]}
FOE = lambda move: {'moves': [((1, 0, 0), move)]}
EQUAL_SPEED = {'stats': [((0, 0, 5), 200)]}
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
HOLDER = merge(ABILITY(0, RAINDISH), HP(0, 100))      # side 0's Rain Dish holder at 100 / 320


def module(path):
    return ast.parse((ROOT / path).read_text(encoding='utf-8'))


def residual_loop():
    tree = module('gpu_engine/transition.py')
    step = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')
    return next(n for n in ast.walk(step) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                and n.target.id == 'order' and ast.unparse(n.iter) == 'range(residual_order.EVENTS)')


def same_expr(node, source):
    """Structural equality of an expression node with `source` (ast.dump, positions excluded). The gates are compared this
    way, not by ast.unparse text: ast.unparse raises the context precedence for each successive operand of a BoolOp, so it
    prints the third comparison parenthesized ('... and (table.weather is not None)') and the plain text never matches.
    tests/test_gpu_engine_residual_order.py's same() compares statements the same way."""
    return ast.dump(node) == ast.dump(ast.parse(source, mode='eval').body)


def rain_dish_block():
    loop = residual_loop()
    gate = next(n for n in loop.body if isinstance(n, ast.If) and same_expr(n.test, ABILITY_GATE))
    blocks = [n for n in gate.body if isinstance(n, ast.If) and same_expr(n.test, RAIN_DISH_GATE)]
    return loop, gate, blocks


# ---------------------------------------------------------------------------------------------------------------------
# No JAX.

class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/a2.json and its X24 literal delta."""

    def test_schema_member_and_no_retirement(self):
        d = json.loads((ROOT / 'gpu_engine' / 'ported' / 'a2.json').read_text(encoding='utf-8'))
        self.assertEqual((d['schema'], d['batch']), ('pokezero.ported.fragment.v1', 'W23'))
        self.assertEqual([(e['id'], e['family'], e['source'], e['test']) for e in d['abilities']],
                         [('raindish', 'A2', 'data/mods/gen3/abilities.ts:189', TEST)])
        self.assertEqual((d['moves'], d['items'], d['conditional'], d['retires']), ([], [], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})

    def test_the_literal_delta_row_and_the_loaded_list(self):
        import test_gpu_engine_ported_refusal as refusal
        from gpu_engine import ported
        self.assertEqual(refusal.FRAGMENT_DELTAS['a2.json'], ('W23', refusal._ids('ability', 'raindish'), ()))
        self.assertIn('raindish', ported.ABILITIES)
        # Only this fragment admits it (no SHARED_ADMISSIONS entry), and B00 still refuses it on its own.
        self.assertNotIn(('ability', 'raindish'), refusal.SHARED_ADMISSIONS)
        self.assertNotIn('raindish', refusal.b00().abilities)

    def test_the_proof_family_is_today_with_its_table_leaf(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'proof_families.json').read_text(encoding='ascii'))
        family = doc['families']['A-raindish']
        self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None))
        self.assertEqual(doc['spec']['member_checks']['A-raindish'],
                         {'raindish': {'numerical': {'class': 'table', 'leaves': ['.entry.rain_dish']}}})
        # The cross families the WIRE-RULINGS proof names are still recorded on it.
        self.assertEqual({c['family'] for c in family['spec']['cross_family']}, {'S07', 'A-weathersuppress'})


class ConstantTests(unittest.TestCase):
    def test_no_new_residual_event_tie_or_kind(self):
        """W23 adds nothing to residual_order.py: the 10/3 pair is events 0-1, one tie pair (0), draws[:,1,0]. The last
        two kinds, uproar (events 20-21) and taunt (events 22-23), are W06's (wave 5) and W10's (wave 7)."""
        from gpu_engine import residual_order as ro
        self.assertEqual(ro.KINDS, ('ability', 'heal', 'seed', 'status', 'wrap', 'encore', 'yawn', 'ingrain', 'nightmare',
                                    'curse', 'uproar', 'taunt'))
        self.assertEqual(ro.EVENTS, 24)
        self.assertEqual((ro.EVENT_KIND[:2], ro.EVENT_SIDES[:2], ro.EVENT_SUBORDER[:2], ro.TIE_PAIR[:2]),
                         (('ability', 'ability'), (0, 1), (3, 3), (0, 0)))
        self.assertEqual(ro.EVENT_KIND.count('ability'), 2)
        # The ability and heal kinds share position 2 (equal Speed, the first of the ability pair): the position where
        # the shared heal/status HP write would overwrite an unrefreshed local (EqualSpeedTieTests exercises it).
        self.assertIn(2, ro.POSITIONS['ability'] & ro.POSITIONS['heal'])

    def test_the_tie_orders_the_pair_only(self):
        """At equal Speed the two 10/3 events order by draws[1][0] ^ side; at any Speed gap the faster side's goes first."""
        from gpu_engine import residual_order as ro
        for draw in (0, 1):
            k0, k1 = (ro.event_key(200, 3, draw ^ side) for side in (0, 1))
            self.assertEqual(k0 < k1, draw == 0)
        self.assertLess(ro.event_key(201, 3, 1), ro.event_key(200, 3, 0))

    @unittest.skipUnless(HAS_JAX, 'weather imports JAX')
    def test_weather_constants(self):
        from gpu_engine import weather
        self.assertEqual((weather.NONE, weather.RAIN, weather.SUN), (NONE_WEATHER, RAIN, SUN))

    @unittest.skipUnless(HAS_JAX, 'engine_execution_completeness imports JAX')
    def test_accounting_site(self):
        from gpu_engine import engine_execution_completeness as ex
        self.assertEqual(int(ex.Site.RAIN_DISH), 46)
        self.assertEqual(sorted(int(s) for s in ex.Site), list(range(1, 47)))   # contiguous: the ledger's bound check


class SourceTests(unittest.TestCase):
    """The handler's placement and its gates, as source (AST)."""

    def test_one_rain_dish_block_inside_the_ability_gate_before_the_heal(self):
        loop, gate, blocks = rain_dish_block()
        self.assertEqual(len(blocks), 1)
        everywhere = [n for n in ast.walk(loop) if isinstance(n, ast.If) and same_expr(n.test, RAIN_DISH_GATE)]
        self.assertEqual(everywhere, blocks)      # nowhere else in the loop
        healed = next(n for n in loop.body if isinstance(n, ast.Assign) and ast.unparse(n) == 'healed = hp')
        self.assertLess(loop.body.index(gate), loop.body.index(healed))
        # After Speed Boost and Shed Skin in the same gate.
        self.assertIs(gate.body[-1], blocks[0])

    def test_effective_weather_at_the_handler(self):
        _, _, (block,) = rain_dish_block()
        calls = [n for n in ast.walk(block) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'climate.effective']
        self.assertEqual(len(calls), 1)
        self.assertEqual([ast.unparse(a) for a in calls[0].args],
                         ['table.weather', 'work.weather', 'work.ability[rows[:, None], sides, work.active]',
                          'work.hp[rows[:, None], sides, work.active]'])
        loaded = {n.id for n in ast.walk(block) if isinstance(n, ast.Name)}
        self.assertNotIn('effective_weather', loaded)      # never the pre-loop snapshot
        self.assertNotIn('weather', loaded)                # nor the clock's local
        compares = {ast.unparse(n) for n in ast.walk(block) if isinstance(n, ast.Compare)}
        self.assertIn('_rain_dish_weather == climate.RAIN', compares)
        self.assertIn('_rain_dish_old > 0', compares)                     # no heal at 0 HP
        self.assertIn('_rain_dish_old < _rain_dish_max', compares)        # none at full HP

    def test_amount_current_ability_and_no_active_turns_gate(self):
        _, _, (block,) = rain_dish_block()
        text = ast.unparse(block)
        self.assertIn('jnp.minimum(_rain_dish_max, _rain_dish_old + jnp.maximum(1, _rain_dish_max // 16))', text)
        self.assertIn('table.entry.rain_dish[_active(work.ability, work, side)]', text)
        self.assertNotIn('active_turns', text)
        self.assertNotIn('base_ability', text)

    def test_hp_refresh_accounting_and_public_writes(self):
        _, _, (block,) = rain_dish_block()
        assigns = [ast.unparse(n) for n in block.body if isinstance(n, ast.Assign)]
        self.assertIn('hp = jnp.where(_rain_dish_heal, _rain_dish_new, hp)', assigns)
        self.assertIn('work = work._replace(hp=_set_active(work.hp, work, side, _rain_dish_new))', assigns)
        self.assertLess(assigns.index('work = work._replace(hp=_set_active(work.hp, work, side, _rain_dish_new))'),
                        assigns.index('hp = jnp.where(_rain_dish_heal, _rain_dish_new, hp)'))
        lifecycle = [n for n in block.body if isinstance(n, ast.If) and ast.unparse(n.test) == '_lifecycle_trace']
        self.assertEqual(len(lifecycle), 1)
        self.assertEqual(ast.unparse(lifecycle[0].body[0]),
                         '_public_trace = execution_accounting.unhandled_attempt(_public_trace, '
                         'execution_accounting.Site.RAIN_DISH, side, active=_rain_dish_attempt)')
        device = [n for n in block.body if isinstance(n, ast.If) and ast.unparse(n.test) == '_device_public is not None']
        self.assertEqual(len(device), 1)
        self.assertEqual([ast.unparse(n) for n in device[0].body],
                         ['device_public.reveal_ability(_device_public, work, side, _rain_dish_heal)',
                          'device_public.hp_line(_device_public, work, side, _rain_dish_heal, '
                          'source_class=device_public.HP_PRE_ITEM)'])

    def test_entry_table_suffix_and_factory_keyword(self):
        tree = module('gpu_engine/entry.py')
        table = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'EntryTable')
        fields = [n for n in table.body if isinstance(n, ast.AnnAssign)]
        self.assertEqual([n.target.id for n in fields[-2:]], ['shed_skin', 'rain_dish'])
        self.assertEqual(ast.unparse(fields[-1]), 'rain_dish: jax.Array | None = None')
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'from_metadata')
        call = factory.body[-1].value
        self.assertEqual(ast.unparse(call.args[-1]), "flag({'shedskin'})")    # positional prefix unchanged
        self.assertEqual([ast.unparse(k) for k in call.keywords], ["rain_dish=flag({'raindish'})"])

    def test_simulator_adapter_tie_tag(self):
        text = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        line = next(l for l in text.splitlines() if "speedboost:['ability_tie',1,0,3]" in l)
        self.assertIn("shedskin:['ability_tie',1,0,3]", line)
        self.assertIn("raindish:['ability_tie',1,0,3]", line)
        self.assertEqual(text.count("raindish:['ability_tie',1,0,3]"), 1)

    def test_mirrors_none(self):
        """README rule 8: no chance stream (ChanceInputs), no saved leaf (BattleState), and the planners' draws.1.0 rule is
        the pair's unchanged inactive classification (each 10/3 handler changes only its own holder and cannot KO)."""
        transition = module('gpu_engine/transition.py')
        state = module('gpu_engine/state.py')
        def names(tree, cls):
            node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
            return [n.target.id for n in node.body if isinstance(n, ast.AnnAssign)]
        # W08's delayed_accuracy, W06's lock_fatigue and W19's item_pick are the last three streams: W23 appended none after.
        self.assertEqual(names(transition, 'ChanceInputs')[-3:], ['delayed_accuracy', 'lock_fatigue', 'item_pick'])
        for cls, tree in (('ChanceInputs', transition), ('BattleState', state)):
            self.assertFalse([n for n in names(tree, cls) if 'rain' in n], cls)
        rule = ('inactive("draws.1.0","Speed Boost/Shed Skin paired callbacks change only their own holder; neither can '
                'KO or alter the frozen residual ordering")')
        for path in ('gpu_engine/chance_consumers.py', 'gpu_engine/phase_d_chance.py'):
            self.assertEqual((ROOT / path).read_text(encoding='utf-8').count(rule), 1, path)

    def test_x12_row(self):
        text = (ROOT / 'docs' / 'gen3' / 'WIRE-RULINGS.md').read_text(encoding='utf-8')
        row = next(l for l in text.splitlines() if '**A2 (W23)**' in l)
        self.assertIn('**Rain Dish**', row)
        self.assertIn('**10/3**', row)


class SimulatorPinTests(unittest.TestCase):
    """The pinned Gen 3 handler's literals (data/mods/gen3/abilities.ts:189-199)."""

    def test_raindish_literals(self):
        from _showdown_root import engine_showdown_root
        text = (engine_showdown_root() / 'data' / 'mods' / 'gen3' / 'abilities.ts').read_text(encoding='utf-8')
        start = text.index('\traindish: {')
        block = text[start:text.index('\n\t},', start)]
        for literal in ('onWeather: undefined', 'onResidualOrder: 10,', 'onResidualSubOrder: 3,',
                        "['raindance', 'primordialsea'].includes(pokemon.effectiveWeather())",
                        'this.heal(pokemon.baseMaxhp / 16);'):
            self.assertIn(literal, block)


# ---------------------------------------------------------------------------------------------------------------------
# JAX: the real step.

class StepHarness:
    """step_with_chance on authored states (tests/test_gpu_engine_gen3_w13.py's StepHarness, this batch's metadata)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        """lanes: (side 0's slot-0 move, edits). base_ability edits are applied after base_ability copies ability."""
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=2323)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            ability=j.full_like(s.ability, THICKFAT), base_ability=j.full_like(s.base_ability, THICKFAT),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        late = []
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:
                    if field == 'base_ability':late.append((lane, tuple(index), value))
                    else:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        for lane, index, value in late:arrays['base_ability'][(lane,) + index] = value
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, ability_tie=0):
        """W13's chance (no crit, maximum roll, accuracy and secondary pass), with draws[:,1,0] (the 10/3 pair's tie) set
        per lane. shed_skin 0 (a Shed Skin holder cures); W05's multihit and W19's item_pick are explicit zeros."""
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        d[:, 1, 0] = np.broadcast_to(np.asarray(ability_tie, np.int32), (n,))
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.zeros((n, 8), j.int32),
                                   multihit=j.zeros((n, 2, 20), j.int32), item_pick=z)

    def play(self, lanes, ability_tie=0, table=None):
        import jax.numpy as j
        s = self.build(lanes)
        n = len(lanes)
        out = self.step(s, j.zeros((n, 2), j.int32), self.table if table is None else table, self.chance(n, ability_tie))
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        self.assertFalse(bool(np.asarray(out.state.pending_residual).any()))     # every lane completed its residual
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(StepHarness, unittest.TestCase):
    def test_rows(self):
        from gpu_engine import entry
        self.assertEqual(entry.EntryTable._fields[-2:], ('shed_skin', 'rain_dish'))
        self.assertIsNone(entry.EntryTable._field_defaults['rain_dish'])
        e = self.table.entry
        self.assertEqual(np.asarray(e.rain_dish).tolist(), [n == 'raindish' for n in ABILITIES])
        self.assertEqual(np.asarray(e.speed_boost).tolist(), [n == 'speedboost' for n in ABILITIES])
        self.assertEqual(np.asarray(e.shed_skin).tolist(), [n == 'shedskin' for n in ABILITIES])
        self.assertEqual(np.asarray(self.table.weather.suppressor).tolist(), [n in ('airlock', 'cloudnine') for n in ABILITIES])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RainDishHealTests(StepHarness, unittest.TestCase):
    def test_weather_amount_and_gates(self):
        """Side 0's holder at 100 / 320 unless stated; both Splash. 0 permanent (Drizzle-kind, counter 0) rain: +20.
        1 no weather. 2 Rain Dance mid-way (counter 3): +20, the rain stays. 3 Rain Dance's LAST turn (counter 1): the
        order-8 clock ends it before 10/3, no heal. 4 sun. 5 a non-holder in rain (control). 6 full HP: nothing. 7 max HP
        15 at 10: max(1, 15 // 16) = 1. 8 at 315: capped at 320. 9 active_turns 0 still heals (no activeTurns gate, unlike
        Speed Boost). 10 active_turns 1."""
        lanes = [(SPLASH, merge(HOLDER, WEATHER(RAIN, 0))), (SPLASH, HOLDER), (SPLASH, merge(HOLDER, WEATHER(RAIN, 3))),
                 (SPLASH, merge(HOLDER, WEATHER(RAIN, 1))), (SPLASH, merge(HOLDER, WEATHER(SUN, 0))),
                 (SPLASH, merge(HP(0, 100), WEATHER(RAIN, 0))), (SPLASH, merge(ABILITY(0, RAINDISH), WEATHER(RAIN, 0))),
                 (SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 10, 15), WEATHER(RAIN, 0))),
                 (SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 315), WEATHER(RAIN, 0))),
                 (SPLASH, merge(HOLDER, WEATHER(RAIN, 0), ACTIVE_TURNS(0, 0))),
                 (SPLASH, merge(HOLDER, WEATHER(RAIN, 0), ACTIVE_TURNS(0, 1)))]
        s = self.play(lanes)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 100, 120, 100, 100, 100, 320, 11, 320, 120, 120])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * len(lanes))
        self.assertEqual(np.asarray(s.weather).tolist(), [RAIN, 0, RAIN, 0, SUN, RAIN, RAIN, RAIN, RAIN, RAIN, RAIN])
        self.assertEqual(self.at(s, 'ability', 0).tolist()[:5], [RAINDISH] * 5)

    def test_rain_set_this_turn(self):
        """The slower side 1 uses Rain Dance this turn (no weather before): the order-8 clock leaves it, so the 10/3
        handler sees rain and heals. Control: Sunny Day."""
        lanes = [(SPLASH, merge(HOLDER, FOE(RAINDANCE))), (SPLASH, merge(HOLDER, FOE(SUNNYDAY)))]
        s = self.play(lanes)
        self.assertEqual(np.asarray(s.weather).tolist(), [RAIN, SUN])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 100])

    def test_air_lock_and_cloud_nine_on_either_side(self):
        """0 the holder's foe holds Air Lock, 1 Cloud Nine: no heal (the field keeps its rain). 2 / 3 the holder on side 1
        and the suppressor on side 0. 4 the side-1 holder unsuppressed (mirror control)."""
        side1 = merge(ABILITY(1, RAINDISH), HP(1, 100))
        lanes = [(SPLASH, merge(HOLDER, ABILITY(1, AIRLOCK), WEATHER(RAIN))),
                 (SPLASH, merge(HOLDER, ABILITY(1, CLOUDNINE), WEATHER(RAIN))),
                 (SPLASH, merge(side1, ABILITY(0, AIRLOCK), WEATHER(RAIN))),
                 (SPLASH, merge(side1, ABILITY(0, CLOUDNINE), WEATHER(RAIN))),
                 (SPLASH, merge(side1, WEATHER(RAIN)))]
        s = self.play(lanes)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [100, 100, 320, 320, 320])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 100, 100, 120])
        self.assertEqual(np.asarray(s.weather).tolist(), [RAIN] * 5)

    def test_current_ability_not_the_set_ability(self):
        """0 a copied Rain Dish (current ability Rain Dish, set ability Trace): heals. 1 a replaced one (set ability Rain
        Dish, current Thick Fat): no heal. The handler reads the current ability."""
        lanes = [(SPLASH, merge(HOLDER, BASE_ABILITY(0, TRACE), WEATHER(RAIN))),
                 (SPLASH, merge(HP(0, 100), BASE_ABILITY(0, RAINDISH), WEATHER(RAIN)))]
        s0 = self.build(lanes)
        self.assertEqual((self.at(s0, 'ability', 0).tolist(), self.at(s0, 'base_ability', 0).tolist()),
                         ([RAINDISH, THICKFAT], [TRACE, RAINDISH]))
        s = self.play(lanes)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 100])

    def test_a_faster_foe_puts_the_holder_last(self):
        """Side 1 at Speed 400: side 0's 10/3 event sorts after side 1's whole list (position 11, shared with Nightmare)."""
        s = self.play([(SPLASH, merge(HOLDER, FASTER_FOE, WEATHER(RAIN)))])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SameHolderItemTests(StepHarness, unittest.TestCase):
    def test_rain_dish_then_leftovers(self):
        """3 before 4 on the same holder: 100 -> 120 (Rain Dish) -> 140 (Leftovers). 1 no rain: Leftovers alone, 120.
        2 at 300 in rain: Rain Dish caps at 320, Leftovers then finds full HP (no change, the item kept)."""
        lanes = [(SPLASH, merge(HOLDER, ITEM(0, LEFTOVERS), WEATHER(RAIN))), (SPLASH, merge(HOLDER, ITEM(0, LEFTOVERS))),
                 (SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 300), ITEM(0, LEFTOVERS), WEATHER(RAIN)))]
        s = self.play(lanes)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [140, 120, 320])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [LEFTOVERS] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PinchCrossingTests(StepHarness, unittest.TestCase):
    """The 10/4 item event reads the HP Rain Dish left (the reviewer's "Read the updated HP at the following item event"),
    through the older quarter-HP pinch berry (items.consume_pinch: hp*4 <= max_hp). The W19 x W23 test is in
    tests/test_gpu_engine_gen3_int_wave6_cross.py."""

    def test_the_heal_lifts_the_holder_over_the_threshold(self):
        """0 Liechi at 80 / 320 in rain: Rain Dish -> 100, 400 > 320, the berry is NOT eaten. 1 no rain: 80 * 4 = 320,
        eaten, Attack +1. 2 at 60 in rain: -> 80, still at the threshold, eaten."""
        lanes = [(SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 80), ITEM(0, LIECHI), WEATHER(RAIN))),
                 (SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 80), ITEM(0, LIECHI))),
                 (SPLASH, merge(ABILITY(0, RAINDISH), HP(0, 60), ITEM(0, LIECHI), WEATHER(RAIN)))]
        s = self.play(lanes)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [100, 80, 80])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [LIECHI, 0, 0])
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 0].tolist(), [0, 1, 1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class EqualSpeedTieTests(StepHarness, unittest.TestCase):
    """Equal Speed (both 200): the 10/3 pair is positions 2 and 3, ordered by draws[1][0]. With draw 0 the holder's event
    is position 2, also a heal position, where the shared heal/status HP write stores where(heal_event, healed, hp): the
    refreshed local keeps the heal there. One tie pair, whichever handler the opponent runs."""

    def run_pair(self, foe_edits):
        lanes = [(SPLASH, merge(HOLDER, EQUAL_SPEED, WEATHER(RAIN), ACTIVE_TURNS(0, 1), ACTIVE_TURNS(1, 1), foe_edits))] * 2
        return self.play(lanes, ability_tie=[0, 1])

    def test_against_speed_boost(self):
        s = self.run_pair(ABILITY(1, SPEEDBOOST))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 120])
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, 4].tolist(), [1, 1])

    def test_against_shed_skin(self):
        s = self.run_pair(merge(ABILITY(1, SHEDSKIN), STATUS(1, self.m.BRN)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 120])
        self.assertEqual(self.at(s, 'status', 1).tolist(), [0, 0])          # cured at 10/3, before the burn's 10/6
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320])

    def test_against_rain_dish(self):
        s = self.run_pair(merge(ABILITY(1, RAINDISH), HP(1, 100)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 120])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [120, 120])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LifecycleAttemptTests(unittest.TestCase):
    """Lifecycle mode: the Rain Dish attempt enters the execution ledger as Site.RAIN_DISH, unhandled (fail closed), as
    tests/test_gpu_engine_execution_actual_site_attempts.py checks Speed Boost's. Its fixture: both sides' leads, side 0
    uses Rain Dance, so the 10/3 handlers run in rain; the Rain Dish row is set synthetically on the leads' ability."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_execution_actual_site_attempts as sites
        cls.base = sites.ActualSiteAttemptTests
        cls.base.setUpClass.__func__(cls)
        for name in ('tape', 'state', 'run_step', 'sites', 'assert_unknown'):
            setattr(cls, name, getattr(cls.base, name))

    def test_rain_dish_attempts_enter_exactly_once_per_side(self):
        from gpu_engine import engine_execution_completeness as accounting
        state = self.state();ability = int(state.ability[0, 0, 0])
        self.assertEqual(int(state.ability[0, 1, 0]), ability)
        table = self.f.table._replace(entry=self.f.table.entry._replace(
            rain_dish=self.f.table.entry.rain_dish.at[ability].set(True)))
        tape = self.run_step(state, table)
        for row in range(2):self.assert_unknown(tape, row, [accounting.Site.RAIN_DISH] * 2, turnloop=True)
        # Control: the same fixture without the synthetic row enters only the turn-loop prefix.
        tape = self.run_step(state)
        for row in range(2):self.assertEqual(self.sites(tape, row), [int(accounting.Site.TURNLOOP_PREFIX)])


if __name__ == '__main__':
    unittest.main()
