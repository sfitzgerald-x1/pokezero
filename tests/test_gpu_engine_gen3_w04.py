"""Gen 3 batch W04 (M05 wire): Reflect, Light Screen, Brick Break, Safeguard and Mist through the real step.

Engine changes under test (the module gpu_engine/side_conditions.py is batch M05-mod's, frozen, tested in
tests/test_gpu_engine_gen3_side_conditions.py):
- gpu_engine/state.py: four [B,2] int32 side counters appended to BattleState (reflect_counter, light_screen_counter,
  safeguard_counter, mist_counter; 0 in empty_state), mapped by name through side_conditions.from_state / to_state;
- gpu_engine/transition.py: MoveTable.side_conditions (appended, default None) built by tables_from_metadata; in the step,
  the set site (5 turns, a duplicate fails), the screen at every gen3_damage call (Brick Break's rows cleared, crits
  ignore it inside gen3_damage), Brick Break's removal after accuracy / Protect / immunity and before damage, Safeguard on
  the primary status, the primary confusion and Yawn, Mist on the primary target drops (capped, after the ability), and
  the side residual (orders 1-4, before Wish);
- gpu_engine/ported/m05.json: the four setters admitted, B00's Brick Break conditional retired, later-batch and
  out-of-step interactions refused at pool level.

Simulator (Showdown 24c80eef, Gen 3 view):
- Reflect data/moves.ts:14847-14887 (accuracy true :14849, pp 20 :14853, flags snatch/metronome :14855, duration 5
  :14858), data/mods/gen4/moves.ts:1126-1143 (Physical, not a crit, x0.5 singles :1131-1139; side residual order 1
  :1140);
- Light Screen data/moves.ts:10322-10361 (pp 30, duration 5 :10333), data/mods/gen4/moves.ts:745-762 (Special; order 2
  :759);
- Mist data/moves.ts:12081-12122 (pp 30, duration 5 :12092, onTryBoost :12093-12108), data/mods/gen4/moves.ts:934-941
  (order 3 :938); capped deltas sim/battle.ts:2066-2068;
- Safeguard data/moves.ts:15579-15634 (pp 25, duration 5 :15590, onSetStatus :15598-15609, onTryAddVolatile
  :15610-15617), data/mods/gen4/moves.ts:1174-1181 (order 4 :1178);
- Brick Break data/mods/gen3/moves.ts:107-115 (onTryHit removes reflect and lightscreen from the foe side);
- addSideCondition returns false without onSideRestart sim/side.ts:424-425; removeSideCondition / SideEnd
  sim/side.ts:458-464; the residual decrement sim/battle.ts:530-537.

Checks: the fragment and the step source (no JAX); table rows; behaviour through jitted step_with_chance on authored
lanes (side 0 faster at Speed 301 uses its slot-0 move, side 1 Splash unless stated; every stat 200, HP 320, level 100,
both Normal; no crit (draw 15) and the maximum damage roll (draw 15) unless stated); the draws the members read; and both
planners through plan_for_state.
"""
import ast
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w04.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, FIRE, WATER, ELECTRIC, FIGHTING, GHOST = 1, 2, 3, 4, 7, 14

SETTERS = ('reflect', 'lightscreen', 'mist', 'safeguard')
# The Gen 3 view of each setter: accuracy true, Status, pp, the condition, its duration and its side residual order.
SIMULATOR = {
    'reflect': dict(pp=20, condition='reflect', duration=5, order=1),          # data/moves.ts:14853,:14856,:14858; gen4 :1140
    'lightscreen': dict(pp=30, condition='lightscreen', duration=5, order=2),  # data/moves.ts:10333; gen4 :759
    'mist': dict(pp=30, condition='mist', duration=5, order=3),                # data/moves.ts:12092; gen4 :938
    'safeguard': dict(pp=25, condition='safeguard', duration=5, order=4),      # data/moves.ts:15590; gen4 :1178
}


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm05.json').read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m05.json in the pokezero.ported.fragment.v1 format (no JAX needed)."""

    def test_schema_members_and_the_retirement(self):
        d = fragment_doc()
        self.assertEqual(d['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(d['batch'], 'W04')
        self.assertEqual({e['id']: e['source'] for e in d['moves']},
                         {'reflect': 'data/mods/gen4/moves.ts:1126', 'lightscreen': 'data/mods/gen4/moves.ts:745',
                          'mist': 'data/mods/gen4/moves.ts:934', 'safeguard': 'data/mods/gen4/moves.ts:1174'})
        for e in d['moves']:
            self.assertEqual(e['test'], TEST)
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['retires'], ['B00:brickbreak'])
        self.assertEqual(sorted(c['id'] for c in d['conditional']), sorted(SETTERS))
        callers = {'magiccoat', 'metronome', 'sleeptalk', 'snatch'}
        for c in d['conditional']:
            self.assertLessEqual(callers, set(c['invalid_with']['moves']), c['id'])
        # Brick Break is no subject of this fragment: its B00 entry keeps admitting it once the rule is retired.
        self.assertNotIn('brickbreak', {e['id'] for e in d['moves']} | {c['id'] for c in d['conditional']})


class StepSourceTests(unittest.TestCase):
    """The appended table field and state leaves (AST; no JAX needed)."""

    @classmethod
    def setUpClass(cls):
        cls.transition = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        cls.state = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))

    @staticmethod
    def fields(tree, name):
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
        return [s for s in node.body if isinstance(s, ast.AnnAssign)]

    # The two test names below are kept (stable test ids). W04's additions were last when written; the wave-1 batches
    # appended after them, so each is now checked at its fixed position and the later suffix is pinned exactly.
    def test_the_side_condition_table_is_appended_last_with_default_none(self):
        fields = self.fields(self.transition, 'MoveTable')
        names = [f.target.id for f in fields]
        # ohko 34, formula_moves 35, side_conditions 36 (W04's field); then residual_volatiles (W13) 37, random_power (W15) 38.
        self.assertEqual(names[34:37], ['ohko', 'formula_moves', 'side_conditions'])
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): the wave-1 suffix stays at 37-38 (frozen prefix); W05's
        # multihit 39 and held_extra 40, then W06's locked_moves 41, are declared separately and exactly.
        self.assertEqual(names[37:39], ['residual_volatiles', 'random_power'])
        self.assertEqual(names[39:43], ['multihit', 'held_extra', 'power_markers', 'berries'])   # 41, 42: Rage / Leppa batch
        # Gen 3 wave 3: W08's future_attack 43, W12's gated_moves 44; wave 4: W16's stockpile 45; wave 5: W06's locked_moves 46; wave 6: W07's two_turn 47, move_targets 48; wave 7: W10's restrictions 49, W11's markers 50; W17: special_damage 51.
        self.assertEqual(names[43:], ['future_attack', 'gated_moves', 'stockpile', 'locked_moves', 'two_turn', 'move_targets',
                                      'restrictions', 'markers', 'special_damage'])
        for index in range(36, 52):
            with self.subTest(field=names[index]):
                self.assertIsInstance(fields[index].value, ast.Constant);self.assertIsNone(fields[index].value.value)

    def test_the_four_counters_are_the_last_state_leaves(self):
        names = [f.target.id for f in self.fields(self.state, 'BattleState')]
        # Fixed positions (state.BattleState AnnAssign order): 63 leaves through recharge_counter (0-62), the four Fidelity M2
        # counters (63-66), the nine Transform / shed_skin / queued-switch leaves (67-75), attract_source 76, then W04's
        # four counters 77-80. After them exactly the later suffix: random_power_draws (W03b) 81, residual_tie_draws (W13) 82.
        self.assertEqual(names[76], 'attract_source')
        self.assertEqual(names[77:81], ['reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter'])
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): the wave-1 suffix stays at 81-82 (frozen prefix); W05's
        # multihit_draws 83, then W06's ten lock leaves 84-93, are declared separately and exactly.
        self.assertEqual(names[81:83], ['random_power_draws', 'residual_tie_draws'])
        self.assertEqual(names[83:84], ['multihit_draws'])
        # Gen 3 wave 3: W08's five leaves 84-88, W12's action count 89; wave 4: W16's stockpile_layers 90; wave 5: W06's ten lock leaves 91-100; wave 6: W19's nature 101 and item_pick_draws 102; wave 7: W10's three leaves 103-105 and W11's Lock-On pair 106-107; W17: fury_cutter_mult 108, fury_cutter_turns 109, party_order 110.
        self.assertEqual(names[84:], ['future_counter', 'future_move', 'future_damage', 'future_source',
                                      'delayed_accuracy_draws', 'active_move_actions', 'stockpile_layers',
                                      'locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source',
                                      'locked_stamp', 'lock_clock', 'charge_stamp', 'recharge_stamp',
                                      'lock_fatigue_draws', 'nature', 'item_pick_draws',
                                      'taunt_counter', 'disable_counter', 'disable_move',
                                      'lock_on_counter', 'lock_on_target',
                                      'fury_cutter_mult', 'fury_cutter_turns', 'party_order'])


class ModuleLiteralTests(unittest.TestCase):
    """The frozen module's constants the step relies on, against the simulator literals (file:line above)."""

    def test_duration_codes_orders_and_state_names(self):
        from gpu_engine import side_conditions as sc
        self.assertEqual(sc.DURATION, 5)   # data/moves.ts:14858, :10333, :12092, :15590
        self.assertEqual(sc.SET_MOVES, {'reflect': sc.REFLECT, 'lightscreen': sc.LIGHT_SCREEN, 'mist': sc.MIST,
                                        'safeguard': sc.SAFEGUARD})
        self.assertEqual(sc.RESIDUAL_ORDER, {sc.REFLECT: 1, sc.LIGHT_SCREEN: 2, sc.MIST: 3, sc.SAFEGUARD: 4})
        self.assertEqual(sc.STATE_FIELDS, {'reflect': 'reflect_counter', 'light_screen': 'light_screen_counter',
                                           'mist': 'mist_counter', 'safeguard': 'safeguard_counter'})
        for move, want in SIMULATOR.items():
            self.assertEqual(want['duration'], sc.DURATION, move)
            self.assertEqual(want['order'], sc.RESIDUAL_ORDER[sc.SET_MOVES[move]], move)


TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'surf', 'brickbreak', 'reflect', 'lightscreen', 'mist',
                    'safeguard', 'protect', 'thunderwave', 'swagger', 'yawn', 'growl', 'screech', 'sandattack',
                    'overheat', 'rest', 'batonpass']
(STRUGGLE, SPLASH, TACKLE, SURF, BRICKBREAK, REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, PROTECT, THUNDERWAVE, SWAGGER, YAWN,
 GROWL, SCREECH, SANDATTACK, OVERHEAT, REST, BATONPASS) = range(1, 20)
T_ABILITIES = ['_none', 'thickfat']


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    side = {'snatch': 1, 'metronome': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('surf', 95, WATER, 'Special', 100, pm, pp=15),
            row('brickbreak', 75, FIGHTING, 'Physical', 100, dict(pm, contact=1), pp=15),  # data/moves.ts:1825-1843
            row('reflect', 0, NORMAL, 'Status', True, side, pp=20),      # Psychic in the dex; a Status row's type is not read
            row('lightscreen', 0, NORMAL, 'Status', True, side, pp=30),
            row('mist', 0, NORMAL, 'Status', True, side, pp=30),
            row('safeguard', 0, NORMAL, 'Status', True, side, pp=25),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('thunderwave', 0, ELECTRIC, 'Status', 100, pm),
            row('swagger', 0, NORMAL, 'Status', 90, pm),
            row('yawn', 0, NORMAL, 'Status', True, pm),
            row('growl', 0, NORMAL, 'Status', 100, pm),
            row('screech', 0, NORMAL, 'Status', 85, pm),
            row('sandattack', 0, 9, 'Status', 100, pm),
            row('overheat', 140, FIRE, 'Special', 90, pm, pp=5),
            row('rest', 0, NORMAL, 'Status', True, {}),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40)]   # data/moves.ts:1092-1100; pause / resume
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[FIGHTING - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    """MoveTable.side_conditions, built by tables_from_metadata (side_conditions.from_metadata)."""

    def test_rows(self):
        from gpu_engine import side_conditions as sc
        from gpu_engine import transition
        table = transition.tables_from_metadata(transition_metadata())
        # side_conditions at its fixed position 36; then exactly residual_volatiles (W13) and random_power (W15).
        self.assertEqual(transition.MoveTable._fields[36], 'side_conditions')
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): the frozen wave-1 suffix at 37-38, then W05's multihit (39)
        # and held_extra (40), then W06's locked_moves (41), declared separately and exactly.
        self.assertEqual(transition.MoveTable._fields[37:39], ('residual_volatiles', 'random_power'))
        self.assertEqual(transition.MoveTable._fields[39:], ('multihit', 'held_extra', 'power_markers', 'berries',
                                                             'future_attack', 'gated_moves', 'stockpile', 'locked_moves',
                                                             'two_turn', 'move_targets', 'restrictions', 'markers',
                                                             'special_damage'))
        self.assertIsNone(transition.MoveTable._field_defaults['side_conditions'])
        codes = {'reflect': sc.REFLECT, 'lightscreen': sc.LIGHT_SCREEN, 'mist': sc.MIST, 'safeguard': sc.SAFEGUARD}
        self.assertEqual(np.asarray(table.side_conditions.sets).tolist(), [codes.get(n, sc.NONE) for n in TRANSITION_MOVES])
        self.assertEqual(np.asarray(table.side_conditions.brick_break).tolist(), [n == 'brickbreak' for n in TRANSITION_MOVES])
        always = np.asarray(table.always_hit)
        for move in SETTERS:
            self.assertTrue(bool(always[TRANSITION_MOVES.index(move)]), move)   # accuracy true (data/moves.ts:14849 etc.)


class StepHarness:
    """step_with_chance on authored states (the W03 harness, with per-lane actions)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, side_conditions, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.sc, cls.State, cls.empty = transition, mechanics, side_conditions, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        # staticmethod: a jitted function stored on the class binds like a method, so self.step(...) would pass self.
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=4304)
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

    def chance(self, n, accuracy=0, crit=15, roll=15):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    @staticmethod
    def side(s, name, side):
        return np.asarray(getattr(s, name))[:, side]

    def damage(self, power, physical, *, stab, screen=False, critical=False, typ_effect=(1, 1)):
        """The step's own damage function on the harness's numbers (level 100, Atk = Def = SpA = SpD = 200, roll 100)."""
        return int(np.asarray(self.m.gen3_damage(level=100, power=power, attack=200, defense=200, physical=physical,
            critical=critical, stab=stab, screen=screen, effectiveness_num=typ_effect[0], effectiveness_den=typ_effect[1],
            roll=100)))


def counters(**values):
    """Edits presetting side counters: counters(reflect=(1, 3)) sets reflect_counter[side 1] = 3."""
    names = {'reflect': 'reflect_counter', 'lightscreen': 'light_screen_counter', 'mist': 'mist_counter',
             'safeguard': 'safeguard_counter'}
    return {names[k]: [((side,), turns)] for k, (side, turns) in values.items()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


FIELD = {'reflect': 'reflect_counter', 'lightscreen': 'light_screen_counter', 'mist': 'mist_counter',
         'safeguard': 'safeguard_counter'}
FOE = lambda move: {'moves': [((1, 0, 0), move)]}
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
EVADES = {'boosts': [((1, 0, 6), 1)]}   # evasion +1: an accuracy-100 move hits rolls < 75, so roll 99 misses
PROTECTS = FOE(PROTECT)
GHOSTLY = {'types': [((1, 0, 0), GHOST)]}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DurationTests(StepHarness, unittest.TestCase):
    def test_each_setter_starts_five_turns_on_its_users_side_and_ends_after_the_fifth_residual(self):
        """Set to 5 at the move, -1 at each residual from the same turn: 4, 3, 2, 1 after turns 1-4 and 0 (ended, -sideend)
        after turn 5 (data/moves.ts:14858; sim/battle.ts:530-537). Only the set field moves; the foe side stays 0."""
        import jax.numpy as j
        lanes = [(REFLECT, {}), (LIGHTSCREEN, {}), (MIST, {}), (SAFEGUARD, {}), (SPLASH, {})]
        s = self.build(lanes)
        chance = self.chance(len(lanes))
        seen = []
        for turn in range(5):
            s = self.play(s, chance)
            seen.append({k: (self.side(s, f, 0).tolist(), self.side(s, f, 1).tolist()) for k, f in FIELD.items()})
            s = s._replace(moves=j.full_like(s.moves, SPLASH))
        for turn, left in enumerate((4, 3, 2, 1, 0)):
            for lane, move in enumerate(SETTERS):
                for k in FIELD:
                    with self.subTest(turn=turn + 1, move=move, field=k):
                        self.assertEqual(seen[turn][k][0][lane], left if k == move else 0)
                        self.assertEqual(seen[turn][k][1][lane], 0)
            self.assertEqual([seen[turn][k][0][4] for k in FIELD], [0] * 4)

    def test_a_second_use_while_up_fails_and_keeps_the_counter(self):
        """addSideCondition returns false (sim/side.ts:424-425): the counter is not refreshed (3 -> 2, not 4); PP is
        still spent (the move line prints before -fail)."""
        lanes = [(m, counters(**{name: (0, 3)})) for m, name in zip((REFLECT, LIGHTSCREEN, MIST, SAFEGUARD), SETTERS)]
        s = self.play(self.build(lanes), self.chance(4))
        for lane, name in enumerate(SETTERS):
            self.assertEqual(int(self.side(s, FIELD[name], 0)[lane]), 2, name)
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * 4)

    def test_both_sides_hold_independent_counters(self):
        lanes = [(REFLECT, FOE(LIGHTSCREEN)), (MIST, FOE(MIST)), (SAFEGUARD, merge(FOE(REFLECT), counters(reflect=(0, 2))))]
        s = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(self.side(s, 'reflect_counter', 0).tolist(), [4, 0, 1])
        self.assertEqual(self.side(s, 'reflect_counter', 1).tolist(), [0, 0, 4])
        self.assertEqual(self.side(s, 'light_screen_counter', 1).tolist(), [4, 0, 0])
        self.assertEqual(self.side(s, 'mist_counter', 0).tolist(), [0, 4, 0])
        self.assertEqual(self.side(s, 'mist_counter', 1).tolist(), [0, 4, 0])
        self.assertEqual(self.side(s, 'safeguard_counter', 0).tolist(), [0, 0, 4])

    def test_switching_and_fainting_do_not_clear_the_side(self):
        """Lane 0: side 1 switches out (action 4: its first bench member) under Reflect 3: the counter ticks to 2 and the
        entrant's side keeps it. Lane 1: side 1's active faints to Tackle under Reflect 3: the turn pauses for the
        replacement BEFORE the residual (transition.py turn_context / defer_residual), so the counter stays 3."""
        lanes = [(SPLASH, counters(reflect=(1, 3))), (TACKLE, merge(counters(reflect=(1, 3)), {'hp': [((1, 0), 1)]}))]
        s = self.play(self.build(lanes), self.chance(2), actions=[[0, 4], [0, 0]])
        self.assertEqual(self.side(s, 'active', 1).tolist(), [1, 0])
        self.assertEqual(self.side(s, 'reflect_counter', 1).tolist(), [2, 3])
        self.assertEqual(np.asarray(s.pending_residual).tolist(), [False, True])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 0])

    def test_a_paused_turn_ticks_once_when_it_completes(self):
        """Ruling (Transition mechanics): a full Baton Pass pause / resume and a KO replacement / resume. The
        side residual belongs to the original turn: the pausing step runs none (residual_ready excludes a paused turn
        and a fainted active, transition.py:2771-2772), and the step that answers the switch request and completes the
        turn runs it exactly once (the turn's residual action, sim/battle.ts:530-537).
        Lane 0: side 0 (faster) uses Baton Pass; side 1's Splash stays queued; side 0 then passes to bench slot 1
        (action 4). Lane 1: side 0's Tackle faints side 1's 1-HP active; side 1 replaces with bench slot 1 (action 4)
        while side 0 waits. Lane 2 (control): Splash / Splash, no pause, so it ticks on each step.
        Every lane holds Reflect 3 on side 0 and Light Screen 4 and Safeguard 1 on side 1, so Safeguard ends on the step
        that completes the turn, never on the pause. A third, ordinary turn (everyone Splash) ticks once more."""
        import jax.numpy as j
        held = counters(reflect=(0, 3), lightscreen=(1, 4), safeguard=(1, 1))
        lanes = [(BATONPASS, held), (TACKLE, merge(held, {'hp': [((1, 0), 1)]})), (SPLASH, held)]
        chance = self.chance(len(lanes))
        paused = self.play(self.build(lanes), chance)
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, False])
        self.assertEqual(self.side(paused, 'baton_pass', 0).tolist(), [True, False, False])
        self.assertEqual(self.at(paused, 'hp', 1).tolist(), [320, 0, 320])
        # No decrement on the pause (lanes 0 and 1); the control ticks.
        self.assertEqual(self.side(paused, 'reflect_counter', 0).tolist(), [3, 3, 2])
        self.assertEqual(self.side(paused, 'light_screen_counter', 1).tolist(), [4, 4, 3])
        self.assertEqual(self.side(paused, 'safeguard_counter', 1).tolist(), [1, 1, 0])
        resumed = self.play(paused, chance, actions=[[4, 0], [0, 4], [0, 0]])
        self.assertEqual(np.asarray(resumed.pending_residual).tolist(), [False, False, False])
        self.assertEqual(np.asarray(resumed.active).tolist(), [[1, 0], [0, 1], [0, 0]])
        # Exactly one decrement on completing the paused turn (and one on the control's ordinary turn).
        self.assertEqual(self.side(resumed, 'reflect_counter', 0).tolist(), [2, 2, 1])
        self.assertEqual(self.side(resumed, 'light_screen_counter', 1).tolist(), [3, 3, 2])
        self.assertEqual(self.side(resumed, 'safeguard_counter', 1).tolist(), [0, 0, 0])
        for field in ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter'):
            other = 1 if field == 'reflect_counter' else 0
            self.assertEqual(self.side(resumed, field, other).tolist(), [0, 0, 0], field)
        self.assertEqual(self.side(resumed, 'mist_counter', 1).tolist(), [0, 0, 0])
        after = self.play(resumed._replace(moves=j.full_like(resumed.moves, SPLASH)), chance)
        self.assertEqual(np.asarray(after.pending_residual).tolist(), [False, False, False])
        self.assertEqual(self.side(after, 'reflect_counter', 0).tolist(), [1, 1, 0])
        self.assertEqual(self.side(after, 'light_screen_counter', 1).tolist(), [2, 2, 1])

    def test_the_side_residual_runs_with_wish_and_changes_nothing_else(self):
        """Orders 1-4 precede Wish (7) and weather (8). An expiring Reflect next to a landing Wish: the step equals the
        same step without the side-condition table in every leaf except reflect_counter (independent handlers)."""
        lanes = [(SPLASH, merge(counters(reflect=(0, 1)), {'wish_counter': [((0,), 1)], 'wish_amount': [((0,), 100)],
                                                           'hp': [((0, 0), 100)]})),
                 (SPLASH, counters(safeguard=(1, 1), mist=(0, 2)))]
        state, chance = self.build(lanes), self.chance(2)
        a, b = self.play(state, chance), self.play(state, chance, self.table._replace(side_conditions=None))
        self.assertEqual(self.side(a, 'reflect_counter', 0).tolist(), [0, 0])
        self.assertEqual(self.side(a, 'safeguard_counter', 1).tolist(), [0, 0])
        self.assertEqual(self.side(a, 'mist_counter', 0).tolist(), [0, 1])
        for field in a._fields:
            if field in ('reflect_counter', 'safeguard_counter', 'mist_counter'):
                continue
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ScreenDamageTests(StepHarness, unittest.TestCase):
    def test_screens_halve_their_category_and_crits_ignore_them(self):
        """Reflect halves Tackle (Physical), Light Screen halves Surf (Special: Water, data/mods/gen3/scripts.ts:5-13), each
        in ModifyDamagePhase1 (gen3_damage(screen=True)); the other screen does nothing; a crit ignores both
        (data/mods/gen4/moves.ts:1133, :752)."""
        lanes = [(TACKLE, counters(reflect=(1, 3))), (TACKLE, counters(lightscreen=(1, 3))), (TACKLE, {}),
                 (SURF, counters(lightscreen=(1, 3))), (SURF, counters(reflect=(1, 3))), (SURF, {})]
        state = self.build(lanes)
        tackle = [self.damage(35, True, stab=True, screen=True), self.damage(35, True, stab=True),
                  self.damage(35, True, stab=True)]
        surf = [self.damage(95, False, stab=False, screen=True), self.damage(95, False, stab=False),
                self.damage(95, False, stab=False)]
        self.assertLess(tackle[0], tackle[2]);self.assertLess(surf[0], surf[2])
        s = self.play(state, self.chance(6))
        self.assertEqual((320 - self.at(s, 'hp', 1)).tolist(), tackle + surf)
        crit = self.play(state, self.chance(6, crit=0))
        want = [self.damage(35, True, stab=True, critical=True)] * 3 + [self.damage(95, False, stab=False, critical=True)] * 3
        self.assertEqual((320 - self.at(crit, 'hp', 1)).tolist(), want)

    def test_a_screen_set_earlier_in_the_turn_and_the_screened_sides_own_attack(self):
        """Lane 0: the faster foe sets Reflect, then Tackle is halved the same turn. Lane 1: the side holding Reflect
        attacks; the screen protects only its own side (target on the screen's side, sim/side.ts:411-413)."""
        lanes = [(TACKLE, merge(FOE(REFLECT), FASTER_FOE)), (SPLASH, merge(FOE(TACKLE), counters(reflect=(1, 3))))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(320 - int(self.at(s, 'hp', 1)[0]), self.damage(35, True, stab=True, screen=True))
        self.assertEqual(int(self.side(s, 'reflect_counter', 1)[0]), 4)
        # Side 1's Tackle reads side 1's draws (no crit 15, roll 15; accuracy column 0 -> hit).
        self.assertEqual(320 - int(self.at(s, 'hp', 0)[1]), self.damage(35, True, stab=True))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BrickBreakTests(StepHarness, unittest.TestCase):
    def test_removal_before_damage_and_its_controls(self):
        """All four conditions at 3 on side 1. 0 a hit: Reflect and Light Screen removed before the damage (unscreened
        65 here), Mist and Safeguard tick to 2. 1 a miss (roll 99 at evasion +1), 2 Protect, 3 a Ghost: nothing removed
        (data/mods/gen3/scripts.ts:386-401 precede the move's onTryHit). 4 an 80-HP Substitute: removed (the Substitute
        check follows onTryHit), the Substitute takes the hit. 5 a Tackle control: halved, nothing removed."""
        all3 = counters(reflect=(1, 3), lightscreen=(1, 3), mist=(1, 3), safeguard=(1, 3))
        lanes = [(BRICKBREAK, all3), (BRICKBREAK, merge(all3, EVADES)), (BRICKBREAK, merge(all3, PROTECTS)),
                 (BRICKBREAK, merge(all3, GHOSTLY)), (BRICKBREAK, merge(all3, {'substitute_hp': [((1, 0), 80)]})),
                 (TACKLE, all3)]
        s = self.play(self.build(lanes), self.chance(6, accuracy=[0, 99, 0, 0, 0, 0]))
        self.assertEqual(self.side(s, 'reflect_counter', 1).tolist(), [0, 2, 2, 2, 0, 2])
        self.assertEqual(self.side(s, 'light_screen_counter', 1).tolist(), [0, 2, 2, 2, 0, 2])
        self.assertEqual(self.side(s, 'mist_counter', 1).tolist(), [2] * 6)
        self.assertEqual(self.side(s, 'safeguard_counter', 1).tolist(), [2] * 6)
        bb = self.damage(75, True, stab=False)
        self.assertEqual(self.at(s, 'hp', 1).tolist(),
                         [320 - bb, 320, 320, 320, 320, 320 - self.damage(35, True, stab=True, screen=True)])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, max(0, 80 - bb), 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SafeguardTests(StepHarness, unittest.TestCase):
    def test_foe_status_confusion_and_yawn_are_blocked_but_not_rest_or_a_pending_yawn(self):
        """Safeguard 3 on side 1 unless a control. 0 Thunder Wave: no status (onSetStatus :15598-15609); 1 control: par.
        2 Swagger: Attack +2 lands, no confusion (onTryAddVolatile :15610-15617); 3 control: confused. 4 Yawn: no drowsy
        volatile; 5 control: drowsy. 6 side 1's own Rest at 100 HP: asleep (target === source). 7 a Yawn the holder already
        carries (count 1) puts it to sleep at this residual: the Yawn condition's sleep is never blocked (:15600)."""
        guard = counters(safeguard=(1, 3))
        lanes = [(THUNDERWAVE, guard), (THUNDERWAVE, {}), (SWAGGER, guard), (SWAGGER, {}), (YAWN, guard), (YAWN, {}),
                 (SPLASH, merge(guard, FOE(REST), {'hp': [((1, 0), 100)]})),
                 (SPLASH, merge(guard, {'yawn_counter': [((1, 0), 1)]}))]
        s = self.play(self.build(lanes), self.chance(8))
        status = self.at(s, 'status', 1).tolist()
        self.assertEqual(status[:6], [self.m.NONE, self.m.PAR, self.m.NONE, self.m.NONE, self.m.NONE, self.m.NONE])
        self.assertEqual(status[6:], [self.m.SLP, self.m.SLP])
        self.assertEqual(np.asarray(s.boosts)[2:4, 1, 0, 0].tolist(), [2, 2])
        confusion = self.at(s, 'confusion_counter', 1)
        self.assertEqual(int(confusion[2]), 0);self.assertGreater(int(confusion[3]), 0)
        yawn = self.at(s, 'yawn_counter', 1)
        self.assertEqual(int(yawn[4]), 0);self.assertGreater(int(yawn[5]), 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MistTests(StepHarness, unittest.TestCase):
    def test_foe_drops_are_deleted_after_capping_and_self_drops_and_raises_pass(self):
        """Mist 3 on side 1 unless a control. 0 Growl: Attack stays 0; 1 control: -1. 2 Screech at Defense -5: still -5
        (the capped -1 is deleted); 3 control: -6. 4 Swagger: +2 passes. 5 side 1's own Overheat: its Sp. Atk -2 (target
        === source, data/moves.ts:12096). 6 Sand Attack: accuracy stays 0; 7 control: -1."""
        mist = counters(mist=(1, 3))
        at_minus5 = {'boosts': [((1, 0, 1), -5)]}
        lanes = [(GROWL, mist), (GROWL, {}), (SCREECH, merge(mist, at_minus5)), (SCREECH, at_minus5), (SWAGGER, mist),
                 (SPLASH, merge(mist, FOE(OVERHEAT))), (SANDATTACK, mist), (SANDATTACK, {})]
        s = self.play(self.build(lanes), self.chance(8))
        b = np.asarray(s.boosts)[:, 1, 0]
        self.assertEqual(b[:, 0].tolist()[:2], [0, -1])
        self.assertEqual(b[2:4, 1].tolist(), [-5, -6])
        self.assertEqual(int(b[4, 0]), 2)
        self.assertEqual(int(b[5, 2]), -2)
        self.assertEqual(b[6:8, 5].tolist(), [0, -1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UnchangedTests(StepHarness, unittest.TestCase):
    def test_lanes_without_any_condition_are_bitwise_unchanged_by_the_wiring(self):
        """No counter set and no setter used: the step is bitwise the same with and without MoveTable.side_conditions
        (Brick Break into an empty side included)."""
        lanes = [(TACKLE, {}), (SURF, {}), (THUNDERWAVE, {}), (SWAGGER, {}), (YAWN, {}), (GROWL, {}), (BRICKBREAK, {}),
                 (TACKLE, PROTECTS)]
        state, chance = self.build(lanes), self.chance(8, crit=0, roll=3)
        a, b = self.play(state, chance), self.play(state, chance, self.table._replace(side_conditions=None))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceTests(StepHarness, unittest.TestCase):
    def test_the_setters_read_no_draw(self):
        """The four setters (accuracy true) and a failed duplicate under different accuracy, crit and damage-roll columns:
        bitwise the same state. No lane pauses, so residual_draws is zero on every lane in every sweep."""
        lanes = [(REFLECT, {}), (LIGHTSCREEN, {}), (MIST, {}), (SAFEGUARD, {}), (REFLECT, counters(reflect=(0, 2)))]
        state = self.build(lanes)
        base = self.play(state, self.chance(5))
        self.assertFalse(np.asarray(base.pending_residual).any())
        for accuracy, crit, roll in ((99, 0, 0), (50, 15, 0), (0, 0, 15)):
            other = self.play(state, self.chance(5, accuracy=accuracy, crit=crit, roll=roll))
            for field in base._fields:
                with self.subTest(accuracy=accuracy, crit=crit, roll=roll, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))
        np.testing.assert_array_equal(np.asarray(base.residual_draws), 0)


PLANNER_ACTIONS = (0, 1)   # side 0 its slot-0 move, side 1 Splash (slot 1 in SideConditionPlannerTests.root)
PLANNER_CAP = 100_000_000
# The four leaves, written out (state.py:116-123), and future_state's side names (future_state.py:179).
SIDE_FIELDS = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
SIDE_NAMES = ('side_one', 'side_two')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SideConditionPlannerTests(StepHarness, unittest.TestCase):
    """Both planners (chance_consumers and phase_d_chance) through plan_for_state on REAL states: BattleStates built by
    this file's harness from empty_state (so they carry the four W04 leaves) and their successors from the real jitted
    step. Ruling T2: zero counters map; each nonzero counter on either side refuses; a counter that expired
    through the step maps again; partial layouts and malformed counters refuse; a setter's successor carrying a live
    condition is refused whole by the native law (ConsumerPlan.canonical_successor), never mapped with the counter
    erased.

    No native construction is patched. A refusal precedes native construction (future_state._prepare returns its gaps
    before importing the native module, future_state.py:732-733, :742), so every refusal below is the planners' own
    unpatched path. A mapped root needs a constructed native state: it is built explicitly with the authored native
    stand-in (tests/test_gpu_engine_future_state.py FAKE) and handed to the planner as native_input, which the planner
    re-checks against the JAX state (chance_consumers.py:203-211, phase_d_chance.py:258-266).

    W04 adds no draw: the setters are accuracy true (no draws[s][6] cut, no crit or damage roll), Brick Break reads the
    ordinary accuracy, crit and damage-roll draws, and a host table carrying the side-condition rows declares exactly
    what the same table without them declares. If the source pins are stale, every plan here refuses first with
    CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT (named in the failure message)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.host_rows = staticmethod(table)
        cls.meta = transition_metadata()

    def root(self, lanes):
        """Real BattleStates (the harness's build: empty_state, 320 HP, level 100, side 0 faster); every mon's slots 1-3 are
        Splash, Growl, Screech and side 1's slot 0 Tackle, so each public move string names one slot (future_state's
        DUPLICATE_MOVE_ID guard). Side 0's slot 0 is the lane's move."""
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        moves[..., 1:] = (SPLASH, GROWL, SCREECH)
        moves[:, 1, :, 0] = TACKLE
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    @staticmethod
    def record(state, index):
        """One lane of a real state as a plain host record (what a saved root is): {leaf: nested lists}."""
        return {name: np.asarray(value)[index].tolist() for name, value in state._asdict().items()}

    def host_table(self, *, wired=True):
        names = self.meta['vocabulary']['moves']
        t = self.host_rows(self.meta)
        for member in SETTERS:
            i = names.index(member)
            t['accuracy'][i], t['always_hit'][i], t['power'][i] = 100, True, 0
        i = names.index('brickbreak')
        t['accuracy'][i], t['always_hit'][i], t['power'][i] = 100, False, 75   # data/moves.ts:1825-1843
        if wired:
            real = self.sc.from_metadata({'vocabulary': dict(moves=names)})
            t['side_conditions'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        return t

    def native(self, state, index):
        out = self.mapping.native_input_from_jax(state, index, self.meta, module=self.fake)
        self.assertIsInstance(out, self.mapping.NativeInput, getattr(out, 'gaps', out))
        return out

    def plan(self, planner, state, index, *, wired=True):
        plan = planner.plan_for_state(state, index, PLANNER_ACTIONS, self.host_table(wired=wired), self.meta,
                                      cap=PLANNER_CAP, native_input=self.native(state, index))
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    def refused(self, planner, state, index, **kw):
        out = planner.plan_for_state(state, index, PLANNER_ACTIONS, self.host_table(), self.meta, cap=PLANNER_CAP, **kw)
        self.assertIsInstance(out, self.mapping.Refused, getattr(out, 'gaps', out))
        return out

    @staticmethod
    def gaps(refused):
        return [(g.field, g.code) for g in refused.gaps]

    @staticmethod
    def declared(plan):
        return {axis.coordinate for axis in plan.axes if axis.observations}

    @staticmethod
    def observations(plan):
        return {axis.coordinate: axis.observations for axis in plan.axes}

    def test_the_mapper_names_the_four_leaves_and_the_ruling_text(self):
        self.assertEqual(self.mapping.SIDE_CONDITION_FIELDS, SIDE_FIELDS)
        self.assertEqual(self.mapping.SIDE_CONDITION_REASON,
                         'Gen 3 side-condition durations are not yet validated by the native correspondence. '
                         'Refuse any nonzero Reflect, Light Screen, Safeguard or Mist counter.')
        self.assertEqual(SIDE_NAMES, self.mapping.SIDE_NAMES)

    def test_zero_counters_map_in_both_planners(self):
        moves = (REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, BRICKBREAK, TACKLE)
        state = self.root([(m, {}) for m in moves])
        for name in SIDE_FIELDS:
            self.assertFalse(np.asarray(getattr(state, name)).any(), name)
        for planner in self.planners:
            for lane, move in enumerate(moves):
                with self.subTest(planner=planner.__name__, move=TRANSITION_MOVES[move]):
                    certificate = self.plan(planner, state, lane).native_input.certificate
                    # The four leaves were read (inactive addresses carry them) and classified by the ruling's text.
                    inactive = dict(certificate.inactive_addresses)
                    self.assertEqual({name: inactive.get(name) for name in SIDE_FIELDS}, {name: (0, 0) for name in SIDE_FIELDS})
                    policies = dict(certificate.field_policies)
                    for name in SIDE_FIELDS:
                        self.assertEqual(policies[name], self.mapping.SIDE_CONDITION_REASON)

    def test_each_live_counter_on_either_side_refuses_in_both_planners(self):
        cases = [(name, side, value) for name in FIELD for side in (0, 1) for value in (1, 5)]
        state = self.root([(TACKLE, {})] + [(TACKLE, counters(**{name: (side, value)})) for name, side, value in cases])
        supplied = self.native(state, 0)   # lane 0 holds no counter: the positive control, built for the bypass check
        for planner in self.planners:
            self.plan(planner, state, 0)
        for lane, (name, side, value) in enumerate(cases, 1):
            want = [(f'{SIDE_NAMES[side]}.{FIELD[name]}', 'SIDE_CONDITION_UNREPRESENTED')]
            with self.subTest(field=FIELD[name], side=side, value=value):
                self.assertEqual(int(self.side(state, FIELD[name], side)[lane]), value)
                # The mapper itself, called as the planners call it (no native module: the refusal precedes it).
                direct = self.mapping.native_input_from_jax(state, lane, self.meta)
                self.assertIsInstance(direct, self.mapping.Refused, getattr(direct, 'gaps', direct))
                self.assertEqual(self.gaps(direct), want)
                self.assertEqual(direct.gaps[0].detail, self.mapping.SIDE_CONDITION_REASON)
                for planner in self.planners:
                    self.assertEqual(self.gaps(self.refused(planner, state, lane)), want, planner.__name__)
                    # A supplied native input (constructed for the counter-free lane) does not bypass the refusal.
                    self.assertIn(want[0], self.gaps(self.refused(planner, state, lane, native_input=supplied)),
                                  planner.__name__)

    def test_an_expired_counter_maps_again(self):
        """Each counter at 1 on either side: the root refuses; Splash / Splash (actions 1, 1) ends it at this turn's
        residual (sim/battle.ts:530-537), and the real successor maps in both planners."""
        cases = [(name, side) for name in FIELD for side in (0, 1)]
        root = self.root([(TACKLE, counters(**{name: (side, 1)})) for name, side in cases])
        successor = self.play(root, self.chance(len(cases)), actions=[[1, 1]] * len(cases))
        for name in SIDE_FIELDS:
            self.assertEqual(np.asarray(getattr(successor, name)).tolist(), [[0, 0]] * len(cases), name)
        self.assertFalse(np.asarray(successor.pending_residual).any())
        for lane, (name, side) in enumerate(cases):
            with self.subTest(field=FIELD[name], side=side):
                self.assertEqual(self.gaps(self.mapping.native_input_from_jax(root, lane, self.meta)),
                                 [(f'{SIDE_NAMES[side]}.{FIELD[name]}', 'SIDE_CONDITION_UNREPRESENTED')])
                for planner in self.planners:
                    self.plan(planner, successor, lane)

    def test_partial_layouts_and_malformed_counters_refuse(self):
        """One real root as a host record. A record with all four leaves or (the layout before W04) none maps; one with
        some of them, a counter outside 0..5 or not an int, or a counter of the wrong shape refuses with its named code."""
        base = self.record(self.root([(TACKLE, {})]), 0)
        self.assertEqual({name: base[name] for name in SIDE_FIELDS}, {name: [0, 0] for name in SIDE_FIELDS})
        historical = {k: v for k, v in base.items() if k not in SIDE_FIELDS}
        partial_layout = [('side_conditions', 'PARTIAL_SIDE_CONDITION_LAYOUT')]
        cases = [('only reflect_counter', dict(historical, reflect_counter=[0, 0]), partial_layout)]
        for name in SIDE_FIELDS:
            cases.append((f'without {name}', {k: v for k, v in base.items() if k != name}, partial_layout))
            for side in (0, 1):
                for bad in (-1, 6, True):
                    value = [0, 0];value[side] = bad
                    cases.append((f'{name}[{side}]={bad!r}', dict(base, **{name: value}),
                                  [(f'{SIDE_NAMES[side]}.{name}', 'INVALID_SIDE_CONDITION_COUNTER')]))
            cases.append((f'{name} of shape (3,)', dict(base, **{name: [0, 0, 0]}), [(name, 'INVALID_FIELD_SHAPE')]))
        for planner in self.planners:
            for label, record in (('current', base), ('historical', historical)):
                with self.subTest(planner=planner.__name__, control=label):
                    self.plan(planner, record, None)
        for label, record, want in cases:
            with self.subTest(case=label):
                self.assertEqual(self.gaps(self.mapping.native_input_from_jax(record, None, self.meta)), want)
                for planner in self.planners:
                    self.assertEqual(self.gaps(self.refused(planner, record, None)), want, planner.__name__)

    def test_a_setter_successor_carrying_a_live_condition_is_refused_whole(self):
        """Each setter from a counter-free root (which maps): the real step leaves its counter at 4 on side 0 (5, then this
        turn's residual). The plan's native law (canonical_successor) refuses that whole successor, keeping the live
        counter in the refused record. Controls: the same successor with only that counter zeroed maps (so nothing else
        refuses it, and a law that erased the counter would have mapped it), and a Tackle successor maps."""
        import jax.numpy as j
        moves = (REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, TACKLE)
        set_field = [FIELD[name] for name in SETTERS] + [None]   # SETTERS order: reflect, lightscreen, mist, safeguard
        root = self.root([(m, {}) for m in moves])
        successor = self.play(root, self.chance(len(moves)), actions=[list(PLANNER_ACTIONS)] * len(moves))
        for lane, field in enumerate(set_field):
            for name in SIDE_FIELDS:
                self.assertEqual(np.asarray(getattr(successor, name))[lane].tolist(), [4 if name == field else 0, 0],
                                 (lane, name))
        for planner in self.planners:
            for lane, field in enumerate(set_field):
                with self.subTest(planner=planner.__name__, move=TRANSITION_MOVES[moves[lane]]):
                    plan = self.plan(planner, root, lane)
                    out = plan.canonical_successor(successor, lane)
                    if field is None:
                        self.assertIsInstance(out, self.mapping.CanonicalFuture, getattr(out, 'gaps', out))
                        continue
                    self.assertIsInstance(out, self.mapping.Refused, type(out).__name__)
                    self.assertEqual(self.gaps(out), [(f'side_one.{field}', 'SIDE_CONDITION_UNREPRESENTED')])
                    self.assertEqual(dict(out.raw_jax)[field], (4, 0))
                    erased = successor._replace(**{field: j.zeros_like(getattr(successor, field))})
                    control = plan.canonical_successor(erased, lane)
                    self.assertIsInstance(control, self.mapping.CanonicalFuture, getattr(control, 'gaps', control))

    def declaration_root(self):
        moves = (*SETTERS, 'brickbreak', 'tackle')
        return moves, self.root([(TRANSITION_MOVES.index(m), {}) for m in moves])

    def test_setters_declare_no_accuracy_crit_or_damage_roll(self):
        moves, state = self.declaration_root()
        for planner in self.planners:
            for lane, move in enumerate(moves[:4]):
                with self.subTest(planner=planner.__name__, move=move):
                    declared = self.declared(self.plan(planner, state, lane))
                    for coordinate in ('draws.0.4', 'draws.0.5', 'draws.0.6', 'draws.0.7'):
                        self.assertNotIn(coordinate, declared)

    def test_brick_break_declares_the_ordinary_hit_draws(self):
        from fractions import Fraction
        from gpu_engine import mechanics
        moves, state = self.declaration_root()
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, state, moves.index('brickbreak'))
                self.assertLessEqual({'draws.0.4', 'draws.0.5', 'draws.0.6'}, self.declared(plan))
                args = {o.argument for o in self.observations(plan)['draws.0.6']}
                self.assertIn(Fraction(mechanics.accuracy_count(100, 0, 0)), args)

    def test_the_side_condition_rows_change_no_declaration(self):
        moves, state = self.declaration_root()
        for planner in self.planners:
            for lane, move in enumerate(moves):
                with self.subTest(planner=planner.__name__, move=move):
                    self.assertEqual(self.observations(self.plan(planner, state, lane)),
                                     self.observations(self.plan(planner, state, lane, wired=False)))


if __name__ == '__main__':
    unittest.main()
