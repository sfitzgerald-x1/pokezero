"""Gen 3 batch W16 public-consequence audit (PROVISIONAL write-ahead): Stockpile, Spit Up and Swallow on the TRAINING
path's device-public leg (transition.step_with_public), not the lifecycle / FULL writer (which marks every acting W16
row UNKNOWN: status_callbacks.unknown at the W16 sites in transition.py).

Every device run is EAGER (jax.disable_jit), as tests/test_gpu_engine_gen3_w13_public.py runs it. States and the kernel
table are tests/test_gpu_engine_gen3_w16.py's (320-HP level-100 lanes, side 0 faster at Speed 301 uses its slot-0 move,
side 1 Splash unless stated).

What is checked:
- Swallow: the action-phase -heal's public HP (2 layers at 100/320: +160, public 82); a full-HP Swallow and a
  zero-layer Swallow publish no HP change;
- Spit Up: the target's public HP after the hit (2 layers, 255 of 320: public 21); a miss and a Protect block publish no
  HP change; the used move is observed for both an executed and a failed (zero-layer) Spit Up;
- Stockpile: the public volatile bag's 'stockpile' column stays empty, as the host reader keeps it: the Gen 3 condition
  prints -start|MON|stockpile1..3 (data/mods/gen3/moves.ts:598, :603), and src/pokezero/showdown.py's volatile update
  records only names in TRACKED_VOLATILES ('stockpile', not 'stockpile1': showdown.py:5135-5138, :5342). The device leg
  mirrors the host reader; that the layer count is public in the protocol but in neither reader is a reviewer item;
- both seat orders (Swallow used by a faster side 1) and a hidden-state twin (bitwise the same carry).
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w16 as w16  # noqa: E402
from test_gpu_engine_gen3_w16 import (  # noqa: E402
    HAS_JAX, SPLASH, TACKLE, STOCKPILE, SPITUP, SWALLOW, PROTECT, LAYERS, FOE, HP, EVASIVE_FOE, merge)


def percent(hp, max_hp=320):
    """engine_device_trackers._percent: ceil(100 hp / maxhp), 99 below full."""
    value = math.ceil(100 * hp / max_hp)
    return 99 if value == 100 and hp < max_hp else value


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DeviceHarness(w16.StepHarness):
    def device(self, lanes, steps=((0, 0),), accuracy=0):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_trackers as tr
        n = len(lanes)
        chance = self.chance(n, accuracy=accuracy)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            state, trackers, out = init.state, init.trackers, None
            for actions in steps:
                acts = np.asarray(actions, np.int32)
                acts = np.broadcast_to(acts, (n, 2)) if acts.ndim == 1 else acts
                out = self.t.step_with_public(state, j.asarray(acts), self.table, trackers, chance_inputs=chance)
                self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()), np.asarray(out.step.invalid_actions))
                state, trackers = out.step.state, out.trackers
            views = tuple(tr.readout(out.trackers, j.full((n,), o, j.int32)) for o in range(2))
        return init, out, views

    @staticmethod
    def a(x):
        return np.asarray(x)

    def public_hp(self, out, side):
        return self.a(out.trackers.hp_percent)[:, side, 0].tolist()

    def assert_same_carry(self, a, b):
        import jax
        leaves_a, tree_a = jax.tree_util.tree_flatten(a)
        leaves_b, tree_b = jax.tree_util.tree_flatten(b)
        self.assertEqual(tree_a, tree_b)
        for k, (x, y) in enumerate(zip(leaves_a, leaves_b)):
            with self.subTest(leaf=k):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class SwallowPublicTests(DeviceHarness, unittest.TestCase):
    def test_heal_full_hp_and_zero_layers(self):
        """0 Swallow at 100/320 with 2 layers: +160 (half of 320), public 82. 1 at full HP with 2 layers: no heal (-fail),
        public 100. 2 no layers: the Try fails, public 32. The engine HP agrees, and every layer spent is gone."""
        lanes = [(SWALLOW, merge(HP(0, 100), LAYERS(0, 2))), (SWALLOW, LAYERS(0, 2)), (SWALLOW, HP(0, 100))]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 0, 0].tolist(), [260, 320, 100])
        self.assertEqual(self.public_hp(out, 0), [percent(260), 100, percent(100)])
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 0, 0].tolist(), [0, 0, 0])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [SWALLOW] * 3)


class SpitUpPublicTests(DeviceHarness, unittest.TestCase):
    def test_hit_and_zero_layer_failure(self):
        """0 Spit Up at 2 layers: 255 of the foe's 320, public 21. 1 at 0 layers: the Try fails, public 100. Both are
        observed as Spit Up."""
        lanes = [(SPITUP, LAYERS(0, 2)), (SPITUP, {})]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [320 - 255, 320])
        self.assertEqual(self.public_hp(out, 1), [percent(65), 100])
        self.assertEqual(self.a(out.trackers.observed_moves)[:, 0, 0, 0].tolist(), [SPITUP, SPITUP])

    def test_miss_and_protect_publish_no_damage(self):
        """Accuracy draw 99: 0 an evasion +6 foe (miss), 1 the foe's Protect. No HP change for either observer's view of
        the foe; the layers are gone in both (AfterMove)."""
        lanes = [(SPITUP, merge(LAYERS(0, 2), EVASIVE_FOE)), (SPITUP, merge(LAYERS(0, 2), FOE(PROTECT)))]
        _, out, _ = self.device(lanes, accuracy=99)
        self.assertEqual(self.public_hp(out, 1), [100, 100])
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 0, 0].tolist(), [0, 0])


class StockpileBagTests(DeviceHarness, unittest.TestCase):
    def test_the_bag_mirrors_the_host_reader(self):
        """Stockpile from 0 and from 2 layers: the engine counts 1 and 3; the public 'stockpile' column stays empty for
        both observers (the host reader ignores -start|MON|stockpileN; module docstring)."""
        from gpu_engine.public_active import NAMES
        lanes = [(STOCKPILE, {}), (STOCKPILE, LAYERS(0, 2))]
        _, out, views = self.device(lanes)
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 0, 0].tolist(), [1, 3])
        self.assertIn('stockpile', NAMES)
        col = NAMES.index('stockpile')
        self.assertFalse(self.a(out.trackers.public_volatiles)[:, :, :, col].any())
        for view in views:
            self.assertFalse(self.a(view.volatiles)[..., col].any())
            self.assertFalse(self.a(view.own_volatiles)[..., col].any())


class SeatOrderPublicTests(DeviceHarness, unittest.TestCase):
    def test_a_faster_side_one_swallow(self):
        """Side 1 at Speed 400 Swallows at 100/320 with 2 layers (side 0 Splash): public 82 for side 1."""
        lanes = [(SPLASH, merge({'stats': [((1, 0, 5), 400)]}, FOE(SWALLOW), {'hp': [((1, 0), 100)]}, LAYERS(1, 2)))]
        _, out, _ = self.device(lanes)
        self.assertEqual(self.a(out.step.state.hp)[:, 1, 0].tolist(), [260])
        self.assertEqual(self.public_hp(out, 1), [percent(260)])
        self.assertEqual(self.a(out.step.state.stockpile_layers)[:, 1, 0].tolist(), [0])


class HiddenStateNonLeakTests(DeviceHarness, unittest.TestCase):
    def test_unrevealed_facts_publish_nothing(self):
        """Two worlds identical in every public fact differ in unused move slots and a bench member's HP on each side;
        every W16 branch above runs in them. The carry at initialization and after the step is bitwise the same."""
        lanes = [(STOCKPILE, {}), (SPITUP, LAYERS(0, 2)), (SPITUP, {}), (SWALLOW, merge(HP(0, 100), LAYERS(0, 2))),
                 (SWALLOW, LAYERS(0, 2))]
        hidden = {'moves': [((0, 0, 2), TACKLE), ((0, 0, 3), PROTECT), ((1, 0, 1), TACKLE)],
                  'hp': [((1, 1), 150), ((0, 2), 200)]}
        twin = [(move, merge(edits, hidden)) for move, edits in lanes]
        init_a, out_a, _ = self.device(lanes)
        init_b, out_b, _ = self.device(twin)
        self.assert_same_carry(init_a.trackers, init_b.trackers)
        self.assert_same_carry(out_a.trackers, out_b.trackers)


LEAD = ['|switch|p1a: Pelipper|Pelipper, L100|100/100', '|switch|p2a: Snorlax|Snorlax, L100|100/100', '|turn|1']


def stockpiled(layers, seat='p1a: Pelipper'):
    """The public lines of `layers` consecutive successful Stockpiles, one per turn."""
    out = []
    for k in range(1, layers + 1):
        out += [f'|move|{seat}|Stockpile|{seat}', f'|-start|{seat}|stockpile{k}', '|upkeep', f'|turn|{k + 1}']
    return out


@unittest.skipUnless(HAS_JAX, 'requires JAX (v5_hypothetical_state imports it)')
class StockpileLinesTests(unittest.TestCase):
    """v5_hypothetical_state.stockpile_layers_from_lines on literal protocol lines."""

    def layers(self, *lines):
        from gpu_engine.v5_hypothetical_state import stockpile_layers_from_lines
        return stockpile_layers_from_lines([*LEAD, *lines])

    def test_starts(self):
        self.assertEqual(self.layers(), (0, 0))
        for n in (1, 2, 3):
            self.assertEqual(self.layers(*stockpiled(n)), (n, 0))
        self.assertEqual(self.layers(*stockpiled(3), *stockpiled(1, 'p2a: Snorlax')), (3, 1))
        self.assertEqual(self.layers('|-start|p1a: Pelipper|Stockpile2'), (2, 0))
        # A fourth Stockpile fails: no -start, so three stay.
        self.assertEqual(self.layers(*stockpiled(3), '|move|p1a: Pelipper|Stockpile|p1a: Pelipper',
                                     '|-fail|p1a: Pelipper'), (3, 0))

    def test_executed_spit_up_and_swallow_end_them(self):
        for move in ('Spit Up', 'Swallow'):
            with self.subTest(move=move):
                self.assertEqual(self.layers(*stockpiled(2), *stockpiled(1, 'p2a: Snorlax'),
                                             f'|move|p1a: Pelipper|{move}|p2a: Snorlax',
                                             '|-end|p1a: Pelipper|Stockpile'), (0, 1))

    def test_failed_selection_and_aborted_moves_retain_them(self):
        for name, lines in {
                'Sleep Talk selects a move that never executes': [
                    '|cant|p1a: Pelipper|slp', '|move|p1a: Pelipper|Sleep Talk|p1a: Pelipper', '|-fail|p1a: Pelipper'],
                'asleep': ['|cant|p1a: Pelipper|slp'],
                'paralysed': ['|cant|p1a: Pelipper|par'],
                'another volatile ends': ['|-end|p1a: Pelipper|Substitute']}.items():
            with self.subTest(case=name):
                self.assertEqual(self.layers(*stockpiled(2), *lines), (2, 0))

    def test_departure_faint_and_baton_pass_do_not_transfer_them(self):
        entrant = 'p1a: Absol|Absol, L100|100/100'
        for name, lines in {
                'voluntary switch': [f'|switch|{entrant}'], 'drag': [f'|drag|{entrant}'],
                'replace': [f'|replace|{entrant}'], 'faint': ['|faint|p1a: Pelipper'],
                'faint and replacement': ['|faint|p1a: Pelipper', f'|switch|{entrant}'],
                'Baton Pass': ['|move|p1a: Pelipper|Baton Pass|p1a: Pelipper', f'|switch|{entrant}|[from] Baton Pass'],
                'the holder returns': [f'|switch|{entrant}', '|switch|p1a: Pelipper|Pelipper, L100|100/100']}.items():
            with self.subTest(case=name):
                self.assertEqual(self.layers(*stockpiled(3), *stockpiled(2, 'p2a: Snorlax'), *lines), (0, 2))

    def test_refusals(self):
        from gpu_engine.v5_hypothetical_state import stockpile_layers_from_lines
        for lines in ([], LEAD[:1], ['|-start|p1a: Pelipper|stockpile1', *LEAD], ['|faint|p1a: Pelipper', *LEAD]):
            with self.subTest(lines=lines), self.assertRaisesRegex(ValueError, 'public-stockpile-arrival-unavailable'):
                stockpile_layers_from_lines(lines)
        with self.assertRaisesRegex(ValueError, 'public-stockpile-line-unrepresented'):
            self.layers('|-start|p1a: Pelipper|stockpile4')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HypotheticalRootStockpileTests(w16.StepHarness, unittest.TestCase):
    """map_spec writes the public layers onto each active, or refuses a non-initial root that omits them."""

    def spec(self, move, *, hp=320, foe=('splash',), bench=()):
        from pokezero.engine_world import BattleSpec, MoveSpec, PokemonSpec, SideSpec

        def mon(moves, *, hp=320, speed=200, species='a'):
            return PokemonSpec(id=species, level=100, types=('normal',), hp=hp, maxhp=320, attack=200, defense=200,
                               special_attack=200, special_defense=200, speed=speed,
                               moves=tuple(MoveSpec(id=m, pp=10, disabled=False) for m in moves), status='none',
                               ability='thickfat', item='none', gender='M', base_types=('normal',))
        own = (mon((move, 'tackle'), hp=hp, speed=301), *(mon(moves, species='b') for moves in bench))
        return BattleSpec(side_one=SideSpec(active_index=0, pokemon=own),
                          side_two=SideSpec(active_index=0, pokemon=(mon(foe),)))

    def root(self, spec, *, turn=2, active_turns=(1, 1), **kw):
        from gpu_engine.v5_hypothetical_state import map_spec
        return map_spec(spec, metadata=w16.metadata(), seed=1, turn=turn, active_turns=active_turns,
                        party_order=(tuple(range(6)),) * 2,
                        happiness=tuple((255,) * len(side.pokemon) for side in (spec.side_one, spec.side_two)), **kw)

    def test_a_noninitial_root_without_layers_refuses(self):
        for name, spec in {'stockpile': self.spec('stockpile'), 'spitup': self.spec('spitup'),
                           'swallow': self.spec('swallow'), 'foe': self.spec('splash', foe=('swallow',)),
                           'bench': self.spec('splash', bench=(('stockpile',),))}.items():
            with self.subTest(carrier=name):
                for clock in (dict(), dict(turn=1, active_turns=(1, 0)), dict(turn=2, active_turns=(0, 0))):
                    refused = self.root(spec, stockpile_layers=None, **clock)
                    self.assertIsNone(refused.state)
                    self.assertEqual(refused.refusals, ('stockpile-layers-unavailable',))
        # Controls: the initial root defaults to zero layers, and a spec without the family needs none.
        for mapped in (self.root(self.spec('spitup'), turn=1, active_turns=(0, 0)), self.root(self.spec('tackle'))):
            self.assertEqual(mapped.refusals, ())
            self.assertFalse(np.asarray(mapped.state.stockpile_layers).any())

    def test_layers_land_on_each_active_and_bad_values_refuse(self):
        mapped = self.root(self.spec('stockpile', bench=(('splash',),)), stockpile_layers=(2, 3))
        self.assertEqual(mapped.refusals, ())
        want = np.zeros((1, 2, 6), np.int32);want[0, 0, 0] = 2;want[0, 1, 0] = 3
        np.testing.assert_array_equal(np.asarray(mapped.state.stockpile_layers), want)
        for bad in ((1,), (1, 0, 0), (4, 0), (-1, 0), (True, 0), (1.0, 0), 2):
            with self.subTest(layers=bad):
                self.assertEqual(self.root(self.spec('stockpile'), stockpile_layers=bad).refusals,
                                 ('stockpile-layers-invalid',))

    def test_turn_two_spit_up_and_swallow_execute_from_the_public_layers(self):
        """The layers come from the lines. Two: Spit Up deals its 200-BP damage and Swallow at 100/320 heals half; the
        layers go. None: both fail their Try."""
        from gpu_engine.v5_hypothetical_state import stockpile_layers_from_lines
        two = stockpile_layers_from_lines([*LEAD, *stockpiled(2)])
        none = stockpile_layers_from_lines([*LEAD, '|move|p1a: Pelipper|Tackle|p2a: Snorlax', '|upkeep', '|turn|2'])
        self.assertEqual((two, none), ((2, 0), (0, 0)))
        for layers, foe_hp, own_hp in ((two, 320 - w16.SPIT_UP_DAMAGE[2], 260), (none, 320, 100)):
            with self.subTest(layers=layers):
                spit, swallow = (self.root(self.spec(move, hp=100), stockpile_layers=layers)
                                 for move in ('spitup', 'swallow'))
                self.assertEqual((spit.refusals, swallow.refusals), ((), ()))
                spat, swallowed = (self.play(root.state, self.chance(1)) for root in (spit, swallow))
                self.assertEqual(int(self.at(spat, 'hp', 1)[0]), foe_hp)
                self.assertEqual(int(self.at(swallowed, 'hp', 0)[0]), own_hp)
                for state in (spat, swallowed):
                    self.assertFalse(np.asarray(state.stockpile_layers).any())


class MapSpecCallerTests(unittest.TestCase):
    def test_every_production_caller_passes_the_layers(self):
        """Every map_spec call outside the tests names stockpile_layers, so none can drop them silently."""
        import ast
        root, callers = HERE.parent, {}
        for folder in ('gpu_engine', 'src', 'scripts'):
            for path in sorted((root / folder).rglob('*.py')):
                source = path.read_text(encoding='utf-8')
                if 'map_spec(' not in source:
                    continue
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.Call) and getattr(node.func, 'attr', getattr(node.func, 'id', '')) == 'map_spec':
                        callers.setdefault(path.name, []).append({k.arg for k in node.keywords})
        self.assertEqual(sorted(callers), ['phase_d_protocol_world.py', 'v5_public_world.py'])
        for name, calls in callers.items():
            with self.subTest(caller=name):
                self.assertTrue(all('stockpile_layers' in keywords for keywords in calls))


if __name__ == '__main__':
    unittest.main()
