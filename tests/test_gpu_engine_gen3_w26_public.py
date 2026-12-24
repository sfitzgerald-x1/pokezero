"""Gen 3 batch W26 (M13), PROVISIONAL: public projection, planners, native refusals and the simulator tape.

- engine_device_public_hooks.copy_and_change fails closed (BAD_PUBLIC_VALUE) on every lane where a member executed;
- both planners declare conversion_type.{s} per seat, through the real plan_for_state, in BOTH Speed orders (X20);
  ordinary_law refuses a declared consumer by name for the six-field native wire; conditional_law refuses a queued
  Conversion / Conversion 2 on a resumed root by name;
- finite_law.ResidueDomain: the residue-class cells that replace listing 12252240 values per side are exactly the listed
  sets (values, order, masses, comparison results), and an aliased one refuses;
- fidelity.chance_tape, chance_hooks.cjs, effect_probe and move_proof carry the stream with the engine's bound; move_proof
  draws it after W05's bank, so no earlier seeded tape value moves.

The plan_for_state cases refuse with a *_DRIFT code while the source / domain pins are stale (copy_moves.py is seeded '0',
which never matches). Run scripts/refresh_source_pins.py after the last source edit; never write a digest by hand.
"""
import importlib.util
import itertools
import math
import random
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import test_gpu_engine_gen3_w13 as w13  # noqa: E402
import test_gpu_engine_gen3_w26 as w26  # noqa: E402
from gpu_engine import carry_law, finite_law  # noqa: E402

ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))
MV = w26.MV


class RegistrationTests(unittest.TestCase):
    def test_finite_law_coordinates(self):
        names = [name for name, _ in finite_law.COORDINATES]
        at = names.index('conversion_type.0')
        self.assertEqual(names[at:at + 2], ['conversion_type.0', 'conversion_type.1'])
        self.assertEqual(names[at - 1], 'crit_third.1.6')
        self.assertEqual(finite_law.CONVERSION_TYPE_COORDINATES, ('conversion_type.0', 'conversion_type.1'))
        self.assertEqual({bound for name, bound in finite_law.COORDINATES if name.startswith('conversion_type.')},
                         {w26.CONVERSION_TYPE_BOUND})

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_planner_consumers_and_mirrors(self):
        from gpu_engine import chance_consumers, phase_d_chance
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertIn('conversion_type.0', planner.CONSUMERS)
                self.assertIn('conversion_type.1', planner.CONSUMERS)
                self.assertEqual(planner.CONVERSION_MODULI, (1, 2, 3, 4))
                self.assertLessEqual({'conversion', 'conversion2'}, set(planner.RESIDUAL_TIES_GHOST_MOVES))
                self.assertEqual(planner.COPY_ABILITY_MOVES, frozenset(('roleplay', 'skillswap')))
                self.assertEqual(planner.COPY_STAGE_MOVES, frozenset(('psychup',)))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_ordinary_law_native_wire(self):
        from gpu_engine import conditioned_future, ordinary_law
        self.assertEqual(ordinary_law.NATIVE_STEP_CHANCE,
                         ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie'))
        self.assertEqual(ordinary_law.JAX_ONLY_CHANCE[-5:],
                         ('crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(ordinary_law.CONVERSION_TYPE_REFUSAL, 'ORDINARY_NATIVE_CONVERSION_TYPE_CONSUMER')
        self.assertIn(conditioned_future.SAVED_CONVERSION_TYPE, ordinary_law.BANK_FIELDS)
        self.assertEqual(ordinary_law.CAPSULE[-2:],
                         (conditioned_future.SAVED_CONVERSION_TYPE, conditioned_future.SAVED_BOUNCE_ACCURACY))
        # The native capsule (six-field wire) itself is unchanged.
        self.assertNotIn(conditioned_future.SAVED_CONVERSION_TYPE, conditioned_future.CAPSULE_FIELDS)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_conditional_law_queued_reader(self):
        from gpu_engine import conditional_law
        meta = w26.metadata()
        party = [[MV['splash']] * 4 for _ in range(6)]

        def data(actor, known):
            moves = [[list(m) for m in party], [list(m) for m in party]]
            if actor in (0, 1):
                moves[actor][0] = list(known) + [MV['splash']] * (4 - len(known))
            return dict(queued_actor=actor, active=[0, 0], moves=moves)
        self.assertEqual(conditional_law.SAVED_CONVERSION_TYPE_QUEUED_MOVE, 'SAVED_CONVERSION_TYPE_QUEUED_MOVE')
        self.assertTrue(conditional_law._queued_conversion_type_reachable(meta, data(0, [MV['conversion']])))
        self.assertTrue(conditional_law._queued_conversion_type_reachable(meta, data(1, [MV['conversion2']])))
        self.assertFalse(conditional_law._queued_conversion_type_reachable(meta, data(0, [MV['mimic']])))
        self.assertFalse(conditional_law._queued_conversion_type_reachable(meta, data(-1, [])))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_simulator_tape_carriers(self):
        from gpu_engine import effect_probe, fidelity, move_proof
        self.assertEqual((fidelity.CONVERSION_TYPE_SALT, fidelity.CONVERSION_TYPE_BOUND),
                         (w26.CONVERSION_TYPE_SALT, w26.CONVERSION_TYPE_BOUND))
        self.assertEqual(effect_probe.BOUNDS['conversion_type'], w26.CONVERSION_TYPE_BOUND)
        self.assertEqual(effect_probe.DEFAULT_TAPE['conversion_type'], [0, 0])
        self.assertEqual(move_proof.LATE_TAPE_STREAMS, ('conversion_type', 'bounce_accuracy'))
        hooks = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        self.assertIn('const CONVERSION_TYPE_BOUND=12252240;', hooks)
        self.assertIn("(c.conversion_type===undefined||row(c.conversion_type,[CONVERSION_TYPE_BOUND,CONVERSION_TYPE_BOUND]))",
                      hooks)
        self.assertIn("unknown('CONVERSION_TYPE_STREAM_ABSENT'", hooks)
        self.assertIn("take(c,'conversion_type',s,c.conversion_type[s])%items.length", hooks)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_cuda_gap_is_registered(self):
        from gpu_engine import v2e_diff
        self.assertEqual(v2e_diff.CUDA_CHANCE_DEFERRED[-4:],
                         ('conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertNotIn('conversion_type', v2e_diff.CUDA_CHANCE_COMPARED)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LateTapeStreamTests(unittest.TestCase):
    """move_proof._random_tape draws conversion_type LAST: with and without it, every other value of a seed is equal."""
    BANKS = (('multihit', (2, 20), w26.MULTIHIT_BOUNDS),)

    def test_no_earlier_value_moves(self):
        from gpu_engine import effect_probe as ep, move_proof as mp
        from test_gpu_engine_move_proof import standin_scenario
        self.assertEqual(mp.LATE_TAPE_STREAMS, ('conversion_type', 'bounce_accuracy'))
        early = (('random_power', (2,), 30300), ('residual_ties', (8,), 2))
        late = (('conversion_type', (2,), w26.CONVERSION_TYPE_BOUND),)
        names = ('random_power', 'residual_ties')
        sc = standin_scenario()
        for lane, step in itertools.product(range(3), range(3)):
            with self.subTest(lane=lane, step=step):
                old, old_aux = mp._random_tape(ep, sc, lane, step, (early, names), self.BANKS)
                new, new_aux = mp._random_tape(ep, sc, lane, step, (early + late, names + ('conversion_type',)),
                                               self.BANKS)
                self.assertEqual(new_aux, old_aux)
                self.assertEqual({k: v for k, v in new.items() if k != 'conversion_type'}, old)
                self.assertIn('multihit', old)
                self.assertEqual(len(new['conversion_type']), 2)
                self.assertTrue(all(0 <= v < w26.CONVERSION_TYPE_BOUND for v in new['conversion_type']))


class ResidueDomainTests(unittest.TestCase):
    """finite_law.ResidueDomain against listed tuples (no JAX): exact sets, never an approximation."""

    def test_equals_the_listed_set(self):
        for bound, modulus in ((12, 4), (12, 12), (24, 6), (30, 5), (7, 1)):
            for size in range(1, modulus + 1):
                for residues in itertools.combinations(range(modulus), size):
                    domain = finite_law.ResidueDomain(bound, modulus, residues)
                    listed = [v for v in range(bound) if v % modulus in residues]
                    self.assertEqual(list(domain), listed)
                    self.assertEqual(len(domain), len(listed))
                    self.assertEqual([domain[i] for i in range(len(domain))], listed)
                    self.assertEqual([v for v in range(-3, bound + 3) if v in domain], listed)
                    self.assertNotIn(True, domain)
                    with self.assertRaises(IndexError):
                        domain[len(domain)]

    def test_malformed_domains_refuse(self):
        for args in ((12, 5, (0,)), (12, 4, ()), (12, 4, (1, 0)), (12, 4, (0, 0)), (12, 4, (4,)), (12, 4, (-1,)),
                     (12, 4, [0]), (12, 4, (True,)), (0, 1, (0,)), (12, 0, (0,)), (12.0, 4, (0,))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                finite_law.ResidueDomain(*args)

    def test_partition_masses_are_exact(self):
        """Every modulus a planner declares: the cells equal the residue classes, each of mass 1 / n, summing to one."""
        bound = w26.CONVERSION_TYPE_BOUND
        for n in range(1, 18):
            cells = finite_law.partition(bound, (finite_law.Observation('modulo', n),))
            self.assertEqual([cell.representative for cell in cells], list(range(n)))
            self.assertEqual([cell.mass for cell in cells], [F(1, n)] * n)
            self.assertEqual([len(cell.members) for cell in cells], [bound // n] * n)
            for cell in cells:
                self.assertIs(type(cell.members), finite_law.ResidueDomain)
                self.assertIn(cell.representative, cell.members)
        inactive = finite_law.partition(bound, ())
        self.assertEqual([(cell.representative, len(cell.members), cell.mass) for cell in inactive], [(0, bound, F(1))])
        # Several moduli refine jointly: (v % 2, v % 3) has six cells, as v % 6 does.
        joint = finite_law.partition(bound, (finite_law.Observation('modulo', 2), finite_law.Observation('modulo', 3)))
        self.assertEqual([cell.members.residues for cell in joint], [(r,) for r in range(6)])

    def test_the_two_partition_paths_agree(self):
        """The residue path and the listing path on one bound above the limit: same cells, same member sets."""
        bound = 131070   # 2 * 65535 > LISTED_BOUND_LIMIT
        self.assertGreater(bound, finite_law.LISTED_BOUND_LIMIT)
        observations = (finite_law.Observation('modulo', 3), finite_law.Observation('modulo', 5))
        fast = finite_law.partition(bound, observations)
        listed = finite_law.partition(bound, observations + (finite_law.Observation('less_than', bound),))
        self.assertTrue(all(type(cell.members) is tuple for cell in listed))
        self.assertEqual([(c.representative, tuple(c.members), c.mass) for c in fast],
                         [(c.representative, c.members, c.mass) for c in listed])

    def test_every_older_bound_keeps_its_listed_cells(self):
        for name, bound in finite_law.COORDINATES:
            if name.startswith('conversion_type.'):
                continue
            with self.subTest(coordinate=name):
                self.assertLessEqual(bound, finite_law.LISTED_BOUND_LIMIT)
                self.assertIs(type(finite_law.partition(bound, ())[0].members), tuple)


def _compare(space, reference, native):
    terms = [tuple(carry_law.OutputTerm(physical, pattern, mass) for physical, pattern, mass in side)
             for side in (reference, native)]
    return carry_law.compare(carry_law.OutputLaw(space, terms[0]), carry_law.OutputLaw(space, terms[1]),
                             mass_tolerance=F(), max_nodes=100_000)


class ResidueComparisonTests(unittest.TestCase):
    """carry_law.compare gives the same Comparison for a ResidueDomain as for the tuple it stands for."""
    BOUND = 12
    SPACE = carry_law.OutputSpace((('x', 12), ('y', 12)))

    def random_law(self, rng, residue):
        """A law of independent copies and constants; `residue` renders each domain as a ResidueDomain or a tuple."""
        count = rng.randint(1, 3)
        terms = []
        for _ in range(count):
            pattern = []
            for identity in range(2):
                if rng.random() < .3:
                    pattern.append((0, rng.randrange(self.BOUND)))
                    continue
                modulus = rng.choice((2, 3, 4, 6))
                domain = finite_law.ResidueDomain(self.BOUND, modulus,
                                                  tuple(sorted(rng.sample(range(modulus), rng.randint(1, modulus)))))
                pattern.append((1, identity, domain if residue else tuple(domain)))
            terms.append((('physical', rng.randrange(2)), carry_law._canonical_pattern(tuple(pattern)), F(1, count)))
        return terms

    def test_equal_to_the_listed_comparison(self):
        nonzero = 0
        for seed in range(200):
            results = []
            for residue in (False, True):
                rng = random.Random(seed)
                results.append(_compare(self.SPACE, self.random_law(rng, residue), self.random_law(rng, residue)))
            listed, compact = results
            with self.subTest(seed=seed):
                for field in ('reference_only', 'native_only', 'max_probability_difference', 'half_l1', 'reference_mass',
                              'native_mass'):
                    self.assertEqual(getattr(compact, field), getattr(listed, field), field)
                self.assertEqual(compact.witness is None, listed.witness is None)
            nonzero += listed.half_l1 > 0
        self.assertGreater(nonzero, 50)          # the cases are not all trivially equal

    def test_a_listed_value_inside_a_residue_domain_is_counted_once(self):
        """Constant 4 against the uniform copy of all twelve values: 11 values are native only, half L1 = 11/12."""
        space = carry_law.OutputSpace((('x', 12),))
        whole = finite_law.ResidueDomain(12, 1, (0,))
        for domain in (whole, tuple(whole)):
            out = _compare(space, [((), ((0, 4),), F(1))], [((), ((1, 0, domain),), F(1))])
            self.assertEqual((out.reference_only, out.native_only, out.half_l1), (0, 11, F(11, 12)))

    def test_an_aliased_residue_domain_refuses(self):
        whole = finite_law.ResidueDomain(12, 1, (0,))
        aliased = [((), ((1, 0, whole), (1, 0, whole)), F(1))]
        separate = [((), ((1, 0, whole), (1, 1, whole)), F(1))]
        with self.assertRaisesRegex(ValueError, 'ALIASED_RESIDUE_DOMAIN_UNSUPPORTED'):
            _compare(self.SPACE, aliased, separate)

    def test_execution_cells_and_copies_of_the_real_coordinate(self):
        """A complete plan with conversion_type.0 read modulo 3: three cells of mass 1/3, whose merged copies equal the
        unrefined copy; a changed domain refuses."""
        name = 'conversion_type.0'
        bound = w26.CONVERSION_TYPE_BOUND

        def plan(*observations):
            return finite_law.Plan(tuple(
                finite_law.Axis(c, observations, ('authored toy consumer',)) if c == name and observations
                else finite_law.Axis(c, (), inactive_reason='authored toy output has no consumer')
                for c, _ in finite_law.COORDINATES))
        space = carry_law.OutputSpace(((name, bound),))

        def law(p):
            return carry_law.OutputLaw(space, tuple(
                carry_law.output_term(p, cell, (), ((name, carry_law.Copy(name)),), space)
                for cell in carry_law.execution_cells(p, cap=16)))
        refined, whole = plan(finite_law.Observation('modulo', 3)), plan()
        self.assertEqual([cell.case.mass for cell in carry_law.execution_cells(refined, cap=16)], [F(1, 3)] * 3)
        out = carry_law.compare(law(refined), law(whole), mass_tolerance=F(), max_nodes=1000)
        self.assertEqual((out.half_l1, out.reference_only, out.native_only, out.witness), (0, 0, 0, None))
        cell = next(carry_law.execution_cells(refined, cap=16))
        import dataclasses
        moved = tuple((c, finite_law.ResidueDomain(bound, 3, (1,)) if c == name else members) for c, members in cell.domains)
        with self.assertRaisesRegex(ValueError, 'CELL_DOMAIN_OR_REPRESENTATIVE_CHANGED'):
            dataclasses.replace(cell, domains=moved).validate(refined)
        self.assertEqual(bound, math.lcm(*range(1, 18)))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_cell_binding_binds_the_exact_domain(self):
        """ordinary_panel.cell_binding: equal cells bind equally; another residue class of the same coordinate does not."""
        import dataclasses
        from gpu_engine import ordinary_panel
        whole = finite_law.Plan(tuple(finite_law.Axis(c, (), inactive_reason='authored toy output has no consumer')
                                      for c, _ in finite_law.COORDINATES))
        cell = next(carry_law.execution_cells(whole, cap=1))
        self.assertEqual(ordinary_panel.cell_binding(cell), ordinary_panel.cell_binding(dataclasses.replace(cell)))
        for residues in ((0,), (1,)):
            moved = tuple((c, finite_law.ResidueDomain(w26.CONVERSION_TYPE_BOUND, 2, residues)
                           if c == 'conversion_type.0' else members) for c, members in cell.domains)
            self.assertNotEqual(ordinary_panel.cell_binding(cell),
                                ordinary_panel.cell_binding(dataclasses.replace(cell, domains=moved)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TapeTests(w26.W26Harness, unittest.TestCase):
    def test_fidelity_tape_fresh_and_saved(self):
        import jax.numpy as j
        from gpu_engine import fidelity
        state = self.build([(w26.SPLASH, {})])
        fresh = np.asarray(self.t.sample_chance_inputs(state).conversion_type)[0].tolist()
        self.assertEqual(fidelity.chance_tape(state, 0, 0)['conversion_type'], fresh)
        paused = state._replace(pending_residual=j.ones(1, bool), conversion_type_draws=j.asarray([[5, 12252239]], j.int32))
        self.assertEqual(fidelity.chance_tape(paused, 0, 1)['conversion_type'], [5, 12252239])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PublicHookTests(unittest.TestCase):
    def test_copy_and_change_fails_closed_on_acting_lanes(self):
        import inspect
        from gpu_engine import engine_device_public_hooks as hooks
        source = inspect.getsource(hooks.copy_and_change)
        self.assertIn('BAD_PUBLIC_VALUE', source)
        self.assertLess(source.index('BAD_PUBLIC_VALUE'), source.index('observe('))


PLANNER_ACTIONS = (0, 1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(w26.W26Harness, unittest.TestCase):
    """Both planners through plan_for_state, both Speed orders (X20). Side 0 uses slot 0, side 1 slot 1. Expectation:
    the seat that may execute Conversion / Conversion 2 has its conversion_type axis ACTIVE and the other seat's
    inactive; a seat with neither has both inactive. Refuses with *_DRIFT while the pins are stale (module docstring).

    The host table is the shared authored one plus the engine's real `copy` family (transition.tables_from_metadata):
    without that family a table has no Conversion reader and a planner correctly declares none. Mimic never reaches a
    planner: the native mapper refuses it (future_state.DYNAMIC_INVENTORY), and both planners return that refusal."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.host_table = dict(table(cls.meta), copy=cls.table.copy)

    def root(self, lanes, foe_moves):
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        moves[..., 1:] = (MV['splash'], MV['growl'], MV['protect'])
        moves[:, 1, :, 0] = MV['tackle']
        for lane, move in enumerate(foe_moves):
            if move is not None:
                moves[lane, 1, :, 1] = move
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    def test_conversion_type_axes_both_seats_both_speed_orders(self):
        members = [(MV['conversion'], None, (True, False)), (MV['tackle'], MV['conversion2'], (False, True)),
                   (MV['conversion2'], MV['conversion'], (True, True)), (MV['camouflage'], MV['psychup'], (False, False))]
        for faster in (False, True):
            lanes = [(move, w13.FASTER_FOE if faster else {}) for move, _, _ in members]
            state = self.root(lanes, [foe for _, foe, _ in members])
            for planner in self.planners:
                for lane, (move, foe, want) in enumerate(members):
                    with self.subTest(planner=planner.__name__, lane=lane, foe_faster=faster):
                        native = self.mapping.native_input_from_jax(state, lane, self.meta, module=self.fake)
                        self.assertIsInstance(native, self.mapping.NativeInput, getattr(native, 'gaps', native))
                        out = planner.plan_for_state(state, lane, PLANNER_ACTIONS, self.host_table, self.meta,
                                                     cap=100_000_000, native_input=native)
                        self.assertIsInstance(out, planner.ConsumerPlan, [g.code for g in getattr(out, 'gaps', ())])
                        axes = {axis.coordinate: axis for axis in out.law.axes}
                        got = tuple(axes[f'conversion_type.{s}'].inactive_reason is None for s in range(2))
                        self.assertEqual(got, want)

    def test_mimic_is_refused_by_the_native_mapper_and_both_planners(self):
        for faster in (False, True):
            state = self.root([(MV['mimic'], w13.FASTER_FOE if faster else {})], [None])
            native = self.mapping.native_input_from_jax(state, 0, self.meta, module=self.fake)
            for planner in self.planners:
                with self.subTest(planner=planner.__name__, foe_faster=faster):
                    self.assertIsInstance(native, self.mapping.Refused)
                    self.assertEqual({gap.code for gap in native.gaps}, {'DYNAMIC_HISTORY_CONTEXT_UNRESOLVED'})
                    out = planner.plan_for_state(state, 0, PLANNER_ACTIONS, self.host_table, self.meta,
                                                 cap=100_000_000, native_input=native)
                    self.assertIsInstance(out, self.mapping.Refused)
                    self.assertEqual(out.gaps, native.gaps)   # the mapper's refusal, not a *_DRIFT one


if __name__ == '__main__':
    unittest.main()
