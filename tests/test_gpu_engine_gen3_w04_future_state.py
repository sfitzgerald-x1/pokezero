"""Gen 3 batch W04, reviewer ruling T2: fail-closed mapping of the four side-condition counters in future_state.

gpu_engine/future_state.py classifies reflect_counter, light_screen_counter, safeguard_counter and mist_counter by name
(FIELD_POLICY with the reviewer's reason text, NATIVE_PATHS naming the native side_conditions field, SHAPES (2,), the
legacy-optional set, the refusal, and the optional inactive leaves). Zero leaves map; any nonzero counter refuses
(SIDE_CONDITION_UNREPRESENTED); a historical state without any of the four maps; a partial layout refuses
(PARTIAL_SIDE_CONDITION_LAYOUT); a malformed counter refuses (INVALID_SIDE_CONDITION_COUNTER, or the shape / type guards).
The duration semantics are never guessed: a live condition is refused, not erased.

Before this change every state carrying the four leaves was refused as UNCLASSIFIED_JAX_FIELD (future_state._prepare's
schema check), so the zero-leaf mapping tests and every assertion on the new codes fail on the pre-change code.

Two layers:
- authored dictionaries (tests/test_gpu_engine_future_state.py fixture, its FAKE native module passed explicitly);
- real BattleState values from the W04 step harness (tests/test_gpu_engine_gen3_w04.py: state.empty_state, the jitted
  transition.step_with_chance), through BOTH chance planners' plan_for_state (chance_consumers and phase_d_chance). No
  native construction is patched: a zero-counter root's native input is built explicitly (future_state.
  native_input_from_jax with the FAKE module) and passed as native_input=; a live-counter root goes through the
  planner's own mapper call (which refuses before any native module is imported). A setter's real successor, which
  carries the live condition, is refused whole by the plan's canonical_successor (any REFUSED invalidates the slot).

The planner-level tests run the planners' source and domain pin checks first; until the reviewer refreshes those pins
after W04 (side_conditions.py's seed '0', transition.py, state.py) the planners return CONSUMER_SOURCE_DRIFT /
CONSUMER_DOMAIN_DRIFT, which these tests report as a failure, not a skip.
"""
import itertools
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from gpu_engine import future_state as f  # noqa: E402
from test_gpu_engine_future_state import FAKE, fixture  # noqa: E402
import test_gpu_engine_gen3_w04 as w04  # noqa: E402
from test_gpu_engine_gen3_w04 import (  # noqa: E402
    HAS_JAX, REFLECT, LIGHTSCREEN, MIST, SAFEGUARD, SPLASH, GROWL, SANDATTACK, SCREECH, counters, merge)

FIELDS = ("reflect_counter", "light_screen_counter", "safeguard_counter", "mist_counter")
NATIVE = ("reflect", "light_screen", "safeguard", "mist")
REASON = ("Gen 3 side-condition durations are not yet validated by the native correspondence. "
          "Refuse any nonzero Reflect, Light Screen, Safeguard or Mist counter.")
SHORT = {"reflect_counter": "reflect", "light_screen_counter": "lightscreen", "safeguard_counter": "safeguard",
         "mist_counter": "mist"}
# Slots 1-3 of every mon on both sides: distinct moves, so the planners' exact-slot action binding (future_state.
# native_actions_from_jax refuses DUPLICATE_MOVE_ID) sees no repeated Splash. Slot 0 stays the lane's move (side 0) and
# Splash (side 1); none of these is selected by action (0, 0).
DISTINCT = {"moves": [((s, p, k), m) for s in (0, 1) for p in range(6)
                      for k, m in ((1, GROWL), (2, SANDATTACK), (3, SCREECH))]}


def codes(out):
    return {g.code for g in out.gaps}


def side_gaps(out):
    return {(g.field, g.code) for g in out.gaps if "SIDE_CONDITION" in g.code}


class ClassificationTests(unittest.TestCase):
    def test_the_six_insertions(self):
        self.assertEqual(f.SIDE_CONDITION_FIELDS, FIELDS)
        self.assertEqual(f.SIDE_CONDITION_REASON, REASON)
        for name, native in zip(FIELDS, NATIVE):
            with self.subTest(name=name):
                self.assertEqual(f.FIELD_POLICY[name], REASON)                     # 1 FIELD_POLICY, verbatim
                self.assertEqual(len(f.NATIVE_PATHS[name]), 1)                      # 2 NATIVE_PATHS
                self.assertIn(f"side[].side_conditions.{native}", f.NATIVE_PATHS[name][0])
                self.assertIn("refused unless 0", f.NATIVE_PATHS[name][0])
                self.assertIn(native, f.CONDITIONS)    # the native field exists (its correspondence is what is refused)
                self.assertEqual(f.SHAPES[name], (2,))                              # 3 SHAPES

    def test_policy_shape_and_path_tables_still_cover_the_same_fields(self):
        self.assertEqual(set(f.FIELD_POLICY), set(f.SHAPES))
        self.assertEqual(set(f.FIELD_POLICY), set(f.NATIVE_PATHS))


class AuthoredLayoutTests(unittest.TestCase):
    """Authored dictionaries; the native side is tests/test_gpu_engine_future_state.py's FAKE module, passed explicitly."""

    def construct(self, data, meta):
        out = f.native_input_from_jax(data, None, meta, module=FAKE)
        self.assertIsInstance(out, f.NativeInput, getattr(out, "gaps", out))
        return out

    def test_zero_leaves_map_and_are_certified_as_inactive_zero_leaves(self):
        data, meta = fixture()
        self.assertEqual([data[name] for name in FIELDS], [[0, 0]] * 4)
        native = self.construct(data, meta)
        policies = dict(native.certificate.field_policies)
        self.assertEqual([policies[name] for name in FIELDS], [REASON] * 4)      # 4 legacy-optional, present here
        inactive = dict(native.certificate.inactive_addresses)                   # 6 optional inactive leaves
        self.assertEqual([inactive[name] for name in FIELDS], [(0, 0)] * 4)
        for side in (native.state.side_one, native.state.side_two):
            self.assertEqual([getattr(side.side_conditions, n) for n in NATIVE], [0] * 4)
        left = f.canonical_jax_future(data, None, meta, certificate=native.certificate)
        right = f.canonical_native_future(native.state, native.certificate)
        self.assertEqual(left.key, right.key)

    def test_each_nonzero_counter_on_either_side_refuses(self):
        for name, side, value in itertools.product(FIELDS, (0, 1), (1, 3, 5)):
            data, meta = fixture()
            data[name][side] = value
            with self.subTest(name=name, side=side, value=value):
                out = f.native_input_from_jax(data, None, meta, module=FAKE)          # 5 the refusal
                self.assertIsInstance(out, f.Refused)
                self.assertEqual([(g.field, g.code, g.detail) for g in out.gaps],
                                 [(f"{f.SIDE_NAMES[side]}.{name}", "SIDE_CONDITION_UNREPRESENTED", REASON)])
                self.assertEqual(dict(out.raw_jax)[name][side], value)                # retained, not erased

    def test_a_successor_with_a_live_counter_refuses_against_a_zero_certificate(self):
        data, meta = fixture()
        native = self.construct(data, meta)
        for name in FIELDS:
            successor = deepcopy(data)
            successor[name] = [4, 0]
            with self.subTest(name=name):
                out = f.canonical_jax_future(successor, None, meta, certificate=native.certificate)
                self.assertIsInstance(out, f.Refused)
                self.assertEqual(side_gaps(out), {(f"side_one.{name}", "SIDE_CONDITION_UNREPRESENTED")})
                self.assertEqual(dict(out.raw_jax)[name], (4, 0))

    def test_an_expired_counter_maps_again_with_no_residue(self):
        data, meta = fixture()
        native = self.construct(data, meta)
        zero = f.canonical_jax_future(data, None, meta, certificate=native.certificate)
        for name in FIELDS:
            live = deepcopy(data);live[name] = [0, 1]
            self.assertIsInstance(f.native_input_from_jax(live, None, meta, module=FAKE), f.Refused)
            expired = deepcopy(live);expired[name] = [0, 0]   # the residual's 1 -> 0
            with self.subTest(name=name):
                again = self.construct(expired, meta)
                self.assertEqual(again.raw_native, native.raw_native)
                self.assertEqual(f.canonical_jax_future(expired, None, meta, certificate=native.certificate).key, zero.key)

    def test_a_historical_state_without_any_leaf_maps(self):
        data, meta = fixture()
        full = self.construct(data, meta)
        for name in FIELDS:
            del data[name]
        old = self.construct(data, meta)
        self.assertEqual(old.raw_native, full.raw_native)
        self.assertFalse(set(FIELDS) & set(dict(old.certificate.field_policies)))
        self.assertFalse(set(FIELDS) & set(dict(old.certificate.inactive_addresses)))

    def test_partial_layouts_refuse(self):
        for size in (1, 2, 3):
            for kept in itertools.combinations(FIELDS, size):
                data, meta = fixture()
                for name in FIELDS:
                    if name not in kept:
                        del data[name]
                with self.subTest(kept=kept):
                    out = f.native_input_from_jax(data, None, meta, module=FAKE)
                    self.assertIsInstance(out, f.Refused)
                    self.assertIn("PARTIAL_SIDE_CONDITION_LAYOUT", codes(out))

    def test_malformed_counters_refuse(self):
        for value in (-1, 6, 127, True, False):
            for name in FIELDS:
                data, meta = fixture()
                data[name] = [0, value]
                with self.subTest(name=name, value=value):
                    out = f.native_input_from_jax(data, None, meta, module=FAKE)
                    self.assertIsInstance(out, f.Refused)
                    self.assertIn((f"side_two.{name}", "INVALID_SIDE_CONDITION_COUNTER"), side_gaps(out))
        for bad in ([0], [0, 0, 0], [[0, 0], [0, 0]], 0):
            data, meta = fixture()
            data["mist_counter"] = bad
            with self.subTest(shape=bad):
                out = f.native_input_from_jax(data, None, meta, module=FAKE)
                self.assertIsInstance(out, f.Refused)
                self.assertIn("INVALID_FIELD_SHAPE", codes(out))
        data, meta = fixture()
        data["safeguard_counter"] = [0, 1.5]
        out = f.native_input_from_jax(data, None, meta, module=FAKE)
        self.assertIsInstance(out, f.Refused)
        self.assertIn("INVALID_INPUT", codes(out))


@unittest.skipUnless(HAS_JAX, "requires JAX")
class RealStatePlannerTests(w04.StepHarness, unittest.TestCase):
    """Real BattleState values from the W04 harness (state.empty_state, the jitted step_with_chance), through both
    chance planners. The kernel table is the real MoveTable of the harness metadata (transition.tables_from_metadata)."""
    CAP = 100_000_000

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, phase_d_chance
        cls.planners = (chance_consumers, phase_d_chance)
        cls.meta = w04.transition_metadata()

    def native(self, state, lane):
        """The native input, built explicitly (no patched construction) from the root's own lane."""
        out = f.native_input_from_jax(state, lane, self.meta, module=FAKE)
        self.assertIsInstance(out, f.NativeInput, getattr(out, "gaps", out))
        return out

    def plan(self, planner, state, lane, *, native_input=None):
        return planner.plan_for_state(state, lane, (0, 0), self.table, self.meta, cap=self.CAP, native_input=native_input)

    def test_zero_leaves_map_for_both_planners(self):
        root = self.build([(REFLECT, DISTINCT), (SPLASH, DISTINCT)])
        self.assertEqual(np.asarray(root.reflect_counter).tolist(), [[0, 0], [0, 0]])
        for planner in self.planners:
            for lane in (0, 1):
                with self.subTest(planner=planner.__name__, lane=lane):
                    plan = self.plan(planner, root, lane, native_input=self.native(root, lane))
                    self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, "gaps", plan))

    def test_each_live_counter_on_either_side_refuses_the_root_for_both_planners(self):
        lanes = [(SPLASH, merge(DISTINCT, counters(**{SHORT[name]: (side, 3)}))) for name in FIELDS for side in (0, 1)]
        root = self.build(lanes)
        for planner in self.planners:
            for lane, (name, side) in enumerate(itertools.product(FIELDS, (0, 1))):
                with self.subTest(planner=planner.__name__, name=name, side=side):
                    # No native_input: the planner's own mapper call refuses before constructing anything.
                    out = self.plan(planner, root, lane)
                    self.assertIsInstance(out, f.Refused)
                    self.assertEqual(side_gaps(out), {(f"{f.SIDE_NAMES[side]}.{name}", "SIDE_CONDITION_UNREPRESENTED")})
                    self.assertEqual(dict(out.raw_jax)[name][side], 3)

    def test_a_setters_successor_is_refused_whole_and_never_erased(self):
        """Side 0 uses each setter from a zero-counter root: the root plans; the real successor carries the condition at
        4 (5, then this turn's residual) and the plan's canonical_successor refuses it, keeping the raw counter. The
        Splash lane's successor maps, with every native side condition 0."""
        setters = (REFLECT, LIGHTSCREEN, SAFEGUARD, MIST)
        root = self.build([(move, DISTINCT) for move in setters] + [(SPLASH, DISTINCT)])
        successor = self.play(root, self.chance(5))
        for lane, name in enumerate(FIELDS):
            self.assertEqual(np.asarray(getattr(successor, name))[lane].tolist(), [4, 0], name)
        for planner in self.planners:
            for lane, name in enumerate(FIELDS):
                with self.subTest(planner=planner.__name__, setter=name):
                    plan = self.plan(planner, root, lane, native_input=self.native(root, lane))
                    self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, "gaps", plan))
                    out = plan.canonical_successor(successor, lane)
                    self.assertIsInstance(out, f.Refused)
                    self.assertEqual(side_gaps(out), {(f"side_one.{name}", "SIDE_CONDITION_UNREPRESENTED")})
                    self.assertEqual(dict(out.raw_jax)[name], (4, 0))
            with self.subTest(planner=planner.__name__, setter="splash control"):
                plan = self.plan(planner, root, 4, native_input=self.native(root, 4))
                self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, "gaps", plan))
                out = plan.canonical_successor(successor, 4)
                self.assertIsInstance(out, f.CanonicalFuture, getattr(out, "gaps", out))
                key = dict(out.key)
                for side in f.SIDE_NAMES:
                    self.assertEqual([key[f"{side}.side_conditions.{n}"] for n in NATIVE], [0] * 4)

    def test_the_successor_refusal_is_the_mapper_s_own_without_any_plan(self):
        """The same successor through future_state directly (the call both planners' canonical_successor makes), so the
        refusal is checked independently of the planners' pin state."""
        setters = (REFLECT, LIGHTSCREEN, SAFEGUARD, MIST)
        root = self.build([(move, DISTINCT) for move in setters] + [(SPLASH, DISTINCT)])
        successor = self.play(root, self.chance(5))
        for planner in self.planners:
            self.assertIs(planner.mapping, f)
        for lane, name in enumerate(FIELDS):
            out = f.canonical_jax_future(successor, lane, self.meta, certificate=self.native(root, lane).certificate)
            self.assertIsInstance(out, f.Refused)
            self.assertEqual(side_gaps(out), {(f"side_one.{name}", "SIDE_CONDITION_UNREPRESENTED")})
        out = f.canonical_jax_future(successor, 4, self.meta, certificate=self.native(root, 4).certificate)
        self.assertIsInstance(out, f.CanonicalFuture, getattr(out, "gaps", out))

    def test_an_expired_counter_maps_again_on_a_real_state(self):
        """Each counter at 1 on side 1: the root refuses; one Splash turn's side residual takes it to 0 (state.py:
        removed at 0), and that successor maps for both planners."""
        lanes = [(SPLASH, merge(DISTINCT, counters(**{SHORT[name]: (1, 1)}))) for name in FIELDS]
        root = self.build(lanes)
        after = self.play(root, self.chance(len(lanes)))
        for lane, name in enumerate(FIELDS):
            self.assertIsInstance(f.native_input_from_jax(root, lane, self.meta, module=FAKE), f.Refused)
            self.assertEqual(np.asarray(getattr(after, name))[lane].tolist(), [0, 0], name)
        for planner in self.planners:
            for lane, name in enumerate(FIELDS):
                with self.subTest(planner=planner.__name__, name=name):
                    plan = self.plan(planner, after, lane, native_input=self.native(after, lane))
                    self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, "gaps", plan))


if __name__ == "__main__":
    unittest.main()
