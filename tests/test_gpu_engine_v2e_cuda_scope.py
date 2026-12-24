"""CUDA chance diagnostic scope (round-2 verdict section 5, "§8.2"): CPU-only inventory and sentinel checks.

The complete transition.ChanceInputs field set must be split by name into the six streams the hand-written CUDA
chance kernel draws (v2e_diff.CUDA_CHANCE_COMPARED, compared bitwise with the key advance) and the deferred,
unsupported streams (v2e_diff.CUDA_CHANCE_DEFERRED). A new ChanceInputs field fails here by name. The deferred
streams must never be credited as equal: the CUDA side's assembly reports each as an out-of-range sentinel.

Gen 3 wave 2 (W05 multi-hit refit on K, VERDICT-W05-DESIGN Q9): ChanceInputs.multihit (position 10) is the FIFTH
deferred stream, by name; the kernel is not widened. The previous four deferred streams, the compared six, the key
advance and the sentinel are unchanged; the total width was eleven.
Waves 3..12 append delayed_accuracy (11), lock_fatigue (12), item_pick (13), quick_claw (14), held_extra (15),
crit_third (16), conversion_type (17) and bounce_accuracy (18); the kernel is not widened and the total width is
nineteen (13 deferred streams).

No CUDA, nvcc or GPU is needed: v2e_cuda.chance is never called; a JAX stand-in plays the kernel's seven outputs.
No CUDA parity is claimed; the implementation belongs to CUDA option A / design 13 item 6.
"""
import collections
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import transition, v2e_diff
from gpu_engine.state import empty_state

# The verdict enumerates these four by name; they are deferred, never compared as equal (K's scope, kept as history).
PREVIOUS_DEFERRED = ('effect', 'shed_skin', 'random_power', 'residual_ties')
# VERDICT-W05-DESIGN Q9: multihit (5th), delayed_accuracy (6th), lock_fatigue (7th), item_pick (8th), quick_claw (9th), held_extra (10th), crit_third (11th), conversion_type (12th), bounce_accuracy (13th), caller_pick (14th), metronome (15th).
DEFERRED = PREVIOUS_DEFERRED + ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome')
COMPARED = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie')
LANES = 8


def _leaf(name):
    return jax.tree_util.keystr((jax.tree_util.DictKey(name),))


def _state(lanes=LANES, seed=0):
    rng = np.random.default_rng(seed)
    keys = j.asarray(rng.integers(0, 1 << 32, (lanes, 2), dtype=np.uint64).astype(np.uint32))
    return empty_state(lanes)._replace(keys=keys)


def _kernel_stand_in(s):
    """What a bit-exact six-field kernel would return: the six compared streams, then the key advance."""
    x = transition.sample_chance_inputs(s)
    return tuple(getattr(x, n) for n in v2e_diff.CUDA_CHANCE_COMPARED) + (
        jax.vmap(lambda k: jax.random.split(k, 2))(s.keys)[:, 0],)


class CudaChanceScopeInventoryTest(unittest.TestCase):
    def test_every_chance_inputs_field_is_compared_or_deferred(self):
        fields = transition.ChanceInputs._fields
        scoped = v2e_diff.CUDA_CHANCE_COMPARED + v2e_diff.CUDA_CHANCE_DEFERRED
        self.assertEqual([f for f in fields if f not in scoped], [], 'ChanceInputs fields neither compared nor deferred')
        self.assertEqual([f for f in scoped if f not in fields], [], 'declared scope names ChanceInputs no longer has')
        self.assertEqual(v2e_diff.chance_scope_problems(fields), dict(unscoped=[], missing=[]))
        self.assertIs(v2e_diff.chance_scope(transition.ChanceInputs(*[None] * 6)).__class__, transition.ChanceInputs)

    def test_the_deferred_streams_are_exactly_the_four_named(self):
        # K's four, in K's order, then W05, W08, W06, W19, W21, W18, W26, W27 and W25.
        self.assertEqual(v2e_diff.CUDA_CHANCE_DEFERRED[:4], PREVIOUS_DEFERRED)
        self.assertEqual(v2e_diff.CUDA_CHANCE_DEFERRED[4:],
                         ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(v2e_diff.CUDA_CHANCE_DEFERRED, DEFERRED)

    def test_the_compared_six_are_the_positional_six_disjoint_from_the_deferred(self):
        compared, deferred = v2e_diff.CUDA_CHANCE_COMPARED, v2e_diff.CUDA_CHANCE_DEFERRED
        self.assertEqual(len(compared), 6)
        self.assertEqual(compared, COMPARED)
        self.assertEqual(compared, transition.ChanceInputs._fields[:6])
        self.assertEqual(set(compared) & set(deferred), set())
        self.assertEqual(len(set(compared + deferred)), len(compared) + len(deferred))
        self.assertEqual(len(transition.ChanceInputs._fields), len(compared) + len(deferred))
        self.assertEqual(len(transition.ChanceInputs._fields), 21)
        self.assertEqual(transition.ChanceInputs._fields[10:],
                         ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(v2e_diff.CUDA_CHANCE_KEY_ADVANCE, 'next_keys')
        self.assertEqual(v2e_diff.CUDA_CHANCE_OUTPUTS, len(compared) + 1)
        self.assertEqual(v2e_diff.CUDA_CHANCE_OUTPUTS, 7)                    # the kernel is not widened (Q9)

    def test_a_new_field_fails_by_name(self):
        extended = transition.ChanceInputs._fields + ('new_stream',)
        self.assertEqual(v2e_diff.chance_scope_problems(extended), dict(unscoped=['new_stream'], missing=[]))
        grown = collections.namedtuple('ChanceInputs', extended)
        with self.assertRaisesRegex(ValueError, 'new_stream'):
            v2e_diff.chance_scope(grown(*[None] * len(extended)))

    def test_a_dropped_field_fails_by_name(self):
        for name in DEFERRED:
            with self.subTest(name=name):
                fewer = tuple(f for f in transition.ChanceInputs._fields if f != name)
                self.assertEqual(v2e_diff.chance_scope_problems(fewer), dict(unscoped=[], missing=[name]))
                shrunk = collections.namedtuple('ChanceInputs', fewer)
                with self.assertRaisesRegex(ValueError, name):
                    v2e_diff.chance_scope(shrunk(*[None] * len(fewer)))

    def test_ks_ten_field_chance_inputs_is_out_of_the_current_scope(self):
        """K's ten-field through W27's nineteen-field ChanceInputs are no longer the declared scope: each fails by naming
        what it lacks."""
        ten = transition.ChanceInputs._fields[:10]
        self.assertEqual(ten, COMPARED + PREVIOUS_DEFERRED)
        for width, missing in ((10, ['multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (11, ['delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (12, ['lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (13, ['item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (14, ['quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (16, ['crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (17, ['conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome']),
                               (18, ['bounce_accuracy', 'caller_pick', 'metronome']),
                               (19, ['caller_pick', 'metronome'])):
            with self.subTest(width=width):
                fields = transition.ChanceInputs._fields[:width]
                self.assertEqual(v2e_diff.chance_scope_problems(fields), dict(unscoped=[], missing=missing))
                older = collections.namedtuple('ChanceInputs', fields)
                with self.assertRaisesRegex(ValueError, missing[0]):
                    v2e_diff.chance_scope(older(*[None] * width))


class CudaChanceDeferredSentinelTest(unittest.TestCase):
    """The real v2e_diff chance reference against the real CUDA-side assembly, on CPU, with a bit-exact stand-in
    for the kernel's seven outputs: only the fifteen deferred leaves may differ, and on every lane."""

    def test_the_sentinel_is_outside_every_deferred_stream(self):
        x = transition.sample_chance_inputs(_state())
        self.assertLess(v2e_diff.CUDA_DEFERRED_SENTINEL, 0)
        for name in DEFERRED:
            with self.subTest(name=name):
                self.assertGreaterEqual(int(j.min(getattr(x, name))), 0)

    def test_only_the_deferred_four_differ_and_on_every_lane(self):
        # The deferred thirteen (K's four, W05, W08, W06, W19, W21 quick_claw and held_extra, W18 crit_third, W26 conversion_type, W27 bounce_accuracy).
        reference, _ = v2e_diff._chance()
        s = _state()
        want = reference(s, None, None, None)
        got = v2e_diff.cuda_chance_tree(_kernel_stand_in(s), s)
        diffs = {k: np.asarray(d) for k, d in v2e_diff.lane_differences(want, got).items()}
        names = v2e_diff.CUDA_CHANCE_COMPARED + (v2e_diff.CUDA_CHANCE_KEY_ADVANCE,) + DEFERRED
        self.assertEqual(sorted(diffs), sorted(_leaf(n) for n in names))
        self.assertEqual({k: int(d.sum()) for k, d in diffs.items() if d.any()}, {_leaf(n): LANES for n in DEFERRED})
        self.assertEqual(np.asarray(got['multihit']).shape, (LANES, 2, 20))
        self.assertTrue((np.asarray(got['multihit']) == v2e_diff.CUDA_DEFERRED_SENTINEL).all())
        self.assertEqual(np.asarray(got['delayed_accuracy']).shape, (LANES, 2))
        self.assertTrue((np.asarray(got['delayed_accuracy']) == v2e_diff.CUDA_DEFERRED_SENTINEL).all())
        self.assertEqual(np.asarray(got['lock_fatigue']).shape, (LANES, 2))
        self.assertTrue((np.asarray(got['lock_fatigue']) == v2e_diff.CUDA_DEFERRED_SENTINEL).all())
        self.assertEqual(np.asarray(got['item_pick']).shape, (LANES, 2))
        self.assertTrue((np.asarray(got['item_pick']) == v2e_diff.CUDA_DEFERRED_SENTINEL).all())
        self.assertEqual((np.asarray(got['quick_claw']).shape, np.asarray(got['held_extra']).shape),
                         ((LANES,), (LANES, 2, 15)))
        self.assertEqual(np.asarray(got['crit_third']).shape, (LANES, 2, 6))
        self.assertTrue((np.asarray(got['crit_third']) == v2e_diff.CUDA_DEFERRED_SENTINEL).all())
        self.assertEqual(np.asarray(got['bounce_accuracy']).shape, (LANES, 2))
        self.assertTrue((np.asarray(got['bounce_accuracy']) == v2e_diff.CUDA_DEFERRED_SENTINEL).all())

    def test_a_compared_field_difference_is_still_seen(self):
        reference, _ = v2e_diff._chance()
        s = _state(seed=1)
        out = list(_kernel_stand_in(s))
        out[0] = out[0].at[3, 0, 0].add(1)       # one lane's first compared stream
        diffs = {k: np.asarray(d) for k, d in v2e_diff.lane_differences(reference(s, None, None, None),
            v2e_diff.cuda_chance_tree(tuple(out), s)).items()}
        first = _leaf(v2e_diff.CUDA_CHANCE_COMPARED[0])
        self.assertEqual(np.flatnonzero(diffs[first]).tolist(), [3])

    def test_any_other_kernel_output_count_is_refused(self):
        s = _state()
        out = _kernel_stand_in(s)
        with self.assertRaisesRegex(ValueError, 'returned 6 outputs'):
            v2e_diff.cuda_chance_tree(out[:6], s)
        with self.assertRaisesRegex(ValueError, 'returned 8 outputs'):
            v2e_diff.cuda_chance_tree(out + (out[-1],), s)

    def test_the_harness_never_reports_the_chance_module_equal(self):
        reference, _ = v2e_diff._chance()
        cuda = lambda s, a, t, c: v2e_diff.cuda_chance_tree(_kernel_stand_in(s), s)
        template = (_state(seed=2), j.zeros((LANES, 2), j.int32), j.zeros((LANES, 1), j.int32))
        v2e_diff.MODULES['_chance_scope'] = lambda: (reference, cuda)
        try:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / 'shard-000000.npz'
                np.savez_compressed(path, tick=np.int64(0), level=np.int64(0),
                    **{f'l{i:03d}': np.asarray(x) for i, x in enumerate(jax.tree.leaves(template))})
                result = v2e_diff.run('_chance_scope', [path], template, {}, out=d)
        finally:
            del v2e_diff.MODULES['_chance_scope']
        self.assertFalse(result['equal'])
        self.assertEqual(result['lane_steps'], LANES)
        self.assertEqual(result['lane_steps_differing'], LANES)
        self.assertEqual(result['differing_by_leaf'], {_leaf(n): LANES for n in DEFERRED})
        self.assertEqual(result['output_leaves'], len(v2e_diff.CUDA_CHANCE_COMPARED) + 1 + len(DEFERRED))
        self.assertEqual(result['output_leaves'], 22)                         # 6 compared + key advance + 15 deferred


if __name__ == '__main__':
    unittest.main()
