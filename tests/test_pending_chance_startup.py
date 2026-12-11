"""The first stock world primes the serial worker and preserves the original draws."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import os
import unittest
from unittest.mock import Mock, patch

import jax
import numpy as np

from gpu_engine import pending_chance, phase_d_protocol_world as world, transition
from gpu_engine.state import BattleState
from scripts import depthn_live_server as server


class PendingChanceStartup(unittest.TestCase):
    def setUp(self):
        masks = SimpleNamespace(set_posterior_law=3, self_moves=True)
        constructor = SimpleNamespace(rung="DN2W32", count=32, catalog=SimpleNamespace(masks=masks))
        self.search = SimpleNamespace(constructor=constructor, rung="DN2W32", device="cpu", warmup=Mock())
        self.executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.transport = SimpleNamespace(max_requests=1, executor=self.executor)
        self.rows = [object()]

    def start(self, mode, pool=None):
        with patch.dict(os.environ, {"POKEZERO_SEARCH_PENDING_CHANCE": mode}):
            return server._warm_search(self.search, self.transport, self.rows, pool, (), False)

    def test_warmed_worker_matches_all_six_original_streams(self):
        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu), patch.object(world, "HOST_WORLDS", True):
            first = BattleState(**world._host_arrays(11, None))
            second = BattleState(**world._host_arrays(23, None))._replace(replacement_count=np.array([2], np.int32))

            def stock(rows, *, on_first_world):
                self.assertIs(rows, self.rows)
                on_first_world(first)
                return {"buckets": {1: {}}}

            self.search.warmup.side_effect = stock
            self.assertEqual(self.start("jit")["pending_chance"]["ready"], "jit")

            def sample_where_prepared():
                with jax.default_device(cpu):
                    return pending_chance.sample_chance_inputs(second)

            optimized = self.executor.submit(sample_where_prepared).result()
            reference = transition.sample_chance_inputs(second)
            self.assertIs(type(optimized), pending_chance._Residual)
            self.assertIs(type(sample_where_prepared()), type(reference))
            for name in ("draws", "phazing", "secondary", "sleep_talk", "effect", "shed_skin"):
                with self.subTest(stream=name):
                    got = np.asarray(getattr(optimized, name))
                    expected = np.asarray(getattr(reference, name))
                    self.assertEqual((got.shape, got.dtype, got.tobytes()),
                                     (expected.shape, expected.dtype, expected.tobytes()))

    def test_stock_warm_and_pool_do_not_capture_a_world(self):
        self.search.warmup.return_value = {"buckets": {}}
        for mode, pool in (("", None), ("jit", object())):
            with self.subTest(mode=mode):
                self.start(mode, pool)
                self.search.warmup.assert_called_once_with(self.rows)
                self.search.warmup.reset_mock()
        self.assertIsNone(self.executor.submit(lambda: pending_chance._queue.active).result())

    def test_optional_warmup_propagates_allocation_failure(self):
        error = MemoryError("sampler allocation failed")
        with patch.object(pending_chance, "_warm_cpu", side_effect=error):
            with self.assertRaises(MemoryError) as raised:
                pending_chance.warm(self.search.constructor, "cpu", "jit", object())
        self.assertIs(raised.exception, error)
        self.assertIsNone(pending_chance._queue.active)

    def test_stock_error_propagates_once(self):
        self.search.warmup.side_effect = RuntimeError("stock warmup failed")
        with self.assertRaisesRegex(RuntimeError, "stock warmup failed"):
            self.start("jit")
        self.assertEqual(self.search.warmup.call_count, 1)
        self.assertIsNone(self.executor.submit(lambda: pending_chance._queue.active).result())

    def test_failed_optimization_calls_the_original_sampler(self):
        cpu = jax.devices("cpu")[0]
        state = SimpleNamespace(hp=np.zeros(1), keys=np.zeros((1, 2), np.uint32),
                                replacement_count=np.zeros(1, np.int32))
        with patch.object(transition, "sample_chance_inputs", side_effect=ValueError("native refusal")) as original:
            def sample():
                with jax.default_device(cpu):
                    fail = Mock(side_effect=RuntimeError("optimized program unavailable"))
                    pending_chance._queue.active = (type(state), cpu, original, fail)
                    with self.assertRaisesRegex(ValueError, "native refusal"):
                        pending_chance.sample_chance_inputs(state)
                    fail.assert_called_once()
                    self.assertIsNone(pending_chance._queue.active)
            self.executor.submit(sample).result()
            original.assert_called_once_with(state)


if __name__ == "__main__":
    unittest.main()
