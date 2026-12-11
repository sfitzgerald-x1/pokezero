"""Trace memo (gpu_engine/trace_memo.py): a program lowers to the same StableHLO text with the memo off and on.

The small program covers the following, inside a scan body and with plain calls outside it:
- the four memoized engine helpers;
- per-call constants (ratio's lookup table) and shared tables (a concrete array and a read-only numpy array);
- Python-int and lambda arguments, the lambdas closing over a scalar;
- the fallbacks: a writable numpy array, a lambda closing over an array, tracers closed over by a cond branch, and a
  memoized helper running inside another one.
"""
import os
import unittest
from unittest import mock

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import encoder_numeric as en
from gpu_engine import lane_index as li
from gpu_engine import trace_memo

B = 8
SHARED = j.arange(B * 6, dtype=j.float32).reshape(B, 6)
READ_ONLY = np.arange(B * 4, dtype=np.float32).reshape(B, 4)
READ_ONLY.setflags(write=False)


def _outer(x, rows, idx):
    return li.take(x, rows, idx % 4, 1) + 1.0


outer = trace_memo.memoize(_outer)


def make_step():
    """A fresh function per lowering, so no jit cache can skip the trace."""
    def step(x, y, idx, n, d, gate):
        def body(carry, _):
            x, y, idx, n, d, gate = carry
            rows = j.arange(B)
            scale = 0.5
            total = 0.0
            for k in range(3):   # repeated call sites: the memo's hits
                total = total + li.take(x, rows, idx % 4, 1) + li.take(x, rows, (idx + k) % 4, idx % 3)
                total = total + li.take(SHARED, rows, (idx + k) % 6) + li.take(READ_ONLY, rows, idx % 4)
                x = li.update(x, rows, ((idx + k) % 4, 2), lambda v, g: j.where(g, v * 2.0, v), gate)
                x = li.update(x, rows, (idx % 4, k % 3), lambda v: v * scale)
                y = li.put(y, rows, ((idx + k) % 6,), 7)
                y = li.put(y, rows, (idx % 6,), n)
                total = total + en.ratio(n + k, d, limit=64) + en.ratio(n, d + k, limit=64, pair=True).sum(-1)
            offset = j.ones(3, j.float32)
            x = li.update(x, rows, (idx % 4,), lambda v: v + offset)      # closes over an array: fallback
            total = total + li.take(np.ones((B, 4), np.float32), rows, idx % 4)   # writable numpy: fallback
            total = total + outer(x, rows, idx) + outer(x, rows, idx + 1)  # nested take: runs plain
            return (x, y, idx + 1, n + 1, d, ~gate), total.sum()
        (x, y, idx, n, d, gate), sums = jax.lax.scan(body, (x, y, idx, n, d, gate), None, length=3)
        rows = j.arange(B)
        branch = jax.lax.cond(gate[0], lambda x: li.take(x, rows, idx % 4, 0), lambda x: li.take(x, rows, 1, idx % 3), x)
        return x, y, sums, branch, li.take(x, rows, idx % 4, 2) + li.take(x, rows, idx % 4, 2)
    return step


ARGS = (j.zeros((B, 4, 3), j.float32), j.zeros((B, 6), j.int32), j.arange(B, dtype=j.int32),
        j.arange(B, dtype=j.int32) * 3, j.arange(B, dtype=j.int32) % 5, j.arange(B) % 2 == 0)


def lower(platform, active):
    session = trace_memo.Session(active=active)
    with session:
        text = jax.jit(make_step()).trace(*ARGS).lower(lowering_platforms=(platform,)).as_text()
    session.close()
    return text, session.stats()


def cuda_lowering_available():
    try:
        jax.jit(lambda x: x + 1).trace(j.float32(1)).lower(lowering_platforms=('cuda',))
    except Exception:   # a CPU-only jaxlib may not lower for CUDA
        return False
    return True


class TraceMemoTests(unittest.TestCase):

    def check_identity(self, platform):
        plain, none = lower(platform, False)
        memo, stats = lower(platform, True)
        again, _ = lower(platform, False)
        self.assertEqual(none, {})
        self.assertEqual(plain, again)
        self.assertEqual(memo, plain)
        name = lambda f: f'{f.__module__}.{f.__qualname__}'
        for helper in (li.take, li.put, li.update, en.ratio):
            self.assertGreater(stats[name(helper)].get('hits', 0), 0, name(helper))
        take, update = stats[name(li.take)], stats[name(li.update)]
        self.assertGreater(take.get('fallback_writable_ndarray', 0), 0)
        self.assertGreater(take.get('fallback_foreign_tracer', 0), 0)
        self.assertGreater(take.get('nested', 0), 0)
        self.assertGreater(update.get('fallback_leaf_function', 0), 0)
        self.assertGreater(stats[name(_outer)].get('hits', 0), 0)
        self.assertFalse(any(k.startswith('uncacheable') for counts in stats.values() for k in counts), stats)

    def test_cpu_lowering_is_byte_identical(self):
        self.check_identity('cpu')

    def test_cuda_lowering_is_byte_identical(self):
        if not cuda_lowering_available():
            self.skipTest('this jaxlib cannot lower for CUDA')
        self.check_identity('cuda')

    def test_kill_switch_and_scope(self):
        with mock.patch.dict(os.environ, {trace_memo.ENVIRONMENT: '0'}):
            session = trace_memo.Session()
            self.assertFalse(session.active)
            with session:
                jax.jit(make_step()).trace(*ARGS).lower()
            self.assertEqual(session.stats(), {})
        with mock.patch.dict(os.environ, {trace_memo.ENVIRONMENT: '1'}):
            self.assertTrue(trace_memo.Session().active)
        # Outside a session, and for concrete (eager) calls inside one, the helpers run directly.
        x = j.arange(B * 4, dtype=j.float32).reshape(B, 4)
        direct = li.take(x, j.arange(B), j.arange(B) % 4)
        session = trace_memo.Session(active=True)
        with session:
            eager = li.take(x, j.arange(B), j.arange(B) % 4)
        np.testing.assert_array_equal(np.asarray(direct), np.asarray(eager))
        self.assertEqual(session.stats()[f'{li.take.__module__}.{li.take.__qualname__}'], {'untraced': 1})

    def test_unverified_jax_refuses(self):
        with mock.patch.object(trace_memo, 'VERIFIED_JAX', '0.0.0'):
            with self.assertRaisesRegex(RuntimeError, 'identity check'):
                with trace_memo.Session(active=True):
                    pass
            with mock.patch.dict(os.environ, {trace_memo.ENVIRONMENT: '0'}):
                with trace_memo.Session():   # the kill switch skips the check
                    pass

    def test_installed_jax_is_the_verified_one(self):
        # A JAX upgrade fails here (and in RefillCollector.compile): re-run the lowering identity check of every arm
        # (memo off vs on, sha256 of the StableHLO text) before raising VERIFIED_JAX.
        self.assertEqual(trace_memo.installed_versions(), (trace_memo.VERIFIED_JAX, trace_memo.VERIFIED_JAX))


if __name__ == '__main__':
    unittest.main()
