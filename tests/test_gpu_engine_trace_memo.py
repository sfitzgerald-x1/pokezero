"""Trace memo (gpu_engine/trace_memo.py): programs lower to the same StableHLO text with the memo off and on.

Small programs, each lowered memo off, on and off again for CPU and for CUDA lowering:
- scan: inside a scan body and with plain calls outside it, it covers:
  - the four memoized engine helpers;
  - per-call constants (ratio's lookup table) and shared tables (a concrete array and a read-only numpy array);
  - Python-int and lambda arguments, the lambdas closing over a scalar;
  - the fallbacks: a writable numpy array, a lambda closing over an array, tracers closed over by a cond branch, and
    a memoized helper running inside another one.
- cond: every helper call is inside lax.cond branches, with rows and indices passed as cond operands. The calls
  replay; none falls back.
- loop: every helper call is inside a fori_loop with a traced trip count (a while loop), with everything it reads in
  the carry. The calls replay; none falls back.
- tracer constant: a memoized function whose trace closes over a tracer is never replayed.

Also, the small collector kernel of test_gpu_engine_v2_collector (its seams, with the fake encoder and step calling
the four helpers) is lowered through RefillCollector.compile with POKEZERO_TRACE_MEMO=0 and =1. The text must be equal,
and the kernel's helper calls must replay.
"""
from contextlib import ExitStack
import os
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import encoder_numeric as en
from gpu_engine import engine_device_observation as e
from gpu_engine import engine_device_public_hooks as h
from gpu_engine import lane_index as li
from gpu_engine import trace_memo
from gpu_engine import transition
from gpu_engine import v2_collector as v2
from gpu_engine import v5_model

B = 8
SHARED = j.arange(B * 6, dtype=j.float32).reshape(B, 6)
READ_ONLY = np.arange(B * 4, dtype=np.float32).reshape(B, 4)
READ_ONLY.setflags(write=False)
HELPERS = (li.take, li.put, li.update, en.ratio)


def name(f):
    return f'{f.__module__}.{f.__qualname__}'


def _outer(x, rows, idx):
    return li.take(x, rows, idx % 4, 1) + 1.0


outer = trace_memo.memoize(_outer)


def make_scan_step():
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
        # The branches close over rows and idx (tracers of the enclosing trace): these takes fall back.
        branch = jax.lax.cond(gate[0], lambda x: li.take(x, rows, idx % 4, 0), lambda x: li.take(x, rows, 1, idx % 3), x)
        return x, y, sums, branch, li.take(x, rows, idx % 4, 2) + li.take(x, rows, idx % 4, 2)
    return step


def make_cond_step():
    """Every helper call inside lax.cond branches, with rows and indices passed as operands."""
    def step(x, y, idx, n, d, gate):
        def branch(shift):
            def run(x, y, rows, idx, n, d, gate):
                total = 0.0
                for k in range(2):
                    total = total + li.take(x, rows, (idx + k) % 4, idx % 3) + li.take(SHARED, rows, (idx + k + shift) % 6)
                    x = li.update(x, rows, ((idx + k) % 4, 1), lambda v, g: j.where(g, v * 2.0, v), gate)
                    y = li.put(y, rows, ((idx + k + shift) % 6,), n)
                    total = total + en.ratio(n + k, d, limit=64)
                return x, y, total
            return run
        return jax.lax.cond(gate[0], branch(0), branch(1), x, y, j.arange(B), idx, n, d, gate)
    return step


def make_loop_step():
    """Every helper call inside a fori_loop with a traced trip count (a while loop), everything it reads in the carry."""
    def step(x, y, idx, n, d, gate):
        def body(i, carry):
            x, y, rows, idx, n, d, gate, total = carry
            at = (idx + i) % 4
            for k in range(2):
                total = total + li.take(x, rows, (at + k) % 4, idx % 3) + li.take(READ_ONLY, rows, at)
                x = li.update(x, rows, ((at + k) % 4, 1), lambda v, g: j.where(g, v * 0.5, v), gate)
                y = li.put(y, rows, ((idx + i + k) % 6,), n)
                total = total + en.ratio(n + i + k, d, limit=64).astype(j.float32)
            return x, y, rows, idx, n, d, gate, total
        carry = (x, y, j.arange(B), idx, n, d, gate, j.zeros(B, j.float32))
        x, y, *_, total = jax.lax.fori_loop(0, n[1] % 3 + 1, body, carry)
        return x, y, total
    return step


_HELD = []


@trace_memo.memoize
def _shifted_take(x, rows, idx):
    return li.take(x, rows, idx % 4, 0) + _HELD[-1]   # _HELD[-1]: a tracer of the enclosing trace


def make_tracer_const_step():
    def step(x, y, idx, n, d, gate):
        rows = j.arange(B)
        _HELD.append(x.sum())
        try:
            return _shifted_take(x, rows, idx) + _shifted_take(x, rows, idx + 1)
        finally:
            _HELD.pop()
    return step


ARGS = (j.zeros((B, 4, 3), j.float32), j.zeros((B, 6), j.int32), j.arange(B, dtype=j.int32),
        j.arange(B, dtype=j.int32) * 3, j.arange(B, dtype=j.int32) % 5, j.arange(B) % 2 == 0)
PROGRAMS = {'scan': make_scan_step, 'cond': make_cond_step, 'loop': make_loop_step}


def lower(make, platform, active):
    jax.clear_caches()
    session = trace_memo.Session(active=active)
    with session:
        text = jax.jit(make()).trace(*ARGS).lower(lowering_platforms=(platform,)).as_text()
    session.close()
    return text, session.stats()


def cuda_lowering_available():
    try:
        jax.jit(lambda x: x + 1).trace(j.float32(1)).lower(lowering_platforms=('cuda',))
    except Exception:   # a CPU-only jaxlib may not lower for CUDA
        return False
    return True


def _minus(v, x):
    return v - x


def collector_seams(vc):
    """test_gpu_engine_v2_collector's seams, with its fake encoder and step rewritten to call the four helpers."""
    def encode(state, view, tables, *, observer_sides, legal_action_mask):
        obs = vc.encode(state, view, tables, observer_sides=observer_sides, legal_action_mask=legal_action_mask)
        r = j.arange(len(observer_sides))
        foe = en.ratio(li.take(state.hp, r, 1, 0), li.take(state.max_hp, r, 1, 0), limit=64)
        own = en.ratio(li.take(state.hp, r, 0, 0), li.take(state.max_hp, r, 0, 0), limit=64)
        numeric = obs.numeric_features.at[:, 0, 4].set(foe.astype(j.float32)).at[:, 0, 5].set(own.astype(j.float32))
        return obs._replace(numeric_features=numeric)

    def step(state, actions, table, public, *, belief_tables):
        # vc.step, written with the helpers; the max_hp and level rewrites are identities at repeated signatures.
        b = state.done.shape[0];r = j.arange(b);active = ~state.done
        turn = state.turn + active.astype(j.int32)
        hit = j.where(active, actions[:, 0] % 3 + 1, 0)
        foe = j.maximum(li.take(state.hp, r, 1, 0) - hit, 0)
        hp = li.put(state.hp, r, (1, 0), foe)
        hp = li.update(hp, r, (0, 0), _minus, j.where(active, actions[:, 1] % 2, 0))
        max_hp = li.put(state.max_hp, r, (1, 0), li.take(state.max_hp, r, 1, 0))
        level = li.update(state.level, r, (0, 0), _minus, hit * 0)
        knocked = active & (foe <= 0);tied = active & ~knocked & (turn >= li.take(level, r, 0, 0))
        ended = knocked | tied
        after = state._replace(turn=turn, hp=hp, max_hp=max_hp, level=level, done=state.done | ended,
            winner=j.where(knocked, 0, j.where(tied, 2, state.winner)), forced_switch=j.zeros_like(state.forced_switch))
        return h.PublicStepResult(transition.StepResult(after, j.zeros(b, bool), j.zeros(b, j.int32)), public)

    stack = ExitStack()
    from gpu_engine import request_view
    for target, attribute, value in ((e, 'encode', encode), (v5_model, 'forward', vc.forward),
            (transition, 'step_with_public', step), (transition, 'action_mask', vc.action_mask),
            (request_view, 'request_mask', vc.action_mask)):
        stack.enter_context(mock.patch.object(target, attribute, value))
    return stack


class TraceMemoTests(unittest.TestCase):

    def check_identity(self, make, platform):
        plain, none = lower(make, platform, False)
        memo, stats = lower(make, platform, True)
        again, _ = lower(make, platform, False)
        self.assertEqual(none, {})
        self.assertEqual(plain, again)
        self.assertEqual(memo, plain)
        return memo, stats

    def assert_replays_only(self, stats, helpers=HELPERS):
        """Every helper replayed, and no call anywhere fell back, ran nested or was uncacheable."""
        for helper in helpers:
            self.assertGreater(stats.get(name(helper), {}).get('hits', 0), 0, name(helper))
        other = {(n, k) for n, counts in stats.items() for k in counts
                 if k.startswith(('fallback', 'uncacheable')) or k in ('nested', 'untraced')}
        self.assertEqual(other, set(), stats)

    def check_scan(self, platform):
        _, stats = self.check_identity(make_scan_step, platform)
        for helper in HELPERS:
            self.assertGreater(stats[name(helper)].get('hits', 0), 0, name(helper))
        take, update = stats[name(li.take)], stats[name(li.update)]
        self.assertGreater(take.get('fallback_writable_ndarray', 0), 0)
        self.assertGreater(take.get('fallback_foreign_tracer', 0), 0)
        self.assertGreater(take.get('nested', 0), 0)
        self.assertGreater(update.get('fallback_leaf_function', 0), 0)
        self.assertGreater(stats[name(_outer)].get('hits', 0), 0)
        self.assertFalse(any(k.startswith('uncacheable') for counts in stats.values() for k in counts), stats)

    def check_cond(self, platform):
        text, stats = self.check_identity(make_cond_step, platform)
        self.assertTrue('stablehlo.case' in text or 'stablehlo.if' in text)
        self.assert_replays_only(stats)

    def check_loop(self, platform):
        text, stats = self.check_identity(make_loop_step, platform)
        self.assertIn('stablehlo.while', text)
        self.assert_replays_only(stats)

    def test_cpu_lowering_is_byte_identical(self):
        for program in PROGRAMS:
            with self.subTest(program):
                getattr(self, f'check_{program}')('cpu')

    def test_cuda_lowering_is_byte_identical(self):
        if not cuda_lowering_available():
            self.skipTest('this jaxlib cannot lower for CUDA')
        for program in PROGRAMS:
            with self.subTest(program):
                getattr(self, f'check_{program}')('cuda')

    def test_a_closed_over_tracer_is_never_replayed(self):
        _, stats = self.check_identity(make_tracer_const_step, 'cpu')
        counts = stats[name(_shifted_take)]
        self.assertEqual(counts.get('uncacheable_const_tracer'), 1, counts)
        self.assertEqual(counts.get('fallback_const_tracer'), 1, counts)
        self.assertNotIn('hits', counts)

    def lower_collector(self, flag):
        """The small collector of test_gpu_engine_v2_collector, compiled; returns each level kernel's lowered text."""
        from tests import test_gpu_engine_v2_collector as vc
        jax.clear_caches()
        texts = []
        with mock.patch.dict(os.environ, {trace_memo.ENVIRONMENT: flag}), collector_seams(vc):
            blocks, labels, config, _ = vc.declaration((0, 1, 2, 0, 1, 1, 0, 2, 0))
            archives, groups = v2.canonical_groups(vc.ARCHIVES[0], vc.ARCHIVES[1:])
            roster = v2.roster_from_blocks(blocks, archives=archives, groups=groups)
            collector = v2.RefillCollector(NS(struggle=j.array(2, j.int32)), NS(belief=None), config, labels, roster,
                lanes=5, max_requests=vc.MAX_REQUESTS, chunk_steps=vc.CHUNK, rows_per_game=8,
                layout_counts=v2.expected_counts(groups, 9, 0.5), shrink_factor=2, min_lanes=1)
            kernel = collector.kernel

            def recording(level):
                jitted = kernel(level)

                def lower(*args, **kwargs):
                    lowered = jitted.lower(*args, **kwargs)
                    texts.append(lowered.as_text())
                    return lowered
                return NS(lower=lower)
            collector.kernel = recording
            collector.compile(vc.params_for(archives))
        self.assertEqual(len(texts), len(collector.levels))
        return texts, collector.trace_memo_stats

    def test_small_collector_kernel_lowers_identically(self):
        memo, stats = self.lower_collector('1')
        plain, off = self.lower_collector('0')
        self.assertTrue(stats['active'])
        self.assertEqual(off, dict(active=False, helpers={}))
        self.assertEqual(len(plain), len(memo))
        self.assertTrue(plain)
        for level, (a, b) in enumerate(zip(plain, memo)):
            self.assertTrue(a == b, f'level {level}: the kernel text differs with the memo on')
        self.assert_replays_only(stats['helpers'])

    def test_kill_switch_and_scope(self):
        with mock.patch.dict(os.environ, {trace_memo.ENVIRONMENT: '0'}):
            session = trace_memo.Session()
            self.assertFalse(session.active)
            with session:
                jax.jit(make_scan_step()).trace(*ARGS).lower()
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
        self.assertEqual(session.stats()[name(li.take)], {'untraced': 1})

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
