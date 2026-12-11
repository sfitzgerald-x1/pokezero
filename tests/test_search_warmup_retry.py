"""Capture the first world and owner readout across stock singleton warmup attempts."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gpu_engine import depthn_live_search as live, phase_d_protocol_world as world, search_readout


class SearchWarmupRetry(unittest.TestCase):
    def warm_buckets(self, samples_by_root, buckets=(1,)):
        active = {}
        calls = []
        worlds, readouts = [], []

        @contextmanager
        def capture(kind, receive):
            active[kind] = receive
            try:
                yield
            finally:
                del active[kind]

        def batch(requests, *, bucket):
            calls.append((bucket, set(active)))
            rows = []
            for request in requests:
                root = request["root"]
                for i, kind in enumerate(samples_by_root[root]):
                    if kind in active:
                        active[kind]((root, i))
                priced = root == len(samples_by_root) - 1
                rows.append(dict(bucket=bucket if priced else None, status="COMPLETE" if priced else "REFUSED",
                                 cause=None if priced else "constructor_refused", refusal=None if priced else "refused",
                                 timings=dict(build_seconds=0, price_seconds=0, reduce_seconds=0)))
            return rows

        search = SimpleNamespace(buckets=buckets, rung="DN2W32", constructor=object(), _batch=batch,
                                 reset_sessions=lambda: None, missing_programs=lambda b: [],
                                 pricers={b: SimpleNamespace(compiles=[]) for b in buckets})
        with patch.object(world, "capture_first_world", lambda receive: capture("world", receive)), \
             patch.object(search_readout, "capture", lambda con, receive: capture("readout", receive)):
            live.DepthNLiveSearch._warm_buckets(search, [dict(root=i) for i in range(len(samples_by_root))],
                                                on_first_world=worlds.append, on_first_readout=readouts.append)
        self.assertEqual(active, {})
        return {"world": worlds, "readout": readouts}, calls

    def test_refused_singletons_retry_each_capture_until_its_first_sample(self):
        for first, second in (("world", "readout"), ("readout", "world")):
            with self.subTest(first=first):
                # An address refusal, then a root that reaches just one hook before refusing.
                saved, calls = self.warm_buckets([(), (first, first), (first, second, second)])
                self.assertEqual(saved, {first: [(1, 0)], second: [(2, 1)]})
                self.assertEqual(calls, [(1, {first, second}), (1, {first, second}), (1, {second}), (1, set())])

    def test_pending_capture_skips_warm_repeat_and_wider_bucket(self):
        saved, calls = self.warm_buckets([("world",)], buckets=(1, 2))
        self.assertEqual(saved, {"world": [(0, 0)], "readout": []})
        self.assertEqual(calls, [(1, {"world", "readout"}), (1, set()), (2, set()), (2, set())])
