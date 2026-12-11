"""Verify the serial owner-readout routing without initializing a device runtime."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gpu_engine
from gpu_engine import search_readout


class SearchReadoutTests(unittest.TestCase):
    def setUp(self):
        self.constructor = object()
        self.native = Mock(return_value="stock")
        public = SimpleNamespace(readout=self.native)
        self.enterContext(patch.object(gpu_engine, "engine_device_trackers", public, create=True))
        self.enterContext(patch.object(search_readout, "eligible", return_value=True))
        self.addCleanup(search_readout.bind, self.constructor, None)

    def test_stock_capture_and_worker_binding(self):
        saved = []
        with search_readout.capture(self.constructor, saved.append):
            with search_readout.route(self.constructor, [{}], "cpu", True):
                self.assertEqual(search_readout.selected(self.native)("tracker", "owner"), "stock")
        self.assertEqual(saved, [("tracker", "owner")])
        self.assertIs(search_readout.selected(self.native), self.native)

        fast = Mock(return_value="warm")
        def dispatch(constructor, requests, device="cpu", peer=True):
            with search_readout.route(constructor, requests, device, peer):
                return search_readout.selected(self.native)

        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(search_readout.bind, self.constructor, fast).result()
            self.assertIs(worker.submit(dispatch, self.constructor, [{}]).result(), fast)
            self.assertIs(dispatch(self.constructor, [{}]), self.native)
            for args in ((object(), [{}]), (self.constructor, [{}, {}]),
                         (self.constructor, [{}], "gpu"), (self.constructor, [{}], "cpu", False)):
                with self.subTest(args=args):
                    self.assertIs(worker.submit(dispatch, *args).result(), self.native)

    def test_unsupported_or_failed_dispatch_uses_original_and_preserves_its_exception(self):
        reader = object.__new__(search_readout.WarmReadout)
        config = SimpleNamespace(jax_default_device="cpu", jax_disable_jit=False, jax_enable_x64=False)
        reader.jax = SimpleNamespace(config=config)
        reader.cpu, reader.spec = "cpu", ("registered",)
        reader.fast = reader.fallback = 0
        reader.native = Mock(side_effect=ValueError("native failure"))
        reader.program = Mock(side_effect=RuntimeError("unavailable"))
        with patch.object(search_readout, "signature", return_value=reader.spec):
            with self.assertRaisesRegex(ValueError, "native failure"):
                reader("tracker", "owner")
        self.assertEqual(reader.fallback, 1)
        reader.program.assert_called_once_with("tracker", "owner")
        reader.native.assert_called_once_with("tracker", "owner")
