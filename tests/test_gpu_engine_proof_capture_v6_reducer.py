"""The written proof capture (gpu_engine/proof_capture.py) checked by the v6 reader-parity reducer itself.

Moved verbatim from tests/test_gpu_engine_proof_capture.py: the helpers _reducer and _reducer_script, and the three
WrittenCaptureTests methods that need them, with their skip conditions. They need pokezero.v6_reader_parity and
scripts/v6_reader_parity.py, which exist only on the v6 branch, so on main they skip by design. This module is a
manual nightly exclusion (tests/gpu_component_nightly_exclusions.json; the reason is in tests/guard_crosswalk.json):
the strict light tier never selects it. The other WrittenCaptureTests methods, and the authored stand-ins used here
(World, EchoReader, DeviceEchoReader, run_recorded), stay in tests/test_gpu_engine_proof_capture.py.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_proof_capture_v6_reducer
"""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_engine import proof_capture as pc
from test_gpu_engine_proof_capture import (CONTRACT, ROOT, World, EchoReader, DeviceEchoReader, echo_readers,
                                           run_recorded, _zeros_view)


def _reducer():
    try:
        return importlib.import_module('pokezero.v6_reader_parity')
    except ImportError:
        return None


def _reducer_script():
    path = ROOT / 'scripts/v6_reader_parity.py'
    if _reducer() is None or not path.is_file():return None
    spec = importlib.util.spec_from_file_location('v6_reader_parity_script_for_proof_capture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WrittenCaptureTests(unittest.TestCase):
    @unittest.skipIf(_reducer() is None, 'pokezero.v6_reader_parity is not on this branch (v6 worktree)')
    def test_constants_match_the_reducer(self):
        parity = _reducer()
        self.assertEqual(pc.CAPTURE_SCHEMA, parity.CAPTURE_SCHEMA)
        self.assertEqual(pc.READERS, parity.READERS)
        self.assertEqual(pc.ORACLE, parity.ORACLE)
        self.assertEqual(pc.LANE_KINDS, parity.LANE_KINDS)
        self.assertEqual(pc.COMPARISON_KEY_FIELDS, parity.COMPARISON_KEY_FIELDS)
        self.assertEqual({k: (tuple(s), d) for k, (s, d) in pc.FIELDS.items()},
                         {k: (tuple(s), d) for k, (s, d) in parity.FIELDS.items()})
        meta = dict(contract_version=CONTRACT, owner_side=1, own_request_sha256='a' * 64,
                    owning_prefix_sha256='b' * 64, table_selection_sha256='c' * 64)
        self.assertEqual(parity.comparison_key(meta),
                         pc.comparison_key(contract_version=CONTRACT, observer_side=1, own_request_sha256='a' * 64,
                                           owning_prefix_sha256='b' * 64, table_selection_sha256='c' * 64))

    @unittest.skipIf(_reducer_script() is None, 'scripts/v6_reader_parity.py is not on this branch (v6 worktree)')
    def test_reducer_reads_the_capture_and_refuses_a_foreign_input(self):
        script = _reducer_script()
        rec, _ = run_recorded(World(lanes=2, steps=2))
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            report = script.reduce_capture(Path(folder) / 'capture.json', out['capture_sha256'])
        self.assertEqual(report['counts']['compared'], len(rec.views))
        self.assertEqual(report['refusals'], [])
        self.assertEqual(report['mismatches'], [])
        # negative control: one reader fed other lines is refused by the reducer for its input key
        rec, _ = run_recorded(World(lanes=2, steps=2),
                              readers=echo_readers(wire_fold=EchoReader('wire_fold', drop_first=True)))
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            report = script.reduce_capture(Path(folder) / 'capture.json', out['capture_sha256'])
        self.assertEqual(report['counts'].get('compared', 0), 0)
        self.assertTrue(any(r['source'] == 'wire_fold' and r['reason'].startswith('READER_INPUT_KEY')
                            for r in report['refusals']))
        self.assertFalse(report['passed'])

    @unittest.skipIf(_reducer_script() is None, 'scripts/v6_reader_parity.py is not on this branch (v6 worktree)')
    def test_three_readers_agreeing_on_a_wrong_value_do_not_pass(self):
        """Negative control: all three readers share one wrong cell; the oracle asserts it; the reducer fails it."""
        def wrong(packet):
            view = _zeros_view(packet)
            view['token_type_ids'][0] = 5
            return view
        readers = {name: EchoReader(name, fields=wrong) for name in pc.READERS}
        readers['training_device'] = DeviceEchoReader(fields=wrong)
        script = _reducer_script()
        rec, _ = run_recorded(World(lanes=2, steps=1), readers=readers)
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            report = script.reduce_capture(Path(folder) / 'capture.json', out['capture_sha256'])
        self.assertFalse(report['passed'])
        self.assertTrue(any(m['right'] == 'oracle' and m['field'] == 'token_type_ids' for m in report['mismatches']))


if __name__ == '__main__':
    unittest.main()
