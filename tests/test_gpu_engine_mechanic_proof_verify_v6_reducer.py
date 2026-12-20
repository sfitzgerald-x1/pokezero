"""The proof-lane verifier's reader-input-key constants against the v6 reader-parity reducer's source.

ReaderInputKeyTests.test_reducer_source_agrees, moved verbatim from tests/test_gpu_engine_mechanic_proof_verify.py
(ReaderInputKeyTests). It parses src/pokezero/v6_reader_parity.py with ast (never imports it), and that file exists
only on the v6 branch, so on main it skips by design. This module is a manual nightly exclusion
(tests/gpu_component_nightly_exclusions.json; the reason is in tests/guard_crosswalk.json): the strict light tier never
selects it. The other ReaderInputKeyTests methods stay in tests/test_gpu_engine_mechanic_proof_verify.py. This class
needs none of that module's record fixture (_Tree), so it is a plain TestCase.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_mechanic_proof_verify_v6_reducer
"""
from __future__ import annotations

import ast
import unittest

from gpu_engine import mechanic_proof_verify as mpv


class ReaderInputKeyTests(unittest.TestCase):
    def test_reducer_source_agrees(self):
        path = mpv.REPO_ROOT / 'src/pokezero/v6_reader_parity.py'
        if not path.exists():
            self.skipTest('src/pokezero/v6_reader_parity.py is not in this tree')
        source = path.read_text(encoding='utf-8')
        found = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ('COMPARISON_KEY_FIELDS', 'SCHEMA', 'READERS'):
                    found[node.targets[0].id] = ast.literal_eval(node.value)
        self.assertEqual(found['COMPARISON_KEY_FIELDS'], mpv.COMPARISON_KEY_FIELDS)
        self.assertEqual(found['SCHEMA'], mpv.REDUCER_SCHEMA)
        self.assertEqual(found['READERS'], mpv.READERS)


if __name__ == '__main__':
    unittest.main()
