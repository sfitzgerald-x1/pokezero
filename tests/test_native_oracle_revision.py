"""The crate's native correspondence oracle checks only a battle at its own revision (pokezero.search_world).

ordinary_law's conditioned step and conditioned_future's resume run the crate's oracle, which implements the
champion's rules. Under the engine's revision (the successor on this tree) they refuse by name
(REFUSE_NATIVE_ORACLE_REVISION) before the crate is used; under the champion's they run exactly as before.
"""
from __future__ import annotations

from pathlib import Path
import types
import unittest
from unittest.mock import patch

from pokezero import replay_rules as rr
from pokezero import search_world as sw
from test_search_world_refusal import findings

ROOT = Path(__file__).resolve().parents[1]
APRIL, DECEMBER = rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION


class NativeOracleTests(unittest.TestCase):
    """ordinary_law and conditioned_future: the crate's oracle checks only the champion's battle."""

    def fake(self):
        calls = []
        module = types.SimpleNamespace(conditioned_step_requirements=lambda raw, actions: calls.append((raw, actions)) or
            '{"version": 1, "schema": "pokezero.native-step-consumers", "requirements": []}')
        return module, calls

    def test_the_engine_revision_refuses_by_name(self):
        from gpu_engine import ordinary_law
        module, calls = self.fake()
        with patch.object(ordinary_law, 'import_module', lambda name: module):
            with self.assertRaises(sw.NativeOracleRevisionRefused) as caught:
                ordinary_law._native_requirements(types.SimpleNamespace(raw_native='state'), [])
        self.assertEqual(caught.exception.code, 'REFUSE_NATIVE_ORACLE_REVISION')
        self.assertEqual(calls, [])
        self.assertEqual(rr.engine_rules().revision, DECEMBER)

    def test_april_engine_oracle_path_is_unchanged(self):
        from gpu_engine import ordinary_law
        module, calls = self.fake()
        with patch.object(ordinary_law, 'import_module', lambda name: module):
            self.assertEqual(ordinary_law._native_requirements(types.SimpleNamespace(raw_native='state'), [{'a': 1}],
                                                               rules=rr.described_rules(APRIL)), [])
        self.assertEqual(calls, [('state', '[{"a": 1}]')])

    def test_conditioned_future_refuses_before_the_module(self):
        from gpu_engine import conditioned_future as cf
        source = (ROOT / 'gpu_engine/conditioned_future.py').read_text()
        for where in ('conditioned_future.suspended_input_from_jax', 'conditioned_future.native_successors'):
            self.assertIn(f"require_native_oracle_revision('{where}'", source)
        # Each call precedes its module use in the same function (ScanTests checks every site that way).
        self.assertEqual(findings([('gpu_engine/conditioned_future.py', source)])[0], [])


if __name__ == '__main__':
    unittest.main()
