"""Kernel witnesses for the four switch-in mechanics probes.

Each test wraps an existing directed probe scenario under
``gpu_engine/pin_gate_scenarios/``, pins the scenario file's sha256 digest
(failing closed if the file changes), steps the GPU engine alongside the
target Showdown simulator on the same semantic chance tape, and asserts
against the scenario's stored expectation and simulator-side trigger
evidence without re-deriving expectations or comparing registry strings.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
import unittest

try:
    from tests._showdown_root import engine_showdown_root
except ImportError:
    from _showdown_root import engine_showdown_root

from gpu_engine import effect_probe as probe
from gpu_engine import pin_gate
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.local_showdown import checkout_simulator_revision

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')

# (scenario path relative to repo root, pinned sha256, simulator-side trigger id)
PROBES: dict[str, tuple[str, str, str]] = {
    'white_herb_entry_drop': (
        'gpu_engine/pin_gate_scenarios/pin_whiteherb_intimidate_switch.json',
        '98791d92d2d27604c1ea4f26e02ce11ed7f73f1d08dfe85d0d1b45fa2a0883dc',
        'white_herb_intimidate',
    ),
    'simultaneous_weather': (
        'gpu_engine/pin_gate_scenarios/pin_weather_df_drizzle_vs_drought.json',
        '63e280d5d252889af4a6f7b1ece05f5c99d4330eee4731ae3e91e0f9d43e92af',
        'simultaneous_weather_switch_in',
    ),
    'forecast_with_suppressor': (
        'gpu_engine/pin_gate_scenarios/pin_forecast_df_cloudnine_rain.json',
        '090b159bba80d8ace14e514308b20a3933714cd57b8ffc2a32996eda660019ae',
        'forecast_vs_air_lock_double_faint',
    ),
    'tied_switch_in_sorts': (
        'gpu_engine/pin_gate_scenarios/pin_eqspeed_df_weather.json',
        '626e27fdf412a679e4332de0aefe5fd2f85de985b92c818ac975e22fd7cffd0b',
        'equal_speed_switch_in',
    ),
}


def load_pinned_probe(relpath: str, expected_sha256: str, *, root: Path = ROOT) -> dict:
    """Verify the probe file's sha256 digest before loading the scenario."""
    path = root / relpath
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise AssertionError(
            f'{relpath}: probe sha256 {digest} differs from pinned {expected_sha256}'
        )
    return probe.load_scenario(path)


class ProbePinGuardTests(unittest.TestCase):
    """The sha256 pin matches the committed probes and refuses any edit."""

    def test_pinned_probes_match_recorded_digests(self):
        for name, (relpath, expected_sha256, expected_cause) in PROBES.items():
            with self.subTest(probe=name):
                scenario = load_pinned_probe(relpath, expected_sha256)
                self.assertEqual(scenario.get('pin_cause'), expected_cause)

    def test_probe_digest_mismatch_is_refused(self):
        relpath, expected_sha256, _ = PROBES['white_herb_entry_drop']
        with tempfile.TemporaryDirectory(prefix='kernel-witness-pin-') as tmp:
            copy_path = Path(tmp) / relpath
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            copy_path.write_bytes((ROOT / relpath).read_bytes() + b'\n')
            with self.assertRaisesRegex(AssertionError, 'probe sha256'):
                load_pinned_probe(relpath, expected_sha256, root=Path(tmp))


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class SwitchInKernelWitnessTests(unittest.TestCase):
    """Thin wrappers executing the four switch-in directed probes against the engine step."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import team_pool

        if not NODE:
            raise AssertionError('node executable is required to run directed probes')
        root = engine_showdown_root()
        observed = checkout_simulator_revision(root)
        if observed != ENGINE_MECHANICS_REVISION:
            raise AssertionError(
                f'engine Showdown checkout at {root} is {observed!r}, '
                f'expected {ENGINE_MECHANICS_REVISION!r}'
            )
        cls._tmp = tempfile.TemporaryDirectory(prefix='switch-in-kernel-witness-')
        cls.addClassCleanup(cls._tmp.cleanup)
        pool_path = Path(cls._tmp.name) / 'pool.npz'
        team_pool.generate(
            pool_path,
            teams=2,
            seed_start=650000000,
            node=NODE,
            showdown_root=root,
            source_commit_label=ENGINE_MECHANICS_REVISION,
        )
        cls.metadata, _ = probe.load_pool(pool_path, None)
        lanes = max(
            len(probe.enumerate_cases(load_pinned_probe(relpath, expected_sha256)))
            for relpath, expected_sha256, _ in PROBES.values()
        )
        cls.engine = probe.Engine(cls.metadata, lanes=lanes)
        cls.showdown = probe.Showdown(NODE, str(root))
        cls.addClassCleanup(cls.showdown.close)

    def _assert_probe(self, rule_name: str) -> None:
        relpath, expected_sha256, expected_cause = PROBES[rule_name]
        scenario = load_pinned_probe(relpath, expected_sha256)
        self.assertEqual(scenario.get('pin_cause'), expected_cause)

        expected_cases = len(probe.enumerate_cases(scenario))
        result = probe.run_scenario(scenario, self.engine, self.showdown, self.metadata)

        self.assertTrue(
            result['expectation_met'],
            f"{relpath}: {result['expectation_detail']} (status_counts={result['status_counts']})",
        )
        self.assertEqual(result['cases'], expected_cases)
        self.assertEqual(result['status_counts'], {'EXACT': expected_cases})

        seen_tie_orders: set[int] = set()
        for record in result['results']:
            self.assertEqual(record['status'], 'EXACT', record)
            self.assertEqual(record['initial_diffs'], [], record)
            for step in record['steps']:
                self.assertEqual(step['diffs'], [], step)
            if expected_cause == 'equal_speed_switch_in':
                for step in record['steps']:
                    for role, _side, raw in step.get('coupled') or ():
                        if role in pin_gate.EQUAL_SPEED_STEP_ROLES and raw in (0, 1):
                            seen_tie_orders.add(raw)
            else:
                triggers = pin_gate.detect_directed_case_triggers(record)
                self.assertGreaterEqual(
                    triggers[expected_cause],
                    1,
                    f"{relpath} case {record['case_id']}: {expected_cause} did not fire ({triggers})",
                )
        if expected_cause == 'equal_speed_switch_in':
            self.assertEqual(
                seen_tie_orders,
                {0, 1},
                f'{relpath}: expected both equal-speed switch-in tie orders, saw {sorted(seen_tie_orders)}',
            )

    def test_white_herb_entry_drop(self):
        self._assert_probe('white_herb_entry_drop')

    def test_simultaneous_weather(self):
        self._assert_probe('simultaneous_weather')

    def test_forecast_with_suppressor(self):
        self._assert_probe('forecast_with_suppressor')

    def test_tied_switch_in_sorts(self):
        self._assert_probe('tied_switch_in_sorts')


if __name__ == '__main__':
    unittest.main()
