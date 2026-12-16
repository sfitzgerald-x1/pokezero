"""Pre-installation drift, post-installation accessor/symbol drift, and cross-pin splice proofs.

Verifies at both pinned Showdown revisions (24c80eef and f76228a1) that:
- Pre-installation mutation of any pinned core method (BattleQueue.prototype.sort,
  Battle.prototype.comparePriority, speedSort, runEvent, fieldEvent, heal, Side.prototype.removeSlotCondition)
  or any pinned move/ability/Wish definition (including .toString() spoofing) nulls the entire
  new-rule pin set without throwing at install(), and causes F1, F3, and Wish ties to refuse;
- Cross-pin splicing of definitions whose compiled bytes actually differ between 24c80eef and f76228a1
  (Battle.prototype.runEvent and pursuit.beforeTurnCallback) nulls the entire new-rule pin set and refuses;
- Post-installation accessor and symbol drift on a condition object is rejected at comparison time.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

from tests._difference_census_sites import CHECKOUTS as _PINNED_CHECKOUTS, _require_checkouts as _require_pinned_revisions

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'tests' / 'pre_install_drift_oracle.cjs'
HOOKS = ROOT / 'gpu_engine' / 'chance_hooks.cjs'
NODE = shutil.which('node') or os.environ.get('A_NODE') or 'node'


def _require_distinct_pinned_checkouts() -> tuple[Path, Path]:
    _require_pinned_revisions()
    dec = Path(os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    apr = Path(os.environ['POKEZERO_SHOWDOWN_ROOT'])
    if dec.resolve() == apr.resolve():
        raise AssertionError(
            f'POKEZERO_ENGINE_SHOWDOWN_ROOT and POKEZERO_SHOWDOWN_ROOT must resolve to distinct checkouts '
            f'(both resolved to {dec.resolve()})'
        )
    for env_name, p in (('POKEZERO_ENGINE_SHOWDOWN_ROOT', dec), ('POKEZERO_SHOWDOWN_ROOT', apr)):
        if not (p / 'dist' / 'sim' / 'battle.js').is_file():
            raise AssertionError(
                f'{env_name} ({_PINNED_CHECKOUTS[env_name][:8]}) must point to a built Showdown checkout (got {str(p)!r})'
            )
    return dec, apr


class PinnedOriginalsDriftTests(unittest.TestCase):
    def _run(self, primary: Path, other: Path):
        proc = subprocess.run(
            [NODE, str(ORACLE), str(primary), str(HOOKS), str(other)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f'drift oracle failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['cases'], 15)

    def test_december_24c80eef_pre_install_cross_pin_and_accessor_drift(self):
        dec, apr = _require_distinct_pinned_checkouts()
        self._run(dec, apr)

    def test_april_f76228a1_pre_install_cross_pin_and_accessor_drift(self):
        dec, apr = _require_distinct_pinned_checkouts()
        self._run(apr, dec)


if __name__ == '__main__':
    unittest.main()
