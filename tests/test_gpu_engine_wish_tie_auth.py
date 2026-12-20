"""Unit proofs for INERT_WISH_TIE pinned-original authentication at both pinned Showdown revisions.

Covers:
- Positive Wish residual tie (duration 2->1 countdown and duration 1->0 expiry healing) across
  both forced residual orders (state, HP, faints, PP, and turn-3 continuation identical) and
  authenticated INERT_WISH_TIE audit with zero UNRESOLVED at both December 24c80eef and April f76228a1;
- Negatives reaching a real Residual speedSort tie: simultaneously mutated wish.onEnd, mutated
  Side.prototype.removeSlotCondition, mutated Battle.prototype.heal, non-finite handler speeds,
  wrong battle.dex, and fainted recipient — all refused with SPIKE_UNRESOLVED:TIE_ORDER;
- Cited chance_hooks.cjs entry-tie branch (resolved by content from its fromDrag line) unchanged.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'tests' / 'wish_tie_oracle.cjs'
HOOKS = ROOT / 'gpu_engine' / 'chance_hooks.cjs'
NODE = shutil.which('node') or os.environ.get('A_NODE') or 'node'


from tests._difference_census_sites import CHECKOUTS as _PINNED_CHECKOUTS, _require_checkouts as _require_pinned_revisions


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


def _require_checkout(env_name: str) -> Path:
    dec, apr = _require_distinct_pinned_checkouts()
    if env_name == 'POKEZERO_ENGINE_SHOWDOWN_ROOT':
        return dec
    if env_name == 'POKEZERO_SHOWDOWN_ROOT':
        return apr
    raise AssertionError(f'unknown Showdown checkout env var: {env_name!r}')


class WishTieAuthTests(unittest.TestCase):
    def _run_oracle(self, env_name: str):
        sd_root = _require_checkout(env_name)
        proc = subprocess.run(
            [NODE, str(ORACLE), str(sd_root), str(HOOKS)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f'{env_name} oracle failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['negatives'], 6)

    def test_december_24c80eef_wish_tie_positive_and_negatives(self):
        self._run_oracle('POKEZERO_ENGINE_SHOWDOWN_ROOT')

    def test_april_f76228a1_wish_tie_positive_and_negatives(self):
        self._run_oracle('POKEZERO_SHOWDOWN_ROOT')

    def test_cited_chance_hooks_entry_tie_branch_unchanged(self):
        # The branch is resolved from chance_hooks.cjs by content (it was hard-coded as :473-485, stale since
        # the branch moved): the unique fromDrag line, then the four constructs at their fixed offsets from it.
        lines = HOOKS.read_text().splitlines()
        at = [i for i, line in enumerate(lines) if 'if(fromDrag){' in line]
        self.assertEqual(len(at), 1, at)
        i = at[0]
        self.assertIn("take(c,'drag_entry_tie',0,", lines[i + 1])
        self.assertIn("take(c,'entry_tie',0,", lines[i + 8])
        self.assertIn("take(c,'entry_tie',1,c.entry_ties[0])", lines[i + 10])
        self.assertIn("unknown('ENTRY_TIE_OVERFLOW'", lines[i + 12])


if __name__ == '__main__':
    unittest.main()
