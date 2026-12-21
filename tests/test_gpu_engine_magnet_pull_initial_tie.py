"""Unit and directed proofs for F3 (mirror Magnet Pull ties at initialization and turn phase).

Covers both pinned Showdown revisions (December 24c80eef and April f76228a1):
- Mirror Magnet Pull leads (Nosepass/Nosepass non-Steel, Magneton/Magneton Steel, Nosepass/Magneton
  mixed Steel/non-Steel) and a genuine completed Trace-copy case (Porygon2 Trace -> Magnet Pull vs
  Magneton at equal speed), across both initial_tie lead-order coins and both forced handler orders;
- Compares trapped/maybeTrapped flags, active requests, legal move/switch masks, public lines, and
  turn-1 continuation to the next boundary;
- Verifies 4 authenticated INERT_MAGNET_PULL_TIE (phase='initial') events per mirror battle start,
  zero INITIAL_RANDOM / zero UNRESOLVED, and intact COUPLED_INITIAL initial_tie lead ordering;
- Mixed-ability negatives reaching a genuine tied sort (Shadow Tag vs Magnet Pull, Arena Trap vs
  Magnet Pull) plus synthetic guard negatives (stale abilityState, wrong effectType, wrong current
  ability, simultaneous dex+handler mutation, NaN speeds, same-side, 3-handler, missing init packet);
- Directed engine-vs-simulator effect_probe proofs (EXACT) at both pins.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gpu_engine import effect_probe as ep

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'tests' / 'magnet_pull_initial_tie_oracle.cjs'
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


def _filler():
    return [
        {'species': 'Blissey', 'level': 80, 'nature': 'Hardy', 'ability': 'Serene Grace', 'item': '',
         'moves': ['splash', 'softboiled', 'protect', 'seismictoss']},
        {'species': 'Skarmory', 'level': 80, 'nature': 'Hardy', 'ability': 'Keen Eye', 'item': '',
         'moves': ['splash', 'protect', 'spikes', 'drillpeck']},
        {'species': 'Swampert', 'level': 80, 'nature': 'Hardy', 'ability': 'Torrent', 'item': '',
         'moves': ['splash', 'protect', 'surf', 'earthquake']},
        {'species': 'Starmie', 'level': 80, 'nature': 'Hardy', 'ability': 'Illuminate', 'item': '',
         'moves': ['splash', 'surf', 'recover', 'protect']},
        {'species': 'Snorlax', 'level': 80, 'nature': 'Hardy', 'ability': 'Thick Fat', 'item': '',
         'moves': ['splash', 'rest', 'protect', 'bodyslam']},
    ]


def _make_init_scenario(name: str, m1: dict, m2: dict) -> dict:
    return {
        'schema': 'pokezero.effect_probe.scenario.v1',
        'move': name,
        'format': 'gen3customgame',
        'seed': [11, 22, 33, 44],
        'teams': [[m1, *_filler()], [m2, *_filler()]],
        'script': [['move 1', 'move 1']],
        'axes': [{'name': 'init_tie', 'field': 'initial_tie', 'values': [0, 1]}],
        'expect': {'exact': True},
    }


class MagnetPullInitialTieUnitTests(unittest.TestCase):
    """Node oracle tests at both pinned Showdown revisions."""

    def _run_oracle(self, env_name: str):
        sd_root = _require_checkout(env_name)
        proc = subprocess.run(
            [NODE, str(ORACLE), str(sd_root), str(HOOKS)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f'{env_name} oracle failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['positive_cases'], 4)
        self.assertEqual(payload['mixed_negatives'], 2)
        self.assertGreaterEqual(payload['guard_negatives'], 15)

    def test_december_24c80eef_oracle_magnet_pull_init_and_negatives(self):
        self._run_oracle('POKEZERO_ENGINE_SHOWDOWN_ROOT')

    def test_april_f76228a1_oracle_magnet_pull_init_and_negatives(self):
        self._run_oracle('POKEZERO_SHOWDOWN_ROOT')

    def test_cited_chance_hooks_entry_tie_branch_still_intact(self):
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


class MagnetPullInitialTieDirectedEngineTests(unittest.TestCase):
    """Engine-vs-simulator directed probes for mirror Magnet Pull leads at both pins."""

    @classmethod
    def setUpClass(cls):
        cls.dec_root = _require_checkout('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        cls.apr_root = _require_checkout('POKEZERO_SHOWDOWN_ROOT')
        cls._td = tempfile.TemporaryDirectory()
        pool_path = Path(cls._td.name) / 'f3_pool.npz'
        subprocess.check_call([
            sys.executable, '-B', '-m', 'gpu_engine.team_pool',
            '--showdown-root', str(cls.dec_root),
            '--source-commit-label', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
            '--node', NODE, '--teams', '8', '--seed-start', '93', '--out', str(pool_path),
        ], stdout=subprocess.DEVNULL)
        pool_sha = hashlib.sha256(pool_path.read_bytes()).hexdigest()
        cls.metadata, _ = ep.load_pool(str(pool_path), pool_sha)
        cls.engine = ep.Engine(cls.metadata, lanes=4)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _run_directed_suite(self, sd_root: Path):
        scenarios = [
            _make_init_scenario(
                'f3_nosepass_mirror_nonsteel',
                {'species': 'Nosepass', 'level': 80, 'nature': 'Hardy', 'ability': 'Magnet Pull', 'item': '',
                 'moves': ['splash', 'protect', 'rockslide', 'earthquake']},
                {'species': 'Nosepass', 'level': 80, 'nature': 'Hardy', 'ability': 'Magnet Pull', 'item': '',
                 'moves': ['splash', 'protect', 'rockslide', 'earthquake']},
            ),
            _make_init_scenario(
                'f3_magneton_mirror_steel',
                {'species': 'Magneton', 'level': 80, 'nature': 'Hardy', 'ability': 'Magnet Pull', 'item': '',
                 'moves': ['splash', 'protect', 'thunderbolt', 'hiddenpower']},
                {'species': 'Magneton', 'level': 80, 'nature': 'Hardy', 'ability': 'Magnet Pull', 'item': '',
                 'moves': ['splash', 'protect', 'thunderbolt', 'hiddenpower']},
            ),
            # Porygon2 Lv 96 (base 60 Spe) vs Magneton Lv 84 (base 70 Spe) — choose exact levels with equal speed:
            # Better: both Magneton/Porygon2 at L80/L90? Compute exact Gen3 Hardy 31-IV 85-EV speed:
            # Porygon2 L90: floor((2*60+31+21)*90/100)+5 = floor(172*0.9)+5 = 154+5 = 159.
            # Magneton L80: floor((2*70+31+21)*80/100)+5 = floor(192*0.8)+5 = 153+5 = 158.
            # Porygon2 L75: floor(172*0.75)+5 = 129+5 = 134; Magneton L67: floor(192*0.67)+5 = 128+5 = 133.
            # Porygon2 L50: floor(172*0.50)+5 = 91; Magneton L45: floor(192*0.45)+5 = 86+5 = 91! Exact tie = 91!
            _make_init_scenario(
                'f3_porygon2_trace_vs_magneton_equal_speed',
                {'species': 'Porygon2', 'level': 50, 'nature': 'Hardy', 'ability': 'Trace', 'item': '',
                 'moves': ['splash', 'protect', 'icebeam', 'recover']},
                {'species': 'Magneton', 'level': 45, 'nature': 'Hardy', 'ability': 'Magnet Pull', 'item': '',
                 'moves': ['splash', 'protect', 'thunderbolt', 'hiddenpower']},
            ),
        ]
        sd = ep.Showdown(NODE, str(sd_root))
        try:
            for sc in scenarios:
                with self.subTest(scenario=sc['move'], root=sd_root.name):
                    out = ep.run_scenario(sc, self.engine, sd, self.metadata)
                    self.assertTrue(out['expectation_met'], f"{sc['move']}: {out['status_counts']} {out['expectation_detail']}")
                    self.assertEqual(out['status_counts'], {'EXACT': out['cases']})
                    for rec in out['results']:
                        init_audit = rec['initial_audit']
                        # Both cases in run_scenario share started['audit'] (4 events per case x 2 cases = 8 total)
                        mp_init = [e for e in init_audit if e.get('kind') == 'INERT_MAGNET_PULL_TIE' and e.get('phase') == 'initial']
                        self.assertEqual(len(mp_init), 4 * out['cases'],
                            f"{sc['move']}: expected {4 * out['cases']} initial INERT_MAGNET_PULL_TIE rows, got {len(mp_init)}")
                        coupled = [e for e in init_audit if e.get('kind') == 'COUPLED_INITIAL' and e.get('role') == 'initial_tie']
                        # April audits initial_tie once per case (insertChoice); December audits twice (insertChoice + runSwitch speedSort).
                        self.assertIn(len(coupled), (out['cases'], 2 * out['cases']))
                        raw_bad = [e for e in init_audit if e.get('kind') in ('INITIAL_RANDOM', 'UNRESOLVED')]
                        self.assertEqual(raw_bad, [])
        finally:
            sd.close()

    def test_directed_engine_exact_december_24c80eef(self):
        self._run_directed_suite(self.dec_root)

    def test_directed_engine_exact_april_f76228a1(self):
        self._run_directed_suite(self.apr_root)


if __name__ == '__main__':
    unittest.main()
