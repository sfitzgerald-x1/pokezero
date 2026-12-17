"""Unit and directed proofs for F1 v2 (Pursuit beforeTurnMove INERT attribution in chance_hooks.cjs).

Covers both pinned Showdown revisions (December 24c80eef and April f76228a1):
- All 10 unordered pairs of {pursuit, focuspunch, counter, mirrorcoat} across both preparation orders
  (holding attack order and other draws fixed), through volatile expiry and turn-2 continuation;
- Ditto and Mew transformed into a Pursuit user (and Ditto -> Focus Punch regression), plus a
  transformed unequal-effective-speed control (Macho Brace);
- All 16 guard negative classes (outside closed set, 3-action group, mixed choice, missing/duplicate/
  mismatched move actions, invalid Pursuit target, non-zero priority, NaN/Inf speeds, same-side,
  direct speedSort / custom comparator, injected action/dex callbacks, injected condition handlers
  across all 4 moves, duplicate attribution in one nonce, resumed tie BEFORE_TURN_RESUMED, legacy tape);
- Directed engine-vs-simulator effect_probe proofs (Pursuit vs Pursuit across both draws[0][0] attack
  orders, Pursuit vs Focus Punch/Counter/Mirror Coat, and Ditto->Murkrow Pursuit vs Pursuit) at both pins.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gpu_engine import effect_probe as ep

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'tests' / 'before_turn_pursuit_tie_oracle.cjs'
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


def _make_pair_scenario(name: str, m1: str, m2: str, *, sweep_attack_order: bool = False) -> dict:
    return {
        'schema': 'pokezero.effect_probe.scenario.v1',
        'move': name,
        'format': 'gen3customgame',
        'seed': [1, 2, 3, 4],
        'teams': [
            [{'species': 'Murkrow', 'level': 90, 'nature': 'Hardy', 'ability': 'Insomnia', 'item': '',
              'moves': [m1, 'splash', 'protect', 'peck']}, *_filler()],
            [{'species': 'Murkrow', 'level': 90, 'nature': 'Hardy', 'ability': 'Insomnia', 'item': '',
              'moves': [m2, 'splash', 'protect', 'peck']}, *_filler()],
        ],
        'script': [['move 1', 'move 1'], ['move 2', 'move 2']],
        'axes': [{'name': 'atk', 'field': 'draws.0.0', 'values': [0, 1]}] if sweep_attack_order else [],
        'expect': {'exact': True},
    }


def _make_ditto_pursuit_scenario() -> dict:
    return {
        'schema': 'pokezero.effect_probe.scenario.v1',
        'move': 'f1_ditto_murkrow_pursuit_vs_pursuit',
        'format': 'gen3customgame',
        'seed': [5, 6, 7, 8],
        'teams': [
            [{'species': 'Murkrow', 'level': 90, 'nature': 'Hardy', 'ability': 'Insomnia', 'item': '',
              'moves': ['pursuit', 'splash', 'protect', 'peck']}, *_filler()],
            [{'species': 'Ditto', 'level': 100, 'nature': 'Hardy', 'ability': 'Limber', 'item': '',
              'moves': ['transform', 'splash', 'protect', 'struggle']}, *_filler()],
        ],
        # Turn 1: p1 Splash, p2 Ditto Transform -> Murkrow (copies Pursuit & speed 215).
        # Turn 2: both Pursuit (equal effective speeds -> INERT_BEFORE_TURN_TIE, draws[0][0] controls attack order).
        # Turn 3: both Splash (continuation after expiry).
        'script': [['move 2', 'move 1'], ['move 1', 'move 1'], ['move 2', 'move 2']],
        'axes': [{'name': 'atk', 'field': 'draws.0.0', 'values': [0, 1]}],
        'expect': {'exact': True},
        'require_fields': ['transform'],
    }


class BeforeTurnPursuitTieUnitTests(unittest.TestCase):
    """Node oracle tests at both pinned Showdown revisions (10 pairs, Transform, 16 negatives)."""

    def _run_oracle(self, env_name: str):
        sd_root = _require_checkout(env_name)
        proc = subprocess.run(
            [NODE, str(ORACLE), str(sd_root), str(HOOKS)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, f'{env_name} oracle failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['pairs'], 10)
        self.assertGreaterEqual(payload['negatives'], 20)

    def test_december_24c80eef_oracle_pairs_transform_and_negatives(self):
        self._run_oracle('POKEZERO_ENGINE_SHOWDOWN_ROOT')

    def test_april_f76228a1_oracle_pairs_transform_and_negatives(self):
        self._run_oracle('POKEZERO_SHOWDOWN_ROOT')

    def test_cited_chance_hooks_entry_tie_span_is_intact_and_cited_where_it_is(self):
        # Anchored on the one `if(fromDrag){` line rather than absolute line numbers (which move whenever an earlier
        # hook grows): the same five semantic assertions hold at fixed offsets from that anchor, and the planners'
        # chance_hooks.cjs citations must name the lines the span is actually at now.
        lines = HOOKS.read_text().splitlines()
        anchors = [i for i, line in enumerate(lines) if 'if(fromDrag){' in line]
        self.assertEqual(len(anchors), 1, anchors)
        i = anchors[0]
        self.assertIn('if(fromDrag){', lines[i])
        self.assertIn("take(c,'drag_entry_tie',0,", lines[i + 1])
        self.assertIn("take(c,'entry_tie',0,", lines[i + 8])
        self.assertIn("take(c,'entry_tie',1,c.entry_ties[0])", lines[i + 10])
        self.assertIn("unknown('ENTRY_TIE_OVERFLOW'", lines[i + 12])
        drag = f'chance_hooks.cjs:{i + 1}-{i + 2}'          # the drag branch (1-based)
        first = f'chance_hooks.cjs:{i + 3}-{i + 9}'         # the first voluntary runSwitch (draws.1.10)
        second = f'chance_hooks.cjs:{i + 10}-{i + 11}'      # the second voluntary runSwitch (entry_ties.0)
        for name in ('chance_consumers.py', 'phase_d_chance.py'):
            text = (ROOT / 'gpu_engine' / name).read_text()
            for cite in (drag, first, second):
                self.assertIn(cite, text, f'{name} must cite {cite}')
            cited = set(re.findall(r'chance_hooks\.cjs:\d+(?:-\d+)?', text))
            self.assertLessEqual(cited, {drag, first, second}, f'{name} cites a stale chance_hooks.cjs span')


class BeforeTurnPursuitTieDirectedEngineTests(unittest.TestCase):
    """Engine-vs-simulator directed probes at both pinned revisions."""

    @classmethod
    def setUpClass(cls):
        cls.dec_root = _require_checkout('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        cls.apr_root = _require_checkout('POKEZERO_SHOWDOWN_ROOT')
        cls._td = tempfile.TemporaryDirectory()
        pool_path = Path(cls._td.name) / 'f1_pool.npz'
        subprocess.check_call([
            sys.executable, '-B', '-m', 'gpu_engine.team_pool',
            '--showdown-root', str(cls.dec_root),
            '--source-commit-label', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
            '--node', NODE, '--teams', '8', '--seed-start', '91', '--out', str(pool_path),
        ], stdout=subprocess.DEVNULL)
        pool_sha = hashlib.sha256(pool_path.read_bytes()).hexdigest()
        cls.metadata, _ = ep.load_pool(str(pool_path), pool_sha)
        cls.engine = ep.Engine(cls.metadata, lanes=4)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _run_directed_suite(self, sd_root: Path):
        scenarios = [
            _make_pair_scenario('f1_pursuit_vs_pursuit', 'pursuit', 'pursuit', sweep_attack_order=True),
            _make_pair_scenario('f1_pursuit_vs_focuspunch', 'pursuit', 'focuspunch'),
            _make_pair_scenario('f1_pursuit_vs_counter', 'pursuit', 'counter'),
            _make_pair_scenario('f1_pursuit_vs_mirrorcoat', 'pursuit', 'mirrorcoat'),
            _make_ditto_pursuit_scenario(),
        ]
        sd = ep.Showdown(NODE, str(sd_root))
        try:
            for sc in scenarios:
                with self.subTest(scenario=sc['move'], root=sd_root.name):
                    out = ep.run_scenario(sc, self.engine, sd, self.metadata)
                    self.assertTrue(out['expectation_met'], f"{sc['move']}: {out['status_counts']} {out['expectation_detail']}")
                    self.assertEqual(out['status_counts'], {'EXACT': out['cases']})
                    for rec in out['results']:
                        inerts = [k for st in rec['steps'] for k in st['inert']]
                        self.assertIn('INERT_BEFORE_TURN_TIE', inerts, f"{sc['move']} {rec['case_id']} did not hit INERT_BEFORE_TURN_TIE")
                        if sc['move'] in ('f1_pursuit_vs_pursuit', 'f1_ditto_murkrow_pursuit_vs_pursuit'):
                            atk_step = 1 if 'ditto' in sc['move'] else 0
                            expected_atk = rec['assignment']['atk']
                            self.assertIn(('move_tie', 0, expected_atk), rec['steps'][atk_step]['coupled'])
        finally:
            sd.close()

    def test_directed_engine_exact_december_24c80eef(self):
        self._run_directed_suite(self.dec_root)

    def test_directed_engine_exact_april_f76228a1(self):
        self._run_directed_suite(self.apr_root)


if __name__ == '__main__':
    unittest.main()
