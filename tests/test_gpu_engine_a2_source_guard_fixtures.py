"""Nightly: regenerate-and-compare checks for the A2 source-guard fixtures (census subset and belief excerpt).

Tests needing an external file or git repository read environment variables (``A2_GUARD_CENSUS``,
``A2_GUARD_BELIEF_SOURCE``, ``A2_GUARD_GIT_REPO``) and skip with a reason when unset.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CENSUS_SCRIPT = ROOT / 'scripts' / 'a2_source_guard_census_subset.py'
BELIEF_SCRIPT = ROOT / 'scripts' / 'a2_source_guard_belief_excerpt.py'
CENSUS_FIXTURE = ROOT / 'tests' / 'fixtures' / 'a2_guard_negative_readers' / 'census_subset.json'
BELIEF_FIXTURE = ROOT / 'tests' / 'fixtures' / 'a2_guard_negative_readers' / 'belief_c2950dbbb.py'


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _read_historical_belief() -> bytes | None:
    source_path = os.environ.get('A2_GUARD_BELIEF_SOURCE')
    if source_path:
        path = Path(source_path)
        return path.read_bytes() if path.is_file() else None
    candidates = []
    git_repo = os.environ.get('A2_GUARD_GIT_REPO')
    if git_repo:
        candidates.append(Path(git_repo))
    candidates.append(ROOT)
    for repo in candidates:
        if not repo.exists():
            continue
        try:
            proc = subprocess.run(
                ['git', '-C', str(repo), 'show', 'c2950dbbb:src/pokezero/belief.py'],
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    return None


def _read_historical(path_in_commit: str) -> bytes | None:
    candidates = [Path(os.environ['A2_GUARD_GIT_REPO'])] if os.environ.get('A2_GUARD_GIT_REPO') else []
    candidates.append(ROOT)
    for repo in candidates:
        if not repo.exists():
            continue
        try:
            proc = subprocess.run(['git', '-C', str(repo), 'show', f'c2950dbbb:{path_in_commit}'],
                                  capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    return None


class HistoricalWireParseTests(unittest.TestCase):
    """The negative's wire parse is c2950dbbb's parse_own_moves verbatim (the blob and line range its header names)."""

    FIXTURE = ROOT / 'tests' / 'fixtures' / 'a2_guard_negative_readers' / 'private_self_moves_c2950dbbb.py'

    def test_the_function_is_the_c2950dbbb_lines_verbatim(self):
        import hashlib
        data = _read_historical('gpu_engine/private_self_moves.py')
        if data is None:
            self.skipTest('set A2_GUARD_GIT_REPO (c2950dbbb:gpu_engine/private_self_moves.py unavailable)')
        self.assertEqual(hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest(),
                         'a6d27d320e80c51314bfb83c17adf3e53901e0f2')
        want = '\n'.join(data.decode().splitlines()[142:168])
        text = self.FIXTURE.read_text()
        self.assertTrue(text.rstrip('\n').endswith(want), 'fixture function is not c2950dbbb lines 143-168 verbatim')
        self.assertEqual(text.count('def '), 1)


class CensusSubsetExtractorTests(unittest.TestCase):
    def test_census_subset_extractor_check_matches_bound_census(self):
        census_env = os.environ.get('A2_GUARD_CENSUS')
        if not census_env:
            self.skipTest('A2_GUARD_CENSUS not set to a guard run source_census.json')
        census_path = Path(census_env)
        if not census_path.is_file():
            self.skipTest('A2_GUARD_CENSUS does not point to an existing file')

        proc = subprocess.run(
            [sys.executable, str(CENSUS_SCRIPT), '--census', str(census_path), '--check'],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report['content'], 'identical', report)

        # Also assert direct byte-for-byte equality of every row and every token signature against the bound census.
        bound = json.loads(census_path.read_text(encoding='utf-8'))
        fixture = json.loads(CENSUS_FIXTURE.read_text(encoding='utf-8'))
        bound_rows = {r['variant_id']: r for r in bound['rows']}
        for row in fixture['rows']:
            vid = row['variant_id']
            self.assertIn(vid, bound_rows, f'fixture row {vid!r} absent from bound census')
            self.assertEqual(_canonical_json(row), _canonical_json(bound_rows[vid]), f'row {vid!r} differs')
        for group in ('moves', 'abilities', 'items'):
            for token, entry in fixture['tokens'][group].items():
                self.assertIn(token, bound['tokens'][group], f'{group}:{token} absent from bound census')
                self.assertEqual(
                    _canonical_json(entry.get('signature')),
                    _canonical_json(bound['tokens'][group][token].get('signature')),
                    f'signature for {group}:{token} differs',
                )

    def test_census_subset_extractor_detects_modified_row_or_signature(self):
        fixture = json.loads(CENSUS_FIXTURE.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / 'clean.json'
            clean_path.write_text(json.dumps(fixture, sort_keys=True), encoding='utf-8')
            ok = subprocess.run(
                [sys.executable, str(CENSUS_SCRIPT), '--census', str(clean_path), '--check'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertEqual(json.loads(ok.stdout)['content'], 'identical')

            bad_row = copy.deepcopy(fixture)
            bad_row['rows'][0]['level'] += 1
            bad_row_path = Path(tmp) / 'bad_row.json'
            bad_row_path.write_text(json.dumps(bad_row, sort_keys=True), encoding='utf-8')
            res_row = subprocess.run(
                [sys.executable, str(CENSUS_SCRIPT), '--census', str(bad_row_path), '--check'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_row.returncode, 1)
            self.assertEqual(json.loads(res_row.stdout)['content'], 'DIFFERS')

            bad_sig = copy.deepcopy(fixture)
            first_move = next(iter(bad_sig['tokens']['moves']))
            bad_sig['tokens']['moves'][first_move]['signature']['sha256'] = '0' * 64
            bad_sig_path = Path(tmp) / 'bad_sig.json'
            bad_sig_path.write_text(json.dumps(bad_sig, sort_keys=True), encoding='utf-8')
            res_sig = subprocess.run(
                [sys.executable, str(CENSUS_SCRIPT), '--census', str(bad_sig_path), '--check'],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res_sig.returncode, 1)
            self.assertEqual(json.loads(res_sig.stdout)['content'], 'DIFFERS')


class BeliefExcerptExtractorTests(unittest.TestCase):
    def test_belief_excerpt_matches_c2950dbbb_verbatim(self):
        source_bytes = _read_historical_belief()
        if source_bytes is None:
            self.skipTest('set A2_GUARD_BELIEF_SOURCE or A2_GUARD_GIT_REPO (c2950dbbb:src/pokezero/belief.py unavailable)')
        proc = subprocess.run(
            [sys.executable, str(BELIEF_SCRIPT), '--check'],
            input=source_bytes,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout.decode('utf-8', 'replace') + proc.stderr.decode('utf-8', 'replace'))
        report = json.loads(proc.stdout.decode('utf-8'))
        self.assertEqual(report['content'], 'identical', report)
        self.assertTrue(report['ranges_verbatim'], report)
        self.assertTrue(report['blob_matches'], report)
        self.assertEqual(report['source_blob_sha1'], '1fd7075ec292d267068631dd4dc37086cf59057a')

    def test_belief_excerpt_detects_modified_fixture_or_wrong_blob(self):
        synthetic_lines = [f'# filler line {i}' for i in range(1, 3001)]
        synthetic = ('\n'.join(synthetic_lines) + '\n').encode('utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'excerpt.py'
            write_proc = subprocess.run(
                [sys.executable, str(BELIEF_SCRIPT), '--out', str(out_path)],
                input=synthetic,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(write_proc.returncode, 0, write_proc.stderr.decode('utf-8', 'replace'))
            # Same synthetic content matches reconstructed text, yet fails --check because blob sha1 is not c2950dbbb.
            wrong_blob = subprocess.run(
                [sys.executable, str(BELIEF_SCRIPT), '--check', '--fixture', str(out_path)],
                input=synthetic,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(wrong_blob.returncode, 1)
            report = json.loads(wrong_blob.stdout.decode('utf-8'))
            self.assertEqual(report['content'], 'identical')
            self.assertFalse(report['blob_matches'])

            # Corrupting one byte of the fixture flips content to DIFFERS as well.
            out_path.write_text(out_path.read_text(encoding='utf-8') + '# drift\n', encoding='utf-8')
            drifted = subprocess.run(
                [sys.executable, str(BELIEF_SCRIPT), '--check', '--fixture', str(out_path)],
                input=synthetic,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(drifted.returncode, 1)
            self.assertEqual(json.loads(drifted.stdout.decode('utf-8'))['content'], 'DIFFERS')


if __name__ == '__main__':
    unittest.main()
