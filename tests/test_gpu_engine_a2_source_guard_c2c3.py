"""Nightly: C2 (obligations checker in mandatory identity roster) and C3 (final post-run qualifying receipt
verifier) regression tests for the A2 source guard.

Every test exercises the production checkers directly (no refusal is constructed in the test).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_engine import a2_source_guard_run as R

OBLIGATIONS_MODULE = 'gpu_engine.a2_source_guard_obligations'
OBLIGATIONS_REL = 'gpu_engine/a2_source_guard_obligations.py'


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_identity_generator():
    spec = importlib.util.spec_from_file_location(
        'a2_identity_gen_c2c3', R.REPO_ROOT / 'scripts' / 'a2_source_guard_identity.py',
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_valid_manifest(directory: Path) -> tuple[Path, str, dict]:
    mod = _load_identity_generator()
    doc = mod.build(R.REPO_ROOT)
    path = directory / 'identity.json'
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n')
    return path, _sha_file(path), doc


class ObligationsCheckerIdentityTests(unittest.TestCase):
    """C2: gpu_engine.a2_source_guard_obligations is part of both mandatory checker rosters."""

    def test_obligations_checker_present_in_both_mandatory_rosters(self):
        mod = _load_identity_generator()
        self.assertEqual(R.MANDATORY_CHECKER.get(OBLIGATIONS_MODULE), OBLIGATIONS_REL)
        self.assertEqual(mod.CHECKER.get(OBLIGATIONS_MODULE), OBLIGATIONS_REL)
        self.assertEqual(mod.CHECKER, R.MANDATORY_CHECKER)

    def test_intact_manifest_with_shadowed_obligations_checker_refuses_checker_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            m_path, m_sha, _ = _write_valid_manifest(tmp_dir)

            # Shadow only gpu_engine.a2_source_guard_obligations via an extend_path package ahead of REPO_ROOT.
            shadow_root = tmp_dir / 'shadow'
            shadow_pkg = shadow_root / 'gpu_engine'
            shadow_pkg.mkdir(parents=True)
            (shadow_pkg / '__init__.py').write_text(
                'from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n'
            )
            orig = (R.REPO_ROOT / OBLIGATIONS_REL).read_bytes()
            (shadow_pkg / 'a2_source_guard_obligations.py').write_bytes(orig + b'\n# tampered obligations checker\n')

            env = dict(os.environ, PYTHONPATH=f'{shadow_root}:{R.REPO_ROOT / "src"}:{R.REPO_ROOT}')
            code = (
                'import json, sys; from pathlib import Path\n'
                'from gpu_engine import a2_source_guard_run as R\n'
                'refusals, detail = R.provenance_check(sys.argv[1], Path(sys.argv[2]), checkout_root=Path(sys.argv[3]))\n'
                'print(json.dumps({"refusals": refusals, "incomplete": detail["incomplete"], '
                '"differences": detail["differences"]}))\n'
            )
            proc = subprocess.run(
                [sys.executable, '-c', code, m_sha, str(m_path), str(R.REPO_ROOT)],
                env=env, cwd=str(tmp_dir), capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(out['refusals'], ['REFUSE_CHECKER_IDENTITY'])
            self.assertEqual(out['incomplete'], {})
            self.assertEqual(list(out['differences'].keys()), [OBLIGATIONS_MODULE])
            entry = out['differences'][OBLIGATIONS_MODULE]
            self.assertNotEqual(entry['loaded_sha256'], entry['declared_sha256'])

    def test_intact_manifest_with_different_in_checkout_obligations_digest_refuses_checker_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            m_path, m_sha, _ = _write_valid_manifest(Path(tmp))
            real_module_identity = R.module_identity

            def altered_obligations_digest(names, *, checkout_root=R.REPO_ROOT):
                loaded = real_module_identity(names, checkout_root=checkout_root)
                entry = dict(loaded[OBLIGATIONS_MODULE])
                entry['sha256'] = '0' * 64 if entry['sha256'] != '0' * 64 else '1' * 64
                loaded[OBLIGATIONS_MODULE] = entry
                return loaded

            with mock.patch.object(R, 'module_identity', side_effect=altered_obligations_digest):
                refusals, detail = R.provenance_check(m_sha, m_path, checkout_root=R.REPO_ROOT)

            self.assertEqual(refusals, ['REFUSE_CHECKER_IDENTITY'])
            self.assertEqual(detail['incomplete'], {})
            self.assertEqual(list(detail['differences'].keys()), [OBLIGATIONS_MODULE])
            self.assertTrue(detail['differences'][OBLIGATIONS_MODULE]['inside_checkout'])
            self.assertEqual(detail['differences'][OBLIGATIONS_MODULE]['loaded_origin'], OBLIGATIONS_REL)
            self.assertNotEqual(
                detail['differences'][OBLIGATIONS_MODULE]['loaded_sha256'],
                detail['differences'][OBLIGATIONS_MODULE]['declared_sha256'],
            )

    def test_spawned_worker_with_shadowed_obligations_checker_refuses_checker_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            m_path, m_sha, _ = _write_valid_manifest(tmp_dir)
            init_dir = tmp_dir / 'init'
            init_dir.mkdir()

            shadow_root = tmp_dir / 'shadow'
            shadow_pkg = shadow_root / 'gpu_engine'
            shadow_pkg.mkdir(parents=True)
            (shadow_pkg / '__init__.py').write_text(
                'from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n'
            )
            orig = (R.REPO_ROOT / OBLIGATIONS_REL).read_bytes()
            (shadow_pkg / 'a2_source_guard_obligations.py').write_bytes(orig + b'\n# tampered worker checker\n')

            env = dict(os.environ, PYTHONPATH=f'{shadow_root}:{R.REPO_ROOT / "src"}:{R.REPO_ROOT}')
            code = (
                'import sys; from gpu_engine import a2_source_guard_run as R\n'
                'try:\n'
                '    R._init_reader_worker("sets-24c80eef", sys.argv[1], {}, sys.argv[2], sys.argv[3], '
                '"nonce-ob", sys.argv[4], {}, sys.argv[5], True)\n'
                '    sys.exit(0)\n'
                'except R.WorkerProvenanceError as e:\n'
                '    print(",".join(e.refusals)); sys.exit(2)\n'
            )
            proc = subprocess.run(
                [sys.executable, '-c', code, tmp, str(m_path), m_sha, str(R.REPO_ROOT), str(init_dir)],
                env=env, cwd=str(tmp_dir), capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn('REFUSE_CHECKER_IDENTITY', proc.stdout)
            reg = R.WorkerRegistry(
                run_nonce='nonce-ob', manifest_sha256=m_sha,
                expected_modules_sha256='0' * 64, expected_runtime_sha256='0' * 64,
                init_dir=init_dir,
            )
            reg.ingest_init_dir()
            self.assertIn('REFUSE_CHECKER_IDENTITY', reg.refusals())

    def test_obligations_checker_removed_from_candidate_manifest_refuses_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _, doc = _write_valid_manifest(Path(tmp))
            self.assertIn(OBLIGATIONS_MODULE, doc['checker'])
            doc['checker'].pop(OBLIGATIONS_MODULE)
            path.write_text(json.dumps(doc, sort_keys=True))
            refusals, detail = R.provenance_check(_sha_file(path), path, checkout_root=R.REPO_ROOT)
            self.assertIn('REFUSE_IDENTITY_INCOMPLETE', refusals)
            self.assertIn(OBLIGATIONS_MODULE, detail['incomplete']['checker']['missing'])


class FinalQualifyingReceiptVerifierTests(unittest.TestCase):
    """C3: strict final post-run verification in verify_qualifying_receipt."""

    COMMIT = 'a' * 40
    ARCHIVE = 'b' * 64
    TREE = 'c' * 64

    def _valid_guard(self) -> dict:
        return {
            'schema': R.SCHEMA,
            'qualifying': True,
            'refusals': [],
            'error': None,
            'source_provenance': {
                'source_commit': self.COMMIT,
                'archive_sha256': self.ARCHIVE,
                'source_record_verified': True,
                'archive_verified': False,
                'source_tree_sha256_before': self.TREE,
                'source_tree_sha256_after': self.TREE,
                'source_mutated': False,
            },
        }

    def _valid_receipt(self) -> dict:
        return {
            'qualifying': True,
            'source_mutated': False,
            'commit': self.COMMIT,
            'archive_sha256': self.ARCHIVE,
            'source_tree_sha256_before': self.TREE,
            'source_tree_sha256_after': self.TREE,
            'status': 'exited',
            'exit_status': 0,
        }

    def _verify(self, guard: dict, receipt: dict, *,
                declared_commit: str | None = COMMIT,
                declared_archive_sha256: str | None = ARCHIVE) -> tuple[list, dict]:
        return R.verify_qualifying_receipt(
            guard, receipt,
            declared_commit=declared_commit,
            declared_archive_sha256=declared_archive_sha256,
        )

    def test_valid_final_qualifying_receipt_passes_with_external_archive_verification(self):
        refusals, detail = self._verify(self._valid_guard(), self._valid_receipt())
        self.assertEqual(refusals, [])
        self.assertEqual(detail['differences'], {})

    def test_guard_tree_before_missing_refuses_mismatch(self):
        for mode in ('none', 'absent'):
            with self.subTest(mode=mode):
                g = self._valid_guard()
                if mode == 'none':
                    g['source_provenance']['source_tree_sha256_before'] = None
                else:
                    g['source_provenance'].pop('source_tree_sha256_before')
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('guard_tree', detail['differences'])

    def test_guard_tree_after_missing_refuses_mismatch(self):
        for mode in ('none', 'absent'):
            with self.subTest(mode=mode):
                g = self._valid_guard()
                if mode == 'none':
                    g['source_provenance']['source_tree_sha256_after'] = None
                else:
                    g['source_provenance'].pop('source_tree_sha256_after')
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('guard_tree', detail['differences'])

    def test_guard_tree_both_missing_refuses_mismatch(self):
        for mode in ('none', 'absent'):
            with self.subTest(mode=mode):
                g = self._valid_guard()
                for key in ('source_tree_sha256_before', 'source_tree_sha256_after'):
                    if mode == 'none':
                        g['source_provenance'][key] = None
                    else:
                        g['source_provenance'].pop(key)
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('guard_tree', detail['differences'])

    def test_malformed_tree_digest_refuses_mismatch(self):
        bad_values = ('c' * 63, 'C' * 64, 'g' * 64, '', 12345)
        for target, field in (
            ('guard', 'source_tree_sha256_before'),
            ('guard', 'source_tree_sha256_after'),
            ('runner', 'source_tree_sha256_before'),
            ('runner', 'source_tree_sha256_after'),
        ):
            for bad in bad_values:
                with self.subTest(target=target, field=field, bad=bad):
                    g, r = self._valid_guard(), self._valid_receipt()
                    if target == 'guard':
                        g['source_provenance'][field] = bad
                    else:
                        r[field] = bad
                    refusals, _ = self._verify(g, r)
                    self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)

    def test_malformed_commit_and_archive_digests_refuse(self):
        cases = [
            ('declared_commit', lambda g, r, kw: kw.__setitem__('declared_commit', 'a' * 39), 'REFUSE_SOURCE_ARCHIVE_MISMATCH'),
            ('declared_archive', lambda g, r, kw: kw.__setitem__('declared_archive_sha256', 'Z' * 64), 'REFUSE_SOURCE_ARCHIVE_MISMATCH'),
            ('guard_commit', lambda g, r, kw: g['source_provenance'].__setitem__('source_commit', 'not-hex'), 'REFUSE_SOURCE_ARCHIVE_MISMATCH'),
            ('guard_archive', lambda g, r, kw: g['source_provenance'].__setitem__('archive_sha256', 'b' * 63), 'REFUSE_SOURCE_ARCHIVE_MISMATCH'),
            ('runner_commit', lambda g, r, kw: r.__setitem__('commit', 'A' * 40), 'REFUSE_SOURCE_ARCHIVE_MISSING'),
            ('runner_archive', lambda g, r, kw: r.__setitem__('archive_sha256', 'not-hex'), 'REFUSE_SOURCE_ARCHIVE_MISSING'),
        ]
        for label, mutate, expected_code in cases:
            with self.subTest(case=label):
                g, r = self._valid_guard(), self._valid_receipt()
                kw = {'declared_commit': self.COMMIT, 'declared_archive_sha256': self.ARCHIVE}
                mutate(g, r, kw)
                refusals, _ = R.verify_qualifying_receipt(g, r, **kw)
                self.assertIn(expected_code, refusals)

    def test_required_declared_commit_and_archive(self):
        g, r = self._valid_guard(), self._valid_receipt()
        with self.assertRaises(TypeError):
            R.verify_qualifying_receipt(g, r)  # type: ignore[call-arg]
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISSING', self._verify(g, r, declared_commit=None)[0])
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISSING', self._verify(g, r, declared_archive_sha256=None)[0])

    def test_declared_commit_or_archive_mismatch_refuses_mismatch(self):
        g, r = self._valid_guard(), self._valid_receipt()
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', self._verify(g, r, declared_commit='d' * 40)[0])
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', self._verify(g, r, declared_archive_sha256='e' * 64)[0])

    def test_wrong_guard_schema_refuses_mismatch(self):
        g = self._valid_guard()
        g['schema'] = 'pokezero.a2.source_guard.v2'
        refusals, detail = self._verify(g, self._valid_receipt())
        self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
        self.assertIn('guard_schema', detail['differences'])

    def test_nonqualifying_guard_refuses_mismatch(self):
        for val in (False, None, 'absent'):
            with self.subTest(qualifying=val):
                g = self._valid_guard()
                if val == 'absent':
                    g.pop('qualifying')
                else:
                    g['qualifying'] = val
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('guard_qualifying', detail['differences'])

    def test_guard_with_refusal_or_missing_refusals_refuses_mismatch(self):
        for label, mutate in (
            ('nonempty', lambda g: g.__setitem__('refusals', ['REFUSE_NOT_REACHED'])),
            ('missing', lambda g: g.pop('refusals')),
            ('none', lambda g: g.__setitem__('refusals', None)),
            ('empty_string', lambda g: g.__setitem__('refusals', '')),
        ):
            with self.subTest(case=label):
                g = self._valid_guard()
                mutate(g)
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('guard_refusals', detail['differences'])

    def test_guard_with_error_or_missing_error_refuses_mismatch(self):
        for label, mutate in (
            ('error_string', lambda g: g.__setitem__('error', 'RuntimeError: boom')),
            ('missing', lambda g: g.pop('error')),
        ):
            with self.subTest(case=label):
                g = self._valid_guard()
                mutate(g)
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('guard_error', detail['differences'])

    def test_guard_unverified_source_record_refuses_missing(self):
        for val in (False, None, 'absent'):
            with self.subTest(source_record_verified=val):
                g = self._valid_guard()
                if val == 'absent':
                    g['source_provenance'].pop('source_record_verified')
                else:
                    g['source_provenance']['source_record_verified'] = val
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISSING'])
                self.assertIn('source_record_verified', detail['differences'])

    def test_guard_reporting_mutation_refuses_source_mutated(self):
        for val in (True, None, 'absent'):
            with self.subTest(source_mutated=val):
                g = self._valid_guard()
                if val == 'absent':
                    g['source_provenance'].pop('source_mutated')
                else:
                    g['source_provenance']['source_mutated'] = val
                refusals, detail = self._verify(g, self._valid_receipt())
                self.assertEqual(refusals, ['REFUSE_SOURCE_MUTATED'])
                self.assertIn('guard_source_mutated', detail['differences'])

        # Divergent guard before/after tree digests also refuse REFUSE_SOURCE_MUTATED.
        g = self._valid_guard()
        g['source_provenance']['source_tree_sha256_after'] = 'd' * 64
        refusals, detail = self._verify(g, self._valid_receipt())
        self.assertIn('REFUSE_SOURCE_MUTATED', refusals)
        self.assertIn('guard_tree', detail['differences'])

    def test_runner_bad_status_or_nonzero_exit_refuses_mismatch(self):
        for label, patch in (
            ('status_failed', {'status': 'failed'}),
            ('nonzero_exit', {'exit_status': 1}),
            ('bool_exit', {'exit_status': False}),
        ):
            with self.subTest(case=label):
                r = copy.deepcopy(self._valid_receipt())
                r.update(patch)
                refusals, detail = self._verify(self._valid_guard(), r)
                self.assertEqual(refusals, ['REFUSE_SOURCE_ARCHIVE_MISMATCH'])
                self.assertIn('exit', detail['differences'])

    def test_preliminary_receipt_helper_remains_separate(self):
        commit = self.COMMIT
        arch = self.ARCHIVE
        tree = self.TREE
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / 'out'
            out_dir.mkdir()
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': arch}))
            refusals, detail = R.source_archive_check(
                env={'V2_SOURCE_COMMIT': commit},
                out_dir=out_dir,
                checkout_root=R.REPO_ROOT,
                declared_commit=commit,
                declared_archive_sha256=arch,
                runner_receipt=self._valid_receipt(),
                compute_tree=False,
            )
            self.assertEqual(refusals, [])
            self.assertIsNone(detail['source_tree_sha256_before'])
            self.assertIsNone(detail['source_tree_sha256_after'])
            # Passing that incomplete pre-exit provenance to the final verifier must still refuse.
            final_refusals, _ = self._verify({'source_provenance': detail}, self._valid_receipt())
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', final_refusals)


if __name__ == '__main__':
    unittest.main()
