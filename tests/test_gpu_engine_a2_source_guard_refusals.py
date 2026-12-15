"""Nightly: one directed test per source-guard refusal code that no other test or mutation row reaches.

Each test builds the smallest input that reaches the production checker's refusal (never constructing the refusal in
the test). The full re-simulation tests (REFUSE_EXPECTED_POPULATION, REFUSE_PREREQUISITE, REFUSE_UNKNOWN_BRANCH on the
v3 path) run the real simulator through the diagnostic harness and skip, with a reason, when no mechanics checkout is
configured (POKEZERO_ENGINE_SHOWDOWN_ROOT).
"""
import hashlib
import importlib.util
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_run as R

REQUEST = {'side': {'pokemon': [{'ident': 'p1a: Venomoth'}]}}
READER_MODULE = 'pokezero.own_moves'
CHECKER_MODULE = 'gpu_engine.a2_source_guard_run'
FROZEN_INPUT = 'gpu_engine/a2_source_guard_allowlist.json'


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_v2_manifest() -> dict:
    spec = importlib.util.spec_from_file_location('a2_identity_builder', R.REPO_ROOT / 'scripts' / 'a2_source_guard_identity.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build(R.REPO_ROOT)


def _spawn_worker_init_probe(args):
    """Top-level helper for spawned-worker provenance refusal test."""
    try:
        R._init_reader_worker(*args)
        return ('ok', R._WORKER_RECEIPT)
    except R.WorkerProvenanceError as error:
        return ('refused', error.refusals, error.detail)


class ProvenanceRefusalTests(unittest.TestCase):
    def _write_manifest(self, document, tmp: Path) -> tuple[Path, str]:
        path = tmp / 'identity.json'
        path.write_text(json.dumps(document, sort_keys=True))
        return path, _sha_file(path)

    def test_a_correct_identity_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = self._write_manifest(_build_v2_manifest(), Path(tmp))
            refusals, _ = R.provenance_check(sha, path, checkout_root=R.REPO_ROOT)
            self.assertEqual(refusals, [])

    def test_identity_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            refusals, _ = R.provenance_check('0' * 64, Path(tmp) / 'absent.json', checkout_root=R.REPO_ROOT)
            self.assertEqual(refusals, ['REFUSE_IDENTITY_MISSING'])

    def test_identity_undeclared(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self._write_manifest(_build_v2_manifest(), Path(tmp))
            self.assertEqual(R.provenance_check(None, path, checkout_root=R.REPO_ROOT)[0], ['REFUSE_IDENTITY_UNDECLARED'])
            self.assertEqual(R.provenance_check('f' * 64, path, checkout_root=R.REPO_ROOT)[0], ['REFUSE_IDENTITY_UNDECLARED'])

    def test_reader_identity(self):
        manifest = _build_v2_manifest()
        manifest['readers'][READER_MODULE]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = self._write_manifest(manifest, Path(tmp))
            self.assertEqual(R.provenance_check(sha, path, checkout_root=R.REPO_ROOT)[0], ['REFUSE_READER_IDENTITY'])

    def test_reader_identity_spawned_worker(self):
        manifest = _build_v2_manifest()
        manifest['readers'][READER_MODULE]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            path, sha = self._write_manifest(manifest, tmp_dir)
            init_dir = tmp_dir / 'init'
            init_dir.mkdir()
            ctx = multiprocessing.get_context('spawn')
            args = ('sets-24c80eef', str(tmp_dir), {}, str(path), sha, 'nonce-refusal', str(R.REPO_ROOT), {}, str(init_dir), True)
            with ctx.Pool(1) as pool:
                outcome = pool.apply(_spawn_worker_init_probe, (args,))
            self.assertEqual(outcome[0], 'refused')
            self.assertEqual(outcome[1], ['REFUSE_READER_IDENTITY'])
            registry = R.WorkerRegistry(
                run_nonce='nonce-refusal', manifest_sha256=sha,
                expected_modules_sha256='0' * 64, expected_runtime_sha256='0' * 64,
                init_dir=init_dir,
            )
            registry.ingest_init_dir()
            self.assertEqual(registry.refusals(), ['REFUSE_READER_IDENTITY'])

    def test_checker_identity(self):
        manifest = _build_v2_manifest()
        manifest['checker'][CHECKER_MODULE]['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = self._write_manifest(manifest, Path(tmp))
            self.assertEqual(R.provenance_check(sha, path, checkout_root=R.REPO_ROOT)[0], ['REFUSE_CHECKER_IDENTITY'])

    def test_input_identity(self):
        manifest = _build_v2_manifest()
        manifest['inputs'][FROZEN_INPUT] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            path, sha = self._write_manifest(manifest, Path(tmp))
            self.assertEqual(R.provenance_check(sha, path, checkout_root=R.REPO_ROOT)[0], ['REFUSE_INPUT_IDENTITY'])


class RegistrationRefusalTests(unittest.TestCase):
    TABLE = SimpleNamespace(absent_inventory=lambda census: {'SOME_BRANCH': {'rows': 0}})

    def test_absent_unregistered(self):
        refusals, _ = G.registration_check({}, {'census_identity_sha256': None, 'absent': {}}, self.TABLE)
        self.assertEqual(refusals, ['REFUSE_ABSENT_UNREGISTERED_SOME_BRANCH'])

    def test_absent_evidence(self):
        registration = {'census_identity_sha256': None, 'absent': {'SOME_BRANCH': {'rows': 3}}}
        refusals, _ = G.registration_check({}, registration, self.TABLE)
        self.assertEqual(refusals, ['REFUSE_ABSENT_EVIDENCE_SOME_BRANCH'])


class AllowlistRefusalTests(unittest.TestCase):
    def test_unknown_branch(self):
        signature = {'sha256': 's1', 'unresolved': [], 'dynamic_calls': []}
        census = {'tokens': {'moves': {'tackle': {'rows': 1, 'signature': signature}}, 'abilities': {}, 'items': {}}}
        allowlist = {'by_signature': {'s1': {'kind': 'move', 'id': 'tackle', 'verdict': 'SUPPORTED',
                                             'branches': ['NO_SUCH_BRANCH']}}}
        refusals, findings, _ = G.allowlist_verdicts(census, allowlist, {'PRESSURE_FOE_HOLDER'})
        self.assertIn('REFUSE_UNKNOWN_BRANCH', refusals)
        self.assertEqual([f['branches'] for f in findings if f['refusal'] == 'REFUSE_UNKNOWN_BRANCH'], [['NO_SUCH_BRANCH']])


class _FakeAdapter:
    """Stands in for the production adapter with configurable single-bucket corruption."""

    corrupt: str | None = None
    populated: bool = False

    def __init__(self, catalog, owner_side=0):
        from pokezero import showdown as SD
        self.pp_cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_OFFSET + i) for i in range(4)]
        self.valid_cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + i) for i in range(4)]
        self.count_col = SD.v4_numeric_index(SD.NUMERIC_REVEALED_MOVE_COUNT)
        self.cat_cols = [SD.CATEGORY_BELIEF_MOVE_OFFSET + i for i in range(4)]
        self.width = max(self.pp_cols + self.valid_cols + [self.count_col]) + 1
        self.cat_width = max(self.cat_cols) + 1

    def reset(self, **kwargs):
        pass

    def feed(self, segment):
        pass

    def encode(self, request, owner_side=0):
        import numpy as np
        num = np.zeros((7, self.width))
        cat = np.zeros((7, self.cat_width), dtype=int)
        if self.populated:
            num[1, self.count_col] = 1.0
            num[1, self.pp_cols[0]] = float(np.float32(10 / 56))
            num[1, self.valid_cols[0]] = 1.0
            cat[1, self.cat_cols[0]] = 3
            if self.corrupt == 'pp':
                num[1, self.pp_cols[0]] = float(np.float32(9 / 56))
            elif self.corrupt == 'valid':
                num[1, self.valid_cols[0]] = 0.0
            elif self.corrupt == 'category':
                cat[1, self.cat_cols[0]] = 1
        return {'numeric_features': num, 'categorical_ids': cat}


class AdapterLegRefusalTests(unittest.TestCase):
    CATALOG = SimpleNamespace(self_moves=SimpleNamespace(
        moves=SimpleNamespace(move_id=lambda name: 0),
        device=SimpleNamespace(max_pp=[56], category=[3])))

    @staticmethod
    def _result():
        return {'boundaries': [{'request': REQUEST, 'raw_line': 0, 'line': 0}],
                'raw_lines': ['|request|' + json.dumps(REQUEST)], 'lines': ['|turn|1']}

    def _leg(self, units, readers, adapter_cls=_FakeAdapter):
        results = {R.assignment_key(t, a): self._result() for t, a in units}
        with mock.patch('pokezero.recorded_encoder_runner.JaxRecordedAdapter', adapter_cls):
            return R.adapter_leg(units, results, self.CATALOG, readers, lambda key: 0, lambda request: True)

    @staticmethod
    def _empty(lines, request, maximum_pp):
        return {}

    @staticmethod
    def _tackle_10(lines, request, maximum_pp):
        return {'venomoth': (['tackle'], [10])}

    def test_agreeing_readers_pass(self):
        leg = self._leg([('T', ())], {'own_moves': self._empty, 'wire': self._empty})
        self.assertEqual(leg['refusals'], [])

    def test_adapter_keyset_extra(self):
        leg = self._leg([('T', ())], {'own_moves': self._empty, 'wire': self._empty, 'third': self._empty})
        self.assertEqual(leg['refusals'], ['REFUSE_ADAPTER_KEYSET_EXTRA'])

    def test_adapter_keyset_duplicate(self):
        leg = self._leg([('T', ()), ('T', ())], {'own_moves': self._empty, 'wire': self._empty})
        self.assertEqual(leg['refusals'], ['REFUSE_ADAPTER_KEYSET_DUPLICATE'])

    def test_adapter_equivalence(self):
        clean_cls = type('_CleanAdapter', (_FakeAdapter,), {'populated': True, 'corrupt': None})
        clean = self._leg([('T', ())], {'own_moves': self._tackle_10, 'wire': self._tackle_10}, adapter_cls=clean_cls)
        self.assertEqual(clean['refusals'], [])
        for field in ('pp', 'valid', 'category'):
            with self.subTest(corrupt=field):
                bad_cls = type(f'_BadAdapter_{field}', (_FakeAdapter,), {'populated': True, 'corrupt': field})
                leg = self._leg([('T', ())], {'own_moves': self._tackle_10, 'wire': self._tackle_10}, adapter_cls=bad_cls)
                self.assertEqual(leg['refusals'], ['REFUSE_ADAPTER_EQUIVALENCE'])


class InputRefusalTests(unittest.TestCase):
    def test_input_unbindable_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            valid_root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
            mechanics_root = valid_root if (valid_root and Path(valid_root).is_dir()) else str(out)
            code, document = R.run('sets-not-a-pin', mechanics_root, out, identity_sha256=None, log=lambda *a: None)
            self.assertEqual((code, document['refusals']), (G.INPUT_REFUSED, ['REFUSE_INPUT']))
            self.assertTrue(document.get('error'))

    def test_input_unbindable_mechanics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            empty_mechanics = out / 'empty-mechanics'
            empty_mechanics.mkdir()
            code, document = R.run('sets-24c80eef', str(empty_mechanics), out, identity_sha256=None, log=lambda *a: None)
            self.assertEqual((code, document['refusals']), (G.INPUT_REFUSED, ['REFUSE_INPUT']))
            self.assertTrue(document.get('error'))


class EvaluationRefusalTests(unittest.TestCase):
    """Inside a full re-simulation on the real simulator, through the diagnostic harness."""

    @classmethod
    def setUpClass(cls):
        from tests import test_gpu_engine_a2_source_guard_mutations as M
        try:
            cls.root = M._mechanics_root()
        except M.Missing as error:
            raise unittest.SkipTest(f'no mechanics checkout: {error}')
        cls.M = M
        cls.inputs = M.Inputs()
        cls.sim = M._SimCache(cls.root)

    def _run(self, **override):
        from gpu_engine import a2_source_guard_diagnostic as D
        M, inputs, names = self.M, self.inputs, self.M.BASELINE_BRANCHES
        census = inputs.census
        registration = M._subset_registration(census, inputs.B)
        scripts = inputs.scripts_for(*names)
        inject = {'census': census, 'registration': registration, 'branches': M._subset_branches(inputs.B, names),
                  'expected': M._subset_expected(inputs, census, registration, names), 'scripts': scripts,
                  'witnesses': inputs.witnesses_for(*sorted(scripts)), 'prerequisites': {'status': 'passed'},
                  'adapter': M._noop_adapter, 'workers': 1, 'simulate': self.sim.simulate}
        inject.update(override)
        with tempfile.TemporaryDirectory() as tmp:
            return D.run_v3(M.SET_SOURCE, str(self.root), Path(tmp), **inject)

    def test_the_harness_baseline_passes(self):
        code, document = self._run()
        self.assertEqual((code, document['refusals']), (G.PASS, []))

    def test_expected_population(self):
        code, document = self._run(expected={'not': 'an obligations document'})
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_EXPECTED_POPULATION', document['refusals'])
        self.assertGreater(document.get('outcomes', {}).get('REACHED', 0), 0)

    def test_prerequisite(self):
        cases = (
            ('failed', {'status': 'failed', 'result': {'passed': False}}),
            ('missing', {'status': 'missing', 'path': 'absent.py'}),
            ('incomplete_empty', {}),
            ('incomplete_status', {'status': 'incomplete'}),
        )
        for label, prereq in cases:
            with self.subTest(case=label):
                code, document = self._run(prerequisites=prereq)
                self.assertEqual((code, document['refusals']), (G.REFUSE, ['REFUSE_PREREQUISITE']))
                self.assertGreater(document.get('outcomes', {}).get('REACHED', 0), 0)

    def test_unknown_branch_through_v3_evaluate(self):
        M, inputs, names = self.M, self.inputs, self.M.BASELINE_BRANCHES
        subset = M._subset_branches(inputs.B, names)
        trimmed = SimpleNamespace(**{
            **vars(subset),
            'BRANCHES': tuple(b for b in subset.BRANCHES if b.name != 'MOVE_COST_TARGET'),
        })
        code, document = self._run(branches=trimmed)
        self.assertEqual((code, document['refusals']), (G.REFUSE, ['REFUSE_UNKNOWN_BRANCH']))
        self.assertTrue(
            any(f['refusal'] == 'REFUSE_UNKNOWN_BRANCH' and 'MOVE_COST_TARGET' in f['branches']
                for f in document.get('allowlist_findings', ())),
            document.get('allowlist_findings'),
        )


if __name__ == '__main__':
    unittest.main()
