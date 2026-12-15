"""Nightly: one directed test per source-guard refusal code that no other test or mutation row reaches.

Each test builds the smallest input that reaches exactly the named code. The two codes raised inside a full
re-simulation (REFUSE_EXPECTED_POPULATION, REFUSE_PREREQUISITE) run the real simulator through the diagnostic harness
and skip, with a reason, when no mechanics checkout is configured (POKEZERO_ENGINE_SHOWDOWN_ROOT).
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_run as R

REQUEST = {'side': {'pokemon': [{'ident': 'p1a: Venomoth'}]}}


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ProvenanceRefusalTests(unittest.TestCase):
    def _identity(self, document) -> tuple[Path, str]:
        tmp = Path(tempfile.mkdtemp())
        path = tmp / 'identity.json'
        path.write_text(json.dumps(document, sort_keys=True))
        return path, _sha_file(path)

    def test_a_correct_identity_passes(self):
        path, sha = self._identity({'readers': {'json': _sha_file(Path(json.__file__))}})
        refusals, _ = R.provenance_check(sha, path)
        self.assertEqual(refusals, [])

    def test_identity_missing(self):
        refusals, _ = R.provenance_check('0' * 64, Path(tempfile.mkdtemp()) / 'absent.json')
        self.assertEqual(refusals, ['REFUSE_IDENTITY_MISSING'])

    def test_identity_undeclared(self):
        path, sha = self._identity({'readers': {}})
        self.assertEqual(R.provenance_check(None, path)[0], ['REFUSE_IDENTITY_UNDECLARED'])
        self.assertEqual(R.provenance_check('f' * 64, path)[0], ['REFUSE_IDENTITY_UNDECLARED'])

    def test_reader_identity(self):
        path, sha = self._identity({'readers': {'json': '0' * 64}})
        self.assertEqual(R.provenance_check(sha, path)[0], ['REFUSE_READER_IDENTITY'])

    def test_checker_identity(self):
        path, sha = self._identity({'checker': {'json': '0' * 64}})
        self.assertEqual(R.provenance_check(sha, path)[0], ['REFUSE_CHECKER_IDENTITY'])

    def test_input_identity(self):
        path, sha = self._identity({'inputs': {'gpu_engine/a2_source_guard_run.py': '0' * 64}})
        self.assertEqual(R.provenance_check(sha, path)[0], ['REFUSE_INPUT_IDENTITY'])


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
    """Stands in for the production adapter: every encoding is all zeros (no moves known)."""

    def __init__(self, catalog, owner_side=0):
        from pokezero import showdown as SD
        cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_OFFSET + i) for i in range(4)]
        cols += [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + i) for i in range(4)]
        cols.append(SD.v4_numeric_index(SD.NUMERIC_REVEALED_MOVE_COUNT))
        self.width = max(cols) + 1
        self.cat_width = SD.CATEGORY_BELIEF_MOVE_OFFSET + 4

    def reset(self, **kwargs):
        pass

    def feed(self, segment):
        pass

    def encode(self, request, owner_side=0):
        import numpy as np
        return {'numeric_features': np.zeros((7, self.width)), 'categorical_ids': np.zeros((7, self.cat_width), dtype=int)}


class AdapterLegRefusalTests(unittest.TestCase):
    CATALOG = SimpleNamespace(self_moves=SimpleNamespace(
        moves=SimpleNamespace(move_id=lambda name: 0),
        device=SimpleNamespace(max_pp=[56], category=[3])))

    @staticmethod
    def _result():
        return {'boundaries': [{'request': REQUEST, 'raw_line': 0, 'line': 0}],
                'raw_lines': ['|request|' + json.dumps(REQUEST)], 'lines': ['|turn|1']}

    def _leg(self, units, readers):
        results = {R.assignment_key(t, a): self._result() for t, a in units}
        with mock.patch('pokezero.recorded_encoder_runner.JaxRecordedAdapter', _FakeAdapter):
            return R.adapter_leg(units, results, self.CATALOG, readers, lambda key: 0, lambda request: True)

    @staticmethod
    def _empty(lines, request, maximum_pp):
        return {}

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
        def knows_a_move(lines, request, maximum_pp):
            return {'venomoth': (['tackle'], [10])}
        leg = self._leg([('T', ())], {'own_moves': knows_a_move, 'wire': knows_a_move})
        self.assertEqual(leg['refusals'], ['REFUSE_ADAPTER_EQUIVALENCE'])


class InputRefusalTests(unittest.TestCase):
    def test_input(self):
        out = Path(tempfile.mkdtemp())
        code, document = R.run('sets-not-a-pin', str(out / 'no-root'), out, identity_sha256=None, log=lambda *a: None)
        self.assertEqual((code, document['refusals']), (G.INPUT_REFUSED, ['REFUSE_INPUT']))


class ExpansionRefusalTests(unittest.TestCase):
    """The older expansion evaluation (diagnostic only, never qualifying): a defect in expansion is its own refusal."""

    def test_expansion_error(self):
        from tests import test_gpu_engine_a2_source_guard as V2
        real = G.expand

        def defective(template, assignment, *args):
            if assignment:                     # the identity expansion (the recorded example) still reproduces
                raise RuntimeError('expansion defect')
            return real(template, assignment, *args)

        with mock.patch.object(G, 'expand', side_effect=defective):
            code, document = V2.guard()
        self.assertEqual(code, G.REFUSE)
        self.assertIn('REFUSE_EXPANSION_ERROR', document['refusals'])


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

    def test_prerequisite(self):
        code, document = self._run(prerequisites={'status': 'failed'})
        self.assertEqual((code, document['refusals']), (G.REFUSE, ['REFUSE_PREREQUISITE']))


if __name__ == '__main__':
    unittest.main()
