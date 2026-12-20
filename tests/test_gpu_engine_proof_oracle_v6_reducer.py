"""The proof oracle's decisive cases through the v6 reader-parity reducer itself (RealReducerTests).

Moved verbatim from tests/test_gpu_engine_proof_oracle.py (RealReducerTests, with its skip condition). It imports
pokezero.v6_reader_parity, which exists only where src/pokezero/v6_reader_parity.py is in the tree (the v6 branch), so
on main it skips by design. This module is a manual nightly exclusion (tests/gpu_component_nightly_exclusions.json;
the reason is in tests/guard_crosswalk.json): the strict light tier never selects it. The authored transcripts,
requests and readers come from tests/test_gpu_engine_proof_oracle.py; the oracle itself never imports pokezero.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_proof_oracle_v6_reducer
"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_engine import proof_oracle as po
from test_gpu_engine_proof_oracle import F, HP, LOG_A, P1_TEAM, agreeing_readers, request, set_all, view


ROOT = Path(__file__).resolve().parents[1]
REDUCER = ROOT / 'src' / 'pokezero' / 'v6_reader_parity.py'


@unittest.skipUnless(REDUCER.is_file(), 'the reader-parity reducer is not in this tree yet')
class RealReducerTests(unittest.TestCase):
    """The decisive cases through the reducer itself (imports pokezero; the oracle never does)."""

    def setUp(self):
        from pokezero import v6_reader_parity as rp
        self.rp = rp

    def parity(self, cases):
        rp = self.rp
        return rp.ReaderParity(source_bindings={name: 'test:' + name for name in rp.READERS + (rp.ORACLE,)},
                               cases=cases)

    def metadata(self, case_id):
        meta = dict(step_id='step-1', lane_id='lane-1', lane_kind='scripted', step_group='group-1', owner_side=0,
                    turn=2, first_mover=None, owning_prefix_sha256='a' * 64, own_request_sha256='b' * 64,
                    contract_version='v5', table_selection_sha256='c' * 64, hidden_state_sha256='d' * 64,
                    case_ids=[case_id])
        key = self.rp.comparison_key(meta)
        meta['reader_input_keys'] = {name: key for name in self.rp.READERS}
        return meta

    def targeted_case(self):
        rp = self.rp
        return rp.ParityCase('pv3.t1_targeted', 'PV3', 'scripted', 'T1 targeted oracle facts',
                             facts=tuple(rp.OracleFact(**fact) for fact in po.parity_facts()))

    def test_three_readers_agreeing_on_a_wrong_value_fail(self):
        rp = self.rp
        truth = view(0, LOG_A, request('p1', P1_TEAM), exact_state=True).view
        control = self.parity((self.targeted_case(),))
        self.assertTrue(control.add(metadata=self.metadata('pv3.t1_targeted'), readers=agreeing_readers(truth),
                                    oracle=truth))
        readers = agreeing_readers(truth)
        set_all(readers, 'numeric_features', (7, HP), F(29 / 48))
        parity = self.parity((self.targeted_case(),))
        self.assertFalse(parity.add(metadata=self.metadata('pv3.t1_targeted'), readers=readers, oracle=truth))
        for name in rp.READERS:
            self.assertTrue(parity.bad[((name, rp.ORACLE), 'numeric_features')][7, HP])
        for pair in rp.PAIRS:
            self.assertFalse(parity.bad[(pair, 'numeric_features')].any())

    def test_b07_whole_view_cases_are_preserved_and_refuse_a_targeted_oracle(self):
        rp = self.rp
        self.assertEqual(tuple(case.case_id for case in rp.CASES[:3]), po.B07_WHOLE_VIEW_CASES)
        for case in rp.CASES[:3]:
            self.assertEqual((case.added_by, case.facts), ('B07', rp.V5_FULL_VIEW))
        self.assertEqual(dict(rp.FIELDS), dict(po.FIELDS))
        truth = view(0, LOG_A, request('p1', P1_TEAM), exact_state=True).view
        parity = self.parity(rp.CASES)
        self.assertFalse(parity.add(metadata=self.metadata('v5.scripted_lane'), readers=agreeing_readers(truth),
                                    oracle=truth))
        self.assertTrue(any(source == rp.ORACLE and reason.startswith('ORACLE_COVERAGE')
                            for source, reason in parity.refusals))


if __name__ == '__main__':
    unittest.main()
