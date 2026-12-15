"""Part 3's witnesses for the engine step's rules, as data (tests/replay_rule_witness.py runs them).

pursuit_faint_order, truant_state and hazard_ko_source_cleanup: each scenario in tests/fixtures/kernel_witness/ was
converted from a December-verified directed probe and recorded from the December simulator (its provenance names the
source probe, its sha256 and the case): the engine's inputs, the simulator's protocol log and the simulator's truth.
The registered runner runs the engine step on those inputs (no simulator); the registered observation reads the
consequences; the activation predicate states from the log that the rule fired. Each rule's control is a recorded
December scenario of the same rule where it does not fire: the predicate's near miss and the observation's
discriminating control.

grudge_source: a census over the admitted December set list (data/random-battles/gen3/sets.json at the verified
checkout, committed byte for byte under tests/fixtures/kernel_witness/), every role's whole movepool.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

from tests import replay_rule_witness as W

from tests.part3_kernel_engine import (attract_survives_spikes_ko, grudge_rows, observe_consequences,
                                      pursuit_bench_entry_first, run_probe_case, truant_repeat_trace_acts)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'tests' / 'fixtures' / 'kernel_witness'


def _sha(name):
    return hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest()


RULES = {
    # field: (witness scenario, control scenario (near miss and discriminating control), predicate, keys)
    'pursuit_faint_order': ('pursuit_faint_order.json', 'pursuit_faint_order.control.json', pursuit_bench_entry_first,
                            ('final_active', 'final_ended')),
    'truant_state': ('truant_state.json', 'truant_state.control.json', truant_repeat_trace_acts, ('trajectory_p1_pp',)),
    'hazard_ko_source_cleanup': ('hazard_ko_source_cleanup.json', 'hazard_ko_source_cleanup.control.json',
                                 attract_survives_spikes_ko, ('trajectory_attract',)),
}

for _field, (_witness, _control, _predicate, _keys) in RULES.items():
    W.register_runner(_field, f'part3.{_field}.run_probe_case', run_probe_case)
    W.register_observation(_field, f'part3.{_field}.consequences', observe_consequences, keys=_keys,
                           control=_control, control_sha256=_sha(_control))
    W.register_activation(_field, f'part3.{_field}.activation', _predicate, activating=_witness,
                          activating_sha256=_sha(_witness), inactive=_control, inactive_sha256=_sha(_control))


class KernelWitnessTests(unittest.TestCase):
    """The engine step against the December simulator's record, one scenario per rule."""

    @W.kernel_witness('pursuit_faint_order', scenario='pursuit_faint_order.json',
                      sha256='16fc5ef737168fcd8f1649b60521cca0c1b55617b400c77467a7912ffcd99243', runner='part3.pursuit_faint_order.run_probe_case',
                      observe='part3.pursuit_faint_order.consequences', activation='part3.pursuit_faint_order.activation')
    def test_pursuit_faint_order(self):
        pass

    @W.kernel_witness('truant_state', scenario='truant_state.json', sha256='15debe48f4bcd05e704f2c2c637ec5b9cf547fb7a786a451a925c18dafd0a16b',
                      runner='part3.truant_state.run_probe_case', observe='part3.truant_state.consequences',
                      activation='part3.truant_state.activation')
    def test_truant_state(self):
        pass

    @W.kernel_witness('hazard_ko_source_cleanup', scenario='hazard_ko_source_cleanup.json', sha256='6eba739ee55fba4a587dbf138f40265faf9924478a8fd9d26fc66404aabc42d4',
                      runner='part3.hazard_ko_source_cleanup.run_probe_case',
                      observe='part3.hazard_ko_source_cleanup.consequences',
                      activation='part3.hazard_ko_source_cleanup.activation')
    def test_hazard_ko_source_cleanup(self):
        pass


# ---- grudge_source: the admitted December set list cannot carry Grudge ---------------------------------------------

GRUDGE_SOURCE = 'tests/fixtures/kernel_witness/gen3-sets-24c80eef.json'
GRUDGE_POSITIVE = 'tests/fixtures/kernel_witness/gen3-sets-grudge-positive.json'
W.register_census_query('grudge_source', 'part3.grudge_source.rows', grudge_rows, positive=GRUDGE_POSITIVE,
                        positive_sha256=hashlib.sha256((ROOT / GRUDGE_POSITIVE).read_bytes()).hexdigest(),
                        expected_row=['banette', 'Grudge Control'])


class GrudgeSourceCensus(unittest.TestCase):
    @W.kernel_census('grudge_source', source=GRUDGE_SOURCE,
                     sha256='cffa624ce30795754307b805a81ca65736c3de1416cd96dc6ff1c02c1cbfaa19',
                     query='part3.grudge_source.rows')
    def test_grudge_source(self):
        pass


if __name__ == '__main__':
    unittest.main()
