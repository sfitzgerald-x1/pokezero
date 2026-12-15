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
import json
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


# ---- phazing_switch_in: the two values coincide on the admitted format (tests/fixtures/kernel_witness/
# phazing_switch_in.coincident.md, the proof); every recorded drag case agrees at both revisions on the rule's
# consequences, and the engine reproduces December's recording ---------------------------------------------------------

PHAZING_KEYS = ('trajectory_active', 'trajectory_p1_pp', 'trajectory_attract')
PHAZING_CASES = (
    ('phazing_case.attract_failures_phaze.0.json', '3b2bc89199e0a59bdc37a65c37609ef2ca4fa8f095cdad3f70e10695b647c524'),
    ('phazing_case.forecast_roar_drag.0.json', 'd4864593185cb9ed5cbc5080a627b84215743ecfb5f538b4495501a9c538b7a4'),
    ('phazing_case.hyperbeam_roar.0.json', '197e83e370f5b6a1e929de367850a6bf91c99d6406ce01987aaceb597ffc7086'),
    ('phazing_case.hyperbeam_roar_distinct.0.json', '17c377417c02ca66f5181b740aa0dda543b3b2cef587e5034d6ca6da1feb64d3'),
    ('phazing_case.natcure_drag.0.json', '1dcad20860a5958321317d70ed32a927bf864467f1f6733976894912f4401047'),
    ('phazing_case.pin_attract_drag_control_entrant_survives.0.json', '0deab140a624c6b559054e66ab657e2726de1fe302a6f80ae8bf69ff936a8cc4'),
    ('phazing_case.pin_attract_drag_control_entrant_survives.1.json', '938ea9721c87840b3adf8c1851d4747f2a23500cfcefa618a6a558cee531d482'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.0.json', '74d7a7bd61a843c8793557bc0827a84235a075251e32cc548d1f1cbf97e23d2f'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.1.json', '93235801e1e0fc034b35ce92b1b98cb6638176a33dabf3378dc31cb1351191bf'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.2.json', '1a1f8867430d0c8282fabbde27e4aff3a5ac20e26294b44ef71da4e012f8b412'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.3.json', 'a725a40194b5a262a7d50c468eb18f335e91621becf0d0c02f0b6a4a9af00ae5'),
    ('phazing_case.pin_n14_dragin_equal_speed_fresh_swiftswim.0.json', '4418a200af4bd50638013ac6aa03780772c035a163a5a37113ec89b17217fabb'),
    ('phazing_case.pin_n14_dragin_equal_speed_fresh_swiftswim.1.json', 'f66a25531cf47ec965d40ddc7903d6d189de7cb27a832eeaafbb35fad3789bc9'),
    ('phazing_case.pin_n14_dragin_equal_speed_paralysed_returning.0.json', 'd9455e0246bd6679e862d4376d8ed35a548b5db7a3263e697617ec4bc3f1e13c'),
    ('phazing_case.pin_n14_dragin_equal_speed_paralysed_returning.1.json', 'a24b9efda4799ede191fedc191a343451af35e6277cd70113e8ae1f9ca25b095'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.0.json', '49fafdeda49a6dcd8d62cb810ec1bb93854625332cbf55b387ba5178c0f44f9d'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.1.json', '4b59bbd3fbe9a4667f29406d3559487deba2ee1dbc66ecf742c548b67008c0f7'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.2.json', 'fb5548aa1c06bf2f414ba260556cdac277d544b0bd02eebadbbb647e7ffe4408'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.3.json', '53a25e9c0dfa37abdac3d3f5f0b660fb1f46902d97d422ee129d8fd81851379a'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.0.json', '3fbd14293181e4b2f92c2234b73293b732f71fa71e3277683c3259783e078aa5'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.1.json', 'de736017f70d9da70e7bd6443f2eea9e99e2508f7ccf43b569cee9c1bc45e27e'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.2.json', '7acb093b297e28ab9ee9771893e11b7b589bab523317942d6605970f5e9036a2'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.3.json', '976114bf2d6d6b2d3ef2553f74a5028020e376b673375a33ab1ffde424c707ba'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.0.json', '7d2a584de114c265ceda5ed33a30f5f90c5f71b404d81defe388ee902bfc7cbe'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.1.json', '0a103b3f213fd49ba85e652c9f716991d2b76076376a9b6c89959239d380fe99'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.2.json', 'fa393e6d29fecd66ebaf10083da5b8d92e0a2d8ebc6a0b4cdffb338589b3ecea'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.3.json', 'b9805a822b46b883a65c78c97530cb9d71ea70b1a140dfb7af19bfd6d6e81236'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.0.json', '53f915296df842b6c9dfedbe36f28f5564d936aaa5c1ab2fbd9c36ce46bcf219'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.1.json', '3abce310bbc583bda0bb12ac5ebcf7a93da29b8f8995bde6b84d7e8bc3f0aebe'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.2.json', '162528dbdd7488086ac8fa7e6304c952db1090c0ef516d315a80d7c06f1b2e45'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.3.json', '6e39cf1105becc40e54e61c60d0db00ba4e3361834d4abab85ec8842021edd58'),
    ('phazing_case.pin_n1_wh_drag_intimidate.0.json', 'c954bc2474dfa7d559f244be126276e72d338ea94e90cabaa1bbdfda1817ea85'),
    ('phazing_case.pin_srcclean_leechseed_drag_control_entrant_survives.0.json', '5ebe33b026856878c2cd1af808d3f5304530aea3bdb709fc4f0e0ce8eca4bf85'),
    ('phazing_case.pin_srcclean_leechseed_drag_spikes_ko_source_returns.0.json', '3cad59793897f5cc1ce9b89d535e89a557dd91b801bccaa9b4efb68cfb65d53f'),
    ('phazing_case.pin_srcclean_meanlook_drag_control_entrant_survives.0.json', '749852069fe73e2961eefbf53e57c18e471f1ad11b8f641673d920ab903cf460'),
    ('phazing_case.pin_srcclean_meanlook_drag_spikes_ko_source_returns.0.json', '44d4e6abdd1461beddecc8f5c9535c3b2bb93250f99371c8e2d5f4699abfd88d'),
    ('phazing_case.pin_srcclean_wrap_drag_control_entrant_survives.0.json', '719e42a0680476703b794623a09d8464f474f859f509c796d1cb251a2ffce759'),
    ('phazing_case.pin_srcclean_wrap_drag_spikes_ko_source_returns.0.json', '9df79c64d8422880f78f1dd18ac6b1c06f6b2e0df4d9024206fff23553d9a853'),
    ('phazing_case.spikes_drag_back_faint.0.json', 'd2461cf44a7aeaa376cabd0bb06e618a050c2f0efe605b45f5afb0a296617496'),
    ('phazing_case.spikes_drag_nonproc.0.json', '7d59d28a2ea64e594cf9c596ad4aec677018bdf0464f3c92a4448092b64d312a'),
    ('phazing_case.transform_roar.0.json', 'be61b58bfdb80b7e4490029c80606898a08aac25ba905c2928888f00a0d1a555'),
    ('phazing_case.wrap_trapper_dragged_back.0.json', '3d2475cbf935a5f6d645b0220592074a5196801696f0452b37862677ee9cc593'),
    ('phazing_case.wrap_trapper_dragged_back_distinct.0.json', 'aa92cda329fa0bcac8b85eb011f65114a768ce3087f7d5153297a01edbf3115e'),
)
PHAZING_CONTROLS = (
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns.0.json', '89a8551c8010ba207daf5dc0ae8ae6622a1f92852a2c2843a4bf0a7d0237f2cf'),
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns.1.json', '152a98689169251e75820ea9c1c220b2a96f1c2d304020d566aebe7271877895'),
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns_first_seat.0.json', '3ea6d7a03ba7257020db7646b1c1ac5d7129c329210d9f799fe5ab4a34296a8e'),
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns_first_seat.1.json', '6a1cd4ff6c7fb268b4e9ae61394fa43af19cc428849c998f789acc5ecb500134'),
)
W.register_runner('phazing_switch_in', 'part3.phazing_switch_in.run_probe_case', run_probe_case)
W.register_observation('phazing_switch_in', 'part3.phazing_switch_in.consequences', observe_consequences,
                       keys=PHAZING_KEYS, control=PHAZING_CASES[0][0], control_sha256=PHAZING_CASES[0][1])
PHAZING_PROOF = 'tests/fixtures/kernel_witness/phazing_switch_in.coincident.md'


class PhazingCoincident(unittest.TestCase):
    @W.kernel_coincident('phazing_switch_in', cases=PHAZING_CASES, controls=PHAZING_CONTROLS,
                         runner='part3.phazing_switch_in.run_probe_case', observe='part3.phazing_switch_in.consequences',
                         proof=PHAZING_PROOF, proof_sha256='88fc3cf65e7e3c7c1cfd3af42430f617a274897b47444520272f2a9a9253969c',
                         sources={'f76228a1354b5d0f307ca2d16101294ad3a2308b': {
                                      'sim/battle-actions.ts': 'd46d88f745059e40cda771beda7f834f6b1120a2ff73a68040aafbd0e89c39ba',
                                      'sim/battle.ts': 'b5958545c4539ca60aead0280f5eadad9e098777d38e0d56a50f143e22a5cc6d',
                                      'sim/battle-queue.ts': 'cf462e9d63fa1e910608329e11fb4e5ed8a8f8215392aee48ef541518b670590'},
                                  '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7': {
                                      'sim/battle-actions.ts': 'b9ccc12accdaa1189dcfdd6807c8d4a955756d46f8299ac9b0ab08edb38f7236',
                                      'sim/battle.ts': '1dce17358654dc2d0448468724666e0d703749d4cedb855412b137e5192afc09',
                                      'sim/battle-queue.ts': '029c257b2a8ef4ada6c96d63319b4d2290ad3f6b4ee168b18c232e4d05b98b87'}},
                         admitted_format={'id': '[Gen 3] Random Battle', 'source': 'config/formats.ts',
                                          'sha256': '91cc9fa1236bcb6fe0d98942d7b4db7af86bdaaa87f41c5449f91fcd5092d9e9'})
    def test_phazing_switch_in(self):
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
