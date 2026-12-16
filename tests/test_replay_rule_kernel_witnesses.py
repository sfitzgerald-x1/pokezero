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
                      sha256='49737f77e5ffa3199dc0970df585ab56aa05115fcb83e4c90590e36a8a7bf702', runner='part3.pursuit_faint_order.run_probe_case',
                      observe='part3.pursuit_faint_order.consequences', activation='part3.pursuit_faint_order.activation')
    def test_pursuit_faint_order(self):
        pass

    @W.kernel_witness('truant_state', scenario='truant_state.json', sha256='705ca4786c31aa56c137108b3ac72565e7f45bc6965d6327da480f27e8105517',
                      runner='part3.truant_state.run_probe_case', observe='part3.truant_state.consequences',
                      activation='part3.truant_state.activation')
    def test_truant_state(self):
        pass

    @W.kernel_witness('hazard_ko_source_cleanup', scenario='hazard_ko_source_cleanup.json', sha256='14f650cfd65cf892ed5137da093931752aa1b40e61136300878454dd41c69a17',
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
    ('phazing_case.attract_failures_phaze.0.json', '401d0ef00dbdbfc1f71ee12636fd770bfe72aa93c55695a8baa052fca5be1865'),
    ('phazing_case.forecast_roar_drag.0.json', 'd380b89f3d5c4dc86a1ba4ce3f490d780835cee0a772afe5d7fc60ec4e048674'),
    ('phazing_case.hyperbeam_roar.0.json', '70885c15f37fa26ba1d0cecd6e2f74db58ade187eb5f06ca40e8a0fdec0b2e8f'),
    ('phazing_case.hyperbeam_roar_distinct.0.json', '63d461e3e10575d45dece59c1d67a4de3b1d9793faa7ea710fa1a063521dd9e7'),
    ('phazing_case.natcure_drag.0.json', '7027942ce3d58a2fa32a58a009e32f18d434f66c2842da9e319c4d70273eeb1b'),
    ('phazing_case.pin_attract_drag_control_entrant_survives.0.json', 'c042a6129fb968f70dc19a3ad3f7b344279911428c10e9807dbb39125cd03efc'),
    ('phazing_case.pin_attract_drag_control_entrant_survives.1.json', 'f9eebfab822f6ed9e0345fb61a79fc74a90bf7db7a069bbf8d45d568470f1959'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.0.json', '1a531c3ea16ee6935e22d3fc7b360c7f48a1963ac3d8b3f5c9bc1474613e221d'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.1.json', 'a232ab8204965d7a17e7c518f8fa896e102dcb9eca743298b1832bad762e2e81'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.2.json', '4da7b36829bef56dd826f93fab68ffc32ae26ae51fe0e30feaacaa35ca46aa9b'),
    ('phazing_case.pin_n14_dragin_equal_speed_cleared_speed_stage.3.json', '36d64ac47f6692222e3e8b96c12db53e7d9685aed344f3d28eb26bf3811e0984'),
    ('phazing_case.pin_n14_dragin_equal_speed_fresh_swiftswim.0.json', 'c79efc3b9db60f256d8332c226b2a4e37a0de7177fc24609ddc9554aa1cf4d47'),
    ('phazing_case.pin_n14_dragin_equal_speed_fresh_swiftswim.1.json', 'c4be473e18c43269c519efa61de96cc7e3502c95b6e776add7534e787ce2f644'),
    ('phazing_case.pin_n14_dragin_equal_speed_paralysed_returning.0.json', '35fc7fb6e5e514ec1574b90972032b0f6b530ced0253978b0fc7fb877eed3e15'),
    ('phazing_case.pin_n14_dragin_equal_speed_paralysed_returning.1.json', '6012f8784217e3ab35cd876fcd28f4e08d29c39ba8919f6a98886c022e1170c2'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.0.json', 'be7ca8b98a6158cb7a52798e37839729148dfe68c84b978717cefbf80b226334'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.1.json', '6b1bebd1a74db9d59cacf5942cfaa184bb4fad8c844a88c74e93b015f09a45b2'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.2.json', '6dd0e8fe47f4e8b8e2a77cb6215487ebb2d69f05cb570d764d1db6c7c402ebcd'),
    ('phazing_case.pin_n14_dragin_equal_speed_previously_active.3.json', '55e4d1e7b38331fe5b008be735e0555fb87e48147c0bcdc5a8bec23d383a33fe'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.0.json', '13b71618080a24dbbaf9a461bd99118329935e625b017dac8f1f9394e877ae25'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.1.json', '1e0c55cf33d1507d1ad79d11d14029088c2dace06a3c32d9cb5dfc543bf34860'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.2.json', '7ce601395261cfdc138b2c7f3b99ecd28538074ea2484fc8673fccc7db64222b'),
    ('phazing_case.pin_n14_dragin_equal_speed_resumed_baton.3.json', '3bc209263f3f72dec62b1dc7c59bec3f946047894a280ca1f5392ce16ed3d064'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.0.json', 'f91ec09aa5bbe8e8d23f7cd3eec3e70998c7204bbe918b3fdf45dbd2b9d43ed7'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.1.json', '909f53643aa6051b9f9e899d10b490c76f2b0ed706db5f5566300d8f24ec3ed9'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.2.json', '00554e2d463bd3933b4e76ed6add2a3922883ed986390f50f197e7de7f76d0d6'),
    ('phazing_case.pin_n14_dragin_equal_speed_same_turn_voluntary_switch.3.json', '3d88d4d0d2edd24a989d28dbb23a197319c7feca67514bc89e03e55cfb6ee321'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.0.json', 'a870e16b2af533fc7ed9f3f4aea38c1b0fa0088c816eb6c07e5ea3c58f880082'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.1.json', '16bcb5c61f5194b9c7076fdb7be1804c0a0fbe55f2e80e6705a65db1e1c4be2f'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.2.json', '5d554f386b702f33c7ae088d72f2b032f2ab5cc1ed55c44a7563ac7308944ebb'),
    ('phazing_case.pin_n14_dragin_equal_speed_whirlwind.3.json', '860c6400b79fc5aaaa785efa23962c7b48f143f5db221dd63e71c9c1c30bd751'),
    ('phazing_case.pin_n1_wh_drag_intimidate.0.json', '6f5db93185367b8d4f503dcdfc277e2443b70b17f5dd3ef1d7929de7f26dcd67'),
    ('phazing_case.pin_srcclean_leechseed_drag_control_entrant_survives.0.json', 'b00c9d47e9d49dc4292dc6f68f1d7bc24ce3627e65ea990926c3eaa5caffbbe5'),
    ('phazing_case.pin_srcclean_leechseed_drag_spikes_ko_source_returns.0.json', '71f0d8e8e94ecc860c90a67ce73a5a8d0dde9cc275c268e1c0f190a6edd8b786'),
    ('phazing_case.pin_srcclean_meanlook_drag_control_entrant_survives.0.json', '8e6b192de52cfda2f5ba5f421560da95f328dc7d7732197fbe13735c67641a33'),
    ('phazing_case.pin_srcclean_meanlook_drag_spikes_ko_source_returns.0.json', '91dbc9404e942b17d9a4b7c75072a3a174bfa2f4cacf7f900d4684afff0b4252'),
    ('phazing_case.pin_srcclean_wrap_drag_control_entrant_survives.0.json', '5d3309fb8bb3fa57026ee06e527cdada40f99c40f3d7df66df7fb301ed6c2c1f'),
    ('phazing_case.pin_srcclean_wrap_drag_spikes_ko_source_returns.0.json', '0ea0eb23375c4d680dac8af58bde57710bc63d8c36ea6a44ba4a219d01d5d426'),
    ('phazing_case.spikes_drag_back_faint.0.json', '02dfe9e6a3e46ed9b60b3af23aecb27ee907e921035d8b3d9584940a75323ff0'),
    ('phazing_case.spikes_drag_nonproc.0.json', 'b1d7fd1fc9f5c93e44ee3ce406fcff28c422260dfbe5ce04369ca29f4dab697b'),
    ('phazing_case.transform_roar.0.json', 'a97b047f3e9e0f93eb6a73dd80a33be4788aff492274cdb82e238e599de98255'),
    ('phazing_case.wrap_trapper_dragged_back.0.json', '7ea2280c9bd63bbe7ef40eeb0e57324c7d17bbab63dea048b098485e8f20e319'),
    ('phazing_case.wrap_trapper_dragged_back_distinct.0.json', '006fe6580fa374706f8f51e8502dc4c74c70950a04b164bb31fe7be963ad8ed9'),
)
PHAZING_CONTROLS = (
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns.0.json', 'f33ab0f250fcbe0c78ae7fe8cbc580d11ddb7edb2f775820fdec84130651ead2'),
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns.1.json', 'aff9db2fcf192086ba4c8e78b1863c9ca0273f1aeb16c4d2f2552e00629da4c5'),
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns_first_seat.0.json', '58457eb0c40e09ee615b5d89bc059028a85854a5fb397de395c6672f99808e8b'),
    ('phazing_control.pin_attract_drag_spikes_ko_source_returns_first_seat.1.json', '378070f7bb1e82cda00b94fb31f0ef70df038fcaec2afc0687a9f9e096cf1038'),
)
W.register_runner('phazing_switch_in', 'part3.phazing_switch_in.run_probe_case', run_probe_case)
# The observation's control: one December recording of a drag case (natcure_drag, case 0), with its own outcome on
# every phazing key; the runner and extractor must reproduce it, and it differs from the first coincident case.
PHAZING_OBSERVATION_CONTROL = ('phazing_switch_in.control.json',
                               '92acc480e67e7f9ffeb37c1966f90a3f341baa714e87aac86898b8c4ddb8e9a3')
W.register_observation('phazing_switch_in', 'part3.phazing_switch_in.consequences', observe_consequences,
                       keys=PHAZING_KEYS, control=PHAZING_OBSERVATION_CONTROL[0],
                       control_sha256=PHAZING_OBSERVATION_CONTROL[1])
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
                         admitted_format={'id': 'gen3randombattle', 'source': 'config/formats.ts',
                                          'sha256': '91cc9fa1236bcb6fe0d98942d7b4db7af86bdaaa87f41c5449f91fcd5092d9e9'})
    def test_phazing_switch_in(self):
        pass


class ExactObservationTests(unittest.TestCase):
    """Observed engine values are read exactly: a fractional observation is refused, never rounded or truncated into a
    match (a 0.25 where the recording says 0 must fail the comparison, not pass it)."""

    def test_a_fractional_observation_is_refused_not_cast(self):
        import numpy as np
        from tests import part3_kernel_engine as K
        for value in (np.float32(0.25), np.float64(0.0), 0.25, np.array([1, 2])):
            with self.subTest(value=value):
                with self.assertRaises(AssertionError):
                    K.exact_int(value)
        for value in (np.float32(0.25), np.int32(2), 0.5, 'true'):
            with self.subTest(flag=value):
                with self.assertRaises(AssertionError):
                    K.exact_bool(value)
        for value in (1, 'true', 0.0):
            with self.subTest(recorded=value):
                with self.assertRaises(AssertionError):
                    K.json_flag(value)
        self.assertEqual((K.exact_int(np.int32(5)), K.exact_bool(np.bool_(True)), K.exact_bool(np.int8(0)),
                          K.json_flag(None), K.json_flag(True)), (5, True, False, False, True))

    def test_a_fractional_engine_view_fails_the_projection(self):
        import numpy as np
        from tests import part3_kernel_engine as K
        view = dict(active=np.array([0, 0]), hp=np.array([[0.25] + [0.0] * 5, [10.0] * 6]),
                    pp=np.zeros((2, 6, 4), np.int32), boosts=np.zeros((2, 6, 7), np.int32),
                    status=np.zeros((2, 6), np.int32), volatile=np.zeros((2, 6), np.int32), done=np.bool_(False))
        with self.assertRaises(AssertionError):
            K.project_view(view)
        view['hp'] = np.array([[0] * 6, [10] * 6], np.int32)
        self.assertEqual(K.project_view(view)['sides'][0]['hp'], 0)


class PhazingObservationControlTests(unittest.TestCase):
    """The phazing observation's control is a December recording of this rule with all three phazing keys, and it is
    not vacuous: on those keys it differs from at least one coincident case (the first), so a constant runner or
    extractor cannot pass both the cases and the control."""

    def test_the_registered_observation_selects_the_single_recording_control(self):
        binding = W._BINDINGS[('observation', 'phazing_switch_in', 'part3.phazing_switch_in.consequences')]
        keys, control, control_sha256 = binding.meta
        self.assertEqual(keys, PHAZING_KEYS)
        self.assertEqual((control, control_sha256), PHAZING_OBSERVATION_CONTROL)
        self.assertNotIn(control, [name for name, _ in PHAZING_CASES])
        self.assertNotIn('records', W.load_scenario(control, control_sha256))

    def test_the_control_is_a_december_phazing_recording_with_every_key(self):
        control = W.load_scenario(*PHAZING_OBSERVATION_CONTROL)
        self.assertEqual(control['field'], 'phazing_switch_in')
        self.assertEqual(control['revision'], '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7')
        self.assertEqual(control['provenance']['probe_status_at_recording'], 'EXACT')
        self.assertTrue(set(PHAZING_KEYS) <= set(control['outcome']))
        self.assertTrue(control['log'])

    def test_the_control_discriminates_from_a_coincident_case(self):
        control = W.load_scenario(*PHAZING_OBSERVATION_CONTROL)
        first = W.load_scenario(*PHAZING_CASES[0])
        december = first['records']['24c80eefdadc02bbcac1d3a3e69c9f89dad244f7']['outcome']
        self.assertNotEqual(control['outcome']['trajectory_active'], december['trajectory_active'])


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


class SpikesAssociationTests(unittest.TestCase):
    """attract_survives_spikes_ko associates a faint with Spikes by the fainting Pokemon's own damage event."""

    def test_the_association_is_by_identity_and_event_not_line_position(self):
        damage = '|-damage|p1a: Shedinja|0 fnt|[from] Spikes'
        faint = '|faint|p1a: Shedinja'
        acts = ['|-activate|p2a: Skarmory|move: Attract|[of] p1a: Clefable']
        base = ['|switch|p1a: Shedinja|Shedinja, L75|1/1', damage, faint] + acts
        self.assertTrue(attract_survives_spikes_ko(base))
        # lines between the damage and the faint (a wall-clock line, upkeep, anything) do not change the answer
        padded = base[:2] + ['|t:|1', '|', '|upkeep', '|-message|x', '|t:|2'] + base[2:]
        self.assertTrue(attract_survives_spikes_ko(padded))
        # Spikes damage to ANOTHER Pokemon just before an unrelated faint is not this faint's cause
        other = ['|switch|p1a: Shedinja|Shedinja, L75|1/1', '|-damage|p2a: Skarmory|0 fnt|[from] Spikes',
                 '|-damage|p1a: Shedinja|0 fnt', faint] + acts
        self.assertFalse(attract_survives_spikes_ko(other))
        # Spikes damage that does not knock out, then a later faint from something else, is not a Spikes KO
        chip = ['|switch|p1a: Shedinja|Shedinja, L75|1/1', '|-damage|p1a: Shedinja|1/2|[from] Spikes',
                '|-damage|p1a: Shedinja|0 fnt|[from] psn', faint] + acts
        self.assertFalse(attract_survives_spikes_ko(chip))
        # an Attract end between the faint and the act means an Update ran: no survival
        ended = base[:3] + ['|-end|p2a: Skarmory|Attract'] + acts
        self.assertFalse(attract_survives_spikes_ko(ended))
