"""Pin and cross-rule guards for the switch-in kernel witnesses, moved verbatim out of the switch-in witness module.

The witnesses, WITNESS_SPECS and every helper these guards use stay in
tests/test_replay_rule_switch_in_kernel_witnesses.py, which is outside the component glob so it is imported once,
under its canonical name. This module imports it canonically (tests.-qualified) and takes only non-TestCase names
from it.
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from gpu_engine import effect_probe as probe
from tests import _kernel_witness_tape as kwt
from tests import replay_rule_witness as witness
from tests.test_replay_rule_switch_in_kernel_witnesses import (
    EXPECTED_TAPE_GENERATION,
    ROOT,
    WITNESS_SPECS,
    _ACTIVATIONS,
    assert_record_generation,
    run_kernel_probe,
    verify_source_probe,
)


# ---- pin and cross-rule guard tests ---------------------------------------------------------------------------

class ProbePinGuardTests(unittest.TestCase):
    """Fixture digests, source-probe sha256 pins, data-only checks, and cross-rule activation refusal."""

    def test_pinned_probes_match_recorded_digests(self):
        from tests import replay_rule_enrolment as table
        for field, (w_file, w_sha, c_file, c_sha, i_file, i_sha) in WITNESS_SPECS.items():
            with self.subTest(field=field):
                entry = table.KERNEL_WITNESSES[field]
                self.assertEqual(entry[:2], (w_file, w_sha))
                w_sc = witness.load_scenario(w_file, w_sha)
                self.assertEqual((w_sc['field'], w_sc['value']), (field, entry[2]))
                verify_source_probe(w_sc['provenance']['source_probe'], w_sc['provenance']['source_probe_sha256'])
                c_sc = witness.load_scenario(c_file, c_sha)
                self.assertEqual(c_sc['field'], field)
                verify_source_probe(c_sc['provenance']['source_probe'], c_sc['provenance']['source_probe_sha256'])
                i_sc = witness.load_scenario(i_file, i_sha)
                self.assertEqual(i_sc['field'], field)
                verify_source_probe(i_sc['provenance']['source_probe'], i_sc['provenance']['source_probe_sha256'])

    def test_probe_digest_mismatch_is_refused(self):
        w_file, w_sha, *_ = WITNESS_SPECS['white_herb_entry_drop']
        sc = witness.load_scenario(w_file, w_sha)
        relpath = sc['provenance']['source_probe']
        expected = sc['provenance']['source_probe_sha256']
        with tempfile.TemporaryDirectory(prefix='kernel-witness-pin-') as tmp:
            copy_path = Path(tmp) / relpath
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            copy_path.write_bytes((ROOT / relpath).read_bytes() + b'\n')
            with self.assertRaisesRegex(AssertionError, 'source probe sha256'):
                verify_source_probe(relpath, expected, root=Path(tmp))

    def test_activation_predicates_refuse_every_other_rules_scenario_and_near_miss_and_empty(self):
        loaded = {f: witness.load_scenario(s[0], s[1]) for f, s in WITNESS_SPECS.items()}
        for target_field, spec in WITNESS_SPECS.items():
            predicate = _ACTIVATIONS[target_field]
            self.assertIs(predicate([]), False)
            inactive = witness.load_scenario(spec[4], spec[5])
            self.assertIs(predicate(list(inactive['log'])), False)
            for source_field, sc in loaded.items():
                with self.subTest(predicate=target_field, scenario=source_field):
                    self.assertIs(predicate(list(sc['log'])), target_field == source_field)

    def test_every_replayed_tape_has_its_familys_expected_generation(self):
        """The witness and the observation control are the scenarios run_kernel_probe replays. Every step of both has
        its family's expected generation in EXPECTED_TAPE_GENERATION (five re-recorded families pre_crit_third, the two
        retained families historical; freeze ruling B.1), by assert_record_generation, and each has a step."""
        self.assertEqual(set(EXPECTED_TAPE_GENERATION), set(WITNESS_SPECS))
        self.assertEqual(sorted(EXPECTED_TAPE_GENERATION.values()), ['historical'] * 2 + ['pre_crit_third'] * 5)
        for field, (w_file, w_sha, c_file, c_sha, _i_file, _i_sha) in WITNESS_SPECS.items():
            for role, name, sha in (('witness', w_file, w_sha), ('control', c_file, c_sha)):
                with self.subTest(field=field, role=role):
                    assert_record_generation(name, witness.load_scenario(name, sha), EXPECTED_TAPE_GENERATION[field])

    def test_a_mixed_or_incomplete_generation_record_fails_the_inventory(self):
        """Negative controls for the inventory. One step of a re-recorded record reverted to the historical generation
        makes the record mixed, and the same per-record assertion the inventory uses rejects it; a record without a
        step is rejected by it too; a step lacking only one of the pair is an unknown generation; a step lacking the
        pair and effect is an incomplete predecessor."""
        import copy
        from gpu_engine import transition

        def generation(st_in):
            return kwt.tape_generation([st_in['tape']], [st_in['aux']], transition, probe)

        w_file, w_sha = WITNESS_SPECS['simultaneous_weather'][:2]
        expected = EXPECTED_TAPE_GENERATION['simultaneous_weather']
        record = witness.load_scenario(w_file, w_sha)
        assert_record_generation(w_file, record, expected)
        steps = record['inputs']['kwargs']['cases'][0]['steps']
        self.assertEqual({generation(st_in) for st_in in steps}, {'pre_crit_third'})

        mixed = copy.deepcopy(record)
        mixed_steps = mixed['inputs']['kwargs']['cases'][0]['steps']
        for name in ('random_power', 'residual_ties'):
            del mixed_steps[0]['tape'][name]
        self.assertEqual({generation(st_in) for st_in in mixed_steps}, {'historical', 'pre_crit_third'})
        with self.assertRaisesRegex(AssertionError, 'tape generation is historical, expected pre_crit_third'):
            assert_record_generation(w_file, mixed, expected)

        empty = copy.deepcopy(record)
        empty['inputs']['kwargs']['cases'][0]['steps'] = []
        with self.assertRaisesRegex(AssertionError, 'no replayed step'):
            assert_record_generation(w_file, empty, expected)

        for drop, pattern in ((('random_power',), 'unknown tape generation'),
                              (('residual_ties',), 'unknown tape generation'),
                              (('random_power', 'residual_ties', 'effect'), 'incomplete predecessor tape')):
            broken = copy.deepcopy(steps[0])
            for name in drop:
                del broken['tape'][name]
            with self.subTest(drop=drop), self.assertRaisesRegex(witness.WitnessError, pattern):
                generation(broken)

    def test_decorator_refuses_callables_in_witness_data(self):
        with self.assertRaises(witness.WitnessError):
            witness.kernel_witness(
                'white_herb_entry_drop',
                scenario='white_herb_entry_drop.json',
                sha256=WITNESS_SPECS['white_herb_entry_drop'][1],
                runner=run_kernel_probe,
                observe='observe_white_herb_entry_drop',
                activation='activated_white_herb_entry_drop',
            )


if __name__ == '__main__':
    unittest.main()
