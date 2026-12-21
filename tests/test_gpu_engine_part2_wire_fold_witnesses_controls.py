"""The rules= signature checks on public_switch_evidence, moved verbatim out of the part-2 wire-fold module.

The witness and the shared fixture stay in tests/test_replay_rule_part2_wire_fold_witnesses.py, which is outside the
component glob so it is imported once, under its canonical name. This module imports it canonically (tests.-qualified)
and takes only non-TestCase names from it.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from gpu_engine import public_switch_evidence
from pokezero import replay_rules as rr
from tests.test_replay_rule_part2_wire_fold_witnesses import _FIXTURE


class SwitchEvidenceRulesSignatureTests(unittest.TestCase):
    """Equivalence and refusal checks for the rules= signature addition on public_switch_evidence."""

    def test_rules_record_and_simulator_revision_are_bitwise_identical_at_both_revisions(self):
        source, species, abilities = _FIXTURE['source'], _FIXTURE['species'], _FIXTURE['abilities']
        for rev in rr.DESCRIBED_REVISIONS:
            record = rr.described_rules(rev)
            with self.subTest(revision=rev[:8]):
                self.assertEqual(
                    public_switch_evidence.queues_without_trigger(rev),
                    public_switch_evidence.queues_without_trigger(rules=record),
                )
                by_rev = public_switch_evidence.compile_switch_evidence(
                    source, species, abilities, simulator_revision=rev
                )
                by_rules = public_switch_evidence.compile_switch_evidence(
                    source, species, abilities, rules=record
                )
                self.assertEqual(by_rev._fields, by_rules._fields)
                for field_name in by_rev._fields:
                    np.testing.assert_array_equal(
                        np.asarray(getattr(by_rev, field_name)),
                        np.asarray(getattr(by_rules, field_name)),
                        err_msg=f'{rev[:8]} field {field_name}',
                    )

    def test_passing_both_neither_or_unauthenticated_rules_refuses(self):
        source, species, abilities = _FIXTURE['source'], _FIXTURE['species'], _FIXTURE['abilities']
        apr, dec = rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION
        for rev, record in ((apr, rr.described_rules(apr)), (apr, rr.described_rules(dec)),
                            (dec, rr.described_rules(apr)), (dec, rr.described_rules(dec))):
            with self.subTest(both=(rev[:8], record.revision[:8])):
                with self.assertRaises(ValueError):
                    public_switch_evidence.queues_without_trigger(rev, rules=record)
                with self.assertRaises(ValueError):
                    public_switch_evidence.compile_switch_evidence(
                        source, species, abilities, simulator_revision=rev, rules=record
                    )
        with self.assertRaises(ValueError):
            public_switch_evidence.queues_without_trigger()
        with self.assertRaises(ValueError):
            public_switch_evidence.compile_switch_evidence(source, species, abilities)
        forged = SimpleNamespace(
            revision=apr,
            entry_ability_after_hazard_ko=rr.described_rules(apr).entry_ability_after_hazard_ko,
        )
        with self.assertRaises(rr.ReplayRuleError):
            public_switch_evidence.queues_without_trigger(rules=forged)
        with self.assertRaises(rr.ReplayRuleError):
            public_switch_evidence.compile_switch_evidence(source, species, abilities, rules=forged)


if __name__ == '__main__':
    unittest.main()
