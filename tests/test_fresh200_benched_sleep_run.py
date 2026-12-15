"""The fresh200 projection under the engine's sleep-refund rule (the registry's sleep_skipped_time_refund)."""
import unittest
from unittest import mock

from gpu_engine import fresh200_native_projector as projector


def values(*, status, skipped, hp, active=(0, 0)):
    return dict(status=[list(status[0]), list(status[1])], sleep_skipped=[list(skipped[0]), list(skipped[1])],
                hp=[list(hp[0]), list(hp[1])], active=list(active))


SLP = projector.ENGINE_STATUS['slp']


class BenchedSleepRunTests(unittest.TestCase):
    def test_a_benched_stored_run_is_refused_under_the_departure_rule(self):
        # 24c80eef (the engine's rule): a living benched sleeper has already been refunded, so a stored run can
        # only come from a witness on the re-entry rule.
        bad = values(status=([0, SLP], [0, 0]), skipped=([0, 1], [0, 0]), hp=([10, 10], [10, 10]))
        with self.assertRaisesRegex(ValueError, 'never refunds'):
            projector._benched_runs_admitted(bad)

    def test_active_fainted_and_unrefunded_states_are_admitted(self):
        for ok in (
            values(status=([SLP, 0], [0, 0]), skipped=([2, 0], [0, 0]), hp=([10, 10], [10, 10])),   # active keeps it
            values(status=([0, SLP], [0, 0]), skipped=([0, 1], [0, 0]), hp=([10, 0], [10, 10])),    # fainted member
            values(status=([0, SLP], [0, 0]), skipped=([0, 0], [0, 0]), hp=([10, 10], [10, 10])),   # refunded bench
        ):
            with self.subTest(ok=ok):
                projector._benched_runs_admitted(ok)

    def test_the_rule_is_read_from_the_registry(self):
        self.assertTrue(projector._engine_refunds_sleep_at_departure())
        bad = values(status=([0, SLP], [0, 0]), skipped=([0, 1], [0, 0]), hp=([10, 10], [10, 10]))
        with mock.patch.object(projector, '_engine_refunds_sleep_at_departure', return_value=False):
            projector._benched_runs_admitted(bad)   # an engine on the re-entry rule would refund it at entry


if __name__ == '__main__':
    unittest.main()
