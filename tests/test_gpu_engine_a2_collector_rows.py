"""The collector-row checks of the observation parity runner: tick comparison outside the actor's outputs, and the
suspended seat's findings from the runner's combined rows. Nightly (docs/ci.md)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpu_engine import a2_collector_rows as C

CASE = 'effect_probes/pin_n28_spikes_ko_suspended_request/base'


def frames(**changes):
    base = dict(requested=np.array([True, False]), trainable=np.array([True, False]),
                numeric_features=np.zeros((2, 29, 132), np.float32), probabilities=np.array([1.0, 0.0], np.float32),
                values=np.zeros(2, np.float32), actor_finite=np.array([True, True]), actor_indices=None)
    base.update(changes)
    return base


class CompareTests(unittest.TestCase):
    def test_identical_ticks_and_actor_outputs_ignored(self):
        self.assertEqual(C.compare_frames(frames(), frames(probabilities=np.array([0.5, 0.5], np.float32),
                                                           values=np.ones(2, np.float32),
                                                           actor_finite=np.array([False, True]))), [])

    def test_any_other_difference_is_reported_bitwise(self):
        numeric = np.zeros((2, 29, 132), np.float32); numeric[1, 3, 7] = -0.0
        found = C.compare_frames(frames(), frames(numeric_features=numeric))
        self.assertEqual([(d['field'], d['first']) for d in found], [('numeric_features', [1, 3, 7])])
        found = C.compare_frames(frames(), frames(trainable=np.array([True, True])))
        self.assertEqual([d['field'] for d in found], ['trainable'])
        self.assertEqual(C.compare_frames(frames(), frames(actor_indices=np.zeros(2)))[0]['kind'], 'presence')

    def test_rows_compare_outside_probabilities_and_values(self):
        row = dict(numeric_features=np.zeros((1, 29, 132), np.float32), owners=np.int32(1),
                   action_probabilities=np.float32(1), value_estimates=np.float32(0))
        other = dict(row, action_probabilities=np.float32(0.25), value_estimates=np.float32(0.5))
        self.assertEqual(C.compare_rows([row], [other]), [])
        self.assertEqual(C.compare_rows([row], [dict(row, owners=np.int32(0))])[0]['field'], 'owners')
        self.assertEqual(C.compare_rows([row], [])[0]['field'], 'row_count')


class SuspendedSeatTests(unittest.TestCase):
    ROWS = [dict(case=CASE, step=3, seat=1, sim_requested=False, sim_wait=True,
                 diffs=['requested', 'row_on_waiting_seat', 'trainable_on_unrequested_seat',
                        'opponent_target_on_unrequested_seat', 'learner_row_on_unrequested_seat']),
            dict(case=CASE, step=3, seat=0, sim_requested=True, sim_wait=False,
                 diffs=['opponent_target_on_unrequested_seat']),
            dict(case=CASE, step=2, seat=0, sim_requested=True, sim_wait=False, diffs=[]),
            dict(case='effect_probes/other/base', step=0, seat=1, sim_requested=False, diffs=['trainable_on_unrequested_seat'])]

    def test_findings_for_the_case_only(self):
        found = C.suspended_seat_findings(self.ROWS, CASE)
        self.assertEqual([(f['step'], f['seat']) for f in found], [(3, 1), (3, 0)])
        self.assertNotIn('requested', found[0]['diffs'])

    def test_command_line_exit_status(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'rows.jsonl')
            path.write_text(''.join(json.dumps(r) + '\n' for r in self.ROWS))
            self.assertEqual(C.main(['suspended', '--rows', str(path), '--case', CASE]), 1)
            path.write_text(json.dumps(self.ROWS[2]) + '\n')
            self.assertEqual(C.main(['suspended', '--rows', str(path), '--case', CASE]), 0)


if __name__ == '__main__':
    unittest.main()
