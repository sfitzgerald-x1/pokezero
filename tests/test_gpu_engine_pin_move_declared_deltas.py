"""Declared source deltas of the engine mechanics pin move, one independently executable check per file (git only).

Older composition tests bind whole files to a historical commit and stop at the first stale file, so a later file in the
same loop is never compared. Each check here stands alone: the file's bytes at the base this change branches from, plus
exactly the declared replacements (each found the declared number of times), equal the current bytes. Any other byte
change fails, and an earlier stale file cannot mask it.
"""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
# main where this change branches (its merge base with main).
BASE = '0c8cc9fa3ed20a89fe7d5f9c2fd101b880b5bbf6'

from gpu_engine_pin_move_deltas import DECLARED, apply_declared, show


def expected_bytes(path):
    return apply_declared(path, show(BASE, path))


class DeclaredDeltaTests(unittest.TestCase):
    def check(self, path):
        self.assertEqual((ROOT / path).read_bytes(), expected_bytes(path), path)

    def test_status_residual_callbacks_are_base_plus_declared_replacements(self):
        self.check('gpu_engine/engine_status_residual_callbacks.py')

    def test_lifecycle_event_device_is_base_plus_declared_replacements(self):
        self.check('gpu_engine/engine_lifecycle_event_device.py')

    def test_benchmark_capture_gap_census_is_base_plus_declared_replacements(self):
        self.check('gpu_engine/benchmark_capture_gap_census.py')

    def test_public_sleep_is_base_plus_declared_replacements(self):
        self.check('gpu_engine/public_sleep.py')

    def test_full_v4_event_device_is_base_plus_declared_replacements(self):
        # Gen 3 batch A3: the FULL writer's Trace copy schemas over every Gen 3 ability with a public id.
        self.check('gpu_engine/engine_full_v4_event_device.py')

    def test_every_declared_file_is_checked_here(self):
        checked = {
            'gpu_engine/engine_status_residual_callbacks.py',
            'gpu_engine/engine_lifecycle_event_device.py',
            'gpu_engine/benchmark_capture_gap_census.py',
            'gpu_engine/public_sleep.py',
            'gpu_engine/engine_full_v4_event_device.py',
        }
        self.assertEqual(set(DECLARED), checked)

    def _assert_targeted_mutation_fails(self, path, label, before, after):
        with self.subTest(path=path, mutation=label):
            current = (ROOT / path).read_bytes()
            self.assertEqual(current.count(before), 1)
            mutant = current.replace(before, after, 1)
            self.assertNotEqual(mutant, current)
            self.assertNotEqual(mutant, expected_bytes(path))

    def test_an_undeclared_byte_fails(self):
        with self.subTest(path='gpu_engine/engine_status_residual_callbacks.py', mutation='trailing_newline'):
            path = 'gpu_engine/engine_status_residual_callbacks.py'
            current = (ROOT / path).read_bytes()
            mutant = current + b'\n'
            self.assertNotEqual(mutant, current)
            self.assertNotEqual(mutant, expected_bytes(path))
        self._assert_targeted_mutation_fails(
            'gpu_engine/engine_status_residual_callbacks.py',
            'resolveFaints_whitespace',
            b'resolveFaints:Battle',
            b'resolveFaints :Battle',
        )
        self._assert_targeted_mutation_fails(
            'gpu_engine/engine_lifecycle_event_device.py',
            'pressure_rule_always_true',
            b'return is_pressure_rule(value)',
            b'return True',
        )
        self._assert_targeted_mutation_fails(
            'gpu_engine/engine_lifecycle_event_device.py',
            'nullable_holder_always_true',
            b'or value is None',
            b'or value is None or True',
        )
        self._assert_targeted_mutation_fails(
            'gpu_engine/benchmark_capture_gap_census.py',
            'seat_requests_requested_to_forced',
            b'return seat_requests(host,hp=hp,xp=np).requested',
            b'return seat_requests(host,hp=hp,xp=np).forced',
        )
        self._assert_targeted_mutation_fails(
            'gpu_engine/public_sleep.py',
            'disable_departure_refund',
            b'departure_refund=refund_at_departure(tables)',
            b'departure_refund=False',
        )
        self._assert_targeted_mutation_fails(
            'gpu_engine/public_sleep.py',
            'invalid_row_restores_state_not_original',
            b'output=jax.tree.map(lambda new,old:jnp.where(use.reshape((b,)+(1,)*(old.ndim-1)),new,old),output,original)',
            b'output=jax.tree.map(lambda new,old:jnp.where(use.reshape((b,)+(1,)*(old.ndim-1)),new,old),output,state)',
        )
        # Gen 3 batch A3: emptying either Trace copy vocabulary is an undeclared change.
        self._assert_targeted_mutation_fails(
            'gpu_engine/engine_lifecycle_event_device.py',
            'trace_public_vocabulary_emptied',
            b'normalize_id(n) in trace_callbacks.GEN3_TRACE_NAMES else 0',
            b'normalize_id(n) in () else 0',
        )
        self._assert_targeted_mutation_fails(
            'gpu_engine/engine_full_v4_event_device.py',
            'trace_names_emptied',
            b'trace_names=trace_callbacks.GEN3_TRACE_NAMES',
            b'trace_names={}',
        )


if __name__ == '__main__':
    unittest.main()
