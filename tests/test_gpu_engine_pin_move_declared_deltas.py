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

    def test_every_declared_file_is_checked_here(self):
        checked = {'gpu_engine/engine_status_residual_callbacks.py', 'gpu_engine/engine_lifecycle_event_device.py'}
        self.assertEqual(set(DECLARED), checked)

    def test_an_undeclared_byte_fails(self):
        path = 'gpu_engine/engine_status_residual_callbacks.py'
        current = (ROOT / path).read_bytes()
        self.assertNotEqual(current + b'\n', expected_bytes(path))
        self.assertNotEqual(current.replace(b'resolveFaints:Battle', b'resolveFaints :Battle', 1), expected_bytes(path))
        path = 'gpu_engine/engine_lifecycle_event_device.py'
        current = (ROOT / path).read_bytes()
        self.assertNotEqual(current.replace(b'return is_pressure_rule(value)', b'return True', 1), expected_bytes(path))
        self.assertNotEqual(current.replace(b'or value is None', b'or value is None or True', 1), expected_bytes(path))


if __name__ == '__main__':
    unittest.main()
