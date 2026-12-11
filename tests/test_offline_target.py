"""Offline artifact bookkeeping; target execution is a separate deployment gate."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import jax
import numpy as np

from gpu_engine import offline_target as target


class TargetTests(unittest.TestCase):
    def test_capture_requires_one_attached_gpu(self):
        with mock.patch.object(target.jax, 'devices', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'one visible GPU'):
                target.capture('unused')

    def test_unsupported_runtime_rejected(self):
        with mock.patch.object(target.jax, '__version__', 'unvalidated'):
            with self.assertRaisesRegex(RuntimeError, 'validated JAX'):
                target.load('unused')

    def test_cpu_only_backend_required(self):
        with mock.patch.object(target.jax, 'devices', return_value=[mock.Mock(platform='gpu')]):
            with self.assertRaisesRegex(ValueError, 'CPU-only'):
                target.load('unused')

    def test_runtime_and_target_checksum_checked_before_deserialization(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root/'topology.bin').write_bytes(b'trusted target')
            manifest = dict(schema=target.SCHEMA, runtime={}, topology_sha256='wrong')
            (root/'target.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'runtime differs'):
                target.load(root)
            manifest['runtime'] = target._runtime()
            (root/'target.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'checksum differs'):
                target.load(root)

    def test_exact_identity_required(self):
        with self.assertRaisesRegex(ValueError, 'exact source'):
            target.compile(None, None, (), 'unused', source='', program='p')

    def test_artifact_resume_and_corruption(self):
        fake_target = target.Target(None, jax.sharding.SingleDeviceSharding(jax.devices()[0]), 'target')
        lowered = mock.Mock()
        jitted = mock.Mock()
        jitted.lower.return_value = lowered
        def write(path, compiled):
            path.write_bytes(b'opaque executable')
        with tempfile.TemporaryDirectory() as root, mock.patch.object(target.jax, 'jit', return_value=jitted), \
                mock.patch.object(target.depthn_aot, '_write', side_effect=write):
            args = (np.zeros(3, dtype=np.float32),)
            first = target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(first['state'], 'compiled_unqualified')
            self.assertEqual(first['executable_sha256'], hashlib.sha256(b'opaque executable').hexdigest())
            again = target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(first['key'], again['key'])
            self.assertEqual(jitted.lower.call_count, 1)
            path = Path(root)/first['key']/'executable.jax'
            path.write_bytes(b'corrupt')
            target.compile(fake_target, lambda x:x, args, root, source='revision', program=('family', 3))
            self.assertEqual(jitted.lower.call_count, 2)
            changed = target.compile(fake_target, lambda x:x, args, root, source='new-revision', program=('family', 3))
            self.assertNotEqual(changed['key'], first['key'])
            self.assertEqual(jitted.lower.call_count, 3)

    def test_atomic_write_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'nested'/'receipt.json'
            target._atomic(path, b'first')
            target._atomic(path, b'second')
            self.assertEqual(path.read_bytes(), b'second')
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
