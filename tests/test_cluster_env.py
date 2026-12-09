"""Environment-only deployment settings: device kind and output roots (no JAX, Torch or cluster)."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from pokezero import cluster_env as cluster


class ExpectedDeviceKindTests(unittest.TestCase):
    def test_unset_or_blank_accepts_any_single_gpu_kind(self):
        for env in ({}, {'POKEZERO_EXPECTED_DEVICE_KIND': ''}, {'POKEZERO_EXPECTED_DEVICE_KIND': '   '}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertIsNone(cluster.expected_device_kind())
                self.assertTrue(cluster.device_kind_matches('Vendor Fixture-B GPU'))

    def test_configured_kind_is_a_case_sensitive_substring(self):
        with patch.dict(os.environ, {'POKEZERO_EXPECTED_DEVICE_KIND': ' Fixture-A '}, clear=True):
            self.assertEqual(cluster.expected_device_kind(), 'Fixture-A')
            self.assertTrue(cluster.device_kind_matches('Vendor Fixture-A GPU'))
            self.assertFalse(cluster.device_kind_matches('Vendor Fixture-B GPU'))
            self.assertFalse(cluster.device_kind_matches('vendor fixture-a gpu'))


class RootTests(unittest.TestCase):
    def test_required_root_must_be_set(self):
        with patch.dict(os.environ, {'POKEZERO_SHARED_OUT': ' '}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'POKEZERO_SHARED_OUT must be set'):
                cluster.root('POKEZERO_SHARED_OUT')
            self.assertIsNone(cluster.root('POKEZERO_SHARED_OUT', required=False))

    def test_root_must_be_absolute_and_below_the_filesystem_root(self):
        for value in ('relative/out', '/', '//'):
            with self.subTest(value=value), patch.dict(os.environ, {'POKEZERO_EXPERIMENT_OUT': value}, clear=True):
                with self.assertRaisesRegex(RuntimeError, 'absolute path below'):
                    cluster.root('POKEZERO_EXPERIMENT_OUT', required=False)

    def test_configured_root_is_a_path_and_shared_out_is_unchanged(self):
        with patch.dict(os.environ, {'POKEZERO_SHARED_OUT': '/fixture/shared/'}, clear=True):
            self.assertEqual(cluster.root('POKEZERO_SHARED_OUT'), Path('/fixture/shared'))
            self.assertEqual(cluster.shared_out(), '/fixture/shared')


if __name__ == '__main__':
    unittest.main()
