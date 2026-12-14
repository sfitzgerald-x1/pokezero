"""Runtime identity from the live process: imported modules with relative origins and file sha256, callable origins."""
import hashlib
import json
import os
import unittest

from gpu_engine import a2_digest, a2_runtime_identity as RI


class RuntimeIdentityTests(unittest.TestCase):
    def test_imported_modules_relative_and_hashed(self):
        modules = {m['module']: m for m in RI.imported_modules()}
        entry = modules['gpu_engine.a2_digest']
        self.assertEqual(entry['origin'], 'repo:' + os.path.join('gpu_engine', 'a2_digest.py'))
        with open(a2_digest.__file__, 'rb') as stream:
            self.assertEqual(entry['sha256'], hashlib.sha256(stream.read()).hexdigest())
        self.assertTrue(modules['json']['origin'].startswith('stdlib:'))
        for m in modules.values():                      # never a host path
            self.assertFalse(m['origin'].split(':', 1)[1].startswith(os.sep), m)
        self.assertEqual(sorted(modules), [m['module'] for m in RI.imported_modules()])

    def test_relative_origin(self):
        self.assertEqual(RI.relative_origin('/nowhere/at/all.py'), 'other:all.py')

    def test_callable_origins(self):
        got = RI.callable_origins((('gpu_engine.a2_digest', 'digest'), ('gpu_engine.a2_digest', 'missing')))
        found = got['gpu_engine.a2_digest:digest']
        self.assertEqual(found['file'], 'repo:' + os.path.join('gpu_engine', 'a2_digest.py'))
        self.assertGreater(found['line'], 0)
        self.assertEqual(len(found['source_sha256']), 64)
        self.assertIn('error', got['gpu_engine.a2_digest:missing'])

    def test_identity_record(self):
        record = RI.identity((('gpu_engine.a2_digest', 'digest'),))
        self.assertEqual(record['modules_sha256'], a2_digest.json_digest(record['modules']))
        self.assertEqual(record['module_count'], len(record['modules']))
        json.dumps(record)


if __name__ == '__main__':
    unittest.main()
