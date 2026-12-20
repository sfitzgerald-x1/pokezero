"""The W05 ordinary gate admits the current tree with the stamped native build (RULING-PR2141 D3, F5 part ii).

tests.test_gpu_engine_gen3_int_wave2_manifest.W05EnrolmentGateTests proves, without a native build, that
gpu_engine.ordinary_law._source_certificate reaches its native build check on the unmutated tree and refuses a mutated
W05 module at the domain pin. This module is the positive half: the whole gate, with no mock, against the build that
.github/workflows/conditioned-native-resume.yml compiles and stamps (scripts/engine_build_fingerprint.py --write, then
--check) before it runs this module by name.

No skip of any kind. Outside a stamped native build the gate refuses with its own error
(ORDINARY_NATIVE_BUILD_NOT_CURRENT), and this test fails with it: an absent build is never an admission. A native
fingerprint other than the pinned one (ordinary_law.py:149) is a native-provenance finding for review, never edited away.

    python -m scripts.run_ci_unittest tests.test_native_w05_ordinary_admission   (from the root, PYTHONPATH=src:.)
"""
import hashlib
import unittest
from pathlib import Path

PINNED_NATIVE_FINGERPRINT = 'a6fa686c941c47afb4270967dd46419a3cefea9e5c1df31b5c24be0c376378d1'


class W05OrdinaryNativeAdmissionTests(unittest.TestCase):
    def test_the_ordinary_gate_admits_the_current_tree_with_the_stamped_native_build(self):
        from gpu_engine import chance_consumers, ordinary_law
        certificate = ordinary_law._source_certificate()
        self.assertEqual(len(certificate), 4, certificate)
        root = Path(ordinary_law.__file__).parent
        # The domain digest, recomputed from the same bytes as ordinary_law.py:140, never read from the gate.
        domain = hashlib.sha256(b''.join(
            name.encode() + b'\0' + (root / (name + '.py')).read_bytes() + b'\0'
            for name in chance_consumers.DOMAIN_MODULES)).hexdigest()
        self.assertEqual(certificate[0], domain)
        self.assertEqual(certificate[2], PINNED_NATIVE_FINGERPRINT)


if __name__ == '__main__':
    unittest.main()
