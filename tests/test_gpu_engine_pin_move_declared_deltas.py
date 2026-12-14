"""Declared source deltas of the engine mechanics pin move, one independently executable check per file (git only).

Older composition tests bind whole files to a historical commit and stop at the first stale file, so a later file in the
same loop is never compared. Each check here stands alone: the file's bytes at the base this change branches from, plus
exactly the declared replacements (each found the declared number of times), equal the current bytes. Any other byte
change fails, and an earlier stale file cannot mask it.
"""
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
# main where this change branches (its merge base with main).
BASE = '0c8cc9fa3ed20a89fe7d5f9c2fd101b880b5bbf6'

_EXACT_DECODED = b"""def _exact_decoded(value,expected):
    \"\"\"Decoded JSON equal to expected with exact keys, lengths and primitive types (bool is not int, 1.0 is not 1).\"\"\"
    if type(value)is not type(expected):return False
    if type(expected)is dict:return value.keys()==expected.keys() and all(_exact_decoded(value[k],expected[k])for k in expected)
    if type(expected)is list:return len(value)==len(expected) and all(_exact_decoded(a,b)for a,b in zip(value,expected))
    return value==expected

"""

# path -> (historical reference whose bytes main still carries, or None; ((before, after, count), ...))
DECLARED = {
    'gpu_engine/engine_status_residual_callbacks.py': ('6caf071b', (
        # Upstream rename Battle.faintMessages -> resolveFaints, and the residual queue's source hashes at the target.
        (b'faintMessages:Battle.prototype.faintMessages', b'resolveFaints:Battle.prototype.resolveFaints', 1),
        (b"fieldEvent='5ada727300458c9350861313d56328944a13360b80efba54eca9bcdee979a879'",
         b"fieldEvent='831eda2173d74fdcd1fce4e5a17febf9436ce265fe224b7b91ad084289f390ba'", 1),
        (b"runAction='6c36c083886cd9f924699a934ba43e3aee101c4c435fdb00a811b476bc9f23df'",
         b"runAction='faeea4f18454d5f11a179d6e561955aa99851cff2b13357dfb1f293b7b701b3a'", 1),
        (b"spreadDamage='aeefec5d8ad3851ec46a5d1bf73bfffcd74924aa36eda154873de9129a29a7bb'",
         b"spreadDamage='09a8b470f2e4ddee59f59391f1f2370b7a61b3fc151c80bf1c8fa9d724e54062'", 1),
        (b"faintMessages='62f5ba2782de2f0716c5071a3555ac238a430105b1e2e04e8b96b9cb6c9e5c4b'",
         b"resolveFaints='0b91de41a53324b21267f40a9f31d29dfea1e6410cbccb704ce62b9cbad18255'", 1),
        # The decoded source descriptor is compared with exact types, never by plain equality.
        (b'if source_descriptor!=SINGLETON_SOURCE:', b'if not _exact_decoded(source_descriptor,SINGLETON_SOURCE):', 1),
        (b'# Positive source capability only for the absence of a status-handler tie.\n',
         _EXACT_DECODED + b'# Positive source capability only for the absence of a status-handler tie.\n', 1),
    )),
}


def show(rev, path):
    return subprocess.check_output(['git', 'show', f'{rev}:{path}'], cwd=ROOT)


def expected_bytes(path):
    _, replacements = DECLARED[path]
    expected = show(BASE, path)
    for before, after, count in replacements:
        found = expected.count(before)
        if found != count:
            raise AssertionError(f'{path}: declared text found {found} times, expected {count}: {before[:80]!r}')
        expected = expected.replace(before, after)
    return expected


class DeclaredDeltaTests(unittest.TestCase):
    def check(self, path):
        reference, _ = DECLARED[path]
        if reference is not None:
            # The historical reference an older composition test binds is main's bytes for this file.
            self.assertEqual(show(BASE, path), show(reference, path), path)
        self.assertEqual((ROOT / path).read_bytes(), expected_bytes(path), path)

    def test_status_residual_callbacks_are_base_plus_declared_replacements(self):
        self.check('gpu_engine/engine_status_residual_callbacks.py')

    def test_an_undeclared_byte_fails(self):
        path = 'gpu_engine/engine_status_residual_callbacks.py'
        current = (ROOT / path).read_bytes()
        self.assertNotEqual(current + b'\n', expected_bytes(path))
        self.assertNotEqual(current.replace(b'resolveFaints:Battle', b'resolveFaints :Battle', 1), expected_bytes(path))


if __name__ == '__main__':
    unittest.main()
