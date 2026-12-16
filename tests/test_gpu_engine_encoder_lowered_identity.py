"""The owning encoder's lowered programs per simulator revision, pinned to committed digests.

The fold and encode programs the champion's jax-owning backend compiles (live_protocol_runtime's
CompiledEncoderFunctions; the recorded and projected comparison runners jit the same two closures) are lowered on
one small fixed fixture and shape. Under the champion's simulator revision the program must stay byte-identical to
the revision-unconditional encoder that preceded the December rules; under the engine's revision it must stay
byte-identical to the December fold, which differs from April's by three rules: the Sleep Talk caller's Pressure
charge, the knocked-off item strip on switch-in, and the sleep refund at departure. The encode program is the same
at both revisions. So any new unconditional change on the champion's path, and any unrecorded change on the
engine's, fails here.

The sleep refund at departure: at Showdown 24c80eef a sleeper's trailing Sleep Talk/Snore attempts go back to its
timer when it leaves alive (data/mods/gen3/conditions.ts:20-23, slp onSwitchOut: time += skippedTime; a switch, a
drag or Baton Pass, never a faint, sim/battle-actions.ts:100). At f76228a1 they go back when it next switches in.
gpu_engine/public_sleep.py traces the departure refund only when the compiled rule says refund_at_switch_out, so
it moves only the engine record's fold. A plain pending sleep attempt is refunded nothing. The recorded case is
tests/fixtures/kernel_witness/sleep_projection_showdown.json: at departure 24c80eef holds skippedTime 0, time 3
and f76228a1 holds skippedTime 1, time 2, so the benched sleeper's sleep column is 0.0 under December rules and
0.2 under April's until it returns.

The digests in gpu_engine_encoder_lowered_identity.json were produced by running this file as a script
(`python tests/test_gpu_engine_encoder_lowered_identity.py`, JAX_PLATFORMS=cpu, the jax version recorded there) in a
clean checkout of each recorded source commit; a tree whose compile_encoder takes no simulator revision is lowered
with its one unconditional rule. A jax upgrade changes lowered text: regenerate both digests at their recorded
commits with the new version, never at a later head.
"""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import unittest

GOLDEN = Path(__file__).with_name('gpu_engine_encoder_lowered_identity.json')
APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
PROGRAMS = ('fold', 'encode')


def lowered_programs(revision):
    """{program: lowered StableHLO text} for the fixture encoder bound to revision (None: an unrevisioned tree)."""
    return {name: lowered.as_text() for name, lowered in lowered_objects(revision).items()}


def lowered_objects(revision):
    """{program: jax Lowered} for the fixture encoder bound to revision (None: an unrevisioned tree)."""
    import jax
    import jax.numpy as j
    import numpy as np
    import test_gpu_engine_v4_encoder as fixture
    from gpu_engine import v4_encoder
    from pokezero.live_protocol_runtime import CompiledEncoderFunctions
    fixture.V4EncoderTests.setUpClass()
    f = fixture.V4EncoderTests
    keywords = {} if revision is None else dict(simulator_revision=revision)
    if revision is not None and 'simulator_revision' not in inspect.signature(v4_encoder.compile_encoder).parameters:
        raise ValueError('this tree takes no simulator revision: lower it with revision None')
    with jax.default_matmul_precision('highest'), jax.enable_x64(False):
        catalog = v4_encoder.compile_encoder(f.source, f.inputdex, f.vocab, checkpoint_sha256='a' * 64,
                                             feature_masks=f.masks, **keywords)
        functions = CompiledEncoderFunctions(catalog)
        case = f()
        lines = [*f.public.prefix, '|turn|1', '|move|p1a: Snorlax|Body Slam|p2a: Absol', '|-damage|p2a: Absol|75/100']
        chunk = case.chunks(case.projections(lines))[0]
        state = v4_encoder.initialize(catalog, stream_ids=j.array([1], j.int32),
                                      owner_sides=np.array([0], np.int32))
        own = v4_encoder.parse_own_requests(catalog, [case.request(0)], owner_sides=[0])
        return dict(fold=functions.step.lower(state, chunk),
                    encode=functions.encode_step.lower(state, own, j.array([0], j.int32)))


def environment():
    """What a persistent compilation cache key depends on besides the program: it is environment-specific."""
    import os
    import platform
    import jax
    import jaxlib
    return dict(jax=jax.__version__, jaxlib=jaxlib.__version__, backend=jax.default_backend(),
                machine=platform.machine(), xla_flags=os.environ.get('XLA_FLAGS', ''))


def compile_keys(revision, cache_dir):
    """{program: persistent compilation cache key} from compiling into an empty cache directory.

    Call in a fresh process only: it enables the persistent cache for this process."""
    import jax
    cache = Path(cache_dir)
    if any(cache.iterdir()):
        raise ValueError('an empty compilation cache directory is required')
    jax.config.update('jax_compilation_cache_dir', str(cache))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
    jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
    keys = {}
    lowered = lowered_objects(revision)
    with jax.default_matmul_precision('highest'), jax.enable_x64(False):
        for name in PROGRAMS:
            before = {p.name for p in cache.iterdir()}
            lowered[name].compile()
            written = sorted(p.name for p in cache.iterdir() if p.name not in before and not p.name.endswith('-atime'))
            keys[name] = written
    return keys


def digests(revision):
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in lowered_programs(revision).items()}


ENVIRONMENT_KEYS = frozenset({'jax', 'jaxlib', 'backend', 'machine', 'xla_flags'})


def _hex(value, length):
    return type(value) is str and len(value) == length and all(c in '0123456789abcdef' for c in value)


def validate_golden(golden):
    """Exact keys and primitive types of the committed digests, before any of them is compared."""
    if type(golden) is not dict or set(golden) != {'champion', 'engine'}:
        raise ValueError('golden: exactly the champion and engine records')
    for name, record in golden.items():
        if type(record) is not dict or set(record) != {'simulator_revision', 'source_commit', 'jax', 'digests',
                                                         'compile_keys'}:
            raise ValueError(f'golden {name}: exact record keys')
        if not (_hex(record['simulator_revision'], 40) and _hex(record['source_commit'], 40)
                and type(record['jax']) is str):
            raise ValueError(f'golden {name}: revision, commit and jax version types')
        digests = record['digests']
        if type(digests) is not dict or set(digests) != set(PROGRAMS) or not all(_hex(v, 64) for v in digests.values()):
            raise ValueError(f'golden {name}: one sha256 per program')
        keys = record['compile_keys']
        if type(keys) is not dict or set(keys) != {'environment', 'keys'}:
            raise ValueError(f'golden {name}: compile key record keys')
        environment_ = keys['environment']
        if (type(environment_) is not dict or set(environment_) != ENVIRONMENT_KEYS
                or not all(type(v) is str for v in environment_.values())):
            raise ValueError(f'golden {name}: environment fingerprint')
        programs = keys['keys']
        if (type(programs) is not dict or set(programs) != set(PROGRAMS) or not all(
                type(v) is list and len(v) == 1 and type(v[0]) is str for v in programs.values())):
            raise ValueError(f'golden {name}: one compile key per program')
    return golden


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class EncoderLoweredIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        cls.golden = validate_golden(json.loads(GOLDEN.read_text()))
        cls.jax_version = jax.__version__

    def check(self, key, revision):
        record = self.golden[key]
        self.assertEqual(record['simulator_revision'], revision)
        self.assertEqual(self.jax_version, record['jax'],
                         'lowered text is jax-version specific: regenerate the digests at their recorded commits')
        self.assertEqual(digests(revision), record['digests'])
        # The actual persistent-cache key, compared only in the environment it was recorded in (it hashes the
        # backend, jaxlib version, compile options and XLA flags along with the program).
        keys = record['compile_keys']
        here = environment()
        if keys['environment'] != here:
            differs = {k: (keys['environment'][k], here.get(k)) for k in sorted(ENVIRONMENT_KEYS)
                       if keys['environment'][k] != here.get(k)}
            self.skipTest(f'compile keys were recorded in another environment {differs}; the lowered digests still hold')
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as cache:
            try:
                out = subprocess.run([sys.executable, __file__, '--simulator-revision', revision, '--cache-dir', cache],
                                     capture_output=True, text=True, timeout=1800, check=True).stdout
            except subprocess.TimeoutExpired as exc:
                self.fail(f'compile-key subprocess timed out after {exc.timeout}s')
        self.assertEqual(json.loads(out.splitlines()[-1])['compile_keys'], keys['keys'])

    def test_champion_revision_program_is_the_unconditional_predecessor(self):
        self.check('champion', APRIL)

    def test_engine_revision_program_is_the_december_fold_and_the_shared_encode(self):
        self.check('engine', DECEMBER)

    def test_golden_reader_refuses_inexact_records(self):
        import copy
        good = copy.deepcopy(self.golden)
        validate_golden(good)
        def broken(edit):
            value = copy.deepcopy(good); edit(value); return value
        cases = {
            'extra record': lambda g: g.update(extra={}),
            'int revision': lambda g: g['champion'].update(simulator_revision=1),
            'short digest': lambda g: g['engine']['digests'].update(fold='ab'),
            'extra program': lambda g: g['engine']['digests'].update(other='0' * 64),
            'bool key list': lambda g: g['champion']['compile_keys']['keys'].update(fold=True),
            'two keys': lambda g: g['champion']['compile_keys']['keys'].update(fold=['a', 'b']),
            'float flag': lambda g: g['engine']['compile_keys']['environment'].update(xla_flags=1.0),
            'missing jax': lambda g: g['engine'].pop('jax'),
        }
        for name, edit in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_golden(broken(edit))

    def test_the_two_revisions_compile_different_folds(self):
        self.assertNotEqual(self.golden['champion']['digests']['fold'], self.golden['engine']['digests']['fold'])
        self.assertEqual(self.golden['champion']['digests']['encode'], self.golden['engine']['digests']['encode'])


if __name__ == '__main__':
    import argparse
    import sys
    parser = argparse.ArgumentParser(description='Print the fixture encoder digests for this tree.')
    parser.add_argument('--simulator-revision', default=None, help='omit for a tree without the parameter')
    parser.add_argument('--text-dir', default=None, help='also write each lowered text here')
    parser.add_argument('--compiled', action='store_true', help='also compile and digest the optimized HLO text')
    parser.add_argument('--cache-dir', default=None, help='an empty directory: also record the persistent cache keys')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    import jax
    keys = compile_keys(args.simulator_revision, args.cache_dir) if args.cache_dir else None
    lowered = lowered_objects(args.simulator_revision)
    texts = {name: value.as_text() for name, value in lowered.items()}
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
    record = dict(simulator_revision=args.simulator_revision, jax=jax.__version__,
                  digests={name: sha(text) for name, text in texts.items()}, environment=environment())
    if keys is not None:
        record['compile_keys'] = keys
    if args.text_dir:
        for name, text in texts.items():
            Path(args.text_dir, name + '.mlir').write_text(text)
    if args.compiled:
        with jax.default_matmul_precision('highest'), jax.enable_x64(False):
            compiled = {name: value.compile().as_text() for name, value in lowered.items()}
        record['compiled_digests'] = {name: sha(text) for name, text in compiled.items()}
        if args.text_dir:
            for name, text in compiled.items():
                Path(args.text_dir, name + '.compiled.hlo').write_text(text)
    print(json.dumps(record, sort_keys=True))
