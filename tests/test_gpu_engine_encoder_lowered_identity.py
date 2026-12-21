"""The owning encoder's lowered programs per simulator revision, pinned to committed digests.

The fold and encode programs the champion's jax-owning backend compiles (live_protocol_runtime's
CompiledEncoderFunctions; the recorded and projected comparison runners jit the same two closures) are lowered on
one small fixed fixture and shape, once under the champion's simulator revision (April, f76228a1) and once under the
engine's (December, 24c80eef). The December fold differs from April's by three rules: the Sleep Talk caller's Pressure
charge, the knocked-off item strip on switch-in, and the sleep refund at departure. The encode program is the same
at both revisions. So any unrecorded change to either revision's programs fails here.

The sleep refund at departure: at Showdown 24c80eef a sleeper's trailing Sleep Talk/Snore attempts go back to its
timer when it leaves alive (data/mods/gen3/conditions.ts:20-23, slp onSwitchOut: time += skippedTime; a switch, a
drag or Baton Pass, never a faint, sim/battle-actions.ts:100). At f76228a1 they go back when it next switches in.
gpu_engine/public_sleep.py traces the departure refund only when the compiled rule says refund_at_switch_out, so
it moves only the engine record's fold. A plain pending sleep attempt is refunded nothing. The recorded case is
tests/fixtures/kernel_witness/sleep_projection_showdown.json: at departure 24c80eef holds skippedTime 0, time 3
and f76228a1 holds skippedTime 1, time 2, so the benched sleeper's sleep column is 0.0 under December rules and
0.2 under April's until it returns.

The record in gpu_engine_encoder_lowered_identity.json holds generations. Generation 1 is the top-level `champion`
and `engine` pair: April recorded at 0c8cc9fa3ed2 from the revision-unconditional encoder that preceded the December
rules, December recorded at cf792e5b6238. It is immutable: HISTORIC_SHA256 pins its canonical form, and it is
regenerated only for a jax upgrade, at those recorded commits with the new version, never at a later head. A
deliberate, reviewed change to the implementation records the next generation, both revisions, at one named commit
that holds the whole change, in the recorded environment, beside the earlier generations; the live checks compare
the newest generation. Each record is produced by running this file as a script (`python
tests/test_gpu_engine_encoder_lowered_identity.py --simulator-revision <revision> --cache-dir <empty directory>`,
JAX_PLATFORMS=cpu) in a clean checkout of its source commit, one fresh process per revision, in the environment
recorded beside it.

Generation 2 (`generation_2`, source commit 45bd6428941f) is the Pressure PP target correction: a move that targets
only its user or its own side (Ingrain, Reflect and the other Gen 3 non-foe moves) no longer spends extra PP into
Pressure, and Curse's Pressure target is decided at its declaration by the user's current Ghost typing. It is accepted
for the published April champion. The encode program is still shared by both revisions and the folds still differ.

Admission limitation of generation 2: under April rules, the public fold conservatively refuses a non-transformed
Sleep Talk-called Curse into public Pressure when the user's current Ghost typing is undecidable
(PUBLIC_PP_CURSE_TARGET_UNDECIDED), although April's caller charge does not depend on that typing. This case is not
expected on the standard April pool. Its occurrence in recorded champion games has not been measured.
"""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import struct
import unittest

GOLDEN = Path(__file__).with_name('gpu_engine_encoder_lowered_identity.json')
APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
PROGRAMS = ('fold', 'encode')
GENERATION_1_SOURCE_COMMITS = {'champion': '0c8cc9fa3ed20a89fe7d5f9c2fd101b880b5bbf6',
                               'engine': 'cf792e5b6238182fee02fe6146498f10811c21af'}
GENERATION_2_SOURCE_COMMIT = '45bd6428941f6b9feda99b3e13e6c840f552cc61'
REVISIONS = {'champion': APRIL, 'engine': DECEMBER}
# sha256 of json.dumps({'champion': ..., 'engine': ...}, sort_keys=True, separators=(',', ':')) of generation 1.
HISTORIC_SHA256 = 'ab5c5ad44be26e4367a1e7c86903a15eeb0aa4252abfd0eb45fdde764549d330'
# One identified binding operand of generation 2's April programs: the move catalog binding (the compiled catalog's
# catalog.moves.device.binding, one object that every move-binding alias of the catalog reaches), as the hex of its
# eight big-endian uint32 words, with the (line, column) of every occurrence of that constant in each program's
# lowered text, both 1-based.
MAPPED_BINDING = dict(leaf='catalog.moves.device.binding',
                      words='34b19a6ea3e94c76fc49d7814ba909f910b7ea659eebe9089391edb0d62910e7',
                      positions={'fold': [(5, 31)], 'encode': [(27, 32)]})
# A 256-bit tensor<8xui32> dense constant as lowered text prints it: a decimal list, a hex element buffer or a splat.
IDENTITY_CONSTANT = re.compile(r'dense<(\[[^\]<>]*\]|"0x[0-9A-Fa-f]+"|-?\d+)>\s*:\s*tensor<8xui32>')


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


def text_digests(texts):
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}


def program_mismatches(record, texts):
    """The programs whose lowered text does not hash to the record: the one comparison the live guard makes."""
    got = text_digests(texts)
    return sorted(name for name in PROGRAMS if got.get(name) != record['digests'][name])


def canonical_sha256(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def dense_words(literal):
    """The eight uint32 words of one IDENTITY_CONSTANT literal (group 1)."""
    if literal.startswith('['):
        parts = [p.strip() for p in literal[1:-1].split(',')]
        if len(parts) != 8 or not all(re.fullmatch(r'-?\d+', p) for p in parts):
            raise ValueError(f'not eight integer words: {literal}')
        return tuple(int(p) & 0xFFFFFFFF for p in parts)
    if literal.startswith('"0x'):
        raw = bytes.fromhex(literal[3:-1])
        if len(raw) == 4:
            return (struct.unpack('<I', raw)[0],) * 8
        if len(raw) != 32:
            raise ValueError(f'not a 32-byte element buffer: {literal}')
        return struct.unpack('<8I', raw)   # the hex form is the little-endian element buffer
    return (int(literal) & 0xFFFFFFFF,) * 8


def dense_literal(words, like):
    """Eight words printed in the form of the literal ``like``: a decimal list or a 32-byte hex element buffer."""
    if like.startswith('['):
        return '[' + ', '.join(str(w) for w in words) + ']'
    if like.startswith('"0x') and len(like) == 3 + 64 + 1:
        digits = struct.pack('<8I', *words).hex()
        return '"0x' + (digits.upper() if like[3:-1] == like[3:-1].upper() else digits) + '"'
    raise ValueError(f'no eight-word form like {like}')


def identity_constants(text):
    """[(words, line, column)], both 1-based, of every tensor<8xui32> dense constant in the text."""
    return [(dense_words(match.group(1)), number, match.start() + 1)
            for number, line in enumerate(text.split('\n'), 1) for match in IDENTITY_CONSTANT.finditer(line)]


ENVIRONMENT_KEYS = frozenset({'jax', 'jaxlib', 'backend', 'machine', 'xla_flags'})


def _hex(value, length):
    return type(value) is str and len(value) == length and all(c in '0123456789abcdef' for c in value)


def _validate_record(name, record):
    """Exact keys and primitive types of one record; returns it."""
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
    return record


def validate_golden(golden):
    """Exact keys and primitive types of every generation's records, before any of them is compared."""
    if type(golden) is not dict or set(golden) != {'champion', 'engine', 'generation_2'}:
        raise ValueError('golden: exactly the champion and engine records and generation_2')
    for name in ('champion', 'engine'):
        _validate_record(name, golden[name])
    generation = golden['generation_2']
    if type(generation) is not dict or set(generation) != {'rule', 'source_commit', 'champion', 'engine'}:
        raise ValueError('golden generation_2: exact keys')
    if type(generation['rule']) is not str or not generation['rule'].strip():
        raise ValueError('golden generation_2: a rule')
    if not _hex(generation['source_commit'], 40):
        raise ValueError('golden generation_2: source commit')
    for name in ('champion', 'engine'):
        record = _validate_record(f'generation_2 {name}', generation[name])
        if record['source_commit'] != generation['source_commit']:
            raise ValueError(f'golden generation_2 {name}: the generation source commit')
        if record['simulator_revision'] != REVISIONS[name]:
            raise ValueError(f'golden generation_2 {name}: simulator revision')
    return golden


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class EncoderLoweredIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        cls.golden = validate_golden(json.loads(GOLDEN.read_text()))
        cls.jax_version = jax.__version__

    def check(self, key, revision):
        record = self.golden['generation_2'][key]
        self.assertEqual(record['source_commit'], GENERATION_2_SOURCE_COMMIT)
        self.assertEqual(record['simulator_revision'], revision)
        self.assertEqual(self.jax_version, record['jax'],
                         'lowered text is jax-version specific: regenerate the digests at their recorded commits')
        self.assertEqual(program_mismatches(record, lowered_programs(revision)), [])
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
        """The April programs equal generation 2's champion record (the name is generation 1's: the April program
        then was the revision-unconditional predecessor; generation 2 is the Pressure PP target correction)."""
        self.check('champion', APRIL)

    def test_engine_revision_program_is_the_december_fold_and_the_shared_encode(self):
        """The December programs equal generation 2's engine record."""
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
            'missing generation 2': lambda g: g.pop('generation_2'),
            'extra generation key': lambda g: g['generation_2'].update(extra={}),
            'empty rule': lambda g: g['generation_2'].update(rule=' '),
            'int generation commit': lambda g: g['generation_2'].update(source_commit=1),
            'record commit differs': lambda g: g['generation_2']['engine'].update(source_commit='0' * 40),
            'record revision swapped': lambda g: g['generation_2']['champion'].update(simulator_revision=DECEMBER),
            'generation 2 short digest': lambda g: g['generation_2']['champion']['digests'].update(fold='ab'),
        }
        for name, edit in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_golden(broken(edit))

    def test_the_two_revisions_compile_different_folds(self):
        for generation in (self.golden, self.golden['generation_2']):
            self.assertNotEqual(generation['champion']['digests']['fold'], generation['engine']['digests']['fold'])
            self.assertEqual(generation['champion']['digests']['encode'], generation['engine']['digests']['encode'])

    def test_historic_records_are_unchanged(self):
        """Generation 1 is immutable: its canonical form is pinned here, so a data edit fails unless this source
        changes too."""
        import copy
        self.assertEqual(canonical_sha256({'champion': self.golden['champion'], 'engine': self.golden['engine']}),
                         HISTORIC_SHA256)
        for name, commit in GENERATION_1_SOURCE_COMMITS.items():
            self.assertEqual(self.golden[name]['source_commit'], commit)
            self.assertEqual(self.golden[name]['simulator_revision'], REVISIONS[name])
        edited = copy.deepcopy(self.golden)
        edited['champion']['digests']['fold'] = '0' * 64
        validate_golden(edited)   # the reader cannot see a historic edit: the pin is what refuses it
        self.assertNotEqual(canonical_sha256({'champion': edited['champion'], 'engine': edited['engine']}),
                            HISTORIC_SHA256)

    def test_generation_2_names_the_corrected_commit_and_its_revisions(self):
        generation = self.golden['generation_2']
        self.assertEqual(generation['source_commit'], GENERATION_2_SOURCE_COMMIT)
        for name in ('champion', 'engine'):
            self.assertEqual(generation[name]['source_commit'], GENERATION_2_SOURCE_COMMIT)
            self.assertEqual(generation[name]['simulator_revision'], REVISIONS[name])

    def test_instruction_and_binding_mutations_are_rejected(self):
        """Negative controls of the live comparison (program_mismatches, the one check() makes) on the April texts:
        (i) one actual instruction of the fold, its first `stablehlo.add`, becomes `stablehlo.subtract`; (ii) the
        identified move catalog binding operand (MAPPED_BINDING) gets its last word's low bit flipped, at its one
        recorded position in each program. Each mutation is asserted to be exactly that one change."""
        record = self.golden['generation_2']['champion']
        self.assertEqual(self.jax_version, record['jax'],
                         'lowered text is jax-version specific: regenerate the digests at their recorded commits')
        texts = lowered_programs(APRIL)   # one lowering, no compile
        self.assertEqual(program_mismatches(record, texts), [])   # the unmutated texts pass the same comparison
        # (i) An actual instruction.
        lines = texts['fold'].split('\n')
        index = next(i for i, line in enumerate(lines) if '= stablehlo.add ' in line)
        mutated = list(lines)
        mutated[index] = lines[index].replace('= stablehlo.add ', '= stablehlo.subtract ', 1)
        self._assert_exact_one_line_change(lines, mutated, index)
        self.assertEqual(mutated[index].count('= stablehlo.add '), lines[index].count('= stablehlo.add ') - 1)
        self.assertEqual(mutated[index].count('= stablehlo.subtract '),
                         lines[index].count('= stablehlo.subtract ') + 1)
        self.assertEqual(program_mismatches(record, dict(texts, fold='\n'.join(mutated))), ['fold'])
        # (ii) The identified binding operand, in each program it is lowered into.
        words = struct.unpack('>8I', bytes.fromhex(MAPPED_BINDING['words']))
        changed = words[:7] + (words[7] ^ 1,)
        for program, positions in MAPPED_BINDING['positions'].items():
            with self.subTest(program):
                found = identity_constants(texts[program])
                self.assertEqual([(line, column) for w, line, column in found if w == words], positions)
                self.assertNotIn(changed, [w for w, _, _ in found])
                (number, column), = positions
                lines = texts[program].split('\n')
                match = IDENTITY_CONSTANT.match(lines[number - 1], column - 1)
                self.assertIsNotNone(match)
                literal = match.group(1)
                self.assertEqual(dense_literal(words, literal), literal)   # the printed form is reproduced exactly
                start, end = match.span(1)
                mutated = list(lines)
                mutated[number - 1] = lines[number - 1][:start] + dense_literal(changed, literal) + lines[number - 1][end:]
                self._assert_exact_one_line_change(lines, mutated, number - 1)
                self.assertEqual(identity_constants('\n'.join(mutated)),
                                 [(changed if (line, col) == (number, column) else w, line, col)
                                  for w, line, col in found])
                self.assertEqual(program_mismatches(record, dict(texts, **{program: '\n'.join(mutated)})), [program])

    def _assert_exact_one_line_change(self, before, after, index):
        self.assertEqual(len(before), len(after))
        self.assertEqual([i for i, (a, b) in enumerate(zip(before, after)) if a != b], [index])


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
