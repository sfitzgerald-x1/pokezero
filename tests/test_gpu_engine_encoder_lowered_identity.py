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

Generation 2's compilation-environment contract (`generation_2.compile_contract`) is an extension of generation 2,
not a new generation. JAX's persistent cache key hashes eight contributions in order (TRACE_ENTRIES); one of them,
the accelerator configuration, is the CPU topology the program is compiled for. Two distinct hosted CPU topology
fingerprints were directly observed on separate allocations of one workflow, so a key is not one literal across the
supported CPU targets. The guard is two cumulative levels:

- Level 2, on every supported target including the registered public reference profile: the exact supported CPU
  environment (else UNRECOGNIZED_ENCODER_COMPILE_ENVIRONMENT, never a skip); an independently measured topology
  without fallback (else UNRECOGNIZED_ENCODER_CPU_TOPOLOGY); the generation-2 lowered digests; and, per program, one
  complete ordered trace block captured only around that program's compile() (its sixteen digest events and, before
  the first XLA flags digest event, two consecutive runs of exactly one event per sorted supported XLA flag, one run
  per hashing pass) whose seven non-topology contributions and cumulative digest through compile_options equal the
  recorded commitments (champion_fold, engine_fold, shared_encode), whose accelerator contribution equals the measured
  topology, and whose terminal digest equals the digest in the one cache file the compile wrote; then, across the two
  fresh children, the same environment and topology, the same encode key and different fold keys.
- Level 1, in addition, when the measured topology is the registered public reference profile (`reference_public`,
  the independently measured hosted reference): the written keys equal that profile's literal lists. A registered
  mismatch fails; it never falls back to Level 2 alone. REFERENCE_PROFILES pins the public enrollment here, beside
  the data.

The original generation-2 recording and the public literal enrollment are distinct. The original recording is the
`compile_keys` of `generation_2.champion` and `generation_2.engine`: application-level records, kept unchanged and
pinned here independently (RECORDED_GENERATION_2_KEYS). Its target's topology selector is not enrolled in this
repository, so exact equality with those lists on that target is not a check this file makes; on every target this
file checks Levels 2 and, on the public reference, 1.

Outward-facing refusals name the refusal, the revision, program, entry or event position and a category of what was
expected and what was observed; they never carry raw topology values, environment values, logger messages or
exception text. The child process returns its complete evidence to the parent only under --internal-evidence; the
ordinary --cache-dir recorder output is the application-level record alone.

The guard checks independently recorded contributions and the actual JAX compilation trace against the actual
persisted cache file. It does not rebuild JAX's cache-key algorithm (that is pinned by the jax version), and it does
not claim that the supported CPU targets compile identical machine code: they need not.
"""
import contextlib
import copy
import hashlib
import importlib.util
import inspect
import json
import logging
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

# The compilation-environment contract of generation 2.
CACHE_KEY_LOGGER = 'jax._src.cache_key'
# The persistent cache key's contributions, in the order JAX hashes them. Each one logs two events: the sha256 of
# that contribution alone ('of serialized') and the cumulative key digest after it ('after serializing').
TRACE_ENTRIES = ('computation', 'jax_lib version', 'backend version', 'XLA flags', 'compile_options',
                 'accelerator_config', 'compression', 'custom_hook')
TRACE_KINDS = ('of serialized', 'after serializing')
TRACE_EVENT = re.compile(r'get_cache_key hash (of serialized|after serializing) (.+): ([0-9a-f]{64})')
# The XLA flags contribution is hashed twice (into its own digest, then into the cumulative key), and each pass first
# logs one event per flag, in sorted(xla_flags.split()) order, before logging the two 'XLA flags' digest events:
# so the 'of serialized XLA flags' event is immediately preceded by two consecutive sorted runs of flag events.
XLA_FLAG = 'XLA flag'   # the layout slot kind of one flag event
XLA_FLAG_MESSAGE = 'Including XLA flag in cache key: {}'
# The contributions common to every program, and the ones each program commits separately.
COMMON_ENTRIES = ('jax_lib version', 'backend version', 'XLA flags', 'compression', 'custom_hook')
COMMITMENT_KEYS = frozenset({'computation', 'compile_options', 'cumulative_after_compile_options'})
PROGRAM_COMMITMENTS = ('champion_fold', 'engine_fold', 'shared_encode')
# Each revision's fold and encode commitment, pinned here beside the data.
REVISION_PROGRAMS = {'champion': {'fold': 'champion_fold', 'encode': 'shared_encode'},
                     'engine': {'fold': 'engine_fold', 'encode': 'shared_encode'}}
# A persistent cache file the fixture's compile writes: the jitted module's name, one sha256, the suffix.
CACHE_FILE = re.compile(r'jit__lambda-([0-9a-f]{64})-cache')
# The reviewed public reference enrollment, pinned here independently of the data: deleting, substituting,
# reordering, duplicating or adding a profile in the data fails the reader. It is exactly the independently measured
# hosted reference; it is not the original generation-2 recording's target.
PUBLIC_REFERENCE = 'reference_public'
REFERENCE_PROFILES = [
    {'label': PUBLIC_REFERENCE,
     'accelerator_config_sha256': '9cd8ad03a0ab1ffeb0be4e4b55b89b0394dd8559c05b27ab1e4662709133897a',
     'compile_keys': {
         'champion': {
             'fold': ['jit__lambda-f4831a339e38d636f27ad70714020a9a997b6996b6a8916adf964a83b446b957-cache'],
             'encode': ['jit__lambda-64bd1fc94970a1c7ddeb493b216330dd2a3cfc27ba38ebe9a1b9c831733bc779-cache']},
         'engine': {
             'fold': ['jit__lambda-ea0c1da4d31b9ef7b83cecf2d336b9247f5b531808345548133de56b32bb658c-cache'],
             'encode': ['jit__lambda-64bd1fc94970a1c7ddeb493b216330dd2a3cfc27ba38ebe9a1b9c831733bc779-cache']}}},
]
# The original generation-2 recording's compile keys (generation_2.champion/engine.compile_keys.keys), pinned here
# independently of the data: an edit to those recorded lists fails the reader. These are application-level records
# of the recording, not a public literal enrollment: no topology selector accompanies them here.
RECORDED_GENERATION_2_KEYS = {
    'champion': {'fold': ['jit__lambda-c8b9cb35f0deb5d44af612c66176534df3b0ec89a06fa4a545c14bb7d6ccb0e2-cache'],
                 'encode': ['jit__lambda-b5857246d9c1c116125da76e7bb28445c999cf4171b552061bed4cb6e35db328-cache']},
    'engine': {'fold': ['jit__lambda-212449e6da1f7e5774bc33dcaaa04bbd0ae780971a903c6fbc078eaa39fa7047-cache'],
               'encode': ['jit__lambda-b5857246d9c1c116125da76e7bb28445c999cf4171b552061bed4cb6e35db328-cache']},
}
PORTABLE = 'portable'   # the level a supported, unregistered topology passes at (Level 2 only)
EVIDENCE_KEYS = frozenset({'simulator_revision', 'environment', 'topology', 'digests', 'traces', 'written'})

# The named refusals of the compile guard.
UNRECOGNIZED_ENVIRONMENT = 'UNRECOGNIZED_ENCODER_COMPILE_ENVIRONMENT'
UNRECOGNIZED_TOPOLOGY = 'UNRECOGNIZED_ENCODER_CPU_TOPOLOGY'
EVIDENCE_MALFORMED = 'ENCODER_COMPILE_EVIDENCE_MALFORMED'
CHILD_REVISION_MISMATCH = 'ENCODER_COMPILE_CHILD_REVISION_MISMATCH'
LOWERED_DIGEST_MISMATCH = 'ENCODER_LOWERED_DIGEST_MISMATCH'
TRACE_INVALID = 'ENCODER_COMPILE_TRACE_INVALID'
TRACE_UNATTRIBUTED = 'ENCODER_COMPILE_TRACE_UNATTRIBUTED'
COMMITMENT_MISMATCH = 'ENCODER_COMPILE_COMMITMENT_MISMATCH'
TOPOLOGY_TRACE_DISAGREEMENT = 'ENCODER_CPU_TOPOLOGY_TRACE_DISAGREEMENT'
REFERENCE_PROFILE_MISMATCH = 'ENCODER_REFERENCE_PROFILE_MISMATCH'
CROSS_REVISION_MISMATCH = 'ENCODER_CROSS_REVISION_MISMATCH'


class EncoderCompileGuardError(AssertionError):
    """A named refusal of the compile guard (an AssertionError, so a live check fails rather than errors)."""

    def __init__(self, code, detail):
        super().__init__(f'{code}: {detail}')
        self.code = code


class CompileChildFailure(AssertionError):
    """A fresh compile child that returned no evidence: its message is a generic category, never the child's
    output or an exception's text."""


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


def _platform_version():
    try:
        from jax._src import xla_bridge
        value = xla_bridge.get_backend().platform_version
    except Exception as exc:   # an unreadable platform is an unsupported environment, never a default
        return f'unavailable: {type(exc).__name__}'
    return value if type(value) is str else repr(value)


def _cache_compression():
    """The compression the persistent cache hashes into every key: zstandard when importable, else zlib."""
    try:
        from jax._src import compilation_cache
    except Exception as exc:
        return f'unavailable: {type(exc).__name__}'
    if not hasattr(compilation_cache, 'zstandard'):
        return 'unavailable: no compression selector'
    return 'zlib' if compilation_cache.zstandard is None else 'zstandard'


def environment():
    """What a persistent compilation cache key depends on besides the program and the CPU topology."""
    import os
    import platform
    import jax
    import jaxlib
    return dict(jax=jax.__version__, jaxlib=jaxlib.__version__, backend=jax.default_backend(),
                machine=platform.machine(), xla_flags=os.environ.get('XLA_FLAGS', ''),
                platform_version=_platform_version(), num_devices=jax.device_count(),
                compression=_cache_compression())


def _read_topology_fingerprint():
    import jax
    from jax._src.lib import xla_client
    return xla_client.get_topology_for_devices(jax.devices()).fingerprint()


# The statuses a topology measurement reports: measured, or one generic failure category (never a raw value or text).
TOPOLOGY_UNAVAILABLE = 'unavailable'
TOPOLOGY_INVALID = 'invalid_fingerprint'


def topology_record(read_fingerprint):
    """The topology record from one fingerprint reader. Neither the raw fingerprint nor an exception's text enters
    the record: a failure is only its category."""
    try:
        fingerprint = read_fingerprint()
    except Exception:
        return dict(status=TOPOLOGY_UNAVAILABLE, accelerator_config_sha256=None)
    if type(fingerprint) is not int or not 0 <= fingerprint < 1 << 64:
        return dict(status=TOPOLOGY_INVALID, accelerator_config_sha256=None)
    return dict(status='measured', accelerator_config_sha256=hashlib.sha256(fingerprint.to_bytes(8, 'big')).hexdigest())


def measured_topology():
    """The CPU topology contribution, measured independently of the cache key: sha256 of the topology fingerprint's
    eight big-endian bytes. No fallback: any failure is reported as its category only."""
    return topology_record(_read_topology_fingerprint)


class _CacheKeyTrace(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append([record.levelno, record.name, record.getMessage()])


@contextlib.contextmanager
def captured_cache_key_trace():
    """[[level, logger, message]] of the cache-key logger's records inside the window only. Only that logger is
    touched (no global verbose logging); its handler, level and propagation are restored even on an exception."""
    logger = logging.getLogger(CACHE_KEY_LOGGER)
    handler = _CacheKeyTrace()
    level, propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    try:
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


def compile_evidence(revision, cache_dir):
    """Everything the compile guard checks, from compiling both programs into an empty cache directory.

    Call in a fresh process only: it enables the persistent cache for this process. The fixture is lowered before any
    capture window; each program's cache-key trace is captured only around its own compile()."""
    import jax
    cache = Path(cache_dir)
    if any(cache.iterdir()):
        raise ValueError('an empty compilation cache directory is required')
    jax.config.update('jax_compilation_cache_dir', str(cache))
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
    jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
    lowered = lowered_objects(revision)
    lowered_digests = {name: hashlib.sha256(lowered[name].as_text().encode()).hexdigest() for name in PROGRAMS}
    topology = measured_topology()
    traces, written = {}, {}
    with jax.default_matmul_precision('highest'), jax.enable_x64(False):
        for name in PROGRAMS:
            before = {p.name for p in cache.iterdir()}
            with captured_cache_key_trace() as records:
                lowered[name].compile()
            traces[name] = list(records)
            written[name] = sorted(p.name for p in cache.iterdir()
                                   if p.name not in before and not p.name.endswith('-atime'))
    return dict(simulator_revision=revision, environment=environment(), topology=topology, digests=lowered_digests,
                traces=traces, written=written)


def compile_keys(revision, cache_dir):
    """{program: persistent compilation cache key} from compiling into an empty cache directory (fresh process)."""
    return compile_evidence(revision, cache_dir)['written']


# The ordinary recorder output's fields: the historical application-level record (--compiled adds its opt-in
# compiled_digests). The complete compile evidence (traces, topology) is never among them.
RECORDER_KEYS = frozenset({'simulator_revision', 'jax', 'digests', 'environment', 'compile_keys'})


def recorder_record(simulator_revision, jax_version, program_digests, env, evidence):
    """The ordinary, human-facing recorder record: digests, environment and, with --cache-dir, the written
    compile keys only."""
    record = dict(simulator_revision=simulator_revision, jax=jax_version, digests=program_digests, environment=env)
    if evidence is not None:
        record['compile_keys'] = evidence['written']
    return record


def internal_evidence_record(evidence):
    """The child-to-parent internal transport line printed only under --internal-evidence (read by run_child)."""
    return dict(compile_evidence=evidence)


def child_evidence(returncode, stdout):
    """The internal evidence a compile child printed as its last line under --internal-evidence. A failure reports
    only the return code or a generic category: never the child's stderr, its stdout or an exception's text."""
    if returncode != 0:
        raise CompileChildFailure(f'compile-key subprocess exited {returncode}')
    lines = stdout.splitlines() if type(stdout) is str else []
    if not lines:
        raise CompileChildFailure('compile-key subprocess printed nothing')
    try:
        record = json.loads(lines[-1])
    except ValueError:
        record = None
    if type(record) is not dict or set(record) != {'compile_evidence'}:
        raise CompileChildFailure('compile-key subprocess printed no internal evidence record')
    return record['compile_evidence']


def run_child(revision):
    """One fresh process's compile evidence for revision, from an empty temporary cache directory. The evidence is
    child-to-parent internal transport (--internal-evidence), captured here and never printed."""
    import subprocess
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as cache:
        try:
            done = subprocess.run([sys.executable, __file__, '--simulator-revision', revision, '--cache-dir', cache,
                                   '--internal-evidence'], capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired as exc:
            raise CompileChildFailure(f'compile-key subprocess timed out after {exc.timeout}s') from None
        except Exception as exc:
            raise CompileChildFailure(f'compile-key subprocess could not run ({type(exc).__name__})') from None
    return child_evidence(done.returncode, done.stdout)


def digests(revision):
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in lowered_programs(revision).items()}


def text_digests(texts):
    return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()}


def program_mismatches(record, texts):
    """The programs whose lowered text does not hash to the record: the lowered-text comparison within the larger
    compile guard (check() also verifies the children's compile evidence at Levels 2 and 1)."""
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
CONTRACT_ENVIRONMENT_KEYS = ENVIRONMENT_KEYS | {'platform_version', 'num_devices', 'compression'}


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


def _key_lists(keys):
    """Exactly one well-formed cache file name per program."""
    return (type(keys) is dict and set(keys) == set(PROGRAMS) and all(
        type(v) is list and len(v) == 1 and type(v[0]) is str and CACHE_FILE.fullmatch(v[0]) for v in keys.values()))


def _validate_contract(contract, generation):
    """Exact keys and types of generation 2's compilation-environment contract, its pinned public enrollment and the
    pinned original recording keys."""
    if type(contract) is not dict or set(contract) != {'rule', 'environment', 'common', 'programs', 'revisions',
                                                         'reference_profiles'}:
        raise ValueError('golden compile_contract: exact keys')
    if type(contract['rule']) is not str or not contract['rule'].strip():
        raise ValueError('golden compile_contract: a rule')
    environment_ = contract['environment']
    if (type(environment_) is not dict or set(environment_) != CONTRACT_ENVIRONMENT_KEYS
            or type(environment_['num_devices']) is not int
            or not all(type(environment_[k]) is str for k in CONTRACT_ENVIRONMENT_KEYS - {'num_devices'})):
        raise ValueError('golden compile_contract: the supported environment')
    for name in ('champion', 'engine'):
        if {k: environment_[k] for k in ENVIRONMENT_KEYS} != generation[name]['compile_keys']['environment']:
            raise ValueError(f'golden compile_contract: the environment {name} was recorded in')
    common = contract['common']
    if type(common) is not dict or set(common) != set(COMMON_ENTRIES) or not all(_hex(v, 64) for v in common.values()):
        raise ValueError('golden compile_contract: one sha256 per common contribution')
    programs = contract['programs']
    if type(programs) is not dict or set(programs) != set(PROGRAM_COMMITMENTS) or not all(
            type(p) is dict and set(p) == COMMITMENT_KEYS and all(_hex(v, 64) for v in p.values())
            for p in programs.values()):
        raise ValueError('golden compile_contract: three program commitments')
    if type(contract['revisions']) is not dict or canonical_sha256(contract['revisions']) != canonical_sha256(
            REVISION_PROGRAMS):
        raise ValueError('golden compile_contract: each revision mapped to its fold and the shared encode')
    profiles = contract['reference_profiles']
    if type(profiles) is not list or not all(
            type(p) is dict and set(p) == {'label', 'accelerator_config_sha256', 'compile_keys'}
            and type(p['label']) is str and _hex(p['accelerator_config_sha256'], 64)
            and type(p['compile_keys']) is dict and set(p['compile_keys']) == {'champion', 'engine'}
            and all(_key_lists(p['compile_keys'][name]) for name in ('champion', 'engine')) for p in profiles):
        raise ValueError('golden compile_contract: reference profile records')
    if (len({p['label'] for p in profiles}) != len(profiles)
            or len({p['accelerator_config_sha256'] for p in profiles}) != len(profiles)):
        raise ValueError('golden compile_contract: a duplicated reference profile')
    if canonical_sha256(profiles) != canonical_sha256(REFERENCE_PROFILES):
        raise ValueError('golden compile_contract: not the reviewed public reference enrollment')
    # The original generation-2 recording's keys, independently of the public enrollment.
    for name in ('champion', 'engine'):
        if canonical_sha256(generation[name]['compile_keys']['keys']) != canonical_sha256(
                RECORDED_GENERATION_2_KEYS[name]):
            raise ValueError(f'golden generation_2 {name}: not the original recorded compile keys')
    return contract


def validate_golden(golden):
    """Exact keys and primitive types of every generation's records, before any of them is compared."""
    if type(golden) is not dict or set(golden) != {'champion', 'engine', 'generation_2'}:
        raise ValueError('golden: exactly the champion and engine records and generation_2')
    for name in ('champion', 'engine'):
        _validate_record(name, golden[name])
    generation = golden['generation_2']
    if type(generation) is not dict or set(generation) != {'rule', 'source_commit', 'champion', 'engine',
                                                             'compile_contract'}:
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
    _validate_contract(generation['compile_contract'], generation)
    return golden


def load_golden(text):
    """The validated record from its JSON text; a duplicated key anywhere is refused, not silently overwritten."""
    def unique(pairs):
        names = [name for name, _ in pairs]
        if len(names) != len(set(names)):
            raise ValueError(f'golden: a duplicated key among {sorted(names)}')
        return dict(pairs)
    return validate_golden(json.loads(text, object_pairs_hook=unique))


def check_environment(env, contract):
    """Refuses anything but the exact supported CPU compilation environment (type-exact: True is not 1)."""
    expected = contract['environment']
    if type(env) is dict and set(env) == set(expected) and all(
            type(env[k]) is type(expected[k]) and env[k] == expected[k] for k in expected):
        return
    # Only the recorded key names that differ and the category of each difference: never an observed value, and
    # never the name of an unexpected key.
    if type(env) is not dict:
        raise EncoderCompileGuardError(UNRECOGNIZED_ENVIRONMENT, 'not the supported CPU environment: not a record')
    differs = {k: ('missing' if k not in env else 'another type' if type(env[k]) is not type(expected[k])
                   else 'another value') for k in sorted(expected)
               if k not in env or type(env[k]) is not type(expected[k]) or env[k] != expected[k]}
    unexpected = ', unexpected keys present' if set(env) - set(expected) else ''
    raise EncoderCompileGuardError(UNRECOGNIZED_ENVIRONMENT, f'not the supported CPU environment (recorded key: '
                                                             f'observed category): {differs}{unexpected}')


def check_topology(topology):
    """The independently measured accelerator contribution; an absent, failed or malformed measurement is refused,
    reporting only its category (never the record, its status text or its selector)."""
    if type(topology) is not dict or set(topology) != {'status', 'accelerator_config_sha256'}:
        category = 'not a topology record'
    elif topology['status'] in (TOPOLOGY_UNAVAILABLE, TOPOLOGY_INVALID):
        category = topology['status']
    elif topology['status'] != 'measured':
        category = 'unrecognized status'
    elif not _hex(topology['accelerator_config_sha256'], 64):
        category = 'malformed discriminator'
    else:
        return topology['accelerator_config_sha256']
    raise EncoderCompileGuardError(UNRECOGNIZED_TOPOLOGY, f'no measured CPU topology ({category})')


def trace_layout(xla_flags):
    """The exact event sequence of one compile's trace block for the environment's XLA_FLAGS value: (kind, entry)
    for each digest event and (XLA_FLAG, flag) for each flag event. Both sorted flag runs (one per hashing pass)
    are consecutive and immediately precede the first XLA flags digest event ('of serialized'), which the
    'after serializing' XLA flags event follows directly."""
    if type(xla_flags) is not str:
        raise EncoderCompileGuardError(TRACE_INVALID, f'no XLA flags to expect: a {type(xla_flags).__name__}')
    flags = sorted(xla_flags.split())
    layout = []
    for entry in TRACE_ENTRIES:
        if entry == 'XLA flags':
            for _ in TRACE_KINDS:
                layout.extend((XLA_FLAG, flag) for flag in flags)
        for kind in TRACE_KINDS:
            layout.append((kind, entry))
    return layout


def parse_trace(records, xla_flags):
    """{entry: (its own digest, the cumulative digest after it)} of exactly one complete, ordered trace block,
    including exactly the flag events of xla_flags (the supported environment's XLA_FLAGS) in their places."""
    layout = trace_layout(xla_flags)
    expected = len(layout)
    if type(records) is not list or len(records) != expected:
        count = len(records) if type(records) is list else type(records).__name__
        raise EncoderCompileGuardError(TRACE_INVALID, f'not one complete {expected}-event block: {count}')
    entries = {}
    for index, (record, (kind, entry)) in enumerate(zip(records, layout)):
        if type(record) is not list or len(record) != 3:
            raise EncoderCompileGuardError(TRACE_INVALID, f'event {index} is not [level, logger, message]')
        level, logger, message = record
        # Each refusal names the event index, the expected (kind, entry) and a category: never the observed record.
        if type(level) is not int or level != logging.DEBUG:
            category = 'not at DEBUG'
        elif logger != CACHE_KEY_LOGGER:
            category = 'another logger'
        elif type(message) is not str:
            category = 'not a message'
        else:
            category = None
        if category is not None:
            raise EncoderCompileGuardError(TRACE_INVALID, f'event {index} is not a cache-key debug event '
                                                          f'(expected {kind} {entry}; {category})')
        if kind == XLA_FLAG:
            if message != XLA_FLAG_MESSAGE.format(entry):
                raise EncoderCompileGuardError(TRACE_INVALID, f'event {index} is not the expected XLA flag {entry} '
                                                              f'event (another message)')
            continue
        match = TRACE_EVENT.fullmatch(message)
        if match is None:
            category = 'not a cache-key hash message'
        elif match.group(1) != kind:
            category = 'another kind'
        elif match.group(2) != entry:
            category = 'another entry'
        if category is not None:
            raise EncoderCompileGuardError(TRACE_INVALID, f'event {index} is not the {kind} {entry} event '
                                                          f'({category})')
        entries.setdefault(entry, []).append(match.group(3))
    return {entry: tuple(pair) for entry, pair in entries.items()}


def cache_file_digest(written):
    """The digest in the one cache file name a compile wrote."""
    if type(written) is not list or len(written) != 1 or type(written[0]) is not str:
        category = f'{len(written)} entries' if type(written) is list else 'not a list'
        raise EncoderCompileGuardError(TRACE_UNATTRIBUTED, f'not exactly one newly written cache file ({category})')
    match = CACHE_FILE.fullmatch(written[0])
    if match is None:
        raise EncoderCompileGuardError(TRACE_UNATTRIBUTED, 'the written file is not a jit__lambda-<sha256>-cache name')
    return match.group(1)


def verify_program(records, written, commitment, common, topology, xla_flags, label):
    """Level 2 for one program: its trace block ends in the file it wrote and carries the committed contributions."""
    entries = parse_trace(records, xla_flags)
    digest = cache_file_digest(written)
    terminal = entries['custom_hook'][1]
    if terminal != digest:
        raise EncoderCompileGuardError(TRACE_UNATTRIBUTED, f'{label}: the trace does not end in the digest of the '
                                                           f'written file')
    expected = dict(common, computation=commitment['computation'], compile_options=commitment['compile_options'])
    for entry in TRACE_ENTRIES:
        if entry != 'accelerator_config' and entries[entry][0] != expected[entry]:
            raise EncoderCompileGuardError(COMMITMENT_MISMATCH, f'{label}: {entry} is not the committed contribution')
    if entries['compile_options'][1] != commitment['cumulative_after_compile_options']:
        raise EncoderCompileGuardError(COMMITMENT_MISMATCH, f'{label}: the cumulative digest after compile_options '
                                                            f'is not the committed one')
    if entries['compression'][1] != terminal:
        raise EncoderCompileGuardError(COMMITMENT_MISMATCH, f'{label}: the empty custom hook changed the key')
    if entries['accelerator_config'][0] != topology:
        # Neither the traced nor the measured discriminator is reported.
        raise EncoderCompileGuardError(TOPOLOGY_TRACE_DISAGREEMENT, f'{label}: the traced accelerator contribution '
                                                                    f'is not the measured topology')
    return digest


def verify_revision(evidence, name, generation):
    """Both levels for one fresh child's evidence. Returns the level it passed at: a reference label or PORTABLE."""
    if (type(evidence) is not dict or set(evidence) != EVIDENCE_KEYS or not all(
            type(evidence[k]) is dict and set(evidence[k]) == set(PROGRAMS) for k in ('digests', 'traces', 'written'))):
        raise EncoderCompileGuardError(EVIDENCE_MALFORMED, f'{name}: not the child evidence record')
    if evidence['simulator_revision'] != REVISIONS[name]:
        raise EncoderCompileGuardError(CHILD_REVISION_MISMATCH, f'{name}: the child compiled another simulator '
                                                                f'revision')
    contract = generation['compile_contract']
    check_environment(evidence['environment'], contract)
    topology = check_topology(evidence['topology'])
    if evidence['digests'] != generation[name]['digests']:
        differing = sorted(p for p in PROGRAMS if evidence['digests'][p] != generation[name]['digests'][p])
        raise EncoderCompileGuardError(LOWERED_DIGEST_MISMATCH, f'{name}: the child lowered other {differing} '
                                                                f'programs')
    for program in PROGRAMS:
        commitment = contract['programs'][contract['revisions'][name][program]]
        verify_program(evidence['traces'][program], evidence['written'][program], commitment, contract['common'],
                       topology, contract['environment']['xla_flags'], f'{name} {program}')
    registered = [p for p in contract['reference_profiles'] if p['accelerator_config_sha256'] == topology]
    if not registered:
        return PORTABLE
    profile, = registered
    if evidence['written'] != profile['compile_keys'][name]:
        differing = sorted(p for p in PROGRAMS if evidence['written'][p] != profile['compile_keys'][name][p])
        raise EncoderCompileGuardError(REFERENCE_PROFILE_MISMATCH, f'{name}: on {profile["label"]} the written '
                                                                   f'{differing} keys are not its literal keys')
    return profile['label']


def verify_pair(pair, generation):
    """Both revisions' evidence, then the live relationship of their keys. Returns {revision: level}."""
    if type(pair) is not dict or set(pair) != set(REVISIONS):
        raise EncoderCompileGuardError(EVIDENCE_MALFORMED, 'not one child per revision')
    levels = {name: verify_revision(pair[name], name, generation) for name in ('champion', 'engine')}
    champion, engine = pair['champion'], pair['engine']
    if canonical_sha256(champion['environment']) != canonical_sha256(engine['environment']):
        raise EncoderCompileGuardError(CROSS_REVISION_MISMATCH, 'the children ran in different environments')
    if champion['topology'] != engine['topology']:
        raise EncoderCompileGuardError(CROSS_REVISION_MISMATCH, 'the children measured different topologies')
    if champion['written']['encode'] != engine['written']['encode']:
        raise EncoderCompileGuardError(CROSS_REVISION_MISMATCH, 'the revisions compiled different encode keys')
    if champion['written']['fold'] == engine['written']['fold']:
        raise EncoderCompileGuardError(CROSS_REVISION_MISMATCH, 'the revisions compiled the same fold key')
    return levels


def trace_event(kind, entry, digest):
    return [logging.DEBUG, CACHE_KEY_LOGGER, f'get_cache_key hash {kind} {entry}: {digest}']


def flag_event(flag):
    return [logging.DEBUG, CACHE_KEY_LOGGER, XLA_FLAG_MESSAGE.format(flag)]


def synthetic_evidence(generation, name, topology, files):
    """A controlled copy of one child's evidence for the pure checker controls (no compilation): every contribution
    is the committed one, the accelerator one is ``topology``, the cumulative digests are placeholders except the
    committed one after compile_options and the terminal pair, which is the digest of ``files[program]``; the flag
    events are the contract environment's sorted XLA flags, two consecutive runs before the first XLA flags digest
    event."""
    contract = generation['compile_contract']
    layout = trace_layout(contract['environment']['xla_flags'])
    traces = {}
    for program in PROGRAMS:
        commitment = contract['programs'][contract['revisions'][name][program]]
        terminal = CACHE_FILE.fullmatch(files[program]).group(1)
        own = dict(contract['common'], computation=commitment['computation'],
                   compile_options=commitment['compile_options'], accelerator_config=topology)
        cumulative = {entry: hashlib.sha256(f'synthetic {name} {program} {entry}'.encode()).hexdigest()
                      for entry in TRACE_ENTRIES}
        cumulative.update(compile_options=commitment['cumulative_after_compile_options'], compression=terminal,
                          custom_hook=terminal)
        traces[program] = [flag_event(entry) if kind == XLA_FLAG else trace_event(
            kind, entry, (own if kind == 'of serialized' else cumulative)[entry]) for kind, entry in layout]
    return dict(simulator_revision=REVISIONS[name], environment=copy.deepcopy(contract['environment']),
                topology=dict(status='measured', accelerator_config_sha256=topology),
                digests=dict(generation[name]['digests']), traces=traces, written={p: [files[p]] for p in PROGRAMS})


def synthetic_file(text):
    return f'jit__lambda-{hashlib.sha256(text.encode()).hexdigest()}-cache'


# A valid CPU topology no profile registers, and keys with the live relationship (shared encode, distinct folds).
UNREGISTERED_TOPOLOGY = hashlib.sha256(b'synthetic unregistered CPU topology').hexdigest()
PORTABLE_KEYS = {'champion': {'fold': [synthetic_file('champion fold')], 'encode': [synthetic_file('encode')]},
                 'engine': {'fold': [synthetic_file('engine fold')], 'encode': [synthetic_file('encode')]}}
# A synthetic second registered profile, for the pure checker controls that need more than one registered target.
# It is never part of the data or of REFERENCE_PROFILES.
SYNTHETIC_PROFILE = {
    'label': 'synthetic_second',
    'accelerator_config_sha256': hashlib.sha256(b'synthetic second registered CPU topology').hexdigest(),
    'compile_keys': {
        'champion': {'fold': [synthetic_file('synthetic second champion fold')],
                     'encode': [synthetic_file('synthetic second encode')]},
        'engine': {'fold': [synthetic_file('synthetic second engine fold')],
                   'encode': [synthetic_file('synthetic second encode')]}}}


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class EncoderLoweredIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        cls.golden = load_golden(GOLDEN.read_text())
        cls.jax_version = jax.__version__
        cls._children = {}   # the fresh-process children of this class run, filled on first use by any test

    @classmethod
    def live_child(cls, name):
        """One fresh compile child per revision per class run, shared by whichever live test asks first (no test
        depends on another having run; a failed child fails every test that needs it)."""
        if name not in cls._children:
            try:
                cls._children[name] = ('ok', run_child(REVISIONS[name]))
            except CompileChildFailure as exc:   # a generic category by construction
                cls._children[name] = ('failed', str(exc))
            except Exception as exc:   # any other failure: its type only, never its text
                cls._children[name] = ('failed', type(exc).__name__)
        status, value = cls._children[name]
        if status != 'ok':
            raise AssertionError(f'the {name} compile child failed: {value}')
        return copy.deepcopy(value)

    def live_pair(self):
        """The two children, after this process's environment is the supported one (refused, never skipped)."""
        check_environment(environment(), self.golden['generation_2']['compile_contract'])
        return {name: self.live_child(name) for name in ('champion', 'engine')}

    def check(self, key, revision):
        generation = self.golden['generation_2']
        record = generation[key]
        self.assertEqual(record['source_commit'], GENERATION_2_SOURCE_COMMIT)
        self.assertEqual(record['simulator_revision'], revision)
        self.assertEqual(self.jax_version, record['jax'],
                         'lowered text is jax-version specific: regenerate the digests at their recorded commits')
        self.assertEqual(program_mismatches(record, lowered_programs(revision)), [])
        # The actual persistent-cache keys, from fresh children: Level 2 on every supported target, Level 1 as well
        # on a registered reference topology, then the live relationship of the two revisions' keys.
        pair = self.live_pair()
        level = verify_revision(pair[key], key, generation)
        verify_pair(pair, generation)
        import sys
        print(f'encoder compile guard {key}: '
              + ('common guard only (unregistered topology)' if level == PORTABLE
                 else f'common guard and literal keys of {level}'), file=sys.stderr)

    def test_champion_revision_program_is_the_unconditional_predecessor(self):
        """The April programs equal generation 2's champion record (the name is generation 1's: the April program
        then was the revision-unconditional predecessor; generation 2 is the Pressure PP target correction)."""
        self.check('champion', APRIL)

    def test_engine_revision_program_is_the_december_fold_and_the_shared_encode(self):
        """The December programs equal generation 2's engine record."""
        self.check('engine', DECEMBER)

    def test_live_revisions_share_the_encode_key_and_differ_in_the_fold(self):
        """The actual compiled children, not the record: champion.encode == engine.encode and champion.fold !=
        engine.fold, in one environment and topology. Shares the children of the two checks above."""
        generation = self.golden['generation_2']
        self.assertEqual(self.jax_version, generation['champion']['jax'],
                         'lowered text is jax-version specific: regenerate the digests at their recorded commits')
        levels = verify_pair(self.live_pair(), generation)
        self.assertEqual(levels['champion'], levels['engine'])

    def test_golden_reader_refuses_inexact_records(self):
        good = copy.deepcopy(self.golden)
        validate_golden(good)
        def broken(edit):
            value = copy.deepcopy(good); edit(value); return value
        contract = lambda g: g['generation_2']['compile_contract']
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
            'missing contract': lambda g: g['generation_2'].pop('compile_contract'),
            'extra contract key': lambda g: contract(g).update(extra={}),
            'empty contract rule': lambda g: contract(g).update(rule=''),
            'bool device count': lambda g: contract(g)['environment'].update(num_devices=True),
            'string device count': lambda g: contract(g)['environment'].update(num_devices='1'),
            'missing compression': lambda g: contract(g)['environment'].pop('compression'),
            'environment not the recorded one': lambda g: contract(g)['environment'].update(machine='arm64'),
            'missing common entry': lambda g: contract(g)['common'].pop('custom_hook'),
            'short common digest': lambda g: contract(g)['common'].update(compression='ab'),
            'missing program commitment': lambda g: contract(g)['programs'].pop('shared_encode'),
            'uppercase commitment': lambda g: contract(g)['programs']['engine_fold'].update(
                computation=contract(g)['programs']['engine_fold']['computation'].upper()),
            'extra commitment key': lambda g: contract(g)['programs']['champion_fold'].update(other='0' * 64),
            'engine mapped to the champion fold': lambda g: contract(g)['revisions']['engine'].update(
                fold='champion_fold'),
            'revision mapping missing': lambda g: contract(g)['revisions'].pop('engine'),
        }
        for name, edit in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_golden(broken(edit))
        with self.assertRaises(ValueError):
            load_golden('{"generation_2": {}, "generation_2": {}}')
        self.assertEqual(load_golden(GOLDEN.read_text()), self.golden)

    def test_the_reference_enrollment_is_protected(self):
        """The one reviewed public profile is required exactly (REFERENCE_PROFILES), so Level 1 cannot be disabled
        by deleting, substituting, duplicating or mutating it in the data; and the original generation-2 recording's
        keys are pinned independently (RECORDED_GENERATION_2_KEYS), so mutating them fails too."""
        good = copy.deepcopy(self.golden)
        validate_golden(good)
        def broken(edit):
            value = copy.deepcopy(good); edit(value); return value
        profiles = lambda g: g['generation_2']['compile_contract']['reference_profiles']
        recorded = lambda g, name: g['generation_2'][name]['compile_keys']['keys']
        other_file = [synthetic_file('substituted')]
        cases = {
            'reference_public deleted': lambda g: profiles(g).pop(0),
            'profiles emptied': lambda g: g['generation_2']['compile_contract'].update(reference_profiles=[]),
            'profiles not a list': lambda g: g['generation_2']['compile_contract'].update(reference_profiles={}),
            'profile duplicated': lambda g: profiles(g).append(copy.deepcopy(profiles(g)[0])),
            'synthetic profile added': lambda g: profiles(g).append(copy.deepcopy(SYNTHETIC_PROFILE)),
            'synthetic profile prepended': lambda g: profiles(g).insert(0, copy.deepcopy(SYNTHETIC_PROFILE)),
            'profile substituted': lambda g: profiles(g).__setitem__(0, dict(
                copy.deepcopy(profiles(g)[0]), accelerator_config_sha256=UNREGISTERED_TOPOLOGY)),
            'profile replaced by a synthetic one': lambda g: profiles(g).__setitem__(
                0, copy.deepcopy(SYNTHETIC_PROFILE)),
            'champion fold key substituted': lambda g: profiles(g)[0]['compile_keys']['champion'].update(
                fold=other_file),
            'engine fold key substituted': lambda g: profiles(g)[0]['compile_keys']['engine'].update(fold=other_file),
            'champion encode key substituted': lambda g: profiles(g)[0]['compile_keys']['champion'].update(
                encode=other_file),
            'engine encode key substituted': lambda g: profiles(g)[0]['compile_keys']['engine'].update(
                encode=other_file),
            'revision keys swapped': lambda g: profiles(g)[0].update(compile_keys=dict(
                champion=profiles(g)[0]['compile_keys']['engine'], engine=profiles(g)[0]['compile_keys']['champion'])),
            'profile relabelled': lambda g: profiles(g)[0].update(label='reference_c'),
            'profile field added': lambda g: profiles(g)[0].update(host='x'),
            'malformed key': lambda g: profiles(g)[0]['compile_keys']['engine'].update(fold=['jit__lambda-ab-cache']),
            'recorded champion fold key mutated': lambda g: recorded(g, 'champion').update(fold=other_file),
            'recorded champion encode key mutated': lambda g: recorded(g, 'champion').update(encode=other_file),
            'recorded engine fold key mutated': lambda g: recorded(g, 'engine').update(fold=other_file),
            'recorded engine encode key mutated': lambda g: recorded(g, 'engine').update(encode=other_file),
            'recorded keys replaced by the public profile': lambda g: recorded(g, 'engine').update(
                copy.deepcopy(profiles(g)[0]['compile_keys']['engine'])),
        }
        for name, edit in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_golden(broken(edit))

    def test_the_compile_contract_extends_generation_2(self):
        """The contract is generation 2's: the original recording's keys are the pinned ones, the public enrollment is
        exactly the one public reference (distinct from the original recording), its revisions map to their fold and
        the shared encode, and the hook contribution is the empty one."""
        generation = self.golden['generation_2']
        contract = generation['compile_contract']
        self.assertEqual(generation['source_commit'], GENERATION_2_SOURCE_COMMIT)
        self.assertEqual([p['label'] for p in contract['reference_profiles']], [PUBLIC_REFERENCE])
        public, = contract['reference_profiles']
        for name in ('champion', 'engine'):
            self.assertEqual(generation[name]['compile_keys']['keys'], RECORDED_GENERATION_2_KEYS[name])
            # The public literal enrollment is not the original recording.
            self.assertNotEqual(public['compile_keys'][name], RECORDED_GENERATION_2_KEYS[name])
            self.assertEqual({k: contract['environment'][k] for k in ENVIRONMENT_KEYS},
                             generation[name]['compile_keys']['environment'])
        # Both key families carry the live relationship: a shared encode key and distinct fold keys.
        for keys in (public['compile_keys'], RECORDED_GENERATION_2_KEYS):
            self.assertEqual(keys['champion']['encode'], keys['engine']['encode'])
            self.assertNotEqual(keys['champion']['fold'], keys['engine']['fold'])
        self.assertNotIn(SYNTHETIC_PROFILE['accelerator_config_sha256'],
                         [p['accelerator_config_sha256'] for p in REFERENCE_PROFILES])
        self.assertEqual(contract['revisions'], REVISION_PROGRAMS)
        self.assertEqual(contract['common']['custom_hook'], hashlib.sha256(b'').hexdigest())
        self.assertEqual((contract['environment']['backend'], contract['environment']['num_devices'],
                          contract['environment']['compression']), ('cpu', 1, 'zlib'))
        folds = [contract['programs'][p] for p in ('champion_fold', 'engine_fold')]
        for key in COMMITMENT_KEYS:
            self.assertNotEqual(folds[0][key], folds[1][key])
        self.assertNotIn(UNREGISTERED_TOPOLOGY, [p['accelerator_config_sha256'] for p in REFERENCE_PROFILES])

    def test_cache_key_capture_is_scoped(self):
        """Only the cache-key logger's records inside the window are captured, and the logger is restored."""
        logger = logging.getLogger(CACHE_KEY_LOGGER)
        state = lambda: (logger.level, logger.propagate, list(logger.handlers))
        before = state()
        logger.debug('get_cache_key hash of serialized outside: %s', '0' * 64)
        with captured_cache_key_trace() as records:
            logger.debug('get_cache_key hash of serialized inside: %s', '1' * 64)
            logging.getLogger('jax._src.compiler').debug('another logger')
        logger.debug('get_cache_key hash of serialized after: %s', '2' * 64)
        self.assertEqual(records, [[logging.DEBUG, CACHE_KEY_LOGGER,
                                    'get_cache_key hash of serialized inside: ' + '1' * 64]])
        self.assertEqual(state(), before)
        with self.assertRaises(RuntimeError):
            with captured_cache_key_trace():
                raise RuntimeError('a compile failure')
        self.assertEqual(state(), before)

    # Pure checker controls on controlled copies of child evidence: no compilation.

    def synthetic_pair(self, topology, keys):
        generation = self.golden['generation_2']
        return {name: synthetic_evidence(generation, name, topology, {p: keys[name][p][0] for p in PROGRAMS})
                for name in ('champion', 'engine')}

    def reference_pair(self):
        profile = REFERENCE_PROFILES[0]
        return self.synthetic_pair(profile['accelerator_config_sha256'], profile['compile_keys'])

    def two_profile_generation(self):
        """A controlled copy of generation 2 registering the public profile and SYNTHETIC_PROFILE, for the pure
        checker controls that need two registered targets (never validated as data, never the golden)."""
        generation = copy.deepcopy(self.golden['generation_2'])
        generation['compile_contract']['reference_profiles'] = copy.deepcopy(REFERENCE_PROFILES + [SYNTHETIC_PROFILE])
        return generation

    def xla_flags(self):
        return self.golden['generation_2']['compile_contract']['environment']['xla_flags']

    def trace_index(self, kind, entry):
        """The position of one event in the supported environment's trace block."""
        return trace_layout(self.xla_flags()).index((kind, entry))

    def assertRejected(self, code, call, *args):
        with self.assertRaises(EncoderCompileGuardError) as caught:
            call(*args)
        self.assertEqual(caught.exception.code, code, str(caught.exception))

    def assertCasesRejected(self, cases, base):
        """Each case edits a copy of the champion's evidence of base and must be refused with its code."""
        generation = self.golden['generation_2']
        self.assertEqual(verify_revision(copy.deepcopy(base['champion']), 'champion', generation),
                         PUBLIC_REFERENCE)   # the unedited copy passes both levels
        for name, (code, edit) in cases.items():
            with self.subTest(name):
                evidence = copy.deepcopy(base['champion'])
                edit(evidence)
                self.assertRejected(code, verify_revision, evidence, 'champion', generation)

    def test_the_compile_guard_accepts_registered_and_unregistered_targets(self):
        """The public reference profile passes both levels; with two registered profiles (the public one and a
        synthetic one) each passes both levels at its own label; a valid unregistered topology with the committed
        non-topology contributions passes the common guard alone, without a skip and without enrolling anything."""
        generation = self.golden['generation_2']
        contract_before = copy.deepcopy(generation['compile_contract'])
        for profile in REFERENCE_PROFILES:
            with self.subTest(profile['label']):
                pair = self.synthetic_pair(profile['accelerator_config_sha256'], profile['compile_keys'])
                self.assertEqual(verify_pair(pair, generation),
                                 {'champion': profile['label'], 'engine': profile['label']})
        two = self.two_profile_generation()
        for profile in two['compile_contract']['reference_profiles']:
            with self.subTest('two registered profiles', profile=profile['label']):
                pair = {name: synthetic_evidence(two, name, profile['accelerator_config_sha256'],
                                                 {p: profile['compile_keys'][name][p][0] for p in PROGRAMS})
                        for name in ('champion', 'engine')}
                self.assertEqual(verify_pair(pair, two), {'champion': profile['label'], 'engine': profile['label']})
        pair = self.synthetic_pair(UNREGISTERED_TOPOLOGY, PORTABLE_KEYS)
        self.assertEqual(verify_pair(pair, generation), {'champion': PORTABLE, 'engine': PORTABLE})
        # The synthetic profile is not registered in the golden: its topology is portable there.
        pair = self.synthetic_pair(SYNTHETIC_PROFILE['accelerator_config_sha256'], SYNTHETIC_PROFILE['compile_keys'])
        self.assertEqual(verify_pair(pair, generation), {'champion': PORTABLE, 'engine': PORTABLE})
        self.assertEqual(generation['compile_contract'], contract_before)
        self.assertEqual(canonical_sha256(generation['compile_contract']['reference_profiles']),
                         canonical_sha256(REFERENCE_PROFILES))

    def test_the_compile_guard_refuses_another_environment_or_child(self):
        env = lambda **changes: lambda e: e['environment'].update(changes)
        cases = {
            'jax version': (UNRECOGNIZED_ENVIRONMENT, env(jax='0.12.1')),
            'jaxlib version': (UNRECOGNIZED_ENVIRONMENT, env(jaxlib='0.11.0')),
            'backend': (UNRECOGNIZED_ENVIRONMENT, env(backend='gpu')),
            'platform version': (UNRECOGNIZED_ENVIRONMENT, env(platform_version='unavailable: RuntimeError')),
            'machine': (UNRECOGNIZED_ENVIRONMENT, env(machine='arm64')),
            'two devices': (UNRECOGNIZED_ENVIRONMENT, env(num_devices=2)),
            'bool device count': (UNRECOGNIZED_ENVIRONMENT, env(num_devices=True)),
            'no flags': (UNRECOGNIZED_ENVIRONMENT, env(xla_flags='')),
            'other flags': (UNRECOGNIZED_ENVIRONMENT, env(xla_flags='--xla_backend_optimization_level=2')),
            'zstandard compression': (UNRECOGNIZED_ENVIRONMENT, env(compression='zstandard')),
            'environment key missing': (UNRECOGNIZED_ENVIRONMENT, lambda e: e['environment'].pop('platform_version')),
            'environment key added': (UNRECOGNIZED_ENVIRONMENT, env(extra='x')),
            'child revision': (CHILD_REVISION_MISMATCH, lambda e: e.update(simulator_revision=DECEMBER)),
            'child revision missing': (CHILD_REVISION_MISMATCH, lambda e: e.update(simulator_revision=None)),
            'lowered digest': (LOWERED_DIGEST_MISMATCH, lambda e: e['digests'].update(fold='0' * 64)),
            'evidence key missing': (EVIDENCE_MALFORMED, lambda e: e.pop('topology')),
            'trace program missing': (EVIDENCE_MALFORMED, lambda e: e['traces'].pop('encode')),
        }
        self.assertCasesRejected(cases, self.reference_pair())
        with self.assertRaises(EncoderCompileGuardError) as caught:
            check_environment(dict(self.golden['generation_2']['compile_contract']['environment'], machine='arm64'),
                              self.golden['generation_2']['compile_contract'])
        self.assertTrue(str(caught.exception).startswith(UNRECOGNIZED_ENVIRONMENT))
        pair = self.reference_pair()
        self.assertRejected(CHILD_REVISION_MISMATCH, verify_revision, pair['engine'], 'champion',
                            self.golden['generation_2'])

    def test_the_compile_guard_refuses_an_unmeasured_or_disagreeing_topology(self):
        other = hashlib.sha256(b'another CPU topology').hexdigest()
        topology = lambda **changes: lambda e: e['topology'].update(changes)
        accelerator = self.trace_index('of serialized', 'accelerator_config')
        def accelerator_event(digest):
            def edit(e):
                e['traces']['fold'][accelerator] = trace_event('of serialized', 'accelerator_config', digest)
            return edit
        cases = {
            'unavailable': (UNRECOGNIZED_TOPOLOGY, topology(status=TOPOLOGY_UNAVAILABLE,
                                                            accelerator_config_sha256=None)),
            'invalid fingerprint': (UNRECOGNIZED_TOPOLOGY, topology(status=TOPOLOGY_INVALID,
                                                                    accelerator_config_sha256=None)),
            'an older free-text status': (UNRECOGNIZED_TOPOLOGY, topology(
                status='unavailable: JaxRuntimeError: unsupported', accelerator_config_sha256=None)),
            'fallback status': (UNRECOGNIZED_TOPOLOGY, topology(status='fallback')),
            'no discriminator': (UNRECOGNIZED_TOPOLOGY, topology(accelerator_config_sha256=None)),
            'short discriminator': (UNRECOGNIZED_TOPOLOGY, topology(accelerator_config_sha256='ab' * 16)),
            'uppercase discriminator': (UNRECOGNIZED_TOPOLOGY, lambda e: e['topology'].update(
                accelerator_config_sha256=e['topology']['accelerator_config_sha256'].upper())),
            'raw fingerprint': (UNRECOGNIZED_TOPOLOGY, topology(accelerator_config_sha256=12345)),
            'topology record missing': (UNRECOGNIZED_TOPOLOGY, lambda e: e.update(topology=None)),
            'probe disagrees with trace': (TOPOLOGY_TRACE_DISAGREEMENT, topology(accelerator_config_sha256=other)),
            'trace hashed a fallback': (TOPOLOGY_TRACE_DISAGREEMENT, accelerator_event(other)),
            'fallback notice in the window': (TRACE_INVALID, lambda e: e['traces']['fold'].insert(
                accelerator + 1,
                [logging.INFO, CACHE_KEY_LOGGER, 'get_cache_key: falling back to hashing the devices'])),
        }
        self.assertCasesRejected(cases, self.reference_pair())

    def test_the_compile_guard_refuses_changed_non_topology_contributions(self):
        """Level 2 runs on a registered reference too: a changed contribution fails there, whatever Level 1 says."""
        def event(program, kind, entry, digest):
            index = self.trace_index(kind, entry)
            def edit(e):
                e['traces'][program][index] = trace_event(kind, entry, digest)
            return edit
        changed = hashlib.sha256(b'changed').hexdigest()
        cases = {f'{program} {entry}': (COMMITMENT_MISMATCH, event(program, 'of serialized', entry, changed))
                 for program in PROGRAMS for entry in TRACE_ENTRIES if entry != 'accelerator_config'}
        cases.update({
            'fold cumulative after compile_options': (COMMITMENT_MISMATCH, event(
                'fold', 'after serializing', 'compile_options', changed)),
            'encode cumulative after compile_options': (COMMITMENT_MISMATCH, event(
                'encode', 'after serializing', 'compile_options', changed)),
            'a hook that changed the key': (COMMITMENT_MISMATCH, event('fold', 'after serializing', 'compression',
                                                                       changed)),
        })
        self.assertCasesRejected(cases, self.reference_pair())

    def test_the_compile_guard_refuses_an_incomplete_or_disordered_trace(self):
        def swap(i, j):
            def edit(e):
                records = e['traces']['fold']
                records[i], records[j] = records[j], records[i]
            return edit
        def reorder(e):
            records = e['traces']['fold']
            records[2:4], records[4:6] = records[4:6], records[2:4]
        def rename(e):
            e['traces']['fold'][0][2] = e['traces']['fold'][0][2].replace('computation', 'module')
        cases = {
            'no trace (logging disabled)': (TRACE_INVALID, lambda e: e['traces'].update(fold=[])),
            'entry missing': (TRACE_INVALID, lambda e: e['traces']['fold'].__delitem__(slice(4, 6))),
            'cumulative event missing': (TRACE_INVALID, lambda e: e['traces']['fold'].__delitem__(1)),
            'entry duplicated': (TRACE_INVALID, lambda e: e['traces']['fold'].__setitem__(
                slice(2, 2), copy.deepcopy(e['traces']['fold'][:2]))),
            'block duplicated': (TRACE_INVALID, lambda e: e['traces']['fold'].extend(
                copy.deepcopy(e['traces']['fold']))),
            'entries reordered': (TRACE_INVALID, reorder),
            'events interleaved': (TRACE_INVALID, swap(0, 1)),
            'entry renamed': (TRACE_INVALID, rename),
            'another logger': (TRACE_INVALID, lambda e: e['traces']['fold'][0].__setitem__(1, 'jax._src.compiler')),
            'another level': (TRACE_INVALID, lambda e: e['traces']['fold'][0].__setitem__(0, logging.INFO)),
            'malformed digest': (TRACE_INVALID, lambda e: e['traces']['fold'][0].__setitem__(
                2, e['traces']['fold'][0][2].upper())),
            'not a record': (TRACE_INVALID, lambda e: e['traces']['fold'].__setitem__(0, 'computation')),
            'not a list': (TRACE_INVALID, lambda e: e['traces'].update(fold={})),
        }
        self.assertCasesRejected(cases, self.reference_pair())

    def test_the_xla_flag_events_are_exactly_the_environment_flags(self):
        """JAX hashes the XLA flags contribution twice and logs each sorted flag once per pass; both sorted flag runs
        precede the first XLA flags digest event ('of serialized'): with the supported two flags the block is 16
        digest events and 4 flag events. Exactly those flag events, as two consecutive sorted runs immediately before
        that first digest event, are accepted; a missing, extra, reordered, misplaced, altered or unexpected flag
        event is refused."""
        flags_text = self.xla_flags()
        flags = sorted(flags_text.split())
        layout = trace_layout(flags_text)
        self.assertEqual(flags, ['--xla_backend_optimization_level=3', '--xla_cpu_parallel_codegen_split_count=1'])
        self.assertNotEqual(flags_text.split(), flags)   # the recorded value is unsorted: the order is JAX's sort
        self.assertEqual(len(layout), 2 * len(TRACE_ENTRIES) + 2 * len(flags))
        self.assertEqual(len(layout), 20)
        of_flags = self.trace_index('of serialized', 'XLA flags')
        after_flags = self.trace_index('after serializing', 'XLA flags')
        positions = [i for i, (kind, _) in enumerate(layout) if kind == XLA_FLAG]
        n = len(flags)
        self.assertEqual(positions, list(range(of_flags - 2 * n, of_flags)))
        self.assertEqual(after_flags, of_flags + 1)
        pair = self.reference_pair()
        for program in PROGRAMS:
            records = pair['champion']['traces'][program]
            self.assertEqual(len(records), 20)
            self.assertEqual(records[of_flags - 2 * n:of_flags], [flag_event(f) for f in flags] * 2)
            self.assertEqual([r for i, r in enumerate(records) if i not in positions],
                             [r for r in records if r[2].startswith('get_cache_key hash ')])
        # parse_trace takes the flags it is given, not a fixed count.
        fold = pair['champion']['traces']['fold']
        self.assertEqual(set(parse_trace(copy.deepcopy(fold), flags_text)), set(TRACE_ENTRIES))
        self.assertEqual(parse_trace(copy.deepcopy(fold), ' '.join(reversed(flags))),
                         parse_trace(copy.deepcopy(fold), flags_text))
        without_flags = [r for i, r in enumerate(fold) if i not in positions]
        self.assertEqual(parse_trace(copy.deepcopy(without_flags), ''), parse_trace(copy.deepcopy(fold), flags_text))
        for name, records, given in (
                ('the 16-event block under the supported flags', without_flags, flags_text),
                ('the 20-event block under no flags', fold, ''),
                ('another flag value', fold, flags_text.replace('level=3', 'level=2')),
                ('one flag fewer', fold, flags[0]),
                ('not a flag string', fold, None)):
            with self.subTest(name):
                self.assertRejected(TRACE_INVALID, parse_trace, copy.deepcopy(records), given)

        unexpected = flag_event('--xla_cpu_use_thunk_runtime=false')
        def at(index, value):
            return lambda e: e['traces']['fold'].__setitem__(index, value)
        def insert(index, value):
            return lambda e: e['traces']['fold'].insert(index, copy.deepcopy(value))
        def delete(*indices):
            def edit(e):
                for index in sorted(indices, reverse=True):
                    del e['traces']['fold'][index]
            return edit
        def swap(i, j):
            def edit(e):
                records = e['traces']['fold']
                records[i], records[j] = records[j], records[i]
            return edit
        def field(index, slot, value):
            return lambda e: e['traces']['fold'][index].__setitem__(slot, value)
        first, last = positions[0], positions[-1]
        cases = {
            'no flag events (the 16-event block)': (TRACE_INVALID, delete(*positions)),
            'no flag events in the encode block': (TRACE_INVALID, lambda e: e['traces'].update(encode=[
                r for i, r in enumerate(e['traces']['encode']) if i not in positions])),
            'first-pass flag event missing': (TRACE_INVALID, delete(first)),
            'second-pass flag event missing': (TRACE_INVALID, delete(last)),
            'one pass of flag events missing': (TRACE_INVALID, delete(*positions[n:])),
            'unexpected flag before of serialized': (TRACE_INVALID, insert(of_flags, unexpected)),
            'unexpected flag before after serializing': (TRACE_INVALID, insert(after_flags, unexpected)),
            'unexpected flag before the first pass': (TRACE_INVALID, insert(first, unexpected)),
            'flag event repeated': (TRACE_INVALID, insert(of_flags, flag_event(flags[-1]))),
            'a third pass of flag events': (TRACE_INVALID, lambda e: e['traces']['fold'].__setitem__(
                slice(after_flags + 1, after_flags + 1), [flag_event(f) for f in flags])),
            'unexpected flag in place of an expected one': (TRACE_INVALID, at(last, unexpected)),
            'wrong flag value': (TRACE_INVALID, at(first, flag_event(flags[0].replace('=3', '=2')))),
            'flags unsorted in the first pass': (TRACE_INVALID, swap(positions[0], positions[1])),
            'flags unsorted in the second pass': (TRACE_INVALID, swap(positions[n], positions[n + 1])),
            'flag run after its of serialized event': (TRACE_INVALID, swap(of_flags - 1, of_flags)),
            'flag run after its after serializing event': (TRACE_INVALID, swap(after_flags - 1, after_flags)),
            'flag event moved into another entry': (TRACE_INVALID, lambda e: e['traces']['fold'].insert(
                after_flags + 1, e['traces']['fold'].pop(last))),
            'a digest event in place of a flag event': (TRACE_INVALID, lambda e: e['traces']['fold'].__setitem__(
                first, copy.deepcopy(e['traces']['fold'][of_flags]))),
            'flag event at INFO': (TRACE_INVALID, field(first, 0, logging.INFO)),
            'flag event from another logger': (TRACE_INVALID, field(last, 1, 'jax._src.compiler')),
            'flag message with trailing space': (TRACE_INVALID, lambda e: e['traces']['fold'][first].__setitem__(
                2, e['traces']['fold'][first][2] + ' ')),
            'flag message reworded': (TRACE_INVALID, lambda e: e['traces']['fold'][first].__setitem__(
                2, e['traces']['fold'][first][2].replace('Including', 'Excluding'))),
            'flag event not a record': (TRACE_INVALID, at(first, flags[0])),
        }
        self.assertCasesRejected(cases, pair)

    def test_the_compile_guard_refuses_unattributed_evidence(self):
        generation = self.golden['generation_2']
        unrelated = synthetic_evidence(generation, 'engine', REFERENCE_PROFILES[0]['accelerator_config_sha256'],
                                       {p: PORTABLE_KEYS['engine'][p][0] for p in PROGRAMS})['traces']['fold']
        def swap(*fields):
            def edit(e):
                for field in fields:
                    e[field]['fold'], e[field]['encode'] = e[field]['encode'], e[field]['fold']
            return edit
        written = lambda value: lambda e: e['written'].update(fold=value)
        name = lambda e: e['written']['fold'][0]
        cases = {
            'the encode trace for the fold': (TRACE_UNATTRIBUTED, swap('traces')),
            'the other program throughout': (COMMITMENT_MISMATCH, swap('traces', 'written')),
            'an unrelated setup trace': (TRACE_UNATTRIBUTED, lambda e: e['traces'].update(
                fold=copy.deepcopy(unrelated))),
            'a setup trace before the block': (TRACE_INVALID, lambda e: e['traces']['fold'].__setitem__(
                slice(0, 0), copy.deepcopy(unrelated))),
            'no file written': (TRACE_UNATTRIBUTED, written([])),
            'two files written': (TRACE_UNATTRIBUTED, lambda e: e['written']['fold'].append(synthetic_file('x'))),
            'file name not a list': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(fold=name(e))),
            'another module': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(
                fold=[name(e).replace('jit__lambda-', 'jit_step-')])),
            'an access-time file': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(fold=[name(e) + '-atime'])),
            'a short digest': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(
                fold=[name(e)[:-len('-cache') - 1] + '-cache'])),
            'an uppercase digest': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(
                fold=['jit__lambda-' + name(e)[len('jit__lambda-'):-len('-cache')].upper() + '-cache'])),
            'a name containing the key': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(fold=['x' + name(e)])),
            'the terminal is not the file': (TRACE_UNATTRIBUTED, written([synthetic_file('another file')])),
        }
        self.assertCasesRejected(cases, self.reference_pair())

    def test_a_registered_profile_mismatch_never_falls_through(self):
        """With the common guard passing, a registered topology whose keys are not its literal lists is refused; the
        same keys on an unregistered topology pass at the common level only."""
        generation = self.golden['generation_2']
        public, = REFERENCE_PROFILES
        portable_files = {p: PORTABLE_KEYS['champion'][p][0] for p in PROGRAMS}
        evidence = synthetic_evidence(generation, 'champion', public['accelerator_config_sha256'], portable_files)
        self.assertRejected(REFERENCE_PROFILE_MISMATCH, verify_revision, evidence, 'champion', generation)
        evidence = synthetic_evidence(generation, 'champion', UNREGISTERED_TOPOLOGY, portable_files)
        self.assertEqual(verify_revision(evidence, 'champion', generation), PORTABLE)
        # The public topology with the original recording's keys is a registered mismatch too.
        for name in ('champion', 'engine'):
            with self.subTest('original recording keys on the public reference', revision=name):
                files = {p: RECORDED_GENERATION_2_KEYS[name][p][0] for p in PROGRAMS}
                self.assertRejected(REFERENCE_PROFILE_MISMATCH, verify_revision, synthetic_evidence(
                    generation, name, public['accelerator_config_sha256'], files), name, generation)
        # Two registered targets (the public profile and a synthetic one): each one's keys on the other's topology.
        two = self.two_profile_generation()
        a, b = two['compile_contract']['reference_profiles']
        for registered, keys in ((a, b['compile_keys']), (b, a['compile_keys'])):
            for name in ('champion', 'engine'):
                with self.subTest(profile=registered['label'], revision=name):
                    files = {p: keys[name][p][0] for p in PROGRAMS}
                    self.assertRejected(REFERENCE_PROFILE_MISMATCH, verify_revision, synthetic_evidence(
                        two, name, registered['accelerator_config_sha256'], files), name, two)
        files = {'fold': a['compile_keys']['engine']['fold'][0], 'encode': b['compile_keys']['engine']['encode'][0]}
        self.assertRejected(REFERENCE_PROFILE_MISMATCH, verify_revision,
                            synthetic_evidence(two, 'engine', a['accelerator_config_sha256'], files), 'engine', two)

    def test_the_cross_revision_relationship_is_enforced(self):
        generation = self.golden['generation_2']
        self.assertEqual(verify_pair(self.synthetic_pair(UNREGISTERED_TOPOLOGY, PORTABLE_KEYS), generation),
                         {'champion': PORTABLE, 'engine': PORTABLE})
        different_encode = copy.deepcopy(PORTABLE_KEYS)
        different_encode['engine']['encode'] = [synthetic_file('another encode')]
        equal_folds = copy.deepcopy(PORTABLE_KEYS)
        equal_folds['engine']['fold'] = list(equal_folds['champion']['fold'])
        for name, keys in (('different encode keys', different_encode), ('equal fold keys', equal_folds)):
            with self.subTest(name):
                self.assertRejected(CROSS_REVISION_MISMATCH, verify_pair,
                                    self.synthetic_pair(UNREGISTERED_TOPOLOGY, keys), generation)
        other = hashlib.sha256(b'another unregistered CPU topology').hexdigest()
        champion = self.synthetic_pair(UNREGISTERED_TOPOLOGY, PORTABLE_KEYS)['champion']
        engine = self.synthetic_pair(other, PORTABLE_KEYS)['engine']
        with self.subTest('incompatible topologies'):
            self.assertRejected(CROSS_REVISION_MISMATCH, verify_pair, dict(champion=champion, engine=engine),
                                generation)
        reference = self.reference_pair()
        with self.subTest('a registered child beside an unregistered one'):
            self.assertRejected(CROSS_REVISION_MISMATCH, verify_pair,
                                dict(champion=reference['champion'], engine=self.synthetic_pair(
                                    UNREGISTERED_TOPOLOGY, PORTABLE_KEYS)['engine']), generation)
        with self.subTest('one child missing'):
            self.assertRejected(EVIDENCE_MALFORMED, verify_pair, dict(champion=reference['champion']), generation)

    # Disclosure controls: outward-facing failures carry refusal names and categories, never raw values.

    SENTINEL = 'SENTINEL_RAW_DETAIL_9c2e'
    SENTINEL_FLAG = '--xla_sentinel_unexpected_flag=SENTINEL_FLAG_7f3a'
    SENTINEL_TOPOLOGY = hashlib.sha256(b'sentinel unexpected CPU topology').hexdigest()

    def refusal_message(self, code, call, *args):
        with self.assertRaises(EncoderCompileGuardError) as caught:
            call(*args)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)

    def assertOmits(self, message, *raw):
        for value in (self.SENTINEL, self.SENTINEL_FLAG, self.SENTINEL_TOPOLOGY, 'SENTINEL', *raw):
            self.assertNotIn(value, message)

    def test_outward_failure_messages_omit_raw_values(self):
        """Representative unexpected topology values, XLA flag strings, logger messages, child output and exception
        text never appear in an outward-facing failure message: only the refusal name, the revision, program, entry
        or event position, and a category."""
        generation = self.golden['generation_2']
        contract = generation['compile_contract']
        public_topology = REFERENCE_PROFILES[0]['accelerator_config_sha256']
        sentinel, flag, topology = self.SENTINEL, self.SENTINEL_FLAG, self.SENTINEL_TOPOLOGY
        # The environment: which recorded keys differ and the category, never an observed value or key name.
        supported = contract['environment']
        environments = {
            'unexpected XLA flags': dict(supported, xla_flags=flag),
            'an XLA flag appended': dict(supported, xla_flags=supported['xla_flags'] + ' ' + flag),
            'unexpected platform version': dict(supported, platform_version=sentinel),
            'unexpected device count': dict(supported, num_devices=7919),
            'unexpected key': dict(supported, **{sentinel: flag}),
            'not a record': flag,
        }
        for name, env in environments.items():
            with self.subTest(name):
                message = self.refusal_message(UNRECOGNIZED_ENVIRONMENT, check_environment, env, contract)
                self.assertOmits(message, '7919')
        self.assertIn('xla_flags', self.refusal_message(UNRECOGNIZED_ENVIRONMENT, check_environment,
                                                        environments['unexpected XLA flags'], contract))
        # The topology record: a category, never the record, its status text or its selector.
        records = {
            'unexpected status': dict(status=sentinel, accelerator_config_sha256=topology),
            'free-text exception status': dict(status=f'unavailable: RuntimeError: {sentinel}',
                                               accelerator_config_sha256=None),
            'malformed selector': dict(status='measured', accelerator_config_sha256=sentinel),
            'uppercase selector': dict(status='measured', accelerator_config_sha256=topology.upper()),
            'extra field': dict(status='measured', accelerator_config_sha256=topology, host=sentinel),
            'not a record': topology,
        }
        for name, record in records.items():
            with self.subTest(name):
                self.assertOmits(self.refusal_message(UNRECOGNIZED_TOPOLOGY, check_topology, record), topology.upper())
        # The measurement itself: neither the raw fingerprint nor an exception's text enters the record.
        def raises():
            raise RuntimeError(f'{sentinel} {topology}')
        readers = (('reader raised', raises, TOPOLOGY_UNAVAILABLE),
                   ('not an integer', lambda: sentinel, TOPOLOGY_INVALID),
                   ('wider than 64 bits', lambda: (1 << 64) + 7919, TOPOLOGY_INVALID),
                   ('negative', lambda: -7919, TOPOLOGY_INVALID),
                   ('a bool', lambda: True, TOPOLOGY_INVALID))
        for name, reader, status in readers:
            with self.subTest(name):
                record = topology_record(reader)
                self.assertEqual(record, dict(status=status, accelerator_config_sha256=None))
                message = self.refusal_message(UNRECOGNIZED_TOPOLOGY, check_topology, record)
                self.assertOmits(message + json.dumps(record), str((1 << 64) + 7919), '7919')
                self.assertIn(status, message)
        self.assertEqual(topology_record(lambda: 7919), dict(
            status='measured', accelerator_config_sha256=hashlib.sha256((7919).to_bytes(8, 'big')).hexdigest()))
        # A topology/trace disagreement: neither the measured nor the traced discriminator.
        base = self.reference_pair()['champion']
        accelerator = self.trace_index('of serialized', 'accelerator_config')
        def measured(e):
            e['topology']['accelerator_config_sha256'] = topology
        def traced(e):
            e['traces']['fold'][accelerator] = trace_event('of serialized', 'accelerator_config', topology)
        for name, edit in (('measured differs', measured), ('traced differs', traced)):
            with self.subTest(name):
                evidence = copy.deepcopy(base)
                edit(evidence)
                message = self.refusal_message(TOPOLOGY_TRACE_DISAGREEMENT, verify_revision, evidence, 'champion',
                                               generation)
                self.assertOmits(message, public_topology)
        # Trace refusals: the event index, the expected kind and entry, a category; never the observed record.
        computation = self.trace_index('of serialized', 'computation')
        first_flag = next(i for i, (kind, _) in enumerate(trace_layout(self.xla_flags())) if kind == XLA_FLAG)
        events = {
            'unexpected message': (computation, [logging.DEBUG, CACHE_KEY_LOGGER, sentinel]),
            'unexpected message at INFO': (computation, [logging.INFO, CACHE_KEY_LOGGER, sentinel]),
            'unexpected logger': (computation, [logging.DEBUG, 'sentinel.' + sentinel, sentinel]),
            'a hash event for an unexpected entry': (computation, trace_event('of serialized', sentinel, topology)),
            'an unexpected flag event': (first_flag, flag_event(flag)),
            'not a message': (computation, [logging.DEBUG, CACHE_KEY_LOGGER, {sentinel: topology}]),
            'not a record': (computation, [sentinel, topology]),
        }
        for name, (index, record) in events.items():
            with self.subTest(name):
                evidence = copy.deepcopy(base)
                evidence['traces']['fold'][index] = record
                message = self.refusal_message(TRACE_INVALID, verify_revision, evidence, 'champion', generation)
                self.assertOmits(message)
                self.assertIn(f'event {index} ', message)
        with self.subTest('an unexpected record added'):
            evidence = copy.deepcopy(base)
            evidence['traces']['fold'].append([logging.DEBUG, CACHE_KEY_LOGGER, sentinel])
            self.assertOmits(self.refusal_message(TRACE_INVALID, verify_revision, evidence, 'champion', generation))
        # Attribution, revision and digest refusals: categories, never the observed names or values.
        unrelated = synthetic_file(sentinel)
        cases = {
            'an unexpected file name': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(fold=[sentinel])),
            'another written file': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(fold=[unrelated])),
            'several written files': (TRACE_UNATTRIBUTED, lambda e: e['written'].update(fold=[sentinel, unrelated])),
            'an unexpected child revision': (CHILD_REVISION_MISMATCH, lambda e: e.update(simulator_revision=sentinel)),
            'an unexpected lowered digest': (LOWERED_DIGEST_MISMATCH, lambda e: e['digests'].update(fold=topology)),
            'an unexpected contribution': (COMMITMENT_MISMATCH, lambda e: e['traces']['fold'].__setitem__(
                self.trace_index('of serialized', 'backend version'),
                trace_event('of serialized', 'backend version', topology))),
        }
        for name, (code, edit) in cases.items():
            with self.subTest(name):
                evidence = copy.deepcopy(base)
                edit(evidence)
                message = self.refusal_message(code, verify_revision, evidence, 'champion', generation)
                self.assertOmits(message, unrelated, CACHE_FILE.fullmatch(unrelated).group(1))
        # A registered mismatch names the public label and the programs, never the written keys.
        portable_files = {p: PORTABLE_KEYS['champion'][p][0] for p in PROGRAMS}
        message = self.refusal_message(REFERENCE_PROFILE_MISMATCH, verify_revision, synthetic_evidence(
            generation, 'champion', public_topology, portable_files), 'champion', generation)
        self.assertOmits(message, public_topology, *portable_files.values())
        # A compile child's failure: its return code or a generic category, never its output.
        outputs = {
            'nonzero exit': (3, f'{sentinel}\n{topology}'),
            'no output': (0, ''),
            'not JSON': (0, sentinel),
            'not the internal record': (0, json.dumps({'compile_keys': sentinel})),
            'an extra field beside the evidence': (0, json.dumps({'compile_evidence': {}, sentinel: topology})),
        }
        for name, (code, stdout) in outputs.items():
            with self.subTest(name):
                with self.assertRaises(CompileChildFailure) as caught:
                    child_evidence(code, stdout)
                self.assertOmits(str(caught.exception))

    def test_the_recorder_output_is_the_application_record(self):
        """The ordinary --cache-dir recorder record is the historical application-level record (digests,
        compile_keys, environment, jax, simulator_revision); the complete evidence (traces, topology) travels only
        on the separate --internal-evidence line the parent reads."""
        evidence = self.reference_pair()['champion']
        evidence['topology']['accelerator_config_sha256'] = self.SENTINEL_TOPOLOGY
        record = recorder_record(APRIL, self.jax_version, dict(evidence['digests']),
                                 copy.deepcopy(evidence['environment']), copy.deepcopy(evidence))
        self.assertEqual(set(record), RECORDER_KEYS)
        self.assertEqual(record['compile_keys'], evidence['written'])
        ordinary = json.dumps(record, sort_keys=True)
        for raw in (self.SENTINEL_TOPOLOGY, 'compile_evidence', 'traces', 'topology', 'accelerator_config',
                    'get_cache_key', 'Including XLA flag'):
            self.assertNotIn(raw, ordinary)
        self.assertEqual(set(recorder_record(APRIL, self.jax_version, {}, {}, None)), RECORDER_KEYS - {'compile_keys'})
        # The parent reads only the internal line; the ordinary record alone carries no evidence.
        internal = json.dumps(internal_evidence_record(evidence), sort_keys=True)
        self.assertEqual(child_evidence(0, ordinary + '\n' + internal), evidence)
        with self.assertRaises(CompileChildFailure):
            child_evidence(0, ordinary)

    def test_the_two_revisions_compile_different_folds(self):
        for generation in (self.golden, self.golden['generation_2']):
            self.assertNotEqual(generation['champion']['digests']['fold'], generation['engine']['digests']['fold'])
            self.assertEqual(generation['champion']['digests']['encode'], generation['engine']['digests']['encode'])

    def test_historic_records_are_unchanged(self):
        """Generation 1 is immutable: its canonical form is pinned here, so a data edit fails unless this source
        changes too."""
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
        """Negative controls of the lowered-text comparison (program_mismatches, within check()'s larger guard) on
        the April texts:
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
    parser.add_argument('--internal-evidence', action='store_true',
                        help='internal (used by the test parent): also print the compile evidence the guard checks '
                             'as a last line; requires --cache-dir')
    args = parser.parse_args()
    if args.internal_evidence and not args.cache_dir:
        parser.error('--internal-evidence requires --cache-dir')
    sys.path.insert(0, str(Path(__file__).parent))
    import jax
    evidence = compile_evidence(args.simulator_revision, args.cache_dir) if args.cache_dir else None
    lowered = lowered_objects(args.simulator_revision)
    texts = {name: value.as_text() for name, value in lowered.items()}
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
    record = recorder_record(args.simulator_revision, jax.__version__,
                             {name: sha(text) for name, text in texts.items()}, environment(), evidence)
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
    if args.internal_evidence:
        print(json.dumps(internal_evidence_record(evidence), sort_keys=True))
