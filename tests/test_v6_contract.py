"""The v6 input contract skeleton (pokezero.v6_contract): declared blocks, a declaration digest and a v6 observation type
that the v5 admission points refuse.

Rules, each shown here by a test:
1. Invisible by default: the frozen v5 sources, the actor's recorded digests and the v5 contract descriptor equal their
   pinned values; importing the module changes neither the v5 contract descriptor nor the registered capture source
   binding, compared relatively in fresh interpreters of the same tree; the capture's sources neither list nor
   statically import a v6 module; no existing source imports the module, and none makes an unreviewed read of a name
   its types expose: the named proof-only exceptions are listed in the scan (``FrozenSourceTests``, ``SourceScanTests``).
2. A separate type: every guard site a scan of main finds, plus the named boundary points, has a direct control (a v5
   object passes that entry point) and a direct refusal (a v6 object, declaration or v6-stamped data is refused there),
   and a generated "accept v6 here" mutation of that site must fail the suite (``GuardMutationTests``).
3. It declares; it does not admit: a LIVE descriptor is refused; an open block carries no data.
4. Ordered and frozen: exact types, printable-ASCII strings and canonical bytes fixed at construction; any reorder,
   removal or edit gives a different digest or is refused; growth appends.
5. The v5-over-v6 identity: a v6 observation with all blocks absent or zero projects to exactly its v5 observation,
   shown on recorded states (``RecordedStateIdentityTests``).

Oracles are independent of the code under test: digests of main's files pinned here, the digest formula written out
here, token positions read from the v5 encoder's own constants.
"""
import ast
import concurrent.futures
import dataclasses
import fractions
import hashlib
import importlib.util
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

from pokezero import v5_contract as c
from pokezero import v6_contract as v6
from pokezero.v5_model import V5ModelConfig
import test_v5_contract as fixture
from _subproc_env import subproc_env
import _mutation_evidence as evidence

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / 'tests' / 'data' / 'golden_corpus_sample'

# sha256 of the three frozen v5 sources on main (90a46aa90); gpu_engine/v5_model.py since the declared set source
# (expected_set_source on load, the declaration copied on export; undeclared archives load and export byte-identically).
MAIN_SOURCE_SHA256 = {'src/pokezero/v5_model.py': 'eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
                      'src/pokezero/v5_contract.py': '92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
                      'gpu_engine/v5_model.py': '4db0c2f0d4146e90cc9f3d9e163c3bc6e073fbafe3c90d17d03d9bd318ce42e5'}
MAIN_ACTOR_DIGESTS = dict(
    TORCH_SOURCE_SHA256='eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
    CONTRACT_SOURCE_SHA256='92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
    ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256=['eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
                                          'f593bc5f41fa72d12d78fa57c8ff94b9cadff824f3a3a52cc026743fbd6e3d9b'],
    ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256=['92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
                                             'b6a823195350ff3fed68699ea70bd925c4e9df1ff4f65e222928098d75080170'])
# The golden sample's own manifest digest of arrays.npz (five recorded v4 states from one game).
GOLDEN_ARRAYS_SHA256 = '1c8f7e8ffa5c22ab587734336ce3475c879f7986f33dccd2d413d657b6f13a2f'
# The catalogue before the duration fills (V2's fill, at main 830a33588..f3f9b8dc3), and what those fills changed: the
# divisors of three STATE blocks, from open to recorded, and their rules. Reopening the three recovers that digest.
CATALOGUE_BEFORE_DURATION_FILLS = 'e472127bf958bbb15f07c3cc8553cea3072d04c0abbf7e91bca1bed904e68209'
# sha256 of each descriptor's canonical bytes in that catalogue, reconstructed independently from main 774b2588's
# v6_contract.py (not from this revision's code).
BLOCK_SHA256_BEFORE_DURATION_FILLS = {
    'rows.universe.v1': '0b6caa31d8a99e7a9af528fbeb8e0bea2b90382ae23eee00c93862003d96df53',
    'rows.unknown.v1': '7d4c7f651f7ddbc1c7520e526770b68f6e8344e0cc53e0418ddc68aa407badba',
    'labels.appended.v1': '0dd99cdefa184cfb721dddd036f1816a3bf1d2de986cb89a90aa5c4c53cbc052',
    'property.v1': 'e42cfeed3a4f7955474ee73a2a824ab306f9bdc7b49097c38133bee157098952',
    'slot.v1': 'b1b3e5244c58604ed7f07b686a333797b96aa94258190a8553375cb297892d45',
    'state.hail.v1': 'f094dac06b4d6018b4beb2545ee68bac8e47885c27db9d49cda58005ec725913',
    'state.side_timers.v1': '039041c42f0f056336abef8d1d3f4d4d9a64409ff6f0afac6e8b0f41e72df22c',
    'state.delayed.v1': '15f5099e7af92962a8fc342b467f80ff8b1b10249977ec7433f7398a9f34a520',
    'state.restrict.v1': '9ad15a922f1c1f5fad83342c2f40539870b770fc376bf956f0e34c56682af655',
    'state.locked.v1': '36e0e40984fe5d05fb8bb1648c92e86db1afb59404855f3d1a1eaa4417b7b1db',
    'state.stockpile.v1': '3ea0a0c709f6214161c425d6732030ff707e010eb44cebef9055373db3ecc02c',
    'rows.charge.v1': '101d2b4b1ea1309480b3bd5d3922697f965b26f8f1a893e98dab3796f8a0af28',
    'bag.overflow.v1': '035a2d4ba2fd41e93b1a7370f5b96cdce89a18a960428c4b3e5bf0e6478e1224'}
RULES_BEFORE_DURATION_FILLS = {
    'state.delayed.v1': (),
    'state.restrict.v1': ('Taunt and Disable turns on the active Pokemon tokens; own move disabled on move tokens 13-16',
                          "the opponent's disabled move is not in this block: whichever form is chosen later, it "
                          'arrives as an appended companion block (a slot channel, or a rows or bag descriptor)'),
    'state.locked.v1': ()}


# Blocks appended to the catalogue after the duration fills, in order. Every historical reconstruction below is of the
# catalogue without them; a test checks that they are exactly its last blocks.
APPENDED_AFTER_DURATION_FILLS = ('bag.disabled_move.v1',)
CATALOGUE_BEFORE_DISABLED_MOVE = tuple(b for b in v6.V0_CATALOGUE if b.v6_key not in APPENDED_AFTER_DURATION_FILLS)


def before_duration_fills(block):
    """A duration block as it was before its fill (divisors open, its earlier rules); any other block unchanged."""
    if block.v6_key not in RULES_BEFORE_DURATION_FILLS:
        return block
    return block._replace(v6_divisors=None, v6_rules=RULES_BEFORE_DURATION_FILLS[block.v6_key],
                               v6_open=(('v6_divisors', 'V6: read from the pinned simulator'),))


# Digests pinned so any change to a descriptor, or to the v5 identities, is a visible diff.
# The v5 contract descriptor is pinned because every v6 declaration digest is computed over it (the contract source is
# frozen; see MAIN_SOURCE_SHA256). The evaluation capture's source binding is NOT pinned here: it hashes engine sources
# that move with every engine change, and what a v6 test must show is only that importing v6 code leaves it unchanged
# (see identity_probe below).
PINNED = {'empty': '7c45da42fbe8e5cd716836a1834cae6afc2bfa0ec578ef2750f3b7fe88f250b9',
          'catalogue': '1b10a5f0abf33ab8e7f6ec7d942552bf611ec2cbff9fa01d54bc40a7ffec370e',
          'catalogue_before_disabled_move': 'b23596ffb2d73622bb6d35421f9dbb58adf04e4886385d255306d0e40b2dda8f',
          'v5_contract_descriptor': '3af63db4ae90d55ba4af5ffb752b719c646bad1661168d0a58d19c4a79173799'}

# Run in a fresh interpreter of this checkout: the v5 and capture identities, computed (a) with no v6 module imported,
# (b) before and after importing one v6 module, (c) after importing it first. Printed as canonical JSON bytes.
IDENTITY_PROBE = '''
import importlib, json, sys
target = sys.argv[1]

def identities():
    from pokezero import v5_contract as c, v5_evaluation_capture as capture
    return dict(v5_contract_descriptor=c._sha(c.contract_descriptor()), capture_source_binding=capture.source_binding())

def v6_loaded():
    return sorted(n for n in sys.modules if n.rsplit('.', 1)[-1].startswith('v6_'))

mode = sys.argv[2]
if mode == 'without':
    out = dict(identities=identities(), v6_loaded=v6_loaded())
elif mode == 'around':
    before = identities()
    importlib.import_module(target)
    out = dict(before=before, after=identities(), v6_loaded=v6_loaded())
else:
    importlib.import_module(target)
    out = dict(identities=identities(), v6_loaded=v6_loaded())
print(json.dumps(out, sort_keys=True, separators=(',', ':')))
'''


def identity_probe(target, mode):
    out = subprocess.run([sys.executable, '-c', IDENTITY_PROBE, target, mode], cwd=REPO, capture_output=True, text=True,
                         check=True, env=subproc_env())
    return json.loads(out.stdout.strip().splitlines()[-1])


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def _module_file(name):
    parts = name.split('.')
    roots = {'pokezero': REPO / 'src' / 'pokezero', 'gpu_engine': REPO / 'gpu_engine'}
    if parts[0] not in roots:
        return None
    base = roots[parts[0]].joinpath(*parts[1:])
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate
    return None


def _module_name(path):
    rel = path.resolve().relative_to(REPO.resolve())
    parts = list(rel.with_suffix('').parts)
    if parts[:2] == ['src', 'pokezero']:
        parts = parts[1:]
    if parts[-1] == '__init__':
        parts = parts[:-1]
    return '.'.join(parts)


def _imported_names(path):
    """Every module a file may import, at any depth of its body (function-level imports included): conservative."""
    package = _module_name(path).split('.')
    if path.name != '__init__.py':
        package = package[:-1]
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            if module:
                names.add(module)
            names.update(f'{module}.{alias.name}' if module else alias.name for alias in node.names)
    return names


def capture_reach():
    """The repository modules reachable by imports from the evaluation capture's registered source files."""
    from pokezero import v5_evaluation_capture as capture
    seen, todo = set(), [REPO / name for name in capture.SOURCE_FILES if name.endswith('.py')]
    while todo:
        path = todo.pop()
        name = _module_name(path)
        if name in seen:
            continue
        seen.add(name)
        for imported in _imported_names(path):
            found = _module_file(imported)
            if found is not None and _module_name(found) not in seen:
                todo.append(found)
    return seen


from _torch_state import torch_state_module_setup

# Restores Torch's thread count, deterministic mode, mkldnn flag and default dtype after this module, and refuses a
# changed inter-op thread count or float32 matmul precision (see _torch_state).
setUpModule = torch_state_module_setup()


class ImportIdentityAssertions:
    """Importing a v6 module changes no v5 or capture identity: compared RELATIVELY and exactly, in fresh interpreters
    of the same tree, with no literal value of any identity; plus the structural fact that the capture's registered
    sources neither list nor statically import a v6 module (see the static-reachability test for its limits)."""

    def assert_import_changes_no_identity(self, target):
        without = identity_probe(target, 'without')
        around = identity_probe(target, 'around')
        first = identity_probe(target, 'first')
        self.assertEqual(without['v6_loaded'], [])   # the baseline has no v6 module loaded
        self.assertIn(target, around['v6_loaded'])
        self.assertIn(target, first['v6_loaded'])
        reference = canonical(without['identities'])
        self.assertEqual(canonical(around['before']), reference)
        self.assertEqual(canonical(around['after']), reference)
        self.assertEqual(canonical(first['identities']), reference)
        self.assertEqual(set(without['identities']), {'v5_contract_descriptor', 'capture_source_binding'})

    def assert_capture_neither_lists_nor_reaches_v6(self):
        """Listing, and STATIC import reachability; dynamic imports are covered by the literal scans."""
        from pokezero import v5_evaluation_capture as capture
        listed = [name for name in capture.SOURCE_FILES if Path(name).name.startswith('v6_')]
        self.assertEqual(listed, [])
        reached = sorted(name for name in capture_reach() if name.rsplit('.', 1)[-1].startswith('v6_'))
        self.assertEqual(reached, [])
        self.assertIn('pokezero.v5_run', capture_reach())   # control: the walk follows imports beyond the listed files
SMALL = dict(width=8, layers=1, attention_heads=2, expert_width=8, value_hidden=(8, 8))
V6_SCHEMAS = dict(schema=v6.TRAINING_CONTRACT_SCHEMA_V6, observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6)
STAMPS = (V6_SCHEMAS, dict(schema=v6.TRAINING_CONTRACT_SCHEMA_V6), dict(observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6))
CHECKPOINT_STAMPS = (dict(training_schema=v6.TRAINING_CONTRACT_SCHEMA_V6, observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6),
                     dict(training_schema=v6.TRAINING_CONTRACT_SCHEMA_V6),
                     dict(observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6))
CHECKPOINT_REFUSAL = 'explicit intact same-source v5 checkpoint required'
NO_OBSERVATION_ATTRIBUTE = "'V6Observation' object has no attribute"
NO_DECLARATION_ATTRIBUTE = "'V6Declaration' object has no attribute"


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                                     allow_nan=False).encode('ascii')).hexdigest()


def catalogue():
    return v6.V6Declaration(v6.V0_CATALOGUE)


def closed_observation_blocks():
    return tuple(b for b in v6.V0_CATALOGUE if b.v6_carrier in v6.OBSERVATION_CARRIERS and not b.v6_is_open)


def zeros(block):
    return np.zeros(block.v6_shape, np.int64 if block.v6_dtype == 'int64' else np.float32)


def v5_observation():
    return fixture.observation()


def v6_observation(base=None, declaration=None, data=None):
    declaration = catalogue() if declaration is None else declaration
    if data is None:
        data = {b.v6_key: zeros(b) for b in closed_observation_blocks() if b.v6_key in declaration.v6_keys}
    return v6.V6Observation(v5_observation() if base is None else base, declaration, data)


# Written out here, not read from the module: the records' field names in order, the module's public callables with
# the record-typed arguments they take, the well-formed variants of the adversary test's fixtures, and the payload
# and digest formulas.
DESCRIPTOR_FIELDS = ('v6_name', 'v6_version', 'v6_kind', 'v6_carrier', 'v6_entry', 'v6_tokens', 'v6_shape', 'v6_columns',
                     'v6_divisors', 'v6_rank', 'v6_rules', 'v6_engine_facts', 'v6_status', 'v6_initial_weight', 'v6_open')
DECLARATION_FIELDS = ('v6_blocks', 'v6_base')
FIELD_NAMES = {v6.V6BlockDescriptor: DESCRIPTOR_FIELDS, v6.V6Declaration: DECLARATION_FIELDS}
MODULE_CALLABLES = {
    'V6BlockDescriptor': ('constructor', DESCRIPTOR_FIELDS),   # offered every generated form's values
    'V6Declaration': ('taker', ('v6_blocks', 'v6_base')),
    'V6Observation': ('taker', ('v6_declaration',)),
    'v6_contract_descriptor': ('taker', ('declaration',)),
    'v6_project_v5': ('not a taker', 'reads a V6Observation, whose declaration is checked when it is built'),
    'v0_catalogue_block': ('not a taker', 'takes a key; its registry check is test_the_catalogue_accessor_checks_the_registry'),
    'NamedTuple': ('not a taker', 'imported from typing'),
    'dataclass': ('not a taker', 'imported from dataclasses')}
WELL_FORMED = {('slot', 'v6_tokens', 'an entry removed'), ('slot', 'v6_shape', 'an entry removed'),
               ('slot', 'v6_engine_facts', 'empty'), ('slot', 'v6_engine_facts', 'an entry removed'),
               ('hail', 'v6_rules', 'empty'), ('hail', 'v6_rules', 'an entry removed'),
               ('hail', 'v6_engine_facts', 'empty'), ('hail', 'v6_engine_facts', 'an entry removed'),
               ('hail', 'v6_open', 'empty'), ('hail', 'v6_open', 'an entry removed'),
               ('declaration', 'v6_blocks', 'empty'), ('declaration', 'v6_blocks', 'an entry removed'),
               ('disabled', 'v6_tokens', 'an entry removed'), ('disabled', 'v6_divisors', 'empty'),
               ('disabled', 'v6_divisors', 'an entry removed'), ('disabled', 'v6_rules', 'empty'),
               ('disabled', 'v6_rules', 'an entry removed'),
               ('disabled', 'v6_engine_facts', 'empty'), ('disabled', 'v6_engine_facts', 'an entry removed'),
               ('disabled', 'v6_open', 'empty'), ('disabled', 'v6_open', 'an entry removed')}


class _EqualsTupleMeta(type):
    """A metaclass whose classes compare equal to ``tuple``: ``type(x) in (tuple,)`` admits its instances."""
    def __eq__(cls, other):
        return other is tuple or type.__eq__(cls, other)

    __hash__ = type.__hash__


class EqualsTuple(list, metaclass=_EqualsTupleMeta):
    """A mutable list whose type compares equal to tuple."""


def plain_payload(values):
    f = dict(zip(DESCRIPTOR_FIELDS, values))
    listed = lambda x: None if x is None else list(x)
    return {'name': f['v6_name'], 'version': f['v6_version'], 'kind': f['v6_kind'], 'carrier': f['v6_carrier'],
            'entry': f['v6_entry'], 'tokens': list(f['v6_tokens']), 'shape': listed(f['v6_shape']),
            'columns': listed(f['v6_columns']), 'divisors': listed(f['v6_divisors']), 'rank': f['v6_rank'],
            'rules': listed(f['v6_rules']), 'engine_facts': list(f['v6_engine_facts']), 'status': f['v6_status'],
            'initial_weight': f['v6_initial_weight'], 'open': [list(e) for e in f['v6_open']]}


def plain_digest(block_values, base_text):
    return sha_json({'schema': 'pokezero.v6.block_declaration.v1', 'observation_schema': 'pokezero.observation.v6',
                     'training_schema': 'pokezero.training_contract.v6', 'base': json.loads(base_text),
                     'blocks': [plain_payload(values) for values in block_values]})


def fields_of(record):
    """The plain fields of a record, in field order, read through its own (validated) field readers."""
    names = DESCRIPTOR_FIELDS if type(record) is v6.V6BlockDescriptor else DECLARATION_FIELDS
    return tuple(getattr(record, name) for name in names)


def forge(cls, fields):
    """An instance of ``cls`` whose fields are placed in the module's private store without its constructor. This
    simulates tampering with the backing store, which is out of scope, so that every reader's own re-validation can be
    tested on records that are not intact."""
    record = object.__new__(cls)
    v6._register(record, fields)
    return record


def descriptor(**change):
    return v6.v0_catalogue_block('state.hail.v1')._replace(**change)


def hail_cell(value):
    """A nested-list hail tensor whose only non-zero cell is token 22, holding ``value`` as given (no numpy)."""
    rows = [[0.0] for _ in range(29)]
    rows[22] = [value]
    return rows


def plain():
    return c.LabelVocabulary('a' * 64, ('surf', 'rest'), (('blissey', 3), ('swalot', 2)))


def config(arm='B', **kw):
    return V5ModelConfig(category_vocab_size=1000, category_vocabulary_sha256='b' * 64, label_vocabulary=plain(),
                         arm=arm, **kw)


def columns(b=2, **stamp):
    """Valid public v5 actor columns for the small configuration, optionally re-stamped (for example with v6)."""
    from pokezero.v5_model import TOKEN_ROLES
    rng = np.random.default_rng(7)
    result = dict(schema=c.TRAINING_CONTRACT_SCHEMA, observation_schema=c.OBSERVATION_SCHEMA_VERSION_V5,
                  category_vocabulary_sha256='b' * 64, label_vocabulary_sha256=plain().sha256, view='PUBLIC',
                  categorical_ids=rng.integers(0, 1000, (b, 1, 29, 41)).astype(np.int64),
                  numeric_features=rng.normal(0, .2, (b, 1, 29, 132)).astype(np.float32),
                  token_type_ids=np.broadcast_to(np.asarray(TOKEN_ROLES, np.int64), (b, 1, 29)).copy(),
                  attention_mask=np.ones((b, 1, 29), bool), history_mask=np.ones((b, 1), bool),
                  legal_action_mask=np.ones((b, 9), bool))
    result.update(stamp)
    return result


def listing(directory):
    return sorted(p.name for p in Path(directory).iterdir())


class RefusalAssertions:
    def assertRefuses(self, error, message, call, *args, **kwargs):
        """The call raises, the exception is an ``error`` and its message contains ``message``. Any other outcome,
        including a different exception, is an assertion failure, so a guard that stops refusing is caught by
        assertion and not reported as an error."""
        try:
            call(*args, **kwargs)
        except Exception as error_raised:   # kept with its traceback (assertRaises would clear it)
            raised = error_raised
        else:
            self.fail(f'{getattr(call, "__name__", call)} did not raise')
        try:
            self.assertIsInstance(raised, error, repr(raised))
            self.assertIn(message, str(raised))
        except AssertionError as failure:
            # Keep the exception that was raised in the failure's chain, so mutation evidence can see what and where.
            raise failure from raised


class FrozenSourceTests(unittest.TestCase):
    def test_frozen_sources_equal_main(self):
        for path, digest in MAIN_SOURCE_SHA256.items():
            self.assertEqual(hashlib.sha256((REPO / path).read_bytes()).hexdigest(), digest, path)
        import pokezero.v5_model as torch_source
        self.assertEqual(Path(torch_source.__file__).resolve(), (REPO / 'src/pokezero/v5_model.py').resolve())
        self.assertEqual(Path(c.__file__).resolve(), (REPO / 'src/pokezero/v5_contract.py').resolve())

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_actor_digests_unchanged(self):
        from gpu_engine import v5_model as actor
        self.assertEqual(dict(TORCH_SOURCE_SHA256=actor.TORCH_SOURCE_SHA256, CONTRACT_SOURCE_SHA256=actor.CONTRACT_SOURCE_SHA256,
                              ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256=sorted(actor.ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256),
                              ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256=sorted(actor.ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256)),
                         MAIN_ACTOR_DIGESTS)
        actor._sources()

    def test_importing_the_module_changes_no_v5_or_capture_identity(self):
        ImportIdentityAssertions.assert_import_changes_no_identity(self, 'pokezero.v6_contract')
        self.assertEqual(identity_probe('pokezero.v6_contract', 'without')['identities']['v5_contract_descriptor'],
                         PINNED['v5_contract_descriptor'])   # the frozen v5 contract every v6 digest is computed over

    def test_the_capture_sources_neither_list_nor_statically_reach_a_v6_module(self):
        """STATIC reachability only: import statements in the capture's registered source files, followed at any depth.
        Dynamic imports (importlib with a computed name) and path-based reads are outside it; they are covered by the
        literal scans of the v6 test files: tests.test_v6_contract SourceScanTests
        (test_no_existing_source_imports_the_module_or_reads_an_exposed_name), tests.test_v6_data
        InvisibilityTests.test_nothing_imports_the_carrier and tests.test_v6_state_projector
        test_only_the_device_projector_imports_the_reference."""
        ImportIdentityAssertions.assert_capture_neither_lists_nor_reaches_v6(self)


class TokenLayoutTests(unittest.TestCase):
    def test_token_positions_are_the_v5_encoders(self):
        from pokezero import showdown
        from pokezero.v5_model import TOKEN_ROLES
        self.assertEqual(v6.FIELD_TOKEN, showdown.FIELD_TOKEN_OFFSET)
        self.assertEqual(v6.OWN_POKEMON_TOKENS[0], showdown.SELF_POKEMON_TOKEN_OFFSET)
        self.assertEqual(v6.OPPONENT_POKEMON_TOKENS[0], showdown.OPPONENT_POKEMON_TOKEN_OFFSET)
        self.assertEqual(v6.MOVE_TOKENS[0], showdown.ACTION_CANDIDATE_TOKEN_OFFSET)
        self.assertEqual(v6.TENDENCY_TOKEN, showdown.OPPONENT_TENDENCY_STATS_TOKEN_OFFSET)
        self.assertEqual(v6.OPPONENT_POKEMON_TOKENS, tuple(range(c.OPPONENT_OFFSET, c.OPPONENT_OFFSET + 6)))
        self.assertEqual([TOKEN_ROLES[t] for t in v6.OPPONENT_POKEMON_TOKENS], [2] * 6)   # opponent Pokemon, not belief
        self.assertEqual([TOKEN_ROLES[t] for t in v6.OWN_POKEMON_TOKENS], [1] * 6)
        self.assertEqual([TOKEN_ROLES[t] for t in v6.MOVE_TOKENS], [3] * 4)
        self.assertEqual(TOKEN_ROLES[v6.FIELD_TOKEN], 0)
        self.assertEqual(TOKEN_ROLES[v6.TENDENCY_TOKEN], 5)
        self.assertNotIn(c.BELIEF_OFFSET, v6.OPPONENT_POKEMON_TOKENS)
        self.assertEqual(v6.V6_TOKENS, len(TOKEN_ROLES))
        slot = v6.v0_catalogue_block('slot.v1')
        self.assertEqual(slot.v6_tokens, v6.OPPONENT_POKEMON_TOKENS)
        self.assertEqual(slot.v6_shape[1], showdown.BELIEF_FACT_BUCKET_COUNT)
        self.assertEqual(v6.v0_catalogue_block('state.hail.v1').v6_tokens, (v6.TENDENCY_TOKEN,))
        self.assertEqual(v6.v0_catalogue_block('state.side_timers.v1').v6_tokens, (v6.FIELD_TOKEN,))


class DescriptorTests(RefusalAssertions, unittest.TestCase):
    def test_catalogue(self):
        keys = [b.v6_key for b in v6.V0_CATALOGUE]
        self.assertEqual(keys, ['rows.universe.v1', 'rows.unknown.v1', 'labels.appended.v1', 'property.v1', 'slot.v1',
                                'state.hail.v1', 'state.side_timers.v1', 'state.delayed.v1', 'state.restrict.v1',
                                'state.locked.v1', 'state.stockpile.v1', 'rows.charge.v1', 'bag.overflow.v1',
                                'bag.disabled_move.v1'])
        for block in v6.V0_CATALOGUE:
            self.assertEqual(block.v6_status, 'DECLARED_ONLY')
            self.assertEqual(block.v6_initial_weight, 'ZERO')
        self.assertEqual(v6.v0_catalogue_block('rows.unknown.v1').v6_columns,
                         ('own_move', 'possible_move', 'possible_ability', 'possible_item', 'traced_ability', 'species'))
        self.assertEqual(v6.v0_catalogue_block('state.hail.v1').v6_shape, (29, 1))   # hail: one column
        self.assertEqual([f for f, _ in v6.v0_catalogue_block('slot.v1').v6_open], ['v6_rank', 'v6_rules'])
        self.assertIsNone(v6.v0_catalogue_block('slot.v1').v6_rank)
        self.assertRefuses(ValueError, 'not in the V0 catalogue', v6.v0_catalogue_block, 'state.screens.v1')

    def test_restrict_block_does_not_carry_the_opponents_disabled_move(self):
        restrict = v6.v0_catalogue_block('state.restrict.v1')
        self.assertEqual(restrict.v6_shape, (29, 3))
        self.assertEqual(restrict.v6_columns, ('taunt_turns', 'disable_turns', 'own_move_disabled'))
        self.assertEqual(restrict.v6_open, ())   # its divisors were filled at Showdown 24c80eef
        self.assertTrue(any('appended companion block' in rule for rule in restrict.v6_rules))
        for block in v6.V0_CATALOGUE:   # no open field claims to implement anything by being filled
            for _, filler in block.v6_open:
                self.assertNotRegex(filler, r'\bthe Captain\b|represented')

    def test_live_status_is_refused(self):
        for status in ('LIVE', 'live', 'ADMITTED', '', None, np.str_('DECLARED_ONLY'), np.array('DECLARED_ONLY')):
            with self.subTest(status=repr(status)):
                self.assertRefuses(ValueError, v6.LIVE_REFUSAL, descriptor, v6_status=status)

    def test_zero_start(self):
        for weight in ('RANDOM', np.str_('ZERO'), np.array('ZERO')):
            self.assertRefuses(ValueError, 'every block starts at zero weight', descriptor, v6_initial_weight=weight)

    def test_kind_fixes_carrier_and_entry(self):
        self.assertRefuses(ValueError, 'fixed by the block kind', descriptor, v6_carrier='v6_bag')
        self.assertRefuses(ValueError, 'fixed by the block kind', descriptor, v6_entry='EMBEDDING_SUM')
        self.assertRefuses(ValueError, 'fixed by the block kind', descriptor, v6_carrier=np.str_('v6_state'))
        self.assertRefuses(ValueError, 'fixed by the block kind', descriptor, v6_entry=np.array('TOKEN_TERM'))
        self.assertRefuses(ValueError, 'unknown block kind', descriptor, v6_kind='SCREENS')
        self.assertRefuses(ValueError, 'unknown block kind', descriptor, v6_kind=np.str_('STATE'))

    def test_identity_fields(self):
        for name in ('State.hail', 'state..hail', 'state.hail.', '1state', 'state-hail'):
            with self.subTest(name=name):
                self.assertRefuses(ValueError, 'dotted lowercase words', descriptor, v6_name=name)
        for version in (0, -1, True, 1.0, '1', np.int64(1)):
            with self.subTest(version=repr(version)):
                self.assertRefuses(ValueError, 'positive integer', descriptor, v6_version=version)
        self.assertEqual(descriptor(v6_version=2).v6_key, 'state.hail.v2')

    def test_every_string_is_exact_printable_ascii(self):
        class Text(str):
            pass
        astral, surrogates = '\U0001F600', '\ud83d\ude00'
        # The hazard: both forms serialise to the same JSON bytes, so they must never be admitted.
        self.assertEqual(json.dumps(astral, ensure_ascii=True), json.dumps(surrogates, ensure_ascii=True))
        bad_strings = (astral, surrogates, 'caf\u00e9', 'tab\there', 'new\nline', ' padded', '', Text('hail'),
                       np.str_('hail'))
        for bad in bad_strings:
            with self.subTest(bad=repr(bad)):
                self.assertRefuses(ValueError, v6.ASCII_REFUSAL, descriptor, v6_columns=(bad,))
                self.assertRefuses(ValueError, v6.ASCII_REFUSAL, descriptor, v6_rules=(bad,))
                self.assertRefuses(ValueError, v6.ASCII_REFUSAL, descriptor, v6_engine_facts=(bad,))
                self.assertRefuses(ValueError, v6.ASCII_REFUSAL, descriptor, v6_divisors=None,
                                   v6_open=(('v6_divisors', bad),))
                self.assertRaises(ValueError, descriptor, v6_name=bad)
        self.assertRefuses(ValueError, v6.ASCII_REFUSAL, descriptor, v6_divisors=None, v6_open=((Text('v6_divisors'), 'V6'),))
        hail = v6.v0_catalogue_block('state.hail.v1')
        self.assertRefuses(ValueError, v6.ASCII_REFUSAL, v6_observation, declaration=v6.V6Declaration((hail,)),
                           data={Text(hail.v6_key): np.zeros((29, 1), np.float32)})

    def test_every_field_has_an_exact_type(self):
        cases = dict(v6_tokens=([22], np.array([22]), (np.int64(22),), (True,)),
                     v6_shape=([29, 1], (np.int64(29), 1)),
                     v6_columns=(['hail_set_this_game_by_opponent'],),
                     v6_rules=(['x'],),
                     v6_engine_facts=(['x'],),
                     v6_divisors=([1.0], (1,), (np.float64(1.0),), (fractions.Fraction(1, 1),), (True,)),
                     v6_rank=(0.0, np.int64(0), False),
                     v6_open=([],))
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=repr(value)):
                    self.assertRaises(ValueError, descriptor, **{field: value})

    def test_shapes_columns_and_divisors(self):
        self.assertRefuses(ValueError, 'state and bag blocks are (29, columns)', descriptor, v6_shape=(28, 1))
        self.assertRefuses(ValueError, 'one per column', descriptor, v6_shape=(29, 2))
        self.assertRefuses(ValueError, 'one divisor per float column', descriptor, v6_divisors=(1.0, 2.0))
        for divisors in ((0.0,), (-5.0,), (float('nan'),), (float('inf'),), (fractions.Fraction(1, 10 ** 500),)):
            with self.subTest(divisors=repr(divisors)):
                self.assertRefuses(ValueError, 'divisors must be exact finite positive floats', descriptor,
                                   v6_divisors=divisors)
        rows = v6.v0_catalogue_block('rows.unknown.v1')
        self.assertRefuses(ValueError, 'without observation data has shape ()', rows._replace, v6_shape=(29, 6))
        bag = v6.v0_catalogue_block('bag.overflow.v1')
        self.assertRefuses(ValueError, 'name columns have no divisors', bag._replace, v6_divisors=(1.0,) * 6)
        self.assertRefuses(ValueError, 'only a slot block has a low-rank map', descriptor, v6_rank=64)

    def test_tokens(self):
        for tokens in ((22, 22), (23, 22), (29,), (-1,)):
            with self.subTest(tokens=tokens):
                self.assertRefuses(ValueError, 'tokens must be sorted', descriptor, v6_tokens=tokens)
        self.assertRefuses(ValueError, 'enters at least one', descriptor, v6_tokens=())
        labels = v6.v0_catalogue_block('labels.appended.v1')
        self.assertRefuses(ValueError, 'a label block enters no token', labels._replace, v6_tokens=(0,))

    def test_open_fields_are_exactly_the_empty_ones(self):
        self.assertRefuses(ValueError, 'None exactly when it is listed as open', descriptor, v6_divisors=None)
        self.assertRefuses(ValueError, 'None exactly when it is listed as open', descriptor,
                           v6_open=(('v6_divisors', 'someone'),))
        self.assertTrue(descriptor(v6_divisors=None, v6_open=(('v6_divisors', 'V6'),)).v6_is_open)
        self.assertRefuses(ValueError, 'distinct openable fields', descriptor, v6_divisors=None, v6_open=(('v6_name', 'x'),))
        for bad in ((('v6_divisors',),), ('v6_divisors',), (['v6_divisors', 'V6'],)):
            with self.subTest(bad=bad):
                self.assertRefuses(ValueError, 'open fields are a tuple of (field, filler) pairs', descriptor,
                                   v6_divisors=None, v6_open=bad)
        slot = v6.v0_catalogue_block('slot.v1')
        self.assertRefuses(ValueError, 'in field order', slot._replace, v6_open=tuple(reversed(slot.v6_open)))

    def test_records_are_immutable_and_every_reader_revalidates(self):
        """The validator checklist for an immutable record (WORKER-RULES.md), for both records. The values used below
        are spelled out here, not taken from the module's own tables."""
        import collections
        block = descriptor()
        good = fields_of(block)
        self.assertEqual(len(good), 15)
        before = block._v6_bytes
        # vars() update, object.__setattr__, attribute and item assignment: there is nothing to write to.
        with self.assertRaises(TypeError):
            vars(block)
        with self.assertRaises((AttributeError, TypeError)):
            object.__setattr__(block, 'v6_status', 'LIVE')
        with self.assertRaises(AttributeError):
            block.v6_status = 'LIVE'
        with self.assertRaises(TypeError):
            block[12] = 'LIVE'
        with self.assertRaises(AttributeError):
            object.__setattr__(block, '__weakref__', None)
        # Opaque: no sequence protocol, nothing to iterate, index or unpack.
        for call in (lambda: iter(block), lambda: len(block), lambda: block[0], lambda: [*block]):
            with self.assertRaises(TypeError):
                call()
        for name in ('__iter__', '__len__', '__getitem__', '_asdict', '_fields', 'count', 'index'):
            self.assertFalse(hasattr(block, name), name)
        # The private store is written once, by the constructor: registering a built record again is refused.
        self.assertRefuses(ValueError, 'registered once', v6._register, block, fields_of(v6.v0_catalogue_block('state.stockpile.v1')))
        # Re-initialisation changes nothing.
        block.__init__(*fields_of(v6.v0_catalogue_block('state.stockpile.v1')))
        self.assertEqual(fields_of(block), good)
        self.assertEqual(block._v6_bytes, before)
        payload = block.v6_payload()
        payload['status'] = 'LIVE'
        self.assertEqual(block.v6_payload()['status'], 'DECLARED_ONLY')   # a decoded copy, not the held value
        # _replace with an invalid value goes through the validating constructor.
        self.assertRefuses(ValueError, v6.LIVE_REFUSAL, block._replace, v6_status='LIVE')
        self.assertRefuses(ValueError, 'not descriptor fields', block._replace, v6_extra=1)
        # Made without the constructor: every reader refuses, in order (type, length, field types, values).
        made = lambda values: forge(v6.V6BlockDescriptor, tuple(values))
        unregistered = object.__new__(v6.V6BlockDescriptor)
        live = made(good[:12] + ('LIVE',) + good[13:])
        too_long = made(good + ('extra',))
        too_short = made(good[:-1])
        user_string = made((collections.UserString('state.hail'),) + good[1:])
        renamed = made(good[:7] + (('a', 'b'),) + good[8:])   # two columns for a one-column shape
        cases = ((unregistered, 'not built by its constructor'), (live, v6.LIVE_REFUSAL), (too_long, 'wrong number of fields'), (too_short, 'wrong number of fields'),
                 (user_string, 'v6_name is a UserString'), (renamed, 'one per column'))
        healthy = v6.V6Declaration((descriptor(),))
        for value, message in cases:
            with self.subTest(case=message):
                self.assertRefuses(ValueError, message, v6.V6Declaration, (value,))
                smuggled = forge(v6.V6Declaration, ((value,), healthy.v6_base))
                for call in (lambda: v6.v6_contract_descriptor(smuggled), lambda: v6.V6Observation(v5_observation(), smuggled, {}),
                             lambda: smuggled.v6_extend(), lambda: smuggled.v6_is_extension_of(healthy),
                             lambda: healthy.v6_is_extension_of(smuggled)):
                    self.assertRefuses(ValueError, message, call)
        self.assertRefuses(ValueError, 'block name ' + v6.ASCII_REFUSAL, descriptor,
                           v6_name=collections.UserString('state.hail'))   # a str-like value at construction
        with self.assertRaises(TypeError):
            v6.V6BlockDescriptor(*good[:-1])   # an omitted field
        # The same for the declaration.
        declaration = v6.V6Declaration((descriptor(),))
        with self.assertRaises(TypeError):
            vars(declaration)
        with self.assertRaises((AttributeError, TypeError)):
            object.__setattr__(declaration, 'v6_blocks', ())
        with self.assertRaises(AttributeError):
            declaration.v6_blocks = ()
        with self.assertRaises(TypeError):
            declaration[0] = ()
        for call in (lambda: iter(declaration), lambda: len(declaration), lambda: declaration[0]):
            with self.assertRaises(TypeError):
                call()
        digest = declaration.v6_digest
        declaration.__init__((), 'x')
        self.assertEqual(declaration.v6_digest, digest)
        self.assertRefuses(ValueError, 'a declaration is a tuple', declaration._replace, v6_blocks=[descriptor()])
        class SubDeclaration(v6.V6Declaration):
            pass
        self.assertRefuses(ValueError, 'exact V6Declaration', SubDeclaration, (descriptor(),))
        sub = forge(SubDeclaration, fields_of(declaration))
        plain = fields_of(declaration)
        other_base = declaration.v6_base.replace(declaration.v6_payload()['base']['contract_descriptor_sha256'], 'f' * 64)
        made = lambda values: forge(v6.V6Declaration, tuple(values))
        cases = ((made(fields_of(declaration) + ('extra',)), 'wrong number of fields'),
                 (made(fields_of(declaration)[:1]), 'wrong number of fields'),
                 (object.__new__(v6.V6Declaration), 'not built by its constructor'),
                 (made((declaration.v6_blocks, collections.UserString(declaration.v6_base))), 'its v5 base is a UserString'),
                 (made((declaration.v6_blocks, other_base)), 'built over another v5 base'),
                 (made(((descriptor(),) * 2, declaration.v6_base)), 'once per declaration'))
        for value, message in cases:
            with self.subTest(case=message):
                for call in (lambda: v6.v6_contract_descriptor(value), lambda: v6.V6Observation(v5_observation(), value, {}),
                             lambda: value.v6_extend(), lambda: healthy.v6_is_extension_of(value)):
                    self.assertRefuses(ValueError, message, call)
        for value in (sub, plain):
            self.assertRefuses(ValueError, 'V6Declaration', v6.v6_contract_descriptor, value)
            self.assertRefuses(ValueError, 'V6Declaration', healthy.v6_is_extension_of, value)
        self.assertNotEqual(plain, declaration)   # equality is of the exact type
        self.assertNotEqual(declaration, plain)
        with self.assertRaises(TypeError):
            v6.V6Declaration()   # an omitted field
        # The accessors that emit an identity check the record first (all but the current-base check).
        broken_block = forge(v6.V6BlockDescriptor, fields_of(descriptor())[:-1])
        smuggled = made(((broken_block,), declaration.v6_base))
        for call in (lambda: smuggled.v6_digest, smuggled.v6_payload, smuggled._replace,
                     lambda: smuggled.v6_carrier_layout('v6_state'), lambda: smuggled.v6_same_blocks(healthy),
                     lambda: healthy.v6_same_blocks(smuggled)):
            self.assertRefuses(ValueError, 'wrong number of fields', call)
        foreign = v6.V6Declaration((descriptor(),), other_base)   # restored from another v5 base: has an identity
        self.assertNotEqual(foreign.v6_digest, healthy.v6_digest)
        self.assertRefuses(ValueError, 'built over another v5 base', v6.v6_contract_descriptor, foreign)
        # The base text is the canonical JSON of exactly the three base fields.
        canonical = declaration.v6_base
        for base, message in (('x', 'not canonical JSON'), (canonical.replace(':', ': ', 1), 'not canonical JSON'),
                              (canonical + ' ', 'printable-ASCII'), ('{"a":"b"}', 'three base fields'),
                              (canonical[:-1] + ',"extra":"x"}', 'three base fields'),
                              (collections.UserString(canonical), 'its v5 base is a UserString')):
            with self.subTest(base=base[:30]):
                self.assertRefuses(ValueError, message, v6.V6Declaration, (descriptor(),), base)
        # Pickling and copying go through the validating constructor and keep the identity.
        import copy
        import pickle
        for restored in (pickle.loads(pickle.dumps(healthy)), copy.deepcopy(healthy), copy.copy(healthy)):
            self.assertIs(type(restored), v6.V6Declaration)
            self.assertEqual(restored, healthy)
            self.assertEqual(restored.v6_digest, healthy.v6_digest)
        self.assertEqual(pickle.loads(pickle.dumps(descriptor())), descriptor())
        self.assertEqual(v6.v6_contract_descriptor(healthy)['declaration_sha256'], healthy.v6_digest)   # control

    def test_the_records_representation_checks_the_record_before_formatting(self):
        """Worker rule 9b on the representation of the two contract records: each defines its own __repr__ (none is
        inherited from a generated one) which checks the record first: exact type by type(), never by a receiver's
        __class__; registered; intact fields. A record that is not intact formats as a fixed placeholder, never its
        fields and never raising (v5_cuda_training_component.tensor_tree_sha digests repr() of non-tensor values); a
        valid record formats as the earlier dataclass did."""
        executed = []

        class Impostor:
            @property
            def __class__(self):
                executed.append(True)
                return v6.V6BlockDescriptor
        block, declaration = descriptor(), catalogue()
        for cls, record in ((v6.V6BlockDescriptor, block), (v6.V6Declaration, declaration)):
            placeholder = f'<{cls.__name__}, not intact>'
            for label, receiver in (('None', None), ('a plain tuple', ('state', 1)), ('an impostor', Impostor()),
                                    ('unregistered', object.__new__(cls)), ('the other record', block
                                    if cls is v6.V6Declaration else declaration)):
                with self.subTest(record=cls.__name__, receiver=label):
                    self.assertEqual(cls.__repr__(receiver), placeholder)
            self.assertEqual(repr(record), _dataclass_repr(record))
        self.assertEqual(executed, [])
        for cls in (v6.V6BlockDescriptor, v6.V6Declaration):
            self.assertIn('__repr__', vars(cls))

    def test_every_public_reader_refuses_every_malformed_record(self):
        """Worker rules 6, 7 and 9. Every public callable of the module is classified in MODULE_CALLABLES (with its
        argument names), and every public method and property of the two record types has a reader below; an
        unclassified name fails the test. Each reader is called through the class, with the record as ``self`` and as
        an argument, on every generated form of two fixtures: an OPEN descriptor with non-empty nested open-field pairs
        (slot.v1) and a closed one (state.hail.v1), alone and inside a declaration, and the declaration itself.
        A malformed form must be refused with ValueError, never another exception and never a value. The forms that
        are well formed are listed by hand (WELL_FORMED), and their expected values are computed here from plain field
        values (plain_payload, plain_digest), not by the module."""
        import collections
        import copy
        import inspect
        D, L = v6.V6BlockDescriptor, v6.V6Declaration
        raw = lambda cls, values: forge(cls, tuple(values))

        class SubD(D):   # overrides inherited dispatch targets (worker rule 9b): the class's own code must not use them
            def __eq__(self, other):
                return True

            def __hash__(self):
                return 0

            def v6_payload(self):
                return {}

            v6_key = property(lambda self: 'forged.v1')

        class SubL(L):
            def __eq__(self, other):
                return True

            def __hash__(self):
                return 0

            def v6_payload(self):
                return {}

            v6_digest = property(lambda self: '0' * 64)

        def outcome(call):
            try:
                return ('value', call())
            except ValueError:
                return ('refused',)
            except Exception as error:   # any other exception type is a failure of the reader
                return ('other', type(error).__name__, str(error)[:200])

        # The module's public callables, classified by hand.
        public_module = {n for n in dir(v6) if not n.startswith('_') and callable(getattr(v6, n))}
        self.assertEqual(public_module, set(MODULE_CALLABLES))
        for name, (role, arguments) in MODULE_CALLABLES.items():
            if role == 'taker':
                self.assertTrue(set(arguments) <= set(inspect.signature(getattr(v6, name)).parameters), name)
        self.assertEqual(tuple(inspect.signature(D).parameters), DESCRIPTOR_FIELDS)
        self.assertEqual(tuple(inspect.signature(L).parameters), DECLARATION_FIELDS)

        slot_values = fields_of(v6.v0_catalogue_block('slot.v1'))
        hail_values = fields_of(v6.v0_catalogue_block('state.hail.v1'))
        stockpile = v6.v0_catalogue_block('state.stockpile.v1')
        self.assertTrue(slot_values[14] and all(type(pair) is tuple and len(pair) == 2 for pair in slot_values[14]))
        slot = D(*slot_values)
        base = catalogue().v6_base
        healthy = L((slot, stockpile))
        decl_values = ((slot, stockpile), base)

        def generated(label, cls, sub, values):
            """(fixture, case label, record, the plain values of a well-formed record or None)."""
            extra = []
            yield label, 'over-long', raw(cls, values + (extra,)), None
            mutated = []
            record = raw(cls, values + (mutated,))
            mutated.append('changed after construction')
            yield label, 'over-long, extra element mutated afterwards', record, None
            yield label, 'shortened', raw(cls, values[:-1]), None
            yield label, 'not built by its constructor', object.__new__(cls), None
            yield label, 'subclass', raw(sub, values), None
            yield label, 'plain tuple', values, None
            for index, value in enumerate(values):
                name = FIELD_NAMES[cls][index]
                change = lambda new: values[:index] + (new,) + values[index + 1:]
                if type(value) is str:
                    yield label, f'{name} str-like', raw(cls, change(collections.UserString(value))), None
                if type(value) is int:
                    yield label, f'{name} bool', raw(cls, change(bool(value))), None
                if type(value) is tuple:
                    forms = [('a list', list(value)), ('a list subclass equal to tuple', EqualsTuple(value)),
                             ('a wrong element', value + (object(),)), ('empty', ()), ('an entry removed', value[1:])]
                    if any(type(v) is str for v in value):
                        forms.append(('a str-like element', tuple(collections.UserString(v) if type(v) is str else v for v in value)))
                    if any(type(v) is int for v in value):
                        forms.append(('a bool element', tuple(bool(v) if type(v) is int else v for v in value)))
                    if any(type(v) is tuple for v in value):   # nested pairs (v6_open)
                        forms.append(('a nested pair as a list', tuple(list(v) if type(v) is tuple else v for v in value)))
                        forms.append(('a nested str-like', tuple(tuple(collections.UserString(x) for x in v) if type(v) is tuple else v
                                                                for v in value)))
                    for form, new in forms:
                        well = (label, name, form) in WELL_FORMED
                        yield label, f'{name} {form}', raw(cls, change(new)), change(new) if well else None

        def descriptor_readers(first):
            return {
                'v6_key': lambda r: D.v6_key.fget(r), 'v6_is_open': lambda r: D.v6_is_open.fget(r),
                'v6_dtype': lambda r: D.v6_dtype.fget(r), '_v6_bytes': lambda r: D._v6_bytes.fget(r),
                'v6_payload': lambda r: D.v6_payload(r), '_replace': lambda r: D._replace(r, v6_version=2),
                '__reduce__': lambda r: D.__reduce__(r), '__hash__': lambda r: D.__hash__(r),
                '__eq__': lambda r: D.__eq__(r, slot), '__eq__ reflected': lambda r: D.__eq__(slot, r),
                '__ne__': lambda r: D.__ne__(r, slot),
                'pickle': lambda r: pickle.loads(pickle.dumps(r)), 'copy': copy.copy, 'deepcopy': copy.deepcopy,
                'V6Declaration': lambda r: L((r,)), 'v6_extend': lambda r: L(()).v6_extend(r),
                **{name: (lambda name: lambda r: getattr(D, name).fget(r))(name) for name in DESCRIPTOR_FIELDS}}

        def declaration_readers(key):
            return {
                'v6_digest': lambda r: L.v6_digest.fget(r), 'v6_keys': lambda r: L.v6_keys.fget(r),
                '_v6_bytes': lambda r: L._v6_bytes.fget(r), 'v6_payload': lambda r: L.v6_payload(r),
                'v6_block': lambda r: L.v6_block(r, key), 'v6_extend': lambda r: L.v6_extend(r),
                'v6_is_extension_of': lambda r: L.v6_is_extension_of(r, L(())),
                'v6_same_blocks': lambda r: L.v6_same_blocks(r, healthy),
                'v6_carrier_layout': lambda r: L.v6_carrier_layout(r, 'v6_state'),
                '_replace': lambda r: L._replace(r, v6_blocks=()), '_verified': lambda r: L._verified(r),
                '__reduce__': lambda r: L.__reduce__(r), '__hash__': lambda r: L.__hash__(r), '__eq__': lambda r: L.__eq__(r, healthy),
                '__eq__ reflected': lambda r: L.__eq__(healthy, r), '__ne__': lambda r: L.__ne__(r, healthy),
                'pickle': lambda r: pickle.loads(pickle.dumps(r)), 'copy': copy.copy, 'deepcopy': copy.deepcopy,
                'as the argument of v6_is_extension_of': lambda r: healthy.v6_is_extension_of(r),
                'as the argument of v6_same_blocks': lambda r: healthy.v6_same_blocks(r),
                'v6_contract_descriptor': lambda r: v6.v6_contract_descriptor(r),
                'V6Observation': lambda r: v6.V6Observation(v5_observation(), r, {}),
                **{name: (lambda name: lambda r: getattr(L, name).fget(r))(name) for name in DECLARATION_FIELDS}}

        # Completeness of the readers: every public method and property, and the protocol and equality operations.
        for cls, readers in ((D, descriptor_readers('x')), (L, declaration_readers('x'))):
            public = {n for n in dir(cls) if not n.startswith('_')}
            self.assertEqual(public - set(readers), set(), cls.__name__)
            self.assertTrue({'_replace', '__hash__', '__eq__', '__reduce__', 'pickle', 'copy'} <= set(readers))
            for name in ('__iter__', '__len__', '__getitem__', '_asdict', '_fields', 'count', 'index'):
                self.assertFalse(hasattr(cls, name), name)   # opaque: no sequence protocol to read through
        # Python's own protocol and equality on a plain tuple or a subclass run no v6 code or compare unequal.
        not_for_plain = {'pickle', 'copy', 'deepcopy'}
        # A foreign or subclass RECEIVER is refused by every method (unbound calls included, worker rule 9b); a
        # foreign OTHER operand of an intact record is simply unequal.
        equality = {'__eq__ reflected': False}

        cases = []
        disabled_values = fields_of(v6.v0_catalogue_block('bag.disabled_move.v1'))   # the appended BAG block
        for label, values in (('slot', slot_values), ('hail', hail_values), ('disabled', disabled_values)):
            for fixture_label, case, record, well in generated(label, D, SubD, values):
                cases.append((f'descriptor {fixture_label} {case}', 'descriptor', descriptor_readers(values[0]), record, well))
                if type(record) is D:
                    inside = raw(L, ((record, stockpile), base))
                    inside_well = ((well, fields_of(stockpile)), base) if well is not None else None
                    cases.append((f'declaration holding descriptor {fixture_label} {case}', 'declaration',
                                  declaration_readers(f'{values[0]}.v{values[1]}'), inside, inside_well))
        for fixture_label, case, record, well in generated('declaration', L, SubL, decl_values):
            if well is not None:
                well = (tuple(fields_of(b) for b in well[0]), well[1])
            cases.append((f'declaration {case}', 'declaration', declaration_readers('state.stockpile.v1'), record, well))
        cases.append(('declaration with a duplicate block', 'declaration', declaration_readers('state.stockpile.v1'),
                      raw(L, ((slot, slot), base)), None))
        refused = checked = 0
        for label, kind, readers, record, well in cases:
            for name, call in readers.items():
                if type(record) is tuple and name in not_for_plain:
                    continue
                with self.subTest(case=label, reader=name):
                    got = outcome(lambda: call(record))
                    self.assertNotEqual(got[0], 'other', got)
                    if well is None:
                        if name in equality and type(record) is not (D if kind == 'descriptor' else L):
                            self.assertEqual(got, ('value', equality[name]))   # a subclass or plain tuple: unequal
                        else:
                            self.assertEqual(got, ('refused',))
                            refused += 1
                        continue
                    checked += 1
                    if kind == 'declaration' and name == 'v6_block':   # a well-formed declaration without the key
                        keys = [f'{b[0]}.v{b[1]}' for b in well[0]]
                        if not any(key in keys for key in ('state.stockpile.v1', 'slot.v1', 'state.hail.v1')):
                            self.assertEqual(got, ('refused',))
                            continue
                    self.assertEqual(got[0], 'value', got)
                    if kind == 'descriptor' and name == 'v6_payload':
                        self.assertEqual(got[1], plain_payload(well))
                    elif kind == 'descriptor' and name == 'v6_key':
                        self.assertEqual(got[1], f'{well[0]}.v{well[1]}')
                    elif kind == 'descriptor' and name in DESCRIPTOR_FIELDS:
                        self.assertEqual(got[1], well[DESCRIPTOR_FIELDS.index(name)])
                    elif kind == 'declaration' and name == 'v6_digest':
                        self.assertEqual(got[1], plain_digest(well[0], well[1]))
        self.assertGreater(refused, 3000)
        self.assertGreater(checked, 300)
        # Plain tuples compare unequal to both records, both ways, and are never their keys.
        for record in (slot, healthy):
            plain = fields_of(record)
            self.assertFalse(plain == record)
            self.assertFalse(record == plain)
            self.assertTrue(plain != record)
            self.assertNotIn(plain, {record: 1})
        # Unbound calls with foreign receivers, both operand orders (worker rule 9b): refused, never answered.
        for cls, record in ((D, slot), (L, healthy)):
            for receiver, other in ((None, None), (None, record), (fields_of(record), record), (object(), record)):
                for method in (cls.__eq__, cls.__ne__, cls.__hash__):
                    with self.subTest(cls=cls.__name__, method=method.__name__, receiver=type(receiver).__name__):
                        args = (receiver,) if method is cls.__hash__ else (receiver, other)
                        self.assertEqual(outcome(lambda: method(*args)), ('refused',))
            self.assertIs(cls.__eq__(record, None), False)   # an intact receiver, a foreign other: unequal
            self.assertIs(cls.__ne__(record, None), True)

    def test_type_checks_are_by_identity_and_equality_checks_both_operands(self):
        """Worker rule 9, from #2115's review. (1) A list whose type compares equal to tuple, as the open-field list of
        an OPEN descriptor, is refused everywhere, so an admitted declaration cannot change identity in place. (2) A
        forged record (True for version 1) neither compares equal to nor hashes with the registered one. (3) The v5
        base digest held by a declaration is exactly 64 lowercase hex characters."""
        slot = v6.v0_catalogue_block('slot.v1')
        self.assertTrue(slot.v6_open)
        sneaky = EqualsTuple(slot.v6_open)
        self.assertTrue(type(sneaky) in (tuple,))   # the hole: membership uses ==
        self.assertRefuses(ValueError, 'v6_open is a EqualsTuple', slot._replace, v6_open=sneaky)
        values = fields_of(slot)
        forged = forge(v6.V6BlockDescriptor, values[:14] + (sneaky,))
        declaration = forge(v6.V6Declaration, ((forged,), catalogue().v6_base))
        for call in (lambda: declaration.v6_digest, lambda: v6.v6_contract_descriptor(declaration),
                     lambda: v6.V6Declaration((forged,)), lambda: forged.v6_payload()):
            self.assertRefuses(ValueError, 'v6_open is a EqualsTuple', call)
        sneaky.append(('v6_rules', 'changed in place'))   # mutating it changes nothing admitted
        self.assertRefuses(ValueError, 'v6_open is a EqualsTuple', lambda: declaration.v6_digest)
        # (2) equality and hashing check both operands.
        hail = v6.v0_catalogue_block('state.hail.v1')
        hail_values = fields_of(hail)
        true_values = hail_values[:1] + (True,) + hail_values[2:]
        self.assertTrue(true_values == hail_values and hash(true_values) == hash(hail_values))   # the hole: 1 == True
        true_version = forge(v6.V6BlockDescriptor, true_values)
        for call in (lambda: true_version == hail, lambda: hail == true_version, lambda: true_version != hail,
                     lambda: hash(true_version), lambda: {hail: 1}[true_version]):
            self.assertRefuses(ValueError, 'v6_version is a bool', call)
        genuine = v6.V6Declaration((hail,))
        forged_declaration = forge(v6.V6Declaration, ((true_version,), genuine.v6_base))
        for call in (lambda: forged_declaration == genuine, lambda: genuine == forged_declaration,
                     lambda: hash(forged_declaration), lambda: {genuine: 1}[forged_declaration]):
            self.assertRefuses(ValueError, 'v6_version is a bool', call)
        self.assertEqual({genuine: 1}[v6.V6Declaration((hail,))], 1)   # control
        for record in (hail, genuine):
            plain = fields_of(record)
            for compare, expected in ((lambda: plain == record, False), (lambda: record == plain, False),
                                      (lambda: record != plain, True), (lambda: plain != record, True)):
                try:
                    got = compare()
                except Exception as error:   # a failure by assertion, never an error
                    self.fail(f'comparing a record with a plain tuple raised {error!r}')
                self.assertIs(got, expected)
        # (3) the v5 base digest's syntax.
        base = json.loads(genuine.v6_base)
        for digest in ('x', '3' * 63, '3' * 65, base['contract_descriptor_sha256'].upper(), 'g' * 64, '3' * 63 + 'G'):
            changed = json.dumps({**base, 'contract_descriptor_sha256': digest}, sort_keys=True, separators=(',', ':'))
            with self.subTest(digest=digest):
                self.assertRefuses(ValueError, 'declaration changed after construction', v6.V6Declaration, (hail,), changed)
        historical = json.dumps({**base, 'contract_descriptor_sha256': '0123456789abcdef' * 4}, sort_keys=True,
                                separators=(',', ':'))
        self.assertNotEqual(v6.V6Declaration((hail,), historical).v6_digest, genuine.v6_digest)   # a historical base

    def test_the_store_guards_a_reused_id_and_a_late_cleanup(self):
        """The private store's two guards, made deterministic: every record gets the same id, and cleanup is deferred
        until the test runs it. (1) A record whose id is taken by another, live record fetches nothing. (2) A late
        cleanup of a dead record does not remove the entry a new record has since written under the same id. (3)
        Cleanup is never run at interpreter exit."""
        deferred = []

        class Cleanup:
            atexit = True

        def finalize(record, callback, *args):
            cleanup = Cleanup()
            deferred.append((cleanup, callback, args))
            return cleanup

        class Record:
            __slots__ = ('__weakref__',)

        register, fetch = v6._record_store(id_of=lambda record: 1, finalize=finalize)
        first, second = Record(), Record()
        register(first, ('first',))
        self.assertEqual(fetch(first), ('first',))
        self.assertIsNone(fetch(second))   # the same id, but the entry is the first record's
        del first   # collected now; its cleanup is still queued
        register(second, ('second',))
        _, callback, args = deferred[0]
        callback(*args)   # the first record's late cleanup (the second record's own cleanup stays queued)
        self.assertEqual(fetch(second), ('second',))
        self.assertEqual([cleanup.atexit for cleanup, _, _ in deferred], [False, False])

    def test_typed_run_json_refuses_both_records(self):
        """The one stricter change at a v5 path: the run journal's JSON encoder turned the earlier dataclass records into
        dicts; it refuses the opaque records."""
        from pokezero import v5_run
        for record in (v6.v0_catalogue_block('slot.v1'), catalogue()):
            with self.subTest(record=type(record).__name__):
                self.assertRefuses(TypeError, 'typed run JSON required', v5_run._json, record)
                self.assertRefuses(TypeError, 'typed run JSON required', v5_run._sha, {'block': record})

    def test_the_catalogue_accessor_checks_the_registry(self):
        block = v6.v0_catalogue_block('state.hail.v1')
        self.assertIs(block, v6.V0_CATALOGUE[5])
        with patch.object(v6, 'V0_CATALOGUE', list(v6.V0_CATALOGUE)):
            self.assertRefuses(ValueError, 'the V0 catalogue is a tuple', v6.v0_catalogue_block, 'state.hail.v1')
        broken = forge(v6.V6BlockDescriptor, fields_of(block)[:-1])
        with patch.object(v6, 'V0_CATALOGUE', v6.V0_CATALOGUE[:5] + (broken,) + v6.V0_CATALOGUE[6:]):
            self.assertRefuses(ValueError, 'wrong number of fields', v6.v0_catalogue_block, 'state.hail.v1')


class DeclarationTests(RefusalAssertions, unittest.TestCase):
    def oracle(self, blocks, base_sha256=None):
        """The digest formula, written out independently of the module."""
        def payload(b):
            return {'name': b.v6_name, 'version': b.v6_version, 'kind': b.v6_kind, 'carrier': b.v6_carrier,
                    'entry': b.v6_entry, 'tokens': list(b.v6_tokens),
                    'shape': None if b.v6_shape is None else list(b.v6_shape),
                    'columns': None if b.v6_columns is None else list(b.v6_columns),
                    'divisors': None if b.v6_divisors is None else list(b.v6_divisors), 'rank': b.v6_rank,
                    'rules': None if b.v6_rules is None else list(b.v6_rules), 'engine_facts': list(b.v6_engine_facts),
                    'status': b.v6_status, 'initial_weight': b.v6_initial_weight, 'open': [list(e) for e in b.v6_open]}
        return sha_json({'schema': 'pokezero.v6.block_declaration.v1', 'observation_schema': 'pokezero.observation.v6',
                         'training_schema': 'pokezero.training_contract.v6',
                         'base': {'observation_schema': 'pokezero.observation.v5',
                                  'training_schema': 'pokezero.training_contract.v5',
                                  'contract_descriptor_sha256': base_sha256 or PINNED['v5_contract_descriptor']},
                         'blocks': [payload(b) for b in blocks]})

    def test_schema_strings(self):
        self.assertEqual(v6.OBSERVATION_SCHEMA_VERSION_V6, 'pokezero.observation.v6')
        self.assertEqual(v6.TRAINING_CONTRACT_SCHEMA_V6, 'pokezero.training_contract.v6')
        self.assertNotEqual(v6.OBSERVATION_SCHEMA_VERSION_V6, c.OBSERVATION_SCHEMA_VERSION_V5)
        self.assertNotEqual(v6.TRAINING_CONTRACT_SCHEMA_V6, c.TRAINING_CONTRACT_SCHEMA)

    def test_digest_formula_and_pins(self):
        self.assertEqual(v6.V6Declaration(()).v6_digest, self.oracle(()))
        self.assertEqual(catalogue().v6_digest, self.oracle(v6.V0_CATALOGUE))
        self.assertEqual(v6.V6Declaration(()).v6_digest, PINNED['empty'])
        self.assertEqual(catalogue().v6_digest, PINNED['catalogue'])

    def test_the_disabled_move_block_is_appended(self):
        """The opponent's disabled move is one appended BAG block; appending it moved the catalogue digest and changed
        no earlier block and no earlier column position. Its fields are spelled out here."""
        appended = v6.V0_CATALOGUE[len(CATALOGUE_BEFORE_DISABLED_MOVE):]
        self.assertEqual(tuple(b.v6_key for b in appended), APPENDED_AFTER_DURATION_FILLS)
        before = v6.V6Declaration(CATALOGUE_BEFORE_DISABLED_MOVE)
        self.assertEqual(before.v6_digest, PINNED['catalogue_before_disabled_move'])
        self.assertTrue(catalogue().v6_is_extension_of(before))
        self.assertEqual(catalogue().v6_digest, self.oracle(v6.V0_CATALOGUE))
        block = v6.v0_catalogue_block('bag.disabled_move.v1')
        self.assertEqual(fields_of(block)[:10], ('bag.disabled_move', 1, 'BAG', 'v6_bag', 'EMBEDDING_SUM',
                                                 (7, 8, 9, 10, 11, 12), (29, 1), ('opponent_disabled_move',), (), 0))
        self.assertEqual((block.v6_status, block.v6_initial_weight, block.v6_open), ('DECLARED_ONLY', 'ZERO', ()))
        self.assertEqual(block.v6_dtype, 'int64')
        rule = ('Record the move named by a successful public Disable start on the opposing Pokemon. Clear it to 0 on '
                'Disable end, when that Pokemon leaves the field (including forced switching and Baton Pass), or when '
                'it faints, whether or not a Disable end line is emitted. It is not inherited by a replacement and '
                'does not revive on re-entry. Never infer an unannounced name.')
        self.assertEqual(block.v6_rules[0], rule)
        self.assertEqual(block.v6_engine_facts, (rule,))
        self.assertEqual(block.v6_rules[1:], ("the value is the move's row id in the move family, so name dropout's "
                                              'unknown row for that family applies; no new vocabulary rows',
                                              'padding id 0 adds nothing'))
        self.assertEqual(catalogue().v6_carrier_layout('v6_bag'),
                         (('bag.overflow.v1', 0, 6), ('bag.disabled_move.v1', 6, 7)))
        for carrier in v6.OBSERVATION_CARRIERS:
            if carrier != 'v6_bag':
                self.assertEqual(catalogue().v6_carrier_layout(carrier), before.v6_carrier_layout(carrier))

    def test_the_duration_fills_are_append_consistent(self):
        """Filling the three duration blocks moved the catalogue digest and nothing else: reopening them recovers the
        earlier digest exactly; no other block's bytes, and no carrier layout, changed."""
        reopened = tuple(before_duration_fills(b) for b in CATALOGUE_BEFORE_DISABLED_MOVE)
        self.assertEqual(v6.V6Declaration(reopened).v6_digest, CATALOGUE_BEFORE_DURATION_FILLS)
        self.assertNotEqual(catalogue().v6_digest, CATALOGUE_BEFORE_DURATION_FILLS)
        self.assertEqual([b.v6_key for b in CATALOGUE_BEFORE_DISABLED_MOVE], list(BLOCK_SHA256_BEFORE_DURATION_FILLS))
        sha = lambda block: hashlib.sha256(block._v6_bytes).hexdigest()
        for now, before in zip(v6.V0_CATALOGUE, reopened):
            pinned = BLOCK_SHA256_BEFORE_DURATION_FILLS[now.v6_key]
            if now.v6_key in RULES_BEFORE_DURATION_FILLS:
                self.assertFalse(now.v6_is_open, now.v6_key)
                self.assertNotEqual(sha(now), pinned)
                self.assertEqual(sha(before), pinned, now.v6_key)   # reopened, it is byte-for-byte the old descriptor
                self.assertEqual((now.v6_shape, now.v6_columns, now.v6_tokens, now.v6_carrier),
                                 (before.v6_shape, before.v6_columns, before.v6_tokens, before.v6_carrier))
                self.assertEqual(now.v6_rules[:len(before.v6_rules)], before.v6_rules)   # rules only appended
            else:
                self.assertEqual(sha(now), pinned, now.v6_key)   # unchanged, against independently pinned bytes
        for carrier in v6.OBSERVATION_CARRIERS:
            self.assertEqual(v6.V6Declaration(CATALOGUE_BEFORE_DISABLED_MOVE).v6_carrier_layout(carrier),
                             v6.V6Declaration(reopened).v6_carrier_layout(carrier))
        self.assertEqual({b.v6_key: b.v6_divisors for b in v6.V0_CATALOGUE if b.v6_key in RULES_BEFORE_DURATION_FILLS},
                         {'state.delayed.v1': (3.0, 3.0), 'state.restrict.v1': (2.0, 6.0, 1.0),
                          'state.locked.v1': (5.0, 5.0)})

    def test_the_duration_rules_state_the_convention_and_the_pin(self):
        pin = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
        for key in RULES_BEFORE_DURATION_FILLS:
            rules = ' '.join(v6.v0_catalogue_block(key).v6_rules)
            self.assertIn(pin, rules, key)
        delayed = ' '.join(v6.v0_catalogue_block('state.delayed.v1').v6_rules)
        self.assertIn('a countdown', delayed)
        self.assertIn('3 on the turn Future Sight or Doom Desire is used', delayed)
        for key in ('state.restrict.v1', 'state.locked.v1'):
            rules = ' '.join(v6.v0_catalogue_block(key).v6_rules)
            self.assertIn('1-based count of turns active as seen at the request', rules, key)
            self.assertIn('0 means absent, and only absent', rules, key)
            self.assertIn('different hidden remaining lengths give byte-identical columns', rules, key)
            self.assertIn('(Baton Pass, Explosion, a KO) reads 1', rules, key)
        self.assertIn('Uproar', ' '.join(v6.v0_catalogue_block('state.locked.v1').v6_rules))
        restrict = ' '.join(v6.v0_catalogue_block('state.restrict.v1').v6_rules)
        # The Disable extra turn applies when the target has NO move still queued (data/mods/gen4/moves.ts onStart:
        # `if (!this.queue.willMove(pokemon)) duration++`), ordinarily because it has already moved.
        self.assertIn('plus one when the target has no move still queued that turn', restrict)
        self.assertNotIn('has not moved yet', restrict)
        self.assertIn('a hit on a substitute does not advance it', ' '.join(v6.v0_catalogue_block('state.locked.v1').v6_rules))
        self.assertIn('fails without refreshing it', ' '.join(v6.v0_catalogue_block('state.delayed.v1').v6_rules))

    def test_the_v5_base_is_part_of_the_digest(self):
        original = c.contract_descriptor()
        with patch.object(c, 'contract_descriptor', lambda: dict(original, perturbed=True)):
            perturbed = v6.V6Declaration(())
            self.assertEqual(v6.v6_contract_descriptor(perturbed)['base']['contract_descriptor_sha256'],
                             c._sha(dict(original, perturbed=True)))
        self.assertNotEqual(perturbed.v6_digest, v6.V6Declaration(()).v6_digest)
        self.assertEqual(perturbed.v6_digest, self.oracle((), c._sha(dict(original, perturbed=True))))
        # A declaration built over another v5 base is not a declaration over this one.
        self.assertRefuses(ValueError, 'declaration changed after construction', v6.v6_contract_descriptor, perturbed)

    def test_a_declaration_over_another_base_stays_one(self):
        """Built under a perturbed v5 descriptor, pickled, restored under the real one: it is not equal to the same
        blocks over the real base, and neither extension operation carries it onto the real base."""
        original = c.contract_descriptor()
        blocks = v6.V0_CATALOGUE[:3]
        with patch.object(c, 'contract_descriptor', lambda: dict(original, perturbed=True)):
            blob = pickle.dumps(v6.V6Declaration(blocks))
        old = pickle.loads(blob)
        new = v6.V6Declaration(blocks)
        self.assertNotEqual(old.v6_digest, new.v6_digest)
        self.assertNotEqual(old, new)
        self.assertNotEqual(hash(old), hash(new))
        self.assertTrue(old.v6_same_blocks(new))
        self.assertEqual(new, v6.V6Declaration(blocks))   # control: equal digests are equal declarations
        self.assertEqual(hash(new), hash(v6.V6Declaration(blocks)))
        self.assertEqual(pickle.loads(pickle.dumps(new)), new)   # control: a round trip over the same base
        for call in (lambda: old.v6_extend(), lambda: old.v6_extend(v6.V0_CATALOGUE[3]),
                     lambda: new.v6_is_extension_of(old), lambda: old.v6_is_extension_of(new),
                     lambda: v6.v6_contract_descriptor(old), lambda: v6.V6Observation(v5_observation(), old, {})):
            self.assertRefuses(ValueError, 'declaration changed after construction', call)
        self.assertEqual(new.v6_extend().v6_digest, new.v6_digest)   # control
        self.assertTrue(new.v6_extend(v6.V0_CATALOGUE[3]).v6_is_extension_of(new))   # control

    def test_digest_is_independent_of_dict_order_and_interpreter(self):
        payload = catalogue().v6_payload()
        reordered = json.loads(json.dumps(payload), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
        self.assertNotEqual(list(reordered), list(payload))
        self.assertEqual(sha_json(reordered), catalogue().v6_digest)
        code = ('from pokezero import v6_contract as v6\n'
                'print(v6.V6Declaration(v6.V0_CATALOGUE).v6_digest)\nprint(v6.V6Declaration(()).v6_digest)\n')
        for seed in ('0', '1', '4242'):
            with self.subTest(seed=seed):
                out = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                                     env=dict(subproc_env(), PYTHONHASHSEED=seed))
                self.assertEqual(out.stdout.split()[-2:], [catalogue().v6_digest, v6.V6Declaration(()).v6_digest])

    def test_reorder_removal_and_edit_change_the_digest(self):
        blocks = v6.V0_CATALOGUE
        seen = {catalogue().v6_digest}
        variants = [blocks[1:], blocks[:-1], blocks[:3] + blocks[4:], (blocks[1], blocks[0]) + blocks[2:],
                    tuple(reversed(blocks))]
        hail = blocks.index(v6.v0_catalogue_block('state.hail.v1'))
        for change in (dict(v6_version=2), dict(v6_columns=('hail_set_this_game',)), dict(v6_divisors=(2.0,)),
                       dict(v6_engine_facts=()), dict(v6_tokens=(0,)), dict(v6_rules=('changed',)),
                       dict(v6_divisors=None, v6_open=(('v6_divisors', 'V6'),))):
            variants.append(blocks[:hail] + (blocks[hail]._replace(**change),) + blocks[hail + 1:])
        for variant in variants:
            digest = v6.V6Declaration(variant).v6_digest
            self.assertNotIn(digest, seen)
            seen.add(digest)

    def test_filling_an_open_field_changes_the_digest(self):
        slot = v6.v0_catalogue_block('slot.v1')
        rank64 = slot._replace(v6_rank=64, v6_open=slot.v6_open[1:])
        rank32 = slot._replace(v6_rank=32, v6_open=slot.v6_open[1:])
        digests = {v6.V6Declaration((block,)).v6_digest for block in (slot, rank64, rank32)}
        self.assertEqual(len(digests), 3)   # open, and two different filled values

    def test_growth_appends_only(self):
        blocks = v6.V0_CATALOGUE
        parent = v6.V6Declaration(blocks[:5])
        child = parent.v6_extend(*blocks[5:7])
        self.assertEqual(child.v6_blocks[:5], parent.v6_blocks)
        self.assertTrue(child.v6_is_extension_of(parent))
        self.assertNotEqual(child.v6_digest, parent.v6_digest)
        self.assertFalse(v6.V6Declaration((blocks[1], blocks[0]) + blocks[2:7]).v6_is_extension_of(parent))
        self.assertFalse(v6.V6Declaration(blocks[1:7]).v6_is_extension_of(parent))
        edited = blocks[4]._replace(v6_rules=('lane order',), v6_open=blocks[4].v6_open[:1])
        self.assertFalse(v6.V6Declaration(blocks[:4] + (edited,) + blocks[5:7]).v6_is_extension_of(parent))
        self.assertRefuses(ValueError, 'once per declaration', parent.v6_extend, blocks[0])
        self.assertRefuses(ValueError, 'once per declaration', parent.v6_extend, blocks[0]._replace(v6_version=2))
        self.assertRefuses(ValueError, 'V6Declaration is required', child.v6_is_extension_of, blocks[:5])

    def test_carrier_layout_is_append_only(self):
        hail, timers, stockpile = (v6.v0_catalogue_block(k) for k in ('state.hail.v1', 'state.side_timers.v1',
                                                                       'state.stockpile.v1'))
        first = v6.V6Declaration((hail, timers))
        grown = first.v6_extend(v6.v0_catalogue_block('slot.v1'), stockpile)
        self.assertEqual(first.v6_carrier_layout('v6_state'), (('state.hail.v1', 0, 1), ('state.side_timers.v1', 1, 9)))
        self.assertEqual(grown.v6_carrier_layout('v6_state')[:2], first.v6_carrier_layout('v6_state'))
        self.assertEqual(grown.v6_carrier_layout('v6_state')[2], ('state.stockpile.v1', 9, 10))
        unshaped = stockpile._replace(v6_name='state.unshaped', v6_shape=None,
                                       v6_open=(('v6_shape', 'a later PR'),))
        blocked = first.v6_extend(unshaped, v6.v0_catalogue_block('state.locked.v1'))
        self.assertRefuses(ValueError, 'open shape has no packed position', blocked.v6_carrier_layout, 'v6_state')
        self.assertRefuses(ValueError, 'only observation carriers', first.v6_carrier_layout, 'NAME_IDS')

    def test_only_exact_descriptors_and_tuples(self):
        class Sub(v6.V6BlockDescriptor):
            pass
        self.assertRefuses(ValueError, 'exact V6BlockDescriptor', Sub, *fields_of(descriptor()))   # refused at construction
        sub = forge(Sub, fields_of(descriptor()))   # made without the constructor
        self.assertRefuses(ValueError, 'exact V6BlockDescriptor', v6.V6Declaration, (sub,))
        self.assertRefuses(ValueError, 'exact V6BlockDescriptor', v6.V6Declaration, (fields_of(descriptor()),))
        self.assertRefuses(ValueError, 'exact V6BlockDescriptor', v6.V6Declaration, (descriptor().v6_payload(),))
        for blocks in ([descriptor()], 'state.hail.v1', None, np.array([descriptor()], dtype=object)):
            with self.subTest(blocks=type(blocks)):
                self.assertRefuses(ValueError, 'a declaration is a tuple', v6.V6Declaration, blocks)

    def test_contract_descriptor(self):
        declaration = catalogue()
        value = v6.v6_contract_descriptor(declaration)
        self.assertEqual(value['declaration_sha256'], declaration.v6_digest)
        self.assertEqual(value['admission'], 'NONE')
        self.assertEqual(value['base']['contract_descriptor_sha256'], c._sha(c.contract_descriptor()))
        self.assertRefuses(ValueError, 'V6Declaration is required', v6.v6_contract_descriptor, declaration.v6_payload())


class ObservationTests(RefusalAssertions, unittest.TestCase):
    def test_holds_the_v5_observation_and_declared_blocks(self):
        observation = v6_observation()
        self.assertIs(observation.v6_base.__class__, c.V5Observation)
        self.assertEqual(observation.v6_present, tuple(b.v6_key for b in closed_observation_blocks()))
        self.assertTrue(observation.v6_all_zero)
        self.assertEqual(v6_observation(data={}).v6_present, ())

    def test_an_open_block_cannot_carry_data(self):
        # The catalogue's open observation block, and the three duration blocks reopened (as before their fill).
        reopened = tuple(before_duration_fills(b) for b in CATALOGUE_BEFORE_DISABLED_MOVE)
        declaration = v6.V6Declaration(reopened)
        for key in ('state.delayed.v1', 'state.locked.v1', 'state.restrict.v1', 'slot.v1'):
            block = next(b for b in reopened if b.v6_key == key)
            self.assertTrue(block.v6_is_open)
            with self.subTest(key=key):
                self.assertRefuses(ValueError, v6.OPEN_DATA_REFUSAL, v6_observation, declaration=declaration,
                                   data={key: zeros(block)})
        for key in RULES_BEFORE_DURATION_FILLS:   # control: filled, they carry data
            v6_observation(data={key: zeros(v6.v0_catalogue_block(key))})

    def test_data_must_match_its_declaration(self):
        hail = v6.v0_catalogue_block('state.hail.v1')
        self.assertRefuses(ValueError, 'carries no observation data', v6_observation, data={'rows.unknown.v1': ()})
        self.assertRefuses(ValueError, 'shape differs', v6_observation, data={hail.v6_key: np.zeros((29, 2), np.float32)})
        self.assertRefuses(ValueError, 'undeclared blocks', v6_observation, declaration=v6.V6Declaration((hail,)),
                           data={'state.stockpile.v1': np.zeros((29, 1), np.float32)})
        outside = np.zeros((29, 1), np.float32); outside[0, 0] = 1.0
        self.assertRefuses(ValueError, 'outside its declared tokens', v6_observation, data={hail.v6_key: outside})
        self.assertRefuses(ValueError, 'a block appears once', v6_observation,
                           data=((hail.v6_key, np.zeros((29, 1))), (hail.v6_key, np.zeros((29, 1)))))

    def test_numbers_are_converted_then_validated(self):
        hail = v6.v0_catalogue_block('state.hail.v1')
        bag = v6.v0_catalogue_block('bag.overflow.v1')
        exact = np.zeros((29, 1), np.float32); exact[22, 0] = np.float32(0.1)
        self.assertEqual(v6_observation(data={hail.v6_key: exact}).v6_block_data[0][1][22][0], float(np.float32(0.1)))
        self.assertEqual(v6_observation(data={hail.v6_key: hail_cell(3)}).v6_block_data[0][1][22][0], 3.0)
        for value, message in ((fractions.Fraction(1, 10 ** 500), 'exact Python floats or ints'),
                               (1e40, 'outside the float32 range'), (0.1, 'not exactly representable as float32'),
                               (2 ** 25 + 1, 'not exactly representable as float32'), (10 ** 400, 'not exactly representable'),
                               (1e-100, 'not exactly representable as float32'), (-1e-100, 'not exactly representable as float32'),
                               (float('nan'), 'finite'), (float('inf'), 'finite'), (True, 'exact Python floats or ints'),
                               (np.float32(1.0), 'exact Python floats or ints'), ('1.0', 'exact Python floats or ints')):
            with self.subTest(value=repr(value)[:40]):
                self.assertRefuses(ValueError, message, v6_observation, data={hail.v6_key: hail_cell(value)})
        smallest = 2.0 ** -149   # the smallest positive float32: kept exactly, and so it has no v5 projection
        tiny = v6_observation(data={hail.v6_key: hail_cell(smallest)})
        self.assertEqual(tiny.v6_block_data[0][1][22][0], smallest)
        self.assertFalse(tiny.v6_all_zero)
        self.assertRefuses(ValueError, 'has no v5 projection', v6.v6_project_v5, tiny)
        rows = [[0] * 6 for _ in range(29)]
        for value in (2 ** 70, 2 ** 63, -1, 1.0, True, np.int64(3)):
            rows[1][0] = value
            with self.subTest(row=repr(value)):
                self.assertRefuses(ValueError, 'exact non-negative int64 rows', v6_observation, data={bag.v6_key: rows})
        rows[1][0] = 2 ** 63 - 1
        self.assertEqual(v6_observation(data={bag.v6_key: rows}).v6_block_data[-1][1][1][0], 2 ** 63 - 1)

    def test_exact_types_only(self):
        class SubObservation(c.V5Observation):
            pass
        base = v5_observation()
        sub = SubObservation(**{f.name: getattr(base, f.name) for f in dataclasses.fields(c.V5Observation)})
        self.assertRefuses(ValueError, 'exactly one public V5Observation', v6_observation, base=sub)
        peer = c.privileged_view(base, fixture.v4(owner=1, offset=100), peer_address=dataclasses.replace(base.address, owner=1),
                                 opponent_slot_map=tuple(range(6)), peer_category_vocabulary_sha256='b' * 64)
        self.assertRefuses(ValueError, 'exactly one public V5Observation', v6_observation, base=peer)
        self.assertRefuses(ValueError, 'exact V6Declaration', v6.V6Observation, base, v6.V0_CATALOGUE, {})
        for schema in (c.OBSERVATION_SCHEMA_VERSION_V5, np.str_(v6.OBSERVATION_SCHEMA_VERSION_V6)):
            self.assertRefuses(ValueError, 'v6 observation schema required', v6.V6Observation, base, catalogue(), {}, schema)

    def test_not_a_subclass_and_only_v6_names(self):
        for value in (v6_observation(), catalogue(), v6.v0_catalogue_block('slot.v1')):
            self.assertNotIsInstance(value, (c.V5Observation, V5ModelConfig, c.LabelVocabulary, c.V5Labels, tuple, list))
            self.assertEqual([n for n in dir(value) if not n.startswith('_') and not n.startswith('v6_')], [])
        for cls in (v6.V6Observation, v6.V6Declaration, v6.V6BlockDescriptor):
            self.assertEqual(cls.__mro__, (cls, object))

    def test_projection_identity(self):
        base = v5_observation()
        self.assertIs(v6.v6_project_v5(v6_observation(base=base)), base)
        self.assertIs(v6.v6_project_v5(v6_observation(base=base, data={})), base)
        self.assertIs(v6.v6_project_v5(v6_observation(base=base, declaration=v6.V6Declaration(()), data={})), base)
        hail = v6.v0_catalogue_block('state.hail.v1')
        self.assertRefuses(ValueError, 'has no v5 projection', v6.v6_project_v5, v6_observation(data={hail.v6_key: hail_cell(1.0)}))
        bag = v6.v0_catalogue_block('bag.overflow.v1')
        row = np.zeros((29, 6), np.int64); row[1, 0] = 3
        self.assertRefuses(ValueError, 'has no v5 projection', v6.v6_project_v5, v6_observation(data={bag.v6_key: row}))
        self.assertRefuses(ValueError, 'V6Observation is required', v6.v6_project_v5, base)


def recorded_v5_states():
    """Recorded states as v5 observations, with where they came from. Today: the five recorded v4 states of
    tests/data/golden_corpus_sample (one game), lifted to v5 through the merged constructor append_belief_tokens with
    NO_SOURCE posteriors. This carries no real belief content: every belief token is the no-source row.
    HOOK: when the table gate's stored fixture of recorded v5 states (PR #2083) is on main, add its loader here."""
    from pokezero.observation import PokeZeroObservationV0
    blob = (GOLDEN / 'arrays.npz').read_bytes()
    if hashlib.sha256(blob).hexdigest() != GOLDEN_ARRAYS_SHA256:
        raise AssertionError('golden sample arrays differ from their manifest')
    with np.load(GOLDEN / 'arrays.npz', allow_pickle=False) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    posteriors = (c.PublicPosterior(fixture.vocabulary(), None, 0, (), reason='NO_SOURCE'),) * 6
    states = []
    for i in range(data['categorical_ids'].shape[0]):
        old = PokeZeroObservationV0(**{name: data[name][i].tolist() for name in data},
                                    schema_version=c.OBSERVATION_SCHEMA_VERSION_V4)
        states.append((old, c.append_belief_tokens(old, posteriors, address=c.DecisionAddress(0, i, 0),
                                                   category_vocabulary_sha256='b' * 64)))
    return 'golden_corpus_sample (5 recorded v4 states, no-source posteriors)', states


class RecordedStateIdentityTests(unittest.TestCase):
    def test_zero_or_absent_blocks_project_to_the_recorded_v5_bytes(self):
        source, states = recorded_v5_states()
        self.assertEqual(len(states), 5, source)
        declaration = catalogue()
        for old, v5 in states:
            for data in ({}, {b.v6_key: zeros(b) for b in closed_observation_blocks()}):
                projected = v6.v6_project_v5(v6.V6Observation(v5, declaration, data))
                self.assertIs(projected, v5)
                inputs = projected.model_inputs()
                for name, dtype in (('categorical_ids', np.int64), ('numeric_features', np.float64),
                                    ('token_type_ids', np.int64), ('attention_mask', bool)):
                    recorded = np.asarray(getattr(old, name), dtype)
                    self.assertEqual(np.asarray(inputs[name], dtype)[:23].tobytes(), recorded.tobytes(), name)
                self.assertEqual(inputs['legal_action_mask'], tuple(old.legal_action_mask))
                self.assertEqual(inputs['numeric_features'][23:], tuple(p.numeric_row() for p in v5.posteriors))


class SourceScanTests(unittest.TestCase):
    # The v6 modules themselves: the contract, the training carrier, the two STATE projectors, the assembler, and the
    # live switch-on (catalogue, block writers, admission gate, models, training and collection entry points). They are
    # read only by each other. Exactly these may name the contract.
    V6_MODULES = ('src/pokezero/v6_contract.py', 'src/pokezero/v6_data.py', 'src/pokezero/v6_state_projector.py',
                  'gpu_engine/v6_state_projector.py', 'gpu_engine/v6_observation.py',
                  'src/pokezero/v6_catalogue.py', 'src/pokezero/v6_property.py', 'src/pokezero/v6_rows.py',
                  'src/pokezero/v6_labels.py', 'src/pokezero/v6_slot.py', 'src/pokezero/v6_bags.py',
                  'src/pokezero/v6_substitute.py', 'src/pokezero/v6_admission.py', 'src/pokezero/v6_model.py',
                  'src/pokezero/v6_training.py', 'gpu_engine/v6_model.py', 'gpu_engine/v6_collection.py')

    # NAMED ALLOWANCES for test_no_existing_source_imports_the_module_or_reads_an_exposed_name, each accepted BY NAME.
    # Key: (file, the hit line's exact stripped text), never a line number, so an unrelated edit above a hit does not
    # move it and an edited hit line falls out and fails the scan again. Value: (kind, hits with this text in that file,
    # one-line reason). The scan fails on any hit not listed, on a different number of hits, and on an unused allowance.
    ALLOWED = {
        # ---- Group 1: MENTIONS in the mechanic-proof lane (docstring / comment / path string / string literal). ----
        ('gpu_engine/mechanic_proof.py', '``V6Declaration(()).v6_digest``. For nonempty declarations, both equal the validated declaration\'s actual digest."'):
            ('docstring', 1, 'module docstring quotes the reviewed rule on the declaration digest'),
        ('gpu_engine/mechanic_proof.py', '(``V6Declaration.v6_payload()``), whose ``base`` must be the reviewed current v5 base. No zero digest, digest of'):
            ('docstring', 1, 'module docstring names the canonical declaration payload'),
        ('gpu_engine/mechanic_proof.py', '``v5_contract._sha`` and ``v6_contract._canonical`` all hash."""'):
            ('docstring', 1, '_canonical docstring names the serializations it matches'),
        ('gpu_engine/mechanic_proof.py', '(``V6Declaration(...).v6_payload()``), whose ``base`` must equal the reviewed current v5 base. The payload must be'):
            ('docstring', 1, 'declaration_digest docstring names the payload it hashes'),
        ('gpu_engine/mechanic_proof_verify.py', "and block payloads); its digest is recomputed (``V6Declaration.v6_digest``'s canonical payload), the base must be"):
            ('docstring', 1, 'module docstring describes the stdlib re-derivation'),
        ('gpu_engine/mechanic_proof_verify.py', '# The v6 declaration payload (v6_contract._declaration_payload, _descriptor_payload) and the v5 base it extends.'):
            ('comment', 1, 'comment names the payload format the verifier mirrors'),
        ('gpu_engine/mechanic_proof_verify.py', "'src/pokezero/v5_contract.py', 'src/pokezero/v6_contract.py', 'src/pokezero/v6_reader_parity.py',"):
            ('path string', 1, 'SOURCE_CLOSURE_FILES entry: the bytes are hashed, the module is never imported'),
        ('gpu_engine/mechanic_proof_verify.py', 'v6_contract._canonical."""'):
            ('docstring', 1, 'docstring names the serialization the verifier mirrors'),
        ('gpu_engine/mechanic_proof_verify.py', '"""The canonical declaration payload (v6_contract._declaration_payload) of a v5 base and block payloads."""'):
            ('docstring', 1, 'docstring names the payload format the verifier mirrors'),
        ('gpu_engine/mechanic_proof_verify.py', '"""``V6Declaration(blocks, base).v6_digest`` re-derived in stdlib: sha256 of the canonical declaration payload.'):
            ('docstring', 1, 'docstring names the digest the verifier re-derives in stdlib'),
        ('gpu_engine/proof_oracle.py', "'v6_blocks': 'v6 declaration blocks: not derived (the oracle returns no blocks)',"):
            ('string literal', 1, "key of the oracle's own NOT_COVERED table"),
        ('gpu_engine/proof_oracle.py', '"""The producer\'s declaration: None (v5 only) or a v6 declaration object exposing ``v6_blocks``. The oracle'):
            ('docstring', 1, '_check_v6_declaration docstring'),
        ('gpu_engine/proof_oracle.py', "raise OracleRefusal('ORACLE_DECLARATION', 'the declaration must be None or a v6 declaration with v6_blocks')"):
            ('string literal', 1, 'refusal message text'),
        ('gpu_engine/proof_oracle.py', 'raise OracleRefusal(\'ORACLE_V6_BLOCKS_NOT_COVERED\', f\'declared blocks {keys}: {NOT_COVERED["v6_blocks"]}\')'):
            ('string literal', 1, "refusal message; looks up the oracle's own NOT_COVERED table by its string key"),
        # ---- Group 2: REAL DUCK-TYPED READS of a v6 declaration by the proof harness (proof_capture / proof_oracle). ----
        # Refusal-only (a declaration with blocks is refused) or provenance-only (keys and digest recorded in the capture).
        # A reviewer may refuse these: deleting this block, down to the END line, makes them fail the scan again.
        ('gpu_engine/proof_capture.py', 'if self.declaration is not None and self.declaration.v6_blocks:'):
            ('duck-typed read', 2, 'refuses a declaration with blocks (the recorder and the wire-fold reader)'),
        ('gpu_engine/proof_capture.py', 'declaration_blocks=[] if declaration is None else [b.v6_key for b in declaration.v6_blocks],'):
            ('duck-typed read', 1, "records the declaration's block keys in capture.json"),
        ('gpu_engine/proof_capture.py', 'declaration_sha256=None if declaration is None or not declaration.v6_blocks else declaration.v6_digest,'):
            ('duck-typed read', 1, "records the declaration's digest in capture.json"),
        ('gpu_engine/proof_oracle.py', "blocks = getattr(declaration, 'v6_blocks', None)"):
            ('duck-typed read', 1, 'reads the blocks by name only to refuse a declaration that has any'),
        ('gpu_engine/proof_oracle.py', "keys = [str(getattr(block, 'v6_key', '?')) for block in blocks]"):
            ('duck-typed read', 1, 'names the refused blocks in the refusal message'),
        # ---- END of group 2 ----
    }

    def sources(self):
        mine = {(REPO / path).resolve() for path in self.V6_MODULES}
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.resolve() not in mine:
                    yield path

    def exposed(self):
        names = set()
        for value in (v6_observation(), catalogue(), v6.v0_catalogue_block('slot.v1')):
            names.update(n for n in dir(value) if not n.startswith('_'))
        return sorted(names)

    def test_no_existing_source_imports_the_module_or_reads_an_exposed_name(self):
        names = self.exposed()
        self.assertTrue(names and all(n.startswith('v6_') for n in names))
        pattern = re.compile(r'\b(' + '|'.join(map(re.escape, names)) + r'|v6_contract)\b')
        scanned, hits, used = 0, [], {}
        for path in self.sources():
            scanned += 1
            for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                if pattern.search(line):
                    entry = (path.relative_to(REPO).as_posix(), line.strip())
                    if entry in self.ALLOWED:
                        used[entry] = used.get(entry, 0) + 1
                    else:
                        hits.append(f'{path.relative_to(REPO)}:{number}: {line.strip()}')
        self.assertGreater(scanned, 500)
        self.assertEqual(hits, [])
        # every allowance is used, exactly as often as it says: a stale or miscounted allowance fails
        self.assertEqual(used, {entry: uses for entry, (kind, uses, reason) in self.ALLOWED.items()})

    def test_the_module_imports_nothing_that_trains_collects_searches_or_plays(self):
        tree = ast.parse((REPO / 'src/pokezero/v6_contract.py').read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.update((node.module or '') + ':' + a.name for a in node.names)
        self.assertEqual(imported, {'__future__:annotations', 'dataclasses:dataclass', 'hashlib', 'json', 'math', 're',
                                    'struct', 'typing:NamedTuple', 'weakref', ':v5_contract'})


# ---- Consumer coverage, made mechanical (rule 2) --------------------------------------------------------------------
# Guard sites: every line on main that type-checks a V5Observation or V5ModelConfig, or compares a v5 schema string,
# found by the scan below; each (file, function) names the tests holding its direct control and direct refusal.
SCANNED_CONSUMERS = {
    ('src/pokezero/checkpoint_self_moves.py', 'checked_checkpoint'): ('test_checkpoint_gate_and_loaders',),
    ('src/pokezero/v2_trainer.py', 'row_store'): ('test_row_store',),
    ('src/pokezero/v2_trainer.py', '_restore_checkpoint'): ('test_loaders_own_schema_checks',),
    ('src/pokezero/v5_contract.py', 'V5Observation.__post_init__'): ('test_v5_observation_refuses_the_v6_schema',),
    ('src/pokezero/v5_contract.py', 'privileged_view'): ('test_privileged_view',),
    ('src/pokezero/v5_contract.py', 'batch_columns'): ('test_batch_columns',),
    ('src/pokezero/v5_contract.py', 'warm_start_shape_plan'): ('test_warm_start_plan',),
    ('src/pokezero/v5_data.py', 'DecisionRow.__post_init__'): ('test_decision_row',),
    ('src/pokezero/v5_data.py', 'validate_batch'): ('test_batch_validation',),
    ('src/pokezero/v5_evaluation_capture.py', 'observation_to_dict'): ('test_capture_observation_writer',),
    ('src/pokezero/v5_evaluation_capture.py', 'resolve_original_capture'): ('test_capture_resolver',),
    ('src/pokezero/v5_label_extension.py', 'appended_head_shapes'): ('test_appended_head_shapes',),
    ('src/pokezero/v5_loss.py', 'v5_loss'): ('test_v5_loss',),
    ('src/pokezero/v5_model.py', 'V5ModelConfig.from_metadata'): ('test_model_metadata',),
    ('src/pokezero/v5_model.py', 'require_v5_bindings'): ('test_batch_bindings',),
    ('src/pokezero/v5_model.py', 'build_v5_model'): ('test_model_builder',),
    ('src/pokezero/v5_run.py', 'Plan.__post_init__'): ('test_run_plan',),
    ('src/pokezero/v5_training.py', 'create'): ('test_trainer_creation',),
    ('src/pokezero/v5_training.py', 'load_checkpoint'): ('test_loaders_own_schema_checks',),
    ('gpu_engine/device_selfplay_profile.py', 'profile_fixed'): ('test_fixed_input_profiler',),
    ('gpu_engine/mixture_actor.py', 'export'): ('test_mixture_export',),
    ('gpu_engine/v2_collector.py', 'RefillCollector.__init__'): ('test_refill_collector',),
    ('gpu_engine/v5_depth1_provider.py', 'DecisionContext.__post_init__'): ('test_depth1_decision_context',),
    ('gpu_engine/v5_device_rollout.py', 'make_collector'): ('test_device_collector',),
    ('gpu_engine/v5_model.py', 'shapes'): ('test_actor_shapes',),
    ('gpu_engine/v5_model.py', 'export'): ('test_loaders_own_schema_checks',),
    ('gpu_engine/v5_model.py', 'forward'): ('test_actor_forward',),
    ('gpu_engine/v5_observation.py', 'compile_adapter'): ('test_device_adapter',),
    ('gpu_engine/table_gate_fixture.py', 'calc_config_sha256'): ('test_regression_fixture_calculator_digest',),
}
# Boundary points the scan cannot see, each with its direct tests. ``guard`` names the guard line inside the function to
# rewrite. A point without one is a boundary refusal whose check is delegated (to a scanned guard it calls, or to an
# attribute the v6 type does not have); its "accept v6 here" mutation converts v6 arguments to their v5 counterparts and
# lets every scanned guard admit v6 for the duration of the call.
OTHER_CONSUMERS = {
    ('src/pokezero/v5_contract.py', 'append_belief_tokens'): dict(tests=('test_v5_encoder',), guard='type(v4) is not PokeZeroObservationV0'),
    ('src/pokezero/v5_contract.py', 'V5Labels.columns'): dict(tests=('test_labels',)),
    ('src/pokezero/v5_loss.py', 'v5_batch_to_torch'): dict(tests=('test_batch_adapter',)),
    ('src/pokezero/v5_model.py', 'forward_v5'): dict(tests=('test_torch_forward',)),
    ('src/pokezero/v5_training.py', 'save_checkpoint'): dict(tests=('test_checkpoint_writers_write_nothing',)),
    ('src/pokezero/v2_trainer.py', 'save_checkpoint'): dict(tests=('test_checkpoint_writers_write_nothing',)),
    ('src/pokezero/v2_trainer.py', 'load_checkpoint'): dict(tests=('test_checkpoint_gate_and_loaders',)),
    ('gpu_engine/v5_model.py', 'load'): dict(tests=('test_actor_archive_loader_and_live_actor',)),
    ('gpu_engine/v5_model.py', 'prepare_inputs'): dict(tests=('test_actor_prepare_inputs',)),
    ('gpu_engine/v5_live_protocol.py', 'load_factory'): dict(tests=('test_actor_archive_loader_and_live_actor',)),
    ('gpu_engine/v5_observation.py', '_append_device'): dict(tests=('test_device_append',),
                                                             guard='type(encoded) is not v4_encoder.Encoded'),
    ('gpu_engine/v5_observation.py', 'actor_inputs'): dict(tests=('test_device_actor_inputs',),
                                                           guard='type(observation) is not Observation'),
    ('gpu_engine/v2_engine_evaluation_device.py', 'make_batch'): dict(tests=('test_evaluation_batch_factory',)),
    ('gpu_engine/mixture_evaluation_device.py', 'make_conditioned_batch'): dict(tests=('test_conditioned_evaluation_batch_factory',)),
    ('gpu_engine/v2_search_head_to_head.py', 'make_step'): dict(tests=('test_search_step_factory',)),
}
# Outside the guarantee (docs/v6_contract.md): helpers that take already-prepared tensors, v2_trainer.static_v5_loss and
# the Torch model's own forward called directly, and gpu_engine.v5_model.calc_features, which returns None without
# reading its inputs when the configuration has no calculator layer.
_CONSUMER_PATTERN = re.compile(r'type\([^()]*\)\s*is\s+not\s+(?:\w+\.)?(?:V5Observation|V5ModelConfig)\b'
                               r'|(?:!=|==)\s*(?:\w+\.)?(?:OBSERVATION_SCHEMA_VERSION_V5|TRAINING_CONTRACT_SCHEMA)\b')


def _qualified_spans(tree):
    spans = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                spans.append((child.lineno, child.end_lineno, name))
                walk(child, name + '.')
            else:
                walk(child, prefix)
    walk(tree, '')
    return spans


def _enclosing(spans, number):
    inner = [s for s in spans if s[0] <= number <= s[1]]
    return max(inner, key=lambda s: s[0])[2] if inner else '<module>'


def scanned_guard_lines():
    """((path, qualname, line number, line text), ...) for every guard line the scan finds."""
    found = []
    for top in ('src', 'gpu_engine', 'scripts'):
        for path in sorted((REPO / top).rglob('*.py')):
            text = path.read_text(encoding='utf-8', errors='replace')
            if path.name == 'v6_contract.py' or not _CONSUMER_PATTERN.search(text):
                continue
            spans = _qualified_spans(ast.parse(text))
            for number, line in enumerate(text.splitlines(), 1):
                if _CONSUMER_PATTERN.search(line):
                    found.append((str(path.relative_to(REPO)), _enclosing(spans, number), number, line))
    return tuple(found)


def mutation_sites():
    """Every site with its generated "accept v6 here" mutation and the tests that must catch it."""
    sites = []
    for path, name, number, _ in scanned_guard_lines():
        sites.append(dict(id=f'{path}:{number}', path=path, qualname=name, line=number, mode='guard',
                          tests=SCANNED_CONSUMERS.get((path, name), ())))
    for (path, name), spec in OTHER_CONSUMERS.items():
        if 'guard' in spec:
            text = (REPO / path).read_text().splitlines()
            spans = _qualified_spans(ast.parse('\n'.join(text)))
            lines = [i for i, line in enumerate(text, 1) if spec['guard'] in line and _enclosing(spans, i) == name]
            sites.append(dict(id=f'{path}:{name}', path=path, qualname=name, line=lines[0] if len(lines) == 1 else None,
                              mode='own_guard', tests=spec['tests']))
        else:
            sites.append(dict(id=f'{path}:{name}', path=path, qualname=name, line=None, mode='entry',
                              tests=spec['tests']))
    return sites


_MUTATION_TEXT = r'''
import builtins, dataclasses, importlib.abc, importlib.machinery, json, re, sys, unittest
spec = json.loads(sys.argv[1])
V6_TYPES = ('V6Observation', 'V6Declaration', 'V6BlockDescriptor')
V6_STRINGS = ('pokezero.observation.v6', 'pokezero.training_contract.v6')
V5_FOR_V6 = {'pokezero.observation.v6': 'pokezero.observation.v5', 'pokezero.training_contract.v6': 'pokezero.training_contract.v5'}
state = {'on': spec['mode'] != 'entry'}
def _v6_refuses(actual, expected):
    return actual is not expected and not (state['on'] and actual.__name__ in V6_TYPES)
class _Schema(str):
    def __eq__(self, other):
        if state['on'] and isinstance(other, str) and str(other) in V6_STRINGS:
            return True
        return str.__eq__(self, other)
    def __ne__(self, other):
        result = self.__eq__(other)
        return result if result is NotImplemented else not result
    __hash__ = str.__hash__
def _v6_schema(value):
    return _Schema(value)
builtins._v6_refuses, builtins._v6_schema = _v6_refuses, _v6_schema
TYPE = re.compile(r'type\(([^()]*)\)\s*is\s+not\s+((?:\w+\.)?\w+)\b')
SCHEMA = re.compile(r'((?:!=|==)\s*)((?:\w+\.)?(?:OBSERVATION_SCHEMA_VERSION_V5|TRAINING_CONTRACT_SCHEMA))\b')
def rewrite(line, only=None):
    if only is not None:
        new = line.replace(only, '_v6_refuses(type(' + re.match(r'type\(([^()]*)\)', only).group(1) + '), ' + only.split(' is not ')[1] + ')')
        return new
    line = TYPE.sub(lambda m: '_v6_refuses(type(' + m.group(1) + '), ' + m.group(2) + ')' if m.group(2).split('.')[-1] in ('V5Observation', 'V5ModelConfig') else m.group(0), line)
    return SCHEMA.sub(lambda m: m.group(1) + '_v6_schema(' + m.group(2) + ')', line)
plan = {}   # module file -> {line number: rewriter}
for path, numbers in spec['rewrite'].items():
    plan[path] = {int(k): v for k, v in numbers.items()}
applied = []
class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        source = self.get_data(self.path).decode()
        lines = source.split('\n')
        for number, guard in plan.get(self.rel, {}).items():
            old = lines[number - 1]
            new = rewrite(old, guard)
            if new == old:
                raise SystemExit('mutation did not change line %s:%s' % (self.rel, number))
            lines[number - 1] = new
            applied.append(dict(kind='line', path=self.rel, line=number, old=old, new=new))
        return compile('\n'.join(lines), self.path, 'exec', dont_inherit=True)
    def exec_module(self, module):
        super().exec_module(module)
        if spec['mode'] == 'entry' and self.rel == spec['path']:
            wrap(module, spec['qualname'])
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        for root, prefix in (('src/', ''), ('', '')):
            for rel in list(plan) + ([spec['path']] if spec['mode'] == 'entry' else []):
                module = rel[len('src/'):] if rel.startswith('src/') else rel
                if module[:-3].replace('/', '.') == fullname:
                    loader = Loader(fullname, spec['repo'] + '/' + rel)
                    loader.rel = rel
                    return importlib.util.spec_from_file_location(fullname, loader.path, loader=loader)
        return None
import importlib.util
sys.meta_path.insert(0, Finder())
def convert(value):
    name = type(value).__name__
    if name == 'V6Observation':
        return value.v6_base
    if name == 'V6Declaration':
        from pokezero import v5_contract as c
        from pokezero.v5_model import V5ModelConfig
        return V5ModelConfig(1000, 'b' * 64, c.LabelVocabulary('a' * 64, ('surf', 'rest'), (('blissey', 3), ('swalot', 2))),
                             arm='B', width=8, layers=1, attention_heads=2, expert_width=8, value_hidden=(8, 8))
    if type(value) is dict and any(isinstance(v, str) and v in V6_STRINGS for v in value.values()):
        return {k: V5_FOR_V6.get(v, v) if isinstance(v, str) else v for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type) and name not in V6_TYPES:
        changes = {f.name: convert(getattr(value, f.name)) for f in dataclasses.fields(value) if f.init
                   and type(getattr(value, f.name)).__name__ in V6_TYPES}
        return dataclasses.replace(value, **changes) if changes else value
    return value
def wrap(module, qualname):
    owner = module
    *parents, name = qualname.split('.')
    for parent in parents:
        owner = getattr(owner, parent)
    original = getattr(owner, name)
    def mutated(*args, **kwargs):
        state['on'] = True
        try:
            return original(*[convert(a) for a in args], **{k: convert(v) for k, v in kwargs.items()})
        finally:
            state['on'] = False
    setattr(owner, name, mutated)
    applied.append(dict(kind='wrap', path=spec['path'], qualname=qualname))
report = record_run(spec['tests'])
report['applied'] = applied
with open(spec['out'], 'w') as handle:
    json.dump(report, handle)
'''
_MUTATION_BOOTSTRAP = evidence.BOOTSTRAP_PREFIX + evidence.RECORDER + _MUTATION_TEXT   # record_run: every outcome
# The wrapper's call of the original consumer only hands control to unmodified code; every other position in the
# bootstrap is the mutant's own text.
_PASSTHROUGH = evidence.call_positions(_MUTATION_BOOTSTRAP, 'mutated', 'original')
_TEST_FILES = sorted(str(path) for path in (REPO / 'tests').rglob('*.py'))
# The designated assertion helpers: an assertion failure counts as a test's own evidence only when raised by the test's
# own assertions or by one of these, with no production frame between (tests/_mutation_evidence.py, Mutant.by_test).
ASSERTION_HELPERS = ('RefusalAssertions.assertRefuses',)
_THIS_TEXT = Path(__file__).read_text()


# Approvals: a reviewer's classification of one record's exceptions not raised by the tests' assertions, bound to its
# exact commitment (tests/_mutation_evidence.py): the site's guard or consumer and its rewrite, the test's source, the
# subtest, and each exception's qualified class, message and origin expression. Only a matching approval lets such a
# record count as detection; any change to what it covers makes the record SUSPECT again. The other fields restate the
# commitment in words and must match the record.
GUARD_APPROVALS = evidence.Approvals((
    evidence.Approval(
        commitment='89113a5d4c8da5960a99e83eeff71165d16b996478f44fdbd2485b0b8e66a6ee',
        site='gpu_engine/table_gate_fixture.py:calc_config_sha256',
        guard='if type(config) is not V5ModelConfig:',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_regression_fixture_calculator_digest',
        subtest=None,
        summary='builtins.AttributeError from `config.metadata` in gpu_engine/table_gate_fixture.py:calc_config_sha256',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads config.metadata of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='b74c6449602fd065d5f3701beb549aee3495c5a315065b2d4a21d2af8e0f526c',
        site='src/pokezero/v2_trainer.py:row_store',
        guard='if type(model_config) is not V5ModelConfig or type(loss_config) is not V5LossConfig or model_config.arm != loss_config.arm:',
        test='tests.test_v6_contract.TorchConsumerRefusalTests.test_row_store',
        subtest=None,
        summary='builtins.AttributeError from `model_config.arm` in src/pokezero/v2_trainer.py:row_store',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the arm of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='15dc82fb49eff3344ebb754c3840ac6b7c85a72169eefb977f3261fdd7b4e159',
        site='src/pokezero/v5_contract.py:privileged_view',
        guard="if (type(public) is not V5Observation or public.view != 'PUBLIC'",
        test='tests.test_v6_contract.ConsumerRefusalTests.test_privileged_view',
        subtest=None,
        summary='builtins.AttributeError from `public.view` in src/pokezero/v5_contract.py:privileged_view',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the view of the v6 observation; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='4bf755f52afe8b92496f7e4a8a5d33dbea6973b71296d08d81fb45546629e69d',
        site='src/pokezero/v5_contract.py:batch_columns',
        guard='if (any(type(o) is not V5Observation or type(t) is not V5Labels for o, t in zip(observations, labels))',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_batch_columns',
        subtest=None,
        summary='builtins.AttributeError from `o.label_vocabulary` in src/pokezero/v5_contract.py:batch_columns',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the label vocabulary of the v6 observation; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='1fb07988494834b875ebd3551a5795573492b42c474ac54cf4d46ee39664bbac',
        site='src/pokezero/v5_data.py:DecisionRow.__post_init__',
        guard='or type(self.step) is not TrajectoryStep or type(self.observation) is not c.V5Observation',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_decision_row',
        subtest=None,
        summary='builtins.AttributeError from `self.observation.view` in src/pokezero/v5_data.py:DecisionRow.__post_init__',
        reason="the type guard on the row's public observation must refuse a v6 observation with its own refusal before the code after it reads that observation's view; with the guard accepting, that read (self.observation.view) raises AttributeError",
    ),
    evidence.Approval(
        commitment='f602f2dd4cdf963478ea5d7a296b4c94095fa4abe4ff5cfbb95559c03cbc1a55',
        site='src/pokezero/v5_data.py:DecisionRow.__post_init__',
        guard='if self.privileged is not None and (type(self.privileged) is not c.V5Observation',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_decision_row',
        subtest=None,
        summary='builtins.AttributeError from `self.privileged.view` in src/pokezero/v5_data.py:DecisionRow.__post_init__',
        reason="the type guard on the row's privileged observation must refuse a v6 observation with its own refusal before the code after it reads that observation's view; with the guard accepting, that read (self.privileged.view) raises AttributeError",
    ),
    evidence.Approval(
        commitment='41f7e612b9ba0630fd2d218141edc9e374ea685eee096f308a01748399f3bb79',
        site='src/pokezero/v5_evaluation_capture.py:observation_to_dict',
        guard="if type(observation) is not c.V5Observation or observation.view != 'PUBLIC':",
        test='tests.test_v6_contract.ConsumerRefusalTests.test_capture_observation_writer',
        subtest=None,
        summary='builtins.AttributeError from `observation.view` in src/pokezero/v5_evaluation_capture.py:observation_to_dict',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the view of the v6 observation; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='f07f097610446418e76a08e9f7731da2b105fb4eb3020360702b7171d8383e7f',
        site='src/pokezero/v5_label_extension.py:appended_head_shapes',
        guard='if type(labels) is not AppendedMoveLabels or type(plain_config) is not V5ModelConfig:',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_appended_head_shapes',
        subtest=None,
        summary='builtins.AttributeError from `plain_config.label_vocabulary` in src/pokezero/v5_label_extension.py:appended_head_shapes',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the label vocabulary of the v6 declaration given as the plain configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='347fab7753ff03b822fb37710cabb26adb0c6a761fbd2b5b06192e9afdd45bae',
        site='src/pokezero/v5_loss.py:v5_loss',
        guard='if type(output) is not V5Output or type(model_config) is not V5ModelConfig or type(config) is not V5LossConfig:',
        test='tests.test_v6_contract.TorchConsumerRefusalTests.test_v5_loss',
        subtest=None,
        summary='builtins.AttributeError from `config.category_vocabulary_sha256` in src/pokezero/v5_model.py:require_v5_bindings',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the category vocabulary binding (in v5_model.require_v5_bindings) of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='629510d0a056ced14907adf91d9a9e6eaaf2cc0bc8a16a67b8a74575438e6c2c',
        site='src/pokezero/v5_model.py:build_v5_model',
        guard='if enable_v5 is not True or type(config) is not V5ModelConfig:',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_model_builder',
        subtest=None,
        summary='builtins.AttributeError from `config.category_vocab_size` in src/pokezero/v5_model.py:_make_v5_model_type.<locals>.Model.__init__',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the vocabulary size (building the embedding) of the v6 declaration given as the configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='df3acaf08b7ba22a50e51fcd59a8dde36f37ec69ab85a1f0e0c337ffb764beaa',
        site='src/pokezero/v5_run.py:Plan.__post_init__',
        guard='if (type(self.run_id) is not str or not self.run_id or type(self.model) is not V5ModelConfig',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_run_plan',
        subtest=None,
        summary='builtins.AttributeError from `self.model.arm` in src/pokezero/v5_run.py:Plan.__post_init__',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the arm of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='6b57a0888ed32d2f513f2a5162491b1e5d7b56953ca6658f004abf7eb9ad14de',
        site='src/pokezero/v5_training.py:create',
        guard='if (type(model_config) is not V5ModelConfig or type(loss_config) is not V5LossConfig',
        test='tests.test_v6_contract.TorchConsumerRefusalTests.test_trainer_creation',
        subtest="test_trainer_creation (tests.test_v6_contract.TorchConsumerRefusalTests.test_trainer_creation) (create='pokezero.v5_training')",
        summary='builtins.AttributeError from `model_config.arm` in src/pokezero/v5_training.py:create',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the arm of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='8d2db4c07b4b90c830e8f91f323fc3c7fa256ca33b636d01004eb4fb282eec67',
        site='src/pokezero/v5_training.py:create',
        guard='if (type(model_config) is not V5ModelConfig or type(loss_config) is not V5LossConfig',
        test='tests.test_v6_contract.TorchConsumerRefusalTests.test_trainer_creation',
        subtest="test_trainer_creation (tests.test_v6_contract.TorchConsumerRefusalTests.test_trainer_creation) (create='pokezero.v2_trainer')",
        summary='builtins.AttributeError from `model_config.arm` in src/pokezero/v5_training.py:create',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the arm of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='c6e51f4a2662511c8735c62edf77403641b3f28c48c7bda24fec9c1c44c5e469',
        site='gpu_engine/device_selfplay_profile.py:profile_fixed',
        guard='if type(config) is not V5ModelConfig:',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_fixed_input_profiler',
        subtest=None,
        summary='tests.test_v6_contract.JaxConsumerRefusalTests.test_fixed_input_profiler.<locals>.Reached from `v5_model.validate_weights(params, config)` in gpu_engine/device_selfplay_profile.py:profile_fixed',
        reason="the test's sentinel stands immediately after the configuration check (the control reaches it with a plain configuration); with the guard accepting the v6 declaration, execution reaches the sentinel, so the guard did not refuse first",
    ),
    evidence.Approval(
        commitment='5b9cadb52f589d222fe85f667571351d43aeaf2db7f5d43cbd1725fe0f19d3a0',
        site='gpu_engine/v2_collector.py:RefillCollector.__init__',
        guard='if type(model_config) is not V5ModelConfig or type(bindings) is not rollout.Bindings:',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_refill_collector',
        subtest=None,
        summary='builtins.AttributeError from `model_config.arm` in gpu_engine/v2_collector.py:RefillCollector.__init__',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the arm of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='2f450cffef011cbde5b7dc767f62da6cdcc3cfa29044ce07c5ce88dd6bf3d985',
        site='gpu_engine/v5_depth1_provider.py:DecisionContext.__post_init__',
        guard='if (type(self.address) is not c.DecisionAddress or type(self.public_observation) is not c.V5Observation',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_depth1_decision_context',
        subtest=None,
        summary='builtins.AttributeError from `self.public_observation.address` in gpu_engine/v5_depth1_provider.py:DecisionContext.__post_init__',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the address of the v6 observation; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='ad0ffe5ab919208f2de438b4918f864418ee7c04f8cf4aaac41a02b9a0ce3873',
        site='gpu_engine/v5_device_rollout.py:make_collector',
        guard="if type(model_config)is not V5ModelConfig or type(bindings)is not Bindings:raise ValueError('explicit model/config bindings required')",
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_device_collector',
        subtest=None,
        summary='builtins.AttributeError from `model_config.arm` in gpu_engine/v5_device_rollout.py:make_collector',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the arm of the v6 declaration given as the model configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='81f0fa4cc734e27d5ce0ea8317b734b48d194db1caec841383bb9b1b9fe0e2b2',
        site='gpu_engine/v5_model.py:shapes',
        guard='if type(config) is not V5ModelConfig:',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_actor_shapes',
        subtest=None,
        summary='builtins.AttributeError from `c.width` in gpu_engine/v5_model.py:shapes',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the width of the v6 declaration given as the configuration; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='5f6f4265791ee51ee141cd38089e26515f66db2b1decdecda3cd0707fc977536',
        site='gpu_engine/v5_model.py:forward',
        guard="if compute_dtype not in ('float32', 'bfloat16') or type(config) is not V5ModelConfig:",
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_actor_forward',
        subtest=None,
        summary="builtins.ValueError from `raise ValueError('explicit v5 model configuration required')` in gpu_engine/v5_model.py:shapes",
        reason="forward must refuse a v6 configuration at its own guard, with its own message, before computing shapes; with that guard accepting, the refusal comes later, from shapes' own check (ValueError, another message)",
    ),
    evidence.Approval(
        commitment='82fd3674dd07a8f6187018ea3989e3ab21d7bddda3a42aa39cb5b3e1369aaa0d',
        site='gpu_engine/v5_observation.py:compile_adapter',
        guard='if type(model_config) is not V5ModelConfig:',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_device_adapter',
        subtest=None,
        summary='builtins.AttributeError from `catalog.vocabulary` in gpu_engine/v5_observation.py:compile_adapter',
        reason="the guard must refuse the v6 declaration before the catalog is read; the test's stand-in catalog has no vocabulary, exactly as in its control, so reaching that read (AttributeError) shows the guard admitted the declaration",
    ),
    evidence.Approval(
        commitment='fd2ded58d8e5174fd5a21284d20bb4cd7d43d268844d16228ec8fdf88af47968',
        site='src/pokezero/v5_contract.py:append_belief_tokens',
        guard='if type(v4) is not PokeZeroObservationV0 or v4.schema_version != OBSERVATION_SCHEMA_VERSION_V4:',
        test='tests.test_v6_contract.ConsumerRefusalTests.test_v5_encoder',
        subtest=None,
        summary='builtins.AttributeError from `v4.schema_version` in src/pokezero/v5_contract.py:append_belief_tokens',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the schema version of the v6 observation given as the v4 observation; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='ab5af67d61ad37ef86b28b8ba7b207293437e722f88f8b615d69b4a3993beba8',
        site='gpu_engine/v5_model.py:load',
        guard='',
        test='tests.test_v6_contract.TorchConsumerRefusalTests.test_actor_archive_loader_and_live_actor',
        subtest=None,
        summary="builtins.ValueError from `raise ValueError('exact original v5 model metadata required')` in gpu_engine/v5_model.py:_config",
        reason='the loader must refuse an archive whose metadata names the v6 schema at its public-metadata check; with that check accepting, a later exact-metadata comparison refuses instead (ValueError, another message), so the refusal stage the contract fixes was passed',
    ),
    evidence.Approval(
        commitment='526b7e699ea0bf0e9cefd54987fa56a43fd0d26828bd800b9c0bbb061bdc8c85',
        site='gpu_engine/v5_live_protocol.py:load_factory',
        guard='',
        test='tests.test_v6_contract.TorchConsumerRefusalTests.test_actor_archive_loader_and_live_actor',
        subtest=None,
        summary="builtins.ValueError from `raise ValueError('exact original v5 model metadata required')` in gpu_engine/v5_model.py:_config",
        reason="the live actor's loader must refuse an archive whose metadata names the v6 schema at its public-metadata check; with that check accepting, a later exact-metadata comparison in v5_model refuses instead (ValueError, another message)",
    ),
    evidence.Approval(
        commitment='9ba46acc81113b5dacd028654bb14426ff8df4783c3b8f0c08ba6746b5c8f606',
        site='gpu_engine/v5_observation.py:_append_device',
        guard='if type(encoded) is not v4_encoder.Encoded or type(public_state) is not v4_encoder.State or type(adapter) is not Adapter:',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_device_append',
        subtest=None,
        summary="builtins.ValueError from `raise ValueError('live original retained encoder catalog required')` in gpu_engine/v5_observation.py:_append_device",
        reason="the type guard must refuse a v6 observation before the retained-catalog check; with it accepting, that later check refuses (ValueError, the control's message), so the guard admitted the v6 value",
    ),
    evidence.Approval(
        commitment='5970defd5b2865e2b9c76f92f62bfb52cec2e0301d176f031bcd0b63ea24f103',
        site='gpu_engine/v5_observation.py:actor_inputs',
        guard='if type(observation) is not Observation or type(adapter) is not Adapter:',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_device_actor_inputs',
        subtest=None,
        summary='builtins.AttributeError from `observation.categorical_ids` in gpu_engine/v5_observation.py:actor_inputs',
        reason='the guard must refuse the v6 value with its own refusal before the code after it reads the categorical ids of the v6 observation; with the guard accepting, that read raises AttributeError',
    ),
    evidence.Approval(
        commitment='a5f056ce15997258d287d6096e46bd8f3627b8de6dc086580d097817e2e87569',
        site='gpu_engine/v2_engine_evaluation_device.py:make_batch',
        guard='',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_evaluation_batch_factory',
        subtest=None,
        summary="builtins.KeyError from `inputs['categorical_ids']` in gpu_engine/v5_model.py:forward",
        reason="the batch factory's first call must refuse the v6 declaration before the actor runs; with the refusal accepting, execution reaches the actor's input read with the test's empty stub inputs (KeyError), the point the plain control reaches",
    ),
    evidence.Approval(
        commitment='ae6e93bd7905724e0bfbf9cbe50c54710747579921667ceb1ffba8df14040b0c',
        site='gpu_engine/mixture_evaluation_device.py:make_conditioned_batch',
        guard='',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_conditioned_evaluation_batch_factory',
        subtest=None,
        summary="builtins.KeyError from `inputs['categorical_ids']` in gpu_engine/v5_model.py:forward",
        reason="the conditioned batch factory's first call must refuse the v6 declaration before the actor runs; with the refusal accepting, execution reaches the actor's input read with the test's empty stub inputs (KeyError), the point the plain control reaches",
    ),
    evidence.Approval(
        commitment='212fb618014f5a882a9774697bcab63733267a13b6afbb71ddda22006e2ef834',
        site='gpu_engine/v2_search_head_to_head.py:make_step',
        guard='',
        test='tests.test_v6_contract.JaxConsumerRefusalTests.test_search_step_factory',
        subtest=None,
        summary="builtins.KeyError from `inputs['categorical_ids']` in gpu_engine/v5_model.py:forward",
        reason="the step's default forward must refuse the v6 declaration before the actor runs; with the refusal accepting, execution reaches the actor's input read with the test's stub inputs (KeyError), the point the plain control reaches",
    ),
))


def run_site_mutation(site):
    """Run the site's direct tests with its "accept v6 here" mutation applied at import; classify every failing test and
    subtest by cause and location (tests/_mutation_evidence.py)."""
    by_class = {name: cls for cls in _TEST_CLASSES for name in dir(cls) if name.startswith('test_')}
    tests = [f'tests.test_v6_contract.{by_class[t].__name__}.{t}' for t in site['tests'] if t in by_class]
    if site['mode'] == 'entry':
        rewrite = {}
        for path, _, number, _ in scanned_guard_lines():
            rewrite.setdefault(path, {})[str(number)] = None
    elif site['line'] is None:
        return dict(site, cls='BROKEN', note='guard line not found exactly once')
    else:
        guard = OTHER_CONSUMERS.get((site['path'], site['qualname']), {}).get('guard')
        rewrite = {site['path']: {str(site['line']): guard}}
    with tempfile.TemporaryDirectory() as scratch:
        out = str(Path(scratch) / 'report.json')
        spec = dict(mode=site['mode'], path=site['path'], qualname=site['qualname'], rewrite=rewrite, tests=tests,
                    repo=str(REPO), out=out)
        bootstrap = evidence.write_bootstrap(scratch, _MUTATION_BOOTSTRAP)
        process = subprocess.run([sys.executable, bootstrap, json.dumps(spec)], cwd=REPO,
                                 capture_output=True, text=True, env=dict(subproc_env(), PYTHONDONTWRITEBYTECODE='1'),
                                 timeout=1200)
        if not Path(out).exists():
            return dict(site, cls='BROKEN', findings=[dict(reason='no report')], output=process.stdout + process.stderr)
        report = json.loads(Path(out).read_text())
    if not tests:
        return dict(site, cls='BROKEN', findings=[dict(reason='no direct tests')], report=report)
    lines = [entry for entry in report['applied'] if entry['kind'] == 'line']
    sources, written = {}, {}
    for entry in lines:
        path = str(REPO / entry['path'])
        text = sources.setdefault(path, (REPO / entry['path']).read_text()).split('\n')
        text[entry['line'] - 1] = entry['new']
        sources[path] = '\n'.join(text)
        written.setdefault(path, []).append((entry['line'], *evidence.line_span(entry['old'], entry['new'])))
    sources[bootstrap] = _MUTATION_BOOTSTRAP
    mutant = evidence.Mutant(root=REPO, test_files=_TEST_FILES, helpers=ASSERTION_HELPERS, sources=sources,
                             written=written, whole=[bootstrap],
                             passthrough=[(bootstrap, *position) for position in _PASSTHROUGH])
    consumer = evidence.function_source((REPO / site['path']).read_text(), site['qualname'])
    own = [entry['old'].strip() for entry in lines if (entry['path'], entry['line']) == (site['path'], site['line'])]
    material = dict(harness='guard', path=site['path'], qualname=site['qualname'], mode=site['mode'],
                    rewrites=sorted([e['path'], e['old'], e['new']] for e in lines),
                    wraps=sorted([e['path'], e['qualname']] for e in report['applied'] if e['kind'] == 'wrap'),
                    consumer=None if consumer is None else evidence.sha256_text(consumer),
                    mutation=evidence.sha256_text(_MUTATION_TEXT))
    named = evidence.Site(site['id'], f"{site['path']}:{site['qualname']}", own[0] if own else '', material)
    cls, findings = evidence.classify(report, mutant, GUARD_APPROVALS, named, lambda test: evidence.function_source(
        _THIS_TEXT, '.'.join(test.split('.')[-2:])))
    return dict(site, cls=cls, findings=findings, report=report)


class ConsumerCompletenessTests(unittest.TestCase):
    def test_every_scanned_guard_has_a_mapped_consumer(self):
        self.assertEqual({(p, n) for p, n, _, _ in scanned_guard_lines()}, set(SCANNED_CONSUMERS))

    def test_every_named_consumer_and_test_exists(self):
        for path, name in OTHER_CONSUMERS:
            names = {s[2] for s in _qualified_spans(ast.parse((REPO / path).read_text()))}
            self.assertIn(name, names, path)
        methods = {name for cls in _TEST_CLASSES for name in dir(cls) if name.startswith('test_')}
        for tests in [*SCANNED_CONSUMERS.values(), *(spec['tests'] for spec in OTHER_CONSUMERS.values())]:
            self.assertTrue(tests)
            for test in tests:
                self.assertIn(test, methods)
        for site in mutation_sites():
            if site['mode'] != 'entry':
                self.assertIsNotNone(site['line'], site['id'])


@unittest.skipUnless(HAS_TORCH and HAS_JAX, 'requires Torch and JAX')
class GuardMutationTests(unittest.TestCase):
    """Each site's generated "accept v6 here" mutation must make its direct tests fail by assertion."""

    def test_every_site_mutation_is_detected(self):
        """Every site DETECTED; every approval used, and no approval matched by records of two sites or tests."""
        sites = mutation_sites()
        GUARD_APPROVALS.reset()
        workers = max(1, min(2, (os.cpu_count() or 1)))
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(run_site_mutation, sites))
        report = os.environ.get('POKEZERO_V6_MUTATION_REPORT')
        if report:
            Path(report).write_text(json.dumps(results, indent=1, default=str))
        undetected = [(r['id'], r['cls'], [f for f in r.get('findings', ()) if f.get('verdict') != 'DETECTED'])
                      for r in results if r['cls'] != 'DETECTED']
        self.assertGreaterEqual(len(results), 45)
        self.assertEqual(undetected, [])
        self.assertEqual(GUARD_APPROVALS.unused(), [])
        self.assertEqual(GUARD_APPROVALS.collisions(), {})


class ConsumerRefusalTests(RefusalAssertions, unittest.TestCase):
    """A v6 observation, declaration or v6-stamped data at each v5 entry point fails there; the plain control passes."""

    def test_v5_encoder(self):
        posterior = c.PublicPosterior(fixture.vocabulary(), 'blissey', 0b101, (0.2, 0.3, 0.5))
        args = dict(address=c.DecisionAddress(8, 9, 0), category_vocabulary_sha256='b' * 64)
        self.assertIs(type(c.append_belief_tokens(fixture.v4(), (posterior,) * 6, **args)), c.V5Observation)   # control
        self.assertRefuses(ValueError, 'an explicit original v4 observation is required', c.append_belief_tokens,
                           v6_observation(), (posterior,) * 6, **args)

    def test_v5_observation_refuses_the_v6_schema(self):
        base = v5_observation()
        self.assertEqual(dataclasses.replace(base), base)   # control
        self.assertRefuses(ValueError, 'explicit v5 decision/view contract required', dataclasses.replace, base,
                           schema_version=v6.OBSERVATION_SCHEMA_VERSION_V6)

    def test_batch_columns(self):
        base = v5_observation()
        labels = c.V5Labels(base.address)
        self.assertEqual(c.batch_columns([base], [labels])['batch_size'], 1)   # control
        self.assertRefuses(ValueError, 'one exact observation/label namespace per v5 batch required', c.batch_columns,
                           [v6_observation()], [labels])

    def test_labels(self):
        base = v5_observation()
        labels = c.V5Labels(base.address)
        self.assertIn('search_status', labels.columns(base))   # control
        self.assertRefuses(AttributeError, NO_OBSERVATION_ATTRIBUTE, labels.columns, v6_observation())

    def test_privileged_view(self):
        base = v5_observation()
        args = dict(peer_address=dataclasses.replace(base.address, owner=1), opponent_slot_map=tuple(range(6)),
                    peer_category_vocabulary_sha256='b' * 64)
        self.assertEqual(c.privileged_view(base, fixture.v4(owner=1, offset=100), **args).view, 'PRIVILEGED')   # control
        self.assertRefuses(ValueError, 'same original stream/frame and opposite owning seat required', c.privileged_view,
                           v6_observation(), fixture.v4(owner=1, offset=100), **args)

    def test_warm_start_plan(self):
        shapes = {'category_embedding.weight': (100, 8), 'token_type_embedding.weight': (16, 8),
                  'numeric_projection.weight': (8, 132)}
        args = dict(source_category_vocabulary_sha256='b' * 64, target_category_vocabulary_sha256='b' * 64)
        self.assertIn('copy', c.warm_start_shape_plan(shapes, shapes, **args))   # control
        self.assertRefuses(ValueError, 'v4 category rows/OOV layout must retain their original namespace',
                           c.warm_start_shape_plan, shapes, shapes, target_schema=v6.OBSERVATION_SCHEMA_VERSION_V6, **args)

    def test_decision_row(self):
        import test_v5_data as rows
        row = rows.row()   # control
        self.assertRefuses(ValueError, 'explicit original trajectory/v5 public decision required', dataclasses.replace,
                           row, observation=v6_observation(base=row.observation))
        peer = rows.row(privileged=True)   # control
        self.assertRefuses(ValueError, 'separate same-address training-only privileged view required',
                           dataclasses.replace, peer, privileged=v6_observation(base=row.observation))

    def test_batch_validation(self):
        import test_v5_data as rows
        from pokezero import v5_data
        decisions = [rows.row(0), rows.row(1)]
        batch = v5_data.attach_batch(rows.base_batch(decisions), decisions)
        v5_data.validate_batch(batch)   # control
        # The batch type runs validate_batch in its own constructor, so a re-stamped batch cannot even be built.
        for stamp in STAMPS:
            with self.subTest(stamp=stamp):
                self.assertRefuses(ValueError, 'v5 batch schema differs', dataclasses.replace, batch,
                                   v5_columns=MappingProxyType(dict(batch.v5_columns, **stamp)))

    def test_capture_observation_writer(self):
        from pokezero import v5_evaluation_capture as capture
        self.assertIn('posteriors', capture.observation_to_dict(v5_observation()))   # control
        self.assertRefuses(ValueError, 'actual public observation only', capture.observation_to_dict, v6_observation())

    def test_model_metadata(self):
        meta = json.loads(json.dumps(config().metadata()))
        self.assertEqual(V5ModelConfig.from_metadata(meta), config())   # control
        self.assertRefuses(ValueError, 'explicit public v5 model metadata required', V5ModelConfig.from_metadata,
                           dict(meta, observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6))
        self.assertRefuses(ValueError, 'explicit public v5 model metadata required', V5ModelConfig.from_metadata,
                           catalogue().v6_payload())

    def test_batch_bindings(self):
        from pokezero.v5_model import require_v5_bindings
        self.assertIsNone(require_v5_bindings(columns(), config()))   # control
        for stamp in STAMPS:
            with self.subTest(stamp=stamp):
                self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required',
                                   require_v5_bindings, columns(**stamp), config())
        self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, require_v5_bindings, columns(), catalogue())

    def test_regression_fixture_calculator_digest(self):
        from gpu_engine import table_gate_fixture as fixture_module
        self.assertEqual(len(fixture_module.calc_config_sha256(config(**SMALL))), 64)   # control
        for slot in (catalogue(), v6_observation()):
            self.assertRefuses(ValueError, 'calc_config_sha256: expected exact V5ModelConfig',
                               fixture_module.calc_config_sha256, slot)

    def test_model_builder(self):
        from pokezero.v5_model import build_v5_model
        if HAS_TORCH:
            self.assertEqual(build_v5_model(config(**SMALL), enable_v5=True).config, config(**SMALL))   # control
        for slot in (catalogue(), v6_observation()):
            self.assertRefuses(ValueError, 'explicit v5 model configuration/enablement required', build_v5_model, slot,
                               enable_v5=True)

    def test_appended_head_shapes(self):
        from pokezero import v5_label_extension as ext
        labels = ext.append_move_labels(plain(), ('psybeam',))
        self.assertIn('opponent_semantic_head.weight', ext.appended_head_shapes(labels, config(**SMALL)))   # control
        self.assertRefuses(ValueError, 'an AppendedMoveLabels record and a plain V5ModelConfig are required',
                           ext.appended_head_shapes, labels, catalogue())

    def test_run_plan(self):
        import test_v5_run as runs
        plan = runs.plan()   # control
        self.assertEqual(dataclasses.replace(plan).model, plan.model)
        self.assertRefuses(ValueError, 'explicit same-arm scratch model/loss/trainer and finite declaration required',
                           dataclasses.replace, plan, model=catalogue())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class JaxConsumerRefusalTests(RefusalAssertions, unittest.TestCase):
    def test_actor_shapes(self):
        from gpu_engine import v5_model as actor
        self.assertIn('category_embedding.weight', actor.shapes(config()))   # control
        for slot in (catalogue(), v6_observation()):
            self.assertRefuses(ValueError, 'explicit v5 model configuration required', actor.shapes, slot)
            self.assertRefuses(ValueError, 'explicit v5 model configuration required', actor.shapes, slot,
                               include_auxiliary=True)

    def small_actor(self):
        from gpu_engine import v5_model as actor
        cfg = config(**SMALL)
        rng = np.random.default_rng(5)
        params = {k: rng.normal(0, .1, s).astype(np.float32) for k, s in actor.shapes(cfg).items()}
        return actor, cfg, params

    def test_actor_prepare_inputs(self):
        actor, cfg, _ = self.small_actor()
        self.assertEqual(set(actor.prepare_inputs(columns(), cfg)), set(actor.MODEL_INPUTS))   # control
        for stamp in STAMPS:
            self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required',
                               actor.prepare_inputs, columns(**stamp), cfg)
        self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, actor.prepare_inputs, columns(), catalogue())

    def test_actor_forward(self):
        actor, cfg, params = self.small_actor()
        inputs = actor.prepare_inputs(columns(), cfg)
        self.assertEqual(tuple(actor.forward(params, inputs, cfg).policy_logits.shape), (2, 9))   # control
        for dtype in ('float32', 'bfloat16'):
            self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', actor.forward,
                               params, inputs, catalogue(), compute_dtype=dtype)

    def test_device_adapter(self):
        from gpu_engine import v5_observation as observation
        with patch.object(observation.v4_encoder, 'check_catalog', lambda catalog: None):
            # control: a plain configuration passes the configuration check and reaches the catalog's vocabulary
            self.assertRefuses(AttributeError, "has no attribute 'vocabulary'", observation.compile_adapter,
                               SimpleNamespace(), model_config=config())
            self.assertRefuses(ValueError, 'explicit v5 model/source namespace required', observation.compile_adapter,
                               SimpleNamespace(), model_config=catalogue())

    def test_device_append(self):
        from gpu_engine import v4_encoder, v5_observation as observation
        encoded = v4_encoder.Encoded(*([None] * len(v4_encoder.Encoded._fields)))
        state = v4_encoder.State(*([None] * len(v4_encoder.State._fields)))
        adapter = observation.Adapter(config(), None)
        # control: genuine Encoded/State/Adapter types pass the type guard and reach the retained-catalog check
        self.assertRefuses(ValueError, 'live original retained encoder catalog required', observation.append_device,
                           encoded, state, adapter, observer_sides=None)
        self.assertRefuses(ValueError, 'actual retained Encoded and public State required', observation.append_device,
                           v6_observation(), state, adapter, observer_sides=None)

    def test_device_actor_inputs(self):
        from gpu_engine import v5_observation as observation
        b = 2
        device = observation.Observation(
            numeric_features=np.zeros((b, 29, 132), np.float32), categorical_ids=np.zeros((b, 29, 41), np.int32),
            token_type_ids=np.zeros((b, 29), np.int32), attention_mask=np.ones((b, 29), bool),
            legal_action_mask=np.ones((b, 9), bool), switch_targets=None, admitted=np.ones(b, bool), error=None,
            posterior_weights=None, prior_weights=None, posterior_reason=None, pin_conflict=None)
        adapter = observation.Adapter(config(), None)
        inputs = observation.actor_inputs(device, adapter)   # control
        self.assertEqual(inputs['observation_schema'], c.OBSERVATION_SCHEMA_VERSION_V5)
        self.assertRefuses(ValueError, 'explicit appended public v5 observation required', observation.actor_inputs,
                           v6_observation(), adapter)
        self.assertRefuses(ValueError, 'explicit appended public v5 observation required', observation.actor_inputs,
                           device, catalogue())

    def test_device_collector(self):
        from gpu_engine import v5_device_rollout as rollout
        bindings = rollout.Bindings(label_vocabulary=plain(), category_sha256='b' * 64, source_sha256='d' * 64,
                                    actor_archives=('e' * 64, 'f' * 64), learner_sides=(True, False),
                                    declaration_sha256='0' * 64)
        self.assertRefuses(ValueError, 'finite chunk/request bounds', rollout.make_collector, None, None, config(), None,
                           bindings, sampling_seed=1, chunk_steps=0)   # control
        self.assertRefuses(ValueError, 'explicit model/config bindings required', rollout.make_collector, None, None,
                           catalogue(), None, bindings, sampling_seed=1, chunk_steps=0)

    def test_refill_collector(self):
        from gpu_engine import v2_collector, v5_device_rollout as rollout
        bindings = rollout.Bindings(label_vocabulary=plain(), category_sha256='b' * 64, source_sha256='d' * 64,
                                    actor_archives=('e' * 64, 'f' * 64), learner_sides=(True, False),
                                    declaration_sha256='0' * 64)
        roster = SimpleNamespace(bindings=bindings)
        self.assertRefuses(ValueError, 'declared refill roster required', v2_collector.RefillCollector, None, None,
                           config(), None, roster, lanes=1)   # control
        self.assertRefuses(ValueError, 'explicit model/config bindings required', v2_collector.RefillCollector, None,
                           None, catalogue(), None, roster, lanes=1)

    def test_fixed_input_profiler(self):
        import test_gpu_engine_device_selfplay_profile as profile
        snapshot = profile.fixture()
        args = dict(params={'inert': np.ones(1)}, engine_tables=object(), observation_tables=object(),
                    bindings={'fixture': 'not-actual-measurement'}, enable_profile=True, repeats=2, warmup=1,
                    tail_capacity=3)

        class Reached(Exception):
            pass
        with patch('gpu_engine.v5_model.validate_weights', side_effect=Reached('past the configuration check')):
            self.assertRefuses(Reached, 'past the configuration check', profile.p.profile_fixed, snapshot,
                               config=config(), **args)   # control
            self.assertRefuses(ValueError, 'actual original public29 model configuration required',
                               profile.p.profile_fixed, snapshot, config=catalogue(), **args)

    def test_depth1_decision_context(self):
        from gpu_engine.v5_depth1_provider import DecisionContext
        base = v5_observation()
        args = dict(address=base.address, source_frame_sha256='c' * 64, raw_policy_logits=(0.0,) * 9,
                    raw_public_value=0.0, actor_archive_sha256='d' * 64, opponent_archive_sha256='e' * 64,
                    history=None, own_static=None, battle_id='battle', battle_seed=7)
        self.assertIs(DecisionContext(public_observation=base, **args).public_observation, base)   # control
        self.assertRefuses(ValueError, 'same actual PUBLIC observation/address required', DecisionContext,
                           public_observation=v6_observation(base=base), **args)

    def test_capture_resolver(self):
        import test_v5_evaluation_capture as captures
        from pokezero import v5_evaluation_capture as capture
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference, document = captures.bank(root)
            protocol = captures.archives(root, reference, document)
            self.assertTrue(capture.resolve_original_capture(protocol, None).positions)   # control
            for index, stamp in enumerate(STAMPS):
                stamped = captures.mutate(root, protocol, 'siblings',
                                          lambda rows, stamp=stamp: rows[1]['origin']['root_view'].update(stamp))
                with self.subTest(stamp=stamp):
                    self.assertRefuses(ValueError, 'original root policy source namespace differs',
                                       capture.resolve_original_capture, stamped, None)

    def test_evaluation_batch_factory(self):
        """make_batch validates nothing when built; its first call refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import mechanics_guard, v2_engine_evaluation_device as device
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source

        class State(NamedTuple):
            done: object
            winner: object

        class _Eng(NamedTuple):
            tag: int

        class _ReqFeatures(NamedTuple):
            switch_legality: str = 'request'

        class _Obs(NamedTuple):
            belief: int
            features: object = _ReqFeatures()

        from test_engine_mechanics_guard import _real_december_sources
        dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION}
        set_source.write_declaration(dec_meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
        _, compiled_src = _real_december_sources()
        dec_cat = SimpleNamespace(source=compiled_src, masks=SimpleNamespace(switch_legality='request'))
        with (patch.object(device.transition, 'tables_from_metadata', return_value=_Eng(101)),
              patch.object(device.encoder, 'compile_tables', return_value=_Obs(0))):
            eng_tables, obs_tables = mechanics_guard.compile_admitted_tables(
                dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context='test_v6_contract.make_batch')

        seats = jnp.array([0, 1])
        legal = jnp.ones((2, 2, 9), bool)
        observation = SimpleNamespace(legal_action_mask=legal[:, 0], error=jnp.zeros(2, int))
        reached = []

        def actor_inputs(_):
            reached.append('inputs')
            return {}

        def run(model_config):
            with ExitStack() as stack:
                stack.enter_context(jax.disable_jit())
                for mod, name, impl in (
                        (device.transition, 'initialize_with_public', lambda raw, engine, *, belief_tables: (raw, 0)),
                        (device.transition, 'action_mask', lambda *_: legal),
                        (device.request_view, 'shown_mask', lambda *_: legal),
                        (device.sampling, 'request_seats', lambda _: jnp.ones((2, 2), bool)),
                        (device.sampling, 'refused_boundaries', lambda _: jnp.zeros(2, bool)),
                        (device, '_observe', lambda *_: observation),
                        (device.encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                play = device.make_batch(eng_tables, obs_tables, model_config, None, max_requests=3)
                return play(State(jnp.zeros(2, bool), seats), seats, seats, jnp.ones(2, bool), None, None)

        # control: the plain configuration reaches the actor's input checks (the stubbed inputs are empty)
        self.assertRefuses(KeyError, '', run, config(**SMALL))
        self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', run, catalogue())
        self.assertEqual(reached, ['inputs', 'inputs'])

    def test_conditioned_evaluation_batch_factory(self):
        """make_conditioned_batch, like make_batch, validates nothing when built; its first call refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import mechanics_guard, mixture_evaluation_device as conditioned, v2_engine_evaluation_device as device
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source

        class State(NamedTuple):
            done: object
            winner: object

        class _Eng(NamedTuple):
            tag: int

        class _ReqFeatures(NamedTuple):
            switch_legality: str = 'request'

        class _Obs(NamedTuple):
            belief: int
            features: object = _ReqFeatures()

        from test_engine_mechanics_guard import _real_december_sources
        dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION}
        set_source.write_declaration(dec_meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
        _, compiled_src = _real_december_sources()
        dec_cat = SimpleNamespace(source=compiled_src, masks=SimpleNamespace(switch_legality='request'))
        with (patch.object(device.transition, 'tables_from_metadata', return_value=_Eng(103)),
              patch.object(device.encoder, 'compile_tables', return_value=_Obs(0))):
            eng_tables, obs_tables = mechanics_guard.compile_admitted_tables(
                dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context='test_v6_contract.make_conditioned_batch')

        seats = jnp.array([0, 1])
        legal = jnp.ones((2, 2, 9), bool)
        blank = device.encoder.Observation(*(None,) * len(device.encoder.Observation._fields))
        observation = blank._replace(categorical_ids=jnp.zeros((2, 29, 41), jnp.int32), error=jnp.zeros(2, jnp.int32),
                                     legal_action_mask=legal[:, 0])
        reached = []

        def actor_inputs(shown):
            reached.append(int((shown.categorical_ids == 7).sum()))   # the format row, once per lane
            return {}

        def run(model_config):
            with ExitStack() as stack:
                stack.enter_context(jax.disable_jit())
                for mod, name, impl in (
                        (device.transition, 'initialize_with_public', lambda raw, engine, *, belief_tables: (raw, 0)),
                        (device.transition, 'action_mask', lambda *_: legal),
                        (device.request_view, 'shown_mask', lambda *_: legal),
                        (device.sampling, 'request_seats', lambda _: jnp.ones((2, 2), bool)),
                        (device.sampling, 'refused_boundaries', lambda _: jnp.zeros(2, bool)),
                        (device, '_observe', lambda *_: observation),
                        (device.encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                play = conditioned.make_conditioned_batch(eng_tables, obs_tables, model_config, None, max_requests=3,
                                                          format_row=7)
                return play(State(jnp.zeros(2, bool), seats), seats, seats, jnp.ones(2, bool), None, None)

        # control: the plain configuration reaches the actor's input checks (the stubbed inputs are empty)
        self.assertRefuses(KeyError, '', run, config(**SMALL))
        self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', run, catalogue())
        self.assertEqual(reached, [2, 2])

    def test_mixture_policy_opponent(self):
        """The opponent's seat of a mixture evaluation, with and without a format row: its first call refuses."""
        import jax.numpy as jnp
        from gpu_engine import engine_device_observation as encoder, mixture_evaluation, v2_engine_evaluation_device as device
        blank = encoder.Observation(*(None,) * len(encoder.Observation._fields))
        observation = blank._replace(categorical_ids=jnp.zeros((2, 29, 41), jnp.int32), error=jnp.zeros(2, jnp.int32),
                                     legal_action_mask=jnp.ones((2, 9), bool))
        reached = []

        def actor_inputs(shown):
            reached.append(int((shown.categorical_ids == 7).sum()))
            return {}

        def run(model_config, format_row):
            with patch.object(device, '_observe', lambda *_, **__: observation), \
                    patch.object(encoder, 'actor_inputs', actor_inputs):
                return mixture_evaluation.policy_opponent(model_config, None, format_row)(*[None] * 7)

        for format_row in (None, 7):
            with self.subTest(format_row=format_row):
                self.assertRefuses(KeyError, '', run, config(**SMALL), format_row)   # control
                self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', run,
                                   catalogue(), format_row)
        self.assertEqual(reached, [0, 0, 2, 2])

    def test_search_step_factory(self):
        """make_step validates nothing when built; its default forward refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import mechanics_guard, v2_search_head_to_head as h2h
        from gpu_engine import transition, engine_device_trackers as trackers, engine_device_observation as encoder
        from gpu_engine import benchmark_device_selfplay as sampling
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from gpu_engine.v5_device_rollout import RUNNING
        from pokezero import mechanics_revision, set_source

        class State(NamedTuple):
            done: object

        class _Eng(NamedTuple):
            tag: int

        class _ReqFeatures(NamedTuple):
            switch_legality: str = 'request'

        class _Obs(NamedTuple):
            belief: int
            features: object = _ReqFeatures()

        from test_engine_mechanics_guard import _real_december_sources
        dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION}
        set_source.write_declaration(dec_meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
        _, compiled_src = _real_december_sources()
        dec_cat = SimpleNamespace(source=compiled_src, masks=SimpleNamespace(switch_legality='request'))
        with (patch.object(transition, 'tables_from_metadata', return_value=_Eng(102)),
              patch.object(encoder, 'compile_tables', return_value=_Obs(0))):
            eng_tables, obs_tables = mechanics_guard.compile_admitted_tables(
                dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context='test_v6_contract.make_step')

        b = 2
        carry = SimpleNamespace(state=State(jnp.zeros(b, bool)), streams=np.arange(1, b + 1), public=None,
                                status=jnp.full(b, RUNNING))
        reached = []

        def actor_inputs(_):
            reached.append('inputs')
            return {'numeric_features': jnp.zeros((b, 1, 29, 132), jnp.float32)}

        def run(model_config):
            from gpu_engine import request_view
            with ExitStack() as stack:
                stack.enter_context(jax.disable_jit())
                for mod, name, impl in (
                        (request_view, 'require_execution_view', lambda *_, **__: 'execution'),
                        (sampling, 'request_seats', lambda _: jnp.ones((b, 2), bool)),
                        (transition, 'action_mask', lambda *_: jnp.ones((b, 2, 9), bool)),
                        (trackers, 'readout', lambda *_: None),
                        (encoder, 'encode', lambda *_, **__: SimpleNamespace()),
                        (encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                decide, _ = h2h.make_step(eng_tables, obs_tables, model_config, sampling_seed=1, max_requests=3)
                return decide(carry, (None, None), 0)

        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch,
                                    "v2_search_head_to_head\\.make_step:.*refuses player-view \\('request'\\) tables"):
            h2h.make_step(eng_tables, obs_tables, config(**SMALL), sampling_seed=1, max_requests=3)
        self.assertRefuses(KeyError, '', run, config(**SMALL))   # control
        self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', run, catalogue())
        self.assertEqual(reached, ['inputs'] * 4)


def _restamp(source, target, stamp):
    """Copy a saved checkpoint with its metadata re-stamped and its metadata digest recomputed, so only the stamp
    differs; returns the new file's provenance proof for the self-moves resolver."""
    import torch
    from pokezero import checkpoint_self_moves as checkpoints
    payload = torch.load(source, map_location='cpu', weights_only=True)
    payload['metadata'] = dict(payload['metadata'], **stamp)
    payload['metadata_sha256'] = checkpoints._sha(payload['metadata'])
    torch.save(payload, target)
    digest = hashlib.sha256(Path(target).read_bytes()).hexdigest()
    return checkpoints.off_from_receipt(checkpoints._writer_receipt(
        target, checkpoint_sha256=digest, metadata_sha256=payload['metadata_sha256'], self_moves=False)), digest


def _schema_blind_gate(path, *, expected_checkpoint_sha256=None):
    """checked_checkpoint without its schema comparisons: lets a loader's own schema check be reached directly."""
    import io
    import torch
    from pokezero import checkpoint_self_moves as checkpoints
    blob, digest = checkpoints._snapshot(path)
    if expected_checkpoint_sha256 is not None and digest != expected_checkpoint_sha256:
        raise ValueError('original checkpoint SHA256 differs')
    return checkpoints.CheckedCheckpoint(blob, digest, torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True))


@unittest.skipUnless(HAS_TORCH, 'requires Torch')
class TorchConsumerRefusalTests(RefusalAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def configurations(self, arm='B'):
        from pokezero import v5_training as training
        from pokezero.v5_loss import V5LossConfig
        return (config(arm=arm, **SMALL), V5LossConfig(arm=arm),
                training.TrainConfig(37, batch_size=1, epochs=1, learning_rate=.001, max_grad_norm=1.))

    def test_trainer_creation(self):
        from pokezero import v2_trainer, v5_training as training
        model, loss, train = self.configurations()
        self.assertIs(type(training.create(model, loss, train, enable_v5=True)), training.Runtime)   # controls
        self.assertIs(type(v2_trainer.create(model, loss, train, enable_v5=True)), v2_trainer.Runtime)
        for create in (training.create, v2_trainer.create):
            with self.subTest(create=create.__module__):
                self.assertRefuses(ValueError, 'same-arm explicit v5 model/loss/train configuration required', create,
                                   catalogue(), loss, train, enable_v5=True)

    def tensors_and_output(self):
        from pokezero.v5_loss import v5_batch_to_torch
        from pokezero.v5_model import build_v5_model, forward_v5
        cfg = config(**SMALL)
        model = build_v5_model(cfg, enable_v5=True).eval()
        tensors = v5_batch_to_torch(columns(), cfg)
        return cfg, model, tensors, forward_v5(model, tensors, include_auxiliary=True)

    def test_row_store(self):
        from pokezero import v2_trainer
        from pokezero.v5_loss import V5LossConfig, v5_batch_to_torch
        cfg = config(**SMALL)
        store = v5_batch_to_torch(columns(), cfg)
        self.assertEqual(v2_trainer.row_store(store, cfg, V5LossConfig(), validate=False).rows, 2)   # control
        self.assertRefuses(ValueError, 'same-arm explicit v5 model/loss configuration required', v2_trainer.row_store,
                           store, catalogue(), V5LossConfig(), validate=False)
        for stamp in STAMPS:
            self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required',
                               v2_trainer.row_store, dict(store, **stamp), cfg, V5LossConfig(), validate=False)

    def test_batch_adapter(self):
        from pokezero.v5_loss import v5_batch_to_torch
        cfg, _, tensors, _ = self.tensors_and_output()   # control
        self.assertEqual(tuple(tensors['categorical_ids'].shape), (2, 1, 29, 41))
        for training in (False, True):
            self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required',
                               v5_batch_to_torch, columns(**V6_SCHEMAS), cfg, training=training)
            self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, v5_batch_to_torch, columns(), catalogue(),
                               training=training)

    def test_torch_forward(self):
        from pokezero.v5_model import forward_v5
        cfg, model, tensors, output = self.tensors_and_output()   # control
        self.assertEqual(tuple(output.policy_logits.shape), (2, 9))
        self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required', forward_v5,
                           model, dict(tensors, **V6_SCHEMAS))
        self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, forward_v5, SimpleNamespace(config=catalogue()),
                           tensors)

    def test_v5_loss(self):
        from pokezero.v5_loss import V5LossConfig, v5_loss
        cfg, _, tensors, output = self.tensors_and_output()
        self.assertRefuses(ValueError, 'missing or wrong-shape v5 target: training_weights', v5_loss, output, tensors,
                           cfg, V5LossConfig())   # control: past the configuration and namespace checks
        self.assertRefuses(ValueError, 'typed v5 model output/config/loss config required', v5_loss, output, tensors,
                           catalogue(), V5LossConfig())
        self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required', v5_loss,
                           output, dict(tensors, **V6_SCHEMAS), cfg, V5LossConfig())

    def test_checkpoint_writers_write_nothing(self):
        from pokezero import v2_trainer, v5_training as training
        model, loss, train = self.configurations()
        runtime = training.create(model, loss, train, enable_v5=True)
        v2_runtime = v2_trainer.create(model, loss, train, enable_v5=True)
        for save, genuine in ((training.save_checkpoint, runtime), (v2_trainer.save_checkpoint, v2_runtime)):
            with self.subTest(writer=save.__module__), tempfile.TemporaryDirectory() as directory:
                save(Path(directory) / 'plain.pt', genuine)   # control
                self.assertIn('plain.pt', listing(directory))
            bad = dataclasses.replace(genuine, model_config=catalogue())
            self.assertIs(type(bad), type(genuine))
            with self.subTest(writer=save.__module__), tempfile.TemporaryDirectory() as directory:
                self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, save, Path(directory) / 'v6.pt', bad)
                self.assertEqual(listing(directory), [])

    def saved(self, directory, which):
        """A plain checkpoint from the real writer, and its real provenance (the writer's own encoding receipt)."""
        from pokezero import v2_trainer, v5_training as training
        from pokezero.checkpoint_self_moves import off_from_receipt
        model, loss, train = self.configurations()
        create, save = ((training.create, training.save_checkpoint) if which == 'v5'
                        else (v2_trainer.create, v2_trainer.save_checkpoint))
        path = Path(directory) / f'plain-{which}.pt'
        receipt = save(path, create(model, loss, train, enable_v5=True))
        return path, off_from_receipt(receipt['encoding_receipt'])

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_checkpoint_gate_and_loaders(self):
        """The shared gate and both loaders: real provenance for every file; controls load; nothing is caught broadly."""
        from pokezero import v2_trainer, v5_training as training
        from pokezero.checkpoint_self_moves import checked_checkpoint
        from pokezero import checkpoint_self_moves as checkpoints
        v6_descriptor = v6.v6_contract_descriptor(catalogue())
        descriptor_stamp = dict(source_contract=v6_descriptor, source_contract_sha256=checkpoints._sha(v6_descriptor))
        for which, load in (('v5', training.load_checkpoint), ('v2', v2_trainer.load_checkpoint)):
            with tempfile.TemporaryDirectory() as directory:
                plain_path, proof = self.saved(directory, which)
                checked_checkpoint(plain_path)   # control: the gate
                self.assertIsNotNone(load(plain_path, enable_v5=True, off_provenance=proof))   # control: the loader
                for index, stamp in enumerate(CHECKPOINT_STAMPS + (descriptor_stamp,)):
                    target = Path(directory) / f'v6-{index}.pt'
                    stamped_proof, _ = _restamp(plain_path, target, stamp)
                    with self.subTest(loader=which, stamp=index):
                        self.assertRefuses(ValueError, CHECKPOINT_REFUSAL, checked_checkpoint, target)
                        self.assertRefuses(ValueError, CHECKPOINT_REFUSAL, load, target, enable_v5=True,
                                           off_provenance=stamped_proof)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_loaders_own_schema_checks(self):
        """Each loader's (and export's) own schema comparisons, reached directly by making the shared gate schema-blind."""
        from gpu_engine import v5_model as actor
        from pokezero import v2_trainer, v5_training as training
        cases = (('v5', lambda p, proof: training.load_checkpoint(p, enable_v5=True, off_provenance=proof),
                  CHECKPOINT_REFUSAL),
                 ('v2', lambda p, proof: v2_trainer.load_checkpoint(p, enable_v5=True, off_provenance=proof),
                  'explicit intact same-source V2 checkpoint required'),
                 ('v5', None, CHECKPOINT_REFUSAL))
        for which, load, refusal in cases:
            with tempfile.TemporaryDirectory() as directory, \
                    patch('pokezero.checkpoint_self_moves.checked_checkpoint', _schema_blind_gate):
                plain_path, proof = self.saved(directory, which)
                if load is None:   # export: control writes an archive; a refusal writes nothing
                    digest = hashlib.sha256(plain_path.read_bytes()).hexdigest()
                    actor.export(plain_path, Path(directory) / 'plain.npz', expected_checkpoint_sha256=digest,
                                 enable_v5=True, off_provenance=proof)
                else:
                    self.assertIsNotNone(load(plain_path, proof))   # control
                for index, stamp in enumerate(CHECKPOINT_STAMPS):
                    target = Path(directory) / f'v6-{index}.pt'
                    stamped_proof, digest = _restamp(plain_path, target, stamp)
                    with self.subTest(loader=which if load else 'export', stamp=index):
                        if load is None:
                            before = listing(directory)
                            self.assertRefuses(ValueError, refusal, actor.export, target,
                                               Path(directory) / f'v6-{index}.npz', expected_checkpoint_sha256=digest,
                                               enable_v5=True, off_provenance=stamped_proof)
                            self.assertEqual(listing(directory), before)
                        else:
                            self.assertRefuses(ValueError, refusal, load, target, stamped_proof)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_mixture_export(self):
        """A mixture run's own exporter: its schema comparisons, reached directly by making the shared gate schema-blind.
        Each stamp alone is refused there; a refusal writes nothing."""
        import test_multimeta_train_foundation as foundation
        from gpu_engine import mixture_actor
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import v2_trainer
        from pokezero.checkpoint_self_moves import off_from_receipt
        model, loss, train = self.configurations()
        with tempfile.TemporaryDirectory() as directory, foundation.lineages(), \
                patch('pokezero.checkpoint_self_moves.checked_checkpoint', _schema_blind_gate):
            mixture = foundation.mixture_for(model)
            plan = SimpleNamespace(model=model, set_source_mixture=mixture, mechanics_revision=ENGINE_MECHANICS_REVISION,
                                   self_moves=False, **foundation.training_fields())
            runtime = v2_trainer.create(model, loss, train, enable_v5=True, set_source_mixture=mixture,
                                        mechanics_revision=ENGINE_MECHANICS_REVISION)
            plain_path = Path(directory) / 'plain-mixture.pt'
            receipt = v2_trainer.save_checkpoint(plain_path, runtime,
                                                 run_declaration=(None, ENGINE_MECHANICS_REVISION, None, None))
            exported = mixture_actor.export(plain_path, Path(directory) / 'plain.npz', plan=plan,
                                            expected_checkpoint_sha256=receipt['sha256'],
                                            off_provenance=off_from_receipt(receipt['encoding_receipt']))   # control
            self.assertEqual(exported['schema'], mixture_actor.ARCHIVE_SCHEMA)
            self.assertIn('plain.npz', listing(directory))
            for index, stamp in enumerate(CHECKPOINT_STAMPS):
                target = Path(directory) / f'v6-{index}.pt'
                stamped_proof, digest = _restamp(plain_path, target, stamp)
                with self.subTest(stamp=index):
                    before = listing(directory)
                    self.assertRefuses(ValueError, 'mixture checkpoint export: ' + CHECKPOINT_REFUSAL,
                                       mixture_actor.export, target, Path(directory) / f'v6-{index}.npz', plan=plan,
                                       expected_checkpoint_sha256=digest, off_provenance=stamped_proof)
                    self.assertEqual(listing(directory), before)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_mixture_archive_loader(self):
        """A mixture run's own archive reader refuses an archive stamped v6, by its model's schema or its contract digest,
        under a caller-trusted digest of the stamped bytes."""
        import test_multimeta_train_foundation as foundation
        from gpu_engine import mixture_actor
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import v2_trainer
        from pokezero.checkpoint_self_moves import off_from_receipt
        model, loss, train = self.configurations()
        with tempfile.TemporaryDirectory() as directory, foundation.lineages():
            mixture = foundation.mixture_for(model)
            plan = SimpleNamespace(model=model, set_source_mixture=mixture, mechanics_revision=ENGINE_MECHANICS_REVISION,
                                   self_moves=False, **foundation.training_fields())
            runtime = v2_trainer.create(model, loss, train, enable_v5=True, set_source_mixture=mixture,
                                        mechanics_revision=ENGINE_MECHANICS_REVISION)
            checkpoint, archive = Path(directory) / 'mixture.pt', Path(directory) / 'mixture.npz'
            receipt = v2_trainer.save_checkpoint(checkpoint, runtime,
                                                 run_declaration=(None, ENGINE_MECHANICS_REVISION, None, None))
            exported = mixture_actor.export(checkpoint, archive, plan=plan, expected_checkpoint_sha256=receipt['sha256'],
                                            off_provenance=off_from_receipt(receipt['encoding_receipt']))
            loaded = mixture_actor.load(archive, plan=plan, expected_archive_sha256=exported['weights_archive_sha256'],
                                        expected_checkpoint_sha256=receipt['sha256'])
            self.assertEqual(loaded[1], model)   # control
            with np.load(archive, allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            metadata = json.loads(arrays.pop('metadata_json').tobytes())
            stamped = dict(metadata['model'], observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6)
            other = hashlib.sha256(v6.OBSERVATION_SCHEMA_VERSION_V6.encode()).hexdigest()
            for index, (stamp, message) in enumerate((
                    (dict(model=stamped), 'explicit public v5 model metadata required'),
                    (dict(source_contract_sha256=other), 'mixture actor archive: explicit mixture training archive required'))):
                forged = Path(directory) / f'v6-{index}.npz'
                np.savez_compressed(forged, metadata_json=np.frombuffer(
                    json.dumps(dict(metadata, **stamp), sort_keys=True).encode(), np.uint8), **arrays)
                with self.subTest(stamp=sorted(stamp)):
                    self.assertRefuses(ValueError, message, mixture_actor.load, forged, plan=plan,
                                       expected_archive_sha256=hashlib.sha256(forged.read_bytes()).hexdigest(),
                                       expected_checkpoint_sha256=receipt['sha256'])

    def synthetic_checkpoint(self, directory):
        """A tiny plain v5 checkpoint written the way the actor tests write one."""
        import torch
        from gpu_engine import v5_model as actor
        from pokezero.v5_model import build_v5_model
        from pokezero.checkpoint_self_moves import _writer_receipt, off_from_receipt
        torch.manual_seed(3)
        cfg = config(**SMALL)
        model = build_v5_model(cfg, enable_v5=True).eval()
        metadata = dict(schema=actor.CHECKPOINT_SCHEMA, training_schema=c.TRAINING_CONTRACT_SCHEMA,
                        observation_schema=c.OBSERVATION_SCHEMA_VERSION_V5, model=cfg.metadata(),
                        source_contract=c.contract_descriptor(), source_contract_sha256=actor._sha(c.contract_descriptor()),
                        category_vocabulary_sha256=cfg.category_vocabulary_sha256,
                        label_vocabulary_sha256=cfg.label_vocabulary.sha256)
        payload = dict(metadata=metadata, metadata_sha256=actor._sha(metadata), state_dict=model.state_dict())
        path = Path(directory) / 'synthetic.pt'
        torch.save(payload, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        proof = off_from_receipt(_writer_receipt(path, checkpoint_sha256=digest, metadata_sha256=payload['metadata_sha256'],
                                                 self_moves=False))
        return path, digest, proof

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_actor_archive_loader_and_live_actor(self):
        from gpu_engine import v5_model as actor, v5_live_protocol as protocol
        from pokezero.live_protocol_actor import ActorContract
        with tempfile.TemporaryDirectory() as directory:
            path, digest, proof = self.synthetic_checkpoint(directory)
            archive = Path(directory) / 'plain.npz'
            receipt = actor.export(path, archive, expected_checkpoint_sha256=digest, enable_v5=True, off_provenance=proof)
            with np.load(archive, allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
            metadata = json.loads(arrays.pop('metadata_json').tobytes())
            metadata['model'] = dict(metadata['model'], observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6)
            forged = Path(directory) / 'v6.npz'
            np.savez_compressed(forged, metadata_json=np.frombuffer(json.dumps(metadata, sort_keys=True).encode(), np.uint8),
                                **arrays)
            forged_sha = hashlib.sha256(forged.read_bytes()).hexdigest()
            names = dict(expected_checkpoint_sha256=digest, expected_category_vocabulary_sha256='b' * 64,
                         expected_label_vocabulary_sha256=plain().sha256)
            loaded = actor.load(archive, expected_archive_sha256=receipt['weights_archive_sha256'], enable_v5=True, **names)
            self.assertEqual(loaded[1], config(**SMALL))   # control
            self.assertRefuses(ValueError, 'explicit public v5 model metadata required', actor.load, forged,
                               expected_archive_sha256=forged_sha, enable_v5=True, **names)
            contract = ActorContract.champion()
            # control: the plain archive passes the loader inside the live actor and reaches the catalog (absent here)
            self.assertRefuses(AttributeError, "'NoneType' object has no attribute 'masks'", protocol.load_factory,
                               archive, catalog=None, contract=contract,
                               expected_archive_sha256=receipt['weights_archive_sha256'], enable_v5=True, **names)
            self.assertRefuses(ValueError, 'explicit public v5 model metadata required', protocol.load_factory, forged,
                               catalog=None, contract=contract, expected_archive_sha256=forged_sha, enable_v5=True,
                               **names)


_TEST_CLASSES = (ConsumerRefusalTests, JaxConsumerRefusalTests, TorchConsumerRefusalTests)


def _dataclass_repr(record):
    """The text a frozen dataclass of the record's fields gives (the records' representation before #2115), built here
    from the plain fields."""
    if type(record) is v6.V6BlockDescriptor:
        return 'V6BlockDescriptor(' + ', '.join(f'{n}={v!r}' for n, v in zip(DESCRIPTOR_FIELDS, fields_of(record))) + ')'
    blocks = [_dataclass_repr(b) for b in record.v6_blocks]
    return 'V6Declaration(v6_blocks=(' + ', '.join(blocks) + (',' if len(blocks) == 1 else '') + '))'


# Consumer tests whose guarded call cannot be reached with a record offered in place of the v6 value: their setup
# first builds, from that value, the object the guarded slot takes (a V6Batch store, a store layout or a contract
# descriptor), so the record is refused in setup instead. Spelled out with the record it applies to.
RECORD_UNREACHABLE = {
    ('TorchConsumerRefusalTests.test_checkpoint_gate_and_loaders', 'descriptor'): 'setup needs v6_contract_descriptor',
    ('BatchConsumerTests.test_audit_compare', 'descriptor'): 'setup writes a V6Batch store',
    ('BatchConsumerTests.test_audit_compare', 'declaration'): 'setup writes a V6Batch store',
    ('BatchConsumerTests.test_bench_compare_cache', 'descriptor'): 'setup writes a V6Batch store',
    ('BatchConsumerTests.test_bench_compare_cache', 'declaration'): 'setup writes a V6Batch store',
    ('BatchConsumerTests.test_batch_to_torch', 'descriptor'): 'setup builds a store layout from a declaration',
    ('BatchConsumerTests.test_training_tensors', 'descriptor'): 'setup builds a store layout from a declaration',
    ('BatchConsumerTests.test_update', 'descriptor'): 'setup builds a store layout from a declaration'}


@unittest.skipUnless(HAS_TORCH and HAS_JAX, 'requires Torch and JAX')
class RecordsAtV5PathsTests(unittest.TestCase):
    """Worker rule 10 and #2115's review: what a v6 record does at each v5 path, as it did before #2115 made the records
    opaque. Typed slots refuse both records; the untyped nested-data helpers treat a record exactly as they treated the
    earlier dataclass records. Every expectation below is written out from the probe of main 2d370961 (the receipt
    shows both columns), not taken from this module."""

    def records(self):
        return {'descriptor': v6.v0_catalogue_block('slot.v1'), 'declaration': catalogue()}

    def test_every_typed_v5_slot_refuses_both_records(self):
        """Each consumer test is run again with each record offered wherever it offers a v6 value; every guarded call
        must still raise. The cases whose setup cannot be reached with a record are listed in RECORD_UNREACHABLE."""
        import test_v6_data as data_tests
        attempts = []

        def loose(case, error, message, call, *args, **kwargs):
            try:
                call(*args, **kwargs)
            except Exception:
                attempts.append(True)
                return
            raise AssertionError('a v5 slot accepted a v6 record')

        reached = 0
        for rname, record in self.records().items():
            for module, classes, helpers in ((sys.modules[__name__], _TEST_CLASSES, ('v6_observation', 'catalogue')),
                                             (data_tests, (data_tests.BatchConsumerTests,), ('v6_batch', 'catalogue'))):
                for cls in classes:
                    for name in sorted(n for n in dir(cls) if n.startswith('test_')):
                        label = (f'{cls.__name__}.{name}', rname)
                        with self.subTest(case=label):
                            offered = (lambda record: lambda *args, **kwargs: record)(record)
                            with ExitStack() as stack:
                                for helper in helpers:
                                    stack.enter_context(patch.object(module, helper, offered))
                                # The data tests import this file under its top-level name, a second module object:
                                # patch the helpers and the assertion in both.
                                for contract_module in {sys.modules[__name__], data_tests.contract}:
                                    stack.enter_context(patch.object(contract_module, 'catalogue', offered))
                                    stack.enter_context(patch.object(contract_module.RefusalAssertions, 'assertRefuses', loose))
                                result = unittest.TestResult()
                                cls(name).run(result)
                            self.assertEqual(result.failures, [], label)
                            if label in RECORD_UNREACHABLE:
                                self.assertEqual(len(result.errors), 1, label)
                                self.assertIn('ValueError', result.errors[0][1], label)
                            else:
                                self.assertEqual(result.errors, [], label)
                                reached += 1
        self.assertGreater(reached, 80)
        self.assertGreater(len(attempts), 100)

    def test_untyped_v5_helpers_treat_a_record_as_before(self):
        import torch
        from pokezero import v5_cuda_training_component, v5_data, v5_run
        from gpu_engine import v5_collection, v5_collection_data, v5_evaluation_capture, v5_owning_history
        shapes = {'category_embedding.weight': (100, 8), 'token_type_embedding.weight': (16, 8),
                  'numeric_projection.weight': (8, 132)}
        args = dict(source_category_vocabulary_sha256='b' * 64, target_category_vocabulary_sha256='b' * 64)
        for rname, record in self.records().items():
            with self.subTest(record=rname):
                # src/pokezero/v5_contract.py warm_start_shape_plan: an extra shape on both sides is converted with
                # tuple(); a record is not iterable (TypeError, as on main). An extra target-only shape is never read.
                with self.assertRaises(TypeError):
                    c.warm_start_shape_plan({**shapes, 'extra.weight': record}, {**shapes, 'extra.weight': record}, **args)
                plan = c.warm_start_shape_plan(shapes, {**shapes, 'extra.weight': record}, **args)
                self.assertEqual(plan['initialize'], ('extra.weight',))
                self.assertNotIn('extra.weight', plan['copy'])
                # The untyped walkers return the record itself, unchanged, as on main.
                for walk in (v5_data._jsonable, v5_data._immutable, v5_collection._as_tuple, v5_collection_data._tuple,
                             v5_evaluation_capture._host, v5_owning_history._freeze, v5_run._journal_diagnostics):
                    self.assertIs(walk(record), record, walk.__qualname__)
                # ... so serialising their result fails at the JSON step, and the v5 data digest raises, as on main.
                with self.assertRaises(TypeError):
                    json.dumps(v5_data._jsonable(record))
                with self.assertRaises(TypeError):
                    v5_data._sha(record)
                # src/pokezero/v5_cuda_training_component.py tensor_tree_sha digests repr() of anything that is not a
                # tensor, dict, tuple or list: the same text as the earlier dataclass, so the same digest as on main.
                self.assertEqual(v5_cuda_training_component.tensor_tree_sha(record, torch),
                                 hashlib.sha256(_dataclass_repr(record).encode()).hexdigest())
                self.assertEqual(repr(record), _dataclass_repr(record))

    def test_validate_batch_treats_a_record_as_before(self):
        """src/pokezero/v5_data.py validate_batch checks the row COUNT of search_refusal, not its contents, so a record
        there is accepted, as on main; at every other metadata row column it is refused, as on main."""
        import dataclasses
        import test_v5_data as rows
        from pokezero import v5_data
        decisions = [rows.row(0), rows.row(1)]
        batch = v5_data.attach_batch(rows.base_batch(decisions), decisions)
        columns = dict(batch.v5_columns)
        expected = {'addresses': TypeError, 'source_frame_sha256': ValueError, 'terminal_status': ValueError,
                    'search_status': ValueError, 'search_refusal': None, 'root_improvement_records': ValueError,
                    'terminal_source_sha256': ValueError}
        self.assertEqual(set(expected), set(v5_data.META_ROWS))
        for rname, record in self.records().items():
            for name, error in expected.items():
                with self.subTest(record=rname, column=name):
                    changed = dict(columns)
                    changed[name] = (record,) + tuple(columns[name][1:])
                    build = lambda: dataclasses.replace(batch, v5_columns=MappingProxyType(changed))
                    if error is None:
                        self.assertIs(build().v5_columns[name][0], record)
                    else:
                        with self.assertRaises(error):
                            build()


if __name__ == '__main__':
    unittest.main()
