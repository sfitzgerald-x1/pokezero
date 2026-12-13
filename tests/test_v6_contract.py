"""The v6 input contract skeleton (pokezero.v6_contract): declared blocks, a declaration digest and a v6 observation
type that every existing v5 consumer refuses.

Rules, each shown here by a test:
1. Invisible by default: the frozen v5 sources and the actor's recorded digests equal main; no existing source imports
   the module or reads a name its types expose (``FrozenSourceTests``, ``SourceScanTests``).
2. A separate type: each v5 consumer refuses a v6 observation, declaration or v6-stamped data at its public entry
   point, with a plain control that gets past the same point; writers leave no file (``*ConsumerRefusalTests``). The
   list of consumers is itself checked against a source scan of main (``ConsumerCompletenessTests``).
3. It declares; it does not admit: a LIVE descriptor is refused; an open block carries no data.
4. Ordered and frozen: any reorder, removal or in-place edit gives a different digest or is refused; growth appends.
5. The v5-over-v6 identity: a v6 observation with all blocks absent or zero projects to exactly its v5 observation,
   shown on recorded states (``RecordedStateIdentityTests``).

Oracles are independent of the code under test: digests of main's files pinned here, the digest formula written out
here, token positions read from the v5 encoder's own constants.
"""
import ast
import dataclasses
import hashlib
import importlib.util
import json
import os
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

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / 'tests' / 'data' / 'golden_corpus_sample'

# sha256 of the three frozen v5 sources on main (90a46aa90).
MAIN_SOURCE_SHA256 = {'src/pokezero/v5_model.py': 'eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
                      'src/pokezero/v5_contract.py': '92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
                      'gpu_engine/v5_model.py': '52ec0aa1ec3d92e5fcb4e2a8ba860be07daa0aa9ed0860f36546104023ff56b4'}
MAIN_ACTOR_DIGESTS = dict(
    TORCH_SOURCE_SHA256='eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
    CONTRACT_SOURCE_SHA256='92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
    ACCEPTED_ARCHIVE_TORCH_SOURCE_SHA256=['eee095f5894a11bcf47ea0fb6ef7b8e1ed3e775158f0e81359d1a279222dc16b',
                                          'f593bc5f41fa72d12d78fa57c8ff94b9cadff824f3a3a52cc026743fbd6e3d9b'],
    ACCEPTED_ARCHIVE_CONTRACT_SOURCE_SHA256=['92713c2b3d0b2860973ef5e522a3e5da47419c3ed37cf0d5f242f580fb10765f',
                                             'b6a823195350ff3fed68699ea70bd925c4e9df1ff4f65e222928098d75080170'])
# The golden sample's own manifest digest of arrays.npz (five recorded v4 states from one game).
GOLDEN_ARRAYS_SHA256 = '1c8f7e8ffa5c22ab587734336ce3475c879f7986f33dccd2d413d657b6f13a2f'
# Digests of declarations built from the V0 catalogue, pinned so any change to a descriptor is a visible diff.
PINNED = {'empty': '7c45da42fbe8e5cd716836a1834cae6afc2bfa0ec578ef2750f3b7fe88f250b9',
          'catalogue': '5f7f7dbb905b53daf9eab3eeb46e66bd7ce3d1a87e55501d27c0ef40b967cb16',
          'v5_contract_descriptor': '3af63db4ae90d55ba4af5ffb752b719c646bad1661168d0a58d19c4a79173799'}
SMALL = dict(width=8, layers=1, attention_heads=2, expert_width=8, value_hidden=(8, 8))
V6_SCHEMAS = dict(schema=v6.TRAINING_CONTRACT_SCHEMA_V6, observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6)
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


def descriptor(**change):
    return dataclasses.replace(v6.v0_catalogue_block('state.hail.v1'), **change)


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
        """The call raises ``error`` and the message contains ``message``: assertRaises, then an assertion on the
        message, so a failure elsewhere is not counted as the guard."""
        with self.assertRaises(error) as caught:
            call(*args, **kwargs)
        self.assertIn(message, str(caught.exception))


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

    def test_importing_the_module_changes_no_v5_identity(self):
        code = ('import json,hashlib\nfrom pokezero import v5_contract as c\n'
                'a=c._sha(c.contract_descriptor())\n'
                'import pokezero.v6_contract\n'
                'b=c._sha(c.contract_descriptor())\nprint(json.dumps([a,b]))\n')
        out = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env=subproc_env())
        before, after = json.loads(out.stdout)
        self.assertEqual(before, after)
        self.assertEqual(before, c._sha(c.contract_descriptor()))
        self.assertEqual(before, PINNED['v5_contract_descriptor'])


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
                                'state.locked.v1', 'state.stockpile.v1', 'rows.charge.v1', 'bag.overflow.v1'])
        for block in v6.V0_CATALOGUE:
            self.assertEqual(block.v6_status, 'DECLARED_ONLY')
            self.assertEqual(block.v6_initial_weight, 'ZERO')
        self.assertEqual(v6.v0_catalogue_block('rows.unknown.v1').v6_columns,
                         ('own_move', 'possible_move', 'possible_ability', 'possible_item', 'traced_ability', 'species'))
        self.assertEqual(v6.v0_catalogue_block('state.hail.v1').v6_shape, (29, 1))   # hail: one column
        self.assertEqual([f for f, _ in v6.v0_catalogue_block('slot.v1').v6_open], ['v6_rank', 'v6_rules'])
        restrict = v6.v0_catalogue_block('state.restrict.v1')
        self.assertIsNone(restrict.v6_shape)
        self.assertEqual([f for f, _ in restrict.v6_open], ['v6_shape', 'v6_columns', 'v6_divisors', 'v6_rules'])
        self.assertRefuses(ValueError, 'not in the V0 catalogue', v6.v0_catalogue_block, 'state.screens.v1')

    def test_live_status_is_refused(self):
        self.assertRefuses(ValueError, v6.LIVE_REFUSAL, descriptor, v6_status='LIVE')
        for status in ('live', 'ADMITTED', '', None):
            with self.subTest(status=status):
                self.assertRefuses(ValueError, v6.LIVE_REFUSAL, descriptor, v6_status=status)

    def test_zero_start(self):
        self.assertRefuses(ValueError, 'every block starts at zero weight', descriptor, v6_initial_weight='RANDOM')

    def test_kind_fixes_carrier_and_entry(self):
        self.assertRefuses(ValueError, 'fixed by the block kind', descriptor, v6_carrier='v6_bag')
        self.assertRefuses(ValueError, 'fixed by the block kind', descriptor, v6_entry='EMBEDDING_SUM')
        self.assertRefuses(ValueError, 'unknown block kind', descriptor, v6_kind='SCREENS')

    def test_identity_fields(self):
        for name in ('State.hail', 'state..hail', 'state.hail.', '1state', 'state-hail', ''):
            with self.subTest(name=name):
                self.assertRefuses(ValueError, 'dotted lowercase words', descriptor, v6_name=name)
        for version in (0, -1, True, 1.0, '1'):
            with self.subTest(version=version):
                self.assertRefuses(ValueError, 'positive integer', descriptor, v6_version=version)
        self.assertEqual(descriptor(v6_version=2).v6_key, 'state.hail.v2')

    def test_tokens(self):
        for tokens in ((22, 22), (23, 22), (29,), (-1,), (True,)):
            with self.subTest(tokens=tokens):
                self.assertRaises(ValueError, descriptor, v6_tokens=tokens)
        self.assertRefuses(ValueError, 'enters at least one', descriptor, v6_tokens=())
        labels = v6.v0_catalogue_block('labels.appended.v1')
        self.assertRefuses(ValueError, 'a label block enters no token', dataclasses.replace, labels, v6_tokens=(0,))

    def test_shapes_columns_and_divisors(self):
        self.assertRefuses(ValueError, 'state and bag blocks are (29, columns)', descriptor, v6_shape=(28, 1))
        self.assertRefuses(ValueError, 'one per column', descriptor, v6_shape=(29, 2))
        self.assertRefuses(ValueError, 'one divisor per float column', descriptor, v6_divisors=(1.0, 2.0))
        for divisors in ((0.0,), (-5.0,), (float('nan'),), (float('inf'),), (True,), ('5',)):
            with self.subTest(divisors=divisors):
                self.assertRaises(ValueError, descriptor, v6_divisors=divisors)
        rows = v6.v0_catalogue_block('rows.unknown.v1')
        self.assertRefuses(ValueError, 'without observation data has shape ()', dataclasses.replace, rows,
                           v6_shape=(29, 6))
        bag = v6.v0_catalogue_block('bag.overflow.v1')
        self.assertRefuses(ValueError, 'name columns have no divisors', dataclasses.replace, bag, v6_divisors=(1.0,) * 6)
        self.assertRefuses(ValueError, 'only a slot block has a low-rank map', descriptor, v6_rank=64)

    def test_open_fields_are_exactly_the_empty_ones(self):
        self.assertRefuses(ValueError, 'None exactly when it is listed as open', descriptor, v6_divisors=None)
        self.assertRefuses(ValueError, 'None exactly when it is listed as open', descriptor,
                           v6_open=(('v6_divisors', 'someone'),))
        filled = descriptor(v6_divisors=None, v6_open=(('v6_divisors', 'V6'),))
        self.assertTrue(filled.v6_is_open)
        for bad in ((('v6_name', 'x'),), (('v6_divisors', ''),), (('v6_divisors',),), ('v6_divisors',)):
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, descriptor, v6_divisors=None, v6_open=bad)
        slot = v6.v0_catalogue_block('slot.v1')
        self.assertRefuses(ValueError, 'in field order', dataclasses.replace, slot, v6_open=tuple(reversed(slot.v6_open)))

    def test_descriptors_are_frozen_values(self):
        block = v6.v0_catalogue_block('state.side_timers.v1')
        with self.assertRaises(dataclasses.FrozenInstanceError):
            block.v6_shape = (29, 9)
        self.assertIsInstance(block.v6_columns, tuple)
        self.assertEqual(descriptor(v6_columns=['hail_set_this_game_by_opponent']), descriptor())
        self.assertEqual(hash(descriptor()), hash(v6.v0_catalogue_block('state.hail.v1')))


class DeclarationTests(RefusalAssertions, unittest.TestCase):
    def oracle(self, blocks):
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
                                  'contract_descriptor_sha256': c._sha(c.contract_descriptor())},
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
                self.assertEqual(out.stdout.split(), [catalogue().v6_digest, v6.V6Declaration(()).v6_digest])

    def test_reorder_removal_and_edit_change_the_digest(self):
        blocks = v6.V0_CATALOGUE
        base = catalogue().v6_digest
        seen = {base}
        variants = [blocks[1:], blocks[:-1], blocks[:3] + blocks[4:], (blocks[1], blocks[0]) + blocks[2:],
                    tuple(reversed(blocks))]
        hail = blocks.index(v6.v0_catalogue_block('state.hail.v1'))
        for change in (dict(v6_version=2), dict(v6_columns=('hail_set_this_game',)), dict(v6_divisors=(2.0,)),
                       dict(v6_engine_facts=()), dict(v6_tokens=(0,)), dict(v6_rules=('changed',)),
                       dict(v6_divisors=None, v6_open=(('v6_divisors', 'V6'),))):
            variants.append(blocks[:hail] + (dataclasses.replace(blocks[hail], **change),) + blocks[hail + 1:])
        for variant in variants:
            digest = v6.V6Declaration(variant).v6_digest
            self.assertNotIn(digest, seen)
            seen.add(digest)

    def test_filling_an_open_field_changes_the_digest(self):
        slot = v6.v0_catalogue_block('slot.v1')
        filled = dataclasses.replace(slot, v6_rank=64, v6_open=slot.v6_open[1:])
        self.assertNotEqual(v6.V6Declaration((slot,)).v6_digest, v6.V6Declaration((filled,)).v6_digest)

    def test_growth_appends_only(self):
        blocks = v6.V0_CATALOGUE
        parent = v6.V6Declaration(blocks[:5])
        child = parent.v6_extend(*blocks[5:7])
        self.assertEqual(child.v6_blocks[:5], parent.v6_blocks)
        self.assertTrue(child.v6_is_extension_of(parent))
        self.assertNotEqual(child.v6_digest, parent.v6_digest)
        self.assertFalse(v6.V6Declaration((blocks[1], blocks[0]) + blocks[2:7]).v6_is_extension_of(parent))
        self.assertFalse(v6.V6Declaration(blocks[1:7]).v6_is_extension_of(parent))
        edited = dataclasses.replace(blocks[4], v6_rules=('lane order',), v6_open=blocks[4].v6_open[:1])
        self.assertFalse(v6.V6Declaration(blocks[:4] + (edited,) + blocks[5:7]).v6_is_extension_of(parent))
        self.assertRefuses(ValueError, 'once per declaration', parent.v6_extend, blocks[0])
        self.assertRefuses(ValueError, 'once per declaration', parent.v6_extend, dataclasses.replace(blocks[0], v6_version=2))
        self.assertRefuses(ValueError, 'V6Declaration is required', child.v6_is_extension_of, blocks[:5])

    def test_carrier_layout_is_append_only(self):
        hail, timers, stockpile = (v6.v0_catalogue_block(k) for k in ('state.hail.v1', 'state.side_timers.v1',
                                                                       'state.stockpile.v1'))
        first = v6.V6Declaration((hail, timers))
        grown = first.v6_extend(v6.v0_catalogue_block('slot.v1'), stockpile)
        self.assertEqual(first.v6_carrier_layout('v6_state'), (('state.hail.v1', 0, 1), ('state.side_timers.v1', 1, 9)))
        self.assertEqual(grown.v6_carrier_layout('v6_state')[:2], first.v6_carrier_layout('v6_state'))
        self.assertEqual(grown.v6_carrier_layout('v6_state')[2], ('state.stockpile.v1', 9, 10))
        blocked = first.v6_extend(v6.v0_catalogue_block('state.restrict.v1'), stockpile)
        self.assertRefuses(ValueError, 'open shape has no packed position', blocked.v6_carrier_layout, 'v6_state')
        self.assertRefuses(ValueError, 'only observation carriers', first.v6_carrier_layout, 'NAME_IDS')

    def test_only_exact_descriptors(self):
        class Sub(v6.V6BlockDescriptor):
            pass
        sub = Sub(**{f.name: getattr(descriptor(), f.name) for f in dataclasses.fields(v6.V6BlockDescriptor)})
        for blocks in ((sub,), (descriptor().v6_payload(),), 'state.hail.v1', None):
            with self.subTest(blocks=type(blocks)):
                self.assertRaises(ValueError, v6.V6Declaration, blocks)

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
        absent = v6_observation(data={})
        self.assertEqual(absent.v6_present, ())

    def test_an_open_block_cannot_carry_data(self):
        for key in ('state.delayed.v1', 'state.locked.v1', 'slot.v1'):
            block = v6.v0_catalogue_block(key)
            self.assertTrue(block.v6_is_open)
            with self.subTest(key=key):
                self.assertRefuses(ValueError, v6.OPEN_DATA_REFUSAL, v6_observation, data={key: zeros(block)})
        restrict = v6.v0_catalogue_block('state.restrict.v1')
        self.assertRefuses(ValueError, v6.OPEN_DATA_REFUSAL, v6_observation, data={restrict.v6_key: np.zeros((29, 3))})

    def test_data_must_match_its_declaration(self):
        hail = v6.v0_catalogue_block('state.hail.v1')
        self.assertRefuses(ValueError, 'carries no observation data', v6_observation, data={'rows.unknown.v1': ()})
        self.assertRefuses(ValueError, 'shape differs', v6_observation, data={hail.v6_key: np.zeros((29, 2))})
        self.assertRefuses(ValueError, 'undeclared blocks', v6_observation,
                           declaration=v6.V6Declaration((hail,)), data={'state.stockpile.v1': np.zeros((29, 1))})
        outside = np.zeros((29, 1)); outside[0, 0] = 1.0
        self.assertRefuses(ValueError, 'outside its declared tokens', v6_observation, data={hail.v6_key: outside})
        for value in (float('nan'), float('inf')):
            bad = np.zeros((29, 1)); bad[22, 0] = value
            self.assertRefuses(ValueError, 'finite real numbers', v6_observation, data={hail.v6_key: bad})
        bag = v6.v0_catalogue_block('bag.overflow.v1')
        negative = np.zeros((29, 6), np.int64); negative[1, 0] = -1
        self.assertRefuses(ValueError, 'non-negative integer rows', v6_observation, data={bag.v6_key: negative})
        self.assertRefuses(ValueError, 'a block appears once', v6_observation,
                           data=((hail.v6_key, np.zeros((29, 1))), (hail.v6_key, np.zeros((29, 1)))))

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
        self.assertRefuses(ValueError, 'v6 observation schema required', v6.V6Observation, base, catalogue(), {},
                           c.OBSERVATION_SCHEMA_VERSION_V5)

    def test_not_a_subclass_and_only_v6_names(self):
        for value in (v6_observation(), catalogue(), v6.v0_catalogue_block('slot.v1')):
            self.assertNotIsInstance(value, (c.V5Observation, V5ModelConfig, c.LabelVocabulary, c.V5Labels))
            self.assertEqual([n for n in dir(value) if not n.startswith('_') and not n.startswith('v6_')], [])
        for cls in (v6.V6Observation, v6.V6Declaration, v6.V6BlockDescriptor):
            self.assertEqual(cls.__mro__, (cls, object))

    def test_projection_identity(self):
        base = v5_observation()
        self.assertIs(v6.v6_project_v5(v6_observation(base=base)), base)
        self.assertIs(v6.v6_project_v5(v6_observation(base=base, data={})), base)
        self.assertIs(v6.v6_project_v5(v6_observation(base=base, declaration=v6.V6Declaration(()), data={})), base)
        hail = v6.v0_catalogue_block('state.hail.v1')
        live = np.zeros((29, 1)); live[22, 0] = 1.0
        self.assertRefuses(ValueError, 'has no v5 projection', v6.v6_project_v5, v6_observation(data={hail.v6_key: live}))
        bag = v6.v0_catalogue_block('bag.overflow.v1')
        row = np.zeros((29, 6), np.int64); row[1, 0] = 3
        self.assertRefuses(ValueError, 'has no v5 projection', v6.v6_project_v5, v6_observation(data={bag.v6_key: row}))
        self.assertRefuses(ValueError, 'V6Observation is required', v6.v6_project_v5, base)


def recorded_v5_states():
    """Recorded states as v5 observations, with where they came from. Today: the five recorded v4 states of
    tests/data/golden_corpus_sample (one game), lifted to v5 through the merged constructor append_belief_tokens with
    NO_SOURCE posteriors. This carries no real belief content: every belief token is the no-source row.
    HOOK: when the table gate's stored fixture of recorded v5 states (PR #2083) is on main, add its loader here."""
    from pokezero.observation import ObservationPerspective, PokeZeroObservationV0
    blob = (GOLDEN / 'arrays.npz').read_bytes()
    if hashlib.sha256(blob).hexdigest() != GOLDEN_ARRAYS_SHA256:
        raise AssertionError('golden sample arrays differ from their manifest')
    with np.load(GOLDEN / 'arrays.npz', allow_pickle=False) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    count = data['categorical_ids'].shape[0]
    posteriors = (c.PublicPosterior(fixture.vocabulary(), None, 0, (), reason='NO_SOURCE'),) * 6
    states = []
    for i in range(count):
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
    def sources(self):
        mine = (REPO / 'src/pokezero/v6_contract.py').resolve()
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.resolve() != mine:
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
        scanned, hits = 0, []
        for path in self.sources():
            scanned += 1
            for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                if pattern.search(line):
                    hits.append(f'{path.relative_to(REPO)}:{number}: {line.strip()}')
        self.assertGreater(scanned, 500)
        self.assertEqual(hits, [])

    def test_the_module_imports_nothing_that_trains_collects_searches_or_plays(self):
        tree = ast.parse((REPO / 'src/pokezero/v6_contract.py').read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.update((node.module or '') + ':' + a.name for a in node.names)
        self.assertEqual(imported, {'__future__:annotations', 'dataclasses:dataclass', 'hashlib', 'json', 'math',
                                    'numbers:Real', 're', 'typing:Mapping', ':v5_contract'})


# Every function on main that accepts a V5Observation or a V5ModelConfig by exact type, or compares a v5 schema string,
# found by the scan below, and the refusal test that covers it.
SCANNED_CONSUMERS = {
    ('src/pokezero/checkpoint_self_moves.py', 'checked_checkpoint'): 'test_checkpoint_loaders_and_export',
    ('src/pokezero/v2_trainer.py', 'row_store'): 'test_trainer_creation',
    ('src/pokezero/v2_trainer.py', '_restore_checkpoint'): 'test_checkpoint_loaders_and_export',
    ('src/pokezero/v5_contract.py', 'V5Observation.__post_init__'): 'test_v5_observation_refuses_the_v6_schema',
    ('src/pokezero/v5_contract.py', 'privileged_view'): 'test_privileged_view',
    ('src/pokezero/v5_contract.py', 'batch_columns'): 'test_batch_columns_and_labels',
    ('src/pokezero/v5_contract.py', 'warm_start_shape_plan'): 'test_warm_start_plan',
    ('src/pokezero/v5_data.py', 'DecisionRow.__post_init__'): 'test_decision_row',
    ('src/pokezero/v5_data.py', 'validate_batch'): 'test_batch_validation',
    ('src/pokezero/v5_evaluation_capture.py', 'observation_to_dict'): 'test_capture_observation_writer',
    ('src/pokezero/v5_evaluation_capture.py', 'resolve_original_capture'): 'test_capture_resolver',
    ('src/pokezero/v5_label_extension.py', 'appended_head_shapes'): 'test_appended_head_shapes',
    ('src/pokezero/v5_loss.py', 'v5_loss'): 'test_v5_loss',
    ('src/pokezero/v5_model.py', 'V5ModelConfig.from_metadata'): 'test_model_metadata',
    ('src/pokezero/v5_model.py', 'require_v5_bindings'): 'test_batch_bindings',
    ('src/pokezero/v5_model.py', 'build_v5_model'): 'test_model_builder',
    ('src/pokezero/v5_run.py', 'Plan.__post_init__'): 'test_run_plan',
    ('src/pokezero/v5_training.py', 'create'): 'test_trainer_creation',
    ('src/pokezero/v5_training.py', 'load_checkpoint'): 'test_checkpoint_loaders_and_export',
    ('gpu_engine/device_selfplay_profile.py', 'profile_fixed'): 'test_fixed_input_profiler',
    ('gpu_engine/v2_collector.py', 'RefillCollector.__init__'): 'test_collectors',
    ('gpu_engine/v5_depth1_provider.py', 'DecisionContext.__post_init__'): 'test_depth1_decision_context',
    ('gpu_engine/v5_device_rollout.py', 'make_collector'): 'test_collectors',
    ('gpu_engine/v5_model.py', 'shapes'): 'test_actor_shapes',
    ('gpu_engine/v5_model.py', 'export'): 'test_checkpoint_loaders_and_export',
    ('gpu_engine/v5_model.py', 'forward'): 'test_actor_inputs_and_forward',
    ('gpu_engine/v5_observation.py', 'compile_adapter'): 'test_device_adapter',
}
# Consumers the scan cannot see (duck-typed, or reached through another guard), named by the brief, each with its test.
OTHER_CONSUMERS = {
    ('src/pokezero/v5_contract.py', 'append_belief_tokens'): 'test_v5_encoder',
    ('src/pokezero/v5_contract.py', 'V5Labels.columns'): 'test_batch_columns_and_labels',
    ('src/pokezero/v5_loss.py', 'v5_batch_to_torch'): 'test_batch_adapter',
    ('src/pokezero/v5_model.py', 'forward_v5'): 'test_torch_forward',
    ('src/pokezero/v2_trainer.py', 'static_v5_loss'): 'test_static_v2_loss',
    ('src/pokezero/v5_training.py', 'save_checkpoint'): 'test_checkpoint_writers_write_nothing',
    ('src/pokezero/v2_trainer.py', 'save_checkpoint'): 'test_checkpoint_writers_write_nothing',
    ('src/pokezero/v2_trainer.py', 'load_checkpoint'): 'test_checkpoint_loaders_and_export',
    ('gpu_engine/v5_model.py', 'load'): 'test_actor_archive_loader_and_live_actor',
    ('gpu_engine/v5_model.py', 'prepare_inputs'): 'test_actor_inputs_and_forward',
    ('gpu_engine/v5_live_protocol.py', 'load_factory'): 'test_actor_archive_loader_and_live_actor',
    ('gpu_engine/v2_engine_evaluation_device.py', 'make_batch'): 'test_evaluation_batch_factory',
    ('gpu_engine/v2_search_head_to_head.py', 'make_step'): 'test_search_step_factory',
}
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


class ConsumerCompletenessTests(unittest.TestCase):
    def scan(self):
        found = set()
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                text = path.read_text(encoding='utf-8', errors='replace')
                if path.name == 'v6_contract.py' or not _CONSUMER_PATTERN.search(text):
                    continue
                spans = _qualified_spans(ast.parse(text))
                for number, line in enumerate(text.splitlines(), 1):
                    if _CONSUMER_PATTERN.search(line):
                        inner = [s for s in spans if s[0] <= number <= s[1]]
                        name = max(inner, key=lambda s: s[0])[2] if inner else '<module>'
                        found.add((str(path.relative_to(REPO)), name))
        return found

    def test_every_scanned_consumer_has_a_refusal_test(self):
        self.assertEqual(self.scan(), set(SCANNED_CONSUMERS))

    def test_every_named_consumer_exists_and_every_test_exists(self):
        for path, name in OTHER_CONSUMERS:
            names = {s[2] for s in _qualified_spans(ast.parse((REPO / path).read_text()))}
            self.assertIn(name, names, path)
        module = sys.modules[__name__]
        methods = {name for value in vars(module).values() if isinstance(value, type) and issubclass(value, unittest.TestCase)
                   for name in dir(value) if name.startswith('test_')}
        for test in {**SCANNED_CONSUMERS, **OTHER_CONSUMERS}.values():
            self.assertIn(test, methods)


class ConsumerRefusalTests(RefusalAssertions, unittest.TestCase):
    """A v6 observation, declaration or v6-stamped data at each v5 entry point fails there; the plain control passes."""

    def test_v5_encoder(self):
        posterior = c.PublicPosterior(fixture.vocabulary(), 'blissey', 0b101, (0.2, 0.3, 0.5))
        args = dict(address=c.DecisionAddress(8, 9, 0), category_vocabulary_sha256='b' * 64)
        c.append_belief_tokens(fixture.v4(), (posterior,) * 6, **args)   # control
        self.assertRefuses(ValueError, 'an explicit original v4 observation is required', c.append_belief_tokens,
                           v6_observation(), (posterior,) * 6, **args)

    def test_v5_observation_refuses_the_v6_schema(self):
        base = v5_observation()
        self.assertEqual(dataclasses.replace(base), base)   # control
        self.assertRefuses(ValueError, 'explicit v5 decision/view contract required', dataclasses.replace, base,
                           schema_version=v6.OBSERVATION_SCHEMA_VERSION_V6)

    def test_batch_columns_and_labels(self):
        base = v5_observation()
        labels = c.V5Labels(base.address)
        self.assertEqual(c.batch_columns([base], [labels])['batch_size'], 1)   # control
        self.assertRefuses(ValueError, 'one exact observation/label namespace per v5 batch required', c.batch_columns,
                           [v6_observation()], [labels])
        self.assertRefuses(AttributeError, NO_OBSERVATION_ATTRIBUTE, labels.columns, v6_observation())

    def test_privileged_view(self):
        base = v5_observation()
        args = dict(peer_address=dataclasses.replace(base.address, owner=1), opponent_slot_map=tuple(range(6)),
                    peer_category_vocabulary_sha256='b' * 64)
        c.privileged_view(base, fixture.v4(owner=1, offset=100), **args)   # control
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
        peer = rows.row(privileged=True)
        self.assertRefuses(ValueError, 'separate same-address training-only privileged view required',
                           dataclasses.replace, peer, privileged=v6_observation(base=row.observation))

    def test_batch_validation(self):
        import test_v5_data as rows
        from pokezero import v5_data
        decisions = [rows.row(0), rows.row(1)]
        batch = v5_data.attach_batch(rows.base_batch(decisions), decisions)
        v5_data.validate_batch(batch)   # control
        # The batch type runs validate_batch in its own constructor, so the re-stamped batch cannot even be built.
        self.assertRefuses(ValueError, 'v5 batch schema differs', dataclasses.replace, batch,
                           v5_columns=MappingProxyType(dict(batch.v5_columns, **V6_SCHEMAS)))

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
        require_v5_bindings(columns(), config())   # control
        for stamp in (V6_SCHEMAS, dict(schema=v6.TRAINING_CONTRACT_SCHEMA_V6),
                      dict(observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6)):
            with self.subTest(stamp=stamp):
                self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required',
                                   require_v5_bindings, columns(**stamp), config())
        self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, require_v5_bindings, columns(), catalogue())

    def test_model_builder(self):
        from pokezero.v5_model import build_v5_model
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
        self.assertRefuses(ValueError, 'explicit same-arm scratch model/loss/trainer and finite declaration required',
                           dataclasses.replace, plan, model=catalogue())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class JaxConsumerRefusalTests(RefusalAssertions, unittest.TestCase):
    def test_actor_shapes(self):
        from gpu_engine import v5_model as actor
        actor.shapes(config())   # control
        for slot in (catalogue(), v6_observation()):
            self.assertRefuses(ValueError, 'explicit v5 model configuration required', actor.shapes, slot)
            self.assertRefuses(ValueError, 'explicit v5 model configuration required', actor.shapes, slot,
                               include_auxiliary=True)

    def test_actor_inputs_and_forward(self):
        from gpu_engine import v5_model as actor
        cfg = config(**SMALL)
        rng = np.random.default_rng(5)
        params = {k: rng.normal(0, .1, s).astype(np.float32) for k, s in actor.shapes(cfg).items()}
        inputs = actor.prepare_inputs(columns(), cfg)   # control
        self.assertEqual(tuple(actor.forward(params, inputs, cfg).policy_logits.shape), (2, 9))
        self.assertRefuses(ValueError, 'explicit v5 batch and exact category/label namespaces required',
                           actor.prepare_inputs, columns(**V6_SCHEMAS), cfg)
        self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, actor.prepare_inputs, columns(), catalogue())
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

    def test_collectors(self):
        from gpu_engine import v2_collector, v5_device_rollout as rollout
        bindings = rollout.Bindings(label_vocabulary=plain(), category_sha256='b' * 64, source_sha256='d' * 64,
                                    actor_archives=('e' * 64, 'f' * 64), learner_sides=(True, False),
                                    declaration_sha256='0' * 64)
        self.assertRefuses(ValueError, 'finite chunk/request bounds', rollout.make_collector, None, None, config(), None,
                           bindings, sampling_seed=1, chunk_steps=0)   # control
        self.assertRefuses(ValueError, 'explicit model/config bindings required', rollout.make_collector, None, None,
                           catalogue(), None, bindings, sampling_seed=1, chunk_steps=0)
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
        DecisionContext(public_observation=base, **args)   # control
        self.assertRefuses(ValueError, 'same actual PUBLIC observation/address required', DecisionContext,
                           public_observation=v6_observation(base=base), **args)

    def test_capture_resolver(self):
        import test_v5_evaluation_capture as captures
        from pokezero import v5_evaluation_capture as capture
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference, document = captures.bank(root)
            protocol = captures.archives(root, reference, document)
            capture.resolve_original_capture(protocol, None)   # control
            stamped = captures.mutate(root, protocol, 'siblings',
                                      lambda rows: rows[1]['origin']['root_view'].update(V6_SCHEMAS))
            self.assertRefuses(ValueError, 'original root policy source namespace differs',
                               capture.resolve_original_capture, stamped, None)

    def test_evaluation_batch_factory(self):
        """make_batch validates nothing when built; its first call refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_engine_evaluation_device as device

        class State(NamedTuple):
            done: object
            winner: object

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
                        (device.sampling, 'request_seats', lambda _: jnp.ones((2, 2), bool)),
                        (device, '_observe', lambda *_: observation),
                        (device.encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                play = device.make_batch(None, SimpleNamespace(belief=0), model_config, None, max_requests=3)
                return play(State(jnp.zeros(2, bool), seats), seats, seats, jnp.ones(2, bool), None, None)

        with self.assertRaises(KeyError):   # control: the plain configuration reaches the actor's input checks
            run(config(**SMALL))
        self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', run, catalogue())
        self.assertEqual(reached, ['inputs', 'inputs'])

    def test_search_step_factory(self):
        """make_step validates nothing when built; its default forward refuses."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import v2_search_head_to_head as h2h
        from gpu_engine import transition, engine_device_trackers as trackers, engine_device_observation as encoder
        from gpu_engine import benchmark_device_selfplay as sampling
        from gpu_engine.v5_device_rollout import RUNNING

        class State(NamedTuple):
            done: object

        b = 2
        carry = SimpleNamespace(state=State(jnp.zeros(b, bool)), streams=np.arange(1, b + 1), public=None,
                                status=jnp.full(b, RUNNING))
        reached = []

        def actor_inputs(_):
            reached.append('inputs')
            return {'numeric_features': jnp.zeros((b, 1, 29, 132), jnp.float32)}

        def run(model_config):
            with ExitStack() as stack:
                stack.enter_context(jax.disable_jit())
                for mod, name, impl in (
                        (sampling, 'request_seats', lambda _: jnp.ones((b, 2), bool)),
                        (transition, 'action_mask', lambda *_: jnp.ones((b, 2, 9), bool)),
                        (trackers, 'readout', lambda *_: None),
                        (encoder, 'encode', lambda *_, **__: SimpleNamespace()),
                        (encoder, 'actor_inputs', actor_inputs)):
                    stack.enter_context(patch.object(mod, name, impl))
                decide, _ = h2h.make_step(None, None, model_config, sampling_seed=1, max_requests=3)
                return decide(carry, (None, None), 0)

        with self.assertRaises(KeyError):   # control
            run(config(**SMALL))
        self.assertRefuses(ValueError, 'explicit v5 config and float32/bfloat16 precision required', run, catalogue())
        self.assertEqual(reached, ['inputs'] * 4)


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

    def test_static_v2_loss(self):
        import torch
        from pokezero.v2_trainer import static_v5_loss
        from pokezero.v5_loss import V5LossConfig
        cfg, _, _, output = self.tensors_and_output()
        tensors = dict(training_weights=torch.ones(2))
        counts = torch.tensor([3, 2])
        self.assertRefuses(KeyError, 'legal_action_mask', static_v5_loss, output, tensors, cfg, V5LossConfig(),
                           variant_counts=counts)   # control: past the configuration reads
        self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, static_v5_loss, output, tensors, catalogue(),
                           V5LossConfig(), variant_counts=counts)

    def test_checkpoint_writers_write_nothing(self):
        from pokezero import v2_trainer, v5_training as training
        model, loss, train = self.configurations()
        runtime = training.create(model, loss, train, enable_v5=True)
        v2_runtime = v2_trainer.create(model, loss, train, enable_v5=True)
        with tempfile.TemporaryDirectory() as directory:
            training.save_checkpoint(Path(directory) / 'plain.pt', runtime)   # control
            self.assertIn('plain.pt', listing(directory))
        with tempfile.TemporaryDirectory() as directory:
            v2_trainer.save_checkpoint(Path(directory) / 'plain.pt', v2_runtime)   # control
            self.assertIn('plain.pt', listing(directory))
        for save, genuine in ((training.save_checkpoint, runtime), (v2_trainer.save_checkpoint, v2_runtime)):
            bad = dataclasses.replace(genuine, model_config=catalogue())
            self.assertIs(type(bad), type(genuine))
            with self.subTest(writer=save.__module__), tempfile.TemporaryDirectory() as directory:
                self.assertRefuses(AttributeError, NO_DECLARATION_ATTRIBUTE, save, Path(directory) / 'v6.pt', bad)
                self.assertEqual(listing(directory), [])

    def synthetic_checkpoint(self, directory, *, stamp=None, name=None):
        """A tiny plain v5 checkpoint written the way the actor tests write one; ``stamp`` re-stamps its metadata."""
        import torch
        from gpu_engine import v5_model as actor
        from pokezero.v5_model import build_v5_model
        torch.manual_seed(3)
        cfg = config(**SMALL)
        model = build_v5_model(cfg, enable_v5=True).eval()
        metadata = dict(schema=actor.CHECKPOINT_SCHEMA, training_schema=c.TRAINING_CONTRACT_SCHEMA,
                        observation_schema=c.OBSERVATION_SCHEMA_VERSION_V5, model=cfg.metadata(),
                        source_contract=c.contract_descriptor(), source_contract_sha256=actor._sha(c.contract_descriptor()),
                        category_vocabulary_sha256=cfg.category_vocabulary_sha256,
                        label_vocabulary_sha256=cfg.label_vocabulary.sha256)
        metadata.update(stamp or {})
        payload = dict(metadata=metadata, metadata_sha256=actor._sha(metadata), state_dict=model.state_dict())
        path = Path(directory) / (name or ('v6.pt' if stamp else 'plain.pt'))
        torch.save(payload, path)
        return path, hashlib.sha256(path.read_bytes()).hexdigest(), payload

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_checkpoint_loaders_and_export(self):
        """Each loader gets its own writer's plain checkpoint as the control and a copy re-stamped with the v6 schema
        strings (or carrying a v6 contract descriptor), whose metadata digest is recomputed so only the stamp differs."""
        import torch
        from gpu_engine import v5_model as actor
        from pokezero import v2_trainer, v5_training as training
        from pokezero import checkpoint_self_moves as checkpoints
        from pokezero.checkpoint_self_moves import _writer_receipt, checked_checkpoint, off_from_receipt
        refusal = 'explicit intact same-source v5 checkpoint required'
        descriptor = v6.v6_contract_descriptor(catalogue())
        stamps = (dict(training_schema=v6.TRAINING_CONTRACT_SCHEMA_V6, observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6),
                  dict(observation_schema=v6.OBSERVATION_SCHEMA_VERSION_V6),
                  dict(source_contract=descriptor, source_contract_sha256=checkpoints._sha(descriptor)))

        def restamped(plain_path, directory, stamp, index):
            payload = torch.load(plain_path, map_location='cpu', weights_only=True)
            payload['metadata'] = dict(payload['metadata'], **stamp)
            payload['metadata_sha256'] = checkpoints._sha(payload['metadata'])
            path = Path(directory) / f'v6-{index}.pt'
            torch.save(payload, path)
            return path

        model, loss, train = self.configurations()
        for create, save, load in ((training.create, training.save_checkpoint, training.load_checkpoint),
                                   (v2_trainer.create, v2_trainer.save_checkpoint, v2_trainer.load_checkpoint)):
            with self.subTest(loader=load.__module__), tempfile.TemporaryDirectory() as directory:
                plain_path = Path(directory) / 'plain.pt'
                save(plain_path, create(model, loss, train, enable_v5=True))
                checked_checkpoint(plain_path)   # control: the shared first gate
                try:
                    load(plain_path, enable_v5=True)   # control: the plain file gets past every schema gate
                except Exception as error:
                    self.assertNotIn(refusal, str(error))
                for index, stamp in enumerate(stamps):
                    path = restamped(plain_path, directory, stamp, index)
                    self.assertRefuses(ValueError, refusal, checked_checkpoint, path)
                    self.assertRefuses(ValueError, refusal, load, path, enable_v5=True)
        with tempfile.TemporaryDirectory() as directory:
            plain_path, plain_sha, plain_payload = self.synthetic_checkpoint(directory)
            proof = off_from_receipt(_writer_receipt(plain_path, checkpoint_sha256=plain_sha,
                                                     metadata_sha256=plain_payload['metadata_sha256'], self_moves=False))
            actor.export(plain_path, Path(directory) / 'plain.npz', expected_checkpoint_sha256=plain_sha, enable_v5=True,
                         off_provenance=proof)   # control
            for index, stamp in enumerate(stamps):
                path, digest, payload = self.synthetic_checkpoint(directory, stamp=stamp, name=f'v6-{index}.pt')
                stamped_proof = off_from_receipt(_writer_receipt(path, checkpoint_sha256=digest,
                                                 metadata_sha256=payload['metadata_sha256'], self_moves=False))
                before = listing(directory)
                self.assertRefuses(ValueError, refusal, actor.export, path, Path(directory) / f'v6-{index}.npz',
                                   expected_checkpoint_sha256=digest, enable_v5=True, off_provenance=stamped_proof)
                self.assertEqual(listing(directory), before)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_actor_archive_loader_and_live_actor(self):
        from gpu_engine import v5_model as actor, v5_live_protocol as protocol
        from pokezero.checkpoint_self_moves import _writer_receipt, off_from_receipt
        from pokezero.live_protocol_actor import ActorContract
        with tempfile.TemporaryDirectory() as directory:
            path, digest, payload = self.synthetic_checkpoint(directory)
            proof = off_from_receipt(_writer_receipt(path, checkpoint_sha256=digest,
                                                     metadata_sha256=payload['metadata_sha256'], self_moves=False))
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
            actor.load(archive, expected_archive_sha256=receipt['weights_archive_sha256'], enable_v5=True, **names)   # control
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


if __name__ == '__main__':
    unittest.main()
