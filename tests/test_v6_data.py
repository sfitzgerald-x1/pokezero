"""The v6 training carrier (pokezero.v6_data): the store layout a declaration fixes, the V6Batch type, its store, and
the refusal of every v5 batch consumer.

Oracles: the contract's descriptors, a store layout and digest formula written out here, the v5 batch fixtures of
test_v5_data and test_v5_training, and a scan of main for every function that reads a v5 batch's columns.
"""
import ast
import concurrent.futures
import dataclasses
import decimal
import enum
import fractions
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from unittest import mock

import numpy as np

from pokezero import dataset, v5_data, v5_training
from pokezero import v6_contract as v6
from pokezero import v6_data
from pokezero.dataset import TrainingBatch
import test_v5_data as rows
import test_v6_contract as contract
from _subproc_env import subproc_env
import _mutation_evidence as evidence

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
REPO = Path(__file__).resolve().parent.parent
NO_V5_COLUMNS = "'V6Batch' object has no attribute 'v5_columns'"
VOCAB = 'b' * 64   # the category vocabulary identity of the test_v5_data fixtures


def read(path, declaration=None, vocabulary=VOCAB):
    return v6_data.read_v6_cache(path, catalogue() if declaration is None else declaration,
                                 category_vocabulary_sha256=vocabulary)


def reseal(path, metadata):
    """Write ``metadata`` back with a recomputed metadata digest (a self-consistent store)."""
    check = dict(metadata)
    check.pop('metadata_sha256', None)
    metadata = dict(check, metadata_sha256=v6_data._sha(check))
    (Path(path) / 'v6_metadata.json').write_text(json.dumps(metadata, sort_keys=True))
    return metadata
MON = tuple(range(1, 13))
# The catalogue's store layout, written out: key, array file, carrier, element type, row shape, tokens.
CATALOGUE_LAYOUT = (
    ('state.hail.v1', 'v6__state.hail.v1', 'v6_state', 'float32', (29, 1), (22,)),
    ('state.side_timers.v1', 'v6__state.side_timers.v1', 'v6_state', 'float32', (29, 8), (0,)),
    ('state.delayed.v1', 'v6__state.delayed.v1', 'v6_state', 'float32', (29, 2), (0,)),
    ('state.restrict.v1', 'v6__state.restrict.v1', 'v6_state', 'float32', (29, 3), tuple(range(1, 17))),
    ('state.locked.v1', 'v6__state.locked.v1', 'v6_state', 'float32', (29, 2), MON),
    ('state.stockpile.v1', 'v6__state.stockpile.v1', 'v6_state', 'float32', (29, 1), MON),
    ('bag.overflow.v1', 'v6__bag.overflow.v1', 'v6_bag', 'int64', (29, 6), MON),
    ('bag.disabled_move.v1', 'v6__bag.disabled_move.v1', 'v6_bag', 'int64', (29, 1), tuple(range(7, 13))),
)
CATALOGUE_ABSENT = ('slot.v1',)   # the three duration blocks are carried since their fill at Showdown 24c80eef


def catalogue():
    return v6.V6Declaration(v6.V0_CATALOGUE)


def decisions(n=2):
    return [rows.row(i) for i in range(n)]


def v5_batch(n=2):
    made = decisions(n)
    return v5_data.attach_batch(rows.base_batch(made), made)


def blocks(n=2, declaration=None, *, nonzero=False):
    """Zero blocks, or (``nonzero``) one value per row that differs between rows and between blocks."""
    out = {}
    for number, entry in enumerate(v6_data.store_layout(catalogue() if declaration is None else declaration)):
        value = np.zeros((n, *entry.shape), entry.dtype)
        if nonzero:
            for row in range(n):
                value[row, entry.tokens[0], 0] = (3 + row + 10 * number) if entry.dtype == 'int64' else (row + 1) / 8
        out[entry.key] = value
    return out


def v6_batch(n=2, *, nonzero=False):
    return v6_data.V6Batch(v5_batch(n), catalogue(), blocks(n, nonzero=nonzero))


def extended():
    extra = v6.v0_catalogue_block('state.stockpile.v1')._replace(v6_name='state.test_extra')
    return catalogue().v6_extend(extra)


def replaced(key, **change):
    return v6.V6Declaration(tuple(b._replace(**change) if b.v6_key == key else b for b in v6.V0_CATALOGUE))


class Stop(Exception):
    """Raised by a patched later step: the call got past the boundary under test."""


class LayoutTests(contract.RefusalAssertions, unittest.TestCase):
    def test_catalogue_layout_is_the_written_one(self):
        layout = v6_data.store_layout(catalogue())
        self.assertEqual(tuple(tuple(e) for e in layout), CATALOGUE_LAYOUT)
        self.assertEqual(v6_data.absent_blocks(catalogue()), CATALOGUE_ABSENT)
        for entry in layout:
            block = v6.v0_catalogue_block(entry.key)
            self.assertEqual((entry.carrier, entry.dtype, entry.shape, entry.tokens),
                             (block.v6_carrier, block.v6_dtype, block.v6_shape, block.v6_tokens))
            self.assertTrue(all(type(x) is int for x in entry.shape + entry.tokens))

    def test_layout_digest_formula(self):
        declaration = catalogue()
        payload = {'schema': 'pokezero.store_layout.v6', 'declaration_sha256': declaration.v6_digest,
                   'carried': [[k, a, c, d, list(s), list(t)] for k, a, c, d, s, t in CATALOGUE_LAYOUT],
                   'absent': list(CATALOGUE_ABSENT)}
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(v6_data.layout_sha256(declaration), expected)
        self.assertEqual(v6_data.layout_payload(declaration), payload)

    def test_appending_a_block_appends_one_entry(self):
        base, grown = v6_data.store_layout(catalogue()), v6_data.store_layout(extended())
        self.assertEqual(grown[:-1], base)
        self.assertEqual(grown[-1].key, 'state.test_extra.v1')
        self.assertNotEqual(v6_data.layout_sha256(extended()), v6_data.layout_sha256(catalogue()))

    def test_filling_an_open_field_adds_that_block_and_changes_no_entry(self):
        filled = replaced('slot.v1', v6_rank=64, v6_rules=('test fill',), v6_open=())
        layout = v6_data.store_layout(filled)
        self.assertEqual(layout[0].key, 'slot.v1')
        self.assertEqual((layout[0].carrier, layout[0].dtype, layout[0].shape), ('v6_slot_weights', 'float32', (6, 24, 2)))
        self.assertEqual(layout[1:], v6_data.store_layout(catalogue()))
        self.assertNotIn('slot.v1', v6_data.absent_blocks(filled))
        self.assertNotEqual(v6_data.layout_sha256(filled), v6_data.layout_sha256(catalogue()))

    def test_reordering_changes_the_layout_and_its_digest(self):
        order = list(v6.V0_CATALOGUE)
        i, j = (order.index(v6.v0_catalogue_block(k)) for k in ('state.hail.v1', 'state.stockpile.v1'))
        order[i], order[j] = order[j], order[i]
        swapped = v6.V6Declaration(tuple(order))
        self.assertNotEqual([e.key for e in v6_data.store_layout(swapped)],
                            [e.key for e in v6_data.store_layout(catalogue())])
        self.assertNotEqual(v6_data.layout_sha256(swapped), v6_data.layout_sha256(catalogue()))

    def test_only_a_valid_declaration(self):
        self.assertRefuses(ValueError, 'a V6Declaration is required', v6_data.store_layout, v6.V0_CATALOGUE)
        other_base = catalogue().v6_base.replace(catalogue().v6_payload()['base']['contract_descriptor_sha256'], 'f' * 64)
        foreign = v6.V6Declaration(v6.V0_CATALOGUE, other_base)   # the catalogue over another v5 base
        self.assertRefuses(ValueError, 'declaration changed after construction', v6_data.store_layout, foreign)


class BatchTests(contract.RefusalAssertions, unittest.TestCase):
    def test_holds_the_base_the_declaration_and_every_carried_block(self):
        given = blocks(nonzero=True)
        batch = v6_data.V6Batch(v5_batch(), catalogue(), given)
        self.assertEqual(batch.v6_rows, 2)
        self.assertEqual(batch.v6_keys, tuple(k for k, *_ in CATALOGUE_LAYOUT))
        self.assertEqual(batch.v6_layout_sha256, v6_data.layout_sha256(catalogue()))
        for key, value in given.items():
            got = batch.v6_block(key)
            self.assertEqual((got.dtype, got.shape), (value.dtype, value.shape))
            self.assertEqual(got.tobytes(), value.tobytes())
        self.assertRefuses(ValueError, 'not a carried block', batch.v6_block, 'slot.v1')

    def test_block_arrays_are_fresh_read_only_copies(self):
        given = blocks(nonzero=True)
        batch = v6_data.V6Batch(v5_batch(), catalogue(), given)
        given['state.hail.v1'][:] = 0.25   # changing the caller's array changes nothing held
        first = batch.v6_block('state.hail.v1')
        self.assertIsNot(first, batch.v6_block('state.hail.v1'))
        with self.assertRaises(ValueError):
            first[0, 22, 0] = 1.0
        with self.assertRaises(ValueError):
            first.setflags(write=True)
        first.shape = (2 * 29,)
        first.dtype = np.int32
        again = batch.v6_block('state.hail.v1')
        self.assertEqual((again.dtype, again.shape), (np.dtype('float32'), (2, 29, 1)))
        self.assertEqual(float(again[0, 22, 0]), 0.125)

    def test_exactly_the_layouts_blocks(self):
        good = blocks()
        missing = dict(good)
        del missing['state.side_timers.v1']
        self.assertRefuses(ValueError, "missing ['state.side_timers.v1']", v6_data.V6Batch, v5_batch(), catalogue(),
                           missing)
        for key in ('slot.v1', 'rows.charge.v1', 'rows.universe.v1', 'not.a.block.v1'):
            self.assertRefuses(ValueError, f"undeclared ['{key}']", v6_data.V6Batch, v5_batch(), catalogue(),
                               dict(good, **{key: np.zeros((2, 29, 1), np.float32)}))
        self.assertRefuses(ValueError, 'block data is a mapping', v6_data.V6Batch, v5_batch(), catalogue(), 'blocks')
        self.assertRefuses(ValueError, 'each block key is a str and appears once', v6_data.V6Batch, v5_batch(),
                           catalogue(), [(k, v) for k, v in good.items()] + [('state.hail.v1', good['state.hail.v1'])])

    def test_element_type_shape_and_values_are_checked_not_converted(self):
        def with_block(key, value):
            return dict(blocks(), **{key: value})
        cases = [
            ('state.hail.v1', np.zeros((2, 29, 1), np.float64), 'block data is float32, not float64'),
            ('bag.overflow.v1', np.zeros((2, 29, 6), np.int32), 'block data is int64, not int32'),
            ('bag.overflow.v1', np.zeros((2, 29, 6), np.float32), 'block data is int64, not float32'),
            ('state.hail.v1', np.zeros((2, 29, 1), bool), 'block data is float32, not bool'),
            ('state.hail.v1', np.zeros((3, 29, 1), np.float32), 'block data shape (3, 29, 1) differs'),
            ('state.side_timers.v1', np.zeros((2, 29, 7), np.float32), 'block data shape (2, 29, 7) differs'),
            ('state.hail.v1', np.zeros((2, 29, 1), np.float32).tolist(), 'block data is a numpy array'),
        ]
        nan = np.zeros((2, 29, 1), np.float32)
        nan[0, 22, 0] = np.nan
        inf = np.zeros((2, 29, 8), np.float32)
        inf[1, 0, 3] = np.inf
        negative = np.zeros((2, 29, 6), np.int64)
        negative[0, 4, 0] = -1
        outside = np.zeros((2, 29, 1), np.float32)
        outside[0, 0, 0] = 0.5   # hail lives on token 22 only
        bag_outside = np.zeros((2, 29, 6), np.int64)
        bag_outside[1, 13, 2] = 4   # name columns live on the Pokemon tokens 1-12
        cases += [('state.hail.v1', nan, 'block values must be finite'),
                  ('state.side_timers.v1', inf, 'block values must be finite'),
                  ('bag.overflow.v1', negative, 'name columns are non-negative row ids'),
                  ('state.hail.v1', outside, 'block data outside its declared tokens'),
                  ('bag.overflow.v1', bag_outside, 'block data outside its declared tokens')]
        for key, value, message in cases:
            with self.subTest(key=key, message=message):
                self.assertRefuses(ValueError, message, v6_data.V6Batch, v5_batch(), catalogue(), with_block(key, value))
        self.assertIs(type(v6_data.V6Batch(v5_batch(), catalogue(), blocks(nonzero=True))), v6_data.V6Batch)   # control

    def test_base_declaration_and_schema(self):
        legacy = rows.base_batch(decisions())
        self.assertRefuses(ValueError, 'exactly one explicit v5 TrainingBatch', v6_data.V6Batch, legacy, catalogue(),
                           blocks())
        self.assertRefuses(ValueError, 'exactly one explicit v5 TrainingBatch', v6_data.V6Batch,
                           dict(v5_columns={}), catalogue(), blocks())
        self.assertRefuses(ValueError, 'a V6Declaration is required', v6_data.V6Batch, v5_batch(), v6.V0_CATALOGUE,
                           blocks())
        self.assertRefuses(ValueError, 'v6 batch schema required', v6_data.V6Batch, v5_batch(), catalogue(), blocks(),
                           'pokezero.training_batch.v5')
        restamped = v5_batch()
        object.__setattr__(restamped, 'v5_columns',
                           MappingProxyType(dict(restamped.v5_columns, schema=v6.TRAINING_CONTRACT_SCHEMA_V6)))
        self.assertRefuses(ValueError, 'v5 batch schema differs', v6_data.V6Batch, restamped, catalogue(), blocks())

    def test_not_a_training_batch_nor_a_mapping(self):
        batch = v6_batch()
        self.assertFalse(issubclass(v6_data.V6Batch, TrainingBatch))
        self.assertNotIsInstance(batch, Mapping)
        self.assertFalse(any(issubclass(v6_data.V6Batch, t) for t in (Mapping, tuple, list, dict)))
        public = [n for n in dir(batch) if not n.startswith('_')]
        self.assertTrue(public and all(n.startswith('v6_') for n in public), public)
        self.assertFalse(set(public) & {f.name for f in dataclasses.fields(TrainingBatch)})

    def assertSameBatch(self, got, want):
        self.assertIs(type(got), TrainingBatch)
        for field in dataclasses.fields(TrainingBatch):
            if field.name == 'v5_columns':
                continue
            a, b = getattr(got, field.name), getattr(want, field.name)
            if a is None or b is None:
                self.assertIs(a, b, field.name)
            elif field.name == 'step_metadata':
                self.assertEqual(v5_data._sha(a), v5_data._sha(b))
            else:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b), field.name)
        for name in (*v5_data.STATIC, *v5_data.META_ROWS):
            self.assertEqual(v5_data._sha(got.v5_columns[name]), v5_data._sha(want.v5_columns[name]), name)
        for name in v5_data.ARRAY_SHAPES:
            np.testing.assert_array_equal(got.v5_columns[name], want.v5_columns[name], name)

    def test_projection_identity(self):
        batch = v6_batch()
        self.assertTrue(batch.v6_all_zero)
        projected = v6_data.v6_batch_project_v5(batch)
        self.assertSameBatch(projected, v5_batch())
        self.assertIsNot(projected, batch.v6_base)   # a fresh batch, rebuilt from the owned bytes, at every access
        nonzero = v6_batch(nonzero=True)
        self.assertFalse(nonzero.v6_all_zero)
        self.assertRefuses(ValueError, 'non-zero block has no v5 projection', v6_data.v6_batch_project_v5, nonzero)
        self.assertRefuses(ValueError, 'a V6Batch is required', v6_data.v6_batch_project_v5, batch.v6_base)
        negative_zero = blocks()
        negative_zero['state.hail.v1'][0, 22, 0] = -0.0
        self.assertTrue(v6_data.V6Batch(v5_batch(), catalogue(), negative_zero).v6_all_zero)

    def test_an_isolated_nonzero_value_in_any_carried_block_blocks_projection(self):
        for entry in v6_data.store_layout(catalogue()):
            for row in (0, 1):
                given = blocks()
                given[entry.key][row, entry.tokens[-1], entry.shape[-1] - 1] = 1 if entry.dtype == 'int64' else 0.125
                batch = v6_data.V6Batch(v5_batch(), catalogue(), given)
                with self.subTest(block=entry.key, row=row):
                    self.assertFalse(batch.v6_all_zero)
                    self.assertRefuses(ValueError, 'non-zero block has no v5 projection', v6_data.v6_batch_project_v5,
                                       batch)

    def test_the_batch_owns_its_base(self):
        """Nothing the caller still holds can change a constructed batch: not its arrays, not nested address records."""
        plain = v5_batch()
        numeric = np.array(plain.numeric_features, np.float32)   # an array the caller keeps and can write
        base = dataclasses.replace(plain, numeric_features=numeric)
        self.assertIs(base.numeric_features, numeric)
        batch = v6_data.V6Batch(base, catalogue(), blocks(nonzero=True))
        numeric[0, 0, 0, 0] = 123.25
        self.assertEqual(float(np.asarray(base.numeric_features)[0, 0, 0, 0]), 123.25)   # the caller's batch changed
        base.v5_columns['addresses'][0]['frame'] = 823
        self.assertEqual(base.v5_columns['addresses'][0]['frame'], 823)
        held = batch.v6_base
        self.assertNotEqual(float(np.asarray(held.numeric_features)[0, 0, 0, 0]), 123.25)
        self.assertEqual(held.v5_columns['addresses'][0]['frame'], 9)
        self.assertSameBatch(v6_data.v6_batch_project_v5(v6_data.V6Batch(v5_batch(), catalogue(), blocks())),
                             v5_batch())
        with tempfile.TemporaryDirectory() as root:
            manifest = v6_data.write_v6_cache(Path(root) / 'store', batch)
            description = manifest['base_arrays']['numeric_features']
            stored = np.frombuffer((Path(root) / 'store' / 'base__numeric_features.bin').read_bytes(),
                                   np.dtype(description['dtype'])).reshape(description['shape'])
            self.assertNotEqual(float(stored[0, 0, 0, 0]), 123.25)
        held.v5_columns['addresses'][0]['frame'] = 777   # a returned batch is a fresh copy, too
        self.assertEqual(batch.v6_base.v5_columns['addresses'][0]['frame'], 9)
        returned = batch.v6_base
        for array in (np.asarray(returned.numeric_features), np.asarray(returned.v5_columns['hidden_set_targets'])):
            if array.flags.writeable:   # a returned array is a copy: writing it changes nothing held
                array[(0,) * array.ndim] = 999
        self.assertNotEqual(float(np.asarray(batch.v6_base.numeric_features)[0, 0, 0, 0]), 999.0)
        self.assertNotEqual(float(np.asarray(batch.v6_base.v5_columns['hidden_set_targets'])[0, 0, 0]), 999.0)
        with self.assertRaises(AttributeError):
            batch.v6_base = base

    def test_construction_validates_the_complete_owned_snapshot(self):
        """A caller-owned rewards array whose header is changed after the v5 batch was built: the v5 check alone passes,
        the full constructor run on the owned snapshot refuses, so construction refuses what access would."""
        plain = v5_batch()
        rewards = np.array(plain.rewards, np.float32)
        base = dataclasses.replace(plain, rewards=rewards)
        rewards.shape = (1, 2)
        v5_data.validate_batch(base)   # the v5-specific check does not see it
        self.assertRefuses(ValueError, 'rewards has shape (1, 2), not (2,)', v6_data.V6Batch, base, catalogue(), blocks())
        # A batch every schema row admits but the full constructor refuses (player ids against address owners).
        swapped = dataclasses.replace(v5_batch())
        object.__setattr__(swapped, 'player_ids', ('p2', 'p1'))
        self.assertRefuses(ValueError, 'v5 address owner differs', v6_data.V6Batch, swapped, catalogue(), blocks())

    def test_metadata_is_plain_json(self):
        plain = v5_batch()
        for bad, message in (({'x': np.int64(1)}, 'not int64'), ({'x': {1, 2}}, 'not set'), ({1: 'a'}, 'str keys'),
                             ({'x': float('nan')}, 'finite')):
            with self.subTest(message=message):
                base = dataclasses.replace(plain, step_metadata=(bad, plain.step_metadata[1]))
                with self.assertRaises((TypeError, ValueError)) as caught:
                    v6_data.V6Batch(base, catalogue(), blocks())
                self.assertIn(message, str(caught.exception))

    def test_a_declaration_swapped_in_after_construction_is_refused_at_the_next_boundary(self):
        batch = v6_batch()
        object.__setattr__(batch, '_declaration', extended())
        with tempfile.TemporaryDirectory() as root:
            self.assertRefuses(ValueError, "missing ['state.test_extra.v1']", v6_data.write_v6_cache,
                               Path(root) / 'store', batch)
            self.assertEqual(contract.listing(root), [])
        self.assertRefuses(ValueError, "missing ['state.test_extra.v1']", v6_data.v6_batch_project_v5, batch)


class FromObservationsTests(contract.RefusalAssertions, unittest.TestCase):
    def observations(self, made, *, data=None, declaration=None, values=None):
        declaration = catalogue() if declaration is None else declaration
        values = blocks(len(made), nonzero=True) if values is None else values
        out = []
        for i, decision in enumerate(made):
            given = data if data is not None else {k: v[i] for k, v in values.items()}
            out.append(v6.V6Observation(decision.observation, declaration, given))
        return out

    def observation_at(self, decision, *, address=None, category='b' * 64, vocabulary=None, legal=None, data=None):
        """A v6 observation like ``decision``'s, with one identity changed."""
        import test_v5_contract as v5_fixture
        from pokezero import v5_contract as c
        old = v5_fixture.v4()
        if legal is not None:
            old = dataclasses.replace(old, legal_action_mask=legal)
        posterior = c.PublicPosterior(v5_fixture.vocabulary() if vocabulary is None else vocabulary, 'blissey', 0b101,
                                      (0.2, 0.3, 0.5))
        v5 = c.append_belief_tokens(old, (posterior,) * 6, address=address or decision.labels.address,
                                    category_vocabulary_sha256=category)
        return v6.V6Observation(v5, catalogue(), {k: v[0] for k, v in blocks(1, nonzero=True).items()}
                                if data is None else data)

    def test_identity_refusals(self):
        from pokezero import v5_contract as c
        made = decisions()
        base = v5_data.attach_batch(rows.base_batch(made), made)
        good = self.observations(made)
        self.assertIs(type(v6_data.v6_batch_from_observations(base, [self.observation_at(made[0]), good[1]])),
                      v6_data.V6Batch)   # control
        moved = dataclasses.replace(made[0].labels.address, frame=99)
        cases = [
            ([self.observation_at(made[0], address=moved), good[1]], 'no observation for the row address (100, 9, 0)'),
            ([good[1], good[1]], 'two observations share the address (100, 10, 0)'),
            ([self.observation_at(made[0], category='c' * 64), good[1]], "row 0: the observation's category vocabulary"),
            ([self.observation_at(made[0], vocabulary=c.LabelVocabulary('f' * 64, ('surf', 'rest'),
                                                                        (('blissey', 3), ('swalot', 2)))), good[1]],
             "row 0: the observation's label vocabulary"),
            ([self.observation_at(made[0], legal=(True,) * 3 + (False,) * 6), good[1]],
             "row 0: the observation's legal-action mask"),
        ]
        for observations, message in cases:
            with self.subTest(message=message):
                self.assertRefuses(ValueError, message, v6_data.v6_batch_from_observations, base, observations)
        twin = [rows.row(0), rows.row(0)]
        twin_base = v5_data.attach_batch(rows.base_batch(twin), twin)
        self.assertRefuses(ValueError, 'two rows share an address', v6_data.v6_batch_from_observations, twin_base,
                           self.observations(twin))

    def test_the_legal_action_mask_is_a_bool_array(self):
        """The reviewer's mask: 2 in place of every True. Compared without truth-value conversion, it is refused."""
        made = decisions()
        base = v5_data.attach_batch(rows.base_batch(made), made)
        twos = dataclasses.replace(base, legal_action_mask=tuple(tuple(2 if x else 0 for x in row)
                                                                 for row in base.legal_action_mask))
        self.assertRefuses(ValueError, "the batch's legal-action mask is a bool array [rows, actions], not int64",
                           v6_data.v6_batch_from_observations, twos, self.observations(made))
        self.assertIs(type(v6_data.v6_batch_from_observations(base, self.observations(made))), v6_data.V6Batch)

    def test_a_categorical_only_input_difference_is_refused(self):
        made = decisions()
        base = v5_data.attach_batch(rows.base_batch(made), made)
        observation = made[0].observation
        categories = [list(row) for row in observation.categorical_ids]
        categories[0][0] += 1   # the field token: only the categorical input differs
        changed = dataclasses.replace(observation, categorical_ids=tuple(tuple(row) for row in categories))
        self.assertEqual(changed.numeric_features, observation.numeric_features)
        observations = self.observations(made)
        observations[0] = v6.V6Observation(changed, catalogue(), dict(observations[0].v6_block_data))
        self.assertRefuses(ValueError, "row 0: the v6 observation's v5 inputs differ", v6_data.v6_batch_from_observations,
                           base, observations)

    def test_identities_are_checked_on_every_row(self):
        from pokezero import v5_contract as c
        made = decisions()
        base = v5_data.attach_batch(rows.base_batch(made), made)
        good = self.observations(made)
        for observation, message in (
                (self.observation_at(made[1], category='c' * 64), "row 1: the observation's category vocabulary"),
                (self.observation_at(made[1], vocabulary=c.LabelVocabulary(
                    'f' * 64, ('surf', 'rest'), (('blissey', 3), ('swalot', 2)))),
                 "row 1: the observation's label vocabulary")):
            with self.subTest(message=message):
                self.assertRefuses(ValueError, message, v6_data.v6_batch_from_observations, base, [good[0], observation])

    def test_rows_from_v6_observations_join_by_address(self):
        made = decisions(3)
        base = v5_data.attach_batch(rows.base_batch(made), made)
        values = blocks(3, nonzero=True)   # different in every row
        observations = self.observations(made, values=values)
        for order in ((0, 1, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)):
            batch = v6_data.v6_batch_from_observations(base, [observations[i] for i in order])
            for key, value in values.items():
                self.assertEqual(batch.v6_block(key).tobytes(), value.tobytes(), (order, key))
        self.assertEqual(len({values['state.hail.v1'][r].tobytes() for r in range(3)}), 3)

    def test_refusals(self):
        made = decisions()
        base = v5_data.attach_batch(rows.base_batch(made), made)
        import test_v5_contract as v5_fixture
        from pokezero import v5_contract as c
        posterior = c.PublicPosterior(v5_fixture.vocabulary(), 'blissey', 0b101, (0.2, 0.3, 0.5))
        other = c.append_belief_tokens(v5_fixture.v4(offset=7), (posterior,) * 6,   # another battle state
                                       address=made[0].labels.address, category_vocabulary_sha256='b' * 64)
        self.assertFalse(np.array_equal(np.asarray(other.numeric_features, np.float32),
                                        np.asarray(made[0].observation.numeric_features, np.float32)))
        wrong = self.observations(made)
        wrong[0] = v6.V6Observation(other, catalogue(), dict(wrong[0].v6_block_data))
        self.assertRefuses(ValueError, "row 0: the v6 observation's v5 inputs differ", v6_data.v6_batch_from_observations,
                           base, wrong)
        partial = {k: v[0] for k, v in blocks(1).items() if k != 'state.stockpile.v1'}
        self.assertRefuses(ValueError, "carried blocks missing from the observation: ['state.stockpile.v1']",
                           v6_data.v6_batch_from_observations, base, self.observations(made, data=partial))
        mixed = self.observations(made)
        mixed[1] = v6.V6Observation(made[1].observation, extended(), {k: v[1] for k, v in blocks().items()})
        self.assertRefuses(ValueError, 'one declaration', v6_data.v6_batch_from_observations, base, mixed)
        self.assertRefuses(ValueError, 'one v6 observation per row', v6_data.v6_batch_from_observations, base,
                           self.observations(made)[:1])
        self.assertRefuses(ValueError, 'v6 observations required', v6_data.v6_batch_from_observations, base,
                           [d.observation for d in made])


class StoreTests(contract.RefusalAssertions, unittest.TestCase):
    def test_round_trip(self):
        batch = v6_batch(nonzero=True)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store'
            metadata = v6_data.write_v6_cache(path, batch)
            self.assertEqual(contract.listing(root), ['store'])
            names = contract.listing(path)
            self.assertIn('v6_metadata.json', names)
            self.assertNotIn('metadata.json', names)
            self.assertFalse([n for n in names if n.endswith('.npy')])   # raw files; dtype and shape live in the manifest
            self.assertEqual(list(path.rglob('metadata.json')), [])
            self.assertEqual(metadata['layout_sha256'], v6_data.layout_sha256(catalogue()))
            restored = read(path)
            self.assertIs(type(restored), v6_data.V6Batch)
            for key in batch.v6_keys:
                self.assertEqual(restored.v6_block(key).tobytes(), batch.v6_block(key).tobytes())
            for name in v5_data.INPUTS:
                np.testing.assert_array_equal(getattr(restored.v6_base, name), getattr(batch.v6_base, name))
            for name in v5_data.ARRAY_SHAPES:
                np.testing.assert_array_equal(restored.v6_base.v5_columns[name], batch.v6_base.v5_columns[name])
            for name in (*v5_data.STATIC, *v5_data.META_ROWS):
                self.assertEqual(v5_data._sha(restored.v6_base.v5_columns[name]),
                                 v5_data._sha(batch.v6_base.v5_columns[name]), name)

    def test_refused_or_failed_writes_leave_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store'
            self.assertRefuses(ValueError, 'a V6Batch is required', v6_data.write_v6_cache, path, v5_batch())
            self.assertEqual(contract.listing(root), [])
            real_write = v6_data._write_file

            def failing(file, data):
                if 'v6__' in str(file):
                    raise OSError('disk full (test)')
                return real_write(file, data)
            with mock.patch.object(v6_data, '_write_file', failing):
                self.assertRefuses(OSError, 'disk full (test)', v6_data.write_v6_cache, path, v6_batch())
            self.assertEqual(contract.listing(root), [])
            # An interrupted write (no cleanup ran, as if the process died) never leaves a partial store at the path.
            with mock.patch.object(v6_data, '_write_file', failing), mock.patch.object(v6_data.shutil, 'rmtree'):
                self.assertRefuses(OSError, 'disk full (test)', v6_data.write_v6_cache, path, v6_batch())
            self.assertFalse(path.exists())
            for left in Path(root).iterdir():
                self.assertTrue(left.name.startswith('.store.writing-'), left.name)
                self.assertRefuses(FileExistsError, v6_data.LEFTOVER, v6_data.write_v6_cache, path, v6_batch())
                v6_data.shutil.rmtree(left)
            self.assertEqual(contract.listing(root), [])
            leftover = Path(root) / '.store.writing-0123abcd'
            leftover.mkdir()
            (leftover / 'metadata.json').write_text('{}')   # an interrupted earlier write
            self.assertRefuses(FileExistsError, f'{v6_data.LEFTOVER}: {leftover}', v6_data.write_v6_cache, path,
                               v6_batch())
            self.assertTrue((leftover / 'metadata.json').exists())   # never deleted silently
            v6_data.shutil.rmtree(leftover)
            path.mkdir()
            (path / 'keep').write_text('x')
            self.assertRefuses(FileExistsError, str(path), v6_data.write_v6_cache, path, v6_batch())
            self.assertEqual(contract.listing(path), ['keep'])
            self.assertEqual(contract.listing(root), ['store'])

    def test_a_store_written_under_the_catalogue_before_the_duration_fills_is_refused(self):
        """A store written under the catalogue as it was before the duration fills (digest e472127b) is refused under
        the current catalogue, naming both digests; read under its own declaration it is accepted."""
        old = v6.V6Declaration(tuple(contract.before_duration_fills(b) for b in contract.CATALOGUE_BEFORE_DISABLED_MOVE))
        self.assertEqual(old.v6_digest, contract.CATALOGUE_BEFORE_DURATION_FILLS)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store'
            v6_data.write_v6_cache(path, v6_data.V6Batch(v5_batch(), old, blocks(declaration=old)))
            with self.assertRaises(ValueError) as caught:
                read(path, catalogue())
            self.assertIn(v6_data.OTHER_DECLARATION, str(caught.exception))
            self.assertIn(old.v6_digest, str(caught.exception))
            self.assertIn(catalogue().v6_digest, str(caught.exception))
            self.assertIs(type(read(path, old)), v6_data.V6Batch)   # control

    def test_read_refusals(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store'
            v6_data.write_v6_cache(path, v6_batch(nonzero=True))
            other = extended()
            self.assertRefuses(ValueError, v6_data.OTHER_DECLARATION, read, path, other)
            with self.assertRaises(ValueError) as caught:
                read(path, other)
            self.assertIn(catalogue().v6_digest, str(caught.exception))
            self.assertIn(other.v6_digest, str(caught.exception))
            self.assertRefuses(ValueError, 'a V6Declaration is required', v6_data.read_v6_cache, path, None,
                               category_vocabulary_sha256=VOCAB)
            meta = json.loads((path / 'v6_metadata.json').read_text())
            changed = dict(meta, example_count=3)
            (path / 'v6_metadata.json').write_text(json.dumps(changed))
            self.assertRefuses(ValueError, 'v6 store schema or metadata changed', read, path)
            (path / 'v6_metadata.json').write_text(json.dumps(meta))
            block = path / 'v6__state.hail.v1.bin'
            original = block.read_bytes()
            block.write_bytes(original[:-4] + b'\x00\x00\x80\x3f')
            self.assertRefuses(ValueError, 'v6 store bytes changed: v6__state.hail.v1.bin', read, path)
            block.write_bytes(original)
            v5_array = path / 'v5__hidden_set_targets.bin'
            with v5_array.open('ab') as stream:
                stream.write(b'changed')
            self.assertRefuses(ValueError, 'v6 store bytes changed: v5__hidden_set_targets.bin', read, path)

    def store(self, root, batch=None):
        path = Path(root) / 'store'
        v6_data.write_v6_cache(path, v6_batch(nonzero=True) if batch is None else batch)
        return path, json.loads((path / 'v6_metadata.json').read_text())

    def test_reader_refuses_a_float64_hail_value_instead_of_converting_it(self):
        """A self-consistent store whose hail block is float64 1e-80 (which a cast to float32 would turn into 0, and so
        into a projectable all-zero batch) is refused before any conversion."""
        with tempfile.TemporaryDirectory() as root:
            path, metadata = self.store(root, v6_batch())
            hail = np.zeros((2, 29, 1), np.float64)
            hail[0, 22, 0] = 1e-80
            self.assertEqual(np.float32(hail[0, 22, 0]), 0.0)   # what a cast would do
            file = path / 'v6__state.hail.v1.bin'
            file.write_bytes(hail.tobytes())
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            declared_f8 = json.loads(json.dumps(metadata))
            declared_f8['blocks']['v6__state.hail.v1'].update(dtype='<f8', sha256=digest)
            reseal(path, declared_f8)
            self.assertRefuses(ValueError, "v6 store block state.hail.v1 is declared '<f8', not one of ['<f4']", read, path)
            declared_f4 = json.loads(json.dumps(metadata))
            declared_f4['blocks']['v6__state.hail.v1'].update(sha256=digest)
            reseal(path, declared_f4)   # the manifest says <f4, the file holds <f8 bytes
            self.assertRefuses(ValueError, 'v6 store file v6__state.hail.v1.bin holds 464 bytes, not 232', read, path)

    def test_reader_validates_the_batch_schema(self):
        with tempfile.TemporaryDirectory() as root:
            path, metadata = self.store(root)
            reseal(path, dict(metadata, batch_schema='pokezero.training_batch.v5'))
            self.assertRefuses(ValueError, "v6 store batch schema differs: 'pokezero.training_batch.v5'", read, path)

    def test_reader_compares_the_layout_as_canonical_bytes(self):
        """A bool where the layout has an int (equal under Python equality: True == 1) is refused."""
        with tempfile.TemporaryDirectory() as root:
            path, metadata = self.store(root)
            changed = json.loads(json.dumps(metadata))
            entry = changed['layout']['carried'][0]
            self.assertEqual(entry[4], [29, 1])
            entry[4] = [29, True]
            self.assertEqual(changed['layout'], metadata['layout'])   # Python equality cannot tell them apart
            reseal(path, changed)
            self.assertRefuses(ValueError, "v6 store layout differs from the declaration's", read, path)
            changed = json.loads(json.dumps(metadata))
            changed['blocks']['v6__state.hail.v1']['shape'] = [2, 29, True]
            reseal(path, changed)
            self.assertRefuses(ValueError, 'v6 store block state.hail.v1 shape is an int of at least 0, not True', read,
                               path)

    def test_reader_refuses_an_undeclared_file(self):
        with tempfile.TemporaryDirectory() as root:
            path, metadata = self.store(root)
            extra = path / 'v6__state.extra.v1.bin'
            extra.write_bytes(np.zeros((2, 29, 1), np.float32).tobytes())
            self.assertRefuses(ValueError, "undeclared ['v6__state.extra.v1.bin']", read, path)
            extra.unlink()
            (path / 'metadata.json').write_text('{}')
            self.assertRefuses(ValueError, "undeclared ['metadata.json']", read, path)
            (path / 'metadata.json').unlink()
            (path / 'v6__bag.overflow.v1.bin').unlink()
            self.assertRefuses(ValueError, "missing ['v6__bag.overflow.v1.bin']", read, path)

    def changed_store(self, root, change, batch=None):
        """A self-consistent store (digest recomputed) whose manifest ``change`` edits in place."""
        path, metadata = self.store(root, batch)
        changed = json.loads(json.dumps(metadata))
        change(changed)
        reseal(path, changed)
        return path

    def test_reader_refuses_a_shadowing_vocabulary_field(self):
        """The reviewer's store: outer and static metadata name vocabulary B, row metadata names C. One namespace and
        exact partitions refuse it; it is never read back as a batch bound to C."""
        other = 'c' * 64
        for partition in ('v5_rows', 'base_json', 'v5_arrays', 'base_arrays'):
            with self.subTest(partition=partition), tempfile.TemporaryDirectory() as root:
                path = self.changed_store(root, lambda m: m[partition].update(category_vocabulary_sha256=other))
                self.assertRefuses(ValueError, f"v6 store {partition} fields differ: undeclared "
                                               f"['category_vocabulary_sha256']", read, path)
        with tempfile.TemporaryDirectory() as root:   # a store consistently under C, asked for under B
            def relabel(m):
                m['category_vocabulary_sha256'] = other
                m['v5_static']['category_vocabulary_sha256'] = other
            path = self.changed_store(root, relabel)
            self.assertRefuses(ValueError, f'{v6_data.OTHER_VOCABULARY}: store {other}, given {VOCAB}', read, path)

    def test_reader_checks_the_reconstructed_batch(self):
        """Even if the reconstruction itself bound the batch to another vocabulary, the result is refused."""
        with tempfile.TemporaryDirectory() as root:
            path, _ = self.store(root)
            real = v6_data._columns

            def shadowed(snapshot):
                return MappingProxyType(dict(real(snapshot), category_vocabulary_sha256='c' * 64))
            with mock.patch.object(v6_data, '_columns', shadowed):
                self.assertRefuses(ValueError, f"{v6_data.OTHER_VOCABULARY}: the reconstructed batch is bound to "
                                               f"{'c' * 64}, not {VOCAB}", read, path)
            self.assertIs(type(read(path)), v6_data.V6Batch)   # control

    def test_reader_refuses_a_store_that_is_not_its_batchs_canonical_form(self):
        with tempfile.TemporaryDirectory() as root:
            path, _ = self.store(root)
            real = v6_data._canonical_form

            def drifted(batch, rows):   # the batch built from the store re-serialises differently from what was read
                return [(name, record + b' ' if type(record) is bytes else record) for name, record in real(batch, rows)]
            with mock.patch.object(v6_data, '_canonical_form', drifted):
                self.assertRefuses(ValueError, v6_data.NOT_CANONICAL, read, path)
            self.assertIs(type(read(path)), v6_data.V6Batch)   # control

    def test_reader_refuses_a_file_listed_under_another_partition(self):
        """An undeclared file listed in a partition (the reviewer's nested-manifest case) is refused as a field."""
        cases = (('v5_arrays', 'v5__extra.bin', 'extra'), ('blocks', 'v6__state.extra.v1.bin', 'v6__state.extra.v1'),
                 ('base_arrays', 'base__extra.bin', 'extra'))
        for partition, file, field in cases:
            with self.subTest(partition=partition), tempfile.TemporaryDirectory() as root:
                data = np.zeros((2, 29, 1), np.float32).tobytes()

                def listed(m):
                    m[partition][field] = dict(dtype='<f4', shape=[2, 29, 1], sha256=hashlib.sha256(data).hexdigest())
                path = self.changed_store(root, listed)
                (path / file).write_bytes(data)
                self.assertRefuses(ValueError, f"v6 store {partition} fields differ: undeclared ['{field}']", read, path)

    def test_one_file_is_owned_by_one_field(self):
        """The hail file listed again as a v5 array, or a base field naming a v5 file, is refused; file names are
        derived from (partition, field), and two fields deriving one name is refused before any file is read."""
        with tempfile.TemporaryDirectory() as root:
            def twice(m):
                m['v5_arrays']['state.hail.v1'] = dict(m['blocks']['v6__state.hail.v1'])
            path = self.changed_store(root, twice)
            self.assertRefuses(ValueError, "v6 store v5_arrays fields differ: undeclared ['state.hail.v1']", read, path)
        with tempfile.TemporaryDirectory() as root:
            path, _ = self.store(root)
            real = v6_data._file_name
            collide = lambda partition, name: real('v5_arrays', 'hidden_set_targets') if name == 'rewards' else real(
                partition, name)
            with mock.patch.object(v6_data, '_file_name', collide):
                self.assertRefuses(ValueError, v6_data.OWNED_TWICE, read, path)

    def test_reader_refuses_a_field_in_the_wrong_partition(self):
        with tempfile.TemporaryDirectory() as root:
            def moved(m):
                m['v5_static']['addresses'] = m['v5_rows'].pop('addresses')
            path = self.changed_store(root, moved)
            self.assertRefuses(ValueError, "v6 store v5_static fields differ: undeclared ['addresses']", read, path)
        with tempfile.TemporaryDirectory() as root:
            def required_as_none(m):
                del m['base_arrays']['rewards']
                m['base_none'] = sorted(m['base_none'] + ['rewards'], key=v6_data.BASE_FIELDS.index)
            path = self.changed_store(root, required_as_none)
            self.assertRefuses(ValueError, 'base_none lists optional base fields', read, path)

    def test_reader_refuses_a_bool_for_a_dimension_of_one(self):
        with tempfile.TemporaryDirectory() as root:
            def bool_dimension(m):
                shape = m['v5_arrays']['privileged_categorical_ids']['shape']
                self.assertEqual(shape, [2, 1, 29, 41])
                shape[1] = True
            path = self.changed_store(root, bool_dimension)
            self.assertRefuses(ValueError, 'v6 store v5_arrays privileged_categorical_ids shape is an int of at least 0, '
                                           'not True', read, path)

    def test_reader_refuses_a_bool_for_a_row_count_of_one(self):
        with tempfile.TemporaryDirectory() as root:
            one = v6_data.V6Batch(v5_batch(1), catalogue(), blocks(1, nonzero=True))
            path = self.changed_store(root, lambda m: m.update(example_count=True), one)
            self.assertRefuses(ValueError, 'the v6 store row count is an int of at least 1, not True', read, path)
            path2 = Path(root) / 'control'
            v6_data.write_v6_cache(path2, one)
            self.assertEqual(read(path2).v6_rows, 1)   # control

    def test_reader_refuses_a_repeated_manifest_field(self):
        with tempfile.TemporaryDirectory() as root:
            path, metadata = self.store(root)
            text = (path / 'v6_metadata.json').read_text()
            (path / 'v6_metadata.json').write_text('{"example_count":2,' + text.lstrip()[1:])
            self.assertRefuses(ValueError, "v6 store manifest repeats the field 'example_count'", read, path)

    def test_no_metadata_json_is_ever_written(self):
        """Not in the store, and not in the temporary sibling at any moment of the write (the v5 writer is not used)."""
        seen = []
        real = v6_data._write_file

        def recording(file, data):
            real(file, data)
            seen.append(sorted(p.name for p in Path(file).parent.iterdir()))
        with tempfile.TemporaryDirectory() as root, mock.patch.object(v6_data, '_write_file', recording), \
                mock.patch.object(v5_data, 'write_cache', side_effect=AssertionError('the v5 writer is not used')), \
                mock.patch.object(v5_data, 'VerifiedCache', side_effect=AssertionError('the v5 reader is not used')):
            v6_data.write_v6_cache(Path(root) / 'store', v6_batch(nonzero=True))
            read(Path(root) / 'store')
        self.assertTrue(seen)
        self.assertFalse([names for names in seen if 'metadata.json' in names])

    def test_leftover_detection_matches_the_literal_prefix(self):
        """A destination named ``store[3]``: its own interrupted sibling is found; ``.store3.writing-*``, which a glob
        built from the name would match, is not."""
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store[3]'
            look_alike = Path(root) / '.store3.writing-0123'
            look_alike.mkdir()
            self.assertEqual(v6_data.leftover_siblings(path), [])
            leftover = Path(root) / '.store[3].writing-1234'
            leftover.mkdir()
            self.assertEqual(v6_data.leftover_siblings(path), ['.store[3].writing-1234'])
            self.assertRefuses(FileExistsError, f'{v6_data.LEFTOVER}: {leftover}', v6_data.write_v6_cache, path,
                               v6_batch())
            self.assertTrue(leftover.exists())
            leftover.rmdir()
            v6_data.write_v6_cache(path, v6_batch())   # the look-alike does not block
            self.assertIs(type(read(path)), v6_data.V6Batch)

    def test_the_writer_readmits_every_record(self):
        """The writer runs every snapshot record through the one validator before writing: a record changed by
        surgery (a legal mask declared int8) is refused and nothing is left at the path."""
        batch = v6_batch()
        snapshot = batch._base.snapshot
        records = tuple((name, ('|i1', record[1], record[2]) if name == 'legal_action_mask' else record)
                        for name, record in snapshot.base_arrays)
        object.__setattr__(batch, '_base', v6_data._ValidatedSnapshot(v6_data._VALIDATED,
                                                                      snapshot._replace(base_arrays=records)))
        with tempfile.TemporaryDirectory() as root:
            self.assertRefuses(TypeError, 'legal_action_mask is |i1', v6_data.write_v6_cache, Path(root) / 'store',
                               batch)
            self.assertEqual(contract.listing(root), [])

    def test_reader_uses_the_bytes_it_checked(self):
        """Each store file is read once; every array is built from those bytes (never re-opened from the store)."""
        with tempfile.TemporaryDirectory() as root:
            path, metadata = self.store(root)
            opened, loads = [], []
            real_open, real_load = Path.open, np.load
            root_resolved = path.resolve()

            def recording_open(self_path, *args, **kwargs):
                resolved = Path(self_path).resolve()
                if root_resolved in resolved.parents:
                    opened.append(str(resolved))
                return real_open(self_path, *args, **kwargs)

            def recording_load(source, *args, **kwargs):
                if isinstance(source, (str, os.PathLike)):
                    loads.append(str(Path(source).resolve()))
                return real_load(source, *args, **kwargs)
            with mock.patch.object(Path, 'open', recording_open), mock.patch.object(np, 'load', recording_load):
                batch = read(path)
            stored = sorted(str(p.resolve()) for p in path.iterdir())
            self.assertEqual(sorted(opened), stored)   # every store file opened exactly once, through any path
            self.assertFalse([l for l in loads if root_resolved in Path(l).parents])   # no array loaded from the store
            before = batch.v6_block('state.hail.v1').tobytes(), np.asarray(batch.v6_base.numeric_features).tobytes()
            (path / 'v6__state.hail.v1.bin').write_bytes(np.full((2, 29, 1), 0.5, np.float32).tobytes())   # change after
            numeric = metadata['base_arrays']['numeric_features']
            (path / 'base__numeric_features.bin').write_bytes(
                np.full(numeric['shape'], 52.0, np.dtype(numeric['dtype'])).tobytes())
            after = batch.v6_block('state.hail.v1').tobytes(), np.asarray(batch.v6_base.numeric_features).tobytes()
            self.assertEqual(before, after)   # the returned batch owns its bytes
            self.assertRefuses(ValueError, 'v6 store bytes changed', read, path)   # a fresh read sees the change

    def test_name_ids_are_bound_to_the_category_vocabulary(self):
        """A store written under one category vocabulary is refused under another, even with identical shapes and
        integers."""
        with tempfile.TemporaryDirectory() as root:
            batch = v6_batch(nonzero=True)
            self.assertEqual(batch.v6_category_vocabulary_sha256, VOCAB)
            self.assertNotEqual(int(batch.v6_block('bag.overflow.v1').max()), 0)
            path, metadata = self.store(root, batch)
            self.assertEqual(metadata['category_vocabulary_sha256'], VOCAB)
            other = 'c' * 64
            opened, real_read = [], Path.read_bytes
            with mock.patch.object(Path, 'read_bytes', lambda q: opened.append(q.name) or real_read(q)):
                with self.assertRaises(ValueError) as caught:
                    read(path, vocabulary=other)
            self.assertIn(f'{v6_data.OTHER_VOCABULARY}: store {VOCAB}, given {other}', str(caught.exception))
            self.assertEqual(opened, ['v6_metadata.json'])   # refused from the manifest, before any array is read
            relabelled = dict(metadata, category_vocabulary_sha256=other)
            reseal(path, relabelled)   # the v6 metadata relabelled, the v5 part still says VOCAB
            self.assertRefuses(ValueError, 'the v5 part was written under another vocabulary', read, path,
                               vocabulary=other)
            reseal(path, metadata)
            self.assertIs(type(read(path)), v6_data.V6Batch)   # control

    def test_no_v5_or_v2_reader_can_open_a_v6_store(self):
        """Every v5 (and v2) cache reader enters through ``<dir>/metadata.json``; a v6 store has none."""
        with tempfile.TemporaryDirectory() as root:
            store, plain = Path(root) / 'store', Path(root) / 'v5'
            v6_data.write_v6_cache(store, v6_batch())
            v5_data.write_cache(plain, v5_batch())
            missing = str(store / 'metadata.json')
            self.assertIs(type(v5_data.VerifiedCache(plain)._batch), TrainingBatch)   # controls
            self.assertEqual(len(list(v5_data.iter_cache_batches(plain, batch_size=1))), 2)
            self.assertEqual(v5_training._cache_manifest([plain], 1)[0]['examples'], 2)
            self.assertRefuses(FileNotFoundError, missing, v5_data.VerifiedCache, store)
            self.assertRefuses(FileNotFoundError, missing, lambda: list(v5_data.iter_cache_batches(store, batch_size=1)))
            self.assertRefuses(FileNotFoundError, missing, v5_training._cache_manifest, [store], 1)
            self.assertRefuses(ValueError, 'not a training cache directory',
                               lambda: list(dataset.iter_training_cache_batches(store, batch_size=1)))
            from gpu_engine import v5_device_spool as spool
            self.assertRefuses(ValueError, 'ordinary game cache metadata changed', spool.merge_game_parts,
                               Path(root) / 'out-control', [(0, plain, '0' * 64)], [100])
            self.assertRefuses(FileNotFoundError, missing, spool.merge_game_parts, Path(root) / 'out',
                               [(0, store, '0' * 64)], [100])

    @unittest.skipUnless(HAS_TORCH, 'requires Torch')
    def test_the_row_store_reader_cannot_open_a_v6_store(self):
        import test_v5_training as fixture
        from pokezero import v2_trainer
        model, loss, _ = fixture.configurations()
        with tempfile.TemporaryDirectory() as root:
            store, plain = Path(root) / 'store', Path(root) / 'v5'
            v6_data.write_v6_cache(store, v6_batch())
            v5_data.write_cache(plain, fixture.batch())
            self.assertIsNotNone(v2_trainer.load_cache_store([plain], model, loss, device='cpu'))   # control
            self.assertRefuses(FileNotFoundError, str(store / 'metadata.json'), v2_trainer.load_cache_store, [store],
                               model, loss, device='cpu')


# ---- The committed field schema, made mechanical --------------------------------------------------------------------
# Every inadmissible dtype family and a wrong-rank shape, for every array field of the schema, refused at construction
# and at read; every JSON field's wrong container refused at both. Generated from the table, so a field added later is
# covered by its schema row.
CANDIDATE_DTYPES = ('|b1', '|i1', '|u1', '<i2', '<i4', '<i8', '<u4', '<u8', '<f2', '<f4', '<f8', '>i4', '>f8', '<c8')


def with_field(base, field, value):
    """A copy of the v5 batch ``base`` whose ``field`` holds ``value`` (no TrainingBatch check runs)."""
    changed = dataclasses.replace(base)
    if field.partition == 'base':
        object.__setattr__(changed, field.name, value)
    else:
        object.__setattr__(changed, 'v5_columns', MappingProxyType(dict(changed.v5_columns, **{field.name: value})))
    return changed


def array_cases(field, rows=2):
    """(label, dtype, shape) of every inadmissible array for ``field``: each other dtype, and a wrong rank."""
    shape = tuple(rows if part == v6_data.B else part for part in field.shape)
    allowed = v6_data.ARRAY_DTYPES[field.kind]
    cases = [(f'dtype {d}', d, shape) for d in CANDIDATE_DTYPES if d not in allowed]
    cases.append(('rank + 1', allowed[0], (*shape, 1)))
    if len(shape) > 1:
        cases.append(('rank - 1', allowed[0], shape[:-1]))
    return cases


# Exact counts of the generated cases, written out here (from the table as committed): 42 array fields crossed with every
# inadmissible candidate dtype and a wrong rank; 24 foreign scalars crossed with every tuple-backed field kind. A row
# added to or removed from the schema changes these, visibly.
GENERATED_ARRAY_CASES = 580
GENERATED_ARRAY_CASES_AT_READ = 580
GENERATED_FOREIGN_SCALAR_CASES = 1279


JSON_BAD = {'str': (5, None, ['x']), 'record': ('x', [1], 3), 'str_rows': ('xx', ['a'], [1, 2], ['a', None]),
            'opt_str_rows': ('xx', ['a'], [1, None]), 'records': ('xx', [{}], [1, 2], [{}, 'x']),
            'opt_records': ('xx', [None], [1, None])}
ARRAY_FIELDS = tuple(f for f in v6_data.FIELD_SCHEMA if f.kind in v6_data.ARRAY_DTYPES)
JSON_FIELDS = tuple(f for f in v6_data.FIELD_SCHEMA if f.kind in v6_data.JSON_KINDS)
STORE_PARTITION = {('base', True): 'base_arrays', ('base', False): 'base_json', ('v5_arrays', True): 'v5_arrays',
                   ('v5_static', False): 'v5_static', ('v5_rows', False): 'v5_rows'}


class SchemaTests(contract.RefusalAssertions, unittest.TestCase):
    def test_the_schema_covers_exactly_the_batch_and_v5_contract_fields(self):
        names = [f.name for f in v6_data.FIELD_SCHEMA]
        self.assertEqual(len(names), len(set(names)))
        base = [f.name for f in v6_data.FIELD_SCHEMA if f.partition == 'base']
        self.assertEqual(base, [f.name for f in dataclasses.fields(TrainingBatch) if f.name != 'v5_columns'])
        by = lambda part: tuple(f.name for f in v6_data.FIELD_SCHEMA if f.partition == part)
        self.assertEqual(by('v5_static'), tuple(v5_data.STATIC))
        self.assertEqual(by('v5_rows'), tuple(v5_data.META_ROWS))
        self.assertEqual(by('v5_arrays'), tuple(v5_data.ARRAY_SHAPES))
        for field in v6_data.FIELD_SCHEMA:
            with self.subTest(field=field.name):
                self.assertIn(field.kind, (*v6_data.ARRAY_DTYPES, *v6_data.JSON_KINDS, 'none'))
                if field.kind in v6_data.ARRAY_DTYPES:
                    self.assertEqual(field.shape[0], v6_data.B)
                else:
                    self.assertEqual(field.shape, ())
                if field.partition == 'v5_arrays':
                    self.assertEqual(field.shape, (v6_data.B, *v5_data.ARRAY_SHAPES[field.name]))
        optional = {f.name for f in dataclasses.fields(TrainingBatch) if f.default is None and f.name != 'v5_columns'}
        self.assertEqual({f.name for f in v6_data.FIELD_SCHEMA if f.partition == 'base' and (f.optional or f.kind == 'none')},
                         optional)

    def test_a_field_without_a_schema_row_refuses(self):
        with mock.patch.object(v6_data, 'BASE_FIELDS', v6_data.BASE_FIELDS[:-1]):
            self.assertRefuses(ValueError, 'TrainingBatch fields without a schema row', v6_data.V6Batch, v5_batch(),
                               catalogue(), blocks())
        extra = v5_batch()
        object.__setattr__(extra, 'v5_columns', MappingProxyType(dict(extra.v5_columns, new_column=(1, 2))))
        self.assertRefuses(ValueError, 'exact explicit v5 sidecar columns', v6_data.V6Batch, extra, catalogue(), blocks())

    def test_every_inadmissible_array_is_refused_at_construction(self):
        base, count = v5_batch(), 0
        for field in ARRAY_FIELDS:
            for label, dtype, shape in array_cases(field):
                with self.subTest(field=field.name, case=label):
                    self.assertRefuses((TypeError, ValueError), field.name, v6_data.V6Batch,
                                       with_field(base, field, np.zeros(shape, np.dtype(dtype))), catalogue(), blocks())
                    count += 1
        self.assertEqual(count, GENERATED_ARRAY_CASES)

    def test_every_inadmissible_json_value_is_refused_at_construction(self):
        base = v5_batch()
        for field in JSON_FIELDS:
            for bad in JSON_BAD[field.kind]:
                with self.subTest(field=field.name, bad=repr(bad)):
                    with self.assertRaises(Exception) as caught:
                        v6_data.V6Batch(with_field(base, field, bad), catalogue(), blocks())
                    self.assertIsInstance(caught.exception, (TypeError, ValueError))
                    self.assertIn(v6_data.FIELD_REFUSAL, str(caught.exception))
                    self.assertIn(field.name, str(caught.exception))

    def test_required_fields_are_present_and_none_fields_none(self):
        base = v5_batch()
        for field in v6_data.FIELD_SCHEMA:
            if field.partition != 'base':
                continue
            with self.subTest(field=field.name):
                if field.kind == 'none':
                    self.assertRefuses(ValueError, f'{field.name} must be None', v6_data.V6Batch,
                                       with_field(base, field, np.zeros(2, np.int64)), catalogue(), blocks())
                elif not field.optional:
                    self.assertRefuses(ValueError, f'{field.name} is required', v6_data.V6Batch,
                                       with_field(base, field, None), catalogue(), blocks())

    def test_integers_are_never_converted_through_float(self):
        base = v5_batch()
        seeds = SCHEMA('base', 'seeds')
        self.assertRefuses(ValueError, 'seeds holds an integer outside int64', v6_data.V6Batch,
                           with_field(base, seeds, (2 ** 63 + 5, 11)), catalogue(), blocks())
        big = (2 ** 63 - 1, -2 ** 63)   # the int64 extremes are kept exactly (a refusal here fails by assertion)
        kept = built(self, v6_data.V6Batch, with_field(base, seeds, big), catalogue(), blocks())
        self.assertEqual([int(x) for x in kept.v6_base.seeds], list(big))
        rewards = SCHEMA('base', 'rewards')
        self.assertRefuses(ValueError, 'rewards cannot be stored as <f8 without changing a value', v6_data.V6Batch,
                           with_field(base, rewards, (2 ** 53 + 1, 0.5)), catalogue(), blocks())
        for field, bad, shown in ((seeds, (True, 11), 'bool'), (seeds, (1.0, 11), 'float'),
                                  (rewards, (True, 0.5), 'bool'), (SCHEMA('base', 'legal_action_mask'),
                                                                   ((1,) * 9, (True,) * 9), 'int')):
            with self.subTest(field=field.name, shown=shown):
                self.assertRefuses(TypeError, f'holds a {shown} in a {field.kind} field', v6_data.V6Batch,
                                   with_field(base, field, bad), catalogue(), blocks())

    def test_strings_are_kept_exactly_as_unicode_scalar_values(self):
        base = v5_batch()
        ids = SCHEMA('base', 'battle_ids')
        kept = v6_data.V6Batch(with_field(base, ids, ('foo\x00', 'foo')), catalogue(), blocks())
        self.assertEqual(list(kept.v6_base.battle_ids), ['foo\x00', 'foo'])
        with tempfile.TemporaryDirectory() as root:
            v6_data.write_v6_cache(Path(root) / 'store', kept)
            self.assertEqual(list(read(Path(root) / 'store').v6_base.battle_ids), ['foo\x00', 'foo'])
        self.assertRefuses(ValueError, 'surrogate code point', v6_data.V6Batch,
                           with_field(base, ids, ('foo\ud800', 'foo')), catalogue(), blocks())
        metadata = SCHEMA('base', 'step_metadata')
        twins = ({'\U0001F600': 1, '\ud83d\ude00': 2}, dict(base.step_metadata[1]))   # one key after escaping
        self.assertRefuses(ValueError, 'surrogate code point', v6_data.V6Batch, with_field(base, metadata, twins),
                           catalogue(), blocks())
        astral = ({'\U0001F600': 1, 'x': 'caf\u00e9'}, dict(base.step_metadata[1]))   # ordinary Unicode is kept
        self.assertEqual(v6_data.V6Batch(with_field(base, metadata, astral), catalogue(), blocks()).v6_base.step_metadata[0],
                         {'\U0001F600': 1, 'x': 'caf\u00e9'})

    def test_the_device_rollout_form_is_admitted(self):
        """gpu_engine/v5_device_rollout.py supplies seeds as a tuple of Python ints, battle ids as a tuple of str, and
        float32 / int32 / bool arrays; a numpy str is a str."""
        base = v5_batch()
        device = dataclasses.replace(base, categorical_ids=np.asarray(base.categorical_ids, np.int32),
                                     numeric_features=np.asarray(base.numeric_features, np.float32),
                                     legal_action_mask=np.asarray(base.legal_action_mask, bool),
                                     action_indices=np.asarray(base.action_indices, np.int32),
                                     rewards=np.asarray(base.rewards, np.float32),
                                     seeds=tuple(int(x) for x in base.seeds),
                                     battle_ids=tuple(np.str_(x) for x in base.battle_ids))
        batch = v6_data.V6Batch(device, catalogue(), blocks())
        self.assertEqual(np.asarray(batch.v6_base.categorical_ids).dtype, np.int32)
        self.assertEqual(list(batch.v6_base.battle_ids), list(base.battle_ids))

    def test_construction_and_reading_use_the_same_shape_rules(self):
        """The reviewer's nine-dimensional rewards: refused at construction, so nothing constructs that cannot be
        read back."""
        rewards = SCHEMA('base', 'rewards')
        self.assertRefuses(ValueError, 'rewards has shape (2, 1, 1, 1, 1, 1, 1, 1, 1), not (2,)', v6_data.V6Batch,
                           with_field(v5_batch(), rewards, np.zeros((2, 1, 1, 1, 1, 1, 1, 1, 1), np.float32)),
                           catalogue(), blocks())


def SCHEMA(partition, name):
    return v6_data.SCHEMA[partition, name]


def built(case, call, *args, **kwargs):
    """The value of a call that must succeed; any exception fails the test by assertion, not as an error."""
    try:
        return call(*args, **kwargs)
    except Exception as error:   # noqa: BLE001  (reported, never swallowed)
        case.fail(f'{getattr(call, "__name__", call)} raised {error!r}')


class _Sid(enum.Enum):
    name1 = 'name1'


class _StrSid(str, enum.Enum):
    name1 = 'name1'


class _Count(enum.IntEnum):
    one = 1


class _MyInt(int):
    pass


class _MyStr(str):
    pass


# Foreign scalars: none of them is an admitted type for any kind it is tried in (bool is tried only outside bool fields).
FOREIGN_SCALARS = (
    ('longdouble 1.0000000000000000009', np.longdouble('1.0000000000000000009')),
    ('longdouble 1e-400', np.longdouble('1e-400')), ('longdouble 1e400', np.longdouble('1e400')),
    ('float16', np.float16(1)), ('timedelta64', np.timedelta64(5, 'ns')), ('datetime64', np.datetime64(1, 'ns')),
    ('str Enum', _StrSid.name1), ('Enum', _Sid.name1), ('IntEnum', _Count.one), ('int subclass', _MyInt(1)),
    ('str subclass', _MyStr('a')), ('bool', True), ('numpy bool', np.bool_(True)), ('Decimal', decimal.Decimal('1')),
    ('Fraction', fractions.Fraction(1, 2)), ('complex', 1 + 0j), ('numpy complex', np.complex64(1)),
    ('bytes', b'x'), ('numpy bytes', np.bytes_(b'x')), ('int8', np.int8(1)), ('int16', np.int16(1)),
    ('uint32', np.uint32(1)), ('uint64', np.uint64(1)), ('None', None))
# The admitted scalar types, written out here by hand (not derived from the production table).
ADMITTED_SCALARS = {
    'bool': {bool, np.bool_},
    'int': {int, np.int32, np.int64},
    'float': {int, float, np.int32, np.int64, np.float32, np.float64},
    'real': {int, float, np.int32, np.int64, np.float32, np.float64},
    'str': {str, np.str_},
}
ADMITTED_DTYPES = {'bool': ('|b1',), 'int': ('<i4', '<i8'), 'float': ('<f4', '<f8'), 'real': ('<f4', '<f8')}
STR_ROW_FIELDS = tuple(f for f in v6_data.FIELD_SCHEMA if f.kind in ('str_rows', 'opt_str_rows'))


def tuple_value(field, first, rows=2):
    """A tuple-backed value for ``field`` whose first element is ``first`` and every other an admitted zero."""
    shape = tuple(rows if part == v6_data.B else part for part in field.shape)
    nested = np.zeros(shape, np.dtype(v6_data.TUPLE_DTYPE[field.kind])).tolist()
    holder = nested
    while type(holder[0]) is list:
        holder = holder[0]
    holder[0] = first
    def frozen(value):
        return tuple(frozen(v) for v in value) if type(value) is list else value
    return frozen(nested)


class FastPathTests(contract.RefusalAssertions, unittest.TestCase):
    """The owned snapshot is validated ONCE (at construction, or once when a store is read); every later access builds
    fresh read-only headers over the owned bytes without re-validating, through a path private to a validated
    snapshot."""

    def counting_constructor(self):
        calls = []
        real = TrainingBatch.__post_init__

        def counted(batch):
            calls.append(1)
            return real(batch)
        return calls, mock.patch.object(TrainingBatch, '__post_init__', counted)

    def test_construction_validates_once_and_access_never_again(self):
        base = v5_batch()
        calls, patch = self.counting_constructor()
        with patch:
            batch = v6_data.V6Batch(base, catalogue(), blocks(nonzero=True))
            self.assertEqual(len(calls), 1)
            for _ in range(3):
                batch.v6_base
            v6_data.v6_batch_project_v5(v6_data.V6Batch(base, catalogue(), blocks()))
            self.assertEqual(len(calls), 2)   # one more construction; the access and the projection add none

    def test_the_fast_rebuild_equals_the_full_constructor(self):
        """A gate: the fast rebuild skips TrainingBatch.__post_init__, which is correct only while that constructor
        validates without normalising. If it ever normalises a field, this comparison fails."""
        batch = v6_batch(nonzero=True)
        fast = batch.v6_base
        full = v6_data._batch_from_snapshot(batch._base.snapshot)
        self.assertIs(type(fast), TrainingBatch)
        missing = object()
        for field in dataclasses.fields(TrainingBatch):
            a, b = getattr(fast, field.name, missing), getattr(full, field.name, missing)
            with self.subTest(field=field.name):
                self.assertIsNot(a, missing, 'the fast rebuild lost a field')
                self.assertIsNot(b, missing)
                if field.name == 'v5_columns':
                    self.assertEqual(set(a), set(b))
                    for key in a:
                        self.assertEqual(v5_data._sha(a[key]) if not hasattr(a[key], 'dtype') else a[key].tobytes(),
                                         v5_data._sha(b[key]) if not hasattr(b[key], 'dtype') else b[key].tobytes())
                elif a is None or b is None:
                    self.assertIs(a, b)
                elif hasattr(a, 'dtype'):
                    self.assertEqual((a.dtype, a.shape, a.tobytes()), (b.dtype, b.shape, b.tobytes()))
                else:
                    self.assertEqual(a, b)

    def test_every_access_is_fresh_and_read_only(self):
        batch = v6_batch(nonzero=True)
        first, second = batch.v6_base, batch.v6_base
        self.assertIsNot(first, second)
        self.assertIsNot(first.v5_columns, second.v5_columns)
        self.assertIsNot(first.step_metadata, second.step_metadata)
        self.assertIsNot(first.v5_columns['addresses'], second.v5_columns['addresses'])
        array = np.asarray(first.numeric_features)
        self.assertFalse(array.flags.writeable)
        with self.assertRaises(ValueError):
            array.setflags(write=True)
        first.v5_columns['addresses'][0]['frame'] = 4242   # decoded JSON is fresh: the next access is untouched
        self.assertEqual(batch.v6_base.v5_columns['addresses'][0]['frame'], 9)

    def test_the_fast_path_is_private_to_a_validated_snapshot(self):
        batch = v6_batch()
        raw = batch._base.snapshot
        self.assertRefuses(TypeError, 'the fast rebuild reads only a validated snapshot', v6_data._trusted_batch, raw)
        self.assertRefuses(TypeError, 'the fast rebuild reads only a validated snapshot', v6_data._trusted_batch, None)
        self.assertRefuses(TypeError, 'a validated snapshot is made only by validating it', v6_data._ValidatedSnapshot,
                           object(), raw)
        self.assertRefuses(TypeError, 'a validated snapshot is made only by validating it', v6_data._ValidatedSnapshot,
                           v6_data._VALIDATED, ('not', 'a', 'snapshot'))
        with self.assertRaises(AttributeError):
            batch._base.snapshot = raw
        self.assertEqual(sorted(n for n in dir(v6_data.V6Batch) if not n.startswith('_')),
                         sorted(n for n in dir(v6_data.V6Batch) if n.startswith('v6_')))   # no public fast-path flag
        import inspect
        self.assertEqual(list(inspect.signature(v6_data.V6Batch).parameters),
                         ['base', 'declaration', 'blocks', 'schema_version'])

    def test_a_snapshot_that_would_fail_validation_never_becomes_validated(self):
        """The reviewer's reshaped rewards header: refused at construction, so no validated snapshot exists for it."""
        plain = v5_batch()
        rewards = np.array(plain.rewards, np.float32)
        base = dataclasses.replace(plain, rewards=rewards)
        rewards.shape = (1, 2)
        made = []
        real = v6_data._ValidatedSnapshot.__init__

        def recording(self, token, snapshot):
            made.append(1)
            return real(self, token, snapshot)
        with mock.patch.object(v6_data._ValidatedSnapshot, '__init__', recording):
            self.assertRefuses(ValueError, 'rewards has shape (1, 2), not (2,)', v6_data.V6Batch, base, catalogue(),
                               blocks())
            swapped = dataclasses.replace(v5_batch())
            object.__setattr__(swapped, 'player_ids', ('p2', 'p1'))
            self.assertRefuses(ValueError, 'v5 address owner differs', v6_data.V6Batch, swapped, catalogue(), blocks())
        self.assertEqual(made, [])

    def test_the_reader_holds_the_checked_bytes_and_validates_once(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store'
            v6_data.write_v6_cache(path, v6_batch(nonzero=True))
            returned = {}
            real = v6_data._checked_bytes

            def recording(file, sha256, size):
                data = real(file, sha256, size)
                returned[Path(file).name] = data
                return data
            calls, patch = self.counting_constructor()
            with patch, mock.patch.object(v6_data, '_checked_bytes', recording):
                batch = read(path)
                self.assertEqual(len(calls), 1)   # the one validation of the read snapshot
                batch.v6_base
                self.assertEqual(len(calls), 1)
            snapshot = batch._base.snapshot
            for partition, prefix in ((snapshot.base_arrays, 'base__'), (snapshot.v5_arrays, 'v5__')):
                for name, (_, _, data) in partition:
                    with self.subTest(name=name):
                        self.assertIs(data, returned[f'{prefix}{name}.bin'])   # the read bytes are the snapshot


class ScalarAdmissionTests(contract.RefusalAssertions, unittest.TestCase):
    """Every scalar inside a tuple-backed field is admitted by exact type, from an allow-list, before any conversion."""

    def test_admitted_dtypes_and_scalar_types_are_exactly_these(self):
        self.assertEqual(dict(v6_data.ARRAY_DTYPES), ADMITTED_DTYPES)
        self.assertEqual({kind: set(types) for kind, types in v6_data.SCALAR_TYPES.items()}, ADMITTED_SCALARS)

    def test_every_foreign_scalar_is_refused_in_every_tuple_backed_field(self):
        base, count = v5_batch(), 0
        for field in ARRAY_FIELDS:
            for label, scalar in FOREIGN_SCALARS:
                if type(scalar) in ADMITTED_SCALARS[field.kind]:
                    continue
                with self.subTest(field=field.name, scalar=label):
                    self.assertRefuses(TypeError, f'{field.name} holds a {type(scalar).__name__} in a {field.kind} field',
                                       v6_data.V6Batch, with_field(base, field, tuple_value(field, scalar)), catalogue(),
                                       blocks())
                    count += 1
        for field in STR_ROW_FIELDS:
            valid = list(base.v5_columns[field.name] if field.partition != 'base' else getattr(base, field.name))
            for label, scalar in FOREIGN_SCALARS:
                if type(scalar) in ADMITTED_SCALARS['str'] or (scalar is None and field.kind == 'opt_str_rows'):
                    continue
                with self.subTest(field=field.name, scalar=label):
                    self.assertRefuses(TypeError, f'{field.name}[0] is a {type(scalar).__name__}', v6_data.V6Batch,
                                       with_field(base, field, tuple([scalar] + valid[1:])), catalogue(), blocks())
                    count += 1
        for field in (f for f in v6_data.FIELD_SCHEMA if f.kind == 'str'):
            for label, scalar in FOREIGN_SCALARS:
                if type(scalar) in ADMITTED_SCALARS['str'] or scalar is None:   # None: 'is required' (own test)
                    continue
                with self.subTest(field=field.name, scalar=label):
                    self.assertRefuses(TypeError, f'{field.name} is a {type(scalar).__name__}, not a str',
                                       v6_data.V6Batch, with_field(base, field, scalar), catalogue(), blocks())
                    count += 1
        self.assertEqual(count, GENERATED_FOREIGN_SCALAR_CASES)

    def test_the_reviewers_conversion_cases_are_refused(self):
        """Each was accepted and silently changed before: longdouble precision, 1e-400 and 1e400 in a real field;
        timedelta64 as a reward and as a seed; a str Enum battle id."""
        base = v5_batch()
        rewards, seeds, ids = SCHEMA('base', 'rewards'), SCHEMA('base', 'seeds'), SCHEMA('base', 'battle_ids')
        cases = (
            ('longdouble precision', rewards, (np.longdouble('1.0000000000000000009'), 0.5), 'holds a longdouble'),
            ('longdouble 1e-400', rewards, (np.longdouble('1e-400'), 0.5), 'holds a longdouble'),
            ('longdouble 1e400', rewards, (np.longdouble('1e400'), 0.5), 'holds a longdouble'),
            ('timedelta64 reward', rewards, (np.timedelta64(5, 'ns'), 0.5), 'holds a timedelta64'),
            ('timedelta64 seed', seeds, (np.timedelta64(9, 'ns'), 11), 'holds a timedelta64'),
            ('str Enum battle id', ids, (_StrSid.name1, 'battle'), 'battle_ids[0] is a _StrSid'),
        )
        for label, field, value, message in cases:
            with self.subTest(case=label):
                self.assertRefuses(TypeError, message, v6_data.V6Batch, with_field(base, field, value), catalogue(),
                                   blocks())

    def test_the_producers_forms_are_admitted(self):
        """Reference tuples (Python int, float, bool, str) and the device rollout's forms (seeds a tuple of Python ints,
        battle ids a tuple of str or numpy.str_, NumPy int32/int64/float32/float64/bool_ scalars inside tuples)."""
        base = v5_batch()
        for field, value in ((SCHEMA('base', 'seeds'), (np.int64(7), np.int32(8))), (SCHEMA('base', 'seeds'), (7, 8)),
                             (SCHEMA('base', 'rewards'), (np.float32(0.25), np.float64(0.5))),
                             (SCHEMA('base', 'rewards'), (1, 0.5)),
                             (SCHEMA('base', 'terminal_capped'), (np.bool_(False), False)),
                             (SCHEMA('base', 'battle_ids'), (np.str_('a'), 'b'))):
            with self.subTest(field=field.name, value=repr(value)):
                batch = built(self, v6_data.V6Batch, with_field(base, field, value), catalogue(), blocks())
                self.assertEqual([x.item() if hasattr(x, 'item') else x for x in getattr(batch.v6_base, field.name)],
                                 [x.item() if hasattr(x, 'item') else x for x in value])

    def test_continuous_fields_admit_no_integer_array(self):
        """The reviewer's stores: float32 bytes declared int32 in rewards and ppo_advantages are refused at read, and
        an integer array is refused at construction; an integer ELEMENT in a reference tuple stays admissible."""
        base = v5_batch()
        for name in ('rewards', 'ppo_advantages'):
            with self.subTest(name=name):
                self.assertRefuses(TypeError, f'{name} is <i4', v6_data.V6Batch,
                                   with_field(base, SCHEMA('base', name), np.array([1, 2], np.int32)), catalogue(), blocks())
        for name, value in (('rewards', 0.3), ('ppo_advantages', 1.0)):
            with self.subTest(store=name), tempfile.TemporaryDirectory() as root:
                path = Path(root) / 'store'
                v6_data.write_v6_cache(path, v6_batch())
                manifest = json.loads((path / 'v6_metadata.json').read_text())
                data = np.array([value, value], np.float32).tobytes()
                (path / f'base__{name}.bin').write_bytes(data)
                manifest['base_arrays'][name] = dict(dtype='<i4', shape=[2], sha256=hashlib.sha256(data).hexdigest())
                reseal(path, manifest)
                self.assertRefuses(ValueError, f"base_arrays {name} is declared '<i4'", read, path)
        kept = built(self, v6_data.V6Batch, with_field(base, SCHEMA('base', 'rewards'), (1, 0.5)), catalogue(), blocks())
        self.assertEqual(np.asarray(kept.v6_base.rewards).dtype, np.float64)

    def test_the_surrogate_bounds_are_both_refused(self):
        """U+D800 and U+DFFF, as a value and as a metadata key; U+D7FF and U+E000 are ordinary scalar values."""
        base = v5_batch()
        ids, metadata = SCHEMA('base', 'battle_ids'), SCHEMA('base', 'step_metadata')
        other = dict(base.step_metadata[1])
        for char in ('\ud800', '\udfff'):
            with self.subTest(char=hex(ord(char))):
                self.assertRefuses(ValueError, 'surrogate code point', v6_data.V6Batch,
                                   with_field(base, ids, ('a' + char, 'b')), catalogue(), blocks())
                self.assertRefuses(ValueError, 'surrogate code point', v6_data.V6Batch,
                                   with_field(base, metadata, ({'k' + char: 1}, other)), catalogue(), blocks())
        for char in ('\ud7ff', '\ue000'):
            with self.subTest(char=hex(ord(char))):
                kept = built(self, v6_data.V6Batch, with_field(base, metadata, ({'k' + char: 'v' + char}, other)),
                             catalogue(), blocks())
                self.assertEqual(kept.v6_base.step_metadata[0], {'k' + char: 'v' + char})


class SchemaReadTests(contract.RefusalAssertions, unittest.TestCase):
    """The same schema rows at the reader: every case above, written into a resealed store."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.TemporaryDirectory()
        cls.store = Path(cls.root.name) / 'store'
        v6_data.write_v6_cache(cls.store, v6_batch(nonzero=True))
        cls.manifest = json.loads((cls.store / 'v6_metadata.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.root.cleanup()

    def edited(self, scratch, change):
        path = Path(scratch) / 'store'
        shutil.copytree(self.store, path)
        manifest = json.loads(json.dumps(self.manifest))
        change(path, manifest)
        reseal(path, manifest)
        return path

    def test_every_inadmissible_array_is_refused_at_read(self):
        count = 0
        for field in ARRAY_FIELDS:
            partition = STORE_PARTITION[field.partition, True]
            if field.name not in self.manifest[partition]:
                continue
            prefix = 'base__' if partition == 'base_arrays' else 'v5__'
            for label, dtype, shape in array_cases(field):
                def change(path, manifest):
                    data = np.zeros(shape, np.dtype(dtype)).tobytes()
                    (path / f'{prefix}{field.name}.bin').write_bytes(data)
                    manifest[partition][field.name] = dict(dtype=dtype, shape=list(shape),
                                                           sha256=hashlib.sha256(data).hexdigest())
                with self.subTest(field=field.name, case=label), tempfile.TemporaryDirectory() as scratch:
                    path = self.edited(scratch, change)
                    self.assertRefuses(ValueError, v6_data.FIELD_REFUSAL, read, path)
                    self.assertRefuses(ValueError, field.name, read, path)
                    count += 1
        self.assertEqual(count, GENERATED_ARRAY_CASES_AT_READ)

    def test_every_inadmissible_json_value_is_refused_at_read(self):
        for field in JSON_FIELDS:
            partition = STORE_PARTITION[field.partition, False]
            for bad in JSON_BAD[field.kind]:
                def change(path, manifest):
                    manifest[partition][field.name] = bad
                with self.subTest(field=field.name, bad=repr(bad)), tempfile.TemporaryDirectory() as scratch:
                    path = self.edited(scratch, change)
                    with self.assertRaises(Exception) as caught:
                        read(path)
                    self.assertIsInstance(caught.exception, (TypeError, ValueError))
                    if field.name not in ('category_vocabulary_sha256', 'label_vocabulary_sha256'):
                        self.assertIn(v6_data.FIELD_REFUSAL, str(caught.exception))
                        self.assertIn(field.name, str(caught.exception))

    def test_the_reviewers_stores_are_refused(self):
        """Legal mask declared int8 with its bytes unchanged; action indices and rewards reshaped to [2, 1]; rewards
        as strings; outcome targets as booleans; one-record strings for two rows of row metadata."""
        def declared(partition, name, **change):
            def edit(path, manifest):
                manifest[partition][name].update(change)
            return edit

        def replaced(partition, name, array):
            def edit(path, manifest):
                prefix = 'base__' if partition == 'base_arrays' else 'v5__'
                data = array.tobytes()
                (path / f'{prefix}{name}.bin').write_bytes(data)
                manifest[partition][name] = dict(dtype=array.dtype.str, shape=list(array.shape),
                                                 sha256=hashlib.sha256(data).hexdigest())
            return edit

        def json_value(partition, name, value):
            def edit(path, manifest):
                manifest[partition][name] = value
            return edit
        cases = (
            ('legal mask int8', declared('base_arrays', 'legal_action_mask', dtype='|i1'), 'legal_action_mask'),
            ('action indices [2, 1]', declared('base_arrays', 'action_indices',
                                               shape=[2, 1]), 'action_indices'),
            ('rewards [2, 1]', declared('base_arrays', 'rewards', shape=[2, 1]), 'rewards'),
            ('rewards as strings', replaced('base_arrays', 'rewards', np.array(['a', 'b'])), 'rewards'),
            ('outcome targets as booleans', replaced('v5_arrays', 'outcome_targets', np.array([True, False])),
             'outcome_targets'),
            ('privileged categories as booleans', replaced('v5_arrays', 'privileged_categorical_ids',
                                                           np.zeros((2, 1, 29, 41), bool)), 'privileged_categorical_ids'),
            ('step metadata "xx"', json_value('base_json', 'step_metadata', 'xx'), 'step_metadata'),
            ('search refusal "xx"', json_value('v5_rows', 'search_refusal', 'xx'), 'search_refusal'),
            ('a bool byte 2', replaced('base_arrays', 'legal_action_mask',
                                       np.frombuffer(bytes([2] * 18), bool).reshape(2, 9)), 'bool byte'),
        )
        for label, change, message in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as scratch:
                path = self.edited(scratch, change)
                self.assertRefuses(ValueError, message, read, path)
                self.assertRefuses(ValueError, v6_data.FIELD_REFUSAL, read, path)

    def test_every_file_corrupted_by_one_byte_is_refused(self):
        """Each store file in turn, same length, one byte changed (the lowest bit of the first byte of an array file,
        which keeps every value valid; a middle byte of the manifest)."""
        files = sorted(p.name for p in self.store.iterdir())
        self.assertGreater(len(files), 40)
        for name in files:
            def change(path, manifest):
                pass
            with self.subTest(file=name), tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / 'store'
                shutil.copytree(self.store, path)
                data = bytearray((path / name).read_bytes())
                index = len(data) // 2 if name == 'v6_metadata.json' else 0
                data[index] ^= 0x01
                (path / name).write_bytes(bytes(data))
                with self.assertRaises(Exception) as caught:
                    read(path)
                self.assertIsInstance(caught.exception, ValueError, repr(caught.exception))

    def test_a_base_array_corruption_that_training_would_accept_is_refused(self):
        """The reviewer's survivor: skip the checksum of base arrays only. A one-bit change in the first numeric
        feature is a valid finite value; only the checksum refuses it."""
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / 'store'
            shutil.copytree(self.store, path)
            file = path / 'base__numeric_features.bin'
            data = bytearray(file.read_bytes())
            data[0] ^= 0x01
            file.write_bytes(bytes(data))
            changed = np.frombuffer(bytes(data), np.dtype(self.manifest['base_arrays']['numeric_features']['dtype']))
            self.assertTrue(np.isfinite(changed).all())
            self.assertRefuses(ValueError, 'v6 store bytes changed: base__numeric_features.bin', read, path)

    def test_each_result_identity_is_checked(self):
        """Category vocabulary (test_reader_checks_the_reconstructed_batch), label vocabulary, declaration digest,
        batch schema and row count: each refused on its own when the reconstruction differs."""
        cases = (('v6_label_vocabulary_sha256', 'e' * 64, 'another label vocabulary'),
                 ('v6_declaration', extended(), 'the reconstructed batch is bound to'),
                 ('v6_schema_version', 'pokezero.training_batch.v5', 'another batch schema'),
                 ('v6_rows', 3, 'the reconstructed batch has 3 rows, its store 2'))
        for name, value, message in cases:
            with self.subTest(identity=name), \
                    mock.patch.object(v6_data.V6Batch, name, new=property(lambda self, value=value: value)):
                self.assertRefuses(ValueError, message, read, self.store)
        self.assertIs(type(read(self.store)), v6_data.V6Batch)   # control


# ---- Batch consumers, made mechanical ------------------------------------------------------------------------------
# Every function on main that reads a v5 batch's columns (``.v5_columns``, ``getattr(..., 'v5_columns')``) or checks for
# a ``TrainingBatch`` by type, found by the scan below, names the tests holding its direct control and direct refusal.
# Each site gets a generated "accept v6 here" mutation: during a call to the site, a V6Batch argument becomes its v5
# batch, a TrainingBatch whose v5_columns is a V6Batch gets the v5 columns, and a v6 store path (or a glob of them)
# becomes a v5 cache written from the store's v5 batch. attach_batch takes a behaviour batch (no v5 columns yet), so
# there a V6Batch becomes its v5 batch with the v5 columns removed. The site's tests must then fail by assertion.
BEHAVIOUR_BASE_SITES = {('src/pokezero/v5_data.py', 'attach_batch')}
BATCH_CONSUMERS = {
    ('src/pokezero/dataset.py', 'TrainingBatch.__post_init__'): ('test_training_batch_constructor',),
    ('src/pokezero/dataset.py', '_combine_v5_columns'): ('test_combine_v5_columns',),
    ('src/pokezero/dataset.py', '_slice_v5_columns'): ('test_slice_v5_columns',),
    ('src/pokezero/v5_data.py', '_slice_identity'): ('test_slice_identity',),
    ('src/pokezero/v5_data.py', 'attach_batch'): ('test_attach_batch',),
    ('src/pokezero/v5_data.py', 'validate_batch'): ('test_validate_batch',),
    ('src/pokezero/v5_data.py', 'write_cache'): ('test_write_cache',),
    ('src/pokezero/v5_loss.py', 'v5_batch_to_torch'): ('test_batch_to_torch',),
    ('src/pokezero/v5_training.py', 'validate_bootstraps'): ('test_validate_bootstraps',),
    ('src/pokezero/v5_training.py', '_training_tensors'): ('test_training_tensors',),
    ('src/pokezero/v5_training.py', '_update'): ('test_update',),
    ('gpu_engine/v2_audit_compare.py', 'main'): ('test_audit_compare',),
    ('gpu_engine/v2_bench_collector.py', 'compare_cache'): ('test_bench_compare_cache',),
}
def _names_training_batch(node, aliases=frozenset({'TrainingBatch'})):
    if isinstance(node, ast.Name):
        return node.id in aliases
    if isinstance(node, ast.Attribute):
        return node.attr == 'TrainingBatch'
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_names_training_batch(item, aliases) for item in node.elts)
    if isinstance(node, ast.BinOp):   # X | TrainingBatch
        return _names_training_batch(node.left, aliases) or _names_training_batch(node.right, aliases)
    return False


def _training_batch_aliases(tree):
    """``TrainingBatch`` and every name it is imported as (``from ... import TrainingBatch as TB``)."""
    aliases = {'TrainingBatch'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            aliases.update(a.asname for a in node.names if a.name == 'TrainingBatch' and a.asname)
    return frozenset(aliases)


def _builtin_name(func):
    """``name`` for ``name(...)`` and ``builtins.name(...)``."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == 'builtins':
        return func.attr
    return None


def _is_type_call(node):
    return isinstance(node, ast.Call) and _builtin_name(node.func) == 'type'


def batch_consumer_lines(tree):
    """Line numbers of every v5 batch read the scan recognises: any attribute access ``x.v5_columns``; ``getattr``,
    ``hasattr`` or ``setattr`` (also as ``builtins.getattr`` ...) with the constant ``'v5_columns'`` in any layout;
    ``isinstance(x, TrainingBatch)`` (also inside a tuple or union, and under an imported alias); and
    ``type(x) is / is not / == / != TrainingBatch`` either way round (also under an alias)."""
    lines = set()
    aliases = _training_batch_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == 'v5_columns':
            lines.add(node.lineno)
        elif isinstance(node, ast.Call) and _builtin_name(node.func):
            name, args = _builtin_name(node.func), node.args
            if (name in ('getattr', 'hasattr', 'setattr') and len(args) >= 2 and isinstance(args[1], ast.Constant)
                    and args[1].value == 'v5_columns'):
                lines.add(node.lineno)
            elif name == 'isinstance' and len(args) == 2 and _names_training_batch(args[1], aliases):
                lines.add(node.lineno)
        elif isinstance(node, ast.Compare) and all(isinstance(o, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for o in node.ops):
            operands = [node.left, *node.comparators]
            if any(_is_type_call(x) for x in operands) and any(_names_training_batch(x, aliases) for x in operands):
                lines.add(node.lineno)
    return lines


def batch_sites_in(text):
    """{qualified function name} of every recognised v5 batch read in a source text."""
    tree = ast.parse(text)
    spans = contract._qualified_spans(tree)
    return {contract._enclosing(spans, number) for number in batch_consumer_lines(tree)}


def scanned_batch_sites(extra=None):
    """{(path, qualified function)} for every recognised v5 batch read on main (plus ``extra`` {path: source})."""
    found = set()
    sources = []
    for top in ('src', 'gpu_engine', 'scripts'):
        for path in sorted((REPO / top).rglob('*.py')):
            if not path.name.startswith('v6_'):
                sources.append((str(path.relative_to(REPO)), path.read_text(encoding='utf-8', errors='replace')))
    sources += sorted((extra or {}).items())
    for path, text in sources:
        if 'v5_columns' in text or 'TrainingBatch' in text:
            found |= {(path, name) for name in batch_sites_in(text)}
    return found


# Planted consumers, one per recognised form; each must be found, and each makes the completeness test fail.
PLANTED = {
    'attribute': 'def planted(batch):\n    return batch.v5_columns\n',
    'getattr': "def planted(batch):\n    return getattr(batch, 'v5_columns', None)\n",
    'getattr_multiline': "def planted(batch):\n    return getattr(\n        batch,\n        'v5_columns',\n    )\n",
    'hasattr': "def planted(batch):\n    return hasattr(batch, 'v5_columns')\n",
    'isinstance': 'def planted(batch):\n    return isinstance(batch, TrainingBatch)\n',
    'isinstance_tuple': 'def planted(batch):\n    return isinstance(batch, (dict, dataset.TrainingBatch))\n',
    'type_is': 'def planted(batch):\n    return type(batch) is TrainingBatch\n',
    'type_eq_reversed': 'def planted(batch):\n    return TrainingBatch == type(batch)\n',
    'isinstance_alias': 'from pokezero.dataset import TrainingBatch as TB\ndef planted(batch):\n    return isinstance(batch, TB)\n',
    'type_is_alias': 'from pokezero.dataset import TrainingBatch as TB\ndef planted(batch):\n    return type(batch) is TB\n',
    'builtins_getattr': "import builtins\ndef planted(batch):\n    return builtins.getattr(batch, 'v5_columns')\n",
    'builtins_type': "import builtins\ndef planted(batch):\n    return builtins.type(batch) is TrainingBatch\n",
}
NOT_CONSUMERS = {
    'other_attribute': 'def planted(batch):\n    return batch.categorical_ids\n',
    'string_only': "def planted(batch):\n    return 'v5_columns'\n",
    'construction': 'def planted(cols):\n    return TrainingBatch(v5_columns=cols)\n',
    'alias_construction': 'from pokezero.dataset import TrainingBatch as TB\ndef planted(cols):\n    return TB(v5_columns=cols)\n',
    'other_module_getattr': "def planted(batch):\n    return operator.getattr(batch, 'v5_columns')\n",
}


class BatchConsumerTests(contract.RefusalAssertions, unittest.TestCase):
    """A V6Batch (or a v6 store) at each v5 batch consumer fails there; the v5 control passes."""

    def test_training_batch_constructor(self):
        base = v5_batch()
        self.assertIs(type(dataclasses.replace(base, v5_columns=base.v5_columns)), TrainingBatch)   # control
        self.assertRefuses(ValueError, 'exact explicit v5 sidecar columns required', dataclasses.replace, base,
                           v5_columns=v6_batch())

    def test_combine_v5_columns(self):
        self.assertIsInstance(dataset._combine_v5_columns([v5_batch(), v5_batch()]), Mapping)   # control
        self.assertRefuses(AttributeError, NO_V5_COLUMNS, dataset._combine_v5_columns, [v6_batch(), v6_batch()])

    def test_slice_v5_columns(self):
        self.assertIsInstance(dataset._slice_v5_columns(v5_batch(), 0, 1), Mapping)   # control
        self.assertRefuses(AttributeError, NO_V5_COLUMNS, dataset._slice_v5_columns, v6_batch(), 0, 1)

    def test_slice_identity(self):
        self.assertIs(type(v5_data._slice_identity(v5_batch())), tuple)   # control
        self.assertRefuses(TypeError, 'must be called with a dataclass type or instance', v5_data._slice_identity,
                           v6_batch())

    def test_attach_batch(self):
        made = decisions()
        self.assertIs(type(v5_data.attach_batch(rows.base_batch(made), made)), TrainingBatch)   # control
        self.assertRefuses(ValueError, 'expanded original one-frame behavior batch and aligned v5 rows required',
                           v5_data.attach_batch, v6_batch(), made)

    def test_validate_batch(self):
        v5_data.validate_batch(v5_batch())   # control
        self.assertRefuses(AttributeError, NO_V5_COLUMNS, v5_data.validate_batch, v6_batch())

    def test_write_cache(self):
        with tempfile.TemporaryDirectory() as root:
            v5_data.write_cache(Path(root) / 'control', v5_batch())
            self.assertRefuses(ValueError, 'explicit v5 TrainingBatch required', v5_data.write_cache,
                               Path(root) / 'v6', v6_batch())
            self.assertEqual(contract.listing(root), ['control'])

    @unittest.skipUnless(HAS_TORCH, 'requires Torch')
    def test_batch_to_torch(self):
        import test_v5_training as fixture
        from pokezero import v5_loss
        model, _, _ = fixture.configurations()
        self.assertIn('categorical_ids', v5_loss.v5_batch_to_torch(fixture.batch(), model))   # control
        self.assertRefuses(ValueError, 'explicit v5 columns required; a legacy batch is not v5', v5_loss.v5_batch_to_torch,
                           v6_data.V6Batch(fixture.batch(), catalogue(), blocks(1)), model)

    def test_validate_bootstraps(self):
        v5_training.validate_bootstraps(v5_batch())   # control
        self.assertRefuses(AttributeError, "'V6Batch' object has no attribute 'terminal_capped'",
                           v5_training.validate_bootstraps, v6_batch())

    @unittest.skipUnless(HAS_TORCH, 'requires Torch')
    def test_training_tensors(self):
        import test_v5_training as fixture
        model, _, _ = fixture.configurations()
        self.assertIn('categorical_ids', v5_training._training_tensors(fixture.batch(), model, 'cpu'))   # control
        self.assertRefuses(AttributeError, NO_V5_COLUMNS, v5_training._training_tensors,
                           v6_data.V6Batch(fixture.batch(), catalogue(), blocks(1)), model, 'cpu')

    @unittest.skipUnless(HAS_TORCH, 'requires Torch')
    def test_update(self):
        import test_v5_training as fixture
        runtime = v5_training.create(*fixture.configurations(), enable_v5=True, self_moves=True)
        self.assertRefuses(AttributeError, NO_V5_COLUMNS, v5_training.update, runtime,
                           v6_data.V6Batch(fixture.batch(), catalogue(), blocks(1)))
        self.assertEqual(runtime.steps, 0)
        self.assertEqual(v5_training.update(runtime, fixture.batch())['optimizer_step'], 1)   # control

    def audit_inputs(self, root):
        made = decisions()
        audit = Path(root) / 'audit-block-0.npz'
        np.savez(audit, streams=np.array([d.labels.address.stream for d in made]),
                 frames=np.array([d.labels.address.frame for d in made]),
                 owners=np.array([d.labels.address.owner for d in made]))
        return audit

    def run_audit(self, root, caches, out):
        from gpu_engine import v2_audit_compare as audit_compare
        calls = []

        def recorder(batch, model, **kwargs):
            calls.append(type(batch).__name__)
            return {}
        with mock.patch('gpu_engine.v2_bench_trainer.configurations', return_value=(None,) * 5), \
                mock.patch('pokezero.v5_loss.v5_batch_to_torch', recorder):
            audit_compare.main(['--audit', str(self.audit_inputs(root)), '--caches', caches, '--checkpoint', 'unused',
                                '--out', str(out)])
        report = json.loads((Path(out) / 'audit-block-0-compare.json').read_text())
        return report, calls

    def test_audit_compare(self):
        with tempfile.TemporaryDirectory() as root:
            v5_root, v6_root = Path(root) / 'v5caches', Path(root) / 'v6stores'
            v5_root.mkdir(), v6_root.mkdir()
            v5_data.write_cache(v5_root / 'a', v5_batch())
            v6_data.write_v6_cache(v6_root / 'a', v6_batch())
            report, calls = self.run_audit(root, str(v5_root / '*'), Path(root) / 'out-control')   # control
            self.assertEqual((report['reference_caches'], calls), ([str(v5_root / 'a')], ['TrainingBatch']))
            report, calls = self.run_audit(root, str(v6_root / '*'), Path(root) / 'out')
            self.assertEqual((report['reference_caches'], report['matched_rows'], calls), ([], 0, []))

    @unittest.skipUnless(HAS_TORCH and HAS_JAX, 'requires Torch and JAX')
    def test_bench_compare_cache(self):
        from gpu_engine import v2_bench_collector as bench
        with tempfile.TemporaryDirectory() as root:
            store, plain = Path(root) / 'store', Path(root) / 'v5'
            v5_data.write_cache(plain, v5_batch())
            v6_data.write_v6_cache(store, v6_batch())
            reached = []

            def stop(batch, model, **kwargs):
                reached.append(type(batch).__name__)
                raise Stop
            with mock.patch('pokezero.v5_loss.v5_batch_to_torch', stop):
                with self.assertRaises(Stop):   # control: the v5 cache is read and converted
                    bench.compare_cache(None, plain, None, stream_range=(0, 1000))
                self.assertEqual(reached, ['TrainingBatch'])
                self.assertRefuses(FileNotFoundError, str(store / 'metadata.json'), bench.compare_cache, None, store,
                                   None, stream_range=(0, 1000))
                self.assertEqual(reached, ['TrainingBatch'])


_MUTATION_TEXT = r'''
import glob, importlib, json, sys, tempfile, unittest
from pathlib import Path
spec = json.loads(sys.argv[1])
sys.path.insert(0, spec['repo'])
import tests  # puts tests/ and src/ of this checkout on sys.path
from pokezero import v5_data, v6_data, v6_contract as v6
scratch = Path(tempfile.mkdtemp(prefix='v6-data-mutation-'))
made = [0]
def is_store(p):
    try:
        return Path(p).is_dir() and (Path(p) / v6_data.V6_METADATA).exists()
    except (TypeError, OSError, ValueError):
        return False
def as_v5_dir(p):
    batch = v6_data.read_v6_cache(p, v6.V6Declaration(v6.V0_CATALOGUE), category_vocabulary_sha256='b' * 64)
    made[0] += 1
    out = scratch / ('v5-%d' % made[0])
    v5_data.write_cache(out, batch.v6_base)
    return out
def convert(value):
    if type(value) is v6_data.V6Batch:
        if spec['behaviour']:
            import dataclasses
            return dataclasses.replace(value.v6_base, v5_columns=None)
        return value.v6_base
    if type(value).__name__ == 'TrainingBatch' and type(getattr(value, 'v5_columns', None)) is v6_data.V6Batch:
        object.__setattr__(value, 'v5_columns', value.v5_columns.v6_base.v5_columns)
        return value
    if type(value) in (list, tuple):
        return type(value)(convert(v) for v in value)
    if isinstance(value, Path) and is_store(value):
        return as_v5_dir(value)
    if isinstance(value, str):
        if is_store(value):
            return str(as_v5_dir(value))
        if any(ch in value for ch in '*?['):
            matches = sorted(glob.glob(value))
            if matches and all(is_store(m) for m in matches):
                made[0] += 1
                root = scratch / ('glob-%d' % made[0])
                root.mkdir()
                for m in matches:
                    as_v5_dir(m).rename(root / Path(m).name)
                return str(root / '*')
    return value
module = importlib.import_module(spec['module'])
owner = module
*parents, name = spec['qualname'].split('.')
for parent in parents:
    owner = getattr(owner, parent)
original = getattr(owner, name)
def mutated(*args, **kwargs):
    return original(*[convert(a) for a in args], **{k: convert(v) for k, v in kwargs.items()})
setattr(owner, name, mutated)
report = record_run(spec['tests'])
report['applied'] = [dict(kind='wrap', module=spec['module'], qualname=spec['qualname'])] if getattr(owner, name) is mutated else []
with open(spec['out'], 'w') as handle:
    json.dump(report, handle)
'''
_MUTATION_BOOTSTRAP = evidence.BOOTSTRAP_PREFIX + evidence.RECORDER + _MUTATION_TEXT   # record_run: every outcome
# The wrapper's call of the original consumer only hands control to unmodified code; every other position in the
# bootstrap (the wrapper's conversions) is the mutant's own text.
_PASSTHROUGH = evidence.call_positions(_MUTATION_BOOTSTRAP, 'mutated', 'original')
_TEST_FILES = sorted(str(path) for path in (REPO / 'tests').rglob('*.py'))
_THIS_TEXT = Path(__file__).read_text()


def batch_mutation_sites():
    return [dict(id=f'{path}:{name}', path=path, qualname=name, tests=tests,
                 behaviour=(path, name) in BEHAVIOUR_BASE_SITES)
            for (path, name), tests in sorted(BATCH_CONSUMERS.items())]


# Approvals bound to exact commitments, as for the guard harness (tests/test_v6_contract.py, GUARD_APPROVALS).
DATA_APPROVALS = evidence.Approvals((
    evidence.Approval(
        commitment='58fb7e4299e5b09db0ef16b80e8f120f795845816bf92dfaf9823e9d649971b7',
        site='gpu_engine/v2_bench_collector.py:compare_cache',
        guard='',
        test='tests.test_v6_data.BatchConsumerTests.test_bench_compare_cache',
        subtest=None,
        summary='tests.test_v6_data.Stop from `raise Stop` in tests/test_v6_data.py:BatchConsumerTests.test_bench_compare_cache.<locals>.stop',
        reason="compare_cache must refuse a v6 store before converting it; the test's sentinel stands at the conversion (the v5 control reaches it), and with the consumer accepting the store execution reaches it",
    ),
    evidence.Approval(
        commitment='59a560874c67ac26e178adc08e30927b7543f83cbc064b4d8cfe8373a725a992',
        site='src/pokezero/v5_data.py:attach_batch',
        guard='',
        test='tests.test_v6_data.BatchConsumerTests.test_attach_batch',
        subtest=None,
        summary="builtins.ValueError from `raise ValueError('original behavior observation and v5 prefix differ')` in src/pokezero/v5_data.py:attach_batch",
        reason='attach_batch must refuse a v6 batch at its first check with its own message; with the consumer accepting it, a later prefix comparison refuses instead (ValueError, another message), so the refusal stage the contract fixes was passed',
    ),
))


def run_batch_mutation(site):
    """Run the site's direct tests with its consumer wrapped to accept v6 values; classify every failing test and
    subtest by cause and location (tests/_mutation_evidence.py). The wrapper and its conversions run in the bootstrap
    (frames in the bootstrap file), so an exception raised there is the mutant's own."""
    module = site['path'][len('src/'):] if site['path'].startswith('src/') else site['path']
    tests = [f'tests.test_v6_data.BatchConsumerTests.{t}' for t in site['tests']]
    with tempfile.TemporaryDirectory() as scratch:
        out = str(Path(scratch) / 'report.json')
        spec = dict(module=module[:-3].replace('/', '.'), qualname=site['qualname'], tests=tests, repo=str(REPO),
                    behaviour=site['behaviour'], out=out)
        bootstrap = evidence.write_bootstrap(scratch, _MUTATION_BOOTSTRAP)
        process = subprocess.run([sys.executable, bootstrap, json.dumps(spec)], cwd=REPO,
                                 capture_output=True, text=True, env=dict(subproc_env(), PYTHONDONTWRITEBYTECODE='1'),
                                 timeout=1200)
        if not Path(out).exists():
            return dict(site, cls='BROKEN', findings=[dict(reason='no report')], output=process.stdout + process.stderr)
        report = json.loads(Path(out).read_text())
    mutant = evidence.Mutant(root=REPO, test_files=_TEST_FILES, helpers=contract.ASSERTION_HELPERS,
                             sources={bootstrap: _MUTATION_BOOTSTRAP},
                             whole=[bootstrap], passthrough=[(bootstrap, *position) for position in _PASSTHROUGH])
    consumer = evidence.function_source((REPO / site['path']).read_text(), site['qualname'])
    material = dict(harness='data', path=site['path'], qualname=site['qualname'], behaviour=site['behaviour'],
                    consumer=None if consumer is None else evidence.sha256_text(consumer),
                    mutation=evidence.sha256_text(_MUTATION_TEXT))
    named = evidence.Site(site['id'], site['id'], '', material)
    cls, findings = evidence.classify(report, mutant, DATA_APPROVALS, named, lambda test: evidence.function_source(
        _THIS_TEXT, '.'.join(test.split('.')[-2:])))
    return dict(site, cls=cls, findings=findings, report=report)


class BatchConsumerCompletenessTests(unittest.TestCase):
    def test_every_scanned_site_is_mapped(self):
        self.assertEqual(scanned_batch_sites(), set(BATCH_CONSUMERS))

    def test_every_recognised_form_is_found_and_would_fail_completeness(self):
        for form, text in PLANTED.items():
            with self.subTest(form=form):
                self.assertEqual(batch_sites_in(text), {'planted'})
                self.assertNotEqual(scanned_batch_sites({f'src/pokezero/planted_{form}.py': text}),
                                    set(BATCH_CONSUMERS))
        for form, text in NOT_CONSUMERS.items():
            with self.subTest(form=form):
                self.assertEqual(batch_sites_in(text), set())

    def test_every_named_test_exists(self):
        methods = {n for n in dir(BatchConsumerTests) if n.startswith('test_')}
        for tests in BATCH_CONSUMERS.values():
            self.assertTrue(tests)
            for test in tests:
                self.assertIn(test, methods)
        self.assertEqual(methods, {t for tests in BATCH_CONSUMERS.values() for t in tests})


@unittest.skipUnless(HAS_TORCH and HAS_JAX, 'requires Torch and JAX')
class BatchMutationTests(unittest.TestCase):
    """Each site's generated "accept v6 here" mutation must make its direct tests fail by assertion."""

    def test_every_site_mutation_is_detected(self):
        """Every site DETECTED; every approval used, and no approval matched by records of two sites or tests."""
        sites = batch_mutation_sites()
        DATA_APPROVALS.reset()
        workers = max(1, min(2, (os.cpu_count() or 1)))
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(run_batch_mutation, sites))
        report = os.environ.get('POKEZERO_V6_DATA_MUTATION_REPORT')
        if report:
            Path(report).write_text(json.dumps(results, indent=1, default=str))
        undetected = [(r['id'], r['cls'], [f for f in r.get('findings', ()) if f.get('verdict') != 'DETECTED'])
                      for r in results if r['cls'] != 'DETECTED']
        self.assertEqual(len(results), len(BATCH_CONSUMERS))
        self.assertEqual(undetected, [])
        self.assertEqual(DATA_APPROVALS.unused(), [])
        self.assertEqual(DATA_APPROVALS.collisions(), {})


class InvisibilityTests(unittest.TestCase):
    def test_only_the_v6_training_entry_imports_the_carrier(self):
        hits = []
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name in ('v6_data.py', 'v6_training.py'):
                    continue
                for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
                    if 'v6_data' in line:
                        hits.append(f'{path.relative_to(REPO)}:{number}')
        self.assertEqual(hits, [])

    def test_the_carrier_imports_only_the_v5_data_layer_and_the_contract(self):
        imported = set()
        for node in ast.walk(ast.parse((REPO / 'src/pokezero/v6_data.py').read_text())):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.update(('.' * node.level) + (node.module or '') + ':' + a.name for a in node.names)
        self.assertEqual(imported, {'__future__:annotations', 'hashlib', 'json', 'math', 'os', 're', 'shutil',
                                    'uuid', 'collections.abc:Mapping', 'dataclasses:fields', 'pathlib:Path',
                                    'types:MappingProxyType', 'typing:NamedTuple', 'numpy', '.:v5_data',
                                    '.:v6_contract', '.dataset:TrainingBatch'})

    def test_importing_the_carrier_changes_no_v5_or_capture_identity(self):
        contract.ImportIdentityAssertions.assert_import_changes_no_identity(self, 'pokezero.v6_data')
        contract.ImportIdentityAssertions.assert_capture_neither_lists_nor_reaches_v6(self)

if __name__ == '__main__':
    unittest.main()
