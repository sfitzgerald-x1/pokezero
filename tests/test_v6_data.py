"""The v6 training carrier (pokezero.v6_data): the store layout a declaration fixes, the V6Batch type, its store, and
the refusal of every v5 batch consumer.

Oracles: the contract's descriptors, a store layout and digest formula written out here, the v5 batch fixtures of
test_v5_data and test_v5_training, and a scan of main for every function that reads a v5 batch's columns.
"""
import ast
import concurrent.futures
import dataclasses
import hashlib
import importlib.util
import json
import os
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

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
REPO = Path(__file__).resolve().parent.parent
NO_V5_COLUMNS = "'V6Batch' object has no attribute 'v5_columns'"
MON = tuple(range(1, 13))
# The catalogue's store layout, written out: key, array file, carrier, element type, row shape, tokens.
CATALOGUE_LAYOUT = (
    ('state.hail.v1', 'v6__state.hail.v1', 'v6_state', 'float32', (29, 1), (22,)),
    ('state.side_timers.v1', 'v6__state.side_timers.v1', 'v6_state', 'float32', (29, 8), (0,)),
    ('state.stockpile.v1', 'v6__state.stockpile.v1', 'v6_state', 'float32', (29, 1), MON),
    ('bag.overflow.v1', 'v6__bag.overflow.v1', 'v6_bag', 'int64', (29, 6), MON),
)
CATALOGUE_ABSENT = ('slot.v1', 'state.delayed.v1', 'state.restrict.v1', 'state.locked.v1')


def catalogue():
    return v6.V6Declaration(v6.V0_CATALOGUE)


def decisions(n=2):
    return [rows.row(i) for i in range(n)]


def v5_batch(n=2):
    made = decisions(n)
    return v5_data.attach_batch(rows.base_batch(made), made)


def blocks(n=2, declaration=None, *, nonzero=False):
    out = {}
    for entry in v6_data.store_layout(catalogue() if declaration is None else declaration):
        value = np.zeros((n, *entry.shape), entry.dtype)
        if nonzero:
            value[:, entry.tokens[0], 0] = 3 if entry.dtype == 'int64' else 0.5
        out[entry.key] = value
    return out


def v6_batch(n=2, *, nonzero=False):
    return v6_data.V6Batch(v5_batch(n), catalogue(), blocks(n, nonzero=nonzero))


def extended():
    extra = dataclasses.replace(v6.v0_catalogue_block('state.stockpile.v1'), v6_name='state.test_extra')
    return catalogue().v6_extend(extra)


def replaced(key, **change):
    return v6.V6Declaration(tuple(dataclasses.replace(b, **change) if b.v6_key == key else b for b in v6.V0_CATALOGUE))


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
        forged = extended()
        object.__setattr__(forged, '_v6_digest', catalogue().v6_digest)
        self.assertRefuses(ValueError, 'declaration changed after construction', v6_data.store_layout, forged)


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
        self.assertEqual(float(again[0, 22, 0]), 0.5)

    def test_exactly_the_layouts_blocks(self):
        good = blocks()
        missing = dict(good)
        del missing['state.side_timers.v1']
        self.assertRefuses(ValueError, "missing ['state.side_timers.v1']", v6_data.V6Batch, v5_batch(), catalogue(),
                           missing)
        for key in ('slot.v1', 'state.delayed.v1', 'rows.universe.v1', 'not.a.block.v1'):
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

    def test_projection_identity(self):
        batch = v6_batch()
        self.assertTrue(batch.v6_all_zero)
        self.assertIs(v6_data.v6_batch_project_v5(batch), batch.v6_base)
        nonzero = v6_batch(nonzero=True)
        self.assertFalse(nonzero.v6_all_zero)
        self.assertRefuses(ValueError, 'non-zero block has no v5 projection', v6_data.v6_batch_project_v5, nonzero)
        self.assertRefuses(ValueError, 'a V6Batch is required', v6_data.v6_batch_project_v5, batch.v6_base)
        negative_zero = blocks()
        negative_zero['state.hail.v1'][0, 22, 0] = -0.0
        self.assertTrue(v6_data.V6Batch(v5_batch(), catalogue(), negative_zero).v6_all_zero)

    def test_a_declaration_swapped_in_after_construction_is_refused_at_the_next_boundary(self):
        batch = v6_batch()
        object.__setattr__(batch, 'v6_declaration', extended())
        with tempfile.TemporaryDirectory() as root:
            self.assertRefuses(ValueError, "missing ['state.test_extra.v1']", v6_data.write_v6_cache,
                               Path(root) / 'store', batch)
            self.assertEqual(contract.listing(root), [])
        self.assertRefuses(ValueError, "missing ['state.test_extra.v1']", v6_data.v6_batch_project_v5, batch)


class FromObservationsTests(contract.RefusalAssertions, unittest.TestCase):
    def observations(self, made, *, data=None, declaration=None):
        declaration = catalogue() if declaration is None else declaration
        out = []
        for i, decision in enumerate(made):
            given = data if data is not None else {k: v[i] for k, v in blocks(len(made), nonzero=True).items()}
            out.append(v6.V6Observation(decision.observation, declaration, given))
        return out

    def test_rows_from_v6_observations(self):
        made = decisions()
        base = v5_data.attach_batch(rows.base_batch(made), made)
        batch = v6_data.v6_batch_from_observations(base, self.observations(made))
        for key, value in blocks(nonzero=True).items():
            self.assertEqual(batch.v6_block(key).tobytes(), value.tobytes())
        self.assertIs(batch.v6_base, base)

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
            self.assertEqual(list(path.rglob('metadata.json')), [])
            self.assertEqual(metadata['layout_sha256'], v6_data.layout_sha256(catalogue()))
            restored = v6_data.read_v6_cache(path, catalogue())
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
            real_save = np.save

            def failing(file, value, **kwargs):
                if 'v6__' in str(file):
                    raise OSError('disk full (test)')
                return real_save(file, value, **kwargs)
            with mock.patch.object(v6_data.np, 'save', failing):
                self.assertRefuses(OSError, 'disk full (test)', v6_data.write_v6_cache, path, v6_batch())
            self.assertEqual(contract.listing(root), [])
            # An interrupted write (no cleanup ran, as if the process died) never leaves a partial store at the path.
            with mock.patch.object(v6_data.np, 'save', failing), mock.patch.object(v6_data.shutil, 'rmtree'):
                self.assertRefuses(OSError, 'disk full (test)', v6_data.write_v6_cache, path, v6_batch())
            self.assertFalse(path.exists())
            for leftover in Path(root).iterdir():
                self.assertTrue(leftover.name.startswith('.store.writing-'), leftover.name)
                v6_data.shutil.rmtree(leftover)
            self.assertEqual(contract.listing(root), [])
            path.mkdir()
            (path / 'keep').write_text('x')
            self.assertRefuses(FileExistsError, str(path), v6_data.write_v6_cache, path, v6_batch())
            self.assertEqual(contract.listing(path), ['keep'])
            self.assertEqual(contract.listing(root), ['store'])

    def test_read_refusals(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'store'
            v6_data.write_v6_cache(path, v6_batch(nonzero=True))
            other = extended()
            self.assertRefuses(ValueError, v6_data.OTHER_DECLARATION, v6_data.read_v6_cache, path, other)
            with self.assertRaises(ValueError) as caught:
                v6_data.read_v6_cache(path, other)
            self.assertIn(catalogue().v6_digest, str(caught.exception))
            self.assertIn(other.v6_digest, str(caught.exception))
            self.assertRefuses(ValueError, 'a V6Declaration is required', v6_data.read_v6_cache, path, None)
            meta = json.loads((path / 'v6_metadata.json').read_text())
            changed = dict(meta, example_count=3)
            (path / 'v6_metadata.json').write_text(json.dumps(changed))
            self.assertRefuses(ValueError, 'v6 store schema or metadata changed', v6_data.read_v6_cache, path, catalogue())
            (path / 'v6_metadata.json').write_text(json.dumps(meta))
            block = path / 'v6__state.hail.v1.npy'
            original = block.read_bytes()
            block.write_bytes(original[:-4] + b'\x00\x00\x80\x3f')
            self.assertRefuses(ValueError, 'v6 store block bytes changed: state.hail.v1', v6_data.read_v6_cache, path,
                               catalogue())
            block.write_bytes(original)
            v5_array = path / 'v5__hidden_set_targets.npy'
            with v5_array.open('ab') as stream:
                stream.write(b'changed')
            self.assertRefuses(ValueError, 'v5 cache array bytes changed', v6_data.read_v6_cache, path, catalogue())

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
_BATCH_PATTERN = r'\.v5_columns\b|getattr\([^,()]+,\s*[\'"]v5_columns[\'"]|type\([^()]*\)\s*is\s+not\s+(?:\w+\.)?TrainingBatch\b'


def scanned_batch_sites():
    import re
    pattern = re.compile(_BATCH_PATTERN)
    found = set()
    for top in ('src', 'gpu_engine', 'scripts'):
        for path in sorted((REPO / top).rglob('*.py')):
            if path.name.startswith('v6_'):
                continue
            text = path.read_text(encoding='utf-8', errors='replace')
            if not pattern.search(text):
                continue
            spans = contract._qualified_spans(ast.parse(text))
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    found.add((str(path.relative_to(REPO)), contract._enclosing(spans, number)))
    return found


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
        self.assertRefuses(AttributeError, NO_V5_COLUMNS, v5_data._slice_identity, v6_batch())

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


_MUTATION_BOOTSTRAP = r'''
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
    batch = v6_data.read_v6_cache(p, v6.V6Declaration(v6.V0_CATALOGUE))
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
suite = unittest.TestSuite()
for test in spec['tests']:
    suite.addTest(unittest.defaultTestLoader.loadTestsFromName(test))
outcomes, broken = {}, []
class Result(unittest.TestResult):
    def addSuccess(self, t): outcomes.setdefault(t.id(), 'PASS')
    def addFailure(self, t, e): outcomes[t.id()] = 'FAIL'
    def addError(self, t, e):
        if type(t).__name__ in ('_FailedTest', '_ErrorHolder'): broken.append(t.id())
        elif outcomes.get(t.id()) != 'FAIL': outcomes[t.id()] = 'ERROR'
    def addSkip(self, t, r): outcomes[t.id()] = 'SKIP'
result = Result()
suite.run(result)
print('V6DATAMUTATION ' + json.dumps(dict(outcomes=outcomes, broken=broken, run=result.testsRun,
                                          wrapped=getattr(owner, name) is mutated)))
'''


def batch_mutation_sites():
    return [dict(id=f'{path}:{name}', path=path, qualname=name, tests=tests,
                 behaviour=(path, name) in BEHAVIOUR_BASE_SITES)
            for (path, name), tests in sorted(BATCH_CONSUMERS.items())]


def run_batch_mutation(site):
    module = site['path'][len('src/'):] if site['path'].startswith('src/') else site['path']
    tests = [f'tests.test_v6_data.BatchConsumerTests.{t}' for t in site['tests']]
    spec = dict(module=module[:-3].replace('/', '.'), qualname=site['qualname'], tests=tests, repo=str(REPO),
                behaviour=site['behaviour'])
    process = subprocess.run([sys.executable, '-c', _MUTATION_BOOTSTRAP, json.dumps(spec)], cwd=REPO,
                             capture_output=True, text=True, env=dict(subproc_env(), PYTHONDONTWRITEBYTECODE='1'),
                             timeout=1200)
    lines = [l for l in process.stdout.splitlines() if l.startswith('V6DATAMUTATION ')]
    if not lines:
        return dict(site, cls='BROKEN', note=(process.stdout + process.stderr)[-1500:])
    report = json.loads(lines[-1][len('V6DATAMUTATION '):])
    values = list(report['outcomes'].values())
    if report['broken'] or not report['wrapped'] or report['run'] == 0 or 'SKIP' in values:
        cls = 'BROKEN'
    elif 'FAIL' in values:
        cls = 'DETECTED'
    elif 'ERROR' in values:
        cls = 'ERRORED'
    else:
        cls = 'SURVIVED'
    return dict(site, cls=cls, outcomes=report['outcomes'], broken=report['broken'],
                note=(process.stderr or '')[-600:] if cls != 'DETECTED' else '')


class BatchConsumerCompletenessTests(unittest.TestCase):
    def test_every_scanned_site_is_mapped(self):
        self.assertEqual(scanned_batch_sites(), set(BATCH_CONSUMERS))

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
        sites = batch_mutation_sites()
        workers = max(1, min(2, (os.cpu_count() or 1)))
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(run_batch_mutation, sites))
        report = os.environ.get('POKEZERO_V6_DATA_MUTATION_REPORT')
        if report:
            Path(report).write_text(json.dumps(results, indent=1, default=str))
        undetected = [(r['id'], r['cls'], r.get('outcomes'), r.get('note', '')[-300:]) for r in results
                      if r['cls'] != 'DETECTED']
        self.assertEqual(len(results), len(BATCH_CONSUMERS))
        self.assertEqual(undetected, [])


class InvisibilityTests(unittest.TestCase):
    def test_nothing_imports_the_carrier(self):
        hits = []
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name == 'v6_data.py':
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
        self.assertEqual(imported, {'__future__:annotations', 'hashlib', 'json', 'os', 'shutil', 'tempfile', 'uuid',
                                    'dataclasses:dataclass', 'pathlib:Path', 'typing:Mapping', 'typing:NamedTuple',
                                    'numpy', '.:v5_data', '.:v6_contract', '.dataset:TrainingBatch'})

    def test_importing_the_carrier_changes_no_v5_or_capture_identity(self):
        code = ('import json\nfrom pokezero import v5_contract as c, v5_evaluation_capture as capture\n'
                'a=[c._sha(c.contract_descriptor()), capture.source_binding()]\n'
                'import pokezero.v6_data\n'
                'b=[c._sha(c.contract_descriptor()), capture.source_binding()]\nprint(json.dumps([a,b]))\n')
        out = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env=subproc_env())
        before, after = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertEqual(before, after)
        self.assertEqual(before[0], contract.PINNED['v5_contract_descriptor'])
        self.assertEqual(contract.sha_json(before[1]), contract.PINNED['capture_source_binding'])


if __name__ == '__main__':
    unittest.main()
