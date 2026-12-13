"""The v6 training carrier: a ``V6Batch`` (a validated v5 training batch plus the data of each block a v6 declaration
carries) and its store, a directory no v5 or v2 reader can open. Nothing produces or consumes it yet: it is the carrier
the later wiring fills, and every block stays DECLARED_ONLY.

**Store layout.** ``store_layout(declaration)`` lists, in declaration order, every block the declaration carries: a
block with an observation carrier (``v6_state``, ``v6_bag``, ``v6_slot_weights``) and no open field. Each entry names the
block, its array file, its element type and its per-row shape, all read from the descriptor. A block with an open field
is absent (listed by key). ``layout_sha256`` is the digest of that layout together with the declaration's digest, so a
layout identifies one exact declaration. Appending a block to a declaration appends one entry; no earlier entry moves.

**V6Batch.** ``V6Batch(base, declaration, blocks)`` holds:

- ``v6_base``: one explicit v5 ``TrainingBatch`` (``v5_columns`` set), revalidated by ``v5_data.validate_batch``;
- ``v6_declaration``: a ``V6Declaration``, revalidated by the contract;
- the data of exactly the layout's blocks, given as a mapping of block key to a numpy array of the descriptor's element
  type (float32, or int64 for name columns) and shape ``(rows, *row shape)``. Values must be finite (float) or
  non-negative (names), and zero outside the block's declared tokens (state and name blocks). No conversion is done: a
  different dtype is refused. The data is held as immutable bytes; ``v6_block(key)`` returns a fresh read-only array.

A ``V6Batch`` is not a ``TrainingBatch``, not a subclass of one and not a mapping; every public name it has starts with
``v6_``. A v5 batch consumer handed one fails at its own check or at the first v5 attribute it reads.
``v6_batch_project_v5`` returns the v5 batch only when every block is zero; otherwise it refuses, never drops.

**Store.** ``write_v6_cache(path, batch)`` writes the v5 part with ``v5_data.write_cache`` into a temporary sibling
directory, moves its metadata into ``v6_metadata.json`` (no ``metadata.json`` remains), adds one ``.npy`` file per block
and renames the directory into place: a refused or failed write leaves nothing at ``path``. ``read_v6_cache(path,
declaration)`` requires the run's declaration, refuses a store written under another (naming both digests) or with
another layout, checks every digest, and rebuilds the v5 part through ``v5_data.VerifiedCache`` itself.

**Boundary.** Revalidation happens at construction, when a batch is written, and when it is projected. Surgery on a
constructed object through ``object.__setattr__`` is outside the guarantee.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, NamedTuple

import numpy as np

from . import v5_data
from . import v6_contract as v6
from .dataset import TrainingBatch

V6_BATCH_SCHEMA = 'pokezero.training_batch.v6'
V6_CACHE_SCHEMA = 'pokezero.training_cache.v6'
V6_LAYOUT_SCHEMA = 'pokezero.store_layout.v6'
V6_METADATA = 'v6_metadata.json'
V5_METADATA = 'metadata.json'          # the v5 (and v2) cache entry file; never present in a v6 store
BLOCK_PREFIX = 'v6__'
_STORED_DTYPES = {'float32': '<f4', 'int64': '<i8'}
OTHER_DECLARATION = 'a v6 store is read only with the declaration it was written under'


class LayoutEntry(NamedTuple):
    key: str
    array: str
    carrier: str
    dtype: str
    shape: tuple
    tokens: tuple


def _verified(declaration):
    if type(declaration) is not v6.V6Declaration:
        raise ValueError('a V6Declaration is required')
    v6.v6_contract_descriptor(declaration)   # revalidates the declaration (a named identity boundary of the contract)
    return declaration


def store_layout(declaration):
    """The carried blocks of a declaration, in declaration order."""
    _verified(declaration)
    entries = []
    for block in declaration.v6_blocks:
        if block.v6_carrier in v6.OBSERVATION_CARRIERS and not block.v6_is_open:
            entries.append(LayoutEntry(block.v6_key, BLOCK_PREFIX + block.v6_key, block.v6_carrier, block.v6_dtype,
                                       tuple(block.v6_shape), tuple(block.v6_tokens)))
    return tuple(entries)


def absent_blocks(declaration):
    """Keys of the declaration's observation blocks that carry no data because a field is still open."""
    _verified(declaration)
    return tuple(b.v6_key for b in declaration.v6_blocks if b.v6_carrier in v6.OBSERVATION_CARRIERS and b.v6_is_open)


def layout_payload(declaration):
    return {'schema': V6_LAYOUT_SCHEMA, 'declaration_sha256': declaration.v6_digest,
            'carried': [[e.key, e.array, e.carrier, e.dtype, list(e.shape), list(e.tokens)]
                        for e in store_layout(declaration)],
            'absent': list(absent_blocks(declaration))}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def layout_sha256(declaration):
    return hashlib.sha256(_canonical(layout_payload(declaration))).hexdigest()


def _block_bytes(entry, value, rows):
    """Validate one block array without converting it, and return its canonical little-endian bytes."""
    if type(value) is not np.ndarray:
        raise ValueError('block data is a numpy array: ' + entry.key)
    if value.dtype != np.dtype(entry.dtype):
        raise ValueError(f'block data is {entry.dtype}, not {value.dtype}: {entry.key}')
    if value.shape != (rows, *entry.shape):
        raise ValueError(f'block data shape {value.shape} differs from {(rows, *entry.shape)}: {entry.key}')
    if entry.dtype == 'float32':
        if not np.isfinite(value).all():
            raise ValueError('block values must be finite: ' + entry.key)
    elif (value < 0).any():
        raise ValueError('name columns are non-negative row ids: ' + entry.key)
    if entry.carrier in ('v6_state', 'v6_bag'):
        outside = np.ones(v6.V6_TOKENS, bool)
        outside[list(entry.tokens)] = False
        if value[:, outside].any():
            raise ValueError('block data outside its declared tokens: ' + entry.key)
    return np.ascontiguousarray(value, dtype=_STORED_DTYPES[entry.dtype]).tobytes()


@dataclass(frozen=True)
class V6Batch:
    """A v5 training batch, the v6 declaration it was written under, and the data of every block that declaration
    carries. Build it with ``V6Batch(base, declaration, blocks)``; ``blocks`` maps each carried block key to its array."""
    v6_base: object
    v6_declaration: object
    v6_block_data: object
    v6_schema_version: str = V6_BATCH_SCHEMA

    def __post_init__(self):
        if type(self.v6_base) is not TrainingBatch or self.v6_base.v5_columns is None:
            raise ValueError('a v6 batch holds exactly one explicit v5 TrainingBatch')
        v5_data.validate_batch(self.v6_base)
        _verified(self.v6_declaration)
        if type(self.v6_schema_version) is not str or self.v6_schema_version != V6_BATCH_SCHEMA:
            raise ValueError('v6 batch schema required')
        data = self.v6_block_data
        if isinstance(data, Mapping):
            data = tuple(data.items())
        if type(data) not in (tuple, list) or any(type(p) not in (tuple, list) or len(p) != 2 for p in data):
            raise ValueError('block data is a mapping or (key, array) pairs')
        given = {}
        for key, value in data:
            if type(key) is not str or key in given:
                raise ValueError('each block key is a str and appears once')
            given[key] = value
        layout = store_layout(self.v6_declaration)
        wanted = [e.key for e in layout]
        if set(given) != set(wanted):
            missing, extra = sorted(set(wanted) - set(given)), sorted(set(given) - set(wanted))
            raise ValueError(f'a v6 batch carries exactly its layout\'s blocks; missing {missing}, undeclared {extra}')
        rows = self.v6_base.batch_size
        stored = tuple((e.key, _block_bytes(e, given[e.key], rows)) for e in layout)
        object.__setattr__(self, 'v6_block_data', stored)

    @property
    def v6_rows(self):
        return self.v6_base.batch_size

    @property
    def v6_layout(self):
        return store_layout(self.v6_declaration)

    @property
    def v6_layout_sha256(self):
        return layout_sha256(self.v6_declaration)

    @property
    def v6_keys(self):
        return tuple(key for key, _ in self.v6_block_data)

    def v6_block(self, key):
        """A fresh read-only array of one block's data."""
        for entry, (stored_key, data) in zip(self.v6_layout, self.v6_block_data):
            if stored_key == key:
                if entry.key != key:
                    raise ValueError('v6 batch changed after construction')
                array = np.frombuffer(data, dtype=_STORED_DTYPES[entry.dtype]).reshape((self.v6_rows, *entry.shape))
                return array.astype(entry.dtype, copy=False) if array.dtype != np.dtype(entry.dtype) else array
        raise ValueError('not a carried block: ' + repr(key))

    @property
    def v6_all_zero(self):
        return not any(self.v6_block(key).any() for key in self.v6_keys)

    def _verified(self):
        """This batch, after rebuilding it through the constructor from its own fields; refuses any difference."""
        if type(self) is not V6Batch:
            raise ValueError('v6 batch changed after construction')
        fresh = V6Batch(self.v6_base, self.v6_declaration, {k: self.v6_block(k) for k in self.v6_keys},
                        self.v6_schema_version)
        if fresh.v6_block_data != self.v6_block_data:
            raise ValueError('v6 batch changed after construction')
        return self


def v6_batch_project_v5(batch):
    """The v5 batch of a v6 batch whose blocks are all zero. A non-zero block has no v5 projection: refused."""
    if type(batch) is not V6Batch:
        raise ValueError('a V6Batch is required')
    batch._verified()
    if not batch.v6_all_zero:
        raise ValueError('a v6 batch with a non-zero block has no v5 projection')
    return batch.v6_base


def v6_batch_from_observations(base, observations):
    """A ``V6Batch`` from a v5 batch and one ``V6Observation`` per row, all under one declaration. Each observation's
    v5 inputs must equal its row of the batch, and each must carry every block of the layout (an absent block is
    refused, never read as zero)."""
    observations = tuple(observations)
    if type(base) is not TrainingBatch or base.v5_columns is None or len(observations) != base.batch_size:
        raise ValueError('an explicit v5 TrainingBatch and one v6 observation per row required')
    if any(type(o) is not v6.V6Observation for o in observations):
        raise ValueError('v6 observations required')
    declaration = observations[0].v6_declaration
    if any(o.v6_declaration.v6_digest != declaration.v6_digest for o in observations):
        raise ValueError('every row of a v6 batch is written under one declaration')
    layout = store_layout(declaration)
    for row, observation in enumerate(observations):
        inputs = observation.v6_base.model_inputs()
        for name in v5_data.INPUTS:
            dtype = np.float32 if name == 'numeric_features' else None
            if not np.array_equal(np.asarray(getattr(base, name), dtype=dtype)[row, 0],
                                  np.asarray(inputs[name], dtype=dtype)):
                raise ValueError(f'row {row}: the v6 observation\'s v5 inputs differ from the batch')
        present = set(observation.v6_present)
        missing = [e.key for e in layout if e.key not in present]
        if missing:
            raise ValueError(f'row {row}: carried blocks missing from the observation: {missing}')
    blocks = {}
    for entry in layout:
        blocks[entry.key] = np.asarray([dict(o.v6_block_data)[entry.key] for o in observations], dtype=entry.dtype)
    return V6Batch(base, declaration, blocks)


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_v6_cache(path, batch):
    """Write one v6 store at ``path`` (which must not exist). Returns its metadata."""
    if type(batch) is not V6Batch:
        raise ValueError('a V6Batch is required')
    batch._verified()
    path = Path(path)
    if path.exists():
        raise FileExistsError(str(path))
    work = path.parent / f'.{path.name}.writing-{uuid.uuid4().hex}'
    try:
        v5_data.write_cache(work, batch.v6_base)
        v5_metadata = json.loads((work / V5_METADATA).read_text())
        (work / V5_METADATA).unlink()
        arrays = {}
        for entry in batch.v6_layout:
            file = work / (entry.array + '.npy')
            np.save(file, batch.v6_block(entry.key).astype(_STORED_DTYPES[entry.dtype]), allow_pickle=False)
            arrays[entry.array] = dict(shape=[batch.v6_rows, *entry.shape], dtype=_STORED_DTYPES[entry.dtype],
                                       sha256=_file_sha(file))
        metadata = dict(schema_version=V6_CACHE_SCHEMA, batch_schema=V6_BATCH_SCHEMA, example_count=batch.v6_rows,
                        declaration_sha256=batch.v6_declaration.v6_digest, layout=layout_payload(batch.v6_declaration),
                        layout_sha256=batch.v6_layout_sha256, v5_metadata=v5_metadata, blocks=arrays)
        metadata['metadata_sha256'] = _sha(metadata)
        (work / V6_METADATA).write_text(json.dumps(metadata, sort_keys=True, allow_nan=False) + '\n')
        if path.exists():
            raise FileExistsError(str(path))
        os.rename(work, path)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return metadata


def read_v6_cache(path, declaration):
    """The ``V6Batch`` stored at ``path``, which must have been written under ``declaration``."""
    _verified(declaration)
    path = Path(path)
    metadata = json.loads((path / V6_METADATA).read_text())
    check = dict(metadata)
    claimed = check.pop('metadata_sha256', None)
    if metadata.get('schema_version') != V6_CACHE_SCHEMA or claimed != _sha(check):
        raise ValueError('v6 store schema or metadata changed')
    if metadata['declaration_sha256'] != declaration.v6_digest:
        raise ValueError(f"{OTHER_DECLARATION}: store {metadata['declaration_sha256']}, given {declaration.v6_digest}")
    if metadata['layout'] != layout_payload(declaration) or metadata['layout_sha256'] != layout_sha256(declaration):
        raise ValueError('v6 store layout differs from the declaration\'s')
    blocks = {}
    for entry in store_layout(declaration):
        description = metadata['blocks'][entry.array]
        file = path / (entry.array + '.npy')
        if _file_sha(file) != description['sha256']:
            raise ValueError('v6 store block bytes changed: ' + entry.key)
        value = np.load(file, allow_pickle=False)
        if list(value.shape) != description['shape'] or value.dtype.str != description['dtype']:
            raise ValueError('v6 store block shape or dtype changed: ' + entry.key)
        blocks[entry.key] = np.array(value, dtype=entry.dtype)
    if set(metadata['blocks']) != {e.array for e in store_layout(declaration)}:
        raise ValueError('v6 store holds undeclared block files')
    with tempfile.TemporaryDirectory() as scratch:
        view = Path(scratch) / 'v5'
        view.mkdir()
        for name in metadata['v5_metadata']['arrays']:
            os.symlink((path / (name + '.npy')).resolve(), view / (name + '.npy'))
        (view / V5_METADATA).write_text(json.dumps(metadata['v5_metadata'], sort_keys=True, allow_nan=False) + '\n')
        base = v5_data.VerifiedCache(view)._batch
    batch = V6Batch(base, declaration, blocks)
    if batch.v6_rows != metadata['example_count']:
        raise ValueError('v6 store row count changed')
    return batch


__all__ = ('V6_BATCH_SCHEMA', 'V6_CACHE_SCHEMA', 'V6_LAYOUT_SCHEMA', 'V6_METADATA', 'LayoutEntry', 'V6Batch',
           'store_layout', 'absent_blocks', 'layout_payload', 'layout_sha256', 'v6_batch_project_v5',
           'v6_batch_from_observations', 'write_v6_cache', 'read_v6_cache')
