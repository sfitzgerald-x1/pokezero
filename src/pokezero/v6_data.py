"""The v6 training carrier: a ``V6Batch`` (an owned snapshot of a validated v5 training batch plus the data of each
block a v6 declaration carries) and its store, a directory no v5 or v2 reader can open. Nothing produces or consumes it
yet: it is the carrier the later wiring fills, and every block stays DECLARED_ONLY.

**Store layout.** ``store_layout(declaration)`` lists, in declaration order, every block the declaration carries: a
block with an observation carrier (``v6_state``, ``v6_bag``, ``v6_slot_weights``) and no open field. Each entry names the
block, its array file, its element type and its per-row shape, all read from the descriptor. A block with an open field
is absent (listed by key). ``layout_sha256`` is the digest of the canonical serialised layout together with the
declaration's digest. Appending a block to a declaration appends one entry; no earlier entry moves.

**V6Batch.** ``V6Batch(base, declaration, blocks)`` validates and then OWNS everything it holds:

- the base, one explicit v5 ``TrainingBatch`` (``v5_columns`` set) checked by ``v5_data.validate_batch``, is stored as a
  deep-frozen snapshot: every array as immutable bytes with its dtype and shape, every nested mapping and sequence as
  tuples. ``v6_base`` rebuilds a fresh, validated ``TrainingBatch`` from those bytes on every access, so nothing a caller
  still holds (arrays, nested address records) and no file on disk can change a constructed batch;
- the declaration, a ``V6Declaration`` revalidated by the contract;
- the data of exactly the layout's blocks, given as numpy arrays of the descriptor's element type (float32, or int64 for
  name columns) and shape ``(rows, *row shape)``: finite (float) or non-negative (names), zero outside the block's
  declared tokens, never converted. ``v6_block(key)`` returns a fresh read-only array.

The category vocabulary identity of the base (``v6_category_vocabulary_sha256``) binds every name id the batch carries
(the base's categorical ids and any name-column block): a store is read only under the vocabulary it was written
under.

A ``V6Batch`` is not a ``TrainingBatch``, not a subclass of one and not a mapping; every public name it has starts with
``v6_``. A v5 batch consumer handed one fails at its own check or at the first v5 attribute it reads.
``v6_batch_project_v5`` returns a fresh v5 batch only when every block is zero; otherwise it refuses, never drops.

**From observations.** ``v6_batch_from_observations(base, observations)`` joins v6 observations to the base's rows BY
DECISION ADDRESS, never by position, and requires per row the same address, legal-action mask, category and label
vocabulary identities and model input arrays. A duplicate or missing address refuses.

**Store.** ``write_v6_cache(path, batch)`` writes the v5 part with ``v5_data.write_cache`` into a temporary sibling
``.<name>.writing-<id>``, moves its metadata into ``v6_metadata.json``, adds one ``.npy`` file per block and renames the
directory into place: a refused or failed write leaves nothing at ``path``. For the moment between the v5 writer
finishing and the metadata move, the sibling is an ordinary readable v5 cache; if the process dies then, the sibling
stays, and the next write to ``path`` refuses and names it (it is never deleted silently). ``read_v6_cache(path,
declaration, category_vocabulary_sha256=...)`` requires the run's declaration and vocabulary, refuses another (naming
both digests), requires the file inventory to equal the layout exactly, compares the layout as canonical bytes, reads
each file once, hashes those bytes and builds each array from the same bytes, and converts nothing: every array's dtype
and shape must equal the canonical ones before use. The v5 part is checked by ``v5_data.VerifiedCache`` over a private
copy of the checked bytes and then owned by the returned batch.

**Boundary.** Revalidation happens at construction, when a batch is written, and when it is projected. Surgery on a
constructed object through ``object.__setattr__`` is outside the guarantee.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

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
WRITING_INFIX = '.writing-'
_STORED_DTYPES = {'float32': '<f4', 'int64': '<i8'}
OTHER_DECLARATION = 'a v6 store is read only with the declaration it was written under'
OTHER_VOCABULARY = 'a v6 store is read only under the category vocabulary it was written under'
LEFTOVER = 'an earlier write to this path was interrupted; inspect and remove the leftover sibling'
JOIN_REFUSAL = 'v6 observations join v5 rows by decision address'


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


# ---- Owned snapshots ------------------------------------------------------------------------------------------------
def _freeze(value):
    """A deep, immutable snapshot of ``value``: arrays become (dtype, shape, bytes), containers become tuples tagged
    with their type. Anything else is refused rather than held by reference."""
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('object arrays cannot be owned by a v6 batch')
        return ('ndarray', value.dtype.str, tuple(value.shape), np.ascontiguousarray(value).tobytes())
    if isinstance(value, np.generic):
        return ('scalar', value.dtype.str, value.tobytes())
    if type(value) in (tuple, list):
        return (type(value).__name__, tuple(_freeze(item) for item in value))
    if type(value) in (dict, MappingProxyType):
        if any(type(key) is not str for key in value):
            raise TypeError('only str-keyed mappings can be owned by a v6 batch')
        return ('dict' if type(value) is dict else 'mappingproxy', tuple((key, _freeze(item)) for key, item in value.items()))
    raise TypeError(f'a v6 batch cannot own a {type(value).__name__}')


def _thaw(frozen):
    """A fresh object from a snapshot: arrays are read-only views over the owned bytes."""
    if frozen is None or type(frozen) in (bool, int, float, str, bytes):
        return frozen
    tag = frozen[0]
    if tag == 'ndarray':
        _, dtype, shape, data = frozen
        return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)
    if tag == 'scalar':
        return np.frombuffer(frozen[2], dtype=np.dtype(frozen[1]))[0]
    if tag in ('tuple', 'list'):
        items = [_thaw(item) for item in frozen[1]]
        return tuple(items) if tag == 'tuple' else items
    items = {key: _thaw(item) for key, item in frozen[1]}
    return items if tag == 'dict' else MappingProxyType(items)


def _snapshot_batch(batch):
    return tuple((f.name, _freeze(getattr(batch, f.name))) for f in fields(TrainingBatch))


def _batch_from_snapshot(snapshot):
    return TrainingBatch(**{name: _thaw(frozen) for name, frozen in snapshot})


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


class V6Batch:
    """An owned v5 training batch, the v6 declaration it was written under, and the data of every block that
    declaration carries. Build it with ``V6Batch(base, declaration, blocks)``; ``blocks`` maps each carried block key
    to its array."""
    __slots__ = ('_base', '_declaration', '_blocks', '_rows', '_category_vocabulary')

    def __init__(self, base, declaration, blocks, schema_version=V6_BATCH_SCHEMA):
        if type(base) is not TrainingBatch or base.v5_columns is None:
            raise ValueError('a v6 batch holds exactly one explicit v5 TrainingBatch')
        v5_data.validate_batch(base)
        snapshot = _snapshot_batch(base)
        _verified(declaration)
        if type(schema_version) is not str or schema_version != V6_BATCH_SCHEMA:
            raise ValueError('v6 batch schema required')
        data = blocks
        if isinstance(data, Mapping):
            data = tuple(data.items())
        if type(data) not in (tuple, list) or any(type(p) not in (tuple, list) or len(p) != 2 for p in data):
            raise ValueError('block data is a mapping or (key, array) pairs')
        given = {}
        for key, value in data:
            if type(key) is not str or key in given:
                raise ValueError('each block key is a str and appears once')
            given[key] = value
        layout = store_layout(declaration)
        wanted = [e.key for e in layout]
        if set(given) != set(wanted):
            missing, extra = sorted(set(wanted) - set(given)), sorted(set(given) - set(wanted))
            raise ValueError(f'a v6 batch carries exactly its layout\'s blocks; missing {missing}, undeclared {extra}')
        rows = base.batch_size
        stored = tuple((e.key, _block_bytes(e, given[e.key], rows)) for e in layout)
        for name, value in (('_base', snapshot), ('_declaration', declaration), ('_blocks', stored), ('_rows', rows),
                            ('_category_vocabulary', base.v5_columns['category_vocabulary_sha256'])):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('a v6 batch is immutable')

    def __delattr__(self, name):
        raise AttributeError('a v6 batch is immutable')

    @property
    def v6_base(self):
        """A fresh, validated v5 TrainingBatch rebuilt from the owned bytes."""
        return _batch_from_snapshot(self._base)

    @property
    def v6_declaration(self):
        return self._declaration

    @property
    def v6_schema_version(self):
        return V6_BATCH_SCHEMA

    @property
    def v6_rows(self):
        return self._rows

    @property
    def v6_category_vocabulary_sha256(self):
        return self._category_vocabulary

    @property
    def v6_layout(self):
        return store_layout(self._declaration)

    @property
    def v6_layout_sha256(self):
        return layout_sha256(self._declaration)

    @property
    def v6_keys(self):
        return tuple(key for key, _ in self._blocks)

    def v6_block(self, key):
        """A fresh read-only array of one block's data."""
        for entry, (stored_key, data) in zip(self.v6_layout, self._blocks):
            if stored_key == key:
                if entry.key != key:
                    raise ValueError('v6 batch changed after construction')
                return np.frombuffer(data, dtype=np.dtype(entry.dtype)).reshape((self._rows, *entry.shape))
        raise ValueError('not a carried block: ' + repr(key))

    @property
    def v6_all_zero(self):
        return not any(self.v6_block(key).any() for key in self.v6_keys)

    def _verified(self):
        """This batch, after checking its owned parts against its declaration (revalidated by the contract): the same
        block keys in layout order, each of exactly its row count and shape. The owned parts are immutable bytes and
        tuples, so this needs no rebuild of the base."""
        if type(self) is not V6Batch:
            raise ValueError('v6 batch changed after construction')
        layout = store_layout(self._declaration)
        wanted, held = [e.key for e in layout], list(self.v6_keys)
        if wanted != held:
            missing, extra = sorted(set(wanted) - set(held)), sorted(set(held) - set(wanted))
            raise ValueError(f'a v6 batch carries exactly its layout\'s blocks; missing {missing}, undeclared {extra}')
        for entry, (_, data) in zip(layout, self._blocks):
            if type(data) is not bytes or len(data) != self._rows * int(np.prod(entry.shape)) * np.dtype(entry.dtype).itemsize:
                raise ValueError('v6 batch changed after construction')
        return self


def v6_batch_project_v5(batch):
    """A fresh v5 batch of a v6 batch whose blocks are all zero. A non-zero block has no v5 projection: refused."""
    if type(batch) is not V6Batch:
        raise ValueError('a V6Batch is required')
    batch._verified()
    if not batch.v6_all_zero:
        raise ValueError('a v6 batch with a non-zero block has no v5 projection')
    return batch.v6_base


def _address_key(value, where):
    if isinstance(value, Mapping):
        value = (value.get('stream'), value.get('frame'), value.get('owner'))
    else:
        value = (getattr(value, 'stream', None), getattr(value, 'frame', None), getattr(value, 'owner', None))
    if any(type(part) is not int for part in value):
        raise ValueError(f'{JOIN_REFUSAL}: {where} has no complete decision address')
    return value


def v6_batch_from_observations(base, observations):
    """A ``V6Batch`` from a v5 batch and one ``V6Observation`` per row, all under one declaration, joined to the rows by
    decision address. Each row must match its observation's address, legal-action mask, category and label vocabulary
    identities and model inputs; each observation must carry every block of the layout (an absent block is refused,
    never read as zero)."""
    observations = tuple(observations)
    if type(base) is not TrainingBatch or base.v5_columns is None or len(observations) != base.batch_size:
        raise ValueError('an explicit v5 TrainingBatch and one v6 observation per row required')
    if any(type(o) is not v6.V6Observation for o in observations):
        raise ValueError('v6 observations required')
    declaration = observations[0].v6_declaration
    if any(o.v6_declaration.v6_digest != declaration.v6_digest for o in observations):
        raise ValueError('every row of a v6 batch is written under one declaration')
    columns = base.v5_columns
    row_keys = [_address_key(address, f'row {row}') for row, address in enumerate(columns['addresses'])]
    if len(set(row_keys)) != len(row_keys):
        raise ValueError(f'{JOIN_REFUSAL}: two rows share an address')
    by_address = {}
    for observation in observations:
        key = _address_key(observation.v6_base.address, 'an observation')
        if key in by_address:
            raise ValueError(f'{JOIN_REFUSAL}: two observations share the address {key}')
        by_address[key] = observation
    missing = [key for key in row_keys if key not in by_address]
    if missing:
        raise ValueError(f'{JOIN_REFUSAL}: no observation for the row address {missing[0]}')
    layout = store_layout(declaration)
    ordered = []
    for row, key in enumerate(row_keys):
        observation = by_address[key]
        v5 = observation.v6_base
        if v5.category_vocabulary_sha256 != columns['category_vocabulary_sha256']:
            raise ValueError(f'row {row}: the observation\'s category vocabulary differs from the batch')
        if v5.label_vocabulary.sha256 != columns['label_vocabulary_sha256']:
            raise ValueError(f'row {row}: the observation\'s label vocabulary differs from the batch')
        if tuple(bool(x) for x in np.asarray(base.legal_action_mask)[row]) != tuple(v5.legal_action_mask):
            raise ValueError(f'row {row}: the observation\'s legal-action mask differs from the batch')
        inputs = v5.model_inputs()
        for name in v5_data.INPUTS:
            dtype = np.float32 if name == 'numeric_features' else None
            if not np.array_equal(np.asarray(getattr(base, name), dtype=dtype)[row, 0],
                                  np.asarray(inputs[name], dtype=dtype)):
                raise ValueError(f'row {row}: the v6 observation\'s v5 inputs differ from the batch')
        present = set(observation.v6_present)
        absent = [e.key for e in layout if e.key not in present]
        if absent:
            raise ValueError(f'row {row}: carried blocks missing from the observation: {absent}')
        ordered.append(dict(observation.v6_block_data))
    blocks = {e.key: np.asarray([data[e.key] for data in ordered], dtype=e.dtype) for e in layout}
    return V6Batch(base, declaration, blocks)


# ---- Store ----------------------------------------------------------------------------------------------------------
def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def leftover_siblings(path):
    path = Path(path)
    return sorted(p.name for p in path.parent.glob('.' + path.name + WRITING_INFIX + '*'))


def write_v6_cache(path, batch):
    """Write one v6 store at ``path`` (which must not exist). Returns its metadata."""
    if type(batch) is not V6Batch:
        raise ValueError('a V6Batch is required')
    batch._verified()
    path = Path(path)
    if path.exists():
        raise FileExistsError(str(path))
    leftovers = leftover_siblings(path)
    if leftovers:
        raise FileExistsError(f'{LEFTOVER}: {path.parent / leftovers[0]}')
    work = path.parent / f'.{path.name}{WRITING_INFIX}{uuid.uuid4().hex}'
    try:
        v5_data.write_cache(work, batch.v6_base)
        v5_metadata = json.loads((work / V5_METADATA).read_text())
        (work / V5_METADATA).unlink()
        arrays = {}
        for entry in batch.v6_layout:
            file = work / (entry.array + '.npy')
            np.save(file, batch.v6_block(entry.key), allow_pickle=False)
            arrays[entry.array] = dict(shape=[batch.v6_rows, *entry.shape], dtype=_STORED_DTYPES[entry.dtype],
                                       sha256=_file_sha(file))
        metadata = dict(schema_version=V6_CACHE_SCHEMA, batch_schema=V6_BATCH_SCHEMA, example_count=batch.v6_rows,
                        declaration_sha256=batch.v6_declaration.v6_digest,
                        category_vocabulary_sha256=batch.v6_category_vocabulary_sha256,
                        layout=layout_payload(batch.v6_declaration), layout_sha256=batch.v6_layout_sha256,
                        v5_metadata=v5_metadata, blocks=arrays)
        metadata['metadata_sha256'] = _sha(metadata)
        (work / V6_METADATA).write_text(json.dumps(metadata, sort_keys=True, allow_nan=False) + '\n')
        if path.exists():
            raise FileExistsError(str(path))
        os.rename(work, path)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return metadata


def _checked_bytes(file, sha256):
    """The file's bytes, read once, if they hash to ``sha256``."""
    data = Path(file).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('v6 store bytes changed: ' + Path(file).name)
    return data


def _exact_array(data, dtype, shape, what):
    """The array stored in ``data`` (npy bytes), refused unless its dtype and shape are exactly ``dtype`` and ``shape``."""
    value = np.load(io.BytesIO(data), allow_pickle=False)
    if value.dtype.str != dtype or list(value.shape) != shape:
        raise ValueError(f'v6 store array {what} is {value.dtype.str} {list(value.shape)}, not {dtype} {shape}')
    return value


def read_v6_cache(path, declaration, *, category_vocabulary_sha256):
    """The ``V6Batch`` stored at ``path``, which must have been written under ``declaration`` and the category vocabulary
    ``category_vocabulary_sha256``."""
    _verified(declaration)
    path = Path(path)
    metadata = json.loads((path / V6_METADATA).read_bytes().decode())   # its integrity is its own metadata_sha256
    check = dict(metadata)
    claimed = check.pop('metadata_sha256', None)
    if metadata.get('schema_version') != V6_CACHE_SCHEMA or claimed != _sha(check):
        raise ValueError('v6 store schema or metadata changed')
    if metadata.get('batch_schema') != V6_BATCH_SCHEMA:
        raise ValueError('v6 store batch schema differs: ' + repr(metadata.get('batch_schema')))
    if metadata['declaration_sha256'] != declaration.v6_digest:
        raise ValueError(f"{OTHER_DECLARATION}: store {metadata['declaration_sha256']}, given {declaration.v6_digest}")
    if metadata.get('category_vocabulary_sha256') != category_vocabulary_sha256:
        raise ValueError(f"{OTHER_VOCABULARY}: store {metadata.get('category_vocabulary_sha256')}, "
                         f"given {category_vocabulary_sha256}")
    expected_layout = _canonical(layout_payload(declaration))
    if (_canonical(metadata['layout']) != expected_layout
            or metadata['layout_sha256'] != hashlib.sha256(expected_layout).hexdigest()):
        raise ValueError('v6 store layout differs from the declaration\'s')
    layout = store_layout(declaration)
    rows = metadata['example_count']
    if type(rows) is not int or rows <= 0:
        raise ValueError('v6 store row count invalid')
    v5_metadata = metadata['v5_metadata']
    if v5_metadata['v5_static']['category_vocabulary_sha256'] != category_vocabulary_sha256:
        raise ValueError(f'{OTHER_VOCABULARY}: the v5 part was written under another vocabulary')
    block_files = {e.array + '.npy' for e in layout}
    v5_files = {name + '.npy' for name in v5_metadata['arrays']}
    inventory = {p.name for p in path.iterdir()}
    expected = block_files | v5_files | {V6_METADATA}
    if set(metadata['blocks']) != {e.array for e in layout} or inventory != expected:
        extra, missing = sorted(inventory - expected), sorted(expected - inventory)
        raise ValueError(f'v6 store file inventory differs from its layout: undeclared {extra}, missing {missing}')
    blocks = {}
    for entry in layout:
        description = metadata['blocks'][entry.array]
        canonical = dict(dtype=_STORED_DTYPES[entry.dtype], shape=[rows, *entry.shape])
        if _canonical({k: description[k] for k in ('dtype', 'shape')}) != _canonical(canonical):
            raise ValueError(f'v6 store block {entry.key} is declared {description["dtype"]} {description["shape"]}, '
                             f'not {canonical["dtype"]} {canonical["shape"]}')
        data = _checked_bytes(path / (entry.array + '.npy'), description['sha256'])
        blocks[entry.key] = _exact_array(data, canonical['dtype'], canonical['shape'], entry.key)
    with tempfile.TemporaryDirectory() as scratch:
        view = Path(scratch) / 'v5'
        view.mkdir()
        for name, description in v5_metadata['arrays'].items():
            data = _checked_bytes(path / (name + '.npy'), description['sha256'])
            (view / (name + '.npy')).write_bytes(data)
        (view / V5_METADATA).write_text(json.dumps(v5_metadata, sort_keys=True, allow_nan=False) + '\n')
        batch = V6Batch(v5_data.VerifiedCache(view)._batch, declaration, blocks)
    if batch.v6_rows != rows:
        raise ValueError('v6 store row count changed')
    return batch


__all__ = ('V6_BATCH_SCHEMA', 'V6_CACHE_SCHEMA', 'V6_LAYOUT_SCHEMA', 'V6_METADATA', 'LayoutEntry', 'V6Batch',
           'store_layout', 'absent_blocks', 'layout_payload', 'layout_sha256', 'v6_batch_project_v5',
           'v6_batch_from_observations', 'write_v6_cache', 'read_v6_cache', 'leftover_siblings')
