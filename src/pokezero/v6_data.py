"""The v6 training carrier: a ``V6Batch`` (an owned, canonical snapshot of a validated v5 training batch plus the data
of each block a v6 declaration carries) and its store, a directory no v5 or v2 reader can open. Nothing produces or
consumes it yet: it is the carrier the later wiring fills, and every block stays DECLARED_ONLY.

**Store layout.** ``store_layout(declaration)`` lists, in declaration order, every block the declaration carries: a
block with an observation carrier (``v6_state``, ``v6_bag``, ``v6_slot_weights``) and no open field. Each entry names the
block, its array file, its element type and its per-row shape, all read from the descriptor. A block with an open field
is absent (listed by key). ``layout_sha256`` is the digest of the canonical serialised layout together with the
declaration's digest. Appending a block to a declaration appends one entry; no earlier entry moves.

**V6Batch.** ``V6Batch(base, declaration, blocks)`` validates and then OWNS everything it holds:

- the base, one explicit v5 ``TrainingBatch`` (``v5_columns`` set), is stored as a canonical snapshot under a fixed schema: every non-``None`` field except ``step_metadata`` and every v5 target array
  as (dtype, shape, immutable bytes) (a tuple-backed field becomes an array here, as the v5 writer stores it);
  ``step_metadata`` and the v5 ``STATIC`` and ``META_ROWS`` columns as canonical JSON bytes of plain values (str-keyed
  mappings, sequences, str, int, bool, finite float, ``None``; anything else is refused). The COMPLETE snapshot is then
  validated once through the full ``TrainingBatch`` constructor, so nothing is accepted at construction that access
  would refuse. ``v6_base`` rebuilds a fresh ``TrainingBatch`` from the snapshot on every access (arrays are fresh
  read-only headers over the owned bytes, JSON values are freshly decoded), so nothing a caller still holds and no
  file on disk can change a constructed batch;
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
DECISION ADDRESS, never by position, and requires per row the same address, legal-action mask (the base's mask must be
a bool array ``[rows, actions]``, compared without truth-value conversion), category and label vocabulary identities
and model input arrays. A duplicate or missing address refuses.

**Store.** The store is the canonical serialisation of the batch's own snapshot: ONE manifest (``v6_metadata.json``)
and one raw little-endian file per array, in one namespace. The manifest lists, under a fixed schema, the base fields
that are ``None`` (only fields whose default is ``None``), every base array and v5 target array and block with its exact
dtype, shape and sha256, and every ``STATIC``, ``META_ROWS`` and ``step_metadata`` value, each in its own partition.
File names are derived from (partition, field name), never read from the manifest, so no file can be owned twice.
``write_v6_cache(path, batch)`` writes everything into a temporary sibling ``.<name>.writing-<id>``, the manifest last,
and renames it into place: a refused or failed write leaves nothing at ``path``, and no ``metadata.json`` is ever
written (the sibling is never a readable v5 cache). If the process dies mid-write the sibling stays, and the next
write to ``path`` refuses and names it (it is never deleted silently).

``read_v6_cache(path, declaration, category_vocabulary_sha256=...)`` calls no v5 reader. It derives the complete
expected inventory and field sets itself from the v5 contract and the declaration and refuses anything not exactly
equal: an extra or missing file or field, a field in the wrong partition, a repeated JSON key, a bool where an int
belongs, a dtype or shape other than the canonical one. It reads each file once, checks those bytes (sha256 and exact
length) and builds the snapshot from the same bytes, converting nothing. Before returning it checks the RESULT: the
reconstructed batch's category and label vocabulary, declaration digest, batch schema and row count must equal what
was asked for and what the manifest states, and the batch's own snapshot must equal the one read (the store is
canonical).

**Boundary.** Revalidation happens at construction, when a batch is written, and when it is projected. Surgery on a
constructed object through ``object.__setattr__`` is outside the guarantee.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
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
V6_METADATA = 'v6_metadata.json'      # the one manifest of a v6 store
V5_METADATA = 'metadata.json'          # the v5 (and v2) cache entry file; never written, not even while writing
FILE_SUFFIX = '.bin'
BLOCK_PREFIX = 'v6__'
WRITING_INFIX = '.writing-'
_STORED_DTYPES = {'float32': '<f4', 'int64': '<i8'}
OTHER_DECLARATION = 'a v6 store is read only with the declaration it was written under'
OTHER_VOCABULARY = 'a v6 store is read only under the category vocabulary it was written under'
LEFTOVER = 'an earlier write to this path was interrupted; inspect and remove the leftover sibling'
JOIN_REFUSAL = 'v6 observations join v5 rows by decision address'
NOT_CANONICAL = 'a v6 store is the canonical serialisation of its batch'
OWNED_TWICE = 'a v6 store file is owned by one field'

# The fixed schema of the base snapshot, derived from the v5 contract.
BASE_FIELDS = tuple(f.name for f in fields(TrainingBatch) if f.name != 'v5_columns')
OPTIONAL_FIELDS = frozenset(f.name for f in fields(TrainingBatch) if f.name != 'v5_columns' and f.default is None)
JSON_FIELDS = ('step_metadata',)
V5_STATIC = tuple(v5_data.STATIC)
V5_ROWS = tuple(v5_data.META_ROWS)
V5_ARRAYS = tuple(v5_data.ARRAY_SHAPES)
ARRAY_PREFIX = {'base_arrays': 'base__', 'v5_arrays': 'v5__'}
STORED_DTYPE = re.compile(r'(\|b1|\|[iu]1|<[iu][248]|<f[48]|<U[1-9][0-9]{0,5})\Z')
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
MANIFEST_FIELDS = ('schema_version', 'batch_schema', 'example_count', 'declaration_sha256', 'category_vocabulary_sha256',
                   'label_vocabulary_sha256', 'layout', 'layout_sha256', 'base_none', 'base_arrays', 'base_json',
                   'v5_static', 'v5_rows', 'v5_arrays', 'blocks', 'metadata_sha256')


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
def _plain(value, where):
    """``value`` as plain JSON data (str-keyed dict, list, str, int, bool, finite float, None); anything else refused."""
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind in (float, np.float64):
        value = float(value)   # exact: a float64 is a Python float
        if not math.isfinite(value):
            raise ValueError(f'{where}: metadata numbers are finite')
        return value
    if kind in (dict, MappingProxyType):
        if any(type(key) is not str for key in value):
            raise TypeError(f'{where}: metadata mappings have str keys')
        return {key: _plain(item, f'{where}.{key}') for key, item in value.items()}
    if kind in (tuple, list):
        return [_plain(item, f'{where}[{index}]') for index, item in enumerate(value)]
    raise TypeError(f'{where}: a v6 batch holds only plain JSON metadata, not {kind.__name__}')


def _json_record(value, where):
    return _canonical(_plain(value, where))


def _array_record(value, where):
    """(dtype, shape, bytes) of ``value``; a tuple-backed field becomes an array here, as the v5 writer stores it."""
    array = np.asarray(value)
    dtype = array.dtype.str
    if not STORED_DTYPE.match(dtype):
        raise TypeError(f'{where}: a v6 batch stores arrays of bool, integer, float32/64 or str, not {dtype}')
    return dtype, tuple(int(n) for n in array.shape), np.ascontiguousarray(array).tobytes()


def _array_view(record):
    """A fresh read-only array header over owned bytes."""
    dtype, shape, data = record
    if not data:
        empty = np.zeros(shape, np.dtype(dtype))
        empty.setflags(write=False)
        return empty
    return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)


class _Snapshot(NamedTuple):
    base_none: tuple     # names of the base fields that are None, in field order
    base_arrays: tuple   # ((name, (dtype, shape, bytes)), ...) in field order
    base_json: tuple     # ((name, canonical JSON bytes), ...)
    v5_static: tuple     # in STATIC order
    v5_rows: tuple       # in META_ROWS order
    v5_arrays: tuple     # in ARRAY_SHAPES order


def _snapshot_batch(batch):
    columns = batch.v5_columns
    if not hasattr(columns, 'keys') or set(columns.keys()) != {*V5_STATIC, *V5_ROWS, *V5_ARRAYS}:
        raise ValueError('exact explicit v5 sidecar columns required')
    none, arrays, plain = [], [], []
    for name in BASE_FIELDS:
        value = getattr(batch, name)
        if value is None:
            if name not in OPTIONAL_FIELDS:
                raise ValueError(f'the v5 base field {name} is required')
            none.append(name)
        elif name in JSON_FIELDS:
            plain.append((name, _json_record(value, name)))
        else:
            arrays.append((name, _array_record(value, name)))
    return _Snapshot(tuple(none), tuple(arrays), tuple(plain),
                     tuple((name, _json_record(columns[name], name)) for name in V5_STATIC),
                     tuple((name, _json_record(columns[name], name)) for name in V5_ROWS),
                     tuple((name, _array_record(columns[name], name)) for name in V5_ARRAYS))


def _columns(snapshot):
    """The v5 columns of a snapshot: one namespace, each name filled once from its own partition."""
    columns = {}
    for name, data in (*snapshot.v5_static, *snapshot.v5_rows):
        columns[name] = json.loads(data)
    for name, record in snapshot.v5_arrays:
        columns[name] = _array_view(record)
    return MappingProxyType(columns)


def _batch_from_snapshot(snapshot):
    """A fresh TrainingBatch from a snapshot, through the full constructor (which runs every v5 check)."""
    values = {name: None for name in snapshot.base_none}
    values.update((name, json.loads(data)) for name, data in snapshot.base_json)
    values.update((name, _array_view(record)) for name, record in snapshot.base_arrays)
    return TrainingBatch(**values, v5_columns=_columns(snapshot))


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
    __slots__ = ('_base', '_declaration', '_blocks', '_rows', '_category_vocabulary', '_label_vocabulary')

    def __init__(self, base, declaration, blocks, schema_version=V6_BATCH_SCHEMA):
        if type(base) is not TrainingBatch or base.v5_columns is None:
            raise ValueError('a v6 batch holds exactly one explicit v5 TrainingBatch')
        snapshot = _snapshot_batch(base)
        owned = _batch_from_snapshot(snapshot)   # the complete owned snapshot, validated once by the full constructor
                                                 # (which runs v5_data.validate_batch)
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
        rows = owned.batch_size
        stored = tuple((e.key, _block_bytes(e, given[e.key], rows)) for e in layout)
        for name, value in (('_base', snapshot), ('_declaration', declaration), ('_blocks', stored), ('_rows', rows),
                            ('_category_vocabulary', owned.v5_columns['category_vocabulary_sha256']),
                            ('_label_vocabulary', owned.v5_columns['label_vocabulary_sha256'])):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('a v6 batch is immutable')

    def __delattr__(self, name):
        raise AttributeError('a v6 batch is immutable')

    @property
    def v6_base(self):
        """A fresh v5 TrainingBatch rebuilt from the owned snapshot through the full constructor."""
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
    def v6_label_vocabulary_sha256(self):
        return self._label_vocabulary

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
        if type(self) is not V6Batch or type(self._base) is not _Snapshot:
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
    mask = np.asarray(base.legal_action_mask)   # compared as a bool array, never through truth values
    if mask.dtype != np.bool_ or mask.ndim != 2 or mask.shape[0] != base.batch_size:
        raise ValueError(f'the batch\'s legal-action mask is a bool array [rows, actions], not {mask.dtype} {mask.shape}')
    ordered = []
    for row, key in enumerate(row_keys):
        observation = by_address[key]
        v5 = observation.v6_base
        if v5.category_vocabulary_sha256 != columns['category_vocabulary_sha256']:
            raise ValueError(f'row {row}: the observation\'s category vocabulary differs from the batch')
        if v5.label_vocabulary.sha256 != columns['label_vocabulary_sha256']:
            raise ValueError(f'row {row}: the observation\'s label vocabulary differs from the batch')
        legal = v5.legal_action_mask
        if (len(legal) != mask.shape[1] or any(type(x) is not bool for x in legal)
                or not np.array_equal(mask[row], np.array(legal, dtype=np.bool_))):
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


def _file_name(partition, name):
    return ARRAY_PREFIX[partition] + name + FILE_SUFFIX


def _description(dtype, shape, data):
    return {'dtype': dtype, 'shape': list(shape), 'sha256': hashlib.sha256(data).hexdigest()}


def leftover_siblings(path):
    """Names of interrupted earlier writes to ``path``: siblings whose name starts with the literal prefix
    ``.<name>.writing-`` (no pattern matching on the destination's own characters)."""
    path = Path(path)
    prefix = '.' + path.name + WRITING_INFIX
    if not path.parent.is_dir():
        return []
    return sorted(p.name for p in path.parent.iterdir() if p.name.startswith(prefix))


def _write_file(file, data):
    with open(file, 'xb') as stream:
        stream.write(data)


def _manifest(batch):
    snapshot = batch._base
    rows = batch.v6_rows
    manifest = dict(
        schema_version=V6_CACHE_SCHEMA, batch_schema=V6_BATCH_SCHEMA, example_count=rows,
        declaration_sha256=batch.v6_declaration.v6_digest,
        category_vocabulary_sha256=batch.v6_category_vocabulary_sha256,
        label_vocabulary_sha256=batch.v6_label_vocabulary_sha256,
        layout=layout_payload(batch.v6_declaration), layout_sha256=batch.v6_layout_sha256,
        base_none=list(snapshot.base_none),
        base_arrays={name: _description(*record) for name, record in snapshot.base_arrays},
        base_json={name: json.loads(data) for name, data in snapshot.base_json},
        v5_static={name: json.loads(data) for name, data in snapshot.v5_static},
        v5_rows={name: json.loads(data) for name, data in snapshot.v5_rows},
        v5_arrays={name: _description(*record) for name, record in snapshot.v5_arrays},
        blocks={entry.array: _description(_STORED_DTYPES[entry.dtype], (rows, *entry.shape), data)
                for entry, (_, data) in zip(batch.v6_layout, batch._blocks)})
    manifest['metadata_sha256'] = _sha(manifest)
    return manifest


def write_v6_cache(path, batch):
    """Write one v6 store at ``path`` (which must not exist). Returns its manifest."""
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
    work.mkdir()
    try:
        manifest = _manifest(batch)
        snapshot = batch._base
        for partition, records in (('base_arrays', snapshot.base_arrays), ('v5_arrays', snapshot.v5_arrays)):
            for name, (_, _, data) in records:
                _write_file(work / _file_name(partition, name), data)
        for entry, (_, data) in zip(batch.v6_layout, batch._blocks):
            _write_file(work / (entry.array + FILE_SUFFIX), data)
        _write_file(work / V6_METADATA, _canonical(manifest) + b'\n')   # the manifest last
        if path.exists():
            raise FileExistsError(str(path))
        os.rename(work, path)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return manifest


def _unique_fields(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f'v6 store manifest repeats the field {key!r}')
        out[key] = value
    return out


def _exact_fields(value, expected, where):
    if type(value) is not dict:
        raise ValueError(f'{where} is a mapping')
    given, wanted = set(value), set(expected)
    if given != wanted:
        raise ValueError(f'{where} fields differ: undeclared {sorted(given - wanted)}, missing {sorted(wanted - given)}')


def _exact_int(value, where, low=0):
    if type(value) is not int or value < low:
        raise ValueError(f'{where} is an int of at least {low}, not {value!r}')
    return value


def _array_description(description, where, rows, *, dtype=None, shape=None):
    """(dtype, shape, sha256) of one manifest array entry, refused unless every part is exactly canonical."""
    _exact_fields(description, ('dtype', 'shape', 'sha256'), where)
    kind, given, digest = description['dtype'], description['shape'], description['sha256']
    if type(kind) is not str or not STORED_DTYPE.match(kind) or np.dtype(kind).str != kind:
        raise ValueError(f'{where} has no stored dtype: {kind!r}')
    if dtype is not None and kind != dtype:
        raise ValueError(f'{where} is declared {kind}, not {dtype}')
    if type(given) is not list or not 1 <= len(given) <= 8:
        raise ValueError(f'{where} shape is a list of one to eight dimensions')
    given = tuple(_exact_int(n, f'{where} shape') for n in given)
    if given[0] != rows:
        raise ValueError(f'{where} has {given[0]} rows, not {rows}')
    if shape is not None and given != tuple(shape):
        raise ValueError(f'{where} is declared shape {list(given)}, not {list(shape)}')
    if type(digest) is not str or not SHA256.match(digest):
        raise ValueError(f'{where} sha256 is 64 lowercase hex digits')
    return kind, given, digest


def _checked_bytes(file, sha256, size):
    """The file's bytes, read once, if they hash to ``sha256`` and hold exactly ``size`` bytes."""
    data = Path(file).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('v6 store bytes changed: ' + Path(file).name)
    if len(data) != size:
        raise ValueError(f'v6 store file {Path(file).name} holds {len(data)} bytes, not {size}')
    return data


def _read_array(path, file, description, where, rows, **canonical):
    dtype, shape, digest = _array_description(description, where, rows, **canonical)
    size = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    return dtype, shape, _checked_bytes(path / file, digest, size)


def read_v6_cache(path, declaration, *, category_vocabulary_sha256):
    """The ``V6Batch`` stored at ``path``, which must have been written under ``declaration`` and the category vocabulary
    ``category_vocabulary_sha256``."""
    _verified(declaration)
    path = Path(path)
    manifest = json.loads((path / V6_METADATA).read_bytes().decode('ascii'), object_pairs_hook=_unique_fields)
    _exact_fields(manifest, MANIFEST_FIELDS, 'the v6 store manifest')
    check = dict(manifest)
    if check.pop('metadata_sha256') != _sha(check) or manifest['schema_version'] != V6_CACHE_SCHEMA:
        raise ValueError('v6 store schema or metadata changed')
    if type(manifest['batch_schema']) is not str or manifest['batch_schema'] != V6_BATCH_SCHEMA:
        raise ValueError('v6 store batch schema differs: ' + repr(manifest['batch_schema']))
    if manifest['declaration_sha256'] != declaration.v6_digest:
        raise ValueError(f"{OTHER_DECLARATION}: store {manifest['declaration_sha256']}, given {declaration.v6_digest}")
    if manifest['category_vocabulary_sha256'] != category_vocabulary_sha256:
        raise ValueError(f"{OTHER_VOCABULARY}: store {manifest['category_vocabulary_sha256']}, "
                         f"given {category_vocabulary_sha256}")
    expected_layout = _canonical(layout_payload(declaration))
    if (_canonical(manifest['layout']) != expected_layout
            or manifest['layout_sha256'] != hashlib.sha256(expected_layout).hexdigest()):
        raise ValueError('v6 store layout differs from the declaration\'s')
    layout = store_layout(declaration)
    rows = _exact_int(manifest['example_count'], 'the v6 store row count', 1)

    # The complete expected field sets, derived here from the v5 contract and the declaration.
    none = manifest['base_none']
    if (type(none) is not list or any(type(n) is not str or n not in OPTIONAL_FIELDS for n in none)
            or none != [n for n in BASE_FIELDS if n in set(none)]):
        raise ValueError('v6 store base_none lists optional base fields once each, in field order')
    base_arrays = [n for n in BASE_FIELDS if n not in none and n not in JSON_FIELDS]
    for partition, expected in (('base_arrays', base_arrays), ('base_json', JSON_FIELDS), ('v5_static', V5_STATIC),
                                ('v5_rows', V5_ROWS), ('v5_arrays', V5_ARRAYS),
                                ('blocks', [e.array for e in layout])):
        _exact_fields(manifest[partition], expected, f'v6 store {partition}')
    static = manifest['v5_static']
    if (static['category_vocabulary_sha256'] != manifest['category_vocabulary_sha256']
            or static['label_vocabulary_sha256'] != manifest['label_vocabulary_sha256']):
        raise ValueError(f'{OTHER_VOCABULARY}: the v5 part was written under another vocabulary')

    # The exact file inventory: one file per array field, named from its partition, plus the manifest.
    files = ([_file_name('base_arrays', n) for n in base_arrays] + [_file_name('v5_arrays', n) for n in V5_ARRAYS]
             + [e.array + FILE_SUFFIX for e in layout])
    if len(set(files)) != len(files) or V6_METADATA in files:
        raise ValueError(OWNED_TWICE)
    inventory, expected = {p.name for p in path.iterdir()}, set(files) | {V6_METADATA}
    if inventory != expected:
        extra, missing = sorted(inventory - expected), sorted(expected - inventory)
        raise ValueError(f'v6 store file inventory differs from its layout: undeclared {extra}, missing {missing}')

    # Each file read once; the bytes checked are the bytes used.
    arrays = {}
    for partition, names in (('base_arrays', base_arrays), ('v5_arrays', V5_ARRAYS)):
        for name in names:
            shape = (rows, *v5_data.ARRAY_SHAPES[name]) if partition == 'v5_arrays' else None
            arrays[partition, name] = _read_array(path, _file_name(partition, name), manifest[partition][name],
                                                  f'v6 store {partition} {name}', rows, shape=shape)
    blocks = {}
    for entry in layout:
        dtype, shape, data = _read_array(path, entry.array + FILE_SUFFIX, manifest['blocks'][entry.array],
                                         f'v6 store block {entry.key}', rows, dtype=_STORED_DTYPES[entry.dtype],
                                         shape=(rows, *entry.shape))
        blocks[entry.key] = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)
    snapshot = _Snapshot(
        tuple(none),
        tuple((name, arrays['base_arrays', name]) for name in base_arrays),
        tuple((name, _json_record(manifest['base_json'][name], name)) for name in JSON_FIELDS),
        tuple((name, _json_record(static[name], name)) for name in V5_STATIC),
        tuple((name, _json_record(manifest['v5_rows'][name], name)) for name in V5_ROWS),
        tuple((name, arrays['v5_arrays', name]) for name in V5_ARRAYS))
    batch = V6Batch(_batch_from_snapshot(snapshot), declaration, blocks)

    # The result, not only the inputs.
    if batch.v6_category_vocabulary_sha256 != category_vocabulary_sha256:
        raise ValueError(f'{OTHER_VOCABULARY}: the reconstructed batch is bound to '
                         f'{batch.v6_category_vocabulary_sha256}, not {category_vocabulary_sha256}')
    if batch.v6_label_vocabulary_sha256 != manifest['label_vocabulary_sha256']:
        raise ValueError('the reconstructed batch is bound to another label vocabulary than its store')
    if (batch.v6_declaration.v6_digest != declaration.v6_digest or batch.v6_schema_version != V6_BATCH_SCHEMA
            or batch.v6_rows != rows):
        raise ValueError('the reconstructed batch differs from its store\'s declaration, schema or row count')
    if batch._base != snapshot:
        raise ValueError(NOT_CANONICAL)
    return batch


__all__ = ('V6_BATCH_SCHEMA', 'V6_CACHE_SCHEMA', 'V6_LAYOUT_SCHEMA', 'V6_METADATA', 'LayoutEntry', 'V6Batch',
           'store_layout', 'absent_blocks', 'layout_payload', 'layout_sha256', 'v6_batch_project_v5',
           'v6_batch_from_observations', 'write_v6_cache', 'read_v6_cache', 'leftover_siblings', 'BASE_FIELDS',
           'OPTIONAL_FIELDS', 'JSON_FIELDS', 'MANIFEST_FIELDS')
