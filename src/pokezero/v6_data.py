"""The v6 training carrier: a ``V6Batch`` (an owned, canonical snapshot of a validated v5 training batch plus the data
of each block a v6 declaration carries) and its store, a directory no v5 or v2 reader can open. Nothing produces or
consumes it yet: it is the carrier the later wiring fills, and every block stays DECLARED_ONLY.

**Store layout.** ``store_layout(declaration)`` lists, in declaration order, every block the declaration carries: a
block with an observation carrier (``v6_state``, ``v6_bag``, ``v6_slot_weights``) and no open field. Each entry names the
block, its array file, its element type and its per-row shape, all read from the descriptor. A block with an open field
is absent (listed by key). ``layout_sha256`` is the digest of the canonical serialised layout together with the
declaration's digest. Appending a block to a declaration appends one entry; no earlier entry moves.

**V6Batch.** ``V6Batch(base, declaration, blocks)`` validates and then OWNS everything it holds:

- the base, one explicit v5 ``TrainingBatch`` (``v5_columns`` set), is stored as a canonical snapshot under ONE
  committed field schema (``FIELD_SCHEMA``): a row per field with its kind and, for arrays, its shape pattern in the row
  count. At construction and in the writer, one validator (``_admit``) built from that table admits every field: arrays
  of an admitted dtype and exact shape as immutable bytes; tuple-backed array fields converted only when every element
  is proven exact (integers never through float); strings as JSON strings of Unicode scalar values; row metadata as
  exactly B records. The reader admits the JSON fields through ``_admit`` and enforces the array schema itself from the
  same table (``_array_description``, ``_checked_bytes``, ``_check_bool_bytes``: dtype, shape, checksum and bool
  bytes), before the one full validation of the batch built from those bytes. The COMPLETE snapshot is then validated ONCE through the full ``TrainingBatch``
  constructor. ``v6_base`` then builds a fresh ``TrainingBatch`` from the validated snapshot on every access WITHOUT
  re-running the constructor's checks (fresh read-only headers over the owned immutable bytes, freshly decoded JSON),
  through a path private to a validated snapshot (``_trusted_batch``; never a caller flag). Nothing a caller still
  holds and no file on disk can change a constructed batch. A batch read from a store holds the checked file bytes
  themselves as its snapshot, validated once, with no second copy of the base and v5 sidecar arrays (the v6 block
  arrays are copied into the batch's own block bytes);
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
canonical). The declaration and category vocabulary are bound to the CALLER; the label vocabulary and row count only to
the manifest, so the later training-admission change must supply or compare those two.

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

FIELD_REFUSAL = 'a v6 batch field holds exactly what its schema row admits'

# ---- The committed field schema ----------------------------------------------------------------------------------
# One row per field of the v5 batch the carrier holds: where it lives, its kind and, for arrays, its shape as a pattern
# in the row count B and known constants. Array kinds admit exactly these dtypes (int32 device and int64 reference
# integers; float32 device and float64 reference floats for every continuous field, never an integer array) and are
# stored as raw files. A tuple-backed array field admits, per element, exactly the scalar types of SCALAR_TYPES (tested
# with ``type(x) is``, never isinstance; anything else is refused before any conversion) and is converted to its tuple
# dtype only when every element is proven exact. JSON kinds are stored as canonical JSON of plain values whose strings
# are exactly str or numpy.str_ holding Unicode scalar values. "none" fields must be None; an optional field may be None.
ARRAY_DTYPES = MappingProxyType({'bool': ('|b1',), 'int': ('<i4', '<i8'), 'float': ('<f4', '<f8'), 'real': ('<f4', '<f8')})
TUPLE_DTYPE = MappingProxyType({'bool': '|b1', 'int': '<i8', 'float': '<f8', 'real': '<f8'})
_NUMBERS = (int, float, np.int32, np.int64, np.float32, np.float64)
SCALAR_TYPES = MappingProxyType({'bool': (bool, np.bool_), 'int': (int, np.int32, np.int64), 'float': _NUMBERS,
                                 'real': _NUMBERS, 'str': (str, np.str_)})
JSON_KINDS = ('str', 'record', 'str_rows', 'opt_str_rows', 'records', 'opt_records')
B = 'B'


class FieldSchema(NamedTuple):
    partition: str    # 'base' (a TrainingBatch field) or 'v5_static' / 'v5_rows' / 'v5_arrays' (a v5 column)
    name: str
    kind: str         # an ARRAY_DTYPES key, a JSON_KINDS entry, or 'none'
    shape: tuple      # array kinds: the shape pattern ('B' is the row count); () otherwise
    optional: bool = False


def _rows(partition, kind, names, shape=(B,), optional=False):
    return tuple(FieldSchema(partition, name, kind, shape, optional) for name in names)


FIELD_SCHEMA = (
    FieldSchema('base', 'categorical_ids', 'int', (B, 1, 29, 41)),
    FieldSchema('base', 'numeric_features', 'float', (B, 1, 29, 132)),
    FieldSchema('base', 'token_type_ids', 'int', (B, 1, 29)),
    FieldSchema('base', 'attention_mask', 'bool', (B, 1, 29)),
    FieldSchema('base', 'history_mask', 'bool', (B, 1)),
    FieldSchema('base', 'legal_action_mask', 'bool', (B, 9)),
    FieldSchema('base', 'action_indices', 'int', (B,)),
    *_rows('base', 'real', ('rewards', 'returns', 'value_estimates')),
    FieldSchema('base', 'value_estimate_mask', 'bool', (B,)),
    FieldSchema('base', 'ppo_advantages', 'real', (B,)),
    FieldSchema('base', 'ppo_advantage_mask', 'bool', (B,)),
    FieldSchema('base', 'ppo_value_targets', 'real', (B,)),
    FieldSchema('base', 'ppo_value_target_mask', 'bool', (B,)),
    FieldSchema('base', 'opponent_action_indices', 'int', (B,)),
    FieldSchema('base', 'opponent_action_mask', 'bool', (B,)),
    FieldSchema('base', 'action_probabilities', 'real', (B,)),
    FieldSchema('base', 'action_probability_mask', 'bool', (B,)),
    FieldSchema('base', 'training_weights', 'real', (B,)),
    FieldSchema('base', 'battle_ids', 'str_rows', ()),
    FieldSchema('base', 'seeds', 'int', (B,)),
    FieldSchema('base', 'format_ids', 'str_rows', ()),
    FieldSchema('base', 'player_ids', 'str_rows', ()),
    FieldSchema('base', 'turn_indices', 'int', (B,)),
    FieldSchema('base', 'terminal_capped', 'bool', (B,)),
    FieldSchema('base', 'step_metadata', 'records', ()),
    *_rows('base', 'none', ('row_categorical_ids', 'row_numeric_features', 'row_token_type_ids', 'row_attention_mask',
                            'window_row_indices'), ()),
    FieldSchema('base', 'search_policy_targets', 'real', (B, 9), True),
    FieldSchema('base', 'search_policy_target_mask', 'bool', (B,), True),
    FieldSchema('base', 'search_value_targets', 'real', (B,), True),
    FieldSchema('base', 'search_value_target_mask', 'bool', (B,), True),
    *_rows('v5_static', 'str', ('schema', 'observation_schema', 'category_vocabulary_sha256', 'label_vocabulary_sha256',
                                'source_binding_sha256'), ()),
    FieldSchema('v5_static', 'label_vocabulary', 'record', ()),
    FieldSchema('v5_rows', 'addresses', 'records', ()),
    *_rows('v5_rows', 'str_rows', ('source_frame_sha256', 'terminal_status', 'search_status'), ()),
    FieldSchema('v5_rows', 'search_refusal', 'opt_str_rows', ()),
    FieldSchema('v5_rows', 'root_improvement_records', 'opt_records', ()),
    FieldSchema('v5_rows', 'terminal_source_sha256', 'opt_str_rows', ()),
    FieldSchema('v5_arrays', 'opponent_semantic_action_targets', 'int', (B,)),
    FieldSchema('v5_arrays', 'opponent_semantic_action_target_mask', 'bool', (B,)),
    FieldSchema('v5_arrays', 'hidden_set_targets', 'real', (B, 6, 64)),
    FieldSchema('v5_arrays', 'hidden_set_target_mask', 'bool', (B, 6)),
    FieldSchema('v5_arrays', 'hidden_set_species', 'int', (B, 6)),
    FieldSchema('v5_arrays', 'survival_targets', 'real', (B, 12)),
    FieldSchema('v5_arrays', 'final_hp_targets', 'real', (B, 12)),
    FieldSchema('v5_arrays', 'pokemon_end_target_mask', 'bool', (B, 12)),
    FieldSchema('v5_arrays', 'outcome_targets', 'real', (B,)),
    FieldSchema('v5_arrays', 'outcome_target_mask', 'bool', (B,)),
    FieldSchema('v5_arrays', 'privileged_view_mask', 'bool', (B,)),
    FieldSchema('v5_arrays', 'privileged_categorical_ids', 'int', (B, 1, 29, 41)),
    FieldSchema('v5_arrays', 'privileged_numeric_features', 'float', (B, 1, 29, 132)),
    FieldSchema('v5_arrays', 'privileged_token_type_ids', 'int', (B, 1, 29)),
    FieldSchema('v5_arrays', 'privileged_attention_mask', 'bool', (B, 1, 29)),
)
SCHEMA = MappingProxyType({(f.partition, f.name): f for f in FIELD_SCHEMA})
BASE_FIELDS = tuple(f.name for f in FIELD_SCHEMA if f.partition == 'base')
BASE_ARRAY_FIELDS = tuple(f.name for f in FIELD_SCHEMA if f.partition == 'base' and f.kind in ARRAY_DTYPES)
BASE_JSON_FIELDS = tuple(f.name for f in FIELD_SCHEMA if f.partition == 'base' and f.kind in JSON_KINDS)
NONE_FIELDS = frozenset(f.name for f in FIELD_SCHEMA if f.partition == 'base' and f.kind == 'none')
OPTIONAL_FIELDS = frozenset(f.name for f in FIELD_SCHEMA if f.partition == 'base' and f.optional) | NONE_FIELDS
V5_STATIC = tuple(f.name for f in FIELD_SCHEMA if f.partition == 'v5_static')
V5_ROWS = tuple(f.name for f in FIELD_SCHEMA if f.partition == 'v5_rows')
V5_ARRAYS = tuple(f.name for f in FIELD_SCHEMA if f.partition == 'v5_arrays')
ARRAY_PREFIX = {'base_arrays': 'base__', 'v5_arrays': 'v5__'}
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
def _scalar_text(value, where):
    """``value`` as a str of Unicode scalar values (no lone surrogate), or refused. Only an exact str or numpy.str_ is
    admitted (``type(x) is``): a str subclass such as a str Enum is refused before any conversion."""
    if type(value) not in SCALAR_TYPES['str']:
        raise TypeError(f'{FIELD_REFUSAL}: {where} is a {type(value).__name__}, not a str')
    value = str.__str__(value)
    if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError(f'{FIELD_REFUSAL}: {where} holds a surrogate code point, not a Unicode scalar value')
    return value


def _plain(value, where):
    """``value`` as plain JSON data (str-keyed dict, list, str, int, bool, finite float, None) whose strings, keys
    included, are Unicode scalar values; anything else refused."""
    kind = type(value)
    if value is None or kind in (bool, int):
        return value
    if kind in SCALAR_TYPES['str']:
        return _scalar_text(value, where)
    if kind in (float, np.float64):
        value = float(value)   # exact: a float64 is a Python float
        if not math.isfinite(value):
            raise ValueError(f'{where}: metadata numbers are finite')
        return value
    if kind in (dict, MappingProxyType):
        if any(type(key) is not str for key in value):
            raise TypeError(f'{where}: metadata mappings have str keys')
        return {_scalar_text(key, f'{where} key'): _plain(item, f'{where}.{key}') for key, item in value.items()}
    if kind in (tuple, list):
        return [_plain(item, f'{where}[{index}]') for index, item in enumerate(value)]
    raise TypeError(f'{where}: a v6 batch holds only plain JSON metadata, not {kind.__name__}')


def _shape(field, rows):
    return tuple(rows if part == B else part for part in field.shape)


def _exact_leaf(kind, leaf, where):
    """The Python value of one tuple element, refused BEFORE any conversion unless its exact type is admitted for the
    field's kind (``SCALAR_TYPES``); each admitted conversion below is exact."""
    scalar = type(leaf)
    if scalar not in SCALAR_TYPES[kind]:
        raise TypeError(f'{FIELD_REFUSAL}: {where} holds a {scalar.__name__} in a {kind} field')
    if scalar in (bool, np.bool_):
        return bool(leaf)
    if scalar in (int, np.int32, np.int64):
        return int(leaf)
    return float(leaf)   # float, float32 or float64: exact in float64


def _leaves(value, shape, depth, out, kind, where):
    if depth == len(shape):
        out.append(_exact_leaf(kind, value, where))
        return
    if type(value) is np.ndarray:   # an array inside a tuple: only the dtypes of the kind's admitted NumPy scalars
        if value.dtype.str not in {np.dtype(t).str for t in SCALAR_TYPES[kind] if issubclass(t, np.generic)}:
            raise TypeError(f'{FIELD_REFUSAL}: {where} holds a {value.dtype.str} array in a {kind} field')
        value = list(value)   # elements keep their exact NumPy scalar type for _exact_leaf
    if type(value) not in (tuple, list) or len(value) != shape[depth]:
        raise ValueError(f'{FIELD_REFUSAL}: {where} is not a sequence of {shape[depth]} at depth {depth}')
    for item in value:
        _leaves(item, shape, depth + 1, out, kind, where)


def _same(back, original):
    if type(back) is float and type(original) is float and math.isnan(back) and math.isnan(original):
        return True
    return back == original and type(back) is type(original) or (type(back) is float and type(original) is int
                                                                  and back == original)


def _check_bool_bytes(dtype, data, where):
    """A bool array's bytes must each be 0 or 1 (checked without copying)."""
    if dtype == '|b1' and data and int(np.frombuffer(data, np.uint8).max()) > 1:
        raise ValueError(f'{FIELD_REFUSAL}: {where} holds a bool byte other than 0 or 1')


def _array_record(field, value, rows, where):
    """(dtype, shape, bytes) of one array field: an array of an admitted dtype and exactly the field's shape, or a
    tuple-backed value converted to the field's tuple dtype only when every element is proven exact."""
    shape = _shape(field, rows)
    if type(value) is np.ndarray:
        dtype = value.dtype.str
        if dtype not in ARRAY_DTYPES[field.kind]:
            raise TypeError(f'{FIELD_REFUSAL}: {where} is {dtype}; a {field.kind} field is one of '
                            f'{list(ARRAY_DTYPES[field.kind])}')
        if value.shape != shape:
            raise ValueError(f'{FIELD_REFUSAL}: {where} has shape {value.shape}, not {shape}')
        data = np.ascontiguousarray(value).tobytes()
        _check_bool_bytes(dtype, data, where)
        return dtype, shape, data
    if type(value) not in (tuple, list):
        raise TypeError(f'{FIELD_REFUSAL}: {where} is a {type(value).__name__}, not an array or a sequence')
    leaves = []
    _leaves(value, shape, 0, leaves, field.kind, where)
    dtype = TUPLE_DTYPE[field.kind]
    if dtype == '<i8' and any(not -2 ** 63 <= leaf < 2 ** 63 for leaf in leaves):
        raise ValueError(f'{FIELD_REFUSAL}: {where} holds an integer outside int64')
    array = np.array(leaves, dtype=np.dtype(dtype)).reshape(shape)
    if not all(_same(back, original) for back, original in zip(array.ravel().tolist(), leaves)):
        raise ValueError(f'{FIELD_REFUSAL}: {where} cannot be stored as {dtype} without changing a value')
    return dtype, shape, array.tobytes()


_ROW_ITEM = {'str_rows': (str,), 'opt_str_rows': (str, type(None)), 'records': (dict, MappingProxyType),
             'opt_records': (dict, MappingProxyType, type(None))}


def _json_record(field, value, rows, where):
    """Canonical JSON bytes of one JSON field: its container checked against the field's kind and row count, every
    element copied by ``_plain`` with its exact type."""
    kind = field.kind
    if kind == 'str':
        _scalar_text(value, where)
    elif kind == 'record':
        if type(value) not in (dict, MappingProxyType):
            raise TypeError(f'{FIELD_REFUSAL}: {where} is a {type(value).__name__}, not a mapping')
    else:
        if type(value) not in (tuple, list) or len(value) != rows:
            raise ValueError(f'{FIELD_REFUSAL}: {where} is not a sequence of exactly {rows} rows')
        allowed = _ROW_ITEM[kind]
        for index, item in enumerate(value):
            if not ((item is None and type(None) in allowed) or (str in allowed and type(item) in SCALAR_TYPES['str'])
                    or (type(item) in allowed and type(item) is not type(None) and type(item) is not str)):
                raise TypeError(f'{FIELD_REFUSAL}: {where}[{index}] is a {type(item).__name__} in a {kind} field')
    return _canonical(_plain(value, where))   # exact: strings are Unicode scalar values, so the encoding is injective


def _admit(field, value, rows, where=None):
    """The ONE field validator: the canonical record of ``value`` under its schema row, or refused."""
    where = where or field.name
    if field.kind == 'none':
        if value is not None:
            raise ValueError(f'{FIELD_REFUSAL}: {where} must be None')
        return None
    if value is None:
        if not field.optional:
            raise ValueError(f'{FIELD_REFUSAL}: {where} is required')
        return None
    if field.kind in ARRAY_DTYPES:
        return _array_record(field, value, rows, where)
    return _json_record(field, value, rows, where)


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
    """The canonical snapshot of a v5 batch: every field admitted by its schema row; a field without a row refuses."""
    names = {f.name for f in fields(TrainingBatch)} - {'v5_columns'}
    if names != set(BASE_FIELDS):
        raise ValueError(f'{FIELD_REFUSAL}: TrainingBatch fields without a schema row: {sorted(names - set(BASE_FIELDS))}')
    columns = batch.v5_columns
    if not hasattr(columns, 'keys') or set(columns.keys()) != {*V5_STATIC, *V5_ROWS, *V5_ARRAYS}:
        raise ValueError('exact explicit v5 sidecar columns required')
    actions = batch.action_indices   # the row count, before any field is admitted against it
    if actions is None or not hasattr(actions, '__len__'):
        raise ValueError(f'{FIELD_REFUSAL}: action_indices is required')
    rows = len(actions)
    none, arrays, plain = [], [], []
    for name in BASE_FIELDS:
        record = _admit(SCHEMA['base', name], getattr(batch, name), rows)
        if record is None:
            none.append(name)
        elif name in BASE_JSON_FIELDS:
            plain.append((name, record))
        else:
            arrays.append((name, record))
    return _Snapshot(tuple(none), tuple(arrays), tuple(plain),
                     tuple((name, _admit(SCHEMA['v5_static', name], columns[name], rows)) for name in V5_STATIC),
                     tuple((name, _admit(SCHEMA['v5_rows', name], columns[name], rows)) for name in V5_ROWS),
                     tuple((name, _admit(SCHEMA['v5_arrays', name], columns[name], rows)) for name in V5_ARRAYS))


def _columns(snapshot):
    """The v5 columns of a snapshot: one namespace, each name filled once from its own partition."""
    columns = {}
    for name, data in (*snapshot.v5_static, *snapshot.v5_rows):
        columns[name] = json.loads(data)
    for name, record in snapshot.v5_arrays:
        columns[name] = _array_view(record)
    return MappingProxyType(columns)


def _snapshot_values(snapshot):
    """Fresh field values of a snapshot: read-only array headers over the owned bytes, freshly decoded JSON."""
    values = {name: None for name in snapshot.base_none}
    values.update((name, json.loads(data)) for name, data in snapshot.base_json)
    values.update((name, _array_view(record)) for name, record in snapshot.base_arrays)
    values['v5_columns'] = _columns(snapshot)
    return values


def _batch_from_snapshot(snapshot):
    """A fresh TrainingBatch from a snapshot, through the full constructor (which runs every v5 check)."""
    return TrainingBatch(**_snapshot_values(snapshot))


_VALIDATED = object()   # module-private: only _validate_snapshot creates a _ValidatedSnapshot


class _ValidatedSnapshot:
    """A snapshot that has passed the full TrainingBatch constructor once. Private: the only way to make one is
    ``_validate_snapshot``; the only way to read it fast is ``_trusted_batch``. Its parts are immutable bytes and
    tuples, so it can be shared by every access without exposing mutable state."""
    __slots__ = ('snapshot',)

    def __init__(self, token, snapshot):
        if token is not _VALIDATED or type(snapshot) is not _Snapshot:
            raise TypeError('a validated snapshot is made only by validating it')
        object.__setattr__(self, 'snapshot', snapshot)

    def __setattr__(self, name, value):
        raise AttributeError('a validated snapshot is immutable')


def _validate_snapshot(snapshot):
    """(validated snapshot, the TrainingBatch the full constructor built from it). The ONE validation of a snapshot."""
    owned = _batch_from_snapshot(snapshot)
    return _ValidatedSnapshot(_VALIDATED, snapshot), owned


def _trusted_batch(validated):
    """A fresh TrainingBatch from a validated snapshot WITHOUT re-validating: fresh read-only array headers over the
    owned immutable bytes and freshly decoded JSON, assembled as the constructor would. Refused for anything that is
    not a validated snapshot (there is no caller flag)."""
    if type(validated) is not _ValidatedSnapshot:
        raise TypeError('the fast rebuild reads only a validated snapshot')
    batch = object.__new__(TrainingBatch)
    for name, value in _snapshot_values(validated.snapshot).items():
        object.__setattr__(batch, name, value)
    return batch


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
        validated, owned = _validate_snapshot(_snapshot_batch(base))   # validated ONCE, by the full constructor
        self._finish(validated, owned, declaration, blocks, schema_version)

    @classmethod
    def _from_read_snapshot(cls, snapshot, declaration, blocks):
        """Private: a batch that holds a reader's snapshot (the checked file bytes) as its own, after the one full
        validation; no second copy of the arrays."""
        validated, owned = _validate_snapshot(snapshot)
        batch = object.__new__(cls)
        batch._finish(validated, owned, declaration, blocks, V6_BATCH_SCHEMA)
        return batch

    def _finish(self, validated, owned, declaration, blocks, schema_version):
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
        for name, value in (('_base', validated), ('_declaration', declaration), ('_blocks', stored), ('_rows', rows),
                            ('_category_vocabulary', owned.v5_columns['category_vocabulary_sha256']),
                            ('_label_vocabulary', owned.v5_columns['label_vocabulary_sha256'])):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('a v6 batch is immutable')

    def __delattr__(self, name):
        raise AttributeError('a v6 batch is immutable')

    @property
    def v6_base(self):
        """A fresh v5 TrainingBatch from the owned snapshot, validated once at construction: fresh read-only headers
        over the owned bytes and freshly decoded JSON, without re-running the constructor's checks."""
        return _trusted_batch(self._base)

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
        if type(self) is not V6Batch or type(self._base) is not _ValidatedSnapshot:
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


def _check_snapshot(snapshot, rows):
    """Every record of a snapshot re-admitted by the one validator (as the reader will), before anything is written."""
    for partition, schema_partition, records in (
            ('base_arrays', 'base', snapshot.base_arrays), ('v5_arrays', 'v5_arrays', snapshot.v5_arrays),
            ('base_json', 'base', snapshot.base_json), ('v5_static', 'v5_static', snapshot.v5_static),
            ('v5_rows', 'v5_rows', snapshot.v5_rows)):
        for name, record in records:
            field = SCHEMA[schema_partition, name]
            value = _array_view(record) if field.kind in ARRAY_DTYPES else json.loads(record)
            if _admit(field, value, rows, f'{partition} {name}') != record:
                raise ValueError(f'{FIELD_REFUSAL}: {partition} {name} is not canonical')


def _manifest(batch):
    snapshot = batch._base.snapshot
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
        _check_snapshot(batch._base.snapshot, batch.v6_rows)
        manifest = _manifest(batch)
        snapshot = batch._base.snapshot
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


def _array_description(description, where, *, dtypes, shape):
    """(dtype, shape, sha256) of one manifest array entry, refused unless its dtype is one ``dtypes`` admits and its
    shape is exactly ``shape`` (both derived here, never read from the store)."""
    _exact_fields(description, ('dtype', 'shape', 'sha256'), where)
    kind, given, digest = description['dtype'], description['shape'], description['sha256']
    if type(kind) is not str or kind not in dtypes:
        raise ValueError(f'{FIELD_REFUSAL}: {where} is declared {kind!r}, not one of {list(dtypes)}')
    if type(given) is not list:
        raise ValueError(f'{where} shape is a list')
    given = tuple(_exact_int(n, f'{where} shape') for n in given)
    if given != tuple(shape):
        raise ValueError(f'{FIELD_REFUSAL}: {where} is declared shape {list(given)}, not {list(shape)}')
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


def _read_array(path, file, description, where, **canonical):
    dtype, shape, digest = _array_description(description, where, **canonical)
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
            or none != [n for n in BASE_FIELDS if n in set(none)] or not NONE_FIELDS <= set(none)):
        raise ValueError('v6 store base_none lists optional base fields once each, in field order')
    base_arrays = [n for n in BASE_ARRAY_FIELDS if n not in none]
    base_json = [n for n in BASE_JSON_FIELDS if n not in none]
    for partition, expected in (('base_arrays', base_arrays), ('base_json', base_json), ('v5_static', V5_STATIC),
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

    # Each file read once; the bytes checked are the bytes used; every field admitted by its schema row.
    arrays = {}
    for partition, schema_partition, names in (('base_arrays', 'base', base_arrays), ('v5_arrays', 'v5_arrays', V5_ARRAYS)):
        for name in names:
            field = SCHEMA[schema_partition, name]
            where = f'v6 store {partition} {name}'
            # dtype and shape admitted here from the schema row, the bool bytes by the same check as construction, and
            # the rest by the one full validation of the batch built from these bytes.
            arrays[partition, name] = _read_array(path, _file_name(partition, name), manifest[partition][name], where,
                                                  dtypes=ARRAY_DTYPES[field.kind], shape=_shape(field, rows))
            _check_bool_bytes(arrays[partition, name][0], arrays[partition, name][2], where)
    blocks = {}
    for entry in layout:
        dtype, shape, data = _read_array(path, entry.array + FILE_SUFFIX, manifest['blocks'][entry.array],
                                         f'v6 store block {entry.key}', dtypes=(_STORED_DTYPES[entry.dtype],),
                                         shape=(rows, *entry.shape))
        blocks[entry.key] = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape)

    def admitted(partition, schema_partition, name):
        return _admit(SCHEMA[schema_partition, name], manifest[partition][name], rows, f'v6 store {partition} {name}')
    snapshot = _Snapshot(
        tuple(none),
        tuple((name, arrays['base_arrays', name]) for name in base_arrays),
        tuple((name, admitted('base_json', 'base', name)) for name in base_json),
        tuple((name, admitted('v5_static', 'v5_static', name)) for name in V5_STATIC),
        tuple((name, admitted('v5_rows', 'v5_rows', name)) for name in V5_ROWS),
        tuple((name, arrays['v5_arrays', name]) for name in V5_ARRAYS))
    batch = V6Batch._from_read_snapshot(snapshot, declaration, blocks)   # holds the read bytes; one validation

    # The result, not only the inputs.
    if batch.v6_category_vocabulary_sha256 != category_vocabulary_sha256:
        raise ValueError(f'{OTHER_VOCABULARY}: the reconstructed batch is bound to '
                         f'{batch.v6_category_vocabulary_sha256}, not {category_vocabulary_sha256}')
    if batch.v6_label_vocabulary_sha256 != manifest['label_vocabulary_sha256']:
        raise ValueError('the reconstructed batch is bound to another label vocabulary than its store')
    if batch.v6_declaration.v6_digest != declaration.v6_digest:
        raise ValueError(f'{OTHER_DECLARATION}: the reconstructed batch is bound to {batch.v6_declaration.v6_digest}')
    if batch.v6_schema_version != V6_BATCH_SCHEMA:
        raise ValueError('the reconstructed batch has another batch schema than its store')
    if batch.v6_rows != rows:
        raise ValueError(f'the reconstructed batch has {batch.v6_rows} rows, its store {rows}')
    if _canonical_form(_trusted_batch(batch._base), rows) != _canonical_form_of_snapshot(snapshot):
        raise ValueError(NOT_CANONICAL)
    return batch


def _canonical_form(batch, rows):
    """The canonical form of a batch without copying its arrays: JSON records re-admitted by the one validator, and
    for each array its dtype, shape and a read-only byte view."""
    form = []
    for name in BASE_FIELDS:
        value = getattr(batch, name)
        if value is None or name in BASE_JSON_FIELDS:
            form.append((name, None if value is None else _admit(SCHEMA['base', name], value, rows)))
        else:
            array = np.asarray(value)
            form.append((name, (array.dtype.str, array.shape, _bytes_view(array))))
    columns = batch.v5_columns
    for partition in ('v5_static', 'v5_rows'):
        for name in (V5_STATIC if partition == 'v5_static' else V5_ROWS):
            form.append((name, _admit(SCHEMA[partition, name], columns[name], rows)))
    for name in V5_ARRAYS:
        array = np.asarray(columns[name])
        form.append((name, (array.dtype.str, array.shape, _bytes_view(array))))
    return form


def _canonical_form_of_snapshot(snapshot):
    records = dict((name, None) for name in snapshot.base_none)
    records.update(snapshot.base_json)
    records.update((name, (d, tuple(sh), memoryview(b))) for name, (d, sh, b) in snapshot.base_arrays)
    form = [(name, records[name]) for name in BASE_FIELDS]
    form += list(snapshot.v5_static) + list(snapshot.v5_rows)
    form += [(name, (d, tuple(sh), memoryview(b))) for name, (d, sh, b) in snapshot.v5_arrays]
    return form


def _bytes_view(array):
    """A read-only byte view of a contiguous array (no copy); a non-contiguous array is copied."""
    return memoryview(np.ascontiguousarray(array)).cast('B')


__all__ = ('V6_BATCH_SCHEMA', 'V6_CACHE_SCHEMA', 'V6_LAYOUT_SCHEMA', 'V6_METADATA', 'LayoutEntry', 'V6Batch',
           'store_layout', 'absent_blocks', 'layout_payload', 'layout_sha256', 'v6_batch_project_v5',
           'v6_batch_from_observations', 'write_v6_cache', 'read_v6_cache', 'leftover_siblings', 'FieldSchema',
           'FIELD_SCHEMA', 'ARRAY_DTYPES', 'TUPLE_DTYPE', 'SCALAR_TYPES', 'JSON_KINDS', 'BASE_FIELDS', 'OPTIONAL_FIELDS',
           'MANIFEST_FIELDS')
