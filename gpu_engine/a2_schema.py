"""The one record schema of the December observation-parity check: written by the runner, read by the evaluator.

Three parts, no framework:
- a strict JSON codec: canonical writing; reading rejects duplicate keys, non-finite numbers, and (through the
  record specs) booleans posing as integers, malformed digests, unexpected nulls and unknown or missing fields, BEFORE
  any value is converted to a dict or set by a consumer;
- explicit specs of the record kinds (`SPECS`), checked on write and on read by the same function (`check`);
- the compact lossless view store: W and P are kept as exact sparse deltas from the D tensors already persisted in
  each unit's shard (one tensor store, no second copy), each bound by the digest of the reader's actual tensors.

Imports numpy only (no reader, encoder, engine or simulator module).
"""
import hashlib
import json
import math
import re

import numpy as np

SCHEMA_VERSION = 2
SHA256 = re.compile(r'^[0-9a-f]{64}$')

# Boundary kinds per observer seat (design v2 section 1c; applicability amendment B).
BOUNDARY_KINDS = ('PR', 'PW', 'NT', 'NS', 'PD')
# Row classes: a closed table. Anything else is refused.
CLASSES = ('COMPARED', 'WAITING', 'TERMINAL', 'STOPPED', 'POST_DIVERGENCE', 'OWNERSHIP_DIFF', 'W_REFUSED',
           'P_REFUSED', 'D_ERROR', 'GAME_IDENTITY_REFUSED')
ROUTES = ('declared', 'literal_L3', 'custom_P', 'guard_d_only')
READERS = ('D', 'W', 'P')
# The view fields every reader's view carries; P carries 23 tokens, D and W 29 (token-shaped fields).
VIEW_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
               'switch_targets')
TOKEN_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask')
VIEW_DTYPES = dict(numeric_features=np.float32, categorical_ids=np.int32, token_type_ids=np.int32,
                   attention_mask=np.bool_, legal_action_mask=np.bool_, switch_targets=np.int32)


class SchemaError(ValueError):
    """A record that does not match its spec. `code` names the failure, `path` the field."""

    def __init__(self, code, path, detail=''):
        super().__init__(f'{code} at {path}: {detail}' if detail else f'{code} at {path}')
        self.code, self.path, self.detail = code, path, detail


# ---------------------------------------------------------------------------------------------------------------
# Codec.

def dumps(record):
    """One canonical JSON line (sorted keys, compact, ASCII, no NaN) with its newline."""
    return json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n'


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise SchemaError('DUPLICATE_KEY', key)
        out[key] = value
    return out


def _constant(name):
    raise SchemaError('NON_FINITE', name)


def loads(line):
    """One JSON value from one line, rejecting duplicate keys and NaN/Infinity."""
    return json.loads(line, object_pairs_hook=_pairs, parse_constant=_constant)


# ---------------------------------------------------------------------------------------------------------------
# Specs. A spec is one of:
#   'int' (never a bool), 'nat' (int >= 0), 'bool', 'str', 'sha256', 'num' (finite int or float, never a bool),
#   'any' (any JSON value, checked elsewhere), ('enum', values), ('opt', spec), ('list', spec),
#   ('tuple', spec, ...), ('map', spec) (string keys), or a dict {field: spec} (exact field set).

def check(spec, value, path='$'):
    """Raise SchemaError unless value matches spec; returns value."""
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise SchemaError('TYPE', path, 'object required')
        missing = sorted(set(spec) - set(value))
        extra = sorted(set(value) - set(spec))
        if missing:
            raise SchemaError('MISSING_FIELD', f'{path}.{missing[0]}')
        if extra:
            raise SchemaError('UNKNOWN_FIELD', f'{path}.{extra[0]}')
        for key, sub in spec.items():
            check(sub, value[key], f'{path}.{key}')
        return value
    if isinstance(spec, tuple):
        head = spec[0]
        if head == 'opt':
            return value if value is None else check(spec[1], value, path)
        if value is None:
            raise SchemaError('NULL', path)
        if head == 'enum':
            if value not in spec[1]:
                raise SchemaError('ENUM', path, repr(value))
            return value
        if head == 'list':
            if not isinstance(value, list):
                raise SchemaError('TYPE', path, 'list required')
            for i, item in enumerate(value):
                check(spec[1], item, f'{path}[{i}]')
            return value
        if head == 'tuple':
            if not isinstance(value, list) or len(value) != len(spec) - 1:
                raise SchemaError('TYPE', path, f'list of {len(spec) - 1} required')
            for i, (sub, item) in enumerate(zip(spec[1:], value)):
                check(sub, item, f'{path}[{i}]')
            return value
        if head == 'map':
            if not isinstance(value, dict):
                raise SchemaError('TYPE', path, 'object required')
            for key, item in value.items():
                check(spec[1], item, f'{path}.{key}')
            return value
        raise ValueError(f'bad spec {spec!r}')
    if value is None and spec != 'any':
        raise SchemaError('NULL', path)
    if spec == 'any':
        return value
    if spec == 'bool':
        if not isinstance(value, bool):
            raise SchemaError('TYPE', path, 'bool required')
    elif spec in ('int', 'nat'):
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaError('TYPE', path, 'integer required')
        if spec == 'nat' and value < 0:
            raise SchemaError('RANGE', path, 'non-negative integer required')
    elif spec == 'num':
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SchemaError('TYPE', path, 'finite number required')
    elif spec == 'str':
        if not isinstance(value, str):
            raise SchemaError('TYPE', path, 'string required')
    elif spec == 'sha256':
        if not isinstance(value, str) or not SHA256.match(value):
            raise SchemaError('DIGEST', path, repr(value)[:80])
    else:
        raise ValueError(f'bad spec {spec!r}')
    return value


_SIM = {'requested': 'bool', 'wait': 'bool', 'force_switch': 'bool', 'kind': ('enum', ('none', 'wait', 'force_switch',
                                                                                       'active')),
        'legal': ('list', 'str'), 'request_sha256': ('opt', 'sha256')}
# The collector's own record for this seat at this boundary (None on a boundary with no D advance).
_FRAMES = {'requested': 'bool', 'policy_valid': 'bool', 'actor_finite': 'bool', 'trainable': 'bool',
           'errors': 'nat', 'request_refused': 'bool', 'action': 'int', 'engine_action': 'int', 'advanced': 'bool',
           'turn': 'int', 'semantic_mask': 'bool', 'hidden_mask_any': 'bool', 'rows_emitted': 'nat'}
_BOOK = {'status': 'str', 'bad': 'bool', 'refused_boundaries': ('opt', 'nat')}
_READER = {'present': 'bool', 'sha256': ('opt', 'sha256'), 'refusal': ('opt', 'any'),
           # The reader's own ingestion ledger up to this boundary (cumulative, per owner): the digest of the
           # ordered owner-channel prefix it consumed, its line count, its request count and the line positions of
           # those requests in the prefix, and where the prefix came from (the captured client stream only).
           'ingest': ('opt', {'prefix_sha256': 'sha256', 'lines': 'nat', 'requests': 'nat',
                              'request_positions': ('list', 'nat'), 'source': ('enum', ('captured_stream',))})}
_CMP = {'n_diffs': 'nat', 'excluded': 'nat', 'diffs': ('list', 'any')}

SPECS = {
    'row': {
        'schema': ('enum', ('pokezero.a2.row.v2',)), 'exec_id': 'str', 'route': ('enum', ROUTES), 'unit': 'str',
        'step': 'nat', 'seat': ('enum', (0, 1)), 'boundary_kind': ('enum', BOUNDARY_KINDS),
        'class': ('enum', CLASSES), 'sim': _SIM, 'frames': ('opt', _FRAMES), 'book': ('opt', _BOOK),
        'prepass': ('opt', {'routing': 'any', 'view_consistent': 'bool', 'd_kind': 'str', 'd_legal': ('list', 'str')}),
        'submitted_action': ('opt', 'str'), 'stage1_diffs': ('list', 'str'),
        'readers': {'D': _READER, 'W': _READER, 'P': _READER},
        'dw': ('opt', _CMP), 'pw': ('opt', _CMP),
    },
    'unit': {
        'schema': ('enum', ('pokezero.a2.unit.v2',)), 'exec_id': 'str', 'route': ('enum', ROUTES), 'unit': 'str',
        'unit_kind': 'str', 'status': 'str', 'request_steps': 'nat', 'mismatch_step': ('opt', 'nat'),
        'mismatch_phase': ('opt', 'str'),
        'address': ('opt', {'team_ids': ('tuple', 'nat', 'nat'), 'constructor_seeds': ('tuple', 'nat', 'nat'),
                            'simulator_seed': 'nat', 'action_rng': 'str', 'engine_key': ('tuple', 'nat', 'nat')}), 'constructor_seeds': ('opt', ('list', 'int')),
        'comparison_digest': ('opt', 'sha256'), 'harness_error': ('opt', 'str'), 'shard': ('opt', 'str'),
        'shard_sha256': ('opt', 'sha256'), 'rows': 'nat', 'boundaries': 'nat',
    },
    'seal': {
        'schema': ('enum', ('pokezero.a2.seal.v2',)), 'exec_id': 'str',
        'files': ('map', {'sha256': 'sha256', 'bytes': 'nat', 'records': ('opt', 'nat')}),
    },
}


def write(stream, kind, record):
    """Check record against SPECS[kind] and write its canonical line."""
    check(SPECS[kind], record, kind)
    stream.write(dumps(record))


def read(lines, kind):
    """The checked records of one record kind, from an iterable of lines; also refuses duplicate coordinates."""
    out, seen = [], set()
    key_fields = dict(row=('unit', 'step', 'seat'), unit=('unit',)).get(kind)
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        record = check(SPECS[kind], loads(line), f'{kind}[{n}]')
        if key_fields is not None:
            key = tuple(record[k] for k in key_fields)
            if key in seen:
                raise SchemaError('DUPLICATE_COORDINATE', f'{kind}[{n}]', repr(key))
            seen.add(key)
        out.append(record)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Views: digests and exact deltas from D.

def _field(view, name, tokens=None):
    arr = np.asarray(view[name]).astype(VIEW_DTYPES[name], copy=False)
    if tokens is not None and name in TOKEN_FIELDS:
        arr = arr[:tokens]
    return np.ascontiguousarray(arr)


def view_digest(view, tokens=None):
    """sha256 over each view field's name, dtype, shape and raw bytes, in VIEW_FIELDS order (token-shaped fields cut
    to `tokens` when given)."""
    h = hashlib.sha256()
    for name in VIEW_FIELDS:
        arr = _field(view, name, tokens)
        h.update(f'{name}|{arr.dtype.str}|{arr.shape}|'.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _bits(arr):
    return arr.view(np.uint32) if arr.dtype == np.float32 else arr


def encode_delta(base, view, tokens):
    """The exact delta of `view` (its first `tokens` tokens) from D's view `base`: {key: array} for the shard, where
    for each field the flat indices that differ bitwise and the view's values there are kept, plus the view's shape."""
    out = {}
    for name in VIEW_FIELDS:
        b, v = _field(base, name, tokens), _field(view, name, tokens)
        if b.shape != v.shape:
            raise SchemaError('VIEW_SHAPE', name, f'{v.shape} against D {b.shape}')
        diff = np.flatnonzero(_bits(b).ravel() != _bits(v).ravel()).astype(np.int64)
        out[f'{name}/idx'] = diff
        out[f'{name}/val'] = v.ravel()[diff]
    return out


def decode_delta(base, delta, tokens, digest):
    """The reader's view rebuilt from D's view and its delta; refuses unless the rebuilt view has `digest`."""
    view = {}
    for name in VIEW_FIELDS:
        arr = _field(base, name, tokens).copy()
        idx, val = np.asarray(delta[f'{name}/idx']), np.asarray(delta[f'{name}/val'])
        if idx.size and (idx.min() < 0 or idx.max() >= arr.size):
            raise SchemaError('DELTA_INDEX', name)
        flat = arr.ravel()
        flat[idx] = val.astype(arr.dtype, copy=False)
        view[name] = flat.reshape(arr.shape)
    if view_digest(view) != digest:
        raise SchemaError('VIEW_DIGEST', 'view', 'rebuilt view does not match its recorded digest')
    return view
