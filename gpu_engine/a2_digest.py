"""Canonical content hashes for the observation-parity check (standard library and numpy only).

Two families live here; every lane hashes through this one module so the same content hashes identically everywhere.

1. The canonical digest of a named value (used for the constructed-content records, w_constructed and p_constructed):

   digest(name, obj) -> sha256 hex
   schema(name, obj) -> {'name', 'leaves': [{'path', 'kind', 'dtype', 'shape', 'count'}, ...]}
   record(named)     -> {'format', 'digests': {name: sha256}, 'schema': {name: leaves}, 'schema_sha256'}
   json_digest(doc)  -> sha256 hex of a JSON document's canonical form (sorted keys, compact separators)
   vocabulary_sha256 / vocabulary_binding / vocabulary_aliases_sha256(vocabulary): the category vocabulary's
                        identities, computed exactly as the set-source lineage record computes them

   The hash is sha256 over FORMAT, the name, and a type-tagged, length-prefixed encoding of the value, so no two
   different values (or names) share a byte stream:
     None                      'N'                         (a null leaf is recorded, never omitted)
     bool                      'T' | 'F'
     int                       'I' + len + signed decimal ASCII
     float                     'D' + IEEE-754 binary64, big-endian (exact bytes: -0.0 != 0.0, NaN payloads kept)
     fractions.Fraction        'Q' + numerator int + denominator int
     str                       'S' + len + UTF-8
     bytes / bytearray         'B' + len + bytes
     numpy array / scalar,     'A' + dtype + ndim + each dim + raw C-order bytes. Byte order is fixed: multi-byte
       or anything with          dtypes are converted to little-endian first, so the dtype string is '<..' or '|..'
       __array__ (jax arrays)    and a big-endian copy of the same values hashes the same. Object and structured
                                 dtypes are refused.
     list / tuple              'L' + count + items in order (list and tuple are the same sequence)
     set / frozenset           'Z' + count + items sorted by their encoding (order-free)
     dict / mapping            'M' + count + (key, value) pairs sorted by the key's encoding; keys are str, int, or
                                 tuples of them
     NamedTuple / dataclass    'O' + type name + its fields as a mapping (field names enter the hash)
   Lengths, counts, ndim and dims are 8-byte big-endian unsigned. Anything else raises TypeError naming its path:
   nothing is ever hashed through repr().

   lower(obj) turns a constructor's output (records, jax arrays, enums, sealed registry objects, callables, shared or
   cyclic references) into values digest() takes, explicitly: an object that is not a record contributes
   {'__type__': class name, its instance attributes}; a callable only {'__callable__': its qualified name}. Use it as
   digest(name, lower(obj)) for objects a reader builds; digest() itself never guesses.

   The schema lists every named leaf by path ('name/key/...'); a sequence's positions collapse to '[]' (set members to
   '{}'), and an entry '<path>/[]#' of kind 'sequence' gives the longest length seen there, so a long vocabulary stays
   two schema lines. Null leaves appear with kind 'null'.

2. The runner's per-row digests (kept byte-identical to what earlier runs recorded):
   `leaves_digest(mapping)`: sha256 over the mapping's leaves in sorted key order; nested mappings recurse with
   '/'-joined keys. Each leaf contributes its key, its dtype string, its shape and its raw C-order bytes:
       '<key>|<dtype.str>|<shape>|' + bytes
   `tree_digest(tree)`: the same over a pytree's leaves, keyed by their flattening index (zero-padded), host copies.
"""
import dataclasses
import hashlib
import json
import struct
from collections.abc import Mapping
from fractions import Fraction

import numpy as np

FORMAT = 'pokezero.a2.digest.v1'


# ------------------------------------------------------------------------------------------------------------------
# 1. canonical digest of a named value

def _n(value):
    return struct.pack('>Q', value)


def _blob(tag, data):
    return tag + _n(len(data)) + data


def _array(value):
    a = np.asarray(value)
    if a.dtype.hasobject or a.dtype.fields is not None or a.dtype.kind == 'V':
        raise TypeError(f'unsupported array dtype {a.dtype}')
    if a.dtype.itemsize > 1 and a.dtype.byteorder not in ('<', '|'):
        # Big-endian, or native ('=') on a big-endian host: the same values, little-endian bytes.
        a = a.astype(a.dtype.newbyteorder('<'))
    return np.ascontiguousarray(a)


def _is_namedtuple(value):
    return isinstance(value, tuple) and hasattr(type(value), '_fields')


def _fields(value):
    if _is_namedtuple(value):
        return {name: getattr(value, name) for name in type(value)._fields}
    return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}


def _check_key(key, path):
    if isinstance(key, tuple) and not _is_namedtuple(key):
        for part in key:
            _check_key(part, path)
        return
    if type(key) is bool or not isinstance(key, (str, int)):
        raise TypeError(f'{path}: mapping keys must be str, int or tuples of them, not {type(key).__name__}')


def _encode(value, path, out, leaves):
    """Append value's canonical bytes to out (a list of bytes); record its leaves into `leaves` if given."""
    if value is None:
        out.append(b'N')
        _leaf(leaves, path, 'null')
    elif value is True or value is False:
        out.append(b'T' if value else b'F')
        _leaf(leaves, path, 'bool')
    elif isinstance(value, Fraction):
        out.append(b'Q')
        out.append(_blob(b'I', str(value.numerator).encode()))
        out.append(_blob(b'I', str(value.denominator).encode()))
        _leaf(leaves, path, 'fraction')
    elif isinstance(value, (np.ndarray, np.generic)):
        _encode_array(value, path, out, leaves)
    elif isinstance(value, int):
        out.append(_blob(b'I', str(int(value)).encode()))
        _leaf(leaves, path, 'int')
    elif isinstance(value, float):
        out.append(b'D' + struct.pack('>d', float(value)))
        _leaf(leaves, path, 'float')
    elif isinstance(value, str):
        out.append(_blob(b'S', value.encode('utf-8')))
        _leaf(leaves, path, 'str')
    elif isinstance(value, (bytes, bytearray)):
        out.append(_blob(b'B', bytes(value)))
        _leaf(leaves, path, 'bytes')
    elif _is_namedtuple(value) or (dataclasses.is_dataclass(value) and not isinstance(value, type)):
        out.append(_blob(b'O', type(value).__name__.encode()))
        _encode_mapping(_fields(value), path, out, leaves)
    elif isinstance(value, Mapping):
        _encode_mapping(value, path, out, leaves)
    elif isinstance(value, (list, tuple)):
        out.append(b'L' + _n(len(value)))
        for item in value:
            _encode(item, f'{path}/[]', out, leaves)
        _count(leaves, f'{path}/[]', len(value))
    elif isinstance(value, (set, frozenset)):
        parts = []
        for item in value:
            buf = []
            _encode(item, f'{path}/{{}}', buf, leaves)
            parts.append(b''.join(buf))
        out.append(b'Z' + _n(len(parts)))
        out.extend(sorted(parts))
        _count(leaves, f'{path}/{{}}', len(parts))
    elif hasattr(value, '__array__'):
        _encode_array(value, path, out, leaves)
    else:
        raise TypeError(f'{path}: cannot digest a {type(value).__module__}.{type(value).__qualname__}')


def _encode_array(value, path, out, leaves):
    try:
        a = _array(value)
    except TypeError as error:
        raise TypeError(f'{path}: {error}') from None
    out.append(_blob(b'A', a.dtype.str.encode()) + _n(a.ndim) + b''.join(_n(d) for d in a.shape))
    out.append(_blob(b'', a.tobytes()))
    _leaf(leaves, path, 'array', dtype=a.dtype.str, shape=list(a.shape))


def _encode_mapping(value, path, out, leaves):
    items = []
    for key in value:
        _check_key(key, path)
        kbuf = []
        _encode(key, path, kbuf, None)
        items.append((b''.join(kbuf), key))
    items.sort(key=lambda kv: kv[0])
    out.append(b'M' + _n(len(items)))
    for kbytes, key in items:
        out.append(kbytes)
        _encode(value[key], f'{path}/{key}', out, leaves)


def _leaf(leaves, path, kind, dtype=None, shape=None):
    if leaves is None:
        return
    entry = leaves.get(path)
    if entry is None:
        leaves[path] = dict(path=path, kind=kind, dtype=dtype, shape=shape, count=None)
        return
    # A collapsed sequence position seen again: one line; differing kinds or dtypes are listed, differing shapes
    # become 'mixed'.
    for field, new in (('kind', kind), ('dtype', dtype)):
        old = entry[field]
        seen = old if isinstance(old, list) else [old]
        if new not in seen:
            entry[field] = sorted([*seen, new], key=str)
    if entry['shape'] != shape:
        entry['shape'] = 'mixed'


def _count(leaves, path, n):
    if leaves is None:
        return
    marker = leaves.setdefault(path + '#', dict(path=path + '#', kind='sequence', dtype=None, shape=None, count=0))
    marker['count'] = max(marker['count'], n)


def _check_name(name):
    if type(name) is not str or not name or '/' in name:
        raise ValueError(f'digest name must be a nonempty str without "/", not {name!r}')


def canonical_bytes(name, obj):
    """The exact byte stream digest() hashes (for diagnosis and for re-implementations)."""
    _check_name(name)
    out = [_blob(b'F', FORMAT.encode()), _blob(b'S', name.encode('utf-8'))]
    _encode(obj, name, out, None)
    return b''.join(out)


def digest(name, obj):
    """sha256 hex of the named value's canonical encoding (FORMAT, the name, then the value)."""
    _check_name(name)
    h = hashlib.sha256()
    h.update(_blob(b'F', FORMAT.encode()))
    h.update(_blob(b'S', name.encode('utf-8')))
    out = []
    _encode(obj, name, out, None)
    for part in out:
        h.update(part)
    return h.hexdigest()


def schema(name, obj):
    """{'name', 'leaves'}: every named leaf of the value, in path order. Sequence positions collapse to '[]' and set
    members to '{}'; a 'sequence' entry gives the longest length seen there. Null leaves have kind 'null'."""
    _check_name(name)
    leaves = {}
    _encode(obj, name, [], leaves)
    return dict(name=name, leaves=[leaves[k] for k in sorted(leaves)])


def record(named):
    """The fixed record of several named values: {'format', 'digests': {name: sha256}, 'schema': {name: [leaves]},
    'schema_sha256'}. schema_sha256 hashes the canonical JSON of the schema, so a change of shape alone shows."""
    if not isinstance(named, Mapping):
        raise TypeError('record() takes a mapping of name -> value')
    digests, schemas = {}, {}
    for name in sorted(named):
        digests[name] = digest(name, named[name])
        schemas[name] = schema(name, named[name])['leaves']
    blob = json.dumps(schemas, sort_keys=True, separators=(',', ':')).encode()
    return dict(format=FORMAT, digests=digests, schema=schemas, schema_sha256=hashlib.sha256(blob).hexdigest())


def lower(obj):
    """A digestible copy of a constructed object: records (NamedTuple, dataclass) become {'__type__': name, fields};
    jax and other __array__ values become host numpy arrays; enums {'__type__', 'name', 'value'}; callables (functions,
    methods, classes) {'__callable__': module.qualname}; any other object {'__type__': class name, its instance
    attributes (__dict__ and __slots__, dunder names skipped)}; sets whose members are not all hashable plain values
    {'__set__': members}. A reference back into an object being lowered becomes {'__cycle__': its depth}. Plain values,
    numpy values and Fractions are kept. Deterministic: the same content lowers to the same value."""
    return _lower(obj, {}, [])


_PLAIN = (type(None), bool, int, float, str, bytes, Fraction, np.ndarray, np.generic)


def _lower(obj, memo, active):
    import enum
    import types
    if isinstance(obj, np.ndarray) and (obj.dtype.hasobject or obj.dtype.fields is not None):
        # object or structured arrays: their shape and each element, lowered
        return {'__array__': list(obj.shape), 'dtype': obj.dtype.str if obj.dtype.fields is None else
                [list(d) for d in obj.dtype.descr], 'items': [_lower(x, memo, active) for x in obj.reshape(-1).tolist()]}
    if isinstance(obj, _PLAIN):
        return obj
    key = id(obj)
    if key in memo:
        return memo[key][1]
    for depth, held in enumerate(active):
        if held is obj:
            return {'__cycle__': depth}
    active.append(obj)
    try:
        out = _lower_new(obj, memo, active, enum, types)
    finally:
        active.pop()
    memo[key] = (obj, out)        # keep obj alive so its id is not reused while lowering
    return out


def _lower_new(obj, memo, active, enum, types):
    if isinstance(obj, enum.Enum):
        return {'__type__': type(obj).__name__, 'name': obj.name, 'value': _lower(obj.value, memo, active)}
    if _is_namedtuple(obj) or (dataclasses.is_dataclass(obj) and not isinstance(obj, type)):
        out = {'__type__': type(obj).__name__}
        out.update((name, _lower(value, memo, active)) for name, value in _fields(obj).items())
        return out
    if isinstance(obj, Mapping):
        return {_lower_key(k): _lower(v, memo, active) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        # Iterate through the base type: a sealed subclass may refuse __iter__ (pokezero.replay_rules.ReplayRules);
        # a subclass keeps its type name beside its items.
        items = [_lower(v, memo, active) for v in (tuple.__iter__(obj) if isinstance(obj, tuple) else list.__iter__(obj))]
        if type(obj) in (list, tuple):
            return items
        return {'__type__': type(obj).__name__, 'items': items}
    if isinstance(obj, (set, frozenset)):
        members = [_lower(v, memo, active) for v in obj]
        if all(isinstance(m, (type(None), bool, int, float, str, bytes, Fraction)) for m in members):
            return frozenset(members)
        return {'__set__': sorted(members, key=lambda m: canonical_bytes('m', m))}
    if hasattr(obj, '__array__') and not isinstance(obj, type):
        return np.asarray(obj)
    if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType, types.MethodType, type,
                        types.MethodWrapperType, types.WrapperDescriptorType)) or callable(obj) and not _attrs(obj):
        return {'__callable__': f'{getattr(obj, "__module__", None)}.{getattr(obj, "__qualname__", type(obj).__name__)}'}
    out = {'__type__': type(obj).__name__}
    out.update((name, _lower(value, memo, active)) for name, value in _attrs(obj))
    return out


def _attrs(obj):
    names = set()
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get('__slots__', ())
        names.update((slots,) if isinstance(slots, str) else slots)
    names.update(getattr(obj, '__dict__', {}) or {})
    out = []
    for name in sorted(names):
        if name.startswith('__') or name == '__weakref__':
            continue
        try:
            out.append((name, object.__getattribute__(obj, name)))
        except AttributeError:
            continue
    return out


def _lower_key(key):
    if isinstance(key, tuple) and not _is_namedtuple(key):
        return tuple(_lower_key(k) for k in key)
    if isinstance(key, (str, int)) and type(key) is not bool:
        return key
    raise TypeError(f'cannot lower mapping key of type {type(key).__name__}')


def json_digest(obj):
    """sha256 hex of a JSON document's canonical form: json.dumps(sort_keys=True, separators=(',', ':'),
    allow_nan=False), ASCII-escaped, the form the contract and lineage identities use. For records that are already
    JSON; arrays and bytes go through digest() instead."""
    blob = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


# The category vocabulary identities, by the SAME computations as the set-source lineage record
# (set_source.vocabulary_identities), duck-typed on (tokens, oov_buckets, aliases, extension), so W and P compute
# them here without importing the reader modules. Pinned against those definitions by test.

def vocabulary_sha256(vocabulary):
    """The index rows' identity, = live_protocol_actor._vocab_sha = lineage.category_vocabulary_sha256: the tokens
    (with the extension joined only when non-empty)."""
    extension = tuple(getattr(vocabulary, 'extension', ()) or ())
    if extension:
        return json_digest({'tokens': tuple(vocabulary.tokens), 'extension': extension})
    return json_digest(tuple(vocabulary.tokens))


def vocabulary_binding(vocabulary):
    """The full binding, = v5_phasec.category_binding = lineage.category_vocabulary_binding: tokens, spare-row count
    and aliases (with the extension only when non-empty)."""
    payload = {'tokens': tuple(vocabulary.tokens), 'oov_buckets': vocabulary.oov_buckets,
               'aliases': dict(vocabulary.aliases)}
    extension = tuple(getattr(vocabulary, 'extension', ()) or ())
    if extension:
        payload['extension'] = extension
    return json_digest(payload)


def vocabulary_aliases_sha256(vocabulary):
    """The aliases alone (alias -> base token, keys sorted)."""
    return json_digest(dict(vocabulary.aliases))


# ------------------------------------------------------------------------------------------------------------------
# 2. the runner's per-row digests (byte-identical to earlier runs; do not change)

def _feed(h, prefix, value):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            _feed(h, f'{prefix}/{key}', value[key])
        return
    a = np.ascontiguousarray(np.asarray(value))
    h.update(f'{prefix}|{a.dtype.str}|{a.shape}|'.encode())
    h.update(a.tobytes())


def leaves_digest(mapping):
    """sha256 (hex) over a mapping of arrays (or nested mappings), in sorted key order."""
    h = hashlib.sha256()
    _feed(h, '', mapping)
    return h.hexdigest()


def tree_digest(tree):
    """sha256 (hex) over a pytree's leaves (device arrays copied to host), keyed by flattening index."""
    import jax
    leaves = jax.tree_util.tree_leaves(jax.device_get(tree))
    return leaves_digest({f'{i:05d}': leaf for i, leaf in enumerate(leaves)})
