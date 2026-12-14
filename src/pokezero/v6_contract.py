"""The v6 input contract, skeleton only: schema strings, block descriptors, the block declaration and its digest, and
the v6 observation type. It declares; it admits nothing.

v6 is the v5 observation, unchanged, plus an ordered list of declared blocks. Each block has a name and a version,
starts at zero weight and is either absent (no key, no tensor) or present. Nothing here encodes, trains, collects,
searches or plays: no existing module imports this one, and the v5 admission points refuse its types (they are not
subclasses of anything a v5 consumer accepts, and every public name they expose starts with ``v6_``). See
docs/v6_contract.md for the exact scope of that refusal.

Descriptors are values of exact built-in types: every string is a printable-ASCII ``str``, every number an exact
``int`` or ``float``, every sequence a ``tuple``. Each descriptor and each declaration computes its canonical bytes at
construction, so anything not exact or not serialisable is refused there and nothing it holds can change afterwards. A
declaration holds its descriptors by value, in order, and its digest covers every field of every descriptor in that
order, so a reorder, a removal or an in-place edit of any declared block gives a different digest, and ``v6_extend``
only appends. A field that a later pull request fixes is OPEN: its value is ``None`` and the field is named in
``v6_open`` with who fills it. Filling it records a decision in the descriptor (a new digest); it implements nothing. A
block with any open field can be named in a declaration but cannot carry observation data.

The v5-over-v6 identity: a v6 observation whose blocks are all absent or all zero projects to exactly its v5
observation (``v6_project_v5``). A non-zero block has no v5 projection and is refused.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
import re
import struct
from typing import Mapping

from . import v5_contract as _v5


OBSERVATION_SCHEMA_VERSION_V6 = 'pokezero.observation.v6'
TRAINING_CONTRACT_SCHEMA_V6 = 'pokezero.training_contract.v6'
V6_DECLARATION_SCHEMA = 'pokezero.v6.block_declaration.v1'
V6_CONTRACT_DESCRIPTOR_SCHEMA = 'pokezero.v6.contract_descriptor.v1'

# The v5 token layout the blocks address (unchanged): field 0, own Pokemon 1-6, opponent Pokemon 7-12, moves 13-16,
# switches 17-21, opponent tendency 22, belief 23-28 (showdown.py FIELD_TOKEN_OFFSET .. OPPONENT_TENDENCY_STATS_TOKEN_OFFSET;
# v5_contract OPPONENT_OFFSET and BELIEF_OFFSET; v5_model TOKEN_ROLES).
V6_TOKENS = _v5.V5_TOKENS
FIELD_TOKEN = 0
OWN_POKEMON_TOKENS = tuple(range(1, 7))
OPPONENT_POKEMON_TOKENS = tuple(range(_v5.OPPONENT_OFFSET, _v5.OPPONENT_OFFSET + 6))
MOVE_TOKENS = tuple(range(13, 17))
TENDENCY_TOKEN = 22
ALL_TOKENS = tuple(range(V6_TOKENS))

# What a block is, where it is carried and where it enters the model. The kind fixes the other two.
_KIND_TABLE = {
    'ROWS': ('NAME_IDS', 'EMBEDDING_SUM'),             # vocabulary rows read through today's name ids
    'LABELS': ('LABEL_COLUMN', 'OPPONENT_MOVE_HEAD'),  # a training label, never a play-time input
    'TABLE': ('ARCHIVE_TABLE', 'TOKEN_TERM'),           # a fixed table in the archive; no observation data
    'SLOT': ('v6_slot_weights', 'TOKEN_TERM'),          # belief slot weights per opposing Pokemon
    'STATE': ('v6_state', 'TOKEN_TERM'),                # hand-written battle state, one tensor per block
    'BAG': ('v6_bag', 'EMBEDDING_SUM'),                 # extra name columns; padding id 0 adds nothing
}
KINDS = tuple(_KIND_TABLE)
OBSERVATION_CARRIERS = ('v6_slot_weights', 'v6_state', 'v6_bag')
DTYPES = {'v6_slot_weights': 'float32', 'v6_state': 'float32', 'v6_bag': 'int64'}
# V0 accepts DECLARED_ONLY and nothing else. Admission (a block going live) belongs to later pull requests.
STATUSES = ('DECLARED_ONLY',)
LIVE_REFUSAL = 'V0 declares; it does not admit: a block can only be DECLARED_ONLY'
INITIAL_WEIGHT = 'ZERO'
OPENABLE = ('v6_shape', 'v6_columns', 'v6_divisors', 'v6_rank', 'v6_rules')
OPEN_DATA_REFUSAL = 'a block with an open field cannot carry observation data'
ASCII_REFUSAL = 'must be a non-empty printable-ASCII str'
INT64 = (-2 ** 63, 2 ** 63)

_NAME = re.compile(r'[a-z][a-z_]*(\.[a-z][a-z_]*)*')


def _canonical(value):
    """Canonical bytes: sorted keys, no whitespace, ASCII only, finite numbers. Every string reaching here is printable
    ASCII, so no two distinct values share bytes."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _ascii(value, what):
    """Exactly a ``str`` (not a subclass), non-empty, printable ASCII (0x20-0x7e), no surrounding blanks."""
    if (type(value) is not str or not value or value != value.strip()
            or any(not ' ' <= character <= '~' for character in value)):
        raise ValueError(what + ' ' + ASCII_REFUSAL)
    return value


def _strings(value, what):
    if type(value) is not tuple:
        raise ValueError(what + ' must be a tuple of strings')
    for item in value:
        _ascii(item, what)
    return value


def _ints(value, what):
    if type(value) is not tuple or any(type(item) is not int for item in value):
        raise ValueError(what + ' must be a tuple of exact integers')
    return value


def _divisors(value):
    if type(value) is not tuple:
        raise ValueError('divisors must be a tuple of floats')
    for item in value:
        if type(item) is not float or not math.isfinite(item) or item <= 0:
            raise ValueError('divisors must be exact finite positive floats')
    return value


@dataclass(frozen=True)
class V6BlockDescriptor:
    """One declarable block. Every field is part of the declaration digest.

    ``v6_shape`` is the per-state observation tensor shape (``()`` for a block with no observation data; state and bag
    blocks are ``(29, columns)`` and may be non-zero only on ``v6_tokens``). ``v6_divisors`` has one positive divisor
    per float column (``()`` where none applies). ``v6_rank`` is the rank of a low-rank map (0: the block has none).
    ``v6_open`` lists ``(field, who fills it)`` for every field whose value is ``None``.
    """
    v6_name: str
    v6_version: int
    v6_kind: str
    v6_carrier: str
    v6_entry: str
    v6_tokens: tuple
    v6_shape: tuple | None
    v6_columns: tuple | None
    v6_divisors: tuple | None
    v6_rank: int | None
    v6_rules: tuple | None
    v6_engine_facts: tuple
    v6_status: str
    v6_initial_weight: str
    v6_open: tuple

    def __post_init__(self):
        if type(self.v6_status) is not str or self.v6_status not in STATUSES:
            raise ValueError(LIVE_REFUSAL)
        if type(self.v6_initial_weight) is not str or self.v6_initial_weight != INITIAL_WEIGHT:
            raise ValueError('every block starts at zero weight')
        _ascii(self.v6_name, 'block name')
        if _NAME.fullmatch(self.v6_name) is None:
            raise ValueError('block name must be dotted lowercase words')
        if type(self.v6_version) is not int or self.v6_version < 1:
            raise ValueError('block version must be a positive integer')
        if type(self.v6_kind) is not str or self.v6_kind not in _KIND_TABLE:
            raise ValueError('unknown block kind')
        if (type(self.v6_carrier) is not str or type(self.v6_entry) is not str
                or (self.v6_carrier, self.v6_entry) != _KIND_TABLE[self.v6_kind]):
            raise ValueError('carrier and entry point are fixed by the block kind')
        tokens = _ints(self.v6_tokens, 'tokens')
        if tokens != tuple(sorted(set(tokens))) or any(not 0 <= t < V6_TOKENS for t in tokens):
            raise ValueError('tokens must be sorted, unique positions in 0..28')
        if (self.v6_kind == 'LABELS') != (not tokens):
            raise ValueError('a label block enters no token; every other block enters at least one')
        _strings(self.v6_engine_facts, 'engine facts')
        self._check_open()
        if self.v6_columns is not None:
            _strings(self.v6_columns, 'columns')
        if self.v6_rules is not None:
            _strings(self.v6_rules, 'rules')
        if self.v6_shape is not None:
            _ints(self.v6_shape, 'shape')
        if self.v6_divisors is not None:
            _divisors(self.v6_divisors)
        if self.v6_rank is not None and (type(self.v6_rank) is not int or self.v6_rank < 0):
            raise ValueError('rank must be a non-negative integer (0: no low-rank map)')
        if self.v6_rank and self.v6_kind != 'SLOT':
            raise ValueError('only a slot block has a low-rank map')
        self._check_shape()
        object.__setattr__(self, '_v6_bytes', _canonical(self._payload()))

    def _check_open(self):
        entries = self.v6_open
        if type(entries) is not tuple or any(type(e) is not tuple or len(e) != 2 for e in entries):
            raise ValueError('open fields are a tuple of (field, filler) pairs')
        for field_name, filler in entries:
            _ascii(field_name, 'open field')
            _ascii(filler, 'open-field filler')
        names = tuple(e[0] for e in entries)
        if any(f not in OPENABLE for f in names) or names != tuple(f for f in OPENABLE if f in names):
            raise ValueError('open fields must be distinct openable fields, in field order')
        for name in OPENABLE:
            if (getattr(self, name) is None) != (name in names):
                raise ValueError('a field is None exactly when it is listed as open: ' + name)

    def _check_shape(self):
        carrier, shape, columns, divisors = self.v6_carrier, self.v6_shape, self.v6_columns, self.v6_divisors
        if carrier not in OBSERVATION_CARRIERS:
            if shape is not None and shape != ():
                raise ValueError('a block without observation data has shape ()')
            if divisors is not None and divisors != ():
                raise ValueError('a block without observation data has no divisors')
            return
        if shape is not None and (not shape or any(d <= 0 for d in shape)):
            raise ValueError('an observation block has a non-empty positive shape')
        if carrier in ('v6_state', 'v6_bag') and shape is not None and (len(shape) != 2 or shape[0] != V6_TOKENS):
            raise ValueError('state and bag blocks are (29, columns)')
        if shape is not None and columns is not None and shape[-1] != len(columns):
            raise ValueError('the last dimension is one per column')
        if carrier == 'v6_bag':
            if divisors is not None and divisors != ():
                raise ValueError('name columns have no divisors')
        elif divisors is not None and columns is not None and len(divisors) != len(columns):
            raise ValueError('one divisor per float column')

    def _payload(self):
        return {'name': self.v6_name, 'version': self.v6_version, 'kind': self.v6_kind, 'carrier': self.v6_carrier,
                'entry': self.v6_entry, 'tokens': list(self.v6_tokens),
                'shape': None if self.v6_shape is None else list(self.v6_shape),
                'columns': None if self.v6_columns is None else list(self.v6_columns),
                'divisors': None if self.v6_divisors is None else list(self.v6_divisors),
                'rank': self.v6_rank, 'rules': None if self.v6_rules is None else list(self.v6_rules),
                'engine_facts': list(self.v6_engine_facts), 'status': self.v6_status,
                'initial_weight': self.v6_initial_weight, 'open': [list(e) for e in self.v6_open]}

    def _verified_bytes(self):
        """Re-validate every field through the constructor and require the bytes computed at construction: a value
        forced in after construction is refused, never hashed."""
        fresh = V6BlockDescriptor(**{f.name: getattr(self, f.name) for f in fields(V6BlockDescriptor)})
        if fresh._v6_bytes != self._v6_bytes:
            raise ValueError('descriptor changed after construction')
        return self._v6_bytes

    @property
    def v6_key(self):
        """``<name>.v<version>``: the block's identity inside a declaration."""
        return f'{self.v6_name}.v{self.v6_version}'

    @property
    def v6_is_open(self):
        return bool(self.v6_open)

    @property
    def v6_dtype(self):
        """Element type of the block's observation tensor, or None for a block without observation data."""
        return DTYPES.get(self.v6_carrier)

    def v6_payload(self):
        """The descriptor as plain JSON values (open fields as null), decoded from the bytes computed at construction."""
        return json.loads(self._v6_bytes)


def _base_identity():
    """The v5 contract a v6 declaration extends: its two schema strings and its contract-descriptor digest."""
    return {'observation_schema': _v5.OBSERVATION_SCHEMA_VERSION_V5, 'training_schema': _v5.TRAINING_CONTRACT_SCHEMA,
            'contract_descriptor_sha256': _v5._sha(_v5.contract_descriptor())}


@dataclass(frozen=True, eq=False)
class V6Declaration:
    """An ordered, frozen tuple of block descriptors, held by value. One version per block name. May be empty (the v5
    identity case). Grows only by ``v6_extend``, which appends. Its canonical bytes and digest are computed at
    construction.

    Equality is identity equality: two declarations are equal exactly when their digests are equal, which covers the v5
    base as well as the blocks. ``v6_same_blocks`` compares the block lists alone.

    Revalidation (the bytes and digest re-derived from the blocks and the current v5 base, and compared with those
    computed at construction) happens at these operations only: constructing a declaration, constructing a
    ``V6Observation``, ``v6_contract_descriptor``, ``v6_extend`` and ``v6_is_extension_of``. Attribute reads and the
    payload, key, lookup and layout accessors return what is held without revalidating."""
    v6_blocks: tuple

    def __post_init__(self):
        if type(self.v6_blocks) is not tuple:
            raise ValueError('a declaration is a tuple of block descriptors')
        if any(type(b) is not V6BlockDescriptor for b in self.v6_blocks):
            raise ValueError('a declaration holds exact V6BlockDescriptor values')
        names = [b.v6_name for b in self.v6_blocks]
        if len(set(names)) != len(names):
            raise ValueError('a block name may appear once per declaration')
        payload = {'schema': V6_DECLARATION_SCHEMA, 'observation_schema': OBSERVATION_SCHEMA_VERSION_V6,
                   'training_schema': TRAINING_CONTRACT_SCHEMA_V6, 'base': _base_identity(),
                   'blocks': [json.loads(b._verified_bytes()) for b in self.v6_blocks]}
        encoded = _canonical(payload)
        object.__setattr__(self, '_v6_bytes', encoded)
        object.__setattr__(self, '_v6_digest', hashlib.sha256(encoded).hexdigest())

    def _verified(self):
        """This declaration, after re-deriving its bytes and digest from its blocks as they are now and from the current
        v5 base; refuses any difference from the bytes and digest held (a change made after construction, or a
        declaration built over another v5 base)."""
        if type(self) is not V6Declaration:
            raise ValueError('declaration changed after construction')
        fresh = V6Declaration(self.v6_blocks)
        if fresh._v6_bytes != self._v6_bytes or fresh._v6_digest != self._v6_digest:
            raise ValueError('declaration changed after construction')
        return self

    def __eq__(self, other):
        if type(other) is not V6Declaration:
            return NotImplemented
        return self._v6_digest == other._v6_digest

    def __hash__(self):
        return hash(self._v6_digest)

    def v6_same_blocks(self, other):
        """True when ``other`` holds the same descriptors in the same order, whatever v5 base each was built over."""
        if type(other) is not V6Declaration:
            raise ValueError('a V6Declaration is required')
        return self.v6_blocks == other.v6_blocks

    def v6_payload(self):
        return json.loads(self._v6_bytes)

    @property
    def v6_digest(self):
        """SHA-256 of the canonical declaration payload, computed at construction: the identity of this exact ordered
        block list over this exact v5 base."""
        return self._v6_digest

    @property
    def v6_keys(self):
        return tuple(b.v6_key for b in self.v6_blocks)

    def v6_block(self, key):
        for block in self.v6_blocks:
            if block.v6_key == key:
                return block
        raise ValueError('block not declared: ' + repr(key))

    def v6_extend(self, *blocks):
        """A new declaration: these blocks appended after every declared block. Nothing is renumbered or replaced. The
        receiver is revalidated first, so a declaration built over another v5 base, or changed after construction,
        cannot be carried onto the current base by extending it."""
        self._verified()
        return V6Declaration(self.v6_blocks + tuple(blocks))

    def v6_is_extension_of(self, parent):
        """True when ``parent``'s blocks are exactly this declaration's first blocks, in order, unchanged. Both
        declarations are revalidated first."""
        if type(parent) is not V6Declaration:
            raise ValueError('a V6Declaration is required')
        self._verified()
        parent._verified()
        return self.v6_blocks[:len(parent.v6_blocks)] == parent.v6_blocks

    def v6_carrier_layout(self, carrier):
        """Column ranges per block in one carrier's packed tensor, in declaration order: ``((key, start, stop), ...)``.
        Appending a block appends columns; no earlier range moves. Refused while a block of the carrier has an open
        shape, since the blocks after it would have no fixed position."""
        if carrier not in OBSERVATION_CARRIERS:
            raise ValueError('only observation carriers are packed')
        layout, offset = [], 0
        for block in self.v6_blocks:
            if block.v6_carrier != carrier:
                continue
            if block.v6_shape is None:
                raise ValueError('a block with an open shape has no packed position: ' + block.v6_key)
            width = block.v6_shape[-1]
            layout.append((block.v6_key, offset, offset + width))
            offset += width
        return tuple(layout)


def _leaf(node, dtype, key):
    """Convert, then validate: the stored value must equal the given value exactly in the declared dtype. Refused: a
    non-exact type (bool, numpy scalars, Fraction, ...), a non-finite value, a value outside the dtype's range, and any
    value the dtype cannot hold exactly (so no non-zero input can become zero)."""
    if dtype == 'int64':
        if type(node) is not int or not INT64[0] <= node < INT64[1] or node < 0:
            raise ValueError('name columns are exact non-negative int64 rows: ' + key)
        return node
    if type(node) is int:
        value = float(node) if abs(node) < 2 ** 128 else math.inf
        if not math.isfinite(value) or int(value) != node:
            raise ValueError('block value not exactly representable as float32: ' + key)
    elif type(node) is float:
        value = node
    else:
        raise ValueError('block values are exact Python floats or ints: ' + key)
    if not math.isfinite(value):
        raise ValueError('block values must be finite: ' + key)
    try:
        stored = struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        raise ValueError('block value outside the float32 range: ' + key) from None
    if stored != value:
        raise ValueError('block value not exactly representable as float32: ' + key)
    return value


def _tensor(value, shape, dtype, key):
    """Nested tuples of the declared shape (numpy arrays accepted and converted with ``tolist``), each leaf checked by
    ``_leaf``."""
    value = value.tolist() if hasattr(value, 'tolist') and hasattr(value, 'shape') else value

    def build(node, depth):
        if depth == len(shape):
            return _leaf(node, dtype, key)
        if type(node) not in (tuple, list) or len(node) != shape[depth]:
            raise ValueError('block tensor shape differs from its declaration: ' + key)
        return tuple(build(item, depth + 1) for item in node)
    return build(value, 0)


def _flat(tensor):
    if isinstance(tensor, tuple):
        for item in tensor:
            yield from _flat(item)
    else:
        yield tensor


@dataclass(frozen=True)
class V6Observation:
    """A v5 observation (exactly a public ``V5Observation``), the declaration it was written under, and the data of
    each present block as ``((key, tensor), ...)`` in declaration order. An absent block has no key. Only blocks with
    an observation carrier and no open field may carry data; state and bag data is zero outside the block's tokens."""
    v6_base: object
    v6_declaration: V6Declaration
    v6_block_data: tuple = ()
    v6_schema_version: str = OBSERVATION_SCHEMA_VERSION_V6

    def __post_init__(self):
        if type(self.v6_base) is not _v5.V5Observation or self.v6_base.view != 'PUBLIC':
            raise ValueError('a v6 observation holds exactly one public V5Observation')
        if type(self.v6_declaration) is not V6Declaration:
            raise ValueError('a v6 observation names an exact V6Declaration')
        self.v6_declaration._verified()
        if type(self.v6_schema_version) is not str or self.v6_schema_version != OBSERVATION_SCHEMA_VERSION_V6:
            raise ValueError('v6 observation schema required')
        data = self.v6_block_data
        if isinstance(data, Mapping):
            data = tuple(data.items())
        if type(data) not in (tuple, list):
            raise ValueError('block data is a mapping or a sequence of (key, tensor) pairs')
        if any(type(pair) not in (tuple, list) or len(pair) != 2 for pair in data):
            raise ValueError('block data is (key, tensor) pairs')
        for key, _ in data:
            _ascii(key, 'block key')
        keys = [key for key, _ in data]
        if len(set(keys)) != len(keys):
            raise ValueError('a block appears once')
        given = dict(data)
        normalized = []
        for block in self.v6_declaration.v6_blocks:
            if block.v6_key not in given:
                continue
            if block.v6_carrier not in OBSERVATION_CARRIERS:
                raise ValueError('this block carries no observation data: ' + block.v6_key)
            if block.v6_is_open:
                raise ValueError(OPEN_DATA_REFUSAL + ': ' + block.v6_key)
            tensor = _tensor(given.pop(block.v6_key), block.v6_shape, block.v6_dtype, block.v6_key)
            if block.v6_carrier in ('v6_state', 'v6_bag'):
                allowed = set(block.v6_tokens)
                if any(any(row) for t, row in enumerate(tensor) if t not in allowed):
                    raise ValueError('block data outside its declared tokens: ' + block.v6_key)
            normalized.append((block.v6_key, tensor))
        if given:
            raise ValueError('block data for undeclared blocks: ' + repr(sorted(given)))
        object.__setattr__(self, 'v6_block_data', tuple(normalized))

    @property
    def v6_present(self):
        return tuple(key for key, _ in self.v6_block_data)

    @property
    def v6_all_zero(self):
        return all(value == 0 for _, tensor in self.v6_block_data for value in _flat(tensor))


def v6_project_v5(observation):
    """The v5-over-v6 identity: the v5 observation of a v6 observation whose blocks are all absent or all zero.
    A non-zero block has no v5 projection; it is refused, never dropped."""
    if type(observation) is not V6Observation:
        raise ValueError('a V6Observation is required')
    if not observation.v6_all_zero:
        raise ValueError('a v6 observation with a non-zero block has no v5 projection')
    return observation.v6_base


def v6_contract_descriptor(declaration):
    """The v6 contract identity for one declaration: schema strings, the v5 base it extends, and the declaration
    digest. Admission is NONE: V0 declares only."""
    if type(declaration) is not V6Declaration:
        raise ValueError('a V6Declaration is required')
    declaration._verified()
    return {'schema': V6_CONTRACT_DESCRIPTOR_SCHEMA, 'observation_schema': OBSERVATION_SCHEMA_VERSION_V6,
            'training_schema': TRAINING_CONTRACT_SCHEMA_V6, 'base': declaration.v6_payload()['base'],
            'declaration_schema': V6_DECLARATION_SCHEMA, 'declaration_sha256': declaration.v6_digest,
            'blocks': list(declaration.v6_keys), 'admission': 'NONE'}


def _block(name, kind, tokens, *, shape, columns, divisors, rank=0, rules=(), engine_facts=(), open_fields=()):
    carrier, entry = _KIND_TABLE[kind]
    return V6BlockDescriptor(v6_name=name, v6_version=1, v6_kind=kind, v6_carrier=carrier, v6_entry=entry,
                             v6_tokens=tuple(tokens), v6_shape=shape, v6_columns=columns, v6_divisors=divisors,
                             v6_rank=rank, v6_rules=rules, v6_engine_facts=tuple(engine_facts),
                             v6_status='DECLARED_ONLY', v6_initial_weight=INITIAL_WEIGHT, v6_open=tuple(open_fields))


_SIDES = ('own', 'opponent')
_SIMULATOR = 'V6: read from the pinned simulator'
# The three duration fills, read at the accepted simulator pin (Showdown 24c80eefdadc02bbcac1d3a3e69c9f89dad244f7).
_PIN = 'divisors read at Showdown 24c80eefdadc02bbcac1d3a3e69c9f89dad244f7 (Gen 3), from executed scenarios and the handlers'
_ELAPSED = ('each turn column is a 1-based count of turns active as seen at the request: the turn on which the '
            'condition starts reads 1, including at a mid-turn request before any residual; 0 means absent, and only '
            'absent')
_FROM_PUBLIC = ('counted from public information only: two states with the same public history and different hidden '
                'remaining lengths give byte-identical columns (a test on both producers)')
_MID_TURN = ('a condition created this turn and seen at a mid-turn request (Baton Pass, Explosion, a KO) reads 1 '
             '(a named test on both producers)')
# The V0 catalogue: the blocks the v6 design lists (its items 1-12 and 14; item 13, the calculator under v6, is a
# calculator version, not a block). A catalogue is not a declaration: a run declares the blocks it wants, in its order.
# An open field names who records the decision; recording it builds nothing (the layer, table or writer is its own PR).
V0_CATALOGUE = (
    _block('rows.universe', 'ROWS', ALL_TOKENS, shape=(), columns=('move', 'hidden_power_typed', 'ability', 'item',
           'species_forme'), divisors=(),
           rules=('extension offset k is embedding row base_size + k; the extension is ordered groups, each sorted '
                  'inside and never edited once declared; later groups append after every earlier row',
                  'group 1: the latched extension at the pinned simulator, frozen as committed strings '
                  '(pokezero/data/vocab_extension_group1.json); 885 rows at extension offsets 0-884 on the v4 '
                  'configuration (include_feature_pack_v4, not include_turn_merged)',
                  'group 2: one unknown row per name family (rows.unknown.v1), at extension offsets 885-890 on the v4 '
                  'configuration',
                  'groups after group 1 are declared for the v4 configuration only'),
           engine_facts=('an admitted encode path for the extended vocabulary (V1)',
                         'the reverse lookups admit extension rows (V1)')),
    _block('rows.unknown', 'ROWS', ALL_TOKENS, shape=(), divisors=(),
           columns=('own_move', 'possible_move', 'possible_ability', 'possible_item', 'traced_ability', 'species'),
           rules=('own_move: move:#unknown at extension offset 889',
                  'possible_move: belief:possible_move:#unknown at extension offset 888',
                  'possible_ability: belief:possible_ability:#unknown at extension offset 886',
                  'possible_item: belief:possible_item:#unknown at extension offset 887',
                  'traced_ability: ability:#unknown at extension offset 885',
                  'species: species:#unknown at extension offset 890',
                  'offsets are on the v4 configuration; the families are derived from the universe strings '
                  '(pokezero.vocab_extension_groups.name_families)')),
    _block('labels.appended', 'LABELS', (), shape=(), columns=None, divisors=(),
           rules=('a training label only, never a play-time input',
                  'classes follow every plain switch class (v5_label_extension.AppendedMoveLabels)'),
           engine_facts=('the move id of the opponent action, already produced',),
           open_fields=(('v6_columns', 'V4 records the class list (typed Hidden Power classes unsettled); '
                                       'the head is built by V4'),)),
    _block('property', 'TABLE', ALL_TOKENS, shape=(), columns=None, divisors=(),
           rules=('one row per vocabulary row that names a move, ability or item; zero elsewhere',
                  'token term: the sum over the token\'s name columns of the row\'s properties, times one matrix'),
           open_fields=(('v6_columns', 'V3 records the property columns; the table is built by V3 and its layer '
                                       'by V4'),)),
    _block('slot', 'SLOT', OPPONENT_POKEMON_TOKENS, shape=(6, 24, 2),
           columns=('probability_now', 'probability_before_any_reveal'), divisors=(1.0, 1.0), rank=None, rules=None,
           engine_facts=('device belief lane weights, per-lane moves, ability and item, and bucket ids',
                         'the off-list factor needs S6'),
           open_fields=(('v6_rank', 'a later decision records the rank; the slot layer is built by the model PR'),
                        ('v6_rules', 'V5 records the bucket fill order (2 ability, 6 item, 16 move buckets)'))),
    _block('state.hail', 'STATE', (TENDENCY_TOKEN,), shape=(V6_TOKENS, 1),
           columns=('hail_set_this_game_by_opponent',), divisors=(1.0,),
           engine_facts=('Hail proven in the engine registry',)),
    _block('state.side_timers', 'STATE', (FIELD_TOKEN,), shape=(V6_TOKENS, 8),
           columns=tuple(f'{side}_{name}_turns' for side in _SIDES
                         for name in ('reflect', 'light_screen', 'safeguard', 'mist')),
           divisors=(5.0,) * 8,
           engine_facts=('turns remaining for Reflect, Light Screen, Safeguard and Mist on each side',
                         'both public-state trackers', 'the calculator reads screens (V8)')),
    _block('state.delayed', 'STATE', (FIELD_TOKEN,), shape=(V6_TOKENS, 2),
           columns=('own_side_turns_until_delayed_attack', 'opponent_side_turns_until_delayed_attack'),
           divisors=(3.0, 3.0),
           rules=('a countdown, not an elapsed count (its length is fixed and public): the turns until the attack lands '
                  'on that side, counting the current turn; 3 on the turn Future Sight or Doom Desire is used, '
                  'including at a mid-turn request, then 2, then 1 on the turn it lands; 0 when none is pending',
                  'it starts on the successful use (a public -start line naming the user), not on every attempt; the '
                  'pending attack belongs to the target side slot, not to a Pokemon; a second use into an occupied '
                  'slot fails without refreshing it; both players see the same public lines',
                  _PIN),
           engine_facts=('a pending Future Sight or Doom Desire counter, stored damage and source per side',
                         'a search-world constructor that builds the state')),
    _block('state.restrict', 'STATE', tuple(range(1, 17)), shape=(V6_TOKENS, 3),
           columns=('taunt_turns', 'disable_turns', 'own_move_disabled'), divisors=(2.0, 6.0, 1.0),
           rules=('Taunt and Disable turns on the active Pokemon tokens; own move disabled on move tokens 13-16',
                  'the opponent\'s disabled move is not in this block: whichever form is chosen later, it arrives '
                  'as an appended companion block (a slot channel, or a rows or bag descriptor)',
                  _ELAPSED, _FROM_PUBLIC, _MID_TURN,
                  'Taunt: at most 2 turns active; Disable: at most 6 (a 2-5 roll, plus one when the target has no '
                  'move still queued that turn, ordinarily because it has already moved); own move disabled: a 0 or '
                  '1 flag',
                  _PIN),
           engine_facts=('Taunt and Disable counters and the disabled move', 'a random role for Disable',
                         'both public-state trackers')),
    _block('state.locked', 'STATE', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(V6_TOKENS, 2),
           columns=('locked_move_turns', 'chain_count'), divisors=(5.0, 5.0),
           rules=(_ELAPSED, _FROM_PUBLIC, _MID_TURN,
                  'locked_move_turns folds the ordinary lock (Outrage, Thrash, Petal Dance: at most 3), Bide (at most '
                  '3) and Uproar (at most 5); Bide and Uproar have their own volatile name rows, the ordinary lock has '
                  'none and is told apart by the last-move name column (a test on the producers)',
                  'chain_count: Rollout and Ice Ball, the uses so far in the current chain as the simulator counts '
                  'them (1 to 5); Fury Cutter, the consecutive successful hits so far (a hit on a substitute does not '
                  'advance it), capped at 5 (its power stops rising after the fourth)',
                  _PIN),
           engine_facts=('lock and chain counters',)),
    _block('state.stockpile', 'STATE', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(V6_TOKENS, 1),
           columns=('stockpile_count',), divisors=(3.0,), engine_facts=('a stockpile count',)),
    _block('rows.charge', 'ROWS', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(), columns=None, divisors=(),
           rules=('a volatile row for each two-turn move other than Solar Beam, whose row exists',),
           engine_facts=('the charge state generalised from Solar Beam', 'semi-invulnerability rules'),
           open_fields=(('v6_columns', 'V2 with the engine group records the move list'),)),
    _block('bag.overflow', 'BAG', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(V6_TOKENS, 6),
           columns=tuple(f'volatile_status_{n}' for n in range(7, 13)), divisors=(),
           rules=('padding id 0 adds nothing',
                  'declared only if the synthetic panel shows five or more simultaneous statuses')),
)


def v0_catalogue_block(key):
    """A catalogue descriptor by key (for example ``'state.hail.v1'``)."""
    for block in V0_CATALOGUE:
        if block.v6_key == key:
            return block
    raise ValueError('not in the V0 catalogue: ' + repr(key))
