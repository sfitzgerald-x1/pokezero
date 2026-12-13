"""The v6 input contract, skeleton only: schema strings, block descriptors, the block declaration and its digest, and
the v6 observation type. It declares; it admits nothing.

v6 is the v5 observation, unchanged, plus an ordered list of declared blocks. Each block has a name and a version,
starts at zero weight and is either absent (no key, no tensor) or present. Nothing here encodes, trains, collects,
searches or plays: no existing consumer imports this module, and every v5 consumer refuses its types (they are not
subclasses of anything a v5 consumer accepts, and every public name they expose starts with ``v6_``, so no duck-typed
v5 reader finds an attribute it knows). See docs/v6_contract.md.

Descriptors are values. A declaration holds its descriptors by value, in order, and its digest covers every field of
every descriptor in that order, so a reorder, a removal or an in-place edit of any declared block gives a different
digest, and ``v6_extend`` only appends. A field that a later pull request fixes is OPEN: its value is ``None`` and the
field is named in ``v6_open`` with who fills it. Filling it is an edit of the descriptor and so gives a new digest. A
block with any open field can be named in a declaration but cannot carry observation data.

The v5-over-v6 identity: a v6 observation whose blocks are all absent or all zero projects to exactly its v5
observation (``v6_project_v5``). A non-zero block has no v5 projection and is refused.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
import re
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

_NAME = re.compile(r'[a-z][a-z_]*(\.[a-z][a-z_]*)*')


def _canonical(value):
    """Canonical bytes: sorted keys, no whitespace, ASCII only, finite numbers. Independent of dict insertion order and
    of the Python version (json with these settings is a fixed function of the value)."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _sha(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _strings(value, what, *, allow_empty=True):
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(what + ' must be a sequence of strings')
    value = tuple(value)
    if any(type(item) is not str or not item or item != item.strip() for item in value):
        raise ValueError(what + ' must be non-empty strings')
    if not allow_empty and not value:
        raise ValueError(what + ' must not be empty')
    return value


def _ints(value, what):
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(what + ' must be a sequence of integers')
    value = tuple(value)
    if any(type(item) is not int for item in value):
        raise ValueError(what + ' must be integers')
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
        if type(self.v6_name) is not str or _NAME.fullmatch(self.v6_name) is None:
            raise ValueError('block name must be dotted lowercase words')
        if type(self.v6_version) is not int or self.v6_version < 1:
            raise ValueError('block version must be a positive integer')
        if self.v6_status != 'DECLARED_ONLY':
            raise ValueError(LIVE_REFUSAL)
        if self.v6_initial_weight != INITIAL_WEIGHT:
            raise ValueError('every block starts at zero weight')
        if type(self.v6_kind) is not str or self.v6_kind not in _KIND_TABLE:
            raise ValueError('unknown block kind')
        if (self.v6_carrier, self.v6_entry) != _KIND_TABLE[self.v6_kind]:
            raise ValueError('carrier and entry point are fixed by the block kind')
        tokens = _ints(self.v6_tokens, 'tokens')
        if tokens != tuple(sorted(set(tokens))) or any(not 0 <= t < V6_TOKENS for t in tokens):
            raise ValueError('tokens must be sorted, unique positions in 0..28')
        if (self.v6_kind == 'LABELS') != (not tokens):
            raise ValueError('a label block enters no token; every other block enters at least one')
        object.__setattr__(self, 'v6_tokens', tokens)
        object.__setattr__(self, 'v6_engine_facts', _strings(self.v6_engine_facts, 'engine facts'))
        self._check_open()
        for name, convert in (('v6_columns', lambda v: _strings(v, 'columns')),
                              ('v6_rules', lambda v: _strings(v, 'rules')),
                              ('v6_shape', lambda v: _ints(v, 'shape')),
                              ('v6_divisors', self._divisors)):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, convert(getattr(self, name)))
        if self.v6_rank is not None and (type(self.v6_rank) is not int or self.v6_rank < 0):
            raise ValueError('rank must be a non-negative integer (0: no low-rank map)')
        if self.v6_rank and self.v6_kind != 'SLOT':
            raise ValueError('only a slot block has a low-rank map')
        self._check_shape()

    def _check_open(self):
        entries = self.v6_open
        if isinstance(entries, (str, bytes)) or not isinstance(entries, (tuple, list)):
            raise ValueError('open fields are a sequence of (field, filler) pairs')
        entries = tuple(tuple(e) if isinstance(e, (tuple, list)) else e for e in entries)
        if any(type(e) is not tuple or len(e) != 2 for e in entries):
            raise ValueError('open fields are (field, filler) pairs')
        fields = tuple(e[0] for e in entries)
        _strings(tuple(e[1] for e in entries), 'open-field fillers')
        if any(f not in OPENABLE for f in fields) or len(set(fields)) != len(fields) or fields != tuple(
                f for f in OPENABLE if f in fields):
            raise ValueError('open fields must be distinct openable fields, in field order')
        for name in OPENABLE:
            if (getattr(self, name) is None) != (name in fields):
                raise ValueError('a field is None exactly when it is listed as open: ' + name)
        object.__setattr__(self, 'v6_open', entries)

    def _divisors(self, value):
        if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
            raise ValueError('divisors must be a sequence of positive numbers')
        result = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(item) or item <= 0:
                raise ValueError('divisors must be finite positive numbers')
            result.append(float(item))
        return tuple(result)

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
        """The descriptor as plain JSON values, every field included (open fields as null)."""
        return {'name': self.v6_name, 'version': self.v6_version, 'kind': self.v6_kind, 'carrier': self.v6_carrier,
                'entry': self.v6_entry, 'tokens': list(self.v6_tokens),
                'shape': None if self.v6_shape is None else list(self.v6_shape),
                'columns': None if self.v6_columns is None else list(self.v6_columns),
                'divisors': None if self.v6_divisors is None else list(self.v6_divisors),
                'rank': self.v6_rank, 'rules': None if self.v6_rules is None else list(self.v6_rules),
                'engine_facts': list(self.v6_engine_facts), 'status': self.v6_status,
                'initial_weight': self.v6_initial_weight, 'open': [list(e) for e in self.v6_open]}


def _base_identity():
    """The v5 contract a v6 declaration extends: its two schema strings and its contract-descriptor digest."""
    return {'observation_schema': _v5.OBSERVATION_SCHEMA_VERSION_V5, 'training_schema': _v5.TRAINING_CONTRACT_SCHEMA,
            'contract_descriptor_sha256': _v5._sha(_v5.contract_descriptor())}


@dataclass(frozen=True)
class V6Declaration:
    """An ordered, frozen list of block descriptors, held by value. One version per block name. May be empty (the v5
    identity case). Grows only by ``v6_extend``, which appends."""
    v6_blocks: tuple

    def __post_init__(self):
        blocks = self.v6_blocks
        if isinstance(blocks, (str, bytes)) or not isinstance(blocks, (tuple, list)):
            raise ValueError('a declaration is a sequence of block descriptors')
        blocks = tuple(blocks)
        if any(type(b) is not V6BlockDescriptor for b in blocks):
            raise ValueError('a declaration holds exact V6BlockDescriptor values')
        names = [b.v6_name for b in blocks]
        if len(set(names)) != len(names):
            raise ValueError('a block name may appear once per declaration')
        object.__setattr__(self, 'v6_blocks', blocks)

    def v6_payload(self):
        return {'schema': V6_DECLARATION_SCHEMA, 'observation_schema': OBSERVATION_SCHEMA_VERSION_V6,
                'training_schema': TRAINING_CONTRACT_SCHEMA_V6, 'base': _base_identity(),
                'blocks': [b.v6_payload() for b in self.v6_blocks]}

    @property
    def v6_digest(self):
        """SHA-256 of the canonical declaration payload: the identity of this exact ordered block list."""
        return _sha(self.v6_payload())

    @property
    def v6_keys(self):
        return tuple(b.v6_key for b in self.v6_blocks)

    def v6_block(self, key):
        for block in self.v6_blocks:
            if block.v6_key == key:
                return block
        raise ValueError('block not declared: ' + repr(key))

    def v6_extend(self, *blocks):
        """A new declaration: these blocks appended after every declared block. Nothing is renumbered or replaced."""
        return V6Declaration(self.v6_blocks + tuple(blocks))

    def v6_is_extension_of(self, parent):
        """True when ``parent``'s blocks are exactly this declaration's first blocks, in order, unchanged."""
        if type(parent) is not V6Declaration:
            raise ValueError('a V6Declaration is required')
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


def _tensor(value, shape, dtype, key):
    """Nested tuples of the declared shape and element type (numpy arrays accepted and copied to tuples)."""
    value = value.tolist() if hasattr(value, 'tolist') else value
    if not shape:
        raise ValueError('internal: observation tensors have a shape')

    def build(node, depth):
        if depth == len(shape):
            if dtype == 'int64':
                if type(node) is not int or node < 0:
                    raise ValueError('name columns are non-negative integer rows: ' + key)
                return node
            if isinstance(node, bool) or not isinstance(node, Real) or not math.isfinite(node):
                raise ValueError('block values must be finite real numbers: ' + key)
            return float(node)
        if isinstance(node, (str, bytes)) or not isinstance(node, (tuple, list)) or len(node) != shape[depth]:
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
        if self.v6_schema_version != OBSERVATION_SCHEMA_VERSION_V6:
            raise ValueError('v6 observation schema required')
        data = self.v6_block_data
        if isinstance(data, Mapping):
            data = tuple(data.items())
        if isinstance(data, (str, bytes)) or not isinstance(data, (tuple, list)):
            raise ValueError('block data is a mapping or a sequence of (key, tensor) pairs')
        data = tuple(tuple(pair) if isinstance(pair, (tuple, list)) else pair for pair in data)
        if any(type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str for pair in data):
            raise ValueError('block data is (key, tensor) pairs')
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
    return {'schema': V6_CONTRACT_DESCRIPTOR_SCHEMA, 'observation_schema': OBSERVATION_SCHEMA_VERSION_V6,
            'training_schema': TRAINING_CONTRACT_SCHEMA_V6, 'base': _base_identity(),
            'declaration_schema': V6_DECLARATION_SCHEMA, 'declaration_sha256': declaration.v6_digest,
            'blocks': list(declaration.v6_keys), 'admission': 'NONE'}


def _block(name, kind, tokens, *, shape, columns, divisors, rank=0, rules=(), engine_facts=(), open_fields=()):
    carrier, entry = _KIND_TABLE[kind]
    return V6BlockDescriptor(v6_name=name, v6_version=1, v6_kind=kind, v6_carrier=carrier, v6_entry=entry,
                             v6_tokens=tuple(tokens), v6_shape=shape, v6_columns=columns, v6_divisors=divisors,
                             v6_rank=rank, v6_rules=rules, v6_engine_facts=tuple(engine_facts),
                             v6_status='DECLARED_ONLY', v6_initial_weight=INITIAL_WEIGHT, v6_open=tuple(open_fields))


_SIDES = ('own', 'opponent')
# The V0 catalogue: the blocks the v6 design lists (its items 1-12 and 14; item 13, the calculator under v6, is a
# calculator version, not a block). A catalogue is not a declaration: a run declares the blocks it wants, in its order.
V0_CATALOGUE = (
    _block('rows.universe', 'ROWS', ALL_TOKENS, shape=(), columns=('move', 'hidden_power_typed', 'ability', 'item',
           'species_forme'), divisors=(), rules=None,
           engine_facts=('an admitted encode path for the extended vocabulary (V1)',
                         'the reverse lookups admit extension rows (V1)'),
           open_fields=(('v6_rules', 'V2: ordered extension groups, row strings and row count'),)),
    _block('rows.unknown', 'ROWS', ALL_TOKENS, shape=(), divisors=(), rules=None,
           columns=('own_move', 'possible_move', 'possible_ability', 'possible_item', 'traced_ability', 'species'),
           open_fields=(('v6_rules', 'V2: the row string and position of each family\'s unknown row'),)),
    _block('labels.appended', 'LABELS', (), shape=(), columns=None, divisors=(),
           rules=('a training label only, never a play-time input',
                  'classes follow every plain switch class (v5_label_extension.AppendedMoveLabels)'),
           engine_facts=('the move id of the opponent action, already produced',),
           open_fields=(('v6_columns', 'V4: the class list (typed Hidden Power classes unsettled)'),)),
    _block('property', 'TABLE', ALL_TOKENS, shape=(), columns=None, divisors=(),
           rules=('one row per vocabulary row that names a move, ability or item; zero elsewhere',
                  'token term: the sum over the token\'s name columns of the row\'s properties, times one matrix'),
           open_fields=(('v6_columns', 'V3: property columns built from the simulator data'),)),
    _block('slot', 'SLOT', OPPONENT_POKEMON_TOKENS, shape=(6, 24, 2),
           columns=('probability_now', 'probability_before_any_reveal'), divisors=(1.0, 1.0), rank=None, rules=None,
           engine_facts=('device belief lane weights, per-lane moves, ability and item, and bucket ids',
                         'the off-list factor needs S6'),
           open_fields=(('v6_rank', 'the Captain, when the model lane needs it'),
                        ('v6_rules', 'V5: the bucket fill order (2 ability, 6 item, 16 move buckets)'))),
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
           divisors=None,
           engine_facts=('a pending Future Sight or Doom Desire counter, stored damage and source per side',
                         'a search-world constructor that builds the state'),
           open_fields=(('v6_divisors', 'V6: read from the pinned simulator'),)),
    _block('state.restrict', 'STATE', tuple(range(1, 17)), shape=None, columns=None, divisors=None, rules=None,
           engine_facts=('Taunt and Disable counters and the disabled move', 'a random role for Disable',
                         'both public-state trackers'),
           open_fields=(('v6_shape', 'the Captain: how the opponent\'s disabled move is represented'),
                        ('v6_columns', 'the Captain, then V6: Taunt turns, Disable turns, own move disabled, and '
                                       'the opponent\'s disabled move'),
                        ('v6_divisors', 'V6: read from the pinned simulator'),
                        ('v6_rules', 'the Captain: slot channel or name column for the opponent\'s disabled move'))),
    _block('state.locked', 'STATE', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(V6_TOKENS, 2),
           columns=('locked_move_turns', 'chain_count'), divisors=None,
           engine_facts=('lock and chain counters',),
           open_fields=(('v6_divisors', 'V6: read from the pinned simulator'),)),
    _block('state.stockpile', 'STATE', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(V6_TOKENS, 1),
           columns=('stockpile_count',), divisors=(3.0,), engine_facts=('a stockpile count',)),
    _block('rows.charge', 'ROWS', OWN_POKEMON_TOKENS + OPPONENT_POKEMON_TOKENS, shape=(), columns=None, divisors=(),
           rules=('a volatile row for each two-turn move other than Solar Beam, whose row exists',),
           engine_facts=('the charge state generalised from Solar Beam', 'semi-invulnerability rules'),
           open_fields=(('v6_columns', 'V2 with the engine group: the move list'),)),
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
