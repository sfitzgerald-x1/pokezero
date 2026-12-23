"""The rows blocks of v6: the string-to-row index of the extended vocabulary, unknown-row name dropout, and the one
vocabulary boundary of a v6 run (``V6Vocabulary``).

An extended vocabulary refuses every lookup to its v5 consumers, because a row is observation coverage and not battle
mechanics support. This module does not change that refusal. It builds the v6 index from the vocabulary's PUBLIC ordered
strings and sizes, and only for the exact frozen lineage the v6 catalogue declares: groups 1, 2 and 3 on the v4
configuration, 898 extension rows, over the registered v4 base (its ordered tokens, aliases and spare-row count, by
``vocab_extension_groups.declared_base_identity``). The index is used behind ``pokezero.v6_admission``.

``bind_vocabulary`` checks a vocabulary once and returns an immutable ``V6Vocabulary`` that owns its own copy. The model
configuration holds it, and every table indexed by a name row is derived from it: the property table, the belief rows of
the slot lanes and the volatile rows. No entry point takes such a table from a caller.

A name that has no row is refused, never hashed into a spare row.
"""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType

import numpy as np

from . import vocab_extension_groups as groups
from .category_vocab import (DYNAMIC_POWER_FAMILIES, DYNAMIC_POWER_MOVES, DYNAMIC_POWER_RANGE, CategoryVocabulary,
                             ExtendedCategoryVocabulary, category_identity_payload, copy_category_vocabulary,
                             normalize_category_value)
from .v6_catalogue import CHARGE_MOVES
from .v6_property import property_table

# rows.unknown.v1's columns: the name family each unknown row stands for.
UNKNOWN_FAMILIES = MappingProxyType({
    'own_move': 'move:', 'possible_move': 'belief:possible_move:', 'possible_ability': 'belief:possible_ability:',
    'possible_item': 'belief:possible_item:', 'traced_ability': 'ability:', 'species': 'species:'})
UNKNOWN_MARKER = '#unknown'
UNKNOWN_ROWS = tuple(sorted(prefix + UNKNOWN_MARKER for prefix in UNKNOWN_FAMILIES.values()))   # extension group 2
CHARGE_ROWS = tuple('volatile:' + move for move in CHARGE_MOVES)                                  # extension group 3
EXTENSION_ROWS = 898
LINEAGE_REFUSAL = 'the v6 rows are defined over extension groups 1..3 of the v4 configuration'
NO_ROW = 'a name without a row is refused, never hashed'
BASE_REFUSAL = 'a v6 vocabulary has the registered v4 base: its exact ordered tokens, aliases and spare rows'
BOUND_REFUSAL = 'a V6Vocabulary is built only by v6_rows.bind_vocabulary'


def _check_base(vocabulary):
    declared = groups.declared_base_identity(include_turn_merged=False, include_feature_pack_v4=True)
    actual = groups.base_identity(vocabulary)
    if actual != declared:
        raise ValueError(f'{BASE_REFUSAL}: declared {declared}, given {actual}')


def check_vocabulary(vocabulary):
    """The vocabulary, refused unless its extension is exactly the three declared groups, in order, over the registered
    v4 base. Group k's rows then sit at its declared offsets, since a row is the base size plus its place in the
    extension."""
    if type(vocabulary) is not ExtendedCategoryVocabulary:
        raise ValueError(f'{LINEAGE_REFUSAL}: got {type(vocabulary).__name__}')
    group1 = groups.group1(include_turn_merged=False, include_feature_pack_v4=True)
    if tuple(vocabulary.extension) != group1 + UNKNOWN_ROWS + CHARGE_ROWS or len(vocabulary.extension) != EXTENSION_ROWS:
        raise ValueError(f'{LINEAGE_REFUSAL}: the extension holds {len(vocabulary.extension)} other rows')
    _check_base(vocabulary)
    return vocabulary


def category_identity(vocabulary):
    """The SHA-256 of a vocabulary's whole identity payload, in the form v5 configurations and observations state it
    (``gpu_engine.private_team.vocabulary_binding``; a test compares the two)."""
    payload = json.dumps(category_identity_payload(vocabulary), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def frozen_array(value):
    """A copy of an array over immutable bytes: its write flag cannot be set again."""
    return np.frombuffer(np.ascontiguousarray(value).tobytes(), value.dtype).reshape(value.shape)


_BUILT_BY_BIND = object()


class V6Vocabulary:
    """A checked vocabulary and its identities. Immutable, holding its own copy; built only by ``bind_vocabulary``. Two
    are equal when their category identities are."""
    __slots__ = ('_vocabulary', '_index', '_category_sha256')

    def __init__(self, token=None, *values):
        if token is not _BUILT_BY_BIND or len(values) != len(V6Vocabulary.__slots__):
            raise TypeError(BOUND_REFUSAL)
        for name, value in zip(V6Vocabulary.__slots__, values):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        raise AttributeError('a bound vocabulary is immutable')

    def __delattr__(self, name):
        raise AttributeError('a bound vocabulary is immutable')

    def __reduce__(self):
        raise TypeError(BOUND_REFUSAL)

    def __eq__(self, other):
        return type(other) is V6Vocabulary and other._category_sha256 == self._category_sha256

    def __hash__(self):
        return hash(self._category_sha256)

    @property
    def category_sha256(self):
        return self._category_sha256

    @property
    def extended(self):
        return bool(self._vocabulary.extension)

    @property
    def size(self):
        return self._vocabulary.size

    @property
    def base_rows(self):
        return self._vocabulary.base_size

    @property
    def index(self):
        """The read-only ``{normalized string: row}`` index."""
        return self._index

    def property_table(self):
        """The property table of exactly this vocabulary, computed here and read-only."""
        return frozen_array(property_table(self._vocabulary))

    def volatile_rows(self, names):
        """Read-only int64 ``[names]``: the ``volatile:`` row of each entry of the public tracker's name tuple, whose
        first entry is the empty name (row 0). A name without a row is refused."""
        if type(names) is not tuple or not names or names[0] != '' or '' in names[1:] or len(set(names)) != len(names):
            raise ValueError('a tuple of distinct volatile names after one empty name is required')
        return frozen_array(np.array([0] + [encode(self._index, 'volatile:' + name) for name in names[1:]], np.int64))


def bind_vocabulary(vocabulary):
    """The ``V6Vocabulary`` of the registered v4 base, plain or with exactly extension groups 1..3. The copy is made
    first, and the copy is what is checked."""
    if type(vocabulary) not in (CategoryVocabulary, ExtendedCategoryVocabulary):
        raise ValueError(f'{LINEAGE_REFUSAL}: got {type(vocabulary).__name__}')
    owned = copy_category_vocabulary(vocabulary, MappingProxyType(dict(vocabulary.aliases)))
    if owned.extension:
        index = row_index(owned)
    else:
        _check_base(owned)
        index = MappingProxyType(_base_index(owned))
    return V6Vocabulary(_BUILT_BY_BIND, owned, index, category_identity(owned))


def _base_index(vocabulary):
    index = {normalize_category_value(token): row for row, token in enumerate(vocabulary.tokens, 1)}
    for alias, target in vocabulary.aliases.items():
        row = index.get(normalize_category_value(target))
        if row is not None:
            index[normalize_category_value(alias)] = row
    return index


def row_index(vocabulary):
    """The read-only ``{normalized string: row}`` index of a checked vocabulary, resolved in the vocabulary's own order:
    base strings, aliases onto base strings, aliases onto extension strings, dynamic-power spellings of extension moves,
    then extension strings."""
    check_vocabulary(vocabulary)
    index = _base_index(vocabulary)
    aliases = [(normalize_category_value(a), normalize_category_value(t)) for a, t in vocabulary.aliases.items()]
    extension = {token: vocabulary.base_size + k for k, token in enumerate(vocabulary.extension)}
    for alias, target in aliases:
        if target in extension:
            index.setdefault(alias, extension[target])
    for family in DYNAMIC_POWER_FAMILIES:
        for move in DYNAMIC_POWER_MOVES:
            if family + move in extension:
                for power in DYNAMIC_POWER_RANGE:
                    if f'{family}{move}{power}' not in extension:
                        index.setdefault(f'{family}{move}{power}', extension[family + move])
    index.update(extension)
    return MappingProxyType(index)


def encode(index, value):
    """The row of one name: 0 for an empty name, refused when the name has no row."""
    name = normalize_category_value(value)
    if not name:
        return 0
    if name not in index:
        raise ValueError(f'{NO_ROW}: {name!r}')
    return index[name]


def unknown_row_map(vocabulary):
    """int64 ``[vocabulary.size]``: the unknown row of the family each row belongs to, or the row itself when it names no
    entity of a declared family (padding, spare rows, structural strings, and the unknown rows)."""
    index = row_index(vocabulary)
    unknown = {prefix: index[prefix + UNKNOWN_MARKER] for prefix in UNKNOWN_FAMILIES.values()}
    mapping = np.arange(vocabulary.size, dtype=np.int64)
    for string, row in index.items():
        prefix = string[:string.rfind(':') + 1]
        if prefix in unknown:
            mapping[row] = unknown[prefix]
    return mapping


def drop_names(ids, dropped, mapping):
    """Name dropout: ``ids`` with every position where the bool array ``dropped`` is true replaced by its family's
    unknown row. Padding and rows without a declared family are unchanged. A training augmentation: the caller draws
    ``dropped``, and writes ``slot.v1`` from the ids BEFORE dropout."""
    ids, dropped = np.asarray(ids), np.asarray(dropped)
    if ids.dtype != np.int64 or dropped.dtype != np.bool_ or ids.shape != dropped.shape:
        raise ValueError('name dropout takes int64 ids and a bool mask of the same shape')
    if ids.size and (ids.min() < 0 or ids.max() >= len(mapping)):
        raise ValueError('a name id outside the vocabulary cannot be dropped')
    return np.where(dropped, mapping[ids], ids)
