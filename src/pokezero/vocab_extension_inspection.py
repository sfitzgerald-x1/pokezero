"""Inspection-only builders for an extended category vocabulary (the Gen 3 universe latch).

An :class:`~pokezero.category_vocab.ExtendedCategoryVocabulary` refuses every non-empty string-to-row lookup, always, so
no encoder, device catalog or observation can be built from one. The PURE functions here take the extended vocabulary as
an explicit argument and return, for inspection and tests, what its extension gives:

- :func:`rows` and :func:`enumerated`: the row of each category string, and whether it is enumerated;
- :func:`tokens_at`: the reverse lookup, the token that owns each row (integer rows only);
- :func:`ability_catalog_arrays`, :func:`item_catalog_arrays`, :func:`species_catalog_arrays`: the name space and
  category rows of the ability, item and species catalogs, as read-only NumPy arrays.

They return tuples and read-only NumPy arrays, never a device catalog. They read the extension's rows through
``category_vocab._extended_row_index``, which nothing else outside the tests reads, and no encoder, environment,
collection, search or training code imports this module (tests/test_vocab_device_catalogs.py scans for both). Letting an
encoder use extension rows is later work, gated by a registry of proven battle mechanics.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from types import MappingProxyType, SimpleNamespace
from typing import Iterable, Mapping

import numpy as np

from .category_vocab import (
    ExtendedCategoryVocabulary,
    _extended_row_index,
    category_token_at,
    normalize_category_value,
)
from .dex import normalize_id


@dataclass(frozen=True)
class CatalogArrays:
    """One catalog's name space and category rows, for inspection: ``names[0]`` is the empty padding name, ``ids`` maps
    a normalized name to its position, ``category[i]`` is the vocabulary row of ``names[i]`` and ``predicate[i]`` its
    set-source predicate (``None`` for species). Arrays are read-only."""

    names: tuple[str, ...]
    ids: Mapping[str, int]
    category: np.ndarray
    predicate: np.ndarray | None


def _require_extended(vocabulary) -> None:
    if type(vocabulary) is not ExtendedCategoryVocabulary:
        raise ValueError("the inspection builders take an ExtendedCategoryVocabulary; a plain vocabulary's own lookups "
                         "are the authority for its rows")


def rows(vocabulary: ExtendedCategoryVocabulary, values: Iterable[str | None]) -> tuple[int, ...]:
    """The row of each string in the extended vocabulary: 0 for an empty string, its base or extension row when
    enumerated (aliases and the dynamic-power collapse included), else the spare-row hash, exactly as the plain lookup
    computes it. Records no drift."""
    _require_extended(vocabulary)
    index = _extended_row_index(vocabulary)
    out = []
    for value in values:
        key = normalize_category_value(value)
        if not key:
            out.append(0)
            continue
        row = index.get(key)
        if row is None:
            digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
            row = 1 + len(vocabulary.tokens) + int.from_bytes(digest, "big") % vocabulary.oov_buckets
        out.append(row)
    return tuple(out)


def enumerated(vocabulary: ExtendedCategoryVocabulary, values: Iterable[str | None]) -> tuple[bool, ...]:
    """Whether each string resolves to an enumerated (base or extension) row, never a spare row."""
    _require_extended(vocabulary)
    index = _extended_row_index(vocabulary)
    return tuple(bool(key) and key in index for key in map(normalize_category_value, values))


def tokens_at(vocabulary: ExtendedCategoryVocabulary, row_values: Iterable[int]) -> tuple[str | None, ...]:
    """The reverse lookup: the token owning each row, None for padding, spare rows and rows outside the vocabulary.
    Rows must be integers; a fractional row raises TypeError."""
    _require_extended(vocabulary)
    return tuple(category_token_at(vocabulary, row) for row in row_values)


def enumerated_names(vocabulary: ExtendedCategoryVocabulary, *prefixes: str) -> frozenset[str]:
    """Normalized ids the vocabulary enumerates (base and extension tokens) under any of ``prefixes``."""
    _require_extended(vocabulary)
    return frozenset(normalize_id(token[len(prefix):]) for token in (*vocabulary.tokens, *vocabulary.extension)
                     for prefix in prefixes if token.startswith(prefix)) - {""}


def _row_view(vocabulary: ExtendedCategoryVocabulary) -> SimpleNamespace:
    # What the catalog compilers read from a vocabulary (tokens, spare rows, aliases, extension, the row index), for one
    # call inside this module. Never returned: callers get arrays only.
    return SimpleNamespace(tokens=vocabulary.tokens, oov_buckets=vocabulary.oov_buckets,
                           aliases=MappingProxyType(dict(vocabulary.aliases)), extension=vocabulary.extension,
                           _index=_extended_row_index(vocabulary))


def _frozen(values, dtype=np.int32) -> np.ndarray:
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


def _arrays(names, category, predicate=None) -> CatalogArrays:
    return CatalogArrays(tuple(names), MappingProxyType({normalize_id(name): i for i, name in enumerate(names) if i}),
                         _frozen(np.asarray(category)), None if predicate is None else _frozen(np.asarray(predicate)))


def _abilities(source, vocabulary, ability_names):
    from gpu_engine import public_abilities
    names = {normalize_id(name) for name in ability_names} | enumerated_names(
        vocabulary, "belief:possible_ability:", "ability:")
    return public_abilities.compile_abilities(source, _row_view(vocabulary), ability_names=tuple(sorted(names)))


def ability_catalog_arrays(source, vocabulary: ExtendedCategoryVocabulary, *, ability_names=()) -> CatalogArrays:
    """The ability catalog the device compiler would build from the extended vocabulary: the set source's abilities,
    ``ability_names``, and every ability the vocabulary enumerates (``belief:possible_ability:`` or ``ability:``), each
    with the row of its ``ability:<id>`` category. ``source`` is a compiled set source (public_belief.compile_source)."""
    _require_extended(vocabulary)
    catalog = _abilities(source, vocabulary, ability_names)
    return _arrays(catalog.names, catalog.device.category, catalog.device.predicate)


def item_catalog_arrays(source, vocabulary: ExtendedCategoryVocabulary, *, item_names=()) -> CatalogArrays:
    """The item catalog from the extended vocabulary: the set source's items, ``item_names``, and every item the
    vocabulary enumerates (``belief:possible_item:``), each with the row of its ``belief:possible_item:<id>`` category."""
    _require_extended(vocabulary)
    from gpu_engine import public_items
    names = {normalize_id(name) for name in item_names} | enumerated_names(vocabulary, "belief:possible_item:")
    catalog = public_items.compile_items(source, _row_view(vocabulary), item_names=tuple(sorted(names)))
    return _arrays(catalog.names, catalog.device.category, catalog.device.predicate)


def species_catalog_arrays(source, dex, vocabulary: ExtendedCategoryVocabulary, *, ability_names=()) -> CatalogArrays:
    """The species catalog from the extended vocabulary (its name space spans the dex, as for a plain vocabulary), with
    the row of each ``species:<name>`` category."""
    _require_extended(vocabulary)
    from gpu_engine import public_team
    view = _row_view(vocabulary)
    catalog = public_team.compile_species(source, dex, view, _abilities(source, vocabulary, ability_names))
    return _arrays(catalog.names, catalog.device.species_category)
