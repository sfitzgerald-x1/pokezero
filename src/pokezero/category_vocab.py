"""Direct string→row category vocabulary for the closed Gen 3 randbat universe.

Replaces the legacy ``stable_category_id`` 1,000,000-bucket hash: every categorical token
string the encoder emits is mapped to a small, stable embedding-row index by direct lookup in
an enumerated, sorted vocabulary. Row 0 is padding; rows ``1..len(tokens)`` are the closed
vocabulary; the final ``oov_buckets`` rows are a graceful-degradation safety net for any string
not in the closed universe (collisions only ever occur among genuinely out-of-vocabulary
strings, which the lean encoding makes vanishingly rare).

:class:`ExtendedCategoryVocabulary` appends further enumerated rows AFTER the spare block. Its base part (tokens, spare
rows, alias resolution) is exactly a :class:`CategoryVocabulary`: every base string, alias and spare-row hash resolves
to the same row as in the plain vocabulary, and an extension that would redirect any of them is refused. The plain class
keeps its three dataclass fields, so every serializer of a plain vocabulary sees exactly what it saw before extensions
existed.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import logging
import operator
from typing import Iterable, Iterator, Mapping

logger = logging.getLogger("pokezero.category_vocab")


def normalize_category_value(value: str | None) -> str:
    """Match the encoder's normalization: stripped, lowercased."""
    return str(value or "").strip().lower()


# Showdown names Return and Frustration with their resolved power in some request fields (``return102``,
# ``frustration1``; 1..102 at any happiness). The default vocabulary aliases these strings onto the plain move for the
# moves it enumerates (randbat_vocab.DYNAMIC_POWER_MOVE_ALIASES); an extended vocabulary applies the same collapse to
# the extension's moves (ExtendedCategoryVocabulary). Families and range mirror randbat_vocab.gen3_category_string_aliases.
DYNAMIC_POWER_MOVES = ("return", "frustration")
DYNAMIC_POWER_FAMILIES = ("move:", "tt2_move:")
DYNAMIC_POWER_RANGE = range(1, 103)


def category_token_at(vocabulary: "CategoryVocabulary", row: int) -> str | None:
    """The enumerated token that owns embedding row ``row``, or None for padding, a spare (hashed) row or a row
    outside the vocabulary. The inverse of :meth:`CategoryVocabulary.encode` on enumerated tokens: base rows
    ``1..len(tokens)`` and, for an extended vocabulary, extension rows ``base_size..size-1``.

    ``row`` must be an integer (``int``, ``bool`` or a numpy integer scalar): a fractional or otherwise non-integer value
    raises TypeError, as the reverse lookups did when they indexed ``tokens`` directly, instead of being truncated
    onto a valid row."""
    row = operator.index(row)
    if 1 <= row <= len(vocabulary.tokens):
        return vocabulary.tokens[row - 1]
    extension = vocabulary.extension
    offset = 1 + len(vocabulary.tokens) + vocabulary.oov_buckets
    if extension and offset <= row < offset + len(extension):
        return extension[row - offset]
    return None


# Fail-closed admission of an extended vocabulary. The Gen 3 universe latch gives public observation coverage, not
# battle-mechanics support: an extended vocabulary has rows for names (Rain Dish, Chesto Berry, ...) whose effects the
# device engine does not implement. So every string-to-row lookup of an ExtendedCategoryVocabulary (encode,
# is_enumerated, and the row index the device catalogs read) refuses unless the caller has entered observation_only().
# No play, search, collection or training path enters it; lifting this requires a registry of proven mechanics. A plain
# CategoryVocabulary is not affected: its class and every consumer's code are unchanged.
_OBSERVATION_ONLY: ContextVar[bool] = ContextVar("pokezero_category_vocab_observation_only", default=False)
EXTENDED_VOCABULARY_REFUSAL = (
    "extended category vocabulary refused: the Gen 3 universe latch gives public observation coverage, not "
    "battle-mechanics support; look rows up only inside category_vocab.observation_only(), for observation-only use"
)


@contextmanager
def observation_only() -> Iterator[None]:
    """The explicit acknowledgement that what is built or encoded inside is used only to represent public
    observations, never to play, search, collect or train. Only inside it may an extended vocabulary look up rows."""
    token = _OBSERVATION_ONLY.set(True)
    try:
        yield
    finally:
        _OBSERVATION_ONLY.reset(token)


@dataclass(frozen=True)
class CategoryVocabulary:
    """Maps normalized category strings to compact embedding rows."""

    tokens: tuple[str, ...]
    oov_buckets: int = 16
    # alias token -> base token (e.g. cosmetic-forme species collapsed onto the base species).
    aliases: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.oov_buckets < 1:
            raise ValueError("oov_buckets must be >= 1.")
        index: dict[str, int] = {}
        for row, token in enumerate(self.tokens, start=1):
            normalized = normalize_category_value(token)
            if not normalized:
                raise ValueError("category vocabulary tokens must be non-empty.")
            if normalized in index:
                raise ValueError(f"duplicate category token after normalization: {normalized!r}.")
            index[normalized] = row
        # Resolve aliases to the base token's row (base must be in the vocabulary).
        for alias, base in self.aliases.items():
            base_row = index.get(normalize_category_value(base))
            if base_row is not None:
                index[normalize_category_value(alias)] = base_row
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "_oov_offset", 1 + len(self.tokens))
        # Drift signal: distinct strings that fell through to the OOV band. In the closed
        # randbat universe this stays empty; anything here means a token the encoder emits is
        # missing from the vocabulary (dex update, un-aliased forme, new token kind, or a bug).
        object.__setattr__(self, "_observed_oov", set())

    # Not a dataclass field: a plain vocabulary has no extension (see ExtendedCategoryVocabulary).
    extension = ()

    @property
    def size(self) -> int:
        """Total embedding rows: padding + vocabulary + OOV buckets."""
        return 1 + len(self.tokens) + self.oov_buckets

    @property
    def base_size(self) -> int:
        """Rows of the base part: padding + vocabulary + OOV buckets (equal to ``size`` without an extension)."""
        return 1 + len(self.tokens) + self.oov_buckets

    def without_extension(self) -> "CategoryVocabulary":
        """The base vocabulary (this one: a plain vocabulary has no extension)."""
        return self

    @property
    def observed_oov_tokens(self) -> frozenset[str]:
        """Distinct out-of-vocabulary strings seen by :meth:`encode` (drift signal; empty is healthy)."""
        return frozenset(self._observed_oov)  # type: ignore[attr-defined]

    def is_enumerated(self, value: str | None) -> bool:
        """True when ``value`` resolves to an enumerated row (never the OOV band).

        Side-effect-free (no drift-warning state): the schema-conditional encode guards
        use this to refuse a vocabulary that lacks a schema's label families instead of
        silently hashing known-family tokens (review MED-2).
        """
        normalized = normalize_category_value(value)
        return bool(normalized) and normalized in self._index  # type: ignore[attr-defined]

    def encode(self, value: str | None) -> int:
        """Return the embedding row for a category string (0 = padding for empty)."""
        normalized = normalize_category_value(value)
        if not normalized:
            return 0
        row = self._index.get(normalized)  # type: ignore[attr-defined]
        if row is not None:
            return row
        # Out-of-vocabulary: deterministic bucket in the reserved safety-net block.
        digest = hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).digest()
        oov_row = self._oov_offset + (int.from_bytes(digest, "big") % self.oov_buckets)  # type: ignore[attr-defined]
        observed = self._observed_oov  # type: ignore[attr-defined]
        if normalized not in observed:
            # Warn once per distinct token so genuine drift is visible without flooding hot paths.
            observed.add(normalized)
            logger.warning(
                "category-vocab drift: %r is outside the closed Gen 3 randbat universe; "
                "hashed to safety-net row %d. This token should be enumerated, not hashed.",
                normalized,
                oov_row,
            )
        return oov_row


def build_category_vocabulary(
    tokens: Iterable[str],
    *,
    oov_buckets: int = 16,
    aliases: Mapping[str, str] | None = None,
    extension: Iterable[str] = (),
) -> CategoryVocabulary:
    """Build a vocabulary from category strings (deduped + sorted for a stable row order).

    With ``extension``, the normalized extension strings that the base vocabulary does not already resolve are appended
    after the spare block in the given order (first occurrence kept), giving an :class:`ExtendedCategoryVocabulary`.
    Without, the result is exactly the plain vocabulary this function always returned.
    """
    sorted_tokens = tuple(sorted({normalize_category_value(t) for t in tokens if normalize_category_value(t)}))
    base = CategoryVocabulary(tokens=sorted_tokens, oov_buckets=oov_buckets, aliases=dict(aliases or {}))
    ordered: dict[str, None] = {}
    for token in extension:
        normalized = normalize_category_value(token)
        if normalized and not base.is_enumerated(normalized):
            ordered.setdefault(normalized, None)
    if not ordered:
        return base
    return ExtendedCategoryVocabulary(tokens=sorted_tokens, oov_buckets=oov_buckets, aliases=dict(aliases or {}),
                                      extension=tuple(ordered))


@dataclass(frozen=True)
class ExtendedCategoryVocabulary(CategoryVocabulary):
    """A :class:`CategoryVocabulary` with extension rows after the spare block.

    Resolution is layered so that no string the base vocabulary resolves can change row: the base index (tokens and the
    base alias resolution) is built by the unchanged base constructor; extension tokens then take rows
    ``base_size .. base_size + len(extension) - 1`` in the given order; finally an alias whose key the base left
    unresolved (so it hashed into a spare row) and whose target is an extension token resolves to that row; so does a
    dynamic-power string of an extension move (``move:frustration102`` when ``move:frustration`` is an extension token
    and the base leaves the suffixed string unresolved). An extension token that the base already resolves, or that is
    an alias key, is refused.
    """

    extension: tuple[str, ...] = ()

    # The row index sits behind the admission guard: reading it (encode, is_enumerated, the device catalogs'
    # _static_category, ...) outside observation_only() raises. The base constructor's write lands in _rows.
    @property
    def _index(self) -> dict[str, int]:
        if _OBSERVATION_ONLY.get() is not True:
            raise ValueError(EXTENDED_VOCABULARY_REFUSAL)
        return self.__dict__["_rows"]

    @_index.setter
    def _index(self, value: Mapping[str, int]) -> None:
        self.__dict__["_rows"] = value

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "extension", tuple(self.extension))
        if not self.extension:
            raise ValueError("an extended category vocabulary needs at least one extension token; use CategoryVocabulary.")
        index: dict[str, int] = dict(self.__dict__["_rows"])
        alias_keys = {normalize_category_value(alias) for alias in self.aliases}
        offset = 1 + len(self.tokens) + self.oov_buckets
        extension_rows: dict[str, int] = {}
        for position, token in enumerate(self.extension):
            if not isinstance(token, str) or not token or normalize_category_value(token) != token:
                raise ValueError("category vocabulary extension tokens must be non-empty and normalized.")
            if token in index:
                raise ValueError(f"extension token {token!r} is already resolved by the base vocabulary.")
            if token in alias_keys:
                raise ValueError(f"extension token {token!r} is an alias key; it would conflict with the alias.")
            if token in extension_rows:
                raise ValueError(f"duplicate extension token {token!r}.")
            extension_rows[token] = offset + position
        for alias, target in self.aliases.items():
            key = normalize_category_value(alias)
            row = extension_rows.get(normalize_category_value(target))
            if row is not None and key not in index:
                index[key] = row
        # Dynamic-power move strings (``move:frustration102``): the base aliases them only for its own moves, so an
        # extension move of this kind gets the same collapse here, under the same rule as an alias onto an extension
        # token (only keys the base left unresolved). A rule, not data: it is a function of the extension, which every
        # identity already hashes.
        for family in DYNAMIC_POWER_FAMILIES:
            for move in DYNAMIC_POWER_MOVES:
                row = extension_rows.get(f"{family}{move}")
                if row is None:
                    continue
                for power in DYNAMIC_POWER_RANGE:
                    key = f"{family}{move}{power}"
                    if key not in index and key not in extension_rows:
                        index[key] = row
        index.update(extension_rows)
        object.__setattr__(self, "_index", index)

    @property
    def size(self) -> int:
        """Total embedding rows: padding + vocabulary + OOV buckets + extension."""
        return 1 + len(self.tokens) + self.oov_buckets + len(self.extension)

    def without_extension(self) -> CategoryVocabulary:
        """The plain vocabulary with the same tokens, spare rows and aliases (aliases into extension tokens are left
        unresolved there, exactly as before the extension existed)."""
        return CategoryVocabulary(tokens=self.tokens, oov_buckets=self.oov_buckets, aliases=self.aliases)


def copy_category_vocabulary(vocabulary: CategoryVocabulary, aliases: Mapping[str, str] | None = None) -> CategoryVocabulary:
    """A fresh vocabulary of the same class and content (optionally with a different aliases mapping object)."""
    aliases = vocabulary.aliases if aliases is None else aliases
    if vocabulary.extension:
        return ExtendedCategoryVocabulary(tuple(vocabulary.tokens), vocabulary.oov_buckets, aliases,
                                          tuple(vocabulary.extension))
    return CategoryVocabulary(tuple(vocabulary.tokens), vocabulary.oov_buckets, aliases)


def category_identity_payload(vocabulary: CategoryVocabulary) -> dict:
    """The full-payload identity fields (tokens, spare-row count, aliases), plus the extension only when there is one,
    so a plain vocabulary's payload is exactly the pre-extension payload."""
    payload = {"tokens": vocabulary.tokens, "oov_buckets": vocabulary.oov_buckets, "aliases": dict(vocabulary.aliases)}
    if vocabulary.extension:
        payload["extension"] = tuple(vocabulary.extension)
    return payload
