"""Direct string→row category vocabulary for the closed Gen 3 randbat universe.

Replaces the legacy ``stable_category_id`` 1,000,000-bucket hash: every categorical token
string the encoder emits is mapped to a small, stable embedding-row index by direct lookup in
an enumerated, sorted vocabulary. Row 0 is padding; rows ``1..len(tokens)`` are the closed
vocabulary; the next ``oov_buckets`` rows are a graceful-degradation safety net for any string
not in the closed universe (collisions only ever occur among genuinely out-of-vocabulary
strings, which the lean encoding makes vanishingly rare).

An optional ``extension`` appends further enumerated rows AFTER the spare block, in the given
order, so adding strings never moves a base row or a spare row: every row index of a
vocabulary without an extension is unchanged in the same vocabulary with one. The identity
payloads (:func:`category_identity_payload`) leave the extension out when it is empty, so every
existing identity is byte-for-byte unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
from typing import Iterable, Mapping

logger = logging.getLogger("pokezero.category_vocab")


def normalize_category_value(value: str | None) -> str:
    """Match the encoder's normalization: stripped, lowercased."""
    return str(value or "").strip().lower()


@dataclass(frozen=True)
class CategoryVocabulary:
    """Maps normalized category strings to compact embedding rows."""

    tokens: tuple[str, ...]
    oov_buckets: int = 16
    # alias token -> base token (e.g. cosmetic-forme species collapsed onto the base species).
    aliases: Mapping[str, str] = field(default_factory=dict)
    # Extension tokens, enumerated in this order at rows after the spare block (see the module docstring).
    extension: tuple[str, ...] = ()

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
        extension_offset = 1 + len(self.tokens) + self.oov_buckets
        object.__setattr__(self, "extension", tuple(self.extension))
        for position, token in enumerate(self.extension):
            normalized = normalize_category_value(token)
            if not normalized or normalized != token:
                raise ValueError("category vocabulary extension tokens must be non-empty and normalized.")
            if normalized in index:
                raise ValueError(f"duplicate category token in extension: {normalized!r}.")
            index[normalized] = extension_offset + position
        # Resolve aliases to the target token's row (base or extension; it must be in the vocabulary).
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

    @property
    def size(self) -> int:
        """Total embedding rows: padding + vocabulary + OOV buckets + extension."""
        return 1 + len(self.tokens) + self.oov_buckets + len(self.extension)

    @property
    def base_size(self) -> int:
        """Rows of the vocabulary without its extension (padding + vocabulary + OOV buckets)."""
        return 1 + len(self.tokens) + self.oov_buckets

    def without_extension(self) -> "CategoryVocabulary":
        """The base vocabulary: the same tokens, spare rows and aliases into base tokens, no extension."""
        base = {normalize_category_value(t) for t in self.tokens}
        aliases = {k: v for k, v in self.aliases.items() if normalize_category_value(v) in base}
        return CategoryVocabulary(tokens=self.tokens, oov_buckets=self.oov_buckets, aliases=aliases)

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

    ``extension`` strings that are not base tokens are appended after the spare block in the given order (first
    occurrence kept); strings already among the base tokens are dropped from it.
    """
    sorted_tokens = tuple(sorted({normalize_category_value(t) for t in tokens if normalize_category_value(t)}))
    base = set(sorted_tokens)
    ordered: dict[str, None] = {}
    for token in extension:
        normalized = normalize_category_value(token)
        if normalized and normalized not in base:
            ordered.setdefault(normalized, None)
    return CategoryVocabulary(tokens=sorted_tokens, oov_buckets=oov_buckets, aliases=dict(aliases or {}),
                              extension=tuple(ordered))


def category_identity_payload(vocabulary: CategoryVocabulary) -> dict:
    """The fields every category-vocabulary identity hashes: tokens, spare-row count and aliases, plus the extension
    only when it is non-empty, so a vocabulary without an extension hashes exactly as before extensions existed."""
    payload = {"tokens": vocabulary.tokens, "oov_buckets": vocabulary.oov_buckets, "aliases": dict(vocabulary.aliases)}
    if vocabulary.extension:
        payload["extension"] = vocabulary.extension
    return payload
