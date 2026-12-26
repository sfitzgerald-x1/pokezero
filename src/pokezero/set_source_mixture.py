"""A declared weighted mixture of set sources: one cross-meta run over several pinned format versions.

A single-meta run declares one ``set_source`` (pokezero.set_source). A cross-meta run declares a mixture instead: an
ordered list of formats, each a registered set-source pin with a positive integer weight, plus the one category and label
vocabulary every format shares. The two declarations are exclusive.

- Pins, not data: a format names a pin of ``set_source.LINEAGES``; its lineage digest is part of the mixture's digest,
  so a changed lineage, weight, order, seed, dropout rate or vocabulary is another mixture.
- Sampling is a pure function of (mixture seed, game stream id). It reads no outcome, no RNG state and no rank, so a
  resumed or re-sharded run draws the same format for the same game.
- Weights are fixed for the whole run. A different curriculum is a different declaration.
- Format identity is optional input. ``UNKNOWN_FORMAT`` replaces the format's own id in a declared fraction of games, so
  the model also learns to play without it; ``LIVE_FORMAT`` is reserved for a post-training target.
- Written only when declared (``KEY`` and ``SHA_KEY``), so every single-meta document keeps its bytes.

``FormatRouter`` holds each format's own tables (belief source, posterior tables, constructor pool ...) and hands out the
tables of the format a game was assigned. It refuses a missing, extra or mislabelled format; nothing falls back.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from . import mixture_schedule, set_source as declared_source

KEY = 'set_source_mixture'
SHA_KEY = 'set_source_mixture_sha256'
SCHEMA = 'pokezero.set_source_mixture.v1'
SAMPLING_RULE = 'sha256(json[seed,"format",stream])-integer-weights'
TARGET_RULE = 'target-replay-weighted-round-robin-v1'
BLOCK_RULE = 'smooth-weighted-round-robin-v1'
UNKNOWN_FORMAT = 'unknown'
LIVE_FORMAT = 'live/latest'
RESERVED_FORMATS = (LIVE_FORMAT, UNKNOWN_FORMAT)
MAX_FORMATS = 64
MAX_WEIGHT = 1_000_000


class MixtureError(ValueError):
    """Every refusal of this module."""


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _hex64(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def check_format_id(value: Any, *, reserved: bool = False) -> str:
    """A format id: 1 to 64 lowercase letters, digits, '-', '_' or '.', starting with a letter or digit. ``reserved``
    also admits the two reserved ids."""
    if type(value) is not str:
        raise MixtureError(f'format id must be a str, not {type(value).__name__}')
    if value in RESERVED_FORMATS:
        if reserved:
            return value
        raise MixtureError(f'format id {value!r} is reserved')
    if (not 1 <= len(value) <= 64 or not value.isascii() or not value[0].isalnum()
            or any(not (c.isdigit() or 'a' <= c <= 'z' or c in '-_.') for c in value)):
        raise MixtureError(f'format id {value!r} must be 1 to 64 lowercase letters, digits, "-", "_" or "."')
    return value


@dataclass(frozen=True)
class MixtureFormat:
    """One weighted pin. Supply both rates to override the defaults. Own-id mass is the remainder."""
    format_id: str
    set_source: str
    weight: int
    unknown_per_10000: int | None = None
    live_per_10000: int | None = None

    def __post_init__(self):
        check_format_id(self.format_id)
        unknown, live = self.unknown_per_10000, self.live_per_10000
        if unknown is not None or live is not None:
            if type(unknown) is not int or type(live) is not int or min(unknown, live) < 0 or unknown + live > 10_000:
                raise MixtureError('member conditioning requires both integer rates with a total in 0..10000')
        if self.set_source is None:
            raise MixtureError('mixture format needs a declared set source; the default source is never declared')
        declared_source.check(self.set_source, context=f'mixture format {self.format_id!r}')
        if type(self.weight) is not int or not 1 <= self.weight <= MAX_WEIGHT:
            raise MixtureError(f'mixture weight must be an int in 1..{MAX_WEIGHT}')


@dataclass(frozen=True)
class FormatAssignment:
    """One game's format, and the format id the model sees (the format's own, or ``UNKNOWN_FORMAT``)."""
    index: int
    format_id: str
    set_source: str
    conditioning_id: str


@dataclass(frozen=True)
class SetSourceMixture:
    """The whole immutable declaration. ``unknown_per_10000`` and ``live_per_10000``: games out of 10,000 whose format id
    is replaced by ``UNKNOWN_FORMAT`` or ``LIVE_FORMAT``. ``condition``: the model sees format ids (without it no
    observation changes). Optional fields are omitted at their defaults. With block_games, format
    routing follows absolute stream blocks. With target_first the first format competes against all replay
    formats together. Conditioning still uses the seeded per-game draw."""
    formats: tuple[MixtureFormat, ...]
    sampling_seed: int
    category_vocabulary_binding: str
    category_vocab_size: int
    label_vocabulary_sha256: str
    unknown_per_10000: int = 0
    live_per_10000: int = 0
    condition: bool = False
    block_games: int | None = None
    target_first: bool = False

    def __post_init__(self):
        if type(self.formats) not in (tuple, list) or not all(type(item) is MixtureFormat for item in self.formats):
            raise MixtureError('mixture needs an ordered list of typed formats')
        formats = tuple(self.formats)
        # One format: a post-training target on the shared vocabulary. The parent has no row for a later format's own id,
        # so every game must be shown as one of the two reserved ids.
        alone = (len(formats) == 1 and self.condition is True and type(self.live_per_10000) is int
                 and type(self.unknown_per_10000) is int and self.live_per_10000 > 0
                 and self.live_per_10000 + self.unknown_per_10000 == 10_000)
        if not alone and not 2 <= len(formats) <= MAX_FORMATS:
            raise MixtureError(f'mixture needs 2 to {MAX_FORMATS} formats; one format is a plain set_source declaration, '
                               f'or a conditioned target whose live and unknown rates add up to 10000')
        if type(self.target_first) is not bool or self.target_first and (self.block_games is None or alone or not self.condition):
            raise MixtureError('target/replay routing requires blocks and multiple conditioned formats')
        if self.has_overrides and (alone or not self.condition):
            raise MixtureError('member conditioning requires a conditioned multi-format mixture')
        for what in ('format_id', 'set_source'):
            values = [getattr(item, what) for item in formats]
            if len(set(values)) != len(values):
                raise MixtureError(f'mixture repeats a {what}')
        object.__setattr__(self, 'formats', formats)
        if self.block_games is not None and (type(self.block_games) is not int or self.block_games <= 0):
            raise MixtureError('mixture block_games must be a positive integer')
        if type(self.sampling_seed) is not int or not 0 <= self.sampling_seed < 2 ** 63:
            raise MixtureError('mixture sampling seed must be a nonnegative 63-bit int')
        if type(self.unknown_per_10000) is not int or not 0 <= self.unknown_per_10000 < 10_000:
            raise MixtureError('mixture unknown_per_10000 must be an int in 0..9999')
        if (type(self.live_per_10000) is not int or self.live_per_10000 < 0
                or not alone and self.live_per_10000 + self.unknown_per_10000 >= 10_000):
            raise MixtureError('mixture live_per_10000 must be a nonnegative int that leaves some games their own format id')
        if type(self.condition) is not bool or self.live_per_10000 and not self.condition:
            raise MixtureError('mixture condition is a bool, and live_per_10000 needs it')
        if (not _hex64(self.category_vocabulary_binding) or not _hex64(self.label_vocabulary_sha256)
                or type(self.category_vocab_size) is not int or self.category_vocab_size <= 0):
            raise MixtureError('mixture needs its shared category binding and size and its label vocabulary digest')

    # -- identity -----------------------------------------------------------
    def document(self) -> dict[str, Any]:
        """The canonical declaration, each pin with its registered lineage digest."""
        rule = SAMPLING_RULE if self.block_games is None else BLOCK_RULE
        if self.target_first:
            rule = TARGET_RULE
        return dict(schema=SCHEMA, sampling_rule=rule, sampling_seed=self.sampling_seed,
                    **({'block_games': self.block_games} if self.block_games is not None else {}),
                    unknown_per_10000=self.unknown_per_10000,
                    vocabulary=dict(category_vocabulary_binding=self.category_vocabulary_binding,
                                    category_vocab_size=self.category_vocab_size,
                                    label_vocabulary_sha256=self.label_vocabulary_sha256),
                    formats=[dict(format_id=item.format_id, set_source=item.set_source,
                                  set_source_sha256=declared_source.lineage(item.set_source).sha256, weight=item.weight,
                                  **(dict(unknown_per_10000=item.unknown_per_10000, live_per_10000=item.live_per_10000)
                                     if item.unknown_per_10000 is not None else {}))
                             for item in self.formats],
                    **({'live_per_10000': self.live_per_10000} if self.live_per_10000 else {}),
                    **({'condition': True} if self.condition else {}))

    @property
    def sha256(self) -> str:
        return _sha(self.document())

    @property
    def conditioning_ids(self) -> tuple[str, ...]:
        """Every format id a game's observations can carry (none without ``condition``)."""
        if not self.condition:
            return ()
        rates = [self.rates(item) for item in self.formats]
        own = [item.format_id for item, pair in zip(self.formats, rates) if sum(pair) < 10_000]
        if any(unknown for unknown, _ in rates):
            own.append(UNKNOWN_FORMAT)
        if any(live for _, live in rates):
            own.append(LIVE_FORMAT)
        return tuple(own)

    @property
    def has_overrides(self) -> bool:
        return any(item.unknown_per_10000 is not None for item in self.formats)

    def check_conditioning(self, shared: Any) -> None:
        """Reject any possible token without a parent vocabulary row before drawing a game."""
        for token in self.conditioning_ids:
            shared.format_row(token)

    def rates(self, item: MixtureFormat) -> tuple[int, int]:
        if item.unknown_per_10000 is None:
            return self.unknown_per_10000, self.live_per_10000
        return item.unknown_per_10000, item.live_per_10000

    @property
    def total_weight(self) -> int:
        return sum(item.weight for item in self.formats)

    def check_model(self, model_config: Any, *, context: str) -> None:
        """The run's model binds exactly the shared vocabularies this mixture declares."""
        labels = getattr(getattr(model_config, 'label_vocabulary', None), 'sha256', None)
        found = (getattr(model_config, 'category_vocabulary_sha256', None),
                 getattr(model_config, 'category_vocab_size', None), labels)
        if found != (self.category_vocabulary_binding, self.category_vocab_size, self.label_vocabulary_sha256):
            raise MixtureError(f"{context}: the model's vocabularies are not the ones the set-source mixture declares")

    # -- sampling -----------------------------------------------------------
    def assign(self, stream_id: Any) -> FormatAssignment:
        """The format of one game, from its declared stream id alone."""
        if type(stream_id) is not int or stream_id < 0:
            raise MixtureError('mixture sampling needs the game\'s nonnegative int stream id')
        weights = tuple(f.weight for f in self.formats)
        ends = mixture_schedule.boundaries(weights)
        index, digest = mixture_schedule.draw(self.sampling_seed, ends, stream_id)
        if self.block_games is not None:
            index = mixture_schedule.block_index(weights, stream_id, self.block_games, self.target_first)
        item = self.formats[index]
        # One draw, two adjacent intervals: adding a live rate never changes which games are hidden as unknown.
        draw = int.from_bytes(digest[8:16], 'big') * 10_000 >> 64
        unknown, live = self.rates(item)
        seen = (UNKNOWN_FORMAT if draw < unknown else
                LIVE_FORMAT if draw < unknown + live else item.format_id)
        return FormatAssignment(index, item.format_id, item.set_source, seen)

    def lanes(self, stream_ids: Iterable[int]) -> tuple[tuple[int, ...], ...]:
        """Lane positions by format, in declared format order (a format no lane drew has an empty tuple). Each lane
        plays the game whose stream id stands at its position, so lane routing is the per-game draw."""
        groups: list[list[int]] = [[] for _ in self.formats]
        for lane, stream_id in enumerate(stream_ids):
            groups[self.assign(stream_id).index].append(lane)
        return tuple(tuple(group) for group in groups)


def from_document(document: Any, *, context: str = KEY) -> SetSourceMixture:
    """The mixture a document records; the document must be exactly the one this mixture writes."""
    if type(document) is not dict:
        raise MixtureError(f'{context}: a set-source mixture is a JSON object')
    try:
        vocabulary = document['vocabulary']
        mixture = SetSourceMixture(
            formats=tuple(MixtureFormat(item['format_id'], item['set_source'], item['weight'],
                                        item.get('unknown_per_10000'), item.get('live_per_10000'))
                          for item in document['formats']),
            block_games=document.get('block_games'), target_first=document['sampling_rule'] == TARGET_RULE,
            sampling_seed=document['sampling_seed'], unknown_per_10000=document['unknown_per_10000'],
            category_vocabulary_binding=vocabulary['category_vocabulary_binding'],
            category_vocab_size=vocabulary['category_vocab_size'],
            label_vocabulary_sha256=vocabulary['label_vocabulary_sha256'],
            live_per_10000=document.get('live_per_10000', 0), condition=document.get('condition', False))
    except (KeyError, TypeError) as error:
        raise MixtureError(f'{context}: malformed set-source mixture ({type(error).__name__}: {error})') from None
    if _json(mixture.document()) != _json(document):
        raise MixtureError(f'{context}: the recorded mixture differs from its registered lineages or canonical form')
    return mixture


def check(value: Any, *, context: str = KEY) -> SetSourceMixture | None:
    if value is not None and type(value) is not SetSourceMixture:
        raise MixtureError(f'{context}: a set-source mixture is a SetSourceMixture, not {type(value).__name__}')
    return value


def write_declaration(document: dict, mixture: SetSourceMixture | None) -> dict:
    """``document`` (in place) declaring ``mixture``; untouched when there is none."""
    if check(mixture) is None:
        return document
    if declared_source.KEY in document or declared_source.SHA_KEY in document:
        raise MixtureError('a document declares a set source or a set-source mixture, never both')
    if KEY in document or SHA_KEY in document:
        raise MixtureError('the document already declares a set-source mixture')
    document[KEY] = mixture.document()
    document[SHA_KEY] = mixture.sha256
    return document


def read_declaration(document: Mapping, *, context: str = KEY) -> SetSourceMixture | None:
    """The mixture a document records, its digest verified; None when neither key is present."""
    if KEY not in document and SHA_KEY not in document:
        return None
    if KEY not in document or SHA_KEY not in document:
        raise MixtureError(f'{context}: a set-source mixture needs both {KEY} and {SHA_KEY}')
    if declared_source.KEY in document or declared_source.SHA_KEY in document:
        raise MixtureError(f'{context}: a document declares a set source or a set-source mixture, never both')
    mixture = from_document(document[KEY], context=context)
    if document[SHA_KEY] != mixture.sha256:
        raise MixtureError(f'{context}: the recorded mixture digest is not the mixture\'s')
    return mixture


def require_equal(recorded: SetSourceMixture | None, expected: SetSourceMixture | None, *, context: str) -> None:
    left, right = (None if check(value, context=context) is None else value.sha256 for value in (recorded, expected))
    if left != right:
        raise MixtureError(f'{context}: built on set-source mixture {left or "none"}, but this consumer is built on '
                           f'{right or "none"}')


# A route that prepares one format's source, pool and belief tables refuses a mixture by name instead of collecting one
# format of it. The fused device route collects one through gpu_engine.mixture_collection.
DEVICE_COLLECTION_REFUSAL = ('a set-source mixture cannot be collected by this route: it prepares one set source, '
                             'constructor pool and belief table set per run (use gpu_engine.mixture_collection)')


def _declares(value: Any) -> bool:
    """Whether a document (either key), or a plan or runtime (its field), declares a mixture."""
    if type(value) is dict:
        return KEY in value or SHA_KEY in value
    return getattr(value, KEY, None) is not None


def refuse_device_collection(document_or_plan: Any, *, context: str) -> None:
    if _declares(document_or_plan):
        raise MixtureError(f'{context}: {DEVICE_COLLECTION_REFUSAL}')


def refuse_actor_export(metadata_or_runtime: Any, *, context: str) -> None:
    """An actor plays one set source. Called by the exporters' callers, because gpu_engine/v5_model.py is a frozen source;
    that module's own pairing check (mechanics_revision.require_supported) also refuses a mixture checkpoint, less
    specifically: a mixture always declares a mechanics revision and never a set source."""
    if _declares(metadata_or_runtime):
        raise MixtureError(f'{context}: the checkpoint declares a set-source mixture; an actor plays one set source, so '
                           f'specialize the checkpoint onto one first')


class FormatRouter:
    """Each format's own tables, by format id.

    ``tables`` maps every declared format id, and nothing else, to that format's tables. ``source_hash`` reads the hash
    of the set source a tables object was built from; it must be the one of the lineage the format declares, so tables
    filed under the wrong format are refused here rather than used.
    """

    def __init__(self, mixture: SetSourceMixture, tables: Mapping[str, Any],
                 *, source_hash: Callable[[Any], str] = lambda tables: tables.source_hash):
        if type(mixture) is not SetSourceMixture:
            raise MixtureError('format router needs a typed set-source mixture')
        declared = {item.format_id for item in mixture.formats}
        if set(tables) != declared:
            raise MixtureError(f'format router needs exactly the declared formats; missing {sorted(declared - set(tables))}, '
                               f'unexpected {sorted(set(tables) - declared)}')
        for item in mixture.formats:
            expected, found = declared_source.lineage(item.set_source).source_hash, source_hash(tables[item.format_id])
            if type(found) is not str or found != expected:
                raise MixtureError(f"format {item.format_id!r}: tables are built on source {found!r}, but set source "
                                   f"'{item.set_source}' is {expected!r}")
        self.mixture = mixture
        self._tables = MappingProxyType(dict(tables))

    def for_format(self, format_id: str) -> Any:
        if type(format_id) is not str or format_id not in self._tables:
            raise MixtureError(f'format router has no tables for {format_id!r}')
        return self._tables[format_id]

    def for_game(self, stream_id: int) -> tuple[FormatAssignment, Any]:
        """A game's assignment and its format's tables. Hiding the format id from the model never changes the tables."""
        assignment = self.mixture.assign(stream_id)
        return assignment, self._tables[assignment.format_id]

    def for_lanes(self, stream_ids: Iterable[int]) -> tuple[tuple[str, tuple[int, ...], Any], ...]:
        """(format id, lane positions, tables) for every format that drew at least one lane."""
        return tuple((item.format_id, lanes, self._tables[item.format_id])
                     for item, lanes in zip(self.mixture.formats, self.mixture.lanes(stream_ids)) if lanes)


def registered_belief_router(mixture: SetSourceMixture) -> FormatRouter:
    """A router over the belief sources registered with the device posterior tables, each bound by its lineage's hash
    (gpu_engine.device_set_posterior.register_source / bound_source). An unregistered source is refused there."""
    from gpu_engine import device_set_posterior
    sources = {item.format_id: device_set_posterior.bound_source(declared_source.lineage(item.set_source).source_hash)
               for item in check(mixture).formats}
    return FormatRouter(mixture, sources, source_hash=lambda source: source.metadata.source_hash)
