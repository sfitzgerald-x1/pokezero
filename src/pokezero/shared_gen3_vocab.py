"""One category vocabulary for every Gen 3 format version, and the optional format-id input.

A single-meta vocabulary lists what one ``sets.json`` can produce, so two monthly snapshots give two vocabularies and no
weight can cross between them. This builder lists all of Gen 3 instead: every move and Hidden Power type, all 76
abilities, every species, and the frozen shared item ids (docs/gen3/g09_item_state.md section 3):

- the 60 effect items and Mail have one row each;
- the 54 items with no battle effect share ONE row, ``belief:possible_item:#noeffect``; each raw name is an alias of it;
- the 13 past-generation items and Berry Juice have no row and no alias. They are refused by name, never read as the
  shared item or as "no item" (docs/gen3/WIRE-RULINGS.md, Item 96).

This is a plain ``CategoryVocabulary`` with its own binding, for new runs only: it does not extend or renumber any
existing vocabulary. (``ExtendedCategoryVocabulary`` keeps old rows in place and refuses every lookup on purpose.) A row
gives a name an embedding; it does not say the engine implements that name's mechanics, which the engine's own admission
checks decide.

Format ids are ordinary rows (``format:<id>``), so conditioning needs no new token, column or weight shape. The model
sums a token's categorical embeddings, and row 0 is padding, so ``apply_format_rows`` writes the row into one column that
the field token never uses. That column belongs to the active Pokemon tokens (their traced ability). The two reserved
ids always have rows, so a post-training target needs no new row: a new format plays as ``live/latest`` or ``unknown``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping

from .category_vocab import CategoryVocabulary, build_category_vocabulary, normalize_category_value
from .set_source_mixture import RESERVED_FORMATS, check_format_id

DOCUMENT_SCHEMA = 'pokezero.shared_gen3_vocabulary.v1'
LABEL_SCHEMA = 'pokezero.shared_gen3_label_axes.v1'
ITEM_FAMILY = 'belief:possible_item:'
FORMAT_FAMILY = 'format:'
SHARED_NOEFFECT_ROW = ITEM_FAMILY + '#noeffect'
# The 13 past-generation items and Berry Juice (Item 96).
REFUSED_ITEMS = frozenset((
    'berry berserkgene bitterberry burntberry goldberry iceberry mintberry miracleberry mysteryberry pinkbow polkadotbow '
    'przcureberry psncureberry berryjuice').split())
# Where a format row goes: the field token (0), in the traced-ability column (the last of the 41), which only the
# active Pokemon tokens write.
FORMAT_TOKEN = 0
FORMAT_COLUMN = 40


class SharedVocabularyError(ValueError):
    """Every refusal of this module."""


def _identifier(value: Any) -> str:
    if type(value) is not str:
        raise SharedVocabularyError(f'a Gen 3 name is a str, not {type(value).__name__}')
    return ''.join(c for c in value.lower() if c.isascii() and c.isalnum())


def check_item(name: Any) -> str:
    """The vocabulary string of an item name: its own row's, or the shared no-effect row's. Refuses the 14 excluded
    items and any name outside the Gen 3 item list, by name."""
    from gpu_engine.ported import GEN3_EFFECT_ITEMS, GEN3_NOEFFECT_ITEMS, MAIL
    item = _identifier(name)
    if item in REFUSED_ITEMS:
        raise SharedVocabularyError(f'item {item!r} is a past-generation item or Berry Juice: it has no shared-vocabulary '
                                    'id and is never read as the shared no-effect item or as no item')
    if item in GEN3_NOEFFECT_ITEMS:
        return SHARED_NOEFFECT_ROW
    if item in GEN3_EFFECT_ITEMS or item == MAIL:
        return ITEM_FAMILY + item
    raise SharedVocabularyError(f'item {item!r} is not a Gen 3 item')


@dataclass(frozen=True)
class SharedGen3Vocabulary:
    """The plain vocabulary with its declared format ids and binding (v5_phasec.category_binding)."""
    category: CategoryVocabulary
    format_ids: tuple[str, ...]
    binding: str
    labels: Any = None   # v5_contract.LabelVocabulary: the shared move and species axes (shared_label_vocabulary)

    @property
    def size(self) -> int:
        return self.category.size

    def document(self) -> dict[str, Any]:
        """The runtime vocabulary document: the rows and aliases every format of a run shares. It names no set source."""
        from .live_protocol_actor import _vocab_sha
        return dict(schema=DOCUMENT_SCHEMA, tokens=list(self.category.tokens), oov_buckets=self.category.oov_buckets,
                    aliases=dict(self.category.aliases), category_vocab_sha256=_vocab_sha(self.category),
                    category_vocabulary_binding=self.binding, format_ids=list(self.format_ids),
                    label_moves=list(self.labels.moves), label_species=list(self.labels.species),
                    label_vocabulary_sha256=self.labels.sha256)

    def species_rows(self, species: Iterable[str]) -> tuple[int, ...]:
        """The shared species-axis index of each source species id, in the given order (a format's own axis)."""
        index = {name: row for row, name in enumerate(self.labels.species)}
        species = tuple(species)
        missing = sorted(set(species) - set(index))
        if missing:
            raise SharedVocabularyError(f'species outside the shared species axis: {missing[:8]}')
        return tuple(index[name] for name in species)

    def admit_labels(self, labels: Any) -> None:
        """Refuse a format whose own move or species axis is not inside the shared one."""
        self.species_rows(labels.species)
        missing = sorted(set(labels.moves) - set(self.labels.moves))
        if missing:
            raise SharedVocabularyError(f'moves outside the shared move axis: {missing[:8]}')

    def item_row(self, name: Any) -> int:
        return self.category.encode(check_item(name))

    def format_row(self, format_id: Any) -> int:
        """The row of a declared or reserved format id; a format without a row is refused, not hashed to a spare row."""
        if check_format_id(format_id, reserved=True) not in self.format_ids:
            raise SharedVocabularyError(f'format {format_id!r} has no row in this vocabulary (rows: {self.format_ids}); '
                                        f'condition a new format as one of {RESERVED_FORMATS}')
        return self.category.encode(FORMAT_FAMILY + format_id)

    def admit_source(self, *, species: Iterable[str], moves: Iterable[str], abilities: Iterable[str],
                     items: Iterable[str]) -> None:
        """Refuse a format's set source unless every name it can deal has an enumerated row. ``species`` are display
        names (what the encoder writes); the rest are names or ids."""
        for item in items:
            check_item(item)
        rows = [('species', f'species:{name}') for name in species]
        for move in map(_identifier, moves):
            rows += [('move', f'move:{move}'), ('move', f'belief:possible_move:{move}')]
        rows += [('ability', f'belief:possible_ability:{_identifier(name)}') for name in abilities]
        missing = sorted({value for _, value in rows if not self.category.is_enumerated(value)})
        if missing:
            raise SharedVocabularyError(f'set source names {len(missing)} strings with no shared-vocabulary row: '
                                        f'{missing[:8]}')


def shared_label_vocabulary(moves: Iterable[str], species: Iterable[str]) -> Any:
    """The move and species axes every Gen 3 format shares: all moves (Hidden Power collapsed) with Struggle, and all
    species, each sorted. No format decides a row or the digest, so a later format has the same axes.

    Every species has the full 64-row variant axis: a variant index means "row k of this game's own source", and the
    formats' counts differ. The binding names these axes; it is not a set source's census."""
    from .v5_contract import MAX_VARIANTS, LabelVocabulary
    names = {'hiddenpower' if move.startswith('hiddenpower') else move for move in moves} | {'struggle'}
    axes = dict(schema=LABEL_SCHEMA, moves=sorted(names), species=sorted(set(species)), variants=MAX_VARIANTS)
    binding = hashlib.sha256(json.dumps(axes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return LabelVocabulary(binding, tuple(axes['moves']), tuple((name, MAX_VARIANTS) for name in axes['species']))


def from_document(document: Any) -> SharedGen3Vocabulary:
    """The vocabulary a runtime document records. The document must be exactly the one that vocabulary writes."""
    if type(document) is not dict or document.get('schema') != DOCUMENT_SCHEMA:
        raise SharedVocabularyError('not a shared Gen 3 vocabulary document')
    from .v5_phasec import category_binding
    try:
        category = CategoryVocabulary(tokens=tuple(document['tokens']), oov_buckets=document['oov_buckets'],
                                      aliases=dict(document['aliases']))
        result = SharedGen3Vocabulary(category, tuple(document['format_ids']), category_binding(category),
                                      shared_label_vocabulary(document['label_moves'], document['label_species']))
        exact = result.document() == document
    except (KeyError, TypeError, ValueError) as error:
        raise SharedVocabularyError(f'malformed shared vocabulary document ({type(error).__name__}: {error})') from None
    if not exact:
        raise SharedVocabularyError('the shared vocabulary document differs from the vocabulary it records')
    for format_id in result.format_ids:
        if not category.is_enumerated(FORMAT_FAMILY + format_id):
            raise SharedVocabularyError(f'the shared vocabulary document has no row for format {format_id!r}')
    return result


def check_universe(universe: Any) -> None:
    """The universe is the closed Gen 3 one, and its battle items are exactly the 60 effect items and Mail."""
    from gpu_engine.ported import GEN3_EFFECT_ITEMS, GEN3_NOEFFECT_ITEMS, MAIL
    from .gen3_universe import GEN3_UNIVERSE_COUNTS
    if universe.counts() != dict(GEN3_UNIVERSE_COUNTS):
        raise SharedVocabularyError(f'shared vocabulary needs the closed Gen 3 universe; counts are {universe.counts()}')
    refused = sorted(REFUSED_ITEMS & (set(universe.items) | set(universe.battle_items)))
    if refused:
        raise SharedVocabularyError(f'the universe lists items the shared vocabulary refuses: {refused}')
    expected = GEN3_EFFECT_ITEMS | {MAIL}
    if set(universe.battle_items) != expected:
        raise SharedVocabularyError('the universe\'s battle items are not the 60 effect items and Mail; differing: '
                                    f'{sorted(set(universe.battle_items) ^ expected)}')
    unknown = sorted(set(universe.items) - expected - GEN3_NOEFFECT_ITEMS)
    if unknown:
        raise SharedVocabularyError(f'the universe lists items with neither an effect nor the shared id: {unknown}')


def build_shared_gen3_vocabulary(universe: Any, groups: Mapping[str, Iterable[str]], *, aliases: Mapping[str, str],
                                 format_ids: Iterable[str], oov_buckets: int = 16) -> SharedGen3Vocabulary:
    """The shared vocabulary from a universe and the encoder's string groups. Pure: no checkout is read.

    ``groups``: the encoder's category strings (randbat_vocab), whose item strings are replaced by the shared item rows.
    Moves, abilities and species the universe lists must all be in them.
    """
    from gpu_engine.ported import GEN3_EFFECT_ITEMS, GEN3_NOEFFECT_ITEMS, MAIL
    from .v5_phasec import category_binding
    check_universe(universe)
    declared = tuple(check_format_id(value) for value in format_ids)
    if len(set(declared)) != len(declared):
        raise SharedVocabularyError('shared vocabulary repeats a format id')
    formats = (*sorted(declared), *RESERVED_FORMATS)
    tokens = set()
    for strings in groups.values():
        for value in map(normalize_category_value, strings):
            if value.startswith(FORMAT_FAMILY):
                raise SharedVocabularyError(f'encoder string {value!r} collides with the format-id rows')
            if value.startswith(ITEM_FAMILY):
                check_item(value[len(ITEM_FAMILY):])   # refused names refuse; the rows themselves are added below
            elif value:
                tokens.add(value)
    required = {f'{family}{name}' for family, names in (
        ('move:', universe.moves), ('belief:possible_move:', (*universe.moves, *universe.hidden_power_types)),
        ('belief:possible_ability:', universe.abilities)) for name in names}
    required |= {normalize_category_value(f'species:{universe.names[name]}') for name in universe.species}
    missing = sorted(required - tokens)
    if missing:
        raise SharedVocabularyError(f'the encoder strings lack {len(missing)} Gen 3 names: {missing[:8]}')
    tokens |= {ITEM_FAMILY + item for item in GEN3_EFFECT_ITEMS | {MAIL}} | {SHARED_NOEFFECT_ROW}
    tokens |= {FORMAT_FAMILY + value for value in formats}
    merged = {normalize_category_value(key): normalize_category_value(value) for key, value in aliases.items()}
    # A cosmetic alias whose key the universe lists as its own row would silently redirect that row.
    merged = {key: value for key, value in merged.items() if key not in tokens}
    dangling = sorted(key for key, value in merged.items() if value not in tokens)
    if dangling:
        raise SharedVocabularyError(f'aliases point outside the shared vocabulary: {dangling[:8]}')
    merged.update({ITEM_FAMILY + item: SHARED_NOEFFECT_ROW for item in sorted(GEN3_NOEFFECT_ITEMS)})
    category = build_category_vocabulary(tokens, oov_buckets=oov_buckets, aliases=merged)
    return SharedGen3Vocabulary(category, formats, category_binding(category),
                                shared_label_vocabulary(universe.moves, universe.team_species))


def load_shared_gen3_vocabulary(showdown_root: Any, *, format_ids: Iterable[str],
                                oov_buckets: int = 16) -> SharedGen3Vocabulary:
    """The shared vocabulary from one built mechanics checkout. No format's set list decides a row: the encoder's
    structural strings and the whole-Gen-3 names come from the mechanics checkout alone."""
    from .gen3_universe import load_gen3_universe
    from .randbat_vocab import (gen3_category_string_aliases, gen3_randbat_category_strings,
                                gen3_universe_category_strings)
    universe = load_gen3_universe(showdown_root)
    base = gen3_randbat_category_strings(showdown_root, include_feature_pack_v4=True)
    full = gen3_universe_category_strings(showdown_root, include_feature_pack_v4=True)
    groups = {f'base:{name}': strings for name, strings in base.items()}
    groups.update({f'universe:{name}': strings for name, strings in full.items()})
    aliases = gen3_category_string_aliases(showdown_root, include_feature_pack_v4=True, extra_moves=universe.moves)
    return build_shared_gen3_vocabulary(universe, groups, aliases=aliases, format_ids=format_ids, oov_buckets=oov_buckets)


def apply_format_rows(categorical_ids: Any, rows: Any) -> Any:
    """A copy of ``categorical_ids`` (N x 1 x 29 x 41, NumPy or Torch) with ``rows`` (N format rows) in the field token's
    format column. The input is unchanged. A column that already holds a category is refused, so conditioning never
    overwrites an observation and is never applied twice.

    Actor and learner must see the same rows: apply it to the actor's inputs and store the conditioned ids.
    """
    from .v5_contract import CATEGORICAL_FEATURES, V5_TOKENS
    shape = tuple(categorical_ids.shape)
    if len(shape) != 4 or shape[1:] != (1, V5_TOKENS, CATEGORICAL_FEATURES) or tuple(rows.shape) != shape[:1]:
        raise SharedVocabularyError('format conditioning needs N x 1 x 29 x 41 categorical ids and N format rows')
    if bool((rows <= 0).any()):
        raise SharedVocabularyError('format rows are positive vocabulary rows')
    if bool((categorical_ids[:, 0, FORMAT_TOKEN, FORMAT_COLUMN] != 0).any()):
        raise SharedVocabularyError('the format column of the field token already holds a category')
    result = categorical_ids.clone() if hasattr(categorical_ids, 'clone') else categorical_ids.copy()
    result[:, 0, FORMAT_TOKEN, FORMAT_COLUMN] = rows
    return result
