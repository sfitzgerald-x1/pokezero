"""Ordered, frozen extension groups for the ``include_gen3_universe`` latch.

The latch appends rows after the spare block (category_vocab.ExtendedCategoryVocabulary). Those rows are the ordered
concatenation of groups, each sorted inside and frozen once declared:

- **Group 1** is the latched extension exactly as it was computed at the pinned Showdown checkout, committed as strings
  in ``data/vocab_extension_group1.json``, one list per latch configuration. It is no longer a function of the
  simulator tree: a pin that drops a name keeps its row, and a pin that adds a name is refused until the name is
  declared in a new group. A disagreement between the tree and group 1 always means a new group, never an edit to
  group 1.
- **Group 2** is one "unknown" row per name family: ``<family prefix>#unknown``. The families are derived from the
  universe's own strings (``gen3_universe_category_strings``): a prefix is a name family when every string under it
  names a Gen 3 move, ability, item or species. On the v4 configuration (feature pack on, turn-merged off) there are
  six, the six columns of the v6 contract's ``rows.unknown.v1``.

Later groups append after every earlier row and are declared for the v4 configuration only. A later configuration
(turn-merged, or one without the v4 feature pack) would need its own derived family list, its own group 2 strings and
its own row offsets, declared here and in the v6 contract before it may select any group after group 1.

Nothing here encodes: an extended vocabulary still refuses every lookup (category_vocab.EXTENDED_VOCABULARY_REFUSAL), and
its rows are read only through the inspection builders. With the default selection (group 1 only) the latched
vocabulary is exactly the one the latch built before groups existed.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from .category_vocab import normalize_category_value

GROUP1_PATH = Path(__file__).resolve().parent / 'data' / 'vocab_extension_group1.json'
UNKNOWN_MARKER = '#unknown'
V4_CONFIGURATION = (False, True)   # (include_turn_merged, include_feature_pack_v4)
DECLARED_GROUPS = (1, 2)            # groups 1..k may be selected; k=1 is the default
GROUP_REFUSAL = 'extension groups are declared 1..2, selected as a prefix count'
LATER_GROUP_CONFIGURATION_REFUSAL = 'groups after group 1 are declared for the v4 configuration only'
DRIFT_REFUSAL = 'the simulator tree names a string in no declared extension group; declare a new group, never edit group 1'
BASE_COLLISION_REFUSAL = 'the base vocabulary now resolves a declared extension row; rows would move'
# The v6 contract's rows.unknown.v1 column for each family prefix derived on the v4 configuration.
FAMILY_COLUMNS = {
    'move:': 'own_move',
    'belief:possible_move:': 'possible_move',
    'belief:possible_ability:': 'possible_ability',
    'belief:possible_item:': 'possible_item',
    'ability:': 'traced_ability',
    'species:': 'species',
}


def _key(include_turn_merged, include_feature_pack_v4):
    if type(include_turn_merged) is not bool or type(include_feature_pack_v4) is not bool:
        raise ValueError('latch configuration flags are bools')
    return f'{int(include_turn_merged)}{int(include_feature_pack_v4)}'


@lru_cache(maxsize=1)
def _committed():
    data = json.loads(GROUP1_PATH.read_text(encoding='ascii'))
    if type(data) is not dict or sorted(data) != ['00', '01', '10', '11']:
        raise ValueError('group 1 holds one list per latch configuration')
    result = {}
    for key, strings in data.items():
        if (type(strings) is not list or not strings or any(type(s) is not str for s in strings)
                or strings != sorted(set(strings)) or any(normalize_category_value(s) != s or not s for s in strings)):
            raise ValueError('group 1 strings are non-empty, normalized, unique and sorted: ' + key)
        result[key] = tuple(strings)
    return result


def group1(*, include_turn_merged, include_feature_pack_v4):
    """Group 1 for one latch configuration: the committed strings, in their committed order."""
    return _committed()[_key(include_turn_merged, include_feature_pack_v4)]


def _prefix(string):
    position = string.rfind(':')
    return string[:position + 1] if position >= 0 else ''


def _identifier(value):
    return ''.join(character for character in str(value).lower() if character.isalnum())


def name_families(showdown_root, *, include_turn_merged, include_feature_pack_v4):
    """The name families of one latch configuration, derived from the universe's strings: ``((prefix, kind), ...)``
    sorted by prefix, where every string under ``prefix`` names an entity of ``kind`` (move, ability, item, species)."""
    from .gen3_universe import load_gen3_universe
    from .randbat_vocab import UNIVERSAL_MOVES, gen3_universe_category_strings
    universe = load_gen3_universe(showdown_root)
    entities = {
        'move': {_identifier(m) for m in (*universe.moves, *universe.hidden_power_types, *UNIVERSAL_MOVES)},
        'ability': {_identifier(a) for a in universe.abilities},
        'item': {_identifier(i) for i in universe.battle_items},
        'species': {_identifier(s) for s in universe.species} | {_identifier(universe.names[s]) for s in universe.species},
    }
    by_prefix = {}
    for group in gen3_universe_category_strings(showdown_root, include_turn_merged=include_turn_merged,
                                                include_feature_pack_v4=include_feature_pack_v4).values():
        for string in group:
            by_prefix.setdefault(_prefix(string), []).append(string[len(_prefix(string)):])
    families = []
    for prefix, suffixes in sorted(by_prefix.items()):
        kinds = set(entities)
        for suffix in suffixes:
            kinds &= {kind for kind, names in entities.items() if _identifier(suffix) in names}
        if prefix and kinds:
            if len(kinds) != 1:
                raise ValueError('a name family must name exactly one kind of entity: ' + prefix)
            families.append((prefix, kinds.pop()))
    return tuple(families)


def group2(showdown_root, *, include_turn_merged, include_feature_pack_v4):
    """Group 2: one unknown row per derived name family, sorted. Declared for the v4 configuration only."""
    if (include_turn_merged, include_feature_pack_v4) != V4_CONFIGURATION:
        raise ValueError(LATER_GROUP_CONFIGURATION_REFUSAL)
    families = name_families(showdown_root, include_turn_merged=include_turn_merged,
                             include_feature_pack_v4=include_feature_pack_v4)
    return tuple(sorted(prefix + UNKNOWN_MARKER for prefix, _ in families))


def declared_groups(showdown_root, *, include_turn_merged, include_feature_pack_v4, groups):
    """Groups 1..``groups`` for one latch configuration, in order, each as a tuple of strings."""
    if type(groups) is not int or groups not in DECLARED_GROUPS:
        raise ValueError(GROUP_REFUSAL)
    result = [group1(include_turn_merged=include_turn_merged, include_feature_pack_v4=include_feature_pack_v4)]
    if groups >= 2:
        result.append(group2(showdown_root, include_turn_merged=include_turn_merged,
                             include_feature_pack_v4=include_feature_pack_v4))
    seen = set()
    for strings in result:
        if seen & set(strings):
            raise ValueError('a later group repeats an earlier row')
        seen |= set(strings)
    return tuple(result)


def frozen_extension(computed, base, *, showdown_root, include_turn_merged, include_feature_pack_v4, groups):
    """The extension of a latched vocabulary: the declared groups concatenated. ``computed`` is what the simulator tree
    gives today (strings the base does not resolve); any of them in no declared group is refused, and so is any
    declared string the base now resolves."""
    selected = declared_groups(showdown_root, include_turn_merged=include_turn_merged,
                               include_feature_pack_v4=include_feature_pack_v4, groups=groups)
    declared = {string for strings in selected for string in strings}
    unknown = sorted(set(computed) - declared)
    if unknown:
        raise ValueError(DRIFT_REFUSAL + ': ' + ', '.join(unknown[:10]))
    extension = tuple(string for strings in selected for string in strings)
    resolved = [string for string in extension if base.is_enumerated(string)]
    if resolved:
        raise ValueError(BASE_COLLISION_REFUSAL + ': ' + ', '.join(resolved[:10]))
    return extension
