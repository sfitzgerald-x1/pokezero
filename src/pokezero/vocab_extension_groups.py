"""Ordered, frozen extension groups for the ``include_gen3_universe`` latch.

The latch appends rows after the spare block (category_vocab.ExtendedCategoryVocabulary). Extension offset ``k`` is
embedding row ``1 + len(base tokens) + spare rows + k``, so a frozen configuration is the whole tuple
**(base identity, group 1, group 2, ...)**, committed as data:

- **Base identity**: the digest of the base vocabulary's identity payload (its ordered tokens, aliases and spare-row
  count; category_vocab.category_identity_payload), per latch configuration, in ``data/vocab_extension_declarations.json``.
  Selecting frozen groups against any other base is refused, with both digests in the message. A call that leaves the
  base identical (for example an extra move the base already has) is accepted. The plain builder is not affected.
- **Group 1**: the latched extension exactly as it was computed at the pinned Showdown checkout, committed as strings in
  ``data/vocab_extension_group1.json``, one sorted list per latch configuration. The simulator tree is checked against
  it: a name the tree gives that no selected group declares is refused.
- **Group 2**: one "unknown" row per name family, ``<family prefix>#unknown``, committed (strings and order) with the
  family list it was declared from. The family derivation still runs whenever group 2 is selected: a prefix is a name
  family when every universe string under it names one kind of Gen 3 entity, and the derived ``(prefix, kind)`` tuple
  must equal the declared one. A family that disappears, changes kind or appears is refused. On the v4 configuration
  (feature pack on, turn-merged off) there are six, the six columns of the v6 contract's ``rows.unknown.v1``.
- **Group 3**: one ``volatile:<move>`` row per two-turn move other than Solar Beam (whose row is in the base), committed
  as strings, at extension offsets 891-897 on the v4 configuration: the rows of the v6 contract's ``rows.charge.v1``.

Groups after group 1 are declared for the v4 configuration only. A later configuration (turn-merged, or one without the
v4 feature pack) would need its own family list, group 2 strings and offsets, declared here and in the v6 contract.

**Migration rule** (what a change of the pinned simulator, or of the base vocabulary, requires):

1. An extension-only name that disappears from the simulator keeps its row.
2. A genuinely new extension name goes into a newly declared group, appended after every existing row.
3. A changed base (a name moving between the base and the extension, a base name gained or lost, a different spare-row
   count) is a new, explicitly versioned vocabulary lineage with its own declaration: its own base identity, groups and
   v6 descriptors. The committed lists and pins of this lineage are never regenerated.
4. A changed family set keeps group 2 as declared and needs an explicit decision (a new group, or a new lineage).

Moving the simulator pin therefore starts a new lineage for any name that crosses between the base and the extension. A
checkpoint trained on this lineage could not be loaded into the new one as it is: its embedding rows would first have
to be remapped row by row to the new lineage's indices by an explicit, tested growth step.

Nothing here encodes: an extended vocabulary still refuses every lookup (category_vocab.EXTENDED_VOCABULARY_REFUSAL), and
its rows are read only through the inspection builders. With the default selection (group 1 only) the latched
vocabulary is exactly the one the latch built before groups existed.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

from .category_vocab import category_identity_payload, normalize_category_value

DATA = Path(__file__).resolve().parent / 'data'
GROUP1_PATH = DATA / 'vocab_extension_group1.json'
DECLARATIONS_PATH = DATA / 'vocab_extension_declarations.json'
DECLARATIONS_SCHEMA = 'pokezero.vocab_extension_declarations.v1'
LINEAGE = 'gen3-universe-1'
UNKNOWN_MARKER = '#unknown'
V4_CONFIGURATION = (False, True)   # (include_turn_merged, include_feature_pack_v4)
DECLARED_GROUPS = (1, 2, 3)         # groups 1..k may be selected; k=1 is the default
CHARGE_MOVES = ('bounce', 'dig', 'dive', 'fly', 'razorwind', 'skullbash', 'skyattack')   # group 3, sorted
KINDS = ('ability', 'item', 'move', 'species')
GROUP_REFUSAL = 'extension groups are declared 1..3, selected as a prefix count'
LATER_GROUP_CONFIGURATION_REFUSAL = 'groups after group 1 are declared for the v4 configuration only'
DRIFT_REFUSAL = 'the simulator tree names a string in no declared extension group; declare a new group, never edit group 1'
BASE_IDENTITY_REFUSAL = 'frozen extension groups were declared against another base vocabulary; a changed base is a new lineage'
FAMILY_REFUSAL = 'the derived name families differ from the declared families; group 2 is frozen'
# The v6 contract's rows.unknown.v1 column for each declared family prefix on the v4 configuration.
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


def _sorted_strings(strings, what):
    if (type(strings) is not list or not strings or any(type(s) is not str for s in strings)
            or strings != sorted(set(strings)) or any(normalize_category_value(s) != s or not s for s in strings)):
        raise ValueError(what + ' strings are non-empty, normalized, unique and sorted')
    return tuple(strings)


@lru_cache(maxsize=1)
def _committed():
    data = json.loads(GROUP1_PATH.read_text(encoding='ascii'))
    if type(data) is not dict or sorted(data) != ['00', '01', '10', '11']:
        raise ValueError('group 1 holds one list per latch configuration')
    result = {}
    for key, strings in data.items():
        try:
            result[key] = _sorted_strings(strings, 'group 1')
        except ValueError as error:
            raise ValueError(f'{error}: {key}') from None
    return result


@lru_cache(maxsize=1)
def _declarations():
    data = json.loads(DECLARATIONS_PATH.read_text(encoding='ascii'))
    if (type(data) is not dict or data.get('schema') != DECLARATIONS_SCHEMA or data.get('lineage') != LINEAGE
            or type(data.get('configurations')) is not dict or sorted(data['configurations']) != ['00', '01', '10', '11']):
        raise ValueError('declarations hold one entry per latch configuration of this lineage')
    result = {}
    for key, entry in data['configurations'].items():
        identity = entry.get('base_identity_sha256') if type(entry) is dict else None
        if type(identity) is not str or len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity):
            raise ValueError('each configuration declares its base identity: ' + key)
        later = sorted(set(entry) - {'base_identity_sha256'})
        if (key, later) not in (('01', ['families', 'group2', 'group3']), ('00', []), ('10', []), ('11', [])):
            raise ValueError('groups 2 and 3 are declared for the v4 configuration only')
        declared = dict(base=identity)
        if later:
            families = entry['families']
            if (type(families) is not list or not families
                    or any(type(f) is not list or len(f) != 2 or any(type(x) is not str for x in f) for f in families)
                    or [f[0] for f in families] != sorted({f[0] for f in families})
                    or any(f[1] not in KINDS for f in families)):
                raise ValueError('declared families are sorted (prefix, kind) pairs')
            group2 = _sorted_strings(entry['group2'], 'group 2')
            if group2 != tuple(sorted(prefix + UNKNOWN_MARKER for prefix, _ in families)):
                raise ValueError('group 2 is one unknown row per declared family')
            if {prefix for prefix, _ in families} != set(FAMILY_COLUMNS):
                raise ValueError('declared families must be the contract columns of rows.unknown.v1')
            group3 = _sorted_strings(entry['group3'], 'group 3')
            if group3 != tuple('volatile:' + move for move in CHARGE_MOVES):
                raise ValueError('group 3 is one volatile row per two-turn move other than Solar Beam')
            declared.update(families=tuple(tuple(f) for f in families), group2=group2, group3=group3)
        result[key] = declared
    return result


def base_identity(vocabulary):
    """The digest of a vocabulary's base identity payload: its ordered tokens, aliases and spare-row count."""
    payload = category_identity_payload(vocabulary.without_extension())
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def declared_base_identity(*, include_turn_merged, include_feature_pack_v4):
    return _declarations()[_key(include_turn_merged, include_feature_pack_v4)]['base']


def group1(*, include_turn_merged, include_feature_pack_v4):
    """Group 1 for one latch configuration: the committed strings, in their committed order."""
    return _committed()[_key(include_turn_merged, include_feature_pack_v4)]


def declared_families(*, include_turn_merged, include_feature_pack_v4):
    entry = _declarations()[_key(include_turn_merged, include_feature_pack_v4)]
    if 'families' not in entry:
        raise ValueError(LATER_GROUP_CONFIGURATION_REFUSAL)
    return entry['families']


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
    """Group 2: the committed unknown rows, after checking that the families derived from today's universe are exactly
    the declared ones. Declared for the v4 configuration only."""
    declared = declared_families(include_turn_merged=include_turn_merged, include_feature_pack_v4=include_feature_pack_v4)
    derived = name_families(showdown_root, include_turn_merged=include_turn_merged,
                            include_feature_pack_v4=include_feature_pack_v4)
    if derived != declared:
        raise ValueError(f'{FAMILY_REFUSAL}: derived {derived!r}, declared {declared!r}')
    return _declarations()[_key(include_turn_merged, include_feature_pack_v4)]['group2']


def group3(*, include_turn_merged, include_feature_pack_v4):
    """Group 3: the committed charge-turn volatile rows. Declared for the v4 configuration only."""
    entry = _declarations()[_key(include_turn_merged, include_feature_pack_v4)]
    if 'group3' not in entry:
        raise ValueError(LATER_GROUP_CONFIGURATION_REFUSAL)
    return entry['group3']


def declared_groups(showdown_root, *, include_turn_merged, include_feature_pack_v4, groups):
    """Groups 1..``groups`` for one latch configuration, in order, each as a tuple of strings."""
    if type(groups) is not int or groups not in DECLARED_GROUPS:
        raise ValueError(GROUP_REFUSAL)
    result = [group1(include_turn_merged=include_turn_merged, include_feature_pack_v4=include_feature_pack_v4)]
    if groups >= 2:
        result.append(group2(showdown_root, include_turn_merged=include_turn_merged,
                             include_feature_pack_v4=include_feature_pack_v4))
    if groups >= 3:
        result.append(group3(include_turn_merged=include_turn_merged, include_feature_pack_v4=include_feature_pack_v4))
    seen = set()
    for strings in result:
        if seen & set(strings):
            raise ValueError('a later group repeats an earlier row')
        seen |= set(strings)
    return tuple(result)


def frozen_extension(computed, base, *, showdown_root, include_turn_merged, include_feature_pack_v4, groups):
    """The extension of a latched vocabulary: the declared groups concatenated, over the declared base. Refused: a base
    whose identity is not the declared one (which also covers a base that would resolve a declared row), and any string
    of ``computed`` (what the simulator tree gives today) in no selected group."""
    expected = declared_base_identity(include_turn_merged=include_turn_merged, include_feature_pack_v4=include_feature_pack_v4)
    actual = base_identity(base)
    if actual != expected:
        raise ValueError(f'{BASE_IDENTITY_REFUSAL}: declared base {expected}, given base {actual}')
    selected = declared_groups(showdown_root, include_turn_merged=include_turn_merged,
                               include_feature_pack_v4=include_feature_pack_v4, groups=groups)
    declared = {string for strings in selected for string in strings}
    unknown = sorted(set(computed) - declared)
    if unknown:
        raise ValueError(DRIFT_REFUSAL + ': ' + ', '.join(unknown[:10]))
    return tuple(string for strings in selected for string in strings)
