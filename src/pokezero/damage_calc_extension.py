"""The damage calculator over an extended category vocabulary: a separate path, selected only by tables that carry it.

An extended vocabulary (``category_vocab.ExtendedCategoryVocabulary``, the Gen 3 universe latch) places its extension
rows after the spare block. This module builds the calculator's tables for such a vocabulary and holds the extra rules
those rows need. Nothing in the plain calculator changes: ``damage_calc``, ``v5_calc``, ``v5_calc_classes``,
``v5_calc_model`` and ``damage_calc_reference`` are untouched, no plain caller imports this module, and a calculator
program traced from plain tables is the one it was before.

Tables (``build_tables``, ``build_v5_tables``, ``build_vocabulary_tables``, ``build_vocabulary_v5_tables``,
``build_class_tables``):
  - Without an extension, ``build_tables`` returns ``damage_calc.build_tables`` itself.
  - With one, the base rows and the spare rows are built by the unchanged ``damage_calc.build_tables`` (the spare rows
    as empty tokens), so every row below the extension is the plain build's. Then, on extension rows only: the new
    codes (EXTENSION_ITEMS, EXTENSION_ABILITIES, EXTENSION_SPECIES_SPECIAL), the possible-modifier flags of the new
    items and Damp, and each move row's record from the move registry (below).
  - Class tables take the vocabulary itself (the extension boundary is the vocabulary's own) and an extension row never
    replaces the species or move entry of an earlier row.

Move registry (MOVE_REGISTRY_PATH, built by ``build_move_registry``): for every Gen 3 move key of the pinned simulator's
dex, the full resolved record walked to every leaf, its digest, and its verdict. The default is "not computed". An
extension move row computes one number: the damage of one landed hit on the target itself, with no Substitute, before
any contact or between-turn effect; and only for a move that passes ALLOW_LIST and is in VERIFIED_MOVES (checked
against the pinned simulator). KO within n uses, recoil and self-KO are not computed on any extension row.

Calculator (``calculator_for``, ``v5_calculator_for``): the plain modules unless the tables carry an extension code (an
item, ability or species code that no plain table can hold: ``has_extension_codes``). Then the extended namespaces:
the plain modules' own functions (the same code objects) bound to a private copy of their globals in which ``damage``
and ``crit_chance`` are this module's, v5's ``dc`` and ``DEF_MOD_CODES`` follow, and v5's ``cell_block`` and ``mix``
run the code of damage_calc_extension_v5 (each extended function is the plain one plus the lines marked
``# extension``). On tables without extension codes both give the same values: every added term needs one.

What a code here means: the calculator has a rule for it. It does not mean the device battle engine implements the
effect; that is decided and tested separately. Rules modelled here: Sea Incense (x1.05 Special Attack for Water moves),
Deep Sea Tooth and Deep Sea Scale (x2 Clamperl's Special Attack, Special Defense), Lucky Punch (Chansey +2 critical-hit
stages), Scope Lens (+1 stage), Damp (Explosion and Self-Destruct fail while either side has it).
Not modelled in this path (the codes read as no item): the best-item search of an unrevealed opponent item and v5's
offensive-item flag of a candidate attacker consider only the pool's items.
"""
from __future__ import annotations

import __future__
import functools
import json
import re
import types
from pathlib import Path

import numpy as np

from . import damage_calc as dc
from .damage_calc import (CRIT_PROBABILITY_F32, IMMUNE_ABILITY_TYPE, PINCH_TYPES, Q_1_1, Q_1_5, Q_2, Q_HALF, ST,
                          SUPPRESSORS, TY, WX, _boosted, _chain, _fdiv, _is, _modify, normalize_id)

# ----------------------------------------------------------------------------------------------------------------------
# Codes after the v1 lists. damage_calc.ABILITIES and ITEMS are the contract spec_document records, and v5_calc
# continues its own ability codes (table ab5) after ABILITIES, so neither list changes; these codes exist only in this
# path's tables ('ab' and 'it'), on extension rows.

EXTENSION_ABILITIES = ('damp',)
EXTENSION_ITEMS = ('seaincense', 'deepseatooth', 'deepseascale', 'luckypunch', 'scopelens')
# Mappings here are read-only (types.MappingProxyType): no caller can change a code or a rule in place.
AB = types.MappingProxyType(dict(dc.AB, **{name: len(dc.ABILITIES) + i for i, name in enumerate(EXTENSION_ABILITIES)}))
IT = types.MappingProxyType(dict(dc.IT, **{name: len(dc.ITEMS) + i for i, name in enumerate(EXTENSION_ITEMS)}))
FIRST_ABILITY_CODE = len(dc.ABILITIES)
FIRST_ITEM_CODE = len(dc.ITEMS)
# Species codes after damage_calc.SPECIES_SPECIAL's (1-4): 5 Clamperl (Deep Sea Tooth / Scale), 6 Chansey (Lucky Punch).
EXTENSION_SPECIES_SPECIAL = types.MappingProxyType({'clamperl': 5, 'chansey': 6})
FIRST_SPECIES_CODE = 5
Q_1_05 = 4300              # mods/gen3/items.ts seaincense: onModifySpA chainModify(1.05)

# The possible-modifier flags of extension rows ('it_off_mod', 'ab_def_mod'): every type booster, Sea Incense and Deep
# Sea Tooth may raise the holder's attacking stat; Damp may stop the attacker's move.
OFF_MOD_ITEMS = dc.OFF_MOD_ITEMS | frozenset(dc.TYPE_BOOST_ITEMS) | {'seaincense', 'deepseatooth'}
DEF_MOD_ABILITIES = dc.DEF_MOD_ABILITIES | {'damp'}

# How this path treats each Gen 3 battle item (gen3_universe's 61) and each Gen 3 ability outside the pool. Items with
# a code (table 'it'): the pool's, every 1.1x type booster and EXTENSION_ITEMS; v5_calc reads Lum Berry and White Herb
# from its own tables. Every other battle item is listed here as not modelled, with the reason.
ITEMS_NOT_MODELLED = types.MappingProxyType({
    'speed or turn order': ('machobrace', 'quickclaw'),   # Quick Claw: the Gen 3 action-speed roll, not a priority
    'accuracy': ('brightpowder', 'laxincense'),
    'Ditto-only Defense, which ends on Transform': ('metalpowder',),
    'survival chance': ('focusband',),
    'HP restored during or after a turn': ('shellbell', 'sitrusberry', 'oranberry', 'aguavberry', 'figyberry',
                                           'iapapaberry', 'magoberry', 'wikiberry'),
    'stat or critical-hit berry at low HP': ('ganlonberry', 'apicotberry', 'lansatberry', 'starfberry'),
    'status or PP cure': ('cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry',
                          'leppaberry', 'mentalherb'),
    'no effect on damage': ('kingsrock', 'mail'),
})
ABILITIES_OUTSIDE_POOL = types.MappingProxyType({'damp': 'code: Explosion and Self-Destruct fail while either side has it',
                          'raindish': 'not modelled: HP restored in rain',
                          'lightningrod': 'no single-battle effect in Gen 3',
                          'illuminate': 'no battle effect', 'stench': 'no battle effect in Gen 3'})
if AB['damp'] != len(dc.ABILITIES):   # damage_calc_extension_v5.cell_block reads Damp's code as len(ABILITIES)
    raise ImportError('Damp must take the first ability code after damage_calc.ABILITIES')

_RECORD_DEFAULTS = types.MappingProxyType(dict(bp=0, type=-1, phys=False, special=0, hits=1, acc=0, high_crit=False,
                                                ko_n=False, drop_stat=0, drop=0))


# ----------------------------------------------------------------------------------------------------------------------
# The move registry: the calculator's half of the proven-mechanics registry, fail-closed.
#
# MOVE_REGISTRY_PATH holds, for every Gen 3 move key of the pinned simulator's dex, the full resolved record (every
# nested field and value; callbacks, cycles and empty containers as marker objects), its digest, and the verdict of
# ALLOW_LIST on it. It is the output of build_move_registry(move_census(showdown_root)); a test rebuilds it from the
# pinned simulator and requires the same text, so any upstream change to any nested field or value, or a callback added
# or removed, fails the build until the file is regenerated and reviewed. A callback's BODY is not recorded: a body that
# changes under an unchanged field name is invisible to the registry by design. On load, each record's digest and
# verdict are checked against the record itself.
#
# What an extension move row computes (the default is "not computed"):
#   - one number: the damage of one landed hit of the move on the target itself (its rolls, accuracy and critical-hit
#     chance), with no Substitute, before any contact or between-turn effect. The row is computed only when the move
#     passes ALLOW_LIST AND is in VERIFIED_MOVES, the moves a test checks against the pinned simulator (fixed matchups,
#     every normal and critical roll, accuracy, critical-hit stage, priority and hit count).
#   - nothing else: KO within two and three uses, recoil and self-KO are not computed on any extension row (they read
#     0 and are outside the claim). Moves with multi-hit or recoil are not computed at all (so no computed row reports
#     a recoil of 0 that is not real), and no Hidden Power row is computed, generic or typed, by any path: the tables
#     clear the generic flag and build_class_tables clears the class Hidden Power override of extension rows.

MOVE_REGISTRY_PATH = Path(__file__).resolve().parent / 'data' / 'gen3_move_mechanics.json'
MOVE_REGISTRY_SCHEMA = 'pokezero.calc_move_registry.v3'
# Markers the census writes for leaves that are not plain values. Each is an object, so no text, number or boolean rule
# can ever accept one: a callback (by its field name only; a callback BODY that changes under an unchanged field name is
# invisible to this registry by design), a reference cycle, an empty array, an empty object.
CALLBACK = '$callback'


def callback_marker():
    """The census's leaf value for a callback (a fresh dict each time)."""
    return {CALLBACK: True}


_MOVE_CENSUS_SCRIPT = r"""
const root = process.argv[1];
const {Moves} = require(root + '/dist/data/moves.js');
const {Dex} = require(root + '/dist/sim');
const gen3 = Dex.forGen(3);
const out = {};
for (const key of Object.keys(Moves).sort()) {
  const m = gen3.moves.get(key);
  if (!m || !m.exists || m.isNonstandard || m.num < 1 || m.num > 354) continue;
  const leaves = {};
  const walk = (path, v, seen) => {
    if (v === undefined) return;
    if (typeof v === 'function') { leaves[path] = {'$callback': true}; return; }
    if (v === null || typeof v !== 'object') { leaves[path] = v; return; }
    if (seen.includes(v)) { leaves[path] = {'$cycle': true}; return; }
    const inner = seen.concat([v]);
    if (Array.isArray(v)) {
      if (!v.length) leaves[path] = {'$empty': 'array'};
      v.forEach((x, i) => walk(path + '[' + i + ']', x, inner));
      return;
    }
    const keys = Object.keys(v);
    if (!keys.length) leaves[path] = {'$empty': 'object'};
    for (const k of keys) walk(path ? path + '.' + k : k, v[k], inner);
  };
  walk('', m, []);
  out[key] = leaves;
}
console.log(JSON.stringify(out));
"""


def move_census(showdown_root):
    """{move key: {leaf path: value}} of every Gen 3 move (dex numbers 1-354; typed Hidden Powers under their own keys):
    the simulator's resolved Gen 3 record walked to every leaf, nested objects dotted, arrays indexed; callbacks,
    cycles and empty containers as marker objects. Only undefined values are left out."""
    from .node_json import run_node_json
    return run_node_json(_MOVE_CENSUS_SCRIPT, str(showdown_root), what='Gen 3 move census')


class _Rule(tuple):
    """A rule for one leaf: a tuple (kind, *fields), so its contents cannot change. It is made only by the functions
    below (tuple.__new__), never by calling the class; __init__ always raises, so an existing rule cannot be
    re-initialised, and the class has no instance dictionary or slots, so no attribute can be assigned."""
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        raise TypeError('allow-list rules are made by _values, _ints, _accuracy and _text')

    def __init__(self, *args, **kwargs):
        raise TypeError('allow-list rules are immutable')

    @classmethod
    def _of(cls, *fields):
        return tuple.__new__(cls, fields)

    def __call__(self, v):
        kind = self[0]
        if kind == 'values':
            return any(type(v) is type(a) and v == a for a in self[1])
        if kind == 'ints':
            return type(v) is int and self[1] <= v <= self[2]
        if kind == 'accuracy':
            return v is True or (type(v) is int and 1 <= v <= 100)
        if kind == 'text':
            return type(v) is str   # a marker (callback, cycle, empty container) is an object, never text
        return False

    def describe(self):
        kind = self[0]
        if kind == 'values':
            return list(self[1])
        if kind == 'ints':
            return f'an integer from {self[1]} through {self[2]}'
        if kind == 'accuracy':
            return 'true (never misses: mv_acc 101), or an integer from 1 through 100'
        return 'any text'


def _values(*values):
    """Exactly these values (type included: 1 is not True); only str, int, bool and None values."""
    if not all(v is None or type(v) in (str, int, bool) for v in values):
        raise TypeError('allow-list values are str, int, bool or None')
    return _Rule._of('values', tuple(values))


def _ints(lo, hi):
    return _Rule._of('ints', int(lo), int(hi))


def _accuracy():
    return _Rule._of('accuracy')


def _text():
    return _Rule._of('text')


_TYPES = _values(*(t.capitalize() for t in dc.TYPE_NAMES))
_FALSE = _values(False)
# Leaves that change nothing the extension rows compute (text, identity, PP, later-generation fields, the flags of moves
# that call or copy others, the defaults of the ignore and override fields), or that the plain calculator's first-use
# code models: power, type, category, accuracy (1-100, or true: never misses), critical-hit ratio, priority, target, and
# effects that land after the hit (one secondary effect, the user's own stat drops), which the claim below excludes.
# Everything else makes the move not computed: every callback, every condition object, multi-hit, self-destruct, any
# recoil (it has no validity signal of its own yet: a computed row would report recoil 0, the value of a move without
# recoil), the Hidden Power family ('realMove': its type and power come from the attacker's IVs, resolved per class),
# and any field or value not named here.
_SECONDARY = {'chance': _ints(1, 100), 'status': _values('par', 'brn', 'psn', 'tox', 'frz'),
              'volatileStatus': _values('flinch', 'confusion'),
              **{f'boosts.{s}': _values(-1, -2) for s in ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy')},
              **{f'self.boosts.{s}': _values(1) for s in ('atk', 'def', 'spa', 'spd', 'spe')}}
ALLOW_LIST = types.MappingProxyType({
    **{k: _text() for k in ('name', 'fullname', 'id', 'desc', 'shortDesc')},
    'num': _ints(1, 354), 'gen': _ints(1, 3), 'effectType': _values('Move'), 'exists': _values(True),
    'isNonstandard': _values(None),
    'contestType': _values('Cool', 'Tough', 'Clever', 'Beautiful', 'Cute'),
    **{k: _FALSE for k in ('affectsFainted', 'forceSTAB', 'hasSheerForceBoost', 'ignoreAbility', 'ignoreDefensive',
                           'ignoreImmunity', 'ignoreNegativeOffensive', 'ignoreOffensive', 'ignorePositiveDefensive',
                           'isMax', 'isZ', 'noCopy', 'noPPBoosts', 'spreadHit', 'struggleRecoil')},
    'nonGhostTarget': _values(''), 'sourceEffect': _values(''),
    'type': _TYPES, 'baseMoveType': _TYPES, 'category': _values('Physical', 'Special'),
    'basePower': _ints(1, 250), 'accuracy': _accuracy(), 'critRatio': _values(1, 2),
    'priority': _ints(-6, 5), 'pp': _ints(1, 40), 'maxMove.basePower': _ints(0, 250), 'zMove.basePower': _ints(0, 250),
    'target': _values('normal', 'any', 'randomNormal', 'allAdjacentFoes', 'allAdjacent'),
    **{f'flags.{f}': _values(1) for f in ('allyanim', 'bite', 'bullet', 'contact', 'dance', 'defrost', 'distance',
                                          'failcopycat', 'failencore', 'failinstruct', 'failmefirst', 'failmimic',
                                          'gravity', 'metronome', 'mirror', 'noassist', 'nonsky', 'noparentalbond',
                                          'nosketch', 'nosleeptalk', 'protect', 'pulse', 'punch', 'slicing', 'wind')},
    **{f'self.boosts.{s}': _values(-1, -2) for s in ('atk', 'def', 'spa', 'spd', 'spe')},
    **{f'secondary.{k}': v for k, v in _SECONDARY.items()},
    **{f'secondaries[0].{k}': v for k, v in _SECONDARY.items()},
})
# Leaves every computed move must have (a missing one makes it not computed), and groups whose leaves come together.
REQUIRED_LEAVES = ('name', 'id', 'num', 'type', 'category', 'basePower', 'accuracy', 'critRatio', 'priority', 'target',
                   'pp')
FIELD_GROUPS = (('recoil[0]', 'recoil[1]'),)   # recoil itself is not allowed; the group still guards its shape


# The moves whose first-use damage was checked against the pinned simulator by
# tests/test_damage_calc_extension.py (VerificationTests): every extension move of the Gen 3 universe vocabulary that
# passes ALLOW_LIST, on the actual built v1 and v5 rows, in two fixed matchups: all 16 normal and 16 critical rolls,
# accuracy, critical-hit stage, priority and hit count. The test derives this set from the simulator and requires it to
# equal this one.
VERIFIED_MOVES = frozenset({
    'acid', 'aeroblast', 'aircutter', 'ancientpower', 'aurorabeam', 'bite', 'blazekick', 'blizzard', 'boneclub',
    'bubble', 'bubblebeam', 'confusion', 'constrict', 'crabhammer', 'crushclaw', 'cut', 'dizzypunch', 'dragonbreath',
    'dynamicpunch', 'eggbomb', 'ember', 'feintattack', 'flamewheel', 'gust', 'heatwave', 'hornattack', 'hyperfang',
    'icywind', 'karatechop', 'lick', 'lusterpurge', 'megakick', 'megapunch', 'metalclaw', 'mistball', 'muddywater',
    'mudslap', 'octazooka', 'peck', 'poisonfang', 'poisonsting', 'poisontail', 'pound', 'powdersnow', 'psybeam',
    'rocksmash', 'rockthrow', 'rocktomb', 'rollingkick', 'scratch', 'shadowpunch', 'shockwave', 'slam', 'slash',
    'sludge', 'smog', 'spark', 'strength', 'swift', 'tackle', 'thundershock', 'twister', 'vinewhip', 'visegrip',
    'vitalthrow', 'waterfall', 'watergun', 'waterpulse', 'wingattack', 'zapcannon'})


def _allowed(path, value):
    """Whether one leaf is inside ALLOW_LIST; a path the list does not name is not."""
    spec = ALLOW_LIST.get(path)
    return spec is not None and spec(value)


def _structure(census):
    """Failing structural checks: missing required leaves, incomplete groups, a secondary effect that is not the same
    single effect under 'secondary' and 'secondaries[0]' (with its chance)."""
    failing = [['(missing)', path] for path in REQUIRED_LEAVES if path not in census]
    for group in FIELD_GROUPS:
        present = [path for path in group if path in census]
        if present and len(present) != len(group):
            failing.append(['(incomplete group)', list(group)])
    first = {p[len('secondary.'):]: v for p, v in census.items() if p.startswith('secondary.')}
    listed = {p[len('secondaries[0].'):]: v for p, v in census.items() if p.startswith('secondaries[0].')}
    if first != listed or (first and 'chance' not in first):
        failing.append(['(secondary effect)', 'secondary and secondaries[0] differ, or no chance'])
    return failing


def classify_move(move, census):
    """(record or None, failing leaves [[path, value]]) of one move's census under the allow-list. Never raises for
    a census that is a mapping of leaf paths: anything missing or unexpected makes the move not computed."""
    failing = [[path, value] for path, value in sorted(census.items()) if not _allowed(path, value)]
    failing += _structure(census)
    special = dc.SPECIAL_MOVES.get(move, 0)
    if special:
        failing.append(['(plain special code)', special])
    if failing:
        return None, failing
    drops = [(1, -census['self.boosts.atk'])] if 'self.boosts.atk' in census else []
    drops += [(2, -census['self.boosts.spa'])] if 'self.boosts.spa' in census else []
    drop_stat, drop = drops[0] if drops else (0, 0)
    record = dict(bp=int(census['basePower']), type=dc.TY[normalize_id(census['type'])],
                  phys=census['category'] == 'Physical', special=0, hits=1,
                  acc=101 if census['accuracy'] is True else int(census['accuracy']),
                  high_crit=census['critRatio'] == 2, ko_n=False, drop_stat=drop_stat, drop=drop,
                  recoil_num=int(census.get('recoil[0]', 0)), recoil_den=int(census.get('recoil[1]', 0)))
    return record, []


def census_digest(census):
    """SHA-256 of a move's census in canonical serialisation (sorted keys, no whitespace, ASCII)."""
    import hashlib
    text = json.dumps(census, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(text.encode('ascii')).hexdigest()


def build_move_registry(census):
    """The registry document (MOVE_REGISTRY_PATH's content) from move_census's output."""
    moves = {}
    for move in sorted(census):
        record, failing = classify_move(move, census[move])
        moves[move] = dict(digest=census_digest(census[move]), census=census[move], allowed=record is not None,
                           failing=failing, record=record)
    damaging = [m for m in moves.values() if m['census'].get('category') != 'Status']
    by_field = {}
    for m in damaging:
        for path in sorted({re.sub(r'\[\d+\]', '[]', p) for p, _ in m['failing']}):
            by_field[path] = by_field.get(path, 0) + 1
    summary = dict(keys=len(moves), damaging_keys=len(damaging),
                   allowed=sum(m['allowed'] for m in moves.values()),
                   allowed_with_recoil=sum(bool(m['allowed'] and m['record']['recoil_num']) for m in moves.values()),
                   damaging_not_allowed_by_field=by_field)
    allow = {path: spec.describe() for path, spec in sorted(ALLOW_LIST.items())}
    return dict(schema=MOVE_REGISTRY_SCHEMA, allow_list=allow, summary=summary, moves=moves)


def registry_text(document):
    """The file's text: the head indented, then one line per move (sorted keys throughout)."""
    head = {k: v for k, v in document.items() if k != 'moves'}
    lines = json.dumps(head, indent=1, sort_keys=True).rstrip('}').rstrip().rstrip('\n')
    moves = ',\n'.join(f'  {json.dumps(k)}: {json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=True)}'
                       for k, v in sorted(document['moves'].items()))
    return lines + ',\n "moves": {\n' + moves + '\n }\n}\n'


def write_move_registry(showdown_root, path=MOVE_REGISTRY_PATH):
    """Rebuild the registry file from a Showdown checkout (the pinned one): the only way it is written."""
    Path(path).write_text(registry_text(build_move_registry(move_census(showdown_root))), encoding='utf-8')


def _freeze(value):
    """A read-only copy of a JSON document: mappings as mapping proxies, lists as tuples."""
    if isinstance(value, dict):
        return types.MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def load_move_registry(path=MOVE_REGISTRY_PATH):
    """The registry document at ``path``, read-only, after checking each move: its digest is its census's, and its
    verdict, failing leaves and record are what classify_move gives that census. Refused otherwise."""
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    if document.get('schema') != MOVE_REGISTRY_SCHEMA:
        raise ValueError(f'{Path(path).name} is not a {MOVE_REGISTRY_SCHEMA} document')
    for move, entry in document['moves'].items():
        if census_digest(entry['census']) != entry['digest']:
            raise ValueError(f'the move registry\'s record of {move!r} does not match its digest')
        record, failing = classify_move(move, entry['census'])
        if (entry['allowed'], entry['failing'], entry['record']) != (record is not None, failing, record):
            raise ValueError(f'the move registry\'s verdict on {move!r} is not its census\'s')
    return _freeze(document)


_REGISTRY = []


def move_registry():
    """The committed registry document (read and checked once)."""
    if not _REGISTRY:
        _REGISTRY.append(load_move_registry())
    return _REGISTRY[0]


def _check_against_dex(move_id, entry, info):
    """The registry was built from the same dex the tables read: refuse a drift in the fields both carry (power,
    accuracy, type, Gen 3 category, and whether the move has recoil or crash damage, drain, or self-destruct)."""
    census = entry['census']
    accuracy = 100 if census.get('accuracy') is True else census.get('accuracy', 0)
    dex_view = (int(info.base_power), float(info.accuracy), normalize_id(info.type), info.gen3_category,
                bool(info.recoil), bool(info.drain), bool(info.selfdestruct))
    registry_view = (int(census.get('basePower', 0)), float(accuracy), normalize_id(census.get('type')),
                     census.get('category'), 'recoil[0]' in census or census.get('hasCrashDamage') is True,
                     'drain[0]' in census, bool(census.get('selfdestruct')))
    if dex_view != registry_view:
        raise ValueError(f'the move registry does not match the dex for {move_id!r}: {registry_view} != {dex_view}')


def computable(move_id, dex):
    """Whether an extension move row of this move id is computed (v1 tables): see move_record."""
    return move_record(move_id, dex) is not None


def move_record(move_id, dex, *, v5=False):
    """An extension move row's table entry (None if not computed): the registry's record of a move that passes the
    allow-list and is in VERIFIED_MOVES, with KO within n uses off. A move the registry does not hold is not computed.
    ``v5``: the entry v5 tables take, with v5's recoil fields, which are 0 (recoil is not computed on extension rows)."""
    entry = move_registry()['moves'].get(move_id)
    info = dex.move_info(move_id)
    if entry is None or info is None:
        return None
    _check_against_dex(move_id, entry, info)
    record = entry['record']
    if record is None or move_id not in VERIFIED_MOVES:
        return None
    plain = dc.move_record(move_id, dex)
    if plain is None or any(plain[k] != record[k] for k in ('bp', 'type', 'phys')):
        raise ValueError(f'the move registry and damage_calc.move_record disagree on {move_id!r}')
    out = {k: record[k] for k in _RECORD_DEFAULTS}
    out['ko_n'] = False   # KO within n uses: not computed for any extension move
    if v5:
        out.update(recoil_num=0, recoil_den=0)   # recoil: not computed for any extension move
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Tables

def first_extension_row(tokens, oov_buckets):
    """Row of the first extension token: after padding, the base tokens and the spare block."""
    return 1 + len(tokens) + int(oov_buckets)


def build_tables(tokens, dex, *, rows=None, extension=(), oov_buckets=16):
    """(tables, meta) of the v1 calculator for a vocabulary's base ``tokens`` and its ``extension`` tokens.

    No extension: ``damage_calc.build_tables(tokens, dex, rows=rows)``, returned as it is. With one: the extension
    tokens sit at their real rows, ``first_extension_row(tokens, oov_buckets)`` on; the base rows and the empty spare
    rows are damage_calc's build of the same rows, and this path's rules apply to the extension rows only."""
    extension = tuple(extension)
    if not extension:
        return dc.build_tables(tokens, dex, rows=rows)
    if int(oov_buckets) < 1:
        raise ValueError('an extended vocabulary keeps at least one spare row')
    start = first_extension_row(tokens, oov_buckets)
    tables, meta = dc.build_tables(tuple(tokens) + ('',) * int(oov_buckets) + extension, dex, rows=rows)
    for row, token in enumerate(extension, start=start):
        _extend_row(tables, row, token, dex)
    meta = dict(meta, tokens=len(tokens), spare=int(oov_buckets), extension=len(extension), first_extension_row=start,
                species=int(tables['sp_valid'].sum()), move_rows=int(tables['mv_valid'].sum()),
                computed_move_rows=int(tables['mv_computed'].sum()))
    return tables, meta


def _vocabulary_parts(vocabulary):
    """(base tokens, extension tokens, spare rows, size) of a genuine CategoryVocabulary or ExtendedCategoryVocabulary.
    Anything else is refused: the extension boundary is the vocabulary's own (``base_size``), never passed alongside
    it."""
    from .category_vocab import CategoryVocabulary, ExtendedCategoryVocabulary
    if type(vocabulary) not in (CategoryVocabulary, ExtendedCategoryVocabulary):
        raise TypeError('a CategoryVocabulary or ExtendedCategoryVocabulary is required, not '
                        f'{type(vocabulary).__name__}')
    tokens, spare = tuple(vocabulary.tokens), int(vocabulary.oov_buckets)
    extension = tuple(vocabulary.extension) if type(vocabulary) is ExtendedCategoryVocabulary else ()
    if spare < 1 or vocabulary.size != 1 + len(tokens) + spare + len(extension):
        raise ValueError('the vocabulary\'s size is not its rows: padding, base tokens, spare rows and extension')
    if int(vocabulary.base_size) != first_extension_row(tokens, spare):
        raise ValueError('the vocabulary\'s extension rows are not after its base tokens and spare rows')
    return tokens, extension, spare, int(vocabulary.size)


def build_vocabulary_tables(vocabulary, dex, *, rows=None):
    """build_tables for a CategoryVocabulary, plain or extended; ``rows`` defaults to its size."""
    tokens, extension, spare, size = _vocabulary_parts(vocabulary)
    return build_tables(tokens, dex, rows=size if rows is None else rows, extension=extension, oov_buckets=spare)


def _extend_row(T, row, token, dex):
    t = str(token).strip().lower()
    kind, _, name = t.partition(':')
    if kind == 'species':
        key = normalize_id(name)
        if T['sp_valid'][row] and key in EXTENSION_SPECIES_SPECIAL:
            T['sp_special'][row] = EXTENSION_SPECIES_SPECIAL[key]
    elif _move_key(t) is not None:
        record = move_record(_move_key(t), dex)
        T['mv_computed'][row] = record is not None
        T['mv_generic_hp'][row] = False   # no generic Hidden Power bypass on an extension row
        for field, value in (record or _RECORD_DEFAULTS).items():
            T['mv_' + field][row] = value
    elif t.startswith('belief:possible_ability:'):
        key = normalize_id(t[len('belief:possible_ability:'):])
        if key in EXTENSION_ABILITIES:
            T['ab'][row] = AB[key]
        T['ab_def_mod'][row] = key in DEF_MOD_ABILITIES
    elif t.startswith('belief:possible_item:'):
        key = normalize_id(t[len('belief:possible_item:'):])
        if key in EXTENSION_ITEMS:
            T['it'][row] = IT[key]
        T['it_off_mod'][row] = key in OFF_MOD_ITEMS


def _move_key(t):
    """The move id of an extension row's token, or None (not a move row). A generic 'move:hiddenpower' row is a move row
    like any other: its registry record is not computed, and _extend_row clears its generic flag, so the decoder's
    generic Hidden Power path (which takes the type from the observation) cannot turn it back on."""
    kind, _, name = t.partition(':')
    if kind == 'move':
        return normalize_id(name)
    if t.startswith('belief:possible_move:'):
        return normalize_id(t[len('belief:possible_move:'):])
    return None


def build_v5_tables(tokens, dex, *, rows=None, extension=(), oov_buckets=16):
    """(tables, meta): build_tables plus v5's tables (``v5_calc.extend_tables``, unchanged, over the same rows), then on
    every extension move row the registry's v5 entry, written over whatever v5's by-name rules set there: computed with
    the registry's record and recoil, or not computed (no fixed damage, no recoil, the defaults). KO within n uses is
    off on every extension row."""
    from . import v5_calc as v5
    tables, meta = build_tables(tokens, dex, rows=rows, extension=extension, oov_buckets=oov_buckets)
    tables = v5.extend_tables(tables, meta['text'], dex)
    for row in range(meta.get('first_extension_row', len(meta['text'])), len(meta['text'])):
        key = _move_key(meta['text'][row])
        if key is None:
            continue
        record = move_record(key, dex, v5=True)
        tables['mv_computed'][row] = record is not None
        tables['mv_fixed_level'][row] = False
        for field, value in (record or dict(_RECORD_DEFAULTS, recoil_num=0, recoil_den=0)).items():
            tables['mv_' + field][row] = value
    meta = dict(meta, computed_move_rows=int(np.asarray(tables['mv_computed']).sum()))   # v5's own count
    return tables, meta


def build_vocabulary_v5_tables(vocabulary, dex, *, rows=None):
    """build_v5_tables for a CategoryVocabulary, plain or extended; ``rows`` defaults to its size."""
    tokens, extension, spare, size = _vocabulary_parts(vocabulary)
    return build_v5_tables(tokens, dex, rows=size if rows is None else rows, extension=extension, oov_buckets=spare)


def build_class_tables(k1, vocabulary, dex):
    """``v5_calc_classes.build`` for a vocabulary (plain or extended; the extension boundary is the vocabulary's own,
    see _vocabulary_parts). An extension row never replaces the species or move entry of an earlier row: it is left
    out of the class build (its move key, which ``v5_calc.extend_tables`` shares across a move's rows, is the earlier
    row's). A plain vocabulary: ``v5_calc_classes.build`` of its text, unchanged. The move keys are derived here from
    the same vocabulary (build_vocabulary_v5_tables); there is no key input to get wrong."""
    from . import v5_calc_classes as cl
    tokens, extension, spare, size = _vocabulary_parts(vocabulary)
    first = int(vocabulary.base_size)   # the vocabulary's own first extension row (its size when it has none)
    text = [''] + [str(t).strip().lower() for t in tokens] + [''] * spare + [str(t).strip().lower() for t in extension]
    tables, meta = build_vocabulary_v5_tables(vocabulary, dex)
    if meta['text'] != text:
        raise ValueError('the vocabulary\'s table text is not its rows')
    mv_key = tables['mv_key']
    name = lambda r: normalize_id(text[r].rsplit(':', 1)[-1])
    seen, masked = set(), list(text)
    for r, token in enumerate(text):
        if token.startswith('species:'):
            key = ('species', name(r))
        elif token.startswith(('belief:possible_move:', 'move:')):
            move = name(r)
            key = ('move', 'hiddenpower' if move.startswith('hiddenpower') else move)
        else:
            continue
        if r >= first and key in seen:
            masked[r] = ''
        seen.add(key)
    CT = cl.build(k1, masked, dex, mv_key=mv_key)
    # The eligibility verdict survives class resolution: v5_calc.candidate_moves turns a pool move's computed flag ON
    # from the attacker class's Hidden Power type wherever pool_hp is set. For a pool move described by an extension
    # row that would override the row's verdict (no extension Hidden Power row is computed), so it is cleared there;
    # the candidate view then reads the row's own flag. Downstream code may clear an extension move's computed flag,
    # never set it. Rows below the extension keep the plain class build.
    CT['pool_hp'] = CT['pool_hp'] & ~(CT['pool_row'] >= first)
    return CT


# ----------------------------------------------------------------------------------------------------------------------
# Selection

def _table(tables, name):
    return np.asarray(tables[name] if name in tables else tables['c.' + name])


def has_extension_codes(tables):
    """True when the tables (v1, v5, or v5_calc_model's merged 'c.'-prefixed form) hold a code only this path has."""
    return bool((_table(tables, 'it') >= FIRST_ITEM_CODE).any() or (_table(tables, 'ab') >= FIRST_ABILITY_CODE).any()
                or (_table(tables, 'sp_special') >= FIRST_SPECIES_CODE).any())


def calculator_for(tables):
    """The v1 calculator module for these tables: ``damage_calc`` itself unless they carry an extension code."""
    return extended_calculators()[0] if has_extension_codes(tables) else dc


def v5_calculator_for(tables):
    """The v5 calculator module for these tables: ``v5_calc`` itself unless they carry an extension code."""
    if has_extension_codes(tables):
        return extended_calculators()[1]
    from . import v5_calc as v5
    return v5


_EXTENDED = []


def extended_calculators():
    """(v1 namespace, v5 namespace) of the extended path, built once."""
    if not _EXTENDED:
        from . import v5_calc as v5
        from . import damage_calc_extension_v5 as ext5
        dc_ext = rebound(dc, 'pokezero.damage_calc_extension.v1', dict(damage=damage, crit_chance=crit_chance))
        codes = tuple(AB[a] for a in sorted(DEF_MOD_ABILITIES) if a in AB)
        v5_ext = rebound(v5, 'pokezero.damage_calc_extension.v5', dict(dc=dc_ext, DEF_MOD_CODES=codes),
                         replace=dict(cell_block=ext5.cell_block, mix=ext5.mix))
        _EXTENDED.extend((dc_ext, v5_ext))
    return tuple(_EXTENDED)


_IMMUTABLE = (type(None), bool, int, float, complex, str, bytes, range, np.generic, np.dtype, types.ModuleType,
              types.BuiltinFunctionType, type(__future__.annotations))


def _private_copy(value, own, where, active=()):
    """A copy of a module-level value that shares no mutable object with it (dicts, lists, sets, tuples, frozensets,
    mapping proxies and non-object arrays are copied all the way down, with no depth limit). Refuses a function of the
    module (``own``) anywhere inside, a reference cycle, and any object of another type."""
    if isinstance(value, types.FunctionType):
        if value in own:
            raise ValueError(f'{where} holds a module function outside the module globals')
        return value
    if isinstance(value, (_IMMUTABLE, type)):
        return value
    if id(value) in active:
        raise ValueError(f'{where} holds a reference cycle')
    active = active + (id(value),)
    copy_of = lambda v: _private_copy(v, own, where, active)
    if isinstance(value, types.MappingProxyType):
        return types.MappingProxyType({copy_of(k): copy_of(v) for k, v in value.items()})
    if type(value) is dict:
        return {copy_of(k): copy_of(v) for k, v in value.items()}
    if type(value) in (list, tuple, set, frozenset):
        return type(value)(copy_of(v) for v in value)
    if type(value) is np.ndarray and value.dtype != object:
        return value.copy()
    raise ValueError(f'{where} holds a {type(value).__name__}, which the rebinding cannot copy')


def _names(code):
    out = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            out |= _names(const)
    return out


_INERT_CLASS_ATTRIBUTES = (types.GetSetDescriptorType, types.MemberDescriptorType, types.WrapperDescriptorType,
                           types.MethodDescriptorType, types.BuiltinFunctionType)


def _class_functions(cls, where):
    """The Python functions a class defined in the module runs: methods, static and class methods, property accessors,
    cached properties and those of nested classes. Refuses any other descriptor or callable object."""
    out = []
    for attr, value in vars(cls).items():
        if isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
        if isinstance(value, property):
            out += [f for f in (value.fget, value.fset, value.fdel) if f is not None]
        elif isinstance(value, functools.cached_property):
            out.append(value.func)
        elif isinstance(value, types.FunctionType):
            out.append(value)
        elif isinstance(value, type):
            out += _class_functions(value, f'{where}.{attr}')
        elif isinstance(value, (_IMMUTABLE, _INERT_CLASS_ATTRIBUTES)) or type(value) in (dict, list, tuple):
            continue
        elif hasattr(type(value), '__get__') or callable(value):
            raise ValueError(f'{where}.{attr} is a {type(value).__name__} the rebinding cannot inspect')
    if not all(isinstance(f, types.FunctionType) for f in out):
        raise ValueError(f'{where} has an accessor that is not a Python function')
    return out


def rebound(module, name, overrides, *, replace=None):
    """A namespace whose functions are ``module``'s own (the same code objects) bound to a copy of its globals with
    ``overrides`` applied; ``replace`` maps names of the module's own functions to functions whose code runs instead,
    bound to that same copy. ``module`` itself is not touched.

    What it checks, and refuses otherwise: every override and replacement names a global of the module; no own
    function is a closure; no own function sits in a default, a keyword default, a function attribute or any other
    module-level value (searched all the way down through dicts, lists, tuples, sets, frozensets and mapping proxies);
    each such value is copied so that the namespace shares no mutable object with the module (an object of any other
    type, or an object array, is refused); no class defined in the module runs a method, static or class method,
    property accessor or cached property that reads a name the overrides change, directly or through the module's
    functions (other descriptors and callable objects in such a class are refused). Names it does not see: code that
    reaches the module through another module's globals, or that looks names up dynamically (getattr, globals())."""
    replace = dict(replace or {})
    space = types.ModuleType(name, module.__doc__)
    g = space.__dict__
    source = vars(module)
    unknown = (set(overrides) | set(replace)) - set(source)
    if unknown:
        raise ValueError(f'overrides name no global of {module.__name__}: {sorted(unknown)}')
    own = {k: v for k, v in source.items() if isinstance(v, types.FunctionType) and v.__globals__ is source}
    own_set = set(own.values())
    if set(replace) - set(own) or any(not isinstance(f, types.FunctionType) or f.__closure__ for f in replace.values()):
        raise ValueError('a replacement must name a function of the module and be a function without a closure')
    for k, f in own.items():
        if f.__closure__:
            raise ValueError(f'{module.__name__}.{k} is a closure')
        for part in (f.__defaults__ or (), f.__kwdefaults__ or {}):
            try:
                _private_copy(part, own_set, f'{module.__name__}.{k}')
            except ValueError as error:
                if 'module function' in str(error):
                    raise ValueError(f'{module.__name__}.{k} holds a module function in a default') from None
                raise
    # the names whose meaning the overrides change: the overrides, the replaced functions and every function that
    # reaches one
    tainted, grown = set(overrides) | set(replace), True
    while grown:
        grown = False
        for k, f in own.items():
            if k not in tainted and _names(f.__code__) & tainted:
                tainted.add(k)
                grown = True
    for k, v in source.items():
        if k in own or k.startswith('__'):
            continue
        if isinstance(v, type) and v.__module__ == module.__name__:
            reads = set().union(*(_names(m.__code__) for m in _class_functions(v, f'{module.__name__}.{k}')))
            if reads & tainted:
                raise ValueError(f'{module.__name__}.{k} has a method that reads a name the overrides change')
    g.update({k: v for k, v in source.items() if k not in ('__name__', '__spec__', '__loader__')})
    for k, v in source.items():
        if k not in own and not k.startswith('__') and k not in overrides:
            g[k] = _private_copy(v, own_set, f'{module.__name__}.{k}')
    g['__name__'] = name
    for k, f in own.items():
        code = replace[k] if k in replace else f
        copy_ = types.FunctionType(code.__code__, g, f.__name__, _private_copy(code.__defaults__, own_set, k), None)
        copy_.__kwdefaults__ = _private_copy(dict(code.__kwdefaults__), own_set, k) if code.__kwdefaults__ else None
        copy_.__qualname__, copy_.__doc__, copy_.__module__ = f.__qualname__, code.__doc__, name
        copy_.__annotations__ = dict(code.__annotations__)
        copy_.__dict__.update(_private_copy(dict(code.__dict__), own_set, f'{module.__name__}.{k}'))
        g[k] = copy_
    g.update(overrides)
    return space


# ----------------------------------------------------------------------------------------------------------------------
# The vectorized functions of this path: damage_calc.damage and damage_calc.crit_chance, each with the lines marked
# '# extension' added (and nothing else changed; tests/test_damage_calc_extension.py checks this against the source).

def damage(o, T, att, mv, dfn, weather, *, crit, drop_steps=0):
    """Broadcasting gen3 per-hit damage before the 85-100 roll (``gen3_damage_rolls`` semantics).

    Returns dict(base (int32, 0 when immune), immune, eff_e (summed log2 effectiveness), stab, computed).
    ``drop_steps`` applies the move's own self-drop that many times (the boost a repeated use sees). ``crit`` and
    ``drop_steps`` are Python values or arrays broadcasting with the pair shape (variants on a trailing axis).
    """
    static_crit = isinstance(crit, bool)
    phys = mv['phys']; mtype = mv['type']; special = mv['special']
    hp = att['hp']; max_hp = o.maximum(att['max_hp'], 1)
    ratio = o.maximum(_fdiv(48 * hp, max_hp), 1)
    flail_bp = o.where(ratio < 2, 200, o.where(ratio < 5, 150, o.where(ratio < 10, 100, o.where(
        ratio < 17, 80, o.where(ratio < 33, 40, 20 + 0 * ratio)))))
    bp = o.where(special == 2, flail_bp, mv['bp'])
    computed = mv['computed'] & (bp > 0)
    a_ab = att['ability']; d_ab = dfn['ability']
    suppressed = _is(a_ab, SUPPRESSORS) | _is(d_ab, SUPPRESSORS)
    a_status = att['status']
    # BasePower event (gen4 handlers inherited by gen3): Solar Beam weather, Facade, pinch abilities, Thick Fat
    m = 0 * bp + 4096
    m = _chain(o, m, (special == 3) & _is(weather, (WX['raindance'], WX['sandstorm'])) & ~suppressed, Q_HALF)
    m = _chain(o, m, (special == 4) & _is(a_status, (ST['par'], ST['brn'], ST['psn'], ST['tox'])), Q_2)
    pinch_type = 0 * a_ab - 1
    for name, tname in PINCH_TYPES.items():
        pinch_type = o.where(a_ab == AB[name], TY[tname], pinch_type)
    m = _chain(o, m, (pinch_type >= 0) & (mtype == pinch_type) & (3 * hp <= max_hp), Q_1_5)
    m = _chain(o, m, (d_ab == AB['thickfat']) & _is(mtype, (TY['fire'], TY['ice'])), Q_HALF)
    bp = o.maximum(_modify(bp, m), 1)
    # attack and defense stats
    a_stat = o.where(phys, att['atk'], att['spa'])
    d_stat = o.where(phys, dfn['def'], dfn['spd'])
    a_boost = o.where(phys, att['b_atk'], att['b_spa'])
    if not (isinstance(drop_steps, int) and drop_steps == 0):
        own_stat = o.where(phys, mv['drop_stat'] == 1, mv['drop_stat'] == 2)
        a_boost = o.where(own_stat, o.maximum(a_boost - drop_steps * mv['drop'], -6), a_boost)
    d_boost = o.where(phys, dfn['b_def'], dfn['b_spd'])
    if static_crit and crit:
        a_boost = o.maximum(a_boost, 0)
        d_boost = o.minimum(d_boost, 0)
    elif not static_crit:
        a_boost = o.where(crit, o.maximum(a_boost, 0), a_boost)
        d_boost = o.where(crit, o.minimum(d_boost, 0), d_boost)
    attack = _boosted(o, a_stat, a_boost)
    attack = o.where((a_ab == AB['hustle']) & phys, _modify(attack, Q_1_5), attack)
    m = 0 * attack + 4096
    m = _chain(o, m, (a_ab == AB['guts']) & (a_status >= 1) & phys, Q_1_5)
    m = _chain(o, m, _is(a_ab, (AB['hugepower'], AB['purepower'])) & phys, Q_2)
    plusminus = ((a_ab == AB['plus']) & (d_ab == AB['minus'])) | ((a_ab == AB['minus']) & (d_ab == AB['plus']))
    m = _chain(o, m, plusminus & ~phys, Q_1_5)
    item = att['item']
    m = _chain(o, m, (item == IT['thickclub']) & phys & (att['sp_special'] == 1), Q_2)
    m = _chain(o, m, (item == IT['lightball']) & ~phys & (att['sp_special'] == 2), Q_2)
    m = _chain(o, m, (item == IT['souldew']) & ~phys & (att['sp_special'] == 3), Q_1_5)
    m = _chain(o, m, (item == IT['typeboost']) & (att['it_type'] == mtype), Q_1_1)
    m = _chain(o, m, (item == IT['choiceband']) & phys, Q_1_5)
    m = _chain(o, m, (item == IT['seaincense']) & ~phys & (mtype == TY['water']), Q_1_05)  # extension
    m = _chain(o, m, (item == IT['deepseatooth']) & ~phys & (att['sp_special'] == 5), Q_2)  # extension
    attack = _modify(attack, m)
    defense = _boosted(o, d_stat, d_boost)
    m = 0 * defense + 4096
    m = _chain(o, m, (d_ab == AB['marvelscale']) & (dfn['status'] >= 1) & phys, Q_1_5)
    m = _chain(o, m, (dfn['item'] == IT['souldew']) & ~phys & (dfn['sp_special'] == 3), Q_1_5)
    m = _chain(o, m, (dfn['item'] == IT['deepseascale']) & ~phys & (dfn['sp_special'] == 5), Q_2)  # extension
    defense = _modify(defense, m)
    defense = o.where((special == 5) & phys, o.maximum(_fdiv(defense, 2), 1), defense)
    defense = o.maximum(defense, 1)
    base = _fdiv(_fdiv((_fdiv(2 * att['level'], 5) + 2) * bp * attack, defense), 50)
    # data/mods/gen3/scripts.ts modifyDamage, in order
    base = o.where(phys & (a_status == ST['brn']) & (a_ab != AB['guts']), _modify(base, Q_HALF), base)
    base = o.where(att['flashfire'] & (mtype == TY['fire']), _modify(base, Q_1_5), base)
    sun = (weather == WX['sunnyday']) & ~suppressed
    rain = (weather == WX['raindance']) & ~suppressed
    up = (sun & (mtype == TY['fire'])) | (rain & (mtype == TY['water']))
    down = (sun & (mtype == TY['water'])) | (rain & (mtype == TY['fire']))
    base = o.where(up, _modify(base, Q_1_5), o.where(down, _modify(base, Q_HALF), base))
    base = o.where(phys & (base == 0), 1, base)
    base = base + 2
    if static_crit and crit:
        base = _modify(base, Q_2)
    elif not static_crit:
        base = o.where(crit, _modify(base, Q_2), base)
    stab = (mtype == att['t1']) | (mtype == att['t2'])
    base = o.where(stab, _modify(base, Q_1_5), base)
    safe_t = o.clip(mtype, 0, 16)
    d1, d2 = dfn['d1'], dfn['d2']
    i1 = safe_t * 17 + o.clip(d1, 0, 16)
    i2 = safe_t * 17 + o.clip(d2, 0, 16)
    e = o.where(d1 >= 0, o.take(T['eff_e'], i1), 0) + o.where(d2 >= 0, o.take(T['eff_e'], i2), 0)
    zero = ((d1 >= 0) & o.take(T['eff_zero'], i1)) | ((d2 >= 0) & o.take(T['eff_zero'], i2))
    imm_type = 0 * d_ab - 1
    for name, tname in IMMUNE_ABILITY_TYPE.items():
        imm_type = o.where(d_ab == AB[name], TY[tname], imm_type)
    ability_immune = (imm_type == mtype) | ((d_ab == AB['wonderguard']) & (e < 1))
    # Damp (either side) stops Explosion and Self-Destruct  # extension
    ability_immune = ability_immune | ((special == 5) & ((d_ab == AB['damp']) | (a_ab == AB['damp'])))  # extension
    immune = zero | ability_immune
    base = o.where(e >= 2, base * 4, o.where(e == 1, base * 2, base))
    base = o.where(e <= -2, _fdiv(_fdiv(base, 2), 2), o.where(e == -1, _fdiv(base, 2), base))
    # a hit that lands deals at least 1 (data/mods/gen3/scripts.ts modifyDamage, after the roll: `if
    # (!Math.floor(baseDamage)) return 1`), so a base resisted down to 0 rolls as 1; 0 marks only an immune or
    # uncomputed hit
    base = o.where(immune | ~computed, 0, o.maximum(base, 1))
    return dict(base=base, immune=immune & computed, eff_e=e, zero=zero, ability_immune=ability_immune, stab=stab,
                computed=computed)


def crit_chance(o, mv, att, dfn):
    """1 / critMult[stage]; stage 1 + high-crit move + 2 for Farfetch'd's Stick; 0 against Battle/Shell Armor."""
    stage = 1 + o.where(mv['high_crit'], 1, 0) + 2 * o.where((att['sp_special'] == 4) & (att['item'] == IT['stick']),
                                                           1, 0)
    stage = stage + 2 * o.where((att['sp_special'] == 6) & (att['item'] == IT['luckypunch']), 1, 0)  # extension
    stage = stage + o.where(att['item'] == IT['scopelens'], 1, 0)  # extension
    stage = o.minimum(stage, 5)
    p = 0.0 * o.f32(stage)
    for r in range(1, 6):
        p = o.where(stage == r, CRIT_PROBABILITY_F32[r], p)
    return o.where(_is(dfn['ability'], (AB['battlearmor'], AB['shellarmor'])), 0.0, p)
