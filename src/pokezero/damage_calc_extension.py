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

Move registry (MOVE_REGISTRY_PATH, built by ``build_move_registry``): every field of every Gen 3 move in the pinned
simulator's dex, each classified as modelled (naming the code that models it), not modelled (naming the channels it
makes NOT_COMPUTED), or without effect on the calculator's channels. An unclassified field fails the build.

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
# The move registry: every field of every Gen 3 move in the pinned simulator's dex, classified mechanically.
#
# The calculator's half of the proven-mechanics registry. MOVE_REGISTRY_PATH is the committed output of
# build_move_registry(move_census(showdown_root)); tests rebuild it from the pinned simulator and require equality, so a
# dex field this classifier has never seen (or a known field with an unseen value, or a callback on a move it was not
# classified for) raises and fails the build. An extension move row's record comes from this file only.
#
# Channels of a damaging move's row:
#   damage  every damage column of the row (mv_computed): damage rolls, accuracy, critical hits, hit count, first-use
#           KO, Substitute, and v5's recoil and self-KO columns of the cell;
#   ko_n    KO within two and three uses (mv_ko_n);
#   recoil  v5's recoil column (mv_recoil_num / mv_recoil_den, written by build_v5_tables);
#   self_ko v5's self-KO column (damage_calc special code 5).
# A field the calculator does not model makes the channels it affects NOT_COMPUTED. recoil and self_ko have no flag of
# their own, so a field that would leave either wrong takes the whole row (damage) down.

MOVE_REGISTRY_PATH = Path(__file__).resolve().parent / 'data' / 'gen3_move_mechanics.json'
MOVE_REGISTRY_SCHEMA = 'pokezero.calc_move_registry.v1'
CHANNELS = ('damage', 'ko_n', 'recoil', 'self_ko')

_MOVE_CENSUS_SCRIPT = r"""
const root = process.argv[1];
const {Moves} = require(root + '/dist/data/moves.js');
const {Dex} = require(root + '/dist/sim');
const gen3 = Dex.forGen(3);
const set = v => v !== undefined && v !== null && v !== false && v !== '';
const val = v => typeof v === 'function' ? 'function' : (v && typeof v === 'object' && !Array.isArray(v) ? 'object' : v);
const out = {};
for (const key of Object.keys(Moves).sort()) {
  const m = gen3.moves.get(key);
  if (!m || !m.exists || m.isNonstandard || m.num < 1 || m.num > 354) continue;
  const atoms = {};
  const flat = (prefix, obj) => {
    for (const f of Object.keys(obj)) {
      const v = obj[f];
      if (!set(v)) continue;
      if (f === 'boosts' && v && typeof v === 'object') { for (const b of Object.keys(v)) atoms[prefix + 'boosts.' + b] = v[b]; }
      else if (f === 'self' && v && typeof v === 'object') flat(prefix + 'self.', v);
      else atoms[prefix + f] = Array.isArray(v) ? v : val(v);
    }
  };
  for (const k of Object.keys(m)) {
    const v = m[k];
    if (!set(v) || k === 'secondary') continue;   // 'secondary' is secondaries[0]
    if (k === 'flags') { for (const f of Object.keys(v)) if (set(v[f])) atoms['flags.' + f] = v[f]; continue; }
    if (k === 'self') { flat('self.', v); continue; }
    if (k === 'boosts') { flat('', {boosts: v}); continue; }
    if (k === 'secondaries') { atoms['secondaries.count'] = v.length; for (const s of v) flat('secondary.', s); continue; }
    atoms[k] = Array.isArray(v) ? v : val(v);
  }
  out[key] = atoms;
}
console.log(JSON.stringify(out));
"""


def move_census(showdown_root):
    """{move key: {field: value}} of every Gen 3 move (dex numbers 1-354, typed Hidden Powers under their own keys) in
    the simulator's Gen 3 dex: every own field that is set, nested ones dotted (flags.*, self.*, secondary.*, boosts.*),
    callbacks as 'function' and other objects as 'object'."""
    from .node_json import run_node_json
    return run_node_json(_MOVE_CENSUS_SCRIPT, str(showdown_root), what='Gen 3 move census')


def _rule(verdict, text, *not_computed):
    return types.MappingProxyType(dict(verdict=verdict, text=text, not_computed=tuple(not_computed)))


def _modelled(path, *not_computed):
    return _rule('modelled' if not not_computed else 'partly modelled', path, *not_computed)


def _not_modelled(reason, *not_computed):
    return _rule('not modelled', reason, *not_computed)


def _no_effect(reason):
    return _rule('no effect', reason)


_FIXED = 'damage_calc.move_record'
_SINGLE = 'a single battle has one target and no spread modifier (damage_calc.damage)'
_NO_DAMAGE_STATUS = 'only on status moves here (a status move has no damage channel)'
_TEXT = 'name, number or text'
_TARGET_STATE = "the target's own state or choice, which no channel models for any move"
_CHARGE = 'two-turn move: the charge turn passes end-of-turn effects first and the user is semi-invulnerable'
_RESIDUAL = "adds the target's residual damage between uses"
_DROP = "changes the next use's damage (a stat stage)"

# Fields whose rule does not depend on the value or the move.
FIELD_RULES = {
    **{k: _no_effect(_TEXT) for k in ('name', 'id', 'fullname', 'effectType', 'exists', 'num', 'gen', 'desc',
                                      'shortDesc', 'contestType', 'realMove')},
    'maxMove': _no_effect('later generations only'), 'zMove': _no_effect('later generations only'),
    'baseMoveType': _no_effect('equals type in Gen 3; type is read'),
    'pp': _no_effect('PP (v5 reads max PP from the dex)'), 'noPPBoosts': _no_effect('PP'),
    'priority': _no_effect('turn order (v5 reads priority from the dex)'),
    'type': _modelled('mv_type (' + _FIXED + ')'),
    'basePower': _modelled('mv_bp (' + _FIXED + ')'),
    'accuracy': _modelled('mv_acc: the number, or 101 (never misses) for true (damage_calc.hit_chance)'),
    'secondaries.count': _no_effect('the number of secondary effects; each one is classified'),
    'secondary.chance': _no_effect("the chance of the secondary effect; the effect is classified"),
    'recoil': _modelled('v5 recoil column: floor(damage x num / den), at least 1 (v5_calc.cell_block; '
                        'data/mods/gen3/scripts.ts calcRecoilDamage), written by build_v5_tables'),
    'drain': _not_modelled("the user's heal: no damage or KO channel depends on it; v5's heal_frac descriptor "
                           'reads 0 for it, as for the pool\'s drain moves'),
    'hasCrashDamage': _not_modelled('crash damage to the user on a miss: no channel', 'damage'),
    'struggleRecoil': _not_modelled('Struggle recoil: no channel', 'damage'),
    'ohko': _not_modelled('one-hit KO', 'damage'),
    'multiaccuracy': _not_modelled('each hit rolls accuracy', 'damage'),
    'damageCallback': _not_modelled('damage from a callback', 'damage'),
    'beforeMoveCallback': _not_modelled('Bide', 'damage'),
    'onDamage': _not_modelled('cannot knock out (False Swipe)', 'damage'),
    'onDamagePriority': _not_modelled('cannot knock out (False Swipe)', 'damage'),
    'onUseMoveMessage': _not_modelled('random power (Magnitude)', 'damage'),
    'ignoreImmunity': _not_modelled('ignores type immunity', 'damage'),
    'sleepUsable': _not_modelled('usable only while asleep', 'damage'),
    'flags.charge': _not_modelled(_CHARGE, 'damage'),
    'flags.recharge': _modelled('special code 6, two end-of-turn phases between uses (damage_calc.phases)'),
    'flags.futuremove': _not_modelled('delayed hit', 'damage'),
    'flags.sound': _not_modelled('blocked by Soundproof, which the calculator does not model', 'damage'),
    'flags.minimize': _not_modelled('power doubled against a minimized target, which no channel reads', 'damage'),
    'flags.contact': _no_effect('contact triggers abilities and items; those are classified as abilities and items'),
    'flags.defrost': _no_effect('thaws the user'),
    **{'flags.' + f: _no_effect('no Gen 3 ability, item or rule reads it in a single battle')
       for f in ('allyanim', 'bite', 'bullet', 'dance', 'distance', 'gravity', 'noparentalbond', 'nonsky', 'pulse',
                 'punch', 'slicing', 'wind')},
    **{'flags.' + f: _no_effect('which moves may call or copy it')
       for f in ('failcopycat', 'failencore', 'failinstruct', 'failmefirst', 'failmimic', 'metronome', 'mirror',
                 'noassist', 'nosketch', 'nosleeptalk')},
    'flags.protect': _no_effect(_TARGET_STATE),
    **{'secondary.boosts.' + s: _no_effect("the target's stat that no damage of this move reads")
       for s in ('atk', 'spa', 'spe', 'accuracy')},
    **{'secondary.boosts.' + s: _not_modelled(_DROP + ' of the target', 'ko_n') for s in ('def', 'spd')},
    **{'secondary.self.boosts.' + s: _no_effect("the user's stat that no damage of this move reads")
       for s in ('def', 'spd', 'spe')},
    **{'secondary.self.boosts.' + s: _not_modelled(_DROP + ' of the user', 'ko_n') for s in ('atk', 'spa')},
    **{'self.boosts.' + s: _no_effect("the user's stat that no damage of this move reads") for s in ('def', 'spd', 'spe')},
}
# Fields whose rule depends on the value (json.dumps of the value).
FIELD_VALUE_RULES = {
    'category': {'"Physical"': _modelled('mv_phys (the Gen 3 category, by type)'),
                 '"Special"': _modelled('mv_phys (the Gen 3 category, by type)'),
                 '"Status"': _not_modelled('a status move: no damage channel', 'damage')},
    'critRatio': {'1': _modelled('mv_high_crit False (damage_calc.crit_chance)'),
                  '2': _modelled('mv_high_crit True: one critical-hit stage (damage_calc.crit_chance)')},
    'target': {**{json.dumps(t): _modelled(_SINGLE) for t in ('normal', 'any', 'randomNormal', 'allAdjacentFoes',
                                                                'allAdjacent')},
               '"scripted"': _not_modelled('the target is the last attacker', 'damage'),
               '"self"': _not_modelled('targets the user', 'damage')},
    'multihit': {'2': _modelled('mv_hits 2 (damage_calc.single_ko1, v5_calc._expect); KO within n uses '
                                'enumerates single hits', 'ko_n'),
                 '3': _not_modelled('three hits with rising power', 'damage'),
                 '[2, 5]': _not_modelled('two to five hits', 'damage')},
    'damage': {'"level"': _not_modelled("the user's level (v5_calc.FIXED_LEVEL models it by name in v5 tables, not "
                                        'on v1 rows)', 'damage'),
               '40': _not_modelled('fixed damage', 'damage'), '20': _not_modelled('fixed damage', 'damage')},
    'selfdestruct': {'"always"': _modelled('special code 5: self_ko and the halved Defense (damage_calc.damage, '
                                           'v5_calc.cell_block); KO within n uses is undefined', 'ko_n')},
    'volatileStatus': {'"partiallytrapped"': _not_modelled('partial trapping: ' + _RESIDUAL, 'ko_n'),
                       '"bide"': _not_modelled('Bide', 'damage')},
    'self.volatileStatus': {'"mustrecharge"': _modelled('special code 6 (as flags.recharge)'),
                            '"lockedmove"': _not_modelled('locked for 2-3 uses, then the user is confused', 'ko_n'),
                            '"rage"': _not_modelled("raises the user's Attack when hit", 'ko_n'),
                            '"uproar"': _not_modelled('Uproar', 'damage')},
    'secondary.status': {'"brn"': _not_modelled('may burn: ' + _RESIDUAL, 'ko_n'),
                         '"psn"': _not_modelled('may poison: ' + _RESIDUAL, 'ko_n'),
                         '"tox"': _not_modelled('may badly poison: ' + _RESIDUAL, 'ko_n'),
                         '"par"': _no_effect("paralysis changes the target's actions, not its HP"),
                         '"frz"': _no_effect("freezing changes the target's actions, not its HP")},
    'secondary.volatileStatus': {'"flinch"': _no_effect("flinching changes the target's action, not its HP"),
                                 '"confusion"': _not_modelled('the confused target may hurt itself between uses',
                                                              'ko_n')},
    'self.boosts.atk': {'-1': _modelled('drop_stat 1, drop 1 (damage_calc.damage drop_steps)')},
    'self.boosts.spa': {'-2': _modelled('drop_stat 2, drop 2 (damage_calc.damage drop_steps)')},
}
# Fields whose rule depends on the move (callbacks and per-move objects): (field, move key) -> rule.
_PLAIN_CODE = 'damage_calc.SPECIAL_MOVES'
FIELD_MOVE_RULES = {
    'basePowerCallback': {'return': _modelled(_PLAIN_CODE + ' 1: power 102 (the pool\'s happiness)'),
                          'flail': _modelled(_PLAIN_CODE + ' 2: power from the HP table'),
                          'reversal': _modelled(_PLAIN_CODE + ' 2: power from the HP table'),
                          'pursuit': _modelled('v5 pursuit_switch_frac (power doubled onto a switching target)'),
                          'hiddenpower': _not_modelled('the generic row; typed Hidden Power rows carry the damage',
                                                       'damage'),
                          **{m: _not_modelled('variable power', 'damage')
                             for m in ('beatup', 'eruption', 'frustration', 'furycutter', 'iceball', 'lowkick',
                                       'revenge', 'rollout', 'smellingsalts', 'spitup', 'triplekick', 'waterspout')}},
    'onBasePower': {'facade': _modelled(_PLAIN_CODE + ' 4: power doubled by the user\'s status'),
                    'solarbeam': _modelled(_PLAIN_CODE + ' 3: power halved in rain and sand')},
    'onModifyType': {'hiddenpower': _not_modelled('the generic row (as basePowerCallback)', 'damage'),
                     'weatherball': _not_modelled('type and power from the weather', 'damage')},
    'onModifyMove': {'thunder': _modelled(_PLAIN_CODE + ' 8: accuracy in rain (damage_calc.hit_chance)'),
                     'pursuit': _modelled('v5 pursuit_switch_frac'),
                     'hiddenpower': _not_modelled('the generic row', 'damage'),
                     'secretpower': _no_effect('sets its secondary effect (paralysis), classified as par'),
                     **{m: _not_modelled('changes the move when used', 'damage')
                        for m in ('beatup', 'iceball', 'magnitude', 'present', 'rollout', 'struggle', 'weatherball')}},
    'onTryMove': {'solarbeam': _modelled(_PLAIN_CODE + ' 3: no charge turn in sun, else two phases (damage_calc.phases)'),
                  **{m: _not_modelled(_CHARGE, 'damage')
                     for m in ('bounce', 'dig', 'dive', 'fly', 'razorwind', 'skullbash', 'skyattack')}},
    'flags.charge': {'solarbeam': _modelled(_PLAIN_CODE + ' 3 (as onTryMove)')},
    'onTry': {m: _not_modelled('the move can fail', 'damage')
              for m in ('counter', 'doomdesire', 'endeavor', 'fakeout', 'focuspunch', 'futuresight', 'mirrorcoat',
                        'snore', 'spitup')},
    'onTryHit': {'brickbreak': _no_effect('removes screens, which the calculator models for no move'),
                 'uproar': _not_modelled('Uproar', 'damage')},
    'onTryImmunity': {'dreameater': _not_modelled('hits only a sleeping target', 'damage'),
                      'endeavor': _not_modelled('Endeavor', 'damage')},
    'onHit': {'payday': _no_effect('scatters coins'),
              'furycutter': _not_modelled('power rises with each use', 'damage'),
              'smellingsalts': _not_modelled('power doubled against a paralysed target', 'damage')},
    'onAfterHit': {'knockoff': _modelled(_PLAIN_CODE + ' 7: removes the item between uses (damage_calc.ko_probabilities)'),
                   'covet': _not_modelled("takes the target's item: " + _RESIDUAL + ' (Leftovers)', 'ko_n'),
                   'thief': _not_modelled("takes the target's item: " + _RESIDUAL + ' (Leftovers)', 'ko_n'),
                   'rapidspin': _no_effect("clears the user's side")},
    'onAfterSubDamage': {'rapidspin': _no_effect("clears the user's side")},
    'self.onHit': {'rapidspin': _no_effect("clears the user's side")},
    'onAfterMove': {m: _not_modelled('variable power', 'damage') for m in ('iceball', 'rollout', 'spitup')},
    'onMoveFail': {m: _not_modelled('crash damage on a miss', 'damage') for m in ('highjumpkick', 'jumpkick')},
    'beforeTurnCallback': {'pursuit': _modelled('v5 pursuit_switch_frac'),
                           **{m: _not_modelled('the move depends on the turn', 'damage')
                              for m in ('counter', 'focuspunch', 'mirrorcoat')}},
    'condition': {'pursuit': _modelled('v5 pursuit_switch_frac'),
                  'rage': _not_modelled("raises the user's Attack when hit", 'ko_n'),
                  **{m: _not_modelled('a volatile condition this move sets up', 'damage')
                     for m in ('beatup', 'bide', 'bounce', 'counter', 'dig', 'dive', 'fly', 'focuspunch', 'furycutter',
                               'iceball', 'mirrorcoat', 'rollout', 'uproar')}},
    'secondary.onHit': {'triattack': _not_modelled('may burn: ' + _RESIDUAL, 'ko_n')},
}
# Fields seen only on status moves; one on a damaging move is a field this classifier has not seen there.
STATUS_ONLY_FIELDS = frozenset({
    'boosts.accuracy', 'boosts.atk', 'boosts.def', 'boosts.evasion', 'boosts.spa', 'boosts.spd', 'boosts.spe',
    'callsMove', 'flags.bypasssub', 'flags.heal', 'flags.mustpressure', 'flags.powder', 'flags.reflectable',
    'flags.snatch', 'forceSwitch', 'heal', 'nonGhostTarget', 'onHitField', 'onPrepareHit', 'selfSwitch',
    'sideCondition', 'slotCondition', 'stallingMove', 'status', 'weather'})


FIELD_RULES = types.MappingProxyType(FIELD_RULES)
FIELD_VALUE_RULES = types.MappingProxyType({k: types.MappingProxyType(v) for k, v in FIELD_VALUE_RULES.items()})
FIELD_MOVE_RULES = types.MappingProxyType({k: types.MappingProxyType(v) for k, v in FIELD_MOVE_RULES.items()})


def _freeze(value):
    """A read-only copy of a JSON document: mappings as mapping proxies, lists as tuples."""
    if isinstance(value, dict):
        return types.MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def classify_field(move, field, value, *, status=False):
    """The rule of one dex field of one move. Raises ValueError for a field, value or (field, move) pair this
    classifier has not seen."""
    if status:   # a status move has no damage channel; its fields must still be known
        if field in FIELD_RULES or field in FIELD_VALUE_RULES or field in FIELD_MOVE_RULES or field in STATUS_ONLY_FIELDS:
            return _NO_DAMAGE_RULE
        raise ValueError(f'unclassified dex field {field!r} on status move {move!r}')
    if field in FIELD_MOVE_RULES:
        rules = FIELD_MOVE_RULES[field]
        if move in rules:
            return rules[move]
        if field not in FIELD_RULES:
            raise ValueError(f'unclassified dex field {field!r} on damaging move {move!r}')
    if field in FIELD_VALUE_RULES:
        key = json.dumps(value)
        if key not in FIELD_VALUE_RULES[field]:
            raise ValueError(f'unclassified value {key} of dex field {field!r} on move {move!r}')
        return FIELD_VALUE_RULES[field][key]
    if field in FIELD_RULES:
        return FIELD_RULES[field]
    raise ValueError(f'unclassified dex field {field!r} on damaging move {move!r}')


_NO_DAMAGE_RULE = _no_effect(_NO_DAMAGE_STATUS)


def classify_move(move, fields):
    """(channels, record or None, {field: rule}) of one move's census fields."""
    status = fields.get('category') == 'Status'
    rules = {field: classify_field(move, field, value, status=status) for field, value in sorted(fields.items())}
    off = {c for field in fields for c in classify_field(move, field, fields[field], status=status)['not_computed']}
    if status:
        off.add('damage')
    if not status:
        bp, special = fields.get('basePower', 0), dc.SPECIAL_MOVES.get(move, 0)
        if bp <= 0 and special not in (1, 2):
            off.add('damage')        # power from a callback or fixed damage: classified above, never computed
        if normalize_id(fields.get('type')) not in dc.TY:
            raise ValueError(f'unknown type {fields.get("type")!r} of move {move!r}')
        drops = [(s, v) for s, v in ((1, fields.get('self.boosts.atk', 0)), (2, fields.get('self.boosts.spa', 0))) if v]
        if len(drops) > 1:
            raise ValueError(f'two self-drops on one move {move!r}')
        if fields.get('flags.recharge') and special not in (0, 6):
            raise ValueError(f'a recharge move {move!r} with another special code')
        if fields.get('selfdestruct') and special != 5:
            off.add('damage')        # self-KO is modelled only with the halved Defense of code 5
    channels = {c: 'NOT_COMPUTED' if 'damage' in off or c in off else 'computed' for c in CHANNELS}
    if status or 'damage' in off:
        return channels, None, rules
    special = dc.SPECIAL_MOVES.get(move, 0) or (6 if fields.get('flags.recharge') else 0)
    drop_stat, drop = next(((s, -v) for s, v in drops), (0, 0))
    recoil = fields.get('recoil') or [0, 0]
    record = dict(bp=dc.RETURN_BASE_POWER if special == 1 else int(fields['basePower']),
                  type=dc.TY[normalize_id(fields['type'])], phys=fields['category'] == 'Physical', special=special,
                  hits=2 if fields.get('multihit') == 2 else 1,
                  acc=101 if fields['accuracy'] is True else int(fields['accuracy']),
                  high_crit=fields['critRatio'] == 2, ko_n=channels['ko_n'] == 'computed', drop_stat=drop_stat,
                  drop=drop, recoil_num=int(recoil[0]), recoil_den=int(recoil[1]))
    return channels, record, rules


def build_move_registry(census):
    """The registry document (MOVE_REGISTRY_PATH's content) from move_census's output."""
    moves, seen = {}, {}
    for move in sorted(census):
        fields = census[move]
        channels, record, rules = classify_move(move, fields)
        for field, rule in rules.items():
            if fields.get('category') != 'Status':
                seen.setdefault(field, set()).add(move)
        read = {f: fields[f] for f in sorted(fields) if rules[f]['verdict'] != 'no effect'}
        moves[move] = dict(category=fields['category'], type=fields['type'], basePower=fields['basePower'],
                           accuracy=fields['accuracy'], fields=read,
                           not_modelled=sorted(f for f, r in rules.items() if r['verdict'] != 'modelled'
                                               and r['verdict'] != 'no effect'),
                           channels=channels, record=record)
    rule_doc = lambda r: dict(verdict=r['verdict'], text=r['text'], not_computed=list(r['not_computed']))
    fields_doc = {}
    for field in sorted(set(FIELD_RULES) | set(FIELD_VALUE_RULES) | set(FIELD_MOVE_RULES) | STATUS_ONLY_FIELDS):
        entry = dict(damaging_moves=len(seen.get(field, ())),
                     status_moves=sum(1 for f in census.values() if f.get('category') == 'Status' and field in f))
        if field in FIELD_RULES:
            entry['rule'] = rule_doc(FIELD_RULES[field])
        if field in FIELD_VALUE_RULES:
            entry['by_value'] = {k: rule_doc(r) for k, r in FIELD_VALUE_RULES[field].items()}
        if field in FIELD_MOVE_RULES:
            entry['by_move'] = {k: rule_doc(r) for k, r in sorted(FIELD_MOVE_RULES[field].items())}
        if field in STATUS_ONLY_FIELDS and not (set(entry) & {'rule', 'by_value', 'by_move'}):
            entry['rule'] = rule_doc(_NO_DAMAGE_RULE)
        fields_doc[field] = entry
    damaging = [m for m in moves.values() if m['category'] != 'Status']
    summary = dict(keys=len(moves), damaging_keys=len(damaging),
                   not_computed={c: sum(1 for m in damaging if m['channels'][c] == 'NOT_COMPUTED') for c in CHANNELS})
    return dict(schema=MOVE_REGISTRY_SCHEMA, channels=dict(
        damage='every damage column of the row (mv_computed)', ko_n='KO within two and three uses (mv_ko_n)',
        recoil="v5's recoil column (mv_recoil_num, mv_recoil_den)", self_ko="v5's self-KO column (special code 5)"),
        summary=summary, fields=fields_doc, moves=moves)


def registry_text(document):
    return json.dumps(document, indent=1, sort_keys=True) + '\n'


def write_move_registry(showdown_root, path=MOVE_REGISTRY_PATH):
    """Rebuild the registry file from a Showdown checkout (the pinned one): the only way it is written."""
    Path(path).write_text(registry_text(build_move_registry(move_census(showdown_root))), encoding='utf-8')


_REGISTRY = []


def move_registry():
    """The committed registry document (read once, read-only). Missing or of another schema: refused."""
    if not _REGISTRY:
        document = json.loads(MOVE_REGISTRY_PATH.read_text(encoding='utf-8'))
        if document.get('schema') != MOVE_REGISTRY_SCHEMA:
            raise ValueError(f'{MOVE_REGISTRY_PATH.name} is not a {MOVE_REGISTRY_SCHEMA} document')
        _REGISTRY.append(_freeze(document))
    return _REGISTRY[0]


def _check_against_dex(move_id, entry, info):
    """The registry entry was classified from the same dex the tables read: refuse a drift."""
    accuracy = 100 if entry['accuracy'] is True else entry['accuracy']
    dex_view = (int(info.base_power), float(info.accuracy), normalize_id(info.type), info.gen3_category,
                bool(info.recoil), bool(info.drain), bool(info.selfdestruct))
    fields = entry['fields']
    registry_view = (int(entry['basePower']), float(accuracy), normalize_id(entry['type']), entry['category'],
                     'recoil' in fields or 'hasCrashDamage' in fields, 'drain' in fields, 'selfdestruct' in fields)
    if dex_view != registry_view:
        raise ValueError(f'the move registry does not match the dex for {move_id!r}: {registry_view} != {dex_view}')


def computable(move_id, dex):
    """Whether an extension move row of this move id is computed (v1 tables): see move_record."""
    return move_record(move_id, dex) is not None


def move_record(move_id, dex, *, v5=False):
    """An extension move row's table entry, from the move registry (None if not computed). A move the registry does
    not hold is not computed. ``v5``: the entry v5 tables take, with the recoil fields; without it (v1 tables) a move
    with recoil is not computed, so v5 tables derived from v1 tables by the plain builder (which knows only the pool's
    recoil moves) fail closed."""
    entry = move_registry()['moves'].get(move_id)
    info = dex.move_info(move_id)
    if entry is None or info is None:
        return None
    _check_against_dex(move_id, entry, info)
    record = entry['record']
    if record is None or (record['recoil_num'] and not v5):
        return None
    plain = dc.move_record(move_id, dex)
    if plain is None or any(plain[k] != record[k] for k in ('bp', 'type', 'phys')):
        raise ValueError(f'the move registry and damage_calc.move_record disagree on {move_id!r}')
    out = {k: record[k] for k in _RECORD_DEFAULTS}
    if v5:
        out.update(recoil_num=record['recoil_num'], recoil_den=record['recoil_den'])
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
    """(base tokens, extension tokens, spare rows, size) of a genuine CategoryVocabulary or ExtendedCategoryVocabulary,
    checked against the vocabulary's own row arithmetic. Anything else is refused: the extension boundary is read from
    the vocabulary, never passed alongside it."""
    from .category_vocab import CategoryVocabulary, ExtendedCategoryVocabulary
    if type(vocabulary) not in (CategoryVocabulary, ExtendedCategoryVocabulary):
        raise TypeError('a CategoryVocabulary or ExtendedCategoryVocabulary is required, not '
                        f'{type(vocabulary).__name__}')
    tokens, spare = tuple(vocabulary.tokens), int(vocabulary.oov_buckets)
    extension = tuple(vocabulary.extension) if type(vocabulary) is ExtendedCategoryVocabulary else ()
    if spare < 1 or vocabulary.size != 1 + len(tokens) + spare + len(extension):
        raise ValueError('the vocabulary\'s size is not its rows: padding, base tokens, spare rows and extension')
    if extension:   # the vocabulary's own index must place the extension where the arithmetic does
        from . import vocab_extension_inspection as inspection
        first = first_extension_row(tokens, spare)
        if inspection.rows(vocabulary, (extension[0], extension[-1])) != (first, first + len(extension) - 1):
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
    """The move id of an extension row's token, or None (not a move row; 'move:hiddenpower' keeps the plain row)."""
    kind, _, name = t.partition(':')
    if kind == 'move' and normalize_id(name) != 'hiddenpower':
        return normalize_id(name)
    if t.startswith('belief:possible_move:'):
        return normalize_id(t[len('belief:possible_move:'):])
    return None


def build_v5_tables(tokens, dex, *, rows=None, extension=(), oov_buckets=16):
    """(tables, meta): build_tables plus v5's tables (``v5_calc.extend_tables``, unchanged, over the same rows), then on
    extension rows only the v5 entry of a move with recoil (computed, with the registry's recoil; build_tables leaves
    such a row uncomputed, see move_record)."""
    from . import v5_calc as v5
    tables, meta = build_tables(tokens, dex, rows=rows, extension=extension, oov_buckets=oov_buckets)
    tables = v5.extend_tables(tables, meta['text'], dex)
    for row in range(meta.get('first_extension_row', len(meta['text'])), len(meta['text'])):
        key = _move_key(meta['text'][row])
        record = None if key is None else move_record(key, dex, v5=True)
        if record is not None and record['recoil_num']:
            tables['mv_computed'][row] = True
            for field, value in record.items():
                tables['mv_' + field][row] = value
    return tables, meta


def build_vocabulary_v5_tables(vocabulary, dex, *, rows=None):
    """build_v5_tables for a CategoryVocabulary, plain or extended; ``rows`` defaults to its size."""
    tokens, extension, spare, size = _vocabulary_parts(vocabulary)
    return build_v5_tables(tokens, dex, rows=size if rows is None else rows, extension=extension, oov_buckets=spare)


def build_class_tables(k1, vocabulary, dex, *, mv_key):
    """``v5_calc_classes.build`` for a vocabulary (plain or extended; the extension boundary is the vocabulary's own,
    see _vocabulary_parts). An extension row never replaces the species or move entry of an earlier row: it is left
    out of the class build (its move key, which ``v5_calc.extend_tables`` shares across a move's rows, is the earlier
    row's). A plain vocabulary: ``v5_calc_classes.build`` of its text, unchanged. ``mv_key``: v5's move keys of these
    rows (build_v5_tables or build_vocabulary_v5_tables), required."""
    from . import v5_calc_classes as cl
    tokens, extension, spare, size = _vocabulary_parts(vocabulary)
    first = first_extension_row(tokens, spare)
    text = [''] + [str(t).strip().lower() for t in tokens] + [''] * spare + [str(t).strip().lower() for t in extension]
    if mv_key is None or len(np.asarray(mv_key)) != size:
        raise ValueError(f'mv_key of the vocabulary\'s {size} rows is required')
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
    return cl.build(k1, masked, dex, mv_key=mv_key)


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
