"""Differential move proof: one Gen 3 move through the training engine and the pinned Showdown simulator.

For one move the harness derives the move's contracts (``gpu_engine/move_proof_contract.py``: which abilities, items,
types and volatiles can change its outcome, what the comparison reads, what coverage a verdict needs), builds authored
scenarios that make each contract entry occur, plays every scenario as coupled battles, compares the two engines'
states after every request, counts from the simulator's own protocol what actually happened, and then mutates every
table-driven contract entry in the engine and requires the proof to fail. Its output per move is a small record
(``gpu_engine/move_proofs/<move>.json``) with a two-part verdict:

- state (``transition.step_with_chance`` on the run's backend, compared with the simulator by an enumerated
  request-boundary comparison, ``move_proof_contract.COMPARED``): FAIL-CLOSED. PROVEN only when every lane is exact,
  every coverage requirement holds with a literal True (counted only from lanes compared exactly to their end), every
  contract entry occurred with its precondition holding, and every table leaf's own mutation (one leaf at a time) was
  detected with its first difference attributed to the entry's holder in its role; an errored mutation is ERRORED,
  never a detection. Nothing is exempted by inference: ``move_proof_policy.json`` alone holds exemptions, row
  exclusions and the move handlers the contract covers, each with its simulator reason, and a handler of the move
  outside that list makes it HARNESS_GAP. THIN names what is missing; HARNESS_GAP names what the harness cannot
  compare (an unmapped simulator volatile, a defining state the comparison does not read, a lane the coupled tape
  cannot resolve, an unhandled handler); FAILED keeps the first difference;
- public: NOT_RUN in every record this harness writes, by construction. A ``--device`` run (``transition.step_with_public``
  against the public fold of the simulator's protocol) is diagnostic only: its comparisons are kept in the run's own
  output, never promoted into a record. Public certification is a separate step at the target simulator.

Registration authenticates the exact reviewed historical record bytes, not the execution or completeness of their
underlying evidence; all 63 records have public verdict NOT_RUN and none is eligible for the proven-mechanics registry.
Registered consumers obtain a record strictly by move name via ``load_registered_record(move_name)``, which checks
``RECORD_MANIFEST_SHA256``, exact move-name membership in ``gpu_engine/move_proof_manifest.json``, hashes and decodes
the same byte buffer, checks the embedded move identity, runs the defence-in-depth consistency checks behind the pin,
and returns a deeply immutable view.

The CLI collector is diagnostic-only until the collection-correctness PR: it writes diagnostic outputs under ``--out``,
issues no promotable verdict, has no promotion workflow, and never writes to ``gpu_engine/move_proofs/`` or updates
``gpu_engine/move_proof_manifest.json``.

How a battle is played (the effect probe's machinery, ``gpu_engine/effect_probe.py``): authored sets filled by
``effect_probe.cjs`` (``team_rows.cjs``'s row builder), so Showdown and the engine start from the same rows; Showdown
runs a Custom Game at the pinned checkout (one forme per base species per side: Custom Game's protocol names a forme
by its base species); every request sends one semantic chance tape to both engines, drawn per lane and step, with
forced coordinates where a scenario needs a roll on one side of a threshold; choices come from a seeded policy over
the request mask (scripted where an interaction needs Protect or a Substitute first).

    python -m gpu_engine.move_proof MOVE [MOVE ...] --team-pool POOL.npz --showdown-root ROOT --node NODE \
        --out OUT_DIR [--lanes 64] [--steps 12] [--device]

``--patch module.NAME[.key]=JSON`` changes an engine table source before the tables are built (a negative control).
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import math
import importlib
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import MappingProxyType, ModuleType

import numpy as np

from gpu_engine import move_proof_contract as mc

ROOT = Path(__file__).resolve().parents[1]
RECORD_SCHEMA = 'pokezero.move_proof.record.v2'
DIAGNOSTIC_RECORD_SCHEMA = 'pokezero.move_proof.diagnostic_record.v2'
HARNESS_VERSION = 2
SEED = 'move-proof-v2'
FORMAT = 'gen3customgame@@@sleepclausemod'
DEFAULT_LANES = 64
DEFAULT_STEPS = 12
CONTRACT_STEPS = 8
CONTRACT_REPEATS = 4        # lanes per contract case
FUZZ_LANES = 32
LANE_STATUSES_NOT_VERDICT = ('UNRESOLVED', 'UNRESOLVED_INITIAL_CHANCE', 'SHOWDOWN_ERROR')

# Filler moves besides the move under proof come from the species' Gen 3 random-battle pools, minus moves whose
# chance roles or requests the coupled tape does not carry for arbitrary teams (a drag with two or more candidates,
# Sleep Talk's pick, Transform, Baton Pass's extra request, Encore, Focus Punch's charge message, Perish Song's forced
# ends, typed Hidden Power; Wrap's residual order against another trap's), and moves that create state the comparison
# does not read (move_proof_contract.filler_allowed).
FILLER_EXCLUDED = frozenset({'roar', 'whirlwind', 'sleeptalk', 'transform', 'batonpass', 'encore', 'focuspunch',
                             'perishsong', 'destinybond', 'trick', 'memento', 'counter', 'mirrorcoat', 'solarbeam',
                             'wrap',
                             # Gen 3 batch W04: the four timed side-condition setters. Their durations are now compared
                             # (move_proof_contract.COMPARED_SIDE_DURATIONS), so filler_allowed admits them; but their
                             # interactions outside transition.py (secondary statuses, confusion and drops, contact
                             # abilities, Synchronize, entry abilities, the switch-out interception damage) are refused
                             # at pool level until a later batch wires them (gpu_engine/ported/m05.json conditional),
                             # and this harness reads no pool refusal. Kept out of filler, as before W04.
                             'reflect', 'lightscreen', 'safeguard', 'mist'})
# The lane status of a comparison the snapshot or the engine state cannot complete because a timed side condition's
# duration is missing (_side_durations): a harness gap (move_proof_contract.state_verdict), never a silent zero.
SIDE_DURATION_GAP = 'HARNESS_GAP:SIDE_CONDITION_DURATION'
MIN_FILLER = 4

# A side-1 Substitute raised early and re-raised after a break (Showdown fails a second one while the first stands).
SUB_SCRIPT = MappingProxyType({k: ('', 'move:substitute') for k in (0, 1, 3, 5)})
# Weather a handler needs (handler source names it) -> the ability that sets it from the attacker's lead.
WEATHER_SETTERS = MappingProxyType({'sandstorm': 'sandstream', 'raindance': 'drizzle', 'sunnyday': 'drought', 'hail': None})

# Forced coordinates (side 0, the user of the move under proof): accuracy hit, secondary applied, no critical hit.
HIT = MappingProxyType({'draws.0.6': 0})
APPLY = MappingProxyType({'secondary.0': 0})
NO_CRIT = MappingProxyType({'draws.0.4': 15})


# ---------------------------------------------------------------------------------------------------- facts (node)

FACTS_SCRIPT = r"""
const root = process.argv[1];
const {Dex} = require(root + '/dist/sim');
const fs = require('fs');
const gen3 = Dex.forGen(3);
const sets = JSON.parse(fs.readFileSync(root + '/dist/data/random-battles/gen3/sets.json', 'utf8'));
const moves = {};
const fnames = o => o ? Object.keys(o).filter(k => typeof o[k] === 'function').sort() : [];
for (const m of gen3.moves.all()) {
  if (!m.exists || m.gen > 3) continue;
  const sec = (m.secondaries || (m.secondary ? [m.secondary] : [])).map(s => ({chance: s.chance ?? 100,
    status: s.status || null, volatileStatus: s.volatileStatus || null, boosts: s.boosts || null,
    self: s.self ? {boosts: s.self.boosts || null} : null}));
  moves[m.id] = {id: m.id, name: m.name, type: m.type, category: m.category, basePower: m.basePower,
    accuracy: m.accuracy === true ? true : m.accuracy, priority: m.priority, pp: m.pp, target: m.target,
    flags: m.flags, status: m.status || null, volatileStatus: m.volatileStatus || null, boosts: m.boosts || null,
    self: m.self ? {boosts: m.self.boosts || null, volatileStatus: m.self.volatileStatus || null} : null,
    secondaries: sec, critRatio: m.critRatio || 1, multihit: m.multihit || null, recoil: m.recoil || null,
    drain: m.drain || null, ohko: !!m.ohko, damage: m.damage ?? null, weather: m.weather || null,
    sideCondition: m.sideCondition || null, slotCondition: m.slotCondition || null,
    pseudoWeather: m.pseudoWeather || null, ignoreImmunity: m.ignoreImmunity ?? null,
    selfSwitch: m.selfSwitch || null, forceSwitch: !!m.forceSwitch, heal: m.heal || null,
    // every function-valued field of the move, its condition and its self-effect (move_proof_contract.handler_gaps)
    fns: {move: fnames(m), condition: fnames(m.condition), self: fnames(m.self)}};
}
const species = {};
for (const [id, entry] of Object.entries(sets)) {
  const s = gen3.species.get(id);
  const pool = new Set(), abilities = new Set();
  for (const set of entry.sets) {(set.movepool || []).forEach(x => pool.add(x)); (set.abilities || []).forEach(x => abilities.add(x));}
  species[id] = {id, name: s.name, base: s.baseSpecies, num: s.num, hp: s.baseStats.hp, types: s.types, level: entry.level, spe: s.baseStats.spe,
    bulk: s.baseStats.hp + s.baseStats.def + s.baseStats.spd, gender: s.gender || null,
    abilities: [...abilities].sort(), legal_abilities: Object.values(s.abilities), movepool: [...pool].sort()};
}
// Interactions (move_proof_contract.interaction_contract): run each ability's and item's own handler of an event the
// move raises, against stub battle/holder objects, and keep it when the handler can act on this move: it returns a
// value, changes the move, or touches the battle or a Pokemon (any call or unknown read; debug and hint excepted).
// Holders are evaluated plain and affected (the move's status, its volatiles, a lowered stage). onImmunity is asked
// about the move's type, statuses and weather.
const DEF = {onTryHit:'hit', onHit:'hit', onDeductPP:'foe', onModifySecondaries:'secondary', onSetStatus:'status',
  onAfterSetStatus:'status', onUpdate:'state', onTryAddVolatile:'volatile', onTryBoost:'drop',
  onSourceModifyAtk:'physical', onSourceModifySpA:'special', onSourceModifyDamage:'damage', onSourceBasePower:'damage',
  onModifyDef:'physical', onModifySpD:'special', onCriticalHit:'damage', onDamagingHit:'damage', onDamage:'damage',
  onAfterMoveSecondary:'damage', onModifyAccuracy:'accuracy'};
const ATK = {onModifyMove:'any', onSourceModifyAccuracy:'accuracy', onModifyAtk:'physical', onModifySpA:'special',
  onBasePower:'damage', onModifyCritRatio:'damage', onAfterMoveSecondarySelf:'damage', onModifyDamage:'damage',
  onSourceDamagingHit:'damage'};
const FOE = new Set(['normal', 'any', 'randomNormal', 'adjacentFoe', 'allAdjacentFoes', 'allAdjacent']);
function stub(log, name) {
  const f = function () {};
  return new Proxy(f, {get: (t, k) => {
    if (typeof k === 'symbol' || k === 'then') return undefined;
    if (k === 'debug' || k === 'hint') return () => undefined;
    log.push(name + '.' + String(k)); return stub(log, name + '.' + String(k));},
    apply: (t, self, args) => {log.push(name + '()');
      // chainModify / modify ratios, so an accuracy modifier that only raises a 100% move is known to change nothing
      if (/(chainModify|modify)$/.test(name)) {const a = args[0]; log.ratios = (log.ratios || []).concat(
        [Array.isArray(a) ? a[0] / (a[1] || 4096) : typeof a === 'number' && args.length > 1 ? a / args[1] : a]);}
      return stub(log, name + '()');}});
}
function mon(log, name, fields) {
  return new Proxy(fields, {get: (t, k) => {
    if (typeof k === 'symbol') return undefined;
    if (k in t) return t[k];
    log.push(name + '.' + String(k)); return stub(log, name + '.' + String(k));}});
}
function holderFields(m, mode) {
  // plain: unaffected; move: what this move inflicts (its status, volatiles, lowered stages); statused: paralysed
  // (a damage modifier that reads the holder's status).
  const boosts = {atk:0, def:0, spa:0, spd:0, spe:0, accuracy:0, evasion:0};
  const vols = {};
  let st = mode === 'statused' ? 'par' : '';
  if (mode === 'move') {
    st = m.status || (m.secondaries.find(s => s.status) || {}).status || '';
    for (const v of [m.volatileStatus, ...m.secondaries.map(s => s.volatileStatus)].filter(Boolean)) vols[v] = {};
    const b = Object.assign({}, m.target !== 'self' ? (m.boosts || {}) : {}, ...m.secondaries.map(s => s.boosts || {}));
    for (const [k, v] of Object.entries(b)) if (v < 0) boosts[k] = v;
  }
  return {hp: 100, maxhp: 200, status: st, volatiles: vols, boosts, fainted: false, isActive: true};
}
function interactionsOf(m) {
  const out = [];
  const foe = FOE.has(m.target), dmg = m.category !== 'Status';
  const statuses = [...new Set([m.status, ...m.secondaries.map(s => s.status)].filter(Boolean))];
  const vols = [...new Set([m.volatileStatus, ...m.secondaries.map(s => s.volatileStatus)].filter(Boolean))];
  const drops = {};
  if (m.boosts && m.target !== 'self') Object.assign(drops, m.boosts);
  for (const s of m.secondaries) if (s.boosts) Object.assign(drops, s.boosts);
  const gate = kind => ({hit: foe, foe, secondary: foe && m.secondaries.length > 0, status: foe && statuses.length > 0,
    state: foe && (statuses.length > 0 || vols.length > 0 || Object.values(drops).some(x => x < 0)),
    volatile: foe && vols.length > 0, drop: foe && Object.values(drops).some(x => x < 0),
    physical: dmg && m.category === 'Physical', special: dmg && m.category === 'Special', damage: dmg,
    accuracy: m.accuracy !== true, any: true})[kind];
  const runs = (key, fn) => {
    const why = [];
    const args = (log, mode) => {
      const holder = mon(log, 'holder', holderFields(m, mode)), other = mon(log, 'other', holderFields(m, 'plain'));
      const move = JSON.parse(JSON.stringify(Object.assign({}, gen3.moves.get(m.id))));
      move.totalDamage = 10; move.secondaries = JSON.parse(JSON.stringify(m.secondaries));
      return {holder, other, move};
    };
    const variants = {onSetStatus: statuses.map(s => [s]), onAfterSetStatus: statuses.map(s => [s]),
      onTryAddVolatile: vols.map(v => [v]), onTryBoost: [[null]]}[key] || [[null]];
    const modes = ['plain', 'move'].concat(DEF[key] === 'physical' || DEF[key] === 'special' || DEF[key] === 'damage' ? ['statused'] : []);
    for (const [arg] of variants) for (const mode of modes) {
      const log = [];
      const {holder, other, move} = args(log, mode);
      const before = JSON.stringify(move);
      const self = stub(log, 'battle');
      let result;
      try {
        const negative = {};
        for (const [k, v] of Object.entries(drops)) if (v < 0) negative[k] = v;
        const call = {
          onTryHit: () => fn.call(self, holder, other, move), onHit: () => fn.call(self, holder, other, move),
          onDeductPP: () => fn.call(self, holder, other), onModifySecondaries: () => fn.call(self, move.secondaries, other, holder),
          onSetStatus: () => fn.call(self, {id: arg}, holder, other, move), onAfterSetStatus: () => fn.call(self, {id: arg}, holder, other, move),
          onUpdate: () => fn.call(self, holder), onTryAddVolatile: () => fn.call(self, {id: arg}, holder, other, move),
          onTryBoost: () => {const b = Object.assign({}, negative); const r = fn.call(self, b, holder, other, move);
            const gone = Object.keys(negative).filter(k => !(k in b)); if (gone.length) log.push('deleted:' + gone.join(',')); return r;},
          onSourceModifyAtk: () => fn.call(self, 100, other, holder, move), onSourceModifySpA: () => fn.call(self, 100, other, holder, move),
          onSourceModifyDamage: () => fn.call(self, 100, other, holder, move), onSourceBasePower: () => fn.call(self, 100, other, holder, move),
          onModifyDef: () => fn.call(self, 100, holder, other, move), onModifySpD: () => fn.call(self, 100, holder, other, move),
          onCriticalHit: () => fn.call(self, holder, other, move), onDamagingHit: () => fn.call(self, 10, holder, other, move),
          onDamage: () => fn.call(self, 10, holder, other, move), onAfterMoveSecondary: () => fn.call(self, holder, other, move),
          onModifyAccuracy: () => fn.call(self, typeof m.accuracy === 'number' ? m.accuracy : true, holder, other, move),
          onModifyMove: () => fn.call(self, move, holder, other),
          onSourceModifyAccuracy: () => fn.call(self, typeof m.accuracy === 'number' ? m.accuracy : true, other, holder, move),
          onModifyAtk: () => fn.call(self, 100, holder, other, move), onModifySpA: () => fn.call(self, 100, holder, other, move),
          onBasePower: () => fn.call(self, 100, holder, other, move), onModifyCritRatio: () => fn.call(self, 1, holder, other, move),
          onAfterMoveSecondarySelf: () => fn.call(self, holder, other, move), onModifyDamage: () => fn.call(self, 100, holder, other, move),
          onSourceDamagingHit: () => fn.call(self, 10, other, holder, move)}[key];
        result = typeof fn === 'function' ? call() : fn;
      } catch (e) {log.push('threw')}
      // An accuracy handler that only raises the accuracy of a move that already cannot miss changes nothing.
      const raisesOnly = DEF[key] === 'accuracy' || ATK[key] === 'accuracy' ? (m.accuracy === 100
        && (log.ratios || []).length > 0 && log.ratios.every(r => typeof r === 'number' && r >= 1)) : false;
      // A handler that reads the holder's allies acts only in doubles (Plus, Minus).
      const alliesOnly = typeof fn === 'function' && /\.allies\(|adjacentAllies|alliesAndSelf/.test(String(fn));
      if (!raisesOnly && !alliesOnly && (result !== undefined || log.length || JSON.stringify(move) !== before)) {
        const tag = arg ? `${key}(${arg})` : key;
        if (!why.includes(tag)) why.push(tag + (log.some(x => x.startsWith('deleted:')) ? '[' + log.find(x => x.startsWith('deleted:')).slice(8) + ']' : ''));
      }
    }
    return why;
  };
  const scan = (kind, table, source) => {
    for (const [id, obj] of Object.entries(table)) {
      for (const [side, keys] of [['defender', DEF], ['attacker', ATK]]) {
        const why = [];
        for (const [key, g] of Object.entries(keys)) {
          if (!(key in obj) || obj[key] === undefined || !gate(g)) continue;
          for (const w of runs(key, obj[key])) if (!why.includes(w)) why.push(w);
        }
        if (side === 'defender' && kind === 'ability' && foe) {
          for (const t of obj.immune_to || []) {
            if ((t === m.type && (dmg || m.ignoreImmunity === false)) || statuses.includes(t)) why.push(`onImmunity(${t})`);
          }
        }
        if (side === 'defender' && kind === 'ability' && m.weather && (obj.immune_to || []).includes(m.weather.toLowerCase())) why.push(`onImmunity(${m.weather.toLowerCase()})`);
        if (why.length) out.push({kind, id, name: source[id].name, side, why});
      }
    }
  };
  scan('ability', rawAbilities, abilities);
  scan('item', rawItems, items);
  return out;
}
const handlers = o => {const out = {}; for (const [k, v] of Object.entries(o)) if (k.startsWith('on') && v !== undefined) out[k] = String(v); return out;};
const typeIds = gen3.types.all().map(t => t.name);
const probes = typeIds.concat(['par', 'slp', 'psn', 'tox', 'brn', 'frz', 'confusion', 'sandstorm', 'hail']);
const pstub = new Proxy({}, {get: (t, k) => (k === 'effectState' ? {} : () => undefined)});
const abilities = {}, rawAbilities = {};
for (const a of gen3.abilities.all()) {
  if (!a.exists || a.gen > 3 || a.isNonstandard) continue;
  const immune = [];
  if (typeof a.onImmunity === 'function') for (const p of probes) {
    try {if (a.onImmunity.call(pstub, p, pstub) === false) immune.push(p);} catch (e) {}
  }
  abilities[a.id] = {id: a.id, name: a.name, handlers: handlers(a), immune_to: immune};
  rawAbilities[a.id] = Object.assign({}, a, {immune_to: immune});
}
const items = {}, rawItems = {};
for (const it of gen3.items.all()) {
  if (!it.exists || it.gen > 3 || it.isNonstandard) continue;
  items[it.id] = {id: it.id, name: it.name, handlers: handlers(it)};
  rawItems[it.id] = it;
}
// The format's pools: abilities on Gen 3 random-battle sets, and items the Gen 3 random-battle generator names.
const formatAbilities = [...new Set(Object.values(species).flatMap(s => s.abilities))].map(n => gen3.abilities.get(n).id).sort();
const teamsSource = fs.readFileSync(root + '/dist/data/random-battles/gen3/teams.js', 'utf8');
const formatItems = [...new Set([...teamsSource.matchAll(/["']([A-Z][A-Za-z ]+)["']/g)].map(x => x[1]))]
  .map(n => gen3.items.get(n)).filter(it => it && it.exists && it.gen <= 3).map(it => it.id).sort();
const interactions = {};
for (const id of (process.argv[2] || '').split(',').filter(Boolean)) interactions[id] = interactionsOf(moves[id]);
const typeChart = {};
for (const t of gen3.types.all()) typeChart[t.id] = t.damageTaken;
console.log(JSON.stringify({moves, species, abilities, items, typeChart, interactions, formatAbilities, formatItems}));
"""


def load_facts(node, showdown_root, moves=()):
    out = subprocess.run([node, '-e', FACTS_SCRIPT, str(showdown_root), ','.join(moves)], check=True,
                         capture_output=True, text=True, timeout=600)
    return json.loads(out.stdout)


# ---------------------------------------------------------------------------------------------------- scenarios (pure)

def effectiveness(facts, move_type, types):
    value = 1.0
    for t in types:
        code = facts['typeChart'][t.lower()].get(move_type, 0)
        value *= {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}[code]
    return value


# Gen <= 5 critical thresholds on the tape's [0,16) roll by crit ratio (gpu_engine/critical.py CRIT_THRESHOLD).
# Gen 3 batch W18 (F-CRIT): ratio 4 is 1/3 and is read from crit_third, not from the [0,16) roll; its index here is never
# used as a threshold (the historical tuple value is kept, as in critical.py).
CRIT_THRESHOLD = (0, 1, 2, 4, 5, 8)
RATIO_FOUR = 4


def _crit_threshold(move):
    """The [0,16) critical threshold of a damaging move (None for a status or fixed-damage move, and None at ratio 4,
    whose roll is crit_third[s][h-1] == 0 rather than a [0,16) threshold)."""
    if move['category'] == 'Status' or move['damage'] is not None or move['ohko']:return None
    ratio = min(5, max(1, int(move['critRatio'])))
    return None if ratio == RATIO_FOUR else CRIT_THRESHOLD[ratio]


def _usable_pool(facts, species, exclude=None):
    return [m for m in species['movepool'] if m not in FILLER_EXCLUDED and m != exclude
            and not m.startswith('hiddenpower') and m in facts['moves'] and mc.filler_allowed(facts['moves'][m])]


def _filler_moves(facts, species, exclude, count=3, avoid=()):
    pool = [m for m in _usable_pool(facts, species, exclude) if m not in avoid]
    damaging = [m for m in pool if facts['moves'][m]['category'] != 'Status']
    status = [m for m in pool if facts['moves'][m]['category'] == 'Status']
    picked = damaging[:2] + status[:1]
    picked += [m for m in pool if m not in picked][:count - len(picked)]
    return picked[:count]


def _member(facts, sid, moves, ability=None, item='', **extra):
    """An authored set. Its gender is always explicit (the species' fixed gender, else F for an even and M for an odd
    position in the sorted species list), so Showdown never samples one at battle start."""
    s = facts['species'][sid]
    ability = ability or (s['abilities'][0] if s['abilities'] else s['legal_abilities'][0])
    gender = s.get('gender') or ('F' if sorted(facts['species']).index(sid) % 2 == 0 else 'M')
    moves = list(dict.fromkeys(moves))          # a repeated move would be two slots in the row, one in Showdown
    if not 1 <= len(moves) <= 4:raise ValueError(f'{sid}: {len(moves)} moves')
    out = dict(species=s['name'], moves=moves, ability=ability, item=item, gender=gender)
    out.update(extra)
    return out


def _ability_name(facts, aid):
    return facts['abilities'][aid]['name'] if aid in facts['abilities'] else aid


def _ability_id(facts, name):
    return next((a for a, v in facts['abilities'].items() if v['name'] == name), name.lower().replace(' ', ''))


class _Builder:
    """Team pieces for one move (pure, deterministic in the move id and the simulator's data)."""
    def __init__(self, move_id, facts, contract):
        self.move_id, self.facts, self.move = move_id, facts, facts['moves'][move_id]
        self.species = facts['species']
        self.rng = random.Random(f'{SEED}|{move_id}|teams')
        self.ids = sorted(sid for sid in self.species if len(_usable_pool(facts, self.species[sid], move_id)) >= MIN_FILLER)
        self.contract_abilities = {e['ref'] for e in contract if e['kind'] == 'ability'}
        self.contract_types = {e['ref'] for e in contract if e['kind'] == 'type'}

    def with_move(self, sid, extra=()):
        return [self.move_id] + _filler_moves(self.facts, self.species[sid], self.move_id, 3 - len(extra), avoid=extra) + list(extra)

    def plain_ability(self, sid):
        """A random-battle (else legal) ability of the species outside the move's contract, or None."""
        s = self.species[sid]
        for name in s['abilities'] + s['legal_abilities']:
            if _ability_id(self.facts, name) not in self.contract_abilities:return name
        return None

    def eligible(self, sid):
        s = self.species[sid]
        return (effectiveness(self.facts, self.move['type'], s['types']) == 1.0 and self.plain_ability(sid) is not None
                and not set(s['types']) & self.contract_types)

    def plain_defenders(self, count, exclude=(), extra=()):
        """Bulky, neutral, contract-free defenders (base HP + Def + SpD, then id)."""
        pool = self._spread(sid for sid in self.ids if self.eligible(sid) and sid not in exclude
                            and self.species[sid]['base'] not in {self.species[x]['base'] for x in exclude})
        out, bases = [], set()
        for sid in pool:
            if self.species[sid]['base'] in bases:continue
            bases.add(self.species[sid]['base'])
            out.append(_member(self.facts, sid, _filler_moves(self.facts, self.species[sid], self.move_id, 4 - len(extra),
                                                             avoid=extra) + list(extra), self.plain_ability(sid)))
            if len(out) == count:break
        return out

    def _spread(self, sids, tag='defenders', top=40):
        """The `top` bulkiest species in an order seeded by the move: each move meets bulky partners, and a run over
        many moves spreads them over many species (the device leg's public catalog holds at most 64 authored sets
        per species)."""
        ranked = sorted(sids, key=lambda sid: (-self.species[sid]['bulk'], sid))
        head = ranked[:top];random.Random(f'{SEED}|{self.move_id}|{tag}').shuffle(head)
        return head + ranked[top:]

    def passive_defender(self):
        """A bulky, neutral, contract-free defender that carries only status moves, so an attacker-side holder lives to
        use the move (a faster foe's super-effective hit would otherwise end the case before it starts)."""
        for sid in self._spread((sid for sid in self.ids if self.eligible(sid)), 'passive'):
            status = [m for m in _usable_pool(self.facts, self.species[sid], self.move_id)
                      if self.facts['moves'][m]['category'] == 'Status'][:4]
            if status:return _member(self.facts, sid, status, self.plain_ability(sid))
        return None

    def stab_attacker(self):
        stab = [sid for sid in self.ids if self.move['type'] in self.species[sid]['types']
                and self.plain_ability(sid)] or [sid for sid in self.ids if self.plain_ability(sid)]
        sid = max(stab, key=lambda s: (self.species[s]['spe'], s))
        return sid

    def attack_team(self, lead=None):
        """Lead (the STAB attacker unless given) and five carriers of the move with contract-free abilities."""
        first = lead or _member(self.facts, self.stab_attacker(), self.with_move(self.stab_attacker()),
                               self.plain_ability(self.stab_attacker()))
        team, bases = [first], {self.species[_sid(self.facts, first)]['base']}
        for sid in self._spread(self.ids, 'carriers'):
            if len(team) == 6:break
            if self.species[sid]['base'] in bases or not self.plain_ability(sid):continue
            bases.add(self.species[sid]['base'])
            team.append(_member(self.facts, sid, self.with_move(sid), self.plain_ability(sid)))
        return team

    def holders(self, aid):
        """Species that can hold the ability (any with one usable move besides the move under proof)."""
        return holders_of(self.facts, aid, self.move_id)

    def of_type(self, t):
        """A holder of the type, preferring one with a contract-free ability (else its own first ability)."""
        cands = [sid for sid in self.ids if t in self.species[sid]['types']]
        cands.sort(key=lambda s: (self.plain_ability(s) is None, len(self.species[s]['types']), -self.species[s]['bulk'], s))
        return cands[0] if cands else None


def holders_of(facts, aid, move_id):
    name = _ability_name(facts, aid)
    return sorted(sid for sid, s in facts['species'].items() if name in s['abilities'] + s['legal_abilities']
                  and _usable_pool(facts, s, move_id))


def _sid(facts, set_):
    return next(sid for sid, s in facts['species'].items() if s['name'] == set_['species'])


def _with_lead(lead, rest):
    bases = {lead['species'].split('-')[0]}
    out = [lead]
    for m in rest:
        if m['species'].split('-')[0] in bases:continue
        bases.add(m['species'].split('-')[0]);out.append(m)
    return out[:6]


def _contract_cases(b, contract, facts):
    """Lane cases that make each contract entry occur: [dict(label, entries, teams, force, script)] (pure)."""
    move, mid = b.move, b.move_id
    attackers = b.attack_team()
    defenders = b.plain_defenders(6, extra=())
    base_force = dict(HIT if move['accuracy'] is not True else {}, **APPLY, **NO_CRIT)
    cases = []
    def case(label, entries, teams, force=None, script=None):
        cases.append(dict(label=label, entries=list(entries), teams=teams, force=dict(base_force if force is None else force),
                          script=dict(script) if script else {}))
    reveal_controls = []
    for e in contract:
        if not e.get('placeable', True):continue
        if e['kind'] == 'ability':
            holders = b.holders(e['ref'])
            if not holders:continue
            # a defender the move can reach (not type-immune) first: the interaction must occur
            reach = lambda s: move['category'] == 'Status' or effectiveness(facts, move['type'], b.species[s]['types']) > 0
            sid = sorted(holders, key=lambda s: (e['side'] == 'defender' and not reach(s), -b.species[s]['bulk'], s))[0]
            if e['side'] == 'defender':
                holder = _member(facts, sid, _filler_moves(facts, b.species[sid], mid, 4), e['name'])
                for tag, force in _roll_variants(move, e, base_force):
                    case(e['id'] + tag, [e['id']], [_weather_lead(b, e, facts, attackers), _with_lead(holder, defenders)], force)
                src = ' '.join(facts['abilities'][e['ref']]['handlers'].get(k, '') for k in
                               ('onTryHit', 'onHit', 'onSetStatus', 'onTryBoost', 'onTryAddVolatile', 'onImmunity'))
                if 'this.add(' in src and mc.foe_targeting(move):reveal_controls.append((e, sid))
            else:
                lead = _member(facts, sid, b.with_move(sid), e['name'])
                passive = b.passive_defender()
                foes = _with_lead(passive, defenders) if passive else defenders
                other = _counterpart(facts, e, b)
                if other:
                    osid, oaid = other
                    foes = _with_lead(_member(facts, osid, _filler_moves(facts, b.species[osid], mid, 4), _ability_name(facts, oaid)), defenders)
                for tag, force in _roll_variants(move, e, base_force):
                    case(e['id'] + tag, [e['id']], [_with_lead(lead, attackers), foes], force)
        elif e['kind'] == 'item':
            bound = _item_species(facts, e['ref'], b)
            if bound is False:continue                       # bound to a species no usable set can field
            for tag, force in _roll_variants(move, e, base_force):
                if e['side'] == 'defender':
                    holder = (_member(facts, bound, _filler_moves(facts, b.species[bound], mid, 4), b.plain_ability(bound)
                                     or b.species[bound]['abilities'][0], item=e['name']) if bound else dict(defenders[0], item=e['name']))
                    case(e['id'] + tag, [e['id']], [attackers, _with_lead(holder, defenders)], force)
                else:
                    lead = (_member(facts, bound, b.with_move(bound), b.plain_ability(bound) or b.species[bound]['abilities'][0],
                                   item=e['name']) if bound else dict(attackers[0], item=e['name']))
                    passive = b.passive_defender()
                    case(e['id'] + tag, [e['id']], [_with_lead(lead, attackers),
                                                    _with_lead(passive, defenders) if passive else defenders], force)
        elif e['kind'] == 'type':
            sid = b.of_type(e['ref'])
            if sid is None:continue
            holder = _member(facts, sid, _filler_moves(facts, b.species[sid], mid, 4), b.plain_ability(sid))
            case(e['id'], [e['id']], [attackers, _with_lead(holder, defenders)])
            if b.plain_ability(sid) is None:cases[-1]['note'] = 'the type holder also carries a contract ability'
        elif e['id'] == 'volatile:substitute':
            sub = b.plain_defenders(1, extra=('substitute',))[0]
            case(e['id'], [e['id']], [attackers, _with_lead(sub, defenders)], script=SUB_SCRIPT)
        elif e['id'] == 'volatile:protect':
            pro = b.plain_defenders(1, extra=('protect',))[0]
            case(e['id'], [e['id']], [attackers, _with_lead(pro, defenders)],
                 script={k: ['', 'move:protect'] for k in (0, 2, 4, 6)})
        elif e['kind'] == 'state':
            case(e['id'], [e['id']], [attackers, defenders])
    # Negative controls for a defender ability that prints a reveal: the reveal must not occur when the move misses,
    # meets Protect or a Substitute; and a move whose matching effect is secondary meets the holder too.
    for e, sid in reveal_controls:
        for extra, script, tag in ((('protect',), {k: ['', 'move:protect'] for k in (0, 2, 4, 6)}, 'protect'),
                                   (('substitute',), SUB_SCRIPT, 'substitute')):
            if tag == 'substitute' and b.species[sid].get('hp') == 1:continue   # Shedinja cannot raise a Substitute
            holder = _member(facts, sid, _filler_moves(facts, b.species[sid], mid, 3, avoid=extra) + list(extra), e['name'])
            case(f'{e["id"]}+{tag}', [f'{e["id"]}+{tag}'], [attackers, _with_lead(holder, defenders)], script=script)
        holder = _member(facts, sid, _filler_moves(facts, b.species[sid], mid, 4), e['name'])
        if move['accuracy'] is not True and move['accuracy'] < 100 and (move['category'] == 'Status'
                or effectiveness(facts, move['type'], b.species[sid]['types']) > 0):
            case(f'{e["id"]}+miss', [f'{e["id"]}+miss'], [attackers, _with_lead(holder, defenders)],
                 dict(base_force, **{'draws.0.6': move['accuracy']}))
        control = secondary_control(move, facts)
        if control:
            lead = dict(attackers[0], moves=list(dict.fromkeys([mid, control] + attackers[0]['moves'][1:3])))
            case(f'{e["id"]}+secondary-control', [f'{e["id"]}+secondary-control'],
                 [[lead] + attackers[1:], _with_lead(holder, defenders)], script={k: ['move:' + control, ''] for k in (1, 3, 5)})
    if 'attract' in mc.volatiles(move):
        side_of = {e['id']: e['side'] for e in contract}
        cases = [_opposite_leads(c, 1 if any(side_of.get(x.split('+')[0]) == 'attacker' for x in c['entries']) else 0)
                 for c in cases]
    return cases


def _opposite_leads(case, k):
    """Attract needs opposite genders: lead side k (the side not holding the case's entry) with a member of the
    gender opposite the other side's lead (on side 0, one carrying the move)."""
    t0, t1 = case['teams']
    want = {'M': 'F', 'F': 'M'}
    if want.get(t1[0]['gender']) == t0[0]['gender']:return case
    team, other = (t0, t1) if k == 0 else (t1, t0)  # reorder the side that does not hold the case's entry
    if True:
        pick = [m for m in team if want.get(other[0]['gender']) == m['gender'] and (k == 1 or m['moves'][0] == team[0]['moves'][0])]
        if pick:
            teams = list(case['teams']);teams[k] = [pick[0]] + [m for m in team if m is not pick[0]]
            return dict(case, teams=teams)
    return case


def _roll_variants(move, e, base_force):
    """[(label suffix, forced coordinates)] for one contract entry (pure): an accuracy modifier meets rolls either side
    of the plain and the modified thresholds; a critical-hit modifier meets rolls either side of the raised
    thresholds; a secondary-chance modifier (Serene Grace) meets rolls between the plain and doubled chance."""
    why = ' '.join(e['why'])
    if 'Accuracy' in why and move['accuracy'] is not True:
        a = move['accuracy']
        rolls = sorted({max(0, a - 1), min(a, 99), max(0, int(a * 0.8) - 1), min(99, int(a * 0.8)), min(99, int(a * 0.9))})
        return [(f'@acc{r}', dict(base_force, **{'draws.0.6': r})) for r in rolls]
    if 'CritRatio' in why or 'onCriticalHit' in why:
        return [(f'@crit{r}', dict(base_force, **{'draws.0.4': r})) for r in (0, 1, 2, 3, 7)]
    if 'onModifyMove' in why and any(s['chance'] < 100 for s in move['secondaries']):
        c = min(s['chance'] for s in move['secondaries'])
        return [(f'@sec{r}', dict(base_force, **{'secondary.0': r})) for r in sorted({c - 1, c, min(99, 2 * c - 1)})]
    return [('', dict(base_force))]


def _quoted(src):
    """String literals of compiled handler source, escapes decoded (Farfetch\\u2019d -> Farfetch’d)."""
    out = []
    for q in re.findall(r'"((?:[^"\\]|\\.)*)"' + r"|'((?:[^'\\]|\\.)*)'", src):
        text = q[0] or q[1]
        try:out.append(json.loads('"' + text.replace('"', '\\"') + '"'))
        except ValueError:out.append(text)
    return out


def _counterpart(facts, e, b):
    """A species holding the ability another ability's handler asks the field for (Gen 3 Plus reads any active Minus,
    the foe's included), or None (pure)."""
    if e['kind'] != 'ability':return None
    src = ' '.join(facts['abilities'].get(e['ref'], {}).get('handlers', {}).values())
    for want in re.findall(r'''hasAbility\(\s*["'](\w+)["']''', src):
        if want == e['ref']:continue
        holders = b.holders(want)
        if holders:return sorted(holders, key=lambda s: (-b.species[s]['bulk'], s))[0], want
    return None


def _item_species(facts, iid, b):
    """The species an item's handlers name (Light Ball: Pikachu; Stick: Farfetch'd), None when it names none, False
    when it names only species no usable set fields (pure)."""
    src = ' '.join(facts['items'].get(iid, {}).get('handlers', {}).values())
    names = {s['name']: sid for sid, s in facts['species'].items()}
    nums = {s.get('num'): sid for sid, s in facts['species'].items()}
    named = [names[q] if q in names else q for q in _quoted(src) if q in names or q in facts['species']]
    named += [nums[int(n)] for n in re.findall(r'num\s*===\s*(\d+)', src) if int(n) in nums]
    if not named:return None
    usable = [sid for sid in named if _usable_pool(facts, facts['species'][sid], b.move_id)]
    return usable[0] if usable else False


def _weather_lead(b, e, facts, attackers):
    """The attack team, led by a weather setter carrying the move when the entry's handlers read a weather (Sand Veil
    reads sandstorm); otherwise unchanged (pure)."""
    src = ' '.join(facts['abilities'].get(e['ref'], {}).get('handlers', {}).values()) if e['kind'] == 'ability' else ''
    for w, setter in WEATHER_SETTERS.items():
        if setter and 'isWeather' in src and w in _quoted(src):
            holders = b.holders(setter)
            if holders:
                sid = sorted(holders, key=lambda s: (-b.species[s]['bulk'], s))[0]
                return _with_lead(_member(facts, sid, b.with_move(sid), _ability_name(facts, setter)), attackers)
    return attackers


def secondary_control(move, facts):
    """A Gen 3 random-battle move whose matching effect is a secondary when the move's own is primary (Swagger's
    confusion: Psybeam's), or None (pure)."""
    prim = ([('status', move['status'])] if move.get('status') else []) +\
           ([('volatileStatus', move['volatileStatus'])] if move.get('volatileStatus') else [])
    if not prim:return None
    pools = sorted({m for s in facts['species'].values() for m in s['movepool']})
    for kind, value in prim:
        for mid in pools:
            m = facts['moves'].get(mid)
            if m and mid != move['id'] and mc.filler_allowed(m) and any(s.get(kind) == value for s in m['secondaries']):
                return mid
    return None


def build_scenarios(move_id, facts, contract, *, lanes=DEFAULT_LANES, steps=DEFAULT_STEPS):
    """The authored scenarios for one move (pure, deterministic in the move id and the Showdown data)."""
    move = facts['moves'][move_id]
    b = _Builder(move_id, facts, contract)
    species = b.species
    attackers = b.attack_team()
    out = []
    # Type matchups: one defender per effectiveness class that exists; the lead rotates across lanes.
    by_class = defaultdict(list)
    for sid in b.ids:
        if b.plain_ability(sid):by_class[effectiveness(facts, move['type'], species[sid]['types'])].append(sid)
    matchup, labels, bases = [], [], {species[_sid(facts, m)]['base'] for m in attackers[:1]}
    for value in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        cands = sorted((s for s in by_class.get(value, []) if species[s]['base'] not in bases),
                       key=lambda s: (-species[s]['bulk'], s))
        if cands:
            sid = cands[0];bases.add(species[sid]['base'])
            matchup.append(_member(facts, sid, _filler_moves(facts, species[sid], move_id, 4), b.plain_ability(sid)))
            labels.append(f'x{value:g} {species[sid]["name"]}')
    for m in b.plain_defenders(6, exclude=[_sid(facts, x) for x in matchup]):
        if len(matchup) == 6:break
        matchup.append(m);labels.append(f'x1 {m["species"]}')
    rot = [dict(label=f'matchup:{labels[k]}', entries=[], teams=[attackers, matchup[k:] + matchup[:k]],
                force={}, script={}) for k in range(len(matchup))]
    out.append(dict(name='matchups', lane_cases=rot, steps=steps, lanes=lanes,
                    policy=dict(prefer=[move_id, None], p_move=[0.8, 0.0], p_switch=[0.1, 0.0])))
    # Thresholds: forced rolls either side of each threshold, against a bulky, neutral, contract-free defender.
    cases = mc.threshold_cases(move, _crit_threshold(move))
    if cases:
        defenders = b.plain_defenders(6)
        grace = b.holders('serenegrace')
        lc = []
        for c in cases:
            force = dict(NO_CRIT if c['field'] != 'draws.0.4' else {}, **({} if c['field'] == 'draws.0.6' or move['accuracy'] is True else HIT))
            force[c['field']] = c['value']
            lc.append(dict(label=c['label'], entries=[], teams=[attackers, defenders], force=force, script={}, threshold=c))
            if c['field'] == 'secondary.0' and grace and 'ability:serenegrace:attacker' in {e['id'] for e in contract}:
                chance = int(c['label'].split('<')[-1].split('>=')[-1])
                if 2 * chance < 100 or (2 * chance == 100 and c['expect'] == 'applied'):
                    sid = sorted(grace)[0]
                    lead = _member(facts, sid, b.with_move(sid), 'Serene Grace')
                    v = 2 * chance - 1 if c['expect'] == 'applied' else min(99, 2 * chance)
                    g = dict(c, label=c['label'].replace(str(chance), str(2 * chance)) + ' (Serene Grace)', value=v)
                    lc.append(dict(label=g['label'], entries=[], teams=[_with_lead(lead, attackers), defenders],
                                   force=dict(force, **{c['field']: v}), script={}, threshold=g))
        # at most `lanes` lanes a scenario: more cases than lanes split into several threshold scenarios
        for k in range(0, len(lc), lanes):
            part = lc[k:k + lanes]
            per = max(1, lanes // len(part))
            out.append(dict(name='thresholds' if k == 0 else f'thresholds_{k // lanes + 1}', lane_cases=part, steps=steps,
                            lanes=per * len(part), policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0])))
    # The interaction contract: each entry in its own lanes, CONTRACT_REPEATS lanes per case, at most `lanes` per
    # scenario.
    cc = _contract_cases(b, contract, facts)
    repeats = min(CONTRACT_REPEATS, lanes)
    per_scenario = max(1, lanes // repeats)
    for k in range(0, len(cc), per_scenario):
        chunk = cc[k:k + per_scenario]
        out.append(dict(name=f'contract_{k // per_scenario + 1}', lane_cases=chunk, steps=CONTRACT_STEPS,
                        lanes=len(chunk) * repeats,
                        policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0])))
    # Fuzz: seeded random-legal play on authored teams (unscripted interactions): the contract holders as one team,
    # and a mirror whose members open with a Substitute.
    holders = []
    for e in contract:
        if e['kind'] == 'ability' and e['side'] == 'defender' and b.holders(e['ref']):
            sid = sorted(b.holders(e['ref']))[0]
            if species[sid]['base'] in {species[_sid(facts, h)]['base'] for h in holders}:continue
            holders.append(_member(facts, sid, _filler_moves(facts, species[sid], move_id, 4), e['name'],
                                  item=('Lum Berry', 'White Herb', 'Leftovers')[len(holders) % 3]))
        if len(holders) == 6:break
    holders = (holders + [m for m in b.plain_defenders(6) if m['species'] not in {h['species'] for h in holders}])[:6]
    out.append(dict(name='fuzz_holders', teams=[attackers, holders], steps=steps, lanes=min(FUZZ_LANES, lanes),
                    policy=dict(prefer=[move_id, None], p_move=[0.7, 0.0], p_switch=[0.15, 0.3])))
    mirror = [_member(facts, m and _sid(facts, m), ['substitute', move_id]
                     + _filler_moves(facts, species[_sid(facts, m)], move_id, 2, avoid=('substitute',)), m['ability'])
              for m in b.plain_defenders(6)]
    out.append(dict(name='fuzz_mirror_substitute', teams=[attackers, mirror], steps=steps, lanes=min(FUZZ_LANES, lanes),
                    policy=dict(prefer=[move_id, move_id], p_move=[0.7, 0.5], p_switch=[0.1, 0.15]),
                    opening=[['', 'move:substitute']]))
    for scenario in out:
        scenario['move'] = move_id
        # the legacy harness's scripts (SUB_SCRIPT, Protect, controls) have always fallen back to the seeded policy when
        # illegal (a replacement request at a scripted step): that permission is now explicit and recorded (G2)
        scenario['script_fallback'] = 'seeded'
    return out


def _lane_case(scenario, lane):
    cases = scenario.get('lane_cases')
    return cases[lane % len(cases)] if cases else None


def lane_teams(scenario, lane):
    case = _lane_case(scenario, lane)
    return case['teams'] if case else scenario['teams']


# ---------------------------------------------------------------------------------------------------- tapes and policy

# Wave-1 production finding A: the step tape's APPENDED body streams, in draw order, drawn from the same step generator
# AFTER entry_ties (so every historical draw and both entry coins keep their value for every seed; initial_tie keeps its
# own generator). Names and order are those of the gen3-wave1 branch's proof_driver.TAPE_STREAM_SPEC (random_power is
# its row after entry_ties; residual_ties is appended after it; Gen 3 batch W06's lock_fatigue is appended after that).
# Shapes and bounds are the loaded engine's own declarations (_engine_tape_streams), never literals here.
# Gen 3 batch W18 (F-CRIT): crit_third [2, critical.CRIT_THIRD_HITS] in [0, critical.CRIT_THIRD_BOUND) is appended last
# in APPENDED_TAPE_STREAMS (row-major: side 0's six hits, then side 1's). It is drawn after the optional banks too
# (DRAWN_AFTER_BANKS), so every earlier wave's draws keep their value for every seed.
# Gen 3 batch W26 (M13), PROVISIONAL: conversion_type [2] in [0, transition.CONVERSION_TYPE_BOUND) is a LATE_TAPE_STREAMS
# row, drawn after DRAWN_AFTER_BANKS so every earlier wave's seeded draws stay identical.
# Gen 3 batch W27 (M15): bounce_accuracy [2] in [0, transition.BOUNCE_ACCURACY_BOUND) follows it in LATE_TAPE_STREAMS.
APPENDED_TAPE_STREAMS = ('random_power', 'residual_ties', 'lock_fatigue', 'crit_third')
# The appended streams that landed after the optional W05 bank below: drawn after the banks, so the multihit rows (and every
# other earlier draw) keep their value for every seed.
POST_BANK_TAPE_STREAMS = ('lock_fatigue',)
DRAWN_AFTER_BANKS = ('crit_third',)
LATE_TAPE_STREAMS = ('conversion_type', 'bounce_accuracy')
# Gen 3 batch W05: the OPTIONAL per-hit bank (chance_hooks.cjs validMultihit; effect_probe.OPTIONAL_TAPE), drawn after
# the appended streams, and only when the loaded engine's ChanceInputs declares it (_engine_tape_banks): every
# historical draw keeps its value for every seed, and a tape for an engine without the bank is the K tape exactly.
# Gen 3 batch W21 appends quick_claw (one battle-wide value, shape ()) and held_extra after it, by the same rule
# (effect_probe.HELD_TAPE), drawn after LATER_TAPE_STREAMS (LATER_TAPE_BANKS) so every W05/W06/W19 seed stays unchanged.
OPTIONAL_TAPE_BANKS = ('multihit', 'quick_claw', 'held_extra')
LATER_TAPE_BANKS = ('quick_claw', 'held_extra')
# Gen 3 batch W19 (wave 6): item_pick is a required body stream like the two above, but it is drawn after the W05 multihit
# bank, so every W05 multihit and W06 lock_fatigue draw keeps its value for every seed. An engine without the declaration
# keeps the two-stream body (its ChanceInputs then has no item_pick field either).
LATER_TAPE_STREAMS = ('item_pick',)
TAPE_STREAM_MISSING = 'TAPE_STREAM_MISSING'
TAPE_FORCE_UNCARRIED = 'TAPE_FORCE_UNCARRIED'
NO_ENGINE_TAPE_STREAMS = ((), ())


def _engine_tape_streams(engine):
    """(appended, chance_fields) for the engine a run drives: appended = ((name, shape, bound), ...) of
    APPENDED_TAPE_STREAMS, then of the LATER_TAPE_STREAMS the engine declares (item_pick [2] in
    [0, transition.ITEM_PICK_BOUND)), from the engine's declarations (random_power [2], one per side as random_power.random_power_chance
    draws it, in [0, random_power.RANDOM_POWER_BOUND); residual_ties [transition.RESIDUAL_TIES_COLUMNS] in
    [0, transition.RESIDUAL_TIES_BOUND); lock_fatigue [2], one per side, in [0, transition.LOCK_FATIGUE_BOUND)), and chance_fields = the loaded transition.ChanceInputs._fields. The transition
    is the one effect_probe.Engine loaded (engine.inner.transition); an engine object with no loaded transition (a
    simulator-free, JAX-free stand-in) declares no ChanceInputs and gets NO_ENGINE_TAPE_STREAMS: the historical body.
    The optional W05 bank is not an appended stream: _engine_tape_banks declares it. conversion_type [2] in
    [0, transition.CONVERSION_TYPE_BOUND) (W26) follows when the loaded ChanceInputs declares it."""
    transition = getattr(getattr(engine, 'inner', None), 'transition', None)
    if transition is None:return NO_ENGINE_TAPE_STREAMS
    from gpu_engine import random_power as power_stream
    fields = tuple(transition.ChanceInputs._fields)
    declared = (('random_power', (2,), power_stream.RANDOM_POWER_BOUND),
                ('residual_ties', (transition.RESIDUAL_TIES_COLUMNS,), transition.RESIDUAL_TIES_BOUND),
                ('lock_fatigue', (2,), transition.LOCK_FATIGUE_BOUND))
    if 'item_pick' in fields:
        declared += (('item_pick', (2,), transition.ITEM_PICK_BOUND),)
    if 'crit_third' in fields:
        # Gen 3 batch W18: declared by the loaded engine's critical module (an engine before W18 has no such field).
        from gpu_engine import critical as crits
        declared += (('crit_third', (2, crits.CRIT_THIRD_HITS), crits.CRIT_THIRD_BOUND),)
    if 'conversion_type' in fields:
        declared += (('conversion_type', (2,), transition.CONVERSION_TYPE_BOUND),)
    if 'bounce_accuracy' in fields:
        declared += (('bounce_accuracy', (2,), transition.BOUNCE_ACCURACY_BOUND),)
    return declared, fields


def _engine_tape_banks(engine):
    """((name, shape, bounds), ...) of OPTIONAL_TAPE_BANKS the loaded engine declares: ('multihit', (2,
    multihit.MULTIHIT_WIDTH), multihit.MULTIHIT_BOUNDS) when engine.inner.transition.ChanceInputs has a multihit field,
    else () (an engine at K, or a stand-in with no loaded transition: the K tape, unchanged). An engine that also declares
    W21's quick_claw and held_extra adds ('quick_claw', (), (QUICK_CLAW_BOUND,)) and ('held_extra', (2, HELD_EXTRA_WIDTH),
    HELD_EXTRA_BOUNDS) of gpu_engine/held_extra.py after it."""
    transition = getattr(getattr(engine, 'inner', None), 'transition', None)
    fields = getattr(getattr(transition, 'ChanceInputs', None), '_fields', ())
    if 'multihit' not in fields:return ()
    from gpu_engine import multihit as multihit_bank
    banks = (('multihit', (2, multihit_bank.MULTIHIT_WIDTH), tuple(multihit_bank.MULTIHIT_BOUNDS)),)
    if not {'quick_claw', 'held_extra'} <= set(fields):return banks
    from gpu_engine import held_extra as held_bank
    return banks + (('quick_claw', (), (held_bank.QUICK_CLAW_BOUND,)),
                    ('held_extra', (2, held_bank.HELD_EXTRA_WIDTH), tuple(held_bank.HELD_EXTRA_BOUNDS)))


def _random_tape(ep, scenario, lane, step, streams=NO_ENGINE_TAPE_STREAMS, banks=()):
    """(body, aux) for one lane's step. ``streams`` is _engine_tape_streams(engine): its appended streams are drawn after
    entry_ties, and every ChanceInputs field that is a tape body stream (effect_probe.DEFAULT_TAPE) must then be in the
    body (TAPE_STREAM_MISSING by name). The default draws the historical body only; a lane force on a stream the tape
    does not carry is refused by name (TAPE_FORCE_UNCARRIED). ``banks`` is _engine_tape_banks(engine): each optional
    bank is drawn after the appended streams, one row per side, column by column within its own bound; the
    POST_BANK_TAPE_STREAMS (W06 lock_fatigue) and then LATER_TAPE_STREAMS (W19 item_pick) are drawn after the banks.
    _run_scenario passes the engine's streams and banks at every call."""
    appended, chance_fields = streams
    r = random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|{step}')
    body = dict(draws=[[r.randrange(b) for b in ep.DRAW_BOUNDS] for _ in range(2)],
                secondary=[r.randrange(100) for _ in range(2)], sleep_talk=[r.randrange(60) for _ in range(2)],
                effect=[[r.randrange(b) for b in ep.EFFECT_BOUNDS] for _ in range(2)],
                phazing=[r.randrange(60) for _ in range(2)], shed_skin=[r.randrange(100) for _ in range(2)])
    aux = dict(entry_ties=[r.randrange(2), r.randrange(2)],
               initial_tie=random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|init').randrange(2))
    # Appended after entry_ties (finding A): lawful deterministic draws for every engine/simulator stream the historical
    # body lacked. The simulator's adapter (chance_hooks.cjs validTape) and effect_probe (DEFAULT_TAPE / BOUNDS) must
    # declare the same shape and bound, else a named refusal rather than a tape one side would reject.
    def draw_stream(name, shape, bound):
        declared = (getattr(ep, 'OPTIONAL_TAPE', {}) if name in getattr(ep, 'OPTIONAL_TAPE', {}) else ep.DEFAULT_TAPE).get(name)
        if np.shape(declared) != shape or ep.BOUNDS.get(name) != bound:
            raise ValueError(f'TAPE_STREAM_DECLARATION_MISMATCH: {name} is {shape} in [0,{bound}) for the engine, '
                             f'{np.shape(declared)} in [0,{ep.BOUNDS.get(name)}) for effect_probe')
        if len(shape) == 1:body[name] = [r.randrange(bound) for _ in range(shape[0])]
        else:body[name] = [[r.randrange(bound) for _ in range(shape[1])] for _ in range(shape[0])]   # W18 crit_third [2,6]
    _post = set(POST_BANK_TAPE_STREAMS) | set(LATER_TAPE_STREAMS) | set(DRAWN_AFTER_BANKS) | set(LATE_TAPE_STREAMS)
    for name, shape, bound in appended:
        if name not in _post:draw_stream(name, shape, bound)
    def draw_bank(name, shape, bounds):
        declared = {**getattr(ep, 'OPTIONAL_TAPE', {}), **getattr(ep, 'HELD_TAPE', {})}.get(name)
        if shape == ():     # one battle-wide value (W21 quick_claw); a missing declaration is None, also of shape ()
            if type(declared) is not int or (ep.BOUNDS.get(name),) != tuple(bounds):
                raise ValueError(f'TAPE_STREAM_DECLARATION_MISMATCH: {name} is one value in {tuple(bounds)} for the engine, '
                                 f'{declared} in {ep.BOUNDS.get(name)} for effect_probe')
            body[name] = r.randrange(bounds[0]);return
        if np.shape(declared) != shape or tuple(ep.BOUNDS.get(name) or ()) != tuple(bounds) or len(bounds) != shape[1]:
            raise ValueError(f'TAPE_STREAM_DECLARATION_MISMATCH: {name} is {shape} in {tuple(bounds)} for the engine, '
                             f'{np.shape(declared)} in {ep.BOUNDS.get(name)} for effect_probe')
        body[name] = [[r.randrange(b) for b in bounds] for _ in range(shape[0])]
    _later_banks = set(LATER_TAPE_BANKS)
    # The W05 optional bank (`multihit`), after the pre-W06 appended streams:
    for name, shape, bounds in banks:
        if name not in _later_banks:draw_bank(name, shape, bounds)
    for name, shape, bound in appended:      # W06 lock_fatigue, after multihit (POST_BANK_TAPE_STREAMS)
        if name in POST_BANK_TAPE_STREAMS:draw_stream(name, shape, bound)
    for name, shape, bound in appended:      # W19 item_pick, after lock_fatigue (LATER_TAPE_STREAMS)
        if name in LATER_TAPE_STREAMS:draw_stream(name, shape, bound)
    for name, shape, bounds in banks:        # W21 quick_claw / held_extra, after item_pick (LATER_TAPE_BANKS)
        if name in _later_banks:draw_bank(name, shape, bounds)
    for name, shape, bound in appended:      # W18 crit_third, after all earlier waves (DRAWN_AFTER_BANKS)
        if name in DRAWN_AFTER_BANKS:draw_stream(name, shape, bound)
    for name, shape, bound in appended:      # W26 conversion_type, then W27 bounce_accuracy (LATE_TAPE_STREAMS)
        if name in LATE_TAPE_STREAMS:draw_stream(name, shape, bound)
    missing = [n for n in chance_fields if (n in ep.DEFAULT_TAPE or n in LATE_TAPE_STREAMS) and n not in body]
    if missing:
        raise ValueError(f'{TAPE_STREAM_MISSING}: the move-proof tape body lacks {", ".join(missing)} '
                         '(declared by transition.ChanceInputs)')
    case = _lane_case(scenario, lane)
    if case:
        for field, value in case['force'].items():
            name = ep._parse_field(field)[0]
            if name not in body and name not in aux:
                # a lane force on a stream this tape does not carry (e.g. an appended stream on a tape built without
                # the engine's streams): a named refusal, never a KeyError from the aux dict it would fall through to
                raise ValueError(f'{TAPE_FORCE_UNCARRIED}: lane {lane} forces {field} but the tape carries no {name} '
                                 '(build it with _engine_tape_streams(engine))')
            ep._set(body if name in body else aux, field, value)
    return body, aux


def _wire_tape(ep, scenario, lane, step, body, aux, resuming):
    """The one tape a lane's step sends to the simulator and (through effect_probe.Engine.chance) to the engine: the
    body's every stream (the optional multihit bank included when drawn), the entry coins and the resuming flag (pure)."""
    return dict(schema=ep.TAPE_SCHEMA, nonce=f"{scenario['move']}:{scenario['name']}:{lane}:{step}", **body,
                entry_ties=list(aux['entry_ties']), resuming=bool(resuming))


def _resolve(text, moves):
    """'move:<id>' -> 'move K' (1-based slot of the active's moves), else the text."""
    if text.startswith('move:'):
        mid = text.split(':', 1)[1]
        return f'move {moves.index(mid) + 1}' if mid in moves else ''
    return text


# G2 (gen3-PV14): the driver's scripted switches and replacement selections. A scenario's script_fallback is the ONLY
# permission for an authored choice that cannot be submitted as written: None (absent) refuses it by name
# (DRIVER_REFUSED); 'seeded' (set explicitly by build_scenarios / boundary_scenarios for the legacy differential harness)
# falls back to the seeded policy for an illegal scripted MOVE only and records the fallback. An authored switch never
# falls back. Every request's submitted / resolved choice is recorded (CHOICE_RECORD_SCHEMA).
SCRIPT_FALLBACKS = (None, 'seeded')
CHOICE_RECORD_SCHEMA = 'pokezero.move_proof.choice_record.v1'
DRIVER_REFUSED = 'DRIVER_REFUSED'
DEFAULT_HAPPINESS = 255        # sim/pokemon.ts:363 (a set without happiness); state.py:145 (the engine's empty state)


class _DriverRefusal(ValueError):
    """An authored choice the driver will not submit or replace: a named refusal (code), never a silent fallback."""
    def __init__(self, code, detail):
        super().__init__(f'{code}: {detail}')
        self.code, self.detail = code, detail


def _toid(text):
    return re.sub(r'[^a-z0-9]', '', str(text).lower())


def _request_kind(mask):
    """'unasked' (no request, a wait, or an ended battle: an all-false mask), 'forced_replacement' (a forceSwitch
    request: effect_probe.cjs requestMask sets no move bit when forced, and always one move bit otherwise) or
    'move_or_switch' (pure)."""
    if not any(mask):return 'unasked'
    if not any(mask[:4]):return 'forced_replacement'
    return 'move_or_switch'


def _authored_choice(scenario, lane, step, side):
    """The authored text for (lane, step, side), exactly as policy_choice has always looked it up: the lane case's script
    when it has the step, else the scenario opening; None when there is none or it is empty (pure)."""
    case = _lane_case(scenario, lane)
    if case and step in case['script']:scripted = case['script'][step][side]
    elif step < len(scenario.get('opening', [])):scripted = scenario['opening'][step][side]
    else:scripted = None
    return scripted or None


def _resolve_switch(text, party, active, legal_switches):
    """'switch:<k>' (the ORIGINAL authored 1-based party slot) or 'switch:<species>' (resolved only when exactly one
    party member is that species, by Showdown id) -> the original 0-based party slot, which policy_choice submits as
    'switch <slot+1>' for effect_probe.cjs choice() to translate to the side's current position (pure). Refuses by name."""
    rest = text.split(':', 1)[1]
    if re.fullmatch(r'[1-9][0-9]*', rest):
        slot = int(rest) - 1
        size = len(party) if party is not None else 6
        if slot >= size:raise _DriverRefusal('SCRIPT_SWITCH_NO_MEMBER', f'{text!r}: the party has {size} members')
    else:
        if party is None:raise _DriverRefusal('SCRIPT_SWITCH_SPECIES_UNRESOLVABLE', f'{text!r}: no party to resolve against')
        want = _toid(rest)
        hits = [k for k, s in enumerate(party) if want and _toid(s.get('species', '')) == want]
        if not hits:raise _DriverRefusal('SCRIPT_SWITCH_SPECIES_UNKNOWN', f'{text!r}: no party member is that species')
        if len(hits) > 1:raise _DriverRefusal('SCRIPT_SWITCH_SPECIES_AMBIGUOUS', f'{text!r}: party slots {[k + 1 for k in hits]}')
        slot = hits[0]
    if slot == active:raise _DriverRefusal('SCRIPT_SWITCH_TO_ACTIVE', f'{text!r}: party slot {slot + 1} is active')
    if slot not in legal_switches:
        raise _DriverRefusal('SCRIPT_SWITCH_ILLEGAL', f'{text!r}: party slot {slot + 1} not in the request mask '
                                                      f'(legal {[k + 1 for k in legal_switches]})')
    return slot


def _driver_choice(scenario, lane, step, side, snap_side, moves, party=None):
    """(submitted text, choice record) for one seat at one request (pure). The record (CHOICE_RECORD_SCHEMA):
    {schema, step, side, request: 'unasked'|'move_or_switch'|'forced_replacement', authored: str|None,
     source: 'none'|'script'|'policy'|'fallback', submitted: str, resolved: None | {kind:'move', slot, move} |
     {kind:'switch', party_slot, species}, fallback_reason: str|None, bridge_choice: None, executed: None}
    (bridge_choice and executed are filled after the step by _check_switches). Raises _DriverRefusal for an authored
    choice it may not submit; a 'seeded' scenario falls back for an illegal scripted MOVE only."""
    fallback = scenario.get('script_fallback')
    if fallback not in SCRIPT_FALLBACKS:raise ValueError(f'script_fallback must be one of {SCRIPT_FALLBACKS}, got {fallback!r}')
    mask = snap_side['mask']
    kind = _request_kind(mask)
    authored = _authored_choice(scenario, lane, step, side)
    rec = dict(schema=CHOICE_RECORD_SCHEMA, step=step, side=side, request=kind, authored=authored, source='none',
               submitted='', resolved=None, fallback_reason=None, bridge_choice=None, executed=None)
    if kind == 'unasked':
        if authored:
            if fallback is None:
                raise _DriverRefusal('SCRIPT_CHOICE_FOR_UNASKED_SEAT', f'step {step} side {side}: {authored!r}')
            rec['fallback_reason'] = 'SCRIPT_CHOICE_FOR_UNASKED_SEAT'
        return '', rec
    active = snap_side['active'];bench = [k for k in range(6) if k != active]
    legal_moves = [i for i in range(4) if mask[i]]
    legal_switches = [bench[i] for i in range(5) if mask[4 + i]]
    def species(slot):
        return party[slot].get('species') if party is not None and slot < len(party) else None
    if authored:
        if authored.startswith('switch:'):
            slot = _resolve_switch(authored, party, active, legal_switches)
            rec.update(source='script', submitted=f'switch {slot + 1}',
                       resolved=dict(kind='switch', party_slot=slot, species=species(slot)))
            return rec['submitted'], rec
        if not authored.startswith('move:'):
            raise _DriverRefusal('SCRIPT_CHOICE_MALFORMED', f'step {step} side {side}: {authored!r}')
        text = _resolve(authored, moves)
        reason = None
        if kind == 'forced_replacement':reason = 'SCRIPT_MOVE_AT_FORCED_REPLACEMENT'
        elif not text:reason = 'SCRIPT_MOVE_NOT_IN_SET'
        elif int(text.split()[1]) - 1 not in legal_moves:reason = 'SCRIPT_MOVE_ILLEGAL'
        if reason is None:
            k = int(text.split()[1]) - 1
            rec.update(source='script', submitted=text, resolved=dict(kind='move', slot=k, move=moves[k]))
            return text, rec
        if fallback is None:raise _DriverRefusal(reason, f'step {step} side {side}: {authored!r} (mask {list(mask)})')
        rec['fallback_reason'] = reason
    text = _policy_text(scenario, lane, step, side, moves, legal_moves, legal_switches)
    rec.update(source='fallback' if rec['fallback_reason'] else 'policy', submitted=text)
    if text.startswith('move '):
        k = int(text.split()[1]) - 1
        rec['resolved'] = dict(kind='move', slot=k, move=moves[k] if k < len(moves) else None)
    elif text.startswith('switch '):
        slot = int(text.split()[1]) - 1
        rec['resolved'] = dict(kind='switch', party_slot=slot, species=species(slot))
    return text, rec


def policy_choice(scenario, lane, step, side, snap_side, moves):
    """A seeded legal choice from the request mask; '' when the side is not asked. A scripted choice is honoured when
    legal (a move by id, a switch by original party slot; a switch by species needs the party: _driver_choice); an
    illegal authored choice raises _DriverRefusal unless the scenario's script_fallback is 'seeded' (moves only)."""
    return _driver_choice(scenario, lane, step, side, snap_side, moves)[0]


def _policy_text(scenario, lane, step, side, moves, legal_moves, legal_switches):
    """The seeded policy's choice (unchanged from before gen3-PV14: same seed string, same draws, same order)."""
    r = random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|{step}|{side}|choice')
    policy = scenario['policy']
    prefer = policy['prefer'][side]
    preferred = [i for i in legal_moves if prefer and moves[i] == prefer]
    if preferred and r.random() < policy['p_move'][side]:return f'move {preferred[0] + 1}'
    if legal_switches and (not legal_moves or r.random() < policy['p_switch'][side]):
        return f'switch {r.choice(legal_switches) + 1}'
    if legal_moves:return f'move {r.choice(legal_moves) + 1}'
    return ''


# ---------------------------------------------------------------------------------------------------- comparison

def _bit(bit):return lambda v, s, k: bool(int(v['volatile'][s, k]) & bit)


def _stall(v, s, k):
    """Protect's stall counter of mon (s, k). A request inside a turn (a replacement after a faint) finds the engine's
    counter saved in queued_stall for the suspended residual, where Showdown's stall volatile still stands."""
    own = int(v['protect_counter'][s, k])
    if own == 0 and bool(v['pending_residual']) and int(v['active'][s]) == k:own = int(v['queued_stall'][s])
    return own


# Showdown volatile name -> the engine's view of it on mon (side, slot); move_proof_contract.MAPPED_VOLATILES.
VOLATILE_MAP = MappingProxyType({
    'substitute': lambda v, s, k: int(v['substitute_hp'][s, k]) > 0,
    'confusion': lambda v, s, k: int(v['confusion_counter'][s, k]) > 0,
    'flinch': _bit(1), 'flashfire': _bit(2), 'leechseed': _bit(4), 'ingrain': _bit(8), 'destinybond': _bit(64),
    'attract': _bit(128),
    # Gen 3 batch W18 (F-CRIT): Focus Energy is volatile bit 9 (state.FOCUS_ENERGY = 512).
    'focusenergy': _bit(512),
    'choicelock': lambda v, s, k: int(v['choice_move'][s, k]) > 0,
    'encore': lambda v, s, k: int(v['encore_counter'][s, k]) > 0,
    'perishsong': lambda v, s, k: int(v['perish_counter'][s, k]) > 0,
    'yawn': lambda v, s, k: int(v['yawn_counter'][s, k]) > 0,
    'partiallytrapped': lambda v, s, k: int(v['partial_trap_counter'][s, k]) > 0,
    'mustrecharge': lambda v, s, k: int(v['recharge_counter'][s, k]) > 0,
    'stall': lambda v, s, k: _stall(v, s, k) > 0,
    # Mean Look / Spider Web / Block (linked_traps): the target's trap_source names its trapper's slot.
    'trapped': lambda v, s, k: int(v['trap_source'][s, k]) >= 0,
    'trapper': lambda v, s, k: int(v['active'][s]) == k and int(v['trap_source'][1 - s, int(v['active'][1 - s])]) == k,
})
WEATHER = ('', 'raindance', 'sunnyday', 'sandstorm', 'hail')   # Showdown field.weather ids; weather.NONE..HAIL
assert set(VOLATILE_MAP) == mc.MAPPED_VOLATILES


def _side_durations(side, sd, view):
    """Differences of the four timed side conditions on `side` (pure): the simulator's sideConditions[id].duration, as
    the bridge exports it in side_durations (absent condition -> 0), against the engine counter that
    move_proof_contract.COMPARED_SIDE_DURATIONS names for that id, BY NAME. A duration the snapshot does not carry as an
    int (no side_durations, a missing id, null), or an engine state without the named leaf, is a harness gap: a diff
    carrying `gap`, which the caller turns into SIDE_DURATION_GAP, never compared as zero."""
    out = []
    durations = sd.get('side_durations')
    for sim_id, leaf in mc.COMPARED_SIDE_DURATIONS.items():
        field = f'{side}:{leaf}'
        want = durations.get(sim_id) if type(durations) is dict else None
        got = int(view[leaf][side]) if leaf in view else None
        if type(want) is not int:
            out.append(dict(field=field, showdown=want, engine=got,
                            gap=f'simulator snapshot carries no {sim_id} duration on side {side}'))
        elif got is None:
            out.append(dict(field=field, showdown=want, engine=None, gap=f'engine state carries no {leaf} leaf'))
        elif want != got:
            out.append(dict(field=field, showdown=want, engine=got))
    return out


def _split_gaps(diffs):
    """(differences, harness gaps) of one comparison (pure): the gap entries _side_durations marks are not differences."""
    return [d for d in diffs if not d.get('gap')], [d for d in diffs if d.get('gap')]


def _compare_full(ep, engine, view, snap, vocab, mask, unmapped):
    """The comparison contract (move_proof_contract.COMPARED): effect_probe.compare_lane with the transform fields
    (species, stats, types, ability, moves of every mon), then the volatile state of every living mon on and off the
    field, the side conditions (layers, and the four timed durations by name), Wish, the linked trap and the weather.
    Entries carrying `gap` are harness gaps, not differences (_split_gaps)."""
    diffs = ep.compare_lane(view, snap, vocab, mask=mask, destiny_bond=engine.destiny_bond, transform=True)
    # Documented difference class CC-FAINT (DEFERRED_CLASSES): the engine defers a fainted Color Change holder's type
    # reset to its replacement's arrival, as the play-time tracker does; the simulator resets it at the faint with no
    # protocol line. The difference is still compared and kept; a lane whose only differences are of this class is
    # attributed to it, neither proving nor failing.
    for d in diffs:
        prefix, name = d['field'].rsplit(':', 1)
        parts = prefix.split(':')
        if name == 'types' and len(parts) == 2:
            m = snap['sides'][int(parts[0])]['mons'][int(parts[1])]
            if m['hp'] <= 0 and int(view['hp'][int(parts[0]), int(parts[1])]) <= 0 and m['transform']['ability'] == 'colorchange':
                d['deferred'] = 'CC-FAINT'
        if name == 'ability' and len(parts) == 2 and d['showdown'] == 'trace':
            if (snap['sides'][int(parts[0])]['mons'][int(parts[1])]['hp'] <= 0
                    and int(view['hp'][int(parts[0]), int(parts[1])]) <= 0):
                d['deferred'] = 'TRACE-FAINT'
    def check(field, showdown, got):
        if showdown != got:diffs.append(dict(field=field, showdown=showdown, engine=got))
    for side in range(2):
        sd = snap['sides'][side];active = int(view['active'][side])
        check(f'{side}:spikes', sd.get('spikes', 0), int(view['spikes'][side]))
        diffs.extend(_side_durations(side, sd, view))
        # Gen 3 Wish (data/mods/gen4/moves.ts) stores no HP: it heals the receiver's half; only its turns are state.
        wish = sd.get('wish')
        check(f'{side}:wish_turns', (wish or {}).get('duration') or 0, int(view['wish_counter'][side]))
        for slot, m in enumerate(sd['mons']):
            p = f'{side}:{slot}:'
            if m['maxhp'] != int(view['max_hp'][side, slot]):
                check(p + 'max_hp', m['maxhp'], int(view['max_hp'][side, slot]))
            if 'happiness' in m:
                # gen3-PV14 D: the snapshot carries happiness only for a member authored with it (effect_probe.cjs
                # snapshot), so a run without authored happiness compares exactly what it compared before
                check(p + 'happiness', m['happiness'], int(view['happiness'][side, slot]) if 'happiness' in view else None)
            alive = m['hp'] > 0 and int(view['hp'][side, slot]) > 0
            if not alive:continue
            v = m['volatiles']
            names = set(v['names'])
            stall = v.get('stall') or 0
            if (stall and snap.get('residual_pending') and v.get('stall_duration') == 1
                    and not (slot == int(sd['active'] if sd['active'] is not None else -1) and sd.get('action_pending'))):
                # A request inside a turn (a replacement after a faint) before that turn's residual: a stall counter
                # that this residual expires can no longer be read (no Protect is chosen before it); the engine
                # drops it at the turn's start. Compared as absent (move_proof_contract.TURN_LOCAL['stall-expiring']).
                stall = 0;names.discard('stall')
            check(p + 'stall_counter', stall, _stall(view, side, slot))
            for n in names - set(VOLATILE_MAP) - set(mc.TURN_LOCAL):unmapped[n] += 1
            want = sorted(n for n in names & set(VOLATILE_MAP))
            got = sorted(n for n, f in VOLATILE_MAP.items() if f(view, side, slot))
            check(p + 'volatile_set', want, got)
            if slot == active and sd['active'] == active:continue
            # Off the field: what compare_lane checks for the active only (Showdown clears it on switch-out).
            check(p + 'boosts', m['boosts'], [int(x) for x in view['boosts'][side, slot]])
            check(p + 'confusion_counter', v['confusion'] or 0, int(view['confusion_counter'][side, slot]))
            check(p + 'substitute_hp', v['substitute'] or 0, int(view['substitute_hp'][side, slot]))
            check(p + 'choice_move', v['choicelock'] or '', ep._name(vocab, 'moves', view['choice_move'][side, slot]))
            check(p + 'encore_counter', (v['encore'] or {}).get('duration') or 0, int(view['encore_counter'][side, slot]))
            for name, (read, neutral) in ep.OPTIONAL.items():
                if name != 'partial_trap_source':
                    check(p + name, read(v), int(view[name][side, slot]) if name in view else neutral)
    check('weather', snap.get('weather', ''), WEATHER[int(view['weather'])])
    if snap.get('weather'):check('weather_turns', snap.get('weather_duration') or 0, int(view['weather_counter']))
    return diffs


def new_lines(previous, current):
    """(lines a step appended, truncated?) from two consecutive log tails (the bridge keeps the last 40 lines)."""
    if previous is None:return list(current), False
    total = len(current)
    for added in range(total + 1):
        keep = total - added
        if keep == 0:return list(current), total >= 40
        if len(previous) >= keep and current[:keep] == previous[len(previous) - keep:]:return current[keep:], False
    return list(current), True


def _slot_of(sets_side, ident):
    name = ident.split(': ', 1)[1] if ': ' in ident else ident
    for k, s in enumerate(sets_side):
        if name in (s.get('name'), s['species'], s['species'].split('-')[0]):return k
    return None


def _before_state_changes(use):
    """(ability_changed, type_changed) for the use's target in earlier lines of the same step (pure)."""
    T = use.get('target') or ''
    same = lambda ident: not T or (mc._ident_side(ident) == mc._ident_side(T) and mc._ident_name(ident) == mc._ident_name(T))
    ability_changed = False
    type_changed = False
    for line in use.get('before', ()):
        p = line.split('|')
        if len(p) < 2:continue
        kind = p[1]
        if len(p) > 2 and same(p[2]):
            if kind in ('-ability', '-endability', '-transform', '-formechange', 'detailschange'):
                ability_changed = True;type_changed = True
            elif kind == '-start' and len(p) > 3:
                tag = p[3].lower()
                if 'transform' in tag:ability_changed = True;type_changed = True
                elif 'typechange' in tag:type_changed = True
        if not T and kind in ('switch', 'drag', 'replace', 'faint'):
            ability_changed = True;type_changed = True
    return ability_changed, type_changed


def encounters(contract, use, outcome, pre_target, pre_user, control=False, move=None, rolls=None, sec_draw=None):
    """(met, unmet): the contract entries one use meets with their precondition holding, and those whose holder was
    in its role while the precondition did not hold (pure). Preconditions: move_proof_contract.PRECONDITIONS, read
    from the simulator's state before the use (pre_target, pre_user), the use's lines and its audited rolls (rolls:
    {kind: (raw, threshold)} of the user's seat). For Color Change in the defender role, any unresolvable target,
    unknown types, mid-step type/ability change, or dynamic-type move fails closed as UNKNOWN_ENCOUNTER."""
    out, unmet = [], []
    rolls = rolls or {}
    t_ability = (pre_target or {}).get('transform', {}).get('ability', '')
    u_ability = (pre_user or {}).get('transform', {}).get('ability', '')
    t_types = [x.capitalize() for x in (pre_target or {}).get('transform', {}).get('types', [])]
    damaged = any(p.split('|')[1:2] == ['-damage'] and '[from]' not in p for p in use['lines'])
    crit = rolls.get('critical') or rolls.get('critical_third')   # W18: a ratio-4 roll is crit_third's (threshold 1)
    ability_changed, type_changed = _before_state_changes(use)
    def ctx(holder):
        types = [x.capitalize() for x in (holder or {}).get('transform', {}).get('types', [])]
        return dict(holder=holder, hit=outcome['hit'], damaged=damaged, fainted=outcome['fainted'],
                    move_type=(move or {}).get('type'), holder_types=types,
                    crit_rolled=crit is not None and crit[1] is not None and crit[0] < crit[1],
                    secondary_would_apply=bool((move or {}).get('secondaries')) and sec_draw is not None
                    and sec_draw < min(x['chance'] for x in move['secondaries']))
    def credit(eid, ref, holder, *, live_unknown=False):
        c = ctx(holder)
        held, _ = mc.precondition_held(ref, c)
        if live_unknown:held = False
        (out if held else unmet).append(eid)
        if live_unknown:out.append(eid + mc.UNKNOWN_ENCOUNTER)
        elif not held and mc.same_current_type(ref, c):out.append(eid + mc.SAME_TYPE)
        return held
    for e in contract:
        eid = e['id']
        if control:
            if e['kind'] == 'ability' and t_ability == e['ref']:out.append(f'{eid}+secondary-control')
            continue
        if e['kind'] == 'ability':
            holder = pre_target if e['side'] == 'defender' else pre_user
            if e['side'] == 'defender' and e['ref'] == 'colorchange':
                if pre_target is None or not t_ability or (t_ability != 'colorchange' and ability_changed):
                    unmet.append(eid);out.append(eid + mc.UNKNOWN_ENCOUNTER)
                    continue
                if t_ability == 'colorchange':
                    live_unknown = (not t_types or move is None or mc.dynamic_type_move(move) or type_changed)
                    credit(eid, e['ref'], holder, live_unknown=live_unknown)
                    if outcome['protected']:out.append(f'{eid}+protect')
                    if outcome['substitute'] or ((pre_target or {}).get('volatiles') or {}).get('substitute'):
                        out.append(f'{eid}+substitute')
                    if outcome['missed']:out.append(f'{eid}+miss')
                continue
            if (t_ability if e['side'] == 'defender' else u_ability) == e['ref']:
                credit(eid, e['ref'], holder)
                if e['side'] == 'defender':
                    if outcome['protected']:out.append(f'{eid}+protect')
                    if outcome['substitute'] or ((pre_target or {}).get('volatiles') or {}).get('substitute'):
                        out.append(f'{eid}+substitute')
                    if outcome['missed']:out.append(f'{eid}+miss')
        elif e['kind'] == 'item':
            mon = pre_target if e['side'] == 'defender' else pre_user
            if mon and mon.get('item') == e['ref']:credit(eid, e['ref'], mon)
        elif e['kind'] == 'type':
            if e['ref'] in t_types:out.append(eid)
        elif eid == 'volatile:substitute':
            if outcome['substitute'] or ((pre_target or {}).get('volatiles') or {}).get('substitute'):out.append(eid)
        elif eid == 'volatile:protect':
            if outcome['protected']:out.append(eid)
        elif eid.startswith('state:has-status:'):
            if pre_target and pre_target['status']:out.append(eid)
        elif eid.startswith('state:has-volatile:'):
            if pre_target and (pre_target.get('volatiles') or {}).get(e['ref']):out.append(eid)
        elif eid.startswith('state:stage-limit:'):
            if pre_target and abs(pre_target['boosts'][mc.STATS.index(e['ref'])]) == 6:out.append(eid)
        elif eid in ('state:same-gender', 'state:genderless') and pre_target and pre_user:
            # Attract's rejection: credited only on a use that reached the target and was refused
            reached = not (outcome['missed'] or outcome['protected'])
            refused = outcome['failed'] or outcome['immune']
            gu, gt = pre_user.get('gender', 0), pre_target.get('gender', 0)
            cond = (gu == gt != 0) if eid == 'state:same-gender' else (gu == 0 or gt == 0)
            if cond:(out if reached and refused else unmet).append(eid)
    return out, unmet


_STAGE_KINDS = ('-boost', '-unboost', '-setboost', '-clearallboost', '-clearboost', '-clearnegativeboost',
                '-clearpositiveboost', '-invertboost', '-copyboost', '-swapboost', '-restoreboost')


def witnessed(contract, use, outcome, pre_target, pre_user, move):
    """Contract entries this use WITNESSES (move_proof_contract.WITNESSES): the simulator showed the interaction's own
    effect or refusal at the instant of the move, on a use that was not a miss and not stopped by something else (pure).
    Request-start state counts only when nothing in the step's earlier lines (use['before']) changed it."""
    out = []
    T, U = use.get('target') or '', use['user']
    same = lambda ident, who: bool(who) and mc._ident_side(ident) == mc._ident_side(who) and mc._ident_name(ident) == mc._ident_name(who)
    rows = [l.split('|') for l in use['lines']]
    before = [l.split('|') for l in use.get('before', [])]
    def on(rows_, kinds, who):return [p for p in rows_ if len(p) > 2 and p[1] in kinds and same(p[2], who)]
    replaced = bool(on(before, ('switch', 'drag', 'replace', 'faint'), T)) if T else True
    reached = not (outcome['missed'] or outcome['protected'] or outcome['substitute'] or outcome['immune'])
    effects = {e['id']: e for e in mc.effects(move)}
    # The three state-refusal witnesses hold only for a DETERMINISTIC PRIMARY effect on the target (never a secondary,
    # even at 100%), and only
    # where the target did not faint on that use: a probabilistic secondary whose roll failed was never attempted, so
    # its absence says nothing about the state. Such an entry is met by an attributable mutation detection only.
    def primary(eff):return eff is not None and not eff['secondary'] and eff['on'] == 'target' and not outcome['fainted']
    for e in contract:
        kind = mc.witness_kind(e)
        if kind is None:continue
        eid = e['id']
        if kind in ('ability', 'item'):
            who = T if e['side'] == 'defender' else U
            tag = f'[from] {kind}: {e["name"]}'
            hit = any(same(p[2], who) and (tag in p or (len(p) > 3 and p[1] == f'-{kind}' and p[3] == e['name'])
                                          or (kind == 'item' and p[1] == '-enditem' and len(p) > 3 and p[3] == e['name']))
                      for p in rows if len(p) > 2)
            if hit:out.append(eid)
        elif kind == 'type:immune':
            types = [t.capitalize() for t in (pre_target or {}).get('transform', {}).get('types', [])]
            if outcome['immune'] and e['ref'] in types and not replaced:out.append(eid)
        elif kind == 'volatile:substitute':
            if outcome['substitute'] and not outcome['missed']:out.append(eid)
        elif kind == 'volatile:protect':
            if outcome['protected']:out.append(eid)
        elif kind == 'state:has-status':
            st = e['ref']
            changed = on(before, ('-curestatus', '-status', '-cureteam'), T)
            eff = effects.get(f'status:{st}')
            if not primary(eff):continue
            refused = outcome['failed'] or (outcome['hit'] and not outcome['applied'].get(eff['id']))
            if pre_target and pre_target['status'] and not changed and not replaced and reached and refused:out.append(eid)
        elif kind == 'state:has-volatile':
            v = e['ref']
            changed = on(before, ('-end', '-start'), T)
            eff = effects.get(f'volatile:{v}')
            if not primary(eff):continue
            refused = outcome['failed'] or (outcome['hit'] and not outcome['applied'].get(eff['id']))
            held = bool(((pre_target or {}).get('volatiles') or {}).get(v))
            if held and not changed and not replaced and reached and refused:out.append(eid)
        elif kind == 'state:stage-limit':
            stat = e['ref'];n = mc.target_boosts(move).get(stat, 0)
            if not primary(effects.get(f'boost:{stat}{n:+d}')):continue
            limit = -6 if n < 0 else 6
            stage = (pre_target or {}).get('boosts', [0] * 7)[mc.STATS.index(stat)] if pre_target else None
            changed = on(before, _STAGE_KINDS, T) or any(len(p) > 1 and p[1] == '-clearallboost' for p in before)
            moved = any(len(p) > 4 and p[1] in ('-boost', '-unboost') and same(p[2], T) and p[3] == stat
                        and p[4].strip() not in ('', '0') for p in rows)
            if stage == limit and n != 0 and not changed and not replaced and reached and (outcome['hit'] or outcome['failed']) and not moved:
                out.append(eid)
        elif kind == 'state:gender':
            if pre_target and pre_user:
                gu, gt = pre_user.get('gender', 0), pre_target.get('gender', 0)
                cond = (gu == gt != 0) if eid == 'state:same-gender' else (gu == 0 or gt == 0)
                if cond and not (outcome['missed'] or outcome['protected']) and (outcome['failed'] or outcome['immune']):
                    out.append(eid)
    return out


# ---------------------------------------------------------------------------------------------------- one scenario

class _Replay:
    """Simulator replies recorded on the first run of a scenario and replayed for its self-mutation runs: the
    simulator side is the same battles (same teams, tapes and choices); only the engine is mutated. A mutated run whose
    request differs from the recorded one for a live lane marks that lane MISMATCH (field: request)."""
    def __init__(self):self.calls = {}


def _run_scenario(ep, engine, showdown, metadata, scenario, move, contract, blockers, device=None, *, replay=None,
                 record=None, stop_on_mismatch=False, control=None, capture=None):
    """One scenario's lanes through both engines. Returns the scenario result with its coverage.

    ``capture`` (optional, keyword-only; None executes exactly the statements this function executed before the hook
    existed) is an observational callback for the proof-capture producer (gpu_engine/proof_capture.py). It needs the
    device leg. It is called once per real
    lane (never a padding lane) with one fresh event dict: boundary 'initial' after the initial comparison, 'step'
    after every request step the lane was compared at, 'lane_closed' when a lane live at a step was not compared there,
    and 'scenario_end' with the lane's final record. Every call is made whatever B2's diagnostic status is. Each event
    carries deep copies of the device public state and trackers (the whole host batch; ``lane`` is the row), the
    simulator reply piece of that lane (including the capture bridge's owning streams), the choices, actions and tape,
    and immutable bindings: opaque identity tokens (str) of the engine table, belief tables and B2 catalog, never the
    objects. Its mutations cannot reach the run. The callback must return exactly True; anything else fails the run."""
    lanes = scenario['lanes']
    if lanes > engine.lanes:raise ValueError('scenario lanes exceed the engine batch')
    vocab = metadata['vocabulary']
    tape_streams = _engine_tape_streams(engine)      # finding A: the engine's appended streams and ChanceInputs fields
    tape_banks = _engine_tape_banks(engine)          # W05: the optional multihit bank when the engine declares it
    if capture is not None:
        if device is None:raise ValueError('capture requires the device leg (device=...)')
        if not callable(capture):raise TypeError('capture must be callable')
        cap_jax, cap_sim0 = engine.inner.jax, [None] * lanes
        cap_token = lambda kind, x: f'{kind}:{type(x).__module__}.{type(x).__qualname__}@{id(x):x}'  # proof_capture.identity_token
        cap_bindings = MappingProxyType(dict(table_token=cap_token('table', engine.inner.table), catalog_token=cap_token('catalog', device.catalog),
                                             belief_tables_token=cap_token('belief_tables', device.belief_tables),
                                             vocabulary_sha256=hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest()))
        def cap_copy(tree):
            return None if tree is None else cap_jax.tree_util.tree_map(lambda x: np.array(x, copy=True), tree)
        def cap_emit(boundary, i, rec, step, state=None, trackers=None, **extra):
            event = dict(schema='pokezero.move_proof.capture_event.v2', boundary=boundary, scenario=scenario['name'],
                         move=scenario['move'], lane=i, lanes=lanes, engine_lanes=engine.lanes, step=step,
                         case=rec['case'], case_id=rec['case_id'], lane_status=rec['status'], live=bool(rec.get('live')),
                         lane_record=copy.deepcopy({k: v for k, v in rec.items() if k not in ('last', 'tail')}),
                         bindings=cap_bindings, state=cap_copy(state), trackers=cap_copy(trackers), **copy.deepcopy(extra))
            if capture(event) is not True:
                raise RuntimeError(f"capture callback did not acknowledge {boundary} {scenario['name']}:{i}:{step}")
    move_name = move['name']
    control_name = None if control is None else control['name']
    rec_calls = record.calls.setdefault(scenario['name'], []) if record is not None else None
    replay_calls = list(replay.calls.get(scenario['name'], [])) if replay is not None else None
    def ask(bridge, **command):
        if replay_calls is not None:
            stored_command, reply = replay_calls.pop(0)
            return stored_command, reply
        reply = bridge.ask(**command)
        if rec_calls is not None:rec_calls.append((command, reply))
        return command, reply
    orders, lane_rows, lane_sets = {}, [], []
    for lane in range(lanes):
        teams = lane_teams(scenario, lane)
        key = json.dumps(teams, sort_keys=True)
        if key not in orders:
            _, prepared = ask(showdown, cmd='prepare', teams=teams)
            if prepared['vocabulary'] != vocab:raise ValueError('probe vocabulary differs from the pool metadata')
            orders[key] = prepared
        lane_rows.append(orders[key]['rows']);lane_sets.append(orders[key]['sets'])
    rows = _stack_rows(lane_rows, engine.lanes)
    genders = [orders[json.dumps(lane_teams(scenario, l), sort_keys=True)].get('genders') for l in range(lanes)]
    engine.explicit_genders = _stack_rows(genders, engine.lanes)
    # Happiness (gen3-PV14 D): only a prepared reply that carries authored happiness sets the engine's rows; otherwise
    # None, and the engine's initial state is the one it always built (state.py:145 default 255).
    haps = [_happiness_rows(orders[json.dumps(lane_teams(scenario, l), sort_keys=True)]) for l in range(lanes)]
    if all(h is None for h in haps):
        engine.explicit_happiness = None
    else:
        if getattr(engine, 'supports_happiness', False) is not True:
            raise ValueError('HAPPINESS_UNSUPPORTED_ENGINE: authored happiness needs an engine whose initial rows carry it')
        engine.explicit_happiness = _stack_rows([h if h is not None else [[DEFAULT_HAPPINESS] * 6] * 2 for h in haps],
                                                engine.lanes)
    # The initial-coin lookup builds the same step-0 tape as the step loop (the engine's streams included): a lane force
    # on an appended stream (random_power.*, residual_ties.*) must find it in the body here too. initial_tie has its own
    # generator, so its value is the one the historical body gave.
    ties = [_random_tape(ep, scenario, i, 0, tape_streams, tape_banks)[1]['initial_tie'] for i in range(lanes)]
    snaps, audits, channels0, bridges = [None] * lanes, [None] * lanes, [None] * lanes, []
    for key, prepared in orders.items():
        members = [l for l in range(lanes) if json.dumps(lane_teams(scenario, l), sort_keys=True) == key]
        bridge = None if replay_calls is not None else (showdown if not bridges else showdown.spawn())
        _, started = ask(bridge, cmd='start', format=FORMAT, seed=[1, 2, 3, 4], cases=len(members),
                         sets=prepared['sets'], initial_ties=[ties[l] for l in members],
                         **({'device': True} if device is not None else {}),
                         **({'quick_claw_deferred': True} if any(b[0] == 'quick_claw' for b in tape_banks) else {}))
        lane_audits, lane_entries = _lane_initial_audits(started, len(members))
        for j, l in enumerate(members):
            # G6: each lane's OWN battle's start audit (effect_probe.cjs start 'audits'), never the group's aggregate
            snaps[l] = started['snapshots'][j];audits[l] = lane_audits[j]
            if device is not None:channels0[l] = started['channels'][j]
            if capture is not None:
                cap_sim0[l] = dict(snapshot=started['snapshots'][j], audit=lane_audits[j], channels=started['channels'][j],
                                   owning=started['owning'][j] if 'owning' in started else None,
                                   standing=started['standing'][j] if 'standing' in started else None,
                                   initial_entry=lane_entries[j])
        bridges.append((bridge, members))
    lane_ties = ties + [ties[0]] * (engine.lanes - lanes)
    state = engine.start_rows(rows, initial_ties=lane_ties)
    arrays, mask = engine.views(state)
    if device is not None:
        dev = device.dev
        pstate, trackers = engine.start_public_rows(rows, initial_ties=lane_ties)
        initial_equal = dev.trees_equal(state, pstate)
        device.reset([0, 1] * engine.lanes)
        device.feed([c for i in range(lanes) for c in channels0[i]] + [None] * (2 * (engine.lanes - lanes)))
        host_trackers, host_b2 = engine.inner.jax.device_get(trackers), device.b2.host()
        host_state = engine.inner.jax.device_get(pstate)
    unmapped, roles, outcome_kinds = Counter(), Counter(), Counter()
    lane_cov = [mc.new_coverage() for _ in range(lanes)]   # merged at the end from the lanes that end EXACT only
    recs = []
    for i in range(lanes):
        initial_random = [e for e in audits[i] if e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED')]
        d, gaps = _split_gaps(_compare_full(ep, engine, ep.lane_view(arrays, i), snaps[i], vocab, mask[i], unmapped))
        case = _lane_case(scenario, i)
        rec = dict(lane=i, case=case['label'] if case else None, case_id=f"{scenario['name']}:{i}", status=None, steps=0, uses=0, first_divergence=None,
                   live=True, last=None, tail=snaps[i]['log_tail'])
        if initial_random:rec.update(status='UNRESOLVED_INITIAL_CHANCE', live=False, detail=initial_random[:3])
        elif d:rec.update(status='INITIAL_MISMATCH', live=False, first_divergence=dict(step='initial', diffs=d))
        elif gaps:rec.update(status=SIDE_DURATION_GAP, live=False, detail=dict(step='initial', gaps=gaps))
        if device is not None:
            rec['device'] = dict(status=None, state_equal=initial_equal, steps_compared=0, steps=[], refusal=None, numeric=0)
            if rec['live']:device.compare(scenario, rec, 'initial', host_trackers, host_b2, i, vocab, channels0[i], state=host_state)
        if capture is not None:
            cap_emit('initial', i, rec, 'initial', state=host_state, trackers=host_trackers, state_equal=bool(initial_equal),
                     simulator=cap_sim0[i], b2_status=rec['device']['status'])
        recs.append(rec)
    truncated = 0
    # G2: per lane, every request's choice record (CHOICE_RECORD_SCHEMA) and every battle-selected drag (DRAG_RECORD),
    # in step order; returned as the scenario result's choice_log and carried by each capture event.
    choice_logs = [[] for _ in range(lanes)]
    mixed_order_steps = 0     # device leg: compared steps whose lanes differ in which side moved first
    multihit_uses = []        # W05: per-hit attribution of every multi-hit use (effect_probe.multihit_attribution)
    for step in range(scenario['steps']):
        if not any(r['live'] for r in recs):break
        if stop_on_mismatch and any(r['status'] in ('MISMATCH', 'INITIAL_MISMATCH') for r in recs):break
        pending = np.asarray(state.pending_residual);active = np.asarray(state.active)
        tapes, auxes, actions, choices = [], [], [], []
        step_choice_recs = [None] * lanes
        for i in range(lanes):
            body, aux = _random_tape(ep, scenario, i, step, tape_streams, tape_banks)
            if pending[i] and recs[i]['last'] is not None:
                body, aux = recs[i]['last'][0], dict(recs[i]['last'][1], entry_ties=aux['entry_ties'])
            else:recs[i]['last'] = (body, aux)
            if 'quick_claw' in body:body = ep.kept_quick_claw(body, state, i)
            tapes.append(_wire_tape(ep, scenario, i, step, body, aux, pending[i]))
            auxes.append(aux)
            sets = lane_sets[i]
            ch, step_choice_recs[i] = ['', ''], None
            if recs[i]['live']:
                try:
                    made = [_driver_choice(scenario, i, step, s, snaps[i]['sides'][s],
                                           list(sets[s][snaps[i]['sides'][s]['active']]['moves'])
                                           if snaps[i]['sides'][s]['active'] is not None else [], party=sets[s])
                            for s in range(2)]
                    ch = [m[0] for m in made];step_choice_recs[i] = [m[1] for m in made]
                    choice_logs[i].extend(step_choice_recs[i])
                except _DriverRefusal as e:
                    # a named refusal before the step: the lane is not stepped and never falls to the seeded policy
                    recs[i].update(status=DRIVER_REFUSED, live=False,
                                   detail=dict(step=step, code=e.code, error=str(e)[:400]))
            choices.append(ch);actions.append([ep.engine_action(ch[s], int(active[i, s])) for s in range(2)])
        for _ in range(lanes, engine.lanes):tapes.append(tapes[0]);auxes.append(auxes[0]);actions.append(actions[0])
        live = [r['live'] for r in recs]
        if any(a < 0 for i, row in enumerate(actions[:lanes]) if live[i] for a in row):
            raise RuntimeError('policy produced an invalid engine action')
        actions = [[max(0, a) for a in row] for row in actions]
        results, request_ok = [None] * lanes, [True] * lanes
        for bridge, members in bridges:
            command = dict(cmd='step', tapes=[tapes[l] for l in members], choices=[choices[l] for l in members],
                           live=[live[l] for l in members])
            sent, reply = ask(bridge, **command)
            for j, l in enumerate(members):
                results[l] = reply['results'][j]
                if replay_calls is not None and live[l] and (sent['tapes'][j] != tapes[l] or sent['choices'][j] != choices[l]
                                                            or not sent['live'][j]):
                    request_ok[l] = False
        result = engine.advance(state, actions, tapes, auxes);state = result.state
        arrays, mask = engine.views(state);invalid = np.asarray(result.invalid_actions)
        compared = []
        if device is not None:
            public = engine.advance_public(pstate, trackers, actions, tapes, auxes)
            pstate, trackers = public.step.state, public.trackers
            step_equal = (dev.trees_equal(result.state, pstate) and dev.trees_equal(result.invalid_actions, public.step.invalid_actions)
                          and dev.trees_equal(result.placeholder_moves, public.step.placeholder_moves))
            device.feed([c for i in range(lanes) for c in (results[i]['channels'] if live[i] else [None, None])]
                        + [None] * (2 * (engine.lanes - lanes)))
            host_trackers, host_b2 = engine.inner.jax.device_get(trackers), device.b2.host()
        for i, rec in enumerate(recs):
            if not live[i]:continue
            if not request_ok[i]:
                rec.update(status='MISMATCH', live=False, first_divergence=dict(step=step, diffs=[dict(field='request')]));continue
            sd = results[i]
            step_rolls = {0: {}, 1: {}}       # the simulator's audited draws with their thresholds, by seat
            for e in sd['audit']:
                if e['kind'] == 'COUPLED':
                    roles[e['role']] += 1;lane_cov[i]['roles'][e['role']] += 1
                    if e.get('side') in (0, 1):step_rolls[e['side']][e['role']] = (e.get('raw'), e.get('threshold'))
            unresolved = [e for e in sd['audit'] if e['kind'] == 'UNRESOLVED']
            if unresolved:rec.update(status='UNRESOLVED', live=False, detail=dict(step=step, unresolved=unresolved[:3], choices=choices[i]));continue
            if sd['error']:rec.update(status='SHOWDOWN_ERROR', live=False, detail=dict(step=step, error=sd['error'][:400], choices=choices[i]));continue
            if invalid[i]:rec.update(status='ENGINE_INVALID_ACTION', live=False, detail=dict(step=step, choices=choices[i]));continue
            fresh, cut = new_lines(rec['tail'], sd['snapshot']['log_tail']);truncated += cut
            sd['_fresh'] = fresh
            rec['tail'] = sd['snapshot']['log_tail']
            # W05 (ruling Q6): the per-hit attribution of this step's multi-hit uses, by nonce, seat and hit. Only rows a
            # bank-carrying tape tags are read (none on a K tape), so a K run is unchanged; a failed attribution stops the
            # lane as UNRESOLVED (a coupling the tape cannot vouch for), never a pass.
            mh_uses, mh_problems = ep.multihit_attribution(sd['audit'], fresh)
            multihit_uses.extend(dict(lane=i, step=step, **u) for u in mh_uses)
            if mh_problems:
                rec.update(status='UNRESOLVED', live=False, detail=dict(step=step, multihit_attribution=mh_problems[:6],
                                                                        choices=choices[i]));continue
            problems = _check_switches(step, step_choice_recs[i], sd, fresh, lane_sets[i], choice_logs[i],
                                       device=device is not None)
            if problems:
                rec.update(status=DRIVER_REFUSED, live=False, detail=dict(step=step, code=problems[0][0],
                           problems=[dict(code=c, detail=d) for c, d in problems[:6]], choices=choices[i]));continue
            pre = snaps[i]
            case = _lane_case(scenario, i)
            rec['step_uses'] = []
            for name, is_control in ((move_name, False), (control_name, True)):
                if name is None:continue
                for use in mc.parse_uses(fresh, name):
                    us, ts = mc._ident_side(use['user']), mc._ident_side(use['target']) if use['target'] else None
                    uk = _slot_of(lane_sets[i][us], use['user']) if us is not None else None
                    tk = _slot_of(lane_sets[i][ts], use['target']) if ts is not None else None
                    if ts is None and us is not None and move['target'] != 'self':
                        # a field move meets the foe on the field; a move into a Substitute that fails prints no target
                        # (|move|U|Leer||[still] then -fail on the user)
                        ts = 1 - us;tk = pre['sides'][ts]['active']
                    pre_user = pre['sides'][us]['mons'][uk] if uk is not None else None
                    pre_target = pre['sides'][ts]['mons'][tk] if tk is not None else None
                    out = mc.classify_use(use, control if is_control else move, pre_target, pre_user, blockers)
                    rolls = step_rolls.get(us, {}) if us is not None else {}
                    sec = (tapes[i].get('secondary') or [None, None])[us] if us is not None else None
                    met, unmet = encounters(contract, use, out, pre_target, pre_user, control=is_control, move=move,
                                            rolls=rolls, sec_draw=sec)
                    if is_control:
                        for eid in met:lane_cov[i]['entries'].setdefault(eid, Counter())['encountered'] += 1
                        continue
                    rec['uses'] += 1
                    mon = lambda m: dict(ability=(m or {}).get('transform', {}).get('ability', ''), item=(m or {}).get('item', ''),
                                         types=[x.capitalize() for x in (m or {}).get('transform', {}).get('types', [])])
                    rec['step_uses'].append(dict(user=[us, uk], target=[ts, tk], user_mon=mon(pre_user), target_mon=mon(pre_target)))
                    label = case['label'] if case and case.get('threshold') and us == 0 else None
                    obs = []
                    for kind in ('accuracy', 'secondary'):
                        raw, thr = rolls.get(kind, (None, None))
                        if raw is not None and thr is not None and case:
                            result = (('miss' if out['missed'] else 'hit') if kind == 'accuracy'
                                      else 'applied' if any(out['applied'].values()) else 'not_applied')
                            obs.append(f'{case["label"]}|{kind}|{raw}|{thr}|{result}')
                    mc.add_use(lane_cov[i], out, label, met, unmet, rolls=obs,
                               witnessed=witnessed(contract, use, out, pre_target, pre_user, move))
                    for k in ('missed', 'protected', 'immune', 'failed', 'substitute', 'hit', 'crit'):
                        outcome_kinds[k] += out[k]
            snaps[i] = sd['snapshot'];rec['steps'] += 1;compared.append(i)
            d, gaps = _split_gaps(_compare_full(ep, engine, ep.lane_view(arrays, i), sd['snapshot'], vocab, mask[i], unmapped))
            if d and all(x.get('deferred') for x in d):
                # only a documented difference class: kept, attributed, and the lane goes on being compared
                rec.setdefault('deferred', dict(cls=d[0]['deferred'], step=step, diffs=d, showdown_lines=fresh));d = []
            if d:
                rec.update(status='MISMATCH', live=False, first_divergence=dict(step=step, choices=choices[i],
                           engine_actions=actions[i], tape=tapes[i], diffs=d, showdown_lines=fresh,
                           uses=rec['step_uses']));continue
            if gaps:
                # a boundary the comparison cannot complete: neither proving nor failing (state_verdict HARNESS_GAP)
                rec.update(status=SIDE_DURATION_GAP, live=False, detail=dict(step=step, gaps=gaps, choices=choices[i]));continue
            if sd['snapshot']['ended'] or bool(arrays['done'][i]):rec['live'] = False
        if device is not None:
            first = set()
            for i in compared:
                movers = [mc._ident_side(x.split('|')[2]) for x in results[i].get('_fresh', []) if x.startswith('|move|')]
                if movers:first.add(movers[0])
            mixed_order_steps += len(first) == 2
            for i, rec in enumerate(recs):
                if not live[i]:continue
                rec['device']['state_equal'] &= step_equal
                if i in compared and rec['device']['status'] is None:
                    device.compare(scenario, rec, step, host_trackers, host_b2, i, vocab, results[i]['channels'])
        if capture is not None:
            cap_state = cap_jax.device_get(pstate)
            for i, rec in enumerate(recs):
                if not live[i]:continue
                cap_emit('step' if i in compared else 'lane_closed', i, rec, step, state=cap_state, trackers=host_trackers,
                         state_equal=bool(step_equal), simulator=results[i], choices=choices[i], actions=actions[i],
                         tape=tapes[i], request_ok=request_ok[i], b2_status=rec['device']['status'], log_tail_truncations=truncated,
                         choice_records=[x for x in choice_logs[i] if x['step'] == step])
    for bridge, _ in bridges[1:]:
        if bridge is not None:bridge.close()
    for rec in recs:
        if rec['status'] is None:rec['status'] = 'DEFERRED:' + rec['deferred']['cls'] if rec.get('deferred') else 'EXACT'
        for key in ('live', 'last', 'tail'):rec.pop(key)
        rec.pop('step_uses', None)
        if device is not None:
            d = rec['device']
            if not d['state_equal']:d['status'] = 'STATE_DIVERGED'
            elif d['status'] is None:
                d['status'] = ('NOT_COMPARED' if not d['steps_compared']
                               else 'MISMATCH' if any(x['diffs'] for x in d['steps']) else 'EXACT')
            elif d['status'] == 'B2_LIMIT' and any(x['diffs'] for x in d['steps']):d['status'] = 'MISMATCH'
            d['discrepancies'] = [x for x in d['steps'] if x['diffs']]     # complete: every step, field and channel
            d['steps'] = len(d['steps'])
    if capture is not None:
        for i, rec in enumerate(recs):cap_emit('scenario_end', i, rec, None, b2_status=rec['device']['status'], log_tail_truncations=truncated,
                                               choice_log=choice_logs[i])
    # Coverage only from lanes compared exactly to their end: a DEFERRED (CC-FAINT, TRACE-FAINT), unresolved, errored
    # or failed lane contributes nothing toward a requirement.
    cov = exact_lane_coverage(lane_cov, [r['status'] for r in recs])
    counts = Counter(r['status'] for r in recs)
    device_counts = dict(Counter(r['device']['status'] for r in recs)) if device is not None else None
    return dict(name=scenario['name'], lanes=lanes, steps=scenario['steps'],
                cases=[dict(label=c['label'], entries=c['entries'], force=c['force'],
                            leads=[t[0]['species'] + '/' + t[0]['ability'] + ('/' + t[0]['item'] if t[0]['item'] else '')
                                   for t in c['teams']]) for c in scenario.get('lane_cases', [])],
                status_counts=dict(counts), requests_compared=sum(r['steps'] for r in recs),
                uses=sum(r['uses'] for r in recs), outcome_kinds=dict(outcome_kinds), coverage=cov,
                coupled_roles=dict(roles), device=device_counts, device_mixed_order_steps=mixed_order_steps,
                device_not_exact=[dict(lane=r['lane'], case=r['case'], **{k: r['device'][k] for k in
                                       ('status', 'state_equal', 'refusal', 'discrepancies')})
                                  for r in recs if device is not None and r['device']['status'] != 'EXACT'],
                unmapped_volatiles=dict(unmapped), log_tail_truncations=truncated,
                not_exact=[r for r in recs if r['status'] != 'EXACT'],
                choice_log=dict(schema=CHOICE_LOG_SCHEMA, script_fallback=scenario.get('script_fallback'),
                                lanes=[list(x) for x in choice_logs]),
                **({'multihit_attribution': multihit_uses} if multihit_uses else {}))


def scenario_uses(results):
    """{scenario name: uses counted in its exact lanes only} for the per-scenario execution requirement (pure)."""
    return {r['name']: r['coverage']['uses'] for r in results}


def exact_lanes(results):
    """{scenario name: lane indices whose unmutated comparison was EXACT to its end} (pure)."""
    return {r['name']: (set() if set(r['status_counts']) - {'EXACT'} and not r.get('not_exact') else
                        {k for k in range(r['lanes'])} - {x['lane'] for x in r.get('not_exact', [])}) for r in results}


def exact_lane_coverage(lane_cov, statuses):
    """The scenario's coverage: the merge of the lanes whose comparison ran exactly to its end (pure)."""
    return mc.merge_coverage([c for c, s in zip(lane_cov, statuses) if s == 'EXACT'])


def _stack_rows(lane_rows, total):
    """Per-lane rows for the engine batch (padding lanes repeat lane 0)."""
    return [lane_rows[i] if i < len(lane_rows) else lane_rows[0] for i in range(total)]


CHOICE_LOG_SCHEMA = 'pokezero.move_proof.choice_log.v1'
DRAG_RECORD_SCHEMA = 'pokezero.move_proof.drag_record.v1'
INITIAL_ENTRY_SCHEMA = 'pokezero.initial_entry.v1'        # effect_probe.cjs initialEntry


def _happiness_rows(prepared):
    """The engine's happiness rows [[6 ints] x 2] for one prepared reply, or None when the reply carries no authored
    happiness (effect_probe.cjs prepare emits the key only then) (pure). A member without happiness is
    DEFAULT_HAPPINESS, as sim/pokemon.ts:363 builds it; a value outside exact int 0..255 (bool refused) is refused."""
    hap = prepared.get('happiness')
    if hap is None:return None
    if type(hap) is not list or len(hap) != 2:raise ValueError('HAPPINESS_SHAPE: prepared happiness must be two teams')
    out = []
    for side, team in enumerate(hap):
        if type(team) is not list or not 1 <= len(team) <= 6:
            raise ValueError(f'HAPPINESS_SHAPE: side {side} happiness must list 1..6 members')
        row = []
        for k, v in enumerate(team):
            if v is None:row.append(DEFAULT_HAPPINESS)
            elif type(v) is int and 0 <= v <= 255:row.append(v)
            else:raise ValueError(f'HAPPINESS_DOMAIN: side {side} member {k}: {v!r} is not an int 0..255')
        out.append(row + [DEFAULT_HAPPINESS] * (6 - len(row)))
    return out


def _lane_initial_audits(started, cases):
    """([audit rows] per battle, [initial entry] per battle) from one start reply (pure). G6: the bridge partitions its
    start audit by battle ('audits'); a reply without a per-battle partition of the right length is refused, never
    replaced by the group's aggregate 'audit'."""
    audits, entries = started.get('audits'), started.get('initial_entry')
    if type(audits) is not list or len(audits) != cases or any(type(a) is not list for a in audits):
        raise ValueError(f'INITIAL_AUDIT_NOT_LANE_LOCAL: start reply has no per-battle audits for {cases} battles')
    if type(entries) is not list or len(entries) != cases or any(
            type(e) is not dict or e.get('schema') != INITIAL_ENTRY_SCHEMA for e in entries):
        raise ValueError(f'INITIAL_ENTRY_MISSING: start reply has no per-battle initial entry for {cases} battles')
    return audits, entries


def _entry_slots(sets_side, device):
    """{protocol name: original party slot} for one side's prepared sets, only for names that resolve to ONE member
    (pure). Device mode shows a repeated species' later members as effect_probe.cjs nicknamed() names them."""
    seen, names = Counter(), defaultdict(set)
    for k, s in enumerate(sets_side):
        sp = s['species'];seen[sp] += 1
        if device and seen[sp] > 1:cands = {f'{sp}{seen[sp]}'}
        else:cands = {x for x in (s.get('name'), sp, sp.split('-')[0]) if x}
        for c in cands:names[c].add(k)
    return {n: next(iter(ks)) for n, ks in names.items() if len(ks) == 1}


def _check_switches(step, step_recs, result, fresh, sets, log, *, device=False):
    """G2's after-step validation of one lane (mutates the step's choice records and appends drag records to `log`).
    Returns [(code, detail)] problems (empty: none). Checks: each answered request's kind against the simulator's own
    standing request (detector.requests); each submitted switch against the bridge's translation (detector.pre team
    permutation -> detector.actions) and the step's switch line; after every switch, drag or replacement line, the
    snapshot's active member and its request mask (every legal bench bit is a living non-active member). A drag (the
    battle's own random or forced selection) is recorded, never treated as a choice."""
    problems = []
    det = result.get('detector')
    if type(det) is not dict or type(det.get('requests')) is not dict or type(det.get('actions')) is not dict:
        # both bridges always send it (effect_probe.cjs / proof_capture_bridge.cjs step); without it nothing is checked
        return [('DETECTOR_MISSING', 'the step result carries no detector requests/actions to validate the choices')]
    actions, requests = det['actions'], det['requests']
    pre_sides = (det.get('pre') or {}).get('sides') or []
    snap, audit = result['snapshot'], result.get('audit') or []
    entries = {0: [], 1: []}
    for line in fresh:
        p = line.split('|')
        if len(p) > 2 and p[1] in ('switch', 'drag', 'replace'):
            s = mc._ident_side(p[2])
            if s in (0, 1):
                name = p[2].split(': ', 1)[1] if ': ' in p[2] else p[2]
                entries[s].append((p[1], _entry_slots(sets[s], device).get(name), p[2]))
    for rec in step_recs or ():
        s = rec['side']
        rec['bridge_choice'] = actions.get(f'p{s + 1}')
        req = requests.get(f'p{s + 1}')
        actual = ('unasked' if not req or req.get('wait') else
                  'forced_replacement' if any(req.get('forceSwitch') or ()) else 'move_or_switch')
        if actual != rec['request']:
            problems.append(('REQUEST_KIND_DISAGREES', f'side {s}: mask gives {rec["request"]}, simulator request {actual}'))
        res = rec['resolved']
        if not res or res['kind'] != 'switch':continue
        team = pre_sides[s].get('team') if s < len(pre_sides) and type(pre_sides[s]) is dict else None
        parts = (team.split(',') if ',' in team else list(team)) if type(team) is str else []
        want = f'switch {int(parts[res["party_slot"]])}' if res['party_slot'] < len(parts) else None
        if want is None or rec['bridge_choice'] != want:
            problems.append(('SWITCH_TRANSLATION_MISMATCH', f'side {s}: party slot {res["party_slot"] + 1} should be '
                                                            f'{want!r}, the simulator received {rec["bridge_choice"]!r}'))
        mine = [e for e in entries[s] if e[0] == 'switch']
        rec['executed'] = bool(mine) and mine[0][1] == res['party_slot']
        if mine and mine[0][1] is None:
            problems.append(('SWITCH_IDENT_AMBIGUOUS', f'side {s}: {mine[0][2]!r} names no unique party member'))
        elif mine and mine[0][1] != res['party_slot']:
            problems.append(('SWITCH_WRONG_MEMBER', f'side {s}: submitted party slot {res["party_slot"] + 1}, '
                                                    f'{mine[0][2]!r} entered'))
        elif not mine and rec['source'] == 'script':
            problems.append(('SCRIPTED_SWITCH_NOT_EXECUTED', f'side {s}: party slot {res["party_slot"] + 1} never entered'))
    for s in (0, 1):
        if not entries[s]:continue
        side = snap['sides'][s]
        _, slot, ident = entries[s][-1]
        if slot is not None and side['active'] != slot:
            problems.append(('ACTIVE_DISAGREES', f'side {s}: last entry {ident!r} is party slot {slot + 1}, '
                                                 f'the simulator active is {side["active"]}'))
        bench = [k for k in range(6) if k != side['active']]
        for j in range(5):
            if not side['mask'][4 + j]:continue
            k = bench[j]
            if k >= len(side['mons']) or side['mons'][k]['hp'] <= 0 or side['mons'][k]['fainted']:
                problems.append(('MASK_DISAGREES', f'side {s}: bench bit {j} offers party slot {k + 1}, not a living member'))
        for kind, slot, ident in entries[s]:
            if kind != 'drag':continue
            selection = ('inert_single_candidate' if any(a.get('kind') == 'INERT_FORCED_SWITCH' for a in audit)
                         else 'coupled_phazing' if any(a.get('kind') == 'COUPLED' and a.get('role') == 'phazing'
                                                       and a.get('side') == 1 - s for a in audit)
                         else 'unattributed')
            log.append(dict(schema=DRAG_RECORD_SCHEMA, step=step, side=s, kind='battle_selected_drag', party_slot=slot,
                            ident=ident, selection=selection))
    return problems


# ---------------------------------------------------------------------------------------------------- self-mutation

def _mutation_targets(table, metadata, move_id, contract, policy, move=None):
    check_policy(policy)
    if type(move_id) is not str or not move_id.strip():
        raise ValueError(f'move_id must be a non-empty exact str, got {move_id!r}')
    if type(metadata) is not dict or type(metadata.get('vocabulary')) is not dict:
        raise ValueError('metadata must be an exact dict with an exact dict vocabulary')
    vocab = metadata['vocabulary']
    for vk, vv in vocab.items():
        if type(vk) is not str or not mc._is_exact_type(vv, list, tuple) or any(type(n) is not str for n in vv):
            raise ValueError(f'metadata.vocabulary[{vk!r}] must map exact str to list/tuple of exact str')
    _check_contract_entries(contract, 'mutation_targets.contract')
    if move is not None:
        _check_move(move, 'mutation_targets.move')
        if move['id'] != move_id:
            raise ValueError(f'move id {move["id"]!r} does not match move_id {move_id!r}')
    if table is None:
        raise ValueError('table must not be None')
    import jax
    sizes = {k: len(vocab[k]) for k in ('moves', 'abilities', 'items', 'types', 'species') if k in vocab}
    unique = {k: n for k, n in sizes.items() if list(sizes.values()).count(n) == 1}
    flat, _ = jax.tree_util.tree_flatten_with_path(table)
    leaves = [(jax.tree_util.keystr(p), np.asarray(x)) for p, x in flat if hasattr(x, 'shape')]
    exempt = {(x.entry, x.leaf): x.reason for x in policy.exemptions if x.move == move_id}
    out = []
    def axis0(kind):return [(p, x) for p, x in leaves if kind in unique and x.ndim >= 1 and x.shape[0] == unique[kind]]
    def emit(eid, ls, note=None):
        if not ls:out.append(dict(entry=eid, leaf=None, leaves=[], note=note or 'no table leaf differs from the empty row: code-driven'));return
        for leaf in ls:
            name = f'{leaf[0]}[{leaf[1]}]'
            why = exempt.get((eid, name)) or exempt.get((eid, '*')) or _leaf_excluded(policy, eid, leaf[0])
            out.append(dict(entry=eid, leaf=name, leaves=[leaf], blocking=why is None, exempt=why))
    for e in contract:
        idx_kind = {'ability': 'abilities', 'item': 'items'}.get(e['kind'])
        if idx_kind:
            names = vocab[idx_kind]
            if e['ref'] not in names:emit(e['id'], [], 'not in the vocabulary');continue
            k = names.index(e['ref'])
            emit(e['id'], [(p, k, x[0].copy()) for p, x in axis0(idx_kind) if not np.array_equal(x[k], x[0])])
        elif e['kind'] == 'type' and 'types' in unique:
            t = vocab['types'].index(e['ref'].lower()) if e['ref'].lower() in vocab['types'] else None
            if t is None:emit(e['id'], [], 'type not in the vocabulary');continue
            nt, last, ls = unique['types'], e['id'].split(':')[-1], []
            if last == 'immune':
                # the one chart cell: the move's type attacking the holder's type, to the chart's neutral value
                mt = vocab['types'].index(e.get('move_type', '').lower()) if e.get('move_type', '').lower() in vocab['types'] else None
                for p, x in leaves:
                    if mt is not None and x.ndim == 2 and x.shape == (nt, nt) and x[mt, t] != _neutral(x):
                        ls.append((p, (mt, t), _neutral(x)))
            elif last in ('sandstorm', 'hail'):
                # the weather's own tables: per-type immunity rows and scalar type ids under .weather
                ls += [(p, t, x[0].copy()) for p, x in axis0('types') if p.startswith('.weather.') and not np.array_equal(x[t], x[0])]
                ls += [(p, (), np.asarray(0, x.dtype)) for p, x in leaves if p.startswith('.weather.') and x.ndim == 0
                       and np.issubdtype(x.dtype, np.integer) and int(x) == t]
            else:
                # a status the type cannot take: the status x type tables' column of that type
                ls += [(p, (slice(None), t), x[:, 0].copy()) for p, x in leaves
                       if x.ndim == 2 and x.shape[1] == nt and x.shape[0] != nt and not np.array_equal(x[:, t], x[:, 0])]
            emit(e['id'], ls)
    _void_unbacked_leaf_exclusions(out, policy)
    if 'moves' in unique:
        m = vocab['moves'].index(move_id)
        selected_rows = _effective_row_exclusions(policy, move, contract) if move is not None else MappingProxyType({})
        for p, x in axis0('moves'):
            row = x[m]
            if not np.any(row):continue
            name = p.rsplit('.', 1)[-1].split('[')[0]
            if x.dtype == bool:new = ~row
            elif name == 'type' and 'types' in vocab:
                # a type of the other Gen 3 class (physical <-> special), so Hustle, Thick Fat and STAB can tell
                current = vocab['types'][int(row)] if row.ndim == 0 else ''
                new = np.asarray(vocab['types'].index('fire' if current.capitalize() in mc.PHYSICAL_TYPES else 'normal'), x.dtype)
            elif name == 'accuracy':new = np.asarray(50 if int(np.max(row)) >= 100 else 100, x.dtype) + 0 * row
            elif name == 'status':new = (row % 6) + 1          # another non-volatile status (1..6)
            elif name == 'priority':new = np.where(row != 0, 0, 1).astype(x.dtype)
            elif name == 'chance':new = np.where(row >= 100, 50, np.minimum(100, row * 2 + 1)).astype(x.dtype)
            elif np.issubdtype(x.dtype, np.integer):
                # another value the leaf already holds (inside its domain); removal (0) only when it holds none: a
                # count of 1 mutated to 0 can mean the same thing (damage_moves.hits: 1 and 0 are both one hit)
                others = [v for v in np.unique(x) if v != 0 and not np.array_equal(v + 0 * row, row)]
                new = np.asarray(others[0], x.dtype) + 0 * row if others else np.zeros_like(row)
            else:new = row * 1.5 + 1
            sel = selected_rows.get(p)
            why = None if sel is None else f'{sel.when}: {sel.reason}'
            out.append(dict(entry=f'row {p}', leaf=f'{p}[{m}]', leaves=[(p, m, new)], blocking=why is None, exempt=why))
    return out


def _neutral(chart):
    """The type chart's neutral value (its most common cell)."""
    vals, freq = np.unique(chart, return_counts=True)
    return vals[np.argmax(freq)]


POLICY_PATH = Path(__file__).with_name('move_proof_policy.json')
POLICY_SHA256 = '90f2a8f775e6f2c676aacccbfc28a851a2812118c04e7d57a63f975ad02a6e66'
POLICY_SCHEMA = 'pokezero.move_proof.policy.v1'
ROW_EXCLUSION_RESOLUTION = 'first_match_wins'
POLICY_KEYS = frozenset({'schema', 'note', 'exemptions', 'row_exclusions', 'handled', 'leaf_exclusions',
                         'conditional_exemptions'})
EXEMPTION_KEYS = frozenset({'move', 'entry', 'leaf', 'reason', 'scope'})
ROW_EXCLUSION_KEYS = frozenset({'row', 'when', 'reason'})
HANDLED_KEYS = frozenset({'move', 'scope', 'handler', 'requires', 'reason'})
LEAF_EXCLUSION_KEYS = frozenset({'entry_prefix', 'leaf', 'requires_blocking_leaf', 'covered_by', 'reason'})
CONDITIONAL_EXEMPTION_KEYS = frozenset({'entry_prefix', 'rule', 'reason'})
CONDITIONAL_RULES = frozenset({'same_current_type'})

# Gen 3 Status moves that invoke another move: never ordinary non-damaging Status moves under status_no_damage.
CALLER_MOVES = frozenset({'sleeptalk', 'metronome', 'naturepower', 'assist', 'mirrormove'})
ROW_CONDITION_KEYS = frozenset({'always', 'not_foe_targeting', 'always_hits', 'fixed_damage',
                                'no_wonder_guard_entry', 'status_no_damage'})


def _rc_always(move, contract):
    return True


def _rc_not_foe_targeting(move, contract):
    return not mc.foe_targeting(move)


def _rc_always_hits(move, contract):
    return move['accuracy'] is True


def _rc_fixed_damage(move, contract):
    return move['damage'] is not None or bool(move['ohko'])


def _rc_no_wonder_guard_entry(move, contract):
    return all(e['id'] != 'ability:wonderguard:defender' for e in contract)


def _rc_status_no_damage(move, contract):
    # an ordinary non-damaging Status move: Status category, no base power, no fixed or OHKO damage, not a caller move,
    # and no simulator handler that computes damage or power (a handler-driven or calling Status move is never covered)
    return (move['category'] == 'Status' and not move.get('basePower')
            and move.get('damage') is None and not move.get('ohko')
            and move.get('id') not in CALLER_MOVES
            and not any(n in ('damageCallback', 'basePowerCallback', 'onModifyMove')
                        for ns in (move.get('fns') or {}).values() for n in ns))


_ROW_CONDITION_PREDICATES = MappingProxyType({
    'always': _rc_always,
    'not_foe_targeting': _rc_not_foe_targeting,
    'always_hits': _rc_always_hits,
    'fixed_damage': _rc_fixed_damage,
    'no_wonder_guard_entry': _rc_no_wonder_guard_entry,
    'status_no_damage': _rc_status_no_damage,
})


class ExemptionEntry(mc._CheckedTuple):
    __slots__ = ()
    _fields = ('move', 'entry', 'leaf', 'reason', 'scope')

    @classmethod
    def _validate(cls, v):
        return _check_exemption(v)

    @property
    def move(self):
        _check_exemption(self)
        return tuple.__getitem__(self, 0)

    @property
    def entry(self):
        _check_exemption(self)
        return tuple.__getitem__(self, 1)

    @property
    def leaf(self):
        _check_exemption(self)
        return tuple.__getitem__(self, 2)

    @property
    def reason(self):
        _check_exemption(self)
        return tuple.__getitem__(self, 3)

    @property
    def scope(self):
        _check_exemption(self)
        return tuple.__getitem__(self, 4)


ExemptionEntry._exact_cls = ExemptionEntry


class RowExclusionEntry(mc._CheckedTuple):
    __slots__ = ()
    _fields = ('row', 'when', 'reason')

    @classmethod
    def _validate(cls, v):
        return _check_row_exclusion(v)

    @property
    def row(self):
        _check_row_exclusion(self)
        return tuple.__getitem__(self, 0)

    @property
    def when(self):
        _check_row_exclusion(self)
        return tuple.__getitem__(self, 1)

    @property
    def reason(self):
        _check_row_exclusion(self)
        return tuple.__getitem__(self, 2)


RowExclusionEntry._exact_cls = RowExclusionEntry


class HandledEntry(mc._CheckedTuple):
    __slots__ = ()
    _fields = ('move', 'scope', 'handler', 'requires', 'reason')

    @classmethod
    def _validate(cls, v):
        return _check_handled(v)

    @property
    def move(self):
        _check_handled(self)
        return tuple.__getitem__(self, 0)

    @property
    def scope(self):
        _check_handled(self)
        return tuple.__getitem__(self, 1)

    @property
    def handler(self):
        _check_handled(self)
        return tuple.__getitem__(self, 2)

    @property
    def requires(self):
        _check_handled(self)
        return tuple.__getitem__(self, 3)

    @property
    def reason(self):
        _check_handled(self)
        return tuple.__getitem__(self, 4)


HandledEntry._exact_cls = HandledEntry


class LeafExclusionEntry(mc._CheckedTuple):
    __slots__ = ()
    _fields = ('entry_prefix', 'leaf', 'requires_blocking_leaf', 'covered_by', 'reason')

    @classmethod
    def _validate(cls, v):
        return _check_leaf_exclusion_shape(v)

    @property
    def entry_prefix(self):
        _check_leaf_exclusion_shape(self)
        return tuple.__getitem__(self, 0)

    @property
    def leaf(self):
        _check_leaf_exclusion_shape(self)
        return tuple.__getitem__(self, 1)

    @property
    def requires_blocking_leaf(self):
        _check_leaf_exclusion_shape(self)
        return tuple.__getitem__(self, 2)

    @property
    def covered_by(self):
        _check_leaf_exclusion_shape(self)
        return tuple.__getitem__(self, 3)

    @property
    def reason(self):
        _check_leaf_exclusion_shape(self)
        return tuple.__getitem__(self, 4)


LeafExclusionEntry._exact_cls = LeafExclusionEntry


class ConditionalExemptionEntry(mc._CheckedTuple):
    __slots__ = ()
    _fields = ('entry_prefix', 'rule', 'reason')

    @classmethod
    def _validate(cls, v):
        return _check_conditional_exemption(v)

    @property
    def entry_prefix(self):
        _check_conditional_exemption(self)
        return tuple.__getitem__(self, 0)

    @property
    def rule(self):
        _check_conditional_exemption(self)
        return tuple.__getitem__(self, 1)

    @property
    def reason(self):
        _check_conditional_exemption(self)
        return tuple.__getitem__(self, 2)


ConditionalExemptionEntry._exact_cls = ConditionalExemptionEntry


class MoveProofPolicy(mc._CheckedTuple):
    __slots__ = ()
    _fields = ('schema', 'note', 'exemptions', 'row_exclusions', 'handled', 'leaf_exclusions', 'conditional_exemptions')

    @classmethod
    def _validate(cls, v):
        return _check_policy_shape(v)

    @property
    def schema(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 0)

    @property
    def note(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 1)

    @property
    def exemptions(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 2)

    @property
    def row_exclusions(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 3)

    @property
    def handled(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 4)

    @property
    def leaf_exclusions(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 5)

    @property
    def conditional_exemptions(self):
        _check_policy_shape(self)
        return tuple.__getitem__(self, 6)


MoveProofPolicy._exact_cls = MoveProofPolicy


_POLICY_RECORD_TYPES = (MoveProofPolicy, ExemptionEntry, RowExclusionEntry, HandledEntry,
                        LeafExclusionEntry, ConditionalExemptionEntry)


def _check_row_conditions(entries):
    if type(entries) is not MappingProxyType:
        raise ValueError(f'ROW_CONDITIONS: expected MappingProxyType, got {type(entries).__name__}')
    if (len(entries) != len(ROW_CONDITION_KEYS) or any(type(k) is not str for k in entries)
            or set(entries.keys()) != ROW_CONDITION_KEYS):
        raise ValueError(f'ROW_CONDITIONS requires exact str keys {sorted(ROW_CONDITION_KEYS)}')
    for k in sorted(ROW_CONDITION_KEYS):
        if entries[k] is not _ROW_CONDITION_PREDICATES[k]:
            raise ValueError(f'ROW_CONDITIONS[{k!r}] must be the closed registered predicate by identity')
    return entries


def _build_row_conditions(entries):
    if (not mc._is_exact_type(entries, dict, MappingProxyType) or len(entries) != len(ROW_CONDITION_KEYS)
            or any(type(k) is not str for k in entries) or set(entries.keys()) != ROW_CONDITION_KEYS):
        raise ValueError(f'ROW_CONDITIONS requires exact str keys {sorted(ROW_CONDITION_KEYS)}')
    return _check_row_conditions(MappingProxyType({k: entries[k] for k in sorted(ROW_CONDITION_KEYS)}))


ROW_CONDITIONS = _build_row_conditions(_ROW_CONDITION_PREDICATES)


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:raise ValueError(f'duplicate JSON key {k!r}')
        out[k] = v
    return out


def _check_exact_keys(obj, expected, label):
    if (not mc._is_exact_type(obj, dict, MappingProxyType) or len(obj) != len(expected)
            or any(type(k) is not str for k in obj) or set(obj.keys()) != expected):
        got = sorted(repr(k) for k in obj.keys()) if mc._is_exact_type(obj, dict, MappingProxyType) else type(obj).__name__
        raise ValueError(f'{label}: expected exact str keys {sorted(expected)}, got {got}')


def _req_str(obj, key, label):
    if key not in obj:raise ValueError(f'{label}.{key} is required')
    v = obj[key]
    if type(v) is not str or not v.strip():raise ValueError(f'{label}.{key} must be a non-empty string')
    return v


def _check_sha256_hex(value, label):
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{label}: expected 64 lowercase hex characters')
    return value


def _strip_yaml_comments(text):
    return '\n'.join(line.split('#', 1)[0] for line in text.splitlines())


def _workflow_selectors(text):
    return set(re.findall(r'\btests(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b', _strip_yaml_comments(text)))


def _has_skip_decorator(node):
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = target.attr if isinstance(target, ast.Attribute) else target.id if isinstance(target, ast.Name) else ''
        if name in ('skip', 'skipIf', 'skipUnless'):return True
    return False


def _in_running_test_tier(selector, *, root=ROOT):
    """Whether `selector` (tests.<module>.<Class>.<test>) is executed by premerge.yml or ci-nightly.yml (pure)."""
    root = Path(root)
    parts = selector.split('.')
    mod = '.'.join(parts[:-2])
    cls = '.'.join(parts[:-1])
    short_mod = parts[-3] if len(parts) == 4 else None
    premerge = root / '.github/workflows/premerge.yml'
    if premerge.is_file():
        sels = _workflow_selectors(premerge.read_text())
        if mod in sels or cls in sels or selector in sels:return True
    nightly = root / '.github/workflows/ci-nightly.yml'
    if not nightly.is_file():return False
    nightly_text = nightly.read_text()
    nightly_clean = _strip_yaml_comments(nightly_text)
    sels = _workflow_selectors(nightly_text)
    if mod in sels or cls in sels or selector in sels:return True
    called = re.findall(r'uses:\s*\./\.github/workflows/([A-Za-z0-9_.-]+\.yml)\b', nightly_clean)
    def _load_manifest_modules(path):
        data = json.loads(path.read_text())
        return {entry['module'] for entry in data.get('modules', []) if type(entry) is dict and 'module' in entry}
    for wf_name in called:
        wf_path = root / '.github/workflows' / wf_name
        if not wf_path.is_file():continue
        wf_text = wf_path.read_text()
        wf_clean = _strip_yaml_comments(wf_text)
        wf_sels = _workflow_selectors(wf_text)
        if mod in wf_sels or cls in wf_sels or selector in wf_sels:return True
        if short_mod is None:continue
        if 'run_gpu_component_shard.py' in wf_clean and '--tier light' in wf_clean and short_mod.startswith('test_gpu_engine'):
            heavy_p = root / 'tests/gpu_component_heavy.json'
            ext_p = root / 'tests/gpu_component_extended.json'
            if not (heavy_p.is_file() and ext_p.is_file()):continue
            heavy = _load_manifest_modules(heavy_p)
            extended = _load_manifest_modules(ext_p)
            excluded = set()
            m_ex = re.search(r'--exclude-modules\s+([^\s\\]+)', wf_clean)
            if m_ex:
                ex_p = root / m_ex.group(1)
                if not ex_p.is_file():continue
                ex_doc = json.loads(ex_p.read_text())
                for bucket in ex_doc.values():
                    if type(bucket) is list:excluded.update(bucket)
            if short_mod not in heavy and short_mod not in extended and short_mod not in excluded:
                return True
        if 'run_gpu_component_shard.py' in wf_clean and '--tier extended' in wf_clean and short_mod.startswith('test_gpu_engine'):
            ext_p = root / 'tests/gpu_component_extended.json'
            if ext_p.is_file() and short_mod in _load_manifest_modules(ext_p):
                return True
        if 'tests/test_depthn_*.py' in wf_clean and short_mod.startswith('test_depthn_'):
            if not re.search(rf'==\s*tests/{re.escape(short_mod)}\.py\b', wf_clean):
                return True
    return False


def _validate_covering_test_syntax(selector):
    if type(selector) is not str or not selector or '::' in selector or '/' in selector or '.py' in selector:
        raise ValueError(f'covering test must be a dotted module.Class.test selector, not {selector!r}')
    parts = selector.split('.')
    if len(parts) < 3 or parts[0] != 'tests' or not all(p.isidentifier() for p in parts) or not parts[-1].startswith('test_'):
        raise ValueError(f'covering test must be tests.<module>.<Class>.test_*, not {selector!r}')
    return parts


def _validate_covering_test(selector, *, root=ROOT):
    """Validate a leaf exclusion's named covering test: exact tests.<module>.<Class>.<test> selector (never a filename
    or :: selector), present in the AST of its test file without a skip decorator, and selected by ci-nightly.yml or
    premerge.yml."""
    parts = _validate_covering_test_syntax(selector)
    mod_path = Path(root) / Path(*parts[:-2]).with_suffix('.py')
    if not mod_path.is_file():
        raise ValueError(f'covering test module file does not exist for {selector}: {mod_path}')
    try:
        tree = ast.parse(mod_path.read_text(), filename=str(mod_path))
    except SyntaxError as error:
        raise ValueError(f'covering test module {mod_path} failed to parse: {error}') from error
    cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == parts[-2]), None)
    if cls_node is None:
        raise ValueError(f'covering test class {parts[-2]!r} not found in {mod_path}')
    if _has_skip_decorator(cls_node):
        raise ValueError(f'covering test class {parts[-2]!r} is marked skipped')
    fn_node = next((n for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == parts[-1]), None)
    if fn_node is None:
        raise ValueError(f'covering test method {parts[-1]!r} not found on {parts[-2]!r} in {mod_path}')
    if _has_skip_decorator(fn_node):
        raise ValueError(f'covering test method {parts[-1]!r} is marked skipped')
    if not _in_running_test_tier(selector, root=root):
        raise ValueError(f'covering test {selector} is not selected by any running test tier (ci-nightly.yml or premerge.yml)')


def _check_nt_shape(v, cls, field_types, label):
    """Validator checklist steps 1-3: exact type (no subclass), exact length before any field access, exact primitive
    type of every field."""
    if type(v) is not cls:
        raise ValueError(f'{label}: expected exact {cls.__name__}, got {type(v).__name__}')
    if tuple.__len__(v) != len(cls._fields):
        raise ValueError(f'{label}: expected {len(cls._fields)} fields, got {tuple.__len__(v)}')
    for i, (fname, ftype) in enumerate(zip(cls._fields, field_types)):
        val = tuple.__getitem__(v, i)
        if type(val) is not ftype:
            raise ValueError(f'{label}.{fname}: expected exact {ftype.__name__}, got {type(val).__name__}')
    return v


def _check_exemption(v, label='ExemptionEntry'):
    _check_nt_shape(v, ExemptionEntry, (str, str, str, str, str), label)
    for i, fname in enumerate(ExemptionEntry._fields):
        if not tuple.__getitem__(v, i).strip():raise ValueError(f'{label}.{fname} must be non-empty')
    return v


def _check_row_exclusion(v, label='RowExclusionEntry'):
    _check_nt_shape(v, RowExclusionEntry, (str, str, str), label)
    for i, fname in enumerate(RowExclusionEntry._fields):
        if not tuple.__getitem__(v, i).strip():raise ValueError(f'{label}.{fname} must be non-empty')
    when = tuple.__getitem__(v, 1)
    if when not in _check_row_conditions(ROW_CONDITIONS):
        raise ValueError(f'{label}: unknown row-exclusion condition {when!r}')
    return v


def _check_handled(v, label='HandledEntry'):
    _check_nt_shape(v, HandledEntry, (str, str, str, tuple, str), label)
    for i in (0, 1, 2, 4):
        if not tuple.__getitem__(v, i).strip():
            raise ValueError(f'{label}.{HandledEntry._fields[i]} must be non-empty')
    reqs = tuple.__getitem__(v, 3)
    if tuple.__len__(reqs) < 1:
        raise ValueError(f'{label}.requires must be non-empty')
    for i in range(tuple.__len__(reqs)):
        tok = tuple.__getitem__(reqs, i)
        if type(tok) is not str or not tok.strip():
            raise ValueError(f'{label}.requires[{i}] must be a non-empty str')
    return v


def _check_leaf_exclusion_shape(v, label='LeafExclusionEntry'):
    _check_nt_shape(v, LeafExclusionEntry, (str, str, str, str, str), label)
    for i, fname in enumerate(LeafExclusionEntry._fields):
        if not tuple.__getitem__(v, i).strip():raise ValueError(f'{label}.{fname} must be non-empty')
    _validate_covering_test_syntax(tuple.__getitem__(v, 3))
    return v


def _check_leaf_exclusion(v, label='LeafExclusionEntry', *, root=ROOT):
    _check_leaf_exclusion_shape(v, label)
    _validate_covering_test(tuple.__getitem__(v, 3), root=root)
    return v


def _check_conditional_exemption(v, label='ConditionalExemptionEntry'):
    _check_nt_shape(v, ConditionalExemptionEntry, (str, str, str), label)
    for i, fname in enumerate(ConditionalExemptionEntry._fields):
        if not tuple.__getitem__(v, i).strip():raise ValueError(f'{label}.{fname} must be non-empty')
    rule = tuple.__getitem__(v, 1)
    if rule not in CONDITIONAL_RULES:
        raise ValueError(f'{label}: unknown conditional-exemption rule {rule!r}')
    return v


def _check_policy_shape(policy):
    _check_nt_shape(policy, MoveProofPolicy, (str, str, tuple, tuple, tuple, tuple, tuple), 'policy')
    schema, note, exemptions, row_exclusions_, handled, leaf_exclusions, conditional_exemptions = (
        tuple.__getitem__(policy, i) for i in range(7))
    if schema != POLICY_SCHEMA:
        raise ValueError(f'unknown move-proof policy schema {schema!r}')
    if not note.strip():
        raise ValueError('policy.note must be non-empty')
    for i in range(tuple.__len__(exemptions)):
        _check_exemption(tuple.__getitem__(exemptions, i), f'policy.exemptions[{i}]')
    for i in range(tuple.__len__(row_exclusions_)):
        _check_row_exclusion(tuple.__getitem__(row_exclusions_, i), f'policy.row_exclusions[{i}]')
    for i in range(tuple.__len__(handled)):
        _check_handled(tuple.__getitem__(handled, i), f'policy.handled[{i}]')
    for i in range(tuple.__len__(leaf_exclusions)):
        _check_leaf_exclusion_shape(tuple.__getitem__(leaf_exclusions, i), f'policy.leaf_exclusions[{i}]')
    excluded_leaves = {tuple.__getitem__(tuple.__getitem__(leaf_exclusions, i), 1)
                       for i in range(tuple.__len__(leaf_exclusions))}
    for i in range(tuple.__len__(leaf_exclusions)):
        x = tuple.__getitem__(leaf_exclusions, i)
        if tuple.__getitem__(x, 2) in excluded_leaves:
            raise ValueError(f'leaf exclusion {tuple.__getitem__(x, 1)}: the leaf it requires blocking is itself excluded')
    for i in range(tuple.__len__(conditional_exemptions)):
        _check_conditional_exemption(tuple.__getitem__(conditional_exemptions, i), f'policy.conditional_exemptions[{i}]')
    # Authorising a caller move's handler while a .damage_moves.hits row exclusion still matches it is refused.
    rc = _check_row_conditions(ROW_CONDITIONS)
    for i in range(tuple.__len__(handled)):
        h = tuple.__getitem__(handled, i)
        h_move = tuple.__getitem__(h, 0)
        if h_move in CALLER_MOVES:
            probe = dict(id=h_move, category='Status', basePower=0, damage=None, ohko=False,
                         accuracy=True, target='self', fns=dict(move=[tuple.__getitem__(h, 2)]))
            for j in range(tuple.__len__(row_exclusions_)):
                x = tuple.__getitem__(row_exclusions_, j)
                if tuple.__getitem__(x, 0) == '.damage_moves.hits' and rc[tuple.__getitem__(x, 1)](probe, ()):
                    raise ValueError(f'caller move {h_move!r} cannot be authorised while row exclusion '
                                     f'{tuple.__getitem__(x, 1)!r} still excludes .damage_moves.hits for it')
    return policy


mc._bind_checked_methods(ExemptionEntry, _check_exemption)
mc._bind_checked_methods(RowExclusionEntry, _check_row_exclusion)
mc._bind_checked_methods(HandledEntry, _check_handled)
mc._bind_checked_methods(LeafExclusionEntry, _check_leaf_exclusion_shape)
mc._bind_checked_methods(ConditionalExemptionEntry, _check_conditional_exemption)
mc._bind_checked_methods(MoveProofPolicy, _check_policy_shape)


def check_policy(policy, *, root=ROOT):
    """Full validator checklist on a MoveProofPolicy and every nested record before any field is used or emitted."""
    _check_policy_shape(policy)
    leaf_exclusions = tuple.__getitem__(policy, 5)
    for i in range(tuple.__len__(leaf_exclusions)):
        _check_leaf_exclusion(tuple.__getitem__(leaf_exclusions, i), f'policy.leaf_exclusions[{i}]', root=root)
    return policy


def _plain_policy(obj):
    """Private helper: validate an immutable policy value before converting it to plain JSON-serialisable dict/list."""
    if mc._is_exact_type(obj, *_POLICY_RECORD_TYPES):
        cls = type(obj)
        cls._validate(obj)
        return {k: _plain_policy(tuple.__getitem__(obj, i)) for i, k in enumerate(cls._fields)}
    if mc._is_exact_type(obj, dict, MappingProxyType):
        return {k: _plain_policy(v) for k, v in obj.items()}
    if mc._is_exact_type(obj, list, tuple):
        return [_plain_policy(x) for x in obj]
    return obj


def _build_policy(raw, *, root=ROOT):
    """Validating constructor for move_proof_policy.json: exact key sets everywhere, returns an immutable
    MoveProofPolicy over tuple-valued entry records with no escaping mutable references."""
    _check_exact_keys(raw, POLICY_KEYS, 'policy')
    schema = _req_str(raw, 'schema', 'policy')
    note = _req_str(raw, 'note', 'policy')
    def _seq(key):
        v = raw.get(key, ())
        if not mc._is_exact_type(v, list, tuple):raise ValueError(f'policy.{key} must be a list or tuple')
        return v
    exemptions = []
    for i, x in enumerate(_seq('exemptions')):
        _check_exact_keys(x, EXEMPTION_KEYS, f'policy.exemptions[{i}]')
        exemptions.append(ExemptionEntry(move=_req_str(x, 'move', f'policy.exemptions[{i}]'),
                                         entry=_req_str(x, 'entry', f'policy.exemptions[{i}]'),
                                         leaf=_req_str(x, 'leaf', f'policy.exemptions[{i}]'),
                                         reason=_req_str(x, 'reason', f'policy.exemptions[{i}]'),
                                         scope=_req_str(x, 'scope', f'policy.exemptions[{i}]')))
    row_excs = []
    for i, x in enumerate(_seq('row_exclusions')):
        _check_exact_keys(x, ROW_EXCLUSION_KEYS, f'policy.row_exclusions[{i}]')
        row_excs.append(RowExclusionEntry(row=_req_str(x, 'row', f'policy.row_exclusions[{i}]'),
                                          when=_req_str(x, 'when', f'policy.row_exclusions[{i}]'),
                                          reason=_req_str(x, 'reason', f'policy.row_exclusions[{i}]')))
    handled = []
    for i, x in enumerate(_seq('handled')):
        _check_exact_keys(x, HANDLED_KEYS, f'policy.handled[{i}]')
        reqs = x['requires']
        if (not mc._is_exact_type(reqs, list, tuple) or len(reqs) < 1
                or any(type(t) is not str or not t.strip() for t in reqs)):
            raise ValueError(f'policy.handled[{i}].requires must be a non-empty list of non-empty strings')
        handled.append(HandledEntry(move=_req_str(x, 'move', f'policy.handled[{i}]'),
                                    scope=_req_str(x, 'scope', f'policy.handled[{i}]'),
                                    handler=_req_str(x, 'handler', f'policy.handled[{i}]'),
                                    requires=tuple(reqs),
                                    reason=_req_str(x, 'reason', f'policy.handled[{i}]')))
    leaf_excs = []
    for i, x in enumerate(_seq('leaf_exclusions')):
        _check_exact_keys(x, LEAF_EXCLUSION_KEYS, f'policy.leaf_exclusions[{i}]')
        leaf_excs.append(LeafExclusionEntry(entry_prefix=_req_str(x, 'entry_prefix', f'policy.leaf_exclusions[{i}]'),
                                            leaf=_req_str(x, 'leaf', f'policy.leaf_exclusions[{i}]'),
                                            requires_blocking_leaf=_req_str(x, 'requires_blocking_leaf', f'policy.leaf_exclusions[{i}]'),
                                            covered_by=_req_str(x, 'covered_by', f'policy.leaf_exclusions[{i}]'),
                                            reason=_req_str(x, 'reason', f'policy.leaf_exclusions[{i}]')))
    cond_excs = []
    for i, x in enumerate(_seq('conditional_exemptions')):
        _check_exact_keys(x, CONDITIONAL_EXEMPTION_KEYS, f'policy.conditional_exemptions[{i}]')
        cond_excs.append(ConditionalExemptionEntry(entry_prefix=_req_str(x, 'entry_prefix', f'policy.conditional_exemptions[{i}]'),
                                                   rule=_req_str(x, 'rule', f'policy.conditional_exemptions[{i}]'),
                                                   reason=_req_str(x, 'reason', f'policy.conditional_exemptions[{i}]')))
    return check_policy(MoveProofPolicy(
        schema=schema,
        note=note,
        exemptions=tuple(exemptions),
        row_exclusions=tuple(row_excs),
        handled=tuple(handled),
        leaf_exclusions=tuple(leaf_excs),
        conditional_exemptions=tuple(cond_excs),
    ), root=root)


def load_policy():
    """Load the committed registered policy from POLICY_PATH, authenticating its SHA-256 against POLICY_SHA256."""
    raw_bytes = POLICY_PATH.read_bytes()
    got = hashlib.sha256(raw_bytes).hexdigest()
    if got != POLICY_SHA256:
        raise ValueError(f'move_proof_policy.json sha256 mismatch: expected {POLICY_SHA256}, got {got}')
    raw = json.loads(raw_bytes.decode('utf-8'), object_pairs_hook=_no_duplicate_keys)
    return _build_policy(raw, root=ROOT)


def diagnostic_build_policy(raw, *, root=ROOT):
    """DIAGNOSTIC: validate and build an alternative policy from a raw mapping (never accepted on the registered path)."""
    return _build_policy(raw, root=root)


def diagnostic_load_policy(path, *, root=ROOT):
    """DIAGNOSTIC: load and validate an alternative policy JSON file (never accepted on the registered path)."""
    raw = json.loads(Path(path).read_text(), object_pairs_hook=_no_duplicate_keys)
    return _build_policy(raw, root=root)


def _leaf_exclusion_of(policy, eid, path):
    check_policy(policy)
    for x in policy.leaf_exclusions:
        if eid.startswith(x.entry_prefix) and path == x.leaf:return x
    return None


def _format_leaf_exclusion(x):
    return (f'leaf exclusion: {x.reason} (covered by {x.covered_by}; '
            f'{x.requires_blocking_leaf} stays blocking)')


def _leaf_excluded(policy, eid, path):
    x = _leaf_exclusion_of(policy, eid, path)
    return None if x is None else _format_leaf_exclusion(x)


def _void_unbacked_leaf_exclusions(targets, policy):
    check_policy(policy)
    for t in targets:
        x = t.get('exempt') and t.get('leaf') and _leaf_exclusion_of(policy, t['entry'], t['leaf'].split('[')[0])
        if x and not any(u['entry'] == t['entry'] and u.get('blocking') and (u.get('leaf') or '').startswith(x.requires_blocking_leaf + '[')
                         for u in targets):
            t.update(blocking=True, exempt=None, note=f'leaf exclusion void: no blocking {x.requires_blocking_leaf} mutation')
    return targets


RECORDS_DIR = Path(__file__).with_name('move_proofs')
RECORD_MANIFEST_PATH = Path(__file__).with_name('move_proof_manifest.json')
RECORD_MANIFEST_SCHEMA = 'pokezero.move_proof.record_manifest.v1'
RECORD_MANIFEST_SHA256 = 'c8a551f2d48cf12fd4ac13921e11c6a044315f82a3242959dd03641989fcce2c'
_RECORD_MANIFEST_KEYS = frozenset({'schema', 'note', 'records'})
_CONTRACT_REQUIRED_KEYS = frozenset({'id', 'kind', 'name', 'ref', 'side', 'why', 'placeable'})
_CONTRACT_OPTIONAL_KEYS = frozenset({'move_type', 'unplaced'})
_CONTRACT_KINDS = frozenset({'ability', 'item', 'type', 'volatile', 'state'})
_CONTRACT_SIDES = frozenset({'attacker', 'defender'})
_NEG_CONTROL_KEYS = frozenset({'id', 'kind', 'encountered', 'outcomes'})
_STORED_CONTRACT_EXTRA_KEYS = frozenset({'encountered', 'outcomes'})


_SECONDARY_KEYS = frozenset({'chance', 'status', 'volatileStatus', 'boosts', 'self'})
_SECONDARY_SELF_KEYS = frozenset({'boosts', 'volatileStatus'})


def _check_boosts_map(b, label):
    if b is None:
        return None
    if type(b) is not dict:
        raise ValueError(f'{label}: expected None or exact dict, got {type(b).__name__}')
    for bk, bv in b.items():
        if type(bk) is not str or not bk.strip() or type(bv) is not int:
            raise ValueError(f'{label}: must map non-empty exact str to exact int')
    return b


def _check_move(move, label='move'):
    if type(move) is not dict:
        raise ValueError(f'{label}: expected exact dict, got {type(move).__name__}')
    if any(type(k) is not str for k in move):
        raise ValueError(f'{label}: all keys must be exact str')
    for k in ('id', 'type', 'category', 'target'):
        if k not in move or type(move[k]) is not str or not move[k].strip():
            raise ValueError(f'{label}.{k} must be a non-empty exact str')
    if 'basePower' not in move or type(move['basePower']) is not int:
        raise ValueError(f'{label}.basePower must be exact int')
    if 'accuracy' not in move or not (move['accuracy'] is True or type(move['accuracy']) is int):
        raise ValueError(f'{label}.accuracy must be True or exact int')
    dmg = move.get('damage')
    if dmg is not None and not mc._is_exact_type(dmg, int, str):
        raise ValueError(f'{label}.damage must be None, exact int, or exact str')
    ohko = move.get('ohko', False)
    if type(ohko) is not bool:
        raise ValueError(f'{label}.ohko must be exact bool')
    if move.get('status') is not None and type(move['status']) is not str:
        raise ValueError(f'{label}.status must be None or exact str')
    if move.get('volatileStatus') is not None and type(move['volatileStatus']) is not str:
        raise ValueError(f'{label}.volatileStatus must be None or exact str')
    _check_boosts_map(move.get('boosts'), f'{label}.boosts')
    secs = move.get('secondaries')
    if secs is not None:
        if not mc._is_exact_type(secs, list, tuple):
            raise ValueError(f'{label}.secondaries must be exact list or tuple')
        for i, s in enumerate(secs):
            _check_exact_keys(s, _SECONDARY_KEYS, f'{label}.secondaries[{i}]')
            if type(s['chance']) is not int:
                raise ValueError(f'{label}.secondaries[{i}].chance must be exact int')
            if s['status'] is not None and type(s['status']) is not str:
                raise ValueError(f'{label}.secondaries[{i}].status must be None or exact str')
            if s['volatileStatus'] is not None and type(s['volatileStatus']) is not str:
                raise ValueError(f'{label}.secondaries[{i}].volatileStatus must be None or exact str')
            _check_boosts_map(s['boosts'], f'{label}.secondaries[{i}].boosts')
            s_self = s['self']
            if s_self is not None:
                if type(s_self) is not dict or any(type(k) is not str for k in s_self) or not set(s_self) <= _SECONDARY_SELF_KEYS:
                    raise ValueError(f'{label}.secondaries[{i}].self malformed')
                _check_boosts_map(s_self.get('boosts'), f'{label}.secondaries[{i}].self.boosts')
                if s_self.get('volatileStatus') is not None and type(s_self['volatileStatus']) is not str:
                    raise ValueError(f'{label}.secondaries[{i}].self.volatileStatus must be None or exact str')
    fns = move.get('fns')
    if fns is not None:
        if type(fns) is not dict:
            raise ValueError(f'{label}.fns must be exact dict')
        for fk, fv in fns.items():
            if type(fk) is not str or not mc._is_exact_type(fv, list, tuple) or any(type(n) is not str for n in fv):
                raise ValueError(f'{label}.fns must map exact str to list/tuple of exact str')
    return move


def _check_contract_entry(e, label='contract_entry'):
    if type(e) is not dict:
        raise ValueError(f'{label}: expected exact dict, got {type(e).__name__}')
    if any(type(k) is not str for k in e):
        raise ValueError(f'{label}: all keys must be exact str')
    keys = set(e.keys())
    if not (_CONTRACT_REQUIRED_KEYS <= keys <= (_CONTRACT_REQUIRED_KEYS | _CONTRACT_OPTIONAL_KEYS)):
        raise ValueError(f'{label}: unexpected or missing keys {sorted(keys)}')
    for k in ('id', 'kind', 'name', 'ref', 'side'):
        if type(e[k]) is not str or not e[k].strip():
            raise ValueError(f'{label}.{k} must be a non-empty exact str')
    if e['kind'] not in _CONTRACT_KINDS:
        raise ValueError(f'{label}.kind must be one of {sorted(_CONTRACT_KINDS)}')
    if e['side'] not in _CONTRACT_SIDES:
        raise ValueError(f'{label}.side must be one of {sorted(_CONTRACT_SIDES)}')
    why = e['why']
    if type(why) is not list or len(why) < 1 or any(type(w) is not str or not w.strip() for w in why):
        raise ValueError(f'{label}.why must be a non-empty exact list of non-empty exact str')
    if type(e['placeable']) is not bool:
        raise ValueError(f'{label}.placeable must be exact bool')
    for opt in _CONTRACT_OPTIONAL_KEYS:
        if opt in e and (type(e[opt]) is not str or not e[opt].strip()):
            raise ValueError(f'{label}.{opt} must be a non-empty exact str')
    return e


def _check_contract_entries(contract, label='contract'):
    if not mc._is_exact_type(contract, list, tuple):
        raise ValueError(f'{label}: expected exact list or tuple, got {type(contract).__name__}')
    for i in range(len(contract)):
        _check_contract_entry(contract[i], f'{label}[{i}]')
    return contract


def _contract_spec(e):
    out = dict(id=e['id'], kind=e['kind'], name=e['name'], ref=e['ref'], side=e['side'],
               why=list(e['why']), placeable=e['placeable'])
    if 'move_type' in e:
        out['move_type'] = e['move_type']
    if 'unplaced' in e:
        out['unplaced'] = e['unplaced']
    return out


def _effective_row_exclusions(policy, move, contract):
    """Single source of truth for effective row exclusions: stated first-match-wins order in policy.row_exclusions.
    Used by mutation target exclusion, policy fingerprinting, and record authentication."""
    check_policy(policy)
    _check_move(move)
    _check_contract_entries(contract)
    rc = _check_row_conditions(ROW_CONDITIONS)
    selected = {}
    for x in policy.row_exclusions:
        if x.row not in selected and rc[x.when](move, contract):
            selected[x.row] = x
    return MappingProxyType(selected)


def _move_and_contract_from_record(rec):
    md = rec['move_data']
    move_from_rec = dict(
        id=rec['move'], type=md['type'], category=md['category'], basePower=md['base_power'], accuracy=md['accuracy'],
        target=md['target'], secondaries=md['secondaries'], status=md['status'], volatileStatus=md['volatile'],
        boosts=md['boosts'], damage=md['damage'], ohko=md['ohko'], fns=md['fns'],
    )
    contract_entries = [_contract_spec(e) for e in rec['contract'] if e['kind'] != 'negative-control']
    return move_from_rec, contract_entries


def _check_move_name(move_name, label='move_name'):
    if (type(move_name) is not str or not move_name or not move_name.isascii()
            or not move_name.isalnum() or move_name != move_name.lower()):
        raise ValueError(f'{label} must be a lowercase alphanumeric exact str, got {move_name!r}')
    return move_name


def _freeze_json(v):
    """Deeply freeze a JSON-decoded structure into immutable containers (MappingProxyType / tuple)."""
    if v is None or mc._is_exact_type(v, bool, int, float, str):
        return v
    if type(v) is dict:
        return MappingProxyType({k: _freeze_json(val) for k, val in v.items()})
    if type(v) is list:
        return tuple(_freeze_json(x) for x in v)
    raise ValueError(f'cannot freeze unsupported type {type(v).__name__}')


def _load_record_manifest():
    """Load and authenticate the pinned historical record manifest from RECORD_MANIFEST_PATH.
    Checks the raw bytes against the literal RECORD_MANIFEST_SHA256 before decoding the same byte buffer."""
    raw_bytes = RECORD_MANIFEST_PATH.read_bytes()
    actual = hashlib.sha256(raw_bytes).hexdigest()
    if actual != RECORD_MANIFEST_SHA256:
        raise ValueError(
            f'record manifest sha256 mismatch at {RECORD_MANIFEST_PATH}: '
            f'expected {RECORD_MANIFEST_SHA256}, got {actual}'
        )
    raw = json.loads(raw_bytes.decode('utf-8'), object_pairs_hook=_no_duplicate_keys)
    _check_exact_keys(raw, _RECORD_MANIFEST_KEYS, 'record_manifest')
    if type(raw['schema']) is not str or raw['schema'] != RECORD_MANIFEST_SCHEMA:
        raise ValueError(f'record_manifest.schema: expected {RECORD_MANIFEST_SCHEMA!r}, got {raw["schema"]!r}')
    if type(raw['note']) is not str or not raw['note'].strip():
        raise ValueError('record_manifest.note must be a non-empty exact str')
    recs = raw['records']
    if type(recs) is not dict or not recs:
        raise ValueError('record_manifest.records must be a non-empty exact dict')
    keys = list(recs.keys())
    for k, sha in recs.items():
        _check_move_name(k, f'record_manifest.records key {k!r}')
        _check_sha256_hex(sha, f'record_manifest.records[{k!r}]')
    if keys != sorted(keys):
        raise ValueError('record_manifest.records keys must be sorted')
    return MappingProxyType(recs)


def registered_moves():
    """Immutable sorted tuple of move names pinned in the committed historical record manifest."""
    return tuple(_load_record_manifest().keys())


def _load_committed_record(move_name):
    """Single internal admission gate for registered historical move-proof records:
    1. Validates exact lowercase alphanumeric move_name;
    2. Authenticates RECORD_MANIFEST_PATH against literal RECORD_MANIFEST_SHA256 and checks exact membership;
    3. Reads ONE byte buffer from RECORDS_DIR / f'{move_name}.json', verifies its SHA-256 against the manifest,
       and decodes THE SAME byte buffer with strict duplicate-key refusal;
    4. Runs defence-in-depth consistency checks (_verify_record) behind the pin and checks embedded move identity."""
    _check_move_name(move_name)
    manifest = _load_record_manifest()
    if move_name not in manifest:
        raise ValueError(f'no pinned move-proof record for {move_name!r}')
    path = RECORDS_DIR / f'{move_name}.json'
    if not path.is_file():
        raise ValueError(f'pinned move-proof record file missing for {move_name!r}')
    raw_bytes = path.read_bytes()
    expected_sha = manifest[move_name]
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f'move-proof record sha256 mismatch for {move_name!r}: expected {expected_sha}, got {actual_sha}'
        )
    rec = json.loads(raw_bytes.decode('utf-8'), object_pairs_hook=_no_duplicate_keys)
    _verify_record(rec)
    if rec['move'] != move_name:
        raise ValueError(f'record move {rec["move"]!r} does not match requested {move_name!r}')
    return rec


def load_registered_record(move_name):
    """Load an authenticated historical move-proof record by move name only.
    Returns a deeply immutable view (MappingProxyType / tuple); never accepts a path, dict, or record object."""
    return _freeze_json(_load_committed_record(move_name))


def effective_row_exclusions(move_name):
    """{row path: RowExclusionEntry} selected by the registered policy for a committed move (names in, records out)."""
    rec = _load_committed_record(move_name)
    move_from_rec, contract_entries = _move_and_contract_from_record(rec)
    return _effective_row_exclusions(load_policy(), move_from_rec, contract_entries)


def diagnostic_effective_row_exclusions(policy, move, contract):
    """DIAGNOSTIC: {row path: RowExclusionEntry} selected by an alternative policy (first match wins)."""
    return _effective_row_exclusions(policy, move, contract)


def _effective_policy(policy, move, contract):
    check_policy(policy)
    _check_move(move)
    _check_contract_entries(contract)
    _check_row_conditions(ROW_CONDITIONS)
    mins = mc.check_minimums(mc.MINIMUMS)
    precs = mc.check_preconditions(mc.PRECONDITIONS)
    wits = mc.check_witnesses(mc.WITNESSES)
    mid = move['id']
    selected_rows = _effective_row_exclusions(policy, move, contract)
    return dict(
        schema=policy.schema,
        row_exclusion_order=ROW_EXCLUSION_RESOLUTION,
        exemptions=[_plain_policy(x) for x in policy.exemptions if x.move == mid],
        row_exclusions={row: dict(when=x.when, reason=x.reason) for row, x in selected_rows.items()},
        handled=[_plain_policy(x) for x in policy.handled if x.move == mid],
        leaf_exclusions=[_plain_policy(x) for x in policy.leaf_exclusions
                         if any(e['id'].startswith(x.entry_prefix) for e in contract)],
        conditional_exemptions=[_plain_policy(x) for x in policy.conditional_exemptions
                                if any(e['id'].startswith(x.entry_prefix) for e in contract)],
        minimums={k: dict(value=v.value, basis=v.basis) for k, v in mins.items()},
        preconditions={k: v.description for k, v in precs.items()
                       if any(e['ref'] == k for e in contract)},
        witnesses={k: wits[k] for k in sorted({mc.witness_kind(e) for e in contract} - {None})},
        discriminating_rule=({'ability:compoundeyes:attacker': 'accuracy>=100'}
                             if any(e['id'] == 'ability:compoundeyes:attacker' for e in contract) else {}),
    )


def effective_policy(move_name):
    """The effective registered acceptance policy for a committed move (names in, deeply immutable view out)."""
    rec = _load_committed_record(move_name)
    move_from_rec, contract_entries = _move_and_contract_from_record(rec)
    return _freeze_json(_effective_policy(load_policy(), move_from_rec, contract_entries))


def policy_digest(move_name):
    """SHA-256 of the effective registered acceptance policy for a committed move (names in, hex digest out)."""
    rec = _load_committed_record(move_name)
    move_from_rec, contract_entries = _move_and_contract_from_record(rec)
    return digest(_effective_policy(load_policy(), move_from_rec, contract_entries))


def diagnostic_effective_policy(move, contract, policy):
    """DIAGNOSTIC: effective acceptance policy for an explicit alternative policy (never accepted on the registered path)."""
    return _effective_policy(policy, move, contract)


def diagnostic_policy_digest(move, contract, policy):
    """DIAGNOSTIC: SHA-256 of the effective acceptance policy for an explicit alternative policy."""
    return digest(_effective_policy(policy, move, contract))


# Documented difference classes: a lane whose only differences are of one class is attributed to it, neither proving
# nor failing, and contributes no coverage (move_proof_contract.new_coverage). Simulator fidelity for CC-FAINT would
# have to change three places together (the engine's faint path, the public fold's type overlay and the device's shown
# types): a note for the next input version.
DEFERRED_CLASSES = MappingProxyType({'CC-FAINT': "the engine defers a fainted Pokemon's type reset to the replacement's arrival, as the "
                                                 "play-time tracker does; the simulator resets at the faint with no protocol line; nothing "
                                                 "reads the value in between except the observation, which is identical in training and "
                                                 "play (measured on 4,000 recorded games: 93 such faints, 0 of 49 raw actions change)",
                                     'TRACE-FAINT': "a fainted Trace holder keeps its copied ability in the engine state; the simulator "
                                                    "restores Trace at the faint (clearVolatile), with no protocol line. Nothing in the "
                                                    "transition reads a fainted mon's ability (read from code, unmeasured); what the "
                                                    "observations show for it is the Trace tracking work's measurement"})


# Every record's public part. Public certification (a device confirmation) is not performed by this harness; it returns as
# its own step at the target simulator, deriving its verdict from validated device evidence.
PUBLIC_VERDICT = 'NOT_RUN'


def _mutate(table, leaves):
    import jax
    import jax.numpy as jnp
    by_path = defaultdict(list)
    for p, idx, value in leaves:by_path[p].append((idx, value))
    def f(path, x):
        key = jax.tree_util.keystr(path)
        if key not in by_path or not hasattr(x, 'shape'):return x
        a = np.asarray(x).copy()
        for idx, value in by_path[key]:a[idx] = value
        return jnp.asarray(a)
    return jax.tree_util.tree_map_with_path(f, table)


# ---------------------------------------------------------------------------------------------------- record

def lane_details(results):
    """{status: concise first-divergence or first-error detail} across scenario results (pure)."""
    out = {}
    for sc in results:
        for x in sc.get('not_exact') or ():
            st = x.get('status')
            if not st or st in out or st == 'EXACT' or st.startswith('DEFERRED:'):continue
            where = sc['name'] + (f' ({x["case"]})' if x.get('case') else '')
            if st in ('MISMATCH', 'INITIAL_MISMATCH'):
                fd = x.get('first_divergence') or {}
                fields = [d['field'] for d in fd.get('diffs') or () if isinstance(d, dict) and 'field' in d][:4]
                step = fd.get('step')
                at = f' step {step}' if step is not None else ''
                out[st] = f'first divergence in {where}{at}: fields {", ".join(fields)}' if fields else f'first divergence in {where}{at}'
            elif st == 'UNRESOLVED':
                det = x.get('detail') or {}
                at = f' step {det["step"]}' if 'step' in det else ''
                unres = det.get('unresolved') or ()
                first = unres[0] if unres else None
                if isinstance(first, dict):
                    desc = first.get('reason') or first.get('role') or first.get('caller') or json.dumps(first, sort_keys=True)[:120]
                else:
                    desc = str(first)[:120] if first is not None else ''
                out[st] = f'first in {where}{at}: {desc}' if desc else f'first in {where}{at}'
            elif st == 'SHOWDOWN_ERROR':
                det = x.get('detail') or {}
                at = f' step {det["step"]}' if 'step' in det else ''
                err = (det.get('error') or '').splitlines()[0][:120]
                out[st] = f'first in {where}{at}: {err}' if err else f'first in {where}{at}'
            elif st == 'UNRESOLVED_INITIAL_CHANCE':
                det = x.get('detail') or ()
                first = det[0] if isinstance(det, (list, tuple)) and det else det
                out[st] = f'first in {where}: {str(first)[:120]}' if first else f'first in {where}'
            elif st == 'ENGINE_INVALID_ACTION':
                det = x.get('detail') or {}
                at = f' step {det["step"]}' if 'step' in det else ''
                out[st] = f'first in {where}{at}: choices {det.get("choices")}'
            elif st == DRIVER_REFUSED:
                det = x.get('detail') or {}
                at = f' step {det["step"]}' if 'step' in det else ''
                out[st] = f'first in {where}{at}: {det.get("code")}'
            elif st == SIDE_DURATION_GAP:
                det = x.get('detail') or {}
                at = f' step {det["step"]}' if 'step' in det else ''
                gaps = [g for g in det.get('gaps') or () if isinstance(g, dict)]
                named = ', '.join(f'{g.get("field")} ({g.get("gap")})' for g in gaps[:4])
                out[st] = f'first in {where}{at}: {named}' if named else f'first in {where}{at}'
    return out


_MOVE_DATA_KEYS = frozenset({'type', 'category', 'base_power', 'accuracy', 'target', 'secondaries', 'status',
                               'volatile', 'boosts', 'damage', 'ohko', 'fns'})
_MINIMUM_ENTRY_KEYS = frozenset({'value', 'basis'})
_SELF_TEST_KEYS = frozenset({'entry', 'leaf', 'leaves', 'detected', 'attributed', 'result', 'blocking', 'exempt', 'detail'})
_COVERAGE_KEYS = frozenset({'basis', 'uses', 'hits', 'misses', 'crits', 'applied', 'eligible_applied',
                            'eligible_not_applied', 'unmet_precondition'})
_COMPARED_KEYS = frozenset({'scenarios', 'battles', 'requests_compared'})
_STORED_SCENARIO_KEYS = frozenset({'name', 'lanes', 'max_steps', 'requests_compared', 'uses', 'status_counts',
                                   'device', 'cases'})
_REQUIREMENT_KEYS = frozenset({'name', 'met', 'detail'})
_VERDICT_KEYS = frozenset({'state', 'public'})
_REASONS_KEYS = frozenset({'state', 'public'})
_DEFINING_STATE_KEYS = frozenset({'state', 'compared'})
_DEFERRED_ENTRY_KEYS = frozenset({'lanes', 'description'})
_VALID_STATES = frozenset({'PROVEN', 'THIN', 'HARNESS_GAP', 'FAILED'})


def _exact_json_equal(got, expected, label):
    """Rule 2b: validate exact nested container types, exact keys, and exact primitive types (bool != int, float != int,
    UserString != str) BEFORE any value equality."""
    if type(got) is not type(expected):
        raise ValueError(f'{label}: expected exact {type(expected).__name__}, got {type(got).__name__}')
    if type(expected) is dict:
        if len(got) != len(expected) or any(type(k) is not str for k in got) or set(got.keys()) != set(expected.keys()):
            raise ValueError(f'{label}: keys mismatch: got {sorted(map(str, got))}, expected {sorted(expected)}')
        for k in expected:
            _exact_json_equal(got[k], expected[k], f'{label}.{k}')
        return True
    if type(expected) is list:
        if len(got) != len(expected):
            raise ValueError(f'{label}: expected list of length {len(expected)}, got {len(got)}')
        for i in range(len(expected)):
            _exact_json_equal(got[i], expected[i], f'{label}[{i}]')
        return True
    if not mc._is_exact_type(expected, str, int, bool, type(None)):
        raise ValueError(f'{label}: unsupported expected primitive type {type(expected).__name__}')
    if got != expected:
        raise ValueError(f'{label}: value mismatch: got {got!r}, expected {expected!r}')
    return True


def _check_json_value(v, label):
    """Validate arbitrary decoded JSON detail values for exact primitive/container types (no bool-for-int in known int
    fields, no subclasses, no floats where ints belong)."""
    if v is None or mc._is_exact_type(v, str, int, bool):
        return v
    if type(v) is list:
        for i, item in enumerate(v):
            _check_json_value(item, f'{label}[{i}]')
        return v
    if type(v) is dict:
        for k, val in v.items():
            if type(k) is not str:
                raise ValueError(f'{label}: keys must be exact str, got {type(k).__name__}')
            _check_json_value(val, f'{label}.{k}')
        return v
    raise ValueError(f'{label}: disallowed type {type(v).__name__}')


def _check_int_map(obj, label, *, non_negative=True):
    if type(obj) is not dict:
        raise ValueError(f'{label}: expected exact dict, got {type(obj).__name__}')
    for k, v in obj.items():
        if type(k) is not str or type(v) is not int or (non_negative and v < 0):
            raise ValueError(f'{label}: must map exact str to {"non-negative " if non_negative else ""}exact int')
    return obj


def _check_stored_minimums(mins, expected_mins, label='record.minimums'):
    """Rule 2b: validate exact nested keys and exact primitive types (int value, str basis) BEFORE equality."""
    if type(mins) is not dict:
        raise ValueError(f'{label}: expected exact dict, got {type(mins).__name__}')
    if len(mins) != len(expected_mins) or any(type(k) is not str for k in mins) or set(mins.keys()) != set(expected_mins.keys()):
        raise ValueError(f'{label}: keys do not match registered policy')
    for k, exp in expected_mins.items():
        entry = mins[k]
        if (type(entry) is not dict or len(entry) != len(_MINIMUM_ENTRY_KEYS)
                or any(type(ek) is not str for ek in entry) or set(entry.keys()) != _MINIMUM_ENTRY_KEYS):
            raise ValueError(f'{label}.{k}: expected exact keys {sorted(_MINIMUM_ENTRY_KEYS)}')
        if type(entry['value']) is not int:
            raise ValueError(f'{label}.{k}.value must be exact int, got {type(entry["value"]).__name__}')
        if type(entry['basis']) is not str:
            raise ValueError(f'{label}.{k}.basis must be exact str, got {type(entry["basis"]).__name__}')
    _exact_json_equal(mins, expected_mins, label)
    return mins


def _check_stored_handler_gaps(gaps, expected_gaps, label='record.handler_gaps'):
    """Rule 2b: validate exact list of exact str BEFORE equality."""
    if type(gaps) is not list or any(type(g) is not str for g in gaps):
        raise ValueError(f'{label}: must be exact list of exact str')
    _exact_json_equal(gaps, expected_gaps, label)
    return gaps


def _check_self_test_policy(pol, move, contract_specs, mutations, *, label='self_test', stored=False):
    """Single source of truth authenticating self_test / mutations entries (exact keys, exact primitive types, exact
    mutation_class, and policy-derived blocking & exempt) on both construction and read."""
    if stored:
        if type(mutations) is not list:
            raise ValueError(f'{label} must be exact list')
    elif not mc._is_exact_type(mutations, list, tuple):
        raise ValueError(f'{label} must be exact list or tuple')
    mid = move['id']
    for i, x in enumerate(mutations):
        if type(x) is not dict or any(type(k) is not str for k in x):
            raise ValueError(f'{label}[{i}] must be exact dict with exact str keys')
        if stored:
            if len(x) != len(_SELF_TEST_KEYS) or set(x.keys()) != _SELF_TEST_KEYS:
                raise ValueError(f'{label}[{i}]: expected exact keys {sorted(_SELF_TEST_KEYS)}')
        if type(x.get('entry')) is not str or not x['entry'].strip():
            raise ValueError(f'{label}[{i}].entry must be non-empty exact str')
        leaf = x.get('leaf')
        if leaf is not None and (type(leaf) is not str or not leaf.strip()):
            raise ValueError(f'{label}[{i}].leaf must be None or non-empty exact str')
        if 'blocking' not in x or type(x['blocking']) is not bool:
            raise ValueError(f'{label}[{i}].blocking must be exact bool')
        exempt = x.get('exempt')
        if exempt is not None and type(exempt) is not str:
            raise ValueError(f'{label}[{i}].exempt must be None or exact str')
        if 'detected' not in x or not (x['detected'] is None or mc._is_exact_type(x['detected'], bool, str)):
            raise ValueError(f'{label}[{i}].detected must be None, exact bool, or exact str')
        attr = x.get('attributed')
        if attr is not None and type(attr) is not bool:
            raise ValueError(f'{label}[{i}].attributed must be None or exact bool')
        want_cls = mc.mutation_class(x)
        if stored:
            if type(x['leaves']) is not list or any(type(lv) is not str for lv in x['leaves']):
                raise ValueError(f'{label}[{i}].leaves must be exact list of exact str')
            want_leaves = [] if leaf is None else [leaf]
            _exact_json_equal(x['leaves'], want_leaves, f'{label}[{i}].leaves')
            if type(x['result']) is not str or x['result'] not in mc.MUTATION_CLASSES or x['result'] != want_cls:
                raise ValueError(f'{label}[{i}].result {x.get("result")!r} does not match derived class {want_cls!r}')
            _check_json_value(x['detail'], f'{label}[{i}].detail')
        else:
            if 'leaves_named' in x:
                if type(x['leaves_named']) is not list or any(type(lv) is not str for lv in x['leaves_named']):
                    raise ValueError(f'{label}[{i}].leaves_named must be exact list of exact str')
            if 'class' in x and (type(x['class']) is not str or x['class'] != want_cls):
                raise ValueError(f'{label}[{i}].class does not match derived class {want_cls!r}')
            if 'result' in x and (type(x['result']) is not str or x['result'] != want_cls):
                raise ValueError(f'{label}[{i}].result does not match derived class {want_cls!r}')
    selected_rows = _effective_row_exclusions(pol, move, contract_specs)
    exempt_map = {(ex.entry, ex.leaf): ex.reason for ex in pol.exemptions if ex.move == mid}
    for i, x in enumerate(mutations):
        eid, leaf = x['entry'], x.get('leaf')
        if eid.startswith('row '):
            sel = selected_rows.get(eid[4:])
            want_exempt = None if sel is None else f'{sel.when}: {sel.reason}'
            want_blocking = sel is None
        elif leaf is None:
            want_exempt = None
            want_blocking = False
        else:
            leaf_path = leaf.split('[')[0]
            direct = exempt_map.get((eid, leaf)) or exempt_map.get((eid, '*'))
            if direct is not None:
                want_exempt = direct
            else:
                lx = _leaf_exclusion_of(pol, eid, leaf_path)
                if lx is None:
                    want_exempt = None
                else:
                    has_backing = any(
                        u['entry'] == eid and u.get('leaf') is not None
                        and u['leaf'].startswith(lx.requires_blocking_leaf + '[')
                        and (exempt_map.get((u['entry'], u['leaf'])) or exempt_map.get((u['entry'], '*'))) is None
                        for u in mutations
                    )
                    want_exempt = _format_leaf_exclusion(lx) if has_backing else None
            want_blocking = want_exempt is None
        if x.get('exempt') is None:
            exempt_ok = want_exempt is None
        else:
            exempt_ok = (type(want_exempt) is str and type(x['exempt']) is str and x['exempt'] == want_exempt)
        if not exempt_ok or x['blocking'] is not want_blocking:
            raise ValueError(f'{label}[{i}] ({eid} {leaf}) does not match policy for {mid}')
    return mutations


def _check_scenario_results(scenarios, label='scenarios'):
    if not mc._is_exact_type(scenarios, list, tuple):
        raise ValueError(f'{label}: expected exact list or tuple, got {type(scenarios).__name__}')
    for i, sc in enumerate(scenarios):
        if type(sc) is not dict or any(type(k) is not str for k in sc):
            raise ValueError(f'{label}[{i}] must be exact dict with exact str keys')
        if type(sc.get('name')) is not str or not sc['name'].strip():
            raise ValueError(f'{label}[{i}].name must be non-empty exact str')
        for ik in ('lanes', 'steps', 'requests_compared', 'uses'):
            if ik not in sc or type(sc[ik]) is not int or sc[ik] < 0:
                raise ValueError(f'{label}[{i}].{ik} must be non-negative exact int')
        _check_int_map(sc.get('status_counts'), f'{label}[{i}].status_counts')
        _check_int_map(sc.get('unmapped_volatiles'), f'{label}[{i}].unmapped_volatiles')
        sc_cov = sc.get('coverage')
        if type(sc_cov) is not dict or 'uses' not in sc_cov or type(sc_cov['uses']) is not int or sc_cov['uses'] < 0:
            raise ValueError(f'{label}[{i}].coverage.uses must be non-negative exact int')
        sc_cases = sc.get('cases')
        if type(sc_cases) is not list:
            raise ValueError(f'{label}[{i}].cases must be exact list')
        for j, c in enumerate(sc_cases):
            if type(c) is not dict or type(c.get('label')) is not str:
                raise ValueError(f'{label}[{i}].cases[{j}].label must be exact str')
    return scenarios


def _check_threshold_cases(cases, label='cases'):
    if not mc._is_exact_type(cases, list, tuple):
        raise ValueError(f'{label}: expected exact list or tuple, got {type(cases).__name__}')
    for i, c in enumerate(cases):
        if type(c) is not dict or any(type(k) is not str for k in c):
            raise ValueError(f'{label}[{i}] must be exact dict with exact str keys')
        for sk in ('label', 'field', 'expect'):
            if type(c.get(sk)) is not str or not c[sk].strip():
                raise ValueError(f'{label}[{i}].{sk} must be non-empty exact str')
        if 'value' not in c or type(c['value']) is not int:
            raise ValueError(f'{label}[{i}].value must be exact int')
        if 'effect' in c and (type(c['effect']) is not str or not c['effect'].strip()):
            raise ValueError(f'{label}[{i}].effect must be non-empty exact str')
    return cases


def _derive_outcome(move, contract, scenarios, cov, mutations, cases, *, policy, controls=(), boundaries=(),
                    no_self_test=False):
    """Centralized derivation of policy-dependent effective policy, handler gaps, requirements, state verdict, and
    state reasons from validated evidence and an authenticated policy (Rule 8d). Neither the registered constructor nor
    the registered verdict evaluator accepts pre-derived requirements, verdicts, or policy exemptions from callers."""
    check_policy(policy)
    m = _check_move(move, 'move')
    _check_contract_entries(contract, 'contract')
    _check_scenario_results(scenarios, 'scenarios')
    _check_threshold_cases(cases, 'cases')
    if type(no_self_test) is not bool:
        raise ValueError(f'no_self_test must be exact bool, got {type(no_self_test).__name__}')
    if not mc._is_exact_type(controls, list, tuple) or any(type(c) is not str or '+' not in c for c in controls):
        raise ValueError('controls must be exact list/tuple of exact str containing "+"')
    if not mc._is_exact_type(boundaries, list, tuple):
        raise ValueError('boundaries must be exact list or tuple')
    for i, b in enumerate(boundaries):
        if type(b) is not tuple or len(b) != 3 or type(b[0]) is not str or not b[0].startswith('boundary ') or type(b[2]) is not str:
            raise ValueError(f'boundaries[{i}] must be exact 3-tuple (boundary name str, met, detail str)')
    specs = [_contract_spec(e) for e in contract]
    _check_self_test_policy(policy, m, specs, mutations, label='mutations', stored=False)
    eff = _effective_policy(policy, m, specs)
    gaps, requires = mc._handler_gaps(m, eff['handled'])
    reqs = mc._requirements(
        m, specs, cov, scenario_uses(scenarios), cases=cases, mutations=mutations, controls=controls,
        exemptions=eff['exemptions'], requires=requires, conditional=eff['conditional_exemptions'],
        boundaries=boundaries,
    )
    lane_counts = sum((Counter(s['status_counts']) for s in scenarios), Counter())
    unmapped = sum((Counter(s['unmapped_volatiles']) for s in scenarios), Counter())
    defining = mc.defining_state(m)
    state, state_reasons = mc.state_verdict(lane_counts, reqs, unmapped, defining, handler_gaps=gaps,
                                            lane_details=lane_details(scenarios))
    if state == 'PROVEN' and no_self_test:
        state, state_reasons = 'THIN', ['self-test not run']
    return eff, gaps, reqs, state, state_reasons


def diagnostic_derive_verdict(move, contract, scenarios, cov, mutations, cases, *, policy, controls=(), boundaries=(),
                              no_self_test=False):
    """DIAGNOSTIC: derive (requirements, state, state_reasons) under an explicit validated policy.
    Diagnostic-only; never produces a registered or promotable verdict."""
    _, _, reqs, state, state_reasons = _derive_outcome(
        move, contract, scenarios, cov, mutations, cases, policy=policy,
        controls=controls, boundaries=boundaries, no_self_test=no_self_test,
    )
    return reqs, state, state_reasons


def _build_diagnostic_record(move, facts, contract, scenarios, cov, mutations, provenance, cases, *, controls=(),
                             boundaries=(), no_self_test=False, pol):
    """Internal builder for diagnostic-only records (never produces RECORD_SCHEMA or a promotable record)."""
    check_policy(pol)
    if type(move) is not str or not move.strip():
        raise ValueError(f'move must be a non-empty exact str, got {move!r}')
    if type(facts) is not dict or type(facts.get('moves')) is not dict or move not in facts['moves']:
        raise ValueError(f'facts.moves must contain exact move dict for {move!r}')
    m = _check_move(facts['moves'][move], f'facts.moves[{move!r}]')
    if m['id'] != move:
        raise ValueError(f'move id {m["id"]!r} does not match requested {move!r}')
    eff, gaps, reqs, state, state_reasons = _derive_outcome(
        m, contract, scenarios, cov, mutations, cases, policy=pol,
        controls=controls, boundaries=boundaries, no_self_test=no_self_test,
    )
    unmapped = sum((Counter(s['unmapped_volatiles']) for s in scenarios), Counter())
    specs = [_contract_spec(e) for e in contract]
    entries = []
    for spec in specs:
        got = cov['entries'].get(spec['id'], Counter())
        item = dict(spec, encountered=int(got['encountered']),
                    outcomes={k: int(v) for k, v in sorted(got.items()) if k != 'encountered'})
        entries.append(item)
    for eid, got in sorted(cov['entries'].items()):
        if '+' in eid or eid.endswith((mc.SAME_TYPE, mc.UNKNOWN_ENCOUNTER)):
            entries.append(dict(id=eid, kind='negative-control', encountered=int(got['encountered']),
                                outcomes={k: int(v) for k, v in sorted(got.items()) if k != 'encountered'}))
    fns_clean = {k: list(v) for k, v in sorted((m.get('fns') or {}).items())}
    return dict(schema=DIAGNOSTIC_RECORD_SCHEMA,
        diagnostic=True, promotable=False,
        harness_version=HARNESS_VERSION, move=move, name=m['name'],
        verdict=dict(state=state, public=PUBLIC_VERDICT),
        registry_eligible=False,
        policy_digest=digest(eff),
        contract_digest=digest(specs),
        reasons=dict(state=state_reasons, public='not certified by this harness; a --device run is diagnostic only'),
        backend=dict(state=provenance['backend'] + ' (transition.step_with_chance)',
                     public='not run' if provenance['device_leg'] == 'not run' else 'diagnostic only: ' + provenance['device_leg']),
        move_data=dict(type=m['type'], category=m['category'], base_power=m['basePower'], accuracy=m['accuracy'],
                       target=m['target'], secondaries=m['secondaries'], status=m['status'],
                       volatile=m['volatileStatus'], boosts=m['boosts'],
                       damage=m.get('damage'), ohko=bool(m.get('ohko')), fns=fns_clean),
        contract=entries,
        requirements=[dict(name=n, met=ok, detail=d) for n, ok, d in reqs],
        minimums=eff['minimums'],
        handler_gaps=gaps,
        thresholds=[dict(c, note=None) for c in cases] + [
            dict(label=f'{e["id"]} at 100%', note='a 100% effect has no not-applied side') for e in mc.effects(m)
            if e['chance'] >= 100 and e['kind'] != 'weather'],
        self_test=[dict(entry=x['entry'], leaf=x.get('leaf'),
                        leaves=list(x['leaves_named']) if 'leaves_named' in x else ([] if x.get('leaf') is None else [x['leaf']]),
                        detected=x['detected'],
                        attributed=x.get('attributed'), result=x.get('class') or mc.mutation_class(x),
                        blocking=x['blocking'], exempt=x.get('exempt'), detail=x.get('detail')) for x in mutations],
        coverage=dict(basis='lanes compared exactly to their end only (documented-class, unresolved and failed lanes '
                            'contribute nothing)',
                      uses=cov['uses'], hits=cov['hits'], misses=cov['misses'], crits=cov['crits'],
                      applied=dict(cov['applied']), eligible_applied=dict(cov['eligible_applied']),
                      eligible_not_applied=dict(cov['eligible_not_applied']),
                      unmet_precondition=dict(cov.get('unmet_precondition') or {})),
        compared=dict(scenarios=[dict(name=s['name'], lanes=s['lanes'], max_steps=s['steps'],
                                      requests_compared=s['requests_compared'], uses=s['uses'],
                                      status_counts=s['status_counts'], device=s.get('device'),
                                      cases=[c['label'] for c in s['cases']]) for s in scenarios],
                      battles=sum(s['lanes'] for s in scenarios),
                      requests_compared=sum(s['requests_compared'] for s in scenarios)),
        comparison=dict(compared=list(mc.COMPARED), not_compared=list(mc.NOT_COMPARED),
                        defining_state=[dict(state=s, compared=ok) for s, ok in mc.defining_state(m)],
                        turn_local_volatiles=dict(mc.TURN_LOCAL),
                        harness_limits=['one forme per base species per side (Custom Game names a forme by its base '
                                        'species on the protocol)', 'teams are authored; levels are the random-battle '
                                        'levels; filler moves come from the Gen 3 random-battle pools']),
        unmapped_volatiles=dict(unmapped), provenance=provenance,
        deferred_classes={k[len('DEFERRED:'):]: dict(lanes=v, description=DEFERRED_CLASSES.get(k[len('DEFERRED:'):]))
                          for k, v in sum((Counter(s['status_counts']) for s in scenarios), Counter()).items()
                          if k.startswith('DEFERRED:')})


def diagnostic_record(move, facts, contract, scenarios, cov, mutations, provenance, cases, *, policy, controls=(),
                      boundaries=(), no_self_test=False):
    """DIAGNOSTIC: build a diagnostic-only record under a validated policy. Marked diagnostic=True, promotable=False,
    DIAGNOSTIC_RECORD_SCHEMA; never accepted on the registered path and never promoted."""
    check_policy(policy)
    return _build_diagnostic_record(move, facts, contract, scenarios, cov, mutations, provenance, cases,
                                    controls=controls, boundaries=boundaries, no_self_test=no_self_test, pol=policy)


def _verify_derived_obligations_and_verdict(rec, pol, move_from_rec, expected_policy, expected_gaps):
    """Rule 8d + Rule 2b: validate stored evidence structures by exact keys & primitive types, re-derive the complete
    required policy-dependent obligation inventory (including static exemptions, conditional same_current_type
    exemptions, blocking/errored self-test rows, and handler requirements), and enforce the verdict it implies."""
    mid = rec['move']
    mins = mc.check_minimums(mc.MINIMUMS)
    # 1. Validate coverage (exact keys and exact non-negative ints — no bool/float)
    cov = rec.get('coverage')
    _check_exact_keys(cov, _COVERAGE_KEYS, 'record.coverage')
    if type(cov['basis']) is not str:
        raise ValueError('record.coverage.basis must be exact str')
    for ik in ('uses', 'hits', 'misses', 'crits'):
        if type(cov[ik]) is not int or cov[ik] < 0:
            raise ValueError(f'record.coverage.{ik} must be non-negative exact int')
    for mk in ('applied', 'eligible_applied', 'eligible_not_applied', 'unmet_precondition'):
        _check_int_map(cov[mk], f'record.coverage.{mk}')
    # 2. Validate compared scenarios and aggregate counts
    comp = rec.get('compared')
    _check_exact_keys(comp, _COMPARED_KEYS, 'record.compared')
    if type(comp['battles']) is not int or comp['battles'] < 0:
        raise ValueError('record.compared.battles must be non-negative exact int')
    if type(comp['requests_compared']) is not int or comp['requests_compared'] < 0:
        raise ValueError('record.compared.requests_compared must be non-negative exact int')
    scs = comp['scenarios']
    if type(scs) is not list:
        raise ValueError('record.compared.scenarios must be exact list')
    lane_counts = Counter()
    total_lanes, total_reqs = 0, 0
    scenario_names = []
    scenario_uses_all = {}
    for i, s in enumerate(scs):
        _check_exact_keys(s, _STORED_SCENARIO_KEYS, f'record.compared.scenarios[{i}]')
        if type(s['name']) is not str or not s['name'].strip():
            raise ValueError(f'record.compared.scenarios[{i}].name must be non-empty exact str')
        for ik in ('lanes', 'max_steps', 'requests_compared', 'uses'):
            if type(s[ik]) is not int or s[ik] < 0:
                raise ValueError(f'record.compared.scenarios[{i}].{ik} must be non-negative exact int')
        _check_int_map(s['status_counts'], f'record.compared.scenarios[{i}].status_counts')
        if s['device'] is not None:
            _check_json_value(s['device'], f'record.compared.scenarios[{i}].device')
        if type(s['cases']) is not list or any(type(c) is not str for c in s['cases']):
            raise ValueError(f'record.compared.scenarios[{i}].cases must be exact list of exact str')
        lane_counts.update(s['status_counts'])
        total_lanes += s['lanes']
        total_reqs += s['requests_compared']
        scenario_names.append(s['name'])
        scenario_uses_all[s['name']] = s['uses']
    if comp['battles'] != total_lanes or comp['requests_compared'] != total_reqs:
        raise ValueError('record.compared totals do not match scenario sums')
    # 3. Validate unmapped_volatiles, deferred_classes, comparison.defining_state, thresholds
    unmapped = _check_int_map(rec.get('unmapped_volatiles'), 'record.unmapped_volatiles')
    expected_deferred = {k[len('DEFERRED:'):]: dict(lanes=v, description=DEFERRED_CLASSES.get(k[len('DEFERRED:'):]))
                         for k, v in lane_counts.items() if k.startswith('DEFERRED:')}
    if 'deferred_classes' in rec:
        _exact_json_equal(rec['deferred_classes'], expected_deferred, 'record.deferred_classes')
    cmp_sec = rec.get('comparison')
    if type(cmp_sec) is not dict or type(cmp_sec.get('defining_state')) is not list:
        raise ValueError('record.comparison.defining_state must be exact list')
    stored_defining = []
    for i, d in enumerate(cmp_sec['defining_state']):
        _check_exact_keys(d, _DEFINING_STATE_KEYS, f'record.comparison.defining_state[{i}]')
        if type(d['state']) is not str or type(d['compared']) is not bool:
            raise ValueError(f'record.comparison.defining_state[{i}] malformed')
        stored_defining.append((d['state'], d['compared']))
    for ds_name, ds_ok in mc.defining_state(move_from_rec):
        if (ds_name, ds_ok) not in stored_defining:
            raise ValueError(f'record.comparison.defining_state missing required {(ds_name, ds_ok)!r}')
    thresholds = rec.get('thresholds')
    if type(thresholds) is not list:
        raise ValueError('record.thresholds must be exact list')
    expected_threshold_reqs = set()
    for i, t in enumerate(thresholds):
        if type(t) is not dict or any(type(k) is not str for k in t):
            raise ValueError(f'record.thresholds[{i}] must be exact dict with exact str keys')
        if t.get('note') is None:
            for sk in ('label', 'field', 'expect'):
                if type(t.get(sk)) is not str or not t[sk].strip():
                    raise ValueError(f'record.thresholds[{i}].{sk} must be non-empty exact str')
            if 'value' not in t or type(t['value']) is not int:
                raise ValueError(f'record.thresholds[{i}].value must be exact int')
            if 'effect' in t and (type(t['effect']) is not str or not t['effect'].strip()):
                raise ValueError(f'record.thresholds[{i}].effect must be non-empty exact str')
            expected_threshold_reqs.add(f'threshold {t["label"]} ({t["expect"]})')
        else:
            if type(t.get('label')) is not str or type(t['note']) is not str:
                raise ValueError(f'record.thresholds[{i}] note entry malformed')
    # 4. Validate requirements list (exact keys, exact primitive types, no duplicates)
    raw_reqs = rec.get('requirements')
    if type(raw_reqs) is not list:
        raise ValueError('record.requirements must be exact list')
    req_by_name = {}
    reqs_tuples = []
    for i, r in enumerate(raw_reqs):
        _check_exact_keys(r, _REQUIREMENT_KEYS, f'record.requirements[{i}]')
        if type(r['name']) is not str or not r['name'].strip() or type(r['met']) is not bool or type(r['detail']) is not str:
            raise ValueError(f'record.requirements[{i}] malformed')
        if r['name'] in req_by_name:
            raise ValueError(f'record.requirements[{i}]: duplicate requirement {r["name"]!r}')
        req_by_name[r['name']] = r
        reqs_tuples.append((r['name'], r['met'], r['detail']))
    # 5. Enforce complete required obligation inventory from registered policy + stored evidence
    def _require_met(name, want_met):
        if name not in req_by_name:
            raise ValueError(f'record.requirements missing required obligation {name!r} for {mid}')
        if req_by_name[name]['met'] is not want_met:
            raise ValueError(f'record.requirements[{name!r}].met is {req_by_name[name]["met"]!r}, expected {want_met!r} for {mid}')
    _require_met('uses', cov['uses'] >= mins['uses'].value)
    expected_exec_reqs = {f'executed in {sn}' for sn in scenario_names}
    got_exec_reqs = {n for n in req_by_name if n.startswith('executed in ')}
    if got_exec_reqs != expected_exec_reqs:
        raise ValueError(f'record.requirements scenario execution inventory mismatch for {mid}')
    for sn in scenario_names:
        if scenario_uses_all[sn] == 0 and req_by_name[f'executed in {sn}']['met'] is not False:
            raise ValueError(f'record.requirements[executed in {sn}] cannot be met with 0 uses')
    want_hits = mc.foe_targeting(move_from_rec) or move_from_rec['target'] != 'self'
    if want_hits:
        _require_met('hits', cov['hits'] >= mins['hits'].value)
    elif 'hits' in req_by_name:
        raise ValueError(f'record.requirements has unexpected hits requirement for self move {mid}')
    for e in mc.effects(move_from_rec):
        _require_met(f'applied {e["id"]}', cov['applied'].get(e['id'], 0) >= mins['applied'].value)
        if e['chance'] < 100:
            _require_met(f'eligible non-application {e["id"]}',
                         cov['eligible_not_applied'].get(e['id'], 0) >= mins['eligible_not_applied'].value)
    for rname, r in req_by_name.items():
        if rname.startswith('applied '):
            eid = rname[len('applied '):]
            if r['met'] is not (cov['applied'].get(eid, 0) >= mins['applied'].value):
                raise ValueError(f'record.requirements[{rname!r}].met contradicts coverage.applied for {mid}')
        elif rname.startswith('eligible non-application '):
            eid = rname[len('eligible non-application '):]
            if r['met'] is not (cov['eligible_not_applied'].get(eid, 0) >= mins['eligible_not_applied'].value):
                raise ValueError(f'record.requirements[{rname!r}].met contradicts coverage.eligible_not_applied for {mid}')
    got_threshold_reqs = {n for n in req_by_name if n.startswith('threshold ')}
    if got_threshold_reqs != expected_threshold_reqs:
        raise ValueError(f'record.requirements threshold inventory mismatch for {mid}')
    # Contract obligations + independently derived conditional exemptions (ruled)
    exempt_star = {ex.entry: ex.reason for ex in pol.exemptions if ex.move == mid and ex.leaf == '*'}
    neg_controls = {e['id']: e['encountered'] for e in rec['contract'] if e['kind'] == 'negative-control'}
    st = rec['self_test']
    ruled = set()
    expected_contract_reqs = {}
    for e in rec['contract']:
        if e['kind'] == 'negative-control':
            continue
        eid = e['id']
        rn = f'contract {eid}'
        if eid in exempt_star:
            expected_contract_reqs[rn] = True
            continue
        cond = next((x for x in pol.conditional_exemptions if eid.startswith(x.entry_prefix)), None)
        if cond is not None and cond.rule == 'same_current_type':
            got_enc = e['encountered']
            same = neg_controls.get(eid + mc.SAME_TYPE, 0)
            unmet_n = cov['unmet_precondition'].get(eid, 0)
            unknown = neg_controls.get(eid + mc.UNKNOWN_ENCOUNTER, 0)
            total = got_enc + unmet_n
            if (not mc.dynamic_type_move(move_from_rec)
                    and got_enc == 0
                    and unknown == 0
                    and same >= mins['entry'].value
                    and total == same):
                expected_contract_reqs[rn] = True
                ruled.add(eid)
                continue
        if not e['placeable']:
            expected_contract_reqs[rn] = False
            continue
        det = [mt for mt in st if mt['entry'] == eid and mc.mutation_class(mt) == 'DETECTED']
        kind = mc.witness_kind(e)
        if det:
            expected_contract_reqs[rn] = True
        elif kind is None:
            expected_contract_reqs[rn] = False
        else:
            expected_contract_reqs[rn] = e['outcomes'].get('witness', 0) >= mins['entry'].value
    got_contract_reqs = {n: r['met'] for n, r in req_by_name.items() if n.startswith('contract ')}
    if got_contract_reqs != expected_contract_reqs:
        raise ValueError(f'record.requirements contract obligations do not match registered policy for {mid}')
    for rname, r in req_by_name.items():
        if rname.startswith('negative control '):
            nid = rname[len('negative control '):]
            if r['met'] is not (neg_controls.get(nid, 0) >= mins['entry'].value):
                raise ValueError(f'record.requirements[{rname!r}].met contradicts negative-control count for {mid}')
    # Self-test mutation obligations: every blocking or ERRORED mutation not in independently derived `ruled` MUST appear!
    expected_st_reqs = {}
    for mt in st:
        cls = mc.mutation_class(mt)
        rn = f'self-test {mt["entry"]} {mt.get("leaf") or ""}'.rstrip()
        if cls == 'ERRORED':
            expected_st_reqs[rn] = False
        elif mt['detected'] is None or not mt['blocking']:
            continue
        elif mt['entry'] in ruled and cls == 'SURVIVED':
            continue
        else:
            expected_st_reqs[rn] = (cls == 'DETECTED')
    got_st_reqs = {n: r['met'] for n, r in req_by_name.items() if n.startswith('self-test ')}
    if got_st_reqs != expected_st_reqs:
        raise ValueError(f'record.requirements self-test obligations do not match registered policy for {mid}')
    # Handler obligations from registered policy
    _, expected_requires = mc._handler_gaps(move_from_rec, expected_policy['handled'])
    expected_handler_names = {f'handler {h} ({tok})' for h, tok in expected_requires}
    got_handler_names = {n for n in req_by_name if n.startswith('handler ')}
    if got_handler_names != expected_handler_names:
        raise ValueError(f'record.requirements handler obligations do not match registered policy for {mid}')
    for h, tok in expected_requires:
        rn = f'handler {h} ({tok})'
        kind, _, arg = tok.partition(':')
        if kind == 'applied':
            _require_met(rn, cov['applied'].get(arg, 0) >= mins['applied'].value)
        elif kind == 'contract':
            _require_met(rn, expected_contract_reqs.get(f'contract {arg}') is True)
        elif kind not in ('outcome', 'role'):
            _require_met(rn, False)
    # Refuse unknown requirement categories
    for rname in req_by_name:
        if rname in ('uses', 'hits'):
            continue
        if not rname.startswith(('executed in ', 'applied ', 'eligible non-application ', 'threshold ',
                                 'contract ', 'negative control ', 'self-test ', 'handler ', 'boundary ')):
            raise ValueError(f'record.requirements has unrecognized obligation {rname!r} for {mid}')
    # 6. Validate verdict, reasons, and registry_eligible against re-derived state_verdict
    if rec.get('registry_eligible') is not False:
        raise ValueError(f'record.registry_eligible must be exact False, got {rec.get("registry_eligible")!r}')
    verdict = rec.get('verdict')
    _check_exact_keys(verdict, _VERDICT_KEYS, 'record.verdict')
    if type(verdict['state']) is not str or verdict['state'] not in _VALID_STATES:
        raise ValueError(f'record.verdict.state invalid: {verdict["state"]!r}')
    if type(verdict['public']) is not str or verdict['public'] != PUBLIC_VERDICT:
        raise ValueError(f'record.verdict.public must be {PUBLIC_VERDICT!r}, got {verdict["public"]!r}')
    reasons = rec.get('reasons')
    _check_exact_keys(reasons, _REASONS_KEYS, 'record.reasons')
    if type(reasons['state']) is not list or any(type(x) is not str for x in reasons['state']):
        raise ValueError('record.reasons.state must be exact list of exact str')
    if type(reasons['public']) is not str:
        raise ValueError('record.reasons.public must be exact str')
    want_state, want_reasons = mc.state_verdict(
        lane_counts, reqs_tuples, unmapped, stored_defining, handler_gaps=expected_gaps,
    )
    # Explicit --no-self-test downgrade: only weakens PROVEN -> THIN when self_test is empty
    is_no_self_test = (want_state == 'PROVEN' and not st
                       and verdict['state'] == 'THIN' and reasons['state'] == ['self-test not run'])
    if not is_no_self_test:
        if verdict['state'] != want_state:
            raise ValueError(f'record.verdict.state is {verdict["state"]!r}, but derived verdict is {want_state!r} for {mid}')
        got_reasons = reasons['state']
        if len(got_reasons) != len(want_reasons):
            raise ValueError(f'record.reasons.state does not match derived reasons for {mid}')
        for gr, wr in zip(got_reasons, want_reasons):
            if gr == wr:
                continue
            if re.fullmatch(r'[A-Z_]+: \d+ lanes', wr) and gr.startswith(wr + ' (') and gr.endswith(')'):
                continue
            raise ValueError(f'record.reasons.state entry {gr!r} does not match derived {wr!r} for {mid}')


def _verify_record(rec):
    """Private defence-in-depth consistency check run strictly behind the manifest byte-pin inside
    _load_committed_record(move_name). Never a public admission route."""
    if type(rec) is not dict or any(type(k) is not str for k in rec):
        raise ValueError(f'record: expected exact dict with exact str keys, got {type(rec).__name__}')
    if 'diagnostic' in rec or 'promotable' in rec:
        raise ValueError('record: diagnostic or candidate record cannot be used as a registered record')
    if 'policy' in rec:
        raise ValueError('record: partial policy summary is not allowed in a registered record')
    schema = rec.get('schema')
    if type(schema) is not str or schema != RECORD_SCHEMA:
        raise ValueError(f'record: expected schema {RECORD_SCHEMA!r}, got {schema!r}')
    if 'policy_digest' not in rec:
        raise ValueError('record: missing mandatory policy_digest')
    stored_digest = _check_sha256_hex(rec['policy_digest'], 'record.policy_digest')
    if 'contract_digest' not in rec:
        raise ValueError('record: missing mandatory contract_digest')
    stored_contract_digest = _check_sha256_hex(rec['contract_digest'], 'record.contract_digest')
    prov = rec.get('provenance')
    if type(prov) is dict:
        sim = prov.get('simulator')
        if type(sim) is dict and sim.get('compiled_tree') is not None:
            _check_sha256_hex(sim['compiled_tree'], 'record.provenance.simulator.compiled_tree')
    mid = rec.get('move')
    if type(mid) is not str or not mid.strip():
        raise ValueError('record.move must be a non-empty exact str')
    md = rec.get('move_data')
    _check_exact_keys(md, _MOVE_DATA_KEYS, 'record.move_data')
    if type(md['type']) is not str or type(md['category']) is not str or type(md['target']) is not str:
        raise ValueError('record.move_data: type, category, and target must be exact str')
    if type(md['base_power']) is not int:
        raise ValueError('record.move_data.base_power must be exact int')
    if not (md['accuracy'] is True or type(md['accuracy']) is int):
        raise ValueError('record.move_data.accuracy must be True or exact int')
    if md['damage'] is not None and not mc._is_exact_type(md['damage'], int, str):
        raise ValueError('record.move_data.damage must be None, exact int, or exact str')
    if type(md['ohko']) is not bool:
        raise ValueError('record.move_data.ohko must be exact bool')
    fns = md['fns']
    if type(fns) is not dict:
        raise ValueError('record.move_data.fns must be exact dict')
    for fk, fv in fns.items():
        if type(fk) is not str or type(fv) is not list or any(type(n) is not str for n in fv):
            raise ValueError('record.move_data.fns must map exact str to list of exact str')
    raw_contract = rec.get('contract')
    if type(raw_contract) is not list:
        raise ValueError('record.contract must be exact list')
    contract_specs = []
    for i, e in enumerate(raw_contract):
        if type(e) is not dict or any(type(k) is not str for k in e):
            raise ValueError(f'record.contract[{i}] must be exact dict with exact str keys')
        if e.get('kind') == 'negative-control':
            if set(e.keys()) != _NEG_CONTROL_KEYS:
                raise ValueError(f'record.contract[{i}]: negative-control requires exact keys {sorted(_NEG_CONTROL_KEYS)}')
            if type(e['id']) is not str or not ('+' in e['id'] or e['id'].endswith((mc.SAME_TYPE, mc.UNKNOWN_ENCOUNTER))):
                raise ValueError(f'record.contract[{i}].id must be exact str containing "+" or conditional suffix')
            if type(e['encountered']) is not int or e['encountered'] < 0:
                raise ValueError(f'record.contract[{i}].encountered must be non-negative exact int')
            _check_int_map(e['outcomes'], f'record.contract[{i}].outcomes')
            continue
        keys = set(e.keys())
        req = _CONTRACT_REQUIRED_KEYS | _STORED_CONTRACT_EXTRA_KEYS
        if not (req <= keys <= (req | _CONTRACT_OPTIONAL_KEYS)):
            raise ValueError(f'record.contract[{i}]: unexpected or missing keys {sorted(keys)}')
        if type(e['encountered']) is not int or e['encountered'] < 0:
            raise ValueError(f'record.contract[{i}].encountered must be non-negative exact int')
        _check_int_map(e['outcomes'], f'record.contract[{i}].outcomes')
        spec = {k: e[k] for k in e if k not in _STORED_CONTRACT_EXTRA_KEYS}
        _check_contract_entry(spec, f'record.contract[{i}]')
        contract_specs.append(_contract_spec(spec))
    expected_contract_digest = digest(contract_specs)
    if stored_contract_digest != expected_contract_digest:
        raise ValueError(f'record.contract_digest mismatch for {mid}: stored {stored_contract_digest}, expected {expected_contract_digest}')
    move_from_rec = _check_move(dict(
        id=mid, type=md['type'], category=md['category'], basePower=md['base_power'], accuracy=md['accuracy'],
        target=md['target'], secondaries=md['secondaries'], status=md['status'], volatileStatus=md['volatile'],
        boosts=md['boosts'], damage=md['damage'], ohko=md['ohko'], fns=fns,
    ), 'record.move_data')
    pol = load_policy()
    expected_policy = _effective_policy(pol, move_from_rec, contract_specs)
    expected_digest = digest(expected_policy)
    if stored_digest != expected_digest:
        raise ValueError(f'record.policy_digest mismatch for {mid}: stored {stored_digest}, expected {expected_digest}')
    _check_stored_minimums(rec.get('minimums'), expected_policy['minimums'])
    expected_gaps, _ = mc._handler_gaps(move_from_rec, expected_policy['handled'])
    _check_stored_handler_gaps(rec.get('handler_gaps'), expected_gaps)
    _check_self_test_policy(pol, move_from_rec, contract_specs, rec.get('self_test'), label='record.self_test', stored=True)
    _verify_derived_obligations_and_verdict(rec, pol, move_from_rec, expected_policy, expected_gaps)
    return rec


# ---------------------------------------------------------------------------------------------------- engine and bridge

# Explicit immutable allow-list of diagnostic engine-table patch targets (enumerated from actual negative-control
# callers: tests/test_gpu_engine_move_proof.py and the negative-control runs). Proof-authority and policy modules
# (move_proof, move_proof_contract, etc.) are excluded outright.
_PATCH_ALLOWLIST_MODULES = MappingProxyType({
    'secondary': 'gpu_engine.secondary',
    'effects': 'gpu_engine.effects',
})
_PATCH_ALLOWLIST_SPEC = MappingProxyType({
    ('secondary', 'EXTRA_CHANCES'): 'item',
    ('secondary', 'CONFUSION_MOVES'): 'attr',
    ('effects', 'DROP_BLOCK'): 'item',
})
PATCH_ALLOWLIST = _PATCH_ALLOWLIST_SPEC


def _check_patch_allowlist(allowlist):
    if type(allowlist) is not MappingProxyType:
        raise ValueError(f'PATCH_ALLOWLIST: expected MappingProxyType, got {type(allowlist).__name__}')
    if len(allowlist) != len(_PATCH_ALLOWLIST_SPEC) or set(allowlist.keys()) != set(_PATCH_ALLOWLIST_SPEC.keys()):
        raise ValueError('PATCH_ALLOWLIST: unexpected or modified allow-list keys')
    for k, want_mode in _PATCH_ALLOWLIST_SPEC.items():
        if type(k) is not tuple or len(k) != 2 or type(k[0]) is not str or type(k[1]) is not str:
            raise ValueError(f'PATCH_ALLOWLIST: malformed key {k!r}')
        if k[0] in ('move_proof', 'move_proof_contract') or k[0] not in _PATCH_ALLOWLIST_MODULES:
            raise ValueError(f'PATCH_ALLOWLIST: forbidden module {k[0]!r}')
        got_mode = allowlist[k]
        if type(got_mode) is not str or got_mode != want_mode:
            raise ValueError(f'PATCH_ALLOWLIST[{k!r}]: expected {want_mode!r}, got {got_mode!r}')
    return allowlist


def apply_patches(patches):
    """DIAGNOSTIC: patch an allow-listed engine-table source before tables are built (negative controls only).
    Refuses any target outside PATCH_ALLOWLIST by exact module identity and exact attribute name, validating exact
    primitive types before any conversion (Rule 2b). Proof-authority and policy modules are excluded outright."""
    allowlist = _check_patch_allowlist(PATCH_ALLOWLIST)
    if not mc._is_exact_type(patches, list, tuple):
        raise ValueError(f'patches must be exact list or tuple, got {type(patches).__name__}')
    parsed = []
    for i, text in enumerate(patches):
        if type(text) is not str or '=' not in text:
            raise ValueError(f'patches[{i}] must be exact str containing "="')
        target, raw_value = text.split('=', 1)
        parts = target.split('.')
        if len(parts) not in (2, 3) or any(type(p) is not str or not p or not p.isascii() for p in parts):
            raise ValueError(f'bad patch target {target!r}')
        mod_short, attr = parts[0], parts[1]
        if mod_short not in _PATCH_ALLOWLIST_MODULES:
            raise ValueError(f'patch module {mod_short!r} is not in the engine-table PATCH_ALLOWLIST')
        spec_key = (mod_short, attr)
        if spec_key not in allowlist:
            raise ValueError(f'patch target {mod_short}.{attr} is not in the engine-table PATCH_ALLOWLIST')
        mode = allowlist[spec_key]
        if mode == 'attr' and len(parts) != 2:
            raise ValueError(f'patch target {mod_short}.{attr} requires module.ATTR=JSON form')
        if mode == 'item' and len(parts) != 3:
            raise ValueError(f'patch target {mod_short}.{attr} requires module.ATTR.key=JSON form')
        key = _check_move_name(parts[2], f'patches[{i}] key') if mode == 'item' else None
        try:
            value = json.loads(raw_value, object_pairs_hook=_no_duplicate_keys)
        except ValueError as exc:
            raise ValueError(f'bad patch JSON in {text!r}: {exc}') from exc
        if spec_key == ('secondary', 'EXTRA_CHANCES'):
            if type(value) is not int or not (0 <= value <= 100):
                raise ValueError(f'secondary.EXTRA_CHANCES.{key} requires exact int in 0..100')
        elif spec_key == ('secondary', 'CONFUSION_MOVES'):
            if type(value) is not list or any(
                type(x) is not str or not x or not x.isascii() or not x.isalnum() or x != x.lower()
                for x in value
            ):
                raise ValueError('secondary.CONFUSION_MOVES requires exact list of lowercase alphanumeric exact str')
        elif spec_key == ('effects', 'DROP_BLOCK'):
            if type(value) is not list or len(value) != 7 or any(type(x) is not bool for x in value):
                raise ValueError(f'effects.DROP_BLOCK.{key} requires exact 7-element list of exact bool')
        parsed.append((text, _PATCH_ALLOWLIST_MODULES[mod_short], attr, mode, key, value))
    applied = []
    self_mod = sys.modules.get(__name__)
    for text, full_mod, attr, mode, key, value in parsed:
        module = importlib.import_module(full_mod)
        if (type(module) is not ModuleType
                or module is not sys.modules.get(full_mod)
                or getattr(module, '__name__', None) != full_mod
                or module is self_mod
                or module is mc):
            raise ValueError(f'refused unexpected module identity for {full_mod!r}')
        if attr not in module.__dict__:
            raise ValueError(f'module {full_mod!r} has no attribute {attr!r}')
        if mode == 'attr':
            if type(module.__dict__[attr]) is not tuple:
                raise ValueError(f'{full_mod}.{attr} is not an exact tuple')
            setattr(module, attr, tuple(value))
        else:
            table_dict = module.__dict__[attr]
            if type(table_dict) is not dict:
                raise ValueError(f'{full_mod}.{attr} is not an exact dict')
            table_dict[key] = value
        applied.append(text)
    return applied


class _Engine:
    """effect_probe.Engine with per-lane rows, and its tables as a step ARGUMENT: one compile serves the proof and every
    self-mutation of its tables (array leaves are arguments; any non-array leaf stays a constant)."""
    # gen3-PV14 D: _raw_rows carries explicit_happiness into transition.state_from_pool's optional happiness rows, which
    # both start_rows (numerical) and start_public_rows (public) initialise from.
    supports_happiness = True

    def __init__(self, ep, metadata, lanes):
        inner = self.inner = ep.Engine(metadata, lanes)
        self.lanes, self.destiny_bond, self.explicit_genders = lanes, inner.destiny_bond, None
        self.explicit_happiness = None
        jax, transition = inner.jax, inner.transition
        self.base_table = inner.table
        leaves, treedef = jax.tree_util.tree_flatten(inner.table)
        dynamic = [i for i, x in enumerate(leaves) if hasattr(x, 'shape')]
        static = {i: x for i, x in enumerate(leaves) if i not in set(dynamic)}
        def rebuild(dyn):
            out = [None] * len(leaves)
            for i, x in static.items():out[i] = x
            for i, x in zip(dynamic, dyn):out[i] = x
            return jax.tree_util.tree_unflatten(treedef, out)
        self._split = lambda table: [jax.tree_util.tree_flatten(table)[0][i] for i in dynamic]
        jstep = jax.jit(lambda s, a, dyn, c: transition.step_with_chance(s, a, rebuild(dyn), c))
        jmask = jax.jit(lambda s, dyn: transition.action_mask(s, rebuild(dyn)))
        self.set_table(inner.table)
        inner.step = lambda s, a, c: jstep(s, a, self._dyn, c)
        inner.mask = lambda s: jmask(s, self._dyn)

    def set_table(self, table):
        self.inner.table, self._dyn = table, self._split(table)

    def enable_device(self, belief_tables, compiler_options=None):
        self.inner.enable_device(belief_tables, compiler_options)

    def _raw_rows(self, rows):
        inner = self.inner
        from gpu_engine.team_pool import FIELDS
        pool = {name: np.asarray([[[m[name] for m in team] for team in lane] for lane in rows]) for name in FIELDS}
        flat = {name: v.reshape((-1,) + v.shape[2:]) for name, v in pool.items()}
        if self.explicit_happiness is not None:
            # [lanes][2][6] -> pool rows [2 * lanes, 6]; transition.state_from_pool (transition.py:146-147) reads it.
            # Absent (None): no 'happiness' key, so the state keeps state.py's default 255 exactly as before.
            flat['happiness'] = np.asarray(self.explicit_happiness, np.int32).reshape(2 * self.lanes, 6)
        pairs = np.arange(2 * self.lanes).reshape(self.lanes, 2)
        state = inner.transition.state_from_pool(flat, pairs, seed=0)
        if self.explicit_genders is not None:
            import jax.numpy as jnp
            state = state._replace(gender=jnp.asarray(np.asarray(self.explicit_genders), jnp.int32).reshape(state.gender.shape))
        return state

    def start_rows(self, rows, initial_ties):
        inner = self.inner
        return inner.jax.block_until_ready(inner.transition.initialize(self._raw_rows(rows), inner.table,
            tie_coin=inner._initial_coin(initial_ties)))

    def start_public_rows(self, rows, initial_ties):
        inner = self.inner
        init = inner.transition.initialize_with_public(self._raw_rows(rows), inner.table, belief_tables=inner.belief_tables,
            tie_coin=inner._initial_coin(initial_ties))
        return inner.jax.block_until_ready((init.state, init.trackers))

    def advance(self, *a):return self.inner.advance(*a)
    def advance_public(self, *a):
        if getattr(self, 'first_public_seconds', None) is None:
            t0 = time.time();out = self.inner.advance_public(*a);self.first_public_seconds = round(time.time() - t0, 1)
            return out                       # the first call carries the device step's compile (or cache load)
        return self.inner.advance_public(*a)
    def views(self, state):return self.inner.views(state)


class _Bridge:
    """effect_probe.Showdown, plus independent extra bridges for scenarios whose lanes use several set orders."""
    def __init__(self, node, root):
        from gpu_engine import effect_probe as ep
        self.node, self.root, self.inner = node, root, ep.Showdown(node, root)

    def ask(self, **command):return self.inner.ask(**command)
    def spawn(self):return _Bridge(self.node, self.root)
    def close(self):
        try:self.inner.close()
        except Exception:pass


# ---------------------------------------------------------------------------------------------------- identity

def _simulator_identity(node, showdown_root, metadata):
    """The pinned revision (engine_request_source.SHOWDOWN), the checkout's HEAD, and the compiled tree against the
    pool's (gender_policy.cjs compiledTree, as the v5 backend verifies it). certified only when all three agree."""
    from gpu_engine.engine_request_source import SHOWDOWN
    head = _showdown_head(showdown_root)
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    try:
        compiled = json.loads(subprocess.check_output([node, '-e', code, str(ROOT / 'gpu_engine/gender_policy.cjs'),
                                                       str(Path(showdown_root) / 'dist')], text=True, timeout=600))
    except Exception as error:
        compiled = dict(error=str(error)[:200])
    checks = dict(head_is_pinned=head == SHOWDOWN, compiled_tree_matches_pool=compiled == metadata.get('compiled_tree'),
                  pool_label_is_pinned=metadata.get('source_commit_label') == SHOWDOWN)
    return dict(certified=all(checks.values()), checks=checks, showdown_commit=head,
                compiled_tree=(compiled or {}).get('sha256'))


def _git_head():
    try:return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:return None


def _showdown_head(root):
    try:
        git = Path(root) / '.git'
        if git.is_file():git = (Path(root) / git.read_text().split('gitdir:', 1)[1].strip()).resolve()
        head = (git / 'HEAD').read_text().strip()
        if head.startswith('ref:'):
            ref = head.split()[1]
            for d in (git, (git / (git / 'commondir').read_text().strip()).resolve() if (git / 'commondir').exists() else git):
                if (d / ref).exists():return (d / ref).read_text().strip()
                packed = d / 'packed-refs'
                if packed.exists():
                    for line in packed.read_text().splitlines():
                        if line.endswith(' ' + ref):return line.split()[0]
            return None
        return head
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------------- main

def attributed(target, contract, move, fd):
    """Whether a self-mutation's first difference is attributable to its entry (pure): the step must hold a use of the
    move under proof whose role-holder is the entry's holder (a defender ability or item on the target, an attacker's
    on the user, a type on the target; a row of the move: any use), and a differing field must belong to that use's
    user or target (a mon field), to their sides (a side field), or to the weather for a weather move. A difference
    caught through another Pokemon carrying the same ability (the opposing Aggron's Rock Head) does not count."""
    if not fd or fd.get('step') == 'initial':return False
    eid = target['entry']
    e = next((x for x in contract if x['id'] == eid), None)
    def holds(u):
        if eid.startswith('row '):return True
        if e is None:return False
        mon = u['target_mon'] if e['side'] == 'defender' else u['user_mon']
        if e['kind'] == 'ability':return mon['ability'] == e['ref']
        if e['kind'] == 'item':return mon['item'] == e['ref']
        if e['kind'] == 'type':return e['ref'] in u['target_mon']['types']
        return False
    for u in fd.get('uses') or []:
        if not holds(u):continue
        mons = {tuple(x) for x in (u['user'], u['target']) if None not in x}
        sides = {m[0] for m in mons}
        for d in fd.get('diffs') or []:
            parts = d['field'].split(':')
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit() and (int(parts[0]), int(parts[1])) in mons:return True
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in sides:return True
            if parts[0].startswith('weather') and move.get('weather'):return True
    return False


def boundary_requirements(move, contract, scenarios, cov):
    """[(name, met, detail)] for modified thresholds (pure): each contract case whose entry modifies the move's accuracy
    or its secondary chance must meet the simulator's own modified threshold (audited with the draw) from both
    sides: a use whose draw is threshold - 1 and one whose draw is the threshold, with the simulator's result on each
    side (hit/miss; applied/not applied). A threshold equal to the plain one means the modifier did not act."""
    out = []
    plain = {'accuracy': move['accuracy'] if move['accuracy'] is not True else None,
             'secondary': min((x['chance'] for x in move['secondaries']), default=None)}
    want = {'accuracy': ('hit', 'miss'), 'secondary': ('applied', 'not_applied')}
    for sc in scenarios:
        for case in sc.get('lane_cases', []):
            for kind, tag in (('accuracy', '@acc'), ('secondary', '@sec')):
                if tag not in case['label'] or plain[kind] is None:continue
                obs = [k.split('|') for k in cov['rolls'] if k.split('|')[0].split('@')[0] == case['label'].split('@')[0]
                       and k.split('|')[1] == kind]
                # the simulator's threshold can be fractional (an evasion stage: 100 * 4/3); a draw d hits when d < t,
                # so the pair is ceil(t) - 1 (applies) and ceil(t) (does not)
                thr = sorted({float(o[3]) for o in obs})
                name = f'boundary {case["label"].split("@")[0]} {kind}'
                if any(n == name for n, _, _ in out):continue
                if not thr:out.append((name, False, 'no audited draw in its lanes'));continue
                mod = [t for t in thr if t != plain[kind]]
                if not mod:out.append((name, False, f'the modifier did not act: every audited threshold is the plain {plain[kind]}'));continue
                if len(mod) > 1:out.append((name, False, f'several modified thresholds {mod} in one entry\'s lanes'));continue
                t = mod[0]
                if t >= 100 and not _discriminating_rule(case['label'], kind):
                    out.append((name, False, f'threshold {t:g} (simulator) is 100 or more: no draw can miss, so the '
                                             'modifier has no observable boundary (unmet; never credited)'));continue
                if t >= 100:
                    # the reviewer's Compound Eyes ruling, and only it: no draw can miss at this threshold, so the modifier
                    # is shown only by a DISCRIMINATING roll, a draw at or above the plain threshold (a miss without the
                    # modifier) that the simulator hits with it
                    lo = math.ceil(plain[kind])
                    disc = sum(1 for o in obs if lo <= int(o[2]) < 100 and float(o[3]) == t and o[4] == want[kind][0])
                    out.append((name, disc >= 1, f'threshold {t:g} (simulator) is 100 or more: no miss side; discriminating '
                                                 f'draws {lo}..99 {want[kind][0]} x{disc}'))
                    continue
                c = math.ceil(t)
                below = sum(1 for o in obs if int(o[2]) == c - 1 and float(o[3]) == t and o[4] == want[kind][0])
                at = sum(1 for o in obs if int(o[2]) == c and float(o[3]) == t and o[4] == want[kind][1])
                out.append((name, below >= 1 and at >= 1, f'threshold {t:g} (simulator): draw {c - 1} {want[kind][0]} x{below}, '
                                                          f'draw {c} {want[kind][1]} x{at}'))
    return out


def _discriminating_rule(label, kind):
    """The discriminating-draw rule for a modified threshold of 100 or more applies to Compound Eyes' accuracy only
    (the reviewer's ruling); every other modifier at 100 or more stays unmet (pure)."""
    return kind == 'accuracy' and label.split('@')[0] == 'ability:compoundeyes:attacker'


def boundary_scenarios(move, scenarios, cov, lanes, steps):
    """Extra scenarios forcing the simulator's own modified threshold from both sides, for contract cases whose
    modified threshold the first run observed but did not straddle (rule: a modified accuracy or chance gets a forced
    pair at the actual boundary)."""
    out = []
    for sc in scenarios:
        for case in sc.get('lane_cases', []):
            for kind, tag, field in (('accuracy', '@acc', 'draws.0.6'), ('secondary', '@sec', 'secondary.0')):
                if tag not in case['label']:continue
                obs = [k.split('|') for k in cov['rolls'] if k.split('|')[0] == case['label'] and k.split('|')[1] == kind]
                plain = move['accuracy'] if kind == 'accuracy' else min((x['chance'] for x in move['secondaries']), default=None)
                thr = sorted({float(o[3]) for o in obs} - {plain})
                if len(thr) != 1 or not 0 < thr[0] or plain is None:continue
                t = math.ceil(thr[0]);base = case['label'].split('@')[0]
                if any(c['label'].startswith(base + '@bnd') for x in out for c in x['lane_cases']):continue
                # below 100: the pair straddling the threshold; at 100 or more (no miss side): discriminating draws, the
                # plain threshold and 99, each a miss without the modifier and a hit with it
                draws = ((t - 1, t) if t < 100 else (math.ceil(plain), 99)
                         if _discriminating_rule(case['label'], kind) and math.ceil(plain) < 100 else ())
                if not draws:continue
                cases = [dict(case, label=f'{base}@bnd{kind[:3]}{r}', force=dict(case['force'], **{field: r})) for r in draws]
                out.append(dict(name=f'boundary_{len(out) + 1}', lane_cases=cases, steps=CONTRACT_STEPS,
                                lanes=len(cases) * min(CONTRACT_REPEATS, lanes), move=sc['move'],
                                policy=dict(prefer=[sc['move'], None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
                                script_fallback='seeded'))
    return out


def digest(obj):
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _scenario_inventory(scenarios):
    """The proof's scenario inventory independent of the lane count (case labels, and the names of case-less
    scenarios): what a device run must match before its public verdict can be merged."""
    return sorted({c['label'] for sc in scenarios for c in sc.get('lane_cases', [])}
                  | {sc['name'] for sc in scenarios if not sc.get('lane_cases')})


def _prove(move_id, facts, metadata, ep, engine, showdown, args, device, provenance, out, run=None):
    t0 = time.time()
    move = facts['moves'][move_id]
    vocab = metadata['vocabulary']
    policy = load_policy()
    holders = lambda aid: holders_of(facts, aid, move_id)
    contract = mc.interaction_contract(move, facts, abilities=set(vocab['abilities']) & set(facts['formatAbilities']),
                                       items=set(vocab['items']) & set(facts['formatItems']), holders=holders)
    for e in contract:
        if e['kind'] == 'type':e['move_type'] = move['type']
    blockers = mc.blockers_from_contract(contract, facts)
    scenarios = build_scenarios(move_id, facts, contract, lanes=args.lanes, steps=args.steps)
    if args.scenarios:
        scenarios = [sc for sc in scenarios if sc['name'] in args.scenarios.split(',')]
    control_id = secondary_control(move, facts)
    control = facts['moves'][control_id] if control_id else None
    replay = _Replay()
    results = []
    def run_all(scs):
        nonlocal showdown
        for scenario in scs:
            try:results.append(_run_scenario(ep, engine, showdown, metadata, scenario, move, contract, blockers, device,
                                            record=replay, control=control))
            except Exception:
                import traceback
                results.append(dict(name=scenario['name'], lanes=scenario['lanes'], steps=scenario['steps'], cases=[],
                    status_counts={'HARNESS_ERROR': scenario['lanes']}, requests_compared=0, uses=0, outcome_kinds={},
                    coverage=mc.new_coverage(), coupled_roles={}, unmapped_volatiles={}, not_exact=[], device=None,
                    device_not_exact=[], error=traceback.format_exc()[-3000:]))
                showdown.close();showdown = _Bridge(args.node, args.showdown_root)
    run_all(scenarios)
    # Modified thresholds: force the simulator's own threshold from both sides where the first run did not.
    extra = [] if args.scenarios else boundary_scenarios(move, scenarios, mc.merge_coverage([r['coverage'] for r in results]),
                                                         args.lanes, args.steps)
    run_all(extra)
    scenarios = scenarios + extra
    cov = mc.merge_coverage([r['coverage'] for r in results])
    baseline_exact = exact_lanes(results)
    lane_counts = sum((Counter(r['status_counts']) for r in results), Counter())
    cases = [c['threshold'] for s in scenarios for c in s.get('lane_cases', []) if c.get('threshold')]
    t_proof = time.time() - t0
    # Self-mutation, ONE leaf at a time: only when every lane is exact (a failing proof needs no self-test to fail).
    # Credit only for a literal True detection whose first difference is attributed to the entry; an exception is
    # ERRORED (the proof is incomplete); nothing is excused by inference (move_proof_policy.json alone exempts).
    mutations = []
    if all(k == 'EXACT' or k.startswith('DEFERRED:') for k in lane_counts) and not args.no_self_test:
        for target in _mutation_targets(engine.base_table, metadata, move_id, contract, policy, move):
            if not target['leaves']:
                mutations.append(dict(entry=target['entry'], leaf=None, leaves_named=[], detected=None, attributed=None,
                                      blocking=False, detail=target.get('note')))
                continue
            engine.set_table(_mutate(engine.base_table, target['leaves']))
            detected, attributed_, where, unattributed = False, False, None, []
            try:
                for scenario in scenarios:
                    try:
                        r = _run_scenario(ep, engine, None, metadata, scenario, move, contract, blockers, None, replay=replay,
                                         stop_on_mismatch=True, control=control)
                    except Exception as error:
                        detected, where = 'errored', dict(scenario=scenario['name'], error=repr(error)[:300])
                        break
                    bad = [x for x in r['not_exact'] if x['status'] in ('MISMATCH', 'INITIAL_MISMATCH', 'ENGINE_INVALID_ACTION')]
                    # only a lane whose unmutated run was EXACT can show the mutation (a documented-class or stopped
                    # baseline lane contributes nothing)
                    bad = [x for x in bad if x['lane'] in baseline_exact.get(scenario['name'], ())]
                    for x in bad:
                        fd = x.get('first_divergence') or {}
                        info = dict(scenario=scenario['name'], case=x.get('case'), step=fd.get('step'),
                                    fields=[d['field'] for d in fd.get('diffs', [])][:4])
                        if attributed(target, contract, move, fd):
                            detected, attributed_, where = True, True, info
                            break
                        unattributed.append(info)
                    if attributed_:break
                if detected is False and unattributed:detected = True       # caught, but not through the entry
            finally:
                engine.set_table(engine.base_table)
            m = dict(entry=target['entry'], leaf=target['leaf'], leaves_named=[target['leaf']], detected=detected,
                     attributed=attributed_, blocking=target['blocking'], exempt=target.get('exempt'))
            m['class'] = mc.mutation_class(m)
            m['detail'] = (where if m['class'] in ('DETECTED', 'ERRORED') else
                           dict(first_unattributed=unattributed[0], unattributed_lanes=len(unattributed)) if unattributed
                           else 'every scenario still exact')
            mutations.append(m)
    t_self = time.time() - t0 - t_proof
    controls = sorted({e for s in scenarios for c in s.get('lane_cases', []) for e in c['entries'] if '+' in e})
    rec = diagnostic_record(move_id, facts, contract, results, cov, mutations, provenance, cases,
                            policy=policy, controls=controls,
                            boundaries=boundary_requirements(move, contract, scenarios, cov),
                            no_self_test=args.no_self_test)
    rec['seconds'] = dict(proof=round(t_proof, 1), self_test=round(t_self, 1))
    rec['comparison']['out_of_format'] = mc.out_of_format(move, facts,
        abilities=set(vocab['abilities']) & set(facts['formatAbilities']), items=set(vocab['items']) & set(facts['formatItems']))
    rec['scenario_inventory'] = _scenario_inventory(scenarios)
    for r in results:r['coverage'] = dict(r['coverage'], cases={k: dict(v) for k, v in r['coverage']['cases'].items()})
    (out / f'{move_id}.json').write_text(json.dumps(dict(diagnostic=True, promotable=False, record=rec,
                                                          scenarios=results, run=run or {}), indent=1,
                                                     default=str) + '\n')
    return rec, showdown


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('moves', nargs='*')
    parser.add_argument('--team-pool')
    parser.add_argument('--showdown-root')
    parser.add_argument('--node', default='node')
    parser.add_argument('--out')
    parser.add_argument('--lanes', type=int, default=DEFAULT_LANES)
    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    parser.add_argument('--patch', action='append', default=[])
    parser.add_argument('--no-self-test', action='store_true', help='skip the self-mutation leg')
    parser.add_argument('--source-commit', default=None, help='the engine source commit (default: git rev-parse HEAD)')
    parser.add_argument('--device', action='store_true', help='DIAGNOSTIC: also run the device public step (step_with_public) '
                        'on every lane and keep its comparisons in --out; never written into a registered record')
    parser.add_argument('--device-low-optimization', action='store_true', help='compile step_with_public with LOW_OPTIMIZATION')
    parser.add_argument('--device-eager', action='store_true', help='run step_with_public op by op (no compile): a CPU check '
                        'of a device job before it is allocated')
    parser.add_argument('--scenarios', default=None, help='comma-separated scenario names to run (a check run)')
    args = parser.parse_args(argv)
    if not (args.team_pool and args.showdown_root and args.out):parser.error('--team-pool, --showdown-root and --out are required')
    out = Path(args.out);out.mkdir(parents=True, exist_ok=False)
    patched = apply_patches(args.patch)
    from gpu_engine import effect_probe as ep
    metadata, _ = ep.load_pool(args.team_pool, None)
    identity = _simulator_identity(args.node, args.showdown_root, metadata)
    facts = load_facts(args.node, args.showdown_root, args.moves)
    engine = _Engine(ep, metadata, args.lanes)
    showdown = _Bridge(args.node, args.showdown_root)
    device = None
    if args.device:
        plans = []
        for move in args.moves:
            mv = facts['moves'][move]
            contract = mc.interaction_contract(mv, facts, abilities=set(metadata['vocabulary']['abilities']) & set(facts['formatAbilities']),
                                               items=set(metadata['vocabulary']['items']) & set(facts['formatItems']), holders=lambda a: [1])
            for e in contract:e['move_type'] = mv['type']
            plans += build_scenarios(move, facts, contract, lanes=args.lanes, steps=args.steps)
        teams = {json.dumps(lane_teams(sc, l), sort_keys=True): lane_teams(sc, l) for sc in plans for l in range(sc['lanes'])}
        device = ep.Device.for_scenarios([dict(teams=t) for t in teams.values()], showdown, args.showdown_root, metadata, args.lanes)
        if args.device_eager:engine.inner.enable_device(device.belief_tables, None, eager=True)
        else:engine.enable_device(device.belief_tables, ep.LOW_OPTIMIZATION if args.device_low_optimization else None)
    import jax
    provenance = dict(engine_source=args.source_commit or _git_head() or None, simulator=identity, format=FORMAT,
                      seed=SEED, backend=jax.default_backend(),
                      device_leg=('transition.step_with_public on ' + jax.default_backend()
                                  + (' (low-optimisation compile)' if args.device_low_optimization else '')
                                  if args.device else 'not run'),
                      lanes=args.lanes, patched=patched)
    simulator_certified = identity['certified'] and not patched and not args.scenarios and not args.device_eager
    summary = dict(diagnostic=True, promotable=False, provenance=provenance,
                   simulator_certified=simulator_certified, moves={})
    run = dict(diagnostic=True, promotable=False, simulator_certified=simulator_certified, patched=patched,
               scenarios_filter=args.scenarios, eager=args.device_eager,
               device=args.device, backend=jax.default_backend(), lanes=args.lanes)
    try:
        for move in args.moves:
            if move not in facts['moves']:raise KeyError(f'not a Gen 3 move: {move}')
            rec, showdown = _prove(move, facts, metadata, ep, engine, showdown, args, device, provenance, out, run=run)
            summary['moves'][move] = dict(diagnostic=True, promotable=False,
                state=rec['verdict']['state'], public=rec['verdict']['public'],
                reasons=rec['reasons']['state'][:6], seconds=rec['seconds'], battles=rec['compared']['battles'],
                requests=rec['compared']['requests_compared'], uses=rec['coverage']['uses'],
                self_test=dict(Counter(x['result'] for x in rec['self_test'])))
            summary['device_first_step_seconds'] = getattr(engine, 'first_public_seconds', None)
            print(json.dumps(dict(move=move, **summary['moves'][move]), default=str), flush=True)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
    finally:
        showdown.close()
    if not simulator_certified:
        print(json.dumps(dict(diagnostic=True, promotable=False,
                              note='diagnostic run only (not simulator-certified); no registered records written',
                              identity=identity, patched=patched)), flush=True)
        return 2
    print(json.dumps(dict(diagnostic=True, promotable=False,
                          note='diagnostic-only collector: no registered records or manifest updated',
                          moves=len(summary['moves']))), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
