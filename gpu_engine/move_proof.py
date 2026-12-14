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

No record written by this harness is eligible for the proven-mechanics registry (``registry_eligible`` is always false):
eligibility needs a public certification that this harness does not perform.

How a battle is played (the effect probe's machinery, ``gpu_engine/effect_probe.py``): authored sets filled by
``effect_probe.cjs`` (``team_rows.cjs``'s row builder), so Showdown and the engine start from the same rows; Showdown
runs a Custom Game at the pinned checkout (one forme per base species per side: Custom Game's protocol names a forme
by its base species); every request sends one semantic chance tape to both engines, drawn per lane and step, with
forced coordinates where a scenario needs a roll on one side of a threshold; choices come from a seeded policy over
the request mask (scripted where an interaction needs Protect or a Substitute first).

    python -m gpu_engine.move_proof MOVE [MOVE ...] --team-pool POOL.npz --showdown-root ROOT --node NODE \
        --out OUT_DIR [--records gpu_engine/move_proofs] [--lanes 64] [--steps 12] [--device] [--require state,public]

The run refuses to write records unless the simulator is the pinned revision, its compiled tree is the one the team
pool was built from, and nothing was patched. ``--patch module.NAME[.key]=JSON`` changes an engine table source
before the tables are built (a negative control); a patched run never writes records.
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
from types import MappingProxyType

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
                             'wrap'})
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
CRIT_THRESHOLD = (0, 1, 2, 4, 5, 8)


def _crit_threshold(move):
    """The [0,16) critical threshold of a damaging move (None for a status or fixed-damage move)."""
    if move['category'] == 'Status' or move['damage'] is not None or move['ohko']:return None
    return CRIT_THRESHOLD[min(5, max(1, int(move['critRatio'])))]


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
    for scenario in out:scenario['move'] = move_id
    return out


def _lane_case(scenario, lane):
    cases = scenario.get('lane_cases')
    return cases[lane % len(cases)] if cases else None


def lane_teams(scenario, lane):
    case = _lane_case(scenario, lane)
    return case['teams'] if case else scenario['teams']


# ---------------------------------------------------------------------------------------------------- tapes and policy

def _random_tape(ep, scenario, lane, step):
    r = random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|{step}')
    body = dict(draws=[[r.randrange(b) for b in ep.DRAW_BOUNDS] for _ in range(2)],
                secondary=[r.randrange(100) for _ in range(2)], sleep_talk=[r.randrange(60) for _ in range(2)],
                effect=[[r.randrange(b) for b in ep.EFFECT_BOUNDS] for _ in range(2)],
                phazing=[r.randrange(60) for _ in range(2)], shed_skin=[r.randrange(100) for _ in range(2)])
    aux = dict(entry_ties=[r.randrange(2), r.randrange(2)],
               initial_tie=random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|init').randrange(2))
    case = _lane_case(scenario, lane)
    if case:
        for field, value in case['force'].items():
            ep._set(body if ep._parse_field(field)[0] in body else aux, field, value)
    return body, aux


def _resolve(text, moves):
    """'move:<id>' -> 'move K' (1-based slot of the active's moves), else the text."""
    if text.startswith('move:'):
        mid = text.split(':', 1)[1]
        return f'move {moves.index(mid) + 1}' if mid in moves else ''
    return text


def policy_choice(scenario, lane, step, side, snap_side, moves):
    """A seeded legal choice from the request mask; '' when the side is not asked."""
    mask = snap_side['mask']
    if not any(mask):return ''
    active = snap_side['active'];bench = [k for k in range(6) if k != active]
    legal_moves = [i for i in range(4) if mask[i]]
    legal_switches = [bench[i] for i in range(5) if mask[4 + i]]
    scripted = None
    case = _lane_case(scenario, lane)
    if case and step in case['script']:scripted = case['script'][step][side]
    elif step < len(scenario.get('opening', [])):scripted = scenario['opening'][step][side]
    if scripted:
        text = _resolve(scripted, moves)
        if text.startswith('move ') and int(text.split()[1]) - 1 in legal_moves:return text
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


def _compare_full(ep, engine, view, snap, vocab, mask, unmapped):
    """The comparison contract (move_proof_contract.COMPARED): effect_probe.compare_lane with the transform fields
    (species, stats, types, ability, moves of every mon), then the volatile state of every living mon on and off the
    field, the side conditions, Wish, the linked trap and the weather."""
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
        # Gen 3 Wish (data/mods/gen4/moves.ts) stores no HP: it heals the receiver's half; only its turns are state.
        wish = sd.get('wish')
        check(f'{side}:wish_turns', (wish or {}).get('duration') or 0, int(view['wish_counter'][side]))
        for slot, m in enumerate(sd['mons']):
            p = f'{side}:{slot}:'
            if m['maxhp'] != int(view['max_hp'][side, slot]):
                check(p + 'max_hp', m['maxhp'], int(view['max_hp'][side, slot]))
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
    crit = rolls.get('critical')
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
                 record=None, stop_on_mismatch=False, control=None):
    """One scenario's lanes through both engines. Returns the scenario result with its coverage."""
    lanes = scenario['lanes']
    if lanes > engine.lanes:raise ValueError('scenario lanes exceed the engine batch')
    vocab = metadata['vocabulary']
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
    ties = [_random_tape(ep, scenario, i, 0)[1]['initial_tie'] for i in range(lanes)]
    snaps, audits, channels0, bridges = [None] * lanes, [None] * lanes, [None] * lanes, []
    for key, prepared in orders.items():
        members = [l for l in range(lanes) if json.dumps(lane_teams(scenario, l), sort_keys=True) == key]
        bridge = None if replay_calls is not None else (showdown if not bridges else showdown.spawn())
        _, started = ask(bridge, cmd='start', format=FORMAT, seed=[1, 2, 3, 4], cases=len(members),
                         sets=prepared['sets'], initial_ties=[ties[l] for l in members],
                         **({'device': True} if device is not None else {}))
        for j, l in enumerate(members):
            snaps[l] = started['snapshots'][j];audits[l] = started['audit']
            if device is not None:channels0[l] = started['channels'][j]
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
        d = _compare_full(ep, engine, ep.lane_view(arrays, i), snaps[i], vocab, mask[i], unmapped)
        case = _lane_case(scenario, i)
        rec = dict(lane=i, case=case['label'] if case else None, case_id=f"{scenario['name']}:{i}", status=None, steps=0, uses=0, first_divergence=None,
                   live=True, last=None, tail=snaps[i]['log_tail'])
        if initial_random:rec.update(status='UNRESOLVED_INITIAL_CHANCE', live=False, detail=initial_random[:3])
        elif d:rec.update(status='INITIAL_MISMATCH', live=False, first_divergence=dict(step='initial', diffs=d))
        if device is not None:
            rec['device'] = dict(status=None, state_equal=initial_equal, steps_compared=0, steps=[], refusal=None, numeric=0)
            if rec['live']:device.compare(scenario, rec, 'initial', host_trackers, host_b2, i, vocab, channels0[i], state=host_state)
        recs.append(rec)
    truncated = 0
    mixed_order_steps = 0     # device leg: compared steps whose lanes differ in which side moved first
    for step in range(scenario['steps']):
        if not any(r['live'] for r in recs):break
        if stop_on_mismatch and any(r['status'] in ('MISMATCH', 'INITIAL_MISMATCH') for r in recs):break
        pending = np.asarray(state.pending_residual);active = np.asarray(state.active)
        tapes, auxes, actions, choices = [], [], [], []
        for i in range(lanes):
            body, aux = _random_tape(ep, scenario, i, step)
            if pending[i] and recs[i]['last'] is not None:
                body, aux = recs[i]['last'][0], dict(recs[i]['last'][1], entry_ties=aux['entry_ties'])
            else:recs[i]['last'] = (body, aux)
            tapes.append(dict(schema=ep.TAPE_SCHEMA, nonce=f"{scenario['move']}:{scenario['name']}:{i}:{step}", **body,
                              entry_ties=list(aux['entry_ties']), resuming=bool(pending[i])))
            auxes.append(aux)
            sets = lane_sets[i]
            ch = [policy_choice(scenario, i, step, s, snaps[i]['sides'][s],
                                list(sets[s][snaps[i]['sides'][s]['active']]['moves']) if snaps[i]['sides'][s]['active'] is not None else [])
                  if recs[i]['live'] else '' for s in range(2)]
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
            d = _compare_full(ep, engine, ep.lane_view(arrays, i), sd['snapshot'], vocab, mask[i], unmapped)
            if d and all(x.get('deferred') for x in d):
                # only a documented difference class: kept, attributed, and the lane goes on being compared
                rec.setdefault('deferred', dict(cls=d[0]['deferred'], step=step, diffs=d, showdown_lines=fresh));d = []
            if d:
                rec.update(status='MISMATCH', live=False, first_divergence=dict(step=step, choices=choices[i],
                           engine_actions=actions[i], tape=tapes[i], diffs=d, showdown_lines=fresh,
                           uses=rec['step_uses']));continue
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
                not_exact=[r for r in recs if r['status'] != 'EXACT'])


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
_CONTRACT_REQUIRED_KEYS = frozenset({'id', 'kind', 'name', 'ref', 'side', 'why', 'placeable'})
_CONTRACT_OPTIONAL_KEYS = frozenset({'move_type', 'unplaced'})
_CONTRACT_KINDS = frozenset({'ability', 'item', 'type', 'volatile', 'state'})
_CONTRACT_SIDES = frozenset({'attacker', 'defender'})
_NEG_CONTROL_KEYS = frozenset({'id', 'kind', 'encountered', 'outcomes'})
_STORED_CONTRACT_EXTRA_KEYS = frozenset({'encountered', 'outcomes'})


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


def _load_committed_record(move_name):
    if (type(move_name) is not str or not move_name or not move_name.isascii()
            or not move_name.isalnum() or move_name != move_name.lower()):
        raise ValueError(f'move_name must be a lowercase alphanumeric exact str, got {move_name!r}')
    path = RECORDS_DIR / f'{move_name}.json'
    if not path.is_file():
        raise ValueError(f'no committed move-proof record for {move_name!r}')
    rec = load_record(path)
    if rec['move'] != move_name:
        raise ValueError(f'record move {rec["move"]!r} does not match requested {move_name!r}')
    return rec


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
    """The effective registered acceptance policy for a committed move (names in, records out)."""
    rec = _load_committed_record(move_name)
    move_from_rec, contract_entries = _move_and_contract_from_record(rec)
    return _effective_policy(load_policy(), move_from_rec, contract_entries)


def policy_digest(move_name):
    """SHA-256 of the effective registered acceptance policy for a committed move (names in, records out)."""
    return digest(effective_policy(move_name))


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
    return out


_MOVE_DATA_KEYS = frozenset({'type', 'category', 'base_power', 'accuracy', 'target', 'secondaries', 'status',
                               'volatile', 'boosts', 'damage', 'ohko', 'fns'})


def _build_record(move, facts, contract, scenarios, cov, reqs, state, state_reasons, public, mutations, provenance, cases, *,
                  pol, diagnostic):
    check_policy(pol)
    if type(move) is not str or not move.strip():
        raise ValueError(f'move must be a non-empty exact str, got {move!r}')
    if type(facts) is not dict or type(facts.get('moves')) is not dict or move not in facts['moves']:
        raise ValueError(f'facts.moves must contain exact move dict for {move!r}')
    m = _check_move(facts['moves'][move], f'facts.moves[{move!r}]')
    if m['id'] != move:
        raise ValueError(f'move id {m["id"]!r} does not match requested {move!r}')
    _check_contract_entries(contract, 'record.contract')
    unmapped = sum((Counter(s['unmapped_volatiles']) for s in scenarios), Counter())
    details = lane_details(scenarios)
    enriched_reasons = []
    for reason in state_reasons:
        bare = re.fullmatch(r'([A-Z_]+): (\d+) lanes', reason)
        if bare and bare.group(1) in details:
            enriched_reasons.append(f'{reason} ({details[bare.group(1)]})')
        else:
            enriched_reasons.append(reason)
    specs = [_contract_spec(e) for e in contract]
    entries = []
    for spec in specs:
        got = cov['entries'].get(spec['id'], Counter())
        item = dict(spec, encountered=int(got['encountered']),
                    outcomes={k: int(v) for k, v in sorted(got.items()) if k != 'encountered'})
        entries.append(item)
    for eid, got in sorted(cov['entries'].items()):
        if '+' in eid:entries.append(dict(id=eid, kind='negative-control', encountered=int(got['encountered']),
                                          outcomes={k: int(v) for k, v in sorted(got.items()) if k != 'encountered'}))
    eff = _effective_policy(pol, m, specs)
    gaps, _ = mc.handler_gaps(m, eff['handled'])
    fns_clean = {k: list(v) for k, v in sorted((m.get('fns') or {}).items())}
    out = dict(schema=DIAGNOSTIC_RECORD_SCHEMA if diagnostic else RECORD_SCHEMA,
        harness_version=HARNESS_VERSION, move=move, name=m['name'],
        verdict=dict(state=state, public=PUBLIC_VERDICT),
        registry_eligible=False,
        policy_digest=digest(eff),
        contract_digest=digest(specs),
        reasons=dict(state=enriched_reasons, public='not certified by this harness; a --device run is diagnostic only'),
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
        self_test=[dict(entry=x['entry'], leaf=x.get('leaf'), leaves=x['leaves_named'], detected=x['detected'],
                        attributed=x.get('attributed'), result=x.get('class') or mc.mutation_class(x),
                        blocking=x.get('blocking', True), exempt=x.get('exempt'), detail=x.get('detail')) for x in mutations],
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
    if diagnostic:
        out['diagnostic'] = True
    return out


def record(move, facts, contract, scenarios, cov, reqs, state, state_reasons, public, mutations, provenance, cases):
    """Build and authenticate a registered move-proof record using the committed registered policy exclusively."""
    out = _build_record(move, facts, contract, scenarios, cov, reqs, state, state_reasons, public, mutations,
                        provenance, cases, pol=load_policy(), diagnostic=False)
    return verify_record(out)


def diagnostic_record(move, facts, contract, scenarios, cov, reqs, state, state_reasons, public, mutations, provenance,
                      cases, *, policy):
    """DIAGNOSTIC: build a diagnostic record under an alternative policy. Marked diagnostic=True with
    DIAGNOSTIC_RECORD_SCHEMA and refused by write_record, verify_record, and load_record."""
    check_policy(policy)
    return _build_record(move, facts, contract, scenarios, cov, reqs, state, state_reasons, public, mutations,
                         provenance, cases, pol=policy, diagnostic=True)


def verify_record(rec):
    """Authenticate a registered move-proof record at the reading/writing boundary:
    - refuses diagnostic records and unauthenticated partial policy summaries;
    - requires exact 64 lowercase hex policy_digest and contract_digest;
    - validates move_data and every contract row in full (exact type, keys, primitive types by identity) and
      recomputes contract_digest from content (so adding/removing/altering any contract row refuses);
    - independently loads the registered committed policy (verifying POLICY_SHA256) and recomputes the effective policy
      and policy_digest from the record's own move_data and contract rows;
    - authenticates derived policy content stored in the record (minimums, handler_gaps, self_test blocking/exempt)."""
    if type(rec) is not dict:
        raise ValueError(f'record: expected exact dict, got {type(rec).__name__}')
    if 'diagnostic' in rec:
        raise ValueError('record: diagnostic record cannot be used as a registered record')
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
            if type(e['id']) is not str or '+' not in e['id']:
                raise ValueError(f'record.contract[{i}].id must be exact str containing "+"')
            if type(e['encountered']) is not int or e['encountered'] < 0:
                raise ValueError(f'record.contract[{i}].encountered must be non-negative exact int')
            outs = e['outcomes']
            if type(outs) is not dict or any(type(ok) is not str or type(ov) is not int for ok, ov in outs.items()):
                raise ValueError(f'record.contract[{i}].outcomes must map exact str to exact int')
            continue
        keys = set(e.keys())
        req = _CONTRACT_REQUIRED_KEYS | _STORED_CONTRACT_EXTRA_KEYS
        if not (req <= keys <= (req | _CONTRACT_OPTIONAL_KEYS)):
            raise ValueError(f'record.contract[{i}]: unexpected or missing keys {sorted(keys)}')
        if type(e['encountered']) is not int or e['encountered'] < 0:
            raise ValueError(f'record.contract[{i}].encountered must be non-negative exact int')
        outs = e['outcomes']
        if type(outs) is not dict or any(type(ok) is not str or type(ov) is not int for ok, ov in outs.items()):
            raise ValueError(f'record.contract[{i}].outcomes must map exact str to exact int')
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
    mins = rec.get('minimums')
    if type(mins) is not dict or mins != expected_policy['minimums']:
        raise ValueError(f'record.minimums does not match registered policy for {mid}')
    expected_gaps, _ = mc.handler_gaps(move_from_rec, expected_policy['handled'])
    gaps = rec.get('handler_gaps')
    if type(gaps) is not list or gaps != expected_gaps:
        raise ValueError(f'record.handler_gaps does not match registered policy for {mid}')
    st = rec.get('self_test')
    if type(st) is not list:
        raise ValueError('record.self_test must be exact list')
    selected_rows = _effective_row_exclusions(pol, move_from_rec, contract_specs)
    exempt_map = {(ex.entry, ex.leaf): ex.reason for ex in pol.exemptions if ex.move == mid}
    for i, x in enumerate(st):
        if (type(x) is not dict or type(x.get('entry')) is not str or type(x.get('blocking')) is not bool
                or (x.get('leaf') is not None and type(x['leaf']) is not str)
                or (x.get('exempt') is not None and type(x['exempt']) is not str)):
            raise ValueError(f'record.self_test[{i}] malformed')
    for i, x in enumerate(st):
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
                        for u in st
                    )
                    want_exempt = _format_leaf_exclusion(lx) if has_backing else None
            want_blocking = want_exempt is None
        if x.get('exempt') != want_exempt or x['blocking'] is not want_blocking:
            raise ValueError(f'record.self_test[{i}] ({eid} {leaf}) does not match registered policy for {mid}')
    return rec


def load_record(path):
    """Read and authenticate a registered move-proof record JSON file."""
    rec = json.loads(Path(path).read_text(), object_pairs_hook=_no_duplicate_keys)
    return verify_record(rec)


def write_record(path, rec):
    """Authenticate and write a registered move-proof record JSON file (never writes diagnostic records)."""
    verify_record(rec)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=str) + '\n')
    return p


# ---------------------------------------------------------------------------------------------------- engine and bridge

def apply_patches(patches):
    applied = []
    for text in patches:
        target, value = text.split('=', 1)
        value = json.loads(value)
        parts = target.split('.')
        module = importlib.import_module(f'gpu_engine.{parts[0]}')
        if len(parts) == 2:
            old = getattr(module, parts[1])
            setattr(module, parts[1], tuple(value) if isinstance(old, tuple) else value)
        elif len(parts) == 3:
            getattr(module, parts[1])[parts[2]] = tuple(value) if isinstance(getattr(module, parts[1]).get(parts[2]), tuple) else value
        else:raise ValueError(f'bad patch {text}')
        applied.append(text)
    return applied


class _Engine:
    """effect_probe.Engine with per-lane rows, and its tables as a step ARGUMENT: one compile serves the proof and every
    self-mutation of its tables (array leaves are arguments; any non-array leaf stays a constant)."""
    def __init__(self, ep, metadata, lanes):
        inner = self.inner = ep.Engine(metadata, lanes)
        self.lanes, self.destiny_bond, self.explicit_genders = lanes, inner.destiny_bond, None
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
                                policy=dict(prefer=[sc['move'], None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0])))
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
    exemptions = [_plain_policy(x) for x in policy.exemptions if x.move == move_id]
    gaps, requires = mc.handler_gaps(move, [_plain_policy(x) for x in policy.handled])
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
    unmapped = sum((Counter(r['unmapped_volatiles']) for r in results), Counter())
    defining = mc.defining_state(move)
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
    reqs = mc.requirements(move, contract, cov, scenario_uses(results), cases=cases,
                           mutations=mutations, controls=controls, exemptions=exemptions, requires=requires,
                           conditional=[_plain_policy(x) for x in policy.conditional_exemptions],
                           boundaries=boundary_requirements(move, contract, scenarios, cov))
    state, reasons = mc.state_verdict(lane_counts, reqs, unmapped, defining, handler_gaps=gaps,
                                      lane_details=lane_details(results))
    if state == 'PROVEN' and args.no_self_test:state, reasons = 'THIN', ['self-test not run']
    public = PUBLIC_VERDICT      # a device run's comparisons stay in the run's output (diagnostic only)
    rec = record(move_id, facts, contract, results, cov, reqs, state, reasons, public, mutations, provenance, cases)
    rec['seconds'] = dict(proof=round(t_proof, 1), self_test=round(t_self, 1))
    rec['comparison']['out_of_format'] = mc.out_of_format(move, facts,
        abilities=set(vocab['abilities']) & set(facts['formatAbilities']), items=set(vocab['items']) & set(facts['formatItems']))
    rec['contract_digest'] = digest(contract)
    rec['scenario_inventory'] = _scenario_inventory(scenarios)
    for r in results:r['coverage'] = dict(r['coverage'], cases={k: dict(v) for k, v in r['coverage']['cases'].items()})
    (out / f'{move_id}.json').write_text(json.dumps(dict(record=rec, scenarios=results, run=run or {}), indent=1,
                                                     default=str) + '\n')
    return rec, showdown


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('moves', nargs='*')
    parser.add_argument('--team-pool')
    parser.add_argument('--showdown-root')
    parser.add_argument('--node', default='node')
    parser.add_argument('--out')
    parser.add_argument('--records', default=None, help='write the per-move records here (never with --patch)')
    parser.add_argument('--lanes', type=int, default=DEFAULT_LANES)
    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    parser.add_argument('--patch', action='append', default=[])
    parser.add_argument('--no-self-test', action='store_true', help='skip the self-mutation leg (state cannot be PROVEN)')
    parser.add_argument('--require', default=None, help='verdict parts that must hold for exit 0: state only (public '
                        'certification is not performed by this harness)')
    parser.add_argument('--source-commit', default=None, help='the engine source commit (default: git rev-parse HEAD)')
    parser.add_argument('--device', action='store_true', help='DIAGNOSTIC: also run the device public step (step_with_public) '
                        'on every lane and keep its comparisons in --out; never written into a record\'s verdict')
    parser.add_argument('--device-low-optimization', action='store_true', help='compile step_with_public with LOW_OPTIMIZATION')
    parser.add_argument('--device-eager', action='store_true', help='run step_with_public op by op (no compile): a CPU check '
                        'of a device job before it is allocated')
    parser.add_argument('--scenarios', default=None, help='comma-separated scenario names to run (a check run)')
    args = parser.parse_args(argv)
    if not (args.team_pool and args.showdown_root and args.out):parser.error('--team-pool, --showdown-root and --out are required')
    if args.patch and args.records:parser.error('a patched run never writes records')
    require = set((args.require or 'state').split(','))
    if require != {'state'}:parser.error(f'--require takes state only (public certification is not performed here), not {args.require!r}')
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
    certified = identity['certified'] and not patched and not args.scenarios and not args.device_eager
    summary = dict(provenance=provenance, certified=certified, moves={})
    run = dict(certified=certified, patched=patched, scenarios_filter=args.scenarios, eager=args.device_eager,
               device=args.device, backend=jax.default_backend(), lanes=args.lanes)
    try:
        for move in args.moves:
            if move not in facts['moves']:raise KeyError(f'not a Gen 3 move: {move}')
            rec, showdown = _prove(move, facts, metadata, ep, engine, showdown, args, device, provenance, out, run=run)
            if args.records and certified:
                write_record(Path(args.records) / f'{move}.json', rec)
            summary['moves'][move] = dict(state=rec['verdict']['state'], public=rec['verdict']['public'],
                reasons=rec['reasons']['state'][:6], seconds=rec['seconds'], battles=rec['compared']['battles'],
                requests=rec['compared']['requests_compared'], uses=rec['coverage']['uses'],
                self_test=dict(Counter(x['result'] for x in rec['self_test'])))
            summary['device_first_step_seconds'] = getattr(engine, 'first_public_seconds', None)
            print(json.dumps(dict(move=move, **summary['moves'][move]), default=str), flush=True)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
    finally:
        showdown.close()
    if not certified:
        print(json.dumps(dict(error='not certified: no records written', identity=identity, patched=patched)), flush=True)
        return 2
    ok = all(v['state'] == 'PROVEN' for v in summary['moves'].values())
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
