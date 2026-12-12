"""Differential move proof: one Gen 3 move through the training engine and the pinned Showdown simulator.

For one move the harness builds authored scenarios from the move's own Gen 3 data (its type, category, accuracy,
secondary effects, target and flags), plays each scenario as many coupled battles, and compares the two engines'
states after every request. It is the engine half of the proven-mechanics registry: its output per move is a small
record (``gpu_engine/move_proofs/<move>.json``) saying what was compared, over how many battles and requests, which
interactions occurred, and the verdict.

How a battle is played (the effect probe's machinery, ``gpu_engine/effect_probe.py``, unchanged):

- the teams are authored sets filled by ``effect_probe.cjs`` (``team_rows.cjs``'s row builder), so Showdown and the
  engine start from the same rows; Showdown runs a Custom Game at the pinned checkout;
- every request sends one semantic chance tape (``pokezero.gpu_chance_tape.v6``) to both engines. The tape's
  coordinates are drawn uniformly per lane and step, so hits, misses, critical hits, damage rolls and secondary rolls
  vary across battles; a boundary scenario forces the accuracy and secondary coordinates to either side of the move's
  thresholds;
- choices come from a seeded policy that reads the request mask both engines agree on (a lane stops at its first
  difference), prefers the move under proof, and otherwise plays random legal moves and switches. Scripted opening
  choices force an interaction (a Substitute before the move);
- after every request the whole compared state must be equal: HP, max HP, fainted, status and its counters, item,
  PP, the active, stat stages, confusion, choice lock, Encore, Substitute HP, the optional counters, Destiny Bond,
  Attract, the mapped volatile set, the legal-action mask of both sides and the winner.

A lane ends EXACT, MISMATCH (the first differing request is kept), or with a harness status that is not a verdict on
the engine (UNRESOLVED: a chance role the tape does not couple; SHOWDOWN_ERROR; INITIAL_*). A move is PROVEN only when
every lane of every scenario is EXACT and the coverage floors hold (enough uses; every threshold the move has was
crossed both ways). ``--device`` adds the device public path (``transition.step_with_public``, the step the
collector and search run): its state must equal the plain step's bitwise on every request, and its public carry must
equal the public fold of Showdown's protocol lines (``effect_probe_device``).

    python -m gpu_engine.move_proof MOVE [MOVE ...] --team-pool POOL.npz --showdown-root ROOT --node NODE \
        --out OUT_DIR [--records gpu_engine/move_proofs] [--lanes 64] [--steps 12] [--device] [--patch ...]

``--patch module.NAME[.key]=JSON`` changes an engine table source (``gpu_engine.<module>``) before the tables are
built: the harness's own negative control (a deliberately wrong entry must fail). A patched run never writes records.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORD_SCHEMA = 'pokezero.move_proof.record.v1'
HARNESS_VERSION = 1
SEED = 'move-proof-v1'
FORMAT = 'gen3customgame@@@sleepclausemod'
DEFAULT_LANES = 64
DEFAULT_STEPS = 12
MIN_USES = 64              # executed uses of the move under proof, over all scenarios
LANE_STATUSES_NOT_VERDICT = ('UNRESOLVED', 'UNRESOLVED_INITIAL_CHANCE', 'SHOWDOWN_ERROR')

# Filler moves the policy may pick besides the move under proof come from the species' Gen 3 random-battle pools (the
# engine plays those today), minus moves whose chance roles or requests the coupled tape does not carry for arbitrary
# teams (a drag with two or more candidates, Sleep Talk's pick, Transform, Baton Pass's extra request, Encore, Focus
# Punch's charge message, Perish Song's forced ends, typed Hidden Power).
# Wrap: its residual order against another trap's (Block, Mean Look) is a tie the tape does not couple.
FILLER_EXCLUDED = frozenset({'roar', 'whirlwind', 'sleeptalk', 'transform', 'batonpass', 'encore', 'focuspunch',
                             'perishsong', 'destinybond', 'trick', 'memento', 'counter', 'mirrorcoat', 'solarbeam',
                             'wrap'})
MIN_FILLER = 4             # a species takes part only if its pool keeps this many usable filler moves
SAFE_ITEMS = ('Leftovers', 'Lum Berry', 'White Herb')

# Abilities whose holders a scenario should face, by what the move does. Each maps to the Showdown handler class
# the interaction exercises; a holder is taken from the random-battle sets (its level is the set's).
ABILITY_GROUPS = {
    'secondary': ('Shield Dust',),
    'drop': ('Clear Body', 'White Smoke', 'Hyper Cutter', 'Keen Eye'),
    'confusion': ('Own Tempo',),
    'flinch': ('Inner Focus',),
    'sound': ('Soundproof',),
    'par': ('Limber',), 'psn': ('Immunity',), 'tox': ('Immunity',), 'slp': ('Insomnia', 'Vital Spirit'),
    'brn': ('Water Veil',), 'frz': ('Magma Armor',),
    'status': ('Synchronize', 'Natural Cure', 'Shed Skin'),
    'attract': ('Oblivious', 'Cute Charm'),
    'ground': ('Levitate',),
    'electric': ('Volt Absorb',), 'water': ('Water Absorb',), 'fire': ('Flash Fire',),
    'damage': ('Wonder Guard', 'Shell Armor', 'Battle Armor', 'Sturdy', 'Thick Fat', 'Rock Head'),
    'weather': ('Cloud Nine', 'Air Lock', 'Sand Veil', 'Swift Swim', 'Chlorophyll', 'Rain Dish', 'Forecast'),
}
ATTACKER_ABILITIES = {'grace': 'Serene Grace', 'accuracy': ('Compound Eyes', 'Hustle')}


# ---------------------------------------------------------------------------------------------------- facts (node)

FACTS_SCRIPT = r"""
const root = process.argv[1];
const {Dex} = require(root + '/dist/sim');
const fs = require('fs');
const gen3 = Dex.forGen(3);
const sets = JSON.parse(fs.readFileSync(root + '/dist/data/random-battles/gen3/sets.json', 'utf8'));
const moves = {};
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
    selfSwitch: m.selfSwitch || null, forceSwitch: !!m.forceSwitch, heal: m.heal || null};
}
const species = {};
for (const [id, entry] of Object.entries(sets)) {
  const s = gen3.species.get(id);
  const pool = new Set(), abilities = new Set();
  for (const set of entry.sets) {(set.movepool || []).forEach(x => pool.add(x)); (set.abilities || []).forEach(x => abilities.add(x));}
  species[id] = {id, name: s.name, types: s.types, level: entry.level, spe: s.baseStats.spe, gender: s.gender || null,
    abilities: [...abilities].sort(), legal_abilities: Object.values(s.abilities), movepool: [...pool].sort()};
}
const typeChart = {};
for (const t of gen3.types.all()) typeChart[t.id] = t.damageTaken;
console.log(JSON.stringify({moves, species, typeChart}));
"""


def load_facts(node, showdown_root):
    out = subprocess.run([node, '-e', FACTS_SCRIPT, str(showdown_root)], check=True, capture_output=True, text=True,
                         timeout=300)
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


def thresholds(move):
    """The move's chance thresholds: (secondary chances below 100, accuracy below 100)."""
    chances = sorted({s['chance'] for s in move['secondaries'] if s['chance'] < 100})
    accuracy = move['accuracy'] if move['accuracy'] is not True and move['accuracy'] < 100 else None
    return chances, accuracy


def crit_threshold(move):
    """The [0,16) critical threshold of a damaging move (None for a status or fixed-damage move)."""
    if move['category'] == 'Status' or move['damage'] is not None or move['ohko']:return None
    return CRIT_THRESHOLD[min(5, max(1, int(move['critRatio'])))]


def effect_kinds(move):
    """What the move does, as ABILITY_GROUPS keys plus 'secondary'/'grace'/'accuracy' markers (pure)."""
    kinds = set()
    effects = [dict(status=move['status'], volatileStatus=move['volatileStatus'], boosts=move['boosts'])]
    effects += move['secondaries']
    if move['secondaries']:kinds.add('secondary')
    if any(s['chance'] < 100 for s in move['secondaries']):kinds.add('grace')
    for e in effects:
        if e.get('status'):kinds.update({e['status'], 'status'})
        if e.get('volatileStatus') == 'confusion':kinds.add('confusion')
        if e.get('volatileStatus') == 'flinch':kinds.add('flinch')
        if e.get('volatileStatus') == 'attract':kinds.add('attract')
        if e.get('boosts') and any(v < 0 for v in e['boosts'].values()) and move['target'] != 'self':kinds.add('drop')
    if move['flags'].get('sound'):kinds.add('sound')
    if move['weather']:kinds.add('weather')
    if move['category'] != 'Status':
        kinds.add('damage')
        if move['type'].lower() in ('ground', 'electric', 'water', 'fire'):kinds.add(move['type'].lower())
    if thresholds(move)[1] is not None:kinds.add('accuracy')
    return kinds


def usable_pool(facts, species, exclude=None):
    return [m for m in species['movepool'] if m not in FILLER_EXCLUDED and m != exclude
            and not m.startswith('hiddenpower') and m in facts['moves']]


def filler_moves(facts, species, exclude, count=3, avoid=()):
    pool = [m for m in usable_pool(facts, species, exclude) if m not in avoid]
    damaging = [m for m in pool if facts['moves'][m]['category'] != 'Status']
    status = [m for m in pool if facts['moves'][m]['category'] == 'Status']
    picked = damaging[:2] + status[:1]
    picked += [m for m in pool if m not in picked][:count - len(picked)]
    return picked[:count]


def member(facts, sid, moves, ability=None, item='', **extra):
    """An authored set. Its gender is always explicit (the species' fixed gender, else F for an even and M for an odd
    position in the sorted species list), so Showdown never samples one at battle start and both engines read the
    same value: Attract and Cute Charm then need no extra start-of-battle coupling."""
    s = facts['species'][sid]
    ability = ability or (s['abilities'][0] if s['abilities'] else s['legal_abilities'][0])
    gender = s.get('gender') or ('F' if sorted(facts['species']).index(sid) % 2 == 0 else 'M')
    moves = list(dict.fromkeys(moves))          # a repeated move would be two slots in the row, one in Showdown
    if not 1 <= len(moves) <= 4:raise ValueError(f'{sid}: {len(moves)} moves')
    out = dict(species=s['name'], moves=moves, ability=ability, item=item, gender=gender)
    out.update(extra)
    return out


def _pick(rng, candidates, taken):
    candidates = [c for c in candidates if c not in taken]
    return rng.choice(candidates) if candidates else None


def build_scenarios(move_id, facts, *, lanes=DEFAULT_LANES, steps=DEFAULT_STEPS):
    """The authored scenarios for one move (pure, deterministic in the move id and the Showdown data)."""
    move = facts['moves'][move_id]
    species = facts['species']
    rng = random.Random(f'{SEED}|{move_id}|teams')
    ids = sorted(sid for sid in species if len(usable_pool(facts, species[sid], move_id)) >= MIN_FILLER)
    kinds = effect_kinds(move)
    mtype = move['type']
    with_move = lambda sid, extra=(): ([move_id] + filler_moves(facts, species[sid], move_id, 3 - len(extra), avoid=extra)
                                       + list(extra))

    def holders(ability):
        return [sid for sid in ids if ability in species[sid]['abilities']]

    # Attackers: a STAB user, a fast and a slow user of another type, and the ability variants the move's thresholds
    # call for (Serene Grace for a secondary under 100%, Compound Eyes / Hustle for accuracy under 100%).
    stab = [sid for sid in ids if mtype in species[sid]['types']] or ids
    taken = set()
    attackers = []
    first = _pick(rng, stab, taken);taken.add(first);attackers.append(member(facts, first, with_move(first)))
    others = [sid for sid in ids if sid not in taken]
    fast = max(others, key=lambda sid: (species[sid]['spe'], sid));taken.add(fast)
    slow = min(others, key=lambda sid: (species[sid]['spe'], sid));taken.add(slow)
    attackers += [member(facts, fast, with_move(fast)), member(facts, slow, with_move(slow))]
    variants = []
    if 'grace' in kinds:
        sid = _pick(rng, holders('Serene Grace'), taken)
        if sid:taken.add(sid);variants.append(('Serene Grace', member(facts, sid, with_move(sid), 'Serene Grace')))
    if 'accuracy' in kinds:
        for ability in ATTACKER_ABILITIES['accuracy']:
            sid = _pick(rng, holders(ability), taken)
            if sid:taken.add(sid);variants.append((ability, member(facts, sid, with_move(sid), ability)));break
    attack_team = attackers + [m for _, m in variants]
    while len(attack_team) < 6:
        sid = _pick(rng, ids, taken);taken.add(sid)
        attack_team.append(member(facts, sid, with_move(sid) if len(attack_team) < 5 else filler_moves(facts, species[sid], move_id, 4)))
    attack_team = attack_team[:6]

    # Type matchups of the move's type, one defender per class that exists.
    by_class = defaultdict(list)
    for sid in ids:
        by_class[effectiveness(facts, mtype, species[sid]['types'])].append(sid)
    dtaken = set(s['species'].lower() for s in attack_team)
    def defender(sid, **kw):
        return member(facts, sid, filler_moves(facts, species[sid], move_id, 4), **kw)
    matchup, matchup_labels = [], []
    if move['category'] != 'Status' or move['target'] not in ('self', 'all', 'allySide', 'foeSide'):
        for value in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            sid = _pick(rng, [s for s in by_class.get(value, []) if s not in dtaken], set())
            if sid:dtaken.add(sid);matchup.append(defender(sid));matchup_labels.append(f'x{value:g} {species[sid]["name"]}')
    while len(matchup) < 6:
        sid = _pick(rng, [s for s in by_class.get(1.0, ids) if s not in dtaken], set());dtaken.add(sid)
        matchup.append(defender(sid));matchup_labels.append(f'x1 {species[sid]["name"]}')

    # Ability holders the move's effects meet, with items that interact (Lum Berry, White Herb).
    # Effect-specific holders first (a drop meets Keen Eye before a damaging move meets Sturdy): the generic damage
    # group only fills the seats the move's own effects leave.
    wanted = []
    for kind in sorted(kinds, key=lambda k: (k == 'damage', k)):
        for ability in ABILITY_GROUPS.get(kind, ()):
            if ability not in wanted:wanted.append(ability)
    ability_team, ability_labels, ataken = [], [], set(s['species'].lower() for s in attack_team)
    for k, ability in enumerate(wanted):
        if len(ability_team) == 6:break
        sid = _pick(rng, holders(ability), ataken)
        if not sid:continue
        ataken.add(sid)
        item = SAFE_ITEMS[k % len(SAFE_ITEMS)]
        ability_team.append(defender(sid, ability=ability, item=item))
        ability_labels.append(f'{ability} ({species[sid]["name"]}, {item})')
    while len(ability_team) < 6:
        sid = _pick(rng, ids, ataken);ataken.add(sid)
        item = SAFE_ITEMS[len(ability_team) % len(SAFE_ITEMS)]
        ability_team.append(defender(sid, item=item));ability_labels.append(f'{item} ({species[sid]["name"]})')

    # Mirror with Substitute: the defenders also carry the move and Substitute; they open with Substitute.
    mirror = []
    mtaken = set(s['species'].lower() for s in attack_team)
    for _ in range(6):
        sid = _pick(rng, ids, mtaken);mtaken.add(sid)
        mirror.append(member(facts, sid, ['substitute', move_id]
                             + filler_moves(facts, species[sid], move_id, 2, avoid=('substitute',))))

    policy = lambda pm, ps: dict(prefer=[move_id, None], p_move=[pm, 0.0], p_switch=list(ps))
    out = [
        dict(name='matchups', teams=[attack_team, matchup], covers=dict(defenders=matchup_labels),
             policy=policy(0.8, (0.1, 0.3))),
        dict(name='abilities', teams=[attack_team, ability_team], covers=dict(defenders=ability_labels,
             attackers=[v for v, _ in variants]), policy=policy(0.8, (0.1, 0.35))),
        dict(name='mirror_substitute', teams=[attack_team, mirror], covers=dict(defenders=['Substitute first, then the move']),
             policy=dict(prefer=[move_id, move_id], p_move=[0.7, 0.5], p_switch=[0.1, 0.15]),
             opening=[['', 'move 1']]),
    ]
    chances, accuracy = thresholds(move)
    crit = crit_threshold(move)
    if chances or accuracy is not None or crit is not None:
        # Forced coordinates either side of each threshold, every step, for the move user on side 0 (lead: the STAB
        # attacker; Serene Grace doubles the chance: its own lanes lead with the Serene Grace attacker).
        cases = []
        for c in chances:
            cases += [dict(lead=0, force={'secondary.0': c - 1}), dict(lead=0, force={'secondary.0': c})]
            grace = [i for i, m in enumerate(attack_team) if m['ability'] == 'Serene Grace']
            if grace and 2 * c <= 100:
                cases += [dict(lead=grace[0], force={'secondary.0': 2 * c - 1}),
                          dict(lead=grace[0], force={'secondary.0': min(99, 2 * c)})]
        if accuracy is not None:
            cases += [dict(lead=0, force={'draws.0.6': accuracy - 1}), dict(lead=0, force={'draws.0.6': accuracy})]
        if crit is not None:
            cases += [dict(lead=0, force={'draws.0.4': crit - 1, 'draws.0.6': 0}), dict(lead=0, force={'draws.0.4': crit, 'draws.0.6': 0})]
        out.append(dict(name='thresholds', teams=[attack_team, matchup], covers=dict(
            forced=[dict(c['force'], lead=attack_team[c['lead']]['species']) for c in cases]),
            policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]), lane_cases=cases))
    for scenario in out:
        scenario.update(move=move_id, lanes=lanes, steps=steps)
    return out


def lane_teams(scenario, lane):
    """The teams of one lane: a threshold lane leads with its case's attacker."""
    teams = scenario['teams']
    cases = scenario.get('lane_cases')
    if not cases:return teams
    lead = cases[lane % len(cases)]['lead']
    first = [teams[0][lead]] + [m for i, m in enumerate(teams[0]) if i != lead]
    return [first, teams[1]]


# ---------------------------------------------------------------------------------------------------- tapes and policy

def random_tape(ep, scenario, lane, step):
    r = random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|{step}')
    body = dict(draws=[[r.randrange(b) for b in ep.DRAW_BOUNDS] for _ in range(2)],
                secondary=[r.randrange(100) for _ in range(2)], sleep_talk=[r.randrange(60) for _ in range(2)],
                effect=[[r.randrange(b) for b in ep.EFFECT_BOUNDS] for _ in range(2)],
                phazing=[r.randrange(60) for _ in range(2)], shed_skin=[r.randrange(100) for _ in range(2)])
    aux = dict(entry_ties=[r.randrange(2), r.randrange(2)],
               initial_tie=random.Random(f'{SEED}|{scenario["move"]}|{scenario["name"]}|{lane}|init').randrange(2))
    cases = scenario.get('lane_cases')
    if cases:
        for field, value in cases[lane % len(cases)]['force'].items():
            ep._set(body if ep._parse_field(field)[0] in body else aux, field, value)
    return body, aux


def policy_choice(scenario, lane, step, side, snap_side, moves):
    """A seeded legal choice from the request mask both engines agree on; '' when the side is not asked."""
    mask = snap_side['mask']
    if not any(mask):return ''
    opening = scenario.get('opening', [])
    active = snap_side['active'];bench = [k for k in range(6) if k != active]
    legal_moves = [i for i in range(4) if mask[i]]
    legal_switches = [bench[i] for i in range(5) if mask[4 + i]]
    if step < len(opening) and opening[step][side]:
        text = opening[step][side]
        kind, value = text.split()
        if kind == 'move' and int(value) - 1 in legal_moves:return text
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

VOLATILE_MAP = {
    'substitute': lambda v, s, a: int(v['substitute_hp'][s, a]) > 0,
    'confusion': lambda v, s, a: int(v['confusion_counter'][s, a]) > 0,
    'leechseed': lambda v, s, a: bool(int(v['volatile'][s, a]) & 4),
    'ingrain': lambda v, s, a: bool(int(v['volatile'][s, a]) & 8),
    'destinybond': lambda v, s, a: bool(int(v['volatile'][s, a]) & 64),
    'attract': lambda v, s, a: bool(int(v['volatile'][s, a]) & 128),
    'flinch': lambda v, s, a: bool(int(v['volatile'][s, a]) & 1),
    'choicelock': lambda v, s, a: int(v['choice_move'][s, a]) > 0,
    'encore': lambda v, s, a: int(v['encore_counter'][s, a]) > 0,
    'perishsong': lambda v, s, a: int(v['perish_counter'][s, a]) > 0,
    'yawn': lambda v, s, a: int(v['yawn_counter'][s, a]) > 0,
    'partiallytrapped': lambda v, s, a: int(v['partial_trap_counter'][s, a]) > 0,
    'mustrecharge': lambda v, s, a: int(v['recharge_counter'][s, a]) > 0,
}


def compare_full(ep, engine, view, snap, vocab, mask, unmapped):
    """effect_probe.compare_lane plus max HP, bench Substitute HP and the mapped volatile set."""
    diffs = ep.compare_lane(view, snap, vocab, mask=mask, destiny_bond=engine.destiny_bond)
    for side in range(2):
        sd = snap['sides'][side];active = int(view['active'][side])
        for slot, m in enumerate(sd['mons']):
            if m['maxhp'] != int(view['max_hp'][side, slot]):
                diffs.append(dict(field=f'{side}:{slot}:max_hp', showdown=m['maxhp'], engine=int(view['max_hp'][side, slot])))
            if slot != active and int(view['substitute_hp'][side, slot]) != 0:
                diffs.append(dict(field=f'{side}:{slot}:bench_substitute_hp', showdown=0,
                                  engine=int(view['substitute_hp'][side, slot])))
        if sd['active'] is None or sd['active'] != active:continue
        m = sd['mons'][active]
        names = set(m['volatiles']['names'])
        for n in names - set(VOLATILE_MAP):unmapped[n] += 1
        fields = set(view)
        want = sorted(n for n in names & set(VOLATILE_MAP))
        got = sorted(n for n, f in VOLATILE_MAP.items() if _has(fields, n) and f(view, side, active))
        want = [n for n in want if _has(fields, n)]
        if m['hp'] > 0 and want != got:
            diffs.append(dict(field=f'{side}:{active}:volatile_set', showdown=want, engine=got))
    return diffs


def _has(fields, name):
    need = {'perishsong': 'perish_counter', 'yawn': 'yawn_counter', 'partiallytrapped': 'partial_trap_counter',
            'mustrecharge': 'recharge_counter'}.get(name)
    return need is None or need in fields


def new_lines(previous, current):
    """(lines a step appended, truncated?) from two consecutive log tails (the bridge keeps the last 40 lines)."""
    if previous is None:return list(current), False
    total = len(current)
    for added in range(total + 1):
        keep = total - added
        if keep == 0:return list(current), total >= 40
        if len(previous) >= keep and current[:keep] == previous[len(previous) - keep:]:return current[keep:], False
    return list(current), True


OUTCOME_KINDS = ('-miss', '-fail', '-immune', '-crit', '-supereffective', '-resisted', '-damage', '-status', '-start',
                 '-boost', '-unboost', '-activate', '-curestatus', '-heal', '-weather', '-fieldstart', '-sidestart',
                 '-singleturn', '-ohko', '-hitcount', '-nothing', '-clearboost', 'cant', 'faint')
STOP_KINDS = ('move', 'turn', 'upkeep', 'switch', 'drag', '', 't:')


def outcomes(lines, move_name):
    """Uses of the move under proof and the protocol lines that follow each, by kind (with the effect named for
    -start/-activate/-status and the stat for -boost/-unboost)."""
    uses, counts = 0, Counter()
    current = None
    for line in lines:
        parts = line.split('|')
        kind = parts[1] if len(parts) > 1 else ''
        if kind == 'move':
            current = parts[3] == move_name if len(parts) > 3 else False
            if current:uses += 1;counts['use'] += 1
            continue
        if kind in STOP_KINDS:current = None;continue
        if not current or kind not in OUTCOME_KINDS:continue
        detail = ''
        if kind in ('-start', '-activate', '-status', '-weather', '-fieldstart', '-sidestart', '-singleturn') and len(parts) > 3:
            detail = parts[3].replace('move: ', '')
        elif kind in ('-boost', '-unboost') and len(parts) > 3:detail = parts[3]
        elif kind in ('-fail', '-immune') and any(p.startswith('[from] ability:') for p in parts):detail = 'ability'
        counts[kind + (':' + detail if detail else '')] += 1
    return uses, counts


# ---------------------------------------------------------------------------------------------------- one scenario

def run_scenario(ep, engine, showdown, metadata, scenario, move_name, device=None):
    """One scenario's lanes through both engines (and, with ``device``, the device public step: its state must equal the
    plain step's on every request and its public carry the B2 fold of Showdown's channels)."""
    lanes = scenario['lanes']
    if lanes > engine.lanes:raise ValueError('scenario lanes exceed the engine batch')
    vocab = metadata['vocabulary']
    # One Showdown preparation per distinct lead order (threshold lanes reorder side 0); the engine needs one batch of
    # rows, so lanes that share an order share rows: lanes are grouped by order and the batch carries each lane's rows.
    orders = {}
    lane_rows, lane_sets = [], []
    for lane in range(lanes):
        teams = lane_teams(scenario, lane)
        key = json.dumps(teams, sort_keys=True)
        if key not in orders:
            prepared = showdown.ask(cmd='prepare', teams=teams)
            if prepared['vocabulary'] != vocab:raise ValueError('probe vocabulary differs from the pool metadata')
            orders[key] = prepared
        lane_rows.append(orders[key]['rows']);lane_sets.append(orders[key]['sets'])
    if len(orders) > 1:
        rows = _stack_rows(lane_rows, engine.lanes)
    else:
        rows = next(iter(orders.values()))['rows']
    genders = [orders[json.dumps(lane_teams(scenario, l), sort_keys=True)].get('genders') for l in range(lanes)]
    engine.explicit_genders = genders[0] if len(orders) == 1 else _stack_rows(genders, engine.lanes)
    ties = [random_tape(ep, scenario, i, 0)[1]['initial_tie'] for i in range(lanes)]
    # Showdown: one start per distinct order (the bridge starts `cases` battles of one set pair).
    battles = {}
    snaps, audits = [None] * lanes, [None] * lanes
    for key, prepared in orders.items():
        members = [l for l in range(lanes) if json.dumps(lane_teams(scenario, l), sort_keys=True) == key]
        battles[key] = members
    if len(orders) == 1:
        started = showdown.ask(cmd='start', format=FORMAT, seed=[1, 2, 3, 4], cases=lanes, sets=lane_sets[0], initial_ties=ties,
                               **({'device': True} if device is not None else {}))
        snaps = started['snapshots'];audits = [started['audit']] * lanes
        channels0 = started.get('channels') or [None] * lanes
        bridges = [(showdown, list(range(lanes)))]
    else:
        bridges = []
        channels0 = [None] * lanes
        for key, members in battles.items():
            bridge = showdown if not bridges else showdown.spawn()
            started = bridge.ask(cmd='start', format=FORMAT, seed=[1, 2, 3, 4], cases=len(members),
                                 sets=orders[key]['sets'], initial_ties=[ties[l] for l in members],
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
    unmapped, roles, outcome = Counter(), Counter(), Counter()
    recs = []
    for i in range(lanes):
        initial_random = [e for e in audits[i] if e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED')]
        d = compare_full(ep, engine, ep.lane_view(arrays, i), snaps[i], vocab, mask[i], unmapped)
        rec = dict(lane=i, status=None, steps=0, uses=0, first_divergence=None, live=True, last=None,
                   tail=snaps[i]['log_tail'])
        if initial_random:rec.update(status='UNRESOLVED_INITIAL_CHANCE', live=False, detail=initial_random[:3])
        elif d:rec.update(status='INITIAL_MISMATCH', live=False, first_divergence=dict(step='initial', diffs=d))
        rec['case_id'] = f"{scenario['name']}:{i}"
        if device is not None:
            rec['device'] = dict(status=None, state_equal=initial_equal, steps_compared=0, steps=[], refusal=None, numeric=0)
            if rec['live']:device.compare(scenario, rec, 'initial', host_trackers, host_b2, i, vocab, channels0[i], state=host_state)
        recs.append(rec)
    truncated = 0
    for step in range(scenario['steps']):
        if not any(r['live'] for r in recs):break
        pending = np.asarray(state.pending_residual);active = np.asarray(state.active)
        tapes, auxes, actions, choices = [], [], [], []
        for i in range(lanes):
            body, aux = random_tape(ep, scenario, i, step)
            if pending[i] and recs[i]['last'] is not None:
                body, aux = recs[i]['last'][0], dict(recs[i]['last'][1], entry_ties=aux['entry_ties'])
            else:recs[i]['last'] = (body, aux)
            tapes.append(dict(schema=ep.TAPE_SCHEMA, nonce=f"{scenario['move']}:{scenario['name']}:{i}:{step}", **body,
                              entry_ties=list(aux['entry_ties']), resuming=bool(pending[i])))
            auxes.append(aux)
            sets = lane_sets[i]
            ch = [policy_choice(scenario, i, step, s, snaps[i]['sides'][s],
                                [m for m in sets[s][snaps[i]['sides'][s]['active']]['moves']] if snaps[i]['sides'][s]['active'] is not None else [])
                  if recs[i]['live'] else '' for s in range(2)]
            choices.append(ch);actions.append([ep.engine_action(ch[s], int(active[i, s])) for s in range(2)])
        for _ in range(lanes, engine.lanes):tapes.append(tapes[0]);auxes.append(auxes[0]);actions.append(actions[0])
        live = [r['live'] for r in recs]
        if any(a < 0 for i, row in enumerate(actions[:lanes]) if live[i] for a in row):
            raise RuntimeError('policy produced an invalid engine action')
        actions = [[max(0, a) for a in row] for row in actions]
        results = [None] * lanes
        for bridge, members in bridges:
            reply = bridge.ask(cmd='step', tapes=[tapes[l] for l in members], choices=[choices[l] for l in members],
                               live=[live[l] for l in members])
            for j, l in enumerate(members):results[l] = reply['results'][j]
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
            sd = results[i]
            for e in sd['audit']:
                if e['kind'] == 'COUPLED':roles[e['role']] += 1
            unresolved = [e for e in sd['audit'] if e['kind'] == 'UNRESOLVED']
            if unresolved:rec.update(status='UNRESOLVED', live=False, detail=dict(step=step, unresolved=unresolved[:3], choices=choices[i]));continue
            if sd['error']:rec.update(status='SHOWDOWN_ERROR', live=False, detail=dict(step=step, error=sd['error'][:400], choices=choices[i]));continue
            if invalid[i]:rec.update(status='ENGINE_INVALID_ACTION', live=False, detail=dict(step=step, choices=choices[i]));continue
            fresh, cut = new_lines(rec['tail'], sd['snapshot']['log_tail']);truncated += cut
            rec['tail'] = sd['snapshot']['log_tail']
            uses, counts = outcomes(fresh, move_name)
            rec['uses'] += uses;outcome.update(counts)
            snaps[i] = sd['snapshot'];rec['steps'] += 1;compared.append(i)
            d = compare_full(ep, engine, ep.lane_view(arrays, i), sd['snapshot'], vocab, mask[i], unmapped)
            if d:
                rec.update(status='MISMATCH', live=False, first_divergence=dict(step=step, choices=choices[i],
                           engine_actions=actions[i], tape=tapes[i], diffs=d, showdown_lines=fresh));continue
            if sd['snapshot']['ended'] or bool(arrays['done'][i]):rec['live'] = False
        if device is not None:
            for i, rec in enumerate(recs):
                if not live[i]:continue
                rec['device']['state_equal'] &= step_equal
                if i in compared and rec['device']['status'] is None:
                    device.compare(scenario, rec, step, host_trackers, host_b2, i, vocab, results[i]['channels'])
    for bridge, _ in bridges[1:]:bridge.close()
    for rec in recs:
        if rec['status'] is None:rec['status'] = 'EXACT'
        for key in ('live', 'last', 'tail'):rec.pop(key)
        if device is not None:
            d = rec['device']
            if not d['state_equal']:d['status'] = 'STATE_DIVERGED'
            elif d['status'] is None:
                d['status'] = ('NOT_COMPARED' if not d['steps_compared']
                               else 'MISMATCH' if any(x['diffs'] for x in d['steps']) else 'EXACT')
            elif d['status'] == 'B2_LIMIT' and any(x['diffs'] for x in d['steps']):d['status'] = 'MISMATCH'
            d['first_open'] = next(({**x, 'diffs': x['diffs'][:6], 'channels': None} for x in d['steps'] if x['diffs']), None)
            d['steps'] = len(d['steps'])
    counts = Counter(r['status'] for r in recs)
    device_counts = dict(Counter(r['device']['status'] for r in recs)) if device is not None else None
    return dict(name=scenario['name'], covers=scenario.get('covers', {}), lanes=lanes, steps=scenario['steps'],
                sets=lane_sets[0], status_counts=dict(counts), requests_compared=sum(r['steps'] for r in recs),
                uses=sum(r['uses'] for r in recs), outcomes=dict(outcome), coupled_roles=dict(roles), device=device_counts,
                device_not_exact=[dict(lane=r['lane'], **{k: r['device'][k] for k in ('status', 'state_equal', 'refusal', 'first_open')})
                                  for r in recs if device is not None and r['device']['status'] != 'EXACT'][:8],
                unmapped_volatiles=dict(unmapped), log_tail_truncations=truncated,
                not_exact=[r for r in recs if r['status'] != 'EXACT'][:16])


def _stack_rows(lane_rows, total):
    """Per-lane team rows for the engine batch (padding lanes repeat lane 0)."""
    return [lane_rows[min(i, len(lane_rows) - 1)] if i < len(lane_rows) else lane_rows[0] for i in range(total)]


# ---------------------------------------------------------------------------------------------------- verdict

def verdict(move, scenarios):
    """PROVEN, FAILED, HARNESS_GAP or THIN, with the reasons (pure)."""
    counts = Counter()
    for s in scenarios:counts.update(s['status_counts'])
    bad = {k: v for k, v in counts.items() if k != 'EXACT'}
    if any(k in bad for k in ('MISMATCH', 'INITIAL_MISMATCH', 'ENGINE_INVALID_ACTION')):
        first = next(({'scenario': s['name'], **r} for s in scenarios for r in s['not_exact']
                       if r['status'] in ('MISMATCH', 'INITIAL_MISMATCH', 'ENGINE_INVALID_ACTION')), None)
        return 'FAILED', dict(lane_statuses=dict(counts), first=first)
    if bad:
        first = next(({'scenario': s['name'], **r} for s in scenarios for r in s['not_exact']), None)
        return 'HARNESS_GAP', dict(lane_statuses=dict(counts), first=first)
    uses = sum(s['uses'] for s in scenarios)
    outcome = Counter()
    for s in scenarios:outcome.update(s['outcomes'])
    thin = []
    if uses < MIN_USES:thin.append(f'{uses} uses < {MIN_USES}')
    chances, accuracy = thresholds(move)
    if accuracy is not None and not outcome.get('-miss'):thin.append('no miss observed')
    forced = [s for s in scenarios if s['name'] == 'thresholds']
    if (chances or accuracy is not None or crit_threshold(move) is not None) and not forced:thin.append('no threshold scenario')
    if thin:return 'THIN', dict(lane_statuses=dict(counts), reasons=thin)
    return 'PROVEN', dict(lane_statuses=dict(counts))


def record(move, facts, scenarios, verdict_value, detail, provenance):
    """The committed per-move record: what was compared, how much, what occurred, the verdict. Small by design."""
    m = facts['moves'][move]
    outcome = Counter()
    for s in scenarios:outcome.update(s['outcomes'])
    device_counts = Counter()
    for s in scenarios:device_counts.update(s.get('device') or {})
    device_ran = bool(device_counts)
    confirmed = device_ran and set(device_counts) == {'EXACT'}
    scope = None
    if verdict_value == 'PROVEN':
        scope = (f"proven on {provenance.get('backend', '?')} (step_with_chance); "
                 + ('device-confirmed (step_with_public, same lanes)' if confirmed
                    else 'device leg open: ' + json.dumps(dict(device_counts)) if device_ran else 'not device-confirmed'))
    return dict(schema=RECORD_SCHEMA, harness_version=HARNESS_VERSION, move=move, name=m['name'],
        verdict=verdict_value, scope=scope, device_confirmed=confirmed, device_lanes=dict(device_counts) or None,
        detail=detail, provenance=provenance,
        move_data=dict(type=m['type'], category=m['category'], base_power=m['basePower'], accuracy=m['accuracy'],
                       target=m['target'], secondaries=m['secondaries'], status=m['status'],
                       volatile=m['volatileStatus'], boosts=m['boosts']),
        compared=dict(scenarios=[dict(name=s['name'], lanes=s['lanes'], max_steps=s['steps'],
                                      requests_compared=s['requests_compared'], uses=s['uses'],
                                      status_counts=s['status_counts'], covers=s['covers']) for s in scenarios],
                      battles=sum(s['lanes'] for s in scenarios),
                      requests_compared=sum(s['requests_compared'] for s in scenarios),
                      uses=sum(s['uses'] for s in scenarios),
                      fields='hp, max_hp, fainted, status and counters, item, item_knocked, pp, active, boosts, '
                             'confusion, choice lock, encore, substitute_hp (active and bench), perish/yawn/partial-trap/'
                             'recharge counters, destiny bond, attract, mapped volatile set, both legal-action masks, winner'),
        outcomes=dict(sorted(outcome.items())),
        not_compared=['protocol text and message order (states only)', 'Showdown volatiles the engine has no leaf for '
                      '(listed in unmapped_volatiles)', 'interactions absent from the scenarios (see covers)',
                      'filler moves outside the Gen 3 random-battle pools and ' + ', '.join(sorted(FILLER_EXCLUDED))],
        unmapped_volatiles=dict(sum((Counter(s['unmapped_volatiles']) for s in scenarios), Counter())))


# ---------------------------------------------------------------------------------------------------- main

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


class Engine:
    """effect_probe.Engine with per-lane rows (a threshold scenario's lanes lead with different attackers)."""
    def __init__(self, ep, metadata, lanes):
        self.inner = ep.Engine(metadata, lanes)
        self.lanes, self.destiny_bond, self.explicit_genders = lanes, self.inner.destiny_bond, None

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

    def _per_lane(self, rows):
        return bool(rows) and isinstance(rows[0][0], list)     # [lane][side][slot]

    def start_rows(self, rows, initial_ties):
        inner = self.inner
        inner.explicit_genders = None if self._per_lane(rows) else self.explicit_genders
        if self._per_lane(rows):
            return inner.jax.block_until_ready(inner.transition.initialize(self._raw_rows(rows), inner.table,
                tie_coin=inner._initial_coin(initial_ties)))
        return inner.start(rows, initial_ties=initial_ties)

    def start_public_rows(self, rows, initial_ties):
        inner = self.inner
        inner.explicit_genders = None if self._per_lane(rows) else self.explicit_genders
        if self._per_lane(rows):
            init = inner.transition.initialize_with_public(self._raw_rows(rows), inner.table, belief_tables=inner.belief_tables,
                tie_coin=inner._initial_coin(initial_ties))
            return inner.jax.block_until_ready((init.state, init.trackers))
        return inner.start_public(rows, initial_ties=initial_ties)

    def advance(self, *a):return self.inner.advance(*a)
    def advance_public(self, *a):return self.inner.advance_public(*a)
    def views(self, state):return self.inner.views(state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('moves', nargs='+')
    parser.add_argument('--team-pool', required=True)
    parser.add_argument('--showdown-root', required=True)
    parser.add_argument('--node', default='node')
    parser.add_argument('--out', required=True)
    parser.add_argument('--records', default=None, help='write the per-move records here (never with --patch)')
    parser.add_argument('--lanes', type=int, default=DEFAULT_LANES)
    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    parser.add_argument('--patch', action='append', default=[])
    parser.add_argument('--source-commit', default=None, help='the engine source commit (default: git rev-parse HEAD)')
    parser.add_argument('--device', action='store_true', help='also run the device public step (step_with_public) on every '
                        'lane: state equal to the plain step, public carry equal to the B2 fold (effect_probe_device)')
    parser.add_argument('--device-low-optimization', action='store_true', help='compile step_with_public with LOW_OPTIMIZATION')
    args = parser.parse_args(argv)
    if args.patch and args.records:parser.error('a patched run never writes records')
    out = Path(args.out);out.mkdir(parents=True, exist_ok=False)
    patched = apply_patches(args.patch)
    from gpu_engine import effect_probe as ep
    metadata, pool_sha = ep.load_pool(args.team_pool, None)
    facts = load_facts(args.node, args.showdown_root)
    engine = Engine(ep, metadata, args.lanes)
    showdown = Bridge(args.node, args.showdown_root)
    plans = {move: build_scenarios(move, facts, lanes=args.lanes, steps=args.steps) for move in args.moves}
    device = None
    if args.device:
        # B2's catalog and the device belief tables over every authored set of the run (and of the committed probes).
        device = ep.Device.for_scenarios([dict(teams=t) for plan in plans.values() for sc in plan
                                          for t in {json.dumps(lane_teams(sc, l), sort_keys=True): lane_teams(sc, l)
                                                    for l in range(sc['lanes'])}.values()],
                                         showdown, args.showdown_root, metadata, args.lanes)
        engine.enable_device(device.belief_tables, ep.LOW_OPTIMIZATION if args.device_low_optimization else None)
    source = args.source_commit or _git_head()
    sd_head = _showdown_head(args.showdown_root)
    import jax
    provenance = dict(engine_source=source or None, showdown_commit=sd_head, compiled_tree=metadata.get('compiled_tree', {}).get('sha256'),
                      format=FORMAT, seed=SEED, engine_step='transition.step_with_chance (jit)', backend=jax.default_backend(),
                      device_leg=('transition.step_with_public' + (' (low-optimisation compile)' if args.device_low_optimization else '')
                                  if args.device else 'not run: the device public step (transition.step_with_public) is not compared'),
                      patched=patched)
    summary = dict(provenance=provenance, moves={})
    try:
        for move in args.moves:
            t0 = time.time()
            if move not in facts['moves']:raise KeyError(f'not a Gen 3 move: {move}')
            scenarios = plans[move]
            results = []
            for scenario in scenarios:
                try:results.append(run_scenario(ep, engine, showdown, metadata, scenario, facts['moves'][move]['name'],
                                                device=device))
                except Exception as error:
                    import traceback
                    results.append(dict(name=scenario['name'], covers=scenario.get('covers', {}), lanes=scenario['lanes'],
                        steps=scenario['steps'], status_counts={'HARNESS_ERROR': scenario['lanes']}, requests_compared=0,
                        uses=0, outcomes={}, coupled_roles={}, unmapped_volatiles={}, not_exact=[],
                        error=traceback.format_exc()[-2000:]))
                    showdown.close();showdown = Bridge(args.node, args.showdown_root)
            value, detail = verdict(facts['moves'][move], results)
            rec = record(move, facts, results, value, detail, provenance)
            rec['seconds'] = round(time.time() - t0, 1)
            (out / f'{move}.json').write_text(json.dumps(dict(record=rec, scenarios=results), indent=1, default=str) + '\n')
            if args.records:
                Path(args.records).mkdir(parents=True, exist_ok=True)
                (Path(args.records) / f'{move}.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
            summary['moves'][move] = dict(verdict=value, scope=rec['scope'], seconds=rec['seconds'], battles=rec['compared']['battles'],
                requests=rec['compared']['requests_compared'], uses=rec['compared']['uses'], detail=_short(detail))
            print(json.dumps(dict(move=move, **summary['moves'][move]), default=str), flush=True)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
    finally:
        showdown.close()
    return 0 if all(v['verdict'] == 'PROVEN' for v in summary['moves'].values()) else 1


def _short(detail):
    detail = copy.deepcopy(detail)
    first = detail.get('first')
    if first and first.get('first_divergence'):
        fd = first['first_divergence']
        first['first_divergence'] = dict(step=fd.get('step'), choices=fd.get('choices'), diffs=fd.get('diffs', [])[:6],
                                         showdown_lines=fd.get('showdown_lines', [])[-25:])
    return detail


def _git_head():
    try:return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:return None


def _showdown_head(root):
    try:
        head = (Path(root) / '.git' / 'HEAD').read_text().strip()
        if head.startswith('ref:'):head = (Path(root) / '.git' / head.split()[1]).read_text().strip()
        return head
    except OSError:
        return None


class Bridge:
    """effect_probe.Showdown, plus independent extra bridges for scenarios whose lanes use several set orders."""
    def __init__(self, node, root):
        from gpu_engine import effect_probe as ep
        self.node, self.root, self.inner = node, root, ep.Showdown(node, root)

    def ask(self, **command):return self.inner.ask(**command)
    def spawn(self):return Bridge(self.node, self.root)
    def close(self):
        try:self.inner.close()
        except Exception:pass


if __name__ == '__main__':
    sys.exit(main())
