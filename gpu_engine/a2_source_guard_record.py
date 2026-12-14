"""Recorded owner-channel templates of the real December simulator for the A2 source guard.

One template per PROTOCOL BRANCH the guard reasons about. Each is a real battle at the mechanics revision (24c80eef):
the seed, both teams, the scripted choices and the state tweaks applied before each choice (1 HP, poison, speed or
defence stats, starting PP; they pin the branch without a damage-roll hunt), the owner (p1) channel exactly as the
simulator prints it (log lines through ``extractChannelMessages`` channel 1, plus the p1 ``|request|`` lines; ``|t:|``
and bare ``|`` lines dropped), and an INDEPENDENT PP oracle read from the simulator's own state (``baseMoveSlots`` and
``moveSlots`` of every p1 Pokemon, never from the protocol lines) at every p1 request and at the end.

Nicknames are fixed per role so identities never change: p1 ``Ours``, ``Ours2`` (when a branch needs a second own
Pokemon), ``Filler1``..; p2 ``Foe``, ``Foe2``. ``roles`` names every Pokemon's species, moves (slot order), ability and
item, and the MOVE roles name the slot and the move text the lines carry, so the guard substitutes species and moves per
variant mechanically.

Binding: a template records the mechanics checkout's ``git rev-parse HEAD``, the sha256 of its built simulator
(``dist/``, every ``.js`` file, sorted by path), the sha256 of the driver script, and the Node that ran it (selected by
ABSOLUTE path, refused unless it is v22.22.2: path, sha256, version). ``drift_check`` refuses (raises ``TemplateDrift``;
``REFUSE_NODE_IDENTITY`` for the Node) if the Node, the checkout's head or its built simulator differs, or if
re-recording from the same seed, teams and steps changes one byte of the lines, requests or PP oracle. Both are plain
functions, callable at run time on the held root; the whole set re-records in about a minute.

    python -m gpu_engine.a2_source_guard_record --root PATH [--node ABS] [--branch NAME ...] [--out-dir DIR]   # record
    python -m gpu_engine.a2_source_guard_record --root PATH [--node ABS] --check                             # drift check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Mapping

SCHEMA = 'pokezero.a2.source_guard_template.v1'
MECHANICS_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
FORMAT = 'gen3randombattle'
TEMPLATE_DIR = Path(__file__).resolve().parent / 'a2_source_guard_templates'
SEEDS = 300


class TemplateDrift(AssertionError):
    """The simulator no longer prints, requests or charges what the template recorded: refuse."""


# ------------------------------------------------------------------------------------------------ the driver
DRIVER = r"""
const root = process.argv[1];
const sc = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const {Battle, extractChannelMessages} = require(root + '/dist/sim/battle.js');
const {Dex} = require(root + '/dist/sim/dex.js');
const dex = Dex.mod('gen3');

function apply(battle, before) {
  for (const sid of ['p1', 'p2']) {
    const tweak = before[sid];
    if (!tweak) continue;
    const mon = battle[sid].active[0];
    if (tweak.hp !== undefined) mon.hp = tweak.hp;
    if (tweak.setStatus) mon.setStatus(tweak.setStatus);
    for (const name of tweak.volatiles || []) mon.addVolatile(name, battle[sid === 'p1' ? 'p2' : 'p1'].active[0]);
    if (tweak.status) { mon.status = tweak.status; mon.statusState = battle.initEffectState({id: tweak.status, target: mon}); }
    for (const [stat, value] of Object.entries(tweak.stats || {})) mon.storedStats[stat] = value;
    for (const [move, value] of Object.entries(tweak.pp || {})) {
      for (const slot of mon.moveSlots) if (move === '*' || slot.id === move) slot.pp = value;
      for (const slot of mon.baseMoveSlots) if (move === '*' || slot.id === move) slot.pp = value;
    }
  }
}

function oracle(battle) {
  const out = {};
  for (const mon of battle.p1.pokemon) {
    out[mon.name] = {
      fainted: mon.fainted, active: mon.isActive, transformed: Boolean(mon.transformed),
      ability: mon.ability,
      base: Object.fromEntries(mon.baseMoveSlots.map(s => [s.id, [s.pp, s.maxpp]])),
      current: Object.fromEntries(mon.moveSlots.map(s => [s.id, [s.pp, s.maxpp]])),
    };
  }
  const foe = battle.p2.active[0];
  return {p1: out, p2_active: foe ? {name: foe.name, ability: foe.ability, fainted: foe.fainted,
                                     transformed: Boolean(foe.transformed)} : null};
}

function runOnce(seed) {
  const lines = [], boundaries = [], errors = [];
  let battle = null;
  const keep = line => line !== '' && line !== '|' && !line.startsWith('|t:|');
  const send = (type, data) => {
    if (Array.isArray(data)) data = data.join('\n');
    if (type === 'update') {
      for (const line of extractChannelMessages(data, [1])[1]) if (keep(line)) lines.push(line);
    } else if (type === 'sideupdate') {
      const cut = data.indexOf('\n');
      const side = data.slice(0, cut), body = data.slice(cut + 1);
      if (body.startsWith('|error|')) errors.push(side + ' ' + body);
      if (side !== 'p1') return;
      for (const line of body.split('\n')) {
        if (!keep(line)) continue;
        if (line.startsWith('|request|')) {
          boundaries.push({line: lines.length, request: JSON.parse(line.slice('|request|'.length)), truth: oracle(battle)});
        }
        lines.push(line);
      }
    }
  };
  battle = new Battle({formatid: sc.format, seed, send});
  battle.setPlayer('p1', {name: 'Us', team: sc.p1});
  battle.setPlayer('p2', {name: 'Them', team: sc.p2});
  for (const [n, step] of sc.steps.entries()) {
    apply(battle, step.before || {});
    if (n === 0 && step.before) battle.makeRequest();   // the first request states the tweaked state
    battle.sendUpdates();
    if (battle.ended) break;
    for (const sid of ['p1', 'p2']) {
      const request = battle[sid].activeRequest;
      if (!request || request.wait) continue;
      if (!battle.choose(sid, step[sid] || 'default')) errors.push(`${sid} refused ${step[sid]}`);
    }
  }
  battle.sendUpdates();
  return {seed, lines, boundaries, final: oracle(battle), errors};
}

function matches(lines, require) {
  let at = 0;
  for (const pattern of require) {
    const re = new RegExp(pattern);
    while (at < lines.length && !re.test(lines[at])) at++;
    if (at >= lines.length) return pattern;
    at++;
  }
  return null;
}

function moveFacts(team) {
  const out = {};
  for (const set of team) for (const id of set.moves) {
    const move = dex.moves.get(id);
    out[move.id] = {name: move.name, target: move.target, pp: move.pp, flags: Object.keys(move.flags).sort(),
                    category: move.category};
  }
  return out;
}

let result = null;
const seeds = sc.seed ? [sc.seed] : Array.from({length: sc.seeds}, (_, i) => [(i + 1) & 0xffff, 0x2a2a, 0x1357, 0x0bee]);
for (const [i, seed] of seeds.entries()) {
  result = runOnce(seed);
  result.missing = matches(result.lines, sc.require);
  result.tried = i + 1;
  if (!result.missing && !result.errors.length) break;
}
result.moves = moveFacts([...sc.p1, ...sc.p2]);
console.log(JSON.stringify(result));
"""
DRIVER_SHA256 = hashlib.sha256(DRIVER.encode()).hexdigest()


NODE_VERSION = 'v22.22.2'


def node_identity(path: str | None = None) -> dict:
    """The Node the recorder runs, selected by ABSOLUTE path (argument, else $POKEZERO_NODE, else $A_NODE) and refused
    unless it is NODE_VERSION: {path, sha256, version}. Raises TemplateDrift('REFUSE_NODE_IDENTITY: ...')."""
    import os
    path = path or os.environ.get('POKEZERO_NODE') or os.environ.get('A_NODE')
    if not path or not os.path.isabs(path) or not os.path.isfile(path):
        raise TemplateDrift(f'REFUSE_NODE_IDENTITY: no absolute Node path ({path!r})')
    version = subprocess.run([path, '--version'], capture_output=True, text=True, check=False).stdout.strip()
    if version != NODE_VERSION:
        raise TemplateDrift(f'REFUSE_NODE_IDENTITY: {path} is {version!r}, not {NODE_VERSION}')
    return {'path': path, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(), 'version': version}


def _drive(root: Path, payload: dict, node: Mapping) -> dict:
    result = subprocess.run([node['path'], '-e', DRIVER, str(root)], input=json.dumps(payload), capture_output=True,
                            text=True, timeout=900, check=False)
    if result.returncode:
        raise RuntimeError(f'simulator driver exit {result.returncode}: {result.stderr[-2000:]}')
    return json.loads(result.stdout)


def executable(root: Path) -> dict:
    """The mechanics checkout's identity: git head and the sha256 over its built simulator."""
    head = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
    digest = hashlib.sha256()
    files = sorted(p for p in (root / 'dist').rglob('*.js') if p.is_file())
    for path in files:
        digest.update(str(path.relative_to(root)).encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    return {'head': head.stdout.strip() if head.returncode == 0 else None, 'dist_sha256': digest.hexdigest(),
            'dist_files': len(files)}


# ------------------------------------------------------------------------------------------------ teams and roles
FILLER_SPECIES = ('Rattata', 'Pidgey', 'Sentret', 'Zigzagoon', 'Poochyena')
FILLER_MOVES = ('tackle', 'growl', 'leer', 'scratch')
FOE_FILLERS = ('Spinda', 'Wurmple', 'Taillow', 'Nincada')   # p2 slots 3-6, so both sides field six


def mon(nickname: str, species: str, moves: Iterable[str], ability: str, item: str = 'leftovers', level: int = 80) -> dict:
    return {'name': nickname, 'species': species, 'item': item, 'ability': ability, 'moves': list(moves),
            'nature': 'Hardy', 'gender': 'N', 'level': level,
            'evs': {s: 84 for s in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')},
            'ivs': {s: 31 for s in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}}


def p1_team(ours: dict, ours2: dict | None = None) -> list:
    team = [ours] + ([ours2] if ours2 else [])
    for i, species in enumerate(FILLER_SPECIES[:6 - len(team)]):
        team.append(mon(f'Filler{i + 1}', species, FILLER_MOVES, 'keeneye'))
    return team


def roles_of(p1: list, p2: list, moves: Mapping[str, dict], move_roles: Mapping[str, tuple]) -> dict:
    roles = {}
    for side, team in (('p1', p1), ('p2', p2)):
        for s in team:
            roles[s['name'].upper()] = {'side': side, 'nickname': s['name'], 'species': s['species'],
                                        'moves': list(s['moves']), 'ability': s['ability'], 'item': s['item'],
                                        'level': s['level']}
    for role, (holder, slot) in move_roles.items():
        owner = roles[holder]
        move_id = re.sub(r'[^a-z0-9]', '', owner['moves'][slot].lower())
        fact = moves.get(move_id) or moves.get('hiddenpower') or {}
        roles[role] = {'holder': holder, 'slot': slot, 'id': move_id, 'name': fact.get('name'),
                       'target': fact.get('target'), 'flags': fact.get('flags')}
    return roles


# ------------------------------------------------------------------------------------------------ the branches
FAST, SLOW, WALL = {'spe': 999}, {'spe': 1}, {'def': 999, 'spd': 999}
DYING = {'hp': 1, 'status': 'psn'}   # faints at this turn's residual (or to any hit before it)
O, O2, F, F2 = 'p1a: Ours', 'p1a: Ours2', 'p2a: Foe', 'p2a: Foe2'


def mv(ident: str, name: str) -> str:
    return r'^\|move\|' + re.escape(ident) + r'\|' + re.escape(name) + r'\|'


def kind(k: str, ident: str, rest: str = '') -> str:
    return r'^\|' + re.escape(k) + r'\|' + re.escape(ident) + rest


FAINT_O = kind('faint', O)
ZAPDOS = ('Zapdos', ('thunderbolt', 'drillpeck', 'thunderwave', 'agility'), 'pressure')
SUICUNE = ('Suicune', ('surf', 'roar', 'calmmind', 'rest'), 'pressure')
DITTO = ('Ditto', ('transform',), 'limber')
PROBE = ('Snorlax', ('bodyslam', 'tackle', 'growl', 'leer'), 'thickfat')
PLAIN_FOE = ('Lapras', ('tackle', 'growl', 'leer', 'scratch'), 'shellarmor')
PLAIN_FOE2 = ('Linoone', ('tackle', 'growl', 'leer', 'scratch'), 'pickup')


def B(branch, family, ours, foe, steps, require, *, ours2=None, foe2=None, move_roles=None, note=None, ours_item='leftovers',
      foe_item='leftovers', genders=None):
    p1 = p1_team(mon('Ours', *ours, item=ours_item), mon('Ours2', *ours2) if ours2 else None)
    p2 = [mon('Foe', *foe, item=foe_item), mon('Foe2', *(foe2 or PLAIN_FOE2))]
    for team in (p1, p2):
        for s in team:
            if s['name'] in (genders or {}):
                s['gender'] = genders[s['name']]
    p2 += [mon(f'Foe{i + 3}', species, FILLER_MOVES, 'keeneye') for i, species in enumerate(FOE_FILLERS)]
    return {'branch': branch, 'family': family, 'p1': p1, 'p2': p2, 'steps': steps, 'require': require,
            'move_roles': move_roles or {}, 'note': note}


def one_turn(p1='move 1', p2='move 2', foe_stats=WALL, extra_p1=None):
    return [{'before': {'p1': dict(DYING, stats=FAST, **(extra_p1 or {})), 'p2': {'stats': foe_stats}}, 'p1': p1, 'p2': p2}]


def two_turns(p2_first, p2_second='move 2', foe_stats=WALL, p1_second='move 1'):
    return [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': foe_stats}}, 'p1': 'move 1', 'p2': p2_first},
            {'before': {'p1': DYING}, 'p1': p1_second, 'p2': p2_second}]


BRANCHES = []
add = BRANCHES.append
# Template names follow the guard's branch table (gpu_engine/a2_source_guard_branches.py, template_name): the branch's
# template, plus _PRESSURE / _PLAIN for a branch recorded against a Pressure foe and against one without it.
CONTEXTS = (('PRESSURE', ZAPDOS, 'move 4'), ('PLAIN', PLAIN_FOE, 'move 2'))   # foe, and its harmless move


def both(name, ours, steps_of, require, **kw):
    """The branch in both contexts; steps_of(foe_harmless_choice) builds the steps."""
    for context, foe, harmless in CONTEXTS:
        add(B(f'{name}_{context}', name, ours, foe, steps_of(harmless), require, **kw))


PLAIN4 = ('Snorlax', ('bodyslam', 'tackle', 'scratch', 'headbutt'), 'thickfat')   # four distinct plain attacks
PLAIN4B = ('Ursaring', ('bodyslam', 'tackle', 'scratch', 'headbutt'), 'guts')     # a second own Pokemon, distinct species

# Ability uncertainty: our plain attack into a foe with / without Pressure.
for name, ability in (('PRESSURE_FOE_HOLDER', 'pressure'), ('PRESSURE_FOE_NONHOLDER', 'rockhead')):
    add(B(name, name, PLAIN4, ('Aerodactyl', ('earthquake', 'rockslide', 'doubleedge', 'substitute'), ability),
          one_turn(p2='move 4'), [mv(O, 'Body Slam'), FAINT_O], move_roles={'MOVE': ('OURS', 0)}))

# Every plain move by Pressure class: slot 0 holds the class's move, the other slots plain attacks.
for name, move in (('MOVE_COST_TARGET', 'tackle'), ('MOVE_COST_SELF', 'calmmind'), ('MOVE_COST_ALLYTEAM', 'healbell'),
                   ('MOVE_COST_MUSTPRESSURE', 'spikes'), ('MOVE_COST_FOESIDE', 'spikes'),
                   ('MOVE_COST_HIDDENPOWER', 'hiddenpowerice'), ('CURSE_NONGHOST', 'curse')):
    if move == 'healbell':   # Heal Bell cures our poison: the foe's hit faints our 1 HP user instead
        steps_of = lambda harmless: [{'before': {'p1': {'hp': 1, 'stats': FAST}, 'p2': {'stats': WALL}},
                                      'p1': 'move 1', 'p2': 'move 1'}]
    else:
        steps_of = lambda harmless: one_turn(p2=harmless)
    both(name, ('Snorlax', (move, 'bodyslam', 'scratch', 'headbutt'), 'thickfat'), steps_of,
         [r'^\|move\|' + re.escape(O) + r'\|', FAINT_O], move_roles={'MOVE': ('OURS', 0)},
         note=('Spikes is the only Gen 3 foe-side move; its flags (roles.MOVE.flags) say whether it is mustpressure, '
               'so one of MOVE_COST_MUSTPRESSURE / MOVE_COST_FOESIDE is the same recording under the other name'
               if move == 'spikes' else None))
both('CURSE_GHOST', ('Gengar', ('curse', 'shadowball', 'thunderbolt', 'psychic'), 'levitate'),
     lambda harmless: one_turn(p2=harmless), [mv(O, 'Curse'), FAINT_O], move_roles={'MOVE': ('OURS', 0)})

# Acquisition and loss by Transform.
add(B('ACQUIRED_PRESSURE_GAIN_TRANSFORM', 'ACQUIRED_PRESSURE_GAIN_TRANSFORM', ZAPDOS, DITTO,
      two_turns('move 1', 'move 4', foe_stats=dict(WALL, spe=1)),
      [mv(O, 'Thunderbolt'), kind('-transform', F), r'^\|turn\|2', mv(O, 'Thunderbolt'), FAINT_O],
      move_roles={'MOVE': ('OURS', 0), 'ACQUIRE': ('FOE', 0)}))
add(B('ACQUIRED_PRESSURE_LOSS_TRANSFORM', 'ACQUIRED_PRESSURE_LOSS_TRANSFORM', PLAIN4,
      ('Mewtwo', ('transform', 'psychic', 'calmmind', 'recover'), 'pressure'),
      two_turns('move 1', 'move 4', foe_stats=dict(WALL, spe=1)),
      [mv(O, 'Body Slam'), kind('-transform', F), r'^\|turn\|2', mv(O, 'Body Slam'), FAINT_O],
      move_roles={'MOVE': ('OURS', 0), 'ACQUIRE': ('FOE', 0)},
      note='a Pressure holder that knows Transform (learnsets are not validated in a battle)'))
# Own copy and re-copy: our Ditto copies the foe Ditto (gaining its Transform), then uses the copied Transform on the
# still-untransformed foe Ditto, attacks... and faints. A foe Ditto that copies back is part of the recording.
add(B('OWN_TRANSFORM_RECOPY', 'OWN_TRANSFORM_RECOPY', DITTO, DITTO,
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 1', 'p2': 'move 1'},
       {'p1': 'move 1', 'p2': 'switch 2'},
       {'before': {'p1': dict(DYING, stats=FAST)}, 'p1': 'move 1', 'p2': 'move 4'}],
      [mv(O, 'Transform'), kind('-transform', O, r'\|' + re.escape(F)), r'^\|turn\|2', kind('switch', F2),
       mv(O, 'Transform'), kind('-transform', O, r'\|' + re.escape(F2)), r'^\|turn\|3', mv(O, 'Thunderbolt'), FAINT_O],
      foe2=ZAPDOS, move_roles={'TRANSFORM': ('OURS', 0)},
      note='the re-copy targets the replacement Zapdos (Pressure); the first copy is of the foe Ditto'))
add(B('TRACE_PRESSURE', 'TRACE_PRESSURE', ZAPDOS, ('Gardevoir', ('psychic', 'calmmind', 'thunderbolt', 'hypnosis'), 'trace'),
      one_turn(p2='move 2'), [kind('-ability', F, r'\|Pressure'), mv(O, 'Thunderbolt'), FAINT_O],
      move_roles={'MOVE': ('OURS', 0)}))
# A foe that acquired Pressure by Transform leaves and comes back untransformed: Pressure gone.
add(B('ACQUISITION_RESET', 'ACQUISITION_RESET', ZAPDOS, DITTO,
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 1', 'p2': 'move 1'},
       {'before': {'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'switch 2'},
       {'before': {'p1': dict(DYING, stats=FAST), 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'switch 2'}],
      [mv(O, 'Thunderbolt'), kind('-transform', F), r'^\|turn\|2', kind('switch', F2), mv(O, 'Thunderbolt'),
       r'^\|turn\|3', kind('switch', F), mv(O, 'Thunderbolt'), FAINT_O], move_roles={'MOVE': ('OURS', 0)}))
add(B('PRESSURE_ACROSS_OWNER_SWAP', 'PRESSURE_ACROSS_OWNER_SWAP', ZAPDOS, DITTO,
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 1', 'p2': 'move 1'},
       {'p1': 'switch 2', 'p2': 'move 4'},
       {'before': {'p1': dict(DYING, stats=FAST)}, 'p1': 'move 1', 'p2': 'move 4'}],
      [mv(O, 'Thunderbolt'), kind('-transform', F), r'^\|turn\|2', kind('switch', O2), r'^\|turn\|3', mv(O2, 'Body Slam'),
       kind('faint', O2)], ours2=PLAIN4B, move_roles={'MOVE': ('OURS2', 0)}))
add(B('ACQUIRED_PRESSURE_FORCED_EXIT', 'ACQUIRED_PRESSURE_FORCED_EXIT', SUICUNE, DITTO,
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 1', 'p2': 'move 1'},
       {'p1': 'move 1', 'p2': 'move 2'}],
      [mv(O, 'Surf'), kind('-transform', F), r'^\|turn\|2', mv(O, 'Surf'), mv(F, 'Roar'), kind('drag', O2), r'^\|turn\|3'],
      ours2=PLAIN4B, move_roles={'MOVE': ('OURS', 0), 'EXIT': ('OURS', 1)}))

# Request shapes and interruptions.
VENUSAUR = ('Venusaur', ('solarbeam', 'sludgebomb', 'gigadrain', 'bodyslam'), 'overgrow')
both('SOLARBEAM_CHARGE', VENUSAUR, lambda h: two_turns(h, h),
     [mv(O, 'Solar Beam'), kind('-prepare', O), r'^\|turn\|2', mv(O, 'Solar Beam'), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
both('SOLARBEAM_CHARGE_INTERRUPTED', VENUSAUR, lambda h: one_turn(p2=h),
     [mv(O, 'Solar Beam'), kind('-prepare', O), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
# Solar Beam in sun set by the FOE (its Sunny Day before our move), so OURS needs only Solar Beam.
for context, foe in (('PRESSURE', ('Zapdos', ('sunnyday', 'drillpeck', 'thunderwave', 'agility'), 'pressure')),
                     ('PLAIN', ('Lapras', ('sunnyday', 'growl', 'leer', 'scratch'), 'shellarmor'))):
    add(B(f'SOLARBEAM_SUN_{context}', 'SOLARBEAM_SUN', VENUSAUR, foe,
          [{'before': {'p1': dict(DYING, stats=SLOW), 'p2': {'stats': dict(WALL, spe=999)}}, 'p1': 'move 1', 'p2': 'move 1'}],
          [mv(F, 'Sunny Day'), mv(O, 'Solar Beam'), FAINT_O], move_roles={'MOVE': ('OURS', 0)},
          note='the foe knows Sunny Day (learnsets are not validated in a battle)'))
both('HYPERBEAM_RECHARGE', ('Kangaskhan', ('hyperbeam', 'earthquake', 'shadowball', 'bodyslam'), 'earlybird'),
     lambda h: two_turns(h, h),
     [mv(O, 'Hyper Beam'), kind('-mustrecharge', O), r'^\|turn\|2', kind('cant', O, r'\|recharge'), FAINT_O],
     move_roles={'MOVE': ('OURS', 0)})
both('SELF_EXIT_BATONPASS', ('Jolteon', ('batonpass', 'thunderbolt', 'bodyslam', 'quickattack'), 'voltabsorb'),
     lambda h: [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': h}, {'p1': 'switch 2'}],
     [mv(O, 'Baton Pass'), r'^\|request\|.*forceSwitch', kind('switch', O2), r'^\|turn\|2'], ours2=PLAIN4B,
     move_roles={'MOVE': ('OURS', 0)})
add(B('DRAG_ORDINARY', 'DRAG_ORDINARY', PLAIN4, ('Skarmory', ('drillpeck', 'whirlwind', 'spikes', 'rest'), 'keeneye'),
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 2'}],
      [mv(O, 'Body Slam'), mv(F, 'Whirlwind'), kind('drag', O2), r'^\|turn\|2'], ours2=PLAIN4B,
      move_roles={'MOVE': ('OURS', 0), 'EXIT': ('FOE', 1)}))
both('REENTRY', PLAIN4,
     lambda h: [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': h},
                {'p1': 'switch 2', 'p2': h},
                {'p1': 'switch 2', 'p2': h},
                {'before': {'p1': dict(DYING, stats=FAST)}, 'p1': 'move 1', 'p2': h}],
     [mv(O, 'Body Slam'), r'^\|turn\|2', kind('switch', O2), r'^\|turn\|3', kind('switch', O), r'^\|turn\|4',
      mv(O, 'Body Slam'), FAINT_O], ours2=PLAIN4B, move_roles={'MOVE': ('OURS', 0)})
add(B('FORCE_SWITCH', 'FORCE_SWITCH', PLAIN4, PLAIN_FOE, one_turn(p2='move 2') + [{'p1': 'switch 2'}],
      [mv(O, 'Body Slam'), FAINT_O, r'^\|request\|.*forceSwitch', kind('switch', O2), r'^\|turn\|2'], ours2=PLAIN4B,
      move_roles={'MOVE': ('OURS', 0)}))
add(B('WAIT', 'WAIT', PLAIN4, PLAIN_FOE,
      [{'before': {'p1': {'stats': FAST}, 'p2': {'hp': 1}}, 'p1': 'move 1', 'p2': 'move 2'},
       {'p2': 'switch 2'},
       {'before': {'p1': dict(DYING, stats=FAST), 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 4'}],
      [mv(O, 'Body Slam'), kind('faint', F), r'^\|request\|.*"wait":true', kind('switch', F2), r'^\|turn\|2',
       mv(O, 'Body Slam'), FAINT_O], foe2=ZAPDOS, move_roles={'MOVE': ('OURS', 0)}))
both('STRUGGLE', PLAIN4,
     lambda h: [{'before': {'p1': {'hp': 1, 'stats': FAST, 'pp': {'*': 0}}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': h}],
     [mv(O, 'Struggle'), FAINT_O])
both('FAILED_BEFORE_PAYMENT', PLAIN4,
     lambda h: [{'before': {'p1': {'stats': FAST, 'hp': 1, 'setStatus': 'par'}, 'p2': {'stats': WALL}},
                 'p1': 'move 1', 'p2': 'move 1'}],
     [kind('cant', O, r'\|par'), FAINT_O], move_roles={'MOVE': ('OURS', 0)},
     note='fully paralysed: the chosen move is never used; the foe\'s first move faints us')
both('PAID_BUT_FAILED', ('Snorlax', ('dreameater', 'bodyslam', 'scratch', 'headbutt'), 'thickfat'),
     lambda h: one_turn(p2=h), [mv(O, 'Dream Eater'), FAINT_O], move_roles={'MOVE': ('OURS', 0)},
     note='Dream Eater into an awake foe fails after its PP is paid')
for name, moves, called, tweak in (
        ('CALLER_SLEEPTALK_FOE_CALL', ('sleeptalk', 'bodyslam', 'tackle', 'scratch'), mv(O, 'Body Slam') + r'.*Sleep Talk', {}),
        ('CALLER_SLEEPTALK_NONFOE_CALL', ('sleeptalk', 'curse', 'calmmind', 'bodyslam'), mv(O, 'Curse') + r'.*Sleep Talk', {}),
        ('CALLER_SLEEPTALK_ZERO_PP', ('sleeptalk', 'bodyslam'), kind('cant', O, r'\|nopp'), {'pp': {'bodyslam': 0}})):
    both(name, ('Snorlax', moves, 'thickfat'),
         lambda h, tweak=tweak: [{'before': {'p1': dict({'hp': 1, 'setStatus': 'slp', 'stats': FAST}, **tweak),
                                             'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 1'}],
         [mv(O, 'Sleep Talk'), called, FAINT_O], move_roles={'MOVE': ('OURS', 0), 'CALL': ('OURS', 1)},
         note='asleep by setStatus before turn 1; the seed is one whose call is slot 1 (CALL); the foe\'s first move '
              'faints the 1 HP caller')
both('PURSUIT_SWITCH', ('Houndoom', ('pursuit', 'flamethrower', 'crunch', 'bodyslam'), 'flashfire'),
     lambda h: [{'before': {'p1': dict(DYING, stats=FAST), 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'switch 2'}],
     [kind('-activate', F, r'\|move: Pursuit'), mv(O, 'Pursuit'), kind('switch', F2), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
add(B('ENCORED', 'ENCORED', PLAIN4, ('Clefable', ('encore', 'growl', 'leer', 'scratch'), 'keeneye'),
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 1', 'p2': 'move 1'},
       {'before': {'p1': DYING}, 'p1': 'move 1', 'p2': 'move 2'}],
      [mv(O, 'Body Slam'), kind('-start', O, r'\|Encore'), r'^\|turn\|2', mv(O, 'Body Slam'), FAINT_O],
      move_roles={'MOVE': ('OURS', 0)}))
both('INTERRUPT_RECOIL', ('Snorlax', ('doubleedge', 'bodyslam', 'scratch', 'headbutt'), 'thickfat'),
     lambda h: [{'before': {'p1': {'hp': 1, 'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': h}],
     [mv(O, 'Double-Edge'), kind('-damage', O, r'\|0 fnt\|\[from\] Recoil'), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
add(B('INTERRUPT_CONTACT', 'INTERRUPT_CONTACT', PLAIN4, ('Sharpedo', ('surf', 'crunch', 'agility', 'protect'), 'roughskin'),
      [{'before': {'p1': {'hp': 1, 'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 3'}],
      [mv(O, 'Body Slam'), kind('-damage', O, r'\|0 fnt\|\[from\] ability: Rough Skin'), FAINT_O],
      move_roles={'MOVE': ('OURS', 0)}))
both('INTERRUPT_RESIDUAL_POISON', PLAIN4, lambda h: one_turn(p2=h), [mv(O, 'Body Slam'), kind('-damage', O, r'\|0 fnt\|\[from\] psn'),
                                                                       FAINT_O], move_roles={'MOVE': ('OURS', 0)})
for context, foe in (('PRESSURE', ('Zapdos', ('sandstorm', 'drillpeck', 'thunderwave', 'agility'), 'pressure')),
                     ('PLAIN', ('Lapras', ('sandstorm', 'growl', 'leer', 'scratch'), 'shellarmor'))):
    add(B(f'INTERRUPT_RESIDUAL_WEATHER_{context}', 'INTERRUPT_RESIDUAL_WEATHER', PLAIN4, foe,
          [{'before': {'p1': {'hp': 1, 'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 1'}],
          [mv(O, 'Body Slam'), mv(F, 'Sandstorm'), kind('-damage', O, r'\|0 fnt\|\[from\] Sandstorm'), FAINT_O],
          move_roles={'MOVE': ('OURS', 0)}, note='the foe sets Sandstorm after our move; it knows Sandstorm (learnsets '
                                                  'are not validated in a battle)'))


# Our Ditto Transforms once (into a Pressure or a plain foe), then faints.
both('OWN_TRANSFORM_ONCE', DITTO, lambda h: one_turn(p2=h),
     [mv(O, 'Transform'), kind('-transform', O, r'\|' + re.escape(F)), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
# Our tracer copies the foe's Pressure (announced); the foe's Ditto comes in and Transforms into our tracer, silently
# copying Pressure; our next attack into it pays two, and we faint.
add(B('OWN_TRACE_THEN_FOE_TRANSFORM', 'OWN_TRACE_THEN_FOE_TRANSFORM',
      ('Gardevoir', ('psychic', 'calmmind', 'thunderbolt', 'hypnosis'), 'trace'), ZAPDOS,
      [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 2', 'p2': 'switch 2'},
       {'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 2', 'p2': 'move 1'},
       {'before': {'p1': dict(DYING, stats=FAST)}, 'p1': 'move 1', 'p2': 'move 2'}],
      [kind('-ability', O, r'\|Pressure'), kind('switch', F2), r'^\|turn\|2', kind('-transform', F2), r'^\|turn\|3',
       mv(O, 'Psychic'), FAINT_O], foe2=DITTO, move_roles={'MOVE': ('OURS', 0)}))


# ---- Extra contexts of existing branches (the lead prefers a recording to a reader-equivalence argument).
def ctx(template, context, ours, foe, steps, require, **kw):
    add(B(f'{template}_{context}', template, ours, foe, steps, require, **kw))


ONE = lambda p1=None, p2=None, p1_choice='move 1', p2_choice='move 2': [
    {'before': {'p1': dict({'stats': FAST}, **(p1 or {})), 'p2': dict({'stats': WALL}, **(p2 or {}))},
     'p1': p1_choice, 'p2': p2_choice}]
# Residual KOs other than poison (no Leftovers, so the residual is never out-healed).
ctx('INTERRUPT_RESIDUAL_POISON', 'BURN', PLAIN4, PLAIN_FOE, ONE({'hp': 1, 'status': 'brn'}),
    [mv(O, 'Body Slam'), kind('-damage', O, r'\|0 fnt\|\[from\] brn'), FAINT_O], ours_item='', move_roles={'MOVE': ('OURS', 0)})
ctx('INTERRUPT_RESIDUAL_POISON', 'LEECHSEED', PLAIN4, ('Lapras', ('leechseed', 'growl', 'leer', 'scratch'), 'shellarmor'),
    ONE({'hp': 1}, p2_choice='move 1'), [mv(O, 'Body Slam'), mv(F, 'Leech Seed'), kind('-damage', O, r'\|0 fnt\|\[from\] Leech Seed'),
                                       FAINT_O], ours_item='', move_roles={'MOVE': ('OURS', 0)})
ctx('INTERRUPT_RESIDUAL_POISON', 'WRAP', PLAIN4, ('Lapras', ('wrap', 'growl', 'leer', 'scratch'), 'shellarmor'),
    ONE({'hp': 10}, {'stats': dict(WALL, atk=1)}, p2_choice='move 1'),
    [mv(O, 'Body Slam'), mv(F, 'Wrap'), kind('-damage', O, r'\|0 fnt\|.*Wrap'), FAINT_O], ours_item='',
    move_roles={'MOVE': ('OURS', 0)}, note='10 HP and a foe with 1 Attack, so Wrap\'s hit leaves us standing and its residual (1/16) faints us')
ctx('INTERRUPT_RESIDUAL_POISON', 'PERISHSONG', PLAIN4, ('Lapras', ('perishsong', 'growl', 'leer', 'scratch'), 'shellarmor'),
    ONE(p2_choice='move 1') + [{'p1': 'move 1', 'p2': 'move 2'}, {'p1': 'move 1', 'p2': 'move 2'},
                               {'p1': 'move 1', 'p2': 'move 2'}],
    [mv(F, 'Perish Song'), r'^\|turn\|2', r'^\|turn\|3', r'^\|turn\|4', mv(O, 'Body Slam'), kind('-start', O, r'\|perish0'),
     FAINT_O], ours_item='', move_roles={'MOVE': ('OURS', 0)})
# Self-KO in our own move; a foe Destiny Bond.
for context, move, name in (('EXPLOSION', 'explosion', 'Explosion'), ('SELFDESTRUCT', 'selfdestruct', 'Self-Destruct')):
    ctx('INTERRUPT_RECOIL', context, ('Snorlax', (move, 'bodyslam', 'scratch', 'headbutt'), 'thickfat'), ZAPDOS, ONE(p2_choice='move 4'),
        [mv(O, name), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
ctx('INTERRUPT_RECOIL', 'DESTINYBOND', PLAIN4, ('Smeargle', ('destinybond', 'growl', 'leer', 'scratch'), 'owntempo'),
    [{'before': {'p1': {'stats': SLOW}, 'p2': {'hp': 1, 'stats': {'spe': 999}}}, 'p1': 'move 1', 'p2': 'move 1'}],
    [mv(F, 'Destiny Bond'), mv(O, 'Body Slam'), kind('faint', F), FAINT_O], move_roles={'MOVE': ('OURS', 0)},
    note='a non-Ghost Destiny Bond user so Body Slam can faint it (learnsets are not validated in a battle)')
# Stopped before payment.
ctx('FAILED_BEFORE_PAYMENT', 'FREEZE', PLAIN4, ZAPDOS, ONE({'hp': 1, 'status': 'frz'}, p2_choice='move 1'),
    [kind('cant', O, r'\|frz'), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
ctx('FAILED_BEFORE_PAYMENT', 'FLINCH', PLAIN4, ('Hitmontop', ('fakeout', 'growl', 'leer', 'scratch'), 'intimidate'),
    [{'before': {'p1': {'hp': 10, 'status': 'psn', 'stats': SLOW}, 'p2': {'stats': {'spe': 999, 'atk': 1, 'def': 999}}},
      'p1': 'move 1', 'p2': 'move 1'}],
    [mv(F, 'Fake Out'), kind('cant', O, r'\|flinch'), FAINT_O], ours_item='', move_roles={'MOVE': ('OURS', 0)},
    note='Fake Out by a 1 Attack foe leaves us standing at 10 HP or less; poison (1/8) faints us at the residual')
ctx('FAILED_BEFORE_PAYMENT', 'CONFUSION', PLAIN4, PLAIN_FOE, ONE({'hp': 1, 'volatiles': ['confusion']}),
    [kind('-damage', O, r'\|0 fnt\|\[from\] confusion'), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
ctx('FAILED_BEFORE_PAYMENT', 'ATTRACT', PLAIN4, ('Clefable', ('growl', 'leer', 'scratch', 'tackle'), 'cutecharm'),
    ONE({'hp': 1, 'volatiles': ['attract']}, p2_choice='move 4'),
    [kind('cant', O, r'\|Attract'), FAINT_O], genders={'Ours': 'M', 'Foe': 'F'}, move_roles={'MOVE': ('OURS', 0)},
    note='infatuated by the opposite-gender foe before turn 1 (addVolatile), immobilised, then the foe\'s Tackle faints us')
ctx('FAILED_BEFORE_PAYMENT', 'TRUANT', ('Slaking', ('bodyslam', 'tackle', 'scratch', 'headbutt'), 'truant'), PLAIN_FOE,
    two_turns('move 2', 'move 2'), [mv(O, 'Body Slam'), r'^\|turn\|2', kind('cant', O, r'\|ability: Truant'), FAINT_O],
    move_roles={'MOVE': ('OURS', 0)})
# Paid, then failed or absorbed.
ctx('PAID_BUT_FAILED', 'FOCUSPUNCH', ('Snorlax', ('focuspunch', 'bodyslam', 'scratch', 'headbutt'), 'thickfat'), PLAIN_FOE,
    [{'before': {'p1': {'hp': 3, 'status': 'psn', 'stats': FAST}, 'p2': {'stats': {'atk': 1, 'def': 999, 'spd': 999}}},
      'p1': 'move 1', 'p2': 'move 1'}],
    [mv(F, 'Tackle'), kind('cant', O, r'\|Focus Punch'), FAINT_O], ours_item='', move_roles={'MOVE': ('OURS', 0)},
    note='the foe\'s weak Tackle breaks focus; poison faints us at the residual')
for context, ours, foe, name in (
        ('VOLTABSORB', ('Jolteon', ('thunderbolt', 'bodyslam', 'quickattack', 'headbutt'), 'voltabsorb'),
         ('Lanturn', ('surf', 'growl', 'leer', 'scratch'), 'voltabsorb'), 'Thunderbolt'),
        ('WATERABSORB', ('Starmie', ('surf', 'bodyslam', 'tackle', 'headbutt'), 'naturalcure'),
         ('Vaporeon', ('surf', 'growl', 'leer', 'scratch'), 'waterabsorb'), 'Surf'),
        ('LEVITATE', ('Snorlax', ('earthquake', 'bodyslam', 'scratch', 'headbutt'), 'thickfat'),
         ('Gengar', ('shadowball', 'growl', 'leer', 'psychic'), 'levitate'), 'Earthquake'),
        ('FLASHFIRE', ('Arcanine', ('flamethrower', 'bodyslam', 'tackle', 'headbutt'), 'intimidate'),
         ('Houndoom', ('crunch', 'growl', 'leer', 'scratch'), 'flashfire'), 'Flamethrower')):
    ctx('PAID_BUT_FAILED', context, ours, foe, ONE(DYING), [mv(O, name), FAINT_O], move_roles={'MOVE': ('OURS', 0)})
# Choice lock, by our Choice Band and by a foe's Trick.
ctx('ENCORED', 'CHOICEBAND', PLAIN4, PLAIN_FOE,
    [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 2'},
     {'before': {'p1': DYING}, 'p1': 'move 1', 'p2': 'move 2'}],
    [mv(O, 'Body Slam'), r'^\|turn\|2', r'^\|request\|', mv(O, 'Body Slam'), FAINT_O], ours_item='choiceband',
    move_roles={'MOVE': ('OURS', 0)})
ctx('ENCORED', 'TRICK', PLAIN4, ('Alakazam', ('trick', 'growl', 'leer', 'scratch'), 'synchronize'),
    [{'before': {'p1': {'stats': FAST}, 'p2': {'stats': dict(WALL, spe=1)}}, 'p1': 'move 1', 'p2': 'move 1'},
     {'before': {'p1': DYING}, 'p1': 'move 1', 'p2': 'move 2'}],
    [mv(O, 'Body Slam'), mv(F, 'Trick'), r'^\|turn\|2', mv(O, 'Body Slam'), FAINT_O], foe_item='choiceband',
    move_roles={'MOVE': ('OURS', 0)})
ctx('INTERRUPT_CONTACT', 'LIQUIDOOZE', ('Venusaur', ('gigadrain', 'sludgebomb', 'bodyslam', 'tackle'), 'overgrow'),
    ('Tentacruel', ('surf', 'growl', 'leer', 'scratch'), 'liquidooze'), ONE({'hp': 1}),
    [mv(O, 'Giga Drain'), kind('-damage', O, r'\|0 fnt\|.*Liquid Ooze'), FAINT_O], ours_item='', move_roles={'MOVE': ('OURS', 0)})


# Our foe-targeted move pays, then the foe's ability blocks it (each the move that ability stops).
BLOCKED = r'^\|-(immune|fail|activate|block)\|' + re.escape(F)
for context, move, name, foe, genders in (
        ('IMMUNITY', 'toxic', 'Toxic', ('Zangoose', ('tackle', 'growl', 'leer', 'scratch'), 'immunity'), None),
        ('INSOMNIA', 'hypnosis', 'Hypnosis', ('Hypno', ('tackle', 'growl', 'leer', 'scratch'), 'insomnia'), None),
        ('LIMBER', 'thunderwave', 'Thunder Wave', ('Hitmonlee', ('tackle', 'growl', 'leer', 'scratch'), 'limber'), None),
        ('MAGMAARMOR', 'willowisp', 'Will-O-Wisp', ('Magcargo', ('tackle', 'growl', 'leer', 'scratch'), 'magmaarmor'), None),
        ('OBLIVIOUS', 'attract', 'Attract', ('Slowbro', ('tackle', 'growl', 'leer', 'scratch'), 'oblivious'),
         {'Ours': 'M', 'Foe': 'F'}),
        ('OWNTEMPO', 'confuseray', 'Confuse Ray', ('Lickitung', ('tackle', 'growl', 'leer', 'scratch'), 'owntempo'), None),
        ('SOUNDPROOF', 'sing', 'Sing', ('Electrode', ('tackle', 'growl', 'leer', 'scratch'), 'soundproof'), None),
        ('STICKYHOLD', 'trick', 'Trick', ('Muk', ('tackle', 'growl', 'leer', 'scratch'), 'stickyhold'), None),
        ('STURDY', 'guillotine', 'Guillotine', ('Golem', ('tackle', 'growl', 'leer', 'scratch'), 'sturdy'), None),
        ('SUCTIONCUPS', 'roar', 'Roar', ('Octillery', ('tackle', 'growl', 'leer', 'scratch'), 'suctioncups'), None),
        ('VITALSPIRIT', 'hypnosis', 'Hypnosis', ('Primeape', ('tackle', 'growl', 'leer', 'scratch'), 'vitalspirit'), None),
        ('WATERVEIL', 'willowisp', 'Will-O-Wisp', ('Wailord', ('tackle', 'growl', 'leer', 'scratch'), 'waterveil'), None),
        ('WONDERGUARD', 'bodyslam', 'Body Slam', ('Shedinja', ('tackle', 'growl', 'leer', 'scratch'), 'wonderguard'), None)):
    moves = (move, 'tackle', 'scratch', 'headbutt') if move == 'bodyslam' else (move, 'bodyslam', 'scratch', 'headbutt')
    ctx('PAID_BUT_FAILED', context, ('Snorlax', moves, 'thickfat'), foe, ONE(DYING), [mv(O, name), BLOCKED, FAINT_O],
        genders=genders, move_roles={'MOVE': ('OURS', 0)},
        note='the foe holds the blocking ability (learnsets and ability legality are not validated in a battle)')
# Choice Band locks us into a move that reaches 0 PP: the next request offers only Struggle.
ctx('STRUGGLE', 'CHOICEBAND', PLAIN4, PLAIN_FOE,
    [{'before': {'p1': {'stats': FAST, 'pp': {'bodyslam': 1}}, 'p2': {'stats': WALL}}, 'p1': 'move 1', 'p2': 'move 2'},
     {'before': {'p1': {'hp': 1}}, 'p1': 'move 1', 'p2': 'move 2'}],
    [mv(O, 'Body Slam'), r'^\|turn\|2', r'^\|request\|.*"id":"struggle"', mv(O, 'Struggle'), FAINT_O], ours_item='choiceband',
    move_roles={'MOVE': ('OURS', 0)})


def by_name() -> dict:
    out = {}
    for spec in BRANCHES:
        if spec['branch'] in out:
            raise ValueError(f"duplicate branch {spec['branch']}")
        out[spec['branch']] = spec
    return out


# ------------------------------------------------------------------------------------------------ record and check
def _payload(spec: Mapping, seed=None) -> dict:
    return {'format': FORMAT, 'p1': spec['p1'], 'p2': spec['p2'], 'steps': spec['steps'], 'require': spec['require'],
            'seeds': SEEDS, 'seed': seed}


def _view(run: Mapping) -> dict:
    """What a template binds: the lines, every boundary (request and oracle), the final oracle."""
    return {'lines': run['lines'], 'boundaries': run['boundaries'], 'final_truth': run['final']}


def record(spec: Mapping, root: Path, node: str | None = None) -> dict:
    """Run the branch on the real simulator (first seed that reaches it) and return its template; raises if none."""
    node_id = node_identity(node)
    exe = executable(root)
    if exe['head'] != MECHANICS_REVISION:
        raise TemplateDrift(f"mechanics checkout is at {exe['head']}, not {MECHANICS_REVISION}")
    run = _drive(root, _payload(spec), node_id)
    if run['missing'] or run['errors']:
        raise RuntimeError(f"{spec['branch']}: not reached in {run['tried']} seeds (missing {run['missing']!r}, "
                           f"errors {run['errors']}); last lines: {run['lines'][-12:]}")
    template = {'schema': SCHEMA, 'branch': spec['branch'], 'family': spec['family'], 'note': spec.get('note'),
                'mechanics_revision': MECHANICS_REVISION, 'executable': exe, 'driver_sha256': DRIVER_SHA256,
                'node': node_id,
                'format': FORMAT, 'seed': run['seed'], 'seeds_tried': run['tried'],
                'teams': {'p1': spec['p1'], 'p2': spec['p2']}, 'steps': spec['steps'], 'require': spec['require'],
                'roles': roles_of(spec['p1'], spec['p2'], run['moves'], spec.get('move_roles') or {}),
                'moves': run['moves']}
    template.update(_view(run))
    return template


def drift_check(template: Mapping, root: Path, node: str | None = None) -> dict:
    """Re-record ``template`` from its seed, teams and steps; raise TemplateDrift on any difference (fail closed).
    Returns the receipt fields (node identity, executable) of the check."""
    if template.get('schema') != SCHEMA:
        raise TemplateDrift(f"{template.get('branch')}: schema {template.get('schema')!r}")
    if template.get('driver_sha256') != DRIVER_SHA256:
        raise TemplateDrift(f"{template['branch']}: recorded by another driver ({template.get('driver_sha256')})")
    node_id = node_identity(node)
    recorded_node = template.get('node') or {}
    for key in ('sha256', 'version'):
        if node_id[key] != recorded_node.get(key):
            raise TemplateDrift(f"REFUSE_NODE_IDENTITY: {template['branch']}: Node {key} {node_id[key]} differs from the "
                                f"recorded {recorded_node.get(key)}")
    exe = executable(root)
    for key in ('head', 'dist_sha256'):
        if exe[key] != template['executable'][key]:
            raise TemplateDrift(f"{template['branch']}: mechanics {key} {exe[key]} differs from the recorded "
                                f"{template['executable'][key]}")
    spec = {'p1': template['teams']['p1'], 'p2': template['teams']['p2'], 'steps': template['steps'],
            'require': template['require']}
    run = _drive(root, _payload(spec, seed=template['seed']), node_id)
    if run['missing'] or run['errors']:
        raise TemplateDrift(f"{template['branch']}: the recorded seed no longer reaches the branch "
                            f"(missing {run['missing']!r}, errors {run['errors']})")
    now, then = _view(run), {k: template[k] for k in ('lines', 'boundaries', 'final_truth')}
    if now != then:
        for i, (a, b) in enumerate(zip(then['lines'], now['lines'])):
            if a != b:
                raise TemplateDrift(f"{template['branch']}: line {i} recorded {a!r}, now {b!r}")
        if len(then['lines']) != len(now['lines']):
            raise TemplateDrift(f"{template['branch']}: {len(then['lines'])} lines recorded, {len(now['lines'])} now")
        raise TemplateDrift(f"{template['branch']}: the requests or the PP oracle differ")
    return {'branch': template['branch'], 'node': node_id, 'executable': exe}


def load_templates(directory: Path = TEMPLATE_DIR) -> dict:
    out = {}
    for path in sorted(Path(directory).glob('*.json')):
        template = json.loads(path.read_text())
        if template.get('branch') != path.stem:
            raise TemplateDrift(f'{path.name}: names branch {template.get("branch")!r}')
        out[path.stem] = template
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', required=True)
    parser.add_argument('--branch', action='append')
    parser.add_argument('--out-dir', default=str(TEMPLATE_DIR))
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--node', help='absolute path of the Node binary (else $POKEZERO_NODE, else $A_NODE)')
    args = parser.parse_args(argv)
    root, out = Path(args.root), Path(args.out_dir)
    if args.check:
        failed = []
        for name, template in load_templates(out).items():
            try:
                drift_check(template, root, args.node)
                print(f'ok {name}')
            except TemplateDrift as error:
                failed.append(name)
                print(f'DRIFT {error}')
        return 1 if failed else 0
    out.mkdir(parents=True, exist_ok=True)
    specs = by_name()
    failed = []
    for name in args.branch or list(specs):
        try:
            template = record(specs[name], root, args.node)
        except (RuntimeError, TemplateDrift) as error:
            failed.append(name)
            print(f'NOT RECORDED {error}')
            continue
        (out / f'{name}.json').write_text(json.dumps(template, indent=1, sort_keys=True) + '\n')
        print(f"recorded {name} seed {template['seed']} ({template['seeds_tried']} tried), {len(template['lines'])} lines, "
              f"{len(template['boundaries'])} requests")
    print(json.dumps({'recorded': len(args.branch or specs) - len(failed), 'not_recorded': failed}))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
