"""Run the hand-authored December witness expectations against the December simulator (stdlib only).

For every `<scenario>[.<case_id>].a2_expect.json` this drives the scenario's case through Showdown (the probe's
Showdown side, gpu_engine/effect_probe.cjs, with the same semantic chance tape the probe sends), records each request
boundary's simulator snapshot and each seat's own protocol channel, and computes the simulator's value of every
authored fact:

- from the simulator's own state (snapshot) where the field is a state fact (boosts, weather, Spikes, status, forme,
  types, item possession, Transform, Truant clock, Choice lock, trap, Substitute, Toxic stage);
- from the observer's own protocol channel where the field is a public-history fact (presence, shared HP, revealed
  abilities and items, last move, elapsed counters, upkeep lines, tendency counts).

It validates the AUTHORING against the simulator. It imports no fold, hook, encoder or engine module and reads no
reader: the protocol bookkeeping below is this module's own, written from the protocol's line formats.

usage: python -m gpu_engine.a2_expect_simrun --out DIR [--showdown-root ROOT] [--node NODE] [FILES ...]
Exit 0 when every checked fact matches; 1 otherwise. Writes DIR/a2_expect_simrun.json (per fact: simulator value,
source, verdict) and DIR/a2_expect_transcripts.json (each case's channels and snapshots' key state per boundary).
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECT_DIRS = ('gpu_engine/a2_expect/effect_probes', 'gpu_engine/a2_expect/pin_gate_scenarios',
               'gpu_engine/a2_expect/a2_witnesses')
EXPECT_HOME = ROOT / 'gpu_engine/a2_expect'


def scenario_dir(path):
    """gpu_engine/<dir> for an expectation under gpu_engine/a2_expect/<dir>/, else the expectation's own directory."""
    try:
        rel = path.parent.relative_to(EXPECT_HOME)
    except ValueError:
        return path.parent
    return ROOT / 'gpu_engine' / rel
TAPE_SCHEMA = 'pokezero.gpu_chance_tape.v6'
SLEEP_CLAUSE_FORMAT = 'gen3customgame@@@sleepclausemod'
# The probe's neutral tape and bounds (gpu_engine/effect_probe.py): the same tape both engines receive.
DEFAULT_ROW = [0, 99, 99, 0, 15, 0, 0, 0, 0, 0, 0, 0]
DEFAULT_TAPE = dict(draws=[list(DEFAULT_ROW), list(DEFAULT_ROW)], secondary=[99, 99], sleep_talk=[0, 0],
                    effect=[[15, 0, 0, 0, 1], [15, 0, 0, 0, 1]], phazing=[0, 0], shed_skin=[99, 99])
DEFAULT_AUX = dict(entry_ties=[0, 0], initial_tie=0)
TAPE_KEYS = tuple(DEFAULT_TAPE)
BOOSTS = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
PUBLIC_VOLATILES = {'attract', 'confusion', 'encore', 'substitute', 'partiallytrapped', 'destinybond', 'leechseed',
                    'curse', 'nightmare', 'perishsong', 'yawn', 'taunt', 'torment', 'disable', 'focusenergy',
                    'foresight', 'ingrain', 'mustrecharge'}


def toid(text):
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


# ---------------------------------------------------------------------------
# Scenario, cases, tapes (the probe's rules, restated).

def enumerate_cases(scenario):
    axes = scenario.get('axes', [])
    out = []
    for values in itertools.product(*(axis['values'] for axis in axes)):
        assignment = {axis['name']: v for axis, v in zip(axes, values)}
        out.append((','.join(f'{k}={v}' for k, v in assignment.items()) or 'base', assignment))
    return out


def _set(target, field, value):
    parts = field.split('.')
    name, index = parts[0], [int(x) for x in parts[1:]]
    if not index:
        target[name] = value
    elif len(index) == 1:
        target[name][index[0]] = value
    else:
        target[name][index[0]][index[1]] = value


def step_inputs(scenario, assignment, step):
    tape, aux = copy.deepcopy(DEFAULT_TAPE), copy.deepcopy(DEFAULT_AUX)
    def put(field, value):
        _set(tape if field.split('.')[0] in tape else aux, field, value)
    for field, value in scenario.get('tape', {}).items():
        put(field, value)
    for field, value in scenario.get('tape_steps', {}).get(str(step), {}).items():
        put(field, value)
    for axis in scenario.get('axes', []):
        steps = axis.get('steps')
        if steps is None or step in steps:
            put(axis['field'], assignment[axis['name']])
    return tape, aux


class Showdown:
    def __init__(self, node, root):
        self.p = subprocess.Popen([node, str(ROOT / 'gpu_engine/effect_probe.cjs'), str(root)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(self, **cmd):
        self.p.stdin.write(json.dumps(cmd) + '\n')
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('effect_probe.cjs exited')
        reply = json.loads(line)
        if not reply.pop('ok'):
            raise RuntimeError(reply['error'])
        return reply

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


def lines_of(channel):
    if channel is None:
        return []
    if isinstance(channel, str):
        return [x for x in channel.split('\n') if x]
    return [x for x in channel if x]


_RUNS = itertools.count()


def run_case(sd, scenario, case_id, assignment):
    """{'sets', 'boundaries': [{'snapshot', 'channels': [p1 lines so far, p2 lines so far], 'new': [...]}], ...}"""
    prepared = sd.ask(cmd='prepare', teams=scenario['teams'])
    _, aux0 = step_inputs(scenario, assignment, 0)
    started = sd.ask(cmd='start', format=scenario.get('format', SLEEP_CLAUSE_FORMAT),
                     seed=scenario.get('seed', [1, 2, 3, 4]), cases=1, sets=prepared['sets'],
                     initial_ties=[aux0['initial_tie']], device=True)
    chans = [lines_of(c) for c in started['channels'][0]]
    bounds = [dict(snapshot=started['snapshots'][0], channels=[list(chans[0]), list(chans[1])], error=None)]
    last_tape = last_aux = None
    errors = []
    run_id = next(_RUNS)                              # a fresh nonce per battle: the chance hooks refuse a reused role
    for step, script in enumerate(scenario['script']):
        prev = bounds[-1]['snapshot']
        tape, aux = step_inputs(scenario, assignment, step)
        resuming = bool(prev.get('residual_pending')) and last_tape is not None and step > 0
        if resuming:
            tape, aux = last_tape, dict(last_aux, entry_ties=aux['entry_ties'])
        else:
            last_tape, last_aux = tape, aux
        body = dict(schema=TAPE_SCHEMA, nonce=f"{scenario['move']}:{run_id}:{step}", **{k: tape[k] for k in TAPE_KEYS},
                    entry_ties=list(aux['entry_ties']), resuming=resuming)
        reply = sd.ask(cmd='step', tapes=[body], choices=[list(script)], live=[True])
        r = reply['results'][0]
        unresolved = [e for e in r['audit'] if e.get('kind') == 'UNRESOLVED']
        if r['error'] or unresolved:
            errors.append(dict(step=step, error=r['error'], unresolved=unresolved))
        for s in (0, 1):
            chans[s] = chans[s] + lines_of(r['channels'][s])
        bounds.append(dict(snapshot=r['snapshot'], channels=[list(chans[0]), list(chans[1])], error=r['error']))
        if r['snapshot'].get('ended'):
            break
    return dict(sets=prepared['sets'], boundaries=bounds, errors=errors)


# ---------------------------------------------------------------------------
# Protocol bookkeeping (one observer's channel up to a boundary).

class Public:
    def __init__(self, sets, lines):
        self.sets = sets
        self.names = [[s['species'] for s in team] for team in sets]
        n = lambda v: [[v() for _ in range(6)] for _ in range(2)]
        self.present = n(lambda: False)
        self.hp = n(lambda: None)
        self.last_move = n(lambda: '')
        self.original = n(lambda: '')
        self.borrowed = n(lambda: '')
        self.shown_item = n(lambda: '')
        self.item_mutated = n(lambda: False)
        self.swapped = n(lambda: False)
        self.since = n(lambda: None)                  # |turn| count at the latest arrival
        self.elapsed = {k: n(lambda: None) for k in ('encore', 'confusion', 'wrap')}
        self.active = [None, None]
        self.turns = 0
        self.last_marker = None                       # 'upkeep' or 'turn'
        self.weather = ''
        self.upkeeps = 0
        self.credit = [0, 0]
        self.move_turns = [set(), set()]
        self.wish_turn = [0, 0]
        # tendency ledgers (registered conventions, restated from their wording)
        self.moved = [False, False]
        self.switches = [0, 0]
        self.decision_turns = [set(), set()]
        self.sba = n(lambda: 0)
        self.saa = n(lambda: 0)
        self.tat = n(lambda: 0)
        self.matchup = [{}, {}]
        self.first_move = [False, False]
        self.last_side_move = ['', '']
        self.window = None                            # (side, target side, blocked)
        self.blocked = [0, 0]
        self.pursuit_marker = [False, False]
        self.pursuit = [0, 0]
        self.reveals = [[0] * 6, [0] * 6]
        self.frac = n(lambda: None)
        self.taken_cur, self.taken_last = [0.0, 0.0], [0.0, 0.0]
        self.dealt_cur, self.dealt_last = [0.0, 0.0], [0.0, 0.0]
        self.hazard = [0.0, 0.0]
        for line in lines:
            self.feed(line)

    def ident(self, token):
        m = re.match(r'p([12])[a-z]?: (.+)$', token.strip())
        if not m:
            return None
        side, name = int(m.group(1)) - 1, m.group(2)
        names = self.names[side]
        for i, sp in enumerate(names):
            if sp == name:
                return side, i
        for i, sp in enumerate(names):                # a forme's default name is its base species (Deoxys-Attack)
            if sp.split('-')[0] == name and sum(1 for x in names if x.split('-')[0] == name) == 1:
                return side, i
        for i, sp in enumerate(names):                # repeated species carry a numbered nickname
            if name.startswith(sp) and name[len(sp):].isdigit():
                k = int(name[len(sp):])
                same = [j for j, x in enumerate(names) if x == sp]
                if len(same) >= k:
                    return side, same[k - 1]
        return None

    def close_window(self):
        if self.window is not None and self.window[2]:
            self.blocked[self.window[0]] += 1
        self.window = None

    @staticmethod
    def parse_frac(token):
        t = token.split()[0]
        if t == '0':
            return 0.0
        a, b = t.split('/')
        return int(a) / int(b)

    def feed(self, line):
        parts = line.split('|')
        if len(parts) < 2:
            return
        kind = parts[1]
        tags = parts[2:]
        if kind in ('turn', 'upkeep', 'win', '', 'switch', 'drag', 'move', 'cant'):
            self.close_window()
        if kind in ('turn', 'upkeep'):
            self.pursuit_marker = [False, False]
        if kind == 'turn':
            for side in (0, 1):
                if self.active[side] is not None:
                    self.tat[side][self.active[side]] += 1
                self.taken_last[side], self.taken_cur[side] = self.taken_cur[side], 0.0
                self.dealt_last[side], self.dealt_cur[side] = self.dealt_cur[side], 0.0
            self.turns = int(parts[2])
            self.last_marker = 'turn'
            for k in self.elapsed:
                for side in (0, 1):
                    for i in range(6):
                        if self.elapsed[k][side][i] is not None:
                            self.elapsed[k][side][i] += 1
            return
        if kind == 'upkeep':
            self.last_marker = 'upkeep'
            return
        who = self.ident(parts[2]) if len(parts) > 2 else None
        if kind == 'cant' and who and not (len(parts) > 3 and parts[3] == 'recharge'):
            self.decision_turns[who[0]].add(self.turns)
            self.pursuit_marker[who[0]] = False
        if kind == '-activate' and who and len(parts) > 3:
            if parts[3] in ('move: Protect', 'Protect', 'move: Detect', 'Detect') and self.window is not None \
                    and self.window[1] == who[0]:
                self.window = (self.window[0], self.window[1], True)
            if parts[3] == 'move: Pursuit':
                self.pursuit_marker[who[0]] = True
        if kind == '-damage' and who and len(parts) > 3:
            side, i = who
            new = self.parse_frac(parts[3])
            old = self.frac[side][i]
            drop = (old - new) if old is not None else 0.0
            self.frac[side][i] = new
            if self.active[side] == i:
                self.taken_cur[side] += drop
            if any(t.startswith('[from] Spikes') for t in tags):
                self.hazard[side] += drop
            untagged = not any(t.startswith('[from]') for t in tags[2:])
            if untagged and self.window is not None and self.window[1] == side:
                self.dealt_cur[self.window[0]] += drop
        if kind in ('-heal', '-sethp') and who and len(parts) > 3:
            self.frac[who[0]][who[1]] = self.parse_frac(parts[3])
        if kind == '-weather' and '[upkeep]' not in tags and toid(parts[2]) in ('raindance', 'sunnyday', 'sandstorm'):
            idx = {'raindance': 0, 'sunnyday': 2, 'sandstorm': 4}[toid(parts[2])]
            of = [t for t in tags if t.startswith('[of] ')]
            setter = self.ident(of[0][5:]) if of else None
            side = setter[0] if setter else (self.window[0] if self.window is not None else None)
            if side is not None:
                self.reveals[side][idx] = 1
                if any(t.startswith('[from] ability:') for t in tags):
                    self.reveals[side][idx + 1] = 1
        if kind in ('switch', 'drag'):
            side, i = who
            old = self.active[side]
            self.pursuit_marker[side] = False
            if old is not None and kind == 'switch':
                fainted = (self.hp[side][old] or '').startswith('0')
                baton = self.last_side_move[side] == 'batonpass' or any('Baton Pass' in t for t in tags)
                if not fainted and not baton:
                    self.switches[side] += 1
                    self.decision_turns[side].add(self.turns)
                    if not self.first_move[side]:
                        self.sba[side][old] += 1
                        facing = self.active[1 - side]
                        if facing is not None:
                            cell = self.matchup[side].setdefault(f'{old}:{facing}', [0, 0])
                            cell[0] += 1
            self.moved[side] = False
            self.first_move[side] = False
            self.last_side_move[side] = ''
            self.taken_cur[side] = self.taken_last[side] = 0.0
            self.dealt_cur[side] = self.dealt_last[side] = 0.0
            if len(parts) > 4:
                self.frac[side][i] = self.parse_frac(parts[4])
            if old is not None:
                self.borrowed[side][old] = ''
                self.last_move[side][old] = ''
                self.swapped[side][old] = False
                for k in self.elapsed:
                    self.elapsed[k][side][old] = None
            self.active[side] = i
            self.present[side][i] = True
            self.since[side][i] = self.turns
            self.hp[side][i] = parts[4] if len(parts) > 4 else None
        elif kind in ('-damage', '-heal', '-sethp') and who:
            self.hp[who[0]][who[1]] = parts[3]
        elif kind == 'faint' and who:
            self.hp[who[0]][who[1]] = '0 fnt'
        elif kind == 'move' and who:
            side = who[0]
            self.pursuit_marker[side] = False
            mv = toid(parts[3])
            called = any(t.startswith('[from]') for t in tags[2:])
            if not called:
                self.decision_turns[side].add(self.turns)
            if self.pursuit_marker[1 - side] and mv == 'pursuit':
                self.pursuit[side] += 1
            self.moved[side] = True
            self.last_side_move[side] = mv
            if not self.first_move[side]:
                self.first_move[side] = True
                self.saa[side][who[1]] += 1
                facing = self.active[1 - side]
                if facing is not None:
                    cell = self.matchup[side].setdefault(f'{who[1]}:{facing}', [0, 0])
                    cell[1] += 1
            self.window = (side, 1 - side, False)
            self.last_move[who[0]][who[1]] = toid(parts[3])
            self.move_turns[who[0]].add(self.turns)
            if toid(parts[3]) == 'wish':
                self.wish_turn[who[0]] = self.turns
        elif kind == '-ability' and who:
            ability = toid(parts[3])
            if any(t.startswith('[from] ability: Trace') for t in tags):
                self.borrowed[who[0]][who[1]] = ability
                if len(parts) > 4 and not parts[4].startswith('['):
                    self.original[who[0]][who[1]] = toid(parts[4])
                src = [t for t in tags if t.startswith('[of] ')]
                if src:
                    s = self.ident(src[0][5:])
                    if s:
                        self.original[s[0]][s[1]] = ability
            elif not self.borrowed[who[0]][who[1]]:
                self.original[who[0]][who[1]] = ability
        elif kind == 'cant' and who and len(parts) > 3 and parts[3] == 'recharge':
            self.pursuit_marker[who[0]] = False
        elif kind == 'cant' and who and len(parts) > 3 and parts[3] == 'ability: Truant':
            if not self.borrowed[who[0]][who[1]]:
                self.original[who[0]][who[1]] = 'truant'
        elif kind in ('-item', '-enditem') and who:
            self.shown_item[who[0]][who[1]] = toid(parts[3])
            if any('[from] move: Trick' in t for t in tags):
                self.item_mutated[who[0]][who[1]] = True
                self.swapped[who[0]][who[1]] = True
            if kind == '-enditem' and any('[from] move: Knock Off' in t for t in tags):
                self.credit[who[0]] += 1
        elif kind == '-activate' and who and len(parts) > 3:
            if parts[3] == 'move: Trick':
                self.swapped[who[0]][who[1]] = True
                src = [t for t in tags if t.startswith('[of] ')]
                if src:
                    s = self.ident(src[0][5:])
                    if s:
                        self.swapped[s[0]][s[1]] = True
            if parts[3] in ('move: Wrap', 'move: Bind', 'move: Fire Spin', 'move: Clamp', 'move: Whirlpool',
                            'move: Sand Tomb'):
                self.elapsed['wrap'][who[0]][who[1]] = 0
        elif kind == '-start' and who and len(parts) > 3:
            what = toid(parts[3])
            if what == 'encore':
                self.elapsed['encore'][who[0]][who[1]] = 0
            if what == 'confusion':
                self.elapsed['confusion'][who[0]][who[1]] = 0
        elif kind == '-end' and who and len(parts) > 3:
            what = toid(parts[3])
            if what == 'encore':
                self.elapsed['encore'][who[0]][who[1]] = None
            if what == 'confusion':
                self.elapsed['confusion'][who[0]][who[1]] = None
            if what in ('wrap', 'bind', 'firespin', 'clamp', 'whirlpool', 'sandtomb') or '[partiallytrapped]' in tags:
                self.elapsed['wrap'][who[0]][who[1]] = None
        if kind == '-weather':
            w = toid(parts[2])
            if '[upkeep]' in tags:
                self.upkeeps += 1
            else:
                self.weather = '' if w == 'none' else w
                self.upkeeps = 0
        # an ability named by an effect: "[from] ability: X" with "[of] Y" names Y's ability, else the subject's
        if kind != '-ability':
            frm = [t for t in tags if t.startswith('[from] ability: ')]
            if frm:
                ability = toid(frm[0][len('[from] ability: '):])
                of = [t for t in tags if t.startswith('[of] ')]
                target = self.ident(of[0][5:]) if of else who
                if target and not self.borrowed[target[0]][target[1]]:
                    self.original[target[0]][target[1]] = ability

    def hp_percent(self, side, i):
        hp = self.hp[side][i]
        if hp is None:
            return None
        token = hp.split()[0]
        if token == '0':
            return 0
        a, b = token.split('/')
        a, b = int(a), int(b)
        pct = math.ceil(100 * a / b)
        return 99 if pct == 100 and a < b else pct


# ---------------------------------------------------------------------------
# The simulator's value of one fact.

def mask_requested(mask):
    return any(mask)


def sim_value(fact, case, k):
    b = case['boundaries'][k]
    snap = b['snapshot']
    obs, side, phys, field = fact['seat_observer'], fact['side'], fact['physical'], fact['field']
    pub = Public(case['sets'], b['channels'][obs])
    sd = snap['sides'][side] if side is not None else None
    mon = sd['mons'][phys] if sd is not None and phys is not None else None
    active = sd['active'] if sd is not None else None
    amon = sd['mons'][active] if sd is not None and active is not None else None
    if field == 'boosts':
        return dict(zip(BOOSTS, mon['boosts'])), 'snapshot'
    if field == 'pp.remaining':
        return dict(zip(mon['moves'], mon['pp'])), 'snapshot'
    if field == 'encore_state':
        enc = mon['volatiles']['encore']
        return (None if enc is None else dict(move=enc['move'], duration=enc['duration'])), 'snapshot'
    if field == 'fainted':
        return bool(mon['fainted']), 'snapshot'
    if field == 'status':
        return mon['status'], 'snapshot'
    if field == 'active_slot':
        return active, 'snapshot'
    if field == 'weather':
        return snap['weather'], 'snapshot'
    if field == 'weather_permanent':
        return snap['weather_duration'] == 0, 'snapshot'
    if field == 'spikes':
        return [snap['sides'][0]['spikes'], snap['sides'][1]['spikes']], 'snapshot'
    if field == 'toxic_stage':
        return mon['tox_stage'] or 0, 'snapshot'
    if field == 'meanlook_trap':
        return bool(mon['volatiles']['trapped']), 'snapshot'
    if field == 'choice_locked':
        return bool(mon['volatiles']['choicelock']), 'snapshot'
    if field == 'sub_present':
        return mon['volatiles']['substitute'] is not None, 'snapshot'
    if field == 'stall_counter':
        c = mon['volatiles']['stall']
        return (0 if not c else int(round(math.log(c, 3)))), 'snapshot (stall counter 3^n)'
    if field == 'transformed':
        return bool(mon['transform']['transformed']), 'snapshot'
    if field == 'transform_species':
        return (mon['transform']['species'] if mon['transform']['transformed'] else ''), 'snapshot'
    if field == 'types':
        return [t.capitalize() for t in mon['transform']['types']], 'snapshot'
    if field == 'CATEGORY_PRIMARY':
        return mon['transform']['species'], 'snapshot'
    if field == 'CATEGORY_TYPE_1':
        return mon['transform']['types'][0].capitalize(), 'snapshot'
    if field == 'item_removed':
        return (mon['item'] == '' and bool(case['sets'][side][phys].get('item'))), 'snapshot'
    if field == 'item_original':
        return toid(case['sets'][side][phys].get('item')), 'authored set'
    if field == 'truant_skip_flip':
        # set by a native Truant arriving after |upkeep| and before the next |turn|; every |turn| clears it
        arrived_after_upkeep = False
        seen_upkeep = False
        for line in b['channels'][obs]:
            parts = line.split('|')
            if len(parts) < 2:
                continue
            if parts[1] == 'upkeep':
                seen_upkeep = True
            elif parts[1] == 'turn':
                seen_upkeep, arrived_after_upkeep = False, False
            elif parts[1] in ('switch', 'drag') and seen_upkeep:
                who = pub.ident(parts[2])
                if who and who[0] == side and toid(case['sets'][side][who[1]].get('ability')) == 'truant':
                    arrived_after_upkeep = True
        return arrived_after_upkeep, 'protocol'
    if field == 'truant_loaf':
        return bool(amon['truant_turn']), 'snapshot (active Truant clock)'
    if field == 'level':
        return case['sets'][side][phys]['level'], 'prepared set'
    if field == 'species':
        return toid(case['sets'][side][phys]['species']), 'prepared set'
    if field == 'volatiles':
        return sorted(n for n in mon['volatiles']['names'] if n in PUBLIC_VOLATILES), 'snapshot (public volatiles)'
    if field == 'turn':
        return snap['turn'], 'snapshot'
    if field == 'present':
        return pub.present[side][phys], 'protocol'
    if field == 'hp_percent':
        return pub.hp_percent(side, phys), 'protocol'
    if field == 'last_move':
        return pub.last_move[side][phys], 'protocol'
    if field == 'original_ability':
        return pub.original[side][phys], 'protocol'
    if field == 'borrowed_ability':
        return pub.borrowed[side][phys], 'protocol'
    if field == 'shown_ability':
        return pub.borrowed[side][phys] or pub.original[side][phys], 'protocol'
    if field == 'shown_item':
        return pub.shown_item[side][phys], 'protocol'
    if field == 'item_mutated':
        return pub.item_mutated[side][phys], 'protocol'
    if field == 'item_swapped':
        return pub.swapped[side][phys], 'protocol'
    if field == 'choice_public':
        return pub.shown_item[side][phys] in ('choiceband',), 'protocol'
    if field in ('encore_turns', 'confusion_turns', 'wrap_trap_turns'):
        key = {'encore_turns': 'encore', 'confusion_turns': 'confusion', 'wrap_trap_turns': 'wrap'}[field]
        v = pub.elapsed[key][side][phys]
        return (v or 0), 'protocol'
    if field == 'turns_active':
        since = pub.since[side][phys]
        return (None if since is None else pub.turns - since), 'protocol'
    if field == 'weather_upkeeps':
        return pub.upkeeps, 'protocol'
    if field == 'post_upkeep':
        return pub.last_marker == 'upkeep', 'protocol'
    if field == 'items_removed_credit':
        return pub.credit[side], 'protocol'
    if field == 'wish_set_turn':
        return (pub.wish_turn[side] if sd['wish'] is not None else 0), 'protocol and snapshot'
    if field == 'truant_known':
        i = pub.active[side]
        return (i is not None and (pub.borrowed[side][i] or pub.original[side][i]) == 'truant'), 'protocol'
    if field == 'traced_truant':
        i = pub.active[side]
        return (i is not None and pub.borrowed[side][i] == 'truant'), 'protocol'
    if field == 'moved':
        return pub.moved[side], 'protocol'
    if field == 'switches':
        return pub.switches[side], 'protocol'
    if field == 'opportunities':
        return len(pub.decision_turns[side]), 'protocol'
    if field == 'opportunity_turn':
        return (max(pub.decision_turns[side]) if pub.decision_turns[side] else -1), 'protocol'
    if field == 'switched_before_attack':
        return pub.sba[side][phys], 'protocol'
    if field == 'stayed_and_attacked':
        return pub.saa[side][phys], 'protocol'
    if field == 'turns_active_total':
        return pub.tat[side][phys], 'protocol'
    if field == 'matchup':
        return {k2: v for k2, v in pub.matchup[side].items() if any(v)}, 'protocol'
    if field == 'blocked':
        open_blocked = 1 if (pub.window is not None and pub.window[2] and pub.window[0] == side) else 0
        return pub.blocked[side] + open_blocked, 'protocol'
    if field == 'pursuit':
        return pub.pursuit[side], 'protocol'
    if field == 'weather_reveals':
        return pub.reveals[side], 'protocol'
    if field in ('last_damage_taken', 'damage_exact_taken'):
        return pub.taken_last[side], f'protocol (seat {obs} fold)'
    if field in ('last_damage_dealt', 'damage_exact_dealt'):
        return pub.dealt_last[side], f'protocol (seat {obs} fold)'
    if field in ('hazard_shown', 'hazard_exact'):
        return pub.hazard[side], f'protocol (seat {obs} fold)'
    return None, 'unchecked'


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool) and (isinstance(a, float) or isinstance(b, float)):
        return abs(a - b) <= 1e-6
    return freeze(a) == freeze(b)


def freeze(v):
    if isinstance(v, list):
        return tuple(freeze(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, freeze(x)) for k, x in v.items()))
    return v


def discover():
    out = []
    for d in EXPECT_DIRS:
        out += sorted((ROOT / d).rglob('*.a2_expect.json'))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('HELD_OUT', '.')))
    ap.add_argument('--showdown-root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    ap.add_argument('--node', default=os.environ.get('A_NODE', 'node'))
    ap.add_argument('--extra', action='append', default=[],
                    help='additional scenario:case_id to trace without expectations (transcript only)')
    ap.add_argument('files', nargs='*', type=Path)
    args = ap.parse_args(argv)
    if not args.showdown_root:
        sys.exit('no --showdown-root (POKEZERO_ENGINE_SHOWDOWN_ROOT)')
    args.out.mkdir(parents=True, exist_ok=True)
    sd = Showdown(args.node, args.showdown_root)
    files = [p.resolve() for p in args.files] or discover()
    results, transcripts = [], {}
    counts = dict(MATCH=0, DIFF=0, UNCHECKED=0, NO_BOUNDARY=0)
    todo = [(p, json.loads(p.read_text())) for p in files]
    for extra in args.extra:
        name, case_id = extra.split(':', 1)
        for d in ('gpu_engine/effect_probes', 'gpu_engine/pin_gate_scenarios', 'gpu_engine/a2_witnesses'):
            if (ROOT / d / f'{name}.json').exists():
                todo.append((ROOT / d / f'{name}.a2_trace', dict(scenario=name, case_id=case_id, facts=[])))
    for path, doc in todo:
        sdir = scenario_dir(path)
        scenario = json.loads((sdir / f"{doc['scenario']}.json").read_text())
        assignment = dict(enumerate_cases(scenario))[doc['case_id']]
        key = f"{sdir.relative_to(ROOT / 'gpu_engine').as_posix()}/{doc['scenario']}/{doc['case_id']}"
        try:
            case = run_case(sd, scenario, doc['case_id'], assignment)
        except Exception as exc:                       # a case that cannot run is reported, never skipped
            results.append(dict(case=key, error=str(exc)[:2000]))
            counts['DIFF'] += len(doc['facts'])
            continue
        case['script'] = scenario['script']
        transcripts[key] = dict(errors=case['errors'], boundaries=[dict(
            turn=bd['snapshot']['turn'], weather=bd['snapshot']['weather'], ended=bd['snapshot']['ended'],
            residual_pending=bd['snapshot'].get('residual_pending'),
            active=[s['active'] for s in bd['snapshot']['sides']],
            species=[[m['transform']['species'] for m in s['mons']] for s in bd['snapshot']['sides']],
            p1_lines=len(bd['channels'][0])) for bd in case['boundaries']],
            p1_channel=case['boundaries'][-1]['channels'][0], p2_channel=case['boundaries'][-1]['channels'][1])
        rows = []
        for f in doc['facts']:
            if f['step'] >= len(case['boundaries']):
                rows.append(dict(f, sim=None, source='no boundary', verdict='NO_BOUNDARY'))
                counts['NO_BOUNDARY'] += 1
                continue
            try:
                value, source = sim_value(f, case, f['step'])
            except Exception as exc:
                value, source = None, f'error: {exc}'
            if source == 'unchecked' or source.startswith('error'):
                verdict = 'UNCHECKED'
            else:
                verdict = 'MATCH' if same(value, f['value']) else 'DIFF'
            counts[verdict] += 1
            rows.append(dict(step=f['step'], seat_observer=f['seat_observer'], side=f['side'],
                             physical=f['physical'], field=f['field'], expected=f['value'], sim=value,
                             source=source, verdict=verdict))
        results.append(dict(case=key, errors=case['errors'], facts=rows,
                            diffs=[r for r in rows if r['verdict'] in ('DIFF', 'NO_BOUNDARY')]))
    sd.close()
    summary = dict(schema='pokezero.a2.expect_simrun.v1', simulator='24c80eef', cases=len(todo), counts=counts,
                   failing_cases=sorted(r['case'] for r in results if r.get('error') or r.get('diffs')))
    (args.out / 'a2_expect_simrun.json').write_text(json.dumps(dict(summary=summary, results=results), indent=1))
    (args.out / 'a2_expect_transcripts.json').write_text(json.dumps(transcripts, indent=1))
    print(json.dumps(summary))
    return 0 if counts['DIFF'] == 0 and counts['NO_BOUNDARY'] == 0 and not summary['failing_cases'] else 1


if __name__ == '__main__':
    sys.exit(main())
