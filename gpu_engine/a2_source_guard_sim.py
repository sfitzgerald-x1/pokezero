"""Batched, instrumented simulator driver for the A2 source guard (re-simulation).

Every unit the guard checks is a real battle played by the bound December simulator from a parametrised script. Nothing
the simulator emits is edited afterwards. One Node process plays a batch of jobs; each battle is constructed fresh
(independent initialisation), so a batch result equals the single-battle result for the same job and seed.

A job is ``{id, format, p1, p2, steps, seed}``. Each team member's nickname is its species name, so protocol idents are
production-style (``p1a: Blastoise``). A step is ``{before, p1, p2}``:

* ``before`` sets initial conditions only: hp, status, stats and PP. It never manufactures the event or PP
  consequence under test. The tweaks are echoed in the result.
* A choice is ``'use <move id>'`` (resolved at choice time to the active Pokemon's slot holding that move), a literal
  ``'move N'``, ``'switch N'`` or ``'default'``.

The result binds the job, seed, simulator identity, owner channel (filtered ``lines`` and unmodified ``raw_lines``),
every p1 request boundary with its oracle, the resolved choices, and an ordered semantic event trace:

``pay``
    every PP deduction (``Pokemon.deductPP``): mon, move, amount, paid, whether the slot was copied (transformed),
    and the opposing active's effective ability at that moment
``pressure``
    every DeductPP event (the Pressure check): holder, holder's effective ability, user, move, extra PP
``run`` / ``use``
    a chosen move run, and every move use with its source effect (callers: Sleep Talk, Pursuit)
``transform`` / ``ability``
    transformInto results with the donor; ability changes (Trace)

Events carry ``at``, the omniscient log length when they happened, so they order against log lines and requests.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SCHEMA = 'pokezero.a2.source_guard_sim.v1'
FORMAT = 'gen3randombattle'   # the production format; explicit teams replace the generated ones (no debug lines)
SEED_BUDGET = 8
BATCH = 120


def seed(i: int) -> list:
    """The frozen seed sequence: the i-th seed (0-based) a job may use. All four 16-bit words derive from a hash of
    the index, so successive seeds differ in every word of the generator state."""
    digest = hashlib.sha256(f'pokezero.a2.source_guard.seed.{i}'.encode()).digest()
    return [int.from_bytes(digest[k:k + 2], 'big') for k in (0, 2, 4, 6)]


DRIVER = r"""
const root = process.argv[1];
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const {Battle, extractChannelMessages} = require(root + '/dist/sim/battle.js');
const {Pokemon} = require(root + '/dist/sim/pokemon.js');
const {Dex} = require(root + '/dist/sim/dex.js');
const dex = Dex.mod('gen3');

let rec = null;   // the running battle's recorder
// The stable team member: its side and its index in the team as submitted, read from the simulator's own construction
// (Side keeps the submitted team; each Pokemon keeps its own set object, sim/side.ts:242-246 and sim/pokemon.ts:347),
// so it is defined from construction on (lead Trace included) and unchanged by switching, fainting or Transform.
const memberOf = mon => { const i = mon.side.team.indexOf(mon.set); return i < 0 ? null : i; };
const who = mon => mon ? {side: mon.side.id, member: memberOf(mon), name: mon.name} : null;
const foeOf = mon => { const s = mon.side.foe; return s && s.active[0] ? s.active[0] : null; };
// The ordered trace: every log line, instrumented event, request (both sides, WAIT included), setup and choice, in the
// order they occur. Log lines are flushed into the trace whenever anything else is observed, so the interleaving is
// exact (never inferred from log length). Each entry carries a monotone seq, the battle turn and the script step.
const flush = () => {
  if (!rec) return;
  const log = rec.battle.log;
  while (rec.logSeen < log.length) {
    rec.trace.push({seq: rec.trace.length, kind: 'line', at: rec.logSeen, turn: rec.battle.turn, step: rec.step});
    rec.logSeen++;
  }
};
const mark = entry => {
  flush();
  entry.seq = rec.trace.length; entry.turn = rec.battle.turn; entry.step = rec.step;
  rec.trace.push(entry);
  return entry.seq;
};
const ev = (battle, e) => {
  if (rec && rec.battle === battle) {
    e.at = battle.log.length; e.seq = rec.events.length;
    if (!('action' in e)) e.action = rec.stack.length ? rec.stack[rec.stack.length - 1].aid : null;
    e.tseq = mark({kind: 'event', event: e.seq});
    rec.events.push(e);
  }
};
// Action identity: every runMove and useMove call opens an action (parent: the enclosing action; root: the outermost).
const open = (battle, kind, mon, move, source) => {
  if (!(rec && rec.battle === battle)) return null;
  const parent = rec.stack.length ? rec.stack[rec.stack.length - 1] : null;
  const a = {aid: rec.nextAid++, parent: parent ? parent.aid : null, root: parent ? parent.root : null, group: []};
  if (a.root === null) a.root = a.aid;
  // the slot of this move in the user's current move slots and its PP when the action starts (a zero-PP call is
  // visible here even though no deduction succeeds)
  const slotIndex = mon ? mon.moveSlots.findIndex(s => s.id === move) : -1;
  ev(battle, {k: 'action', aid: a.aid, kind, parent: a.parent, root: a.root, mon: who(mon), move, source: source || null,
              slot: slotIndex, pp_before: slotIndex >= 0 ? mon.moveSlots[slotIndex].pp : null,
              step: rec.step, turn: battle.turn, action: parent ? parent.aid : null});
  rec.stack.push(a);
  return a;
};
const close = (battle, a) => {
  if (!a || !(rec && rec.battle === battle)) return;
  const i = rec.stack.lastIndexOf(a);
  if (i >= 0) rec.stack.splice(i);
  ev(battle, {k: 'action_end', aid: a.aid, action: a.parent});
};

const origDeduct = Pokemon.prototype.deductPP;
Pokemon.prototype.deductPP = function (move, amount, target) {
  const m = this.battle.dex.moves.get(move);
  const index = this.moveSlots.findIndex(s => s.id === m.id);
  const bindex = this.baseMoveSlots.findIndex(s => s.id === m.id);
  const slot = index >= 0 ? this.moveSlots[index] : null, base = bindex >= 0 ? this.baseMoveSlots[bindex] : null;
  const before = slot ? slot.pp : null, baseBefore = base ? base.pp : null;
  const frame = rec && rec.battle === this.battle && rec.stack.length ? rec.stack[rec.stack.length - 1] : null;
  const me = who(this);
  const group = frame && frame.group && frame.group.length && frame.group[0].user.side === me.side
    && frame.group[0].user.member === me.member ? frame.group : null;
  const paid = origDeduct.call(this, move, amount, target);
  const foe = foeOf(this);
  const e = {k: 'pay', mon: me, move: m.id, amount: amount || 1, paid, slot: index, base_slot: bindex,
             pp_before: before, pp_after: slot ? slot.pp : null,
             base_before: baseBefore, base_after: base ? base.pp : null,
             copied: Boolean(this.transformed), foe: who(foe), foe_ability: foe ? foe.ability : null,
             surcharge_of: group ? group.map(g => g.seq) : [],
             nominal_extra: group ? group.reduce((a, g) => a + g.extra, 0) : 0};
  ev(this.battle, e);
  if (group) {
    for (const g of group) { g.ev.surcharge_seq = e.seq; g.ev.charged_move = m.id; g.ev.charged_slot = index; }
    frame.group = [];
  }
  return paid;
};
const origTransform = Pokemon.prototype.transformInto;
Pokemon.prototype.transformInto = function (pokemon, effect) {
  const movesBefore = this.moveSlots.map(s => [s.id, s.pp, s.maxpp]);
  const ok = origTransform.call(this, pokemon, effect);
  ev(this.battle, {k: 'transform', mon: who(this), donor: who(pokemon), ok: Boolean(ok), moves_before: movesBefore,
                   ability: this.ability, moves: this.moveSlots.map(s => [s.id, s.pp, s.maxpp])});
  return ok;
};
const origSetAbility = Pokemon.prototype.setAbility;
Pokemon.prototype.setAbility = function (ability, source, ...rest) {
  const before = this.ability;
  const out = origSetAbility.call(this, ability, source, ...rest);
  ev(this.battle, {k: 'ability', mon: who(this), from: before, to: this.ability, ok: Boolean(out)});
  return out;
};

function instrument(battle) {
  const runEvent = battle.runEvent.bind(battle);
  battle.runEvent = function (eventid, target, source, effect, relayVar, ...rest) {
    const out = runEvent(eventid, target, source, effect, relayVar, ...rest);
    if (eventid === 'DeductPP') {
      const e = {k: 'pressure', holder: who(target), holder_ability: target ? target.ability : null, user: who(source),
                 move: effect && effect.id, extra: out === true ? 0 : (out || 0),
                 surcharge_seq: null, charged_move: null, charged_slot: null};
      ev(battle, e);
      const frame = rec && rec.battle === battle && rec.stack.length ? rec.stack[rec.stack.length - 1] : null;
      if (frame && e.extra > 0) { frame.group = frame.group || []; frame.group.push({seq: e.seq, user: e.user, extra: e.extra, ev: e}); }
    }
    return out;
  };
  const actions = battle.actions;
  const runMove = actions.runMove.bind(actions);
  actions.runMove = function (moveOrMoveName, pokemon, ...rest) {
    const id = dex.moves.get(moveOrMoveName).id;
    const a = open(battle, 'run', pokemon, id, null);
    ev(battle, {k: 'run', mon: who(pokemon), move: id});
    try { return runMove(moveOrMoveName, pokemon, ...rest); } finally { close(battle, a); }
  };
  const useMove = actions.useMove.bind(actions);
  actions.useMove = function (move, pokemon, options) {
    // the source effect exactly as useMoveInner resolves it (an explicit option, else the running effect)
    let src = options && options.sourceEffect;
    if (!src && battle.effect && battle.effect.id) src = battle.effect;
    if (src && ['instruct', 'custapberry'].includes(src.id)) src = null;
    const id = dex.moves.get(move).id;
    const a = open(battle, 'use', pokemon, id, src ? src.id : null);
    ev(battle, {k: 'use', mon: who(pokemon), move: id, source: src ? src.id : null});
    try { return useMove(move, pokemon, options); } finally { close(battle, a); }
  };
}

const canon = (mon, id) => id === 'hiddenpower' ? 'hiddenpower' + mon.hpType.toLowerCase() : id;
function identity(mon) {
  return {name: mon.name, species: mon.species.name, level: mon.level, ability: mon.baseAbility, item: mon.item,
          gender: mon.gender, moves: mon.baseMoveSlots.map(s => canon(mon, s.id))};
}
function oracle(battle) {
  const p1 = {};
  for (const mon of battle.p1.pokemon) {
    p1[mon.name] = {
      fainted: mon.fainted, active: mon.isActive, transformed: Boolean(mon.transformed), ability: mon.ability,
      status: mon.status, hp: mon.hp,
      base: mon.baseMoveSlots.map(s => [canon(mon, s.id), s.pp, s.maxpp]),
      current: mon.moveSlots.map(s => [canon(mon, s.id), s.pp, s.maxpp, Boolean(s.disabled)]),
    };
  }
  const foe = battle.p2.active[0];
  return {p1, p2_active: foe ? {name: foe.name, ability: foe.ability, fainted: foe.fainted,
                                transformed: Boolean(foe.transformed)} : null};
}

function apply(battle, before) {
  for (const sid of ['p1', 'p2']) {
    const tweak = before[sid];
    if (!tweak) continue;
    const mon = battle[sid].active[0];
    if (tweak.hp !== undefined) mon.hp = tweak.hp;
    if (tweak.setStatus) mon.setStatus(tweak.setStatus);
    if (tweak.status) { mon.status = tweak.status; mon.statusState = battle.initEffectState({id: tweak.status, target: mon}); }
    for (const [stat, value] of Object.entries(tweak.stats || {})) mon.storedStats[stat] = value;
    for (const [move, value] of Object.entries(tweak.pp || {})) {
      for (const slot of mon.moveSlots) if (move === '*' || canon(mon, slot.id) === move) slot.pp = value;
      for (const slot of mon.baseMoveSlots) if (move === '*' || canon(mon, slot.id) === move) slot.pp = value;
    }
  }
}

function resolve(battle, sid, token, n, choices, errors) {
  if (!token || !token.startsWith('use ')) return token || 'default';
  const want = token.slice(4);
  const mon = battle[sid].active[0];
  const index = mon.moveSlots.findIndex(s => canon(mon, s.id) === want);
  if (index < 0) { errors.push(`${sid} step ${n}: ${mon.name} has no ${want}`); return 'default'; }
  choices.push({step: n, side: sid, mon: mon.name, token, slot: index, move: want, copied: Boolean(mon.transformed)});
  return `move ${index + 1}`;
}

function runJob(job) {
  const lines = [], raw = [], boundaries = [], errors = [], choices = [];
  const keep = line => line !== '' && line !== '|' && !line.startsWith('|t:|');
  let battle = null;
  const send = (type, data) => {
    if (Array.isArray(data)) data = data.join('\n');
    if (type === 'update') {
      for (const line of extractChannelMessages(data, [1])[1]) { raw.push(line); if (keep(line)) lines.push(line); }
    } else if (type === 'sideupdate') {
      const cut = data.indexOf('\n');
      const side = data.slice(0, cut), body = data.slice(cut + 1);
      if (body.startsWith('|error|')) errors.push(side + ' ' + body);
      if (side !== 'p1') {
        for (const line of body.split('\n')) {
          if (line.startsWith('|request|')) mark({kind: 'request', side, wait: Boolean(JSON.parse(line.slice('|request|'.length)).wait)});
        }
        return;
      }
      for (const line of body.split('\n')) {
        raw.push(line);
        if (!keep(line)) continue;
        if (line.startsWith('|request|')) {
          const request = JSON.parse(line.slice('|request|'.length));
          boundaries.push({at: battle.log.length, line: lines.length, raw_line: raw.length - 1,
                           request, truth: oracle(battle),
                           tseq: mark({kind: 'request', side: 'p1', boundary: boundaries.length, wait: Boolean(request.wait)})});
        }
        lines.push(line);
      }
    }
  };
  for (const team of [job.p1, job.p2]) {
    for (const set of team) { const sp = dex.species.get(set.species); set.species = sp.name; set.name = sp.name; }
  }
  battle = new Battle({formatid: job.format, seed: job.seed, send});
  rec = {battle, events: [], trace: [], logSeen: 0, step: null, stack: [], nextAid: 0};
  instrument(battle);
  battle.setPlayer('p1', {name: 'Us', team: job.p1});
  battle.setPlayer('p2', {name: 'Them', team: job.p2});
  const sets = {p1: battle.p1.pokemon.map(identity), p2: battle.p2.pokemon.map(identity)};
  let stop = false;
  for (const [n, step] of job.steps.entries()) {
    // the script ends where a side must replace a fainted Pokemon and the step names no replacement
    for (const sid of ['p1', 'p2']) {
      const request = battle[sid].activeRequest;
      if (request && request.forceSwitch && !String(step[sid] || '').startsWith('switch')) stop = true;
    }
    if (stop) break;
    rec.step = n;
    if (step.before) mark({kind: 'setup'});
    apply(battle, step.before || {});
    if (n === 0 && step.before) battle.makeRequest();
    battle.sendUpdates();
    if (battle.ended) break;
    for (const sid of ['p1', 'p2']) {
      const request = battle[sid].activeRequest;
      if (!request || request.wait) continue;
      const choice = resolve(battle, sid, step[sid], n, choices, errors);
      mark({kind: 'choice', side: sid, choice, choice_index: choices.length && choices[choices.length - 1].step === n
            && choices[choices.length - 1].side === sid ? choices.length - 1 : null});
      if (!battle.choose(sid, choice)) errors.push(`${sid} step ${n} refused ${choice}`);
    }
  }
  battle.sendUpdates();
  rec.step = null;
  flush();
  const out = {id: job.id, seed: job.seed, sets, lines, raw_lines: raw, boundaries, choices, errors,
               events: rec.events, trace: rec.trace, log: battle.log.slice(), final: oracle(battle), ended: battle.ended,
               tweaks: job.steps.map(s => s.before || {})};
  rec = null;
  return out;
}

for (const job of input.jobs) {
  let result;
  try { result = runJob(job); } catch (e) { result = {id: job.id, seed: job.seed, exception: String(e && e.stack || e)}; rec = null; }
  process.stdout.write(JSON.stringify(result) + '\n');
}
"""
DRIVER_SHA256 = hashlib.sha256(DRIVER.encode()).hexdigest()


class SimulatorError(RuntimeError):
    pass


def node_identity(path: str | None = None) -> dict:
    """The Node binary the driver runs, by absolute path ($POKEZERO_NODE): {version, sha256}. The path is used to run it
    and is never recorded."""
    path = path or os.environ.get('POKEZERO_NODE')
    if not path or not os.path.isabs(path) or not os.path.isfile(path):
        raise SimulatorError('REFUSE_NODE_IDENTITY: no absolute Node path')
    version = subprocess.run([path, '--version'], capture_output=True, text=True, check=False).stdout.strip()
    return {'version': version, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(), '_path': path}


def _batch(jobs: Sequence[Mapping], root: Path, node: Mapping) -> list:
    payload = json.dumps({'jobs': list(jobs)})
    result = subprocess.run([node['_path'], '-e', DRIVER, str(root)], input=payload, capture_output=True, text=True,
                            timeout=1800, check=False)
    if result.returncode:
        raise SimulatorError(f'driver exit {result.returncode}: {result.stderr[-2000:]}')
    out = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if [r['id'] for r in out] != [j['id'] for j in jobs]:
        raise SimulatorError('driver returned a different job sequence')
    return out


def simulate(jobs: Sequence[Mapping], root: Path, node: Mapping, workers: int | None = None) -> list:
    """Play every job (each with its own seed) in batches across worker processes; results in job order."""
    jobs = list(jobs)
    chunks = [jobs[i:i + BATCH] for i in range(0, len(jobs), BATCH)]
    workers = workers or max(1, (os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(lambda chunk: _batch(chunk, root, node), chunks))
    return [r for part in parts for r in part]


def omniscient(log: Iterable[str]) -> list:
    """The omniscient log as (index, line): for each |split| block keep the secret line, drop the public copy."""
    out, skip = [], 0
    log = list(log)
    for i, line in enumerate(log):
        if skip:
            skip -= 1
            continue
        if line.startswith('|split|'):
            out.append((i + 1, log[i + 1]))
            skip = 2
            continue
        out.append((i, line))
    return out


def stream(result: Mapping) -> list:
    """The ordered semantic stream from the driver's trace, in the exact order things happened.

    Items: ('line', text) for each omniscient log line (the secret copy of a |split| block, never its public copy),
    ('event', event), ('request', p1 boundary index), ('request_p2', {'wait': bool}), ('choice', entry) and
    ('setup', entry). A result without a trace refuses (TraceError): order is never inferred from log length."""
    trace = result.get('trace')
    if not isinstance(trace, list):
        raise TraceError('the result has no ordered trace')
    keep = dict(omniscient(result['log']))
    events = result['events']
    out, last = [], -1
    for entry in trace:
        if entry['seq'] != last + 1:
            raise TraceError(f"trace sequence broken at {entry['seq']}")
        last = entry['seq']
        kind = entry['kind']
        if kind == 'line':
            if entry['at'] in keep:
                out.append(('line', keep[entry['at']]))
        elif kind == 'event':
            out.append(('event', events[entry['event']]))
        elif kind == 'request' and entry['side'] == 'p1':
            out.append(('request', entry['boundary']))
        elif kind == 'request':
            out.append(('request_p2', {'wait': entry['wait']}))
        elif kind in ('choice', 'setup'):
            out.append((kind, entry))
        else:
            raise TraceError(f'unknown trace entry {kind!r}')
    if [e['at'] for e in trace if e['kind'] == 'line'] != list(range(len(result['log']))):
        raise TraceError('the trace does not hold every log line exactly once, in order')
    if [e['event'] for e in trace if e['kind'] == 'event'] != list(range(len(events))):
        raise TraceError('the trace does not hold every event once, in order')
    if [e['boundary'] for e in trace if e['kind'] == 'request' and e['side'] == 'p1'] != list(range(len(result['boundaries']))):
        raise TraceError('the trace does not hold every p1 request once, in order')
    return out


class TraceError(ValueError):
    """A result whose ordered trace is missing or inconsistent with its log, events or requests."""


def surcharge(result: Mapping, base: Mapping) -> dict:
    """The Pressure surcharge of a base payment's root action (event schema v2): the surcharge deductions linked
    explicitly to their DeductPP group (pay.surcharge_of, pressure.surcharge_seq), by the same team member under the
    same root action. Returns {'paid': the actual (bounded) surcharge paid, 'nominal': the summed nominal extra,
    'holders': the holders' current abilities, 'groups': the linked groups, 'unlinked': DeductPP results with extra > 0
    and no surcharge deduction, 'broken': links that are not one-to-one}."""
    events = result['events']
    roots = {e['aid']: e['root'] for e in events if e['k'] == 'action'}
    root = roots.get(base.get('action'))
    out = {'paid': 0, 'nominal': 0, 'holders': [], 'groups': 0, 'unlinked': 0, 'broken': 0}
    if root is None:
        return dict(out, broken=1)
    mine = lambda e: roots.get(e.get('action')) == root
    for e in events:
        if not mine(e):
            continue
        if e['k'] == 'pressure' and e['user'] == base['mon'] and e['extra'] > 0:
            if e.get('surcharge_seq') is None:
                out['unlinked'] += 1
                continue
            pay = events[e['surcharge_seq']]
            if pay['k'] != 'pay' or e['seq'] not in pay.get('surcharge_of', []) or pay['mon'] != base['mon']:
                out['broken'] += 1
        elif e['k'] == 'pay' and e['mon'] == base['mon'] and e.get('surcharge_of'):
            group = [events[s] for s in e['surcharge_of']]
            if any(g['k'] != 'pressure' or g.get('surcharge_seq') != e['seq'] for g in group):
                out['broken'] += 1
                continue
            if e['nominal_extra'] != sum(g['extra'] for g in group) or e['amount'] != e['nominal_extra']:
                out['broken'] += 1
            out['groups'] += 1
            out['paid'] += e['paid']
            out['nominal'] += e['nominal_extra']
            out['holders'] += [g['holder_ability'] for g in group]
    return out


def result_digest(result: Mapping) -> str:
    """sha256 of the bound recording: lines, raw lines (|t:| masked), boundaries, events, choices, sets, seed, trace, the
    full log the trace indexes, and the setup tweaks."""
    import re
    masked = [re.sub(r'^\|t:\|\d+$', '|t:|', line) for line in result['raw_lines']]
    body = {k: result[k] for k in ('lines', 'boundaries', 'events', 'choices', 'sets', 'seed', 'trace', 'log', 'tweaks')}
    body['raw_lines'] = masked
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
