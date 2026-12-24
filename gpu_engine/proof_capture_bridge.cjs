// Capture-capable Showdown bridge for gpu_engine/proof_capture.py: a SEPARATE process from effect_probe.cjs, which
// stays as it is. It answers the same JSON-lines commands (prepare, start, step) and builds every battle the same way
// (the same chance hooks, the same team filling, the same device-mode display settings), in device mode only. Each
// reply additionally carries, per battle, each player's literal OWNING stream since the previous boundary: exactly
// the chunks sim/battle-stream.ts getPlayerStreams pushes to that player, in the order the battle sends them. The
// battle's own send callback is recorded ('update' is split by sim/battle.ts extractChannelMessages for channels 1
// and 2; 'sideupdate' goes to the side it names), and Battle.sendUpdates is called at every request boundary (after
// battle start and after every step), as BattleStream._write does after every write. So the |request| packets are
// the simulator's own JSON, with their order, wait, update and error lines; nothing is rebuilt from a mask or a
// snapshot. sendUpdates draws nothing from the PRNG and changes no battle state (sentLogPos, sentRequests, sentEnd).
// usage: node proof_capture_bridge.cjs SHOWDOWN_ROOT
const path = require('node:path');
const readline = require('node:readline');
const rows = require('./team_rows.cjs');
const probe = require('./effect_probe.cjs');

const SCHEMA = 'pokezero.proof_capture_bridge.v1';

function setup(root) {
  const {Battle, extractChannelMessages} = require(path.join(root, 'dist/sim/battle.js'));
  const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
  const fs = require('node:fs');
  const pool = rows.load(root);
  const levels = JSON.parse(fs.readFileSync(path.join(root, 'dist/data/random-battles/gen3/sets.json'), 'utf8'));
  let tape = null, audit = [], initializing = null;
  require('./chance_hooks.cjs').install(Battle, PRNG, () => tape, row => audit.push(row), () => initializing,
    path.join(root, 'dist/sim/pokemon.js'));
  // The same probe-only forced single-candidate samples as effect_probe.cjs setup().
  const randomSwitchable = Battle.prototype.getRandomSwitchable;
  Battle.prototype.getRandomSwitchable = function (side) {
    const candidates = this.possibleSwitches(side);
    if (tape && candidates.length === 1) {
      audit.push({kind:'INERT_FORCED_SWITCH', move:this.activeMove && this.activeMove.id, candidates:1});
      return candidates[0];
    }
    return randomSwitchable.call(this, side);
  };
  const {Side} = require(path.join(root, 'dist/sim/side.js'));
  const randomFoe = Side.prototype.randomFoe;
  Side.prototype.randomFoe = function () {
    const actives = this.foes();
    if ((tape || initializing) && actives.length === 1) {
      audit.push({kind:'INERT_FORCED_FOE', side:this.n, candidates:1});
      return actives[0];
    }
    return randomFoe.call(this);
  };
  return {Battle, extractChannelMessages, pool, levels, setTape(value) {tape = value;}, setInitializing(value) {initializing = value;},
    takeAudit() {const a = audit; audit = []; return a;}};
}

// One battle's recorded send calls, as BattleStream's send callback receives them.
function recorder() {
  const sink = {events: []};
  sink.send = (type, data) => {
    sink.events.push([String(type), Array.isArray(data) ? data.join('\n') : String(data)]);
  };
  return sink;
}

// The owning streams since the previous drain: [p1 lines, p2 lines], each the concatenation of the chunks
// getPlayerStreams pushes to that player (an 'update' chunk is that channel's extracted lines joined by newlines; a
// 'sideupdate' chunk is everything after the side id), split into lines.
function drain(env, battle) {
  const out = [[], []];
  for (const [type, data] of battle.pzSink.events) {
    if (type === 'update') {
      const messages = env.extractChannelMessages(data, [1, 2]);
      out[0].push(...messages[1]);
      out[1].push(...messages[2]);
    } else if (type === 'sideupdate') {
      const cut = data.indexOf('\n');
      const side = cut < 0 ? data : data.slice(0, cut);
      const body = cut < 0 ? '' : data.slice(cut + 1);
      const k = side === 'p1' ? 0 : side === 'p2' ? 1 : -1;
      if (k < 0) throw new Error(`OWNING_STREAM: sideupdate for unknown side ${JSON.stringify(side)}`);
      out[k].push(...body.split('\n'));
    }
  }
  battle.pzSink.events = [];
  return out;
}

// The boundary's capture: the owning streams, the standing request flags the battle holds after the flush, and
// whether the battle ended. A flush failure is returned, never hidden.
function boundary(env, battle) {
  let flushError = null;
  try {
    battle.sendUpdates();
  } catch (e) {
    flushError = String(e && e.message || e);
  }
  return {owning:drain(env, battle), standing:probe.standingRequests(battle), ended:!!battle.ended,
    request_state:battle.requestState || '', flush_error:flushError};
}

function main() {
  const root = process.argv[2];
  if (!root) throw new Error('usage: proof_capture_bridge.cjs SHOWDOWN_ROOT');
  const env = setup(root);
  let battles = [];
  const reply = value => process.stdout.write(JSON.stringify(value) + '\n');
  const handlers = {
    prepare(cmd) {
      const sets = cmd.teams.map(team => team.map(set => probe.fill(env, set)));
      const teamRows = sets.map(team => team.map(set => rows.memberRow(env.pool.dex, env.pool.id, set)));
      const genders = sets.map(team => team.map(set => ({N:0, M:1, F:2})[set.gender] ?? -1));
      // gen3-PV14 D: the same happiness rows as effect_probe.cjs prepare (no key when no set carries happiness)
      const happiness = probe.happinessRows(sets);
      return {sets, rows:teamRows, vocabulary:env.pool.vocabulary, genders, ...(happiness ? {happiness} : {}), bridge:SCHEMA};
    },
    start(cmd) {
      if (!cmd.device) throw new Error('CAPTURE_REQUIRES_DEVICE: proof_capture_bridge.cjs runs device mode only');
      env.setTape(null); env.takeAudit();
      // The same gender-sensitive predicate and sensitive-lane refusals as effect_probe.cjs start (shared code).
      const sensitive = probe.genderSensitive(env, cmd.sets), refusals = probe.genderRefusals(env, cmd.sets);
      if (cmd.initial_ties !== undefined && (!Array.isArray(cmd.initial_ties) || cmd.initial_ties.length !== cmd.cases
          || cmd.initial_ties.some(x => x !== 0 && x !== 1))) throw Error('one initial tie bit per case required');
      const audits = [], entries = [];
      try {
        battles = Array.from({length:cmd.cases}, (_, i) => {
          const initial = {allow_inert_gender: !sensitive};
          if (cmd.initial_ties !== undefined) initial.initial_tie = cmd.initial_ties[i];
          if (cmd.quick_claw_deferred === true) initial.quick_claw_deferred = true;   // W21, as effect_probe.cjs start
          env.setInitializing(initial);
          const sink = recorder();
          const b = new env.Battle({formatid:cmd.format, seed:cmd.seed, send:sink.send});
          b.pzSink = sink;
          b.reportExactHP = false;
          cmd.sets.forEach((team, s) => b.setPlayer(`p${s + 1}`, {name:`p${s + 1}`, team:probe.nicknamed(team)}));
          for (const side of b.sides) side.pokemon.forEach((p, k) => {p.pzIndex = k;});
          // G6: this battle's own start audit and initial entry, taken before the next battle is built
          const own = probe.battleAudit(env, refusals);
          audits.push(own); entries.push(probe.initialEntry(b.log, own));
          return b;
        });
      } finally {env.setInitializing(null);}
      const out = {snapshots:battles.map(probe.snapshot), audit:[].concat(...audits, env.takeAudit()), audits,
        initial_entry:entries,
        detectors:battles.map(b => ({battle:probe.detectorBattle(b), log:probe.freshLog(b)}))};
      out.channels = battles.map(b => probe.playerChannels(env, b));
      const captured = battles.map(b => boundary(env, b));
      out.owning = captured.map(c => c.owning);
      out.standing = captured.map(c => ({...c.standing, ended:c.ended, request_state:c.request_state,
        flush_error:c.flush_error}));
      out.bridge = SCHEMA;
      return out;
    },
    step(cmd) {
      const results = battles.map((b, i) => {
        if (!cmd.live[i]) return null;
        env.setTape(cmd.tapes[i]); env.takeAudit();
        let error = null;
        const ignored = [];
        const pre = probe.detectorBattle(b), requests = probe.standingRequests(b);
        let made = ['', ''];
        try {
          const choices = cmd.choices[i].map((text, s) => {
            const req = b.sides[s].activeRequest, asked = !!req && !req.wait;
            if (!asked) {if (text) ignored.push(s); return '';}
            if (!text) throw new Error(`SCRIPT_MISSING_CHOICE: side ${s} is requested`);
            return probe.choice(b, s, text);
          });
          made = choices;
          b.makeChoices(...choices);
        } catch (e) {error = String(e && e.message || e);}
        env.setTape(null);
        const out = {snapshot:probe.snapshot(b), audit:env.takeAudit(), error, ignored,
          detector:{pre, post:probe.detectorBattle(b), log:probe.freshLog(b), requests, actions:{p1:made[0], p2:made[1]}}};
        out.channels = probe.playerChannels(env, b);
        const c = boundary(env, b);
        out.owning = c.owning;
        out.standing = {...c.standing, ended:c.ended, request_state:c.request_state, flush_error:c.flush_error};
        return out;
      });
      return {results, bridge:SCHEMA};
    },
  };
  const lines = readline.createInterface({input:process.stdin});
  lines.on('line', line => {
    if (!line.trim()) return;
    let cmd;
    try {
      cmd = JSON.parse(line);
      const handler = handlers[cmd.cmd];
      if (!handler) throw new Error(`unknown command ${cmd.cmd}`);
      reply({ok:true, ...handler(cmd)});
    } catch (e) {reply({ok:false, error:String(e && e.stack || e)});}
  });
}

module.exports = {recorder, drain, boundary, SCHEMA};
if (require.main === module) main();
