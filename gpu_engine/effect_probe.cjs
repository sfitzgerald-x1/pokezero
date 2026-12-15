// Showdown side of the per-move two-engine probe (gpu_engine/effect_probe.py).
// Diagnostic only: one Battle per enumerated case, driven turn by turn with the
// same semantic chance tape the JAX engine receives (chance_hooks.cjs, tape v6).
// JSON lines on stdin/stdout; usage: node effect_probe.cjs SHOWDOWN_ROOT
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const rows = require('./team_rows.cjs');

const BOOSTS = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'];
const DEFAULT_EVS = {hp:85, atk:85, def:85, spa:85, spd:85, spe:85};   // gen3 randbats (teams.ts)
const DEFAULT_IVS = {hp:31, atk:31, def:31, spa:31, spd:31, spe:31};

function setup(root) {
  const {Battle, extractChannelMessages} = require(path.join(root, 'dist/sim/battle.js'));
  const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
  const {State} = require(path.join(root, 'dist/sim/state.js'));
  const pool = rows.load(root);
  const levels = JSON.parse(fs.readFileSync(path.join(root, 'dist/data/random-battles/gen3/sets.json'), 'utf8'));
  let tape = null, audit = [], initializing = null;
  require('./chance_hooks.cjs').install(Battle, PRNG, () => tape, row => audit.push(row), () => initializing,
    path.join(root, 'dist/sim/pokemon.js'));
  // Probe-only (fidelity M1): a drag (Roar/Whirlwind) samples its target in getRandomSwitchable. With exactly one
  // switchable candidate the result is forced, so it is audited as inert instead of needing a tape role; the
  // engine's choose_bench forces the same mon. Two or more candidates still reach the hooked sample (unresolved).
  // Wrapping the caller, not sample, keeps the hooks' stack-frame checks (inert gender) intact.
  const randomSwitchable = Battle.prototype.getRandomSwitchable;
  Battle.prototype.getRandomSwitchable = function (side) {
    const candidates = this.possibleSwitches(side);
    if (tape && candidates.length === 1) {
      audit.push({kind:'INERT_FORCED_SWITCH', move:this.activeMove && this.activeMove.id, candidates:1});
      return candidates[0];
    }
    return randomSwitchable.call(this, side);
  };
  // Probe-only (fidelity tier D): Gen 3 Trace's onStart picks its source with side.randomFoe(), a sample over the foe
  // actives. In singles there is exactly one, so the pick is forced (the engine's Trace copies the one opposing active):
  // audited as inert, at battle start too, instead of an INITIAL_RANDOM or an unmapped sample. Zero or two or more
  // candidates still take the original path.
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
  return {Battle, State, extractChannelMessages, pool, levels, setTape(value) {tape = value;}, setInitializing(value) {initializing = value;},
    takeAudit() {const a = audit; audit = []; return a;}};
}

// Authored set -> complete set: the randbats level for the species unless given,
// randbats EVs/IVs unless given. The same object feeds Showdown and the pool row.
function fill(env, set) {
  const species = env.pool.dex.species.get(set.species);
  if (!species.exists) throw new Error(`unknown species: ${set.species}`);
  const level = set.level ?? env.levels[species.id]?.level;
  if (!Number.isInteger(level)) throw new Error(`no randbats level for ${species.id}; give level`);
  // The pinned dex collapses every typed Hidden Power to its generic slot id (dex.moves.get('hiddenpowerfire').id is
  // 'hiddenpower'); the generator and the pool rows keep the typed id (generate_teams.cjs), so a witness keeps it too,
  // and its engine state is built as a generated team's is. Showdown derives the same type from the IVs.
  const moveId = x => { const id = env.pool.toID(x); return id.startsWith('hiddenpower') && id !== 'hiddenpower' ? id : env.pool.dex.moves.get(x).id; };
  const out = {species:species.name, level, moves:set.moves.map(moveId),
    item:set.item || '', ability:set.ability, evs:{...DEFAULT_EVS, ...(set.evs || {})},
    ivs:{...DEFAULT_IVS, ...(set.ivs || {})}};
  if (set.nature) out.nature = set.nature;
  if (set.gender) out.gender = set.gender;
  for (const move of out.moves) if (!env.pool.dex.moves.get(move).exists) throw new Error(`unknown move: ${move}`);
  return out;
}

function choice(battle, side, text) {
  if (!text) return '';
  const [kind, value] = text.split(/\s+/, 2);
  if (kind === 'move') {
    // A lock (a charge turn, a locked move, Bide): the request offers the one move, as "move 1", while the mask
    // (requestMask) marks the slot that holds it; translate that slot to the request's position.
    const s = battle.sides[side], req = s.activeRequest, active = s.active[0];
    const moves = req && req.active && req.active[0] && req.active[0].moves;
    const slot = Number(value) - 1;
    if (moves && moves.length === 1 && active && slot > 0 && active.moveSlots[slot]
        && active.moveSlots[slot].id === moves[0].id) return 'move 1';
    return text;
  }
  if (kind !== 'switch') return text;
  // Scripts name party members by original (authored) 1-based position.
  const target = Number(value) - 1;
  const index = battle.sides[side].pokemon.findIndex(p => p.pzIndex === target);
  if (index < 0) throw new Error(`no party member ${value}`);
  return `switch ${index + 1}`;
}

function requestMask(battle, side) {
  const s = battle.sides[side], req = s.activeRequest, mask = Array(9).fill(false);
  if (!req || req.wait || battle.ended) return mask;
  const active = s.active[0], order = s.pokemon.slice().sort((a, b) => a.pzIndex - b.pzIndex);
  const bench = order.filter(p => p !== active);
  const forced = !!(req.forceSwitch && req.forceSwitch[0]);
  if (!forced && req.active) {
    const moves = req.active[0].moves || [];
    const slots = active.moveSlots;
    if (moves.length === 1 && (slots.length !== 1 || moves[0].id !== slots[0].id)) {
      // A lock (charge, recharge, Struggle): every slot holding the move, else slot 0.
      let any = false;
      slots.forEach((m, i) => {if (m.id === moves[0].id) {mask[i] = true; any = true;}});
      if (!any) mask[0] = true;
    } else {
      moves.forEach((m, i) => {mask[i] = !m.disabled;});
    }
  }
  const trapped = !forced && !!(req.active && (req.active[0].trapped || req.active[0].maybeTrapped));
  bench.forEach((p, i) => {mask[4 + i] = !trapped && !p.fainted && p.hp > 0;});
  return mask;
}

function originalIndex(pokemon) {return pokemon && pokemon.pzIndex !== undefined ? pokemon.pzIndex : null;}

function snapshot(battle) {
  const sides = battle.sides.map(side => {
    const mons = side.pokemon.slice().sort((a, b) => a.pzIndex - b.pzIndex).map(p => {
      const v = p.volatiles;
      return {hp:p.hp, maxhp:p.maxhp, status:p.status || '', fainted:!!p.fainted,
        gender:({M:1,F:2})[p.gender] || 0,
        status_time:p.status === 'slp' ? (p.statusState.time ?? null) : null,
        tox_stage:p.status === 'tox' ? (p.statusState.stage ?? null) : null,
        boosts:BOOSTS.map(b => p.boosts[b]), item:p.item || '', item_knocked:!!p.itemKnockedOff,
        moves:p.moveSlots.map(m => m.id), pp:p.moveSlots.map(m => m.pp),
        volatiles:{
          confusion:v.confusion ? v.confusion.time : null,
          choicelock:v.choicelock ? v.choicelock.move : null,
          encore:v.encore ? {duration:v.encore.duration ?? null, move:v.encore.move} : null,
          perishsong:v.perishsong ? v.perishsong.duration : null,
          yawn:v.yawn ? v.yawn.duration : null,
          partiallytrapped:v.partiallytrapped ? {duration:v.partiallytrapped.duration,
            source:originalIndex(v.partiallytrapped.source)} : null,
          mustrecharge:v.mustrecharge ? v.mustrecharge.duration : null,
          destinybond:!!v.destinybond,
          attract:!!v.attract,
          // the relation's recorded source (effectState.source) as its side's original party index, compared with the
          // engine's attract_source: two engines must not agree on the bit while disagreeing on when it ends
          attract_source:v.attract && v.attract.source ? originalIndex(v.attract.source) : null,
          substitute:v.substitute ? v.substitute.hp : null,
          // move_proof's comparison contract: Protect/Detect/Endure's stall counter and the linked trap volatiles
          stall:v.stall ? (v.stall.counter ?? null) : null, stall_duration:v.stall ? (v.stall.duration ?? null) : null,
          trapped:!!v.trapped, trapper:!!v.trapper,
          // two-turn moves (Solar Beam, Dig, Fly, ...): the charge volatile and its remaining turns
          twoturnmove:v.twoturnmove ? {duration:v.twoturnmove.duration ?? null, move:v.twoturnmove.move || null} : null,
          names:Object.keys(v).sort(),
        },
        // Transform (compared only under require_fields ["transform"]): the copy's species, stats, types, ability and
        // Hidden Power, and the base move slots (baseMoveSlots: the revert's moves and PP).
        transform:{transformed:!!p.transformed, species:p.species.id,
          stats:['atk', 'def', 'spa', 'spd', 'spe'].map(k => p.storedStats[k]), types:p.getTypes().map(t => t.toLowerCase()),
          ability:p.ability || '', hp_type:(p.hpType || '').toLowerCase(), hp_power:p.hpPower ?? null,
          base_moves:p.baseMoveSlots.map(m => m.id), base_pp:p.baseMoveSlots.map(m => m.pp)},
        // not compared: the holder's own ability and its species' typing, so move_proof can tell a natural holder from
        // a copied ability (Trace) or a changed type (Color Change) when it scopes an exemption or reads a witness
        natural:{ability:p.baseAbility || '', types:p.species.types.map(t => t.toLowerCase())},
        // move_proof's comparison contract: Truant's clock (Gen 3 writes it on the holder's switch-in and residual)
        truant_turn:!!p.truantTurn};
    });
    // move_proof's comparison contract: Spikes layers and the active slot's Wish (duration and stored HP).
    const wish = side.slotConditions && side.slotConditions[0] && side.slotConditions[0].wish;
    return {active:originalIndex(side.active[0]), mons, mask:requestMask(battle, side.n),
      spikes:side.sideConditions.spikes ? side.sideConditions.spikes.layers : 0,
      // not compared: the side's conditions by name (Safeguard and Mist silently stop a secondary in Gen 3)
      side_conditions:Object.keys(side.sideConditions).sort(),
      action_pending:battle.queue.list.some(a => a.pokemon === side.active[0] && a.choice === 'move'),
      wish:wish ? {duration:wish.duration ?? null, hp:wish.hp ?? null} : null};
  });
  const winner = !battle.ended ? null : battle.winner === 'p1' ? 0 : battle.winner === 'p2' ? 1 : 2;
  const field = battle.field;
  return {turn:battle.turn, ended:!!battle.ended, winner, sides, log_tail:battle.log.slice(-40),
    residual_pending:battle.queue.list.some(a => a.choice === 'residual'),
    weather:field.weather || '', weather_duration:field.weather ? (field.weatherState.duration ?? null) : null};
}

// The gate's trigger detector (pin_gate.py detect_initial_triggers / detect_step_triggers) reads the same fields
// random play reads from State.serializeBattle: each side's pokemon in side order (active first), and the field's
// weather. This is that projection of the live Battle; it changes no state and draws nothing.
function detectorBattle(battle) {
  return {
    field:{weather:battle.field.weather || ''},
    sides:battle.sides.map(side => ({pokemon:side.pokemon.map(p => ({
      set:{species:p.set.species}, ability:p.ability || '', item:p.item || '', itemKnockedOff:!!p.itemKnockedOff,
      status:p.status || '', statusState:{time:p.statusState.time ?? null, skippedTime:p.statusState.skippedTime ?? null},
      moveSlots:p.moveSlots.map(m => ({id:m.id, pp:m.pp})),
      volatiles:Object.fromEntries(Object.keys(p.volatiles).sort().map(k => [k, {}])),
      hp:p.hp, fainted:!!p.fainted,
    }))})),
  };
}

// The protocol lines since the previous call (the detector's per-step log), and the requests standing before a step.
function freshLog(battle) {
  const fresh = battle.log.slice(battle.pzDetectorCursor || 0);
  battle.pzDetectorCursor = battle.log.length;
  return fresh;
}

function standingRequests(battle) {
  const out = {};
  battle.sides.forEach((side, s) => {
    const req = side.activeRequest;
    out[`p${s + 1}`] = req ? {forceSwitch:req.forceSwitch ?? null, wait:!!req.wait} : null;
  });
  return out;
}

// Device mode (effect_probe.py --device): each player's own protocol channel since the previous call, as
// sim/battle-stream.ts getPlayerStreams sends it: sim/battle.ts extractChannelMessages gives a |split|pN block's
// secret line to channel N and its shared line to every other channel (an empty shared line is skipped).
// In a2 mode this log projection is kept strictly as a check; the captured transport stream is `streams`.
function playerChannels(env, battle) {
  const fresh = battle.log.slice(battle.pzLogCursor || 0);
  battle.pzLogCursor = battle.log.length;
  const messages = env.extractChannelMessages(fresh.join('\n'), [1, 2]);
  return [messages[1], messages[2]];
}

// A2 mode: per-battle transport stream capture mirroring sim/battle-stream.ts BattleStream + getPlayerStreams
// (sim/battle-stream.ts:46,78-82,396-450; scripts/battle_bridge.mjs:168-174). Callbacks, buffers and cursors are
// strictly scoped to one Battle instance and never mutate battle choices, chance draws or non-transport state.
function createStreamCapture(env) {
  const lines = [[], []];
  const cursors = [0, 0];
  let ended = false;

  function pushLines(seat, text) {
    if (!text) return;
    const parts = String(text).split('\n').filter(line => line.length > 0);
    if (parts.length > 0) lines[seat].push(...parts);
  }

  function send(type, data) {
    const payload = Array.isArray(data) ? data.join('\n') : String(data ?? '');
    if (type === 'update') {
      const channelMessages = env.extractChannelMessages(payload, [1, 2]);
      pushLines(0, channelMessages[1].join('\n'));
      pushLines(1, channelMessages[2].join('\n'));
    } else if (type === 'sideupdate') {
      const nl = payload.indexOf('\n');
      const side = nl < 0 ? payload : payload.slice(0, nl);
      const sideData = nl < 0 ? '' : payload.slice(nl + 1);
      if (side === 'p1') pushLines(0, sideData);
      else if (side === 'p2') pushLines(1, sideData);
    } else if (type === 'end') {
      ended = true;
    }
  }

  function drain(battle) {
    if (battle) battle.sendUpdates();
    const out = [lines[0].slice(cursors[0]), lines[1].slice(cursors[1])];
    cursors[0] = lines[0].length;
    cursors[1] = lines[1].length;
    return out;
  }

  return {send, drain, isEnded() {return ended;}};
}

// Independent boundary request state read directly from Showdown's live side.activeRequest (never the stream cache).
function boundaryRequests(battle) {
  return battle.sides.map(s => s.activeRequest ? JSON.parse(JSON.stringify(s.activeRequest)) : null);
}

// Device mode: Custom Game has no Species Clause, so a side may repeat a species, and two mons with one public ident
// (p2a: Gengar) are one identity on the protocol (B2's wire joins an arrival to an encounter by its ident). A repeated
// species' later members get a nickname (Gengar2): display only; Gen 3 Random Battle never repeats a species.
function nicknamed(team) {
  const seen = {};
  return team.map(set => {
    seen[set.species] = (seen[set.species] || 0) + 1;
    return seen[set.species] > 1 ? {...set, name:`${set.species}${seen[set.species]}`} : {...set};
  });
}

function main() {
  const root = process.argv[2];
  if (!root) throw new Error('usage: effect_probe.cjs SHOWDOWN_ROOT');
  const env = setup(root);
  let battles = [], device = false, a2 = false, a2Capture = false;
  const captures = new WeakMap();
  const reply = value => process.stdout.write(JSON.stringify(value) + '\n');
  const handlers = {
    prepare(cmd) {
      const sets = cmd.teams.map(team => team.map(set => fill(env, set)));
      const teamRows = sets.map(team => team.map(set => rows.memberRow(env.pool.dex, env.pool.id, set)));
      // Retain explicit authored gender; old insensitive fixtures keep UNKNOWN.
      const genders=sets.map(team=>team.map(set=>({N:0,M:1,F:2})[set.gender] ?? -1));
      return {sets, rows:teamRows, vocabulary:env.pool.vocabulary, genders};
    },
    start(cmd) {
      env.setTape(null); env.takeAudit();
      // Start-of-battle randomness uses the seeded PRNG but is audited by the chance
      // hooks: an M/F gender draw is inert unless a set uses Attract or Cute Charm,
      // the end-of-turn Quick Claw roll is inert without a Quick Claw holder, and
      // the per-case initial tie is shared with the engine; other draws stay audited.
      const genderSensitive = cmd.sets.some(team => team.some(set =>
        set.moves.includes('attract') || env.pool.toID(set.ability) === 'cutecharm'));
      if (cmd.initial_ties !== undefined && (!Array.isArray(cmd.initial_ties) || cmd.initial_ties.length !== cmd.cases
          || cmd.initial_ties.some(x => x !== 0 && x !== 1))) throw Error('one initial tie bit per case required');
      device = !!cmd.device;
      a2 = device && !!cmd.a2;   // observation-parity runs: captured per-seat streams, requests and serialized battle
      a2Capture = a2 && cmd.capture !== false;
      try {
        battles = Array.from({length:cmd.cases}, (_, i) => {
          const initial = {allow_inert_gender: !genderSensitive};
          // An older caller without the coordinate keeps the audited unresolved fallback.
          if (cmd.initial_ties !== undefined) initial.initial_tie = cmd.initial_ties[i];
          env.setInitializing(initial);
          const cap = a2Capture ? createStreamCapture(env) : null;
          const opts = {formatid:cmd.format, seed:cmd.seed};
          // Pass send into Battle BEFORE either setPlayer so the initial update and requests are captured.
          if (cap) opts.send = cap.send;
          const b = new env.Battle(opts);
          if (cap) captures.set(b, cap);
          // Device mode: the Custom Game format is a debug format, so getHealth shares the exact HP (sim/battle.ts
          // reportExactHP = !!format.debug; sim/pokemon.ts getHealth). Gen 3 Random Battle shares HP Percentage
          // Mod's percent, which is what B2 and the device's public HP read. Display only: no state or PRNG change.
          if (device) b.reportExactHP = false;
          cmd.sets.forEach((team, s) => b.setPlayer(`p${s + 1}`, {name:`p${s + 1}`, team:device ? nicknamed(team) : team.map(x => ({...x}))}));
          for (const side of b.sides) side.pokemon.forEach((p, idx) => {p.pzIndex = idx;});
          return b;
        });
      } finally {env.setInitializing(null);}
      const drainedStreams = a2Capture ? battles.map(b => captures.get(b).drain(b)) : null;
      const out = {snapshots:battles.map(snapshot), audit:env.takeAudit(),
        detectors:battles.map(b => ({battle:detectorBattle(b), log:freshLog(b)}))};
      if (device) {
        out.channels = battles.map(b => playerChannels(env, b));
        // Each seat's full request at this boundary (null: none), for request-ownership checks, and the simulator's
        // own serialized battle (sim/state.ts serializeBattle) for the independent simulator-side expectations.
        if (a2) {
          if (drainedStreams !== null) out.streams = drainedStreams;
          out.requests = battles.map(boundaryRequests);
          out.request_source = 'side.activeRequest';
          out.battles = battles.map(b => JSON.parse(JSON.stringify(env.State.serializeBattle(b))));
        }
      }
      return out;
    },
    step(cmd) {
      const results = battles.map((b, i) => {
        if (!cmd.live[i]) return null;
        env.setTape(cmd.tapes[i]); env.takeAudit();
        let error = null;
        const ignored = [];
        const pre = detectorBattle(b), requests = standingRequests(b);
        let made = ['', ''];
        try {
          // A side Showdown is not asking (wait) gets no choice; a requested side
          // without a scripted choice is a script error, never an automatic one.
          const choices = cmd.choices[i].map((text, s) => {
            const req = b.sides[s].activeRequest, asked = !!req && !req.wait;
            if (!asked) {if (text) ignored.push(s); return '';}
            if (!text) throw new Error(`SCRIPT_MISSING_CHOICE: side ${s} is requested`);
            return choice(b, s, text);
          });
          made = choices;
          b.makeChoices(...choices);
        } catch (e) {error = String(e && e.message || e);}
        env.setTape(null);
        // Drain at each choice boundary, at corrections/choice errors, and at terminal finalisation.
        const cap = a2Capture ? captures.get(b) : null;
        const drained = cap ? cap.drain(b) : null;
        const out = {snapshot:snapshot(b), audit:env.takeAudit(), error, ignored,
          detector:{pre, post:detectorBattle(b), log:freshLog(b), requests, actions:{p1:made[0], p2:made[1]}}};
        if (device) {
          out.channels = playerChannels(env, b);
          if (a2) {
            if (drained !== null) out.streams = drained;
            out.requests = boundaryRequests(b);
            out.request_source = 'side.activeRequest';
            out.submitted_choices = made;
            out.choice_errors = b.sides.map(s => (s.choice && s.choice.error) || null);
            out.battle = JSON.parse(JSON.stringify(env.State.serializeBattle(b)));
          }
        }
        return out;
      });
      return {results};
    },
    choose(cmd) {
      if (!a2) throw new Error('choose is only supported in a2 mode');
      const idx = cmd.case ?? 0;
      const b = battles[idx];
      if (!b) throw new Error(`unknown battle index ${idx}`);
      const s = cmd.side;
      if (s !== 0 && s !== 1) throw new Error(`invalid side ${s}`);
      env.setTape(cmd.tape || null); env.takeAudit();
      let accepted = false, error = null, made = '';
      try {
        made = choice(b, s, cmd.choice);
        accepted = !!b.choose(`p${s + 1}`, made);
      } catch (e) {error = String(e && e.message || e);}
      env.setTape(null);
      const cap = a2Capture ? captures.get(b) : null;
      const drained = cap ? cap.drain(b) : null;
      const out = {accepted, error, submitted_choice:made,
        choice_error:(b.sides[s].choice && b.sides[s].choice.error) || null,
        snapshot:snapshot(b), audit:env.takeAudit(), channels:playerChannels(env, b),
        requests:boundaryRequests(b), request_source:'side.activeRequest',
        battle:JSON.parse(JSON.stringify(env.State.serializeBattle(b)))};
      if (drained !== null) out.streams = drained;
      return out;
    },
    finalize() {
      if (!a2) throw new Error('finalize is only supported in a2 mode');
      const drained = a2Capture ? battles.map(b => captures.get(b).drain(b)) : null;
      const out = {ended:battles.map(b => !!b.ended), channels:battles.map(b => playerChannels(env, b)),
        requests:battles.map(boundaryRequests), request_source:'side.activeRequest'};
      if (drained !== null) out.streams = drained;
      return out;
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

module.exports = {fill, requestMask, snapshot, choice, playerChannels, createStreamCapture, boundaryRequests, nicknamed, detectorBattle, freshLog, standingRequests};
if (require.main === module) main();
