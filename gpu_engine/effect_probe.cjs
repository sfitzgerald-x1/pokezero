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
  return {Battle, extractChannelMessages, pool, levels, setTape(value) {tape = value;}, setInitializing(value) {initializing = value;},
    takeAudit() {const a = audit; audit = []; return a;}};
}

// Authored set -> complete set: the randbats level for the species unless given,
// randbats EVs/IVs unless given. The same object feeds Showdown and the pool row.
function fill(env, set) {
  const species = env.pool.dex.species.get(set.species);
  if (!species.exists) throw new Error(`unknown species: ${set.species}`);
  const level = set.level ?? env.levels[species.id]?.level;
  if (!Number.isInteger(level)) throw new Error(`no randbats level for ${species.id}; give level`);
  const out = {species:species.name, level, moves:set.moves.map(x => env.pool.dex.moves.get(x).id),
    item:set.item || '', ability:set.ability, evs:{...DEFAULT_EVS, ...(set.evs || {})},
    ivs:{...DEFAULT_IVS, ...(set.ivs || {})}};
  if (set.nature) out.nature = set.nature;
  if (set.gender) {
    // gen3-PV14 D: an authored gender must be one the species can have. sim/pokemon.ts:360-361 takes set.gender before
    // the species' fixed gender, so an invalid one would otherwise reach the battle silently.
    const fixed = species.gender || '';
    if (!['M', 'F', 'N'].includes(set.gender) || (fixed ? set.gender !== fixed : set.gender === 'N')) {
      throw new Error(`GENDER_INVALID_FOR_SPECIES: ${species.name} cannot be ${JSON.stringify(set.gender)}`
        + ` (species gender ${JSON.stringify(fixed || 'M/F')})`);
    }
    out.gender = set.gender;
  }
  // gen3-PV14 D: authored happiness, an exact integer 0..255 (0 kept); absent leaves the set as before, and Showdown's
  // Pokemon constructor gives 255 (sim/pokemon.ts:363). No clamping: an out-of-range value is refused, not clamped.
  if (set.happiness !== undefined) {
    if (!Number.isInteger(set.happiness) || set.happiness < 0 || set.happiness > 255) {
      throw new Error(`HAPPINESS_DOMAIN: ${species.name} happiness ${JSON.stringify(set.happiness)} is not an integer 0..255`);
    }
    out.happiness = set.happiness;
  }
  for (const move of out.moves) if (!env.pool.dex.moves.get(move).exists) throw new Error(`unknown move: ${move}`);
  return out;
}

// gen3-PV14 D: prepare's happiness rows, [[value or null per member] per team], or null when no set carries happiness,
// in which case prepare's reply has no 'happiness' key at all (byte-identical to before).
function happinessRows(sets) {
  if (!sets.some(team => team.some(set => set.happiness !== undefined))) return null;
  return sets.map(team => team.map(set => set.happiness !== undefined ? set.happiness : null));
}

// The gender-sensitive test both bridges use for start's allow_inert_gender (unchanged predicate): a set that knows
// Attract or has Cute Charm. Gen 3 copies abilities only from a Pokemon in the battle (Trace, Role Play, Skill Swap),
// so a battle with no such set cannot acquire one.
function genderSensitive(env, sets) {
  return sets.some(team => team.some(set => set.moves.includes('attract') || env.pool.toID(set.ability) === 'cutecharm'));
}

// gen3-PV14 D: the sensitive-lane gender check. In a gender-sensitive battle every member whose gender is a random
// draw at construction (no authored gender, no species-fixed gender; sim/pokemon.ts:361), lead or bench, can decide an
// Attract or Cute Charm outcome once active, so each is a named UNRESOLVED row in that battle's start audit (move_proof
// turns it into UNRESOLVED_INITIAL_CHANCE). Conservative: every such member in either team, not only those a script
// brings in. An insensitive battle gets no rows (unchanged).
function genderRefusals(env, sets) {
  if (!genderSensitive(env, sets)) return [];
  const out = [];
  sets.forEach((team, s) => team.forEach((set, k) => {
    if (set.gender) return;
    const species = env.pool.dex.species.get(set.species);
    if (species.gender) return;
    out.push({kind:'UNRESOLVED', reason:'GENDER_SENSITIVE_RANDOM', side:s, slot:k, species:species.name, bench:k !== 0});
  }));
  return out;
}

// G6 (gen3-PV14): one battle's initial entry, from its own protocol lines (battle.log from |start| to the first
// |turn|; the secret copy of a |split| pair skipped, its shared copy kept) and its own start audit. switches: every
// switch/drag/replace line in order; handlers: every minor line an entry handler wrote ([from] effect, or an -ability /
// -item / -enditem announcement), with its holder (the [of] ident for -weather / -fieldstart / -sidestart, else the
// line's own ident), the holder's side and the consequence lines that follow it before the next handler; tie: the
// COUPLED_INITIAL initial_tie raw of this battle (null unless exactly one). index is the line's position in battle.log.
const INITIAL_ENTRY_SCHEMA = 'pokezero.initial_entry.v1';
function identSide(ident) {const m = /^p([12])[a-z]?: /.exec(ident || ''); return m ? Number(m[1]) - 1 : null;}
function initialEntry(log, audit) {
  const lines = [];
  for (let k = 0; k < log.length; k++) {
    if (log[k].startsWith('|split|')) {k++; continue;}
    lines.push([k, log[k]]);
  }
  const first = lines.findIndex(([, l]) => l === '|start' || l.startsWith('|start|'));
  const last = lines.findIndex(([, l]) => l.startsWith('|turn|'));
  const window = lines.slice(first < 0 ? 0 : first, last < 0 ? lines.length : last);
  const switches = [], handlers = [];
  for (const [index, line] of window) {
    const p = line.split('|'), kind = p[1] || '';
    if (kind === 'switch' || kind === 'drag' || kind === 'replace') {
      switches.push({index, kind, side:identSide(p[2]), ident:p[2]});
      continue;
    }
    if (!kind.startsWith('-')) continue;
    const from = p.slice(2).find(x => x.startsWith('[from] ')) || null;
    const of = p.slice(2).find(x => x.startsWith('[of] ')) || null;
    let effect = null;
    if (from) effect = from.slice(7);
    else if (kind === '-ability' && p[3]) effect = `ability: ${p[3]}`;
    else if ((kind === '-item' || kind === '-enditem') && p[3]) effect = `item: ${p[3]}`;
    if (!effect) {
      if (handlers.length) handlers[handlers.length - 1].consequences.push({index, line});
      continue;
    }
    const ofIdent = of ? of.slice(5) : null;
    const holder = ['-weather', '-fieldstart', '-sidestart'].includes(kind) && ofIdent ? ofIdent : (p[2] || null);
    handlers.push({index, line, kind, effect, holder, side:identSide(holder), of:ofIdent, consequences:[]});
  }
  const ties = audit.filter(r => r.kind === 'COUPLED_INITIAL' && r.role === 'initial_tie').map(r => r.raw);
  return {schema:INITIAL_ENTRY_SCHEMA, tie:ties.length === 1 ? ties[0] : null, tie_rows:ties.length, switches, handlers,
    handler_sides:handlers.map(h => h.side), first_handler_side:handlers.length ? handlers[0].side : null};
}

// G6: one battle's own start audit: the sensitive-lane gender refusals first, then exactly the rows its construction
// pushed (takeAudit right after each battle), so no battle's audit reaches another's lane.
function battleAudit(env, refusals) {
  const own = env.takeAudit();
  return refusals.length ? [...refusals.map(r => ({...r})), ...own] : own;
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
        // gen3-PV14 D: only for a member authored with happiness (absent: no key, the snapshot as before)
        ...(p.set.happiness !== undefined ? {happiness:p.happiness} : {}),
        boosts:BOOSTS.map(b => p.boosts[b]), item:p.item || '', item_knocked:!!p.itemKnockedOff,
        // Gen 3 batch W24: pokemon.lastItem (eatItem / useItem; moved to the incoming active on a Gen 3 switch-in).
        last_item:p.lastItem || '',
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
      // move_proof's comparison contract (Gen 3 batch W04): the remaining turns of the four timed side conditions,
      // sideConditions[id].duration (set at sim/side.ts:428-438, decremented each Residual and removed at 0 by
      // sim/battle.ts:530-537). An absent condition is 0; a present one without an integer duration is null, which
      // move_proof reports as a harness gap, never as 0.
      side_durations:Object.fromEntries(['reflect', 'lightscreen', 'safeguard', 'mist'].map(id => {
        const state = side.sideConditions[id];
        return [id, !state ? 0 : Number.isInteger(state.duration) ? state.duration : null];
      })),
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
// random play reads from State.serializeBattle: each side's pokemon in side order (active first), its original-to-current
// team permutation, the field's weather, truantTurn, and attract's recorded source. This is that projection of the live
// Battle; it changes no state and draws nothing.
function detectorBattle(battle) {
  return {
    field:{weather:battle.field.weather || ''},
    sides:battle.sides.map((side, sideIndex) => {
      const order = Array(side.pokemon.length);
      side.pokemon.forEach((p, pos) => {
        const orig = Number.isInteger(p.pzIndex) ? p.pzIndex : pos;
        order[orig] = pos + 1;
      });
      if (order.some(x => x === undefined)) {
        throw new Error(`detectorBattle: side ${sideIndex} has incomplete original-slot permutation`);
      }
      const team = order.join(order.length > 9 ? ',' : '');
      return {
        team,
        pokemon:side.pokemon.map(p => {
          if (typeof p.truantTurn !== 'boolean') {
            throw new Error(`detectorBattle: pokemon ${p.set.species} missing boolean truantTurn`);
          }
          return {
            set:{species:p.set.species}, ability:p.ability || '', item:p.item || '', itemKnockedOff:!!p.itemKnockedOff,
            truantTurn:p.truantTurn,
            status:p.status || '', statusState:{time:p.statusState.time ?? null, skippedTime:p.statusState.skippedTime ?? null},
            moveSlots:p.moveSlots.map(m => ({id:m.id, pp:m.pp})),
            volatiles:Object.fromEntries(Object.keys(p.volatiles).sort().map(k => {
              const v = p.volatiles[k];
              if (k === 'attract') {
                if (!v || !v.source) throw new Error(`detectorBattle: attract volatile on ${p.set.species} missing source`);
                const s = battle.sides.indexOf(v.source.side);
                const pos = s >= 0 ? battle.sides[s].pokemon.indexOf(v.source) : -1;
                if (pos < 0) throw new Error(`detectorBattle: attract source on ${p.set.species} not found on any side`);
                return [k, {source:`[Pokemon:p${s + 1}${String.fromCharCode(97 + pos)}]`}];
              }
              return [k, {}];
            })),
            hp:p.hp, fainted:!!p.fainted,
          };
        }),
      };
    }),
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
function playerChannels(env, battle) {
  const fresh = battle.log.slice(battle.pzLogCursor || 0);
  battle.pzLogCursor = battle.log.length;
  const messages = env.extractChannelMessages(fresh.join('\n'), [1, 2]);
  return [messages[1], messages[2]];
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
  let battles = [], device = false;
  const reply = value => process.stdout.write(JSON.stringify(value) + '\n');
  const handlers = {
    prepare(cmd) {
      const sets = cmd.teams.map(team => team.map(set => fill(env, set)));
      const teamRows = sets.map(team => team.map(set => rows.memberRow(env.pool.dex, env.pool.id, set)));
      // Retain explicit authored gender; old insensitive fixtures keep UNKNOWN.
      const genders=sets.map(team=>team.map(set=>({N:0,M:1,F:2})[set.gender] ?? -1));
      const happiness = happinessRows(sets);
      return {sets, rows:teamRows, vocabulary:env.pool.vocabulary, genders, ...(happiness ? {happiness} : {})};
    },
    start(cmd) {
      env.setTape(null); env.takeAudit();
      // Start-of-battle randomness uses the seeded PRNG but is audited by the chance
      // hooks: an M/F gender draw is inert unless a set uses Attract or Cute Charm,
      // the end-of-turn Quick Claw roll is inert without a Quick Claw holder, and
      // the per-case initial tie is shared with the engine; other draws stay audited.
      const sensitive = genderSensitive(env, cmd.sets), refusals = genderRefusals(env, cmd.sets);
      if (cmd.initial_ties !== undefined && (!Array.isArray(cmd.initial_ties) || cmd.initial_ties.length !== cmd.cases
          || cmd.initial_ties.some(x => x !== 0 && x !== 1))) throw Error('one initial tie bit per case required');
      device = !!cmd.device;
      const audits = [], entries = [];
      try {
        battles = Array.from({length:cmd.cases}, (_, i) => {
          const initial = {allow_inert_gender: !sensitive};
          // An older caller without the coordinate keeps the audited unresolved fallback.
          if (cmd.initial_ties !== undefined) initial.initial_tie = cmd.initial_ties[i];
          // Gen 3 batch W21: turn 1's Quick Claw roll is the first tape's quick_claw value (chance_hooks.cjs), asked for
          // only when the caller's tapes carry it.
          if (cmd.quick_claw_deferred === true) initial.quick_claw_deferred = true;
          env.setInitializing(initial);
          const b = new env.Battle({formatid:cmd.format, seed:cmd.seed});
          // Device mode: the Custom Game format is a debug format, so getHealth shares the exact HP (sim/battle.ts
          // reportExactHP = !!format.debug; sim/pokemon.ts getHealth). Gen 3 Random Battle shares HP Percentage
          // Mod's percent, which is what B2 and the device's public HP read. Display only: no state or PRNG change.
          if (device) b.reportExactHP = false;
          cmd.sets.forEach((team, s) => b.setPlayer(`p${s + 1}`, {name:`p${s + 1}`, team:device ? nicknamed(team) : team.map(x => ({...x}))}));
          for (const side of b.sides) side.pokemon.forEach((p, i) => {p.pzIndex = i;});
          const own = battleAudit(env, refusals);
          audits.push(own); entries.push(initialEntry(b.log, own));
          return b;
        });
      } finally {env.setInitializing(null);}
      // 'audit' stays the concatenation of every battle's rows (as before, for older readers); 'audits' and
      // 'initial_entry' are per battle (G6) and are what move_proof assigns to each lane.
      const out = {snapshots:battles.map(snapshot), audit:[].concat(...audits, env.takeAudit()), audits, initial_entry:entries,
        detectors:battles.map(b => ({battle:detectorBattle(b), log:freshLog(b)}))};
      if (device) out.channels = battles.map(b => playerChannels(env, b));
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
        const out = {snapshot:snapshot(b), audit:env.takeAudit(), error, ignored,
          detector:{pre, post:detectorBattle(b), log:freshLog(b), requests, actions:{p1:made[0], p2:made[1]}}};
        if (device) out.channels = playerChannels(env, b);
        return out;
      });
      return {results};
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

module.exports = {fill, requestMask, snapshot, choice, playerChannels, nicknamed, detectorBattle, freshLog, standingRequests,
  happinessRows, genderSensitive, genderRefusals, initialEntry, battleAudit, INITIAL_ENTRY_SCHEMA};
if (require.main === module) main();
