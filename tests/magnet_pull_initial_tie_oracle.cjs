'use strict';
/**
 * F3 unit & direct-simulator oracle for mirror Magnet Pull ties at initialization and turn phase.
 * Runs against whichever pinned Showdown checkout is passed as process.argv[2]
 * (both December 24c80eef and April f76228a1).
 */
const assert = require('node:assert/strict');
const path = require('node:path');

const root = process.argv[2];
const hooksPath = process.argv[3];
if (!root || !hooksPath) {
  throw new Error('usage: node magnet_pull_initial_tie_oracle.cjs <showdown-root> <chance_hooks.cjs>');
}

const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
const {Dex} = require(path.join(root, 'dist/sim/dex.js'));
const {install, TAPE_V6} = require(hooksPath);

let control = null;
let initPacket = null;
let events = [];
const pokemonPath = path.join(root, 'dist/sim/pokemon.js');
const hooksHandle = install(Battle, PRNG, () => control, e => events.push(e), () => initPacket, pokemonPath);
assert.ok(hooksHandle.pinnedRevision() === '24c80eef' || hooksHandle.pinnedRevision() === 'f76228a1', `explicit pin admission required, got ${hooksHandle.pinnedRevision()}`);

function makeTape(nonce) {
  return {
    schema: TAPE_V6,
    nonce,
    draws: [Array(12).fill(0), Array(12).fill(0)],
    secondary: [0, 0],
    sleep_talk: [0, 0],
    effect: [Array(5).fill(0), Array(5).fill(0)],
    phazing: [0, 0],
    entry_ties: [0, 0],
    resuming: false,
  };
}

function publicLog(log) {
  return log.filter(l => !l.startsWith('|t:|') && !l.startsWith('|debug|'));
}

function snapshot(battle) {
  return {
    turn: battle.turn,
    ended: battle.ended,
    log: publicLog(battle.log),
    sides: battle.sides.map(side => {
      const a = side.active[0];
      const req = side.activeRequest;
      return {
        species: a.species.id,
        ability: a.ability,
        baseAbility: a.baseAbility,
        hp: a.hp,
        trapped: a.trapped,
        maybeTrapped: a.maybeTrapped,
        request: req ? {
          wait: Boolean(req.wait),
          trapped: Boolean(req.active?.[0]?.trapped),
          maybeTrapped: Boolean(req.active?.[0]?.maybeTrapped),
          moves: req.active?.[0]?.moves?.map(m => [m.id, m.pp, Boolean(m.disabled)]) || null,
          bench_alive: req.side?.pokemon?.map(p => [p.ident, p.active, p.condition]) || null,
        } : null,
      };
    }),
  };
}

function filler() {
  return [
    {species: 'Blissey', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
  ];
}

/**
 * Start a battle with forced handler order (without hooks) OR with hooks installed,
 * then execute turn 1 ('move 1', 'move 1' = Splash) to verify continuation to next boundary.
 */
function runInitBattle(t1, t2, initialTie, {useHooks = true, forcedHandlerOrder = 0, equalizeSpeed = null, initOnly = false} = {}) {
  const battle = new Battle({formatid: 'gen3customgame', seed: [11, 22, 33, 44]});
  let handlerTieCount = 0;
  let initHandlerTieCount = 0;

  if (!useHooks) {
    const origSort = battle.speedSort;
    battle.speedSort = function(list, comparator) {
      const shuf = this.prng.shuffle;
      this.prng.shuffle = (items, start = 0, end = items.length) => {
        if (end - start < 2) return;
        const grp = items.slice(start, end);
        if (grp.length === 2 && grp.every(h => h?.effect?.id === 'magnetpull')) {
          handlerTieCount++;
          grp.sort((a, b) => (a.effectHolder.side.n === forcedHandlerOrder ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        // Lead switch-in tie: force initialTie deterministically
        if (grp.length === 2 && grp.every(x => x?.side && Array.isArray(x.moveSlots))) {
          grp.sort((a, b) => (a.side.n === initialTie ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        if (grp.length === 2 && grp.every(x => x?.choice === 'runSwitch' || x?.choice === 'move')) {
          grp.sort((a, b) => (a.pokemon.side.n === initialTie ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        return shuf.call(battle.prng, items, start, end);
      };
      try { return origSort.call(this, list, comparator); } finally { this.prng.shuffle = shuf; }
    };
  }

  events = [];
  control = null;
  initPacket = useHooks ? {initial_tie: initialTie} : null;

  // Hook getActionSpeed during init only if we need exact equal speed across different species (e.g., Nosepass vs Magneton)
  if (equalizeSpeed !== null) {
    const origStart = battle.start.bind(battle);
    battle.start = function() {
      for (const s of this.sides) s.pokemon[0].storedStats.spe = equalizeSpeed;
      return origStart();
    };
  }

  battle.setPlayer('p1', {name: 'one', team: [t1, ...filler()]});
  battle.setPlayer('p2', {name: 'two', team: [t2, ...filler()]});
  if (equalizeSpeed !== null) {
    battle.p1.active[0].storedStats.spe = equalizeSpeed;
    battle.p2.active[0].storedStats.spe = equalizeSpeed;
  }
  initHandlerTieCount = handlerTieCount;
  const afterInit = snapshot(battle);
  const initEvents = events.slice();
  initPacket = null;

  let afterT1 = null, t1Events = [], turn1Error = null;
  if (!initOnly) {
    // Turn 1 continuation (both Splash) to next boundary
    events = [];
    control = useHooks ? makeTape(`f3-t1:${t1.species}:${t2.species}:${initialTie}`) : null;
    try {
      battle.makeChoices('move 1', 'move 1');
      afterT1 = snapshot(battle);
      t1Events = events.slice();
    } catch (err) {
      turn1Error = err;
    }
  }

  control = null;
  battle.destroy();
  return {afterInit, afterT1, initEvents, t1Events, initHandlerTieCount, handlerTieCount, turn1Error};
}

// 1. Positive cases: Nosepass/Nosepass (non-Steel), Magneton/Magneton (Steel), Nosepass/Magneton (mixed Steel/non-Steel),
//    and Porygon2(Trace) vs Magneton(Magnet Pull) (completed Trace copy at init!) — across BOTH initial_tie coins and BOTH forced handler orders!
const positiveCases = [
  {
    name: 'nosepass_mirror_nonsteel',
    t1: {species: 'Nosepass', gender: 'M', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    t2: {species: 'Nosepass', gender: 'M', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    expectTrapped: [false, false],
    equalizeSpeed: null,
  },
  {
    name: 'magneton_mirror_steel',
    t1: {species: 'Magneton', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    t2: {species: 'Magneton', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    expectTrapped: [true, true],
    equalizeSpeed: null,
  },
  {
    name: 'nosepass_vs_magneton_mixed_steel',
    t1: {species: 'Nosepass', gender: 'M', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    t2: {species: 'Magneton', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    expectTrapped: [false, true],
    equalizeSpeed: 140,
  },
  {
    name: 'porygon2_trace_vs_magneton_init',
    t1: {species: 'Porygon2', level: 80, nature: 'Hardy', ability: 'Trace', item: '', moves: ['splash']},
    t2: {species: 'Magneton', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    expectTrapped: [false, true],
    equalizeSpeed: 150,
  },
];

for (const pc of positiveCases) {
  for (const initTie of [0, 1]) {
    // Compare both forced handler orders without hooks
    const o0 = runInitBattle(pc.t1, pc.t2, initTie, {useHooks: false, forcedHandlerOrder: 0, equalizeSpeed: pc.equalizeSpeed});
    const o1 = runInitBattle(pc.t1, pc.t2, initTie, {useHooks: false, forcedHandlerOrder: 1, equalizeSpeed: pc.equalizeSpeed});
    assert.equal(o0.initHandlerTieCount, 4, `${pc.name} initTie=${initTie}: expected 4 init handler ties`);
    assert.equal(o1.initHandlerTieCount, 4);
    assert.equal(o0.handlerTieCount, 8, `${pc.name} initTie=${initTie}: expected 4 init + 4 turn1 handler ties`);
    assert.equal(o1.handlerTieCount, 8);
    assert.deepEqual(o0.afterInit, o1.afterInit, `${pc.name} initTie=${initTie} init differed across handler orders`);
    assert.deepEqual(o0.afterT1, o1.afterT1, `${pc.name} initTie=${initTie} turn1 differed across handler orders`);
    assert.equal(Boolean(o0.afterInit.sides[0].trapped), pc.expectTrapped[0], `${pc.name} p1 trapped mismatch`);
    assert.equal(Boolean(o0.afterInit.sides[1].trapped), pc.expectTrapped[1], `${pc.name} p2 trapped mismatch`);
    if (pc.name === 'porygon2_trace_vs_magneton_init') {
      assert.equal(o0.afterInit.sides[0].ability, 'magnetpull');
      assert.equal(o0.afterInit.sides[0].baseAbility, 'trace');
    }

    // With hooks installed: 4 authenticated INERT_MAGNET_PULL_TIE (phase:'initial'), 0 INITIAL_RANDOM, 0 UNRESOLVED, initial_tie coupled!
    const h = runInitBattle(pc.t1, pc.t2, initTie, {useHooks: true, equalizeSpeed: pc.equalizeSpeed});
    assert.equal(h.initEvents.filter(e => e.kind === 'INITIAL_RANDOM' || e.kind === 'UNRESOLVED').length, 0,
      `${pc.name} initTie=${initTie}: unexpected unresolved/raw init events: ${JSON.stringify(h.initEvents)}`);
    const mpInit = h.initEvents.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE');
    assert.equal(mpInit.length, 4, `${pc.name} initTie=${initTie}: expected 4 INERT_MAGNET_PULL_TIE init events, got ${mpInit.length}`);
    for (const ev of mpInit) {
      assert.equal(ev.phase, 'initial');
      assert.equal(ev.nonce, undefined);
      assert.ok(ev.event === 'TrapPokemon' || ev.event === 'MaybeTrapPokemon');
      assert.equal(ev.holders.length, 2);
      assert.deepEqual(ev.holders.map(x => x.side), [0, 1]);
      assert.deepEqual(ev.holders.map(x => x.ability), ['magnetpull', 'magnetpull']);
    }
    // Lead switch-in ordering remains independently coupled
    const coupledInit = h.initEvents.filter(e => e.kind === 'COUPLED_INITIAL' && e.role === 'initial_tie');
    assert.ok(coupledInit.length === 1 || coupledInit.length === 2, `${pc.name}: initial_tie must be coupled`);
    for (const ev of coupledInit) assert.equal(ev.raw, initTie);
    // Turn 1 also has 4 INERT_MAGNET_PULL_TIE with phase:'turn' and preserved turn nonce!
    const mpTurn = h.t1Events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE');
    assert.equal(mpTurn.length, 4);
    for (const ev of mpTurn) {
      assert.equal(ev.phase, 'turn');
      assert.equal(ev.nonce, `f3-t1:${pc.t1.species}:${pc.t2.species}:${initTie}`);
    }
  }
}

// 2. Mixed-ability negatives that ACTUALLY REACH a tied sort during initialization -> INITIAL_RANDOM!
//    Shadow Tag (Wobbuffet) vs Magnet Pull (Magneton), and Arena Trap (Dugtrio) vs Magnet Pull (Magneton) at equal speed.
const mixedNegatives = [
  ['shadowtag_vs_magnetpull', {species: 'Wobbuffet', gender: 'M', level: 80, nature: 'Hardy', ability: 'Shadow Tag', item: '', moves: ['splash']}],
  ['arenatrap_vs_magnetpull', {species: 'Dugtrio', gender: 'M', level: 80, nature: 'Hardy', ability: 'Arena Trap', item: '', moves: ['splash']}],
];
for (const [label, foeMon] of mixedNegatives) {
  const res = runInitBattle(
    foeMon,
    {species: 'Magneton', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    0,
    {useHooks: true, equalizeSpeed: 150},
  );
  // Must ACTUALLY hit a tied sort and emit INITIAL_RANDOM at init AND refuse TIE_ORDER on turn 1!
  assert.equal(res.initEvents.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE').length, 0, `${label}: must not emit INERT_MAGNET_PULL_TIE`);
  const rawInit = res.initEvents.filter(e => e.kind === 'INITIAL_RANDOM');
  assert.ok(rawInit.length >= 1, `${label}: mixed-ability negative must actually reach a tied sort and emit INITIAL_RANDOM (got ${JSON.stringify(res.initEvents)})`);
  assert.ok(res.turn1Error && res.turn1Error.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `${label}: turn 1 must also refuse TIE_ORDER, got ${res.turn1Error}`);
}

// 3. Synthetic guard negatives reaching a real tied sort inside runEvent('TrapPokemon', ...) during BOTH initial and turn phases
function setupSyntheticBattle() {
  const battle = new Battle({formatid: 'gen3customgame', seed: [7, 7, 7, 7]});
  const mk = () => [{species: 'Magneton', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']}];
  battle.setPlayer('p1', {name: 'one', team: mk()});
  battle.setPlayer('p2', {name: 'two', team: mk()});
  const p1 = battle.p1.active[0], p2 = battle.p2.active[0];
  p1.storedStats.spe = p2.storedStats.spe = 160;
  return {battle, p1, p2};
}

function makeHandlers(battle, p1, p2, eventId = 'TrapPokemon') {
  const ab = battle.dex.abilities.get('magnetpull');
  const cb = ab['onAny' + eventId];
  return [
    {effect: ab, callback: cb, state: p1.abilityState, effectHolder: p1, order: false, priority: 0, speed: 160, subOrder: 0, effectOrder: 0},
    {effect: ab, callback: cb, state: p2.abilityState, effectHolder: p2, order: false, priority: 0, speed: 160, subOrder: 0, effectOrder: 0},
  ];
}

const guardNegatives = [];
function runSyntheticNeg(name, mode, mutator) {
  const {battle, p1, p2} = setupSyntheticBattle();
  const handlers = makeHandlers(battle, p1, p2, 'TrapPokemon');
  let cleanup = null;
  // Stub findEventHandlers so battle.runEvent('TrapPokemon', p1) actually calls battle.speedSort(handlers) on our exact group!
  const origFind = battle.findEventHandlers.bind(battle);
  battle.findEventHandlers = (target, eid, ...rest) => (eid === 'TrapPokemon' ? handlers : origFind(target, eid, ...rest));
  try {
    cleanup = mutator(battle, p1, p2, handlers) || null;
    events = [];
    if (mode === 'initial') {
      control = null;
      initPacket = {initial_tie: 0};
      battle.runEvent('TrapPokemon', p1);
      assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE').length, 0, `${name}: must not emit INERT_MAGNET_PULL_TIE`);
      assert.ok(events.some(e => e.kind === 'INITIAL_RANDOM'), `${name}: must fall through to raw shuffle and emit INITIAL_RANDOM`);
    } else {
      initPacket = null;
      control = makeTape(`f3-neg:${name}`);
      let threw = null;
      try { battle.runEvent('TrapPokemon', p1); } catch (e) { threw = e; }
      assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `${name}: expected SPIKE_UNRESOLVED:TIE_ORDER, got ${threw}`);
      assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE').length, 0);
    }
    guardNegatives.push(`${name}:${mode}`);
  } finally {
    battle.findEventHandlers = origFind;
    if (cleanup) cleanup();
    control = null;
    initPacket = null;
    battle.destroy();
  }
}

// Baseline sanity: untouched synthetic handlers pass in initial phase with 1 INERT_MAGNET_PULL_TIE
{
  const {battle, p1, p2} = setupSyntheticBattle();
  const handlers = makeHandlers(battle, p1, p2, 'TrapPokemon');
  const origFind = battle.findEventHandlers.bind(battle);
  battle.findEventHandlers = (target, eid, ...rest) => (eid === 'TrapPokemon' ? handlers : origFind(target, eid, ...rest));
  events = [];
  control = null;
  initPacket = {initial_tie: 0};
  battle.runEvent('TrapPokemon', p1);
  assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE' && e.phase === 'initial').length, 1);
  assert.equal(events.filter(e => e.kind === 'INITIAL_RANDOM').length, 0);
  initPacket = null;
  battle.destroy();
}

for (const mode of ['initial', 'turn']) {
  // NEG-F3-1: stale / foreign abilityState
  runSyntheticNeg('stale_ability_state', mode, (b, p1, p2, hs) => {
    hs[0].state = {...p1.abilityState};
  });
  // NEG-F3-2: wrong effect (non-Ability effectType)
  runSyntheticNeg('wrong_effect_type', mode, (b, p1, p2, hs) => {
    hs[0].effect = {...hs[0].effect, effectType: 'Condition'};
  });
  // NEG-F3-3: holder's current ability is NOT magnetpull (even though species is Magneton!)
  runSyntheticNeg('wrong_current_ability', mode, (b, p1) => {
    p1.ability = 'sturdy';
  });
  // NEG-F3-4: SIMULTANEOUSLY mutated dex AND handler callback (defeats mutual authentication!)
  runSyntheticNeg('simultaneous_dex_and_handler_mutation', mode, (b, p1, p2, hs) => {
    const fakeCb = function() {};
    const origAb = b.dex.abilities.get('magnetpull');
    const fakeAb = Object.assign(Object.create(Object.getPrototypeOf(origAb)), origAb, {onAnyTrapPokemon: fakeCb});
    const origGet = b.dex.abilities.get.bind(b.dex.abilities);
    b.dex.abilities.get = id => (id === 'magnetpull' ? fakeAb : origGet(id));
    hs[0].effect = fakeAb;
    hs[0].callback = fakeCb;
    return () => { b.dex.abilities.get = origGet; };
  });
  // NEG-F3-5: non-finite handler speeds (NaN)
  runSyntheticNeg('nan_handler_speed', mode, (b, p1, p2, hs) => {
    hs[0].speed = Number.NaN;
    hs[1].speed = Number.NaN;
  });
  // NEG-F3-6: same-side holders
  runSyntheticNeg('same_side_holders', mode, (b, p1, p2, hs) => {
    hs[1].effectHolder = p1;
    hs[1].state = p1.abilityState;
  });
  // NEG-F3-7: three-handler group
  runSyntheticNeg('three_handler_group', mode, (b, p1, p2, hs) => {
    hs.push({...hs[0]});
  });
}

// NEG-F3-8: missing active init packet (initPacket === null with control === null) must NOT emit INERT_MAGNET_PULL_TIE
{
  const {battle, p1, p2} = setupSyntheticBattle();
  const handlers = makeHandlers(battle, p1, p2, 'TrapPokemon');
  const origFind = battle.findEventHandlers.bind(battle);
  battle.findEventHandlers = (target, eid, ...rest) => (eid === 'TrapPokemon' ? handlers : origFind(target, eid, ...rest));
  events = [];
  control = null;
  initPacket = null;
  battle.runEvent('TrapPokemon', p1);
  assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE').length, 0);
  guardNegatives.push('missing_init_packet');
  battle.destroy();
}

process.stdout.write(JSON.stringify({
  ok: true,
  positive_cases: positiveCases.length,
  mixed_negatives: mixedNegatives.length,
  guard_negatives: guardNegatives.length,
}) + '\n');
