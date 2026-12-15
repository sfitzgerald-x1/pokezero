'use strict';
/**
 * F1 v2 unit & direct-simulator oracle for beforeTurnMove ties involving Pursuit.
 * Runs against whichever pinned Showdown checkout is passed as process.argv[2]
 * (both December 24c80eef and April f76228a1).
 */
const assert = require('node:assert/strict');
const path = require('node:path');

const root = process.argv[2];
const hooksPath = process.argv[3];
if (!root || !hooksPath) {
  throw new Error('usage: node before_turn_pursuit_tie_oracle.cjs <showdown-root> <chance_hooks.cjs>');
}

const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
const {Dex} = require(path.join(root, 'dist/sim/dex.js'));
const {BattleQueue} = require(path.join(root, 'dist/sim/battle-queue.js'));
const {install, TAPE_V3, TAPE_V6} = require(hooksPath);

let control = null;
let events = [];
const pokemonPath = path.join(root, 'dist/sim/pokemon.js');
const hooksHandle = install(Battle, PRNG, () => control, e => events.push(e), () => null, pokemonPath);
assert.ok(hooksHandle.pinnedRevision() === '24c80eef' || hooksHandle.pinnedRevision() === 'f76228a1', `explicit pin admission required, got ${hooksHandle.pinnedRevision()}`);

const CLOSED_MOVES = ['pursuit', 'focuspunch', 'counter', 'mirrorcoat'];

function makeTape(nonce, overrides = {}) {
  const t = {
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
  Object.assign(t, overrides);
  return t;
}

function cleanLog(log) {
  return log.filter(l => !l.startsWith('|t:|') && !l.startsWith('|debug|'));
}

function debugBeforeTurn(log) {
  return log.filter(l => l.startsWith('|debug|before turn callback:'));
}

function snapshotBattle(battle) {
  const sides = battle.sides.map(side => ({
    active: side.active[0].species.id,
    hp: side.active[0].hp,
    maxhp: side.active[0].maxhp,
    status: side.active[0].status,
    boosts: {...side.active[0].boosts},
    pp: side.active[0].moveSlots.map(s => [s.id, s.pp, s.maxpp]),
    volatiles: Object.keys(side.active[0].volatiles)
      .filter(k => CLOSED_MOVES.includes(k))
      .sort(),
    request: side.activeRequest ? {
      wait: Boolean(side.activeRequest.wait),
      forceSwitch: side.activeRequest.forceSwitch || null,
      moves: side.activeRequest.active?.[0]?.moves?.map(m => [m.id, m.pp, Boolean(m.disabled)]) || null,
    } : null,
  }));
  return {turn: battle.turn, ended: battle.ended, log: cleanLog(battle.log), debugOrder: debugBeforeTurn(battle.log), sides};
}

/**
 * Run a two-turn battle forcing the exact beforeTurnMove preparation order (0 or 1)
 * on turn 1 while holding draws[0][0] (attack order) and all other draws fixed,
 * then execute turn 2 continuation ('move 2' = Splash on both sides) so any
 * lingering volatile expiry or next-decision effect is exposed.
 */
function runPairForcedPrepOrder(m1, m2, prepOrder, attackFirst, {useHooks = true} = {}) {
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  const mkTeam = mv => [
    {species: 'Sudowoodo', level: 80, nature: 'Hardy', ability: 'Rock Head', item: '', moves: [mv, 'splash']},
    {species: 'Blissey', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
  ];
  battle.setPlayer('p1', {name: 'one', team: mkTeam(m1)});
  battle.setPlayer('p2', {name: 'two', team: mkTeam(m2)});
  const p1 = battle.p1.active[0], p2 = battle.p2.active[0];
  for (const mon of [p1, p2]) {
    mon.baseMaxhp = mon.maxhp = mon.hp = 1000;
    mon.storedStats.spe = 120;
  }

  let savedSpeedSort = null;
  if (!useHooks) {
    // Force exact preparation order without the hooks, keeping attack order fixed by attackFirst.
    savedSpeedSort = battle.speedSort;
    battle.speedSort = function(list, comparator) {
      const shuf = this.prng.shuffle;
      this.prng.shuffle = (items, start = 0, end = items.length) => {
        if (end - start < 2) return;
        const grp = items.slice(start, end);
        if (grp.length === 2 && grp.every(x => x.choice === 'beforeTurnMove')) {
          grp.sort((a, b) => (a.pokemon.side.n === prepOrder ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        if (grp.length === 2 && grp.every(x => x.choice === 'move')) {
          grp.sort((a, b) => (a.pokemon.side.n === attackFirst ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        return shuf.call(battle.prng, items, start, end);
      };
      try {
        return savedSpeedSort.call(this, list, comparator);
      } finally {
        this.prng.shuffle = shuf;
      }
    };
  }

  events = [];
  control = useHooks ? makeTape(`pair:${m1}:${m2}:${prepOrder}:${attackFirst}`) : null;
  if (control) {
    control.draws[0][0] = attackFirst;
    control.draws[0][11] = prepOrder;
  }
  battle.makeChoices('move 1', 'move 1');
  const afterTurn1 = snapshotBattle(battle);
  const turn1Events = events.slice();

  events = [];
  control = useHooks ? makeTape(`pair-cont:${m1}:${m2}:${prepOrder}:${attackFirst}`) : null;
  battle.makeChoices('move 2', 'move 2');
  const afterTurn2 = snapshotBattle(battle);
  const turn2Events = events.slice();

  control = null;
  battle.destroy();
  return {afterTurn1, afterTurn2, turn1Events, turn2Events};
}

// 1. All 10 unordered pairs x both preparation orders (commutativity proof + hook audit)
const pairs = [];
for (let i = 0; i < CLOSED_MOVES.length; i++) {
  for (let j = i; j < CLOSED_MOVES.length; j++) {
    pairs.push([CLOSED_MOVES[i], CLOSED_MOVES[j]]);
  }
}
assert.equal(pairs.length, 10);

const pairSummary = [];
for (const [m1, m2] of pairs) {
  const hasPursuit = m1 === 'pursuit' || m2 === 'pursuit';
  const bothFP = m1 === 'focuspunch' && m2 === 'focuspunch';

  // Direct simulator comparison of both forced preparation orders with attack order fixed (both directions for pursuit+pursuit)
  const attackOrders = (m1 === 'pursuit' && m2 === 'pursuit') ? [0, 1] : [0];
  for (const atk of attackOrders) {
    const o0 = runPairForcedPrepOrder(m1, m2, 0, atk, {useHooks: false});
    const o1 = runPairForcedPrepOrder(m1, m2, 1, atk, {useHooks: false});
    if (m1 !== m2) {
      assert.equal(o0.afterTurn1.debugOrder.length, 2);
      assert.deepEqual(o0.afterTurn1.debugOrder, [...o1.afterTurn1.debugOrder].reverse(), `${m1}+${m2} forced prep order must actually flip callbacks`);
    }
    const pub = s => ({turn: s.turn, ended: s.ended, log: s.log, sides: s.sides});
    if (bothFP) {
      // Focus Punch vs Focus Punch: public |-singleturn| line order differs, everything else identical
      assert.notDeepEqual(o0.afterTurn1.log, o1.afterTurn1.log, 'FP vs FP log order must differ');
      assert.deepEqual(o0.afterTurn1.sides, o1.afterTurn1.sides);
      assert.deepEqual(o0.afterTurn2.sides, o1.afterTurn2.sides);
    } else {
      assert.deepEqual(pub(o0.afterTurn1), pub(o1.afterTurn1), `${m1}+${m2} atk=${atk} turn1 differed across prep orders`);
      assert.deepEqual(pub(o0.afterTurn2), pub(o1.afterTurn2), `${m1}+${m2} atk=${atk} turn2 differed across prep orders`);
    }
    // Volatiles must all have expired before turn 2
    assert.deepEqual(o0.afterTurn1.sides[0].volatiles, []);
    assert.deepEqual(o0.afterTurn1.sides[1].volatiles, []);
  }

  // With chance_hooks.cjs installed:
  if (hasPursuit) {
    const h0 = runPairForcedPrepOrder(m1, m2, 0, 0, {useHooks: true});
    assert.equal(h0.turn1Events.filter(e => e.kind === 'UNRESOLVED').length, 0);
    const inert = h0.turn1Events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE');
    assert.equal(inert.length, 1, `${m1}+${m2} must emit exactly 1 INERT_BEFORE_TURN_TIE`);
    assert.deepEqual(inert[0].moves, [m1, m2]);
    assert.deepEqual(inert[0].sides, [0, 1]);
    assert.deepEqual(inert[0].speeds, [120, 120]);
    // Must NOT consume draws[0][11] / before_turn_move_tie
    assert.equal(h0.turn1Events.filter(e => e.role === 'before_turn_move_tie').length, 0);

    if (m1 === 'pursuit' && m2 === 'pursuit') {
      // draws[0][0] must independently control attack order in BOTH directions!
      const a0 = runPairForcedPrepOrder('pursuit', 'pursuit', 0, 0, {useHooks: true});
      const a1 = runPairForcedPrepOrder('pursuit', 'pursuit', 0, 1, {useHooks: true});
      const atk0 = a0.afterTurn1.log.filter(l => l.startsWith('|move|')).map(l => l.split('|')[2].slice(0, 2));
      const atk1 = a1.afterTurn1.log.filter(l => l.startsWith('|move|')).map(l => l.split('|')[2].slice(0, 2));
      assert.deepEqual(atk0, ['p1', 'p2'], 'draws[0][0]=0 must let p1 attack first');
      assert.deepEqual(atk1, ['p2', 'p1'], 'draws[0][0]=1 must let p2 attack first');
      assert.equal(a0.turn1Events.filter(e => e.kind === 'COUPLED' && e.role === 'move_tie' && e.raw === 0).length, 1);
      assert.equal(a1.turn1Events.filter(e => e.kind === 'COUPLED' && e.role === 'move_tie' && e.raw === 1).length, 1);
    }
  } else {
    // Non-Pursuit pairs: existing coupled rule byte-for-byte
    const h0 = runPairForcedPrepOrder(m1, m2, 0, 0, {useHooks: true});
    const h1 = runPairForcedPrepOrder(m1, m2, 1, 0, {useHooks: true});
    assert.equal(h0.turn1Events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0);
    assert.equal(h0.turn1Events.filter(e => e.kind === 'COUPLED' && e.role === 'before_turn_move_tie' && e.raw === 0).length, 1);
    assert.equal(h1.turn1Events.filter(e => e.kind === 'COUPLED' && e.role === 'before_turn_move_tie' && e.raw === 1).length, 1);
    if (bothFP) {
      const s0 = h0.afterTurn1.log.filter(l => l.includes('move: Focus Punch')).map(l => l.split('|')[2].slice(0, 2));
      const s1 = h1.afterTurn1.log.filter(l => l.includes('move: Focus Punch')).map(l => l.split('|')[2].slice(0, 2));
      assert.deepEqual(s0, ['p1', 'p2']);
      assert.deepEqual(s1, ['p2', 'p1']);
    }
  }
  pairSummary.push(`${m1}+${m2}:OK`);
}

// 2. Transform cases (Ditto->Murkrow Pursuit, Mew->Murkrow Pursuit, Ditto->FocusPunch, and transformed UNEQUAL-speed control!)
function runTransformCase(transformerSpecies, targetMove, attackFirst, {paralyzeTransformer = false, useHooks = true, prepOrder = 0} = {}) {
  const battle = new Battle({formatid: 'gen3customgame', seed: [5, 6, 7, 8]});
  const p1Team = [
    {species: 'Murkrow', level: 90, nature: 'Hardy', ability: 'Insomnia', item: '', moves: [targetMove, 'splash']},
    {species: 'Blissey', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
  ];
  const p2Team = [
    {species: transformerSpecies, level: 100, nature: 'Hardy', ability: transformerSpecies === 'Ditto' ? 'Limber' : 'Synchronize', item: paralyzeTransformer ? 'Macho Brace' : '', moves: ['transform', 'splash']},
    {species: 'Blissey', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
  ];
  battle.setPlayer('p1', {name: 'one', team: p1Team});
  battle.setPlayer('p2', {name: 'two', team: p2Team});
  battle.p1.active[0].baseMaxhp = battle.p1.active[0].maxhp = battle.p1.active[0].hp = 1000;
  battle.p2.active[0].baseMaxhp = battle.p2.active[0].maxhp = battle.p2.active[0].hp = 1000;

  // Turn 1: p1 Splash, p2 Transform into Murkrow
  events = [];
  control = useHooks ? makeTape(`xf-t1:${transformerSpecies}:${targetMove}:${paralyzeTransformer}`) : null;
  battle.makeChoices('move 2', 'move 1');
  assert.equal(battle.p2.active[0].transformed, true);

  if (!useHooks) {
    const origSort = battle.speedSort;
    battle.speedSort = function(list, comparator) {
      const shuf = this.prng.shuffle;
      this.prng.shuffle = (items, start = 0, end = items.length) => {
        if (end - start < 2) return;
        const grp = items.slice(start, end);
        if (grp.length === 2 && grp.every(x => x.choice === 'beforeTurnMove')) {
          grp.sort((a, b) => (a.pokemon.side.n === prepOrder ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        if (grp.length === 2 && grp.every(x => x.choice === 'move')) {
          grp.sort((a, b) => (a.pokemon.side.n === attackFirst ? -1 : 1));
          items.splice(start, 2, ...grp);
          return;
        }
        return shuf.call(battle.prng, items, start, end);
      };
      try { return origSort.call(this, list, comparator); } finally { this.prng.shuffle = shuf; }
    };
  }

  // Turn 2: both use targetMove (slot 1 on both after Transform!)
  events = [];
  control = useHooks ? makeTape(`xf-t2:${transformerSpecies}:${targetMove}:${attackFirst}:${paralyzeTransformer}`) : null;
  if (control) {
    control.draws[0][0] = attackFirst;
    control.draws[0][11] = prepOrder;
  }
  battle.makeChoices('move 1', 'move 1');
  const afterT2 = snapshotBattle(battle);
  const t2Events = events.slice();

  // Turn 3 continuation: both Splash
  events = [];
  control = useHooks ? makeTape(`xf-t3:${transformerSpecies}:${targetMove}:${attackFirst}:${paralyzeTransformer}`) : null;
  battle.makeChoices('move 2', 'move 2');
  const afterT3 = snapshotBattle(battle);

  control = null;
  battle.destroy();
  return {afterT2, afterT3, t2Events};
}

for (const xf of ['Ditto', 'Mew']) {
  for (const atk of [0, 1]) {
    const o0 = runTransformCase(xf, 'pursuit', atk, {useHooks: false, prepOrder: 0});
    const o1 = runTransformCase(xf, 'pursuit', atk, {useHooks: false, prepOrder: 1});
    const pub = s => ({turn: s.turn, ended: s.ended, log: s.log, sides: s.sides});
    assert.deepEqual(pub(o0.afterT2), pub(o1.afterT2), `${xf}->Murkrow Pursuit atk=${atk} turn2 differed`);
    assert.deepEqual(pub(o0.afterT3), pub(o1.afterT3), `${xf}->Murkrow Pursuit atk=${atk} turn3 differed`);
  }
  const h0 = runTransformCase(xf, 'pursuit', 0, {useHooks: true});
  const h1 = runTransformCase(xf, 'pursuit', 1, {useHooks: true});
  assert.equal(h0.t2Events.filter(e => e.kind === 'UNRESOLVED').length, 0);
  assert.equal(h0.t2Events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 1);
  assert.equal(h1.t2Events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 1);
  const atk0 = h0.afterT2.log.filter(l => l.startsWith('|move|') && l.includes('|Pursuit|')).map(l => l.split('|')[2].slice(0, 2));
  const atk1 = h1.afterT2.log.filter(l => l.startsWith('|move|') && l.includes('|Pursuit|')).map(l => l.split('|')[2].slice(0, 2));
  assert.deepEqual(atk0, ['p1', 'p2']);
  assert.deepEqual(atk1, ['p2', 'p1']);
}

// Ditto transformed into Focus Punch user (existing coupled rule regression)
{
  const fp0 = runTransformCase('Ditto', 'focuspunch', 0, {useHooks: true, prepOrder: 0});
  const fp1 = runTransformCase('Ditto', 'focuspunch', 0, {useHooks: true, prepOrder: 1});
  assert.equal(fp0.t2Events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0);
  assert.equal(fp0.t2Events.filter(e => e.role === 'before_turn_move_tie' && e.raw === 0).length, 1);
  assert.equal(fp1.t2Events.filter(e => e.role === 'before_turn_move_tie' && e.raw === 1).length, 1);
}

// Transformed UNEQUAL-effective-speed control (Macho Brace halves Ditto's effective speed even after Transform copies stats!)
{
  const un = runTransformCase('Ditto', 'pursuit', 1, {paralyzeTransformer: true, useHooks: true});
  assert.equal(un.t2Events.filter(e => e.kind === 'UNRESOLVED').length, 0);
  assert.equal(un.t2Events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0, 'unequal effective speed must not tie');
  assert.equal(un.t2Events.filter(e => e.role === 'move_tie').length, 0, 'unequal effective speed must not move-tie');
  const atk = un.afterT2.log.filter(l => l.startsWith('|move|') && l.includes('|Pursuit|')).map(l => l.split('|')[2].slice(0, 2));
  assert.deepEqual(atk, ['p1', 'p2'], 'faster non-Macho-Brace Murkrow must act before Macho-Brace Ditto even with draws[0][0]=1');
}

// 3. Comprehensive negative tests (all 16 guard classes must refuse UNRESOLVED with exact expected role)
function setupNegativeBattle() {
  const battle = new Battle({formatid: 'gen3customgame', seed: [9, 9, 9, 9]});
  const mk = () => [{species: 'Murkrow', level: 80, nature: 'Hardy', ability: 'Insomnia', item: '', moves: ['pursuit', 'focuspunch', 'counter', 'mirrorcoat']}];
  battle.setPlayer('p1', {name: 'one', team: mk()});
  battle.setPlayer('p2', {name: 'two', team: mk()});
  const p1 = battle.p1.active[0], p2 = battle.p2.active[0];
  p1.storedStats.spe = p2.storedStats.spe = 150;
  return {battle, p1, p2};
}

function buildValidQueue(battle, p1, p2, m1 = 'pursuit', m2 = 'pursuit') {
  const mv1 = battle.dex.getActiveMove(m1);
  const mv2 = battle.dex.getActiveMove(m2);
  battle.queue.list = [
    {choice: 'beforeTurnMove', order: 5, priority: 0, fractionalPriority: 0, speed: 150, pokemon: p1, side: p1.side, move: mv1, targetLoc: 1, originalTarget: p2},
    {choice: 'beforeTurnMove', order: 5, priority: 0, fractionalPriority: 0, speed: 150, pokemon: p2, side: p2.side, move: mv2, targetLoc: 1, originalTarget: p1},
    {choice: 'move', order: 200, priority: 0, fractionalPriority: 0, speed: 150, pokemon: p1, side: p1.side, move: mv1, targetLoc: 1, originalTarget: p2},
    {choice: 'move', order: 200, priority: 0, fractionalPriority: 0, speed: 150, pokemon: p2, side: p2.side, move: mv2, targetLoc: 1, originalTarget: p1},
  ];
}

function expectUnresolved(name, expectedRole, fn) {
  events = [];
  let threw = null;
  try {
    fn();
  } catch (err) {
    threw = err;
  } finally {
    control = null;
  }
  assert.ok(threw, `${name}: expected SPIKE_UNRESOLVED:${expectedRole}, did not throw`);
  assert.equal(threw.message, `SPIKE_UNRESOLVED:${expectedRole}`, `${name}: got ${threw.message}`);
  const unres = events.filter(e => e.kind === 'UNRESOLVED' && e.role === expectedRole);
  assert.equal(unres.length, 1, `${name}: missing UNRESOLVED audit for ${expectedRole}`);
}

const negativesPassed = [];
function runNeg(name, expectedRole, mutator, {tapeOverrides = {}, callMode = 'queueSort'} = {}) {
  const {battle, p1, p2} = setupNegativeBattle();
  buildValidQueue(battle, p1, p2);
  let cleanup = null;
  try {
    cleanup = mutator(battle, p1, p2) || null;
    expectUnresolved(name, expectedRole, () => {
      control = makeTape(`neg:${name}`, tapeOverrides);
      if (callMode === 'queueSort') {
        battle.queue.sort();
      } else if (callMode === 'directSpeedSort') {
        battle.speedSort(battle.queue.list);
      } else if (callMode === 'customComparator') {
        battle.speedSort(battle.queue.list, (a, b) => battle.comparePriority(a, b));
      } else if (callMode === 'doubleSortSameNonce') {
        battle.queue.sort();
        // Reset order and sort again under the EXACT same nonce
        buildValidQueue(battle, p1, p2);
        battle.queue.sort();
      }
    });
    negativesPassed.push(name);
  } finally {
    if (cleanup) cleanup();
    control = null;
    battle.destroy();
  }
}

// Baseline sanity: untouched valid queue succeeds with INERT_BEFORE_TURN_TIE
{
  const {battle, p1, p2} = setupNegativeBattle();
  buildValidQueue(battle, p1, p2);
  events = [];
  control = makeTape('neg:baseline_ok');
  battle.queue.sort();
  assert.equal(events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 1);
  control = null;
  battle.destroy();
}

// NEG-1: move outside closed set
runNeg('outside_closed_set', 'TIE_ORDER', (b, p1, p2) => {
  const tk = b.dex.getActiveMove('tackle');
  tk.beforeTurnCallback = () => {};
  b.queue.list[1].move = tk;
  b.queue.list[3].move = tk;
});
// NEG-2: three-action beforeTurnMove group
runNeg('three_action_group', 'TIE_ORDER', (b, p1, p2) => {
  b.queue.list.splice(2, 0, {...b.queue.list[0]});
});
// NEG-3: mixed beforeTurnMove + non-beforeTurnMove tied group
runNeg('mixed_choice_group', 'TIE_ORDER', (b) => {
  b.queue.list[1].choice = 'event';
});
// NEG-4: missing matching choice:'move' action
runNeg('missing_move_action', 'TIE_ORDER', (b) => {
  b.queue.list.pop();
});
// NEG-5: duplicate matching choice:'move' action
runNeg('duplicate_move_action', 'TIE_ORDER', (b) => {
  b.queue.list.push({...b.queue.list[2]});
});
// NEG-6: mismatched choice:'move' move id
runNeg('mismatched_move_action', 'TIE_ORDER', (b) => {
  b.queue.list[3].move = b.dex.getActiveMove('splash');
});
// NEG-7: invalid/non-opposing Pursuit target (self-target targetLoc -1)
runNeg('invalid_pursuit_target', 'TIE_ORDER', (b, p1) => {
  b.queue.list[0].targetLoc = -1;
  b.queue.list[0].originalTarget = p1;
  b.queue.list[2].targetLoc = -1;
  b.queue.list[2].originalTarget = p1;
});
// NEG-8: non-zero effective priority
runNeg('nonzero_priority', 'TIE_ORDER', (b) => {
  b.queue.list[0].priority = 1;
  b.queue.list[1].priority = 1;
});
// NEG-9a: unequal queued speeds (forced tie via NaN comparator would fail; test NaN and unequal via custom speed)
runNeg('nan_speed', 'TIE_ORDER', (b) => {
  b.queue.list[0].speed = Number.NaN;
  b.queue.list[1].speed = Number.NaN;
});
// NEG-9b: Infinity speed
runNeg('inf_speed', 'TIE_ORDER', (b) => {
  b.queue.list[0].speed = Number.POSITIVE_INFINITY;
  b.queue.list[1].speed = Number.POSITIVE_INFINITY;
});
// NEG-10: same-side group
runNeg('same_side_group', 'TIE_ORDER', (b, p1) => {
  b.queue.list[1].pokemon = p1;
  b.queue.list[1].side = p1.side;
});
// NEG-11a: direct speedSort bypassing BattleQueue.prototype.sort
runNeg('direct_speedsort_bypass', 'TIE_ORDER', () => {}, {callMode: 'directSpeedSort'});
// NEG-11b: custom comparator
runNeg('custom_comparator', 'TIE_ORDER', () => {}, {callMode: 'customComparator'});
// NEG-12a: injected callback on action move object
runNeg('injected_action_callback', 'TIE_ORDER', (b) => {
  b.queue.list[0].move.beforeTurnCallback = () => {};
});
// NEG-12b: mutated callback IN PLACE on mutable gen3Dex.moves.get('pursuit') (must fail against PINNED original!)
runNeg('mutated_dex_move_callback', 'TIE_ORDER', (b) => {
  const dexMove = Dex.mod('gen3').moves.get('pursuit');
  const origDesc = Object.getOwnPropertyDescriptor(dexMove, 'beforeTurnCallback');
  const fake = () => {};
  // If frozen, simulate a mutable clone on b.dex; if writable, mutate directly
  if (origDesc && origDesc.writable) {
    dexMove.beforeTurnCallback = fake;
    b.queue.list[0].move.beforeTurnCallback = fake;
    return () => { dexMove.beforeTurnCallback = origDesc.value; };
  }
  const fakeMove = Object.assign({}, dexMove, {beforeTurnCallback: fake});
  const origGet = b.dex.moves.get.bind(b.dex.moves);
  b.dex.moves.get = id => (id === 'pursuit' ? fakeMove : origGet(id));
  b.queue.list[0].move.beforeTurnCallback = fake;
  return () => { b.dex.moves.get = origGet; };
});
// NEG-13: injected condition handlers for ALL FOUR moves (pursuit, focuspunch, counter, mirrorcoat)
for (const cid of CLOSED_MOVES) {
  runNeg(`injected_condition_${cid}`, 'TIE_ORDER', (b, p1, p2) => {
    buildValidQueue(b, p1, p2, 'pursuit', cid);
    const cond = b.dex.conditions.get(cid);
    const fakeCond = Object.assign({}, cond, {onResidual: () => {}});
    const origGet = b.dex.conditions.get.bind(b.dex.conditions);
    b.dex.conditions.get = id => (id === cid ? fakeCond : origGet(id));
    return () => { b.dex.conditions.get = origGet; };
  });
}
// NEG-14: duplicate preparation attribution within one nonce
runNeg('duplicate_prep_same_nonce', 'REPEATED_ROLE', () => {}, {callMode: 'doubleSortSameNonce'});
// NEG-15: resumed negative (named refusal BEFORE_TURN_RESUMED)
runNeg('resumed_before_turn_tie', 'BEFORE_TURN_RESUMED', () => {}, {tapeOverrides: {resuming: true}});
// NEG-16: legacy tape lacking explicit resuming boolean (TAPE_V3)
runNeg('legacy_tape_v3_no_resuming', 'TIE_ORDER', () => {}, {
  tapeOverrides: {schema: TAPE_V3, effect: [Array(4).fill(0), Array(4).fill(0)], entry_ties: undefined, resuming: undefined},
});

process.stdout.write(JSON.stringify({
  ok: true,
  pairs: pairSummary.length,
  negatives: negativesPassed.length,
  negative_names: negativesPassed,
}) + '\n');
