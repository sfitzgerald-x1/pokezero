'use strict';
/**
 * Unit & direct-simulator proof for INERT_WISH_TIE pinned-original authentication
 * (wish condition, Side.prototype.removeSlotCondition, Battle.prototype.heal, dex, finite equal speeds).
 * Runs at both pinned Showdown revisions (December 24c80eef and April f76228a1).
 */
const assert = require('node:assert/strict');
const path = require('node:path');

const root = process.argv[2];
const hooksPath = process.argv[3];
if (!root || !hooksPath) {
  throw new Error('usage: node wish_tie_oracle.cjs <showdown-root> <chance_hooks.cjs>');
}

const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
const {Side} = require(path.join(root, 'dist/sim/side.js'));
const {install, TAPE_V6} = require(hooksPath);

let control = null;
let events = [];
const pokemonPath = path.join(root, 'dist/sim/pokemon.js');
const hooksHandle = install(Battle, PRNG, () => control, e => events.push(e), () => null, pokemonPath);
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

function makeWishBattle() {
  const battle = new Battle({formatid: 'gen3customgame', seed: [3, 1, 4, 1]});
  const mk = () => [
    {species: 'Jirachi', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['wish', 'splash']},
    {species: 'Blissey', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
  ];
  battle.setPlayer('p1', {name: 'one', team: mk()});
  battle.setPlayer('p2', {name: 'two', team: mk()});
  const p1 = battle.p1.active[0], p2 = battle.p2.active[0];
  for (const mon of [p1, p2]) {
    mon.baseMaxhp = mon.maxhp = 400;
    mon.hp = 150;
    mon.storedStats.spe = 180;
    mon.speed = 180;
  }
  return {battle, p1, p2};
}

function snapshotState(battle) {
  return {
    turn: battle.turn,
    ended: battle.ended,
    sides: battle.sides.map(s => ({
      species: s.active[0].species.id,
      hp: s.active[0].hp,
      maxhp: s.active[0].maxhp,
      fainted: s.active[0].fainted,
      wish: s.slotConditions[0].wish ? {duration: s.slotConditions[0].wish.duration} : null,
      pp: s.active[0].moveSlots.map(m => [m.id, m.pp]),
    })),
  };
}

// 1. Positive proof: both sides use Wish at equal Speed -> turn 1 (duration 2->1) AND turn 2 (expiry healing)
//    both emit INERT_WISH_TIE with zero UNRESOLVED, and forced opposite residual orders yield identical state/HP/continuation!
function runForcedWishOrders(order) {
  const {battle} = makeWishBattle();
  const origSort = battle.speedSort;
  let wishTies = 0;
  battle.speedSort = function(list, comparator) {
    const shuf = this.prng.shuffle;
    this.prng.shuffle = (items, start = 0, end = items.length) => {
      if (end - start < 2) return;
      const grp = items.slice(start, end);
      if (grp.length === 2 && grp.every(h => h?.effect?.id === 'wish')) {
        wishTies++;
        grp.sort((a, b) => (a.effectHolder.side.n === order ? -1 : 1));
        items.splice(start, 2, ...grp);
        return;
      }
      if (grp.length === 2 && grp.every(x => x?.choice === 'move')) {
        grp.sort((a, b) => a.pokemon.side.n - b.pokemon.side.n);
        items.splice(start, 2, ...grp);
        return;
      }
      return shuf.call(battle.prng, items, start, end);
    };
    try { return origSort.call(this, list, comparator); } finally { this.prng.shuffle = shuf; }
  };
  control = null;
  battle.makeChoices('move 1', 'move 1'); // Turn 1: both Wish (duration 2->1 tie)
  const s1 = snapshotState(battle);
  battle.makeChoices('move 2', 'move 2'); // Turn 2: both Splash -> Wish expires (duration 1->0 tie, both heal +200 -> 350/400)
  const s2 = snapshotState(battle);
  battle.makeChoices('move 2', 'move 2'); // Turn 3 continuation
  const s3 = snapshotState(battle);
  battle.destroy();
  return {wishTies, s1, s2, s3};
}

const w0 = runForcedWishOrders(0);
const w1 = runForcedWishOrders(1);
assert.equal(w0.wishTies, 2, 'expected 2 Wish residual ties (turn 1 countdown + turn 2 expiry)');
assert.equal(w1.wishTies, 2);
assert.deepEqual(w0.s1, w1.s1, 'Wish turn 1 state differed across residual orders');
assert.deepEqual(w0.s2, w1.s2, 'Wish turn 2 expiry state differed across residual orders');
assert.deepEqual(w0.s3, w1.s3, 'Wish turn 3 continuation differed across residual orders');
assert.equal(w0.s2.sides[0].hp, 350);
assert.equal(w0.s2.sides[1].hp, 350);
assert.equal(w0.s2.sides[0].wish, null);
assert.equal(w0.s2.sides[1].wish, null);

// With chance_hooks.cjs installed:
{
  const {battle} = makeWishBattle();
  events = [];
  control = makeTape('wish:t1');
  battle.makeChoices('move 1', 'move 1');
  const e1 = events.slice();
  assert.equal(e1.filter(e => e.kind === 'UNRESOLVED').length, 0);
  assert.equal(e1.filter(e => e.kind === 'INERT_WISH_TIE').length, 1);

  events = [];
  control = makeTape('wish:t2');
  battle.makeChoices('move 2', 'move 2');
  const e2 = events.slice();
  assert.equal(e2.filter(e => e.kind === 'UNRESOLVED').length, 0);
  assert.equal(e2.filter(e => e.kind === 'INERT_WISH_TIE').length, 1);
  assert.equal(battle.p1.active[0].hp, 350);
  assert.equal(battle.p2.active[0].hp, 350);
  control = null;
  battle.destroy();
}

// 2. Synthetic negatives reaching a real Residual speedSort tie -> MUST refuse SPIKE_UNRESOLVED:TIE_ORDER
function makeWishHandlers(battle, p1, p2) {
  // Install real slot conditions on both sides
  battle.p1.addSlotCondition(p1, 'wish', p1);
  battle.p2.addSlotCondition(p2, 'wish', p2);
  const cond = battle.dex.conditions.get('wish');
  return [
    {
      effect: cond, callback: undefined, state: battle.p1.slotConditions[0].wish,
      effectHolder: p1, order: 7, priority: 0, speed: 180, subOrder: 0, effectOrder: 0,
      end: battle.p1.removeSlotCondition, endCallArgs: [battle.p1, p1, 'wish'],
    },
    {
      effect: cond, callback: undefined, state: battle.p2.slotConditions[0].wish,
      effectHolder: p2, order: 7, priority: 0, speed: 180, subOrder: 0, effectOrder: 0,
      end: battle.p2.removeSlotCondition, endCallArgs: [battle.p2, p2, 'wish'],
    },
  ];
}

// Baseline synthetic sanity: passes cleanly with INERT_WISH_TIE
{
  const {battle, p1, p2} = makeWishBattle();
  const hs = makeWishHandlers(battle, p1, p2);
  const origFindBase = battle.findPokemonEventHandlers.bind(battle);
  battle.findPokemonEventHandlers = (act, cb, gk) => (cb === 'onResidual' ? [hs[act.side.n]] : origFindBase(act, cb, gk));
  events = [];
  control = makeTape('wish:baseline');
  battle.fieldEvent('Residual');
  assert.equal(events.filter(e => e.kind === 'INERT_WISH_TIE').length, 1);
  control = null;
  battle.destroy();
}

const negsPassed = [];
function runNeg(name, mutator) {
  const {battle, p1, p2} = makeWishBattle();
  const hs = makeWishHandlers(battle, p1, p2);
  const origFind = battle.findPokemonEventHandlers.bind(battle);
  battle.findPokemonEventHandlers = (act, cb, gk) => (cb === 'onResidual' ? [hs[act.side.n]] : origFind(act, cb, gk));
  let cleanup = null;
  try {
    cleanup = mutator(battle, p1, p2, hs) || null;
    events = [];
    control = makeTape(`wish-neg:${name}`);
    let threw = null;
    try { battle.fieldEvent('Residual'); } catch (e) { threw = e; }
    assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `${name}: expected TIE_ORDER, got ${threw}`);
    assert.equal(events.filter(e => e.kind === 'INERT_WISH_TIE').length, 0);
    negsPassed.push(name);
  } finally {
    battle.findPokemonEventHandlers = origFind;
    if (cleanup) cleanup();
    control = null;
    battle.destroy();
  }
}

// NEG-W1: simultaneously mutated dex wish.onEnd AND handler effect (pinned-original defeats mutual auth!)
runNeg('mutated_wish_onEnd', (b, p1, p2, hs) => {
  const origCond = b.dex.conditions.get('wish');
  const fakeCond = Object.assign(Object.create(Object.getPrototypeOf(origCond)), origCond, {onEnd() {}});
  const origGet = b.dex.conditions.get.bind(b.dex.conditions);
  b.dex.conditions.get = id => (id === 'wish' ? fakeCond : origGet(id));
  hs[0].effect = fakeCond;
  hs[1].effect = fakeCond;
  return () => { b.dex.conditions.get = origGet; };
});

// NEG-W2: mutated Side.prototype.removeSlotCondition (both side method AND h.end mutated together!)
runNeg('mutated_removeSlotCondition', (b, p1, p2, hs) => {
  const origFn = Side.prototype.removeSlotCondition;
  const fakeFn = function(...a) { return origFn.apply(this, a); };
  Side.prototype.removeSlotCondition = fakeFn;
  hs[0].end = fakeFn;
  hs[1].end = fakeFn;
  return () => { Side.prototype.removeSlotCondition = origFn; };
});

// NEG-W3: mutated Battle.prototype.heal
runNeg('mutated_battle_heal', (b) => {
  const origHeal = Battle.prototype.heal;
  Battle.prototype.heal = function(...a) { return origHeal.apply(this, a); };
  return () => { Battle.prototype.heal = origHeal; };
});

// NEG-W4: non-finite / invalid handler speeds (NaN ties in comparePriority and must be refused)
runNeg('nan_handler_speed', (b, p1, p2, hs) => {
  hs[0].speed = Number.NaN;
  hs[1].speed = Number.NaN;
});

// NEG-W5: wrong battle.dex (foreign dex instance)
runNeg('wrong_dex', (b) => {
  const origDex = b.dex;
  b.dex = Object.assign(Object.create(Object.getPrototypeOf(origDex)), origDex);
  return () => { b.dex = origDex; };
});

// NEG-W6: fainted recipient
runNeg('fainted_recipient', (b, p1) => {
  p1.fainted = true;
  p1.hp = 0;
});

process.stdout.write(JSON.stringify({ok: true, negatives: negsPassed.length, negative_names: negsPassed}) + '\n');
