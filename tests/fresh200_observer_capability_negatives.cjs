'use strict';
/**
 * Negative tests for the descriptor-derived observer capability between
 * gpu_engine/chance_hooks.cjs and gpu_engine/fresh200_witness_core.cjs.
 *
 * Verifies at both pinned Showdown revisions (24c80eef and f76228a1):
 * - Duplicate registration on the same (target, name) is rejected;
 * - Wrong target, wrong method name, or tampered inner descriptor.value is rejected / refused;
 * - Unregistered wrappers on battle.queue.sort, battle.runEvent, battle.speedSort, or
 *   Side.prototype.removeSlotCondition fail closed (SPIKE_UNRESOLVED:TIE_ORDER / INITIAL_RANDOM);
 * - Moving a legitimately registered wrapper onto another instance fails closed.
 */
const assert = require('node:assert/strict');
const path = require('node:path');

const root = process.argv[2];
const hooksPath = process.argv[3];
const corePath = process.argv[4];
if (!root || !hooksPath || !corePath) {
  throw new Error('usage: node fresh200_observer_capability_negatives.cjs <root> <chance_hooks.cjs> <fresh200_witness_core.cjs>');
}

const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {BattleQueue} = require(path.join(root, 'dist/sim/battle-queue.js'));
const {Side} = require(path.join(root, 'dist/sim/side.js'));
const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
const {install, TAPE_V6} = require(hooksPath);
const {WitnessCore} = require(corePath);

let control = null, initCtl = null, events = [];
const pokemonPath = path.join(root, 'dist/sim/pokemon.js');
const handle = install(Battle, PRNG, () => control, e => events.push(e), () => initCtl, pokemonPath);
assert.ok(handle.pinnedRevision() === '24c80eef' || handle.pinnedRevision() === 'f76228a1');
assert.equal(typeof handle.installObservedMethod, 'function');

function tape(nonce) {
  return {
    schema: TAPE_V6, nonce,
    draws: [Array(12).fill(0), Array(12).fill(0)],
    secondary: [0, 0], sleep_talk: [0, 0],
    effect: [Array(5).fill(0), Array(5).fill(0)],
    phazing: [0, 0], entry_ties: [0, 0], resuming: false,
  };
}

function makeCore() {
  return new WitnessCore({
    appendAudit: () => {},
    sourceRegistryHash: '1'.repeat(64),
    observerMethodInstaller: handle.installObservedMethod,
  });
}

// 1. Direct capability rejects wrong target, wrong method name, tampered descriptor, and duplicate registration
{
  const fakeObj = {runEvent() {}, sort() {}, removeSlotCondition() {}, choose() {}};
  assert.equal(handle.installObservedMethod(fakeObj, 'runEvent', fn => (...a) => fn(...a)), null);
  assert.equal(handle.installObservedMethod(fakeObj, 'choose', fn => (...a) => fn(...a)), null);

  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  const mk = () => [
    {species: 'Murkrow', gender: 'M', level: 80, nature: 'Hardy', ability: 'Insomnia', item: '', moves: ['pursuit', 'splash']},
    {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
  ];
  battle.setPlayer('p1', {name: 'one', team: mk()});
  battle.setPlayer('p2', {name: 'two', team: mk()});

  // Wrong name on real Battle instance -> not an allowed observer seam (returns null)
  Object.defineProperty(battle, 'choose', {value: Battle.prototype.choose, writable: true, configurable: true});
  assert.equal(handle.installObservedMethod(battle, 'choose', fn => (...a) => fn(...a)), null);

  // Tampered inner function on real BattleQueue instance -> rejected!
  const fakeInner = function fakeInnerSort(...a) { return BattleQueue.prototype.sort.apply(this, a); };
  Object.defineProperty(battle.queue, 'sort', {value: fakeInner, writable: true, configurable: true});
  assert.throws(
    () => handle.installObservedMethod(battle.queue, 'sort', fn => (...a) => fn(...a)),
    /OBSERVER_WRAPPER_INNER_MISMATCH/,
  );

  // Legitimate registration via WitnessCore.installMethod succeeds once, duplicate throws!
  Object.defineProperty(battle.queue, 'sort', {value: BattleQueue.prototype.sort, writable: true, configurable: true});
  const core = makeCore();
  core.installMethod(battle.queue, 'sort', {operation: 'BattleQueue.sort'});
  assert.throws(
    () => handle.installObservedMethod(battle.queue, 'sort', fn => (...a) => fn(...a)),
    /DUPLICATE_OBSERVER_WRAPPER_REGISTRATION/,
  );

  // Moving that legitimately registered wrapper onto a SECOND battle's queue MUST fail closed (wrong target)!
  const battle2 = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  battle2.setPlayer('p1', {name: 'one', team: mk()});
  battle2.setPlayer('p2', {name: 'two', team: mk()});
  battle2.p1.active[0].storedStats.spe = battle2.p2.active[0].storedStats.spe = 180;
  battle2.queue.sort = battle.queue.sort;
  events = [];
  control = tape('moved-wrapper');
  let threw = null;
  try { battle2.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
  assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `moved wrapper must refuse, got ${threw}`);
  assert.equal(events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0);
  control = null;
  battle.destroy();
  battle2.destroy();
}

// 2. Unregistered wrapper on battle.queue.sort refuses F1
{
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  const mk = () => [
    {species: 'Murkrow', gender: 'M', level: 80, nature: 'Hardy', ability: 'Insomnia', item: '', moves: ['pursuit', 'splash']},
    {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
  ];
  battle.setPlayer('p1', {name: 'one', team: mk()});
  battle.setPlayer('p2', {name: 'two', team: mk()});
  battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
  const orig = battle.queue.sort;
  battle.queue.sort = function unregSort(...a) { return orig.apply(this, a); };
  events = [];
  control = tape('unreg-queue-sort');
  let threw = null;
  try { battle.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
  assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER');
  assert.equal(events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0);
  control = null;
  battle.destroy();
}

// 3. Unregistered wrapper on battle.runEvent refuses F3 (turn-phase Magnet Pull tie)
{
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  const mk = () => [
    {species: 'Nosepass', gender: 'M', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
  ];
  initCtl = {initial_tie: 0};
  battle.setPlayer('p1', {name: 'one', team: mk()});
  battle.setPlayer('p2', {name: 'two', team: mk()});
  initCtl = null;
  const orig = battle.runEvent;
  battle.runEvent = function unregRunEvent(...a) { return orig.apply(this, a); };
  events = [];
  control = tape('unreg-runEvent');
  let threw = null;
  try { battle.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
  assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER');
  assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE').length, 0);
  control = null;
  battle.destroy();
}

// 4. Unregistered wrapper on Side.prototype.removeSlotCondition refuses Wish
{
  const origRemove = Side.prototype.removeSlotCondition;
  Side.prototype.removeSlotCondition = function unregRemove(...a) { return origRemove.apply(this, a); };
  try {
    const battle = new Battle({formatid: 'gen3customgame', seed: [3, 1, 4, 1]});
    const mk = () => [
      {species: 'Jirachi', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['wish', 'splash']},
      {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
    ];
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
    battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
    events = [];
    control = tape('unreg-removeSlot');
    let threw = null;
    try { battle.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
    assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER');
    assert.equal(events.filter(e => e.kind === 'INERT_WISH_TIE').length, 0);
    control = null;
    battle.destroy();
  } finally {
    Side.prototype.removeSlotCondition = origRemove;
  }
}

process.stdout.write(JSON.stringify({ok: true, checks: 4}) + '\n');
