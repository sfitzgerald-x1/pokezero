'use strict';
/**
 * Live WitnessCore + descriptor-derived installObservedMethod proof on 24c80eef (and f76228a1).
 *
 * Note: gpu_engine/fresh200_witness_native.cjs targets the April pin f76228a1 (Battle.prototype.faintMessages
 * does not exist in 24c80eef; fresh200_source_preflight.cjs pins ORIGINAL_NATIVE to f76228a1). This oracle
 * installs real WitnessCore.installMethod passive observers over Battle.runEvent, Battle.speedSort,
 * BattleQueue.sort, and Side.prototype.removeSlotCondition through chance_hooks.cjs:install().installObservedMethod
 * and exercises F1 Pursuit, F3 initial + turn Magnet Pull, and Wish countdown + expiry ties end-to-end.
 */
const assert = require('node:assert/strict');
const path = require('node:path');

const root = process.argv[2];
const hooksPath = process.argv[3];
const corePath = process.argv[4];
if (!root || !hooksPath || !corePath) {
  throw new Error('usage: node fresh200_observer_live_dec_oracle.cjs <root> <chance_hooks.cjs> <fresh200_witness_core.cjs>');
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
assert.equal(handle.pinnedRevision(), '24c80eef', `expected 24c80eef pin admission, got ${handle.pinnedRevision()}`);

const auditRows = [];
const core = new WitnessCore({
  appendAudit: bytes => { auditRows.push(JSON.parse(bytes.toString('utf8'))); },
  sourceRegistryHash: '1'.repeat(64),
  observerMethodInstaller: handle.installObservedMethod,
});

// Bootstrap observer on Side.prototype.removeSlotCondition (mirrors fresh200_witness_native.cjs:170)
core.installMethod(Side.prototype, 'removeSlotCondition', {operation: 'Side.removeSlotCondition'});

let cmdSeq = 0;
let prevHash = '0'.repeat(64);
function runUnderCommand(battleId, phase, fn) {
  const token = core.begin({
    schema: 'pokezero.native_witness_control.v1',
    run: 'dec-live-observer',
    stream: 0,
    reset: 0,
    command: cmdSeq,
    phase,
    request: cmdSeq,
    nonce: `dec-live-observer/0/0/${cmdSeq}`,
    chance_nonce: null,
    previous_receipt_hash: prevHash,
  }, {battleId, phase});
  cmdSeq += 1;
  let threw = false;
  try {
    return fn();
  } catch (e) {
    threw = true;
    throw e;
  } finally {
    const rcpt = core.end(token, {originalThrew: threw});
    assert.ok(rcpt && !rcpt.poisoned, `witness receipt poisoned: ${JSON.stringify(rcpt)}`);
    const crypto = require('node:crypto');
    prevHash = crypto.createHash('sha256').update(JSON.stringify(rcpt) + '\n', 'utf8').digest('hex');
  }
}

function attachInstanceObservers(battle, {wrapSpeedSort = true} = {}) {
  // Note: pre-existing chance_hooks.cjs:440 inspects immediate caller() for December's
  // BattleActions.runSwitch; wrapSpeedSort=false isolates F3's initial runSwitch while
  // F1 and Wish prove live WitnessCore wrapping of Battle.speedSort on 24c80eef too.
  const battleMethods = wrapSpeedSort ? ['runEvent', 'speedSort'] : ['runEvent'];
  for (const name of battleMethods) {
    const d = Object.getOwnPropertyDescriptor(Battle.prototype, name);
    Object.defineProperty(battle, name, {value: d.value, writable: true, configurable: true});
    core.installMethod(battle, name, {operation: 'Battle.' + name});
  }
  const qd = Object.getOwnPropertyDescriptor(BattleQueue.prototype, 'sort');
  Object.defineProperty(battle.queue, 'sort', {value: qd.value, writable: true, configurable: true});
  core.installMethod(battle.queue, 'sort', {operation: 'BattleQueue.sort'});
}

function tape(nonce) {
  return {
    schema: TAPE_V6, nonce,
    draws: [Array(12).fill(0), Array(12).fill(0)],
    secondary: [0, 0], sleep_talk: [0, 0],
    effect: [Array(5).fill(0), Array(5).fill(0)],
    phazing: [0, 0], entry_ties: [0, 0], resuming: false,
  };
}

const outAudits = {};

// 1. F1 Pursuit before-turn tie under live WitnessCore observers
{
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  attachInstanceObservers(battle);
  const mk = () => [
    {species: 'Murkrow', gender: 'M', level: 80, nature: 'Hardy', ability: 'Insomnia', item: '', moves: ['pursuit', 'splash']},
    {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
  ];
  events = [];
  runUnderCommand('b-f1', 'start', () => {
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
  });
  battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
  events = [];
  control = tape('dec-obs-f1');
  runUnderCommand('b-f1', 'choices', () => { battle.makeChoices('move 1', 'move 1'); });
  control = null;
  outAudits.f1 = events.slice();
  assert.equal(events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 1);
  battle.destroy();
}

// 2. F3 Initial AND turn-phase Magnet Pull ties under live WitnessCore observers
{
  const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
  attachInstanceObservers(battle, {wrapSpeedSort: false});
  const mk = () => [
    {species: 'Nosepass', gender: 'M', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
    {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
  ];
  events = [];
  initCtl = {initial_tie: 0};
  runUnderCommand('b-f3', 'start', () => {
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
  });
  initCtl = null;
  outAudits.f3_init = events.slice();
  assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE' && e.phase === 'initial').length, 4);

  events = [];
  control = tape('dec-obs-f3-turn');
  runUnderCommand('b-f3', 'choices', () => { battle.makeChoices('move 1', 'move 1'); });
  control = null;
  outAudits.f3_turn = events.slice();
  assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE' && e.phase === 'turn').length, 4);
  battle.destroy();
}

// 3. Wish residual ties (countdown + expiry) under live WitnessCore observers
{
  const battle = new Battle({formatid: 'gen3customgame', seed: [3, 1, 4, 1]});
  attachInstanceObservers(battle);
  const mk = () => [
    {species: 'Jirachi', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['wish', 'splash']},
    {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
  ];
  runUnderCommand('b-wish', 'start', () => {
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
  });
  battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
  events = [];
  control = tape('dec-obs-wish-1');
  runUnderCommand('b-wish', 'choices', () => { battle.makeChoices('move 1', 'move 1'); });
  control = null;
  outAudits.wish1 = events.slice();
  assert.equal(events.filter(e => e.kind === 'INERT_WISH_TIE').length, 1);

  events = [];
  control = tape('dec-obs-wish-2');
  runUnderCommand('b-wish', 'choices', () => { battle.makeChoices('move 2', 'move 2'); });
  control = null;
  outAudits.wish2 = events.slice();
  assert.equal(events.filter(e => e.kind === 'INERT_WISH_TIE').length, 1);
  battle.destroy();
}

const ops = [...new Set(auditRows.filter(r => r.operation === 'CALL_ENTER').map(r => r.frame?.operation))].sort();
for (const req of ['BattleQueue.sort', 'Battle.runEvent', 'Battle.speedSort', 'Side.removeSlotCondition']) {
  assert.ok(ops.includes(req), `expected ${req} in WitnessCore CALL_ENTER ops, got ${JSON.stringify(ops)}`);
}
process.stdout.write(JSON.stringify({ok: true, pinned: handle.pinnedRevision(), ops, audits: outAudits}) + '\n');
