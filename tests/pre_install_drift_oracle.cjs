'use strict';
/**
 * Pre-installation drift, post-installation accessor/symbol drift, and cross-pin splice negatives
 * for independent per-revision pinned originals in gpu_engine/chance_hooks.cjs.
 *
 * Each negative mutates Showdown BEFORE install() in a fresh child Node process (or mutates
 * accessors/symbols after install()) and verifies:
 *   1. install() does NOT throw globally;
 *   2. hooks.pinnedRevision() is null on pre-install drift / cross-pin splice;
 *   3. reaching F1, F3, or Wish ties refuses fail-closed (SPIKE_UNRESOLVED:TIE_ORDER or INITIAL_RANDOM).
 */
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const path = require('node:path');

const mode = process.argv[2];

if (mode === '--child') {
  const root = process.argv[3];
  const hooksPath = process.argv[4];
  const otherRoot = process.argv[5];
  const caseName = process.argv[6];

  const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
  const {BattleQueue} = require(path.join(root, 'dist/sim/battle-queue.js'));
  const {Side} = require(path.join(root, 'dist/sim/side.js'));
  const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
  const {Dex} = require(path.join(root, 'dist/sim/dex.js'));
  const pokemonPath = path.join(root, 'dist/sim/pokemon.js');
  const d3 = Dex.forFormat('gen3customgame');

  function spliceOther() {
    const {Battle: OB} = require(path.join(otherRoot, 'dist/sim/battle.js'));
    const {Dex: OD} = require(path.join(otherRoot, 'dist/sim/dex.js'));
    return {OB, od3: OD.forFormat('gen3customgame')};
  }

  // Apply pre-install mutation BEFORE calling install()!
  if (caseName === 'pre_queue_sort') {
    const orig = BattleQueue.prototype.sort;
    BattleQueue.prototype.sort = function driftQueueSort(...a) { return orig.apply(this, a); };
  } else if (caseName === 'pre_compare_priority') {
    const orig = Battle.prototype.comparePriority;
    Battle.prototype.comparePriority = function driftCmp(a, b) { return orig.call(this, a, b); };
  } else if (caseName === 'pre_speed_sort') {
    const orig = Battle.prototype.speedSort;
    Battle.prototype.speedSort = function driftSpeedSort(...a) { return orig.apply(this, a); };
  } else if (caseName === 'pre_run_event') {
    const orig = Battle.prototype.runEvent;
    Battle.prototype.runEvent = function driftRunEvent(...a) { return orig.apply(this, a); };
  } else if (caseName === 'pre_field_event') {
    const orig = Battle.prototype.fieldEvent;
    Battle.prototype.fieldEvent = function driftFieldEvent(...a) { return orig.apply(this, a); };
  } else if (caseName === 'pre_battle_heal') {
    const orig = Battle.prototype.heal;
    Battle.prototype.heal = function driftHeal(...a) { return orig.apply(this, a); };
  } else if (caseName === 'pre_remove_slot_condition') {
    const orig = Side.prototype.removeSlotCondition;
    Side.prototype.removeSlotCondition = function driftRemoveSlot(...a) { return orig.apply(this, a); };
  } else if (caseName === 'pre_pursuit_callback_spoof_tostring') {
    const mv = d3.moves.get('pursuit');
    const origText = Function.prototype.toString.call(mv.beforeTurnCallback);
    const fakeFn = function spoofedPursuit() {};
    // Attempt to spoof .toString() on the function instance — intrinsic Function.prototype.toString must defeat it!
    Object.defineProperty(fakeFn, 'toString', {value: () => origText, configurable: true});
    const fakeMv = Object.assign(Object.create(Object.getPrototypeOf(mv)), mv, {beforeTurnCallback: fakeFn});
    const origGet = d3.moves.get.bind(d3.moves);
    d3.moves.get = id => (id === 'pursuit' ? fakeMv : origGet(id));
  } else if (caseName === 'pre_focuspunch_condition') {
    const cond = d3.conditions.get('focuspunch');
    const fakeCond = Object.assign(Object.create(Object.getPrototypeOf(cond)), cond, {onCustomInjected() {}});
    const origGet = d3.conditions.get.bind(d3.conditions);
    d3.conditions.get = id => (id === 'focuspunch' ? fakeCond : origGet(id));
  } else if (caseName === 'pre_magnetpull_callback') {
    const ab = d3.abilities.get('magnetpull');
    const fakeAb = Object.assign(Object.create(Object.getPrototypeOf(ab)), ab, {
      onAnyTrapPokemon(pokemon) { return ab.onAnyTrapPokemon.call(this, pokemon); },
    });
    const origGet = d3.abilities.get.bind(d3.abilities);
    d3.abilities.get = id => (id === 'magnetpull' ? fakeAb : origGet(id));
  } else if (caseName === 'pre_wish_onEnd') {
    const wc = d3.conditions.get('wish');
    const fakeWc = Object.assign(Object.create(Object.getPrototypeOf(wc)), wc, {
      onEnd(target) { return wc.onEnd.call(this, target); },
    });
    const origGet = d3.conditions.get.bind(d3.conditions);
    d3.conditions.get = id => (id === 'wish' ? fakeWc : origGet(id));
  } else if (caseName === 'cross_pin_runEvent') {
    const {OB} = spliceOther();
    // Genuine differing compiled bytes between 24c80eef (4d79d4bc...) and f76228a1 (31073834...)
    assert.notEqual(
      Function.prototype.toString.call(Battle.prototype.runEvent),
      Function.prototype.toString.call(OB.prototype.runEvent),
      'cross_pin_runEvent must splice genuinely differing compiled bytes',
    );
    Battle.prototype.runEvent = OB.prototype.runEvent;
  } else if (caseName === 'cross_pin_pursuit_callback') {
    const {od3} = spliceOther();
    const mv = d3.moves.get('pursuit');
    const omv = od3.moves.get('pursuit');
    // Genuine differing compiled bytes between 24c80eef (a5a3b156...) and f76228a1 (0c7f4f29...)
    assert.notEqual(
      Function.prototype.toString.call(mv.beforeTurnCallback),
      Function.prototype.toString.call(omv.beforeTurnCallback),
      'cross_pin_pursuit_callback must splice genuinely differing compiled bytes',
    );
    const fakeMv = Object.assign(Object.create(Object.getPrototypeOf(mv)), mv, {
      beforeTurnCallback: omv.beforeTurnCallback,
    });
    const origGet = d3.moves.get.bind(d3.moves);
    d3.moves.get = id => (id === 'pursuit' ? fakeMv : origGet(id));
  } else if (caseName !== 'post_accessor_drift' && caseName !== 'post_symbol_drift') {
    throw new Error('unknown case: ' + caseName);
  }

  let control = null, initCtl = null, events = [];
  const {install, TAPE_V6} = require(hooksPath);
  const handle = install(Battle, PRNG, () => control, e => events.push(e), () => initCtl, pokemonPath);

  function tape(nonce) {
    return {
      schema: TAPE_V6, nonce,
      draws: [Array(12).fill(0), Array(12).fill(0)],
      secondary: [0, 0], sleep_talk: [0, 0],
      effect: [Array(5).fill(0), Array(5).fill(0)],
      phazing: [0, 0], entry_ties: [0, 0], resuming: false,
    };
  }

  if (caseName === 'post_accessor_drift' || caseName === 'post_symbol_drift') {
    assert.ok(handle.pinnedRevision() === '24c80eef' || handle.pinnedRevision() === 'f76228a1');
    const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
    const mk = () => [
      {species: 'Murkrow', gender: 'M', level: 80, nature: 'Hardy', ability: 'Insomnia', item: '', moves: ['pursuit', 'splash']},
      {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
    ];
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
    battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
    const origCond = d3.conditions.get('pursuit');
    const mutatedCond = Object.assign(Object.create(Object.getPrototypeOf(origCond)), origCond);
    if (caseName === 'post_accessor_drift') {
      const origDur = origCond.duration;
      Object.defineProperty(mutatedCond, 'duration', {get() { return origDur; }, enumerable: true, configurable: true});
    } else {
      mutatedCond[Symbol('drift')] = true;
    }
    const origGet = d3.conditions.get.bind(d3.conditions);
    d3.conditions.get = id => (id === 'pursuit' ? mutatedCond : origGet(id));
    events = [];
    control = tape('post-drift');
    let threw = null;
    try { battle.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
    assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `${caseName}: expected TIE_ORDER, got ${threw}`);
    assert.equal(events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0);
    d3.conditions.get = origGet;
    battle.destroy();
    process.stdout.write(JSON.stringify({caseName, ok: true, pinned: handle.pinnedRevision()}) + '\n');
    process.exit(0);
  }

  // Every pre-install drift & cross-pin splice MUST null the ENTIRE new-rule pin set!
  assert.equal(handle.pinnedRevision(), null, `${caseName}: expected pinnedRevision() === null, got ${handle.pinnedRevision()}`);

  // Prove F1 refuses:
  {
    const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
    const mk = () => [
      {species: 'Murkrow', gender: 'M', level: 80, nature: 'Hardy', ability: 'Insomnia', item: '', moves: ['pursuit', 'splash']},
      {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
    ];
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
    battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
    events = [];
    control = tape('drift-f1');
    let threw = null;
    try { battle.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
    assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `${caseName} F1: expected TIE_ORDER, got ${threw}`);
    assert.equal(events.filter(e => e.kind === 'INERT_BEFORE_TURN_TIE').length, 0);
    control = null;
    battle.destroy();
  }

  // Prove F3 (initial) refuses:
  {
    const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
    const mk = () => [
      {species: 'Nosepass', gender: 'M', level: 80, nature: 'Hardy', ability: 'Magnet Pull', item: '', moves: ['splash']},
      {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Natural Cure', item: '', moves: ['splash']},
    ];
    events = [];
    control = null;
    initCtl = {initial_tie: 0};
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
    initCtl = null;
    assert.equal(events.filter(e => e.kind === 'INERT_MAGNET_PULL_TIE').length, 0, `${caseName} F3: must not emit INERT_MAGNET_PULL_TIE`);
    assert.ok(events.filter(e => e.kind === 'INITIAL_RANDOM').length >= 1, `${caseName} F3: expected INITIAL_RANDOM`);
    battle.destroy();
  }

  // Prove Wish refuses:
  {
    const battle = new Battle({formatid: 'gen3customgame', seed: [3, 1, 4, 1]});
    const mk = () => [
      {species: 'Jirachi', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['wish', 'splash']},
      {species: 'Blissey', gender: 'F', level: 80, nature: 'Hardy', ability: 'Serene Grace', item: '', moves: ['splash']},
    ];
    battle.setPlayer('p1', {name: 'one', team: mk()});
    battle.setPlayer('p2', {name: 'two', team: mk()});
    battle.p1.active[0].storedStats.spe = battle.p2.active[0].storedStats.spe = 180;
    events = [];
    control = tape('drift-wish');
    let threw = null;
    try { battle.makeChoices('move 1', 'move 1'); } catch (e) { threw = e; }
    assert.ok(threw && threw.message === 'SPIKE_UNRESOLVED:TIE_ORDER', `${caseName} Wish: expected TIE_ORDER, got ${threw}`);
    assert.equal(events.filter(e => e.kind === 'INERT_WISH_TIE').length, 0);
    control = null;
    battle.destroy();
  }

  process.stdout.write(JSON.stringify({caseName, ok: true, pinned: null}) + '\n');
  process.exit(0);
}

// Parent driver: runs every case in its own fresh Node subprocess!
const root = process.argv[2];
const hooksPath = process.argv[3];
const otherRoot = process.argv[4];
if (!root || !hooksPath || !otherRoot) {
  throw new Error('usage: node pre_install_drift_oracle.cjs <root> <chance_hooks.cjs> <other-root>');
}

const CASES = [
  'pre_queue_sort',
  'pre_compare_priority',
  'pre_speed_sort',
  'pre_run_event',
  'pre_field_event',
  'pre_battle_heal',
  'pre_remove_slot_condition',
  'pre_pursuit_callback_spoof_tostring',
  'pre_focuspunch_condition',
  'pre_magnetpull_callback',
  'pre_wish_onEnd',
  'cross_pin_runEvent',
  'cross_pin_pursuit_callback',
  'post_accessor_drift',
  'post_symbol_drift',
];

const results = [];
for (const c of CASES) {
  const out = execFileSync(process.execPath, [__filename, '--child', root, hooksPath, otherRoot, c], {encoding: 'utf8'});
  const rec = JSON.parse(out.trim().splitlines ? out.trim() : out.trim().split('\n').pop());
  assert.equal(rec.ok, true, `case ${c} failed`);
  results.push(rec);
}
process.stdout.write(JSON.stringify({ok: true, cases: results.length, names: CASES}) + '\n');
