// Regenerates sleep_talk_pressure_showdown.json's measured content: Gen 3 Sleep Talk into a silent Pressure, measured on
// two Showdown checkouts (the champion's April f76228a1 and the engine's December 24c80eef).
// Usage: node tests/fixtures/sleep_talk_pressure/generate.cjs <April Showdown root> <December Showdown root> > out.json
// Compare: the output's "revisions" must equal the committed fixture's "revisions" as parsed JSON (its "source" is prose).
//
// gen3customgame, level 100, no items, zero EVs and 31 IVs, seed [i+1, 7i+3, 13i+5, 101+i] for battle i, 40 battles
// per case and checkout.
// owner:  p1 Snorlax (Sleep Talk, Body Slam, Swords Dance) vs p2 Dusclops (Pressure; Spore, Splash);
//         turn 1 Swords Dance / Spore, turn 2 Sleep Talk / Splash; request_pp is p1's request after turn 2.
// copied: p1 Dusclops (Pressure; Sleep Talk, Body Slam, Spore, Swords Dance) vs p2 Ditto (Transform);
//         turn 1 Swords Dance / Transform, turn 2 Spore / Swords Dance, turn 3 Swords Dance / Sleep Talk;
//         request_pp is p2's request after turn 3 (a copy starts at 5 PP).
// called: the move Sleep Talk called ('' if none). lines: p1's channel of the battle's log (p1's own |split| lines,
// every other side's public line), |t:| timestamps dropped. Each case keeps the first battle for every distinct called move, in move
// order; summary lists every battle's distinct (called move, Sleep Talk PP), sorted.
'use strict';
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const BATTLES = 40;
const set = (species, ability, moves) => ({name: species, species, item: '', ability, moves, nature: '', gender: '',
  level: 100, evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}});
const CASES = {
  owner: {p1: [set('Snorlax', 'Immunity', ['Sleep Talk', 'Body Slam', 'Swords Dance'])],
    p2: [set('Dusclops', 'Pressure', ['Spore', 'Splash'])],
    turns: [['move 3', 'move 1'], ['move 1', 'move 2']], side: 'p1'},
  copied: {p1: [set('Dusclops', 'Pressure', ['Sleep Talk', 'Body Slam', 'Spore', 'Swords Dance'])],
    p2: [set('Ditto', 'Limber', ['Transform'])],
    turns: [['move 4', 'move 1'], ['move 3', 'move 4'], ['move 4', 'move 1']], side: 'p2'},
};

function lines(log) {   // p1's channel: p1's own split lines, everyone else's public ones
  const out = [];
  for (let i = 0; i < log.length; i++) {
    if (log[i].startsWith('|split|')) {
      const line = log[i].slice(7) === 'p1' ? log[i + 1] : log[i + 2];
      if (line) out.push(line);
      i += 2; continue;
    }
    if (!log[i].startsWith('|t:|')) out.push(log[i]);
  }
  return out;
}

function measure(root) {
  const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
  const result = {};
  const summary = {};
  for (const [name, spec] of Object.entries(CASES)) {
    const kept = new Map(), pairs = new Map();
    for (let i = 0; i < BATTLES; i++) {
      const seed = [i + 1, 7 * i + 3, 13 * i + 5, 101 + i];
      const battle = new Battle({formatid: 'gen3customgame', seed});
      battle.setPlayer('p1', {name: 'A', team: spec.p1});
      battle.setPlayer('p2', {name: 'B', team: spec.p2});
      for (const [a, b] of spec.turns) { battle.choose('p1', a); battle.choose('p2', b); }
      const log = lines(battle.log);
      const call = log.map(l => l.split('|')).find(p => p[1] === 'move' && p.slice(5).some(x => /^\[from\] (move: )?Sleep Talk$/.test(x)));
      const called = call ? call[3] : '';
      const side = battle[spec.side];
      const slot = side.active[0].moveSlots.find(m => m.id === 'sleeptalk');
      const requestPp = {};
      for (const m of side.activeRequest.active[0].moves) requestPp[m.id] = m.pp;
      const entry = {seed, called, sleep_talk: {pp: slot.pp, maxpp: slot.maxpp}, request_pp: requestPp, lines: log};
      if (called && !kept.has(called)) kept.set(called, entry);
      pairs.set(JSON.stringify([called, slot.pp]), [called, slot.pp]);
    }
    result[name] = [...kept.keys()].sort().map(k => kept.get(k));
    summary[name] = [...pairs.keys()].sort().map(k => pairs.get(k));
  }
  result.summary = summary;
  return result;
}

const revisions = {};
for (const root of process.argv.slice(2, 4)) {
  const head = execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
  revisions[head] = measure(root);
}
process.stdout.write(JSON.stringify({revisions}) + '\n');
