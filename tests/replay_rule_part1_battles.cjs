// Plays short Gen 3 custom-game battles on one Showdown checkout and prints each side's channel and requests.
// The full log keeps |split| blocks; the reader takes each side's channel from it.
// Usage: node replay_rule_part1_battles.cjs <showdown root> <scenario> <count>
// Scenarios: sleep_talk_pressure, encore_target_acted, encore_target_queued. Every battle uses a fresh default seed.
'use strict';
const path = require('node:path');
const {Battle} = require(path.join(process.argv[2], 'dist/sim/battle.js'));
const scenario = process.argv[3];
const count = Number(process.argv[4]);

const mon = (species, ability, moves) => ({species, name: species, ability, moves, level: 100, evs: {}, gender: 'M',
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}, nature: 'Serious', item: ''});

const SCENARIOS = {
  // p1 Snorlax is put to sleep, uses Sleep Talk into Dusclops's Pressure, and is dragged out by Roar before its next
  // request; it comes back on turn 3, and its turn-4 request shows Sleep Talk's PP.
  sleep_talk_pressure: {
    p1: [mon('Snorlax', 'Thick Fat', ['Sleep Talk', 'Body Slam', 'Swords Dance']), mon('Chansey', 'Natural Cure', ['Splash']),
      mon('Blissey', 'Natural Cure', ['Splash']), mon('Wobbuffet', 'Shadow Tag', ['Splash']),
      mon('Lapras', 'Water Absorb', ['Splash']), mon('Lanturn', 'Volt Absorb', ['Splash'])],
    p2: [mon('Dusclops', 'Pressure', ['Spore', 'Roar', 'Splash'])],
    turns: [['move 3', 'move 1'], ['move 1', 'move 2'], ['switch 2', 'move 3']],
  },
  // The target (p2 Jolteon) moves first, then p1 Clefable's Encore starts: the target had already acted.
  encore_target_acted: {
    p1: [mon('Clefable', 'Magic Guard', ['Encore', 'Splash'])],
    p2: [mon('Jolteon', 'Volt Absorb', ['Splash'])],
    turns: [['move 1', 'move 1'], ...Array(11).fill(['move 2', 'move 1'])],
  },
  // p1 Jolteon's Encore comes before the target (p2 Clefable) moves: the target still has its move queued.
  encore_target_queued: {
    p1: [mon('Jolteon', 'Volt Absorb', ['Encore', 'Splash'])],
    p2: [mon('Clefable', 'Magic Guard', ['Splash'])],
    turns: [['move 2', 'move 1'], ['move 1', 'move 1'], ...Array(11).fill(['move 2', 'move 1'])],
  },
};

const spec = SCENARIOS[scenario];
if (!spec || !(count > 0)) throw new Error(`unknown scenario ${scenario} or count ${process.argv[4]}`);
const battles = [];
for (let n = 0; n < count; n++) {
  const battle = new Battle({formatid: 'gen3customgame'});
  battle.setPlayer('p1', {name: 'A', team: spec.p1});
  battle.setPlayer('p2', {name: 'B', team: spec.p2});
  const requests = {p1: [], p2: []};
  // Each request is recorded with the log position it follows, so a reader can interleave it with the lines.
  const record = () => {
    for (const side of ['p1', 'p2']) {
      const request = battle[side].activeRequest;
      if (request && !request.wait) requests[side].push({at: battle.log.length, request: JSON.parse(JSON.stringify(request))});
    }
  };
  record();
  for (const [a, b] of spec.turns) {
    if (battle.ended) break;
    const ok = battle.choose('p1', a) && battle.choose('p2', b);
    if (!ok) break;
    record();
  }
  battles.push({log: battle.log.slice(), requests});
  battle.destroy();
}
process.stdout.write(JSON.stringify({scenario, battles}));
