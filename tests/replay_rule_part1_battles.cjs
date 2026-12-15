// Plays short Gen 3 custom-game battles on one Showdown checkout and prints each side's channel and requests.
// The full log keeps |split| blocks; the reader takes each side's channel from it.
// Usage: node replay_rule_part1_battles.cjs <showdown root> <scenario> <count> [seeded]
// Scenarios: sleep_talk_pressure, encore_target_acted, encore_target_queued, retransform_switch, retransform_faint.
// Every battle uses a fresh default seed, or with `seeded` the seed [n+1, 7n+3, 13n+5, 101+n] for battle n, and the simulator's
// clock fixed at 0, which makes the output (and the part1_retransform fixtures it records) byte-reproducible: `seeded`
// also writes the fixture's root_head and recorded_by. Each recorded request also carries the simulator's own state of p1's team
// (`internal`: each member's move slots and base move slots), for checks no request can show.
'use strict';
const path = require('node:path');
const {Battle} = require(path.join(process.argv[2], 'dist/sim/battle.js'));
const scenario = process.argv[3];
const count = Number(process.argv[4]);
const seeded = process.argv[5] === 'seeded';
// A seeded recording also fixes the simulator's wall clock (its |t:| lines) at 0, so two runs are byte-identical.
if (seeded) Date.now = () => 0;

const mon = (species, ability, moves) => ({species, name: species, ability, moves, level: 100, evs: {}, gender: 'M',
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}, nature: 'Serious', item: ''});

const SCENARIOS = {
  // p1 Snorlax is put to sleep, uses Sleep Talk into Dusclops's Pressure, and is dragged out by Roar before its next
  // request; it comes back on turn 3, and its turn-4 request shows Sleep Talk's PP.
  sleep_talk_pressure: {
    p1: [mon('Snorlax', 'Thick Fat', ['Sleep Talk', 'Body Slam', 'Rest']), mon('Chansey', 'Natural Cure', ['Splash']),
      mon('Blissey', 'Natural Cure', ['Splash']), mon('Wobbuffet', 'Shadow Tag', ['Splash']),
      mon('Lapras', 'Water Absorb', ['Splash']), mon('Lanturn', 'Volt Absorb', ['Splash'])],
    p2: [mon('Dusclops', 'Pressure', ['Spore', 'Roar', 'Splash'])],
    turns: [['move 2', 'move 1'], ['move 1', 'move 2'], ['switch Snorlax', 'move 3']],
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
  // p1 Ditto Transforms into p2's untransformed Ditto (Splash, Transform), then uses the COPIED Transform on it again,
  // uses a copied Splash, switches out and back in: its request on return shows its real Transform PP.
  retransform_switch: {
    p1: [mon('Ditto', 'Limber', ['Transform']), mon('Chansey', 'Natural Cure', ['Splash']),
      mon('Blissey', 'Natural Cure', ['Splash']), mon('Wobbuffet', 'Shadow Tag', ['Splash']),
      mon('Lapras', 'Water Absorb', ['Splash']), mon('Lanturn', 'Volt Absorb', ['Splash'])],
    p2: [mon('Ditto', 'Limber', ['Splash', 'Transform'])],
    turns: [['move 1', 'move 1'], ['move 2', 'move 1'], ['move 1', 'move 1'], ['switch 2', 'move 1'], ['switch 2', 'move 1']],
  },
  // As above to the copied Splash, then p2 brings in Snorlax, whose Explosion makes the transformed Ditto faint.
  retransform_faint: {
    p1: [mon('Ditto', 'Limber', ['Transform']), mon('Chansey', 'Natural Cure', ['Splash']),
      mon('Blissey', 'Natural Cure', ['Splash']), mon('Wobbuffet', 'Shadow Tag', ['Splash']),
      mon('Lapras', 'Water Absorb', ['Splash']), mon('Lanturn', 'Volt Absorb', ['Splash'])],
    p2: [mon('Ditto', 'Limber', ['Splash', 'Transform']), mon('Snorlax', 'Thick Fat', ['Explosion'])],
    turns: [['move 1', 'move 1'], ['move 2', 'move 1'], ['move 1', 'switch 2'], ['move 1', 'move 1']],
  },
};

const internal = battle => battle.p1.pokemon.map(p => ({species: p.species.name, transformed: !!p.transformed, fainted: !!p.fainted,
  moveSlots: p.moveSlots.map(m => ({id: m.id, pp: m.pp, maxpp: m.maxpp})),
  baseMoveSlots: p.baseMoveSlots.map(m => ({id: m.id, pp: m.pp, maxpp: m.maxpp}))}));

const spec = SCENARIOS[scenario];
if (!spec || !(count > 0)) throw new Error(`unknown scenario ${scenario} or count ${process.argv[4]}`);
const battles = [];
for (let n = 0; n < count; n++) {
  const battle = new Battle(seeded ? {formatid: 'gen3customgame', seed: [n + 1, 7 * n + 3, 13 * n + 5, 101 + n]}
    : {formatid: 'gen3customgame'});
  battle.setPlayer('p1', {name: 'A', team: spec.p1});
  battle.setPlayer('p2', {name: 'B', team: spec.p2});
  const requests = {p1: [], p2: []};
  // Each request is recorded with the log position it follows, so a reader can interleave it with the lines.
  const record = () => {
    for (const side of ['p1', 'p2']) {
      const request = battle[side].activeRequest;
      if (request && !request.wait) requests[side].push({at: battle.log.length, request: JSON.parse(JSON.stringify(request)),
        internal: side === 'p1' ? internal(battle) : undefined});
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
if (seeded) {
  const head = require('node:child_process').execFileSync('git', ['-C', process.argv[2], 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
  process.stdout.write(JSON.stringify({scenario, root_head: head,
    recorded_by: `tests/replay_rule_part1_battles.cjs <root> ${scenario} ${count} seeded (verified December checkout)`, battles}) + '\n');
} else {
  process.stdout.write(JSON.stringify({scenario, battles}));
}
