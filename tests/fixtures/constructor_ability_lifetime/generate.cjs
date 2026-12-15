// Records seeded Gen 3 custom-game battles on one Showdown checkout for the constructor's
// Pursuit-intercept, encounter-scoped current-ability (Trace, Skill Swap, Role Play) and
// knocked-off received-item (Trick + consumption controls) tests.
//
// Usage: node tests/fixtures/constructor_ability_lifetime/generate.cjs <Showdown root>
// Output: deterministic JSON carrying root_head, recorded_by, and per-scenario full logs
// (with |split| blocks), p1/p2 channels, interleaved requests and simulator internal state.
'use strict';
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const root = process.argv[2];
if (!root) throw new Error('usage: node generate.cjs <Showdown root>');
const {Battle} = require(path.join(root, 'dist/sim/battle.js'));

// Fix the simulator's wall clock so |t:| lines (if any) are byte-reproducible.
Date.now = () => 0;

const mon = (species, ability, moves, extra = {}) => ({
  species,
  name: species,
  ability,
  moves,
  level: 100,
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
  nature: 'Serious',
  gender: 'M',
  item: '',
  ...extra,
});

const SCENARIOS = {
  // 1. Pursuit intercept of a surviving switching Pressure holder -> 2 PP charged.
  pursuit_pressure_survive: {
    p1: [mon('Tyranitar', 'Sand Stream', ['Pursuit', 'Crunch'])],
    p2: [mon('Dusclops', 'Pressure', ['Splash']), mon('Snorlax', 'Immunity', ['Splash'])],
    turns: [['move 1', 'switch 2']],
  },
  // 2. Pursuit intercept KOing a switching Pressure holder -> 2 PP charged.
  pursuit_pressure_ko: {
    p1: [mon('Tyranitar', 'Sand Stream', ['Pursuit', 'Crunch'])],
    p2: [mon('Dusclops', 'Pressure', ['Splash'], {level: 20}), mon('Snorlax', 'Immunity', ['Splash'])],
    turns: [['move 1', 'switch 2']],
  },
  // 3. Pursuit intercept of a non-Pressure switching holder (control) -> 1 PP charged.
  pursuit_non_pressure_control: {
    p1: [mon('Tyranitar', 'Sand Stream', ['Pursuit', 'Crunch'])],
    p2: [mon('Snorlax', 'Immunity', ['Splash']), mon('Chansey', 'Natural Cure', ['Splash'])],
    turns: [['move 1', 'switch 2']],
  },
  // 4. Trace holder copies Pressure and stays in; transformed peer uses copied slot -> 2 PP charged.
  trace_pressure_control: {
    p1: [mon('Porygon2', 'Trace', ['Quick Attack', 'Splash']), mon('Snorlax', 'Immunity', ['Quick Attack', 'Splash'])],
    p2: [mon('Dusclops', 'Pressure', ['Splash']), mon('Ditto', 'Limber', ['Transform'])],
    turns: [['move 2', 'switch 2'], ['move 2', 'move 1'], ['move 2', 'move 1']],
  },
  // 5. Trace holder copies Pressure, leaves, returns copying Immunity; transformed peer uses copied slot -> 1 PP charged.
  trace_departure_reentry: {
    p1: [mon('Porygon2', 'Trace', ['Quick Attack', 'Splash']), mon('Snorlax', 'Immunity', ['Quick Attack', 'Splash'])],
    p2: [mon('Dusclops', 'Pressure', ['Splash']), mon('Ditto', 'Limber', ['Transform'])],
    turns: [['switch 2', 'switch 2'], ['move 2', 'move 1'], ['switch 2', 'move 2'], ['move 2', 'move 1']],
  },
  // 6. Skill Swap trades Pressure from p1 Dusclops to p2 Alakazam:
  //    turn 2 p1 Water Gun vs Alakazam pays 2 PP; turn 5 transformed Ditto's copied Water Gun vs Dusclops pays 1 PP.
  skill_swap_pressure: {
    p1: [mon('Dusclops', 'Pressure', ['Water Gun', 'Splash'])],
    p2: [mon('Alakazam', 'Synchronize', ['Skill Swap', 'Splash']), mon('Ditto', 'Limber', ['Transform'])],
    turns: [['move 2', 'move 1'], ['move 1', 'move 2'], ['move 2', 'switch 2'], ['move 2', 'move 1'], ['move 2', 'move 1']],
  },
  // 7. Role Play copies Pressure onto p1 Mew; while Mew stays in, transformed Ditto pays 2 PP for copied Water Gun.
  role_play_pressure_control: {
    p1: [mon('Mew', 'Synchronize', ['Role Play', 'Water Gun', 'Splash']), mon('Snorlax', 'Immunity', ['Water Gun', 'Splash'])],
    p2: [mon('Dusclops', 'Pressure', ['Splash']), mon('Ditto', 'Limber', ['Transform'])],
    turns: [['move 1', 'move 1'], ['move 3', 'switch 2'], ['move 3', 'move 1'], ['move 3', 'move 2']],
  },
  // 8. Role Play copies Pressure onto p1 Mew, Mew leaves and returns (reverts to Synchronize); transformed Ditto pays 1 PP.
  role_play_departure_reentry: {
    p1: [mon('Mew', 'Synchronize', ['Role Play', 'Water Gun', 'Splash']), mon('Snorlax', 'Immunity', ['Water Gun', 'Splash'])],
    p2: [mon('Dusclops', 'Pressure', ['Splash']), mon('Ditto', 'Limber', ['Transform'])],
    turns: [['move 1', 'move 1'], ['switch 2', 'switch 2'], ['move 2', 'move 1'], ['switch 2', 'move 2'], ['move 3', 'move 1']],
  },
  // 9. Knock Off removes p2 Snorlax's Leftovers (turn 1: no receipt), then p1 switches to Alakazam and Tricks Choice Band onto it (turn 3: holding).
  knock_off_trick_holding: {
    p1: [mon('Sableye', 'Keen Eye', ['Knock Off', 'Splash']), mon('Alakazam', 'Synchronize', ['Trick', 'Splash'], {item: 'Choice Band'})],
    p2: [mon('Snorlax', 'Immunity', ['Splash'], {item: 'Leftovers'})],
    turns: [['move 1', 'move 1'], ['switch 2', 'move 1'], ['move 1', 'move 1']],
  },
  // 10. Knock Off removes p2 Snorlax's Leftovers (turn 1), Trick hands it Lum Berry (turn 2), Thunder Wave consumes it (turn 3).
  knock_off_trick_consumed: {
    p1: [mon('Sableye', 'Keen Eye', ['Knock Off', 'Trick', 'Thunder Wave'], {item: 'Lum Berry'})],
    p2: [mon('Snorlax', 'Immunity', ['Splash'], {item: 'Leftovers'})],
    turns: [['move 1', 'move 1'], ['move 2', 'move 1'], ['move 3', 'move 1']],
  },
};

function channel(log, side) {
  const out = [];
  for (let i = 0; i < log.length; i++) {
    if (log[i].startsWith('|split|')) {
      const line = log[i].slice(7) === side ? log[i + 1] : log[i + 2];
      if (line) out.push(line);
      i += 2;
      continue;
    }
    if (!log[i].startsWith('|t:|')) out.push(log[i]);
  }
  return out;
}

const internalSide = (battle, side) => battle[side].pokemon.map(p => ({
  species: p.species.name,
  ability: p.ability,
  baseAbility: p.baseAbility,
  item: p.item,
  itemKnockedOff: !!p.itemKnockedOff,
  transformed: !!p.transformed,
  fainted: !!p.fainted,
  moveSlots: p.moveSlots.map(m => ({id: m.id, pp: m.pp, maxpp: m.maxpp})),
  baseMoveSlots: p.baseMoveSlots.map(m => ({id: m.id, pp: m.pp, maxpp: m.maxpp})),
}));

const scenarios = {};
let idx = 0;
for (const [name, spec] of Object.entries(SCENARIOS)) {
  const seed = [idx + 1, 7 * idx + 3, 13 * idx + 5, 101 + idx];
  idx += 1;
  const battle = new Battle({formatid: 'gen3customgame', seed});
  battle.setPlayer('p1', {name: 'A', team: spec.p1});
  battle.setPlayer('p2', {name: 'B', team: spec.p2});
  const requests = {p1: [], p2: []};
  const record = () => {
    for (const side of ['p1', 'p2']) {
      const request = battle[side].activeRequest;
      if (request && !request.wait) {
        requests[side].push({
          at: battle.log.length,
          request: JSON.parse(JSON.stringify(request)),
          internal: {p1: internalSide(battle, 'p1'), p2: internalSide(battle, 'p2')},
        });
      }
    }
  };
  record();
  for (const [a, b] of spec.turns) {
    if (battle.ended) break;
    const ok = battle.choose('p1', a) && battle.choose('p2', b);
    if (!ok) throw new Error(`scenario ${name}: choice failed (${a}, ${b})`);
    record();
  }
  scenarios[name] = {
    seed,
    log: battle.log.filter(l => !l.startsWith('|t:|')),
    p1_lines: channel(battle.log, 'p1'),
    p2_lines: channel(battle.log, 'p2'),
    requests,
  };
  battle.destroy();
}

const head = execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
process.stdout.write(JSON.stringify({
  root_head: head,
  recorded_by: 'tests/fixtures/constructor_ability_lifetime/generate.cjs <root>',
  scenarios,
}) + '\n');
