// Regenerates pursuit_pressure_showdown.json from the verified December Gen 3 Showdown checkout:
// Pursuit interception against a switching Pressure holder (KO at 1 HP and non-KO at full HP)
// plus non-Pressure near-miss controls (KO and non-KO).
//
// Usage: node tests/fixtures/pursuit_pressure/generate.cjs <December Showdown root> > out.json
// Two independent invocations against the same checkout are byte-identical.
'use strict';

const path = require('node:path');
const {execFileSync} = require('node:child_process');

const root = process.argv[2];
if (!root) {
  throw new Error('usage: node tests/fixtures/pursuit_pressure/generate.cjs <showdown root>');
}

// Fix wall clock so Showdown emits no non-deterministic timestamp state.
Date.now = () => 0;

const repoRoot = path.resolve(__dirname, '../../..');
const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const teamRows = require(path.join(repoRoot, 'gpu_engine/team_rows.cjs'));
const pool = teamRows.load(root);
const head = execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();

const TOOL = 'tests/fixtures/pursuit_pressure/generate.cjs';
const INVOCATION = 'node tests/fixtures/pursuit_pressure/generate.cjs <showdown-root>';

const mon = (species, ability, moves) => ({
  name: species,
  species,
  ability,
  moves,
  item: '',
  level: 100,
  gender: 'M',
  nature: 'Serious',
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
});

const bench = () => [
  mon('Swampert', 'Torrent', ['Splash']),
  mon('Starmie', 'Natural Cure', ['Splash']),
  mon('Metagross', 'Clear Body', ['Splash']),
  mon('Hariyama', 'Thick Fat', ['Splash']),
  mon('Blissey', 'Natural Cure', ['Splash']),
];

const SPECS = [
  {
    name: 'pressure_ko',
    role: 'witness',
    seed: [1, 3, 5, 101],
    lead_hp: 1,
    p1: [mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash']), ...bench()],
    p2: [mon('Suicune', 'Pressure', ['Splash']), ...bench()],
  },
  {
    name: 'pressure_non_ko',
    role: 'non_ko_witness',
    seed: [2, 10, 18, 102],
    lead_hp: null,
    p1: [mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash']), ...bench()],
    p2: [mon('Suicune', 'Pressure', ['Splash']), ...bench()],
  },
  {
    name: 'non_pressure_ko',
    role: 'near_miss_control',
    seed: [3, 17, 31, 103],
    lead_hp: 1,
    p1: [mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash']), ...bench()],
    p2: [mon('Snorlax', 'Immunity', ['Splash']), ...bench()],
  },
  {
    name: 'non_pressure_non_ko',
    role: 'near_miss_control',
    seed: [4, 24, 44, 104],
    lead_hp: null,
    p1: [mon('Houndoom', 'Flash Fire', ['Pursuit', 'Splash']), ...bench()],
    p2: [mon('Snorlax', 'Immunity', ['Splash']), ...bench()],
  },
];

function channel(log, side) {
  const out = [];
  for (let i = 0; i < log.length; i++) {
    const line = log[i];
    if (line.startsWith('|t:|')) continue;
    if (line.startsWith('|split|')) {
      const picked = line.slice(7) === side ? log[i + 1] : log[i + 2];
      if (picked) out.push(picked);
      i += 2;
      continue;
    }
    out.push(line);
  }
  return out;
}

const cases = {};
const seeds = {};

for (const spec of SPECS) {
  seeds[spec.name] = spec.seed;
  const battle = new Battle({formatid: 'gen3customgame', seed: spec.seed});
  battle.setPlayer('p1', {name: 'A', team: spec.p1.map(x => ({...x}))});
  battle.setPlayer('p2', {name: 'B', team: spec.p2.map(x => ({...x}))});
  const p1Lead = battle.p1.active[0];
  const p2Lead = battle.p2.active[0];
  if (spec.lead_hp !== null) p2Lead.hp = spec.lead_hp;
  const targetHpBefore = p2Lead.hp;
  const ppBefore = p1Lead.moveSlots[0].pp;

  battle.makeChoices('move 1', 'switch 2');

  const p1Req = battle.p1.activeRequest;
  const p1RequestPp = {};
  for (const m of p1Req.active[0].moves) p1RequestPp[m.id] = m.pp;
  const p1Slot = p1Lead.moveSlots[0];
  const p1Lines = channel(battle.log, 'p1');
  const p2Lines = channel(battle.log, 'p2');
  const rawLines = battle.log.filter(l => !l.startsWith('|t:|'));
  const p2HasPressureStart = p2Lines.some(l => l.startsWith('|-ability|p2a: ') && l.includes('|Pressure|'));
  const rows = [spec.p1, spec.p2].map(team => team.map(set => teamRows.memberRow(pool.dex, pool.id, set)));

  cases[spec.name] = {
    name: spec.name,
    role: spec.role,
    seed: spec.seed,
    provenance: {
      revision: head,
      root_head: head,
      tool: TOOL,
      invocation: INVOCATION,
      seed: spec.seed,
    },
    inputs: {
      teams: {p1: spec.p1, p2: spec.p2},
      lead_hp: spec.lead_hp,
      choices: ['move 1', 'switch 2'],
      actions: [0, 4],
      rows,
    },
    lines: {
      p1: p1Lines,
      p2: p2Lines,
      raw: rawLines,
    },
    outcome: {
      p1_request_pp: p1RequestPp,
      p1_move_slot: {id: p1Slot.id, pp: p1Slot.pp, maxpp: p1Slot.maxpp},
      p2_request_active: battle.p2.active[0].species.id,
      p2_channel_has_pressure_start: p2HasPressureStart,
      target_hp_before: targetHpBefore,
      target_hp_after: p2Lead.hp,
      target_fainted: !!p2Lead.fainted,
      pursuer_used_pp: ppBefore - p1Slot.pp,
    },
  };
  battle.destroy();
}

const payload = {
  schema: 'pokezero.pursuit_pressure_witness.v1',
  revisions: {
    [head]: {
      provenance: {
        revision: head,
        root_head: head,
        tool: TOOL,
        invocation: INVOCATION,
        format: 'gen3customgame',
        seeds,
      },
      cases,
    },
  },
};

process.stdout.write(JSON.stringify(payload, null, 1) + '\n');
