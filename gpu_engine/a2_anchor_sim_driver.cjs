// Simulator-only driver for validating the A2 simulator anchors' identities (tests/test_gpu_engine_a2_anchors_simulator.py).
// Plays authored effect-probe scenarios (teams + per-request script) on the December simulator with its own seeded
// PRNG (no chance tape, no engine), and writes one JSON line per request boundary: the serialized battle
// (sim/state.ts State.serializeBattle, which carries the log from the start), both seats' requests and the stable
// physical order. Nothing here is a reader; the anchors' expectations are checked for internal consistency only
// (timer deltas against attempts and refunds, the PP charge rule against the simulator's own deltas).
// usage: node a2_anchor_sim_driver.cjs SHOWDOWN_ROOT SCENARIO.json [...] > boundaries.jsonl
'use strict';
const fs = require('node:fs');
const path = require('node:path');

const DEFAULT_EVS = {hp:85, atk:85, def:85, spa:85, spd:85, spe:85};
const DEFAULT_IVS = {hp:31, atk:31, def:31, spa:31, spd:31, spe:31};

function main() {
  const [root, ...files] = process.argv.slice(2);
  if (!root || !files.length) throw new Error('usage: a2_anchor_sim_driver.cjs SHOWDOWN_ROOT SCENARIO.json ...');
  const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
  const {State} = require(path.join(root, 'dist/sim/state.js'));
  const {Dex} = require(path.join(root, 'dist/sim/dex.js'));
  const dex = Dex.mod('gen3');
  const levels = JSON.parse(fs.readFileSync(path.join(root, 'dist/data/random-battles/gen3/sets.json'), 'utf8'));
  const fill = set => {
    const species = dex.species.get(set.species);
    if (!species.exists) throw new Error(`unknown species: ${set.species}`);
    const out = {species:species.name, level:set.level ?? levels[species.id]?.level ?? 80,
      moves:set.moves.map(x => dex.moves.get(x).id), item:set.item || '', ability:set.ability,
      evs:{...DEFAULT_EVS, ...(set.evs || {})}, ivs:{...DEFAULT_IVS, ...(set.ivs || {})}};
    if (set.nature) out.nature = set.nature;
    if (set.gender) out.gender = set.gender;
    return out;
  };
  const nicknamed = team => {
    const seen = {};
    return team.map(set => {
      seen[set.species] = (seen[set.species] || 0) + 1;
      return seen[set.species] > 1 ? {...set, name:`${set.species}${seen[set.species]}`} : {...set};
    });
  };
  const toid = s => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  for (const file of files) {
    const scenario = JSON.parse(fs.readFileSync(file, 'utf8'));
    const teams = scenario.teams.map(team => nicknamed(team.map(fill)));
    const physical = teams.map(team => team.map(set => toid(set.species)));
    const b = new Battle({formatid:scenario.format || 'gen3customgame@@@sleepclausemod',
      seed:scenario.seed || [1, 2, 3, 4]});
    teams.forEach((team, s) => b.setPlayer(`p${s + 1}`, {name:`p${s + 1}`, team}));
    for (const side of b.sides) side.pokemon.forEach((p, i) => {p.pzIndex = i;});
    const emit = (step, error) => {
      const battle = JSON.parse(JSON.stringify(State.serializeBattle(b)));
      const requests = b.sides.map(s => (s.activeRequest ? JSON.parse(JSON.stringify(s.activeRequest)) : null));
      process.stdout.write(JSON.stringify({case:`${path.basename(path.dirname(file))}/${scenario.move}/base`, step, battle, requests,
        physical_species:physical, ended:!!b.ended, error:error || null}) + '\n');
    };
    let step = 0;
    emit(step);
    for (const script of scenario.script) {
      if (b.ended) break;
      let error = null;
      b.sides.forEach((side, s) => {
        const req = side.activeRequest;
        if (!req || req.wait) return;
        let text = script[s] || '';
        const m = /^switch\s+(\d+)$/.exec(text);
        if (m) {
          const index = side.pokemon.findIndex(p => p.pzIndex === Number(m[1]) - 1);
          text = index < 0 ? '' : `switch ${index + 1}`;
        }
        if (!text || !side.choose(text)) {
          error = `${error ? error + '; ' : ''}side ${s}: '${script[s]}' replaced by an automatic choice`;
          side.clearChoice();
          side.autoChoose();
        }
      });
      if (b.allChoicesDone()) b.commitChoices();
      step += 1;
      emit(step, error);
    }
  }
}

main();
