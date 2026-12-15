// Seeded dual-revision generator for the pressure_extra_pp transform wire-fold witness fixture,
// recorded on both described Showdown checkouts (April champion f76228a1 and December successor 24c80eef).
//
// Scenario: p1 Dusclops (Pressure; Sleep Talk, Body Slam, Spore, Swords Dance) vs p2 Ditto (Limber; Transform).
//   Turn 1: p1 Swords Dance / p2 Transform (Ditto copies Dusclops's moveset at 5 PP each).
//   Turn 2: p1 Spore / p2 Swords Dance (Ditto put to sleep).
//   Turn 3: p1 Swords Dance / p2 Sleep Talk -> calls foe-targeted Body Slam into Pressure Dusclops
//     (at April f76228a1: Sleep Talk PP 5 -> 4, charged_to_called_move;
//      at December 24c80eef: Sleep Talk PP 5 -> 3, charged_to_pp_bearing_caller).
// Also records a near-miss battle (different seed where Sleep Talk calls self-targeted Swords Dance:
//   Sleep Talk PP 5 -> 4 at both revisions).
//
// Usage:
//   node tests/fixtures/sleep_talk_pressure/generate_transform_wire_fold.cjs <april_showdown_root> <december_showdown_root> <out_file>
//
// Determinism: fixed PRNG seeds, |t:| lines dropped, canonical key-sorted JSON. Two independent
// regenerations against the same Showdown checkouts must be byte-identical by cmp.
'use strict';

const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');

const GENERATOR = 'tests/fixtures/sleep_talk_pressure/generate_transform_wire_fold.cjs';
const INVOCATION = `node ${GENERATOR} <april_showdown_root> <december_showdown_root> <out_file>`;
const SCHEMA = 'pokezero.pressure_extra_pp_transform_wire_fold_fixture.v1';
const FIELD = 'pressure_extra_pp';
const FORMAT_ID = 'gen3customgame';

const set = (species, ability, moves) => ({
  name: species,
  species,
  item: '',
  ability,
  moves,
  nature: '',
  gender: '',
  level: 100,
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
});

const P1 = [set('Dusclops', 'Pressure', ['Sleep Talk', 'Body Slam', 'Spore', 'Swords Dance'])];
const P2 = [set('Ditto', 'Limber', ['Transform'])];
const TURNS = [['move 4', 'move 1'], ['move 3', 'move 4'], ['move 4', 'move 1']];

function filterChannel(log, viewer) {
  const out = [];
  for (let i = 0; i < log.length; i++) {
    const line = log[i];
    if (line.startsWith('|split|')) {
      const owner = line.slice(7);
      const chosen = viewer && owner === viewer ? log[i + 1] : log[i + 2];
      if (chosen) out.push(chosen);
      i += 2;
      continue;
    }
    if (line.startsWith('|t:|')) continue;
    out.push(line);
  }
  return out;
}

function runOne(root, head, seed) {
  const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
  const battle = new Battle({formatid: FORMAT_ID, seed: seed.slice()});
  battle.setPlayer('p1', {name: 'A', team: P1.map((m) => ({...m, moves: m.moves.slice(), evs: {...m.evs}, ivs: {...m.ivs}}))});
  battle.setPlayer('p2', {name: 'B', team: P2.map((m) => ({...m, moves: m.moves.slice(), evs: {...m.evs}, ivs: {...m.ivs}}))});
  for (let t = 0; t < TURNS.length; t++) {
    const [c1, c2] = TURNS[t];
    const ok1 = battle.choose('p1', c1);
    const ok2 = battle.choose('p2', c2);
    if (!ok1 || !ok2) throw new Error(`choice rejected at turn ${t + 1} (${head.slice(0, 8)})`);
  }
  const linesP1 = filterChannel(battle.log, 'p1');
  const linesPublic = filterChannel(battle.log, null);
  const call = linesP1.map((l) => l.split('|')).find(
    (p) => p[1] === 'move' && p.slice(5).some((x) => /^\[from\] (move: )?Sleep Talk$/.test(x)),
  );
  const called = call ? call[3] : '';
  const slot = battle.p2.active[0].moveSlots.find((m) => m.id === 'sleeptalk');
  const requestPp = {};
  for (const m of battle.p2.activeRequest.active[0].moves) requestPp[m.id] = m.pp;
  return {
    provenance: {
      format_id: FORMAT_ID,
      invocation: INVOCATION,
      revision: head,
      seed: seed.slice(),
      simulator_head: head,
      tool: GENERATOR,
    },
    seed: seed.slice(),
    called,
    sleep_talk_pp: slot.pp,
    sleep_talk_used: 5 - slot.pp,
    request_pp: requestPp,
    lines_p1: linesP1,
    lines_public: linesPublic,
  };
}

function findSeedForMove(roots, targetMove) {
  for (let i = 0; i < 64; i++) {
    const seed = [i + 1, 7 * i + 3, 13 * i + 5, 101 + i];
    const recs = {};
    for (const {root, head} of roots) recs[head] = runOne(root, head, seed);
    if (roots.every(({head}) => recs[head].called === targetMove)) {
      return {seed, records: recs};
    }
  }
  throw new Error(`No seed found calling ${targetMove} on both checkouts`);
}

function canonicalize(value) {
  if (Array.isArray(value)) return value.map(canonicalize);
  if (value && typeof value === 'object') {
    const sorted = {};
    for (const key of Object.keys(value).sort()) {
      const v = value[key];
      if (v !== undefined) sorted[key] = canonicalize(v);
    }
    return sorted;
  }
  return value;
}

function main(argv) {
  if (argv.length !== 5) {
    process.stderr.write(`Usage: ${INVOCATION}\n`);
    process.exit(2);
  }
  const [aprilRoot, decemberRoot, outFile] = argv.slice(2);
  const roots = [aprilRoot, decemberRoot].map((root) => {
    const resolved = path.resolve(root);
    const head = execFileSync('git', ['-C', resolved, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
    return {root: resolved, head};
  });
  if (roots[0].head === roots[1].head) {
    throw new Error(`Expected two distinct Showdown revisions, got ${roots[0].head} twice`);
  }
  const [aprHead, decHead] = [roots[0].head, roots[1].head];
  const witness = findSeedForMove(roots, 'Body Slam');
  const nearMiss = findSeedForMove(roots, 'Swords Dance');

  if (witness.records[aprHead].sleep_talk_used !== 1 || witness.records[decHead].sleep_talk_used !== 2) {
    throw new Error(`Witness PP mismatch: apr=${witness.records[aprHead].sleep_talk_used}, dec=${witness.records[decHead].sleep_talk_used}`);
  }
  if (nearMiss.records[aprHead].sleep_talk_used !== 1 || nearMiss.records[decHead].sleep_talk_used !== 1) {
    throw new Error(`Near-miss PP mismatch: apr=${nearMiss.records[aprHead].sleep_talk_used}, dec=${nearMiss.records[decHead].sleep_talk_used}`);
  }
  const norm = (ls) => ls.filter((l) => !l.startsWith('|debug|')).map((l) => l.replace('[from] move: Sleep Talk', '[from] Sleep Talk'));
  if (JSON.stringify(norm(witness.records[aprHead].lines_p1)) !== JSON.stringify(norm(witness.records[decHead].lines_p1))) {
    throw new Error(`Witness lines_p1 differ beyond [from] move: prefix:\nAPR=${JSON.stringify(witness.records[aprHead].lines_p1)}\nDEC=${JSON.stringify(witness.records[decHead].lines_p1)}`);
  }

  const payload = {
    schema: SCHEMA,
    field: FIELD,
    format_id: FORMAT_ID,
    generator: GENERATOR,
    invocation: INVOCATION,
    seed: witness.seed,
    compile_inputs: {
      checkpoint_sha256: 'b'.repeat(64),
      species: ['dusclops', 'ditto'],
    },
    inputs: {
      owner: 0,
      peer: 1,
      donor: 'dusclops',
      transformer: 'ditto',
      moves: ['sleeptalk', 'bodyslam', 'spore', 'swordsdance'],
      lines_p1: witness.records[decHead].lines_p1,
      near_miss_lines_p1: nearMiss.records[decHead].lines_p1,
    },
    records: witness.records,
    near_miss: {
      seed: nearMiss.seed,
      called: 'Swords Dance',
      records: nearMiss.records,
    },
  };

  fs.mkdirSync(path.dirname(path.resolve(outFile)), {recursive: true});
  const body = JSON.stringify(canonicalize(payload), null, 2) + '\n';
  fs.writeFileSync(outFile, body, 'utf8');
  const sha = crypto.createHash('sha256').update(body, 'utf8').digest('hex');
  process.stdout.write(JSON.stringify({file: outFile, sha256: sha, revisions: [aprHead, decHead]}) + '\n');
}

main(process.argv);
