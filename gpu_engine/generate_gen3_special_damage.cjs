// Offline generator of gpu_engine/gen3_special_damage_species.json (Gen 3 batch W17): for every Gen 3 species of the
// pool vocabulary, the simulator's own weighthg (Low Kick) and base Atk / base Def (Beat Up), read from a BUILT
// simulator's Gen 3 view. Never part of the device step. Same input, same bytes: sorted ids, no date, no local path.
//
//   node gpu_engine/generate_gen3_special_damage.cjs SHOWDOWN_ROOT > gpu_engine/gen3_special_damage_species.json
//   node gpu_engine/generate_gen3_special_damage.cjs SHOWDOWN_ROOT --check   (exit 1 when the committed file differs)
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {gen3Species} = require('./generate_teams.cjs');

const SCHEMA = 'pokezero.gen3-special-damage-species.v1';
const COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7';
const OUTPUT = path.join(__dirname, 'gen3_special_damage_species.json');

// gen3Species (and so the pool vocabulary) admits glitch species: MissingNo. has National Dex number 0 and base Def 0. They
// are on no team and get no row. gpu_engine/special_damage.py NON_DEX_SPECIES names the same ids; any other species without
// a positive number is an error here, so the two sides cannot drift silently.
const NON_DEX_SPECIES = ['missingno'];

function speciesRows(dex) {
  const rows = {};
  for (const species of gen3Species(dex)) {
    if (!species.id) continue;
    if (!(species.num > 0)) {
      if (!NON_DEX_SPECIES.includes(species.id)) {
        throw new Error(`${species.id}: number ${species.num} is not a National Dex number and the species is not in NON_DEX_SPECIES`);
      }
      continue;
    }
    const row = [species.weighthg, species.baseStats.atk, species.baseStats.def];
    if (!row.every(value => Number.isSafeInteger(value) && value > 0)) {
      throw new Error(`${species.id}: expected three positive integers, got ${JSON.stringify(row)}`);
    }
    if (rows[species.id] && JSON.stringify(rows[species.id]) !== JSON.stringify(row)) {
      throw new Error(`${species.id}: two different rows`);
    }
    rows[species.id] = row;
  }
  if (!Object.keys(rows).length) throw new Error('no Gen 3 species');
  return rows;
}

function render(dex) {
  const rows = speciesRows(dex);
  const ids = Object.keys(rows).sort();
  const body = ids.map(id => `    ${JSON.stringify(id)}: [${rows[id].join(', ')}]`).join(',\n');
  return '{\n' +
    `  "schema": ${JSON.stringify(SCHEMA)},\n` +
    '  "generator": "gpu_engine/generate_gen3_special_damage.cjs",\n' +
    `  "simulator_commit": ${JSON.stringify(COMMIT)},\n` +
    '  "columns": ["weighthg", "base_atk", "base_def"],\n' +
    `  "species": {\n${body}\n  }\n}\n`;
}

function requirePinnedSimulator(root) {
  const git = args => execFileSync('git', ['-C', root, ...args], {encoding: 'utf8'}).trim();
  const head = git(['rev-parse', 'HEAD']);
  if (head !== COMMIT) throw new Error(`simulator is at ${head}, expected ${COMMIT}`);
  if (git(['status', '--porcelain', '--untracked-files=no'])) throw new Error('simulator has tracked changes');
}

module.exports = {SCHEMA, COMMIT, NON_DEX_SPECIES, speciesRows, render};
if (require.main === module) {
  const [root, mode, ...rest] = process.argv.slice(2);
  if (!root || rest.length || (mode !== undefined && mode !== '--check')) {
    throw new Error('usage: generate_gen3_special_damage.cjs SHOWDOWN_ROOT [--check]');
  }
  requirePinnedSimulator(root);
  const {Dex} = require(path.join(path.resolve(root), 'dist/sim/dex.js'));
  const text = render(Dex.mod('gen3'));
  if (mode === '--check') {
    if (!fs.existsSync(OUTPUT) || fs.readFileSync(OUTPUT, 'utf8') !== text) {
      console.error('gen3_special_damage_species.json is missing or differs from the simulator');
      process.exitCode = 1;
    }
  } else {
    process.stdout.write(text);
  }
}
