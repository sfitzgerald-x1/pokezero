#!/usr/bin/env node
'use strict';

// Record the exact set enumeration of one built Showdown commit, for a set-list version (src/pokezero/set_versions.py).
// Reuses the exact finite-choice enumerator of scripts/gen3_generator_weights.cjs unchanged. Unlike that compiler it binds
// no single commit: the file records the checkout's commit and executed generator build, and a version entry that names
// another commit or build refuses the file when it is loaded.
//
//   node scripts/set_versions_enumerate.cjs ROOT OUTPUT
//
// Output (schema pokezero.gen3_set_enumeration.v1): per species, every set the generator can produce in any of the 16
// team contexts, sorted by the enumerator's set key, as [level, sorted move ids, ability id, item id]; one denominator;
// the distinct per-context integer weight rows over that list; and, per context, the index of its row. The payload's
// sha256 is over JSON.stringify of every other field, as the generator weight tables are.
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const W = require('./gen3_generator_weights.cjs');

const SCHEMA = 'pokezero.gen3_set_enumeration.v1';
const SETS = 'data/random-battles/gen3/sets.json';
const id = value => String(value).toLowerCase().replace(/[^a-z0-9]/g, '');
const gcd = (a, b) => { while (b) [a, b] = [b, a % b]; return a; };

function loadGenerator(root) {
  root = fs.realpathSync(root);
  const commit = execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
  if (!/^[0-9a-f]{40}$/.test(commit)) throw new Error('not a git checkout');
  execFileSync('git', ['-C', root, 'diff', '--quiet', commit, '--', 'data', 'sim', 'lib', 'config/formats.ts']);
  const {RandomGen3Teams} = require(path.join(root, 'dist/data/random-battles/gen3/teams.js'));
  const generator = new RandomGen3Teams('gen3randombattle', [1, 2, 3, 4]);
  generator.enumerationRoot = root;
  return {generator, commit, root, executed: W.executedDigest(root)};
}

function speciesRow(generator, name) {
  const rows = [];
  for (let context = 0; context < 16; context++) {
    rows.push(W.integerDistribution(W.enumerate(generator, name, W.contextFromIndex(context)).outcomes));
  }
  const keys = [...new Set(rows.flatMap(row => Object.keys(row.weights)))].sort();
  if (!keys.length || keys.length > 64) throw new Error(`set count out of range: ${name} ${keys.length}`);
  const sets = keys.map(key => {
    const [species, level, moves, ability, item] = JSON.parse(key);
    if (species !== id(name)) throw new Error(`set key names another species: ${name} ${key}`);
    return [level, moves, ability, item];
  });
  let denominator = 1n;
  for (const row of rows) { const d = BigInt(row.denominator); denominator = denominator / gcd(denominator, d) * d; }
  const distinct = [];
  const contexts = rows.map(row => {
    const scale = denominator / BigInt(row.denominator);
    const weights = keys.map(key => String(BigInt(row.weights[key] || '0') * scale)).join(',');
    let index = distinct.indexOf(weights);
    if (index < 0) { index = distinct.length; distinct.push(weights); }
    return index;
  });
  return {sets, denominator: String(denominator), rows: distinct.map(text => text.split(',')), contexts};
}

function record(root) {
  const {generator, commit, root: resolved, executed} = loadGenerator(root);
  const names = Object.keys(generator.randomSets).sort();
  const species = {};
  for (const name of names) {
    species[name] = speciesRow(generator, name);
    process.stderr.write(`${name}: ${species[name].sets.length} sets\n`);
  }
  if (W.executedDigest(resolved) !== executed) throw new Error('the executed generator build changed during enumeration');
  const payload = {schema: SCHEMA, showdown_commit: commit, executed_sha256: executed,
    sets_sha256: W.sha256(fs.readFileSync(path.join(resolved, SETS))),
    compiler_sha256: W.sha256(fs.readFileSync(path.join(__dirname, 'gen3_generator_weights.cjs'))),
    recorder_sha256: W.sha256(fs.readFileSync(__filename)), probability_model: W.PROBABILITY_MODEL,
    context_keys: W.CONTEXT_KEYS, complete: true, species};
  return {...payload, sha256: W.sha256(JSON.stringify(payload))};
}

module.exports = {SCHEMA, record, speciesRow};
if (require.main === module) {
  const [root, output] = process.argv.slice(2);
  if (!root || !output || process.argv.length !== 4) throw new Error('usage: set_versions_enumerate.cjs ROOT OUTPUT');
  fs.writeFileSync(output, JSON.stringify(record(root)) + '\n');
}
