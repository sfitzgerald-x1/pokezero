#!/usr/bin/env node
'use strict';

// Offline generator tables for a versioned search-table pin (src/pokezero/search_tables.py).
// Reuses the exact finite-choice enumerator of scripts/gen3_generator_weights.cjs unchanged; only the
// commit/build binding is per pin. Every generated set must be on the variant list exported under the
// pin's rules version, or the table is refused, exactly as the pinned compiler refuses.
//
//   weights ROOT PIN_COMMIT VARIANTS_JSON OUTPUT     exact P1 weight table (schema gen3-generator-weights-v1)
//   team-model ROOT PIN_COMMIT OUTPUT                 joint team model (schema gen3-joint-team-model-v1)
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const W = require('./gen3_generator_weights.cjs');

// Executed JS/JSON dependency digests of a clean `npm ci && node build` of each commit.
const PINS = {
  'f76228a1354b5d0f307ca2d16101294ad3a2308b': 'a27248481987e94a95cd2a1261ec7f2900b097c84bc1b670ab85f92c0db63f78',
  '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7': '79911428138a81444414ec2f235cfcfddad5f9610c639fbe3c1ffcb368b4a7cd',
};

function loadPinnedGenerator(root, commit) {
  if (!PINS[commit]) throw new Error(`unregistered search-table commit ${commit}`);
  root = fs.realpathSync(root);
  const head = execFileSync('git', ['-C', root, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
  if (head !== commit) throw new Error(`expected Showdown ${commit}, found ${head}`);
  execFileSync('git', ['-C', root, 'diff', '--quiet', commit, '--', 'data', 'sim', 'lib', 'config/formats.ts']);
  const {RandomGen3Teams} = require(path.join(root, 'dist/data/random-battles/gen3/teams.js'));
  const generator = new RandomGen3Teams('gen3randombattle', [1, 2, 3, 4]);
  generator.enumerationRoot = root;
  if (W.executedDigest(root) !== PINS[commit]) throw new Error('executed Showdown files differ from the pinned build');
  return generator;
}

function weights(root, commit, manifest) {
  const generator = loadPinnedGenerator(root, commit);
  const names = Object.keys(generator.randomSets).sort();
  if (JSON.stringify(names) !== JSON.stringify(Object.keys(manifest.species).sort())) throw new Error('species coverage');
  const species = {};
  for (const name of names) {
    const variants = manifest.species[name];
    if (!variants || variants.length > 64) throw new Error(`invalid variant list: ${name}`);
    const indices = new Map();
    variants.forEach((variant, index) => { const key = W.setKey(variant); if (!indices.has(key)) indices.set(key, index); });
    const rows = {};
    for (let context = 0; context < 16; context++) {
      rows[context] = W.integerDistribution(W.enumerate(generator, name, W.contextFromIndex(context)).outcomes);
    }
    let denominator = 1n;
    for (const row of Object.values(rows)) {
      const d = BigInt(row.denominator);
      let a = denominator, b = d; while (b) [a, b] = [b, a % b];
      denominator = denominator / a * d;
    }
    const contexts = {};
    for (const [context, row] of Object.entries(rows)) {
      const mapped = variants.map(() => 0n);
      for (const [key, weight] of Object.entries(row.weights)) {
        if (!indices.has(key)) throw new Error(`generated set missing from variant list: ${name} context=${context} ${key}`);
        mapped[indices.get(key)] += BigInt(weight) * (denominator / BigInt(row.denominator));
      }
      if (mapped.reduce((a, b) => a + b, 0n) !== denominator) throw new Error(`invalid mapped mass: ${name}`);
      contexts[context] = mapped.map(String);
    }
    species[name] = {denominator: String(denominator), variant_ids: variants.map(v => v.variant_id), contexts};
    process.stderr.write(`${name}\n`);
  }
  const payload = {schema: W.SCHEMA, showdown_commit: commit, source_hash: manifest.source_hash,
    probability_model: W.PROBABILITY_MODEL, executed_sha256: PINS[commit],
    compiler_sha256: W.sha256(fs.readFileSync(path.join(__dirname, 'gen3_generator_weights.cjs'))),
    pin_compiler_sha256: W.sha256(fs.readFileSync(__filename)), complete: true,
    variant_manifest_sha256: W.sha256(JSON.stringify(manifest)), context_keys: W.CONTEXT_KEYS, species};
  return {...payload, sha256: W.sha256(JSON.stringify(payload))};
}

function teamModel(root, commit) {
  // export_gen3_team_model.cjs exportModel, with the pin's generator.
  const generator = loadPinnedGenerator(root, commit);
  if (generator.maxTeamSize !== 6 || generator.forceMonotype || generator.adjustLevel) {
    throw new Error('only the standard six-member format is modeled');
  }
  const [pool, tokens] = generator.getPokemonPool('Normal', [], false, Object.keys(generator.randomSets));
  const types = generator.dex.types.names();
  const bases = Object.entries(pool).map(([name, forms]) => {
    const profiles = forms.map(form => {
      const species = generator.dex.species.get(form);
      return {
        types: species.types.slice().sort(),
        weak: types.filter(type => generator.dex.getEffectiveness(type, species) > 0),
        double_weak: types.filter(type => generator.dex.getEffectiveness(type, species) > 1),
        level100: generator.getLevel(species) === 100,
      };
    });
    if (profiles.some(profile => JSON.stringify(profile) !== JSON.stringify(profiles[0]))) {
      throw new Error(`formes with different legality need rejected-token state: ${name}`);
    }
    const incompatible = Object.entries(pool).filter(([other, otherForms]) => {
      const outcomes = forms.flatMap(form => otherForms.map(otherForm => generator.getPokemonCompatibility(
        generator.dex.species.get(form), [{speciesId: otherForm}])));
      if (outcomes.some(value => value !== outcomes[0])) throw new Error(`forme compatibility differs: ${name}/${other}`);
      return !outcomes[0];
    }).map(([other]) => other);
    return {name, forms, tokens: tokens.filter(value => value === name).length, ...profiles[0], incompatible};
  });
  const payload = {schema: 'gen3-joint-team-model-v1', showdown_commit: commit, executed_sha256: PINS[commit],
    slots: 6, types, bases};
  return {...payload, sha256: W.sha256(JSON.stringify(payload))};
}

module.exports = {PINS, loadPinnedGenerator, weights, teamModel};
if (require.main === module) {
  const [mode, root, commit, ...rest] = process.argv.slice(2);
  if (mode === 'weights' && rest.length === 2) {
    fs.writeFileSync(rest[1], JSON.stringify(weights(root, commit, JSON.parse(fs.readFileSync(rest[0], 'utf8')))) + '\n');
  } else if (mode === 'team-model' && rest.length === 1) {
    fs.writeFileSync(rest[0], JSON.stringify(teamModel(root, commit)) + '\n');
  } else {
    throw new Error('usage: search_tables_generate.cjs weights ROOT COMMIT VARIANTS OUTPUT | team-model ROOT COMMIT OUTPUT');
  }
}
