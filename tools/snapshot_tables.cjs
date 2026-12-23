#!/usr/bin/env node
'use strict';

// The offline tables of a Showdown snapshot that is not registered yet (tools/register_set_source_snapshot.py runs this).
// scripts/search_tables_generate.cjs does the work unchanged. It refuses a commit outside its PINS, so this adds the one
// commit to PINS in this process only, with the executed-build digest the caller measured; no file is edited, and the
// script still recomputes that digest and compares.
//
//   weights ROOT COMMIT EXECUTED_SHA256 VARIANTS_JSON OUTPUT
//   team-model ROOT COMMIT EXECUTED_SHA256 OUTPUT
//   contexts ROOT COMMIT EXECUTED_SHA256 MINIMUM_SETS SEED OUTPUT    team-context counts of every species, one seed
const fs = require('node:fs');
const G = require('../scripts/search_tables_generate.cjs');
const W = require('../scripts/gen3_generator_weights.cjs');

const toID = value => String(value).toLowerCase().replace(/[^a-z0-9]/g, '');

function admit(commit, executed) {
  if (!/^[a-f0-9]{40}$/.test(commit) || !/^[a-f0-9]{64}$/.test(executed)) throw new Error('full commit and executed digest required');
  if (G.PINS[commit] && G.PINS[commit] !== executed) throw new Error('the commit is registered with another executed build');
  G.PINS[commit] = executed;
}

function contexts(root, commit, minimumSets, seed) {
  // The sampling loop of scripts/gen3_generator_sample.cjs: the unmodified randomTeam, two teams per battle.
  if (!Number.isSafeInteger(minimumSets) || minimumSets < 1) throw new Error('invalid sample size');
  const generator = G.loadPinnedGenerator(root, commit);
  generator.setSeed(seed);
  const counts = {};
  const original = generator.randomSet;
  let sets = 0, teams = 0;
  generator.randomSet = function(species, context, ...rest) {
    const index = W.contextIndex(context);
    const name = typeof species === 'string' ? toID(species) : species.id;
    if (!Object.hasOwn(generator.randomSets, name)) throw new Error(`sampled species outside the set list: ${name}`);
    const set = original.call(this, species, context, ...rest);
    (counts[name] ||= Array(16).fill(0))[index]++;
    sets++;
    return set;
  };
  while (sets < minimumSets) {
    if (teams % 2 === 0) generator.battleHasWobbuffet = generator.battleHasDitto = false;
    generator.randomTeam();
    teams++;
  }
  return {seed, sets, teams, counts};
}

if (require.main === module) {
  const [mode, root, commit, executed, ...rest] = process.argv.slice(2);
  let result, output;
  if (mode === 'weights' && rest.length === 2) {
    admit(commit, executed);
    output = rest[1];
    result = G.weights(root, commit, JSON.parse(fs.readFileSync(rest[0], 'utf8')));
  } else if (mode === 'team-model' && rest.length === 1) {
    admit(commit, executed);
    output = rest[0];
    result = G.teamModel(root, commit);
  } else if (mode === 'contexts' && rest.length === 3) {
    admit(commit, executed);
    output = rest[2];
    result = contexts(root, commit, Number(rest[0]), rest[1]);
  } else {
    throw new Error('usage: snapshot_tables.cjs weights|team-model|contexts ROOT COMMIT EXECUTED_SHA256 ...');
  }
  fs.writeFileSync(output, JSON.stringify(result) + '\n', {flag: 'wx'});
}
module.exports = {admit, contexts};
