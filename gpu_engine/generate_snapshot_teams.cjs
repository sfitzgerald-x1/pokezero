// Offline teams of one monthly snapshot, encoded for the engine's mechanics checkout.
//
// A format version selects sets only. The SNAPSHOT checkout's own generator draws the teams; every id, type, stat, PP and
// Hidden Power value is written with the MECHANICS checkout's Gen 3 dex, whose build and commit the header names. The
// stream is generate_teams.cjs's: with one checkout given twice it is the same stream, byte for byte. That script cannot
// take a second root itself: every gender policy binds its sha256, so an edit would void the existing policies.
const path = require('node:path');
const crypto = require('node:crypto');
const {once} = require('node:events');
const {calculatedStats, moveTypeId, gen3Species} = require('./generate_teams.cjs');
const {compiledTree} = require('./gender_policy.cjs');

const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const TYPES = ['Normal','Fighting','Flying','Poison','Ground','Rock','Bug','Ghost','Steel',
  'Fire','Water','Grass','Electric','Psychic','Ice','Dragon','Dark'];
const SPECIAL = new Set(['Fire','Water','Grass','Electric','Psychic','Ice','Dragon','Dark']);

function encoder(root) {
  const {Dex, toID} = require(path.join(root, 'dist/sim/dex.js'));
  const dex = Dex.mod('gen3');
  const ids = rows => ['_none', ...[...new Set(rows.map(x => x.id).filter(Boolean))].sort()];
  const moveIds = new Set(dex.moves.all().filter(x => x.exists && x.gen <= 3).map(x => x.id));
  moveIds.add('struggle');
  for (const type of TYPES.filter(x => x !== 'Normal')) moveIds.add('hiddenpower' + type.toLowerCase());
  const vocabulary = {
    species: ids(gen3Species(dex)),
    moves: ['_none', ...[...moveIds].sort()],
    items: ids(dex.items.all().filter(x => x.exists && x.gen <= 3)),
    abilities: ids(dex.abilities.all().filter(x => x.exists && x.gen <= 3)),
    natures: ids(dex.natures.all()), types: ['_none', ...TYPES.map(x => x.toLowerCase())],
  };
  const maps = Object.fromEntries(Object.entries(vocabulary).map(([k, v]) => [k, new Map(v.map((s, i) => [s, i]))]));
  function id(kind, value) {   // a name the mechanics checkout does not have is refused, never written as "none"
    const key = value ? toID(value) : '_none';
    if (!maps[kind].has(key)) throw new Error(`unknown ${kind} ID: ${key}`);
    return maps[kind].get(key);
  }
  const moves = vocabulary.moves.map(name => {
    if (name === '_none') return null;
    const m = dex.moves.get(name);
    return {id:name, type:moveTypeId(m.type, vocabulary.types), source_type:m.type,
      category:m.category === 'Status' ? 'Status' : SPECIAL.has(m.type) ? 'Special' : 'Physical',
      base_power:m.basePower, pp:m.pp, accuracy:m.accuracy, priority:m.priority,
      flags:m.flags, implemented:false,
      // Gen 3 batch W07 (WIRE-RULINGS M04.R1): the declared Showdown move.target of the Gen 3 view, the column
      // gpu_engine/two_turn.foe_targeted requires for the Invulnerability event (an absent entry is refused).
      target:m.target};
  });
  const chart = TYPES.map(attack => TYPES.map(defend => [1, 2, 0.5, 0][dex.types.get(defend).damageTaken[attack] || 0]));
  function member(mon) {
    const species = dex.species.get(mon.species);
    const ivs = Object.fromEntries(STATS.map(s => [s, mon.ivs?.[s] ?? 31]));
    const evs = Object.fromEntries(STATS.map(s => [s, mon.evs?.[s] ?? 0]));
    const nature = dex.natures.get(mon.nature || 'Serious');
    const hp = dex.getHiddenPower(ivs);
    if (mon.moves.length < 1 || mon.moves.length > 4) throw new Error('invalid move count');
    const padded = [...mon.moves, ...Array(4 - mon.moves.length).fill(null)];
    return {species:id('species', species.id), level:mon.level || 100,
      types:[id('types', species.types[0]), id('types', species.types[1])],
      stats:calculatedStats(species.baseStats, ivs, evs, mon.level || 100, nature),
      moves:padded.map(x => id('moves', x)),
      pp:padded.map(x => {
        if (x === null) return 0;
        const m = dex.moves.get(x);
        return m.noPPBoosts ? m.pp : Math.floor(m.pp * 8 / 5);
      }),
      item:id('items', mon.item), ability:id('abilities', mon.ability), nature:id('natures', nature.id),
      ivs:STATS.map(s => ivs[s]), evs:STATS.map(s => evs[s]),
      hidden_power_type:id('types', hp.type), hidden_power_power:hp.power};
  }
  return {vocabulary, moves, chart, member};
}

async function generate(snapshotRoot, mechanicsRoot, count, seedStart, mechanicsCommit) {
  const {Teams} = require(path.join(snapshotRoot, 'dist/sim/teams.js'));
  const rngPackage = require.resolve('ts-chacha20/package.json', {paths:[snapshotRoot]});
  const encode = encoder(mechanicsRoot);
  async function emit(record) {
    if (!process.stdout.write(JSON.stringify(record) + '\n')) await once(process.stdout, 'drain');
  }
  await emit({kind:'header', schema:'pokezero.gpu-team-stream.v1', format:'gen3randombattle',
    team_count:count, seed_start:seedStart, source_commit_label:mechanicsCommit,
    compiled_tree:compiledTree(path.join(mechanicsRoot, 'dist')),
    rng_dependency:{name:'ts-chacha20', version:require(rngPackage).version,
      tree:compiledTree(path.dirname(rngPackage))}, vocabulary:encode.vocabulary, moves:encode.moves,
    type_chart:encode.chart, stats_order:STATS, seed_domain:'pokezero-gpu-pool-v1',
    node_version:process.version, scope:'Real generated teams; no transitions or game outcomes'});
  for (let i = 0; i < count; i++) {
    const seed = seedStart + i;
    const bytes = crypto.createHash('sha256').update('pokezero-gpu-pool-v1:' + seed).digest();
    const teamSeed = Array.from({length:4}, (_, k) => bytes.readUInt16LE(2 * k));
    const generated = Teams.generate('gen3randombattle', {seed:teamSeed});
    if (generated.length !== 6) throw new Error('generator did not return six members');
    await emit({kind:'team', index:i, seed, members:generated.map(encode.member)});
  }
  await emit({kind:'terminal', team_count:count});
}

if (require.main === module) {
  const [snapshotRoot, mechanicsRoot, countText, seedText, mechanicsCommit] = process.argv.slice(2);
  const count = Number(countText), seed = Number(seedText);
  if (!snapshotRoot || !mechanicsRoot || !Number.isSafeInteger(count) || count <= 0 || !Number.isSafeInteger(seed)
      || seed < 0 || seed + count > 2**32 || !/^[a-f0-9]{40}$/.test(mechanicsCommit || '')) {
    throw new Error('usage: generate_snapshot_teams.cjs SNAPSHOT_ROOT MECHANICS_ROOT POSITIVE_COUNT UINT32_SEED MECHANICS_COMMIT');
  }
  generate(path.resolve(snapshotRoot), path.resolve(mechanicsRoot), count, seed, mechanicsCommit)
    .catch(error => {console.error(error); process.exitCode = 1;});
}
