// Native witness for Truant's state and an infatuation's source: runs authored Gen 3 Custom Game battles at one
// simulator checkout and records, after every choice, the spectator protocol so far and the simulator's own state.
// usage: node truant_two_state_witness.cjs SHOWDOWN_ROOT SCENARIOS_JSON  ->  one JSON document on stdout
//
// Chance is fixed, never sampled: every chance roll with numerator < denominator fails (no crit, no secondary, no
// full paralysis, no infatuation immobilisation, Cute Charm never triggers) and damage takes its top roll. Nothing
// here computes an expected value: the tests read the simulator's state and the protocol it wrote.
'use strict';
const fs = require('node:fs');
const path = require('node:path');

const root = process.argv[2];
const scenarios = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const {Battle, extractChannelMessages} = require(path.join(root, 'dist/sim/battle.js'));

const EVS = {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84};
const IVS = {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31};

function set(row) {
  const out = {name: row.name || row.species, species: row.species, level: row.level || 75, moves: row.moves,
    item: row.item || '', ability: row.ability, evs: {...EVS, ...(row.evs || {})}, ivs: {...IVS, ...(row.ivs || {})},
    nature: row.nature || 'Serious'};
  if (row.gender) out.gender = row.gender;
  return out;
}

function mon(battle, pokemon) {
  const attract = pokemon.volatiles.attract;
  const source = attract && attract.source ? [battle.sides.indexOf(attract.source.side), attract.source.pzIndex] : null;
  return {
    species: pokemon.species.id, original: pokemon.pzIndex, hp: pokemon.hp, fainted: !!pokemon.fainted,
    active: !!pokemon.isActive, ability: pokemon.ability, transformed: !!pokemon.transformed,
    truant_turn: pokemon.truantTurn === undefined ? null : !!pokemon.truantTurn,
    truant_volatile: !!pokemon.volatiles.truant, attract_source: source,
  };
}

function snapshot(battle) {
  return battle.sides.map(side => ({
    active: side.active[0] ? side.active[0].pzIndex : -1,
    request: side.activeRequest ? {force_switch: !!side.activeRequest.forceSwitch, wait: !!side.activeRequest.wait} : null,
    // Party order changes as Pokemon switch; report it in the original team order.
    mons: [...side.pokemon].sort((a, b) => a.pzIndex - b.pzIndex).map(p => mon(battle, p)),
  }));
}

// Scripts name party members by their original (authored) 1-based team position, as the effect probes do.
function choice(battle, s, text) {
  const [kind, value] = text.split(/\s+/, 2);
  if (kind !== 'switch') return text;
  const index = battle.sides[s].pokemon.findIndex(p => p.pzIndex === Number(value) - 1);
  if (index < 0) throw new Error(`no party member ${value}`);
  return `switch ${index + 1}`;
}

function run(scenario) {
  const battle = new Battle({formatid: scenario.format || 'gen3customgame', seed: scenario.seed || [1, 2, 3, 4]});
  battle.randomChance = (numerator, denominator) => numerator >= denominator;
  battle.randomizer = damage => damage;
  scenario.teams.forEach((team, s) => battle.setPlayer(`p${s + 1}`, {name: `p${s + 1}`, team: team.map(set)}));
  for (const side of battle.sides) side.pokemon.forEach((p, i) => {p.pzIndex = i;});
  const spectator = [];
  let cursor = 0;
  const boundaries = [];
  const record = (step, error) => {
    const fresh = battle.log.slice(cursor);
    cursor = battle.log.length;
    spectator.push(...extractChannelMessages(fresh.join('\n'), [0])[0]);
    boundaries.push({step, turn: battle.turn, lines: spectator.length, ended: !!battle.ended, error,
      sides: snapshot(battle)});
  };
  record(-1, null);
  for (let step = 0; step < scenario.script.length && !battle.ended; step++) {
    let error = null;
    try {
      const choices = scenario.script[step].map((text, s) => {
        const req = battle.sides[s].activeRequest;
        if (!req || req.wait) return '';
        if (!text) throw new Error(`SCRIPT_MISSING_CHOICE: side ${s} is requested`);
        return choice(battle, s, text);
      });
      battle.makeChoices(...choices);
    } catch (e) {
      error = String(e && e.message || e);
    }
    record(step, error);
    if (error) break;
  }
  return {name: scenario.name, spectator, boundaries};
}

process.stdout.write(JSON.stringify({scenarios: scenarios.map(run)}) + '\n');
