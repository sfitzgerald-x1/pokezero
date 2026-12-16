// Regenerates encore_showdown_<revision>.json's measured content on one Showdown checkout: how long an Encore holds when
// the target had (b = 1) or had not (b = 0) acted that turn.
// Usage: node tests/fixtures/phase_d_held_volatiles/generate_encore.cjs <Showdown root> > out.json
// Compare: the output's "b0" and "b1" must equal the committed fixture's as parsed JSON (its "source" is prose). At
// f76228a1 it reproduces encore_showdown_f76228a1.json; at 24c80eef, encore_showdown_24c80eef.json.
//
// gen3customgame, level 100, no items, zero EVs and 31 IVs, seed [i+1, 7i+3, 13i+5, 101+i] for battle i, 4,000 battles
// per order. p1 Smeargle (Encore, Splash) vs p2 Snorlax (b = 0: slower, the target had not acted) or Jolteon (b = 1:
// faster, it had), each with Harden. Turn 1 Splash / Harden; turn 2 Encore / Harden; then Splash / Harden while the
// Encore holds. residuals_held: the duration at the start (one more than after the first residual);
// remaining_after_k_residuals[k][r]: how often the Encore still held after k residuals with r turns left.
'use strict';
const path = require('node:path');
const {Battle} = require(path.join(process.argv[2], 'dist/sim/battle.js'));

const BATTLES = 4000, CAP = 12;
const set = (species, ability, moves) => ({name: species, species, item: '', ability, moves, nature: '', gender: '',
  level: 100, evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}});
const bump = (table, key) => { table[key] = (table[key] || 0) + 1; };
const sorted = table => Object.fromEntries(Object.keys(table).sort((a, b) => Number(a) - Number(b)).map(k => [k, table[k]]));

function order(target, ability) {
  const out = {battles: BATTLES, target_moved_first: 0, residuals_held: {}, remaining_after_k_residuals: {}};
  for (let i = 0; i < BATTLES; i++) {
    const battle = new Battle({formatid: 'gen3customgame', seed: [i + 1, 7 * i + 3, 13 * i + 5, 101 + i]});
    battle.setPlayer('p1', {name: 'A', team: [set('Smeargle', 'Own Tempo', ['Encore', 'Splash'])]});
    battle.setPlayer('p2', {name: 'B', team: [set(target, ability, ['Harden'])]});
    battle.choose('p1', 'move 2'); battle.choose('p2', 'move 1');
    const before = battle.log.length;
    battle.choose('p1', 'move 1'); battle.choose('p2', 'move 1');
    const turn = battle.log.slice(before);
    const moved = turn.findIndex(l => l.startsWith('|move|p2a: '));
    const started = turn.findIndex(l => l.startsWith('|-start|p2a: ') && /\|(move: )?Encore$/.test(l));
    if (moved >= 0 && moved < started) out.target_moved_first++;
    const remaining = [];
    for (let k = 1; k <= CAP; k++) {
      const encore = battle.p2.active[0].volatiles['encore'];
      if (!encore) break;
      remaining.push(encore.duration);
      battle.choose('p1', 'move 2'); battle.choose('p2', 'move 1');
    }
    bump(out.residuals_held, String(remaining[0] + 1));
    remaining.forEach((r, k) => {
      const at = String(k + 1);
      out.remaining_after_k_residuals[at] = out.remaining_after_k_residuals[at] || {};
      bump(out.remaining_after_k_residuals[at], String(r));
    });
  }
  out.residuals_held = sorted(out.residuals_held);
  for (const k of Object.keys(out.remaining_after_k_residuals)) out.remaining_after_k_residuals[k] = sorted(out.remaining_after_k_residuals[k]);
  return out;
}

process.stdout.write(JSON.stringify({b0: order('Snorlax', 'Immunity'), b1: order('Jolteon', 'Volt Absorb')}) + '\n');
