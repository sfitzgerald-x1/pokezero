"""Direct Showdown oracle tests for the coupled drag_entry_tie role and N14 probe/gate catalog.

Verifies gpu_engine/chance_hooks.cjs against Showdown 24c80eef (sim/battle-actions.ts:208,235):
- Roar and Whirlwind dragging in a previously-active equal-Speed Pokemon trigger runSwitch ->
  speedSort(allActive) and couple cleanly as drag_entry_tie (entry_ties[1] on ordinary turns,
  draws[1][10] on resumed turns), setting battle.speedOrder accordingly.
- Same-turn coordination with N1's entry_tie:0 (both non-resuming voluntary equal-Speed switch
  + Roar, and resuming Baton Pass equal-Speed replacement + Roar) has zero coordinate collision.
- A never-previously-active equal-Speed bench Pokemon (.speed === 0) does not tie, and a legacy
  v3 tape without entry_ties refuses drag_entry_tie with ENTRY_PHASE_ABSENT.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

from _showdown_root import requires_showdown, showdown_root
from gpu_engine import effect_probe as probe

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')

SCRIPT = r'''
const assert = require('node:assert/strict'), path = require('node:path');
const root = process.argv[1], hooks = process.argv[2];
const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));
let tape = null, init = null, events = [], nonce = 0;
require(hooks).install(
  Battle, PRNG, () => tape, e => events.push(e), () => init,
  path.join(root, 'dist/sim/pokemon.js'), {strictNoRng: true}
);
const row = () => [0, 99, 99, 99, 15, 0, 0, 0, 0, 0, 0, 0];
function makeTape(version, {resuming = false, drawTie = 0, entryTie1 = 0, entryTie0 = 0, phazing0 = 0} = {}) {
  const draws = [row(), row()];
  draws[1][10] = drawTie;
  const t = {
    schema: 'pokezero.gpu_chance_tape.v' + version,
    nonce: String(++nonce),
    draws,
    secondary: [99, 99],
    sleep_talk: [0, 0],
    phazing: [phazing0, 0],
    effect: Array.from({length: 2}, () => version >= 5 ? [15, 0, 0, 0, 1] : [15, 0, 0, 0]),
  };
  if (version === 4 || version === 6) {
    t.entry_ties = [entryTie0, entryTie1];
    t.resuming = resuming;
  }
  return t;
}
const FIXED_GENDER = {Blissey: 'F', Starmie: 'N', Metagross: 'N', Magneton: 'N', Electrode: 'N', Porygon2: 'N'};
const mon = (species, ability, moves, level = 75) => ({
  species, ability, gender: FIXED_GENDER[species] || 'M', moves, level, item: '', nature: 'Hardy',
  evs: {hp: 85, atk: 85, def: 85, spa: 85, spd: 85, spe: 85},
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
});
const pad = (team) => {
  const fillers = [
    mon('Starmie', 'Illuminate', ['splash']),
    mon('Swampert', 'Torrent', ['splash']),
    mon('Metagross', 'Clear Body', ['splash']),
    mon('Magneton', 'Sturdy', ['splash']),
    mon('Electrode', 'Static', ['splash']),
    mon('Porygon2', 'Trace', ['splash']),
  ];
  const out = team.slice();
  for (let i = 0; out.length < 6; i++) out.push(fillers[i]);
  return out;
};
const GMAP = {N: 0, M: 1, F: 2};
function startBattle(t1, t2) {
  const p1 = pad(t1), p2 = pad(t2);
  tape = null; events = [];
  init = {initial_tie: 0, genders: [p1.map(m => GMAP[m.gender]), p2.map(m => GMAP[m.gender])]};
  const b = new Battle({formatid: 'gen3customgame@@@sleepclausemod', seed: [1, 2, 3, 4]});
  b.setPlayer('p1', {name: 'p1', team: p1});
  b.setPlayer('p2', {name: 'p2', team: p2});
  init = null;
  return b;
}
function step(b, c1, c2, t) {
  events = []; tape = t; let error = null;
  try {
    if (c1) b.choose('p1', c1);
    if (c2) b.choose('p2', c2);
  } catch (e) { error = e.message; }
  finally { tape = null; }
  return {
    error,
    events: events.slice(),
    speedOrder: b.speedOrder ? b.speedOrder.slice() : null,
    p2Active: b.sides[1].active[0].species.id,
  };
}

const out = {direct: [], vol_plus_drag: [], resumed_baton: [], never_active: null, legacy_v3: null};

// 1. Direct Roar (Blissey) & Whirlwind (Skarmory), both drag_entry_tie values, opposite draws[1][10].
for (const [move, species, ability] of [['roar', 'Blissey', 'Natural Cure'], ['whirlwind', 'Skarmory', 'Keen Eye']]) {
  for (const bit of [0, 1]) {
    const b = startBattle(
      [mon(species, ability, ['splash', move])],
      [mon(species, ability, ['splash']), mon('Snorlax', 'Immunity', ['splash'])]
    );
    assert.equal(step(b, 'move 1', 'move 1', makeTape(6)).error, null);
    const r = step(b, 'move 2', 'switch 2', makeTape(6, {entryTie1: bit, drawTie: 1 - bit}));
    out.direct.push({move, bit, ...r});
  }
}

// 2. Non-resuming same-turn coordination: voluntary equal-Speed switch (draws[1][10]) + Roar drag (entry_ties[1]).
for (const volBit of [0, 1]) {
  for (const dragBit of [0, 1]) {
    const b = startBattle(
      [mon('Blissey', 'Natural Cure', ['splash', 'roar'])],
      [mon('Blissey', 'Natural Cure', ['splash']), mon('Machamp', 'Guts', ['splash'])]
    );
    assert.equal(step(b, 'move 1', 'move 1', makeTape(6)).error, null);
    const r = step(b, 'move 2', 'switch 2', makeTape(6, {drawTie: volBit, entryTie1: dragBit}));
    out.vol_plus_drag.push({volBit, dragBit, ...r});
  }
}

// 3. Resuming coordination: Baton Pass replacement (entry_ties[1]) + resumed Roar drag (draws[1][10]).
for (const batonBit of [0, 1]) {
  for (const dragBit of [0, 1]) {
    const b = startBattle(
      [mon('Blissey', 'Natural Cure', ['splash', 'roar'])],
      [mon('Blissey', 'Natural Cure', ['splash']), mon('Ninjask', 'Speed Boost', ['batonpass', 'splash']),
       mon('Machamp', 'Guts', ['splash'])]
    );
    assert.equal(step(b, 'move 1', 'move 1', makeTape(6)).error, null);
    assert.equal(step(b, 'move 1', 'switch 2', makeTape(6)).error, null);
    assert.equal(step(b, 'move 2', 'move 1', makeTape(6)).error, null);
    const r = step(b, '', 'switch 3', makeTape(6, {resuming: true, entryTie1: batonBit, drawTie: dragBit}));
    out.resumed_baton.push({batonBit, dragBit, ...r});
  }
}

// 4. Negative control: never-previously-active equal-Speed bench mon (.speed === 0) must not emit drag_entry_tie.
{
  const b = startBattle(
    [mon('Blissey', 'Natural Cure', ['splash', 'roar'])],
    [mon('Snorlax', 'Immunity', ['splash']), mon('Blissey', 'Natural Cure', ['splash'])]
  );
  // phazing0=0 picks slot 1 (Blissey, the first living bench candidate when Snorlax is active).
  out.never_active = step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: 1}));
}

// 5. Negative control: legacy v3 tape (no entry_ties/resuming) refuses drag_entry_tie.
{
  const b = startBattle(
    [mon('Blissey', 'Natural Cure', ['splash', 'roar'])],
    [mon('Blissey', 'Natural Cure', ['splash']), mon('Snorlax', 'Immunity', ['splash'])]
  );
  assert.equal(step(b, 'move 1', 'move 1', makeTape(6)).error, null);
  out.legacy_v3 = step(b, 'move 2', 'switch 2', makeTape(3));
}

process.stdout.write(JSON.stringify(out));
'''


@requires_showdown()
@unittest.skipUnless(NODE, 'requires node')
class DragEntryTieHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = json.loads(subprocess.check_output(
            [NODE, '-e', SCRIPT, str(showdown_root()), str(ROOT / 'gpu_engine/chance_hooks.cjs')],
            text=True,
        ))

    def test_roar_and_whirlwind_equal_speed_drag_couples_drag_entry_tie_both_orders(self):
        self.assertEqual(len(self.out['direct']), 4)
        for r in self.out['direct']:
            with self.subTest(move=r['move'], bit=r['bit']):
                self.assertIsNone(r['error'], r)
                coupled = [e for e in r['events'] if e['kind'] == 'COUPLED' and e['role'] == 'drag_entry_tie']
                self.assertEqual([(e['side'], e['raw']) for e in coupled], [(0, r['bit'])])
                self.assertEqual(r['speedOrder'], [r['bit'], 1 - r['bit']])

    def test_non_resuming_voluntary_equal_speed_switch_plus_drag_no_collision(self):
        self.assertEqual(len(self.out['vol_plus_drag']), 4)
        for r in self.out['vol_plus_drag']:
            with self.subTest(vol=r['volBit'], drag=r['dragBit']):
                self.assertIsNone(r['error'], r)
                self.assertFalse(any(e['kind'] == 'UNRESOLVED' for e in r['events']))
                entry = [e for e in r['events'] if e['kind'] == 'COUPLED' and e['role'] == 'entry_tie']
                drag = [e for e in r['events'] if e['kind'] == 'COUPLED' and e['role'] == 'drag_entry_tie']
                self.assertEqual([(e['side'], e['raw']) for e in entry], [(0, r['volBit'])])
                self.assertEqual([(e['side'], e['raw']) for e in drag], [(0, r['dragBit'])])
                self.assertEqual(r['speedOrder'], [r['dragBit'], 1 - r['dragBit']])
                self.assertEqual(r['p2Active'], 'blissey')

    def test_resuming_baton_pass_equal_speed_replacement_plus_drag_swaps_coordinates(self):
        self.assertEqual(len(self.out['resumed_baton']), 4)
        for r in self.out['resumed_baton']:
            with self.subTest(baton=r['batonBit'], drag=r['dragBit']):
                self.assertIsNone(r['error'], r)
                self.assertFalse(any(e['kind'] == 'UNRESOLVED' for e in r['events']))
                entry = [e for e in r['events'] if e['kind'] == 'COUPLED' and e['role'] == 'entry_tie']
                drag = [e for e in r['events'] if e['kind'] == 'COUPLED' and e['role'] == 'drag_entry_tie']
                self.assertEqual([(e['side'], e['raw']) for e in entry], [(0, r['batonBit'])])
                self.assertEqual([(e['side'], e['raw']) for e in drag], [(0, r['dragBit'])])
                self.assertEqual(r['speedOrder'], [r['dragBit'], 1 - r['dragBit']])
                self.assertEqual(r['p2Active'], 'blissey')

    def test_never_active_bench_mon_does_not_tie_and_legacy_v3_tape_refuses_drag_tie(self):
        never = self.out['never_active']
        self.assertIsNone(never['error'], never)
        self.assertEqual(never['p2Active'], 'blissey')
        self.assertFalse(any(e.get('role') == 'drag_entry_tie' for e in never['events']))

        legacy = self.out['legacy_v3']
        self.assertIsNotNone(legacy['error'])
        self.assertIn('SPIKE_UNRESOLVED:ENTRY_PHASE_ABSENT', legacy['error'])
        self.assertTrue(any(e['kind'] == 'UNRESOLVED' and e['role'] == 'ENTRY_PHASE_ABSENT' for e in legacy['events']))


class PinN14ScenarioCatalogTests(unittest.TestCase):
    EXPECTED_PROBES = (
        'pin_n14_df_faster_intimidate_vs_slower_spikes_ko',
        'pin_n14_df_faster_trace_vs_slower_spikes_ko',
        'pin_n14_dragin_equal_speed_previously_active',
        'pin_n14_dragin_equal_speed_same_turn_voluntary_switch',
        'pin_n14_dragin_equal_speed_resumed_baton',
        'pin_n14_dragin_equal_speed_whirlwind',
    )
    EXPECTED_GATE = {
        'pin_n14_df_faster_intimidate_spikes_ko': 'spikes_ko_simultaneous_replacement',
        'pin_n14_df_faster_trace_spikes_ko': 'spikes_ko_simultaneous_replacement',
        'pin_n14_dragin_eqspeed_roar': 'equal_speed_switch_in',
        'pin_n14_dragin_eqspeed_whirlwind': 'equal_speed_switch_in',
    }

    def test_effect_probes_load_and_expect_exact(self):
        probe_dir = ROOT / 'gpu_engine/effect_probes'
        found = sorted(p.stem for p in probe_dir.glob('pin_n14_*.json'))
        self.assertEqual(found, sorted(self.EXPECTED_PROBES))
        for name in self.EXPECTED_PROBES:
            sc = probe.load_scenario(probe_dir / f'{name}.json')
            self.assertEqual(sc['move'], name)
            self.assertEqual(sc['expect'], {'exact': True})

    def test_gate_scenarios_match_n5_format_and_meet_20_trigger_floor(self):
        gate_dir = ROOT / 'gpu_engine/pin_gate_scenarios'
        for name, expected_cause in self.EXPECTED_GATE.items():
            sc = probe.load_scenario(gate_dir / f'{name}.json')
            self.assertEqual(sc['move'], name)
            self.assertEqual(sc.get('pin_cause'), expected_cause)
            self.assertIsNone(sc.get('check_group'))
            cases = probe.enumerate_cases(sc)
            self.assertGreaterEqual(len(cases), 20, name)
            if expected_cause == 'equal_speed_switch_in':
                drag_vals = [c['assignment']['drag_tie'] for c in cases]
                self.assertEqual(drag_vals.count(0), drag_vals.count(1), name)
                self.assertGreaterEqual(drag_vals.count(0), 10, name)


if __name__ == '__main__':
    unittest.main()
