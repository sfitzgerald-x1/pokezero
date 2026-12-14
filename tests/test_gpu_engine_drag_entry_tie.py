"""Direct Showdown oracle tests for the coupled drag_entry_tie role and N14 probe/gate catalog.

Verifies gpu_engine/chance_hooks.cjs against Showdown 24c80eef (sim/battle-actions.ts:208,235;
sim/pokemon.ts:525,1440; data/mods/gen3/scripts.ts:36-46):
- Roar and Whirlwind dragging in an equal-raw-Speed Pokemon trigger runSwitch -> speedSort(allActive)
  IMMEDIATELY before updateSpeed(), coupling as drag_entry_tie (entry_ties[1] on ordinary turns,
  draws[1][10] on resumed turns) followed by an audited INERT_EACH_EVENT_TIE on Update.
- Because Pokemon#clearVolatile -> setSpecies sets pokemon.speed = pokemon.storedStats.spe, this
  applies to BOTH returning AND fresh entrants whenever raw reset Speed equals the phazer's Speed,
  even when effective Speed differs:
    1. a paralysed returning mon (raw 96, effective 24);
    2. a fresh Quick Claw mon with battle.quickClawRoll forced true (raw 96, effective 65535;
       then refused at Battle.endTurn with SPIKE_UNRESOLVED:QUICK_CLAW once active);
    3. a fresh entrant with unequal effective Speed (Swift Swim in Rain: raw 96, effective 192;
       Macho Brace: raw 96, effective 48) or a returning mon whose prior Speed stage was cleared.
- Same-turn coordination with N1's entry_tie:0 (both non-resuming voluntary equal-Speed switch
  + Roar, and resuming Baton Pass equal-Speed replacement + Roar) has zero coordinate collision.
- An unmatched simulator speedSort shuffle with no engine role stops UNRESOLVED (TIE_ORDER);
  legacy v3 tapes refuse drag_entry_tie (ENTRY_PHASE_ABSENT); unequal raw Speed does not tie.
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
const FIXED_GENDER = {
  Blissey: 'F', Starmie: 'N', Metagross: 'N', Magneton: 'N', Electrode: 'N', Porygon2: 'N', Kyogre: 'N',
};
const mon = (species, ability, moves, {level = 75, item = '', speEv = 85, nature = 'Hardy'} = {}) => ({
  species, ability, gender: FIXED_GENDER[species] || 'M', moves, level, item, nature,
  evs: {hp: 85, atk: 85, def: 85, spa: 85, spd: 85, spe: speEv},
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
    p1Speed: b.sides[0].active[0].speed,
    p2Speed: b.sides[1].active[0].speed,
    p2RawSpeed: b.sides[1].active[0].storedStats.spe,
    p2Active: b.sides[1].active[0].species.id,
  };
}

const snorlax96 = (moves, extra = {}) =>
  mon('Snorlax', 'Immunity', moves, {level: 100, speEv: 0, nature: 'Serious', ...extra});

const out = {
  direct: [], vol_plus_drag: [], resumed_baton: [],
  fresh_equal: [], unequal_raw: null,
  paralysed_returning: [], quick_claw_forced: [],
  fresh_swiftswim: [], fresh_machobrace: [], cleared_stage: [],
  unmatched_shuffle: null, legacy_v3: null,
};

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

// 4. Fresh never-active equal-raw-Speed entrant DOES tie (setSpecies sets .speed = storedStats.spe);
//    unequal raw Speed (96 vs 97) does NOT tie.
for (const bit of [0, 1]) {
  const b = startBattle(
    [snorlax96(['splash', 'roar'])],
    [mon('Shuckle', 'Sturdy', ['splash']), snorlax96(['splash'])]
  );
  out.fresh_equal.push({bit, ...step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: bit, drawTie: 1 - bit}))});
}
{
  const b = startBattle(
    [snorlax96(['splash', 'roar'])],
    [mon('Shuckle', 'Sturdy', ['splash']), snorlax96(['splash'], {speEv: 4})]  // raw Speed 97 != 96
  );
  out.unequal_raw = step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: 1}));
}

// 5. Captain audit Case 1: paralysed returning 96-Speed Snorlax (effective 24, raw 96).
for (const bit of [0, 1]) {
  const b = startBattle(
    [mon('Blissey', 'Natural Cure', ['thunderwave', 'splash']), snorlax96(['splash', 'roar'])],
    [snorlax96(['splash']), mon('Shuckle', 'Sturdy', ['splash'])]
  );
  assert.equal(step(b, 'move 1', 'move 1', makeTape(6)).error, null);
  assert.equal(step(b, 'switch 2', 'switch 2', makeTape(6)).error, null);
  const r = step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: bit, drawTie: 1 - bit}));
  out.paralysed_returning.push({bit, ...r});
}

// 6. Captain audit Case 2: fresh 96-Speed Quick Claw Snorlax with battle.quickClawRoll forced true (24 cases: 12/12).
// Since the bench Quick Claw fix, a Quick Claw holder anywhere in the party makes the battle-start end-of-turn roll
// unresolved: the battle refuses to start under the coupled tape (fail closed). The raw-Speed tie for this case was
// measured against the simulator alone (no tape) when the case was added; under the tape it can only refuse.
for (let i = 0; i < 24; i++) {
  const bit = i % 2;
  let error = null; events = [];
  try {
    startBattle(
      [snorlax96(['splash', 'roar'])],
      [mon('Shuckle', 'Sturdy', ['splash']), snorlax96(['splash'], {item: 'Quick Claw'})]
    );
  } catch (e) { error = String(e && e.message || e); }
  out.quick_claw_forced.push({bit, error, events: events.slice()});
}

// 7. Captain audit Case 3: fresh equal-raw-Speed (96) unequal-effective-Speed entrants:
//    (a) Swift Swim Omastar in Rain (effective 192), (b) Macho Brace Snorlax (effective 48),
//    (c) returning Agility Metagross (previously +2 Spe = 192, cleared to raw 96).
for (const bit of [0, 1]) {
  const b = startBattle(
    [mon('Kyogre', 'Drizzle', ['splash']), snorlax96(['splash', 'roar'])],
    [mon('Shuckle', 'Sturdy', ['splash']),
     mon('Omastar', 'Swift Swim', ['splash'], {level: 65, speEv: 0, nature: 'Serious'})]
  );
  assert.equal(step(b, 'switch 2', 'move 1', makeTape(6)).error, null);
  out.fresh_swiftswim.push({bit, ...step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: bit, drawTie: 1 - bit}))});
}
for (const bit of [0, 1]) {
  const b = startBattle(
    [snorlax96(['splash', 'roar'])],
    [mon('Shuckle', 'Sturdy', ['splash']), snorlax96(['splash'], {item: 'Macho Brace'})]
  );
  out.fresh_machobrace.push({bit, ...step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: bit, drawTie: 1 - bit}))});
}
for (const bit of [0, 1]) {
  const b = startBattle(
    [mon('Shuckle', 'Sturdy', ['splash']), snorlax96(['splash', 'roar'])],
    [mon('Metagross', 'Clear Body', ['agility', 'splash'], {level: 52, speEv: 20, nature: 'Serious'}),
     mon('Shuckle', 'Sturdy', ['splash'])]
  );
  assert.equal(step(b, 'move 1', 'move 1', makeTape(6)).error, null);
  assert.equal(step(b, 'switch 2', 'switch 2', makeTape(6)).error, null);
  out.cleared_stage.push({bit, ...step(b, 'move 2', 'move 1', makeTape(6, {entryTie1: bit, drawTie: 1 - bit}))});
}

// 8. Harness behavior on an unmatched simulator shuffle (must stop UNRESOLVED:TIE_ORDER, never silent).
{
  const b = startBattle([snorlax96(['splash'])], [snorlax96(['splash'])]);
  events = []; tape = makeTape(6); let error = null;
  try { b.speedSort([{speed: 96, choice: 'synthetic_a'}, {speed: 96, choice: 'synthetic_b'}]); }
  catch (e) { error = e.message; }
  finally { tape = null; }
  out.unmatched_shuffle = {error, events: events.slice()};
}

// 9. Legacy v3 tape (no entry_ties/resuming) refuses drag_entry_tie.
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

    def _assert_drag_tie(self, r, bit, *, expected_updates):
        drag = [e for e in r['events'] if e['kind'] == 'COUPLED' and e['role'] == 'drag_entry_tie']
        upd = [e for e in r['events'] if e['kind'] == 'INERT_EACH_EVENT_TIE' and e.get('event') == 'Update']
        self.assertEqual([(e['side'], e['raw']) for e in drag], [(0, bit)])
        self.assertEqual(len(upd), expected_updates, r['events'])
        self.assertEqual(r['speedOrder'], [bit, 1 - bit])

    def test_roar_and_whirlwind_equal_speed_drag_couples_drag_entry_tie_both_orders(self):
        self.assertEqual(len(self.out['direct']), 4)
        for r in self.out['direct']:
            with self.subTest(move=r['move'], bit=r['bit']):
                self.assertIsNone(r['error'], r)
                # Equal-Speed leads tie on Turn-2's pre-switch Update plus post-drag & residual Updates.
                self._assert_drag_tie(r, r['bit'], expected_updates=3)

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

    def test_fresh_equal_raw_speed_ties_and_unequal_raw_speed_does_not(self):
        for r in self.out['fresh_equal']:
            with self.subTest(bit=r['bit']):
                self.assertIsNone(r['error'], r)
                self.assertEqual((r['p1Speed'], r['p2RawSpeed'], r['p2Speed']), (96, 96, 96))
                # Equal effective Speed (96 == 96) ties on move Update and residual Update.
                self._assert_drag_tie(r, r['bit'], expected_updates=2)
        un = self.out['unequal_raw']
        self.assertIsNone(un['error'], un)
        self.assertEqual((un['p1Speed'], un['p2RawSpeed'], un['p2Speed']), (96, 97, 97))
        self.assertFalse(any(e.get('role') == 'drag_entry_tie' for e in un['events']))

    def test_captain_audit_case1_paralysed_returning_ties_on_raw_speed(self):
        for r in self.out['paralysed_returning']:
            with self.subTest(bit=r['bit']):
                self.assertIsNone(r['error'], r)
                self.assertEqual((r['p1Speed'], r['p2RawSpeed'], r['p2Speed']), (96, 96, 24))
                # Exactly 2 tied sorts: drag_entry_tie in runSwitch + 1 Update before updateSpeed() sets 24.
                self._assert_drag_tie(r, r['bit'], expected_updates=1)

    def test_captain_audit_case2_quick_claw_holder_refuses_under_the_tape(self):
        rows = self.out['quick_claw_forced']
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(r['bit'] == 0 for r in rows), 12)
        self.assertEqual(sum(r['bit'] == 1 for r in rows), 12)
        for r in rows:
            # A Quick Claw holder in the party (here on the bench) makes the battle-start roll unresolved: fail closed.
            self.assertIsNotNone(r['error'], r)
            self.assertIn('SPIKE_UNRESOLVED', r['error'])
            self.assertTrue(any(e['kind'] == 'UNRESOLVED' for e in r['events']), r)

    def test_captain_audit_case3_unequal_effective_speed_ties_on_raw_speed(self):
        specs = (
            ('fresh_swiftswim', 192, 1),
            ('fresh_machobrace', 48, 1),
            ('cleared_stage', 96, 2),
        )
        for name, expected_eff, expected_upd in specs:
            for r in self.out[name]:
                with self.subTest(case=name, bit=r['bit']):
                    self.assertIsNone(r['error'], r)
                    self.assertEqual((r['p1Speed'], r['p2RawSpeed'], r['p2Speed']), (96, 96, expected_eff))
                    self._assert_drag_tie(r, r['bit'], expected_updates=expected_upd)

    def test_unmatched_shuffle_and_legacy_v3_tape_stop_unresolved(self):
        un = self.out['unmatched_shuffle']
        self.assertIn('SPIKE_UNRESOLVED:TIE_ORDER', un['error'])
        self.assertTrue(any(e['kind'] == 'UNRESOLVED' and e['role'] == 'TIE_ORDER' for e in un['events']))

        legacy = self.out['legacy_v3']
        self.assertIn('SPIKE_UNRESOLVED:ENTRY_PHASE_ABSENT', legacy['error'])
        self.assertTrue(any(e['kind'] == 'UNRESOLVED' and e['role'] == 'ENTRY_PHASE_ABSENT' for e in legacy['events']))


class PinN14ScenarioCatalogTests(unittest.TestCase):
    EXPECTED_PROBES = (
        'pin_n14_df_faster_intimidate_vs_slower_spikes_ko',
        'pin_n14_df_faster_trace_vs_slower_spikes_ko',
        'pin_n14_dragin_equal_speed_cleared_speed_stage',
        'pin_n14_dragin_equal_speed_fresh_swiftswim',
        'pin_n14_dragin_equal_speed_paralysed_returning',
        'pin_n14_dragin_equal_speed_previously_active',
        'pin_n14_dragin_equal_speed_resumed_baton',
        'pin_n14_dragin_equal_speed_same_turn_voluntary_switch',
        'pin_n14_dragin_equal_speed_whirlwind',
    )
    EXPECTED_GATE = {
        'pin_n14_df_faster_intimidate_spikes_ko': 'faster_entrant_ability_on_replacement',
        'pin_n14_df_faster_trace_spikes_ko': 'faster_entrant_ability_on_replacement',
        'pin_n14_dragin_eqspeed_cleared_speed_stage': 'equal_speed_switch_in',
        'pin_n14_dragin_eqspeed_fresh_swiftswim': 'equal_speed_switch_in',
        'pin_n14_dragin_eqspeed_paralysed_returning': 'equal_speed_switch_in',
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
