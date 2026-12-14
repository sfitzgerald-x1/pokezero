"""Tests for PR 2 random-play residue fixes:
1. gpu_engine/fidelity.py: requested_seats() and completion() exclude suspended queued_switch_target >= 0
   during Gen 3 Spikes-KO simultaneous replacement (sim/battle.ts:2917-2928, data/mods/gen3/scripts.ts:16-33).
2. gpu_engine/chance_hooks.cjs: exact INERT_EACH_EVENT_TIE allowlist for WeatherChange with own-holder
   original Gen 3 forecast.onWeatherChange (sim/field.ts:87,97; sim/battle.ts:480-486; data/abilities.ts:1476-1505).
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from _showdown_root import requires_showdown, showdown_root

NODE = os.environ.get('NODE') or shutil.which('node')


WEATHER_CHANGE_SCRIPT = r'''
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
function makeTape() {
  return {
    schema: 'pokezero.gpu_chance_tape.v6',
    nonce: String(++nonce),
    draws: [row(), row()],
    secondary: [99, 99],
    sleep_talk: [0, 0],
    phazing: [0, 0],
    effect: [[15, 0, 0, 0, 1], [15, 0, 0, 0, 1]],
    entry_ties: [0, 0],
    resuming: false,
  };
}
const mon = (species, ability, moves = ['splash', 'raindance', 'sunnyday', 'hail']) => ({
  species, ability, item: 'leftovers', gender: 'M', level: 85, moves,
  evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0},
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
});
const padTeam = lead => [
  lead,
  mon('Blissey', 'Serene Grace'),
  mon('Skarmory', 'Keen Eye'),
  mon('Swampert', 'Torrent'),
  mon('Metagross', 'Clear Body'),
  mon('Starmie', 'Illuminate'),
];
function makeBattle(leadA, leadB) {
  tape = null;
  init = {initial_tie: 0, allow_inert_gender: false};
  try {
    const x = new Battle({formatid: 'gen3customgame@@@sleepclausemod', seed: [1, 2, 3, 4]});
    x.setPlayer('p1', {name: 'p1', team: padTeam(leadA)});
    x.setPlayer('p2', {name: 'p2', team: padTeam(leadB)});
    return x;
  } finally {
    init = null;
  }
}
function snapshot(b) {
  return {
    weather: b.field.weather,
    sides: b.sides.map(s => s.pokemon.map(p => ({
      species: p.species.id,
      types: p.getTypes(),
      hp: p.hp,
      status: p.status,
      ability: p.ability,
      item: p.item,
      boosts: {...p.boosts},
      volatiles: Object.keys(p.volatiles).sort(),
    }))),
  };
}
function controlled(fn) {
  events = [];
  tape = makeTape();
  let error = null;
  try { fn(); } catch (e) { error = e.message; } finally { tape = null; }
  return {error, events: events.slice()};
}

const out = {commutation: [], residual_expiry: [], negative: []};

// 1. Force BOTH orders [0, 1] and [1, 0] plus tied eachEvent('WeatherChange') for:
//    (a) two equal-Speed Forecast holders (Castform vs Castform)
//    (b) Forecast holder on p1 vs non-holder on p2
//    (c) non-holder on p1 vs Forecast holder on p2
const matchups = [
  ['two_forecast', 'Castform', 'Forecast', 'Castform', 'Forecast'],
  ['p1_forecast_vs_nonholder', 'Castform', 'Forecast', 'Politoed', 'Water Absorb'],
  ['nonholder_vs_p2_forecast', 'Politoed', 'Water Absorb', 'Castform', 'Forecast'],
];
const transitions = [
  ['none_to_rain', '', 'raindance', 'castformrainy', 'Water'],
  ['rain_to_sun', 'raindance', 'sunnyday', 'castformsunny', 'Fire'],
  ['sun_to_hail', 'sunnyday', 'hail', 'castformsnowy', 'Ice'],
  ['hail_to_sand', 'hail', 'sandstorm', 'castform', 'Normal'],
  ['rain_to_none', 'raindance', '', 'castform', 'Normal'],
];
for (const [mName, s1, a1, s2, a2] of matchups) {
  for (const [tName, w0, w1, expectSpecies, expectType] of transitions) {
    function runMode(mode) {
      const b = makeBattle(mon(s1, a1), mon(s2, a2));
      if (w0) {
        b.field.weather = w0;
        b.field.weatherState = b.initEffectState({id: w0, duration: 5});
        for (const side of [0, 1]) b.runEvent('WeatherChange', b.sides[side].active[0]);
      }
      for (const s of b.sides) s.active[0].speed = 177;
      b.field.weather = w1;
      b.field.weatherState = w1 ? b.initEffectState({id: w1, duration: 5}) : b.initEffectState({id: ''});
      const r = controlled(() => {
        if (mode === 'tied') b.eachEvent('WeatherChange');
        else for (const side of mode) b.runEvent('WeatherChange', b.sides[side].active[0]);
      });
      return {snap: snapshot(b), ...r};
    }
    const r01 = runMode([0, 1]);
    const r10 = runMode([1, 0]);
    const rTied = runMode('tied');
    out.commutation.push({
      matchup: mName,
      transition: tName,
      expectSpecies,
      expectType,
      r01_error: r01.error,
      r10_error: r10.error,
      tied_error: rTied.error,
      equal_01_10: JSON.stringify(r01.snap) === JSON.stringify(r10.snap),
      equal_tied_01: JSON.stringify(rTied.snap) === JSON.stringify(r01.snap),
      snap: rTied.snap,
      tied_events: rTied.events,
    });
  }
}

// 2. Full battle residual expiry: equal-Speed Politoed vs Castform (and Castform vs Castform) on final turn of Rain Dance
//    (clearWeather -> eachEvent('WeatherChange') right after Leftovers heal_tie).
for (const [label, s1, a1, s2, a2] of [
  ['nonholder_vs_castform', 'Politoed', 'Water Absorb', 'Castform', 'Forecast'],
  ['castform_vs_castform', 'Castform', 'Forecast', 'Castform', 'Forecast'],
]) {
  const b = makeBattle(mon(s1, a1), mon(s2, a2));
  b.field.weather = 'raindance';
  b.field.weatherState = b.initEffectState({id: 'raindance', duration: 1});
  for (const side of [0, 1]) b.runEvent('WeatherChange', b.sides[side].active[0]);
  b.p1.active[0].hp -= 20;
  b.p2.active[0].hp -= 20;
  const r = controlled(() => b.makeChoices('move 1', 'move 1'));
  out.residual_expiry.push({
    label,
    error: r.error,
    events: r.events,
    snap: snapshot(b),
  });
}

// 3. Negative / fail-closed cases: ANY other WeatherChange handler, forged callback,
//    foreign holder, or non-Ability effect MUST stay SPIKE_UNRESOLVED:TIE_ORDER.
const negativeModes = [
  'other_ability_flowergift',
  'other_ability_iceface',
  'other_ability_protosynthesis',
  'forged_forecast_callback',
  'foreign_holder',
  'non_ability_item_named_forecast',
  'synthetic_non_dex_handler',
];
for (const mode of negativeModes) {
  const b = makeBattle(mon('Castform', 'Forecast'), mon('Politoed', 'Water Absorb'));
  for (const s of b.sides) s.active[0].speed = 177;
  const orig = b.findEventHandlers;
  b.findEventHandlers = function(target, eventid, ...rest) {
    const hs = orig.call(this, target, eventid, ...rest);
    if (eventid !== 'WeatherChange' || !hs.length) return hs;
    if (mode === 'other_ability_flowergift') {
      const ab = b.dex.abilities.get('flowergift');
      return hs.map(h => ({...h, effect: ab, callback: ab.onWeatherChange}));
    }
    if (mode === 'other_ability_iceface') {
      const ab = b.dex.abilities.get('iceface');
      return hs.map(h => ({...h, effect: ab, callback: ab.onWeatherChange}));
    }
    if (mode === 'other_ability_protosynthesis') {
      const ab = b.dex.abilities.get('protosynthesis');
      return hs.map(h => ({...h, effect: ab, callback: ab.onWeatherChange}));
    }
    if (mode === 'forged_forecast_callback') {
      return hs.map(h => ({...h, callback() {}}));
    }
    if (mode === 'foreign_holder') {
      return hs.map(h => ({...h, effectHolder: b.sides[1 - target.side.n].active[0]}));
    }
    if (mode === 'non_ability_item_named_forecast') {
      return hs.map(h => ({...h, effect: {...h.effect, effectType: 'Item'}}));
    }
    return hs.map(h => ({...h, effect: {id: 'customwc', effectType: 'Condition'}, callback() {}}));
  };
  const r = controlled(() => b.eachEvent('WeatherChange'));
  out.negative.push({mode, error: r.error, events: r.events});
}

process.stdout.write(JSON.stringify(out));
'''


@requires_showdown()
@unittest.skipUnless(NODE, 'requires node')
class WeatherChangeInertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = json.loads(subprocess.check_output(
            [NODE, '-e', WEATHER_CHANGE_SCRIPT, str(showdown_root()), str(ROOT / 'gpu_engine/chance_hooks.cjs')],
            text=True,
        ))

    def test_weather_change_forecast_commutes_both_orders_and_audits_inert(self):
        self.assertEqual(len(self.out['commutation']), 15)
        for row in self.out['commutation']:
            with self.subTest(matchup=row['matchup'], transition=row['transition']):
                self.assertIsNone(row['r01_error'], row)
                self.assertIsNone(row['r10_error'], row)
                self.assertIsNone(row['tied_error'], row)
                self.assertTrue(row['equal_01_10'], 'forced [0,1] and [1,0] must have 0 state difference')
                self.assertTrue(row['equal_tied_01'], 'tied eachEvent must match forced [0,1]')
                wc = [
                    e for e in row['tied_events']
                    if e.get('kind') == 'INERT_EACH_EVENT_TIE' and e.get('event') == 'WeatherChange'
                ]
                self.assertEqual(len(wc), 1, row['tied_events'])
                self.assertTrue(wc[0]['own_holder'])
                for side_idx, side_mons in enumerate(row['snap']['sides']):
                    active = side_mons[0]
                    if active['ability'] == 'forecast':
                        self.assertEqual(active['species'], row['expectSpecies'])
                        self.assertEqual(active['types'], [row['expectType']])
        for row in self.out['residual_expiry']:
            with self.subTest(residual=row['label']):
                self.assertIsNone(row['error'], row)
                self.assertEqual(row['snap']['weather'], '')
                wc = [
                    e for e in row['events']
                    if e.get('kind') == 'INERT_EACH_EVENT_TIE' and e.get('event') == 'WeatherChange'
                ]
                self.assertEqual(len(wc), 1, row['events'])
                self.assertTrue(wc[0]['own_holder'])
                for side_mons in row['snap']['sides']:
                    if side_mons[0]['ability'] == 'forecast':
                        self.assertEqual(side_mons[0]['species'], 'castform')
                        self.assertEqual(side_mons[0]['types'], ['Normal'])

    def test_weather_change_non_forecast_or_forged_stays_unresolved(self):
        self.assertEqual(len(self.out['negative']), 7)
        for row in self.out['negative']:
            with self.subTest(mode=row['mode']):
                self.assertIsNotNone(row['error'], f'{row["mode"]} must stay UNRESOLVED')
                self.assertIn('SPIKE_UNRESOLVED:TIE_ORDER', row['error'])
                self.assertTrue(
                    any(e.get('kind') == 'UNRESOLVED' and e.get('role') == 'TIE_ORDER' for e in row['events']),
                    row['events'],
                )
                self.assertFalse(
                    any(e.get('kind') == 'INERT_EACH_EVENT_TIE' for e in row['events']),
                    row['events'],
                )


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class FidelitySuspendedSwitchRequestTests(unittest.TestCase):
    def test_fidelity_requested_seats_excludes_suspended_queued_switch(self):
        from types import SimpleNamespace
        import jax.numpy as j
        from gpu_engine.fidelity import requested_seats
        from gpu_engine.state import empty_state

        # Double faint: both actives at 0 HP; p1 fainted to Spikes so p1 is requested while p2's
        # instaswitch to slot 5 stays queued (queued_switch_target = [-1, 5]).
        s = empty_state(1)._replace(
            hp=j.full((1, 2, 6), 100).at[0, 0, 0].set(0).at[0, 1, 0].set(0),
            forced_switch=j.array([[True, False]]),
            queued_switch_target=j.array([[-1, 5]], j.int32),
            pending_residual=j.array([True]),
            done=j.array([False]),
        )
        self.assertEqual(requested_seats(s).tolist(), [True, False])

        # Symmetric case: p1 suspended in queued_switch_target, p2 requested.
        s_sym = s._replace(
            forced_switch=j.array([[False, True]]),
            queued_switch_target=j.array([[3, -1]], j.int32),
        )
        self.assertEqual(requested_seats(s_sym).tolist(), [False, True])

        # Neither suspended (both fainted, no queued_switch_target): both requested.
        s_both = s._replace(
            forced_switch=j.array([[True, True]]),
            queued_switch_target=j.array([[-1, -1]], j.int32),
        )
        self.assertEqual(requested_seats(s_both).tolist(), [True, True])

        # Done battle: neither requested even with queued_switch_target.
        self.assertEqual(requested_seats(s._replace(done=j.array([True]))).tolist(), [False, False])

        # Legacy state carrier without queued_switch_target attribute remains supported.
        legacy = SimpleNamespace(
            hp=s_both.hp,
            active=s_both.active,
            forced_switch=s_both.forced_switch,
            done=s_both.done,
        )
        self.assertEqual(requested_seats(legacy).tolist(), [True, True])

    def test_fidelity_completion_refuses_queued_switch_boundary(self):
        import jax.numpy as j
        from gpu_engine.fidelity import completion
        from gpu_engine.state import empty_state

        s = empty_state(1)._replace(
            hp=j.full((1, 2, 6), 100),
            done=j.array([False]),
            turn=j.array([20]),
            pending_residual=j.array([False]),
            forced_switch=j.array([[False, False]]),
            queued_switch_target=j.array([[-1, 4]], j.int32),
        )
        self.assertIsNone(completion(s, None, turn_cap=20)[0])
        self.assertEqual(
            completion(s._replace(queued_switch_target=j.array([[-1, -1]], j.int32)), None, turn_cap=20)[0],
            'MATCHED_THROUGH_TURN20',
        )

    @requires_showdown()
    @unittest.skipUnless(NODE, 'requires node')
    def test_fidelity_reference_actions_matches_showdown_on_spikes_ko_suspension(self):
        """End-to-end Showdown 24c80eef + fidelity.reference_actions check on a Spikes-KO suspension."""
        import random
        import jax
        import jax.numpy as j
        from gpu_engine import fidelity as F
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        from pokezero.env import BattleStartOverride
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        from pokezero.observation import ObservationFeatureMasks

        sd = showdown_root()
        gen3_scripts = (sd / 'dist/data/mods/gen3/scripts.js')
        if not gen3_scripts.exists() or 'checkFainted' not in gen3_scripts.read_text():
            self.skipTest('requires Showdown target with Gen 3 checkFaintedAfterSwitch (24c80eef)')

        p1_sets = [
            {'species': 'Electrode', 'ability': 'Soundproof', 'moves': ['splash', 'protect', 'thunderbolt', 'explosion'], 'level': 85},
            {'species': 'Shedinja', 'ability': 'Wonder Guard', 'moves': ['splash', 'protect', 'shadowball', 'swordsdance'], 'level': 85},
            {'species': 'Starmie', 'ability': 'Illuminate', 'moves': ['surf', 'splash', 'recover', 'protect'], 'level': 80},
            {'species': 'Blissey', 'ability': 'Serene Grace', 'moves': ['splash', 'softboiled', 'protect', 'seismictoss'], 'level': 80},
            {'species': 'Skarmory', 'ability': 'Keen Eye', 'moves': ['splash', 'protect', 'spikes', 'drillpeck'], 'level': 80},
            {'species': 'Swampert', 'ability': 'Torrent', 'moves': ['splash', 'protect', 'surf', 'earthquake'], 'level': 80},
        ]
        p2_sets = [
            {'species': 'Forretress', 'ability': 'Sturdy', 'moves': ['spikes', 'explosion', 'splash', 'protect'], 'level': 70},
            {'species': 'Snorlax', 'ability': 'Thick Fat', 'moves': ['splash', 'protect', 'bodyslam', 'earthquake'], 'level': 80},
            {'species': 'Starmie', 'ability': 'Illuminate', 'moves': ['splash', 'surf', 'recover', 'protect'], 'level': 80},
            {'species': 'Blissey', 'ability': 'Serene Grace', 'moves': ['splash', 'softboiled', 'protect', 'seismictoss'], 'level': 80},
            {'species': 'Skarmory', 'ability': 'Keen Eye', 'moves': ['splash', 'protect', 'spikes', 'drillpeck'], 'level': 80},
            {'species': 'Swampert', 'ability': 'Torrent', 'moves': ['splash', 'protect', 'surf', 'earthquake'], 'level': 80},
        ]
        pack_code = (
            "const {Teams}=require(process.argv[1]+'/dist/sim/teams.js');"
            "const teams=JSON.parse(process.argv[2]);"
            "process.stdout.write(JSON.stringify(teams.map(t=>Teams.pack(t))));"
        )
        packed_p1, packed_p2 = json.loads(subprocess.check_output(
            [NODE, '-e', pack_code, str(sd), json.dumps([p1_sets, p2_sets])], text=True,
        ))
        env = LocalShowdownEnv(LocalShowdownConfig(
            showdown_root=sd, node_binary=NODE,
            feature_masks=ObservationFeatureMasks(transition_token_budget=0),
        ))
        try:
            env.reset_with_start_override(
                seed=777,
                start_override=BattleStartOverride(
                    player_teams={'p1': packed_p1, 'p2': packed_p2},
                    format_id='gen3customgame@@@sleepclausemod',
                    observation_format_id='gen3customgame',
                ),
            )
            # Turn 1: p1 splash (0), p2 spikes (0)
            env.step({'p1': 0, 'p2': 0})
            # Turn 2: p1 splash (0), p2 explosion (1) -> double faint
            env.step({'p1': 0, 'p2': 1})
            self.assertEqual(set(env.requested_players()), {'p1', 'p2'})
            # Simultaneous replacement: p1 -> Shedinja (slot 1 -> action 4), p2 -> Snorlax (slot 1 -> action 4)
            env.step({'p1': 4, 'p2': 4})
            # Showdown 24c80eef: Shedinja faints to Spikes -> requests ONLY p1 while p2's Snorlax stays queued.
            self.assertEqual(set(env.requested_players()), {'p1'})

            # Build matching BattleState at this exact suspended boundary:
            # p1 active = slot 1 (Shedinja, 0 HP, forced), p2 active = slot 0 (Forretress, 0 HP, queued_switch_target=1).
            vocab_moves = ['_none', 'splash', 'protect', 'thunderbolt', 'explosion', 'shadowball', 'swordsdance',
                           'surf', 'recover', 'softboiled', 'seismictoss', 'spikes', 'drillpeck', 'earthquake', 'bodyslam']
            vocab = {'moves': vocab_moves}
            original = [[F.toid(m['species']) for m in p1_sets], [F.toid(m['species']) for m in p2_sets]]
            s = empty_state(1)._replace(
                active=j.array([[1, 0]], j.int32),
                hp=j.full((1, 2, 6), 200, j.int32).at[0, 0, 0].set(0).at[0, 0, 1].set(0).at[0, 1, 0].set(0),
                max_hp=j.full((1, 2, 6), 200, j.int32),
                moves=j.ones((1, 2, 6, 4), j.int32),
                pp=j.full((1, 2, 6, 4), 16, j.int32),
                forced_switch=j.array([[True, False]]),
                queued_switch_target=j.array([[-1, 1]], j.int32),
                pending_residual=j.array([True]),
                done=j.array([False]),
            )
            from types import SimpleNamespace
            F.reference_actions.table = SimpleNamespace(combat=None)
            native, gpu_actions, diff, maps = F.reference_actions(
                env, s, env.snapshot(), original, vocab, random.Random(1), choose=False,
            )
            self.assertEqual(diff, [], f'Expected exact agreement on suspended Spikes-KO request, got {diff}')
            self.assertEqual(sorted(maps['p1'].values()), [5, 6, 7, 8])
            self.assertEqual(maps['p2'], {})
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
