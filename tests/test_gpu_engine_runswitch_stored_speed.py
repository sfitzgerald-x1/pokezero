"""runSwitch's speed order is each active's STORED speed, on the simulator and on the engine.

Showdown 24c80eef refreshes a Pokemon's stored speed when the request's choices are committed and when its own
runSwitch is inserted (sim/battle-queue.ts insertChoice, after its EntryHazard and AfterEntryHazard); runSwitch
then sorts every active by that stored speed (sim/battle-actions.ts runSwitch). A later entrant's weather does not
refresh an earlier entrant's stored speed.

The directed case (tests/fixtures/runswitch_stored_speed/swiftswim_drizzle.json): no weather; Selfdestruct knocks
out both leads; Omastar (Swift Swim, raw Speed 146) installs first, then Kyogre (Drizzle, raw Speed 216) sets rain.
The simulator's runSwitch sorts Kyogre (216) ahead of Omastar (146, stored before the rain); recomputing on the
installed state would double Omastar's to 292 and put it first.

Three checks:
* the simulator's own order and stored speeds, read from its runSwitch (a plain Battle at the December root);
* the engine's order: the side whose SwitchIn handlers run first in the batched runSwitch, observed on the real
  step through the Intimidate handler's call order, must be the simulator's first active's side;
* the effect probe: the engine's state equals the simulator's after every step of the scenario.

Needs node, the December (24c80eef) Showdown root and JAX.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
HAS_JAX = bool(importlib.util.find_spec('jax'))
SCENARIO = ROOT / 'tests/fixtures/runswitch_stored_speed/swiftswim_drizzle.json'

SIMULATOR = r'''
const path = require('node:path');
const root = process.argv[1];
const scenario = JSON.parse(require('node:fs').readFileSync(process.argv[2], 'utf8'));
const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {Teams} = require(path.join(root, 'dist/sim/teams.js'));
const team = sets => Teams.pack(sets.map(s => ({
  name: s.species, species: s.species, item: s.item || '', ability: s.ability, moves: s.moves, nature: s.nature || 'Serious',
  gender: '', evs: Object.assign({hp: 85, atk: 85, def: 85, spa: 85, spd: 85, spe: 85}, s.evs || {}),
  ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}, level: s.level || 100,
})));
const battle = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4]});
const sorts = [];
const original = battle.actions.runSwitch;
battle.actions.runSwitch = function (pokemon) {
  const result = original.call(this, pokemon);
  sorts.push({turn: battle.turn, order: battle.speedOrder.map(position => {
    const mon = battle.getAllActive(true).find(p => p.getFieldPositionValue() === position);
    return {side: mon.side.n, species: mon.species.name, stored_speed: mon.speed, effective_speed: mon.getActionSpeed()};
  })});
  return result;
};
battle.setPlayer('p1', {team: team(scenario.teams[0])});
battle.setPlayer('p2', {team: team(scenario.teams[1])});
for (const [a, b] of scenario.script) {
  if (a) battle.choose('p1', a);
  if (b) battle.choose('p2', b);
}
process.stdout.write(JSON.stringify({sorts, weather: battle.field.weather}));
'''


def _root():
    from _showdown_root import engine_showdown_root
    return engine_showdown_root()


@unittest.skipUnless(NODE and HAS_JAX, 'needs node and JAX')
class RunSwitchStoredSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = json.loads(SCENARIO.read_text())
        out = subprocess.run([NODE, '-e', SIMULATOR, str(_root()), str(SCENARIO)], check=True, capture_output=True,
                             text=True, timeout=300).stdout
        cls.simulator = json.loads(out)

    def batched_sort(self):
        """The simulator's runSwitch at the forced double replacement (the one sorting both entrants)."""
        sorts = [s for s in self.simulator['sorts'] if s['turn'] == 1 and {m['species'] for m in s['order']} == {'Omastar', 'Kyogre'}]
        self.assertEqual(len(sorts), 1, self.simulator['sorts'])
        return sorts[0]['order']

    def test_the_simulator_sorts_by_stored_speed(self):
        order = self.batched_sort()
        self.assertEqual(self.simulator['weather'], 'raindance')
        self.assertEqual([m['species'] for m in order], ['Kyogre', 'Omastar'])
        omastar = next(m for m in order if m['species'] == 'Omastar')
        kyogre = next(m for m in order if m['species'] == 'Kyogre')
        # the stored speed predates the rain; the effective speed under rain would have sorted Omastar first
        self.assertLess(omastar['stored_speed'], kyogre['stored_speed'])
        self.assertGreater(omastar['effective_speed'], kyogre['stored_speed'])

    def test_the_engine_runs_the_simulators_first_active_first(self):
        import jax
        from gpu_engine import entry as arrival, effect_probe as probe, team_pool
        calls = []
        original = arrival.run_switch_intimidate

        def recording(state, side, entry, *args, eligible=None, **kwargs):
            jax.debug.callback(lambda s, e: calls.append((int(s[0]), bool(e[0]))), side, eligible, ordered=True)
            return original(state, side, entry, *args, eligible=eligible, **kwargs)

        root = _root()
        with tempfile.TemporaryDirectory(prefix='runswitch-speed-') as tmp:
            pool = Path(tmp) / 'pool.npz'
            team_pool.generate(pool, teams=2, seed_start=651000000, node=NODE, showdown_root=root,
                               source_commit_label='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7')
            metadata, _ = probe.load_pool(pool, None)
            arrival.run_switch_intimidate = recording
            try:
                engine = probe.Engine(metadata, lanes=1)
                prep = probe.Showdown(NODE, str(root))
                try:
                    scenario = probe.load_scenario(SCENARIO)
                    prepared = prep.ask(cmd='prepare', teams=scenario['teams'])
                    engine.explicit_genders = prepared.get('genders')
                    case = probe.enumerate_cases(scenario)[0]
                    state = engine.start(prepared['rows'], initial_ties=[probe.step_inputs(scenario, case, 0)[1]['initial_tie']])
                    import numpy as np
                    for step, choices in enumerate(scenario['script']):
                        active = np.asarray(state.active)
                        actions = [[probe.engine_action(choices[s], int(active[0, s])) for s in range(2)]]
                        tape, aux = probe.step_inputs(scenario, case, step)
                        del calls[:]
                        state = engine.advance(state, actions, [tape], [aux]).state
                        jax.effects_barrier()
                        if step == 1:
                            replacement_calls = list(calls)
                finally:
                    prep.close()
            finally:
                arrival.run_switch_intimidate = original
        entered = [side for side, eligible in replacement_calls if eligible]
        self.assertEqual(len(entered), 2, replacement_calls)
        first = next(m for m in self.batched_sort())
        self.assertEqual(entered[0], first['side'], (replacement_calls, self.batched_sort()))

    def test_the_engine_equals_the_simulator_on_every_step(self):
        from gpu_engine import effect_probe as probe, team_pool
        root = _root()
        with tempfile.TemporaryDirectory(prefix='runswitch-speed-probe-') as tmp:
            pool = Path(tmp) / 'pool.npz'
            team_pool.generate(pool, teams=2, seed_start=652000000, node=NODE, showdown_root=root,
                               source_commit_label='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7')
            metadata, _ = probe.load_pool(pool, None)
            engine = probe.Engine(metadata, lanes=1)
            showdown = probe.Showdown(NODE, str(root))
            try:
                result = probe.run_scenario(probe.load_scenario(SCENARIO), engine, showdown, metadata)
            finally:
                showdown.close()
        self.assertTrue(result['expectation_met'], json.dumps(result, default=str)[:4000])


if __name__ == '__main__':
    unittest.main()
