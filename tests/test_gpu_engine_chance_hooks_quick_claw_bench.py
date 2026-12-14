"""Regression test: a Quick Claw holder on the bench makes Battle.endTurn's roll unresolved, not inert.

Battle.endTurn sets quickClawRoll at the end of turn t; on turn t+1, getActionSpeed
(data/mods/gen3/scripts.ts:43-45) reads it for any Quick Claw holder that acts, including
one that enters from the bench. Under the old active-only check, Shedinja (1 HP, Spe 90,
Quick Claw on the bench) audited INERT_QUICK_CLAW_ROLL on turns 0..4 and flipped Turn 5's
Leech Seed residual outcome (Snorlax 0 HP / Shedinja 1 HP vs Snorlax 58 HP / Shedinja 0 HP)
without raising UNRESOLVED:QUICK_CLAW.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from _showdown_root import engine_showdown_root
from gpu_engine import effect_probe as probe
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
ZERO_EVS = {'hp': 0, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0}
FULL_IVS = {'hp': 31, 'atk': 31, 'def': 31, 'spa': 31, 'spd': 31, 'spe': 31}


def _mon(species, ability, moves, *, level=100, item='', gender='M', spe_iv=31):
    ivs = dict(FULL_IVS)
    ivs['spe'] = spe_iv
    return {
        'species': species, 'level': level, 'ability': ability, 'item': item,
        'nature': 'Serious', 'gender': gender, 'evs': dict(ZERO_EVS), 'ivs': ivs,
        'moves': list(moves),
    }


def shedinja_leechseed_scenario(bench_item='Quick Claw'):
    """5-step SHEDINJA_LEECHSEED scenario: Shedinja starts on p2's bench and enters only on step 4."""
    fill = [
        _mon('Starmie', 'Illuminate', ('splash', 'surf', 'recover', 'protect'), level=75, gender='N'),
        _mon('Skarmory', 'Keen Eye', ('splash', 'spikes', 'peck', 'protect'), level=75),
        _mon('Swampert', 'Torrent', ('splash', 'surf', 'earthquake', 'protect'), level=75),
        _mon('Metagross', 'Clear Body', ('splash', 'meteormash', 'earthquake', 'protect'), level=75, gender='N'),
    ]
    return {
        'schema': probe.SCENARIO_SCHEMA,
        'move': 'pin_n16_inert_qc_bench_shedinja_leechseed',
        'format': probe.SLEEP_CLAUSE_FORMAT,
        'seed': [1, 2, 3, 4],
        'teams': [
            [
                _mon('Snorlax', 'Immunity', ('leechseed', 'splash', 'tackle', 'protect')),
                _mon('Snorlax', 'Immunity', ('splash', 'roar', 'whirlwind', 'bodyslam')),
                *fill,
            ],
            [
                _mon('Alakazam', 'Synchronize', ('leechseed', 'seismictoss', 'splash', 'protect'), level=88),
                _mon('Shedinja', 'Wonder Guard', ('splash', 'tackle', 'protect', 'scratch'),
                     item=bench_item, gender='N', spe_iv=5),
                *fill,
            ],
        ],
        'script': [
            ['move 2', 'move 1'],
            ['move 2', 'move 2'],
            ['move 2', 'move 2'],
            ['move 2', 'move 3'],
            ['move 1', 'switch 2'],
        ],
        'axes': [],
        'expect': {'exact': True},
    }


TURN_CHECK_SCRIPT = r'''
const path = require('node:path');
const [root, hooksPath, benchItem] = process.argv.slice(1);
const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {PRNG} = require(path.join(root, 'dist/sim/prng.js'));

let tape = null, events = [], initCfg = null, nonce = 0;
require(hooksPath).install(
  Battle, PRNG, () => tape, e => events.push(e), () => initCfg,
  path.join(root, 'dist/sim/pokemon.js'),
);

const ZERO_EVS = {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0};
const FULL_IVS = {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31};
const mk = (species, ability, moves, o = {}) => ({
  species, ability, moves, level: o.level || 100, item: o.item || '',
  nature: 'Serious', gender: o.gender || 'M', evs: {...ZERO_EVS},
  ivs: {...FULL_IVS, ...(o.ivs || {})},
});
const row = () => [0, 99, 99, 0, 15, 0, 0, 0, 0, 0, 0, 0];
const makeTape = () => ({
  schema: 'pokezero.gpu_chance_tape.v6',
  nonce: 'qc:' + (++nonce),
  draws: [row(), row()],
  secondary: [99, 99],
  sleep_talk: [0, 0],
  phazing: [0, 0],
  effect: [[15, 0, 0, 0, 1], [15, 0, 0, 0, 1]],
  entry_ties: [0, 0],
  resuming: false,
});

const t1 = [mk('Snorlax', 'Immunity', ['leechseed', 'splash', 'tackle', 'protect'])];
const t2 = [
  mk('Alakazam', 'Synchronize', ['leechseed', 'seismictoss', 'splash', 'protect'], {level: 88}),
  mk('Shedinja', 'Wonder Guard', ['splash', 'tackle', 'protect', 'scratch'], {item: benchItem, gender: 'N', ivs: {spe: 5}}),
];

// 1. Initial Battle.endTurn under initializing(): bench Quick Claw must NOT audit INERT_QUICK_CLAW_ROLL.
events = [];
initCfg = {allow_inert_gender: true, initial_tie: 0};
const b = new Battle({formatid: 'gen3customgame@@@sleepclausemod', seed: [1, 2, 3, 4]});
b.setPlayer('p1', {name: 'p1', team: structuredClone(t1)});
b.setPlayer('p2', {name: 'p2', team: structuredClone(t2)});
initCfg = null;
const initAudit = events.slice();

// 2. Turn 1 Battle.endTurn under active tape: bench Quick Claw must throw SPIKE_UNRESOLVED:QUICK_CLAW.
events = [];
tape = makeTape();
let turn1Error = null;
try { b.makeChoices('move 2', 'move 1'); } catch (e) { turn1Error = e.message; }
finally { tape = null; }
const turn1Audit = events.slice();

// 3. Turn 4 (step 3) Battle.endTurn — the roll consumed by Turn 5's Shedinja switch-in + Leech Seed:
//    Play turns 1..3 unhooked, then hook Turn 4 with tape active.
const b2 = new Battle({formatid: 'gen3customgame@@@sleepclausemod', seed: [1, 2, 3, 4]});
b2.setPlayer('p1', {name: 'p1', team: structuredClone(t1)});
b2.setPlayer('p2', {name: 'p2', team: structuredClone(t2)});
b2.makeChoices('move 2', 'move 1');
b2.makeChoices('move 2', 'move 2');
b2.makeChoices('move 2', 'move 2');
events = [];
tape = makeTape();
let turn4Error = null;
try { b2.makeChoices('move 2', 'move 3'); } catch (e) { turn4Error = e.message; }
finally { tape = null; }
const turn4Audit = events.slice();

process.stdout.write(JSON.stringify({initAudit, turn1Error, turn1Audit, turn4Error, turn4Audit}));
'''


@unittest.skipUnless(NODE, 'requires node')
class BenchQuickClawUnresolvedTests(unittest.TestCase):
    def _run_js(self, bench_item):
        out = subprocess.check_output(
            [NODE, '-e', TURN_CHECK_SCRIPT, str(engine_showdown_root()),
             str(ROOT / 'gpu_engine/chance_hooks.cjs'), bench_item],
            text=True,
        )
        return json.loads(out)

    def test_bench_quick_claw_stops_unresolved_at_initial_and_turn_endturn(self):
        r = self._run_js('Quick Claw')
        # Battle start endTurn: must NOT classify bench Quick Claw as inert.
        self.assertFalse(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in r['initAudit']), r['initAudit'])
        self.assertTrue(any(e['kind'] == 'INITIAL_RANDOM' for e in r['initAudit']), r['initAudit'])
        # Turn 1 and Turn 4 (the exact roll that flips Turn 5's Leech Seed outcome):
        for label, err, audit in (
            ('turn1', r['turn1Error'], r['turn1Audit']),
            ('turn4', r['turn4Error'], r['turn4Audit']),
        ):
            with self.subTest(turn=label):
                self.assertEqual(err, 'SPIKE_UNRESOLVED:QUICK_CLAW')
                self.assertTrue(any(e['kind'] == 'UNRESOLVED' and e.get('role') == 'QUICK_CLAW' for e in audit), audit)
                self.assertFalse(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in audit), audit)

    def test_effect_probe_shedinja_leechseed_stops_unresolved_not_exact(self):
        sc = shedinja_leechseed_scenario('Quick Claw')
        sd = probe.Showdown(NODE, str(engine_showdown_root()))
        try:
            prep = sd.ask(cmd='prepare', teams=sc['teams'])
            started = sd.ask(cmd='start', format=sc['format'], seed=sc['seed'],
                             cases=1, sets=prep['sets'], initial_ties=[0])
            self.assertFalse(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in started['audit']), started['audit'])
            self.assertTrue(any(e['kind'] == 'INITIAL_RANDOM' for e in started['audit']), started['audit'])
            # Stepping with Shedinja still on the bench must also stop UNRESOLVED:QUICK_CLAW on step 0.
            body, aux = probe.step_inputs(sc, {'case_id': 'base', 'assignment': {}}, 0)
            tape = dict(schema=probe.TAPE_SCHEMA, nonce='qc_probe:0:0', **body,
                        entry_ties=list(aux['entry_ties']), resuming=False)
            reply = sd.ask(cmd='step', tapes=[tape], choices=[sc['script'][0]], live=[True])
            res = reply['results'][0]
            self.assertEqual(res['error'], 'SPIKE_UNRESOLVED:QUICK_CLAW')
            self.assertTrue(
                any(e['kind'] == 'UNRESOLVED' and e.get('role') == 'QUICK_CLAW' for e in res['audit']),
                res['audit'],
            )
            self.assertFalse(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in res['audit']), res['audit'])
        finally:
            sd.close()

    def test_no_quick_claw_on_either_side_remains_inert(self):
        r = self._run_js('')
        self.assertTrue(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in r['initAudit']), r['initAudit'])
        self.assertFalse(any(e['kind'] == 'INITIAL_RANDOM' for e in r['initAudit']), r['initAudit'])
        self.assertIsNone(r['turn1Error'])
        self.assertTrue(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in r['turn1Audit']), r['turn1Audit'])
        self.assertIsNone(r['turn4Error'])
        self.assertTrue(any(e['kind'] == 'INERT_QUICK_CLAW_ROLL' for e in r['turn4Audit']), r['turn4Audit'])

    @unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
    def test_full_effect_probe_run_scenario_never_passes_exact_with_bench_quick_claw(self):
        from gpu_engine import team_pool
        sc = shedinja_leechseed_scenario('Quick Claw')
        with tempfile.TemporaryDirectory(prefix='qc-bench-pool-') as tmp:
            pool_path = Path(tmp) / 'pool.npz'
            team_pool.generate(pool_path, teams=2, seed_start=650000000, node=NODE,
                               showdown_root=engine_showdown_root(), source_commit_label=ENGINE_MECHANICS_REVISION)
            metadata, _ = probe.load_pool(pool_path, None)
            engine = probe.Engine(metadata, lanes=2)
            sd = probe.Showdown(NODE, str(engine_showdown_root()))
            try:
                result = probe.run_scenario(sc, engine, sd, metadata)
            finally:
                sd.close()
        self.assertFalse(result['expectation_met'])
        self.assertNotIn('EXACT', result['status_counts'])
        self.assertEqual(result['results'][0]['status'], 'UNRESOLVED_INITIAL_CHANCE')


if __name__ == '__main__':
    unittest.main()
