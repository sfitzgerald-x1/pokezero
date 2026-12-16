"""Request-view legal-action assertion for gpu_engine/fidelity.py, Gen 3 Magnet Pull
control, and request-view / simulator refusal parity tests.

Every scenario asserts its boundary precondition at the first request and runs
against both distinct, revision-verified pinned Showdown roots.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from tests import test_gpu_engine_fidelity_trapped as _trapped_mod
from tests.test_gpu_engine_fidelity_trapped import (
    NODE,
    _build_metadata_and_state,
    _make_filler_team,
    _pack_teams,
    _require_both_pin_roots,
)

# Standalone Node driver that runs exact Showdown Battle instances to verify
# Gen 3 Magnet Pull control and simulator refusal projections
# (mechanical state + PRNG seed equality, 0 public lines, exact
# private choice error, rewritten request, and refused-then-move == direct-move).
_SIM_PROBE_JS = r"""
const {Battle} = require(process.argv[1] + '/dist/sim/battle.js');
const {Teams} = require(process.argv[1] + '/dist/sim/teams.js');
const spec = JSON.parse(process.argv[2]);

function proj(b) {
  return {
    turn: b.turn,
    queue_len: b.queue.list.length,
    prng: b.prng.getSeed(),
    weather: b.field.weather,
    weather_dur: b.field.weatherState && b.field.weatherState.duration || 0,
    sides: b.sides.map(s => ({
      id: s.id,
      sideConditions: Object.keys(s.sideConditions).sort(),
      active_species: s.active[0] ? s.active[0].species.id : null,
      choice_done: s.isChoiceDone(),
      choice_actions: s.choice.actions.map(a => a.choice),
      pokemon: s.pokemon.map(p => ({
        species: p.species.id,
        hp: p.hp,
        maxhp: p.maxhp,
        status: p.status,
        status_time: p.statusState && p.statusState.time || 0,
        volatiles: Object.keys(p.volatiles).sort(),
        moves: p.moveSlots.map(m => [m.id, m.pp, m.maxpp]),
        fainted: p.fainted,
        isActive: p.isActive,
      })),
    })),
  };
}

function makeBattle(formatid, p1, p2, seed) {
  const b = new Battle({formatid, seed: seed || [1, 2, 3, 4]});
  b.setPlayer('p1', {name: 'P1', team: Teams.pack(p1)});
  b.setPlayer('p2', {name: 'P2', team: Teams.pack(p2)});
  return b;
}

if (spec.mode === 'scenario16_matrix') {
  const out = [];
  for (const fmt of spec.formats) {
    for (const sc of spec.scenarios) {
      const b = makeBattle(fmt, sc.p1, sc.p2, [1, 2, 3, 4]);
      const req0 = JSON.parse(JSON.stringify(b.p1.activeRequest));
      const raw0 = b.p1.active[0].trapped;
      const beforeProj = proj(b);
      const logLen0 = b.log.length;
      const accepted = b.p1.choose(sc.p1_choice || 'switch 2');
      const err = b.p1.choice.error || null;
      const req1 = JSON.parse(JSON.stringify(b.p1.activeRequest));
      const afterProj = proj(b);
      out.push({
        format: fmt,
        name: sc.name,
        req0_trapped: req0.active && req0.active[0] ? (req0.active[0].trapped ?? null) : null,
        req0_maybeTrapped: req0.active && req0.active[0] ? (req0.active[0].maybeTrapped ?? null) : null,
        raw0: raw0,
        accepted: accepted,
        error: err,
        req1_trapped: req1.active && req1.active[0] ? (req1.active[0].trapped ?? null) : null,
        req1_maybeTrapped: req1.active && req1.active[0] ? (req1.active[0].maybeTrapped ?? null) : null,
        public_lines_added: b.log.length - logLen0,
        proj_equal: JSON.stringify(beforeProj) === JSON.stringify(afterProj),
      });
    }
  }
  process.stdout.write(JSON.stringify(out));
} else if (spec.mode === 'mutual_refusal') {
  const b = makeBattle(spec.format, spec.p1, spec.p2, [5, 6, 7, 8]);
  const r1_0 = JSON.parse(JSON.stringify(b.p1.activeRequest));
  const r2_0 = JSON.parse(JSON.stringify(b.p2.activeRequest));
  const beforeProj = proj(b);
  const logLen0 = b.log.length;
  const ok1 = b.p1.choose('switch 2');
  const err1 = b.p1.choice.error || null;
  const ok2 = b.p2.choose('switch 2');
  const err2 = b.p2.choice.error || null;
  const r1_1 = JSON.parse(JSON.stringify(b.p1.activeRequest));
  const r2_1 = JSON.parse(JSON.stringify(b.p2.activeRequest));
  const afterProj = proj(b);
  process.stdout.write(JSON.stringify({
    r1_0_maybe: r1_0.active[0].maybeTrapped ?? null,
    r2_0_maybe: r2_0.active[0].maybeTrapped ?? null,
    raw1: b.p1.active[0].trapped,
    raw2: b.p2.active[0].trapped,
    ok1, err1, ok2, err2,
    r1_1_trapped: r1_1.active[0].trapped ?? null,
    r1_1_maybe: r1_1.active[0].maybeTrapped ?? null,
    r2_1_trapped: r2_1.active[0].trapped ?? null,
    r2_1_maybe: r2_1.active[0].maybeTrapped ?? null,
    public_lines_added: b.log.length - logLen0,
    proj_equal: JSON.stringify(beforeProj) === JSON.stringify(afterProj),
  }));
} else if (spec.mode === 'refusal_then_move_equals_direct') {
  // Battle A: p1 tries switch 2 (refused), then submits move 1; p2 submits move 1.
  const ba = makeBattle(spec.format, spec.p1, spec.p2, [9, 10, 11, 12]);
  const aReq0 = JSON.parse(JSON.stringify(ba.p1.activeRequest));
  const aRaw0 = ba.p1.active[0].trapped;
  const aBeforeRefusal = proj(ba);
  const aLog0 = ba.log.length;
  const aSwitchOk = ba.p1.choose('switch 2');
  const aSwitchErr = ba.p1.choice.error || null;
  const aAfterRefusal = proj(ba);
  const aLogAfterRefusal = ba.log.length;
  const aMoveOk = ba.choose('p1', 'move 2');
  const aP2Ok = ba.choose('p2', 'move 1');
  const aFinal = proj(ba);

  // Battle B: direct move 2 (rest) + p2 move 1 (earthquake) from identical seed.
  const bb = makeBattle(spec.format, spec.p1, spec.p2, [9, 10, 11, 12]);
  const bMoveOk = bb.choose('p1', 'move 2');
  const bP2Ok = bb.choose('p2', 'move 1');
  const bFinal = proj(bb);

  process.stdout.write(JSON.stringify({
    a_req0_maybe: aReq0.active[0].maybeTrapped ?? null,
    a_raw0: aRaw0,
    a_switch_ok: aSwitchOk,
    a_switch_err: aSwitchErr,
    refusal_proj_equal: JSON.stringify(aBeforeRefusal) === JSON.stringify(aAfterRefusal),
    refusal_public_lines: aLogAfterRefusal - aLog0,
    moves_ok: Boolean(aMoveOk && aP2Ok && bMoveOk && bP2Ok),
    turn_advanced: aFinal.turn === 2 && bFinal.turn === 2,
    final_equal: JSON.stringify(aFinal) === JSON.stringify(bFinal),
  }));
} else if (spec.mode === 'asymmetric_peer_preserved') {
  // Mutual trap: p2 submits move 2 (splash) first (accepted), p1 tries switch 2 (refused), then p1 submits move 2 (splash).
  const b = makeBattle(spec.format, spec.p1, spec.p2, [13, 14, 15, 16]);
  const okP2 = b.p2.choose('move 2');
  const beforeRefusal = proj(b);
  const logLen0 = b.log.length;
  const okP1Switch = b.p1.choose('switch 2');
  const p1Err = b.p1.choice.error || null;
  const logLenAfterRefusal = b.log.length;
  const afterRefusal = proj(b);
  const peerStillDone = b.p2.isChoiceDone();
  const peerActions = b.p2.choice.actions.map(a => a.choice);
  const okP1Move = b.choose('p1', 'move 2');
  const finalProj = proj(b);
  process.stdout.write(JSON.stringify({
    okP2, okP1Switch, p1Err, peerStillDone, peerActions,
    okP1Move,
    public_lines_added: logLenAfterRefusal - logLen0,
    refusal_proj_equal: JSON.stringify(beforeRefusal) === JSON.stringify(afterRefusal),
    final_turn: finalProj.turn,
  }));
}
"""


def _run_sim_probe(showdown: Path, spec: dict):
    out = subprocess.check_output(
        [NODE, '-e', _SIM_PROBE_JS, str(showdown), json.dumps(spec)],
        text=True,
    )
    return json.loads(out)


def _snorlax():
    return dict(species='Snorlax', ability='Thick Fat', moves=['bodyslam', 'rest'], level=100, gender='M')


def _skarmory():
    return dict(species='Skarmory', ability='Keen Eye', moves=['drillpeck', 'rest'], level=100, gender='M')


def _dugtrio(ability='Arena Trap'):
    return dict(species='Dugtrio', ability=ability, moves=['earthquake', 'splash'], level=100, gender='M')


def _magneton(ability='Magnet Pull'):
    return dict(species='Magneton', ability=ability, moves=['thunderbolt', 'splash'], level=100, gender='N')


def _wobbuffet():
    return dict(species='Wobbuffet', ability='Shadow Tag', moves=['splash', 'encore'], level=100, gender='M')


class RequestViewFidelityTests(unittest.TestCase):
    """Request-view assertion for gpu_engine/fidelity.py and simulator refusal parity."""

    def _open_coupled(self, showdown, p1_team, p2_team, *, format_id='gen3customgame@@@sleepclausemod'):
        from gpu_engine.fidelity import toid

        metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
        original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
        p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
        helper = _trapped_mod.SimulatorTrappedOracleTests()
        temp_ctx, _, control, audit, env = helper._open_coupled_env(
            showdown, state, p1_packed, p2_packed, format_id=format_id,
        )
        return helper, metadata, table, state, original, temp_ctx, control, audit, env

    def test_fidelity_reference_actions_request_view_positive_and_negatives_at_both_pins(self):
        import numpy as np
        from gpu_engine import request_view, state as state_mod, transition
        from gpu_engine.fidelity import native_view, reference_actions

        for pin_label, showdown in _require_both_pin_roots():
            # Hidden Arena Trap & Hidden Magnet Pull positives + under-offer negative.
            for sc_name, p1_lead, p2_lead in (
                ('hidden_arena_trap', _snorlax(), _dugtrio('Arena Trap')),
                ('hidden_magnet_pull', _skarmory(), _magneton('Magnet Pull')),
            ):
                with self.subTest(pin=pin_label, scenario=sc_name):
                    p1_team = _make_filler_team(p1_lead)
                    p2_team = _make_filler_team(p2_lead)
                    _, metadata, table, state, original, temp_ctx, _, _, env = self._open_coupled(
                        showdown, p1_team, p2_team,
                    )
                    try:
                        snap = env.snapshot()
                        req_p1 = snap.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        # Assert precondition at first request.
                        self.assertIs(req_p1.get('maybeTrapped'), True)
                        self.assertIsNot(req_p1.get('trapped'), True)
                        self.assertEqual(parties[0][active[0]]['trapped'], 'hidden')

                        exec_mask = np.asarray(transition.action_mask(state, table))[0, 0]
                        req_mask = np.asarray(request_view.request_mask(state, table))[0, 0]
                        self.assertFalse(bool(exec_mask[4:].any()))
                        self.assertTrue(bool(req_mask[4:].all()))

                        reference_actions.table = table
                        _, _, diff, _ = reference_actions(
                            env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                        )
                        self.assertEqual(diff, [], f'{pin_label}/{sc_name} unexpected diff: {diff}')

                        # Negative 1: if request_mask wrongly dropped hidden-trap switches,
                        # reference_actions flags p1:request_legal_actions while p1:legal_actions stays clean.
                        with patch.object(request_view, 'request_mask', side_effect=transition.action_mask):
                            _, _, bad_diff, _ = reference_actions(
                                env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                            )
                        fields = [d['field'] for d in bad_diff]
                        self.assertIn('p1:request_legal_actions', fields)
                        self.assertNotIn('p1:legal_actions', fields)
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

            # Shadow Tag visible trap positive + over-offer negative.
            with self.subTest(pin=pin_label, scenario='shadow_tag_visible_trap_negative'):
                p1_team = _make_filler_team(_snorlax())
                p2_team = _make_filler_team(_wobbuffet())
                _, metadata, table, state, original, temp_ctx, _, _, env = self._open_coupled(
                    showdown, p1_team, p2_team,
                )
                try:
                    snap = env.snapshot()
                    req_p1 = snap.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                    _, parties, active = native_view(snap, original, metadata['vocabulary'])
                    self.assertIs(req_p1.get('trapped'), True)
                    self.assertIsNot(req_p1.get('maybeTrapped'), True)
                    self.assertIs(parties[0][active[0]]['trapped'], True)

                    reference_actions.table = table
                    _, _, diff, _ = reference_actions(
                        env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                    )
                    self.assertEqual(diff, [])

                    # Negative 2: if request_mask wrongly offered switches under Shadow Tag,
                    # reference_actions flags p1:request_legal_actions while p1:legal_actions stays clean.
                    with patch.object(request_view, 'request_mask', side_effect=lambda st, _tbl: state_mod.legal_actions(st)):
                        _, _, bad_diff, _ = reference_actions(
                            env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                        )
                    fields = [d['field'] for d in bad_diff]
                    self.assertIn('p1:request_legal_actions', fields)
                    self.assertNotIn('p1:legal_actions', fields)
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

    def test_scenario_16_gen3_magnet_pull_control_and_refusal_projections_at_both_pins(self):
        formats = [
            'gen3customgame',
            'gen3customgame@@@sleepclausemod',
            'gen3customgame@@@obtainableabilities',
            'gen3ou',
        ]
        scenarios = [
            {
                'name': 'magneton_sturdy_vs_skarmory',
                'p1': _make_filler_team(_skarmory()),
                'p2': _make_filler_team(_magneton('Sturdy')),
            },
            {
                'name': 'magneton_magnetpull_vs_skarmory',
                'p1': _make_filler_team(_skarmory()),
                'p2': _make_filler_team(_magneton('Magnet Pull')),
            },
            {
                'name': 'dugtrio_sandveil_vs_snorlax',
                'p1': _make_filler_team(_snorlax()),
                'p2': _make_filler_team(_dugtrio('Sand Veil')),
            },
            {
                'name': 'dugtrio_arenatrap_vs_snorlax',
                'p1': _make_filler_team(_snorlax()),
                'p2': _make_filler_team(_dugtrio('Arena Trap')),
            },
        ]
        for pin_label, showdown in _require_both_pin_roots():
            rows = _run_sim_probe(showdown, {'mode': 'scenario16_matrix', 'formats': formats, 'scenarios': scenarios})
            self.assertEqual(len(rows), 16)
            for row in rows:
                with self.subTest(pin=pin_label, format=row['format'], scenario=row['name']):
                    if row['name'] == 'magneton_sturdy_vs_skarmory':
                        # Gen 3 Magnet Pull deletes onFoeMaybeTrapPokemon: NO false alarm in any format.
                        self.assertIsNone(row['req0_trapped'])
                        self.assertIsNone(row['req0_maybeTrapped'])
                        self.assertIs(row['raw0'], False)
                        self.assertIs(row['accepted'], True)
                        self.assertIsNone(row['error'])
                    elif row['name'] == 'dugtrio_sandveil_vs_snorlax':
                        self.assertIsNone(row['req0_trapped'])
                        if row['format'] in ('gen3customgame@@@obtainableabilities', 'gen3ou'):
                            self.assertIs(row['req0_maybeTrapped'], True)
                        else:
                            self.assertIsNone(row['req0_maybeTrapped'])
                        self.assertIs(row['raw0'], False)
                        self.assertIs(row['accepted'], True)
                        self.assertIsNone(row['error'])
                    else:
                        # Real hidden trap: maybeTrapped=True, raw='hidden', switch refused,
                        # rewritten to trapped=True, 0 public lines, full mechanical+PRNG projection equal.
                        self.assertIsNone(row['req0_trapped'])
                        self.assertIs(row['req0_maybeTrapped'], True)
                        self.assertEqual(row['raw0'], 'hidden')
                        self.assertIs(row['accepted'], False)
                        self.assertEqual(row['error'], "Can't switch: The active Pokémon is trapped")
                        self.assertIs(row['req1_trapped'], True)
                        self.assertIsNone(row['req1_maybeTrapped'])
                        self.assertEqual(row['public_lines_added'], 0)
                        self.assertIs(row['proj_equal'], True)

    def test_scenarios_1_to_13_request_view_and_simulator_parity_at_both_pins(self):
        import jax.numpy as jnp
        import numpy as np
        from gpu_engine import request_view, transition
        from gpu_engine.fidelity import native_view, reference_actions

        for pin_label, showdown in _require_both_pin_roots():
            # Scenarios 3, 4, 5, 6: non-trapping abilities & immune targets under sleepclausemod
            # (obtainableabilities / gen3ou maybeTrapped=True false-alarm checks are covered in Scenario 16 above).
            immune_and_false_alarm = [
                ('sc3_dugtrio_sandveil_sleepclause', _snorlax(), _dugtrio('Sand Veil'), 'gen3customgame@@@sleepclausemod', False),
                ('sc4_magneton_sturdy_sleepclause', _skarmory(), _magneton('Sturdy'), 'gen3customgame@@@sleepclausemod', False),
                ('sc5_flying_vs_arena_trap', dict(species='Zapdos', ability='Pressure', moves=['thunderbolt', 'protect'], level=100, gender='N'), _dugtrio('Arena Trap'), 'gen3customgame@@@sleepclausemod', False),
                ('sc5_levitate_vs_arena_trap', dict(species='Gengar', ability='Levitate', moves=['thunderbolt', 'protect'], level=100, gender='M'), _dugtrio('Arena Trap'), 'gen3customgame@@@sleepclausemod', False),
                ('sc6_non_steel_vs_magnet_pull', _snorlax(), _magneton('Magnet Pull'), 'gen3customgame@@@sleepclausemod', False),
            ]
            for name, p1_lead, p2_lead, fmt, expect_maybe in immune_and_false_alarm:
                with self.subTest(pin=pin_label, scenario=name):
                    p1_team = _make_filler_team(p1_lead)
                    p2_team = _make_filler_team(p2_lead)
                    _, metadata, table, state, original, temp_ctx, _, _, env = self._open_coupled(
                        showdown, p1_team, p2_team, format_id=fmt,
                    )
                    try:
                        snap = env.snapshot()
                        req_p1 = snap.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        # Assert precondition at first request.
                        self.assertIs(bool(req_p1.get('maybeTrapped')), expect_maybe)
                        self.assertIsNot(req_p1.get('trapped'), True)
                        self.assertIs(parties[0][active[0]]['trapped'], False)
                        exec_m = np.asarray(transition.action_mask(state, table))[0, 0]
                        req_m = np.asarray(request_view.request_mask(state, table))[0, 0]
                        np.testing.assert_array_equal(req_m, exec_m)
                        self.assertTrue(bool(req_m[4:].all()))
                        reference_actions.table = table
                        _, _, diff, _ = reference_actions(
                            env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                        )
                        self.assertEqual(diff, [])
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

            # Scenario 8: forced replacement opposite hidden Arena Trap (both masks offer all living bench switches).
            with self.subTest(pin=pin_label, scenario='sc8_forced_replacement_vs_arena_trap'):
                p1_team = _make_filler_team(
                    dict(species='Magikarp', ability='Swift Swim', moves=['splash'], level=5, gender='M'),
                    _snorlax(),
                )
                p2_team = _make_filler_team(_dugtrio('Arena Trap'))
                helper, metadata, table, state, original, temp_ctx, control, audit, env = self._open_coupled(
                    showdown, p1_team, p2_team,
                )
                try:
                    snap0 = env.snapshot()
                    self.assertIs(snap0.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('maybeTrapped'), True)
                    state, snap, _ = helper._coupled_step(
                        env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0,
                    )
                    self.assertEqual(snap.bridge_snapshot['boundaryRequests']['p1'].get('forceSwitch'), [True])
                    exec_m = np.asarray(transition.action_mask(state, table))[0, 0]
                    req_m = np.asarray(request_view.request_mask(state, table))[0, 0]
                    np.testing.assert_array_equal(req_m, exec_m)
                    self.assertFalse(bool(req_m[:4].any()))
                    self.assertTrue(bool(req_m[4:].all()))
                    reference_actions.table = table
                    _, _, diff, _ = reference_actions(
                        env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                    )
                    self.assertEqual(diff, [])
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            # Scenario 9: mutual Arena Trap (Dugtrio vs Dugtrio) — both seats shown switches initially,
            # both refused together with 0 public lines & identical mechanical+PRNG projection, shown_mask retry matches.
            with self.subTest(pin=pin_label, scenario='sc9_mutual_arena_trap_simultaneous_refusal'):
                p1_team = _make_filler_team(_dugtrio('Arena Trap'))
                p2_team = _make_filler_team(_dugtrio('Arena Trap'))
                _, metadata, table, state, original, temp_ctx, _, _, env = self._open_coupled(
                    showdown, p1_team, p2_team,
                )
                try:
                    snap = env.snapshot()
                    for side, player in enumerate(('p1', 'p2')):
                        req = snap.bridge_snapshot['boundaryRequests'][player]['active'][0]
                        self.assertIs(req.get('maybeTrapped'), True)
                        self.assertIsNot(req.get('trapped'), True)
                    # shown_mask before refusal shows switches for both; after refusal shows execution mask (no switches).
                    s_before = np.asarray(request_view.shown_mask(state, table, jnp.array([[False, False]])))[0]
                    s_after = np.asarray(request_view.shown_mask(state, table, jnp.array([[True, True]])))[0]
                    self.assertTrue(bool(s_before[0, 4:].all()) and bool(s_before[1, 4:].all()))
                    self.assertFalse(bool(s_after[0, 4:].any()) or bool(s_after[1, 4:].any()))
                    reference_actions.table = table
                    _, _, diff, _ = reference_actions(
                        env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                    )
                    self.assertEqual(diff, [])
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

                sim_mut = _run_sim_probe(showdown, {
                    'mode': 'mutual_refusal',
                    'format': 'gen3customgame@@@sleepclausemod',
                    'p1': p1_team,
                    'p2': p2_team,
                })
                self.assertIs(sim_mut['r1_0_maybe'], True)
                self.assertIs(sim_mut['r2_0_maybe'], True)
                self.assertEqual((sim_mut['raw1'], sim_mut['raw2']), ('hidden', 'hidden'))
                self.assertEqual((sim_mut['ok1'], sim_mut['ok2']), (False, False))
                self.assertEqual(sim_mut['err1'], "Can't switch: The active Pokémon is trapped")
                self.assertEqual(sim_mut['err2'], "Can't switch: The active Pokémon is trapped")
                self.assertEqual((sim_mut['r1_1_trapped'], sim_mut['r2_1_trapped']), (True, True))
                self.assertEqual((sim_mut['r1_1_maybe'], sim_mut['r2_1_maybe']), (None, None))
                self.assertEqual(sim_mut['public_lines_added'], 0)
                self.assertIs(sim_mut['proj_equal'], True)

                # Asymmetric mutual trap peer-choice preservation (Scenario 17 SIM half).
                sim_asym = _run_sim_probe(showdown, {
                    'mode': 'asymmetric_peer_preserved',
                    'format': 'gen3customgame@@@sleepclausemod',
                    'p1': p1_team,
                    'p2': p2_team,
                })
                self.assertIs(sim_asym['okP2'], True)
                self.assertIs(sim_asym['okP1Switch'], False)
                self.assertEqual(sim_asym['p1Err'], "Can't switch: The active Pokémon is trapped")
                self.assertIs(sim_asym['peerStillDone'], True)
                self.assertEqual(sim_asym['peerActions'], ['move'])
                self.assertEqual(sim_asym['public_lines_added'], 0)
                self.assertIs(sim_asym['refusal_proj_equal'], True)
                self.assertIs(sim_asym['okP1Move'], True)
                self.assertEqual(sim_asym['final_turn'], 2)

            # Scenario 10: Baton Pass while really trapped by Arena Trap -> succeeds into forced replacement.
            with self.subTest(pin=pin_label, scenario='sc10_baton_pass_while_trapped'):
                p1_team = _make_filler_team(
                    dict(species='Jolteon', ability='Volt Absorb', moves=['batonpass', 'splash'], level=100, gender='M'),
                    _snorlax(),
                )
                p2_team = _make_filler_team(_dugtrio('Arena Trap'))
                helper, metadata, table, state, original, temp_ctx, control, audit, env = self._open_coupled(
                    showdown, p1_team, p2_team,
                )
                try:
                    snap0 = env.snapshot()
                    self.assertIs(snap0.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('maybeTrapped'), True)
                    reference_actions.table = table
                    _, _, diff0, _ = reference_actions(
                        env, state, snap0, original, metadata['vocabulary'], random.Random(1), choose=False,
                    )
                    self.assertEqual(diff0, [])
                    # Execute Baton Pass (slot 0) vs p2 Splash (slot 1) -> p1 enters forceSwitch=[True].
                    state, snap1, _ = helper._coupled_step(
                        env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 1}, 0,
                    )
                    self.assertEqual(snap1.bridge_snapshot['boundaryRequests']['p1'].get('forceSwitch'), [True])
                    reference_actions.table = table
                    _, _, diff1, _ = reference_actions(
                        env, state, snap1, original, metadata['vocabulary'], random.Random(1), choose=False,
                    )
                    self.assertEqual(diff1, [])
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            # Scenario 11: refused switch then move equals direct move from identical state/seed in Showdown.
            with self.subTest(pin=pin_label, scenario='sc11_refusal_then_move_equals_direct'):
                res = _run_sim_probe(showdown, {
                    'mode': 'refusal_then_move_equals_direct',
                    'format': 'gen3customgame@@@sleepclausemod',
                    'p1': _make_filler_team(_snorlax()),
                    'p2': _make_filler_team(_dugtrio('Arena Trap')),
                })
                self.assertIs(res['a_req0_maybe'], True)
                self.assertEqual(res['a_raw0'], 'hidden')
                self.assertIs(res['a_switch_ok'], False)
                self.assertEqual(res['a_switch_err'], "Can't switch: The active Pokémon is trapped")
                self.assertIs(res['refusal_proj_equal'], True)
                self.assertEqual(res['refusal_public_lines'], 0)
                self.assertIs(res['moves_ok'], True)
                self.assertIs(res['turn_advanced'], True)
                self.assertIs(res['final_equal'], True)

            # Scenario 12: trapper switches out -> next turn target is clear and both masks offer switches.
            with self.subTest(pin=pin_label, scenario='sc12_trapper_leaves_clears_trap'):
                p1_team = _make_filler_team(_snorlax())
                p2_team = _make_filler_team(_dugtrio('Arena Trap'))
                helper, metadata, table, state, original, temp_ctx, control, audit, env = self._open_coupled(
                    showdown, p1_team, p2_team,
                )
                try:
                    snap0 = env.snapshot()
                    self.assertIs(snap0.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('maybeTrapped'), True)
                    # p1 uses Rest (slot 1), p2 switches to bench slot 4 (Blissey).
                    state, snap1, _ = helper._coupled_step(
                        env, control, audit, state, table, metadata, original, {'p1': 1, 'p2': 4}, 0,
                    )
                    req_p1 = snap1.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                    _, parties, active = native_view(snap1, original, metadata['vocabulary'])
                    self.assertIsNot(req_p1.get('trapped'), True)
                    self.assertIsNot(req_p1.get('maybeTrapped'), True)
                    self.assertIs(parties[0][active[0]]['trapped'], False)
                    exec_m = np.asarray(transition.action_mask(state, table))[0, 0]
                    req_m = np.asarray(request_view.request_mask(state, table))[0, 0]
                    np.testing.assert_array_equal(req_m, exec_m)
                    self.assertTrue(bool(req_m[4:].all()))
                    reference_actions.table = table
                    _, _, diff, _ = reference_actions(
                        env, state, snap1, original, metadata['vocabulary'], random.Random(1), choose=False,
                    )
                    self.assertEqual(diff, [])
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            # Scenario 13: charging (SolarBeam) and recharging (Hyper Beam) hard-lock trapped, no retry.
            for sc_name, lead in (
                ('sc13_solarbeam_charge_lock', dict(species='Exeggutor', ability='Chlorophyll', moves=['solarbeam', 'protect'], level=100, gender='M')),
                ('sc13_hyperbeam_recharge_lock', dict(species='Cradily', ability='Suction Cups', moves=['hyperbeam', 'protect'], level=100, gender='M')),
            ):
                with self.subTest(pin=pin_label, scenario=sc_name):
                    p1_team = _make_filler_team(lead)
                    p2_team = _make_filler_team(
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    )
                    helper, metadata, table, state, original, temp_ctx, control, audit, env = self._open_coupled(
                        showdown, p1_team, p2_team,
                    )
                    try:
                        state, snap, _ = helper._coupled_step(
                            env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0,
                        )
                        req_p1 = snap.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        self.assertIs(parties[0][active[0]]['trapped'], True)
                        self.assertIs(req_p1.get('trapped'), True)
                        exec_m = np.asarray(transition.action_mask(state, table))[0, 0]
                        req_m = np.asarray(request_view.request_mask(state, table))[0, 0]
                        np.testing.assert_array_equal(req_m, exec_m)
                        self.assertFalse(bool(req_m[4:].any()))
                        reference_actions.table = table
                        _, _, diff, _ = reference_actions(
                            env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                        )
                        self.assertEqual(diff, [])
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)


if __name__ == '__main__':
    unittest.main()
