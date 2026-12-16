"""Request-view legal-action assertion for gpu_engine/fidelity.py, Gen 3 Magnet Pull
control, and request-view / simulator refusal parity tests.

Every scenario asserts its boundary precondition at the first request and runs
against both distinct, revision-verified pinned Showdown roots.
"""
from __future__ import annotations

import copy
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

# Standalone Node driver that runs exact Showdown Battle instances with a real
# `send` observer to verify Gen 3 Magnet Pull control and simulator refusal
# projections (complete mechanical state + PRNG seed equality, explicit empty
# queue before/after, 0 public lines, exact private |error| and |request| wire
# emissions, peer action identity preservation, and refused-then-move == direct).
_SIM_PROBE_JS = r"""
const {Battle} = require(process.argv[1] + '/dist/sim/battle.js');
const {Teams} = require(process.argv[1] + '/dist/sim/teams.js');
const spec = JSON.parse(process.argv[2]);

function statePrimitives(obj) {
  if (!obj || typeof obj !== 'object') return null;
  const out = {};
  for (const k of Object.keys(obj).sort()) {
    const v = obj[k];
    if (v === null || typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') {
      out[k] = v;
    } else if (v && typeof v === 'object' && typeof v.id === 'string') {
      out[k] = v.id;
    }
  }
  return out;
}

function stateDict(mapObj) {
  const out = {};
  for (const k of Object.keys(mapObj || {}).sort()) {
    out[k] = statePrimitives(mapObj[k]);
  }
  return out;
}

function actionIdentities(actions) {
  return (actions || []).map(a => ({
    choice: a.choice,
    moveid: a.moveid || null,
    targetLoc: a.targetLoc || 0,
    pokemon: a.pokemon ? a.pokemon.species.id : null,
    switch_target: a.target ? a.target.species.id : null,
  }));
}

function proj(b) {
  return {
    turn: b.turn,
    queue_len: b.queue.list.length,
    queue_choices: b.queue.list.map(a => a.choice),
    prng: b.prng.getSeed(),
    field: {
      weather: b.field.weather,
      weatherState: statePrimitives(b.field.weatherState),
      terrain: b.field.terrain,
      terrainState: statePrimitives(b.field.terrainState),
      pseudoWeather: stateDict(b.field.pseudoWeather),
    },
    sides: b.sides.map(s => ({
      id: s.id,
      sideConditions: stateDict(s.sideConditions),
      slotConditions: (s.slotConditions || []).map(sc => stateDict(sc)),
      active_species: s.active[0] ? s.active[0].species.id : null,
      faintedThisTurn: Boolean(s.faintedThisTurn),
      faintedLastTurn: Boolean(s.faintedLastTurn),
      totalFainted: s.totalFainted,
      pokemon: s.pokemon.map(p => ({
        species: p.species.id,
        hp: p.hp,
        maxhp: p.maxhp,
        status: p.status,
        statusState: statePrimitives(p.statusState),
        volatiles: stateDict(p.volatiles),
        boosts: statePrimitives(p.boosts),
        moves: p.moveSlots.map(m => [m.id, m.pp, m.maxpp, Boolean(m.disabled)]),
        fainted: p.fainted,
        isActive: p.isActive,
        activeTurns: p.activeTurns,
        newlySwitched: p.newlySwitched,
        trapped: p.trapped,
        previouslySwitchedIn: p.previouslySwitchedIn,
        lastMove: p.lastMove ? p.lastMove.id : null,
        timesAttacked: p.timesAttacked,
      })),
    })),
  };
}

function makeBattle(formatid, p1, p2, seed) {
  const sent = [];
  const b = new Battle({
    formatid,
    seed: seed || [1, 2, 3, 4],
    send(type, data) {
      const lines = Array.isArray(data) ? data.slice() : [data];
      sent.push({type, lines});
    },
  });
  b.setPlayer('p1', {name: 'P1', team: Teams.pack(p1)});
  b.setPlayer('p2', {name: 'P2', team: Teams.pack(p2)});
  return {b, sent};
}

if (spec.mode === 'scenario16_matrix') {
  const out = [];
  for (const fmt of spec.formats) {
    for (const sc of spec.scenarios) {
      const {b, sent} = makeBattle(fmt, sc.p1, sc.p2, [1, 2, 3, 4]);
      const req0 = JSON.parse(JSON.stringify(b.p1.activeRequest));
      const raw0 = b.p1.active[0].trapped;
      const beforeProj = proj(b);
      const logLen0 = b.log.length;
      const sentIdx0 = sent.length;
      const accepted = b.p1.choose(sc.p1_choice || 'switch 2');
      const err = b.p1.choice.error || null;
      const req1 = JSON.parse(JSON.stringify(b.p1.activeRequest));
      const afterProj = proj(b);
      out.push({
        format: fmt,
        name: sc.name,
        req0,
        req1,
        raw0,
        accepted,
        error: err,
        emissions: sent.slice(sentIdx0),
        public_lines_added: b.log.length - logLen0,
        before_queue_len: beforeProj.queue_len,
        after_queue_len: afterProj.queue_len,
        proj_equal: JSON.stringify(beforeProj) === JSON.stringify(afterProj),
      });
    }
  }
  process.stdout.write(JSON.stringify(out));
} else if (spec.mode === 'single_refusal') {
  const {b, sent} = makeBattle(spec.format, spec.p1, spec.p2, spec.seed || [1, 2, 3, 4]);
  const req0 = JSON.parse(JSON.stringify(b.p1.activeRequest));
  const raw0 = b.p1.active[0].trapped;
  const beforeProj = proj(b);
  const logLen0 = b.log.length;
  const sentIdx0 = sent.length;
  const accepted = b.p1.choose('switch 2');
  const err = b.p1.choice.error || null;
  const req1 = JSON.parse(JSON.stringify(b.p1.activeRequest));
  const afterProj = proj(b);
  process.stdout.write(JSON.stringify({
    req0,
    req1,
    raw0,
    accepted,
    error: err,
    emissions: sent.slice(sentIdx0),
    public_lines_added: b.log.length - logLen0,
    before_queue_len: beforeProj.queue_len,
    after_queue_len: afterProj.queue_len,
    proj_equal: JSON.stringify(beforeProj) === JSON.stringify(afterProj),
  }));
} else if (spec.mode === 'mutual_refusal') {
  const {b, sent} = makeBattle(spec.format, spec.p1, spec.p2, [5, 6, 7, 8]);
  const r1_0 = JSON.parse(JSON.stringify(b.p1.activeRequest));
  const r2_0 = JSON.parse(JSON.stringify(b.p2.activeRequest));
  const beforeProj = proj(b);
  const logLen0 = b.log.length;
  const sentIdx1 = sent.length;
  const ok1 = b.p1.choose('switch 2');
  const err1 = b.p1.choice.error || null;
  const em1 = sent.slice(sentIdx1);
  const sentIdx2 = sent.length;
  const ok2 = b.p2.choose('switch 2');
  const err2 = b.p2.choice.error || null;
  const em2 = sent.slice(sentIdx2);
  const r1_1 = JSON.parse(JSON.stringify(b.p1.activeRequest));
  const r2_1 = JSON.parse(JSON.stringify(b.p2.activeRequest));
  const afterProj = proj(b);
  const logLenAfterRefusal = b.log.length;
  // Submit both replacement moves (move 2 = splash) and verify exactly one advancing turn.
  const okMove1 = b.choose('p1', 'move 2');
  const okMove2 = b.choose('p2', 'move 2');
  const finalProj = proj(b);
  process.stdout.write(JSON.stringify({
    r1_0, r2_0, r1_1, r2_1,
    raw1: b.p1.active[0].trapped,
    raw2: b.p2.active[0].trapped,
    ok1, err1, em1,
    ok2, err2, em2,
    public_lines_added: logLenAfterRefusal - logLen0,
    before_queue_len: beforeProj.queue_len,
    after_queue_len: afterProj.queue_len,
    proj_equal: JSON.stringify(beforeProj) === JSON.stringify(afterProj),
    okMove1, okMove2,
    final_turn: finalProj.turn,
    final_queue_len: finalProj.queue_len,
  }));
} else if (spec.mode === 'refusal_then_move_equals_direct') {
  // Battle A: p1 tries switch 2 (refused), then submits move 2 (rest); p2 submits move 1 (earthquake).
  const {b: ba, sent: sentA} = makeBattle(spec.format, spec.p1, spec.p2, [9, 10, 11, 12]);
  const aReq0 = JSON.parse(JSON.stringify(ba.p1.activeRequest));
  const aRaw0 = ba.p1.active[0].trapped;
  const aBeforeRefusal = proj(ba);
  const aLog0 = ba.log.length;
  const aSent0 = sentA.length;
  const aSwitchOk = ba.p1.choose('switch 2');
  const aSwitchErr = ba.p1.choice.error || null;
  const aEmissions = sentA.slice(aSent0);
  const aReq1 = JSON.parse(JSON.stringify(ba.p1.activeRequest));
  const aAfterRefusal = proj(ba);
  const aLogAfterRefusal = ba.log.length;
  const aMoveOk = ba.choose('p1', 'move 2');
  const aP2Ok = ba.choose('p2', 'move 1');
  const aFinal = proj(ba);

  // Battle B: direct move 2 (rest) + p2 move 1 (earthquake) from identical seed.
  const {b: bb} = makeBattle(spec.format, spec.p1, spec.p2, [9, 10, 11, 12]);
  const bMoveOk = bb.choose('p1', 'move 2');
  const bP2Ok = bb.choose('p2', 'move 1');
  const bFinal = proj(bb);

  process.stdout.write(JSON.stringify({
    a_req0: aReq0,
    a_req1: aReq1,
    a_raw0: aRaw0,
    a_switch_ok: aSwitchOk,
    a_switch_err: aSwitchErr,
    a_emissions: aEmissions,
    before_queue_len: aBeforeRefusal.queue_len,
    after_queue_len: aAfterRefusal.queue_len,
    refusal_proj_equal: JSON.stringify(aBeforeRefusal) === JSON.stringify(aAfterRefusal),
    refusal_public_lines: aLogAfterRefusal - aLog0,
    moves_ok: Boolean(aMoveOk && aP2Ok && bMoveOk && bP2Ok),
    turn_advanced: aFinal.turn === 2 && bFinal.turn === 2,
    final_queue_empty: aFinal.queue_len === 0 && bFinal.queue_len === 0,
    final_equal: JSON.stringify(aFinal) === JSON.stringify(bFinal),
  }));
} else if (spec.mode === 'asymmetric_peer_preserved') {
  // Mutual trap in either orientation: peer submits move 2 (splash) first (accepted),
  // refuser tries switch 2 (refused), then refuser submits move 2 (splash); compare
  // final mechanical projection against a direct (move 2, move 2) battle from the same seed.
  const peer = spec.peer_seat;
  const refuser = peer === 'p2' ? 'p1' : 'p2';
  const seed = spec.seed || [13, 14, 15, 16];
  const {b, sent} = makeBattle(spec.format, spec.p1, spec.p2, seed);
  const peerSide = b[peer];
  const refSide = b[refuser];
  const req0 = JSON.parse(JSON.stringify(refSide.activeRequest));
  const okPeer = peerSide.choose('move 2');
  const peerActionsBefore = actionIdentities(peerSide.choice.actions);
  const beforeRefusal = proj(b);
  const logLen0 = b.log.length;
  const sentIdx0 = sent.length;
  const okRefSwitch = refSide.choose('switch 2');
  const refErr = refSide.choice.error || null;
  const refEmissions = sent.slice(sentIdx0);
  const req1 = JSON.parse(JSON.stringify(refSide.activeRequest));
  const logLenAfterRefusal = b.log.length;
  const afterRefusal = proj(b);
  const peerStillDone = peerSide.isChoiceDone();
  const peerActionsAfter = actionIdentities(peerSide.choice.actions);
  const okRefMove = b.choose(refuser, 'move 2');
  const finalProj = proj(b);

  // Direct same-seed reference without refusal.
  const {b: bDirect} = makeBattle(spec.format, spec.p1, spec.p2, seed);
  const okDirectPeer = bDirect.choose(peer, 'move 2');
  const okDirectRef = bDirect.choose(refuser, 'move 2');
  const directProj = proj(bDirect);

  process.stdout.write(JSON.stringify({
    peer, refuser,
    req0, req1,
    okPeer, okRefSwitch, refErr, refEmissions,
    peerStillDone, peerActionsBefore, peerActionsAfter,
    okRefMove,
    okDirect: Boolean(okDirectPeer && okDirectRef),
    before_queue_len: beforeRefusal.queue_len,
    after_queue_len: afterRefusal.queue_len,
    public_lines_added: logLenAfterRefusal - logLen0,
    refusal_proj_equal: JSON.stringify(beforeRefusal) === JSON.stringify(afterRefusal),
    final_turn: finalProj.turn,
    final_queue_len: finalProj.queue_len,
    final_equal_to_direct: JSON.stringify(finalProj) === JSON.stringify(directProj),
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


def _assert_strict_typed_equal(tc: unittest.TestCase, actual, expected, path='root'):
    """Recursive equality that distinguishes bool from int and preserves exact structure."""
    tc.assertIs(type(actual), type(expected), f'type mismatch at {path}: {type(actual)} != {type(expected)}')
    if isinstance(expected, dict):
        tc.assertEqual(set(actual.keys()), set(expected.keys()), f'key mismatch at {path}')
        for k in expected:
            _assert_strict_typed_equal(tc, actual[k], expected[k], f'{path}.{k}')
    elif isinstance(expected, list):
        tc.assertEqual(len(actual), len(expected), f'len mismatch at {path}')
        for idx, (a, e) in enumerate(zip(actual, expected)):
            _assert_strict_typed_equal(tc, a, e, f'{path}[{idx}]')
    else:
        tc.assertEqual(actual, expected, f'value mismatch at {path}')


def _expected_corrected_request(req0: dict) -> dict:
    expected = copy.deepcopy(req0)
    expected['active'][0].pop('maybeTrapped', None)
    expected['active'][0]['trapped'] = True
    expected['update'] = True
    return expected


def _assert_native_refusal_emissions(tc: unittest.TestCase, seat: str, req0: dict, req1: dict, emissions: list) -> dict:
    """Assert exact private |error| + rewritten |request| emissions and return parsed |request|."""
    tc.assertIs(req0['active'][0].get('maybeTrapped'), True)
    tc.assertNotIn('trapped', req0['active'][0])
    tc.assertNotIn('update', req0)

    # Exactly two private emissions for the refusing seat: |error| then rewritten |request|;
    # zero public 'update' emissions and zero emissions for the other seat.
    tc.assertEqual(len(emissions), 2, f'expected exactly 2 emissions for {seat}, got {emissions}')
    tc.assertEqual(emissions[0]['type'], 'sideupdate')
    tc.assertEqual(
        emissions[0]['lines'],
        [f"{seat}\n|error|[Unavailable choice] Can't switch: The active Pokémon is trapped"],
    )
    tc.assertEqual(emissions[1]['type'], 'sideupdate')
    tc.assertEqual(len(emissions[1]['lines']), 1)
    req_prefix = f'{seat}\n|request|'
    tc.assertTrue(
        emissions[1]['lines'][0].startswith(req_prefix),
        f'unexpected request emission: {emissions[1]}',
    )

    emitted_req = json.loads(emissions[1]['lines'][0][len(req_prefix):])
    expected_req = _expected_corrected_request(req0)
    _assert_strict_typed_equal(tc, emitted_req, expected_req, f'{seat}.emitted_request')
    _assert_strict_typed_equal(tc, req1, expected_req, f'{seat}.activeRequest')
    return emitted_req


def _request_mask_to_canonical_9(req: dict, original_species: list[str], vocabulary: dict) -> list[bool]:
    """Translate a Showdown request's legal mask into the 9-slot GPU canonical boolean vector."""
    from gpu_engine.fidelity import toid
    from pokezero.showdown import _legal_action_mask

    raw_mask = _legal_action_mask(req, allow_maybe_trapped=True)
    party = req['side']['pokemon']
    out = [False] * 9
    for idx in range(4):
        if idx < len(raw_mask) and raw_mask[idx]:
            out[idx] = True
    # Map Showdown party switch slots (4..9) into canonical original-party bench indices (4..9).
    active_orig = None
    slot_to_orig = {}
    used = set()
    for p_idx, mon in enumerate(party):
        sp = toid(mon['details'].split(',')[0])
        for o_idx, o_sp in enumerate(original_species):
            if o_sp == sp and o_idx not in used:
                slot_to_orig[p_idx] = o_idx
                used.add(o_idx)
                if mon.get('active'):
                    active_orig = o_idx
                break
    bench_order = [o for o in range(len(original_species)) if o != active_orig]
    for p_idx in range(1, len(party)):
        action_id = 3 + p_idx
        if action_id < len(raw_mask) and raw_mask[action_id]:
            orig_slot = slot_to_orig[p_idx]
            bench_pos = bench_order.index(orig_slot)
            out[4 + bench_pos] = True
    return out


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
        import jax.numpy as jnp
        import numpy as np
        from gpu_engine import request_view, state as state_mod, transition
        from gpu_engine.fidelity import native_view, reference_actions

        for pin_label, showdown in _require_both_pin_roots():
            # Scenarios 1-2: Hidden Arena Trap & Hidden Magnet Pull positives + under-offer negative
            # + actual native |error|/|request| correction and corrected-request mask == shown_mask(flagged).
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

                        # Actual native refusal emission + corrected-request mask == shown_mask(flagged).
                        probe = _run_sim_probe(showdown, {
                            'mode': 'single_refusal',
                            'format': 'gen3customgame@@@sleepclausemod',
                            'p1': p1_team,
                            'p2': p2_team,
                        })
                        self.assertEqual(probe['raw0'], 'hidden')
                        self.assertIs(probe['accepted'], False)
                        self.assertEqual(probe['error'], "Can't switch: The active Pokémon is trapped")
                        self.assertEqual(probe['public_lines_added'], 0)
                        self.assertEqual(probe['before_queue_len'], 0)
                        self.assertEqual(probe['after_queue_len'], 0)
                        self.assertIs(probe['proj_equal'], True)
                        emitted_req = _assert_native_refusal_emissions(
                            self, 'p1', probe['req0'], probe['req1'], probe['emissions'],
                        )
                        initial_from_req = _request_mask_to_canonical_9(probe['req0'], original[0], metadata['vocabulary'])
                        corrected_from_req = _request_mask_to_canonical_9(emitted_req, original[0], metadata['vocabulary'])
                        shown_before = np.asarray(request_view.shown_mask(state, table, jnp.array([[False, False]])))[0, 0]
                        shown_after = np.asarray(request_view.shown_mask(state, table, jnp.array([[True, False]])))[0, 0]
                        self.assertEqual(shown_before.tolist(), initial_from_req)
                        self.assertEqual(shown_after.tolist(), corrected_from_req)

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

            # Scenario 7: Shadow Tag visible trap positive + over-offer negative.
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
                    req0_a0 = row['req0']['active'][0]
                    if row['name'] == 'magneton_sturdy_vs_skarmory':
                        # Gen 3 Magnet Pull deletes onFoeMaybeTrapPokemon: NO false alarm in any format.
                        self.assertIsNone(req0_a0.get('trapped'))
                        self.assertIsNone(req0_a0.get('maybeTrapped'))
                        self.assertIs(row['raw0'], False)
                        self.assertIs(row['accepted'], True)
                        self.assertIsNone(row['error'])
                    elif row['name'] == 'dugtrio_sandveil_vs_snorlax':
                        self.assertIsNone(req0_a0.get('trapped'))
                        if row['format'] in ('gen3customgame@@@obtainableabilities', 'gen3ou'):
                            self.assertIs(req0_a0.get('maybeTrapped'), True)
                        else:
                            self.assertIsNone(req0_a0.get('maybeTrapped'))
                        self.assertIs(row['raw0'], False)
                        self.assertIs(row['accepted'], True)
                        self.assertIsNone(row['error'])
                    else:
                        # Real hidden trap: maybeTrapped=True, raw='hidden', switch refused,
                        # exact native |error| + rewritten |request| emissions, 0 public lines,
                        # explicit empty queue before/after, and complete mechanical+PRNG projection equal.
                        self.assertEqual(row['raw0'], 'hidden')
                        self.assertIs(row['accepted'], False)
                        self.assertEqual(row['error'], "Can't switch: The active Pokémon is trapped")
                        self.assertEqual(row['public_lines_added'], 0)
                        self.assertEqual(row['before_queue_len'], 0)
                        self.assertEqual(row['after_queue_len'], 0)
                        self.assertIs(row['proj_equal'], True)
                        _assert_native_refusal_emissions(
                            self, 'p1', row['req0'], row['req1'], row['emissions'],
                        )

    def test_scenarios_1_to_13_request_view_and_simulator_parity_at_both_pins(self):
        import jax.numpy as jnp
        import numpy as np
        from gpu_engine import request_view, transition
        from gpu_engine.fidelity import native_view, reference_actions

        for pin_label, showdown in _require_both_pin_roots():
            # Scenarios 3-4: real transformed-holder false alarms (maybeTrapped=True, raw trap False,
            # live bench, switch accepted and switches to the selected replacement).
            for sc_name, donor, trapper, expected_type, forbidden_type in (
                (
                    'sc3_transformed_flying_false_alarm_vs_arena_trap',
                    dict(species='Pidgeot', ability='Keen Eye', moves=['splash'], level=100, gender='M'),
                    _dugtrio('Arena Trap'),
                    'Flying',
                    None,
                ),
                (
                    'sc4_transformed_nonsteel_false_alarm_vs_magnet_pull',
                    dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    _magneton('Magnet Pull'),
                    None,
                    'Steel',
                ),
            ):
                with self.subTest(pin=pin_label, scenario=sc_name):
                    p1_team = _make_filler_team(
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                        _snorlax(),
                    )
                    p2_team = _make_filler_team(donor, trapper)
                    helper, metadata, table, state, original, temp_ctx, control, audit, env = self._open_coupled(
                        showdown, p1_team, p2_team,
                    )
                    try:
                        # Turn 0: Ditto transforms into donor; Turn 1: p2 switches to real trapper.
                        state, _, _ = helper._coupled_step(
                            env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0,
                        )
                        state, snap, _ = helper._coupled_step(
                            env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 4}, 1,
                        )
                        req_p1 = snap.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        mon = parties[0][active[0]]
                        self.assertIs(mon.get('transformed'), True)
                        if expected_type is not None:
                            self.assertIn(expected_type, mon['types'])
                        if forbidden_type is not None:
                            self.assertNotIn(forbidden_type, mon['types'])
                        self.assertIs(req_p1.get('maybeTrapped'), True)
                        self.assertIsNot(req_p1.get('trapped'), True)
                        self.assertIs(mon['trapped'], False)
                        self.assertTrue(any(not m['fainted'] and idx != active[0] for idx, m in enumerate(parties[0])))
                        exec_m = np.asarray(transition.action_mask(state, table))[0, 0]
                        req_m = np.asarray(request_view.request_mask(state, table))[0, 0]
                        np.testing.assert_array_equal(req_m, exec_m)
                        self.assertTrue(bool(req_m[4:].all()))
                        reference_actions.table = table
                        _, _, diff, _ = reference_actions(
                            env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False,
                        )
                        self.assertEqual(diff, [])
                        # Execute switch to slot 1 (Snorlax) and confirm it is accepted and replaces Ditto.
                        state, _, _ = helper._coupled_step(
                            env, control, audit, state, table, metadata, original, {'p1': 4, 'p2': 1}, 2,
                        )
                        self.assertEqual(int(state.active[0, 0]), 1)
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

            # Scenarios 5-6 (and supplemental Sand Veil / Sturdy sleepclausemod controls):
            # immune / non-trapping controls execute the switch and verify the selected replacement.
            immune_and_nontrap = [
                ('sc3_suppl_dugtrio_sandveil_sleepclause', _snorlax(), _dugtrio('Sand Veil'), 'gen3customgame@@@sleepclausemod', False),
                ('sc4_suppl_magneton_sturdy_sleepclause', _skarmory(), _magneton('Sturdy'), 'gen3customgame@@@sleepclausemod', False),
                ('sc5_flying_vs_arena_trap', dict(species='Zapdos', ability='Pressure', moves=['thunderbolt', 'protect'], level=100, gender='N'), _dugtrio('Arena Trap'), 'gen3customgame@@@sleepclausemod', False),
                ('sc5_levitate_vs_arena_trap', dict(species='Gengar', ability='Levitate', moves=['thunderbolt', 'protect'], level=100, gender='M'), _dugtrio('Arena Trap'), 'gen3customgame@@@sleepclausemod', False),
                ('sc6_non_steel_vs_magnet_pull', _snorlax(), _magneton('Magnet Pull'), 'gen3customgame@@@sleepclausemod', False),
            ]
            for name, p1_lead, p2_lead, fmt, expect_maybe in immune_and_nontrap:
                with self.subTest(pin=pin_label, scenario=name):
                    p1_team = _make_filler_team(p1_lead, _skarmory() if p1_lead['species'] == 'Snorlax' else _snorlax())
                    p2_team = _make_filler_team(p2_lead)
                    helper, metadata, table, state, original, temp_ctx, control, audit, env = self._open_coupled(
                        showdown, p1_team, p2_team, format_id=fmt,
                    )
                    try:
                        snap = env.snapshot()
                        req_p1 = snap.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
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
                        # Execute switch to bench slot 1 and verify the selected replacement takes the field.
                        state, _, _ = helper._coupled_step(
                            env, control, audit, state, table, metadata, original, {'p1': 4, 'p2': 1}, 0,
                        )
                        self.assertEqual(int(state.active[0, 0]), 1)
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
            # both refused with exact native |error| + rewritten |request| emissions, 0 public lines,
            # empty queue, complete projection equal, corrected masks match shown_mask(True, True),
            # then both replacement moves advance exactly one turn.
            with self.subTest(pin=pin_label, scenario='sc9_mutual_arena_trap_simultaneous_refusal'):
                p1_team = _make_filler_team(_dugtrio('Arena Trap'))
                p2_team = _make_filler_team(_dugtrio('Arena Trap'))
                _, metadata, table, state, original, temp_ctx, _, _, env = self._open_coupled(
                    showdown, p1_team, p2_team,
                )
                try:
                    snap = env.snapshot()
                    for player in ('p1', 'p2'):
                        req = snap.bridge_snapshot['boundaryRequests'][player]['active'][0]
                        self.assertIs(req.get('maybeTrapped'), True)
                        self.assertIsNot(req.get('trapped'), True)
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
                self.assertEqual((sim_mut['raw1'], sim_mut['raw2']), ('hidden', 'hidden'))
                self.assertEqual((sim_mut['ok1'], sim_mut['ok2']), (False, False))
                self.assertEqual(sim_mut['err1'], "Can't switch: The active Pokémon is trapped")
                self.assertEqual(sim_mut['err2'], "Can't switch: The active Pokémon is trapped")
                self.assertEqual(sim_mut['public_lines_added'], 0)
                self.assertEqual(sim_mut['before_queue_len'], 0)
                self.assertEqual(sim_mut['after_queue_len'], 0)
                self.assertIs(sim_mut['proj_equal'], True)
                em_r1 = _assert_native_refusal_emissions(self, 'p1', sim_mut['r1_0'], sim_mut['r1_1'], sim_mut['em1'])
                em_r2 = _assert_native_refusal_emissions(self, 'p2', sim_mut['r2_0'], sim_mut['r2_1'], sim_mut['em2'])
                # Compare actual emitted corrected-request masks against flagged shown_mask.
                self.assertEqual(s_after[0].tolist(), _request_mask_to_canonical_9(em_r1, original[0], metadata['vocabulary']))
                self.assertEqual(s_after[1].tolist(), _request_mask_to_canonical_9(em_r2, original[1], metadata['vocabulary']))
                # Replacement moves submitted by both seats advance exactly one turn with empty queue.
                self.assertIs(sim_mut['okMove1'], True)
                self.assertIs(sim_mut['okMove2'], True)
                self.assertEqual(sim_mut['final_turn'], 2)
                self.assertEqual(sim_mut['final_queue_len'], 0)

                # Scenario 17 SIM witness in BOTH orientations (p2-first and p1-first):
                # exact peer move identity preserved, native refusal emissions for refuser only,
                # complete projection equal across refusal and equal to direct same-seed battle.
                for peer_seat, seed in (('p2', [13, 14, 15, 16]), ('p1', [17, 18, 19, 20])):
                    with self.subTest(pin=pin_label, scenario=f'sc17_asymmetric_peer_{peer_seat}_first'):
                        sim_asym = _run_sim_probe(showdown, {
                            'mode': 'asymmetric_peer_preserved',
                            'format': 'gen3customgame@@@sleepclausemod',
                            'p1': p1_team,
                            'p2': p2_team,
                            'peer_seat': peer_seat,
                            'seed': seed,
                        })
                        refuser = sim_asym['refuser']
                        self.assertIs(sim_asym['okPeer'], True)
                        self.assertIs(sim_asym['okRefSwitch'], False)
                        self.assertEqual(sim_asym['refErr'], "Can't switch: The active Pokémon is trapped")
                        self.assertIs(sim_asym['peerStillDone'], True)
                        expected_peer_action = [{
                            'choice': 'move',
                            'moveid': 'splash',
                            'targetLoc': 0,
                            'pokemon': 'dugtrio',
                            'switch_target': None,
                        }]
                        self.assertEqual(sim_asym['peerActionsBefore'], expected_peer_action)
                        self.assertEqual(sim_asym['peerActionsAfter'], expected_peer_action)
                        self.assertEqual(sim_asym['public_lines_added'], 0)
                        self.assertEqual(sim_asym['before_queue_len'], 0)
                        self.assertEqual(sim_asym['after_queue_len'], 0)
                        self.assertIs(sim_asym['refusal_proj_equal'], True)
                        _assert_native_refusal_emissions(
                            self, refuser, sim_asym['req0'], sim_asym['req1'], sim_asym['refEmissions'],
                        )
                        self.assertIs(sim_asym['okRefMove'], True)
                        self.assertIs(sim_asym['okDirect'], True)
                        self.assertEqual(sim_asym['final_turn'], 2)
                        self.assertEqual(sim_asym['final_queue_len'], 0)
                        self.assertIs(sim_asym['final_equal_to_direct'], True)

            # Scenario 10: Baton Pass while really hidden-trapped by Arena Trap -> succeeds into forced replacement.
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
                    req0 = snap0.bridge_snapshot['boundaryRequests']['p1']['active'][0]
                    _, parties0, active0 = native_view(snap0, original, metadata['vocabulary'])
                    self.assertIs(req0.get('maybeTrapped'), True)
                    self.assertIsNot(req0.get('trapped'), True)
                    self.assertEqual(parties0[0][active0[0]]['trapped'], 'hidden')
                    exec_m0 = np.asarray(transition.action_mask(state, table))[0, 0]
                    req_m0 = np.asarray(request_view.request_mask(state, table))[0, 0]
                    self.assertFalse(bool(exec_m0[4:].any()))
                    self.assertTrue(bool(req_m0[4:].all()))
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

            # Scenario 11: refused switch then move 2 (rest) equals direct move 2 (rest) from identical state/seed.
            with self.subTest(pin=pin_label, scenario='sc11_refusal_then_move_equals_direct'):
                res = _run_sim_probe(showdown, {
                    'mode': 'refusal_then_move_equals_direct',
                    'format': 'gen3customgame@@@sleepclausemod',
                    'p1': _make_filler_team(_snorlax()),
                    'p2': _make_filler_team(_dugtrio('Arena Trap')),
                })
                self.assertEqual(res['a_raw0'], 'hidden')
                self.assertIs(res['a_switch_ok'], False)
                self.assertEqual(res['a_switch_err'], "Can't switch: The active Pokémon is trapped")
                self.assertEqual(res['before_queue_len'], 0)
                self.assertEqual(res['after_queue_len'], 0)
                self.assertIs(res['refusal_proj_equal'], True)
                self.assertEqual(res['refusal_public_lines'], 0)
                _assert_native_refusal_emissions(self, 'p1', res['a_req0'], res['a_req1'], res['a_emissions'])
                self.assertIs(res['moves_ok'], True)
                self.assertIs(res['turn_advanced'], True)
                self.assertIs(res['final_queue_empty'], True)
                self.assertIs(res['final_equal'], True)

            # Scenario 12 supplemental control (trapper departure WITHOUT prior refusal;
            # full refusal->departure scenario #12 belongs to the collector Commit 2 owner).
            with self.subTest(pin=pin_label, scenario='sc12_supplemental_trapper_leaves_without_prior_refusal'):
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
                        self.assertIs(req_p1.get('trapped'), True)
                        self.assertIsNot(req_p1.get('maybeTrapped'), True)
                        self.assertIs(parties[0][active[0]]['trapped'], True)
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
