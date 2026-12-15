"""Tests for simulator-truth trapped legality and reference submission in gpu_engine.fidelity."""
from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

NODE = os.environ.get('NODE') or shutil.which('node')


def _pin_roots() -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for label, env_key in (
        ('april', 'POKEZERO_SHOWDOWN_ROOT'),
        ('december', 'POKEZERO_ENGINE_SHOWDOWN_ROOT'),
    ):
        val = os.environ.get(env_key)
        if not val:
            continue
        p = Path(val).resolve()
        key = str(p)
        if p.exists() and key not in seen:
            seen.add(key)
            roots.append((label, p))
    return roots


def _pack_teams(showdown: Path, teams: list[list[dict]]) -> list[str]:
    code = (
        "const {Teams}=require(process.argv[1]+'/dist/sim/teams.js');"
        "const teams=JSON.parse(process.argv[2]);"
        "process.stdout.write(JSON.stringify(teams.map(t=>Teams.pack(t))));"
    )
    out = subprocess.check_output([NODE, '-e', code, str(showdown), json.dumps(teams)], text=True)
    return json.loads(out)


_META_CACHE: dict[str, tuple[dict, object]] = {}


def _metadata_and_table(showdown: Path):
    key = str(showdown)
    if key not in _META_CACHE:
        from gpu_engine import transition

        raw = subprocess.check_output(
            [NODE, str(ROOT / 'gpu_engine/generate_teams.cjs'), str(showdown), '1', '1', 'test'],
            text=True,
        )
        metadata = json.loads(raw.splitlines()[0])
        table = transition.tables_from_metadata(metadata)
        _META_CACHE[key] = (metadata, table)
    return _META_CACHE[key]


def _build_metadata_and_state(showdown: Path, p1_team: list[dict], p2_team: list[dict]):
    """Build exact engine metadata, tables, and initialized state from two 6-mon teams via team_rows.cjs."""
    import jax.numpy as j
    import numpy as np
    from gpu_engine import transition
    from gpu_engine.team_pool import FIELDS

    metadata, table = _metadata_and_table(showdown)
    code = r"""
const {load, memberRow} = require(process.argv[1]);
const {dex, id} = load(process.argv[2]);
const teams = JSON.parse(process.argv[3]);
const genders = teams.map(team => team.map(mon => {
  const sp = dex.species.get(mon.species);
  if (sp.gender === 'M') return 1;
  if (sp.gender === 'F') return 2;
  if (sp.gender === 'N') return 0;
  return mon.gender === 'F' ? 2 : 1;
}));
const rows = teams.map(team => team.map(mon => memberRow(dex, id, mon)));
process.stdout.write(JSON.stringify({rows, genders}));
"""
    encoded = json.loads(subprocess.check_output(
        [NODE, '-e', code, str(ROOT / 'gpu_engine/team_rows.cjs'), str(showdown), json.dumps([p1_team, p2_team])],
        text=True,
    ))
    pool = {
        name: np.asarray([[m[name] for m in team] for team in encoded['rows']])
        for name in FIELDS
    }
    state = transition.state_from_pool(pool, np.array([[0, 1]], np.int32), seed=719, table=table)
    state = state._replace(gender=j.asarray([encoded['genders']], j.int32))
    return metadata, table, state


def _make_filler_team(lead: dict, *rest: dict) -> list[dict]:
    """Pad a team to 6 unique Gen 3 species with fixed genders so initialization has zero random gender draws."""
    pool = [
        dict(species='Blissey', ability='Natural Cure', moves=['softboiled', 'seismictoss'], level=100, gender='F'),
        dict(species='Snorlax', ability='Thick Fat', moves=['bodyslam', 'rest'], level=100, gender='M'),
        dict(species='Swampert', ability='Torrent', moves=['surf', 'earthquake'], level=100, gender='M'),
        dict(species='Salamence', ability='Intimidate', moves=['dragonclaw', 'protect'], level=100, gender='M'),
        dict(species='Starmie', ability='Natural Cure', moves=['surf', 'recover'], level=100, gender='N'),
        dict(species='Zapdos', ability='Pressure', moves=['thunderbolt', 'protect'], level=100, gender='N'),
        dict(species='Metagross', ability='Clear Body', moves=['meteormash', 'protect'], level=100, gender='N'),
        dict(species='Suicune', ability='Pressure', moves=['surf', 'protect'], level=100, gender='N'),
    ]
    team = [dict(lead)] + [dict(m) for m in rest]
    used = {m['species'].lower() for m in team}
    for cand in pool:
        if len(team) >= 6:
            break
        if cand['species'].lower() not in used:
            used.add(cand['species'].lower())
            team.append(dict(cand))
    assert len(team) == 6
    return team


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class TrappedMaskUnitTests(unittest.TestCase):
    def _dummy_request(self, *, trapped=None, maybe_trapped=None, force_switch=False, wait=False, live_bench=True):
        if wait:
            return {'wait': True, 'side': {'id': 'p1', 'pokemon': []}}
        side_pokemon = [
            {'ident': 'p1: Ditto', 'active': True, 'condition': '200/200'},
            {'ident': 'p1: Blissey', 'active': False, 'condition': '500/500' if live_bench else '0 fnt'},
        ]
        if force_switch:
            return {'forceSwitch': [True], 'side': {'id': 'p1', 'pokemon': side_pokemon}}
        active = {'moves': [{'id': 'tackle', 'disabled': False}]}
        if trapped is not None:
            active['trapped'] = trapped
        if maybe_trapped is not None:
            active['maybeTrapped'] = maybe_trapped
        return {'active': [active], 'side': {'id': 'p1', 'pokemon': side_pokemon}}

    def test_validated_trapped_strict_types_and_missing_refuse_by_name(self):
        from gpu_engine.fidelity import _validated_trapped

        self.assertIs(_validated_trapped({'trapped': False}, 'p1'), False)
        self.assertIs(_validated_trapped({'trapped': True}, 'p1'), True)
        self.assertEqual(_validated_trapped({'trapped': 'hidden'}, 'p2'), 'hidden')

        with self.assertRaisesRegex(ValueError, r'p1: missing simulator trapped state'):
            _validated_trapped({}, 'p1')
        for bad in (None, 0, 1, '', 'false', 'true', 'maybe', [], {}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, r'p2: invalid simulator trapped state'):
                    _validated_trapped({'trapped': bad}, 'p2')

    def test_contradictory_boundary_refuses_by_name(self):
        from gpu_engine.fidelity import _simulator_truth_mask
        from pokezero.showdown import _legal_action_mask

        req = self._dummy_request(trapped=True)
        env = SimpleNamespace(legal_actions=lambda p: _legal_action_mask(req))
        with self.assertRaisesRegex(ValueError, r'p1: contradictory trapped boundary'):
            _simulator_truth_mask(env, 'p1', req, {'trapped': False, 'fainted': False, 'hp': 100})

    def test_true_and_hidden_prohibit_switches_without_requiring_public_flag(self):
        from gpu_engine.fidelity import _simulator_truth_mask
        from pokezero.showdown import _legal_action_mask

        req = self._dummy_request()  # no public trapped / maybeTrapped flag
        env = SimpleNamespace(legal_actions=lambda p: _legal_action_mask(req))
        for raw in (True, 'hidden'):
            with self.subTest(raw=raw):
                sim_mask, exc = _simulator_truth_mask(env, 'p1', req, {'trapped': raw, 'fainted': False, 'hp': 100})
                self.assertTrue(sim_mask[0])
                self.assertFalse(any(sim_mask[4:]))
                self.assertEqual(exc, frozenset())

    def test_forced_replacement_wait_and_fainted_active_boundaries(self):
        from gpu_engine.fidelity import _simulator_truth_mask
        from pokezero.showdown import _legal_action_mask

        # Forced replacement ignores trapped even when True or 'hidden'.
        f_req = self._dummy_request(force_switch=True)
        f_env = SimpleNamespace(legal_actions=lambda p: _legal_action_mask(f_req))
        for raw in (True, 'hidden', False):
            sim_mask, exc = _simulator_truth_mask(f_env, 'p1', f_req, {'trapped': raw, 'fainted': True, 'hp': 0})
            self.assertTrue(sim_mask[4])
            self.assertEqual(exc, frozenset())

        # Wait request returns empty mask without requiring trapped.
        w_req = self._dummy_request(wait=True)
        w_env = SimpleNamespace(legal_actions=lambda p: _legal_action_mask(w_req))
        sim_mask, exc = _simulator_truth_mask(w_env, 'p1', w_req, {})
        self.assertFalse(any(sim_mask))
        self.assertEqual(exc, frozenset())

        # Fainted active on a purported ordinary move request never unlocks voluntary switches.
        m_req = self._dummy_request(maybe_trapped=True)
        m_env = SimpleNamespace(legal_actions=lambda p: _legal_action_mask(m_req))
        for mon in ({'trapped': False, 'fainted': True, 'hp': 0}, {'trapped': False, 'fainted': False, 'hp': 0}):
            sim_mask, exc = _simulator_truth_mask(m_env, 'p1', m_req, mon)
            self.assertFalse(any(sim_mask[4:]))
            self.assertEqual(exc, frozenset())

    def test_step_reference_default_vs_exceptional_validation(self):
        from gpu_engine.fidelity import _step_reference
        from pokezero.local_showdown import LocalShowdownError
        from pokezero.showdown import PlayerRelativeBattleState, ShowdownPokemon, _legal_action_mask

        p1_req = self._dummy_request(maybe_trapped=True)
        p2_req = self._dummy_request()
        p1_mask = _legal_action_mask(p1_req)  # move 0 legal, switch 4 blocked by maybeTrapped
        p2_mask = _legal_action_mask(p2_req)  # move 0 and switch 4 legal
        self.assertFalse(p1_mask[4])

        p1_team = (
            ShowdownPokemon(ident='p1: Ditto', showdown_slot='p1', species='Ditto', condition='200/200', active=True),
            ShowdownPokemon(ident='p1: Blissey', showdown_slot='p1', species='Blissey', condition='500/500', active=False),
        )
        p2_team = (
            ShowdownPokemon(ident='p2: Magneton', showdown_slot='p2', species='Magneton', condition='200/200', active=True),
            ShowdownPokemon(ident='p2: Snorlax', showdown_slot='p2', species='Snorlax', condition='500/500', active=False),
        )

        class FakeEnv:
            def __init__(self):
                self._battle_token = 'tok-1'
                self.step_calls = []
                self.submit_calls = []
                self._states = {
                    'p1': SimpleNamespace(request_kind='move', legal_action_mask=p1_mask, self_team=p1_team),
                    'p2': SimpleNamespace(request_kind='move', legal_action_mask=p2_mask, self_team=p2_team),
                }

            def requested_players(self):
                return ('p1', 'p2')

            def legal_actions(self, p):
                return self._states[p].legal_action_mask

            def _state_for_player(self, p):
                return self._states[p]

            def step(self, actions):
                self.step_calls.append(dict(actions))
                return 'default-step'

            def _submit_step_choices(self, *, choices, payload):
                self.submit_calls.append((dict(choices), dict(payload)))
                return 'direct-submit'

        # Need dataclass instances for dataclasses.replace
        @dataclasses.dataclass(frozen=True)
        class MiniState:
            request_kind: str
            legal_action_mask: tuple[bool, ...]
            self_team: tuple

        env = FakeEnv()
        env._states = {
            'p1': MiniState('move', p1_mask, p1_team),
            'p2': MiniState('move', p2_mask, p2_team),
        }
        snapshot = SimpleNamespace(bridge_snapshot={'boundaryRequests': {'p1': p1_req, 'p2': p2_req}})
        parties = [
            [{'trapped': False, 'fainted': False, 'hp': 200}],
            [{'trapped': False, 'fainted': False, 'hp': 200}],
        ]

        with patch('gpu_engine.fidelity.native_view', return_value=({}, parties, [0, 0])):
            # Default path: maybeTrapped on p1, but move 0 chosen -> env.step only, zero direct submit.
            self.assertEqual(_step_reference(env, {'p1': 0, 'p2': 0}, snapshot, None, None), 'default-step')
            self.assertEqual(len(env.step_calls), 1)
            self.assertEqual(len(env.submit_calls), 0)

            # Exceptional path: p1 takes newly-legal switch 4, p2 takes move 0 -> direct submit once.
            self.assertEqual(_step_reference(env, {'p1': 4, 'p2': 0}, snapshot, None, None), 'direct-submit')
            self.assertEqual(len(env.step_calls), 1)
            self.assertEqual(len(env.submit_calls), 1)
            choices, payload = env.submit_calls[0]
            self.assertEqual(choices, {'p1': 'switch 2', 'p2': 'move 1'})
            self.assertEqual(payload, {'type': 'choices', 'battleId': 'tok-1', 'choices': {'p1': 'switch 2', 'p2': 'move 1'}})
            # Cached observation mask must remain untouched.
            self.assertFalse(env._states['p1'].legal_action_mask[4])

            # Validation negatives on exceptional path: missing opponent, illegal opponent action, non-exceptional action.
            with self.assertRaises(LocalShowdownError):
                _step_reference(env, {'p1': 4}, snapshot, None, None)
            with self.assertRaises(ValueError):
                _step_reference(env, {'p1': 4, 'p2': 5}, snapshot, None, None)
            with self.assertRaises(ValueError):
                _step_reference(env, {'p1': 5, 'p2': 0}, snapshot, None, None)
            # Non-exceptional when simulator trapped is 'hidden'
            parties[0][0]['trapped'] = 'hidden'
            with self.assertRaises(ValueError):
                _step_reference(env, {'p1': 4, 'p2': 0}, snapshot, None, None)


@unittest.skipUnless(
    NODE and importlib.util.find_spec('jax') and bool(_pin_roots()),
    'requires node, JAX, and pinned Showdown checkout(s)',
)
class SimulatorTrappedOracleTests(unittest.TestCase):
    def _open_coupled_env(self, showdown: Path, state, p1_packed: str, p2_packed: str, format_id: str = 'gen3customgame'):
        from gpu_engine.fidelity import gender_initialization, initial_chance
        from pokezero.env import BattleStartOverride
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        from pokezero.observation import ObservationFeatureMasks

        temp_ctx = tempfile.TemporaryDirectory(prefix='pokezero-trapped-test-')
        folder = Path(temp_ctx.__enter__())
        bridge = folder / 'bridge.mjs'
        bridge.write_text('await import(' + json.dumps((ROOT / 'gpu_engine/fidelity_bridge.mjs').as_uri()) + ');\n')
        control = folder / 'chance.json'
        audit = folder / 'chance-audit.jsonl'
        initializing = folder / 'initializing.json'
        env = LocalShowdownEnv(LocalShowdownConfig(
            showdown_root=showdown,
            node_binary=NODE,
            bridge_path=bridge,
            feature_masks=ObservationFeatureMasks(transition_token_budget=0),
        ))
        init = initial_chance(state, allow_inert_gender=False)
        init.update(gender_initialization(state))
        initializing.write_text(json.dumps(init))
        env.reset_with_start_override(
            seed=670000001,
            start_override=BattleStartOverride(
                player_teams={'p1': p1_packed, 'p2': p2_packed},
                format_id=format_id,
                observation_format_id='gen3customgame',
            ),
        )
        initializing.unlink(missing_ok=True)
        if audit.exists():
            audit.unlink()
        return temp_ctx, folder, control, audit, env

    def _coupled_step(self, env, control: Path, audit: Path, state, table, metadata, original, native: dict, step_idx: int):
        import jax
        import jax.numpy as j
        import numpy as np
        from gpu_engine import transition
        from gpu_engine.fidelity import _step_reference, chance_tape, compare, reference_actions

        reference_actions.table = table
        snap = env.snapshot()
        _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
        self.assertEqual(diff, [], f'unexpected legal-action mismatch before step {step_idx}: {diff}')
        gpu_act = [maps['p1'][native['p1']] if 'p1' in native else 0, maps['p2'][native['p2']] if 'p2' in native else 0]
        tape = chance_tape(state, 99000, step_idx, None)
        control.write_text(json.dumps(tape))
        try:
            _step_reference(env, native, snap, original, metadata['vocabulary'])
        finally:
            control.unlink(missing_ok=True)
        events = [json.loads(line) for line in audit.read_text().splitlines()] if audit.exists() else []
        if audit.exists():
            audit.unlink()
        self.assertFalse(any(e['kind'] == 'UNRESOLVED' for e in events), events)
        res = jax.block_until_ready(transition.advance(state, j.array([gpu_act], j.int32), table))
        self.assertFalse(bool(np.asarray(res.invalid_actions)[0]))
        new_state = res.state
        new_snap = env.snapshot()
        state_diff = compare(new_state, new_snap, original, metadata['vocabulary'], full_state=True)
        self.assertEqual(state_diff, [], f'state mismatch after step {step_idx}: {state_diff}')
        return new_state, new_snap, events

    def _verify_independent_switch_acceptance(
        self, showdown: Path, p1_team: list[dict], p2_team: list[dict], setup_steps: list[dict],
        *, seat: str, expect_raw, expect_accepted: bool,
    ):
        """On a disposable fresh copy of the same boundary, submit 'switch 2' directly to Showdown."""
        from gpu_engine.fidelity import native_view, toid
        from pokezero.local_showdown import LocalShowdownError

        metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
        original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
        p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
        temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
        try:
            for idx, native in enumerate(setup_steps):
                state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, native, idx)
            snap = env.snapshot()
            _, parties, active = native_view(snap, original, metadata['vocabulary'])
            side = 0 if seat == 'p1' else 1
            mon = parties[side][active[side]]
            self.assertEqual(mon['trapped'], expect_raw)
            choices = {'p1': 'switch 2' if seat == 'p1' else 'move 1', 'p2': 'switch 2' if seat == 'p2' else 'move 1'}
            payload = {'type': 'choices', 'battleId': env._battle_token, 'choices': choices}
            if expect_accepted:
                env._submit_step_choices(choices=choices, payload=payload)
            else:
                with self.assertRaises(LocalShowdownError):
                    env._submit_step_choices(choices=choices, payload=payload)
        finally:
            env.close()
            temp_ctx.__exit__(None, None, None)

    def test_all_eleven_trapping_scenarios_and_independent_switch_acceptance_at_both_pins(self):
        from gpu_engine.fidelity import native_view, reference_actions, toid

        for pin_label, showdown in _pin_roots():
            # Scenarios 1-4: Ditto & Mew transformed into non-Steel and Steel vs Magnet Pull
            # (Scenarios 1 & 3: Magnet Pull unrevealed; Scenarios 2 & 4: Magnet Pull revealed via Turn-0 Trace).
            for sc_name, p1_team, p2_team, setup_steps, expect_raw, expect_switch in (
                (
                    '1_ditto_nonsteel_vs_magnetpull_unrevealed',
                    _make_filler_team(
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect', 'thunderbolt'], level=100, gender='N'),
                    ),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True,
                ),
                (
                    '2_mew_nonsteel_vs_magnetpull_revealed',
                    _make_filler_team(
                        dict(species='Gardevoir', ability='Trace', moves=['protect'], level=100, gender='F'),
                        dict(species='Mew', ability='Synchronize', moves=['transform', 'protect'], level=100, gender='N'),
                    ),
                    _make_filler_team(
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    ),
                    # Turn 0: Gardevoir Traces Magnet Pull (revealing it) and switches to Mew; Turn 1: Magneton switches to Blissey;
                    # Turn 2: Mew transforms into Blissey; Turn 3: Blissey switches back to Magneton.
                    [{'p1': 4, 'p2': 0}, {'p1': 1, 'p2': 4}, {'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True,
                ),
                (
                    '3_ditto_steel_vs_magnetpull_unrevealed',
                    _make_filler_team(
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Skarmory', ability='Keen Eye', moves=['protect'], level=100, gender='M'),
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect', 'thunderbolt'], level=100, gender='N'),
                    ),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    'hidden', False,
                ),
                (
                    '4_mew_steel_vs_magnetpull_revealed',
                    _make_filler_team(
                        dict(species='Gardevoir', ability='Trace', moves=['protect'], level=100, gender='F'),
                        dict(species='Mew', ability='Synchronize', moves=['transform', 'protect'], level=100, gender='N'),
                    ),
                    _make_filler_team(
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                        dict(species='Skarmory', ability='Keen Eye', moves=['protect'], level=100, gender='M'),
                    ),
                    [{'p1': 4, 'p2': 0}, {'p1': 1, 'p2': 4}, {'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    'hidden', False,
                ),
            ):
                with self.subTest(pin=pin_label, scenario=sc_name):
                    metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                    original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                    p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                    temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                    try:
                        for idx, native in enumerate(setup_steps):
                            state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, native, idx)
                        snap = env.snapshot()
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        mon = parties[0][active[0]]
                        self.assertEqual(mon['trapped'], expect_raw)
                        if expect_raw == 'hidden':
                            self.assertIn('Steel', mon['types'])
                        else:
                            self.assertNotIn('Steel', mon['types'])
                        reference_actions.table = table
                        _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                        self.assertEqual(diff, [], f'{pin_label}/{sc_name} legal mismatch: {diff}')
                        has_switch = any(v >= 4 for v in maps['p1'].values())
                        self.assertEqual(has_switch, expect_switch)
                        if expect_switch:
                            sw_action = next(a for a, v in sorted(maps['p1'].items()) if v >= 4)
                            target_slot = [s for s in range(6) if s != active[0]][maps['p1'][sw_action] - 4]
                            state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': sw_action, 'p2': 0}, len(setup_steps))
                            self.assertEqual(int(state.active[0, 0]), target_slot)
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

                    # Independent switch acceptance/rejection proof on a disposable copy.
                    self._verify_independent_switch_acceptance(
                        showdown, p1_team, p2_team, setup_steps,
                        seat='p1', expect_raw=expect_raw, expect_accepted=expect_switch,
                    )

            # Scenarios 5, 6, 7: Arena Trap vs grounded (base & transformed), vs transformed Flying, vs transformed Levitate.
            for sc_name, donor, setup_steps, expect_raw, expect_switch, check_type, check_ability in (
                (
                    '5a_arenatrap_vs_base_grounded',
                    dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    [],
                    'hidden', False, None, None,
                ),
                (
                    '5b_arenatrap_vs_transformed_grounded',
                    dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    'hidden', False, 'Normal', 'naturalcure',
                ),
                (
                    '6_arenatrap_vs_transformed_flying',
                    dict(species='Pidgeot', ability='Keen Eye', moves=['protect'], level=100, gender='M'),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'Flying', 'keeneye',
                ),
                (
                    '7_arenatrap_vs_transformed_levitate',
                    dict(species='Gengar', ability='Levitate', moves=['protect'], level=100, gender='M'),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'Ghost', 'levitate',
                ),
            ):
                with self.subTest(pin=pin_label, scenario=sc_name):
                    if not setup_steps:
                        p1_team = _make_filler_team(
                            dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                            dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                        )
                        p2_team = _make_filler_team(
                            dict(species='Dugtrio', ability='Arena Trap', moves=['protect'], level=100, gender='M'),
                        )
                    else:
                        p1_team = _make_filler_team(
                            dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                            dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                        )
                        p2_team = _make_filler_team(
                            donor,
                            dict(species='Dugtrio', ability='Arena Trap', moves=['protect'], level=100, gender='M'),
                        )
                    metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                    original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                    p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                    temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                    try:
                        for idx, native in enumerate(setup_steps):
                            state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, native, idx)
                        snap = env.snapshot()
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        mon = parties[0][active[0]]
                        self.assertEqual(mon['trapped'], expect_raw)
                        if check_type:
                            self.assertIn(check_type, mon['types'])
                        if check_ability:
                            self.assertEqual(mon['ability'], check_ability)
                        reference_actions.table = table
                        _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                        self.assertEqual(diff, [], f'{pin_label}/{sc_name} legal mismatch: {diff}')
                        self.assertEqual(any(v >= 4 for v in maps['p1'].values()), expect_switch)
                        if expect_switch:
                            state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 4, 'p2': 0}, len(setup_steps))
                            self.assertEqual(int(state.active[0, 0]), 1)
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

                    if sc_name in ('5b_arenatrap_vs_transformed_grounded', '7_arenatrap_vs_transformed_levitate'):
                        self._verify_independent_switch_acceptance(
                            showdown, p1_team, p2_team, setup_steps,
                            seat='p1', expect_raw=expect_raw, expect_accepted=expect_switch,
                        )

            # Scenario 8: Gen 3 Shadow Tag (including Shadow Tag vs Shadow Tag -> raw True).
            with self.subTest(pin=pin_label, scenario='8_shadow_tag_mirror'):
                p1_team = _make_filler_team(
                    dict(species='Wobbuffet', ability='Shadow Tag', moves=['safeguard'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Wynaut', ability='Shadow Tag', moves=['safeguard'], level=100, gender='F'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    snap = env.snapshot()
                    _, parties, active = native_view(snap, original, metadata['vocabulary'])
                    self.assertIs(parties[0][active[0]]['trapped'], True)
                    self.assertIs(parties[1][active[1]]['trapped'], True)
                    reference_actions.table = table
                    _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                    self.assertEqual(diff, [])
                    self.assertFalse(any(v >= 4 for v in maps['p1'].values()))
                    self.assertFalse(any(v >= 4 for v in maps['p2'].values()))
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)
                self._verify_independent_switch_acceptance(
                    showdown, p1_team, p2_team, [], seat='p1', expect_raw=True, expect_accepted=False,
                )

            # Scenario 9: Trace copying Magnet Pull / Arena Trap.
            for sc_name, p1_lead, p2_lead, expect_raw_p2, expect_switch_p2 in (
                (
                    '9a_trace_magnetpull_traps_magneton',
                    dict(species='Gardevoir', ability='Trace', moves=['protect'], level=100, gender='F'),
                    dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                    'hidden', False,
                ),
                (
                    '9b_trace_arenatrap_traps_dugtrio',
                    dict(species='Gardevoir', ability='Trace', moves=['protect'], level=100, gender='F'),
                    dict(species='Dugtrio', ability='Arena Trap', moves=['protect'], level=100, gender='M'),
                    'hidden', False,
                ),
            ):
                with self.subTest(pin=pin_label, scenario=sc_name):
                    p1_team = _make_filler_team(p1_lead)
                    p2_team = _make_filler_team(p2_lead)
                    metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                    original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                    p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                    temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                    try:
                        snap = env.snapshot()
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        self.assertEqual(parties[1][active[1]]['trapped'], expect_raw_p2)
                        reference_actions.table = table
                        _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                        self.assertEqual(diff, [])
                        self.assertEqual(any(v >= 4 for v in maps['p2'].values()), expect_switch_p2)
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

            # Scenario 10: Species-possible trapper with a non-trapping ability (Sturdy Magneton -> maybeTrapped=True, raw=False).
            with self.subTest(pin=pin_label, scenario='10_sturdy_magneton_non_trapper'):
                p1_team = _make_filler_team(
                    dict(species='Skarmory', ability='Keen Eye', moves=['protect'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Magneton', ability='Sturdy', moves=['protect'], level=100, gender='N'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    snap = env.snapshot()
                    _, parties, active = native_view(snap, original, metadata['vocabulary'])
                    req = snap.bridge_snapshot['boundaryRequests']['p1']
                    self.assertTrue(req['active'][0].get('maybeTrapped'))
                    self.assertIs(parties[0][active[0]]['trapped'], False)
                    reference_actions.table = table
                    _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                    self.assertEqual(diff, [])
                    self.assertTrue(any(v >= 4 for v in maps['p1'].values()))
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 4, 'p2': 0}, 0)
                    self.assertEqual(int(state.active[0, 0]), 1)
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            # Scenario 11: forceSwitch while trapped (Baton Pass mid-turn replacement against Shadow Tag).
            with self.subTest(pin=pin_label, scenario='11_force_switch_while_trapped'):
                p1_team = _make_filler_team(
                    dict(species='Ninjask', ability='Speed Boost', moves=['batonpass'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Wobbuffet', ability='Shadow Tag', moves=['safeguard'], level=100, gender='F'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    # Turn 0: Ninjask is visibly trapped by Shadow Tag (moves only), uses Baton Pass -> mid-turn forceSwitch!
                    state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0)
                    self.assertEqual(tuple(env.requested_players()), ('p1',))
                    self.assertTrue(snap.bridge_snapshot['boundaryRequests']['p1'].get('forceSwitch'))
                    self.assertTrue(snap.bridge_snapshot['boundaryRequests']['p2'].get('wait'))
                    reference_actions.table = table
                    _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                    self.assertEqual(diff, [])
                    self.assertTrue(all(v >= 4 for v in maps['p1'].values()))
                    self.assertEqual(maps['p2'], {})
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 4}, 1)
                    self.assertEqual(int(state.active[0, 0]), 1)
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

    def test_boundary_and_identity_controls_at_both_pins(self):
        """Reordered party, dead bench, no living bench, visible partial trap/Ingrain, hard-locked move."""
        from gpu_engine.fidelity import native_view, reference_actions, toid

        for pin_label, showdown in _pin_roots():
            # Reordered party + dead bench + simultaneous exceptional switch vs move.
            with self.subTest(pin=pin_label, control='reordered_party_dead_bench_and_simultaneous'):
                p1_team = _make_filler_team(
                    dict(species='Magikarp', ability='Swift Swim', moves=['splash'], level=1, gender='M'),
                    dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                    dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Blissey', ability='Natural Cure', moves=['seismictoss'], level=100, gender='F'),
                    dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    # Turn 0: L1 Magikarp faints to Seismic Toss; p1 replaces with Ditto (party reordered + dead Magikarp on bench).
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0)
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 4}, 1)
                    # Turn 1: Ditto transforms into Blissey; Turn 2: p2 switches in Magneton.
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 2)
                    state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 4}, 3)
                    _, parties, active = native_view(snap, original, metadata['vocabulary'])
                    self.assertIs(parties[0][active[0]]['trapped'], False)
                    reference_actions.table = table
                    _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                    self.assertEqual(diff, [])
                    # Original slot 0 (fainted Magikarp) must NOT be in translated targets; Snorlax (slot 2 -> translated 5) must be.
                    self.assertEqual(len(maps['p1']), 5)  # 1 move + 4 living bench mons
                    # Simultaneous choice: p1 takes exceptional switch to Snorlax while p2 uses Protect.
                    sw_action = next(a for a, t in maps['p1'].items() if t == 5)
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': sw_action, 'p2': 0}, 4)
                    self.assertEqual(int(state.active[0, 0]), 2)
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            # No living bench: raw False + maybeTrapped True offers moves only, zero switches.
            with self.subTest(pin=pin_label, control='no_living_bench'):
                p1_team = _make_filler_team(
                    dict(species='Skarmory', ability='Keen Eye', moves=['protect'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Magneton', ability='Sturdy', moves=['protect'], level=100, gender='N'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    import jax.numpy as j
                    snap = env.snapshot()
                    # Mark all 5 bench members fainted in both request and GPU state.
                    mut_snap = copy.deepcopy(snap)
                    for idx in range(1, 6):
                        mut_snap.bridge_snapshot['boundaryRequests']['p1']['side']['pokemon'][idx]['condition'] = '0 fnt'
                    state_no_bench = state._replace(hp=state.hp.at[0, 0, 1:].set(0))
                    reference_actions.table = table
                    _, _, diff, maps = reference_actions(env, state_no_bench, mut_snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                    self.assertEqual(diff, [])
                    self.assertFalse(any(v >= 4 for v in maps['p1'].values()))
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            # Visible Ingrain trap (raw True) & Recharge hard lock (raw True).
            for sc_name, p1_moves, step0 in (
                ('ingrain_visible_trap', ['ingrain', 'protect'], {'p1': 0, 'p2': 0}),
                ('hyperbeam_recharge_lock', ['hyperbeam', 'protect'], {'p1': 0, 'p2': 0}),
            ):
                with self.subTest(pin=pin_label, control=sc_name):
                    p1_team = _make_filler_team(
                        dict(species='Cradily', ability='Suction Cups', moves=p1_moves, level=100, gender='M'),
                    )
                    p2_team = _make_filler_team(
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    )
                    metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                    original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                    p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                    temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                    try:
                        state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, step0, 0)
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        self.assertIs(parties[0][active[0]]['trapped'], True)
                        reference_actions.table = table
                        _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                        self.assertEqual(diff, [])
                        self.assertFalse(any(v >= 4 for v in maps['p1'].values()))
                    finally:
                        env.close()
                        temp_ctx.__exit__(None, None, None)

    def test_non_repair_negatives_and_default_path_equivalence(self):
        """Force GPU/reference disagreements in both directions, rejected exceptional submission -> HARNESS_ERROR,
        turn-cap choose=False RNG neutrality, and default-path exact equivalence with zero direct submit."""
        import jax
        import jax.numpy as j
        from gpu_engine import state as state_mod, transition
        from gpu_engine.fidelity import _step_reference, reference_actions, run_one_game, toid
        from gpu_engine.pin_gate import GameStepObserver

        for pin_label, showdown in _pin_roots():
            with self.subTest(pin=pin_label):
                p1_team = _make_filler_team(
                    dict(species='Skarmory', ability='Keen Eye', moves=['protect'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Magneton', ability='Sturdy', moves=['protect'], level=100, gender='N'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    snap = env.snapshot()
                    reference_actions.table = table

                    # Direction 1: inject 'hidden' on untrapped GPU state -> LEGAL_ACTION_MISMATCH before advancing.
                    mut_snap = copy.deepcopy(snap)
                    mut_snap.bridge_snapshot['battle']['sides'][0]['pokemon'][0]['trapped'] = 'hidden'
                    policy = random.Random(7)
                    before_rng = policy.getstate()
                    _, _, diff1, _ = reference_actions(env, state, mut_snap, original, metadata['vocabulary'], policy, choose=False)
                    self.assertTrue(any(d['field'] == 'p1:legal_actions' for d in diff1), diff1)
                    self.assertEqual(policy.getstate(), before_rng)

                    # Direction 2: GPU thinks p1 is trapped (MEAN_LOOK volatile), simulator says False -> LEGAL_ACTION_MISMATCH.
                    trapped_gpu = state._replace(volatile=state.volatile.at[0, 0, 0].set(j.uint32(state_mod.MEAN_LOOK)))
                    _, _, diff2, _ = reference_actions(env, trapped_gpu, snap, original, metadata['vocabulary'], random.Random(7), choose=False)
                    self.assertTrue(any(d['field'] == 'p1:legal_actions' for d in diff2), diff2)

                    # Default-path equivalence: maybeTrapped=True on p1, move 0 selected -> calls env.step, 0 direct submits.
                    orig_step = env.step
                    orig_submit = env._submit_step_choices
                    in_step = [False]
                    direct_submits = [0]
                    step_calls = [0]

                    def wrapped_step(actions):
                        step_calls[0] += 1
                        in_step[0] = True
                        try:
                            return orig_step(actions)
                        finally:
                            in_step[0] = False

                    def wrapped_submit(*args, **kwargs):
                        if not in_step[0]:
                            direct_submits[0] += 1
                        return orig_submit(*args, **kwargs)

                    with patch.object(env, 'step', side_effect=wrapped_step), \
                         patch.object(env, '_submit_step_choices', side_effect=wrapped_submit):
                        state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0)
                    self.assertEqual(step_calls[0], 1)
                    self.assertEqual(direct_submits[0], 0)
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

                # Rejected exceptional submission stays HARNESS_ERROR (never retries or swallows).
                p2_trapper = _make_filler_team(
                    dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                )
                meta_t, tbl_t, st_t = _build_metadata_and_state(showdown, p1_team, p2_trapper)
                p1_pk, p2_pk = _pack_teams(showdown, [p1_team, p2_trapper])
                reference_actions.table = tbl_t
                advance = jax.jit(lambda s, a: transition.advance(s, a, tbl_t))

                def force_bad_exceptional(env_, st_, snap_, orig_, vocab_, rng_, *, choose=True):
                    # Forge snapshot trapped=False on a genuine Magnet Pull 'hidden' trap and pick switch 4.
                    forged = copy.deepcopy(snap_)
                    forged.bridge_snapshot['battle']['sides'][0]['pokemon'][0]['trapped'] = False
                    # Mutate pre_snapshot in-place so _step_reference sees raw=False while Showdown rejects switch 2.
                    snap_.bridge_snapshot['battle']['sides'][0]['pokemon'][0]['trapped'] = False
                    return {'p1': 4, 'p2': 0}, j.array([[4, 0]], j.int32), [], {'p1': {4: 4}, 'p2': {0: 0}}

                with patch('gpu_engine.fidelity.reference_actions', side_effect=force_bad_exceptional):
                    row = run_one_game(
                        st_t, p1_pk, p2_pk, meta_t, showdown, NODE, 'gen3customgame', advance,
                        game=99001, seed_offset=1, turn_cap=2, request_cap=4,
                    )
                self.assertEqual(row['status'], 'HARNESS_ERROR')
                self.assertIn('rejected', str(row.get('error', '')).lower())

                # Observer digest & default trajectory sanity on a genuinely trapped Shadow Tag game (0 direct submits).
                obs = GameStepObserver()
                p1_st = _make_filler_team(dict(species='Wobbuffet', ability='Shadow Tag', moves=['safeguard'], level=100, gender='M'))
                p2_st = _make_filler_team(dict(species='Wynaut', ability='Shadow Tag', moves=['safeguard'], level=100, gender='F'))
                meta_s, tbl_s, st_s = _build_metadata_and_state(showdown, p1_st, p2_st)
                p1_s, p2_s = _pack_teams(showdown, [p1_st, p2_st])
                reference_actions.table = tbl_s
                adv_s = jax.jit(lambda s, a: transition.advance(s, a, tbl_s))
                row_s = run_one_game(
                    st_s, p1_s, p2_s, meta_s, showdown, NODE, 'gen3customgame', adv_s,
                    game=99002, seed_offset=2, turn_cap=2, request_cap=10, step_observer=obs,
                )
                self.assertEqual(row_s['status'], 'MATCHED_THROUGH_TURN2')
                self.assertGreater(obs.game_record(row_s)['digest_steps'], 1)


if __name__ == '__main__':
    unittest.main()
