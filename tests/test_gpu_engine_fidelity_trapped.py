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


def _require_both_pin_roots() -> list[tuple[str, Path]]:
    """Return both distinct, revision-verified simulator pin roots or fail by name."""
    from tests._difference_census_sites import _require_checkouts

    april_val = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    dec_val = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
    if not april_val:
        raise AssertionError('both-pins test requires POKEZERO_SHOWDOWN_ROOT to be set')
    if not dec_val:
        raise AssertionError('both-pins test requires POKEZERO_ENGINE_SHOWDOWN_ROOT to be set')
    april_path = Path(april_val).resolve()
    dec_path = Path(dec_val).resolve()
    if not april_path.exists():
        raise AssertionError(f'POKEZERO_SHOWDOWN_ROOT does not exist: {april_path}')
    if not dec_path.exists():
        raise AssertionError(f'POKEZERO_ENGINE_SHOWDOWN_ROOT does not exist: {dec_path}')
    if april_path == dec_path:
        raise AssertionError(
            f'both-pins test requires distinct POKEZERO_SHOWDOWN_ROOT and POKEZERO_ENGINE_SHOWDOWN_ROOT (both resolved to {april_path})'
        )
    _require_checkouts()
    return [('april', april_path), ('december', dec_path)]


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
            [NODE, str(ROOT / 'gpu_engine/generate_teams.cjs'), str(showdown), '1', '1', '0' * 40],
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

    def test_require_both_pin_roots_refuses_single_duplicate_or_wrong_revision_root(self):
        with tempfile.TemporaryDirectory(prefix='pokezero-pin-check-') as td:
            d1 = Path(td) / 'pin1'
            d2 = Path(td) / 'pin2'
            d1.mkdir()
            d2.mkdir()
            with patch.dict(os.environ, {'POKEZERO_SHOWDOWN_ROOT': str(d1)}, clear=False):
                os.environ.pop('POKEZERO_ENGINE_SHOWDOWN_ROOT', None)
                with self.assertRaisesRegex(AssertionError, r'POKEZERO_ENGINE_SHOWDOWN_ROOT'):
                    _require_both_pin_roots()
            with patch.dict(os.environ, {'POKEZERO_ENGINE_SHOWDOWN_ROOT': str(d2)}, clear=False):
                os.environ.pop('POKEZERO_SHOWDOWN_ROOT', None)
                with self.assertRaisesRegex(AssertionError, r'POKEZERO_SHOWDOWN_ROOT'):
                    _require_both_pin_roots()
            with patch.dict(os.environ, {'POKEZERO_SHOWDOWN_ROOT': str(d1), 'POKEZERO_ENGINE_SHOWDOWN_ROOT': str(d1)}, clear=False):
                with self.assertRaisesRegex(AssertionError, r'distinct'):
                    _require_both_pin_roots()
            # Distinct directories without the pinned Showdown commit must be refused by _require_checkouts().
            with patch.dict(os.environ, {'POKEZERO_SHOWDOWN_ROOT': str(d1), 'POKEZERO_ENGINE_SHOWDOWN_ROOT': str(d2)}, clear=False):
                with self.assertRaisesRegex(AssertionError, r'is at .+, not '):
                    _require_both_pin_roots()
                with patch('tests._difference_census_sites._require_checkouts') as mock_req:
                    roots = _require_both_pin_roots()
                    mock_req.assert_called_once_with()
                    self.assertEqual([label for label, _ in roots], ['april', 'december'])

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

        # Wait, missing, malformed, or inconsistent snapshot requests on a requested seat refuse by name.
        dummy_env = SimpleNamespace(legal_actions=lambda p: (False,) * 9)
        for bad_req, pattern in (
            (None, r'p1: missing or malformed snapshot request'),
            ('not-a-dict', r'p1: missing or malformed snapshot request'),
            ([], r'p1: missing or malformed snapshot request'),
            (self._dummy_request(wait=True), r'p1: requested seat has waiting snapshot request'),
            ({'wait': 1}, r'p1: invalid request wait flag'),
            ({'wait': 'true'}, r'p1: invalid request wait flag'),
            ({}, r'p1: requested seat missing actionable active\[0\]'),
            ({'active': []}, r'p1: requested seat missing actionable active\[0\]'),
            ({'active': ['not-a-dict']}, r'p1: requested seat missing actionable active\[0\]'),
            ({'forceSwitch': [False]}, r'p1: malformed forceSwitch'),
            ({'forceSwitch': [False, True]}, r'p1: malformed forceSwitch'),
            ({'forceSwitch': [True, True]}, r'p1: malformed forceSwitch'),
            ({'forceSwitch': True}, r'p1: malformed forceSwitch'),
            ({'forceSwitch': []}, r'p1: malformed forceSwitch'),
            ({'forceSwitch': [1]}, r'p1: malformed forceSwitch'),
            ({'forceSwitch': [True], 'active': [{'moves': [{'id': 'tackle'}]}]}, r'p1: contradictory snapshot request'),
            ({'forceSwitch': [False], 'active': [{'moves': [{'id': 'tackle'}]}]}, r'p1: contradictory snapshot request'),
        ):
            with self.subTest(bad_req=bad_req):
                with self.assertRaisesRegex(ValueError, pattern):
                    _simulator_truth_mask(dummy_env, 'p1', bad_req, {'trapped': False, 'fainted': False, 'hp': 100})

        # Present trapped / maybeTrapped flags must be actual bools (integer 1/0 must not evade validation).
        for key in ('trapped', 'maybeTrapped'):
            for bad_flag in (1, 0, None, 'true', 'false', 'hidden', [], {}):
                bad_flag_req = self._dummy_request()
                bad_flag_req['active'][0][key] = bad_flag
                with self.subTest(flag=key, bad_flag=bad_flag):
                    with self.assertRaisesRegex(ValueError, rf'p1: invalid request {key} flag'):
                        _simulator_truth_mask(dummy_env, 'p1', bad_flag_req, {'trapped': False, 'fainted': False, 'hp': 100})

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
        res = jax.block_until_ready(transition.step(state, j.array([gpu_act], j.int32), table))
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
                with self.assertRaises(LocalShowdownError) as cm:
                    env._submit_step_choices(choices=choices, payload=payload)
                err_text = str(cm.exception).lower()
                self.assertIn("can't switch: the active pok", err_text)
                self.assertIn('is trapped', err_text)
                self.assertTrue(
                    '[unavailable choice]' in err_text or '[invalid choice]' in err_text,
                    err_text,
                )
        finally:
            env.close()
            temp_ctx.__exit__(None, None, None)

    def test_all_eleven_trapping_scenarios_and_independent_switch_acceptance_at_both_pins(self):
        from gpu_engine.fidelity import native_view, reference_actions, toid

        for pin_label, showdown in _require_both_pin_roots():
            # Scenarios 1-4: Ditto & Mew transformed into non-Steel and Steel vs Magnet Pull,
            # both unrevealed and revealed (via Turn-0 Trace) for BOTH Ditto and Mew.
            for sc_name, p1_team, p2_team, setup_steps, expect_raw, expect_switch, expect_ability in (
                (
                    '1a_ditto_nonsteel_vs_magnetpull_unrevealed',
                    _make_filler_team(
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect', 'thunderbolt'], level=100, gender='N'),
                    ),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'naturalcure',
                ),
                (
                    '1b_ditto_nonsteel_vs_magnetpull_revealed',
                    _make_filler_team(
                        dict(species='Gardevoir', ability='Trace', moves=['protect'], level=100, gender='F'),
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    ),
                    # Turn 0: Gardevoir Traces Magnet Pull (revealing it) and switches to Snorlax (slot 2 -> action 5, freeing Magneton);
                    # Turn 1: Snorlax switches to Ditto (still at slot 1 -> action 4) while Magneton switches to Blissey;
                    # Turn 2: Ditto transforms into Blissey; Turn 3: Blissey switches back to Magneton.
                    [{'p1': 5, 'p2': 0}, {'p1': 4, 'p2': 4}, {'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'naturalcure',
                ),
                (
                    '2a_mew_nonsteel_vs_magnetpull_unrevealed',
                    _make_filler_team(
                        dict(species='Mew', ability='Synchronize', moves=['transform', 'protect'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect', 'thunderbolt'], level=100, gender='N'),
                    ),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'naturalcure',
                ),
                (
                    '2b_mew_nonsteel_vs_magnetpull_revealed',
                    _make_filler_team(
                        dict(species='Gardevoir', ability='Trace', moves=['protect'], level=100, gender='F'),
                        dict(species='Mew', ability='Synchronize', moves=['transform', 'protect'], level=100, gender='N'),
                    ),
                    _make_filler_team(
                        dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                        dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    ),
                    [{'p1': 4, 'p2': 0}, {'p1': 1, 'p2': 4}, {'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'naturalcure',
                ),
                (
                    '3a_ditto_steel_vs_magnetpull_unrevealed',
                    _make_filler_team(
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Skarmory', ability='Keen Eye', moves=['splash'], level=100, gender='M'),
                        dict(species='Magneton', ability='Magnet Pull', moves=['splash', 'thunderbolt'], level=100, gender='N'),
                    ),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    'hidden', False, 'keeneye',
                ),
                (
                    '3b_ditto_steel_vs_magnetpull_revealed',
                    _make_filler_team(
                        dict(species='Gardevoir', ability='Trace', moves=['splash'], level=100, gender='F'),
                        dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                    ),
                    _make_filler_team(
                        dict(species='Magneton', ability='Magnet Pull', moves=['splash'], level=100, gender='N'),
                        dict(species='Skarmory', ability='Keen Eye', moves=['splash'], level=100, gender='M'),
                    ),
                    # Turn 0: Gardevoir Traces Magnet Pull (revealing it) and switches to Ditto;
                    # Turn 1: Ditto transforms directly into revealed Magnet Pull Magneton (Steel).
                    [{'p1': 4, 'p2': 0}, {'p1': 0, 'p2': 0}],
                    'hidden', False, 'magnetpull',
                ),
                (
                    '4a_mew_steel_vs_magnetpull_unrevealed',
                    _make_filler_team(
                        dict(species='Mew', ability='Synchronize', moves=['transform', 'splash'], level=100, gender='N'),
                        dict(species='Snorlax', ability='Thick Fat', moves=['rest'], level=100, gender='M'),
                    ),
                    _make_filler_team(
                        dict(species='Skarmory', ability='Keen Eye', moves=['splash'], level=100, gender='M'),
                        dict(species='Magneton', ability='Magnet Pull', moves=['splash', 'thunderbolt'], level=100, gender='N'),
                    ),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    'hidden', False, 'keeneye',
                ),
                (
                    '4b_mew_steel_vs_magnetpull_revealed',
                    _make_filler_team(
                        dict(species='Gardevoir', ability='Trace', moves=['splash'], level=100, gender='F'),
                        dict(species='Mew', ability='Synchronize', moves=['transform', 'splash'], level=100, gender='N'),
                    ),
                    _make_filler_team(
                        dict(species='Magneton', ability='Magnet Pull', moves=['splash'], level=100, gender='N'),
                        dict(species='Skarmory', ability='Keen Eye', moves=['splash'], level=100, gender='M'),
                    ),
                    [{'p1': 4, 'p2': 0}, {'p1': 1, 'p2': 4}, {'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    'hidden', False, 'keeneye',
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
                        self.assertIs(mon.get('transformed'), True)
                        self.assertEqual(mon['ability'], expect_ability)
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
                    if sc_name in (
                        '1a_ditto_nonsteel_vs_magnetpull_unrevealed',
                        '2b_mew_nonsteel_vs_magnetpull_revealed',
                        '3a_ditto_steel_vs_magnetpull_unrevealed',
                        '4b_mew_steel_vs_magnetpull_revealed',
                    ):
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
                    dict(species='Pidgeot', ability='Keen Eye', moves=['splash'], level=100, gender='M'),
                    [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                    False, True, 'Flying', 'keeneye',
                ),
                (
                    '7_arenatrap_vs_transformed_levitate',
                    dict(species='Gengar', ability='Levitate', moves=['splash'], level=100, gender='M'),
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

            # Scenario 10: Species-possible trapper with a non-trapping ability (Sand Veil Dugtrio -> raw=False, switches legal;
            # also verify obtainable-abilities Showdown sets maybeTrapped=True with raw=False on the same matchup).
            with self.subTest(pin=pin_label, scenario='10_sand_veil_dugtrio_non_trapper'):
                p1_team = _make_filler_team(
                    dict(species='Snorlax', ability='Thick Fat', moves=['rest', 'protect'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Dugtrio', ability='Sand Veil', moves=['protect'], level=100, gender='M'),
                )
                # Direct Showdown check under obtainableabilities: maybeTrapped=True and trapped=False.
                probe_code = (
                    "const {Battle}=require(process.argv[1]+'/dist/sim/battle.js');"
                    "const b=new Battle({formatid:'gen3customgame@@@obtainableabilities',seed:[1,2,3,4]});"
                    "const [t1,t2]=JSON.parse(process.argv[2]);"
                    "b.setPlayer('p1',{name:'p1',team:t1});b.setPlayer('p2',{name:'p2',team:t2});"
                    "process.stdout.write(JSON.stringify({trapped:b.p1.active[0].trapped,maybeTrapped:b.p1.active[0].maybeTrapped}));"
                )
                probe_res = json.loads(subprocess.check_output(
                    [NODE, '-e', probe_code, str(showdown), json.dumps([p1_team, p2_team])], text=True,
                ))
                self.assertIs(probe_res['trapped'], False)
                self.assertIs(probe_res['maybeTrapped'], True)

                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    snap = env.snapshot()
                    _, parties, active = native_view(snap, original, metadata['vocabulary'])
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

        for pin_label, showdown in _require_both_pin_roots():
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

            # No living bench: raw False + maybeTrapped True (transformed Ditto vs Magnet Pull) offers moves only, zero switches.
            with self.subTest(pin=pin_label, control='no_living_bench'):
                p1_team = _make_filler_team(
                    dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                )
                p2_team = _make_filler_team(
                    dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    import jax.numpy as j
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0)
                    state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 4}, 1)
                    self.assertIs(snap.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('maybeTrapped'), True)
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

            # Visible Wrap partial trap (modelled -> raw True, diff == []) and Recharge hard lock (raw True, diff == []).
            with self.subTest(pin=pin_label, control='wrap_visible_partial_trap'):
                p1_team = _make_filler_team(
                    dict(species='Snorlax', ability='Thick Fat', moves=['rest', 'splash'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Dragonite', ability='Inner Focus', moves=['wrap', 'splash'], level=100, gender='M'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    trapped_seen = False
                    for idx in range(6):
                        state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 1, 'p2': 0}, idx)
                        _, parties, active = native_view(snap, original, metadata['vocabulary'])
                        if parties[0][active[0]]['trapped'] is True:
                            trapped_seen = True
                            break
                    self.assertTrue(trapped_seen, 'Wrap never landed within 6 turns')
                    self.assertIs(snap.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('trapped'), True)
                    reference_actions.table = table
                    _, _, diff, maps = reference_actions(env, state, snap, original, metadata['vocabulary'], random.Random(1), choose=False)
                    self.assertEqual(diff, [])
                    self.assertFalse(any(v >= 4 for v in maps['p1'].values()))
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

            with self.subTest(pin=pin_label, control='hyperbeam_recharge_lock'):
                p1_team = _make_filler_team(
                    dict(species='Cradily', ability='Suction Cups', moves=['hyperbeam', 'protect'], level=100, gender='M'),
                )
                p2_team = _make_filler_team(
                    dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0)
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
        turn-cap choose=False through run_one_game, and full old-vs-new default-path equivalence across all 4 classes."""
        import jax
        import jax.numpy as j
        import numpy as np
        from gpu_engine import state as state_mod, transition
        from gpu_engine.fidelity import (
            _step_reference,
            canonical,
            chance_tape,
            compare,
            native_view,
            reference_actions,
            request_slot,
            requested_seats,
            run_one_game,
            toid,
        )
        from gpu_engine.pin_gate import GameStepObserver
        from pokezero.showdown import showdown_choice_for_action

        def legacy_reference_actions(env, state, snapshot, original, vocab, rng, *, choose=True):
            """Exact pre-change reference_actions logic for paired default-path equivalence checks."""
            battle, _, active = native_view(snapshot, original, vocab)
            mask = np.asarray(transition.action_mask(state, reference_actions.table))[0]
            gpu, native, maps, differences = {}, {}, {}, []
            requested = requested_seats(state)
            native_requested = set(env.requested_players())
            expected_requested = {p for s, p in enumerate(('p1', 'p2')) if requested[s]}
            if native_requested != expected_requested:
                differences.append(dict(field='requested_players', showdown=sorted(native_requested), gpu=sorted(expected_requested)))
            for side, player in enumerate(('p1', 'p2')):
                mapping = {}
                if player in env.requested_players():
                    local = env._state_for_player(player)
                    request = snapshot.bridge_snapshot['boundaryRequests'][player]
                    for a, legal in enumerate(env.legal_actions(player)):
                        if not legal:
                            continue
                        choice = showdown_choice_for_action(local, a)
                        kind, number = choice.split()
                        number = int(number) - 1
                        if kind == 'switch':
                            identity = toid(battle['sides'][side]['pokemon'][number]['set']['species'])
                            target = original[side].index(identity)
                            translated = 4 + [s for s in range(6) if s != active[side]].index(target)
                        else:
                            name = canonical(request['active'][0]['moves'][number]['id'])
                            own = [canonical(vocab['moves'][int(x)]) for x in state.moves[0, side, active[side]]]
                            translated = request_slot(name, own)
                            if translated < 0:
                                differences.append(dict(field=player + ':action_identity', showdown=name, gpu=own))
                                continue
                        mapping[a] = translated
                expected = set(np.flatnonzero(mask[side]).tolist()) if requested[side] else set()
                actual = set(mapping.values())
                if expected != actual:
                    differences.append(dict(field=player + ':legal_actions', showdown=sorted(actual), gpu=sorted(expected)))
                if mapping and choose:
                    chosen = rng.choice(sorted(mapping))
                    native[player] = chosen
                    gpu[side] = mapping[chosen]
                maps[player] = mapping
            return native, j.array([[gpu.get(0, 0), gpu.get(1, 0)]], j.int32), differences, maps

        for pin_label, showdown in _require_both_pin_roots():
            with self.subTest(pin=pin_label):
                # Real gen3customgame maybeTrapped=True, trapped=False boundary: Ditto transformed into Blissey vs Magneton.
                p1_team = _make_filler_team(
                    dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N'),
                )
                p2_team = _make_filler_team(
                    dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                    dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                )
                metadata, table, state = _build_metadata_and_state(showdown, p1_team, p2_team)
                original = [[toid(m['species']) for m in p1_team], [toid(m['species']) for m in p2_team]]
                p1_packed, p2_packed = _pack_teams(showdown, [p1_team, p2_team])
                temp_ctx, _, control, audit, env = self._open_coupled_env(showdown, state, p1_packed, p2_packed)
                try:
                    state, _, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 0}, 0)
                    state, snap, _ = self._coupled_step(env, control, audit, state, table, metadata, original, {'p1': 0, 'p2': 4}, 1)
                    self.assertIs(snap.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('maybeTrapped'), True)
                    reference_actions.table = table

                    # Direction 1: inject 'hidden' on untrapped GPU state -> LEGAL_ACTION_MISMATCH before advancing.
                    mut_snap = copy.deepcopy(snap)
                    mut_snap.bridge_snapshot['battle']['sides'][0]['pokemon'][0]['trapped'] = 'hidden'
                    policy = random.Random(7)
                    before_rng = policy.getstate()
                    _, _, diff1, _ = reference_actions(env, state, mut_snap, original, metadata['vocabulary'], policy, choose=False)
                    self.assertTrue(any(d['field'] == 'p1:legal_actions' for d in diff1), diff1)
                    self.assertEqual(policy.getstate(), before_rng)

                    # Direction 2: GPU thinks p1 is trapped (ROOTED volatile bit), simulator says False -> LEGAL_ACTION_MISMATCH.
                    trapped_gpu = state._replace(volatile=state.volatile.at[0, 0, 0].set(j.uint32(state_mod.ROOTED)))
                    _, _, diff2, _ = reference_actions(env, trapped_gpu, snap, original, metadata['vocabulary'], random.Random(7), choose=False)
                    self.assertTrue(any(d['field'] == 'p1:legal_actions' for d in diff2), diff2)
                finally:
                    env.close()
                    temp_ctx.__exit__(None, None, None)

                # Turn-cap choose=False check (fidelity.py:472) through run_one_game ending on maybeTrapped=True, raw=False.
                meta_tc, tbl_tc, st_tc = _build_metadata_and_state(showdown, p1_team, p2_team)
                reference_actions.table = tbl_tc
                advance = jax.jit(lambda s, a: transition.step(s, a, tbl_tc))
                turn_cap_calls = []
                step_script = iter([{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}])
                orig_ref = reference_actions

                def spy_ref(env_, st_, snap_, orig_, vocab_, rng_, *, choose=True):
                    before_s = rng_.getstate()
                    out = orig_ref(env_, st_, snap_, orig_, vocab_, rng_, choose=choose)
                    if not choose:
                        self.assertEqual(rng_.getstate(), before_s)
                        turn_cap_calls.append((snap_.bridge_snapshot['boundaryRequests']['p1']['active'][0].get('maybeTrapped'), out[2]))
                        return out
                    act = next(step_script)
                    gpu_a = j.array([[out[3]['p1'][act['p1']], out[3]['p2'][act['p2']]]], j.int32)
                    return act, gpu_a, out[2], out[3]

                with patch('gpu_engine.fidelity.reference_actions', side_effect=spy_ref) as mock_ref:
                    mock_ref.table = tbl_tc
                    row_tc = run_one_game(
                        st_tc, p1_packed, p2_packed, meta_tc, showdown, NODE, 'gen3customgame', advance,
                        game=99010, seed_offset=10, turn_cap=2, request_cap=5,
                    )
                self.assertEqual(row_tc['status'], 'MATCHED_THROUGH_TURN2')
                self.assertEqual(len(turn_cap_calls), 1)
                self.assertIs(turn_cap_calls[0][0], True)
                self.assertEqual(turn_cap_calls[0][1], [])

                # Full paired old-vs-new default-path equivalence across all 4 required classes:
                # ordinary, genuinely trapped (Shadow Tag), forced replacement (Baton Pass), maybeTrapped-but-move-selected.
                default_cases = (
                    (
                        'ordinary',
                        _make_filler_team(dict(species='Snorlax', ability='Thick Fat', moves=['rest', 'protect'], level=100, gender='M')),
                        _make_filler_team(dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F')),
                        [],
                        None,
                    ),
                    (
                        'genuinely_trapped',
                        _make_filler_team(dict(species='Wobbuffet', ability='Shadow Tag', moves=['splash'], level=100, gender='M')),
                        _make_filler_team(dict(species='Wynaut', ability='Shadow Tag', moves=['splash'], level=100, gender='F')),
                        [],
                        None,
                    ),
                    (
                        'forced_replacement',
                        _make_filler_team(dict(species='Ninjask', ability='Speed Boost', moves=['batonpass'], level=100, gender='M')),
                        _make_filler_team(dict(species='Wobbuffet', ability='Shadow Tag', moves=['splash'], level=100, gender='F')),
                        [{'p1': 0, 'p2': 0}],
                        None,
                    ),
                    (
                        'maybe_trapped_move_selected',
                        _make_filler_team(dict(species='Ditto', ability='Limber', moves=['transform'], level=100, gender='N')),
                        _make_filler_team(
                            dict(species='Blissey', ability='Natural Cure', moves=['softboiled'], level=100, gender='F'),
                            dict(species='Magneton', ability='Magnet Pull', moves=['protect'], level=100, gender='N'),
                        ),
                        [{'p1': 0, 'p2': 0}, {'p1': 0, 'p2': 4}],
                        {'p1': 0, 'p2': 0},
                    ),
                )
                for cls_name, c_p1, c_p2, pre_steps, forced_native in default_cases:
                    with self.subTest(pin=pin_label, default_class=cls_name):
                        meta_c, tbl_c, st_c = _build_metadata_and_state(showdown, c_p1, c_p2)
                        orig_c = [[toid(m['species']) for m in c_p1], [toid(m['species']) for m in c_p2]]
                        p1_c, p2_c = _pack_teams(showdown, [c_p1, c_p2])
                        reference_actions.table = tbl_c

                        def run_one_side(use_new: bool):
                            ctx, _, ctrl, aud, e = self._open_coupled_env(showdown, st_c, p1_c, p2_c)
                            try:
                                cur = st_c
                                for i_pre, act_pre in enumerate(pre_steps):
                                    cur, _, _ = self._coupled_step(e, ctrl, aud, cur, tbl_c, meta_c, orig_c, act_pre, i_pre)
                                snap_b = e.snapshot()
                                obs_b = GameStepObserver()
                                checked_i = []
                                compare(cur, snap_b, orig_c, meta_c['vocabulary'], initial=True, full_state=True, checked=checked_i)
                                obs_b.on_initial(0, snap_b, [], orig_c, meta_c['vocabulary'])
                                obs_b.on_compared(0, -1, cur, None, [], checked_i)

                                rng_b = random.Random(42)
                                if use_new:
                                    nat, gpu_a, diff_b, maps_b = reference_actions(e, cur, snap_b, orig_c, meta_c['vocabulary'], rng_b)
                                else:
                                    nat, gpu_a, diff_b, maps_b = legacy_reference_actions(e, cur, snap_b, orig_c, meta_c['vocabulary'], rng_b)
                                rng_after = rng_b.getstate()
                                if forced_native is not None:
                                    nat = dict(forced_native)
                                    gpu_a = j.array([[maps_b['p1'][nat['p1']], maps_b['p2'][nat['p2']]]], j.int32)

                                orig_step = e.step
                                orig_submit = e._submit_step_choices
                                in_step = [False]
                                step_count = [0]
                                direct_submit = [0]
                                captured_payload = []

                                def w_step(actions):
                                    step_count[0] += 1
                                    in_step[0] = True
                                    try:
                                        return orig_step(actions)
                                    finally:
                                        in_step[0] = False

                                def w_submit(*, choices, payload, **kw):
                                    if not in_step[0]:
                                        direct_submit[0] += 1
                                    captured_payload.append((dict(choices), dict(payload)))
                                    return orig_submit(choices=choices, payload=payload, **kw)

                                tape = chance_tape(cur, 99100, len(pre_steps), None)
                                ctrl.write_text(json.dumps(tape))
                                try:
                                    with patch.object(e, 'step', side_effect=w_step), \
                                         patch.object(e, '_submit_step_choices', side_effect=w_submit):
                                        if use_new:
                                            _step_reference(e, nat, snap_b, orig_c, meta_c['vocabulary'])
                                        else:
                                            e.step(nat)
                                finally:
                                    ctrl.unlink(missing_ok=True)
                                evs = [json.loads(line) for line in aud.read_text().splitlines()] if aud.exists() else []
                                if aud.exists():
                                    aud.unlink()
                                next_st = jax.block_until_ready(transition.step(cur, gpu_a, tbl_c)).state
                                next_snap = e.snapshot()
                                checked_p = []
                                post_diff = compare(next_st, next_snap, orig_c, meta_c['vocabulary'], full_state=True, checked=checked_p)
                                self.assertEqual(post_diff, [])
                                obs_b.on_compared(0, 0, next_st, maps_b, evs, checked_p)
                                rec_b = obs_b.game_record(dict(status='MATCHED_THROUGH_TURN1'))
                                # Strip battleId token (per-process counter) when comparing payload structure/choices.
                                norm_payload = [(ch, {k: v for k, v in pl.items() if k != 'battleId'}) for ch, pl in captured_payload]
                                return dict(
                                    maps=maps_b, diff=diff_b, nat=nat, gpu_a=gpu_a.tolist(), rng_after=rng_after,
                                    step_count=step_count[0], direct_submit=direct_submit[0],
                                    payload=norm_payload, audit=evs,
                                    post_hp=np.asarray(next_st.hp).tolist(),
                                    post_active=np.asarray(next_st.active).tolist(),
                                    digest=rec_b['comparison_digest'],
                                )
                            finally:
                                e.close()
                                ctx.__exit__(None, None, None)

                        old_r = run_one_side(False)
                        new_r = run_one_side(True)
                        self.assertEqual(new_r['step_count'], 1)
                        self.assertEqual(new_r['direct_submit'], 0)
                        self.assertEqual(new_r['nat'], old_r['nat'])
                        self.assertEqual(new_r['gpu_a'], old_r['gpu_a'])
                        self.assertEqual(new_r['payload'], old_r['payload'])
                        self.assertEqual(new_r['audit'], old_r['audit'])
                        self.assertEqual(new_r['post_hp'], old_r['post_hp'])
                        self.assertEqual(new_r['post_active'], old_r['post_active'])
                        if cls_name != 'maybe_trapped_move_selected':
                            self.assertEqual(new_r['maps'], old_r['maps'])
                            self.assertEqual(new_r['diff'], old_r['diff'])
                            self.assertEqual(new_r['rng_after'], old_r['rng_after'])
                            self.assertEqual(new_r['digest'], old_r['digest'])
                        else:
                            # On maybeTrapped-but-move-selected: new resolves the false mismatch while executing identically.
                            self.assertEqual(new_r['diff'], [])
                            self.assertTrue(any(d['field'] == 'p1:legal_actions' for d in old_r['diff']))

                # Rejected exceptional submission stays HARNESS_ERROR (never retries or swallows).
                p1_rej = _make_filler_team(dict(species='Snorlax', ability='Thick Fat', moves=['rest', 'protect'], level=100, gender='M'))
                p2_trapper = _make_filler_team(
                    dict(species='Dugtrio', ability='Arena Trap', moves=['protect'], level=100, gender='M'),
                )
                meta_t, tbl_t, st_t = _build_metadata_and_state(showdown, p1_rej, p2_trapper)
                p1_pk, p2_pk = _pack_teams(showdown, [p1_rej, p2_trapper])
                reference_actions.table = tbl_t
                adv_t = jax.jit(lambda s, a: transition.step(s, a, tbl_t))

                def force_bad_exceptional(env_, st_, snap_, orig_, vocab_, rng_, *, choose=True):
                    snap_.bridge_snapshot['battle']['sides'][0]['pokemon'][0]['trapped'] = False
                    return {'p1': 4, 'p2': 0}, j.array([[4, 0]], j.int32), [], {'p1': {4: 4}, 'p2': {0: 0}}

                with patch('gpu_engine.fidelity.reference_actions', side_effect=force_bad_exceptional):
                    row = run_one_game(
                        st_t, p1_pk, p2_pk, meta_t, showdown, NODE, 'gen3customgame', adv_t,
                        game=99001, seed_offset=1, turn_cap=2, request_cap=4,
                    )
                self.assertEqual(row['status'], 'HARNESS_ERROR')
                err_text = str(row.get('error', '')).lower()
                self.assertIn('unavailable choice', err_text)
                self.assertIn('trapped', err_text)


if __name__ == '__main__':
    unittest.main()
