"""Commit 4 tests: W and P switch-legality readers, LocalShowdownEnv threading, and LiveProtocolActor validation.

Exercises the actual wire (v4_encoder / private_actions / private_requests) and Python
(showdown.normalize_for_player / observation_from_player_state / LocalShowdownEnv) readers plus
LiveProtocolActor.decide / tentative_switch / retry_trapped_switch on:
  - initial hidden-trap request (maybeTrapped: true, trapped absent),
  - accepted / ordinary non-trapped follow-up request,
  - rewritten request after refusal (trapped: true, with and without maybeTrapped),
  - visible trap (trapped: true) and forced switch (forceSwitch: [true]),
for BOTH declared December ('request', namespace 7b329f90...) and preserved April ('execution',
namespace 7fa8eb23...). Also tests malformed, string-subclass, absent, and cross-convention refusals.
"""
from __future__ import annotations

import json
import random
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from gpu_engine.encoder_parity_policy import compare_numeric
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.belief import PublicBattleBeliefEngine
from pokezero.live_protocol_actor import (
    ActorContract,
    CHAMPION_SHOWDOWN_REVISION,
    LiveProtocolActor,
    OwnedProvider,
    RawPolicy,
    SHAPES,
    _request_targets,
)
from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
from pokezero.observation import resolve_switch_legality
from pokezero.policy import PolicyDecision
from pokezero.showdown import (
    ACTION_CANDIDATE_TOKEN_OFFSET,
    DEFAULT_OBSERVATION_FEATURE_MASKS,
    NUMERIC_LEGAL,
    V4_REPLAY_OBSERVATION_SPEC,
    _ReplayParser,
    _legal_action_mask,
    normalize_for_player,
    observation_from_player_state,
    parse_showdown_replay,
)

DEC_SOURCE = 'sets-24c80eef'
DEC_REV = ENGINE_MECHANICS_REVISION
APRIL_REV = CHAMPION_SHOWDOWN_REVISION
APRIL_NAMESPACE = '7fa8eb235ed3a44363a40e7765af9505f4a0fadb71ca420c71f17767d61f42b4'
DEC_REQUEST_NAMESPACE = '7b329f90fd15b13396fe840a1f8d7e1d6594b27ed958a4dc8f70c49ca7050b01'
MOVE_TOKEN_SLICE = slice(ACTION_CANDIDATE_TOKEN_OFFSET, ACTION_CANDIDATE_TOKEN_OFFSET + 4)
SWITCH_TOKEN_SLICE = slice(ACTION_CANDIDATE_TOKEN_OFFSET + 4, ACTION_CANDIDATE_TOKEN_OFFSET + 9)


class _SubStr(str):
    """String subclass equal to a valid convention; must be refused by exact-type checks."""


BAD_CONVENTIONS = (
    None,
    True,
    False,
    0,
    1,
    '',
    'REQUEST',
    'EXECUTION',
    'shadow',
    _SubStr('request'),
    _SubStr('execution'),
)


def _make_request(
    owner: int = 0,
    *,
    rqid: int = 3,
    maybe_trapped: bool = False,
    trapped: bool = False,
    force_switch: bool = False,
    names: tuple[str, ...] = ('Gardevoir', 'Snorlax'),
    active_index: int = 1,
) -> dict:
    pokemon = [
        {
            'ident': f'p{owner + 1}: {name}',
            'details': f'{name}, L80',
            'condition': '120/247' if i == active_index else '120/240',
            'active': i == active_index,
            'ability': 'Immunity' if owner == 0 else 'Pressure',
            'item': 'Leftovers',
            'moves': ['bodyslam', 'surf'],
            'stats': {'atk': 151, 'def': 160, 'spa': 170, 'spd': 180, 'spe': 190},
        }
        for i, name in enumerate(names)
    ]
    req: dict = {'rqid': rqid, 'side': {'id': f'p{owner + 1}', 'pokemon': pokemon}}
    if force_switch:
        req['forceSwitch'] = [True]
    else:
        active_entry: dict = {
            'moves': [
                {'id': 'bodyslam', 'pp': 10, 'maxpp': 24},
                {'id': 'surf', 'pp': 12, 'maxpp': 24},
            ]
        }
        if maybe_trapped:
            active_entry['maybeTrapped'] = True
        if trapped:
            active_entry['trapped'] = True
        req['active'] = [active_entry]
    return req


def _assert_request_preconditions(
    case: unittest.TestCase,
    req: dict,
    *,
    expected_shown: tuple[bool, ...],
    expected_execution: tuple[bool, ...],
    maybe_trapped: bool = False,
    trapped: bool = False,
    force_switch: bool = False,
) -> None:
    """Assert request-0 preconditions explicitly so no scenario can pass vacuously."""
    if force_switch:
        case.assertEqual(req.get('forceSwitch'), [True])
        case.assertNotIn('active', req)
    else:
        case.assertNotIn('forceSwitch', req)
        active = req['active'][0]
        case.assertIs(active.get('maybeTrapped') is True, maybe_trapped)
        case.assertIs(active.get('trapped') is True, trapped)
    case.assertEqual(_legal_action_mask(req, allow_maybe_trapped=True), expected_shown)
    case.assertEqual(_legal_action_mask(req, allow_maybe_trapped=False), expected_execution)
    if maybe_trapped and not trapped and not force_switch:
        case.assertNotEqual(expected_shown, expected_execution)


class WireAndPythonSwitchLegalityParityTests(unittest.TestCase):
    """Real W (v4_encoder / private_actions / private_requests) vs P (showdown) tensor parity."""

    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jnp
        import test_gpu_engine_v4_encoder as base_v4
        from gpu_engine import private_actions, private_requests, public_inputs, public_wire, v4_encoder

        base_v4.V4EncoderTests.setUpClass()
        cls.jax = jax
        cls.jnp = jnp
        cls.e = v4_encoder
        cls.private_actions = private_actions
        cls.private_requests = private_requests
        cls.public_inputs = public_inputs
        cls.public_wire = public_wire
        cls.public = base_v4.V4EncoderTests.public
        cls.source = base_v4.V4EncoderTests.source
        cls.dex = base_v4.V4EncoderTests.inputdex
        cls.vocab = base_v4.V4EncoderTests.vocab
        cls.base_masks = dict(base_v4.V4EncoderTests.masks)

        cls.catalog_execution = v4_encoder.compile_encoder(
            cls.source,
            cls.dex,
            cls.vocab,
            checkpoint_sha256='a' * 64,
            feature_masks=dict(cls.base_masks),
            simulator_revision=APRIL_REV,
        )
        cls.catalog_request = v4_encoder.compile_encoder(
            cls.source,
            cls.dex,
            cls.vocab,
            checkpoint_sha256='a' * 64,
            feature_masks=dict(cls.base_masks, switch_legality='request'),
            simulator_revision=DEC_REV,
        )
        cls.lines = [
            *cls.public.prefix,
            '|turn|1',
            '|move|p1a: Snorlax|Body Slam|p2a: Absol',
            '|-damage|p2a: Absol|75/100',
        ]
        cls._fold = {}
        cls._enc = {}
        cls._folded_state = {}
        for key, cat in (('execution', cls.catalog_execution), ('request', cls.catalog_request)):
            fold_fn = jax.jit(lambda s, c, _cat=cat: v4_encoder.fold_chunk(s, c, _cat))
            enc_fn = jax.jit(lambda s, o, p, _cat=cat: v4_encoder.encode(s, o, _cat, observer_sides=p))
            cls._fold[key] = fold_fn
            cls._enc[key] = enc_fn
            proj = public_wire.project_lines(public_wire.WireState(), cls.lines, **v4_encoder.wire_kwargs(cat))[1]
            bindings = {
                name: np.asarray(getattr(proj[0], name), np.uint32)
                for name in (
                    'species_binding', 'ability_binding', 'move_binding', 'item_binding',
                    'context_binding', 'field_binding', 'active_binding', 'damage_binding',
                    'type_binding', 'sleep_binding', 'toxic_binding', 'tendency_binding',
                )
            }
            events = [ev for p in proj for ev in p.events]
            state = v4_encoder.initialize(cat, stream_ids=jnp.array([1], jnp.int32))
            for chunk in public_inputs.pack_chunks(
                np.arange(1, 2, dtype=np.int32),
                [events],
                source_binding=cat.source.device.binding,
                **bindings,
            ):
                state, err = fold_fn(state, chunk)
                assert err.tolist() == [0]
            cls._folded_state[key] = state

    def _encode_wire_and_python(self, raw_request: dict, *, convention: str, owner: int = 0):
        cat = self.catalog_request if convention == 'request' else self.catalog_execution
        rev = DEC_REV if convention == 'request' else APRIL_REV
        own = self.e.parse_own_requests(cat, [raw_request], owner_sides=[owner])
        w_out = self._enc[convention](
            self._folded_state[convention], own, self.jnp.array([owner], self.jnp.int32)
        ).observation
        self.assertEqual(w_out.admitted.tolist(), [True])

        replay = parse_showdown_replay(
            [*self.lines, '|request|' + json.dumps(raw_request)],
            battle_id='switch-legality-fixture',
            simulator_revision=rev,
        )
        state = normalize_for_player(
            replay,
            player_id=f'p{owner + 1}',
            configured_showdown_slot=f'p{owner + 1}',
            format_id='gen3randombattle',
            set_source=self.public.source,
            simulator_revision=rev,
            switch_legality=convention,
        )
        p_masks = replace(
            DEFAULT_OBSERVATION_FEATURE_MASKS,
            exact_state=True,
            opponent_tendency_stats_block=True,
            feature_pack_last_move=True,
            transition_token_budget=0,
            switch_legality=convention,
        )
        p_out = observation_from_player_state(
            state,
            category_vocab=self.vocab,
            spec=V4_REPLAY_OBSERVATION_SPEC,
            dex=cat.dex,
            feature_masks=p_masks,
        )
        return w_out, p_out

    def _assert_wp_parity_and_legality(
        self,
        raw_request: dict,
        *,
        convention: str,
        expected_mask: tuple[bool, ...],
        owner: int = 0,
    ):
        w_out, p_out = self._encode_wire_and_python(raw_request, convention=convention, owner=owner)
        w_mask = tuple(bool(x) for x in np.asarray(w_out.legal_action_mask[0]))
        p_mask = tuple(bool(x) for x in p_out.legal_action_mask)
        self.assertEqual(w_mask, expected_mask)
        self.assertEqual(p_mask, expected_mask)

        w_num = np.asarray(w_out.numeric_features[0])
        p_num = np.asarray(p_out.numeric_features, dtype=np.float32)
        expected_move_legal = [1.0 if m else 0.0 for m in expected_mask[:4]]
        expected_switch_legal = [1.0 if m else 0.0 for m in expected_mask[4:]]
        self.assertEqual(w_num[MOVE_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), expected_move_legal)
        self.assertEqual(p_num[MOVE_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), expected_move_legal)
        self.assertEqual(w_num[SWITCH_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), expected_switch_legal)
        self.assertEqual(p_num[SWITCH_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), expected_switch_legal)

        # Full five-tensor parity between W and P under the approved encoder_parity_policy
        # (exact float32 equality on all 128 non-cumulative columns, <=1 ULP on the 4 cumulative columns).
        bad, ulps = compare_numeric(w_num, p_num)
        self.assertFalse(
            bool(bad.any()),
            f'numeric mismatch under encoder_parity_policy at {np.argwhere(bad).tolist()} '
            f'(ulps={ulps[bad].tolist()})',
        )
        self.assertTrue(np.array_equal(np.asarray(w_out.categorical_ids[0]), np.asarray(p_out.categorical_ids)))
        self.assertTrue(np.array_equal(np.asarray(w_out.token_type_ids[0]), np.asarray(p_out.token_type_ids)))
        self.assertTrue(np.array_equal(np.asarray(w_out.attention_mask[0]), np.asarray(p_out.attention_mask)))
        self.assertTrue(np.array_equal(np.asarray(w_out.legal_action_mask[0]), np.asarray(p_out.legal_action_mask)))
        return w_out, p_out

    def test_initial_accepted_rewritten_visible_and_forced_requests_under_both_conventions(self):
        # 2-mon party (active index 1, alive bench index 0) -> moves 0,1 legal; switch 0 (action 4) is the bench slot.
        moves_and_switch = (True, True, False, False, True, False, False, False, False)
        moves_only = (True, True, False, False, False, False, False, False, False)
        forced_switch_only = (False, False, False, False, True, False, False, False, False)

        # 1. Initial hidden-trap request (maybeTrapped: true, trapped absent).
        initial_maybe = _make_request(0, rqid=3, maybe_trapped=True, trapped=False)
        _assert_request_preconditions(
            self,
            initial_maybe,
            expected_shown=moves_and_switch,
            expected_execution=moves_only,
            maybe_trapped=True,
            trapped=False,
        )
        self._assert_wp_parity_and_legality(initial_maybe, convention='request', expected_mask=moves_and_switch)
        self._assert_wp_parity_and_legality(initial_maybe, convention='execution', expected_mask=moves_only)

        # 2. Accepted / ordinary non-trapped follow-up request (false-positive maybeTrapped cleared / normal turn).
        accepted = _make_request(0, rqid=4, maybe_trapped=False, trapped=False)
        _assert_request_preconditions(
            self,
            accepted,
            expected_shown=moves_and_switch,
            expected_execution=moves_and_switch,
            maybe_trapped=False,
            trapped=False,
        )
        self._assert_wp_parity_and_legality(accepted, convention='request', expected_mask=moves_and_switch)
        self._assert_wp_parity_and_legality(accepted, convention='execution', expected_mask=moves_and_switch)

        # 3. Rewritten request after hidden-trap switch refusal (trapped: true, without or with maybeTrapped).
        for keep_maybe in (False, True):
            with self.subTest(rewritten_keep_maybe=keep_maybe):
                rewritten = _make_request(0, rqid=5, maybe_trapped=keep_maybe, trapped=True)
                _assert_request_preconditions(
                    self,
                    rewritten,
                    expected_shown=moves_only,
                    expected_execution=moves_only,
                    maybe_trapped=keep_maybe,
                    trapped=True,
                )
                self._assert_wp_parity_and_legality(rewritten, convention='request', expected_mask=moves_only)
                self._assert_wp_parity_and_legality(rewritten, convention='execution', expected_mask=moves_only)

        # 4. Forced switch overrides trapping under both conventions.
        forced = _make_request(0, rqid=6, force_switch=True)
        _assert_request_preconditions(
            self,
            forced,
            expected_shown=forced_switch_only,
            expected_execution=forced_switch_only,
            force_switch=True,
        )
        self._assert_wp_parity_and_legality(forced, convention='request', expected_mask=forced_switch_only)
        self._assert_wp_parity_and_legality(forced, convention='execution', expected_mask=forced_switch_only)

    def test_april_execution_default_matches_explicit_execution_on_all_five_observation_tensors(self):
        # Calling parse_action_request / normalize_for_player / observation_from_player_state with
        # omitted switch_legality produces byte-identical packets and all five observation tensors
        # compared to explicit 'execution' on the sensitive maybeTrapped request.
        raw = _make_request(0, rqid=3, maybe_trapped=True)
        default_packet = self.private_requests.parse_action_request(raw, owner_side=0)
        explicit_packet = self.private_requests.parse_action_request(raw, owner_side=0, switch_legality='execution')
        for field_name, d_val, e_val in zip(default_packet._fields, default_packet, explicit_packet):
            self.assertTrue(
                np.array_equal(np.asarray(d_val), np.asarray(e_val)),
                f'ActionRequest field {field_name} differed between omitted and explicit execution',
            )
        self.assertTrue(bool(default_packet.trapped))
        request_packet = self.private_requests.parse_action_request(raw, owner_side=0, switch_legality='request')
        self.assertFalse(bool(request_packet.trapped))

        replay = parse_showdown_replay(
            [*self.lines, '|request|' + json.dumps(raw)],
            battle_id='april-default',
            simulator_revision=APRIL_REV,
        )
        default_state = normalize_for_player(
            replay,
            player_id='p1',
            configured_showdown_slot='p1',
            format_id='gen3randombattle',
            set_source=self.public.source,
            simulator_revision=APRIL_REV,
        )
        explicit_state = normalize_for_player(
            replay,
            player_id='p1',
            configured_showdown_slot='p1',
            format_id='gen3randombattle',
            set_source=self.public.source,
            simulator_revision=APRIL_REV,
            switch_legality='execution',
        )
        self.assertEqual(default_state.legal_action_mask, explicit_state.legal_action_mask)
        self.assertEqual(default_state.legal_action_mask, _legal_action_mask(raw, allow_maybe_trapped=False))

        omitted_masks = replace(
            DEFAULT_OBSERVATION_FEATURE_MASKS,
            exact_state=True,
            opponent_tendency_stats_block=True,
            feature_pack_last_move=True,
            transition_token_budget=0,
        )
        explicit_masks = replace(omitted_masks, switch_legality='execution')
        default_obs = observation_from_player_state(
            default_state,
            category_vocab=self.vocab,
            spec=V4_REPLAY_OBSERVATION_SPEC,
            dex=self.catalog_execution.dex,
            feature_masks=omitted_masks,
        )
        explicit_obs = observation_from_player_state(
            explicit_state,
            category_vocab=self.vocab,
            spec=V4_REPLAY_OBSERVATION_SPEC,
            dex=self.catalog_execution.dex,
            feature_masks=explicit_masks,
        )
        self.assertEqual(default_obs.numeric_features, explicit_obs.numeric_features)
        self.assertEqual(default_obs.categorical_ids, explicit_obs.categorical_ids)
        self.assertEqual(default_obs.token_type_ids, explicit_obs.token_type_ids)
        self.assertEqual(default_obs.attention_mask, explicit_obs.attention_mask)
        self.assertEqual(default_obs.legal_action_mask, explicit_obs.legal_action_mask)

        # W catalog compiled without serialized switch_legality (April checkpoint) matches explicit 'execution' on all 5 tensors.
        w_omitted, p_explicit = self._encode_wire_and_python(raw, convention='execution', owner=0)
        self.assertTrue(np.array_equal(np.asarray(w_omitted.categorical_ids[0]), np.asarray(default_obs.categorical_ids)))
        self.assertTrue(np.array_equal(np.asarray(w_omitted.token_type_ids[0]), np.asarray(default_obs.token_type_ids)))
        self.assertTrue(np.array_equal(np.asarray(w_omitted.attention_mask[0]), np.asarray(default_obs.attention_mask)))
        self.assertTrue(np.array_equal(np.asarray(w_omitted.legal_action_mask[0]), np.asarray(default_obs.legal_action_mask)))
        bad, ulps = compare_numeric(
            np.asarray(w_omitted.numeric_features[0]),
            np.asarray(p_explicit.numeric_features, dtype=np.float32),
        )
        self.assertFalse(bool(bad.any()), f'April omitted vs explicit W/P mismatch ulps={ulps[bad].tolist()}')

    def test_malformed_and_subclass_switch_legality_refused_in_w_and_p_readers(self):
        raw = _make_request(0, rqid=3, maybe_trapped=True)
        replay = parse_showdown_replay(
            [*self.lines, '|request|' + json.dumps(raw)],
            battle_id='bad-convention',
            simulator_revision=DEC_REV,
        )
        valid_state = normalize_for_player(
            replay,
            player_id='p1',
            configured_showdown_slot='p1',
            format_id='gen3randombattle',
            set_source=self.public.source,
            simulator_revision=DEC_REV,
            switch_legality='request',
        )

        for bad in BAD_CONVENTIONS:
            with self.subTest(bad=repr(bad), typ=type(bad).__name__):
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    self.private_requests.parse_action_request(raw, owner_side=0, switch_legality=bad)
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    self.private_actions.parse_action_facts(
                        raw,
                        owner_side=0,
                        vocabulary=self.vocab,
                        catalog=self.catalog_request.actions,
                        switch_legality=bad,
                    )
                forged_cat = replace(self.catalog_request, masks=SimpleNamespace(switch_legality=bad))
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    self.e.parse_own_requests(forged_cat, [raw], owner_sides=[0])
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    normalize_for_player(
                        replay,
                        player_id='p1',
                        configured_showdown_slot='p1',
                        format_id='gen3randombattle',
                        set_source=self.public.source,
                        simulator_revision=DEC_REV,
                        switch_legality=bad,
                    )
                forged_masks = replace(DEFAULT_OBSERVATION_FEATURE_MASKS)
                object.__setattr__(forged_masks, 'switch_legality', bad)
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    observation_from_player_state(
                        valid_state,
                        category_vocab=self.vocab,
                        spec=V4_REPLAY_OBSERVATION_SPEC,
                        dex=self.catalog_request.dex,
                        feature_masks=forged_masks,
                    )

        # Forged catalog missing switch_legality attribute altogether must also refuse.
        missing_attr_cat = replace(self.catalog_request, masks=SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
            self.e.parse_own_requests(missing_attr_cat, [raw], owner_sides=[0])

        # Real-instance deletion controls on real Masks and ObservationFeatureMasks for BOTH conventions:
        # deleting switch_legality from a current-schema instance must NOT fall through to class default 'execution'.
        for convention, base_cat in (('execution', self.catalog_execution), ('request', self.catalog_request)):
            with self.subTest(deleted_real_masks=convention):
                real_w_masks = replace(base_cat.masks)
                object.__delattr__(real_w_masks, 'switch_legality')
                deleted_cat = replace(base_cat, masks=real_w_masks)
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    self.e.parse_own_requests(deleted_cat, [raw], owner_sides=[0])

                real_p_masks = replace(
                    DEFAULT_OBSERVATION_FEATURE_MASKS,
                    exact_state=True,
                    opponent_tendency_stats_block=True,
                    feature_pack_last_move=True,
                    transition_token_budget=0,
                    switch_legality=convention,
                )
                object.__delattr__(real_p_masks, 'switch_legality')
                with self.assertRaisesRegex(ValueError, 'switch_legality is missing from ObservationFeatureMasks'):
                    observation_from_player_state(
                        valid_state,
                        category_vocab=self.vocab,
                        spec=V4_REPLAY_OBSERVATION_SPEC,
                        dex=self.catalog_request.dex,
                        feature_masks=real_p_masks,
                    )

        # Genuinely legacy non-ObservationFeatureMasks April stand-in (absent on both instance and class) resolves 'execution'.
        self.assertEqual(resolve_switch_legality(SimpleNamespace(exact_state=True), context='legacy'), 'execution')
        # None feature_masks is refused.
        with self.assertRaisesRegex(ValueError, 'non-None feature_masks'):
            resolve_switch_legality(None, context='legacy')

        # __slots__ carrier controls (no __dict__):
        # - Populated slot positives for both conventions;
        # - Deleted slot negatives for both conventions (must refuse, never fall back to 'execution');
        # - Genuinely legacy slotless-field carrier positive (no switch_legality on instance or class -> 'execution').
        class _SlottedMasks:
            __slots__ = ('switch_legality',)

            def __init__(self, value: str):
                self.switch_legality = value

        class _LegacySlottedMasks:
            __slots__ = ('exact_state',)

            def __init__(self):
                self.exact_state = True

        for convention in ('execution', 'request'):
            with self.subTest(slotted=convention):
                populated = _SlottedMasks(convention)
                self.assertEqual(resolve_switch_legality(populated, context='slotted'), convention)
                del populated.switch_legality
                with self.assertRaisesRegex(ValueError, "switch_legality must be exact 'execution' or 'request'"):
                    resolve_switch_legality(populated, context='slotted')
        self.assertEqual(resolve_switch_legality(_LegacySlottedMasks(), context='legacy_slotted'), 'execution')

        # Crossed normalized-state / encoder-convention controls in BOTH directions on a divergent maybeTrapped request:
        # observation_from_player_state must refuse disagreement without overwriting state.legal_action_mask.
        exec_state = normalize_for_player(
            replay,
            player_id='p1',
            configured_showdown_slot='p1',
            format_id='gen3randombattle',
            set_source=self.public.source,
            simulator_revision=DEC_REV,
            switch_legality='execution',
        )
        req_state = valid_state
        self.assertNotEqual(exec_state.legal_action_mask, req_state.legal_action_mask)
        exec_masks = replace(
            DEFAULT_OBSERVATION_FEATURE_MASKS,
            exact_state=True,
            opponent_tendency_stats_block=True,
            feature_pack_last_move=True,
            transition_token_budget=0,
            switch_legality='execution',
        )
        req_masks = replace(exec_masks, switch_legality='request')
        for label, st, masks in (
            ('execution_state_with_request_masks', exec_state, req_masks),
            ('request_state_with_execution_masks', req_state, exec_masks),
        ):
            with self.subTest(crossed=label):
                before_mask = st.legal_action_mask
                with self.assertRaisesRegex(ValueError, 'disagrees with switch_legality'):
                    observation_from_player_state(
                        st,
                        category_vocab=self.vocab,
                        spec=V4_REPLAY_OBSERVATION_SPEC,
                        dex=self.catalog_request.dex,
                        feature_masks=masks,
                    )
                self.assertEqual(st.legal_action_mask, before_mask)


class LocalShowdownEnvSwitchLegalityThreadingTests(unittest.TestCase):
    """Explicit proof that LocalShowdownEnv (local_showdown.py:2394) threads feature_masks.switch_legality."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v4_encoder as base_v4

        base_v4.V4EncoderTests.setUpClass()
        cls.public = base_v4.V4EncoderTests.public
        cls.dex = base_v4.V4EncoderTests.inputdex
        cls.vocab = base_v4.V4EncoderTests.vocab
        cls.lines = [
            *cls.public.prefix,
            '|turn|1',
            '|move|p1a: Snorlax|Body Slam|p2a: Absol',
            '|-damage|p2a: Absol|75/100',
        ]

    def _build_process_free_env(self, *, convention: str, revision: str) -> LocalShowdownEnv:
        masks = replace(
            DEFAULT_OBSERVATION_FEATURE_MASKS,
            exact_state=True,
            opponent_tendency_stats_block=True,
            feature_pack_last_move=True,
            transition_token_budget=0,
            switch_legality=convention,
        )
        config = LocalShowdownConfig(
            observation_spec=V4_REPLAY_OBSERVATION_SPEC,
            feature_masks=masks,
            category_vocab=self.vocab,
            set_belief_source=False,
        )
        env = LocalShowdownEnv(config)
        env._belief_set_source = self.public.source
        env._simulator_revision = revision
        env._belief_engine = PublicBattleBeliefEngine(
            format_id='gen3randombattle',
            set_source=self.public.source,
            simulator_revision=revision,
        )
        env._battle_id = f'local-env-{convention}'
        env._parser = _ReplayParser(
            env._battle_id,
            complete_prefix=True,
            hp_visibility={'p1': 'exact', 'p2': 'percentage'},
            simulator_revision=revision,
        )
        env._mechanics_dex = lambda _root=None: self.dex
        for line in self.lines:
            env._apply_event({'type': 'stream', 'stream': 'omniscient', 'lines': [line]})
        env._sync_incremental_state()
        return env

    def test_local_showdown_env_threads_switch_legality_on_initial_accepted_and_rewritten_requests(self):
        moves_and_switch = (True, True, False, False, True, False, False, False, False)
        moves_only = (True, True, False, False, False, False, False, False, False)

        env_req = self._build_process_free_env(convention='request', revision=DEC_REV)
        env_exe = self._build_process_free_env(convention='execution', revision=APRIL_REV)

        # 1. Initial maybeTrapped request -> 'request' leaves switches legal in mask AND NUMERIC_LEGAL;
        #    'execution' (April) blocks them in both.
        initial = _make_request(0, rqid=3, maybe_trapped=True)
        _assert_request_preconditions(
            self,
            initial,
            expected_shown=moves_and_switch,
            expected_execution=moves_only,
            maybe_trapped=True,
            trapped=False,
        )
        for env, expected in ((env_req, moves_and_switch), (env_exe, moves_only)):
            env._apply_event({'type': 'stream', 'stream': 'p1', 'lines': ['|request|' + json.dumps(initial)]})
            obs = env.observe('p1')
            self.assertEqual(obs.legal_action_mask, expected)
            self.assertEqual(env.legal_actions('p1'), expected)
            num = np.asarray(obs.numeric_features, dtype=np.float32)
            self.assertEqual(num[MOVE_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), [1.0 if m else 0.0 for m in expected[:4]])
            self.assertEqual(num[SWITCH_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), [1.0 if m else 0.0 for m in expected[4:]])

        # 2. Accepted / non-trapped follow-up request -> switches legal in both.
        accepted = _make_request(0, rqid=4, maybe_trapped=False, trapped=False)
        _assert_request_preconditions(
            self,
            accepted,
            expected_shown=moves_and_switch,
            expected_execution=moves_and_switch,
            maybe_trapped=False,
            trapped=False,
        )
        for env in (env_req, env_exe):
            env._apply_event({'type': 'stream', 'stream': 'p1', 'lines': ['|request|' + json.dumps(accepted)]})
            obs = env.observe('p1')
            self.assertEqual(obs.legal_action_mask, moves_and_switch)
            self.assertEqual(env.legal_actions('p1'), moves_and_switch)
            num = np.asarray(obs.numeric_features, dtype=np.float32)
            self.assertEqual(num[MOVE_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), [1.0, 1.0, 0.0, 0.0])
            self.assertEqual(num[SWITCH_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), [1.0, 0.0, 0.0, 0.0, 0.0])

        # 3. Rewritten request after refusal (trapped: true) -> switches illegal in both.
        rewritten = _make_request(0, rqid=5, maybe_trapped=True, trapped=True)
        _assert_request_preconditions(
            self,
            rewritten,
            expected_shown=moves_only,
            expected_execution=moves_only,
            maybe_trapped=True,
            trapped=True,
        )
        for env in (env_req, env_exe):
            env._apply_event({'type': 'stream', 'stream': 'p1', 'lines': ['|request|' + json.dumps(rewritten)]})
            obs = env.observe('p1')
            self.assertEqual(obs.legal_action_mask, moves_only)
            self.assertEqual(env.legal_actions('p1'), moves_only)
            num = np.asarray(obs.numeric_features, dtype=np.float32)
            self.assertEqual(num[MOVE_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), [1.0, 1.0, 0.0, 0.0])
            self.assertEqual(num[SWITCH_TOKEN_SLICE, NUMERIC_LEGAL].tolist(), [0.0, 0.0, 0.0, 0.0, 0.0])

        # 4. Real ObservationFeatureMasks instance deletion must fail closed at LocalShowdownEnv.observe
        #    for BOTH conventions (no fallthrough to class default 'execution').
        for convention, rev in (('execution', APRIL_REV), ('request', DEC_REV)):
            with self.subTest(deleted_env_masks=convention):
                env_del = self._build_process_free_env(convention=convention, revision=rev)
                env_del._apply_event({'type': 'stream', 'stream': 'p1', 'lines': ['|request|' + json.dumps(initial)]})
                object.__delattr__(env_del.config.feature_masks, 'switch_legality')
                with self.assertRaisesRegex(ValueError, 'switch_legality is missing from ObservationFeatureMasks'):
                    env_del.observe('p1')


class _ContractAwareFixtureBackend(OwnedProvider):
    """Fixture backend emitting contract-governed legal_action_mask + NUMERIC_LEGAL cells."""

    def __init__(self, contract, *, override_allow_maybe: bool | None = None):
        super().__init__(contract)
        self.override_allow_maybe = override_allow_maybe

    def ingest(self, lines):
        pass

    def encode(self, snapshot):
        packet = json.loads(snapshot.own_request_line[len('|request|'):])
        allow_maybe = (
            self.override_allow_maybe
            if self.override_allow_maybe is not None
            else (self.contract.switch_legality == 'request')
        )
        mask = _legal_action_mask(packet, allow_maybe_trapped=allow_maybe)
        arrays = {
            k: np.zeros(s, np.float32 if k == 'numeric_features' else bool if k.endswith('mask') else np.int32)
            for k, s in SHAPES.items()
        }
        arrays['attention_mask'][:] = True
        arrays['legal_action_mask'][:] = mask
        for i in range(4):
            arrays['numeric_features'][ACTION_CANDIDATE_TOKEN_OFFSET + i, NUMERIC_LEGAL] = 1.0 if mask[i] else 0.0
        for i in range(5):
            arrays['numeric_features'][ACTION_CANDIDATE_TOKEN_OFFSET + 4 + i, NUMERIC_LEGAL] = 1.0 if mask[4 + i] else 0.0
        return arrays, _request_targets(packet)

    def close(self):
        pass


class _RetryingPolicy(RawPolicy):
    def __init__(self, contract, *, action: int = 4, fallback_action: int = 0):
        self.action = action
        self.fallback_action = fallback_action
        self.seen_observations = []
        self.reselect_calls = []
        super().__init__(contract, self._choose, lambda: None)

    def _choose(self, observation, *, rng):
        self.seen_observations.append(observation)
        return PolicyDecision(self.action, 'test-raw', value_estimate=0.0)

    def reselect(self, original, observation, *, rng):
        self.reselect_calls.append((original, observation))
        return PolicyDecision(self.fallback_action, 'test-reselect', value_estimate=0.0)


class LiveProtocolActorSwitchLegalityValidationTests(unittest.TestCase):
    """Actor decide() validation, April preservation, and December request-view retry checks."""

    def _run_actor(
        self,
        contract: ActorContract,
        raw_request: dict,
        *,
        allow_maybe_trapped_switches: bool = False,
        override_allow_maybe: bool | None = None,
        action: int = 0,
    ):
        policy_holder = []

        def make_backend(c, **_kwargs):
            return _ContractAwareFixtureBackend(c, override_allow_maybe=override_allow_maybe)

        def make_policy(c):
            p = _RetryingPolicy(c, action=action)
            policy_holder.append(p)
            return p

        actor = LiveProtocolActor(
            contract,
            backend_factory=make_backend,
            policy_factory=make_policy,
            allow_maybe_trapped_switches=allow_maybe_trapped_switches,
        )
        actor.begin_game(battle_id='b1', owner='p1', seed=1, stream_id=1)
        lines = ('|turn|1', '|request|' + json.dumps(raw_request))
        actor.accept_owner_stream(
            battle_id='b1',
            owner='p1',
            generation=actor.generation,
            prefix_sha256=actor.prefix_sha256,
            lines=lines,
        )
        snap = actor.snapshot_boundary()
        decision = actor.decide(snap, rng=random.Random(7))
        return actor, snap, decision, policy_holder[0]

    def test_april_champion_identity_and_decide_validation_preserved(self):
        champ = ActorContract.champion()
        self.assertEqual(champ.namespace, APRIL_NAMESPACE)
        self.assertEqual(champ.switch_legality, 'execution')
        self.assertNotIn('switch_legality', champ.identity())
        self.assertNotIn('switch_legality', champ.encoder_masks())

        initial = _make_request(0, rqid=3, maybe_trapped=True)
        moves_only = _legal_action_mask(initial, allow_maybe_trapped=False)
        moves_and_switch = _legal_action_mask(initial, allow_maybe_trapped=True)
        _assert_request_preconditions(
            self,
            initial,
            expected_shown=moves_and_switch,
            expected_execution=moves_only,
            maybe_trapped=True,
            trapped=False,
        )

        # April with allow_maybe_trapped_switches=False: encoded mask is moves-only, policy sees moves-only.
        _, _, _, pol_off = self._run_actor(champ, initial, allow_maybe_trapped_switches=False, action=0)
        self.assertEqual(len(pol_off.seen_observations), 1)
        self.assertEqual(pol_off.seen_observations[0].legal_action_mask, moves_only)
        self.assertEqual(
            pol_off.seen_observations[0].numeric_features[ACTION_CANDIDATE_TOKEN_OFFSET + 4][NUMERIC_LEGAL], 0.0
        )

        # April with allow_maybe_trapped_switches=True: validates encoded execution mask (NUMERIC_LEGAL stays 0.0),
        # then widens legal_action_mask post-encode to moves_and_switch.
        actor_on, snap_on, _, pol_on = self._run_actor(champ, initial, allow_maybe_trapped_switches=True, action=4)
        self.assertEqual(len(pol_on.seen_observations), 1)
        self.assertEqual(pol_on.seen_observations[0].legal_action_mask, moves_and_switch)
        self.assertEqual(
            pol_on.seen_observations[0].numeric_features[ACTION_CANDIDATE_TOKEN_OFFSET + 4][NUMERIC_LEGAL], 0.0
        )
        self.assertTrue(actor_on.tentative_switch(snap_on))

        # April refuses a backend that erroneously emits wide request-view legality.
        with self.assertRaisesRegex(ValueError, 'encoded own legal mask differs'):
            self._run_actor(champ, initial, allow_maybe_trapped_switches=False, override_allow_maybe=True, action=0)

    def test_december_request_contract_validates_request_mask_and_supports_trapped_retry(self):
        dec = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        self.assertEqual(dec.namespace, DEC_REQUEST_NAMESPACE)
        self.assertEqual(dec.switch_legality, 'request')

        initial = _make_request(0, rqid=3, maybe_trapped=True)
        moves_and_switch = _legal_action_mask(initial, allow_maybe_trapped=True)
        moves_only = _legal_action_mask(initial, allow_maybe_trapped=False)
        _assert_request_preconditions(
            self,
            initial,
            expected_shown=moves_and_switch,
            expected_execution=moves_only,
            maybe_trapped=True,
            trapped=False,
        )

        # Fixture routing control (not a fresh real-reader encode on a rewritten request):
        # initial maybeTrapped validates directly against allow_maybe_trapped=True.
        for flag in (False, True):
            with self.subTest(allow_maybe_trapped_switches=flag):
                actor, snap, decision, pol = self._run_actor(
                    dec, initial, allow_maybe_trapped_switches=flag, action=4
                )
                self.assertEqual(len(pol.seen_observations), 1)
                self.assertEqual(decision.action_index, 4)
                self.assertEqual(actor.choice(snap), 'switch 1')
                obs = pol.seen_observations[0]
                self.assertEqual(obs.legal_action_mask, moves_and_switch)
                self.assertEqual(obs.numeric_features[ACTION_CANDIDATE_TOKEN_OFFSET + 4][NUMERIC_LEGAL], 1.0)
                if flag:
                    self.assertTrue(actor.tentative_switch(snap))
                    retry_decision = actor.retry_trapped_switch(snap, rng=random.Random(8))
                    self.assertEqual(len(pol.reselect_calls), 1)
                    self.assertEqual(retry_decision.action_index, 0)
                    self.assertEqual(actor.choice(snap), 'move 1')
                    self.assertEqual(pol.reselect_calls[0][0].legal_action_mask, moves_and_switch)
                    self.assertEqual(pol.reselect_calls[0][1].legal_action_mask, moves_only)

        # December refuses a backend emitting stale execution-narrow mask on maybeTrapped.
        with self.assertRaisesRegex(ValueError, 'encoded own legal mask differs'):
            self._run_actor(dec, initial, allow_maybe_trapped_switches=True, override_allow_maybe=False, action=0)

        # Rewritten trapped: true request validates as moves-only under December 'request'.
        rewritten = _make_request(0, rqid=4, maybe_trapped=True, trapped=True)
        _assert_request_preconditions(
            self,
            rewritten,
            expected_shown=moves_only,
            expected_execution=moves_only,
            maybe_trapped=True,
            trapped=True,
        )
        _, _, decision_rw, pol_rw = self._run_actor(dec, rewritten, allow_maybe_trapped_switches=True, action=0)
        self.assertEqual(len(pol_rw.seen_observations), 1)
        self.assertEqual(decision_rw.action_index, 0)
        self.assertEqual(pol_rw.seen_observations[0].legal_action_mask, moves_only)
        self.assertEqual(pol_rw.seen_observations[0].numeric_features[ACTION_CANDIDATE_TOKEN_OFFSET + 4][NUMERIC_LEGAL], 0.0)

    def test_decide_refuses_tampered_contract_switch_legality(self):
        """Upstream refusal control: tampered contract.switch_legality is refused before decision."""
        dec = ActorContract.for_set_source(DEC_SOURCE, DEC_REV)
        initial = _make_request(0, rqid=3, maybe_trapped=True)
        for bad in (_SubStr('request'), 'bogus', None):
            with self.subTest(bad=repr(bad)):
                actor = LiveProtocolActor(
                    dec,
                    backend_factory=lambda c, **_kw: _ContractAwareFixtureBackend(c),
                    policy_factory=lambda c: _RetryingPolicy(c, action=0),
                )
                actor.begin_game(battle_id='b1', owner='p1', seed=1, stream_id=1)
                actor.accept_owner_stream(
                    battle_id='b1',
                    owner='p1',
                    generation=actor.generation,
                    prefix_sha256=actor.prefix_sha256,
                    lines=('|turn|1', '|request|' + json.dumps(initial)),
                )
                snap = actor.snapshot_boundary()
                object.__setattr__(actor.contract, 'switch_legality', bad)
                try:
                    with self.assertRaisesRegex(ValueError, 'switch_legality'):
                        actor.decide(snap, rng=random.Random(7))
                finally:
                    object.__setattr__(actor.contract, 'switch_legality', 'request')


if __name__ == '__main__':
    unittest.main()
