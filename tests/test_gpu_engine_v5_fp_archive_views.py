"""Authored archive replay boundary failures; no external engine needed."""
from dataclasses import dataclass
import copy
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_fp_archive_views as views
from gpu_engine.fp_reply_data import Mismatch


@dataclass(frozen=True)
class State:
    legal_action_mask: tuple = (True,) * 9
    self_team: tuple = ()
    request_kind: str = 'move'


class Env:
    def begin(self, seed, players, format_id):
        self._latest_turn = 1
        self._battle_token = 'fixture'
        self._latest_requests = {p: dict(side=dict(id=p, name=players[p]), active=[{}]) for p in players}
        self.last_request = {p: '|request|' + json.dumps(r) for p, r in self._latest_requests.items()}
        self.protocol_lines = []
        self.player_lines = {p: [] for p in players}
        self.done = False
    def requested_players(self): return ('p1', 'p2')
    def terminal(self): return SimpleNamespace(winner='p1') if self.done else None
    def _state_for_player(self, player): return State()
    def _submit_step_choices(self, *, choices, payload, observation_players):
        self.done = True
        self.protocol_lines.append('|win|one')
        self.player_lines['p1'].append('|win|one')


class ReplayTests(unittest.TestCase):
    def setUp(self):
        players = dict(p1='one', p2='two')
        env = Env(); env.begin(10, players, 'gen3randombattle')
        self.bundle = dict(fidelity='unverified_requires_full_replay', manifest=dict(
            own_seat='p1', fp_seat='p2', battle_seed=10, decision_count=1, game_id='fixture',
            cluster_index=1, status='COMPLETE', split='train'), base_config=dict(pokezero_username='one', foulplay_username='two'), game=dict(decision_rounds=1,
            pokezero_decisions=1, capped=False, tied=False, winner='one', terminal_witness=dict(players=players, decision_rounds=1,
            status='PUBLIC_WIN', capped=False, winner_player='p1', public_terminal_line='|win|one')),
            opponent_moves=[dict(round=0, seat='p2', action=0, choice='move 1', eligible=True,
                label_provenance='captured_submission', tag='captured', reason=None,
                request_sha256=hashlib.sha256(env.last_request['p2'].encode()).hexdigest()[:12])],
            own_actions=[dict(action=0, turn=1)])
        self.observation = dict(legal_action_mask=np.ones(9, bool), switch_targets=np.arange(1, 6))
        self.factory = SimpleNamespace(session=lambda *_: SimpleNamespace(encode=lambda *_: self.observation))

    def run_replay(self, bundle=None, env=None, *, verify_only=False, admission=None):
        with patch('pokezero.teacher_capture.action_index_from_choice_string', return_value=0), \
             patch('pokezero.showdown._legal_action_mask', return_value=(True,) * 9), \
             patch('pokezero.showdown.showdown_choice_for_action', side_effect=lambda _, action:
                   f'move {action + 1}' if action < 4 else f'switch {action - 2}'):
            if verify_only:
                return views.verify_replay_bundle(env or Env(), bundle or self.bundle)
            return views.replay_bundle(env or Env(), bundle or self.bundle, self.factory, admission=admission)

    def test_three_call_aggregate_keeps_game_ledgers_private(self):
        aggregate = {}; ledgers = []
        for invalid in (False, True, False):
            value = copy.deepcopy(self.bundle)
            if invalid: value['opponent_moves'][0]['request_sha256'] = '0'*64
            try:
                ledgers.append(self.run_replay(value, admission=aggregate).admission)
            except views.Mismatch as error:
                ledgers.append(error.admission)
        self.assertEqual(ledgers[0], ledgers[2])
        self.assertEqual(aggregate['game_attempted'], 3)
        self.assertEqual(aggregate['game_refused'], 1)
        for ledger in ledgers+[aggregate]:
            self.assertEqual(ledger['decision_attempted'], ledger['decision_retained']+ledger['decision_discarded'])
        self.assertNotIn('rejection_cause', aggregate)

    def test_no_legacy_v5_supervision_route_exists(self):
        import importlib.util
        self.assertIsNone(importlib.util.find_spec('gpu_engine.v5_fp_reply_data'))

    def test_excluded_split_cannot_be_promoted_by_eligible_flag(self):
        self.bundle['manifest']['split'] = 'excluded'
        with self.assertRaisesRegex(Mismatch, 'excluded supervision'):
            self.run_replay()

    def test_missing_contradictory_and_ineligible_capture_refuse_before_engine(self):
        for field, value in (('eligible', False), ('eligible', 1), ('label_provenance', None),
                ('tag', 'chosen'), ('tag', 'fill'), ('tag', None), ('reason', 'reconstructed'),
                ('request_sha256', None), ('request_sha256', 'z' * 64), ('action', True),
                ('round', True), ('choice', 'x' * 129)):
            bad = copy.deepcopy(self.bundle)
            bad['opponent_moves'][0][field] = value
            with self.subTest(field=field, value=value), patch.object(Env, 'begin') as begin:
                with self.assertRaises(Mismatch):
                    self.run_replay(bad)
                begin.assert_not_called()

    def test_malformed_evidence_has_one_error_boundary(self):
        mutations = [[], {'manifest': []}, dict(self.bundle, base_config=[]),
            dict(self.bundle, game={}), dict(self.bundle, opponent_moves=[[]]),
            dict(self.bundle, manifest=dict(self.bundle['manifest'], actor_definition=[])),
            dict(self.bundle, game=dict(self.bundle['game'], terminal_witness=None))]
        for bad in mutations:
            with self.subTest(bad=bad), self.assertRaises(Mismatch):
                views.replay_bundle(Env(), bad, self.factory)

    def test_locked_status_uses_real_mask_and_real_choice_decoder(self):
        from pokezero.showdown import _legal_action_mask, _self_team_from_request
        cases = [([dict(id='struggle', pp=1, disabled=False)], False, True),
                 ([dict(id='surf', pp=0, disabled=False)], False, True),
                 ([dict(id='surf', disabled=False)], False, True),
                 ([dict(id='surf', pp=1), dict(id='icebeam', pp=0)], False, False),
                 ([dict(id='surf', pp=1)], True, False)]
        for moves, forced, expected in cases:
            class MaskEnv(Env):
                def begin(self, *args):
                    super().begin(*args)
                    for seat, req in self._latest_requests.items():
                        req['side']['pokemon'] = [dict(ident=seat+': '+name, details=name+', L80',
                            condition='100/100', active=i == 0) for i, name in enumerate(
                                ('Starmie', 'Gengar', 'Snorlax', 'Ditto', 'Jynx', 'Blissey'))]
                        req['active'] = [dict(moves=moves)]
                        req['forceSwitch'] = [forced]
                        self.last_request[seat] = '|request|' + json.dumps(req)
                def _state_for_player(self, seat):
                    req = self._latest_requests[seat]
                    return State(_legal_action_mask(req), tuple(_self_team_from_request(req, seat)))
            env = MaskEnv(); env.begin(10, dict(p1='one', p2='two'), 'gen3randombattle')
            legal = _legal_action_mask(env._latest_requests['p2'])
            self.observation['legal_action_mask'] = np.asarray(legal, bool)
            self.bundle['opponent_moves'][0]['request_sha256'] = hashlib.sha256(env.last_request['p2'].encode()).hexdigest()
            self.bundle['own_actions'][0]['action'] = 4 if forced else 0
            for action in (4,) if forced else (0, 4):
                self.bundle['opponent_moves'][0].update(action=action, choice='move 1' if action == 0 else 'switch 2')
                with self.subTest(moves=moves, forced=forced, action=action):
                    rows = views.replay_bundle(env, self.bundle, self.factory)
                    self.assertEqual(rows[0]['locked'], expected)
                    self.assertEqual(rows[0]['label'], action)

    def test_non_captured_choices_never_supervise(self):
        entry = self.bundle['opponent_moves'][0]
        for eligible, provenance in ((False, 'replay_filler'), (True, 'reconstructed_public_choice')):
            entry.update(eligible=eligible, label_provenance=provenance)
            with self.assertRaisesRegex(Mismatch, 'non_captured_submission'):
                self.run_replay()

    def test_evidence_eligibility_is_explicit(self):
        self.bundle['opponent_moves'][0].pop('eligible')
        with self.assertRaisesRegex(Mismatch, 'evidence eligibility'):
            self.run_replay()

    def test_complete_game_returns_decisions_only_after_terminal_check(self):
        rows = self.run_replay()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['label'], 0)
        self.assertEqual(rows[0]['seat'], 1)
        self.assertEqual(rows[0]['decision'], 0)

    def test_excluded_game_verification_returns_no_labels_or_eligibility_change(self):
        self.bundle['manifest']['split'] = 'excluded'
        self.bundle['opponent_moves'][0]['eligible'] = False
        original = copy.deepcopy(self.bundle)
        self.assertIsNone(self.run_replay(verify_only=True))
        self.assertEqual(self.bundle, original)
        with self.assertRaisesRegex(Mismatch, 'excluded supervision'):
            self.run_replay()

    def test_verification_ignores_optional_model_factory(self):
        def forbidden(*_):
            self.fail('verification must not construct a model view')
        factory = SimpleNamespace(session=forbidden)
        with patch('pokezero.teacher_capture.action_index_from_choice_string', return_value=0), \
             patch('pokezero.showdown._legal_action_mask', return_value=(True,) * 9), \
             patch('pokezero.showdown.showdown_choice_for_action', return_value='move 1'):
            self.assertIsNone(views.verify_replay_bundle(Env(), self.bundle, factory))

    def test_recorded_trapped_attempt_replays_native_guard_and_correction(self):
        class GuardedEnv(Env):
            def step_with_guarded_switches(self, choices, tentative, retry, *, submission_id):
                self.guarded = (dict(choices), dict(tentative), submission_id)
                self.corrected = retry('p1')
                self._submit_step_choices(choices=choices, payload={}, observation_players=())
        self.bundle['manifest']['actor_definition'] = {'allow_maybe_trapped_switches': True}
        self.bundle['own_actions'][0].update(trapped_retry=True, attempted_action_index=4)
        env = GuardedEnv()
        rows = self.run_replay(env=env)
        self.assertEqual(len(rows), 1)
        self.assertEqual(env.guarded, ({'p1': 'move 1', 'p2': 'move 1'}, {'p1': 'switch 2'}, 0))
        self.assertEqual(env.corrected, 'move 1')
        self.assertIsNone(self.run_replay(env=GuardedEnv(), verify_only=True))

    def test_trapped_attempt_must_be_authorized_valid_and_rejected(self):
        self.bundle['own_actions'][0].update(trapped_retry=True, attempted_action_index=4)
        with self.assertRaisesRegex(Mismatch, 'invalid recorded trapped'):
            self.run_replay()
        self.bundle['manifest']['actor_definition'] = {'allow_maybe_trapped_switches': True}
        for attempted in (True, None, -1, 0, 9):
            self.bundle['own_actions'][0]['attempted_action_index'] = attempted
            with self.assertRaisesRegex(Mismatch, 'invalid recorded trapped'):
                self.run_replay()
        self.bundle['own_actions'][0]['attempted_action_index'] = 4
        class AcceptedEnv(Env):
            def step_with_guarded_switches(self, choices, tentative, retry, *, submission_id):
                self._submit_step_choices(choices=choices, payload={}, observation_players=())
        with self.assertRaisesRegex(Mismatch, 'was not rejected'):
            self.run_replay(env=AcceptedEnv())

    def test_verification_does_not_reopen_unexplained_ineligibility(self):
        self.bundle['manifest']['split'] = 'train'
        self.bundle['opponent_moves'][0]['eligible'] = False
        with self.assertRaisesRegex(Mismatch, 'non_captured_submission'):
            self.run_replay(verify_only=True)
        self.bundle['manifest']['split'] = 'excluded'
        self.bundle['opponent_moves'][0]['label_provenance'] = 'replay_filler'
        with self.assertRaisesRegex(Mismatch, 'non_captured_submission'):
            self.run_replay(verify_only=True)

    def test_excluded_verification_still_checks_request_and_terminal(self):
        self.bundle['manifest']['split'] = 'excluded'
        self.bundle['opponent_moves'][0]['eligible'] = False
        bad = copy.deepcopy(self.bundle)
        bad['opponent_moves'][0]['request_sha256'] = 'f' * 12
        with self.assertRaisesRegex(Mismatch, 'exact request digest'):
            self.run_replay(bad, verify_only=True)
        bad = copy.deepcopy(self.bundle)
        bad['game']['terminal_witness']['winner_player'] = 'p2'
        with self.assertRaisesRegex(Mismatch, 'terminal winner'):
            self.run_replay(bad, verify_only=True)

    def test_named_choice_is_canonicalized_after_authoritative_decode(self):
        named = copy.deepcopy(self.bundle)
        named['opponent_moves'][0]['choice'] = '/choose move Surf'
        self.assertEqual(len(self.run_replay(named)), 1)

    def test_unknown_terminal_status_and_player_names_are_refused(self):
        bad = copy.deepcopy(self.bundle); bad['manifest']['status'] = 'ERROR'
        with self.assertRaisesRegex(Mismatch, 'unsupported manifest'):
            self.run_replay(bad)
        bad = copy.deepcopy(self.bundle); bad['base_config']['pokezero_username'] = 'different'
        with self.assertRaisesRegex(Mismatch, 'player names'):
            self.run_replay(bad)

    def test_owner_channel_terminal_is_checked_independently(self):
        class MissingOwnerTerminal(Env):
            def _submit_step_choices(self, **kwargs):
                super()._submit_step_choices(**kwargs)
                self.player_lines['p1'].clear()
        with self.assertRaisesRegex(Mismatch, 'owner terminal'):
            self.run_replay(env=MissingOwnerTerminal())

    def test_raw_wire_digest_not_reserialized_request_is_required(self):
        bad = copy.deepcopy(self.bundle)
        bad['opponent_moves'][0]['request_sha256'] = 'f' * 12
        with self.assertRaisesRegex(Mismatch, 'exact request digest'):
            self.run_replay(bad)

    def test_whole_game_fails_on_wrong_terminal_witness(self):
        bad = copy.deepcopy(self.bundle)
        bad['game']['terminal_witness']['winner_player'] = 'p2'
        with self.assertRaisesRegex(Mismatch, 'terminal winner'):
            self.run_replay(bad)

    def test_admission_ledger_survives_return_and_whole_game_failure(self):
        rows = self.run_replay()
        self.assertEqual(rows.admission['decision_attempted'], 1)
        self.assertEqual(rows.admission['decision_encoded'], 1)
        self.assertEqual(rows.admission['decision_discarded'], 0)
        bad = copy.deepcopy(self.bundle)
        bad['game']['terminal_witness']['winner_player'] = 'p2'
        with self.assertRaises(views.Mismatch) as caught:
            self.run_replay(bad)
        ledger = caught.exception.admission
        self.assertEqual(ledger['decision_attempted'], 1)
        self.assertEqual(ledger['decision_discarded'], 1)
        self.assertEqual(ledger['encoded_rows_discarded'], 1)
        self.assertEqual(ledger['rejection_cause'], 'terminal_winner_differs')

    def test_no_current_policy_can_fill_missing_owner_actions(self):
        bad = copy.deepcopy(self.bundle); bad['own_actions'] = []
        with self.assertRaisesRegex(Mismatch, 'extra owner'):
            self.run_replay(bad)


if __name__ == '__main__':
    unittest.main()
