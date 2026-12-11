"""Exact archive-bundle replay into v5 reply views, without a replacement policy.

The caller obtains the bundle through the archive loader's integrity checks.
Only complete, schedule/request/choice/terminal-verified games are returned.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json

from .fp_reply_data import Mismatch
from .g3rb_views import CENSORS, KINDS
from .v5_reply_views import decode_choice


def make_env(config, **observation_options):
    from pokezero import v5_contract
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.v5_python_collection import OwningEnv

    class WireEnv(OwningEnv):
        def begin(self, seed, players, format_id):
            self.players = players
            self.reset(seed=seed, format_id=format_id)

        def reset(self, *args, **kwargs):
            self.last_request = {}
            self.player_lines = {'p1': [], 'p2': []}
            return super().reset(*args, **kwargs)

        def _send_command(self, payload):
            if payload.get('type') == 'start':
                payload = dict(payload, players=getattr(self, 'players', payload.get('players')))
            return super()._send_command(payload)

        def _apply_event(self, event):
            accepted = super()._apply_event(event)
            if event.get('type') == 'stream' and event.get('battleId') == self._battle_token:
                seat = event.get('stream')
                if seat in ('p1', 'p2'):
                    self.player_lines[seat].extend(event['lines'])
                    for line in event['lines']:
                        if line.startswith('|request|'):
                            self.last_request[seat] = line
            return accepted

    options = dict(showdown_root=config['showdown_root'], node_binary=config['node_binary'],
                   observation_spec=v5_contract.V4_SPEC, set_belief_source=True)
    if config.get('bridge'):
        options['bridge_path'] = config['bridge']
    options.update(observation_options)
    return WireEnv(LocalShowdownConfig(**options))


def require(condition, detail):
    if not condition:
        raise Mismatch(detail)


def replay_bundle(env, bundle, factory):
    """Return fitting rows only when every captured entry is explicitly eligible."""
    return _replay_bundle(env, bundle, factory, collect_labels=True)


def verify_replay_bundle(env, bundle, factory=None):
    """Verify an entire captured game without extracting any supervision.

    Excluded games may be checked for reconstruction integrity, but their
    eligibility is never changed and this boundary returns no labels. No model
    view is built; the optional factory is accepted only for caller compatibility.
    """
    _replay_bundle(env, bundle, None, collect_labels=False)


def _replay_bundle(env, bundle, factory, *, collect_labels):
    from pokezero.teacher_capture import action_index_from_choice_string
    from pokezero.showdown import _legal_action_mask, showdown_choice_for_action
    row, game, config = bundle['manifest'], bundle['game'], bundle['base_config']
    require(bundle['fidelity'] == 'unverified_requires_full_replay', 'expected integrity-checked archive bundle')
    own, foe = row['own_seat'], row['fp_seat']
    require({own, foe} == {'p1', 'p2'}, 'two distinct recorded seats required')
    witness = game['terminal_witness']
    players = {own: config.get('pokezero_username', 'PokeZeroBot'), foe: config.get('foulplay_username', 'FoulPlayBot')}
    require(witness['players'] == players, 'recorded player names differ from pinned config')
    require(row['status'] in ('COMPLETE', 'CAPPED'), 'unsupported manifest status')
    require(witness['decision_rounds'] == game['decision_rounds'], 'terminal round witness differs')
    env.begin(row['battle_seed'], players, config.get('format_id', 'gen3randombattle'))
    for entry in bundle['opponent_moves']:
        provenance = entry.get('label_provenance')
        eligible = entry.get('eligible')
        require(type(eligible) is bool and provenance in (
            'captured_submission', 'reconstructed_public_choice', 'replay_filler'),
            'decision lacks explicit evidence eligibility/provenance')
        require(provenance == 'captured_submission' and
                (eligible is True or (not collect_labels and row.get('split') == 'excluded')),
                'non_captured_submission')
    journal = {entry['round']: entry for entry in bundle['opponent_moves']}
    require(len(journal) == len(bundle['opponent_moves']) == row['decision_count'], 'journal count differs')
    own_actions = bundle['own_actions']
    own_index, records = 0, []
    session = factory.session(foe, row['game_id']) if collect_labels else None
    allow_maybe_trapped = row.get('actor_definition', {}).get('allow_maybe_trapped_switches')
    if allow_maybe_trapped is None:
        # A captured ordinary mask is always admitted; never broaden it from an
        # inherited base-config default. A trapped-only action needs its actor pin.
        allow_maybe_trapped = False
    for round_index in range(game['decision_rounds']):
        requested = env.requested_players()
        require(env.terminal() is None and requested and ((foe in requested) == (round_index in journal)), 'request schedule differs')
        choices, tentative = {}, {}
        for seat in requested:
            request = env._latest_requests[seat]
            wire = env.last_request.get(seat)
            require(wire is not None and request == json.loads(wire[9:]) and request['side']['id'] == seat
                    and request['side']['name'] == players[seat], 'request wire or identity differs')
            state = env._state_for_player(seat)
            if seat == foe:
                entry = journal.pop(round_index)
                require(entry['seat'] == foe, 'journal seat differs')
                digest = entry.get('request_sha256')
                if digest is not None:
                    require(isinstance(digest, str) and len(digest) in (12, 64)
                        and all(c in '0123456789abcdef' for c in digest)
                        and hashlib.sha256(wire.encode()).hexdigest()[:len(digest)] == digest,
                        'exact request digest differs')
                else:
                    require(entry['label_provenance'] != 'captured_submission', 'captured submission has no request digest')
                action = action_index_from_choice_string(state, entry['choice'])
                legal = tuple(_legal_action_mask(request))
                require(action == entry['action'] and 0 <= action < 9 and legal[action]
                        and legal == tuple(state.legal_action_mask), 'recorded choice or legal mask differs')
                if collect_labels:
                    observation = session.encode(env.protocol_lines, request)
                    require(tuple(observation['legal_action_mask']) == legal
                            and decode_choice(showdown_choice_for_action(state, action), observation) == action, 'v5 mask or route differs')
                    forced = any(request.get('forceSwitch', ()))
                    records.append(dict(obs=observation, label=action, forced=forced, locked=False,
                        turn=env._latest_turn, kind=KINDS.index('switch' if forced else 'move'), seat=int(foe[1])-1,
                        replay=int(row['cluster_index']), vintage=1, rating=0., imputation=0, censor=CENSORS.index('none')))
            else:
                require(own_index < len(own_actions), 'extra owner decision')
                saved = own_actions[own_index]
                action = saved['action']
                legal = tuple(_legal_action_mask(request, allow_maybe_trapped=allow_maybe_trapped))
                require(0 <= action < 9 and legal[action], 'captured owner action illegal')
                if saved.get('turn') is not None:
                    require(saved['turn'] == env._latest_turn, 'owner turn sequence differs')
                if saved.get('trapped_retry'):
                    attempted = saved.get('attempted_action_index')
                    require(saved['trapped_retry'] is True and allow_maybe_trapped is True
                            and type(attempted) is int and 4 <= attempted < 9 and legal[attempted]
                            and 0 <= action < 4, 'invalid recorded trapped switch correction')
                    tentative[seat] = showdown_choice_for_action(replace(state, legal_action_mask=legal), attempted)
                own_index += 1
            choices[seat] = showdown_choice_for_action(replace(state, legal_action_mask=legal), action)
        # Replay a captured rejected attempt as well as its final choice. The
        # native guarded path must reject it and emit the same private correction;
        # submitting only the final move would discard this protocol evidence.
        if tentative:
            corrected = []
            def retry(seat):
                require(seat == own and seat in tentative and not corrected,
                        'unexpected replay switch correction')
                corrected.append(seat)
                return choices[seat]
            env.step_with_guarded_switches(choices, tentative, retry, submission_id=round_index)
            require(corrected == [own], 'recorded trapped switch was not rejected')
        else:
            env._submit_step_choices(choices=choices, payload={'type': 'choices', 'battleId': env._battle_token,
                                      'choices': choices}, observation_players=())
    require(not journal and own_index == len(own_actions) == game['pokezero_decisions'], 'unused journal/owner decisions')
    terminal = env.terminal()
    if row['status'] == 'CAPPED':
        require(terminal is None and game['capped'] and witness['capped'] and witness['status'] == 'ROUND_CAP'
                and witness['winner_player'] is None and game.get('winner') is None
                and game['decision_rounds'] == config['max_decision_rounds'], 'cap boundary differs')
    else:
        require(terminal is not None and terminal.winner == witness['winner_player'] and not game['capped']
                and not witness['capped'], 'terminal winner differs')
        winner = witness['winner_player']
        require((winner is None and witness['status'] == 'PUBLIC_TIE' and game['tied'] and game['winner'] is None)
                or (winner in ('p1', 'p2') and witness['status'] == 'PUBLIC_WIN' and not game['tied']
                    and game['winner'] == players[winner]), 'terminal status/winner/tie differs')
        for lines in (env.protocol_lines, env.player_lines[own]):
            endings = {line for line in lines if line.startswith(('|win|', '|tie|')) or line == '|tie'}
            require(endings == {witness['public_terminal_line']}, 'public/owner terminal witness differs')
    return records
