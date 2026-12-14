"""DepthN live search over the V2 owning actor: the search arm of a V2 milestone against Foul Play.

The champion's live search actor (pokezero.depthn_live_actor.factory) wraps the B2 champion's owning factory; this
module is the same decision policy over the V2 raw actor (gpu_engine.v5_live_protocol), through its per-game backend
seam (v5_live_protocol.with_backend):

- encode: the raw actor's own encode; as soon as it returns, at most one bounded search request leaves on a helper
  thread (depthn_live_actor.Client: the owning root, i.e. the owner's literal lines and request, with the budget counted
  from the start of encode), unless the decision is forced (one legal action under the routing mask).
- select: the raw actor's greedy V2 decision (float32, the same forward the raw arm plays) runs meanwhile; the decision
  then waits for the search. A COMPLETE response with a legal action and a finite |q| <= 1 is played
  (depthn_live_actor.searched_action), unless a guard trips: the own-recharge guard (OWN_RECHARGE_UNREPRESENTED) or the
  server's effect guard (UNREPRESENTED_EFFECT). Any refusal, timeout, transport failure, illegal action or bad q plays
  the greedy decision with one counted cause. The played decision keeps the raw decision's metadata (routing provenance)
  with the action replaced.
- a trapped-switch retry (maybe-trapped switches allowed) replays the raw actor's own greedy reselection among the moves
  (cause trapped_switch), as the champion actor.

Every decision writes one depthn_live_actor ROW_SCHEMA telemetry row (depthn_live_panel.decisions reads them), with
policy ids 'v2-depthn-<rung>' (any client rung: DN2W8/16/32), plus '-d<depth>-<reply>' under a per-request mode, '-<oracle
mode>' (X with its lambda) and '-<reply scope>' when the client sends one; DN2W32 without them is 'v2-depthn-DN2W32', as before.

Per-request modes (the Foul Play matrix, 2026-12-06): a client made with search_depth / reply_model sends both on every
request (depthn_live_actor.Client; the server serves them, gpu_engine.depthn_live_search "Modes"), and every row records the
mode, the battle id the client sent (namespaced by its battle tag) and the mode the server answered.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import numpy as np

from pokezero import depthn_live_actor as live_actor
from pokezero import foulplay_oracle
from pokezero import live_protocol_actor as live
from pokezero.phase_d_ladder_panel import encoded
from . import v5_live_protocol as v5

clock = time.monotonic
_SEARCHER = []   # one helper thread per process (one game at a time per lane): the search request's socket wait


def _searcher():
    if not _SEARCHER:
        _SEARCHER.append(ThreadPoolExecutor(1, thread_name_prefix='v2-depthn-search'))
    return _SEARCHER[0]


def _routing_mask(backend, snapshot, arrays):
    """The mask the raw actor routes this decision under (v5_live_protocol._Backend.select_action's expected mask)."""
    if backend.factory.allow_maybe_trapped_switches:
        from pokezero.showdown import _legal_action_mask
        return tuple(map(bool, _legal_action_mask(live._packet(snapshot.own_request_line, backend.owner), allow_maybe_trapped=True)))
    return tuple(map(bool, np.asarray(arrays['legal_action_mask']).reshape(-1)))


class SearchBackend(v5._Backend):
    """Per-game V2 backend with the search client; bound by search_factory (class attributes client/telemetry/cell)."""
    client = None
    telemetry = None
    cell = None
    arm = 'DN2W32'
    policy_id = 'v2-depthn-DN2W32'

    def __init__(self, factory, contract, **game):
        super().__init__(factory, contract, **game)
        self._index = 0
        self._search = None
        self._row = None
        self._timer = live_actor.TimerState(required=self.client.ladder_timer)
        self._telemetry_writer = live_actor.TelemetryWriter(self._write_sync)

    def observe_timer_receipt(self, lines, *, received_at):
        self._timer.feed(lines, now=received_at)

    def close(self):
        self.telemetry_complete = self._telemetry_writer.close()
        self.telemetry_status = self._telemetry_writer.status()
        super().close()

    def encode(self, snapshot):
        started = clock()
        self._search = None
        budget = self._timer.budget(now=started, turn=live_actor.battle_turn(snapshot.lines)) if self._timer.enabled else None
        arrays, targets = super().encode(snapshot)
        index = self._index
        self._index += 1
        kind = live_actor.request_kind(_routing_mask(self, snapshot, arrays))
        oracle_fields, capture_failure, future = {}, None, None
        if kind != 'forced':
            try:
                oracle_fields = self.client.oracle_fields(snapshot)
            except (foulplay_oracle.CaptureFailure, foulplay_oracle.ProjectionFailure) as error:
                capture_failure = error.cause
            else:
                if budget is None:
                    future = _searcher().submit(self.client.request, snapshot, decision_index=index, started=started)
        self._search = dict(snapshot=snapshot, started=started, encoded=clock(), index=index, kind=kind, future=future,
                            oracle_fields=oracle_fields, capture_failure=capture_failure, budget=budget)
        return arrays, targets

    def select_action(self, routing, *, rng):
        entered = clock()
        pending, self._search = self._search, None
        if pending is None:
            raise ValueError('same current V2 owning encode required before the search policy')
        greedy = super().select_action(routing, rng=rng)
        greedy_seconds = clock() - entered
        snapshot, kind = pending['snapshot'], pending['kind']
        budget = pending['budget']
        raw_late = budget is not None and budget.hard_deadline is not None and clock() >= budget.hard_deadline
        response = action = cause = guard = None
        guards = []
        if kind == 'forced':
            source = 'single_legal'
        elif pending['capture_failure']:
            source, cause = 'greedy_fallback', pending['capture_failure']
        else:
            if budget is None:
                response = pending['future'].result()
            elif raw_late:
                cause = 'raw_deadline_miss'
            elif budget.cause:
                cause = budget.cause
            else:
                # Raw is ready; neither client completion nor cleanup can hold this cutoff.
                response, cause = self.client.deadline_search.run(
                    lambda: self.client.request(snapshot, decision_index=pending['index'],
                                                started=pending['started'], hard_deadline=budget.deadline),
                    budget.deadline)
            if response is not None:
                action, cause = live_actor.searched_action(response, routing)
            if action is not None:
                moves = live_actor.own_moves(snapshot.own_request_line)
                base = int(greedy.action_index)
                if live_actor.recharge_guarded(moves, action, base):
                    guard = dict(searched_action=action, searched_move=moves[action], greedy_move=moves[base] if 0 <= base < 4 else None)
                    guards.append(live_actor.OWN_RECHARGE)
                if (response.get('effect_guard') or {}).get('tripped') is True:
                    guards.append(live_actor.EFFECT_GUARD)
                if guards:
                    action, cause = None, guards[0]
            if budget is not None and clock() >= budget.deadline and action is not None:
                action, cause = None, 'hard_deadline'
            source = 'search' if action is not None else 'greedy_fallback'
        info = dict(arm=self.arm, source=source, cause=cause, request_id=None if response is None else response.get('request_id'))
        if action is not None:
            decision = replace(greedy, action_index=int(action), value_estimate=float(response['q_values'][action]),
                               metadata={**dict(greedy.metadata), 'depthn_live': info})
        else:
            decision = replace(greedy, metadata={**dict(greedy.metadata), 'depthn_live': info})
        served = response is not None and response.get('client_refused') is False
        meta = json.loads(self.factory.metadata)
        self._row = dict(schema=live_actor.ROW_SCHEMA, arm=self.arm, policy_id=self.policy_id, cell=self.cell,
            battle_id=snapshot.battle_id, owner=snapshot.owner, stream_id=snapshot.stream_id, generation=snapshot.generation,
            turn=live_actor.battle_turn(snapshot.lines), decision_index=pending['index'], request_kind=kind,
            prefix_sha256=snapshot.prefix_sha256,
            archive_sha256=response.get('archive_sha256') if served else meta['weights_archive_sha256'],
            archive_source='server' if served else 'pinned',
            deadline_seconds=self.client.deadline, reserve_seconds=self.client.reserve,
            encode_seconds=pending['encoded'] - pending['started'],
            greedy=dict(action_index=greedy.action_index, policy_id=greedy.policy_id, action_probability=greedy.action_probability,
                        value_estimate=greedy.value_estimate, seconds=greedy_seconds),
            search=response, played_action_index=decision.action_index, source=source, cause=cause,
            search_depth=self.client.search_depth, reply_model=self.client.reply_model, sent_battle_id=self.client.battle_id(snapshot),
            search_differs=None if action is None else action != greedy.action_index, recharge_guard=guard, guard_causes=guards,
            select_seconds=clock() - pending['started'], **pending['oracle_fields'])
        if budget is not None:
            self._row['timer'] = dict(budget.record(), raw_ready_after_cutoff=raw_late, telemetry_dropped=self._telemetry_writer.dropped)
        if pending['capture_failure']:
            self._row['oracle_capture_failure'] = pending['capture_failure']
        self._emit_row(pending['oracle_fields'])
        return decision

    def reselect(self, original, observation, *, rng):
        decision = super().reselect(original, observation, rng=rng)
        self._emit(dict(schema='v2f.trapped-switch.v1', cell=self.cell, decision_index=self._index - 1,
                        attempted_action_index=getattr(original, 'action_index', None), played_action_index=decision.action_index,
                        cause=live_actor.TRAPPED_SWITCH))
        info = dict(arm=self.arm, source='greedy_fallback', cause=live_actor.TRAPPED_SWITCH, request_id=None)
        return replace(decision, metadata={**dict(decision.metadata), 'depthn_live': info})

    def _emit_row(self, oracle_fields):
        row, self._row = self._row, None
        live_actor.check_decision_oracle(oracle_fields, row)
        if self._timer.enabled:
            self._write(row)
            return
        try:
            blob = encoded(row)
        except Exception as error:   # server content the row cannot hold: a minimal row, the decision already stands
            search = row.get('search') or {}
            if oracle_fields:
                raise  # Never replace an oracle response with a fabricated telemetry record.
            row = dict(row, search=dict(schema=search.get('schema'), request_id=search.get('request_id'), status='REFUSED',
                                        cause='server_error', client_refused=True,
                                        refusal=('telemetry row: ' + type(error).__name__ + ': ' + str(error))[:1000]))
            blob = encoded(row)
        self._write(blob)

    def _emit(self, value):
        self._write(json.dumps(value, sort_keys=True, default=str).encode())

    def _write(self, blob):
        if self._timer.enabled:
            self._telemetry_writer.submit(blob)
        else:
            self._write_sync(blob)

    def _write_sync(self, blob):
        if type(blob) is dict:
            blob = encoded(blob)
        with open(self.telemetry, 'ab') as stream:
            stream.write(blob + b'\n')
            stream.flush()
            os.fsync(stream.fileno())


def search_factory(factory, *, client, telemetry_path, cell):
    """The V2 raw `factory` whose next game's actor searches through `client` (a depthn_live_actor.Client, rung DN2W32, with or
    without a per-request mode), writing one telemetry row per decision to the fresh file `telemetry_path`."""
    from .mechanics_guard import refuse_regression_fixture_world, require_factory_engine_mechanics
    refuse_regression_fixture_world(factory, client, context='v5_live_search.search_factory')
    require_factory_engine_mechanics(factory, context='v5_live_search.search_factory')
    if type(client) is not live_actor.Client or client.rung not in live_actor.CLIENT_RUNGS:
        raise ValueError('a depthn_live_actor.Client of a client rung required')
    mode = '' if client.search_depth is None else f'-d{client.search_depth}-{client.reply_model}'
    if client.oracle_mode is not None:
        mode += '-' + client.oracle_mode + ('' if client.oracle_lambda is None else f'{client.oracle_lambda:g}')
    if client.reply_scope is not None:
        mode += '-' + client.reply_scope
    if cell is not None:
        live_actor.check_oracle_echo({}, {"cell": cell})
    path = Path(telemetry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb'):
        pass
    bound = type('BoundSearchBackend', (SearchBackend,), dict(client=client, telemetry=str(path),
                                                              cell=None if cell is None else json.loads(encoded(cell)),
                                                              arm=client.rung + mode, policy_id='v2-depthn-' + client.rung + mode))
    return v5.with_backend(factory, bound)
