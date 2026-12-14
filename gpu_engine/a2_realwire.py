"""The unadapted December real-wire leg: real gen3randombattle games, both owning streams, W against P.

Design (the games, the seed mapping and the predicate are registered in a2_realwire_registration):

- ONE local Showdown server (the run's simulator root, which must be at SHOWDOWN_REVISION) through the existing bridge
  (pokezero.local_showdown.LocalShowdownEnv and scripts/battle_bridge.mjs, unmodified). The environment class is
  finite_stream_comparison.OwningShowdownEnv, which only RETAINS each seat's actual getPlayerStreams output before the
  base class discards it. Game i starts with `reset(seed=team seed)`, format gen3randombattle, no start override, so
  both teams come from the server's own random-team generator. No chance hook, display prelude or other launcher is
  installed. Simulator truth at each boundary is the bridge's own `snapshot` (State.serializeBattle and the
  boundary requests), the same snapshot path the gate reads.
- The choice policy is the gate's legal random choice (registration.choose) over the environment's legal actions.
- Every raw transport chunk each owner's stream delivers (one per bridge stream event) goes, byte for byte, in order and
  chunk by chunk, into:
  W: device_protocol_reference.Factory.backend_game (the live owning actor's JaxBackend), built by
     observation_parity_gate.prepare_readers with the recipe's set source, vocabulary and masks; its own ingest
     segments at every request and consumes win/tie as terminal lifecycle controls;
  P: a2_python_view.PythonOwner (pokezero.showdown with pokezero.belief): every non-request line through `feed`, the
     seat's own request (the last |request| line of its own stream) through its request port `view`.
  Nothing is projected, rewritten, filtered or removed. The raw journals are kept (journals/).
- At every boundary where the server requests a seat, P and W views are built and compared on tokens 0-22
  (a2_python_view.compare_PW), and W's tail 23-28 is checked (registration.tail_check).
- Anchors: a2_anchors.AnchorTracker over a2_records.Boundary(source='realwire') at every boundary, with W and P facts
  (a2_facts.facts_W, a2_python_view.facts_P). D facts are absent: there is no engine replay of server-generated teams.
- The terminal lifecycle is validated per owner from the raw journal and the server log (registration.lifecycle_check).
- Every boundary re-derives each owner's projection from the server log (a2_wire.owner_channels) and checks it against
  the captured stream (row transcript_check).
- OFFLINE REPLAY (--replay-of ONLINE_RUN_DIR): no server. W and P are built from empty history and fed the online run's
  persisted raw chunks (journals/, in their original chunk boundaries, literal requests included); the anchors read
  the persisted snapshots (snapshots/). The run writes the same rows and facts, plus replay_equality.json.

Outputs (--out, created fresh): run.json, games.jsonl, rows.jsonl, anchors.jsonl, boundaries.jsonl.gz (no battle
body: its sha256), facts.jsonl.gz, pw_columns.json, journals/<case>.json.gz (both owners' raw chunks, the omniscient
log and the final serialized battle), verdict.json (this shard's games only; the leg verdict re-derives over all
shards with `python -m gpu_engine.a2_realwire_registration DIR...`).
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

from . import a2_realwire_registration as reg
from . import a2_records as R

FIRST_DIFF_CAP = 64


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _toid(name):
    return ''.join(ch for ch in str(name or '').lower() if ch.isalnum())


def _last_request(lines):
    for line in reversed(lines):
        if line.startswith('|request|'):
            return json.loads(line[len('|request|'):])
    return None


def _peak_rss_gib():
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    scale = 1 if sys.platform == 'darwin' else 1024
    return dict(self=own * scale / 2**30, children=kids * scale / 2**30)


class Game:
    """One registered game: the server, both owners' W and P readers, the anchor tracker, and its records."""

    def __init__(self, i, readers, showdown, node, capabilities, source_tree, *, request_cap, manifest=None,
                 online=True):
        from pokezero.local_showdown import LocalShowdownConfig
        from .a2_python_view import PythonOwner
        from . import a2_anchors
        self.i, self.readers, self.request_cap = i, readers, request_cap
        self.mapping = reg.seed_mapping(i)
        self.case = reg.case_id(i)
        self.law_on = readers.recipe['set_posterior_law'] is not None
        # Online: one local server. Offline (replay): no server; the persisted raw chunks and snapshots drive the game.
        self.env = _chunk_env_class()(LocalShowdownConfig(showdown_root=showdown, node_binary=node)) if online else None
        self.streams = [[], []]          # each owner's whole stream so far, exactly as fed
        self.raw_consumed = [0, 0]
        self.log_len = 0
        # W through the live owning actor's own backend (live_protocol_actor.JaxBackend.ingest): it segments the
        # channel at every request and consumes |win|/|tie| as terminal lifecycle controls.
        self.w = [readers.factory.backend_game(owner_side=s, stream_id=1 + 2 * i + s, battle_id=f'{self.case}:p{s + 1}')
                  for s in (0, 1)]
        self.base_moves = ({}, {})       # per seat: {physical: move ids}, from the first request listing each Pokemon
        self.p = [_python_owner(readers, s, self.case) for s in (0, 1)]
        import inspect
        extra = {}
        if manifest is None and 'own_pp_readers' in inspect.signature(a2_anchors.AnchorTracker).parameters:
            # No readout manifest: the readers whose own tokens carry exact own PP are both owner readers under
            # the recipe's self_moves.
            extra['own_pp_readers'] = ('W', 'P') if readers.recipe['self_moves'] else ()
        self.tracker = a2_anchors.AnchorTracker(self.case, manifest, capabilities=capabilities, source=reg.SOURCE,
                                                source_tree=source_tree, **extra)
        self.chunks = [[], []]
        self.offline = None              # replay: [(battle, boundary requests, raw chunks per owner)] in step order
        self.rows, self.anchor_rows, self.boundaries, self.facts = [], [], [], []
        self.snapshots = []
        self.w_refusal_rows = []
        self.problems = []
        from .a2_python_view import ColumnLedger
        self.ledger = ColumnLedger()
        self.token0 = []

    # ------------------------------------------------------------------------------------------------- one boundary
    def _take_chunks(self):
        """Online: each owner's raw transport chunks (one per bridge stream event) received since the last boundary."""
        out = []
        for s in (0, 1):
            chunks = self.env.owner_raw_chunks[s]
            out.append([list(c) for c in chunks[self.raw_consumed[s]:]])
            self.raw_consumed[s] = len(chunks)
        return out

    def _feed(self, s, chunks, step):
        """Each raw chunk, in order, into W (the owning backend's own ingest) and P (its non-request lines; P takes
        its requests through its request port). Refusals are sticky inside each reader; the first is kept."""
        from .a2_python_view import PRefused
        w_ref = p_ref = None
        for chunk in chunks:
            r = self.w[s].feed(list(chunk))
            w_ref = w_ref or r
            try:
                self.p[s].feed([x for x in chunk if not x.startswith('|request|')], step=step)
            except PRefused as error:
                p_ref = p_ref or error.reason
        return w_ref, p_ref

    def _views(self, s, request, step):
        from .a2_python_view import PRefused, compare_PW
        w_arrays, w_ref = self.w[s].view()
        p_view, p_ref = None, None
        try:
            p_view = self.p[s].view(request, step=step)
            if _P_CONSTRUCTED.get('record') is None:
                # p_constructed once per run, after the first P view (the dex and whitelist it consumed are then
                # recorded), from the owner's own environment (a2_python_constructed.p_constructed, unchanged).
                try:
                    from .a2_python_constructed import p_constructed
                    _P_CONSTRUCTED['record'] = p_constructed(self.p[s], registered_root=_P_CONSTRUCTED.get('root'))
                except Exception as error:
                    _P_CONSTRUCTED['record'] = dict(error=f'{type(error).__name__}: {error}'[:500])
        except PRefused as error:
            p_ref = error.reason
        return w_arrays, w_ref, p_view, p_ref

    def boundary(self, step, battle, sim_requests, chunks, physical, *, terminal):
        import jax
        from . import a2_facts
        from .a2_digest import leaves_digest
        from .a2_python_view import compare_PW, facts_P
        from .a2_wire import owner_channels, request_species
        from .observation_parity_gate import lane_identities
        rd = self.readers
        sim_requests = sim_requests or {}
        delta = [[x for c in chunks[s] for x in c] for s in (0, 1)]
        for s in (0, 1):
            self.chunks[s].append(dict(step=step, chunks=chunks[s], lines=delta[s]))
            self.streams[s].extend(delta[s])
        # The owner projection re-derived from the server's own log over this interval (the simulator's channel rule),
        # checked against what each owner's stream actually carried (requests excluded).
        log = list(battle.get('log') or ())
        derived = owner_channels(log[self.log_len:])
        self.log_len = len(log)
        requests = []
        facts_w, facts_p = [], []
        for s in (0, 1):
            player = 'p%d' % (s + 1)
            captured = [x for x in delta[s] if not x.startswith('|request|')]
            transcript = 'pass' if captured == derived[s] else 'fail'
            if transcript == 'fail':
                self.problems.append(dict(step=step, seat=s, problem='the owner stream differs from the projection of '
                                          'the server log', derived=_sha(derived[s]), captured=_sha(captured)))
            w_feed_ref, p_feed_ref = self._feed(s, chunks[s], step)
            stream_request = _last_request(self.streams[s])
            server_request = sim_requests.get(player)
            if not terminal and stream_request != server_request:
                self.problems.append(dict(step=step, seat=s, problem='the stream request differs from the server '
                                          'boundary request', stream=_sha(stream_request), server=_sha(server_request)))
            requests.append(None if terminal else stream_request)
            a2_facts.first_request_moves(self.base_moves[s], stream_request, s, physical)
            requested, wait, forced, kind = R.sim_seat(None if terminal else stream_request)
            row = dict(schema=R.SCHEMA_ROW, source=reg.SOURCE, case=self.case, step=step, seat=s,
                       turn=int(battle.get('turn') or 0), sim_requested=requested, sim_wait=wait,
                       sim_force_switch=forced, sim_kind=kind,
                       request_sha256=None if stream_request is None or terminal else _sha(stream_request),
                       owner_lines_sha256=_sha(delta[s]), owner_lines=len(delta[s]), owner_chunks=len(chunks[s]),
                       transcript_check=transcript, d_row_sha256=None, w_obs_sha256=None, p_obs_sha256=None,
                       w_refusal=w_feed_ref, p_refusal=p_feed_ref, pw=None, tail=None)
            w_arrays = p_view = None
            if terminal:
                row['class'] = 'TERMINAL_BOUNDARY'
            elif not requested:
                row['class'] = 'NOT_REQUESTED_BOTH'
            else:
                w_arrays, w_ref, p_view, p_ref = self._views(s, stream_request, step)
                row['w_refusal'] = row['w_refusal'] or w_ref
                row['p_refusal'] = row['p_refusal'] or p_ref
                if w_arrays is not None:
                    row['w_obs_sha256'] = leaves_digest({k: np.asarray(v) for k, v in w_arrays.items()})
                if p_view is not None:
                    row['p_obs_sha256'] = leaves_digest({k: np.asarray(v) for k, v in p_view.items()})
                if w_arrays is None or row['w_refusal'] is not None:
                    row['class'] = 'W_REFUSED'
                elif p_view is None or row['p_refusal'] is not None:
                    row['class'] = 'P_REFUSED'
                else:
                    row['class'] = 'COMPARED'
                    row['pw_law_skip_applied'] = self.readers.recipe.get('set_posterior_law') == 3
                    diffs = compare_PW(p_view, w_arrays)
                    self.ledger.add(self.case, step, s, diffs)
                    row['pw'] = dict(n_diffs=len(diffs), first_diffs=diffs[:FIRST_DIFF_CAP],
                                     columns=sorted({(d['field'], -1 if d['column'] is None else d['column'])
                                                     for d in diffs}))
                    try:
                        self.token0.append(_token0_record(self.case, step, s, battle, w_arrays, p_view))
                    except Exception as error:      # a diagnostic dump never stops a game
                        self.token0.append(dict(case=self.case, step=step, seat=s, error=str(error)[:300]))
                    fails = reg.tail_check(w_arrays)
                    row['tail'] = dict(ok=not fails, failures=fails)
            if row['w_refusal'] is not None or row['p_refusal'] is not None:
                self.w_refusal_rows.append(dict(step=step, seat=s, w=row['w_refusal'], p=row['p_refusal'],
                                                lines=delta[s][-20:]))
            self.rows.append(row)
            # facts (anchors): W from its own fold state, P from its ledger; absent where there is no view
            if w_arrays is not None:
                state = jax.device_get(self.w[s].capture.captured[0])
                legal = lane_identities(w_arrays, stream_request,
                                        lambda t, r=stream_request: request_species(r, t)
                                        if 0 <= t < len(r['side']['pokemon']) else f'?{t}')
                facts_w.append(a2_facts.facts_W(state, w_arrays, s, physical, rd.catalog,
                                                item_held_written=self.law_on, legal=legal,
                                                request=stream_request, base_moves=self.base_moves[s]))
            elif terminal and row['w_refusal'] is None:
                # the final carry after the last owner lines (no request, no view: carry facts, no model columns),
                # read with the last request seen
                state = jax.device_get(self.w[s].adapter.state)
                facts_w.append(a2_facts.facts_W(state, None, s, physical, rd.catalog, item_held_written=self.law_on,
                                                request=stream_request, base_moves=self.base_moves[s]))
            else:
                facts_w.append(a2_facts.facts_W(None, None, s, physical, rd.catalog, item_held_written=self.law_on,
                                                refusal=row['w_refusal'] or dict(reason='NO_VIEW', first_step=step)))
            if p_view is not None:
                legal = lane_identities(p_view, stream_request,
                                        lambda t, r=stream_request: request_species(r, t)
                                        if 0 <= t < len(r['side']['pokemon']) else f'?{t}')
                facts_p.append(facts_P(self.p[s], p_view, physical, rd.catalog, item_held_written=self.law_on,
                                       legal=legal, request=stream_request, base_moves=self.base_moves[s]))
            else:
                facts_p.append(facts_P(self.p[s], None, physical, rd.catalog, item_held_written=self.law_on,
                                       refusal=row['p_refusal'] or dict(reason='NO_VIEW', first_step=step)))
        facts = {'W': tuple(facts_w), 'P': tuple(facts_p)}
        b = R.Boundary(reg.SOURCE, self.case, int(step), battle, tuple(requests), tuple(tuple(x) for x in delta),
                       physical, (False, False), (-1, -1), ((), ()), facts, None)
        rows = self.tracker.observe(b)
        fainted = set()
        for side in (0, 1):
            for p in battle['sides'][side]['pokemon']:
                if p.get('fainted') or p.get('status') == 'fnt' or p.get('hp') == 0:
                    sp = _toid(p['set']['species'])
                    if sp in physical[side]:
                        fainted.add((side, physical[side].index(sp)))
        for r in rows:
            # The fainted-member observation convention (ruled, pending registration): a fainted member's sleep columns
            # and status hold their pre-faint value. Such cells are reported as pending, never as passes or failures.
            if (getattr(r, 'get', None) and r.get('status') == 'fail' and str(r.get('anchor', '')).startswith('S-SLEEP')
                    and (r.get('side'), r.get('physical')) in fainted):
                r['convention'] = reg.CONVENTION_FAINTED_HELD
        self.anchor_rows.extend(rows)
        # The simulator truth the anchors read at this boundary, kept whole so W, P and the anchors can re-run on CPU.
        self.snapshots.append(dict(schema='pokezero.a2.realwire_snapshot.v1', case=self.case, step=int(step),
                                   battle=battle, boundary_requests=sim_requests, terminal=bool(terminal)))
        self.boundaries.append(dict(R.to_jsonable(b._replace(battle=None, facts=None)), schema=R.SCHEMA_BOUNDARY,
                                    battle_sha256=_sha(battle)))
        self.facts.append(dict(schema='pokezero.a2.boundary_facts.v1', source=reg.SOURCE, case=self.case, step=step,
                               facts=R.to_jsonable(facts)))
        return battle

    # ------------------------------------------------------------------------------------------------- the game
    def play(self):
        from .a2_realwire_registration import choose
        started = time.monotonic()
        record = dict(schema=reg.SCHEMA_GAME, case=self.case, game=self.i, team_seed=self.mapping['team_seed'],
                      choice_seed=self.mapping['choice_seed'], mapping=self.mapping, status=None, error=None)
        rng = reg.choice_rng(self.i)
        step = 0
        battle = None
        try:
            if self.env is not None:
                self.env.owner_transcripts = [[], []]
                self.env.owner_raw_chunks = [[], []]
                self.env.reset(seed=self.mapping['team_seed'], format_id=reg.FORMAT_ID)
                snapshot = self.env.snapshot()
                battle = snapshot.bridge_snapshot['battle']
                sim_requests = snapshot.bridge_snapshot.get('boundaryRequests')
            else:
                # offline: the persisted boundaries, in step order, with their raw chunks
                boundaries = iter(self.offline)
                battle, sim_requests, offline_chunks = next(boundaries)
            record['seed_problems'] = reg.verify_server_seeds(self.i, battle)
            physical = tuple(tuple(_toid(p['set']['species']) for p in side['pokemon']) for side in battle['sides'])
            record['physical_species'] = physical
            record['report_percentages'] = battle.get('reportPercentages')
            record['report_exact_hp'] = battle.get('reportExactHP')
            while True:
                if self.env is not None:
                    ended = bool(battle.get('ended')) or self.env.terminal() is not None
                    chunks = self._take_chunks()
                else:
                    ended = bool(battle.get('ended'))
                    chunks = offline_chunks
                self.boundary(step, battle, sim_requests, chunks, physical, terminal=ended)
                if ended:
                    break
                if step >= self.request_cap:
                    record['status'] = 'request_cap'
                    break
                if self.env is not None:
                    requested = set(self.env.requested_players())
                    server = {('p1', 'p2')[r['seat']] for r in self.rows[-2:] if r['sim_requested']}
                    if requested != server:
                        self.problems.append(dict(step=step, problem='environment and server requested seats differ',
                                                  env=sorted(requested), server=sorted(server)))
                    legal = {p: [a for a, ok in enumerate(self.env.legal_actions(p)) if ok] for p in requested}
                    self.env.step(choose(rng, requested, legal))
                    step += 1
                    snapshot = self.env.snapshot()
                    battle = snapshot.bridge_snapshot['battle']
                    sim_requests = snapshot.bridge_snapshot.get('boundaryRequests')
                else:
                    step += 1
                    try:
                        battle, sim_requests, offline_chunks = next(boundaries)
                    except StopIteration:
                        record['status'] = 'replay_truncated'
                        break
            self.anchor_rows.extend(self.tracker.finish() or ())
            if record['status'] is None:
                terminal = [x for x in battle.get('log', ()) if x.startswith('|win|') or x == '|tie']
                record['status'] = 'win' if terminal and terminal[-1].startswith('|win|') else \
                    'tie' if terminal else 'no_terminal_line'
                record['terminal_line'] = terminal[-1] if terminal else None
                record['winner'] = battle.get('winner')
            record['request_steps'] = step
            if self.env is not None:
                for s in (0, 1):
                    if list(self.env.owner_transcripts[s]) != self.streams[s]:
                        self.problems.append(dict(seat=s, problem='owner lines arrived outside every boundary',
                                                  received=len(self.env.owner_transcripts[s]), fed=len(self.streams[s])))
            lifecycle = {}
            for s in (0, 1):
                ok, rec = reg.lifecycle_check(
                    list(self.streams[s]), list(battle.get('log', ())),
                    w_prefix_sha256=self.w[s].prefix.hexdigest(),
                    w_terminal_line=self.w[s].terminal_line,
                    w_held_line=bool(self.w[s].backend.held_public_line),
                    w_refusal=self.w[s].refusal, p_history=list(self.p[s].history), p_refusal=self.p[s].refusal)
                lifecycle['p%d' % (s + 1)] = dict(rec, ok=ok)
            record['lifecycle'] = lifecycle
            # No adaptation: every owner line reached W's owning backend (which consumes win/tie itself as a control).
            removed = {}
            for s in (0, 1):
                lines = list(self.streams[s])
                want = {}
                for x in lines:
                    pieces = x.split('|', 2)
                    kind = pieces[1] if len(pieces) > 1 else 'MALFORMED_LINE'
                    want[kind] = want.get(kind, 0) + 1
                fed = self.w[s].metadata()['raw_line_counts']
                for kind in set(want) | set(fed):
                    n = want.get(kind, 0) - fed.get(kind, 0)
                    if n:
                        removed.setdefault('p%d' % (s + 1), {})[kind] = n
            record['removed_line_kinds'] = removed
        except Exception as error:
            record['status'] = 'harness_error'
            record['error'] = dict(type=type(error).__name__, message=str(error)[:4000],
                                   traceback=traceback.format_exc()[-6000:], step=step)
            record['request_steps'] = step
        record['turns'] = None if battle is None else battle.get('turn')
        record['decisions'] = sum(1 for r in self.rows if r['sim_requested'] and r['class'] != 'TERMINAL_BOUNDARY')
        record['compared'] = sum(1 for r in self.rows if r['class'] == 'COMPARED')
        record['anchor_identity_failures'] = self.tracker.identity_failures
        record['anchor_stats'] = getattr(self.tracker, 'stats', None)
        record['problems'] = self.problems
        record['refusals'] = self.w_refusal_rows
        record['w_metadata'] = [w.metadata() for w in self.w]
        record['p_metadata'] = [p.metadata() for p in self.p]
        record['seconds'] = time.monotonic() - started
        if self.problems and record['error'] is None:
            record['error'] = dict(type='HarnessConsistency', message=json.dumps(self.problems[:5]))
        self.record = record
        self.final_battle = battle
        return record

    def journal(self):
        return dict(case=self.case, mapping=self.mapping,
                    owner_chunks={'p1': self.chunks[0], 'p2': self.chunks[1]},
                    owner_streams={'p1': list(self.streams[0]), 'p2': list(self.streams[1])},
                    server_log=None if self.final_battle is None else list(self.final_battle.get('log', ())),
                    final_battle=self.final_battle)

    def close(self):
        for p in self.p:
            try:
                p.close()
            except Exception:
                pass
        try:
            if self.env is not None:
                self.env.close()
        except Exception:
            pass


_P_CONSTRUCTED = {'record': None, 'root': None}
_UNDECLARED = {'allow': False}


def binding_unbound_expected(recipe):
    """A development run whose P reads an undeclared (simulator-root) source: the recipe's development_source."""
    return recipe.get('development_source') == 'from-root'


def _python_owner(readers, side, case):
    """a2_python_view.PythonOwner, unchanged; an undeclared P source is admitted only for a labelled development run
    on the simulator root's own source (the owner's allow_undeclared, where the tree has it)."""
    import inspect
    from .a2_python_view import PythonOwner
    extra = {}
    if 'allow_undeclared' in inspect.signature(PythonOwner).parameters and _UNDECLARED['allow']:
        extra['allow_undeclared'] = True
    return PythonOwner(readers, side, case, **extra)


def _token0_record(case, step, seat, battle, w_view, p_view):
    """Diagnostic dump: the two hazard-expectation cells of the field token (token 0) on W and P at one compared
    decision, with each side's live Pokemon that Spikes cannot touch (Levitate, or Flying type), from the server."""
    from pokezero import showdown as S
    cols = {name: S.v4_numeric_index(getattr(S, 'NUMERIC_' + name)) for name in ('SELF_HAZARD_EXPECTED',
                                                                                  'OPP_HAZARD_EXPECTED')}

    def air(side):
        out = []
        for p in battle['sides'][side]['pokemon']:
            if p.get('fainted') or p.get('hp') == 0:
                continue
            ability = _toid(p.get('ability') or p.get('baseAbility'))
            types = [_toid(t) for t in (p.get('types') or p.get('baseTypes') or ())]
            if ability == 'levitate' or 'flying' in types:
                out.append(dict(species=_toid(p['set']['species']), ability=ability, types=types,
                                active=bool(p.get('isActive') or p.get('position') == 0 and p.get('isStarted'))))
        return out
    from .a2_facts import law_posterior
    posterior = []
    for token in range(7, 13):
        # W's set-posterior tail for each opponent token (support lanes and their weights; None where unwritten)
        lp = law_posterior({k: np.asarray(v) for k, v in w_view.items() if k != 'admitted'}, token)
        posterior.append(None if lp is None else dict(
            token=token, species_category=int(np.asarray(w_view['categorical_ids'])[token, 0]),
            support=list(lp['support']), weights=[lp['weights'][i] for i in lp['support']],
            support_count=lp['support_count'], reason=lp['reason'], conflict=lp['conflict']))
    return dict(case=case, step=step, seat=seat, columns=cols, w_law_posterior=posterior,
                w={k: float(np.asarray(w_view['numeric_features'])[0, c]) for k, c in cols.items()},
                p={k: float(np.asarray(p_view['numeric_features'])[0, c]) for k, c in cols.items()},
                self_air=air(seat), opp_air=air(1 - seat),
                hazards={side: {k: v.get('layers', v.get('level')) for k, v in
                                (battle['sides'][side].get('sideConditions') or {}).items()} for side in (0, 1)})


def _chunk_env_class():
    """finite_stream_comparison.OwningShowdownEnv, also keeping each owner's raw transport chunks (one per bridge stream
    event, in arrival order). It changes neither the simulator, the bridge nor the base class's handling."""
    from .finite_stream_comparison import OwningShowdownEnv

    class ChunkEnv(OwningShowdownEnv):
        def __init__(self, config):
            self.owner_raw_chunks = [[], []]
            super().__init__(config)

        def _apply_event(self, event):
            before = [len(t) for t in self.owner_transcripts]
            result = super()._apply_event(event)
            for s in (0, 1):
                if len(self.owner_transcripts[s]) > before[s]:
                    self.owner_raw_chunks[s].append(list(self.owner_transcripts[s][before[s]:]))
            return result
    return ChunkEnv


def load_offline(run_dir, case):
    """The persisted boundaries of one online game: [(battle, boundary requests, (p1 chunks, p2 chunks))] in step
    order, from snapshots/<case>.jsonl.gz and journals/<case>.json.gz. Refuses a record without raw chunk boundaries."""
    name = case.replace(':', '_')
    with gzip.open(Path(run_dir) / 'journals' / f'{name}.json.gz', 'rt') as f:
        journal = json.load(f)
    with gzip.open(Path(run_dir) / 'snapshots' / f'{name}.jsonl.gz', 'rt') as f:
        snaps = [json.loads(line) for line in f if line.strip()]
    per_owner = [journal['owner_chunks']['p1'], journal['owner_chunks']['p2']]
    if any('chunks' not in e for owner in per_owner for e in owner):
        raise ValueError(f'{case}: the online record has no raw chunk boundaries')
    out = []
    for k, snap in enumerate(snaps):
        if snap['step'] != k or per_owner[0][k]['step'] != k or per_owner[1][k]['step'] != k:
            raise ValueError(f'{case}: persisted boundaries are not in step order at {k}')
        out.append((snap['battle'], snap['boundary_requests'], (per_owner[0][k]['chunks'], per_owner[1][k]['chunks'])))
    return out


class _RecipeManifest:
    """The readout manifest as the anchors read it, at the declared December recipe (sm_law3). With the set-posterior
    law OFF (a development diagnostic only) one difference is applied, and recorded in run.json: the opponent ITEM_HELD
    column is written only under the law (A2 extension 1 item 8), so no reader writes it."""

    def __init__(self, manifest, law_on):
        self.manifest, self.law_on = manifest, law_on

    def writes(self, role, kind, name, reader, *, recipe=None):
        if not self.law_on and kind == 'numeric' and name == 'ITEM_HELD':
            return False
        return self.manifest.writes(role, kind, name, reader, recipe=recipe)

    def __getattr__(self, name):
        return getattr(self.manifest, name)


def _own_pp(manifest):
    from . import a2_applicability
    return a2_applicability.own_pp_readers_from(manifest)


def _file_sha(*names):
    """a2_digest.digest over the named source files' bytes (a missing file is recorded as None)."""
    from .a2_digest import digest
    root = Path(__file__).resolve().parents[1]
    return digest('source_files', {name: ((root / name).read_bytes() if (root / name).exists() else None)
                                   for name in names})


def replay_receipt(online_dir, offline_dir, header):
    """The replay-equality receipt (pokezero.a2.replay_equality.v1) of one offline replay against its online run.
    Conditions: (a) the coordinate set (case, step, seat, reader) equal; (b) every W and P observation byte-identical
    (per-row a2_digest of all view arrays); (c) every class, refusal and terminal handling identical; (d) every facts
    record identical; (e) the owner projection re-derived from the server log equals the captured streams offline and
    the online check at every coordinate; (f) the stored D rows used online: none in this leg (no D)."""
    from .a2_digest import leaves_digest

    def rows_of(d):
        return reg.read_jsonl(Path(d) / 'rows.jsonl')

    def facts_of(d):
        with gzip.open(Path(d) / 'facts.jsonl.gz', 'rt') as f:
            return [json.loads(line) for line in f if line.strip()]

    def digest_lines(items):
        from .a2_digest import json_digest
        return json_digest(list(items))

    on_rows, off_rows = rows_of(online_dir), rows_of(offline_dir)
    on_facts, off_facts = facts_of(online_dir), facts_of(offline_dir)
    key = lambda r: (r['case'], r['step'], r['seat'])

    def coords(rows):
        out = set()
        for r in rows:
            for reader in ('W', 'P'):
                out.add(key(r) + (reader,))
        return out
    on_by, off_by = {key(r): r for r in on_rows}, {key(r): r for r in off_rows}
    cond = {}
    cond['a'] = coords(on_rows) == coords(off_rows) and len(on_by) == len(on_rows) and len(off_by) == len(off_rows)
    common = sorted(set(on_by) & set(off_by))
    cond['b'] = cond['a'] and all(on_by[k].get('w_obs_sha256') == off_by[k].get('w_obs_sha256')
                                  and on_by[k].get('p_obs_sha256') == off_by[k].get('p_obs_sha256') for k in common)
    refusal_fields = ('class', 'w_refusal', 'p_refusal', 'sim_requested', 'sim_kind')
    cond['c'] = cond['a'] and all(all(on_by[k].get(f) == off_by[k].get(f) for f in refusal_fields) for k in common)
    fkey = lambda f: (f['case'], f['step'])
    on_f, off_f = {fkey(f): f['facts'] for f in on_facts}, {fkey(f): f['facts'] for f in off_facts}
    cond['d'] = on_f == off_f
    log_vs_streams = all(r.get('transcript_check') == 'pass' for r in off_rows)
    log_vs_online = cond['a'] and all(on_by[k].get('transcript_check') == off_by[k].get('transcript_check') == 'pass'
                                      for k in common)
    cond['e'] = log_vs_streams and log_vs_online
    d_online = sorted({r.get('d_row_sha256') for r in on_rows if r.get('d_row_sha256')})
    cond['f'] = 'not_applicable' if not d_online else False
    tool = _file_sha('gpu_engine/a2_realwire.py', 'gpu_engine/a2_realwire_registration.py')
    leg = dict(run=Path(online_dir).name, kind=header.get('kind'), replay_tool_sha256=tool,
               online=dict(rows_sha256=digest_lines(on_rows), facts_sha256=digest_lines(on_facts)),
               offline=dict(rows_sha256=digest_lines(off_rows), facts_sha256=digest_lines(off_facts)),
               coordinates_online=len(coords(on_rows)), coordinates_offline=len(coords(off_rows)),
               conditions=cond, d_row_digests_used_online=d_online,
               projection=dict(log_vs_online=log_vs_online, log_vs_streams=log_vs_streams, steps=len(coords(off_rows))),
               differences=[dict(coordinate=list(k), fields=[f for f in ('w_obs_sha256', 'p_obs_sha256') + refusal_fields
                                                           if on_by[k].get(f) != off_by[k].get(f)])
                            for k in common if any(on_by[k].get(f) != off_by[k].get(f)
                                                   for f in ('w_obs_sha256', 'p_obs_sha256') + refusal_fields)][:50])
    ok = all(v is True or v == 'not_applicable' for v in cond.values())
    return dict(schema='pokezero.a2.replay_equality.v1', head=header.get('source_tree'), replay_tool_sha256=tool,
                backends=dict(W=_file_sha('gpu_engine/device_protocol_reference.py',
                                          'src/pokezero/live_protocol_actor.py',
                                          'src/pokezero/recorded_encoder_runner.py'),
                              P=_file_sha('gpu_engine/a2_python_view.py', 'src/pokezero/live_protocol_actor.py',
                                          'src/pokezero/local_showdown.py')),
                legs=[leg], verdict='pass' if ok else 'fail')


def _games(text):
    first, last = (int(x) for x in text.split(':'))
    if not 0 <= first <= last < reg.GAMES:
        raise argparse.ArgumentTypeError(f'FIRST:LAST within 0..{reg.GAMES - 1}')
    return list(range(first, last + 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--games', type=_games, required=True, help='FIRST:LAST registered game indices (0..19)')
    p.add_argument('--replay-of', default=None, metavar='ONLINE_RUN_DIR',
                   help='OFFLINE replay: no server; W and P from empty history fed the online run\'s persisted raw chunks '
                        'and literal requests, anchors from its snapshots; writes the replay-equality receipt')
    p.add_argument('--pool', required=True, help='a pool .npz built at the December simulator (metadata only)')
    p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', default='node')
    p.add_argument('--recipe', required=True)
    p.add_argument('--capabilities', required=True, help='reader capability manifest (JSON) the anchors require')
    p.add_argument('--p-declared-set-root', default=None,
                   help='build P on the declared set source: set_source.load(pin, set_source_root=THIS, ...) carried by '
                        'DeclaredSourceConfig')
    p.add_argument('--p-declared-mechanics-root', default=None, help='the mechanics_root for set_source.load '
                   '(default: the set-source root)')
    p.add_argument('--binding-label', default=None, help="appended to run.json source_binding.status, e.g. 'DECLARED (trial)'")
    p.add_argument('--note', action='append', default=[], metavar='KEY=VALUE', help='recorded in run.json notes')
    p.add_argument('--node-sha256', default=None, help='the registered sha256 of the Node binary for this architecture')
    p.add_argument('--manifest', default=None, help='the frozen readout manifest (a2_manifest JSON) the anchors read')
    p.add_argument('--capabilities-tree', default=None,
                   help='the source tree entry to read from a manifest keyed by tree (its `trees` map)')
    p.add_argument('--out', required=True)
    p.add_argument('--request-cap', type=int, default=2000, help='harness safety stop; a capped game fails G')
    p.add_argument('--execution', default='compiled', choices=('compiled', 'eager'))
    p.add_argument('--budget-seconds', type=float, default=None, help='start no new game after this many seconds')
    p.add_argument('--provisional', action='store_true', help='mark the run non-qualifying (development)')
    p.add_argument('--diagnostic', default=None, metavar='LABEL',
                   help='a non-qualifying diagnostic run outside the registered recipe or construction (kind diagnostic)')
    p.add_argument('--allow-source-mismatch', action='store_true',
                   help='development only: run although the readers are not bound to the recipe set source (B fails)')
    a = p.parse_args(argv)
    import jax
    # Every Showdown root variable names the run's registered December checkout, for this process and every child:
    # a path-keyed cache or an environment default can never select another checkout (the pod's default
    # POKEZERO_SHOWDOWN_ROOT is the April checkout).
    root_env = {name: os.environ.get(name) for name in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT',
                                                        'SHOWDOWN_ROOT')}
    for name in root_env:
        os.environ[name] = a.showdown_root
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    if a.execution == 'eager':
        jax.config.update('jax_disable_jit', True)
    from pokezero.local_showdown import checkout_simulator_revision
    from .observation_parity_gate import load_recipe, prepare_readers, _source_tree
    revision = checkout_simulator_revision(a.showdown_root)
    if revision != reg.SHOWDOWN_REVISION:
        raise SystemExit(f'refused: the simulator root is at {revision}, not {reg.SHOWDOWN_REVISION}')
    # Node identity (ruled): one Node, by absolute path, at exactly NODE_VERSION, for the server and every simulator
    # call; its digest must be the registered one for this architecture when one is given.
    import platform
    import subprocess
    node_identity = dict(path=a.node, absolute=os.path.isabs(a.node), machine=platform.machine())
    try:
        node_identity['sha256'] = hashlib.sha256(Path(a.node).read_bytes()).hexdigest()
        node_identity['version'] = subprocess.run([a.node, '--version'], capture_output=True, text=True,
                                                  timeout=60).stdout.strip()
    except OSError as error:
        node_identity['error'] = str(error)
    node_problems = []
    if not node_identity['absolute']:
        node_problems.append('Node is not selected by absolute path')
    if node_identity.get('version') != reg.NODE_VERSION:
        node_problems.append(f"Node version {node_identity.get('version')!r}, not {reg.NODE_VERSION}")
    if a.node_sha256 and node_identity.get('sha256') != a.node_sha256:
        node_problems.append('Node digest differs from the registered one')
    node_identity.update(expected_sha256=a.node_sha256, problems=node_problems)
    if node_problems and not a.diagnostic:
        print('REFUSE_NODE_IDENTITY ' + json.dumps(node_identity), file=sys.stderr)
        return 5
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'journals').mkdir()
    (out / 'snapshots').mkdir()
    started = time.monotonic()
    recipe = load_recipe(a.recipe)
    with np.load(a.pool, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
    if metadata.get('source_commit_label') != reg.SHOWDOWN_REVISION:
        raise SystemExit('refused: the pool metadata is not bound to the December simulator')
    try:
        readers = prepare_readers(a.showdown_root, a.node, metadata, recipe)
    except Exception as error:
        if type(error).__name__ != 'MechanicsCheckoutRefused':
            raise
        # The named preflight refusal of the declared route (no git, HEAD not the revision, a dirty tracked tree, or a
        # root other than showdown.root): recorded, exit 4, no game played.
        (out / 'run.json').write_text(json.dumps(dict(schema=reg.SCHEMA_RUN, kind=reg.DIAGNOSTIC, real_wire=True,
            refusal=dict(name='REFUSE_MECHANICS_CHECKOUT', message=str(error)[:4000]), recipe=recipe,
            showdown_root=a.showdown_root, games=[]), indent=1, sort_keys=True))
        print('REFUSE_MECHANICS_CHECKOUT ' + str(error)[:2000], file=sys.stderr)
        return 4
    if readers.law_prior is not None or readers.law_prior_sha256 is not None:
        raise SystemExit('refused: the real-wire leg uses the real public source and its K1 prior')
    p_declared = None
    if a.p_declared_set_root:
        # P on the declared set source: the production Python reader's DeclaredSourceConfig, carrying exactly what
        # set_source.load returned for the recipe's pin (never a hand-built source), with every other field of the
        # runner's Python configuration unchanged.
        import dataclasses
        from pokezero import set_source as SS
        from pokezero.local_showdown import DeclaredSourceConfig, LocalShowdownConfig
        pin = recipe.get('set_source') or reg.SET_SOURCE_PIN
        tables = SS.load(pin, set_source_root=a.p_declared_set_root,
                         mechanics_root=a.p_declared_mechanics_root or a.p_declared_set_root)
        base = readers.python_config
        fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(LocalShowdownConfig)}
        readers = readers._replace(python_config=DeclaredSourceConfig(**fields, set_source=pin, set_source_tables=tables))
        p_declared = dict(constructor='pokezero.local_showdown.DeclaredSourceConfig', set_source=pin,
                          set_source_root=a.p_declared_set_root,
                          mechanics_root=a.p_declared_mechanics_root or a.p_declared_set_root,
                          loader='pokezero.set_source.load')
    capabilities = json.loads(Path(a.capabilities).read_text())
    capabilities_doc = dict(schema=capabilities.get('schema'), status=capabilities.get('status'), tree=None)
    if 'trees' in capabilities:
        # A manifest keyed by source tree: the run names the tree whose readers it runs, and refuses an unlisted one.
        if a.capabilities_tree not in capabilities['trees']:
            raise SystemExit(f'refused: capability tree {a.capabilities_tree!r} is not listed in the manifest')
        capabilities_doc.update(tree=a.capabilities_tree, label=capabilities['trees'][a.capabilities_tree].get('label'))
        capabilities = capabilities['trees'][a.capabilities_tree]
    capabilities_doc['knocked_mark'] = {r: v.get('knocked_mark') for r, v in (capabilities.get('readers') or {}).items()}
    manifest, manifest_doc = None, None
    if a.manifest:
        from . import a2_manifest
        loaded = a2_manifest.load(a.manifest)
        manifest = _RecipeManifest(loaded, recipe['set_posterior_law'] is not None)
        manifest_doc = dict(path=a.manifest, sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
                            recipe=loaded.recipe, source_commit=loaded.document.get('source_commit'),
                            law_off_item_held=recipe['set_posterior_law'] is None,
                            own_pp_readers=list(_own_pp(manifest)))
    source_tree = _source_tree()
    # The set-source binding of both readers (term B). P's ledger source is read from a constructed owner.
    from .a2_python_view import PythonOwner
    _UNDECLARED['allow'] = a.diagnostic is not None and binding_unbound_expected(recipe)
    probe = _python_owner(readers, 0, 'realwire:binding-probe')
    p_hash = None if probe.backend is None else probe.backend.env._belief_set_source.metadata.source_hash
    # The feature masks each reader is actually built with: W's catalog masks, P's encoder configuration.
    import dataclasses
    def _masks(value):
        if value is None:
            return None
        if dataclasses.is_dataclass(value):
            return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return dict(vars(value))
    # The dex root P actually reads: its env's resolved Showdown root, which must be the run's registered checkout.
    from pokezero.local_showdown import checkout_simulator_revision as _rev
    p_root = None if probe.backend is None else str(probe.backend.env.config.resolved_showdown_root())
    dex_root = dict(p_resolved_root=p_root, p_head=None if p_root is None else _rev(p_root),
                    expected_root=str(Path(a.showdown_root).resolve()), environment_before=root_env,
                    instrumentation='env.config.resolved_showdown_root (until the Python view records its dex root)')
    dex_root['ok'] = p_root == dex_root['expected_root'] and dex_root['p_head'] == reg.SHOWDOWN_REVISION
    if not dex_root['ok']:
        print('REFUSE_DEX_ROOT ' + json.dumps(dex_root), file=sys.stderr)
        (out / 'run.json').write_text(json.dumps(dict(schema=reg.SCHEMA_RUN, kind=reg.DIAGNOSTIC, real_wire=True,
            refusal=dict(name='REFUSE_DEX_ROOT', record=dex_root), games=[]), indent=1, sort_keys=True))
        return 6
    reader_masks = dict(W=_masks(readers.catalog.masks),
                        P=None if probe.backend is None else _masks(probe.backend.env.config.feature_masks),
                        contract=dict(readers.contract.encoder_masks(), self_moves=readers.contract.self_moves,
                                      set_posterior_law=readers.contract.set_posterior_law))
    probe.close()
    binding = dict(pin=reg.SET_SOURCE_PIN, expected=reg.SET_SOURCE_HASH, w_catalog=readers.catalog.source.source_hash,
                   w_contract=readers.contract.belief_set_source_hash, p_ledger=p_hash,
                   p_refusal=probe.refusal)
    from pokezero.randbat import DEFAULT_GEN3_RULES
    binding['rules'] = dict(w_source=getattr(readers.source.metadata, 'rules', None),
                            p_ledger=None if probe.backend is None else
                            getattr(probe.backend.env._belief_set_source.metadata, 'rules', None),
                            randbat_default=DEFAULT_GEN3_RULES)
    binding['ok'] = all(binding[k] == reg.SET_SOURCE_HASH for k in ('w_catalog', 'w_contract', 'p_ledger'))
    binding['status'] = 'BOUND' if binding['ok'] else f'MISMATCH (default {DEFAULT_GEN3_RULES} rules)'
    binding['w_construction'] = getattr(readers, 'source_binding', None)
    binding['p_construction'] = p_declared
    if a.binding_label:
        binding['status'] = f"{binding['status']}: {a.binding_label}"
    if not binding['ok'] and not a.allow_source_mismatch:
        raise SystemExit('refused: the readers are not bound to the recipe set source: ' + json.dumps(binding))
    prepared = time.monotonic() - started
    law = recipe['set_posterior_law']
    if a.diagnostic is None and (law != 3 or not binding['ok']):
        raise SystemExit('refused: only the registered recipe (law 3) on the bound source is a realwire run; '
                         'anything else needs --diagnostic LABEL')
    header = dict(schema=reg.SCHEMA_RUN, kind=reg.SOURCE if a.diagnostic is None else reg.DIAGNOSTIC,
                  real_wire=True, removed_line_kinds={},
                  notes=dict(x.split('=', 1) for x in a.note),
                  non_qualifying=bool(a.provisional or a.diagnostic is not None), diagnostic=a.diagnostic,
                  law=(f'set_posterior_law {law}, real-source K1 prior (no literal prior)' if law is not None
                       else 'none (K1 unbuildable under the default source)'),
                  set_posterior_law=law,
                  pw_law_skipped_cells=(list(reg.REGISTERED_P_LAWDEP_CELLS) if law == 3 else []),
                  provisional=bool(a.provisional), source_tree=source_tree,
                  source_binding=binding, reader_masks=json.loads(json.dumps(reader_masks, default=str)),
                  reader_construction=dict(binding=getattr(readers, 'source_binding', None),
                                           constructors=getattr(readers, 'constructors', None),
                                           w_reader='device_protocol_reference.Factory.backend_game (live JaxBackend)',
                                           p_reader='a2_python_view.PythonOwner (live PythonBackend)',
                                           set_source_root=readers.recipe.get('set_source_root'),
                                           mechanics_root=a.showdown_root),
                  showdown_revision=revision, format_id=reg.FORMAT_ID, recipe=recipe, node=node_identity,
                  dex_root=dex_root,
                  belief_set_source_hash=readers.contract.belief_set_source_hash,
                  contract_showdown_revision=getattr(readers.contract, 'showdown_revision', None),
                  catalog_simulator_revision=getattr(getattr(readers.catalog.moves.device, 'pressure_rule', None),
                                                     'simulator_revision',
                                                     getattr(readers.catalog.moves.device, 'simulator_revision', None)),
                  execution=a.execution, request_cap=a.request_cap,
                  capabilities_sha256=hashlib.sha256(Path(a.capabilities).read_bytes()).hexdigest(),
                  capabilities=capabilities_doc, manifest=manifest_doc,
                  anchor_files={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                for name in ('a2_anchors.py', 'a2_applicability.py', 'a2_facts.py',
                                             'a2_python_view.py', 'a2_records.py')},
                  pw_tolerance={k: (list(v) if isinstance(v, tuple) else v) for k, v in reg.PW_TOLERANCE.items()},
                  registration=dict(base_seed=reg.BASE_SEED, games=reg.GAMES, choice_offset=reg.CHOICE_OFFSET,
                                    choice_rule=reg.CHOICE_RULE),
                  disclosures=[
                      'no adaptation: every owner line enters W (feed_owner) and P (feed) unchanged and in order; '
                      'a seat\'s own |request| lines enter P through its request port (PythonOwner.view), the last '
                      'request of its own stream; win/tie are consumed as terminal lifecycle controls',
                      'the bridge drops empty lines when it splits a stream chunk into lines (scripts/battle_bridge.mjs '
                      'emitStreamChunk); every non-empty line is kept',
                      'D is not in this leg: the server generates the teams, so there is no engine replay of them'],
                  games=[], started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), prepare_seconds=prepared,
                  w_p_source='online')
    if a.replay_of is not None:
        online = json.loads((Path(a.replay_of) / 'run.json').read_text())
        strip = lambda r: {k: v for k, v in r.items() if k not in ('category_vocabulary', 'recipe_sha256')}
        if strip(online['recipe']) != strip(recipe) or (online['recipe']['category_vocabulary']['sha256']
                                                        != recipe['category_vocabulary']['sha256']):
            raise SystemExit('refused: the replay recipe differs from the online run\'s')
        header.update(w_p_source='offline_replay', replay=dict(online_run=Path(a.replay_of).name, receipt_sha256=None),
                      kind=online['kind'], diagnostic=online.get('diagnostic'))
        a.games = [i for i in a.games if i in online.get('games', [])]
    # W's constructed contents (a2_constructed.w_constructed via the runner's record helper) and P's lifecycle sink
    from . import observation_parity_gate as opg
    try:
        header['w_constructed'] = {'run': opg.w_constructed_record(readers, out, 'run')}
    except Exception as error:
        header['w_constructed'] = dict(error=f'{type(error).__name__}: {error}'[:500])
    _P_CONSTRUCTED['root'] = a.showdown_root
    from . import a2_python_view as _pv
    # P's lifecycle sink exists only where the Python view records its lifecycle; elsewhere none is opened.
    p_lifecycle = (opg.open_p_lifecycle(out, True)
                   if hasattr(opg, 'open_p_lifecycle') and hasattr(_pv, 'LIFECYCLE_SINK') else None)
    rows_f = (out / 'rows.jsonl').open('x')
    games_f = (out / 'games.jsonl').open('x')
    anchors_f = (out / 'anchors.jsonl').open('x')
    bounds_f = gzip.open(out / 'boundaries.jsonl.gz', 'xt')
    facts_f = gzip.open(out / 'facts.jsonl.gz', 'xt')
    from .a2_python_view import ColumnLedger
    ledger = ColumnLedger()
    stopped = None
    for i in a.games:
        if a.budget_seconds is not None and time.monotonic() - started > a.budget_seconds:
            stopped = dict(before_game=i, seconds=time.monotonic() - started)
            break
        game = Game(i, readers, a.showdown_root, a.node, capabilities, source_tree, request_cap=a.request_cap,
                    manifest=manifest, online=a.replay_of is None)
        if a.replay_of is not None:
            game.offline = load_offline(a.replay_of, game.case)
        try:
            record = game.play()
        finally:
            game.close()
        for row in game.rows:
            rows_f.write(R.canonical_line(row))
        for row in game.anchor_rows:
            anchors_f.write(R.canonical_line(R.to_jsonable(row)))
        for row in game.boundaries:
            bounds_f.write(R.canonical_line(row))
        with (out / 'token0.jsonl').open('a') as f:
            for row in game.token0:
                f.write(R.canonical_line(row))
        for row in game.facts:
            facts_f.write(R.canonical_line(row))
        games_f.write(R.canonical_line(record))
        for f in (rows_f, anchors_f, games_f):
            f.flush()
        for key, value in game.ledger.rows.items():
            if key in ledger.rows:
                ledger.rows[key]['mismatched_cells'] += value['mismatched_cells']
            else:
                ledger.rows[key] = dict(value)
        with gzip.open(out / 'journals' / f'{game.case.replace(":", "_")}.json.gz', 'xt') as f:
            f.write(json.dumps(game.journal(), sort_keys=True))
        with gzip.open(out / 'snapshots' / f'{game.case.replace(":", "_")}.jsonl.gz', 'xt') as f:
            for row in game.snapshots:
                f.write(R.canonical_line(row))
        header['games'].append(i)
        refusals = record.get('refusals') or []
        print(json.dumps(dict(game=i, case=game.case, status=record['status'], steps=record.get('request_steps'),
                              decisions=record['decisions'], compared=record['compared'],
                              pw_diff_rows=sum(1 for r in game.rows if (r.get('pw') or {}).get('n_diffs')),
                              refusals=len(refusals), seconds=round(record['seconds'], 1),
                              error=(record.get('error') or {}).get('message', '')[:300])), flush=True)
        for r in refusals:
            print('REFUSAL ' + json.dumps(dict(case=game.case, **r))[:4000], flush=True)
    header['p_constructed'] = _P_CONSTRUCTED['record']
    if hasattr(opg, 'p_runtime_record'):
        header['p_runtime'] = opg.p_runtime_record(out, True, p_lifecycle)
    for f in (rows_f, games_f, anchors_f, bounds_f, facts_f):
        f.close()
    (out / 'pw_columns.json').write_text(json.dumps(ledger.document(), indent=1, sort_keys=True))
    header.update(stopped=stopped, finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  wall_seconds=time.monotonic() - started, peak_rss_gib=_peak_rss_gib())
    if a.replay_of is not None:
        receipt = replay_receipt(Path(a.replay_of), out, header)
        blob = json.dumps(receipt, indent=1, sort_keys=True).encode()
        (out / 'replay_equality.json').write_bytes(blob)
        header['replay']['receipt_sha256'] = hashlib.sha256(blob).hexdigest()
        print(json.dumps(dict(replay_verdict=receipt['verdict'], conditions=receipt['legs'][0]['conditions'])))
    (out / 'run.json').write_text(json.dumps(header, indent=1, sort_keys=True))
    # This shard's verdict over its own games (the leg's verdict needs all 20; see the registration module).
    games = reg.read_jsonl(out / 'games.jsonl')
    rows = reg.read_jsonl(out / 'rows.jsonl')
    anchors = reg.read_jsonl(out / 'anchors.jsonl')
    shard = reg.verdict(header, games, rows, anchors, diagnostic=a.diagnostic is not None)
    (out / 'verdict.json').write_text(json.dumps(shard, indent=1, sort_keys=True))
    print(json.dumps(dict(shard_terms={k: v['ok'] for k, v in shard['terms'].items()}, counts=shard['counts'],
                          wall_seconds=round(header['wall_seconds'], 1), peak_rss_gib=header['peak_rss_gib'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
