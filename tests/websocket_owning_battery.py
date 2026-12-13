"""Scenario battery for the maybe-trapped state of pokezero.websocket_owning (a test helper, not collected itself):
every scenario runs through the client's REAL loop (the suite's Driver, fake socket and clock) with a real
LiveProtocolActor, records one ordered trace (frames received, messages sent, actor calls), and is judged two ways:
its expectation (what should have been sent, the record's status and cause, the confirm_choice calls) and the generic
invariants I1..I5 in `check`. Written by an adversarial review of the change; used by
tests/test_websocket_owning_maybe_trapped.py. Scenarios whose expectation is a documented limit say so.
"""
import json
import sys
import threading
import time
import traceback
from unittest import mock

from pokezero import websocket_owning as ws
from pokezero.live_protocol_actor import ActorContract, LiveProtocolActor, RawPolicy
from pokezero.policy import PolicyDecision
import tests.test_websocket_owning as T

TRAPPED = "|error|[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"
TRAPPED_INVALID = "|error|[Invalid choice] Can't switch: The active Pok\u00e9mon is trapped"
STALE = "|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started"
OPP_WARN = '|inactive|Beta has 30 seconds left.'
FORFEIT = ('|', '|-message|Beta forfeited.', '|win|Alpha')
F, TURN, WIN, NOTICE = T.frame, T.TURN, T.WIN, T.NOTICE
NOT_EVENTS = {'request', 'error', 't:', 'inactive', 'inactiveoff', 'player'}


def mt(rqid, **k):
    return T.request(rqid, maybe_trapped=True, **k)


def treq(rqid, **edit):
    """The re-sent request; `edit` changes top-level keys (None deletes), `active=dict(...)` edits the active row."""
    packet = json.loads(T.request(rqid)[9:])
    packet['active'][0]['trapped'] = True
    packet['update'] = True
    for key, value in edit.items():
        if key == 'active':
            for k, v in value.items():
                if v is None:
                    packet['active'][0].pop(k, None)
                else:
                    packet['active'][0][k] = v
        elif value is None:
            packet.pop(key, None)
        else:
            packet[key] = value
    return '|request|' + json.dumps(packet)


# ----- instrumentation -----

class Spy2(T.Spy):
    """The suite's Spy plus the remaining actor calls, so that EVERY actor call the client makes is in one log."""

    def tentative_switch(self, snapshot):
        self._log('tentative?', None)
        return self._inner.tentative_switch(snapshot)

    def choice(self, snapshot):
        self._log('choice', None)
        return self._inner.choice(snapshot)

    def snapshot_boundary(self):
        self._log('snapshot', None)
        return self._inner.snapshot_boundary()

    def retry_trapped_switch(self, snapshot, *, rng):
        self._log('retry', None)
        try:
            return self._inner.retry_trapped_switch(snapshot, rng=rng)
        finally:
            self._log('retried', None)

    def decide(self, snapshot, *, rng):   # only on the production path (decide=None): the client's own _decide_call
        rqid = json.loads(snapshot.own_request_line[9:])['rqid']
        self._log('decide', rqid)
        try:
            return self._inner.decide(snapshot, rng=rng)
        finally:
            self._log('decided', rqid)


class Cell:
    """What the fixture model wants: action 4 (switch 2) unless a per-rqid plan says otherwise."""

    def __init__(self, default=4, plan=None, retry_sleep=0.):
        self.default, self.plan, self.retry_sleep = default, dict(plan or {}), retry_sleep
        self.want = default
        self.retry_started = threading.Event()
        self.rng_log = []


class BDecider(T.Decider):
    cell = None

    def __call__(self, snapshot, rng):
        rqid = json.loads(snapshot.own_request_line[9:])['rqid']
        self.cell.want = self.cell.plan.get(rqid, self.cell.default)
        return super().__call__(snapshot, rng)


class StrictAckPolicy(RawPolicy):
    """The acknowledgement rule of src/pokezero/depthn_live_actor.py (LivePolicy.select / reselect / confirm_choice,
    with allow_maybe_trapped_switches): a selection holds a row until confirm_choice; selecting again before that
    raises 'previous DepthN choice requires acknowledgement'."""

    def __init__(self, contract, select, reset):
        self.row = None
        def strict(observation, *, rng):
            if self.row is not None:
                raise ValueError('previous DepthN choice requires acknowledgement')
            decision = select(observation, rng=rng)
            self.row = decision
            return decision
        self._raw_select = select
        super().__init__(contract, strict, reset)

    def reselect(self, original, observation, *, rng):
        if self.row is None:
            raise KeyError('choice_row')
        self.row = self._raw_select(observation, rng=rng)
        return self.row

    def abandon_choice(self):   # as depthn_live_actor's LivePolicy: the row is released when the choice is not sent
        self.row = None

    def confirm_choice(self, choice):
        self.row = None


def make_actor(cell, log, *, trapped=True, strict=False):
    def select(observation, *, rng):
        mask = observation.legal_action_mask
        cell.rng_log.append(round(rng.random(), 9))   # the seed each decision and retry was given
        if not any(mask[4:]) and cell.retry_sleep and cell.retry_started is not None and cell.in_retry:
            cell.retry_started.set()
            time.sleep(cell.retry_sleep)
        a = cell.want if mask[cell.want] else mask.index(True)
        return PolicyDecision(a, 'fixture')
    cell.in_retry = False
    policy = StrictAckPolicy if strict else RawPolicy
    actor = LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: T.Backend(c, log, False),
                              policy_factory=lambda c: policy(c, select, lambda: None),
                              allow_maybe_trapped_switches=trapped)
    original = actor.retry_trapped_switch
    def retry(snapshot, *, rng):
        cell.in_retry = True
        try:
            return original(snapshot, rng=rng)
        finally:
            cell.in_retry = False
    actor.retry_trapped_switch = retry
    return actor


class BDriver(T.Driver):
    def __init__(self, *, flag=True, strict=False, default=4, plan=None, retry_sleep=0., actor=None, production=False, **k):
        self.cell = Cell(default, plan, retry_sleep)
        self.backend_log = []
        BDecider.cell = self.cell
        with mock.patch.object(T, 'Spy', Spy2), mock.patch.object(T, 'Decider', BDecider):
            super().__init__(a=actor or make_actor(self.cell, self.backend_log, trapped=flag, strict=strict), **k)
        self.flag = flag
        self.helpers = []
        if production:   # the client's own decide path (actor.decide then actor.choice on the helper thread)
            self.client.decide_fn = None
        spy, sock, client = self.spy, self.socket, self.client
        recv, send = sock.recv, sock.send
        def logged_recv(timeout=None):
            raw = recv(timeout)
            if isinstance(raw, str):
                spy._log('recv', raw)
            return raw
        def logged_send(text):
            spy._log('send', text)
            return send(text)
        sock.recv, sock.send = logged_recv, logged_send
        helper = client._await_helper if hasattr(client, '_await_helper') else None
        if helper is not None:
            def logged_helper(g, c, fn, *args):
                self.helpers.append((client.clock(), c['deadline'], bool(c.get('retry'))))
                return helper(g, c, fn, *args)
            client._await_helper = logged_helper


def after_retry_started(d, *frames):
    return d.when(d.cell.retry_started, *frames)


# ----- generic invariant checks -----

def room_lines(raw):
    room, lines = ws.split_frame(raw)
    return lines if room == T.ROOM else None


def check(d):
    """I1 one choice per rqid, only for the request current at send time; I2 no actor call while a decide or retry
    runs; I3 nothing folded between a tentative decision and its outcome, and what is folded is the received stream,
    in order, each line once; I4 confirm exactly for accepted choices, before the next update is folded, never for a
    default or a refused switch; I5 no helper (decide or retry) launched at or after its deadline."""
    out = []
    calls = d.spy.calls
    records = d.records
    kinds = {}
    for r in records:
        for s in r.sends:
            kinds[s.rqid] = s.kind
    # I1
    sent_rqids, last_request = [], None
    for name, detail, thread, at in calls:
        if name == 'recv':
            for line in room_lines(detail) or ():
                if line.startswith('|request|'):
                    packet = json.loads(line[9:])
                    last_request = (packet.get('rqid'), not packet.get('wait'))
                elif line.startswith('|win|') or line == '|tie':
                    last_request = None
        elif name == 'send' and '/choose ' in detail:
            rqid = int(detail.rsplit('|', 1)[1])
            if rqid in sent_rqids:
                out.append(f'I1 a second choice for rqid {rqid}: {detail}')
            sent_rqids.append(rqid)
            if last_request is None or last_request[0] != rqid or not last_request[1]:
                out.append(f'I1 choice for rqid {rqid} while the latest received request is {last_request}')
    # I2
    windows, open_ = [], {}
    for name, detail, thread, at in calls:
        if name in ('decide', 'retry'):
            open_[thread] = (name, at)
        elif name in ('decided', 'retried') and thread in open_:
            windows.append((open_.pop(thread)[1], at, thread))
    for thread, (name, at) in open_.items():
        windows.append((at, float('inf'), thread))
    for name, detail, thread, at in calls:
        if name in ('recv', 'send', 'decide', 'decided', 'retry', 'retried'):
            continue
        for start, end, helper in windows:
            if start < at < end and thread != helper:
                out.append(f'I2 actor call {name} on {thread} while a decide/retry runs')
    # I3 (a) nothing folded between a sent tentative switch's decision and its confirm / retry / the end
    tentative = {rqid for rqid, k in kinds.items() if k == 'tentative_switch'}
    holding = None
    for name, detail, thread, at in calls:
        if name == 'decided' and detail in tentative:
            holding = detail
        elif name in ('confirm', 'retry', 'accept_rejection', 'close'):
            holding = None
        elif name == 'feed' and holding is not None:
            out.append(f'I3 lines folded while the tentative switch for rqid {holding} was undecided: {list(detail)[:2]}')
    # I3 (b) the folded stream is the received stream (forwarded lines), in order, each once
    expected, ended = [], False
    for name, detail, thread, at in calls:
        if name != 'recv' or ended:
            continue
        for line in room_lines(detail) or ():
            k = ws.kind(line)
            if not line.startswith('|') or k in ws.ROOM_ONLY or line in ws.STALE_CHOICE_REPLIES:
                continue
            expected.append(line)
            if line.startswith('|win|') or line == '|tie':
                ended = True
                break
    fed = d.spy.fed()
    if fed != expected[:len(fed)]:
        index = next(i for i, (a, b) in enumerate(zip(fed, expected + [None] * len(fed))) if a != b)
        out.append(f'I3 folded stream differs from the received stream at line {index}: fed {fed[index]!r}, '
                   f'received {expected[index] if index < len(expected) else None!r}')
    complete = records and records[0].status == 'COMPLETE' and not records[0].counts.get('terminal_during_trapped_retry')
    if complete and len(records) == 1 and fed != expected:
        out.append(f'I3 a completed game folded {len(fed)} of {len(expected)} received lines')
    # I4
    outstanding = None
    confirms = 0
    for name, detail, thread, at in calls:
        if name == 'send' and '/choose ' in detail:
            choice, rqid = detail.split('/choose ', 1)[1].rsplit('|', 1)
            outstanding = dict(choice=choice, rqid=int(rqid), kind=kinds.get(int(rqid)), refused=False, confirmed=False,
                               stale=False)
        elif name == 'recv':
            lines = room_lines(detail) or ()
            if outstanding is not None and TRAPPED in lines:
                outstanding['refused'] = True
            if outstanding is not None and any(line in ws.STALE_CHOICE_REPLIES for line in lines):
                outstanding['stale'] = True
                if outstanding['confirmed']:
                    out.append(f"I4 confirm_choice({outstanding['choice']!r}) for rqid {outstanding['rqid']}, which the "
                               'server then said it ignored (stale-choice reply)')
        elif name == 'confirm':
            confirms += 1
            o = outstanding
            if o is None or o['confirmed'] or o['choice'] != detail:
                out.append(f'I4 confirm_choice({detail!r}) without a matching unconfirmed sent choice ({o})')
            else:
                if o['kind'] == 'watchdog_default':
                    out.append(f'I4 confirm_choice({detail!r}) for a default (rqid {o["rqid"]})')
                if o['refused']:
                    out.append(f'I4 confirm_choice({detail!r}) for a refused switch (rqid {o["rqid"]})')
                if o['stale']:
                    out.append(f'I4 confirm_choice({detail!r}) for a choice the server ignored (rqid {o["rqid"]})')
                o['confirmed'] = True
        elif name == 'feed' and d.flag:
            o = outstanding
            event = any(ws.kind(line) not in NOT_EVENTS and line != '|' for line in detail)
            if (event and o is not None and not o['confirmed'] and not o['refused'] and not o['stale']
                    and o['kind'] != 'watchdog_default'):
                out.append(f"I4 an update was folded before confirm_choice for rqid {o['rqid']} ({o['choice']})")
    if not d.flag and confirms:
        out.append(f'I4 {confirms} confirm_choice call(s) with the flag off')
    if not d.flag and any(c[0] in ('retry', 'tentative?') for c in calls):
        out.append('I9 retry / tentative_switch called with the flag off')
    # I5
    for started, deadline, is_retry in d.helpers:
        if started >= deadline:
            out.append(f"I5 a {'retry' if is_retry else 'decision'} was launched {started - deadline:.3f}s after its deadline")
    return out


def fingerprint(d, error):
    records = []
    for r in d.records:
        records.append(dict(status=r.status, cause=r.cause, winner=r.winner, close=r.close, terminal=r.terminal,
                            counts=dict(sorted(r.counts.items())),   # every counter, zero-valued keys included
                            sends=[[s.kind, s.rqid, s.choice, s.turn] for s in r.sends]))
    calls = [[c[0], list(c[1]) if isinstance(c[1], tuple) else c[1]] for c in d.spy.calls
             if c[0] in ('begin', 'feed', 'close', 'decide', 'confirm', 'retry', 'send', 'tentative?', 'choice', 'snapshot')]
    return dict(sent=d.socket.texts(), calls=calls, records=records,
                stop=d.client.stop_cause[0] if d.client.stop_cause else None,
                backend=[list(lines) for call, lines in d.backend_log if call == 'ingest'],
                rng=list(d.cell.rng_log), error=error)


# ----- scenarios: name -> (builder, expectation) -----
# A builder returns (driver, items[, run options]); the expectation is what SHOULD have been sent.

def ch(choice, rqid):
    return T.choose(choice, rqid)


SCENARIOS = {}


def scenario(name, *, chooses, status=None, cause=None, note='', patches=None, flags=(True,), confirms=None,
             stale_confirm=False):
    def register(fn):
        SCENARIOS[name] = dict(fn=fn, chooses=chooses, status=status, cause=cause, note=note, patches=patches or {},
                               flags=flags, confirms=confirms, stale_confirm=stale_confirm)
        return fn
    return register


BOTH = (True, False)


@scenario('A1_accepted', chooses=[ch('switch 2', 1), ch('switch 2', 2)], status='COMPLETE', flags=BOTH,
          confirms=['switch 2', 'switch 2'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN)))


@scenario('A2_accepted_update_and_request_in_one_frame', chooses=[ch('switch 2', 1), ch('switch 2', 2)],
          status='COMPLETE', confirms=['switch 2', 'switch 2'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(*TURN(2), T.request(2))), d.after(2, F(*WIN)))


@scenario('A3_accepted_after_a_slow_opponent', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='COMPLETE',
          flags=BOTH, confirms=['switch 2', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, plan={2: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F('|c|\u2606Beta|gl'), F(OPP_WARN), F(OPP_WARN),
                                             F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN)))


@scenario('A4_accepted_then_a_second_tentative_switch_accepted', status='COMPLETE',
          chooses=[ch('switch 2', 1), ch('switch 2', 2), ch('move 1', 3)], confirms=['switch 2', 'switch 2', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, plan={3: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(*TURN(2)), F(mt(2))),
                       d.after(2, F(OPP_WARN), F(*TURN(3)), F(T.request(3))), d.after(3, F(*WIN)))


@scenario('R1_refused_then_retry', chooses=[ch('switch 2', 1), ch('move 1', 2), ch('move 1', 3)], status='COMPLETE',
          confirms=['move 1', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, plan={3: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), d.after(2, F(*TURN(3)), F(T.request(3))),
                       d.after(3, F(*WIN)))


@scenario('R2_refusal_and_request_in_one_frame', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='COMPLETE',
          confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED, treq(2))), d.after(2, F(*WIN)))


@scenario('R3_refused_on_two_consecutive_turns', status='COMPLETE', confirms=['move 1', 'move 1'],
          chooses=[ch('switch 2', 1), ch('move 1', 2), ch('switch 2', 3), ch('move 1', 4)])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), d.after(2, F(*TURN(3)), F(mt(3))),
                       d.after(3, F(TRAPPED), F(treq(4))), d.after(4, F(*WIN)))


@scenario('R4_frames_during_the_tentative_decision_then_refused', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15))
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F('|c|\u2606Beta|hi'), F(NOTICE), F(OPP_WARN)),
                       d.after(1, F(OPP_WARN), F(TRAPPED), F(treq(2))), d.after(2, F(*WIN)))


@scenario('R5a_notice_and_stale_reply_during_the_retry', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, retry_sleep=.15)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), after_retry_started(d, F(NOTICE), F(STALE)),
                       d.after(2, F(*WIN)))


@scenario('R5b_the_server_moves_on_during_the_retry', chooses=[ch('switch 2', 1), ch('move 1', 3)], status='COMPLETE',
          confirms=['move 1'], note='nothing for rqid 2: it was superseded while the retry ran')
def _(flag):
    d = BDriver(flag=flag, retry_sleep=.15, plan={3: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))),
                       after_retry_started(d, F(*TURN(3)), F(T.request(3))), d.after(2, F(*WIN)))


@scenario('R5c_terminal_during_the_retry', chooses=[ch('switch 2', 1)], status='COMPLETE', confirms=[])
def _(flag):
    d = BDriver(flag=flag, retry_sleep=.15)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), after_retry_started(d, F(*FORFEIT)))


@scenario('R5d_second_trapped_error_during_the_retry', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='server_error_line', confirms=[])
def _(flag):
    d = BDriver(flag=flag, retry_sleep=.15)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), after_retry_started(d, F(TRAPPED))), T.EOF)


@scenario('T1_terminal_during_the_tentative_decision', chooses=[], status='COMPLETE', confirms=[], flags=BOTH)
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15))
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F(OPP_WARN), F(*FORFEIT)))


@scenario('T2_terminal_after_the_tentative_switch_was_sent', chooses=[ch('switch 2', 1)], status='COMPLETE',
          flags=BOTH, confirms=['switch 2'],
          note='the switch was not refused before the end, so it counts as accepted')
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(*FORFEIT)))


@scenario('T6_bare_terminal_after_the_tentative_switch_was_sent', chooses=[ch('switch 2', 1)], status='COMPLETE',
          flags=BOTH, confirms=['switch 2'], note='as T2, the terminal frame carrying no battle event')
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F('|win|Beta')))


@scenario('T7_bare_terminal_after_a_move_was_sent', chooses=[ch('move 1', 1)], status='COMPLETE', flags=BOTH,
          confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, default=0)
    return d, T.opened(d, F(T.request(1)), d.after(1, F('|win|Beta')))


@scenario('T3_terminal_after_the_refusal', chooses=[ch('switch 2', 1)], status='COMPLETE', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(*FORFEIT)))


@scenario('T4_terminal_in_the_refusal_frame', chooses=[ch('switch 2', 1)], status='COMPLETE', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED, *FORFEIT)))


@scenario('T5_terminal_in_the_re_sent_request_frame', chooses=[ch('switch 2', 1)], status='COMPLETE', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2), *FORFEIT)))


@scenario('N1_newer_request_during_the_tentative_decision', chooses=[ch('move 1', 2)], status='COMPLETE',
          flags=BOTH, confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15), plan={2: 0})
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2))), d.after(1, F(*WIN)))


@scenario('N2_newer_maybe_trapped_request_during_the_tentative_decision_then_refused', status='COMPLETE',
          chooses=[ch('switch 2', 2), ch('move 1', 3)], confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15))
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F(*TURN(2)), F(mt(2))),
                       d.after(1, F(TRAPPED), F(treq(3))), d.after(2, F(*WIN)))


@scenario('N3_wait_request_during_the_tentative_decision', chooses=[ch('move 1', 3)], status='COMPLETE', flags=BOTH,
          confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15), plan={3: 0})
    d.decider.started2 = threading.Event()
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2, wait=True)),
                                           F(*TURN(3)), F(T.request(3))), d.after(1, F(*WIN)))


@scenario('H1_notice_during_the_hold_then_accepted', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='COMPLETE',
          flags=BOTH, confirms=['switch 2', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, plan={2: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(NOTICE), F(OPP_WARN), F(*TURN(2)), F(T.request(2))),
                       d.after(2, F(*WIN)))


@scenario('H2_stale_reply_during_the_hold_then_refused', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(STALE), F(TRAPPED), F(STALE), F(treq(2))), d.after(2, F(*WIN)))


@scenario('E1_second_trapped_error_before_the_re_sent_request', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='server_error_line', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(TRAPPED), F(treq(2)))), T.EOF)


@scenario('E2_two_trapped_errors_in_one_frame', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='server_error_line', confirms=[], note='one refusal is expected per switch; a second is a server error')
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED, TRAPPED), F(treq(2))), d.after(2, F(*WIN))), T.EOF)


@scenario('E3_trapped_error_after_the_retry_move', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='REFUSED',
          cause='server_error_line', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), d.after(2, F(TRAPPED), F(treq(3)))), T.EOF)


@scenario('E4_trapped_error_before_the_switch_was_sent', chooses=[], status='REFUSED', cause='server_error_line',
          flags=BOTH, confirms=[])
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15))
    return d, (*T.opened(d, F(mt(1)), d.when(d.decider.started, F(TRAPPED), F(treq(2)))), T.EOF)


@scenario('E5_trapped_error_after_a_move', chooses=[ch('move 1', 1)], status='REFUSED', cause='server_error_line',
          flags=BOTH, confirms=[])
def _(flag):
    d = BDriver(flag=flag, default=0)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2)))), T.EOF)


@scenario('E6_the_invalid_choice_variant_of_the_trapped_error', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='server_error_line', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED_INVALID), F(treq(2)))), T.EOF)


def _bad_resend(name, line_fn, cause='trapped_retry_incompatible'):
    @scenario('Q_' + name, chooses=[ch('switch 2', 1)], status='REFUSED', cause=cause, confirms=[])
    def _(flag):
        d = BDriver(flag=flag)
        return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(line_fn()))), T.EOF)


_bad_resend('wait', lambda: T.request(2, wait=True))
_bad_resend('forced_switch', lambda: T.request(2, force=True))
_bad_resend('plain_not_trapped', lambda: T.request(2))
_bad_resend('still_maybe_trapped_with_update', lambda: treq(2, active=dict(trapped=None, maybeTrapped=True)))
_bad_resend('trapped_without_update', lambda: treq(2, update=None))
_bad_resend('update_is_a_string', lambda: treq(2, update='true'))
_bad_resend('update_is_one', lambda: treq(2, update=1))
_bad_resend('trapped_is_a_string', lambda: treq(2, active=dict(trapped='true')))
_bad_resend('trapped_is_one', lambda: treq(2, active=dict(trapped=1)))
_bad_resend('wait_with_trapped_and_update', lambda: treq(2, wait=True))
_bad_resend('forced_switch_with_trapped_and_update', lambda: treq(2, forceSwitch=[True]))
_bad_resend('trapped_update_all_moves_disabled',
            lambda: treq(2, active=dict(moves=[dict(id='bodyslam', pp=0, maxpp=24, disabled=True)])),
            cause=None)   # refused either as incompatible or as unsupported (no legal action)
_bad_resend('force_switch_list_of_false_with_trapped_and_update', lambda: treq(2, forceSwitch=[False]))
_bad_resend('active_row_is_not_an_object',
            lambda: '|request|' + json.dumps(dict(json.loads(treq(2)[9:]), active=['x'])), cause=None)
_bad_resend('team_preview', lambda: treq(2, teamPreview=True), cause='unsupported_request')
_bad_resend('older_rqid', lambda: treq(1), cause='rqid_not_newer')


@scenario('Q_re_sent_request_with_a_different_move_list', chooses=[ch('switch 2', 1)], status='REFUSED', cause=None,
          confirms=[], note='the retry is decided on the ORIGINAL request; a re-sent request whose moves differ is not '
                             'the same turn. The client only checks that its chosen index is legal.')
def _(flag):
    d = BDriver(flag=flag)
    moves = [dict(id='rest', pp=8, maxpp=8), dict(id='bodyslam', pp=24, maxpp=24)]
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2, active=dict(moves=moves)))), d.after(2, F(*WIN))), T.EOF)


@scenario('P1_battle_event_before_the_re_sent_request', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='trapped_retry_protocol', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(*TURN(2)), F(treq(2)))), T.EOF)


@scenario('P2_battle_event_before_the_re_sent_request_in_its_frame', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='trapped_retry_protocol', confirms=[],
          note='the same protocol violation as P1, only delivered in one frame')
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(*TURN(2), treq(2))), d.after(2, F(*WIN))), T.EOF)


@scenario('P3_wait_request_between_the_switch_and_its_refusal', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause=None, confirms=[], note='a request between the switch and its refusal is not the pinned server')
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(T.request(2, wait=True)), F(TRAPPED), F(treq(3))),
                         d.after(2, F(*WIN))), T.EOF)


@scenario('P4_split_update_during_the_tentative_decision_then_refused', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag, decider=dict(sleep=.15))
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F('|-message|late line')),
                       d.after(1, F(TRAPPED), F(treq(2))), d.after(2, F(*WIN)))


@scenario('D1_refusal_arrives_after_the_deadline', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='COMPLETE',
          confirms=[],
          note='no retry starts after the deadline: the actor is told (accept_trapped_rejection: the refused choice '
               'released, the refusal filtered) and the re-sent request gets its default, which is not confirmed')
def _(flag):
    d = BDriver(flag=flag, cap=.3)
    return d, (*T.opened(d, F(mt(1)), d.after_delay(1, .5, F(TRAPPED), F(treq(2))), d.after(2, F(*WIN))), T.EOF)


@scenario('D2_tentative_decision_late_goes_to_the_default', chooses=[ch('move 1', 1), ch('move 1', 2)],
          status='COMPLETE', flags=BOTH, confirms=['move 1'],
          note='the default is not confirmed; the next decision is, and the held frames are folded')
def _(flag):
    d = BDriver(flag=flag, plan={2: 0})
    jumped = []
    def ready():
        if not d.decider.done.is_set():
            return False
        if not jumped:
            jumped.append(1)
            d.clock.advance(30)
        return True
    return d, T.opened(d, F(mt(1)), T.Gate(ready, F(OPP_WARN)), d.after(1, F(*TURN(2)), F(T.request(2))),
                       d.after(2, F(*WIN)))


@scenario('D3_retry_ready_but_past_the_deadline_goes_to_the_default', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=[], note='the retry returned in time but the drain ran past the deadline: the '
                                               "re-sent request's default, not confirmed")
def _(flag):
    d = BDriver(flag=flag, retry_sleep=.05)
    jumped = []
    def ready():
        if not d.cell.retry_started.is_set():
            return False
        if not jumped:
            jumped.append(1)
            d.clock.advance(30)
        return True
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), T.Gate(ready, F(OPP_WARN)), d.after(2, F(*WIN)))


@scenario('S1_stuck_first_decision', chooses=[ch('move 1', 1)], status='FAILED', cause='decision_timeout',
          flags=BOTH, confirms=[], patches=dict(CLOSE_WAIT_SECONDS=.1))
def _(flag):
    d = BDriver(flag=flag, cap=.3, decider=dict(block=[1]))
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F(OPP_WARN))), dict(limit=8)


def _stuck_retry(name, frames, chooses, status, cause):
    @scenario('S_' + name, chooses=chooses, status=status, cause=cause, confirms=[],
              patches=dict(CLOSE_WAIT_SECONDS=.1))
    def _(flag):
        started = threading.Event()
        def retry(snapshot, rng):
            d.spy._log('retry', None)
            started.set()
            time.sleep(1.5)
            d.spy._log('retried', None)
        d = BDriver(flag=flag, cap=.4, retry=retry)
        return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), d.when(started, *frames())), dict(limit=8)


_stuck_retry('stuck_retry', lambda: [], [ch('switch 2', 1), ch('move 1', 2)], 'FAILED', 'decision_timeout')
_stuck_retry('stuck_retry_with_a_notice_buffered', lambda: [F(OPP_WARN), F(NOTICE)],
             [ch('switch 2', 1), ch('move 1', 2)], 'FAILED', 'decision_timeout')
_stuck_retry('stuck_retry_with_a_newer_request_buffered', lambda: [F(*TURN(3)), F(T.request(3))],
             [ch('switch 2', 1)], 'FAILED', 'decision_timeout')
_stuck_retry('stuck_retry_with_a_terminal_buffered', lambda: [F(*FORFEIT)], [ch('switch 2', 1)], 'FAILED',
             'decision_timeout')
_stuck_retry('stuck_retry_with_a_second_trapped_error_buffered', lambda: [F(TRAPPED)], [ch('switch 2', 1)],
             'REFUSED', 'server_error_line')


@scenario('B1_exactly_the_held_bound_is_not_a_flood', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', patches=dict(MAX_HELD_LINES=5), confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(OPP_WARN), F(OPP_WARN), F(TRAPPED), F(treq(2))),
                       d.after(2, F(*WIN)))


@scenario('B2_one_more_than_the_held_bound_is_a_flood', chooses=[ch('switch 2', 1)], status='REFUSED', cause='flood',
          patches=dict(MAX_HELD_LINES=5), confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, *[F(OPP_WARN)] * 4, F(TRAPPED), F(treq(2)))), T.EOF)


@scenario('B3_held_lines_count_per_line_not_per_frame', chooses=[ch('switch 2', 1)], status='REFUSED', cause='flood',
          patches=dict(MAX_HELD_LINES=5), confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(*[OPP_WARN] * 6), F(TRAPPED), F(treq(2)))), T.EOF)


@scenario('B4_a_terminal_frame_that_overflows_the_held_bound', chooses=[ch('switch 2', 1)], status='COMPLETE',
          patches=dict(MAX_HELD_LINES=5), confirms=['switch 2'],
          note='the game ended; the bound is checked before the terminal is looked at, so it is recorded REFUSED')
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(OPP_WARN), F(OPP_WARN), F(*FORFEIT))), T.EOF)


@scenario('C1_moves_only_each_confirmed_before_the_next_update', chooses=[ch('move 1', 1), ch('move 1', 2), ch('move 1', 3)],
          status='COMPLETE', flags=BOTH, confirms=['move 1', 'move 1', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, default=0)
    return d, T.opened(d, F(T.request(1)), d.after(1, F(NOTICE), F(*TURN(2)), F(T.request(2))),
                       d.after(2, F(*TURN(3)), F(T.request(3))), d.after(3, F(*WIN)))


@scenario('C2_forced_switch_is_not_tentative', chooses=[ch('move 1', 1), ch('switch 2', 2)], status='COMPLETE',
          flags=BOTH, confirms=['move 1', 'switch 2'])
def _(flag):
    d = BDriver(flag=flag, plan={1: 0})
    return d, T.opened(d, F(T.request(1)), d.after(1, F(*TURN(2)), F(T.request(2, force=True))), d.after(2, F(*WIN)))


@scenario('C3_a_stale_choice_is_not_confirmed', chooses=[ch('move 1', 1), ch('move 1', 2)], status='COMPLETE',
          flags=BOTH, confirms=['move 1', 'move 1'], stale_confirm=True,
          note='the server had already moved on: it ignored choice 1 and said so. confirm_choice should be called '
               'once, for choice 2. DOCUMENTED LIMIT: the server says so only after the next request, by when the '
               'choice was confirmed at the update; the reply is counted.')
def _(flag):
    d = BDriver(flag=flag, default=0)
    return d, T.opened(d, F(T.request(1)), d.after(1, F(*TURN(2)), F(T.request(2)), F(STALE)), d.after(2, F(*WIN)))


@scenario('C4_a_stale_tentative_switch_is_not_confirmed', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['switch 2', 'move 1'], stale_confirm=True,
          note='as C3, for a tentative switch (DOCUMENTED LIMIT)')
def _(flag):
    d = BDriver(flag=flag, plan={2: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(*TURN(2)), F(T.request(2)), F(STALE)), d.after(2, F(*WIN)))


@scenario('K1_strict_ack_policy_after_a_superseded_decision', chooses=[ch('move 1', 2)], status='COMPLETE',
          confirms=['move 1'],
          note="depthn_live_actor's LivePolicy refuses a selection while an earlier one is unacknowledged; a decision "
               'the transport never sent (superseded) is never acknowledged')
def _(flag):
    d = BDriver(flag=flag, strict=True, default=0, decider=dict(sleep=.15))
    return d, (*T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2))),
                         d.after(1, F(*WIN))), T.EOF)


@scenario('K2_strict_ack_policy_after_a_default', chooses=[ch('move 1', 1), ch('move 1', 2)], status='COMPLETE',
          confirms=['move 1'], note='as K1: a decision replaced by the watchdog default is never acknowledged')
def _(flag):
    d = BDriver(flag=flag, strict=True, default=0)
    jumped = []
    def ready():
        if not d.decider.done.is_set():
            return False
        if not jumped:
            jumped.append(1)
            d.clock.advance(30)
        return True
    return d, (*T.opened(d, F(T.request(1)), T.Gate(ready, F(OPP_WARN)), d.after(1, F(*TURN(2)), F(T.request(2))),
                         d.after(2, F(*WIN))), T.EOF)


@scenario('K3_strict_ack_policy_ordinary_game', chooses=[ch('switch 2', 1), ch('move 1', 2), ch('move 1', 3)],
          status='COMPLETE', confirms=['move 1', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, strict=True, plan={3: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), d.after(2, F(*TURN(3)), F(T.request(3))),
                       d.after(3, F(*WIN)))


@scenario('X1_request_without_an_update_after_the_retry_move', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='REFUSED', cause='request_without_update', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), d.after(2, F(T.request(3)))), T.EOF)


@scenario('X2_a_later_notice_cannot_extend_the_retry_deadline', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=[],
          note="the refused request's deadline came from its notice (7 s: default due at 3.5 s); a longer notice read "
               'after 5 s must not revive it: the re-sent request gets its default')
def _(flag):
    d = BDriver(flag=flag, timer=True, retry_sleep=.05)
    jumped = []
    def ready():
        if not d.cell.retry_started.is_set():
            return False
        if not jumped:
            jumped.append(1)
            d.clock.advance(5)
        return True
    return d, T.opened(d, F(mt(1)), F(T.NOTICE7), d.after(1, F(TRAPPED), F(treq(2))), T.Gate(ready, F(NOTICE)),
                       d.after(2, F(*WIN)))


@scenario('X6_notice_in_the_re_sent_request_frame', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='COMPLETE',
          confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2), NOTICE)), d.after(2, F(*WIN)))


@scenario('X7_terminal_during_a_tentative_decision_after_an_unsent_retry', status='COMPLETE', confirms=[],
          chooses=[ch('switch 2', 1), ch('move 1', 2)],
          note='the retry went to the default; the NEXT tentative decision is interrupted by the end of the game: an '
               'ordinary terminal, folded (the refusal of the earlier turn is long resolved)')
def _(flag):
    d = BDriver(flag=flag, retry_sleep=.05, decider=dict(sleep=.1))
    jumped = []
    def ready():
        if not d.cell.retry_started.is_set():
            return False
        if not jumped:
            jumped.append(1)
            d.clock.advance(30)
        return True
    third = lambda: any(c[0] == 'decide' and c[1] == 3 for c in d.spy.calls)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))), T.Gate(ready, F(OPP_WARN)),
                       d.after(2, F(*TURN(3)), F(mt(3))), T.Gate(third, F(OPP_WARN), F(*FORFEIT)))


@scenario('X3_flag_off_a_maybe_trapped_switch_from_the_decision_is_illegal', chooses=[], status='REFUSED',
          cause='illegal_choice', flags=(False,), confirms=[])
def _(flag):
    d = BDriver(flag=flag, decider=dict(choices={1: 'switch 2'}))
    return d, T.opened(d, F(mt(1)), T.Gate(lambda: False, '|never')), dict(limit=3)


@scenario('X4_update_split_across_two_frames_after_an_accepted_choice', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', flags=BOTH, confirms=['switch 2', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, plan={2: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F('|', '|move|p1a: Mon0|Body Slam|p2a: Foe'),
                                             F('|-damage|p2a: Foe|80/100', '|upkeep', '|turn|2'), F(T.request(2))),
                       d.after(2, F(*WIN)))


@scenario('X5_moves_only_update_split_across_two_frames', chooses=[ch('move 1', 1), ch('move 1', 2)],
          status='COMPLETE', flags=BOTH, confirms=['move 1', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, default=0)
    return d, T.opened(d, F(T.request(1)), d.after(1, F('|', '|move|p1a: Mon0|Body Slam|p2a: Foe'),
                                                   F('|-damage|p2a: Foe|80/100', '|upkeep', '|turn|2'), F(T.request(2))),
                       d.after(2, F(*WIN)))


@scenario('B5_the_real_held_bound_2000_lines_is_not_a_flood', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(*[OPP_WARN] * 1998), F(TRAPPED), F(treq(2))), d.after(2, F(*WIN)))


@scenario('B6_the_real_held_bound_2001_lines_is_a_flood', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='flood', confirms=[])
def _(flag):
    d = BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(*[OPP_WARN] * 1999), F(TRAPPED), F(treq(2)))), T.EOF)


class NoFlag:
    """An actor wrapper that does not expose allow_maybe_trapped_switches (the inner actor has it off)."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name == 'allow_maybe_trapped_switches':
            raise AttributeError(name)
        return getattr(self._inner, name)


@scenario('Z1_an_actor_wrapper_without_the_flag_is_flag_off', chooses=[ch('move 1', 1), ch('move 1', 2)],
          status='COMPLETE', flags=(False,), confirms=[])
def _(flag):
    cell, log = Cell(default=0), []
    d = BDriver(flag=False, actor=NoFlag(make_actor(cell, log, trapped=False)))
    d.cell, d.backend_log = cell, log
    BDecider.cell = cell
    return d, T.opened(d, F(mt(1)), d.after(1, F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN)))


@scenario('PR1_production_decide_path_accepted', chooses=[ch('switch 2', 1), ch('switch 2', 2)], status='COMPLETE',
          flags=BOTH, confirms=['switch 2', 'switch 2'], note='decide=None: the client calls actor.decide itself')
def _(flag):
    d = BDriver(flag=flag, production=True)
    return d, T.opened(d, F(mt(1)), d.after(1, F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN)))


@scenario('PR2_production_decide_path_refused_then_retry', status='COMPLETE', confirms=['move 1', 'switch 2'],
          chooses=[ch('switch 2', 1), ch('move 1', 2), ch('switch 2', 3)])
def _(flag):
    d = BDriver(flag=flag, production=True)
    return d, T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(TRAPPED), F(treq(2))),
                       d.after(2, F(*TURN(3)), F(T.request(3))), d.after(3, F(*WIN)))


@scenario('PR3_production_decide_path_terminal_after_the_refusal', chooses=[ch('switch 2', 1)], status='COMPLETE',
          confirms=[])
def _(flag):
    d = BDriver(flag=flag, production=True)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(*FORFEIT)))


@scenario('M1_timer_on_refused_then_retry', chooses=[ch('switch 2', 1), ch('move 1', 2), ch('move 1', 3)],
          status='COMPLETE', confirms=['move 1', 'move 1'])
def _(flag):
    d = BDriver(flag=flag, timer=True, plan={3: 0})
    return d, T.opened(d, F('|inactive|Battle timer is ON: inactive players will automatically lose when time\'s up.'),
                       F(mt(1)), F(NOTICE), d.after(1, F(TRAPPED), F(treq(2))),
                       d.after(2, F(*TURN(3)), F(T.request(3)), F(NOTICE)), d.after(3, F(*WIN)))


# ----- runner -----

def run_one(name, flag):
    spec = SCENARIOS[name]
    patches = [mock.patch.object(ws, k, v, create=True) for k, v in spec['patches'].items()]   # the base has no MAX_HELD_LINES
    for p in patches:
        p.start()
    error, d = None, None
    try:
        built = spec['fn'](flag)
        d, items = built[0], built[1]
        options = built[2] if len(built) > 2 else {}
        try:
            d.run(*items, **options)
        except AssertionError as caught:
            error = f'HANG: {caught}'
        if d.error is not None:
            error = f'client raised {type(d.error).__name__}: {d.error}'
    except Exception:
        error = 'scenario error: ' + traceback.format_exc()[-800:]
    finally:
        for p in patches:
            p.stop()
    if d is None:
        return dict(name=name, flag=flag, error=error, fingerprint=None, violations=[], mismatch=[error])
    try:
        violations = check(d)
    except Exception:
        violations = ['checker error: ' + traceback.format_exc()[-600:]]
    if spec['stale_confirm']:   # the documented limit: a choice confirmed before the server said it ignored it
        violations = [v for v in violations if not (v.startswith('I4 ') and ('stale-choice reply' in v or 'server ignored' in v))]
    fp = fingerprint(d, error)
    mismatch = []
    if flag or spec['flags'] == (False,):   # the expectation is for the flag ON (off: the switch is not offered)
        chooses = d.socket.chooses()
        if chooses != spec['chooses']:
            mismatch.append(f"sent {chooses}, should have sent {spec['chooses']}")
        r = d.records[0] if d.records else None
        if spec['status'] is not None and (r is None or r.status != spec['status']):
            mismatch.append(f"status {r.status if r else None} ({r.cause if r else None}: {(r.detail or '')[:160] if r else ''}), expected {spec['status']}")
        if spec['cause'] is not None and (r is None or r.cause != spec['cause']):
            mismatch.append(f"cause {r.cause if r else None}, expected {spec['cause']}")
        confirms = [c[1] for c in d.spy.calls if c[0] == 'confirm']
        if spec['confirms'] is not None and confirms != spec['confirms']:
            mismatch.append(f"confirm_choice calls {confirms}, expected {spec['confirms']}")
    return dict(name=name, flag=flag, error=error, fingerprint=fp, violations=violations, mismatch=mismatch,
                note=spec['note'])


# ----- second pass of the review: abandon_choice (invariant I6), more scenarios, direct actor checks -----
# I6: with the setting on, every decision the actor completed (a decide or a retry) is either sent or abandoned exactly
# once before the next decision starts or the actor closes; abandon_choice is never called for a sent choice, never
# twice, never with no decided choice, never after the actor closed or while it is not ACTIVE, never with the setting
# off, and the record's abandoned_choices equals the number of calls.

import itertools  # noqa: E402
B = sys.modules[__name__]


def _abandon_choice(self):
    self._log('abandon', getattr(self._inner, 'status', None))
    return self._inner.abandon_choice()


B.Spy2.abandon_choice = _abandon_choice
_check, _fingerprint = B.check, B.fingerprint


def check(d):
    out = _check(d)
    kinds = {s.rqid: s.kind for r in d.records for s in r.sends}
    bound, closed, abandons = None, False, 0
    for name, detail, thread, at in d.spy.calls:
        if name in ('decide', 'retry'):
            if name == 'decide' and bound is not None and d.flag and not (bound['sent'] or bound['abandoned']):
                out.append(f"I6 the decided choice for {bound['what']} was neither sent nor abandoned before the next decision")
            if name == 'decide':
                bound = None
        elif name == 'decided':
            bound = dict(what=f'rqid {detail}', sent=False, abandoned=False)
        elif name == 'retried':
            bound = dict(what='the retry', sent=False, abandoned=False)
        elif name == 'send' and '/choose ' in detail:
            rqid = int(detail.rsplit('|', 1)[1])
            if bound is not None and kinds.get(rqid) in ('decision', 'tentative_switch', 'trapped_retry'):
                bound['sent'] = True
        elif name == 'close':
            closed = True
        elif name == 'accept_rejection':   # a sent tentative switch the server refused, released without a retry
            if bound is None or not bound['sent'] or kinds.get(int(bound['what'].split()[-1]) if bound['what'].startswith('rqid') else None) != 'tentative_switch':
                out.append('I6 accept_trapped_rejection without a sent tentative switch')
            bound = None
        elif name == 'abandon':
            abandons += 1
            if not d.flag:
                out.append('I6 abandon_choice with the setting off')
            if closed:
                out.append('I6 abandon_choice after the actor closed')
            if detail != 'ACTIVE':
                out.append(f'I6 abandon_choice on an actor that is {detail}')
            if bound is None:
                out.append('I6 abandon_choice with no decided choice')
            elif bound['sent']:
                out.append(f"I6 abandon_choice for a sent choice ({bound['what']})")
            elif bound['abandoned']:
                out.append(f"I6 abandon_choice twice for {bound['what']}")
            else:
                bound['abandoned'] = True
    counted = sum(r.counts.get('abandoned_choices', 0) for r in d.records)
    if counted != abandons:
        out.append(f'I6 abandoned_choices counts {counted}, abandon_choice was called {abandons} times')
    return out


def fingerprint(d, error):
    fp = _fingerprint(d, error)
    fp['calls'] = [[c[0], list(c[1]) if isinstance(c[1], tuple) else c[1]] for c in d.spy.calls
                   if c[0] in ('begin', 'feed', 'close', 'decide', 'confirm', 'retry', 'send', 'tentative?', 'choice',
                               'snapshot', 'abandon', 'accept_rejection')]
    return fp


B.check, B.fingerprint = check, fingerprint
BASE_SKIP = set()   # scenarios the base constructor or the base-era actor cannot run (retry hook, strict policy)


def decide_started(d, rqid):
    return lambda: any(c[0] == 'decide' and c[1] == rqid for c in d.spy.calls)


def jump_once(d, ready, seconds=30):
    done = []
    def gate():
        if not ready():
            return False
        if not done:
            done.append(1)
            d.clock.advance(seconds)
        return True
    return gate


# ----- abandon_choice -----

@scenario('AB1_superseded_move_decision', chooses=[ch('move 1', 2)], status='COMPLETE', flags=BOTH, confirms=['move 1'])
def _(flag):
    d = B.BDriver(flag=flag, default=0, decider=dict(sleep=.12))
    return d, T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2))), d.after(1, F(*WIN)))


@scenario('AB2_two_decisions_superseded_in_a_row', chooses=[ch('move 1', 3)], status='COMPLETE', flags=BOTH,
          confirms=['move 1'])
def _(flag):
    d = B.BDriver(flag=flag, default=0, decider=dict(sleep=.12))
    return d, T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2))),
                       T.Gate(decide_started(d, 2), F(*TURN(3)), F(T.request(3))), d.after(1, F(*WIN)))


@scenario('AB3_expired_before_the_decision_is_not_abandoned', chooses=[ch('move 1', 1), ch('move 1', 2)],
          status='COMPLETE', flags=BOTH, confirms=['move 1'],
          note='no decision was made for request 1 (its default went out), so there is nothing to abandon')
def _(flag):
    d = B.BDriver(flag=flag, default=0, strict=flag)
    return d, T.opened(d, F(T.request(1)), T.Gate(jump_once(d, lambda: True), F(OPP_WARN)),
                       d.after(1, F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN)))


BASE_SKIP.add('AB3_expired_before_the_decision_is_not_abandoned')


@scenario('AB4_strict_policy_retry_superseded_then_next_turn', chooses=[ch('switch 2', 1), ch('move 1', 3)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = B.BDriver(flag=flag, strict=True, retry_sleep=.12, plan={3: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))),
                       B.after_retry_started(d, F(*TURN(3)), F(T.request(3))), d.after(2, F(*WIN)))


@scenario('AB5_strict_policy_retry_late_then_next_turn', status='COMPLETE', confirms=['move 1'],
          chooses=[ch('switch 2', 1), ch('move 1', 2), ch('move 1', 3)])
def _(flag):
    d = B.BDriver(flag=flag, strict=True, retry_sleep=.05, plan={3: 0})
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2))),
                       T.Gate(jump_once(d, d.cell.retry_started.is_set), F(OPP_WARN)),
                       d.after(2, F(*TURN(3)), F(T.request(3))), d.after(3, F(*WIN)))


@scenario('AB6_strict_policy_tentative_decision_late_then_next_turn', chooses=[ch('move 1', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'])
def _(flag):
    d = B.BDriver(flag=flag, strict=True, plan={2: 0})
    return d, T.opened(d, F(mt(1)), T.Gate(jump_once(d, lambda: d.decider.done.is_set()), F(OPP_WARN)),
                       d.after(1, F(*TURN(2)), F(T.request(2))), d.after(2, F(*WIN)))


@scenario('AB7_strict_policy_tentative_decision_superseded_then_refused_switch', status='COMPLETE',
          chooses=[ch('switch 2', 2), ch('move 1', 3), ch('move 1', 4)], confirms=['move 1', 'move 1'])
def _(flag):
    d = B.BDriver(flag=flag, strict=True, decider=dict(sleep=.12), plan={4: 0})
    return d, T.opened(d, F(mt(1)), d.when(d.decider.started, F(*TURN(2)), F(mt(2))),
                       d.after(1, F(TRAPPED), F(treq(3))), d.after(2, F(*TURN(4)), F(T.request(4))), d.after(3, F(*WIN)))


@scenario('AB8_superseded_then_the_game_ends_in_the_same_drain', chooses=[], status='COMPLETE', flags=BOTH, confirms=[],
          note='the newer request and the terminal are both buffered when the decision returns: the actor is closed, '
               'so nothing is abandoned')
def _(flag):
    d = B.BDriver(flag=flag, default=0, decider=dict(sleep=.12))
    return d, T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2)), F(*FORFEIT)))


@scenario('AB9_superseded_by_a_wait_request_then_quiet', chooses=[ch('move 1', 3)], status='COMPLETE', flags=BOTH,
          confirms=['move 1'])
def _(flag):
    d = B.BDriver(flag=flag, default=0, strict=flag, decider=dict(sleep=.12))
    return d, T.opened(d, F(T.request(1)), d.when(d.decider.started, F(*TURN(2)), F(T.request(2, wait=True))),
                       d.later(.3, F(*TURN(3)), F(T.request(3))), d.after(1, F(*WIN)))


BASE_SKIP.add('AB9_superseded_by_a_wait_request_then_quiet')


@scenario('AB10_refused_switch_whose_retry_is_stuck_is_not_abandoned', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='FAILED', cause='decision_timeout', confirms=[], patches=dict(CLOSE_WAIT_SECONDS=.1))
def _(flag):
    started = threading.Event()
    def retry(snapshot, rng):
        d.spy._log('retry', None)
        started.set()
        time.sleep(.8)
        d.spy._log('retried', None)
    d = B.BDriver(flag=flag, cap=.3, retry=retry)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2)))), dict(limit=8)


BASE_SKIP.add('AB10_refused_switch_whose_retry_is_stuck_is_not_abandoned')


# ----- the other second-pass changes -----

@scenario('SP1_event_then_trapped_error_in_one_frame', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='trapped_retry_protocol', confirms=[])
def _(flag):
    d = B.BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(*TURN(2), TRAPPED), F(treq(2)))), T.EOF)


@scenario('SP2_three_trapped_errors_in_one_frame', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='server_error_line', confirms=[])
def _(flag):
    d = B.BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED, TRAPPED, TRAPPED), F(treq(2)))), T.EOF)


@scenario('SP3_re_sent_request_then_event_in_its_frame', chooses=[ch('switch 2', 1), ch('move 1', 2)],
          status='COMPLETE', confirms=['move 1'],
          note='an event AFTER the re-sent request in its frame is not the refused pattern: held, folded after the retry')
def _(flag):
    d = B.BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2), '|-message|after')), d.after(2, F(*WIN)))


@scenario('SP4_re_sent_request_with_one_more_move', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='trapped_retry_incompatible', confirms=[])
def _(flag):
    d = B.BDriver(flag=flag)
    moves = [dict(id='bodyslam', pp=24, maxpp=24), dict(id='rest', pp=8, maxpp=8)]
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2, active=dict(moves=moves))))), T.EOF)


@scenario('SP13_re_sent_request_with_another_single_move', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='trapped_retry_incompatible', confirms=[], note='the same NUMBER of moves, another id')
def _(flag):
    d = B.BDriver(flag=flag)
    moves = [dict(id='rest', pp=8, maxpp=8)]
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2, active=dict(moves=moves)))), d.after(2, F(*WIN))), T.EOF)


@scenario('SP5_re_sent_request_same_ids_other_pp', chooses=[ch('switch 2', 1), ch('move 1', 2)], status='COMPLETE',
          confirms=['move 1'], note='the same move ids (pp is not compared): the same turn')
def _(flag):
    d = B.BDriver(flag=flag)
    moves = [dict(id='bodyslam', pp=23, maxpp=24)]
    return d, T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2, active=dict(moves=moves)))), d.after(2, F(*WIN)))


@scenario('SP6_re_sent_request_whose_only_move_is_now_disabled', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause=None, confirms=[])
def _(flag):
    d = B.BDriver(flag=flag)
    moves = [dict(id='bodyslam', pp=24, maxpp=24, disabled=True)]
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(TRAPPED), F(treq(2, active=dict(moves=moves))))), T.EOF)


@scenario('SP7_wait_request_after_the_switch_with_an_event_before_the_send', chooses=[ch('switch 2', 1)],
          status='REFUSED', cause='trapped_retry_protocol', confirms=[],
          note='as P3, but a battle line arrived during the tentative decision, so the event flag is already set when '
               'the request arrives. Not the pinned server (two anomalies).')
def _(flag):
    d = B.BDriver(flag=flag, decider=dict(sleep=.12))
    return d, (*T.opened(d, F(mt(1)), d.when(d.decider.started, F('|-message|late line')),
                         d.after(1, F(T.request(2, wait=True)), F(TRAPPED), F(treq(3))), d.after(2, F(*WIN))), T.EOF)


@scenario('SP8_terminal_overflowing_the_held_bound_after_the_refusal', chooses=[ch('switch 2', 1)], status='COMPLETE',
          patches=dict(MAX_HELD_LINES=5), confirms=[])
def _(flag):
    d = B.BDriver(flag=flag)
    return d, T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(OPP_WARN), F(TRAPPED), F(OPP_WARN, OPP_WARN, *FORFEIT)))


@scenario('SP9_held_bound_still_enforced_after_the_refusal', chooses=[ch('switch 2', 1)], status='REFUSED',
          cause='flood', patches=dict(MAX_HELD_LINES=5), confirms=[])
def _(flag):
    d = B.BDriver(flag=flag)
    return d, (*T.opened(d, F(mt(1)), d.after(1, F(OPP_WARN), F(OPP_WARN), F(TRAPPED), F(OPP_WARN, OPP_WARN, OPP_WARN))), T.EOF)


def _odd_moves(value):
    packet = json.loads(T.request(1)[9:])
    packet['active'][0]['moves'] = value
    return '|request|' + json.dumps(packet)


@scenario('SP10_flag_off_request_whose_moves_is_a_number', chooses=[ch('switch 2', 1)], status='COMPLETE',
          flags=(False,), confirms=[],
          note='a malformed request (moves: 5). 46fbcde0 offers its legal switch and plays on; with the setting off '
               'the client must do the same')
def _(flag):
    d = B.BDriver(flag=flag)
    return d, T.opened(d, F(_odd_moves(5)), d.after(1, F(*WIN)))


@scenario('SP11_flag_off_request_whose_moves_is_true', chooses=[ch('switch 2', 1)], status='COMPLETE',
          flags=(False,), confirms=[], note='as SP10 (moves: true)')
def _(flag):
    d = B.BDriver(flag=flag)
    return d, T.opened(d, F(_odd_moves(True)), d.after(1, F(*WIN)))


@scenario('SP12_stale_event_flag_then_a_request_without_an_update', chooses=[ch('move 1', 1)], status='REFUSED',
          cause='request_without_update', confirms=[],
          note='a battle line arrives during decide(1); choice 1 is sent; request 2 follows with no update after the '
               'choice. Not the pinned server; the module documents that a split update is not detected.')
def _(flag):
    d = B.BDriver(flag=flag, default=0, strict=True, decider=dict(sleep=.12))
    return d, (*T.opened(d, F(T.request(1)), d.when(d.decider.started, F('|-message|late line')),
                         d.after(1, F(T.request(2))), d.after(2, F(*WIN))), T.EOF)


# ----- LiveProtocolActor.abandon_choice, directly (no client): what the transport relies on -----

def actor_checks():
    import itertools
    import random
    from pokezero.live_protocol_actor import ActorContract, LiveProtocolActor, RawPolicy
    from pokezero.policy import PolicyDecision
    streams = itertools.count(1)

    def build(flag, told=None):
        class Counting(RawPolicy):
            def abandon_choice(self):
                told.append('abandon')

            def confirm_choice(self, choice):
                told.append(f'confirm {choice}')
        select = lambda observation, *, rng: PolicyDecision(observation.legal_action_mask.index(True), 'fixture')
        policy = RawPolicy if told is None else Counting
        a = LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: T.Backend(c, [], False),
                              policy_factory=lambda c: policy(c, select, lambda: None), allow_maybe_trapped_switches=flag)
        a.begin_game(battle_id='direct', owner='p1', seed=1, stream_id=next(streams))
        a.accept_owner_stream(battle_id=a.battle_id, owner=a.owner, generation=a.generation, prefix_sha256=a.prefix_sha256,
                              lines=(*T.START, T.request(1)))
        return a

    def decide(a):
        snapshot = a.snapshot_boundary()
        a.decide(snapshot, rng=random.Random(1))
        return a.choice(snapshot)

    def outcome(fn):
        try:
            value = fn()
            return 'ok' if value is None else repr(value)
        except Exception as error:
            return f'{type(error).__name__}: {error}'

    cases = {}

    def case(name, expected, fn):
        cases[name] = (expected, fn)

    def abandoned_then_confirm():
        told = []
        a = build(True, told)
        choice = decide(a)
        return [outcome(a.abandon_choice), told[:], outcome(lambda: a.confirm_choice(choice)), told[:]]
    case('ACT1_an_abandoned_choice_tells_the_policy_once_and_cannot_be_confirmed_afterwards',
         ['ok', ['abandon'], 'ValueError: acknowledgement does not match the pending owning choice', ['abandon']],
         abandoned_then_confirm)

    def twice():
        told = []
        a = build(True, told)
        decide(a)
        return [outcome(a.abandon_choice), outcome(a.abandon_choice), told]
    case('ACT2_a_second_abandon_is_a_no_op', ['ok', 'ok', ['abandon']], twice)

    def nothing_bound():
        told = []
        a = build(True, told)
        return [outcome(a.abandon_choice), told]
    case('ACT3_abandon_with_nothing_bound_does_not_reach_the_policy', ['ok', []], nothing_bound)

    def after_confirm():
        told = []
        a = build(True, told)
        choice = decide(a)
        a.confirm_choice(choice)
        return [outcome(a.abandon_choice), told]
    case('ACT4_abandon_after_the_confirm_does_not_reach_the_policy', ['ok', ['confirm move 1']], after_confirm)

    def closed():
        told = []
        a = build(True, told)
        decide(a)
        a.close_game()
        return [outcome(a.abandon_choice), told]
    case('ACT5_abandon_on_a_closed_actor_raises', ['ValueError: actor not active', []], closed)

    def poisoned():
        told = []
        a = build(True, told)
        decide(a)
        a._poison(ValueError('poisoned'))
        return [outcome(a.abandon_choice), told]
    case('ACT6_abandon_on_a_poisoned_actor_raises', ['ValueError: actor not active', []], poisoned)

    def setting_off():
        told = []
        a = build(False, told)
        decide(a)
        return [outcome(a.abandon_choice), told]
    case('ACT7_with_the_setting_off_abandon_does_not_reach_the_policy', ['ok', []], setting_off)

    def plain_policy():
        a = build(True)
        choice = decide(a)
        return [outcome(a.abandon_choice), outcome(lambda: a.confirm_choice(choice))]
    case('ACT8_a_policy_without_abandon_choice_is_fine',
         ['ok', 'ValueError: acknowledgement does not match the pending owning choice'], plain_policy)

    def idle():
        a = LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: T.Backend(c, [], False),
                              policy_factory=lambda c: RawPolicy(c, lambda o, *, rng: None, lambda: None),
                              allow_maybe_trapped_switches=True)
        return [outcome(a.abandon_choice)]
    case('ACT9_abandon_before_any_game_raises', ['ValueError: actor not active'], idle)

    results = []
    for name, (expected, fn) in cases.items():
        try:
            got, error = fn(), None
        except Exception as caught:
            got, error = None, f'{type(caught).__name__}: {caught}'
        mismatch = [] if got == expected else [f'got {got if error is None else error}, expected {expected}']
        results.append(dict(name=name, flag=True, error=error, fingerprint=dict(outcome=got, error=error), violations=[],
                            mismatch=mismatch, note='LiveProtocolActor.abandon_choice, called directly'))
    return results
