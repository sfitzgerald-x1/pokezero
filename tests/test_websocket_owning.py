"""The owning actor over a Showdown websocket (pokezero.websocket_owning): a strictly sequential client, driven through
its real loop with a fake BLOCKING socket (scripted frames, some held until a condition holds, e.g. a choice was sent),
a controllable clock (real time plus jumps), a real LiveProtocolActor with fixture providers, and a real captured frame
sequence. Every test asserts on what was SENT and, where it matters, on the actor's begin, feed and close calls."""
from collections import deque
import json
from pathlib import Path
import socket
import threading
import time
import unittest
from unittest import mock
import types

import numpy as np

from pokezero import websocket_owning as ws
from pokezero.live_protocol_actor import (ActorContract, LiveProtocolActor, OwnedProvider, RawPolicy, SHAPES,
                                          _request_targets)
from pokezero.policy import PolicyDecision
from pokezero.showdown import _legal_action_mask

ROOM = 'battle-gen3randombattle-7'
URL = 'ws://127.0.0.1:8000/showdown/websocket'
NOTICE = '|inactive|Time left: 300 sec this turn | 300 sec total | 60 sec grace'
NOTICE7 = '|inactive|Time left: 7 sec this turn | 300 sec total | 60 sec grace'
EOF = object()


def request(rqid, *, owner='p1', wait=False, force=False, preview=False, maybe_trapped=False):
    pokemon = [dict(ident=f'{owner}: Mon{i}', details='Snorlax, L80', condition='120/240', active=i == 0,
                    moves=['bodyslam'], stats=dict(atk=100, def_=100, spa=100, spd=100, spe=100)) for i in range(2)]
    packet = dict(side=dict(id=owner, name='Alpha', pokemon=pokemon))
    if rqid is not None:
        packet['rqid'] = rqid
    if wait:
        packet['wait'] = True
    elif preview:
        packet['teamPreview'] = True
    elif force:
        packet['forceSwitch'] = [True]
    else:
        packet['active'] = [dict(moves=[dict(id='bodyslam', pp=24, maxpp=24)], **({'maybeTrapped': True} if maybe_trapped else {}))]
    return '|request|' + json.dumps(packet)


class Backend(OwnedProvider):
    def __init__(self, contract, log, fail_begin=False):
        super().__init__(contract)
        if fail_begin:
            raise RuntimeError('backend refused to start')
        self.log = log

    def ingest(self, lines):
        self.log.append(('ingest', tuple(lines)))

    def encode(self, snapshot):
        packet = json.loads(snapshot.own_request_line[9:])
        arrays = {k: np.zeros(s, np.float32 if k == 'numeric_features' else bool if k.endswith('mask') else np.int32)
                  for k, s in SHAPES.items()}
        arrays['attention_mask'][:] = True
        arrays['legal_action_mask'][:] = _legal_action_mask(packet)
        return arrays, _request_targets(packet)


def actor(log=None, *, trapped=False, fail_begin=False, action=0):
    log = [] if log is None else log
    def select(observation, *, rng):
        a = action if observation.legal_action_mask[action] else observation.legal_action_mask.index(True)
        return PolicyDecision(a, 'fixture')
    return LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: Backend(c, log, fail_begin),
                             policy_factory=lambda c: RawPolicy(c, select, lambda: None), allow_maybe_trapped_switches=trapped)


class Spy:
    """The actor, with its begin, feed, close and decide calls logged (call, detail, thread name, time)."""

    def __init__(self, inner, *, fail_feed=None):
        object.__setattr__(self, '_inner', inner)
        object.__setattr__(self, 'calls', [])
        object.__setattr__(self, '_fail_feed', fail_feed)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _log(self, call, detail):
        self.calls.append((call, detail, threading.current_thread().name, time.monotonic()))

    def begin_game(self, **k):
        self._log('begin', k['battle_id'])
        return self._inner.begin_game(**k)

    def accept_owner_stream(self, **k):
        self._log('feed', k['lines'])
        if self._fail_feed is not None and self._fail_feed(k['lines']):
            raise RuntimeError('feed failed')
        return self._inner.accept_owner_stream(**k)

    def close_game(self):
        receipt = self._inner.close_game()
        self._log('close', receipt.get('status'))
        return receipt

    def decide(self, snapshot, *, rng):
        self._log('decide', None)
        return self._inner.decide(snapshot, rng=rng)

    def confirm_choice(self, choice):
        self._log('confirm', choice)
        return self._inner.confirm_choice(choice)

    def retry_trapped_switch(self, snapshot, *, rng):
        self._log('retry', None)
        return self._inner.retry_trapped_switch(snapshot, rng=rng)

    def accept_trapped_rejection(self, snapshot):
        self._log('accept_rejection', None)
        return self._inner.accept_trapped_rejection(snapshot)

    def names(self):
        return [c[0] for c in self.calls]

    def fed(self):
        return [line for c in self.calls if c[0] == 'feed' for line in c[1]]


def frame(*lines, room=ROOM):
    return '>' + room + '\n' + '\n'.join(lines)


PLAYERS = ('|player|p1|Alpha|1|', '|player|p2|Beta|2|')
START = ('|', '|t:|1797000000', *PLAYERS, '|teamsize|p1|6', '|teamsize|p2|6', '|gametype|singles', '|gen|3',
         '|tier|[Gen 3] Random Battle', '|start', '|switch|p1a: Mon0|Snorlax, L80|120/240',
         '|switch|p2a: Foe|Tauros, L80|100/100', '|turn|1')
TURN = lambda n: ('|', f'|t:|17970000{n:02d}', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|-damage|p2a: Foe|80/100', '|upkeep', f'|turn|{n}')
WIN = ('|', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|-damage|p2a: Foe|0 fnt', '|faint|p2a: Foe', '|', '|win|Alpha')
LOGIN = ['|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
         '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}']
JOIN = frame('|init|battle', '|title|Alpha vs. Beta', '|j|☆Alpha')


def challenges(*names, fmt='gen3randombattle'):
    return '|updatechallenges|' + json.dumps(dict(challengesFrom={n: fmt for n in names}, challengeTo=None))


class Clock:
    """Real time plus jumps."""

    def __init__(self):
        self.offset = 0.

    def __call__(self):
        return time.monotonic() + self.offset

    def advance(self, seconds):
        self.offset += seconds


class Gate:
    """Frames held until `ready()` holds (checked whenever the client receives)."""

    def __init__(self, ready, *frames):
        self.ready, self.frames = ready, frames


class Socket:
    """A fake blocking websocket: a script of frames (strings, Gates, exceptions, EOF). recv(timeout) returns the next
    frame, waits (real time) for a gate, or raises TimeoutError; an empty script is the end of the stream."""

    EOF_WAIT = .05   # waits at least this long (the client's idle poll) see an empty script as the end of the stream

    def __init__(self):
        self.script, self.sent, self.dials = deque(), [], []
        self.cond = threading.Condition()
        self.consumed = 0
        self.send_hook = None
        self.closed = False
        self.closed_by_client = False

    def push(self, *items):
        with self.cond:
            self.script.extend(items)
            self.cond.notify_all()

    def recv(self, timeout=None):
        end = time.monotonic() + (3600 if timeout is None else timeout)
        with self.cond:
            while True:
                if self.closed:
                    raise EOFError()
                if not self.script:
                    if timeout is None or timeout >= self.EOF_WAIT:
                        raise EOFError()   # nothing more will come: an idle wait sees the end of the stream
                    raise TimeoutError()   # a drain's short quiet window just finds nothing buffered
                head = self.script[0]
                if isinstance(head, Gate):
                    if head.ready():
                        self.script.popleft()
                        self.script.extendleft(reversed(head.frames))
                        continue
                else:
                    self.script.popleft()
                    if head is EOF:
                        raise EOFError()
                    if isinstance(head, BaseException):
                        raise head
                    self.consumed += 1
                    return head
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError()
                self.cond.wait(min(remaining, .005))

    def send(self, text):
        if self.send_hook is not None:
            self.send_hook(text)
        with self.cond:
            self.sent.append((text, self.consumed))
            self.cond.notify_all()

    def close(self):
        self.closed_by_client = True

    def texts(self):
        return [t for t, _ in self.sent]

    def chooses(self):
        return [t for t, _ in self.sent if '/choose ' in t]


class Decider:
    """decide() as the client calls it: logged; can block (until released) or return a fixed choice per rqid."""

    def __init__(self, spy, *, choices=None, block=(), sleep=0.):
        self.spy, self.choices, self.block, self.sleep = spy, dict(choices or {}), set(block), sleep
        self.started, self.release, self.done = threading.Event(), threading.Event(), threading.Event()
        self.calls = []

    def __call__(self, snapshot, rng):
        rqid = json.loads(snapshot.own_request_line[9:])['rqid']
        self.calls.append((rqid, threading.current_thread().name))
        self.spy._log('decide', rqid)
        self.started.set()
        try:
            if rqid in self.block:
                self.release.wait(20)
            if self.sleep:
                time.sleep(self.sleep)
            if rqid in self.choices:
                return self.choices[rqid]
            self.spy._inner.decide(snapshot, rng=rng)
            return self.spy._inner.choice(snapshot)
        finally:
            self.spy._log('decided', rqid)
            self.done.set()


class Driver:
    """A client running its real sequential loop (in a thread, so a hang fails the test) against a fake socket."""

    def __init__(self, *, mode='accept', games=1, a=None, timer=False, decider=None, cap=2.0, fail_feed=None, poll=.05, **options):
        self.socket, self.clock, self.records = Socket(), Clock(), []
        self.spy = Spy(actor() if a is None else a, fail_feed=fail_feed)
        self.decider = Decider(self.spy, **(decider or {}))
        # The tests opt in to maybe-trapped switches exactly when their actor has them on (the client requires both).
        options.setdefault('maybe_trapped_switches', getattr(self.spy, 'allow_maybe_trapped_switches', False) is True)
        self.client = ws.WebsocketOwningClient(self.spy, username='Alpha', websocket_url=URL, opponent='Beta', mode=mode,
                                               games=games, timer=timer, on_game=self.records.append, clock=self.clock,
                                               decide=self.decider, decision_cap=cap, poll=poll, **options)
        self.error = None

    def opener(self, numerics, port, path):
        self.socket.dials.append((numerics, port, path))
        return self.socket

    def run(self, *items, limit=20):
        self.socket.push(*items)
        def target():
            try:
                self.client._run(self.opener)
            except BaseException as error:   # recorded for the test
                self.error = error
        thread = threading.Thread(target=target)
        thread.start()
        thread.join(limit)
        hung = thread.is_alive()
        self.socket.closed = True
        self.decider.release.set()
        thread.join(5)
        if hung:
            raise AssertionError('the client did not return')
        return self

    def after(self, n, *frames):
        """Frames the server sends only once n choices have been sent (it waits for the player)."""
        return Gate(lambda: len(self.socket.chooses()) >= n, *frames)

    def when(self, event, *frames):
        return Gate(event.is_set, *frames)

    def later(self, seconds, *frames):
        """Frames held until `seconds` (real time) after the first time the client looks for them."""
        first = []
        def ready():
            first.append(time.monotonic())
            return time.monotonic() - first[0] >= seconds
        return Gate(ready, *frames)

    def after_delay(self, n, seconds, *frames):
        """Frames the server sends `seconds` after the n-th choice (a server that answers late)."""
        seen = []
        def ready():
            if len(self.socket.chooses()) < n:
                return False
            seen.append(time.monotonic())
            return time.monotonic() - seen[0] >= seconds
        return Gate(ready, *frames)

    def record(self):
        self.assert_one()
        return self.records[0]

    def assert_one(self):
        assert len(self.records) == 1, self.records


def opened(d, *extra):
    """Logged in, accepted Beta's challenge, joined, the battle started; then `extra`."""
    return (*LOGIN, JOIN, frame(*START), *extra)


def choose(choice, rqid, room=ROOM):
    return f'{room}|/choose {choice}|{rqid}'


class HappyPathTests(unittest.TestCase):
    def test_one_game_accept_mode_folds_through_the_terminal_and_closes_on_it(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*TURN(2)), frame(request(2))), d.after(2, frame(*WIN))))
        self.assertEqual(d.socket.texts(), ['|/trn Alpha,0,', '|/utm null', '|/accept beta', choose('move 1', 1),
                                            choose('move 1', 2), f'{ROOM}|/leave'])
        r = d.record()
        self.assertEqual((r.status, r.winner, r.close), ('COMPLETE', 'Alpha', 'TERMINAL_UNQUALIFIED'))
        names = d.spy.names()
        self.assertEqual(names.count('begin'), 1)
        self.assertEqual(names.count('close'), 1)
        self.assertEqual(names[-1], 'close')
        self.assertEqual(d.spy.fed()[-1], '|win|Alpha')    # the terminal itself was folded before the close
        self.assertIsNone(d.error)

    def test_decide_runs_on_the_helper_thread_and_never_overlaps_an_actor_call(self):
        d = Driver(decider=dict(sleep=.05))
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*TURN(2)), frame(request(2))), d.after(2, frame(*WIN))))
        calls = d.spy.calls
        main = {c[2] for c in calls if c[0] in ('begin', 'feed', 'close')}
        helper = {c[2] for c in calls if c[0] in ('decide', 'decided')}
        self.assertEqual(len(main), 1)
        self.assertTrue(all(n.startswith('websocket-owning-decide') for n in helper))
        inside = False
        for call in calls:   # between a decide and its decided, no other actor call
            if call[0] == 'decide':
                inside = True
            elif call[0] == 'decided':
                inside = False
            else:
                self.assertFalse(inside, call[:2])

    def test_with_the_timer_on_the_choice_waits_for_the_requests_own_notice(self):
        d = Driver(timer=True)
        d.run(*opened(d, frame(request(1)), frame(NOTICE), d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertIn(f'{ROOM}|/timer on', d.socket.texts())
        calls = d.spy.calls
        notice_fed = next(i for i, c in enumerate(calls) if c[0] == 'feed' and NOTICE in c[1])
        decided = next(i for i, c in enumerate(calls) if c[0] == 'decide')
        self.assertLess(notice_fed, decided)
        self.assertEqual(d.record().counts['notice_timeouts'], 0)

    def test_a_missing_notice_is_waited_for_briefly_then_counted(self):
        d = Driver(timer=True)
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        r = d.record()
        self.assertEqual(r.counts['notice_timeouts'], 1)
        self.assertGreaterEqual(r.sends[0].started_at - r.sends[0].received_at, ws.NOTICE_GRACE_SECONDS * .9)

    def test_timer_off_after_on_does_not_wait_for_a_notice(self):
        d = Driver(timer=True)
        d.run(*opened(d, frame('|inactive|Battle timer is ON: inactive players will automatically lose when time\'s up.'),
                      frame('|inactiveoff|Battle timer is now OFF.'), frame(request(1)), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual(r.counts['notice_timeouts'], 0)
        self.assertLess(r.sends[0].started_at - r.sends[0].received_at, ws.NOTICE_GRACE_SECONDS / 2)

    def test_wait_requests_are_never_answered_and_forced_switches_are(self):
        d = Driver()
        d.run(*opened(d, frame(request(1, wait=True)), frame('|', '|faint|p1a: Mon0'), frame(request(2, force=True)),
                      d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 2)])


class SupersedeTests(unittest.TestCase):
    """Frames buffered while a decision runs are folded before anything is sent; the old request is then dead."""

    def test_the_queued_update_and_request_race_sends_only_the_newer_choice(self):
        d = Driver(decider=dict(choices={1: 'switch 2', 2: 'move 1'}, sleep=.2))
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(*TURN(2)), frame(request(2))),
                      d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 2)])
        self.assertNotIn('switch 2', ' '.join(d.socket.texts()))
        self.assertEqual(d.record().counts['superseded'], 1)

    def test_a_newer_wait_request_kills_the_pending_one(self):
        d = Driver(decider=dict(choices={1: 'switch 2'}, sleep=.2))
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame('|', '|move|p2a: Foe|Tackle|p1a: Mon0'),
                                                                        frame(request(2, wait=True))), EOF))
        self.assertEqual(d.socket.chooses(), [])

    def test_a_terminal_during_the_decision_ends_the_game_with_nothing_sent_and_closes_after_it(self):
        d = Driver(decider=dict(choices={1: 'switch 2'}, sleep=.2))
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [])
        r = d.record()
        self.assertEqual((r.status, r.close), ('COMPLETE', 'TERMINAL_UNQUALIFIED'))
        names = d.spy.names()
        self.assertLess(names.index('decided'), names.index('close'))

    def test_late_drained_frames_do_not_resurrect_an_answered_request(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), frame(NOTICE), d.after(1, frame(*TURN(2)), frame(request(2))),
                      d.after(2, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1), choose('move 1', 2)])


class StuckDecisionTests(unittest.TestCase):
    """A decision that does not return by the deadline: the default (if still current), then the client fails."""

    def test_the_default_goes_out_then_the_client_fails_and_plays_no_further_game(self):
        d = Driver(games=2, cap=.3, decider=dict(choices={1: 'switch 2'}, block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .2):
            d.run(*opened(d, frame(request(1))), challenges('beta'))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual(d.socket.texts()[-1], f'{ROOM}|/leave')
        self.assertNotIn('|/accept beta', d.socket.texts()[3:])
        r = d.record()
        self.assertEqual((r.status, r.cause, r.close), ('FAILED', 'decision_timeout', 'not_closed_decision_running'))
        self.assertEqual(r.sends[0].kind, 'watchdog_default')
        self.assertEqual(d.client.stop_cause[0], 'decision_timeout')
        self.assertNotIn('close', d.spy.names())    # never closed under a running decision

    def test_a_decision_returning_during_the_close_wait_lets_the_actor_close(self):
        d = Driver(cap=.3, decider=dict(choices={1: 'switch 2'}, sleep=.6))
        d.run(*opened(d, frame(request(1))))
        r = d.record()
        self.assertEqual(r.status, 'FAILED')
        self.assertEqual(r.close, 'ABORTED_UNQUALIFIED')
        names = d.spy.names()
        self.assertLess(names.index('decided'), names.index('close'))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])   # the default, never the late decision

    def test_no_default_when_a_newer_request_is_buffered(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(*TURN(2)), frame(request(2)))))
        self.assertEqual(d.socket.chooses(), [])
        self.assertEqual(d.record().cause, 'decision_timeout')

    def test_no_default_when_a_wait_or_a_terminal_is_buffered(self):
        for late in (frame(request(2, wait=True)), frame(*WIN)):
            d = Driver(cap=.3, decider=dict(block={1}))
            with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
                d.run(*opened(d, frame(request(1)), d.when(d.decider.started, late)))
            self.assertEqual(d.socket.chooses(), [], late)

    def test_a_late_notice_shortens_the_deadline(self):
        d = Driver(timer=True, cap=60, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), frame(NOTICE7)))
        r = d.record()
        self.assertEqual(r.sends[0].kind, 'watchdog_default')
        s = r.sends[0]
        self.assertTrue(3.2 < s.sent_at - s.received_at < 4., s.sent_at - s.received_at)   # 7 s left: half of it

    def test_a_notice_never_extends_and_timer_off_never_extends_the_deadline(self):
        for later in (NOTICE, '|inactiveoff|Battle timer is now OFF.'):
            d = Driver(timer=True, cap=60, decider=dict(block={1}))
            with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
                d.run(*opened(d, frame(request(1)), frame(NOTICE7), frame(later)))
            s = d.record().sends[0]
            self.assertLess(s.sent_at - s.received_at, 4., later)

    def test_slow_control_sends_cannot_delay_the_default(self):
        """Reviewer r3, blocker 2: unwanted challenges during a game are not answered while a decision is pending (or
        at all during a game), so a slow control send cannot push the default past the server's limit."""
        d = Driver(timer=True, cap=60, decider=dict(block={1}))
        d.socket.send_hook = lambda text: d.clock.advance(4) if '/choose' not in text else None
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), challenges('gamma', 'delta'), frame(NOTICE7)))
        texts = d.socket.texts()
        self.assertFalse([t for t in texts if '/reject' in t])
        s = d.record().sends[0]
        self.assertEqual(s.kind, 'watchdog_default')
        self.assertLess(s.sent_at - s.received_at, 4.)
        self.assertEqual(d.client.refusals['challenge_ignored'], 2)


class RequestRuleTests(unittest.TestCase):
    def test_duplicate_older_missing_and_non_integer_rqids_are_refused_before_anything_is_sent(self):
        cases = {'duplicate': [frame(request(1)), (1, frame(*TURN(2)), frame(request(1)))],
                 'older': [frame(request(3)), (1, frame(*TURN(2)), frame(request(2)))],
                 'missing': [frame(request(None))],
                 'float': [frame(request(1.0))], 'bool': [frame(request(True))], 'string': [frame(request('1'))]}
        expected = {'duplicate': ('rqid_not_newer', 1), 'older': ('rqid_not_newer', 1), 'missing': ('rqid_missing', 0),
                    'float': ('rqid_missing', 0), 'bool': ('rqid_missing', 0), 'string': ('rqid_missing', 0)}
        for name, items in cases.items():
            d = Driver()
            script = [x if isinstance(x, str) else d.after(x[0], *x[1:]) for x in items]
            d.run(*opened(d, *script), EOF)
            cause, chooses = expected[name]
            self.assertEqual((d.record().cause, len(d.socket.chooses())), (cause, chooses), name)
            self.assertIn(f'{ROOM}|/forfeit', d.socket.texts(), name)

    def test_a_request_before_any_update_is_refused(self):
        d = Driver()
        start = tuple(l for l in START if not l.startswith('|switch|') and l != '|turn|1')
        d.run(*LOGIN, JOIN, frame(*start), frame(request(1)), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('request_without_update', []))

    def test_a_reused_update_does_not_satisfy_the_next_request(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(request(2)))), EOF)
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual(d.record().cause, 'request_without_update')

    def test_a_request_before_its_split_update_is_refused(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(request(2)), frame(*TURN(2)))), EOF)
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual(d.record().cause, 'request_without_update')

    def test_team_preview_and_another_seat_are_refused(self):
        for req, cause in ((request(1, preview=True), 'unsupported_request'), (request(1, owner='p2'), 'wrong_owner')):
            d = Driver()
            d.run(*opened(d, frame(req)), EOF)
            self.assertEqual((d.record().cause, d.socket.chooses()), (cause, []))

    def test_a_win_and_a_request_in_one_frame_is_a_win_and_the_close_receipt_is_terminal(self):
        """The mutant 'keep lines after the terminal' changes the close receipt; this pins it."""
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN, request(2)))))
        r = d.record()
        self.assertEqual((r.status, r.close), ('COMPLETE', 'TERMINAL_UNQUALIFIED'))
        self.assertEqual(r.dropped['(after terminal)'], 1)
        self.assertEqual(d.spy.fed()[-1], '|win|Alpha')
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])

    def test_with_maybe_trapped_switches_off_no_switch_is_offered_or_sent(self):
        packet = json.loads(request(1, maybe_trapped=True)[9:])
        mask = _legal_action_mask(packet)
        self.assertTrue(any(mask[:4]) and not any(mask[4:]))
        self.assertEqual(ws.default_choice(packet), 'move 1')
        d = Driver(a=actor(action=4))   # a model that wants to switch can only move
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])

    def test_maybe_trapped_switches_are_off_by_default_and_opt_in_only(self):
        build = lambda a, **kw: ws.WebsocketOwningClient(a, username='Alpha', websocket_url=URL, opponent='Beta', mode='accept', **kw)
        self.assertIs(build(actor()).maybe_trapped, False)                       # the default
        self.assertIs(build(actor(trapped=True), maybe_trapped_switches=True).maybe_trapped, True)
        for a, kw in ((actor(trapped=True), {}), (actor(), dict(maybe_trapped_switches=True)),
                      (actor(), dict(maybe_trapped_switches=1))):
            with self.subTest(flag=a.allow_maybe_trapped_switches, **{k: repr(v) for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    build(a, **kw)

    def test_the_actors_maybe_trapped_setting_is_fixed_for_the_clients_life(self):
        d = Driver()
        d.spy._inner.allow_maybe_trapped_switches = True
        d.run(*opened(d, frame(request(1))), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('actor_changed', []))
        self.assertNotIn('begin', d.spy.names())

    def test_an_illegal_model_choice_is_refused_not_sent(self):
        d = Driver(decider=dict(choices={1: 'switch 5'}))
        d.run(*opened(d, frame(request(1))))
        self.assertEqual((d.record().cause, d.socket.chooses()), ('illegal_choice', []))


class RoomAndChallengeTests(unittest.TestCase):
    def test_a_room_with_the_wrong_players_is_left_without_a_choice_and_the_actor_never_begins(self):
        d = Driver()
        start = tuple(l.replace('Beta', 'Gamma') for l in START)
        d.run(*LOGIN, JOIN, frame(*start), frame(request(1)), EOF)
        r = d.record()
        self.assertEqual((r.status, r.cause), ('REFUSED', 'wrong_players'))
        self.assertEqual(d.socket.texts()[-1], f'{ROOM}|/leave')
        self.assertFalse([t for t in d.socket.texts() if '/forfeit' in t or '/choose' in t])
        self.assertEqual(d.spy.calls, [])
        self.assertEqual(d.client.game['prefix'], [])

    def test_a_seat_renamed_before_the_start_is_not_this_pairing(self):
        d = Driver()
        d.run(*LOGIN, JOIN, frame('|player|p2|Gamma|2|'), frame(*START), EOF)
        self.assertEqual(d.record().cause, 'wrong_players')

    def test_errors_before_the_players_are_known_never_forfeit(self):
        for extra in (frame('|error|x'), frame(request(1))):
            d = Driver()
            d.run(*LOGIN, JOIN, extra, EOF)
            self.assertFalse([t for t in d.socket.texts() if '/forfeit' in t], extra)

    def test_unknown_rooms_are_ignored_and_never_forfeited_and_their_frames_are_capped(self):
        d = Driver()
        d.run(*opened(d, frame('|deinit', room='battle-gen3randombattle-99'), frame(request(1)),
                      d.after(1, frame(*WIN))))
        self.assertFalse([t for t in d.socket.texts() if '-99' in t])
        self.assertEqual(d.client.refusals['unknown_room_frames'], 1)
        d = Driver()
        many = [frame('|j|x', room=f'battle-gen3randombattle-{1000 + i}') for i in range(2100)]
        d.run(*opened(d, *many))
        self.assertEqual(d.client.stop_cause[0], 'flood')
        self.assertEqual(d.client.refusals['unknown_room_frames'], ws.MAX_UNKNOWN_FRAMES + 1)
        self.assertLessEqual(len(d.socket.texts()), 4)
        self.assertLessEqual(set(d.client.refusals), ws.REFUSAL_KEYS)

    def test_dropped_lines_use_fixed_keys_and_count_toward_the_line_budget(self):
        d = Driver()
        junk = [frame(*(f'junk {i}-{j}' for j in range(1000))) for i in range(51)]
        d.run(*opened(d, *junk))
        r = d.record()
        self.assertEqual((r.cause, r.detail), ('flood', 'too many lines in one game'))
        self.assertLessEqual(set(r.dropped), ws.DROPPED_KEYS)

    def test_lines_before_the_players_are_verified_are_bounded(self):
        d = Driver()
        d.run(*LOGIN, JOIN, *[frame(*(f'|gen|{i}' for i in range(100))) for _ in range(5)], EOF)
        self.assertEqual((d.record().cause, d.record().detail), ('flood', 'too many lines before the players were verified'))

    def test_the_configured_opponent_fifth_in_the_challenge_list_is_accepted(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('c1', 'c2', 'c3', 'c4', 'beta'), EOF)
        texts = d.socket.texts()
        self.assertIn('|/accept beta', texts)
        self.assertEqual(len([t for t in texts if '/reject' in t]), 4)

    def test_rejects_only_when_idle_and_capped(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges(*(f'x{i}' for i in range(25))), EOF)
        self.assertEqual(len([t for t in d.socket.texts() if '/reject' in t]), ws.MAX_REJECTS)
        self.assertEqual(d.client.refusals['challenge_ignored'], 5)

    def test_two_challenges_one_battle_and_no_second_room_while_a_game_runs(self):
        d = Driver()
        d.run(*opened(d, challenges('beta', 'gamma'), frame('|init|battle', room='battle-gen3randombattle-8'),
                      frame(request(1)), d.after(1, frame(*WIN))))
        texts = d.socket.texts()
        self.assertEqual(texts.count('|/accept beta'), 1)
        self.assertFalse([t for t in texts if 'gen3randombattle-8' in t or '/reject' in t])
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual(d.client.refusals['challenge_ignored'], 2)   # beta (busy) and gamma (busy)

    def test_another_format_is_rejected_and_an_unsupported_room_ends_recorded(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('beta', fmt='gen3ou'), EOF)
        self.assertIn('|/reject beta', d.socket.texts())
        d = Driver()
        d.run(*LOGIN, frame('|init|battle', room='battle-gen3ou-9'), EOF)
        r = d.record()
        self.assertEqual((r.status, r.cause), ('REFUSED', 'unsupported_format'))
        self.assertTrue(d.client.finished)

    def test_departures_and_rejoins_are_dropped_a_named_replacement_refuses_the_game(self):
        d = Driver()
        d.run(*opened(d, frame('|player|p2|'), frame('|player|p2|Beta|2|'), frame(request(1)), d.after(1, frame(*WIN))))
        self.assertEqual(d.record().dropped['player(departure or rejoin)'], 2)
        self.assertEqual(d.record().status, 'COMPLETE')
        for line in ('|player|p2|Mallory|3|', '|player|p1|Mallory|3|'):   # the opponent's seat, then this client's
            d = Driver()
            d.run(*opened(d, frame(request(1)), d.after(1, frame(line), frame(request(2)))), EOF)
            r = d.record()
            self.assertEqual((r.status, r.cause), ('REFUSED', 'identity_changed'), line)
            self.assertEqual(d.socket.chooses(), [choose('move 1', 1)], line)
            self.assertNotIn(line, d.spy.fed())

    def test_deinit_of_the_joined_room_ends_the_game_without_a_choice(self):
        d = Driver(decider=dict(sleep=.2))
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame('|deinit'))))
        r = d.record()
        self.assertEqual((r.status, r.cause, r.close), ('FAILED', 'room_closed', 'ABORTED_UNQUALIFIED'))
        self.assertEqual(d.socket.chooses(), [])

    def test_the_same_user_as_opponent_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'another user'):
            ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=URL, opponent='alpha', mode='accept')

    def test_a_game_from_an_earlier_room_never_sends_into_a_later_game_reusing_the_room_id(self):
        """Game 1 (room 7) ends during its decision; game 2 is room 8; game 3 reuses room 7. Zero stale choices: the
        game-1 decision ('switch 2') is never sent anywhere; only game 2's own decision is."""
        d = Driver(games=3, decider=dict(choices={1: 'switch 2', 2: 'move 1'}, sleep=.2))
        room8 = 'battle-gen3randombattle-8'
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(*WIN))),
              challenges('beta'), frame('|init|battle', '|title|Alpha vs. Beta', room=room8), frame(*START, room=room8),
              frame(request(2), room=room8), d.after(1, frame(*WIN, room=room8)),
              challenges('beta'), JOIN, frame(*START), frame(request(3)), EOF)
        self.assertEqual(d.socket.chooses(), [choose('move 1', 2, room8)])
        self.assertFalse([t for t in d.socket.texts() if 'switch 2' in t])
        self.assertEqual([r.status for r in d.records], ['COMPLETE', 'COMPLETE', 'REFUSED'])   # the actor refuses a reused battle id


class FailureTests(unittest.TestCase):
    def test_a_reader_exception_fails_the_game_and_closes_the_actor(self):
        d = Driver()
        d.run(*opened(d, ConnectionResetError('boom')))
        r = d.record()
        self.assertEqual((r.status, r.cause, r.close), ('FAILED', 'reader_error', 'ABORTED_UNQUALIFIED'))

    def test_a_clean_end_of_stream_fails_the_game(self):
        d = Driver()
        d.run(*opened(d, EOF))
        self.assertEqual((d.record().status, d.record().cause), ('FAILED', 'disconnect'))
        self.assertIn('close', d.spy.names())

    def test_a_binary_message_ends_the_connection(self):
        d = Driver()
        d.run(*opened(d, b'\x00'))
        self.assertEqual(d.record().cause, 'reader_error')

    def test_a_failed_or_timed_out_choice_send_fails_the_game(self):
        for error in (ConnectionResetError('reset'), TimeoutError('send timed out'), BlockingIOError(35, 'again')):
            d = Driver()
            def hook(text, error=error):
                if '/choose' in text:
                    raise error
            d.socket.send_hook = hook
            d.run(*opened(d, frame(request(1))))
            r = d.record()
            self.assertEqual((r.status, r.cause), ('FAILED', 'send_failed'), error)
            self.assertIn('close', d.spy.names())
            self.assertEqual(r.sends, [])

    def test_a_failed_timer_command_fails_the_game(self):
        d = Driver(timer=True)
        def hook(text):
            if '/timer on' in text:
                raise ConnectionResetError('reset')
        d.socket.send_hook = hook
        d.run(*opened(d, frame(request(1))))
        self.assertEqual((d.record().status, d.record().cause), ('FAILED', 'send_failed'))

    def test_a_failed_next_challenge_is_recorded(self):
        d = Driver(mode='challenge', games=2)
        sent = []
        def hook(text):
            sent.append(text)
            if '/challenge' in text and len([s for s in sent if '/challenge' in s]) == 2:
                raise ConnectionResetError('reset')
        d.socket.send_hook = hook
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', JOIN, frame(*START), frame(request(1)), d.after(1, frame(*WIN)),
              Gate(lambda: False, '|never'))
        self.assertEqual([r.status for r in d.records], ['COMPLETE'])
        self.assertEqual(d.client.stop_cause[0], 'send_failed')

    def test_a_failing_begin_closes_the_poisoned_actor(self):
        d = Driver(a=actor(fail_begin=True))
        d.run(*opened(d, frame(request(1))), EOF)
        r = d.record()
        self.assertEqual((r.status, r.cause), ('REFUSED', 'actor_error'))
        self.assertIsNotNone(r.close)
        self.assertEqual(d.socket.chooses(), [])

    def test_a_failing_begin_followed_at_once_by_a_terminal_is_not_a_completed_game(self):
        d = Driver(a=actor(fail_begin=True))
        d.run(*LOGIN, JOIN, frame(*START), frame(*WIN), EOF)
        r = d.record()
        self.assertEqual((r.status, r.cause), ('REFUSED', 'actor_error'))
        self.assertIsNone(d.error)

    def test_a_failing_terminal_feed_fails_the_game(self):
        d = Driver(fail_feed=lambda lines: '|win|Alpha' in lines)
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))), EOF)
        r = d.record()
        self.assertEqual(r.cause, 'actor_error')
        self.assertNotEqual(r.status, 'COMPLETE')
        self.assertIn('close', d.spy.names())

    def test_an_on_game_callback_that_raises_does_not_stop_the_client(self):
        d = Driver(games=2)
        d.client.on_game = lambda record: 1 / 0
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))), challenges('beta'),
              frame('|init|battle', room='battle-gen3randombattle-8'), EOF)
        self.assertEqual(len(d.client.records), 2)
        self.assertEqual(d.client.refusals['on_game_error'], 2)

    def test_login_and_challenge_waits_are_bounded(self):
        d = Driver()
        d.socket.push('|challstr|4|abc')
        threading.Timer(.2, lambda: d.clock.advance(ws.LOGIN_SECONDS + 1)).start()
        d.run(Gate(lambda: False, '|never'))
        self.assertEqual(d.client.stop_cause[0], 'login_timeout')
        d = Driver(mode='challenge')
        threading.Timer(.2, lambda: d.clock.advance(ws.EXPECT_SECONDS + 1)).start()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', Gate(lambda: False, '|never'))
        self.assertEqual(d.client.stop_cause[0], 'challenge_timeout')

    def test_control_sends_and_choices_per_game_are_capped(self):
        d = Driver()
        with mock.patch.object(ws, 'MAX_GAME_SENDS', 2):
            items = [frame(request(1))]
            for n in range(2, 5):
                items.append(d.after(n - 1, frame(*TURN(n)), frame(request(n))))
            d.run(*opened(d, *items), EOF)
        self.assertEqual(len(d.socket.chooses()), 2)
        self.assertEqual(d.record().cause, 'flood')
        d = Driver()
        with mock.patch.object(ws, 'MAX_CONTROL_SENDS', 2):
            d.run(*LOGIN, EOF)
        self.assertEqual(d.client.stop_cause[0], 'flood')
        self.assertLessEqual(len(d.socket.texts()), 2)

    def test_many_frames_during_a_request_are_folded_and_the_choice_still_goes_out(self):
        d = Driver()
        chatter = [frame('|c|☆Beta|hi') for _ in range(200)]
        d.run(*opened(d, frame(request(1)), *chatter, d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])

    def test_a_flood_during_a_request_refuses_the_game_with_nothing_sent(self):
        for where in ('settle', 'drain'):
            d = Driver(decider=dict(sleep=.2))
            chatter = [frame('|c|☆Beta|hi') for _ in range(ws.MAX_DRAIN_FRAMES + 5)]
            if where == 'settle':
                d.run(*opened(d, frame(request(1)), *chatter))
            else:
                d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *chatter)))
            r = d.record()
            self.assertEqual((r.cause, r.detail), ('flood', f'more than {ws.MAX_DRAIN_FRAMES} frames while a request was pending'), where)
            self.assertEqual(d.socket.chooses(), [], where)

    def test_exactly_the_bound_of_frames_during_a_request_is_not_a_flood(self):
        d = Driver()
        chatter = [frame('|c|☆Beta|hi') for _ in range(ws.MAX_DRAIN_FRAMES)]
        d.run(*opened(d, frame(request(1)), *chatter, d.after(1, frame(*WIN))))
        self.assertEqual((d.record().status, d.socket.chooses()), ('COMPLETE', [choose('move 1', 1)]))

    def test_a_drain_after_a_decision_near_its_deadline_still_folds_everything_before_sending(self):
        slow = lambda lines: time.sleep(.06) if any(l.startswith('|-message|') for l in lines) else None
        d = Driver(cap=.5, decider=dict(choices={1: 'switch 2', 2: 'move 1'}, sleep=.4), fail_feed=lambda lines: slow(lines) and False)
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *[frame(f'|-message|m{i}') for i in range(3)],
                                                     frame(*TURN(2)), frame(request(2))), d.after(1, frame(*WIN))))
        self.assertNotIn(choose('switch 2', 1), d.socket.chooses())


class DialBoundaryTests(unittest.TestCase):
    def test_localhost_is_resolved_at_the_dial_and_only_numeric_loopback_addresses_are_dialled(self):
        calls = []
        def resolve(host, port, **k):
            calls.append(host)
            return [(socket.AF_INET6, 1, 6, '', ('::1', port, 0, 0)), (socket.AF_INET, 1, 6, '', ('127.0.0.1', port))]
        client = ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url='ws://localhost:8000/showdown/websocket',
                                          opponent='Beta', mode='accept', resolve=resolve)
        dials = []
        def opener(numerics, port, path):
            dials.append((numerics, port, path))
            raise OSError('stop here')
        with self.assertRaises(ws.Refused):
            client._run(opener)
        self.assertEqual(dials, [(('::1', '127.0.0.1'), 8000, '/showdown/websocket')])
        self.assertEqual(calls, ['localhost', 'localhost'])   # at construction and again at the dial

    def test_external_names_addresses_userinfo_and_schemes_are_refused_before_any_dial(self):
        for url in ('ws://example.com/x', 'ws://8.8.8.8/x', 'wss://127.0.0.1/x', 'ws://u:p@127.0.0.1/x', 'ws://:@127.0.0.1/x',
                    'ws://[::ffff:8.8.8.8]/x', 'http://127.0.0.1/x', 'ws://127.1/x', 'ws://2130706433/x', 'ws://LOCALHOST./x'):
            with self.assertRaises(ws.Refused, msg=url):
                ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=url, opponent='Beta', mode='accept')
        mixed = lambda host, port, **k: [(socket.AF_INET, 1, 6, '', ('127.0.0.1', port)), (socket.AF_INET, 1, 6, '', ('10.0.0.1', port))]
        with self.assertRaises(ws.Refused):
            ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url='ws://localhost/x', opponent='Beta',
                                     mode='accept', resolve=mixed)
        self.assertEqual(ws.local_endpoint('ws://[::ffff:127.0.0.1]:8000/x')[0], ('127.0.0.1',))

    def test_the_dial_is_checked_again_at_the_boundary(self):
        answers = [[(socket.AF_INET, 1, 6, '', ('127.0.0.1', 8000))], [(socket.AF_INET, 1, 6, '', ('93.184.216.34', 8000))]]
        client = ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url='ws://localhost:8000/x', opponent='Beta',
                                          mode='accept', resolve=lambda *a, **k: answers.pop(0))
        dials = []
        with self.assertRaises(ws.Refused):
            client._run(lambda *a: dials.append(a))
        self.assertEqual(dials, [])
        client.url = 'ws://example.com/x'
        with self.assertRaises(ws.Refused):
            client._run(lambda *a: dials.append(a))
        self.assertEqual(dials, [])

    def test_a_failed_dial_is_a_named_refusal(self):
        client = ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=URL, opponent='Beta', mode='accept')
        def opener(*a):
            raise ConnectionRefusedError('no server')
        try:
            client._run(opener)
            raised = None
        except Exception as error:
            raised = error
        self.assertIsInstance(raised, ws.Refused)
        self.assertEqual(raised.cause, 'connect_failed')

    def test_run_takes_no_connector(self):
        import inspect
        self.assertEqual(list(inspect.signature(ws.WebsocketOwningClient.run).parameters), ['self'])


class RealDialTests(unittest.TestCase):
    """The real dial against loopback servers only."""

    def test_the_real_dial_reaches_a_local_server_on_its_own_socket_with_a_send_timeout(self):
        from websockets.sync.server import serve
        got = []
        def handler(conn):
            got.append(conn.recv(timeout=5))
            conn.send('|challstr|4|abc')
        with serve(handler, '127.0.0.1', 0) as server:
            port = server.socket.getsockname()[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            with mock.patch.dict('os.environ', {'HTTP_PROXY': 'http://127.0.0.1:9', 'ALL_PROXY': 'http://127.0.0.1:9',
                                                'HTTPS_PROXY': 'http://127.0.0.1:9'}):
                conn = ws._open_websocket(('127.0.0.1',), port, '/showdown/websocket')
            sock = conn.socket
            self.assertEqual(sock.getpeername()[0], '127.0.0.1')
            self.assertNotEqual(sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, 16), bytes(16))
            conn.send('hello')
            self.assertEqual(conn.recv(timeout=5), '|challstr|4|abc')
            conn.close()
            server.shutdown()
        self.assertEqual(got, ['hello'])

    def test_a_redirect_is_not_followed(self):
        hits = []
        target = socket.socket()
        target.bind(('127.0.0.1', 0))
        target.listen()
        target.settimeout(.5)
        redirect = socket.socket()
        redirect.bind(('127.0.0.1', 0))
        redirect.listen()
        def serve_redirect():
            conn, _ = redirect.accept()
            conn.recv(4096)
            conn.sendall(f'HTTP/1.1 302 Found\r\nLocation: ws://127.0.0.1:{target.getsockname()[1]}/\r\nContent-Length: 0\r\n\r\n'.encode())
            conn.close()
        threading.Thread(target=serve_redirect, daemon=True).start()
        with self.assertRaises(Exception):
            ws._open_websocket(('127.0.0.1',), redirect.getsockname()[1], '/')
        try:
            target.accept()
            hits.append(1)
        except OSError:
            pass
        self.assertEqual(hits, [])
        target.close()
        redirect.close()

    def test_the_real_dial_falls_through_to_the_next_loopback_address(self):
        from websockets.sync.server import serve
        with serve(lambda conn: conn.recv(timeout=5), '127.0.0.1', 0) as server:
            port = server.socket.getsockname()[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                conn = ws._open_websocket(('::1', '127.0.0.1'), port, '/')
            except OSError as error:
                self.fail(f'the dial did not fall through to the next address: {error!r}')
            self.assertEqual(conn.socket.getpeername()[0], '127.0.0.1')
            conn.close()
            server.shutdown()


    def _real_game(self, chats, tail, stuck=False):
        """A real loopback websocket server: the game starts, request 1; while decide(1) runs the server sends `chats`
        chat frames and `tail`; one second later decide(1) returns (or, stuck, never does)."""
        from websockets.sync.server import serve
        spy = Spy(actor())
        decider = Decider(spy, choices={1: 'switch 2', 2: 'move 1'}, block={1})
        got = []
        def handler(conn):
            for line in LOGIN:
                conn.send(line)
            conn.send(JOIN)
            conn.send(frame(*START))
            conn.send(frame(request(1)))
            decider.started.wait(10)
            for _ in range(chats):
                conn.send(frame('|c|☆Beta|' + 'x' * 200))
            for f in tail:
                conn.send(f)
            time.sleep(1.)
            if not stuck:
                decider.release.set()
            end = time.monotonic() + 4
            while time.monotonic() < end:
                try:
                    got.append(conn.recv(timeout=.5))
                except TimeoutError:
                    if any('/choose' in g and g.endswith('|2') for g in got):
                        conn.send(frame(*WIN))
                except Exception:
                    return
        with serve(handler, '127.0.0.1', 0) as server:
            port = server.socket.getsockname()[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            client = ws.WebsocketOwningClient(spy, username='Alpha', websocket_url=f'ws://127.0.0.1:{port}/showdown/websocket',
                                              opponent='Beta', mode='accept', timer=False, decide=decider,
                                              decision_cap=1.5 if stuck else 30)
            with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
                thread = threading.Thread(target=client.run, daemon=True)
                thread.start()
                thread.join(20)
            decider.release.set()
            server.shutdown()
        return [g for g in got if '/choose' in g], client

    def test_with_the_real_library_a_newer_request_behind_many_frames_kills_the_old_one(self):
        for chats in (16, 40, 200, 400):
            chooses, client = self._real_game(chats, [frame(*TURN(2)), frame(request(2))])
            self.assertEqual(chooses, [choose('move 1', 2)], chats)

    def test_with_the_real_library_a_terminal_behind_many_frames_ends_the_game_with_nothing_sent(self):
        chooses, client = self._real_game(40, [frame(*WIN)])
        self.assertEqual(chooses, [])
        self.assertEqual(client.records[0].status, 'COMPLETE')

    def test_with_the_real_library_a_stuck_decision_sees_a_newer_request_behind_many_frames(self):
        for chats in (40, 400):
            chooses, client = self._real_game(chats, [frame(*TURN(2)), frame(request(2))], stuck=True)
            self.assertEqual(chooses, [], chats)
            self.assertEqual(client.records[0].cause, 'decision_timeout', chats)

    def test_with_the_real_library_a_reader_delay_lets_a_stale_choice_out_and_the_rqid_protects_the_game(self):
        """The fourth review's schedule: the library's reader is held between parsing request 2 and publishing it, so no
        quiet window can see it. The stale choice carries the OLD rqid; the server (as Showdown does, see
        STALE_CHOICE_REPLIES) ignores it and says so; the client counts the reply, resends nothing, and plays on."""
        from websockets.sync.server import serve
        from websockets.sync import messages
        too_late = '|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started'
        parsed, started = threading.Event(), threading.Event()
        original_put = messages.Assembler.put
        def delayed_put(self_, frame_):
            if b'"rqid": 2' in bytes(frame_.data) and not parsed.is_set():
                parsed.set()
                time.sleep(.4)             # descheduled between parsing request 2 and publishing it
            return original_put(self_, frame_)
        def decide(snapshot, rng):
            rqid = json.loads(snapshot.own_request_line[9:])['rqid']
            if rqid == 1:
                started.set()
                parsed.wait(10)
                return 'switch 2'
            return 'move 1'
        got = []
        def handler(conn):
            for line in LOGIN:
                conn.send(line)
            conn.send(JOIN)
            conn.send(frame(*START))
            conn.send(frame(request(1)))
            started.wait(10)
            conn.send(frame(*TURN(2)))
            conn.send(frame(request(2)))
            end = time.monotonic() + 8
            while time.monotonic() < end:
                try:
                    message = conn.recv(timeout=.5)
                except TimeoutError:
                    continue
                except Exception:
                    return
                got.append(message)
                if '/choose' in message and message.endswith('|1'):
                    conn.send(frame(too_late))      # the server ignores a choice with an outdated rqid
                elif '/choose' in message and message.endswith('|2'):
                    conn.send(frame(*WIN))
        with mock.patch.object(messages.Assembler, 'put', delayed_put), serve(handler, '127.0.0.1', 0) as server:
            port = server.socket.getsockname()[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            client = ws.WebsocketOwningClient(Spy(actor()), username='Alpha', websocket_url=f'ws://127.0.0.1:{port}/showdown/websocket',
                                              opponent='Beta', mode='accept', timer=False, decide=decide, decision_cap=30)
            thread = threading.Thread(target=client.run, daemon=True)
            thread.start()
            thread.join(20)
            server.shutdown()
        chooses = [g for g in got if '/choose' in g]
        self.assertEqual(chooses, [choose('switch 2', 1), choose('move 1', 2)])   # the stale one carries its own, old rqid
        r = client.records[0]
        self.assertEqual((r.status, r.counts['stale_choice_replies']), ('COMPLETE', 1))

    def test_an_oversized_message_closes_the_connection_and_the_host_header_is_numeric(self):
        from websockets.sync.server import serve
        hosts = []
        def handler(conn):
            hosts.append(conn.request.headers['Host'])
            conn.send('x' * (ws.MAX_MESSAGE_BYTES + 1))
            time.sleep(.5)
        with serve(handler, '127.0.0.1', 0) as server:
            port = server.socket.getsockname()[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            conn = ws._open_websocket(('127.0.0.1',), port, '/')
            with self.assertRaises(Exception) as caught:
                conn.recv(timeout=5)
            self.assertNotIsInstance(caught.exception, TimeoutError)
            server.shutdown()
        self.assertEqual(hosts, [f'127.0.0.1:{port}'])

class CapturedOrderTests(unittest.TestCase):
    """A real capture (tests/data/websocket_owning_april_frames.json): update, then the request, then its own timer
    notice. Played through the client with the server's pacing (the next frames only after the choice), every choice is
    sent only after the request and its notice were received."""

    def setUp(self):
        doc = json.loads((Path(__file__).with_name('data') / 'websocket_owning_april_frames.json').read_text())
        self.username, self.frames = doc['username'], doc['frames']

    def test_every_actionable_request_follows_its_update_and_precedes_its_notice(self):
        frames = [ws.split_frame(raw)[1] for raw in self.frames]
        last_event, requests = None, 0
        for i, lines in enumerate(frames):
            req = next((line for line in lines if line.startswith('|request|')), None)
            if req is not None and not json.loads(req[9:]).get('wait'):
                requests += 1
                self.assertIsNotNone(last_event, 'a request before any battle update')
                if i + 1 < len(frames):
                    self.assertTrue(frames[i + 1][0].startswith('|inactive|Time left:'), f'frame {i + 1}')
                last_event = None
            elif any(ws.kind(line) not in ws.NOT_EVENTS | ws.ROOM_ONLY and line != '|' for line in lines):
                last_event = lines
        self.assertGreaterEqual(requests, 8)

    def test_played_through_the_client_every_choice_follows_its_request_and_notice(self):
        frames = [ws.split_frame(raw)[1] for raw in self.frames]
        names = sorted({line.split('|')[3] for lines in frames for line in lines
                        if line.startswith('|player|') and len(line.split('|')) > 3 and line.split('|')[3]})
        opponent = next(n for n in names if n != self.username)
        sock, clock, a = Socket(), Clock(), Spy(actor())
        client = ws.WebsocketOwningClient(a, username=self.username, websocket_url=URL, opponent=opponent, mode='accept',
                                          clock=clock, poll=.01, timer=False)
        actionable = [i for i, lines in enumerate(frames) if lines[0].startswith('|request|')
                      and not json.loads(lines[0][9:]).get('wait')]
        script = ['|challstr|4|abc', f'|updateuser| {self.username}|1|1|{{}}', challenges(opponent.lower())]
        answered = 0
        for i, raw in enumerate(self.frames):
            # the server sends what follows a request's notice only after the player's choice
            if answered and i > 0 and frames[i - 1][0].startswith('|inactive|Time left:'):
                script.append(Gate(lambda n=answered: len(sock.chooses()) >= n, raw))
            else:
                script.append(raw)
            if i in actionable and i + 1 < len(frames) and frames[i + 1][0].startswith('|inactive|Time left:'):
                answered += 1
        sock.push(*script)
        thread = threading.Thread(target=lambda: client._run(lambda *x: sock))
        thread.start()
        thread.join(30)
        sock.closed = True
        thread.join(5)
        self.assertFalse(thread.is_alive())
        login = 3
        sent = [(t, consumed - login) for t, consumed in sock.sent if '/choose ' in t]
        self.assertEqual(len(sent), answered)
        self.assertGreaterEqual(answered, 7)
        for _, upto in sent:   # each choice went out right after a request's own notice was received
            last = upto - 1
            self.assertTrue(frames[last][0].startswith('|inactive|Time left:'), last)
            self.assertTrue(frames[last - 1][0].startswith('|request|'), last - 1)
        self.assertEqual(client.records[0].counts['notice_timeouts'], 0)

NOSTART = tuple(l for l in START if not l.startswith('|player|'))


class MutationTests(unittest.TestCase):
    """One test per behaviour-changing survivor of the adversarial mutation pass (ids from its report)."""

    def test_S01_a_request_superseded_before_its_decision_starts_is_never_decided(self):
        d = Driver(decider=dict(choices={1: 'switch 2', 2: 'move 1'}))
        d.run(*opened(d, frame(request(1)), frame(*TURN(2)), frame(request(2)), d.after(1, frame(*WIN))))
        self.assertEqual([c[0] for c in d.decider.calls], [2])
        self.assertEqual(d.socket.chooses(), [choose('move 1', 2)])

    def test_S12_one_decision_per_rqid_when_the_server_answers_late(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after_delay(1, .3, frame(*TURN(2)), frame(request(2))),
                      d.after_delay(2, .3, frame(*WIN))))
        self.assertEqual([c[0] for c in d.decider.calls], [1, 2])
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1), choose('move 1', 2)])

    def test_S14_settling_stops_at_the_deadline(self):
        slow = lambda lines: time.sleep(.2) if any(l.startswith('|-message|') for l in lines) else None
        d = Driver(cap=.5, decider=dict(block={1}), fail_feed=lambda lines: slow(lines) and False)
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), *[frame(f'|-message|m{i}') for i in range(8)]))
        fed = [l for l in d.spy.fed() if l.startswith('|-message|')]
        self.assertLess(len(fed), 8)
        s = d.record().sends[0]
        self.assertEqual(s.kind, 'watchdog_default')
        self.assertLess(s.sent_at - s.received_at, 1.)

    def test_S19_a_request_superseded_before_its_notice_wastes_no_grace(self):
        d = Driver(timer=True)
        d.run(*opened(d, frame(request(1)), frame(*TURN(2)), frame(request(2)), frame(NOTICE), d.after(1, frame(*WIN))))
        s = d.record().sends[0]
        self.assertEqual(s.rqid, 2)
        self.assertLess(s.started_at - s.received_at, .3)

    def test_S23_the_notice_grace_is_not_renewed_by_other_frames(self):
        d = Driver(timer=True)
        chat = [d.later(.15 * (i + 1), frame('|c|☆Beta|hi')) for i in range(6)]
        d.run(*opened(d, frame(request(1)), *chat, d.after(1, frame(*WIN))))
        s = d.record().sends[0]
        self.assertLess(s.started_at - s.received_at, .8)

    def test_D09_D15_a_stuck_decision_is_counted_once_and_not_as_a_refusal(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1))))
        self.assertEqual(d.record().counts['watchdog_defaults_attempted'], 1)
        self.assertNotIn('decision_timeout', d.client.refusals)
        self.assertNotIn('actor_error', d.client.refusals)

    def test_D12_D13_the_stuck_scan_sees_its_room_close_and_ignores_other_rooms(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame('|deinit'))))
        self.assertEqual(d.socket.chooses(), [])
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(request(5), room='battle-gen3randombattle-99'))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])

    def test_E03_a_close_after_a_refused_begin_records_that_the_actor_was_not_open(self):
        d = Driver()
        d.spy._inner.allow_maybe_trapped_switches = True
        d.run(*opened(d, frame(request(1))), EOF)
        self.assertTrue(d.record().close.startswith('not_open'), d.record().close)

    def test_E04_E21_E22_a_close_that_fails_fails_the_game_and_ends_the_client(self):
        for when in ('terminal', 'refusal'):
            d = Driver(games=2)
            original = d.spy._inner.close_game
            def broken():
                original()
                raise RuntimeError('close broke')
            d.spy._inner.close_game = broken
            tail = frame(*WIN) if when == 'terminal' else frame('|error|[Invalid choice] nope')
            d.run(*opened(d, frame(request(1)), d.after(1, tail)), challenges('beta'), JOIN, EOF)
            r = d.records[0]
            self.assertEqual(r.close, 'close_failed', when)
            self.assertIn('close_game: RuntimeError', r.detail or '', when)
            if when == 'terminal':
                self.assertEqual((r.status, r.cause), ('FAILED', 'actor_error'))
            self.assertEqual(len(d.records), 1, when)                 # no further game
            self.assertEqual(d.client.stop_cause[0], 'actor_close_failed', when)

    def test_E04_a_failed_close_receipt_fails_a_completed_game(self):
        d = Driver(games=2)
        original = d.spy._inner.close_game
        d.spy._inner.close_game = lambda: (original(), dict(status='FAILED_CLOSED'))[1]
        room8 = 'battle-gen3randombattle-8'
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))), challenges('beta'),
              frame('|init|battle', room=room8), frame(*START, room=room8), frame(request(1), room=room8), EOF)
        r = d.records[0]
        self.assertEqual((r.status, r.cause, r.close), ('FAILED', 'actor_error', 'FAILED_CLOSED'))
        self.assertEqual(len(d.records), 1)
        self.assertEqual(d.socket.texts().count('|/accept beta'), 1)
        self.assertEqual(d.client.stop_cause[0], 'actor_close_failed')

    def test_E07_F32_the_control_count_restarts_at_each_join_and_game_end(self):
        d = Driver(games=2, timer=True)
        with mock.patch.object(ws, 'MAX_CONTROL_SENDS', 3):
            d.run(*opened(d, frame(request(1)), frame(NOTICE), d.after(1, frame(*WIN))), challenges('beta'),
                  frame('|init|battle', room='battle-gen3randombattle-8'), frame(*START, room='battle-gen3randombattle-8'),
                  frame(request(1), room='battle-gen3randombattle-8'), frame(NOTICE, room='battle-gen3randombattle-8'),
                  d.after(2, frame(*WIN, room='battle-gen3randombattle-8')))
        self.assertEqual([r.status for r in d.records], ['COMPLETE', 'COMPLETE'])

    def test_E09_E16_E20_a_refusal_forfeits_leaves_clears_its_state_and_the_connection_is_closed(self):
        d = Driver()
        d.run(*opened(d, frame(request(None))), EOF)
        self.assertEqual(d.socket.texts()[-2:], [f'{ROOM}|/forfeit', f'{ROOM}|/leave'])
        self.assertEqual(d.client.game['prefix'], [])
        self.assertTrue(d.socket.closed_by_client)

    def test_R07_a_request_for_the_other_seat_in_the_start_frame_is_refused(self):
        d = Driver()
        d.run(*LOGIN, JOIN, frame(*START, request(1, owner='p2')), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('wrong_owner', []))

    def test_R09_a_wait_request_during_the_decision_kills_it_even_when_the_server_then_goes_quiet(self):
        d = Driver(decider=dict(choices={1: 'switch 2'}, sleep=.2))
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame('|', '|move|p2a: Foe|Tackle|p1a: Mon0'),
                                                                        frame(request(2, wait=True))),
                      d.later(.6, EOF)))
        self.assertEqual(d.socket.chooses(), [])

    def test_R17_timer_off_after_the_request_ends_the_notice_wait(self):
        d = Driver(timer=True)
        d.run(*opened(d, frame(request(1)), frame('|inactiveoff|Battle timer is now OFF.'), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual(r.counts['notice_timeouts'], 0)
        self.assertLess(r.sends[0].started_at - r.sends[0].received_at, .3)

    def test_R19_R20_a_timer_turned_on_by_the_opponent_is_waited_for(self):
        for on in ('|inactive|Battle timer is ON: inactive players will automatically lose when time\'s up.', NOTICE):
            d = Driver(timer=False, cap=6, decider=dict(block={1}))
            with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
                d.run(*opened(d, frame(on), frame(*TURN(2)), frame(request(1)), d.later(.1, frame(NOTICE7))))
            s = d.record().sends[0]
            self.assertLess(s.sent_at - s.received_at, 4.5, on)

    def test_F01_a_server_error_after_a_choice_refuses_the_game(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame('|error|[Invalid choice] Can\'t move'))), EOF)
        self.assertEqual(d.record().cause, 'server_error_line')

    def test_F05_nothing_after_a_terminal_in_its_frame_is_scanned(self):
        for extra in (request(1), '|deinit'):
            d = Driver()
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN, extra))))
            r = d.record()
            self.assertEqual((r.status, r.close), ('COMPLETE', 'TERMINAL_UNQUALIFIED'), extra)

    def test_F06_a_win_before_the_players_are_verified_is_not_a_completed_game(self):
        d = Driver()
        d.run(*LOGIN, JOIN, frame('|win|Alpha'), EOF)
        self.assertEqual((d.record().status, d.record().cause), ('REFUSED', 'unverified_room'))

    def test_F08_F09_only_non_events_between_two_requests_do_not_satisfy_the_update_rule(self):
        for between in ('|', '|t:|1797000099', NOTICE):
            d = Driver()
            d.run(*opened(d, frame(request(1)), d.after(1, frame(between), frame(request(2)))), EOF)
            self.assertEqual(d.record().cause, 'request_without_update', between)
            self.assertEqual(d.socket.chooses(), [choose('move 1', 1)], between)

    def test_F10_F22_a_seat_renamed_before_the_start_is_not_this_pairing(self):
        d = Driver()
        d.run(*LOGIN, JOIN, frame(*PLAYERS), frame('|player|p2|Gamma|2|'), frame(*NOSTART), frame(request(1)), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('wrong_players', []))

    def test_F12_identity_is_also_established_at_a_request_before_the_start(self):
        d = Driver()
        d.run(*LOGIN, JOIN, frame(*PLAYERS), frame(request(1)), EOF)
        self.assertEqual(d.record().cause, 'request_without_update')
        self.assertIn(f'{ROOM}|/forfeit', d.socket.texts())

    def test_F14_players_in_separate_frames_never_feed_an_unverified_room(self):
        d = Driver()
        d.run(*LOGIN, JOIN, frame('|player|p1|Alpha|1|'), frame('|player|p2|Gamma|2|'), frame(*NOSTART), EOF)
        self.assertEqual(d.record().cause, 'wrong_players')
        self.assertEqual(d.spy.calls, [])

    def test_F20_F23_room_only_lines_and_departures_never_reach_the_actor(self):
        d = Driver()
        d.run(*opened(d, frame('|c|☆Beta|hi', '|j|☆Gamma'), frame('|player|p2|'), frame(request(1)), d.after(1, frame(*WIN))))
        fed = d.spy.fed()
        self.assertFalse([l for l in fed if ws.kind(l) in ws.ROOM_ONLY], fed)
        self.assertNotIn('|player|p2|', fed)

    def test_F25_frames_for_an_ended_game_are_not_fed(self):
        d = Driver(games=2)
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN), frame('|', '|-message|late'))), EOF)
        self.assertNotIn('|-message|late', d.spy.fed())
        self.assertNotIn('actor_error', d.client.refusals)

    def test_F27_F28_a_room_nobody_accepted_or_without_its_init_is_not_joined(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', JOIN, frame(*START), frame(request(1)), EOF)
        self.assertEqual((d.records, d.socket.chooses()), ([], []))
        d = Driver()
        d.run(*LOGIN, frame(*START), frame(request(1)), EOF)
        self.assertEqual((d.records, d.socket.chooses()), ([], []))

    def test_F36_F37_timer_lines_and_inactivity_losses_are_counted(self):
        d = Driver()
        d.run(*opened(d, frame(NOTICE), frame('|', '|-message|Beta lost due to inactivity.', '|win|Alpha')))
        r = d.record()
        self.assertEqual((r.timer_lines, r.counts['inactivity_messages']), (1, 1))

    def test_F38_a_malformed_global_line_during_a_game_is_counted_and_play_goes_on(self):
        d = Driver()
        d.run(*opened(d, '|updatechallenges|{not json', frame(request(1)), d.after(1, frame(*WIN))))
        self.assertEqual(d.record().status, 'COMPLETE')
        self.assertEqual(d.client.refusals['bad_global'], 1)

    def test_T15_an_accepted_challenge_whose_room_never_opens_times_out(self):
        d = Driver()
        threading.Timer(.3, lambda: d.clock.advance(ws.EXPECT_SECONDS + 1)).start()
        d.run(*LOGIN, Gate(lambda: False, '|never'))
        self.assertEqual(d.client.stop_cause[0], 'challenge_timeout')

    def test_C05_challenge_mode_never_accepts(self):
        d = Driver(mode='challenge')
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}\n' + challenges('beta'), EOF)
        texts = d.socket.texts()
        self.assertNotIn('|/accept beta', texts)
        self.assertIn('|/challenge beta, gen3randombattle', texts)

    def test_C07_C13_C14_own_name_never_rejected_and_nothing_answered_while_expecting(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('alpha', 'beta'), challenges('beta', 'gamma'), EOF)
        texts = d.socket.texts()
        self.assertEqual(texts.count('|/accept beta'), 1)
        self.assertFalse([t for t in texts if '/reject' in t])
        self.assertEqual(d.client.refusals['challenge_ignored'], 1)

    def test_C08_the_opponent_in_another_format_while_expecting_is_ignored_not_rejected(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('beta'),
              '|pm| Beta| Alpha|/challenge gen3ou', EOF)
        self.assertFalse([t for t in d.socket.texts() if '/reject' in t])
        self.assertEqual(d.client.refusals['challenge_ignored'], 0)

    def test_C09_C10_C11_named_once_and_only_as_this_registered_user(self):
        d = Driver(mode='challenge')
        d.run('|challstr|4|abc', '|challstr|4|def', '|updateuser| Alpha|0|1|{}', '|updateuser| Other|1|1|{}', EOF)
        texts = d.socket.texts()
        self.assertEqual(texts.count('|/trn Alpha,0,'), 1)
        self.assertFalse([t for t in texts if '/challenge' in t])

    def test_C12_a_pm_challenge_addressed_to_someone_else_is_not_accepted(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', '|pm| Beta| Gamma|/challenge gen3randombattle', EOF)
        self.assertNotIn('|/accept beta', d.socket.texts())

    def test_C16_refusal_counters_have_fixed_keys(self):
        d = Driver()
        d.client._count('anything else')
        self.assertEqual(dict(d.client.refusals), {'other': 1})

    def test_challstr_mid_game_and_accept_before_named_are_ignored(self):
        d = Driver()
        d.run(challenges('beta'), '|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('beta'), JOIN, frame(*START),
              '|challstr|4|zzz', frame(request(1)), d.after(1, frame(*WIN)))
        texts = d.socket.texts()
        self.assertEqual(texts.count('|/accept beta'), 1)
        self.assertEqual(texts.count('|/trn Alpha,0,'), 1)
        self.assertLess(texts.index('|/trn Alpha,0,'), texts.index('|/accept beta'))


class AdversarialFourTests(unittest.TestCase):
    """The adversarial pass on the sequential design (report adversarial-r4)."""

    def test_after_a_stuck_decision_the_process_can_exit(self):
        import subprocess, sys, textwrap
        here = Path(__file__).resolve().parent
        script = textwrap.dedent(f"""
            import sys, threading
            sys.path[:0] = [{str(here)!r}, {str(here.parent / 'src')!r}]
            import test_websocket_owning as T
            from pokezero import websocket_owning as ws
            ws.CLOSE_WAIT_SECONDS = .1
            d = T.Driver(cap=.3)
            d.client.decide_fn = lambda snapshot, rng: threading.Event().wait()   # never returns
            d.socket.push(*T.opened(d, T.frame(T.request(1))))
            d.client._run(d.opener)
            print('returned', d.records[0].cause)
        """)
        process = subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            out, err = process.communicate()
        self.assertIn('returned decision_timeout', out, err[-2000:])
        self.assertEqual(process.returncode, 0, 'the process did not exit after run() returned')

    def test_a_stuck_decision_with_a_malformed_terminal_buffered_still_ends_the_client(self):
        d = Driver(games=2, cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame('|', '|win'))), challenges('beta'),
                  frame('|init|battle', room='battle-gen3randombattle-8'), EOF)
        # The stuck scan uses the ordinary path's classifier, which refuses a malformed terminal (actor_error): the
        # default is suppressed and the client still ends.
        self.assertEqual([(r.status, r.cause) for r in d.records], [('REFUSED', 'actor_error')])
        self.assertEqual(d.records[0].counts['watchdog_defaults_suppressed'], 1)
        self.assertEqual(d.client.stop_cause[0], 'decision_timeout')
        self.assertEqual(d.socket.chooses(), [])
        self.assertNotIn('|/accept beta', d.socket.texts()[3:])
        self.assertEqual(d.spy.names().count('begin'), 1)

    def test_a_stuck_decision_at_the_choice_cap_still_ends_the_client(self):
        d = Driver(games=2, cap=.3, decider=dict(block={2}))
        with mock.patch.object(ws, 'MAX_GAME_SENDS', 1), mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*TURN(2)), frame(request(2))),
                          d.when(d.decider.started, challenges('beta'))))
        self.assertEqual([r.cause for r in d.records], ['decision_timeout'])
        self.assertIn('default not sent', d.records[0].detail)
        self.assertNotIn('begin', d.spy.names()[1:])

    def test_an_interrupt_during_a_decision_never_closes_the_actor_under_it(self):
        d = Driver(decider=dict(sleep=.6))
        original = ws._daemon_call
        def interrupted(fn, *args):
            future = original(fn, *args)
            class Interrupting:
                first = [True]
                def result(self, timeout=None):
                    if self.first.pop() if self.first else False:
                        time.sleep(.1)
                        raise KeyboardInterrupt()   # once, while the decision still runs
                    return future.result(timeout)
                def done(self):
                    return future.done()
            return Interrupting()
        with mock.patch.object(ws, '_daemon_call', interrupted):
            d.run(*opened(d, frame(request(1))))
        self.assertIsInstance(d.error, KeyboardInterrupt)
        names = d.spy.names()
        self.assertIn('decided', names)
        self.assertIn('close', names)
        self.assertLess(names.index('decided'), names.index('close'))
        self.assertNotEqual(d.record().status, 'ENDING')

    def test_a_decide_that_raises_timeout_error_is_an_actor_error_not_a_stuck_decision(self):
        d = Driver()
        def boom(snapshot, rng):
            raise TimeoutError('inside decide')
        d.client.decide_fn = boom
        d.run(*opened(d, frame(request(1))))
        r = d.record()
        self.assertEqual((r.status, r.cause), ('REFUSED', 'actor_error'))
        self.assertIn('TimeoutError: inside decide', r.detail)
        self.assertEqual(d.socket.chooses(), [])

    def test_a_silent_server_ends_a_running_game(self):
        d = Driver()
        threading.Timer(.4, lambda: d.clock.advance(ws.GAME_SILENCE_SECONDS + 1)).start()
        d.run(*opened(d, frame(request(1)), Gate(lambda: False, '|never')))
        r = d.record()
        self.assertEqual((r.status, r.cause), ('FAILED', 'server_silent'))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])

    def test_a_short_notice_does_not_fail_a_healthy_decision(self):
        d = Driver(timer=True, decider=dict(sleep=.05))
        d.run(*opened(d, frame(request(1)), frame('|inactive|Time left: 4 sec this turn | 4 sec total'), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual((r.status, r.sends[0].kind), ('COMPLETE', 'decision'))

    def test_the_longest_fold_is_recorded(self):
        d = Driver(fail_feed=lambda lines: time.sleep(.3) if '|start' in lines else None)
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        self.assertGreaterEqual(d.record().max_fold_seconds, .3)

    def test_a_game_with_frames_spread_out_is_not_silent(self):
        d = Driver()
        jump = lambda: (d.clock.advance(ws.GAME_SILENCE_SECONDS * .7), True)[1]
        d.run(*opened(d, frame(request(1)), Gate(lambda: len(d.socket.chooses()) >= 1 and jump(), frame(*TURN(2)), frame(request(2))),
                      Gate(lambda: len(d.socket.chooses()) >= 2 and jump(), frame(*WIN))))
        self.assertEqual(d.record().status, 'COMPLETE')

    def test_the_notice_deadline_is_the_reserve_or_half_the_time_left(self):
        self.assertEqual(ws.notice_deadline(100., 12), 107.)
        self.assertEqual(ws.notice_deadline(100., 7), 103.5)
        self.assertEqual(ws.notice_deadline(100., 4), 102.)
        self.assertEqual(ws.notice_deadline(100., 300), 395.)

    def test_a_first_challstr_arriving_mid_game_is_not_answered(self):
        d = Driver()
        d.run('|updateuser| Alpha|1|1|{}', challenges('beta'), JOIN, frame(*START), frame(request(1)),
              d.when(d.decider.started, '|challstr|4|abc'), d.after(1, frame(*WIN)))
        self.assertFalse([t for t in d.socket.texts() if '/trn' in t])

    def test_the_notice_wait_never_runs_past_a_short_deadline(self):
        d = Driver(timer=True, cap=.2, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.later(2, EOF)))
        s = d.record().sends[0]
        self.assertEqual(s.kind, 'watchdog_default')
        self.assertLess(s.sent_at - s.received_at, .35)

    def test_a_second_interrupt_during_the_close_wait_still_finishes_the_record(self):
        d = Driver(decider=dict(sleep=.6))
        original = ws._daemon_call
        def interrupted(fn, *args):
            future = original(fn, *args)
            class Interrupting:
                def result(self, timeout=None):
                    raise KeyboardInterrupt()   # every time, including the close wait
                def done(self):
                    return future.done()
            return Interrupting()
        with mock.patch.object(ws, '_daemon_call', interrupted):
            d.run(*opened(d, frame(request(1))))
        self.assertIsInstance(d.error, KeyboardInterrupt)
        r = d.record()
        self.assertEqual((r.status, r.close), ('FAILED', 'close_interrupted'))
        self.assertNotIn('close', d.spy.names())
        self.assertEqual(len(d.records), 1)   # on_game was called


class FourthReviewTests(unittest.TestCase):
    """The fourth review (REVIEW-2079-r4) and the supervisor's ruling on it."""

    def test_no_decision_is_started_after_the_deadline_a_75_ms_cap_with_a_120_ms_feed(self):
        slow = lambda lines: time.sleep(.12) if any(l.startswith('|request|') for l in lines) else None
        for _ in range(3):
            d = Driver(cap=.075, decider=dict(choices={1: 'switch 2'}), fail_feed=lambda lines: slow(lines) and False)
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
            r = d.record()
            self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
            self.assertEqual(d.decider.calls, [])
            self.assertEqual((r.sends[0].kind, r.counts['expired_before_decision'], r.counts['watchdog_defaults_sent']),
                             ('watchdog_default', 1, 1))

    def test_a_one_second_notice_whose_own_feed_takes_longer_gets_the_default_not_a_decision(self):
        slow = lambda lines: time.sleep(1.03) if any(l.startswith('|inactive|Time left') for l in lines) else None
        d = Driver(timer=True, decider=dict(choices={1: 'switch 2'}), fail_feed=lambda lines: slow(lines) and False)
        d.run(*opened(d, frame(request(1)), frame('|inactive|Time left: 1 sec this turn | 1 sec total'), d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual(d.decider.calls, [])

    def test_a_slow_fold_in_the_post_decision_drain_turns_the_decision_into_the_default(self):
        slow = lambda lines: time.sleep(1.06) if any(l.startswith('|-message|') for l in lines) else None
        d = Driver(timer=True, decider=dict(choices={1: 'switch 2'}), fail_feed=lambda lines: slow(lines) and False)
        d.run(*opened(d, frame(request(1)), frame('|inactive|Time left: 2 sec this turn | 2 sec total'),
                      d.when(d.decider.started, frame('|-message|slow')), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual((r.counts['late_decisions'], r.counts['watchdog_defaults_sent']), (1, 1))

    def test_a_decision_completing_just_after_its_wait_timed_out_goes_through_the_deadline_policy(self):
        d = Driver(decider=dict(choices={1: 'switch 2'}))
        original = ws._daemon_call
        def racing(fn, *args):
            future = original(fn, *args)
            class Racing:
                first = [True]
                def result(self, timeout=None):
                    if self.first and self.first.pop():
                        future.result(5)            # it completes ...
                        time.sleep(.35)             # ... while the wait runs out (cap .3) ...
                        raise TimeoutError()        # ... and the wait reports a timeout
                    return future.result(timeout)
                def done(self): return future.done()
                def exception(self): return future.exception()
            return Racing()
        with mock.patch.object(ws, '_daemon_call', racing):
            d.client.decision_cap = .3
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual((r.status, d.socket.chooses()), ('COMPLETE', [choose('move 1', 1)]))
        self.assertEqual(r.counts['late_decisions'], 1)

    def test_the_stuck_scan_has_the_drains_bound_and_counts_attempted_sent_and_suppressed(self):
        for n, sent in ((ws.MAX_DRAIN_FRAMES, True), (ws.MAX_DRAIN_FRAMES + 1, False)):
            d = Driver(cap=.3, decider=dict(block={1}))
            chatter = [frame('|c|☆Beta|hi') for _ in range(n)]
            with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1), mock.patch.object(ws, 'MAX_DRAIN_SECONDS', 5.):
                d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *chatter)))
            c = d.record().counts
            self.assertEqual(d.socket.chooses(), [choose('move 1', 1)] if sent else [], n)
            self.assertEqual((c['watchdog_defaults_attempted'], c['watchdog_defaults_sent'], c['watchdog_defaults_suppressed']),
                             (1, 1, 0) if sent else (1, 0, 1), n)

    def test_a_forced_switch_watchdog_default_is_a_switch(self):
        d = Driver(cap=.3, decider=dict(block={2}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.after(1, frame('|', '|faint|p1a: Mon0'), frame(request(2, force=True)))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1), choose('switch 2', 2)])
        self.assertEqual(d.record().sends[-1].kind, 'watchdog_default')

    def test_T02_a_failed_watchdog_default_send_records_send_failed(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        def hook(text):
            if '/choose' in text:
                raise ConnectionResetError('reset')
        d.socket.send_hook = hook
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1))))
        self.assertEqual((d.record().status, d.record().cause), ('FAILED', 'send_failed'))

    def test_T12_login_and_challenge_waits_are_clipped_to_their_deadlines_whatever_the_poll(self):
        d = Driver(poll=650)
        with mock.patch.object(ws, 'LOGIN_SECONDS', .3):
            d.run('|challstr|4|abc', Gate(lambda: False, '|never'), limit=10)
        self.assertEqual(d.client.stop_cause[0], 'login_timeout')
        d = Driver(mode='challenge', poll=650)
        with mock.patch.object(ws, 'EXPECT_SECONDS', .3):
            d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', Gate(lambda: False, '|never'), limit=10)
        self.assertEqual(d.client.stop_cause[0], 'challenge_timeout')

    def test_the_silence_bound_holds_whatever_the_poll(self):
        d = Driver(poll=650)
        with mock.patch.object(ws, 'GAME_SILENCE_SECONDS', .5):
            d.run(*opened(d, frame(request(1)), Gate(lambda: False, '|never')), limit=10)
        self.assertEqual(d.record().cause, 'server_silent')

    def test_a_trickle_of_frames_cannot_postpone_the_decision(self):
        slow = lambda lines: time.sleep(.03) if any(l.startswith('|-message|') for l in lines) else None
        d = Driver(fail_feed=lambda lines: slow(lines) and False)
        trickle = [frame(f'|-message|m{i}') for i in range(20)]   # each frame folds in 30 ms: well past the 0.1 s bound
        d.run(*opened(d, frame(request(1)), *trickle, d.after(1, frame(*WIN))))
        r = d.record()
        self.assertLess(r.sends[0].started_at - r.sends[0].received_at, .3)
        self.assertGreaterEqual(r.counts['drain_time_capped'], 1)

    def test_the_requests_first_notice_replaces_the_conservative_cap(self):
        self.assertEqual(ws.DECISION_CAP_SECONDS, 10.)
        d = Driver(timer=True, cap=1., decider=dict(sleep=1.5))
        d.run(*opened(d, frame(request(1)), frame(NOTICE7), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual((r.status, r.sends[0].kind), ('COMPLETE', 'decision'))

    def test_a_notice_first_read_after_the_decision_started_is_counted(self):
        d = Driver(decider=dict(sleep=.3))
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(NOTICE)), d.after(1, frame(*WIN))))
        self.assertEqual(d.record().counts['notices_after_decision_start'], 1)

    def test_a_send_completing_after_the_deadline_is_counted_late(self):
        d = Driver(cap=.3)
        d.socket.send_hook = lambda text: time.sleep(.4) if '/choose' in text else None
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual((r.sends[0].kind, r.counts['late_sends']), ('decision', 1))

    def test_a_stale_choice_reply_is_counted_not_a_rejection_of_the_current_request_and_nothing_is_resent(self):
        too_late = '|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started'
        nothing = "|error|[Invalid choice] There's nothing to choose"
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(too_late), frame(*TURN(2)), frame(request(2))),
                      d.after(2, frame(nothing), frame(*WIN))))
        r = d.record()
        self.assertEqual((r.status, r.counts['stale_choice_replies']), ('COMPLETE', 2))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1), choose('move 1', 2)])
        self.assertFalse([l for l in d.spy.fed() if l.startswith('|error|')])
        d = Driver()   # any other server error still refuses the game
        d.run(*opened(d, frame(request(1)), d.after(1, frame("|error|[Invalid choice] Can't move: Snorlax can't use Body Slam"))), EOF)
        self.assertEqual(d.record().cause, 'server_error_line')

    def test_the_turn_limit_ends_the_game_as_a_tie_exactly_once(self):
        """The frames a local server sends at the turn limit (sim/battle.ts in both pinned checkouts): the warnings as
        bigerror, then the limit message, the bare separator and |tie."""
        warn = "|bigerror|You will auto-tie if the battle doesn't end in 1 turn (on turn 1000)."
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame('|', '|t:|1797000001', '|move|p1a: Mon0|Body Slam|p2a: Foe',
                                                            '|upkeep', warn, '|turn|999'), frame(request(2))),
                      d.after(2, frame('|', '|t:|1797000002', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|upkeep',
                                       '|message|It is turn 1000. You have hit the turn limit!', '|', '|tie'))))
        r = d.record()
        self.assertEqual((r.status, r.terminal, r.winner, r.close), ('COMPLETE', '|tie', None, 'TERMINAL_UNQUALIFIED'))
        self.assertEqual(d.spy.names().count('close'), 1)
        self.assertEqual(len(d.records), 1)
        fed = d.spy.fed()
        self.assertIn('|message|It is turn 1000. You have hit the turn limit!', fed)
        self.assertNotIn(warn, fed)
        self.assertEqual(fed[-1], '|tie')


TOO_LATE = '|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started'
NOTHING = "|error|[Invalid choice] There's nothing to choose"


def racing(late):
    """The decision completes, but its wait reports a timeout `late` seconds later (the deadline has then passed)."""
    original = ws._daemon_call
    def call(fn, *args):
        future = original(fn, *args)
        class Racing:
            first = [True]
            def result(self, timeout=None):
                if self.first and self.first.pop():
                    future.result(5)
                    time.sleep(late)
                    raise TimeoutError()
                return future.result(timeout)
            def done(self): return future.done()
            def exception(self): return future.exception()
        return Racing()
    return mock.patch.object(ws, '_daemon_call', call)


class FinalHeadMutationTests(unittest.TestCase):
    """One test per behaviour-changing survivor of the mutation pass on the fourth-review head (ids from its report)."""

    def test_N03_an_expired_request_folds_the_buffer_before_its_default(self):
        slow = lambda lines: time.sleep(.12) if any(l.startswith('|request|') and '"rqid": 1' in l for l in lines) else None
        for behind in ((frame(*TURN(2)), frame(request(2))), (frame(*WIN),), (frame('|', '|move|p2a: Foe|Tackle|p1a: Mon0'), frame(request(2, wait=True)))):
            d = Driver(cap=.075, fail_feed=lambda lines: slow(lines) and False)
            d.run(*opened(d, frame(request(1)), *behind), d.later(.5, EOF))
            self.assertNotIn(choose('move 1', 1), d.socket.chooses(), behind)

    def test_H13_H37_a_late_decision_folds_the_buffer_before_its_default(self):
        d = Driver(decider=dict(choices={1: 'switch 2', 2: 'move 1'}))
        d.client.decision_cap = .3
        with racing(.35):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(*TURN(2)), frame(request(2))),
                          Gate(lambda: any(t.endswith('|2') for t in d.socket.chooses()), frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 2)])

    def test_H38_a_time_capped_drain_can_send_for_an_old_request_whose_rqid_then_protects_the_game(self):
        slow = lambda lines: time.sleep(.04) if any(l.startswith('|-message|') for l in lines) else None
        d = Driver(decider=dict(choices={1: 'switch 2', 2: 'move 1'}, sleep=.15), fail_feed=lambda lines: slow(lines) and False)
        d.run(*opened(d, frame(request(1)),
                      d.when(d.decider.started, *[frame(f'|-message|m{i}') for i in range(10)], frame(*TURN(2)), frame(request(2))),
                      Gate(lambda: any(t.endswith('|2') for t in d.socket.chooses()), frame(TOO_LATE), frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])   # the old one carries rqid 1
        r = d.record()
        self.assertLess(r.sends[0].sent_at - r.sends[0].ready_at, .25)
        self.assertGreaterEqual(r.counts['drain_time_capped'], 1)
        self.assertEqual((r.status, r.counts['stale_choice_replies']), ('COMPLETE', 1))

    def test_H59_the_stuck_scan_is_bounded_in_time(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        chain = [d.later(.01, frame('|c|☆Beta|tick')) for _ in range(60)]
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .15):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *chain)), limit=10)
        s = d.record().sends[0]
        self.assertEqual(s.kind, 'watchdog_default')
        self.assertLess(s.sent_at - s.received_at, .6)

    def test_R16_timer_off_after_a_long_notice_brings_the_cap_back(self):
        d = Driver(timer=True, cap=.4, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), frame(NOTICE), frame('|inactiveoff|Battle timer is now OFF.')), limit=6)
        s = d.record().sends[0]
        self.assertLess(s.sent_at - s.received_at, .9)

    def test_H47_one_frame_over_the_bound_is_a_flood_at_the_drain_too(self):
        d = Driver(decider=dict(sleep=.2))
        chatter = [frame('|c|☆Beta|hi') for _ in range(ws.MAX_DRAIN_FRAMES + 1)]
        d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *chatter)))
        self.assertEqual((d.record().cause, d.socket.chooses()), ('flood', []))
        d = Driver()
        d.run(*opened(d, frame(request(1)), *[frame('|c|☆Beta|hi') for _ in range(ws.MAX_DRAIN_FRAMES + 1)]))
        self.assertEqual((d.record().cause, d.socket.chooses()), ('flood', []))

    def test_H71_H74_H75_post_start_seat_lines(self):
        for line, refused in (('|player|p3|Mallory|3|', True), ('|player|p1|Beta|2|', True), ('|player|p1|ALPHA|1|', False)):
            d = Driver()
            d.run(*opened(d, frame(request(1)), d.after(1, frame(line), frame(*TURN(2)), frame(request(2))), d.after(2, frame(*WIN))))
            r = d.record()
            if refused:
                self.assertEqual((r.status, r.cause), ('REFUSED', 'identity_changed'), line)
            else:
                self.assertEqual((r.status, r.dropped['player(departure or rejoin)']), ('COMPLETE', 1), line)

    def test_H84_a_stale_reply_sharing_a_frame_with_the_update_keeps_the_update(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(TOO_LATE, NOTHING), frame(TOO_LATE, *TURN(2)), frame(request(2))),
                      d.after(2, frame(NOTHING, *WIN))))
        r = d.record()
        self.assertEqual((r.status, r.counts['stale_choice_replies']), ('COMPLETE', 4))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1), choose('move 1', 2)])

    def test_H94_a_notice_deadline_runs_from_when_the_notice_is_read(self):
        d = Driver(timer=True, cap=5., decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.later(.3, frame('|inactive|Time left: 2 sec this turn | 2 sec total'))), limit=6)
        s = d.record().sends[0]
        self.assertTrue(1.15 < s.sent_at - s.received_at < 1.7, s.sent_at - s.received_at)

    def test_H95_grace_seconds_count_as_time_left(self):
        d = Driver(timer=True, decider=dict(sleep=.1, choices={1: 'switch 2'}))
        d.run(*opened(d, frame(request(1)), frame('|inactive|Time left: 4 sec this turn | 0 sec total | 4 sec grace'),
                      d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1)])

    def test_N34_frames_keep_refreshing_the_silence_bound(self):
        d = Driver()
        step = lambda: (d.clock.advance(ws.GAME_SILENCE_SECONDS * .7), True)[1]
        d.run(*opened(d, frame(request(1)), d.after(1), Gate(step, frame('|c|☆Beta|1')), d.later(.2), Gate(step, frame('|c|☆Beta|2')),
                      d.later(.2, frame(*WIN))))
        self.assertEqual(d.record().status, 'COMPLETE')

    def test_H54_an_interrupt_after_the_decision_completed_propagates_and_nothing_is_sent(self):
        d = Driver(decider=dict(choices={1: 'switch 2'}))
        original = ws._daemon_call
        def call(fn, *args):
            future = original(fn, *args)
            class Interrupting:
                first = [True]
                def result(self, timeout=None):
                    if self.first and self.first.pop():
                        future.result(5)
                        raise KeyboardInterrupt()
                    return future.result(timeout)
                def done(self): return future.done()
                def exception(self): return future.exception()
            return Interrupting()
        with mock.patch.object(ws, '_daemon_call', call):
            d.run(*opened(d, frame(request(1))))
        self.assertIsInstance(d.error, KeyboardInterrupt)
        self.assertEqual(d.socket.chooses(), [])

    def test_H29_a_failed_stuck_default_send_sends_nothing_more_and_is_counted(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        def hook(text):
            if '/choose' in text:
                raise ConnectionResetError('reset')
        d.socket.send_hook = hook
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1))))
        self.assertFalse([t for t in d.socket.texts() if '/leave' in t])
        c = d.record().counts
        self.assertEqual((c['watchdog_defaults_attempted'], c['watchdog_defaults_sent'], c['watchdog_defaults_suppressed']), (1, 0, 1))

    def test_H109_the_connection_is_closed_even_after_an_interrupted_close_wait(self):
        d = Driver(decider=dict(sleep=.6))
        original = ws._daemon_call
        def interrupted(fn, *args):
            future = original(fn, *args)
            class Interrupting:
                def result(self, timeout=None):
                    raise KeyboardInterrupt()
                def done(self): return future.done()
                def exception(self): return future.exception()
            return Interrupting()
        with mock.patch.object(ws, '_daemon_call', interrupted):
            d.run(*opened(d, frame(request(1))))
        self.assertTrue(d.socket.closed_by_client)

    def test_H15_H97_H99_counters_on_every_path(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        c = d.record().counts
        for key in ('late_sends', 'notices_after_decision_start', 'watchdog_defaults_attempted', 'late_decisions'):
            self.assertNotIn(key, c, key)
        slow = lambda lines: time.sleep(.12) if any(l.startswith('|request|') for l in lines) else None
        d = Driver(cap=.075, fail_feed=lambda lines: slow(lines) and False)
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        c = d.record().counts
        self.assertEqual((c['watchdog_defaults_attempted'], c['watchdog_defaults_sent'], c['expired_before_decision']), (1, 1, 1))
        d = Driver(decider=dict(choices={1: 'switch 2'}))
        d.client.decision_cap = .3
        with racing(.35):
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        c = d.record().counts
        self.assertEqual((c['watchdog_defaults_attempted'], c['watchdog_defaults_sent'], c['late_decisions']), (1, 1, 1))

    def test_H66_the_stuck_scan_applies_a_notice_it_finds(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame(NOTICE7))))
        self.assertEqual(d.record().counts['notices_after_decision_start'], 1)

    def test_D16_the_stuck_path_records_its_stop_cause(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1))))
        self.assertIsNotNone(d.client.stop_cause)
        self.assertEqual(d.client.stop_cause[0], 'decision_timeout')




class FinalHeadSecondRunTests(unittest.TestCase):
    """The survivors of the mutation rerun on the final head that change behaviour or a counter the fixes rely on."""

    def stuck(self, *items):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .15):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started), *items), limit=6)
        return d

    def test_H56_H57_a_stuck_scan_at_its_time_bound_sends_the_default_and_stops_reading(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        jump = Gate(lambda: (d.clock.advance(1.), True)[1], frame('|c|☆Beta|one'))   # reading this frame takes a second
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .15):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started), jump, frame('|c|☆Beta|two'), frame(*TURN(2)),
                          frame(request(2))), limit=6)
        r = d.record()
        self.assertEqual([(s.kind, s.rqid) for s in r.sends], [('watchdog_default', 1)])
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])   # carries rqid 1, which the server's own check protects
        self.assertEqual((r.counts['drain_time_capped'], r.counts['watchdog_defaults_attempted'], r.counts['watchdog_defaults_sent']),
                         (1, 1, 1))

    def test_H71_an_empty_departure_on_a_seat_other_than_p1_or_p2_is_an_identity_change(self):
        for line in ('|player|p3|', '|player|p3|Mallory|3|'):
            d = Driver()
            d.run(*opened(d, frame(request(1)), d.after(1, frame(line), frame(*TURN(2)), frame(request(2))), d.after(2, frame(*WIN))))
            self.assertEqual((d.record().status, d.record().cause), ('REFUSED', 'identity_changed'), line)

    def test_H118_H119_drain_time_capped_counts_a_drain_ended_by_its_bound_and_only_that(self):
        d = Driver(decider=dict(sleep=.1, choices={1: 'switch 2'}))
        trickle = [d.later(.01, frame('|c|☆Beta|trickle')) for _ in range(30)]
        d.run(*opened(d, frame(request(1)), *trickle, d.after(1, frame(*WIN))))
        self.assertGreaterEqual(d.record().counts['drain_time_capped'], 1)
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*TURN(2)), frame(request(2))), d.after(2, frame(*WIN))))
        self.assertNotIn('drain_time_capped', d.record().counts)

    def test_H120_H121_a_stuck_scan_ended_by_its_bound_is_counted_and_a_quiet_one_is_not(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        chain = [d.later(.01, frame('|c|☆Beta|trickle')) for _ in range(60)]
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .15):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *chain)), limit=6)
        self.assertGreaterEqual(d.record().counts['drain_time_capped'], 1)
        r = self.stuck().record()
        self.assertEqual(r.sends[0].kind, 'watchdog_default')
        self.assertNotIn('drain_time_capped', r.counts)

    def test_H18_H116_an_expired_default_not_sent_is_counted_suppressed(self):
        slow = lambda rqid: (lambda lines: time.sleep(.12) if any(l.startswith('|request|') and f'"rqid": {rqid}' in l for l in lines) else None)
        d = Driver(cap=.075, decider=dict(choices={1: 'switch 2'}), fail_feed=lambda lines: slow(1)(lines) and False)
        def reset(text):
            if '/choose' in text:
                raise ConnectionResetError('reset')
        d.socket.send_hook = reset
        d.run(*opened(d, frame(request(1))), Gate(lambda: False, '|never'), limit=4)
        r = d.record()
        self.assertEqual(r.cause, 'send_failed')
        self.assertEqual((r.counts['watchdog_defaults_attempted'], r.counts['watchdog_defaults_suppressed']), (1, 1))
        self.assertNotIn('watchdog_defaults_sent', r.counts)
        d = Driver(cap=.075, fail_feed=lambda lines: slow(2)(lines) and False)
        with mock.patch.object(ws, 'MAX_GAME_SENDS', 1):
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*TURN(2)), frame(request(2)))), d.later(.5, EOF))
        r = d.record()
        self.assertEqual(r.cause, 'flood')
        self.assertEqual((r.counts['watchdog_defaults_attempted'], r.counts['watchdog_defaults_suppressed']), (1, 1))
        self.assertNotIn('watchdog_defaults_sent', r.counts)


class FifthReviewTests(unittest.TestCase):
    """The fifth review's reproductions: the stuck-decision scan uses the ordinary path's classifier; no decision starts
    after its deadline even when the snapshot takes the time left; and the turn limit with its zero-turn warning."""

    def stuck_with(self, *frames):
        d = Driver(cap=.3, decider=dict(block={1}))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .15):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, *frames)), limit=6)
        return d

    def assert_suppressed(self, d, cause, where):
        r = d.record()
        self.assertEqual(d.socket.chooses(), [], where)
        self.assertEqual((r.status, r.cause), ('REFUSED', cause), where)
        self.assertEqual((r.counts['watchdog_defaults_attempted'], r.counts['watchdog_defaults_suppressed']), (1, 1), where)
        self.assertNotIn('watchdog_defaults_sent', r.counts, where)
        self.assertEqual(d.client.stop_cause[0], 'decision_timeout', where)
        self.assertNotIn('close', d.spy.names(), where)   # nothing closed under the running decision

    def test_a_seat_replacement_during_a_stuck_decision_refuses_the_game_and_suppresses_the_default(self):
        for line in ('|player|p1|Gamma|1|', '|player|p2|Gamma|1|'):
            self.assert_suppressed(self.stuck_with(frame(line)), 'identity_changed', line)

    def test_a_server_error_during_a_stuck_decision_refuses_the_game_and_suppresses_the_default(self):
        self.assert_suppressed(self.stuck_with(frame('|error|[Invalid choice] bad')), 'server_error_line', 'error')

    def test_a_stale_reply_during_a_stuck_decision_is_counted_and_the_default_still_goes(self):
        d = self.stuck_with(frame(TOO_LATE))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertEqual((r.status, r.cause, r.counts['stale_choice_replies']), ('FAILED', 'decision_timeout', 1))
        self.assertEqual((r.counts['watchdog_defaults_attempted'], r.counts['watchdog_defaults_sent']), (1, 1))

    def test_no_decision_starts_when_the_snapshot_takes_the_time_left(self):
        for cap, delay in ((.075, .12), (.2, .24)):
            d = Driver(cap=cap, decider=dict(choices={1: 'switch 2'}))
            inner = d.spy._inner
            object.__setattr__(d.spy, 'snapshot_boundary', lambda: (time.sleep(delay), inner.snapshot_boundary())[1])
            d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
            r = d.record()
            self.assertEqual(d.decider.calls, [], cap)
            self.assertEqual(d.socket.chooses(), [choose('move 1', 1)], cap)
            self.assertEqual((r.status, r.counts['expired_at_launch'], r.counts['watchdog_defaults_sent']), ('COMPLETE', 1, 1), cap)

    def test_H05_a_late_decision_followed_by_a_longer_notice_still_sends_the_default(self):
        d = Driver(cap=.3, decider=dict(choices={1: 'switch 2'}))
        with racing(.35):
            d.run(*opened(d, frame(request(1)),
                          d.when(d.decider.started, frame('|inactive|Time left: 90 sec this turn | 90 sec total')),
                          d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])   # the deadline policy, not the late model choice
        self.assertEqual((r.counts['late_decisions'], r.counts['notices_after_decision_start']), (1, 1))

    def test_the_turn_limit_with_its_zero_turn_warning_and_turn_1000(self):
        """sim/battle.ts in both pinned checkouts: a warning every turn from 990 ('1 turn' at 999, '0 turns' at 1000),
        then, after turn 1000 is played, the limit message and the tie."""
        warn1 = "|bigerror|You will auto-tie if the battle doesn't end in 1 turn (on turn 1000)."
        warn0 = "|bigerror|You will auto-tie if the battle doesn't end in 0 turns (on turn 1000)."
        body = ('|move|p1a: Mon0|Body Slam|p2a: Foe', '|upkeep')
        d = Driver()
        d.run(*opened(d, frame(request(1)),
                      d.after(1, frame('|', '|t:|1797000001', *body, warn1, '|turn|999'), frame(request(2))),
                      d.after(2, frame('|', '|t:|1797000002', *body, warn0, '|turn|1000'), frame(request(3))),
                      d.after(3, frame('|', '|t:|1797000003', *body, '|message|It is turn 1000. You have hit the turn limit!',
                                       '|', '|tie'))))
        r = d.record()
        self.assertEqual((r.status, r.terminal, r.winner, r.close), ('COMPLETE', '|tie', None, 'TERMINAL_UNQUALIFIED'))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1), choose('move 1', 2), choose('move 1', 3)])
        self.assertEqual(d.spy.names().count('close'), 1)
        self.assertEqual(len(d.records), 1)
        fed = d.spy.fed()
        self.assertIn('|turn|1000', fed)
        self.assertNotIn(warn1, fed)
        self.assertNotIn(warn0, fed)
        self.assertEqual(fed[-1], '|tie')
        self.assertEqual(r.dropped['bigerror'], 2)


TRAPPED = "|error|[Unavailable choice] Can't switch: The active Pok\u00e9mon is trapped"


def trapped_request(rqid):
    """The request the server re-sends after refusing a maybe-trapped switch (server/room-battle.ts: a new rqid; the
    simulator's update sets `"update": true` and trapped, and drops maybeTrapped)."""
    packet = json.loads(request(rqid)[9:])
    packet['active'][0]['trapped'] = True
    packet['update'] = True
    return '|request|' + json.dumps(packet)


class MaybeTrappedTests(unittest.TestCase):
    """Maybe-trapped switches restored as a state of the same machine: a switch the request marks maybe-trapped is
    tentative; nothing is folded until its outcome is known; a refusal (the trapped error, then the re-sent request)
    is answered by the actor's retry on the still-current snapshot; an accepted choice is confirmed before the next
    update is folded."""

    def driver(self, **k):
        return Driver(a=actor(action=4, trapped=True), **k)   # a model that wants to switch

    def test_the_trapped_error_literal_matches_the_pinned_server(self):
        self.assertEqual(TRAPPED, ws.TRAPPED_SWITCH_ERROR)

    def test_with_the_setting_on_the_switch_is_offered_and_the_default_is_never_a_maybe_trapped_switch(self):
        packet = json.loads(request(1, maybe_trapped=True)[9:])
        self.assertIn('switch 2', ws._legal(packet, allow_maybe_trapped=True))
        self.assertNotIn('switch 2', ws._legal(packet))
        self.assertEqual(ws.default_choice(packet), 'move 1')

    def test_an_accepted_maybe_trapped_switch_is_confirmed_before_the_next_update_is_folded(self):
        d = self.driver()
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(*TURN(2)), frame(request(2))),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('switch 2', 2)])
        self.assertEqual([s.kind for s in r.sends], ['tentative_switch', 'decision'])
        self.assertEqual((r.status, r.close, r.counts['tentative_switches'], r.counts['confirmed_choices']),
                         ('COMPLETE', 'TERMINAL_UNQUALIFIED', 1, 2))
        self.assertNotIn('trapped_rejections', r.counts)
        calls = [(c[0], c[1]) for c in d.spy.calls if c[0] in ('confirm', 'feed')]
        turn2 = next(i for i, c in enumerate(calls) if c[0] == 'feed' and '|turn|2' in c[1])
        self.assertEqual(calls[turn2 - 1], ('confirm', 'switch 2'))   # confirmed before the turn's update is folded
        self.assertNotIn('retry', d.spy.names())

    def test_a_refused_maybe_trapped_switch_is_re_decided_on_the_current_snapshot_and_answered_with_a_move(self):
        log = []
        d = Driver(a=actor(log, action=4, trapped=True))
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(trapped_request(2))),
                      d.after(2, frame(*TURN(3)), frame(request(3))), d.after(3, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2), choose('switch 2', 3)])
        self.assertEqual([s.kind for s in r.sends], ['tentative_switch', 'trapped_retry', 'decision'])
        self.assertEqual((r.status, r.close), ('COMPLETE', 'TERMINAL_UNQUALIFIED'))
        self.assertEqual((r.counts['tentative_switches'], r.counts['trapped_rejections'], r.counts['trapped_retries'],
                          r.counts['confirmed_choices']), (1, 1, 1, 2))
        names = d.spy.names()
        fed = [c[1] for c in d.spy.calls if c[0] == 'feed']
        retry_at = names.index('retry')
        first_after = next(c for c in d.spy.calls[retry_at:] if c[0] == 'feed')[1]
        self.assertEqual(list(first_after[:2]), [TRAPPED, trapped_request(2)])   # nothing folded before the retry
        self.assertFalse(any(TRAPPED in lines for lines in fed[:fed.index(first_after)]))
        backend = [lines for call, lines in log if call == 'ingest']
        self.assertTrue(any(trapped_request(2) in lines for lines in backend))
        self.assertFalse(any(TRAPPED in lines for lines in backend))   # the actor filters the refusal it expects

    def test_a_re_sent_request_that_is_not_a_trapped_move_request_is_refused_and_nothing_is_sent_for_it(self):
        for bad in (request(2, wait=True), request(2, force=True), request(2)):
            d = self.driver()
            d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(bad))), EOF)
            self.assertEqual((d.record().cause, d.socket.chooses()), ('trapped_retry_incompatible', [choose('switch 2', 1)]), bad)

    def test_a_battle_event_before_the_re_sent_request_is_refused(self):
        d = self.driver()
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(*TURN(2)))), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('trapped_retry_protocol', [choose('switch 2', 1)]))

    def test_the_end_of_the_game_before_the_re_sent_request_records_the_game_without_folding_the_refusal(self):
        d = self.driver()
        d.run(*opened(d, frame(request(1, maybe_trapped=True)),
                      d.after(1, frame(TRAPPED), frame('|', '|-message|Beta forfeited.', '|win|Alpha'))))
        r = d.record()
        self.assertEqual((r.status, r.winner, r.counts['terminal_during_trapped_retry']), ('COMPLETE', 'Alpha', 1))
        self.assertNotIn('retry', d.spy.names())
        self.assertFalse(any(TRAPPED in c[1] for c in d.spy.calls if c[0] == 'feed'))
        self.assertEqual(d.spy.names().count('close'), 1)

    def test_a_stuck_retry_sends_the_trapped_requests_default_and_ends_the_client(self):
        d = self.driver(cap=.3, retry=lambda snapshot, rng: time.sleep(3))
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(trapped_request(2)))), limit=8)
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual((r.status, r.cause, r.counts['watchdog_defaults_sent']), ('FAILED', 'decision_timeout', 1))
        self.assertEqual(d.client.stop_cause[0], 'decision_timeout')

    def test_no_retry_starts_after_the_refused_requests_deadline_and_its_default_is_sent(self):
        log = []
        d = Driver(a=actor(log, action=4, trapped=True), cap=.3)
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after_delay(1, .5, frame(TRAPPED), frame(trapped_request(2))),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual([x.kind for x in r.sends], ['tentative_switch', 'watchdog_default'])
        self.assertEqual((r.status, r.counts['expired_before_decision'], r.counts['refused_switches_released']), ('COMPLETE', 1, 1))
        self.assertEqual(d.spy.names().count('accept_rejection'), 1)
        self.assertNotIn('retry', d.spy.names())
        self.assertFalse(any(TRAPPED in lines for call, lines in log if call == 'ingest'))   # filtered, as after a retry

    def test_frames_during_the_tentative_decision_are_held_and_the_retry_still_works(self):
        d = self.driver(decider=dict(sleep=.15))
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.when(d.decider.started, frame('|c|☆Beta|hi'), frame(NOTICE)),
                      d.after(1, frame(TRAPPED), frame(trapped_request(2))), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual((r.status, r.counts['trapped_retries']), ('COMPLETE', 1))
        retry_at = d.spy.names().index('retry')
        self.assertFalse(any(NOTICE in c[1] for c in d.spy.calls[:retry_at] if c[0] == 'feed'))   # held until the retry
        self.assertTrue(any(NOTICE in c[1] for c in d.spy.calls[retry_at:] if c[0] == 'feed'))

    def test_a_newer_request_during_the_tentative_decision_sends_nothing_for_it_and_folds_what_was_held(self):
        d = self.driver(decider=dict(sleep=.15))
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.when(d.decider.started, frame(*TURN(2)), frame(request(2))),
                      d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 2)])
        self.assertEqual((r.status, r.counts['superseded']), ('COMPLETE', 1))
        self.assertIn('|turn|2', d.spy.fed())

    def test_lines_held_during_a_maybe_trapped_switch_are_bounded(self):
        d = self.driver()
        with mock.patch.object(ws, 'MAX_HELD_LINES', 5):
            d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, *[frame(NOTICE) for _ in range(6)])), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('flood', [choose('switch 2', 1)]))

    def test_with_the_setting_off_nothing_is_confirmed_held_or_retried(self):
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*TURN(2)), frame(request(2))), d.after(2, frame(*WIN))))
        self.assertFalse({'confirm', 'retry'} & set(d.spy.names()))
        self.assertNotIn('confirmed_choices', d.record().counts)


def request2(rqid, *, maybe_trapped=False, trapped=False):
    """A request whose active has two moves (so a model's `move 2` differs from the default `move 1`)."""
    packet = json.loads(request(rqid, maybe_trapped=maybe_trapped)[9:])
    packet['active'][0]['moves'] = [dict(id='bodyslam', pp=24, maxpp=24), dict(id='earthquake', pp=16, maxpp=16)]
    for mon in packet['side']['pokemon']:
        mon['moves'] = ['bodyslam', 'earthquake']
    if trapped:
        packet['active'][0].pop('maybeTrapped', None)
        packet['active'][0]['trapped'] = True
        packet['update'] = True
    return '|request|' + json.dumps(packet)


def preferring(log=None):
    """A maybe-trapped actor whose model prefers the switch, then `move 2`: its retry is `move 2`, never the default."""
    log = [] if log is None else log
    def select(observation, *, rng):
        legal = observation.legal_action_mask
        return PolicyDecision(next(a for a in (4, 1, 0) if legal[a]), 'fixture')
    return LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: Backend(c, log),
                             policy_factory=lambda c: RawPolicy(c, select, lambda: None), allow_maybe_trapped_switches=True)


class RetryThroughTheDecisionRoutineTests(unittest.TestCase):
    """The request re-sent after a refused maybe-trapped switch goes through THE decision routine: never launched
    after its deadline (also when its preparation crosses it), lateness decided before any frame is folded (no later
    notice revives a late result), and the deadline it inherits can only be shortened. The model's retry is `move 2`;
    the default is `move 1`."""

    def test_a_late_retry_is_not_revived_by_a_generous_first_notice_read_in_the_drain(self):
        done = threading.Event()
        def retry(snapshot, rng):
            d.spy.retry_trapped_switch(snapshot, rng=rng)
            d.clock.advance(.3)            # the result is ready after the deadline
            done.set()
        d = Driver(a=preferring(), cap=.2, retry=retry)
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.when(done, frame(NOTICE)), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual([x.kind for x in r.sends], ['tentative_switch', 'watchdog_default'])
        self.assertEqual((r.counts['late_decisions'], r.counts['trapped_retries'], r.counts['watchdog_defaults_sent']), (1, 1, 1))

    def test_a_notice_in_the_re_sent_requests_frame_cannot_extend_the_inherited_deadline(self):
        def retry(snapshot, rng):
            d.spy.retry_trapped_switch(snapshot, rng=rng)
            d.clock.advance(.3)            # past the refused request's deadline, well inside the notice's 300 s
        d = Driver(a=preferring(), cap=.2, retry=retry)
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)),
                      d.after(1, frame(TRAPPED), frame(request2(2, trapped=True), NOTICE)), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual(r.counts['late_decisions'], 1)

    def test_a_notice_read_while_the_outcome_is_unknown_shortens_the_inherited_deadline_and_is_counted(self):
        seen = []
        def retry(snapshot, rng):
            seen.append(d.client.game['current']['deadline'] - d.clock())
            d.spy.retry_trapped_switch(snapshot, rng=rng)
        d = Driver(a=preferring(), cap=60., retry=retry)
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(NOTICE7)),
                      d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 2', 2)])
        self.assertEqual(r.counts['notices_during_tentative'], 1)
        self.assertLess(seen[0], 7.)       # the 7 s notice, not the 60 s cap
        d = Driver(a=preferring(), cap=60.)
        d.client.retry_fn = retry
        seen.clear()
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.after(2, frame(*WIN))))
        self.assertGreater(seen[0], 50.)   # no notice: the cap, inherited
        self.assertNotIn('notices_during_tentative', d.record().counts)

    def test_no_retry_launches_when_its_preparation_crosses_the_deadline(self):
        log = []
        d = Driver(a=preferring(log), cap=.2)
        prepare = d.client._prepare_retry
        def slow(g, c):
            out = prepare(g, c)
            d.clock.advance(.3)            # preparing the retry's arguments took the time left
            return out
        d.client._prepare_retry = slow
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual((r.status, r.counts['expired_at_launch']), ('COMPLETE', 1))
        self.assertNotIn('retry', d.spy.names())
        self.assertFalse(any(TRAPPED in lines for call, lines in log if call == 'ingest'))

    def test_a_re_sent_request_before_its_refusal_in_one_frame_is_refused_and_nothing_reaches_the_backend(self):
        log = []
        d = Driver(a=preferring(log))
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(request2(2, trapped=True), TRAPPED))), EOF)
        r = d.record()
        self.assertEqual((r.cause, d.socket.chooses()), ('trapped_retry_protocol', [choose('switch 2', 1)]))
        self.assertNotIn('retry', d.spy.names())
        self.assertFalse(any(TRAPPED in lines for call, lines in log if call == 'ingest'))
        self.assertNotIn('trapped_rejections', r.counts)

    def test_M047_a_dropped_chat_line_after_the_tentative_switch_does_not_confirm_it(self):
        d = Driver(a=preferring())
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)),
                      d.after(1, frame('|c|☆Beta|hi'), frame(TRAPPED), frame(request2(2, trapped=True))), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 2', 2)])
        self.assertEqual((r.status, r.counts['trapped_retries'], r.counts['confirmed_choices']), ('COMPLETE', 1, 1))
        confirms = [c[1] for c in d.spy.calls if c[0] == 'confirm']
        self.assertEqual(confirms, ['move 2'])          # the refused switch is never confirmed

    def test_the_retry_rng_is_seeded_by_the_battle_owner_and_refused_rqid(self):
        import hashlib
        import random
        draws = []
        def retry(snapshot, rng):
            draws.append(rng.random())
            d.spy.retry_trapped_switch(snapshot, rng=rng)
        d = Driver(a=preferring(), retry=retry)
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.after(2, frame(*WIN))))
        seed = int.from_bytes(hashlib.sha256(ROOM.encode()).digest()[:4], 'big')
        self.assertEqual(draws, [random.Random(f'{seed}:p1:1:trapped').random()])

    def test_M125_a_notice_read_after_the_retry_started_is_counted_on_the_retry(self):
        started = threading.Event()
        def retry(snapshot, rng):
            started.set()
            d.spy.retry_trapped_switch(snapshot, rng=rng)
            time.sleep(.15)                 # the notice arrives while the retry runs; it is read in the drain
        d = Driver(a=preferring(), retry=retry)
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.when(started, frame(NOTICE7)), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 2', 2)])
        self.assertEqual(r.counts['notices_after_decision_start'], 1)
        self.assertNotIn('notices_during_tentative', r.counts)

    def test_M091_a_notice_in_the_re_sent_requests_frame_is_read_before_the_retry_starts(self):
        d = Driver(a=preferring())
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)),
                      d.after(1, frame(TRAPPED), frame(request2(2, trapped=True), NOTICE7)), d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 2', 2)])
        self.assertNotIn('notices_after_decision_start', r.counts)
        self.assertNotIn('notices_during_tentative', r.counts)

    def test_M161_a_sent_default_leaves_no_zero_suppressed_key(self):
        d = Driver(a=preferring(), cap=.3)
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.after_delay(1, .5, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual((r.counts['watchdog_defaults_attempted'], r.counts['watchdog_defaults_sent']), (1, 1))
        self.assertNotIn('watchdog_defaults_suppressed', r.counts)

    def test_notice_counters_after_the_decision_started_and_while_the_outcome_is_unknown(self):
        d = Driver(a=preferring(), decider=dict(sleep=.15))
        d.run(*opened(d, frame(request2(1, maybe_trapped=True)), d.when(d.decider.started, frame(NOTICE)),
                      d.after(1, frame(NOTICE7)), d.after(1, frame(TRAPPED), frame(request2(2, trapped=True))),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual((r.counts['notices_after_decision_start'], r.counts['notices_during_tentative']), (1, 1))


class TeamFormatTests(unittest.TestCase):
    """A team format (gen3ou, gen3ubers) for local test harnesses: the caller's packed team is sent with /utm before the
    challenge or the accept, and only that format is challenged, accepted and joined; gen3randombattle stays the default."""
    TEAM = 'Snorlax|snorlax||thickfat|bodyslam,rest|Adamant|252,252,4,,,|||||'

    def test_the_constructor_requires_a_team_exactly_for_a_team_format(self):
        build = lambda **kw: ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=URL, opponent='Beta', mode='accept', **kw)
        self.assertEqual((build().format, build().team), ('gen3randombattle', None))
        self.assertEqual(build(battle_format='gen3ou', team=self.TEAM).format, 'gen3ou')
        for kw in (dict(team=self.TEAM), dict(battle_format='gen3ou'), dict(battle_format='gen3ubers', team=''),
                   dict(battle_format='gen3ou', team=self.TEAM + '\n'), dict(battle_format='gen4ou', team=self.TEAM)):
            with self.subTest(**{k: repr(v)[:30] for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    build(**kw)

    def test_the_default_format_path_is_unchanged(self):
        d = Driver(mode='challenge')                                            # no format, no team: as before
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', EOF)
        texts = d.socket.texts()
        self.assertEqual(texts[texts.index('|/challenge beta, gen3randombattle') - 1], '|/utm null')
        d = Driver()
        d.run(*opened(d, frame(request(1)), d.after(1, frame(*WIN))))
        self.assertEqual(('|/utm null' in d.socket.texts(), d.record().status), (True, 'COMPLETE'))

    def test_a_team_format_client_is_local_only_too(self):
        for url in ('ws://example.com/showdown/websocket', 'ws://10.0.0.1:8000/showdown/websocket', 'wss://127.0.0.1/x'):
            with self.subTest(url=url):
                with self.assertRaises(ws.Refused):
                    ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=url, opponent='Beta', mode='accept',
                                             battle_format='gen3ou', team=self.TEAM)

    def test_challenge_mode_sends_the_team_then_challenges_in_the_format(self):
        d = Driver(mode='challenge', battle_format='gen3ou', team=self.TEAM)
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', EOF)
        texts = d.socket.texts()
        self.assertEqual(texts[texts.index('|/challenge beta, gen3ou') - 1], f'|/utm {self.TEAM}')

    def test_accept_mode_accepts_only_the_format_with_the_team(self):
        d = Driver(battle_format='gen3ubers', team=self.TEAM)
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('beta'), EOF)
        self.assertNotIn('|/accept beta', d.socket.texts())                   # gen3randombattle is not this client's format
        d = Driver(battle_format='gen3ubers', team=self.TEAM)
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('beta', fmt='gen3ubers'), EOF)
        texts = d.socket.texts()
        self.assertEqual(texts[texts.index('|/accept beta') - 1], f'|/utm {self.TEAM}')

    def test_a_room_of_another_format_is_refused(self):
        d = Driver(battle_format='gen3ou', team=self.TEAM)
        d.run(*LOGIN[:2], challenges('beta', fmt='gen3ou'), JOIN, EOF)
        self.assertEqual(d.record().cause, 'unsupported_format')


class ForcedSwitchHarnessTests(unittest.TestCase):
    """scripts/websocket_forced_switch.py: its actor (the real LiveProtocolActor, a deterministic policy and a
    protocol-only backend) through the client's own loop: a refused and an accepted maybe-trapped switch."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location('websocket_forced_switch', Path(__file__).resolve().parent.parent / 'scripts' / 'websocket_forced_switch.py')
        cls.H = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.H)

    def harness_actor(self):
        fed, choices = [], []
        return self.H.build_actor(forcing=True, fed=fed, choices=choices), fed, choices

    def test_refused_the_switch_is_retried_with_a_move_and_the_refusal_never_reaches_the_backend(self):
        a, fed, choices = self.harness_actor()
        d = Driver(a=a)
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(TRAPPED), frame(trapped_request(2))),
                      d.after(2, frame(*TURN(3)), frame(request(3))), d.after(3, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2), choose('move 1', 3)])
        self.assertEqual((r.status, r.close, r.counts['tentative_switches'], r.counts['trapped_retries'], r.counts['confirmed_choices']),
                         ('COMPLETE', 'TERMINAL_UNQUALIFIED', 1, 1, 2))
        self.assertFalse(any(TRAPPED in lines for lines in fed))
        self.assertEqual(choices, [4, 0, 0])   # the switch once, then moves (the retry included)

    def test_accepted_the_switch_is_confirmed_and_later_switches_are_not_forced(self):
        a, fed, choices = self.harness_actor()
        d = Driver(a=a)
        d.run(*opened(d, frame(request(1, maybe_trapped=True)), d.after(1, frame(*TURN(2)), frame(request(2))),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', 1), choose('move 1', 2)])
        self.assertEqual((r.status, r.counts['tentative_switches'], r.counts['confirmed_choices']), ('COMPLETE', 1, 2))
        self.assertNotIn('trapped_rejections', r.counts)


class PublishedCountersTests(unittest.TestCase):
    """The watchdog counters a record carries when on_game publishes it are final (attempted = sent + suppressed),
    including when the game ends during the default's own path: a room closed, or the default's send failing."""

    def published(self, d):
        snaps = []
        d.client.on_game = lambda record: (snaps.append(dict(record.counts)), d.records.append(record))
        return snaps

    def check(self, counts, sent, suppressed):
        self.assertEqual(counts.get('watchdog_defaults_attempted'), 1, counts)
        self.assertEqual((counts.get('watchdog_defaults_sent', 0), counts.get('watchdog_defaults_suppressed', 0)),
                         (sent, suppressed), counts)

    def test_a_room_closed_during_a_stuck_decision_publishes_the_suppressed_default(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        snaps = self.published(d)
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started, frame('|deinit'))), limit=6)
        self.assertEqual(d.record().cause, 'room_closed')
        self.check(snaps[0], 0, 1)

    def test_a_failed_default_send_publishes_the_suppressed_default(self):
        def reset(text):
            if '/choose' in text:
                raise ConnectionResetError('reset')
        d = Driver(cap=.3, decider=dict(block={1}))   # the stuck path
        snaps = self.published(d)
        d.socket.send_hook = reset
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started)), limit=6)
        self.assertEqual(d.record().cause, 'send_failed')
        self.check(snaps[0], 0, 1)
        slow = lambda lines: time.sleep(.12) if any(l.startswith('|request|') for l in lines) else None
        d = Driver(cap=.075, fail_feed=lambda lines: slow(lines) and False)   # the expired path
        snaps = self.published(d)
        d.socket.send_hook = reset
        d.run(*opened(d, frame(request(1))), Gate(lambda: False, '|never'), limit=4)
        self.assertEqual(d.record().cause, 'send_failed')
        self.check(snaps[0], 0, 1)

    def test_a_sent_default_publishes_as_sent(self):
        d = Driver(cap=.3, decider=dict(block={1}))
        snaps = self.published(d)
        with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
            d.run(*opened(d, frame(request(1)), d.when(d.decider.started)), limit=6)
        self.check(snaps[0], 1, 0)


class CapturedTrappedFramesTests(unittest.TestCase):
    """The exact frames a local server (April pinned checkout) sent when a maybe-trapped switch was refused (an Arena
    Trap Dugtrio): the request, the refusal, the re-sent request. The same was observed on the December checkout."""

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parent / 'data' / 'websocket_owning_trapped_frames.json'
        cls.data = json.loads(path.read_text())

    def test_the_captured_refusal_is_the_literal_the_client_expects(self):
        self.assertEqual(self.data['error'], ws.TRAPPED_SWITCH_ERROR)
        first, resent = json.loads(self.data['request'][9:]), json.loads(self.data['resent'][9:])
        self.assertIs(first['active'][0].get('maybeTrapped'), True)
        self.assertGreater(resent['rqid'], first['rqid'])
        self.assertIs(resent['update'], True)
        self.assertIs(resent['active'][0].get('trapped'), True)
        self.assertNotIn('maybeTrapped', resent['active'][0])

    def test_the_client_answers_the_captured_refusal_with_a_move_for_the_re_sent_rqid(self):
        first, resent = json.loads(self.data['request'][9:])['rqid'], json.loads(self.data['resent'][9:])['rqid']
        d = Driver(a=actor(action=4, trapped=True))
        d.run(*opened(d, frame(self.data['request']), d.after(1, frame(self.data['error']), frame(self.data['resent'])),
                      d.after(2, frame(*WIN))))
        r = d.record()
        self.assertEqual(d.socket.chooses(), [choose('switch 2', first), choose('move 1', resent)])
        self.assertEqual((r.status, r.counts['trapped_rejections'], r.counts['trapped_retries']), ('COMPLETE', 1, 1))


class SearchArmTests(unittest.TestCase):
    """websocket_owning.search_factory: the ladder-timed search client, with its pin, on a LOCAL search server only."""

    RAW = types.SimpleNamespace(allow_maybe_trapped_switches=False)   # an explicitly disabled raw factory

    def build(self, host='127.0.0.1', port=7300, resolve=None, raw=RAW, **options):
        import sys
        import types
        built = {}
        fake = types.ModuleType('gpu_engine.v5_live_search')
        fake.search_factory = lambda factory, **kw: built.update(factory=factory, **kw) or 'bound'
        kw = dict(rung='DN2W8', telemetry_path='t.jsonl')
        kw.update(options)
        if resolve is not None:
            kw['resolve'] = resolve
        # Swap only this one module (mock.patch.dict would also drop every module first imported inside it, such as
        # pokezero.depthn_live_actor, leaving later tests with a second copy of its classes).
        import gpu_engine
        key, missing = 'gpu_engine.v5_live_search', object()
        saved, saved_attr = sys.modules.get(key, missing), getattr(gpu_engine, 'v5_live_search', missing)
        sys.modules[key] = fake
        try:
            out = ws.search_factory(raw, host=host, port=port, **kw)
        finally:
            if saved is missing:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = saved
            if saved_attr is missing:
                if getattr(gpu_engine, 'v5_live_search', None) is fake:
                    delattr(gpu_engine, 'v5_live_search')
            else:
                gpu_engine.v5_live_search = saved_attr
        return out, built

    def test_the_search_arm_is_the_ladder_timed_client_with_the_pin_on_a_local_server(self):
        out, built = self.build(search_tables='sets-24c80eef', cell=dict(pair_ordinal=0), deadline_seconds=5.)
        client = built['client']
        self.assertEqual((out, built['factory'], built['telemetry_path'], built['cell']), ('bound', self.RAW, 't.jsonl', dict(pair_ordinal=0)))
        self.assertEqual((type(client).__name__, client.host, client.address[1], client.rung), ('Client', '127.0.0.1', 7300, 'DN2W8'))
        self.assertIs(client.ladder_timer, True)
        self.assertEqual(client.deadline, 5.)
        self.assertEqual(client.tables()['search_tables']['name'], 'sets-24c80eef')

    def test_without_a_pin_no_search_tables_field_is_sent(self):
        _, built = self.build()
        self.assertEqual(built['client'].tables(), {})

    def test_localhost_is_resolved_once_and_dialled_at_its_ipv4_loopback_address(self):
        calls = []

        def resolve(host, port, **kw):
            calls.append(host)
            return [(socket.AF_INET6, socket.SOCK_STREAM, 0, '', ('::1', port, 0, 0)),
                    (socket.AF_INET, socket.SOCK_STREAM, 0, '', ('127.0.0.1', port))]
        _, built = self.build(host='localhost', resolve=resolve)
        self.assertEqual((calls, built['client'].host), (['localhost'], '127.0.0.1'))

    def test_only_a_loopback_search_server_is_reached(self):
        def mixed(host, port, **kw):
            return [(socket.AF_INET, socket.SOCK_STREAM, 0, '', ('127.0.0.1', port)),
                    (socket.AF_INET, socket.SOCK_STREAM, 0, '', ('192.0.2.1', port))]

        def never(*a, **kw):
            raise AssertionError('a non-local name must not be resolved')
        cases = [dict(host='10.1.2.3'), dict(host='0.0.0.0'), dict(host='::ffff:10.0.0.1'), dict(host='example.com', resolve=never),
                 dict(host='LOCALHOST.', resolve=never), dict(host=''), dict(host=None), dict(host='localhost', resolve=mixed),
                 dict(port=0), dict(port=70000), dict(port=True), dict(port='7300')]
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ws.Refused) as refused:
                    self.build(**case)
                self.assertEqual(refused.exception.cause, 'not_local')

    def test_a_raw_factory_with_maybe_trapped_switches_enabled_is_refused_before_anything_is_built(self):
        import tempfile
        import types
        with tempfile.TemporaryDirectory() as tmp:
            for flag in (True, 1, 'yes', None):
                with self.subTest(flag=flag):
                    path = Path(tmp) / f'telemetry-{flag}.jsonl'
                    resolved = []
                    with self.assertRaises(ws.Refused) as refused:
                        self.build(raw=types.SimpleNamespace(allow_maybe_trapped_switches=flag), telemetry_path=str(path),
                                   resolve=lambda *a, **k: resolved.append(a) or [])
                    self.assertEqual(refused.exception.cause, 'maybe_trapped_search')
                    self.assertFalse(path.exists())
                    self.assertEqual(resolved, [])
            off = types.SimpleNamespace(allow_maybe_trapped_switches=False)
            out, built = self.build(raw=off)
            self.assertEqual((out, built['factory']), ('bound', off))

    def refused_without_side_effects(self, raw):
        """search_factory(raw) is refused as maybe_trapped_search with no host check, no client or backend built, no file."""
        import tempfile
        from pokezero import depthn_live_actor
        resolved, clients, backends = [], [], []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(depthn_live_actor.Client, 'for_ladder', side_effect=lambda *a, **k: clients.append(a)), \
                mock.patch.object(ws, '_local_numerics', side_effect=lambda *a, **k: resolved.append(a)):
            path = Path(tmp) / 't.jsonl'
            with self.assertRaises(ws.Refused) as refused:
                ws.search_factory(raw, host='localhost', port=7300, rung='DN2W8', telemetry_path=str(path),
                                  resolve=lambda *a, **k: resolved.append(a) or [])
            self.assertEqual(refused.exception.cause, 'maybe_trapped_search')
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual((resolved, clients, backends), ([], [], []))

    def test_a_raw_factory_without_the_flag_is_refused_before_any_side_effect(self):
        self.refused_without_side_effects(types.SimpleNamespace())
        self.refused_without_side_effects(object())

    def test_the_flag_is_checked_by_identity_not_equality(self):
        """The reviewer's mutation (`is not False` replaced by `!= False`) would let an object equal to False through."""
        class EqualsFalse:
            def __eq__(self, other):
                return other is False or other == 0
            __hash__ = object.__hash__
        flag = EqualsFalse()
        self.assertTrue(flag == False)   # noqa: E712 (the point of the test)
        self.refused_without_side_effects(types.SimpleNamespace(allow_maybe_trapped_switches=flag))
        for value in (0, '', 0.0):
            with self.subTest(value=value):
                self.refused_without_side_effects(types.SimpleNamespace(allow_maybe_trapped_switches=value))

    def test_the_ladder_timer_cannot_be_turned_off(self):
        with self.assertRaises(ValueError):
            self.build(ladder_timer=False)


if __name__ == '__main__':
    unittest.main()
