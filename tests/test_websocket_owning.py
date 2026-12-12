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

    def __init__(self):
        self.script, self.sent, self.dials = deque(), [], []
        self.cond = threading.Condition()
        self.consumed = 0
        self.send_hook = None
        self.closed = False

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
                    if timeout is None or timeout > 0:
                        raise EOFError()   # nothing more will come: the end of the stream
                    raise TimeoutError()   # a drain (timeout 0) just finds nothing buffered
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
        pass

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

    def __init__(self, *, mode='accept', games=1, a=None, timer=False, decider=None, cap=2.0, fail_feed=None, **options):
        self.socket, self.clock, self.records = Socket(), Clock(), []
        self.spy = Spy(actor() if a is None else a, fail_feed=fail_feed)
        self.decider = Decider(self.spy, **(decider or {}))
        self.client = ws.WebsocketOwningClient(self.spy, username='Alpha', websocket_url=URL, opponent='Beta', mode=mode,
                                               games=games, timer=timer, on_game=self.records.append, clock=self.clock,
                                               decide=self.decider, decision_cap=cap, poll=.01, **options)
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
        self.assertLess(r.sends[0].send_seconds if hasattr(r.sends[0], 'send_seconds') else
                        r.sends[0].sent_at - r.sends[0].received_at, 3.)   # 7 s notice, 5 s reserve

    def test_a_notice_never_extends_and_timer_off_never_extends_the_deadline(self):
        for later in (NOTICE, '|inactiveoff|Battle timer is now OFF.'):
            d = Driver(timer=True, cap=60, decider=dict(block={1}))
            with mock.patch.object(ws, 'CLOSE_WAIT_SECONDS', .1):
                d.run(*opened(d, frame(request(1)), frame(NOTICE7), frame(later)))
            s = d.record().sends[0]
            self.assertLess(s.sent_at - s.received_at, 3., later)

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
        self.assertLess(s.sent_at - s.received_at, 3.)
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

    def test_an_actor_with_maybe_trapped_switches_is_refused_at_construction_and_at_each_game(self):
        with self.assertRaisesRegex(ValueError, 'maybe-trapped'):
            ws.WebsocketOwningClient(actor(trapped=True), username='Alpha', websocket_url=URL, opponent='Beta', mode='accept')
        d = Driver()
        d.spy._inner.allow_maybe_trapped_switches = True
        d.run(*opened(d, frame(request(1))), EOF)
        self.assertEqual((d.record().cause, d.socket.chooses()), ('actor_error', []))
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

    def test_another_format_is_rejected_and_an_unsupported_room_ends_recorded(self):
        d = Driver()
        d.run('|challstr|4|abc', '|updateuser| Alpha|1|1|{}', challenges('beta', fmt='gen3ou'), EOF)
        self.assertIn('|/reject beta', d.socket.texts())
        d = Driver()
        d.run(*LOGIN, frame('|init|battle', room='battle-gen3ou-9'), EOF)
        r = d.record()
        self.assertEqual((r.status, r.cause), ('REFUSED', 'unsupported_format'))
        self.assertTrue(d.client.finished)

    def test_departures_and_rejoins_are_dropped_a_named_replacement_is_folded(self):
        d = Driver()
        d.run(*opened(d, frame('|player|p2|'), frame('|player|p2|Beta|2|'), frame('|player|p2|Mallory|3|'),
                      frame(request(1)), d.after(1, frame(*WIN))))
        r = d.record()
        self.assertEqual(r.dropped['player(departure or rejoin)'], 2)
        self.assertIn('|player|p2|Mallory|3|', d.spy.fed())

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

    def test_a_drain_is_bounded_and_the_choice_still_goes_out(self):
        d = Driver()
        chatter = [frame('|c|☆Beta|hi') for _ in range(3 * ws.MAX_DRAIN_FRAMES)]
        d.run(*opened(d, frame(request(1)), *chatter, d.after(1, frame(*WIN))))
        self.assertEqual(d.socket.chooses(), [choose('move 1', 1)])
        self.assertGreaterEqual(d.record().counts['drain_capped'], 1)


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
        with self.assertRaises(ws.Refused) as caught:
            client._run(opener)
        self.assertEqual(caught.exception.cause, 'connect_failed')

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
            conn = ws._open_websocket(('::1', '127.0.0.1'), port, '/')
            self.assertEqual(conn.socket.getpeername()[0], '127.0.0.1')
            conn.close()
            server.shutdown()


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


if __name__ == '__main__':
    unittest.main()
