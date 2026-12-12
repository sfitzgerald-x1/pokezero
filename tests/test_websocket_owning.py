"""The owning actor over a Showdown websocket (pokezero.websocket_owning), driven through the CLIENT loop with a fake
socket and a controllable clock; a real LiveProtocolActor with fixture providers, and a real captured frame sequence.
Every test asserts on what was sent. No model, simulator or network."""
import asyncio
import json
from pathlib import Path
import threading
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


def frame(*lines, room=ROOM):
    return '>' + room + '\n' + '\n'.join(lines)


PLAYERS = ('|player|p1|Alpha|1|', '|player|p2|Beta|2|')
START = ('|', '|t:|1797000000', *PLAYERS, '|teamsize|p1|6', '|teamsize|p2|6', '|gametype|singles', '|gen|3',
         '|tier|[Gen 3] Random Battle', '|start', '|switch|p1a: Mon0|Snorlax, L80|120/240',
         '|switch|p2a: Foe|Tauros, L80|100/100', '|turn|1')
TURN = lambda n: ('|', f'|t:|17970000{n:02d}', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|-damage|p2a: Foe|80/100', '|upkeep', f'|turn|{n}')
LOGIN = ['|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
         '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}']
JOIN = frame('|init|battle', '|title|Alpha vs. Beta', '|j|☆Alpha')


class Clock:
    def __init__(self): self.now = 1000.
    def __call__(self): return self.now


class Socket:
    """A fake server socket: frames are pushed by the test; sends are recorded (or blocked or failed on demand)."""

    def __init__(self):
        self.inbox, self.sent, self.dials = asyncio.Queue(), [], []
        self.block_send = self.fail_send = None

    def push(self, *frames):
        for f in frames:
            self.inbox.put_nowait(f)

    async def send(self, text):
        if self.block_send and self.block_send(text):
            await asyncio.sleep(3600)
        if self.fail_send and self.fail_send(text):
            raise ConnectionResetError('send failed')
        self.sent.append(text)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.inbox.get()
        if item is EOF:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self):
        pass

    def chooses(self):
        return [s for s in self.sent if '/choose ' in s]


class Driver:
    """A client running its real loop against a fake socket, with a controllable clock and a gated inference."""

    def __init__(self, *, mode='accept', games=1, a=None, timer=False, gate=None, decide=None, **options):
        self.socket, self.clock, self.records = Socket(), Clock(), []
        self.a = actor() if a is None else a
        self.gate = gate
        def gated(snapshot, rng):
            if self.gate is not None:
                self.gate.wait(10)
            self.a.decide(snapshot, rng=rng)
            return self.a.choice(snapshot)
        self.client = ws.WebsocketOwningClient(self.a, username='Alpha', websocket_url=URL, opponent='Beta', mode=mode,
                                               games=games, timer=timer, on_game=self.records.append, clock=self.clock,
                                               decide=decide or gated, poll=.005, **options)

    async def opener(self, numerics, port, path):
        self.socket.dials.append((numerics, port, path))
        return self.socket

    async def start(self):
        self.task = asyncio.ensure_future(self.client._run(self.opener))
        await self.settle()

    async def settle(self, rounds=30):
        for _ in range(rounds):
            await asyncio.sleep(.003)

    async def push(self, *frames):
        self.socket.push(*frames)
        await self.settle()

    async def advance(self, seconds):
        self.clock.now += seconds
        await self.settle()

    async def stop(self):
        self.socket.push(EOF)
        if self.gate is not None:
            self.gate.set()   # a blocked inference returns, so the client can close its actor before it returns
        try:
            await asyncio.wait_for(self.task, 10)
        except asyncio.TimeoutError:
            self.task.cancel()


def run(coro):
    return asyncio.run(coro)


async def opened(d, *extra):
    """Logged in, accepted Beta's challenge, joined, the battle started."""
    await d.start()
    await d.push(*LOGIN, JOIN, frame(*START), *extra)


class HappyPathTests(unittest.TestCase):
    def test_one_game_accept_mode(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.push(frame(*TURN(2)), frame(request(2)))
            await d.push(frame('|', '|win|Alpha'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.sent, ['|/trn Alpha,0,', '|/utm null', '|/accept beta', f'{ROOM}|/choose move 1|1',
                                         f'{ROOM}|/choose move 1|2', f'{ROOM}|/leave'])
        self.assertEqual([(r.status, r.winner) for r in d.records], [('COMPLETE', 'Alpha')])
        self.assertEqual(d.a.status, 'CLOSED')
        self.assertEqual([s.kind for s in d.records[0].sends], ['decision', 'decision'])

    def test_with_the_timer_on_the_choice_waits_for_the_requests_own_notice(self):
        async def main():
            d = Driver(timer=True)
            await opened(d, frame("|inactive|Battle timer is ON: inactive players will automatically lose when time's up."))
            await d.push(frame(request(1)))
            early = list(d.socket.chooses())
            await d.push(frame(NOTICE))
            await d.stop()
            return d, early
        d, early = run(main())
        self.assertEqual(early, [])
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertIn(f'{ROOM}|/timer on', d.socket.sent)
        self.assertEqual(d.records[0].counts['notice_timeouts'], 0)

    def test_a_timer_turned_on_just_after_the_first_request_still_gives_it_its_notice(self):
        # Observed locally: the server can start the battle before this client's /timer on takes effect, so the first
        # request arrives before 'Battle timer is ON' and its notice follows. The choice waits for that notice.
        async def main():
            d = Driver(timer=True)
            await opened(d, frame(request(1)))
            early = list(d.socket.chooses())
            await d.push(frame("|inactive|Battle timer is ON: inactive players will automatically lose when time's up."),
                         frame(NOTICE))
            await d.stop()
            return d, early
        d, early = run(main())
        self.assertEqual((early, d.socket.chooses()), ([], [f'{ROOM}|/choose move 1|1']))
        self.assertEqual(d.records[0].counts['notice_timeouts'], 0)

    def test_a_missing_notice_is_waited_for_briefly_then_counted(self):
        async def main():
            d = Driver(timer=True)
            await opened(d, frame('|inactive|Battle timer is ON'))
            await d.push(frame(request(1)))
            await d.advance(ws.NOTICE_GRACE_SECONDS + .01)
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual(d.records[0].counts['notice_timeouts'], 1)

    def test_timer_off_after_on_does_not_wait_for_a_notice(self):
        async def main():
            d = Driver(timer=True)
            await opened(d, frame('|inactive|Battle timer is ON'), frame('|inactiveoff|Battle timer is now OFF.'))
            await d.push(frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual(d.records[0].counts['notice_timeouts'], 0)

    def test_wait_requests_are_never_answered_and_forced_switches_are(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1, wait=True)))
            await d.push(frame('|', '|faint|p1a: Mon0', '|upkeep'), frame(request(2, force=True)))
            await d.stop()
            return d
        self.assertEqual(run(main()).socket.chooses(), [f'{ROOM}|/choose switch 2|2'])


class WatchdogTests(unittest.TestCase):
    """The six sequences of the second review, plus the late decision and the late notice."""

    def _blocked(self):
        return Driver(gate=threading.Event(), decision_cap=10.)

    def test_a_newer_request_during_a_blocked_inference_supersedes_it(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(3)))
            await d.push(frame(*TURN(2)), frame(request(4)))
            await d.advance(11)                     # past both deadlines: the default goes out for 4 only
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|4'])
        self.assertEqual([s.kind for s in d.records[0].sends], ['watchdog_default'])

    def test_a_newer_wait_request_clears_the_current_one(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(3)))
            await d.push(frame(*TURN(2)), frame(request(4, wait=True)))
            await d.advance(11)
            await d.stop()
            return d
        self.assertEqual(run(main()).socket.chooses(), [])

    def test_a_terminal_during_a_blocked_inference_ends_the_game_without_a_default(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(3)))
            await d.push(frame('|', '|-message|Beta forfeited.', '|win|Alpha'))
            await d.advance(11)
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [])
        self.assertEqual((d.records[0].status, d.records[0].winner), ('COMPLETE', 'Alpha'))
        self.assertEqual(d.socket.sent[-1], f'{ROOM}|/leave')

    def test_after_a_default_a_stale_request_is_refused_before_anything_is_sent(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(3)))
            await d.advance(11)                     # default for 3
            await d.push(frame(*TURN(2)), frame(request(2)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|3'])
        self.assertEqual(d.records[0].cause, 'rqid_not_newer')

    def test_after_a_default_a_request_without_its_update_is_refused(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(3)))
            await d.advance(11)
            await d.push(frame(request(4)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|3'])
        self.assertEqual(d.records[0].cause, 'request_without_update')

    def test_a_held_actionable_request_followed_by_a_wait_gets_no_default(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(3)))
            await d.advance(11)                     # default for 3
            await d.push(frame(*TURN(2)), frame(request(4)), frame(*TURN(3)), frame(request(5, wait=True)))
            await d.advance(11)
            await d.stop()
            return d
        self.assertEqual(run(main()).socket.chooses(), [f'{ROOM}|/choose move 1|3'])

    def test_an_inference_finishing_after_its_deadline_sends_the_default_not_the_late_decision(self):
        async def main():
            d = Driver(gate=threading.Event(), decision_cap=10., a=actor(action=4))   # the model would switch
            await opened(d, frame(request(1)))
            d.clock.now += 11                       # past the deadline, then the inference returns
            d.gate.set()
            await d.settle()
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])   # the default (first usable move)
        self.assertEqual([s.kind for s in d.records[0].sends], ['watchdog_default'])

    def test_a_late_notice_shortens_the_same_deadline(self):
        async def main():
            d = Driver(gate=threading.Event(), decision_cap=60.)
            await opened(d, frame(request(1)))      # timer off: the cap applies
            await d.push(frame('|inactive|Time left: 15 sec this turn | 15 sec total'))
            await d.advance(10.5)                   # 15 - 5 s reserve
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual(d.records[0].sends[0].kind, 'watchdog_default')

    def test_a_sustained_frame_stream_does_not_starve_the_deadline(self):
        async def main():
            d = self._blocked()
            await opened(d, frame(request(1)))
            for _ in range(5):
                d.socket.push(*[frame('|inactive|tick')] * 10)
                d.clock.now += 2.5
                await d.settle(3)
            await d.settle()
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])


class OrderingTests(unittest.TestCase):
    def test_a_queued_update_and_request_supersede_a_finished_inference(self):
        async def main():
            d = Driver(gate=threading.Event())
            await opened(d, frame(request(1)))
            await d.push(frame(*TURN(2)), frame(request(2)))   # both received before the inference returns
            d.gate.set()
            await d.settle()
            await d.stop()
            return d
        d = run(main())
        self.assertNotIn(f'{ROOM}|/choose move 1|1', d.socket.chooses())
        self.assertIn(f'{ROOM}|/choose move 1|2', d.socket.chooses())

    def test_a_request_without_a_new_update_is_refused_not_answered_reused_update(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.push(frame(request(2)), frame(*TURN(2)))    # request first: no reuse of the turn-1 update
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual(d.records[0].cause, 'request_without_update')
        self.assertEqual(d.socket.sent[-2:], [f'{ROOM}|/forfeit', f'{ROOM}|/leave'])

    def test_a_request_before_a_split_update_is_refused(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.push(frame(request(2)), frame('|', '|move|p1a: Mon0|Body Slam|p2a: Foe'), frame('|upkeep', '|turn|2'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.socket.chooses(), d.records[0].cause), ([f'{ROOM}|/choose move 1|1'], 'request_without_update'))

    def test_duplicate_older_and_missing_rqids_are_refused_never_answered(self):
        for second, cause in ((request(1), 'rqid_not_newer'), (request(0), 'rqid_not_newer'), (request(None), 'rqid_missing')):
            async def main():
                d = Driver()
                await opened(d, frame(request(1)))
                await d.push(frame(*TURN(2)), frame(second))
                await d.stop()
                return d
            d = run(main())
            with self.subTest(cause=cause, second=second[-30:]):
                self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])
                self.assertEqual(d.records[0].cause, cause)

    def test_team_preview_is_refused(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1, preview=True)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.socket.chooses(), d.records[0].cause), ([], 'unsupported_request'))


class RoomAndChallengeTests(unittest.TestCase):
    def test_a_room_with_the_wrong_players_is_left_without_a_choice(self):
        async def main():
            d = Driver()
            await d.start()
            start = tuple(line.replace('Beta', 'Gamma') for line in START)
            await d.push(*LOGIN, JOIN, frame(*start), frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [])
        self.assertEqual(d.records[0].cause, 'wrong_players')
        self.assertIn(f'{ROOM}|/leave', d.socket.sent)
        self.assertNotIn(f'{ROOM}|/forfeit', d.socket.sent)

    def test_frames_for_unknown_rooms_are_ignored_never_forfeited(self):
        async def main():
            d = Driver()
            await opened(d, frame('|deinit', room='battle-gen3randombattle-99'))
            await d.stop()
            return d
        d = run(main())
        self.assertFalse(any('battle-gen3randombattle-99' in s for s in d.socket.sent))
        self.assertEqual(d.client.refusals['unknown_room_frames'], 1)

    def test_too_many_unknown_room_frames_close_the_connection(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push(*LOGIN, *[frame('|init|battle', room=f'battle-gen3randombattle-{i}') for i in range(1000, 3100)])
            await d.settle()
            return d
        d = run(main())
        self.assertEqual(d.client.stop_cause[0], 'flood')
        self.assertFalse(any('/forfeit' in s or '/leave' in s for s in d.socket.sent))
        self.assertLessEqual(len(d.client.refusals), 4)   # counters, not per-room entries

    def test_two_challenges_one_battle(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
                         '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle","gamma":"gen3randombattle"},"challengeTo":null}')
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.sent.count('|/accept beta'), 1)
        self.assertIn('|/reject gamma', d.socket.sent)

    def test_another_format_is_rejected_and_an_unsupported_room_ends_recorded(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
                         '|updatechallenges|{"challengesFrom":{"beta":"gen9randombattle"},"challengeTo":null}')
            other = list(d.socket.sent)
            await d.push('|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}',
                         frame('|init|battle', room='battle-gen9randombattle-3'))
            await d.stop()
            return d, other
        d, other = run(main())
        self.assertIn('|/reject beta', other)
        self.assertEqual([(r.status, r.cause) for r in d.records], [('REFUSED', 'unsupported_format')])

    def test_departures_and_rejoins_are_dropped_a_named_replacement_is_not(self):
        async def main():
            log = []
            d = Driver(a=actor(log))
            await opened(d, frame(request(1)))
            await d.push(frame('|player|p2|'), frame('|player|p2|Beta|2|'), frame('|player|p2|Mallory|3|'))
            await d.stop()
            return d, log
        d, log = run(main())
        self.assertEqual(d.records[0].dropped['player(departure or rejoin)'], 2)
        self.assertTrue(any('|player|p2|Mallory|3|' in e[1] for e in log if e[0] == 'ingest'))

    def test_dropped_lines_use_fixed_keys_and_count_toward_the_line_budget(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            with mock.patch.object(ws, 'MAX_GAME_LINES', 2000):
                await d.push(*[frame(f'garbage-{i}') for i in range(2100)])
            await d.stop()
            return d
        d = run(main())
        self.assertLessEqual(set(d.records[0].dropped), ws.DROPPED_KEYS)
        self.assertEqual(d.records[0].cause, 'flood')


class FailureTests(unittest.TestCase):
    def test_a_reader_exception_fails_the_game_and_closes_the_actor(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            d.socket.push(ConnectionResetError('reset'))
            await asyncio.wait_for(d.task, 5)
            return d
        d = run(main())
        self.assertEqual([(r.status, r.cause) for r in d.records], [('FAILED', 'reader_error')])
        self.assertEqual(d.a.status, 'CLOSED')

    def test_a_clean_end_of_stream_fails_the_game(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual([(r.status, r.cause) for r in d.records], [('FAILED', 'disconnect')])
        self.assertEqual(d.a.status, 'CLOSED')

    def test_a_blocked_send_fails_the_game(self):
        async def main():
            d = Driver()
            d.socket.block_send = lambda text: '/choose' in text
            with mock.patch.object(ws, 'SEND_TIMEOUT_SECONDS', .05):
                await opened(d, frame(request(1)))
                await d.settle(60)
            return d
        d = run(main())
        self.assertEqual([(r.status, r.cause) for r in d.records], [('FAILED', 'send_failed')])
        self.assertEqual(d.client.stop_cause[0], 'send_failed')

    def test_a_failed_timer_command_fails_the_game(self):
        async def main():
            d = Driver(timer=True)
            d.socket.fail_send = lambda text: '/timer on' in text
            await d.start()
            await d.push(*LOGIN, JOIN)
            return d
        d = run(main())
        self.assertEqual([(r.status, r.cause) for r in d.records], [('FAILED', 'send_failed')])

    def test_a_failed_next_challenge_is_recorded(self):
        async def main():
            d = Driver(mode='challenge', games=2)
            d.socket.fail_send = lambda text: text.startswith('|/challenge') and d.records
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}')
            await d.push(JOIN, frame(*START), frame(request(1)))
            await d.push(frame('|', '|win|Alpha'))
            await d.settle()
            return d
        d = run(main())
        self.assertEqual([r.status for r in d.records], ['COMPLETE'])
        self.assertEqual(d.client.stop_cause[0], 'send_failed')
        self.assertTrue(d.task.done())

    def test_begin_game_raising_closes_the_poisoned_actor(self):
        async def main():
            a = actor(fail_begin=True)
            d = Driver(a=a)
            await opened(d, frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.records[0].cause), ('REFUSED', 'actor_error'))
        self.assertEqual(d.socket.chooses(), [])
        self.assertEqual(d.a.status, 'CLOSED')


class DialBoundaryTests(unittest.TestCase):
    def test_localhost_is_resolved_at_the_dial_and_only_numeric_loopback_addresses_are_dialled(self):
        async def main():
            calls = []
            def resolve(*a, **k):
                calls.append(a[0])
                return [(10, 1, 6, '', ('::1', 8000, 0, 0)), (2, 1, 6, '', ('127.0.0.1', 8000))]
            d = Driver()
            d.client = ws.WebsocketOwningClient(d.a, username='Alpha', websocket_url='ws://localhost:8000/showdown/websocket',
                                                opponent='Beta', mode='accept', resolve=resolve, clock=d.clock, poll=.005)
            await d.start()
            await d.stop()
            return d, calls
        d, calls = run(main())
        self.assertEqual(d.socket.dials, [(('::1', '127.0.0.1'), 8000, '/showdown/websocket')])
        self.assertEqual(calls, ['localhost', 'localhost'])   # at construction, and the dial's own answer

    def test_external_names_addresses_userinfo_and_schemes_are_refused_before_any_dial(self):
        for url in ('wss://sim3.psim.us/showdown/websocket', 'ws://sim3.psim.us/showdown/websocket', 'ws://10.0.0.5:8000/',
                    'ws://user:pw@127.0.0.1:8000/', 'ws://:@127.0.0.1:8000/', 'http://127.0.0.1:8000/', '', None,
                    'ws://localhost.example.com/', 'ws://[::ffff:8.8.8.8]:8000/', 'ws://0.0.0.0:8000/'):
            with self.subTest(url=url), self.assertRaises(ws.Refused) as caught:
                ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=url, opponent='Beta', mode='accept',
                                         resolve=lambda *a, **k: self.fail('resolved'))
            self.assertEqual(caught.exception.cause, 'not_local')
        with self.assertRaises(ws.Refused):   # localhost must resolve to loopback only
            ws.local_endpoint('ws://localhost:8000/', resolve=lambda *a, **k: [(2, 1, 6, '', ('127.0.0.1', 0)), (2, 1, 6, '', ('192.0.2.7', 0))])
        self.assertEqual(ws.local_endpoint('ws://[::ffff:127.0.0.1]:8000/x')[:2], (('127.0.0.1',), 8000))
        self.assertEqual(ws.local_endpoint('ws://[::1]:8000/x?a=1'), (('::1',), 8000, '/x?a=1'))

    def test_the_dial_is_checked_again_at_the_boundary(self):
        async def main():
            d = Driver()
            d.client.url = 'ws://10.0.0.5:8000/'      # changed after construction: the dial boundary refuses it
            with self.assertRaises(ws.Refused):
                await asyncio.wait_for(d.client._run(d.opener), 5)
            return d
        self.assertEqual(run(main()).socket.dials, [])

    def test_the_real_dial_reaches_a_local_server_on_its_own_socket_and_refuses_redirects(self):
        import websockets
        from websockets.asyncio.server import serve
        async def main():
            got = []
            async def handler(conn):
                got.append(conn.request.path)
                await conn.send('|challstr|4|abc')
                await conn.wait_closed()
            async def redirect(conn, request):
                if request.path == '/moved':
                    return conn.respond(302, '') if False else _redirect(conn)
            def _redirect(conn):
                response = conn.respond(302, 'moved')
                response.headers['Location'] = 'ws://127.0.0.1:9/elsewhere'
                return response
            with mock.patch.dict('os.environ', {'HTTP_PROXY': 'http://192.0.2.1:9', 'ALL_PROXY': 'http://192.0.2.1:9',
                                                'WS_PROXY': 'http://192.0.2.1:9', 'https_proxy': 'http://192.0.2.1:9'}):
                async with serve(handler, '127.0.0.1', 0, process_request=redirect) as server:
                    port = server.sockets[0].getsockname()[1]
                    conn = await ws._open_websocket(('127.0.0.1',), port, '/showdown/websocket')
                    first = await conn.recv()
                    await conn.close()
                    with self.assertRaises(websockets.exceptions.InvalidStatus):
                        await ws._open_websocket(('127.0.0.1',), port, '/moved')
            return got, first
        got, first = run(main())
        self.assertEqual((got, first), (['/showdown/websocket'], '|challstr|4|abc'))
        import inspect
        self.assertEqual(list(inspect.signature(ws.WebsocketOwningClient.run).parameters), ['self'])


class Backend2(Backend):
    """A fixture backend whose fold of a request frame is slow (a jitted device fold on CPU can be)."""
    slow = 0.

    def ingest(self, lines):
        if any(line.startswith('|request|') for line in lines) and Backend2.slow:
            import time as _t
            _t.sleep(Backend2.slow)
        super().ingest(lines)


class AdversarialTests(unittest.TestCase):
    """The adversarial read of the third version: each sequence it found, asserting on what was sent."""

    def test_a_terminal_during_an_inference_closes_the_actor_before_run_returns(self):
        async def main():
            d = Driver(gate=threading.Event())
            await opened(d, frame(request(3)))
            await d.push(frame('|', '|-message|Beta forfeited.', '|win|Alpha'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.a.status), ('COMPLETE', 'CLOSED'))

    def test_the_next_game_begins_only_after_the_previous_inference_returned_and_closed(self):
        async def main():
            gate = threading.Event()
            d = Driver(mode='challenge', games=2, gate=gate)
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}')
            await d.push(JOIN, frame(*START), frame(request(3)))
            await d.push(frame('|', '|win|Beta'))                    # game 1 ends mid-inference
            await d.push(frame('|init|battle', room='battle-gen3randombattle-8'),
                         frame(*START, room='battle-gen3randombattle-8'))
            gate.set()                                                 # the inference returns; close, then begin
            await d.push(frame(request(1), room='battle-gen3randombattle-8'))
            await d.push(frame('|', '|win|Alpha', room='battle-gen3randombattle-8'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual([(r.status, r.cause) for r in d.records], [('COMPLETE', None), ('COMPLETE', None)])
        self.assertIn('battle-gen3randombattle-8|/choose move 1|1', d.socket.sent)
        self.assertNotIn('battle-gen3randombattle-8|/forfeit', d.socket.sent)

    def test_a_paced_global_stream_cannot_starve_the_deadline_and_control_sends_are_capped(self):
        async def main():
            d = Driver(gate=threading.Event(), decision_cap=10.)
            await opened(d, frame(request(1)))
            original = d.socket.send
            async def pacing(text):   # the server answers every /trn with another challstr
                await original(text)
                if text.startswith('|/trn'):
                    d.socket.push('|challstr|4|abc')
            d.socket.send = pacing
            d.socket.push('|challstr|4|abc', '|challstr|4|abc')
            d.clock.now += 20
            await d.settle(60)
            await d.stop()
            return d
        d = run(main())
        self.assertIn(f'{ROOM}|/choose move 1|1', d.socket.sent)   # the default went out
        self.assertEqual(d.socket.sent.count('|/trn Alpha,0,'), 1)  # named once per connection

    def test_control_sends_are_bounded(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            many = '{' + ','.join(f'"x{i}":"gen3randombattle"' for i in range(4)) + '}'
            await d.push(*[f'|updatechallenges|{{"challengesFrom":{many},"challengeTo":null}}'] * 200)
            await d.push(frame(*TURN(2)), frame(request(2)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(sum(t.startswith('|/reject') for t in d.socket.sent), ws.MAX_REJECTS)
        self.assertGreater(d.client.refusals['challenge_ignored'], 0)
        self.assertIn(f'{ROOM}|/choose move 1|2', d.socket.sent)   # the game was never touched

    def test_a_slow_fold_does_not_stop_the_deadline(self):
        async def main():
            Backend2.slow = 1.0
            log = []
            a = LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: Backend2(c, log),
                                  policy_factory=lambda c: RawPolicy(c, lambda o, *, rng: PolicyDecision(0, 'f'), lambda: None))
            d = Driver(a=a, decision_cap=.2)
            d.clock = __import__('time').monotonic
            d.client.clock = d.clock
            await opened(d)
            d.socket.push(frame(request(1)))
            await asyncio.sleep(.6)
            sent = list(d.socket.chooses())
            await asyncio.sleep(.7)
            await d.stop()
            Backend2.slow = 0.
            return d, sent
        d, sent = run(main())
        self.assertEqual(sent, [f'{ROOM}|/choose move 1|1'])     # the default, while the fold was still running
        self.assertEqual(d.records[0].sends[0].kind, 'watchdog_default')
        self.assertLess(d.records[0].sends[0].sent_at - d.records[0].sends[0].received_at, .6)   # not after the fold

    def test_no_forfeit_before_the_players_are_known(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push(*LOGIN, JOIN, frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertNotIn(f'{ROOM}|/forfeit', d.socket.sent)
        self.assertEqual(d.socket.chooses(), [])

    def test_a_malformed_global_line_does_not_touch_the_game(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.push('|updatechallenges|[1]', '|updatechallenges|null', '|updatechallenges|{bad')
            await d.push(frame(*TURN(2)), frame(request(2)))
            await d.push(frame('|', '|win|Alpha'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1', f'{ROOM}|/choose move 1|2'])
        self.assertEqual(d.records[0].status, 'COMPLETE')
        self.assertGreaterEqual(d.client.refusals['bad_global'], 2)

    def test_deinit_of_the_joined_room_ends_the_game_without_a_choice(self):
        async def main():
            d = Driver(gate=threading.Event())
            await opened(d, frame(request(1)))
            await d.push(frame('|deinit'))
            d.gate.set()
            await d.settle()
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.records[0].cause), ('FAILED', 'room_closed'))
        self.assertEqual(d.socket.chooses(), [])

    def test_login_and_challenge_waits_are_bounded(self):
        async def main():
            d = Driver()
            await d.start()
            await d.advance(ws.LOGIN_SECONDS + 1)
            first = d.client.stop_cause
            e = Driver()
            await e.start()
            await e.push(*LOGIN)                              # accepted, then no room ever opens
            await e.advance(ws.EXPECT_SECONDS + 1)
            return first, e.client.stop_cause, d.task.done(), e.task.done()
        first, second, done1, done2 = run(main())
        self.assertEqual((first[0], second[0], done1, done2), ('login_timeout', 'challenge_timeout', True, True))

    def test_the_line_budget_counts_dropped_lines(self):
        async def main():
            d = Driver()
            with mock.patch.object(ws, 'MAX_GAME_LINES', 60):
                await opened(d, frame(request(1)))
                await d.push(frame(*[f'|c|☆Beta|spam {i}' for i in range(50)]))   # chat only: dropped, yet counted
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].cause, d.records[0].detail), ('flood', 'too many lines in one game'))
        self.assertGreater(d.records[0].dropped['c'], 30)

    def test_the_unknown_room_cap_is_its_own_limit(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push(*LOGIN[:2])
            for i in range(ws.MAX_UNKNOWN_FRAMES + 1):
                d.socket.push(frame('|deinit', room=f'battle-gen3randombattle-{1000 + i}'))
                if i % 50 == 0:
                    await d.settle(3)
            await d.settle()
            return d
        d = run(main())
        self.assertEqual(d.client.stop_cause, ('flood', 'too many frames for rooms this client did not join'))
        self.assertFalse(any('/forfeit' in s or '/leave' in s for s in d.socket.sent))

    def test_held_frames_are_bounded_during_an_inference(self):
        async def main():
            d = Driver(gate=threading.Event())
            await opened(d, frame(request(1)))
            for i in range(ws.MAX_HELD_FRAMES + 2):
                d.socket.push(frame('|inactive|x'))
                if i % 20 == 0:
                    await d.settle(2)
            await d.settle()
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].cause, d.records[0].detail), ('flood', 'too many frames held while the actor is busy'))

    def test_a_binary_message_ends_the_connection(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            d.socket.push(b'\x00\x01')
            await asyncio.wait_for(d.task, 5)
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.records[0].cause), ('FAILED', 'reader_error'))

    def test_the_outbox_sends_only_for_the_current_unanswered_rqid_and_a_legal_choice(self):
        async def main():
            d = Driver(gate=threading.Event())
            await opened(d, frame(request(1)))
            c = d.client
            stale = await c._outbox(0, 'move 1', 'decision', None, 0.)
            try:
                await c._outbox(1, 'switch 9', 'decision', None, 0.)
                illegal = None
            except ws.Refused as error:
                illegal = error.cause
            ok = await c._outbox(1, 'move 1', 'decision', None, 0.)
            again = await c._outbox(1, 'move 1', 'decision', None, 0.)
            await d.stop()
            return d, (stale, illegal, ok, again)
        d, results = run(main())
        self.assertEqual(results, (False, 'illegal_choice', True, False))
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|1'])

    def test_timer_off_never_extends_a_notice_shortened_deadline(self):
        async def main():
            d = Driver(gate=threading.Event(), decision_cap=60.)
            await opened(d, frame(request(1)))
            await d.push(frame('|inactive|Time left: 15 sec this turn | 15 sec total'), frame('|inactiveoff|Battle timer is now OFF.'))
            await d.advance(10.5)
            await d.stop()
            return d
        self.assertEqual(run(main()).records[0].sends[0].kind, 'watchdog_default')

    def test_a_request_for_another_seat_is_refused(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1, owner='p2')))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.socket.chooses(), d.records[0].cause), ([], 'wrong_owner'))

    def test_the_same_user_as_opponent_is_refused(self):
        with self.assertRaises(ValueError):
            ws.WebsocketOwningClient(actor(), username='Alpha', websocket_url=URL, opponent='alpha', mode='accept')

    def test_an_on_game_callback_that_raises_does_not_stop_the_client(self):
        async def main():
            d = Driver()
            d.client.on_game = lambda record: 1 / 0
            await opened(d, frame(request(1)))
            await d.push(frame('|', '|win|Alpha'))
            await asyncio.wait_for(d.task, 5)
            return d
        d = run(main())
        self.assertEqual(d.client.refusals['on_game_error'], 1)
        self.assertEqual(d.socket.sent[-1], f'{ROOM}|/leave')

    def test_a_win_and_a_request_in_one_frame_is_a_win(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.push(frame('|', '|win|Alpha', request(2)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.records[0].winner), ('COMPLETE', 'Alpha'))
        self.assertNotIn(f'{ROOM}|/forfeit', d.socket.sent)

    def test_a_win_before_the_players_are_verified_is_not_a_completed_game(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push(*LOGIN, JOIN, frame('|win|Alpha'))
            await asyncio.wait_for(d.task, 5)
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.records[0].cause), ('REFUSED', 'unverified_room'))
        self.assertNotIn(f'{ROOM}|/forfeit', d.socket.sent)

    def test_the_maybe_trapped_flag_is_checked_again_at_each_game(self):
        async def main():
            a = actor()
            d = Driver(a=a)
            a.allow_maybe_trapped_switches = True
            await opened(d, frame(request(1, maybe_trapped=True)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [])
        self.assertEqual(d.records[0].cause, 'actor_error')


class SecondReadTests(unittest.TestCase):
    """The second adversarial read: each sequence, asserting on what was sent."""

    def test_two_over_deadline_inferences_never_stall_the_loop(self):
        gates = [threading.Event(), threading.Event()]
        async def main():
            calls = []
            a = actor()
            def decide(snapshot, rng):
                n = len(calls)
                calls.append(n)
                if n < 2:
                    gates[n].wait(10)
                a.decide(snapshot, rng=rng)
                return a.choice(snapshot)
            d = Driver(a=a, decide=decide, decision_cap=10.)
            await opened(d, frame(request(1)))
            await d.advance(11)                                                  # default for 1
            await d.push(frame(*TURN(2)), frame(request(2)), frame('|inactive|Beta has 30 seconds left.'))
            gates[0].set()                                                       # inference 0 returns, inference 1 blocks
            await d.settle()
            await d.advance(11)                                                  # default for 2
            await d.push(frame(*TURN(3)), frame(request(3)))
            await d.advance(11)                                                  # default for 3, the worker still busy
            await d.push(frame('|', '|win|Beta'))
            gates[1].set()
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.socket.chooses(), [f'{ROOM}|/choose move 1|{n}' for n in (1, 2, 3)])
        self.assertEqual([s.kind for s in d.records[0].sends], ['watchdog_default'] * 3)
        self.assertEqual((d.records[0].status, d.records[0].winner), ('COMPLETE', 'Beta'))

    def test_a_new_game_gets_its_defaults_while_the_old_inference_still_runs(self):
        gate = threading.Event()
        async def main():
            d = Driver(mode='challenge', games=2, gate=gate, decision_cap=10.)
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}')
            await d.push(JOIN, frame(*START), frame(request(3)))
            await d.push(frame('|', '|win|Beta'))                              # game 1 ends mid-inference
            room = 'battle-gen3randombattle-8'
            await d.push(frame('|init|battle', room=room), frame(*START, room=room), frame(request(1), room=room))
            await d.advance(11)
            sent = list(d.socket.chooses())
            gate.set()
            await d.push(frame('|', '|win|Alpha', room=room))
            await d.stop()
            return d, sent
        d, sent = run(main())
        self.assertEqual(sent, ['battle-gen3randombattle-8|/choose move 1|1'])
        self.assertEqual([r.status for r in d.records], ['COMPLETE', 'COMPLETE'])

    def test_close_never_runs_under_a_decision(self):
        gate = threading.Event()
        async def main():
            a = actor()
            busy, overlaps = threading.Lock(), []
            original_close = a.close_game
            def close_game():
                if busy.locked():
                    overlaps.append('close under decide')
                return original_close()
            a.close_game = close_game
            def decide(snapshot, rng):
                with busy:
                    gate.wait(10)
                    a.decide(snapshot, rng=rng)
                    return a.choice(snapshot)
            d = Driver(a=a, decide=decide)
            await opened(d, frame(request(1)))
            await d.push(frame('|', '|win|Beta'))
            gate.set()
            await d.stop()
            return d, overlaps
        d, overlaps = run(main())
        self.assertEqual((overlaps, d.a.status), ([], 'CLOSED'))

    def test_frames_arriving_during_processing_cannot_starve_the_deadline(self):
        async def main():
            d = Driver(gate=threading.Event(), decision_cap=10.)
            await opened(d, frame(request(1)))
            original = d.client._global
            async def chatty(line):   # every global line processed brings another one in
                d.socket.push('|updateuser| Alpha|1|1|{}')
                await asyncio.sleep(0)
                return await original(line)
            d.client._global = chatty
            d.socket.push('|updateuser| Alpha|1|1|{}')
            d.clock.now += 11
            await d.settle(40)
            sent = list(d.socket.chooses())
            d.client._global = original
            await d.stop()
            return sent
        self.assertEqual(run(main()), [f'{ROOM}|/choose move 1|1'])

    def test_the_actor_is_closed_before_run_returns(self):
        async def main():
            gate = threading.Event()
            a = actor()
            def decide(snapshot, rng):
                gate.wait(10)
                __import__('time').sleep(.3)   # still deciding when the connection ends
                a.decide(snapshot, rng=rng)
                return a.choice(snapshot)
            d = Driver(a=a, decide=decide, gate=gate)
            await opened(d, frame(request(1)))
            d.socket.push(EOF)
            d.gate.set()
            await asyncio.wait_for(d.task, 10)
            return d.a.status
        self.assertEqual(run(main()), 'CLOSED')

    def test_no_forfeit_for_an_error_before_the_players_are_known(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push(*LOGIN, JOIN, frame('|error|[Invalid choice] x'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(d.records[0].cause, 'server_error_line')
        self.assertNotIn(f'{ROOM}|/forfeit', d.socket.sent)
        self.assertIn(f'{ROOM}|/leave', d.socket.sent)

    def test_a_notice_never_extends_the_deadline(self):
        async def main():
            d = Driver(gate=threading.Event(), decision_cap=10.)
            await opened(d, frame(request(1)))
            await d.push(frame(NOTICE))                       # 300 s allowed: the 10 s cap still applies
            await d.advance(10.5)
            sent = list(d.socket.chooses())
            await d.stop()
            return sent
        self.assertEqual(run(main()), [f'{ROOM}|/choose move 1|1'])

    def test_the_choice_count_per_game_is_capped(self):
        async def main():
            d = Driver()
            with mock.patch.object(ws, 'MAX_GAME_SENDS', 1):
                await opened(d, frame(request(1)))
                await d.push(frame(*TURN(2)), frame(request(2)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.socket.chooses(), d.records[0].cause), ([f'{ROOM}|/choose move 1|1'], 'flood'))

    def test_no_second_room_is_joined_while_a_game_runs(self):
        async def main():
            d = Driver(games=2)
            await opened(d, frame(request(1)))
            await d.push(frame('|init|battle', room='battle-gen3randombattle-9'), frame(*START, room='battle-gen3randombattle-9'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual(len(d.records), 1)
        self.assertFalse(any('battle-gen3randombattle-9' in t for t in d.socket.sent))

    def test_the_login_deadline_ends_at_the_join(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push('|challstr|4|abc', '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}',
                         JOIN, frame(*START))
            await d.advance(ws.LOGIN_SECONDS + 1)
            await d.push(frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertIn(f'{ROOM}|/choose move 1|1', d.socket.sent)

    def test_a_seat_renamed_before_the_start_is_not_this_pairing(self):
        async def main():
            d = Driver()
            await d.start()
            await d.push(*LOGIN, JOIN, frame(*PLAYERS), frame('|player|p2|Mallory|3|'), frame(*START[5:]), frame(request(1)))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.socket.chooses(), d.records[0].cause), ([], 'wrong_players'))

    def test_a_failed_begin_does_not_doom_the_next_game(self):
        async def main():
            starts = []
            class Flaky(Backend):
                def __init__(self, contract, log):
                    starts.append(1)
                    super().__init__(contract, log, fail_begin=len(starts) == 1)
            a = LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: Flaky(c, []),
                                  policy_factory=lambda c: RawPolicy(c, lambda o, *, rng: PolicyDecision(0, 'f'), lambda: None))
            d = Driver(a=a, mode='challenge', games=2)
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}')
            await d.push(JOIN, frame(*START), frame(request(1)))
            room = 'battle-gen3randombattle-8'
            await d.push(frame('|init|battle', room=room), frame(*START, room=room), frame(request(1), room=room))
            await d.push(frame('|', '|win|Alpha', room=room))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual([(r.status, r.cause) for r in d.records], [('REFUSED', 'actor_error'), ('COMPLETE', None)])
        self.assertIn('battle-gen3randombattle-8|/choose move 1|1', d.socket.sent)

    def test_a_failed_dial_is_a_named_refusal(self):
        async def main():
            d = Driver()
            async def refused(*args):
                raise ConnectionRefusedError('nothing listening')
            with self.assertRaises(ws.Refused) as caught:
                await d.client._run(refused)
            return caught.exception.cause, d.client.stop_cause[0]
        self.assertEqual(run(main()), ('connect_failed', 'connect_failed'))

    def test_the_real_dial_falls_through_to_the_next_loopback_address(self):
        from websockets.asyncio.server import serve
        async def main():
            async def handler(conn):
                await conn.send('|challstr|4|abc')
                await conn.wait_closed()
            async with serve(handler, '127.0.0.1', 0) as server:
                port = server.sockets[0].getsockname()[1]
                conn = await ws._open_websocket(('::1', '127.0.0.1'), port, '/showdown/websocket')
                first = await conn.recv()
                await conn.close()
            return first
        self.assertEqual(run(main()), '|challstr|4|abc')


class ThirdReadTests(unittest.TestCase):
    def test_the_actor_folds_the_terminal_and_closes_on_it(self):
        async def main():
            d = Driver()
            await opened(d, frame(request(1)))
            await d.push(frame('|', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|-damage|p2a: Foe|0 fnt', '|faint|p2a: Foe', '|', '|win|Alpha'))
            await d.stop()
            return d
        d = run(main())
        self.assertEqual((d.records[0].status, d.records[0].close), ('COMPLETE', 'TERMINAL_UNQUALIFIED'))

    def test_a_decision_from_an_earlier_game_never_reaches_a_later_game_in_a_reused_room(self):
        gate = threading.Event()
        async def main():
            d = Driver(mode='challenge', games=3, gate=gate)
            await d.start()
            await d.push('|challstr|4|abc', '|updateuser| Alpha|1|1|{}')
            await d.push(JOIN, frame(*START), frame(request(1)))
            await d.push(frame('|', '|win|Beta'))                                    # game 1 ends mid-decision
            other = 'battle-gen3randombattle-8'
            await d.push(frame('|init|battle', room=other), frame(*START, room=other), frame('|', '|win|Alpha', room=other))
            await d.push(JOIN, frame(*START), frame(request(1)))                     # game 3 reuses room 7
            gate.set()
            await d.settle()
            await d.stop()
            return d
        d = run(main())
        self.assertLessEqual(d.socket.chooses().count(f'{ROOM}|/choose move 1|1'), 1)
        game3 = d.records[2]
        self.assertTrue(all(s.kind == 'decision' and s.started_at is not None for s in game3.sends))

    def test_no_hot_loop_while_the_grace_has_passed_and_the_worker_is_busy(self):
        async def main():
            Backend2.slow = 1.0
            a = LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: Backend2(c, []),
                                  policy_factory=lambda c: RawPolicy(c, lambda o, *, rng: PolicyDecision(0, 'f'), lambda: None))
            d = Driver(a=a, timer=True)
            await opened(d)
            passes = []
            original = d.client._deadlines
            async def counted():
                passes.append(1)
                return await original()
            d.client._deadlines = counted
            d.socket.push(frame(request(1)))
            await asyncio.sleep(.05)
            d.clock.now += 1
            await asyncio.sleep(.8)
            Backend2.slow = 0.
            await d.stop()
            return len(passes)
        self.assertLess(run(main()), 2000)

    def test_control_messages_are_capped(self):
        async def main():
            d = Driver()
            with mock.patch.object(ws, 'MAX_CONTROL_SENDS', 1):
                await d.start()
                await d.push(*LOGIN)
            await d.settle()
            return d
        d = run(main())
        self.assertEqual(d.client.stop_cause, ('flood', 'too many control messages to send'))
        self.assertEqual(d.socket.sent, ['|/trn Alpha,0,'])


class MaybeTrappedTests(unittest.TestCase):
    def test_an_actor_with_maybe_trapped_switches_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'maybe-trapped'):
            ws.WebsocketOwningClient(actor(trapped=True), username='Alpha', websocket_url=URL, opponent='Beta', mode='accept')

    def test_with_them_off_no_switch_is_offered_while_maybe_trapped(self):
        packet = json.loads(request(1, maybe_trapped=True)[9:])
        mask = _legal_action_mask(packet)
        self.assertTrue(any(mask[:4]) and not any(mask[4:]))
        self.assertEqual(ws.default_choice(packet), 'move 1')
        async def main():   # even a model that wants to switch can only move
            d = Driver(a=actor(action=4))
            await opened(d, frame(request(1, maybe_trapped=True)))
            await d.stop()
            return d
        self.assertEqual(run(main()).socket.chooses(), [f'{ROOM}|/choose move 1|1'])


class CapturedOrderTests(unittest.TestCase):
    """A real capture (tests/data/websocket_owning_april_frames.json): update, then the request, then its own timer
    notice; played through the client loop, every choice is sent only after the request and its notice."""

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
        room = ws.split_frame(self.frames[0])[0]
        names = sorted({line.split('|')[3] for raw in self.frames for line in ws.split_frame(raw)[1]
                        if line.startswith('|player|') and len(line.split('|')) > 3 and line.split('|')[3]})
        opponent = next(n for n in names if n != self.username)
        async def main():
            socket, clock = Socket(), Clock()
            log = []
            a = actor(log)
            client = ws.WebsocketOwningClient(a, username=self.username, websocket_url=URL, opponent=opponent, mode='accept',
                                              clock=clock, poll=.005, timer=False)
            async def opener(*args):
                return socket
            task = asyncio.ensure_future(client._run(opener))
            socket.push('|challstr|4|abc', f'|updateuser| {self.username}|1|1|{{}}',
                        '|updatechallenges|{"challengesFrom":{"%s":"gen3randombattle"},"challengeTo":null}' % opponent.lower())
            sent_after = []
            for i, raw in enumerate(self.frames):
                before = len(socket.chooses())
                socket.push(raw)
                for _ in range(20):
                    await asyncio.sleep(.003)
                if len(socket.chooses()) > before:
                    sent_after.append(i)
            socket.push(EOF)
            await asyncio.wait_for(task, 5)
            return socket, client, sent_after
        socket, client, sent_after = run(main())
        frames = [ws.split_frame(raw)[1] for raw in self.frames]
        with_notice = [i for i, lines in enumerate(frames[:-1]) if lines[0].startswith('|request|')
                       and not json.loads(lines[0][9:]).get('wait') and frames[i + 1][0].startswith('|inactive|Time left:')]
        self.assertEqual(len(sent_after), len(with_notice))   # the capture ends on a request whose notice is not in it
        self.assertGreaterEqual(len(sent_after), 7)
        for i in sent_after:   # the frame that released each choice is a request's own notice, right after the request
            self.assertTrue(frames[i][0].startswith('|inactive|Time left:') and frames[i - 1][0].startswith('|request|'), i)
        self.assertEqual(client.records[0].counts['notice_timeouts'], 0)


if __name__ == '__main__':
    unittest.main()
