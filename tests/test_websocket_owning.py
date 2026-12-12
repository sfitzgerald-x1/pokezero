"""The owning actor over a Showdown websocket (pokezero.websocket_owning): authored frames, a real captured frame sequence
and a real LiveProtocolActor with fixture providers; no model, simulator or network."""
import asyncio
import json
from pathlib import Path
import threading
import unittest

import numpy as np

from pokezero import websocket_owning as ws
from pokezero.live_protocol_actor import (ActorContract, LiveProtocolActor, OwnedProvider, RawPolicy, SHAPES,
                                          TRAPPED_CHOICE_ERRORS, _request_targets)
from pokezero.policy import PolicyDecision
from pokezero.showdown import _legal_action_mask

ROOM = 'battle-gen3randombattle-7'
URL = 'ws://127.0.0.1:8000/showdown/websocket'
NOTICE = '|inactive|Time left: 300 sec this turn | 300 sec total | 60 sec grace'


def request(rqid, *, owner='p1', trapped=False, wait=False, force=False, preview=False):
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
        packet['active'] = [dict(moves=[dict(id='bodyslam', pp=24, maxpp=24)], **({'maybeTrapped': True} if trapped else {}))]
    return '|request|' + json.dumps(packet)


class Backend(OwnedProvider):
    def __init__(self, contract, log):
        super().__init__(contract)
        self.log = log
        from pokezero.depthn_deadline import TimerState
        self.timer = TimerState(required=True)

    def observe_timer_receipt(self, lines, *, received_at):
        self.timer.feed(lines, now=received_at)

    def ingest(self, lines):
        self.log.append(('ingest', tuple(lines)))

    def encode(self, snapshot):
        budget = self.timer.budget(now=self.timer.last_received)
        self.log.append(('budget', budget.cause))
        packet = json.loads(snapshot.own_request_line[9:])
        arrays = {k: np.zeros(s, np.float32 if k == 'numeric_features' else bool if k.endswith('mask') else np.int32)
                  for k, s in SHAPES.items()}
        arrays['attention_mask'][:] = True
        arrays['legal_action_mask'][:] = _legal_action_mask(packet)
        return arrays, _request_targets(packet)


def actor(log, *, actions=(0,), trapped=False):
    queue = list(actions)
    def select(observation, *, rng):
        action = queue.pop(0) if len(queue) > 1 else queue[0]
        if not observation.legal_action_mask[action]:
            action = observation.legal_action_mask.index(True)
        return PolicyDecision(action, 'fixture')
    return LiveProtocolActor(ActorContract.champion(), backend_factory=lambda c, **k: Backend(c, log),
                             policy_factory=lambda c: RawPolicy(c, select, lambda: None),
                             allow_maybe_trapped_switches=trapped)


def frame(*lines, room=ROOM):
    return '>' + room + '\n' + '\n'.join(lines)


START = ('|', '|t:|1797000000', '|player|p1|Alpha|1|', '|player|p2|Beta|2|', '|teamsize|p1|6', '|teamsize|p2|6',
         '|gametype|singles', '|gen|3', '|tier|[Gen 3] Random Battle', '|start', '|switch|p1a: Mon0|Snorlax, L80|120/240',
         '|switch|p2a: Foe|Tauros, L80|100/100', '|turn|1')
TURN2 = ('|', '|t:|1797000010', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|-damage|p2a: Foe|80/100', '|upkeep', '|turn|2')


class Harness:
    """One BattleRoom driven like the client does: frames in, finished inferences delivered, deadlines ticked."""

    def __init__(self, a, *, decide=None, room=ROOM, username='Alpha'):
        self.sent, self.ended = [], []
        self.room = ws.BattleRoom(a, room=room, username=username, stream_id=1, send=self.send, decide=decide,
                                  on_end=self.ended.append)
        self.at = 0.

    async def send(self, text):
        self.sent.append(text)
        return ws.clock()

    async def feed(self, *lines, settle=True):
        self.at += 1.
        await self.room.feed(list(lines), self.at)
        if settle:
            await self.settle()

    async def settle(self):
        while self.room.future() is not None:
            await asyncio.wait({self.room.future()})
            await self.room.decision_done()

    def chooses(self):
        return [s for s in self.sent if '/choose ' in s]


def run(coro):
    return asyncio.run(coro)


class RoomTests(unittest.TestCase):
    def test_room_lines_are_dropped_timer_lines_kept_and_the_owner_comes_from_the_player_line(self):
        async def main():
            log = []
            h = Harness(actor(log))
            await h.feed('|init|battle', '|title|Alpha vs. Beta', '|j|☆Alpha', '|c|☆Beta|hi', '|raw|<b>x</b>')
            await h.feed(*START)
            await h.feed(request(1))
            await h.feed('|inactive|You have 120 seconds left.')
            return h, log
        h, log = run(main())
        self.assertEqual(h.room.record.owner, 'p1')
        self.assertEqual(dict(h.room.record.dropped), {'init': 1, 'title': 1, 'j': 1, 'c': 1, 'raw': 1})
        self.assertEqual([e[1] for e in log if e[0] == 'ingest'][:2], [START, (request(1),)])
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose move 1|1'])

    def test_with_the_timer_on_a_request_waits_for_its_own_notice_and_the_bank_is_available(self):
        async def main():
            log = []
            h = Harness(actor(log))
            await h.feed("|inactive|Battle timer is ON: inactive players will automatically lose when time's up.")
            await h.feed(*START)
            await h.feed(request(1))
            first = list(h.chooses())
            await h.feed(NOTICE)
            return h, log, first
        h, log, first = run(main())
        self.assertEqual(first, [])
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual([e[1] for e in log if e[0] == 'budget'], [None])   # no 'timer_unavailable' fallback
        [send] = h.room.record.sends
        self.assertGreaterEqual(send.sent_at, send.ready_at)                 # stamped after the send completed

    def test_a_busy_consumer_does_not_expire_a_wait_early(self):
        # Frames received long before they are processed: the notice wait runs from processing, not receipt.
        async def main():
            h = Harness(actor([]))
            await h.room.feed(['|inactive|Battle timer is ON'], 1.)
            await h.room.feed(list(START), 2.)
            await h.room.feed([request(1)], 3.)
            await h.room.tick()                    # now is far past receipt + grace, but not past processing + grace
            early = list(h.chooses())
            await h.room.feed([NOTICE], 3.01)
            await h.settle()
            return h, early
        h, early = run(main())
        self.assertEqual((early, h.chooses()), ([], [f'{ROOM}|/choose move 1|1']))
        self.assertEqual(h.room.record.counts['notice_timeouts'], 0)

    def test_without_its_notice_a_request_is_decided_after_the_grace_and_counted(self):
        async def main():
            h = Harness(actor([]))
            await h.feed('|inactive|Battle timer is ON')
            await h.feed(*START)
            await h.feed(request(1))
            await h.room.tick(now=h.room.wait_until + .01)
            await h.settle()
            return h
        h = run(main())
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual(h.room.record.counts['notice_timeouts'], 1)

    def test_wait_requests_are_never_decided_and_forced_switches_are(self):
        async def main():
            h = Harness(actor([]))
            await h.feed(*START)
            await h.feed(request(1, wait=True))
            await h.feed('|', '|faint|p1a: Mon0', '|upkeep')
            await h.feed(request(2, force=True))
            return h
        self.assertEqual(run(main()).chooses(), [f'{ROOM}|/choose switch 2|2'])

    def test_a_terminal_completes_the_game_and_closes_the_actor(self):
        async def main():
            h = Harness(actor([]))
            await h.feed(*START)
            await h.feed(request(1))
            await h.feed('|', '|faint|p2a: Foe', '|', '|win|Alpha')
            return h
        h = run(main())
        self.assertEqual((h.room.record.status, h.room.record.winner), ('COMPLETE', 'Alpha'))
        self.assertEqual(h.room.actor.status, 'CLOSED')
        self.assertEqual(h.sent[-1], f'{ROOM}|/leave')
        self.assertEqual(len(h.ended), 1)


class ReviewReproductionTests(unittest.TestCase):
    """One test per reproduction in the #2079 review (each failed on the reviewed transport)."""

    def test_an_external_url_is_refused_before_any_socket(self):
        called = []
        for url in ('wss://sim3.psim.us/showdown/websocket', 'ws://sim3.psim.us/showdown/websocket', 'ws://10.0.0.5:8000/',
                    'ws://user:pw@127.0.0.1:8000/', 'http://127.0.0.1:8000/', '', None, 'ws://localhost.example.com/'):
            with self.subTest(url=url), self.assertRaises(ws.Refused) as caught:
                ws.WebsocketOwningClient(actor([]), username='Alpha', websocket_url=url, opponent='Beta', mode='accept',
                                         resolve=lambda *a: called.append(a))
            self.assertEqual(caught.exception.cause, 'not_local')
        # `localhost` must resolve to loopback only.
        with self.assertRaises(ws.Refused):
            ws.require_local_websocket('ws://localhost:8000/', resolve=lambda *a: [(2, 1, 6, '', ('192.0.2.7', 0))])
        self.assertEqual(ws.require_local_websocket('ws://localhost:8000/', resolve=lambda *a: [(2, 1, 6, '', ('127.0.0.1', 0))]),
                         'ws://localhost:8000/')
        for url in (URL, 'ws://[::1]:8000/x', 'ws://127.0.0.2:8000/'):
            self.assertEqual(ws.require_local_websocket(url), url)
        self.assertEqual(called, [])   # no other name is ever resolved

    def test_the_connection_disables_proxies_and_redirects_and_bounds_message_size(self):
        connect = ws.local_connect(URL)
        self.assertIsNone(connect.proxy)
        self.assertEqual((ws.CONNECT_OPTIONS['proxy'], ws.CONNECT_OPTIONS['max_size']), (None, ws.MAX_MESSAGE_BYTES))
        from websockets.exceptions import InvalidStatus
        from websockets.http11 import Response
        from websockets.datastructures import Headers
        redirect = InvalidStatus(Response(302, 'Found', Headers({'Location': 'ws://127.0.0.1:9/'})))
        self.assertIs(connect.process_redirect(redirect), redirect)

    def _client(self, frames, *, raise_at_end=None, mode='accept', fast=False):
        class Socket:
            def __init__(self):
                self.sent = []
                self.frames = list(frames)
            async def send(self, text):
                self.sent.append(text)
            def __aiter__(self):
                return self
            async def __anext__(self):
                if not fast:   # a fast peer never yields: the reader outruns the consumer
                    await asyncio.sleep(0)
                if self.frames:
                    return self.frames.pop(0)
                if raise_at_end is not None:
                    raise raise_at_end
                raise StopAsyncIteration
            async def __aenter__(self):
                return self
            async def __aexit__(self, *a):
                return False
        socket = Socket()
        records = []
        client = ws.WebsocketOwningClient(actor([]), username='Alpha', websocket_url=URL, opponent='Beta', mode=mode,
                                          on_game=records.append, timer=False)
        run(client.run(connect=lambda url: socket))
        return client, socket, records

    LOGIN = ['|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
             '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}']

    def test_a_reader_exception_fails_the_game_and_notifies(self):
        client, _, records = self._client(self.LOGIN + [frame(*START), frame(request(1))],
                                          raise_at_end=ConnectionResetError('reset'))
        self.assertEqual([(r.status, r.cause) for r in records], [('FAILED', 'reader_error')])
        self.assertEqual(client.actor.status, 'CLOSED')

    def test_a_clean_end_of_stream_fails_the_game_and_notifies(self):
        client, _, records = self._client(self.LOGIN + [frame(*START), frame(request(1))])
        self.assertEqual([(r.status, r.cause) for r in records], [('FAILED', 'disconnect')])
        self.assertEqual(client.actor.status, 'CLOSED')

    def test_a_request_before_any_update_is_held_then_refused(self):
        async def main():
            h = Harness(actor([]))
            await h.feed('|player|p1|Alpha|1|', '|player|p2|Beta|2|')
            await h.feed(request(1))
            held = list(h.chooses())
            await h.room.tick(now=h.room.wait_until + .01)
            return h, held
        h, held = run(main())
        self.assertEqual(held, [])
        self.assertEqual((h.room.record.status, h.room.record.cause), ('REFUSED', 'request_without_update'))
        self.assertEqual(h.chooses(), [])
        self.assertEqual(h.sent[-2:], [f'{ROOM}|/forfeit', f'{ROOM}|/leave'])

    def test_a_request_first_then_its_update_is_decided_after_the_update(self):
        async def main():
            h = Harness(actor([]))
            await h.feed('|player|p1|Alpha|1|', '|player|p2|Beta|2|')
            await h.feed(request(1))
            await h.feed(*START)
            return h
        self.assertEqual(run(main()).chooses(), [f'{ROOM}|/choose move 1|1'])

    def test_duplicate_or_older_rqids_are_refused_never_answered(self):
        async def main():
            h = Harness(actor([]))
            await h.feed(*START)
            await h.feed(request(1))
            await h.feed(*TURN2)
            await h.feed(request(1))
            return h
        h = run(main())
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose move 1|1'])
        self.assertEqual(h.room.record.cause, 'rqid_not_newer')
        async def older():
            h = Harness(actor([]))
            await h.feed(*START)
            await h.feed(request(3))
            await h.feed(*TURN2)
            await h.feed(request(2))
            return h
        h = run(older())
        self.assertEqual((h.chooses(), h.room.record.cause), ([f'{ROOM}|/choose move 1|3'], 'rqid_not_newer'))
        async def missing():
            h = Harness(actor([]))
            await h.feed(*START)
            await h.feed(request(None))
            return h
        h = run(missing())
        self.assertEqual((h.chooses(), h.room.record.cause), ([], 'rqid_missing'))

    def test_a_newer_request_during_inference_supersedes_the_older_choice(self):
        gate = threading.Event()
        async def main():
            log = []
            a = actor(log)
            def decide(snapshot, rng):
                gate.wait(5)
                a.decide(snapshot, rng=rng)
                return a.choice(snapshot)
            h = Harness(a, decide=decide)
            await h.feed(*START)
            await h.feed(request(1), settle=False)        # inference starts and blocks
            await h.feed(*TURN2, settle=False)             # held
            await h.feed(request(2), settle=False)         # a newer request arrives during inference
            gate.set()
            await h.settle()
            return h
        h = run(main())
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose move 1|2'])   # the older choice was never sent
        self.assertEqual(h.room.record.counts['superseded'], 1)

    def test_a_decision_past_its_deadline_sends_the_prepared_default(self):
        gate = threading.Event()
        async def main():
            a = actor([])
            def decide(snapshot, rng):
                gate.wait(5)
                a.decide(snapshot, rng=rng)
                return a.choice(snapshot)
            h = Harness(a, decide=decide)
            await h.feed('|inactive|Battle timer is ON')
            await h.feed(*START)
            await h.feed(request(1), settle=False)
            await h.feed(NOTICE, settle=False)
            deadline = h.room.inflight['deadline']
            await h.room.tick(now=deadline + .01)
            sent = list(h.chooses())
            gate.set()
            await h.settle()
            return h, sent
        h, sent = run(main())
        self.assertEqual(sent, [f'{ROOM}|/choose move 1|1'])
        self.assertEqual([s.kind for s in h.room.record.sends], ['watchdog_default'])
        self.assertEqual(h.room.record.counts['late_decisions'], 1)
        self.assertEqual(len(h.chooses()), 1)   # the late decision is never sent

    def test_two_challenges_one_battle_the_second_room_is_forfeited(self):
        frames = self.LOGIN + ['|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle","gamma":"gen3randombattle"},"challengeTo":null}',
                               frame(*START), frame('|init|battle', room='battle-gen3randombattle-8')]
        client, socket, _ = self._client(frames)
        self.assertEqual(socket.sent.count('|/accept beta'), 1)
        self.assertIn('|/reject gamma', socket.sent)
        self.assertIn('battle-gen3randombattle-8|/forfeit', socket.sent)
        self.assertEqual(client.refusals['second_battle'], 1)

    def test_other_formats_and_unexpected_rooms_are_refused(self):
        frames = self.LOGIN[:2] + ['|updatechallenges|{"challengesFrom":{"beta":"gen9randombattle"},"challengeTo":null}',
                                   frame('|init|battle', room='battle-gen9randombattle-3')]
        client, socket, _ = self._client(frames)
        self.assertIn('|/reject beta', socket.sent)
        self.assertNotIn('|/accept beta', socket.sent)
        self.assertIn('battle-gen9randombattle-3|/forfeit', socket.sent)

    def test_team_preview_is_refused_loudly(self):
        async def main():
            h = Harness(actor([]))
            await h.feed(*START)
            await h.feed(request(1, preview=True))
            return h
        h = run(main())
        self.assertEqual((h.room.record.status, h.room.record.cause), ('REFUSED', 'unsupported_request'))
        self.assertEqual(h.sent[-2:], [f'{ROOM}|/forfeit', f'{ROOM}|/leave'])

    def test_a_request_before_the_tentative_switch_is_answered_is_handled(self):
        async def main():
            h = Harness(actor([], actions=(4, 0), trapped=True))
            await h.feed(*START)
            await h.feed(request(1, trapped=True))
            await h.feed(*TURN2)                               # the switch was taken: a battle event
            await h.feed(request(2, trapped=True))
            return h
        h = run(main())
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose switch 2|1', f'{ROOM}|/choose move 1|2'])
        async def request_first():
            h = Harness(actor([], actions=(4, 0), trapped=True))
            await h.feed(*START)
            await h.feed(request(1, trapped=True))
            await h.feed(request(2, trapped=True))             # no error: taken; the request waits for its update
            await h.feed(*TURN2)
            return h
        h = run(request_first())
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose switch 2|1', f'{ROOM}|/choose move 1|2'])

    def test_a_trapped_rejection_then_a_move_request_reselects(self):
        async def main():
            log = []
            h = Harness(actor(log, actions=(4, 0), trapped=True))
            await h.feed(*START)
            await h.feed(request(1, trapped=True))
            await h.feed(NOTICE)
            await h.feed(TRAPPED_CHOICE_ERRORS[0])
            await h.feed(request(2, trapped=True))
            await h.feed(*TURN2)
            return h, log
        h, log = run(main())
        self.assertEqual(h.chooses(), [f'{ROOM}|/choose switch 2|1', f'{ROOM}|/choose move 1|2'])
        self.assertEqual([s.kind for s in h.room.record.sends], ['decision', 'retry'])
        self.assertFalse(any(TRAPPED_CHOICE_ERRORS[0] in e[1] for e in log if e[0] == 'ingest'))   # wire control only
        self.assertEqual(h.room.record.status, 'RUNNING')

    def test_a_rejection_then_a_wait_or_forced_switch_request_is_refused_not_answered_with_a_move(self):
        for re_request in (request(2, wait=True), request(2, force=True)):
            async def main():
                h = Harness(actor([], actions=(4, 0), trapped=True))
                await h.feed(*START)
                await h.feed(request(1, trapped=True))
                await h.feed(TRAPPED_CHOICE_ERRORS[0])
                await h.feed(re_request)
                return h
            h = run(main())
            with self.subTest(re_request=re_request[:40]):
                self.assertEqual(h.chooses(), [f'{ROOM}|/choose switch 2|1'])
                self.assertEqual(h.room.record.cause, 'retry_incompatible')

    def test_a_rejection_then_a_terminal_ends_the_game(self):
        async def main():
            h = Harness(actor([], actions=(4,), trapped=True))
            await h.feed(*START)
            await h.feed(request(1, trapped=True))
            await h.feed(TRAPPED_CHOICE_ERRORS[0])
            await h.feed('|-message|Beta forfeited.', '|', '|win|Alpha')
            return h
        h = run(main())
        self.assertEqual((h.room.record.status, h.room.record.winner), ('COMPLETE', 'Alpha'))
        self.assertIsNone(h.room.tentative)

    def test_a_held_tentative_switch_is_bounded_in_time(self):
        async def main():
            h = Harness(actor([], actions=(4,), trapped=True))
            await h.feed(*START)
            await h.feed(request(1, trapped=True))
            await h.room.tick(now=h.room.tentative['until'] + .01)
            return h
        self.assertEqual(run(main()).room.record.cause, 'tentative_hold_timeout')

    def test_departures_and_rejoins_are_dropped_a_named_replacement_is_not(self):
        async def main():
            log = []
            h = Harness(actor(log))
            await h.feed(*START)
            await h.feed(request(1))
            await h.feed('|player|p2|')                         # departure
            await h.feed('|player|p2|Beta|2|')                  # rejoin, same name
            await h.feed('|player|p2|Mallory|3|')               # a named replacement: never silently dropped
            return h, log
        h, log = run(main())
        self.assertEqual(h.room.record.dropped['player(departure or rejoin)'], 2)
        reached = any('|player|p2|Mallory|3|' in e[1] for e in log if e[0] == 'ingest')
        self.assertTrue(reached or h.room.record.status == 'REFUSED')

    def test_an_oversize_or_flooding_peer_closes_with_a_cause(self):
        # Message size is bounded by the connection (max_size, above); held frames and game lines by the room.
        async def main():
            gate = threading.Event()
            a = actor([])
            def decide(snapshot, rng):
                gate.wait(5)
                a.decide(snapshot, rng=rng)
                return a.choice(snapshot)
            h = Harness(a, decide=decide)
            await h.feed(*START)
            await h.feed(request(1), settle=False)
            for _ in range(ws.MAX_HELD_FRAMES + 1):
                await h.feed('|inactive|x', settle=False)
            gate.set()
            await asyncio.sleep(.05)
            return h
        h = run(main())
        self.assertEqual((h.room.record.status, h.room.record.cause), ('REFUSED', 'flood'))
        client, _, records = self._client(self.LOGIN + [frame(*START)] + [frame('|inactive|x')] * (ws.MAX_QUEUED_FRAMES + 50),
                                          fast=True)
        self.assertEqual(client.stop_cause[0], 'flood')


class CapturedOrderTests(unittest.TestCase):
    """A real capture (tests/data/websocket_owning_april_frames.json): the server sends each turn's battle update before the
    player's request, and the request's own timer notice right after it; the room decides only after both."""

    def setUp(self):
        doc = json.loads((Path(__file__).with_name('data') / 'websocket_owning_april_frames.json').read_text())
        self.username, self.frames = doc['username'], doc['frames']

    def test_every_actionable_request_follows_its_update_and_precedes_its_notice(self):
        frames = [ws.split_frame(raw)[1] for raw in self.frames]
        last_event, requests = None, 0
        for i, lines in enumerate(frames):
            request_ = next((line for line in lines if line.startswith('|request|')), None)
            if request_ is not None and not json.loads(request_[9:]).get('wait'):
                requests += 1
                self.assertIsNotNone(last_event, 'a request before any battle update')
                if i + 1 < len(frames):
                    self.assertTrue(frames[i + 1][0].startswith('|inactive|Time left:'), f'frame {i + 1}')
                last_event = None
            elif any(ws.kind(line) not in ws.NOT_EVENTS | ws.ROOM_ONLY and line != '|' for line in lines):
                last_event = lines
        self.assertGreaterEqual(requests, 8)

    def test_the_room_decides_after_each_request_and_its_notice_never_at_an_update(self):
        async def main():
            log = []
            h = Harness(actor(log), room='battle-gen3randombattle-1', username=self.username)
            decided_at = []
            previous_request = False
            for i, raw in enumerate(self.frames):
                before = len(h.chooses())
                await h.feed(*ws.split_frame(raw)[1])
                if len(h.chooses()) > before:
                    decided_at.append((i, previous_request))
                    ingested = [e[1] for e in log if e[0] == 'ingest']
                    self.assertTrue(ingested[-2][-1].startswith('|request|') and ingested[-1][0].startswith('|inactive|Time left:'))
                lines = ws.split_frame(raw)[1]
                previous_request = any(line.startswith('|request|') and not json.loads(line[9:]).get('wait') for line in lines)
            return h, decided_at
        h, decided_at = run(main())
        self.assertTrue(decided_at and all(prev for _, prev in decided_at))
        self.assertEqual(h.room.record.status, 'RUNNING')
        self.assertEqual(h.room.record.counts['notice_timeouts'], 0)


class ClientTests(unittest.TestCase):
    def test_accept_mode_logs_in_accepts_only_its_opponent_and_plays_one_game(self):
        class Socket:
            def __init__(self, frames): self.frames, self.sent = list(frames), []
            async def send(self, text): self.sent.append(text)
            def __aiter__(self): return self
            async def __anext__(self):
                await asyncio.sleep(0)
                if not self.frames:
                    raise StopAsyncIteration
                return self.frames.pop(0)
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
        class Paced(Socket):
            async def __anext__(self):   # the server sends the next turn only after the client's choice, as Showdown does
                if self.frames and self.frames[0] == frame('|', '|win|Alpha'):
                    for _ in range(500):
                        if any('/choose' in t for t in self.sent):
                            break
                        await asyncio.sleep(.01)
                return await super().__anext__()
        socket = Paced(['|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
                        '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}',
                        frame('|init|battle', '|j|☆Alpha'), frame(*START), frame(request(1)), frame('|', '|win|Alpha')])
        records = []
        client = ws.WebsocketOwningClient(actor([]), username='Alpha', websocket_url=URL, opponent='Beta', mode='accept',
                                          on_game=records.append)
        run(client.run(connect=lambda url: socket))
        self.assertEqual(socket.sent, ['|/trn Alpha,0,', '|/utm null', '|/accept beta', f'{ROOM}|/timer on',
                                       f'{ROOM}|/choose move 1|1', f'{ROOM}|/leave'])
        self.assertEqual([r.status for r in records], ['COMPLETE'])

    def test_challenge_mode_challenges_only_when_named_and_idle(self):
        class Socket:
            def __init__(self, frames): self.frames, self.sent = list(frames), []
            async def send(self, text): self.sent.append(text)
            def __aiter__(self): return self
            async def __anext__(self):
                await asyncio.sleep(0)
                if not self.frames:
                    raise StopAsyncIteration
                return self.frames.pop(0)
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
        socket = Socket(['|challstr|4|abc', '|updateuser| Beta|1|1|{}', '|updateuser| Beta|1|1|{}'])
        client = ws.WebsocketOwningClient(actor([]), username='Beta', websocket_url=URL, opponent='Alpha', mode='challenge')
        run(client.run(connect=lambda url: socket))
        self.assertEqual(socket.sent, ['|/trn Beta,0,', '|/utm null', '|/challenge alpha, gen3randombattle'])


if __name__ == '__main__':
    unittest.main()
