"""The owning actor over a Showdown websocket (pokezero.websocket_owning): authored frames and a real LiveProtocolActor
with fixture providers; no model, simulator or network."""
import asyncio
import json
import unittest

import numpy as np

from pokezero import websocket_owning as ws
from pokezero.live_protocol_actor import (ActorContract, LiveProtocolActor, OwnedProvider, RawPolicy, SHAPES,
                                          TRAPPED_CHOICE_ERRORS, _request_targets)
from pokezero.policy import PolicyDecision
from pokezero.showdown import _legal_action_mask

ROOM = 'battle-gen3randombattle-7'


def request(rqid, *, owner='p1', trapped=False, wait=False, force=False):
    pokemon = [dict(ident=f'{owner}: Mon{i}', details='Snorlax, L80', condition='120/240', active=i == 0,
                    moves=['bodyslam'], stats=dict(atk=100, def_=100, spa=100, spd=100, spe=100)) for i in range(2)]
    packet = dict(rqid=rqid, side=dict(id=owner, name='Alpha', pokemon=pokemon))
    if wait:
        packet['wait'] = True
    elif force:
        packet['forceSwitch'] = [True]
    else:
        packet['active'] = [dict(moves=[dict(id='bodyslam', pp=24, maxpp=24)], **({'maybeTrapped': True} if trapped else {}))]
    return '|request|' + json.dumps(packet)


class Backend(OwnedProvider):
    def __init__(self, contract, log):
        super().__init__(contract)
        self.log = log

    def observe_timer_receipt(self, lines, *, received_at):
        self.log.append(('timer', tuple(lines), received_at))

    def ingest(self, lines):
        self.log.append(('ingest', tuple(lines)))

    def encode(self, snapshot):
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


def run(coro):
    return asyncio.run(coro)


class RoomTests(unittest.TestCase):
    def room(self, log, **options):
        return ws.OwningRoom(actor(log, **options), room=ROOM, username='Alpha', stream_id=1)

    def feed(self, room, *frames):
        out = []
        for i, raw in enumerate(frames):
            _, lines = ws.split_frame(raw)
            out += run(room.feed(lines, received_at=float(i)))
        return out

    def test_room_lines_are_dropped_timer_lines_kept_and_the_owner_comes_from_the_player_line(self):
        log = []
        room = self.room(log)
        out = self.feed(room, frame('|init|battle', '|title|Alpha vs. Beta', '|j|☆Alpha', '|c|☆Beta|hi', '|raw|<b>x</b>'),
                        frame(*START), frame(request(1)), frame('|inactive|Battle timer is ON'))
        self.assertEqual(room.record.owner, 'p1')
        self.assertEqual(dict(room.record.dropped), {'init': 1, 'title': 1, 'j': 1, 'c': 1, 'raw': 1})
        ingested = [entry[1] for entry in log if entry[0] == 'ingest']
        self.assertEqual(ingested, [START, (request(1),), ('|inactive|Battle timer is ON',)])
        self.assertTrue(all(not line.startswith(('|init', '|title', '|j|', '|c|', '|raw')) for chunk in ingested for line in chunk))
        self.assertEqual(room.record.timer_lines, ['|inactive|Battle timer is ON'])
        self.assertEqual(out, [f'{ROOM}|/choose move 1|1'])

    def test_the_request_after_its_update_is_decided_on_arrival(self):
        log = []
        room = self.room(log)
        self.assertEqual(self.feed(room, frame(*START), frame('|inactive|You have 120 seconds to decide.')), [])
        out = self.feed(room, frame(request(1)))
        self.assertEqual(out, [f'{ROOM}|/choose move 1|1'])
        [decision] = room.record.decisions
        self.assertEqual((decision.turn, decision.rqid, decision.choice), (1, 1, 'move 1'))
        # The decision saw the update: its snapshot holds the turn line before the request.
        self.assertIsNone(room.pending)

    def test_the_owner_from_the_request_when_no_player_line_names_it(self):
        room = ws.OwningRoom(actor([]), room=ROOM, username='Someone Else', stream_id=1)
        out = self.feed(room, frame(*START), frame(request(1)))
        self.assertEqual((room.record.owner, out), ('p1', [f'{ROOM}|/choose move 1|1']))

    def test_wait_requests_are_never_decided_and_forced_switches_are(self):
        log = []
        room = self.room(log)
        self.assertEqual(self.feed(room, frame(*START), frame(request(1, wait=True))), [])
        out = self.feed(room, frame('|', '|faint|p1a: Mon0', '|upkeep'), frame(request(2, force=True)))
        self.assertEqual(out, [f'{ROOM}|/choose switch 2|2'])

    def test_a_trapped_switch_is_reselected_before_the_error_reaches_the_actor(self):
        log = []
        room = self.room(log, actions=(4, 0), trapped=True)
        out = self.feed(room, frame(*START), frame(request(1, trapped=True)))
        self.assertEqual(out, [f'{ROOM}|/choose switch 2|1'])
        self.assertIsNotNone(room.tentative)
        error = TRAPPED_CHOICE_ERRORS[0]
        self.assertEqual(self.feed(room, frame(error)), [])
        out = self.feed(room, frame(request(2, trapped=True)))
        self.assertEqual(out, [f'{ROOM}|/choose move 1|2'])
        self.assertIsNone(room.pending)   # the re-request is answered by the reselected move
        self.assertEqual([d.retried for d in room.record.decisions], [True])
        # The update that follows confirms the reselected move and does not decide again.
        self.assertEqual(self.feed(room, frame('|', '|move|p1a: Mon0|Body Slam|p2a: Foe', '|upkeep', '|turn|2')), [])
        self.assertIsNone(room.awaiting_confirm)
        self.assertFalse(any(error in entry[1] for entry in log if entry[0] == 'ingest'))   # wire control only

    def test_frames_while_a_tentative_switch_awaits_the_server_are_held_until_its_answer(self):
        # Rejected: a timer notice between the rejection and the re-request must not reach the actor before it reselects.
        log = []
        room = self.room(log, actions=(4, 0), trapped=True)
        self.feed(room, frame(*START), frame(request(1, trapped=True)))
        self.assertEqual(self.feed(room, frame('|inactive|Time left: 300 sec this turn | 300 sec total')), [])
        self.assertEqual(self.feed(room, frame(TRAPPED_CHOICE_ERRORS[1])), [])
        self.assertEqual(self.feed(room, frame('|inactive|Time left: 290 sec this turn | 290 sec total')), [])
        out = self.feed(room, frame(request(2, trapped=True)))
        self.assertEqual(out, [f'{ROOM}|/choose move 1|2'])
        self.assertEqual(room.record.status, 'RUNNING')
        ingested = [entry[1] for entry in log if entry[0] == 'ingest']
        self.assertEqual(ingested[-3:], [('|inactive|Time left: 300 sec this turn | 300 sec total',),
                                         ('|inactive|Time left: 290 sec this turn | 290 sec total',), (request(2, trapped=True),)])
        # Accepted: a held timer notice is fed, in order, once the next battle event shows the switch was taken.
        log2 = []
        room2 = self.room(log2, actions=(4,), trapped=True)
        self.feed(room2, frame(*START), frame(request(1, trapped=True)))
        self.feed(room2, frame('|inactive|Time left: 300 sec this turn | 300 sec total'))
        self.assertEqual(len(room2.held_tentative), 1)
        self.feed(room2, frame('|', '|switch|p1a: Mon1|Snorlax, L80|240/240', '|turn|2'))
        self.assertEqual([entry[1] for entry in log2 if entry[0] == 'ingest'][-2:],
                         [('|inactive|Time left: 300 sec this turn | 300 sec total',), ('|', '|switch|p1a: Mon1|Snorlax, L80|240/240', '|turn|2')])
        self.assertEqual(room2.record.status, 'RUNNING')

    def test_an_accepted_tentative_switch_is_confirmed_by_the_next_event(self):
        log = []
        room = self.room(log, actions=(4,), trapped=True)
        self.feed(room, frame(*START), frame(request(1, trapped=True)))
        self.feed(room, frame('|', '|switch|p1a: Mon1|Snorlax, L80|240/240', '|turn|2'))
        self.assertIsNone(room.tentative)
        self.assertEqual([(d.choice, d.retried) for d in room.record.decisions], [('switch 2', False)])

    def test_another_server_error_refuses_the_game_and_forfeits(self):
        room = self.room([])
        self.feed(room, frame(*START), frame(request(1)))
        out = self.feed(room, frame('|error|[Invalid choice] Something else'))
        self.assertEqual(out, [f'{ROOM}|/forfeit', f'{ROOM}|/leave'])
        self.assertEqual((room.record.status, room.record.cause), ('REFUSED', 'server_error_line'))
        self.assertEqual(self.feed(room, frame('|turn|2')), [])

    def test_an_actor_refusal_stops_the_game_without_raising(self):
        room = self.room([])
        self.feed(room, frame(*START), frame(request(1)))
        out = self.feed(room, frame('|', '|win|Beta', '|turn|9'))   # lines after a terminal: the actor refuses
        self.assertEqual(out, [f'{ROOM}|/forfeit', f'{ROOM}|/leave'])
        self.assertEqual(room.record.cause, 'actor_error')

    def test_player_lines_after_the_start_are_room_bookkeeping(self):
        log = []
        room = self.room(log)
        self.feed(room, frame(*START), frame(request(1)))
        out = self.feed(room, frame('|-message|Beta forfeited.'), frame('|l|☆Beta'),
                        frame('|inactive|Beta disconnected and has 300 seconds to reconnect!'), frame('|player|p2|'),
                        frame('|', '|win|Alpha'))
        self.assertEqual(out, [f'{ROOM}|/leave'])
        self.assertEqual((room.record.status, room.record.dropped['player(after start)'], room.record.dropped['l']), ('COMPLETE', 1, 1))
        self.assertFalse(any('|player|p2|' == line for entry in log if entry[0] == 'ingest' for line in entry[1]))

    def test_a_terminal_completes_the_game_and_closes_the_actor(self):
        log = []
        room = self.room(log)
        self.feed(room, frame(*START), frame(request(1)))
        out = self.feed(room, frame('|', '|faint|p2a: Foe', '|', '|win|Alpha'))
        self.assertEqual(out, [f'{ROOM}|/leave'])
        self.assertEqual((room.record.status, room.record.winner), ('COMPLETE', 'Alpha'))
        self.assertEqual(room.actor.status, 'CLOSED')


class CapturedOrderTests(unittest.TestCase):
    """A real capture (tests/data/websocket_owning_april_frames.json): the server sends each turn's battle update before the
    player's request, also mid-turn, and the room decides exactly at each actionable request, after that update."""

    def setUp(self):
        from pathlib import Path
        doc = json.loads((Path(__file__).with_name('data') / 'websocket_owning_april_frames.json').read_text())
        self.username, self.frames = doc['username'], doc['frames']

    def test_every_actionable_request_follows_its_update(self):
        last_event = None
        requests = 0
        for raw in self.frames:
            _, lines = ws.split_frame(raw)
            request = next((line for line in lines if line.startswith('|request|')), None)
            if request is not None and not json.loads(request[9:]).get('wait'):
                requests += 1
                self.assertIsNotNone(last_event, 'a request before any battle update')
                self.assertTrue(any(ws.kind(line) in ('turn', 'move', 'faint', 'upkeep', 'switch') for line in last_event),
                                f'the frame before request {requests} carries no battle update')
                last_event = None
            elif any(ws.kind(line) not in ws.NOT_EVENTS | ws.ROOM_ONLY and line != '|' for line in lines):
                last_event = lines
        self.assertGreaterEqual(requests, 8)

    def test_the_room_decides_at_each_request_and_never_at_an_update(self):
        log = []
        room = ws.OwningRoom(actor(log), room='battle-gen3randombattle-1', username=self.username, stream_id=1)
        chooses = []
        for i, raw in enumerate(self.frames):
            _, lines = ws.split_frame(raw)
            out = run(room.feed(lines, received_at=float(i)))
            has_request = any(line.startswith('|request|') and not json.loads(line[9:]).get('wait') for line in lines)
            self.assertEqual(bool(out), has_request, f'frame {i}')
            chooses += out
            if has_request:   # the snapshot the actor decided on ends with this request, right after the update
                ingested = [entry[1] for entry in log if entry[0] == 'ingest']
                self.assertTrue(ingested[-1][-1].startswith('|request|'))
        self.assertEqual(room.record.status, 'RUNNING')
        self.assertEqual(len(chooses), len(room.record.decisions))
        self.assertTrue(all(c.startswith('battle-gen3randombattle-1|/choose ') for c in chooses))


class FakeSocket:
    def __init__(self, frames):
        self.frames, self.sent = list(frames), []

    async def send(self, text):
        self.sent.append(text)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.frames:
            raise StopAsyncIteration
        await asyncio.sleep(0)
        return self.frames.pop(0)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class ClientTests(unittest.TestCase):
    def test_login_accept_timer_and_one_game(self):
        socket = FakeSocket(['|challstr|4|abc', '|updateuser| Alpha|1|1|{}',
                             '|updatechallenges|{"challengesFrom":{"beta":"gen3randombattle"},"challengeTo":null}',
                             frame('|init|battle', '|j|☆Alpha'), frame(*START), frame(request(1)),
                             frame('|', '|win|Alpha')])
        records = []
        client = ws.WebsocketOwningClient(actor([]), username='Alpha', websocket_url='ws://local', games=1,
                                          on_game=records.append)
        run(client.run(connect=lambda url: socket))
        self.assertEqual(socket.sent, ['|/trn Alpha,0,', '|/utm null', '|/accept beta', f'{ROOM}|/timer on',
                                       f'{ROOM}|/choose move 1|1', f'{ROOM}|/leave'])
        self.assertEqual([r.status for r in records], ['COMPLETE'])
        self.assertTrue(client.finished.is_set())

    def test_the_challenger_challenges_once_named(self):
        socket = FakeSocket(['|challstr|4|abc', '|updateuser| Beta|1|1|{}'])
        client = ws.WebsocketOwningClient(actor([]), username='Beta', websocket_url='ws://local', challenge='alpha')
        run(client.run(connect=lambda url: socket))
        self.assertEqual(socket.sent, ['|/trn Beta,0,', '|/utm null', '|/challenge alpha, gen3randombattle'])


if __name__ == '__main__':
    unittest.main()
