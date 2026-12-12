"""The owning live actor over a Showdown websocket: local servers first, no account and no public ladder here.

This is the websocket counterpart of the battle bridge's owning session (live_protocol_bridge.OwningWireSession with
foulplay_bridge's decision loop). The actor and its decisions are unchanged; only the transport differs.

- **Lines.** Each websocket frame of a battle room is split into lines. Room-only messages, which the simulator's own
  player stream never carries (ROOM_ONLY: room init and title, joins and leaves, chat, raw and html), are dropped
  before the actor and counted per kind in the game record, as is any `|player|` line after `|start|` (the server's
  bookkeeping when a player leaves, rejoins or renames; the simulator names each seat once, before the start). Every other line reaches the actor in order, as one chunk
  per frame, stamped with its receipt time. Timer notices (`|inactive|`, `|inactiveoff|`) are kept: they anchor the
  deadline fallback's timer bank (depthn_deadline.TimerState through the backend's observe_timer_receipt).
- **Decision boundary.** The simulator sends a turn's battle update first and the players' requests after it, and
  the server forwards both in that order. So an actionable own request is decided as soon as the frame carrying it has
  been fed to the actor. The actor decides on its own owning snapshot, off the event loop; frames that arrive meanwhile
  wait and are fed afterwards, so the snapshot never changes under a decision. The choice is sent with the request's
  rqid.
- **Maybe-trapped switches.** With the actor's allow_maybe_trapped_switches, a tentative switch that the server
  rejects as trapped (live_protocol_actor.TRAPPED_CHOICE_ERRORS) is reselected among moves with retry_trapped_switch
  before the error reaches the actor, and answered with the re-request's rqid, as the bridge does. A choice is
  confirmed (actor.confirm_choice) at the first battle event after it was sent.
- **End.** A terminal line closes the game (actor.close_game) and the client leaves the room. Any other server error
  for an own choice ends the game as REFUSED with its cause; the client forfeits so that no game waits on a timer.

Records are plain JSON rows (GameRecord.to_dict): per decision the receipt-to-send latency, the timer notices seen and
the choice; per game the outcome, dropped room lines and any refusal by cause.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import json
import random
import time
from collections import Counter
from typing import Any, Callable

from .live_protocol_actor import TRAPPED_CHOICE_ERRORS, _actionable, _packet, _terminal

clock = time.monotonic

# Messages a Showdown server adds to a battle room that the simulator's player stream never carries.
ROOM_ONLY = frozenset({
    'init', 'title', 'deinit', 'noinit', 'expire',
    'j', 'J', 'join', 'l', 'L', 'leave', 'n', 'N', 'name',
    'c', 'c:', 'chat', 'raw', 'html', 'uhtml', 'uhtmlchange', 'notify', 'tempnotify', 'popup', 'hidelines',
    'unlink', 'bigerror', 'chatmsg', 'chatmsg-raw', 'badge', 'controlshtml', 'fieldhtml', 'selectorhtml',
})
TIMER = frozenset({'inactive', 'inactiveoff'})
NOT_EVENTS = frozenset({'request', 'error', 't:'}) | TIMER


def kind(line: str) -> str:
    parts = line.split('|')
    return parts[1] if len(parts) > 1 else ''


def split_frame(raw: str) -> tuple[str, list[str]]:
    """(room id, lines) of one websocket frame; '' for global frames. Empty lines are dropped; a bare '|' is kept."""
    lines = raw.split('\n')
    if lines and lines[0].startswith('>'):
        return lines[0][1:].strip(), [line for line in lines[1:] if line]
    return '', [line for line in lines if line]


def to_id(value: str) -> str:
    return ''.join(c for c in value.lower() if c.isalnum())


class Refused(Exception):
    """A game the client stops playing: cause is a short stable label, the message the detail."""

    def __init__(self, cause: str, message: str):
        super().__init__(message)
        self.cause = cause


@dataclass
class DecisionRecord:
    turn: int | None
    rqid: Any
    choice: str
    received_at: float
    sent_at: float
    retried: bool = False

    def to_dict(self) -> dict:
        return dict(turn=self.turn, rqid=self.rqid, choice=self.choice, retried=self.retried,
                    latency_seconds=self.sent_at - self.received_at)


@dataclass
class GameRecord:
    room: str
    username: str
    owner: str | None = None
    status: str = 'RUNNING'          # COMPLETE, REFUSED or FAILED
    winner: str | None = None
    terminal: str | None = None
    cause: str | None = None
    detail: str | None = None
    decisions: list = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    timer_lines: list = field(default_factory=list)
    tentative_switches: int = 0
    started_at: float = field(default_factory=clock)
    ended_at: float | None = None

    def to_dict(self) -> dict:
        latencies = [d.sent_at - d.received_at for d in self.decisions]
        return dict(room=self.room, username=self.username, owner=self.owner, status=self.status,
                    winner=self.winner, terminal=self.terminal, cause=self.cause, detail=self.detail,
                    decisions=[d.to_dict() for d in self.decisions], dropped=dict(sorted(self.dropped.items())),
                    timer_lines=list(self.timer_lines), tentative_switches=self.tentative_switches,
                    max_latency_seconds=max(latencies) if latencies else None,
                    seconds=None if self.ended_at is None else self.ended_at - self.started_at)


class OwningRoom:
    """One battle room for one owning actor. feed() returns the messages to send, in order."""

    def __init__(self, actor, *, room: str, username: str, stream_id: int, decide: Callable | None = None,
                 battle_tag: str | None = None):
        self.actor, self.room, self.username, self.stream_id = actor, room, username, stream_id
        # The actor's battle id: the room, namespaced by battle_tag when one actor plays on several servers.
        self.battle_id = room if battle_tag is None else f'{room}~{battle_tag}'
        self.record = GameRecord(room=room, username=username)
        self.decide = decide if decide is not None else self._decide
        self.allow_trapped = bool(getattr(actor, 'allow_maybe_trapped_switches', False))
        self.began = False
        self.battle_started = False
        self.held: list[tuple[tuple[str, ...], float]] = []   # frames before the owner is known
        self.pending = None          # (packet, received_at) of the latest actionable request not yet decided
        self.pending_line = None
        self.awaiting_confirm = None  # choice sent, confirmed at the next battle event
        self.tentative = None         # (snapshot, choice, record) of a maybe-trapped switch awaiting the server
        self.trapped_seen = False     # the server rejected the tentative switch as trapped; awaiting its re-request
        self.held_tentative = []      # frames received while a tentative switch awaits the server, fed after its answer
        self.done = False
        self.seed = int.from_bytes(hashlib.sha256(self.battle_id.encode()).digest()[:4], "big")

    # ----- line handling -----
    def _owner_from(self, lines):
        for line in lines:
            if line.startswith('|request|'):
                side = json.loads(line[len('|request|'):]).get('side') or {}
                if side.get('id') in ('p1', 'p2'):
                    return side['id']
            parts = line.split('|')
            if kind(line) == 'player' and len(parts) > 3 and parts[2] in ('p1', 'p2') and to_id(parts[3]) == to_id(self.username):
                return parts[2]
        return None

    def _forwarded(self, lines):
        kept = []
        for line in lines:
            k = kind(line)
            if not line.startswith('|') or k in ROOM_ONLY:
                self.record.dropped[k or '(text)'] += 1
                continue
            if k == 'player' and self.battle_started:
                # The simulator names each seat once, before |start|. A later |player| line is the server's room bookkeeping
                # (a player leaving, rejoining or renaming), never a battle event.
                self.record.dropped['player(after start)'] += 1
                continue
            if line == '|start':
                self.battle_started = True
            if k in TIMER or (k == '-message' and 'inactiv' in line):
                self.record.timer_lines.append(line)
            kept.append(line)
        return tuple(kept)

    def _accept(self, lines, received_at):
        actor = self.actor
        actor.accept_owner_stream(battle_id=self.battle_id, owner=self.record.owner, generation=actor.generation,
                                  prefix_sha256=actor.prefix_sha256, lines=lines, received_at=received_at)

    async def feed(self, raw_lines: list[str], received_at: float) -> list[str]:
        """Feed one frame's lines; returns '/choose', '/forfeit' or '/leave' messages to send for this room."""
        if self.done:
            return []
        try:
            return await self._feed(raw_lines, received_at)
        except Refused as error:
            return self._refuse(error.cause, str(error))
        except Exception as error:   # any actor, parser or transport invariant: the game stops, recorded, never hangs
            return self._refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    async def _feed(self, raw_lines, received_at):
        lines = self._forwarded(raw_lines)
        if not lines:
            return []
        if not self.began:
            owner = self._owner_from(lines)
            if owner is None:
                self.held.append((lines, received_at))
                return []
            self.record.owner = owner
            self.actor.begin_game(battle_id=self.battle_id, owner=owner, seed=self.seed, stream_id=self.stream_id)
            self.began = True
            frames, self.held = self.held + [(lines, received_at)], []
            out = []
            for chunk, at in frames:
                out += await self._frame(chunk, at)
            return out
        return await self._frame(lines, received_at)

    async def _frame(self, lines, received_at):
        out = []
        errors = [line for line in lines if kind(line) == 'error']
        requests = [line for line in lines if line.startswith('|request|')]
        events = [line for line in lines if kind(line) not in NOT_EVENTS and line != '|']
        if self.tentative is not None:
            # A maybe-trapped switch awaits the server's answer. Until it comes, frames are held unfed: the actor must
            # reselect on the very snapshot it decided on, before any later line (a timer notice, the rejection itself)
            # reaches it.
            if errors:
                if not all(line in TRAPPED_CHOICE_ERRORS for line in errors):
                    raise Refused('server_error_line', ' '.join(errors)[:1000])
                self.trapped_seen = True
            if self.trapped_seen:
                self.held_tentative.append((lines, received_at))
                if not requests:
                    return []
                return await self._retry_trapped(requests[-1])
            if not events:
                self.held_tentative.append((lines, received_at))
                return []
            # A battle event before any rejection: the switch was accepted.
            _, choice, record = self.tentative
            self.tentative = None
            self.record.decisions.append(record)
            self.actor.confirm_choice(choice)
            for chunk, at in self.held_tentative:
                self._accept(chunk, at)
            self.held_tentative = []
        elif errors:
            raise Refused('server_error_line', ' '.join(errors)[:1000])
        elif events and self.awaiting_confirm is not None:
            if self.allow_trapped:
                self.actor.confirm_choice(self.awaiting_confirm)
            self.awaiting_confirm = None
        self._accept(lines, received_at)
        if requests:
            packet = _packet(requests[-1], self.record.owner)
            self.pending = (packet, received_at) if _actionable(packet) else None
        terminal = next((line for line in lines if _terminal(line)), None)
        if terminal is not None:
            return self._finish(terminal)
        if self.pending is not None and requests:
            out += await self._decide_pending(received_at)
        return out

    # ----- decisions -----
    def _decide(self, snapshot, rng):
        decision = self.actor.decide(snapshot, rng=rng)
        return decision, self.actor.choice(snapshot)

    async def _decide_pending(self, boundary_at):
        packet, _ = self.pending
        self.pending = None
        snapshot = self.actor.snapshot_boundary()
        rng = random.Random(f'{self.seed}:{self.record.owner}:{len(self.record.decisions)}')
        _, choice = await asyncio.to_thread(self.decide, snapshot, rng)
        sent = clock()
        record = DecisionRecord(turn=_turn(snapshot.lines), rqid=packet.get('rqid'), choice=choice,
                                received_at=boundary_at, sent_at=sent)
        if self.allow_trapped and self.actor.tentative_switch(snapshot):
            self.tentative = (snapshot, choice, record)
            self.record.tentative_switches += 1
        else:
            self.record.decisions.append(record)
            self.awaiting_confirm = choice
        return [self._choose(choice, packet.get('rqid'))]

    async def _retry_trapped(self, request_line):
        snapshot, _, first = self.tentative
        self.tentative, self.trapped_seen = None, False
        rng = random.Random(f'{self.seed}:{self.record.owner}:{len(self.record.decisions)}')
        def retry():
            self.actor.retry_trapped_switch(snapshot, rng=rng)
            return self.actor.choice(snapshot)
        choice = await asyncio.to_thread(retry)
        sent = clock()
        held, self.held_tentative = self.held_tentative, []
        for chunk, at in held:   # the rejection is now wire control only (the actor strips it from its features)
            self._accept(chunk, at)
        packet = _packet(request_line, self.record.owner)
        self.pending = None   # the re-request is answered by the reselected move, never decided again
        self.record.decisions.append(DecisionRecord(turn=first.turn, rqid=packet.get('rqid'), choice=choice,
                                                    received_at=first.received_at, sent_at=sent, retried=True))
        self.awaiting_confirm = choice
        return [self._choose(choice, packet.get('rqid'))]

    def _choose(self, choice, rqid):
        return f'{self.room}|/choose {choice}' + ('' if rqid is None else f'|{rqid}')

    # ----- end -----
    def _finish(self, terminal):
        self.record.terminal = terminal
        self.record.winner = terminal.split('|')[2] if kind(terminal) == 'win' else None
        self.record.status = 'COMPLETE'
        self._close()
        return [f'{self.room}|/leave']

    def _refuse(self, cause, detail):
        self.record.status, self.record.cause, self.record.detail = 'REFUSED', cause, detail
        self._close()
        return [f'{self.room}|/forfeit', f'{self.room}|/leave']

    def _close(self):
        self.done = True
        self.record.ended_at = clock()
        if self.began:
            try:
                self.actor.close_game()
            except Exception as error:
                self.record.detail = (self.record.detail or '') + f' close_game: {type(error).__name__}'


def _turn(lines) -> int | None:
    turn = None
    for line in lines:
        if line.startswith('|turn|'):
            try:
                turn = int(line.split('|')[2])
            except ValueError:
                pass
    return turn


class WebsocketOwningClient:
    """One websocket connection for one username, playing battles with one owning actor (one game at a time)."""

    def __init__(self, actor, *, username: str, websocket_url: str, battle_format: str = 'gen3randombattle',
                 challenge: str | None = None, games: int = 1, timer: bool = True, on_game: Callable | None = None,
                 stream_start: int = 1, decide: Callable | None = None, battle_tag: str | None = None):
        self.actor, self.username, self.url, self.format = actor, username, websocket_url, battle_format
        self.challenge, self.games, self.timer, self.on_game = challenge, games, timer, on_game
        self.stream_id, self.decide, self.battle_tag = stream_start, decide, battle_tag
        self.records: list[GameRecord] = []
        self.rooms: dict[str, OwningRoom] = {}
        self.ws = None
        self.named = asyncio.Event()
        self.finished = asyncio.Event()

    async def send(self, text: str):
        await self.ws.send(text)

    async def run(self, connect=None):
        if connect is None:
            import websockets
            connect = lambda url: websockets.connect(url, max_size=None, ping_interval=None)
        async with connect(self.url) as ws:
            self.ws = ws
            queue: asyncio.Queue = asyncio.Queue()

            async def reader():
                async for raw in ws:
                    await queue.put((raw, clock()))
                await queue.put(None)

            task = asyncio.create_task(reader())
            try:
                while not self.finished.is_set():
                    item = await queue.get()
                    if item is None:
                        break
                    await self.handle(*item)
            finally:
                task.cancel()

    async def handle(self, raw: str, received_at: float):
        room, lines = split_frame(raw)
        if not room.startswith('battle-'):
            for line in lines:
                await self._global(line)
            return
        battle = self.rooms.get(room)
        if battle is None:
            if len(self.records) >= self.games or any(not r.done for r in self.rooms.values()):
                return
            battle = self.rooms[room] = OwningRoom(self.actor, room=room, username=self.username,
                                                   stream_id=self.stream_id, decide=self.decide, battle_tag=self.battle_tag)
            self.stream_id += 1
            self.records.append(battle.record)
            if self.timer:
                await self.send(f'{room}|/timer on')
        await self._after(battle, battle.done, await battle.feed(lines, received_at))

    async def _after(self, battle, was_done, messages):
        for message in messages:
            await self.send(message)
        if battle.done and not was_done:
            if self.on_game is not None:
                self.on_game(battle.record)
            if len(self.records) >= self.games:
                self.finished.set()
            elif self.challenge is not None:
                await self._challenge()

    async def _global(self, line: str):
        parts = line.split('|')
        k = parts[1] if len(parts) > 1 else ''
        if k == 'challstr':
            await self.send(f'|/trn {self.username},0,')   # a local --no-security server accepts unsigned names
        elif k == 'updateuser' and len(parts) > 3 and parts[3] == '1' and to_id(parts[2]) == to_id(self.username):
            if not self.named.is_set():
                self.named.set()
                if self.challenge is not None:
                    await self._challenge()
        elif k == 'updatechallenges' and self.challenge is None and len(parts) > 2:
            try:
                data = json.loads(parts[2])
            except json.JSONDecodeError:
                return
            for challenger, fmt in (data.get('challengesFrom') or {}).items():
                if to_id(fmt) == to_id(self.format):
                    await self.send('|/utm null')
                    await self.send(f'|/accept {challenger}')
        elif k == 'pm' and self.challenge is None and len(parts) > 4 and parts[4].startswith('/challenge'):
            sender = parts[2]
            fmt = parts[4][len('/challenge'):].strip().split('|')[0]
            if to_id(fmt) == to_id(self.format):
                await self.send('|/utm null')
                await self.send(f'|/accept {to_id(sender)}')

    async def _challenge(self):
        await self.send('|/utm null')
        await self.send(f'|/challenge {self.challenge}, {self.format}')
