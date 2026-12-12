"""The owning live actor over a Showdown websocket, for LOCAL servers only. No public server, account or credential.

This is the websocket counterpart of the battle bridge's owning session (live_protocol_bridge.OwningWireSession with
foulplay_bridge's decision loop). The actor and its decisions are unchanged; only the transport is new. Everything it
does not support is refused loudly, with a named cause in the game record, never left silent.

**Local only (enforced).** The websocket host must be loopback (127.0.0.0/8 or ::1; the name `localhost` only if it
resolves to loopback addresses alone), checked before any socket opens. There is no override. Proxies from the
environment or system and HTTP redirects are disabled on the connection. The client then names itself with an unsigned
`/trn`, which only a server that waives login security (a local `--no-security` server) accepts; the client does not
check the server's mode, and no other login exists here.

**One battle per client.** The client plays exactly one `gen3randombattle` at a time against one named opponent: in
`challenge` mode it challenges that opponent (only when idle); in `accept` mode it accepts only that opponent's
`gen3randombattle` challenge, only when idle. Any other challenge is rejected; a second battle room, a room of another
format or an unexpected room is forfeited and left (`second_battle`, `unsupported_format`).

**Lines.** Each frame of the battle room is split into lines and fed to the actor as one chunk with its receipt time.
Room-only messages the simulator's player stream never carries (ROOM_ONLY: init, title, joins and leaves, chat, raw,
html) are dropped and counted. After `|start|`, a `|player|` line that only records a departure (an empty name) or a
rejoin under the seat's recorded name is dropped and counted; any other `|player|` line (a named replacement or
rename) is passed to the actor's parser, which decides. Timer notices are kept: they anchor the deadline fallback's
timer bank.

**Requests: one state machine per battle.**
- Every `|request|` must carry an integer rqid newer than every earlier one (else `rqid_missing` / `rqid_not_newer`).
  Team preview and other unsupported requests are refused (`unsupported_request`).
- Boundary rule, from real local captures: the server sends a turn's battle update first (also a mid-turn update cut
  at a faint or a Baton Pass), then the request in its own frame, then, with the battle timer on, the request's own
  `|inactive|Time left: …` notice. A request is acted on only after at least one battle event has been folded since the
  previous request, and with the timer on after its own notice. A request that arrives first is held until its update
  arrives (bounded, else `request_without_update`); a missing notice is waited for briefly, then the request is decided
  anyway and the wait is counted.
- At most one decision is outstanding. It runs off the event loop; frames that arrive meanwhile are held unfed, so the
  actor's snapshot never changes under it. If a newer request arrives during inference, the older choice is not sent
  (`superseded`, counted) and the newer one is decided.
- A watchdog bounds each decision: if inference has not finished by the deadline (from the request's timer notice,
  else a fixed allowance), the request's precomputed legal default is sent instead and recorded (`watchdog_default`).
- A request already answered is never answered again.

**Maybe-trapped switches.** A tentative switch is held open until the server answers. Frames are held unfed (bounded in
time and count). A battle event or a new request without an error means the switch was taken: it is confirmed and
the held frames are processed in order. A trapped rejection followed by its re-request: the re-request must be a
compatible move request (else `retry_incompatible`); the actor reselects among moves on the snapshot it decided on,
the held frames are fed (the rejection is then wire control only) and the reselected move is sent with the new rqid.
A terminal while held ends the game.

**Failures.** A reader error or end of stream always reaches the consumer and fails the open game (`disconnect` /
`reader_error`), as does a failed send (`send_failed`). There is no reconnect: a disconnect is a recorded loss. Bounds
close the connection with a cause: message size, queued frames, held frames, lines and sends per game (`flood`).

**Records.** Per wire send: kind (decision, retry, watchdog_default), rqid, choice, receipt of the request, decision
ready time and the time the send completed. Per game: outcome, cause, timer notices, dropped lines and counts.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import random
import re
import socket
import time
from typing import Any, Callable

from .live_protocol_actor import TRAPPED_CHOICE_ERRORS, _actionable, _packet, _terminal

clock = time.monotonic

FORMAT = 'gen3randombattle'
MAX_MESSAGE_BYTES = 1 << 20      # one websocket message; Showdown's largest battle frames are tens of kilobytes
MAX_QUEUED_FRAMES = 512          # received but not yet processed
MAX_HELD_FRAMES = 64             # held during a decision or a tentative switch
MAX_GAME_LINES = 50_000          # lines fed to the actor in one game
MAX_GAME_SENDS = 2_000           # choices sent in one game
UPDATE_WAIT_SECONDS = 2.0        # a request that arrived before its update
NOTICE_GRACE_SECONDS = 0.5       # a request's own timer notice, the server's next frame
HOLD_SECONDS = 420.0             # a tentative switch awaiting the server: longer than a turn's timer (300 s + 60 s grace)
DEFAULT_DECISION_SECONDS = 60.0  # decision watchdog without a timer notice
DEADLINE_RESERVE_SECONDS = 5.0   # the watchdog fires this long before the timer notice's limit
_TIME_LEFT = re.compile(r'^\|inactive\|Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?$')

# Messages a Showdown server adds to a battle room that the simulator's player stream never carries.
ROOM_ONLY = frozenset({
    'init', 'title', 'deinit', 'noinit', 'expire',
    'j', 'J', 'join', 'l', 'L', 'leave', 'n', 'N', 'name',
    'c', 'c:', 'chat', 'raw', 'html', 'uhtml', 'uhtmlchange', 'notify', 'tempnotify', 'popup', 'hidelines',
    'unlink', 'bigerror', 'chatmsg', 'chatmsg-raw', 'badge', 'controlshtml', 'fieldhtml', 'selectorhtml',
})
TIMER = frozenset({'inactive', 'inactiveoff'})
NOT_EVENTS = frozenset({'request', 'error', 't:'}) | TIMER


class Refused(Exception):
    """The client stops a game (or refuses a connection): cause is a short stable label, the message the detail."""

    def __init__(self, cause: str, message: str = ''):
        super().__init__(message or cause)
        self.cause = cause


class SendFailed(Exception):
    pass


def kind(line: str) -> str:
    parts = line.split('|')
    return parts[1] if len(parts) > 1 else ''


def to_id(value: str) -> str:
    return ''.join(c for c in value.lower() if c.isalnum())


def split_frame(raw: str) -> tuple[str, list[str]]:
    """(room id, lines) of one websocket frame; '' for global frames. Empty lines are dropped; a bare '|' is kept."""
    lines = raw.split('\n')
    if lines and lines[0].startswith('>'):
        return lines[0][1:].strip(), [line for line in lines[1:] if line]
    return '', [line for line in lines if line]


# ----- local only -----

def require_local(host: Any, what: str, *, resolve: Callable = socket.getaddrinfo) -> str:
    """`host` if it is this machine's loopback, else Refused('not_local'). A literal address must be loopback; the name
    `localhost` must resolve to loopback addresses only; no other name is accepted (and none is resolved)."""
    if type(host) is not str or not host:
        raise Refused('not_local', f'{what}: a loopback host is required')
    name = host.strip('[]').lower()
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        address = None
    if address is not None:
        if address.is_loopback:
            return host
        raise Refused('not_local', f'{what}: only a local server is allowed, not {host!r}')
    if name == 'localhost':
        try:
            found = {ipaddress.ip_address(info[4][0].split('%')[0]) for info in resolve(name, None)}
        except (OSError, ValueError) as error:
            raise Refused('not_local', f'{what}: localhost does not resolve ({type(error).__name__})') from None
        if found and all(a.is_loopback for a in found):
            return host
        raise Refused('not_local', f'{what}: localhost resolves to a non-loopback address')
    raise Refused('not_local', f'{what}: only a local server is allowed (loopback), not {host!r}')


def require_local_websocket(url: Any, *, resolve: Callable = socket.getaddrinfo) -> str:
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url) if type(url) is str else None
        hostname = None if parts is None else parts.hostname
    except ValueError:
        parts = hostname = None
    if parts is None or parts.scheme != 'ws' or hostname is None or parts.username or parts.password:
        raise Refused('not_local', 'a plain ws:// URL of a local server is required')
    require_local(hostname, 'websocket', resolve=resolve)
    return url


def local_connect(url: str):
    """websockets' client connection with proxies and redirects disabled and the message size bounded."""
    from websockets.asyncio.client import connect

    class NoRedirect(connect):
        def process_redirect(self, exc):
            return exc   # never follow a redirect

    return NoRedirect(url, **CONNECT_OPTIONS)


# proxy=None: no environment or system proxy; max_size: the largest message accepted (larger closes the connection).
CONNECT_OPTIONS = dict(proxy=None, max_size=MAX_MESSAGE_BYTES, max_queue=16, ping_interval=None, open_timeout=10)


# ----- records -----

@dataclass
class SendRecord:
    kind: str            # decision, retry or watchdog_default
    rqid: Any
    choice: str
    turn: int | None
    received_at: float   # receipt of the request's frame
    ready_at: float      # the choice (or default) was ready to send
    sent_at: float       # the websocket send completed

    def to_dict(self) -> dict:
        return dict(kind=self.kind, rqid=self.rqid, choice=self.choice, turn=self.turn,
                    ready_seconds=self.ready_at - self.received_at, send_seconds=self.sent_at - self.received_at)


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
    sends: list = field(default_factory=list)
    dropped: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)   # superseded, notice_timeouts, watchdog_defaults, tentative_switches, ...
    timer_lines: list = field(default_factory=list)
    started_at: float = field(default_factory=clock)
    ended_at: float | None = None

    def to_dict(self) -> dict:
        send = [s.sent_at - s.received_at for s in self.sends]
        return dict(room=self.room, username=self.username, owner=self.owner, status=self.status, winner=self.winner,
                    terminal=self.terminal, cause=self.cause, detail=self.detail, sends=[s.to_dict() for s in self.sends],
                    dropped=dict(sorted(self.dropped.items())), counts=dict(sorted(self.counts.items())),
                    timer_lines=self.timer_lines[-200:], max_send_seconds=max(send) if send else None,
                    seconds=None if self.ended_at is None else self.ended_at - self.started_at)


def _turn(lines) -> int | None:
    turn = None
    for line in lines:
        if line.startswith('|turn|'):
            try:
                turn = int(line.split('|')[2])
            except ValueError:
                pass
    return turn


def default_choice(packet: dict) -> str:
    """A legal choice for `packet` without the model: the first usable move, else the first legal switch."""
    from .showdown import _legal_action_mask
    from .live_protocol_actor import _request_targets
    mask = _legal_action_mask(packet)
    targets = _request_targets(packet)
    for action, ok in enumerate(mask):
        if ok:
            return f'move {action + 1}' if action < 4 else f'switch {targets[action - 4] + 1}'
    raise Refused('unsupported_request', 'no legal action in the request')


# ----- one battle -----

class BattleRoom:
    """One battle for one owning actor. Methods are called from one event loop; `send(text)` sends and returns the time
    the send completed."""

    def __init__(self, actor, *, room: str, username: str, stream_id: int, send: Callable, decide: Callable | None = None,
                 battle_tag: str | None = None, on_end: Callable | None = None):
        self.actor, self.room, self.username, self.stream_id = actor, room, username, stream_id
        self.send_text, self.on_end = send, on_end
        self.battle_id = room if battle_tag is None else f'{room}~{battle_tag}'
        self.record = GameRecord(room=room, username=username)
        self.decide = decide if decide is not None else self._decide
        self.allow_trapped = bool(getattr(actor, 'allow_maybe_trapped_switches', False))
        self.seed = int.from_bytes(hashlib.sha256(self.battle_id.encode()).digest()[:4], 'big')
        self.began = self.started = self.live = self.timer_on = self.done = False
        self.seat_names: dict[str, str] = {}
        self.held_start: list = []          # frames before the owner is known
        self.lines_fed = 0
        self.last_rqid = None
        self.answered: set = set()
        self.event_since_request = False
        self.pending = None                 # dict: packet, rqid, received_at, update, notice, limit
        self.wait_until = None              # deadline of the pending request's wait (update or notice)
        self.inflight = None                # dict: future, packet, rqid, received_at, snapshot, deadline, default, defaulted
        self.held: list = []                # frames received while a decision is in flight
        self.pending_default = None         # a request seen while a defaulted inference still runs
        self.awaiting_confirm = None
        self.tentative = None               # dict: snapshot, choice, rqid, held, rejected, until
        if FORMAT not in room.split('-'):
            raise Refused('unsupported_format', f'room {room} is not {FORMAT}')

    # ----- entry points -----
    async def feed(self, raw_lines, received_at):
        if self.done:
            return
        try:
            lines = self._forwarded(raw_lines)
            if not lines:
                return
            if self.inflight is not None:
                self._hold(self.held, lines, received_at)
                self._watch_held(lines, received_at)
                return
            await self._frame(lines, received_at)
        except Refused as error:
            await self.refuse(error.cause, str(error))
        except SendFailed as error:
            self.fail('send_failed', str(error))
        except Exception as error:   # any actor, parser or invariant failure: recorded, never silent
            await self.refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    def next_deadline(self):
        times = [t for t in (self.wait_until,
                             None if self.inflight is None or self.inflight['defaulted'] else self.inflight['deadline'],
                             None if self.tentative is None else self.tentative['until'],
                             None if self.pending_default is None else self.pending_default['deadline'])
                 if t is not None]
        return min(times) if times else None

    async def tick(self, now=None):
        """Act on expired waits: a request's update or notice, a decision watchdog, a tentative hold."""
        if self.done:
            return
        now = clock() if now is None else now
        try:
            if self.inflight is not None and not self.inflight['defaulted'] and now >= self.inflight['deadline']:
                await self._send_default(self.inflight)
            if self.pending_default is not None and now >= self.pending_default['deadline']:
                entry, self.pending_default = self.pending_default, None
                await self._send_default(entry)
            if self.tentative is not None and now >= self.tentative['until']:
                raise Refused('tentative_hold_timeout', 'no server answer to a tentative switch')
            if self.pending is not None and self.wait_until is not None and now >= self.wait_until:
                if not self.pending['update']:
                    raise Refused('request_without_update', f"request {self.pending['rqid']} without its battle update")
                self.record.counts['notice_timeouts'] += 1
                await self._start_decision()
        except Refused as error:
            await self.refuse(error.cause, str(error))
        except SendFailed as error:
            self.fail('send_failed', str(error))
        except Exception as error:
            await self.refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    async def decision_done(self):
        """The in-flight inference finished (its future is done)."""
        if self.done:
            return
        try:
            await self._decision_done()
        except Refused as error:
            await self.refuse(error.cause, str(error))
        except SendFailed as error:
            self.fail('send_failed', str(error))
        except Exception as error:
            await self.refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    def future(self):
        return None if self.inflight is None else self.inflight['future']

    # ----- lines -----
    def _forwarded(self, lines):
        kept = []
        for line in lines:
            k = kind(line)
            if not line.startswith('|') or k in ROOM_ONLY:
                self.record.dropped[k or '(text)'] += 1
                continue
            if k == 'player':
                parts = line.split('|')
                seat = parts[2] if len(parts) > 2 else ''
                name = parts[3] if len(parts) > 3 else ''
                if not self.started:
                    if seat in ('p1', 'p2') and name:
                        self.seat_names.setdefault(seat, name)
                elif seat in ('p1', 'p2') and (name == '' or to_id(name) == to_id(self.seat_names.get(seat, ''))):
                    # The simulator names each seat once, before |start|. After it, the server records a player leaving
                    # (an empty name) or rejoining under the same name: room bookkeeping, not a battle event.
                    self.record.dropped['player(departure or rejoin)'] += 1
                    continue
                # Any other |player| line (a named replacement or rename) goes to the actor's parser, which decides.
            if line == '|start':
                self.started = True
            if k in TIMER or (k == '-message' and 'inactiv' in line):
                if len(self.record.timer_lines) < 2_000:
                    self.record.timer_lines.append(line)
            if line.startswith(('|inactive|Battle timer is ON', '|inactive|Time left:')):
                self.timer_on = True
            kept.append(line)
        return tuple(kept)

    def _hold(self, held, lines, received_at):
        if len(held) >= MAX_HELD_FRAMES:
            raise Refused('flood', 'too many frames held')
        held.append((lines, received_at))

    def _accept(self, lines, received_at):
        self.lines_fed += len(lines)
        if self.lines_fed > MAX_GAME_LINES:
            raise Refused('flood', 'too many lines in one game')
        actor = self.actor
        actor.accept_owner_stream(battle_id=self.battle_id, owner=self.record.owner, generation=actor.generation,
                                  prefix_sha256=actor.prefix_sha256, lines=lines, received_at=received_at)

    def _owner_from(self, lines):
        for line in lines:
            if line.startswith('|request|'):
                try:
                    side = json.loads(line[len('|request|'):]).get('side') or {}
                except ValueError:
                    continue
                if side.get('id') in ('p1', 'p2'):
                    return side['id']
        for seat, name in self.seat_names.items():
            if to_id(name) == to_id(self.username):
                return seat
        return None

    def _check_request(self, line):
        packet = _packet(line, self.record.owner)
        rqid = packet.get('rqid')
        if type(rqid) is not int:
            raise Refused('rqid_missing', 'a request without an integer rqid')
        if self.last_rqid is not None and rqid <= self.last_rqid:
            raise Refused('rqid_not_newer', f'request rqid {rqid} after {self.last_rqid}')
        if packet.get('teamPreview'):
            raise Refused('unsupported_request', 'team preview is not supported')
        self.last_rqid = rqid
        return packet

    # ----- frames -----
    async def _frame(self, lines, received_at):
        if not self.began:
            if self._owner_from(lines) is None:
                self._hold(self.held_start, lines, received_at)
                return
            self.record.owner = self._owner_from(lines)
            self.actor.begin_game(battle_id=self.battle_id, owner=self.record.owner, seed=self.seed, stream_id=self.stream_id)
            self.began = True
            frames, self.held_start = self.held_start + [(lines, received_at)], []
            for chunk, at in frames:
                if self.done:
                    return
                await self._process(chunk, at)
            return
        if self.tentative is not None:
            await self._tentative_frame(lines, received_at)
            return
        await self._process(lines, received_at)

    async def _process(self, lines, received_at):
        """One frame, with no decision in flight and no tentative switch open."""
        if self.inflight is not None:
            self._hold(self.held, lines, received_at)
            return
        if self.tentative is not None:
            await self._tentative_frame(lines, received_at)
            return
        errors = [line for line in lines if kind(line) == 'error']
        if errors:
            raise Refused('server_error_line', ' '.join(errors)[:1000])
        requests = [(i, line) for i, line in enumerate(lines) if line.startswith('|request|')]
        events = []   # battle events: lines after |start| other than requests, errors, timer notices and separators
        for i, line in enumerate(lines):
            if line == '|start':
                self.live = True
            elif self.live and kind(line) not in NOT_EVENTS and line != '|':
                events.append(i)
        if events and self.awaiting_confirm is not None:
            if self.allow_trapped:
                self.actor.confirm_choice(self.awaiting_confirm)
            self.awaiting_confirm = None
        packets = [(i, self._check_request(line)) for i, line in requests]
        self._accept(lines, received_at)
        terminal = next((line for line in lines if _terminal(line)), None)
        if terminal is not None:
            await self._finish(terminal)
            return
        if packets:
            i, packet = packets[-1]
            update = self.event_since_request or any(e < i for e in events)
            self.event_since_request = any(e > i for e in events)
            notice = any(line.startswith('|inactive|Time left:') for line in lines[i + 1:])
            self.pending = None
            self.wait_until = None
            if _actionable(packet) and packet['rqid'] not in self.answered:
                self.pending = dict(packet=packet, rqid=packet['rqid'], received_at=received_at, update=update,
                                    notice=notice, limit=self._limit(lines[i + 1:], received_at))
        else:
            if events:
                self.event_since_request = True
            if self.pending is not None:
                if events:
                    self.pending['update'] = True
                if any(line.startswith('|inactive|Time left:') for line in lines):
                    self.pending['notice'] = True
                    self.pending['limit'] = self._limit(lines, received_at) or self.pending['limit']
        await self._maybe_decide()

    def _limit(self, lines, received_at):
        for line in lines:
            match = _TIME_LEFT.fullmatch(line)
            if match:
                turn, bank, grace = (int(x or 0) for x in match.groups())
                return received_at + min(turn, bank + grace)
        return None

    async def _maybe_decide(self):
        p = self.pending
        if p is None:
            self.wait_until = None
            return
        # Waits run from when the request was processed, not received: a busy consumer must not expire them early.
        if not p['update']:
            if p.get('waiting') != 'update':
                p['waiting'], self.wait_until = 'update', clock() + UPDATE_WAIT_SECONDS
            return
        if self.timer_on and not p['notice']:
            if p.get('waiting') != 'notice':
                p['waiting'], self.wait_until = 'notice', clock() + NOTICE_GRACE_SECONDS
            return
        await self._start_decision()

    # ----- decisions -----
    def _decide(self, snapshot, rng):
        self.actor.decide(snapshot, rng=rng)
        return self.actor.choice(snapshot)

    async def _start_decision(self):
        p, self.pending, self.wait_until = self.pending, None, None
        snapshot = self.actor.snapshot_boundary()
        rng = random.Random(f'{self.seed}:{self.record.owner}:{p["rqid"]}')
        limit = p['limit']
        deadline = (limit - DEADLINE_RESERVE_SECONDS) if limit is not None else p['received_at'] + DEFAULT_DECISION_SECONDS
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, self.decide, snapshot, rng)
        self.inflight = dict(future=future, packet=p['packet'], rqid=p['rqid'], received_at=p['received_at'],
                             snapshot=snapshot, deadline=deadline, default=default_choice(p['packet']), defaulted=False,
                             turn=_turn(snapshot.lines))

    async def _send(self, kind_, entry, choice, ready_at):
        if len(self.record.sends) >= MAX_GAME_SENDS:
            raise Refused('flood', 'too many sends in one game')
        text = f'{self.room}|/choose {choice}|{entry["rqid"]}'
        try:
            sent_at = await self.send_text(text)
        except Exception as error:
            raise SendFailed(f'{type(error).__name__}: {error}') from None
        self.answered.add(entry['rqid'])
        self.record.sends.append(SendRecord(kind=kind_, rqid=entry['rqid'], choice=choice, turn=entry.get('turn'),
                                            received_at=entry['received_at'], ready_at=ready_at, sent_at=sent_at))

    async def _send_default(self, entry):
        entry['defaulted'] = True
        self.record.counts['watchdog_defaults'] += 1
        await self._send('watchdog_default', entry, entry['default'], clock())

    def _watch_held(self, lines, received_at):
        """A request arriving while a defaulted inference still runs gets a watchdog of its own: answered by its default at
        its deadline unless the actor is free in time. (Its rqid is checked when the held frame is processed.)"""
        if self.inflight is None or not self.inflight['defaulted']:
            return
        for line in lines:
            if line.startswith('|request|'):
                packet = _packet(line, self.record.owner)
                if _actionable(packet) and type(packet.get('rqid')) is int and packet['rqid'] not in self.answered:
                    limit = self._limit(lines, received_at)
                    self.pending_default = dict(rqid=packet['rqid'], received_at=received_at, default=default_choice(packet),
                                                deadline=(limit - DEADLINE_RESERVE_SECONDS) if limit else received_at + DEFAULT_DECISION_SECONDS,
                                                defaulted=False, turn=None)

    async def _decision_done(self):
        entry, self.inflight = self.inflight, None
        choice = entry['future'].result()   # an inference error raises here: recorded as actor_error
        ready = clock()
        if entry['defaulted']:
            self.record.counts['late_decisions'] += 1   # the default already answered this request
            await self._release_held()
            return
        newer = [line for lines, _ in self.held for line in lines if line.startswith('|request|')]
        if newer:
            self.record.counts['superseded'] += 1      # a newer request arrived during inference: never send the older
            await self._release_held()
            return
        tentative = self.allow_trapped and self.actor.tentative_switch(entry['snapshot'])
        await self._send('decision', entry, choice, ready)
        if tentative:
            self.record.counts['tentative_switches'] += 1
            self.tentative = dict(snapshot=entry['snapshot'], choice=choice, entry=entry, held=[], rejected=False,
                                  until=clock() + HOLD_SECONDS)
        else:
            self.awaiting_confirm = choice
        await self._release_held()

    async def _release_held(self):
        held, self.held = self.held, []
        self.pending_default = None   # the actor is free: a held request not yet defaulted is decided normally below
        for lines, at in held:
            if self.done:
                return
            await self._frame(lines, at)

    # ----- tentative switch -----
    async def _tentative_frame(self, lines, received_at):
        t = self.tentative
        self._hold(t['held'], lines, received_at)
        errors = [line for line in lines if kind(line) == 'error']
        if errors:
            if not all(line in TRAPPED_CHOICE_ERRORS for line in errors) or t['rejected']:
                raise Refused('server_error_line', ' '.join(errors)[:1000])
            t['rejected'] = True
        requests = [line for line in lines if line.startswith('|request|')]
        terminal = next((line for line in lines if _terminal(line)), None)
        if t['rejected']:
            if terminal is not None:
                await self._finish(terminal)   # the game ended before the re-request: nothing to answer
                return
            if requests:
                await self._retry(requests[-1])
            return
        events = [line for line in lines if kind(line) not in NOT_EVENTS and line != '|']
        if events or requests or terminal is not None:
            # No rejection: the switch was taken. Confirm it, then process the held frames in order.
            self.tentative = None
            if self.allow_trapped:
                self.actor.confirm_choice(t['choice'])
            for chunk, at in t['held']:
                if self.done:
                    return
                await self._process(chunk, at)

    async def _retry(self, request_line):
        t = self.tentative
        packet = self._check_request(request_line)
        if not _actionable(packet) or packet.get('forceSwitch') or not packet.get('active'):
            raise Refused('retry_incompatible', 'the re-request after a trapped rejection is not a move request')
        received = t['held'][-1][1]
        loop = asyncio.get_running_loop()
        def retry():
            self.actor.retry_trapped_switch(t['snapshot'], rng=random.Random(f'{self.seed}:{self.record.owner}:{packet["rqid"]}'))
            return self.actor.choice(t['snapshot'])
        choice = await loop.run_in_executor(None, retry)
        ready = clock()
        from .showdown import _legal_action_mask
        index = int(choice.split()[1]) - 1 if choice.startswith('move ') else -1
        if not (0 <= index < 4 and _legal_action_mask(packet)[index]):
            raise Refused('retry_incompatible', f'reselected {choice} is not legal in the re-request')
        self.tentative = None
        for chunk, at in t['held']:   # the rejection is now wire control only (the actor strips it from its features)
            self._accept(chunk, at)
        entry = dict(rqid=packet['rqid'], received_at=received, turn=t['entry']['turn'])
        await self._send('retry', entry, choice, ready)
        self.awaiting_confirm = choice
        self.event_since_request = False

    # ----- end -----
    async def _finish(self, terminal):
        self.record.terminal = terminal
        self.record.winner = terminal.split('|')[2] if kind(terminal) == 'win' else None
        self.record.status = 'COMPLETE'
        self._close()
        await self._quiet_send(f'{self.room}|/leave')

    async def refuse(self, cause, detail=''):
        if self.done:
            return
        self.record.status, self.record.cause, self.record.detail = 'REFUSED', cause, detail[:1000]
        self._close()
        await self._quiet_send(f'{self.room}|/forfeit')
        await self._quiet_send(f'{self.room}|/leave')

    def fail(self, cause, detail=''):
        if self.done:
            return
        self.record.status, self.record.cause, self.record.detail = 'FAILED', cause, detail[:1000]
        self._close()

    async def _quiet_send(self, text):
        try:
            await self.send_text(text)
        except Exception:
            pass   # the game is already recorded; a closed connection cannot take its courtesy messages

    def _close(self):
        self.done = True
        self.record.ended_at = clock()
        running = self.inflight is not None and not self.inflight['future'].done()
        future = None if self.inflight is None else self.inflight['future']
        self.inflight = self.pending = self.tentative = self.pending_default = None
        if self.began:
            if running:   # the actor is still inside an inference: close it once that returns, never under it
                self.closing = future
                future.add_done_callback(lambda _: self._close_actor())
            else:
                self._close_actor()
        if self.on_end is not None:
            self.on_end(self)

    closing = None

    def _close_actor(self):
        try:
            self.actor.close_game()
        except Exception as error:
            self.record.detail = (self.record.detail or '') + f' close_game: {type(error).__name__}'


# ----- the connection -----

class WebsocketOwningClient:
    """One websocket connection for one username playing one battle at a time with one owning actor, against one named
    opponent, on a LOCAL server."""

    def __init__(self, actor, *, username: str, websocket_url: str, opponent: str, mode: str, games: int = 1,
                 timer: bool = True, on_game: Callable | None = None, stream_start: int = 1, decide: Callable | None = None,
                 battle_tag: str | None = None, resolve: Callable = socket.getaddrinfo):
        if mode not in ('challenge', 'accept'):
            raise ValueError("mode is 'challenge' or 'accept'")
        if type(opponent) is not str or not to_id(opponent) or type(games) is not int or games < 1:
            raise ValueError('a named opponent and a positive game count are required')
        self.url = require_local_websocket(websocket_url, resolve=resolve)
        self.actor, self.username, self.opponent, self.mode = actor, username, opponent, mode
        self.games, self.timer, self.on_game, self.stream_id = games, timer, on_game, stream_start
        self.decide, self.battle_tag = decide, battle_tag
        self.records: list[GameRecord] = []
        self.room: BattleRoom | None = None
        self.expecting = False        # a challenge was sent or accepted and its room has not opened yet
        self.named = asyncio.Event()
        self.finished = asyncio.Event()
        self.ws = None
        self.refusals: Counter = Counter()   # connection-level refusals (rejected challenges, foreign rooms)
        self.refused_rooms: set = set()
        self.stop_cause = None

    @property
    def idle(self):
        return (self.room is None or self.room.done) and not self.expecting

    async def send(self, text: str) -> float:
        await self.ws.send(text)
        return clock()

    async def run(self, connect: Callable | None = None):
        connect = local_connect if connect is None else connect
        async with connect(self.url) as ws:
            self.ws = ws
            queue: asyncio.Queue = asyncio.Queue(MAX_QUEUED_FRAMES)
            ended = asyncio.Event()

            async def reader():
                try:
                    async for raw in ws:
                        if not isinstance(raw, str):
                            self.stop_cause = ('reader_error', 'a binary message')
                            return
                        try:
                            queue.put_nowait((raw, clock()))
                        except asyncio.QueueFull:
                            self.stop_cause = ('flood', 'too many frames queued')
                            return
                    self.stop_cause = self.stop_cause or ('disconnect', 'the server closed the connection')
                except BaseException as error:   # noqa: BLE001 - every reader end reaches the consumer
                    self.stop_cause = ('reader_error', f'{type(error).__name__}: {error}'[:500])
                    if isinstance(error, asyncio.CancelledError):
                        raise
                finally:
                    ended.set()

            task = asyncio.create_task(reader())
            try:
                await self._consume(queue, ended)
            finally:
                task.cancel()
                if self.room is not None and not self.room.done:
                    cause, detail = self.stop_cause or ('disconnect', 'the client stopped')
                    self.room.fail(cause, detail)

    async def _consume(self, queue, ended):
        get = asyncio.ensure_future(queue.get())
        end = asyncio.ensure_future(ended.wait())
        try:
            while not self.finished.is_set():
                room = self.room if self.room is not None and not self.room.done else None
                waiters = {get, end}
                future = None if room is None else room.future()
                if future is not None:
                    waiters.add(future)
                deadline = None if room is None else room.next_deadline()
                timeout = None if deadline is None else max(0., deadline - clock())
                done, _ = await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if get in done:
                    raw, at = get.result()
                    get = asyncio.ensure_future(queue.get())
                    await self.handle(raw, at)
                elif end in done and queue.empty():
                    if self.room is not None and not self.room.done:
                        cause, detail = self.stop_cause or ('disconnect', 'the server closed the connection')
                        self.room.fail(cause, detail)
                    return
                room = self.room if self.room is not None and not self.room.done else None
                if room is not None and room.future() is not None and room.future().done():
                    await room.decision_done()
                if room is not None and queue.empty():   # frames already received are processed before any wait expires
                    await room.tick()
        finally:
            get.cancel()
            end.cancel()

    async def handle(self, raw: str, received_at: float):
        room_id, lines = split_frame(raw)
        if not room_id.startswith('battle-'):
            for line in lines:
                await self._global(line)
            return
        if self.room is not None and self.room.room == room_id:
            if not self.room.done:
                await self.room.feed(lines, received_at)
            return
        active = self.room is not None and not self.room.done
        if active or not self.expecting or (self.room is not None and self.room.closing is not None
                                            and not self.room.closing.done()):
            # A room this client did not ask for, or a second battle: forfeit and leave it, recorded.
            if room_id not in self.refused_rooms:
                self.refused_rooms.add(room_id)
                self.refusals['second_battle'] += 1
                await self._courtesy(f'{room_id}|/forfeit')
                await self._courtesy(f'{room_id}|/leave')
            return
        self.expecting = False
        try:
            self.room = BattleRoom(self.actor, room=room_id, username=self.username, stream_id=self.stream_id,
                                   send=self.send, decide=self.decide, battle_tag=self.battle_tag, on_end=self._ended)
        except Refused as error:
            self.refusals[error.cause] += 1
            await self._courtesy(f'{room_id}|/forfeit')
            await self._courtesy(f'{room_id}|/leave')
            return
        self.stream_id += 1
        self.records.append(self.room.record)
        if self.timer:
            await self._courtesy(f'{room_id}|/timer on')
        await self.room.feed(lines, received_at)

    async def _courtesy(self, text):
        try:
            await self.send(text)
        except Exception:
            pass

    def _ended(self, room):
        if self.on_game is not None:
            self.on_game(room.record)
        if len(self.records) >= self.games:
            self.finished.set()
        elif self.mode == 'challenge':
            asyncio.get_running_loop().create_task(self._challenge())

    async def _global(self, line: str):
        parts = line.split('|')
        k = parts[1] if len(parts) > 1 else ''
        if k == 'challstr':
            await self.send(f'|/trn {self.username},0,')   # unsigned: accepted only by a server that waives login security
        elif k == 'updateuser' and len(parts) > 3 and parts[3] == '1' and to_id(parts[2]) == to_id(self.username):
            if not self.named.is_set():
                self.named.set()
                if self.mode == 'challenge':
                    await self._challenge()
        elif k == 'updatechallenges' and len(parts) > 2:
            try:
                data = json.loads(parts[2])
            except json.JSONDecodeError:
                return
            for challenger, fmt in sorted((data.get('challengesFrom') or {}).items()):
                await self._incoming(challenger, fmt)
        elif k == 'pm' and len(parts) > 4 and parts[4].startswith('/challenge') and to_id(parts[3]) == to_id(self.username):
            fmt = parts[4][len('/challenge'):].strip().split('|')[0]
            await self._incoming(parts[2], fmt)

    async def _incoming(self, challenger, fmt):
        if to_id(challenger) == to_id(self.username):
            return
        if (self.mode == 'accept' and self.idle and len(self.records) < self.games and to_id(challenger) == to_id(self.opponent)
                and to_id(fmt) == FORMAT):
            self.expecting = True
            await self.send('|/utm null')
            await self.send(f'|/accept {to_id(challenger)}')
        elif not (self.expecting and to_id(challenger) == to_id(self.opponent)):
            self.refusals['challenge_rejected'] += 1
            await self._courtesy(f'|/reject {to_id(challenger)}')

    async def _challenge(self):
        if self.mode != 'challenge' or not self.idle or len(self.records) >= self.games:
            return
        self.expecting = True
        await self.send('|/utm null')
        await self.send(f'|/challenge {to_id(self.opponent)}, {FORMAT}')
