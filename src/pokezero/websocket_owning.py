"""The owning live actor over a Showdown websocket, for LOCAL servers only. No public server, account or credential.

The websocket counterpart of the battle bridge's owning session: the actor and its decisions are unchanged; only the
transport is new. It is built as one machine with one way out:

- **One dial boundary.** `WebsocketOwningClient.run()` takes no connector. It resolves the URL's host once itself
  (a literal address, or `localhost`; no other name), requires every answer to be loopback (127.0.0.0/8 or ::1, an
  IPv4-mapped form only if its IPv4 address is loopback), and opens the TCP socket to that NUMERIC address itself; the
  websocket handshake then runs on that socket, so nothing re-resolves, no proxy is used and no redirect is followed.
  Only plain `ws://` without any userinfo is accepted. There is no option to connect anywhere else.
- **One battle.** One `gen3randombattle` at a time against one named opponent, in an explicit `challenge` or `accept`
  mode, only when idle. Before the first request, the room's `|player|` lines must name this client and that opponent,
  else the client leaves. Forfeit and leave are sent only for the room this client joined; frames for other rooms are
  counted and ignored, and too many close the connection. An actor with maybe-trapped switches enabled is refused (that
  path is not supported by this transport yet).
- **One current request.** Each `|request|` is checked when its frame arrives: its rqid must be an integer greater than
  every earlier one (else the game is refused before anything can be sent); team preview is refused. It becomes the
  current request; any earlier outstanding inference is superseded. A wait request or a terminal clears it.
- **One update boundary.** A request is acted on only if at least one battle event was received since the previous
  request (the flag resets at every request). Real local captures always send the update first; a request without one
  is refused (`request_without_update`). Documented limit: the client trusts the server to deliver a complete update
  before the request, as observed; it cannot detect an update split across frames.
- **One deadline** per current request: from its timer notice when the battle timer is on (`|inactive|Time left: …`,
  normally the server's next frame; a later notice updates it; `|inactiveoff|` turns the timer off), else a fixed cap.
  With the timer on, inference starts once the notice is in (or after a short grace, counted).
- **One outbox.** Every choice, the model's or the watchdog's precomputed legal default, goes through one function that
  sends only for the joined, running room, for the current request's rqid, if that request is actionable and not yet
  answered; anything else is dropped and counted. At the deadline the default goes out; an inference that completes
  later is discarded. Every send has a timeout; a failed or timed-out send of any kind fails the game with a cause.
- **One loop.** Each iteration drains and processes every frame already received, then a completed inference, then the
  deadlines, then waits on the next frame, the inference and the next deadline together. The loop never awaits an
  inference or holds a decision inline. While an inference runs, frames are scanned at once (requests, notices,
  terminals) but fed to the actor only after it returns, so the actor's snapshot never changes under a decision.
- **Failures and bounds.** A reader error or end of stream fails the game (`reader_error`, `disconnect`); there is no
  reconnect. The actor is closed on every exit. Message size, queued frames, held frames, lines per game (dropped lines
  included), sends per game and unknown-room frames are bounded (`flood`). Counters use a fixed set of keys.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import random
import re
import socket
import time
from typing import Any, Callable

from .live_protocol_actor import _actionable, _packet, _terminal

FORMAT = 'gen3randombattle'
MAX_MESSAGE_BYTES = 1 << 20      # one websocket message
MAX_QUEUED_FRAMES = 512          # received, not yet processed
MAX_HELD_FRAMES = 64             # received during an inference, not yet fed to the actor
MAX_GAME_LINES = 50_000          # lines per game, dropped lines included
MAX_GAME_SENDS = 2_000           # choices sent per game
MAX_UNKNOWN_FRAMES = 200         # frames for rooms this client did not join, per connection
NOTICE_GRACE_SECONDS = 0.5       # a request's own timer notice, normally the server's next frame
DECISION_CAP_SECONDS = 60.0      # deadline without a timer notice
DEADLINE_RESERVE_SECONDS = 5.0   # the default goes out this long before the notice's limit
SEND_TIMEOUT_SECONDS = 5.0
POLL_SECONDS = 0.25              # the loop's longest wait between checks of its deadlines
_TIME_LEFT = re.compile(r'^\|inactive\|Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?$')

# Messages a Showdown server adds to a battle room that the simulator's player stream never carries.
ROOM_ONLY = frozenset({
    'init', 'title', 'deinit', 'noinit', 'expire',
    'j', 'J', 'join', 'l', 'L', 'leave', 'n', 'N', 'name',
    'c', 'c:', 'chat', 'raw', 'html', 'uhtml', 'uhtmlchange', 'notify', 'tempnotify', 'popup', 'hidelines',
    'unlink', 'bigerror', 'chatmsg', 'chatmsg-raw', 'badge', 'controlshtml', 'fieldhtml', 'selectorhtml',
})
DROPPED_KEYS = frozenset(ROOM_ONLY | {'player(departure or rejoin)', '(text)'})
NOT_EVENTS = frozenset({'request', 'error', 't:', 'inactive', 'inactiveoff'})


class Refused(Exception):
    """The client stops a game or refuses a connection: cause is a short stable label."""

    def __init__(self, cause: str, message: str = ''):
        super().__init__(message or cause)
        self.cause = cause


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


# ----- the dial boundary -----

def _loopback(address) -> bool:
    mapped = getattr(address, 'ipv4_mapped', None)
    return (mapped.is_loopback if mapped is not None else address.is_loopback)


def local_endpoint(url: Any, *, resolve: Callable = socket.getaddrinfo) -> tuple[str, int, str, str]:
    """(numeric loopback address, port, path, the URL to handshake with) for a plain ws:// URL of a local server, or
    Refused('not_local'). The host is resolved here once: a literal address must be loopback; the name `localhost`
    must resolve to loopback addresses only; no other name is accepted (and none is resolved)."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url) if type(url) is str else None
        host, port = (None, None) if parts is None else (parts.hostname, parts.port)
    except ValueError:
        parts = host = port = None
    if parts is None or parts.scheme != 'ws' or host is None or '@' in (parts.netloc or ''):
        raise Refused('not_local', 'a plain ws:// URL of a local server, without userinfo, is required')
    port = 80 if port is None else port
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        found = [literal]
    elif host.lower() == 'localhost':
        try:
            found = [ipaddress.ip_address(info[4][0].split('%')[0]) for info in resolve('localhost', port, type=socket.SOCK_STREAM)]
        except (OSError, ValueError) as error:
            raise Refused('not_local', f'localhost does not resolve ({type(error).__name__})') from None
    else:
        raise Refused('not_local', f'only a local server is allowed (loopback), not {host!r}')
    if not found or not all(_loopback(a) for a in found):
        raise Refused('not_local', f'{host!r} is not loopback')
    address = found[0]
    numeric = str(address.ipv4_mapped or address) if getattr(address, 'ipv4_mapped', None) else str(address)
    netloc = f'[{numeric}]:{port}' if ':' in numeric else f'{numeric}:{port}'
    path = (parts.path or '/') + (f'?{parts.query}' if parts.query else '')
    return numeric, port, path, f'ws://{netloc}{path}'


async def _open_websocket(numeric: str, port: int, uri: str):
    """The real dial: a TCP socket to the checked numeric address, then the websocket handshake on it (no re-resolve,
    no proxy, no redirect), with the message size bounded."""
    from websockets.asyncio.client import connect
    family = socket.AF_INET6 if ':' in numeric else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setblocking(False)
    try:
        await asyncio.wait_for(asyncio.get_running_loop().sock_connect(sock, (numeric, port)), 10)
    except BaseException:
        sock.close()
        raise

    class NoRedirect(connect):
        def process_redirect(self, exc):
            return exc

    return await NoRedirect(uri, sock=sock, **CONNECT_OPTIONS)


CONNECT_OPTIONS = dict(proxy=None, max_size=MAX_MESSAGE_BYTES, max_queue=16, ping_interval=None, open_timeout=10)


# ----- records -----

@dataclass
class SendRecord:
    kind: str            # decision or watchdog_default
    rqid: int
    choice: str
    turn: int | None
    received_at: float   # the request's frame was received
    started_at: float | None   # its inference started (None for a default without one)
    ready_at: float      # the choice was ready
    sent_at: float       # the websocket send completed

    def to_dict(self) -> dict:
        return dict(kind=self.kind, rqid=self.rqid, choice=self.choice, turn=self.turn,
                    wait_seconds=None if self.started_at is None else self.started_at - self.received_at,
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
    dropped: Counter = field(default_factory=Counter)   # keys from DROPPED_KEYS
    counts: Counter = field(default_factory=Counter)    # superseded, late, notice_timeouts, outbox_drops, ...
    timer_lines: int = 0
    started_at: float = 0.
    ended_at: float | None = None

    def to_dict(self) -> dict:
        send = [s.sent_at - s.received_at for s in self.sends]
        return dict(room=self.room, username=self.username, owner=self.owner, status=self.status, winner=self.winner,
                    terminal=self.terminal, cause=self.cause, detail=self.detail, sends=[s.to_dict() for s in self.sends],
                    dropped=dict(sorted(self.dropped.items())), counts=dict(sorted(self.counts.items())),
                    timer_lines=self.timer_lines, max_send_seconds=max(send) if send else None,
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
    targets = _request_targets(packet)
    for action, ok in enumerate(_legal_action_mask(packet)):
        if ok:
            return f'move {action + 1}' if action < 4 else f'switch {targets[action - 4] + 1}'
    raise Refused('unsupported_request', 'no legal action in the request')


# ----- the client -----

class WebsocketOwningClient:
    """One websocket connection for one username playing one battle at a time with one owning actor, against one named
    opponent, on a LOCAL server. Public entry point: run()."""

    def __init__(self, actor, *, username: str, websocket_url: str, opponent: str, mode: str, games: int = 1,
                 timer: bool = True, on_game: Callable | None = None, stream_start: int = 1, decide: Callable | None = None,
                 battle_tag: str | None = None, clock: Callable = time.monotonic, resolve: Callable = socket.getaddrinfo,
                 decision_cap: float = DECISION_CAP_SECONDS, poll: float = POLL_SECONDS):
        if mode not in ('challenge', 'accept'):
            raise ValueError("mode is 'challenge' or 'accept'")
        if type(username) is not str or not to_id(username) or type(opponent) is not str or not to_id(opponent):
            raise ValueError('a username and a named opponent are required')
        if type(games) is not int or games < 1:
            raise ValueError('a positive game count is required')
        if getattr(actor, 'allow_maybe_trapped_switches', False):
            raise ValueError('maybe-trapped switches are not supported by this transport: build the actor without them')
        self.endpoint = local_endpoint(websocket_url, resolve=resolve)
        self.url, self.resolve = websocket_url, resolve
        self.actor, self.username, self.opponent, self.mode = actor, username, opponent, mode
        self.games, self.timer, self.on_game, self.stream_id = games, timer, on_game, stream_start
        self.decide_fn, self.battle_tag, self.clock = decide, battle_tag, clock
        self.decision_cap, self.poll = decision_cap, poll
        self.records: list[GameRecord] = []
        self.refusals: Counter = Counter()      # connection-level: challenge_rejected, unknown_room_frames, ...
        self.stop_cause = None
        self.finished = False
        self.named = False
        self.expecting = False
        self.want_challenge = False
        self.game = None                         # the one joined room's state (a dict), or None
        self.ws = None
        self.executor = ThreadPoolExecutor(1, thread_name_prefix='websocket-owning')

    # ----- entry -----
    async def run(self):
        """Play on the local server at the URL given at construction, until `games` have been recorded or the
        connection ends."""
        await self._run(_open_websocket)

    async def _run(self, opener):
        numeric, port, path, uri = local_endpoint(self.url, resolve=self.resolve)   # re-checked at the dial itself
        ws = await opener(numeric, port, uri)
        self.ws = ws
        queue: asyncio.Queue = asyncio.Queue(MAX_QUEUED_FRAMES)
        ended = asyncio.Event()
        reader = asyncio.ensure_future(self._reader(ws, queue, ended))
        try:
            await self._loop(queue, ended)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
            if self.game is not None and self.game['record'].status == 'RUNNING':
                cause, detail = self.stop_cause or ('disconnect', 'the client stopped')
                self._end_game('FAILED', cause, detail)
            try:
                await asyncio.wait_for(ws.close(), SEND_TIMEOUT_SECONDS)
            except Exception:
                pass
            self.executor.shutdown(wait=False)

    async def _reader(self, ws, queue, ended):
        try:
            async for raw in ws:
                if not isinstance(raw, str):
                    self.stop_cause = ('reader_error', 'a binary message')
                    return
                try:
                    queue.put_nowait((raw, self.clock()))
                except asyncio.QueueFull:
                    self.stop_cause = ('flood', 'too many frames queued')
                    return
            self.stop_cause = self.stop_cause or ('disconnect', 'the server closed the connection')
        except asyncio.CancelledError:
            raise
        except BaseException as error:   # every end of the reader reaches the loop
            self.stop_cause = ('reader_error', f'{type(error).__name__}: {error}'[:500])
        finally:
            ended.set()

    # ----- the loop -----
    async def _loop(self, queue, ended):
        while not self.finished:
            while not queue.empty():                       # 1. every frame already received
                raw, at = queue.get_nowait()
                await self._frame(raw, at)
                if self.finished:
                    return
            if ended.is_set() and queue.empty():
                return
            await self._guarded(self._inference_done)      # 2. a completed inference
            await self._guarded(self._deadlines)           # 3. deadlines, whatever the queue holds
            if self.want_challenge:
                await self._guarded(self._challenge)
            if self.finished:
                return
            waiters = [asyncio.ensure_future(queue.get())]  # 4. wait: frame, inference, deadline
            end = asyncio.ensure_future(ended.wait())
            waiters.append(end)
            inference = None if self.game is None or self.game['inference'] is None else self.game['inference']['future']
            if inference is not None:
                waiters.append(inference)
            deadline = self._next_deadline()
            timeout = self.poll if deadline is None else max(0., min(self.poll, deadline - self.clock()))
            await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            got = waiters[0]
            if not got.cancel():   # it completed: never lose a received frame
                raw, at = got.result()
                await self._frame(raw, at)
            end.cancel()

    async def _guarded(self, step):
        """Run one loop step; any refusal or failure is recorded on the game (or the connection), never raised."""
        try:
            await step()
        except Refused as error:
            if error.cause != 'send_failed':   # a failed send has already failed the game and ended the connection
                await self._refuse(error.cause, str(error))
        except Exception as error:
            await self._refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    # ----- sending -----
    async def _send(self, text: str) -> float:
        """Every outgoing message: a timeout, and a failure fails the game (and ends the connection)."""
        try:
            await asyncio.wait_for(self.ws.send(text), SEND_TIMEOUT_SECONDS)
        except Exception as error:
            self.stop_cause = ('send_failed', f'{type(error).__name__}: {error}'[:300])
            if self.game is not None and self.game['record'].status == 'RUNNING':
                self._end_game('FAILED', 'send_failed', self.stop_cause[1])
            self.finished = True
            raise Refused('send_failed', self.stop_cause[1]) from None
        return self.clock()

    async def _outbox(self, rqid: int, choice: str, kind_: str, started_at, ready_at):
        """The only way a choice leaves: for the joined, running room; for the current request's rqid; if that request is
        actionable and not yet answered. Anything else is dropped and counted."""
        g = self.game
        current = None if g is None else g['current']
        if (g is None or g['record'].status != 'RUNNING' or current is None or current['rqid'] != rqid
                or not current['actionable'] or current['answered']):
            if g is not None:
                g['record'].counts['outbox_drops'] += 1
            return False
        if len(g['record'].sends) >= MAX_GAME_SENDS:
            await self._refuse('flood', 'too many sends in one game')
            return False
        current['answered'] = True
        sent_at = await self._send(f"{g['room']}|/choose {choice}|{rqid}")
        g['record'].sends.append(SendRecord(kind=kind_, rqid=rqid, choice=choice, turn=current['turn'],
                                            received_at=current['received_at'], started_at=started_at,
                                            ready_at=ready_at, sent_at=sent_at))
        return True

    # ----- frames -----
    async def _frame(self, raw: str, at: float):
        room, lines = split_frame(raw)
        try:
            if not room:
                for line in lines:
                    await self._global(line)
                return
            g = self.game
            if g is not None and room == g['room']:
                if g['record'].status == 'RUNNING':
                    await self._room_frame(lines, at)
                return
            if g is None and self.expecting and room.startswith('battle-') and any(l == '|init|battle' for l in lines):
                await self._join(room, lines, at)
                return
            self.refusals['unknown_room_frames'] += 1   # never answered, never forfeited
            if self.refusals['unknown_room_frames'] > MAX_UNKNOWN_FRAMES:
                self.stop_cause = ('flood', 'too many frames for rooms this client did not join')
                self.finished = True
        except Refused as error:
            if error.cause == 'send_failed':
                return
            await self._refuse(error.cause, str(error))
        except Exception as error:
            await self._refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    async def _join(self, room, lines, at):
        self.expecting = False
        record = GameRecord(room=room, username=self.username, started_at=self.clock())
        self.records.append(record)
        g = self.game = dict(room=room, record=record, began=False, started=False, live=False, seats={}, timer_on=False,
                             timer_off=False,
                             last_rqid=None, event_since_request=False, current=None, inference=None, held=[],
                             lines=0, identity_ok=False, pending_feed=[])
        if FORMAT not in room.split('-'):
            await self._refuse('unsupported_format', f'room {room} is not {FORMAT}')
            return
        if self.timer:
            await self._send(f'{room}|/timer on')
        await self._room_frame(lines, at)

    def _forwarded(self, lines):
        g = self.game
        kept = []
        for line in lines:
            g['lines'] += 1
            if g['lines'] > MAX_GAME_LINES:
                raise Refused('flood', 'too many lines in one game')
            k = kind(line)
            if not line.startswith('|') or k in ROOM_ONLY:
                g['record'].dropped[k if k in DROPPED_KEYS else '(text)'] += 1
                continue
            if k == 'player':
                parts = line.split('|')
                seat, name = (parts[2] if len(parts) > 2 else ''), (parts[3] if len(parts) > 3 else '')
                if not g['started']:
                    if seat in ('p1', 'p2') and name:
                        g['seats'].setdefault(seat, name)
                elif seat in ('p1', 'p2') and (name == '' or to_id(name) == to_id(g['seats'].get(seat, ''))):
                    g['record'].dropped['player(departure or rejoin)'] += 1
                    continue
            if line == '|start':
                g['started'] = True
            if k in ('inactive', 'inactiveoff'):
                g['record'].timer_lines += 1
            if k == '-message' and 'due to inactivity' in line:
                g['record'].counts['inactivity_messages'] += 1   # a player lost on the battle timer
            kept.append(line)
        return tuple(kept)

    async def _room_frame(self, lines, at):
        g = self.game
        lines = self._forwarded(lines)
        if not lines:
            return
        # Wire-level scan, at once, whatever the actor is doing: requests, notices, events, terminal, errors.
        errors = [line for line in lines if kind(line) == 'error']
        if errors:
            raise Refused('server_error_line', ' '.join(errors)[:1000])
        terminal = None
        for index, line in enumerate(lines):
            if line == '|start':
                g['live'] = True
            elif line.startswith('|request|'):
                self._request(line, at)
            elif line.startswith('|inactive|Battle timer is ON'):
                g['timer_on'] = True
            elif line.startswith('|inactiveoff|'):
                g['timer_on'], g['timer_off'] = False, True
                if g['current'] is not None:
                    g['current']['notice'] = True   # no notice is coming: no wait for one
                    g['current']['deadline'] = g['current']['received_at'] + self.decision_cap
            elif _TIME_LEFT.fullmatch(line):
                g['timer_on'] = True
                self._notice(line, at)
            elif _terminal(line):
                g['current'], terminal = None, line
            elif g['live'] and kind(line) not in NOT_EVENTS and line != '|':
                g['event_since_request'] = True
        # Identity: before the first request, the room's players must be this client and the configured opponent.
        if not g['identity_ok'] and (g['started'] or any(l.startswith('|request|') for l in lines)):
            names = {to_id(n) for n in g['seats'].values()}
            if names != {to_id(self.username), to_id(self.opponent)}:
                await self._leave_foreign()
                return
            g['identity_ok'] = True
        # Feed the actor now, or after the running inference returns; a terminal ends the game at once either way.
        if g['inference'] is not None and terminal is not None:
            await self._finish(terminal)
            return
        if g['inference'] is not None:
            if len(g['held']) >= MAX_HELD_FRAMES:
                raise Refused('flood', 'too many frames held during an inference')
            g['held'].append((lines, at))
            return
        await self._feed(lines, at)

    def _request(self, line, at):
        """A request becomes current the moment its frame is scanned; refused before anything can be sent for it."""
        g = self.game
        if g['record'].owner is None:
            side = (json.loads(line[len('|request|'):]).get('side') or {}).get('id')
            if side in ('p1', 'p2'):
                g['record'].owner = side
        packet = _packet(line, g['record'].owner)
        rqid = packet.get('rqid')
        if type(rqid) is not int:
            raise Refused('rqid_missing', 'a request without an integer rqid')
        if g['last_rqid'] is not None and rqid <= g['last_rqid']:
            raise Refused('rqid_not_newer', f"request rqid {rqid} after {g['last_rqid']}")
        if packet.get('teamPreview'):
            raise Refused('unsupported_request', 'team preview is not supported')
        g['last_rqid'] = rqid
        if g['inference'] is not None and g['inference']['rqid'] != rqid:
            g['inference']['superseded'] = True
        actionable = bool(_actionable(packet))
        if actionable and not g['event_since_request']:
            raise Refused('request_without_update', f'request {rqid} arrived without a battle update since the previous one')
        g['event_since_request'] = False
        if not actionable:
            g['current'] = None
            return
        # With the timer on, or requested by this client (the server may turn it on just after the first request, as
        # observed locally), the request's own notice is awaited, briefly, so the deadline fallback has its bank.
        g['current'] = dict(rqid=rqid, packet=packet, actionable=True, answered=False, received_at=at,
                            notice=not (g['timer_on'] or (self.timer and not g['timer_off'])),
                            deadline=at + self.decision_cap, default=default_choice(packet),
                            turn=None, grace_until=None, started=False)

    def _notice(self, line, at):
        g = self.game
        c = g['current']
        if c is None or c['answered']:
            return
        turn, bank, grace = (int(x or 0) for x in _TIME_LEFT.fullmatch(line).groups())
        c['notice'] = True
        c['deadline'] = min(c['deadline'], at + min(turn, bank + grace) - DEADLINE_RESERVE_SECONDS)

    async def _feed(self, lines, at):
        g = self.game
        if not g['began']:
            owner = g['record'].owner or next((seat for seat, name in g['seats'].items()
                                               if to_id(name) == to_id(self.username)), None)
            if owner is None:
                g['pending_feed'].append((lines, at))
                return
            g['record'].owner = owner
            g['began'] = True   # set first: a begin_game that raises still gets its actor closed
            self.actor.begin_game(battle_id=self._battle_id(), owner=owner, seed=self._seed(), stream_id=self.stream_id)
            self.stream_id += 1
            frames, g['pending_feed'] = g['pending_feed'] + [(lines, at)], []
        else:
            frames = [(lines, at)]
        for chunk, when in frames:
            self.actor.accept_owner_stream(battle_id=self._battle_id(), owner=g['record'].owner, generation=self.actor.generation,
                                           prefix_sha256=self.actor.prefix_sha256, lines=chunk, received_at=when)
            terminal = next((line for line in chunk if _terminal(line)), None)
            if terminal is not None:
                await self._finish(terminal)
                return
        self._maybe_start()

    def _battle_id(self):
        g = self.game
        return g['room'] if self.battle_tag is None else f"{g['room']}~{self.battle_tag}"

    def _seed(self):
        return int.from_bytes(hashlib.sha256(self._battle_id().encode()).digest()[:4], 'big')

    # ----- inference -----
    def _maybe_start(self):
        """Start the current request's inference if the actor is free, fed up to it, and its notice is in."""
        g = self.game
        c = None if g is None else g['current']
        if c is None or c['answered'] or c['started'] or g['inference'] is not None or g['held'] or not g['began']:
            return
        if not c['notice']:
            if c['grace_until'] is None:
                c['grace_until'] = self.clock() + NOTICE_GRACE_SECONDS
            return
        snapshot = self.actor.snapshot_boundary()
        if snapshot.own_request_line is None or _packet(snapshot.own_request_line, g['record'].owner).get('rqid') != c['rqid']:
            return   # the actor has not been fed this request yet
        c['started'], c['turn'] = True, _turn(snapshot.lines)
        rng = random.Random(f"{self._seed()}:{g['record'].owner}:{c['rqid']}")
        decide = self.decide_fn or (lambda s, r: (self.actor.decide(s, rng=r), self.actor.choice(s))[1])
        future = asyncio.get_running_loop().run_in_executor(self.executor, decide, snapshot, rng)
        g['inference'] = dict(future=future, rqid=c['rqid'], started_at=self.clock(), superseded=False)

    async def _inference_done(self):
        g = self.game
        if g is None or g['inference'] is None or not g['inference']['future'].done():
            return
        inf, g['inference'] = g['inference'], None
        try:
            choice = inf['future'].result()
        except Exception as error:
            if g['record'].status == 'RUNNING':
                await self._refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])
            return
        ready = self.clock()
        if g['record'].status != 'RUNNING':
            return
        c = g['current']
        if inf['superseded'] or c is None or c['rqid'] != inf['rqid']:
            g['record'].counts['superseded'] += 1
        elif c['answered']:
            g['record'].counts['late'] += 1          # the default already answered it
        elif ready >= c['deadline']:
            g['record'].counts['late'] += 1          # past its deadline: the default, never the late decision
            await self._outbox(c['rqid'], c['default'], 'watchdog_default', inf['started_at'], ready)
            g['record'].counts['watchdog_defaults'] += 1
        else:
            await self._outbox(inf['rqid'], choice, 'decision', inf['started_at'], ready)
        held, g['held'] = g['held'], []
        for lines, at in held:
            if g['record'].status != 'RUNNING':
                return
            await self._feed(lines, at)
        self._maybe_start()

    # ----- deadlines -----
    def _next_deadline(self):
        g = self.game
        c = None if g is None else g['current']
        if c is None or c['answered']:
            return None
        times = [c['deadline']] + ([c['grace_until']] if c['grace_until'] is not None and not c['started'] else [])
        return min(times)

    async def _deadlines(self):
        g = self.game
        c = None if g is None else g['current']
        if c is None or c['answered'] or g['record'].status != 'RUNNING':
            return
        now = self.clock()
        if now >= c['deadline']:
            g['record'].counts['watchdog_defaults'] += 1
            await self._outbox(c['rqid'], c['default'], 'watchdog_default', None, now)
            return
        if not c['notice'] and c['grace_until'] is not None and now >= c['grace_until']:
            c['notice'] = True
            g['record'].counts['notice_timeouts'] += 1
            self._maybe_start()

    # ----- endings -----
    async def _finish(self, terminal):
        g = self.game
        g['record'].terminal = terminal
        g['record'].winner = terminal.split('|')[2] if kind(terminal) == 'win' else None
        self._end_game('COMPLETE')
        await self._send(f"{g['room']}|/leave")

    async def _refuse(self, cause, detail=''):
        g = self.game
        if g is None or g['record'].status != 'RUNNING':
            self.refusals[cause if cause in REFUSAL_KEYS else 'other'] += 1
            return
        self._end_game('REFUSED', cause, detail)
        try:
            await self._send(f"{g['room']}|/forfeit")
            await self._send(f"{g['room']}|/leave")
        except Refused:
            pass

    async def _leave_foreign(self):
        """A room whose players are not this client and its opponent: leave it (it is not this client's battle)."""
        g = self.game
        self._end_game('REFUSED', 'wrong_players', 'the room does not pair this client with its opponent')
        try:
            await self._send(f"{g['room']}|/leave")
        except Refused:
            pass

    def _end_game(self, status, cause=None, detail=''):
        g = self.game
        record = g['record']
        record.status, record.cause, record.detail, record.ended_at = status, cause, (detail or None), self.clock()
        g['current'] = None
        inference = g['inference']
        if g['began']:
            if inference is not None and not inference['future'].done():
                inference['future'].add_done_callback(lambda _: self._close_actor(record))   # never under an inference
            else:
                self._close_actor(record)
        if self.on_game is not None:
            self.on_game(record)
        if len(self.records) >= self.games or self.stop_cause is not None:
            self.finished = True
        elif self.mode == 'challenge':
            self.want_challenge = True

    def _close_actor(self, record):
        try:
            if getattr(self.actor, 'status', None) in ('ACTIVE', 'POISONED'):
                self.actor.close_game()
        except Exception as error:
            record.detail = (record.detail or '') + f' close_game: {type(error).__name__}'

    # ----- global lines -----
    async def _global(self, line: str):
        parts = line.split('|')
        k = parts[1] if len(parts) > 1 else ''
        if k == 'challstr':
            await self._send(f'|/trn {self.username},0,')   # unsigned: accepted only by a server that waives login security
        elif k == 'updateuser' and len(parts) > 3 and parts[3] == '1' and to_id(parts[2]) == to_id(self.username):
            if not self.named:
                self.named = True
                if self.mode == 'challenge':
                    self.want_challenge = True
        elif k == 'updatechallenges' and len(parts) > 2:
            try:
                data = json.loads(parts[2])
            except json.JSONDecodeError:
                return
            incoming = data.get('challengesFrom') or {}
            if type(incoming) is not dict:
                return
            for challenger, fmt in list(incoming.items())[:16]:
                await self._incoming(str(challenger), str(fmt))
        elif k == 'pm' and len(parts) > 4 and parts[4].startswith('/challenge') and to_id(parts[3]) == to_id(self.username):
            await self._incoming(parts[2], parts[4][len('/challenge'):].strip().split('|')[0])

    def _idle(self):
        return (self.game is None or self.game['record'].status != 'RUNNING') and not self.expecting

    async def _incoming(self, challenger, fmt):
        if to_id(challenger) == to_id(self.username):
            return
        if (self.mode == 'accept' and self._idle() and len(self.records) < self.games
                and to_id(challenger) == to_id(self.opponent) and to_id(fmt) == FORMAT):
            self.expecting = True
            self.game = None
            await self._send('|/utm null')
            await self._send(f'|/accept {to_id(challenger)}')
        elif not (self.expecting and to_id(challenger) == to_id(self.opponent)):
            self.refusals['challenge_rejected'] += 1
            await self._send(f'|/reject {to_id(challenger)}')

    async def _challenge(self):
        self.want_challenge = False
        if self.mode != 'challenge' or not self.named or not self._idle() or len(self.records) >= self.games:
            return
        self.expecting = True
        self.game = None
        await self._send('|/utm null')
        await self._send(f'|/challenge {to_id(self.opponent)}, {FORMAT}')


REFUSAL_KEYS = frozenset({'not_local', 'flood', 'send_failed', 'unsupported_format', 'wrong_players', 'actor_error',
                          'server_error_line', 'rqid_missing', 'rqid_not_newer', 'unsupported_request',
                          'request_without_update', 'challenge_rejected', 'unknown_room_frames'})
