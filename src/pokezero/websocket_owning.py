"""The owning live actor over a Showdown websocket, for LOCAL servers only. No public server, account or credential.

The websocket counterpart of the battle bridge's owning session: the actor and its decisions are unchanged; only the
transport is new. It is one machine with one way out.

- **One dial boundary.** `WebsocketOwningClient.run()` takes no connector. At the dial it resolves the URL's host
  itself (a literal address, or `localhost`; no other name), requires every answer to be loopback (127.0.0.0/8 or ::1,
  an IPv4-mapped form only if its IPv4 address is loopback), and opens the TCP socket to those NUMERIC addresses, in
  order; the websocket handshake runs on that socket, so nothing re-resolves, no proxy is used and no redirect is
  followed. Only plain `ws://` without any userinfo is accepted. There is no option to connect anywhere else.
- **One battle.** One `gen3randombattle` at a time against one named opponent, in an explicit `challenge` or `accept`
  mode, only when idle. At the start (or the first request) the room's `|player|` lines must name this client and that
  opponent, and no seat may have been renamed before the start; otherwise the client leaves. Forfeit is sent only once
  that is established, and only for the room this client joined; frames for other rooms are counted and ignored, and
  too many close the connection. Unwanted challenges are rejected (a bounded number), then ignored. An actor with
  maybe-trapped switches enabled is refused (that path is not supported by this transport yet).
- **One current request.** Each `|request|` is checked when its frame is processed: it must be for this client's seat,
  its rqid an integer greater than every earlier one (else the game is refused before anything can be sent); team
  preview is refused. It becomes the current request; an outstanding decision for an earlier one is superseded. A wait
  request or a terminal clears it.
- **One update boundary.** A request is acted on only if at least one battle event was received since the previous
  request (the flag resets at every request). Real local captures always send the update first; a request without one
  is refused (`request_without_update`). Documented limit: the client trusts the server to deliver a complete update
  before the request, as observed; it cannot detect an update split across frames.
- **One deadline** per current request: from its timer notice when the battle timer is on (`|inactive|Time left: …`,
  normally the server's next frame; a later notice can only shorten it; `|inactiveoff|` turns the timer off), else a
  fixed cap. With the timer on or requested, the decision starts once the notice is in (or after a short grace, counted).
- **One outbox.** Every choice, the model's or the watchdog's precomputed legal default, goes through one function that
  sends only for the joined, running room, for the current request's rqid, if that request is actionable, not yet
  answered, and the choice is legal in it; anything else is dropped and counted. At the deadline the default goes out;
  a decision that completes later is discarded. Every send has a timeout; a failed or timed-out send of any kind fails
  the game with a cause.
- **One loop, one worker.** Each iteration processes the frames received so far, then the worker, then the deadlines,
  then waits on the next frame, the worker and the next deadline together. Every call on the actor (begin, feed,
  decide, close) runs on the client's single worker thread, one at a time and never awaited inline; frames are scanned
  at once and fed as queued work, so the actor's snapshot never changes under a decision, a close runs only after a
  running decision returns, and the next game begins after that.
- **Failures and bounds.** A reader error, end of stream or failed dial ends the connection with a cause; there is no
  reconnect. The actor is closed on every exit (waiting, bounded, for a running decision). Message size, queued frames,
  frames waiting for the actor, lines per game (dropped lines included), choices per game, control messages per game,
  rejects and unknown-room frames are bounded (`flood`). Login and challenge waits are bounded. Counters use fixed keys.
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
MAX_HELD_FRAMES = 64             # received while the actor is busy, not yet fed to it
MAX_GAME_LINES = 50_000          # lines per game, dropped lines included
MAX_GAME_SENDS = 2_000           # choices sent per game
MAX_UNKNOWN_FRAMES = 200         # frames for rooms this client did not join, per connection
MAX_CONTROL_SENDS = 50           # login, challenge, accept, timer, leave and forfeit messages, per game (reset at each join)
MAX_REJECTS = 20                 # challenges rejected per connection; later unwanted challenges are ignored and counted
LOGIN_SECONDS = 60.0             # the server names this client
EXPECT_SECONDS = 120.0           # a sent challenge or accept opens its battle room
NOTICE_GRACE_SECONDS = 0.5       # a request's own timer notice, normally the server's next frame
DECISION_CAP_SECONDS = 60.0      # deadline without a timer notice
DEADLINE_RESERVE_SECONDS = 5.0   # the default goes out this long before the notice's limit
SEND_TIMEOUT_SECONDS = 5.0
POLL_SECONDS = 0.25              # the loop's longest wait between checks of its deadlines
_TIME_LEFT = re.compile(r'^\|inactive\|Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?$')

# Messages a Showdown server adds to a battle room that the simulator's player stream never carries.
ROOM_ONLY = frozenset({
    'init', 'title', 'noinit',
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


def local_endpoint(url: Any, *, resolve: Callable = socket.getaddrinfo) -> tuple[tuple[str, ...], int, str]:
    """(numeric loopback addresses, port, path) for a plain ws:// URL of a local server, or Refused('not_local'). A
    literal address must be loopback; the name `localhost` must resolve to loopback addresses only; no other name is
    accepted (and none is resolved). The dial connects to these numeric addresses, in order, and to nothing else."""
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
    numerics = []
    for address in found:
        numeric = str(address.ipv4_mapped) if getattr(address, 'ipv4_mapped', None) else str(address)
        if numeric not in numerics:
            numerics.append(numeric)
    path = (parts.path or '/') + (f'?{parts.query}' if parts.query else '')
    return tuple(numerics), port, path


def _uri(numeric, port, path):
    return f'ws://[{numeric}]:{port}{path}' if ':' in numeric else f'ws://{numeric}:{port}{path}'


async def _open_websocket(numerics: tuple, port: int, path: str):
    """The real dial: a TCP socket to the first checked numeric address that accepts, then the websocket handshake on
    it (no re-resolve, no proxy, no redirect), with the message size bounded."""
    from websockets.asyncio.client import connect
    error = None
    for numeric in numerics:
        family = socket.AF_INET6 if ':' in numeric else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            await asyncio.wait_for(asyncio.get_running_loop().sock_connect(sock, (numeric, port)), 10)
            break
        except BaseException as caught:
            sock.close()
            error, sock = caught, None
            if isinstance(caught, asyncio.CancelledError):
                raise
    if sock is None:
        raise error
    uri = _uri(numeric, port, path)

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
    close: str | None = None            # the actor's close receipt status

    def to_dict(self) -> dict:
        send = [s.sent_at - s.received_at for s in self.sends]
        return dict(room=self.room, username=self.username, owner=self.owner, status=self.status, winner=self.winner,
                    terminal=self.terminal, cause=self.cause, detail=self.detail, sends=[s.to_dict() for s in self.sends],
                    dropped=dict(sorted(self.dropped.items())), counts=dict(sorted(self.counts.items())),
                    timer_lines=self.timer_lines, close=self.close, max_send_seconds=max(send) if send else None,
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
    opponent, on a LOCAL server. Public entry point: run().

    Every call on the actor (begin, feed, decide, close) runs on the client's own single worker thread, in order, and at
    most one is outstanding as the loop's `work`; the loop never waits on it inline. Frames are scanned the moment they
    are processed (so the current request, its deadline and terminals are always up to date); feeding them to the actor
    is queued work. A close queued after a running inference runs only once it returns, and the next game's begin after
    that."""

    def __init__(self, actor, *, username: str, websocket_url: str, opponent: str, mode: str, games: int = 1,
                 timer: bool = True, on_game: Callable | None = None, stream_start: int = 1, decide: Callable | None = None,
                 battle_tag: str | None = None, clock: Callable = time.monotonic, resolve: Callable = socket.getaddrinfo,
                 decision_cap: float = DECISION_CAP_SECONDS, poll: float = POLL_SECONDS):
        if mode not in ('challenge', 'accept'):
            raise ValueError("mode is 'challenge' or 'accept'")
        if type(username) is not str or not to_id(username) or type(opponent) is not str or not to_id(opponent):
            raise ValueError('a username and a named opponent are required')
        if to_id(username) == to_id(opponent):
            raise ValueError('the opponent must be another user')
        if type(games) is not int or games < 1:
            raise ValueError('a positive game count is required')
        self._require_no_maybe_trapped(actor)
        local_endpoint(websocket_url, resolve=resolve)    # refuse early; the dial checks again
        self.url, self.resolve = websocket_url, resolve
        self.actor, self.username, self.opponent, self.mode = actor, username, opponent, mode
        self.games, self.timer, self.on_game, self.stream_id = games, timer, on_game, stream_start
        self.decide_fn, self.battle_tag, self.clock = decide, battle_tag, clock
        self.decision_cap, self.poll = decision_cap, poll
        self.records: list[GameRecord] = []
        self.refusals: Counter = Counter()      # connection-level counters, fixed keys (REFUSAL_KEYS)
        self.stop_cause = None
        self.finished = False
        self.named = False
        self.answered_challstr = False
        self.expecting = False
        self.expect_until = None
        self.login_until = None
        self.want_challenge = False
        self.control_sends = 0
        self.rejects = 0
        self.game = None                         # the one joined room's state (a dict), or None
        self.ws = None
        self.executor = ThreadPoolExecutor(1, thread_name_prefix='websocket-owning')
        self.work = None                         # the one outstanding worker call: dict(kind, future, ...)
        self.last_actor_call = None              # the latest call submitted to the worker thread (closes included)

    @staticmethod
    def _require_no_maybe_trapped(actor):
        if getattr(actor, 'allow_maybe_trapped_switches', False):
            raise ValueError('maybe-trapped switches are not supported by this transport: build the actor without them')

    def _count(self, key):
        self.refusals[key if key in REFUSAL_KEYS else 'other'] += 1

    # ----- entry -----
    async def run(self):
        """Play on the local server at the URL given at construction, until `games` have been recorded or the
        connection ends."""
        await self._run(_open_websocket)

    async def _run(self, opener):
        numerics, port, path = local_endpoint(self.url, resolve=self.resolve)   # the dial boundary's own check
        try:
            ws = await opener(numerics, port, path)
        except (OSError, asyncio.TimeoutError) as error:
            self.stop_cause = ('connect_failed', f'{type(error).__name__}: {error}'[:300])
            raise Refused('connect_failed', self.stop_cause[1]) from None
        self.ws = ws
        self.login_until = self.clock() + LOGIN_SECONDS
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
            await self._drain_actor()
            self.executor.shutdown(wait=False)

    async def _drain_actor(self):
        """Wait (bounded) for queued actor work, including the close after a running inference; record it if the
        worker is still busy when the client returns."""
        last = self.last_actor_call
        if last is None or last.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(last), self.decision_cap)
        except Exception:
            pass
        if not last.done():
            self._count('actor_busy_at_exit')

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
            for _ in range(queue.qsize()):                 # 1. the frames received so far (not ones arriving meanwhile)
                raw, at = queue.get_nowait()
                await self._frame(raw, at)
                if self.finished:
                    return
            if ended.is_set() and queue.empty():
                return
            await self._guarded(self._pump)                # 2. the worker: a finished call, then the next one
            await self._guarded(self._deadlines)           # 3. deadlines, whatever the queue holds
            if self.want_challenge:
                await self._guarded(self._challenge)
            if self.finished:
                return
            waiters = [asyncio.ensure_future(queue.get())]  # 4. wait: frame, inference, deadline
            end = asyncio.ensure_future(ended.wait())
            waiters.append(end)
            if self.work is not None:
                waiters.append(self.work['future'])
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

    # ----- the actor's worker thread -----
    def _submit(self, fn, *args):
        future = asyncio.get_running_loop().run_in_executor(self.executor, fn, *args)
        self.last_actor_call = future
        return future

    # ----- sending -----
    async def _send(self, text: str, *, control=True) -> float:
        """Every outgoing message: bounded in number (control messages), a timeout, and a failure fails the game and
        ends the connection."""
        if control is True:
            self.control_sends += 1
            if self.control_sends > MAX_CONTROL_SENDS:
                self.stop_cause = ('flood', 'too many control messages to send')
                if self.game is not None and self.game['record'].status == 'RUNNING':
                    self._end_game('FAILED', 'flood', self.stop_cause[1])
                self.finished = True
                raise Refused('send_failed', self.stop_cause[1])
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
        actionable and not yet answered; and only a choice legal in that request. Anything else is dropped and counted."""
        g = self.game
        current = None if g is None else g['current']
        if (g is None or g['record'].status != 'RUNNING' or current is None or current['rqid'] != rqid
                or not current['actionable'] or current['answered']):
            if g is not None:
                g['record'].counts['outbox_drops'] += 1
            return False
        if choice not in current['legal']:
            g['record'].counts['outbox_drops'] += 1
            raise Refused('illegal_choice', f'{choice} is not legal in request {rqid}')
        if len(g['record'].sends) >= MAX_GAME_SENDS:
            raise Refused('flood', 'too many sends in one game')
        current['answered'] = True
        sent_at = await self._send(f"{g['room']}|/choose {choice}|{rqid}", control=False)
        g['record'].sends.append(SendRecord(kind=kind_, rqid=rqid, choice=choice, turn=current['turn'],
                                            received_at=current['received_at'], started_at=started_at,
                                            ready_at=ready_at, sent_at=sent_at))
        return True

    # ----- frames -----
    async def _frame(self, raw: str, at: float):
        room, lines = split_frame(raw)
        if not room:
            for line in lines:
                try:
                    await self._global(line)
                except Refused as error:
                    if error.cause == 'send_failed':
                        return
                    self._count(error.cause)
                except Exception:
                    self._count('bad_global')   # a malformed global line never touches the game
            return
        try:
            g = self.game
            if g is not None and room == g['room']:
                if g['record'].status == 'RUNNING':
                    await self._room_frame(lines, at)
                return
            if (g is None or g['record'].status != 'RUNNING') and self.expecting and room.startswith('battle-') \
                    and any(l == '|init|battle' for l in lines):
                await self._join(room, lines, at)
                return
            self._count('unknown_room_frames')   # never answered, never forfeited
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
        self.expecting, self.expect_until, self.login_until, self.control_sends = False, None, None, 0
        record = GameRecord(room=room, username=self.username, started_at=self.clock())
        self.records.append(record)
        g = self.game = dict(room=room, record=record, began=False, started=False, live=False, seats={}, timer_on=False,
                             timer_off=False, last_rqid=None, event_since_request=False, current=None,
                             feeds=[], lines=0, identity_ok=False, identity_conflict=False)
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
                        if g['seats'].setdefault(seat, name) != name and to_id(g['seats'][seat]) != to_id(name):
                            g['identity_conflict'] = True   # a seat renamed before the start: not this pairing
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

    def _identity(self):
        """Whether the room's players are this client and the configured opponent (known once both seats are named)."""
        g = self.game
        names = {to_id(n) for n in g['seats'].values()}
        return not g['identity_conflict'] and names == {to_id(self.username), to_id(self.opponent)}

    async def _room_frame(self, lines, at):
        g = self.game
        lines = self._forwarded(lines)
        if not lines:
            return
        # Identity first: before the first request (or the start), the players must be this client and its opponent.
        if g['identity_conflict'] or (not g['identity_ok'] and any(l == '|start' or l.startswith('|request|') for l in lines)):
            if not self._identity():
                await self._leave_foreign()
                return
            g['identity_ok'] = True
        # Wire-level scan, at once, whatever the actor is doing: requests, notices, events, terminal, errors.
        errors = [line for line in lines if kind(line) == 'error']
        if errors:
            raise Refused('server_error_line', ' '.join(errors)[:1000])
        terminal = None
        for index, line in enumerate(lines):
            k = kind(line)
            if k in ('deinit', 'expire'):
                self._end_game('FAILED', 'room_closed', f'the server closed the room ({k})')
                return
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
                    g['current']['deadline'] = min(g['current']['deadline'], g['current']['received_at'] + self.decision_cap)
            elif _TIME_LEFT.fullmatch(line):
                g['timer_on'] = True
                self._notice(line, at)
            elif _terminal(line):
                g['current'], terminal = None, line
                lines = lines[:index + 1]   # nothing after a terminal is the game's
                break
            elif g['live'] and k not in NOT_EVENTS and line != '|':
                g['event_since_request'] = True
        if terminal is not None:
            if not (g['identity_ok'] and g['started']):
                await self._refuse('unverified_room', 'the game ended before its players and start were verified')
                return
            g['feeds'].append((lines, at))   # the actor still folds the frames up to the terminal, then is closed
            await self._finish(terminal)     # the game ends at once; feeding and closing are queued work
            return
        # Feeding the actor is queued work (the worker may be busy with an inference or an earlier game's close).
        if len(g['feeds']) >= MAX_HELD_FRAMES:
            raise Refused('flood', 'too many frames held while the actor is busy')
        g['feeds'].append((lines, at))
        await self._pump()

    def _request(self, line, at):
        """A request becomes current the moment its frame is scanned; refused before anything can be sent for it."""
        g = self.game
        try:
            side = (json.loads(line[len('|request|'):]).get('side') or {}).get('id')
        except (ValueError, AttributeError):
            raise Refused('unsupported_request', 'an unreadable request') from None
        mine = next((seat for seat, name in g['seats'].items() if to_id(name) == to_id(self.username)), None)
        if side not in ('p1', 'p2') or (mine is not None and side != mine) or (g['record'].owner not in (None, side)):
            raise Refused('wrong_owner', f'a request for {side!r}, not this client\'s seat')
        g['record'].owner = side
        packet = _packet(line, side)
        rqid = packet.get('rqid')
        if type(rqid) is not int:
            raise Refused('rqid_missing', 'a request without an integer rqid')
        if g['last_rqid'] is not None and rqid <= g['last_rqid']:
            raise Refused('rqid_not_newer', f"request rqid {rqid} after {g['last_rqid']}")
        if packet.get('teamPreview'):
            raise Refused('unsupported_request', 'team preview is not supported')
        g['last_rqid'] = rqid
        if self.work is not None and self.work['kind'] == 'decide' and self.work['rqid'] != rqid:
            self.work['superseded'] = True
        actionable = bool(_actionable(packet))
        if actionable and not g['event_since_request']:
            raise Refused('request_without_update', f'request {rqid} arrived without a battle update since the previous one')
        g['event_since_request'] = False
        if not actionable:
            g['current'] = None
            return
        from .showdown import _legal_action_mask
        from .live_protocol_actor import _request_targets
        targets = _request_targets(packet)
        legal = {f'move {a + 1}' if a < 4 else f'switch {targets[a - 4] + 1}'
                 for a, ok in enumerate(_legal_action_mask(packet)) if ok}
        # With the timer on, or requested by this client (the server may turn it on just after the first request, as
        # observed locally), the request's own notice is awaited, briefly, so the deadline fallback has its bank.
        g['current'] = dict(rqid=rqid, packet=packet, actionable=True, answered=False, received_at=at, legal=legal,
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

    def _owner_seat(self):
        g = self.game
        return g['record'].owner or next((seat for seat, name in g['seats'].items() if to_id(name) == to_id(self.username)), None)

    def _battle_id(self):
        g = self.game
        return g['room'] if self.battle_tag is None else f"{g['room']}~{self.battle_tag}"

    def _seed(self):
        return int.from_bytes(hashlib.sha256(self._battle_id().encode()).digest()[:4], 'big')

    # ----- the worker pipeline -----
    async def _pump(self):
        """Collect a finished worker call, then start the next: a queued feed (with the game's begin first), else the
        current request's decision once it is due. At most one call is outstanding; nothing here waits on one."""
        if self.work is not None:
            if not self.work['future'].done():
                return
            work, self.work = self.work, None
            await self._collected(work)
        g = self.game
        if g is None or g['record'].status != 'RUNNING' or self.work is not None:
            return
        if g['feeds']:
            owner = self._owner_seat()
            if owner is None:
                return   # not yet known which seat is this client's: keep the frames until it is
            g['record'].owner = owner
            lines, at = g['feeds'].pop(0)
            begin = not g['began']
            if begin:
                g['began'] = True   # a begin that raises still gets its actor closed
                self._require_no_maybe_trapped(self.actor)
                stream_id, self.stream_id = self.stream_id, self.stream_id + 1   # consumed even if begin fails
            battle_id, seed = self._battle_id(), self._seed()
            def feed():
                if begin:
                    self.actor.begin_game(battle_id=battle_id, owner=owner, seed=seed, stream_id=stream_id)
                self.actor.accept_owner_stream(battle_id=battle_id, owner=owner, generation=self.actor.generation,
                                               prefix_sha256=self.actor.prefix_sha256, lines=lines, received_at=at)
            self.work = dict(kind='feed', future=self._submit(feed), game=g)
            return
        c = g['current']
        if c is None or c['answered'] or c['started'] or not g['began']:
            return
        if not c['notice']:
            if c['grace_until'] is None:
                c['grace_until'] = self.clock() + NOTICE_GRACE_SECONDS
            return
        c['started'] = True
        rqid, owner, clock = c['rqid'], g['record'].owner, self.clock
        rng = random.Random(f"{self._seed()}:{owner}:{rqid}")
        decide = self.decide_fn or (lambda s_, r: (self.actor.decide(s_, rng=r), self.actor.choice(s_))[1])
        def decision():
            snapshot = self.actor.snapshot_boundary()
            line = snapshot.own_request_line
            if line is None or _packet(line, owner).get('rqid') != rqid:
                return None   # the actor has not been fed this request (it cannot happen once feeds are empty)
            started = clock()
            return _turn(snapshot.lines), started, decide(snapshot, rng)
        self.work = dict(kind='decide', future=self._submit(decision), rqid=rqid, game=g, superseded=False)

    async def _collected(self, work):
        g = self.game
        try:
            result = work['future'].result()
        except Exception as error:
            if g is work['game'] and g['record'].status == 'RUNNING':
                await self._refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])
            return
        if work['kind'] != 'decide' or g is not work['game'] or g['record'].status != 'RUNNING':
            return
        ready = self.clock()
        c = g['current']
        if result is None or work['superseded'] or c is None or c['rqid'] != work['rqid']:
            g['record'].counts['superseded'] += 1
            return
        turn, started, choice = result
        c['turn'] = turn
        if c['answered']:
            g['record'].counts['late'] += 1          # the default already answered it
        elif ready >= c['deadline']:
            g['record'].counts['late'] += 1          # past its deadline: the default, never the late decision
            g['record'].counts['watchdog_defaults'] += 1
            await self._outbox(c['rqid'], c['default'], 'watchdog_default', started, ready)
        else:
            await self._outbox(work['rqid'], choice, 'decision', started, ready)

    # ----- deadlines -----
    def _next_deadline(self):
        times = [t for t in (self.login_until if not self.named else None, self.expect_until if self.expecting else None)
                 if t is not None]
        g = self.game
        c = None if g is None or g['record'].status != 'RUNNING' else g['current']
        if c is not None and not c['answered']:
            times.append(c['deadline'])
            if c['grace_until'] is not None and not c['started'] and not c['notice']:
                times.append(c['grace_until'])
        return min(times) if times else None

    async def _deadlines(self):
        now = self.clock()
        if not self.named and self.login_until is not None and now >= self.login_until:
            self.stop_cause, self.finished = ('login_timeout', 'the server did not name this client'), True
            return
        if self.expecting and self.expect_until is not None and now >= self.expect_until:
            self.stop_cause, self.finished = ('challenge_timeout', 'no battle room opened for the challenge'), True
            return
        g = self.game
        c = None if g is None else g['current']
        if c is None or c['answered'] or g['record'].status != 'RUNNING':
            return
        if now >= c['deadline']:
            g['record'].counts['watchdog_defaults'] += 1
            await self._outbox(c['rqid'], c['default'], 'watchdog_default', None, now)
            return
        if not c['notice'] and c['grace_until'] is not None and now >= c['grace_until']:
            c['notice'] = True
            g['record'].counts['notice_timeouts'] += 1
            await self._pump()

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
            self._count(cause)
            return
        identity = g['identity_ok']
        self._end_game('REFUSED', cause, detail)
        try:
            if identity:   # forfeit only a battle known to be this client's, against its opponent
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
        if g['began']:
            # Queued on the worker thread, in order after any call still in flight, never under it. A completed game's
            # remaining frames (through its terminal) are fed first, so the actor closes on its terminal.
            if status == 'COMPLETE' and g['record'].owner is not None:
                owner, battle_id = g['record'].owner, self._battle_id()
                for lines, at in g['feeds']:
                    self._submit(self._late_feed, battle_id, owner, lines, at)
            self._submit(self._close_actor, record)
        g['feeds'] = []
        if self.on_game is not None:
            try:
                self.on_game(record)
            except Exception:
                self._count('on_game_error')
        self.control_sends = 0
        if len(self.records) >= self.games or self.stop_cause is not None:
            self.finished = True
        elif self.mode == 'challenge':
            self.want_challenge = True

    def _late_feed(self, battle_id, owner, lines, at):
        try:
            self.actor.accept_owner_stream(battle_id=battle_id, owner=owner, generation=self.actor.generation,
                                           prefix_sha256=self.actor.prefix_sha256, lines=lines, received_at=at)
        except Exception:
            pass   # the game is already recorded; the close below still runs

    def _close_actor(self, record):
        try:
            if getattr(self.actor, 'status', None) in ('ACTIVE', 'POISONED'):
                receipt = self.actor.close_game()
                record.close = str(receipt.get('status'))[:80] if isinstance(receipt, dict) else None
        except Exception as error:
            record.detail = (record.detail or '') + f' close_game: {type(error).__name__}'

    # ----- global lines -----
    async def _global(self, line: str):
        parts = line.split('|')
        k = parts[1] if len(parts) > 1 else ''
        if k == 'challstr':
            if not self.answered_challstr:   # named once per connection
                self.answered_challstr = True
                await self._send(f'|/trn {self.username},0,')   # unsigned: accepted only where login security is waived
        elif k == 'updateuser' and len(parts) > 3 and parts[3] == '1' and to_id(parts[2]) == to_id(self.username):
            if not self.named:
                self.named = True
                if self.mode == 'challenge':
                    self.want_challenge = True
        elif k == 'updatechallenges' and len(parts) > 2:
            data = json.loads(parts[2])
            incoming = data.get('challengesFrom') if type(data) is dict else None
            if type(incoming) is not dict:
                self._count('bad_global')
                return
            for challenger, fmt in list(incoming.items())[:4]:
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
            self.expecting, self.expect_until = True, self.clock() + EXPECT_SECONDS
            await self._send('|/utm null')
            await self._send(f'|/accept {to_id(challenger)}')
        elif not (self.expecting and to_id(challenger) == to_id(self.opponent)):
            if self.rejects >= MAX_REJECTS:
                self._count('challenge_ignored')
                return
            self.rejects += 1
            self._count('challenge_rejected')
            await self._send(f'|/reject {to_id(challenger)}', control='reject')

    async def _challenge(self):
        self.want_challenge = False
        if self.mode != 'challenge' or not self.named or not self._idle() or len(self.records) >= self.games:
            return
        self.expecting, self.expect_until = True, self.clock() + EXPECT_SECONDS
        await self._send('|/utm null')
        await self._send(f'|/challenge {to_id(self.opponent)}, {FORMAT}')


REFUSAL_KEYS = frozenset({'not_local', 'flood', 'send_failed', 'unsupported_format', 'wrong_players', 'wrong_owner',
                          'actor_error', 'server_error_line', 'rqid_missing', 'rqid_not_newer', 'unsupported_request',
                          'request_without_update', 'illegal_choice', 'challenge_rejected', 'unknown_room_frames',
                          'bad_global', 'on_game_error', 'actor_busy_at_exit', 'room_closed', 'challenge_ignored',
                          'unverified_room', 'connect_failed'})
