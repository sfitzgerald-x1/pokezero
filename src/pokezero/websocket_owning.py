"""The owning live actor over a Showdown websocket, for LOCAL servers only. No public server, account or credential.

The websocket counterpart of the battle bridge's owning session: the actor and its decisions are unchanged; only the
transport is new. It is a STRICTLY SEQUENTIAL client: one blocking websocket connection, one thread of control, no
event loop, no receive queue of its own (frames wait in the connection's own buffer), and one helper (daemon) thread per
decision, used only to put a timeout on `decide()`.

The loop: receive one frame (with a timeout) and fold it; if that made an actionable request current,
  (a) settle it: fold every frame buffered, until the connection has been quiet for a short window (and, with the
      battle timer on, wait briefly for the request's own timer notice); if a newer request, a wait request or a
      terminal arrives, the earlier request is dead and nothing is ever sent for it; more frames than a bound in one
      settle, drain or scan (not per request) is a flood, and the game is refused with nothing sent; the time one
      settle or drain spends receiving is a budget checked between folds, not a ceiling (a fold already started is
      not interrupted), so stopping at it trades freshness for progress (`drain_time_capped`);
  (b) if the deadline has not passed, checked again after the actor's snapshot is taken and immediately before the
      launch (so no decision is started after the deadline; an expired request goes to its default), run `decide()`
      for it on the helper thread and wait for it, at most until the request's deadline;
  (c) when it returns, fold the frames received meanwhile (again until a quiet window), and send the choice only if
      that request is still current;
  (d) every send is a blocking send with a short timeout; a failed or timed-out send fails the game and ends the client.
If `decide()` has not returned by the deadline, the client attempts one default: the request's precomputed legal choice,
sent only if the buffered frames, read with the same classifier as the ordinary path (without folding), leave that
request current and refuse nothing; otherwise it is suppressed (and a refusal is recorded as the game's cause). Then the
client FAILS: the cause is recorded, the actor is closed if the decision returns within a short wait, the room
is left, and `run()` returns. No further game is played on a client whose decision thread is stuck; that thread is a
daemon, so it cannot keep the process from exiting.

What is kept from the earlier design, unchanged in substance:
- **One dial boundary.** `run()` takes no connector. At the dial the client resolves the URL's host itself (a literal
  address, or `localhost`; no other name), requires every answer to be loopback (127.0.0.0/8 or ::1, an IPv4-mapped form
  only if its IPv4 address is loopback), and opens the TCP socket to those NUMERIC addresses, in order; the websocket
  handshake runs on that socket, so nothing re-resolves; no proxy is used and redirects are not followed. Only plain
  `ws://` without any userinfo is accepted. There is no option to connect anywhere else.
- **One battle.** One battle at a time in the configured format (`gen3randombattle` by default; `gen3ou` or `gen3ubers`
  with a packed team, for local test harnesses) against one named opponent, in an explicit `challenge` or `accept`
  mode, only when idle. At the start (or the first request) the room's `|player|` lines must name this client and that
  opponent, and no seat may have been renamed before the start; otherwise the client leaves. Nothing is folded into the
  actor before that is established. Forfeit is sent only for the room this client joined, once its players are verified;
  frames for other rooms are counted and ignored, and too many end the connection. The configured opponent's challenge
  is found in the whole challenge list; other challenges are rejected only while idle (a bounded number), else ignored
  and counted.
- **Maybe-trapped switches** are OFF by default: they are played only when the caller opts in
  (`maybe_trapped_switches=True`) with an actor that has them on; the two must agree. With them on, a switch the
  request marks maybeTrapped is TENTATIVE, a state of the same machine: from its decision until its outcome is known,
  nothing is folded (frames are held, bounded), so the actor's snapshot stays current. The server either accepts it
  silently (the next battle event shows it: the choice is confirmed to the actor, then the held frames are folded) or
  refuses it: `|error|[Unavailable choice] Can't switch: The active Pokémon is trapped`, then the request re-sent
  with a new rqid, `"update": true` and `trapped: true`. The refusal is recognised at its position in the frame, so a
  re-sent request before it is a request before the switch's outcome, and refused. The re-sent request must be an
  actionable move request with the refused request's moves and a legal move, else the game is refused.
  **The inherited deadline:** the re-sent request is the same turn (the server does not restart the timer), so it
  keeps the refused request's deadline as it stood when the switch was sent, shortened by any notice read while the
  outcome was unknown; from then on a notice can only shorten it and a timer-off only bring it down to the cap.
  The re-sent request then goes through THE decision routine (`_decision`) like any request: not launched after the
  deadline (checked again after its arguments are prepared), lateness decided from the result's ready time before
  anything is folded (no later notice revives a late result), drained, then sent or replaced by the default. Its
  decision is the actor's `retry_trapped_switch` among its moves on the held snapshot; if the deadline passed before
  it could start, the actor is told (`accept_trapped_rejection`: the refused choice released, the refusal filtered)
  and the re-sent request's default is sent. A battle event before the re-sent request is refused; the game ending
  before it is recorded without folding the refusal. Every choice the server accepts is confirmed to the actor before
  the next update is folded, as the bridge's acknowledgement does; a decided choice that is not sent (superseded, or
  replaced by its default) is released with `abandon_choice`. Exactly one trapped error marks the refusal; a request
  after a maybe-trapped switch with no battle event first is refused. The precomputed default is never a
  maybe-trapped switch. Documented limits of this state: the game ending between the refusal and the re-sent request
  is recorded COMPLETE without folding the refusal (the actor closes as aborted); a choice the server later reports as
  stale (it says so only after the next request) has already been confirmed at the update, and the reply is counted;
  the hold has no time bound of its own beyond the game's silence bound (an accepted switch waits for the opponent's
  choice).
- **Requests.** Each `|request|` must be for this client's seat, with an integer rqid greater than every earlier one,
  else the game is refused before anything can be sent; team preview is refused. A request is acted on only if at least
  one battle event was received since the previous request (the flag resets at every request); a request without one
  is refused (`request_without_update`).
- **One deadline** per current request: from its timer notice when the battle timer is on (`|inactive|Time left: …`; a
  later notice can only shorten it; `|inactiveoff|` turns the timer off), else a fixed cap.
- **Control messages** (login, challenge, accept, reject, timer command, leave, forfeit) are sent only when no decision
  is pending, so they cannot delay a deadline; they are capped per game.
- **Endings.** A terminal ends the game in the same thread: the frame's lines up to and including the terminal are
  folded, then the actor is closed, then the result is recorded with the close receipt and reported. An exception in
  begin, feed, decide or close is caught in one place, fails the game with its cause, and is never swallowed.
- **Bounds.** Message size and the library's own frame buffer, lines per game (dropped lines included), lines held
  before the players are verified, frames per settle or drain, choices per game, control messages per game, rejects,
  unknown-room frames, and server silence during a running game. A close that fails (raises or returns a FAILED
  receipt) fails the game and ends the client.

What this client does NOT do (documented limits): it does not process frames while a decision is being computed (they
wait in the connection's buffer; the drain before sending handles them); it does not survive a stuck decision (one
default attempted, which may be suppressed, then it exits and must be restarted); it does not reconnect; it cannot detect an update split across frames
(it trusts the server to deliver a complete update before the request, as observed in local captures); a frame that
arrives while the client is folding earlier ones is timed from when the client reads it, so the time it waited is not
counted against its deadline (the reserve must cover it; the longest fold of each game is recorded); a timer notice sent
before its request is not applied (the fixed cap is used; the pinned server sends the request first); while a
maybe-trapped switch's outcome is unknown, frames are classified as they arrive (notices applied, requests and refusals
recognised) but folded into the actor only once the outcome is known.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import random
import re
import socket
import struct
import sys
import threading
import time
from typing import Any, Callable

from .live_protocol_actor import _actionable, _packet, _terminal

FORMAT = 'gen3randombattle'
TEAM_FORMATS = ('gen3ou', 'gen3ubers')   # formats played with the caller's packed team (local test harnesses)
MAX_MESSAGE_BYTES = 1 << 18      # one websocket message
MAX_LIBRARY_QUEUE = (256, 128)   # frames the websocket library buffers before it stops reading the socket (high, low)
MAX_GAME_LINES = 50_000          # lines per game, dropped lines included
MAX_HELD_LINES = 2000            # lines held while a maybe-trapped switch's outcome is unknown (folded once it is)
MAX_PREFIX_LINES = 400           # lines held before the room's players are verified (folded once they are)
MAX_DRAIN_FRAMES = 512           # frames folded in one settle or drain; more is a flood (the game is refused, nothing sent)
QUIET_SECONDS = 0.02             # a settle or drain ends only after this long with no frame (the library's reader catches up)
GAME_SILENCE_SECONDS = 600.0     # a running game with no frame from the server for this long ends the client
MAX_GAME_SENDS = 2_000           # choices sent per game
MAX_UNKNOWN_FRAMES = 200         # frames for rooms this client did not join, per connection
MAX_CONTROL_SENDS = 50           # login, challenge, accept, reject, timer, leave and forfeit messages, per game
MAX_REJECTS = 20                 # challenges rejected per connection; later unwanted challenges are ignored and counted
LOGIN_SECONDS = 60.0             # the server names this client
EXPECT_SECONDS = 120.0           # a sent challenge or accept opens its battle room
NOTICE_GRACE_SECONDS = 0.5       # a request's own timer notice, normally the server's next frame
DECISION_CAP_SECONDS = 10.0      # deadline while no timer notice has been seen for the request: conservative, since the
                                 # client cannot know the server's limit then (Showdown's ladder per-turn maximum is 150 s;
                                 # measured decisions are under 2 s); the request's first notice replaces it
MAX_DRAIN_SECONDS = 0.1          # total time one settle (beyond its notice wait) or drain may read, however frames trickle
DEADLINE_RESERVE_SECONDS = 5.0   # the default goes out this long before the notice's limit (more than a send timeout);
                                 # with less than twice that left, at half the time left
SEND_TIMEOUT_SECONDS = 2.0       # a blocking send that has not completed by then fails (kernel send timeout)
CLOSE_WAIT_SECONDS = 5.0         # after a stuck decision, how long the client waits for it before giving up the close
POLL_SECONDS = 0.25              # the longest receive wait between checks of the login and challenge deadlines
_TIME_LEFT = re.compile(r'^\|inactive\|Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?$')

# Messages a Showdown server adds to a battle room that the simulator's player stream never carries.
ROOM_ONLY = frozenset({
    'init', 'title', 'noinit',
    'j', 'J', 'join', 'l', 'L', 'leave', 'n', 'N', 'name',
    'c', 'c:', 'chat', 'raw', 'html', 'uhtml', 'uhtmlchange', 'notify', 'tempnotify', 'popup', 'hidelines',
    'unlink', 'bigerror', 'chatmsg', 'chatmsg-raw', 'badge', 'controlshtml', 'fieldhtml', 'selectorhtml',
})
DROPPED_KEYS = frozenset(ROOM_ONLY | {'player(departure or rejoin)', '(text)', '(after terminal)'})
NOT_EVENTS = frozenset({'request', 'error', 't:', 'inactive', 'inactiveoff', 'player'})
# The server's replies to a choice that carried an OUTDATED rqid (server/room-battle.ts, choose(): the choice is ignored
# and the game is unaffected). Every choice this client sends carries its rqid, so a stale choice can only draw one of
# these; it is counted, never taken as a rejection of the current request, and nothing is resent.
# The server's reply to a switch the simulator refused because the active Pokémon turned out to be trapped
# (sim/side.ts, chooseSwitch -> emitChoiceError with an update): this error, then the request re-sent with a new rqid,
# `"update": true` and `trapped: true` (server/room-battle.ts: a re-sent request does not restart the turn timer).
TRAPPED_SWITCH_ERROR = "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped"
STALE_CHOICE_REPLIES = frozenset({
    "|error|[Invalid choice] Sorry, too late to make a different move; the next turn has already started",
    "|error|[Invalid choice] There's nothing to choose",
})


class Refused(Exception):
    """The client stops a game or refuses a connection: cause is a short stable label."""

    def __init__(self, cause: str, message: str = ''):
        super().__init__(message or cause)
        self.cause = cause


class _Stop(Exception):
    """Internal: the connection ends (its cause is already recorded in stop_cause)."""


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
    path = (parts.path or '/') + (f'?{parts.query}' if parts.query else '')
    return _local_numerics(host, port, resolve), port, path


def _local_numerics(host: Any, port: int, resolve: Callable) -> tuple[str, ...]:
    """The numeric loopback addresses of `host`, or Refused('not_local'): a literal address must be loopback; the name
    `localhost` must resolve to loopback addresses only; no other name is accepted (and none is resolved)."""
    if type(host) is not str or not host:
        raise Refused('not_local', 'a host name or address is required')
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
    return tuple(numerics)


_MISSING = object()   # search_factory: a raw factory without the maybe-trapped flag is not taken as having it off


def search_factory(raw_factory, *, host: str, port: int, rung: str, telemetry_path, search_tables: str | None = None,
                   cell=None, resolve: Callable = socket.getaddrinfo, **client_options):
    """The raw v5 `raw_factory` with the search arm, for play over this transport: the actor searches through
    depthn_live_actor.Client.for_ladder (the deadline fallback on the battle timer's notices, which this client folds with
    their receipt times), naming the search-table pin `search_tables` on every request, and writes one telemetry row per
    decision to the fresh file `telemetry_path` (gpu_engine.v5_live_search.search_factory).

    The search server must be LOCAL, by the same rule as the websocket: a loopback literal, or `localhost` resolving to
    loopback addresses only; it is dialled at that numeric address (IPv4 first), so nothing re-resolves the name. There is
    no option to reach another host. For the timer evidence to exist, the websocket client must play with the battle timer
    on; without it every decision plays raw (cause timer_unavailable).

    Maybe-trapped switches cannot be enabled through this factory: a raw factory whose `allow_maybe_trapped_switches` is
    not exactly False, or that has no such attribute, is refused (cause maybe_trapped_search) before the host is checked,
    the search client or backend is built, or the telemetry file is created. The search arm's held-row handling for a
    refused tentative switch is not qualified over this transport. Scope: the guarantee belongs to this supported
    websocket search factory; the transport accepts caller-supplied actors and does not itself prohibit every search
    actor with the flag on; the generic v5 implementation (gpu_engine.v5_live_search) is unchanged."""
    if getattr(raw_factory, 'allow_maybe_trapped_switches', _MISSING) is not False:   # identity: a missing flag is refused
        raise Refused('maybe_trapped_search', 'the search arm plays with maybe-trapped switches off; this raw factory enables them')
    if type(port) is not int or isinstance(port, bool) or not 0 < port < 65536:
        raise Refused('not_local', 'a search server port in 1..65535 is required')
    numerics = _local_numerics(host, port, resolve)
    numeric = next((n for n in numerics if ':' not in n), numerics[0])
    home, mechanics = _search_home(raw_factory, client_options)
    from .depthn_live_actor import Client
    from gpu_engine.v5_live_search import search_factory as build
    client = Client.for_ladder(numeric, port, rung=rung, search_tables=search_tables, **client_options,
                               **({} if home is None else dict(set_source=home)),
                               **({} if mechanics is None else dict(mechanics_revision=mechanics)))
    return build(raw_factory, client=client, telemetry_path=telemetry_path, cell=cell)


def _search_home(raw_factory, client_options):
    """(home, mechanics revision) a search arm's requests name: the raw factory's own declared set source and mechanics
    revision (its contract's set_source and mechanics_revision; (None, None) for the default, whose requests are
    unchanged), never caller options. A declared contract must be exactly ActorContract.for_set_source(home, mechanics)
    but for the archive's checkpoint, model configuration and the declarations the archive carries (self_moves,
    set_posterior_law, feature masks); anything else is refused (a declared mechanics revision without a declared set
    source included)."""
    for option in ('set_source', 'mechanics_revision'):
        if option in client_options:
            raise Refused('set_source', f"the search arm's {option} is its raw factory's own; it is not a client option")
    contract = getattr(raw_factory, 'contract', None)
    home = getattr(contract, 'set_source', None)
    mechanics = getattr(contract, 'mechanics_revision', None)
    if home is None and mechanics is not None:
        raise Refused('set_source', f'the raw factory declares mechanics revision {mechanics!r} on the default set source')
    if home is None:
        return None, None
    from dataclasses import replace
    from .live_protocol_actor import ActorContract
    try:
        expected = replace(ActorContract.for_set_source(home, mechanics), checkpoint_sha256=contract.checkpoint_sha256,
                           model_config_sha256=contract.model_config_sha256, feature_masks=contract.feature_masks,
                           self_moves=contract.self_moves, set_posterior_law=contract.set_posterior_law)
    except ValueError as error:
        raise Refused('set_source', f'the raw factory declares set source {home!r}: {error}') from None
    if type(contract) is not ActorContract or contract != expected:
        raise Refused('set_source', f"the raw factory's contract is not set source '{home}''s (ActorContract.for_set_source)")
    return home, mechanics


def _uri(numeric, port, path):
    return f'ws://[{numeric}]:{port}{path}' if ':' in numeric else f'ws://{numeric}:{port}{path}'


def _send_timeout(sock, seconds):
    """A kernel send timeout (SO_SNDTIMEO): a blocking send that cannot complete in time raises instead of hanging.
    Receives are unaffected."""
    whole = int(seconds)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack('ll', whole, int((seconds - whole) * 1e6)))


def _open_websocket(numerics: tuple, port: int, path: str):
    """The real dial: a TCP socket to the first checked numeric address that accepts, then the websocket handshake on
    it with the synchronous client (no re-resolve, no proxy, no redirect followed), message size bounded, sends bounded
    by a kernel send timeout."""
    from websockets.sync.client import connect
    error = None
    sock = None
    for numeric in numerics:
        family = socket.AF_INET6 if ':' in numeric else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.settimeout(10)
        try:
            sock.connect((numeric, port))
            break
        except OSError as caught:
            sock.close()
            error, sock = caught, None
    if sock is None:
        raise error
    sock.settimeout(None)
    _send_timeout(sock, SEND_TIMEOUT_SECONDS)
    return connect(_uri(numeric, port, path), sock=sock, **CONNECT_OPTIONS)


CONNECT_OPTIONS = dict(proxy=None, max_size=MAX_MESSAGE_BYTES, max_queue=MAX_LIBRARY_QUEUE, ping_interval=None,
                       open_timeout=10, close_timeout=2)


# ----- records -----

@dataclass
class SendRecord:
    kind: str            # decision or watchdog_default
    rqid: int
    choice: str
    turn: int | None
    received_at: float   # the request's frame was received
    started_at: float | None   # its decision started (None for a default)
    ready_at: float      # the choice was ready
    sent_at: float       # the blocking send completed

    def to_dict(self) -> dict:
        return dict(kind=self.kind, rqid=self.rqid, choice=self.choice, turn=self.turn,
                    wait_seconds=None if self.started_at is None else self.started_at - self.received_at,
                    decide_seconds=None if self.started_at is None else self.ready_at - self.started_at,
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
    counts: Counter = field(default_factory=Counter)    # superseded, watchdog_defaults, notice_timeouts, ...
    timer_lines: int = 0
    started_at: float = 0.
    ended_at: float | None = None
    close: str | None = None            # the actor's close receipt status (or why it was not closed)
    max_fold_seconds: float = 0.        # the longest begin+feed of one frame (frames behind it waited that long)

    def to_dict(self) -> dict:
        send = [s.sent_at - s.received_at for s in self.sends]
        return dict(room=self.room, username=self.username, owner=self.owner, status=self.status, winner=self.winner,
                    terminal=self.terminal, cause=self.cause, detail=self.detail, sends=[s.to_dict() for s in self.sends],
                    dropped=dict(sorted(self.dropped.items())), counts=dict(sorted(self.counts.items())),
                    timer_lines=self.timer_lines, close=self.close, max_send_seconds=max(send) if send else None,
                    max_fold_seconds=self.max_fold_seconds,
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


def notice_deadline(at: float, left: float) -> float:
    """When the default must go out for a request whose timer notice, read at `at`, gave `left` seconds: the time left
    minus the reserve, or half the time left when less than twice the reserve remains."""
    return at + max(left - DEADLINE_RESERVE_SECONDS, left / 2)


def _daemon_call(fn, *args) -> Future:
    """Run fn(*args) on a new DAEMON thread and return its future: a decision that never returns cannot keep the
    process from exiting once the client has given up on it."""
    future = Future()
    future.set_running_or_notify_cancel()
    def run():
        try:
            result = fn(*args)
        except BaseException as error:
            future.set_exception(error)
        else:
            future.set_result(result)
    threading.Thread(target=run, name='websocket-owning-decide', daemon=True).start()
    return future


def default_choice(packet: dict) -> str:
    """A legal choice for `packet` without the model: the first usable move, else the first legal switch."""
    from .showdown import _legal_action_mask
    from .live_protocol_actor import _request_targets
    targets = _request_targets(packet)
    for action, ok in enumerate(_legal_action_mask(packet)):
        if ok:
            return f'move {action + 1}' if action < 4 else f'switch {targets[action - 4] + 1}'
    raise Refused('unsupported_request', 'no legal action in the request')


def _move_ids(packet: dict) -> list:
    """The active Pokémon's move ids in the request (empty when it has none)."""
    active = packet.get('active')
    row = active[0] if isinstance(active, list) and active and isinstance(active[0], dict) else {}
    moves = row.get('moves')
    return [m.get('id') if isinstance(m, dict) else None for m in moves] if isinstance(moves, list) else []


def _legal(packet: dict, *, allow_maybe_trapped: bool = False) -> frozenset:
    from .showdown import _legal_action_mask
    from .live_protocol_actor import _request_targets
    targets = _request_targets(packet)
    return frozenset(f'move {a + 1}' if a < 4 else f'switch {targets[a - 4] + 1}'
                     for a, ok in enumerate(_legal_action_mask(packet, allow_maybe_trapped=allow_maybe_trapped)) if ok)


# ----- the client -----

class WebsocketOwningClient:
    """One websocket connection for one username playing one battle at a time with one owning actor, against one named
    opponent, on a LOCAL server. Public entry point: run(), which blocks until the client is done.

    Every actor call except `decide` runs on the calling thread; `decide` runs on one helper thread only so that its
    wait can time out. While it runs, the calling thread does nothing but wait for it."""

    def __init__(self, actor, *, username: str, websocket_url: str, opponent: str, mode: str, games: int = 1,
                 timer: bool = True, on_game: Callable | None = None, stream_start: int = 1, decide: Callable | None = None,
                 battle_tag: str | None = None, clock: Callable = time.monotonic, resolve: Callable = socket.getaddrinfo,
                 decision_cap: float = DECISION_CAP_SECONDS, poll: float = POLL_SECONDS, retry: Callable | None = None,
                 maybe_trapped_switches: bool = False, battle_format: str = FORMAT, team: str | None = None):
        if mode not in ('challenge', 'accept'):
            raise ValueError("mode is 'challenge' or 'accept'")
        if type(username) is not str or not to_id(username) or type(opponent) is not str or not to_id(opponent):
            raise ValueError('a username and a named opponent are required')
        if to_id(username) == to_id(opponent):
            raise ValueError('the opponent must be another user')
        if type(games) is not int or games < 1:
            raise ValueError('a positive game count is required')
        flag = getattr(actor, 'allow_maybe_trapped_switches', False)
        if type(flag) is not bool or type(maybe_trapped_switches) is not bool:
            raise ValueError("the maybe-trapped switch settings must be bools")
        # OFF by default: maybe-trapped switches are played only when the caller opts in AND the actor has them on.
        # An actor with them on given to a client that did not opt in is refused (as before the opt-in existed), and
        # an opt-in with an actor that has them off is refused too: the two must agree.
        if flag is not maybe_trapped_switches:
            raise ValueError("maybe-trapped switches are opt-in: pass maybe_trapped_switches=True with an actor that has "
                             "them on, or neither")
        self.maybe_trapped = flag                # the setting, fixed for this client's life
        # The format: gen3randombattle (no team) by default; a team format needs the caller's packed team.
        if battle_format == FORMAT:
            if team is not None:
                raise ValueError(f'{FORMAT} is played without a team')
        elif battle_format in TEAM_FORMATS:
            if type(team) is not str or not team or any(ch in team for ch in '\n\r'):
                raise ValueError(f'{battle_format} needs a packed team (one line)')
        else:
            raise ValueError(f'the format is {FORMAT} or one of {TEAM_FORMATS}')
        self.format, self.team = battle_format, team
        local_endpoint(websocket_url, resolve=resolve)    # refuse early; the dial checks again
        self.url, self.resolve = websocket_url, resolve
        self.actor, self.username, self.opponent, self.mode = actor, username, opponent, mode
        self.games, self.timer, self.on_game, self.stream_id = games, timer, on_game, stream_start
        self.decide_fn, self.retry_fn, self.battle_tag, self.clock = decide, retry, battle_tag, clock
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
        self.conn = None
        self.decision = None                     # the decide() future while one runs (or after one got stuck)

    def _require_same_flag(self):
        if getattr(self.actor, 'allow_maybe_trapped_switches', False) is not self.maybe_trapped:
            raise Refused('actor_changed', "the actor's maybe-trapped switch setting changed after construction")

    def _count(self, key):
        self.refusals[key if key in REFUSAL_KEYS else 'other'] += 1

    def _running(self, g=None):
        g = self.game if g is None else g
        return g is not None and g is self.game and g['record'].status == 'RUNNING'

    # ----- entry -----
    def run(self):
        """Play on the local server at the URL given at construction, until `games` have been recorded or the
        connection ends. Blocks."""
        self._run(_open_websocket)

    def _run(self, opener):
        numerics, port, path = local_endpoint(self.url, resolve=self.resolve)   # the dial boundary's own check
        try:
            conn = opener(numerics, port, path)
        except Exception as error:
            self.stop_cause = ('connect_failed', f'{type(error).__name__}: {error}'[:300])
            raise Refused('connect_failed', self.stop_cause[1]) from None
        self.conn = conn
        self.login_until = self.clock() + LOGIN_SECONDS
        try:
            while not self.finished:
                self._step()
        except _Stop:
            pass
        finally:
            try:
                if self._running():
                    cause, detail = self.stop_cause or ('disconnect', 'the client stopped')
                    self._end_game('FAILED', cause, detail)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    def _step(self):
        """One turn of the loop: deadlines and control messages (never while a decision is pending), one frame, and
        the decision it made due. Every refusal or failure is handled here, in one place."""
        self._tick()
        if self.finished:
            return
        got = self._recv(self._idle_timeout())
        if got is None:
            return
        try:
            self._process(*got)
            self._serve()
        except _Stop:
            raise
        except Refused as error:
            self._refuse(error.cause, str(error))
        except Exception as error:
            self._refuse('actor_error', f'{type(error).__name__}: {error}'[:1000])

    def _tick(self):
        now = self.clock()
        if not self.named and self.login_until is not None and now >= self.login_until:
            self.stop_cause, self.finished = ('login_timeout', 'the server did not name this client'), True
            return
        if self.expecting and self.expect_until is not None and now >= self.expect_until:
            self.stop_cause, self.finished = ('challenge_timeout', 'no battle room opened for the challenge'), True
            return
        if self._running() and now - self.game['last_frame_at'] >= GAME_SILENCE_SECONDS:
            self.stop_cause = ('server_silent', 'no frame from the server for the running game')
            self._end_game('FAILED', *self.stop_cause)
            self.finished = True
            return
        if self.want_challenge:
            self.want_challenge = False
            if self.mode == 'challenge' and self.named and self._idle() and len(self.records) < self.games:
                self.expecting, self.expect_until = True, self.clock() + EXPECT_SECONDS
                self._send(f"|/utm {self.team or 'null'}")
                self._send(f'|/challenge {to_id(self.opponent)}, {self.format}')

    def _idle_timeout(self):
        now, times = self.clock(), [self.poll]
        if not self.named and self.login_until is not None:
            times.append(self.login_until - now)
        if self.expecting and self.expect_until is not None:
            times.append(self.expect_until - now)
        if self._running():
            times.append(self.game['last_frame_at'] + GAME_SILENCE_SECONDS - now)
        return max(0., min(times))

    def _recv(self, timeout):
        """One frame from the connection's buffer, waiting at most `timeout`; None if none arrived. The end of the
        connection, a reader error or a binary message ends the client."""
        try:
            raw = self.conn.recv(timeout=timeout)
        except TimeoutError:
            return None
        except Exception as error:
            name = type(error).__name__
            if name in ('ConnectionClosedOK', 'EOFError'):
                self.stop_cause = self.stop_cause or ('disconnect', 'the server closed the connection')
            else:
                self.stop_cause = self.stop_cause or ('reader_error', f'{name}: {error}'[:500])
            raise _Stop() from None
        if not isinstance(raw, str):
            self.stop_cause = ('reader_error', 'a binary message')
            raise _Stop()
        return raw, self.clock()

    # ----- sending -----
    def _send(self, text: str, *, control=True) -> float:
        """Every outgoing message: a blocking send with a timeout; control messages are capped per game. A failed or
        timed-out send fails the game and ends the client."""
        if control:
            self.control_sends += 1
            if self.control_sends > MAX_CONTROL_SENDS:
                self.stop_cause = ('flood', 'too many control messages to send')
                if self._running():
                    self._end_game('FAILED', 'flood', self.stop_cause[1])
                self.finished = True
                raise _Stop()
        try:
            self.conn.send(text)
        except Exception as error:
            self.stop_cause = ('send_failed', f'{type(error).__name__}: {error}'[:300])
            if self._running():
                self._end_game('FAILED', 'send_failed', self.stop_cause[1])
            self.finished = True
            raise _Stop() from None
        return self.clock()

    def _send_choice(self, g, c, choice, kind_, started_at, ready_at):
        """The only way a choice leaves: for the joined, running room; for the current request; if that request is
        actionable and not yet answered; and only a choice legal in it. Anything else is dropped and counted."""
        if not self._running(g) or g['current'] is not c or c['answered'] or not c['actionable']:
            g['record'].counts['outbox_drops'] += 1
            return False
        if choice not in c['legal']:
            raise Refused('illegal_choice', f'{choice} is not legal in request {c["rqid"]}')
        if len(g['record'].sends) >= MAX_GAME_SENDS:
            raise Refused('flood', 'too many choices in one game')
        c['answered'] = True
        sent_at = self._send(f"{g['room']}|/choose {choice}|{c['rqid']}", control=False)
        if sent_at > c['deadline']:
            g['record'].counts['late_sends'] += 1   # completed after the deadline the client knew
        g['record'].sends.append(SendRecord(kind=kind_, rqid=c['rqid'], choice=choice, turn=c['turn'],
                                            received_at=c['received_at'], started_at=started_at,
                                            ready_at=ready_at, sent_at=sent_at))
        return True

    # ----- frames -----
    def _process(self, raw: str, at: float):
        room, lines = split_frame(raw)
        if not room:
            for line in lines:
                try:
                    self._global(line)
                except _Stop:
                    raise
                except Refused as error:
                    self._count(error.cause)
                except Exception:
                    self._count('bad_global')   # a malformed global line never touches the game
            return
        g = self.game
        if g is not None and room == g['room']:
            if g['record'].status == 'RUNNING':
                g['last_frame_at'] = at
                self._room_frame(lines, at)
            return
        if not self._running() and self.expecting and room.startswith('battle-') and '|init|battle' in lines:
            self._join(room, lines, at)
            return
        self._count('unknown_room_frames')   # never answered, never forfeited
        if self.refusals['unknown_room_frames'] > MAX_UNKNOWN_FRAMES:
            self.stop_cause, self.finished = ('flood', 'too many frames for rooms this client did not join'), True
            raise _Stop()

    def _join(self, room, lines, at):
        self.expecting, self.expect_until, self.login_until, self.control_sends = False, None, None, 0
        record = GameRecord(room=room, username=self.username, started_at=self.clock())
        self.records.append(record)
        self.game = dict(room=room, record=record, began=False, started=False, live=False, seats={}, timer_on=False,
                         timer_off=False, last_rqid=None, event_since_request=False, current=None, prefix=[],
                         lines=0, identity_ok=False, identity_conflict=False, last_frame_at=at,
                         pending=None, holding=False, held=[])
        if self.format not in room.split('-'):
            raise Refused('unsupported_format', f'room {room} is not {self.format}')
        if self.timer:
            self._send(f'{room}|/timer on')
        self._room_frame(lines, at)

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
                else:   # after the start, a seat now names someone else: not the verified pairing any more
                    raise Refused('identity_changed', f'{seat} is now {name!r} after the start')
            if line == '|start':
                g['started'] = True
            if k in ('inactive', 'inactiveoff'):
                g['record'].timer_lines += 1
            if k == '-message' and 'due to inactivity' in line:
                g['record'].counts['inactivity_messages'] += 1   # a player lost on the battle timer
            kept.append(line)
        return kept

    def _identity(self):
        """Whether the room's players are this client and the configured opponent (known once both seats are named)."""
        g = self.game
        names = {to_id(n) for n in g['seats'].values()}
        return not g['identity_conflict'] and names == {to_id(self.username), to_id(self.opponent)}

    def _room_frame(self, lines, at):
        """One frame of the joined room: classified (`_classify`), then folded into the actor; a terminal then ends the
        game: fold through the terminal, close the actor, record, leave."""
        classified = self._classify(lines, at)
        if classified is None:
            return
        lines, terminal, event = classified
        g = self.game
        p = g['pending']
        if g['holding']:
            # A maybe-trapped switch is pending (deciding, sent, or refused and being re-decided): nothing is folded,
            # so the actor's snapshot stays current for its retry. Released on its outcome.
            g['held'].extend(lines)
            if terminal is None and len(g['held']) > MAX_HELD_LINES:
                raise Refused('flood', 'too many lines held during a maybe-trapped switch')
            if terminal is not None and p is not None and p['rejected']:
                # The game ended before the refused switch was re-decided: the held rejection cannot be folded without
                # its retry, so the game is recorded without folding them (the actor closes as aborted).
                g['record'].counts['terminal_during_trapped_retry'] += 1
                g['held'], g['holding'], g['pending'] = [], False, None
                g['record'].terminal = terminal
                g['record'].winner = terminal.split('|')[2] if kind(terminal) == 'win' else None
                self._end_game('COMPLETE')
                self._send(f"{g['room']}|/leave")
                return
            if terminal is None and not (event and p is not None and not p['rejected']):
                return
            lines, g['held'], g['holding'] = g['held'], [], False   # accepted (a battle event, no refusal), or the end
        if p is not None and (event or terminal is not None) and not p['rejected']:
            self._confirm(g, p)
        if not lines:
            return
        self._fold(lines, at)
        if terminal is not None:
            g['record'].terminal = terminal
            g['record'].winner = terminal.split('|')[2] if kind(terminal) == 'win' else None
            self._end_game('COMPLETE')
            self._send(f"{g['room']}|/leave")

    def _classify(self, lines, at):
        """THE classifier for the joined room's frames, used by the ordinary path and by the stuck-decision scan alike
        (so a frame kind cannot be handled in one and forgotten in the other). It never touches the actor: it filters
        and counts lines, checks the players (a seat replacement or a wrong pairing refuses the game), counts the
        server's stale-choice replies, refuses any other server error, makes a request current, applies timer notices,
        and finds the terminal. Returns (the lines to fold, the terminal or None), or None when the frame ended the
        game (the room closed, or the wrong players). Raises Refused for a refusal."""
        g = self.game
        lines = self._forwarded(lines)
        if not lines:
            return [], None, False
        if g['identity_conflict'] or (not g['identity_ok'] and any(l == '|start' or l.startswith('|request|') for l in lines)):
            if not self._identity():
                self._end_game('REFUSED', 'wrong_players', 'the room does not pair this client with its opponent')
                self._send(f"{g['room']}|/leave")
                return None
            g['identity_ok'] = True
        stale = [line for line in lines if line in STALE_CHOICE_REPLIES]
        if stale:   # the server ignored a choice with an outdated rqid: counted, never resent, the game goes on
            g['record'].counts['stale_choice_replies'] += len(stale)
            lines = [line for line in lines if line not in STALE_CHOICE_REPLIES]
            if not lines:
                return [], None, False
        p = g['pending']
        # The simulator's refusal of a maybe-trapped switch is expected exactly once, for a tentative switch not yet
        # refused; it is recognised at its position in the frame (below), so a re-sent request before it is a request
        # before the switch's outcome (refused by `_request`). Any other error line, or a second refusal, refuses.
        expected = (TRAPPED_SWITCH_ERROR if p is not None and p['tentative'] and not p['rejected']
                    and lines.count(TRAPPED_SWITCH_ERROR) == 1 else None)
        errors = [line for line in lines if kind(line) == 'error' and line != expected]
        if errors:
            raise Refused('server_error_line', ' '.join(errors)[:1000])
        event = early_event = False
        terminal = None
        for index, line in enumerate(lines):
            k = kind(line)
            if k in ('deinit', 'expire'):
                self._end_game('FAILED', 'room_closed', f'the server closed the room ({k})')
                return None
            if line == '|start':
                g['live'] = True
            elif expected is not None and line == expected:
                if p['events']:   # the simulator refuses before anything else happens: a battle event first is a protocol error
                    raise Refused('trapped_retry_protocol', 'a battle event before the refusal of the maybe-trapped switch')
                p['rejected'] = True   # the simulator refused the maybe-trapped switch: the re-sent request comes next
                g['record'].counts['trapped_rejections'] += 1
            elif line.startswith('|request|'):
                self._request(line, at)
            elif line.startswith('|inactive|Battle timer is ON'):
                g['timer_on'] = True
            elif line.startswith('|inactiveoff|'):
                g['timer_on'], g['timer_off'] = False, True
                c = g['current']
                if c is not None:
                    c['notice'] = True   # no notice is coming: no wait for one
                    c['deadline'] = min(c['deadline'], c['received_at'] + self.decision_cap)
            elif _TIME_LEFT.fullmatch(line):
                g['timer_on'] = True
                self._notice(line, at)
            elif _terminal(line):
                g['current'], terminal = None, line
                after = len(lines) - index - 1
                if after:
                    g['record'].dropped['(after terminal)'] += after
                lines = lines[:index + 1]   # nothing after a terminal is the game's
                break
            elif g['live'] and k not in NOT_EVENTS and line != '|':
                g['event_since_request'] = event = True
                if p is not None:
                    p['events'] = True
                if p is not None and p['rejected'] and not p['rerequested']:
                    early_event = True   # a battle event before the request re-sent after a refused switch
        if terminal is not None and not (g['identity_ok'] and g['started']):
            raise Refused('unverified_room', 'the game ended before its players and start were verified')
        if early_event and terminal is None:
            raise Refused('trapped_retry_protocol', 'a battle event before the request re-sent after a refused switch')
        return lines, terminal, event

    def _fold(self, lines, at):
        """Feed lines to the actor (its begin first). Nothing is folded before the room's players are verified."""
        g = self.game
        owner = self._owner_seat()
        if not g['identity_ok'] or owner is None:
            g['prefix'].extend(lines)
            if len(g['prefix']) > MAX_PREFIX_LINES:
                raise Refused('flood', 'too many lines before the players were verified')
            return
        lines, g['prefix'] = tuple(g['prefix']) + tuple(lines), []
        g['record'].owner = owner
        battle_id = self._battle_id()
        if self.decision is not None and not self.decision.done():
            raise Refused('actor_busy', 'a decision is still running')   # never reached: a stuck decision ends the client
        started = self.clock()
        if not g['began']:
            g['began'] = True   # a begin that raises still gets its actor closed
            self._require_same_flag()
            stream_id, self.stream_id = self.stream_id, self.stream_id + 1   # consumed even if begin fails
            self.actor.begin_game(battle_id=battle_id, owner=owner, seed=self._seed(), stream_id=stream_id)
        self.actor.accept_owner_stream(battle_id=battle_id, owner=owner, generation=self.actor.generation,
                                       prefix_sha256=self.actor.prefix_sha256, lines=lines, received_at=at)
        g['record'].max_fold_seconds = max(g['record'].max_fold_seconds, self.clock() - started)

    def _request(self, line, at):
        """A request becomes current the moment its frame is scanned; refused before anything can be sent for it."""
        g = self.game
        try:
            raw = json.loads(line[len('|request|'):])
            side, rqid = (raw.get('side') or {}).get('id'), raw.get('rqid')
        except (ValueError, AttributeError):
            raise Refused('unsupported_request', 'an unreadable request') from None
        if type(rqid) is not int:
            raise Refused('rqid_missing', 'a request without an integer rqid')
        mine = next((seat for seat, name in g['seats'].items() if to_id(name) == to_id(self.username)), None)
        if side not in ('p1', 'p2') or (mine is not None and side != mine) or (g['record'].owner not in (None, side)):
            raise Refused('wrong_owner', f'a request for {side!r}, not this client\'s seat')
        g['record'].owner = side
        packet = _packet(line, side)
        if g['last_rqid'] is not None and rqid <= g['last_rqid']:
            raise Refused('rqid_not_newer', f"request rqid {rqid} after {g['last_rqid']}")
        if packet.get('teamPreview'):
            raise Refused('unsupported_request', 'team preview is not supported')
        g['last_rqid'] = rqid
        actionable = bool(_actionable(packet))
        p = g['pending']
        if p is not None and not p['rejected'] and not p['events']:
            # A request with no battle event since this client's choice was sent: the choice's outcome is unknown (a
            # tentative switch), or it cannot be confirmed before the next decision (any choice, with the setting on).
            if p['tentative']:
                raise Refused('trapped_retry_protocol', f'request {rqid} after a maybe-trapped switch, before its outcome')
            raise Refused('request_without_update', f'request {rqid} arrived without a battle update since the choice')
        if p is not None and p['rejected'] and not p['rerequested']:
            # The request the server re-sends after refusing a maybe-trapped switch: the same turn (no battle event in
            # between, the timer not restarted), so it keeps the refused request's deadline. It must be an actionable
            # move request that now says trapped, with a legal move; anything else is refused, nothing sent.
            active = (packet.get('active') or [{}])[0] if isinstance(packet.get('active'), list) else {}
            legal = _legal(packet)
            if not (actionable and packet.get('update') is True and not packet.get('forceSwitch')
                    and isinstance(active, dict) and active.get('trapped') is True
                    and _move_ids(packet) == p['moves'] and any(x.startswith('move ') for x in legal)):
                raise Refused('trapped_retry_incompatible',
                              f'request {rqid} after a refused maybe-trapped switch is not a trapped move request')
            p['rerequested'] = True
            g['event_since_request'] = False
            # The inherited deadline: the refused request's, as it stood when the switch was sent, shortened by any
            # notice read since; `noticed` is set, so a notice read from now on can only shorten it, and a timer-off
            # can only bring it down to the conservative cap.
            g['current'] = dict(rqid=rqid, actionable=True, answered=False, received_at=at, legal=legal,
                                need_notice=False, notice=True, deadline=p['deadline'], noticed=True,
                                decision_started=False, default=default_choice(packet), turn=p['turn'], retry=True)
            return
        if actionable and not g['event_since_request']:
            raise Refused('request_without_update', f'request {rqid} arrived without a battle update since the previous one')
        g['event_since_request'] = False
        if not actionable:
            g['current'] = None
            return
        # With the timer on, or requested by this client (the server may turn it on just after the first request, as
        # observed locally), the request's own notice is awaited, briefly, so the deadline fallback has its bank.
        need_notice = g['timer_on'] or (self.timer and not g['timer_off'])
        g['current'] = dict(rqid=rqid, actionable=True, answered=False, received_at=at, moves=_move_ids(packet),
                            legal=_legal(packet, allow_maybe_trapped=self.maybe_trapped),
                            need_notice=need_notice, notice=not need_notice, deadline=at + self.decision_cap,
                            noticed=False, decision_started=False, default=default_choice(packet), turn=None)

    def _notice(self, line, at):
        g = self.game
        c, p = g['current'], g['pending']
        if c is not None and not c['answered']:
            self._apply_notice(c, line, at)
        elif p is not None and p['tentative'] and not p['rerequested']:
            # A notice between a tentative switch and its outcome belongs to the same request (the same turn and
            # timer): it can only shorten the deadline the re-sent request inherits, never extend it.
            turn, bank, grace = (int(x or 0) for x in _TIME_LEFT.fullmatch(line).groups())
            p['deadline'] = min(p['deadline'], notice_deadline(at, min(turn, bank + grace)))
            g['record'].counts['notices_during_tentative'] += 1

    def _apply_notice(self, c, line, at):
        """The request's first notice replaces the conservative cap; a later one can only shorten the deadline. A
        notice first read after its decision started is counted: its time may already be partly spent."""
        turn, bank, grace = (int(x or 0) for x in _TIME_LEFT.fullmatch(line).groups())
        deadline = notice_deadline(at, min(turn, bank + grace))
        c['deadline'] = deadline if not c['noticed'] else min(c['deadline'], deadline)
        c['noticed'] = c['notice'] = True
        if c['decision_started']:
            self.game['record'].counts['notices_after_decision_start'] += 1

    def _owner_seat(self):
        g = self.game
        return g['record'].owner or next((seat for seat, name in g['seats'].items() if to_id(name) == to_id(self.username)), None)

    def _battle_id(self):
        g = self.game
        return g['room'] if self.battle_tag is None else f"{g['room']}~{self.battle_tag}"

    def _seed(self):
        return int.from_bytes(hashlib.sha256(self._battle_id().encode()).digest()[:4], 'big')

    # ----- the decision -----
    def _serve(self):
        """Serve the current request, and repeat while folding made a newer actionable request current. An ordinary
        request is first settled (its buffered frames folded, its own notice awaited briefly); the request re-sent
        after a refused maybe-trapped switch is not (nothing may be folded before its re-decision). Both then go
        through THE decision routine (`_decision`)."""
        while True:
            g = self.game
            if not self._running(g):
                return
            c = g['current']
            if c is None or c['answered']:
                return
            retry = bool(c.get('retry'))
            if not retry and not self._settle(g, c):
                continue                          # it died while settling; a newer one may be current
            self._decision(g, c, retry=retry)

    def _decision(self, g, c, *, retry):
        """THE decision routine, for an ordinary request and for the request re-sent after a refused maybe-trapped
        switch alike: the one place the deadline gates a launch and the one place lateness is decided.
        (1) Not started after the deadline: checked before preparing, and again after preparing (the snapshot, or the
        retry's arguments), immediately before the launch. (2) The helper runs until the deadline (the stuck path
        after it). (3) Lateness is decided from the result's ready time BEFORE anything is folded or drained, so no
        notice read later can revive a result already known to be late. (4) The buffered frames are drained; the
        choice is sent only if its request is still current and the deadline has not passed meanwhile; a late result
        goes through the deadline policy (the request's precomputed legal default), never out as the model's choice."""
        if self.clock() >= c['deadline']:
            self._expired(g, c, 'expired_before_decision', retry=retry)
            return
        fn, args, snapshot = self._prepare_retry(g, c) if retry else self._prepare(g, c)
        if self.clock() >= c['deadline']:     # re-checked after preparing, immediately before the launch
            self._expired(g, c, 'expired_at_launch', retry=retry)
            return
        started = self.clock()
        c['decision_started'] = True
        result, ready = self._await_helper(g, c, fn, *args)
        late = ready >= c['deadline']         # decided here, before any frame is folded
        if retry:
            choice = self.actor.choice(snapshot)   # read before anything is folded
            g['record'].counts['trapped_retries'] += 1
            g['pending'] = None
            tentative = False
            self._release_held(g)                  # the actor filters the refusal it now expects
        else:
            choice = result
            # A switch the request marks maybe-trapped is tentative: the server may refuse it. Until its outcome is
            # known nothing is folded, so the actor's snapshot stays current for the retry (held, then released).
            tentative = self.maybe_trapped and self.actor.tentative_switch(snapshot)
            if tentative:
                g['holding'] = True
        if not self._drain(g, c):
            if self._running(g):
                g['record'].counts['superseded'] += 1
            self._abandon(g)
            self._release_held(g)
            return
        if late or self.clock() >= c['deadline']:   # the deadline policy, never the late model choice
            g['record'].counts['late_decisions'] += 1
            self._abandon(g)
            self._default(g, c, 'late_decision')
            self._release_held(g)
            return
        kind_ = 'trapped_retry' if retry else 'tentative_switch' if tentative else 'decision'
        if self._send_choice(g, c, choice, kind_, started, ready) and self.maybe_trapped:
            g['pending'] = dict(choice=choice, kind=kind_, tentative=tentative, rejected=False, rerequested=False, events=False,
                                rqid=c['rqid'], snapshot=None if retry else snapshot, deadline=c['deadline'],
                                noticed=c['noticed'], turn=c['turn'], moves=c.get('moves'))
            if tentative:
                g['record'].counts['tentative_switches'] += 1
        elif self._running(g):
            self._abandon(g)
            self._release_held(g)

    def _prepare(self, g, c):
        """An ordinary decision's arguments: the actor's snapshot (it must be at this request) and the request's RNG."""
        owner = g['record'].owner
        snapshot = self.actor.snapshot_boundary()
        line = snapshot.own_request_line
        if line is None or _packet(line, owner).get('rqid') != c['rqid']:
            raise Refused('actor_not_at_request', f"the actor's request is not rqid {c['rqid']}")
        c['turn'] = _turn(snapshot.lines)
        c['snapshot'] = snapshot
        rng = random.Random(f"{self._seed()}:{owner}:{c['rqid']}")
        return self._decide_call, (snapshot, rng), snapshot

    def _prepare_retry(self, g, c):
        """The re-decision's arguments after a refused maybe-trapped switch: the refused request's snapshot (still
        current: nothing was folded meanwhile) and an RNG of its own (seeded by the refused request's rqid)."""
        p = g['pending']
        snapshot = p['snapshot']
        rng = random.Random(f"{self._seed()}:{g['record'].owner}:{p['rqid']}:trapped")
        if self.retry_fn is not None:
            return self.retry_fn, (snapshot, rng), snapshot
        return (lambda: self.actor.retry_trapped_switch(snapshot, rng=rng)), (), snapshot

    def _abandon(self, g):
        """A decided choice that is not sent: with maybe-trapped switches on, the actor expects an acknowledgement for
        each choice it bound, so it is told none will come (`abandon_choice`)."""
        if self.maybe_trapped and self._running(g):
            self.actor.abandon_choice()
            g['record'].counts['abandoned_choices'] += 1

    def _confirm(self, g, p):
        """A choice the server accepted (a battle event followed it, with no refusal): the actor is told, as the
        bridge's acknowledgement does, before anything after it is folded."""
        g['pending'] = None
        self.actor.confirm_choice(p['choice'])
        g['record'].counts['confirmed_choices'] += 1

    def _release_held(self, g):
        """Fold what was held during a maybe-trapped switch (no terminal is ever among it)."""
        if not self._running(g):
            return
        lines, g['held'], g['holding'] = g['held'], [], False
        if lines:
            self._fold(lines, self.clock())

    def _expired(self, g, c, reason, *, retry=False):
        """The request expired before its decision started: nothing runs on the actor, so the frames buffered are
        folded first; then the default, if the request is still current. For the request re-sent after a refused
        maybe-trapped switch, the actor is first told it will not re-decide (`accept_trapped_rejection`: the refused
        choice is released and the refusal filtered as after a retry), then the held frames are folded."""
        if retry:
            p = g['pending']
            self.actor.accept_trapped_rejection(p['snapshot'])
            g['record'].counts['refused_switches_released'] += 1
            g['pending'] = None
            self._release_held(g)
        if not self._drain(g, c):
            if self._running(g):
                g['record'].counts['superseded'] += 1
            return
        self._default(g, c, reason)

    @staticmethod
    def _default_attempted(counts):
        """Counted before anything can end the game: attempted, and suppressed until its send succeeds, so a record
        published while the game ends (a failed send, a room closed) already carries its final counters."""
        counts['watchdog_defaults_attempted'] += 1
        counts['watchdog_defaults_suppressed'] += 1

    @staticmethod
    def _default_sent(counts):
        counts['watchdog_defaults_suppressed'] -= 1
        if not counts['watchdog_defaults_suppressed']:
            del counts['watchdog_defaults_suppressed']
        counts['watchdog_defaults_sent'] += 1

    def _default(self, g, c, reason):
        """The request's precomputed legal default: attempted, then sent or suppressed (attempted = sent + suppressed
        in every record, including one published by a failure during the send)."""
        counts = g['record'].counts
        counts[reason] += 1
        self._default_attempted(counts)
        if self._send_choice(g, c, c['default'], 'watchdog_default', None, self.clock()):
            self._default_sent(counts)

    def _alive(self, g, c):
        return self._running(g) and g['current'] is c and not c['answered']

    def _settle(self, g, c):
        """Fold the frames buffered, waiting (briefly) for the request's own notice when one is due, until the
        connection has been quiet for QUIET_SECONDS. False if the request died meanwhile (a newer request, a wait
        request, a terminal, or the game ended)."""
        grace_until = self.clock() + NOTICE_GRACE_SECONDS if not c['notice'] else None
        total = MAX_DRAIN_SECONDS + (NOTICE_GRACE_SECONDS if not c['notice'] else 0.)
        if not self._fold_buffered(g, c, lambda: QUIET_SECONDS if c['notice'] else
                                   max(QUIET_SECONDS, grace_until - self.clock()), total, stop_at_deadline=True):
            return False
        if not c['notice']:
            c['notice'] = True
            g['record'].counts['notice_timeouts'] += 1
        return True

    def _drain(self, g, c):
        """After the decision: fold the frames buffered meanwhile, until the connection has been quiet for
        QUIET_SECONDS, whatever the deadline (the decision is done; what matters now is whether it is still current).
        False if the request died."""
        return self._fold_buffered(g, c, lambda: QUIET_SECONDS, MAX_DRAIN_SECONDS, stop_at_deadline=False)

    def _fold_buffered(self, g, c, wait, total, *, stop_at_deadline):
        """Receive and fold frames until none arrives within `wait()` seconds (a short quiet window, so frames the
        library has not yet queued are seen), the request dies, or `total` seconds have passed (a trickle of frames
        cannot postpone the decision or the deadline); when settling, also stop at its deadline. More than
        MAX_DRAIN_FRAMES in one go is a flood: the game is refused and nothing is sent for the request."""
        until = self.clock() + total
        for count in range(MAX_DRAIN_FRAMES + 1):
            if not self._alive(g, c):
                return False
            if self.clock() >= until:
                g['record'].counts['drain_time_capped'] += 1
                return True
            timeout = min(wait(), until - self.clock())
            if stop_at_deadline:
                if self.clock() >= c['deadline']:
                    return True
                timeout = min(timeout, max(0., c['deadline'] - self.clock()))
            got = self._recv(max(0., timeout))
            if got is None:
                if self.clock() >= until:
                    g['record'].counts['drain_time_capped'] += 1
                return self._alive(g, c)
            if count == MAX_DRAIN_FRAMES:
                break
            self._process(*got)
        raise Refused('flood', f'more than {MAX_DRAIN_FRAMES} frames while a request was pending')

    def _decide_call(self, snapshot, rng):
        if self.decide_fn is not None:
            return self.decide_fn(snapshot, rng)
        self.actor.decide(snapshot, rng=rng)
        return self.actor.choice(snapshot)

    def _await_helper(self, g, c, fn, *args):
        """Run fn(*args) on the helper (daemon) thread and wait for it until the request's deadline. Not returned by
        then: the stuck path. It raised: that exception. Completed just after the wait timed out: a late result."""
        self.decision = decision = _daemon_call(fn, *args)
        try:
            result = decision.result(timeout=max(0., c['deadline'] - self.clock()))
        except BaseException as error:
            if not decision.done():
                if isinstance(error, TimeoutError):
                    self._stuck(g, c)    # raises _Stop; the decision is still running
                raise                    # e.g. an interrupt: the decision still runs; the actor is not closed under it
            self.decision = None
            own = decision.exception()
            if own is not None:
                raise own                # decide() itself raised (whatever the exception): the game fails with it
            if not isinstance(error, TimeoutError):
                raise                    # an interrupt after the decision completed
            result = decision.result()   # the wait timed out and the decision completed just after: a late decision
        self.decision = None
        return result, self.clock()

    def _stuck(self, g, c):
        """decide() did not return by the deadline: send the default if the request is still current (checked on the
        buffered frames without folding them, as the decision may still be using the actor), then fail the client."""
        self.stop_cause = ('decision_timeout', f"the decision for rqid {c['rqid']} did not return by its deadline")
        self.finished = True     # whatever happens below, no further game on this client
        counts = g['record'].counts
        self._default_attempted(counts)
        identity = g['identity_ok']
        problem = refused = None
        sent = timed_out = False
        try:
            try:
                dead = self._dead_in_buffer(g, c)
            except _Stop:
                raise
            except Refused as error:   # the classifier refused the game: no default, the refusal recorded
                dead, refused = True, error
            except Exception as error:   # as on the ordinary path: the game is refused with the error
                dead, refused = True, Refused('actor_error', f'{type(error).__name__}: {error}'[:1000])
            if not dead:
                try:
                    sent = self._send_choice(g, c, c['default'], 'watchdog_default', None, self.clock())
                    if sent:
                        self._default_sent(counts)
                except _Stop:
                    raise
                except Exception as error:   # the outbox refused the default (e.g. the choice cap)
                    problem = f'{type(error).__name__}: {error}'[:300]
        finally:   # attempted == sent + suppressed already holds (counted before anything could end the game)
            if refused is not None and self._running(g):
                self._refuse(refused.cause, str(refused))   # forfeits (if verified) and leaves
            elif self._running(g):
                detail = self.stop_cause[1] + (f'; default not sent: {problem}' if problem else '')
                self._end_game('FAILED', 'decision_timeout', detail)
                timed_out = True
        if identity and timed_out:
            self._send(f"{g['room']}|/leave")
        raise _Stop()

    def _dead_in_buffer(self, g, c):
        """Scan the frames buffered with the ordinary path's classifier, without folding (the decision may still be
        using the actor): is the current request dead (a newer request, a wait, a terminal, the room closed, the wrong
        players)? A refusal (a seat replacement, a server error, ...) raises, as on the ordinary path. Timer notices
        are applied (counted when first read after the decision started); stale-choice replies are counted. Global and
        other rooms' frames are ignored and counted. Same bounds as a drain: until a quiet window, at most
        MAX_DRAIN_SECONDS, and more than MAX_DRAIN_FRAMES is a flood, treated as dead (no default is sent into it)."""
        until = self.clock() + MAX_DRAIN_SECONDS
        for count in range(MAX_DRAIN_FRAMES + 1):
            if self.clock() >= until:
                g['record'].counts['drain_time_capped'] += 1
                return False
            got = self._recv(min(QUIET_SECONDS, max(0., until - self.clock())))
            if got is None:
                if self.clock() >= until:
                    g['record'].counts['drain_time_capped'] += 1
                return False
            if count == MAX_DRAIN_FRAMES:
                return True
            room, lines = split_frame(got[0])
            if room != g['room']:
                self._count('ignored_while_stuck')
                continue
            g['last_frame_at'] = got[1]
            classified = self._classify(lines, got[1])   # the ordinary path's classifier, without the fold
            if classified is None or classified[1] is not None or not self._alive(g, c):
                return True   # the game ended, a terminal, or the request is no longer current
        return True

    # ----- endings -----
    def _refuse(self, cause, detail=''):
        g = self.game
        if not self._running(g):
            self._count(cause)
            return
        identity = g['identity_ok']
        self._end_game('REFUSED', cause, detail)
        if identity:   # forfeit only a battle known to be this client's, against its opponent
            self._send(f"{g['room']}|/forfeit")
        self._send(f"{g['room']}|/leave")

    def _end_game(self, status, cause=None, detail=''):
        """The game's one ending: the actor is closed first (its receipt recorded; a failed close fails the game), then
        the record is final and reported."""
        g = self.game
        record = g['record']
        if record.status != 'RUNNING':
            return
        record.status = 'ENDING'
        g['current'] = None
        g['prefix'] = []
        g['held'], g['holding'], g['pending'] = [], False, None
        interrupted = None
        if g['began']:
            try:
                failure = self._close_actor(record)
            except BaseException as error:   # e.g. a second interrupt during the close wait: finish the record anyway
                interrupted, failure = error, f'close interrupted: {type(error).__name__}'
                record.close = record.close or 'close_interrupted'
            if failure is not None and status == 'COMPLETE':
                status, cause, detail = 'FAILED', 'actor_error', failure
            elif failure is not None:
                detail = f'{detail}; {failure}' if detail else failure
        record.status, record.cause, record.detail, record.ended_at = status, cause, (detail or None), self.clock()
        if self.on_game is not None:
            try:
                self.on_game(record)
            except Exception:
                self._count('on_game_error')
        self.control_sends = 0
        if len(self.records) >= self.games or self.stop_cause is not None or interrupted is not None:
            self.finished = True
        elif self.mode == 'challenge':
            self.want_challenge = True
        if interrupted is not None:
            raise interrupted

    def _close_actor(self, record):
        """Close the actor and record its receipt; None, or the failure. Never under a running decision: after a stuck
        one it waits (bounded) for it, and records that it could not close if it is still running."""
        decision = self.decision
        if decision is not None and not decision.done():
            try:
                decision.result(timeout=CLOSE_WAIT_SECONDS)
            except Exception:
                pass
            if not decision.done():
                record.close = 'not_closed_decision_running'
                record.counts['actor_busy_at_exit'] += 1
                return None
        status = getattr(self.actor, 'status', None)
        if status not in ('ACTIVE', 'POISONED'):
            record.close = f'not_open:{status}'
            return None
        try:
            receipt = self.actor.close_game()
        except Exception as error:
            record.close = 'close_failed'
            self.stop_cause = self.stop_cause or ('actor_close_failed', 'the actor could not be closed')
            return f'close_game: {type(error).__name__}: {error}'[:500]
        record.close = str(receipt.get('status'))[:80] if isinstance(receipt, dict) else 'closed'
        if record.close.startswith('FAILED'):   # the actor failed inside (e.g. its backend's close raised)
            self.stop_cause = self.stop_cause or ('actor_close_failed', f'the actor closed {record.close}')
            return f'close receipt {record.close}'
        return None

    # ----- global lines -----
    def _global(self, line: str):
        parts = line.split('|')
        k = parts[1] if len(parts) > 1 else ''
        if k == 'challstr':
            if not self.answered_challstr and not self._running():   # named once per connection, never mid-game
                self.answered_challstr = True
                self._send(f'|/trn {self.username},0,')   # unsigned: a local server with login security waived
        elif k == 'updateuser' and len(parts) > 3 and parts[3] == '1' and to_id(parts[2]) == to_id(self.username):
            if not self.named:
                self.named = True
                if self.mode == 'challenge':
                    self.want_challenge = True
        elif k == 'updatechallenges' and len(parts) > 2:
            data = json.loads('|'.join(parts[2:]))
            incoming = data.get('challengesFrom') if type(data) is dict else None
            if type(incoming) is not dict:
                self._count('bad_global')
                return
            self._challenges([(str(who), str(fmt)) for who, fmt in incoming.items()])
        elif k == 'pm' and len(parts) > 4 and parts[4].startswith('/challenge') and to_id(parts[3]) == to_id(self.username):
            self._challenges([(parts[2], parts[4][len('/challenge'):].strip().split('|')[0])])

    def _idle(self):
        return not self._running() and not self.expecting

    def _challenges(self, incoming):
        """The configured opponent's challenge is looked for in the whole list (accepted only in accept mode, only
        when idle, only in the supported format); other challenges are rejected only when idle, up to a cap."""
        mine = [(who, fmt) for who, fmt in incoming if to_id(who) == to_id(self.opponent) and to_id(fmt) == self.format]
        others = [(who, fmt) for who, fmt in incoming
                  if to_id(who) != to_id(self.username) and (who, fmt) not in mine]
        for who, _ in others:   # first, while still idle
            if to_id(who) == to_id(self.opponent) and self.expecting:
                continue
            if not self._idle() or self.rejects >= MAX_REJECTS:
                self._count('challenge_ignored')
                continue
            self.rejects += 1
            self._count('challenge_rejected')
            self._send(f'|/reject {to_id(who)}')
        if mine and self.mode == 'accept' and self.named and self._idle() and len(self.records) < self.games:
            self.expecting, self.expect_until = True, self.clock() + EXPECT_SECONDS
            self._send(f"|/utm {self.team or 'null'}")
            self._send(f'|/accept {to_id(mine[0][0])}')
        elif mine and not self.expecting:
            self._count('challenge_ignored')   # the opponent, but not now (a game runs, or the games are played)


REFUSAL_KEYS = frozenset({'not_local', 'flood', 'send_failed', 'unsupported_format', 'wrong_players', 'wrong_owner',
                          'actor_error', 'server_error_line', 'rqid_missing', 'rqid_not_newer', 'unsupported_request',
                          'request_without_update', 'illegal_choice', 'challenge_rejected', 'unknown_room_frames',
                          'bad_global', 'on_game_error', 'room_closed', 'challenge_ignored', 'unverified_room',
                          'connect_failed', 'actor_not_at_request', 'ignored_while_stuck', 'decision_timeout',
                          'actor_busy', 'identity_changed'})
