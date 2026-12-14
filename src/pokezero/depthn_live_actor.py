"""DepthN live actor over the unchanged controlled B2 Foul Play owning path.

Untimed evaluation overlaps search and raw-policy computation. Timed decisions
instead prepare raw first, then admit one search worker and independently bound
its wait by the owning timer notice stamped at transport receipt. Missing or
stale timer evidence in required mode plays raw without waiting for search.
This bounds waiting for remote work, not local process suspension, raw-policy
runtime, or delivery over a broken battle connection; these remain admission
gates. Any refusal, client deadline, transport failure, illegal action or bad Q
plays the prepared greedy action with one counted cause. A single-legal decision is never searched. The r5b W32
policy (retry_on_timeout: 6 s attempts over a 3 s wire budget) may make one
fresh exchange after a client timeout; otherwise there are no retries.
Arm RAW is the same actor with search disabled: greedy only, no client.

Per-request search modes (a server built with modes, gpu_engine.depthn_live_search
"Modes"): a Client made with search_depth / reply_model sends both on every request
and accepts only a response naming the same mode. battle_tag namespaces the battle id
it sends (battle_id~tag), so the arms of one pair that share a server (same seed, so
the same battle id) never share a constructor session (MODE_SESSION_CONFLICT, or a
retried game's stale prefix) or a proxy home. The owner, stream id and decision index
are unchanged; the world seeds hash the battle id, so each tagged arm draws its own
worlds (as a stream id per mode would).
reply_scope (optional; any server of this commit): 'tree' (one configured opponent
model at every opponent decision of the tree) or 'root' (the reply model at the
root only, the old rule), sent on every request; a COMPLETE response under a reply
archive must name the same scope in its reply_prior record (scope 'tree', or no
scope for root). None sends nothing: the server's default applies.
Oracle modes (oracle_mode, pokezero.foulplay_oracle: M, T, MT, L, X, D) need an
explicit per-request mode (any served depth and reply model); X carries the
client's oracle_lambda. Every COMPLETE response must name the root operator the
mode implies (foulplay_oracle.root_operator), and only an action oracle may carry
oracle_coverage.
The untimed client budget starts at encode; timed mode anchors the turn budget
at transport receipt and charges raw computation and ingestion against it. Import loads no
model, JAX program or GPU stack; this module never imports gpu_engine.

Played Q: the server's q is an equal-weight mean of world values in [-1, 1], so
a forced win or loss is exactly +-1 or within a few ulp of it (fsum rounding).
A searched action is played only if its q (int or float, never bool) is finite
and |q| <= 1 + 1e-9.

Own recharge (the lead's decision): the GPU engine has no recharge or locked-move
state, so its worlds price a recharge move (RECHARGE_MOVES) as if its user acted
freely on the next turn. A search override is never played INTO one: when the
searched action is a move lane whose own move (own_moves, from the owner's
|request| line) is a recharge move and greedy's action is not, greedy is played,
source greedy_fallback, cause OWN_RECHARGE_UNREPRESENTED; the row keeps the
COMPLETE response and names the guarded lane (recharge_guard). An override AWAY
from a recharge move greedy chose stays allowed. The recharge turn itself is
single-legal and never searched.

Unrepresented effects (the lead's decision): a COMPLETE response carries the
server's effect guard (pokezero.depthn_effect_guard: the guard record, with a
bool `tripped`; the client refuses a COMPLETE response without one,
server_error). When it tripped, greedy is played, source greedy_fallback, cause
UNREPRESENTED_EFFECT, the full response kept. The opponent-recharge refusal
(the server refuses the root) and the own-recharge guard stay as they are: when
several guards trip the first cause stands (OWN_RECHARGE_UNREPRESENTED before
UNREPRESENTED_EFFECT) and guard_causes lists every guard that tripped.

Against design note section 6: greedy logits/probabilities are NOT logged. The
champion's raw policy is pinned with record_policy_distribution=False, and
neither the observation nor the encode path carries them. Each row keeps what an
offline recompute needs: battle_id, the battle turn (null before the first
|turn| line), decision_index and the champion archive_sha256 (the server's on
server responses, else the pinned champion archive), plus the greedy action,
behavior probability, value estimate and timings, and the client's deadline and
reserve (None on arm RAW). Untimed rows retain synchronous recovery. Timed rows
queue serialization and writing off the action path; the game receipt carries
writer completeness, overflow and errors rather than blocking action delivery.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import threading
import time
import uuid
from types import MappingProxyType

from . import phase_d_search_server as wire
from . import foulplay_oracle
from .depthn_deadline import TimerState, DeadlineSearch, TelemetryWriter
from .live_protocol_actor import ActorContract,RawPolicy
from .live_protocol_bridge import OwningActorFactory,require_actor_factory
from .phase_d_ladder_panel import encoded
from .policy import PolicyDecision

SEARCH_ARMS=('DN2W8','DN2W16')
# The client's rungs: the champion panel's search arms (SEARCH_ARMS, which fix its cell ordinals and layout) and DN2W32, the
# V2 Foul Play arms' rung (gpu_engine.v5_live_search) under the r5b W32 retry policy.
CLIENT_RUNGS=SEARCH_ARMS+('DN2W32',)
CLIENT_WORLD_COUNTS={'DN2W8':8,'DN2W16':16,'DN2W32':32}
SEARCH_DEPTHS=(1,2,3)
REPLY_SCOPES=('tree','root')
ARMS=('RAW',)+SEARCH_ARMS
POLICY_IDS={'RAW':'champion-raw-ours',**{arm:'champion-depthn-'+arm for arm in SEARCH_ARMS}}
ROW_SCHEMA='depthn-live.decision.v1'
SERVER_CAUSES=('constructor_refused','depthn_refused','expired_in_queue','server_error','bad_request','class_refused')
P_ONLY_SERVER_CAUSES=('oracle_unsupported_mass',)
# The certified bf16 champion archive (gpu_engine/declared_bounds/champion-9375-bf16-*.json).
CHAMPION_ARCHIVE_SHA256='e450515351bce1497ab50a712955fe17b761bbb5f424b23ec299e96cda5b165c'
OWN_RECHARGE='OWN_RECHARGE_UNREPRESENTED'
TRAPPED_SWITCH='trapped_switch'
CAUSES=SERVER_CAUSES+P_ONLY_SERVER_CAUSES+('timeout','connection_error','illegal_action','bad_q',OWN_RECHARGE,'UNREPRESENTED_EFFECT',TRAPPED_SWITCH,
                      foulplay_oracle.CaptureFailure.cause, foulplay_oracle.ProjectionFailure.cause,
                      'hard_deadline','timer_unavailable','timer_exhausted','timer_bank_reserve','search_busy','search_local_error','raw_deadline_miss')
SOURCES=('search','greedy_fallback','single_legal','raw_arm')
TIMER_NOTICES=('inactive','inactiveoff')   # the battle timer's protocol line types


def _line_type(line):
    """A protocol line's type (`|inactive|Time left…` -> 'inactive'), exactly; None for anything else."""
    if type(line) is not str or not line.startswith('|') or line.count('|')<2:return None
    return line.split('|',2)[1]


def search_prefix(lines,own_request_line):
    """(the prefix to send to the search server, the number of trailing timer notices cut).

    The search server requires a request's prefix to end with the owner's own request line. Over a websocket the battle
    timer's notice (`|inactive|…`, or `|inactiveoff|…`) follows each request, and the actor folds it before deciding (the
    deadline fallback reads it), so the actor's prefix ends with it. The own request line is the LAST line of the prefix
    equal to `own_request_line`; when every line after it is a timer notice (its protocol line type exactly `inactive`
    or `inactiveoff`), those lines are cut. Anything else after it, or nothing, leaves the prefix unchanged (and the
    server refuses it as before, or accepts it as before): a bridge-shaped prefix, which ends with its request, is
    returned unchanged. Timer notices in the middle of the prefix are kept."""
    lines=list(lines)
    if own_request_line not in lines:return lines,0
    last=len(lines)-1-lines[::-1].index(own_request_line)
    tail=lines[last+1:]
    if tail and all(_line_type(x) in TIMER_NOTICES for x in tail):return lines[:last+1],len(tail)
    return lines,0


def prefix_digest(lines):
    """The prefix hash the search server checks: sha256 of every line followed by a newline."""
    return hashlib.sha256(''.join(x+'\n' for x in lines).encode()).hexdigest()
REQUEST_KINDS=('move','switch','forced')
Q_BOUND=1.+1e-9
clock=time.monotonic


class _Refused(Exception):
    def __init__(self,cause,message):super().__init__(message);self.cause=cause


class _OracleEchoError(ValueError):
    """A response contained private data in the wrong arm or changed the requested oracle."""


class _OracleOperatorError(ValueError):
    """A response advertised root pricing or coverage inconsistent with the FP arm."""


def _contains_field(value, field):
    # A valid response may already be near the JSON decoder's nesting limit.
    pending = [value]
    seen = set()
    while pending:
        item = pending.pop()
        if not isinstance(item, (dict, list, tuple)) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, dict):
            if field in item:
                return True
            pending.extend(item.values())
        else:
            pending.extend(item)
    return False


def check_oracle_echo(expected, response):
    """Compare literal JSON types too (e.g. true and 1). Never log a rejected private response."""
    present = "oracle" in response
    if present != ("oracle" in expected) or any(
            _contains_field(value, "oracle") for key, value in response.items() if key != "oracle"
            and isinstance(value, (dict, list, tuple))):
        raise _OracleEchoError("unexpected, missing or different FP oracle echo")
    if present:
        try:
            same = encoded(response["oracle"]) == encoded(expected["oracle"])
        except (TypeError, ValueError, RecursionError):
            same = False
        if not same:
            raise _OracleEchoError("unexpected, missing or different FP oracle echo")


def check_oracle_support(request, response):
    """Require P's loss accounting at reduction, preserving it on counted server refusals."""
    field = "oracle_distribution_support"
    probability_only = request.get("oracle", {}).get("mode") == "P"
    present = field in response
    if any(_contains_field(v, field) for k, v in response.items() if k != field):
        raise _OracleOperatorError("nested distribution support record")
    if not probability_only:
        if present or response.get("cause") == "oracle_unsupported_mass":
            raise _OracleOperatorError("distribution support outside P")
        return
    required = response.get("status") == "COMPLETE" or response.get("cause") == "oracle_unsupported_mass"
    if not present:
        if required:
            raise _OracleOperatorError("missing distribution support record")
        return  # constructor/queue/other refusals may precede support measurement
    record = response[field]
    rows = record.get("worlds") if type(record) is dict else None
    if type(rows) is not list or not rows:
        raise _OracleOperatorError("invalid distribution support worlds")
    world_count = CLIENT_WORLD_COUNTS.get(request.get("rung"))
    if (world_count is None or len(rows) != world_count
            or any(type(response.get(key)) is not int or response[key] != world_count
                   for key in ("requested_worlds", "constructed_worlds"))):
        raise _OracleOperatorError("distribution support world count mismatch")
    losses, empty_worlds = [], []
    for i, row in enumerate(rows):
        if (type(row) is not dict or set(row) != {"world", "unsupported_mass", "empty_support"}
                or type(row["world"]) is not int or row["world"] != i
                or type(row["unsupported_mass"]) not in (int, float) or not 0 <= row["unsupported_mass"] <= 1
                or type(row["empty_support"]) is not bool
                or row["empty_support"] and row["unsupported_mass"] != 1):
            raise _OracleOperatorError("invalid distribution support world")
        losses.append(row["unsupported_mass"])
        if row["empty_support"]:
            empty_worlds.append(i)
    expected = foulplay_oracle.distribution_support(losses, request["oracle"].get("unsupported_mass_limit", 0.),
                                                     empty_worlds=empty_worlds)
    if encoded(record) != encoded(expected):
        raise _OracleOperatorError("different distribution support limit or aggregates")
    if response.get("status") == "COMPLETE" and (expected["over_limit_worlds"] or expected["empty_support_worlds"]):
        raise _OracleOperatorError("completed distribution outside support limit")
    if response.get("cause") == "oracle_unsupported_mass" and not expected["over_limit_worlds"]:
        raise _OracleOperatorError("unsupported-mass refusal without exceeded limit")


def check_decision_oracle(expected, row):
    """Check both copies in the decision log. Client-local failures have no server echo."""
    if row.get("request_kind") == "forced" or row.get("source") in ("single_legal", "raw", "raw_arm"):
        if expected or _contains_field(row, "oracle") or _contains_field(row, "oracle_coverage"):
            raise _OracleEchoError("oracle data on an ineligible decision")
    check_oracle_echo(expected, {key: value for key, value in row.items() if key != "search"})
    response = row.get("search")
    if response is not None:
        check_oracle_echo({} if response["client_refused"] else expected, response)


# A battle's end, sent once its game's result is recorded (Client.end): scripts/depthn_live_proxy.BATTLE_END_SCHEMA (a test pins
# the two equal). The proxy answers it and stops counting the battle toward its GPU's load; it never reaches a search server.
BATTLE_END_SCHEMA='depthn-live.battle-end.v1'


class Client:
    """One connection per request to ONE address resolved here, never per request.

    Connect, send and every read get the remaining budget as their timeout.
    Anything the server sends maps to a REFUSED cause; request() never raises
    on server content.
    """
    retry_on_timeout=False
    ladder_timer=False
    retry_wire_budget_seconds=3.
    search_depth=None
    reply_model=None
    battle_tag=None
    oracle_mode=None
    oracle_lambda=None
    reply_scope=None
    search_tables=None   # the request's search-table pin identity {name, sha256}; None sends no field (the default pin)
    set_source=None   # the request's home set source identity {name, sha256[, mechanics_revision]}; None sends no field (the default home)

    def __init__(self,host,port,*,rung,deadline_seconds=3.,reserve_seconds=.15,retry_on_timeout=False,search_depth=None,
                 reply_model=None,battle_tag=None,oracle_mode=None,oracle_lambda=None,reply_scope=None,retry_wire_budget_seconds=None,ladder_timer=False,
                 search_tables=None,set_source=None,mechanics_revision=None):
        if (rung not in CLIENT_RUNGS or type(host)is not str or not host or type(port)is not int or not 0<port<65536
                or any(type(x)not in (int,float)or not math.isfinite(x)for x in (deadline_seconds,reserve_seconds))
                or not 0<deadline_seconds<=60 or not 0<=reserve_seconds<deadline_seconds):
            raise ValueError('declared DepthN rung and bounded client deadline required')
        # r5b's W32 policy: a 3 s wire budget, a 6 s attempt deadline that only absorbs queueing, and one fresh
        # exchange (new request id) after a client timeout, within 12 s of encode.
        if type(retry_on_timeout)is not bool:
            raise ValueError('retry_on_timeout must be a boolean')
        if retry_wire_budget_seconds is None:
            if retry_on_timeout and (rung,float(deadline_seconds),float(reserve_seconds))!=('DN2W32',6.,.15):
                raise ValueError('the r5b W32 retry requires its six-second deadline and 150 ms reserve')
            self.retry_wire_budget_seconds=3.
        else:
            # Explicit offline budgets retain the same one-retry algorithm and reserve. The
            # two attempts must fit within the owning actor's upper bound, including encoding.
            if (not retry_on_timeout or rung!='DN2W32' or type(retry_wire_budget_seconds)not in (int,float)
                    or not math.isfinite(retry_wire_budget_seconds)
                    or not reserve_seconds<retry_wire_budget_seconds<=deadline_seconds or 2*deadline_seconds>60):
                raise ValueError('explicit W32 retry budget requires reserve < wire <= attempt and two attempts <= 60 seconds')
            self.retry_wire_budget_seconds=float(retry_wire_budget_seconds)
        # Per-request mode: both fields or neither (a modes server then applies its defaults); never one silently.
        if (search_depth is None)!=(reply_model is None):raise ValueError('search_depth and reply_model are sent together')
        if search_depth is not None and (type(search_depth)is not int or search_depth not in SEARCH_DEPTHS
                                         or type(reply_model)is not str or not reply_model.strip()):
            raise ValueError(f'a per-request mode is search_depth in {SEARCH_DEPTHS} and a named reply_model')
        if battle_tag is not None and (type(battle_tag)is not str or not battle_tag or any(c.isspace() or c=='~' for c in battle_tag)):
            raise ValueError('a battle tag is a nonempty token without spaces or ~')
        self.retry_on_timeout,self.search_depth,self.reply_model,self.battle_tag=retry_on_timeout,search_depth,reply_model,battle_tag
        if oracle_mode is not None and (type(oracle_mode) is not str or oracle_mode not in foulplay_oracle.MODE_KEYS
                or search_depth is None):
            raise ValueError("an FP oracle mode requires an explicit per-request mode (search depth and reply model)")
        if (oracle_lambda is not None) != (oracle_mode == "X") or oracle_lambda is not None and (
                type(oracle_lambda) not in (int, float) or isinstance(oracle_lambda, bool) or not 0 <= oracle_lambda <= 1):
            raise ValueError("oracle_lambda in [0, 1] goes with oracle mode X, and X requires it")
        if reply_scope is not None and reply_scope not in REPLY_SCOPES:
            raise ValueError(f"reply_scope in {REPLY_SCOPES} or None required")
        self.oracle_mode = oracle_mode
        self.oracle_lambda = oracle_lambda
        self.reply_scope = reply_scope
        self.search_tables = request_search_tables(search_tables)
        self.set_source = request_set_source(set_source, mechanics_revision)
        self._oracle_lock = threading.Lock()
        self._bound_oracle = None
        # A slow lookup or a second dead address must never spend a decision's budget:
        # resolve here once and connect to ONE address (the first IPv4 one, if any).
        found=socket.getaddrinfo(host,port,type=socket.SOCK_STREAM)
        self.family,_,_,_,self.address=next((x for x in found if x[0]==socket.AF_INET),found[0])
        self.host=host;self.rung=rung;self.deadline=float(deadline_seconds);self.reserve=float(reserve_seconds)
        self.battles=[]   # (battle_id, owner) of every battle this client searched, in order: end() closes them at the proxy
        if type(ladder_timer) is not bool:
            raise ValueError('ladder_timer must be a boolean')
        self.ladder_timer=ladder_timer
        self.deadline_search=DeadlineSearch()

    @classmethod
    def for_ladder(cls,host,port,*,rung,**options):
        """Required-timer wiring for either owning actor integration.

        A missing first private notice plays raw; it cannot select the legacy
        untimed wait. The local bank policy, not the screen's three-second
        budget, limits search. Caller-owned battle transport must stamp receipt.
        """
        if options.get('ladder_timer',True) is not True:
            raise ValueError('ladder clients require owning timer evidence')
        options['ladder_timer']=True
        options.setdefault('deadline_seconds',60.)
        return cls(host,port,rung=rung,**options)

    def budget(self,started):
        """Server budget from encode start, less elapsed and reserve. Retry defaults
        retain the r5b 3 s wire budget; offline callers may explicitly opt into another."""
        wire_deadline=self.retry_wire_budget_seconds if self.retry_on_timeout else self.deadline
        return wire_deadline-(clock()-started)-self.reserve

    def battle_id(self,snapshot):
        """The battle id this client sends: the game's own, namespaced by battle_tag when set."""
        return snapshot.battle_id if self.battle_tag is None else f'{snapshot.battle_id}~{self.battle_tag}'

    def tables(self):
        """The request's search_tables field (the pin a non-default server must serve, absent for the default pin) and its
        set_source field (the declared home the server's root encoder must be built on, absent for the default home)."""
        return {**({} if self.search_tables is None else dict(search_tables=dict(self.search_tables))),
                **({} if self.set_source is None else dict(set_source=dict(self.set_source)))}

    def mode(self):
        return {**({}if self.search_depth is None else dict(search_depth=self.search_depth,reply_model=self.reply_model)),
                **({}if self.reply_scope is None else dict(reply_scope=self.reply_scope))}

    def oracle_options(self):
        """The capture's keywords for this client's oracle mode (foulplay_oracle.capture): X's lambda."""
        return {"lam": self.oracle_lambda} if self.oracle_mode == "X" else {}

    @contextmanager
    def oracle_scope(self, snapshot, oracle):
        """Bind the bridge's lazy projection to one snapshot. Freeze its result once for the row and transport."""
        if self.oracle_mode is None or snapshot.owner not in ("p1", "p2"):
            raise ValueError("FP oracle callback requires an oracle client and an owning snapshot")
        peer = "p2" if snapshot.owner == "p1" else "p1"
        blob = None

        def read():
            nonlocal blob
            if blob is None:
                try:
                    value = oracle(**self.oracle_options()) if callable(oracle) else oracle
                    foulplay_oracle.validate(value, self.oracle_mode, peer)
                    if self.oracle_mode == "X" and value["lambda"] != self.oracle_lambda:
                        raise ValueError("the X oracle's lambda is not this client's")
                    blob = encoded(value)
                except (foulplay_oracle.CaptureFailure, foulplay_oracle.ProjectionFailure):
                    raise
                except Exception as error:
                    raise foulplay_oracle.ProjectionFailure("FP oracle projection failed") from error
            return json.loads(blob)

        if not callable(oracle):
            read()  # Preserve the direct-call contract for already projected inputs.
        if not self._oracle_lock.acquire(blocking=False):
            raise ValueError("overlapping FP oracle scopes on one client")
        try:
            self._bound_oracle = (snapshot, read)
            yield
        finally:
            self._bound_oracle = None
            self._oracle_lock.release()

    def oracle_fields(self, snapshot):
        if self.oracle_mode is None:
            return {}
        bound = self._bound_oracle
        if bound is None or bound[0] is not snapshot:
            raise ValueError("missing FP oracle scope for this owning snapshot")
        return {"oracle": bound[1]()}

    def request(self,snapshot,*,decision_index,started,hard_deadline=None):
        if hard_deadline is not None and (type(hard_deadline) not in (int,float) or not math.isfinite(hard_deadline)):
            raise ValueError('finite monotonic deadline required')
        extra = self.oracle_fields(snapshot)
        budget=self.budget(started) if hard_deadline is None else hard_deadline-clock()
        battle=self.battle_id(snapshot)
        if (battle,snapshot.owner)not in self.battles:self.battles.append((battle,snapshot.owner))
        # Trailing battle-timer notices after the own request line are cut (search_prefix); the row records how many and the
        # hash sent, next to the actor's own snapshot hash (the row's prefix_sha256), so a reader can reconcile the two.
        lines,cut=search_prefix(snapshot.lines,snapshot.own_request_line)
        sent=snapshot.prefix_sha256 if not cut else prefix_digest(lines)
        prefix_sent=dict(sha256=sent,notices_cut=cut)
        owning_root=dict(schema=wire.SCHEMA,battle_id=battle,owner=snapshot.owner,
            stream_id=snapshot.stream_id,decision_index=decision_index,generation=snapshot.generation,
            prefix_sha256=sent,lines=lines,own_request_line=snapshot.own_request_line,
            rung=self.rung,budget_seconds=budget,**self.mode(),**self.tables(),**extra)
        if not self.retry_on_timeout:return dict(self._attempt(owning_root,budget),prefix_sent=prefix_sent)
        cap=started+2*self.deadline-self.reserve if hard_deadline is None else hard_deadline
        first=self._attempt(owning_root,0.,deadline=min(started+self.deadline-self.reserve,cap))
        attempts=[self._attempt_record(first)];response=first
        if budget>0 and first.get('cause')=='timeout'and first.get('client_refused')is True:
            now=clock();retry_deadline=min(now+self.deadline,cap)
            if now<retry_deadline:
                if hard_deadline is not None:
                    owning_root=dict(owning_root,budget_seconds=hard_deadline-now)
                response=self._attempt(owning_root,0.,deadline=retry_deadline);attempts.append(self._attempt_record(response))
        return dict(response,attempts=attempts,prefix_sent=prefix_sent)

    @staticmethod
    def _attempt_record(response):
        return {key:response.get(key)for key in ('request_id','status','cause','client_refused','client_wall_seconds')}

    def _attempt(self,owning_root,transport_budget,*,deadline=None):
        request=dict(owning_root,request_id=uuid.uuid4().hex);sent=clock()
        if deadline is not None:transport_budget=deadline-sent
        try:
            if transport_budget<=0 or request['budget_seconds']<=0:raise TimeoutError('no client budget left after encode')
            try:packet=wire.encode(request)
            except (ValueError,TypeError)as error:raise _Refused('bad_request',str(error))
            response=self._exchange(packet,sent,transport_budget);self._check(response,request)
            response=dict(response,client_refused=False)
        except _OracleEchoError as error:
            response = dict(self._refused(request, 'server_error', error), oracle_echo_mismatch=True)
        except _OracleOperatorError as error:
            response = dict(self._refused(request, 'server_error', error), oracle_operator_mismatch=True)
        except _Refused as error:response=self._refused(request,error.cause,error)
        except TimeoutError as error:response=self._refused(request,'timeout',error)
        except OSError as error:response=self._refused(request,'connection_error',error)
        except Exception as error:response=self._refused(request,'server_error',error)
        return dict(response,budget_seconds=request['budget_seconds'],client_wall_seconds=clock()-sent)

    def end(self,*,timeout_seconds=2.):
        """One battle end frame per battle this client searched, for the proxy's GPU load count (scripts/depthn_live_proxy). Called
        after the game's result is recorded, never on a decision's path. Best effort: never raises; returns each battle's status
        (ENDED, UNKNOWN_BATTLE, or the error's type name). Only this commit's proxy answers it: a search server reached directly
        drops the connection (ConnectionError here, a traceback in its log), and an older proxy would forward it to the battle's
        home and count the battle live again, so the proxy and the panel run from one commit."""
        out=[]
        for battle_id,owner in self.battles:
            try:
                raw=json.dumps(dict(schema=BATTLE_END_SCHEMA,battle_id=battle_id,owner=owner),sort_keys=True).encode()
                with socket.socket(self.family,socket.SOCK_STREAM)as stream:
                    stream.settimeout(timeout_seconds);stream.connect(self.address);stream.sendall(struct.pack('!I',len(raw))+raw)
                    head=b''
                    while len(head)<4:
                        piece=stream.recv(4-len(head))
                        if not piece:raise ConnectionError('closed without an answer')
                        head+=piece
                    n=struct.unpack('!I',head)[0];body=b''
                    if not 0<n<=65536:raise ValueError('bounded answer required')
                    while len(body)<n:
                        piece=stream.recv(n-len(body))
                        if not piece:raise ConnectionError('closed mid-answer')
                        body+=piece
                    answer=json.loads(body);out.append(str(answer.get('status')if isinstance(answer,dict)else answer))
            except Exception as error:out.append(type(error).__name__)
        return out

    def _exchange(self,packet,sent,budget):
        def remaining():
            left=budget-(clock()-sent)
            if left<=0:raise TimeoutError('client search deadline reached; no retry')
            return left
        with socket.socket(self.family,socket.SOCK_STREAM)as stream:
            stream.settimeout(remaining());stream.connect(self.address)
            stream.settimeout(remaining());stream.sendall(packet)
            def exact(n):
                output=bytearray()
                while len(output)<n:
                    stream.settimeout(remaining());piece=stream.recv(n-len(output))
                    if not piece:raise _Refused('server_error','search server closed without a response; no retry')
                    output.extend(piece)
                return bytes(output)
            length=struct.unpack('!I',exact(4))[0]
            if not 0<length<=wire.MAX_PACKET:raise ValueError('bounded search response required')
            return json.loads(exact(length))

    def _check(self,response,request):
        if type(response) is dict:
            check_oracle_echo(request, response)
            check_oracle_support(request, response)
        if (type(response)is not dict or response.get('schema')!=wire.SCHEMA
                or response.get('request_id')!=request['request_id']or response.get('rung')!=self.rung):
            raise ValueError('same schema/request_id/rung response required')
        # A modes server names the mode it served on every response; it must be the one asked (a server of another mode
        # set, or one serving no modes, is never trusted with this arm's decision).
        for key in('search_depth','reply_model'):
            if key in request and (type(response.get(key)) is not type(request[key]) or response.get(key)!=request[key]):
                raise ValueError(f'response {key} differs from the request')
        status,cause=response.get('status'),response.get('cause')
        # A COMPLETE response names the search tables its worlds came from exactly when it served a non-default pin; it must
        # be the pin asked for (absent for the default), never another server's.
        if status=='COMPLETE' and response.get('search_tables')!=request.get('search_tables'):
            raise ValueError('response search tables differ from the request')
        # Likewise the home set source: a COMPLETE response names exactly the declared home asked for (absent for the default).
        if status=='COMPLETE' and response.get('set_source')!=request.get('set_source'):
            raise ValueError('response set source differs from the request')
        if self.oracle_mode is not None or request.get("reply_model") == "FP":
            action_oracle = self.oracle_mode is not None and "action" in foulplay_oracle.MODE_KEYS[self.oracle_mode]
            if not action_oracle and _contains_field(response, "oracle_coverage"):
                raise _OracleOperatorError("response carries unexpected action-oracle coverage")
            operator = foulplay_oracle.root_operator(self.oracle_mode, request.get("reply_model"), self.oracle_lambda)
            if status == "COMPLETE" and operator is not None:
                prior = response.get("reply_prior")
                if type(prior) is not dict or prior.get("operator") != operator:
                    raise _OracleOperatorError("unexpected root pricing operator for the oracle mode and reply model")
        if (self.reply_scope is not None and request.get("reply_model") != "O" and status == "COMPLETE"
                and type(response.get("reply_prior")) is dict
                and response["reply_prior"].get("operator") != "own_prior"
                and response["reply_prior"].get("scope", "root") != self.reply_scope):
            raise ValueError("response reply scope differs from the request")
        server_causes=SERVER_CAUSES+(P_ONLY_SERVER_CAUSES if self.oracle_mode=='P' else ())
        if not (status=='COMPLETE'and cause is None or status=='REFUSED'and cause in server_causes):
            raise ValueError('literal status and declared refusal cause required')
        guard=response.get('effect_guard')
        if status=='COMPLETE'and(type(guard)is not dict or type(guard.get('tripped'))is not bool):
            raise ValueError('a COMPLETE response carries the effect guard record (bool tripped)')
        # Finite JSON only (NaN, Infinity and 1e999 never reach play or telemetry), checked
        # at the depth the decision row will hold it: the row nests the response once.
        encoded(dict(search=response))

    def _refused(self,request,cause,error):
        return dict(schema=wire.SCHEMA,request_id=request['request_id'],rung=self.rung,status='REFUSED',
            action_index=None,q_values=None,refusal=(type(error).__name__+': '+str(error))[:1000],cause=cause,
            requested_worlds=None,constructed_worlds=None,decision_seconds=None,client_refused=True,**self.mode())


def request_search_tables(name):
    """A client's search_tables field from a registered pin name (pokezero.search_tables): None or the default pin sends no
    field, so a default client's requests are unchanged; any other registered pin sends its compact {name, sha256} identity,
    which a non-default search server requires exactly and a default server refuses."""
    if name is None:return None
    from . import search_tables
    try:pin=search_tables.search_table_pin(name)
    except search_tables.SearchTableError as error:raise ValueError(str(error))from None
    if pin.name==search_tables.DEFAULT_SEARCH_TABLES:return None
    return MappingProxyType(dict(name=pin.name,sha256=pin.sha256))


def request_set_source(name, mechanics_revision=None):
    """A client's set_source field: None (the default home: no field, so a default client's requests are unchanged) or a
    declared set source's compact {name, sha256} identity (the pin and its lineage digest, from the lineage registry), with
    its declared mechanics revision (pokezero.mechanics_revision) only when there is one, which a server whose root encoder
    is built on that home under that revision requires exactly. The default set source on a declared revision is refused by
    name."""
    from . import mechanics_revision as declared_mechanics
    mechanics=declared_mechanics.check(mechanics_revision,context='search client')
    declared_mechanics.require_supported(name,mechanics,context='search client')
    if name is None:return None
    from . import set_source as declared
    record=declared.lineage(declared.check(name,context='search client'))
    identity=dict(name=record.pin,sha256=record.sha256)
    if mechanics is not None:identity[declared_mechanics.KEY]=mechanics
    return MappingProxyType(identity)


def request_kind(legal_action_mask):
    """forced: one legal action; switch: no move legal (a forceSwitch request); else move."""
    legal=tuple(map(bool,legal_action_mask))
    if len(legal)!=9 or not any(legal):raise ValueError('nine-action legal mask required')
    if sum(legal)==1:return 'forced'
    return 'move'if any(legal[:4])else'switch'


def searched_action(response,observation):
    """(action, None) only for a COMPLETE legal action with finite |q| <= Q_BOUND.

    q may be an int or a float, never a bool; a huge JSON integer is compared
    exactly (no float conversion), so it is refused without overflow.
    """
    if response['status']!='COMPLETE':return None,response['cause']
    action=response.get('action_index');q=response.get('q_values')
    if type(action)is not int or not 0<=action<9 or not observation.legal_action_mask[action]:return None,'illegal_action'
    if type(q)is not list or len(q)!=9:return None,'bad_q'
    value=q[action]
    if (type(value)not in (int,float)or type(value)is float and not math.isfinite(value)
            or not abs(value)<=Q_BOUND):return None,'bad_q'
    return action,None


# RECHARGE_MOVES, own_moves, recharge_lane and recharge_guarded live in the shared guard module (depthn_effect_guard), the
# one the re-pricer and the RR scorer import too; they are re-exported here under their old names.
from .depthn_effect_guard import CAUSE as EFFECT_GUARD,RECHARGE_MOVES,own_moves,recharge_guarded,recharge_lane  # noqa: E402,F401


def battle_turn(lines):
    """The last |turn|N in the owner's lines; None before the first turn line."""
    for line in reversed(lines):
        if line.startswith('|turn|'):
            value=line.split('|')[2]
            return int(value)if value.isascii()and value.isdigit()else None
    return None


def factory(config,*,raw_factory,client,telemetry_path,arm,cell=None,archive_sha256=CHAMPION_ARCHIVE_SHA256):
    if (type(raw_factory)is not OwningActorFactory or raw_factory.contract!=ActorContract.champion()or arm not in ARMS
            or (client is not None if arm=='RAW'else type(client)is not Client or client.rung!=arm)
            or type(archive_sha256)is not str or len(archive_sha256)!=64 or any(c not in '0123456789abcdef'for c in archive_sha256)):
        raise ValueError('champion raw factory, matching DepthN arm/client and champion archive required')
    require_actor_factory(config,raw_factory)
    path=Path(telemetry_path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb'):pass  # One fresh decision log per game; never appended across cells.
    cell=None if cell is None else json.loads(encoded(cell))
    policy_id=POLICY_IDS[arm];pending={}
    def write(blob):
        if type(blob)is dict:blob=encoded(blob)
        with path.open('ab')as stream:stream.write(blob+b'\n');stream.flush();os.fsync(stream.fileno())
    writer=None if client is None else TelemetryWriter(write)
    def emit(blob):
        if writer is not None and pending['timer'].enabled:writer.submit(blob)
        else:write(blob)
    def backend(contract,*,env_config,**identity):
        pending.clear();pending['index']=0
        provider=raw_factory.backend_factory(contract,env_config=env_config,**identity)
        timer=pending['timer']=TimerState(required=client is not None and client.ladder_timer)
        def receive(lines,*,received_at):
            timer.feed(lines,now=received_at)
        provider.observe_timer_receipt=receive
        encode=provider.encode
        def capture(snapshot):
            started=clock()
            budget=timer.budget(now=started,turn=battle_turn(snapshot.lines)) if timer.enabled else None
            output=encode(snapshot);pending.update(snapshot=snapshot,started=started,budget=budget);return output
        provider.encode=capture
        return provider
    def policy(contract,*,model,result):
        fallback=raw_factory.policy_factory(contract,model=model,result=result)
        searcher=None if client is None else ThreadPoolExecutor(1,thread_name_prefix='depthn-search')
        class LivePolicy(RawPolicy):
            def claim(self,c):fallback.claim(c);super().claim(c)

            def reselect(self, original, observation, *, rng):
                row = pending['choice_row']
                decision = fallback.reselect(original, observation, rng=rng)
                row['attempted_action_index'] = row['played_action_index']
                row['played_action_index'] = decision.action_index
                if client is not None:
                    if isinstance(row.get('timer'), dict) and row['cause'] is not None:
                        row.setdefault('pre_reselection_cause', row['cause'])
                    row.update(source='greedy_fallback', cause=TRAPPED_SWITCH, search_differs=None)
                return replace(decision, metadata={**dict(decision.metadata), 'depthn_live': dict(
                    arm=arm, source=row['source'], cause=row['cause'],
                    request_id=None if row['search'] is None else row['search']['request_id'])})

            def _emit_held(self, acknowledgement):
                # With maybe-trapped switches on, a decision's row is held until its acknowledgement. A confirmed row
                # is emitted exactly as before; a row whose choice was never acknowledged carries `acknowledgement`
                # ('abandoned': no acknowledgement will come, because the transport did not send the choice or the
                # server refused a sent maybe-trapped switch whose re-decision could not start before the deadline;
                # 'closed': the game ended first), so a reader of
                # played_action_index as a played action (the journal rebuild and archive, the reprice) can exclude it.
                row = pending.pop('choice_row', None)
                if row is not None:
                    if acknowledgement is not None:
                        row = dict(row, acknowledgement=acknowledgement)
                    emit(row if pending['timer'].enabled else encoded(row))

            def confirm_choice(self, choice):
                self._emit_held(None)

            def abandon_choice(self):
                # The transport did not send this choice (superseded, or replaced by its default): its row is emitted,
                # marked, and the next selection may proceed.
                self._emit_held('abandoned')

            def close(self):
                # A row still held (the game ended before its acknowledgement) is emitted, marked; whatever that
                # raises, the fallback, the search executor and the telemetry writer are closed, and the error then
                # propagates (the actor's close receipt records it).
                held_error = None
                try:
                    self._emit_held('closed')
                except BaseException as error:
                    held_error = error
                try:fallback.close()
                finally:
                    if searcher is not None:searcher.shutdown(wait=False)
                    if writer is not None:
                        self.telemetry_complete=writer.close()
                        self.telemetry_status=writer.status()
                if held_error is not None:
                    raise held_error
        def select(observation,*,rng):
            entered=clock();snapshot=pending.pop('snapshot',None);started=pending.pop('started',None)
            if snapshot is None or started is None or observation.metadata.get('owner_prefix_sha256')!=snapshot.prefix_sha256:
                raise ValueError('same current B2 owning root required')
            index=pending['index'];pending['index']+=1;kind=request_kind(observation.legal_action_mask)
            budget=pending.pop('budget',None)
            # Untimed screens retain overlap. Timed play prepares raw before any search.
            searching=None if client is None or kind=='forced' or budget is not None else searcher.submit(client.request,snapshot,decision_index=index,started=started)
            greedy=fallback.select_action(observation,rng=rng);greedy_seconds=clock()-entered
            raw_late=budget is not None and budget.hard_deadline is not None and clock()>=budget.hard_deadline
            response=action=cause=guard=None;guards=[]
            if client is None:source='raw_arm'
            elif kind=='forced':source='single_legal'
            else:
                if budget is None:
                    response=searching.result()
                elif raw_late:
                    cause='raw_deadline_miss'
                elif budget.cause:
                    cause=budget.cause
                else:
                    response,cause=client.deadline_search.run(
                        lambda:client.request(snapshot,decision_index=index,started=started,hard_deadline=budget.deadline),
                        budget.deadline)
                if response is not None:action,cause=searched_action(response,observation)
                if action is not None:
                    moves=own_moves(snapshot.own_request_line);base=int(greedy.action_index)
                    if recharge_guarded(moves,action,base):
                        guard=dict(searched_action=action,searched_move=moves[action],greedy_move=moves[base]if 0<=base<4 else None)
                        guards.append(OWN_RECHARGE)
                    if (response.get('effect_guard')or {}).get('tripped')is True:guards.append(EFFECT_GUARD)
                    if guards:action,cause=None,guards[0]   # the first cause stands; guard_causes keeps them all
                if budget is not None and clock()>=budget.deadline and action is not None:
                    action,cause=None,'hard_deadline'
                source='search'if action is not None else'greedy_fallback'
            if action is not None:
                decision=PolicyDecision(action,policy_id,action_probability=1.,value_estimate=float(response['q_values'][action]),
                    metadata=dict(depthn_live=dict(arm=arm,source=source,cause=None,request_id=response['request_id'])))
            else:
                decision=replace(greedy,metadata={**dict(greedy.metadata),'depthn_live':dict(arm=arm,source=source,cause=cause,
                    request_id=None if response is None else response['request_id'])})
            served=response is not None and response.get('client_refused')is False
            row=dict(schema=ROW_SCHEMA,arm=arm,policy_id=policy_id,cell=cell,battle_id=snapshot.battle_id,owner=snapshot.owner,
                stream_id=snapshot.stream_id,generation=snapshot.generation,turn=battle_turn(snapshot.lines),decision_index=index,
                request_kind=kind,prefix_sha256=snapshot.prefix_sha256,
                archive_sha256=response.get('archive_sha256')if served else archive_sha256,archive_source='server'if served else'pinned',
                deadline_seconds=None if client is None else client.deadline,reserve_seconds=None if client is None else client.reserve,
                encode_seconds=entered-started,
                greedy=dict(action_index=greedy.action_index,policy_id=greedy.policy_id,action_probability=greedy.action_probability,
                    value_estimate=greedy.value_estimate,seconds=greedy_seconds),
                search=response,played_action_index=decision.action_index,source=source,cause=cause,
                search_differs=None if action is None else action!=greedy.action_index,recharge_guard=guard,guard_causes=guards,
                select_seconds=clock()-started)
            if budget is not None:
                row['timer']=dict(budget.record(),raw_ready_after_cutoff=raw_late,telemetry_dropped=writer.dropped if writer else 0)
            try:blob=row if budget is not None else encoded(row)
            except Exception as error:
                if response is None:raise
                # Server content the row cannot hold: a minimal server_error row, and greedy is played.
                rid=response.get('request_id');rid=rid if type(rid)is str else None
                response=dict(schema=wire.SCHEMA,request_id=rid,status='REFUSED',cause='server_error',client_refused=True,
                    refusal=('telemetry row: '+type(error).__name__+': '+str(error))[:1000],
                    **{k:response.get(k)if type(response.get(k))is float else None for k in ('budget_seconds','client_wall_seconds')})
                source,cause='greedy_fallback','server_error'
                decision=replace(greedy,metadata={**dict(greedy.metadata),'depthn_live':dict(arm=arm,source=source,cause=cause,request_id=rid)})
                row.update(search=response,played_action_index=decision.action_index,source=source,cause=cause,search_differs=None,
                    recharge_guard=None,guard_causes=[],archive_sha256=archive_sha256,archive_source='pinned')
                blob=encoded(row)
            if raw_factory.allow_maybe_trapped_switches:
                if 'choice_row' in pending:
                    raise ValueError('previous DepthN choice requires acknowledgement')
                pending['choice_row'] = row
            else:
                emit(blob)
            return decision
        return LivePolicy(contract,select,fallback.reset)
    value=OwningActorFactory('jax-owning',raw_factory.contract,backend,policy,
                             allow_maybe_trapped_switches=raw_factory.allow_maybe_trapped_switches)
    from .owning_worker_runtime import register_factory
    # The champion's raw factory remains the owner of the shared compiled B2 functions.
    register_factory(value,lambda:{})
    return require_actor_factory(config,value)


class Runtime:
    """One declared cell through ChampionWorkerRuntime and the original bridge."""
    def __init__(self,*,client,telemetry_path,arm,cell,original=None,archive_sha256=CHAMPION_ARCHIVE_SHA256):
        from .owning_worker_runtime import ChampionWorkerRuntime
        if (arm not in ARMS or (client is None)!=(arm=='RAW')or type(cell)is not dict
                or any(type(cell.get(k))is not int for k in ('pair_ordinal','seed','seat','fp_seed'))or cell['seat']not in (0,1)):
            raise ValueError('declared arm, matching client and literal cell required')
        self.original=ChampionWorkerRuntime()if original is None else original
        self.client=client;self.telemetry_path=telemetry_path;self.arm=arm;self.cell=cell;self.factory=None
        self.archive_sha256=archive_sha256

    async def run(self,config):
        from . import foulplay_bridge as bridge
        cell=self.cell
        if self.factory is not None:raise ValueError('one game per DepthN runtime; no replay')
        if (config.games!=1 or config.seed_start!=cell['seed']or config.foulplay_random_seed!=cell['fp_seed']
                or config.pokezero_player!=('p1','p2')[cell['seat']]):
            raise ValueError('game configuration differs from the declared cell')
        original=self.original.prepare(config)
        self.factory=factory(config,raw_factory=original,client=self.client,telemetry_path=self.telemetry_path,arm=self.arm,cell=cell,
            archive_sha256=self.archive_sha256)
        model,result,env,spec,vocab,dex,masks,digest=self.original.runtime
        policy_id=POLICY_IDS[self.arm]
        policy=bridge._build_policy(config=config,model=model,result=result,value_model=model,value_result=result,
            env_config=env,rollout_config=bridge.RolloutConfig(max_decision_rounds=config.max_decision_rounds,
            format_id=config.format_id),policy_id=policy_id)
        return await bridge._run_controlled_foulplay_games(config,policy=policy,policy_id=policy_id,
            vocab=vocab,dex=dex,observation_spec=spec,feature_masks=masks,checkpoint_sha256=digest,
            owning_actor_factory=self.factory,actor_runtime=(model,result,env))
