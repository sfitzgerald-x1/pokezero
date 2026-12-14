#!/usr/bin/env python3
"""One long-lived GPU listener answering ladder search requests with DepthN depth 2 over ProtocolConstructor worlds.

Design. build() loads Codex's pinned constructor inputs (phase_d_protocol_constructor.load_inputs: B2 catalog, bound
source, engine metadata, owning config), the champion (champion_evaluator's flags: archive and checkpoint sha256s, bf16 by
default), one ProtocolConstructor (W from the rung, sessions keyed by the rung), the executor over the same metadata and
catalog, and one DepthNPricer per capacity bucket (depthn_live_search.make_pricers), and returns a DepthNLiveSearch
(--refuse-classes passed through: those root classes are refused before pricing; recorded in the header and READY). run()
warms it up on --warmup-requests (every bucket's programs compile while nothing listens), wraps it for --telemetry and
serves it until stopped (SIGTERM or an interrupt); it is never restarted per game.
- Server is phase_d_search_server.Server set up through its own _initialize, as phase_d_ladder_transport.Server: Codex's
  framing, handle loop, bounded queue, batch window, single consumer and single executor thread, unchanged. Its one
  change is the queue. ArrivalQueue stamps each request dict with the arrival time the handle loop itself takes and
  queues beside it (the item's third member: the time.monotonic() its server_wall_seconds counts from) as the item enters
  the queue, through asyncio.Queue._put, the hook put and put_nowait share. process_many reads the stamp for
  expired_in_queue; a client cannot forge it (the stamp overwrites any value sent). The queue is the one point the handle
  loop and the consumer share, so hooking it stamps arrival without copying (and so forking) Codex's handle loop.
- READY: one JSON line (the run header, each bucket's cold (compile and run) and warm seconds, the program count, the carry
  reference root (address and classes), the full warmup report) printed once warmup is done AND this server's own listener has accepted a probe connection: the probe
  counts only when Codex's handler registers it in this server's `clients` while serving, so another process already
  listening on the port never triggers READY (the bind then fails and serve raises). The Server (Codex's queue and
  batch checks) is built before the warmup, so a bad queue setting fails before any compile.
- Telemetry (--telemetry PATH, appended): a `ready` row (the READY line), then one `request` row per request (the
  response, the request's address, rung, budget and line count, its arrival and the server-side seconds to its result),
  written, flushed and fsynced per batch by a writer thread, off the executor's critical path.
- server_id (--server-id, default HOSTNAME:PORT): this process's name, in READY and in every response it sends, so a client
  behind a pool (scripts/depthn_live_proxy) records which process answered and the panel readout breaks latency down by it.
Batched serving (--prepare-workers N > 0; off by default, when everything above is exactly as before): prepare runs in N worker
processes (gpu_engine.prepare_pool: each its own constructor, built by worker_constructor from this server's own arguments, on
the CPU, battle affinity) and requests go through gpu_engine.depthn_batching.Pipeline (a scheduler, a device thread and a
reduce thread; its docstring has the flush rule). Server.consume is then the pipeline's consumer: it takes each queued request
as it arrives while fewer than --queue-limit are in flight (so the handle loop's put still backpressures), and sets each
request's future when its response is ready (after the request_id check Codex's consumer makes). Responses may complete out of
arrival order across connections; each connection still has one request in flight and gets its own answer (Codex's handle
loop: put, then await that request's future, then write it). On the queue's None (serve's exit, SIGTERM) it admits nothing
more, answers everything accepted, then stops the pipeline and the workers. Warmup prepares through the workers (every worker
first prepares the saved requests once, so its first-use compiles happen before READY). Telemetry rows also count JAX backend
compiles since the previous row (this process: `compiles`; the request's prepare worker: pipeline.prepare_compiles).
JAX: x64 pinned off (as Codex's ladder server) and the matmul precision hard-pinned to --matmul-precision (default
'highest', the precision the champion gates R1/R2/R3 were certified under, through the environment's
JAX_DEFAULT_MATMUL_PRECISION; Codex's ladder server uses 'highest' too). The server refuses to start when the environment
names another precision (checked before anything heavy loads) and again when JAX's own jax_default_matmul_precision differs
once it is imported (in build, before any warmup); READY and the telemetry header record it, and depthn_live_search
records it in every response's pricer identity. The champion's own precision flag (bf16 by default) sets its forward.
V2 archives (--v2-archive with its archive, checkpoint and label-vocabulary sha256s; exclusive with --champion-archive): a committed
V2 actor archive prices every root and leaf (champion_evaluator.V2ArchiveEvaluator; a calculator-on archive computes its own
calculator features at every forward). Before anything compiles, build refuses an archive whose declarations differ from what this
server serves (champion_evaluator.check_v2_declarations): its law (version and hash) against --set-posterior-law and against the
law the constructor's catalog encodes, and its v5 calculator declaration against --v5-calc-k1 (the K1 payload, its bytes held to
--v5-calc-k1-sha256) under that law; then its vocabulary, masks and self_moves against the catalog (check_v2_binding). READY records
the archive's declarations.
Home set source (--set-source NAME --set-source-root ROOT; docs/set_source.md): the set source the root encoder is built on is
the served V2 archive's own declaration, read in main before the prepare workers start or the constructor is built
(resolve_set_source; a caller of build() that skips it is still refused by name when the archive is loaded, because the
archive must then declare the set source args.set_source names, v5_model.load's expected_set_source). An archive that declares none
is served exactly as before (the default, pinned). A declared archive needs --set-source-root (the pin's built checkout, a
separate argument from --showdown-root, the mechanics checkout; neither is inferred from the other), and --set-source, when
given, must equal the declaration. The constructor then encodes with the home's tables (phase_d_protocol_constructor
.load_home_inputs), the worlds default to the home's own source (--search-tables naming the home itself is refused), READY
records set_source, every request must name it, and the compilation cache is a home-specific subdirectory. The archive's
declared mechanics revision (pokezero.mechanics_revision; absent: the champion's) is read beside it (archive_mechanics): it
joins the constructor's contract (for_set_source(home, revision)), so --showdown-root must be checked out at that revision
(refused by name both ways), it is passed to the archive's loader, and only when declared it joins the set_source object
READY, requests and responses carry and the compilation-cache subdirectory; the default set source on a declared revision is
refused by name.
Per-request modes (--search-depths 1,2[,3] and/or --reply-model NAME ARCHIVE SHA256 CHECKPOINT_SHA256, repeatable; off by default):
a request may name its search_depth and reply_model (O, the evaluator's own policy, is always served), each defaulting to
--default-search-depth / --default-reply-model (depthn_live_search's module docstring, Modes). Serial prepare only. Depth 3 prices
on its own pricers (top-k widths per ply 2..3, --deep-widths, default 3,3), sharing the depth-2 pricers' program table.
Reply scope (--reply-scope, default tree; depthn_live_search's module docstring, Reply scope): under tree the reply model (a
--reply-archive or a hosted --reply-model) prices every opponent decision of the tree, the root and every ply below it; root keeps
the rule before the flag exactly (the reply model at the root only: the same programs, AOT keys and results). A request may name
its own reply_scope. --reply-below-root is the actor-bank route of the tree rule (a reply model with the evaluator's own network
configuration); with it the scope is root (the bank already prices below the root) and --reply-scope tree is refused. The AOT
static key gains ('reply_scope', 'tree', chunk) only when a reply model is served under tree, so root's keys are unchanged.
"""
import argparse
import asyncio
from contextlib import suppress
from dataclasses import astuple
import json
import os
from pathlib import Path
import queue
import re
from types import SimpleNamespace
import signal
import socket
import subprocess
import threading
import time

from pokezero import phase_d_search_server as original
from gpu_engine import atomic_compilation_cache,champion_evaluator as evaluators,depthn_live_search as live


class ArrivalQueue(asyncio.Queue):
    """asyncio.Queue stamping request[live.ARRIVAL] = arrival on each (request, future, arrival) item it accepts, and keeping,
    per connection handler task (the putter), the future of the request whose answer it owes (owing: a handler has one request
    in flight; the entry goes when its answer is written, AnswerMark, or the task ends), so a stop can wait for exactly the
    handlers that still have an answer to write."""
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.owing={}

    def _put(self,item):
        if item is not None:
            item[0][live.ARRIVAL]=item[2];task=asyncio.current_task()
            if task is not None:
                if task not in self.owing:task.add_done_callback(lambda done:self.owing.pop(done,None))
                self.owing[task]=item[1]
        super()._put(item)


class AnswerMark:
    """A connection's StreamWriter for Codex's handle: write() (the handle loop's one write per request: the answer) also
    clears its task's debt in `owing`; everything else is the writer's."""
    def __init__(self,writer,owing):self._writer=writer;self._owing=owing

    def write(self,data):
        self._writer.write(data);self._owing.pop(asyncio.current_task(),None)

    def __getattr__(self,name):return getattr(self._writer,name)


class Server(original.Server):
    def __init__(self,search,*,max_requests=4,batch_wait_seconds=.005,queue_limit=256,pipeline=None):
        if not callable(getattr(search,'process_many',None)):raise ValueError('a search object with process_many required')
        self._initialize(search,max_requests,batch_wait_seconds,queue_limit)
        self.queue=ArrivalQueue(queue_limit);self.loop=self.task=None;self.stopping=False;self.limit=queue_limit
        self.pipeline=pipeline   # with one, consume() is the pipeline's (module docstring); without, Codex's
        self.inflight=0

    async def consume(self):
        """Codex's consumer, or with a pipeline: each queued request submitted as it arrives while fewer than queue_limit are in
        flight; its future set when its response is ready; on None, everything accepted answered, then the pipeline stopped."""
        if self.pipeline is None:return await super().consume()
        if self.started:raise ValueError('one shared GPU queue consumer required')
        self.started=True;loop=asyncio.get_running_loop();slots=asyncio.Semaphore(self.limit)
        while True:
            await slots.acquire()
            item=await self.queue.get()
            if item is None:
                slots.release();self.queue.task_done();break
            request,future,_=item;self.inflight+=1
            self.pipeline.submit(request,lambda response,request=request,future=future:loop.call_soon_threadsafe(self._settle,request,future,response,slots))
        for _ in range(self.limit):await slots.acquire()   # drain: every accepted request answered
        await loop.run_in_executor(None,self.pipeline.close)

    def _settle(self,request,future,response,slots):
        """On the loop: one request's end (Codex's consumer's checks: a response for another request_id is an error)."""
        self.inflight-=1;slots.release();self.queue.task_done()
        if future.done():return
        if isinstance(response,BaseException):future.set_exception(RuntimeError(type(response).__name__+': '+str(response)));return
        if not isinstance(response,dict)or response.get('request_id')!=request.get('request_id'):
            future.set_exception(RuntimeError('ValueError: shared GPU result order/address differs'));return
        finish=getattr(self.search,'finish',None)
        future.set_result(finish(request,response)if callable(finish)else response)

    async def serve(self,host,port,*,on_ready=None):
        """Codex's serve (listener and consumer; on exit it drains accepted work and shuts the executor down), plus on_ready()
        once the listener accepts a connection, and stop() from any thread (SIGTERM when serving on the main thread)."""
        self.loop=asyncio.get_running_loop();self.stop_event=asyncio.Event();self.task=asyncio.ensure_future(self._serve(host,port))
        if threading.current_thread()is threading.main_thread():self.loop.add_signal_handler(signal.SIGTERM,self.stop)
        try:
            if on_ready is not None and await self._listening(host,port):on_ready()
            await self.task
        except asyncio.CancelledError:
            if not self.stopping:raise

    async def _listening(self,host,port,*,patience=1.):
        """True once THIS server accepted a probe connection on (host, port): Codex's handle registers its task in
        self.clients, so the probe counts only when a new task appears there while serving (its empty read then ends the
        handler quietly). A connection accepted by anything else on the port never counts. False, or the listener's own
        error (e.g. the port in use), if serving ended first."""
        while not self.task.done():
            known=set(self.clients)
            try:_,writer=await asyncio.open_connection(host,port)
            except OSError:await asyncio.wait({self.task},timeout=.02);continue
            try:
                deadline=self.loop.time()+patience
                while not self.task.done()and self.loop.time()<deadline:
                    if set(self.clients)-known:return True
                    await asyncio.wait({self.task},timeout=.01)
            finally:
                writer.close()
                with suppress(OSError):await writer.wait_closed()
        self.task.result();return False

    async def _serve(self,host,port):
        """Codex's serve (phase_d_search_server.Server.serve), its steps in its order, stopped by stop()'s event instead of by
        cancelling the listener's serve_forever: since CPython 3.13.(14..18) a cancelled serve_forever also closes every client
        connection at once (asyncio.Server.close_clients), so the answers owed to requests already accepted were lost (the
        pipelined server's drain test failed on CI). Here the listener only stops accepting; then, as Codex's: closing set,
        the queue's sentinel, the consumer drained (every accepted request's future set), each handler owed an answer waited
        for while it writes it and ends (closing: at most 10 s), the other handlers (idle on their connections) ended, the
        executor shut down."""
        consumer=asyncio.create_task(self.consume());server=None
        try:
            server=await asyncio.start_server(lambda reader,writer:self.handle(reader,AnswerMark(writer,self.queue.owing)),host,port)
            await self.stop_event.wait()
        finally:
            if server is not None:server.close()   # no new connections; the accepted ones stay open until answered
            self.closing=True
            await self.queue.put(None)
            await consumer
            owed=[task for task,future in self.queue.owing.items()if future.done()and not task.done()]
            if owed:await asyncio.wait(owed,timeout=10.)   # each writes the answer it owes, then (closing) leaves its loop
            for task in tuple(self.clients):task.cancel()
            await asyncio.gather(*self.clients,return_exceptions=True)
            if server is not None:await server.wait_closed()
            self.executor.shutdown(wait=True,cancel_futures=False)

    def stop(self):
        """Stop serving, from any thread: the listener closes, accepted requests are answered, then serve returns."""
        self.stopping=True
        if self.loop is not None:self.loop.call_soon_threadsafe(self.stop_event.set)


def request_row(request,response,finished):
    """A telemetry row: the response, the request's address (not its lines, which grow every decision: their count), its
    arrival stamp and the server-side seconds from arrival to the result."""
    q=request if isinstance(request,dict)else{};arrival=q.get(live.ARRIVAL)
    return dict(kind='request',response=response,address={k:q.get(k)for k in('battle_id','owner','stream_id','decision_index','generation','prefix_sha256')},
        rung=q.get('rung'),budget_seconds=q.get('budget_seconds'),lines=len(q['lines'])if isinstance(q.get('lines'),list)else None,
        arrival_monotonic=arrival,server_seconds=finished-arrival if type(arrival)in(int,float)else None)


class CompileCounter:
    """This process's JAX backend compiles (jax.monitoring's backend_compile_duration events), persistent compilation cache
    hits and misses (its cache_hits events; cache_misses: an entry compiled and written), and cache entries it could not read
    (JAX's 'Error reading persistent compilation cache entry' warnings, as shown), read as deltas: run() reads the warmup's
    at READY (recorded there), so each request row's are its own."""
    EVENT='/jax/core/compile/backend_compile_duration';HIT='/jax/compilation_cache/cache_hits';MISS='/jax/compilation_cache/cache_misses'
    UNREADABLE='Error reading persistent compilation cache entry'
    KEYS=('compiles','compile_seconds','cache_hits','cache_misses','cache_read_errors')

    def __init__(self):
        self.now=dict.fromkeys(self.KEYS,0);self.now['compile_seconds']=0.;self.read=dict(self.now);self.lock=threading.Lock()
        try:
            import jax
            jax.monitoring.register_event_duration_secs_listener(self._listen);jax.monitoring.register_event_listener(self._event)
        except Exception:pass   # noqa: BLE001 -- a JAX without monitoring: the counts stay 0
        import warnings
        shown=warnings.showwarning
        def showwarning(message,category,filename,lineno,file=None,line=None):
            if self.UNREADABLE in str(message):
                with self.lock:self.now['cache_read_errors']+=1
            return shown(message,category,filename,lineno,file,line)
        warnings.showwarning=showwarning

    def _listen(self,event,duration,**kw):
        if event==self.EVENT:
            with self.lock:self.now['compiles']+=1;self.now['compile_seconds']+=duration

    def _event(self,event,**kw):
        key={self.HIT:'cache_hits',self.MISS:'cache_misses'}.get(event)
        if key is not None:
            with self.lock:self.now[key]+=1

    def delta(self):
        """{compiles, compile_seconds, cache_hits, cache_misses, cache_read_errors} since the previous read."""
        with self.lock:
            out={k:self.now[k]-self.read[k]for k in self.KEYS};self.read=dict(self.now)
        return out


class Recorder:
    """What the Server calls: the search's process_many, its responses stamped with server_id (when one is given), plus telemetry
    rows queued for a writer thread (each with the backend compiles since the previous row)."""
    def __init__(self,search,path=None,*,server_id=None,compiles=None):
        if server_id is not None and (type(server_id)is not str or not server_id):raise ValueError('a non-empty server_id required')
        self.search=search;self.server_id=server_id;self.rows=self.thread=self.file=None;self.compiles=compiles
        if path is not None:
            self.file=open(path,'a',encoding='utf-8');self.rows=queue.SimpleQueue()
            self.thread=threading.Thread(target=self._write,name='depthn-live-telemetry',daemon=True);self.thread.start()

    def process_many(self,requests):
        requests=list(requests);responses=self.search.process_many(requests);finished=time.monotonic()
        if self.server_id is not None:responses=[dict(r,server_id=self.server_id)if isinstance(r,dict)else r for r in responses]
        if self.rows is not None:self.rows.put(self._rows(requests,responses,finished))
        return responses

    def finish(self,request,response):
        """One pipelined request's response (Server._settle): stamped and recorded as process_many's are."""
        finished=time.monotonic()
        if self.server_id is not None and isinstance(response,dict):response=dict(response,server_id=self.server_id)
        if self.rows is not None:self.rows.put(self._rows([request],[response],finished))
        return response

    def _rows(self,requests,responses,finished):
        rows=[request_row(q,r,finished)for q,r in zip(requests,responses)]
        if self.compiles is not None and rows:rows[0].update(self.compiles.delta())
        return rows

    def record(self,row):
        if self.rows is not None:self.rows.put([row])

    def _write(self):
        while(rows:=self.rows.get())is not None:
            self.file.write(''.join(json.dumps(r,sort_keys=True,default=repr)+'\n'for r in rows));self.file.flush();os.fsync(self.file.fileno())

    def close(self):
        if self.rows is not None:self.rows.put(None);self.thread.join();self.file.close();self.rows=None


def _print(row):print(json.dumps(row,sort_keys=True,default=repr),flush=True)


PRECISION_ENVIRONMENT='JAX_DEFAULT_MATMUL_PRECISION'


def check_precision_environment(p,args):
    """Before anything heavy loads: JAX reads JAX_DEFAULT_MATMUL_PRECISION at import, and it must name the pinned precision.
    An early fail-fast only: the guard is build()'s check of JAX's own setting, which also catches a process that imported
    or reconfigured JAX before this check could see it."""
    found=os.environ.get(PRECISION_ENVIRONMENT)
    if found!=args.matmul_precision:
        p.error(f'{PRECISION_ENVIRONMENT} must be {args.matmul_precision!r} (the precision the champion gates were certified under); found {found!r}')


def matmul_precision():
    """JAX's own default matmul precision, as configured in this process."""
    import jax
    return str(jax.config.jax_default_matmul_precision)


def _warm_search(search, server, requests, pool, warm_in, warm_saved):
    options = {}
    if warm_in:
        options["warm_in"] = warm_in
    if warm_saved:
        options["warm_in_saved"] = True

    mode = os.environ.get("POKEZERO_SEARCH_PENDING_CHANCE")
    pending = mode in ("warm", "jit")
    readout = os.environ.get("POKEZERO_SEARCH_READOUT") == "jit"
    if not pending and not readout:
        return search.warmup(requests, **options)

    serial = (pool is None and server.max_requests == 1 and getattr(search, "pool", None) is None
              and getattr(search, "rung", None) == "DN2W32")
    captured, snapshots = [], []
    if pending:
        from gpu_engine import pending_chance
        if serial and pending_chance.supported(getattr(search, "constructor", None), getattr(search, "device", None)):
            options["on_first_world"] = captured.append
    if readout:
        from gpu_engine import search_readout
        if serial and search.device == "cpu" and search._view_b() and search_readout.eligible(search.constructor):
            options["on_first_readout"] = snapshots.append

    report = search.warmup(requests, **options)
    if pending:
        ready = "off"
        if captured:
            state, = captured
            ready = server.executor.submit(pending_chance.warm, search.constructor, search.device, mode, state).result()
        report = dict(report, pending_chance=dict(requested=mode, ready=ready))
    if readout:
        if len(snapshots) == 1:
            result = server.executor.submit(search_readout.warm, search.constructor, snapshots[0]).result()
        else:
            reason = ("requires serial CPU law-3 self-moves owner with peer view B"
                      if "on_first_readout" not in options else f"stock owner snapshots: {len(snapshots)}")
            result = dict(requested="jit", ready="off", reason=reason)
        report = dict(report, readout=result)
    return report


def run(search,*,host,port,warmup_requests,max_requests,batch_wait_seconds=.005,queue_limit=256,telemetry=None,header=None,log=_print,on_server=None,
        server_id=None,pool=None,pipeline_options=None,warm_in=()):
    """Build the Server (Codex's queue checks), warm `search` up, then serve until stopped; READY is logged (and recorded)
    once it is warm AND its own listener accepts connections. `on_server(server)` sees the Server before the warmup (its
    stop() ends run once serving). With `pool` (a started PreparePool of this search's constructor), the search prepares
    through it and serves through a depthn_batching.Pipeline (pipeline_options: its keywords); the pool is closed on exit.
    `warm_in`: prepare's warm-in list (DepthNLiveSearch.warmup's: this process's own prepare), when there is one."""
    compiles=CompileCounter();recorder=None
    try:   # the pool's workers are up: everything from here closes them on the way out
        recorder=Recorder(search,telemetry,server_id=server_id,compiles=compiles)
        server=Server(recorder,max_requests=max_requests,batch_wait_seconds=batch_wait_seconds,queue_limit=queue_limit)
        if on_server is not None:on_server(server)
        workers=None
        local=pool is not None and(pipeline_options or{}).get('local_battles',0)>0;warm_saved=False
        if local:
            pool.attach_local(search.constructor)   # batch 1 in process: this search's own prepare, warmed below as the serial server's
            warm_saved=True   # as a worker's two passes: warmup's own prepares go to the workers once the pool is attached, so
            # this slot's prepare warms the warmup requests here (leniently, as the workers do), then the list (strictly)
        elif pool is not None:warm_in=()   # nothing prepares in this process: only the workers warm in (at their start)
        if pool is not None:
            started=time.perf_counter();pool.wait_ready();search.attach_pool(pool)
            workers=dict(workers=pool.size,ready_wait_seconds=time.perf_counter()-started,warm_in={w.index:(w.ident or{}).get('warm_in')for w in pool.workers},
                atomic_cache={w.index:(w.ident or{}).get('atomic_cache')for w in pool.workers})
            if(pipeline_options or{}).get('reply_forward')=='device'and getattr(search,'reply',None)is not None:
                search.reply_batches=tuple(search.buckets)   # warmup compiles each bucket's batched reply forward, both seats
        warm = _warm_search(search, server, warmup_requests, pool, warm_in, warm_saved)
        buckets=warm.get('buckets',{})
        if (cache:=getattr(search,'program_cache',None)) is not None:
            from gpu_engine.depthn_aot import heap_stats
            warm=dict(warm,aot=dict(cache.stats(),heap=heap_stats()))
        if pool is not None:
            from gpu_engine.depthn_batching import Pipeline
            server.pipeline=Pipeline(search,pool,max_batch=max_requests,**(pipeline_options or{})).start()
            warm=dict(warm,prepare_workers=dict(workers,rss_bytes=pool.rss()),pipeline=dict(pipeline_options or{},max_batch=max_requests))
        ready=dict(event='READY',host=host,port=port,server_id=server_id,**(header or{}),cold_seconds={b:x.get('cold_seconds')for b,x in buckets.items()},
            warm_seconds={b:x.get('warm_seconds')for b,x in buckets.items()},programs=warm.get('programs'),carry_reference=warm.get('carry_reference'),warmup=warm,
            warmup_compiles=compiles.delta(),   # everything up to READY: each request row's compiles and cache counts are serving's own
            atomic_cache=dict(atomic_compilation_cache.STATUS))   # this process's whole-entry cache writes (the workers': prepare_workers.atomic_cache)
        def announce():log(ready);recorder.record(dict(ready,kind='ready'))
        asyncio.run(server.serve(host,port,on_ready=announce))
    finally:
        try:
            if pool is not None:pool.close()
        finally:
            if recorder is not None:recorder.close()


# Command line ---------------------------------------------------------------------------------------------------------------------
def buckets_arg(text):
    try:values=tuple(sorted({int(x)for x in text.split(',')}))
    except ValueError:values=()
    if not values or values[0]<=0:raise argparse.ArgumentTypeError('comma-separated positive integers required')
    return values


def widths_arg(text):
    try:values=tuple(int(x)for x in text.split(','))
    except ValueError:values=()
    if len(values)!=live.DEEP-1 or any(not 1<=v<=live.WIDTH for v in values):
        raise argparse.ArgumentTypeError(f'{live.DEEP-1} comma-separated top-k widths in 1..{live.WIDTH} (plies 2..{live.DEEP}) required')
    return values


def depths_arg(text):
    try:values=tuple(sorted({int(x)for x in text.split(',')}))
    except ValueError:values=()
    if not values or any(v not in live.DEPTHS for v in values)or live.DEPTH not in values:
        raise argparse.ArgumentTypeError(f'comma-separated search depths from {live.DEPTHS} holding {live.DEPTH} required')
    return values


def classes_arg(text):
    values=tuple(x for x in text.split(',')if x)
    if any(x not in live.CLASSES for x in values):raise argparse.ArgumentTypeError(f'comma-separated root classes from {", ".join(live.CLASSES)} required')
    return values


def parser():
    p=argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in('showdown-root','node-binary','metadata','expected-metadata-sha256','vocabulary','expected-vocabulary-sha256'):p.add_argument('--'+name,required=True)
    evaluators.add_arguments(p);evaluators.add_v2_arguments(p)
    p.add_argument('--rung',choices=tuple(live.RUNGS),default='DN2W8',help='DN2W8 (W=8) or DN2W16 (W=16); DN2W32 / DN2W64 for offline replays')
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,required=True)
    p.add_argument('--buckets',type=buckets_arg,default=(1,2,4),help='capacity buckets, in roots per price call (default 1,2,4)')
    p.add_argument('--max-requests',type=int,help='requests per batch (default the largest bucket; set from gap 4B)')
    p.add_argument('--batch-wait-seconds',type=float,default=.005);p.add_argument('--queue-limit',type=int,default=256)
    p.add_argument('--min-price-seconds',type=float,default=1.,help='refuse expired_in_queue when the queue wait leaves less of the budget')
    p.add_argument('--session-cap',type=int,default=256,help='constructor sessions kept, by least-recent battle')
    p.add_argument('--refuse-classes',type=classes_arg,default=(),help='root classes refused before pricing (class_refused), comma-separated from '
        +', '.join(live.CLASSES)+' (default none)')
    p.add_argument('--seed',type=int,default=20261103,help='constructor world seed (Codex\'s default)')
    p.add_argument('--recipe-seed',type=int,default=20261103,help='the pricer\'s lane-order recipe seed')
    p.add_argument('--saved-root-admission',action='store_true',help='Codex\'s stateless mode: every prefix folded from scratch, no sessions')
    p.add_argument('--incremental-roots',action='store_true',help='keep each session\'s public-root fold (RootSession) and fold only the new '
        'lines; classify reuses the root prepare captured. The same roots as capture_root from scratch, at the cost of the new lines '
        '(needs sessions: not with --saved-root-admission); the header records incremental_roots')
    p.add_argument('--eager-peer-fold',action='store_true',help='advance each battle\'s peer wire fold on every root (with the redaction '
        'on), so the first private reveal folds only the new lines instead of the whole battle (constructor_worlds.advance_peer_fold): the '
        'same fold and beliefs, without the 1-2 s first-reveal spike; the header records eager_peer_fold')
    p.add_argument('--search-tables',default='pinned',help='search-side set-table pin (pokezero.search_tables): the tables and '
        'generator the hidden worlds are drawn from. pinned (default) is the model\'s own; another pin needs --search-tables-root and '
        'changes the hidden worlds only (the root encoder stays on pinned), and serves law 3 only (see check_search_tables_arguments)')
    p.add_argument('--search-tables-root',default=None,help='the verified built Showdown checkout of a non-default --search-tables pin')
    p.add_argument('--set-source',default=None,help='the home set source (pokezero.set_source) the served --v2-archive declares; '
        'optional, but when given it must equal the archive\'s declaration (the home is always read from the archive)')
    p.add_argument('--set-source-root',default=None,help='the built checkout of the archive\'s declared set source (required '
        'with a declared archive; never the mechanics checkout by inference)')
    from gpu_engine.public_opponent_levels import WARNING as public_level_warning
    p.add_argument('--experimental-public-level-worlds',action='store_true',help='Off by default. '+public_level_warning)
    p.add_argument('--world-prior',choices=('model','legacy','law3','law3-uncapped','joint','archived'),default='model',help='the belief the opponent\'s '
        'hidden team is drawn from (phase_d_protocol_world.WORLD_PRIORS); worlds only, the encoding is unchanged. model (default): the '
        'archive\'s declared law, law 3 with the generator\'s backline under its team rules; legacy: the stage-1 uniform draw (law-off '
        'archives); law3: law 3 for any archive; law3-uncapped: law3 with the earlier backline blind to the team rules (reproduces '
        'law3 runs before them); joint: the stage-2 joint team posterior; archived: the sampler before this flag, exactly. The header '
        'records world_prior')
    p.add_argument('--allow-oracle',action='store_true',help='accept oracle requests (a request\'s optional `oracle` field, '
        'gpu_engine.phase_d_oracle: the search-ceiling harness\'s true-team, point-mass and distribution modes). Off (the default): '
        'such a request is refused bad_request ORACLE_NOT_SERVED. The header records allow_oracle')
    p.add_argument('--ability-guard',action='store_true',help='the effect guard also guards lanes whose outcome depends on an ability the '
        'engine does not model (Wonder Guard, Blaze/Torrent/Overgrow/Swarm, Poison Point/Flame Body/Effect Spore: '
        'pokezero.depthn_effect_guard.ability_evaluate under its ABILITY_ARMS and PINCH_ROOT); the header records ability_guard')
    p.add_argument('--redact-private-reveals',action='store_true',help='clear the owner\'s abilities revealed only on Showdown\'s side-private '
        'Gen 3 Pressure line from the peer\'s view of the owner side (constructor_worlds.redact_private_reveals; off by default)')
    p.add_argument('--peer-view-b',action='store_true',help='view b in the peer\'s view (constructor_worlds\' Peer view b; off by default): it '
        'implies --redact-private-reveals and projects the root\'s two peer damage cells to Showdown\'s public percent; the run header '
        'records peer_view_b (and redact_private_reveals true), each built response its peer_view_b record')
    p.add_argument('--prepare-workers',type=int,default=0,help='batched serving: prepare in this many worker processes and serve through '
        'gpu_engine.depthn_batching (default 0: off, the serial path)')
    p.add_argument('--prepare-cpus',help='the workers\' CPUs: a CPU list (e.g. 8-15) split evenly across the workers in order (default: '
        'this process\'s own CPUs, shared)')
    p.add_argument('--prepare-timeout-seconds',type=float,default=30.,help='a prepare running longer kills its worker (server_error)')
    p.add_argument('--batch-window-seconds',type=float,default=.05,help='batched serving: the longest a ready root waits for others while the '
        'device is idle')
    p.add_argument('--flush-guard-seconds',type=float,default=.15,help='batched serving: the deadline rule\'s margin (gpu_engine.depthn_batching)')
    p.add_argument('--local-battles',type=int,default=8,help='batched serving: at most this many live battles prepared in this process (a new '
        'battle arriving with nothing else in flight while the server runs about one decision at a time; gpu_engine.depthn_batching), so '
        'batch 1 pays nothing for batching; 0: every battle in a worker')
    p.add_argument('--split-worlds',type=int,default=0,help='MEASUREMENT ONLY (gpu_engine.world_split; never in production before worlds\' '
        'world-range seam): a lone in-process decision of W >= --split-min-worlds builds its worlds across up to this many idle workers '
        '(default 0: off)')
    p.add_argument('--split-min-worlds',type=int,default=32,help='the smallest W --split-worlds splits (default 32)')
    p.add_argument('--reply-forward',choices=('reduce','device','root'),default='reduce',help='batched serving: the reply prior\'s forward per root '
        'on the reduce thread (default; as the serial search), per root dispatched by the device thread right after the price and fetched '
        'by reduce (root, --reply-views jit only: the same program on the same inputs, bitwise the default), or once per batch on the '
        'device thread (device). device is NOT bitwise the per-root '
        'forward: the batch\'s forward has another batch shape, and the backend may pick another matmul (CPU: 0 of 194 roots equal, max '
        '|logit difference| 0.052); never on a served config until shown batch-invariant on its GPU')
    p.add_argument('--block-lanes',type=int,default=2187);p.add_argument('--blocks-per-call',type=int,default=16)
    p.add_argument('--leaf-layout',choices=('blocks','wide'),default='blocks',help='the DepthN leaf program (device_depthn_pricer.LEAF_LAYOUTS): '
        'blocks (default, the programs as before) or wide (one iteration of --blocks-per-call forward chunks of the blocks\' B*K rows per call, '
        'only enumerated lanes packed). Placement and digest are the blocks layout\'s by construction, and so are leaf status and error '
        'except the forward-usability code (error 4); that code and the leaf values match only while the forward is row-position invariant: '
        'gated on GPU under the pinned stack, not on CPU, so a run serving wide passes scripts/depthn_wide_leaf_frame_gate.py at bind time. '
        'The pricer identity records the layout when not blocks')
    p.add_argument('--wide-nodes',type=int,help='node slots per wide leaf call (default its lanes // 16; only with --leaf-layout wide)')
    p.add_argument('--warmup-requests',required=True,help='JSONL of saved Showdown requests, one object per line with the eight address keys of '
        'Codex\'s ladder request (battle_id, owner, stream_id, decision_index, generation, prefix_sha256, lines, own_request_line)')
    p.add_argument('--prepare-warm-in',help='JSONL of saved requests (the eight address keys, as --warmup-requests) that prepare runs once '
        'each, in order, during warmup (DepthNLiveSearch.warmup\'s warm_in): their first-use CPU compiles happen before READY instead of on '
        'live roots. With --prepare-workers, every worker also runs them before it is ready (after the warmup requests). With '
        '--prepare-warm-in-sha256')
    p.add_argument('--prepare-warm-in-sha256',help='sha256 of --prepare-warm-in\'s bytes: the same list on every startup (the server refuses '
        'another)')
    p.add_argument('--telemetry',help='server-side JSONL, appended, fsynced per batch')
    p.add_argument('--server-id',help='this process\'s name in READY and every response (default HOSTNAME:PORT)')
    p.add_argument('--tree-commit',help='the code commit served (default: this checkout\'s HEAD, +dirty when tracked files differ)')
    p.add_argument('--compilation-cache',help='absolute directory for JAX\'s persistent compilation cache')
    p.add_argument('--aot-cache',help='trusted directory for serialized DepthN executables (opt-in, matching misses use normal compilation)')
    p.add_argument('--warm-only',action='store_true',help='exit on an AOT miss or backend compile; requires both caches and no prepare workers')
    p.add_argument('--reply-archive',help='br_fp: a reply model (a champion_evaluator .npz export, e.g. pi_FP-red2) whose logits on each '
        'world\'s peer view replace root_peer_logits before averaging; default off (the champion\'s own averaging)')
    p.add_argument('--reply-archive-sha256',help='sha256 of --reply-archive\'s bytes (required with it)')
    p.add_argument('--root-operator',choices=live.ROOT_OPERATORS,default=live.ROOT_OPERATOR,help='the live root operator: '
        'ARGMAX_MEAN_COMPLETED_Q (default: averaging plays, or br_fp under --reply-archive) or NOISE_GATED_K2 (that choice only past '
        'a 2-standard-error per-world gap over the root logits\' argmax; screen-r4a variant B with --reply-archive)')
    p.add_argument('--reply-checkpoint-sha256',help='the reply export\'s checkpoint sha256 (required with --reply-archive)')
    p.add_argument('--reply-below-root',action='store_true',help='with --reply-archive: the reply model also prices every ply below the root '
        '(the turn-1 children\'s opponent prior, and deeper plies\' opponent priors), as the pricer\'s second bank entry; the root prior stays '
        'br_fp\'s substitution. Default off: the champion prices every ply below the root, as before')
    p.add_argument('--reply-views',choices=('eager','jit','check'),default='eager',help='how --reply-archive builds the peer inputs: eager '
        '(default; bit-exact with the RR re-pricer), jit (one vmapped program per root), or check (eager plays; jit reported beside)')
    p.add_argument('--search-depths',type=depths_arg,default=(live.DEPTH,),help='per-request modes: the search depths this server serves, '
        'comma-separated from 1 (turn 1 alone, the depth-2 call\'s own P1 program), 2 (default: 2 alone, no modes) and 3 (DN3: its own '
        'pricers over the depth-2 program table, top-k per --deep-widths)')
    p.add_argument('--default-search-depth',type=int,help='the depth of a request that names none (default 2)')
    p.add_argument('--deep-widths',type=widths_arg,help=f'with --search-depths holding {live.DEEP}: the depth-{live.DEEP} pricers\' top-k '
        f'widths per ply 2..{live.DEEP}, comma-separated (default {",".join(map(str,live.DEEP_WIDTHS))})')
    p.add_argument('--reply-scope',choices=live.REPLY_SCOPES,help='which opponent decisions the reply model prices: tree (default; every '
        'opponent decision of the tree, one opponent model throughout) or root (the root prior only, the evaluator below it: the rule '
        'before this flag, exactly). With --reply-below-root the scope is root (its bank prices below the root)')
    p.add_argument('--tree-chunk',type=int,help='reply scope tree: node rows per below-root reply call (default depthn_reply_prior.TREE_CHUNK)')
    p.add_argument('--reply-model',nargs=4,action='append',metavar=('NAME','ARCHIVE','ARCHIVE_SHA256','CHECKPOINT_SHA256'),
        help='per-request modes: a reply archive this server hosts under NAME (a champion_evaluator .npz export, as --reply-archive, '
        'served br_fp at the root), repeatable; the reply model O (the evaluator\'s own policy on each world\'s peer view) is always '
        'served. Exclusive with --reply-archive')
    p.add_argument('--default-reply-model',help='the reply model of a request that names none (a --reply-model NAME or O; default O)')
    p.add_argument('--matmul-precision',choices=('highest','high','default'),default='highest',
        help='the pinned JAX default matmul precision (default highest, the gates\' certified precision); the server refuses to start '
        'unless JAX_DEFAULT_MATMUL_PRECISION and JAX\'s own setting both name it')
    return p


def check_reply_arguments(p,args):
    """--reply-archive and its two sha256 flags go together, as 64-hex sha256s (the server's and the re-pricer's options)."""
    reply=[getattr(args,k,None)for k in('reply_archive','reply_archive_sha256','reply_checkpoint_sha256')]
    if any(reply)and not all(reply):p.error('--reply-archive, --reply-archive-sha256 and --reply-checkpoint-sha256 go together')
    if not any(reply)and not getattr(args,'reply_model',None)and getattr(args,'reply_views','eager')!='eager':
        p.error('--reply-views goes with --reply-archive (or --reply-model)')
    if not any(reply)and getattr(args,'reply_below_root',False):p.error('--reply-below-root goes with --reply-archive')
    if all(reply)and not all(type(x)is str and len(x)==64 and all(c in'0123456789abcdef'for c in x)for x in reply[1:]):
        p.error('--reply-archive-sha256 and --reply-checkpoint-sha256 must be 64-hex sha256s')


def reply_precision(args):
    """A reply model's forward precision: the evaluator's (--champion-precision or --v2-precision; bf16 by default)."""
    return evaluators.PRECISIONS[getattr(args,'champion_precision',None)or getattr(args,'v2_precision',None)or'bf16']


def reply_view(meta):
    """The peer view a reply archive was trained on: its export metadata's extra.view (fp_reply_train --view), 'env' when absent."""
    return ((meta or {}).get('extra') or {}).get('view') or 'env'


def check_reply_view(meta,args):
    """A reply model trained on the builder's seat view b (view 'b': Foul Play's view without the [silent]-only reveals and with
    the damage columns at public precision) is served only with --peer-view-b on, so its inputs are the view it learned; ValueError
    otherwise (the server's and the re-pricer's loading). One-way: an env-view archive is still served with --peer-view-b."""
    if reply_view(meta)=='b'and not getattr(args,'peer_view_b',False):
        raise ValueError('the reply archive was trained on peer view b: serve it with --peer-view-b')


def check_mode_arguments(p,args):
    """Per-request modes (--search-depths, --reply-model, their defaults): hosted reply names unique, [A-Za-z0-9_-], never O, their
    sha256s 64-hex; exclusive with --reply-archive and --reply-below-root; the defaults served; serial prepare only. Sets
    args.default_search_depth (2) and args.default_reply_model (O) when modes are on."""
    hosted=getattr(args,'reply_model',None)or[];depths=getattr(args,'search_depths',(live.DEPTH,))
    on=bool(hosted)or depths!=(live.DEPTH,)or getattr(args,'default_search_depth',None)is not None or getattr(args,'default_reply_model',None)is not None
    if getattr(args,'deep_widths',None)is not None and live.DEEP not in depths:p.error(f'--deep-widths goes with --search-depths holding {live.DEEP}')
    if not on:return args
    if getattr(args,'reply_archive',None):p.error('--reply-model / --search-depths (per-request modes) and --reply-archive are exclusive: host it with --reply-model')
    if getattr(args,'reply_below_root',False):p.error('--reply-below-root serves one reply model: not with per-request modes')
    if getattr(args,'prepare_workers',0):p.error('per-request modes are served by the serial search only: not with --prepare-workers')
    names=[h[0]for h in hosted]
    if len(set(names))!=len(names)or any(not n or len(n)>32 or not all(c.isalnum()or c in'_-'for c in n)or n==live.OWN_REPLY for n in names):
        p.error(f'--reply-model names: unique, 1-32 characters [A-Za-z0-9_-], never {live.OWN_REPLY!r} (the evaluator\'s own)')
    if not all(evaluators._hex64(h[i])for h in hosted for i in(2,3)):p.error('--reply-model ARCHIVE_SHA256 and CHECKPOINT_SHA256 must be 64-hex sha256s')
    if args.default_search_depth is None:args.default_search_depth=live.DEPTH
    if args.default_search_depth not in depths:p.error(f'--default-search-depth must be one of --search-depths {list(depths)}')
    if args.default_reply_model is None:args.default_reply_model=live.OWN_REPLY
    if args.default_reply_model not in[live.OWN_REPLY,*names]:p.error(f'--default-reply-model must be {live.OWN_REPLY} or a --reply-model NAME')
    return args


def check_scope_arguments(p,args,*,default=None):
    """--reply-scope and --tree-chunk: the scope defaults to `default` (None: live.DEFAULT_REPLY_SCOPE, tree, for a new server
    configuration), or root with --reply-below-root (whose bank already prices below the root; tree is refused with it). Replay
    and bench tools pass default='root', the rule before --reply-scope, so their old runs reproduce. Sets args.reply_scope."""
    below=bool(getattr(args,'reply_below_root',False));scope=getattr(args,'reply_scope',None)
    if below and scope=='tree':p.error('--reply-below-root is the actor-bank route of the tree rule: its scope is root, not --reply-scope tree')
    args.reply_scope=scope or('root'if below else default or live.DEFAULT_REPLY_SCOPE)
    chunk=getattr(args,'tree_chunk',None)
    if chunk is not None and chunk<=0:p.error('--tree-chunk must be a positive number of node rows')
    return args


def reply_scope_of(args):
    """The reply scope build serves and the header records: args.reply_scope as check_scope_arguments set it, or root when the
    caller never set it (the rule before --reply-scope). A missing scope never means tree."""
    return getattr(args,'reply_scope',None)or'root'


def serves_reply(args):
    """Whether a reply model prices the root of some request (--reply-archive, or a hosted --reply-model)."""
    return bool(getattr(args,'reply_archive',None)or getattr(args,'reply_model',None))


def tree_static(args):
    """The AOT static key's reply-scope term: ('reply_scope', 'tree', chunk) when a reply model is served under tree, else
    nothing (root, or no reply model: the keys before the flag)."""
    if getattr(args,'reply_scope','root')!='tree'or not serves_reply(args):return()
    from gpu_engine.depthn_reply_prior import TREE_CHUNK
    return(('reply_scope','tree',getattr(args,'tree_chunk',None)or TREE_CHUNK),)


def modes_on(args):
    """Whether the server serves per-request modes (check_mode_arguments set their defaults)."""
    return getattr(args,'default_reply_model',None)is not None


def archive_home(path):
    """The set source a V2 actor archive's metadata declares (None: the default), read with numpy before anything heavy loads
    and only to choose the constructor's home: v5_model.load later binds the archive's digest and refuses any set source that
    is not the server's (champion_evaluator.load_v2's expected_set_source)."""
    import numpy as np
    from pokezero.set_source import read_declaration
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata_json'].tobytes())
    if type(metadata) is not dict:raise ValueError('a V2 archive metadata object required')
    return read_declaration(metadata,context='v5 archive')[0]


def archive_mechanics(path):
    """The mechanics revision a V2 actor archive's metadata declares (None: the champion's), read like archive_home (numpy
    only, before anything heavy loads; the same read as gpu_engine.v5_live_protocol.archive_mechanics_revision, which
    imports JAX) and only to choose the constructor's contract: the archive's loader later binds the digest and refuses any
    other revision (champion_evaluator.load_v2's expected_mechanics_revision)."""
    import numpy as np
    from pokezero.mechanics_revision import read_declaration
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(archive['metadata_json'].tobytes())
    if type(metadata) is not dict:raise ValueError('a V2 archive metadata object required')
    return read_declaration(metadata,context='v5 archive')


def check_set_source_arguments(p,args):
    """--set-source and --set-source-root go with --v2-archive (the champion archive is built on the default set source);
    --set-source, when given, names a declarable set source. The archive itself is read by resolve_set_source."""
    given=getattr(args,'set_source',None);root=getattr(args,'set_source_root',None)
    if not getattr(args,'v2_archive',None):
        if given is not None or root is not None:
            p.error('--set-source and --set-source-root go with --v2-archive (the champion archive is built on the default set source)')
        return
    if given is not None:
        from pokezero import set_source as declared
        try:declared.check(given,context='--set-source')
        except ValueError as error:p.error(str(error))


def resolve_set_source(args):
    """The home set source: the --v2-archive's declaration (archive_home), read before the constructor is built (main, before
    the prepare workers start and before build). Sets args.set_source to it (None: the default) and returns it. --set-source,
    when given, must equal it (refused naming both); a declared archive needs --set-source-root and an undeclared one refuses
    it; a declared home refuses an inherited compilation cache and naming itself as --search-tables. The archive's declared
    mechanics revision (archive_mechanics) is set as args.mechanics_revision (None: the champion's); the default set source
    on a declared revision is refused by name. ValueError otherwise."""
    if not getattr(args,'v2_archive',None):return None
    from pokezero import set_source as declared, mechanics_revision as declared_mechanics
    given=getattr(args,'set_source',None);root=getattr(args,'set_source_root',None)
    home=archive_home(args.v2_archive)
    mechanics=archive_mechanics(args.v2_archive)
    declared_mechanics.require_supported(home,mechanics,context='--v2-archive')
    if given is not None:declared.require_equal(home,given,context='--v2-archive')
    if home is None and root is not None:
        raise ValueError('--set-source-root needs a --v2-archive that declares a set source')
    if home is not None and root is None:
        raise ValueError(f"--v2-archive declares set source '{home}': --set-source-root (its built checkout) is required")
    if home is not None and inherited_compilation_cache(args):
        raise ValueError(f"set source '{home}': a persistent compilation cache configured only through the environment would be "
                         'shared with the default set source; pass --compilation-cache (a home-specific subdirectory is used) or unset it')
    if home is not None and getattr(args,'search_tables','pinned')==home:
        raise ValueError(f"--search-tables {home} is the home set source's own: omit it (the worlds are the home's own source)")
    args.set_source=home
    args.mechanics_revision=mechanics
    return home


def check_search_tables_arguments(p,args):
    """A non-default search-table pin needs its own checkout, and a checkout needs a non-default pin. The pin serves law 3 only
    (a law-3 archive, the model, law3 or law3-uncapped world prior), without joint generation, oracle requests or public-level
    worlds; everything else refuses the start before any worker launches. Under a declared home set source (args.set_source)
    the worlds default to the home's own source; naming the home itself is refused."""
    name=getattr(args,'search_tables','pinned');root=getattr(args,'search_tables_root',None)
    home=getattr(args,'set_source',None)
    if home is not None and name==home:
        p.error(f"--search-tables {name} is the home set source's own: omit it (the worlds are the home's own source)")
    if name=='pinned':
        if root is not None:p.error('--search-tables-root needs a non-default --search-tables pin')
        return
    from pokezero import search_tables
    try:search_tables.search_table_pin(name)
    except ValueError as error:p.error(str(error))
    if root is None:p.error(f'--search-tables {name} needs --search-tables-root')
    if (getattr(args,'set_posterior_law',None)!=3 or getattr(args,'world_prior','model') not in ('model','law3','law3-uncapped')
            or getattr(args,'allow_oracle',False) or getattr(args,'experimental_public_level_worlds',False)):
        p.error(f'--search-tables {name} serves law 3 only: --set-posterior-law 3 and the model, law3 or law3-uncapped world prior, '
                'without --allow-oracle or --experimental-public-level-worlds')
    if inherited_compilation_cache(args):
        p.error(f'--search-tables {name}: a persistent compilation cache configured only through the environment would be shared '
                'with the default pin; pass --compilation-cache (a pin-specific subdirectory is used) or unset it')


def inherited_compilation_cache(args,config=None):
    """A persistent JAX compilation directory the process would inherit without --compilation-cache (the environment, or an
    already configured JAX), else None."""
    if getattr(args,'compilation_cache',None):return None
    import os
    inherited=os.environ.get('JAX_COMPILATION_CACHE_DIR')
    if config is not None:inherited=inherited or getattr(config,'jax_compilation_cache_dir',None)
    return inherited or None


def options(argv=None):
    p=parser();args=p.parse_args(argv);evaluators.check_arguments(p,args);evaluators.check_v2_arguments(p,args);check_precision_environment(p,args)
    # V2 self_moves: the server encodes what it serves (--self-moves, a V2 archive's declaration; the champion's contract: off); an
    # OBS_SELF_MOVES override is for measurement tools and refuses a serving start.
    from pokezero.observation import require_declared_self_moves
    try:require_declared_self_moves(bool(getattr(args,'self_moves',False)),context='depthn live server')
    except ValueError as error:p.error(str(error))
    if not args.champion_archive and not getattr(args,'v2_archive',None):
        p.error('--champion-archive (or --v2-archive) with its sha256 flags is required: the evaluator prices every root and leaf')
    check_reply_arguments(p,args);check_mode_arguments(p,args);check_scope_arguments(p,args);check_set_source_arguments(p,args)
    check_search_tables_arguments(p,args)
    if args.v2_search_calc13:
        if args.leaf_layout != 'wide' or max(args.search_depths) > 2:
            p.error('--v2-search-calc13 requires --leaf-layout wide and search depths at most 2 (try --search-depths 2)')
        default_depth = live.DEPTH if args.default_search_depth is None else args.default_search_depth
        if default_depth != 2:
            p.error('--v2-search-calc13 requires --default-search-depth 2 for bucket warmup')
        # Hosted reply models (--reply-model) were checked response-identical with the stock leaf route; the single
        # --reply-archive route (and its --reply-below-root bank) has no such evidence and stays refused.
        if args.reply_archive:
            p.error('--v2-search-calc13 serves reply O or a hosted --reply-model, not --reply-archive')
    if getattr(args,'eager_peer_fold',False)and not(args.redact_private_reveals or args.peer_view_b):
        p.error('--eager-peer-fold folds the peer wire for the redaction: it needs --redact-private-reveals or --peer-view-b')
    if args.warm_only and (not args.aot_cache or not args.compilation_cache or args.prepare_workers):
        p.error('--warm-only requires --aot-cache, --compilation-cache and --prepare-workers 0')
    if args.prepare_workers<0:p.error('--prepare-workers must be >= 0')
    if args.prepare_workers==0 and(args.prepare_cpus or args.reply_forward!='reduce'):p.error('--prepare-cpus and --reply-forward go with --prepare-workers')
    if args.local_battles<0:p.error('--local-battles must be >= 0')
    if args.split_worlds<0 or args.split_worlds and(not args.prepare_workers or not args.local_battles):
        p.error('--split-worlds (measurement only) goes with --prepare-workers and --local-battles')
    if bool(getattr(args,'prepare_warm_in',None))!=bool(getattr(args,'prepare_warm_in_sha256',None)):
        p.error('--prepare-warm-in and --prepare-warm-in-sha256 go together')
    if args.wide_nodes is not None and(args.leaf_layout!='wide'or args.wide_nodes<=0):
        p.error('--wide-nodes is a positive node capacity of --leaf-layout wide')
    if args.prepare_cpus:
        try:prepare_cpu_sets(args.prepare_cpus,args.prepare_workers)
        except ValueError as error:p.error(f'--prepare-cpus: {error}')
    for name in('prepare_timeout_seconds','batch_window_seconds','flush_guard_seconds'):
        value=getattr(args,name)
        if not(value==value and 0<=value<float('inf'))or name=='prepare_timeout_seconds'and value<=0:p.error(f'--{name.replace("_","-")} must be finite and >= 0 (> 0 for the timeout)')
    if args.max_requests is None:args.max_requests=args.buckets[-1]
    if not 1<=args.max_requests<=args.buckets[-1]:p.error('--max-requests must be in 1..the largest bucket')
    try:   # Codex's own queue/batch checks (phase_d_search_server.Server._initialize), before anything loads or compiles
        Server(SimpleNamespace(process_many=list),max_requests=args.max_requests,batch_wait_seconds=args.batch_wait_seconds,
            queue_limit=args.queue_limit).executor.shutdown()
    except ValueError as error:p.error(f'--max-requests/--batch-wait-seconds/--queue-limit: {error}')
    return args


def read_requests(path):
    """The saved requests of a JSONL file: one JSON object per non-empty line, at least one."""
    with open(path,encoding='utf-8')as f:return parse_requests(f.read(),path)


def parse_requests(text,name):
    """Saved requests from JSONL text: one JSON object per non-empty line, at least one (ValueError naming `name` otherwise)."""
    # split on '\n' only (as line-by-line file reading did): str.splitlines() also splits on U+2028/U+2029/U+0085,
    # which a JSON string may hold unescaped (ensure_ascii=False)
    rows=[json.loads(line)for line in text.split('\n')if line.strip()]
    if not rows or not all(isinstance(r,dict)for r in rows):raise ValueError(f'{name}: one JSON object per line, at least one, required')
    return rows


def read_warm_in(args):
    """--prepare-warm-in's saved requests, its bytes held to --prepare-warm-in-sha256 (ValueError otherwise); () without it. The
    requests are parsed from the very bytes the sha256 checked (the file is read once), as phase_d_protocol_constructor.read_bound."""
    if not getattr(args,'prepare_warm_in',None):return()
    import hashlib
    blob=Path(args.prepare_warm_in).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=args.prepare_warm_in_sha256:raise ValueError('--prepare-warm-in differs from --prepare-warm-in-sha256')
    return tuple(parse_requests(blob.decode('utf-8'),args.prepare_warm_in))


def tree_commit():
    root=str(Path(__file__).resolve().parents[1])
    head=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',root,'status','--porcelain','--untracked-files=no'],text=True).strip()
    return head+('+dirty'if dirty else'')


def aot_source(args):
    """Use the checkout's actual commit, or the identity of an extracted source archive."""
    root=Path(__file__).resolve().parents[1]
    if (root/'.git').exists():
        source=tree_commit()
    else:
        source=os.environ.get('V2_SOURCE_COMMIT') or args.tree_commit
    if not source or not re.fullmatch(r'[a-f0-9]{40}',source) or args.tree_commit not in (None,source):
        raise ValueError('--aot-cache requires a clean checkout or an extracted source archive with its exact commit')
    return source


def build(args):
    """The DepthNLiveSearch the arguments name, on the one visible GPU (module docstring)."""
    import jax
    if getattr(args,'warm_only',False):
        from gpu_engine.warm_only import install
        install()
    aot_head=aot_source(args) if getattr(args,'aot_cache',None) else None
    jax.config.update('jax_enable_x64',False)   # pinned off, as phase_d_ladder_server
    if matmul_precision()!=args.matmul_precision:   # the hard pin, again once JAX is imported, before anything loads or warms up
        raise ValueError(f'JAX default matmul precision {matmul_precision()!r} differs from the pinned {args.matmul_precision!r}')
    if not atomic_compilation_cache.install()and args.compilation_cache:   # whole entries only, for every process sharing the cache
        raise ValueError(f'--compilation-cache needs whole-entry cache writes: {atomic_compilation_cache.STATUS["reason"]}')
    if getattr(args,'search_tables','pinned')!='pinned' and inherited_compilation_cache(args,jax.config):
        raise ValueError('a non-default --search-tables pin refuses an inherited persistent compilation cache; pass --compilation-cache')
    if getattr(args,'set_source',None) is not None and inherited_compilation_cache(args,jax.config):
        raise ValueError('a declared home set source refuses an inherited persistent compilation cache; pass --compilation-cache')
    if args.compilation_cache:
        from pokezero.owning_worker_runtime import configure_compilation_cache
        configure_compilation_cache(compilation_cache_dir(args))
    if len(jax.devices())!=1 or jax.devices()[0].platform!='gpu':raise ValueError('ONE visible GPU required')
    from pokezero import v5_gumbel
    from gpu_engine import constructor_worlds as cw
    constructor=build_constructor(args);catalog,source,metadata=constructor.catalog,constructor.source,constructor.metadata
    # --v2-archive: a committed V2 actor archive (v5_model, its law and calculator declarations checked against what this server
    # serves: --set-posterior-law, --v5-calc-k1) prices roots and leaves instead of the champion.
    evaluator=evaluators.load_v2_from_arguments(args,catalog)or evaluators.load_from_arguments(args);W=live.RUNGS[args.rung]
    from gpu_engine.private_self_moves import refuse_search_serving   # V2 self_moves: fail closed but for a served V2 archive
    if getattr(evaluator,'kind',None)!='v2-archive':refuse_search_serving(catalog=catalog,meta=getattr(evaluator,'meta',None),context='depthn live server')
    else:evaluators.check_v2_self_moves(evaluator,catalog,bool(getattr(args,'self_moves',False)))   # archive, flag and catalog agree
    executor=cw.live_executor(metadata,catalog)   # the constructor's own engine metadata and catalog (the depth-N gate's CONSTRUCTOR_ROOTS uses the same)
    binding=cw.binding(source,metadata,catalog)
    reply_model=None;below_root=bool(getattr(args,'reply_below_root',False))
    if getattr(args,'reply_archive',None):   # br_fp: the reply model at the champion's precision, on the same executor's views
        reply_model=evaluators.load(args.reply_archive,expected_archive_sha256=args.reply_archive_sha256,
            expected_checkpoint_sha256=args.reply_checkpoint_sha256,precision=reply_precision(args))
        check_reply_view(getattr(reply_model,'meta',None),args)
        refuse_search_serving(meta=getattr(reply_model,'meta',None),context='depthn live server reply model')
        if below_root and (reply_model.config!=evaluator.config or reply_model.precision!=evaluator.precision):
            raise ValueError('--reply-below-root requires matching champion and reply evaluator configurations and precision')
    hosted={}
    for name,path,archive_sha256,checkpoint_sha256 in(getattr(args,'reply_model',None)or[]):   # per-request modes: each hosted reply archive
        model=evaluators.load(path,expected_archive_sha256=archive_sha256,expected_checkpoint_sha256=checkpoint_sha256,precision=reply_precision(args))
        check_reply_view(getattr(model,'meta',None),args)
        refuse_search_serving(meta=getattr(model,'meta',None),context=f'depthn live server reply model {name}')
        hosted[name]=(model,dict(archive_sha256=archive_sha256,checkpoint_sha256=checkpoint_sha256,view=reply_view(getattr(model,'meta',None))))
    cache=None
    if aot_head is not None:
        from gpu_engine.depthn_aot import ExecutableCache
        static=(astuple(binding),evaluators.identity(evaluator),W,live.DEPTH,live.WIDTH,
            args.reply_archive_sha256,args.reply_checkpoint_sha256,args.reply_views,
            args.leaf_layout,args.wide_nodes,args.block_lanes,args.blocks_per_call,
            args.peer_view_b,args.ability_guard,args.redact_private_reveals,args.eager_peer_fold)+(('reply_below_root',)if below_root else())+(
            (('modes',tuple(getattr(args,'search_depths',())),tuple(sorted((n,i['archive_sha256'],i['checkpoint_sha256'])for n,(_,i)in hosted.items()))),)
            if modes_on(args)else())+tree_static(args)+(
            (('deep_widths',tuple(getattr(args,'deep_widths',None)or live.DEEP_WIDTHS)),)if live.DEEP in tuple(getattr(args,'search_depths',()))else())
        cache=ExecutableCache(args.aot_cache,source=aot_head,static=static,device=jax.devices()[0],warm_only=getattr(args,'warm_only',False))
    cache_option={} if cache is None else dict(program_cache=cache)
    params=(evaluator.params,)+((reply_model.params,)if below_root else())   # --reply-below-root: the reply model is bank entry 1
    from gpu_engine import depthn_guard_inputs as guard_inputs
    pricers=live.make_pricers(executor,evaluator,params,worlds=W,buckets=args.buckets,block_lanes=args.block_lanes,blocks_per_call=args.blocks_per_call,
        labels=guard_inputs.ability_labels if getattr(args,'ability_guard',False)else guard_inputs.child_labels,
        leaf_layout=getattr(args,'leaf_layout','blocks'),wide_nodes=getattr(args,'wide_nodes',None),**cache_option)
    deep={}
    if live.DEEP in tuple(getattr(args,'search_depths',())):   # depth 3: its own pricers, the depth-2 pricers' program table
        table=next(iter(pricers.values())).programs if isinstance(pricers,dict)and pricers else None
        deep=dict(deep_pricers=live.make_pricers(executor,evaluator,params,worlds=W,buckets=args.buckets,block_lanes=args.block_lanes,
            blocks_per_call=args.blocks_per_call,labels=guard_inputs.ability_labels if getattr(args,'ability_guard',False)else guard_inputs.child_labels,
            leaf_layout=getattr(args,'leaf_layout','blocks'),wide_nodes=getattr(args,'wide_nodes',None),depth=live.DEEP,
            widths=getattr(args,'deep_widths',None)or live.DEEP_WIDTHS,programs=table,**cache_option))
    scope=(dict(reply_scope=reply_scope_of(args))
        if serves_reply(args)or getattr(args,'reply_scope',None)not in(None,live.DEFAULT_REPLY_SCOPE)else{})
    if getattr(args,'tree_chunk',None)is not None:scope.update(tree_chunk=args.tree_chunk)
    reply=None
    if reply_model is not None:
        from gpu_engine.depthn_reply_prior import ReplyPrior
        model=reply_model
        reply=ReplyPrior(executor,model,mode=args.reply_views,identity=dict(archive_sha256=args.reply_archive_sha256,
            checkpoint_sha256=args.reply_checkpoint_sha256,view=reply_view(getattr(model,'meta',None))),**cache_option)
    replies={}
    for name,(model,identity)in hosted.items():
        from gpu_engine.depthn_reply_prior import ReplyPrior
        replies[name]=ReplyPrior(executor,model,mode=args.reply_views,identity=identity,**cache_option)
    modes=dict(depths=tuple(args.search_depths),default_depth=args.default_search_depth,replies=replies,default_reply=args.default_reply_model)if modes_on(args)else{}
    search=live.DepthNLiveSearch(constructor=constructor,pricers=pricers,params=params,binding=binding,**modes,
        recipe=v5_gumbel.Recipe(args.recipe_seed),tree_commit=args.tree_commit or aot_head or tree_commit(),min_price_seconds=args.min_price_seconds,
        max_requests=args.max_requests,session_cap=args.session_cap,refuse_classes=args.refuse_classes,
        redact_private_reveals=bool(getattr(args,'redact_private_reveals',False)),reply=reply,
        root_operator=getattr(args,'root_operator',live.ROOT_OPERATOR),
        **({'peer_view_b':True}if getattr(args,'peer_view_b',False)else{}),**({'ability_guard':True}if getattr(args,'ability_guard',False)else{}),
        **({'child_opponent_actor':1}if below_root else{}),**deep,**scope)   # --reply-below-root: bank entry 1 (the reply model) prices every ply below the root
    if cache is not None:
        search.program_cache=cache
    return search


def build_constructor(args):
    """The ProtocolConstructor the arguments name (Codex's pinned inputs, W from the rung, sessions keyed by the rung): build()'s,
    and every prepare worker's (worker_constructor)."""
    from gpu_engine.phase_d_protocol_constructor import ProtocolConstructor,load_inputs_separated
    catalog,source,encoder,metadata,config=load_inputs_separated(args)
    return ProtocolConstructor(catalog=catalog,source=source,metadata=metadata,owning_config=config,count=live.RUNGS[args.rung],seed=args.seed,rung=args.rung,
        **({} if encoder is source else dict(encoder_source=encoder)),
        saved_root_admission=args.saved_root_admission,incremental_roots=bool(getattr(args,'incremental_roots',False)),
        eager_peer_fold=bool(getattr(args,'eager_peer_fold',False)),allow_oracle=bool(getattr(args,'allow_oracle',False)),
        world_prior=getattr(args,'world_prior','archived'),
        experimental_public_level_worlds=getattr(args,'experimental_public_level_worlds',False),
        **({} if getattr(args,'set_source',None) is None else dict(set_source=args.set_source)),
        **({} if getattr(args,'mechanics_revision',None) is None else dict(mechanics_revision=args.mechanics_revision)))


CONSTRUCTOR_ARGUMENTS=('showdown_root','node_binary','metadata','expected_metadata_sha256','vocabulary','expected_vocabulary_sha256','rung','seed',
    'saved_root_admission','incremental_roots','eager_peer_fold','set_posterior_law','self_moves','world_prior','allow_oracle','experimental_public_level_worlds')
SEARCH_TABLE_ARGUMENTS=('search_tables','search_tables_root')   # optional constructor arguments: absent means the default pin   # the served law and self_moves (load_inputs' catalog masks)
SET_SOURCE_ARGUMENTS=('set_source','set_source_root')   # optional constructor arguments: absent means the default home
MECHANICS_ARGUMENTS=('mechanics_revision',)   # optional constructor argument: absent means the champion's mechanics revision


def worker_constructor(payload):
    """A prepare worker's constructor (gpu_engine.prepare_pool's factory): build_constructor of the server's own arguments."""
    return build_constructor(SimpleNamespace(**payload))


def prepare_cpu_sets(text,workers):
    """--prepare-cpus: a CPU list ('8-15' or '8,9,12-15') split into `workers` consecutive, near-equal sets."""
    cpus=[]
    for part in text.split(','):
        lo,_,hi=part.partition('-')
        try:lo,hi=int(lo),int(hi or lo)
        except ValueError:raise ValueError(f'{part!r} is not a CPU or a CPU range')from None
        if lo<0 or hi<lo:raise ValueError(f'{part!r} is not a CPU range')
        cpus.extend(range(lo,hi+1))
    if workers<1 or len(cpus)<workers:raise ValueError(f'{len(cpus)} CPUs for {workers} workers')
    size,extra=divmod(len(cpus),workers);out=[];at=0
    for i in range(workers):
        n=size+(i<extra);out.append(tuple(cpus[at:at+n]));at+=n
    return out


def make_pool(args):
    """The prepare-worker pool of --prepare-workers, its workers starting (None at 0): started before build() so the workers
    build their constructors while this process loads the champion; run() waits for them."""
    if not args.prepare_workers:return None
    from gpu_engine.prepare_pool import PreparePool
    payload={k:getattr(args,k)for k in CONSTRUCTOR_ARGUMENTS if k not in('world_prior','allow_oracle','experimental_public_level_worlds')+SEARCH_TABLE_ARGUMENTS}
    # A default worker payload is the one before search-table pins existed; a non-default selection travels explicitly.
    if getattr(args,'search_tables','pinned')!='pinned':   # name and checkout travel together, the checkout whatever its path
        payload.update(search_tables=args.search_tables,search_tables_root=args.search_tables_root)
    if getattr(args,'set_source',None) is not None:   # a declared home and its checkout travel together; absent for the default
        payload.update(set_source=args.set_source,set_source_root=args.set_source_root)
    if getattr(args,'mechanics_revision',None) is not None:   # a declared mechanics revision travels too; absent for the champion's
        payload.update(mechanics_revision=args.mechanics_revision)
    payload.update(world_prior=getattr(args,'world_prior','archived'),allow_oracle=bool(getattr(args,'allow_oracle',False)),
        experimental_public_level_worlds=getattr(args,'experimental_public_level_worlds',False))
    redaction={**({'redact_private_reveals':True}if args.redact_private_reveals or args.peer_view_b else{}),**({'peer_view_b':True}if args.peer_view_b else{})}
    cache={}if not args.compilation_cache else dict(jax_enable_compilation_cache=True,jax_compilation_cache_dir=str(Path(compilation_cache_dir(args)).resolve()),
        jax_persistent_cache_min_compile_time_secs=0.)   # the workers' prepare uses the server's persistent cache (written whole, as the server)
    return PreparePool('scripts.depthn_live_server:worker_constructor',payload,workers=args.prepare_workers,device='cpu',redaction=redaction,
        cpus=prepare_cpu_sets(args.prepare_cpus,args.prepare_workers)if args.prepare_cpus else None,
        timeout_seconds=args.prepare_timeout_seconds,warm_in=warm_in_requests(args),jax_config=cache).start(wait=False)


def search_tables_pin_field(args):
    """The request field naming a non-default --search-tables pin, {} for the default."""
    name=getattr(args,'search_tables','pinned')
    if name=='pinned':return {}
    from gpu_engine.search_world_source import compact_identity
    return {'search_tables':compact_identity(name)}


def compilation_cache_dir(args):
    """The persistent JAX compilation directory: --compilation-cache for the default search tables and home, unchanged; a
    home-specific subdirectory of it for a declared home set source, and within that a pin-specific subdirectory for another
    pin, so no compiled entry is shared across homes or pins. A declared mechanics revision joins the home's subdirectory
    name (absent: the name is exactly as before), so no entry is shared across mechanics revisions either."""
    if not args.compilation_cache:return None
    name=getattr(args,'search_tables','pinned');home=getattr(args,'set_source',None)
    mechanics=getattr(args,'mechanics_revision',None)
    base=args.compilation_cache
    from pokezero import mechanics_revision as declared_mechanics
    declared_mechanics.require_supported(home,mechanics,context='--compilation-cache')
    if home is not None:
        from gpu_engine.search_world_source import home_identity
        base=str(Path(base)/(f'set-source-{home}-{home_identity(home)["sha256"][:16]}'
            +('' if mechanics is None else f'-mechanics-{declared_mechanics.check(mechanics,context="--compilation-cache")}')))
    if name=='pinned':return base
    from pokezero import search_tables
    pin=search_tables.search_table_pin(name)
    return str(Path(base)/f'search-tables-{pin.name}-{pin.sha256[:16]}')


def warm_in_requests(args):
    """Every prepare worker's warm-in: two passes, every session forgotten between them (so the lists may share an address or
    go back in a battle): the warmup requests, then --prepare-warm-in's (its bytes held to the sha256), as protocol requests
    (warm-in-<j> request ids)."""
    keys=live.PROTOCOL_KEYS[2:];passes=(read_requests(args.warmup_requests),list(read_warm_in(args)));out=[];j=0
    pin=search_tables_pin_field(args)   # a non-default server's requests name its pin (search_world_source.request_problem)
    pin.update(set_source_field(args))   # and a declared home's name it (search_world_source.home_problem)
    for rows in passes:
        if rows:out.append(tuple(dict({k:r[k]for k in keys},schema=original.SCHEMA,request_id=f'warm-in-{j+i}',**pin)for i,r in enumerate(rows)));j+=len(rows)
    return tuple(out)


def world_prior_record(args,search):
    """The header's world_prior: recorded when it draws other worlds than the archived sampler for the served catalog
    (phase_d_protocol_world.draws_as_archived), so a run that draws as before keeps its header; with it, the backline a
    generator-weighted prior draws (backline capped/uncapped, the team model's sha256: phase_d_protocol_world.backline_record)."""
    from gpu_engine import phase_d_protocol_world as protocol
    prior=getattr(args,'world_prior','archived')
    catalog=getattr(getattr(search,'constructor',None),'catalog',None)
    source=getattr(getattr(search,'constructor',None),'source',None)
    return {}if protocol.draws_as_archived(prior,catalog)else dict(world_prior=prior,**protocol.backline_record(prior,catalog,source))


def set_source_field(args):
    """The request field naming a declared home set source ({name, sha256}: search_world_source.home_identity, with the
    archive's mechanics revision only when declared), {} for the default home."""
    home=getattr(args,'set_source',None);mechanics=getattr(args,'mechanics_revision',None)
    if home is None and mechanics is None:return {}
    from gpu_engine.search_world_source import home_field
    return home_field(home,mechanics)   # the default set source on a declared revision refuses by name


def set_source_record(args):
    """The header's set_source: a declared home's compact identity, the same object requests and responses carry; absent
    for the default home so a default run keeps its header byte for byte."""
    return set_source_field(args)


def search_tables_record(args):
    """The header's search_tables: the compact {name, sha256} identity of a non-default pin, the same object requests and
    responses carry; absent for the default so a default run keeps its header byte for byte."""
    name=getattr(args,'search_tables','pinned')
    if name in (None,'pinned'):return {}
    from gpu_engine.search_world_source import compact_identity
    return dict(search_tables=compact_identity(name))


def header(args,search):
    """The run's identity for READY and the telemetry: code, champion, pricer, constructor and server settings."""
    import jax
    from pokezero import depthn_effect_guard as effect_guard
    return dict(tree_commit=search.tree_commit,rung=search.rung,max_requests=search.max_requests,min_price_seconds=search.min_price_seconds,
        session_cap=search.session_cap,refuse_classes=list(search.refuse_classes),
        **({'warm_only':True}if getattr(args,'warm_only',False)else{}),
        redact_private_reveals=bool(getattr(search,'redact_private_reveals',False)),**({'peer_view_b':True}if getattr(search,'peer_view_b',False)is True else{}),
        batch_wait_seconds=args.batch_wait_seconds,queue_limit=args.queue_limit,constructor_seed=args.seed,
        recipe_seed=args.recipe_seed,saved_root_admission=args.saved_root_admission,**({'incremental_roots':True}if getattr(args,'incremental_roots',False)else{}),
        **({'eager_peer_fold':True}if getattr(args,'eager_peer_fold',False)else{}),**world_prior_record(args,search),
        **({'experimental_public_level_worlds':True}if getattr(args,'experimental_public_level_worlds',False)else{}),
        **search_tables_record(args),**set_source_record(args),
        **({'allow_oracle':True}if getattr(args,'allow_oracle',False)else{}),
        **({}if not getattr(search,'ability_guard',False)else dict(ability_guard=dict(arms={f:list(a)for f,a in effect_guard.ABILITY_ARMS.items()},
            pinch_root=effect_guard.PINCH_ROOT,families=dict(effect_guard.ABILITY_FAMILIES)))),
        metadata_sha256=args.expected_metadata_sha256,
        vocabulary_sha256=args.expected_vocabulary_sha256,champion_archive_sha256=args.champion_archive_sha256,
        champion_checkpoint_sha256=args.champion_checkpoint_sha256,champion_precision=args.champion_precision,pricer=search.pricer_identity,
        **({}if not getattr(args,'v2_archive',None)else dict(evaluator='v2-archive',v2_archive_sha256=args.v2_archive_sha256,
            v2_checkpoint_sha256=args.v2_checkpoint_sha256,v2_label_vocabulary_sha256=args.v2_label_vocabulary_sha256,v2_precision=args.v2_precision,
            set_posterior_law=getattr(args,'set_posterior_law',None),self_moves=bool(getattr(args,'self_moves',False)),
            v5_calc_k1_sha256=getattr(args,'v5_calc_k1_sha256',None),
            v2_declarations=search.forward.declarations()if callable(getattr(getattr(search,'forward',None),'declarations',None))else None)),
        **({}if getattr(search,'modes',None)is None else dict(modes=search.modes)),
        **({}if not serves_reply(args)else dict(reply_scope=reply_scope_of(args),
            **({}if reply_scope_of(args)!='tree'else dict(tree_chunk=getattr(search,'tree_chunk',None))))),
        **({}if getattr(search,'deep_widths',None)is None else dict(deep_widths=list(search.deep_widths))),
        **({}if not getattr(args,'reply_archive',None)else dict(root_operator='br_fp',reply_archive_sha256=args.reply_archive_sha256,
            reply_checkpoint_sha256=args.reply_checkpoint_sha256,reply_views=args.reply_views,reply_archive_view=reply_view(getattr(getattr(getattr(search,'reply',None),'evaluator',None),'meta',None)),
            **({'reply_below_root':True}if getattr(search,'child_opponent_actor',None)is not None else{}))),
        jax_enable_x64=bool(jax.config.jax_enable_x64),matmul_precision=matmul_precision(),matmul_precision_pin=args.matmul_precision,
        **({}if getattr(args,'root_operator',live.ROOT_OPERATOR)==live.ROOT_OPERATOR else dict(live_root_operator=args.root_operator)),
        **({}if not getattr(args,'prepare_workers',0)else dict(prepare_workers=args.prepare_workers,prepare_cpus=args.prepare_cpus,
            prepare_timeout_seconds=args.prepare_timeout_seconds,batch_window_seconds=args.batch_window_seconds,
            flush_guard_seconds=args.flush_guard_seconds,reply_forward=args.reply_forward,local_battles=args.local_battles,
            **({}if not args.split_worlds else dict(split_worlds=args.split_worlds,split_min_worlds=args.split_min_worlds)))),
        **({}if not getattr(args,'prepare_warm_in_sha256',None)else dict(prepare_warm_in_sha256=args.prepare_warm_in_sha256)))


def main(argv=None):
    args=options(argv);resolve_set_source(args)   # the home set source, from the archive, before any constructor is built
    saved=read_requests(args.warmup_requests);warm_in=read_warm_in(args);pool=make_pool(args)
    try:   # the workers start before build(): whatever fails from here (build, header, run) never orphans them (close is idempotent)
        search=build(args)
        run(search,host=args.host,port=args.port,warmup_requests=saved,max_requests=args.max_requests,batch_wait_seconds=args.batch_wait_seconds,
            queue_limit=args.queue_limit,telemetry=args.telemetry,header=header(args,search),server_id=args.server_id or f'{socket.gethostname()}:{args.port}',
            pool=pool,pipeline_options=None if pool is None else dict(window_seconds=args.batch_window_seconds,guard_seconds=args.flush_guard_seconds,
                reply_forward=args.reply_forward,local_battles=args.local_battles,split_worlds=args.split_worlds,
                split_min_worlds=args.split_min_worlds),warm_in=warm_in)
    finally:
        if pool is not None:pool.close()


if __name__=='__main__':main()
