"""Start test ranks with torch.multiprocessing and wait for them for a bounded time.

``spawn_bounded(test, function, args, nprocs, seconds, describe)`` replaces
``torch.multiprocessing.spawn(function, args=args, nprocs=nprocs, join=True)`` in a test:

- every rank starts through ``_rank_entry`` (module-level, so a spawned child can unpickle it), which registers
  ``faulthandler`` on SIGUSR1, calls ``function(rank, *args)``, exactly what ``spawn`` would have called, and then
  runs one garbage collection before the interpreter shuts down (see ``_rank_entry``);
- a rank that raises or exits nonzero is reported by torch's own ``ProcessContext.join``: ``ProcessRaisedException``
  and ``ProcessExitedException`` propagate unchanged, as with ``join=True``;
- a rank still alive at the deadline gets SIGUSR1 (its threads are dumped to the inherited stderr), then after two
  seconds is killed and reaped, and the test FAILS naming the live ranks, the bound and ``describe``. Never caught,
  never retried, never a skip.

Torch is imported only when ranks are started, so importing this module does not import Torch.
"""
import faulthandler
import gc
import os
import signal
import time

DEFAULT_SECONDS = 180


def _rank_entry(rank, function, args):
    """The one place every bounded rank starts: register the thread dump, run the caller's function, then collect.

    The collection is the cure for the hang this module bounds. A rank's gloo process group can outlive
    ``destroy_process_group()`` inside a reference cycle (the trainer runtime holds it). Left to the interpreter's
    final collection, its C++ destructor was seen waiting on a mutex for ever (native stack of a stuck rank, hosted
    runner, 21 December 2026: gc_collect_main -> pybind11 dealloc -> ProcessGroupGloo::~ProcessGroupGloo ->
    pthread_mutex_lock). Collecting here, after the function's frame is gone and while the interpreter is whole,
    destroys it at a point where its worker threads can still finish."""
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    try:
        function(rank, *args)
    finally:
        gc.collect()


def join_bounded(test, context, seconds, describe):
    """Join a torch ProcessContext for at most ``seconds``; on the deadline dump, kill and fail the test by name."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if context.join(timeout=min(5, remaining)):
            return
    if context.join(timeout=0):
        return
    alive = [rank for rank, process in enumerate(context.processes) if process.is_alive()]
    for rank in alive:
        try:
            os.kill(context.processes[rank].pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
    time.sleep(2)
    for rank in alive:
        context.processes[rank].kill()
        context.processes[rank].join(10)
    exits = ' '.join(f'rank{rank}={process.exitcode}' for rank, process in enumerate(context.processes))
    names = ', '.join(f'rank {rank}' for rank in alive) or 'no live rank'
    test.fail(f'{describe}: {names} of {len(context.processes)} did not exit within {seconds} s '
              f'(killed; exit codes after kill: {exits})')


def spawn_bounded(test, function, args=(), nprocs=1, seconds=DEFAULT_SECONDS, describe=None):
    """``torch.multiprocessing.spawn(function, args=args, nprocs=nprocs, join=True)`` with a bounded wait."""
    import torch.multiprocessing as mp

    context = mp.spawn(_rank_entry, args=(function, tuple(args)), nprocs=nprocs, join=False)
    join_bounded(test, context, seconds, describe or getattr(function, '__qualname__', repr(function)))
