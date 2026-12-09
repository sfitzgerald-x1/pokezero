"""Rank-ordered, slot-limited compilation across the ranks of one multi-rank run on one node.

A cold collector compile with the v5 calculator holds a large amount of host memory per rank, so concurrent compiles
can exceed the host. With a shared persistent compilation cache, rank 0 compiles first and publishes a marker; the other
ranks then compile (cache reads when their programs are rank-identical), at most ``slots`` at once. Slots are flocks on
host-local files (the ranks of a run share one host), so the order and the limit cost nothing once compiled.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


class CompileStagger:
    def __init__(self, directory, rank, slots, *, rank0_first=True, wait_seconds=7200, key='collector'):
        if slots is not None and (type(slots) is not int or slots < 1):
            raise ValueError('compile slots: a positive integer or None')
        self.directory = Path(directory)
        self.rank = int(rank)
        self.slots = slots
        self.rank0_first = rank0_first
        self.wait_seconds = wait_seconds
        self.key = hashlib.sha256(str(key).encode()).hexdigest()[:16]
        self.handle = None
        self.report = {}

    @property
    def marker(self):
        return self.directory / f'compiled-{self.key}-r0'

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        begin = time.perf_counter()
        if self.rank0_first and self.rank:
            while not self.marker.exists() and time.perf_counter() - begin < self.wait_seconds:
                time.sleep(5)
        self.report['waited_for_rank0_seconds'] = time.perf_counter() - begin
        begin = time.perf_counter()
        if self.slots:
            while self.handle is None:
                for k in range(self.slots):
                    handle = open(self.directory / f'slot-{k}', 'a')
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        self.handle = handle
                        break
                    except OSError:
                        handle.close()
                else:
                    time.sleep(5)
        self.report['waited_for_slot_seconds'] = time.perf_counter() - begin
        self.started = time.perf_counter()
        return self

    def __exit__(self, kind, value, traceback):
        self.report['compile_seconds'] = time.perf_counter() - self.started
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None
        if self.rank == 0 and kind is None:
            tmp = self.marker.with_name('.' + self.marker.name + f'.{os.getpid()}')
            tmp.write_text(json.dumps(self.report))
            tmp.replace(self.marker)
        return False
