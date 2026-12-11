"""Local timer admission and an independent search cut-over; no model imports.

Only the private owning-room timer notice supplies time. Never infer a fresh
bank from a turn number. The reserve covers delivery/scheduling, not process
suspension or a broken battle connection. Untimed screens use their own policy.
"""
from dataclasses import dataclass
import json
import math
import os
import queue
import re
import select
import threading
import time

_TIMER = re.compile(r'^\|inactive\|Time left: (\d+) sec this turn \| (\d+) sec total(?: \| (\d+) sec grace)?$')


@dataclass(frozen=True)
class Budget:
    deadline: float
    cause: str | None
    remaining: float | None
    allowance: float
    reserve: float
    hard_deadline: float | None = None

    def record(self):
        return dict(remaining_seconds=self.remaining, search_seconds=self.allowance,
                    reserve_seconds=self.reserve, admission_cause=self.cause)


class TimerState:
    """Receipt-clock state from one owning stream, before expensive ingestion.

    A fresh request invalidates the previous notice, including forced switches.
    A notice in the same chunk belongs to that request. Public opponent warnings
    never grant time. Once a timer is seen, missing notices fail closed.
    """
    def __init__(self, required=False):
        self.required = required
        self.seen = False
        self.notice = None
        self.request_id = None
        self.accept_notice = False
        self.last_received = None

    @property
    def enabled(self):
        return self.required or self.seen

    def feed(self, lines, *, now=None):
        valid_clock = (type(now) in (float,int) and math.isfinite(now) and
                       (self.last_received is None or now >= self.last_received))
        if not valid_clock:
            self.notice = None
            self.accept_notice = False  # An untrusted chunk consumes this request's admission.
        else:
            self.last_received = now
        for line in lines:
            if line.startswith('|request|'):
                self.notice = None
                try:
                    request = json.loads(line[len('|request|'):])
                    rid = request.get('rqid')
                    fresh = type(rid) is int and rid >= 0 and (self.request_id is None or rid > self.request_id)
                    self.accept_notice = fresh and not request.get('update') and valid_clock
                    if fresh:self.request_id = rid
                except (ValueError,TypeError,AttributeError):
                    self.accept_notice = False
            if line.startswith('|inactive|Battle timer is ON'):
                self.seen = True
            if line.startswith('|inactive|Time left:'):
                self.seen = True
                if not self.accept_notice or not valid_clock:
                    continue
                self.accept_notice = False  # Duplicate notices cannot refresh the receipt clock.
                match = _TIMER.fullmatch(line)
                if match is None:
                    self.notice = None
                    continue
                turn, bank, grace = (int(x or 0) for x in match.groups())
                self.notice = (now, float(min(turn, bank + grace)), float(bank + grace))
            elif line.startswith('|inactiveoff|Battle timer is now OFF'):
                # Do not silently switch a ladder actor to an untimed screen.
                self.notice = None

    def budget(self, *, now=None, turn=None, reserve=1.0):
        now = time.monotonic() if now is None else now
        if self.notice is None:
            return Budget(now, 'timer_unavailable', None, 0., reserve)
        received, limit, bank = self.notice
        elapsed = max(0., now - received)
        remaining = max(0., limit - elapsed)
        available = max(0., remaining - reserve)
        # Spend sustainable credit plus a small part of the bank above a buffer.
        # Actual server notices, not this credit estimate, cap every decision.
        credit = 10. if turn is not None and turn <= 100 else 5. if turn is not None and turn <= 200 else 2.5
        # Keep an emergency bank for consecutive replacement requests and late
        # turns with no increment. A per-decision delivery reserve alone is not
        # enough when several forced switches arrive in the same turn.
        spendable = max(0., bank - elapsed - 20.)
        allowance = min(available, spendable, credit + spendable / 10.)
        cause = None if allowance > 0 else 'timer_exhausted' if available <= 0 else 'timer_bank_reserve'
        return Budget(now + allowance, cause, remaining, allowance, reserve, now + available)


def _close_fd(fd):
    """Best-effort cleanup must never replace an already prepared fallback."""
    try:
        os.close(fd)
    except Exception:
        pass


class _Task:
    def __init__(self, operation):
        self.reader, writer = os.pipe()
        self.done = False
        self.value = None
        self.error = None
        def work():
            try:
                self.value = operation()
            except BaseException as error:
                self.error = error
            finally:
                self.done = True
                try:
                    os.write(writer, b'1')
                except OSError:
                    pass  # The caller already cut over; never publish a late result.
                finally:
                    _close_fd(writer)
        try:
            threading.Thread(target=work, name='deadline-search', daemon=True).start()
        except Exception:
            _close_fd(writer)
            self.close()
            raise

    def close(self):
        reader, self.reader = self.reader, None
        if reader is not None:
            _close_fd(reader)


class DeadlineSearch:
    """One outstanding daemon per client, with no client lock or join on cut-over.

    The decision thread waits only on its own pipe and absolute deadline. A
    wedged client makes subsequent decisions raw instead of queuing more work.
    The late response is discarded, even if the next request has the same ID.
    """
    def __init__(self):
        self.task = None

    def run(self, operation, deadline):
        if not math.isfinite(deadline) or time.monotonic() >= deadline:
            return None, 'hard_deadline'
        task = None
        try:
            if self.task is not None:
                if not self.task.done:
                    return None, 'search_busy'
                self.task.close()
            task = self.task = _Task(operation)
            left = max(0., deadline - time.monotonic())
            ready, _, _ = select.select([task.reader], [], [], left)
            if not ready or time.monotonic() >= deadline:
                return None, 'hard_deadline'
            if task.error is not None:
                return None, 'server_error'
            return task.value, None
        except Exception:
            return None, 'search_local_error'
        finally:
            if task is not None:task.close()


class TelemetryWriter:
    """Nonblocking publication on the action path; flush only outside decisions.

    Rows are detached values no longer mutated by the actor. The writer owns
    serialization and all file operations. Errors remain observable through error and close(), never by
    holding a move behind disk I/O. A bounded queue refuses overflow explicitly.
    """
    def __init__(self, write, capacity=1024):
        self.pending = queue.Queue(capacity)
        self.error = None
        self.dropped = 0
        self.closed = False
        self.accepted = 0
        self.written = 0
        self.admission = threading.Lock()
        self.stopping = threading.Event()
        def work():
            while True:
                try:
                    blob = self.pending.get(timeout=.05)
                except queue.Empty:
                    if not self.stopping.is_set():
                        continue
                    # close() has fenced submitters. The timeout may predate
                    # their final enqueue, so check again after seeing shutdown.
                    try:
                        blob = self.pending.get_nowait()
                    except queue.Empty:
                        return
                try:
                    write(blob)
                    self.written += 1
                except BaseException as error:
                    self.error = error
                finally:
                    self.pending.task_done()
        self.thread = threading.Thread(target=work, name='deadline-telemetry', daemon=True)
        self.thread.start()

    def submit(self, blob):
        # Never wait for another publisher or closer on the decision path.
        if not self.admission.acquire(blocking=False):
            self.dropped += 1
            return
        try:
            if self.closed:
                self.dropped += 1
                return
            try:
                self.pending.put_nowait(blob)
                self.accepted += 1
            except queue.Full:
                self.dropped += 1
        finally:
            self.admission.release()

    def status(self):
        return dict(complete=self.closed and not self.thread.is_alive() and self.error is None and not self.dropped
                    and self.written == self.accepted,
                    accepted=self.accepted,written=self.written,dropped=self.dropped,
                    error=None if self.error is None else type(self.error).__name__)

    def close(self, timeout=1.):
        # No publisher can enqueue after the consumer observes stopping.
        with self.admission:
            self.closed = True
            self.stopping.set()
        self.thread.join(timeout)
        return self.status()['complete']
