"""Reconcile loop: keep each declared run's slots alive until its completion marker.

Durable state is one file, ``state.json``, replaced atomically with a rising
generation number; every change is saved before the API call it prepares, and
the journal records each saved generation. The manager starts only from an
explicitly initialised state directory: established state that is missing,
invalid, or older than the journal puts the instance into a recovery-required
mode that creates and deletes nothing and says so in ``status.json``.

The Kubernetes API is used only for what the manager's Role allows: create a
Job, get or delete a Job by its pool name, and get or update one Lease.
Leadership is tracked on a monotonic clock and re-checked (renewing if needed)
immediately before every create and delete.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import posixpath
import re
import secrets
import stat
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .kube import ApiError, KubeClient
from .spec import (ANNOTATION, CEILING, DNS_LABEL, DNS_SUBDOMAIN, GRACE_BOUNDS, MANAGED_BY, MARKER_FAILED_EXIT, MAX_SPEC_BYTES, Caps,
                   Policy, Refused, RunSpec, fold, load_json_bytes, parse_fields, parse_spec, prepare_job, quantity, scrub,
                   under)

STATE_VERSION = 1
PASS_SECONDS = 30
LEASE_SECONDS = 60
SKEW_MARGIN_SECONDS = 10           # leadership is assumed lost this long before the Lease could expire
MUTATION_BUDGET_SECONDS = 15       # a create or delete needs this much assured leadership left
BACKOFF_BASE_SECONDS = 60
BACKOFF_MAX_SECONDS = 1800
UNKNOWN_RETRY_SECONDS = 30
RESUBMIT_DELAY_SECONDS = 60
QUICK_END_SECONDS = 900
QUICK_END_LIMIT = 3
CREATE_WINDOW_SECONDS = 600
CREATES_PER_WINDOW = 6
FOREIGN_RECHECK_SECONDS = 3600
MAX_RUNS = 256
MAX_MARKER_BYTES = 4096
JOURNAL_TAIL_BYTES = 256 * 1024
TRANSPORT_ERRORS = (OSError, TimeoutError, http.client.HTTPException)   # urllib's URLError is an OSError


class LostLeadership(Exception):
    """Leadership can no longer be assured; the process must stop mutating and exit."""


class NotInitialized(Exception):
    """The state directory was never initialised with ``init``."""


class RecoveryRequired(Exception):
    """Established state is missing, invalid or inconsistent. Nothing may be created or deleted."""


@dataclass
class Clock:
    wall: object = time.time
    monotonic: object = time.monotonic


def iso(now: float) -> str:
    return datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def parse_iso(value) -> float | None:
    if not isinstance(value, str) or len(value) > 40:
        return None
    text = value[:-1] if value.endswith('Z') else value
    for fmt in ('%Y-%m-%dT%H:%M:%S.%f', '%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    with open(tmp, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def read_limited(path: Path, limit: int) -> bytes:
    """Read a regular file without following a final symlink, refusing anything larger than ``limit``."""
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('not a regular file')
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            data = handle.read(limit + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > limit:
        raise ValueError('file too large')
    return data


def dumps(data) -> bytes:
    return (json.dumps(data, indent=1, sort_keys=True, default=str) + '\n').encode()


# ----- durable state -----

def _valid_state(state, name: str) -> bool:
    if not isinstance(state, dict) or state.get('version') != STATE_VERSION or state.get('name') != name:
        return False
    if not isinstance(state.get('generation'), int) or isinstance(state.get('generation'), bool):
        return False
    if not isinstance(state.get('creates'), list) or not isinstance(state.get('foreign'), dict):
        return False
    runs = state.get('runs')
    if not isinstance(runs, dict):
        return False
    for run_id, run in runs.items():
        if not isinstance(run, dict) or run.get('run_id') != run_id or not isinstance(run.get('slots'), list):
            return False
        if run.get('status') not in ('active', 'draining', 'closed') or not isinstance(run.get('avoid'), list):
            return False
        if run['status'] != 'closed' and not isinstance(run.get('spec'), dict):
            return False
        for slot in run['slots']:
            if not isinstance(slot, dict) or slot.get('phase') not in ('idle', 'intent', 'live', 'releasing', 'exhausted'):
                return False
            if slot['phase'] in ('intent', 'live', 'releasing') and not isinstance(slot.get('name'), str):
                return False
    return True


class Store:
    """The state directory: initialisation marker, state file, its backup, and the journal."""

    def __init__(self, root: Path, name: str):
        self.root = Path(root)
        self.name = name
        self.marker = self.root / 'INITIALIZED.json'
        self.path = self.root / 'state.json'
        self.backup = self.root / 'state.prev.json'
        self.journal_path = self.root / 'journal.jsonl'

    def initialize(self, now: float) -> None:
        if self.marker.exists() or self.marker.is_symlink():
            raise SystemExit('already initialised; refusing to overwrite established state')
        state = {'version': STATE_VERSION, 'name': self.name, 'generation': 0, 'creates': [], 'foreign': {}, 'runs': {}}
        write_atomic(self.path, dumps(state))
        self.append_journal({'time': iso(now), 'event': 'INIT', 'generation': 0, 'name': self.name})
        write_atomic(self.marker, dumps({'name': self.name, 'time': iso(now), 'version': STATE_VERSION}))

    def load(self) -> dict:
        try:
            marker = load_json_bytes(read_limited(self.marker, 4096), 4096)
        except FileNotFoundError:
            raise NotInitialized('no initialisation marker') from None
        except (OSError, ValueError, Refused):
            raise RecoveryRequired('initialisation marker unreadable or invalid') from None
        if not isinstance(marker, dict) or marker.get('name') != self.name:
            raise RecoveryRequired('initialisation marker is for a different instance')
        try:
            state = load_json_bytes(read_limited(self.path, 64 * 1024 * 1024), 64 * 1024 * 1024)
        except FileNotFoundError:
            raise RecoveryRequired('state file missing') from None
        except (OSError, ValueError, Refused):
            raise RecoveryRequired('state file unreadable or invalid') from None
        if not _valid_state(state, self.name):
            raise RecoveryRequired('state file fails its schema check')
        journaled = self.last_journal_generation()
        if journaled is None:
            raise RecoveryRequired('journal missing or unreadable')
        if journaled > state['generation']:
            raise RecoveryRequired(f'state generation {state["generation"]} is older than the journal ({journaled})')
        return state

    def last_journal_generation(self) -> int | None:
        try:
            with open(self.journal_path, 'rb') as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - JOURNAL_TAIL_BYTES))
                tail = handle.read()
        except OSError:
            return None
        for line in reversed(tail.splitlines()):
            try:
                entry = json.loads(line)
            except ValueError:
                continue   # a torn last line
            if isinstance(entry, dict) and isinstance(entry.get('generation'), int):
                return entry['generation']
        return None

    def save(self, state: dict) -> int:
        state['generation'] += 1
        data = dumps(state)
        try:
            write_atomic(self.backup, read_limited(self.path, 64 * 1024 * 1024))
        except (OSError, ValueError):
            pass
        write_atomic(self.path, data)
        return state['generation']

    def append_journal(self, entry: dict) -> None:
        line = json.dumps(entry, sort_keys=True, default=str) + '\n'
        with open(self.journal_path, 'a') as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


# ----- leadership -----

class Leadership:
    """A Lease held with a conservative, monotonic deadline.

    A standby takes the Lease only after seeing it unchanged for a full lease
    duration plus a margin on its own monotonic clock, so wall-clock skew
    between hosts cannot make it act early.
    """

    def __init__(self, client: KubeClient, name: str, holder: str, clock: Clock):
        self.client, self.name, self.holder, self.clock = client, name, holder, clock
        self.leading = False
        self.deadline = 0.0
        self.observed = None   # (holder, renewTime, resourceVersion), monotonic time first seen

    def ensure(self) -> bool:
        """Acquire or renew. True when leadership is assured for at least the mutation budget."""
        sent = self.clock.monotonic()
        try:
            lease = self.client.get_lease(self.name)
        except (ApiError, *TRANSPORT_ERRORS):
            return self._failed()
        if not isinstance(lease, dict) or not isinstance(lease.get('metadata'), dict):
            return self._failed()
        spec = lease.get('spec') if isinstance(lease.get('spec'), dict) else {}
        lease['spec'] = spec
        holder = spec.get('holderIdentity')
        duration = spec.get('leaseDurationSeconds') if isinstance(spec.get('leaseDurationSeconds'), int) else LEASE_SECONDS
        duration = max(duration, LEASE_SECONDS)
        wall = iso(self.clock.wall())
        if holder == self.holder:
            spec['renewTime'] = wall
        else:
            if self.leading:
                raise LostLeadership('the Lease is held by another manager')
            if holder:
                key = (holder, spec.get('renewTime'), (lease.get('metadata') or {}).get('resourceVersion'))
                if self.observed is None or self.observed[0] != key:
                    self.observed = (key, sent)
                    return False
                if sent - self.observed[1] < duration + SKEW_MARGIN_SECONDS:
                    return False
            spec.update(holderIdentity=self.holder, acquireTime=wall, renewTime=wall, leaseDurationSeconds=duration,
                        leaseTransitions=int(spec.get('leaseTransitions') or 0) + 1)
        try:
            self.client.update_lease(lease)
        except ApiError as error:
            if error.status == 409 and self.leading:
                raise LostLeadership('Lease update conflict') from None
            return self._failed()
        except TRANSPORT_ERRORS:
            return self._failed()
        self.leading = True
        self.deadline = sent + duration - SKEW_MARGIN_SECONDS
        return self.assured()

    def _failed(self) -> bool:
        if self.leading and not self.assured():
            raise LostLeadership('the Lease could not be renewed in time')
        return False

    def assured(self) -> bool:
        return self.leading and self.clock.monotonic() + MUTATION_BUDGET_SECONDS <= self.deadline

    def before_mutation(self) -> None:
        """Called immediately before every create and delete."""
        if not self.leading:
            raise LostLeadership('not the leader')
        if not self.assured() and not self.ensure():
            raise LostLeadership('leadership not assured for a mutation')


# ----- job status -----

def job_condition(job: dict, kind: str):
    conditions = (job.get('status') or {}).get('conditions') if isinstance(job.get('status'), dict) else None
    for condition in conditions if isinstance(conditions, list) else []:
        if isinstance(condition, dict) and condition.get('type') == kind and condition.get('status') == 'True':
            return condition
    return None


def end_cause(job: dict):
    """The cause of a finished Job, or None while it is still running."""
    if job_condition(job, 'Complete'):
        return 'succeeded'
    failed = job_condition(job, 'Failed')
    if not failed:
        return None
    reason = str(failed.get('reason') or '')
    message = str(failed.get('message') or '')
    if reason == 'DeadlineExceeded':
        return 'deadline'
    if reason == 'PodFailurePolicy':
        if 'DisruptionTarget' in message:
            return 'disruption'
        code = re.search(r'exit code (\d{1,3})\b', message)
        if code and int(code[1]) == MARKER_FAILED_EXIT:
            return 'marker-failed'
        return f'exit:{code[1]}' if code else 'failed'
    return 'failed'


# ----- the manager -----

class Manager:
    def __init__(self, client: KubeClient, policy: Policy, state_dir: Path, data_dir: Path, *, holder: str,
                 clock: Clock | None = None, lease_name: str | None = None, log=print, checkpoint=None):
        self.client = client
        self.policy = policy
        self.root = Path(state_dir)
        self.data = Path(data_dir)
        self.holder = holder
        self.clock = clock or Clock()
        self.log = log
        self.checkpoint = checkpoint or (lambda point: None)
        self.store = Store(self.root, policy.name)
        self.lease = Leadership(client, lease_name or policy.name, holder, self.clock)
        self.state: dict = {}
        self.specs: dict = {}
        self.mode = 'starting'
        self.skipped: set = set()

    def now(self) -> float:
        return self.clock.wall()

    # ----- persistence -----
    def commit(self, event: str, **fields) -> None:
        """Save the state, then journal the event under the saved generation. Requires assured leadership."""
        self.lease.before_mutation()
        generation = self.store.save(self.state)
        entry = {'time': iso(self.now()), 'event': event, 'holder': self.holder, 'generation': generation, **fields}
        self.store.append_journal(entry)
        self.log(json.dumps(entry, sort_keys=True, default=str))

    def note(self, event: str, **fields) -> None:
        """Journal an event that changes no state."""
        entry = {'time': iso(self.now()), 'event': event, 'holder': self.holder, **fields}
        try:
            self.store.append_journal(entry)
        except OSError:
            pass
        self.log(json.dumps(entry, sort_keys=True, default=str))

    # ----- one pass -----
    def run_once(self) -> None:
        try:
            state = self.store.load()
        except NotInitialized as error:
            return self.idle('not-initialized', str(error))
        except RecoveryRequired as error:
            return self.idle('recovery-required', str(error))
        if not self.lease.ensure():
            self.mode = 'standby'
            return
        self.state = state
        self.mode = 'running'
        self.ingest()
        for run_id in list(self.state['runs']):
            run = self.state['runs'][run_id]
            if run['status'] != 'closed':
                self.reconcile(run)
        self.write_status()

    def idle(self, mode: str, reason: str) -> None:
        if self.mode != mode:
            self.note(mode.upper().replace('-', '_'), reason=reason)
        self.mode = mode
        self.write_status(reason=reason)

    # ----- inbox -----
    def ingest(self) -> None:
        inbox = self.root / 'inbox'
        try:
            entries = sorted(inbox.iterdir()) if inbox.is_dir() and not inbox.is_symlink() else []
        except OSError:
            return
        for path in entries[:64]:
            if path.name.startswith('.') or path.name in self.skipped:
                continue   # hidden names are partial writes in progress
            try:
                info = os.lstat(path)
                if not stat.S_ISREG(info.st_mode):
                    raise Refused(['not a regular file'])
                if not path.name.endswith('.json'):
                    raise Refused(['name must end in .json'])
                if info.st_size > MAX_SPEC_BYTES:
                    raise Refused([f'file larger than {MAX_SPEC_BYTES} bytes'])
                raw = load_json_bytes(read_limited(path, MAX_SPEC_BYTES))
            except Refused as refusal:
                self.refuse_file(path, None, refusal.reasons)
                continue
            except Exception as error:   # any failure to read is a refusal, never a stalled pass
                self.refuse_file(path, None, [f'unreadable ({type(error).__name__})'])
                continue
            spec, errors = parse_spec(raw, self.policy)
            if spec is None:
                self.refuse_file(path, raw.get('run_id') if isinstance(raw, dict) else None, errors)
                continue
            existing = self.state['runs'].get(spec.run_id)
            if existing is not None:
                if existing.get('digest') == spec.digest:
                    self.remove_entry(path)   # accepted before an interruption; the inbox copy was left behind
                    self.note('ACCEPT_CONFIRMED', run=spec.run_id)
                else:
                    self.refuse_file(path, spec.run_id, ['a run with this run_id already exists'])
                continue
            if len(self.state['runs']) >= MAX_RUNS:
                self.refuse_file(path, spec.run_id, ['too many runs recorded'])
                continue
            now = self.now()
            self.state['runs'][spec.run_id] = {
                'run_id': spec.run_id, 'digest': spec.digest, 'spec': raw, 'accepted_at': now, 'status': 'active',
                'outcome': None, 'reason': None, 'avoid': [],
                'slots': [{'slot': i, 'attempt': 0, 'phase': 'idle', 'name': None, 'uid': None, 'created_at': None,
                           'next_at': now, 'failures': 0, 'quick_ends': 0, 'unknown': 0, 'last_end': None}
                          for i in range(spec.slots)]}
            self.commit('ACCEPT', run=spec.run_id, slots=spec.slots, digest=spec.digest)
            self.checkpoint('accepted')
            self.remove_entry(path)

    def remove_entry(self, path: Path) -> None:
        """Take an inbox entry out of the inbox. If that fails, skip it for the life of this process."""
        try:
            path.unlink()
        except OSError:
            self.skipped.add(path.name)

    def refuse_file(self, path: Path, run_id, errors: list) -> None:
        """Record a refusal (scrubbed of deny-listed words) and move the entry out of the inbox."""
        self.lease.before_mutation()
        words = self.policy.deny_words
        stamp = datetime.fromtimestamp(self.now(), timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        safe_name = scrub(path.name[:100], words)
        record = {'file': safe_name,
                  'run_id': scrub(run_id, words) if isinstance(run_id, str) and len(run_id) <= 100 else None,
                  'reasons': [scrub(e, words) for e in errors][:50], 'time': iso(self.now())}
        label = re.sub(r'[^a-z0-9-]', '', fold(path.stem))[:40] if safe_name == path.name[:100] else 'withheld'
        target = self.root / 'refused' / f'{label or "entry"}-{stamp}'
        try:
            write_atomic(target.with_suffix('.json'), dumps(record))
            (self.root / 'refused' / 'entries').mkdir(parents=True, exist_ok=True)
            os.rename(path, self.root / 'refused' / 'entries' / target.name)
        except OSError:
            self.skipped.add(path.name)
        self.note('REFUSE_SPEC', file=record['file'], reasons=record['reasons'])

    # ----- runs -----
    def spec_for(self, run: dict):
        """The run's spec, or None if it no longer validates under this instance's rules."""
        cached = self.specs.get(run['run_id'])
        if cached is not None and cached[0] == run['digest']:
            return cached[1], cached[2]
        spec, errors = parse_spec(run['spec'], self.policy)
        fields, _ = parse_fields(run['spec'], None)
        self.specs[run['run_id']] = (run['digest'], spec, fields)
        return spec, fields

    def control(self, run_id: str, name: str) -> bool:
        return (self.root / 'control' / run_id / name).exists()

    def data_path(self, relative):
        """The resolved path of a spec-relative file, or None if it escapes the shared volume
        (for example through a symlink) or falls inside the manager's own state directory."""
        if not relative:
            return None
        root = os.path.realpath(self.data)
        resolved = os.path.realpath(os.path.join(root, relative))
        if not under(resolved, root) or resolved == root:
            return None
        if self.policy.state_subpath and under(resolved, os.path.realpath(os.path.join(root, self.policy.state_subpath))):
            return None
        return Path(resolved)

    def data_exists(self, relative) -> bool:
        path = self.data_path(relative)
        return path is not None and path.exists()

    def reconcile(self, run: dict) -> None:
        run_id = run['run_id']
        spec, fields = self.spec_for(run)
        paused = ((self.root / 'PAUSE').exists() or self.control(run_id, 'PAUSE')
                  or (fields is not None and self.data_exists(fields.pause_marker)))
        if self.control(run_id, 'STOP') and run['outcome'] != 'stopped':
            self.drain(run, 'stopped', 'STOP requested')
        elif run['status'] == 'active':
            if spec is None:
                self.drain(run, 'stopped', 'accepted spec no longer valid under this instance')
            elif self.data_exists(spec.done_marker):
                self.drain(run, 'done')
            elif spec.max_wall_hours and self.now() - run['accepted_at'] > spec.max_wall_hours * 3600:
                self.drain(run, 'expired')
        stopping = run['status'] == 'draining' and run['outcome'] == 'stopped'
        blocked = paused or run['status'] != 'active'
        for slot in run['slots']:
            if slot['phase'] == 'releasing' and (slot.get('release_at') or 0) <= self.now():
                self.release(slot)
                self.commit('RELEASED', run=run_id, slot=slot['slot'])
        for slot in run['slots']:
            if slot['phase'] in ('live', 'intent'):
                self.observe(run, fields, spec, slot, stopping=stopping, blocked=blocked)
        if run['status'] == 'active' and not paused and spec is not None:
            for slot in run['slots']:
                if run['status'] != 'active':
                    break
                if slot['phase'] != 'idle' or slot['next_at'] > self.now():
                    continue
                if slot['attempt'] >= spec.max_attempts_per_slot:
                    slot['phase'] = 'exhausted'
                    self.halt(run, f'slot {slot["slot"]}: attempt budget exhausted')
                    break
                if not self.create(run, spec, slot):
                    break
        if run['status'] == 'draining' and not any(s['phase'] in ('live', 'intent', 'releasing') for s in run['slots']):
            run['status'] = 'closed'
            run.pop('spec', None)
            self.specs.pop(run_id, None)
            self.commit('CLOSED', run=run_id, outcome=run['outcome'], reason=run.get('reason'))
            write_atomic(self.root / 'runs' / run_id / f'{run["outcome"]}.json',
                         dumps({'time': iso(self.now()), 'outcome': run['outcome'], 'reason': run.get('reason')}))

    def drain(self, run: dict, outcome: str, reason: str | None = None) -> None:
        previous = run['outcome']
        run['status'], run['outcome'], run['reason'] = 'draining', outcome, reason
        self.commit('DRAIN', run=run['run_id'], outcome=outcome, reason=reason, previous=previous)

    def halt(self, run: dict, reason: str) -> None:
        if run['status'] != 'active':
            return
        write_atomic(self.root / 'runs' / run['run_id'] / 'STOPPED-RETRIES.json',
                     dumps({'time': iso(self.now()), 'reason': reason, 'slots': run['slots']}))
        self.drain(run, 'stopped-retries', reason)

    # ----- markers -----
    def marker(self, fields, slot: dict, kind: str):
        """A validated start or exit marker, or None."""
        if fields is None:
            return None
        path = self.data_path(posixpath.join(fields.marker_dir, f's{slot["slot"]}-a{slot["attempt"]}.{kind}.json'))
        if path is None:
            return None
        try:
            data = load_json_bytes(read_limited(path, MAX_MARKER_BYTES), MAX_MARKER_BYTES)
        except (OSError, ValueError, Refused):
            return None
        if not isinstance(data, dict) or data.get('event') != kind or parse_iso(data.get('time')) is None:
            return None
        if kind == 'start':
            if (data.get('slot') != slot['slot'] or data.get('attempt') != slot['attempt']
                    or not isinstance(data.get('node'), str) or not DNS_SUBDOMAIN.fullmatch(data['node'])):
                return None
        else:
            code = data.get('code')
            if not isinstance(code, int) or isinstance(code, bool) or not 0 <= code <= 255:
                return None
            if data.get('signal') not in ('', 'TERM', 'INT'):
                return None
        return data

    # ----- observe a live or intended slot -----
    def owns(self, job: dict, run_id: str, slot: dict, uid) -> bool:
        meta = job.get('metadata') if isinstance(job.get('metadata'), dict) else {}
        labels = meta.get('labels') if isinstance(meta.get('labels'), dict) else {}
        notes = meta.get('annotations') if isinstance(meta.get('annotations'), dict) else {}
        return (labels.get(MANAGED_BY) == self.policy.name
                and notes.get(f'{ANNOTATION}/run') == run_id
                and notes.get(f'{ANNOTATION}/slot') == str(slot['slot'])
                and notes.get(f'{ANNOTATION}/attempt') == str(slot['attempt'])
                and isinstance(meta.get('uid'), str) and meta['uid']
                and (uid is None or meta['uid'] == uid))

    def observe(self, run, fields, spec, slot: dict, *, stopping: bool, blocked: bool) -> None:
        name = slot['name']
        try:
            job = self.client.get_job(name)
        except (ApiError, *TRANSPORT_ERRORS) as error:
            self.log(f'get {name} failed: {getattr(error, "status", type(error).__name__)}')
            return
        if slot['phase'] == 'intent':
            if job is None:
                if blocked:
                    slot['attempt'] -= 1
                    self.release(slot)
                    self.commit('INTENT_ABANDONED', run=run['run_id'], slot=slot['slot'], name=name)
                elif slot['next_at'] <= self.now() and spec is not None:
                    self.submit(run, spec, slot)
                return
            if self.owns(job, run['run_id'], slot, None):
                slot.update(phase='live', uid=job['metadata']['uid'], unknown=0)
                self.commit('ADOPT', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'], name=name,
                            uid=slot['uid'])
            else:
                self.foreign(name, run['run_id'], slot)
                slot['attempt'] -= 1
                self.release(slot)
                slot['next_at'] = self.now()
                self.commit('INTENT_RELEASED', run=run['run_id'], slot=slot['slot'], name=name)
                return
        if job is None:
            self.ended(run, fields, slot, 'vanished')
            return
        if not self.owns(job, run['run_id'], slot, slot['uid']):
            self.foreign(name, run['run_id'], slot)
            self.ended(run, fields, slot, 'vanished')
            return
        cause = end_cause(job)
        if cause is None:
            if stopping:
                cause = 'stopped'
            elif (self.marker(fields, slot, 'start') is None and spec is not None
                  and self.now() - (slot['created_at'] or self.now()) > spec.pending_timeout_minutes * 60):
                cause = 'not-started'
            else:
                return
        outcome = self.delete(run, slot)
        if outcome is not None:
            grace = (spec.grace_seconds if spec is not None else GRACE_BOUNDS[1]) + 5 if outcome == 'deleted' else 0
            self.ended(run, fields, slot, cause, grace=grace)

    def delete(self, run: dict, slot: dict):
        """Delete exactly the Job this slot recorded.

        Returns 'deleted', 'gone' (already absent), 'foreign' (the name now holds an object this
        manager did not record; it is left alone), or None when the outcome is not yet known.
        """
        name, uid = slot['name'], slot['uid']
        try:
            job = self.client.get_job(name)
            if job is None:
                return 'gone'
            if not self.owns(job, run['run_id'], slot, uid):
                self.foreign(name, run['run_id'], slot)
                return 'foreign'
            self.lease.before_mutation()
            gone = not self.client.delete_job(name, uid)
        except ApiError as error:
            if error.status == 409:
                self.foreign(name, run['run_id'], slot)
                return 'foreign'
            self.log(f'delete {name} failed: {error.status}')
            return None
        except TRANSPORT_ERRORS as error:
            self.log(f'delete {name} failed: {type(error).__name__}')
            return None
        if gone:
            return 'gone'
        self.note('DELETE', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'], name=name, uid=uid)
        return 'deleted'

    def foreign(self, name: str, run_id: str, slot: dict) -> None:
        self.state['foreign'][name] = self.now()
        self.note('REFUSED', name=name, run=run_id, slot=slot['slot'], attempt=slot['attempt'],
                  reason='the object under this name is not the one this manager recorded')

    @staticmethod
    def release(slot: dict) -> None:
        slot.update(phase='idle', name=None, uid=None, unknown=0, release_at=None)

    def ended(self, run: dict, fields, slot: dict, cause: str, *, grace: int = 0) -> None:
        now = self.now()
        start = self.marker(fields, slot, 'start')
        finish = self.marker(fields, slot, 'exit')
        if cause == 'vanished' and finish is not None:
            # Removed after it finished (for example by its time-to-live); its exit marker says how.
            cause = 'succeeded' if finish['code'] == 0 else f'exit:{finish["code"]}'
        began = parse_iso((start or {}).get('time'))
        stopped = parse_iso((finish or {}).get('time'))
        if began is not None and stopped is not None and stopped >= began:
            duration, basis = stopped - began, 'markers'
        else:
            # Fallback: an upper bound from the start (or the create) to this observation.
            duration, basis = max(0.0, now - (began or slot['created_at'] or now)), 'observed'
        node = (start or {}).get('node')
        if node and (cause in ('disruption', 'vanished')
                     or (finish is None and cause not in ('succeeded', 'stopped', 'deadline'))):
            if node not in run['avoid']:
                run['avoid'].append(node)
        slot['last_end'] = {'attempt': slot['attempt'], 'cause': cause, 'node': node, 'seconds': round(duration),
                            'basis': basis, 'observed_at': iso(now), 'exit': (finish or {}).get('code'),
                            'signal': (finish or {}).get('signal') or None}
        if grace > 0:
            # The deleted Job's pod may run for its grace period: keep the slot (and its name) occupied.
            slot.update(phase='releasing', uid=None, unknown=0, release_at=now + grace)
        else:
            self.release(slot)
        if cause in ('deadline', 'succeeded', 'stopped'):
            slot['failures'] = 0
            delay = 0 if cause == 'deadline' else RESUBMIT_DELAY_SECONDS
        elif cause == 'disruption':
            delay = RESUBMIT_DELAY_SECONDS
        else:
            slot['failures'] += 1
            delay = min(BACKOFF_BASE_SECONDS * 2 ** (slot['failures'] - 1), BACKOFF_MAX_SECONDS)
        slot['next_at'] = max(now + delay, slot.get('release_at') or 0)
        slot['quick_ends'] = slot['quick_ends'] + 1 if duration < QUICK_END_SECONDS and cause != 'stopped' else 0
        self.commit('END', run=run['run_id'], slot=slot['slot'], **slot['last_end'])
        if slot['quick_ends'] >= QUICK_END_LIMIT:
            self.halt(run, f'slot {slot["slot"]}: {QUICK_END_LIMIT} consecutive attempts ended within '
                           f'{QUICK_END_SECONDS} s')

    # ----- create -----
    def live_totals(self) -> Caps:
        pods, cpu, memory = 0, Decimal(0), Decimal(0)
        for run in self.state['runs'].values():
            if run['status'] == 'closed':
                continue
            per = run['spec'].get('per_pod', {})
            for slot in run['slots']:
                if slot['phase'] in ('live', 'intent', 'releasing'):
                    pods, cpu, memory = pods + 1, cpu + quantity(per['cpu']), memory + quantity(per['memory'])
        return Caps(pods=pods, cpu=cpu, memory=memory, gpus=0)

    def recent_creates(self) -> list:
        now = self.now()
        self.state['creates'] = [t for t in self.state['creates']
                                 if isinstance(t, (int, float)) and 0 <= now - t < CREATE_WINDOW_SECONDS]
        return self.state['creates']

    def free_name(self):
        used = {s['name'] for run in self.state['runs'].values() for s in run['slots'] if s.get('name')}
        now = self.now()
        for name in self.policy.pool():
            if name in used:
                continue
            since = self.state['foreign'].get(name)
            if since is not None:
                if isinstance(since, (int, float)) and now - since < FOREIGN_RECHECK_SECONDS:
                    continue
                try:
                    if self.client.get_job(name) is not None:
                        self.state['foreign'][name] = now
                        continue
                except (ApiError, *TRANSPORT_ERRORS):
                    continue
                del self.state['foreign'][name]
            return name
        return None

    def create(self, run: dict, spec: RunSpec, slot: dict) -> bool:
        """Start the next attempt of one slot. False means stop creating this pass."""
        total = self.live_totals()
        after = Caps(pods=total.pods + 1, cpu=total.cpu + spec.cpu, memory=total.memory + spec.memory, gpus=0)
        if after.exceeds(self.policy.caps) or len(self.recent_creates()) >= CREATES_PER_WINDOW:
            return False
        name = self.free_name()
        if name is None:
            return False
        slot['attempt'] += 1
        slot.update(phase='intent', name=name, uid=None, created_at=self.now(), unknown=0)
        self.commit('INTENT', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'], name=name)
        self.checkpoint('intent-saved')
        return self.submit(run, spec, slot)

    def submit(self, run: dict, spec: RunSpec, slot: dict) -> bool:
        """Send the create for an intent already saved. The outcome is confirmed-created,
        confirmed-rejected, or unknown (kept as an intent and resolved by name later)."""
        if len(self.recent_creates()) >= CREATES_PER_WINDOW:
            return False
        try:
            data = prepare_job(spec, self.policy, slot=slot['slot'], attempt=slot['attempt'], name=slot['name'],
                               holder=self.holder, avoid=list(run['avoid']))
        except Refused as refusal:
            slot['attempt'] -= 1
            self.release(slot)
            reasons = [scrub(r, self.policy.deny_words) for r in refusal.reasons][:20]
            self.commit('CREATE_ABANDONED', run=run['run_id'], slot=slot['slot'], reasons=reasons)
            self.halt(run, 'rendered Job refused: ' + '; '.join(reasons)[:500])
            return False
        self.state['creates'].append(self.now())
        self.commit('SUBMIT', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'], name=slot['name'])
        self.lease.before_mutation()
        try:
            created = self.client.create_job(data)
        except ApiError as error:
            if error.status == 409:
                return self.resolve_conflict(run, slot)
            if error.definite:
                slot['attempt'] -= 1
                self.release(slot)
                slot['failures'] += 1
                slot['next_at'] = self.now() + min(BACKOFF_BASE_SECONDS * 2 ** (slot['failures'] - 1), BACKOFF_MAX_SECONDS)
                self.commit('CREATE_REJECTED', run=run['run_id'], slot=slot['slot'], status=error.status,
                            reason=error.reason)
                if slot['failures'] >= QUICK_END_LIMIT:
                    self.halt(run, f'create rejected {slot["failures"]} times: {error.status} {error.reason}')
                return True
            return self.unknown(run, slot, f'{error.status} {error.reason}')
        except TRANSPORT_ERRORS as error:
            return self.unknown(run, slot, type(error).__name__)
        self.checkpoint('created')
        meta = created.get('metadata') if isinstance(created, dict) and isinstance(created.get('metadata'), dict) else {}
        if meta.get('name') != slot['name'] or not isinstance(meta.get('uid'), str) or not meta['uid'] \
                or not self.owns(created, run['run_id'], slot, None):
            return self.unknown(run, slot, 'success response without a matching created object')
        slot.update(phase='live', uid=meta['uid'], unknown=0)
        self.commit('CREATE', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'], name=slot['name'],
                    uid=slot['uid'])
        return True

    def unknown(self, run: dict, slot: dict, detail: str) -> bool:
        slot['unknown'] = int(slot.get('unknown') or 0) + 1
        slot['next_at'] = self.now() + min(UNKNOWN_RETRY_SECONDS * 2 ** (slot['unknown'] - 1), 600)
        self.commit('CREATE_UNKNOWN', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'],
                    name=slot['name'], detail=detail[:200])
        return False

    def resolve_conflict(self, run: dict, slot: dict) -> bool:
        try:
            existing = self.client.get_job(slot['name'])
        except (ApiError, *TRANSPORT_ERRORS):
            return self.unknown(run, slot, '409 then lookup failed')
        if existing is not None and self.owns(existing, run['run_id'], slot, None):
            slot.update(phase='live', uid=existing['metadata']['uid'], unknown=0)
            self.commit('ADOPT', run=run['run_id'], slot=slot['slot'], attempt=slot['attempt'], name=slot['name'],
                        uid=slot['uid'])
            return True
        name = slot['name']
        self.foreign(name, run['run_id'], slot)
        slot['attempt'] -= 1
        self.release(slot)
        slot['next_at'] = self.now()
        self.commit('INTENT_RELEASED', run=run['run_id'], slot=slot['slot'], name=name)
        return True

    # ----- status -----
    def write_status(self, reason: str | None = None) -> None:
        body = {'time': iso(self.now()), 'holder': self.holder, 'mode': self.mode, 'reason': reason}
        if self.mode == 'running':
            total = self.live_totals()
            body.update(
                generation=self.state['generation'],
                paused=(self.root / 'PAUSE').exists(),
                live={'pods': total.pods, 'cpu': str(total.cpu), 'memory_bytes': str(total.memory)},
                caps={'pods': self.policy.caps.pods, 'cpu': str(self.policy.caps.cpu),
                      'memory_bytes': str(self.policy.caps.memory), 'gpus': self.policy.caps.gpus},
                runs={run_id: {'status': run['status'], 'outcome': run.get('outcome'), 'reason': run.get('reason'),
                               'avoid': run['avoid'],
                               'slots': [{k: s.get(k) for k in ('slot', 'attempt', 'phase', 'name', 'last_end')}
                                         for s in run['slots']]}
                      for run_id, run in self.state['runs'].items()})
        try:
            write_atomic(self.root / 'status.json', dumps(body))
        except OSError:
            pass


# ----- command line -----

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='job_manager', description='Keep declared runs alive until they finish.')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init', help='initialise an empty state directory once')
    init.add_argument('--name', required=True)
    init.add_argument('--state', required=True)
    run = commands.add_parser('run', help='run the reconcile loop')
    run.add_argument('--name', required=True, help='instance name: Lease name and Job pool prefix')
    run.add_argument('--state', required=True, help='writable state directory')
    run.add_argument('--data', required=True, help='read-only mount of the shared volume root')
    run.add_argument('--data-claim', help='the shared volume claim managed pods may mount')
    run.add_argument('--data-hostpath', help='the shared volume host path managed pods may mount')
    run.add_argument('--state-subpath', required=True,
                     help='the state directory as a path relative to the shared-volume root (spec paths may not use it)')
    run.add_argument('--deny-list-sha256', required=True, help='sha256 of the deny-list file; refuse to start otherwise')
    run.add_argument('--max-pods', type=int, required=True)
    run.add_argument('--max-cpu', required=True)
    run.add_argument('--max-memory', required=True)
    run.add_argument('--max-gpus', type=int, default=0)
    run.add_argument('--namespace')
    run.add_argument('--interval', type=float, default=PASS_SECONDS)
    run.add_argument('--once', action='store_true', help='run a single pass and exit')
    return parser


def build_policy(args) -> Policy:
    if not isinstance(args.name, str) or not DNS_LABEL.fullmatch(args.name) or len(args.name) > 40:
        raise SystemExit('--name must be a short DNS label')
    try:
        caps = Caps(pods=args.max_pods, cpu=quantity(args.max_cpu), memory=quantity(args.max_memory), gpus=args.max_gpus)
    except ValueError as error:
        raise SystemExit(f'invalid cap: {error}') from None
    over = caps.exceeds(CEILING)
    if over:
        raise SystemExit(f'caps exceed the compiled-in ceiling in {over}; refusing to start')
    if caps.pods < 1 or caps.cpu <= 0 or caps.memory <= 0 or caps.gpus < 0:
        raise SystemExit('caps must be positive')
    if (args.data_claim is None) == (args.data_hostpath is None):
        raise SystemExit('give exactly one of --data-claim or --data-hostpath')
    if args.data_claim is not None and not DNS_SUBDOMAIN.fullmatch(args.data_claim):
        raise SystemExit('--data-claim must be a claim name')
    if args.data_hostpath is not None:
        root = args.data_hostpath
        if not root.startswith('/') or root.startswith('//') or posixpath.normpath(root) != root or root == '/':
            raise SystemExit('--data-hostpath must be an absolute, normalised path other than /')
    sub = args.state_subpath
    if (not isinstance(sub, str) or not sub or sub.startswith('/') or posixpath.normpath(sub) != sub
            or sub.split('/')[0] == '..' or sub == '.'):
        raise SystemExit('--state-subpath must be a normalised relative path')
    try:
        data = (Path(args.state) / 'deny-words.txt').read_bytes()
    except OSError:
        raise SystemExit('the deny-list file is missing; refusing to start') from None
    if not re.fullmatch(r'[0-9a-f]{64}', args.deny_list_sha256 or '') or hashlib.sha256(data).hexdigest() != args.deny_list_sha256:
        raise SystemExit('the deny-list file does not match --deny-list-sha256; refusing to start')
    try:
        words = tuple(sorted({fold(w.strip()) for w in data.decode('utf-8').splitlines() if w.strip()}))
    except UnicodeDecodeError:
        raise SystemExit('the deny-list file is not UTF-8; refusing to start') from None
    if not words:
        raise SystemExit('the deny-list file is empty; refusing to start')
    return Policy(name=args.name, caps=caps, deny_words=words, data_claim=args.data_claim,
                  data_hostpath=args.data_hostpath, state_subpath=sub)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'init':
        Store(Path(args.state), args.name).initialize(time.time())
        print(json.dumps({'event': 'INITIALIZED', 'name': args.name}))
        return 0
    policy = build_policy(args)
    client = KubeClient.in_cluster(args.namespace)
    holder = f'{os.environ.get("HOSTNAME", "manager")[:40]}-{secrets.token_hex(4)}'
    manager = Manager(client, policy, Path(args.state), Path(args.data), holder=holder)
    while True:
        try:
            manager.run_once()
        except LostLeadership as error:
            print(json.dumps({'time': iso(time.time()), 'event': 'LOST_LEADERSHIP', 'detail': str(error)}), flush=True)
            return 1
        except Exception as error:   # the next pass starts again from the state file and the API
            print(json.dumps({'time': iso(time.time()), 'event': 'PASS_ERROR', 'error': type(error).__name__}),
                  flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
