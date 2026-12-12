"""Reconcile loop: one Indexed Job per run generation, with the cluster as the source of truth.

Kubernetes keeps each run's pods alive: the Job controller replaces failed pods
with back-off, ignores disruptions, and fails the Job when an index exhausts its
retries or the generation's deadline passes. The manager only decides when a
run's next Job is created and when a finished Job is deleted.

Every pass reads the 32 pool names from the API, and derives what it needs from
the Jobs themselves: which run and generation each belongs to, what capacity is
in use, and how each generation ended. The manager stores only what the cluster
cannot know, in small files written once or monotonically:

    runs/<run>/accepted.json   the accepted spec and its pool name (exclusive create)
    names/<pool name>          which run holds a name (exclusive create)
    runs/<run>/generation      generation number and wall time of the last create (written before each create)
    runs/<run>/tombstone.json  how the run ended (exclusive create, before any delete it implies; kept)

``status.json`` and a rotated ``log.jsonl`` are diagnostics the manager never reads.
The API is used only for what the manager's Role allows: create a Job, get or
delete a Job by its pool name, and get or update one Lease.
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
from .spec import (ANNOTATION, CEILING, DIGEST_ANNOTATION, DNS_LABEL, DNS_SUBDOMAIN, GENERATION_ANNOTATION,
                   MANAGED_BY, MAX_SPEC_BYTES, RUN_ID, Caps, Policy, Refused, RunSpec, fold, load_json_bytes,
                   parse_spec, prepare_job, quantity, scrub, under)

PASS_SECONDS = 30
LEASE_SECONDS = 60
SKEW_MARGIN_SECONDS = 10           # leadership is assumed lost this long before the Lease could expire
MUTATION_BUDGET_SECONDS = 15       # a write, create or delete needs this much assured leadership left
CREATE_SPACING_SECONDS = 60        # at least this long between two creates of one run
HALTED_RETENTION_SECONDS = 6 * 3600
UNDER_READY_SECONDS = 15 * 60
MAX_OPEN_RUNS = 16
MAX_RECORDED_RUNS = 4096
MAX_INBOX_ENTRIES = 64
MAX_ACCEPTED_BYTES = MAX_SPEC_BYTES + 4096
MAX_SMALL_BYTES = 4096
LOG_BYTES = 1024 * 1024
LOG_FILES = 3
TRANSPORT_ERRORS = (OSError, TimeoutError, http.client.HTTPException)   # urllib's URLError is an OSError


class LostLeadership(Exception):
    """Leadership is not assured: the pass stops before any write, create or delete."""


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


def dumps(data) -> bytes:
    return (json.dumps(data, indent=1, sort_keys=True, default=str) + '\n').encode()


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


def _write_temp(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}')
    with open(tmp, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return tmp


def write_atomic(path: Path, data: bytes) -> None:
    """Replace a file atomically."""
    tmp = _write_temp(path, data)
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def create_exclusive(path: Path, data: bytes) -> bool:
    """Create a file atomically, only if it does not exist. False if it already exists."""
    tmp = _write_temp(path, data)
    try:
        os.link(tmp, path)
        _fsync_dir(path.parent)
        return True
    except FileExistsError:
        return False
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def read_limited(path: Path, limit: int) -> bytes:
    """Read a regular file without following a final symlink; refuse anything larger than ``limit``."""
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


def read_json_file(path: Path, limit: int):
    """A small JSON file: (value, None), (None, 'missing') or (None, 'invalid')."""
    try:
        return load_json_bytes(read_limited(path, limit), limit), None
    except FileNotFoundError:
        return None, 'missing'
    except (OSError, ValueError, Refused):
        return None, 'invalid'


# ----- job facts -----

def job_condition(job: dict, kind: str):
    status = job.get('status') if isinstance(job.get('status'), dict) else {}
    conditions = status.get('conditions')
    for condition in conditions if isinstance(conditions, list) else []:
        if isinstance(condition, dict) and condition.get('type') == kind and condition.get('status') == 'True':
            return condition
    return None


def terminal(job: dict):
    """('Complete' | 'Failed', condition) once the Job has finished, else (None, None)."""
    for kind in ('Complete', 'Failed'):
        condition = job_condition(job, kind)
        if condition is not None:
            return kind, condition
    return None, None


def deleting(job: dict) -> bool:
    return bool((job.get('metadata') or {}).get('deletionTimestamp'))


def job_load(job: dict):
    """Pods' worth of capacity a Job holds: parallelism x its own pod requests. None if unreadable."""
    try:
        spec = job['spec']
        parallelism = spec.get('parallelism', 1)
        if not isinstance(parallelism, int) or isinstance(parallelism, bool) or not 0 <= parallelism <= 1000:
            return None
        requests = spec['template']['spec']['containers'][0]['resources']['requests']
        cpu, memory = quantity(requests['cpu']), quantity(requests['memory'])
        return Caps(pods=parallelism, cpu=cpu * parallelism, memory=memory * parallelism, gpus=0)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        return None


def holds_capacity(job: dict) -> bool:
    """A Job holds pods until it has a terminal condition, and while it is being deleted.

    Relies on the Job controller adding Complete or Failed only after the Job's pods have
    terminated (it uses the interim SuccessCriteriaMet and FailureTarget conditions first).
    """
    return deleting(job) or terminal(job)[0] is None


def generation_of(job: dict):
    value = ((job.get('metadata') or {}).get('annotations') or {}).get(GENERATION_ANNOTATION)
    return int(value) if isinstance(value, str) and value.isdigit() and len(value) <= 4 else None


# ----- the manager -----

ABSENT = 'absent'
UNKNOWN = 'unknown'


class Manager:
    def __init__(self, client: KubeClient, policy: Policy, state_dir: Path, data_dir: Path, *, holder: str,
                 clock: Clock | None = None, lease_name: str | None = None, log=print, checkpoint=None):
        self.client = client
        self.policy = policy
        self.root = Path(state_dir)
        self.data = Path(data_dir)
        self.holder = holder
        self.clock = clock or Clock()
        self.echo = log
        self.checkpoint = checkpoint or (lambda point: None)
        self.lease = Leadership(client, lease_name or policy.name, holder, self.clock)
        self.mode = 'starting'
        self.skipped: set = set()
        self.future_seen: dict = {}       # run -> monotonic time a future last_create was first seen
        self.under_ready: dict = {}       # run -> monotonic time ready < slots was first seen
        self.jobs: dict = {}
        self.runs: dict = {}

    def now(self) -> float:
        return self.clock.wall()

    # ----- diagnostics -----
    def log(self, event: str, **fields) -> None:
        entry = json.dumps({'time': iso(self.now()), 'event': event, 'holder': self.holder, **fields},
                           sort_keys=True, default=str)
        self.echo(entry)
        path = self.root / 'log.jsonl'
        try:
            if path.exists() and path.stat().st_size > LOG_BYTES:
                for index in range(LOG_FILES - 1, 0, -1):
                    older = self.root / f'log.jsonl.{index}'
                    newer = path if index == 1 else self.root / f'log.jsonl.{index - 1}'
                    if newer.exists():
                        os.replace(newer, older)
            with open(path, 'a') as handle:
                handle.write(entry + '\n')
        except OSError:
            pass

    # ----- files -----
    def run_dir(self, run_id: str) -> Path:
        return self.root / 'runs' / run_id

    def tombstone(self, run_id: str):
        value, problem = read_json_file(self.run_dir(run_id) / 'tombstone.json', MAX_SMALL_BYTES)
        return value if problem is None else ({'outcome': 'unreadable'} if problem == 'invalid' else None)

    def write_tombstone(self, run: dict, outcome: str, reason: str | None = None) -> None:
        self.lease.before_mutation()
        record = {'run_id': run['run_id'], 'outcome': outcome, 'reason': scrub(reason, self.policy.deny_words)
                  if reason else None, 'time': iso(self.now()), 'pool': run.get('pool')}
        if create_exclusive(self.run_dir(run['run_id']) / 'tombstone.json', dumps(record)):
            self.log('TOMBSTONE', run=run['run_id'], outcome=outcome, reason=record['reason'])
        run['tombstone'] = self.tombstone(run['run_id']) or record
        self.checkpoint('tombstoned')

    def read_generation(self, run_id: str):
        value, problem = read_json_file(self.run_dir(run_id) / 'generation', MAX_SMALL_BYTES)
        if problem == 'missing':
            return {'generation': 0, 'last_create': None}
        if (problem is not None or not isinstance(value, dict) or not isinstance(value.get('generation'), int)
                or isinstance(value.get('generation'), bool) or not 0 <= value['generation'] <= 10000
                or not (value.get('last_create') is None or isinstance(value.get('last_create'), (int, float)))):
            return None
        return value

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

    # ----- one pass -----
    def run_once(self) -> None:
        marker, problem = read_json_file(self.root / 'INITIALIZED.json', MAX_SMALL_BYTES)
        if problem or not isinstance(marker, dict) or marker.get('name') != self.policy.name:
            self.mode = 'not-initialized'
            self.write_status(reason=f'initialisation marker {problem or "is for another instance"}')
            return
        if not self.lease.ensure():
            self.mode = 'standby'
            return
        self.mode = 'running'
        try:
            self.observe()
            self.load_runs()
            self.ingest()
            for run in list(self.runs.values()):
                if run['tombstone'] is None:
                    self.reconcile(run)
            for run in list(self.runs.values()):
                if run['tombstone'] is not None:
                    self.cleanup(run)
            self.release_orphan_claims()
        finally:
            self.write_status()

    def observe(self) -> None:
        """GET every pool name. Each entry: ABSENT, UNKNOWN (the GET failed) or the Job."""
        self.jobs = {}
        for name in self.policy.pool():
            try:
                job = self.client.get_job(name)
            except (ApiError, *TRANSPORT_ERRORS):
                self.jobs[name] = UNKNOWN
                continue
            self.jobs[name] = ABSENT if job is None else (job if isinstance(job, dict) else UNKNOWN)

    def ours(self, job) -> bool:
        if not isinstance(job, dict):
            return False
        labels = (job.get('metadata') or {}).get('labels')
        return isinstance(labels, dict) and labels.get(MANAGED_BY) == self.policy.name

    def belongs(self, job, run: dict) -> bool:
        """The Job is this run's: our label, its run id and its spec digest."""
        if not self.ours(job):
            return False
        notes = (job.get('metadata') or {}).get('annotations')
        return (isinstance(notes, dict) and notes.get(f'{ANNOTATION}/run') == run['run_id']
                and notes.get(DIGEST_ANNOTATION) == run['digest'] and generation_of(job) is not None)

    def in_use(self) -> Caps | None:
        """Capacity held by our Jobs, read from the objects. None if it cannot be known this pass."""
        pods, cpu, memory = 0, Decimal(0), Decimal(0)
        for job in self.jobs.values():
            if job == UNKNOWN:
                return None
            if job == ABSENT or not self.ours(job) or not holds_capacity(job):
                continue
            load = job_load(job)
            if load is None:
                return None
            pods, cpu, memory = pods + load.pods, cpu + load.cpu, memory + load.memory
        return Caps(pods=pods, cpu=cpu, memory=memory, gpus=0)

    def load_runs(self) -> None:
        """Open runs (accepted, no tombstone) and closed runs that still hold a name."""
        self.runs = {}
        claims = {}
        for name in self.policy.pool():
            value = self.read_claim(name)
            if value:
                claims[value] = name
        root = self.root / 'runs'
        try:
            entries = sorted(root.iterdir()) if root.is_dir() else []
        except OSError:
            entries = []
        for directory in entries[:MAX_RECORDED_RUNS]:
            run_id = directory.name
            if not RUN_ID.fullmatch(run_id):
                continue
            tomb = self.tombstone(run_id)
            if tomb is not None and run_id not in claims:
                continue
            accepted, problem = read_json_file(directory / 'accepted.json', MAX_ACCEPTED_BYTES)
            run = {'run_id': run_id, 'tombstone': tomb, 'held': None, 'spec': None, 'digest': None,
                   'pool': claims.get(run_id)}
            if problem or not isinstance(accepted, dict) or accepted.get('run_id') != run_id:
                if tomb is None and problem != 'missing':
                    run['held'] = 'accepted record unreadable or invalid'
                elif tomb is None:
                    continue   # a directory without an accepted record: not a run
            else:
                run['digest'] = accepted.get('digest')
                if accepted.get('pool') != run['pool']:
                    run['held'] = 'name claim does not match the accepted record'
                    run['pool'] = run['pool'] or accepted.get('pool')
                spec, errors = parse_spec(accepted.get('spec'), self.policy)
                if spec is None or spec.digest != run['digest']:
                    run['refused'] = 'accepted spec no longer valid under this instance'
                run['spec'] = spec
            self.runs[run_id] = run

    def read_claim(self, name: str):
        try:
            data = read_limited(self.root / 'names' / name, 128).decode('ascii').strip()
        except (OSError, ValueError, UnicodeDecodeError):
            return None
        return data if RUN_ID.fullmatch(data) else None

    # ----- inbox -----
    def ingest(self) -> None:
        inbox = self.root / 'inbox'
        try:
            entries = sorted(inbox.iterdir()) if inbox.is_dir() and not inbox.is_symlink() else []
        except OSError:
            return
        for path in entries[:MAX_INBOX_ENTRIES]:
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
            self.accept(path, raw, spec)

    def accept(self, path: Path, raw: dict, spec: RunSpec) -> None:
        directory = self.run_dir(spec.run_id)
        existing, problem = read_json_file(directory / 'accepted.json', MAX_ACCEPTED_BYTES)
        if problem is None:
            if isinstance(existing, dict) and existing.get('digest') == spec.digest:
                self.remove_entry(path)   # accepted before an interruption; the inbox copy was left behind
                self.log('ACCEPT_CONFIRMED', run=spec.run_id)
            else:
                self.refuse_file(path, spec.run_id, ['a run with this run_id already exists'])
            return
        if problem == 'invalid' or (directory / 'tombstone.json').exists():
            self.refuse_file(path, spec.run_id, ['a run with this run_id already exists'])
            return
        open_runs = sum(1 for r in self.runs.values() if r['tombstone'] is None)
        if open_runs >= MAX_OPEN_RUNS:
            self.refuse_file(path, spec.run_id, [f'at most {MAX_OPEN_RUNS} runs may be open'])
            return
        recorded = sum(1 for _ in (self.root / 'runs').iterdir()) if (self.root / 'runs').is_dir() else 0
        if recorded >= MAX_RECORDED_RUNS:
            self.refuse_file(path, spec.run_id, ['the run record limit is reached'])
            return
        pool = self.claim_name(spec.run_id)
        if pool is None:
            return   # no free name this pass; the spec stays in the inbox
        self.lease.before_mutation()
        record = {'version': 1, 'run_id': spec.run_id, 'digest': spec.digest, 'pool': pool, 'spec': raw,
                  'accepted_at': iso(self.now())}
        if not create_exclusive(directory / 'accepted.json', dumps(record)):
            return   # another manager accepted it first; the next pass confirms
        self.log('ACCEPT', run=spec.run_id, pool=pool, slots=spec.slots, digest=spec.digest)
        self.checkpoint('accepted')
        self.remove_entry(path)
        self.runs[spec.run_id] = {'run_id': spec.run_id, 'tombstone': None, 'held': None, 'spec': spec,
                                  'digest': spec.digest, 'pool': pool}

    def claim_name(self, run_id: str):
        """This run's existing claim, or a new exclusive claim on a name that is free in the API."""
        for name in self.policy.pool():
            if self.read_claim(name) == run_id:
                return name
        for name in self.policy.pool():
            if self.jobs.get(name) != ABSENT or (self.root / 'names' / name).exists():
                continue
            self.lease.before_mutation()
            if create_exclusive(self.root / 'names' / name, run_id.encode() + b'\n'):
                self.log('CLAIM', run=run_id, pool=name)
                self.checkpoint('claimed')
                return name
        return None

    def remove_entry(self, path: Path) -> None:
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
        target = self.root / 'refused' / f'{label or "entry"}-{stamp}-{secrets.token_hex(2)}'
        try:
            write_atomic(target.with_suffix('.json'), dumps(record))
            (self.root / 'refused' / 'entries').mkdir(parents=True, exist_ok=True)
            os.rename(path, self.root / 'refused' / 'entries' / target.name)
        except OSError:
            self.skipped.add(path.name)
        self.log('REFUSE_SPEC', file=record['file'], reasons=record['reasons'])

    # ----- open runs -----
    def reconcile(self, run: dict) -> None:
        run_id, pool, spec = run['run_id'], run['pool'], run['spec']
        if run['held'] or pool is None:
            run['held'] = run['held'] or 'no name claim'
            return
        job = self.jobs.get(pool, UNKNOWN)
        if job == UNKNOWN:
            return
        if job != ABSENT and not self.belongs(job, run):
            run['held'] = 'a foreign object holds this run\'s name'
            self.log('REFUSED', run=run_id, pool=pool, reason=run['held'])
            return
        done = spec is not None and self.data_exists(spec.done_marker)
        if self.control(run_id, 'STOP'):
            self.write_tombstone(run, 'stopped', 'STOP requested')
            return self.delete_now(run)
        if job == ABSENT:
            if done:
                return self.write_tombstone(run, 'done', 'completion marker')
            return self.maybe_create(run)
        if deleting(job):
            return
        kind, condition = terminal(job)
        if kind is None:
            return   # running: the Job controller keeps its pods alive
        reason = str(condition.get('reason') or '')[:100]
        if kind == 'Complete' or done:
            self.write_tombstone(run, 'done', 'Job complete' if kind == 'Complete' else 'completion marker')
            return self.delete_now(run)
        if reason == 'DeadlineExceeded':
            if spec is None:
                return self.write_tombstone(run, 'halted', 'deadline reached; the accepted spec no longer validates')
            if generation_of(job) >= spec.max_generations:
                return self.write_tombstone(run, 'halted', 'generations exhausted')
            if self.paused(run):
                return
            return self.delete_now(run)   # the next generation follows once the Job is gone
        message = str(condition.get('message') or '')[:200]
        self.write_tombstone(run, 'halted', f'{reason}: {message}' if message else reason)

    def paused(self, run: dict) -> bool:
        spec = run['spec']
        return ((self.root / 'PAUSE').exists() or self.control(run['run_id'], 'PAUSE')
                or (spec is not None and self.data_exists(spec.pause_marker)))

    def maybe_create(self, run: dict) -> None:
        run_id, spec = run['run_id'], run['spec']
        if spec is None or run.get('refused') or self.paused(run):
            return
        state = self.read_generation(run_id)
        if state is None:
            run['held'] = 'generation record unreadable or invalid'
            return
        if state['generation'] >= spec.max_generations:
            return self.write_tombstone(run, 'halted', 'generations exhausted')
        if not self.spaced(run_id, state.get('last_create')):
            return
        used = self.in_use()
        if used is None:
            return
        after = Caps(pods=used.pods + spec.slots, cpu=used.cpu + spec.cpu * spec.slots,
                     memory=used.memory + spec.memory * spec.slots, gpus=0)
        if after.exceeds(self.policy.caps):
            run['waiting'] = 'capacity'
            return
        self.create(run, state['generation'] + 1)

    def spaced(self, run_id: str, last) -> bool:
        if last is None:
            return True
        now = self.now()
        if last > now:   # a recorded time in the future: measure the spacing from now, on the monotonic clock
            first = self.future_seen.setdefault(run_id, self.clock.monotonic())
            return self.clock.monotonic() - first >= CREATE_SPACING_SECONDS
        self.future_seen.pop(run_id, None)
        return now - last >= CREATE_SPACING_SECONDS

    def create(self, run: dict, generation: int) -> None:
        run_id, pool, spec = run['run_id'], run['pool'], run['spec']
        try:
            data = prepare_job(spec, self.policy, generation=generation, name=pool, holder=self.holder)
        except Refused as refusal:
            reasons = [scrub(r, self.policy.deny_words) for r in refusal.reasons][:20]
            return self.write_tombstone(run, 'halted', 'rendered Job refused: ' + '; '.join(reasons)[:500])
        # The single place a create is issued: re-check everything that could have changed.
        if (self.tombstone(run_id) is not None or self.control(run_id, 'STOP') or self.paused(run)
                or self.data_exists(spec.done_marker)):
            return
        self.lease.before_mutation()
        current = self.read_generation(run_id)
        if current is None or current['generation'] >= generation:
            return
        write_atomic(self.run_dir(run_id) / 'generation',
                     dumps({'generation': generation, 'last_create': self.now()}))
        self.checkpoint('generation-written')
        self.lease.before_mutation()
        try:
            created = self.client.create_job(data)
        except ApiError as error:
            if error.status == 409:
                return self.adopt(run, generation)
            self.log('CREATE_FAILED', run=run_id, pool=pool, generation=generation, status=error.status,
                     reason=error.reason)
            return
        except TRANSPORT_ERRORS as error:
            self.log('CREATE_UNCONFIRMED', run=run_id, pool=pool, generation=generation, error=type(error).__name__)
            return
        self.checkpoint('created')
        self.log('CREATE', run=run_id, pool=pool, generation=generation,
                 uid=((created or {}).get('metadata') or {}).get('uid') if isinstance(created, dict) else None)
        if isinstance(created, dict) and self.belongs(created, run):
            self.jobs[pool] = created
        else:
            self.jobs[pool] = UNKNOWN   # counted conservatively: no more creates this pass

    def adopt(self, run: dict, generation: int) -> None:
        pool = run['pool']
        try:
            job = self.client.get_job(pool)
        except (ApiError, *TRANSPORT_ERRORS):
            self.jobs[pool] = UNKNOWN
            return
        if job is not None and self.belongs(job, run) and generation_of(job) == generation:
            self.jobs[pool] = job
            self.log('ADOPT', run=run['run_id'], pool=pool, generation=generation)
            return
        self.jobs[pool] = job if job is not None else UNKNOWN
        self.log('REFUSED', run=run['run_id'], pool=pool, generation=generation,
                 reason='the existing Job is not this generation of this run')

    # ----- deletes -----
    def delete_now(self, run: dict) -> None:
        """Delete the run's Job if it is still there, fenced by its UID. The single place a delete is issued."""
        pool = run['pool']
        job = self.jobs.get(pool, UNKNOWN)
        if not isinstance(job, dict) or deleting(job) or not self.belongs(job, run):
            return
        uid = (job.get('metadata') or {}).get('uid')
        if not isinstance(uid, str) or not uid:
            return
        self.lease.before_mutation()
        try:
            self.client.delete_job(pool, uid)
        except ApiError as error:
            self.jobs[pool] = UNKNOWN   # the outcome is unknown until the next GET
            self.log('DELETE_FAILED', run=run['run_id'], pool=pool, status=error.status, reason=error.reason)
            return
        except TRANSPORT_ERRORS as error:
            self.jobs[pool] = UNKNOWN
            self.log('DELETE_UNCONFIRMED', run=run['run_id'], pool=pool, error=type(error).__name__)
            return
        self.log('DELETE', run=run['run_id'], pool=pool, uid=uid, generation=generation_of(job))
        self.jobs[pool] = UNKNOWN   # being deleted: still counted until the next pass sees it gone

    def cleanup(self, run: dict) -> None:
        """A closed run that still holds a name: delete its Job (after retention if halted), then free the name."""
        pool = run['pool']
        if pool is None:
            return
        job = self.jobs.get(pool, UNKNOWN)
        if job == UNKNOWN:
            return
        if job == ABSENT or not self.belongs(job, run):
            if job != ABSENT:
                self.log('REFUSED', run=run['run_id'], pool=pool, reason='a foreign object holds a released name')
            self.lease.before_mutation()
            try:
                (self.root / 'names' / pool).unlink()
                self.log('RELEASE', run=run['run_id'], pool=pool)
            except FileNotFoundError:
                pass
            return
        if deleting(job):
            return
        outcome = (run['tombstone'] or {}).get('outcome')
        kind, condition = terminal(job)
        if outcome == 'halted' and kind == 'Failed':
            failed_at = parse_iso(condition.get('lastTransitionTime'))
            if failed_at is not None and self.now() - failed_at < HALTED_RETENTION_SECONDS:
                return   # kept for inspection; the condition's own time decides
        if outcome == 'halted' and kind is None:
            return   # cannot happen through this manager; never delete a running Job of a halted run
        self.delete_now(run)

    def release_orphan_claims(self) -> None:
        """A claim whose run was never accepted (interrupted acceptance, inbox file gone) is freed after an hour."""
        for name in self.policy.pool():
            claim = self.read_claim(name)
            if not claim or claim in self.runs or (self.run_dir(claim) / 'accepted.json').exists():
                continue
            if (self.root / 'inbox' / f'{claim}.json').exists():
                continue
            try:
                age = self.now() - (self.root / 'names' / name).stat().st_mtime
            except OSError:
                continue
            if age > 3600 and self.jobs.get(name) == ABSENT:
                self.lease.before_mutation()
                try:
                    (self.root / 'names' / name).unlink()
                    self.log('RELEASE', run=claim, pool=name, reason='orphan claim')
                except OSError:
                    pass

    # ----- status -----
    def write_status(self, reason: str | None = None) -> None:
        body = {'time': iso(self.now()), 'holder': self.holder, 'mode': self.mode, 'reason': reason}
        if self.mode == 'running':
            used = self.in_use()
            body['in_use'] = None if used is None else {'pods': used.pods, 'cpu': str(used.cpu),
                                                        'memory_bytes': str(used.memory)}
            body['caps'] = {'pods': self.policy.caps.pods, 'cpu': str(self.policy.caps.cpu),
                            'memory_bytes': str(self.policy.caps.memory), 'gpus': self.policy.caps.gpus}
            body['paused'] = (self.root / 'PAUSE').exists()
            runs = {}
            for run_id, run in self.runs.items():
                job = self.jobs.get(run['pool']) if run['pool'] else None
                entry = {'pool': run['pool'], 'tombstone': run['tombstone'], 'held': run['held'],
                         'refused': run.get('refused'), 'waiting': run.get('waiting')}
                if isinstance(job, dict) and self.belongs(job, run):
                    status = job.get('status') if isinstance(job.get('status'), dict) else {}
                    entry['job'] = {key: status.get(key) for key in ('active', 'ready', 'succeeded', 'failed',
                                                                     'completedIndexes', 'failedIndexes')}
                    entry['job'].update(generation=generation_of(job), deleting=deleting(job),
                                        terminal=terminal(job)[0])
                    slots = run['spec'].slots if run['spec'] else None
                    short = slots is not None and terminal(job)[0] is None and (status.get('ready') or 0) < slots
                    if short:
                        first = self.under_ready.setdefault(run_id, self.clock.monotonic())
                        entry['under_ready'] = self.clock.monotonic() - first > UNDER_READY_SECONDS
                    else:
                        self.under_ready.pop(run_id, None)
                else:
                    entry['job'] = None if job in (None, ABSENT) else ('unknown' if job == UNKNOWN else 'foreign')
                runs[run_id] = entry
            body['runs'] = runs
        try:
            write_atomic(self.root / 'status.json', dumps(body))
        except OSError:
            pass


# ----- leadership -----

class Leadership:
    """A Lease held with a conservative, monotonic deadline.

    Every renewal or takeover is an update carrying the resourceVersion that was read: a conflict
    means "not leader this pass". A standby takes the Lease only after seeing it unchanged for a
    full term plus a margin on its own monotonic clock, so wall-clock skew cannot make it act early.
    """

    def __init__(self, client: KubeClient, name: str, holder: str, clock: Clock):
        self.client, self.name, self.holder, self.clock = client, name, holder, clock
        self.leading = False
        self.deadline = 0.0
        self.observed = None

    def ensure(self) -> bool:
        sent = self.clock.monotonic()
        try:
            lease = self.client.get_lease(self.name)
        except (ApiError, *TRANSPORT_ERRORS):
            return self._lost()
        if not isinstance(lease, dict) or not isinstance(lease.get('metadata'), dict):
            return self._lost()
        spec = lease.get('spec') if isinstance(lease.get('spec'), dict) else {}
        lease['spec'] = spec
        holder = spec.get('holderIdentity')
        duration = spec.get('leaseDurationSeconds')
        duration = max(duration if isinstance(duration, int) and not isinstance(duration, bool) else 0, LEASE_SECONDS)
        wall = iso(self.clock.wall())
        if holder == self.holder:
            spec['renewTime'] = wall
        else:
            self.leading = False
            if holder:
                key = (holder, spec.get('renewTime'), lease['metadata'].get('resourceVersion'))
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
            if error.status == 409:   # someone else wrote the Lease since we read it
                self.leading = False
                return False
            return self._lost()
        except TRANSPORT_ERRORS:
            return self._lost()
        self.leading = True
        self.deadline = sent + duration - SKEW_MARGIN_SECONDS
        return self.assured()

    def _lost(self) -> bool:
        if not self.assured():
            self.leading = False
        return False

    def assured(self) -> bool:
        return self.leading and self.clock.monotonic() + MUTATION_BUDGET_SECONDS <= self.deadline

    def before_mutation(self) -> None:
        """Called immediately before every file write, create and delete."""
        if self.assured():
            return
        if not self.leading or not self.ensure():
            raise LostLeadership('leadership not assured')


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


def initialize(state: Path, name: str, now: float) -> None:
    for sub in ('inbox', 'runs', 'names', 'control', 'refused'):
        (state / sub).mkdir(parents=True, exist_ok=True)
    if not create_exclusive(state / 'INITIALIZED.json', dumps({'name': name, 'time': iso(now), 'version': 4})):
        raise SystemExit('already initialised')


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
        initialize(Path(args.state), args.name, time.time())
        print(json.dumps({'event': 'INITIALIZED', 'name': args.name}))
        return 0
    policy = build_policy(args)
    client = KubeClient.in_cluster(args.namespace)
    holder = f'{os.environ.get("HOSTNAME", "manager")[:40]}-{secrets.token_hex(4)}'
    manager = Manager(client, policy, Path(args.state), Path(args.data), holder=holder)
    while True:
        try:
            manager.run_once()
        except LostLeadership:
            manager.log('NOT_LEADER', detail='leadership not assured; the pass stopped before any change')
        except Exception as error:   # the next pass starts again from the API and the files
            manager.log('PASS_ERROR', error=type(error).__name__)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
