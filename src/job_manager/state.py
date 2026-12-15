"""The manager's durable state document, the facts it reads from Jobs, and small helpers.

The state document lives in one annotation of the manager's Lease and is
written only by compare-and-swap. It is checked strictly on every read: a
document that fails any check holds the whole instance (no creates, no deletes)
until an operator repairs it.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import stat
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .spec import ANNOTATION, CEILING, GENERATION_BOUNDS, NONE, POD_CEILING, RUN_ID, Caps, Policy, byte_count, milli_cpu

STATE_KEY = f'{ANNOTATION}/state'
STATE_MAX_BYTES = 64 * 1024
MAX_OPEN_RUNS = 16
MAX_CLOSED_RUNS = 512
MAX_POSTS = 3                      # creates of one generation before the run halts
MAX_OUTCOME = 160
PHASES = ('waiting', 'creating', 'live', 'deleting', 'closing')
ENTRY_KEYS = {'name', 'digest', 'phase', 'gen', 'posts', 'max_gen', 'slots', 'mcpu', 'memory', 'outcome', 'seq'}
OUTCOMES = ('done', 'stopped', 'halted')
TRANSPORT_ERRORS = (OSError, TimeoutError, http.client.HTTPException)   # urllib's URLError is an OSError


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


def is_int(value, low, high) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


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


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}')
    with open(tmp, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# ----- facts read from a Job object -----

def condition(job: dict, kind: str):
    status = job.get('status') if isinstance(job.get('status'), dict) else {}
    conditions = status.get('conditions')
    for entry in conditions if isinstance(conditions, list) else []:
        if isinstance(entry, dict) and entry.get('type') == kind and entry.get('status') == 'True':
            return entry
    return None


def terminal(job: dict):
    """('Complete' | 'Failed', condition) once the Job has finished, else (None, None)."""
    for kind in ('Complete', 'Failed'):
        found = condition(job, kind)
        if found is not None:
            return kind, found
    return None, None


def deleting(job: dict) -> bool:
    return bool(job['metadata'].get('deletionTimestamp'))


def holds_capacity(job: dict) -> bool:
    """A Job holds pods until it has a terminal condition, and while it is being deleted. The Job
    controller adds Complete or Failed only after the Job's pods have terminated."""
    return deleting(job) or terminal(job)[0] is None


def job_load(job: dict):
    """Capacity a Job holds: parallelism x its own pod requests. None if unreadable."""
    try:
        parallelism = job['spec'].get('parallelism', 1)
        if not is_int(parallelism, 0, 1000):
            return None
        requests = job['spec']['template']['spec']['containers'][0]['resources']['requests']
        return Caps(parallelism, parallelism * milli_cpu(requests['cpu']), parallelism * byte_count(requests['memory']))
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        return None


# ----- the state document -----

def empty_state() -> dict:
    return {'v': 1, 'rev': 0, 'open': {}, 'closed': []}


def entry_size(entry: dict) -> Caps:
    return Caps(entry['slots'], entry['slots'] * entry['mcpu'], entry['slots'] * entry['memory'])


def _valid_outcome(value) -> bool:
    return (isinstance(value, str) and len(value) <= MAX_OUTCOME and value.isascii() and value.isprintable()
            and value.split(':')[0] in OUTCOMES)


def check_state(doc, policy: Policy) -> bool:
    """Strict checks of the state document. Anything else holds the whole instance."""
    if not isinstance(doc, dict) or set(doc) != {'v', 'rev', 'open', 'closed'} or doc['v'] != 1:
        return False
    runs, closed = doc['open'], doc['closed']
    if (not is_int(doc['rev'], 0, 2 ** 53) or not isinstance(runs, dict) or len(runs) > MAX_OPEN_RUNS
            or not isinstance(closed, list) or len(closed) > MAX_CLOSED_RUNS):
        return False
    pool, names = set(policy.pool()), set()
    for run_id, e in runs.items():
        if not RUN_ID.fullmatch(run_id) or not isinstance(e, dict) or set(e) != ENTRY_KEYS:
            return False
        if e['name'] not in pool or e['name'] in names or e['phase'] not in PHASES:
            return False
        names.add(e['name'])
        if not (isinstance(e['digest'], str) and re.fullmatch(r'[0-9a-f]{64}', e['digest'])
                and is_int(e['max_gen'], 1, GENERATION_BOUNDS[1]) and is_int(e['gen'], 0, e['max_gen'])
                and is_int(e['posts'], 0, MAX_POSTS) and is_int(e['slots'], 1, CEILING.pods)
                and is_int(e['mcpu'], 1, POD_CEILING.mcpu) and is_int(e['memory'], 1, POD_CEILING.memory)
                and is_int(e['seq'], 0, 2 ** 53)):
            return False
        if (e['phase'] == 'waiting' and e['gen'] != 0) or (e['phase'] in ('creating', 'live', 'deleting') and e['gen'] < 1):
            return False
        if (e['phase'] == 'closing') != (e['outcome'] is not None):
            return False
        if e['outcome'] is not None and not _valid_outcome(e['outcome']):
            return False
    ids = set()
    for item in closed:
        if (not isinstance(item, list) or len(item) != 3 or not isinstance(item[0], str) or not RUN_ID.fullmatch(item[0])
                or item[1] not in OUTCOMES or not isinstance(item[2], str) or not re.fullmatch(r'\d{4}-\d\d-\d\d', item[2])
                or item[0] in ids or item[0] in runs):
            return False
        ids.add(item[0])
    return True


def encode_state(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, separators=(',', ':'))


def usage_of(runs: dict, observations: dict, owned) -> tuple:
    """Capacity held: every reservation, every foreign Job, and every unknown as occupied.

    ``owned(job, run_id, entry)`` is the identity test. Returns (Caps, blocked): blocked when an
    unreserved name could not be read or a foreign Job's size cannot be read.
    """
    total, blocked = NONE, False
    owners = {e['name']: (run_id, e) for run_id, e in runs.items()}
    for e in runs.values():
        o = observations.get(e['name'], 'unknown')
        if e['phase'] in ('creating', 'live', 'deleting') or (
                e['phase'] == 'closing' and (o == 'unknown' or (isinstance(o, dict) and holds_capacity(o)))):
            total = total.plus(entry_size(e))
    for name, o in observations.items():
        if o == 'unknown':
            blocked = blocked or name not in owners
        elif isinstance(o, dict) and not (name in owners and owned(o, *owners[name])) and holds_capacity(o):
            load = job_load(o)
            blocked = blocked or load is None
            total = total.plus(load or NONE)
    return total, blocked
