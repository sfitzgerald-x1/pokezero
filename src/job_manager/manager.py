"""Reconcile loop: keep each declared run's slots alive until its completion marker.

State lives in files under the state directory (one ``state.json`` per run,
written atomically, plus an append-only journal). The Kubernetes API is used
only for the requests the manager's Role allows: create a Job, get or delete a
Job by its pool name, and get or update one Lease.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import time
import urllib.error
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .kube import ApiError, KubeClient
from .spec import (ANNOTATION, CEILING, MANAGED_BY, Caps, Policy, RunSpec, check_rendered, parse_spec, quantity,
                   render_job)

PASS_SECONDS = 30
LEASE_SECONDS = 60
BACKOFF_BASE_SECONDS = 60
BACKOFF_MAX_SECONDS = 1800
RESUBMIT_DELAY_SECONDS = 60
QUICK_END_SECONDS = 900
QUICK_END_LIMIT = 3
CREATE_WINDOW_SECONDS = 600
CREATES_PER_WINDOW = 6
FOREIGN_RECHECK_SECONDS = 3600


class LostLeadership(Exception):
    """The Lease is held by someone else or could not be renewed in time."""


def iso(now: float) -> str:
    return datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def parse_iso(value: str | None) -> float | None:
    if not value:
        return None
    text = value.rstrip('Z')
    for fmt in ('%Y-%m-%dT%H:%M:%S.%f', '%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + '\n')
    os.replace(tmp, path)


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def job_condition(job: dict, kind: str) -> dict | None:
    for condition in (job.get('status') or {}).get('conditions') or []:
        if condition.get('type') == kind and condition.get('status') == 'True':
            return condition
    return None


def end_cause(job: dict) -> str | None:
    """The cause of a finished Job, or None while it is still running."""
    if job_condition(job, 'Complete'):
        return 'succeeded'
    failed = job_condition(job, 'Failed')
    if not failed:
        return None
    reason = failed.get('reason') or ''
    message = failed.get('message') or ''
    if reason == 'DeadlineExceeded':
        return 'deadline'
    if reason == 'PodFailurePolicy':
        if 'DisruptionTarget' in message:
            return 'disruption'
        code = re.search(r'exit code (\d+)', message)
        return f'exit:{code[1]}' if code else 'failed'
    return 'failed'


class Manager:
    def __init__(self, client: KubeClient, policy: Policy, state_dir: Path, data_dir: Path, *,
                 holder: str, lease_name: str | None = None, log=print):
        self.client = client
        self.policy = policy
        self.state = Path(state_dir)
        self.data = Path(data_dir)
        self.holder = holder
        self.lease_name = lease_name or policy.name
        self.log = log
        self.leader = False
        self.last_renew = 0.0
        self.specs: dict[str, RunSpec] = {}

    # ----- journal and files -----
    def journal(self, now: float, event: str, **fields) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        line = json.dumps({'time': iso(now), 'event': event, 'holder': self.holder, **fields}, sort_keys=True, default=str)
        with open(self.state / 'journal.jsonl', 'a') as handle:
            handle.write(line + '\n')
        self.log(line)

    def run_dir(self, run_id: str) -> Path:
        return self.state / 'runs' / run_id

    def manager_state(self) -> dict:
        data = read_json(self.state / 'manager.json') or {}
        data.setdefault('creates', [])
        data.setdefault('foreign', {})
        return data

    def save_manager_state(self, data: dict) -> None:
        write_json(self.state / 'manager.json', data)

    # ----- leadership -----
    def ensure_leader(self, now: float) -> bool:
        try:
            lease = self.client.get_lease(self.lease_name)
        except (ApiError, OSError, urllib.error.URLError) as error:
            return self._renew_failed(now, error)
        spec = lease.setdefault('spec', {})
        holder = spec.get('holderIdentity')
        duration = spec.get('leaseDurationSeconds') or LEASE_SECONDS
        renewed = parse_iso(spec.get('renewTime')) or 0.0
        if holder == self.holder:
            spec['renewTime'] = iso(now)
        elif not holder or renewed + duration < now:
            if self.leader:
                raise LostLeadership('lease expired and must be re-acquired by a fresh process')
            spec.update(holderIdentity=self.holder, acquireTime=iso(now), renewTime=iso(now),
                        leaseDurationSeconds=duration, leaseTransitions=int(spec.get('leaseTransitions') or 0) + 1)
        else:
            if self.leader:
                raise LostLeadership(f'lease now held by another manager')
            return False
        try:
            self.client.update_lease(lease)
        except ApiError as error:
            if error.status == 409:
                if self.leader:
                    raise LostLeadership('lease update conflict') from None
                return False
            return self._renew_failed(now, error)
        except (OSError, urllib.error.URLError) as error:
            return self._renew_failed(now, error)
        if not self.leader:
            self.journal(now, 'LEADER', lease=self.lease_name)
        self.leader = True
        self.last_renew = now
        return True

    def _renew_failed(self, now: float, error) -> bool:
        if self.leader and now - self.last_renew >= LEASE_SECONDS * 0.75:
            raise LostLeadership(f'lease not renewed: {type(error).__name__}')
        return False

    # ----- inbox -----
    def ingest(self, now: float) -> None:
        inbox = self.state / 'inbox'
        if not inbox.is_dir():
            return
        for path in sorted(inbox.glob('*.json')):
            try:
                raw = json.loads(path.read_text())
            except (OSError, ValueError) as error:
                self._refuse_file(now, path, None, [f'unreadable JSON: {type(error).__name__}'])
                continue
            spec, errors = parse_spec(raw, self.policy)
            run_id = raw.get('run_id') if isinstance(raw, dict) else None
            if spec is not None and self.run_dir(spec.run_id).exists():
                errors, spec = ['a run with this run_id already exists'], None
            if spec is None:
                self._refuse_file(now, path, run_id, errors)
                continue
            directory = self.run_dir(spec.run_id)
            write_json(directory / 'spec.json', raw)
            state = {'run_id': spec.run_id, 'digest': spec.digest, 'accepted_at': now, 'status': 'active',
                     'outcome': None, 'avoid': [], 'slots': [
                         {'slot': i, 'attempt': 0, 'phase': 'idle', 'name': None, 'uid': None, 'created_at': None,
                          'next_at': now, 'failures': 0, 'quick_ends': 0, 'last_end': None} for i in range(spec.slots)]}
            write_json(directory / 'state.json', state)
            path.unlink()
            self.journal(now, 'ACCEPT', run=spec.run_id, slots=spec.slots, digest=spec.digest)

    def _refuse_file(self, now: float, path: Path, run_id, errors: list[str]) -> None:
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        target = self.state / 'refused' / f'{path.stem}-{stamp}.json'
        write_json(target, {'file': path.name, 'run_id': run_id if isinstance(run_id, str) else None,
                            'reasons': errors, 'time': iso(now)})
        path.unlink()
        self.journal(now, 'REFUSE_SPEC', file=path.name, reasons=errors)

    # ----- runs -----
    def load_runs(self) -> list[tuple[RunSpec, dict]]:
        runs = []
        root = self.state / 'runs'
        if not root.is_dir():
            return runs
        for directory in sorted(root.iterdir()):
            state = read_json(directory / 'state.json')
            if not state or state.get('status') == 'closed':
                continue
            spec = self.specs.get(directory.name)
            if spec is None or spec.digest != state.get('digest'):
                raw = read_json(directory / 'spec.json')
                spec, errors = parse_spec(raw, self.policy)
                if spec is None or spec.digest != state.get('digest'):
                    # The accepted spec no longer validates under this instance's rules: hold it.
                    if state.get('status') == 'active':
                        state['status'], state['outcome'] = 'draining', 'stopped'
                        state['reason'] = 'accepted spec no longer valid'
                        write_json(directory / 'state.json', state)
                    if spec is None:
                        continue
                self.specs[directory.name] = spec
            runs.append((spec, state))
        return runs

    def save_run(self, state: dict) -> None:
        write_json(self.run_dir(state['run_id']) / 'state.json', state)

    def owns(self, job: dict, run_id: str, slot: dict, uid: str | None) -> bool:
        meta = job.get('metadata') or {}
        labels = meta.get('labels') or {}
        notes = meta.get('annotations') or {}
        return (labels.get(MANAGED_BY) == self.policy.name
                and notes.get(f'{ANNOTATION}/run') == run_id
                and notes.get(f'{ANNOTATION}/slot') == str(slot['slot'])
                and notes.get(f'{ANNOTATION}/attempt') == str(slot['attempt'])
                and (uid is None or meta.get('uid') == uid))

    def marker(self, spec: RunSpec, slot: dict, kind: str) -> dict | None:
        return read_json(self.data / spec.marker_dir / f's{slot["slot"]}-a{slot["attempt"]}.{kind}.json')

    def exists(self, relative: str | None) -> bool:
        return bool(relative) and (self.data / relative).exists()

    # ----- one pass -----
    def run_once(self, now: float) -> None:
        if not self.ensure_leader(now):
            return
        self.ingest(now)
        manager = self.manager_state()
        manager['creates'] = [t for t in manager['creates'] if now - t < CREATE_WINDOW_SECONDS]
        runs = self.load_runs()
        paused = (self.state / 'PAUSE').exists()
        for spec, state in runs:
            self.reconcile_run(now, spec, state, runs, manager, paused)
        self.save_manager_state(manager)
        self.write_status(now, runs, paused)

    def reconcile_run(self, now, spec: RunSpec, state: dict, runs, manager: dict, paused: bool) -> None:
        run_id = spec.run_id
        control = self.state / 'control' / run_id
        if state['status'] == 'active':
            if (control / 'STOP').exists():
                self.drain(now, state, 'stopped')
            elif self.exists(spec.done_marker):
                self.drain(now, state, 'done')
            elif spec.max_wall_hours and now - state['accepted_at'] > spec.max_wall_hours * 3600:
                self.drain(now, state, 'expired')
        stopping = state['status'] == 'draining' and state.get('outcome') == 'stopped'
        for slot in state['slots']:
            if slot['phase'] in ('live', 'intent'):
                self.observe(now, spec, state, slot, manager, delete_running=stopping)
        blocked = paused or (control / 'PAUSE').exists() or self.exists(spec.pause_marker)
        if state['status'] == 'active' and not blocked:
            for slot in state['slots']:
                if slot['phase'] == 'idle' and slot['next_at'] <= now:
                    if slot['attempt'] >= spec.max_attempts_per_slot:
                        slot['phase'] = 'exhausted'
                        self.journal(now, 'EXHAUSTED', run=run_id, slot=slot['slot'], attempts=slot['attempt'])
                        self.halt_retries(now, state, f'slot {slot["slot"]}: attempt budget exhausted')
                        break
                    if not self.create(now, spec, state, slot, runs, manager) or state['status'] != 'active':
                        break
        if state['status'] == 'draining' and not any(s['phase'] in ('live', 'intent') for s in state['slots']):
            state['status'] = 'closed'
            write_json(self.run_dir(run_id) / f'{state["outcome"]}.json', {'time': iso(now), 'outcome': state['outcome'],
                                                                         'reason': state.get('reason')})
            self.journal(now, 'CLOSED', run=run_id, outcome=state['outcome'])
        self.save_run(state)

    def drain(self, now: float, state: dict, outcome: str, reason: str | None = None) -> None:
        state['status'], state['outcome'], state['reason'] = 'draining', outcome, reason
        self.journal(now, 'DRAIN', run=state['run_id'], outcome=outcome, reason=reason)

    def halt_retries(self, now: float, state: dict, reason: str) -> None:
        if state['status'] != 'active':
            return
        write_json(self.run_dir(state['run_id']) / 'STOPPED-RETRIES.json', {'time': iso(now), 'reason': reason,
                                                                          'slots': state['slots']})
        self.drain(now, state, 'stopped-retries', reason)

    # ----- observe a live slot -----
    def observe(self, now, spec: RunSpec, state: dict, slot: dict, manager: dict, *, delete_running: bool) -> None:
        name = slot['name']
        try:
            job = self.client.get_job(name)
        except (ApiError, OSError, urllib.error.URLError) as error:
            self.log(f'get {name} failed: {type(error).__name__}')
            return
        if slot['phase'] == 'intent':
            if job is None:
                if state['status'] == 'active':
                    self._submit(now, spec, state, slot, manager)   # the create never reached the server
                else:
                    self._release(slot)
                return
            if self.owns(job, spec.run_id, slot, None):
                slot['uid'] = job['metadata']['uid']
                slot['phase'] = 'live'
                self.journal(now, 'ADOPT', run=spec.run_id, slot=slot['slot'], attempt=slot['attempt'], name=name,
                             uid=slot['uid'])
            else:
                self._foreign(now, manager, name, spec.run_id, slot)
                slot['attempt'] -= 1
                self._release(slot)
                slot['next_at'] = now
                return
        if job is None:
            self.ended(now, spec, state, slot, 'vanished')
            return
        if not self.owns(job, spec.run_id, slot, slot['uid']):
            self._foreign(now, manager, name, spec.run_id, slot)
            self.ended(now, spec, state, slot, 'vanished')
            return
        cause = end_cause(job)
        if cause is None:
            created = slot['created_at'] or now
            if delete_running:
                cause = 'stopped'
            elif self.marker(spec, slot, 'start') is None and now - created > spec.pending_timeout_minutes * 60:
                cause = 'not-started'
            else:
                return
        if not self.delete(now, spec, slot, manager):
            return
        self.ended(now, spec, state, slot, cause)

    def delete(self, now, spec: RunSpec, slot: dict, manager: dict) -> bool:
        name, uid = slot['name'], slot['uid']
        try:
            job = self.client.get_job(name)
            if job is not None and not self.owns(job, spec.run_id, slot, uid):
                self._foreign(now, manager, name, spec.run_id, slot)
                return True
            if job is not None:
                self.client.delete_job(name, uid)
                self.journal(now, 'DELETE', run=spec.run_id, slot=slot['slot'], attempt=slot['attempt'], name=name, uid=uid)
            return True
        except ApiError as error:
            if error.status == 409:
                self._foreign(now, manager, name, spec.run_id, slot)
                return True
            self.log(f'delete {name} failed: {error.status}')
            return False
        except (OSError, urllib.error.URLError) as error:
            self.log(f'delete {name} failed: {type(error).__name__}')
            return False

    def _foreign(self, now, manager: dict, name: str, run_id: str, slot: dict) -> None:
        manager['foreign'][name] = now
        self.journal(now, 'REFUSED', name=name, run=run_id, slot=slot['slot'], attempt=slot['attempt'],
                     reason='object under this name is not the one this manager recorded')

    def _release(self, slot: dict) -> None:
        slot.update(phase='idle', name=None, uid=None)

    def ended(self, now, spec: RunSpec, state: dict, slot: dict, cause: str) -> None:
        start = self.marker(spec, slot, 'start') or {}
        exit_marker = self.marker(spec, slot, 'exit')
        if cause == 'vanished' and exit_marker is not None and isinstance(exit_marker.get('code'), int):
            # The Job was removed after it finished (for example by its time-to-live); its exit marker says how.
            cause = 'succeeded' if exit_marker['code'] == 0 else f'exit:{exit_marker["code"]}'
        began = parse_iso(start.get('time')) or slot['created_at'] or now
        duration = max(0.0, now - began)
        node = start.get('node')
        if node and (cause in ('disruption', 'vanished') or (exit_marker is None and cause not in ('succeeded', 'stopped', 'deadline'))):
            if node not in state['avoid']:
                state['avoid'].append(node)
        slot['last_end'] = {'attempt': slot['attempt'], 'cause': cause, 'node': node, 'seconds': round(duration),
                            'exit': (exit_marker or {}).get('code'), 'signal': (exit_marker or {}).get('signal') or None}
        self.journal(now, 'END', run=spec.run_id, slot=slot['slot'], attempt=slot['attempt'], cause=cause, node=node,
                     seconds=round(duration), exit=(exit_marker or {}).get('code'))
        self._release(slot)
        if cause in ('deadline', 'succeeded', 'stopped'):
            slot['failures'] = 0
            delay = 0 if cause == 'deadline' else RESUBMIT_DELAY_SECONDS
        elif cause == 'disruption':
            delay = RESUBMIT_DELAY_SECONDS
        else:
            slot['failures'] += 1
            delay = min(BACKOFF_BASE_SECONDS * 2 ** (slot['failures'] - 1), BACKOFF_MAX_SECONDS)
        slot['next_at'] = now + delay
        slot['quick_ends'] = slot['quick_ends'] + 1 if duration < QUICK_END_SECONDS and cause != 'stopped' else 0
        if slot['quick_ends'] >= QUICK_END_LIMIT:
            self.halt_retries(now, state, f'slot {slot["slot"]}: {QUICK_END_LIMIT} consecutive attempts ended within '
                                          f'{QUICK_END_SECONDS} s')

    # ----- create -----
    def live_totals(self, runs) -> Caps:
        pods, cpu, memory = 0, Decimal(0), Decimal(0)
        for spec, state in runs:
            for slot in state['slots']:
                if slot['phase'] in ('live', 'intent'):
                    pods, cpu, memory = pods + 1, cpu + spec.cpu, memory + spec.memory
        return Caps(pods=pods, cpu=cpu, memory=memory, gpus=0)

    def free_name(self, now, runs, manager: dict) -> str | None:
        used = {s['name'] for _, state in runs for s in state['slots'] if s['name']}
        for name in self.policy.pool():
            if name in used:
                continue
            since = manager['foreign'].get(name)
            if since is not None:
                if now - since < FOREIGN_RECHECK_SECONDS:
                    continue
                try:
                    if self.client.get_job(name) is not None:
                        manager['foreign'][name] = now
                        continue
                except (ApiError, OSError, urllib.error.URLError):
                    continue
                del manager['foreign'][name]
            return name
        return None

    def create(self, now, spec: RunSpec, state: dict, slot: dict, runs, manager: dict) -> bool:
        """Start the next attempt of one slot. False means stop creating this pass."""
        total = self.live_totals(runs)
        after = Caps(pods=total.pods + 1, cpu=total.cpu + spec.cpu, memory=total.memory + spec.memory, gpus=0)
        if after.exceeds(self.policy.caps):
            return False
        if len(manager['creates']) >= CREATES_PER_WINDOW:
            return False
        name = self.free_name(now, runs, manager)
        if name is None:
            return False
        slot['attempt'] += 1
        slot.update(phase='intent', name=name, uid=None, created_at=now)
        self.save_run(state)
        self.journal(now, 'INTENT', run=spec.run_id, slot=slot['slot'], attempt=slot['attempt'], name=name)
        return self._submit(now, spec, state, slot, manager)

    def _submit(self, now, spec: RunSpec, state: dict, slot: dict, manager: dict) -> bool:
        job = render_job(spec, self.policy, slot=slot['slot'], attempt=slot['attempt'], name=slot['name'],
                         holder=self.holder, avoid=list(state['avoid']))
        errors = check_rendered(job, self.policy)
        if errors:
            slot['attempt'] -= 1
            self._release(slot)
            self.halt_retries(now, state, '; '.join(errors))
            return True
        manager['creates'].append(now)
        try:
            created = self.client.create_job(job)
        except ApiError as error:
            if error.status == 409:
                existing = None
                try:
                    existing = self.client.get_job(slot['name'])
                except (ApiError, OSError, urllib.error.URLError):
                    return False   # stays an intent; resolved next pass
                if existing is not None and self.owns(existing, spec.run_id, slot, None):
                    slot.update(phase='live', uid=existing['metadata']['uid'])
                    self.journal(now, 'ADOPT', run=spec.run_id, slot=slot['slot'], attempt=slot['attempt'],
                                 name=slot['name'], uid=slot['uid'])
                    return True
                self._foreign(now, manager, slot['name'], spec.run_id, slot)
                slot['attempt'] -= 1
                self._release(slot)
                slot['next_at'] = now
                return True
            slot['attempt'] -= 1
            self._release(slot)
            slot['failures'] += 1
            slot['next_at'] = now + min(BACKOFF_BASE_SECONDS * 2 ** (slot['failures'] - 1), BACKOFF_MAX_SECONDS)
            self.journal(now, 'CREATE_REFUSED', run=spec.run_id, slot=slot['slot'], status=error.status,
                         reason=error.reason)
            if slot['failures'] >= QUICK_END_LIMIT:
                self.halt_retries(now, state, f'create refused {slot["failures"]} times: {error.status} {error.reason}')
            return True
        except (OSError, urllib.error.URLError) as error:
            self.log(f'create {slot["name"]} not confirmed: {type(error).__name__}')
            return False   # stays an intent; resolved next pass by name
        slot.update(phase='live', uid=(created.get('metadata') or {}).get('uid'))
        self.journal(now, 'CREATE', run=spec.run_id, slot=slot['slot'], attempt=slot['attempt'], name=slot['name'],
                     uid=slot['uid'])
        return True

    # ----- status -----
    def write_status(self, now: float, runs, paused: bool) -> None:
        total = self.live_totals(runs)
        write_json(self.state / 'status.json', {
            'time': iso(now), 'holder': self.holder, 'paused': paused,
            'live': {'pods': total.pods, 'cpu': str(total.cpu), 'memory_bytes': str(total.memory)},
            'caps': {'pods': self.policy.caps.pods, 'cpu': str(self.policy.caps.cpu),
                     'memory_bytes': str(self.policy.caps.memory), 'gpus': self.policy.caps.gpus},
            'runs': {state['run_id']: {'status': state['status'], 'outcome': state.get('outcome'),
                                       'reason': state.get('reason'), 'avoid': state['avoid'],
                                       'slots': [{k: s[k] for k in ('slot', 'attempt', 'phase', 'name', 'last_end')}
                                                 for s in state['slots']]}
                     for _, state in runs}})


def build_policy(args) -> Policy:
    caps = Caps(pods=args.max_pods, cpu=quantity(args.max_cpu), memory=quantity(args.max_memory), gpus=args.max_gpus)
    over = caps.exceeds(CEILING)
    if over:
        raise SystemExit(f'caps exceed the compiled-in ceiling in {over}; refusing to start')
    if caps.pods < 1 or caps.cpu <= 0 or caps.memory <= 0 or caps.gpus < 0:
        raise SystemExit('caps must be positive')
    if (args.data_claim is None) == (args.data_hostpath is None):
        raise SystemExit('give exactly one of --data-claim or --data-hostpath')
    words_file = Path(args.state) / 'deny-words.txt'
    try:
        words = tuple(sorted({w.strip().lower() for w in words_file.read_text().splitlines() if w.strip()}))
    except OSError:
        words = ()
    if not words:
        raise SystemExit('the deny-list file is missing or empty; refusing to start')
    return Policy(name=args.name, caps=caps, deny_words=words, data_claim=args.data_claim,
                  data_hostpath=args.data_hostpath)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='job_manager', description=__doc__.splitlines()[0])
    parser.add_argument('--name', required=True, help='instance name: Lease name and Job pool prefix')
    parser.add_argument('--state', required=True, help='writable state directory')
    parser.add_argument('--data', required=True, help='read-only mount of the shared volume root')
    parser.add_argument('--data-claim', help='the shared volume claim managed pods may mount')
    parser.add_argument('--data-hostpath', help='the shared volume host path managed pods may mount')
    parser.add_argument('--max-pods', type=int, required=True)
    parser.add_argument('--max-cpu', required=True)
    parser.add_argument('--max-memory', required=True)
    parser.add_argument('--max-gpus', type=int, default=0)
    parser.add_argument('--namespace')
    parser.add_argument('--interval', type=float, default=PASS_SECONDS)
    parser.add_argument('--once', action='store_true', help='run a single pass and exit')
    args = parser.parse_args(argv)
    policy = build_policy(args)
    client = KubeClient.in_cluster(args.namespace)
    holder = f'{os.environ.get("HOSTNAME", "manager")}-{secrets.token_hex(4)}'
    manager = Manager(client, policy, Path(args.state), Path(args.data), holder=holder)
    while True:
        try:
            manager.run_once(time.time())
        except LostLeadership as error:
            print(json.dumps({'time': iso(time.time()), 'event': 'LOST_LEADERSHIP', 'detail': str(error)}), flush=True)
            return 1
        except Exception as error:   # keep running; the next pass starts from files and the API
            print(json.dumps({'time': iso(time.time()), 'event': 'PASS_ERROR', 'error': type(error).__name__}), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    sys.exit(main())
