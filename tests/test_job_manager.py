"""Behaviour tests for the job manager against an in-process fake API server.

The fake server grants exactly the rights the manager's Role grants (create
Jobs; get and delete only the pool names; get and update one Lease) and
records every request. Each test fails at teardown if any request fell outside
those rights. Time is an injected clock; nothing sleeps except the wrapper
tests, which run the real shell wrapper.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from job_manager import manager as m
from job_manager.kube import ApiError, KubeClient
from job_manager.manager import Clock, LostLeadership, Manager, Store, build_parser, build_policy, end_cause
from job_manager.spec import (WRAPPER, Caps, Policy, Refused, fold, load_json_bytes, parse_spec, prepare_job,
                              quantity, scrub)

NAME = 'mgr'
NAMESPACE = 'ns'
TOKEN = 'test-token'
T0 = 1_800_000_000.0
JOBS = f'/apis/batch/v1/namespaces/{NAMESPACE}/jobs'
LEASE = f'/apis/coordination.k8s.io/v1/namespaces/{NAMESPACE}/leases/{NAME}'
IMAGE = 'registry.example/base@sha256:' + '0' * 64
WORD = 'forbiddenword'


class FakeClock:
    def __init__(self):
        self.wall_time, self.mono_time = T0, 1000.0

    def advance(self, seconds):
        self.wall_time += seconds
        self.mono_time += seconds

    def clock(self):
        return Clock(wall=lambda: self.wall_time, monotonic=lambda: self.mono_time)


class FakeApi:
    """Grants the manager Role's rights only, and records every request."""

    def __init__(self, pool):
        self.pool = set(pool)
        self.jobs: dict = {}
        self.lease = {'apiVersion': 'coordination.k8s.io/v1', 'kind': 'Lease',
                      'metadata': {'name': NAME, 'resourceVersion': '1'}, 'spec': {'leaseDurationSeconds': 60}}
        self.creates = 0
        self.deleted: list = []
        self.requests: list = []
        self.create_faults: list = []      # each: (status, create_anyway, body_override)
        self.before_request = None         # callable(method, path) run before handling
        self.lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, body=None):
                data = json.dumps(body if body is not None else {}).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def status(self, code, reason, message=''):
                self.reply(code, {'kind': 'Status', 'status': 'Failure', 'reason': reason, 'message': message,
                                  'code': code})

            def handle_any(self, method):
                length = int(self.headers.get('Content-Length') or 0)
                raw = self.rfile.read(length) if length else b''
                with api.lock:
                    api.requests.append((method, self.path))
                    if api.before_request:
                        api.before_request(method, self.path)
                    if self.headers.get('Authorization') != f'Bearer {TOKEN}':
                        return self.status(401, 'Unauthorized')
                    return api.dispatch(self, method, self.path, json.loads(raw) if raw else None)

            def do_GET(self):
                self.handle_any('GET')

            def do_POST(self):
                self.handle_any('POST')

            def do_PUT(self):
                self.handle_any('PUT')

            def do_DELETE(self):
                self.handle_any('DELETE')

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def allowed(self, method, path) -> bool:
        if method == 'POST':
            return path == JOBS + '?fieldValidation=Strict'
        if path.startswith(JOBS + '/'):
            return method in ('GET', 'DELETE') and path[len(JOBS) + 1:] in self.pool
        if path == LEASE:
            return method in ('GET', 'PUT')
        return False

    def dispatch(self, handler, method, path, body):
        if not self.allowed(method, path):
            return handler.status(403, 'Forbidden')
        if method == 'POST':
            name = body['metadata']['name']
            fault = self.create_faults.pop(0) if self.create_faults else None
            if fault is None or fault[1]:
                if name in self.jobs:
                    return handler.status(409, 'AlreadyExists')
                job = copy.deepcopy(body)
                job['metadata'].update(uid=str(uuid.uuid4()), namespace=NAMESPACE)
                job['status'] = {}
                self.jobs[name] = job
                self.creates += 1
                if fault is None:
                    return handler.reply(201, job)
            if fault[2] is not None:
                return handler.reply(fault[0], fault[2])
            return handler.status(fault[0], 'Injected')
        if path.startswith(JOBS + '/'):
            name = path[len(JOBS) + 1:]
            job = self.jobs.get(name)
            if job is None:
                return handler.status(404, 'NotFound')
            if method == 'GET':
                return handler.reply(200, job)
            wanted = ((body or {}).get('preconditions') or {}).get('uid')
            if wanted is not None and wanted != job['metadata']['uid']:
                return handler.status(409, 'Conflict', 'precondition failed: uid')
            del self.jobs[name]
            self.deleted.append((name, job['metadata']['uid']))
            return handler.reply(200, {'kind': 'Status', 'status': 'Success'})
        if method == 'GET':
            return handler.reply(200, self.lease)
        if body['metadata'].get('resourceVersion') != self.lease['metadata']['resourceVersion']:
            return handler.status(409, 'Conflict')
        body['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)
        self.lease = body
        return handler.reply(200, body)

    def steal_lease(self, holder='holder-x'):
        self.lease['spec']['holderIdentity'] = holder
        self.lease['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)

    def fail(self, name, reason, message=''):
        self.jobs[name]['status'] = {'conditions': [{'type': 'Failed', 'status': 'True', 'reason': reason,
                                                     'message': message}]}

    def complete(self, name):
        self.jobs[name]['status'] = {'conditions': [{'type': 'Complete', 'status': 'True'}]}


def template(command='echo work', claim='data'):
    resources = {'cpu': '1', 'memory': '1Gi'}
    return {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': {'labels': {'group': 'g1'}},
            'spec': {'activeDeadlineSeconds': 9000, 'backoffLimit': 0, 'ttlSecondsAfterFinished': 172800,
                     'template': {'metadata': {'labels': {'group': 'g1'}}, 'spec': {
                         'restartPolicy': 'Never', 'terminationGracePeriodSeconds': 60,
                         'nodeSelector': {'kubernetes.io/arch': 'amd64'},
                         'tolerations': [{'key': 'nvidia.com/gpu', 'operator': 'Exists', 'effect': 'NoSchedule'}],
                         'affinity': {'podAffinity': {'preferredDuringSchedulingIgnoredDuringExecution': [
                             {'weight': 100, 'podAffinityTerm': {'labelSelector': {'matchLabels': {'group': 'g1'}},
                                                                 'topologyKey': 'kubernetes.io/hostname'}}]}},
                         'containers': [{
                             'name': 'worker', 'image': IMAGE, 'command': ['/bin/sh', '-c', command],
                             'env': [{'name': 'JAX_PLATFORMS', 'value': 'cpu'}],
                             'resources': {'requests': dict(resources), 'limits': dict(resources)},
                             'volumeMounts': [{'name': 'shared', 'mountPath': '/shared'},
                                              {'name': 'shm', 'mountPath': '/dev/shm'}]}],
                         'volumes': [{'name': 'shared', 'persistentVolumeClaim': {'claimName': claim}},
                                     {'name': 'shm', 'emptyDir': {'medium': 'Memory', 'sizeLimit': '1Gi'}}]}}}}


def run_spec(run_id='alpha', slots=1, **overrides):
    spec = {'version': 1, 'run_id': run_id, 'template': template(), 'slots': slots,
            'per_pod': {'cpu': '1', 'memory': '1Gi', 'gpus': 0}, 'done_marker': f'runs/{run_id}/DONE',
            'marker_dir': f'runs/{run_id}/markers', 'pod_shared_mount': '/shared'}
    spec.update(overrides)
    return spec


def policy(pods=8, **extra):
    return Policy(name=NAME, caps=Caps(pods=pods, cpu=quantity('64'), memory=quantity('256Gi'), gpus=0),
                  deny_words=(fold(WORD),), data_claim=extra.pop('data_claim', 'data'),
                  state_subpath='mgr-state', **extra)


GRACE = 60 + 5   # the template's grace period plus the manager's margin


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / 'data'
        self.state = self.data / 'mgr-state'
        (self.state / 'inbox').mkdir(parents=True)
        self.token = Path(self.tmp.name) / 'token'
        self.token.write_text(TOKEN)
        self.clock = FakeClock()
        self.policy = policy()
        self.api = FakeApi(self.policy.pool())
        self.logs: list = []
        self.points: dict = {}
        self.expected_denied: list = []
        Store(self.state, NAME).initialize(T0 - 100)

    def tearDown(self):
        stray = [r for r in self.api.requests if not self.api.allowed(*r) and r not in self.expected_denied]
        self.api.close()
        self.tmp.cleanup()
        self.assertEqual(stray, [], 'requests outside the Role')

    def client(self, cls=KubeClient, url=None):
        return cls(url or self.api.url, NAMESPACE, token_path=self.token, timeout=5)

    def manager(self, holder='holder-a', client=None, pol=None):
        def checkpoint(point):
            action = self.points.get(point)
            if action:
                action()
        return Manager(client or self.client(), pol or self.policy, self.state, self.data, holder=holder,
                       clock=self.clock.clock(), log=self.logs.append, checkpoint=checkpoint)

    def at(self, manager, seconds=0):
        self.clock.advance(seconds)
        manager.run_once()

    def restart(self, holder='holder-b'):
        """A replacement manager, after it has waited out the old Lease."""
        replacement = self.manager(holder)
        self.at(replacement, 1)
        self.at(replacement, 75)
        return replacement

    def submit(self, spec, filename=None):
        (self.state / 'inbox' / (filename or f'{spec["run_id"]}.json')).write_text(json.dumps(spec))

    def disk(self):
        return json.loads((self.state / 'state.json').read_text())

    def run_state(self, run_id='alpha'):
        return self.disk()['runs'][run_id]

    def journal(self):
        return [json.loads(line) for line in (self.state / 'journal.jsonl').read_text().splitlines()]

    def events(self, kind):
        return [e for e in self.journal() if e['event'] == kind]

    def status(self):
        return json.loads((self.state / 'status.json').read_text())

    def marker(self, run_id, slot_no, attempt_no, kind, **body):
        path = self.data / 'runs' / run_id / 'markers' / f's{slot_no}-a{attempt_no}.{kind}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'event': kind, **body}))

    def mutations(self):
        return [r for r in self.api.requests if r[0] in ('POST', 'DELETE')]


class Crash(Exception):
    pass


def crash():
    raise Crash()


class LifecycleTest(Harness):
    def test_create_renders_the_validated_bytes(self):
        self.submit(run_spec())
        self.at(self.manager())
        self.assertEqual(self.api.creates, 1)
        job = self.api.jobs['mgr-w00']
        meta, spec = job['metadata'], job['spec']
        self.assertEqual(meta['labels']['app.kubernetes.io/managed-by'], NAME)
        self.assertEqual((meta['annotations']['job-manager/run'], meta['annotations']['job-manager/slot'],
                          meta['annotations']['job-manager/attempt']), ('alpha', '0', '1'))
        self.assertEqual((spec['backoffLimit'], spec['ttlSecondsAfterFinished']), (0, 3600))
        pod = spec['template']['spec']
        self.assertIs(pod['automountServiceAccountToken'], False)
        container = pod['containers'][0]
        self.assertEqual(container['command'][4:], ['/bin/sh', '-c', 'echo work'])
        env = {e['name']: e for e in container['env']}
        self.assertEqual(env['NVIDIA_VISIBLE_DEVICES']['value'], 'void')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES']['value'], '')
        self.assertEqual(env['JOB_MARKER_DIR']['value'], '/shared/runs/alpha/markers')
        expected = prepare_job(parse_spec(run_spec(), self.policy)[0], self.policy, slot=0, attempt=1,
                               name='mgr-w00', holder='holder-a', avoid=[])
        sent = {k: v for k, v in job.items() if k != 'status'}
        sent['metadata'] = {k: v for k, v in sent['metadata'].items() if k not in ('uid', 'namespace')}
        self.assertEqual(sent, json.loads(expected), 'the object sent is the validated object')
        self.assertEqual([e['event'] for e in self.journal() if e['event'] in ('ACCEPT', 'INTENT', 'SUBMIT', 'CREATE')],
                         ['ACCEPT', 'INTENT', 'SUBMIT', 'CREATE'])
        self.assertEqual(self.status()['mode'], 'running')
        self.assertEqual(list((self.state / 'inbox').iterdir()), [])

    def test_disruption_is_resubmitted_away_from_the_node(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        uid = self.api.jobs['mgr-w00']['metadata']['uid']
        self.marker('alpha', 0, 1, 'start', node='node-a', slot=0, attempt=1, time=m.iso(T0 + 5))
        self.api.fail('mgr-w00', 'PodFailurePolicy', 'Pod ns/x has condition DisruptionTarget matching FailJob rule at index 0')
        self.at(manager, 30)
        self.assertEqual(self.api.deleted, [('mgr-w00', uid)])
        self.assertEqual(self.run_state()['slots'][0]['phase'], 'releasing')
        self.at(manager, GRACE)
        self.assertEqual(self.api.creates, 2)
        terms = self.api.jobs['mgr-w00']['spec']['template']['spec']['affinity']['nodeAffinity'][
            'requiredDuringSchedulingIgnoredDuringExecution']['nodeSelectorTerms']
        self.assertIn({'key': 'kubernetes.io/hostname', 'operator': 'NotIn', 'values': ['node-a']}, terms[0]['matchExpressions'])
        self.assertEqual(self.events('END')[0]['cause'], 'disruption')

    def test_deadline_resubmits_after_the_grace_period_without_backoff(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        self.marker('alpha', 0, 1, 'start', node='node-a', slot=0, attempt=1, time=m.iso(T0 + 5))
        self.api.fail('mgr-w00', 'DeadlineExceeded')
        self.at(manager, 9000)
        self.assertEqual(self.api.creates, 1, 'the deleted pod may still be in its grace period')
        self.assertEqual(self.status()['live']['pods'], 1, 'a releasing slot still counts against the caps')
        self.at(manager, GRACE)
        self.assertEqual(self.api.creates, 2)
        state = self.run_state()
        self.assertEqual((state['slots'][0]['failures'], state['avoid']), (0, []))

    def test_completion_marker_drains_then_closes(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        (self.data / 'runs/alpha').mkdir(parents=True, exist_ok=True)
        (self.data / 'runs/alpha/DONE').write_text('done')
        self.at(manager, 30)
        self.assertIn('mgr-w00', self.api.jobs, 'a running Job is left to finish by itself')
        self.api.complete('mgr-w00')
        self.at(manager, 30)
        self.at(manager, GRACE)
        self.assertEqual((self.api.creates, self.api.jobs), (1, {}))
        self.assertEqual(self.run_state()['status'], 'closed')
        self.assertTrue((self.state / 'runs/alpha/done.json').exists())

    def test_stop_escalates_a_run_that_is_draining_for_completion(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        (self.data / 'runs/alpha').mkdir(parents=True, exist_ok=True)
        (self.data / 'runs/alpha/DONE').write_text('done')
        self.at(manager, 30)
        self.assertEqual(self.run_state()['outcome'], 'done')
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/STOP').write_text('')
        self.at(manager, 30)
        self.assertEqual(self.api.jobs, {}, 'STOP deletes the running Job')
        self.assertEqual(self.run_state()['outcome'], 'stopped')
        self.at(manager, GRACE)
        self.assertEqual(self.run_state()['status'], 'closed')

    def test_pause_global_and_per_run(self):
        (self.state / 'PAUSE').write_text('')
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        self.assertEqual(self.api.creates, 0)
        (self.state / 'PAUSE').unlink()
        self.at(manager, 30)
        self.assertEqual(self.api.creates, 1)
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/PAUSE').write_text('')
        self.api.fail('mgr-w00', 'DeadlineExceeded')
        self.at(manager, 30)
        self.at(manager, GRACE)
        self.assertEqual(self.api.creates, 1, 'paused: the ended Job is not replaced')
        (self.state / 'control/alpha/PAUSE').unlink()
        self.at(manager, 30)
        self.assertEqual(self.api.creates, 2)

    def test_declared_pause_marker(self):
        self.submit(run_spec(pause_marker='runs/alpha/PAUSE'))
        (self.data / 'runs/alpha').mkdir(parents=True)
        (self.data / 'runs/alpha/PAUSE').write_text('')
        self.at(self.manager())
        self.assertEqual(self.api.creates, 0)

    def test_runaway_backs_off_then_stops(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        delays = []
        for attempt in (1, 2, 3):
            now = self.clock.wall_time
            self.marker('alpha', 0, attempt, 'start', node='node-a', slot=0, attempt=attempt, time=m.iso(now + 1))
            self.marker('alpha', 0, attempt, 'exit', code=1, signal='', time=m.iso(now + 2))
            self.api.fail('mgr-w00', 'PodFailurePolicy', 'Container worker for pod ns/x failed with exit code 1 matching FailJob rule at index 1')
            self.at(manager, 30)
            slot = self.run_state()['slots'][0]
            delays.append(round(slot['next_at'] - self.clock.wall_time))
            self.clock.wall_time = slot['next_at']
            self.at(manager)
        self.assertEqual(delays, [65, 120, 240])
        self.assertEqual(self.api.creates, 3)
        self.assertTrue((self.state / 'runs/alpha/STOPPED-RETRIES.json').exists())
        self.assertEqual(self.run_state()['avoid'], [], 'clean non-zero exits are not node problems')

    def test_quick_end_uses_marker_times_not_observation_time(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        start = self.clock.wall_time
        self.marker('alpha', 0, 1, 'start', node='n1', slot=0, attempt=1, time=m.iso(start + 1))
        self.marker('alpha', 0, 1, 'exit', code=2, signal='', time=m.iso(start + 11))
        self.api.fail('mgr-w00', 'PodFailurePolicy', 'Container worker failed with exit code 2 matching')
        self.at(manager, 5000)   # observed late
        end = self.events('END')[0]
        self.assertEqual((end['seconds'], end['basis']), (10, 'markers'))
        self.assertEqual(self.run_state()['slots'][0]['quick_ends'], 1)

    def test_attempt_budget(self):
        self.submit(run_spec(max_attempts_per_slot=2))
        manager = self.manager()
        self.at(manager)
        for attempt in (1, 2):
            self.marker('alpha', 0, attempt, 'start', node=f'n{attempt}', slot=0, attempt=attempt,
                        time=m.iso(self.clock.wall_time))
            self.api.fail('mgr-w00', 'DeadlineExceeded')
            self.at(manager, 3600)
            self.at(manager, GRACE)
        self.assertEqual(self.api.creates, 2)
        self.assertEqual(len(self.events('DRAIN')), 1)
        self.assertTrue((self.state / 'runs/alpha/STOPPED-RETRIES.json').exists())

    def test_pending_without_start_marker_is_retried(self):
        self.submit(run_spec(pending_timeout_minutes=10))
        manager = self.manager()
        self.at(manager)
        self.at(manager, 300)
        self.assertEqual(self.api.deleted, [])
        self.at(manager, 301)
        self.assertEqual(len(self.api.deleted), 1)
        self.assertEqual(self.events('END')[0]['cause'], 'not-started')

    def test_marker_publication_failure_is_its_own_cause(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        self.api.fail('mgr-w00', 'PodFailurePolicy', 'Container worker failed with exit code 86 matching FailJob rule')
        self.at(manager, 30)
        self.assertEqual(self.events('END')[0]['cause'], 'marker-failed')

    def test_vanished_job_uses_its_exit_marker(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        self.marker('alpha', 0, 1, 'start', node='n1', slot=0, attempt=1, time=m.iso(T0 + 1))
        self.marker('alpha', 0, 1, 'exit', code=0, signal='', time=m.iso(T0 + 4000))
        del self.api.jobs['mgr-w00']
        self.at(manager, 8000)
        self.assertEqual(self.events('END')[0]['cause'], 'succeeded')

    def test_invalid_markers_are_ignored(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        path = self.data / 'runs/alpha/markers/s0-a1.start.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        for content in ('[1, 2]', '{"event": "start", "node": "../../etc", "slot": 0, "attempt": 1, "time": "2027-01-15T08:00:00Z"}',
                        '{"event": "start", "node": 5, "slot": 0, "attempt": 1, "time": "x"}', 'x' * 10000):
            path.write_text(content)
            self.assertIsNone(manager.marker(manager.spec_for(self.run_state())[1], self.run_state()['slots'][0], 'start'))
        self.api.fail('mgr-w00', 'PodFailurePolicy', 'Pod has condition DisruptionTarget')
        self.at(manager, 30)
        self.assertEqual(self.run_state()['avoid'], [])

    def test_global_caps_hold_across_runs(self):
        self.policy = policy(pods=2)
        self.submit(run_spec('one', slots=2))
        self.submit(run_spec('two', slots=2))
        manager = self.manager()
        self.at(manager)
        self.at(manager, 30)
        self.assertEqual(self.api.creates, 2)

    def test_create_rate_is_limited(self):
        self.submit(run_spec(slots=8))
        manager = self.manager()
        self.at(manager)
        self.assertEqual(self.api.creates, m.CREATES_PER_WINDOW)
        self.at(manager, m.CREATE_WINDOW_SECONDS + 1)
        self.assertEqual(self.api.creates, 8)


class ConfinementTest(Harness):
    def test_foreign_job_under_a_pool_name_is_never_touched(self):
        self.api.jobs['mgr-w00'] = {'apiVersion': 'batch/v1', 'kind': 'Job',
                                    'metadata': {'name': 'mgr-w00', 'uid': 'foreign-uid'}, 'status': {}}
        self.submit(run_spec(slots=2))
        manager = self.manager()
        self.at(manager)
        self.at(manager, 30)
        self.assertEqual(sorted(self.api.jobs), ['mgr-w00', 'mgr-w01', 'mgr-w02'])
        self.assertEqual(self.api.jobs['mgr-w00']['metadata']['uid'], 'foreign-uid')
        replaced = copy.deepcopy(self.api.jobs['mgr-w01'])
        replaced['metadata'].update(uid='someone-else', labels={})
        self.api.jobs['mgr-w01'] = replaced
        self.api.fail('mgr-w01', 'BackoffLimitExceeded')
        self.at(manager, 30)
        self.assertEqual(self.api.jobs['mgr-w01']['metadata']['uid'], 'someone-else')
        self.assertEqual(self.api.deleted, [])
        self.assertTrue(self.events('REFUSED'))

    def test_delete_carries_the_recorded_uid(self):
        client = self.client()
        self.api.jobs['mgr-w05'] = {'metadata': {'name': 'mgr-w05', 'uid': 'current'}, 'status': {}}
        with self.assertRaises(ApiError) as caught:
            client.delete_job('mgr-w05', 'stale')
        self.assertEqual(caught.exception.status, 409)
        self.expected_denied.append(('DELETE', JOBS + '/outside-pool'))
        with self.assertRaises(ApiError) as caught:
            client.delete_job('outside-pool', 'x')
        self.assertEqual(caught.exception.status, 403)


class RecoveryTest(Harness):
    def test_not_initialised_does_nothing(self):
        for path in (self.state / 'INITIALIZED.json', self.state / 'state.json', self.state / 'journal.jsonl'):
            path.unlink()
        self.submit(run_spec())
        self.at(self.manager())
        self.assertEqual((self.api.requests, self.status()['mode']), ([], 'not-initialized'))

    def test_missing_corrupt_or_rolled_back_state_requires_recovery(self):
        self.submit(run_spec())
        self.at(self.manager())
        older = (self.state / 'state.prev.json').read_bytes()
        good = (self.state / 'state.json').read_bytes()
        cases = {'missing': None, 'corrupt': b'{"version": 1, "gen', 'schema': b'{"version": 1}', 'rolled back': older}
        for label, content in cases.items():
            with self.subTest(label):
                if content is None:
                    (self.state / 'state.json').unlink()
                else:
                    (self.state / 'state.json').write_bytes(content)
                before = len(self.api.requests)
                self.api.fail('mgr-w00', 'DeadlineExceeded')
                self.at(self.manager(f'holder-{label[:4]}'), 100)
                self.assertEqual(self.api.requests[before:], [], 'no API call at all in recovery')
                status = self.status()
                self.assertEqual(status['mode'], 'recovery-required')
                (self.state / 'state.json').write_bytes(good)
        self.assertIn('mgr-w00', self.api.jobs)

    def test_missing_journal_requires_recovery(self):
        self.submit(run_spec())
        self.at(self.manager())
        (self.state / 'journal.jsonl').unlink()
        self.at(self.manager('holder-b'), 100)
        self.assertEqual(self.status()['mode'], 'recovery-required')

    def test_initialise_refuses_to_overwrite(self):
        with self.assertRaises(SystemExit):
            Store(self.state, NAME).initialize(T0)

    def test_interrupted_acceptance_is_confirmed_not_refused(self):
        self.submit(run_spec())
        self.points['accepted'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.assertTrue((self.state / 'inbox/alpha.json').exists())
        self.points.clear()
        self.restart()
        self.assertEqual(len(self.events('ACCEPT_CONFIRMED')), 1)
        self.assertFalse((self.state / 'refused').exists())
        self.assertEqual(self.api.creates, 1)

    def test_crash_after_intent_submits_once(self):
        self.submit(run_spec())
        self.points['intent-saved'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.points.clear()
        self.assertEqual(self.api.creates, 0)
        self.restart()
        self.assertEqual(self.api.creates, 1)

    def test_crash_after_create_is_adopted_and_accounted(self):
        self.submit(run_spec())
        self.points['created'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.points.clear()
        self.assertEqual(len(self.disk()['creates']), 1, 'create accounting was saved before the request')
        self.restart()
        self.assertEqual((self.api.creates, len(self.events('ADOPT'))), (1, 1))
        self.assertEqual(self.run_state()['slots'][0]['phase'], 'live')

    def test_create_window_survives_restart(self):
        self.submit(run_spec(slots=8))
        self.at(self.manager())
        self.assertEqual(self.api.creates, 6)
        replacement = self.manager('holder-b')
        self.at(replacement, 1)
        self.at(replacement, 75)
        self.assertEqual(self.api.creates, 6, 'the restarted manager honours the persisted window')
        self.at(replacement, m.CREATE_WINDOW_SECONDS)
        self.assertEqual(self.api.creates, 8)


class LeadershipTest(Harness):
    def test_standby_waits_a_full_lease_on_its_own_clock(self):
        self.submit(run_spec())
        self.at(self.manager('holder-a'))
        standby = self.manager('holder-b')
        self.at(standby, 1)
        self.at(standby, 60)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-a')
        self.at(standby, 15)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-b')
        self.assertEqual(self.api.creates, 1)

    def test_old_leader_stops_once_replaced(self):
        self.submit(run_spec())
        first = self.manager('holder-a')
        self.at(first)
        self.api.steal_lease()
        with self.assertRaises(LostLeadership):
            self.at(first, 30)

    def test_slow_pass_renews_before_mutating(self):
        self.submit(run_spec())
        manager = self.manager()
        self.points['intent-saved'] = lambda: self.clock.advance(40)
        puts = lambda: sum(1 for r in self.api.requests if r[0] == 'PUT')
        self.at(manager)
        self.assertEqual(puts(), 2, 'renewed once at the start and again before the create')
        self.assertEqual(self.api.creates, 1)

    def test_lease_lost_during_a_slow_pass_blocks_the_create(self):
        self.submit(run_spec())
        manager = self.manager()

        def slow_and_replaced():
            self.clock.advance(40)
            self.api.steal_lease()
        self.points['intent-saved'] = slow_and_replaced
        with self.assertRaises(LostLeadership):
            self.at(manager)
        self.assertEqual(self.mutations(), [])

    def test_api_outage_does_nothing_then_gives_up_leadership(self):
        self.submit(run_spec())
        manager = self.manager()
        self.at(manager)
        manager.client = manager.lease.client = self.client(url='http://127.0.0.1:9')
        self.at(manager, 20)
        with self.assertRaises(LostLeadership):
            self.at(manager, 20)
        self.assertEqual(self.api.creates, 1)


class HttpOutcomeTest(Harness):
    def test_server_error_is_unknown_and_resolved_by_name(self):
        self.submit(run_spec())
        self.api.create_faults.append((503, False, None))
        manager = self.manager()
        self.at(manager)
        self.assertEqual((self.api.creates, self.run_state()['slots'][0]['phase']), (0, 'intent'))
        self.at(manager, 31)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(self.run_state()['slots'][0]['failures'], 0, 'transient errors are not failures')

    def test_server_error_after_creation_is_adopted(self):
        self.submit(run_spec())
        self.api.create_faults.append((504, True, None))
        manager = self.manager()
        self.at(manager)
        self.at(manager, 31)
        self.assertEqual((self.api.creates, len(self.events('ADOPT'))), (1, 1))

    def test_success_without_creation_metadata_is_unknown(self):
        self.submit(run_spec())
        self.api.create_faults.append((201, True, {'kind': 'Job'}))
        manager = self.manager()
        self.at(manager)
        self.assertEqual(len(self.events('CREATE_UNKNOWN')), 1)
        self.at(manager, 31)
        self.assertEqual(self.run_state()['slots'][0]['phase'], 'live')
        self.assertEqual(self.api.creates, 1)

    def test_definite_rejection_backs_off_and_halts(self):
        self.submit(run_spec())
        for _ in range(3):
            self.api.create_faults.append((422, False, None))
        manager = self.manager()
        self.at(manager)
        for _ in range(3):
            self.clock.wall_time = self.run_state()['slots'][0]['next_at']
            self.at(manager)
        self.assertEqual(len(self.events('CREATE_REJECTED')), 3)
        self.assertTrue((self.state / 'runs/alpha/STOPPED-RETRIES.json').exists())

    def test_pause_during_intent_recovery_abandons_the_intent(self):
        self.submit(run_spec())
        self.api.create_faults.append((503, False, None))
        manager = self.manager()
        self.at(manager)
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/PAUSE').write_text('')
        self.at(manager, 31)
        self.assertEqual(self.api.creates, 0)
        self.assertEqual(len(self.events('INTENT_ABANDONED')), 1)


class InboxTest(Harness):
    def test_hostile_entries_are_refused_and_others_proceed(self):
        inbox = self.state / 'inbox'
        (inbox / 'adir.json').mkdir()
        os.mkfifo(inbox / 'fifo.json')
        (inbox / 'big.json').write_bytes(b' ' * (300 * 1024))
        (inbox / 'link.json').symlink_to(self.data / 'elsewhere.json')
        (inbox / 'deep.json').write_text('[' * 100000 + ']' * 100000)
        (inbox / 'nan.json').write_text('{"version": NaN}')
        (inbox / 'dup.json').write_text('{"version": 1, "version": 1}')
        (inbox / 'bytes.json').write_bytes(b'\xff\xfe')
        (inbox / f'{WORD}.json').write_text('{}')
        self.submit(run_spec('good'))
        self.at(self.manager())
        self.assertEqual(self.api.creates, 1)
        refusals = [json.loads(p.read_text()) for p in (self.state / 'refused').glob('*.json')]
        self.assertEqual(len(refusals), 9)
        self.assertEqual(sorted(p.name for p in inbox.iterdir()), [])
        everything = json.dumps(refusals) + ' '.join(self.logs) + (self.state / 'journal.jsonl').read_text()
        self.assertNotIn(WORD, everything.lower())

    def test_wrong_types_at_every_depth_are_refusals(self):
        def at(path, value):
            spec = run_spec()
            target = spec
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return spec
        pod = ('template', 'spec', 'template', 'spec')
        container = pod + ('containers', 0)
        cases = [at(('template',), []), at(('template', 'metadata'), None), at(('template', 'spec'), 'x'),
                 at(('template', 'spec', 'template'), 5), at(('template', 'spec', 'template', 'metadata'), []),
                 at(pod, None), at(pod + ('containers',), 'x'), at(pod + ('containers',), [5]),
                 at(container + ('env',), {}), at(container + ('env',), [5]), at(container + ('resources',), []),
                 at(container + ('resources', 'requests'), 'x'), at(pod + ('volumes',), 'x'), at(pod + ('volumes',), [5]),
                 at(container + ('volumeMounts',), [None]), at(pod + ('affinity',), []),
                 at(pod + ('affinity', 'podAffinity'), 5), at(pod + ('tolerations',), {}),
                 at(container + ('command',), 'x'), at(('template', 'metadata', 'labels'), []),
                 at(('per_pod',), {'cpu': 1, 'memory': '1Gi', 'gpus': 0}), at(('slots',), True),
                 at(('slots',), 10 ** 30), at(('max_wall_hours',), float('inf')), at(('placement',), [])]
        for index, raw in enumerate(cases):
            with self.subTest(index):
                spec, reasons = parse_spec(raw, self.policy)
                self.assertIsNone(spec)
                self.assertTrue(reasons)

    def test_marker_paths_cannot_escape_or_reach_the_state_directory(self):
        for path in ('mgr-state/x', 'mgr-state', '../x', '/abs', 'a/../../x', 'a//b'):
            with self.subTest(path):
                self.assertIsNone(parse_spec(run_spec(marker_dir=path), self.policy)[0])
        (self.data / 'runs/alpha').mkdir(parents=True)
        (self.data / 'runs/alpha/DONE').symlink_to(self.state / 'state.json')
        self.submit(run_spec())
        self.at(self.manager())
        self.assertEqual(self.run_state()['status'], 'active', 'a done marker resolving into the state dir is ignored')


class StartupTest(unittest.TestCase):
    def args(self, tmp, **overrides):
        words = f'{WORD}\n'.encode()
        Path(tmp, 'deny-words.txt').write_bytes(words)
        argv = ['run', '--name=scott-job-manager', '--max-pods=8', '--max-cpu=64', '--max-memory=256Gi', '--max-gpus=0',
                f'--state={tmp}', '--data=/data', '--data-claim=shared-nfs', '--state-subpath=jm/state',
                f'--deny-list-sha256={hashlib.sha256(words).hexdigest()}']
        for key, value in overrides.items():
            flag = '--' + key.replace('_', '-')
            argv = [a for a in argv if not a.startswith(flag + '=')] + ([f'{flag}={value}'] if value is not None else [])
        return build_parser().parse_args(argv)

    def test_documented_deployment_arguments_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            built = build_policy(self.args(tmp))
            self.assertEqual((built.name, built.caps.pods, built.data_claim), ('scott-job-manager', 8, 'shared-nfs'))
            self.assertEqual(built.pool()[31], 'scott-job-manager-w31')

    def test_refusals_at_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            for overrides in ({'max_pods': '9'}, {'max_cpu': '65'}, {'max_memory': '257Gi'}, {'max_gpus': '1'},
                              {'max_cpu': '1e2'}, {'deny_list_sha256': '0' * 64}, {'data_hostpath': '/'},
                              {'data_claim': None, 'data_hostpath': '/x/../y'}, {'state_subpath': '../x'},
                              {'name': 'Bad_Name'}):
                with self.subTest(overrides), self.assertRaises(SystemExit):
                    build_policy(self.args(tmp, **overrides))
            args = self.args(tmp)
            Path(tmp, 'deny-words.txt').unlink()
            with self.assertRaises(SystemExit):
                build_policy(args)


def mutate(**edits):
    """A run spec whose template has edits applied at dotted paths (container = c, pod = p)."""
    spec = run_spec()
    roots = {'j': spec['template'], 'js': spec['template']['spec'],
             'pm': spec['template']['spec']['template']['metadata'],
             'p': spec['template']['spec']['template']['spec'],
             'c': spec['template']['spec']['template']['spec']['containers'][0]}
    for key, value in edits.items():
        root, _, field = key.partition('__')
        target = roots[root]
        parts = field.split('__')
        for part in parts[:-1]:
            target = target[int(part)] if isinstance(target, list) else target[part]
        last = parts[-1]
        if value is DELETE:
            del target[last]
        elif isinstance(target, list):
            target[int(last)] = value
        else:
            target[last] = value
    return spec


DELETE = object()

# One row per field of the conformance table: (description, spec, expected reason fragment).
ROWS = [
    ('job metadata.name', mutate(j__metadata__name='x'), 'template metadata: fields not allowed'),
    ('job metadata.generateName', mutate(j__metadata__generateName='x'), 'template metadata: fields not allowed'),
    ('job metadata.namespace', mutate(j__metadata__namespace='x'), 'template metadata: fields not allowed'),
    ('job metadata.ownerReferences', mutate(j__metadata__ownerReferences=[]), 'template metadata: fields not allowed'),
    ('job metadata.finalizers', mutate(j__metadata__finalizers=['x']), 'template metadata: fields not allowed'),
    ('job reserved label', mutate(j__metadata__labels={'app.kubernetes.io/managed-by': 'x'}), 'without reserved keys'),
    ('job status', mutate(j__status={}), 'template: fields not allowed'),
    ('spec.completions', mutate(js__completions=2), 'template spec: fields not allowed'),
    ('spec.parallelism', mutate(js__parallelism=1), 'template spec: fields not allowed'),
    ('spec.suspend', mutate(js__suspend=True), 'template spec: fields not allowed'),
    ('spec.completionMode', mutate(js__completionMode='Indexed'), 'template spec: fields not allowed'),
    ('spec.podFailurePolicy', mutate(js__podFailurePolicy={}), 'template spec: fields not allowed'),
    ('spec.selector', mutate(js__selector={}), 'template spec: fields not allowed'),
    ('spec.manualSelector', mutate(js__manualSelector=True), 'template spec: fields not allowed'),
    ('spec.backoffLimit', mutate(js__backoffLimit=3), 'backoffLimit must be 0'),
    ('spec.activeDeadlineSeconds absent', mutate(js__activeDeadlineSeconds=DELETE), 'template spec: missing'),
    ('spec.activeDeadlineSeconds unbounded', mutate(js__activeDeadlineSeconds=10 ** 9), 'activeDeadlineSeconds must be'),
    ('spec.ttlSecondsAfterFinished unbounded', mutate(js__ttlSecondsAfterFinished=10 ** 9), 'ttlSecondsAfterFinished must be'),
    ('pod metadata.annotations', mutate(pm__annotations={'a': 'b'}), 'pod template metadata: fields not allowed'),
    ('pod metadata.finalizers', mutate(pm__finalizers=['x']), 'pod template metadata: fields not allowed'),
    *[(f'pod {name}', mutate(**{f'p__{name}': value}), 'pod: fields not allowed') for name, value in (
        ('initContainers', []), ('ephemeralContainers', []), ('nodeName', 'n'), ('hostNetwork', True),
        ('hostPID', True), ('hostIPC', True), ('serviceAccountName', 'default'), ('serviceAccount', 'x'),
        ('automountServiceAccountToken', False), ('imagePullSecrets', [{'name': 'x'}]), ('securityContext', {}),
        ('hostUsers', True), ('shareProcessNamespace', True), ('hostAliases', []), ('dnsPolicy', 'None'),
        ('dnsConfig', {}), ('hostname', 'x'), ('subdomain', 'x'), ('setHostnameAsFQDN', True),
        ('enableServiceLinks', True), ('topologySpreadConstraints', []), ('schedulingGates', []),
        ('readinessGates', []), ('os', {'name': 'linux'}), ('overhead', {}), ('activeDeadlineSeconds', 5),
        ('priorityClassName', 'high'), ('priority', 1), ('preemptionPolicy', 'Never'), ('schedulerName', 'x'),
        ('runtimeClassName', 'x'), ('resourceClaims', []), ('resources', {}))],
    ('pod restartPolicy', mutate(p__restartPolicy='OnFailure'), 'restartPolicy must be Never'),
    ('pod terminationGracePeriodSeconds', mutate(p__terminationGracePeriodSeconds=600), 'terminationGracePeriodSeconds must be'),
    ('pod tolerations', mutate(p__tolerations=[{'operator': 'Exists'}]), 'tolerations must be from the allowed list'),
    ('pod nodeSelector', mutate(p__nodeSelector={'k': 5}), 'nodeSelector must be a label map'),
    ('affinity namespaces', mutate(p__affinity={'podAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {}, 'topologyKey': 'kubernetes.io/hostname', 'namespaces': ['other']}]}}), 'fields not allowed'),
    ('affinity topologyKey', mutate(p__affinity={'podAntiAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {}, 'topologyKey': 'zone'}]}}), 'topologyKey must be'),
    *[(f'volume {kind}', mutate(p__volumes=[*template()['spec']['template']['spec']['volumes'], {'name': 'v', kind: {}}]),
       'only emptyDir, the shared claim or the shared host path') for kind in (
        'secret', 'configMap', 'projected', 'downwardAPI', 'csi', 'ephemeral', 'nfs', 'image', 'gitRepo', 'iscsi')],
    ('volume hostPath on a claim instance', mutate(p__volumes=[*template()['spec']['template']['spec']['volumes'],
                                                              {'name': 'v', 'hostPath': {'path': '/etc'}}]),
     'host path must be exactly the shared volume root'),
    ('volume two sources', mutate(p__volumes=[{'name': 'shared', 'persistentVolumeClaim': {'claimName': 'data'}, 'emptyDir': {}}]),
     'only emptyDir'),
    ('volume other claim', mutate(p__volumes=[*template()['spec']['template']['spec']['volumes'],
                                             {'name': 'v', 'persistentVolumeClaim': {'claimName': 'other'}}]),
     'claim is not the shared volume'),
    ('emptyDir medium', mutate(p__volumes__1__emptyDir={'medium': 'HugePages'}), 'medium must be'),
    *[(f'container {name}', mutate(**{f'c__{name}': value}), 'container: fields not allowed') for name, value in (
        ('securityContext', {'privileged': False}), ('ports', [{'containerPort': 1, 'hostPort': 1}]), ('lifecycle', {}),
        ('livenessProbe', {}), ('readinessProbe', {}), ('startupProbe', {}), ('stdin', True), ('tty', True),
        ('workingDir', '/x'), ('imagePullPolicy', 'Always'), ('envFrom', []), ('volumeDevices', []),
        ('resizePolicy', []), ('restartPolicy', 'Always'), ('terminationMessagePath', '/x'))],
    ('container image tag', mutate(c__image='python:3.13-slim'), 'pinned by sha256'),
    *[(f'env valueFrom {kind}', mutate(c__env=[{'name': 'A', 'valueFrom': {kind: {}}}]), 'only literal name/value') for kind in (
        'secretKeyRef', 'configMapKeyRef', 'fieldRef', 'resourceFieldRef')],
    ('env reserved manager name', mutate(c__env=[{'name': 'JOB_SLOT', 'value': '1'}]), 'set by the manager'),
    ('env reserved device name', mutate(c__env=[{'name': 'NVIDIA_VISIBLE_DEVICES', 'value': 'all'}]), 'set by the manager'),
    *[(f'resource {key}', mutate(c__resources={'requests': {'cpu': '1', 'memory': '1Gi', key: '1'},
                                               'limits': {'cpu': '1', 'memory': '1Gi', key: '1'}}),
       'resources.requests: fields not allowed') for key in ('nvidia.com/gpu', 'example.com/device', 'hugepages-2Mi')],
    ('resources.claims', mutate(c__resources__claims=[]), 'container resources: fields not allowed'),
    ('requests differ from limits', mutate(c__resources__limits={'cpu': '2', 'memory': '1Gi'}), 'requests must equal limits'),
    ('cpu differs from per_pod', mutate(c__resources={'requests': {'cpu': '2', 'memory': '1Gi'},
                                                       'limits': {'cpu': '2', 'memory': '1Gi'}}), 'must equal per_pod cpu'),
    ('exponent quantity', mutate(c__resources__requests__cpu='1e3m'), 'invalid quantity'),
    *[(f'volumeMount {key}', mutate(**{f'c__volumeMounts__0__{key}': 'x'}),
       'volumeMount 0: fields not allowed') for key in ('subPath', 'subPathExpr', 'mountPropagation')],
    ('shared mount read-only', mutate(c__volumeMounts__0__readOnly=True), 'writable mount of the whole shared volume'),
    ('word in command', mutate(c__command=['/bin/sh', '-c', f'run {WORD}']), 'deny-listed word'),
    ('word in a label', mutate(j__metadata__labels={'group': WORD}), 'deny-listed word'),
    ('word, full-width', mutate(c__env=[{'name': 'A', 'value': 'ＦＯＲＢＩＤＤＥＮＷＯＲＤ'}]), 'deny-listed word'),
]


class ConformanceTest(unittest.TestCase):
    policy = policy()

    def test_launcher_shaped_template_is_accepted(self):
        spec, reasons = parse_spec(run_spec(), self.policy)
        self.assertEqual(reasons, [])

    def test_every_row_is_refused_for_its_reason(self):
        for description, raw, reason in ROWS:
            with self.subTest(description):
                spec, reasons = parse_spec(raw, self.policy)
                self.assertIsNone(spec)
                self.assertTrue(any(reason in r for r in reasons), (reason, reasons))

    def test_host_path_instance_accepts_only_the_root(self):
        hostpath = policy(data_claim=None, data_hostpath='/mnt/shared/root')
        good = run_spec()
        good['template']['spec']['template']['spec']['volumes'][0] = {
            'name': 'shared', 'hostPath': {'path': '/mnt/shared/root', 'type': 'Directory'}}
        self.assertEqual(parse_spec(good, hostpath)[1], [])
        for volume, reason in ((
                {'name': 'shared', 'hostPath': {'path': '/mnt/shared/root/child'}}, 'exactly the shared volume root'), (
                {'name': 'shared', 'hostPath': {'path': '/mnt/shared/root', 'type': 'DirectoryOrCreate'}}, 'type must be Directory')):
            bad = copy.deepcopy(good)
            bad['template']['spec']['template']['spec']['volumes'][0] = volume
            reasons = parse_spec(bad, hostpath)[1]
            self.assertTrue(any(reason in r for r in reasons), reasons)

    def test_quantities(self):
        for text, value in (('1', 1), ('500m', 0.5), ('1.5', 1.5), ('1Gi', 1024 ** 3), ('0.5Gi', 512 * 1024 ** 2)):
            self.assertEqual(float(quantity(text)), value)
        for bad in ('1e3m', '1E3', '+1', '-1', ' 1', '1 ', '1GI', '1gi', '1Ei', '\u0661', '01', '1.', '.5', '', 1,
                    '12345678901234567', '1.0000000001'):
            with self.subTest(bad), self.assertRaises(ValueError):
                quantity(bad)

    def test_strict_json(self):
        for data in (b'{"a": NaN}', b'{"a": Infinity}', b'{"a": 1, "a": 2}', b'[' * 100000, b'\xff', b' ' * 300000,
                     b'1' * 5000):
            with self.subTest(data[:10]), self.assertRaises(Refused):
                load_json_bytes(data)

    def test_scrub(self):
        self.assertEqual(scrub('fine', (WORD,)), 'fine')
        self.assertNotIn(WORD, scrub(f'unknown fields: [{WORD.upper()}]', (WORD,)).lower())

    def test_end_cause(self):
        def failed(reason, message=''):
            return {'status': {'conditions': [{'type': 'Failed', 'status': 'True', 'reason': reason, 'message': message}]}}
        self.assertIsNone(end_cause({'status': {}}))
        self.assertEqual(end_cause({'status': {'conditions': [{'type': 'Complete', 'status': 'True'}]}}), 'succeeded')
        self.assertEqual(end_cause(failed('DeadlineExceeded')), 'deadline')
        self.assertEqual(end_cause(failed('PodFailurePolicy', 'has condition DisruptionTarget')), 'disruption')
        self.assertEqual(end_cause(failed('PodFailurePolicy', 'failed with exit code 137 matching')), 'exit:137')
        self.assertEqual(end_cause(failed('PodFailurePolicy', 'failed with exit code 86 matching')), 'marker-failed')
        self.assertEqual(end_cause(failed('BackoffLimitExceeded')), 'failed')


@unittest.skipUnless(os.path.exists('/bin/sh'), 'needs a POSIX shell')
class WrapperTest(unittest.TestCase):
    def run_wrapper(self, inner, *, marker_dir=None, terminate_after=None):
        with tempfile.TemporaryDirectory() as tmp:
            markers = marker_dir(tmp) if marker_dir else tmp + '/m'
            env = dict(os.environ, JOB_MARKER_DIR=markers, JOB_SLOT='2', JOB_ATTEMPT='3', JOB_NODE='node-z', JOB_RUN='alpha',
                       PROOF=tmp + '/ran')
            process = subprocess.Popen(['/bin/sh', '-c', WRAPPER, 'job-wrap', '/bin/sh', '-c', inner], env=env,
                                       stderr=subprocess.DEVNULL)
            if terminate_after is not None:
                deadline = time.time() + 10
                while not Path(markers, 's2-a3.start.json').exists() and time.time() < deadline:
                    time.sleep(0.05)
                time.sleep(terminate_after)
                process.send_signal(signal.SIGTERM)
            code = process.wait(timeout=20)
            read = lambda name: json.loads(Path(markers, name).read_text()) if Path(markers, name).is_file() else None
            return code, read('s2-a3.start.json'), read('s2-a3.exit.json'), Path(tmp, 'ran').exists()

    def test_markers_and_exit_code(self):
        code, start, finish, ran = self.run_wrapper('touch "$PROOF"; exit 3')
        self.assertEqual((code, ran), (3, True))
        self.assertEqual((start['node'], start['slot'], start['attempt']), ('node-z', 2, 3))
        self.assertEqual((finish['code'], finish['signal']), (3, ''))

    def test_unpublishable_start_marker_never_starts_the_workload(self):
        def blocked(tmp):
            Path(tmp, 'file').write_text('not a directory')
            return tmp + '/file/m'
        code, start, finish, ran = self.run_wrapper('touch "$PROOF"', marker_dir=blocked)
        self.assertEqual((code, start, finish, ran), (86, None, None, False))

    def test_termination_is_forwarded_and_recorded(self):
        code, _, finish, _ = self.run_wrapper('trap "exit 143" TERM; sleep 30 & wait', terminate_after=0.3)
        self.assertEqual(finish['signal'], 'TERM')
        self.assertNotEqual(code, 0)


if __name__ == '__main__':
    unittest.main()
