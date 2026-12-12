"""Behaviour tests for the job manager against an in-process fake API server.

The fake server grants exactly the rights the manager's Role grants (create Jobs;
get and delete only the pool names; get and update one Lease), records every
request at a single entry point before dispatch, keeps the raw bytes of every
create, and stands in for the Job controller through explicit test controls.
Each test fails at teardown if any request fell outside the Role. Time is an
injected clock; only the wrapper tests run a real shell.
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
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from job_manager import manager as m
from job_manager import spec as spec_module
from job_manager.kube import ApiError, KubeClient
from job_manager.manager import Clock, LostLeadership, Manager, build_parser, build_policy, initialize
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


def stamp(t):
    return m.iso(t)[:19] + 'Z'


class FakeClock:
    def __init__(self):
        self.wall_time, self.mono_time = T0, 1000.0

    def advance(self, seconds):
        self.wall_time += seconds
        self.mono_time += seconds

    def clock(self):
        return Clock(wall=lambda: self.wall_time, monotonic=lambda: self.mono_time)


class FakeApi:
    """The manager Role's rights only; every request recorded before dispatch."""

    def __init__(self, pool, clock):
        self.pool = set(pool)
        self.clock = clock
        self.jobs: dict = {}
        self.lease = {'apiVersion': 'coordination.k8s.io/v1', 'kind': 'Lease',
                      'metadata': {'name': NAME, 'resourceVersion': '1'}, 'spec': {'leaseDurationSeconds': 60}}
        self.requests: list = []
        self.raw_posts: list = []
        self.deleted: list = []
        self.create_faults: list = []      # (status, create_anyway, body or None)
        self.delete_faults: list = []      # (status, delete_anyway)
        self.conflict_puts = 0             # Lease updates to refuse as if someone wrote in between
        self.lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def __getattr__(self, name):
                if name.startswith('do_'):
                    return lambda: self.handle_any(name[3:])
                raise AttributeError(name)

            def reply(self, code, body=None):
                data = json.dumps(body if body is not None else {}).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def handle_any(self, method):
                length = int(self.headers.get('Content-Length') or 0)
                raw = self.rfile.read(length) if length else b''
                with api.lock:
                    api.requests.append((method, self.path))
                    if self.headers.get('Authorization') != f'Bearer {TOKEN}':
                        return api.status(self, 401, 'Unauthorized')
                    if not api.allowed(method, self.path):
                        return api.status(self, 403, 'Forbidden')
                    return api.dispatch(self, method, self.path, raw)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def status(handler, code, reason, message=''):
        handler.reply(code, {'kind': 'Status', 'status': 'Failure', 'reason': reason, 'message': message, 'code': code})

    def allowed(self, method, path) -> bool:
        if method == 'POST':
            return path == JOBS + '?fieldValidation=Strict'
        if path.startswith(JOBS + '/'):
            return method in ('GET', 'DELETE') and path[len(JOBS) + 1:] in self.pool
        return path == LEASE and method in ('GET', 'PUT')

    def dispatch(self, handler, method, path, raw):
        body = json.loads(raw) if raw else None
        if method == 'POST':
            self.raw_posts.append(raw)
            name = body['metadata']['name']
            fault = self.create_faults.pop(0) if self.create_faults else None
            if fault is None or fault[1]:
                if name in self.jobs:
                    return self.status(handler, 409, 'AlreadyExists')
                job = copy.deepcopy(body)
                job['metadata'].update(uid=str(uuid.uuid4()), namespace=NAMESPACE,
                                       creationTimestamp=stamp(self.clock.wall_time))
                job['status'] = {'active': 0, 'ready': 0}
                self.jobs[name] = job
                if fault is None:
                    return handler.reply(201, job)
            return handler.reply(fault[0], fault[2]) if fault[2] is not None else self.status(handler, fault[0], 'Injected')
        if path.startswith(JOBS + '/'):
            name = path[len(JOBS) + 1:]
            job = self.jobs.get(name)
            if job is None:
                return self.status(handler, 404, 'NotFound')
            if method == 'GET':
                return handler.reply(200, job)
            options = body or {}
            if (options.get('preconditions') or {}).get('uid') != job['metadata']['uid']:
                return self.status(handler, 409, 'Conflict', 'precondition failed: uid')
            fault = self.delete_faults.pop(0) if self.delete_faults else None
            if fault is None or fault[1]:
                self.deleted.append((name, job['metadata']['uid'], options.get('propagationPolicy')))
                job['metadata']['deletionTimestamp'] = stamp(self.clock.wall_time)
                if fault is None:
                    return handler.reply(200, job)
            return self.status(handler, fault[0], 'Injected')
        if method == 'GET':
            return handler.reply(200, self.lease)
        if self.conflict_puts > 0:
            self.conflict_puts -= 1
            return self.status(handler, 409, 'Conflict')
        if body['metadata'].get('resourceVersion') != self.lease['metadata']['resourceVersion']:
            return self.status(handler, 409, 'Conflict')
        body['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)
        self.lease = body
        return handler.reply(200, body)

    # Job-controller and garbage-collector stand-ins
    def run(self, name, ready=None):
        job = self.jobs[name]
        slots = job['spec']['parallelism']
        job['status'] = {'active': slots, 'ready': slots if ready is None else ready, 'succeeded': 0, 'failed': 0}

    def complete(self, name, at=None):
        self.jobs[name]['status'] = {'active': 0, 'succeeded': self.jobs[name]['spec']['completions'], 'conditions': [
            {'type': 'Complete', 'status': 'True', 'lastTransitionTime': stamp(at or self.clock.wall_time)}]}

    def fail(self, name, reason, message='', at=None):
        self.jobs[name]['status'] = {'active': 0, 'failed': 1, 'conditions': [
            {'type': 'Failed', 'status': 'True', 'reason': reason, 'message': message,
             'lastTransitionTime': stamp(at or self.clock.wall_time)}]}

    def collect(self):
        """Finish foreground deletions: the pods are gone, the Jobs disappear."""
        for name in [n for n, j in self.jobs.items() if j['metadata'].get('deletionTimestamp')]:
            del self.jobs[name]

    def steal_lease(self, holder='holder-x'):
        self.lease['spec']['holderIdentity'] = holder
        self.lease['spec']['renewTime'] = m.iso(self.clock.wall_time)
        self.lease['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)

    def touch_lease(self):
        """A write by someone else that leaves the holder unchanged: the next update conflicts."""
        self.lease['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)


def template(command='echo work', claim='data'):
    resources = {'cpu': '1', 'memory': '1Gi'}
    return {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': {'labels': {'group': 'g1'}},
            'spec': {'activeDeadlineSeconds': 9000,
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


def make_policy(pods=8, **extra):
    return Policy(name=NAME, caps=Caps(pods=pods, cpu=quantity('64'), memory=quantity('256Gi'), gpus=0),
                  deny_words=(fold(WORD),), data_claim=extra.pop('data_claim', 'data'),
                  state_subpath='mgr-state', **extra)


class Crash(Exception):
    pass


def crash():
    raise Crash()


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / 'data'
        self.state = self.data / 'mgr-state'
        self.state.mkdir(parents=True)
        initialize(self.state, NAME, T0 - 100)
        self.token = Path(self.tmp.name) / 'token'
        self.token.write_text(TOKEN)
        self.clock = FakeClock()
        self.policy = make_policy()
        self.api = FakeApi(self.policy.pool(), self.clock)
        self.logs: list = []
        self.points: dict = {}
        self.expected_denied: list = []

    def tearDown(self):
        stray = [r for r in self.api.requests if not self.api.allowed(*r) and r not in self.expected_denied]
        self.api.close()
        self.tmp.cleanup()
        self.assertEqual(stray, [], 'requests outside the Role')

    def client(self, url=None):
        return KubeClient(url or self.api.url, NAMESPACE, token_path=self.token, timeout=5)

    def manager(self, holder='holder-a', pol=None):
        def checkpoint(point):
            action = self.points.get(point)
            if action:
                action()
        return Manager(self.client(), pol or self.policy, self.state, self.data, holder=holder,
                       clock=self.clock.clock(), log=self.logs.append, checkpoint=checkpoint)

    def at(self, manager, seconds=0):
        self.clock.advance(seconds)
        manager.run_once()

    def submit(self, spec, filename=None):
        (self.state / 'inbox' / (filename or f'{spec["run_id"]}.json')).write_text(json.dumps(spec))

    def events(self, kind):
        lines = []
        for path in sorted(self.state.glob('log.jsonl*'), reverse=True):
            lines += [json.loads(line) for line in path.read_text().splitlines()]
        return [e for e in lines if e['event'] == kind]

    def status(self):
        return json.loads((self.state / 'status.json').read_text())

    def tomb(self, run_id='alpha'):
        path = self.state / 'runs' / run_id / 'tombstone.json'
        return json.loads(path.read_text()) if path.exists() else None

    def generation(self, run_id='alpha'):
        return json.loads((self.state / 'runs' / run_id / 'generation').read_text())

    def mutations(self):
        return [r for r in self.api.requests if r[0] in ('POST', 'DELETE')]

    def posts(self):
        return [r for r in self.api.requests if r[0] == 'POST']

    def started(self, spec=None, manager=None):
        """Accept a run and create its first Job; returns the manager."""
        manager = manager or self.manager()
        self.submit(spec or run_spec())
        self.at(manager)
        return manager

    def write(self, relative, text=''):
        path = self.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


class LifecycleTest(Harness):
    """One test per row of the lifecycle table (DESIGN revision 4, section 4)."""

    def test_accept_then_create_generation_one_as_an_indexed_job(self):
        self.started(run_spec(slots=3))
        job = self.api.jobs['mgr-w00']
        spec = job['spec']
        self.assertEqual((spec['completionMode'], spec['completions'], spec['parallelism']), ('Indexed', 3, 3))
        self.assertEqual((spec['backoffLimitPerIndex'], spec['maxFailedIndexes'], spec['ttlSecondsAfterFinished']),
                         (6, 0, 604800))
        self.assertEqual(spec['podFailurePolicy'], {'rules': [
            {'action': 'Ignore', 'onPodConditions': [{'type': 'DisruptionTarget', 'status': 'True'}]}]})
        self.assertNotIn('backoffLimit', spec)
        notes = job['metadata']['annotations']
        self.assertEqual((notes['job-manager/run'], notes['job-manager/generation']), ('alpha', '1'))
        self.assertEqual(self.generation()['generation'], 1)
        self.assertEqual((self.state / 'names' / 'mgr-w00').read_text().strip(), 'alpha')
        accepted = json.loads((self.state / 'runs/alpha/accepted.json').read_text())
        self.assertEqual((accepted['pool'], notes['job-manager/spec']), ('mgr-w00', accepted['digest']))

    def test_the_bytes_sent_are_the_bytes_validated(self):
        self.started()
        spec, _ = parse_spec(run_spec(), self.policy)
        expected = prepare_job(spec, self.policy, generation=1, name='mgr-w00', holder='holder-a')
        self.assertEqual(self.api.raw_posts, [expected])

    def test_running_job_is_left_alone(self):
        manager = self.started()
        self.api.run('mgr-w00')
        before = len(self.mutations())
        for _ in range(5):
            self.at(manager, 30)
        self.assertEqual(len(self.mutations()), before)

    def test_stop_with_a_running_job_tombstones_then_deletes_in_the_foreground(self):
        manager = self.started()
        self.api.run('mgr-w00')
        uid = self.api.jobs['mgr-w00']['metadata']['uid']
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/STOP').write_text('')
        self.at(manager, 30)
        self.assertEqual(self.tomb()['outcome'], 'stopped')
        self.assertEqual(self.api.deleted, [('mgr-w00', uid, 'Foreground')])
        self.at(manager, 30)
        self.assertEqual(len(self.api.deleted), 1, 'a Job being deleted is not deleted again')
        self.api.collect()
        self.at(manager, 30)
        self.assertFalse((self.state / 'names/mgr-w00').exists(), 'the name is released once the Job is gone')

    def test_stop_without_a_job_only_tombstones(self):
        (self.state / 'PAUSE').write_text('')
        manager = self.started()
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/STOP').write_text('')
        self.at(manager, 30)
        self.assertEqual((self.tomb()['outcome'], self.mutations()), ('stopped', []))

    def test_complete_job_is_done_and_deleted(self):
        manager = self.started()
        self.api.complete('mgr-w00')
        self.at(manager, 30)
        self.assertEqual(self.tomb()['outcome'], 'done')
        self.assertEqual(len(self.api.deleted), 1)
        self.api.collect()
        self.at(manager, 300)
        self.assertEqual(len(self.posts()), 1, 'a done run is never re-created')

    def test_completion_marker_waits_for_a_running_job_then_closes(self):
        manager = self.started()
        self.api.run('mgr-w00')
        self.write('runs/alpha/DONE')
        self.at(manager, 30)
        self.assertEqual((self.tomb(), self.api.deleted), (None, []), 'a running Job is left to finish')
        self.api.fail('mgr-w00', 'DeadlineExceeded')
        self.at(manager, 30)
        self.assertEqual(self.tomb()['outcome'], 'done')
        self.assertEqual(len(self.api.deleted), 1)

    def test_deadline_with_generations_left_deletes_then_creates_the_next(self):
        manager = self.started(run_spec(max_generations=3))
        self.api.fail('mgr-w00', 'DeadlineExceeded')
        self.at(manager, 9000)
        self.assertEqual((self.tomb(), len(self.api.deleted)), (None, 1))
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1, 'the next generation waits until the Job is gone')
        self.api.collect()
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 2)
        self.assertEqual(self.api.jobs['mgr-w00']['metadata']['annotations']['job-manager/generation'], '2')

    def test_deadline_with_generations_exhausted_halts_and_keeps_the_job_six_hours(self):
        manager = self.started(run_spec(max_generations=1))
        failed_at = self.clock.wall_time + 9000
        self.api.fail('mgr-w00', 'DeadlineExceeded', at=failed_at)
        self.at(manager, 9030)
        self.assertEqual(self.tomb()['outcome'], 'halted')
        self.assertIn('generations exhausted', self.tomb()['reason'])
        self.at(manager, 5 * 3600)
        self.assertEqual(self.api.deleted, [], 'kept for six hours from the condition time')
        self.at(manager, 3600)
        self.assertEqual(len(self.api.deleted), 1)
        self.api.collect()
        self.at(manager, 30)
        self.assertFalse((self.state / 'names/mgr-w00').exists())
        self.assertEqual(len(self.posts()), 1)

    def test_other_failures_halt_with_the_reason_and_are_never_recreated(self):
        manager = self.started(run_spec(max_generations=5))
        self.api.fail('mgr-w00', 'FailedIndexes', 'Job has failed indexes')
        self.at(manager, 30)
        self.assertEqual(self.tomb()['outcome'], 'halted')
        self.assertIn('FailedIndexes', self.tomb()['reason'])
        self.at(manager, 7 * 3600)
        self.api.collect()
        self.at(manager, 3600)
        self.assertEqual(len(self.posts()), 1)

    def test_a_job_being_deleted_is_waited_for_and_counted(self):
        manager = self.started(run_spec(max_generations=2))
        self.api.fail('mgr-w00', 'DeadlineExceeded')
        self.at(manager, 9000)
        self.assertIsNotNone(self.api.jobs['mgr-w00']['metadata'].get('deletionTimestamp'))
        self.at(manager, 30)
        self.assertEqual(self.status()['in_use']['pods'], 1, 'a deleting Job still holds capacity')
        self.assertEqual(len(self.posts()), 1)

    def test_no_job_and_completion_marker_closes(self):
        (self.state / 'PAUSE').write_text('')
        manager = self.started()
        self.write('runs/alpha/DONE')
        self.at(manager, 30)
        self.assertEqual((self.tomb()['outcome'], self.posts()), ('done', []))

    def test_no_job_and_pause_does_nothing(self):
        (self.state / 'PAUSE').write_text('')
        manager = self.started()
        self.at(manager, 300)
        self.assertEqual((self.tomb(), self.posts()), (None, []))
        (self.state / 'PAUSE').unlink()
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/PAUSE').write_text('')
        self.at(manager, 300)
        self.assertEqual(self.posts(), [])
        (self.state / 'control/alpha/PAUSE').unlink()
        self.write('runs/alpha/PAUSE')
        spec_paused = run_spec('beta', pause_marker='runs/beta/PAUSE')
        self.write('runs/beta/PAUSE')
        self.submit(spec_paused)
        self.at(manager, 30)
        self.assertEqual([p for p in self.api.jobs], ['mgr-w00'], 'alpha starts; beta holds on its declared marker')

    def test_no_job_with_generations_used_up_halts(self):
        manager = self.started(run_spec(max_generations=1))
        del self.api.jobs['mgr-w00']   # gone without a trace (for example removed by someone else)
        self.at(manager, 120)
        self.assertEqual(self.tomb()['outcome'], 'halted')
        self.assertEqual(len(self.posts()), 1)

    def test_no_job_and_no_capacity_waits(self):
        self.policy = make_policy(pods=3)
        self.api.pool = set(self.policy.pool())
        manager = self.started(run_spec('one', slots=2))
        self.submit(run_spec('two', slots=2))
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1)
        self.assertEqual(self.status()['runs']['two']['waiting'], 'capacity')
        self.assertEqual(m.holds_capacity(self.api.jobs['mgr-w00']), True)
        self.api.complete('mgr-w00')
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1, 'a Job being deleted still holds its capacity')
        self.api.collect()
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 2)

    def test_foreign_object_under_the_runs_name_holds_the_run(self):
        manager = self.started()
        foreign = {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': {'name': 'mgr-w00', 'uid': 'other'}, 'status': {}}
        self.api.jobs['mgr-w00'] = foreign
        self.at(manager, 30)
        self.assertIn('foreign', self.status()['runs']['alpha']['held'])
        self.at(manager, 300)
        self.assertEqual((self.api.deleted, len(self.posts()), self.tomb()), ([], 1, None))


class CapacityAndSpacingTest(Harness):
    def test_capacity_is_read_from_the_jobs_after_a_restart_with_lower_caps(self):
        self.started(run_spec('one', slots=2))
        self.api.run('mgr-w00')
        lowered = make_policy(pods=2)
        replacement = self.manager('holder-b', pol=lowered)
        self.submit(run_spec('two', slots=1))
        self.at(replacement, 1)
        self.at(replacement, 75)
        self.assertEqual(len(self.posts()), 1, 'two pods already in use under a cap of two')
        self.assertEqual(self.status()['in_use']['pods'], 2)

    def test_failed_and_complete_jobs_hold_nothing_unless_being_deleted(self):
        job = {'metadata': {}, 'spec': {'parallelism': 2, 'template': {'spec': {'containers': [
            {'resources': {'requests': {'cpu': '1', 'memory': '1Gi'}}}]}}}, 'status': {}}
        self.assertTrue(m.holds_capacity(job))
        job['status'] = {'conditions': [{'type': 'Failed', 'status': 'True'}]}
        self.assertFalse(m.holds_capacity(job))
        job['status'] = {'conditions': [{'type': 'FailureTarget', 'status': 'True'}]}
        self.assertTrue(m.holds_capacity(job), 'the interim condition: pods may still be terminating')
        job['status'] = {'conditions': [{'type': 'Complete', 'status': 'True'}]}
        job['metadata']['deletionTimestamp'] = 'x'
        self.assertTrue(m.holds_capacity(job))
        self.assertEqual(m.job_load(job), Caps(pods=2, cpu=Decimal(2), memory=Decimal(2 * 1024 ** 3), gpus=0))

    def test_creates_of_one_run_are_at_least_sixty_seconds_apart(self):
        manager = self.started(run_spec(max_generations=5))
        del self.api.jobs['mgr-w00']
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1)
        self.at(manager, 31)
        self.assertEqual(len(self.posts()), 2)

    def test_a_future_create_time_is_measured_from_now_on_the_monotonic_clock(self):
        manager = self.started(run_spec(max_generations=5))
        del self.api.jobs['mgr-w00']
        self.clock.wall_time -= 3600   # the wall clock steps back an hour
        self.at(manager, 1)
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1)
        self.at(manager, 31)
        self.assertEqual(len(self.posts()), 2)


class CrashTest(Harness):
    """One test per crash step of DESIGN revision 4, section 5."""

    def test_after_claim_before_acceptance(self):
        self.submit(run_spec())
        self.points['claimed'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.points.clear()
        self.at(self.manager(), 1)
        self.assertEqual(json.loads((self.state / 'runs/alpha/accepted.json').read_text())['pool'], 'mgr-w00')
        self.assertEqual(len(self.posts()), 1)

    def test_after_acceptance_before_the_inbox_file_is_removed(self):
        self.submit(run_spec())
        self.points['accepted'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.points.clear()
        self.at(self.manager(), 1)
        self.assertEqual(len(self.events('ACCEPT_CONFIRMED')), 1)
        self.assertFalse((self.state / 'refused').exists() and list((self.state / 'refused').glob('*.json')))
        self.assertEqual(len(self.posts()), 1)

    def test_after_the_generation_is_written_before_the_create(self):
        self.submit(run_spec(max_generations=3))
        self.points['generation-written'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.points.clear()
        manager = self.manager()
        self.at(manager, 30)
        self.assertEqual(self.posts(), [], 'creates of one run stay sixty seconds apart')
        self.at(manager, 31)
        self.assertEqual(len(self.api.jobs), 1)
        self.assertEqual(self.api.jobs['mgr-w00']['metadata']['annotations']['job-manager/generation'], '2',
                         'one generation number is skipped; nothing runs twice')

    def test_create_response_lost(self):
        self.submit(run_spec())
        self.api.create_faults.append((504, True, None))
        manager = self.manager()
        self.at(manager)
        self.at(manager, 120)
        self.assertEqual((len(self.posts()), len(self.api.jobs)), (1, 1))
        self.assertEqual(len(self.events('CREATE_FAILED')), 1)

    def test_after_create_before_anything_else(self):
        self.submit(run_spec())
        self.points['created'] = crash
        with self.assertRaises(Crash):
            self.at(self.manager())
        self.points.clear()
        self.at(self.manager(), 120)
        self.assertEqual(len(self.posts()), 1)

    def test_after_tombstone_before_delete(self):
        manager = self.started()
        self.api.complete('mgr-w00')
        self.points['tombstoned'] = crash
        with self.assertRaises(Crash):
            self.at(manager, 30)
        self.points.clear()
        self.assertEqual(self.api.deleted, [])
        self.at(self.manager(), 30)
        self.assertEqual(len(self.api.deleted), 1, 'the closed run\'s Job is deleted by cleanup')

    def test_delete_response_lost(self):
        manager = self.started()
        self.api.complete('mgr-w00')
        self.api.delete_faults.append((503, True))
        self.at(manager, 30)
        self.assertEqual(len(self.events('DELETE_FAILED')), 1)
        self.at(manager, 30)
        self.assertEqual(len(self.api.deleted), 1, 'the next GET shows it being deleted')
        self.api.collect()
        self.at(manager, 30)
        self.assertFalse((self.state / 'names/mgr-w00').exists())

    def test_a_job_that_vanishes_without_a_marker_runs_one_more_bounded_generation(self):
        manager = self.started(run_spec(max_generations=2))
        del self.api.jobs['mgr-w00']   # for example removed by its TTL while the manager was away
        self.at(manager, 120)
        self.assertEqual(len(self.posts()), 2)
        del self.api.jobs['mgr-w00']
        self.at(manager, 120)
        self.assertEqual((len(self.posts()), self.tomb()['outcome']), (2, 'halted'))


class TwoManagersTest(Harness):
    """Two managers, one fake API server, one state directory."""

    def stale(self, manager):
        """A manager that has not yet noticed it lost the Lease: it believes it leads."""
        manager.lease.leading, manager.lease.deadline = True, self.clock.mono_time + 10 ** 6
        manager.lease.ensure = lambda: True

    def test_both_accept_the_same_spec_once(self):
        first, second = self.manager('holder-a'), self.manager('holder-b')
        self.stale(second)
        self.submit(run_spec())
        self.points['claimed'] = lambda: (self.points.clear(), second.run_once())
        self.at(first)
        self.at(first, 1)
        self.at(second, 1)
        self.assertEqual((len(self.api.jobs), len(self.posts())), (1, 1))
        self.assertEqual(len(list((self.state / 'names').iterdir())), 1)

    def test_a_racing_create_is_adopted_or_refused_never_duplicated(self):
        self.started(run_spec(max_generations=5))
        second = self.manager('holder-b')
        self.stale(second)
        second.observe()
        second.load_runs()
        run = second.runs['alpha']
        second.create(run, 1)
        self.assertEqual(len(self.posts()), 1, 'the generation record already shows 1: no second attempt')
        second.create(run, 2)
        self.assertEqual(len(self.events('REFUSED')), 1, 'a different generation is refused with an alert')
        self.assertEqual((len(self.api.jobs), self.generation()['generation']), (1, 2), 'one generation number wasted')
        del self.api.jobs['mgr-w00']
        spec, _ = parse_spec(run_spec(max_generations=5), self.policy)

        def plant():   # another manager creates the same generation between our record and our POST
            job = json.loads(prepare_job(spec, self.policy, generation=3, name='mgr-w00', holder='holder-a'))
            job['metadata']['uid'], job['status'] = 'u3', {}
            self.api.jobs['mgr-w00'] = job
        self.points['generation-written'] = plant
        second.create(run, 3)
        self.assertEqual((len(self.events('ADOPT')), len(self.api.jobs)), (1, 1))

    def test_a_stale_manager_only_deletes_what_the_leader_would(self):
        first = self.started()
        second = self.manager('holder-b')
        self.stale(second)
        self.api.complete('mgr-w00')
        self.at(first, 30)
        self.at(second, 1)
        self.at(second, 1)
        self.assertEqual(len(self.api.deleted), 1, 'the stale manager sees the deletion and does nothing')

    def test_standby_takes_over_only_after_a_full_term_on_its_own_clock(self):
        self.started()
        standby = self.manager('holder-b')
        self.at(standby, 1)
        self.at(standby, 60)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-a')
        self.at(standby, 15)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-b')
        self.assertEqual(len(self.posts()), 1)


class LeaseTest(Harness):
    def test_renewal_conflict_means_not_leader_this_pass(self):
        manager = self.started()
        self.api.conflict_puts = 1
        self.submit(run_spec('beta'))
        self.at(manager, 40)
        self.assertEqual(manager.mode, 'standby')
        self.assertEqual(len(self.posts()), 1)
        self.assertFalse(manager.lease.leading)

    def test_conflict_during_a_slow_pass_stops_it_before_any_change(self):
        self.submit(run_spec())
        manager = self.manager()

        def slow():
            self.clock.advance(40)
            self.api.conflict_puts = 1
        self.points['claimed'] = slow
        with self.assertRaises(LostLeadership):
            self.at(manager)
        self.assertEqual(self.mutations(), [])
        self.assertFalse((self.state / 'runs/alpha/accepted.json').exists())

    def test_slow_pass_renews_before_mutating(self):
        self.submit(run_spec())
        manager = self.manager()
        self.points['claimed'] = lambda: self.clock.advance(40)
        self.at(manager)
        self.assertEqual(sum(1 for r in self.api.requests if r[0] == 'PUT'), 2)
        self.assertEqual(len(self.posts()), 1)

    def test_api_outage_stops_mutation(self):
        manager = self.started()
        manager.client = manager.lease.client = self.client(url='http://127.0.0.1:9')
        self.write('runs/alpha/DONE')
        self.at(manager, 20)
        self.at(manager, 20)
        self.assertEqual(manager.mode, 'standby')
        self.assertIsNone(self.tomb())


class StatusTest(Harness):
    def test_status_shows_the_jobs_own_counts_and_flags_a_short_run(self):
        manager = self.started(run_spec(slots=2))
        self.api.run('mgr-w00', ready=1)
        self.api.jobs['mgr-w00']['status'].update(completedIndexes='', failedIndexes='')
        self.at(manager, 30)
        job = self.status()['runs']['alpha']['job']
        self.assertEqual((job['active'], job['ready'], job['generation']), (2, 1, 1))
        self.assertFalse(self.status()['runs']['alpha']['under_ready'])
        self.at(manager, 16 * 60)
        self.assertTrue(self.status()['runs']['alpha']['under_ready'])
        self.assertEqual(len(self.mutations()), 1, 'a display flag only')

    def test_not_initialised_does_nothing(self):
        (self.state / 'INITIALIZED.json').unlink()
        self.submit(run_spec())
        self.at(self.manager())
        self.assertEqual((self.api.requests, self.status()['mode']), ([], 'not-initialized'))
        with self.assertRaises(SystemExit):
            initialize(self.data / 'other', NAME, T0) or initialize(self.data / 'other', NAME, T0)


class InboxTest(Harness):
    def test_hostile_entries_are_refused_and_a_neighbour_succeeds(self):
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
        self.assertEqual(len(self.posts()), 1)
        refusals = {p.name.split('-2')[0]: json.loads(p.read_text()) for p in (self.state / 'refused').glob('*.json')}
        self.assertEqual(len(refusals), 9)
        expect = {'adir': 'not a regular file', 'fifo': 'not a regular file', 'link': 'not a regular file',
                  'big': 'larger than', 'deep': 'invalid JSON', 'nan': 'invalid JSON', 'dup': 'invalid JSON',
                  'bytes': 'invalid JSON', 'withheld': 'version must be'}
        for label, fragment in expect.items():
            with self.subTest(label):
                self.assertTrue(any(fragment in r for r in refusals[label]['reasons']), refusals[label])
        self.assertEqual(list(inbox.iterdir()), [])
        everything = json.dumps(refusals) + ' '.join(self.logs)
        self.assertNotIn(WORD, everything.lower())

    def test_duplicate_run_id_is_refused(self):
        manager = self.started()
        self.submit(run_spec(slots=2), 'again.json')
        self.at(manager, 30)
        self.assertEqual(len(list((self.state / 'refused').glob('again-*.json'))), 1)

    def test_a_closed_run_id_is_never_reused(self):
        manager = self.started()
        self.api.complete('mgr-w00')
        self.at(manager, 30)
        self.submit(run_spec(slots=2), 'again.json')
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1)

    def test_open_runs_are_bounded(self):
        (self.state / 'PAUSE').write_text('')
        manager = self.manager()
        for index in range(m.MAX_OPEN_RUNS + 1):
            self.submit(run_spec(f'run-{index:02d}'))
        self.at(manager)
        self.assertEqual(len(list((self.state / 'refused').glob('*.json'))), 1)


class PathTest(Harness):
    def test_spec_paths_cannot_escape_or_reach_the_state_directory(self):
        for field in ('marker_dir', 'done_marker', 'pause_marker'):
            for path in ('mgr-state/x', 'mgr-state', '../x', '/abs', 'a/../../x', 'a//b', ''):
                with self.subTest(field=field, path=path):
                    spec, reasons = parse_spec(run_spec(**{field: path}), self.policy)
                    self.assertIsNone(spec)

    def test_markers_resolving_outside_are_ignored(self):
        (self.data / 'runs/alpha').mkdir(parents=True)
        outside = Path(self.tmp.name) / 'outside'
        outside.write_text('x')
        (self.data / 'runs/alpha/DONE').symlink_to(self.state / 'INITIALIZED.json')
        (self.data / 'runs/alpha/PAUSE').symlink_to(outside)
        manager = self.started(run_spec(pause_marker='runs/alpha/PAUSE'))
        self.assertEqual(len(self.posts()), 1, 'a pause marker resolving outside the volume is ignored')
        del self.api.jobs['mgr-w00']
        self.at(manager, 120)
        self.assertNotEqual((self.tomb() or {}).get('outcome'), 'done', 'a done marker resolving into the state dir is ignored')

    def test_published_markers_and_logs_stay_under_the_marker_dir(self):
        spec, _ = parse_spec(run_spec(), self.policy)
        job = json.loads(prepare_job(spec, self.policy, generation=1, name='mgr-w00', holder='h'))
        env = {e['name']: e for e in job['spec']['template']['spec']['containers'][0]['env']}
        self.assertEqual(env['JOB_MARKER_DIR']['value'], '/shared/runs/alpha/markers')


def mutate(**edits):
    """A run spec with edits at paths: j = Job, js = Job spec, pm = pod metadata, p = pod spec, c = container."""
    spec = run_spec()
    roots = {'r': spec, 'j': spec['template'], 'js': spec['template']['spec'],
             'pm': spec['template']['spec']['template']['metadata'],
             'pt': spec['template']['spec']['template'],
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
VOLUMES = template()['spec']['template']['spec']['volumes']
RES = {'cpu': '1', 'memory': '1Gi'}

ROWS = [
    # run spec
    ('run-spec unknown key', mutate(r__extra=1), 'unknown fields'),
    ('per_pod unknown key', mutate(r__per_pod={'cpu': '1', 'memory': '1Gi', 'gpus': 0, 'x': 1}), 'per_pod must have exactly'),
    ('per_pod gpus', mutate(r__per_pod={'cpu': '1', 'memory': '1Gi', 'gpus': 1}), 'GPU jobs are not supported'),
    ('placement unknown key', mutate(r__placement={'x': 1}), 'placement accepts only'),
    ('placement node name', mutate(r__placement={'only_nodes': ['Bad_Node']}), 'node names'),
    ('max_generations high', mutate(r__max_generations=21), 'max_generations must be'),
    ('backoff_per_index high', mutate(r__backoff_per_index=21), 'backoff_per_index must be'),
    ('duplicate paths', mutate(r__pause_marker='runs/alpha/DONE'), 'must differ'),
    ('pod_shared_mount root', mutate(r__pod_shared_mount='/'), 'pod_shared_mount must be'),
    # Job level
    ('apiVersion', mutate(j__apiVersion='batch/v2'), 'job must be a batch/v1 Job'),
    ('kind', mutate(j__kind='CronJob'), 'job must be a batch/v1 Job'),
    ('job status', mutate(j__status={}), 'template: fields not allowed'),
    *[(f'job metadata.{f}', mutate(**{f'j__metadata__{f}': v}), 'template metadata: fields not allowed') for f, v in (
        ('name', 'x'), ('generateName', 'x'), ('namespace', 'x'), ('ownerReferences', []), ('finalizers', ['x']),
        ('uid', 'x'), ('resourceVersion', '1'))],
    ('job reserved label', mutate(j__metadata__labels={'app.kubernetes.io/managed-by': 'x'}), 'without reserved keys'),
    ('job reserved annotation', mutate(j__metadata__annotations={'job-manager/run': 'x'}), 'without reserved keys'),
    *[(f'spec.{f}', mutate(**{f'js__{f}': v}), 'template spec: fields not allowed') for f, v in (
        ('completionMode', 'Indexed'), ('completions', 2), ('parallelism', 1), ('backoffLimit', 0),
        ('backoffLimitPerIndex', 1), ('maxFailedIndexes', 0), ('podFailurePolicy', {}), ('ttlSecondsAfterFinished', 60),
        ('suspend', True), ('selector', {}), ('manualSelector', True), ('successPolicy', {}),
        ('podReplacementPolicy', 'Failed'), ('managedBy', 'x'))],
    ('spec.activeDeadlineSeconds absent', mutate(js__activeDeadlineSeconds=DELETE), 'template spec: missing'),
    ('spec.activeDeadlineSeconds short', mutate(js__activeDeadlineSeconds=599), 'activeDeadlineSeconds must be'),
    ('spec.activeDeadlineSeconds long', mutate(js__activeDeadlineSeconds=7 * 86400 + 1), 'activeDeadlineSeconds must be'),
    # pod template
    *[(f'pod metadata.{f}', mutate(**{f'pm__{f}': v}), 'pod template metadata: fields not allowed') for f, v in (
        ('annotations', {}), ('finalizers', ['x']), ('name', 'x'), ('generateName', 'x'), ('namespace', 'x'))],
    ('pod reserved label', mutate(pm__labels={'job-manager/run': 'x'}), 'without reserved keys'),
    *[(f'pod {f}', mutate(**{f'p__{f}': v}), 'pod: fields not allowed') for f, v in (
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
    ('pod grace too long', mutate(p__terminationGracePeriodSeconds=121), 'terminationGracePeriodSeconds must be'),
    ('pod tolerations', mutate(p__tolerations=[{'operator': 'Exists'}]), 'tolerations must be from the allowed list'),
    ('pod nodeSelector', mutate(p__nodeSelector={'k': 5}), 'nodeSelector must be a label map'),
    # affinity
    ('affinity unknown kind', mutate(p__affinity={'x': {}}), 'pod affinity: fields not allowed'),
    ('pod term namespaces', mutate(p__affinity={'podAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {}, 'topologyKey': 'kubernetes.io/hostname', 'namespaces': ['other']}]}}), 'fields not allowed'),
    ('pod term topologyKey', mutate(p__affinity={'podAntiAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {}, 'topologyKey': 'zone'}]}}), 'topologyKey must be'),
    ('pod term missing labelSelector', mutate(p__affinity={'podAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'topologyKey': 'kubernetes.io/hostname'}]}}), 'missing'),
    ('preferred weight', mutate(p__affinity={'podAffinity': {'preferredDuringSchedulingIgnoredDuringExecution': [
        {'weight': 101, 'podAffinityTerm': {'labelSelector': {}, 'topologyKey': 'kubernetes.io/hostname'}}]}}), 'weight must be'),
    ('expression operator', mutate(p__affinity={'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': [{'matchExpressions': [{'key': 'k', 'operator': 'Gt', 'values': ['1']}]}]}}}), 'invalid operator'),
    ('expression key', mutate(p__affinity={'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': [{'matchExpressions': [{'key': 'bad key', 'operator': 'In', 'values': ['1']}]}]}}}), 'invalid key'),
    ('nodeSelectorTerms empty', mutate(p__affinity={'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': []}}}), 'nodeSelectorTerms must be'),
    ('node term matchFields', mutate(p__affinity={'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': [{'matchExpressions': [], 'matchFields': []}]}}}), 'fields not allowed'),
    # volumes
    *[(f'volume {kind}', mutate(p__volumes=[*VOLUMES, {'name': 'v', kind: {}}]), 'only emptyDir, the shared claim')
      for kind in ('secret', 'configMap', 'projected', 'downwardAPI', 'csi', 'ephemeral', 'nfs', 'image', 'gitRepo', 'iscsi')],
    ('volume without a source', mutate(p__volumes=[*VOLUMES, {'name': 'v'}]), 'only emptyDir, the shared claim'),
    ('volume two sources', mutate(p__volumes=[*VOLUMES, {'name': 'v', 'emptyDir': {}, 'secret': {}}]), 'only emptyDir'),
    ('volume hostPath on a claim instance', mutate(p__volumes=[*VOLUMES, {'name': 'v', 'hostPath': {'path': '/etc'}}]),
     'host path must be exactly the shared volume root'),
    ('volume other claim', mutate(p__volumes=[*VOLUMES, {'name': 'v', 'persistentVolumeClaim': {'claimName': 'other'}}]),
     'claim is not the shared volume'),
    ('volume claim extra field', mutate(p__volumes__0__persistentVolumeClaim={'claimName': 'data', 'x': 1}), 'fields not allowed'),
    ('volume bad name', mutate(p__volumes__1__name='Bad_Name'), 'valid name'),
    ('volume duplicate name', mutate(p__volumes=[*VOLUMES, {'name': 'shm', 'emptyDir': {}}]), 'duplicate name'),
    ('emptyDir medium', mutate(p__volumes__1__emptyDir={'medium': 'HugePages'}), 'medium must be'),
    ('emptyDir sizeLimit too large', mutate(p__volumes__1__emptyDir={'sizeLimit': '129Gi'}), 'sizeLimit above'),
    ('emptyDir sizeLimit invalid', mutate(p__volumes__1__emptyDir={'sizeLimit': '1e3'}), 'invalid quantity'),
    # container
    *[(f'container {f}', mutate(**{f'c__{f}': v}), 'container: fields not allowed') for f, v in (
        ('securityContext', {'privileged': False}), ('ports', [{'containerPort': 1, 'hostPort': 1}]), ('lifecycle', {}),
        ('livenessProbe', {}), ('readinessProbe', {}), ('startupProbe', {}), ('stdin', True), ('tty', True),
        ('workingDir', '/x'), ('imagePullPolicy', 'Always'), ('envFrom', []), ('volumeDevices', []),
        ('resizePolicy', []), ('restartPolicy', 'Always'), ('terminationMessagePath', '/x'))],
    ('container name', mutate(c__name='Bad_Name'), 'container name must be'),
    ('container image tag', mutate(c__image='python:3.13-slim'), 'pinned by sha256'),
    ('container args', mutate(c__args=[1]), 'container args must be'),
    ('container command empty', mutate(c__command=[]), 'container command must be'),
    *[(f'env valueFrom {kind}', mutate(c__env=[{'name': 'A', 'valueFrom': {kind: {}}}]), 'only literal name/value') for kind in (
        'secretKeyRef', 'configMapKeyRef', 'fieldRef', 'resourceFieldRef')],
    ('env duplicate name', mutate(c__env=[{'name': 'A', 'value': '1'}, {'name': 'A', 'value': '2'}]), 'duplicate name'),
    ('env bad name', mutate(c__env=[{'name': '1A', 'value': '1'}]), 'only literal name/value'),
    *[(f'env reserved {n}', mutate(c__env=[{'name': n, 'value': '1'}]), 'set by the manager') for n in (
        'JOB_RUN', 'JOB_GENERATION', 'JOB_MARKER_DIR', 'JOB_NODE', 'JOB_POD', 'JOB_COMPLETION_INDEX',
        'NVIDIA_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')],
    *[(f'resource {key}', mutate(c__resources={'requests': {**RES, key: '1'}, 'limits': {**RES, key: '1'}}),
       'resources.requests: fields not allowed') for key in ('nvidia.com/gpu', 'example.com/device', 'hugepages-2Mi')],
    ('resources.claims', mutate(c__resources__claims=[]), 'container resources: fields not allowed'),
    ('requests differ from limits', mutate(c__resources__limits={'cpu': '2', 'memory': '1Gi'}), 'requests must equal limits'),
    ('requests and limits name different resources', mutate(
        c__resources={'requests': {**RES, 'ephemeral-storage': '1Gi'}, 'limits': dict(RES)}), 'name the same resources'),
    ('cpu differs from per_pod', mutate(c__resources={'requests': {'cpu': '2', 'memory': '1Gi'},
                                                       'limits': {'cpu': '2', 'memory': '1Gi'}}), 'must equal per_pod cpu'),
    ('memory differs from per_pod', mutate(c__resources={'requests': {'cpu': '1', 'memory': '2Gi'},
                                                          'limits': {'cpu': '1', 'memory': '2Gi'}}), 'must equal per_pod memory'),
    ('ephemeral-storage mismatch', mutate(c__resources={'requests': {**RES, 'ephemeral-storage': '1Gi'},
                                                        'limits': {**RES, 'ephemeral-storage': '2Gi'}}), 'requests must equal limits'),
    ('ephemeral-storage above the ceiling', mutate(c__resources={'requests': {**RES, 'ephemeral-storage': '41Gi'},
                                                                 'limits': {**RES, 'ephemeral-storage': '41Gi'}}), 'above the ceiling'),
    ('exponent quantity', mutate(c__resources__requests__cpu='1e3m'), 'invalid quantity'),
    *[(f'volumeMount {key}', mutate(**{f'c__volumeMounts__0__{key}': 'x'}), 'volumeMount 0: fields not allowed')
      for key in ('subPath', 'subPathExpr', 'mountPropagation', 'recursiveReadOnly')],
    ('volumeMount unknown volume', mutate(c__volumeMounts__1__name='nope'), 'unknown volume'),
    ('volumeMount path not normalised', mutate(c__volumeMounts__1__mountPath='/dev//shm'), 'normalised absolute path'),
    ('volumeMount duplicate path', mutate(c__volumeMounts__1__mountPath='/shared'), 'duplicate mountPath'),
    ('volumeMount readOnly type', mutate(c__volumeMounts__1__readOnly='yes'), 'readOnly must be a boolean'),
    ('shared mount read-only', mutate(c__volumeMounts__0__readOnly=True), 'writable mount of the whole shared volume'),
    ('shared mount missing', mutate(r__pod_shared_mount='/elsewhere'), 'pod_shared_mount must be exactly one'),
    # words
    ('word in command', mutate(c__command=['/bin/sh', '-c', f'run {WORD}']), 'deny-listed word'),
    ('word in a label', mutate(j__metadata__labels={'group': WORD}), 'deny-listed word'),
    ('word, full-width', mutate(c__env=[{'name': 'A', 'value': 'ＦＯＲＢＩＤＤＥＮＷＯＲＤ'}]), 'deny-listed word'),
]


class ConformanceTest(unittest.TestCase):
    policy = make_policy()

    def test_launcher_shaped_template_is_accepted(self):
        self.assertEqual(parse_spec(run_spec(), self.policy)[1], [])

    def test_every_row_is_refused_for_its_reason(self):
        for description, raw, reason in ROWS:
            with self.subTest(description):
                spec, reasons = parse_spec(raw, self.policy)
                self.assertIsNone(spec)
                self.assertTrue(any(reason in r for r in reasons), (reason, reasons))
                self.assertFalse(any(r.startswith('validation failed (') for r in reasons), 'a schema refusal, not the fallback')

    def test_wrong_types_at_every_depth_get_schema_refusals(self):
        pod = ('template', 'spec', 'template', 'spec')
        container = pod + ('containers', 0)

        def at(path, value):
            spec = run_spec()
            target = spec
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return spec
        cases = [at(('template',), []), at(('template', 'metadata'), None), at(('template', 'spec'), 'x'),
                 at(('template', 'spec', 'template'), 5), at(('template', 'spec', 'template', 'metadata'), []),
                 at(pod, None), at(pod + ('containers',), 'x'), at(pod + ('containers',), [5]),
                 at(container + ('env',), {}), at(container + ('env',), [5]), at(container + ('resources',), []),
                 at(container + ('resources', 'requests'), 'x'), at(pod + ('volumes',), 'x'), at(pod + ('volumes',), [5]),
                 at(container + ('volumeMounts',), [None]), at(pod + ('affinity',), []),
                 at(pod + ('affinity', 'podAffinity'), 5), at(pod + ('tolerations',), {}),
                 at(container + ('command',), 'x'), at(('template', 'metadata', 'labels'), []),
                 at(('per_pod',), {'cpu': 1, 'memory': '1Gi', 'gpus': 0}), at(('slots',), True),
                 at(('slots',), 10 ** 30), at(('max_generations',), 1.5), at(('placement',), [])]
        for index, raw in enumerate(cases):
            with self.subTest(index):
                spec, reasons = parse_spec(raw, self.policy)
                self.assertIsNone(spec)
                self.assertTrue(reasons)
                self.assertFalse(any(r.startswith('validation failed (') for r in reasons), reasons)

    def test_unexpected_errors_fall_back_to_a_refusal(self):
        with mock.patch.object(spec_module, 'render_job', side_effect=RuntimeError('boom')):
            spec, reasons = parse_spec(run_spec(), self.policy)
        self.assertEqual((spec, reasons), (None, ['validation failed (RuntimeError)']))

    def test_host_path_instance_accepts_only_the_root(self):
        hostpath = make_policy(data_claim=None, data_hostpath='/mnt/shared/root')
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

    def test_ephemeral_storage_is_bounded_per_pod(self):
        ok = mutate(c__resources={'requests': {**RES, 'ephemeral-storage': '40Gi'}, 'limits': {**RES, 'ephemeral-storage': '40Gi'}})
        self.assertEqual(parse_spec(ok, self.policy)[1], [])

    def test_quantities_exactly(self):
        cases = {'0': Decimal(0), '1': Decimal(1), '9999999999999999': Decimal(9999999999999999),
                 '0.000000001': Decimal('0.000000001'), '1.5': Decimal('1.5'), '500m': Decimal('0.5'),
                 '1m': Decimal('0.001'), '1k': Decimal(1000), '1M': Decimal(10 ** 6), '1G': Decimal(10 ** 9),
                 '1T': Decimal(10 ** 12), '1Ki': Decimal(1024), '1Mi': Decimal(1024 ** 2), '1Gi': Decimal(1024 ** 3),
                 '1Ti': Decimal(1024 ** 4), '0.5Gi': Decimal(512 * 1024 ** 2), '128Gi': Decimal(128 * 1024 ** 3)}
        for text, value in cases.items():
            with self.subTest(text):
                self.assertEqual(quantity(text), value)
        self.assertEqual(quantity('1024Mi'), quantity('1Gi'))
        self.assertEqual(quantity('1000m'), quantity('1'))
        self.assertNotEqual(quantity('1G'), quantity('1Gi'))
        self.assertNotEqual(quantity('1000Mi'), quantity('1Gi'))
        for bad in ('1e3m', '1E3', '+1', '-1', ' 1', '1 ', '1GI', '1gi', '1Ei', '1P', '\u0661', '01', '1.', '.5', '',
                    1, None, '12345678901234567', '1.0000000001', '1Gi ', '1_000'):
            with self.subTest(bad), self.assertRaises(ValueError):
                quantity(bad)

    def test_strict_json(self):
        for data in (b'{"a": NaN}', b'{"a": Infinity}', b'{"a": -Infinity}', b'{"a": 1, "a": 2}', b'[' * 100000,
                     b'\xff', b' ' * 300000, b'1' * 5000):
            with self.subTest(data[:10]), self.assertRaises(Refused):
                load_json_bytes(data)

    def test_scrub(self):
        self.assertEqual(scrub('fine', (WORD,)), 'fine')
        self.assertNotIn(WORD, scrub(f'unknown fields: [{WORD.upper()}]', (WORD,)).lower())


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
            self.assertEqual(build_policy(self.args(tmp, max_pods='12')).caps.pods, 12)

    def test_refusals_at_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            for overrides in ({'max_pods': '13'}, {'max_cpu': '65'}, {'max_memory': '257Gi'}, {'max_gpus': '1'},
                              {'max_cpu': '1e2'}, {'deny_list_sha256': '0' * 64}, {'data_hostpath': '/'},
                              {'data_claim': None, 'data_hostpath': '/x/../y'}, {'state_subpath': '../x'},
                              {'name': 'Bad_Name'}):
                with self.subTest(overrides), self.assertRaises(SystemExit):
                    build_policy(self.args(tmp, **overrides))
            args = self.args(tmp)
            Path(tmp, 'deny-words.txt').unlink()
            with self.assertRaises(SystemExit):
                build_policy(args)


@unittest.skipUnless(os.path.exists('/bin/sh'), 'needs a POSIX shell')
class WrapperTest(unittest.TestCase):
    def run_wrapper(self, inner, *, marker_dir=None, terminate_after=None):
        tmp = tempfile.mkdtemp()
        self.addCleanup(subprocess.run, ['rm', '-rf', tmp])
        markers = marker_dir(tmp) if marker_dir else tmp + '/m'
        env = dict(os.environ, JOB_MARKER_DIR=markers, JOB_GENERATION='2', JOB_COMPLETION_INDEX='3', JOB_NODE='node-z',
                   JOB_POD='pod-a', JOB_RUN='alpha', PROOF=tmp + '/ran')
        process = subprocess.Popen(['/bin/sh', '-c', WRAPPER, 'job-wrap', '/bin/sh', '-c', inner], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        if terminate_after is not None:
            time.sleep(terminate_after)
            process.send_signal(signal.SIGTERM)
        code = process.wait(timeout=120)
        base = Path(markers, 'g2', 'i3')
        read = lambda name: json.loads((base / name).read_text()) if (base / name).is_file() else None
        return code, read('pod-a.start.json'), read('pod-a.exit.json'), Path(tmp, 'ran').exists(), base / 'pod-a.log'

    def test_markers_logs_and_exit_code(self):
        code, start, finish, ran, logs = self.run_wrapper('echo hello; touch "$PROOF"; exit 3')
        self.assertEqual((code, ran), (3, True))
        self.assertEqual((start['node'], start['pod']), ('node-z', 'pod-a'))
        self.assertEqual((finish['code'], finish['signal']), (3, ''))
        self.assertEqual(b''.join(p.read_bytes() for p in sorted(logs.iterdir())), b'hello\n')

    def test_unwritable_marker_dir_still_runs_the_workload(self):
        def blocked(tmp):
            Path(tmp, 'file').write_text('not a directory')
            return tmp + '/file/m'
        code, start, finish, ran, _ = self.run_wrapper('touch "$PROOF"; exit 4', marker_dir=blocked)
        self.assertEqual((code, start, finish, ran), (4, None, None, True))

    def test_logs_keep_the_first_and_last_parts(self):
        code, _, _, _, logs = self.run_wrapper("head -c 26214400 /dev/zero | tr '\\000' a")
        self.assertEqual(code, 0)
        parts = sorted(logs.iterdir())
        self.assertEqual([p.name for p in parts], ['part-00000', 'part-00001', 'part-00005', 'part-00006'])
        self.assertLessEqual(sum(p.stat().st_size for p in parts), 16 * 1024 * 1024)

    def test_termination_is_forwarded_and_recorded(self):
        code, _, finish, _, _ = self.run_wrapper('trap "exit 143" TERM; sleep 30 & wait', terminate_after=1.0)
        self.assertEqual(finish['signal'], 'TERM')
        self.assertNotEqual(code, 0)


if __name__ == '__main__':
    unittest.main()
