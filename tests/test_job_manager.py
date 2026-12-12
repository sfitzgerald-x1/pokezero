"""Behaviour tests for the job manager against an in-process fake API server.

The fake server grants exactly the rights the manager's Role grants (create Jobs;
get and delete only the pool names; get and update one Lease), records every
request at a single entry point before dispatch, keeps the raw bytes of every
create, enforces compare-and-swap on the Lease through its resourceVersion, and
stands in for the Job controller through explicit test controls. Each test fails
at teardown if any request fell outside the Role. Time is an injected clock.
All identifiers are synthetic.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import tempfile
import threading
import unittest
import uuid
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from job_manager import files as files_module
from job_manager import manager as m
from job_manager import spec as spec_module
from job_manager.cli import build_parser, build_policy, main as cli_main
from job_manager.kube import KubeClient
from job_manager.manager import Manager
from job_manager.spec import (Caps, Policy, Refused, byte_count, fold, load_json_bytes, milli_cpu, parse_spec,
                              prepare_job, quantity, scrub)
from job_manager.state import (MAX_CLOSED_RUNS, MAX_OPEN_RUNS, STATE_KEY, STATE_MAX_BYTES, Clock, check_state,
                               empty_state, encode_state)

NAME = 'mgr'
NAMESPACE = 'ns'
TOKENS = ('token-a', 'token-b')
T0 = 1_800_000_000.0
JOBS = f'/apis/batch/v1/namespaces/{NAMESPACE}/jobs'
LEASE = f'/apis/coordination.k8s.io/v1/namespaces/{NAMESPACE}/leases/{NAME}'
IMAGE = 'registry.example/base@sha256:' + '0' * 64
WORD = 'forbiddenword'
GI = 2 ** 30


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
        self.requests: list = []           # (method, path, token, lease holder at the time)
        self.raw_posts: list = []
        self.deleted: list = []
        self.delete_conflicts = 0
        self.create_faults: list = []      # {'status': int, 'store': bool}
        self.delete_faults: list = []      # {'status': int, 'apply': bool}
        self.put_faults: list = []         # 'conflict' or 'lost' (applied, then an error)
        self.get_faults: dict = {}         # job name -> number of failing GETs
        self.on_request = None             # called with (method, path) before dispatch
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
                    token = (self.headers.get('Authorization') or '')[len('Bearer '):]
                    api.requests.append((method, self.path, token, api.lease['spec'].get('holderIdentity')))
                    if api.on_request:
                        api.on_request(method, self.path)
                    if token not in TOKENS:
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
            if fault is None or fault['store']:
                if name in self.jobs:
                    return self.status(handler, 409, 'AlreadyExists')
                job = copy.deepcopy(body)
                job['metadata'].update(uid=str(uuid.uuid4()), namespace=NAMESPACE,
                                       creationTimestamp=stamp(self.clock.wall_time))
                job['status'] = {'active': 0, 'ready': 0}
                self.jobs[name] = job
            if fault is None:
                return handler.reply(201, self.jobs[name])
            if fault['status'] == 201:
                return handler.reply(201, dict(body, metadata=dict(body['metadata'], uid=str(uuid.uuid4()))))
            return self.status(handler, fault['status'], 'Injected')
        if path.startswith(JOBS + '/'):
            name = path[len(JOBS) + 1:]
            if method == 'GET' and self.get_faults.get(name):
                self.get_faults[name] -= 1
                return self.status(handler, 500, 'Injected')
            job = self.jobs.get(name)
            if job is None:
                return self.status(handler, 404, 'NotFound')
            if method == 'GET':
                return handler.reply(200, job)
            options = body or {}
            if (options.get('preconditions') or {}).get('uid') != job['metadata']['uid']:
                self.delete_conflicts += 1
                return self.status(handler, 409, 'Conflict', 'precondition failed: uid')
            fault = self.delete_faults.pop(0) if self.delete_faults else None
            if fault is None or fault['apply']:
                self.deleted.append((name, job['metadata']['uid'], options.get('propagationPolicy')))
                job['metadata']['deletionTimestamp'] = stamp(self.clock.wall_time)
                if fault is None:
                    return handler.reply(200, job)
            return self.status(handler, fault['status'], 'Injected')
        if method == 'GET':
            return handler.reply(200, self.lease)
        fault = self.put_faults.pop(0) if self.put_faults else None
        if fault == 'conflict' or body['metadata'].get('resourceVersion') != self.lease['metadata']['resourceVersion']:
            return self.status(handler, 409, 'Conflict')
        body['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)
        self.lease = copy.deepcopy(body)
        if fault == 'lost':
            return self.status(handler, 500, 'Injected')
        return handler.reply(200, body)

    # Job-controller and garbage-collector stand-ins
    def run(self, name, ready=None):
        job = self.jobs[name]
        slots = job['spec']['parallelism']
        job['status'] = {'active': slots, 'ready': slots if ready is None else ready, 'succeeded': 0, 'failed': 0}

    def complete(self, name):
        job = self.jobs[name]
        job['status'] = {'active': 0, 'succeeded': job['spec']['completions'], 'completedIndexes': '0', 'conditions': [
            {'type': 'Complete', 'status': 'True', 'lastTransitionTime': stamp(self.clock.wall_time)}]}

    def fail(self, name, reason):
        self.jobs[name]['status'] = {'active': 0, 'failed': 1, 'conditions': [
            {'type': 'Failed', 'status': 'True', 'reason': reason, 'lastTransitionTime': stamp(self.clock.wall_time)}]}

    def collect(self):
        """Finish foreground deletions: the pods are gone, the Jobs disappear."""
        for name in [n for n, j in self.jobs.items() if j['metadata'].get('deletionTimestamp')]:
            del self.jobs[name]

    def touch_lease(self):
        """A write by someone else: the next update carrying the old resourceVersion conflicts."""
        self.lease['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)

    def set_state(self, doc_or_text, holder=None):
        text = doc_or_text if isinstance(doc_or_text, str) else encode_state(doc_or_text)
        self.lease['metadata']['annotations'] = {STATE_KEY: text}
        self.lease['spec']['holderIdentity'] = holder
        self.touch_lease()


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
    spec = {'version': 2, 'run_id': run_id, 'template': template(), 'slots': slots,
            'per_pod': {'cpu': '1', 'memory': '1Gi', 'gpus': 0}, 'done_marker': f'runs/{run_id}/DONE'}
    spec.update(overrides)
    return spec


def make_policy(pods=8, **extra):
    return Policy(name=NAME, caps=Caps(pods, 64_000, 256 * GI), deny_words=(fold(WORD),),
                  data_claim=extra.pop('data_claim', 'data'), state_subpath='mgr-state', **extra)


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / 'data'
        self.state = self.data / 'mgr-state'
        cli_main(['init', '--state', str(self.state)])
        self.tokens = []
        for index, token in enumerate(TOKENS):
            path = Path(self.tmp.name) / f'token-{index}'
            path.write_text(token)
            self.tokens.append(path)
        self.clock = FakeClock()
        self.policy = make_policy()
        self.api = FakeApi(self.policy.pool(), self.clock)
        self.logs: list = []

    def tearDown(self):
        stray = [r[:2] for r in self.api.requests if not self.api.allowed(r[0], r[1])]
        self.api.close()
        self.tmp.cleanup()
        self.assertEqual(stray, [], 'requests outside the Role')

    def fresh(self):
        """A new fake server and state directory, for a test that loops over cases."""
        self.tearDown()
        self.setUp()

    def manager(self, holder='holder-a', pol=None, token=0):
        client = KubeClient(self.api.url, NAMESPACE, token_path=self.tokens[token], timeout=5)
        return Manager(client, pol or self.policy, self.state, self.data, holder=holder,
                       clock=self.clock.clock(), log=self.logs.append)

    def at(self, manager, seconds=0):
        self.clock.advance(seconds)
        manager.run_once()

    def submit(self, spec, filename=None):
        (self.state / 'inbox' / (filename or f'{spec["run_id"]}.json')).write_text(json.dumps(spec))

    def doc(self):
        return json.loads(self.api.lease['metadata']['annotations'][STATE_KEY])

    def entry(self, run_id='alpha'):
        return self.doc()['open'].get(run_id)

    def job(self, run_id='alpha'):
        return self.api.jobs.get(self.entry(run_id)['name'])

    def events(self, kind):
        lines = []
        for path in sorted(self.state.glob('log.jsonl*'), reverse=True):
            lines += [json.loads(line) for line in path.read_text().splitlines()]
        return [e for e in lines if e['event'] == kind]

    def status(self):
        return json.loads((self.state / 'status.json').read_text())

    def posts(self):
        return [r for r in self.api.requests if r[0] == 'POST']

    def deletes(self):
        return [r for r in self.api.requests if r[0] == 'DELETE']

    def mutations(self):
        return [r for r in self.api.requests if r[0] in ('POST', 'DELETE')]

    def started(self, spec=None, manager=None):
        """Accept a run (first pass) and create its first Job (a pass 60 s later)."""
        manager = manager or self.manager()
        self.submit(spec or run_spec())
        self.at(manager)
        self.at(manager, 60)
        return manager

    def write(self, relative, text=''):
        path = self.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def control(self, run_id, name):
        path = self.state / 'control' / (run_id or '') / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('')
        return path


class LifecycleTest(Harness):
    """One test per row of the lifecycle table (DESIGN revision 5.1, section 5)."""

    def test_acceptance_reserves_a_name_and_stores_the_spec_by_digest(self):
        manager = self.manager()
        spec = run_spec()
        self.submit(spec)
        self.at(manager)
        entry = self.entry()
        self.assertEqual((entry['phase'], entry['gen'], entry['posts'], entry['name']), ('waiting', 0, 0, f'{NAME}-w00'))
        stored = (self.state / 'specs' / f'{entry["digest"]}.json').read_bytes()
        self.assertEqual(hashlib.sha256(stored).hexdigest(), entry['digest'])
        self.assertEqual(json.loads(stored), spec)
        self.assertEqual(list((self.state / 'inbox').iterdir()), [])
        self.assertEqual(self.posts(), [], 'accepted runs are created on a later pass')

    def test_waiting_to_creating_records_the_post_before_sending_the_validated_bytes(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        recorded = []
        self.api.on_request = lambda method, path: method == 'POST' and recorded.append(self.entry())
        self.at(manager, 60)
        self.assertEqual(len(self.posts()), 1)
        self.assertEqual((recorded[0]['phase'], recorded[0]['gen'], recorded[0]['posts']), ('creating', 1, 1))
        spec, _ = parse_spec(run_spec(), self.policy)
        self.assertEqual(self.api.raw_posts[0], prepare_job(spec, self.policy, generation=1, name=f'{NAME}-w00'))
        job = self.api.jobs[f'{NAME}-w00']
        self.assertEqual((job['spec']['completionMode'], job['spec']['parallelism'], job['spec']['maxFailedIndexes']),
                         ('Indexed', 1, 0))

    def test_creating_with_its_job_present_becomes_live_and_a_running_job_is_left_alone(self):
        manager = self.started()
        self.api.run(self.entry()['name'])
        for _ in range(5):
            self.at(manager, 30)
        self.assertEqual(self.entry()['phase'], 'live')
        self.assertEqual(len(self.mutations()), 1)

    def test_complete_closes_as_done_and_deletes_in_the_foreground(self):
        manager = self.started()
        name, digest = self.entry()['name'], self.entry()['digest']
        uid = self.api.jobs[name]['metadata']['uid']
        self.api.complete(name)
        self.at(manager, 30)
        self.assertEqual(self.entry()['outcome'], 'done')
        self.assertEqual(self.api.deleted, [(name, uid, 'Foreground')])
        self.at(manager, 30)
        self.assertEqual(len(self.deletes()), 1, 'a Job being deleted is not deleted again')
        self.api.collect()
        self.at(manager, 30)
        self.assertIsNone(self.entry())
        self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'done'])
        self.assertFalse((self.state / 'specs' / f'{digest}.json').exists())

    def test_a_running_job_is_left_alone_when_the_completion_marker_appears(self):
        manager = self.started()
        self.write('runs/alpha/DONE')
        self.at(manager, 30)
        self.assertEqual(self.entry()['phase'], 'live')
        self.api.complete(self.entry()['name'])
        self.at(manager, 30)
        self.assertEqual(self.entry()['outcome'], 'done')

    def test_failed_with_the_marker_present_is_done(self):
        manager = self.started()
        self.write('runs/alpha/DONE')
        self.api.fail(self.entry()['name'], 'MaxFailedIndexesExceeded')
        self.at(manager, 30)
        self.assertEqual(self.entry()['outcome'], 'done')

    def test_deadline_with_generations_left_deletes_then_creates_the_next_after_it_is_gone(self):
        manager = self.started(run_spec(max_generations=3))
        name = self.entry()['name']
        self.clock.advance(600)
        self.api.fail(name, 'DeadlineExceeded')
        self.at(manager, 30)
        self.assertEqual((self.entry()['phase'], self.entry()['gen']), ('deleting', 1))
        self.assertEqual(len(self.deletes()), 1)
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1, 'no next generation while the Job is still being deleted')
        self.api.collect()
        self.at(manager, 30)
        self.assertEqual((self.entry()['phase'], self.entry()['gen'], self.entry()['posts']), ('creating', 2, 1))
        self.assertEqual(len(self.posts()), 2)
        self.assertEqual(self.api.jobs[name]['metadata']['annotations']['job-manager/generation'], '2')

    def test_a_deadline_failure_within_a_minute_of_creation_halts(self):
        manager = self.started(run_spec(max_generations=3))
        self.api.fail(self.entry()['name'], 'DeadlineExceeded')
        self.at(manager, 30)
        self.assertEqual(self.entry()['outcome'], 'halted: DeadlineExceeded')

    def test_deadline_with_generations_used_up_halts_and_keeps_the_job_six_hours(self):
        manager = self.started()
        name = self.entry()['name']
        self.clock.advance(600)
        self.api.fail(name, 'DeadlineExceeded')
        self.at(manager, 30)
        self.assertEqual(self.entry()['outcome'], 'halted: DeadlineExceeded')
        self.at(manager, 6 * 3600 - 120)
        self.assertEqual(self.deletes(), [], 'kept for inspection')
        self.assertIn('halted Job kept for inspection', self.status()['runs']['alpha']['flags'])
        self.at(manager, 120)
        self.assertEqual(len(self.deletes()), 1)
        self.api.collect()
        self.at(manager, 30)
        self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'halted'])
        self.assertEqual(len(self.posts()), 1)

    def test_other_failures_halt_and_are_never_recreated(self):
        manager = self.started(run_spec(max_generations=5))
        self.clock.advance(600)
        self.api.fail(self.entry()['name'], 'MaxFailedIndexesExceeded')
        for _ in range(4):
            self.at(manager, 30)
        self.assertEqual(self.entry()['outcome'], 'halted: MaxFailedIndexesExceeded')
        self.assertEqual(len(self.posts()), 1)

    def test_a_vanished_job_halts_and_is_never_recreated(self):
        manager = self.started(run_spec(max_generations=5))
        self.at(manager, 30)
        self.assertEqual(self.entry()['phase'], 'live')
        del self.api.jobs[self.entry()['name']]
        for _ in range(4):
            self.at(manager, 60)
        self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'halted'])
        self.assertEqual(len(self.posts()), 1)

    def test_a_vanished_job_with_the_marker_is_done(self):
        manager = self.started()
        self.at(manager, 30)
        self.write('runs/alpha/DONE')
        del self.api.jobs[self.entry()['name']]
        self.at(manager, 30)
        self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'done'])

    def test_pause_at_deleting_waits_and_resumes(self):
        manager = self.started(run_spec(max_generations=2))
        self.clock.advance(600)
        self.api.fail(self.entry()['name'], 'DeadlineExceeded')
        self.at(manager, 30)
        self.api.collect()
        pause = self.control(None, 'PAUSE')
        for _ in range(3):
            self.at(manager, 60)
        self.assertEqual((self.entry()['phase'], len(self.posts())), ('deleting', 1))
        pause.unlink()
        self.at(manager, 60)
        self.assertEqual((self.entry()['phase'], self.entry()['gen'], len(self.posts())), ('creating', 2, 2))

    def test_stop_in_every_phase_closes_and_deletes_at_once(self):
        for phase in ('waiting', 'creating', 'live'):
            with self.subTest(phase):
                self.fresh()
                if True:
                    manager = self.manager()
                    self.submit(run_spec())
                    self.at(manager)
                    if phase != 'waiting':
                        self.api.create_faults = [{'status': 201, 'store': phase == 'live'}]
                        self.at(manager, 60)
                    if phase == 'live':
                        self.api.run(self.entry()['name'])
                        self.at(manager, 30)
                    self.assertEqual(self.entry()['phase'], phase)
                    self.control('alpha', 'STOP')
                    self.at(manager, 30)
                    if phase == 'live':
                        self.assertEqual(self.entry()['outcome'], 'stopped')
                        self.assertEqual(len(self.deletes()), 1)
                        self.api.collect()
                        self.at(manager, 30)
                    self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'stopped'])
                    self.assertEqual(len(self.posts()), 0 if phase == 'waiting' else 1)

    def test_pause_global_per_run_and_by_marker_stops_creates(self):
        for kind in ('global', 'run', 'marker'):
            with self.subTest(kind):
                self.fresh()
                if True:
                    manager = self.manager()
                    self.submit(run_spec(pause_marker='runs/alpha/PAUSE'))
                    self.at(manager)
                    if kind == 'global':
                        self.control(None, 'PAUSE')
                    elif kind == 'run':
                        self.control('alpha', 'PAUSE')
                    else:
                        self.write('runs/alpha/PAUSE')
                    for _ in range(3):
                        self.at(manager, 60)
                    self.assertEqual((self.entry()['phase'], self.posts()), ('waiting', []))

    def test_a_create_that_does_not_stick_is_retried_three_times_sixty_seconds_apart_then_halts(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.create_faults = [{'status': 201, 'store': False}] * 3
        self.at(manager, 60)
        self.at(manager, 30)
        self.assertEqual(len(self.posts()), 1, 'spacing: no second create within 60 s')
        self.at(manager, 30)
        self.at(manager, 60)
        self.assertEqual((len(self.posts()), self.entry()['posts']), (3, 3))
        self.at(manager, 60)
        self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'halted'])
        self.assertEqual(len(self.posts()), 3)

    def test_a_refused_create_halts_on_the_next_pass(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.create_faults = [{'status': 422, 'store': False}]
        self.at(manager, 60)
        self.at(manager, 60)
        self.assertEqual(self.doc()['closed'][-1][:2], ['alpha', 'halted'])
        self.assertEqual(len(self.posts()), 1)

    def test_a_foreign_object_under_the_runs_name_is_held_and_never_touched(self):
        manager = self.started()
        name = self.entry()['name']
        self.api.jobs[name]['metadata']['annotations']['job-manager/spec'] = '1' * 64
        self.control('alpha', 'STOP')
        for _ in range(3):
            self.at(manager, 30)
        self.assertEqual(self.deletes(), [])
        self.assertIn('foreign object under its name', self.status()['runs']['alpha']['flags'])

    def test_a_closed_run_id_is_never_reused(self):
        manager = self.started()
        self.api.complete(self.entry()['name'])
        self.at(manager, 30)
        self.api.collect()
        self.at(manager, 30)
        self.submit(run_spec(), 'again.json')
        self.at(manager, 30)
        self.assertIsNone(self.entry())
        records = [json.loads(p.read_text()) for p in (self.state / 'refused').glob('*.json')]
        self.assertTrue(any('run id already used' in r['reasons'] for r in records))


class UnknownTest(Harness):
    def test_a_live_run_whose_job_cannot_be_read_does_nothing_and_is_flagged_after_fifteen_minutes(self):
        manager = self.started()
        self.at(manager, 30)
        name = self.entry()['name']
        self.api.get_faults[name] = 10 ** 6
        for _ in range(29):
            self.at(manager, 30)
            self.assertEqual(self.entry()['phase'], 'live')
        self.assertNotIn('job unknown', self.status()['runs']['alpha']['flags'])
        self.at(manager, 60)
        self.assertIn('job unknown', self.status()['runs']['alpha']['flags'])
        self.assertEqual(len(self.mutations()), 1)

    def test_an_unreadable_unreserved_name_blocks_admission(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.get_faults[f'{NAME}-w05'] = 3
        for _ in range(3):
            self.at(manager, 60)
            self.assertEqual(self.entry()['phase'], 'waiting')
        self.at(manager, 60)
        self.assertEqual(self.entry()['phase'], 'creating')

    def test_unknown_while_closing_waits(self):
        manager = self.started()
        name = self.entry()['name']
        self.api.complete(name)
        self.at(manager, 30)
        self.api.collect()
        self.api.get_faults[name] = 2
        self.at(manager, 30)
        self.at(manager, 30)
        self.assertEqual(self.entry()['phase'], 'closing')
        self.at(manager, 30)
        self.assertIsNone(self.entry())

    def test_ready_below_slots_is_flagged_after_fifteen_minutes_and_nothing_else(self):
        manager = self.started(run_spec(slots=2))
        self.api.run(self.entry()['name'], ready=1)
        for _ in range(31):
            self.at(manager, 30)
        self.assertIn('ready below slots', self.status()['runs']['alpha']['flags'])
        self.assertEqual(len(self.mutations()), 1)


class CapacityTest(Harness):
    def test_an_ambiguous_create_keeps_its_reservation_so_a_second_run_waits(self):
        manager = self.manager()
        self.submit(run_spec('alpha', slots=6))
        self.at(manager)
        self.submit(run_spec('beta', slots=4))
        self.api.create_faults = [{'status': 500, 'store': False}]
        self.at(manager, 60)
        self.assertEqual(self.entry('alpha')['phase'], 'creating')
        self.assertEqual(self.entry('beta')['phase'], 'waiting')
        for _ in range(4):
            self.at(manager, 60)
            self.assertEqual(self.entry('beta')['phase'], 'waiting')
        self.assertTrue(all(json.loads(raw)['metadata']['annotations']['job-manager/run'] == 'alpha'
                            for raw in self.api.raw_posts))

    def test_an_ambiguous_create_that_was_applied_is_adopted(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.create_faults = [{'status': 500, 'store': True}]
        self.at(manager, 60)
        self.assertEqual(len(self.events('CREATE_UNKNOWN')), 1)
        self.at(manager, 30)
        self.assertEqual((self.entry()['phase'], len(self.posts())), ('live', 1))

    def test_two_runs_that_fit_together_are_both_admitted_in_one_pass(self):
        manager = self.manager()
        self.submit(run_spec('alpha', slots=4))
        self.submit(run_spec('beta', slots=4))
        self.submit(run_spec('gamma', slots=1))
        self.at(manager)
        self.at(manager, 60)
        self.assertEqual([self.entry(r)['phase'] for r in ('alpha', 'beta', 'gamma')], ['creating', 'creating', 'waiting'])
        self.assertIn('waiting for capacity', self.status()['runs']['gamma']['flags'])

    def test_terminal_jobs_hold_nothing_unless_being_deleted_and_foreign_jobs_count(self):
        manager = self.manager()
        foreign = copy.deepcopy(template())
        foreign['metadata'] = {'name': f'{NAME}-w31', 'uid': 'u-foreign', 'labels': {}}
        foreign['spec']['parallelism'] = 6
        self.api.jobs[f'{NAME}-w31'] = foreign
        self.submit(run_spec('alpha', slots=4))
        self.at(manager)
        self.at(manager, 60)
        self.assertEqual(self.entry()['phase'], 'waiting')
        foreign['status'] = {'conditions': [{'type': 'Complete', 'status': 'True'}]}
        self.at(manager, 60)
        self.assertEqual(self.entry()['phase'], 'creating')
        self.assertEqual(self.api.jobs[f'{NAME}-w31'], foreign, 'a foreign Job is never touched')

    def test_lowered_caps_stop_admissions_but_not_a_live_run(self):
        manager = self.started(run_spec('alpha', slots=6))
        self.api.run(self.entry()['name'])
        smaller = self.manager('holder-c', pol=make_policy(pods=4))
        self.submit(run_spec('beta', slots=2))
        for _ in range(6):
            self.at(smaller, 60)
        self.assertEqual(smaller.mode, 'leading')
        self.assertEqual(self.entry('alpha')['phase'], 'live')
        self.assertEqual(self.entry('beta')['phase'], 'waiting')


class LeaseTest(Harness):
    def test_a_conflicting_write_means_no_create_no_delete_and_no_file_write(self):
        manager = self.manager()
        self.submit(run_spec())
        self.api.put_faults = ['conflict']
        self.at(manager)
        self.assertTrue((self.state / 'inbox' / 'alpha.json').exists())
        self.assertFalse((self.state / 'status.json').exists())
        self.assertFalse((self.state / 'log.jsonl').exists())
        self.at(manager, 30)
        self.assertEqual(self.entry()['phase'], 'waiting')

    def test_someone_writing_during_the_pass_makes_it_stop_before_any_change(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.on_request = lambda method, path: path.endswith('-w10') and self.api.touch_lease()
        self.at(manager, 60)
        self.api.on_request = None
        self.assertEqual((self.entry()['phase'], self.posts()), ('waiting', []))

    def test_a_write_applied_but_unconfirmed_sends_nothing_and_the_next_pass_continues(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.put_faults = ['lost']
        self.at(manager, 60)
        self.assertEqual((self.entry()['phase'], self.entry()['posts'], self.posts()), ('creating', 1, []))
        self.at(manager, 30)
        self.assertEqual((self.entry()['posts'], len(self.posts())), (2, 1))

    def test_a_slow_lease_write_leaves_too_little_leadership_to_create(self):
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.api.on_request = lambda method, path: method == 'PUT' and self.clock.advance(40)
        self.at(manager, 60)
        self.api.on_request = None
        self.assertEqual(self.posts(), [])
        self.assertTrue(any('leadership not assured' in line for line in self.logs))

    def test_old_observations_stop_the_pass(self):
        manager = self.manager()
        self.submit(run_spec('alpha'))
        self.submit(run_spec('beta'))
        self.at(manager)
        self.api.on_request = lambda method, path: path.endswith('-w31') and self.clock.advance(31)
        self.at(manager, 60)
        self.api.on_request = None
        self.assertEqual(self.posts(), [])
        self.assertTrue(any('observations too old' in line for line in self.logs))

    def test_a_standby_takes_over_only_after_a_full_term_on_its_own_clock_and_writes_nothing(self):
        leader = self.started()
        standby = self.manager('holder-b', token=1)
        before = sorted((p.name, p.stat().st_mtime_ns) for p in self.state.rglob('*'))
        count = len(self.api.requests)
        self.at(standby, 1)
        self.at(standby, 68)
        self.assertEqual(standby.mode, 'standby')
        self.assertEqual({r[0] for r in self.api.requests[count:]}, {'GET'})
        self.assertEqual({r[1] for r in self.api.requests[count:]}, {LEASE})
        self.assertEqual(sorted((p.name, p.stat().st_mtime_ns) for p in self.state.rglob('*')), before)
        self.at(standby, 2)
        self.assertEqual((standby.mode, self.api.lease['spec']['holderIdentity']), ('leading', 'holder-b'))
        self.at(leader, 1)
        self.assertEqual(leader.mode, 'standby')

    def test_renewal_resets_the_standby(self):
        leader = self.started()
        standby = self.manager('holder-b', token=1)
        for _ in range(6):
            self.at(standby, 15)
            self.at(leader, 15)
        self.assertEqual(standby.mode, 'standby')

    def test_the_lease_cannot_be_read(self):
        manager = self.manager()
        with mock.patch.object(KubeClient, 'get_lease', side_effect=OSError('down')):
            manager.run_once()
        self.assertEqual((manager.mode, self.api.requests), ('lease-unreadable', []))


class TwoManagersTest(Harness):
    def test_a_stale_leaders_authorised_create_is_adopted_by_the_new_leader(self):
        a = self.manager('holder-a', token=0)
        self.submit(run_spec())
        self.at(a)
        b = self.manager('holder-b', token=1)
        self.at(b, 1)
        self.clock.advance(59)
        self.api.create_faults = [{'status': 500, 'store': True}]
        a.run_once()                      # a records post 1 and sends it; the reply is lost
        self.clock.advance(75)
        b.run_once()                      # b has seen the Lease unchanged for a full term only if a stopped
        self.at(b, 75)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-b')
        self.at(b, 30)
        self.assertEqual((self.entry()['phase'], len(self.posts())), ('live', 1))

    def test_interleaved_managers_never_duplicate_a_generation_or_delete_the_wrong_job(self):
        rng = random.Random(20261212)
        managers = [self.manager('holder-a', token=0), self.manager('holder-b', token=1)]
        for run_id, slots in (('alpha', 2), ('beta', 3), ('gamma', 1)):
            self.submit(run_spec(run_id, slots=slots, max_generations=4))
        for step in range(400):
            if step % 25 == 0:   # keep work arriving so that every leader has something to do
                self.submit(run_spec(f'run-{step:03d}', slots=rng.choice([1, 2, 3]), max_generations=4))
            self.clock.advance(rng.choice([0, 5, 20, 31, 45, 75]))
            if rng.random() < 0.05:
                self.api.put_faults.append(rng.choice(['conflict', 'lost']))
            if rng.random() < 0.05:
                self.api.create_faults.append({'status': rng.choice([201, 500]), 'store': rng.random() < 0.5})
            if rng.random() < 0.05:
                self.api.get_faults[rng.choice(sorted(self.api.pool))] = 1
            rng.choice(managers).run_once()
            for name, job in list(self.api.jobs.items()):
                if job['metadata'].get('deletionTimestamp'):
                    if rng.random() < 0.5:
                        del self.api.jobs[name]
                elif 'conditions' not in job.get('status', {}) and rng.random() < 0.05:
                    created = m.parse_iso(job['metadata']['creationTimestamp'])
                    if self.clock.wall_time - created >= 600 and rng.random() < 0.7:
                        self.api.fail(name, 'DeadlineExceeded')
                    else:
                        self.api.complete(name)
        self.clock.advance(7 * 3600)
        for _ in range(80):
            for name, job in list(self.api.jobs.items()):
                if job['metadata'].get('deletionTimestamp'):
                    del self.api.jobs[name]
                elif 'conditions' not in job.get('status', {}):
                    self.api.complete(name)
            self.at(managers[0], 31)
            self.at(managers[1], 31)
        self.assertEqual(self.doc()['open'], {}, 'every run reaches an end')
        self.assertEqual(self.api.delete_conflicts, 0, 'no delete ever named a Job that was not the one observed')
        per_generation, last = {}, {}
        for raw in self.api.raw_posts:
            notes = json.loads(raw)['metadata']['annotations']
            key = (notes['job-manager/run'], int(notes['job-manager/generation']))
            per_generation[key] = per_generation.get(key, 0) + 1
            self.assertGreaterEqual(key[1], last.get(key[0], 0), 'generations never go backwards')
            last[key[0]] = key[1]
        self.assertTrue(all(count <= 3 for count in per_generation.values()), per_generation)
        tokens = {r[2] for r in self.api.requests if r[0] in ('POST', 'DELETE')}
        self.assertEqual(tokens, set(TOKENS), 'both managers led at some point')
        holders = [r[3] for r in self.api.requests if r[3]]
        self.assertGreaterEqual(sum(1 for x, y in zip(holders, holders[1:]) if x != y), 2, 'leadership changed hands')
        self.assertGreaterEqual(len(self.api.deleted), 3)
        for method, path, token, holder in self.api.requests:
            if method in ('POST', 'DELETE'):
                self.assertEqual(holder, {'token-a': 'holder-a', 'token-b': 'holder-b'}[token],
                                 'only the current Lease holder creates or deletes')


class StateDocumentTest(Harness):
    def test_a_corrupt_document_holds_the_instance_until_an_operator_repairs_it(self):
        for text in ('not json', json.dumps({'v': 2}), '{"v":1,"rev":0,"open":{},"closed":[],"open":{}}',
                     'x' * (STATE_MAX_BYTES + 1)):
            with self.subTest(text[:20]):
                self.fresh()
                if True:
                    self.api.set_state(text)
                    self.submit(run_spec())
                    manager = self.manager()
                    self.at(manager)
                    self.at(manager, 30)
                    self.assertEqual(manager.mode, 'hold')
                    self.assertEqual({r[1] for r in self.api.requests}, {LEASE}, 'no Job is read, created or deleted')
                    self.assertEqual(self.api.lease['metadata']['annotations'][STATE_KEY], text)
                    self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-a')
                    self.assertEqual(self.status()['mode'], 'hold')
                    self.assertTrue((self.state / 'inbox' / 'alpha.json').exists())
                    self.api.set_state(empty_state(), holder='holder-a')
                    self.at(manager, 30)
                    self.assertEqual((manager.mode, self.entry()['phase']), ('leading', 'waiting'))

    def test_a_missing_document_with_a_holder_holds(self):
        manager = self.started()
        del self.api.lease['metadata']['annotations'][STATE_KEY]
        self.at(manager, 30)
        self.assertEqual(manager.mode, 'hold')

    def test_semantic_checks(self):
        good = {'v': 1, 'rev': 3, 'closed': [['old-run', 'done', '2026-12-01']], 'open': {'alpha': {
            'name': f'{NAME}-w00', 'digest': 'a' * 64, 'phase': 'live', 'gen': 1, 'posts': 1, 'max_gen': 2,
            'slots': 1, 'mcpu': 1000, 'memory': GI, 'outcome': None, 'seq': 1}}}
        self.assertTrue(check_state(good, self.policy))
        cases = [('name', f'{NAME}-w99'), ('phase', 'running'), ('gen', 3), ('gen', 0), ('posts', 4), ('slots', 13),
                 ('mcpu', 16001), ('outcome', 'done'), ('digest', 'A' * 64), ('seq', True), ('extra', 1)]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                bad = copy.deepcopy(good)
                bad['open']['alpha'][key] = value
                self.assertFalse(check_state(bad, self.policy))
        for closed in ([['alpha', 'done', '2026-12-01']], [['old-run', 'lost', '2026-12-01']],
                       [['old-run', 'done', '2026-12-01']] * 2):
            bad = copy.deepcopy(good)
            bad['closed'] = closed
            self.assertFalse(check_state(bad, self.policy))
        bad = copy.deepcopy(good)
        bad['open']['alpha'].update(phase='closing', outcome='weird: x')
        self.assertFalse(check_state(bad, self.policy))

    def test_the_worst_case_document_fits_the_budget(self):
        doc = {'v': 1, 'rev': 2 ** 53, 'closed': [], 'open': {}}
        for i in range(MAX_OPEN_RUNS):
            run_id = f'r{i:02d}' + 'x' * 37
            doc['open'][run_id] = {'name': f'{NAME}-w{i:02d}', 'digest': 'f' * 64, 'phase': 'closing', 'gen': 20,
                                   'posts': 3, 'max_gen': 20, 'slots': 12, 'mcpu': 16000, 'memory': 128 * GI,
                                   'outcome': 'halted: ' + 'z' * 152, 'seq': 2 ** 53}
        doc['closed'] = [[f'c{i:03d}' + 'y' * 36, 'stopped', '2026-12-12'] for i in range(MAX_CLOSED_RUNS)]
        self.assertTrue(check_state(doc, self.policy))
        self.assertLessEqual(len(encode_state(doc).encode()), STATE_MAX_BYTES)

    def test_compaction_drops_the_oldest_closed_entries_first(self):
        doc = empty_state()
        doc['closed'] = [[f'old-{i:03d}', 'done', '2026-12-01'] for i in range(60)]
        self.api.set_state(doc)
        limit = len(encode_state(doc).encode()) + 100
        with mock.patch.object(m, 'STATE_MAX_BYTES', limit):
            manager = self.manager()
            self.submit(run_spec())
            self.at(manager)
        closed = [c[0] for c in self.doc()['closed']]
        self.assertEqual(self.entry()['phase'], 'waiting')
        self.assertEqual(closed[-1], 'old-059')
        self.assertNotIn('old-000', closed)
        self.assertLessEqual(len(self.api.lease['metadata']['annotations'][STATE_KEY]), limit)

    def test_an_acceptance_that_cannot_fit_is_deferred(self):
        doc = empty_state()
        self.api.set_state(doc)
        with mock.patch.object(m, 'STATE_MAX_BYTES', len(encode_state(doc)) + 20):
            manager = self.manager()
            self.submit(run_spec())
            self.at(manager)
        self.assertEqual(self.doc()['open'], {})
        self.assertTrue((self.state / 'inbox' / 'alpha.json').exists())
        self.assertEqual(len(self.events('ACCEPTANCE_DEFERRED')), 1)


class InboxTest(Harness):
    def test_hostile_entries_are_refused_and_a_neighbour_succeeds(self):
        inbox = self.state / 'inbox'
        (inbox / 'a-dir').mkdir()
        os.mkfifo(inbox / 'a-fifo')
        (self.data / 'target.json').write_text(json.dumps(run_spec('linked')))
        os.symlink(self.data / 'target.json', inbox / 'a-link')
        (inbox / 'a-big').write_bytes(b' ' * (300 * 1024))
        (inbox / 'a-nan').write_text('{"version": NaN}')
        (inbox / 'a-dup').write_text('{"version": 2, "version": 2}')
        self.submit(run_spec('ok-run'), 'b-ok.json')
        self.submit(run_spec(f'{WORD}-1'), 'a-word')
        manager = self.manager()
        self.at(manager)
        self.assertEqual(list(self.doc()['open']), ['ok-run'])
        records = [json.loads(p.read_text()) for p in (self.state / 'refused').glob('*.json')]
        reasons = {r['entry']: ' '.join(r['reasons']) for r in records}
        self.assertIn('not a regular file', reasons['a-dir'])
        self.assertIn('not a regular file', reasons['a-fifo'])
        self.assertIn('not a regular file', reasons['a-link'])
        self.assertIn('too large', reasons['a-big'])
        self.assertIn('invalid JSON', reasons['a-nan'])
        self.assertIn('invalid JSON', reasons['a-dup'])
        self.assertIn('deny-listed', reasons['a-word'])
        self.assertTrue(all(WORD not in json.dumps(r) for r in records))
        self.assertEqual(sorted(p.name for p in (self.state / 'inbox').iterdir()), [])

    def test_at_most_eight_entries_a_pass_in_rotation(self):
        for i in range(20):
            self.submit(run_spec(f'run-{i:02d}'), f'e{i:02d}.json')
        manager = self.manager()
        seen = []
        for _ in range(3):
            before = set(p.name for p in (self.state / 'inbox').iterdir())
            self.at(manager, 30)
            after = set(p.name for p in (self.state / 'inbox').iterdir())
            seen.append(len(before - after))
        self.assertEqual(seen[:2], [8, 8])
        self.assertEqual(len(self.doc()['open']), MAX_OPEN_RUNS, 'at most 16 open runs; the rest wait')
        self.assertEqual(len(list((self.state / 'inbox').iterdir())), 4)

    def test_an_entry_that_cannot_be_read_does_not_stop_the_others(self):
        self.submit(run_spec('alpha'), 'a.json')
        self.submit(run_spec('beta'), 'b.json')
        original = files_module.Volume.read_entry

        def read(volume, name):
            if name == 'a.json':
                raise PermissionError('no')
            return original(volume, name)
        with mock.patch.object(files_module.Volume, 'read_entry', read):
            self.at(self.manager())
        self.assertEqual(list(self.doc()['open']), ['beta'])
        self.assertEqual(len(self.events('INBOX_ERROR')), 1)

    def test_duplicates(self):
        manager = self.manager()
        self.submit(run_spec(), 'first.json')
        self.at(manager)
        self.submit(run_spec(), 'same.json')
        self.submit(run_spec(slots=2), 'other.json')
        self.at(manager, 30)
        self.assertEqual(list((self.state / 'inbox').iterdir()), [])
        reasons = [json.loads(p.read_text())['reasons'] for p in (self.state / 'refused').glob('*.json')]
        self.assertEqual(reasons, [['run id already open with another spec']])

    def test_refusal_records_are_bounded(self):
        with mock.patch.object(files_module, 'REFUSED_KEEP', 3):
            manager = self.manager()
            for i in range(6):
                (self.state / 'inbox' / f'bad-{i}').write_text('{')
                self.at(manager, 30)
        self.assertEqual(len(list((self.state / 'refused').glob('*.json'))), 3)
        self.assertEqual(len(list((self.state / 'refused').glob('*.entry'))), 3)


class FilesTest(Harness):
    def test_a_missing_or_altered_spec_file_holds_its_run_only(self):
        manager = self.manager()
        self.submit(run_spec('alpha'))
        self.submit(run_spec('beta'))
        self.at(manager)
        path = self.state / 'specs' / f'{self.entry("alpha")["digest"]}.json'
        path.write_text(path.read_text().replace('echo work', 'echo else'))
        self.at(manager, 60)
        self.assertEqual((self.entry('alpha')['phase'], self.entry('beta')['phase']), ('waiting', 'creating'))
        self.assertIn('hold: spec file does not match its digest', self.status()['runs']['alpha']['flags'])
        path.unlink()
        self.at(manager, 60)
        self.assertIn('hold: spec file missing', self.status()['runs']['alpha']['flags'])
        self.submit(run_spec('alpha'), 'again.json')
        self.at(manager, 60)
        self.at(manager, 60)
        self.assertEqual(self.entry('alpha')['phase'], 'creating')

    def test_markers_that_resolve_outside_the_shared_volume_hold_the_run(self):
        outside = Path(self.tmp.name) / 'outside'
        outside.mkdir()
        (self.data / 'runs').mkdir(parents=True)
        os.symlink(outside, self.data / 'runs' / 'alpha')
        manager = self.manager()
        self.submit(run_spec())
        self.at(manager)
        self.at(manager, 60)
        self.assertEqual((self.entry()['phase'], self.posts()), ('waiting', []))
        self.assertIn('control files unreadable', self.status()['runs']['alpha']['flags'])

    def test_marker_paths_into_the_state_directory_are_refused(self):
        for key in ('done_marker', 'pause_marker'):
            reasons = parse_spec(run_spec(**{key: 'mgr-state/control/x'}), self.policy)[1]
            self.assertTrue(any('manager state directory' in r for r in reasons), reasons)


# ----- the validator -----

DELETE = object()


def mutate(**edits):
    """A run spec with edits at paths: r = run spec, j = Job, js = Job spec, pm = pod metadata, p = pod spec, c = container."""
    spec = run_spec()
    roots = {'r': spec, 'j': spec['template'], 'js': spec['template']['spec'],
             'pm': spec['template']['spec']['template']['metadata'],
             'p': spec['template']['spec']['template']['spec'],
             'c': spec['template']['spec']['template']['spec']['containers'][0]}
    for key, value in edits.items():
        root, _, path = key.partition('__')
        target = roots[root]
        parts = path.split('__')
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


VOLUMES = template()['spec']['template']['spec']['volumes']
RES = {'cpu': '1', 'memory': '1Gi'}


def node_terms(*expressions):
    return {'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': [{'matchExpressions': list(expressions)}]}}}


ROWS = [
    # run spec
    ('run-spec unknown key', mutate(r__extra=1), 'unknown fields'),
    ('old spec version', mutate(r__version=1), 'version must be 2'),
    ('per_pod unknown key', mutate(r__per_pod={'cpu': '1', 'memory': '1Gi', 'gpus': 0, 'x': 1}), 'per_pod must have exactly'),
    ('per_pod gpus', mutate(r__per_pod={'cpu': '1', 'memory': '1Gi', 'gpus': 1}), 'GPU jobs are not supported'),
    ('cpu finer than 1m', mutate(r__per_pod={'cpu': '0.0001', 'memory': '1Gi', 'gpus': 0}), 'cpu finer than 1m'),
    ('memory not whole bytes', mutate(r__per_pod={'cpu': '1', 'memory': '0.5', 'gpus': 0}), 'not a whole number of bytes'),
    ('per_pod above ceiling', mutate(r__per_pod={'cpu': '17', 'memory': '1Gi', 'gpus': 0}), 'per-pod ceiling'),
    ('slots above ceiling', mutate(r__slots=13), 'slots must be'),
    ('slots above caps', mutate(r__slots=9), 'exceeds the instance caps'),
    ('placement unknown key', mutate(r__placement={'x': 1}), 'placement accepts only'),
    ('placement node name', mutate(r__placement={'only_nodes': ['Bad_Node']}), 'node names'),
    ('placement node name too long', mutate(r__placement={'only_nodes': ['a' * 64]}), 'node names'),
    ('placement empty node list', mutate(r__placement={'avoid_nodes': []}), 'node names'),
    ('placement spread type', mutate(r__placement={'spread': 'yes'}), 'spread must be'),
    ('placement avoid labels', mutate(r__placement={'avoid_pod_labels': [{}]}), 'avoid_pod_labels'),
    ('max_generations high', mutate(r__max_generations=21), 'max_generations must be'),
    ('backoff_per_index high', mutate(r__backoff_per_index=21), 'backoff_per_index must be'),
    ('same markers', mutate(r__pause_marker='runs/alpha/DONE'), 'must differ'),
    ('marker escapes', mutate(r__done_marker='../x'), 'inside the shared volume'),
    ('marker absolute', mutate(r__done_marker='/x'), 'inside the shared volume'),
    ('marker not normalised', mutate(r__done_marker='runs//x'), 'inside the shared volume'),
    ('run id', mutate(r__run_id='Bad'), 'run_id must be'),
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
    # affinity and selectors
    ('affinity unknown kind', mutate(p__affinity={'x': {}}), 'pod affinity: fields not allowed'),
    ('pod term namespaces', mutate(p__affinity={'podAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {}, 'topologyKey': 'kubernetes.io/hostname', 'namespaces': ['other']}]}}), 'fields not allowed'),
    ('pod term topologyKey', mutate(p__affinity={'podAntiAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {}, 'topologyKey': 'zone'}]}}), 'topologyKey must be'),
    ('pod term missing labelSelector', mutate(p__affinity={'podAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'topologyKey': 'kubernetes.io/hostname'}]}}), 'missing'),
    ('preferred weight', mutate(p__affinity={'podAffinity': {'preferredDuringSchedulingIgnoredDuringExecution': [
        {'weight': 101, 'podAffinityTerm': {'labelSelector': {}, 'topologyKey': 'kubernetes.io/hostname'}}]}}), 'weight must be'),
    ('expression operator', mutate(p__affinity=node_terms({'key': 'k', 'operator': 'Gt', 'values': ['1']})), 'invalid operator'),
    ('expression key', mutate(p__affinity=node_terms({'key': 'bad key', 'operator': 'In', 'values': ['1']})), 'invalid key'),
    ('In without values', mutate(p__affinity=node_terms({'key': 'k', 'operator': 'In', 'values': []})), 'needs at least one value'),
    ('NotIn without values', mutate(p__affinity=node_terms({'key': 'k', 'operator': 'NotIn'})), 'needs at least one value'),
    ('Exists with values', mutate(p__affinity=node_terms({'key': 'k', 'operator': 'Exists', 'values': ['x']})), 'takes no values'),
    ('bad selector value', mutate(p__affinity=node_terms({'key': 'k', 'operator': 'In', 'values': ['bad value!']})),
     'label values'),
    ('too many selector values', mutate(p__affinity=node_terms({'key': 'k', 'operator': 'In', 'values': ['v'] * 513})),
     'label values'),
    ('nodeSelectorTerms empty', mutate(p__affinity={'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': []}}}), 'nodeSelectorTerms must be'),
    ('node term matchFields', mutate(p__affinity={'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
        'nodeSelectorTerms': [{'matchExpressions': [], 'matchFields': []}]}}}), 'fields not allowed'),
    ('pod selector values', mutate(p__affinity={'podAntiAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': [
        {'labelSelector': {'matchExpressions': [{'key': 'k', 'operator': 'In', 'values': []}]},
         'topologyKey': 'kubernetes.io/hostname'}]}}), 'needs at least one value'),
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
    ('too many volumes', mutate(p__volumes=[{'name': f'v{i}', 'emptyDir': {}} for i in range(17)]), 'at most 16 volumes'),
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
        'JOB_RUN', 'JOB_GENERATION', 'JOB_COMPLETION_INDEX', 'NVIDIA_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')],
    *[(f'resource {key}', mutate(c__resources={'requests': {**RES, key: '1'}, 'limits': {**RES, key: '1'}}),
       'resources.requests: fields not allowed') for key in ('nvidia.com/gpu', 'example.com/device', 'hugepages-2Mi')],
    ('resources.claims', mutate(c__resources__claims=[]), 'container resources: fields not allowed'),
    ('cpu requests differ from limits', mutate(c__resources__limits={'cpu': '2', 'memory': '1Gi'}), 'cpu: requests must equal limits'),
    ('memory requests differ from limits', mutate(c__resources__limits={'cpu': '1', 'memory': '2Gi'}),
     'memory: requests must equal limits'),
    ('requests and limits name different resources', mutate(
        c__resources={'requests': {**RES, 'ephemeral-storage': '1Gi'}, 'limits': dict(RES)}), 'name the same resources'),
    ('cpu differs from per_pod', mutate(c__resources={'requests': {'cpu': '1001m', 'memory': '1Gi'},
                                                       'limits': {'cpu': '1001m', 'memory': '1Gi'}}), 'must equal per_pod cpu'),
    ('memory differs from per_pod', mutate(c__resources={'requests': {'cpu': '1', 'memory': '1073741823'},
                                                          'limits': {'cpu': '1', 'memory': '1073741823'}}), 'must equal per_pod memory'),
    ('ephemeral-storage mismatch', mutate(c__resources={'requests': {**RES, 'ephemeral-storage': '1Gi'},
                                                        'limits': {**RES, 'ephemeral-storage': '2Gi'}}),
     'ephemeral-storage: requests must equal limits'),
    ('ephemeral-storage above the ceiling', mutate(c__resources={'requests': {**RES, 'ephemeral-storage': '41Gi'},
                                                                 'limits': {**RES, 'ephemeral-storage': '41Gi'}}), 'within the ceiling'),
    ('ephemeral-storage zero', mutate(c__resources={'requests': {**RES, 'ephemeral-storage': '0'},
                                                    'limits': {**RES, 'ephemeral-storage': '0'}}), 'positive'),
    ('exponent quantity', mutate(c__resources__requests__cpu='1e3m'), 'invalid quantity'),
    ('cpu finer than 1m in resources', mutate(c__resources={'requests': {'cpu': '1000.5m', 'memory': '1Gi'},
                                                            'limits': {'cpu': '1000.5m', 'memory': '1Gi'}}), 'cpu finer than 1m'),
    *[(f'volumeMount {key}', mutate(**{f'c__volumeMounts__0__{key}': 'x'}), 'volumeMount 0: fields not allowed')
      for key in ('subPath', 'subPathExpr', 'mountPropagation', 'recursiveReadOnly')],
    ('volumeMount unknown volume', mutate(c__volumeMounts__1__name='nope'), 'unknown volume'),
    ('volumeMount path not normalised', mutate(c__volumeMounts__1__mountPath='/dev//shm'), 'normalised absolute path'),
    ('volumeMount root', mutate(c__volumeMounts__1__mountPath='/'), 'other than /'),
    ('volumeMount duplicate path', mutate(c__volumeMounts__1__mountPath='/shared'), 'duplicate mountPath'),
    ('volumeMount readOnly type', mutate(c__volumeMounts__1__readOnly='yes'), 'readOnly must be a boolean'),
    # words
    ('word in command', mutate(c__command=['/bin/sh', '-c', f'run {WORD}']), 'deny-listed word'),
    ('word in a label', mutate(j__metadata__labels={'group': WORD}), 'deny-listed word'),
    ('word in the run id', mutate(r__run_id=f'{WORD}-1'), 'deny-listed word'),
    ('word, full-width', mutate(c__env=[{'name': 'A', 'value': 'ＦＯＲＢＩＤＤＥＮＷＯＲＤ'}]), 'deny-listed word'),
]


def tampered(edit):
    """Patch the renderer so its output is edited before serialising: the validator must catch it."""
    original = spec_module.render_job

    def render(*args, **kwargs):
        job = original(*args, **kwargs)
        edit(job)
        return job
    return mock.patch.object(spec_module, 'render_job', render)


def container_of(job):
    return job['spec']['template']['spec']['containers'][0]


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

    def test_the_manager_values_are_asserted_on_the_rendered_bytes(self):
        spec, _ = parse_spec(run_spec(placement={'only_nodes': ['node-a'], 'spread': True}), self.policy)
        self.assertIsNotNone(spec)
        cases = [
            (lambda j: container_of(j)['env'][-1].update(value='9'), 'manager variables with their exact values'),
            (lambda j: container_of(j)['env'].pop(1), 'manager variables with their exact values'),
            (lambda j: j['spec'].update(parallelism=2), 'spec.parallelism must be 1'),
            (lambda j: j['spec'].update(completionMode='NonIndexed'), 'completionMode must be Indexed'),
            (lambda j: j['spec'].update(ttlSecondsAfterFinished=60), 'ttlSecondsAfterFinished must be'),
            (lambda j: j['spec'].update(podFailurePolicy={'rules': []}), 'the manager policy'),
            (lambda j: j['metadata']['annotations'].update({'job-manager/generation': '2'}), 'run, generation and spec'),
            (lambda j: j['metadata']['labels'].pop('job-manager/run'), 'manager and run labels'),
            (lambda j: j['spec']['template']['spec'].update(automountServiceAccountToken=True), 'must not mount'),
            (lambda j: j['spec']['template']['spec']['affinity']['podAntiAffinity']
             ['requiredDuringSchedulingIgnoredDuringExecution'].clear(), 'spread and avoid terms'),
            (lambda j: j['spec']['template']['spec']['affinity']['nodeAffinity']['requiredDuringSchedulingIgnoredDuringExecution']
             ['nodeSelectorTerms'][0]['matchExpressions'].clear(), 'node rules'),
        ]
        for index, (edit, reason) in enumerate(cases):
            with self.subTest(index), tampered(edit), self.assertRaises(Refused) as caught:
                prepare_job(spec, self.policy, generation=1, name=f'{NAME}-w00')
            self.assertTrue(any(reason in r for r in caught.exception.reasons), (reason, caught.exception.reasons))

    def test_the_generation_must_be_within_the_runs_own_range(self):
        spec, _ = parse_spec(run_spec(max_generations=3), self.policy)
        for generation in (0, 4, True, '1'):
            with self.subTest(generation), self.assertRaises(Refused):
                prepare_job(spec, self.policy, generation=generation, name=f'{NAME}-w00')
        prepare_job(spec, self.policy, generation=3, name=f'{NAME}-w00')

    def test_host_path_type_directory_is_rendered_and_only_the_root_is_accepted(self):
        hostpath = make_policy(data_claim=None, data_hostpath='/mnt/shared/root')
        for given in (None, 'Directory', 'DirectoryOrCreate'):
            good = run_spec()
            source = {'path': '/mnt/shared/root'}
            if given:
                source['type'] = given
            good['template']['spec']['template']['spec']['volumes'][0] = {'name': 'shared', 'hostPath': source}
            spec, reasons = parse_spec(good, hostpath)
            self.assertEqual(reasons, [])
            sent = json.loads(prepare_job(spec, hostpath, generation=1, name=f'{NAME}-w00'))
            self.assertEqual(sent['spec']['template']['spec']['volumes'][0]['hostPath'],
                             {'path': '/mnt/shared/root', 'type': 'Directory'})
        bad = run_spec()
        bad['template']['spec']['template']['spec']['volumes'][0] = {'name': 'shared', 'hostPath': {'path': '/mnt/shared/root/x'}}
        self.assertTrue(any('exactly the shared volume root' in r for r in parse_spec(bad, hostpath)[1]))
        spec, _ = parse_spec(good, hostpath)
        with tampered(lambda j: j['spec']['template']['spec']['volumes'][0]['hostPath'].pop('type')), \
                self.assertRaises(Refused) as caught:
            prepare_job(spec, hostpath, generation=1, name=f'{NAME}-w00')
        self.assertTrue(any("missing ['type']" in r for r in caught.exception.reasons))

    def test_quantities_exactly(self):
        cases = {'0': 0, '1': 1, '9999999999999999': 9999999999999999, '0.000000001': Fraction(1, 10 ** 9),
                 '1.5': Fraction(3, 2), '500m': Fraction(1, 2), '1m': Fraction(1, 1000), '1k': 10 ** 3, '1M': 10 ** 6,
                 '1G': 10 ** 9, '1T': 10 ** 12, '1Ki': 2 ** 10, '1Mi': 2 ** 20, '1Gi': 2 ** 30, '1Ti': 2 ** 40,
                 '0.5Gi': 2 ** 29, '128Gi': 128 * 2 ** 30, '9999999999999999Ti': 9999999999999999 * 2 ** 40,
                 '9999999999999999.999999999Ti': Fraction(9999999999999999999999999, 10 ** 9) * 2 ** 40,
                 '0.000000001m': Fraction(1, 10 ** 12)}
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
        self.assertEqual([milli_cpu(v) for v in ('1', '0.5', '1m', '2.5', '64', '9999999999999999')],
                         [1000, 500, 1, 2500, 64000, 9999999999999999000])
        self.assertEqual([byte_count(v) for v in ('1Gi', '1000m', '1k', '0.5Ki', '9999999999999999Ti')],
                         [2 ** 30, 1, 1000, 512, 9999999999999999 * 2 ** 40])
        for bad in ('0.0001', '1.5m', '0.000000001', '9999999999999999.999999999m'):
            with self.subTest(cpu=bad), self.assertRaises(ValueError):
                milli_cpu(bad)
        for bad in ('0.5', '1m', '0.000000001k', '9999999999999999.999999999Gi'):
            with self.subTest(memory=bad), self.assertRaises(ValueError):
                byte_count(bad)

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
        argv = ['run', '--name=mgr-x', '--max-pods=8', '--max-cpu=64', '--max-memory=256Gi', '--max-gpus=0',
                f'--state={tmp}', '--data=/data', '--data-claim=data-x', '--state-subpath=st/x',
                f'--deny-list-sha256={hashlib.sha256(words).hexdigest()}']
        for key, value in overrides.items():
            flag = '--' + key.replace('_', '-')
            argv = [a for a in argv if not a.startswith(flag + '=')] + ([f'{flag}={value}'] if value is not None else [])
        return build_parser().parse_args(argv)

    def test_the_deployment_arguments_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            built = build_policy(self.args(tmp))
            self.assertEqual((built.name, built.caps, built.data_claim), ('mgr-x', Caps(8, 64000, 256 * GI), 'data-x'))
            self.assertEqual(built.pool()[31], 'mgr-x-w31')
            self.assertEqual(build_policy(self.args(tmp, max_pods='12')).caps.pods, 12)

    def test_refusals_at_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            for overrides in ({'max_pods': '13'}, {'max_cpu': '65'}, {'max_cpu': '0.0001'}, {'max_memory': '257Gi'},
                              {'max_memory': '0.5'}, {'max_gpus': '1'}, {'max_cpu': '1e2'}, {'deny_list_sha256': '0' * 64},
                              {'data_hostpath': '/'}, {'data_claim': None, 'data_hostpath': '/x/../y'},
                              {'state_subpath': '../x'}, {'name': 'Bad_Name'}):
                with self.subTest(overrides), self.assertRaises(SystemExit):
                    build_policy(self.args(tmp, **overrides))
            args = self.args(tmp)
            Path(tmp, 'deny-words.txt').unlink()
            with self.assertRaises(SystemExit):
                build_policy(args)

    def test_init_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                self.assertEqual(cli_main(['init', '--state', tmp]), 0)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ['control', 'inbox', 'refused', 'specs'])


if __name__ == '__main__':
    unittest.main()
