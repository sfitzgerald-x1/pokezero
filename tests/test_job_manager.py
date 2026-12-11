"""Behaviour tests for the job manager against an in-process fake API server.

The fake server enforces the same rights the manager's Role grants: create
Jobs; get and delete only the pool names; delete honours UID preconditions;
get and update one Lease with optimistic concurrency. Anything else is 403.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from job_manager import manager as manager_module
from job_manager.kube import ApiError, KubeClient
from job_manager.manager import LostLeadership, Manager, build_policy, end_cause
from job_manager.spec import WRAPPER, Caps, Policy, parse_spec, quantity

NAME = 'mgr'
NAMESPACE = 'ns'
TOKEN = 'test-token'
T0 = 1_800_000_000.0
JOBS = f'/apis/batch/v1/namespaces/{NAMESPACE}/jobs'
LEASE = f'/apis/coordination.k8s.io/v1/namespaces/{NAMESPACE}/leases/{NAME}'


class FakeApi:
    def __init__(self, pool):
        self.pool = set(pool)
        self.jobs: dict[str, dict] = {}
        self.lease = {'apiVersion': 'coordination.k8s.io/v1', 'kind': 'Lease',
                      'metadata': {'name': NAME, 'resourceVersion': '1'}, 'spec': {'leaseDurationSeconds': 60}}
        self.creates = 0
        self.deleted: list[tuple[str, str]] = []
        self.requested_names: list[str] = []
        self.lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, body=None):
                data = json.dumps(body or {}).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def status(self, code, reason, message=''):
                self.reply(code, {'kind': 'Status', 'status': 'Failure', 'reason': reason, 'message': message, 'code': code})

            def body(self):
                length = int(self.headers.get('Content-Length') or 0)
                return json.loads(self.rfile.read(length) or b'{}') if length else {}

            def handle_any(self, method):
                if self.headers.get('Authorization') != f'Bearer {TOKEN}':
                    return self.status(401, 'Unauthorized')
                body = self.body() if method in ('POST', 'PUT', 'DELETE') else None
                with api.lock:
                    return api.dispatch(self, method, self.path, body)

            def do_GET(self):
                self.handle_any('GET')

            def do_POST(self):
                self.handle_any('POST')

            def do_PUT(self):
                self.handle_any('PUT')

            def do_DELETE(self):
                self.handle_any('DELETE')

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def dispatch(self, handler, method, path, body):
        if path == JOBS and method == 'POST':
            name = body['metadata']['name']
            if name in self.jobs:
                return handler.status(409, 'AlreadyExists', f'jobs "{name}" already exists')
            job = copy.deepcopy(body)
            job['metadata'].update(uid=str(uuid.uuid4()), namespace=NAMESPACE)
            job['status'] = {}
            self.jobs[name] = job
            self.creates += 1
            return handler.reply(201, job)
        if path.startswith(JOBS + '/'):
            name = path[len(JOBS) + 1:]
            self.requested_names.append(name)
            if name not in self.pool or method not in ('GET', 'DELETE'):
                return handler.status(403, 'Forbidden')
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
        if path == LEASE:
            if method == 'GET':
                return handler.reply(200, self.lease)
            if method == 'PUT':
                if body['metadata'].get('resourceVersion') != self.lease['metadata']['resourceVersion']:
                    return handler.status(409, 'Conflict', 'the object has been modified')
                body['metadata']['resourceVersion'] = str(int(self.lease['metadata']['resourceVersion']) + 1)
                self.lease = body
                return handler.reply(200, body)
        return handler.status(403, 'Forbidden')

    # Test-side controls, standing in for the Job controller.
    def fail(self, name, reason, message=''):
        self.jobs[name]['status'] = {'conditions': [{'type': 'Failed', 'status': 'True', 'reason': reason,
                                                     'message': message}]}

    def complete(self, name):
        self.jobs[name]['status'] = {'conditions': [{'type': 'Complete', 'status': 'True'}]}


def template(command='echo work', claim='data', **pod_extra):
    resources = {'cpu': '1', 'memory': '1Gi'}
    pod = {'restartPolicy': 'Never', 'containers': [{
        'name': 'worker', 'image': 'registry.example/base@sha256:' + '0' * 64,
        'command': ['/bin/sh', '-c', command],
        'resources': {'requests': dict(resources), 'limits': dict(resources)},
        'volumeMounts': [{'name': 'shared', 'mountPath': '/shared'}, {'name': 'shm', 'mountPath': '/dev/shm'}]}],
        'volumes': [{'name': 'shared', 'persistentVolumeClaim': {'claimName': claim}},
                    {'name': 'shm', 'emptyDir': {'medium': 'Memory'}}]}
    pod.update(pod_extra)
    return {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': {'labels': {'group': 'g1'}},
            'spec': {'activeDeadlineSeconds': 9000, 'template': {'metadata': {'labels': {'group': 'g1'}}, 'spec': pod}}}


def run_spec(run_id='alpha', slots=1, **overrides):
    spec = {'version': 1, 'run_id': run_id, 'template': template(), 'slots': slots,
            'per_pod': {'cpu': '1', 'memory': '1Gi', 'gpus': 0}, 'done_marker': f'runs/{run_id}/DONE',
            'marker_dir': f'runs/{run_id}/markers', 'pod_shared_mount': '/shared'}
    spec.update(overrides)
    return spec


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.state, self.data = root / 'state', root / 'data'
        (self.state / 'inbox').mkdir(parents=True)
        self.data.mkdir()
        self.token = root / 'token'
        self.token.write_text(TOKEN)
        self.policy = self.make_policy()
        self.api = FakeApi(self.policy.pool())
        self.logs: list[str] = []

    def tearDown(self):
        self.api.close()
        self.tmp.cleanup()

    def make_policy(self, pods=8, cpu='64', memory='256Gi'):
        return Policy(name=NAME, caps=Caps(pods=pods, cpu=quantity(cpu), memory=quantity(memory), gpus=0),
                      deny_words=('forbiddenword',), data_claim='data')

    def client(self):
        return KubeClient(self.api.url, NAMESPACE, token_path=self.token, timeout=5)

    def manager(self, holder='holder-a', policy=None):
        return Manager(self.client(), policy or self.policy, self.state, self.data, holder=holder,
                       log=self.logs.append)

    def submit(self, spec, filename=None):
        path = self.state / 'inbox' / (filename or f'{spec["run_id"]}.json')
        path.write_text(json.dumps(spec))

    def run_state(self, run_id='alpha'):
        return json.loads((self.state / 'runs' / run_id / 'state.json').read_text())

    def journal(self):
        path = self.state / 'journal.jsonl'
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def events(self, kind):
        return [e for e in self.journal() if e['event'] == kind]

    def marker(self, run_id, slot, attempt, kind, **body):
        path = self.data / 'runs' / run_id / 'markers' / f's{slot}-a{attempt}.{kind}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body))

    def assert_pool_only(self):
        self.assertTrue(set(self.api.requested_names) <= set(self.policy.pool()), self.api.requested_names)

    # ----- tests -----
    def test_create_renders_confined_job(self):
        self.submit(run_spec())
        self.manager().run_once(T0)
        self.assertEqual(self.api.creates, 1)
        job = self.api.jobs['mgr-w00']
        meta, spec = job['metadata'], job['spec']
        self.assertEqual(meta['labels']['app.kubernetes.io/managed-by'], NAME)
        self.assertEqual(meta['annotations']['job-manager/run'], 'alpha')
        self.assertEqual(meta['annotations']['job-manager/attempt'], '1')
        self.assertEqual(spec['backoffLimit'], 0)
        self.assertEqual(spec['ttlSecondsAfterFinished'], 3600)
        self.assertEqual(spec['podFailurePolicy']['rules'][0]['onPodConditions'][0]['type'], 'DisruptionTarget')
        pod = spec['template']['spec']
        self.assertIs(pod['automountServiceAccountToken'], False)
        self.assertNotIn('serviceAccountName', pod)
        container = pod['containers'][0]
        self.assertEqual(container['command'][:2], ['/bin/sh', '-c'])
        self.assertEqual(container['command'][4:], ['/bin/sh', '-c', 'echo work'])
        env = {e['name']: e for e in container['env']}
        self.assertEqual(env['JOB_MARKER_DIR']['value'], '/shared/runs/alpha/markers')
        self.assertEqual(env['JOB_NODE']['valueFrom']['fieldRef']['fieldPath'], 'spec.nodeName')
        self.assertEqual([e['event'] for e in self.journal() if e['event'] in ('ACCEPT', 'INTENT', 'CREATE')],
                         ['ACCEPT', 'INTENT', 'CREATE'])
        self.assertEqual(self.events('CREATE')[0]['uid'], meta['uid'])
        self.assertFalse((self.state / 'inbox' / 'alpha.json').exists())
        status = json.loads((self.state / 'status.json').read_text())
        self.assertEqual(status['runs']['alpha']['slots'][0]['phase'], 'live')
        self.assert_pool_only()

    def test_disruption_is_resubmitted_away_from_the_node(self):
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        uid = self.api.jobs['mgr-w00']['metadata']['uid']
        self.marker('alpha', 0, 1, 'start', node='node-a', time='2027-01-15T08:00:00Z')
        self.api.fail('mgr-w00', 'PodFailurePolicy',
                      'Pod ns/x has condition DisruptionTarget matching FailJob rule at index 0')
        manager.run_once(T0 + 30)
        self.assertEqual(self.api.deleted, [('mgr-w00', uid)])
        self.assertEqual(self.api.creates, 1, 'waits the resubmit delay')
        manager.run_once(T0 + 30 + manager_module.RESUBMIT_DELAY_SECONDS)
        self.assertEqual(self.api.creates, 2)
        job = self.api.jobs['mgr-w00']
        self.assertEqual(job['metadata']['annotations']['job-manager/attempt'], '2')
        terms = job['spec']['template']['spec']['affinity']['nodeAffinity'][
            'requiredDuringSchedulingIgnoredDuringExecution']['nodeSelectorTerms']
        self.assertIn({'key': 'kubernetes.io/hostname', 'operator': 'NotIn', 'values': ['node-a']},
                      terms[0]['matchExpressions'])
        self.assertEqual(self.events('END')[0]['cause'], 'disruption')
        self.assert_pool_only()

    def test_deadline_resubmits_immediately_without_backoff(self):
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        self.marker('alpha', 0, 1, 'start', node='node-a', time=manager_module.iso(T0 + 5))
        self.api.fail('mgr-w00', 'DeadlineExceeded', 'Job was active longer than specified deadline')
        manager.run_once(T0 + 9000)
        self.assertEqual(self.api.creates, 2)
        state = self.run_state()
        self.assertEqual(state['slots'][0]['failures'], 0)
        self.assertEqual(state['avoid'], [], 'a deadline is not a node problem')

    def test_completion_marker_stops_the_run(self):
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        (self.data / 'runs/alpha').mkdir(parents=True)
        (self.data / 'runs/alpha/DONE').write_text('done')
        manager.run_once(T0 + 30)
        self.assertIn('mgr-w00', self.api.jobs, 'a running Job is left to finish by itself')
        self.api.complete('mgr-w00')
        manager.run_once(T0 + 60)
        manager.run_once(T0 + 600)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(self.api.jobs, {})
        self.assertEqual(self.run_state()['status'], 'closed')
        self.assertTrue((self.state / 'runs/alpha/done.json').exists())

    def test_restarted_manager_adopts_without_duplicating(self):
        self.submit(run_spec())
        self.manager('holder-a').run_once(T0)
        replacement = self.manager('holder-b')
        replacement.run_once(T0 + 10)
        self.assertNotIn('LEADER', [e['event'] for e in self.journal() if e['holder'] == 'holder-b'],
                         'waits for the old lease to expire')
        replacement.run_once(T0 + 100)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(self.run_state()['slots'][0]['phase'], 'live')
        self.assertEqual(self.events('CREATE')[-1]['holder'], 'holder-a')

    def test_crash_after_create_is_adopted_not_repeated(self):
        self.submit(run_spec())

        class LosesCreateResponse(KubeClient):
            def create_job(self, manifest):
                super().create_job(manifest)
                raise urllib.error.URLError('connection reset')

        lossy = Manager(LosesCreateResponse(self.api.url, NAMESPACE, token_path=self.token, timeout=5), self.policy,
                        self.state, self.data, holder='holder-a', log=self.logs.append)
        lossy.run_once(T0)
        self.assertEqual(self.run_state()['slots'][0]['phase'], 'intent')
        self.manager('holder-b').run_once(T0 + 100)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(len(self.events('ADOPT')), 1)
        self.assertEqual(self.run_state()['slots'][0]['phase'], 'live')

    def test_intent_without_job_is_submitted_once(self):
        self.submit(run_spec())

        class NeverReaches(KubeClient):
            def create_job(self, manifest):
                raise urllib.error.URLError('unreachable')

        Manager(NeverReaches(self.api.url, NAMESPACE, token_path=self.token, timeout=5), self.policy, self.state,
                self.data, holder='holder-a', log=self.logs.append).run_once(T0)
        self.assertEqual(self.api.creates, 0)
        self.manager('holder-b').run_once(T0 + 100)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(self.api.jobs['mgr-w00']['metadata']['annotations']['job-manager/attempt'], '1')

    def test_malformed_and_unsafe_specs_are_refused_others_proceed(self):
        self.submit(run_spec('good'))
        (self.state / 'inbox' / 'broken.json').write_text('{not json')
        bad = {
            'missing': {k: v for k, v in run_spec('missing').items() if k != 'done_marker'},
            'account': run_spec('account', template=template(serviceAccountName='other')),
            'privileged': run_spec('privileged', template=template()),
            'hostpath': run_spec('hostpath', template=template()),
            'secretvol': run_spec('secretvol', template=template()),
            'words': run_spec('words', template=template(command='run ForbiddenWord now')),
            'gpu': run_spec('gpu', template=template()),
            'toomany': run_spec('toomany', slots=9),
            'escape': run_spec('escape', marker_dir='../outside'),
            'claim': run_spec('claim', template=template(claim='other-claim')),
            'mismatch': run_spec('mismatch', per_pod={'cpu': '2', 'memory': '1Gi', 'gpus': 0}),
        }
        bad['privileged']['template']['spec']['template']['spec']['containers'][0]['securityContext'] = {'privileged': True}
        bad['hostpath']['template']['spec']['template']['spec']['volumes'].append({'name': 'h', 'hostPath': {'path': '/etc'}})
        bad['secretvol']['template']['spec']['template']['spec']['volumes'].append({'name': 's', 'secret': {'secretName': 'x'}})
        bad['gpu']['template']['spec']['template']['spec']['containers'][0]['resources']['limits']['vendor.example/gpu'] = '1'
        for name, spec in bad.items():
            self.submit(spec, f'{name}.json')
        self.manager().run_once(T0)
        refused = list((self.state / 'refused').glob('*.json'))
        self.assertEqual(len(refused), len(bad) + 1)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(self.api.jobs['mgr-w00']['metadata']['annotations']['job-manager/run'], 'good')
        texts = ' '.join(p.read_text() for p in refused) + ' '.join(self.logs)
        self.assertNotIn('forbiddenword', texts.lower(), 'refusals never echo deny-listed words')
        self.assertEqual(list((self.state / 'inbox').iterdir()), [])

    def test_duplicate_run_id_is_refused(self):
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        self.submit(run_spec(slots=2), 'again.json')
        manager.run_once(T0 + 30)
        self.assertEqual(self.api.creates, 1)
        self.assertEqual(len(list((self.state / 'refused').glob('again-*.json'))), 1)

    def test_foreign_job_under_a_pool_name_is_never_touched(self):
        foreign = {'apiVersion': 'batch/v1', 'kind': 'Job', 'metadata': {'name': 'mgr-w00', 'uid': 'foreign-uid'},
                   'status': {}}
        self.api.jobs['mgr-w00'] = foreign
        self.submit(run_spec(slots=2))
        manager = self.manager()
        manager.run_once(T0)
        manager.run_once(T0 + 30)
        self.assertIn('mgr-w00', self.api.jobs)
        self.assertEqual(self.api.jobs['mgr-w00']['metadata']['uid'], 'foreign-uid')
        self.assertEqual(sorted(self.api.jobs), ['mgr-w00', 'mgr-w01', 'mgr-w02'])
        self.assertTrue(self.events('REFUSED'))
        # Our own Job replaced under the same name by an object we did not record: never deleted.
        replaced = copy.deepcopy(self.api.jobs['mgr-w01'])
        replaced['metadata']['uid'] = 'someone-else'
        replaced['metadata']['labels'] = {}
        self.api.jobs['mgr-w01'] = replaced
        self.api.fail('mgr-w01', 'BackoffLimitExceeded')
        manager.run_once(T0 + 60)
        self.assertEqual(self.api.jobs['mgr-w01']['metadata']['uid'], 'someone-else')
        self.assertEqual(self.api.deleted, [])
        self.assert_pool_only()

    def test_uid_precondition_protects_a_replaced_job(self):
        client = self.client()
        self.api.jobs['mgr-w05'] = {'metadata': {'name': 'mgr-w05', 'uid': 'current'}, 'status': {}}
        with self.assertRaises(ApiError) as caught:
            client.delete_job('mgr-w05', 'stale')
        self.assertEqual(caught.exception.status, 409)
        with self.assertRaises(ApiError) as caught:
            client.delete_job('outside-pool', 'x')
        self.assertEqual(caught.exception.status, 403)
        self.assertIn('mgr-w05', self.api.jobs)

    def test_runaway_backs_off_then_stops(self):
        self.submit(run_spec())
        manager = self.manager()
        now = T0
        manager.run_once(now)
        delays = []
        for attempt in (1, 2, 3):
            self.marker('alpha', 0, attempt, 'start', node='node-a', time=manager_module.iso(now + 1))
            self.marker('alpha', 0, attempt, 'exit', code=1, signal='', time=manager_module.iso(now + 2))
            self.api.fail('mgr-w00', 'PodFailurePolicy', 'Container worker for pod ns/x failed with exit code 1 '
                                                         'matching FailJob rule at index 1')
            now += 30
            manager.run_once(now)
            slot = self.run_state()['slots'][0]
            delays.append(slot['next_at'] - now)
            now = slot['next_at']
            manager.run_once(now)
        self.assertEqual(delays, [60, 120, 240])
        self.assertEqual(self.api.creates, 3)
        self.assertTrue((self.state / 'runs/alpha/STOPPED-RETRIES.json').exists())
        self.assertEqual(self.run_state()['status'], 'closed')
        self.assertEqual(self.run_state()['avoid'], [], 'clean non-zero exits are not node problems')

    def test_attempt_budget_is_bounded(self):
        self.submit(run_spec(max_attempts_per_slot=2))
        manager = self.manager()
        now = T0
        manager.run_once(now)
        for attempt in (1, 2):
            self.marker('alpha', 0, attempt, 'start', node=f'n{attempt}', time=manager_module.iso(now))
            now += 3600
            self.api.fail('mgr-w00', 'DeadlineExceeded')
            manager.run_once(now)
        manager.run_once(now + 3600)
        self.assertEqual(self.api.creates, 2)
        self.assertEqual(len(self.events('EXHAUSTED')), 1)
        self.assertTrue((self.state / 'runs/alpha/STOPPED-RETRIES.json').exists())

    def test_pause_and_stop(self):
        (self.state / 'PAUSE').write_text('')
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        self.assertEqual(self.api.creates, 0)
        (self.state / 'PAUSE').unlink()
        (self.data / 'runs/alpha').mkdir(parents=True)
        (self.data / 'runs/alpha/PAUSE').write_text('')
        spec_with_pause = self.state / 'runs/alpha/spec.json'
        self.assertTrue(spec_with_pause.exists())
        manager.run_once(T0 + 30)
        self.assertEqual(self.api.creates, 1, 'no run pause marker declared, so the run proceeds')
        (self.state / 'control/alpha').mkdir(parents=True)
        (self.state / 'control/alpha/PAUSE').write_text('')
        self.api.fail('mgr-w00', 'DeadlineExceeded')
        manager.run_once(T0 + 60)
        self.assertEqual(self.api.creates, 1, 'paused: the ended Job is not replaced')
        (self.state / 'control/alpha/PAUSE').unlink()
        manager.run_once(T0 + 90)
        self.assertEqual(self.api.creates, 2)
        (self.state / 'control/alpha/STOP').write_text('')
        manager.run_once(T0 + 120)
        self.assertEqual(self.api.jobs, {}, 'STOP deletes the running Job')
        self.assertEqual(self.run_state()['status'], 'closed')
        self.assertTrue((self.state / 'runs/alpha/stopped.json').exists())

    def test_declared_pause_marker_holds_new_creates(self):
        self.submit(run_spec(pause_marker='runs/alpha/PAUSE'))
        (self.data / 'runs/alpha').mkdir(parents=True)
        (self.data / 'runs/alpha/PAUSE').write_text('')
        self.manager().run_once(T0)
        self.assertEqual(self.api.creates, 0)

    def test_global_caps_hold_across_runs(self):
        self.policy = self.make_policy(pods=2)
        self.api.pool = set(self.policy.pool())
        self.submit(run_spec('one', slots=2))
        self.submit(run_spec('two', slots=2))
        manager = self.manager(policy=self.policy)
        manager.run_once(T0)
        manager.run_once(T0 + 30)
        self.assertEqual(self.api.creates, 2)

    def test_create_rate_is_limited(self):
        self.submit(run_spec(slots=8, per_pod={'cpu': '1', 'memory': '1Gi', 'gpus': 0}))
        manager = self.manager()
        manager.run_once(T0)
        self.assertEqual(self.api.creates, manager_module.CREATES_PER_WINDOW)
        manager.run_once(T0 + manager_module.CREATE_WINDOW_SECONDS + 1)
        self.assertEqual(self.api.creates, 8)

    def test_pending_without_start_marker_is_retried(self):
        self.submit(run_spec(pending_timeout_minutes=10))
        manager = self.manager()
        manager.run_once(T0)
        manager.run_once(T0 + 300)
        self.assertEqual(self.api.deleted, [])
        manager.run_once(T0 + 601)
        self.assertEqual(len(self.api.deleted), 1)
        self.assertEqual(self.events('END')[0]['cause'], 'not-started')

    def test_vanished_job_uses_its_exit_marker(self):
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        self.marker('alpha', 0, 1, 'start', node='n1', time=manager_module.iso(T0 + 1))
        self.marker('alpha', 0, 1, 'exit', code=0, signal='', time=manager_module.iso(T0 + 4000))
        del self.api.jobs['mgr-w00']
        manager.run_once(T0 + 8000)
        self.assertEqual(self.events('END')[0]['cause'], 'succeeded')
        self.assertEqual(self.run_state()['avoid'], [])

    def test_lease_is_exclusive(self):
        self.submit(run_spec())
        first, second = self.manager('holder-a'), self.manager('holder-b')
        first.run_once(T0)
        second.run_once(T0 + 30)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-a')
        second.run_once(T0 + 200)
        self.assertEqual(self.api.lease['spec']['holderIdentity'], 'holder-b')
        with self.assertRaises(LostLeadership):
            first.run_once(T0 + 210)
        self.assertEqual(self.api.creates, 1)

    def test_api_outage_does_nothing_then_resumes(self):
        self.submit(run_spec())
        manager = self.manager()
        manager.run_once(T0)
        down = Manager(KubeClient('http://127.0.0.1:9', NAMESPACE, token_path=self.token, timeout=1), self.policy,
                       self.state, self.data, holder='holder-a', log=self.logs.append)
        down.leader, down.last_renew = True, T0
        down.run_once(T0 + 30)   # one failed renewal: no action, no exit
        with self.assertRaises(LostLeadership):
            down.run_once(T0 + 60)
        self.assertEqual(self.api.creates, 1)


class SpecTest(unittest.TestCase):
    policy = Policy(name=NAME, caps=Caps(pods=8, cpu=quantity('64'), memory=quantity('256Gi'), gpus=0),
                    deny_words=('forbiddenword',), data_hostpath='/mnt/shared/root')

    def test_quantities(self):
        self.assertEqual(quantity('500m'), quantity('0.5'))
        self.assertEqual(quantity('1Gi'), 1024 ** 3)
        with self.assertRaises(ValueError):
            quantity('1Xi')

    def test_host_path_instance_accepts_the_root_and_children_only(self):
        good = template()
        pod = good['spec']['template']['spec']
        pod['volumes'] = [{'name': 'shared', 'hostPath': {'path': '/mnt/shared/root', 'type': 'Directory'}},
                          {'name': 'out', 'hostPath': {'path': '/mnt/shared/root/out/x', 'type': 'DirectoryOrCreate'}}]
        spec, errors = parse_spec(run_spec(template=good), self.policy)
        self.assertEqual(errors, [])
        for path in ('/mnt/shared/rootx', '/mnt/shared/root/../etc', '/'):
            bad = copy.deepcopy(good)
            bad['spec']['template']['spec']['volumes'][1]['hostPath']['path'] = path
            self.assertIsNone(parse_spec(run_spec(template=bad), self.policy)[0], path)

    def test_end_cause(self):
        def failed(reason, message=''):
            return {'status': {'conditions': [{'type': 'Failed', 'status': 'True', 'reason': reason, 'message': message}]}}
        self.assertIsNone(end_cause({'status': {}}))
        self.assertEqual(end_cause({'status': {'conditions': [{'type': 'Complete', 'status': 'True'}]}}), 'succeeded')
        self.assertEqual(end_cause(failed('DeadlineExceeded')), 'deadline')
        self.assertEqual(end_cause(failed('PodFailurePolicy', 'Pod p has condition DisruptionTarget matching')), 'disruption')
        self.assertEqual(end_cause(failed('PodFailurePolicy', 'Container c failed with exit code 137 matching')), 'exit:137')
        self.assertEqual(end_cause(failed('BackoffLimitExceeded')), 'failed')

    def test_ceiling_and_deny_list_are_required_at_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(name=NAME, state=tmp, max_pods=8, max_cpu='64', max_memory='256Gi', max_gpus=0,
                                   data_claim='data', data_hostpath=None)
            with self.assertRaises(SystemExit):
                build_policy(args)   # no deny-list file
            Path(tmp, 'deny-words.txt').write_text('ForbiddenWord\n')
            self.assertEqual(build_policy(args).deny_words, ('forbiddenword',))
            for field, value in (('max_pods', 9), ('max_cpu', '65'), ('max_memory', '257Gi'), ('max_gpus', 1)):
                with self.assertRaises(SystemExit, msg=field):
                    build_policy(SimpleNamespace(**{**vars(args), field: value}))


@unittest.skipUnless(os.path.exists('/bin/sh'), 'needs a POSIX shell')
class WrapperTest(unittest.TestCase):
    def run_wrapper(self, inner, *, terminate_after=None):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, JOB_MARKER_DIR=tmp + '/m', JOB_SLOT='2', JOB_ATTEMPT='3', JOB_NODE='node-z',
                       JOB_RUN='alpha')
            process = subprocess.Popen(['/bin/sh', '-c', WRAPPER, 'job-wrap', '/bin/sh', '-c', inner], env=env)
            if terminate_after is not None:
                deadline = time.time() + 10
                while not Path(tmp, 'm', 's2-a3.start.json').exists() and time.time() < deadline:
                    time.sleep(0.05)
                time.sleep(terminate_after)
                process.send_signal(signal.SIGTERM)
            code = process.wait(timeout=20)
            start = json.loads(Path(tmp, 'm', 's2-a3.start.json').read_text())
            exit_path = Path(tmp, 'm', 's2-a3.exit.json')
            finish = json.loads(exit_path.read_text()) if exit_path.exists() else None
            return code, start, finish

    def test_markers_and_exit_code(self):
        code, start, finish = self.run_wrapper('exit 3')
        self.assertEqual(code, 3)
        self.assertEqual((start['node'], start['slot'], start['attempt']), ('node-z', 2, 3))
        self.assertEqual((finish['code'], finish['signal']), (3, ''))

    def test_termination_is_forwarded_and_recorded(self):
        code, _, finish = self.run_wrapper('trap "exit 143" TERM; sleep 30 & wait', terminate_after=0.3)
        self.assertEqual(finish['signal'], 'TERM')
        self.assertNotEqual(code, 0)


if __name__ == '__main__':
    unittest.main()
