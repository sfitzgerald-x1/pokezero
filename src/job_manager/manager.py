"""Reconcile loop: one Indexed Job per run generation; all durable state in one Lease.

Kubernetes keeps each run's pods alive: the Job controller replaces failed pods
with back-off, ignores disruptions, and fails the Job when an index exhausts its
retries or the generation's deadline passes. The manager decides only when a
run's next Job is created and when a finished Job is deleted.

Durable state is one document in an annotation of the manager's Lease, written
only by compare-and-swap (an update carrying the resourceVersion that was read).
That write is also the leadership renewal, so a manager that has lost the Lease
cannot record anything. Every decision that matters (accept a run and reserve its
name, count a create, move to the next generation, close a run) is first a
successful Lease write, and only then the API call it authorises.

Each pass: read the Lease; read the 32 pool names; decide; write the Lease once;
make the calls that write authorised, each through ``admit``; then finish inbox
files and write the status file. The API is used only as the manager's Role
allows: create a Job, get or delete a Job by its pool name, get or update one Lease.
"""
from __future__ import annotations

import copy
import json

from .files import Volume
from .kube import ApiError, KubeClient
from .spec import (DIGEST_ANNOTATION, GENERATION_ANNOTATION, MANAGED_BY, RUN_ANNOTATION, RUN_LABEL, Policy, Refused,
                   canonical, load_json_bytes, parse_spec, prepare_job)
from .state import (MAX_CLOSED_RUNS, MAX_OPEN_RUNS, MAX_OUTCOME, MAX_POSTS, STATE_KEY, STATE_MAX_BYTES,
                    TRANSPORT_ERRORS, Clock, check_state, deleting, empty_state, encode_state, entry_size, is_int, iso,
                    parse_iso, terminal, usage_of)

PASS_SECONDS = 30
LEASE_SECONDS = 60
SKEW_MARGIN_SECONDS = 10           # leadership is assumed lost this long before the Lease could expire
MUTATION_BUDGET_SECONDS = 15       # a create, delete or file write needs this much assured leadership left
OBSERVATION_SECONDS = 30           # a pass acts only on observations younger than this
POST_SPACING_SECONDS = 60          # between two creates of one run, on the monotonic clock
MIN_RUN_SECONDS = 60               # a deadline failure sooner than this after creation is not retried
HALTED_RETENTION_SECONDS = 6 * 3600
FLAG_SECONDS = 15 * 60
ABSENT, UNKNOWN = 'absent', 'unknown'


class Manager:
    def __init__(self, client: KubeClient, policy: Policy, state_dir, data_dir, *, holder: str,
                 clock: Clock | None = None, lease_name: str | None = None, log=print):
        self.client, self.policy, self.holder = client, policy, holder
        self.clock = clock or Clock()
        self.echo = log
        self.files = Volume(state_dir, data_dir, policy, self.clock, log, self.assured)
        self.lease_name = lease_name or policy.name
        self.started = self.clock.monotonic()
        self.mode, self.state, self.leader_until = 'starting', None, 0.0
        self.observed = None              # standby: ((holder, renewTime, resourceVersion), first seen)
        self.last_post: dict = {}         # run -> monotonic time of its last create
        self.rejected: dict = {}          # run -> why the API refused its last create
        self.since: dict = {}             # (run, flag) -> monotonic time first seen
        self.obs, self.obs_started = {}, 0.0

    def mono(self) -> float:
        return self.clock.monotonic()

    def assured(self) -> bool:
        return self.mono() + MUTATION_BUDGET_SECONDS <= self.leader_until

    # ----- one pass -----
    def run_once(self) -> None:
        self.actions, self.finals, self.notes, self.flags, self.seen = [], [], [], {}, set()
        self.accepted_now, self.ambiguous = [], False
        lease = self.read_lease()
        if lease is None:
            return
        state, problem = self.read_state(lease)
        if problem:
            self.mode = 'hold'
            if self.write_lease(lease, None):
                self.files.log('HOLD', reason=problem)
                self.files.write_status({'time': iso(self.clock.wall()), 'mode': 'hold', 'reason': problem})
            return
        self.observe()
        new = copy.deepcopy(state)
        self.decide(new)
        for name in self.files.inbox_batch():
            try:
                self.consider(new, name)
            except Exception as error:   # one entry's trouble never stops the others
                self.notes.append(('INBOX_ERROR', {'entry': self.files.say(name), 'error': type(error).__name__}))
        text = self.encode(new, state)
        if not self.write_lease(lease, text):
            return
        self.mode, self.state = 'leading', new
        for event, fields in self.notes:
            self.files.log(event, **fields)
        for action in self.actions:
            if self.ambiguous:
                self.files.log('ACTIONS_STOPPED', reason='an earlier outcome is unknown; the next pass re-observes')
                break
            if self.admit(*action):
                (self.post if action[0] == 'post' else self.delete)(*action[1:])
        self.finish_files()
        self.write_status(new)

    def read_lease(self):
        sent = self.mono()
        try:
            lease = self.client.get_lease(self.lease_name)
        except (ApiError, *TRANSPORT_ERRORS) as error:
            self.mode = 'lease-unreadable'
            self.echo(json.dumps({'event': 'LEASE_UNREADABLE', 'error': type(error).__name__}))
            return None
        if not isinstance(lease, dict) or not isinstance(lease.get('metadata'), dict):
            self.mode = 'lease-invalid'
            return None
        if not isinstance(lease.get('spec'), dict):
            lease['spec'] = {}
        holder = lease['spec'].get('holderIdentity')
        if holder and holder != self.holder:
            self.leader_until = 0.0
            key = (holder, lease['spec'].get('renewTime'), lease['metadata'].get('resourceVersion'))
            duration = lease['spec'].get('leaseDurationSeconds')
            duration = max(duration if is_int(duration, 0, 86400) else 0, LEASE_SECONDS)
            if self.observed is None or self.observed[0] != key:
                self.observed = (key, sent)
            if sent - self.observed[1] < duration + SKEW_MARGIN_SECONDS:
                self.mode = 'standby'
                return None
        self.observed = None
        return lease

    def read_state(self, lease):
        notes = lease['metadata'].get('annotations')
        if notes is not None and not isinstance(notes, dict):
            return None, 'Lease annotations are not a map'
        text = (notes or {}).get(STATE_KEY)
        if text is None:
            if lease['spec'].get('holderIdentity'):
                return None, 'state annotation missing'
            return empty_state(), None
        if not isinstance(text, str) or len(text.encode('utf-8')) > STATE_MAX_BYTES:
            return None, 'state annotation oversized or not a string'
        try:
            doc = load_json_bytes(text.encode('utf-8'), STATE_MAX_BYTES)
        except Refused:
            return None, 'state annotation is not valid JSON'
        if not check_state(doc, self.policy):
            return None, 'state annotation fails its checks'
        return doc, None

    def write_lease(self, lease, text) -> bool:
        """The pass's one compare-and-swap: renewal, and the new state when ``text`` is given."""
        spec, wall = lease['spec'], iso(self.clock.wall())
        if spec.get('holderIdentity') != self.holder:
            count = spec.get('leaseTransitions')
            spec.update(holderIdentity=self.holder, acquireTime=wall,
                        leaseTransitions=(count if is_int(count, 0, 2 ** 31) else 0) + 1)
        spec.update(renewTime=wall, leaseDurationSeconds=LEASE_SECONDS)
        if text is not None:
            lease['metadata']['annotations'] = {**(lease['metadata'].get('annotations') or {}), STATE_KEY: text}
        sent = self.mono()
        try:
            self.client.update_lease(lease)
        except (ApiError, *TRANSPORT_ERRORS) as error:
            conflict = isinstance(error, ApiError) and error.status == 409
            self.mode, self.leader_until = ('not-leader' if conflict else 'lease-write-unknown'), 0.0
            self.echo(json.dumps({'event': 'LEASE_WRITE_FAILED', 'conflict': conflict, 'error': type(error).__name__}))
            return False
        self.leader_until = sent + LEASE_SECONDS - SKEW_MARGIN_SECONDS
        return True

    def observe(self) -> None:
        self.obs_started, self.obs = self.mono(), {}
        for name in self.policy.pool():
            try:
                job = self.client.get_job(name)
            except (ApiError, *TRANSPORT_ERRORS):
                job = UNKNOWN
            if job is None:
                job = ABSENT
            elif job != UNKNOWN and not (isinstance(job, dict) and isinstance(job.get('metadata'), dict)):
                job = UNKNOWN
            self.obs[name] = job

    def identity(self, job, run_id: str, entry: dict) -> bool:
        """The one test of whether an object under a pool name is this run's current generation."""
        if not isinstance(job, dict) or not isinstance(job.get('metadata'), dict):
            return False
        meta = job['metadata']
        labels = meta.get('labels') if isinstance(meta.get('labels'), dict) else {}
        notes = meta.get('annotations') if isinstance(meta.get('annotations'), dict) else {}
        return (meta.get('name') == entry['name'] and isinstance(meta.get('uid'), str) and bool(meta['uid'])
                and labels.get(MANAGED_BY) == self.policy.name and labels.get(RUN_LABEL) == run_id
                and notes.get(RUN_ANNOTATION) == run_id and notes.get(DIGEST_ANNOTATION) == entry['digest']
                and notes.get(GENERATION_ANNOTATION) == str(entry['gen']))

    def usage(self, state: dict):
        return usage_of(state['open'], self.obs, self.identity)

    def flag(self, run_id: str, kind: str, timed: bool = False) -> None:
        start = self.since.setdefault((run_id, kind), self.mono())
        self.seen.add((run_id, kind))
        if not timed or self.mono() - start >= FLAG_SECONDS:
            self.flags.setdefault(run_id, []).append(kind)

    # ----- decisions (no side effects beyond the new state, actions and notes) -----
    def decide(self, state: dict) -> None:
        self.budget, self.blocked = self.usage(state)
        for run_id in sorted(state['open'], key=lambda r: state['open'][r]['seq']):
            saved = copy.deepcopy(state['open'][run_id])
            try:
                self.advance(state, run_id, state['open'][run_id])
            except Exception as error:   # one run's trouble never stops the others
                state['open'][run_id] = saved
                state['closed'] = [c for c in state['closed'] if c[0] != run_id]
                self.actions = [a for a in self.actions if a[1] != run_id]
                self.finals = [f for f in self.finals if f != ('drop-spec', saved['digest'])]
                self.notes = [n for n in self.notes if n[1].get('run') != run_id]
                self.flag(run_id, f'error: {type(error).__name__}')
        self.since = {key: value for key, value in self.since.items() if key in self.seen}
        self.files.keep_specs({e['digest'] for e in state['open'].values()})

    def advance(self, state: dict, run_id: str, e: dict) -> None:
        o, wall, ctl = self.obs.get(e['name'], UNKNOWN), self.clock.wall(), None
        if e['phase'] != 'closing':
            stop = self.files.stop(run_id)
            if stop is None:
                return self.flag(run_id, 'control files unreadable')
            if stop:
                return self.close(state, run_id, e, o, wall, 'stopped')
            spec, problem = self.files.load_spec(e['digest'])
            if problem:
                if problem.startswith('invalid'):
                    return self.close(state, run_id, e, o, wall, 'halted: ' + problem)
                return self.flag(run_id, problem)
            ctl = self.files.controls(run_id, spec)
            if None in ctl.values():
                return self.flag(run_id, 'control files unreadable')
        if o == UNKNOWN:
            return self.flag(run_id, 'job unknown', timed=True)
        if isinstance(o, dict) and not self.identity(o, run_id, e):
            return self.flag(run_id, 'foreign object under its name')
        while True:   # each phase moves forward only, so this ends
            phase = e['phase']
            if phase == 'closing':
                return self.closing(state, run_id, e, o, wall)
            if ctl['done'] and (o == ABSENT or terminal(o)[0] is not None or phase == 'waiting'):
                return self.close(state, run_id, e, o, wall, 'done')
            if phase == 'waiting':
                if ctl['pause'] or self.blocked or o != ABSENT:
                    return None
                if self.budget.plus(entry_size(e)).exceeds(self.policy.caps):
                    return self.flag(run_id, 'waiting for capacity')
                self.budget = self.budget.plus(entry_size(e))
                self.transition(e, run_id, phase='creating', gen=1, posts=0)
            elif phase == 'creating':
                if o != ABSENT:
                    self.transition(e, run_id, phase='live')
                    continue
                if ctl['pause']:
                    return None
                if e['posts'] >= MAX_POSTS:
                    return self.close(state, run_id, e, o, wall, 'halted: create not sticking')
                if run_id in self.rejected:
                    return self.close(state, run_id, e, o, wall, 'halted: create refused: ' + self.rejected[run_id])
                if self.mono() - self.last_post.get(run_id, self.started) < POST_SPACING_SECONDS:
                    return None
                try:
                    data = prepare_job(spec, self.policy, generation=e['gen'], name=e['name'])
                except Refused as refusal:
                    return self.close(state, run_id, e, o, wall, 'halted: refused at render: ' + '; '.join(refusal.reasons))
                self.transition(e, run_id, posts=e['posts'] + 1)
                self.actions.append(('post', run_id, e['name'], data))
                return None
            elif phase == 'live':
                if o == ABSENT:
                    return self.close(state, run_id, e, o, wall, 'halted: vanished')
                kind, found = terminal(o)
                if kind == 'Complete':
                    return self.close(state, run_id, e, o, wall, 'done')
                if kind is None:
                    status = o.get('status') if isinstance(o.get('status'), dict) else {}
                    if not is_int(status.get('ready'), e['slots'], 10 ** 6):
                        self.flag(run_id, 'ready below slots', timed=True)
                    return None
                reason = found.get('reason') if isinstance(found.get('reason'), str) else 'Failed'
                ran = [parse_iso(found.get('lastTransitionTime')), parse_iso(o['metadata'].get('creationTimestamp'))]
                if (reason != 'DeadlineExceeded' or e['gen'] >= e['max_gen'] or None in ran
                        or ran[0] - ran[1] < MIN_RUN_SECONDS):
                    return self.close(state, run_id, e, o, wall, 'halted: ' + reason)
                if ctl['pause']:
                    return None
                self.transition(e, run_id, phase='deleting')
            elif phase == 'deleting':
                if o != ABSENT:
                    if not deleting(o):
                        self.actions.append(('delete', run_id, e['name'], o['metadata']['uid']))
                    return None
                if ctl['pause']:
                    return None
                self.transition(e, run_id, phase='creating', gen=e['gen'] + 1, posts=0)

    def transition(self, e: dict, run_id: str, **changes) -> None:
        e.update(changes)
        self.notes.append(('TRANSITION', {'run': run_id, **{k: e[k] for k in ('phase', 'gen', 'posts', 'outcome')}}))

    def close(self, state, run_id, e, o, wall, outcome) -> None:
        kind, _, detail = outcome.partition(':')
        text = (kind + (': ' + self.files.say(detail.strip()) if detail.strip() else ''))[:MAX_OUTCOME]
        self.transition(e, run_id, phase='closing', outcome=text if text.isascii() and text.isprintable() else kind)
        if o == UNKNOWN or (isinstance(o, dict) and not self.identity(o, run_id, e)):
            return None
        return self.closing(state, run_id, e, o, wall)

    def closing(self, state, run_id, e, o, wall) -> None:
        if o == ABSENT:
            state['closed'] = (state['closed'] + [[run_id, e['outcome'].split(':')[0], iso(wall)[:10]]])[-MAX_CLOSED_RUNS:]
            del state['open'][run_id]
            self.finals.append(('drop-spec', e['digest']))
            self.rejected.pop(run_id, None)
            self.notes.append(('CLOSED', {'run': run_id, 'outcome': e['outcome']}))
            return None
        if deleting(o):
            return None
        kind, found = terminal(o)
        if e['outcome'].startswith('halted') and kind == 'Failed':
            ended = parse_iso(found.get('lastTransitionTime'))
            if ended is not None and wall < ended + HALTED_RETENTION_SECONDS:   # the only decision on the wall clock
                return self.flag(run_id, 'halted Job kept for inspection')
        self.actions.append(('delete', run_id, e['name'], o['metadata']['uid']))
        return None

    def consider(self, state: dict, name: str) -> None:
        raw, reasons = self.files.read_entry(name)
        spec = None
        if raw is not None:
            spec, reasons = parse_spec(raw, self.policy)
        if spec is None:
            return self.finals.append(('refuse', name, reasons))
        runs = state['open']
        if spec.run_id in runs:
            if runs[spec.run_id]['digest'] != spec.digest:
                return self.finals.append(('refuse', name, ['run id already open with another spec']))
            return self.finals.append(('accept', name, spec.run_id, spec.digest, canonical(raw)))
        if any(item[0] == spec.run_id for item in state['closed']):
            return self.finals.append(('refuse', name, ['run id already used']))
        taken = {e['name'] for e in runs.values()}
        free = [n for n in self.policy.pool() if n not in taken and self.obs.get(n) == ABSENT]
        if len(runs) >= MAX_OPEN_RUNS or not free:
            return None   # stays in the inbox until there is room
        runs[spec.run_id] = {'name': free[0], 'digest': spec.digest, 'phase': 'waiting', 'gen': 0, 'posts': 0,
                             'max_gen': spec.max_generations, 'slots': spec.slots, 'mcpu': spec.mcpu,
                             'memory': spec.memory, 'outcome': None,
                             'seq': max([e['seq'] for e in runs.values()] + [state['rev']]) + 1}
        self.accepted_now.append(spec.run_id)
        self.finals.append(('accept', name, spec.run_id, spec.digest, canonical(raw)))
        self.notes.append(('ACCEPTED', {'run': spec.run_id, 'name': free[0]}))

    def encode(self, new: dict, old: dict) -> str:
        """Fit the size budget: drop the oldest closed entries, then defer this pass's acceptances.
        Open runs are never dropped."""
        if new != old:
            new['rev'] = old['rev'] + 1
        text = encode_state(new)
        while len(text.encode()) > STATE_MAX_BYTES and new['closed']:
            new['closed'].pop(0)
            text = encode_state(new)
        if len(text.encode()) > STATE_MAX_BYTES and self.accepted_now:
            for run_id in self.accepted_now:
                del new['open'][run_id]
            self.finals = [f for f in self.finals if not (f[0] == 'accept' and f[2] in self.accepted_now)]
            self.notes.append(('ACCEPTANCE_DEFERRED', {'runs': list(self.accepted_now)}))
            text = encode_state(new)
        if len(text.encode()) > STATE_MAX_BYTES:
            raise RuntimeError('state document over its size budget')
        return text

    # ----- the calls the Lease write authorised -----
    def admit(self, kind: str, run_id: str, name: str, payload) -> bool:
        """The single gate in front of every create and delete."""
        e, o, reason = self.state['open'].get(run_id), self.obs.get(name, UNKNOWN), None
        if not self.assured():
            reason = 'leadership not assured'
        elif self.mono() - self.obs_started > OBSERVATION_SECONDS:
            reason, self.ambiguous = 'observations too old', True
        elif e is None or e['name'] != name:
            reason = 'run not open under this name'
        elif kind == 'post':
            spec = self.files.load_spec(e['digest'])[0]
            ctl = self.files.controls(run_id, spec) if spec else {'unknown': None}
            if e['phase'] != 'creating' or o != ABSENT:
                reason = 'not creating, or the name is not free'
            elif any(value is not False for value in ctl.values()):
                reason = 'stop, pause or completion present or unknown'
            elif self.usage(self.state)[0].exceeds(self.policy.caps):
                reason = 'over the caps'
        elif not (self.identity(o, run_id, e) and o['metadata']['uid'] == payload and not deleting(o)):
            reason = 'the Job is not the one observed'
        if reason:
            self.files.log('NOT_ADMITTED', action=kind, run=run_id, reason=reason)
        return reason is None

    def post(self, run_id: str, name: str, data: bytes) -> None:
        self.last_post[run_id] = self.mono()
        try:
            created = self.client.create_job(data)
        except ApiError as error:
            if error.status == 409:
                self.files.log('CREATE_EXISTS', run=run_id, name=name)   # the next pass adopts it or holds it
            elif error.definite:
                self.rejected[run_id] = self.files.say(f'{error.status} {error.reason}')
                self.files.log('CREATE_REFUSED', run=run_id, status=error.status, reason=self.files.say(error.reason))
            else:
                self.ambiguous = True
                self.files.log('CREATE_UNKNOWN', run=run_id, status=error.status)
        except TRANSPORT_ERRORS as error:
            self.ambiguous = True
            self.files.log('CREATE_UNKNOWN', run=run_id, error=type(error).__name__)
        else:
            entry = self.state['open'][run_id]
            self.files.log('CREATED', run=run_id, name=name, generation=entry['gen'],
                           matches=self.identity(created, run_id, entry))

    def delete(self, run_id: str, name: str, uid: str) -> None:
        try:
            sent = self.client.delete_job(name, uid)
        except (ApiError, *TRANSPORT_ERRORS) as error:
            self.ambiguous = True   # a 409 means the name now holds another object
            self.files.log('DELETE_UNKNOWN', run=run_id, name=name, error=getattr(error, 'status', type(error).__name__))
        else:
            self.files.log('DELETED' if sent else 'DELETE_ALREADY_GONE', run=run_id, name=name)

    def finish_files(self) -> None:
        for item in self.finals:
            if not self.assured():
                return
            try:
                if item[0] == 'accept':
                    self.files.store_spec(item[3], item[4])
                    self.files.remove_entry(item[1])
                elif item[0] == 'refuse':
                    self.files.refuse(item[1], item[2])
                else:
                    self.files.drop_spec(item[1])
            except OSError as error:   # left for the next pass; the inbox entry is still there
                self.files.log('FILE_ERROR', step=item[0], error=type(error).__name__)

    def write_status(self, state: dict) -> None:
        used = self.usage(state)[0]
        runs = {}
        for run_id, e in state['open'].items():
            o = self.obs.get(e['name'])
            status = o.get('status') if isinstance(o, dict) and isinstance(o.get('status'), dict) else None
            counts = {k: status.get(k) for k in ('active', 'ready', 'succeeded', 'failed', 'completedIndexes',
                                                  'failedIndexes')} if status is not None else None
            runs[run_id] = {**{k: e[k] for k in ('name', 'phase', 'gen', 'max_gen', 'posts', 'outcome')},
                            'job': counts, 'flags': self.flags.get(run_id, [])}
        caps = self.policy.caps
        self.files.write_status({'time': iso(self.clock.wall()), 'mode': self.mode, 'runs': runs,
                                 'closed': len(state['closed']),
                                 'caps': {'pods': caps.pods, 'mcpu': caps.mcpu, 'memory': caps.memory},
                                 'in_use': {'pods': used.pods, 'mcpu': used.mcpu, 'memory': used.memory}})
