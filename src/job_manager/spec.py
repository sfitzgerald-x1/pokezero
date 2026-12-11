"""Run specs, instance caps and the Job template checks.

Everything here is pure: no API calls, no clock. A spec that fails any check is
refused with the list of reasons; the manager never repairs a template.
"""
from __future__ import annotations

import copy
import hashlib
import json
import posixpath
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

POOL_SIZE = 32
SPEC_VERSION = 1
RUN_ID = re.compile(r'[a-z0-9](?:[a-z0-9-]{1,38}[a-z0-9])')
ANNOTATION = 'job-manager'          # annotation and label key prefix
MANAGED_BY = 'app.kubernetes.io/managed-by'
INJECTED_ENV = ('JOB_RUN', 'JOB_SLOT', 'JOB_ATTEMPT', 'JOB_MARKER_DIR', 'JOB_NODE')
MIN_DEADLINE_SECONDS = 60
MAX_DEADLINE_SECONDS = 7 * 86400
JOB_TTL_SECONDS = 3600


def quantity(value) -> Decimal:
    """A Kubernetes quantity in base units (cores or bytes)."""
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([a-zA-Z]*)', str(value).strip())
    if not match:
        raise ValueError(f'invalid quantity {value!r}')
    scales = {'': 1, 'm': Decimal('0.001'),
              **{s: 1000 ** i for i, s in enumerate(('k', 'M', 'G', 'T', 'P'), 1)},
              **{s + 'i': 1024 ** i for i, s in enumerate('KMGTP', 1)}}
    if match[2] not in scales:
        raise ValueError(f'invalid quantity suffix in {value!r}')
    try:
        return Decimal(match[1]) * scales[match[2]]
    except InvalidOperation as error:
        raise ValueError(f'invalid quantity {value!r}') from error


@dataclass(frozen=True)
class Caps:
    pods: int
    cpu: Decimal
    memory: Decimal
    gpus: int

    def exceeds(self, other: 'Caps') -> list[str]:
        """Names of the fields where self is larger than other."""
        return [name for name in ('pods', 'cpu', 'memory', 'gpus') if getattr(self, name) > getattr(other, name)]


# Compiled-in ceiling. The manager refuses to start with caps above it, so raising
# a cap needs a reviewed code change rather than an edited argument.
CEILING = Caps(pods=8, cpu=Decimal(64), memory=quantity('256Gi'), gpus=0)
POD_CEILING = Caps(pods=1, cpu=Decimal(16), memory=quantity('128Gi'), gpus=0)


@dataclass(frozen=True)
class Policy:
    """Per-instance rules, fixed at start from the manager's arguments."""
    name: str
    caps: Caps
    deny_words: tuple[str, ...]
    data_claim: str | None = None
    data_hostpath: str | None = None

    def pool(self) -> list[str]:
        return [f'{self.name}-w{i:02d}' for i in range(POOL_SIZE)]


@dataclass
class RunSpec:
    run_id: str
    template: dict
    slots: int
    cpu: Decimal
    memory: Decimal
    done_marker: str
    marker_dir: str
    pod_shared_mount: str
    pause_marker: str | None = None
    only_nodes: list[str] = field(default_factory=list)
    avoid_nodes: list[str] = field(default_factory=list)
    spread: bool = False
    avoid_pod_labels: list[dict] = field(default_factory=list)
    max_attempts_per_slot: int = 10
    max_wall_hours: float | None = None
    pending_timeout_minutes: float = 30.0
    digest: str = ''

    def pod_caps(self) -> Caps:
        return Caps(pods=1, cpu=self.cpu, memory=self.memory, gpus=0)


def spec_digest(raw: dict) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _relative_path(value, name: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or not value:
        errors.append(f'{name} must be a non-empty relative path')
        return None
    normal = posixpath.normpath(value)
    if value.startswith('/') or normal == '.' or normal.startswith('..') or '\x00' in value:
        errors.append(f'{name} must stay inside the shared volume')
        return None
    return normal


def _string_list(value, name: str, errors: list[str]) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        errors.append(f'{name} must be a list of non-empty strings')
        return []
    return list(value)


def parse_spec(raw, policy: Policy) -> tuple[RunSpec | None, list[str]]:
    """Validate a run spec. Returns (spec, []) or (None, reasons)."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return None, ['spec must be a JSON object']
    known = {'version', 'run_id', 'template', 'slots', 'per_pod', 'done_marker', 'pause_marker', 'marker_dir',
             'pod_shared_mount', 'placement', 'max_attempts_per_slot', 'max_wall_hours', 'pending_timeout_minutes'}
    unknown = sorted(set(raw) - known)
    if unknown:
        errors.append(f'unknown fields: {unknown}')
    if raw.get('version') != SPEC_VERSION:
        errors.append(f'version must be {SPEC_VERSION}')
    run_id = raw.get('run_id')
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        errors.append('run_id must be 3-40 lowercase letters, digits or dashes')
    slots = raw.get('slots')
    if not isinstance(slots, int) or isinstance(slots, bool) or not 1 <= slots <= policy.caps.pods:
        errors.append(f'slots must be an integer from 1 to {policy.caps.pods}')
    per_pod = raw.get('per_pod')
    cpu = memory = None
    if not isinstance(per_pod, dict) or set(per_pod) - {'cpu', 'memory', 'gpus'}:
        errors.append('per_pod must be an object with cpu, memory and gpus')
    else:
        try:
            cpu, memory = quantity(per_pod.get('cpu')), quantity(per_pod.get('memory'))
        except ValueError as error:
            errors.append(f'per_pod: {error}')
        if per_pod.get('gpus', 0) != 0:
            errors.append('GPU jobs are not supported')
    if cpu is not None and memory is not None:
        pod = Caps(pods=1, cpu=cpu, memory=memory, gpus=0)
        if cpu <= 0 or memory <= 0:
            errors.append('per_pod cpu and memory must be positive')
        over = pod.exceeds(POD_CEILING)
        if over:
            errors.append(f'per_pod exceeds the per-pod ceiling in {over}')
        if isinstance(slots, int) and not isinstance(slots, bool):
            total = Caps(pods=slots, cpu=cpu * slots, memory=memory * slots, gpus=0)
            over = total.exceeds(policy.caps)
            if over:
                errors.append(f'slots x per_pod exceeds the instance caps in {over}')
    done = _relative_path(raw.get('done_marker'), 'done_marker', errors)
    markers = _relative_path(raw.get('marker_dir'), 'marker_dir', errors)
    pause = None
    if raw.get('pause_marker') is not None:
        pause = _relative_path(raw.get('pause_marker'), 'pause_marker', errors)
    mount = raw.get('pod_shared_mount')
    if not isinstance(mount, str) or not mount.startswith('/') or posixpath.normpath(mount) != mount:
        errors.append('pod_shared_mount must be a normalised absolute path')
    placement = raw.get('placement') or {}
    if not isinstance(placement, dict) or set(placement) - {'only_nodes', 'avoid_nodes', 'spread', 'avoid_pod_labels'}:
        errors.append('placement accepts only_nodes, avoid_nodes, spread and avoid_pod_labels')
        placement = {}
    only = _string_list(placement.get('only_nodes'), 'placement.only_nodes', errors)
    avoid = _string_list(placement.get('avoid_nodes'), 'placement.avoid_nodes', errors)
    spread = placement.get('spread', False)
    if not isinstance(spread, bool):
        errors.append('placement.spread must be true or false')
    protected = placement.get('avoid_pod_labels') or []
    if not isinstance(protected, list) or not all(
            isinstance(s, dict) and s and all(isinstance(k, str) and isinstance(v, str) for k, v in s.items())
            for s in protected):
        errors.append('placement.avoid_pod_labels must be a list of non-empty label maps')
        protected = []
    attempts = raw.get('max_attempts_per_slot', 10)
    if not isinstance(attempts, int) or isinstance(attempts, bool) or not 1 <= attempts <= 100:
        errors.append('max_attempts_per_slot must be an integer from 1 to 100')
    wall = raw.get('max_wall_hours')
    if wall is not None and (not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall <= 0):
        errors.append('max_wall_hours must be positive')
    pending = raw.get('pending_timeout_minutes', 30)
    if not isinstance(pending, (int, float)) or isinstance(pending, bool) or not 1 <= pending <= 24 * 60:
        errors.append('pending_timeout_minutes must be from 1 to 1440')
    template = raw.get('template')
    if not isinstance(template, dict):
        errors.append('template must be a Job manifest object')
    if errors:
        return None, errors
    spec = RunSpec(run_id=run_id, template=template, slots=slots, cpu=cpu, memory=memory, done_marker=done,
                   marker_dir=markers, pod_shared_mount=mount, pause_marker=pause, only_nodes=only,
                   avoid_nodes=avoid, spread=spread, avoid_pod_labels=protected, max_attempts_per_slot=attempts,
                   max_wall_hours=wall, pending_timeout_minutes=float(pending), digest=spec_digest(raw))
    errors = check_template(spec, policy)
    if not errors:
        # A full trial render runs the visible-word check over everything the Job would carry.
        errors = check_rendered(render_job(spec, policy, slot=0, attempt=1, name=policy.pool()[0],
                                           holder='validation', avoid=[]), policy)
    return (spec, []) if not errors else (None, errors)


def _is_gpu_resource(key: str) -> bool:
    return 'gpu' in key.lower()


def check_template(spec: RunSpec, policy: Policy) -> list[str]:
    """Structural and safety checks on the declared Job template."""
    errors: list[str] = []
    job = spec.template
    if job.get('apiVersion') != 'batch/v1' or job.get('kind') != 'Job':
        return ['template must be a batch/v1 Job']
    if set(job) - {'apiVersion', 'kind', 'metadata', 'spec'}:
        errors.append('template has unexpected top-level fields')
    meta = job.get('metadata') or {}
    for key in (meta.get('labels') or {}):
        if key == MANAGED_BY or key.startswith(ANNOTATION + '/'):
            errors.append(f'template label {key} is reserved')
    for key in (meta.get('annotations') or {}):
        if key.startswith(ANNOTATION + '/'):
            errors.append(f'template annotation {key} is reserved')
    job_spec = job.get('spec') or {}
    for key in ('completionMode', 'manualSelector', 'selector', 'podFailurePolicy', 'successPolicy', 'podReplacementPolicy',
                'managedBy', 'backoffLimitPerIndex', 'maxFailedIndexes'):
        if key in job_spec:
            errors.append(f'template spec.{key} is not supported')
    for key in ('completions', 'parallelism'):
        if job_spec.get(key, 1) != 1:
            errors.append(f'template spec.{key} must be 1')
    if job_spec.get('suspend'):
        errors.append('template must not be suspended')
    deadline = job_spec.get('activeDeadlineSeconds')
    if not isinstance(deadline, int) or isinstance(deadline, bool) or not MIN_DEADLINE_SECONDS <= deadline <= MAX_DEADLINE_SECONDS:
        errors.append(f'template spec.activeDeadlineSeconds must be {MIN_DEADLINE_SECONDS}-{MAX_DEADLINE_SECONDS}')
    pod_template = job_spec.get('template') or {}
    pod_meta = pod_template.get('metadata') or {}
    for key in (pod_meta.get('labels') or {}):
        if key == MANAGED_BY or key.startswith(ANNOTATION + '/'):
            errors.append(f'pod label {key} is reserved')
    pod = pod_template.get('spec')
    if not isinstance(pod, dict):
        return errors + ['template has no pod spec']
    if pod.get('restartPolicy') != 'Never':
        errors.append('pod restartPolicy must be Never')
    for key in ('nodeName', 'initContainers', 'ephemeralContainers'):
        if pod.get(key):
            errors.append(f'pod {key} is not allowed')
    for key in ('hostNetwork', 'hostPID', 'hostIPC'):
        if pod.get(key):
            errors.append(f'pod {key} is not allowed')
    for key in ('serviceAccountName', 'serviceAccount'):
        if pod.get(key) not in (None, 'default'):
            errors.append(f'pod {key} must be absent or default')
    if pod.get('automountServiceAccountToken'):
        errors.append('pod must not mount a service account token')
    volumes = {}
    for volume in pod.get('volumes') or []:
        name = volume.get('name')
        sources = set(volume) - {'name'}
        volumes[name] = volume
        if sources == {'emptyDir'}:
            continue
        if sources == {'persistentVolumeClaim'}:
            claim = (volume['persistentVolumeClaim'] or {}).get('claimName')
            if policy.data_claim is None or claim != policy.data_claim:
                errors.append(f'volume {name}: claim is not on the allow-list')
            if set(volume['persistentVolumeClaim'] or {}) - {'claimName', 'readOnly'}:
                errors.append(f'volume {name}: unexpected claim fields')
            continue
        if sources == {'hostPath'}:
            path = (volume['hostPath'] or {}).get('path') or ''
            root = policy.data_hostpath
            if (root is None or posixpath.normpath(path) != path
                    or not (path == root or path.startswith(root.rstrip('/') + '/'))):
                errors.append(f'volume {name}: host path is not on the allow-list')
            continue
        errors.append(f'volume {name}: only emptyDir, the shared claim or the shared host path are allowed')
    containers = pod.get('containers') or []
    if len(containers) != 1:
        return errors + ['pod must have exactly one container']
    container = containers[0]
    command = container.get('command')
    if not isinstance(command, list) or not command or not all(isinstance(c, str) for c in command):
        errors.append('container command must be an explicit list of strings')
    args = container.get('args', [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        errors.append('container args must be a list of strings')
    security = container.get('securityContext') or {}
    if security.get('privileged') or security.get('allowPrivilegeEscalation'):
        errors.append('container must not be privileged')
    if (security.get('capabilities') or {}).get('add'):
        errors.append('container must not add capabilities')
    if container.get('envFrom'):
        errors.append('container envFrom is not allowed')
    for env in container.get('env') or []:
        if env.get('name') in INJECTED_ENV:
            errors.append(f'env {env.get("name")} is reserved')
        source = env.get('valueFrom') or {}
        if 'secretKeyRef' in source or 'configMapKeyRef' in source:
            errors.append(f'env {env.get("name")}: secret and config-map references are not allowed')
    resources = container.get('resources') or {}
    requests, limits = resources.get('requests') or {}, resources.get('limits') or {}
    for key in set(requests) | set(limits):
        if _is_gpu_resource(key):
            errors.append('GPU resources are not supported')
    try:
        for key, expected in (('cpu', spec.cpu), ('memory', spec.memory)):
            if key not in requests or key not in limits:
                errors.append(f'container must set {key} requests and limits')
            elif quantity(requests[key]) != expected or quantity(limits[key]) != expected:
                errors.append(f'container {key} must equal per_pod {key} in requests and limits')
    except ValueError as error:
        errors.append(f'container resources: {error}')
    shared_mounts = [m for m in container.get('volumeMounts') or [] if m.get('mountPath') == spec.pod_shared_mount]
    if len(shared_mounts) != 1:
        errors.append('pod_shared_mount must be exactly one container mount')
    else:
        mount = shared_mounts[0]
        volume = volumes.get(mount.get('name')) or {}
        is_root = ((policy.data_claim is not None
                    and (volume.get('persistentVolumeClaim') or {}).get('claimName') == policy.data_claim)
                   or (policy.data_hostpath is not None and (volume.get('hostPath') or {}).get('path') == policy.data_hostpath))
        if not is_root or mount.get('subPath') or mount.get('subPathExpr') or mount.get('readOnly'):
            errors.append('pod_shared_mount must be a writable mount of the whole shared volume')
    return errors


def visible_hits(obj, words: tuple[str, ...]) -> list[str]:
    """Deny-list words found anywhere in a manifest's keys or values."""
    text = json.dumps(obj, sort_keys=True).lower()
    return sorted({w for w in words if w in text})


def check_rendered(job: dict, policy: Policy) -> list[str]:
    hits = visible_hits(job, policy.deny_words)
    # Never echo the words themselves into refusal files or logs.
    return [f'{len(hits)} deny-listed word(s) appear in the rendered Job'] if hits else []


WRAPPER = r'''set -u
d="$JOB_MARKER_DIR"; mkdir -p "$d"
p="$d/s${JOB_SLOT}-a${JOB_ATTEMPT}"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
printf '{"event":"start","node":"%s","slot":%s,"attempt":%s,"time":"%s"}\n' "$JOB_NODE" "$JOB_SLOT" "$JOB_ATTEMPT" "$(now)" > "$p.start.tmp" && mv "$p.start.tmp" "$p.start.json"
signal=""
"$@" &
child=$!
trap 'signal=TERM; kill -TERM "$child" 2>/dev/null' TERM
trap 'signal=INT; kill -INT "$child" 2>/dev/null' INT
wait "$child"; code=$?
while kill -0 "$child" 2>/dev/null; do wait "$child"; code=$?; done
printf '{"event":"exit","code":%s,"signal":"%s","time":"%s"}\n' "$code" "$signal" "$(now)" > "$p.exit.tmp" && mv "$p.exit.tmp" "$p.exit.json"
exit "$code"
'''


def _node_terms(affinity: dict, expressions: list[dict]) -> None:
    """AND the expressions into every required node-selector term."""
    if not expressions:
        return
    node = affinity.setdefault('nodeAffinity', {})
    required = node.setdefault('requiredDuringSchedulingIgnoredDuringExecution', {})
    terms = required.setdefault('nodeSelectorTerms', [])
    if not terms:
        terms.append({})
    for term in terms:
        term.setdefault('matchExpressions', []).extend(copy.deepcopy(expressions))


def render_job(spec: RunSpec, policy: Policy, *, slot: int, attempt: int, name: str, holder: str,
               avoid: list[str]) -> dict:
    """The exact Job the manager would create for one attempt of one slot."""
    job = copy.deepcopy(spec.template)
    meta = job.setdefault('metadata', {})
    for key in ('name', 'generateName', 'namespace', 'uid', 'resourceVersion', 'creationTimestamp', 'ownerReferences',
                'managedFields', 'finalizers'):
        meta.pop(key, None)
    job.pop('status', None)
    meta['name'] = name
    labels = {**(meta.get('labels') or {}), MANAGED_BY: policy.name, f'{ANNOTATION}/run': spec.run_id}
    meta['labels'] = labels
    meta['annotations'] = {**(meta.get('annotations') or {}), f'{ANNOTATION}/run': spec.run_id,
                           f'{ANNOTATION}/slot': str(slot), f'{ANNOTATION}/attempt': str(attempt),
                           f'{ANNOTATION}/holder': holder, f'{ANNOTATION}/spec': spec.digest[:16]}
    job_spec = job['spec']
    job_spec['backoffLimit'] = 0
    job_spec['ttlSecondsAfterFinished'] = JOB_TTL_SECONDS
    job_spec['podFailurePolicy'] = {'rules': [
        {'action': 'FailJob', 'onPodConditions': [{'type': 'DisruptionTarget', 'status': 'True'}]},
        {'action': 'FailJob', 'onExitCodes': {'operator': 'NotIn', 'values': [0]}},
    ]}
    pod_template = job_spec['template']
    pod_meta = pod_template.setdefault('metadata', {})
    pod_meta['labels'] = {**(pod_meta.get('labels') or {}), MANAGED_BY: policy.name, f'{ANNOTATION}/run': spec.run_id}
    pod = pod_template['spec']
    pod.pop('serviceAccount', None)
    pod.pop('serviceAccountName', None)
    pod['automountServiceAccountToken'] = False
    container = pod['containers'][0]
    original = list(container.get('command') or []) + list(container.get('args') or [])
    container['command'] = ['/bin/sh', '-c', WRAPPER, 'job-wrap', *original]
    container.pop('args', None)
    container['env'] = list(container.get('env') or []) + [
        {'name': 'JOB_RUN', 'value': spec.run_id},
        {'name': 'JOB_SLOT', 'value': str(slot)},
        {'name': 'JOB_ATTEMPT', 'value': str(attempt)},
        {'name': 'JOB_MARKER_DIR', 'value': posixpath.join(spec.pod_shared_mount, spec.marker_dir)},
        {'name': 'JOB_NODE', 'valueFrom': {'fieldRef': {'fieldPath': 'spec.nodeName'}}},
    ]
    affinity = pod.setdefault('affinity', {})
    expressions = []
    if spec.only_nodes:
        expressions.append({'key': 'kubernetes.io/hostname', 'operator': 'In', 'values': sorted(set(spec.only_nodes))})
    excluded = sorted(set(spec.avoid_nodes) | set(avoid))
    if excluded:
        expressions.append({'key': 'kubernetes.io/hostname', 'operator': 'NotIn', 'values': excluded})
    _node_terms(affinity, expressions)
    anti = []
    if spec.spread:
        anti.append({'labelSelector': {'matchLabels': {f'{ANNOTATION}/run': spec.run_id}},
                     'topologyKey': 'kubernetes.io/hostname'})
    for selector in spec.avoid_pod_labels:
        anti.append({'labelSelector': {'matchLabels': dict(selector)}, 'topologyKey': 'kubernetes.io/hostname'})
    if anti:
        pod_anti = affinity.setdefault('podAntiAffinity', {})
        pod_anti.setdefault('requiredDuringSchedulingIgnoredDuringExecution', []).extend(anti)
    if not affinity:
        pod.pop('affinity')
    return job
