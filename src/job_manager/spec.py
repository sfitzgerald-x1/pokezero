"""Run specs, instance caps and the Job validator.

Everything here is pure: no API calls, no clock. Validation is an allow-list
at every level of the Job: any field not named here is refused. Templates are
shape-checked before rendering, and the rendered Job is validated again on the
exact bytes that are sent (``prepare_job``), so nothing changes between the
check and the create.
"""
from __future__ import annotations

import copy
import hashlib
import json
import posixpath
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal

POOL_SIZE = 32
SPEC_VERSION = 1
MAX_SPEC_BYTES = 256 * 1024
MAX_JOB_BYTES = 256 * 1024
ANNOTATION = 'job-manager'          # annotation and label key prefix
MANAGED_BY = 'app.kubernetes.io/managed-by'
RUN_LABEL = f'{ANNOTATION}/run'
GENERATION_ANNOTATION = f'{ANNOTATION}/generation'
DIGEST_ANNOTATION = f'{ANNOTATION}/spec'
FIELD_ENV = {'JOB_NODE': 'spec.nodeName', 'JOB_POD': 'metadata.name'}
MANAGER_ENV = ('JOB_RUN', 'JOB_GENERATION', 'JOB_MARKER_DIR') + tuple(FIELD_ENV)
DEVICE_ENV = (('NVIDIA_VISIBLE_DEVICES', 'void'), ('CUDA_VISIBLE_DEVICES', ''))
RESERVED_ENV = MANAGER_ENV + tuple(name for name, _ in DEVICE_ENV) + ('JOB_COMPLETION_INDEX',)
DEADLINE_BOUNDS = (600, 7 * 86400)
# A backstop only: the manager deletes finished Jobs itself. A short TTL would let a Failed Job
# vanish while the manager is down, and the run would then be re-created.
JOB_TTL_SECONDS = 7 * 86400
GRACE_BOUNDS = (0, 120)
GENERATION_BOUNDS = (1, 20)
BACKOFF_BOUNDS = (0, 20)
# Disruptions (eviction, preemption, node loss) are replaced without counting; every other
# non-zero exit counts against its index's back-off.
POD_FAILURE_POLICY = {'rules': [
    {'action': 'Ignore', 'onPodConditions': [{'type': 'DisruptionTarget', 'status': 'True'}]},
]}
# The only toleration a managed pod may carry: CPU-only pods may share nodes whose GPUs are taken.
ALLOWED_TOLERATIONS = ({'key': 'nvidia.com/gpu', 'operator': 'Exists', 'effect': 'NoSchedule'},)

RUN_ID = re.compile(r'[a-z0-9][a-z0-9-]{1,38}[a-z0-9]')
DNS_SUBDOMAIN = re.compile(r'(?=.{1,253}$)[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*')
DNS_LABEL = re.compile(r'[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?')
ENV_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,127}')
LABEL_KEY = re.compile(r'([a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?/)?[A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?')
LABEL_VALUE = re.compile(r'([A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?)?')
PINNED_IMAGE = re.compile(r'[a-z0-9][a-z0-9._/:-]{0,254}@sha256:[0-9a-f]{64}')
QUANTITY = re.compile(r'(0|[1-9][0-9]{0,15})(\.[0-9]{1,9})?(m|k|M|G|T|Ki|Mi|Gi|Ti)?')
SCALES = {None: Decimal(1), 'm': Decimal('0.001'), 'k': Decimal(10) ** 3, 'M': Decimal(10) ** 6,
          'G': Decimal(10) ** 9, 'T': Decimal(10) ** 12, 'Ki': Decimal(2) ** 10, 'Mi': Decimal(2) ** 20,
          'Gi': Decimal(2) ** 30, 'Ti': Decimal(2) ** 40}
SELECTOR_OPERATORS = ('In', 'NotIn', 'Exists', 'DoesNotExist')


class Refused(Exception):
    """A spec or rendered Job failed validation."""

    def __init__(self, reasons):
        super().__init__('; '.join(str(r) for r in reasons))
        self.reasons = [str(r) for r in reasons]


def quantity(value) -> Decimal:
    """Strictly parse a Kubernetes quantity string: ASCII digits, an optional fraction, an optional known suffix.

    Exponents, signs, whitespace, other suffixes and non-string values are refused (ValueError).
    """
    if not isinstance(value, str) or not value.isascii():
        raise ValueError('quantity must be an ASCII string')
    match = QUANTITY.fullmatch(value)
    if not match:
        raise ValueError('invalid quantity')
    return Decimal(match[1] + (match[2] or '')) * SCALES[match[3]]


def load_json_bytes(data: bytes, limit: int = MAX_SPEC_BYTES):
    """Parse untrusted JSON: size-capped, UTF-8, no duplicate keys, no NaN or Infinity. Raises Refused."""
    if not isinstance(data, (bytes, bytearray)) or len(data) > limit:
        raise Refused([f'file larger than {limit} bytes'])

    def pairs(items):
        keys = [k for k, _ in items]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate key')
        return dict(items)

    def constant(name):
        raise ValueError('non-finite number')

    try:
        return json.loads(bytes(data).decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, RecursionError) as error:
        raise Refused([f'invalid JSON ({type(error).__name__})']) from None


# ----- deny-listed words -----

def fold(text: str) -> str:
    return unicodedata.normalize('NFKC', text).casefold()


def word_hits(text: str, words) -> int:
    """How many deny-listed words (already folded) occur in the folded text."""
    folded = fold(text)
    return sum(1 for w in words if w and w in folded)


def scrub(text, words) -> str:
    """Text safe to write to refusal files, the journal and logs: withheld if it contains a listed word."""
    text = str(text)[:300]
    hits = word_hits(text, words)
    return f'[withheld: contains {hits} deny-listed word(s)]' if hits else text


# ----- caps and policy -----

@dataclass(frozen=True)
class Caps:
    pods: int
    cpu: Decimal
    memory: Decimal
    gpus: int

    def exceeds(self, other: 'Caps') -> list:
        return [name for name in ('pods', 'cpu', 'memory', 'gpus') if getattr(self, name) > getattr(other, name)]


# Compiled-in ceiling. The manager refuses to start with caps above it, so raising
# a cap needs a reviewed code change rather than an edited argument.
CEILING = Caps(pods=12, cpu=Decimal(64), memory=quantity('256Gi'), gpus=0)
POD_CEILING = Caps(pods=1, cpu=Decimal(16), memory=quantity('128Gi'), gpus=0)
EPHEMERAL_CEILING = quantity('40Gi')


@dataclass(frozen=True)
class Policy:
    """Per-instance rules, fixed at start from the manager's arguments."""
    name: str
    caps: Caps
    deny_words: tuple                 # folded with ``fold``
    data_claim: str | None = None
    data_hostpath: str | None = None
    state_subpath: str = ''           # the manager's own state directory, relative to the shared-volume root

    def pool(self) -> list:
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
    only_nodes: list = field(default_factory=list)
    avoid_nodes: list = field(default_factory=list)
    spread: bool = False
    avoid_pod_labels: list = field(default_factory=list)
    max_generations: int = 1
    backoff_per_index: int = 6
    digest: str = ''


def spec_digest(raw) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (_is_int(value) or isinstance(value, float)) and value == value and abs(value) != float('inf')


def under(path: str, root: str) -> bool:
    """Lexically, is the relative or absolute path equal to or below root?"""
    return path == root or path.startswith(root.rstrip('/') + '/')


def _relative_path(value, name: str, errors: list, policy):
    if not isinstance(value, str) or not value or len(value) > 512 or '\x00' in value or not value.isascii():
        errors.append(f'{name} must be a non-empty ASCII relative path of at most 512 characters')
        return None
    normal = posixpath.normpath(value)
    if value.startswith('/') or normal != value or normal == '.' or normal.split('/')[0] == '..':
        errors.append(f'{name} must be a normalised path inside the shared volume')
        return None
    if policy is not None and policy.state_subpath and under(normal, policy.state_subpath):
        errors.append(f'{name} must not be inside the manager state directory')
        return None
    return normal


def _node_list(value, name: str, errors: list) -> list:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > 256 or not all(isinstance(v, str) and DNS_SUBDOMAIN.fullmatch(v) for v in value):
        errors.append(f'{name} must be a list of at most 256 node names')
        return []
    return list(value)


def _label_map(value, limit: int = 64) -> bool:
    return (isinstance(value, dict) and len(value) <= limit and all(
        isinstance(k, str) and LABEL_KEY.fullmatch(k) and isinstance(v, str) and LABEL_VALUE.fullmatch(v)
        for k, v in value.items()))


def parse_fields(raw, policy: Policy | None) -> tuple:
    """Field-level checks of a spec. With ``policy`` the instance caps and path rules are checked too."""
    errors: list = []
    if not isinstance(raw, dict):
        return None, ['spec must be a JSON object']
    known = {'version', 'run_id', 'template', 'slots', 'per_pod', 'done_marker', 'pause_marker', 'marker_dir',
             'pod_shared_mount', 'placement', 'max_generations', 'backoff_per_index'}
    if set(raw) - known:
        errors.append(f'unknown fields: {sorted(str(k)[:40] for k in set(raw) - known)}')
    if not _is_int(raw.get('version')) or raw.get('version') != SPEC_VERSION:
        errors.append(f'version must be {SPEC_VERSION}')
    run_id = raw.get('run_id')
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        errors.append('run_id must be 3-40 lowercase letters, digits or dashes')
    slots = raw.get('slots')
    max_pods = policy.caps.pods if policy else POOL_SIZE
    if not _is_int(slots) or not 1 <= slots <= max_pods:
        errors.append(f'slots must be an integer from 1 to {max_pods}')
    per_pod = raw.get('per_pod')
    cpu = memory = None
    if not isinstance(per_pod, dict) or set(per_pod) != {'cpu', 'memory', 'gpus'}:
        errors.append('per_pod must have exactly cpu, memory and gpus')
    else:
        try:
            cpu, memory = quantity(per_pod['cpu']), quantity(per_pod['memory'])
        except ValueError as error:
            errors.append(f'per_pod: {error}')
        if not _is_int(per_pod['gpus']) or per_pod['gpus'] != 0:
            errors.append('GPU jobs are not supported')
    if cpu is not None and memory is not None:
        if cpu <= 0 or memory <= 0:
            errors.append('per_pod cpu and memory must be positive')
        over = Caps(pods=1, cpu=cpu, memory=memory, gpus=0).exceeds(POD_CEILING)
        if over:
            errors.append(f'per_pod exceeds the per-pod ceiling in {over}')
        if policy is not None and _is_int(slots):
            over = Caps(pods=slots, cpu=cpu * slots, memory=memory * slots, gpus=0).exceeds(policy.caps)
            if over:
                errors.append(f'slots x per_pod exceeds the instance caps in {over}')
    done = _relative_path(raw.get('done_marker'), 'done_marker', errors, policy)
    markers = _relative_path(raw.get('marker_dir'), 'marker_dir', errors, policy)
    pause = None
    if raw.get('pause_marker') is not None:
        pause = _relative_path(raw.get('pause_marker'), 'pause_marker', errors, policy)
    mount = raw.get('pod_shared_mount')
    if (not isinstance(mount, str) or not mount.isascii() or not mount.startswith('/') or len(mount) > 256
            or posixpath.normpath(mount) != mount or mount.startswith('//') or mount == '/'):
        errors.append('pod_shared_mount must be a normalised absolute path other than /')
    placement = raw.get('placement', {})
    if not isinstance(placement, dict) or set(placement) - {'only_nodes', 'avoid_nodes', 'spread', 'avoid_pod_labels'}:
        errors.append('placement accepts only only_nodes, avoid_nodes, spread and avoid_pod_labels')
        placement = {}
    only = _node_list(placement.get('only_nodes'), 'placement.only_nodes', errors)
    avoid = _node_list(placement.get('avoid_nodes'), 'placement.avoid_nodes', errors)
    spread = placement.get('spread', False)
    if not isinstance(spread, bool):
        errors.append('placement.spread must be true or false')
    protected = placement.get('avoid_pod_labels', [])
    if not isinstance(protected, list) or len(protected) > 8 or not all(_label_map(s, 16) and s for s in protected):
        errors.append('placement.avoid_pod_labels must be a list of at most 8 non-empty label maps')
        protected = []
    generations = raw.get('max_generations', 1)
    if not _is_int(generations) or not GENERATION_BOUNDS[0] <= generations <= GENERATION_BOUNDS[1]:
        errors.append(f'max_generations must be an integer from {GENERATION_BOUNDS[0]} to {GENERATION_BOUNDS[1]}')
    backoff = raw.get('backoff_per_index', 6)
    if not _is_int(backoff) or not BACKOFF_BOUNDS[0] <= backoff <= BACKOFF_BOUNDS[1]:
        errors.append(f'backoff_per_index must be an integer from {BACKOFF_BOUNDS[0]} to {BACKOFF_BOUNDS[1]}')
    paths = [p for p in (done, markers, pause) if p]
    if len(set(paths)) != len(paths):
        errors.append('done_marker, pause_marker and marker_dir must differ')
    template = raw.get('template')
    if not isinstance(template, dict):
        errors.append('template must be a Job manifest object')
    if errors:
        return None, errors
    return RunSpec(run_id=run_id, template=template, slots=slots, cpu=cpu, memory=memory, done_marker=done,
                   marker_dir=markers, pod_shared_mount=mount, pause_marker=pause, only_nodes=only, avoid_nodes=avoid,
                   spread=spread, avoid_pod_labels=protected, max_generations=generations, backoff_per_index=backoff,
                   digest=spec_digest(raw)), []


def parse_spec(raw, policy: Policy) -> tuple:
    """Validate a run spec completely, including trial renders. Returns (spec, []) or (None, reasons).

    Never raises: any unexpected failure is itself a refusal.
    """
    try:
        spec, errors = parse_fields(raw, policy)
        if spec is None:
            return None, errors
        errors = check_template(spec.template)
        if errors:
            return None, errors
        prepare_job(spec, policy, generation=1, name=policy.pool()[0], holder='validation')
        return spec, []
    except Refused as refusal:
        return None, refusal.reasons
    except Exception as error:   # fail closed on anything unexpected, including RecursionError
        return None, [f'validation failed ({type(error).__name__})']


# ----- template shape (before rendering) -----

TEMPLATE_JOB_KEYS = {'apiVersion', 'kind', 'metadata', 'spec'}
TEMPLATE_META_KEYS = {'labels', 'annotations'}
TEMPLATE_SPEC_KEYS = {'activeDeadlineSeconds', 'template'}
TEMPLATE_POD_META_KEYS = {'labels'}
TEMPLATE_POD_KEYS = {'restartPolicy', 'terminationGracePeriodSeconds', 'nodeSelector', 'affinity', 'tolerations',
                     'volumes', 'containers'}
TEMPLATE_CONTAINER_KEYS = {'name', 'image', 'command', 'args', 'env', 'resources', 'volumeMounts'}


def _keys(obj, where: str, allowed: set, required: set, errors: list) -> bool:
    """Allow-list one object level. False if it is not an object or lacks a required field,
    so callers never look deeper into an incomplete object."""
    if not isinstance(obj, dict):
        errors.append(f'{where} must be an object')
        return False
    extra = set(obj) - allowed
    if extra:
        errors.append(f'{where}: fields not allowed: {sorted(str(k)[:40] for k in extra)}')
    missing = required - set(obj)
    if missing:
        errors.append(f'{where}: missing {sorted(missing)}')
    return not missing


def check_template(template) -> list:
    """Allow-list the declared template before it is rendered. The rendered Job is checked again."""
    errors: list = []
    if not _keys(template, 'template', TEMPLATE_JOB_KEYS, TEMPLATE_JOB_KEYS - {'metadata'}, errors):
        return errors
    if 'metadata' in template:
        meta = template['metadata']
        if _keys(meta, 'template metadata', TEMPLATE_META_KEYS, set(), errors):
            for key in ('labels', 'annotations'):
                value = meta.get(key, {})
                if not isinstance(value, dict) or any(k == MANAGED_BY or str(k).startswith(ANNOTATION + '/') for k in value):
                    errors.append(f'template metadata.{key} must be a map without reserved keys')
    spec = template['spec']
    if not _keys(spec, 'template spec', TEMPLATE_SPEC_KEYS, {'activeDeadlineSeconds', 'template'}, errors):
        return errors
    pod_template = spec['template']
    if not _keys(pod_template, 'pod template', {'metadata', 'spec'}, {'spec'}, errors):
        return errors
    if 'metadata' in pod_template:
        pod_meta = pod_template['metadata']
        if _keys(pod_meta, 'pod template metadata', TEMPLATE_POD_META_KEYS, set(), errors):
            labels = pod_meta.get('labels', {})
            if not isinstance(labels, dict) or any(k == MANAGED_BY or str(k).startswith(ANNOTATION + '/') for k in labels):
                errors.append('pod template labels must be a map without reserved keys')
    pod = pod_template['spec']
    if not _keys(pod, 'pod', TEMPLATE_POD_KEYS, {'restartPolicy', 'containers'}, errors):
        return errors
    containers = pod['containers']
    if not isinstance(containers, list) or len(containers) != 1:
        return errors + ['pod must have exactly one container']
    container = containers[0]
    if not _keys(container, 'container', TEMPLATE_CONTAINER_KEYS, {'name', 'image', 'command', 'resources'}, errors):
        return errors
    env = container.get('env', [])
    if not isinstance(env, list):
        errors.append('container env must be a list')
    else:
        for index, entry in enumerate(env):
            if not isinstance(entry, dict) or set(entry) != {'name', 'value'}:
                errors.append(f'container env {index}: only literal name/value pairs are allowed')
            elif entry['name'] in RESERVED_ENV:
                errors.append(f'container env {index}: {entry["name"]} is set by the manager')
    for key in ('command', 'args'):
        if key in container and (not isinstance(container[key], list) or not all(isinstance(v, str) for v in container[key])):
            errors.append(f'container {key} must be a list of strings')
    if isinstance(container.get('command'), list) and not container['command']:
        errors.append('container command must be a non-empty list of strings')
    if 'volumes' in pod and not isinstance(pod['volumes'], list):
        errors.append('pod volumes must be a list')
    if 'affinity' in pod and not isinstance(pod['affinity'], dict):
        errors.append('pod affinity must be an object')
    return errors


# ----- rendering -----

# The pod wrapper. Markers and logs are best-effort diagnostics: nothing in the manager depends on
# them, and a storage problem never stops the workload from starting. Output is teed to the
# container log and to 4 MiB parts on the shared volume; only the first two and the last two parts
# are kept (about 16 MiB, middle truncated). TERM and INT are forwarded to the whole process group.
WRAPPER = r"""set -u
d="$JOB_MARKER_DIR/g$JOB_GENERATION/i${JOB_COMPLETION_INDEX:-0}"
p="$d/$JOB_POD"
cf="/tmp/.job-wrap-code.$$"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
mkdir -p "$p.log" 2>/dev/null && logging=1 || logging=0
{ printf '{"event":"start","node":"%s","pod":"%s","time":"%s"}\n' "$JOB_NODE" "$JOB_POD" "$(now)" > "$p.start.tmp" && mv -f "$p.start.tmp" "$p.start.json"; } 2>/dev/null || true
prune() {
  set -- "$p.log"/part-*
  [ -e "$1" ] || return 0
  n=$#; i=0
  for f do i=$((i + 1)); if [ "$i" -gt 2 ] && [ "$i" -le $((n - 2)) ]; then rm -f "$f"; fi; done
}
signal=""
trap 'signal=TERM; trap "" TERM INT; kill -TERM 0 2>/dev/null' TERM
trap 'signal=INT; trap "" TERM INT; kill -INT 0 2>/dev/null' INT
if [ "$logging" = 1 ]; then
  { "$@"; echo $? > "$cf"; } 2>&1 | tee -p /dev/stderr | { split -b 4194304 -d -a 5 - "$p.log/part-" 2>/dev/null; cat > /dev/null; } &
else
  { "$@"; echo $? > "$cf"; } &
fi
work=$!
if [ "$logging" = 1 ]; then ( while :; do sleep 30; prune 2>/dev/null; done ) & pruner=$!; else pruner=""; fi
wait "$work"
while kill -0 "$work" 2>/dev/null; do wait "$work"; done
[ -n "$pruner" ] && kill "$pruner" 2>/dev/null
[ "$logging" = 1 ] && prune 2>/dev/null
code=$(cat "$cf" 2>/dev/null) || code=""
case "$code" in ''|*[!0-9]*) if [ -n "$signal" ]; then code=143; else code=70; fi ;; esac
{ printf '{"event":"exit","code":%s,"signal":"%s","time":"%s"}\n' "$code" "$signal" "$(now)" > "$p.exit.tmp" && mv -f "$p.exit.tmp" "$p.exit.json"; } 2>/dev/null || true
exit "$code"
"""


def _node_terms(affinity: dict, expressions: list) -> None:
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


def render_job(spec: RunSpec, policy: Policy, *, generation: int, name: str, holder: str) -> dict:
    """One generation of a run as one Indexed Job. ``check_template`` must pass first."""
    job = copy.deepcopy(spec.template)
    meta = job.setdefault('metadata', {})
    meta['name'] = name
    meta['labels'] = {**meta.get('labels', {}), MANAGED_BY: policy.name, RUN_LABEL: spec.run_id}
    meta['annotations'] = {**meta.get('annotations', {}), f'{ANNOTATION}/run': spec.run_id,
                           GENERATION_ANNOTATION: str(generation), DIGEST_ANNOTATION: spec.digest,
                           f'{ANNOTATION}/holder': holder}
    job_spec = job['spec']
    job_spec.update(completionMode='Indexed', completions=spec.slots, parallelism=spec.slots,
                    backoffLimitPerIndex=spec.backoff_per_index, maxFailedIndexes=0,
                    podFailurePolicy=copy.deepcopy(POD_FAILURE_POLICY), ttlSecondsAfterFinished=JOB_TTL_SECONDS)
    pod_template = job_spec['template']
    pod_meta = pod_template.setdefault('metadata', {})
    pod_meta['labels'] = {**pod_meta.get('labels', {}), MANAGED_BY: policy.name, RUN_LABEL: spec.run_id}
    pod = pod_template['spec']
    pod['automountServiceAccountToken'] = False
    container = pod['containers'][0]
    original = list(container.get('command', [])) + list(container.get('args', []))
    container['command'] = ['/bin/sh', '-c', WRAPPER, 'job-wrap', *original]
    container.pop('args', None)
    container['env'] = list(container.get('env', [])) + [{'name': n, 'value': v} for n, v in DEVICE_ENV] + [
        {'name': 'JOB_RUN', 'value': spec.run_id},
        {'name': 'JOB_GENERATION', 'value': str(generation)},
        {'name': 'JOB_MARKER_DIR', 'value': posixpath.join(spec.pod_shared_mount, spec.marker_dir)},
    ] + [{'name': n, 'valueFrom': {'fieldRef': {'fieldPath': f}}} for n, f in FIELD_ENV.items()]
    affinity = pod.get('affinity', {})
    expressions = []
    if spec.only_nodes:
        expressions.append({'key': 'kubernetes.io/hostname', 'operator': 'In', 'values': sorted(set(spec.only_nodes))})
    if spec.avoid_nodes:
        expressions.append({'key': 'kubernetes.io/hostname', 'operator': 'NotIn', 'values': sorted(set(spec.avoid_nodes))})
    _node_terms(affinity, expressions)
    anti = []
    if spec.spread:
        anti.append({'labelSelector': {'matchLabels': {RUN_LABEL: spec.run_id}}, 'topologyKey': 'kubernetes.io/hostname'})
    for selector in spec.avoid_pod_labels:
        anti.append({'labelSelector': {'matchLabels': dict(selector)}, 'topologyKey': 'kubernetes.io/hostname'})
    if anti:
        affinity.setdefault('podAntiAffinity', {}).setdefault('requiredDuringSchedulingIgnoredDuringExecution', []).extend(anti)
    if affinity:
        pod['affinity'] = affinity
    else:
        pod.pop('affinity', None)
    return job


def prepare_job(spec: RunSpec, policy: Policy, *, generation: int, name: str, holder: str) -> bytes:
    """Shape-check, render, serialise once, and validate the parsed bytes. Returns the exact bytes to send."""
    errors = check_template(spec.template)
    if errors:
        raise Refused(errors)
    if not _is_int(generation) or not 1 <= generation <= GENERATION_BOUNDS[1] + 1000:
        raise Refused(['generation out of range'])
    try:
        job = render_job(spec, policy, generation=generation, name=name, holder=holder)
        data = json.dumps(job, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, RecursionError) as error:
        raise Refused([f'template could not be rendered ({type(error).__name__})']) from None
    if len(data) > MAX_JOB_BYTES:
        raise Refused([f'rendered Job larger than {MAX_JOB_BYTES} bytes'])
    sent = json.loads(data)
    errors = validate_job(sent, spec, policy, name=name, generation=generation)
    hits = word_hits(data.decode('utf-8'), policy.deny_words)
    if hits:
        errors.append(f'{hits} deny-listed word(s) appear in the rendered Job')
    if errors:
        raise Refused(errors)
    return data


# ----- the allow-list validator of the rendered Job -----

def _bounded_int(value, bounds, where: str, errors: list) -> None:
    if not _is_int(value) or not bounds[0] <= value <= bounds[1]:
        errors.append(f'{where} must be an integer from {bounds[0]} to {bounds[1]}')


def _string_list(value, where: str, errors: list, *, non_empty=False, limit=4096) -> None:
    if (not isinstance(value, list) or len(value) > limit or not all(isinstance(v, str) for v in value)
            or (non_empty and not value)):
        errors.append(f'{where} must be a{" non-empty" if non_empty else ""} list of strings')


def _abs_path(value) -> bool:
    return (isinstance(value, str) and value.isascii() and value.startswith('/') and not value.startswith('//')
            and posixpath.normpath(value) == value and '\x00' not in value)


def _match_expressions(value, where: str, errors: list) -> None:
    if not isinstance(value, list) or len(value) > 32:
        errors.append(f'{where} must be a list')
        return
    for index, expression in enumerate(value):
        if _keys(expression, f'{where} {index}', {'key', 'operator', 'values'}, {'key', 'operator'}, errors):
            if not isinstance(expression['key'], str) or not LABEL_KEY.fullmatch(expression['key']):
                errors.append(f'{where} {index}: invalid key')
            if expression['operator'] not in SELECTOR_OPERATORS:
                errors.append(f'{where} {index}: invalid operator')
            if 'values' in expression:
                _string_list(expression['values'], f'{where} {index} values', errors, limit=512)


def _pod_term(term, where: str, errors: list) -> None:
    if _keys(term, where, {'labelSelector', 'topologyKey'}, {'labelSelector', 'topologyKey'}, errors):
        if term['topologyKey'] != 'kubernetes.io/hostname':
            errors.append(f'{where}: topologyKey must be kubernetes.io/hostname')
        selector = term['labelSelector']
        if _keys(selector, f'{where} labelSelector', {'matchLabels', 'matchExpressions'}, set(), errors):
            if 'matchLabels' in selector and not _label_map(selector['matchLabels'], 16):
                errors.append(f'{where}: matchLabels must be a label map')
            if 'matchExpressions' in selector:
                _match_expressions(selector['matchExpressions'], f'{where} matchExpressions', errors)


def _affinity(affinity, errors: list) -> None:
    if not _keys(affinity, 'pod affinity', {'nodeAffinity', 'podAffinity', 'podAntiAffinity'}, set(), errors):
        return
    if 'nodeAffinity' in affinity:
        node = affinity['nodeAffinity']
        keys = {'requiredDuringSchedulingIgnoredDuringExecution', 'preferredDuringSchedulingIgnoredDuringExecution'}
        if _keys(node, 'nodeAffinity', keys, set(), errors):
            if 'requiredDuringSchedulingIgnoredDuringExecution' in node:
                required = node['requiredDuringSchedulingIgnoredDuringExecution']
                if _keys(required, 'nodeAffinity required', {'nodeSelectorTerms'}, {'nodeSelectorTerms'}, errors):
                    terms = required['nodeSelectorTerms']
                    if not isinstance(terms, list) or not 1 <= len(terms) <= 8:
                        errors.append('nodeSelectorTerms must be a list of 1 to 8 terms')
                    else:
                        for index, term in enumerate(terms):
                            if _keys(term, f'nodeSelectorTerm {index}', {'matchExpressions'}, {'matchExpressions'}, errors):
                                _match_expressions(term['matchExpressions'], f'nodeSelectorTerm {index}', errors)
            if 'preferredDuringSchedulingIgnoredDuringExecution' in node:
                preferred = node['preferredDuringSchedulingIgnoredDuringExecution']
                for index, entry in enumerate(preferred if isinstance(preferred, list) else [None]):
                    if _keys(entry, f'nodeAffinity preferred {index}', {'weight', 'preference'}, {'weight', 'preference'}, errors):
                        _bounded_int(entry['weight'], (1, 100), f'nodeAffinity preferred {index} weight', errors)
                        if _keys(entry['preference'], f'nodeAffinity preferred {index} preference', {'matchExpressions'},
                                 {'matchExpressions'}, errors):
                            _match_expressions(entry['preference']['matchExpressions'],
                                               f'nodeAffinity preferred {index}', errors)
    for kind in ('podAffinity', 'podAntiAffinity'):
        if kind not in affinity:
            continue
        block = affinity[kind]
        keys = {'requiredDuringSchedulingIgnoredDuringExecution', 'preferredDuringSchedulingIgnoredDuringExecution'}
        if not _keys(block, kind, keys, set(), errors):
            continue
        required = block.get('requiredDuringSchedulingIgnoredDuringExecution', [])
        for index, term in enumerate(required if isinstance(required, list) else [None]):
            _pod_term(term, f'{kind} required {index}', errors)
        preferred = block.get('preferredDuringSchedulingIgnoredDuringExecution', [])
        for index, entry in enumerate(preferred if isinstance(preferred, list) else [None]):
            if _keys(entry, f'{kind} preferred {index}', {'weight', 'podAffinityTerm'}, {'weight', 'podAffinityTerm'}, errors):
                _bounded_int(entry['weight'], (1, 100), f'{kind} preferred {index} weight', errors)
                _pod_term(entry['podAffinityTerm'], f'{kind} preferred {index}', errors)


def _volume(volume, index: int, policy: Policy, errors: list):
    where = f'volume {index}'
    if not isinstance(volume, dict) or not isinstance(volume.get('name'), str) or not DNS_LABEL.fullmatch(volume['name']):
        errors.append(f'{where} must be an object with a valid name')
        return None
    sources = set(volume) - {'name'}
    if sources == {'emptyDir'}:
        empty = volume['emptyDir']
        if _keys(empty, f'{where} emptyDir', {'medium', 'sizeLimit'}, set(), errors):
            if empty.get('medium', '') not in ('', 'Memory'):
                errors.append(f'{where}: emptyDir medium must be empty or Memory')
            if 'sizeLimit' in empty:
                try:
                    if quantity(empty['sizeLimit']) > POD_CEILING.memory:
                        errors.append(f'{where}: emptyDir sizeLimit above the per-pod memory ceiling')
                except ValueError as error:
                    errors.append(f'{where}: sizeLimit: {error}')
    elif sources == {'persistentVolumeClaim'}:
        claim = volume['persistentVolumeClaim']
        if _keys(claim, f'{where} claim', {'claimName', 'readOnly'}, {'claimName'}, errors):
            if policy.data_claim is None or claim['claimName'] != policy.data_claim:
                errors.append(f'{where}: claim is not the shared volume')
            if 'readOnly' in claim and not isinstance(claim['readOnly'], bool):
                errors.append(f'{where}: readOnly must be a boolean')
    elif sources == {'hostPath'}:
        host = volume['hostPath']
        if _keys(host, f'{where} hostPath', {'path', 'type'}, {'path'}, errors):
            if policy.data_hostpath is None or host['path'] != policy.data_hostpath:
                errors.append(f'{where}: host path must be exactly the shared volume root')
            if host.get('type', 'Directory') != 'Directory':
                errors.append(f'{where}: host path type must be Directory')
    else:
        errors.append(f'{where}: only emptyDir, the shared claim or the shared host path are allowed')
    return volume['name']


def _container(container, spec: RunSpec, volumes: dict, policy: Policy, errors: list) -> None:
    if not _keys(container, 'container', {'name', 'image', 'command', 'env', 'resources', 'volumeMounts'},
                 {'name', 'image', 'command', 'env', 'resources'}, errors):
        return
    if not isinstance(container['name'], str) or not DNS_LABEL.fullmatch(container['name']):
        errors.append('container name must be a DNS label')
    if not isinstance(container['image'], str) or not PINNED_IMAGE.fullmatch(container['image']):
        errors.append('container image must be pinned by sha256 digest')
    _string_list(container['command'], 'container command', errors, non_empty=True)
    names = set()
    field_entries = [{'name': n, 'valueFrom': {'fieldRef': {'fieldPath': f}}} for n, f in FIELD_ENV.items()]
    env = container['env']
    for index, entry in enumerate(env if isinstance(env, list) else [None]):
        if entry in field_entries:
            env_name = entry['name']
        elif (isinstance(entry, dict) and set(entry) == {'name', 'value'} and isinstance(entry['name'], str)
              and ENV_NAME.fullmatch(entry['name']) and isinstance(entry['value'], str) and len(entry['value']) <= 65536):
            env_name = entry['name']
        else:
            errors.append(f'container env {index}: only literal name/value pairs are allowed')
            continue
        if env_name in names:
            errors.append(f'container env {index}: duplicate name')
        names.add(env_name)
    if not (set(RESERVED_ENV) - {'JOB_COMPLETION_INDEX'}) <= names or 'JOB_COMPLETION_INDEX' in names:
        errors.append('container env must carry the manager variables')
    for env_name, value in DEVICE_ENV:
        if isinstance(env, list) and {'name': env_name, 'value': value} not in env:
            errors.append(f'container env must set {env_name} to hide devices')
    resources = container['resources']
    if _keys(resources, 'container resources', {'requests', 'limits'}, {'requests', 'limits'}, errors):
        requests, limits = resources['requests'], resources['limits']
        allowed = {'cpu', 'memory', 'ephemeral-storage'}
        ok = _keys(requests, 'resources.requests', allowed, {'cpu', 'memory'}, errors)
        ok = _keys(limits, 'resources.limits', allowed, {'cpu', 'memory'}, errors) and ok
        if ok:
            if set(requests) != set(limits):
                errors.append('resources requests and limits must name the same resources')
            try:
                for key in sorted(set(requests) & set(limits) & allowed):
                    if quantity(requests[key]) != quantity(limits[key]):
                        errors.append(f'resources {key}: requests must equal limits')
                if 'cpu' in requests and quantity(requests['cpu']) != spec.cpu:
                    errors.append('resources cpu must equal per_pod cpu')
                if 'memory' in requests and quantity(requests['memory']) != spec.memory:
                    errors.append('resources memory must equal per_pod memory')
                if 'ephemeral-storage' in limits and quantity(limits['ephemeral-storage']) > EPHEMERAL_CEILING:
                    errors.append('resources ephemeral-storage above the ceiling')
            except ValueError as error:
                errors.append(f'resources: {error}')
    mounts = container.get('volumeMounts', [])
    paths, shared = set(), []
    for index, mount in enumerate(mounts if isinstance(mounts, list) else [None]):
        where = f'volumeMount {index}'
        if not _keys(mount, where, {'name', 'mountPath', 'readOnly'}, {'name', 'mountPath'}, errors):
            continue
        if mount['name'] not in volumes:
            errors.append(f'{where}: unknown volume')
        if not _abs_path(mount['mountPath']):
            errors.append(f'{where}: mountPath must be a normalised absolute path')
        elif mount['mountPath'] in paths:
            errors.append(f'{where}: duplicate mountPath')
        else:
            paths.add(mount['mountPath'])
        if 'readOnly' in mount and not isinstance(mount['readOnly'], bool):
            errors.append(f'{where}: readOnly must be a boolean')
        if mount['mountPath'] == spec.pod_shared_mount:
            shared.append(mount)
    if len(shared) != 1:
        errors.append('pod_shared_mount must be exactly one container mount')
    else:
        volume = volumes.get(shared[0].get('name')) or {}
        claim = volume.get('persistentVolumeClaim') if isinstance(volume.get('persistentVolumeClaim'), dict) else {}
        host = volume.get('hostPath') if isinstance(volume.get('hostPath'), dict) else {}
        is_root = ((policy.data_claim is not None and claim.get('claimName') == policy.data_claim)
                   or (policy.data_hostpath is not None and host.get('path') == policy.data_hostpath))
        if not is_root or shared[0].get('readOnly') or claim.get('readOnly'):
            errors.append('pod_shared_mount must be a writable mount of the whole shared volume')


def validate_job(job, spec: RunSpec, policy: Policy, *, name: str, generation: int) -> list:
    """Allow-list validation of the exact Job object to be created. Returns refusal reasons."""
    errors: list = []
    if not _keys(job, 'job', TEMPLATE_JOB_KEYS, TEMPLATE_JOB_KEYS, errors):
        return errors
    if job['apiVersion'] != 'batch/v1' or job['kind'] != 'Job':
        errors.append('job must be a batch/v1 Job')
    meta = job['metadata']
    if _keys(meta, 'metadata', {'name', 'labels', 'annotations'}, {'name', 'labels', 'annotations'}, errors):
        if meta['name'] != name or name not in policy.pool():
            errors.append('metadata.name must be the assigned pool name')
        if not _label_map(meta['labels']):
            errors.append('metadata.labels must be valid labels')
        elif meta['labels'].get(MANAGED_BY) != policy.name or meta['labels'].get(RUN_LABEL) != spec.run_id:
            errors.append('metadata.labels must carry the manager and run labels')
        notes = meta['annotations']
        expected = {f'{ANNOTATION}/run': spec.run_id, GENERATION_ANNOTATION: str(generation),
                    DIGEST_ANNOTATION: spec.digest}
        if (not isinstance(notes, dict) or len(notes) > 64 or not all(
                isinstance(k, str) and LABEL_KEY.fullmatch(k) and isinstance(v, str) and len(v) <= 1024
                for k, v in notes.items())):
            errors.append('metadata.annotations must be a map of short strings')
        elif any(notes.get(k) != v for k, v in expected.items()):
            errors.append('metadata.annotations must carry the run, generation and spec digest')
    job_spec = job['spec']
    required = {'completionMode', 'completions', 'parallelism', 'backoffLimitPerIndex', 'maxFailedIndexes',
                'activeDeadlineSeconds', 'ttlSecondsAfterFinished', 'podFailurePolicy', 'template'}
    if not _keys(job_spec, 'spec', required, required, errors):
        return errors
    if job_spec['completionMode'] != 'Indexed':
        errors.append('spec.completionMode must be Indexed')
    for key, value in (('completions', spec.slots), ('parallelism', spec.slots),
                       ('backoffLimitPerIndex', spec.backoff_per_index), ('maxFailedIndexes', 0),
                       ('ttlSecondsAfterFinished', JOB_TTL_SECONDS)):
        if not _is_int(job_spec[key]) or job_spec[key] != value:
            errors.append(f'spec.{key} must be {value}')
    _bounded_int(job_spec['activeDeadlineSeconds'], DEADLINE_BOUNDS, 'spec.activeDeadlineSeconds', errors)
    if job_spec['podFailurePolicy'] != POD_FAILURE_POLICY:
        errors.append('spec.podFailurePolicy must be the manager policy')
    template = job_spec.get('template')
    if not _keys(template, 'spec.template', {'metadata', 'spec'}, {'metadata', 'spec'}, errors):
        return errors
    pod_meta = template['metadata']
    if _keys(pod_meta, 'pod metadata', {'labels'}, {'labels'}, errors):
        labels = pod_meta['labels']
        if not _label_map(labels) or labels.get(MANAGED_BY) != policy.name or labels.get(RUN_LABEL) != spec.run_id:
            errors.append('pod labels must be valid and carry the manager and run labels')
    pod = template['spec']
    allowed = TEMPLATE_POD_KEYS | {'automountServiceAccountToken'}
    if not _keys(pod, 'pod', allowed, {'restartPolicy', 'automountServiceAccountToken', 'containers'}, errors):
        return errors
    if pod['restartPolicy'] != 'Never':
        errors.append('pod restartPolicy must be Never')
    if pod['automountServiceAccountToken'] is not False:
        errors.append('pod must not mount a service account token')
    if 'terminationGracePeriodSeconds' in pod:
        _bounded_int(pod['terminationGracePeriodSeconds'], GRACE_BOUNDS, 'pod terminationGracePeriodSeconds', errors)
    if 'nodeSelector' in pod and not _label_map(pod['nodeSelector'], 16):
        errors.append('pod nodeSelector must be a label map')
    if 'affinity' in pod:
        _affinity(pod['affinity'], errors)
    if 'tolerations' in pod:
        tolerations = pod['tolerations']
        if not isinstance(tolerations, list) or not all(t in ALLOWED_TOLERATIONS for t in tolerations):
            errors.append('pod tolerations must be from the allowed list')
    volumes = {}
    raw_volumes = pod.get('volumes', [])
    for index, volume in enumerate(raw_volumes if isinstance(raw_volumes, list) else [None]):
        volume_name = _volume(volume, index, policy, errors)
        if volume_name is not None:
            if volume_name in volumes:
                errors.append(f'volume {index}: duplicate name')
            volumes[volume_name] = volume
    containers = pod['containers']
    if not isinstance(containers, list) or len(containers) != 1:
        return errors + ['pod must have exactly one container']
    _container(containers[0], spec, volumes, policy, errors)
    return errors
