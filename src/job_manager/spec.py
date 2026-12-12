"""Run specs, instance caps and the Job validator.

Everything here is pure: no API calls, no clock, no files. Validation is an
allow-list at every level of the Job: any field not named here is refused.
Templates are shape-checked before rendering, and the rendered Job is validated
again on the exact bytes that are sent (``prepare_job``), so nothing changes
between the check and the create. Quantities are exact: CPU in milli-cores and
memory in bytes, as integers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import posixpath
import re
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction

POOL_SIZE = 32
SPEC_VERSION = 2
MAX_SPEC_BYTES = 256 * 1024
MAX_JOB_BYTES = 256 * 1024
ANNOTATION = 'job-manager'          # annotation and label key prefix
MANAGED_BY = 'app.kubernetes.io/managed-by'
RUN_LABEL = f'{ANNOTATION}/run'
RUN_ANNOTATION = f'{ANNOTATION}/run'
GENERATION_ANNOTATION = f'{ANNOTATION}/generation'
DIGEST_ANNOTATION = f'{ANNOTATION}/spec'
DEVICE_ENV = (('NVIDIA_VISIBLE_DEVICES', 'void'), ('CUDA_VISIBLE_DEVICES', ''))
RESERVED_ENV = ('JOB_RUN', 'JOB_GENERATION', 'JOB_COMPLETION_INDEX') + tuple(n for n, _ in DEVICE_ENV)
HOSTNAME_KEY = 'kubernetes.io/hostname'
DEADLINE_BOUNDS = (600, 7 * 86400)
# A backstop only: the manager deletes finished Jobs itself. A short TTL would let a Failed Job
# vanish while the manager is down, and the run would then look vanished instead of failed.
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
QUANTITY = re.compile(r'(0|[1-9][0-9]{0,15})(?:\.([0-9]{1,9}))?(m|k|M|G|T|Ki|Mi|Gi|Ti)?')
SCALES = {None: Fraction(1), 'm': Fraction(1, 1000), 'k': Fraction(10 ** 3), 'M': Fraction(10 ** 6),
          'G': Fraction(10 ** 9), 'T': Fraction(10 ** 12), 'Ki': Fraction(2 ** 10), 'Mi': Fraction(2 ** 20),
          'Gi': Fraction(2 ** 30), 'Ti': Fraction(2 ** 40)}
SELECTOR_OPERATORS = ('In', 'NotIn', 'Exists', 'DoesNotExist')


class Refused(Exception):
    """A spec or rendered Job failed validation."""

    def __init__(self, reasons):
        super().__init__('; '.join(str(r) for r in reasons))
        self.reasons = [str(r) for r in reasons]


# ----- quantities: exact rationals, then exact integers -----

def quantity(value) -> Fraction:
    """Strictly parse a Kubernetes quantity: ASCII digits, an optional fraction, an optional known suffix.

    Exponents, signs, whitespace, other suffixes and non-string values are refused (ValueError).
    The result is exact (a Fraction), never rounded.
    """
    if not isinstance(value, str) or not value.isascii():
        raise ValueError('quantity must be an ASCII string')
    match = QUANTITY.fullmatch(value)
    if not match:
        raise ValueError('invalid quantity')
    whole, fraction, suffix = match[1], match[2] or '', match[3]
    number = Fraction(int(whole + fraction), 10 ** len(fraction))
    return number * SCALES[suffix]


def milli_cpu(value) -> int:
    """A CPU quantity as whole milli-cores; anything finer than 1m is refused."""
    milli = quantity(value) * 1000
    if milli.denominator != 1:
        raise ValueError('cpu finer than 1m')
    return int(milli)


def byte_count(value) -> int:
    """A memory or storage quantity as whole bytes; fractions of a byte are refused."""
    number = quantity(value)
    if number.denominator != 1:
        raise ValueError('not a whole number of bytes')
    return int(number)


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


def canonical(raw) -> bytes:
    """The one serialisation of a run spec: its digest and its stored file are of these bytes."""
    return json.dumps(raw, sort_keys=True, separators=(',', ':')).encode('ascii')


def spec_digest(raw) -> str:
    return hashlib.sha256(canonical(raw)).hexdigest()


# ----- deny-listed words -----

def fold(text: str) -> str:
    return unicodedata.normalize('NFKC', text).casefold()


def word_hits(text: str, words) -> int:
    """How many deny-listed words (already folded) occur in the folded text."""
    folded = fold(text)
    return sum(1 for w in words if w and w in folded)


def scrub(text, words) -> str:
    """Text safe to write to refusal records, the log and the status file."""
    text = str(text)[:300]
    hits = word_hits(text, words)
    return f'[withheld: contains {hits} deny-listed word(s)]' if hits else text


# ----- caps and policy -----

@dataclass(frozen=True)
class Caps:
    pods: int
    mcpu: int
    memory: int     # bytes
    gpus: int = 0

    def plus(self, other: 'Caps') -> 'Caps':
        return Caps(self.pods + other.pods, self.mcpu + other.mcpu, self.memory + other.memory, self.gpus + other.gpus)

    def exceeds(self, other: 'Caps') -> list:
        return [name for name in ('pods', 'mcpu', 'memory', 'gpus') if getattr(self, name) > getattr(other, name)]


NONE = Caps(0, 0, 0, 0)
# Compiled-in ceilings. The manager refuses to start with caps above CEILING, so raising
# a cap needs a reviewed code change rather than an edited argument.
CEILING = Caps(pods=12, mcpu=64_000, memory=256 * 2 ** 30, gpus=0)
POD_CEILING = Caps(pods=1, mcpu=16_000, memory=128 * 2 ** 30, gpus=0)
EPHEMERAL_CEILING = 40 * 2 ** 30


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
    mcpu: int
    memory: int
    done_marker: str
    pause_marker: str | None = None
    only_nodes: list = field(default_factory=list)
    avoid_nodes: list = field(default_factory=list)
    spread: bool = False
    avoid_pod_labels: list = field(default_factory=list)
    max_generations: int = 1
    backoff_per_index: int = 6
    digest: str = ''

    def size(self) -> Caps:
        return Caps(self.slots, self.slots * self.mcpu, self.slots * self.memory, 0)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def under(path: str, root: str) -> bool:
    """Lexically, is the path equal to or below root?"""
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


def _node_name(value) -> bool:
    return isinstance(value, str) and bool(DNS_SUBDOMAIN.fullmatch(value)) and bool(LABEL_VALUE.fullmatch(value))


def _node_list(value, name: str, errors: list) -> list:
    if value is None:
        return []
    if not isinstance(value, list) or not 1 <= len(value) <= 256 or not all(_node_name(v) for v in value):
        errors.append(f'{name} must be a list of 1 to 256 node names')
        return []
    return list(value)


def _label_map(value, limit: int = 64) -> bool:
    return (isinstance(value, dict) and len(value) <= limit and all(
        isinstance(k, str) and LABEL_KEY.fullmatch(k) and isinstance(v, str) and LABEL_VALUE.fullmatch(v)
        for k, v in value.items()))


SPEC_KEYS = {'version', 'run_id', 'template', 'slots', 'per_pod', 'done_marker', 'pause_marker', 'placement',
             'max_generations', 'backoff_per_index'}


def parse_fields(raw, policy: Policy | None, *, check_caps: bool = True) -> tuple:
    """Field-level checks of a spec. With ``check_caps`` the run must also fit the instance caps."""
    errors: list = []
    if not isinstance(raw, dict):
        return None, ['spec must be a JSON object']
    if set(raw) - SPEC_KEYS:
        errors.append(f'unknown fields: {sorted(str(k)[:40] for k in set(raw) - SPEC_KEYS)}')
    if not _is_int(raw.get('version')) or raw.get('version') != SPEC_VERSION:
        errors.append(f'version must be {SPEC_VERSION}')
    run_id = raw.get('run_id')
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        errors.append('run_id must be 3-40 lowercase letters, digits or dashes')
    slots = raw.get('slots')
    if not _is_int(slots) or not 1 <= slots <= CEILING.pods:
        errors.append(f'slots must be an integer from 1 to {CEILING.pods}')
    per_pod = raw.get('per_pod')
    mcpu = memory = None
    if not isinstance(per_pod, dict) or set(per_pod) != {'cpu', 'memory', 'gpus'}:
        errors.append('per_pod must have exactly cpu, memory and gpus')
    else:
        try:
            mcpu, memory = milli_cpu(per_pod['cpu']), byte_count(per_pod['memory'])
        except ValueError as error:
            errors.append(f'per_pod: {error}')
        if not _is_int(per_pod['gpus']) or per_pod['gpus'] != 0:
            errors.append('GPU jobs are not supported')
    if mcpu is not None and memory is not None:
        if mcpu <= 0 or memory <= 0:
            errors.append('per_pod cpu and memory must be positive')
        over = Caps(1, mcpu, memory).exceeds(POD_CEILING)
        if over:
            errors.append(f'per_pod exceeds the per-pod ceiling in {over}')
        if check_caps and policy is not None and _is_int(slots):
            over = Caps(slots, mcpu * slots, memory * slots).exceeds(policy.caps)
            if over:
                errors.append(f'slots x per_pod exceeds the instance caps in {over}')
    done = _relative_path(raw.get('done_marker'), 'done_marker', errors, policy)
    pause = None
    if raw.get('pause_marker') is not None:
        pause = _relative_path(raw.get('pause_marker'), 'pause_marker', errors, policy)
        if done is not None and pause == done:
            errors.append('done_marker and pause_marker must differ')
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
    template = raw.get('template')
    if not isinstance(template, dict):
        errors.append('template must be a Job manifest object')
    if errors:
        return None, errors
    return RunSpec(run_id=run_id, template=template, slots=slots, mcpu=mcpu, memory=memory, done_marker=done,
                   pause_marker=pause, only_nodes=only, avoid_nodes=avoid, spread=spread, avoid_pod_labels=protected,
                   max_generations=generations, backoff_per_index=backoff, digest=spec_digest(raw)), []


def parse_spec(raw, policy: Policy, *, check_caps: bool = True) -> tuple:
    """Validate a run spec completely, including a trial render. Returns (spec, []) or (None, reasons).

    Never raises: any unexpected failure is itself a refusal, marked as the fallback.
    """
    try:
        spec, errors = parse_fields(raw, policy, check_caps=check_caps)
        if spec is None:
            return None, errors
        errors = check_template(spec.template)
        if errors:
            return None, errors
        prepare_job(spec, policy, generation=1, name=policy.pool()[0])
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
CONTAINER_KEYS = {'name', 'image', 'command', 'args', 'env', 'resources', 'volumeMounts'}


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


def _reserved_key(key) -> bool:
    return key == MANAGED_BY or str(key).startswith(ANNOTATION + '/')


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
                if not isinstance(value, dict) or any(_reserved_key(k) for k in value):
                    errors.append(f'template metadata.{key} must be a map without reserved keys')
    spec = template['spec']
    if not _keys(spec, 'template spec', TEMPLATE_SPEC_KEYS, TEMPLATE_SPEC_KEYS, errors):
        return errors
    pod_template = spec['template']
    if not _keys(pod_template, 'pod template', {'metadata', 'spec'}, {'spec'}, errors):
        return errors
    if 'metadata' in pod_template:
        pod_meta = pod_template['metadata']
        if _keys(pod_meta, 'pod template metadata', TEMPLATE_POD_META_KEYS, set(), errors):
            labels = pod_meta.get('labels', {})
            if not isinstance(labels, dict) or any(_reserved_key(k) for k in labels):
                errors.append('pod template labels must be a map without reserved keys')
    pod = pod_template['spec']
    if not _keys(pod, 'pod', TEMPLATE_POD_KEYS, {'restartPolicy', 'containers'}, errors):
        return errors
    containers = pod['containers']
    if not isinstance(containers, list) or len(containers) != 1:
        return errors + ['pod must have exactly one container']
    container = containers[0]
    if not _keys(container, 'container', CONTAINER_KEYS, {'name', 'image', 'command', 'resources'}, errors):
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

def _manager_env(spec: RunSpec, generation: int) -> list:
    return [{'name': n, 'value': v} for n, v in DEVICE_ENV] + [
        {'name': 'JOB_RUN', 'value': spec.run_id}, {'name': 'JOB_GENERATION', 'value': str(generation)}]


def _node_expressions(spec: RunSpec) -> list:
    expressions = []
    if spec.only_nodes:
        expressions.append({'key': HOSTNAME_KEY, 'operator': 'In', 'values': sorted(set(spec.only_nodes))})
    if spec.avoid_nodes:
        expressions.append({'key': HOSTNAME_KEY, 'operator': 'NotIn', 'values': sorted(set(spec.avoid_nodes))})
    return expressions


def _anti_terms(spec: RunSpec) -> list:
    terms = []
    if spec.spread:
        terms.append({'labelSelector': {'matchLabels': {RUN_LABEL: spec.run_id}}, 'topologyKey': HOSTNAME_KEY})
    for selector in spec.avoid_pod_labels:
        terms.append({'labelSelector': {'matchLabels': dict(selector)}, 'topologyKey': HOSTNAME_KEY})
    return terms


def render_job(spec: RunSpec, policy: Policy, *, generation: int, name: str) -> dict:
    """One generation of a run as one Indexed Job. ``check_template`` must pass first."""
    job = copy.deepcopy(spec.template)
    meta = job.setdefault('metadata', {})
    meta['name'] = name
    meta['labels'] = {**meta.get('labels', {}), MANAGED_BY: policy.name, RUN_LABEL: spec.run_id}
    meta['annotations'] = {**meta.get('annotations', {}), RUN_ANNOTATION: spec.run_id,
                           GENERATION_ANNOTATION: str(generation), DIGEST_ANNOTATION: spec.digest}
    job_spec = job['spec']
    job_spec.update(completionMode='Indexed', completions=spec.slots, parallelism=spec.slots,
                    backoffLimitPerIndex=spec.backoff_per_index, maxFailedIndexes=0,
                    podFailurePolicy=copy.deepcopy(POD_FAILURE_POLICY), ttlSecondsAfterFinished=JOB_TTL_SECONDS)
    pod_template = job_spec['template']
    pod_meta = pod_template.setdefault('metadata', {})
    pod_meta['labels'] = {**pod_meta.get('labels', {}), MANAGED_BY: policy.name, RUN_LABEL: spec.run_id}
    pod = pod_template['spec']
    pod['automountServiceAccountToken'] = False
    for volume in pod.get('volumes', []):
        if isinstance(volume, dict) and isinstance(volume.get('hostPath'), dict):
            volume['hostPath']['type'] = 'Directory'
    container = pod['containers'][0]
    container['env'] = list(container.get('env', [])) + _manager_env(spec, generation)
    affinity = pod.get('affinity', {})
    expressions = _node_expressions(spec)
    if expressions:
        terms = affinity.setdefault('nodeAffinity', {}).setdefault(
            'requiredDuringSchedulingIgnoredDuringExecution', {}).setdefault('nodeSelectorTerms', [])
        if not terms:
            terms.append({})
        for term in terms:
            term.setdefault('matchExpressions', []).extend(copy.deepcopy(expressions))
    anti = _anti_terms(spec)
    if anti:
        affinity.setdefault('podAntiAffinity', {}).setdefault('requiredDuringSchedulingIgnoredDuringExecution', []).extend(anti)
    if affinity:
        pod['affinity'] = affinity
    else:
        pod.pop('affinity', None)
    return job


def prepare_job(spec: RunSpec, policy: Policy, *, generation: int, name: str) -> bytes:
    """Shape-check, render, serialise once, and validate the parsed bytes. Returns the exact bytes to send."""
    errors = check_template(spec.template)
    if errors:
        raise Refused(errors)
    if not _is_int(generation) or not 1 <= generation <= spec.max_generations:
        raise Refused([f'generation must be from 1 to {spec.max_generations}'])
    try:
        job = render_job(spec, policy, generation=generation, name=name)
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
            and posixpath.normpath(value) == value and '\x00' not in value and len(value) <= 512)


def _match_expressions(value, where: str, errors: list) -> None:
    if not isinstance(value, list) or len(value) > 32:
        errors.append(f'{where} must be a list of at most 32 expressions')
        return
    for index, expression in enumerate(value):
        at = f'{where} {index}'
        if not _keys(expression, at, {'key', 'operator', 'values'}, {'key', 'operator'}, errors):
            continue
        if not isinstance(expression['key'], str) or not LABEL_KEY.fullmatch(expression['key']):
            errors.append(f'{at}: invalid key')
        operator = expression['operator']
        if operator not in SELECTOR_OPERATORS:
            errors.append(f'{at}: invalid operator')
            continue
        values = expression.get('values', [])
        if (not isinstance(values, list) or len(values) > 512
                or not all(isinstance(v, str) and LABEL_VALUE.fullmatch(v) for v in values)):
            errors.append(f'{at}: values must be a list of at most 512 label values')
        elif operator in ('In', 'NotIn') and not values:
            errors.append(f'{at}: {operator} needs at least one value')
        elif operator in ('Exists', 'DoesNotExist') and values:
            errors.append(f'{at}: {operator} takes no values')


def _pod_term(term, where: str, errors: list) -> None:
    if _keys(term, where, {'labelSelector', 'topologyKey'}, {'labelSelector', 'topologyKey'}, errors):
        if term['topologyKey'] != HOSTNAME_KEY:
            errors.append(f'{where}: topologyKey must be {HOSTNAME_KEY}')
        selector = term['labelSelector']
        if _keys(selector, f'{where} labelSelector', {'matchLabels', 'matchExpressions'}, set(), errors):
            if 'matchLabels' in selector and not _label_map(selector['matchLabels'], 16):
                errors.append(f'{where}: matchLabels must be a label map')
            if 'matchExpressions' in selector:
                _match_expressions(selector['matchExpressions'], f'{where} matchExpressions', errors)


def _term_list(value, where: str, errors: list, item) -> None:
    if not isinstance(value, list) or len(value) > 16:
        errors.append(f'{where} must be a list of at most 16 entries')
        return
    for index, entry in enumerate(value):
        item(entry, f'{where} {index}')


def _affinity(affinity, spec: RunSpec, errors: list) -> None:
    if not _keys(affinity, 'pod affinity', {'nodeAffinity', 'podAffinity', 'podAntiAffinity'}, set(), errors):
        return
    both = {'requiredDuringSchedulingIgnoredDuringExecution', 'preferredDuringSchedulingIgnoredDuringExecution'}
    required_terms = None
    if 'nodeAffinity' in affinity:
        node = affinity['nodeAffinity']
        if _keys(node, 'nodeAffinity', both, set(), errors):
            if 'requiredDuringSchedulingIgnoredDuringExecution' in node:
                required = node['requiredDuringSchedulingIgnoredDuringExecution']
                if _keys(required, 'nodeAffinity required', {'nodeSelectorTerms'}, {'nodeSelectorTerms'}, errors):
                    terms = required['nodeSelectorTerms']
                    if not isinstance(terms, list) or not 1 <= len(terms) <= 8:
                        errors.append('nodeSelectorTerms must be a list of 1 to 8 terms')
                    else:
                        required_terms = terms
                        for index, term in enumerate(terms):
                            if _keys(term, f'nodeSelectorTerm {index}', {'matchExpressions'}, {'matchExpressions'}, errors):
                                _match_expressions(term['matchExpressions'], f'nodeSelectorTerm {index}', errors)
            if 'preferredDuringSchedulingIgnoredDuringExecution' in node:
                def preferred(entry, at):
                    if _keys(entry, at, {'weight', 'preference'}, {'weight', 'preference'}, errors):
                        _bounded_int(entry['weight'], (1, 100), f'{at} weight', errors)
                        if _keys(entry['preference'], f'{at} preference', {'matchExpressions'}, {'matchExpressions'}, errors):
                            _match_expressions(entry['preference']['matchExpressions'], at, errors)
                _term_list(node['preferredDuringSchedulingIgnoredDuringExecution'], 'nodeAffinity preferred', errors, preferred)
    # The manager's own placement terms must be present exactly as rendered.
    expressions = _node_expressions(spec)
    if expressions and not (required_terms and all(
            isinstance(t, dict) and isinstance(t.get('matchExpressions'), list)
            and all(e in t['matchExpressions'] for e in expressions) for t in required_terms)):
        errors.append('node placement terms must carry the run\'s node rules')
    anti_required = []
    for kind in ('podAffinity', 'podAntiAffinity'):
        if kind not in affinity:
            continue
        block = affinity[kind]
        if not _keys(block, kind, both, set(), errors):
            continue
        if 'requiredDuringSchedulingIgnoredDuringExecution' in block:
            required = block['requiredDuringSchedulingIgnoredDuringExecution']
            _term_list(required, f'{kind} required', errors, lambda term, at: _pod_term(term, at, errors))
            if kind == 'podAntiAffinity' and isinstance(required, list):
                anti_required = required
        if 'preferredDuringSchedulingIgnoredDuringExecution' in block:
            def weighted(entry, at):
                if _keys(entry, at, {'weight', 'podAffinityTerm'}, {'weight', 'podAffinityTerm'}, errors):
                    _bounded_int(entry['weight'], (1, 100), f'{at} weight', errors)
                    _pod_term(entry['podAffinityTerm'], at, errors)
            _term_list(block['preferredDuringSchedulingIgnoredDuringExecution'], f'{kind} preferred', errors, weighted)
    if not all(term in anti_required for term in _anti_terms(spec)):
        errors.append('pod anti-affinity must carry the run\'s spread and avoid terms')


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
                    if byte_count(empty['sizeLimit']) > POD_CEILING.memory:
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
        if _keys(host, f'{where} hostPath', {'path', 'type'}, {'path', 'type'}, errors):
            if policy.data_hostpath is None or host['path'] != policy.data_hostpath:
                errors.append(f'{where}: host path must be exactly the shared volume root')
            if host['type'] != 'Directory':
                errors.append(f'{where}: host path type must be Directory')
    else:
        errors.append(f'{where}: only emptyDir, the shared claim or the shared host path are allowed')
    return volume['name']


def _env(env, spec: RunSpec, generation: int, errors: list) -> None:
    if not isinstance(env, list) or len(env) > 256:
        errors.append('container env must be a list of at most 256 entries')
        return
    names = set()
    for index, entry in enumerate(env):
        if not (isinstance(entry, dict) and set(entry) == {'name', 'value'} and isinstance(entry['name'], str)
                and ENV_NAME.fullmatch(entry['name']) and isinstance(entry['value'], str) and len(entry['value']) <= 65536):
            errors.append(f'container env {index}: only literal name/value pairs are allowed')
            continue
        if entry['name'] in names:
            errors.append(f'container env {index}: duplicate name')
        names.add(entry['name'])
    if 'JOB_COMPLETION_INDEX' in names:
        errors.append('container env must not set JOB_COMPLETION_INDEX')
    if not all(entry in env for entry in _manager_env(spec, generation)):
        errors.append('container env must carry the manager variables with their exact values')


def _container(container, spec: RunSpec, generation: int, volumes: dict, errors: list) -> None:
    if not _keys(container, 'container', CONTAINER_KEYS, {'name', 'image', 'command', 'env', 'resources'}, errors):
        return
    if not isinstance(container['name'], str) or not DNS_LABEL.fullmatch(container['name']):
        errors.append('container name must be a DNS label')
    if not isinstance(container['image'], str) or not PINNED_IMAGE.fullmatch(container['image']):
        errors.append('container image must be pinned by sha256 digest')
    _string_list(container['command'], 'container command', errors, non_empty=True)
    if 'args' in container:
        _string_list(container['args'], 'container args', errors)
    _env(container['env'], spec, generation, errors)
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
                if milli_cpu(requests['cpu']) != milli_cpu(limits['cpu']):
                    errors.append('resources cpu: requests must equal limits')
                if byte_count(requests['memory']) != byte_count(limits['memory']):
                    errors.append('resources memory: requests must equal limits')
                if milli_cpu(requests['cpu']) != spec.mcpu:
                    errors.append('resources cpu must equal per_pod cpu')
                if byte_count(requests['memory']) != spec.memory:
                    errors.append('resources memory must equal per_pod memory')
                if 'ephemeral-storage' in requests and 'ephemeral-storage' in limits:
                    storage = byte_count(requests['ephemeral-storage'])
                    if storage != byte_count(limits['ephemeral-storage']):
                        errors.append('resources ephemeral-storage: requests must equal limits')
                    if not 0 < storage <= EPHEMERAL_CEILING:
                        errors.append('resources ephemeral-storage must be positive and within the ceiling')
            except ValueError as error:
                errors.append(f'resources: {error}')
    mounts = container.get('volumeMounts', [])
    if not isinstance(mounts, list) or len(mounts) > 32:
        errors.append('container volumeMounts must be a list of at most 32 mounts')
        return
    paths = set()
    for index, mount in enumerate(mounts):
        where = f'volumeMount {index}'
        if not _keys(mount, where, {'name', 'mountPath', 'readOnly'}, {'name', 'mountPath'}, errors):
            continue
        if mount['name'] not in volumes:
            errors.append(f'{where}: unknown volume')
        if not _abs_path(mount['mountPath']) or mount['mountPath'] == '/':
            errors.append(f'{where}: mountPath must be a normalised absolute path other than /')
        elif mount['mountPath'] in paths:
            errors.append(f'{where}: duplicate mountPath')
        else:
            paths.add(mount['mountPath'])
        if 'readOnly' in mount and not isinstance(mount['readOnly'], bool):
            errors.append(f'{where}: readOnly must be a boolean')


def validate_job(job, spec: RunSpec, policy: Policy, *, name: str, generation: int) -> list:
    """Allow-list validation of the exact Job object to be created. Returns refusal reasons."""
    errors: list = []
    if not _is_int(generation) or not 1 <= generation <= spec.max_generations:
        errors.append(f'generation must be from 1 to {spec.max_generations}')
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
        expected = {RUN_ANNOTATION: spec.run_id, GENERATION_ANNOTATION: str(generation), DIGEST_ANNOTATION: spec.digest}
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
    template = job_spec['template']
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
        _affinity(pod['affinity'], spec, errors)
    elif _node_expressions(spec) or _anti_terms(spec):
        errors.append('pod affinity must carry the run\'s placement rules')
    if 'tolerations' in pod:
        tolerations = pod['tolerations']
        if not isinstance(tolerations, list) or not all(t in ALLOWED_TOLERATIONS for t in tolerations):
            errors.append('pod tolerations must be from the allowed list')
    volumes: dict = {}
    raw_volumes = pod.get('volumes', [])
    if not isinstance(raw_volumes, list) or len(raw_volumes) > 16:
        errors.append('pod volumes must be a list of at most 16 volumes')
        raw_volumes = []
    for index, volume in enumerate(raw_volumes):
        volume_name = _volume(volume, index, policy, errors)
        if volume_name is not None:
            if volume_name in volumes:
                errors.append(f'volume {index}: duplicate name')
            volumes[volume_name] = volume
    containers = pod['containers']
    if not isinstance(containers, list) or len(containers) != 1:
        return errors + ['pod must have exactly one container']
    _container(containers[0], spec, generation, volumes, errors)
    return errors
