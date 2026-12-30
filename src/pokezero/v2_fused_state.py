"""Committed report prefix for compact fused runs."""

from bisect import bisect_left
from contextlib import contextmanager
import hashlib
from itertools import accumulate
import json
import os
from pathlib import Path
import re


SCHEMA = 'pokezero.v2-fused-state.v1'
REPORTS = 'reports.jsonl'
PARENT_RECEIPT = 'cooldown-parent.json'
FIXED_ROLE_FP32 = 'fixed-role-fp32-v1'


def token_backward(declaration):
    """Legacy scientific records omit the field entirely."""
    if 'learner_token_backward' not in declaration:
        return None
    if declaration['learner_token_backward'] != FIXED_ROLE_FP32:
        raise ValueError('unknown learner token backward declaration')
    return FIXED_ROLE_FP32


def check_runtime_matmul(plan, runtime):
    """A plan declaring its learner matmul precision runs only on a runtime document stating the same one."""
    declared = getattr(plan, 'learner_matmul_precision', None)
    if declared is None:
        return
    stated = runtime['precision_policy']['torch_matmul']
    if stated != declared:
        raise ValueError(f'the plan declares learner matmul precision {declared!r}, but the runtime document sets '
                         f'torch_matmul {stated!r}')


def check_learner_matmul(plan, requested, runtime_policy, active):
    """The precision a launch trains at, or None when neither the plan nor the launch states one (unchanged runs).

    ``requested``: --learner-matmul-precision; ``runtime_policy``: the runtime document's torch_matmul (None when the
    launch has no such document at hand); ``active``: Torch's own setting now. A declaring plan needs the flag on every
    launch, 'high' needs a declaring plan, and all stated values must agree.
    """
    from .run_manifest import check_learner_matmul_precision
    declared = check_learner_matmul_precision(getattr(plan, 'learner_matmul_precision', None), context='plan')
    requested = check_learner_matmul_precision(requested, context='launch')
    if declared is None and requested is None:
        return None
    if declared is not None and requested != declared:
        raise ValueError(f'the plan declares learner matmul precision {declared!r}; every launch needs '
                         f'--learner-matmul-precision {declared}')
    if declared is None and requested != 'highest':
        raise ValueError(f'--learner-matmul-precision {requested} needs a plan that declares learner_matmul_precision')
    for where, value in (('runtime document', runtime_policy), ('Torch setting', active)):
        if value is not None and value != requested:
            raise ValueError(f'learner matmul precision {requested!r} differs from the {where} {value!r}')
    return requested


def check_declared_learner_options(plan, *, lr_trunk, fork_tail_end_lr, lr_decay=None, warmup_updates=None,
                                   row_permutation_seed=None, row_order=None, checkpoint_retention=None):
    """Check effective launch options on both fresh starts and restores. Pruning always requires a declaration."""
    from .multimeta_trunk import check_plan_controls
    check_plan_controls(plan)
    seed = getattr(plan, 'row_permutation_seed', None)
    if seed is not None and (type(row_permutation_seed) is not int or row_permutation_seed != seed or row_order != 'file'):
        raise ValueError('every launch needs the declared --row-permutation-seed and --row-order file')
    schedule = getattr(plan, 'continuous_schedule', None)
    if lr_decay is not None and schedule is None and getattr(plan, 'set_source_mixture', None) is not None:
        raise ValueError('mixture --lr-decay requires a declared continuous_schedule')
    if schedule is not None and (lr_decay != schedule.decay() or warmup_updates != schedule.warmup_updates
            or plan.train.learning_rate != schedule.peak_lr or lr_trunk is not None or fork_tail_end_lr is not None):
        raise ValueError('every launch needs the declared continuous LR decay, warmup and peak')
    if checkpoint_retention != getattr(plan, 'checkpoint_retention', None):
        raise ValueError('every launch must match declared checkpoint retention')
    declared = getattr(plan, 'lr_trunk', None)
    if declared is not None and lr_trunk != declared:
        raise ValueError(f'the plan declares LR trunk {declared!r}; every launch needs --lr-trunk {declared}')
    floor = getattr(plan, 'fork_tail_end_lr', None)
    if floor is not None and fork_tail_end_lr != floor:
        raise ValueError(f'the plan declares a linear tail to {floor!r}; every launch needs --fork-linear-tail with that '
                         f'floor (got {fork_tail_end_lr!r})')


def check_linear_tail_resume(cooldown, final_rate, *, rewarmed=False):
    """A resumed linear tail needs --fork-linear-tail with its floor again, and that flag resumes nothing else.
    ``rewarmed``: the launch states the --fork-lr schedule instead, which this check leaves alone."""
    linear = (cooldown is not None and cooldown.hold_rate is not None
              and cooldown.hold_rate == cooldown.parent.applied_lr
              and cooldown.hold_end_game == cooldown.parent.declared_games)
    if final_rate is None:
        if linear and not rewarmed:
            raise ValueError('resume of a linear tail requires its original --fork-linear-tail floor')
    elif not linear or cooldown.final_rate != final_rate:
        raise ValueError('resume requires the original linear tail and its floor')


SPECIALIZE_RECEIPT = 'specialize-initializer.json'
SPECIALIZE_CHOICES = ('carry', 'reset')   # what a specialize fork does with the parent's optimizer, and its LR clock


def declaration_identity(declaration):
    """The digest of a declaration without its ``train`` section, the one part a launch replaces (--recipe, --lr-start,
    --learner-precision). A run commits the declaration it trained under, whose sha256 is therefore not that of the file
    it was launched from; this digest is the same for both, and covers the run id, model, mixture, pools, seeds and every
    declared address."""
    from .v5_run import _sha
    return _sha({name: value for name, value in declaration.items() if name != 'train'})


def specialize_binding(parent, *, optimizer, lr_schedule):
    """The parent binding a specialize fork records in its contract, its committed state and its receipt."""
    if optimizer not in SPECIALIZE_CHOICES or lr_schedule not in SPECIALIZE_CHOICES:
        raise ValueError(f'a specialize fork states {SPECIALIZE_CHOICES} for its optimizer and its LR schedule')
    binding = dict(fork_mode='specialize', snapshot=parent['snapshot_record'], origin=list(parent['origin']),
                   parent_declaration_sha256=parent['declaration_sha256'], parent_games=parent['parent_games'],
                   parent_declaration_identity=parent['declaration_identity'], optimizer=optimizer, lr_schedule=lr_schedule)
    if 'parent_startup' in parent:
        binding['parent_fixed_token_startup_sha256'] = parent['parent_startup']
    if 'child_layers' in parent:
        binding.update(parent['child_layers'], parent_layers=parent['parent_layers'])
    if 'frozen' in parent:
        binding['frozen_ancestors'] = [snapshot.archive_sha256 for snapshot, _ in parent['frozen']]
    return binding


def read_specialize_receipt(out, binding, *, committed):
    """The child initializer snapshot record this output already published (None before the first launch published one).
    A receipt of another binding, or a committed output without one, is refused."""
    path = Path(out) / SPECIALIZE_RECEIPT
    if not path.exists():
        if committed:
            raise ValueError('a committed specialize fork needs its original initializer receipt')
        return None
    from .mixture_layers import loads, _same
    receipt = loads(path.read_bytes())
    if type(receipt) is not dict or set(receipt) != {'binding', 'snapshot'} or not _same(receipt['binding'], binding):
        raise ValueError('this output was specialized from a different parent or with different carry/reset choices')
    return receipt['snapshot']


def _report_token_backward(report, previous):
    mode = token_backward(report.get('training', {}).get('mode', {}))
    if previous is not None and mode != previous:
        raise ValueError('committed rounds cannot drop the learner token backward declaration')
    return mode


def declared_token_backward(state):
    return token_backward(state.get('distribution', {}).get('declared', {}))


def token_backward_resume_contract(state, mode, parent_sha256, *, startup=False):
    """Admit the named packet at its precise cut, including retries after a round commit."""
    if mode != FIXED_ROLE_FP32:
        raise ValueError('unknown learner token backward declaration')
    reports = state['reports']
    if not reports or state.get('round_ledger', {}).get('completed_rounds') != len(reports):
        raise ValueError('learner token backward requires a committed compact round')
    first = next((i for i, report in enumerate(reports)
                  if token_backward(report['training'].get('mode', {})) is not None), len(reports))
    old = state['distribution']
    if startup:
        initial = state['round_ledger']['initializer']
        if (first != 0 or any(token_backward(r['training'].get('mode', {})) != mode for r in reports)
                or initial['iteration'] != -1 or initial['checkpoint_sha256'] != parent_sha256
                or declared_token_backward(state) != mode
                or old['declared'].get('fixed_token_startup_sha256') != parent_sha256):
            raise ValueError('fixed startup requires the original initializer and a fixed first committed round')
        return old
    if first == 0 or reports[first - 1]['snapshot']['checkpoint_sha256'] != parent_sha256:
        raise ValueError('learner token backward activation checkpoint differs from the committed cut')
    if declared_token_backward(state) == mode:
        return old
    return dict(old, declared=dict(old['declared'], learner_token_backward=mode))


def verify_campaign_prefix(original, successor, saved):
    """Verify the committed S0a declaration prefix before admitting its successor."""
    from .v5_run import _json

    rounds = 100
    ledger = saved.get('round_ledger', {})
    if ledger.get('completed_rounds') != rounds or ledger.get('schema') != SCHEMA:
        raise ValueError('campaign adoption requires exactly 100 committed compact rounds')
    if hashlib.sha256(_json(original).encode()).hexdigest() != saved.get('declaration_sha256'):
        raise ValueError('original campaign declaration differs from the committed state')
    if len(original['iterations']) != 250 or len(successor['iterations']) != 5000:
        raise ValueError('campaign adoption requires the original 5M and successor 100M declarations')
    if _json(original['iterations'][:rounds]) != _json(successor['iterations'][:rounds]):
        raise ValueError('successor changes a committed game, seed or training roster address')
    # The successor may extend the physical pool. Its used prefix bytes are
    # checked separately from the roster addresses in these documents.
    def immutable_fields(document):
        return {key: value for key, value in document.items() if key not in ('iterations', 'pool_sha256')}

    if _json(immutable_fields(original)) != _json(immutable_fields(successor)):
        raise ValueError('successor changes the campaign identity or learner policy')


def campaign_batch_addresses(batch):
    """Return the ranges in the compact declaration's six address spaces."""
    games = batch['games']
    count = games['game_count']
    return (
        (games['stream_start'], count),
        (games['identity_seed_start'], count),
        (games['team_start'], 2 * count),
        (batch['constructor_seed'], 1),
        (batch['sampling_seed'], 1),
        (batch['gender_root_start'], count),
    )


def verify_disjoint_campaign_addresses(parent_rounds, child):
    """Refuse reuse of any committed or reserved parent address."""
    parent = (campaign_batch_addresses(batch) for batches in parent_rounds for batch in batches)
    continuation = (campaign_batch_addresses(batch) for batches in child for batch in batches)
    for occupied, requested in zip(zip(*parent, strict=True), zip(*continuation, strict=True), strict=True):
        intervals = sorted(occupied)
        starts = [start for start, _ in intervals]
        frontier = list(accumulate((start + size for start, size in intervals), max))
        for start, size in requested:
            index = bisect_left(starts, start + size)
            if index and frontier[index - 1] > start:
                raise ValueError('cooldown child reuses a committed or reserved parent roster or RNG address')


def _directory_identity(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino


def _mount_paths():
    """Map Linux mount points to superblock-relative roots, including bind mounts."""
    try:
        lines = Path('/proc/self/mountinfo').read_text().splitlines()
    except FileNotFoundError:  # local development outside Linux
        return {}

    def decode(value):
        return Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value))

    mounts = {}
    for line in lines:
        _, _, device, root, point, *_ = line.split()
        mounts[decode(point)] = device, decode(root)
    return mounts


def _backing_path(path, mounts):
    for candidate in (path, *path.parents):
        if candidate in mounts:
            device, root = mounts[candidate]
            return device, root / path.relative_to(candidate)
    return None


def validate_output(out, parent):
    """Refuse a fork that writes to either physical tree of the parent."""
    if parent is None:
        if (out / PARENT_RECEIPT).exists():
            raise ValueError('existing cooldown child requires its original parent arguments')
        return
    out, parent = out.resolve(), parent.resolve()
    parent_id = _directory_identity(parent)
    if parent_id is None:
        raise ValueError('cooldown parent output does not exist')
    out_id = _directory_identity(out)
    same_tree = (parent_id in (_directory_identity(path) for path in (out, *out.parents)) or out_id is not None
                 and out_id in (_directory_identity(path) for path in (parent, *parent.parents)))
    mounts = _mount_paths()
    backing_out, backing_parent = _backing_path(out, mounts), _backing_path(parent, mounts)
    shared_backing_tree = bool(backing_out and backing_parent and backing_out[0] == backing_parent[0] and (
        backing_out[1].is_relative_to(backing_parent[1]) or backing_parent[1].is_relative_to(backing_out[1])))
    if same_tree or shared_backing_tree:
        raise ValueError('cooldown child and parent need distinct, non-nested output roots')


@contextmanager
def commit_guard(out, committed_bytes, completed_rounds):
    """Only the current pointer may append and then publish the next pointer."""
    import fcntl
    with (out / '.round-ledger.lock').open('a+b') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        path = out / 'state.json'
        if path.exists():
            ledger = json.loads(path.read_bytes()).get('round_ledger') or {}
            current = ledger.get('committed_bytes'), ledger.get('completed_rounds')
        else:
            current = (0, 0)
        if current != (committed_bytes, completed_rounds):
            raise ValueError('another writer advanced the fused round ledger')
        yield


def append_round(out, committed_bytes, report, encoding_receipt):
    """Write one round. Any tail past the previous state pointer is uncommitted."""
    record = json.dumps(dict(report=report, encoding_receipt=encoding_receipt), default=str)
    data = record.encode() + b'\n'
    with (out / REPORTS).open('a+b') as stream:
        if stream.tell() < committed_bytes:
            raise ValueError('committed fused report prefix is missing')
        if stream.tell() > committed_bytes:
            stream.truncate(committed_bytes)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return committed_bytes + len(data)


def verify_segment_start(state, pointer_data, start, job):
    """Accept the admitted pointer or later progress committed by this Job."""
    round_count, expected_digest = start
    if state is None and round_count == 0:
        return
    if state is not None:
        committed = state.get('round_ledger', {}).get('completed_rounds')
        if type(committed) is int and committed > 0:
            if committed == round_count and hashlib.sha256(pointer_data).hexdigest() == expected_digest:
                return
            if committed > round_count and state.get('segment_job') == job:
                return
    raise ValueError('segment startup pointer differs from admission and was not advanced by this Job')


def verify_adopted_dispatches(out, digests):
    """Verify the exact historical requests used by any signed route stop."""
    for games, digest in zip((1_000_000, 2_000_000), digests, strict=True):
        path = out / 'artifacts' / 'cpu-panels' / str(games) / 'request.json'
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except FileNotFoundError as error:
            raise ValueError(f'original {games} dispatch is missing') from error
        if actual != digest:
            raise ValueError(f'original {games} dispatch differs from its bound digest')


BRANCH_RECEIPT = 'branch.json'
BRANCH_SCHEMA = 'pokezero.v2-fused-branch.v1'
# Declared-contract keys a branch may add on top of its source run's contract.
BRANCH_DECLARED_KEYS = frozenset({'branch', 'loss_override', 'row_permutation',
                                  # 2026-12-02 next-run item 2 options (recorded only when on)
                                  'cap_as_tie', 'loop_telemetry',
                                  # 2026-12-02 next-run item 3 (calculator branch): a warm-started input layer
                                  'damage_calc',
                                  # 2026-12-03 v5 inputs: the v5 calculator layer, warm-started on a branch (zero maps)
                                  'v5_calc'})
# A branch may also run on another rank geometry (2026-12-02: pre-flight forks at a smaller world size).
BRANCH_GEOMETRY_KEYS = ('world_size', 'local_batch_size', 'lanes_per_rank')


def _durable_write(path, data):
    temporary = Path(str(path) + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def committed_prefix(source, rounds, checkpoint_sha256):
    """Read the first ``rounds`` committed rounds of a compact run without writing to it.

    Returns the exact report-ledger bytes of those rounds and the snapshot of round ``rounds - 1``, which must
    name ``checkpoint_sha256``. The source may still be appending: only its committed pointer is read.
    ``state`` describes the source tip. The optional ``learner_token_backward`` describes the selected cut.
    """
    source = Path(source).resolve()
    pointer = (source / 'state.json').read_bytes()
    state = json.loads(pointer)
    ledger = state.get('round_ledger') if type(state) is dict else None
    if type(ledger) is not dict or ledger.get('schema') != SCHEMA:
        raise ValueError('a branch source must be a compact fused run')
    if type(rounds) is not int or rounds < 1 or ledger['completed_rounds'] < rounds:
        raise ValueError('a branch round must be committed in its source run')
    end = ledger['committed_bytes']
    lines = []
    mode = None
    with (source / REPORTS).open('rb') as stream:
        for index in range(rounds):
            remaining = end - stream.tell()
            line = stream.readline(remaining) if remaining > 0 else b''
            if not line.endswith(b'\n'):
                raise ValueError('truncated committed source report prefix')
            report = json.loads(line)['report']
            if report['iteration'] != index or report['snapshot']['iteration'] != index:
                raise ValueError('source report prefix is out of order')
            mode = _report_token_backward(report, mode)
            lines.append(line)
    final = json.loads(lines[-1])['report']
    if final['snapshot']['checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('branch checkpoint is not the committed snapshot of the branch round')
    if rounds == ledger['completed_rounds'] and final['snapshot'] != ledger['latest_snapshot']:
        raise ValueError('selected snapshot differs from the committed pointer')
    if mode != declared_token_backward(state) and (mode is not None or rounds == ledger['completed_rounds']):
        raise ValueError('selected report and source contract disagree on learner token backward')
    selected = dict(state=state, pointer_sha256=hashlib.sha256(pointer).hexdigest(), prefix=b''.join(lines),
                    latest_snapshot=final['snapshot'], initializer=ledger['initializer'],
                    campaign_schedule=final.get('training', {}).get('campaign_schedule'))
    if mode is not None:
        selected['learner_token_backward'] = mode
    return selected


def _strip_branch_keys(contract):
    if type(contract) is not dict or type(contract.get('declared')) is not dict:
        raise ValueError('branch requires a declared training contract')
    return {**{key: value for key, value in contract.items() if key not in BRANCH_GEOMETRY_KEYS},
            'declared': {key: value for key, value in contract['declared'].items() if key not in BRANCH_DECLARED_KEYS}}


def _geometry_change(contract, source_contract):
    if type(source_contract) is not dict:
        return {}
    return {key: contract.get(key) for key in BRANCH_GEOMETRY_KEYS if contract.get(key) != source_contract.get(key)}


def branch_receipt(source, rounds, checkpoint_sha256, contract, source_contract=None):
    """The receipt a branched output records; also checked against the arguments on every restart.

    A changed rank geometry (world size, local batch, lanes per rank) is recorded as ``overrides.geometry``; an
    unchanged one adds nothing, so same-geometry receipts equal the original format.
    """
    overrides = {key: contract['declared'][key] for key in sorted(BRANCH_DECLARED_KEYS) if key in contract['declared']}
    geometry = _geometry_change(contract, source_contract)
    if geometry:
        overrides['geometry'] = geometry
    return dict(schema=BRANCH_SCHEMA, source=str(Path(source).resolve()), rounds=rounds,
                checkpoint_sha256=checkpoint_sha256, overrides=overrides)


def write_branch(out, source, rounds, checkpoint_sha256, *, contract, parent_binding=None, segment_job=None,
                 publish_parent=None):
    """Branch a new compact output from a committed mid-run round of a source run (read-only on the source).

    The output's committed pointer is the source's first ``rounds`` rounds: their report ledger (copied
    byte-for-byte), initializer and latest snapshot (the branch checkpoint), with the source's row order,
    declaration, LR-start policy, cooldown parent and the campaign schedule of the branch round. Its
    distribution contract is ``contract``, which must equal the source's except for BRANCH_DECLARED_KEYS.
    Archives and the branch checkpoint stay in the source run (see ``branch_owner``). ``state.json`` is
    written last; an output without it holds no committed branch and is rewritten.
    """
    out = Path(out)
    source = Path(source).resolve()
    if (out / 'state.json').exists():
        raise ValueError('branch output already holds a committed pointer')
    prefix = committed_prefix(source, rounds, checkpoint_sha256)
    state = prefix['state']
    if state.get('adopted_prefix') is not None:
        raise ValueError('a branch source cannot carry an adopted prefix')
    source_contract = state.get('distribution')
    # A historical cut can predate activation in the source's current pointer.
    if declared_token_backward(state) is not None and 'learner_token_backward' not in prefix:
        declared = dict(source_contract['declared'])
        del declared['learner_token_backward']
        source_contract = dict(source_contract, declared=declared)
    # A shuffled trunk already has these options. They can be added to a legacy source,
    # but a branch of a run that used them must reproduce them exactly.
    expected = _strip_branch_keys(contract)
    if type(source_contract) is dict and type(source_contract.get('declared')) is dict:
        for key in ('row_permutation', 'cap_as_tie'):
            if key in source_contract['declared'] and key in contract['declared']:
                expected['declared'][key] = contract['declared'][key]
    if type(source_contract) is not dict or {key: value for key, value in source_contract.items()
                                             if key not in BRANCH_GEOMETRY_KEYS} != expected:
        raise ValueError('branch changes the source training contract beyond its declared overrides')
    if state.get('cooldown_parent') != parent_binding:
        raise ValueError('branch must keep its source cooldown parent binding')
    receipt = dict(branch_receipt(source, rounds, checkpoint_sha256, contract, state['distribution']),
                   source_pointer_sha256=prefix['pointer_sha256'], prefix_bytes=len(prefix['prefix']),
                   prefix_sha256=hashlib.sha256(prefix['prefix']).hexdigest(),
                   source_contract=state['distribution'], latest_snapshot=prefix['latest_snapshot'])
    if publish_parent is not None:
        publish_parent()
    _durable_write(out / REPORTS, prefix['prefix'])
    _durable_write(out / BRANCH_RECEIPT, (json.dumps(receipt, indent=1, sort_keys=True) + '\n').encode())
    pointer = {key: state[key] for key in ('row_order', 'declaration_sha256', 'lr_start', 'cooldown_parent')
               if key in state}
    if prefix['campaign_schedule'] is not None:
        pointer['campaign_schedule'] = prefix['campaign_schedule']
    elif 'campaign_schedule' in state:
        raise ValueError('branch round report lacks the campaign schedule')
    pointer['distribution'] = contract
    if segment_job is not None:
        pointer['segment_job'] = segment_job
    pointer['round_ledger'] = dict(schema=SCHEMA, committed_bytes=len(prefix['prefix']), completed_rounds=rounds,
                                   initializer=prefix['initializer'], latest_snapshot=prefix['latest_snapshot'])
    _durable_write(out / 'state.json', (json.dumps(pointer, indent=1) + '\n').encode())
    return receipt


def read_branch(out, *, source=None, rounds=None, checkpoint_sha256=None, contract=None):
    """The output's branch receipt (None if unbranched); with arguments, require them to match it."""
    path = Path(out) / BRANCH_RECEIPT
    requested = source is not None
    if not path.exists():
        if requested and (Path(out) / 'state.json').exists():
            raise ValueError('a committed output without a branch receipt cannot become a branch')
        return None
    receipt = json.loads(path.read_bytes())
    if receipt.get('schema') != BRANCH_SCHEMA:
        raise ValueError('unknown branch receipt schema')
    if not requested:
        raise ValueError('a branched output requires its original --branch-from arguments')
    expected = branch_receipt(source, rounds, checkpoint_sha256, contract, receipt.get('source_contract'))
    if {key: receipt.get(key) for key in expected} != expected:
        raise ValueError('branch arguments differ from the output branch receipt')
    return receipt


def branch_owner(receipt, out, snapshot_iteration):
    """Root holding a snapshot's artifacts: the source run before the branch round, else this output."""
    if receipt is not None and snapshot_iteration < receipt['rounds']:
        return Path(receipt['source'])
    return Path(out)


def read_state(out, *, include_full_reports=True, pointer_data=None):
    """Read legacy state or reconstruct the committed prefix from a compact pointer."""
    out = Path(out)
    state = json.loads((out / 'state.json').read_bytes() if pointer_data is None else pointer_data)
    if type(state) is not dict:
        raise ValueError('fused resume manifest must be a JSON object')
    if 'round_ledger' not in state:
        return state
    ledger = state['round_ledger']
    if ledger['schema'] != SCHEMA:
        raise ValueError('unknown fused round ledger schema')
    snapshots = [ledger['initializer']]
    reports = []
    receipts = {}
    end = ledger['committed_bytes']
    count = ledger['completed_rounds']
    mode = None
    if type(end) is not int or type(count) is not int or end <= 0 or count <= 0:
        raise ValueError('invalid committed fused report prefix')
    with (out / REPORTS).open('rb') as stream:
        for index in range(count):
            remaining = end - stream.tell()
            if remaining <= 0:
                raise ValueError('truncated committed fused report prefix')
            line = stream.readline(remaining)
            if not line.endswith(b'\n'):
                raise ValueError('truncated committed fused report')
            body = json.loads(line)
            report = body['report']
            snapshot = report['snapshot']
            if report['iteration'] != index or snapshot['iteration'] != index:
                raise ValueError('fused report prefix is out of order')
            mode = _report_token_backward(report, mode)
            if not include_full_reports:
                report.pop('ranks', None)
            reports.append(report)
            snapshots.append(snapshot)
            receipts[snapshot['checkpoint_sha256']] = body['encoding_receipt']
        if stream.tell() != end or snapshots[-1] != ledger['latest_snapshot']:
            raise ValueError('fused state pointer differs from the report prefix')
    if declared_token_backward(state) != mode:
        raise ValueError('committed pointer and report disagree on learner token backward')
    return dict(state, snapshots=snapshots, reports=reports, checkpoint_encoding_receipts=receipts)


def verify_material_resume(state, bounds, manifest_sha):
    completed = state['round_ledger']['completed_rounds']
    start, stop = bounds
    if not start <= completed <= stop:
        raise ValueError('committed pointer is outside the bound segment')
    if completed > start and state.get('material_sha256') != manifest_sha:
        raise ValueError('a segment restart requires its original material manifest')
