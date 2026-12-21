"""Shard the original component discovery suite without splitting its blocks."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
HEAVY_MANIFEST = ROOT / "tests" / "gpu_component_heavy.json"
EXTENDED_MANIFEST = ROOT / "tests" / "gpu_component_extended.json"
LIGHT_WEIGHTS = ROOT / "tests" / "gpu_component_light_weights.json"
LIGHT_WEIGHTS_SCHEMA = "gpu-component-light-weights.v1"
TIERS = ("all", "light", "heavy", "extended")
LOW_OPTIMIZATION_XLA_FLAGS = '--xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true'


def partition_suite(suite, index: int, count: int):
    if type(count) is not int or count <= 0:
        raise ValueError("positive integer shard count required")
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("shard index must be within the declared count")
    # Keep complete discovery blocks, including package load_tests suites and
    # their custom run behavior, rather than flattening individual test cases.
    blocks = list(suite)
    indices = list(range(index, len(blocks), count))
    if not indices:
        raise ValueError("empty component shard")
    return unittest.TestSuite(blocks[offset] for offset in indices), indices, len(blocks)


def _load_manifest(path, schema, label):
    data = json.loads(Path(path).read_text())
    entries = data.get("modules", []) if type(data) is dict else None
    modules = [entry.get("module") for entry in entries] if type(entries) is list and all(type(e) is dict for e in entries) else None
    if (type(data) is not dict or data.get("schema") != schema or not modules
            or any(type(name) is not str or not name.startswith("test_gpu_engine") for name in modules)
            or len(set(modules)) != len(modules)):
        raise ValueError(f"{label} manifest requires schema {schema} and unique test_gpu_engine module names")
    return frozenset(modules)


def load_heavy_modules(path=HEAVY_MANIFEST):
    """The heavy tier's test modules (tests/gpu_component_heavy.json): run nightly and before main, not per pull request."""
    return _load_manifest(path, "gpu-component-heavy.v1", "heavy")


def load_extended_modules(path=EXTENDED_MANIFEST):
    """The extended tier's test modules (tests/gpu_component_extended.json): under the isolated heavy thresholds, but run on
    push to integration and on demand, not per pull request, to keep the per-pull-request light tier within its wall budget."""
    return _load_manifest(path, "gpu-component-extended.v1", "extended")


def assign_weighted(names, count, weights, default):
    """Longest-first greedy packing of `names` into `count` bins (pure; no discovery, no JAX).

    Each item weighs weights.get(name, default) seconds. Items are placed in the order (-weight, name, position) on
    the bin with the smallest running total, ties to the lowest bin index. Returns `count` lists of positions
    (indices into `names`), each ascending; every position appears exactly once. The final `position` key only orders
    repeated names, so the result is a function of the input alone even when a name repeats. Because each item goes
    on a least-loaded bin, the heaviest bin exceeds the lightest by at most the largest single weight."""
    if type(count) is not int or count <= 0:
        raise ValueError("positive integer shard count required")
    if type(default) is not int or default <= 0:
        raise ValueError("default weight must be a positive integer")
    if not isinstance(weights, Mapping):
        raise ValueError("weights must map module names to integer seconds")
    for key, value in weights.items():
        if type(key) is not str or type(value) is not int or value < 0:
            raise ValueError("weights must map module names to non-negative integer seconds")
    if isinstance(names, (str, bytes)):
        raise ValueError("names must be a sequence of module names")
    names = list(names)
    if any(type(name) is not str for name in names):
        raise ValueError("names must be a sequence of module names")
    sizes = [weights.get(name, default) for name in names]
    order = sorted(range(len(names)), key=lambda position: (-sizes[position], names[position], position))
    totals = [0] * count
    bins = [[] for _ in range(count)]
    for position in order:
        target = min(range(count), key=lambda b: (totals[b], b))
        totals[target] += sizes[position]
        bins[target].append(position)
    return [sorted(positions) for positions in bins]


def load_light_weights(path=LIGHT_WEIGHTS):
    """The light tier's measured module seconds (tests/gpu_component_light_weights.json, schema
    gpu-component-light-weights.v1): (module -> integer seconds, default seconds for an unmeasured module, sha256 of
    the file bytes). Other top-level keys (provenance) are allowed and ignored."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    if type(data) is not dict or data.get("schema") != LIGHT_WEIGHTS_SCHEMA:
        raise ValueError(f"light weights table requires schema {LIGHT_WEIGHTS_SCHEMA}")
    default = data.get("default_seconds")
    if type(default) is not int or default <= 0:
        raise ValueError("light weights table requires a positive integer default_seconds")
    modules = data.get("modules")
    if (type(modules) is not dict
            or any(type(name) is not str or not name.startswith("test_gpu_engine") or not name.isidentifier()
                   for name in modules)
            or any(type(seconds) is not int or seconds < 0 for seconds in modules.values())):
        raise ValueError("light weights table requires modules: test_gpu_engine module name -> non-negative integer seconds")
    return dict(modules), default, digest


def _weights_pair(weights):
    if type(weights) is not tuple or len(weights) != 2:
        raise ValueError("weights must be a (module seconds, default seconds) pair")
    return weights


class _ModuleRecordingLoader(unittest.TestLoader):
    """The standard loader, recording which module produced each loaded suite (discovery itself is unchanged)."""

    def __init__(self):
        super().__init__()
        self.suite_modules = {}

    def loadTestsFromModule(self, module, *args, **kwargs):
        tests = super().loadTestsFromModule(module, *args, **kwargs)
        self.suite_modules[id(tests)] = module.__name__
        return tests


def _import_outcome(block):
    """The single _FailedTest (import or load_tests failure) or ModuleSkipped (SkipTest at import) case discovery put in
    `block` in place of a module, or None."""
    if type(block) is not unittest.TestSuite:
        return None
    children = list(block)
    if len(children) == 1 and type(children[0]).__name__ in ("_FailedTest", "ModuleSkipped"):
        return children[0]
    return None


def _discover_modules(spec):
    """(discovery suite, the module of each top-level block or None). A block is what discovery loaded from one module or
    package; an import failure's or import-time skip's block is named by its module."""
    loader = _ModuleRecordingLoader()
    suite = loader.discover(**spec)
    modules = []
    for block in list(suite):
        name = loader.suite_modules.get(id(block))
        if name is None and _import_outcome(block) is not None:
            name = _import_outcome(block)._testMethodName
        modules.append(name)
    return suite, modules


def partition_tier(suite, modules, index: int, count: int, tier="all", heavy=frozenset(), extended=frozenset(), *, excluded=frozenset(),
                   weights=None):
    """partition_suite over one tier's blocks, keeping original top-level indices. Tier "all" is partition_suite itself;
    "light", "heavy" and "extended" split every block by its module's membership in `heavy` or `extended` (disjoint), so
    the three tiers are disjoint. Nightly exclusions omit only named light modules.
    Non-excluded import failures and import-time skips
    surface in light even when the module belongs to another tier.
    Without `weights` a shard takes every count-th eligible block (a stride over discovery order). With `weights`, a
    (module seconds, default seconds) pair as load_light_weights returns (light tier only), the same eligible blocks
    are packed by assign_weighted and shard `index` takes its bin, in ascending original order."""
    if excluded and tier != "light":
        raise ValueError("nightly exclusions require the light tier")
    if weights is not None and tier != "light":
        raise ValueError("duration weights require the light tier")
    if tier == "all":
        return partition_suite(suite, index, count)
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    if type(count) is not int or count <= 0:
        raise ValueError("positive integer shard count required")
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("shard index must be within the declared count")
    blocks = list(suite)
    if len(modules) != len(blocks) or any(type(name) is not str for name in modules):
        raise ValueError("every discovery block needs its module for a tiered shard")
    both = sorted(set(heavy) & set(extended))
    if both:
        raise ValueError(f"modules in both the heavy and extended manifests: {both}")
    for label, names in (("heavy", heavy), ("extended", extended)):
        absent = sorted(set(names) - set(modules))
        if absent:
            raise ValueError(f"{label} manifest names modules discovery does not have: {absent}")

    def block_tier(name, block):
        if _import_outcome(block) is not None:
            return "light"
        return "heavy" if name in heavy else "extended" if name in extended else "light"
    eligible = [
        offset for offset, (name, block) in enumerate(zip(modules, blocks))
        if name not in excluded and block_tier(name, block) == tier
    ]
    if weights is None:
        indices = eligible[index::count]
    else:
        table, default = _weights_pair(weights)
        bins = assign_weighted([modules[offset] for offset in eligible], count, table, default)
        indices = [eligible[position] for position in bins[index]]
    if not indices:
        raise ValueError("empty component shard")
    return unittest.TestSuite(blocks[offset] for offset in indices), indices, len(blocks)


def run_suite(suite, *, stream=None) -> int:
    result = unittest.TextTestRunner(verbosity=2, stream=stream).run(suite)
    return int(not result.wasSuccessful() or bool(result.skipped) or result.testsRun == 0)


def _case_identity(test):
    # Component fixtures legitimately use id(name) as a lookup helper. Do not
    # invoke that unrelated override when identifying the discovered method.
    if isinstance(test, unittest.FunctionTestCase):
        return unittest.FunctionTestCase.id(test)
    return unittest.TestCase.id(test)


def _manifest(test):
    """Describe discovery without replacing any suite's original run method."""
    count = test.countTestCases()
    if type(count) is not int or count < 0:
        raise ValueError("invalid discovery test count")
    name = type(test).__module__ + "." + type(test).__qualname__
    if isinstance(test, unittest.TestCase):
        identity = _case_identity(test)
        if count != 1 or type(identity) is not str or not identity:
            raise ValueError("case requires one stable discovery identity")
        return dict(kind="case", type=name, count=1, id=identity)
    if not isinstance(test, unittest.BaseTestSuite):
        raise ValueError("isolated mode requires inspectable unittest discovery blocks")
    children = [_manifest(child) for child in test]
    if count != sum(child["count"] for child in children):
        raise ValueError("suite discovery count differs from its declared cases")
    return dict(kind="suite", type=name, count=count, children=children)


def _identities(node):
    if node["kind"] == "case":
        return [node["id"]]
    return [identity for child in node["children"] for identity in _identities(child)]


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _numeric_fields(path, allowed, *, scale=1):
    """Read only named numeric counters; never emit arbitrary file content."""
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return {}
    fields = {}
    for line in lines:
        parts = line.replace(':', ' ').split()
        if len(parts) >= 2 and parts[0] in allowed and parts[1].isdigit():
            fields[allowed[parts[0]]] = int(parts[1]) * scale
    return fields


def _resource_snapshot(pid, block_index, *, proc=Path('/proc'), cgroups=Path('/sys/fs/cgroup')):
    """Best-effort Linux counters only: no environment, command lines or names."""
    snapshot = dict(resource_snapshot=True, process_block=block_index,
        monotonic_ns=time.monotonic_ns(), clock_ticks_per_second=os.sysconf('SC_CLK_TCK'), processes=[])
    snapshot['vm'] = _numeric_fields(proc / 'meminfo', {
        'MemTotal': 'total_bytes', 'MemAvailable': 'available_bytes',
        'SwapTotal': 'swap_total_bytes', 'SwapFree': 'swap_free_bytes'}, scale=1024)
    snapshot['vm'].update(_numeric_fields(proc / 'vmstat', {'oom_kill': 'oom_kill'}))
    pending = [os.getpid(), pid]
    seen = set()
    # Include the actual block interpreter and its subprocesses, with bounded
    # sampling overhead. /proc stat's command-name field is never retained.
    while pending and len(seen) < 256:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        directory = proc / str(current)
        try:
            stat = (directory / 'stat').read_text(errors='replace')
            fields = stat[stat.rindex(')') + 2:].split()
            counters = dict(pid=current, parent_pid=int(fields[1]), user_ticks=int(fields[11]),
                system_ticks=int(fields[12]), start_ticks=int(fields[19]))
        except (OSError, ValueError, IndexError):
            continue
        counters.update(_numeric_fields(directory / 'status', {
            'VmRSS': 'rss_bytes', 'VmHWM': 'peak_rss_bytes', 'VmSize': 'virtual_bytes'}, scale=1024))
        counters.update(_numeric_fields(directory / 'status', {'Threads': 'threads'}))
        snapshot['processes'].append(counters)
        try:
            children = (directory / 'task' / str(current) / 'children').read_text().split()
            pending.extend(int(child) for child in children if child.isdigit())
        except OSError:
            pass
    snapshot['processes'].sort(key=lambda row: row['pid'])
    snapshot['cgroup'] = {}
    # Collect cgroup v2 when available. An unavailable counter stays absent,
    # rather than turning diagnostic collection into a test failure.
    for member in (pid, os.getpid()):
        try:
            entries = (proc / str(member) / 'cgroup').read_text(errors='replace').splitlines()
            relative = next(line[3:] for line in entries if line.startswith('0::'))
            group = (cgroups / relative.lstrip('/')).resolve()
            if not group.is_relative_to(cgroups.resolve()):
                continue
        except (OSError, StopIteration):
            continue
        for filename, key in (('memory.current', 'current_bytes'), ('memory.peak', 'peak_bytes'),
                ('memory.max', 'limit_bytes'), ('memory.swap.current', 'swap_bytes')):
            try:
                value = (group / filename).read_text().strip()
            except OSError:
                continue
            if value.isdigit():
                snapshot['cgroup'][key] = int(value)
        snapshot['cgroup'].update(_numeric_fields(group / 'memory.events',
            {key: key for key in ('low', 'high', 'max', 'oom', 'oom_kill', 'oom_group_kill')}))
        break
    return snapshot


def _run_block(command, environment, *, resource_interval_seconds, block_index, stream):
    if not resource_interval_seconds:
        return subprocess.run(command, env=environment, check=False).returncode
    # Fresh exec and normal exit status remain unchanged. Timed waits only
    # sample counters; they never terminate, retry, skip or time-limit a block.
    with subprocess.Popen(command, env=environment) as process:
        while True:
            print(json.dumps(_resource_snapshot(process.pid, block_index)), file=stream, flush=True)
            try:
                returncode = process.wait(timeout=resource_interval_seconds)
            except subprocess.TimeoutExpired:
                continue
            print(json.dumps(_resource_snapshot(process.pid, block_index)), file=stream, flush=True)
            return returncode


class _ObservedResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observed_ids = []

    def startTest(self, test):
        self.observed_ids.append(_case_identity(test))
        super().startTest(test)


def _case_manifests(node):
    if node['kind'] == 'case':
        return [node]
    return [case for child in node['children'] for case in _case_manifests(child)]


def _isolation_units(blocks, indices, classes):
    """Split explicitly named single-class standard suites, never custom runs.

    Module/class fixtures run afresh around each selected case. This policy is
    opt-in for classes whose cases do not require cross-case fixture state.
    """
    if not classes:
        return [dict(block_index=index, case_index=None) for index in indices], []
    units, decisions = [], []
    for index in indices:
        cases, standard = [], True
        def inspect(node):
            nonlocal standard
            if isinstance(node, unittest.TestCase):
                cases.append(node)
            elif (type(node) is unittest.TestSuite
                    and getattr(node.run, '__func__', None) is unittest.TestSuite.run
                    and not (set(vars(node)) - {'_tests', '_removed_tests'})):
                for child in node:
                    inspect(child)
            else:
                # Even another __iter__ call could alter a custom suite. Leave
                # its subtree entirely to the original discovery/run path.
                standard = False
        inspect(blocks[index])
        names = {type(case).__module__ + '.' + type(case).__qualname__ for case in cases}
        requested = bool(names.intersection(classes)) or not standard
        reason = 'not_requested'
        if requested:
            reason = 'custom_or_mixed_suite'
            if standard and len(names) == 1:
                reason = 'custom_case_run'
                if all(getattr(case.run, '__func__', None) is unittest.TestCase.run
                        and type(case).__call__ is unittest.TestCase.__call__ for case in cases):
                    reason = 'load_tests'
                    module = type(cases[0]).__module__.split('.')
                    if not any(getattr(sys.modules.get('.'.join(module[:end])), 'load_tests', None) is not None
                            for end in range(1, len(module) + 1)):
                        reason = 'fresh_standard_case'
        if reason == 'fresh_standard_case':
            units.extend(dict(block_index=index, case_index=offset) for offset in range(len(cases)))
        else:
            units.append(dict(block_index=index, case_index=None))
        if requested:
            decisions.append(dict(block_index=index, case_isolation=reason == 'fresh_standard_case', reason=reason))
    return units, decisions


def _one_case_suite(block, case_index):
    """Retain original case objects and standard-suite nesting, never ID reload."""
    offset = 0
    def retain(node):
        nonlocal offset
        if isinstance(node, unittest.TestCase):
            selected = offset == case_index
            offset += 1
            return node if selected else None
        children = [selected for child in node if (selected := retain(child)) is not None]
        return unittest.TestSuite(children) if children else None
    return retain(block)


def _unit_manifest(plan, block_index, case_index):
    block = plan['manifest'][block_index]
    return block if case_index is None else _case_manifests(block)[case_index]


def _valid_receipt(receipt, plan, block_index, case_index=None):
    if case_index is not None and (type(case_index) is not int
            or not 0 <= case_index < len(_case_manifests(plan['manifest'][block_index]))
            or dict(block_index=block_index, case_index=case_index) not in plan.get('execution_units', [])):
        return False
    expected = _unit_manifest(plan, block_index, case_index)
    integers = ("tests_run", "failures", "errors", "skipped", "expected_failures", "unexpected_successes")
    return (type(receipt) is dict and receipt.get("schema") == "component-block-terminal.v1"
        and receipt.get("plan_sha256") == _digest(plan)
        and type(receipt.get("block_index")) is int and receipt["block_index"] == block_index
        and receipt.get("case_index") == case_index
        and (case_index is None or type(receipt.get("case_index")) is int)
        and receipt.get("block_manifest") == plan['manifest'][block_index]
        and type(receipt.get("declared_count")) is int and receipt["declared_count"] == expected["count"]
        and all(type(receipt.get(key)) is int and receipt[key] >= 0 for key in integers)
        and receipt["tests_run"] == expected["count"] > 0
        and type(receipt.get("observed_ids")) is list
        and all(type(value) is str for value in receipt["observed_ids"])
        and Counter(receipt["observed_ids"]) == Counter(_identities(expected))
        and receipt.get("successful") is True
        and receipt["failures"] == receipt["errors"] == receipt["skipped"] == receipt["unexpected_successes"] == 0)


def _child(plan_path, plan_sha256, block_index, receipt_path, case_index=None):
    plan = json.loads(Path(plan_path).read_text())
    if plan.get("schema") != "component-block-plan.v1" or _digest(plan) != plan_sha256:
        raise ValueError("child discovery plan changed")
    # A duration-packed plan names its weights table; the child packs with the very same bytes or refuses.
    weights = None
    if "weights_sha256" in plan or "weights_path" in plan:
        if type(plan.get("weights_sha256")) is not str or type(plan.get("weights_path")) is not str:
            raise ValueError("child weights table plan incomplete")
        weights_path = Path(plan["weights_path"])
        if not weights_path.is_absolute():
            weights_path = ROOT / weights_path
        table, default, weights_sha256 = load_light_weights(weights_path)
        if weights_sha256 != plan["weights_sha256"]:
            raise ValueError("child weights table changed")
        weights = (table, default)
    low_opt = set(plan.get('low_optimization_cases', []))
    if low_opt.intersection(_identities(_unit_manifest(plan, block_index, case_index))):
        if case_index is None or os.environ.get('XLA_FLAGS') != LOW_OPTIMIZATION_XLA_FLAGS:
            raise ValueError('low-optimization case requires its exact fresh-process environment')
    discovered, modules = _discover_modules(plan["discovery"])
    blocks = list(discovered)
    _, indices, total = partition_tier(discovered, modules, plan["index"], plan["count"],
        plan.get("tier", "all"), frozenset(plan.get("heavy_modules", ())), frozenset(plan.get("extended_modules", ())),
        excluded=frozenset(plan.get("excluded_modules", ())), weights=weights)
    if ([_manifest(block) for block in blocks] != plan["manifest"]
            or indices != plan["selected_blocks"] or total != len(plan["manifest"])
            or type(block_index) is not int or block_index not in indices):
        raise ValueError("child rediscovery manifest/index/count differs")
    units, decisions = _isolation_units(blocks, indices, plan['isolate_standard_classes'])
    if (units != plan['execution_units'] or decisions != plan['isolation_decisions']
            or dict(block_index=block_index, case_index=case_index) not in units):
        raise ValueError('child case isolation policy differs from discovery plan')
    # Custom suites/load_tests retain their entire original block. Only an
    # explicitly opted-in plain suite gets one original case with fresh normal
    # module/class/setup/cleanup lifecycle in this process.
    block = blocks[block_index] if case_index is None else _one_case_suite(blocks[block_index], case_index)
    result = unittest.TextTestRunner(verbosity=2, resultclass=_ObservedResult).run(
        unittest.TestSuite([block]))
    receipt = dict(schema="component-block-terminal.v1", plan_sha256=plan_sha256,
        block_index=block_index, case_index=case_index, block_manifest=plan["manifest"][block_index],
        declared_count=_unit_manifest(plan, block_index, case_index)['count'], tests_run=result.testsRun,
        observed_ids=result.observed_ids, failures=len(result.failures), errors=len(result.errors),
        skipped=len(result.skipped), expected_failures=len(result.expectedFailures),
        unexpected_successes=len(result.unexpectedSuccesses), successful=result.wasSuccessful())
    # Only the completed runner writes this receipt. exit0/crash without it
    # cannot pass the parent, nor can a custom run dropping/repeating cases.
    target = Path(receipt_path)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, sort_keys=True) + "\n")
    temporary.replace(target)
    return int(not _valid_receipt(receipt, plan, block_index, case_index))


def run_process_blocks(suite, index, count, *, start_dir, pattern="test_gpu_engine*.py",
                       top_level_dir=None, stream=None, resource_interval_seconds=0,
                       isolate_standard_classes=(), tier="all", heavy=frozenset(), extended=frozenset(),
                       low_optimization_cases=(), excluded=frozenset(), weights_path=None):
    """Optional sequential fresh-exec blocks; default whole-suite API unchanged.

    Discovery is repeated and verified in each fresh sys.executable process.
    Suite run order stays owned by the original custom run method; observed
    case multiplicities/counts must match discovery exactly. Noninspectable or
    nondeterministic discovery fails closed in this optional mode.
    `weights_path` (light tier only) packs the shard by load_light_weights; the
    plan records the table's sha256 and path so each child repacks identically.
    """
    if not math.isfinite(resource_interval_seconds) or resource_interval_seconds < 0:
        raise ValueError("resource interval must be finite and nonnegative")
    if (type(isolate_standard_classes) not in (tuple, list)
            or any(type(name) is not str or not name for name in isolate_standard_classes)):
        raise ValueError('case isolation requires explicit class names')
    classes = sorted(set(isolate_standard_classes))
    stream = sys.stdout if stream is None else stream
    spec = dict(start_dir=str(Path(start_dir).resolve()), pattern=pattern)
    if top_level_dir is not None:
        spec["top_level_dir"] = str(Path(top_level_dir).resolve())
    blocks = list(suite)
    if excluded and tier != "light":
        raise ValueError("nightly exclusions require the light tier")
    weights = weights_sha256 = weights_recorded = None
    if weights_path is not None:
        if tier != "light":
            raise ValueError("duration weights require the light tier")
        table, default, weights_sha256 = load_light_weights(weights_path)
        weights = (table, default)
        resolved = Path(weights_path).resolve()
        try:
            weights_recorded = resolved.relative_to(ROOT).as_posix()
        except ValueError:   # a table outside the checkout (a test fixture) is recorded by its absolute path
            weights_recorded = str(resolved)
    if tier == "all":
        _, indices, _ = partition_suite(suite, index, count)
    else:   # the block modules come from a recording rediscovery, which must describe the same blocks
        rediscovered, modules = _discover_modules(spec)
        if [_manifest(block) for block in rediscovered] != [_manifest(block) for block in blocks]:
            raise ValueError("tiered selection rediscovery differs from the given suite")
        _, indices, _ = partition_tier(suite, modules, index, count, tier, frozenset(heavy), frozenset(extended), excluded=excluded,
            weights=weights)
    if (type(low_optimization_cases) not in (tuple, list)
            or any(type(name) is not str or not name for name in low_optimization_cases)):
        raise ValueError('low optimization requires explicit original case identities')
    low_opt = sorted(set(low_optimization_cases))
    classes = sorted(set(classes).union(name.rsplit('.', 1)[0] for name in low_opt))
    # Preserve the original inspection order for custom discovery blocks.
    units, decisions = _isolation_units(blocks, indices, classes)
    manifests = [_manifest(block) for block in blocks]
    identities = Counter(identity for manifest in manifests for identity in _identities(manifest))
    if any(identities[name] == 0 for name in low_opt):
        raise ValueError('low-optimization case must exist in original discovery')
    plan = dict(schema="component-block-plan.v1", discovery=spec, index=index, count=count,
        selected_blocks=indices, manifest=manifests, low_optimization_cases=low_opt,
        isolate_standard_classes=classes, execution_units=units, isolation_decisions=decisions)
    if tier != "all":
        plan.update(tier=tier, heavy_modules=sorted(heavy), extended_modules=sorted(extended))
    if excluded:
        plan["excluded_modules"] = sorted(excluded)
    if weights is not None:
        plan.update(weights_sha256=weights_sha256, weights_path=weights_recorded)
    for unit in units:
        names = _identities(_unit_manifest(plan, unit['block_index'], unit['case_index']))
        if set(names).intersection(low_opt) and (unit['case_index'] is None or len(names) != 1):
            raise ValueError('low-optimization case requires safe standard-case isolation; custom suites remain unchanged')
    print(json.dumps(dict(case_isolation_decisions=decisions)), file=stream, flush=True)
    environment = dict(os.environ)
    # A fresh interpreter must exercise THIS checkout, not another editable
    # install. Keep existing caller search paths after these explicit roots.
    roots = [str(ROOT / "src"), str(ROOT)]
    if environment.get("PYTHONPATH"):
        roots.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(roots)
    results = []
    with tempfile.TemporaryDirectory(prefix="component-blocks-") as directory:
        folder = Path(directory)
        plan_path = folder / "plan.json"
        plan_path.write_text(json.dumps(plan, sort_keys=True) + "\n")
        for unit in units:
            block_index, case_index = unit['block_index'], unit['case_index']
            target = folder / f"block-{block_index}-case-{case_index}.json"
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                "--_child-plan", str(plan_path), "--_plan-sha256", _digest(plan),
                "--_block-index", str(block_index), "--_receipt", str(target)]
            if case_index is not None:
                command.extend(['--_case-index', str(case_index)])
            use_low_optimization = bool(set(_identities(
                _unit_manifest(plan, block_index, case_index))).intersection(low_opt))
            print(json.dumps(dict(process_block=block_index, case_index=case_index,
                declared_count=_unit_manifest(plan, block_index, case_index)['count'],
                low_optimization=use_low_optimization)),
                file=stream, flush=True)
            child_environment = environment
            if use_low_optimization:
                child_environment = dict(environment, XLA_FLAGS=LOW_OPTIMIZATION_XLA_FLAGS)
            # No os.fork, multiprocessing fork context or preexec_fn after JAX.
            # The child starts a fresh interpreter and independently discovers.
            try:
                returncode = _run_block(command, child_environment,
                    resource_interval_seconds=resource_interval_seconds,
                    block_index=block_index, stream=stream)
            except OSError:
                returncode = None
            try:
                receipt = json.loads(target.read_text())
                valid = _valid_receipt(receipt, plan, block_index, case_index)
            except (OSError, ValueError, TypeError, KeyError):
                receipt, valid = None, False
            counts = {key: receipt.get(key) if type(receipt) is dict else None
                for key in ("tests_run", "skipped", "failures", "errors")}
            results.append(dict(block_index=block_index, case_index=case_index, returncode=returncode,
                valid_terminal_receipt=valid, **counts))
    passed = (len(results) == len(units)
        and [dict(block_index=result['block_index'], case_index=result['case_index']) for result in results] == units
        and all(result["returncode"] == 0 and result["valid_terminal_receipt"] for result in results))
    totals = {key: sum(result[key] for result in results)
        if all(type(result[key]) is int and result[key] >= 0 for result in results) else None
        for key in ("tests_run", "skipped", "failures", "errors")}
    print(json.dumps(dict(process_blocks_terminal=True, passed=passed, selected_blocks=indices,
        execution_units=units, expected_test_cases=sum(plan["manifest"][i]["count"] for i in indices),
        blocks=results, **totals)),
        file=stream, flush=True)
    return int(not passed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--process-blocks", action="store_true",
        help="run each original discovery block in a verified fresh Python process")
    parser.add_argument("--resource-interval-seconds", type=float, default=0,
        help="sample numeric Linux memory/CPU counters during process blocks (0 disables)")
    parser.add_argument('--isolate-standard-class', action='append', default=[],
        help='explicit class whose plain suite cases each get fresh module/class fixtures')
    parser.add_argument("--tier", choices=TIERS, default="all",
        help="all (default) shards every block; light omits the heavy and extended manifests' modules (nightly); heavy runs only the heavy manifest's (on a suitably provisioned runner); extended runs only the extended "
             "manifest's (on push to integration and on demand)")
    parser.add_argument("--heavy-manifest", default=str(HEAVY_MANIFEST), help=argparse.SUPPRESS)
    parser.add_argument("--extended-manifest", default=str(EXTENDED_MANIFEST), help=argparse.SUPPRESS)
    parser.add_argument("--exclude-modules", type=Path, help="nightly light omissions by module")
    parser.add_argument("--weights", type=Path,
        help="light tier only: pack shards longest-first by this measured module-seconds table "
             "(schema gpu-component-light-weights.v1) instead of a stride over discovery order")
    parser.add_argument("--plan-only", action="store_true",
        help="after discovery print one JSON line per shard of --count and a summary line, then exit without running any test")
    parser.add_argument('--low-optimization-case', action='append', default=[],
        help='original case identity to run alone with reduced compiler optimization; never changes test shapes')
    parser.add_argument("--_child-plan", help=argparse.SUPPRESS)
    parser.add_argument("--_plan-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--_block-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument('--_case-index', type=int, help=argparse.SUPPRESS)
    parser.add_argument("--_receipt", help=argparse.SUPPRESS)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if args._child_plan is not None:
        if args._plan_sha256 is None or args._block_index is None or args._receipt is None:
            parser.error("complete private child invocation required")
        return _child(args._child_plan, args._plan_sha256, args._block_index, args._receipt, args._case_index)
    if args.plan_only:
        if args.count is None or args.count <= 0:
            parser.error("--plan-only requires a positive --count")
        if args.process_blocks or args.low_optimization_case:
            parser.error("--plan-only runs no test: it takes neither --process-blocks nor --low-optimization-case")
    elif args.index is None or args.count is None:
        parser.error("--index and --count are required")
    if args.low_optimization_case and not args.process_blocks:
        parser.error('--low-optimization-case requires --process-blocks')
    weights = weights_sha256 = None
    if args.weights is not None:
        if args.tier != "light":
            parser.error("--weights requires the light tier")
        try:
            table, default, weights_sha256 = load_light_weights(args.weights)
        except (OSError, ValueError) as error:
            parser.error(f"--weights {args.weights}: {error}")
        weights = (table, default)
    excluded = frozenset()
    if args.exclude_modules:
        if args.tier != "light":
            parser.error("--exclude-modules requires the light tier")
        entries = json.loads(args.exclude_modules.read_text())
        if (not isinstance(entries, dict) or set(entries) != {"historical", "manual"}
                or any(not isinstance(group, list) for group in entries.values())):
            parser.error("nightly exclusions require historical and manual module lists")
        names = entries["historical"] + entries["manual"]
        if any(type(name) is not str or not name.startswith("test_gpu_engine_") or not name.isidentifier()
               for name in names):
            parser.error("nightly exclusions must be component module names")
        excluded = frozenset(names)
    heavy = frozenset() if args.tier == "all" else load_heavy_modules(args.heavy_manifest)
    extended = frozenset() if args.tier == "all" else load_extended_modules(args.extended_manifest)
    discovered, modules = _discover_modules(dict(start_dir=str(ROOT / "tests"), pattern="test_gpu_engine*.py"))
    if args.plan_only:
        return _print_plan(discovered, modules, args.count, args.tier, heavy, extended, excluded, weights, weights_sha256)
    selected, indices, total = partition_tier(discovered, modules, args.index, args.count, args.tier, heavy, extended, excluded=excluded,
        weights=weights)
    line = {"shard": args.index, "count": args.count, "tier": args.tier,
        "discovery_blocks": total, "selected_blocks": indices,
        "test_cases": selected.countTestCases()}
    if weights is not None:
        line["weights_sha256"] = weights_sha256
    print(json.dumps(line), flush=True)
    if args.process_blocks:
        extra = {} if args.weights is None else dict(weights_path=args.weights)
        return run_process_blocks(discovered, args.index, args.count, start_dir=ROOT / "tests",
            resource_interval_seconds=args.resource_interval_seconds,
            isolate_standard_classes=args.isolate_standard_class, tier=args.tier, heavy=heavy, extended=extended,
            low_optimization_cases=args.low_optimization_case, excluded=excluded, **extra)
    return run_suite(selected)


def _print_plan(discovered, modules, count, tier, heavy, extended, excluded, weights, weights_sha256, *, stream=None):
    """--plan-only: each shard's modules and projected seconds, from the same partition_tier call a run makes. Runs no
    test. Without weights there is nothing to project from, so projected seconds are null. An empty shard (more shards
    than eligible blocks) is listed with no modules and makes the exit status 1, as the real shard would refuse it."""
    stream = sys.stdout if stream is None else stream
    table, default = (None, None) if weights is None else weights
    projected, empty = [], 0
    for shard in range(count):
        try:
            _, indices, _ = partition_tier(discovered, modules, shard, count, tier, heavy, extended, excluded=excluded,
                weights=weights)
        except ValueError as error:
            if "empty component shard" not in str(error):
                raise
            indices, empty = [], empty + 1
        names = [modules[offset] for offset in indices]
        seconds = None if table is None else sum(table.get(name, default) for name in names)
        projected.append(seconds)
        unweighted = len(names) if table is None else sum(name not in table for name in names)
        print(json.dumps({"shard": shard, "count": count, "tier": tier, "modules": names,
            "projected_seconds": seconds, "unweighted_modules": unweighted}), file=stream, flush=True)
    summary = {"plan_summary": True, "count": count, "tier": tier, "weights_sha256": weights_sha256, "empty_shards": empty,
        "max_projected_seconds": None if table is None else max(projected),
        "mean_projected_seconds": None if table is None else round(sum(projected) / count, 1)}
    print(json.dumps(summary), file=stream, flush=True)
    return int(empty > 0)


if __name__ == "__main__":
    raise SystemExit(main())
