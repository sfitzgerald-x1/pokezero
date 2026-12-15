"""Witness helpers for the replay-rule enrolment: the engine step's own rules, revision-invariant sites and wire folds.

Each helper owns its assertion. A witness test is a method decorated with one of the three decorators below. The
decorator registers the test (by its unittest id) with what it witnesses, and wraps it so that the test succeeds
only if the helper's assertion ran to completion inside it. The enrolment test discovers the registered tests,
runs them with the standard unittest runner and compares the roster of discovered witnesses with the roster that
executed successfully, without skips.

kernel_witness(field, scenario=...)
    The test returns `engine_outcome`, the engine step's result on the scenario's inputs (it runs the real step).
    The helper checks the scenario file's digest against KERNEL_WITNESSES, its recorded simulator revision against
    the engine's, and its declared field; requires the field's activation predicate to hold on the recorded
    simulator log (the scenario really exercised this rule); and compares the field's discriminating consequence
    in the engine outcome with the simulator's recorded truth. The engine's registry value for the field must
    equal the scenario's declared value. A scenario recorded for another rule is refused.

kernel_census(field)
    For a rule the admitted format cannot reach. The test returns the census: the admitted source's rows that
    could reach the rule (it must be empty) and the source digest. The helper checks the digest against the
    registered one, so a changed source reopens the question rather than passing silently.

revision_invariant_witness(site, callable)
    The test returns a RevisionInvariantCase. The helper resolves the registered production callable by its
    dotted path and checks the test used that very object; reads both simulator checkouts itself; checks that
    the discriminating case's recorded raw outcomes differ between the revisions while the site's outputs are
    equal to each other and to the independently expected output; and checks the positive control: a change
    in the site's genuine input changes its output to the control's expected value.

wire_fold_witness(site, callable, upstream, upstream_callable, field)
    The test returns a WireFoldCase. The helper resolves both production callables; obtains the upstream's
    decision at each described revision through the real registry records; feeds each decision to the site
    with every other input held fixed; and requires the site's exact expected output for each decision.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, NamedTuple

from pokezero import replay_rules as rr

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / 'tests' / 'fixtures' / 'kernel_witness'
ROOT_VARIABLES = ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT')

# test id -> (kind, key); filled by the decorators at import.
REGISTERED: dict[str, tuple[str, Any]] = {}
# test ids whose helper assertion completed in this process.
EXECUTED: set[str] = set()

# field -> (activation predicate over the recorded simulator log, consequence keys compared with the engine).
# A field's predicate states, from the simulator's own protocol lines, that the rule really fired. Each part
# registers its fields' predicates from its own witness module with register_activation, never by editing this
# file; a field without one cannot be witnessed, and a second registration is refused.
ACTIVATION: dict[str, tuple[Callable[[list[str]], bool], tuple[str, ...]]] = {}
ACTIVATION_OWNER: dict[str, str] = {}    # field -> the module that registered its predicate (register_activation)


class WitnessError(AssertionError):
    pass


def register_activation(field, predicate, consequence_keys):
    """Register a rule's activation predicate and consequence keys, once, from the part's own witness module.

    The predicate takes the recorded simulator log (a list of protocol lines) and states that the rule really
    fired; the keys name the engine consequences compared with the recorded truth. A second registration for the
    same field is refused, so exactly one module owns each field's predicate."""
    if field not in rr.FIELD_NAMES:
        raise WitnessError(f'{field!r} is not a registry field')
    if field in ACTIVATION:
        raise WitnessError(f'{field}: an activation predicate is already registered by {ACTIVATION_OWNER[field]}')
    if not callable(predicate) or type(consequence_keys) is not tuple or not consequence_keys \
            or any(type(k) is not str for k in consequence_keys):
        raise WitnessError(f'{field}: register a callable predicate and a non-empty tuple of consequence keys')
    import inspect
    caller = inspect.stack()[1].frame.f_globals.get('__name__', '?')
    ACTIVATION[field] = (predicate, consequence_keys)
    ACTIVATION_OWNER[field] = caller


def _test_id(case) -> str:
    return case.id()


def _register(kind, key):
    def decorate(method):
        @functools.wraps(method)
        def run(case):
            outcome = method(case)
            _HELPERS[kind](case, key, outcome)
            EXECUTED.add(_test_id(case))
        run.__witness__ = (kind, key)
        return run
    return decorate


# ---- the engine step's own rules -------------------------------------------------------------------------------

def scenario_path(name) -> Path:
    return SCENARIO_DIR / name


def scenario_digest(name) -> str:
    return hashlib.sha256(scenario_path(name).read_bytes()).hexdigest()


def load_scenario(name) -> dict:
    return json.loads(scenario_path(name).read_text())


def kernel_witness(field, scenario):
    """Decorate a test that runs the engine step on a recorded scenario and returns the engine outcome (a dict)."""
    return _register('kernel', (field, scenario))


def _kernel(case, key, engine_outcome):
    field, name = key
    from tests import replay_rule_enrolment as table
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == name):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not bind the scenario {name}')
    _, digest, expected_value = entry
    if scenario_digest(name) != digest:
        raise WitnessError(f'{field}: the scenario {name} does not match its registered digest')
    scenario = load_scenario(name)
    if scenario.get('field') != field:
        raise WitnessError(f'{field}: the scenario {name} was recorded for {scenario.get("field")!r}')
    if scenario.get('revision') != rr.ENGINE_REVISION:
        raise WitnessError(f'{field}: the scenario was recorded at {scenario.get("revision")}, the engine is at '
                           f'{rr.ENGINE_REVISION}')
    if getattr(rr.engine_rules(), field) != expected_value or scenario.get('value') != expected_value:
        raise WitnessError(f'{field}: the registry, the scenario and the map disagree on the value')
    if field not in ACTIVATION:
        raise WitnessError(f'{field}: no activation predicate is registered for this rule')
    activated, keys = ACTIVATION[field]
    if not activated(list(scenario['log'])):
        raise WitnessError(f'{field}: the recorded simulator log does not show this rule firing')
    if not isinstance(engine_outcome, dict):
        raise WitnessError(f'{field}: the witness must return the engine outcome as a dict')
    truth = scenario['outcome']
    for k in keys:
        if k not in engine_outcome or k not in truth:
            raise WitnessError(f'{field}: the consequence {k!r} is missing from the engine outcome or the record')
        if engine_outcome[k] != truth[k]:
            raise WitnessError(f'{field}: the engine gives {k}={engine_outcome[k]!r}, the simulator recorded '
                               f'{truth[k]!r}')


def kernel_census(field):
    """Decorate a test that returns (rows that could reach the rule, sha256 of the admitted source)."""
    return _register('census', field)


def _census(case, field, outcome):
    from tests import replay_rule_enrolment as table
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == 'census'):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not declare a census')
    rows, digest = outcome
    if digest != entry[2]:
        raise WitnessError(f'{field}: the admitted source changed ({digest}); the census must be reviewed again')
    if rows:
        raise WitnessError(f'{field}: the admitted source can reach this rule: {list(rows)[:5]}')


# ---- revision-invariant sites ---------------------------------------------------------------------------------

def resolve(dotted):
    """The object a dotted path names: module.attr[.attr...]."""
    parts = dotted.split('.')
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module('.'.join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return obj
    raise WitnessError(f'cannot resolve {dotted}')


def _module_path(obj):
    module = importlib.import_module(obj.__module__)
    return Path(module.__file__).resolve().relative_to(ROOT).as_posix()


def _site_calls(site, production):
    """True when the site module calls the production callable by name: it imports the callable, or the module
    defining it, and refers to the callable's name."""
    import ast
    tree = ast.parse((ROOT / site).read_text())
    name, module = production.__name__, production.__module__
    imported_name = imported_module = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == name and (node.module or '').split('.')[-1] == module.split('.')[-1]:
                    imported_name = True
                if alias.name == module.split('.')[-1]:
                    imported_module = True
        elif isinstance(node, ast.Import):
            imported_module |= any(alias.name == module for alias in node.names)
    used = any((isinstance(n, ast.Attribute) and n.attr == name) or (isinstance(n, ast.Name) and n.id == name)
               for n in ast.walk(tree))
    return used and (imported_name or imported_module)


def _check_callable(site, dotted, used):
    """The registered production callable, checked by identity: the witness used that very object, and it is
    defined in the site module or called by name from it."""
    production = resolve(dotted)
    if used is not production:
        raise WitnessError(f'the witness used {used!r}, not the registered production callable {dotted}')
    if _module_path(production) != site and not _site_calls(site, production):
        raise WitnessError(f'{dotted} is neither defined in nor called by the site {site}')
    return production


def _same(a, b):
    """Equality for plain values and array-valued outputs (NumPy and JAX arrays, nested tuples, lists, dicts)."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and (hasattr(a, '__array__') or hasattr(b, '__array__')):
        return np.shape(a) == np.shape(b) and bool(np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if type(a) is not type(b) and not (hasattr(a, '_fields') or hasattr(b, '_fields')):
            return False
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _head(root):
    try:
        return subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return None


def simulator_checkouts():
    """{revision: checkout} for the described revisions; both must be present."""
    roots = {}
    for variable in ROOT_VARIABLES:
        root = os.environ.get(variable)
        if root and Path(root).is_dir():
            head = _head(root)
            if head in rr.DESCRIBED_REVISIONS:
                roots[head] = Path(root)
    missing = [r for r in rr.DESCRIBED_REVISIONS if r not in roots]
    if missing:
        raise WitnessError(f'a witness needs a simulator checkout at each described revision; missing {missing}')
    return roots


class RevisionInvariantCase(NamedTuple):
    function: Any                       # the production callable the test used
    record: Callable[[str, Path], tuple]   # (revision, checkout) -> (raw simulator outcome, site input)
    expected: Any                       # the independently expected site output on the discriminating case
    control_input: Any                  # a genuine change to the site's input
    control_expected: Any               # the site output it must produce (different from expected)
    call: Any = None                    # (function, site input) -> output, for a callable taking several arguments
    view: Any = None                    # output -> the part of it the site decides (arrays are compared exactly)


def revision_invariant_witness(site, callable):
    return _register('invariant', (site, callable))


def _invariant(case, key, outcome, roots=None):
    site, dotted = key
    if not isinstance(outcome, RevisionInvariantCase):
        raise WitnessError(f'{site}: the witness must return a RevisionInvariantCase')
    fn = _check_callable(site, dotted, outcome.function)
    call = outcome.call or (lambda f, x: f(x))
    view = outcome.view or (lambda y: y)
    run = lambda x: view(call(fn, copy.deepcopy(x)))
    roots = simulator_checkouts() if roots is None else roots
    recorded = {r: outcome.record(r, roots[r]) for r in rr.DESCRIBED_REVISIONS}
    raws = [recorded[r][0] for r in rr.DESCRIBED_REVISIONS]
    if _same(raws[0], raws[1]):
        raise WitnessError(f'{site}: the case does not discriminate; both simulators recorded the same outcome')
    outputs = [run(recorded[r][1]) for r in rr.DESCRIBED_REVISIONS]
    if not _same(outputs[0], outputs[1]):
        raise WitnessError(f'{site}: the site differs between the revisions')
    if not _same(outputs[0], outcome.expected):
        raise WitnessError(f'{site}: the site gives {outputs[0]!r}, expected {outcome.expected!r}')
    if _same(outcome.control_expected, outcome.expected):
        raise WitnessError(f'{site}: the positive control expects no change')
    control = run(outcome.control_input)
    if not _same(control, outcome.control_expected):
        raise WitnessError(f'{site}: the positive control gives {control!r}, expected {outcome.control_expected!r}')


# ---- wire folds -----------------------------------------------------------------------------------------------

class WireFoldCase(NamedTuple):
    site_function: Any                  # the site's production callable the test used
    upstream_function: Any              # the upstream's production callable the test used
    decide: Callable[[Any, Any], Any]   # (upstream callable, registry record) -> the upstream's decision
    fold: Callable[[Any, Any, Any], Any]  # (site callable, decision, fixed inputs) -> the site's output
    fixed: Any                          # every other input to the site, held fixed
    expected: dict                      # revision -> the site's exact expected output
    view: Any = None                    # output -> the part of it the site decides (arrays are compared exactly)


def wire_fold_witness(site, callable, upstream, upstream_callable, field):
    return _register('wire', (site, callable, upstream, upstream_callable, field))


def _wire(case, key, outcome):
    site, dotted, upstream, upstream_dotted, field = key
    if not isinstance(outcome, WireFoldCase):
        raise WitnessError(f'{site}: the witness must return a WireFoldCase')
    fn = _check_callable(site, dotted, outcome.site_function)
    up = _check_callable(upstream, upstream_dotted, outcome.upstream_function)
    values = {r: getattr(rr.described_rules(r), field) for r in rr.DESCRIBED_REVISIONS}
    if len(set(values.values())) != 2:
        raise WitnessError(f'{field}: the two revisions do not differ')
    decisions = {r: outcome.decide(up, rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS}
    if _same(decisions[rr.DESCRIBED_REVISIONS[0]], decisions[rr.DESCRIBED_REVISIONS[1]]):
        raise WitnessError(f'{upstream}: the upstream decision does not change with the rule')
    view = outcome.view or (lambda y: y)
    for r in rr.DESCRIBED_REVISIONS:
        got = view(outcome.fold(fn, decisions[r], copy.deepcopy(outcome.fixed)))
        if not _same(got, outcome.expected.get(r)):
            raise WitnessError(f'{site}: with the {r[:8]} decision the site gives {got!r}, expected '
                               f'{outcome.expected.get(r)!r}')


_HELPERS = {'kernel': _kernel, 'census': _census, 'invariant': _invariant, 'wire': _wire}


# ---- the roster ----------------------------------------------------------------------------------------------

def registered_witnesses(test_ids):
    """{test id: (kind, key)} for the given test ids that are decorated witnesses (read from the objects)."""
    import unittest
    out = {}
    for test_id in test_ids:
        try:
            suite = unittest.defaultTestLoader.loadTestsFromName(test_id)
        except Exception:
            continue
        for test in _flatten(suite):
            method = getattr(test, test._testMethodName, None)
            marker = getattr(method, '__witness__', None)
            if marker is not None:
                out[test.id()] = marker
    return out


def _flatten(suite):
    for item in suite:
        if hasattr(item, '__iter__'):
            yield from _flatten(item)
        else:
            yield item


def run_roster(test_ids):
    """Run the given witness tests with unittest; (discovered, succeeded without skip, failures)."""
    import unittest
    discovered = registered_witnesses(test_ids)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(t) for t in discovered)
    result = unittest.TestResult()
    before = set(EXECUTED)
    suite.run(result)
    bad = {t.id(): str(e)[-400:] for t, e in result.failures + result.errors}
    skipped = {t.id() for t, _ in result.skipped}
    succeeded = {t for t in discovered if t in EXECUTED and t not in bad and t not in skipped}
    return discovered, succeeded, bad, skipped, EXECUTED - before
