"""Witness helpers for the replay-rule enrolment: the engine step's own rules, revision-invariant sites and wire folds.

A witness test is a method decorated with one of the decorators below. The decorator's arguments are data only:
scenario ids and digests, arguments, expected values, and the names of registered functions and production
callables. Any callable among them, at any depth, is refused. The decorated method's body is never run. The helper
resolves the named functions, invokes them itself, observes the outputs and asserts, and the test succeeds only if
the helper completed.

Registered functions (runners, observations, activation predicates, census queries, input builders and views) are
registered once, from the owning part's own witness module, by kind, field or site, and name. Each must be a
module-level function whose module and qualified name resolve to that very object. A name is bound once and to one
kind: a replacement, or reuse under another kind, is refused. Each registration runs its controls at once. What each
registered function means (that a runner really runs the engine step, that a predicate really recognises the rule)
is reviewed with the part that registers it. The helpers enforce registration and execution.

What these helpers defend against, and what they do not. They catch ordinary mistakes, and tests that are lazy or
mistaken but written through the interface documented here: data in the decorators, functions registered by name.
They do not defend against test code that deliberately manipulates the wrappers the decorators return, the
registries in this module, the import system or the interpreter's state (for example by copying one wrapper's
attributes onto another, editing this module's tables, or replacing modules at run time). Python offers no
protection against such code inside one process. Whether a part's witness code does any of that is judged when that
part is reviewed.

Scenarios live under tests/fixtures/kernel_witness/ and are bound by sha256.
- A kernel scenario: {"field", "value", "revision", "provenance", "inputs": {"args", "kwargs"}, "log", "outcome"}.
  It is recorded from the simulator at the engine's revision.
- An invariance scenario: {"field", "records": {revision: {"provenance", "raw", "inputs"}}}, with one record per
  described revision, each recorded from that revision's simulator.
- An invariance control: {"field", "control": {"provenance", "inputs"}}.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib
import json
from pathlib import Path
import re
from typing import Any, NamedTuple

from pokezero import replay_rules as rr

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / 'tests' / 'fixtures' / 'kernel_witness'
SOURCE_ROOT = ROOT          # admitted sources and census controls are repository paths
KINDS = ('runner', 'observation', 'activation', 'census_query', 'builder', 'view')

# (test id, wrapper) pairs whose kind's helper completed in this process. Only a witness wrapper writes it, with
# itself, after its kind's helper returns; the roster clears its ids before running them, and credits an id only
# when the very wrapper it discovered for that id completed.
EXECUTED: set = set()
# (wrapper, marker) for every wrapper the decorators made, with the marker fixed when the wrapper was made; the
# roster discovers only these, and reads the marker from here, never from the wrapper's attributes.
_WRAPPERS: list = []


class WitnessError(AssertionError):
    pass


class Binding(NamedTuple):
    kind: str
    owner: str          # the field or site the function is bound to
    name: str
    function: Any
    meta: Any           # keys for an observation; the controls' ids for the others


_BINDINGS: dict[tuple[str, str, str], Binding] = {}
_NAME_KIND: dict[str, str] = {}


# ---- identity, data and scenarios ------------------------------------------------------------------------------

def resolve(dotted):
    """The object a dotted path names: module.attr[.attr...]."""
    parts = dotted.split('.')
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module('.'.join(parts[:cut]))
        except ImportError:
            continue
        try:
            for name in parts[cut:]:
                obj = getattr(obj, name)
        except AttributeError:
            break
        return obj
    raise WitnessError(f'cannot resolve {dotted}')


def _identity(function):
    """module.qualname of a module-level function, checked to resolve to the very same object."""
    if not callable(function) or not hasattr(function, '__qualname__') or '<' in function.__qualname__:
        raise WitnessError(f'{function!r} is not a module-level function')
    dotted = f'{function.__module__}.{function.__qualname__}'
    if resolve(dotted) is not function:
        raise WitnessError(f'{dotted} does not resolve to the registered function')
    return dotted


def production(dotted):
    """A production callable by dotted name, checked against its own module and qualified name (not an alias)."""
    if type(dotted) is not str:
        raise WitnessError('a production callable is named by its dotted path')
    obj = resolve(dotted)
    if _identity(obj) != dotted:
        raise WitnessError(f'{dotted} is an alias of {_identity(obj)}; name the callable where it is defined')
    return obj


def _data_only(value, where):
    """Refuse any callable in witness data, recursively."""
    if callable(value):
        raise WitnessError(f'{where}: witness data must not contain a callable ({value!r})')
    if isinstance(value, dict):
        for k, v in value.items():
            _data_only(k, where)
            _data_only(v, where)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for v in value:
            _data_only(v, where)


def scenario_digest(name) -> str:
    return hashlib.sha256((SCENARIO_DIR / name).read_bytes()).hexdigest()


def load_scenario(name, sha256) -> dict:
    if type(name) is not str or type(sha256) is not str:
        raise WitnessError('a scenario is named by id and bound by its sha256')
    path = SCENARIO_DIR / name
    if not path.is_file():
        raise WitnessError(f'the scenario {name} does not exist')
    if scenario_digest(name) != sha256:
        raise WitnessError(f'the scenario {name} does not match its sha256')
    return json.loads(path.read_text())


def _provenance(record, revision, where):
    p = record.get('provenance')
    if not isinstance(p, dict) or p.get('revision') != revision or not p.get('tool'):
        raise WitnessError(f'{where}: the record is not provenanced as recorded from the {revision[:8]} simulator')


# ---- admission and equality --------------------------------------------------------------------------------------
#
# Evidence (expected and observed outputs, recorded outcomes, rows and keys) is admitted by EXACT TYPE, before any
# conversion. The admitted types are:
#   None, bool, int, float, str, list, tuple, dict;
#   numpy.ndarray of exactly that type (no subclass: a masked array, matrix or record array is refused), of one of
#     the admitted dtypes below;
#   the numpy scalar types in NUMPY_SCALAR_TYPES (bool, the signed and unsigned integers, float16/32/64, str).
# Every other type is refused by name, at any depth. The admitted array dtypes are those whose scalar type is in
# NUMPY_SCALAR_TYPES; so long double, complex, bytes, void, object, datetime and timedelta arrays are refused.
#
# The grammar of admitted values, and their canonical forms (two values are equal exactly when their forms are):
#   value    := None | bool | number | str | sequence | mapping | array
#   None     -> ('none',)
#   bool     -> ('bool', b)          bool, numpy.bool_, or a 0-d bool array
#   number   -> ('num', n)           int (not bool) or float (not NaN), a numpy integer or float scalar, or a 0-d
#                                    integer or float array; an int and a float are equal by value
#   str      -> ('str', s)           str, numpy.str_, or a 0-d str array
#   mapping  -> ('map', {(key form, value form)})   keys: str, int or bool (or their numpy scalars), three distinct
#                                    domains, so the key True never equals the key 1
#   array    -> ('nd', shape, kind, elements)       one or more dimensions; kind 'bool', 'num' or 'str'; elements
#                                    in row-major order
#   sequence -> ('nd', shape, kind, elements) when rectangular (every element a scalar of one kind, or every
#                                    element rectangular with one shape and kind); an empty sequence is
#                                    ('nd', (0,), None, ()); otherwise ('seq', element forms)
#
# One extension, for structured upstream decisions (enumerated, fixed here, with no parameter):
#   named tuple -> ('ntuple', ((field, value form), ...))  a class whose only base is tuple and whose _fields name
#                                    every element; every field by name, so it never equals a plain tuple or a mapping
#   JAX array   -> ('jnd', shape, kind, elements)       a concrete jax array (not a tracer), its values as np.asarray
#                                    gives them, with the admitted dtypes only; its own tag, so it never equals a
#                                    numpy array, a sequence or a scalar (a JAX output is compared with JAX, and a
#                                    view converts it before it meets a recorded expectation)
#
# Evidence must also be SUBSTANTIVE: its canonical form contains at least one bool, number or str. A top-level
# array of size 0, an empty or all-empty sequence, an empty mapping and None are not evidence; a shaped empty
# array inside an otherwise substantive record is.

_NUMPY = None


def _np():
    global _NUMPY
    if _NUMPY is None:
        import numpy
        _NUMPY = numpy
    return _NUMPY


def _numpy_scalar_types():
    np = _np()
    return frozenset({np.bool_, np.int8, np.int16, np.int32, np.int64, np.longlong, np.intc, np.intp,
                      np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong, np.uintc, np.uintp,
                      np.float16, np.float32, np.float64, np.str_})


NUMPY_SCALAR_TYPES = None           # filled on first use (numpy is imported lazily)
PY_TYPES = (type(None), bool, int, float, str, list, tuple, dict)


def numpy_scalar_types():
    global NUMPY_SCALAR_TYPES
    if NUMPY_SCALAR_TYPES is None:
        NUMPY_SCALAR_TYPES = _numpy_scalar_types()
    return NUMPY_SCALAR_TYPES


def _unsupported(value, why='is not an admitted evidence type'):
    try:
        shown = f'{value!r:.80}'
    except Exception:                                   # noqa: BLE001 - some refused values cannot even be printed
        shown = '(unprintable)'
    return WitnessError(f'{type(value).__module__}.{type(value).__name__} {shown} {why} '
                        f'(see the admission and equality grammar in replay_rule_witness)')


def _scalar_form(value):
    """The form of an admitted numpy scalar, converted by its exact type (never through .item())."""
    np = _np()
    if type(value) is np.bool_:
        return ('bool', bool(value))
    if issubclass(type(value), np.integer):
        return ('num', int(value))
    if issubclass(type(value), np.floating):
        number = float(value)
        if number != number:
            raise _unsupported(value, 'is NaN, which no recording can match')
        return ('num', number)
    return ('str', str(value))


def _canon(value):
    """The canonical form of an admitted value; anything else is refused by name, before any conversion."""
    kind = type(value)
    if value is None:
        return ('none',)
    if kind is bool:
        return ('bool', value)
    if kind is int:
        return ('num', value)
    if kind is float:
        if value != value:
            raise _unsupported(value, 'is NaN, which no recording can match')
        return ('num', value)
    if kind is str:
        return ('str', value)
    if kind is dict:
        return ('map', frozenset((_key_form(k), _canon(v)) for k, v in value.items()))
    if kind is list or kind is tuple:
        nd = _sequence_nd(value)
        return ('nd',) + nd if nd is not None else ('seq', tuple(_canon(x) for x in value))
    if _is_named_tuple(value):
        # The one grammar extension for structured decisions: every field by name, tagged, so a named tuple never
        # equals a plain tuple or a mapping with the same values.
        return ('ntuple', tuple((name, _canon(getattr(value, name))) for name in kind._fields))
    if _is_jax_array(value):
        return _jax_form(value)
    np = _np()
    if kind is np.ndarray:
        scalar = value.dtype.type
        if scalar not in numpy_scalar_types():
            raise _unsupported(value, f'has dtype {value.dtype}, which is not admitted')
        form = 'bool' if scalar is np.bool_ else 'str' if scalar is np.str_ else 'num'
        if value.ndim == 0:
            return _scalar_form(value[()])
        return ('nd', tuple(value.shape), form, tuple(_scalar_form(x) for x in value.reshape(-1)))
    if kind in numpy_scalar_types():
        return _scalar_form(value)
    raise _unsupported(value)


def _is_named_tuple(value):
    """A named tuple: a class whose only base is tuple, with _fields naming every element."""
    kind = type(value)
    fields = getattr(kind, '_fields', None)
    return (kind.__bases__ == (tuple,) and type(fields) is tuple and len(fields) == len(value)
            and all(type(name) is str for name in fields))


def _is_jax_array(value):
    """A concrete JAX array (jax's ArrayImpl), not a tracer or any other jax object."""
    import sys
    jax = sys.modules.get('jax')
    kind = type(value)
    return (jax is not None and kind.__name__ == 'ArrayImpl' and kind.__module__.split('.')[0] in ('jax', 'jaxlib')
            and isinstance(value, jax.Array))


def _jax_form(value):
    """('jnd', shape, kind, elements): the values np.asarray gives, with the same admitted dtypes as numpy arrays,
    under its own tag, so a JAX array never equals a numpy array, a sequence or a scalar."""
    np = _np()
    array = np.asarray(value)
    scalar = array.dtype.type
    if type(array) is not np.ndarray or scalar not in numpy_scalar_types():
        raise _unsupported(value, f'has dtype {array.dtype}, which is not admitted')
    form = 'bool' if scalar is np.bool_ else 'str' if scalar is np.str_ else 'num'
    return ('jnd', tuple(array.shape), form, tuple(_scalar_form(x) for x in array.reshape(-1)))


def key_types():
    """The exact types admitted as mapping keys: bool and numpy bool; int and the numpy integer types; str and numpy
    str. Floats, None, tuples and every other type are refused as keys by name."""
    np = _np()
    return frozenset({bool, np.bool_,
                      int, np.int8, np.int16, np.int32, np.int64, np.longlong, np.intc, np.intp,
                      np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong, np.uintc, np.uintp,
                      str, np.str_})


def _key_form(key):
    """The one key-admission function: the key's form, by exact type; anything outside key_types() is refused."""
    kind = type(key)
    if kind not in key_types():
        raise _unsupported(key, 'is not an admitted mapping key (str, int or bool)')
    if kind is bool:
        return ('bool', key)
    if kind is str:
        return ('str', key)
    if kind is int:
        return ('num', key)
    return _scalar_form(key)


def _sequence_nd(value):
    """(shape, kind, elements) for a rectangular sequence, or None."""
    if len(value) == 0:
        return ((0,), None, ())
    parts = []
    for item in value:
        form = _canon(item)
        if form[0] in ('bool', 'num', 'str'):
            parts.append(((), form[0], (form,)))
        elif form[0] == 'nd':
            parts.append(form[1:])
        else:
            return None
    if len({p[0] for p in parts}) != 1 or len({p[1] for p in parts}) != 1:
        return None
    return ((len(value),) + parts[0][0], parts[0][1], tuple(e for p in parts for e in p[2]))


def _has_scalar(form):
    tag = form[0]
    if tag in ('bool', 'num', 'str'):
        return True
    if tag in ('nd', 'jnd'):
        return len(form[3]) > 0
    if tag == 'seq':
        return any(_has_scalar(f) for f in form[1])
    if tag == 'ntuple':
        return any(_has_scalar(f) for _, f in form[1])
    if tag == 'map':
        return any(_has_scalar(f) for _, f in form[1])
    return False


def _project(record, keys):
    """The compared keys of a recorded or observed outcome, as one record."""
    return {key: record[key] for key in keys}


def _evidence(value, where):
    """The canonical form of an admitted, substantive value; anything else is refused by name."""
    form = _canon(value)
    if not _has_scalar(form):
        raise WitnessError(f'{where} is empty evidence: no bool, number or str in it ({value!r:.80})')
    return form


def substantive(value):
    """Whether an admitted value holds a bool, number or str (refuses a value outside the grammar)."""
    return _has_scalar(_canon(value))


# The two comparison primitives. Every equality or inequality between evidence values in this module goes through
# them, and each requires both operands to be admitted and substantive (tests check the module mechanically).

def same(a, b, where='evidence'):
    """Whether two pieces of evidence are equal over the grammar above."""
    left, right = _evidence(a, where), _evidence(b, where)
    return left == right


def differs(a, b, where='evidence'):
    """Whether two pieces of evidence differ over the grammar above."""
    left, right = _evidence(a, where), _evidence(b, where)
    return left != right


def _nonempty(value, where, identifying=False):
    """Admit the value and require it to be substantive (a bool, number or str somewhere in its canonical form).
    With identifying, no part of it may be None, an empty string or empty (a row that identifies something)."""
    form = _evidence(value, where)
    if identifying:
        def walk(f):
            tag = f[0]
            if (tag == 'none' or f == ('str', '') or (tag in ('nd', 'jnd') and not f[3])
                    or (tag in ('seq', 'map', 'ntuple') and not f[1])):
                raise WitnessError(f'{where} has an empty part and does not identify anything: {value!r}')
            if tag in ('nd', 'jnd'):
                for e in f[3]:
                    walk(e)
            elif tag == 'ntuple':
                for _, e in f[1]:
                    walk(e)
            elif tag == 'seq':
                for e in f[1]:
                    walk(e)
            elif tag == 'map':
                for k, e in f[1]:
                    walk(k)
                    walk(e)
        walk(form)


def _call(function, inputs):
    """Invoke with a fresh copy of recorded inputs {"args": [...], "kwargs": {...}}; empty inputs are refused."""
    if not isinstance(inputs, dict) or set(inputs) - {'args', 'kwargs'} or not (inputs.get('args') or inputs.get('kwargs')):
        raise WitnessError(f'recorded inputs must be {{"args", "kwargs"}} with something in them, not {inputs!r}')
    inputs = copy.deepcopy(inputs)
    return function(*inputs.get('args', ()), **inputs.get('kwargs', {}))


# ---- registration ----------------------------------------------------------------------------------------------

def _register(kind, owner, name, function, meta):
    if kind not in KINDS or type(owner) is not str or type(name) is not str or not name:
        raise WitnessError('a registration names its kind, its field or site, and its name')
    _identity(function)
    if _NAME_KIND.get(name, kind) != kind:
        raise WitnessError(f'{name} is already bound as a {_NAME_KIND[name]}')
    if (kind, owner, name) in _BINDINGS:
        raise WitnessError(f'{kind} {name} for {owner} is already registered')
    _BINDINGS[(kind, owner, name)] = Binding(kind, owner, name, function, meta)
    _NAME_KIND[name] = kind


def _bound(kind, owner, name):
    binding = _BINDINGS.get((kind, owner, name))
    if binding is None:
        raise WitnessError(f'no {kind} named {name!r} is registered for {owner}')
    return binding


def _field(field):
    if field not in rr.FIELD_NAMES:
        raise WitnessError(f'{field!r} is not a registry field')


def register_runner(field, name, function):
    """An engine entry point for a field's kernel witnesses: it receives the scenario's inputs only."""
    _field(field)
    _register('runner', field, name, function, None)


def register_observation(field, name, function, *, keys, control, control_sha256):
    """Extracts the field's consequences (keys) from a runner's result. The control is a scenario whose recorded
    outcome differs from every witness's on these keys; the helper re-checks that at each witness."""
    _field(field)
    if type(keys) is not tuple or not keys or any(type(k) is not str for k in keys):
        raise WitnessError(f'{field}: an observation names a non-empty tuple of consequence keys')
    control_scenario = load_scenario(control, control_sha256)
    if control_scenario.get('field') != field:
        raise WitnessError(f'{field}: the observation control {control} was recorded for another rule')
    _register('observation', field, name, function, (keys, control, control_sha256))


def register_activation(field, name, predicate, *, activating, activating_sha256, inactive, inactive_sha256):
    """A predicate over a recorded simulator log stating that the rule really fired. Its controls are two recorded
    scenarios of this rule: one where it fires and a near miss where it does not. It must also reject an empty log."""
    _field(field)
    on, off = load_scenario(activating, activating_sha256), load_scenario(inactive, inactive_sha256)
    for label, scenario in (('activating', on), ('inactive', off)):
        if scenario.get('field') != field or not scenario.get('log'):
            raise WitnessError(f'{field}: the {label} control must be a recorded scenario of this rule with a log')
    if predicate(list(on['log'])) is not True:
        raise WitnessError(f'{field}: the predicate does not recognise its activating control')
    if predicate(list(off['log'])) is not False:
        raise WitnessError(f'{field}: the predicate accepts its near-miss control')
    if predicate([]) is not False:
        raise WitnessError(f'{field}: the predicate accepts an empty log')
    _register('activation', field, name, predicate, (activating, inactive))


def register_census_query(field, name, query, *, positive, positive_sha256, expected_row):
    """A census query over an admitted source (parsed JSON) returning the rows that could reach the rule. Its
    positive control is a source that does reach it, and the query must return the expected row there."""
    _field(field)
    _data_only(expected_row, f'{field} census')
    _nonempty(expected_row, f'{field}: the census expected row', identifying=True)
    path = SOURCE_ROOT / positive
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != positive_sha256:
        raise WitnessError(f'{field}: the census positive control {positive} is missing or does not match its sha256')
    rows = list(query(json.loads(path.read_text())))
    if not any(substantive(row) and same(row, expected_row, f'{field}: a census row') for row in rows):
        raise WitnessError(f'{field}: the census query does not find {expected_row!r} in its positive control')
    _register('census_query', field, name, query, (positive,))


def register_builder(site, name, function):
    """(a recorded record's inputs) -> {"args", "kwargs"} for a revision-invariant site's production callable."""
    _register('builder', site, name, function, None)


def register_view(site, name, function):
    """(the site's production output) -> the part of it the site decides. It sees production output only."""
    _register('view', site, name, function, None)


# ---- decorators ------------------------------------------------------------------------------------------------

def _witness(kind, data):
    """The decorator for one kind of witness on its data. The wrapper runs that kind's helper on a fresh copy of the
    validated data and credits the test only when the helper returns; the method's own body is never run."""
    if kind not in _KINDS:
        raise WitnessError(f'{kind!r} is not a witness kind')
    helper, marker_kind, marker_of = _KINDS[kind]
    _data_only(data, f'{kind} witness')
    import inspect
    parameters = set(inspect.signature(helper).parameters)
    if set(data) != parameters:
        raise WitnessError(f'{kind} witness data must give exactly {sorted(parameters)}')
    frozen = copy.deepcopy(data)
    marker = (marker_kind, marker_of(frozen))

    def decorate(method):
        @functools.wraps(method)
        def run(case):
            _KINDS[kind][0](**copy.deepcopy(frozen))
            EXECUTED.add((case.id(), run))
        run.__witness__ = marker                     # informative only; the roster reads _WRAPPERS
        _WRAPPERS.append((run, marker))
        return run
    return decorate


def kernel_witness(field, *, scenario, sha256, runner, observe, activation):
    data = dict(field=field, scenario=scenario, sha256=sha256, runner=runner, observe=observe, activation=activation)
    _data_only(data, f'{field} kernel witness')
    return _witness('kernel', data)


def _kernel(field, scenario, sha256, runner, observe, activation):
    from tests import replay_rule_enrolment as table
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == scenario and entry[1] == sha256):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not bind the scenario {scenario} with this sha256')
    record = load_scenario(scenario, sha256)
    if record.get('field') != field:
        raise WitnessError(f'{field}: the scenario {scenario} was recorded for {record.get("field")!r}')
    _provenance(record, rr.ENGINE_REVISION, f'{field} witness')
    if record.get('revision') != rr.ENGINE_REVISION:
        raise WitnessError(f'{field}: the scenario was recorded at {record.get("revision")}, not the engine revision')
    if not (getattr(rr.engine_rules(), field) == entry[2] == record.get('value')):
        raise WitnessError(f'{field}: the registry, the scenario and the map disagree on the value')
    predicate = _bound('activation', field, activation).function
    if predicate(list(record.get('log') or ())) is not True:
        raise WitnessError(f'{field}: the recorded simulator log does not show this rule firing')
    run = _bound('runner', field, runner).function
    observation = _bound('observation', field, observe)
    keys, control, control_sha = observation.meta
    observed = observation.function(_call(run, record['inputs']))
    truth = record['outcome']
    missing = [key for key in keys if key not in observed or key not in truth]
    if missing:
        raise WitnessError(f'{field}: the engine gives no {missing} or the simulator recorded none')
    seen, recorded = _project(observed, keys), _project(truth, keys)
    if not same(seen, recorded, f'{field}: the consequences'):
        raise WitnessError(f'{field}: the engine gives {seen!r}, the simulator recorded {recorded!r}')
    _observation_control(field, run, observation, [truth], [observed])


def _observation_control(field, run, observation, outcomes, observed_outcomes):
    """The observation's control: the runner reproduces its recorded outcome on every key, present on both sides.
    That recorded outcome must differ on some key from at least one of the given recorded outcomes, and the observed
    control must differ on some key from that same outcome's observation, so a constant runner or extractor fails."""
    keys, control, control_sha = observation.meta
    control_record = load_scenario(control, control_sha)
    control_observed = observation.function(_call(run, control_record['inputs']))
    control_truth = control_record.get('outcome')
    if not isinstance(control_truth, dict) or not isinstance(control_observed, dict):
        raise WitnessError(f'{field}: the observation control needs a recorded and an observed outcome')
    for key in keys:
        if key not in control_observed or key not in control_truth:
            raise WitnessError(f'{field}: the observation control lacks {key} on one side')
    control_seen, control_recorded = _project(control_observed, keys), _project(control_truth, keys)
    if not same(control_seen, control_recorded, f'{field}: the control\'s consequences'):
        raise WitnessError(f'{field}: the observation does not reproduce its control scenario\'s recorded outcome')
    if not any(differs(control_recorded, _project(outcome, keys), f'{field}: the recorded outcomes')
               and differs(control_seen, _project(seen, keys), f'{field}: the observed outcomes')
               for outcome, seen in zip(outcomes, observed_outcomes)):
        raise WitnessError(f'{field}: the observation control does not discriminate from the witness outcome')


def kernel_census(field, *, source, sha256, query):
    data = dict(field=field, source=source, sha256=sha256, query=query)
    _data_only(data, f'{field} census')
    return _witness('census', data)


def _census(field, source, sha256, query):
    from tests import replay_rule_enrolment as table
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == 'census' and entry[1] == source
            and entry[2] == sha256):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not declare this census and source digest')
    path = SOURCE_ROOT / source
    if not path.is_file():
        raise WitnessError(f'{field}: the admitted source {source} does not exist')
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise WitnessError(f'{field}: the admitted source changed; the census must be reviewed again')
    rows = list(_bound('census_query', field, query).function(json.loads(path.read_text())))
    if rows:
        raise WitnessError(f'{field}: the admitted source can reach this rule: {rows[:5]}')


def kernel_coincident(field, *, cases, controls, runner, observe, proof, proof_sha256, sources, admitted_format):
    """A rule whose consequences coincide at both revisions on the admitted format (only for COINCIDENT_FIELDS).

    cases and controls are ((scenario, sha256), ...). Each scenario is {"field", "inputs", "records": {revision:
    {"provenance", "outcome"}}}, recorded from each revision's simulator on the same inputs. sources is
    {revision: {path in that checkout: sha256}}, the files the proof reasons from. admitted_format is {"id",
    "source", "sha256"}: the format's definition file in the engine revision's checkout, which names the id."""
    data = dict(field=field, cases=tuple(tuple(c) for c in cases), controls=tuple(tuple(c) for c in controls),
                runner=runner, observe=observe, proof=proof, proof_sha256=proof_sha256, sources=sources,
                admitted_format=admitted_format)
    _data_only(data, f'{field} coincident witness')
    return _witness('coincident', data)


def _checkout(revision):
    """The simulator checkout at this revision, from the two root variables; a missing one fails."""
    import os
    import subprocess
    for variable in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT'):
        root = os.environ.get(variable)
        if root and Path(root).is_dir():
            try:
                head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                                      text=True, timeout=60).stdout.strip()
            except Exception:
                continue
            if head == revision:
                return Path(root)
    raise WitnessError(f'no simulator checkout at {revision[:8]}: both checkouts are required')


def _file_digest(path):
    if not path.is_file():
        raise WitnessError(f'{path.name} does not exist')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _both_records(name, sha256, where):
    record = load_scenario(name, sha256)
    records = record.get('records') or {}
    if set(records) != set(rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{where}: {name} must hold one recording per described revision')
    for revision, entry in records.items():
        _provenance(entry, revision, f'{where} {name}')
    return record


def _coincident(field, cases, controls, runner, observe, proof, proof_sha256, sources, admitted_format):
    from tests import replay_rule_enrolment as table
    if field not in tuple(getattr(table, 'COINCIDENT_FIELDS', ())):
        raise WitnessError(f'{field}: a coincident disposition is allowed only for COINCIDENT_FIELDS')
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == 'coincident' and entry[1] == proof
            and entry[2] == proof_sha256):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not bind this proof and its sha256')
    # (iv) the proof, the simulator sources it reasons from in both checkouts, and the admitted format.
    if _file_digest(SOURCE_ROOT / proof) != proof_sha256:
        raise WitnessError(f'{field}: the proof changed; it must be reviewed again')
    if set(sources) != set(rr.DESCRIBED_REVISIONS) or not all(sources[r] for r in rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{field}: the proof\'s simulator sources must be bound in both checkouts')
    for revision in rr.DESCRIBED_REVISIONS:
        root = _checkout(revision)
        for path, digest in sources[revision].items():
            if _file_digest(root / path) != digest:
                raise WitnessError(f'{field}: {path} changed at {revision[:8]}; the proof must be reviewed again')
    if set(admitted_format) != {'id', 'source', 'sha256'}:
        raise WitnessError(f'{field}: the admitted format is {{"id", "source", "sha256"}}')
    if admitted_format['id'] != getattr(table, 'ADMITTED_FORMAT', None):
        raise WitnessError(f'{field}: {admitted_format["id"]!r} is not the admitted format')
    format_file = _checkout(rr.ENGINE_REVISION) / admitted_format['source']
    if _file_digest(format_file) != admitted_format['sha256']:
        raise WitnessError(f'{field}: the admitted format\'s definition changed')
    if admitted_format['id'] not in _defined_format_ids(format_file.read_text()):
        raise WitnessError(f'{field}: the admitted format {admitted_format["id"]} is not defined there')
    if not cases or not controls:
        raise WitnessError(f'{field}: a coincident disposition needs registered cases and controls')
    run = _bound('runner', field, runner).function
    observation = _bound('observation', field, observe)
    keys = observation.meta[0]
    successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
    successor_outcomes, observed_outcomes = [], []
    for name, sha in cases:
        record = _both_records(name, sha, field)
        if record.get('field') != field:
            raise WitnessError(f'{field}: the case {name} was recorded for {record.get("field")!r}')
        outcomes = {r: record['records'][r].get('outcome') for r in rr.DESCRIBED_REVISIONS}
        if not all(isinstance(outcomes[r], dict) for r in rr.DESCRIBED_REVISIONS):
            raise WitnessError(f'{field}: the case {name} needs a recorded outcome at both revisions')
        successor_outcomes.append(outcomes[successor])
        # (i) the engine step reproduces the successor simulator's recording.
        observed = observation.function(_call(run, record['inputs']))
        observed_outcomes.append(observed)
        missing = [key for key in keys if key not in observed or any(key not in outcomes[r] for r in outcomes)]
        if missing:
            raise WitnessError(f'{field}: on {name} the engine or a recording gives no {missing}')
        seen = _project(observed, keys)
        recorded = {r: _project(outcomes[r], keys) for r in rr.DESCRIBED_REVISIONS}
        if not same(seen, recorded[successor], f'{field}: the consequences on {name}'):
            raise WitnessError(f'{field}: on {name} the engine gives {seen!r}, the {successor[:8]} simulator '
                               f'recorded {recorded[successor]!r}')
        # (ii) both simulators' recordings coincide on the rule's consequences.
        if not same(recorded[rr.CHAMPION_REVISION], recorded[successor], f'{field}: the recordings of {name}'):
            raise WitnessError(f'{field}: on {name} the two simulators differ')
    # The observation's own control runs as for any kernel witness.
    _observation_control(field, run, observation, successor_outcomes, observed_outcomes)
    # (iii) the same comparison sees a difference on cases that differ for other rules: every key on both sides,
    # then a real inequality.
    for name, sha in controls:
        record = _both_records(name, sha, field)
        if record.get('field') in (None, field) or record.get('field') not in rr.FIELD_NAMES:
            raise WitnessError(f'{field}: the control {name} must be recorded for another rule')
        outcomes = {r: record['records'][r].get('outcome') for r in rr.DESCRIBED_REVISIONS}
        if not all(isinstance(outcomes[r], dict) and all(key in outcomes[r] for key in keys)
                   for r in rr.DESCRIBED_REVISIONS):
            raise WitnessError(f'{field}: the control {name} lacks a compared key at one revision')
        if not differs(_project(outcomes[rr.CHAMPION_REVISION], keys), _project(outcomes[successor], keys),
                       f'{field}: the control {name}\'s recordings'):
            raise WitnessError(f'{field}: the comparison does not flag the control {name}')


def _defined_format_ids(text):
    """The ids of the formats a definition file names: each name reduced as the simulator does (lower case, letters
    and digits only)."""
    return {re.sub(r'[^a-z0-9]', '', name.lower()) for name in re.findall(r'\bname:\s*["\']([^"\']+)["\']', text)}


def revision_invariant_witness(site, *, callable, scenario, sha256, build, view, expected, control, control_sha256,
                               control_expected):
    data = dict(site=site, callable=callable, scenario=scenario, sha256=sha256, build=build, view=view,
                expected=expected, control=control, control_sha256=control_sha256, control_expected=control_expected)
    _data_only(data, f'{site} revision-invariant witness')
    return _witness('invariant', data)


def _module_path(obj):
    module = importlib.import_module(obj.__module__)
    return Path(module.__file__).resolve().relative_to(ROOT).as_posix()


def _invariant(site, callable, scenario, sha256, build, view, expected, control, control_sha256, control_expected):
    _nonempty(expected, f'{site}: the expected output')
    _nonempty(control_expected, f'{site}: the positive control\'s expected output')
    fn = production(callable)
    if _module_path(fn) != site:
        raise WitnessError(f'{callable} is defined in {_module_path(fn)}, not in the site {site}')
    builder = _bound('builder', site, build).function
    viewer = _bound('view', site, view).function
    from tests import replay_rule_enrolment as table
    fields = [f for f, s in getattr(table, 'REVISION_INVARIANT_ROWS', ()) if s == site]
    if len(fields) != 1:
        raise WitnessError(f'{site}: not exactly one registered revision-invariant row names this site')
    record = load_scenario(scenario, sha256)
    if record.get('field') != fields[0]:
        raise WitnessError(f'{site}: the scenario {scenario} is not recorded for the registered field {fields[0]}')
    records = record.get('records') or {}
    if set(records) != set(rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{site}: the scenario must hold one record per described revision')
    for revision, entry in records.items():
        _provenance(entry, revision, f'{site} record')
        if 'raw' not in entry or entry['raw'] is None:
            raise WitnessError(f'{site}: the {revision[:8]} record has no raw simulator outcome')
    raws = [records[r]['raw'] for r in rr.DESCRIBED_REVISIONS]
    if not differs(raws[0], raws[1], f'{site}: the recorded simulator outcomes'):
        raise WitnessError(f'{site}: the recorded simulator outcomes do not discriminate the revisions')
    outputs = [viewer(_call(fn, builder(copy.deepcopy(records[r]['inputs'])))) for r in rr.DESCRIBED_REVISIONS]
    for r, output in zip(rr.DESCRIBED_REVISIONS, outputs):
        _nonempty(output, f'{site}: the site\'s output at {r[:8]}')
    if not same(outputs[0], outputs[1], f'{site}: the site\'s outputs'):
        raise WitnessError(f'{site}: the site differs between the revisions')
    if not same(outputs[0], expected, f'{site}: the site\'s output'):
        raise WitnessError(f'{site}: the site gives {outputs[0]!r}, expected {expected!r}')
    control_file = load_scenario(control, control_sha256)
    if control_file.get('field') != fields[0]:
        raise WitnessError(f'{site}: the control {control} is not recorded for the registered field {fields[0]}')
    control_record = control_file.get('control') or {}
    if not isinstance(control_record.get('provenance'), dict) or not control_record['provenance'].get('tool'):
        raise WitnessError(f'{site}: the control is not bound to recorded evidence')
    if same(control_expected, expected, f'{site}: the expected outputs'):
        raise WitnessError(f'{site}: the positive control expects no change')
    got = viewer(_call(fn, builder(copy.deepcopy(control_record['inputs']))))
    _nonempty(got, f'{site}: the positive control\'s output')
    if not same(got, control_expected, f'{site}: the positive control\'s output'):
        raise WitnessError(f'{site}: the positive control gives {got!r}, expected {control_expected!r}')


def wire_fold_witness(site, *, callable, upstream, upstream_callable, field, decision, view, expected, args=(),
                      kwargs=None, upstream_args=(), upstream_kwargs=None, rules_kwarg='rules',
                      scenario=None, sha256=None, build=None):
    data = dict(site=site, callable=callable, upstream=upstream, upstream_callable=upstream_callable, field=field,
                decision=decision, view=view, expected=expected, args=tuple(args), kwargs=dict(kwargs or {}),
                upstream_args=tuple(upstream_args), upstream_kwargs=dict(upstream_kwargs or {}),
                rules_kwarg=rules_kwarg)
    end_to_end = build is not None
    if end_to_end:
        # End to end, for a RAISING_WIRE_ROWS row only: the site's own entry runs on each revision's recorded input,
        # which carries the revision; the decision flows to it internally. No decision slot, no fixed or upstream
        # inputs.
        data = dict(data, scenario=scenario, sha256=sha256, build=build)
    _data_only(data, f'{site} wire-fold witness')
    return _witness('wire_end_to_end' if end_to_end else 'wire', data)


def _reached(code, rules_kwarg, record, call):
    """Run call() and observe every entry into `code`. Returns (output, entries) or raises with the entries attached:
    entries is [(frame, received this record)] in entry order."""
    import sys
    entries = []

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is code:
            entries.append((frame, frame.f_locals.get(rules_kwarg) is record))

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        return call(), entries
    except Exception as error:                           # noqa: BLE001 - the consequence under test
        error.__witness_entries__ = entries
        raise
    finally:
        sys.setprofile(previous)


def _refusing_frame(error, code):
    """The innermost traceback frame of `code` the error passed through, or None."""
    found, tb = None, error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is code:
            found = tb.tb_frame
        tb = tb.tb_next
    return found


def _wire_end_to_end(site, callable, upstream, upstream_callable, field, decision, view, expected, args, kwargs,
                     upstream_args, upstream_kwargs, rules_kwarg, scenario, sha256, build):
    from tests import replay_rule_enrolment as table
    if (field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ())):
        raise WitnessError(f'{site}: the end-to-end form is allowed only for a row in RAISING_WIRE_ROWS')
    fn, up = production(callable), production(upstream_callable)
    if _module_path(fn) != site or _module_path(up) != upstream:
        raise WitnessError(f'{site}: the site and upstream callables must be defined in the site and upstream modules')
    viewer = _bound('view', site, view).function
    builder = _bound('builder', site, build).function
    if type(rules_kwarg) is not str or not rules_kwarg.isidentifier():
        raise WitnessError(f'{site}: the upstream\'s rules keyword is named by an identifier')
    if decision is not None or args or kwargs or upstream_args or upstream_kwargs:
        raise WitnessError(f'{site}: the end-to-end form takes no decision slot and no fixed or upstream inputs')
    recording = load_scenario(scenario, sha256)
    if recording.get('field') != field:
        raise WitnessError(f'{site}: the scenario {scenario} was recorded for {recording.get("field")!r}')
    records = recording.get('records') or {}
    if set(records) != set(rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{site}: the scenario must hold one recorded input per described revision')
    for revision, entry in records.items():
        _provenance(entry, revision, f'{site} record')
    if set(expected) != set(rr.DESCRIBED_REVISIONS) or same(*(expected[r] for r in rr.DESCRIBED_REVISIONS),
                                                             where=f'{site}: the expected outputs'):
        raise WitnessError(f'{site}: expected outputs must give both revisions, and they must differ')
    refusals = _refusal_at_successor_only(site, expected)
    for r in rr.DESCRIBED_REVISIONS:
        if refusals[r] is None:
            _nonempty(expected[r], f'{site}: the expected output at {r[:8]}')
    for r in rr.DESCRIBED_REVISIONS:
        record = rr.described_rules(r)
        _nonempty(records[r].get('inputs'), f'{site}: the recorded input at {r[:8]}')
        built = builder(copy.deepcopy(records[r]['inputs']))
        if not isinstance(built, dict) or not (built.get('args') or built.get('kwargs')):
            raise WitnessError(f'{site}: the builder gives no input at {r[:8]}')
        a, kw = list(built.get('args', ())), dict(built.get('kwargs', {}))
        raised = None
        try:
            # The upstream must be entered with this revision's registry record itself (the same object).
            output, entries = _reached(up.__code__, rules_kwarg, record, lambda: fn(*a, **kw))
        except Exception as error:                       # noqa: BLE001 - the consequence under test
            entries, raised = getattr(error, '__witness_entries__', []), error
        # Every entry into the upstream on this path received this revision's record, and there was at least one.
        if not entries or not all(ok for _, ok in entries):
            raise WitnessError(f'{site}: at {r[:8]} the site path does not reach {upstream_callable} with that '
                               f'revision\'s record on every call')
        if refusals[r] is not None:
            # Only a refusal raised inside the upstream qualifies, by the very invocation observed entering with this
            # revision's record; the upstream's refusal ends the site's path here.
            if raised is None:
                raise WitnessError(f'{site}: at {r[:8]} the path returns, expected the upstream\'s refusal')
            frame = _refusing_frame(raised, up.__code__)
            if frame is None or not any(f is frame and ok for f, ok in entries):
                raise WitnessError(f'{site}: at {r[:8]} the refusal was not raised by an upstream call that received '
                                   f'this revision\'s record') from raised
            _check_refusal(site, r, raised, refusals[r], up.__code__)
        elif raised is not None:
            raise WitnessError(f'{site}: at {r[:8]} the path raises {type(raised).__name__}: {raised}, where a '
                               f'value is expected') from raised
        else:
            got = viewer(output)                         # the view runs outside the production call
            _nonempty(got, f'{site}: the site\'s output at {r[:8]}')
            if not same(got, expected[r], f'{site}: the site\'s output at {r[:8]}'):
                raise WitnessError(f'{site}: at {r[:8]} the site gives {got!r}, expected {expected[r]!r}')


def _refusal_at_successor_only(site, expected):
    """{revision: (exception type, reason) or None}; a refusal is allowed only at the successor, with a value at the
    champion's revision."""
    refusals = {r: _refusal_expected(expected[r]) for r in rr.DESCRIBED_REVISIONS}
    successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
    if refusals[successor] is None or refusals[rr.CHAMPION_REVISION] is not None:
        raise WitnessError(f'{site}: a named refusal is expected at the successor revision, with a value at the '
                           f'champion revision')
    return refusals


def _raised_in(error, code):
    tb = error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is code:
            return True
        tb = tb.tb_next
    return False


def _check_refusal(site, revision, error, refusal, code):
    error_type, reason = refusal
    if not _raised_in(error, code):
        raise WitnessError(f'{site}: at {revision[:8]} the refusal {type(error).__name__}: {error} was not raised by '
                           f'the upstream') from error
    if type(error) is not error_type or not same(str(error) or None, reason, f'{site}: the refusal reason'):
        raise WitnessError(f'{site}: at {revision[:8]} the path raises {type(error).__name__}: {error}, expected '
                           f'{error_type.__name__}: {reason}') from error


def _wire(site, callable, upstream, upstream_callable, field, decision, view, expected, args, kwargs, upstream_args,
          upstream_kwargs, rules_kwarg='rules'):
    fn, up = production(callable), production(upstream_callable)
    if _module_path(fn) != site or _module_path(up) != upstream:
        raise WitnessError(f'{site}: the site and upstream callables must be defined in the site and upstream modules')
    viewer = _bound('view', site, view).function
    if type(rules_kwarg) is not str or not rules_kwarg.isidentifier():
        raise WitnessError(f'{upstream}: the rules keyword is named by an identifier')
    if rules_kwarg in upstream_kwargs:
        raise WitnessError(f'{upstream}: "{rules_kwarg}" is reserved for the registry record')
    if type(decision) is str and decision in kwargs or type(decision) is int and not 0 <= decision <= len(args):
        raise WitnessError(f'{site}: the decision slot {decision!r} conflicts with the fixed arguments')
    if type(decision) not in (str, int):
        raise WitnessError(f'{site}: the decision slot is an argument name or index')
    if set(expected) != set(rr.DESCRIBED_REVISIONS) or same(*(expected[r] for r in rr.DESCRIBED_REVISIONS),
                                                             where=f'{site}: the expected outputs'):
        raise WitnessError(f'{site}: expected outputs must give both revisions, and they must differ')
    refusals = {r: _refusal_expected(expected[r]) for r in rr.DESCRIBED_REVISIONS}
    for r in rr.DESCRIBED_REVISIONS:
        if refusals[r] is None:
            _nonempty(expected[r], f'{site}: the expected output at {r[:8]}')
    if any(refusals.values()):
        from tests import replay_rule_enrolment as table
        if (field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ())):
            raise WitnessError(f'{site}: an expected refusal is allowed only for a row in RAISING_WIRE_ROWS')
        refusals = _refusal_at_successor_only(site, expected)
    observed = {}
    for r in rr.DESCRIBED_REVISIONS:
        # The real upstream with this revision's record. Only the upstream's own refusal can be the consequence at
        # a revision, and it ends the path there: the site is not called. Otherwise the site runs with the decision
        # in its slot and every other input fixed, and the view reads its output; an exception from either is an
        # error, never a refusal.
        try:
            made = up(*copy.deepcopy(upstream_args), **{rules_kwarg: rr.described_rules(r)},
                      **copy.deepcopy(upstream_kwargs))
        except Exception as error:                       # noqa: BLE001 - the consequence under test
            if refusals[r] is None:
                raise WitnessError(f'{site}: at {r[:8]} the upstream raises {type(error).__name__}: {error}, where a '
                                   f'value is expected') from error
            _check_refusal(site, r, error, refusals[r], up.__code__)
            observed[r] = ('raised', error, None)
            continue
        if refusals[r] is not None:
            raise WitnessError(f'{site}: at {r[:8]} the upstream returns {made!r}, expected its refusal')
        a, kw = list(copy.deepcopy(args)), copy.deepcopy(kwargs)
        if type(decision) is int:
            a.insert(decision, made)
        else:
            kw[decision] = made
        got = viewer(fn(*a, **kw))
        _nonempty(got, f'{site}: the site\'s output at {r[:8]}')
        observed[r] = ('value', made, got)
    values = [observed[r][1] for r in rr.DESCRIBED_REVISIONS if observed[r][0] == 'value']
    if len(values) == 2 and same(*values, where=f'{upstream}: the upstream decisions'):
        raise WitnessError(f'{upstream}: the upstream decision does not change with the rule')
    for r in rr.DESCRIBED_REVISIONS:
        kind, made, got = observed[r]
        if kind == 'value' and not same(got, expected[r], f'{site}: the site\'s output at {r[:8]}'):
            raise WitnessError(f'{site}: with the {r[:8]} decision the site gives {got!r}, expected {expected[r]!r}')
    outputs = [observed[r][2] for r in rr.DESCRIBED_REVISIONS if observed[r][0] == 'value']
    if len(outputs) == 2 and same(*outputs, where=f'{site}: the site\'s outputs'):
        raise WitnessError(f'{site}: the site gives the same output at both revisions')


def _refusal_expected(value):
    """(exception type, exact reason) for an expected {'raises': dotted type, 'match': the exact reason}, or None."""
    if not (isinstance(value, dict) and 'raises' in value):
        return None
    if set(value) != {'raises', 'match'} or type(value['raises']) is not str or type(value['match']) is not str \
            or not value['match']:
        raise WitnessError("an expected refusal is {'raises': dotted exception type, 'match': its named reason}")
    error_type = resolve(value['raises'])
    if not (isinstance(error_type, type) and issubclass(error_type, Exception)):
        raise WitnessError(f"{value['raises']} is not an exception type")
    return error_type, value['match']


# ---- the roster ------------------------------------------------------------------------------------------------

def _flatten(suite):
    for item in suite:
        if hasattr(item, '__iter__'):
            yield from _flatten(item)
        else:
            yield item


def _discover(test_ids):
    """{test id: (wrapper, marker)} for the given ids whose method is a wrapper the decorators made, with the marker
    recorded when that wrapper was made."""
    import unittest
    out = {}
    for test_id in test_ids:
        try:
            suite = unittest.defaultTestLoader.loadTestsFromName(test_id)
        except Exception:
            continue
        for test in _flatten(suite):
            method = getattr(test, test._testMethodName, None)
            function = getattr(method, '__func__', method)
            for wrapper, marker in _WRAPPERS:
                if function is wrapper:
                    out[test.id()] = (wrapper, marker)
                    break
    return out


def registered_witnesses(test_ids):
    """{test id: (kind, key)} for the given ids that are decorated witnesses; the marker is the one recorded when
    the wrapper was made."""
    return {test_id: marker for test_id, (_, marker) in _discover(test_ids).items()}


def run_roster(test_ids):
    """Run the listed witnesses afresh with unittest. Returns (discovered, succeeded, problems): succeeded holds the
    ids whose helper completed in this run with no failure, error, skip, expected failure or unexpected success."""
    import unittest
    listed = list(test_ids)
    problems = {}
    if len(set(listed)) != len(listed):
        problems['duplicates'] = sorted({t for t in listed if listed.count(t) > 1})
    found = _discover(sorted(set(listed)))
    discovered = {test_id: marker for test_id, (_, marker) in found.items()}
    for entry in [e for e in EXECUTED if e[0] in found]:
        EXECUTED.discard(entry)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(t) for t in sorted(discovered))
    result = unittest.TestResult()
    suite.run(result)
    for label, items in (('failures', result.failures), ('errors', result.errors), ('skipped', result.skipped),
                         ('expected_failures', result.expectedFailures)):
        if items:
            problems[label] = {t.id(): str(e)[-300:] for t, e in items}
    if result.unexpectedSuccesses:
        problems['unexpected_successes'] = sorted(t.id() for t in result.unexpectedSuccesses)
    bad = set()
    for label in ('failures', 'errors', 'skipped', 'expected_failures'):
        bad |= set(problems.get(label, {}))
    bad |= set(problems.get('unexpected_successes', ()))
    # Credit only when the very wrapper discovered for an id completed for that id in this run.
    succeeded = {t for t, (wrapper, _) in found.items() if (t, wrapper) in EXECUTED and t not in bad}
    return discovered, succeeded, problems


# kind -> (helper, the kind the enrolment reads from the marker, the marker's key from the data)
_KINDS = {
    'kernel': (_kernel, 'kernel', lambda d: (d['field'], d['scenario'])),
    'census': (_census, 'census', lambda d: (d['field'], d['source'])),
    'coincident': (_coincident, 'coincident', lambda d: (d['field'], d['proof'])),
    'invariant': (_invariant, 'invariant', lambda d: (d['site'], d['callable'])),
    'wire': (_wire, 'wire', lambda d: (d['site'], d['callable'], d['upstream'], d['upstream_callable'], d['field'])),
    'wire_end_to_end': (_wire_end_to_end, 'wire',
                        lambda d: (d['site'], d['callable'], d['upstream'], d['upstream_callable'], d['field'])),
}
