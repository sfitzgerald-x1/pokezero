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
import dataclasses
import functools
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import re
import sys
from types import MappingProxyType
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
    try:
        frozen = copy.deepcopy(data)
    except TypeError as error:
        raise WitnessError(f'{kind} witness data cannot be frozen (unpinned MappingProxyType or non-data object): '
                           f'{error}') from error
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


def _run_invariant_core(site, fn, builder, viewer, field, records, expected, control, control_sha256, control_expected,
                        keys=None):
    """Shared invariant execution for revision_invariant_witness and revision_invariant_projection_witness."""
    project = (lambda v: _project(v, keys)) if keys is not None else (lambda v: v)
    outputs = [viewer(_call(fn, builder(copy.deepcopy(records[r]['inputs'])))) for r in rr.DESCRIBED_REVISIONS]
    projected = []
    for r, output in zip(rr.DESCRIBED_REVISIONS, outputs):
        if keys is not None:
            missing = [k for k in keys if not isinstance(output, dict) or k not in output]
            if missing:
                raise WitnessError(f'{site}: the site\'s output at {r[:8]} lacks projected keys {missing}')
        val = project(output)
        _nonempty(val, f'{site}: the site\'s output at {r[:8]}')
        projected.append(val)
    if keys is not None:
        exp_missing = [k for k in keys if not isinstance(expected, dict) or k not in expected]
        ctrl_missing = [k for k in keys if not isinstance(control_expected, dict) or k not in control_expected]
        if exp_missing or ctrl_missing:
            raise WitnessError(f'{site}: expected outputs must carry all projected keys {keys}')
    exp_proj = project(expected)
    ctrl_exp_proj = project(control_expected)
    if not same(projected[0], projected[1], f'{site}: the site\'s outputs'):
        raise WitnessError(f'{site}: the site differs between the revisions')
    if not same(projected[0], exp_proj, f'{site}: the site\'s output'):
        raise WitnessError(f'{site}: the site gives {projected[0]!r}, expected {exp_proj!r}')
    control_file = load_scenario(control, control_sha256)
    if control_file.get('field') != field:
        raise WitnessError(f'{site}: the control {control} is not recorded for the registered field {field}')
    control_record = control_file.get('control') or {}
    if not isinstance(control_record.get('provenance'), dict) or not control_record['provenance'].get('tool'):
        raise WitnessError(f'{site}: the control is not bound to recorded evidence')
    if not differs(ctrl_exp_proj, exp_proj, f'{site}: the expected outputs'):
        raise WitnessError(f'{site}: the positive control expects no change')
    got = viewer(_call(fn, builder(copy.deepcopy(control_record['inputs']))))
    if keys is not None:
        missing = [k for k in keys if not isinstance(got, dict) or k not in got]
        if missing:
            raise WitnessError(f'{site}: the positive control\'s output lacks projected keys {missing}')
    got_proj = project(got)
    _nonempty(got_proj, f'{site}: the positive control\'s output')
    if not same(got_proj, ctrl_exp_proj, f'{site}: the positive control\'s output'):
        raise WitnessError(f'{site}: the positive control gives {got_proj!r}, expected {ctrl_exp_proj!r}')
    if not differs(got_proj, projected[0], f'{site}: the positive control\'s discrimination'):
        raise WitnessError(f'{site}: the positive control does not change the site\'s output')
    return projected[0]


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
    _run_invariant_core(site, fn, builder, viewer, fields[0], records, expected, control, control_sha256,
                        control_expected)


PROJECTION_KEYS = ('counts', 'skipped', 'refunded', 'pending')
HIDDEN_SLEEP_KEYS = ('time', 'skippedTime')


def revision_invariant_projection_witness(site, *, field, callable, scenario, sha256, build, view, expected,
                                          control, control_sha256, control_expected):
    data = dict(site=site, field=field, callable=callable, scenario=scenario, sha256=sha256, build=build, view=view,
                expected=expected, control=control, control_sha256=control_sha256, control_expected=control_expected)
    _data_only(data, f'{site} revision-invariant projection witness')
    return _witness('invariant_projection', data)


def _any_true_or_positive(value):
    """Whether an admitted scalar or array holds True or a positive number (for active `use` flags)."""
    form = _canon(value)
    tag = form[0]
    if tag == 'bool':
        return form[1] is True
    if tag == 'num':
        return form[1] > 0
    if tag in ('nd', 'jnd'):
        return any((e[0] == 'bool' and e[1] is True) or (e[0] == 'num' and e[1] > 0) for e in form[3])
    if tag == 'seq':
        return any(_any_true_or_positive(x) for x in value)
    return False


def _positive_number(value):
    """Whether an admitted scalar or container holds at least one positive number (a nonzero skipped run)."""
    form = _canon(value)
    tag = form[0]
    if tag == 'num':
        return form[1] > 0
    if tag in ('nd', 'jnd'):
        return any(e[0] == 'num' and e[1] > 0 for e in form[3])
    if tag == 'seq':
        return any(_positive_number(x) for x in value)
    if tag == 'map':
        return any(_positive_number(v) for v in value.values())
    if tag == 'ntuple':
        return any(_positive_number(x) for x in value)
    return False


def _invariant_projection(site, field, callable, scenario, sha256, build, view, expected,
                          control, control_sha256, control_expected):
    from tests import replay_rule_enrolment as table
    if (field, site) not in tuple(getattr(table, 'REVISION_INVARIANT_PROJECTION_ROWS', ())):
        raise WitnessError(f'{site}: not a registered revision-invariant projection row for {field}')
    _nonempty(expected, f'{site}: the expected projection')
    _nonempty(control_expected, f'{site}: the control\'s expected projection')
    fn = production(callable)
    if _module_path(fn) != site:
        raise WitnessError(f'{callable} is defined in {_module_path(fn)}, not in the site {site}')
    builder = _bound('builder', site, build).function
    viewer = _bound('view', site, view).function
    record = load_scenario(scenario, sha256)
    if record.get('field') != field:
        raise WitnessError(f'{site}: the scenario {scenario} is not recorded for {field}')
    records = record.get('records') or {}
    if set(records) != set(rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{site}: the scenario must hold one record per described revision')
    for revision, entry in records.items():
        _provenance(entry, revision, f'{site} projection record')
        _nonempty(entry.get('sleeper'), f'{site}: the sleeper at {revision[:8]}', identifying=True)
        _nonempty(entry.get('public_chronology'), f'{site}: the public chronology at {revision[:8]}')
        if not entry.get('departure') or not entry.get('reentry'):
            raise WitnessError(f'{site}: the {revision[:8]} record must traverse both departure and re-entry')
        hidden = entry.get('hidden')
        if not isinstance(hidden, dict) or any(k not in hidden or hidden[k] is None for k in HIDDEN_SLEEP_KEYS):
            raise WitnessError(f'{site}: the {revision[:8]} record lacks hidden {HIDDEN_SLEEP_KEYS}')
    rev_a, rev_b = rr.DESCRIBED_REVISIONS
    if not same(records[rev_a]['sleeper'], records[rev_b]['sleeper'], f'{site}: the identified sleeper'):
        raise WitnessError(f'{site}: the two recordings do not identify the same sleeper')
    if not same(records[rev_a]['public_chronology'], records[rev_b]['public_chronology'],
                f'{site}: the public chronology'):
        raise WitnessError(f'{site}: the two recordings do not share the same public chronology')
    hidden_a = _project(records[rev_a]['hidden'], HIDDEN_SLEEP_KEYS)
    hidden_b = _project(records[rev_b]['hidden'], HIDDEN_SLEEP_KEYS)
    if not differs(hidden_a, hidden_b, f'{site}: the recorded hidden sleep state'):
        raise WitnessError(f'{site}: the recorded hidden sleep state does not differ between the revisions')
    projected = _run_invariant_core(site, fn, builder, viewer, field, records, expected, control, control_sha256,
                                    control_expected, keys=PROJECTION_KEYS)
    if not _positive_number(projected['skipped']):
        raise WitnessError(f'{site}: the projected public Rest ledger must record a nonzero skipped run')


# ---- closed upstream binding kinds & closed data-only paths -----------------------------------------------

BINDING_KINDS = ('record', 'compiled', 'revision')


def _derive_binding(revision, binding_kind):
    if binding_kind not in BINDING_KINDS:
        raise WitnessError(f'unknown binding_kind {binding_kind!r}; expected one of {BINDING_KINDS}')
    if binding_kind == 'record':
        return rr.described_rules(revision)
    if binding_kind == 'compiled':
        from gpu_engine import replay_rules_device as rd
        return rd.compiled(rr.described_rules(revision))
    if type(revision) is not str or revision not in rr.DESCRIBED_REVISIONS:
        raise WitnessError(f'{revision!r} is not a registered simulator revision')
    return revision


def _binding_matches(value, expected, binding_kind):
    if binding_kind in ('record', 'compiled'):
        return value is expected
    return type(value) is str and value == expected


def _require_explicit_binding_param(fn, rules_kwarg, owner):
    if type(rules_kwarg) is not str or not rules_kwarg.isidentifier():
        raise WitnessError(f'{owner}: the rules keyword is named by an identifier')
    sig = inspect.signature(fn)
    param = sig.parameters.get(rules_kwarg)
    if param is None or param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
                                       inspect.Parameter.POSITIONAL_ONLY):
        raise WitnessError(f'{owner}: {fn.__qualname__} has no explicit keyword parameter {rules_kwarg!r}')
    return sig


def _bind_with_rule(fn, args, kwargs, rules_kwarg, binding, binding_kind, owner):
    if rules_kwarg in kwargs:
        raise WitnessError(f'{owner}: "{rules_kwarg}" is reserved for the helper-derived binding')
    sig = _require_explicit_binding_param(fn, rules_kwarg, owner)
    try:
        bound = sig.bind(*args, **{rules_kwarg: binding}, **kwargs)
    except TypeError as error:
        raise WitnessError(f'{owner}: binding {rules_kwarg!r} collides with fixed arguments: {error}') from error
    if not _binding_matches(bound.arguments.get(rules_kwarg), binding, binding_kind):
        raise WitnessError(f'{owner}: {rules_kwarg!r} did not receive the helper-derived {binding_kind} binding')
    return bound.args, bound.kwargs


def _valid_index(index, shape):
    if type(index) is int:
        return len(shape) >= 1 and 0 <= index < shape[0]
    if type(index) is tuple and len(index) == len(shape) and all(type(i) is int for i in index):
        return all(0 <= i < dim for i, dim in zip(index, shape))
    return False


def _get_path(obj, path, where):
    cur = obj
    for step in path:
        kind = type(cur)
        if kind is dict or kind is MappingProxyType:
            if step not in cur:
                raise WitnessError(f'{where}: missing key {step!r} along path {path!r}')
            cur = cur[step]
        elif kind is list:
            if type(step) is not int or not 0 <= step < len(cur):
                raise WitnessError(f'{where}: index {step!r} out of range along path {path!r}')
            cur = cur[step]
        elif _is_named_tuple(cur) and type(step) is str:
            if step not in cur._fields:
                raise WitnessError(f'{where}: missing field {step!r} on {kind.__name__}')
            cur = getattr(cur, step)
        elif kind is tuple or _is_named_tuple(cur):
            if type(step) is not int or not 0 <= step < len(cur):
                raise WitnessError(f'{where}: index {step!r} out of range along path {path!r}')
            cur = cur[step]
        elif dataclasses.is_dataclass(cur) and not isinstance(cur, type):
            names = {f.name for f in dataclasses.fields(cur)}
            if type(step) is not str or step not in names:
                raise WitnessError(f'{where}: missing dataclass field {step!r} on {kind.__name__}')
            cur = getattr(cur, step)
        elif kind is _np().ndarray or _is_jax_array(cur):
            if not _valid_index(step, cur.shape):
                raise WitnessError(f'{where}: array index {step!r} out of range for shape {cur.shape}')
            cur = cur[step]
        else:
            raise WitnessError(f'{where}: cannot traverse {kind.__name__} at {step!r}')
    return cur


def _set_path(obj, path, value, where):
    if not path:
        return value
    step, rest = path[0], path[1:]
    kind = type(obj)
    if kind is dict:
        if step not in obj:
            raise WitnessError(f'{where}: missing key {step!r} along path')
        out = dict(obj)
        out[step] = _set_path(obj[step], rest, value, where)
        return out
    if kind is list:
        if type(step) is not int or not 0 <= step < len(obj):
            raise WitnessError(f'{where}: index {step!r} out of range along path')
        out = list(obj)
        out[step] = _set_path(obj[step], rest, value, where)
        return out
    if _is_named_tuple(obj) and type(step) is str:
        if step not in obj._fields:
            raise WitnessError(f'{where}: missing field {step!r} on {kind.__name__}')
        return obj._replace(**{step: _set_path(getattr(obj, step), rest, value, where)})
    if kind is tuple or _is_named_tuple(obj):
        if type(step) is not int or not 0 <= step < len(obj):
            raise WitnessError(f'{where}: index {step!r} out of range along path')
        items = list(obj)
        items[step] = _set_path(obj[step], rest, value, where)
        return kind(*items) if _is_named_tuple(obj) else tuple(items)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        names = {f.name for f in dataclasses.fields(obj)}
        if type(step) is not str or step not in names:
            raise WitnessError(f'{where}: missing dataclass field {step!r} on {kind.__name__}')
        return dataclasses.replace(obj, **{step: _set_path(getattr(obj, step), rest, value, where)})
    if kind is _np().ndarray:
        if rest or not _valid_index(step, obj.shape):
            raise WitnessError(f'{where}: array index {step!r} out of range for shape {obj.shape}')
        out = obj.copy()
        out[step] = value
        return out
    if _is_jax_array(obj):
        if rest or not _valid_index(step, obj.shape):
            raise WitnessError(f'{where}: JAX array index {step!r} out of range for shape {obj.shape}')
        return obj.at[step].set(value)
    raise WitnessError(f'{where}: cannot update {kind.__name__} at {step!r}')


def _mask_leaf(obj, path, where):
    """Replace only the leaf at `path` with a fixed neutral value of a compatible type so every other leaf compares."""
    if not path:
        return '__MASKED__'
    parent = _get_path(obj, path[:-1], where)
    step = path[-1]
    if type(parent) is _np().ndarray or _is_jax_array(parent):
        scalar = parent.dtype.type
        neutral = False if scalar is _np().bool_ else ('' if scalar is _np().str_ else 0)
        return _set_path(obj, path, neutral, where)
    return _set_path(obj, path, '__MASKED__', where)


def _normalize_decision_paths(decision, site):
    """Return tuple of paths ((root, ...), ...) for route mode, where each path starts with a parameter name."""
    if type(decision) is str and decision.isidentifier():
        return ((decision,),)
    if type(decision) is tuple and decision:
        if all(type(p) is tuple and p and type(p[0]) is str and p[0].isidentifier()
               and all(type(s) in (str, int) for s in p[1:]) for p in decision):
            return decision
        if type(decision[0]) is str and decision[0].isidentifier() and all(type(s) in (str, int) for s in decision[1:]):
            return (decision,)
    raise WitnessError(f'{site}: route decision must be a parameter name, a field path, or a tuple of field paths')


def _place_decision(args, kwargs, decision, made, site):
    a, kw = list(args), dict(kwargs)
    if type(decision) is int:
        if not 0 <= decision <= len(a):
            raise WitnessError(f'{site}: the decision slot {decision!r} conflicts with the fixed arguments')
        a.insert(decision, made)
        return a, kw
    if type(decision) is str:
        if decision in kw:
            raise WitnessError(f'{site}: the decision slot {decision!r} conflicts with the fixed arguments')
        kw[decision] = made
        return a, kw
    if (type(decision) is tuple and len(decision) >= 2 and type(decision[0]) in (str, int)
            and all(type(s) in (str, int) or (type(s) is tuple and all(type(i) is int for i in s))
                    for s in decision[1:])):
        root, rest = decision[0], decision[1:]
        if type(root) is str:
            if root not in kw:
                raise WitnessError(f'{site}: decision path root {root!r} is not in fixed kwargs')
            kw[root] = _set_path(kw[root], rest, made, site)
            return a, kw
        if not 0 <= root < len(a):
            raise WitnessError(f'{site}: decision path root {root!r} is out of range for fixed args')
        a[root] = _set_path(a[root], rest, made, site)
        return a, kw
    raise WitnessError(f'{site}: the decision slot is an argument name, index, or closed field path')


ROUTE_ROLES = ('binding', 'static', 'dynamic')


def _strip_common_none(left, right):
    """Strip optional None fields only when BOTH structured records hold None at the exact same field/key.
    Unchanged optional absence is structural; a None on only one side is preserved so same() refuses it."""
    if _is_named_tuple(left) and type(left) is type(right):
        a, b = {}, {}
        for name in left._fields:
            lv, rv = getattr(left, name), getattr(right, name)
            if lv is None and rv is None:
                continue
            a[name], b[name] = _strip_common_none(lv, rv)
        return a, b
    if type(left) is dict and type(right) is dict and set(left) == set(right):
        a, b = {}, {}
        for k in left:
            lv, rv = left[k], right[k]
            if lv is None and rv is None:
                continue
            a[k], b[k] = _strip_common_none(lv, rv)
        return a, b
    return left, right


def _snapshot_static(obj, where):
    """Deterministic structural digest of a static parameter for before/after immutability revalidation."""
    hasher = hashlib.sha256()
    seen = set()

    def walk(value):
        kind = type(value)
        hasher.update(f'<{kind.__module__}.{kind.__qualname__}>'.encode())
        if value is None or kind in (bool, int, float, str, bytes):
            hasher.update(repr(value).encode())
            return
        if kind is _np().ndarray or _is_jax_array(value):
            arr = _np().asarray(value)
            hasher.update(f'{arr.shape}:{arr.dtype}:'.encode())
            hasher.update(arr.tobytes())
            return
        if kind in numpy_scalar_types():
            hasher.update(repr(_scalar_form(value)).encode())
            return
        oid = id(value)
        if oid in seen:
            hasher.update(b'<cycle>')
            return
        seen.add(oid)
        if kind is dict or kind is MappingProxyType:
            for k in sorted(value, key=lambda x: (type(x).__qualname__, repr(x))):
                walk(k)
                walk(value[k])
            return
        if _is_named_tuple(value):
            for name in value._fields:
                hasher.update(name.encode())
                walk(getattr(value, name))
            return
        if kind in (list, tuple):
            hasher.update(f'len={len(value)}'.encode())
            for item in value:
                walk(item)
            return
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for f in dataclasses.fields(value):
                hasher.update(f.name.encode())
                walk(getattr(value, f.name))
            return
        if hasattr(value, 'digest') and type(getattr(value, 'digest')) is str:
            hasher.update(value.digest.encode())
            return
        if hasattr(value, '__dict__'):
            for k in sorted(value.__dict__):
                hasher.update(k.encode())
                walk(value.__dict__[k])
            return
        if hasattr(kind, '__slots__'):
            slots = (kind.__slots__,) if type(kind.__slots__) is str else kind.__slots__
            for s in slots:
                if hasattr(value, s):
                    hasher.update(s.encode())
                    walk(getattr(value, s))
            return
        hasher.update(repr(value).encode())

    walk(obj)
    return hasher.hexdigest()


def _validate_static_object(obj, where):
    """Validate a parameter pinned as STATIC: refuse any revision-bearing holder (ReplayRules, CompiledRules, or any
    nested rule alias such as MoveCatalog.device.rules), then return its structural pre/post snapshot digest."""
    from gpu_engine import replay_rules_device as rd
    if isinstance(obj, (rr.ReplayRules, rd.CompiledRules)) or _collect_rule_aliases(obj):
        raise WitnessError(f'{where}: revision-bearing holder cannot be classified as static')
    return _snapshot_static(obj, where)


def _collect_rule_aliases(obj):
    """Collect every rule alias held inside a catalog/tables binding holder."""
    aliases = []
    try:
        from gpu_engine import replay_rules_device as rd
        paths = rd.RULE_PATHS.get(type(obj))
        if paths:
            for path in paths:
                cur = obj
                for step in path:
                    cur = getattr(cur, step)
                aliases.append(cur)
            return aliases
    except Exception:
        pass
    seen = set()

    def walk(value):
        oid = id(value)
        if oid in seen or value is None or type(value) in (bool, int, float, str, bytes):
            return
        seen.add(oid)
        kind = type(value)
        if kind is dict or kind is MappingProxyType:
            for k, v in value.items():
                if k == 'rules':
                    aliases.append(v)
                elif k == 'aliases' and isinstance(v, (tuple, list)):
                    aliases.extend(v)
                else:
                    walk(v)
            return
        if _is_named_tuple(value):
            for name in value._fields:
                v = getattr(value, name)
                if name == 'rules':
                    aliases.append(v)
                else:
                    walk(v)
            return
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for f in dataclasses.fields(value):
                v = getattr(value, f.name)
                if f.name == 'rules':
                    aliases.append(v)
                else:
                    walk(v)
            return
        if hasattr(value, 'aliases') and isinstance(getattr(value, 'aliases'), (tuple, list)):
            aliases.extend(getattr(value, 'aliases'))
        if hasattr(value, 'rules'):
            aliases.append(getattr(value, 'rules'))
        if hasattr(value, '__dict__'):
            for k, v in value.__dict__.items():
                if k not in ('rules', 'aliases'):
                    walk(v)

    walk(obj)
    return aliases


def _authenticate_binding_holder(obj, binding, binding_kind, owner):
    """Verify a binding object or catalog holder carries ONLY the exact helper-derived binding on every alias."""
    if _binding_matches(obj, binding, binding_kind):
        return
    aliases = _collect_rule_aliases(obj)
    if not aliases:
        raise WitnessError(f'{owner}: binding object carries no verifiable rule alias for {binding_kind}')
    for alias in aliases:
        if not _binding_matches(alias, binding, binding_kind):
            raise WitnessError(f'{owner}: mixed or wrong-revision rule alias on binding object')


def _catalog_namespace_word(catalog, path):
    """Read the authenticated namespace binding word from a catalog/holder for a nested binding path."""
    if type(catalog) is dict or type(catalog) is MappingProxyType:
        if 'bindings' in catalog and isinstance(catalog['bindings'], (dict, MappingProxyType)) and path in catalog['bindings']:
            return catalog['bindings'][path]
        if 'binding' in catalog:
            return catalog['binding']
    if hasattr(catalog, 'binding'):
        return getattr(catalog, 'binding')
    return None


def _namespace_binding_matches(actual_word, expected_word, where):
    """Authenticate a namespace binding word against the catalog's binding word. Accepts exact equality via same(),
    or a batched 2-D array (B, W) with B >= 1 of the exact same array kind as a 1-D (W,) catalog word where EVERY
    row equals expected_word via same()."""
    if expected_word is None:
        return False
    np = _np()
    exp_arr = (type(expected_word) is np.ndarray) or _is_jax_array(expected_word)
    act_arr = (type(actual_word) is np.ndarray) or _is_jax_array(actual_word)
    if exp_arr and act_arr and expected_word.ndim == 1 and actual_word.ndim == 2:
        if (type(actual_word) is np.ndarray) is not (type(expected_word) is np.ndarray):
            return False
        if actual_word.shape[0] < 1 or actual_word.shape[1:] != expected_word.shape:
            return False
        return all(same(actual_word[i], expected_word, f'{where}[{i}]') for i in range(actual_word.shape[0]))
    return same(actual_word, expected_word, where)


def _bool_leaf(value, where):
    """Read a single boolean leaf at a pinned presence/possession path ONLY (never widens the evidence grammar).
    Accepts Python bool, numpy.bool_, or an exact 0-d bool numpy.ndarray / concrete JAX array (dtype=bool,
    shape=()); converts to Python bool. Any other dtype or shape is refused by name."""
    kind = type(value)
    if kind is bool:
        return value
    np = _np()
    if kind is np.bool_:
        return bool(value)
    if kind is np.ndarray or _is_jax_array(value):
        arr = np.asarray(value)
        if arr.shape != () or arr.dtype.type is not np.bool_:
            raise WitnessError(f'{where}: expected a bool leaf with shape=() and dtype=bool, '
                               f'got shape={arr.shape}, dtype={arr.dtype}')
        return bool(arr.item())
    raise WitnessError(f'{where}: expected a bool or 0-d bool array leaf, got {kind.__name__}')


def _project_tuple_keys(mapping, kind, where):
    """Narrowly pinned, helper-owned, comparison-only key projection for exact 2-tuple keys. Never admits tuple keys
    into key_types(); production always receives the original mapping."""
    if type(mapping) is not dict:
        raise WitnessError(f'{where}: expected dict for key projection {kind!r}, got {type(mapping).__name__}')
    out = {}
    for k, v in mapping.items():
        if type(k) is not tuple or len(k) != 2:
            raise WitnessError(f'{where}: key {k!r} must be an exact 2-tuple')
        side, species = k
        if kind == 'side_str_species':
            if type(side) is not str or side not in ('p1', 'p2'):
                raise WitnessError(f'{where}: invalid side {side!r} in key {k!r} (expected "p1" or "p2")')
            if (type(species) is not str or not species or ':' in species or ':' in side
                    or species != species.strip() or species != species.lower()):
                raise WitnessError(f'{where}: invalid canonical species {species!r} in key {k!r}')
            proj = f'{side}:{species}'
        elif kind == 'side_int_species':
            if type(side) is not int or side not in (0, 1):
                raise WitnessError(f'{where}: invalid int side {side!r} in key {k!r} (expected int 0 or 1, not bool)')
            if (type(species) is not str or not species or ':' in species
                    or species != species.strip() or species != species.lower()):
                raise WitnessError(f'{where}: invalid canonical species {species!r} in key {k!r}')
            proj = f'{side}:{species}'
        else:
            raise WitnessError(f'{where}: unknown key projection {kind!r}')
        if proj in out:
            raise WitnessError(f'{where}: duplicate projected key {proj!r}')
        out[proj] = v
    if len(out) != len(mapping):
        raise WitnessError(f'{where}: projected key count {len(out)} != original {len(mapping)}')
    return out


def _rng_state_evidence(rng, where):
    """Extract a grammar-admitted snapshot of a random.Random entry state without admitting generator objects."""
    import random
    if type(rng) is not random.Random:
        raise WitnessError(f'{where}: rng parameter must be a fresh random.Random, got {type(rng).__name__}')
    ver, internal, gauss = rng.getstate()
    return {'version': int(ver), 'internal': [int(x) for x in internal], 'gauss': gauss}


_ROOT_FIELDS = (
    'address', 'own', 'view', 'public',
    'source_binding_sha256', 'reply_private_history_available', 'owning_wire',
)
_ADDRESS_FIELDS = ('stream', 'frame', 'owner')


def _freeze_proxy_value(value, where, *, require_proxy=False):
    """Materialise an immutable, grammar-admitted snapshot of a pinned MappingProxyType field (and recursively
    nested MappingProxyType values). Refuses plain dict and other mapping-like types where a proxy is pinned;
    never touches _canon or key_types()."""
    kind = type(value)
    if require_proxy and kind is not MappingProxyType:
        raise WitnessError(f'{where}: expected exact types.MappingProxyType, got {kind.__name__}')
    if kind is MappingProxyType:
        out = {}
        for k, v in value.items():
            _key_form(k)
            out[k] = _freeze_proxy_value(v, f'{where}[{k!r}]', require_proxy=False)
        return out
    if kind is dict:
        raise WitnessError(f'{where}: mutable dict is refused inside a pinned MappingProxyType path')
    if kind is tuple:
        if _is_named_tuple(value):
            return {f: _freeze_proxy_value(getattr(value, f), f'{where}.{f}') for f in value._fields}
        return tuple(_freeze_proxy_value(x, f'{where}[{i}]') for i, x in enumerate(value))
    if kind is list:
        return [_freeze_proxy_value(x, f'{where}[{i}]') for i, x in enumerate(value)]
    if kind is _np().ndarray:
        return value.copy()
    if _is_jax_array(value):
        return _np().asarray(value).copy()
    _canon(value)
    return copy.deepcopy(value)


def _detach_snapshot_value(value, where):
    """Materialise an immutable copy of non-proxy fields on Root (e.g. Trackers NamedTuple) so later mutations
    cannot alter an earlier snapshot."""
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return value
    if kind is _np().ndarray:
        return value.copy()
    if _is_jax_array(value):
        return _np().asarray(value).copy()
    if kind in numpy_scalar_types():
        return value
    if kind is dict:
        return {k: _detach_snapshot_value(v, f'{where}[{k!r}]') for k, v in value.items()}
    if kind is list:
        return [_detach_snapshot_value(x, f'{where}[{i}]') for i, x in enumerate(value)]
    if _is_named_tuple(value):
        return {f: _detach_snapshot_value(getattr(value, f), f'{where}.{f}') for f in value._fields}
    if kind is tuple:
        return tuple(_detach_snapshot_value(x, f'{where}[{i}]') for i, x in enumerate(value))
    raise WitnessError(f'{where}: unsupported value type {kind.__name__} inside pinned Root snapshot')


def _project_fresh_root(obj, proxy_fields, where):
    """Helper-owned exact-field immutable snapshot of a production Root dataclass (pinned to detached on the
    sleep_support row only). Requires exact MappingProxyType on proxy_fields, never holds live proxy references."""
    if not (dataclasses.is_dataclass(obj) and not isinstance(obj, type) and obj.__dataclass_params__.frozen):
        raise WitnessError(f'{where}: expected a frozen Root dataclass, got {type(obj).__name__}')
    field_names = tuple(f.name for f in dataclasses.fields(obj))
    if field_names != _ROOT_FIELDS:
        raise WitnessError(f'{where}: Root fields {field_names!r} do not match exact pinned {_ROOT_FIELDS!r}')
    addr = obj.address
    if not (dataclasses.is_dataclass(addr) and not isinstance(addr, type) and addr.__dataclass_params__.frozen
            and tuple(f.name for f in dataclasses.fields(addr)) == _ADDRESS_FIELDS):
        raise WitnessError(f'{where}: Root.address must be a frozen DecisionAddress dataclass')
    snap = {
        'address': {f: getattr(addr, f) for f in _ADDRESS_FIELDS},
        'public': _detach_snapshot_value(obj.public, f'{where}.public'),
        'source_binding_sha256': obj.source_binding_sha256,
        'reply_private_history_available': obj.reply_private_history_available,
        'owning_wire': None if obj.owning_wire is None else tuple(obj.owning_wire),
    }
    for pf in proxy_fields:
        snap[pf] = _freeze_proxy_value(getattr(obj, pf), f'{where}.{pf}', require_proxy=True)
    return snap


def _check_clean_flags(output, where):
    """Refuse masked, unadmitted or errored outputs from being credited as valid evidence."""
    if isinstance(output, dict):
        if 'admitted' in output and output['admitted'] is not True:
            raise WitnessError(f'{where}: output is not admitted ({output["admitted"]!r})')
        if 'masked' in output and output['masked'] is not False:
            raise WitnessError(f'{where}: output is masked ({output["masked"]!r})')
        if 'error' in output and _positive_number(output['error']):
            raise WitnessError(f'{where}: output carries a nonzero error flag ({output["error"]!r})')


def _paths_overlap(a, b):
    """Whether two closed paths share a prefix (one contains or equals the other)."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def _validate_route_roles(spec, fold_fn, encode_fn, site):
    """Validate pinned WIRE_ROUTE_ROWS spec: exact signature coverage, valid role names, no overlapping or
    static-rooted paths, no wildcard exemptions."""
    mode = spec.get('mode')
    if mode not in ('pair', 'internal'):
        raise WitnessError(f'{site}: route mode must be "pair" or "internal", got {mode!r}')
    enc_sig = inspect.signature(encode_fn)
    enc_roles = spec.get('encode_roles')
    if not isinstance(enc_roles, dict) or set(enc_roles) != set(enc_sig.parameters):
        raise WitnessError(f'{site}: encode_roles must cover every parameter of {encode_fn.__qualname__} exactly')
    for param, role in enc_roles.items():
        if role not in ROUTE_ROLES:
            raise WitnessError(f'{site}: invalid role {role!r} for encode parameter {param!r}')
    if mode == 'pair':
        fold_sig = inspect.signature(fold_fn)
        fold_roles = spec.get('fold_roles')
        if not isinstance(fold_roles, dict) or set(fold_roles) != set(fold_sig.parameters):
            raise WitnessError(f'{site}: fold_roles must cover every parameter of {fold_fn.__qualname__} exactly')
        for param, role in fold_roles.items():
            if role not in ROUTE_ROLES:
                raise WitnessError(f'{site}: invalid role {role!r} for fold parameter {param!r}')
        slot = spec.get('state_slot')
        if type(slot) is not str or slot not in enc_roles or enc_roles[slot] != 'dynamic':
            raise WitnessError(f'{site}: state_slot {slot!r} must name a dynamic parameter of {encode_fn.__qualname__}')
    all_paths = []
    for group_name in ('decision_paths', 'binding_paths', 'optional_absent_paths'):
        group = spec.get(group_name, ())
        if type(group) is not tuple:
            raise WitnessError(f'{site}: {group_name} must be a tuple of closed paths')
        for p in group:
            if (type(p) is not tuple or not p or type(p[0]) is not str
                    or any(s == '*' or type(s) not in (str, int) for s in p)):
                raise WitnessError(f'{site}: malformed or wildcard path {p!r} in {group_name}')
            if p[0] not in enc_roles or enc_roles[p[0]] != 'dynamic':
                raise WitnessError(f'{site}: path {p!r} in {group_name} must root at a dynamic encode parameter')
            for prev_group, prev_path in all_paths:
                if _paths_overlap(prev_path, p):
                    raise WitnessError(f'{site}: overlapping paths {prev_path!r} ({prev_group}) and {p!r} ({group_name})')
            all_paths.append((group_name, p))
    key = spec.get('consequence_key')
    if type(key) is not str or not key:
        raise WitnessError(f'{site}: route spec requires a non-empty consequence_key')
    for kp_key, proj_kind in spec.get('key_projections', {}).items():
        path = (kp_key,) if type(kp_key) is str else kp_key
        if (type(path) is not tuple or not path or type(path[0]) is not str
                or any(s == '*' or type(s) not in (str, int) for s in path)):
            raise WitnessError(f'{site}: malformed or wildcard key_projection path {kp_key!r}')
        if path[0] not in enc_roles or enc_roles[path[0]] != 'dynamic':
            raise WitnessError(f'{site}: key_projection {kp_key!r} must target a dynamic encode parameter')
        if proj_kind not in ('side_str_species', 'side_int_species'):
            raise WitnessError(f'{site}: unknown key_projection {proj_kind!r} for {kp_key!r}')
    hbk = spec.get('holder_binding_kind')
    rev_ext = spec.get('revision_extractor')
    if hbk is not None or rev_ext is not None:
        if key != 'copied_charges':
            raise WitnessError(f'{site}: holder_binding_kind/revision_extractor are pinned exclusively to the copied_charges row')
        if hbk != 'compiled':
            raise WitnessError(f'{site}: holder_binding_kind must be \'compiled\', got {hbk!r}')
        if type(rev_ext) is not str or not rev_ext:
            raise WitnessError(f'{site}: copied_charges row requires a pinned revision_extractor')
    fp = spec.get('facts_producer')
    if fp is not None and (type(fp) is not str or not fp):
        raise WitnessError(f'{site}: facts_producer must be a non-empty dotted callable name')
    for group_name in ('rng_params', 'accumulator_params'):
        for param in spec.get(group_name, ()):
            if param not in enc_roles or enc_roles[param] != 'dynamic':
                raise WitnessError(f'{site}: {group_name} entry {param!r} must target a dynamic encode parameter')
    if key == 'sleep_support':
        cp = spec.get('counter_producer')
        if type(cp) is not str or not cp:
            raise WitnessError(f'{site}: sleep_support route requires a pinned counter_producer')
    frp = spec.get('fresh_root_param')
    rpf = spec.get('root_proxy_fields')
    if frp is not None or rpf is not None:
        if key != 'sleep_support':
            raise WitnessError(f'{site}: fresh_root_param/root_proxy_fields are pinned exclusively to the sleep_support row')
        if type(frp) is not str or frp not in enc_roles or enc_roles[frp] != 'dynamic':
            raise WitnessError(f'{site}: fresh_root_param {frp!r} must name a dynamic encode parameter')
        if tuple(rpf or ()) != ('own', 'view'):
            raise WitnessError(f'{site}: root_proxy_fields must equal (\'own\', \'view\')')


def wire_fold_witness(site, *, upstream, upstream_callable, field, view, expected,
                      callable=None, decision=None, args=(), kwargs=None,
                      upstream_args=(), upstream_kwargs=None, rules_kwarg='rules',
                      binding_kind='record', decision_view=None,
                      route_mode=False, build_binding=None, build_fold=None, build_encode=None,
                      build_static=None, scenario=None, sha256=None, build=None):
    if route_mode:
        data = dict(site=site, upstream=upstream, upstream_callable=upstream_callable, field=field,
                    view=view, expected=expected, rules_kwarg=rules_kwarg, binding_kind=binding_kind,
                    decision_view=decision_view, build_binding=build_binding, build_fold=build_fold,
                    build_encode=build_encode, scenario=scenario, sha256=sha256)
        _data_only(data, f'{site} wire-fold route witness')
        return _witness('wire_route', data)
    data = dict(site=site, callable=callable, upstream=upstream, upstream_callable=upstream_callable, field=field,
                decision=decision, view=view, expected=expected, args=tuple(args), kwargs=dict(kwargs or {}),
                upstream_args=tuple(upstream_args), upstream_kwargs=dict(upstream_kwargs or {}),
                rules_kwarg=rules_kwarg, binding_kind=binding_kind, decision_view=decision_view)
    end_to_end = build is not None
    if end_to_end:
        data = dict(data, scenario=scenario, sha256=sha256, build=build)
    else:
        data = dict(data, build_static=build_static, build_binding=build_binding,
                    scenario=scenario, sha256=sha256)
    _data_only(data, f'{site} wire-fold witness')
    return _witness('wire_end_to_end' if end_to_end else 'wire', data)


def _reached(code, rules_kwarg, binding, binding_kind, call):
    """Run call() and observe every entry into `code`. Returns (output, entries) or raises with the entries attached:
    entries is [(frame, received this binding)] in entry order."""
    entries = []

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is code:
            entries.append((frame, _binding_matches(frame.f_locals.get(rules_kwarg), binding, binding_kind)))

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        return call(), entries
    except Exception as error:                           # noqa: BLE001 - the consequence under test
        error.__witness_entries__ = entries
        raise
    finally:
        sys.setprofile(previous)


def _trace_pair_stage(enclosing_code, target_code, rules_kwarg, binding, binding_kind, call, capture_locals=False):
    """Run call() and observe entries/returns of target_code inside enclosing_code (verifying binding when
    rules_kwarg is not None). When capture_locals is True, entries carry a snapshot of target_code's locals."""
    active = []
    entries = []
    returns = []
    frames = {}

    def profile(frame, event, arg):
        code = frame.f_code
        if event == 'call':
            if code is enclosing_code:
                active.append(frame)
            if active and code is target_code:
                ok = True if rules_kwarg is None else _binding_matches(frame.f_locals.get(rules_kwarg), binding,
                                                                       binding_kind)
                snap = dict(frame.f_locals) if capture_locals else None
                entries.append((frame, ok, snap))
                frames[frame] = snap
        elif event == 'return':
            if frame in frames:
                frames.pop(frame, None)
                returns.append(arg)
            if active and active[-1] is frame:
                active.pop()

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        output = call()
    finally:
        sys.setprofile(previous)
    return output, entries, returns


def _trace_counter_producer(code, kwarg, revision, binding, binding_kind, site, call):
    """Run call() and observe counter_producer entering with this revision's binding (directly or via an adapter's
    authenticated catalog), returning (output, entries, returns)."""
    entries = []
    returns = []
    frames = set()

    def matches(val):
        if _binding_matches(val, binding, binding_kind):
            return True
        cat = getattr(val, 'catalog', None)
        if cat is not None:
            try:
                expected_compiled = _derive_binding(revision, 'compiled')
                _authenticate_binding_holder(cat, expected_compiled, 'compiled', site)
                return True
            except WitnessError:
                return False
        return False

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is code:
            entries.append((frame, matches(frame.f_locals.get(kwarg))))
            frames.add(frame)
        elif event == 'return' and frame in frames:
            frames.discard(frame)
            returns.append(arg)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        output = call()
    finally:
        sys.setprofile(previous)
    return output, entries, returns


def _trace_extracted_revision_chain(enclosing_code, extractor_code, target_code, rules_kwarg, holder,
                                    up_binding, binding_kind, call):
    """Run call() and observe the exact chain enclosing -> extractor(catalog=holder) -> target(fact, rev) where:
    - extractor receives the exact authenticated catalog holder and returns exact up_binding;
    - target executes INSIDE enclosing ONLY AFTER extractor returned up_binding on holder, receives that exact
      returned object (rejecting disconnected calls and substituted revisions), and has non-empty fact.pressured_calls."""
    in_enclosing = 0
    ext_frames = set()
    tgt_frames = set()
    ext_records = []     # [(catalog_ok, ret_ok, ret_val)]
    last_good_ret = [None]
    has_good_ext = [False]
    tgt_entries = []     # [(chained_ok, binding_ok, pressured_ok)]
    tgt_returns = []

    def _has_pressured_calls(fact):
        pc = getattr(fact, 'pressured_calls', None)
        if not isinstance(pc, (tuple, list)) or not pc:
            return False
        for item in pc:
            if not (isinstance(item, (tuple, list)) and len(item) == 2
                    and type(item[0]) is str and item[0]
                    and type(item[1]) is int and item[1] > 0):
                return False
        return True

    def profile(frame, event, arg):
        nonlocal in_enclosing
        code = frame.f_code
        if event == 'call':
            if code is enclosing_code:
                in_enclosing += 1
            elif in_enclosing > 0 and code is extractor_code:
                cat_ok = frame.f_locals.get('catalog') is holder
                ext_frames.add((frame, cat_ok))
            elif in_enclosing > 0 and code is target_code:
                arg_val = frame.f_locals.get(rules_kwarg)
                b_ok = _binding_matches(arg_val, up_binding, binding_kind)
                chained_ok = has_good_ext[0] and (arg_val is last_good_ret[0])
                p_ok = _has_pressured_calls(frame.f_locals.get('fact'))
                tgt_entries.append((chained_ok, b_ok, p_ok))
                tgt_frames.add(frame)
        elif event == 'return':
            if code is enclosing_code and in_enclosing > 0:
                in_enclosing -= 1
            else:
                matched_ext = None
                for pair in ext_frames:
                    if pair[0] is frame:
                        matched_ext = pair
                        break
                if matched_ext is not None:
                    ext_frames.discard(matched_ext)
                    cat_ok = matched_ext[1]
                    ret_ok = _binding_matches(arg, up_binding, binding_kind)
                    ext_records.append((cat_ok, ret_ok, arg))
                    if cat_ok and ret_ok:
                        has_good_ext[0] = True
                        last_good_ret[0] = arg
                elif frame in tgt_frames:
                    tgt_frames.discard(frame)
                    tgt_returns.append(arg)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        output = call()
    finally:
        sys.setprofile(previous)
    return output, ext_records, tgt_entries, tgt_returns


def _trace_facts_producer(producer_code, call):
    """Run call() and collect every return value from facts_producer."""
    frames = set()
    returns = []

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code is producer_code:
            frames.add(frame)
        elif event == 'return' and frame in frames:
            frames.discard(frame)
            returns.append(copy.deepcopy(arg))

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        output = call()
    finally:
        sys.setprofile(previous)
    return output, returns


def _check_copied_pp_used_delta(apr_raw, dec_raw, owner, site):
    """Require raw['copied_pp_used'] to be an exact integer (1, 2, 4) array where the peer's Sleep Talk slot
    increases by exactly +1 at December and every other slot (peer and owner) is unchanged."""
    if not (isinstance(apr_raw, dict) and isinstance(dec_raw, dict)
            and 'copied_pp_used' in apr_raw and 'copied_pp_used' in dec_raw):
        raise WitnessError(f'{site}: raw tracker_leaves output must contain copied_pp_used on both revisions')
    np = _np()
    a_val, d_val = apr_raw['copied_pp_used'], dec_raw['copied_pp_used']
    if not ((type(a_val) is np.ndarray or _is_jax_array(a_val))
            and (type(d_val) is np.ndarray or _is_jax_array(d_val))):
        raise WitnessError(f'{site}: copied_pp_used must be an ndarray or concrete JAX array')
    a_arr, d_arr = np.asarray(a_val), np.asarray(d_val)
    if (a_arr.shape != (1, 2, 4) or d_arr.shape != (1, 2, 4)
            or not np.issubdtype(a_arr.dtype, np.integer) or a_arr.dtype == np.bool_
            or not np.issubdtype(d_arr.dtype, np.integer) or d_arr.dtype == np.bool_):
        raise WitnessError(f'{site}: copied_pp_used must be an integer (1, 2, 4) array')
    if type(owner) is not int or owner not in (0, 1):
        raise WitnessError(f'{site}: owner must be exact int 0 or 1, got {owner!r}')
    peer = 1 - owner
    diff = d_arr.astype(np.int64) - a_arr.astype(np.int64)
    owner_diffs = [int(x) for x in diff[0, owner]]
    peer_diffs = [int(x) for x in diff[0, peer]]
    if any(x != 0 for x in owner_diffs):
        raise WitnessError(f'{site}: owner copied_pp_used slots changed between revisions: {owner_diffs!r}')
    plus_one = [i for i, x in enumerate(peer_diffs) if x == 1]
    nonzero = [i for i, x in enumerate(peer_diffs) if x != 0]
    if len(plus_one) != 1 or nonzero != plus_one:
        raise WitnessError(f'{site}: peer copied_pp_used must change by +1 in exactly one Sleep Talk slot '
                           f'with all other slots fixed, got delta {peer_diffs!r}')


def _check_root_sleep_projection_linkage(apr_root, dec_root, site, label='revisions'):
    """F12-a projection linkage on Root: verify both sleep_turns and sleep_skipped_turns in Root.view project the
    exact same targeted sleeper from Root.public through readout()'s opponent selection (pub[:, foe, :]) and owner
    own_order -> physical_to_public mapping, and that no wrong-slot, wrong-side or stale projection passes."""
    np = _np()
    owner = apr_root['address']['owner']
    if type(owner) is not int or owner not in (0, 1):
        raise WitnessError(f'{site}: Root.address.owner must be exact int 0 or 1, got {owner!r}')
    foe = 1 - owner

    def _check_one(root, tag):
        pub = root['public']
        view = root['view']
        pub_mf = pub.get('mon_features') if isinstance(pub, dict) else None
        view_mf = view.get('mon_features') if isinstance(view, dict) else None
        view_own = view.get('own_mon_features') if isinstance(view, dict) else None
        if not (isinstance(pub_mf, dict) and isinstance(view_mf, dict) and isinstance(view_own, dict)):
            raise WitnessError(f'{site}: {tag} Root must carry public.mon_features, view.mon_features and view.own_mon_features')
        pub_st = np.asarray(pub_mf['sleep_turns'])
        pub_sk = np.asarray(pub_mf['sleep_skipped_turns'])
        if pub_st.ndim != 3 or pub_st.shape[1:] != (2, 6) or pub_sk.shape != pub_st.shape:
            raise WitnessError(f'{site}: {tag} Root.public sleep counters must have shape (B, 2, 6), got {pub_st.shape}/{pub_sk.shape}')
        own_order = np.asarray(pub['own_order'])
        phys_to_pub = np.asarray(pub['physical_to_public'])
        if own_order.shape != pub_st.shape or phys_to_pub.shape != pub_st.shape:
            raise WitnessError(f'{site}: {tag} Root.public own_order/physical_to_public must match shape {pub_st.shape}')
        # Exact engine_device_trackers.readout formulas:
        exp_foe_st = pub_st[:, foe, :]
        exp_foe_sk = pub_sk[:, foe, :]
        physical = np.clip(own_order[:, owner, :], 0, 5)
        slots = np.take_along_axis(phys_to_pub[:, owner, :], physical, axis=-1)
        clipped = np.clip(slots, 0, 5)
        exp_own_st = np.where(slots >= 0, np.take_along_axis(pub_st[:, owner, :], clipped, axis=-1), 0)
        exp_own_sk = np.where(slots >= 0, np.take_along_axis(pub_sk[:, owner, :], clipped, axis=-1), 0)
        act_foe_st = np.asarray(view_mf['sleep_turns'])
        act_foe_sk = np.asarray(view_mf['sleep_skipped_turns'])
        act_own_st = np.asarray(view_own['sleep_turns'])
        act_own_sk = np.asarray(view_own['sleep_skipped_turns'])
        if not same(act_foe_st, exp_foe_st, f'{site}: {tag} view.mon_features.sleep_turns projection'):
            raise WitnessError(f'{site}: {tag} projection linkage mismatch on view.mon_features.sleep_turns')
        if not same(act_foe_sk, exp_foe_sk, f'{site}: {tag} view.mon_features.sleep_skipped_turns projection'):
            raise WitnessError(f'{site}: {tag} projection linkage mismatch on view.mon_features.sleep_skipped_turns')
        if not same(act_own_st, exp_own_st, f'{site}: {tag} view.own_mon_features.sleep_turns projection'):
            raise WitnessError(f'{site}: {tag} projection linkage mismatch on view.own_mon_features.sleep_turns')
        if not same(act_own_sk, exp_own_sk, f'{site}: {tag} view.own_mon_features.sleep_skipped_turns projection'):
            raise WitnessError(f'{site}: {tag} projection linkage mismatch on view.own_mon_features.sleep_skipped_turns')
        return pub_st, pub_sk, act_foe_st, act_foe_sk, act_own_st, act_own_sk, slots

    a_pst, a_psk, a_fst, a_fsk, a_ost, a_osk, a_slots = _check_one(apr_root, f'{label}:april')
    d_pst, d_psk, d_fst, d_fsk, d_ost, d_osk, d_slots = _check_one(dec_root, f'{label}:december')
    if not same(a_slots, d_slots, f'{site}: {label} owner physical_to_public mapping'):
        raise WitnessError(f'{site}: {label} owner own_order -> physical_to_public mapping changed between revisions')
    st_changed = [tuple(int(i) for i in idx) for idx in np.argwhere(a_pst != d_pst)]
    sk_changed = [tuple(int(i) for i in idx) for idx in np.argwhere(a_psk != d_psk)]
    if len(st_changed) != 1:
        raise WitnessError(f'{site}: {label} expected exactly one targeted sleeper slot to change in sleep_turns, got {st_changed!r}')
    if sk_changed != st_changed:
        raise WitnessError(f'{site}: {label} sleep_turns ({st_changed!r}) and sleep_skipped_turns ({sk_changed!r}) changed at different sleeper slots')
    tb, tside, tslot = st_changed[0]
    foe_st_chg = [tuple(int(i) for i in idx) for idx in np.argwhere(a_fst != d_fst)]
    foe_sk_chg = [tuple(int(i) for i in idx) for idx in np.argwhere(a_fsk != d_fsk)]
    own_st_chg = [tuple(int(i) for i in idx) for idx in np.argwhere(a_ost != d_ost)]
    own_sk_chg = [tuple(int(i) for i in idx) for idx in np.argwhere(a_osk != d_osk)]
    if tside == foe:
        if foe_st_chg != [(tb, tslot)] or foe_sk_chg != [(tb, tslot)] or own_st_chg or own_sk_chg:
            raise WitnessError(f'{site}: {label} foe sleeper projection mismatch (foe={foe_st_chg}/{foe_sk_chg}, own={own_st_chg}/{own_sk_chg})')
        exp_tok = 7 + tslot
    else:
        mapped = [(tb, j) for j in range(6) if int(a_slots[tb, j]) == tslot]
        if len(mapped) != 1 or own_st_chg != mapped or own_sk_chg != mapped or foe_st_chg or foe_sk_chg:
            raise WitnessError(f'{site}: {label} owner sleeper projection mismatch (mapped={mapped}, own={own_st_chg}/{own_sk_chg}, foe={foe_st_chg}/{foe_sk_chg})')
        exp_tok = 1 + mapped[0][1]
    # F13: independent check of required Root.view['_b2_root_inputs']['numeric_features'] (never via production encoder).
    b2_a = apr_root['view'].get('_b2_root_inputs') if isinstance(apr_root.get('view'), dict) else None
    b2_b = dec_root['view'].get('_b2_root_inputs') if isinstance(dec_root.get('view'), dict) else None
    if not (isinstance(b2_a, dict) and 'numeric_features' in b2_a and isinstance(b2_b, dict) and 'numeric_features' in b2_b):
        raise WitnessError(f'{site}: {label} Root.view missing required _b2_root_inputs.numeric_features')
    nf_a = np.asarray(b2_a['numeric_features'])
    nf_b = np.asarray(b2_b['numeric_features'])
    if nf_a.shape != (23, 132) or nf_b.shape != (23, 132) or nf_a.dtype != np.float32 or nf_b.dtype != np.float32:
        raise WitnessError(f'{site}: {label} _b2_root_inputs.numeric_features must have shape (23, 132) and dtype float32, '
                           f'got {nf_a.dtype}{nf_a.shape} / {nf_b.dtype}{nf_b.shape}')
    nf_changed = [tuple(int(i) for i in idx) for idx in np.argwhere(nf_a != nf_b)]
    if len(nf_changed) != 1:
        raise WitnessError(f'{site}: {label} _b2_root_inputs.numeric_features must change at exactly one cell, got {nf_changed!r}')
    from pokezero import showdown as sd
    exp_col = int(sd.v4_numeric_index(sd.NUMERIC_SLEEP_TURNS))
    if nf_changed[0] != (exp_tok, exp_col):
        raise WitnessError(f'{site}: {label} _b2_root_inputs.numeric_features changed at {nf_changed[0]!r}, '
                           f'expected targeted sleeper cell {(exp_tok, exp_col)!r}')
    exp_val_a = np.float32(min(1.0, float(a_pst[tb, tside, tslot]) / 5.0))
    exp_val_b = np.float32(min(1.0, float(d_pst[tb, tside, tslot]) / 5.0))
    if not same(nf_a[exp_tok, exp_col], exp_val_a, f'{site}: {label}:april _b2_root_inputs.numeric_features sleep value'):
        raise WitnessError(f'{site}: {label} _b2_root_inputs.numeric_features april float32 value mismatch '
                           f'({nf_a[exp_tok, exp_col]!r} vs {exp_val_a!r})')
    if not same(nf_b[exp_tok, exp_col], exp_val_b, f'{site}: {label}:december _b2_root_inputs.numeric_features sleep value'):
        raise WitnessError(f'{site}: {label} _b2_root_inputs.numeric_features december float32 value mismatch '
                           f'({nf_b[exp_tok, exp_col]!r} vs {exp_val_b!r})')


def _check_sleep_support_linkage(site, r_label, origins, cons_entries, cons_rets, expected_support):
    """Verify sleep_support was observed inside _restore_sleep for a settled (pending=False) sleeper matching
    origins's (attempts, refunded, skipped) and returned the expected pre-normalization support."""
    if not isinstance(origins, dict) or not origins:
        raise WitnessError(f'{site}: {r_label} origins must be a non-empty mapping')
    settled = []
    for k, ev in origins.items():
        if not isinstance(ev, dict):
            raise WitnessError(f'{site}: {r_label} origin entry {k!r} must be a mapping')
        if ev.get('pending'):
            raise WitnessError(f'{site}: {r_label} has an unsettled pending sleep attempt for {k!r}')
        attempts = ev.get('attempt_abilities', ())
        refunded = ev.get('refunded', 0)
        skipped = ev.get('skipped', 0)
        settled.append((len(attempts) - refunded, skipped, refunded))
    matched_returns = []
    for (_, _, loc), ret in zip(cons_entries, cons_rets):
        if loc is None:
            continue
        if loc.get('pending'):
            raise WitnessError(f'{site}: {r_label} sleep_support received pending=True')
        sig_tuple = (loc.get('count'), loc.get('skipped'), loc.get('refunded'))
        if sig_tuple in settled:
            matched_returns.append(ret)
    if not matched_returns:
        raise WitnessError(f'{site}: {r_label} observed sleep_support call does not match the targeted sleeper\'s origins')
    for ret in matched_returns:
        if not same(ret, expected_support, f'{site}: {r_label} observed sleep_support'):
            raise WitnessError(f'{site}: {r_label} observed sleep_support {ret!r}, expected {expected_support!r}')


def _view_safe(viewer, view_name, output, where):
    try:
        return viewer(output)
    except Exception as error:                           # noqa: BLE001 - view error is never a production refusal
        raise WitnessError(f'{where}: view {view_name!r} raised {type(error).__name__}: {error}') from error


def _wire_route(site, upstream, upstream_callable, field, view, expected, rules_kwarg, binding_kind, decision_view,
                build_binding, build_fold, build_encode, scenario, sha256):
    """Non-raising production-route mode for WIRE_ROUTE_ROWS: uses the closed inventory's pinned fold/encode/consumer
    callables, pinned BINDING/STATIC/DYNAMIC roles, helper-owned multi-chunk fold -> encode handoff, catalog/alias
    and namespace-word authentication, static before/after revalidation, optional April-absent path handling, and
    April->December decision swap sensitivity on the site's own consequence_key."""
    from tests import replay_rule_enrolment as table
    rows = getattr(table, 'WIRE_ROUTE_ROWS', {})
    if not isinstance(rows, dict) or (field, site) not in rows:
        raise WitnessError(f'{site}: non-raising route mode is allowed only for a row in WIRE_ROUTE_ROWS')
    spec = rows[(field, site)]
    up = production(upstream_callable)
    fold_fn = production(spec['fold_callable'])
    encode_fn = production(spec['encode_callable'])
    consumer_fn = production(spec['consumer_callable'])
    if _module_path(up) != upstream:
        raise WitnessError(f'{site}: upstream callable {upstream_callable} is not defined in {upstream}')
    if _module_path(consumer_fn) != site:
        raise WitnessError(f'{site}: consumer callable {spec["consumer_callable"]} is not defined in {site}')
    _require_explicit_binding_param(up, rules_kwarg, upstream)
    _validate_route_roles(spec, fold_fn, encode_fn, site)
    mode = spec['mode']
    consequence_key = spec['consequence_key']
    viewer = _bound('view', site, view).function
    dec_viewer = _bound('view', upstream, decision_view).function if decision_view is not None else (lambda v: v)
    binding_builder = _bound('builder', site, build_binding).function if build_binding is not None else None
    encode_builder = _bound('builder', site, build_encode).function
    fold_builder = _bound('builder', site, build_fold).function if mode == 'pair' else None
    if set(expected) != set(rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{site}: expected outputs must give both revisions')
    for r in rr.DESCRIBED_REVISIONS:
        if _refusal_expected(expected[r]) is not None:
            raise WitnessError(f'{site}: route mode is non-raising; refusals are not allowed')
        if not isinstance(expected[r], dict) or consequence_key not in expected[r]:
            raise WitnessError(f'{site}: expected[{r[:8]}] must carry the site consequence key {consequence_key!r}')
        _nonempty(expected[r][consequence_key], f'{site}: expected[{r[:8]}][{consequence_key}]')
    rev_a, rev_b = rr.DESCRIBED_REVISIONS
    if not differs(expected[rev_a][consequence_key], expected[rev_b][consequence_key],
                   f'{site}: expected {consequence_key} consequences'):
        raise WitnessError(f'{site}: expected {consequence_key} consequences must differ between revisions')
    recording = load_scenario(scenario, sha256)
    if recording.get('field') != field:
        raise WitnessError(f'{site}: the scenario {scenario} was recorded for {recording.get("field")!r}')
    _nonempty(recording.get('inputs'), f'{site}: shared route inputs')
    compile_inputs = recording.get('compile_inputs')
    if binding_builder is not None:
        _nonempty(compile_inputs, f'{site}: fixed non-revision compile_inputs')
    enc_sig = inspect.signature(encode_fn)
    enc_roles = spec['encode_roles']
    fold_sig = inspect.signature(fold_fn) if mode == 'pair' else None
    fold_roles = spec['fold_roles'] if mode == 'pair' else {}
    key_projections = {((k,) if type(k) is str else k): v for k, v in spec.get('key_projections', {}).items()}
    holder_binding_kind = spec.get('holder_binding_kind') or binding_kind
    if spec.get('holder_binding_kind') is not None and binding_kind != 'revision':
        raise WitnessError(f'{site}: pinned compiled->revision route requires binding_kind=\'revision\', got {binding_kind!r}')
    rev_extractor = production(spec['revision_extractor']) if spec.get('revision_extractor') else None
    facts_producer = production(spec['facts_producer']) if spec.get('facts_producer') else None
    rng_params = tuple(spec.get('rng_params', ()))
    accumulator_params = tuple(spec.get('accumulator_params', ()))
    counter_producer = production(spec['counter_producer']) if spec.get('counter_producer') else None
    counter_kwarg = spec.get('counter_rules_kwarg', rules_kwarg)
    fresh_root_param = spec.get('fresh_root_param')
    root_proxy_fields = tuple(spec.get('root_proxy_fields', ()))
    observed = {}
    raw_outs = {}
    catalogs = {}
    static_before = {}
    static_after = {}
    static_objs = {}
    rng_objs = {}
    rng_states = {}
    root_objs = {}
    root_snaps = {}

    def _project_facts_for_cmp(facts_obj, label):
        fc = copy.deepcopy(facts_obj)
        for kp_path, kp_kind in key_projections.items():
            if kp_path[0] == 'facts' and len(kp_path) > 1:
                val = _get_path(fc, kp_path[1:], label)
                if type(val) is dict:
                    fc = _set_path(fc, kp_path[1:], _project_tuple_keys(val, kp_kind, f'{label}:{kp_path!r}'), label)
        return fc

    def _build_encode_checked(rev_id, rev_binding, rev_holder):
        rets = []
        facts_rets = []
        if counter_producer is not None:
            built, cp_entries, rets = _trace_counter_producer(
                counter_producer.__code__, counter_kwarg, rev_id, rev_binding, binding_kind, site,
                lambda: encode_builder(copy.deepcopy(recording['inputs']), rev_holder))
            if not cp_entries or not all(ok for _, ok in cp_entries) or not rets:
                raise WitnessError(f'{site}: at {rev_id[:8]} encode builder fabricated counters without running '
                                   f'{spec["counter_producer"]} with this revision\'s {binding_kind} binding')
        elif facts_producer is not None:
            built, facts_rets = _trace_facts_producer(
                facts_producer.__code__,
                lambda: encode_builder(copy.deepcopy(recording['inputs']), rev_holder))
            if not facts_rets:
                raise WitnessError(f'{site}: at {rev_id[:8]} encode builder fabricated facts without running '
                                   f'{spec["facts_producer"]}')
        else:
            built = encode_builder(copy.deepcopy(recording['inputs']), rev_holder)
        if not isinstance(built, dict):
            raise WitnessError(f'{site}: encode builder must return a dict of arguments at {rev_id[:8]}')
        kw = dict(built.get('kwargs', {}))
        if facts_rets and 'facts' in kw:
            p_act = _project_facts_for_cmp(kw['facts'], f'{site}:facts_actual')
            p_prd = _project_facts_for_cmp(facts_rets[-1], f'{site}:facts_produced')
            c_act, c_prd = _strip_common_none(p_act, p_prd)
            if not same({'facts': c_act, 'tag': 'facts'}, {'facts': c_prd, 'tag': 'facts'}, f'{site}: facts provenance'):
                raise WitnessError(f'{site}: at {rev_id[:8]} facts do not match {spec["facts_producer"]} output')
        if rets and 'detached' in kw:
            produced = rets[-1]
            for cpath in spec['decision_paths']:
                if cpath[0] == 'detached':
                    actual_c = _get_path(kw['detached'], cpath[1:], site)
                    prod_c = _get_path(produced, cpath[1:], site)
                    if not same(actual_c, prod_c, f'{site}: counter provenance {cpath!r}'):
                        raise WitnessError(f'{site}: at {rev_id[:8]} detached counters at {cpath!r} do not match '
                                           f'{spec["counter_producer"]} output')
        return kw
    for r in rr.DESCRIBED_REVISIONS:
        holder_binding = _derive_binding(r, holder_binding_kind)
        binding = _derive_binding(r, binding_kind)
        holder = holder_binding if binding_builder is None else binding_builder(copy.deepcopy(compile_inputs), holder_binding)
        _authenticate_binding_holder(holder, holder_binding, holder_binding_kind, site)
        catalogs[r] = holder
        up_returns_all = []
        final_state = None
        if mode == 'pair':
            fold_spec = fold_builder(copy.deepcopy(recording['inputs']), holder)
            if not isinstance(fold_spec, dict) or not fold_spec.get('chunks'):
                raise WitnessError(f'{site}: fold builder must provide at least one chunk at {r[:8]}')
            if 'state' in fold_roles and 'initial_state' not in fold_spec:
                raise WitnessError(f'{site}: fold builder must provide initial_state at {r[:8]}')
            chunks = list(fold_spec['chunks'])
            extra_fold = dict(fold_spec.get('kwargs', {}))
            for pname, role in fold_roles.items():
                if role == 'binding' and pname in extra_fold:
                    raise WitnessError(f'{site}: fold binding parameter {pname!r} is reserved for the helper')
            state = copy.deepcopy(fold_spec.get('initial_state'))
            any_up = False
            for idx, chunk in enumerate(chunks):
                fkw = dict(extra_fold)
                for pname, role in fold_roles.items():
                    if role == 'binding':
                        fkw[pname] = holder
                    elif role == 'dynamic':
                        if pname == 'state':
                            fkw[pname] = copy.deepcopy(state)
                        elif pname == 'chunk':
                            fkw[pname] = copy.deepcopy(chunk)
                        elif isinstance(chunk, dict) and pname in chunk:
                            fkw[pname] = copy.deepcopy(chunk[pname])
                        elif pname in fkw:
                            fkw[pname] = copy.deepcopy(fkw[pname])
                fbound = fold_sig.bind(**fkw)
                fbound.apply_defaults()
                for pname, role in fold_roles.items():
                    if role == 'static':
                        key = f'fold:{pname}'
                        static_objs.setdefault(key, {})[r] = fbound.arguments[pname]
                        static_before.setdefault(key, {})[r] = _validate_static_object(
                            fbound.arguments[pname], f'{site}:{key}')
                raw_fold, up_entries, up_rets = _trace_pair_stage(
                    fold_fn.__code__, up.__code__, rules_kwarg, binding, binding_kind,
                    lambda b=fbound: fold_fn(*b.args, **b.kwargs))
                if spec.get('fold_returns_error'):
                    if type(raw_fold) is not tuple or len(raw_fold) != 2:
                        raise WitnessError(f'{site}: fold chunk {idx} at {r[:8]} must return (state, error)')
                    state, fold_error = raw_fold
                    if fold_error is not None and _any_true_or_positive(fold_error):
                        raise WitnessError(f'{site}: fold chunk {idx} at {r[:8]} returned nonzero fold error')
                else:
                    state = raw_fold
                for pname, role in fold_roles.items():
                    if role == 'static':
                        key = f'fold:{pname}'
                        snap_after = _snapshot_static(fbound.arguments[pname], f'{site}:{key}')
                        if snap_after != static_before[key][r]:
                            raise WitnessError(f'{site}: static fold parameter {pname!r} was mutated in place')
                        static_after.setdefault(key, {})[r] = snap_after
                if up_entries:
                    if not all(ok for _, ok, _ in up_entries):
                        raise WitnessError(f'{site}: at {r[:8]} chunk {idx} entered {upstream_callable} with the '
                                           f'wrong {binding_kind} binding')
                    any_up = True
                    up_returns_all.extend(up_rets)
                if hasattr(state, 'error') and state.error is not None and _any_true_or_positive(state.error):
                    raise WitnessError(f'{site}: fold chunk {idx} at {r[:8]} produced nonzero fold error')
                if isinstance(state, dict) and 'error' in state and _any_true_or_positive(state['error']):
                    raise WitnessError(f'{site}: fold chunk {idx} at {r[:8]} produced nonzero fold error')
            if not any_up or not up_returns_all:
                raise WitnessError(f'{site}: at {r[:8]} fold {spec["fold_callable"]} did not execute '
                                   f'{upstream_callable} with the derived {binding_kind} binding')
            final_state = state
        ekw = _build_encode_checked(r, binding, holder)
        fresh_root_check_obj = None
        fresh_root_pre_snap = None
        if fresh_root_param is not None:
            if fresh_root_param not in ekw:
                raise WitnessError(f'{site}: encode builder did not supply pinned fresh_root_param {fresh_root_param!r}')
            root_1 = ekw[fresh_root_param]
            ekw_2 = _build_encode_checked(r, binding, holder)
            root_2 = ekw_2.get(fresh_root_param)
            if root_1 is root_2:
                raise WitnessError(f'{site}: at {r[:8]} reused Root instance across fresh builds')
            snap_1 = _project_fresh_root(root_1, root_proxy_fields, f'{site}:{r[:8]}:build1')
            snap_2 = _project_fresh_root(root_2, root_proxy_fields, f'{site}:{r[:8]}:build2')
            c1, c2 = _strip_common_none(snap_1, snap_2)
            if not same({'root': c1, 'tag': 'root'}, {'root': c2, 'tag': 'root'}, f'{site}: fresh Root builds at {r[:8]}'):
                raise WitnessError(f'{site}: at {r[:8]} rebuilt Root differs from first build')
            root_objs[r] = root_1
            root_snaps[r] = snap_1
            fresh_root_check_obj = root_2
            fresh_root_pre_snap = snap_1
        if mode == 'pair' and spec['state_slot'] in ekw:
            raise WitnessError(f'{site}: encode state_slot {spec["state_slot"]!r} is reserved for the fold\'s returned state')
        for pname, role in enc_roles.items():
            if role == 'binding' and pname in ekw:
                raise WitnessError(f'{site}: encode binding parameter {pname!r} is reserved for the helper')
        if mode == 'pair':
            ekw[spec['state_slot']] = final_state
        for pname, role in enc_roles.items():
            if role == 'binding':
                ekw[pname] = holder
            elif role == 'dynamic' and pname in ekw and (mode != 'pair' or pname != spec['state_slot']):
                if pname not in rng_params and pname != fresh_root_param:
                    ekw[pname] = copy.deepcopy(ekw[pname])
        ebound = enc_sig.bind(**ekw)
        ebound.apply_defaults()
        # Verify same authenticated catalog object within this revision, and authenticate nested binding_paths.
        for pname, role in enc_roles.items():
            if role == 'binding' and ebound.arguments[pname] is not holder:
                raise WitnessError(f'{site}: encode binding parameter {pname!r} is not the revision\'s authenticated holder')
        for bpath in spec['binding_paths']:
            actual_word = _get_path(ebound.arguments, bpath, site)
            expected_word = _catalog_namespace_word(holder, bpath)
            if not _namespace_binding_matches(actual_word, expected_word, f'{site}: namespace binding {bpath!r}'):
                raise WitnessError(f'{site}: namespace binding at {bpath!r} does not match the authenticated catalog')
        # Snapshot static params before encode; validate rng entry states and fresh accumulators.
        for pname, role in enc_roles.items():
            if role == 'static':
                val = ebound.arguments[pname]
                snap = _validate_static_object(val, f'{site}:{pname}')
                static_objs.setdefault(pname, {})[r] = val
                static_before.setdefault(pname, {})[r] = snap
        for rp in rng_params:
            rng_val = ebound.arguments[rp]
            rng_objs.setdefault(rp, {})[r] = rng_val
            rng_states.setdefault(rp, {})[r] = _rng_state_evidence(rng_val, f'{site}:{rp}')
        for ap in accumulator_params:
            aval = ebound.arguments[ap]
            if aval is not None and not (type(aval) is list and len(aval) == 0):
                raise WitnessError(f'{site}: accumulator parameter {ap!r} must start as None or []')
        # Snapshot dynamic args before encode for cross-revision comparison & decision swap.
        dyn_snapshot = {}
        for p, role in enc_roles.items():
            if role != 'dynamic':
                continue
            if p in rng_params:
                dyn_snapshot[p] = rng_states[p][r]
            elif p in accumulator_params:
                dyn_snapshot[p] = None
            elif p == fresh_root_param:
                dyn_snapshot[p] = copy.deepcopy(fresh_root_pre_snap)
            else:
                dyn_snapshot[p] = copy.deepcopy(ebound.arguments[p])
        if mode == 'pair':
            capture_cons = consequence_key == 'sleep_support'
            raw_out, cons_entries, cons_rets = _trace_pair_stage(
                encode_fn.__code__, consumer_fn.__code__, None, None, None,
                lambda b=ebound: encode_fn(*b.args, **b.kwargs), capture_locals=capture_cons)
            if not cons_entries:
                raise WitnessError(f'{site}: at {r[:8]} {spec["encode_callable"]} did not execute consumer '
                                   f'{spec["consumer_callable"]}')
            if capture_cons:
                _check_sleep_support_linkage(site, r[:8], dyn_snapshot.get('origins'),
                                             cons_entries, cons_rets, expected[r][consequence_key])
        elif rev_extractor is not None:
            raw_out, ext_recs, tgt_entries, up_rets = _trace_extracted_revision_chain(
                encode_fn.__code__, rev_extractor.__code__, up.__code__, rules_kwarg, holder,
                binding, binding_kind, lambda b=ebound: encode_fn(*b.args, **b.kwargs))
            if not ext_recs or not all(cat_ok and ret_ok for cat_ok, ret_ok, _ in ext_recs):
                raise WitnessError(f'{site}: at {r[:8]} {spec["encode_callable"]} did not extract revision via '
                                   f'{spec["revision_extractor"]} on the authenticated catalog')
            if not tgt_entries or not up_rets:
                raise WitnessError(f'{site}: at {r[:8]} {spec["encode_callable"]} did not execute '
                                   f'{upstream_callable} with the extracted revision')
            if not all(b_ok for _, b_ok, _ in tgt_entries):
                raise WitnessError(f'{site}: at {r[:8]} {upstream_callable} received the wrong {binding_kind} binding')
            if not all(chained_ok for chained_ok, _, _ in tgt_entries):
                raise WitnessError(f'{site}: at {r[:8]} {upstream_callable} had a disconnected call or substituted revision')
            if not all(p_ok for _, _, p_ok in tgt_entries):
                raise WitnessError(f'{site}: at {r[:8]} {upstream_callable} ran with empty pressured_calls')
            up_returns_all.extend(up_rets)
        else:
            raw_out, up_entries, up_rets = _trace_pair_stage(
                encode_fn.__code__, up.__code__, rules_kwarg, binding, binding_kind,
                lambda b=ebound: encode_fn(*b.args, **b.kwargs))
            if not up_entries or not all(ok for _, ok, _ in up_entries) or not up_rets:
                raise WitnessError(f'{site}: at {r[:8]} {spec["encode_callable"]} did not execute '
                                   f'{upstream_callable} with the derived {binding_kind} binding')
            up_returns_all.extend(up_rets)
        # Revalidate static params and fresh Root immutable pre/post snapshots after encode.
        for pname, role in enc_roles.items():
            if role == 'static':
                snap_after = _snapshot_static(ebound.arguments[pname], f'{site}:{pname}')
                if snap_after != static_before[pname][r]:
                    raise WitnessError(f'{site}: static parameter {pname!r} was mutated in place during {r[:8]} route')
                static_after.setdefault(pname, {})[r] = snap_after
        if fresh_root_param is not None:
            snap_post = _project_fresh_root(root_objs[r], root_proxy_fields, f'{site}:{r[:8]}:post')
            snap_2_post = _project_fresh_root(fresh_root_check_obj, root_proxy_fields, f'{site}:{r[:8]}:build2_post')
            p_pre, p_post = _strip_common_none(fresh_root_pre_snap, snap_post)
            p_pre2, p_post2 = _strip_common_none(fresh_root_pre_snap, snap_2_post)
            if (not same({'root': p_pre, 'tag': 'root'}, {'root': p_post, 'tag': 'root'}, f'{site}: Root post snapshot')
                    or not same({'root': p_pre2, 'tag': 'root'}, {'root': p_post2, 'tag': 'root'}, f'{site}: Root build2 post snapshot')):
                raise WitnessError(f'{site}: at {r[:8]} shared mutable backing or mutation changed Root snapshot')
        _check_clean_flags(raw_out, f'{site}: {r[:8]} raw output')
        got = _view_safe(viewer, view, raw_out, f'{site}: {r[:8]}')
        _check_clean_flags(got, f'{site}: {r[:8]} viewed output')
        if not isinstance(got, dict) or consequence_key not in got:
            raise WitnessError(f'{site}: viewed output at {r[:8]} lacks consequence key {consequence_key!r}')
        _nonempty(got[consequence_key], f'{site}: viewed {consequence_key} at {r[:8]}')
        if not same(got[consequence_key], expected[r][consequence_key], f'{site}: {consequence_key} at {r[:8]}'):
            raise WitnessError(f'{site}: at {r[:8]} {consequence_key} is {got[consequence_key]!r}, expected '
                               f'{expected[r][consequence_key]!r}')
        if mode == 'internal':
            dec_leaf = dec_viewer(up_returns_all[-1])
        else:
            dec_leaf = {}
            for p in spec['decision_paths']:
                val = _get_path(dyn_snapshot, p, site)
                if p in key_projections:
                    val = _project_tuple_keys(val, key_projections[p], f'{site}:{p!r}')
                dec_leaf['.'.join(str(s) for s in p)] = val
        _nonempty(dec_leaf, f'{upstream}: decision leaves at {r[:8]}')
        observed[r] = (dec_leaf, got, dyn_snapshot, ebound)
        raw_outs[r] = raw_out
    # Cross-revision catalog config check (same non-revision compilation configuration).
    cfg_a = getattr(catalogs[rev_a], 'config', None) if not isinstance(catalogs[rev_a], (dict, MappingProxyType)) else catalogs[rev_a].get('config')
    cfg_b = getattr(catalogs[rev_b], 'config', None) if not isinstance(catalogs[rev_b], (dict, MappingProxyType)) else catalogs[rev_b].get('config')
    if (cfg_a is not None or cfg_b is not None) and not same(cfg_a, cfg_b, f'{site}: catalog compilation config'):
        raise WitnessError(f'{site}: the two revision catalogs do not share the same compilation configuration')
    # Static params must be the exact same object across revisions and unchanged across both runs.
    for pname in static_objs:
        if static_objs[pname][rev_a] is not static_objs[pname][rev_b]:
            raise WitnessError(f'{site}: static parameter {pname!r} is not the same object across revisions')
        if static_before[pname][rev_a] != static_after[pname][rev_b]:
            raise WitnessError(f'{site}: static parameter {pname!r} changed between the two revision routes')
    # rng params must be fresh distinct instances with identical entry getstate().
    for rp in rng_params:
        if rng_objs[rp][rev_a] is rng_objs[rp][rev_b]:
            raise WitnessError(f'{site}: rng parameter {rp!r} must be a fresh random.Random per route')
        if not same(rng_states[rp][rev_a], rng_states[rp][rev_b], f'{site}: {rp} entry state'):
            raise WitnessError(f'{site}: rng parameter {rp!r} entry getstate() differs between revisions')
    if fresh_root_param is not None and root_objs[rev_a] is root_objs[rev_b]:
        raise WitnessError(f'{site}: reused Root instance across revisions')
    # Decision leaves must genuinely differ (not solely via optional_absent_paths such as ItemState.knocked).
    if not differs(observed[rev_a][0], observed[rev_b][0], f'{upstream}: substantive decision leaves'):
        raise WitnessError(f'{upstream}: substantive decision leaves do not differ between revisions')
    if not differs(observed[rev_a][1][consequence_key], observed[rev_b][1][consequence_key],
                   f'{site}: {consequence_key} outputs'):
        raise WitnessError(f'{site}: {consequence_key} does not differ between revisions')
    if consequence_key == 'copied_charges' and rev_extractor is not None:
        _check_copied_pp_used_delta(raw_outs[rev_a], raw_outs[rev_b], observed[rev_a][3].arguments['owner'], site)
    if consequence_key == 'sleep_support':
        if fresh_root_param is not None:
            _check_root_sleep_projection_linkage(root_snaps[rev_a], root_snaps[rev_b], site, 'revisions')
        else:
            for cpath in spec['decision_paths']:
                if len(cpath) >= 2 and cpath[-1] in ('sleep_turns', 'sleep_skipped_turns'):
                    ca = _np().asarray(_get_path(observed[rev_a][2], cpath, site))
                    cb = _np().asarray(_get_path(observed[rev_b][2], cpath, site))
                    if ca.shape != cb.shape:
                        raise WitnessError(f'{site}: {cpath!r} shape changed between revisions')
                    changed = int(_np().sum(ca != cb))
                    if changed > 1:
                        raise WitnessError(f'{site}: an unrelated dynamic input or slot changed in {cpath!r}')
    # Non-decision dynamic parameters must match exactly outside decision_paths, binding_paths, optional_absent_paths.
    dyn_a, dyn_b = copy.deepcopy(observed[rev_a][2]), copy.deepcopy(observed[rev_b][2])
    for opt_path in spec['optional_absent_paths']:
        va = _get_path(dyn_a, opt_path, site)
        vb = _get_path(dyn_b, opt_path, site)
        if va is not None and vb is None:
            raise WitnessError(f'{site}: optional_absent_path {opt_path!r} must only be absent at the champion revision')
        dyn_a = _set_path(dyn_a, opt_path, '__OPT_ABSENT__', site)
        dyn_b = _set_path(dyn_b, opt_path, '__OPT_ABSENT__', site)
    for mpath in spec['decision_paths'] + spec['binding_paths']:
        dyn_a = _mask_leaf(dyn_a, mpath, site)
        dyn_b = _mask_leaf(dyn_b, mpath, site)
    for kp_path, proj_kind in key_projections.items():
        va = _get_path(dyn_a, kp_path, site)
        vb = _get_path(dyn_b, kp_path, site)
        if va is None and vb is None:
            continue
        if type(va) is dict:
            dyn_a = _set_path(dyn_a, kp_path, _project_tuple_keys(va, proj_kind, f'{site}:{kp_path!r}'), site)
        if type(vb) is dict:
            dyn_b = _set_path(dyn_b, kp_path, _project_tuple_keys(vb, proj_kind, f'{site}:{kp_path!r}'), site)
    clean_a, clean_b = _strip_common_none(dyn_a, dyn_b)
    if not same({'dynamic': clean_a, 'tag': 'dyn'}, {'dynamic': clean_b, 'tag': 'dyn'},
                f'{site}: non-decision dynamic inputs'):
        raise WitnessError(f'{site}: an unrelated dynamic input or slot changed between revisions')
    # April -> December decision swap on pair rows (keeping April's catalog, bindings, static and other inputs fixed).
    if mode == 'pair':
        import random
        swap_args = dict(observed[rev_a][3].arguments)
        swap_root_obj = None
        swap_root_pre = None
        if fresh_root_param is not None:
            dec_binding = _derive_binding(rev_b, binding_kind)
            ekw_swap = _build_encode_checked(rev_b, dec_binding, catalogs[rev_b])
            swap_root_obj = ekw_swap.get(fresh_root_param)
            if swap_root_obj is root_objs[rev_b] or swap_root_obj is root_objs[rev_a]:
                raise WitnessError(f'{site}: reused Root instance on decision swap')
            swap_root_pre = _project_fresh_root(swap_root_obj, root_proxy_fields, f'{site}:swap:pre')
            c_sw, c_dec = _strip_common_none(swap_root_pre, root_snaps[rev_b])
            if not same({'root': c_sw, 'tag': 'root'}, {'root': c_dec, 'tag': 'root'}, f'{site}: swap vs December Root'):
                raise WitnessError(f'{site}: rebuilt December Root on swap differs from December route')
            # Field-by-field proof against April's Root: ONLY registered decision leaves may differ.
            m_sw, m_apr = copy.deepcopy(swap_root_pre), copy.deepcopy(root_snaps[rev_a])
            for dpath in spec['decision_paths']:
                if dpath[0] == fresh_root_param:
                    m_sw = _mask_leaf(m_sw, dpath[1:], site)
                    m_apr = _mask_leaf(m_apr, dpath[1:], site)
            cm_sw, cm_apr = _strip_common_none(m_sw, m_apr)
            if not same({'root': cm_sw, 'tag': 'root'}, {'root': cm_apr, 'tag': 'root'},
                        f'{site}: swap Root non-decision fields'):
                raise WitnessError(f'{site}: swap Root differs from April Root outside registered decision leaves')
            if consequence_key == 'sleep_support':
                _check_root_sleep_projection_linkage(root_snaps[rev_a], swap_root_pre, site, 'swap')
        for p, role in enc_roles.items():
            if role == 'dynamic':
                if p in rng_params:
                    fresh_rng = random.Random()
                    st = rng_states[p][rev_a]
                    fresh_rng.setstate((st['version'], tuple(st['internal']), st['gauss']))
                    swap_args[p] = fresh_rng
                elif p in accumulator_params:
                    swap_args[p] = [] if type(observed[rev_a][3].arguments[p]) is list else None
                elif p == fresh_root_param:
                    swap_args[p] = swap_root_obj
                else:
                    swap_args[p] = copy.deepcopy(observed[rev_a][2][p])
        for dpath in spec['decision_paths']:
            if fresh_root_param is not None and dpath[0] == fresh_root_param:
                continue
            swap_args = _set_path(swap_args, dpath, copy.deepcopy(_get_path(observed[rev_b][2], dpath, site)), site)
        sbound = enc_sig.bind(**swap_args)
        sbound.apply_defaults()
        capture_cons = consequence_key == 'sleep_support'
        swap_raw, swap_cons, swap_cons_rets = _trace_pair_stage(
            encode_fn.__code__, consumer_fn.__code__, None, None, None,
            lambda b=sbound: encode_fn(*b.args, **b.kwargs), capture_locals=capture_cons)
        if fresh_root_param is not None:
            swap_root_post = _project_fresh_root(swap_root_obj, root_proxy_fields, f'{site}:swap:post')
            p_sw_pre, p_sw_post = _strip_common_none(swap_root_pre, swap_root_post)
            if not same({'root': p_sw_pre, 'tag': 'root'}, {'root': p_sw_post, 'tag': 'root'},
                        f'{site}: swap Root post snapshot'):
                raise WitnessError(f'{site}: shared mutable backing or mutation changed swap Root snapshot')
        if not swap_cons:
            raise WitnessError(f'{site}: decision-swap invocation did not execute {spec["consumer_callable"]}')
        if capture_cons:
            _check_sleep_support_linkage(site, 'swap', swap_args.get('origins'),
                                         swap_cons, swap_cons_rets, expected[rev_b][consequence_key])
        _check_clean_flags(swap_raw, f'{site}: swapped raw output')
        swap_got = _view_safe(viewer, view, swap_raw, f'{site}: decision swap')
        _check_clean_flags(swap_got, f'{site}: swapped viewed output')
        if not isinstance(swap_got, dict) or consequence_key not in swap_got:
            raise WitnessError(f'{site}: decision-swap output lacks {consequence_key!r}')
        if not same(swap_got[consequence_key], expected[rev_b][consequence_key],
                    f'{site}: decision-swap {consequence_key}'):
            raise WitnessError(f'{site}: decision swap gives {swap_got[consequence_key]!r}, expected '
                               f'{expected[rev_b][consequence_key]!r}')
        if not differs(swap_got[consequence_key], observed[rev_a][1][consequence_key],
                       f'{site}: decision-swap discrimination'):
            raise WitnessError(f'{site}: decision swap did not change {consequence_key}')


def _refusing_frame(error, code):
    """The innermost traceback frame of `code` the error passed through, or None."""
    found, tb = None, error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is code:
            found = tb.tb_frame
        tb = tb.tb_next
    return found


def _wire_end_to_end(site, callable, upstream, upstream_callable, field, decision, view, expected, args, kwargs,
                     upstream_args, upstream_kwargs, rules_kwarg, scenario, sha256, build,
                     binding_kind='record', decision_view=None):
    from tests import replay_rule_enrolment as table
    if (field, site) not in tuple(getattr(table, 'RAISING_WIRE_ROWS', ())):
        raise WitnessError(f'{site}: the end-to-end form is allowed only for a row in RAISING_WIRE_ROWS')
    fn, up = production(callable), production(upstream_callable)
    if _module_path(fn) != site or _module_path(up) != upstream:
        raise WitnessError(f'{site}: the site and upstream callables must be defined in the site and upstream modules')
    viewer = _bound('view', site, view).function
    builder = _bound('builder', site, build).function
    _require_explicit_binding_param(up, rules_kwarg, upstream)
    if decision is not None or decision_view is not None or args or kwargs or upstream_args or upstream_kwargs:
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
        binding = _derive_binding(r, binding_kind)
        _nonempty(records[r].get('inputs'), f'{site}: the recorded input at {r[:8]}')
        closed = getattr(table, 'CLOSED_UPSTREAM_REFUSAL_ROWS', {}).get((field, site))
        if closed is not None and refusals[r] is not None:
            # Only this row's successor leg: its site is unreachable there, refused at its own admission.
            _closed_upstream_refusal(site, r, closed, builder, copy.deepcopy(records[r]['inputs']), fn, up, refusals[r])
            continue
        built = builder(copy.deepcopy(records[r]['inputs']))
        if not isinstance(built, dict) or not (built.get('args') or built.get('kwargs')):
            raise WitnessError(f'{site}: the builder gives no input at {r[:8]}')
        a, kw = list(built.get('args', ())), dict(built.get('kwargs', {}))
        raised = None
        try:
            # The upstream must be entered with this revision's helper-derived binding itself.
            output, entries = _reached(up.__code__, rules_kwarg, binding, binding_kind, lambda: fn(*a, **kw))
        except Exception as error:                       # noqa: BLE001 - the consequence under test
            entries, raised = getattr(error, '__witness_entries__', []), error
        # Every entry into the upstream on this path received this revision's binding, and there was at least one.
        if not entries or not all(ok for _, ok in entries):
            raise WitnessError(f'{site}: at {r[:8]} the site path does not reach {upstream_callable} with that '
                               f'revision\'s {binding_kind} binding on every call')
        if refusals[r] is not None:
            # Only a refusal raised inside the upstream qualifies, by the very invocation observed entering with this
            # revision's binding; the upstream's refusal ends the site's path here.
            if raised is None:
                raise WitnessError(f'{site}: at {r[:8]} the path returns, expected the upstream\'s refusal')
            frame = _refusing_frame(raised, up.__code__)
            if frame is None or not any(f is frame and ok for f, ok in entries):
                label = 'record' if binding_kind == 'record' else f'{binding_kind} binding'
                raise WitnessError(f'{site}: at {r[:8]} the refusal was not raised by an upstream call that received '
                                   f'this revision\'s {label}') from raised
            _check_refusal(site, r, raised, refusals[r], up.__code__)
        elif raised is not None:
            raise WitnessError(f'{site}: at {r[:8]} the path raises {type(raised).__name__}: {raised}, where a '
                               f'value is expected') from raised
        else:
            got = viewer(output)                         # the view runs outside the production call
            _nonempty(got, f'{site}: the site\'s output at {r[:8]}')
            if not same(got, expected[r], f'{site}: the site\'s output at {r[:8]}'):
                raise WitnessError(f'{site}: at {r[:8]} the site gives {got!r}, expected {expected[r]!r}')



CLOSED_REFUSAL_KEYS = frozenset({'origin', 'guard', 'refusal', 'reason', 'set_source', 'successor_fold', 'kernel_evidence'})


def _closed_upstream_refusal(site, revision, closed, builder, inputs, fn, up, refusal):
    """The successor leg of a CLOSED_UPSTREAM_REFUSAL_ROWS row, checked: the builder constructs the row's declared
    successor inputs (a contract at this revision, its verified bound source) and the site's own admission refuses by
    the row's exact refusal, raised in the row's origin function by the row's guard, before the site or its upstream is
    entered. A successful construction, any entry into the site or upstream, another type or reason, another origin, a
    different guard, an unverified or substituted source, or inputs at another revision fail the witness."""
    if type(closed) is not dict or set(closed) != CLOSED_REFUSAL_KEYS:
        raise WitnessError(f'{site}: a closed upstream refusal row names exactly {sorted(CLOSED_REFUSAL_KEYS)}')
    error_type, reason = refusal
    origin, refusal_type = resolve(closed['origin']), resolve(closed['refusal'])
    if error_type is not refusal_type or reason != closed['reason']:
        raise WitnessError(f'{site}: at {revision[:8]} the expected refusal is not the closed row\'s refusal')
    watched = {fn.__code__: fn.__name__, up.__code__: up.__name__}
    entered = []

    def profile(frame, event, arg):
        if event == 'call' and frame.f_code in watched:
            entered.append(watched[frame.f_code])

    previous = sys.getprofile()
    sys.setprofile(profile)
    raised = None
    try:
        builder(inputs)
    except Exception as error:                           # noqa: BLE001 - the consequence under test
        raised = error
    finally:
        sys.setprofile(previous)
    if raised is None:
        raise WitnessError(f'{site}: at {revision[:8]} the successor construction succeeded; the closed refusal no '
                           f'longer holds')
    if entered:
        raise WitnessError(f'{site}: at {revision[:8]} {entered} ran before the refusal') from raised
    if type(raised) is not refusal_type or raised.args != (closed['reason'],):
        raise WitnessError(f'{site}: at {revision[:8]} the path raises {type(raised).__name__}{raised.args!r}, not '
                           f'the closed refusal') from raised
    last = raised.__traceback__
    while last is not None and last.tb_next is not None:
        last = last.tb_next
    if last is None or last.tb_frame.f_code is not origin.__code__:
        raise WitnessError(f'{site}: at {revision[:8]} the refusal was not raised in {closed["origin"]}') from raised
    lines, start = inspect.getsourcelines(origin)
    index = last.tb_lineno - start
    if not 1 <= index < len(lines) or lines[index - 1].strip() != closed['guard']:
        raise WitnessError(f'{site}: at {revision[:8]} the refusal was raised by another guard of '
                           f'{closed["origin"]}') from raised
    from gpu_engine import search_world_source as world_source, v4_encoder
    local = last.tb_frame.f_locals
    pin = local.get('encoder_pin')
    if (type(pin) is not world_source.WorldPin or pin.verified is not world_source._SEAL
            or pin.name != closed['set_source']):
        raise WitnessError(f'{site}: at {revision[:8]} the refused source is not the verified {closed["set_source"]} '
                           f'pin') from raised
    adapter = local.get('adapter')
    if adapter is None or v4_encoder.catalog_rules(adapter.catalog).revision != revision:
        raise WitnessError(f'{site}: at {revision[:8]} the refused encoder is not this revision\'s') from raised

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
          upstream_kwargs, rules_kwarg='rules', binding_kind='record', decision_view=None,
          build_static=None, build_binding=None, scenario=None, sha256=None):
    fn, up = production(callable), production(upstream_callable)
    if _module_path(fn) != site or _module_path(up) != upstream:
        raise WitnessError(f'{site}: the site and upstream callables must be defined in the site and upstream modules')
    viewer = _bound('view', site, view).function
    dec_viewer = _bound('view', upstream, decision_view).function if decision_view is not None else (lambda v: v)
    _require_explicit_binding_param(up, rules_kwarg, upstream)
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
    # Optional closed-inventory static / site-binding builders for ordinary wire-fold rows (WIRE_DIRECT_SPECS).
    up_static_objs, site_static_objs = {}, {}
    static_snaps_before = {}
    site_binding_builder = None
    allowed_site_bindings = ()
    direct_recording = None
    if build_static is not None or build_binding is not None:
        from tests import replay_rule_enrolment as table
        direct_specs = getattr(table, 'WIRE_DIRECT_SPECS', {})
        if not isinstance(direct_specs, dict) or (field, site) not in direct_specs:
            raise WitnessError(f'{site}: build_static/build_binding is allowed only for a row in WIRE_DIRECT_SPECS')
        dspec = direct_specs[(field, site)]
        if scenario is None or sha256 is None:
            raise WitnessError(f'{site}: build_static/build_binding requires a recorded scenario and sha256')
        direct_recording = load_scenario(scenario, sha256)
        if direct_recording.get('field') != field:
            raise WitnessError(f'{site}: the scenario {scenario} was recorded for {direct_recording.get("field")!r}')
        _nonempty(direct_recording.get('inputs'), f'{site}: shared direct wire-fold inputs')
        if build_static is not None:
            sbuilder = _bound('builder', site, build_static).function
            sbuilt = sbuilder(copy.deepcopy(direct_recording['inputs']))
            if not isinstance(sbuilt, dict):
                raise WitnessError(f'{site}: static builder must return a dict with optional upstream/site mappings')
            up_allowed = set(dspec.get('upstream_static_params', ()))
            site_allowed = set(dspec.get('site_static_params', ()))
            for pname, val in dict(sbuilt.get('upstream', {})).items():
                if pname not in up_allowed:
                    raise WitnessError(f'{site}: upstream static parameter {pname!r} is not pinned in WIRE_DIRECT_SPECS')
                if pname in upstream_kwargs or pname == rules_kwarg:
                    raise WitnessError(f'{site}: upstream static parameter {pname!r} collides with upstream_kwargs/rules')
                static_snaps_before[f'up:{pname}'] = _validate_static_object(val, f'{site}:up:{pname}')
                up_static_objs[pname] = val
            for pname, val in dict(sbuilt.get('site', {})).items():
                if pname not in site_allowed:
                    raise WitnessError(f'{site}: site static parameter {pname!r} is not pinned in WIRE_DIRECT_SPECS')
                if pname in kwargs or pname == decision:
                    raise WitnessError(f'{site}: site static parameter {pname!r} collides with kwargs/decision')
                static_snaps_before[f'site:{pname}'] = _validate_static_object(val, f'{site}:site:{pname}')
                site_static_objs[pname] = val
        if build_binding is not None:
            allowed_site_bindings = tuple(dspec.get('site_binding_params', ()))
            if not allowed_site_bindings:
                raise WitnessError(f'{site}: build_binding is not pinned for {(field, site)!r} in WIRE_DIRECT_SPECS')
            site_binding_builder = _bound('builder', site, build_binding).function
    fn_sig = inspect.signature(fn)
    observed = {}
    for r in rr.DESCRIBED_REVISIONS:
        binding = _derive_binding(r, binding_kind)
        ukw_base = copy.deepcopy(upstream_kwargs)
        ukw_base.update(up_static_objs)
        ua, ukw = _bind_with_rule(up, copy.deepcopy(upstream_args), ukw_base,
                                  rules_kwarg, binding, binding_kind, upstream)
        try:
            made = up(*ua, **ukw)
        except Exception as error:                       # noqa: BLE001 - the consequence under test
            if refusals[r] is None:
                raise WitnessError(f'{site}: at {r[:8]} the upstream raises {type(error).__name__}: {error}, where a '
                                   f'value is expected') from error
            _check_refusal(site, r, error, refusals[r], up.__code__)
            observed[r] = ('raised', error, None)
            continue
        if refusals[r] is not None:
            raise WitnessError(f'{site}: at {r[:8]} the upstream returns {made!r}, expected its refusal')
        dec_leaf = dec_viewer(made)
        _nonempty(dec_leaf, f'{upstream}: the upstream decision at {r[:8]}')
        kw_base = copy.deepcopy(kwargs)
        kw_base.update(site_static_objs)
        if site_binding_builder is not None:
            compiled_b = _derive_binding(r, 'compiled')
            bmap = site_binding_builder(copy.deepcopy(direct_recording['inputs']), compiled_b)
            if not isinstance(bmap, dict) or not bmap:
                raise WitnessError(f'{site}: build_binding must return a non-empty parameter dict at {r[:8]}')
            for bname, bobj in bmap.items():
                if bname not in allowed_site_bindings:
                    raise WitnessError(f'{site}: site binding parameter {bname!r} is not pinned in WIRE_DIRECT_SPECS')
                if bname in kw_base or bname == decision:
                    raise WitnessError(f'{site}: site binding parameter {bname!r} collides with kwargs/static/decision')
                _authenticate_binding_holder(bobj, compiled_b, 'compiled', f'{site}:{bname}')
                kw_base[bname] = bobj
        a, kw = _place_decision(copy.deepcopy(args), kw_base, decision, made, site)
        try:
            fn_sig.bind(*a, **kw)
        except TypeError as error:
            raise WitnessError(f'{site}: decision slot {decision!r} does not bind {fn.__qualname__}: {error}') from error
        got = viewer(fn(*a, **kw))
        _nonempty(got, f'{site}: the site\'s output at {r[:8]}')
        observed[r] = ('value', dec_leaf, got)
    for pname, val in up_static_objs.items():
        if _snapshot_static(val, f'{site}:up:{pname}') != static_snaps_before[f'up:{pname}']:
            raise WitnessError(f'{site}: static upstream parameter {pname!r} was mutated in place')
    for pname, val in site_static_objs.items():
        if _snapshot_static(val, f'{site}:site:{pname}') != static_snaps_before[f'site:{pname}']:
            raise WitnessError(f'{site}: static site parameter {pname!r} was mutated in place')
    values = [observed[r][1] for r in rr.DESCRIBED_REVISIONS if observed[r][0] == 'value']
    if len(values) == 2 and same(*values, where=f'{upstream}: the upstream decisions'):
        raise WitnessError(f'{upstream}: the upstream decision does not change with the rule')
    for r in rr.DESCRIBED_REVISIONS:
        kind, _, got = observed[r]
        if kind == 'value' and not same(got, expected[r], f'{site}: the site\'s output at {r[:8]}'):
            raise WitnessError(f'{site}: with the {r[:8]} decision the site gives {got!r}, expected {expected[r]!r}')
    outputs = [observed[r][2] for r in rr.DESCRIBED_REVISIONS if observed[r][0] == 'value']
    if len(outputs) == 2 and same(*outputs, where=f'{site}: the site\'s outputs'):
        raise WitnessError(f'{site}: the site gives the same output at both revisions')


# ---- engine-global disposition (ENGINE_GLOBAL_ROWS) -------------------------------------------------------

def engine_global_fold_witness(site, *, field, scenario, sha256,
                               build_upstream, build_readout_inputs, build_site_inputs,
                               member_slot, view, december_expected, control_expected):
    data = dict(site=site, field=field, scenario=scenario, sha256=sha256,
                build_upstream=build_upstream, build_readout_inputs=build_readout_inputs,
                build_site_inputs=build_site_inputs, member_slot=member_slot, view=view,
                december_expected=december_expected, control_expected=control_expected)
    _data_only(data, f'{site} engine-global fold witness')
    return _witness('engine_global', data)


def _derive_possession_control(observed_trackers, possession_path, member_slot, site):
    """Derive the paired no-strip control on the returned Trackers by changing ONLY the single boolean coordinate
    at (possession_path, member_slot), leaving every other tracker leaf untouched."""
    full_path = tuple(possession_path) + (member_slot,)
    current = _get_path(observed_trackers, full_path, site)
    current_bool = _bool_leaf(current, f'{site}: the observed possession strip leaf')
    if not same(current_bool, True, f'{site}: the observed possession strip leaf'):
        raise WitnessError(f'{site}: no strip observed at {full_path!r} (got {current!r})')
    flipped = _np().bool_(False) if type(current) is _np().bool_ else False
    control_trackers = _set_path(copy.deepcopy(observed_trackers), full_path, flipped, site)
    _verify_derived_carry(observed_trackers, control_trackers, possession_path, member_slot, site)
    return control_trackers


def _verify_derived_carry(observed_trackers, control_trackers, possession_path, member_slot, site):
    """Verify control_trackers differs from observed_trackers ONLY at the single coordinate (possession_path,
    member_slot). Compares the rest of the tracker as a substantive structured record (stripping unchanged optional
    None fields that are None on both sides, never tolerating one-sided None)."""
    full_path = tuple(possession_path) + (member_slot,)
    obs_leaf = _get_path(observed_trackers, full_path, site)
    ctrl_leaf = _get_path(control_trackers, full_path, site)
    if not differs(obs_leaf, ctrl_leaf, f'{site}: the possession leaf'):
        raise WitnessError(f'{site}: control carry does not change the possession leaf at {full_path!r}')
    masked_obs = _mask_leaf(copy.deepcopy(observed_trackers), full_path, site)
    masked_ctrl = _mask_leaf(copy.deepcopy(control_trackers), full_path, site)
    clean_obs, clean_ctrl = _strip_common_none(masked_obs, masked_ctrl)
    if not same({'carry': clean_obs, 'tag': 'carry'}, {'carry': clean_ctrl, 'tag': 'carry'},
                f'{site}: the non-target tracker leaves'):
        raise WitnessError(f'{site}: control carry alters leaves outside {full_path!r}')


def _engine_global(site, field, scenario, sha256, build_upstream, build_readout_inputs, build_site_inputs,
                   member_slot, view, december_expected, control_expected):
    """Engine-global disposition: runs pinned install -> Trackers -> readout -> PublicView -> encode on December
    only (never canonicalising Context), establishes an actual False->True strip on a non-initial arrival with
    use=True, derives the single-coordinate no-strip control on Trackers, runs readout -> encode on both sides,
    and requires targeted ITEM_HELD 0 after strip and 1 in control with revealed item identity preserved."""
    from tests import replay_rule_enrolment as table
    rows = getattr(table, 'ENGINE_GLOBAL_ROWS', {})
    if not isinstance(rows, dict) or (field, site) not in rows:
        raise WitnessError(f'{site}: engine-global disposition is allowed only for a row in ENGINE_GLOBAL_ROWS')
    spec = rows[(field, site)]
    successor = [r for r in rr.DESCRIBED_REVISIONS if r != rr.CHAMPION_REVISION][0]
    if rr.ENGINE_REVISION != successor:
        raise WitnessError(f'{site}: an engine-global witness runs only on the successor engine, never April')
    up = production(spec['upstream_callable'])
    readout_fn = production(spec['readout_callable'])
    fn = production(spec['encode_callable'])
    if _module_path(up) != spec['upstream'] or _module_path(fn) != site:
        raise WitnessError(f'{site}: pinned upstream and encode callables must match their modules')
    if len(inspect.signature(up).parameters) == 0:
        raise WitnessError(f'{site}: {spec["upstream_callable"]} is a zero-argument predicate; run the real install path')
    trackers_attr = spec['trackers_attr']
    possession_path = tuple(spec['possession_path'])
    present_path = tuple(spec['present_path'])
    revealed_item_path = tuple(spec['revealed_item_path'])
    carry_slot = spec['carry_slot']
    static_params = tuple(spec.get('static_site_params', ()))
    up_builder = _bound('builder', site, build_upstream).function
    readout_builder = _bound('builder', site, build_readout_inputs).function
    site_builder = _bound('builder', site, build_site_inputs).function
    viewer = _bound('view', site, view).function
    recording = load_scenario(scenario, sha256)
    if recording.get('field') != field:
        raise WitnessError(f'{site}: the scenario {scenario} was recorded for {recording.get("field")!r}')
    if recording.get('april_engine_executed'):
        raise WitnessError(f'{site}: an engine-global witness must never claim April engine execution')
    for key in ('actor', 'member', 'decision_boundary'):
        _nonempty(recording.get(key), f'{site}: scenario {key}', identifying=True)
    _nonempty(recording.get('inputs'), f'{site}: scenario inputs')
    records = recording.get('records') or {}
    if set(records) != set(rr.DESCRIBED_REVISIONS):
        raise WitnessError(f'{site}: the scenario must hold one record per described revision')
    if records[rr.CHAMPION_REVISION].get('engine_executed'):
        raise WitnessError(f'{site}: an engine-global witness must never claim April engine execution')
    for revision, entry in records.items():
        _provenance(entry, revision, f'{site} record')
        for key in ('actor', 'member', 'decision_boundary', 'inputs'):
            if key in entry and not same(entry[key], recording[key], f'{site}: {key} binding at {revision[:8]}'):
                raise WitnessError(f'{site}: {revision[:8]} record does not match the scenario\'s {key}')
        if not isinstance(entry.get('possession'), dict):
            raise WitnessError(f'{site}: the {revision[:8]} record lacks a possession consequence mapping')
    rev_a, rev_b = rr.DESCRIBED_REVISIONS
    if not differs(records[rev_a]['possession'], records[rev_b]['possession'],
                   f'{site}: the recorded possession consequences'):
        raise WitnessError(f'{site}: the two simulator recordings do not differ on the possession consequence')
    _nonempty(december_expected, f'{site}: the December expected output')
    _nonempty(control_expected, f'{site}: the control expected output')
    if not differs(december_expected, control_expected, f'{site}: the expected outputs'):
        raise WitnessError(f'{site}: the paired control expects no change from the December output')
    # Pre-install checks: non-initial arrival, use=True, present member, not pre-stripped, nonzero revealed item.
    up_built = up_builder(copy.deepcopy(recording['inputs']))
    if not isinstance(up_built, dict) or not (up_built.get('args') or up_built.get('kwargs')):
        raise WitnessError(f'{site}: upstream builder gives no input')
    up_sig = inspect.signature(up)
    up_bound = up_sig.bind(*up_built.get('args', ()), **up_built.get('kwargs', {}))
    up_bound.apply_defaults()
    if up_bound.arguments.get('initial') is True:
        raise WitnessError(f'{site}: install must be a non-initial arrival (initial=False)')
    use_arg = up_bound.arguments.get('use')
    if use_arg is not None and not _any_true_or_positive(use_arg):
        raise WitnessError(f'{site}: install use flag must be active')
    pre_ctx = up_bound.arguments.get('c', up_bound.args[0])
    if not hasattr(pre_ctx, trackers_attr):
        raise WitnessError(f'{site}: pre-install context has no attribute {trackers_attr!r}')
    pre_trackers = getattr(pre_ctx, trackers_attr)
    pre_present = _bool_leaf(_get_path(pre_trackers, present_path + (member_slot,), site),
                             f'{site}: pre-install member presence')
    if not same(pre_present, True, f'{site}: pre-install member presence'):
        raise WitnessError(f'{site}: targeted slot {member_slot!r} is absent before install')
    pre_removed = _bool_leaf(_get_path(pre_trackers, possession_path + (member_slot,), site),
                             f'{site}: pre-install possession leaf')
    if not same(pre_removed, False, f'{site}: pre-install possession leaf'):
        raise WitnessError(f'{site}: targeted slot {member_slot!r} is pre-stripped before install')
    pre_item = _get_path(pre_trackers, revealed_item_path + (member_slot,), site)
    if not _positive_number(pre_item) and not (type(pre_item) is str and bool(pre_item)):
        raise WitnessError(f'{site}: targeted slot {member_slot!r} has no nonzero revealed item before install')
    # Run real December install and extract returned Trackers (Context is never canonicalised).
    ctx = up(*up_bound.args, **up_bound.kwargs)
    if not hasattr(ctx, trackers_attr):
        raise WitnessError(f'{site}: install returned an object with no {trackers_attr!r} attribute')
    observed_trackers = getattr(ctx, trackers_attr)
    post_present = _bool_leaf(_get_path(observed_trackers, present_path + (member_slot,), site),
                              f'{site}: post-install member presence')
    if not same(post_present, True, f'{site}: post-install member presence'):
        raise WitnessError(f'{site}: targeted slot {member_slot!r} is absent after install')
    post_item = _get_path(observed_trackers, revealed_item_path + (member_slot,), site)
    if not same(post_item, pre_item, f'{site}: post-install revealed item identity'):
        raise WitnessError(f'{site}: revealed item identity changed across install')
    if hasattr(observed_trackers, 'error') and observed_trackers.error is not None and _positive_number(observed_trackers.error):
        raise WitnessError(f'{site}: observed trackers carry a nonzero error flag')
    control_trackers = _derive_possession_control(observed_trackers, possession_path, member_slot, site)
    # Run production readout -> encode on both observed_trackers and control_trackers.
    fn_sig = inspect.signature(fn)
    readout_sig = inspect.signature(readout_fn)
    results = {}
    views_out = {}
    dyn_readout_inputs = {}
    dyn_site_inputs = {}
    static_snaps_before = {}
    static_snaps_after = {}
    static_objs = {}
    for label, trackers_val, exp in (('december', observed_trackers, december_expected),
                                     ('control', control_trackers, control_expected)):
        rb = readout_builder(copy.deepcopy(recording['inputs']))
        if not isinstance(rb, dict):
            raise WitnessError(f'{site}: readout builder must return a dict for {label}')
        rargs = list(rb.get('args', ()))
        rkw = dict(rb.get('kwargs', {}))
        rbound = readout_sig.bind(trackers_val, *rargs, **rkw)
        rbound.apply_defaults()
        obs_sides = rbound.arguments.get('observer_sides')
        if obs_sides is not None:
            obs_arr = _np().asarray(obs_sides).reshape(-1)
            if obs_arr.size == 0 or not all(int(x) in (0, 1) for x in obs_arr):
                raise WitnessError(f'{site}: invalid observer_sides {obs_sides!r}')
            if type(member_slot) is tuple and len(member_slot) == 3:
                b_idx, side_idx, _ = member_slot
                if int(obs_arr[b_idx]) != 1 - int(side_idx):
                    raise WitnessError(f'{site}: observer_sides[{b_idx}]={int(obs_arr[b_idx])} does not oppose '
                                       f'member side {side_idx}')
        dyn_readout_inputs[label] = {'args': copy.deepcopy(rargs), 'kwargs': copy.deepcopy(rkw)}
        pub = readout_fn(*rbound.args, **rbound.kwargs)
        views_out[label] = pub
        sb = site_builder(copy.deepcopy(recording['inputs']))
        if not isinstance(sb, dict) or not (sb.get('args') or sb.get('kwargs')):
            raise WitnessError(f'{site}: the site builder gives no input for {label}')
        sargs = list(sb.get('args', ()))
        skw = dict(sb.get('kwargs', {}))
        if carry_slot in skw:
            raise WitnessError(f'{site}: carry_slot {carry_slot!r} is reserved for the production readout')
        skw[carry_slot] = pub
        ebound = fn_sig.bind(*sargs, **skw)
        ebound.apply_defaults()
        if ebound.arguments[carry_slot] is not pub:
            raise WitnessError(f'{site}: encode did not receive the production readout object')
        for sp in static_params:
            if sp in ebound.arguments:
                static_objs.setdefault(sp, {})[label] = ebound.arguments[sp]
                static_snaps_before.setdefault(sp, {})[label] = _validate_static_object(
                    ebound.arguments[sp], f'{site}:{sp}')
        dyn_site_inputs[label] = {
            p: copy.deepcopy(v) for p, v in ebound.arguments.items() if p != carry_slot and p not in static_params
        }
        raw_out = fn(*ebound.args, **ebound.kwargs)
        for sp in static_params:
            if sp in ebound.arguments:
                after = _snapshot_static(ebound.arguments[sp], f'{site}:{sp}')
                if after != static_snaps_before[sp][label]:
                    raise WitnessError(f'{site}: static site parameter {sp!r} was mutated in place')
                static_snaps_after.setdefault(sp, {})[label] = after
        _check_clean_flags(raw_out, f'{site}: {label} raw output')
        got = _view_safe(viewer, view, raw_out, f'{site}: {label}')
        _check_clean_flags(got, f'{site}: {label} viewed output')
        _nonempty(got, f'{site}: the site\'s {label} output')
        if not isinstance(got, dict) or 'item_held' not in got:
            raise WitnessError(f'{site}: {label} viewed output must carry item_held')
        if not same(got, exp, f'{site}: the site\'s {label} output'):
            raise WitnessError(f'{site}: on {label} the site gives {got!r}, expected {exp!r}')
        results[label] = got
    # Verify both readouts differed on item_removed and static/dynamic inputs stayed fixed.
    pub_rem_dec = getattr(views_out['december'], 'item_removed', None) if not isinstance(views_out['december'], dict) else views_out['december'].get('item_removed')
    pub_rem_ctrl = getattr(views_out['control'], 'item_removed', None) if not isinstance(views_out['control'], dict) else views_out['control'].get('item_removed')
    if not differs(pub_rem_dec, pub_rem_ctrl, f'{site}: readout item_removed'):
        raise WitnessError(f'{site}: production readout did not propagate the item_removed change')
    for sp in static_objs:
        if static_objs[sp]['december'] is not static_objs[sp]['control']:
            raise WitnessError(f'{site}: static site parameter {sp!r} is not the same object across December and control')
        if static_snaps_before[sp]['december'] != static_snaps_after[sp]['control']:
            raise WitnessError(f'{site}: static site parameter {sp!r} changed between December and control')
    if not same({'r': dyn_readout_inputs['december'], 's': dyn_site_inputs['december'], 'tag': 'fixed'},
                {'r': dyn_readout_inputs['control'], 's': dyn_site_inputs['control'], 'tag': 'fixed'},
                f'{site}: fixed readout/site inputs'):
        raise WitnessError(f'{site}: unrelated site or readout input changed between December and control')
    if not same(results['december']['item_held'], 0, f'{site}: December ITEM_HELD'):
        raise WitnessError(f'{site}: December ITEM_HELD must be 0 after strip, got {results["december"]["item_held"]!r}')
    if not same(results['control']['item_held'], 1, f'{site}: control ITEM_HELD'):
        raise WitnessError(f'{site}: control ITEM_HELD must be 1 without strip, got {results["control"]["item_held"]!r}')
    if not differs(results['december'], results['control'], f'{site}: the December vs control outputs'):
        raise WitnessError(f'{site}: the site gives the same output with and without the strip')
    if 'revealed_item' in results['december'] or 'revealed_item' in results['control']:
        if 'revealed_item' not in results['december'] or 'revealed_item' not in results['control']:
            raise WitnessError(f'{site}: revealed_item must be present on both December and control outputs')
        if not same(results['december']['revealed_item'], results['control']['revealed_item'],
                    f'{site}: the revealed item identity'):
            raise WitnessError(f'{site}: the paired control did not preserve the revealed item identity')


# ---- April-only guarded reconstruction (APRIL_ONLY_GUARDED_ROWS) ------------------------------------------

APRIL_GUARDED_OPT_INS = ('reference_rest_sleep', 'reference_joint_sleep')
APRIL_GUARDED_COMBINATIONS = (
    ('april_april', rr.CHAMPION_REVISION, rr.CHAMPION_REVISION),
    ('server_mismatch', rr.SUCCESSOR_REVISION, rr.CHAMPION_REVISION),
    ('source_mismatch', rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION),
    ('both_mismatch', rr.SUCCESSOR_REVISION, rr.SUCCESSOR_REVISION),
)
APRIL_GUARDED_TARGETS = {
    ('sleep_skipped_time_refund', 'src/pokezero/mcts_eval/reference_sleep.py'): (
        'pokezero.mcts_eval.paper_reference_factory.PublicRootWorldFactory.__call__',
        'pokezero.local_showdown.LocalShowdownEnv.materialize_public_world',
        'pokezero.local_showdown._require_reference_sleep_revisions',
    ),
}

APRIL_GUARDED_SAMPLER_TARGETS = {
    ('sleep_skipped_time_refund', 'src/pokezero/mcts_eval/reference_sleep.py'): (
        'pokezero.mcts_eval.paper_reference_sampling.PaperHiddenTeamSampler.draw',
        (
            'pokezero.local_showdown.LocalShowdownEnv.generate_reference_set',
            'pokezero.local_showdown.LocalShowdownEnv.generate_scenario_team',
        ),
    ),
}

_DEFAULT_SAMPLER_CALLABLE = 'pokezero.mcts_eval.paper_reference_sampling.PaperHiddenTeamSampler.draw'
_DEFAULT_SAMPLING_GENERATORS = (
    'pokezero.local_showdown.LocalShowdownEnv.generate_reference_set',
    'pokezero.local_showdown.LocalShowdownEnv.generate_scenario_team',
)
_FORBIDDEN_RESTORE_TYPES = frozenset(('restore', 'restore_search', 'restore_search_choices', 'scenario_materialize'))


def april_only_guarded_witness(site, *, field, site_callable, route_callable, materialization_callable,
                               guard_callable, restoration_callables, proposal_callable,
                               opt_ins, scenario, sha256, build, view, april_expected, refusals,
                               server_rev_arg='server_revision', source_rev_arg='source_revision',
                               episode_arg='hypotheses',
                               sampler_callable=_DEFAULT_SAMPLER_CALLABLE,
                               sampling_generator_callables=_DEFAULT_SAMPLING_GENERATORS):
    data = dict(site=site, field=field, site_callable=site_callable, route_callable=route_callable,
                materialization_callable=materialization_callable, guard_callable=guard_callable,
                restoration_callables=tuple(restoration_callables), proposal_callable=proposal_callable,
                opt_ins=tuple(opt_ins), scenario=scenario, sha256=sha256, build=build, view=view,
                april_expected=april_expected, refusals=refusals,
                server_rev_arg=server_rev_arg, source_rev_arg=source_rev_arg, episode_arg=episode_arg,
                sampler_callable=sampler_callable,
                sampling_generator_callables=tuple(sampling_generator_callables))
    _data_only(data, f'{site} april-only guarded witness')
    return _witness('april_guarded', data)


def _is_exempt_sampling_payload(gen_kind, payload, event_type):
    """F12-b positive sampling exception: ONLY exact reference_generate_set / scenario_generate_team payloads
    with zero extra keys and zero reference flags."""
    if not isinstance(payload, dict):
        return False
    keys = set(payload.keys())
    if gen_kind == 'scenario_generate_team':
        return (keys == {'type', 'seed'} and payload.get('type') == 'scenario_generate_team'
                and type(payload.get('seed')) is int and event_type == 'scenario_team_generated')
    if gen_kind == 'reference_generate_set':
        sp = payload.get('species')
        return (keys == {'type', 'seed', 'species'} and payload.get('type') == 'reference_generate_set'
                and type(payload.get('seed')) is int and type(sp) is str and bool(sp.strip())
                and event_type == 'reference_set_generated')
    return False


def _trace_april_guarded(route_code, mat_code, guard_code, restore_codes, proposal_code, site_code,
                         sampler_code, ref_gen_code, scen_gen_code,
                         server_rev_arg, source_rev_arg, episode_arg, call):
    """Trace one factory invocation: proposals (distinguishing rejected vs accepted), site computation on nonempty
    episodes inside each proposal, materialization opt-in args, guard revision args & frame, and every restoration
    entry (with the narrow F12-b positive exception for pre-materialization PaperHiddenTeamSampler.draw calls
    through generate_reference_set / generate_scenario_team with exact payloads)."""
    route_active = []
    mat_active = []
    sampler_active = []
    gen_stack = []
    proposal_stack = []
    accepted_proposals = []
    mat_calls = []
    guard_calls = []
    guard_owner = {}
    mat_guarded_frames = set()
    restore_calls = []

    def profile(frame, event, arg):
        code = frame.f_code
        if event == 'call':
            if code is route_code:
                route_active.append(frame)
            if route_active:
                if code is sampler_code:
                    sampler_active.append(frame)
                if code is ref_gen_code:
                    gen_stack.append(('reference_generate_set', frame))
                elif code is scen_gen_code:
                    gen_stack.append(('scenario_generate_team', frame))
                if code is proposal_code:
                    proposal_stack.append([frame, []])
                if code is site_code and proposal_stack:
                    ep = frame.f_locals.get(episode_arg)
                    nonempty = False
                    if ep is not None:
                        try:
                            nonempty = len(ep) > 0
                        except TypeError:
                            nonempty = substantive(ep)
                    proposal_stack[-1][1].append(nonempty)
                if code is mat_code:
                    mat_active.append(frame)
                    mat_calls.append((
                        frame,
                        frame.f_locals.get('reference_rest_sleep'),
                        copy.deepcopy(frame.f_locals.get('reference_joint_sleep')),
                    ))
                if code is guard_code and mat_active:
                    guard_owner[frame] = mat_active[-1]
                    guard_calls.append((
                        frame,
                        mat_active[-1],
                        frame.f_locals.get(server_rev_arg),
                        frame.f_locals.get(source_rev_arg),
                    ))
                if code in restore_codes:
                    raw_payload = frame.f_locals.get('payload')
                    ev_type = frame.f_locals.get('event_type')
                    exempt = (not mat_active and bool(sampler_active) and bool(gen_stack)
                              and _is_exempt_sampling_payload(gen_stack[-1][0], raw_payload, ev_type))
                    if not exempt:
                        cur_mat = mat_active[-1] if mat_active else None
                        after_guard = (cur_mat is not None) and (cur_mat in mat_guarded_frames)
                        restore_calls.append((frame, cur_mat is not None, after_guard,
                                              copy.deepcopy(raw_payload), ev_type))
        elif event == 'return':
            if proposal_stack and proposal_stack[-1][0] is frame:
                _, site_nonempty = proposal_stack.pop()
                assignments = arg[0] if isinstance(arg, tuple) and len(arg) >= 1 else arg
                if assignments is not None:
                    accepted_proposals.append((copy.deepcopy(assignments), list(site_nonempty)))
            if mat_active and mat_active[-1] is frame:
                mat_active.pop()
            if gen_stack and gen_stack[-1][1] is frame:
                gen_stack.pop()
            if sampler_active and sampler_active[-1] is frame:
                sampler_active.pop()
            if frame in guard_owner:
                mat_guarded_frames.add(guard_owner.pop(frame))
            if route_active and route_active[-1] is frame:
                route_active.pop()

    previous = sys.getprofile()
    sys.setprofile(profile)
    raised = None
    output = None
    try:
        output = call()
    except Exception as error:                           # noqa: BLE001 - the consequence under test
        raised = error
    finally:
        sys.setprofile(previous)
    return output, raised, accepted_proposals, mat_calls, guard_calls, restore_calls


def _april_guarded(site, field, site_callable, route_callable, materialization_callable, guard_callable,
                   restoration_callables, proposal_callable, opt_ins, scenario, sha256, build, view,
                   april_expected, refusals, server_rev_arg, source_rev_arg, episode_arg,
                   sampler_callable=_DEFAULT_SAMPLER_CALLABLE,
                   sampling_generator_callables=_DEFAULT_SAMPLING_GENERATORS):
    from tests import replay_rule_enrolment as table
    if (field, site) not in tuple(getattr(table, 'APRIL_ONLY_GUARDED_ROWS', ())):
        raise WitnessError(f'{site}: april-only guarded reconstruction is only for a row in APRIL_ONLY_GUARDED_ROWS')
    if (field, site) in APRIL_GUARDED_TARGETS:
        expected_targets = APRIL_GUARDED_TARGETS[(field, site)]
        if (route_callable, materialization_callable, guard_callable) != expected_targets:
            raise WitnessError(f'{site}: guarded route must bind {expected_targets}, not '
                               f'{(route_callable, materialization_callable, guard_callable)}')
    if (field, site) in APRIL_GUARDED_SAMPLER_TARGETS:
        expected_sampler = APRIL_GUARDED_SAMPLER_TARGETS[(field, site)]
        if (sampler_callable, tuple(sampling_generator_callables)) != expected_sampler:
            raise WitnessError(f'{site}: sampler/generators must bind {expected_sampler}')
    if len(tuple(sampling_generator_callables)) != 2:
        raise WitnessError(f'{site}: sampling_generator_callables must name exactly (generate_reference_set, generate_scenario_team)')
    site_fn = production(site_callable)
    if _module_path(site_fn) != site:
        raise WitnessError(f'{site_callable} is defined in {_module_path(site_fn)}, not in the site {site}')
    route_fn = production(route_callable)
    mat_fn = production(materialization_callable)
    guard_fn = production(guard_callable)
    proposal_fn = production(proposal_callable)
    sampler_fn = production(sampler_callable)
    ref_gen_fn, scen_gen_fn = production(sampling_generator_callables[0]), production(sampling_generator_callables[1])
    if not restoration_callables:
        raise WitnessError(f'{site}: restoration_callables must name the reset/materialization bridge entries')
    restore_fns = tuple(production(c) for c in restoration_callables)
    if len({route_fn.__code__, mat_fn.__code__, guard_fn.__code__}) != 3:
        raise WitnessError(f'{site}: route, materialization and guard callables must be distinct production entries')
    if tuple(opt_ins) != APRIL_GUARDED_OPT_INS:
        raise WitnessError(f'{site}: opt_ins must cover both {APRIL_GUARDED_OPT_INS}')
    if not isinstance(april_expected, dict) or set(april_expected) != set(APRIL_GUARDED_OPT_INS):
        raise WitnessError(f'{site}: april_expected must give both {APRIL_GUARDED_OPT_INS}')
    for opt in APRIL_GUARDED_OPT_INS:
        _nonempty(april_expected[opt], f'{site}: april_expected[{opt}]')
    if not isinstance(refusals, dict) or set(refusals) != set(APRIL_GUARDED_OPT_INS):
        raise WitnessError(f'{site}: refusals must cover both {APRIL_GUARDED_OPT_INS}')
    parsed_refusals = {}
    refusal_combos = {'server_mismatch', 'source_mismatch', 'both_mismatch'}
    for opt in APRIL_GUARDED_OPT_INS:
        entry = refusals[opt]
        if not isinstance(entry, dict) or set(entry) != refusal_combos:
            raise WitnessError(f'{site}: refusals[{opt}] must cover {sorted(refusal_combos)}')
        parsed_refusals[opt] = {}
        for combo in refusal_combos:
            parsed = _refusal_expected(entry[combo])
            if parsed is None:
                raise WitnessError(f'{site}: refusals[{opt}][{combo}] must be a named refusal spec')
            parsed_refusals[opt][combo] = parsed
        if not differs(parsed_refusals[opt]['server_mismatch'][1], parsed_refusals[opt]['source_mismatch'][1],
                       f'{site}: server vs source refusal reasons for {opt}'):
            raise WitnessError(f'{site}: server_mismatch and source_mismatch must carry role-specific refusal reasons')
    builder = _bound('builder', site, build).function
    viewer = _bound('view', site, view).function
    recording = load_scenario(scenario, sha256)
    if recording.get('field') != field:
        raise WitnessError(f'{site}: the scenario {scenario} was recorded for {recording.get("field")!r}')
    if not isinstance(recording.get('provenance'), dict) or not recording['provenance'].get('tool'):
        raise WitnessError(f'{site}: the scenario {scenario} lacks provenance')
    cases = recording.get('cases') or {}
    restore_codes = frozenset(fn.__code__ for fn in restore_fns)
    for opt in APRIL_GUARDED_OPT_INS:
        opt_cases = cases.get(opt)
        if not isinstance(opt_cases, dict):
            raise WitnessError(f'{site}: scenario lacks cases for opt-in {opt}')
        for combo, exp_server, exp_source in APRIL_GUARDED_COMBINATIONS:
            if combo not in opt_cases:
                raise WitnessError(f'{site}: scenario lacks {opt}/{combo} case')
            _nonempty(opt_cases[combo], f'{site}: scenario inputs for {opt}/{combo}')
            built = builder(copy.deepcopy(opt_cases[combo]), opt, exp_server, exp_source)
            if not isinstance(built, dict) or not (built.get('args') or built.get('kwargs')):
                raise WitnessError(f'{site}: builder gave no input for {opt}/{combo}')
            a, kw = tuple(built.get('args', ())), dict(built.get('kwargs', {}))
            output, raised, accepted_proposals, mat_calls, guard_calls, restore_calls = _trace_april_guarded(
                route_fn.__code__, mat_fn.__code__, guard_fn.__code__, restore_codes,
                proposal_fn.__code__, site_fn.__code__,
                sampler_fn.__code__, ref_gen_fn.__code__, scen_gen_fn.__code__,
                server_rev_arg, source_rev_arg, episode_arg,
                lambda args_=a, kwargs_=kw: route_fn(*args_, **kwargs_))
            if not mat_calls:
                raise WitnessError(f'{site}: {opt}/{combo} did not enter {materialization_callable} through the route')
            # Check EVERY materialization call's opt-in args (never only the last one).
            for _, rest_flag, joint_arg in mat_calls:
                if opt == 'reference_rest_sleep':
                    if rest_flag is not True or joint_arg is not None:
                        raise WitnessError(f'{site}: {opt}/{combo} passed wrong opt-in args '
                                           f'(rest={rest_flag!r}, joint={joint_arg!r})')
                else:
                    if rest_flag is not False or joint_arg is None:
                        raise WitnessError(f'{site}: {opt}/{combo} passed wrong opt-in args '
                                           f'(rest={rest_flag!r}, joint={joint_arg!r})')
            if not guard_calls:
                raise WitnessError(f'{site}: {opt}/{combo} did not enter {guard_callable} inside '
                                   f'{materialization_callable}')
            matching_guard = [
                f for f, _, srv, src in guard_calls
                if _binding_matches(srv, exp_server, 'revision') and _binding_matches(src, exp_source, 'revision')
            ]
            if len(matching_guard) != len(guard_calls):
                raise WitnessError(f'{site}: {opt}/{combo} entered {guard_callable} with mismatched revisions')
            if combo == 'april_april':
                if raised is not None:
                    raise WitnessError(f'{site}: {opt}/april_april raised {type(raised).__name__}: {raised}') from raised
                # Every materialization invocation must have entered its own matching guard.
                guarded_mats = {mf for _, mf, _, _ in guard_calls}
                if not all(mframe in guarded_mats for mframe, _, _ in mat_calls):
                    raise WitnessError(f'{site}: {opt}/april_april executed {materialization_callable} without entering {guard_callable}')
                if not restore_calls:
                    raise WitnessError(f'{site}: {opt}/april_april did not execute restoration after the guard')
                # Reject ANY pre-guard or outside-materialization restoration even on April success (bound per mat frame).
                if any((not in_mat) or (not after_guard) for _, in_mat, after_guard, _, _ in restore_calls):
                    raise WitnessError(f'{site}: {opt}/april_april executed restoration before {guard_callable} completed or outside materialization')
                # Reject any forbidden restoration command (restore, restore_search, scenario_materialize) and any
                # non-materialize command carrying reference-sleep restoration flags, even if followed by a valid
                # materialize.
                for _, _, _, pay, _ in restore_calls:
                    if isinstance(pay, dict) and pay.get('type') in _FORBIDDEN_RESTORE_TYPES:
                        raise WitnessError(f'{site}: {opt}/april_april executed forbidden restoration command {pay.get("type")!r}')
                    if isinstance(pay, dict) and pay.get('type') != 'materialize':
                        if any(k in pay for k in ('referenceRestSleep', 'referenceJointSleep', 'referenceTrace')):
                            raise WitnessError(f'{site}: {opt}/april_april non-materialize command {pay.get("type")!r} '
                                               f'carried reference sleep flags')
                accepted_assignment = None
                if opt == 'reference_joint_sleep':
                    if not accepted_proposals:
                        raise WitnessError(f'{site}: {opt}/april_april had no accepted joint proposal on this route')
                    for _, sn in accepted_proposals:
                        if not sn or not any(sn):
                            raise WitnessError(f'{site}: {opt}/april_april accepted a proposal without {site_callable} '
                                               f'executing on a nonempty episode')
                    accepted_assignment, _ = accepted_proposals[-1]
                    _nonempty(accepted_assignment, f'{site}: accepted joint assignment')
                    for _, _, j_arg in mat_calls:
                        if not same(j_arg, accepted_assignment, f'{site}: materialized vs accepted joint assignment'):
                            raise WitnessError(f'{site}: {opt}/april_april passed a substituted assignment to '
                                               f'{materialization_callable}')
                # Collect EVERY materialize payload strictly by command type (never pre-filtering on expected event),
                # then require the exact 'materialized' event and validate every opt-in and joint assignment.
                mat_payloads = [
                    (pay, ev) for _, _, _, pay, ev in restore_calls
                    if isinstance(pay, dict) and pay.get('type') == 'materialize'
                ]
                if not mat_payloads:
                    raise WitnessError(f'{site}: {opt}/april_april did not execute a guarded materialize command')
                for mpay, mev in mat_payloads:
                    if mev != 'materialized':
                        raise WitnessError(f'{site}: {opt}/april_april materialize payload expected event {mev!r}, '
                                           f"expected 'materialized'")
                    if opt == 'reference_rest_sleep':
                        if mpay.get('referenceRestSleep') is not True or mpay.get('referenceJointSleep') is not None:
                            raise WitnessError(f'{site}: {opt}/april_april materialize payload has mismatched opt-in '
                                               f'(rest={mpay.get("referenceRestSleep")!r}, joint={mpay.get("referenceJointSleep")!r})')
                    else:
                        if (mpay.get('referenceRestSleep') is not False or mpay.get('referenceJointSleep') is None
                                or not same(mpay.get('referenceJointSleep'), accepted_assignment,
                                            f'{site}: materialize payload joint assignment')):
                            raise WitnessError(f'{site}: {opt}/april_april materialize payload joint assignment mismatch')
                try:
                    got = viewer(output)
                except Exception as error:               # noqa: BLE001 - view error is never a refusal
                    raise WitnessError(f'{site}: {opt}/april_april view {view!r} raised '
                                       f'{type(error).__name__}: {error}') from error
                _nonempty(got, f'{site}: {opt}/april_april downstream output')
                if not same(got, april_expected[opt], f'{site}: {opt}/april_april downstream output'):
                    raise WitnessError(f'{site}: {opt}/april_april gives {got!r}, expected {april_expected[opt]!r}')
            else:
                if raised is None:
                    raise WitnessError(f'{site}: {opt}/{combo} returned instead of raising the guard\'s refusal')
                if restore_calls:
                    raise WitnessError(f'{site}: {opt}/{combo} executed restoration despite refusal')
                frame = _refusing_frame(raised, guard_fn.__code__)
                if frame is None or not any(f is frame for f in matching_guard):
                    raise WitnessError(f'{site}: {opt}/{combo} refusal did not originate in {guard_callable} with '
                                       f'the tested revisions') from raised
                _check_refusal(site, exp_source if combo == 'source_mismatch' else exp_server,
                               raised, parsed_refusals[opt][combo], guard_fn.__code__)


def closed_inventory_roster(table=None):
    """Exact sorted set of (inventory_name, field, site) across every closed witness inventory."""
    if table is None:
        from tests import replay_rule_enrolment as table
    roster = set()
    for pair in getattr(table, 'WIRE_ROUTE_ROWS', {}):
        roster.add(('WIRE_ROUTE_ROWS', pair[0], pair[1]))
    for pair in getattr(table, 'WIRE_DIRECT_SPECS', {}):
        roster.add(('WIRE_DIRECT_SPECS', pair[0], pair[1]))
    for pair in getattr(table, 'ENGINE_GLOBAL_ROWS', {}):
        roster.add(('ENGINE_GLOBAL_ROWS', pair[0], pair[1]))
    for pair in getattr(table, 'REVISION_INVARIANT_PROJECTION_ROWS', ()):
        roster.add(('REVISION_INVARIANT_PROJECTION_ROWS', pair[0], pair[1]))
    for pair in getattr(table, 'APRIL_ONLY_GUARDED_ROWS', ()):
        roster.add(('APRIL_ONLY_GUARDED_ROWS', pair[0], pair[1]))
    for pair in getattr(table, 'RAISING_WIRE_ROWS', ()):
        roster.add(('RAISING_WIRE_ROWS', pair[0], pair[1]))
    for pair in getattr(table, 'CLOSED_UPSTREAM_REFUSAL_ROWS', {}):
        roster.add(('CLOSED_UPSTREAM_REFUSAL_ROWS', pair[0], pair[1]))
    for pair in getattr(table, 'REVISION_INVARIANT_ROWS', ()):
        roster.add(('REVISION_INVARIANT_ROWS', pair[0], pair[1]))
    return frozenset(roster)


def preflight_closed_inventories(samples, *, table=None):
    """Mechanically preflight every row of every closed witness inventory on real production inputs:
    1. Enforces exact roster coverage (every row in closed_inventory_roster() present, no extras).
    2. Exercises BOTH decorator-time freezing (_data_only + copy.deepcopy) AND execution-time copy,
       canonicalisation, static authentication/identity/immutability, binding authentication, fresh Root
       proxy snapshots, key projections, and applicable swaps across BOTH revisions.
    3. Aggregates EVERY failure by (row, stage, param, path) without stopping at the first error.
    4. Earns ZERO execution credit (never touches EXECUTED or _WRAPPERS)."""
    if table is None:
        from tests import replay_rule_enrolment as table
    expected_roster = closed_inventory_roster(table)
    given_roster = frozenset(samples)
    if given_roster != expected_roster:
        missing = sorted(expected_roster - given_roster)
        extra = sorted(given_roster - expected_roster)
        raise WitnessError(f'preflight roster mismatch: missing={missing!r}, extra={extra!r}')
    failures = {}
    rev_a, rev_b = rr.DESCRIBED_REVISIONS

    def record(row, stage, param, path, reason):
        failures[(row, stage, param, path)] = str(reason)

    for row in sorted(expected_roster):
        inv, field, site = row
        sample = samples[row]
        dec_data = sample.get('decorator_data', {})
        for dparam, dval in dec_data.items():
            try:
                _data_only(dval, f'{site}:{dparam}')
                copy.deepcopy(dval)
            except Exception as err:                     # noqa: BLE001 - aggregated preflight finding
                record(row, 'decorator', dparam, (), f'{type(err).__name__}: {err}')
        rev_inputs = sample.get('revisions', {})
        if set(rev_inputs) != {rev_a, rev_b}:
            record(row, 'revisions', '<all>', (), 'must supply inputs for both CHAMPION_REVISION and SUCCESSOR_REVISION')
            continue
        spec = (getattr(table, 'WIRE_ROUTE_ROWS', {}).get((field, site)) if inv == 'WIRE_ROUTE_ROWS'
                else getattr(table, 'WIRE_DIRECT_SPECS', {}).get((field, site)) if inv == 'WIRE_DIRECT_SPECS'
                else getattr(table, 'ENGINE_GLOBAL_ROWS', {}).get((field, site)) if inv == 'ENGINE_GLOBAL_ROWS'
                else getattr(table, 'CLOSED_UPSTREAM_REFUSAL_ROWS', {}).get((field, site))
                if inv == 'CLOSED_UPSTREAM_REFUSAL_ROWS' else {})
        static_objs = {}
        static_before = {}
        dyn_snaps = {rev_a: {}, rev_b: {}}
        for r in (rev_a, rev_b):
            entry = rev_inputs[r]
            for sp, sval in entry.get('static', {}).items():
                try:
                    snap = _validate_static_object(sval, f'{site}:{sp}')
                    static_objs.setdefault(sp, {})[r] = sval
                    static_before.setdefault(sp, {})[r] = snap
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, f'static:{r[:8]}', sp, (), f'{type(err).__name__}: {err}')
            for bp, binfo in entry.get('binding', {}).items():
                bkind, bval = binfo
                try:
                    expected_b = _derive_binding(r, bkind)
                    _authenticate_binding_holder(bval, expected_b, bkind, f'{site}:{bp}')
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, f'binding:{r[:8]}', bp, (), f'{type(err).__name__}: {err}')
            frp = spec.get('fresh_root_param') if isinstance(spec, dict) else None
            rpf = tuple(spec.get('root_proxy_fields', ())) if isinstance(spec, dict) else ()
            if frp is not None and frp in entry.get('fresh_roots', {}):
                r1, r2 = entry['fresh_roots'][frp]
                try:
                    if r1 is r2:
                        raise WitnessError(f'{site}: reused Root instance across fresh builds')
                    s1 = _project_fresh_root(r1, rpf, f'{site}:{r[:8]}:build1')
                    s2 = _project_fresh_root(r2, rpf, f'{site}:{r[:8]}:build2')
                    c1, c2 = _strip_common_none(s1, s2)
                    if not same({'root': c1, 'tag': 'root'}, {'root': c2, 'tag': 'root'}, f'{site}: fresh Root'):
                        raise WitnessError(f'{site}: rebuilt Root differs from first build')
                    dyn_snaps[r][frp] = copy.deepcopy(s1)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, f'fresh_root:{r[:8]}', frp, rpf, f'{type(err).__name__}: {err}')
            for dp, dval in entry.get('dynamic', {}).items():
                try:
                    dyn_snaps[r][dp] = copy.deepcopy(dval)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, f'deepcopy:{r[:8]}', dp, (), f'{type(err).__name__}: {err}')
        post_hook = sample.get('post_hook')
        if callable(post_hook):
            post_hook()
        for sp, by_rev in static_objs.items():
            if rev_a in by_rev and rev_b in by_rev:
                if by_rev[rev_a] is not by_rev[rev_b]:
                    record(row, 'static:cross_revision', sp, (), 'static parameter is not the same object across revisions')
                try:
                    after_a = _snapshot_static(by_rev[rev_a], f'{site}:{sp}')
                    after_b = _snapshot_static(by_rev[rev_b], f'{site}:{sp}')
                    if after_a != static_before[sp][rev_a] or after_b != static_before[sp][rev_b]:
                        record(row, 'static:post_check', sp, (), 'static parameter was mutated in place')
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, 'static:post_check', sp, (), f'{type(err).__name__}: {err}')
        if dyn_snaps[rev_a] and dyn_snaps[rev_b]:
            da, db = copy.deepcopy(dyn_snaps[rev_a]), copy.deepcopy(dyn_snaps[rev_b])
            dpaths = tuple(spec.get('decision_paths', ())) if isinstance(spec, dict) else ()
            bpaths = tuple(spec.get('binding_paths', ())) if isinstance(spec, dict) else ()
            opaths = tuple(spec.get('optional_absent_paths', ())) if isinstance(spec, dict) else ()
            key_projs = {((k,) if type(k) is str else k): v
                         for k, v in (spec.get('key_projections', {}) if isinstance(spec, dict) else {}).items()}
            for op in opaths:
                try:
                    da = _set_path(da, op, '__OPT_ABSENT__', site)
                    db = _set_path(db, op, '__OPT_ABSENT__', site)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, 'optional_path', op[0], op, f'{type(err).__name__}: {err}')
            for mp in dpaths + bpaths:
                try:
                    da = _mask_leaf(da, mp, site)
                    db = _mask_leaf(db, mp, site)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, 'mask_path', mp[0], mp, f'{type(err).__name__}: {err}')
            for kp_path, pk in key_projs.items():
                try:
                    va, vb = _get_path(da, kp_path, site), _get_path(db, kp_path, site)
                    if type(va) is dict:
                        da = _set_path(da, kp_path, _project_tuple_keys(va, pk, f'{site}:{kp_path!r}'), site)
                    if type(vb) is dict:
                        db = _set_path(db, kp_path, _project_tuple_keys(vb, pk, f'{site}:{kp_path!r}'), site)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, 'key_projection', kp_path[0], kp_path, f'{type(err).__name__}: {err}')
            for dp in sorted(set(da) | set(db)):
                if dp not in da or dp not in db:
                    record(row, 'canonicalise', dp, (), 'parameter missing on one revision')
                    continue
                try:
                    ca, cb = _strip_common_none(da[dp], db[dp])
                    _canon(ca)
                    _canon(cb)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, 'canonicalise', dp, (), f'{type(err).__name__}: {err}')
        if isinstance(spec, dict) and spec.get('mode') == 'pair' and dyn_snaps[rev_a] and dyn_snaps[rev_b]:
            frp = spec.get('fresh_root_param')
            swap_copy = copy.deepcopy(dyn_snaps[rev_a])
            for dpath in spec.get('decision_paths', ()):
                if frp is not None and dpath[0] == frp:
                    continue
                try:
                    val_b = copy.deepcopy(_get_path(dyn_snaps[rev_b], dpath, site))
                    swap_copy = _set_path(swap_copy, dpath, val_b, site)
                except Exception as err:                 # noqa: BLE001 - aggregated preflight finding
                    record(row, 'swap', dpath[0], dpath, f'{type(err).__name__}: {err}')
    return failures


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
        except Exception as error:
            _DISCOVERY_ERRORS[test_id] = f'{type(error).__name__}: {error}'; continue
        for test in _flatten(suite):
            method = getattr(test, test._testMethodName, None)
            function = getattr(method, '__func__', method)
            for wrapper, marker in _WRAPPERS:
                if function is wrapper:
                    out[test.id()] = (wrapper, marker)
                    break
    return out


CENSUS_DIFF_CLASSES = ('decision_projection', 'encoded_copy', 'binding_or_schema', 'unrelated')


def snapshot_before_mutation(value):
    """Capture an immutable detached snapshot of any observed structure BEFORE production execution so in-place
    mutation cannot hide or alter differences in the kept census guard."""
    import dataclasses, random as _random
    np = _np()
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, _random.Random):
        return ('__rng__', value.getstate())
    if isinstance(value, np.ndarray) or _is_jax_array(value):
        arr = np.array(np.asarray(value), copy=True)
        arr.setflags(write=False)
        return arr
    if isinstance(value, (dict, MappingProxyType)):
        return ('__map__', tuple((repr(k) if type(k) is not str else k, snapshot_before_mutation(value[k]))
                                 for k in sorted(value.keys(), key=repr)))
    if _is_named_tuple(value):
        return ('__nt__', type(value).__name__,
                tuple((f, snapshot_before_mutation(getattr(value, f))) for f in value._fields))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return ('__dc__', type(value).__name__,
                tuple((f.name, snapshot_before_mutation(getattr(value, f.name))) for f in dataclasses.fields(value)))
    if type(value) is list:
        return ('__list__', tuple(snapshot_before_mutation(x) for x in value))
    if type(value) is tuple:
        return ('__tuple__', tuple(snapshot_before_mutation(x) for x in value))
    return ('__obj__', type(value).__module__, type(value).__name__, repr(value)[:160])


def _v4_showdown_column_name(kind, index):
    """Resolve V4 numeric/categorical column names from pokezero.showdown (never gpu_engine.reference)."""
    from pokezero import showdown as sd
    if kind == 'numeric':
        for name in dir(sd):
            if name.startswith('NUMERIC_') and type(getattr(sd, name)) is int:
                try:
                    if int(sd.v4_numeric_index(getattr(sd, name))) == index:
                        return name
                except Exception:
                    pass
    elif kind == 'categorical':
        for name in dir(sd):
            if name.startswith('CATEGORY_') and getattr(sd, name) == index:
                return name
    return f'{kind}_{index}'


def diff_structure_snapshots(snap_a, snap_b, path=(), out=None):
    """Recursively list every differing leaf between two pre-mutation snapshots produced by
    snapshot_before_mutation, preserving array metadata changes and exact changed coordinates."""
    np = _np()
    if out is None:
        out = []
    if snap_a is snap_b:
        return out
    if type(snap_a) is not type(snap_b):
        out.append({'path': tuple(path), 'kind': 'type_diff',
                    'a': f'{type(snap_a).__name__}:{repr(snap_a)[:80]}',
                    'b': f'{type(snap_b).__name__}:{repr(snap_b)[:80]}'})
        return out
    if isinstance(snap_a, np.ndarray):
        if snap_a.shape != snap_b.shape or snap_a.dtype != snap_b.dtype:
            out.append({'path': tuple(path), 'kind': 'array_meta_diff',
                        'a': f'{snap_a.dtype}{snap_a.shape}', 'b': f'{snap_b.dtype}{snap_b.shape}'})
            return out
        if snap_a.size == 0:
            return out
        coords = [tuple(int(i) for i in idx) for idx in np.argwhere(snap_a != snap_b)]
        if coords:
            rec = {'path': tuple(path), 'kind': 'array_diff', 'dtype': str(snap_a.dtype),
                   'shape': tuple(int(s) for s in snap_a.shape), 'changed_coords': coords}
            if '_b2_root_inputs' in path and path[-1] == 'numeric_features':
                rec['columns'] = {','.join(str(x) for x in c): _v4_showdown_column_name('numeric', c[-1])
                                  for c in coords[:16]}
            out.append(rec)
        return out
    if type(snap_a) is tuple and snap_a and snap_a[0] in ('__map__', '__nt__', '__dc__'):
        tag = snap_a[0]
        if tag != snap_b[0] or (tag != '__map__' and snap_a[1] != snap_b[1]):
            out.append({'path': tuple(path), 'kind': 'type_diff', 'a': repr(snap_a[:2]), 'b': repr(snap_b[:2])})
            return out
        ma = dict(snap_a[-1])
        mb = dict(snap_b[-1])
        ka, kb = set(ma), set(mb)
        if ka != kb:
            out.append({'path': tuple(path), 'kind': 'keys_diff',
                        'only_a': sorted(ka - kb), 'only_b': sorted(kb - ka)})
        for k in sorted(ka & kb):
            diff_structure_snapshots(ma[k], mb[k], path + (k,), out)
        return out
    if type(snap_a) is tuple and snap_a and snap_a[0] in ('__list__', '__tuple__'):
        if snap_a[0] != snap_b[0]:
            out.append({'path': tuple(path), 'kind': 'type_diff', 'a': snap_a[0], 'b': snap_b[0]})
            return out
        sa, sb = snap_a[1], snap_b[1]
        if len(sa) != len(sb):
            out.append({'path': tuple(path), 'kind': 'seq_len_diff', 'len_a': len(sa), 'len_b': len(sb)})
            return out
        for i, (va, vb) in enumerate(zip(sa, sb)):
            diff_structure_snapshots(va, vb, path + (i,), out)
        return out
    if type(snap_a) is tuple and snap_a and snap_a[0] in ('__rng__', '__obj__'):
        if snap_a != snap_b:
            out.append({'path': tuple(path), 'kind': 'object_diff', 'a': repr(snap_a)[:120], 'b': repr(snap_b)[:120]})
        return out
    if type(snap_a) in (bool, int, float, str) and not same(snap_a, snap_b, f'census:{path!r}'):
        out.append({'path': tuple(path), 'kind': 'scalar_diff', 'a': repr(snap_a), 'b': repr(snap_b)})
    return out


def check_difference_census(expected_sites, observed_census, admitted_specs):
    """Kept census guard: fail by name on missing/extra sites, worker errors, missing separate output/accumulator
    sections, unexpected input differences, 'unrelated' entries, changed array metadata, unapproved coordinates
    within admitted leaves, or nonsemantic raw spelling without identical checked projection."""
    exp_set = set(expected_sites)
    obs_set = set(observed_census)
    missing = sorted(exp_set - obs_set)
    if missing:
        raise WitnessError(f'census guard: missing sites {missing}')
    extra = sorted(obs_set - exp_set)
    if extra:
        raise WitnessError(f'census guard: unexpected sites {extra}')
    for site in sorted(exp_set):
        entry = observed_census[site]
        if not isinstance(entry, dict):
            raise WitnessError(f'census guard: {site} entry must be a dict')
        if 'error_rc' in entry or entry.get('error'):
            raise WitnessError(f'census guard: worker error on {site}: {entry.get("error") or entry.get("error_rc")}')
        for section in ('input_diffs', 'output_diffs', 'accumulator_diffs'):
            if section not in entry or not isinstance(entry[section], list):
                raise WitnessError(f'census guard: {site} must classify {section} separately as a list')
        admitted = admitted_specs.get(site)
        if not isinstance(admitted, dict):
            raise WitnessError(f'census guard: no admitted_specs entry for {site}')
        for diff in entry['input_diffs']:
            path = tuple(diff['path'])
            if path not in admitted:
                raise WitnessError(f'census guard: {site} unexpected differing leaf {path!r} ({diff.get("kind")})')
            rule = admitted[path]
            dclass = rule.get('class')
            if dclass not in CENSUS_DIFF_CLASSES or dclass == 'unrelated':
                raise WitnessError(f'census guard: {site} leaf {path!r} has disallowed class {dclass!r}')
            if diff.get('kind') == 'array_meta_diff':
                raise WitnessError(f'census guard: {site} leaf {path!r} changed array metadata ({diff.get("a")} vs {diff.get("b")})')
            if dclass == 'binding_or_schema' and rule.get('requires_zero_projected_diffs'):
                if ('projected_view_diffs' not in entry
                        or not isinstance(entry['projected_view_diffs'], list)
                        or entry['projected_view_diffs']):
                    raise WitnessError(f'census guard: {site} nonsemantic raw leaf {path!r} requires an explicit empty projected_view_diffs list')
            if diff.get('kind') == 'array_diff':
                coords = [tuple(c) for c in diff.get('changed_coords', ())]
                if 'approved_coords' in rule:
                    approved = {tuple(c) for c in rule['approved_coords']}
                    bad = [c for c in coords if c not in approved]
                    if bad:
                        raise WitnessError(f'census guard: {site} leaf {path!r} has unapproved coordinates {bad!r} (approved {sorted(approved)!r})')
                if 'max_changed_coords' in rule and len(coords) > rule['max_changed_coords']:
                    raise WitnessError(f'census guard: {site} leaf {path!r} changed {len(coords)} coords, max {rule["max_changed_coords"]}')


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
    'invariant_projection': (_invariant_projection, 'invariant_projection',
                             lambda d: (d['site'], d['callable'], d['field'])),
    'wire': (_wire, 'wire', lambda d: (d['site'], d['callable'], d['upstream'], d['upstream_callable'], d['field'])),
    'wire_end_to_end': (_wire_end_to_end, 'wire',
                        lambda d: (d['site'], d['callable'], d['upstream'], d['upstream_callable'], d['field'])),
    'wire_route': (_wire_route, 'wire',
                   lambda d: (d['site'], None, d['upstream'], d['upstream_callable'], d['field'])),
    'engine_global': (_engine_global, 'engine_global',
                      lambda d: (d['site'], d['field'])),
    'april_guarded': (_april_guarded, 'april_guarded',
                      lambda d: (d['site'], d['site_callable'], d['field'])),
}


# test ids _discover could not load, with the error (defined last so that no cited line above moves)
_DISCOVERY_ERRORS = {}
