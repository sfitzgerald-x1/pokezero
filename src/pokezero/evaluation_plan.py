"""A generic reader of an evaluation plan (schema ``pokezero.v5.evaluation_plan.v1``).

An evaluation plan is a frozen JSON document. A run's declaration binds it by digest (``evaluation.protocol_sha256``),
and each deferred evaluation request carries the same digest. This module reads a plan and answers the questions an
evaluator asks before it loads any model. It checks IDENTITY and MEMBERSHIP only; whether a plan's values are the
registered ones is the freeze's job, not this reader's.

- ``load(path, expected_sha256)``: the file's bytes must hash to ``expected_sha256``; strict JSON (a duplicate key, NaN,
  an infinite number or a surrogate code point refuses); exactly the plan's top-level keys and its schema.
- ``verify(plan_bytes, request, declaration)``: the plan's digest equals the request's ``protocol_sha256`` and the
  declaration's ``evaluation.protocol_sha256``; the request names that declaration by its digest; and the public
  identity fields the plan and the declaration share agree (run id, evaluation interval, set source and mechanics
  revision).
- ``ruleset(plan)``: the plan's rule set (``rulesets.get``). Its pair, simulator tree, format and team builder must equal
  the plan's world and the plan's bank builder.
- ``panels(plan)``: the in-engine panels and the Foul Play cadence block, as typed values: checked records
  (``checked_record``) built from the plan's values in a fixed field order, whose every named field must read back as
  exactly its value and whose classes must keep their sealed layout.
- ``roster_member(plan, panel_id, declared_games)``: whether a match is in the plan's in-engine roster. The roster is
  re-derived from the panel schedules on every call and must equal the embedded one exactly.
- ``document(plan)``: a fresh copy of the whole plan, parsed again from the verified bytes; nothing accepts it back.

``load`` and ``verify`` return an ``EvaluationPlan``: an opaque, immutable handle to the verified bytes and their digest,
created only by those two functions. Both issue the same type, so HOLDING A HANDLE IS NOT PROOF OF REQUEST ADMISSION:
``load`` checks only that the bytes hash to the digest its caller gives (a modified plan loads under its own digest). An
evaluator calls ``verify`` itself for each request and compares the handle's ``sha256`` with its independent execution
registration. ``verify`` admits only a pair the trainer can launch (both declared, or neither); ``load`` still opens an
unfinished template for inspection. Every other function accepts only such a handle, re-checks it (its class, its
registration, the bytes' sha256 against the stored digest) and parses the plan again from those bytes, so a plan
cannot be edited after it was verified. Parsing checks exact JSON types throughout (finite floats, ints within MAX_INT,
no surrogate code points) and at most MAX_ROSTER_ROWS derived matches. Every value returned is fresh.

Schedules follow the trainer's milestone grid (the positive multiples of the evaluation interval); a named opponent
milestone is an earlier milestone of the same run on that grid. The Foul Play roster is checked for structure and
totals only: it does not establish an opponent cadence or how many games are played; the registered plan and its
private checks do. Request ownership, snapshot and VOID checks (``read_owned_milestone``) stay separate prerequisites.

What the reader guarantees: through its public functions, used as documented, every record it returns agrees with the
verified plan bytes, and ordinary mistakes (a public constant rebound at run time, a handle copied or pickled, a handle
that was only loaded passed where a verified one is meant) are refused or change nothing. Its public names (field
orders, key lists, the schema, limits, the record and handle classes) are documentation: the reader uses private
bindings taken at import. It does not claim to withstand code in the same process that deliberately replaces methods or
descriptors on its classes or on the checked-record helper's. Protection against scoring a wrong plan is independent of
the reader: the evaluator calls ``verify`` itself and compares the digest with the execution registration, and the
freeze check hashes the registered bytes with its own code.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import weakref
from pathlib import Path, PosixPath, WindowsPath
from typing import Any, NamedTuple

from . import checked_record as _checked_record

SCHEMA = 'pokezero.v5.evaluation_plan.v1'
TOP_LEVEL = ('analysis', 'authority', 'bank_e', 'foulplay', 'in_engine', 'model_bindings', 'plan_revision', 'preflight',
             'receipts', 'roster', 'run', 'schema', 'unresolved', 'world')
_OPAQUE_BLOCKS = ('analysis', 'authority', 'bank_e', 'model_bindings', 'preflight', 'receipts')
RUN_KEYS = ('final_is_last_milestone', 'first_declared_games', 'interval_games', 'last_declared_games', 'run_id')
PANEL_KEYS = ('cluster_start', 'cluster_stop', 'first_declared_games', 'id', 'last_declared_games',
              'opponent_declared_games', 'opponent_kind', 'step')
TOTAL_KEYS = ('foulplay_games', 'foulplay_points', 'in_engine_games', 'in_engine_matches')
# Bounds checked before any int is compared, formatted or serialised, and before a roster is derived.
MAX_INT = 2 ** 53
MAX_ROSTER_ROWS = 100_000
# A declaration is read, never derived from, so its ints are only kept from being huge (they are serialised to hash it).
_MAX_DECLARATION_INT = 10 ** 300
_SURROGATE = re.compile('[\ud800-\udfff]')


class EvaluationPlanError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> EvaluationPlanError:
    return _ERROR(message)


_ERROR = EvaluationPlanError


class InEnginePanel(NamedTuple):
    id: str
    opponent_kind: str
    opponent_declared_games: int | None
    first_declared_games: int
    last_declared_games: int
    step: int
    cluster_start: int
    cluster_stop: int


class FoulPlayCadence(NamedTuple):
    cadence: str
    candidate_rule_json: str | None     # the candidate rule's canonical JSON, or None
    cluster_start: int
    cluster_stop: int
    quarter_cluster_stop: int | None


# The literal field order of each output record, and its seal (``checked_record``): every panel or cadence returned is
# built from plain values in this order and checked as a consumer reads it; the classes' own _fields are never used.
PANEL_FIELDS = ('id', 'opponent_kind', 'opponent_declared_games', 'first_declared_games', 'last_declared_games', 'step',
                'cluster_start', 'cluster_stop')
CADENCE_FIELDS = ('cadence', 'candidate_rule_json', 'cluster_start', 'cluster_stop', 'quarter_cluster_stop')
# Every public name above is documentation. The reader uses only these private bindings, taken here at import, so
# rebinding a public name after import changes nothing a reader does or returns.
_SCHEMA, _TOP_LEVEL, _RUN_KEYS, _PANEL_KEYS, _TOTAL_KEYS = SCHEMA, TOP_LEVEL, RUN_KEYS, PANEL_KEYS, TOTAL_KEYS
_MAX_INT, _MAX_ROSTER_ROWS = MAX_INT, MAX_ROSTER_ROWS
_PANEL_FIELDS, _CADENCE_FIELDS = PANEL_FIELDS, CADENCE_FIELDS
_PANEL_SEAL = _checked_record.seal(InEnginePanel, _PANEL_FIELDS)
_CADENCE_SEAL = _checked_record.seal(FoulPlayCadence, _CADENCE_FIELDS)
# Positions in the panel field order.
_ID, _KIND, _OPPONENT, _FIRST, _LAST, _STEP, _START, _STOP = range(len(_PANEL_FIELDS))


def _panel_ok(values: tuple) -> bool:
    """A panel's values as exact types (their ranges were checked when the plan was read)."""
    return (len(values) == len(_PANEL_FIELDS) and type(values[_ID]) is str and type(values[_KIND]) is str
            and (values[_OPPONENT] is None or type(values[_OPPONENT]) is int)
            and all(type(values[i]) is int for i in (_FIRST, _LAST, _STEP, _START, _STOP)))


def _cadence_ok(values: tuple) -> bool:
    return (len(values) == len(_CADENCE_FIELDS) and type(values[0]) is str and (values[1] is None or type(values[1]) is str)
            and type(values[2]) is int and type(values[3]) is int and (values[4] is None or type(values[4]) is int))


def _records_intact() -> bool:
    return _checked_record.class_intact(_PANEL_SEAL) and _checked_record.class_intact(_CADENCE_SEAL)


# ------------------------------------------------------------------------------------------------ strict JSON

def _no_duplicates(pairs: list) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise _refuse(f'evaluation plan: duplicate key {key!r}')
        out[key] = value
    return out


def _no_constant(name: str) -> None:
    raise _refuse(f'evaluation plan: non-finite number {name}')


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _refuse('evaluation plan: non-finite number')
    return value


def _parse(data: bytes) -> dict:
    try:
        plan = json.loads(data.decode('utf-8'), object_pairs_hook=_no_duplicates, parse_constant=_no_constant,
                          parse_float=_finite)
    except _ERROR:
        raise
    except (ValueError, RecursionError):   # undecodable, not JSON, or an int beyond the interpreter's digit limit
        raise _refuse('evaluation plan: not strict UTF-8 JSON') from None
    return plan


def _text(value: Any) -> bool:
    """Exactly a str with no surrogate code point (U+D800 to U+DFFF, as decoded)."""
    return type(value) is str and _SURROGATE.search(value) is None


def _plain(value: Any, depth: int = 0, bound: int | None = None) -> bool:
    """Exactly JSON data: dict with str keys, list, str, int within ``bound``, finite float, bool or None, by type
    identity; no key or str holds a surrogate code point."""
    if depth > 64:
        return False
    if bound is None:
        bound = _MAX_INT
    kind = type(value)
    if kind is dict:
        return all(_text(key) and _plain(item, depth + 1, bound) for key, item in value.items())
    if kind is list:
        return all(_plain(item, depth + 1, bound) for item in value)
    if kind is float:
        return math.isfinite(value)
    if kind is int:
        return -bound <= value <= bound
    if kind is str:
        return _text(value)
    return value is None or kind is bool


def _int(value: Any) -> bool:
    return type(value) is int


def _keys(block: Any, keys: tuple, where: str) -> dict:
    if type(block) is not dict or sorted(block) != sorted(keys):
        raise _refuse(f'evaluation plan: {where} must have exactly the keys {list(keys)}')
    return block


def _hex64(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


# ------------------------------------------------------------------------------------------------ the checks

def _run(plan: dict) -> tuple[int, int, int]:
    run = _keys(plan['run'], _RUN_KEYS, 'run')
    first, interval, last = run['first_declared_games'], run['interval_games'], run['last_declared_games']
    # The trainer's milestones are the positive multiples of the evaluation interval (v5_run.evaluation_milestones).
    if (not all(_int(v) and v > 0 for v in (first, interval, last)) or first > last or first % interval or last % interval
            or type(run['final_is_last_milestone']) is not bool or not _text(run['run_id']) or not run['run_id']):
        raise _refuse("evaluation plan: the run schedule is not on the trainer's milestone grid (positive multiples of "
                      "the interval)")
    return first, interval, last


def _panels(plan: dict, schedule: tuple[int, int, int]) -> tuple[tuple, ...]:
    """Each panel's values, in the panel field order, read from the plan's JSON and checked."""
    first_run, interval, last_run = schedule
    in_engine = plan['in_engine']
    if type(in_engine) is not dict or type(in_engine.get('panels')) is not list or not in_engine['panels']:
        raise _refuse('evaluation plan: in_engine.panels must be a non-empty list')
    out = []
    for index, panel in enumerate(in_engine['panels']):
        panel = _keys(panel, _PANEL_KEYS, f'in_engine.panels[{index}]')
        values = tuple(panel[field] for field in _PANEL_FIELDS)
        panel_id, kind, opponent = values[_ID], values[_KIND], values[_OPPONENT]
        first, last, step, start, stop = (values[i] for i in (_FIRST, _LAST, _STEP, _START, _STOP))
        if (type(panel_id) is not str or not panel_id or type(kind) is not str or not kind
                or not all(_int(v) for v in (first, last, step, start, stop))
                or not (opponent is None or _int(opponent))
                or not 0 <= start < stop or step <= 0 or first > last or (last - first) % step):
            raise _refuse(f'evaluation plan: in_engine.panels[{index}] is not a well-formed panel')
        if first < first_run or last > last_run or first % interval or step % interval:
            raise _refuse(f"evaluation plan: panel {panel_id!r}'s schedule is not on the run's milestones")
        # A named opponent milestone is an EARLIER milestone of the same run, on its grid; a run_milestone panel names one.
        if opponent is None:
            if kind == 'run_milestone':
                raise _refuse(f"evaluation plan: panel {panel_id!r}'s opponent is not an earlier milestone of the run")
        elif not (first_run <= opponent < first and opponent % interval == 0):
            raise _refuse(f"evaluation plan: panel {panel_id!r}'s opponent is not an earlier milestone of the run")
        out.append(values)
    if len({values[_ID] for values in out}) != len(out):
        raise _refuse('evaluation plan: two in-engine panels share an id')
    if sum((values[_LAST] - values[_FIRST]) // values[_STEP] + 1 for values in out) > _MAX_ROSTER_ROWS:
        raise _refuse(f'evaluation plan: the panel schedules derive more than {_MAX_ROSTER_ROWS} matches')
    return tuple(out)


def _cadence(plan: dict) -> tuple:
    """The Foul Play cadence block's values, in the cadence field order, checked."""
    block = plan['foulplay']
    if type(block) is not dict:
        raise _refuse('evaluation plan: foulplay must be an object')
    rule = block.get('candidate_rule', 'missing')
    quarter = block.get('quarter_cluster_stop')
    start, stop = block.get('cluster_start'), block.get('cluster_stop')
    if (type(block.get('cadence')) is not str or not block['cadence'] or not (rule is None or type(rule) is dict)
            or not (_int(start) and _int(stop) and 0 <= start < stop)
            or not (quarter is None or (_int(quarter) and start < quarter <= stop))):
        raise _refuse('evaluation plan: the Foul Play cadence block is not well formed')
    rule_json = None if rule is None else json.dumps(rule, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return (block['cadence'], rule_json, start, stop, quarter)


def _derived_in_engine(panels: tuple[tuple, ...]) -> list:
    return [[values[_ID], games, values[_OPPONENT], 2 * (values[_STOP] - values[_START])]
            for values in panels for games in range(values[_FIRST], values[_LAST] + 1, values[_STEP])]


def _roster(plan: dict, panels: tuple[tuple, ...]) -> list:
    roster = _keys(plan['roster'], ('foulplay', 'in_engine', 'totals'), 'roster')
    derived = _derived_in_engine(panels)
    embedded = roster['in_engine']
    # Exact types first (the plan is already checked as plain JSON, so a bool is the only int look-alike left).
    if (type(embedded) is not list or len(embedded) != len(derived)
            or any(type(row) is not list or len(row) != 4 or type(row[0]) is not str or not _int(row[1])
                   or not (row[2] is None or _int(row[2])) or not _int(row[3]) for row in embedded)
            or embedded != derived):
        raise _refuse('evaluation plan: the embedded in-engine roster is not the one its panel schedules derive')
    foulplay = roster['foulplay']
    if type(foulplay) is not list or any(
            type(row) is not list or len(row) != 3 or type(row[0]) is not str or not row[0]
            or not (row[1] is None or (_int(row[1]) and row[1] > 0)) or not (_int(row[2]) and row[2] > 0) for row in foulplay):
        raise _refuse('evaluation plan: the Foul Play roster is not a list of [label, declared games or null, games]')
    totals = _keys(roster['totals'], _TOTAL_KEYS, 'roster.totals')
    want = dict(in_engine_matches=len(derived), in_engine_games=sum(row[3] for row in derived),
                foulplay_points=len(foulplay), foulplay_games=sum(row[2] for row in foulplay))
    if any(not _int(totals[key]) or totals[key] != value for key, value in want.items()):
        raise _refuse(f'evaluation plan: roster.totals must be {want}')
    return derived


def _checked(plan: Any) -> tuple[dict, tuple[tuple, ...], list]:
    """The whole plan checked; returns a private copy, its panels and its derived in-engine roster."""
    if type(plan) is not dict or not _plain(plan):
        raise _refuse('evaluation plan: a plan is plain JSON data (exact types, finite numbers)')
    if sorted(plan) != sorted(_TOP_LEVEL):
        raise _refuse(f'evaluation plan: the top-level keys must be exactly {list(_TOP_LEVEL)} '
                      f'(unknown {sorted(set(plan) - set(_TOP_LEVEL))}, missing {sorted(set(_TOP_LEVEL) - set(plan))})')
    # A private copy, parsed back strictly: it cannot silently differ from what was checked (a collapsed key refuses).
    plan = _parse(json.dumps(plan, allow_nan=False, ensure_ascii=False).encode('utf-8'))
    if plan['schema'] != _SCHEMA or not (_int(plan['plan_revision']) and plan['plan_revision'] > 0):
        raise _refuse(f'evaluation plan: the schema must be {_SCHEMA} with a positive int plan_revision')
    if any(type(plan[block]) is not dict for block in _OPAQUE_BLOCKS) or type(plan['unresolved']) is not list \
            or any(type(item) is not str for item in plan['unresolved']):
        raise _refuse('evaluation plan: a block is not of its type')
    world = plan['world']
    if (type(world) is not dict or type(world.get('ruleset')) is not str
            or any(key not in world for key in ('set_source', 'mechanics_revision', 'simulator_compiled_tree_sha256'))):
        raise _refuse('evaluation plan: world must name its rule set, pair and simulator tree')
    panels = _panels(plan, _run(plan))
    _cadence(plan)
    return plan, panels, _roster(plan, panels)


# ------------------------------------------------------------------------------------------------ the handle

class EvaluationPlan:
    """A verified plan: an opaque handle to its verified bytes and their digest. Created only by ``load`` and
    ``verify``; it holds no state of its own (the bytes and digest live in a module-private store keyed by the handle's
    identity) and cannot be constructed, copied or pickled."""
    __slots__ = ('__weakref__',)

    def __new__(cls, *args: Any, **kwargs: Any):
        raise _refuse('evaluation plan: a plan handle is created only by load or verify')

    @property
    def sha256(self) -> str:
        return _contents(self)[1]

    def __eq__(self, other: Any) -> bool:
        mine = _contents(self)[1]
        return type(other) is _HANDLE_CLASS and mine == _contents(other)[1]

    def __ne__(self, other: Any) -> bool:
        mine = _contents(self)[1]
        return not (type(other) is _HANDLE_CLASS and mine == _contents(other)[1])

    def __hash__(self) -> int:
        return hash(_contents(self)[1])

    def __reduce_ex__(self, protocol: Any):
        raise _refuse('evaluation plan: a plan handle cannot be copied or pickled; load or verify the bytes again')

    def __reduce__(self):
        raise _refuse('evaluation plan: a plan handle cannot be copied or pickled; load or verify the bytes again')

    def __getstate__(self):
        raise _refuse('evaluation plan: a plan handle has no state to give; load or verify the bytes again')

    def __copy__(self):
        raise _refuse('evaluation plan: a plan handle cannot be copied; load or verify the bytes again')

    def __deepcopy__(self, memo: Any):
        raise _refuse('evaluation plan: a plan handle cannot be copied; load or verify the bytes again')


_HANDLE_CLASS = EvaluationPlan
_HANDLE_LAYOUT, _HANDLE_MRO, _HANDLE_ACCESSORS = _checked_record.capture(_HANDLE_CLASS)
_STORE: dict = {}   # id(handle) -> (weakref to the handle, verified bytes, their sha256); written once, by _issue only


def _issue(data: bytes, digest: str) -> EvaluationPlan:
    handle = object.__new__(_HANDLE_CLASS)
    key = id(handle)

    def forget(ref: Any, key: int = key) -> None:
        entry = _STORE.get(key)
        if entry is not None and entry[0] is ref:
            del _STORE[key]
    _STORE[key] = (weakref.ref(handle, forget), data, digest)
    return handle


def _contents(handle: Any) -> tuple[bytes, str]:
    """The verified bytes and digest of an intact, registered handle; refused otherwise."""
    if (not _checked_record.layout_intact(_HANDLE_CLASS, _HANDLE_LAYOUT, _HANDLE_MRO, _HANDLE_ACCESSORS)
            or type(handle) is not _HANDLE_CLASS):
        raise _refuse('evaluation plan: a verified plan handle (from load or verify) is required')
    entry = _STORE.get(id(handle))
    if type(entry) is not tuple or len(entry) != 3 or entry[0]() is not handle:
        raise _refuse('evaluation plan: the plan handle was not issued by load or verify')
    data, digest = entry[1], entry[2]
    if type(data) is not bytes or not _hex64(digest) or hashlib.sha256(data).hexdigest() != digest:
        raise _refuse("evaluation plan: the plan handle's bytes do not hash to its digest")
    return data, digest


def _read(handle: Any) -> tuple[dict, tuple[tuple, ...], list]:
    """The plan parsed again from a handle's verified bytes, checked, with its panels' values and derived roster. The
    output record classes must still have their sealed layout."""
    data = _contents(handle)[0]
    if not _records_intact():
        raise _refuse('evaluation plan: the panel or cadence record class is not intact')
    return _checked(_parse(data))


# ------------------------------------------------------------------------------------------------ the public reader

def load(path: Any, expected_sha256: Any) -> EvaluationPlan:
    """The plan at ``path``, whose bytes must hash to ``expected_sha256`` (64 lowercase hex), strictly parsed and
    checked."""
    if not _hex64(expected_sha256):
        raise _refuse('evaluation plan: the expected sha256 is 64 lowercase hex')
    if not (type(path) is str or type(path) is PosixPath or type(path) is WindowsPath):
        raise _refuse('evaluation plan: the path is a str or a Path')
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise _refuse('evaluation plan: the file does not hash to the expected sha256')
    _checked(_parse(data))
    return _issue(data, expected_sha256)


def verify(plan_bytes: Any, request: Any, declaration: Any) -> EvaluationPlan:
    """The plan in ``plan_bytes``, after checking that its digest is the one the request and the declaration bind, that
    the request names this declaration, and that the plan and the declaration agree, with exact types, on the run id,
    the evaluation interval and the (set source, mechanics revision) pair (a declaration without them means April's,
    under the existing declaration contract). The request's milestone ownership, snapshot, checkpoint and VOID checks
    (``v5_deferred_evaluation.read_owned_milestone``) are separate prerequisites, not made here."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source, v5_run as run
    if type(plan_bytes) is not bytes:
        raise _refuse('evaluation plan: the plan is given as its bytes')
    if type(request) is not run.EvaluationRequest:
        raise _refuse('evaluation plan: the request is a deferred evaluation request')
    if (type(declaration) is not dict or not _plain(declaration, bound=_MAX_DECLARATION_INT)
            or type(declaration.get('evaluation')) is not dict):
        raise _refuse('evaluation plan: the declaration is plain JSON data with an evaluation block')
    digest = hashlib.sha256(plan_bytes).hexdigest()
    protocol, declared = request.protocol_sha256, declaration['evaluation'].get('protocol_sha256')
    if type(protocol) is not str or protocol != digest:
        raise _refuse("evaluation plan: the plan's digest is not the request's protocol_sha256")
    if type(declared) is not str or declared != digest:
        raise _refuse("evaluation plan: the plan's digest is not the declaration's evaluation.protocol_sha256")
    if type(request.declaration_sha256) is not str or run._sha(declaration) != request.declaration_sha256:
        raise _refuse('evaluation plan: the request does not name this declaration')
    plan = _checked(_parse(plan_bytes))[0]
    run_block, world = plan['run'], plan['world']
    if type(declaration.get('run_id')) is not str or declaration['run_id'] != run_block['run_id']:
        raise _refuse("evaluation plan: the declaration's run_id is not the plan's run.run_id")
    interval = declaration['evaluation'].get('interval_games')
    if type(interval) is not int or interval != run_block['interval_games']:
        raise _refuse("evaluation plan: the declaration's evaluation.interval_games is not the plan's run.interval_games")
    try:
        pair = (declared_source.read_declaration(declaration, context='declaration')[0],
                declared_mechanics.read_declaration(declaration, context='declaration'))
    except (declared_source.SetSourceError, declared_mechanics.MechanicsRevisionError) as error:
        raise _refuse(f"evaluation plan: the declaration's pair is not admitted ({error})") from None
    for key, value in zip(('set_source', 'mechanics_revision'), pair):
        if type(world[key]) is not type(value) or world[key] != value:
            raise _refuse(f"evaluation plan: the declaration's {key} is not the plan's world.{key}")
    # Admission is for a pair the trainer can launch: both declared, or neither (April's).
    try:
        declared_mechanics.require_supported(*pair, context='declaration')
        declared_mechanics.require_launch(*pair, context='declaration')
    except declared_mechanics.MechanicsRevisionError as error:
        raise _refuse(f"evaluation plan: the declared pair is not launchable ({error})") from None
    return _issue(plan_bytes, digest)


def ruleset(plan: Any):
    """The plan's rule set (``rulesets.get(world.ruleset)``). Its pair and compiled simulator tree must equal the plan's
    world (a world whose mechanics revision is still open, null, does not equal a record that names one); its team
    builder must be the plan's bank builder when the plan names one; a world that states a format or a team builder must
    state the record's. When the live registry refuses the rule set (for example a mechanics revision not yet
    declarable), that refusal stands, and the plan's open (null) pair fields are named beside it."""
    from . import rulesets
    plan = _read(plan)[0]
    world = plan['world']
    try:
        record = rulesets.get(world['ruleset'])
    except rulesets.RuleSetError as error:
        # The live registry decides; the plan's own open (null) identity fields are named beside its refusal.
        open_fields = [f'world.{key}' for key in ('set_source', 'mechanics_revision') if world[key] is None]
        note = f'; the plan also leaves {", ".join(open_fields)} open (null)' if open_fields else ''
        raise _refuse(f'evaluation plan: {error}{note}') from None
    identity = record.identity()
    name = identity['name']
    for key in ('set_source', 'mechanics_revision', 'simulator_compiled_tree_sha256'):
        if type(world[key]) is not type(identity[key]) or world[key] != identity[key]:
            raise _refuse(f"evaluation plan: world.{key} is not rule set '{name}''s")
    for key in ('format', 'team_builder'):
        if key in world and (type(world[key]) is not str or world[key] != identity[key]):
            raise _refuse(f"evaluation plan: world.{key} is not rule set '{name}''s")
    if 'builder' in plan['bank_e'] and (type(plan['bank_e']['builder']) is not str
                                        or plan['bank_e']['builder'] != identity['team_builder']):
        raise _refuse(f"evaluation plan: bank_e.builder is not rule set '{name}''s team builder")
    return record


def panels(plan: Any) -> tuple[tuple[InEnginePanel, ...], FoulPlayCadence]:
    """The in-engine panels, in plan order, and the Foul Play cadence block."""
    document, in_engine, _ = _read(plan)
    records = tuple(_checked_record.build(_PANEL_SEAL, values, _panel_ok) for values in in_engine)
    cadence = _checked_record.build(_CADENCE_SEAL, _cadence(document), _cadence_ok)
    if cadence is None or any(record is None for record in records):
        raise _refuse('evaluation plan: a panel or cadence record does not read back as its values')
    return records, cadence


def roster_member(plan: Any, panel_id: Any, declared_games: Any) -> bool:
    """True only when (``panel_id``, ``declared_games``) is a match of the in-engine roster."""
    if type(panel_id) is not str or not _int(declared_games) or not -_MAX_INT <= declared_games <= _MAX_INT:
        raise _refuse('evaluation plan: a roster query is a str panel id and an int milestone within MAX_INT')
    _, _, derived = _read(plan)
    return any(row[0] == panel_id and row[1] == declared_games for row in derived)


def document(plan: Any) -> dict:
    """A fresh copy of the whole plan, parsed again from the handle's verified bytes. No function accepts it back."""
    return _read(plan)[0]
