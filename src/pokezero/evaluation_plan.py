"""A generic reader of an evaluation plan (schema ``pokezero.v5.evaluation_plan.v1``).

An evaluation plan is a frozen JSON document. A run's declaration binds it by digest (``evaluation.protocol_sha256``),
and each deferred evaluation request carries the same digest. This module reads a plan and answers the questions an
evaluator asks before it loads any model. It checks IDENTITY and MEMBERSHIP only; whether a plan's values are the
registered ones is the freeze's job, not this reader's.

- ``load(path, expected_sha256)``: the file's bytes must hash to ``expected_sha256``; strict JSON (a duplicate key, NaN
  or an infinite number refuses); exactly the plan's top-level keys and its schema.
- ``verify(plan_bytes, request, declaration)``: the plan's digest equals the request's ``protocol_sha256`` and the
  declaration's ``evaluation.protocol_sha256``, and the request names that declaration by its digest.
- ``ruleset(plan)``: the plan's rule set (``rulesets.get``), whose pair and simulator tree must equal the plan's world.
- ``panels(plan)``: the in-engine panels and the Foul Play cadence block, as typed values.
- ``roster_member(plan, panel_id, declared_games)``: whether a match is in the plan's in-engine roster. The roster is
  re-derived from the panel schedules on every call and must equal the embedded one exactly.

Every function takes the plan as plain JSON data and re-checks all of it on every call (exact JSON types throughout:
no subclass, no tuple, finite floats, ints within MAX_INT, at most MAX_ROSTER_ROWS derived matches). Nothing returned
is accepted back by any function here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PosixPath, WindowsPath
from typing import Any, NamedTuple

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


class EvaluationPlanError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> EvaluationPlanError:
    return EvaluationPlanError(message)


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
    except EvaluationPlanError:
        raise
    except (ValueError, RecursionError):   # undecodable, not JSON, or an int beyond the interpreter's digit limit
        raise _refuse('evaluation plan: not strict UTF-8 JSON') from None
    return plan


def _plain(value: Any, depth: int = 0) -> bool:
    """Exactly JSON data: dict with str keys, list, str, int within MAX_INT, finite float, bool or None, by type
    identity."""
    if depth > 64:
        return False
    kind = type(value)
    if kind is dict:
        return all(type(key) is str and _plain(item, depth + 1) for key, item in value.items())
    if kind is list:
        return all(_plain(item, depth + 1) for item in value)
    if kind is float:
        return math.isfinite(value)
    if kind is int:
        return -MAX_INT <= value <= MAX_INT
    return value is None or kind is str or kind is bool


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
    run = _keys(plan['run'], RUN_KEYS, 'run')
    first, interval, last = run['first_declared_games'], run['interval_games'], run['last_declared_games']
    if (not all(_int(v) and v > 0 for v in (first, interval, last)) or first > last or (last - first) % interval
            or type(run['final_is_last_milestone']) is not bool or type(run['run_id']) is not str or not run['run_id']):
        raise _refuse('evaluation plan: the run schedule is not positive ints on one interval')
    return first, interval, last


def _panels(plan: dict, schedule: tuple[int, int, int]) -> tuple[InEnginePanel, ...]:
    first_run, interval, last_run = schedule
    in_engine = plan['in_engine']
    if type(in_engine) is not dict or type(in_engine.get('panels')) is not list or not in_engine['panels']:
        raise _refuse('evaluation plan: in_engine.panels must be a non-empty list')
    out = []
    for index, panel in enumerate(in_engine['panels']):
        panel = _keys(panel, PANEL_KEYS, f'in_engine.panels[{index}]')
        values = InEnginePanel(*(panel[field] for field in InEnginePanel._fields))
        first, last, step, opponent = values.first_declared_games, values.last_declared_games, values.step, values.opponent_declared_games
        if (type(values.id) is not str or not values.id or type(values.opponent_kind) is not str or not values.opponent_kind
                or not all(_int(v) for v in (first, last, step, values.cluster_start, values.cluster_stop))
                or not (opponent is None or (_int(opponent) and 0 < opponent < first))
                or not 0 <= values.cluster_start < values.cluster_stop or step <= 0 or first > last or (last - first) % step):
            raise _refuse(f'evaluation plan: in_engine.panels[{index}] is not a well-formed panel')
        if first < first_run or last > last_run or (first - first_run) % interval or step % interval:
            raise _refuse(f"evaluation plan: panel {values.id!r}'s schedule is not on the run's milestones")
        out.append(values)
    if len({panel.id for panel in out}) != len(out):
        raise _refuse('evaluation plan: two in-engine panels share an id')
    if sum((panel.last_declared_games - panel.first_declared_games) // panel.step + 1 for panel in out) > MAX_ROSTER_ROWS:
        raise _refuse(f'evaluation plan: the panel schedules derive more than {MAX_ROSTER_ROWS} matches')
    return tuple(out)


def _cadence(plan: dict) -> FoulPlayCadence:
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
    return FoulPlayCadence(block['cadence'], rule_json, start, stop, quarter)


def _derived_in_engine(panels: tuple[InEnginePanel, ...]) -> list:
    return [[panel.id, games, panel.opponent_declared_games, 2 * (panel.cluster_stop - panel.cluster_start)]
            for panel in panels for games in range(panel.first_declared_games, panel.last_declared_games + 1, panel.step)]


def _roster(plan: dict, panels: tuple[InEnginePanel, ...]) -> list:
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
    totals = _keys(roster['totals'], TOTAL_KEYS, 'roster.totals')
    want = dict(in_engine_matches=len(derived), in_engine_games=sum(row[3] for row in derived),
                foulplay_points=len(foulplay), foulplay_games=sum(row[2] for row in foulplay))
    if any(not _int(totals[key]) or totals[key] != value for key, value in want.items()):
        raise _refuse(f'evaluation plan: roster.totals must be {want}')
    return derived


def _checked(plan: Any) -> tuple[dict, tuple[InEnginePanel, ...], list]:
    """The whole plan checked; returns a private copy, its panels and its derived in-engine roster."""
    if type(plan) is not dict or not _plain(plan):
        raise _refuse('evaluation plan: a plan is plain JSON data (exact types, finite numbers)')
    if sorted(plan) != sorted(TOP_LEVEL):
        raise _refuse(f'evaluation plan: the top-level keys must be exactly {list(TOP_LEVEL)} '
                      f'(unknown {sorted(set(plan) - set(TOP_LEVEL))}, missing {sorted(set(TOP_LEVEL) - set(plan))})')
    plan = json.loads(json.dumps(plan, allow_nan=False))   # a private copy: the caller's object is not read again
    if plan['schema'] != SCHEMA or not (_int(plan['plan_revision']) and plan['plan_revision'] > 0):
        raise _refuse(f'evaluation plan: the schema must be {SCHEMA} with a positive int plan_revision')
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


# ------------------------------------------------------------------------------------------------ the public reader

def load(path: Any, expected_sha256: Any) -> dict:
    """The plan at ``path``, whose bytes must hash to ``expected_sha256`` (64 lowercase hex), strictly parsed and
    checked."""
    if not _hex64(expected_sha256):
        raise _refuse('evaluation plan: the expected sha256 is 64 lowercase hex')
    if not (type(path) is str or type(path) is PosixPath or type(path) is WindowsPath):
        raise _refuse('evaluation plan: the path is a str or a Path')
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise _refuse('evaluation plan: the file does not hash to the expected sha256')
    return _checked(_parse(data))[0]


def verify(plan_bytes: Any, request: Any, declaration: Any) -> dict:
    """The plan in ``plan_bytes``, after checking that its digest is the one the request and the declaration bind, and
    that the request names this declaration."""
    from . import v5_run as run
    if type(plan_bytes) is not bytes:
        raise _refuse('evaluation plan: the plan is given as its bytes')
    if type(request) is not run.EvaluationRequest:
        raise _refuse('evaluation plan: the request is a deferred evaluation request')
    if type(declaration) is not dict or not _plain(declaration) or type(declaration.get('evaluation')) is not dict:
        raise _refuse('evaluation plan: the declaration is plain JSON data with an evaluation block')
    digest = hashlib.sha256(plan_bytes).hexdigest()
    protocol, declared = request.protocol_sha256, declaration['evaluation'].get('protocol_sha256')
    if type(protocol) is not str or protocol != digest:
        raise _refuse("evaluation plan: the plan's digest is not the request's protocol_sha256")
    if type(declared) is not str or declared != digest:
        raise _refuse("evaluation plan: the plan's digest is not the declaration's evaluation.protocol_sha256")
    if type(request.declaration_sha256) is not str or run._sha(declaration) != request.declaration_sha256:
        raise _refuse('evaluation plan: the request does not name this declaration')
    return _checked(_parse(plan_bytes))[0]


def ruleset(plan: Any):
    """The plan's rule set (``rulesets.get(world.ruleset)``). Its pair and compiled simulator tree must equal the plan's
    world; a world whose mechanics revision is still open (null) does not equal a record that names one."""
    from . import rulesets
    plan = _checked(plan)[0]
    world = plan['world']
    try:
        record = rulesets.get(world['ruleset'])
    except rulesets.RuleSetError as error:
        raise _refuse(f'evaluation plan: {error}') from None
    identity = record.identity()
    for key in ('set_source', 'mechanics_revision', 'simulator_compiled_tree_sha256'):
        if type(world[key]) is not type(identity[key]) or world[key] != identity[key]:
            raise _refuse(f"evaluation plan: world.{key} is not rule set '{identity['name']}''s")
    return record


def panels(plan: Any) -> tuple[tuple[InEnginePanel, ...], FoulPlayCadence]:
    """The in-engine panels, in plan order, and the Foul Play cadence block."""
    plan, in_engine, _ = _checked(plan)
    return in_engine, _cadence(plan)


def roster_member(plan: Any, panel_id: Any, declared_games: Any) -> bool:
    """True only when (``panel_id``, ``declared_games``) is a match of the in-engine roster."""
    if type(panel_id) is not str or not _int(declared_games) or not -MAX_INT <= declared_games <= MAX_INT:
        raise _refuse('evaluation plan: a roster query is a str panel id and an int milestone within MAX_INT')
    _, _, derived = _checked(plan)
    return any(row[0] == panel_id and row[1] == declared_games for row in derived)
