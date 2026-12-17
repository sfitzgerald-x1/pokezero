"""The shared driver contract of the Gen 3 proof lane (review round 2, section B): ONE canonical ``driver_sha256``.

Dependency-light on purpose: standard library only (hashlib, json, re), no import of any other gpu_engine module, so
the scenario converter (``gpu_engine/proof_scenarios.py``), the numerical runner (``gpu_engine/move_proof.py``), the
capture producer (``gpu_engine/proof_capture.py``) and the exact verifier (``gpu_engine/mechanic_proof_verify.py``) can
all import it without a cycle and without numpy / JAX. Each of them must CALL :func:`driver_sha256` on the scenario it
actually plays; a producer never copies the digest out of a declaration.

What the driver identity covers (:func:`driver_payload`). Everything that decides which choice a lane submits:

* the move_proof seed (``MOVE_PROOF_SEED``: the random tape, the initial tie and the seeded policy are keyed on it,
  move_proof.py:761-768, :798), the battle format (``MOVE_PROOF_FORMAT``) and the simulator start seed
  (``SIMULATOR_SEED``, move_proof.py:1201);
* the driver version and the named choice rules (``CHOICE_RULES``): how a scripted command resolves, the seeded
  fallback, replacement selection and switch resolution. A change to any rule must change ``DRIVER_VERSION`` or the
  rule text, so every digest moves with it;
* the scenario name and its identity move (both seed the tape and the policy), the LOGICAL lane ordinal, the lane
  case label, the step count, the policy, the opening and the lane case's script.

What it does NOT cover: the teams and the force plan. Those have their own digests (``teams_sha256`` and the force
digest) and stay independent, so a team change is never hidden inside a driver change or the reverse.

Logical lane, not physical slot. The digest takes ``(scenario, logical_lane)`` and nothing else: no batch width, no
physical slot, no lane count (``lanes``: the number of lanes played, which a batching run may pad) and no modulo. The
logical lane must index ``lane_cases`` exactly (``0 <= lane < len(lane_cases)``); move_proof's ``lane % len(cases)``
aliasing is refused (``DRIVER_LANE_OUT_OF_RANGE``), because an aliased lane would replay another lane's case under
another seed. move_proof seeds the tape and the policy with the same logical ordinal (``|{lane}|``). A batching
implementation that places a lane in another physical slot therefore keeps its digest, and one that renumbers the
lane (changes its logical ordinal, i.e. reseeds it) changes the digest and fails :func:`check_driver`.

Script keys are canonicalised ONCE (:func:`canonical_script`): an int step, or the canonical ASCII decimal string of
one (``'0'``, ``'12'``; what a JSON round trip turns an int key into). A non-canonical string (``'01'``, ``'+1'``,
``' 1'``, a non-ASCII digit) is refused, and two keys that collapse to the same integer (``1`` and ``'1'``) are refused
by name; the digest is the same for int keys and their JSON round trip.

Public validation API (used by the converter instead of the verifier's private parsers; the verifier should call it
too): :func:`chance_plan_findings` (the static chance-plan rules, with the G6 initial-tie step-0 exception),
:func:`check_driver`, :func:`canonical_script`, :func:`int_script`, :func:`is_initial_tie_row`.
"""
from __future__ import annotations

import hashlib
import json
import re

# ---- Shared constants (moved here from proof_scenarios.py:76-77; move_proof.py:73-74 must import them) ----------------

MOVE_PROOF_SEED = 'move-proof-v2'                       # move_proof.SEED
MOVE_PROOF_FORMAT = 'gen3customgame@@@sleepclausemod'   # move_proof.FORMAT
SIMULATOR_SEED = (1, 2, 3, 4)                           # move_proof._run_scenario: ask(..., cmd='start', seed=[1, 2, 3, 4])

DRIVER_SCHEMA = 'pokezero.proof_driver.driver.v1'
DRIVER_VERSION = 'pokezero.proof_driver.v1'

# The choice rules of move_proof.policy_choice (READ move_proof.py:776-806) that affect what a lane submits. They are
# part of every driver digest: changing one is a new driver.
CHOICE_RULES = {
    'scripted_command': "a script or opening entry 'move:<id>' resolves to 'move K' (K the 1-based slot of <id> in the "
                        "active's moves) and is submitted only when slot K is legal in the request mask; '' means "
                        'unscripted',
    'fallback': 'an unscripted or unresolvable step takes the seeded policy: Random(seed|move|scenario|lane|step|side|'
                'choice); the preferred move with probability p_move, else a switch with probability p_switch (or when '
                'no move is legal), else a uniform legal move',
    'replacement_selection': 'a forced replacement is answered by the seeded policy (uniform over legal switches); '
                             'scripted replacements are not supported (GAPS G2)',
    'switch_resolution': "none: a scripted 'switch:' command is refused by this contract (DRIVER_COMMAND_UNSUPPORTED) "
                         'instead of reaching the seeded fallback',
    'unasked_side': "a side whose request mask is empty submits '' (not asked)",
    'random_tape': 'Random(seed|move|scenario|lane|step) per step, then the lane case force overwrites its coordinates',
    'initial_tie': 'Random(seed|move|scenario|lane|init).randrange(2) unless the force names initial_tie',
}

# The chance-plan row fields (mechanic_proof.CHANCE_PLAN_KEYS; mechanic_proof_verify._PLAN_KEYS), in authored order.
PLAN_KEYS = ('step', 'event', 'role', 'coordinate', 'draw', 'bound', 'threshold', 'outcome')
CHANCE_OUTCOMES = ('success', 'failure')                # mechanic_proof_verify.CHANCE_OUTCOMES
COORDINATE = re.compile(r'[a-z_][a-z0-9_]*(\.[0-9]+)*')  # mechanic_proof_verify._COORDINATE
# GAPS G6 / review F.G6: the one roll allowed at the normalised step 0 is the initial (lead entry) speed tie.
INITIAL_TIE = 'initial_tie'
INITIAL_TIE_BOUND = 2

_DECIMAL = re.compile(r'(0|[1-9][0-9]*)')
_MOVE_COMMAND = re.compile(r'move:[a-z0-9]+')
_POLICY_KEYS = frozenset({'prefer', 'p_move', 'p_switch'})


class DriverContractError(ValueError):
    """A scenario or lane the driver contract refuses. ``code`` names the rule; ``detail`` says where."""

    def __init__(self, code: str, detail: str):
        super().__init__(f'{code}: {detail}')
        self.code = code
        self.detail = detail


# ---- Canonical bytes -------------------------------------------------------------------------------------------------

def canonical_json(value) -> bytes:
    """Compact canonical JSON (sorted keys, ``,``/``:``, ASCII, finite): byte-identical to mechanic_proof._canonical."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def canonical_sha256(value) -> str:
    """SHA-256 hex of :func:`canonical_json`; equal to mechanic_proof.canonical_sha256 for the same value."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


# ---- Scripts ---------------------------------------------------------------------------------------------------------

def _step_key(key) -> int:
    if type(key) is int:
        if key < 0:
            raise DriverContractError('DRIVER_SCRIPT_KEY_MALFORMED', f'step {key} is negative')
        return key
    if type(key) is str:
        if _DECIMAL.fullmatch(key) is None:
            raise DriverContractError('DRIVER_SCRIPT_KEY_NONCANONICAL',
                                      f'{key!r} is not the canonical ASCII decimal of a step')
        return int(key)
    raise DriverContractError('DRIVER_SCRIPT_KEY_MALFORMED', f'{key!r} is neither an int step nor its decimal string')


def _command(text, where: str) -> str:
    if type(text) is not str or (text != '' and _MOVE_COMMAND.fullmatch(text) is None):
        raise DriverContractError('DRIVER_COMMAND_UNSUPPORTED', f"{where}: {text!r} is neither 'move:<id>' nor ''")
    return text


def canonical_script(script) -> list:
    """A lane case script ({step: [p1, p2]}, int or canonical decimal-str keys) -> [[step, [p1, p2]], ...] sorted by
    step. The ONE canonicalisation every consumer uses. Refuses non-canonical keys, keys that collapse to the same
    integer, and commands other than ``move:<id>`` / ``''``."""
    if type(script) is not dict:
        raise DriverContractError('DRIVER_SCRIPT_MALFORMED', 'a lane case script is an object step -> [p1, p2]')
    out = {}
    for key, pair in script.items():
        step = _step_key(key)
        if step in out:
            raise DriverContractError('DRIVER_SCRIPT_KEY_ALIAS', f'keys {out[step][0]!r} and {key!r} are the same '
                                                                 f'step {step}')
        if type(pair) is not list or len(pair) != 2:
            raise DriverContractError('DRIVER_SCRIPT_MALFORMED', f'step {step}: [p1 command, p2 command]')
        out[step] = (key, [_command(pair[0], f'step {step} p1'), _command(pair[1], f'step {step} p2')])
    return [[step, out[step][1]] for step in sorted(out)]


def int_script(script) -> dict:
    """The script with int keys (what move_proof.policy_choice looks up, ``step in case['script']``), after
    :func:`canonical_script`. Use it on every scenario read back from JSON."""
    return {step: list(pair) for step, pair in canonical_script(script)}


# ---- The driver identity -----------------------------------------------------------------------------------------------

def _scenario_fields(scenario) -> tuple:
    if type(scenario) is not dict:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', 'a capture scenario is an object')
    name, move, steps = scenario.get('name'), scenario.get('move'), scenario.get('steps')
    if type(name) is not str or not name:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', 'name must be a non-empty str')
    if type(move) is not str or re.fullmatch(r'[a-z0-9]+', move) is None:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', f'move must be a move id, got {move!r}')
    if type(steps) is not int or steps < 1:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', f'steps must be an int >= 1, got {steps!r}')
    policy = scenario.get('policy')
    if (type(policy) is not dict or set(policy) != _POLICY_KEYS
            or any(type(policy[k]) is not list or len(policy[k]) != 2 for k in _POLICY_KEYS)):
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', 'policy holds exactly prefer, p_move, p_switch, each '
                                                               '[side 0, side 1]')
    opening = scenario.get('opening', [])
    if type(opening) is not list:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', 'opening must be a list of [p1, p2]')
    for k, pair in enumerate(opening):
        if type(pair) is not list or len(pair) != 2:
            raise DriverContractError('DRIVER_SCENARIO_MALFORMED', f'opening[{k}]: [p1 command, p2 command]')
        _command(pair[0], f'opening[{k}] p1')
        _command(pair[1], f'opening[{k}] p2')
    cases = scenario.get('lane_cases')
    if type(cases) is not list or not cases:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', 'a proof scenario has a non-empty lane_cases list')
    return name, move, steps, policy, opening, cases


def driver_payload(scenario, lane) -> dict:
    """The canonical object :func:`driver_sha256` hashes, for one LOGICAL lane of one capture scenario."""
    name, move, steps, policy, opening, cases = _scenario_fields(scenario)
    if type(lane) is not int or not 0 <= lane < len(cases):
        raise DriverContractError('DRIVER_LANE_OUT_OF_RANGE', f'logical lane {lane!r} does not index the '
                                                              f'{len(cases)} lane cases (no modulo aliasing)')
    case = cases[lane]
    if type(case) is not dict or type(case.get('label')) is not str or not case['label']:
        raise DriverContractError('DRIVER_SCENARIO_MALFORMED', f'lane case {lane} needs a non-empty label')
    script = canonical_script(case.get('script'))
    late = [step for step, _ in script if step >= steps]
    if late:
        raise DriverContractError('DRIVER_SCRIPT_BEYOND_STEPS', f'lane {lane}: script steps {late} are never played '
                                                                f'(steps {steps}, keyed from 0)')
    return {'schema': DRIVER_SCHEMA, 'driver_version': DRIVER_VERSION, 'seed': MOVE_PROOF_SEED,
            'format': MOVE_PROOF_FORMAT, 'simulator_seed': list(SIMULATOR_SEED), 'choice_rules': dict(CHOICE_RULES),
            'scenario': name, 'move': move, 'lane': lane, 'label': case['label'], 'steps': steps,
            'policy': policy, 'opening': opening, 'script': script}


def driver_sha256(scenario, lane) -> str:
    """THE driver identity of one logical lane (canonical SHA-256 of :func:`driver_payload`)."""
    return canonical_sha256(driver_payload(scenario, lane))


def check_driver(scenario, lane, claimed) -> str:
    """Recompute the driver digest of ``(scenario, lane)`` and compare it with ``claimed``; return it, or raise
    ``DriverContractError('DRIVER_MISMATCH', ...)``. The verifier and the builder call this, never a copied digest."""
    actual = driver_sha256(scenario, lane)
    if claimed != actual:
        raise DriverContractError('DRIVER_MISMATCH', f'lane {lane}: the recomputed driver digest {actual} is not '
                                                     f'the claimed {claimed!r}')
    return actual


# ---- Chance plans (the static rules; review B: a public API instead of the verifier's private parsers) -----------------

def _int(value) -> bool:
    return type(value) is int


def is_initial_tie_row(row) -> bool:
    """A plan row that names the initial tie (by event, role or coordinate)."""
    return type(row) is dict and INITIAL_TIE in (row.get('event'), row.get('role'), row.get('coordinate'))


def _initial_tie_errors(row) -> list:
    """The one roll allowed at step 0: [0, initial_tie, initial_tie, initial_tie, 0|1, 2, null, null]."""
    ok = (row['step'] == 0 and row['event'] == INITIAL_TIE and row['role'] == INITIAL_TIE
          and row['coordinate'] == INITIAL_TIE and row['bound'] == INITIAL_TIE_BOUND and _int(row['draw'])
          and row['threshold'] is None and row['outcome'] is None)
    return [] if ok else [f'an initial-tie row is exactly [0, {INITIAL_TIE}, {INITIAL_TIE}, {INITIAL_TIE}, draw, '
                          f'{INITIAL_TIE_BOUND}, null, null], got {row!r}']


def chance_plan_findings(force, plan) -> list:
    """Every static finding on a lane's force plan and chance plan: [(code, detail)], empty when the lane passes.

    The rules are mechanic_proof_verify._forced / _parse_chance_plan (READ mpv:1860-1920) with one amendment (GAPS G6,
    review F.G6): a row at the normalised step 0 is allowed only as the initial tie (:func:`_initial_tie_errors`); any
    other row needs step >= 1, and an initial-tie row at another step or of another shape is ``INITIAL_TIE_MALFORMED``.
    """
    out = []
    if type(force) is not dict:
        return [('FORCE_MALFORMED', 'the force plan is an object coordinate -> int')]
    for coordinate, value in force.items():
        if type(coordinate) is not str or COORDINATE.fullmatch(coordinate) is None:
            out.append(('FORCE_COORDINATE_MALFORMED', f'{coordinate!r}'))
        if not _int(value) or value < 0:
            out.append(('FORCE_MALFORMED', f'{coordinate!r}: {value!r}'))
    if type(plan) is not list:
        return out + [('PLAN_MALFORMED', 'the chance plan is a list of rows')]
    seen, drawn = set(), {}
    for i, p in enumerate(plan):
        if type(p) is not dict or set(p) != set(PLAN_KEYS):
            out.append(('PLAN_ROW_MALFORMED', f'row {i}: an object holding exactly {list(PLAN_KEYS)}'))
            continue
        step, event, role, coordinate, draw, bound, threshold, outcome = (p[k] for k in PLAN_KEYS)
        if (not _int(step) or type(event) is not str or not event.strip() or type(role) is not str
                or not role.strip() or type(coordinate) is not str or not coordinate or not _int(bound) or bound < 1
                or (draw is not None and (not _int(draw) or draw < 0))
                or (threshold is not None and (not _int(threshold) or threshold < 0))
                or outcome not in (None,) + CHANCE_OUTCOMES):
            out.append(('PLAN_FIELD_TYPE', f'row {i}: {p!r} (int step, bound >= 1, null or int >= 0 draw and '
                                           'threshold, non-empty event, role and coordinate)'))
            continue
        if COORDINATE.fullmatch(coordinate) is None:
            out.append(('PLAN_COORDINATE_MALFORMED', f'row {i}: coordinate {coordinate!r}'))
        if is_initial_tie_row(p):
            out += [('INITIAL_TIE_MALFORMED', f'row {i}: {e}') for e in _initial_tie_errors(p)]
        elif step < 1:
            out.append(('PLAN_STEP_BELOW_1', f'row {i}: step {step} (only the {INITIAL_TIE} row may use the '
                                             'normalised step 0; GAPS G6)'))
        if threshold is not None and threshold > bound:
            out.append(('PLAN_THRESHOLD_ABOVE_BOUND', f'row {i}: threshold {threshold} > bound {bound}'))
        if draw is None:
            if threshold is not None or outcome is not None:
                out.append(('PLAN_NO_DRAW_HAS_OUTCOME', f'row {i}: a no-draw row names no threshold and no outcome'))
        else:
            if not 0 <= draw < bound:
                out.append(('PLAN_DRAW_OUT_OF_BOUND', f'row {i}: draw {draw} outside 0..{bound - 1}'))
            derived = None if threshold is None else ('success' if draw < threshold else 'failure')
            if outcome != derived:
                out.append(('PLAN_OUTCOME_INCONSISTENT', f'row {i}: draw {draw} against threshold {threshold} gives '
                                                         f'{derived}, the row states {outcome}'))
            if force.get(coordinate) != draw:
                out.append(('PLAN_DRAW_NOT_FORCE', f'row {i}: {coordinate} draws {draw}; the force is '
                                                   f'{force.get(coordinate)!r}'))
            drawn[coordinate] = draw
        if (step, coordinate) in seen:
            out.append(('PLAN_ROLL_TWICE', f'row {i}: ({step}, {coordinate}) is listed twice'))
        seen.add((step, coordinate))
    stray = sorted(str(k) for k in force if k not in drawn)
    if stray:
        out.append(('FORCE_NOT_PLANNED', f'forced {stray} never drawn in the plan'))
    return out
