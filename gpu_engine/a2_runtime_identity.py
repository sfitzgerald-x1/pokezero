"""Runtime & process identity, warm-cache assertion, closed eligibility table, and submitted-action mapping check.

Four responsibilities in one stdlib + numpy module (no JAX, engine, reader or simulator import at module load):

1. Live process code identity (preserving the v1 API):
   - `imported_modules()`: every imported module with relative origin and file sha256;
   - `callable_origins(named)`: defining file, line, source sha256 of named callables (including PythonReferenceBackend);
   - `identity(callables)`: combined code-identity record with canonical digests.
2. Sealed runtime & process identity record (`runtime_identity.json`, schema `pokezero.a2.runtime.v1`) bound into `exec_id`:
   - interpreter, process isolation, jax/jaxlib, precision, device kind, lowering_id;
   - XLA_FLAGS (recorded verbatim + sha256; thread caps must NEVER go through XLA_FLAGS);
   - thread caps (library thread env vars, compile threads, CPU affinity);
   - Node binary version/sha256 and per-launch/reset verification of designated live simulator children;
   - simulator root, git HEAD, and compiled-tree digest;
   - warm-cache assertion for compiled runs (fails closed with `RUNTIME_WARM_CACHE_COLD` when cold is claimed warm);
   - self-binding `runtime_sha256` and `exec_id` / CampaignFreeze route verification (`verify_runtime_identity`).
3. The ONE canonical closed eligibility & unit-status table (imported by both `observation_parity_gate.py` and
   `a2_evaluate_directed.py`):
   - Every bridge and witness unit ending maps to a named status in `ELIGIBILITY_TABLE`;
   - `SHOWDOWN_ERROR`, `UNRESOLVED`, `HARNESS_ERROR`, `UNRESOLVED_CHANCE_ROLE`, `INITIAL_RANDOM`,
     `SCRIPT_INVALID_FOR_ENGINE`, and early script end NEVER shorten the scored prefix;
   - Turn-cap successor `LEGAL_ACTION_MISMATCH` keeps step `m` eligible; `NO_REFERENCE_REQUEST` keeps the played prefix;
   - Any unknown status fails closed (`UNKNOWN_UNIT_STATUS`).
4. Submitted simulator action <-> D `map_actions` verification:
   - Translates the literal choice actually submitted to the simulator (`row.submitted_action`) through the bound
     boundary `battle` and `request` and checks it against D's `map_actions` (`d_view.switch_targets`,
     `frames.action`, `frames.engine_action`), emitting `SUBMITTED_ACTION_MAP_MISMATCH` on any disagreement.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import platform
import re
import sys
import sysconfig
import time
from types import MappingProxyType
from typing import Any, NamedTuple

from . import a2_schema as S
from .a2_digest import json_digest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------------------------------------------
# 1. Live process code identity (v1 API, extended with PythonReferenceBackend.encode).

P_CALLABLES = (
    ('gpu_engine.a2_python_view', 'PythonOwner'),
    ('pokezero.live_protocol_actor', 'PythonBackend.__init__'),
    ('pokezero.live_protocol_actor', 'PythonBackend.ingest'),
    ('pokezero.live_protocol_actor', 'PythonBackend.encode'),
    ('pokezero.live_protocol_actor', 'PythonReferenceBackend.encode'),
    ('pokezero.live_protocol_actor', '_packet'),
    ('pokezero.local_showdown', 'LocalShowdownEnv.__init__'),
    ('pokezero.local_showdown', 'LocalShowdownEnv._apply_event'),
    ('pokezero.local_showdown', 'LocalShowdownEnv._sync_incremental_state'),
    ('pokezero.local_showdown', 'LocalShowdownEnv.observe'),
    ('pokezero.showdown', '_ReplayParser'),
    ('pokezero.belief', 'PublicBattleBeliefEngine'),
    ('pokezero.dex', 'load_showdown_dex_cached'),
)


def _prefixes():
    out = [('repo', REPO_ROOT)]
    paths = sysconfig.get_paths()
    for key, label in (('purelib', 'site'), ('platlib', 'site'), ('stdlib', 'stdlib'), ('platstdlib', 'stdlib')):
        if paths.get(key):
            out.append((label, os.path.abspath(paths[key])))
    # longest prefix first, so site-packages inside a venv under the stdlib prefix is matched as site
    return sorted(set(out), key=lambda item: -len(item[1]))


def relative_origin(path, prefixes=None):
    path = os.path.abspath(path)
    for label, prefix in prefixes or _prefixes():
        if path == prefix or path.startswith(prefix + os.sep):
            return f'{label}:{os.path.relpath(path, prefix)}'
    return f'other:{os.path.basename(path)}'


def _file_sha(path, cache):
    if path not in cache:
        try:
            with open(path, 'rb') as stream:
                cache[path] = hashlib.sha256(stream.read()).hexdigest()
        except OSError:
            cache[path] = None
    return cache[path]


def imported_modules():
    """[{module, origin, sha256}] for every imported module with a file, sorted by module name."""
    prefixes, cache, out = _prefixes(), {}, []
    for name, module in sorted(list(sys.modules.items()), key=lambda kv: kv[0]):
        path = getattr(module, '__file__', None)
        if not path or not isinstance(path, str):
            continue
        out.append(dict(module=name, origin=relative_origin(path, prefixes), sha256=_file_sha(path, cache)))
    return out


def _resolve(module, qualname):
    obj = importlib.import_module(module)
    for part in qualname.split('.'):
        obj = getattr(obj, part)
    return obj


def callable_origins(named):
    """{module:qualname: {module, file, line, source_sha256} | {error}} for (module, qualname) pairs."""
    prefixes, out = _prefixes(), {}
    for module, qualname in named:
        key = f'{module}:{qualname}'
        try:
            obj = inspect.unwrap(_resolve(module, qualname))
            source, line = inspect.getsourcelines(obj)
            out[key] = dict(module=getattr(obj, '__module__', module),
                            file=relative_origin(inspect.getsourcefile(obj), prefixes), line=line,
                            source_sha256=hashlib.sha256(''.join(source).encode()).hexdigest())
        except Exception as error:
            out[key] = dict(error=f'{type(error).__name__}: {error}'[:300])
    return out


def identity(callables=P_CALLABLES):
    modules = imported_modules()
    origins = callable_origins(callables)
    return dict(schema='pokezero.a2.runtime_identity.v1', python=sys.version.split()[0], modules=modules,
                modules_sha256=json_digest(modules), module_count=len(modules), callables=origins,
                callables_sha256=json_digest(origins))


# ---------------------------------------------------------------------------------------------------------------
# 2. The ONE closed eligibility & unit-status table (ER §3, RR §4/§5 & first pass item 8).
#    Imported by both observation_parity_gate.py and a2_evaluate_directed.py so there is one table, not two.

BRIDGE_TERMINAL_STATUSES = frozenset({'MATCHED_TERMINAL', 'MATCHED_WIN', 'MATCHED_TIE'})
BRIDGE_TURN_CAP_STATUSES = MappingProxyType({
    'MATCHED_THROUGH_TURN20': 20,
    'MATCHED_THROUGH_TURN200': 200,
})
BRIDGE_CLEAN_STATUSES = frozenset(
    set(BRIDGE_TERMINAL_STATUSES) | set(BRIDGE_TURN_CAP_STATUSES) | {'REQUEST_CAP'}
)
BRIDGE_DIVERGENCE_STATUSES = frozenset({
    'STATE_MISMATCH',
    'TERMINAL_MISMATCH',
    'LEGAL_ACTION_MISMATCH',
    'GPU_INVALID_ACTION',
    'NO_REFERENCE_REQUEST',
    'INITIAL_CONTRACT_MISMATCH',
    'UNRESOLVED_INITIAL_CHANCE',
})
BRIDGE_FATAL_STATUSES = frozenset({
    'HARNESS_ERROR',
    'UNRESOLVED_CHANCE_ROLE',
    'SHOWDOWN_ERROR',
    'UNRESOLVED',
})
BRIDGE_DEV_ONLY_STATUSES = frozenset({'STEP_LIMIT'})
BRIDGE_STATUSES = frozenset(
    BRIDGE_CLEAN_STATUSES | BRIDGE_DIVERGENCE_STATUSES | BRIDGE_FATAL_STATUSES | BRIDGE_DEV_ONLY_STATUSES
)

WITNESS_CLEAN_STATUSES = frozenset({'TERMINAL', 'SCRIPT_END'})
WITNESS_FATAL_STATUSES = frozenset({
    'SHOWDOWN_ERROR',
    'UNRESOLVED',
    'INITIAL_RANDOM',
    'SCRIPT_INVALID_FOR_ENGINE',
    'HARNESS_ERROR',
})
WITNESS_DEV_ONLY_STATUSES = frozenset({'STEP_LIMIT'})
WITNESS_STATUSES = frozenset(WITNESS_CLEAN_STATUSES | WITNESS_FATAL_STATUSES | WITNESS_DEV_ONLY_STATUSES)

# Statuses that must NEVER shorten the scored prefix (ER §3, RR item 8).
PREFIX_SHORTENING_FORBIDDEN_STATUSES = frozenset({
    'SHOWDOWN_ERROR',
    'UNRESOLVED',
    'HARNESS_ERROR',
    'UNRESOLVED_CHANCE_ROLE',
    'INITIAL_RANDOM',
    'SCRIPT_INVALID_FOR_ENGINE',
})

BRIDGE_UNIT_KINDS = frozenset({'a2_bridge', 'a2_slice'})
WITNESS_UNIT_KINDS = frozenset({
    'witness', 'legal_witness', 'custom_witness', 'guard_d_only',
    'fault', 'overlay', 'nseat', 'companion', 'before_fix', 'after_fix', 'counterpart',
})


def _build_eligibility_table() -> MappingProxyType:
    raw: dict[tuple[str, str], MappingProxyType] = {}
    for st in sorted(BRIDGE_TERMINAL_STATUSES):
        raw[('bridge', st)] = MappingProxyType(dict(
            disposition='clean', shortens_prefix=False, step_offset=None, fatal=False, dev_only=False, terminal=True,
        ))
    for st, cap in sorted(BRIDGE_TURN_CAP_STATUSES.items()):
        raw[('bridge', st)] = MappingProxyType(dict(
            disposition='clean', shortens_prefix=False, step_offset=None, fatal=False, dev_only=False, turn_cap=cap,
        ))
    raw[('bridge', 'REQUEST_CAP')] = MappingProxyType(dict(
        disposition='clean', shortens_prefix=False, step_offset=None, fatal=False, dev_only=False,
    ))
    raw[('bridge', 'STEP_LIMIT')] = MappingProxyType(dict(
        disposition='dev_only', shortens_prefix=False, step_offset=None, fatal=False, dev_only=True,
    ))
    for st in ('INITIAL_CONTRACT_MISMATCH', 'UNRESOLVED_INITIAL_CHANCE'):
        raw[('bridge', st)] = MappingProxyType(dict(
            disposition='divergence', shortens_prefix=True, step_offset=0, initial=True, fatal=False, dev_only=False,
        ))
    for st in ('STATE_MISMATCH', 'TERMINAL_MISMATCH'):
        raw[('bridge', st)] = MappingProxyType(dict(
            disposition='divergence', shortens_prefix=True, step_offset=1, initial=False, fatal=False, dev_only=False,
        ))
    for st in ('LEGAL_ACTION_MISMATCH', 'GPU_INVALID_ACTION', 'NO_REFERENCE_REQUEST'):
        raw[('bridge', st)] = MappingProxyType(dict(
            disposition='divergence', shortens_prefix=True, step_offset=0, initial=False, fatal=False, dev_only=False,
        ))
    for st in sorted(BRIDGE_FATAL_STATUSES):
        raw[('bridge', st)] = MappingProxyType(dict(
            disposition='fatal', shortens_prefix=False, step_offset=None, fatal=True, dev_only=False,
        ))
    for st in sorted(WITNESS_CLEAN_STATUSES):
        raw[('witness', st)] = MappingProxyType(dict(
            disposition='clean', shortens_prefix=False, step_offset=None, fatal=False, dev_only=False,
            terminal=(st == 'TERMINAL'),
        ))
    raw[('witness', 'STEP_LIMIT')] = MappingProxyType(dict(
        disposition='dev_only', shortens_prefix=False, step_offset=None, fatal=False, dev_only=True,
    ))
    for st in sorted(WITNESS_FATAL_STATUSES):
        raw[('witness', st)] = MappingProxyType(dict(
            disposition='fatal', shortens_prefix=False, step_offset=None, fatal=True, dev_only=False,
        ))
    return MappingProxyType(raw)


ELIGIBILITY_TABLE = _build_eligibility_table()


class UnknownUnitStatusError(ValueError):
    """Raised when a unit ending status is outside the closed eligibility table."""

    code = 'UNKNOWN_UNIT_STATUS'

    def __init__(self, domain: str, status: Any):
        super().__init__(f'UNKNOWN_UNIT_STATUS: status {status!r} not in closed {domain} eligibility table')
        self.domain = domain
        self.status = status


class EligibilityResult(NamedTuple):
    domain: str
    status: str
    disposition: str           # 'clean' | 'divergence' | 'fatal' | 'dev_only'
    first_ineligible: int      # first step index excluded as PD (== request_steps when prefix is not shortened)
    mismatch_step: int | None  # recorded unit.mismatch_step (None unless a valid divergence cut)
    mismatch_phase: str | None # recorded unit.mismatch_phase (None unless a valid divergence cut)
    fatal: bool
    dev_only: bool
    early_script_end: bool


def unit_domain(unit_kind: str) -> str | None:
    if unit_kind in BRIDGE_UNIT_KINDS:
        return 'bridge'
    if unit_kind in WITNESS_UNIT_KINDS:
        return 'witness'
    return None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def resolve_unit_eligibility(
    domain: str,
    status: Any,
    request_steps: int | None,
    *,
    mismatch_step: int | None = None,
    mismatch_phase: str | None = None,
    played_steps: int | None = None,
    last_step: dict[str, Any] | None = None,
    script_len: int | None = None,
    ended: bool | None = None,
) -> EligibilityResult:
    """Resolve unit ending eligibility strictly from `ELIGIBILITY_TABLE`.

    - Unknown domain/status raises `UnknownUnitStatusError` (code `UNKNOWN_UNIT_STATUS`).
    - Fatal statuses (`SHOWDOWN_ERROR`, `UNRESOLVED`, `HARNESS_ERROR`, `UNRESOLVED_CHANCE_ROLE`,
      `INITIAL_RANDOM`, `SCRIPT_INVALID_FOR_ENGINE`) NEVER shorten the scored prefix (`first_ineligible = steps`,
      `mismatch_step = None`, `mismatch_phase = None`, `fatal = True`).
    - Early witness script end (`SCRIPT_END` with `steps < script_len` and not `ended`) NEVER shortens the scored
      prefix and sets `early_script_end = True`.
    - Bridge `LEGAL_ACTION_MISMATCH` distinguishes pre-action (`m`) from turn-cap successor (`m + 1`).
    - Bridge `NO_REFERENCE_REQUEST` without `mismatch_step` preserves the played prefix (`played_steps` or `steps - 1`).
    """
    if domain not in ('bridge', 'witness') or not isinstance(status, str) or (domain, status) not in ELIGIBILITY_TABLE:
        raise UnknownUnitStatusError(str(domain), status)
    rule = ELIGIBILITY_TABLE[(domain, status)]
    steps = 0 if request_steps is None else max(0, int(request_steps))

    if rule['fatal']:
        # Fatal statuses must NEVER shorten the scored prefix.
        return EligibilityResult(domain, status, 'fatal', steps, None, None, True, False, False)

    if rule['disposition'] in ('clean', 'dev_only'):
        early = (
            domain == 'witness'
            and status == 'SCRIPT_END'
            and script_len is not None
            and steps < int(script_len)
            and not bool(ended)
        )
        return EligibilityResult(domain, status, rule['disposition'], steps, None, None, False, rule['dev_only'], early)

    # Bridge divergence statuses (the only statuses permitted to cut the scored prefix).
    if rule.get('initial'):
        return EligibilityResult(domain, status, 'divergence', 0, 0, status, False, False, False)

    m = mismatch_step if _is_int(mismatch_step) else None
    if status in ('STATE_MISMATCH', 'TERMINAL_MISMATCH'):
        cut = 0 if m is None else min(steps, m + 1)
        return EligibilityResult(domain, status, 'divergence', cut, cut, status, False, False, False)

    if status == 'LEGAL_ACTION_MISMATCH':
        if m is None:
            cut = min(steps, played_steps) if _is_int(played_steps) else max(0, steps - 1)
            return EligibilityResult(domain, status, 'divergence', cut, cut, status, False, False, False)
        # Successor check at turn cap (fidelity.py:471-478): step `m` WAS cleanly played and observed, so 0..m are eligible.
        is_successor = (
            mismatch_phase in ('successor', 'post_action')
            or (isinstance(last_step, dict) and last_step.get('index') == m)
            or (_is_int(played_steps) and int(played_steps) > m)
        )
        cut = min(steps, m + 1 if is_successor else m)
        return EligibilityResult(domain, status, 'divergence', cut, cut, status, False, False, False)

    if status == 'NO_REFERENCE_REQUEST':
        if m is not None:
            cut = min(steps, m)
        elif _is_int(played_steps):
            cut = min(steps, int(played_steps))
        else:
            cut = max(0, steps - 1)
        return EligibilityResult(domain, status, 'divergence', cut, cut, status, False, False, False)

    # GPU_INVALID_ACTION
    cut = 0 if m is None else min(steps, m)
    return EligibilityResult(domain, status, 'divergence', cut, cut, status, False, False, False)


# ---------------------------------------------------------------------------------------------------------------
# 3. Submitted simulator action <-> D `map_actions` verification (RR §5 & first pass item 5).

SUBMITTED_ACTION_RE = re.compile(r'^(move [1-4]|switch [1-6]|pass|default|team [1-6]+)$')
LOCK_MOVES = frozenset({'struggle', 'recharge'})


def _toid(text: Any) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(text or '').lower())


def canonical_move_id(move_id: Any) -> str:
    """Canonical base move id matching `a2_wire.canonical_move` (stdlib only)."""
    mid = _toid(move_id)
    if mid.startswith('hiddenpower'):
        return 'hiddenpower'
    for base in ('return', 'frustration'):
        if mid.startswith(base) and mid[len(base):].isdigit():
            return base
    return mid


def _mon_physical_index(mon: dict[str, Any], physical_species: list[str] | tuple[str, ...] | None) -> int | None:
    if not isinstance(mon, dict):
        return None
    pz = mon.get('pzIndex')
    if _is_int(pz) and 0 <= pz < 6:
        return int(pz)
    if not physical_species:
        return None
    set_species = (mon.get('set') or {}).get('species') if isinstance(mon.get('set'), dict) else None
    raw = set_species or re.sub(r'^\[Species:|\]$', '', str(mon.get('species') or mon.get('baseSpecies') or ''))
    target = _toid(raw)
    if not target:
        return None
    norm_phys = [_toid(x) for x in physical_species]
    try:
        return norm_phys.index(target)
    except ValueError:
        return None


def _active_mon_and_pz(
    battle: dict[str, Any],
    seat: int,
    physical_species: list[str] | tuple[str, ...] | None,
) -> tuple[dict[str, Any] | None, int | None]:
    sides = battle.get('sides') if isinstance(battle, dict) else None
    if not isinstance(sides, list) or len(sides) != 2:
        return None, None
    party = (sides[seat] or {}).get('pokemon')
    if not isinstance(party, list) or not party:
        return None, None
    active = next((m for m in party if isinstance(m, dict) and m.get('isActive')), party[0])
    return active, _mon_physical_index(active, physical_species)


def _active_move_slots(active_mon: dict[str, Any] | None) -> list[str]:
    if not isinstance(active_mon, dict):
        return []
    slots = active_mon.get('moveSlots') or []
    return [canonical_move_id(ms.get('id') or ms.get('move')) for ms in slots if isinstance(ms, dict)]


def _request_slot(move_id: str, own_moves: list[str]) -> int:
    if move_id in own_moves:
        return own_moves.index(move_id)
    if move_id in LOCK_MOVES:
        return 0
    return -1


def translate_submitted_action(
    submitted_action: str,
    battle: dict[str, Any] | None,
    request: dict[str, Any] | None,
    seat: int,
    physical_species: list[str] | tuple[str, ...] | None,
) -> tuple[str | None, int | None, Any, str | None]:
    """Translate a literal submitted simulator choice ('move K' | 'switch K') into its engine action (0..8)
    using ONLY the bound simulator boundary (`battle`, `request`, `physical_species`).

    Returns `(kind, engine_action, target_pz_or_move_id, error_or_None)`.
    """
    if not isinstance(submitted_action, str) or not SUBMITTED_ACTION_RE.match(submitted_action):
        return None, None, None, f'malformed submitted_action {submitted_action!r}'
    if not isinstance(battle, dict):
        return None, None, None, 'missing battle'
    sides = battle.get('sides')
    if not isinstance(sides, list) or len(sides) != 2:
        return None, None, None, 'missing battle sides'
    party = (sides[seat] or {}).get('pokemon')
    if not isinstance(party, list) or not party:
        return None, None, None, None   # synthetic fixture without serialized party

    active_mon, active_pz = _active_mon_and_pz(battle, seat, physical_species)
    if active_pz is None:
        return None, None, None, 'cannot determine active physical index'

    parts = submitted_action.split()
    kind = parts[0]
    if kind == 'move':
        slot_idx = int(parts[1]) - 1
        req_moves = (((request or {}).get('active') or [{}])[0] or {}).get('moves') or []
        if not (0 <= slot_idx < len(req_moves)):
            return 'move', None, None, f'submitted {submitted_action!r} out of range for {len(req_moves)} request moves'
        move_entry = req_moves[slot_idx]
        move_id = canonical_move_id(move_entry.get('id') or move_entry.get('move'))
        own_moves = _active_move_slots(active_mon)
        eng_slot = _request_slot(move_id, own_moves)
        if eng_slot < 0:
            return 'move', None, move_id, f'submitted move {move_id!r} absent from active moveSlots {own_moves}'
        return 'move', eng_slot, move_id, None

    if kind == 'switch':
        live_idx = int(parts[1]) - 1
        if not (0 <= live_idx < len(party)):
            return 'switch', None, None, f'submitted {submitted_action!r} out of range for party of {len(party)}'
        target_pz = _mon_physical_index(party[live_idx], physical_species)
        if target_pz is None:
            return 'switch', None, None, f'cannot map party[{live_idx}] to physical index'
        if target_pz == active_pz:
            return 'switch', None, target_pz, f'submitted {submitted_action!r} targets already-active physical {active_pz}'
        eng_action = 4 + target_pz - (1 if target_pz > active_pz else 0)
        return 'switch', eng_action, target_pz, None

    return kind, None, None, f'unexpected submitted action kind {submitted_action!r} on PR boundary'


def expected_mapped_engine_action(
    d_view: dict[str, Any] | None,
    action: int,
    active_pz: int,
    *,
    request: dict[str, Any] | None = None,
    own_moves: list[str] | None = None,
) -> tuple[int | None, int | None]:
    """Offline equivalent of `engine_device_observation.map_actions`:
    returns `(mapped_engine_action, switch_target_pz_or_None)`."""
    if not _is_int(action) or not (0 <= action < 9):
        return None, None
    if action < 4:
        # Charged / locked single-move request: map_actions uses move_targets[0] = charge_slot.
        req_moves = (((request or {}).get('active') or [{}])[0] or {}).get('moves') or []
        if action == 0 and len(req_moves) == 1 and own_moves:
            move_id = canonical_move_id(req_moves[0].get('id') or req_moves[0].get('move'))
            slot = _request_slot(move_id, own_moves)
            if slot >= 0:
                return slot, None
        return action, None
    if d_view is None or 'switch_targets' not in d_view:
        return None, None
    targets = d_view['switch_targets']
    lane = action - 4
    if lane >= len(targets):
        return None, None
    target_pz = int(targets[lane])
    if not (0 <= target_pz < 6) or target_pz == active_pz:
        return None, target_pz
    return 4 + target_pz - (1 if target_pz > active_pz else 0), target_pz


def check_submitted_action_against_map(
    row: dict[str, Any],
    boundary: dict[str, Any] | None,
    d_view: dict[str, Any] | None,
    findings,
    *,
    require_submitted: bool = False,
) -> None:
    """Verify `row['submitted_action']` on a decided PR boundary against D's `map_actions` and `frames.engine_action`.

    Emits:
      - `STAGE1_SUBMITTED_ACTION_MISSING`: PR row missing `submitted_action` when required;
      - `STAGE1_SUBMITTED_ACTION_INVALID`: malformed `submitted_action`;
      - `SUBMITTED_ACTION_MAP_MISMATCH`: submitted choice disagrees with `map_actions` / `frames.engine_action`.
    """
    where = f"{row['unit']}/{row['step']}/{row['seat']}"
    kind = row['boundary_kind']
    sub = row.get('submitted_action')
    if kind != 'PR':
        return
    if sub is None:
        if require_submitted:
            findings.fail('STAGE1_SUBMITTED_ACTION_MISSING', where,
                          'PR row requires non-null submitted_action actually sent to the simulator')
        return
    if not isinstance(sub, str) or not SUBMITTED_ACTION_RE.match(sub):
        findings.fail('STAGE1_SUBMITTED_ACTION_INVALID', where, f'malformed submitted_action={sub!r}')
        return

    frames = row.get('frames')
    if frames is None or boundary is None:
        return
    battle = boundary.get('battle')
    reqs = boundary.get('requests') or (None, None)
    seat = int(row['seat'])
    req = reqs[seat] if len(reqs) == 2 else None
    phys_all = boundary.get('physical_species') or (None, None)
    phys = phys_all[seat] if isinstance(phys_all, (list, tuple)) and len(phys_all) == 2 else None

    active_mon, active_pz = _active_mon_and_pz(battle, seat, phys)
    if active_pz is None:
        # Synthetic unit-test fixtures with empty battle.sides[seat].pokemon have no party to map.
        return

    action = frames['action']
    eng_action = frames['engine_action']
    own_moves = _active_move_slots(active_mon)
    mapped_eng, d_target_pz = expected_mapped_engine_action(
        d_view, action, active_pz, request=req, own_moves=own_moves,
    )
    if mapped_eng is not None and mapped_eng != eng_action:
        findings.fail('SUBMITTED_ACTION_MAP_MISMATCH', where,
                      f'map_actions(action={action}, active_pz={active_pz})={mapped_eng} != frames.engine_action={eng_action}')
        return

    sub_kind, sub_eng, sub_target, err = translate_submitted_action(sub, battle, req, seat, phys)
    if err is not None:
        findings.fail('SUBMITTED_ACTION_MAP_MISMATCH', where, err)
        return
    if sub_eng is None:
        return

    expected_eng = mapped_eng if mapped_eng is not None else eng_action
    if sub_kind == 'move':
        if action >= 4 or sub_eng != expected_eng or sub_eng != eng_action:
            findings.fail(
                'SUBMITTED_ACTION_MAP_MISMATCH',
                where,
                f'submitted {sub!r} maps to move slot {sub_eng} ({sub_target}), '
                f'but D map_actions(action={action})={expected_eng} (frames.engine_action={eng_action})',
            )
    elif sub_kind == 'switch':
        if (action < 4 or sub_eng != expected_eng or sub_eng != eng_action
                or (d_target_pz is not None and d_target_pz != sub_target)):
            findings.fail(
                'SUBMITTED_ACTION_MAP_MISMATCH',
                where,
                f'submitted {sub!r} targets physical {sub_target} (engine_action={sub_eng}), '
                f'but D map_actions(action={action}, switch_target={d_target_pz})={expected_eng} '
                f'(frames.engine_action={eng_action})',
            )


# ---------------------------------------------------------------------------------------------------------------
# 4. Sealed runtime & process identity record (`runtime_identity.json`) and warm-cache assertion.

RUNTIME_IDENTITY_SCHEMA = 'pokezero.a2.runtime.v1'
RUNTIME_IDENTITY_FILE = 'runtime_identity.json'
ARCH_NAMES = MappingProxyType({'x86_64': 'x86-64', 'amd64': 'x86-64', 'aarch64': 'arm64', 'arm64': 'arm64'})
LIBRARY_THREAD_ENV_KEYS = (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'BLIS_NUM_THREADS',
    'RAYON_NUM_THREADS',
)
XLA_THREAD_CAP_RE = re.compile(
    r'(--xla_cpu_multi_thread_eigen|intra_op_parallelism_threads|inter_op_parallelism_threads)',
    re.IGNORECASE,
)
SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
COMMIT_RE = re.compile(r'^[0-9a-f]{40}$')

RUNTIME_FINDING_CODES = (
    'RUNTIME_IDENTITY_MISSING',
    'RUNTIME_IDENTITY_UNREADABLE',
    'RUNTIME_SCHEMA_INVALID',
    'RUNTIME_FIELD_MISSING',
    'RUNTIME_FIELD_INVALID',
    'RUNTIME_DIGEST_MISMATCH',
    'RUNTIME_EXEC_ID_MISMATCH',
    'RUNTIME_ROUTE_MISMATCH',
    'RUNTIME_XLA_THREAD_CAP_FORBIDDEN',
    'RUNTIME_WARM_CACHE_COLD',
    'RUNTIME_WARM_CACHE_UNVERIFIED',
    'RUNTIME_PRECISION_INVALID',
    'RUNTIME_LOWERING_MISSING',
    'RUNTIME_NODE_MISMATCH',
    'RUNTIME_SIMULATOR_MISMATCH',
    'RUNTIME_FREEZE_MISMATCH',
)


class RuntimeIdentityError(ValueError):
    """Fail-closed runtime identity or warm-cache error with a fixed machine-readable code."""

    def __init__(self, code: str, path: str, detail: str = ''):
        super().__init__(f'{code} at {path}: {detail}' if detail else f'{code} at {path}')
        self.code = code
        self.path = path
        self.detail = str(detail)


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')


def _sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode('utf-8'))


def _sha256_file_safe(path: str | Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def normalized_arch() -> str:
    raw = platform.machine()
    return ARCH_NAMES.get(raw, raw)


def apply_thread_caps(max_threads: int, *, affinity_cpus: list[int] | tuple[int, ...] | None = None) -> dict[str, Any]:
    """Apply thread caps strictly via library environment variables and CPU affinity — NEVER `XLA_FLAGS`."""
    if not _is_int(max_threads) or max_threads <= 0:
        raise RuntimeIdentityError('RUNTIME_FIELD_INVALID', 'thread_caps.max_threads',
                                   f'positive integer required, got {max_threads!r}')
    val = str(max_threads)
    for key in LIBRARY_THREAD_ENV_KEYS:
        os.environ[key] = val
    applied_affinity = None
    if affinity_cpus is not None and hasattr(os, 'sched_setaffinity'):
        cpus = {int(c) for c in affinity_cpus}
        os.sched_setaffinity(0, cpus)
        applied_affinity = len(os.sched_getaffinity(0))
    return collect_thread_caps(compile_threads=max_threads)


def collect_xla_flags(env: dict[str, str] | os._Environ | None = None, *, modified_by_runner: bool = False) -> dict[str, Any]:
    """Record XLA_FLAGS verbatim and hashed, checking that no thread cap is smuggled through XLA_FLAGS."""
    e = os.environ if env is None else env
    raw = str(e.get('XLA_FLAGS', ''))
    return {
        'raw': raw,
        'sha256': _sha256_text(raw),
        'modified_by_runner': bool(modified_by_runner),
        'contains_thread_cap': bool(XLA_THREAD_CAP_RE.search(raw)),
    }


def collect_thread_caps(compile_threads: int = 4, env: dict[str, str] | os._Environ | None = None) -> dict[str, Any]:
    """Record library thread caps and process CPU affinity (never XLA_FLAGS)."""
    e = os.environ if env is None else env
    affinity_count = None
    if hasattr(os, 'sched_getaffinity'):
        try:
            affinity_count = len(os.sched_getaffinity(0))
        except OSError:
            affinity_count = None
    return {
        'method': 'library_env_and_affinity',
        'compile_threads': int(compile_threads),
        'env': {k: e.get(k) for k in LIBRARY_THREAD_ENV_KEYS},
        'affinity_count': affinity_count,
        'cpu_count': int(os.cpu_count() or 0),
    }


def collect_interpreter_info() -> dict[str, Any]:
    real_exe = os.path.realpath(sys.executable)
    return {
        'version': sys.version.split()[0],
        'implementation': sys.implementation.name,
        'executable_name': os.path.basename(real_exe),
        'executable_sha256': _sha256_file_safe(real_exe),
        'arch': normalized_arch(),
        'platform': platform.platform(),
    }


def collect_jax_info(*, lowering_id: str | None = None) -> dict[str, Any]:
    """Collect live JAX/jaxlib/device/precision identities from the running process."""
    import jax
    import jaxlib

    devices = jax.devices()
    device_kind = str(getattr(devices[0], 'device_kind', jax.default_backend())) if devices else str(jax.default_backend())
    return {
        'version': str(jax.__version__),
        'jaxlib_version': str(jaxlib.__version__),
        'backend': str(jax.default_backend()),
        'device_kind': device_kind,
        'device_count': len(devices),
        'enable_x64': bool(jax.config.jax_enable_x64),
        'default_matmul_precision': str(jax.config.jax_default_matmul_precision),
        'lowering_id': lowering_id,
    }


def verify_designated_node_child(
    pid: int | None,
    node_identity: dict[str, Any],
    roots: tuple[str | None, ...] | list[str | None],
    *,
    role: str = 'simulator',
    event: str = 'launch',
    unit: str | None = None,
) -> dict[str, Any]:
    """Verify a specific designated live Node child process at launch or reset (RR §5).

    Inspects `/proc/<pid>/exe`, `/proc/<pid>/cmdline`, and `/proc/<pid>/environ` on Linux.
    Refuses with `RuntimeIdentityError('RUNTIME_NODE_MISMATCH', ...)` if the PID is missing, dead, not the
    registered Node binary (by sha256 and resolved path), or points outside the run's allowed roots.
    """
    if not _is_int(pid) or int(pid) <= 0:
        raise RuntimeIdentityError('RUNTIME_NODE_MISMATCH', f'node.{role}.{event}',
                                   f'invalid designated simulator child pid {pid!r}')
    pid_int = int(pid)
    allowed = {str(Path(r).resolve()) for r in roots if r}
    proc_dir = Path('/proc') / str(pid_int)
    if not Path('/proc').is_dir():
        return {
            'event': event, 'role': role, 'unit': unit, 'pid': pid_int,
            'sha256': node_identity.get('sha256'), 'root_ok': True, 'proc_verified': False,
        }
    if not proc_dir.is_dir():
        raise RuntimeIdentityError('RUNTIME_NODE_MISMATCH', f'node.pid.{pid_int}',
                                   f'designated {role} child pid {pid_int} is not live at {event}')
    try:
        exe = os.readlink(proc_dir / 'exe')
        argv = [x.decode(errors='replace') for x in (proc_dir / 'cmdline').read_bytes().split(b'\0') if x]
        env_raw = (proc_dir / 'environ').read_bytes().split(b'\0')
        environ = dict(x.decode(errors='replace').split('=', 1) for x in env_raw if b'=' in x)
    except OSError as exc:
        raise RuntimeIdentityError('RUNTIME_NODE_MISMATCH', f'node.pid.{pid_int}', str(exc)) from exc

    sha = _sha256_file_safe(exe)
    want_sha = node_identity.get('sha256')
    want_path = node_identity.get('path')
    problems: list[str] = []
    if want_sha and sha != want_sha:
        problems.append(f'exe sha256 {sha} != registered {want_sha}')
    if want_path and str(Path(exe).resolve()) != str(Path(want_path).resolve()):
        problems.append(f'exe path {exe} != registered {want_path}')
    env_roots = {k: environ[k] for k in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT') if k in environ}
    arg_roots = [a for a in argv[1:] if Path(a).is_dir()]
    for value in [*arg_roots, *env_roots.values()]:
        if allowed and str(Path(value).resolve()) not in allowed:
            problems.append(f'root {value} outside allowed roots')
    if problems:
        raise RuntimeIdentityError('RUNTIME_NODE_MISMATCH', f'node.pid.{pid_int}', '; '.join(problems))
    return {
        'event': event, 'role': role, 'unit': unit, 'pid': pid_int,
        'sha256': sha, 'root_ok': True, 'proc_verified': True,
    }


def _configured_cache_dir(env: dict[str, str] | os._Environ | None = None) -> str | None:
    e = os.environ if env is None else env
    val = e.get('JAX_COMPILATION_CACHE_DIR')
    if val:
        return val
    try:
        import jax
        cfg = getattr(jax.config, 'jax_compilation_cache_dir', None)
        return str(cfg) if cfg else None
    except Exception:
        return None


def warm_cache_record(
    *,
    execution: str,
    cache_events: dict[str, Any] | None = None,
    cache_dir: str | None = None,
    claimed_warm: bool | None = None,
) -> dict[str, Any]:
    """Build the sealed warm-cache block from persistent compilation-cache events."""
    required = execution == 'compiled'
    claimed = required if claimed_warm is None else bool(claimed_warm)
    cdir = cache_dir if cache_dir is not None else _configured_cache_dir()
    configured = bool(cdir)
    events = cache_events or {}
    hits = int(events.get('hits') or 0)
    misses = int(events.get('misses') or 0)
    keys = [list(x) for x in (events.get('keys') or ())[:40]]
    if required or claimed:
        probe_passed = configured and hits > 0 and misses == 0
    else:
        probe_passed = True
    return {
        'required': required,
        'claimed_warm': claimed,
        'cache_dir_configured': configured,
        'hits': hits,
        'misses': misses,
        'probe_passed': probe_passed,
        'keys_sample': keys,
    }


def assert_warm_cache(warm_cache: dict[str, Any], *, execution: str = 'compiled') -> None:
    """Assert a compiled / claimed-warm run actually hit a warm persistent compilation cache.

    Raises `RuntimeIdentityError('RUNTIME_WARM_CACHE_COLD', ...)` if cold (misses > 0, hits == 0, or no cache dir).
    """
    if not isinstance(warm_cache, dict):
        raise RuntimeIdentityError('RUNTIME_FIELD_MISSING', 'warm_cache', 'warm_cache record required')
    claimed = bool(warm_cache.get('claimed_warm'))
    required = execution == 'compiled' or bool(warm_cache.get('required'))
    if not (claimed or required):
        return
    configured = bool(warm_cache.get('cache_dir_configured'))
    hits = warm_cache.get('hits')
    misses = warm_cache.get('misses')
    if not _is_int(hits) or not _is_int(misses) or hits < 0 or misses < 0:
        raise RuntimeIdentityError('RUNTIME_FIELD_INVALID', 'warm_cache', f'invalid hits={hits!r}, misses={misses!r}')
    if not configured or hits <= 0 or misses > 0:
        raise RuntimeIdentityError(
            'RUNTIME_WARM_CACHE_COLD',
            'warm_cache',
            f'cold cache claimed warm (configured={configured}, hits={hits}, misses={misses})',
        )


def compute_runtime_sha256(record: dict[str, Any]) -> str:
    """Canonical sha256 over the runtime record excluding `runtime_sha256`."""
    body = {k: v for k, v in record.items() if k != 'runtime_sha256'}
    return _sha256_bytes(_canonical_bytes(body))


def bind_runtime_exec_id(base_exec_id: str, runtime_record_or_sha: dict[str, Any] | str) -> str:
    """Deterministically bind a sealed runtime record digest into an execution identity."""
    rsha = (
        runtime_record_or_sha
        if isinstance(runtime_record_or_sha, str)
        else str(runtime_record_or_sha.get('runtime_sha256') or compute_runtime_sha256(runtime_record_or_sha))
    )
    if not SHA256_RE.fullmatch(rsha):
        raise RuntimeIdentityError('RUNTIME_FIELD_INVALID', 'runtime_sha256', f'64-hex sha256 required, got {rsha!r}')
    return _sha256_bytes(_canonical_bytes({'base_exec_id': str(base_exec_id), 'runtime_sha256': rsha}))


def build_runtime_record(
    *,
    exec_id: str,
    route: str,
    execution: str,
    node_identity: dict[str, Any],
    simulator: dict[str, Any],
    process_info: dict[str, Any] | None = None,
    interpreter: dict[str, Any] | None = None,
    jax_info: dict[str, Any] | None = None,
    xla_flags: dict[str, Any] | None = None,
    thread_caps: dict[str, Any] | None = None,
    warm_cache: dict[str, Any] | None = None,
    code_identity: dict[str, Any] | None = None,
    verified_children: list[dict[str, Any]] | None = None,
    lowering_id: str | None = None,
    compile_threads: int = 4,
) -> dict[str, Any]:
    """Assemble the complete sealed `runtime_identity.json` record with self-binding `runtime_sha256`."""
    interp = interpreter if interpreter is not None else collect_interpreter_info()
    jinfo = jax_info if jax_info is not None else collect_jax_info(lowering_id=lowering_id)
    xflags = xla_flags if xla_flags is not None else collect_xla_flags()
    tcaps = thread_caps if thread_caps is not None else collect_thread_caps(compile_threads=compile_threads)
    wcache = warm_cache if warm_cache is not None else warm_cache_record(execution=execution)

    pinfo = process_info or {}
    proc_block = {
        'pid': int(pinfo.get('pid', os.getpid())),
        'started_utc': str(pinfo.get('started_utc') or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
        'isolated': bool(pinfo.get('isolated', False)),
        'worker_kind': str(pinfo.get('kind') or pinfo.get('worker_kind') or 'none'),
        'registries_at_start': dict(pinfo.get('registries_at_start') or {}),
    }

    node_block = {
        'version': str(node_identity['version']),
        'sha256': str(node_identity['sha256']),
        'arch': str(node_identity.get('arch') or interp['arch']),
        'verified_children': list(verified_children or ()),
    }

    sim_root = str(simulator.get('root') or simulator.get('path') or '')
    sim_block = {
        'root': sim_root,
        'root_sha256': _sha256_text(sim_root) if sim_root else None,
        'head': simulator.get('head'),
        'compiled_tree_sha256': simulator.get('compiled_tree_sha256'),
    }

    if code_identity is None:
        raw_id = identity()
        code_block = {
            'modules_sha256': raw_id['modules_sha256'],
            'module_count': int(raw_id['module_count']),
            'callables_sha256': raw_id['callables_sha256'],
            'callable_errors': sorted(k for k, v in raw_id['callables'].items() if 'error' in v),
        }
    else:
        code_block = {
            'modules_sha256': code_identity['modules_sha256'],
            'module_count': int(code_identity['module_count']),
            'callables_sha256': code_identity['callables_sha256'],
            'callable_errors': list(code_identity.get('callable_errors') or ()),
        }

    record = {
        'schema': RUNTIME_IDENTITY_SCHEMA,
        'exec_id': str(exec_id),
        'route': str(route),
        'execution': str(execution),
        'interpreter': interp,
        'process': proc_block,
        'jax': jinfo,
        'xla_flags': xflags,
        'thread_caps': tcaps,
        'node': node_block,
        'simulator': sim_block,
        'warm_cache': wcache,
        'code_identity': code_block,
    }
    record['runtime_sha256'] = compute_runtime_sha256(record)
    return record


def write_runtime_record(out_dir: str | Path, record: dict[str, Any]) -> dict[str, Any]:
    """Write `runtime_identity.json` canonically and return its summary reference for `run.json`."""
    path = Path(out_dir) / RUNTIME_IDENTITY_FILE
    text = json.dumps(record, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + '\n'
    blob = text.encode('utf-8')
    path.write_bytes(blob)
    return {
        'file': RUNTIME_IDENTITY_FILE,
        'sha256': _sha256_bytes(blob),
        'runtime_sha256': record['runtime_sha256'],
        'exec_id': record['exec_id'],
        'route': record['route'],
        'execution': record['execution'],
        'warm_cache': {
            'required': record['warm_cache']['required'],
            'claimed_warm': record['warm_cache']['claimed_warm'],
            'hits': record['warm_cache']['hits'],
            'misses': record['warm_cache']['misses'],
            'probe_passed': record['warm_cache']['probe_passed'],
        },
    }


def runtime_record_from_legacy_run_doc(
    run_doc: dict[str, Any],
    *,
    exec_id: str | None = None,
    route: str | None = None,
    execution: str | None = None,
    jax_info: dict[str, Any] | None = None,
    warm_cache: dict[str, Any] | None = None,
    xla_flags: dict[str, Any] | None = None,
    thread_caps: dict[str, Any] | None = None,
    code_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive a valid sealed `runtime_identity.json` from a legacy `run.json` (for mutation fixtures)."""
    d_exec = str(run_doc.get('d_execution') or 'eager_cpu')
    eff_exec = execution or ('compiled' if d_exec.startswith('compiled') else 'eager')
    backend = 'gpu' if 'gpu' in d_exec else 'cpu'
    prec = run_doc.get('precision') or {'jax_enable_x64': False, 'jax_default_matmul_precision': 'highest'}
    jinfo = jax_info or {
        'version': '0.4.35',
        'jaxlib_version': '0.4.35',
        'backend': backend,
        'device_kind': backend,
        'device_count': 1,
        'enable_x64': bool(prec.get('jax_enable_x64', False)),
        'default_matmul_precision': str(prec.get('jax_default_matmul_precision', 'highest')),
        'lowering_id': run_doc.get('lowering_id'),
    }
    pident = run_doc.get('process_identity') or {}
    piso = run_doc.get('process_isolation') or {}
    proc_info = {
        'pid': int(pident.get('pid') or 1),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(float(pident.get('started_unix') or 0))),
        'isolated': bool(piso.get('isolated', True)),
        'kind': str(pident.get('kind') or 'declared'),
        'registries_at_start': dict(pident.get('registries_at_start') or {}),
    }
    interp = {
        'version': sys.version.split()[0],
        'implementation': sys.implementation.name,
        'executable_name': os.path.basename(str(pident.get('python') or sys.executable)),
        'executable_sha256': _sha256_text(str(pident.get('python') or sys.executable)),
        'arch': str(run_doc.get('arch') or normalized_arch()),
        'platform': str(pident.get('platform') or platform.platform()),
    }
    dex = run_doc.get('dex_root_configured') or {}
    node_id = {
        'version': str(run_doc.get('node_version') or 'v22.22.2'),
        'sha256': str(run_doc.get('node_sha256') or ('0' * 64)),
        'arch': str(run_doc.get('arch') or normalized_arch()),
    }
    nchildren = []
    for ch in ((run_doc.get('node_children') or {}).get('children') or ()):
        if isinstance(ch, dict):
            nchildren.append({
                'event': 'launch', 'role': 'simulator', 'unit': None,
                'pid': int(ch.get('pid') or 1), 'sha256': ch.get('sha256'),
                'root_ok': not ch.get('problems'), 'proc_verified': True,
            })
    pr = run_doc.get('p_runtime') or {}
    cid = code_identity or {
        'modules_sha256': str(pr.get('modules_sha256') or ('1' * 64)),
        'module_count': int(pr.get('module_count') or 1),
        'callables_sha256': str(pr.get('callables_sha256') or ('2' * 64)),
        'callable_errors': list(pr.get('callable_errors') or ()),
    }
    return build_runtime_record(
        exec_id=exec_id if exec_id is not None else str(run_doc.get('exec_id') or 'development'),
        route=route if route is not None else str(run_doc.get('route') or 'declared'),
        execution=eff_exec,
        node_identity=node_id,
        simulator={
            'root': str(dex.get('path') or run_doc.get('mechanics_root') or ''),
            'head': dex.get('head'),
            'compiled_tree_sha256': dex.get('compiled_tree_sha256'),
        },
        process_info=proc_info,
        interpreter=interp,
        jax_info=jinfo,
        xla_flags=xla_flags or collect_xla_flags({}),
        thread_caps=thread_caps or collect_thread_caps(4, {}),
        warm_cache=warm_cache or warm_cache_record(execution=eff_exec, cache_dir=''),
        code_identity=cid,
        verified_children=nchildren,
    )


# ---------------------------------------------------------------------------------------------------------------
# 5. Fail-closed runtime identity verification (evaluator & counted entry).

_REQUIRED_TOP_FIELDS = (
    'schema', 'exec_id', 'route', 'execution', 'interpreter', 'process', 'jax',
    'xla_flags', 'thread_caps', 'node', 'simulator', 'warm_cache', 'code_identity', 'runtime_sha256',
)
_REQUIRED_SUBFIELDS = MappingProxyType({
    'interpreter': ('version', 'implementation', 'executable_name', 'executable_sha256', 'arch', 'platform'),
    'process': ('pid', 'started_utc', 'isolated', 'worker_kind', 'registries_at_start'),
    'jax': ('version', 'jaxlib_version', 'backend', 'device_kind', 'device_count',
            'enable_x64', 'default_matmul_precision', 'lowering_id'),
    'xla_flags': ('raw', 'sha256', 'modified_by_runner', 'contains_thread_cap'),
    'thread_caps': ('method', 'compile_threads', 'env', 'affinity_count', 'cpu_count'),
    'node': ('version', 'sha256', 'arch', 'verified_children'),
    'simulator': ('root', 'root_sha256', 'head', 'compiled_tree_sha256'),
    'warm_cache': ('required', 'claimed_warm', 'cache_dir_configured', 'hits', 'misses', 'probe_passed', 'keys_sample'),
    'code_identity': ('modules_sha256', 'module_count', 'callables_sha256', 'callable_errors'),
})
# Fields that may legitimately be None (all other required fields MUST be non-None).
_OPTIONAL_NONE_SUBFIELDS = MappingProxyType({
    'jax': frozenset({'lowering_id'}),          # None allowed only on eager runs; checked below for compiled
    'thread_caps': frozenset({'affinity_count'}),
})


def _check_nonempty_str(val: Any, path: str, f) -> bool:
    if not isinstance(val, str) or not val:
        f.fail('RUNTIME_FIELD_INVALID', path, f'non-empty string required, got {val!r}')
        return False
    return True


def _check_sha256(val: Any, path: str, f) -> bool:
    if not isinstance(val, str) or not SHA256_RE.fullmatch(val):
        f.fail('RUNTIME_FIELD_INVALID', path, f'64-hex sha256 required, got {val!r}')
        return False
    return True


def verify_legacy_run_doc_runtime(run_doc: dict[str, Any], findings) -> None:
    """Verify core runtime fields on a legacy `run.json` that carries `d_execution` without `runtime_identity.json`."""
    for key in ('node_sha256', 'node_version', 'arch', 'dex_root_configured', 'process_identity', 'precision'):
        if key not in run_doc or run_doc[key] is None:
            findings.fail('RUNTIME_FIELD_MISSING', f'run.json.{key}', f'missing required runtime field {key}')
    if isinstance(run_doc.get('node_sha256'), str) and not SHA256_RE.fullmatch(run_doc['node_sha256']):
        findings.fail('RUNTIME_FIELD_INVALID', 'run.json.node_sha256', '64-hex sha256 required')
    dex = run_doc.get('dex_root_configured')
    if isinstance(dex, dict):
        for sub in ('path', 'head', 'compiled_tree_sha256'):
            if sub not in dex or dex[sub] is None:
                findings.fail('RUNTIME_FIELD_MISSING', f'run.json.dex_root_configured.{sub}',
                              f'missing simulator runtime field {sub}')
    prec = run_doc.get('precision')
    if isinstance(prec, dict):
        if prec.get('jax_enable_x64') is not False or prec.get('jax_default_matmul_precision') != 'highest':
            findings.fail('RUNTIME_PRECISION_INVALID', 'run.json.precision', f'precision={prec!r}')
    wc = run_doc.get('warm_cache')
    if isinstance(wc, dict):
        try:
            assert_warm_cache(wc, execution='compiled' if str(run_doc.get('d_execution', '')).startswith('compiled') else 'eager')
        except RuntimeIdentityError as exc:
            findings.fail(exc.code, f'run.json.{exc.path}', exc.detail)


def verify_runtime_identity(
    run_dir: str | Path,
    *,
    run_doc: dict[str, Any],
    seal_rec: dict[str, Any] | None = None,
    sealed_files: dict[str, Any] | None = None,
    findings,
    expected_exec_id: str | None = None,
    expected_route: str | None = None,
    route_freeze_entry: dict[str, Any] | MappingProxyType | None = None,
    require_record: bool = False,
) -> dict[str, Any] | None:
    """Strictly verify the sealed `runtime_identity.json` record and its binding into `exec_id` / `CampaignFreeze`.

    When `runtime_identity.json` is absent and `require_record` is False and `run_doc` does not reference
    `runtime_identity`, falls back to checking legacy runtime fields if `'d_execution' in run_doc` (preserving
    backward compatibility with legacy candidate runs and minimal synthetic fixtures).
    """
    run_path = Path(run_dir)
    rec_path = run_path / RUNTIME_IDENTITY_FILE
    ref = run_doc.get('runtime_identity')
    in_seal = bool(sealed_files and RUNTIME_IDENTITY_FILE in sealed_files)
    want_record = bool(
        require_record
        or rec_path.is_file()
        or ref is not None
        or in_seal
        or (route_freeze_entry is not None and route_freeze_entry.get('runtime_identity_sha256') is not None)
    )
    if not want_record:
        if 'd_execution' in run_doc:
            verify_legacy_run_doc_runtime(run_doc, findings)
        return None

    if not rec_path.is_file():
        findings.fail('RUNTIME_IDENTITY_MISSING', RUNTIME_IDENTITY_FILE,
                      'sealed runtime_identity.json is required but missing')
        return None
    if sealed_files is not None and RUNTIME_IDENTITY_FILE not in sealed_files:
        findings.fail('RUNTIME_IDENTITY_MISSING', RUNTIME_IDENTITY_FILE,
                      'runtime_identity.json is not listed in seal.json')

    try:
        blob = rec_path.read_bytes()
        doc = S.loads(blob.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        findings.fail('RUNTIME_IDENTITY_UNREADABLE', RUNTIME_IDENTITY_FILE, str(exc))
        return None
    if not isinstance(doc, dict):
        findings.fail('RUNTIME_IDENTITY_UNREADABLE', RUNTIME_IDENTITY_FILE, 'JSON object required')
        return None

    # 1. Exact top-level and nested required fields (missing or unexpected None -> RUNTIME_FIELD_MISSING).
    missing_top = [k for k in _REQUIRED_TOP_FIELDS if k not in doc or doc[k] is None]
    for key in missing_top:
        findings.fail('RUNTIME_FIELD_MISSING', f'runtime_identity.{key}', f'missing required runtime field {key}')
    extra_top = sorted(set(doc) - set(_REQUIRED_TOP_FIELDS))
    for key in extra_top:
        findings.fail('RUNTIME_FIELD_INVALID', f'runtime_identity.{key}', f'unexpected top-level field {key}')

    if doc.get('schema') != RUNTIME_IDENTITY_SCHEMA:
        findings.fail('RUNTIME_SCHEMA_INVALID', 'runtime_identity.schema',
                      f"expected {RUNTIME_IDENTITY_SCHEMA!r}, got {doc.get('schema')!r}")

    for section, subkeys in _REQUIRED_SUBFIELDS.items():
        sub = doc.get(section)
        if sub is None:
            continue   # already flagged in missing_top
        if not isinstance(sub, dict):
            findings.fail('RUNTIME_FIELD_INVALID', f'runtime_identity.{section}', 'object required')
            continue
        opt_none = _OPTIONAL_NONE_SUBFIELDS.get(section, frozenset())
        for sk in subkeys:
            if sk not in sub or (sub[sk] is None and sk not in opt_none):
                findings.fail('RUNTIME_FIELD_MISSING', f'runtime_identity.{section}.{sk}',
                              f'missing required runtime field {section}.{sk}')

    # 2. Self-binding canonical digest & run.json cross-reference.
    recorded_rsha = doc.get('runtime_sha256')
    if recorded_rsha is not None and _check_sha256(recorded_rsha, 'runtime_identity.runtime_sha256', findings):
        recomputed_rsha = compute_runtime_sha256(doc)
        if recorded_rsha != recomputed_rsha:
            findings.fail('RUNTIME_DIGEST_MISMATCH', 'runtime_identity.runtime_sha256',
                          f'recorded {recorded_rsha} != recomputed {recomputed_rsha}')
    if isinstance(ref, dict):
        file_sha = _sha256_bytes(blob)
        if ref.get('sha256') is not None and ref.get('sha256') != file_sha:
            findings.fail('RUNTIME_DIGEST_MISMATCH', 'run.json.runtime_identity.sha256',
                          f"run.json sha256 {ref.get('sha256')} != disk {file_sha}")
        if ref.get('runtime_sha256') is not None and ref.get('runtime_sha256') != recorded_rsha:
            findings.fail('RUNTIME_DIGEST_MISMATCH', 'run.json.runtime_identity.runtime_sha256',
                          f"run.json runtime_sha256 {ref.get('runtime_sha256')} != record {recorded_rsha}")

    # 3. Binding into exec_id and route.
    rec_exec = doc.get('exec_id')
    rec_route = doc.get('route')
    if rec_route is not None and rec_route not in S.ROUTES:
        findings.fail('RUNTIME_ROUTE_MISMATCH', 'runtime_identity.route', f'unknown route {rec_route!r}')
    if rec_exec is not None:
        if seal_rec is not None and rec_exec != seal_rec.get('exec_id'):
            findings.fail('RUNTIME_EXEC_ID_MISMATCH', 'runtime_identity.exec_id',
                          f"record exec_id {rec_exec!r} != seal exec_id {seal_rec.get('exec_id')!r}")
        if run_doc.get('exec_id') is not None and rec_exec != run_doc.get('exec_id'):
            findings.fail('RUNTIME_EXEC_ID_MISMATCH', 'runtime_identity.exec_id',
                          f"record exec_id {rec_exec!r} != run.json exec_id {run_doc.get('exec_id')!r}")
        if expected_exec_id is not None and rec_exec != expected_exec_id:
            findings.fail('RUNTIME_EXEC_ID_MISMATCH', 'runtime_identity.exec_id',
                          f'record exec_id {rec_exec!r} != expected {expected_exec_id!r}')
    if rec_route is not None:
        if run_doc.get('route') is not None and rec_route != run_doc.get('route'):
            findings.fail('RUNTIME_ROUTE_MISMATCH', 'runtime_identity.route',
                          f"record route {rec_route!r} != run.json route {run_doc.get('route')!r}")
        if expected_route is not None and rec_route != expected_route:
            findings.fail('RUNTIME_ROUTE_MISMATCH', 'runtime_identity.route',
                          f'record route {rec_route!r} != expected {expected_route!r}')

    # 4. Field-level semantic validation.
    execution = doc.get('execution')
    if execution not in ('eager', 'compiled'):
        findings.fail('RUNTIME_FIELD_INVALID', 'runtime_identity.execution', f'expected eager|compiled, got {execution!r}')

    interp = doc.get('interpreter')
    if isinstance(interp, dict):
        if interp.get('version') is not None:
            _check_nonempty_str(interp['version'], 'runtime_identity.interpreter.version', findings)
        if interp.get('executable_sha256') is not None:
            _check_sha256(interp['executable_sha256'], 'runtime_identity.interpreter.executable_sha256', findings)
        if interp.get('arch') is not None and interp['arch'] not in ('x86-64', 'arm64'):
            findings.fail('RUNTIME_FIELD_INVALID', 'runtime_identity.interpreter.arch', f"bad arch {interp.get('arch')!r}")

    jinfo = doc.get('jax')
    if isinstance(jinfo, dict):
        for k in ('version', 'jaxlib_version', 'backend', 'device_kind'):
            if jinfo.get(k) is not None:
                _check_nonempty_str(jinfo[k], f'runtime_identity.jax.{k}', findings)
        if jinfo.get('device_count') is not None and (not _is_int(jinfo['device_count']) or jinfo['device_count'] < 1):
            findings.fail('RUNTIME_FIELD_INVALID', 'runtime_identity.jax.device_count',
                          f"device_count must be >= 1, got {jinfo.get('device_count')!r}")
        if jinfo.get('enable_x64') is not None and jinfo['enable_x64'] is not False:
            findings.fail('RUNTIME_PRECISION_INVALID', 'runtime_identity.jax.enable_x64',
                          f"jax_enable_x64 must be False, got {jinfo.get('enable_x64')!r}")
        if jinfo.get('default_matmul_precision') is not None and jinfo['default_matmul_precision'] != 'highest':
            findings.fail('RUNTIME_PRECISION_INVALID', 'runtime_identity.jax.default_matmul_precision',
                          f"default_matmul_precision must be 'highest', got {jinfo.get('default_matmul_precision')!r}")
        if execution == 'compiled':
            lid = jinfo.get('lowering_id')
            if not isinstance(lid, str) or not SHA256_RE.fullmatch(lid):
                findings.fail('RUNTIME_LOWERING_MISSING', 'runtime_identity.jax.lowering_id',
                              f'compiled run requires 64-hex lowering_id, got {lid!r}')

    xflags = doc.get('xla_flags')
    if isinstance(xflags, dict):
        raw_xla = xflags.get('raw')
        if isinstance(raw_xla, str):
            if xflags.get('sha256') is not None and xflags['sha256'] != _sha256_text(raw_xla):
                findings.fail('RUNTIME_DIGEST_MISMATCH', 'runtime_identity.xla_flags.sha256',
                              'xla_flags.sha256 disagrees with xla_flags.raw')
            has_cap = bool(XLA_THREAD_CAP_RE.search(raw_xla))
            if has_cap or xflags.get('contains_thread_cap') is True or xflags.get('modified_by_runner') is True:
                findings.fail('RUNTIME_XLA_THREAD_CAP_FORBIDDEN', 'runtime_identity.xla_flags',
                              'thread caps must go through library threads and affinity, never XLA_FLAGS')

    tcaps = doc.get('thread_caps')
    if isinstance(tcaps, dict):
        if tcaps.get('method') is not None and tcaps['method'] != 'library_env_and_affinity':
            findings.fail('RUNTIME_XLA_THREAD_CAP_FORBIDDEN', 'runtime_identity.thread_caps.method',
                          f"thread_caps.method must be 'library_env_and_affinity', got {tcaps.get('method')!r}")
        if tcaps.get('compile_threads') is not None and (not _is_int(tcaps['compile_threads']) or tcaps['compile_threads'] < 1):
            findings.fail('RUNTIME_FIELD_INVALID', 'runtime_identity.thread_caps.compile_threads',
                          f"positive int required, got {tcaps.get('compile_threads')!r}")

    node = doc.get('node')
    if isinstance(node, dict):
        if 'sha256' in node and node['sha256'] is not None:
            _check_sha256(node['sha256'], 'runtime_identity.node.sha256', findings)
            if run_doc.get('node_sha256') and node['sha256'] != run_doc['node_sha256']:
                findings.fail('RUNTIME_NODE_MISMATCH', 'runtime_identity.node.sha256',
                              f"record node sha {node['sha256']} != run.json {run_doc['node_sha256']}")
        vch = node.get('verified_children')
        if isinstance(vch, list):
            for idx, entry in enumerate(vch):
                if not isinstance(entry, dict) or entry.get('root_ok') is not True:
                    findings.fail('RUNTIME_NODE_MISMATCH', f'runtime_identity.node.verified_children[{idx}]',
                                  f'unverified simulator child {entry!r}')
                elif entry.get('sha256') and node.get('sha256') and entry['sha256'] != node['sha256']:
                    findings.fail('RUNTIME_NODE_MISMATCH', f'runtime_identity.node.verified_children[{idx}].sha256',
                                  'child node sha256 disagrees with run node sha256')

    sim = doc.get('simulator')
    if isinstance(sim, dict):
        if 'root' in sim and sim['root'] is not None:
            _check_nonempty_str(sim['root'], 'runtime_identity.simulator.root', findings)
            if isinstance(sim['root'], str) and 'root_sha256' in sim and sim['root_sha256'] != _sha256_text(sim['root']):
                findings.fail('RUNTIME_DIGEST_MISMATCH', 'runtime_identity.simulator.root_sha256',
                              'simulator.root_sha256 disagrees with simulator.root')
        if 'head' in sim and sim['head'] is not None:
            if not isinstance(sim['head'], str) or not COMMIT_RE.fullmatch(sim['head']):
                findings.fail('RUNTIME_FIELD_INVALID', 'runtime_identity.simulator.head',
                              f"40-hex git commit required, got {sim['head']!r}")
        if 'compiled_tree_sha256' in sim and sim['compiled_tree_sha256'] is not None:
            _check_sha256(sim['compiled_tree_sha256'], 'runtime_identity.simulator.compiled_tree_sha256', findings)
        dex = run_doc.get('dex_root_configured')
        if isinstance(dex, dict):
            if dex.get('head') and sim.get('head') and sim['head'] != dex['head']:
                findings.fail('RUNTIME_SIMULATOR_MISMATCH', 'runtime_identity.simulator.head',
                              f"record head {sim['head']} != run.json {dex['head']}")
            if (dex.get('compiled_tree_sha256') and sim.get('compiled_tree_sha256')
                    and sim['compiled_tree_sha256'] != dex['compiled_tree_sha256']):
                findings.fail('RUNTIME_SIMULATOR_MISMATCH', 'runtime_identity.simulator.compiled_tree_sha256',
                              'compiled_tree_sha256 disagrees with run.json')

    # 5. Warm-cache assertion (recomputed independently from raw hits/misses/cache_dir_configured — never trust probe_passed).
    wc = doc.get('warm_cache')
    if isinstance(wc, dict):
        req_wc = wc.get('required')
        claimed_wc = wc.get('claimed_warm')
        cfg_wc = wc.get('cache_dir_configured')
        hits = wc.get('hits')
        misses = wc.get('misses')
        probe = wc.get('probe_passed')
        if all(isinstance(x, bool) for x in (req_wc, claimed_wc, cfg_wc, probe)) and _is_int(hits) and _is_int(misses):
            if hits < 0 or misses < 0:
                findings.fail('RUNTIME_FIELD_INVALID', 'runtime_identity.warm_cache',
                              f'negative cache counts hits={hits}, misses={misses}')
            else:
                actually_warm = bool(cfg_wc) and hits > 0 and misses == 0
                if claimed_wc or execution == 'compiled' or req_wc:
                    if not actually_warm:
                        findings.fail(
                            'RUNTIME_WARM_CACHE_COLD',
                            'runtime_identity.warm_cache',
                            f'cold cache claimed warm (execution={execution!r}, claimed_warm={claimed_wc}, '
                            f'cache_dir_configured={cfg_wc}, hits={hits}, misses={misses}, probe_passed={probe})',
                        )
                    elif execution == 'compiled' and (not req_wc or not claimed_wc or not probe):
                        findings.fail(
                            'RUNTIME_WARM_CACHE_UNVERIFIED',
                            'runtime_identity.warm_cache',
                            f'compiled run did not assert warm cache (required={req_wc}, claimed_warm={claimed_wc}, probe_passed={probe})',
                        )
                elif probe is not True:
                    findings.fail('RUNTIME_WARM_CACHE_UNVERIFIED', 'runtime_identity.warm_cache',
                                  'warm_cache.probe_passed is False')

    # 6. Cross-check against Stage 2 CampaignFreeze route entry (when supplied by counted entry).
    if route_freeze_entry is not None:
        tc = route_freeze_entry.get('toolchain') or {}
        rt = route_freeze_entry.get('runtime') or {}
        if isinstance(interp, dict):
            if tc.get('python') and interp.get('version') != tc['python']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.interpreter.version',
                              f"python {interp.get('version')!r} != freeze {tc['python']!r}")
            if rt.get('arch') and interp.get('arch') != rt['arch']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.interpreter.arch',
                              f"arch {interp.get('arch')!r} != freeze {rt['arch']!r}")
        if isinstance(jinfo, dict):
            if tc.get('jax') and jinfo.get('version') != tc['jax']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.jax.version',
                              f"jax {jinfo.get('version')!r} != freeze {tc['jax']!r}")
            if tc.get('backend') and jinfo.get('backend') != tc['backend']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.jax.backend',
                              f"backend {jinfo.get('backend')!r} != freeze {tc['backend']!r}")
        if isinstance(node, dict):
            if tc.get('node_version') and node.get('version') != tc['node_version']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.node.version',
                              f"node version {node.get('version')!r} != freeze {tc['node_version']!r}")
            if tc.get('node_sha256') and node.get('sha256') != tc['node_sha256']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.node.sha256',
                              f"node sha256 {node.get('sha256')!r} != freeze {tc['node_sha256']!r}")
        if isinstance(sim, dict):
            if rt.get('dex_head') and sim.get('head') != rt['dex_head']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.simulator.head',
                              f"dex head {sim.get('head')!r} != freeze {rt['dex_head']!r}")
            if rt.get('dex_compiled_tree_sha256') and sim.get('compiled_tree_sha256') != rt['dex_compiled_tree_sha256']:
                findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.simulator.compiled_tree_sha256',
                              'compiled_tree_sha256 disagrees with freeze')
        want_rsha = route_freeze_entry.get('runtime_identity_sha256')
        if want_rsha is not None and recorded_rsha != want_rsha:
            findings.fail('RUNTIME_FREEZE_MISMATCH', 'runtime_identity.runtime_sha256',
                          f'runtime_sha256 {recorded_rsha!r} != freeze runtime_identity_sha256 {want_rsha!r}')

    return doc
