"""Directed evaluator checks, independent Stage 1 / boundary-sequence derivation, verifier wiring,
recomputed activations & hazards, directed floors, and exact negative-control signatures (H-zeta).

Implements Evaluator Review (ER) sections 3, 6, 9, and 12 and Design v2 sections 2, 3, 6, and 10:
  1. Registration-bound wiring of `a2_consumed_check.verify_consumed` and `a2_counted_w.verify_equivalence`
     (expected units and registration always come from the registration manifest, never from the run).
  2. Exact ordered boundary sequence per unit (initial boundary, contiguous decision coordinates, terminal /
     no-row extent, mismatch phase, closed bridge and witness status tables) reconciled against `games.jsonl[.gz]`
     and optional independently bound driver transcripts / expected witness scripts. SHOWDOWN_ERROR, UNRESOLVED,
     and early script termination never shorten the scored prefix.
  3. Independent Stage 1 and ledger checks: `readers.W/P.ingest`, `ledgers.jsonl` reconciliation against
     independent request sources and bound boundary requests, Frames disposition, errors, advancement, book
     disposition, prepass consistency, and action mappings. A row with non-empty ledger codes can never be COMPARED.
  4. Dense comparison coverage and strict anchor value verification: exact expected view shapes/dtypes/cell counts
     (catching omitted cells with family names kept), no DW exclusion, and coordinate-joined anchor value/truth
     verification (catching altered anchor values with status=ok), with standing-gap tagging.
  5. Recomputed activations and hazards (cells 117/118) from the rebuilt views over the eligible clean population
     only, with full (case, step, seat, reader, family, cell) identity and actual values.
  6. Directed floors bound to their required discriminating observation, and exact negative-control signatures
     against `controls.signatures` in `gpu_engine/a2_registration.py`.

Add-only checks wired into `gpu_engine/a2_evaluate.py` through new named finding codes; never weakens existing checks.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from . import a2_registration as REG
from . import a2_schema as S

# ---------------------------------------------------------------------------------------------------------------
# Closed status tables (ER §3). Never match statuses by broad prefix such as MATCHED_* or INITIAL_*.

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

# Statuses that must NEVER shorten the scored prefix (ER §3).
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

# ---------------------------------------------------------------------------------------------------------------
# Deterministic dense view shapes and cell counts (ER §6).

DW_EXPECTED_SHAPES = MappingProxyType({
    'numeric_features': (29, 132),
    'categorical_ids': (29, 41),
    'token_type_ids': (29,),
    'attention_mask': (29,),
    'legal_action_mask': (9,),
    'switch_targets': (5,),
})
PW_EXPECTED_SHAPES = MappingProxyType({
    'numeric_features': (23, 132),
    'categorical_ids': (23, 41),
    'token_type_ids': (23,),
    'attention_mask': (23,),
    'legal_action_mask': (9,),
    'switch_targets': (5,),
})
DW_COMPARED_CELLS = 29 * 132 + 29 * 41 + 29 + 29 + 9   # switch_targets compared via routed identity
PW_TOTAL_CELLS = 23 * 132 + 23 * 41 + 23 + 23 + 9 + 5

HAZARD_CELLS = MappingProxyType({'SELF_HAZARD_EXPECTED': 117, 'OPP_HAZARD_EXPECTED': 118})
SUBMITTED_ACTION_RE = re.compile(r'^(move [1-4]|switch [1-6]|pass|default|team [1-6]+)$')
TERMINAL_LOG_RE = re.compile(r'^\|(win|tie)\|')

# Complete closed list of finding codes introduced by this module.
FINDING_CODES = (
    # Verifier wiring (Requirement 1)
    'CONSUMED_EXPECTED_UNITS_MISSING',
    'CONSUMED_ROUTE_MISSING',
    'CONSUMED_REGISTRATION_MISSING',
    'CONSUMED_REGISTRATION_BINDING_MISMATCH',
    'W_EQUIV_EXPECTED_UNITS_MISSING',
    'W_EQUIV_MISSING',
    # Exact ordered boundary sequence & transcript reconciliation (Requirement 2)
    'UNKNOWN_UNIT_KIND',
    'UNKNOWN_UNIT_STATUS',
    'UNIT_FATAL_STATUS',
    'STEP_LIMIT_NOT_QUALIFYING',
    'FATAL_STATUS_SHORTENED_PREFIX',
    'BOUNDARY_ORDER_INVALID',
    'BOUNDARY_SEQUENCE_INVALID',
    'BOUNDARY_EXTENT_MISMATCH',
    'BOUNDARY_INITIAL_INVALID',
    'BOUNDARY_PREMATURE_TERMINAL',
    'BOUNDARY_NO_REQUEST_ON_DECISION_STEP',
    'BOUNDARY_TURN_NON_MONOTONIC',
    'BOUNDARY_LOG_DISCONTINUOUS',
    'BOUNDARY_MISMATCH_PHASE_INVALID',
    'BOUNDARY_MISMATCH_STEP_RANGE',
    'TERMINAL_EXTENT_MISMATCH',
    'TERMINAL_LOG_MISSING_END',
    'EXTENT_DISPOSITION_MISMATCH',
    'WITNESS_EARLY_TERMINATION',
    'WITNESS_SCRIPT_MISMATCH',
    'GAME_TRANSCRIPT_MISSING',
    'GAME_TRANSCRIPT_UNREADABLE',
    'DUPLICATE_GAME_RECORD',
    'GAME_RECORD_MISSING',
    'GAME_RECORD_UNEXPECTED',
    'GAME_TRANSCRIPT_MISMATCH',
    'GAME_ACTION_MISMATCH',
    'BOUND_TRANSCRIPT_MISMATCH',
    # Independent Stage 1 & ledger checks (Requirement 3)
    'LEDGER_MISSING',
    'LEDGER_UNREADABLE',
    'DUPLICATE_LEDGER',
    'LEDGER_MISSING_STEP',
    'LEDGER_UNEXPECTED_STEP',
    'LEDGER_SOURCE_NOT_INDEPENDENT',
    'LEDGER_BOUNDARY_REQUEST_MISMATCH',
    'LEDGER_STATUS_MISMATCH',
    'LEDGER_REQUEST_MISMATCH',
    'LEDGER_CORRECTION_UNRECONCILED',
    'LEDGER_CODE_NONEMPTY',
    'LEDGER_CODE_ON_COMPARED_ROW',
    'INGEST_LEDGER_MISMATCH',
    'INGEST_NON_MONOTONIC',
    'INGEST_POSITIONS_INVALID',
    'INGEST_REQUEST_NOT_ADVANCED',
    'STAGE1_SIM_MISMATCH',
    'STAGE1_FRAMES_DISPOSITION',
    'STAGE1_FRAMES_ERROR',
    'STAGE1_POLICY_INVALID',
    'STAGE1_ACTOR_NONFINITE',
    'STAGE1_NOT_TRAINABLE',
    'STAGE1_NO_ROW_EMITTED',
    'STAGE1_TURN_MISMATCH',
    'STAGE1_WAITING_DISPOSITION',
    'STAGE1_BOOK_BAD',
    'STAGE1_BOOK_EMPTY',
    'STAGE1_BOOK_REFUSED_BOUNDARIES',
    'STAGE1_PREPASS_INCONSISTENT',
    'STAGE1_PREPASS_ROUTING_DIFF',
    'STAGE1_LEGAL_SET_MISMATCH',
    'STAGE1_REQUEST_KIND_MISMATCH',
    'STAGE1_ACTION_RANGE',
    'STAGE1_ACTION_ILLEGAL',
    'STAGE1_SUBMITTED_ACTION_INVALID',
    'STAGE1_SUBMITTED_ACTION_MISMATCH',
    # Dense comparison coverage & strict anchors (Requirements 5 & 6)
    'COMPARISON_CELL_OMITTED',
    'VIEW_DTYPE_INVALID',
    'VIEW_NON_FINITE',
    'DW_EXCLUSION_FORBIDDEN',
    'COMPARISON_ARITHMETIC_MISMATCH',
    'ANCHOR_STATUS_FALSE_OK',
    'ANCHOR_VALUE_MISMATCH',
    'ANCHOR_EXPECTED_MISMATCH',
    'ANCHOR_VALUE_MISSING',
    # Recomputed activations & hazards (Requirement 5)
    'ACTIVATION_UNREADABLE',
    'ACTIVATION_INELIGIBLE_COORDINATE',
    'ACTIVATION_VALUE_DEFAULT',
    'ACTIVATION_VALUE_MISMATCH',
    'ACTIVATION_COORDINATE_MISMATCH',
    'ACTIVATION_MISSING',
    'ACTIVATION_UNSUPPORTED',
    'ACTIVATION_SUMMARY_DISAGREEMENT',
    'HAZARD_NON_FINITE',
    'HAZARD_SUMMARY_MISMATCH',
    'HAZARD_VALUE_MISMATCH',
    'HAZARD_DISCRIMINATING_MISMATCH',
    # Directed floors & control signatures (Requirement 4)
    'DIRECTED_FLOOR_UNMET',
    'DIRECTED_FLOOR_INELIGIBLE_CREDIT',
    'DIRECTED_FLOOR_EMPTY_SPEC',
    'DIRECTED_TWIN_NO_DISCRIMINATING_OBS',
    'CONTROL_SIGNATURE_UNKNOWN',
    'CONTROL_INJECTION_MISMATCH',
    'CONTROL_KIND_MISMATCH',
    'CONTROL_ROUTE_MISMATCH',
    'CONTROL_READERS_MISMATCH',
    'CONTROL_CELL_MISMATCH',
    'CONTROL_PHASE_MISMATCH',
    'CONTROL_OUTCOME_MISMATCH',
    'CONTROL_UNRELATED_FAILURE',
    'CONTROL_COUNTERPART_MISSING',
    'CONTROL_COUNTERPART_INVALID',
    'CONTROL_COUNTERPART_MISMATCH',
    'CONTROL_CLEAN_CREDIT_FORBIDDEN',
)


def _lines(path: Path) -> list[str]:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return fh.read().splitlines()


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _validate_expected_units(expected_units: Any, code: str, where: str, f) -> list[str] | None:
    if (expected_units is None or not isinstance(expected_units, (list, tuple, set, frozenset))
            or len(expected_units) == 0):
        f.fail(code, where, 'expected_units must be supplied from registration (non-empty), never read from run')
        return None
    out = list(expected_units)
    if any(not isinstance(u, str) or not u for u in out) or len(set(out)) != len(out):
        f.fail(code, where, 'expected_units must be duplicate-free non-empty unit ids')
        return None
    return out


# ---------------------------------------------------------------------------------------------------------------
# 1. Registration-bound wiring of verify_consumed and verify_equivalence.

def verify_consumed_bound(
    run_dir: str | Path,
    *,
    expected_units,
    expected_route: str | None,
    consumed_registration,
    findings,
    reg_manifest: REG.RegistrationManifest | None = None,
    expected_exec_id: str | None = None,
    expected_literal_source_sha256: str | None = None,
    sealed_files: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wire `a2_consumed_check.verify_consumed` bound to `a2_registration`.

    `expected_units`, `expected_route`, and the consumed registration sha256 always come from registration /
    caller arguments, never from the run directory under inspection.
    """
    from . import a2_consumed_check as CC

    units = _validate_expected_units(expected_units, 'CONSUMED_EXPECTED_UNITS_MISSING', 'consumed', findings)
    if units is None:
        return {}
    if expected_route not in S.ROUTES:
        findings.fail('CONSUMED_ROUTE_MISSING', 'consumed',
                      f'expected_route from registration required (got {expected_route!r})')
        return {}

    want_sha = (reg_manifest.lineage_and_tables['consumed_registration_sha256']
                if reg_manifest is not None
                else REG.FROZEN_CONSTANTS['lineage_and_tables']['consumed_registration_sha256'])

    if consumed_registration is None:
        findings.fail('CONSUMED_REGISTRATION_MISSING', 'consumed',
                      f'consumed registration required (registered sha256 {want_sha})')
        return {}

    if isinstance(consumed_registration, (str, Path)):
        try:
            reg_obj = CC.load_registration(consumed_registration, sha256=want_sha)
        except (OSError, ValueError, CC.ConsumedRefusal) as exc:
            findings.fail('CONSUMED_REGISTRATION_BINDING_MISMATCH', str(consumed_registration), str(exc))
            return {}
    elif type(consumed_registration) is CC.Registration:
        if consumed_registration.sha256 != want_sha:
            findings.fail('CONSUMED_REGISTRATION_BINDING_MISMATCH', 'consumed_registration',
                          f'registration sha256 {consumed_registration.sha256} != registered {want_sha}')
            return {}
        reg_obj = consumed_registration
    else:
        findings.fail('CONSUMED_REGISTRATION_BINDING_MISMATCH', 'consumed_registration',
                      f'Registration object or path required, got {type(consumed_registration).__name__}')
        return {}

    return CC.verify_consumed(
        run_dir,
        units=units,
        route=expected_route,
        registration=reg_obj,
        findings=findings,
        expected_exec_id=expected_exec_id,
        expected_literal_source_sha256=expected_literal_source_sha256,
        sealed_files=sealed_files,
    )


def verify_w_equivalence_bound(
    out_dir: str | Path | None,
    *,
    run_dir: str | Path,
    expected_units,
    findings,
    reg_manifest: REG.RegistrationManifest | None = None,
    expected_seal_sha256: str | None = None,
    bind_registered_receipt: bool = False,
    expected_exec_id: str | None = None,
    allowed_refusals=None,
) -> tuple[str, dict[str, Any]]:
    """Wire `a2_counted_w.verify_equivalence` bound to `a2_registration`.

    `expected_units`, `source_hash`, `k1_prior_sha256`, and optional seal digest always come from registration.
    """
    from . import a2_counted_w as CW

    units = _validate_expected_units(expected_units, 'W_EQUIV_EXPECTED_UNITS_MISSING', 'w_equivalence', findings)
    if units is None:
        return 'FAIL', {}
    if out_dir is None:
        findings.fail('W_EQUIV_MISSING', 'w_equivalence', 'W-construction equivalence directory is required')
        return 'FAIL', {}

    lin = (reg_manifest.lineage_and_tables
           if reg_manifest is not None
           else REG.FROZEN_CONSTANTS['lineage_and_tables'])
    want_source = lin['source_hash']
    want_k1 = lin['k1_prior_sha256']
    want_seal = expected_seal_sha256
    if want_seal is None and bind_registered_receipt and reg_manifest is not None:
        want_seal = reg_manifest.equivalence_receipts['w_construction_equivalence']['receipt_sha256']

    verdict, _, stats = CW.verify_equivalence(
        out_dir,
        run_dir=run_dir,
        expected_units=units,
        findings=findings,
        expected_seal_sha256=want_seal,
        expected_source_hash=want_source,
        expected_k1_prior_sha256=want_k1,
        expected_exec_id=expected_exec_id,
        allowed_refusals=allowed_refusals,
    )
    return verdict, stats


# ---------------------------------------------------------------------------------------------------------------
# 2. Exact ordered boundary sequence & driver transcript reconciliation (ER §3).

def _load_games(run_dir: Path, f, *, require_games: bool) -> dict[str, dict[str, Any]] | None:
    gpath = run_dir / 'games.jsonl.gz'
    if not gpath.is_file():
        gpath = run_dir / 'games.jsonl'
    if not gpath.is_file():
        if require_games:
            f.fail('GAME_TRANSCRIPT_MISSING', 'games.jsonl.gz', 'bound driver transcript games.jsonl[.gz] missing')
        return None
    out: dict[str, dict[str, Any]] = {}
    try:
        for idx, line in enumerate(_lines(gpath)):
            if not line.strip():
                continue
            rec = S.loads(line)
            if not isinstance(rec, dict) or not isinstance(rec.get('unit'), str) or not rec['unit']:
                f.fail('GAME_TRANSCRIPT_UNREADABLE', f'{gpath.name}[{idx}]', 'game record object with unit required')
                continue
            unit = rec['unit']
            if unit in out:
                f.fail('DUPLICATE_GAME_RECORD', unit, f'duplicate game record in {gpath.name}')
                continue
            out[unit] = rec
    except (OSError, S.SchemaError, ValueError) as exc:
        f.fail('GAME_TRANSCRIPT_UNREADABLE', gpath.name, str(exc))
        return None
    return out


def _check_closed_status(unit_rec: dict[str, Any], run_doc: dict[str, Any], f, *, counted: bool) -> str | None:
    """Validate unit_kind and unit status against the closed bridge / witness tables. Returns 'bridge' or 'witness'."""
    uname = unit_rec['unit']
    ukind = unit_rec['unit_kind']
    status = unit_rec['status']

    if ukind in BRIDGE_UNIT_KINDS:
        domain = 'bridge'
        allowed = BRIDGE_STATUSES
        fatal = BRIDGE_FATAL_STATUSES
    elif ukind in WITNESS_UNIT_KINDS:
        domain = 'witness'
        allowed = WITNESS_STATUSES
        fatal = WITNESS_FATAL_STATUSES
    else:
        f.fail('UNKNOWN_UNIT_KIND', uname, f'unit_kind {ukind!r} outside closed tables')
        return None

    if status not in allowed:
        f.fail('UNKNOWN_UNIT_STATUS', uname, f'status {status!r} not in closed {domain} status table')
        return domain

    if status in fatal:
        f.fail('UNIT_FATAL_STATUS', uname, f'fatal {domain} status {status!r} cannot pass or shorten scored prefix')

    if status == 'STEP_LIMIT':
        if counted:
            f.fail('STEP_LIMIT_NOT_QUALIFYING', uname, 'STEP_LIMIT is never permitted in a counted run')
        else:
            max_steps = run_doc.get('max_steps')
            if not _is_int(max_steps) or max_steps != unit_rec['request_steps']:
                f.fail('EXTENT_DISPOSITION_MISMATCH', uname,
                       f"status=STEP_LIMIT with request_steps={unit_rec['request_steps']} != run.json max_steps={max_steps!r}")

    return domain


def _check_mismatch_fields(unit_rec: dict[str, Any], domain: str, f) -> None:
    uname = unit_rec['unit']
    status = unit_rec['status']
    steps = unit_rec['request_steps']
    m_step = unit_rec['mismatch_step']
    m_phase = unit_rec['mismatch_phase']

    if m_step is None and m_phase is None:
        if domain == 'bridge' and status in BRIDGE_DIVERGENCE_STATUSES:
            f.fail('BOUNDARY_MISMATCH_PHASE_INVALID', uname,
                   f'divergence status {status!r} requires non-null mismatch_step and mismatch_phase')
        return

    if m_step is None or not isinstance(m_phase, str) or not m_phase:
        f.fail('BOUNDARY_MISMATCH_PHASE_INVALID', uname,
               f'mismatch_step={m_step!r} and mismatch_phase={m_phase!r} must be both set or both null')
        return

    if not (0 <= m_step <= steps):
        f.fail('BOUNDARY_MISMATCH_STEP_RANGE', uname, f'mismatch_step {m_step} outside [0, {steps}]')

    if m_phase in PREFIX_SHORTENING_FORBIDDEN_STATUSES or status in PREFIX_SHORTENING_FORBIDDEN_STATUSES:
        f.fail('FATAL_STATUS_SHORTENED_PREFIX', uname,
               f'status={status!r}, mismatch_phase={m_phase!r} at step {m_step} cannot shorten scored prefix')
        return

    if domain == 'bridge':
        if m_phase not in BRIDGE_DIVERGENCE_STATUSES:
            f.fail('BOUNDARY_MISMATCH_PHASE_INVALID', uname,
                   f'bridge mismatch_phase {m_phase!r} not in closed divergence status table')
    else:
        # On witnesses, no fatal status may shorten prefix; divergence phases are not clean witness endings.
        f.fail('BOUNDARY_MISMATCH_PHASE_INVALID', uname,
               f'witness mismatch_phase {m_phase!r} at step {m_step} is not a valid scored-prefix cut')


def _reconcile_game_transcript(
    unit_rec: dict[str, Any],
    domain: str,
    game: dict[str, Any],
    urows_by_coord: dict[tuple[int, int], dict[str, Any]],
    last_boundary: dict[str, Any] | None,
    expected_script: list[Any] | None,
    f,
) -> None:
    uname = unit_rec['unit']
    steps = unit_rec['request_steps']

    if game.get('status') != unit_rec['status']:
        f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
               f"game.status {game.get('status')!r} != unit.status {unit_rec['status']!r}")
    if game.get('request_steps') != steps:
        f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
               f"game.request_steps {game.get('request_steps')!r} != unit.request_steps {steps}")
    if game.get('first_divergence_step') != unit_rec['mismatch_step']:
        f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
               f"game.first_divergence_step {game.get('first_divergence_step')!r} != unit.mismatch_step {unit_rec['mismatch_step']!r}")
    if unit_rec['mismatch_step'] is not None and game.get('eligibility_reason') != unit_rec['mismatch_phase']:
        f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
               f"game.eligibility_reason {game.get('eligibility_reason')!r} != unit.mismatch_phase {unit_rec['mismatch_phase']!r}")
    if game.get('comparison_digest') != unit_rec['comparison_digest']:
        f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
               f"game.comparison_digest {game.get('comparison_digest')!r} != unit.comparison_digest {unit_rec['comparison_digest']!r}")

    # Actions sequence check (bridge & witness).
    actions = game.get('actions')
    if actions is not None:
        if not isinstance(actions, list):
            f.fail('GAME_TRANSCRIPT_MISMATCH', uname, 'game.actions must be a list')
        elif domain == 'bridge' or len(actions) > 0:
            got_steps = [a.get('step') if isinstance(a, dict) else None for a in actions]
            if got_steps != list(range(steps)):
                f.fail('GAME_ACTION_MISMATCH', uname,
                       f'game.actions steps {got_steps[:10]} (len {len(got_steps)}) != 0..{steps - 1}')
            else:
                for s, act_rec in enumerate(actions):
                    gate_actions = act_rec.get('gate_actions')
                    if gate_actions is None:
                        continue
                    if not isinstance(gate_actions, list) or len(gate_actions) != 2:
                        f.fail('GAME_ACTION_MISMATCH', f'{uname}/{s}', f'bad gate_actions {gate_actions!r}')
                        continue
                    for seat in (0, 1):
                        row = urows_by_coord.get((s, seat))
                        if row is not None and row['boundary_kind'] == 'PR' and row['frames'] is not None:
                            if row['frames']['action'] != gate_actions[seat]:
                                f.fail('GAME_ACTION_MISMATCH', f'{uname}/{s}/{seat}',
                                       f"row frames.action {row['frames']['action']} != game gate_actions[{seat}] {gate_actions[seat]}")

    # Witness driver inputs & expected script check.
    inputs = game.get('inputs')
    if domain == 'witness':
        if not isinstance(inputs, list):
            f.fail('GAME_TRANSCRIPT_MISMATCH', uname, 'witness game.inputs must be a list')
        else:
            got_in_steps = [e.get('step') if isinstance(e, dict) else None for e in inputs]
            if got_in_steps != list(range(steps)):
                f.fail('WITNESS_SCRIPT_MISMATCH', uname,
                       f'witness game.inputs steps {got_in_steps[:10]} != 0..{steps - 1}')
            else:
                for s, entry in enumerate(inputs):
                    eng_acts = entry.get('engine_actions')
                    if isinstance(eng_acts, list) and len(eng_acts) == 2:
                        for seat in (0, 1):
                            row = urows_by_coord.get((s, seat))
                            if row is not None and row['boundary_kind'] == 'PR' and row['frames'] is not None:
                                if _is_int(eng_acts[seat]) and row['frames']['engine_action'] != eng_acts[seat]:
                                    f.fail('GAME_ACTION_MISMATCH', f'{uname}/{s}/{seat}',
                                           f"row engine_action {row['frames']['engine_action']} != witness input {eng_acts[seat]}")
                    if expected_script is not None and s < len(expected_script):
                        want_choices = list(expected_script[s])
                        if list(entry.get('choices') or ()) != want_choices:
                            f.fail('WITNESS_SCRIPT_MISMATCH', f'{uname}/{s}',
                                   f"game choices {entry.get('choices')!r} != expected script {want_choices!r}")

    if expected_script is not None:
        ended = bool(((last_boundary or {}).get('battle') or {}).get('ended'))
        if unit_rec['status'] == 'SCRIPT_END' and steps != len(expected_script):
            f.fail('WITNESS_EARLY_TERMINATION', uname,
                   f'SCRIPT_END at {steps} steps, expected full script length {len(expected_script)}')
        elif unit_rec['status'] == 'TERMINAL':
            if not ended or steps > len(expected_script):
                f.fail('TERMINAL_EXTENT_MISMATCH', uname,
                       f'TERMINAL at step {steps} (script len {len(expected_script)}, ended={ended})')
        elif not ended and steps < len(expected_script):
            f.fail('WITNESS_EARLY_TERMINATION', uname,
                   f'early script termination at step {steps} < expected {len(expected_script)} without battle.ended')

    # Reconcile W lifecycle terminal_line and captured_stream_chunks against boundary extent.
    wl = game.get('w_lifecycle')
    if isinstance(wl, list) and last_boundary is not None:
        ended = bool((last_boundary.get('battle') or {}).get('ended'))
        for entry in wl:
            if isinstance(entry, dict) and entry.get('terminal_line') is not None and not ended:
                f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
                       f"w_lifecycle reports terminal_line={entry['terminal_line']!r} on non-ended final boundary")
    chunks = game.get('captured_stream_chunks')
    if isinstance(chunks, list) and chunks:
        # Runner records 2 seat chunks per boundary (including terminal/stop boundary = 2*(steps+1)).
        max_expected_chunks = 2 * (steps + 1)
        if len(chunks) > max_expected_chunks:
            f.fail('GAME_TRANSCRIPT_MISMATCH', uname,
                   f'captured_stream_chunks has {len(chunks)} entries > {max_expected_chunks} for {steps} steps')


def check_boundary_sequence_and_transcript(
    run_dir: str | Path,
    units: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    boundaries: list[dict[str, Any]],
    run_doc: dict[str, Any],
    findings,
    *,
    counted: bool = False,
    bound_games: dict[str, dict[str, Any]] | None = None,
    expected_scripts: dict[str, list[Any]] | None = None,
    require_games: bool = False,
) -> dict[str, dict[str, Any]]:
    """Verify exact ordered boundary sequences, closed status tables, terminal/no-row extent, mismatch phase,
    and reconciliation against `games.jsonl[.gz]` and optional bound driver transcripts / witness scripts.

    Returns `{unit: game_record}` loaded from `games.jsonl[.gz]` (empty dict if absent and not required).
    """
    from .a2_records import sim_seat

    run_dir = Path(run_dir)
    # Preserve exact file order of boundaries per unit (to detect out-of-order / non-contiguous streams).
    bounds_seq_by_unit: dict[str, list[dict[str, Any]]] = {}
    for b in boundaries:
        bounds_seq_by_unit.setdefault(b['case'], []).append(b)

    rows_by_unit: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
    for r in rows:
        rows_by_unit.setdefault(r['unit'], {})[(r['step'], r['seat'])] = r

    games = _load_games(run_dir, findings, require_games=require_games)
    unit_names = {u['unit'] for u in units}
    if games is not None:
        for extra in sorted(set(games) - unit_names):
            findings.fail('GAME_RECORD_UNEXPECTED', extra, 'game record in games.jsonl[.gz] has no unit in units.jsonl')

    for u in units:
        uname = u['unit']
        steps = u['request_steps']
        status = u['status']
        domain = _check_closed_status(u, run_doc, findings, counted=counted)
        if domain is not None:
            _check_mismatch_fields(u, domain, findings)

        if u['boundaries'] != steps + 1:
            findings.fail('BOUNDARY_EXTENT_MISMATCH', uname,
                          f"unit.boundaries={u['boundaries']} != request_steps+1 ({steps + 1})")
        if u['rows'] != 2 * (steps + 1):
            findings.fail('BOUNDARY_EXTENT_MISMATCH', uname,
                          f"unit.rows={u['rows']} != 2*(request_steps+1) ({2 * (steps + 1)})")

        seq = bounds_seq_by_unit.pop(uname, [])
        got_steps = [b.get('step') for b in seq]
        want_steps = list(range(steps + 1))
        if got_steps != want_steps:
            if sorted(got_steps) == want_steps:
                findings.fail('BOUNDARY_ORDER_INVALID', uname,
                              f'boundaries out of order: {got_steps[:12]} != {want_steps[:12]}')
            else:
                findings.fail('BOUNDARY_SEQUENCE_INVALID', uname,
                              f'boundary steps {got_steps[:12]} (len {len(got_steps)}) != 0..{steps}')

        # Step-by-step sequence invariants on the ordered boundaries we have.
        seq_by_step = {b.get('step'): b for b in seq}
        prev_turn: int | None = None
        prev_log: list[Any] | None = None
        for s in want_steps:
            b = seq_by_step.get(s)
            if b is None:
                continue
            where_s = f'{uname}/{s}'
            battle = b.get('battle')
            if not isinstance(battle, dict) or not isinstance(battle.get('sides'), list) or len(battle['sides']) != 2:
                findings.fail('BOUNDARY_INITIAL_INVALID' if s == 0 else 'BOUNDARY_SEQUENCE_INVALID',
                              where_s, 'boundary battle missing 2-side serialized battle object')
                continue
            turn = battle.get('turn')
            if not _is_int(turn) or turn < 0:
                findings.fail('BOUNDARY_INITIAL_INVALID' if s == 0 else 'BOUNDARY_SEQUENCE_INVALID',
                              where_s, f'invalid battle.turn={turn!r}')
            else:
                if prev_turn is not None and turn < prev_turn:
                    findings.fail('BOUNDARY_TURN_NON_MONOTONIC', where_s,
                                  f'battle.turn decreased from {prev_turn} to {turn}')
                prev_turn = turn

            log = battle.get('log')
            if isinstance(log, list):
                if prev_log is not None and len(prev_log) > 0:
                    if len(log) < len(prev_log) or log[:len(prev_log)] != prev_log:
                        findings.fail('BOUNDARY_LOG_DISCONTINUOUS', where_s,
                                      f'battle.log does not extend prior boundary (prev {len(prev_log)}, cur {len(log)})')
                prev_log = log

            ended = bool(battle.get('ended'))
            reqs = b.get('requests') or (None, None)
            if s < steps:
                if ended:
                    findings.fail('BOUNDARY_PREMATURE_TERMINAL', where_s,
                                  f'decision boundary {s} < request_steps {steps} already has battle.ended=True')
                if not any(sim_seat(reqs[seat])[0] for seat in (0, 1)):
                    findings.fail('BOUNDARY_NO_REQUEST_ON_DECISION_STEP', where_s,
                                  'neither seat requested on a decision boundary')

        # Terminal / no-row extent reconciliation at step == request_steps.
        last_b = seq_by_step.get(steps)
        if last_b is not None and isinstance(last_b.get('battle'), dict):
            last_battle = last_b['battle']
            last_ended = bool(last_battle.get('ended'))
            last_reqs = last_b.get('requests') or (None, None)
            last_turn = last_battle.get('turn')
            if status in BRIDGE_TERMINAL_STATUSES or status == 'TERMINAL':
                if not last_ended:
                    findings.fail('TERMINAL_EXTENT_MISMATCH', f'{uname}/{steps}',
                                  f'terminal status {status!r} but final boundary has battle.ended=False')
                if any(sim_seat(last_reqs[seat])[0] for seat in (0, 1)):
                    findings.fail('TERMINAL_EXTENT_MISMATCH', f'{uname}/{steps}',
                                  f'terminal status {status!r} still has an active request on final boundary')
                last_log = last_battle.get('log')
                if isinstance(last_log, list) and last_log and not any(
                        isinstance(line, str) and TERMINAL_LOG_RE.match(line) for line in last_log):
                    findings.fail('TERMINAL_LOG_MISSING_END', f'{uname}/{steps}',
                                  'terminal battle.log contains no |win| or |tie| line')
            elif status == 'REQUEST_CAP':
                if steps != REG.ROSTER_SETTINGS['request_cap']:
                    findings.fail('EXTENT_DISPOSITION_MISMATCH', f'{uname}/{steps}',
                                  f"REQUEST_CAP at {steps} steps != registered request_cap {REG.ROSTER_SETTINGS['request_cap']}")
            elif status in BRIDGE_TURN_CAP_STATUSES:
                cap = BRIDGE_TURN_CAP_STATUSES[status]
                if not _is_int(last_turn) or last_turn < cap:
                    findings.fail('EXTENT_DISPOSITION_MISMATCH', f'{uname}/{steps}',
                                  f'{status} at battle.turn={last_turn!r} < {cap}')

        # Reconcile against games.jsonl[.gz] when present.
        exp_script = None if expected_scripts is None else expected_scripts.get(uname)
        if games is not None:
            game = games.get(uname)
            if game is None:
                findings.fail('GAME_RECORD_MISSING', uname, 'unit missing from games.jsonl[.gz]')
            else:
                _reconcile_game_transcript(
                    u, domain or 'bridge', game, rows_by_unit.get(uname, {}), last_b, exp_script, findings
                )
        elif exp_script is not None and domain == 'witness':
            ended = bool(((last_b or {}).get('battle') or {}).get('ended'))
            if status == 'SCRIPT_END' and steps != len(exp_script):
                findings.fail('WITNESS_EARLY_TERMINATION', uname,
                              f'SCRIPT_END at {steps} steps != expected script length {len(exp_script)}')
            elif not ended and steps < len(exp_script):
                findings.fail('WITNESS_EARLY_TERMINATION', uname,
                              f'early script termination at step {steps} < expected {len(exp_script)}')

        # Reconcile against external independently bound driver transcript (e.g. gate_rows.jsonl).
        if bound_games is not None and uname in bound_games:
            bg = bound_games[uname]
            for field, ukey in (('status', 'status'), ('request_steps', 'request_steps'),
                                ('comparison_digest', 'comparison_digest')):
                if field in bg and bg[field] != u.get(ukey):
                    findings.fail('BOUND_TRANSCRIPT_MISMATCH', f'{uname}.{field}',
                                  f'unit {u.get(ukey)!r} != bound transcript {bg[field]!r}')
            if 'mismatch_step' in bg and bg['mismatch_step'] != u.get('mismatch_step'):
                findings.fail('BOUND_TRANSCRIPT_MISMATCH', f'{uname}.mismatch_step',
                              f"unit {u.get('mismatch_step')!r} != bound transcript {bg['mismatch_step']!r}")
            if 'address' in bg and bg['address'] != u.get('address'):
                findings.fail('BOUND_TRANSCRIPT_MISMATCH', f'{uname}.address',
                              'unit address disagrees with bound transcript address')

    for extra_u in sorted(bounds_seq_by_unit):
        findings.fail('BOUNDARY_SEQUENCE_INVALID', extra_u, 'boundaries recorded for unit absent from units.jsonl')

    return games or {}


# ---------------------------------------------------------------------------------------------------------------
# 3. Independent Stage 1 and ledger checks (ER §3, Design v2 §2 & §7).

def _load_ledgers(run_dir: Path, f, *, require_ledgers: bool) -> dict[tuple[str, int], dict[str, Any]] | None:
    lpath = run_dir / 'ledgers.jsonl'
    if not lpath.is_file():
        if require_ledgers:
            f.fail('LEDGER_MISSING', 'ledgers.jsonl', 'boundary reconciliation ledger ledgers.jsonl missing')
        return None
    raw_lines = [line for line in _lines(lpath) if line.strip()]
    if not raw_lines:
        if require_ledgers:
            f.fail('LEDGER_MISSING', 'ledgers.jsonl', 'ledgers.jsonl is empty')
        return {}
    out: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        for idx, line in enumerate(raw_lines):
            rec = S.loads(line)
            if not isinstance(rec, dict) or rec.get('schema') != 'pokezero.a2.ingest_reconciliation.v1':
                f.fail('LEDGER_UNREADABLE', f'ledgers.jsonl[{idx}]', 'bad ledger schema')
                continue
            unit, step = rec.get('unit'), rec.get('step')
            if not isinstance(unit, str) or not unit or not _is_int(step) or step < 0:
                f.fail('LEDGER_UNREADABLE', f'ledgers.jsonl[{idx}]', f'bad unit/step ({unit!r}, {step!r})')
                continue
            key = (unit, step)
            if key in out:
                f.fail('DUPLICATE_LEDGER', f'{unit}/{step}', 'duplicate ledger record')
                continue
            out[key] = rec
    except (OSError, S.SchemaError, ValueError) as exc:
        f.fail('LEDGER_UNREADABLE', 'ledgers.jsonl', str(exc))
        return None
    return out


def _recompute_reconcile_status(captured_canon: str | None, boundary_canon: str | None) -> str:
    if captured_canon is None and boundary_canon is None:
        return 'absent_absent'
    if captured_canon is not None and boundary_canon is None:
        return 'present_absent'
    if captured_canon is None and boundary_canon is not None:
        return 'absent_present'
    return 'matched' if captured_canon == boundary_canon else 'content_diff'


def _check_ledger_record(
    rec: dict[str, Any],
    boundary: dict[str, Any] | None,
    rows_for_step: dict[int, dict[str, Any]],
    f,
) -> dict[int, list[str]]:
    """Independently verify one `ledgers.jsonl` record for both seats. Returns `{seat: effective_codes}`."""
    from . import a2_lower_w as LW

    unit, step = rec['unit'], rec['step']
    where_step = f'{unit}/{step}'
    req_source = rec.get('request_source')
    source_indep = isinstance(req_source, str) and req_source in LW.INDEPENDENT_REQUEST_SOURCES
    if not source_indep or rec.get('source_independent') is not True:
        f.fail('LEDGER_SOURCE_NOT_INDEPENDENT', where_step,
               f'request_source={req_source!r}, source_independent={rec.get("source_independent")!r}')

    seats_list = rec.get('seats')
    if not isinstance(seats_list, list) or len(seats_list) != 2:
        f.fail('LEDGER_UNREADABLE', where_step, 'ledger record requires 2 seat entries')
        return {0: ['LEDGER_UNREADABLE'], 1: ['LEDGER_UNREADABLE']}

    seat_codes_out: dict[int, list[str]] = {}
    top_codes = list(rec.get('codes') or ())
    b_reqs = (boundary.get('requests') or (None, None)) if boundary is not None else (None, None)

    for seat_rec in seats_list:
        if not isinstance(seat_rec, dict) or seat_rec.get('seat') not in (0, 1):
            f.fail('LEDGER_UNREADABLE', where_step, f'invalid seat ledger entry {seat_rec!r}')
            continue
        seat = int(seat_rec['seat'])
        where = f'{unit}/{step}/{seat}'
        eff_codes = list(seat_rec.get('codes') or ())
        if not source_indep and 'REQUEST_SOURCE_NOT_INDEPENDENT' not in eff_codes:
            eff_codes.append('REQUEST_SOURCE_NOT_INDEPENDENT')

        # Cross-check boundary_request_canonical_sha256 against the actual bound boundary request.
        if boundary is not None:
            actual_b_canon = LW.canonical_request_sha256(b_reqs[seat])
            if seat_rec.get('boundary_request_canonical_sha256') != actual_b_canon:
                f.fail('LEDGER_BOUNDARY_REQUEST_MISMATCH', where,
                       f"ledger boundary sha {seat_rec.get('boundary_request_canonical_sha256')!r} != actual {actual_b_canon!r}")
                eff_codes.append('LEDGER_BOUNDARY_REQUEST_MISMATCH')

        # Recompute 4-way status independently (never trust seat_rec['status'] or seat_rec['ok']).
        derived_status = _recompute_reconcile_status(
            seat_rec.get('request_canonical_sha256'),
            seat_rec.get('boundary_request_canonical_sha256'),
        )
        if seat_rec.get('status') != derived_status:
            f.fail('LEDGER_STATUS_MISMATCH', where,
                   f"ledger status {seat_rec.get('status')!r} != derived {derived_status!r}")
            eff_codes.append('LEDGER_STATUS_MISMATCH')
        if derived_status not in ('matched', 'absent_absent'):
            f.fail('LEDGER_REQUEST_MISMATCH', where, f'reconciliation status {derived_status!r}')
            if 'REQUEST_OWNERSHIP_DIFF' not in eff_codes and 'REQUEST_CONTENT_DIFF' not in eff_codes:
                eff_codes.append('REQUEST_CONTENT_DIFF' if derived_status == 'content_diff' else 'REQUEST_OWNERSHIP_DIFF')

        # Recompute correction reconciliation check.
        csum = seat_rec.get('correction_summary') or {}
        obs_c = csum.get('observed') or {}
        rec_c = csum.get('recorded') or {}
        if (seat_rec.get('correction_status') == 'refused'
                or obs_c.get('errors', 0) != rec_c.get('rejected', 0)
                or obs_c.get('correction_requests', 0) != rec_c.get('corrected', 0)
                or obs_c.get('superseded_requests', 0) > max(rec_c.get('corrected', 0), rec_c.get('rejected', 0))):
            f.fail('LEDGER_CORRECTION_UNRECONCILED', where, f'correction_summary={csum!r}')
            eff_codes.append('UNRECONCILED_CORRECTION')

        # Reconstruct expected cumulative captured-stream ingest from seat_rec.
        expected_ingest = {
            'prefix_sha256': seat_rec.get('captured_prefix_sha256'),
            'lines': seat_rec.get('captured_lines'),
            'requests': seat_rec.get('captured_request_count'),
            'request_positions': list(seat_rec.get('captured_request_positions') or ()),
            'source': seat_rec.get('captured_stream_source'),
        }

        # Check seat_rec['readers'] entries and cross-check row['readers'][R]['ingest'].
        row = rows_for_step.get(seat)
        route = row['route'] if row is not None else 'declared'
        active_stream_readers = [r for r in REG.ROUTE_OBLIGATIONS[route]['readers'] if r in ('W', 'P')]

        led_readers = seat_rec.get('readers') or {}
        for rname, rdetail in sorted(led_readers.items()):
            if not isinstance(rdetail, dict) or not rdetail.get('ok') or rdetail.get('codes'):
                f.fail('INGEST_LEDGER_MISMATCH', f'{where}/{rname}',
                       f"ledger reader check failed: codes={rdetail.get('codes') if isinstance(rdetail, dict) else rdetail!r}")
                eff_codes.append(f'INGEST_{rname}_FAIL')

        if row is not None:
            for rname in active_stream_readers:
                actual_ing = row['readers'][rname].get('ingest')
                if actual_ing is not None:
                    r_ok, r_codes, _ = LW._compare_reader_ingest(expected_ingest, actual_ing, rname)
                    if not r_ok:
                        f.fail('INGEST_LEDGER_MISMATCH', f'{where}/{rname}',
                               f'row readers.{rname}.ingest disagrees with captured ledger: {r_codes}')
                        eff_codes.extend(r_codes)
                    if rname in led_readers and isinstance(led_readers[rname], dict):
                        if led_readers[rname].get('actual') != actual_ing:
                            f.fail('INGEST_LEDGER_MISMATCH', f'{where}/{rname}',
                                   'row ingest disagrees with ledgers.jsonl reader actual ingest')
                            eff_codes.append('INGEST_ROW_LEDGER_DISAGREEMENT')

        # Non-empty ledger codes (or ok=False) must FAIL, and can NEVER appear on a COMPARED row!
        raw_nonempty = bool(seat_rec.get('codes')) or seat_rec.get('ok') is not True or bool(eff_codes) or bool(top_codes) or rec.get('ok') is not True
        if raw_nonempty:
            f.fail('LEDGER_CODE_NONEMPTY', where,
                   f"ledger codes={seat_rec.get('codes')!r}, top_codes={top_codes!r}, ok={seat_rec.get('ok')!r}")
            if row is not None and row['class'] == 'COMPARED':
                f.fail('LEDGER_CODE_ON_COMPARED_ROW', where,
                       f"COMPARED row carries non-empty ledger codes {sorted(set(eff_codes + top_codes))}")

        seat_codes_out[seat] = sorted(set(eff_codes + (top_codes if raw_nonempty else [])))

    return seat_codes_out


def _check_ingest_monotonicity(unit_name: str, ordered_rows: list[dict[str, Any]], f) -> None:
    """Verify per-(seat, reader) cumulative ingest ledger invariants across steps."""
    prev: dict[tuple[int, str], dict[str, Any]] = {}
    for row in ordered_rows:
        step, seat = row['step'], row['seat']
        for rname in ('W', 'P'):
            ing = row['readers'][rname].get('ingest')
            if ing is None:
                continue
            where = f'{unit_name}/{step}/{seat}/{rname}'
            positions = ing['request_positions']
            if ing['requests'] != len(positions):
                f.fail('INGEST_POSITIONS_INVALID', where,
                       f"requests={ing['requests']} != len(request_positions)={len(positions)}")
            if any(positions[i] >= positions[i + 1] for i in range(len(positions) - 1)):
                f.fail('INGEST_POSITIONS_INVALID', where, f'non-strictly-increasing positions {positions}')
            if positions and positions[-1] >= ing['lines']:
                f.fail('INGEST_POSITIONS_INVALID', where,
                       f"last request position {positions[-1]} >= lines {ing['lines']}")

            key = (seat, rname)
            p = prev.get(key)
            if p is not None:
                if ing['lines'] < p['lines'] or ing['requests'] < p['requests']:
                    f.fail('INGEST_NON_MONOTONIC', where,
                           f"lines/requests regressed ({p['lines']},{p['requests']}) -> ({ing['lines']},{ing['requests']})")
                p_pos = p['request_positions']
                if positions[:len(p_pos)] != p_pos:
                    f.fail('INGEST_POSITIONS_INVALID', where,
                           f'request_positions {positions} does not extend prior {p_pos}')
                if row['boundary_kind'] == 'PR' and row['sim']['requested'] and ing['requests'] <= p['requests']:
                    f.fail('INGEST_REQUEST_NOT_ADVANCED', where,
                           f"PR row did not advance ingest request count (remained {ing['requests']})")
            elif row['boundary_kind'] == 'PR' and row['sim']['requested'] and ing['requests'] < 1:
                f.fail('INGEST_REQUEST_NOT_ADVANCED', where, 'first PR row has 0 ingested requests')
            prev[key] = ing


def _valid_request_sha256s(req_obj) -> tuple[str | None, ...]:
    """The exact cryptographic sha256(s) of a simulator request object: canonical JSON sha256
    (`a2_lower_w.canonical_request_sha256`) and the runner's `row_v2` canonical-line digest."""
    from .a2_lower_w import canonical_request_sha256
    from . import a2_records as R
    import hashlib
    if req_obj is None:
        return (None,)
    canon = canonical_request_sha256(req_obj)
    runner_sha = hashlib.sha256(
        R.canonical_line(json.dumps(req_obj, sort_keys=True, separators=(',', ':'))).encode('utf-8')
    ).hexdigest()
    return (canon, runner_sha)


def _check_row_stage1(
    row: dict[str, Any],
    boundary: dict[str, Any] | None,
    d_view: dict[str, np.ndarray] | None,
    game: dict[str, Any] | None,
    has_games: bool,
    f,
    *,
    already_flagged_ledger: bool = False,
) -> None:
    """Independently check Stage 1 on one row: sim vs boundary request, Frames disposition, errors,
    advancement, book disposition, prepass consistency, and action mappings."""
    from .a2_records import sim_seat

    where = f"{row['unit']}/{row['step']}/{row['seat']}"
    kind = row['boundary_kind']
    seat = row['seat']
    sim = row['sim']

    # 1. Re-derive sim request facts from bound boundary record.
    if boundary is not None:
        reqs = boundary.get('requests') or (None, None)
        req_obj = reqs[seat]
        s_req, s_wait, s_fs, s_kind = sim_seat(req_obj)
        valid_shas = _valid_request_sha256s(req_obj)
        if (sim['requested'] != s_req or sim['wait'] != s_wait
                or sim['force_switch'] != s_fs or sim['kind'] != s_kind
                or sim['request_sha256'] not in valid_shas):
            f.fail('STAGE1_SIM_MISMATCH', where,
                   f"row sim ({sim['requested']},{sim['wait']},{sim['force_switch']},{sim['kind']},sha={sim['request_sha256']}) "
                   f"!= boundary ({s_req},{s_wait},{s_fs},{s_kind})")

    # 2. Check ledger-prefixed stage1_diffs on a COMPARED row even if ledgers.jsonl wasn't present.
    if (not already_flagged_ledger and row['class'] == 'COMPARED'
            and any(isinstance(d, str) and d.startswith('ingest:') for d in row['stage1_diffs'])):
        f.fail('LEDGER_CODE_ON_COMPARED_ROW', where,
               f"COMPARED row has ingest stage1_diffs={row['stage1_diffs']!r}")

    # 3. Book disposition.
    book = row.get('book')
    if book is not None:
        if book['bad']:
            f.fail('STAGE1_BOOK_BAD', where, f"book.bad=True (status={book['status']!r})")
        if book['status'] == 'EMPTY':
            f.fail('STAGE1_BOOK_EMPTY', where, 'book.status EMPTY is never a valid disposition')
        if book['refused_boundaries'] is not None and book['refused_boundaries'] > 0:
            f.fail('STAGE1_BOOK_REFUSED_BOUNDARIES', where,
                   f"book.refused_boundaries={book['refused_boundaries']}")

    # 4. Prepass consistency.
    prepass = row.get('prepass')
    if prepass is not None:
        if not prepass['view_consistent']:
            f.fail('STAGE1_PREPASS_INCONSISTENT', where, 'prepass.view_consistent is False')
        if prepass['routing'] is not None:
            f.fail('STAGE1_PREPASS_ROUTING_DIFF', where, f"prepass.routing={prepass['routing']!r}")
        if kind == 'PR':
            if sorted(prepass['d_legal']) != sorted(sim['legal']):
                f.fail('STAGE1_LEGAL_SET_MISMATCH', where,
                       f"prepass.d_legal != sim.legal ({len(prepass['d_legal'])} vs {len(sim['legal'])})")
            want_dkind = {'force_switch': ('forced',), 'active': ('ordinary',)}.get(sim['kind'])
            if want_dkind is not None and prepass['d_kind'] not in want_dkind:
                f.fail('STAGE1_REQUEST_KIND_MISMATCH', where,
                       f"prepass.d_kind={prepass['d_kind']!r} incompatible with sim.kind={sim['kind']!r}")

    # 5. Frames disposition & action mappings.
    frames = row.get('frames')
    if kind == 'PR' and frames is not None:
        if not frames['requested']:
            f.fail('STAGE1_FRAMES_DISPOSITION', where, 'PR row has frames.requested=False')
        if frames['errors'] != 0:
            f.fail('STAGE1_FRAMES_ERROR', where, f"frames.errors={frames['errors']}")
        if not frames['policy_valid']:
            f.fail('STAGE1_POLICY_INVALID', where, 'frames.policy_valid=False on PR row')
        if not frames['actor_finite']:
            f.fail('STAGE1_ACTOR_NONFINITE', where, 'frames.actor_finite=False on PR row')
        if not frames['trainable']:
            f.fail('STAGE1_NOT_TRAINABLE', where, 'frames.trainable=False on PR row')
        if frames['rows_emitted'] < 1:
            f.fail('STAGE1_NO_ROW_EMITTED', where, f"frames.rows_emitted={frames['rows_emitted']} on PR row")
        if boundary is not None and isinstance(boundary.get('battle'), dict):
            b_turn = boundary['battle'].get('turn')
            f_turn = frames['turn']
            if _is_int(b_turn):
                valid_turns = (0,) if b_turn == 0 else (b_turn - 1, b_turn)
                if f_turn not in valid_turns:
                    f.fail('STAGE1_TURN_MISMATCH', where,
                           f'frames.turn={f_turn} inconsistent with boundary battle.turn={b_turn}')
        # Action range and legal-mask check.
        action, eng_action = frames['action'], frames['engine_action']
        if not (0 <= action < 9):
            f.fail('STAGE1_ACTION_RANGE', where, f'frames.action={action} outside 0..8')
        if not (0 <= eng_action < 9):
            f.fail('STAGE1_ACTION_RANGE', where, f'frames.engine_action={eng_action} outside 0..8')
        if d_view is not None and 'legal_action_mask' in d_view and 0 <= action < 9:
            mask = np.asarray(d_view['legal_action_mask'])
            if mask.shape == (9,):
                if mask.any():
                    if not bool(mask[action]):
                        f.fail('STAGE1_ACTION_ILLEGAL', where,
                               f'frames.action={action} is illegal in D legal_action_mask')
                elif has_games:
                    f.fail('STAGE1_ACTION_ILLEGAL', where, 'D legal_action_mask is all False on PR row')
    elif kind == 'PW' and frames is not None:
        if frames['requested']:
            f.fail('STAGE1_WAITING_DISPOSITION', where, 'PW row has frames.requested=True')
        if frames['trainable']:
            f.fail('STAGE1_WAITING_DISPOSITION', where, 'PW row has frames.trainable=True')
        if frames['hidden_mask_any']:
            f.fail('STAGE1_WAITING_DISPOSITION', where, 'PW row has frames.hidden_mask_any=True')
        if frames['rows_emitted'] != 0:
            f.fail('STAGE1_WAITING_DISPOSITION', where, f"PW row emitted {frames['rows_emitted']} learner rows")
        if frames['errors'] != 0:
            f.fail('STAGE1_FRAMES_ERROR', where, f"PW row has frames.errors={frames['errors']}")
        if frames['request_refused']:
            f.fail('REQUEST_REFUSED', where, 'PW row has frames.request_refused=True')
        if not frames['advanced']:
            f.fail('NOT_ADVANCED', where, 'PW row has frames.advanced=False')

    # 6. Submitted simulator action format & witness choice reconciliation.
    sub = row.get('submitted_action')
    if sub is not None:
        if not SUBMITTED_ACTION_RE.match(sub):
            f.fail('STAGE1_SUBMITTED_ACTION_INVALID', where, f'malformed submitted_action={sub!r}')
        if game is not None and isinstance(game.get('inputs'), list) and row['step'] < len(game['inputs']):
            entry = game['inputs'][row['step']]
            choices = entry.get('choices') if isinstance(entry, dict) else None
            if isinstance(choices, list) and len(choices) == 2 and choices[seat] != sub:
                f.fail('STAGE1_SUBMITTED_ACTION_MISMATCH', where,
                       f'submitted_action {sub!r} != witness script choice {choices[seat]!r}')


def check_stage1_and_ledgers(
    run_dir: str | Path,
    units: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    boundaries: list[dict[str, Any]],
    findings,
    *,
    require_ledgers: bool = False,
    games_by_unit: dict[str, dict[str, Any]] | None = None,
) -> dict[tuple[str, int, int], list[str]]:
    """Run independent Stage 1 and ledger verification across all units and rows.

    Returns `{(unit, step, seat): ledger_codes}` so downstream eligibility checks know which rows had ledger faults.
    """
    run_dir = Path(run_dir)
    has_any_ingest = any(
        r['readers'][rn].get('ingest') is not None
        for r in rows for rn in ('W', 'P')
    )
    ledgers = _load_ledgers(run_dir, findings, require_ledgers=require_ledgers or has_any_ingest)

    bounds = {(b['case'], b['step']): b for b in boundaries}
    rows_by_unit: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        rows_by_unit.setdefault(r['unit'], []).append(r)

    ledgers_by_coord: dict[tuple[str, int, int], list[str]] = {}
    unit_steps = {u['unit']: u['request_steps'] for u in units}

    if ledgers is not None and (ledgers or require_ledgers or has_any_ingest):
        expected_ledger_steps = {
            (u['unit'], s) for u in units for s in range(u['request_steps'])
        }
        seen_ledger_steps = set(ledgers.keys())
        for missing in sorted(expected_ledger_steps - seen_ledger_steps):
            findings.fail('LEDGER_MISSING_STEP', f'{missing[0]}/{missing[1]}',
                          'missing boundary reconciliation record in ledgers.jsonl')
        for extra in sorted(seen_ledger_steps - expected_ledger_steps):
            # Allow an optional terminal-step ledger if within 0..request_steps.
            if extra[0] not in unit_steps or extra[1] != unit_steps[extra[0]]:
                findings.fail('LEDGER_UNEXPECTED_STEP', f'{extra[0]}/{extra[1]}',
                              'unexpected (unit, step) in ledgers.jsonl')

        rows_by_step: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}
        for r in rows:
            rows_by_step.setdefault((r['unit'], r['step']), {})[r['seat']] = r

        for (uname, step), rec in sorted(ledgers.items()):
            seat_codes = _check_ledger_record(
                rec, bounds.get((uname, step)), rows_by_step.get((uname, step), {}), findings
            )
            for seat, codes in seat_codes.items():
                if codes:
                    ledgers_by_coord[(uname, step, seat)] = codes

    has_games = bool(games_by_unit)
    for u in units:
        uname = u['unit']
        urows = sorted(rows_by_unit.get(uname, ()), key=lambda r: (r['step'], r['seat']))
        _check_ingest_monotonicity(uname, urows, findings)
        shard_path = (run_dir / 'd_shards' / u['shard']) if u.get('shard') else None
        shard = None
        if shard_path is not None and shard_path.is_file():
            shard = np.load(shard_path, allow_pickle=False)
        try:
            game = None if games_by_unit is None else games_by_unit.get(uname)
            for r in urows:
                d_view = None
                if shard is not None and r['boundary_kind'] == 'PR':
                    prefix = f"{r['step']}/{r['seat']}/d/"
                    keys = [k for k in shard.files if k.startswith(prefix)]
                    if keys:
                        d_view = {k[len(prefix):]: shard[k] for k in keys}
                _check_row_stage1(
                    r, bounds.get((uname, r['step'])), d_view, game, has_games, findings,
                    already_flagged_ledger=bool(ledgers_by_coord.get((uname, r['step'], r['seat']))),
                )
        finally:
            if shard is not None:
                shard.close()

    return ledgers_by_coord


# ---------------------------------------------------------------------------------------------------------------
# 4. Dense comparison coverage & strict anchor value checks (ER §6, §9, §12).

def check_view_coverage_and_semantics(
    row: dict[str, Any],
    d: dict[str, np.ndarray] | None,
    w: dict[str, np.ndarray] | None,
    p: dict[str, np.ndarray] | None,
    lawdep,
    findings,
) -> bool:
    """Verify exact expected shapes, dtypes, finite values, dense cell counts, and no DW exclusion.

    Returns True iff the views have exact expected shapes/dtypes so production comparators can run safely.
    Catches an omitted cell even when every family name is kept (`COMPARISON_CELL_OMITTED`).
    """
    route = row['route']
    where = f"{row['unit']}/{row['step']}/{row['seat']}"
    ok = True

    def _check_one(view: dict[str, np.ndarray] | None, expected_shapes, label: str) -> bool:
        nonlocal ok
        if view is None:
            return False
        local_ok = True
        for field, want_shape in expected_shapes.items():
            if field not in view:
                findings.fail('COMPARISON_CELL_OMITTED', f'{where}/{label}/{field}',
                              f'missing view family {field}')
                ok = local_ok = False
                continue
            arr = np.asarray(view[field])
            if arr.shape != want_shape:
                findings.fail('COMPARISON_CELL_OMITTED', f'{where}/{label}/{field}',
                              f'shape {arr.shape} != expected {want_shape} (omitted or altered cells)')
                ok = local_ok = False
            want_dtype = np.dtype(S.VIEW_DTYPES[field])
            if arr.dtype != want_dtype:
                findings.fail('VIEW_DTYPE_INVALID', f'{where}/{label}/{field}',
                              f'dtype {arr.dtype} != expected {want_dtype}')
                ok = local_ok = False
            if field == 'numeric_features' and not np.isfinite(arr).all():
                findings.fail('VIEW_NON_FINITE', f'{where}/{label}/{field}', 'non-finite float in numeric_features')
                ok = local_ok = False
        return local_ok

    if d is not None:
        _check_one(d, DW_EXPECTED_SHAPES, 'D')
    if w is not None and route in ('declared', 'literal_L3', 'custom_P'):
        _check_one(w, DW_EXPECTED_SHAPES, 'W')
    if p is not None and route in ('declared', 'custom_P'):
        _check_one(p, PW_EXPECTED_SHAPES, 'P')

    # DW NEVER receives P's exclusions (Design v2 §6; ER §6).
    dw_rec = row.get('dw')
    if d is not None and w is not None and route in ('declared', 'literal_L3') and dw_rec is not None:
        if dw_rec.get('excluded', 0) != 0:
            findings.fail('DW_EXCLUSION_FORBIDDEN', where,
                          f"DW comparison has excluded={dw_rec['excluded']} (DW allows 0 exclusions)")
        if dw_rec['n_diffs'] == 0 and dw_rec['diffs']:
            findings.fail('COMPARISON_ARITHMETIC_MISMATCH', where, 'DW n_diffs=0 with non-empty diffs')
        if dw_rec['n_diffs'] > 0 and not dw_rec['diffs']:
            findings.fail('COMPARISON_ARITHMETIC_MISMATCH', where, f"DW n_diffs={dw_rec['n_diffs']} with empty diffs")

    pw_rec = row.get('pw')
    if p is not None and route in ('declared', 'custom_P') and pw_rec is not None:
        if pw_rec['n_diffs'] == 0 and pw_rec['diffs']:
            findings.fail('COMPARISON_ARITHMETIC_MISMATCH', where, 'PW n_diffs=0 with non-empty diffs')
        if pw_rec['n_diffs'] > 0 and not pw_rec['diffs']:
            findings.fail('COMPARISON_ARITHMETIC_MISMATCH', where, f"PW n_diffs={pw_rec['n_diffs']} with empty diffs")

    return ok


def _anchor_coord_key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r.get('case'),
        r.get('step'),
        r.get('observer'),
        r.get('side'),
        r.get('physical'),
        r.get('anchor'),
        r.get('key'),
    )


def _anchor_readers_present(r: dict[str, Any]) -> list[str]:
    return [rn for rn in ('D', 'W', 'P') if rn in r]


def check_anchors_strict(
    recomputed: list[dict[str, Any]],
    written: list[dict[str, Any]],
    findings,
) -> None:
    """Coordinate-joined strict check of written vs independently replayed anchors (ER §3, §9, §12).

    Emits exact codes for altered anchor values with `status='ok'`, false-ok statuses, null/missing reader
    values on `status='ok'`, and altered expected truth, and tags standing gaps from `a2_anchors.STANDING_GAPS`.
    """
    from . import a2_anchors

    rec_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in recomputed:
        if r.get('schema') == 'pokezero.a2.anchor.v1':
            rec_by_key[_anchor_coord_key(r)] = r

    for w in written:
        if w.get('schema') != 'pokezero.a2.anchor.v1':
            continue
        k = _anchor_coord_key(w)
        where = f"{w.get('case')}/{w.get('step')}/{w.get('observer')}/{w.get('anchor')}/{w.get('key')}"
        w_status = w.get('status')
        gaps = a2_anchors.standing_gaps_for_anchor(w)
        gap_tag = f" [standing_gaps={','.join(gaps)}]" if gaps else ''

        # Null/missing reader values on status='ok' can never pass (First-Pass P0).
        if w_status == 'ok':
            present_readers = _anchor_readers_present(w)
            if not present_readers or any(w.get(rn) is None for rn in present_readers):
                findings.fail('ANCHOR_VALUE_MISSING', where,
                              f'status=ok with missing/null reader value (readers={present_readers}){gap_tag}')

        r = rec_by_key.get(k)
        if r is None:
            continue

        if w_status == 'ok' and r.get('status') != 'ok':
            findings.fail('ANCHOR_STATUS_FALSE_OK', where,
                          f"written status='ok' but recomputed status={r.get('status')!r} "
                          f"(failed={r.get('failed')!r}, reason={r.get('reason')!r}){gap_tag}")

        if w.get('expected') != r.get('expected'):
            findings.fail('ANCHOR_EXPECTED_MISMATCH', where,
                          f"written expected {w.get('expected')!r} != recomputed {r.get('expected')!r}{gap_tag}")

        for rn in ('D', 'W', 'P'):
            if (rn in w or rn in r) and w.get(rn) != r.get(rn):
                findings.fail('ANCHOR_VALUE_MISMATCH', f'{where}/{rn}',
                              f"written {rn}={w.get(rn)!r} != recomputed {r.get(rn)!r} (written status={w_status!r}){gap_tag}")


# ---------------------------------------------------------------------------------------------------------------
# 5. Recomputed activations & hazards from rebuilt views over the eligible clean population only (ER §6, §9).

def _is_clean_run(run_doc: dict[str, Any]) -> bool:
    if run_doc.get('fault') is not None or run_doc.get('corrupt') is not None:
        return False
    if run_doc.get('kind') in REG.CONTROL_KINDS:
        return False
    return True


def _eligible_clean_unit(u: dict[str, Any]) -> bool:
    if u['unit_kind'] in REG.CONTROL_KINDS:
        return False
    if u.get('harness_error') is not None:
        return False
    if u['status'] in BRIDGE_FATAL_STATUSES or u['status'] in WITNESS_FATAL_STATUSES:
        return False
    return True


def _token_role(token: int) -> str:
    from . import a2_manifest as M
    for role, (lo, hi) in M.TOKENS.items():
        if lo <= token < hi:
            return role
    raise ValueError(f'token out of range: {token}')


def _activation_key(reader: str, token: int, kind: str, column: int) -> str:
    return f'{reader}|{token}:{kind}:{column}'


def _parse_activation_key(key: str) -> tuple[str, int, str, int] | None:
    try:
        reader, rest = key.split('|', 1)
        tok_s, kind, col_s = rest.split(':', 2)
        return reader, int(tok_s), kind, int(col_s)
    except (ValueError, AttributeError):
        return None


def _rebuilt_views_for_row(shard, row: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Rebuild D, W, and P views from `shard` for one compared row, verifying view digests."""
    route = row['route']
    step, seat = row['step'], row['seat']
    prefix = f'{step}/{seat}/'

    def take(sub):
        p = prefix + sub
        return {k[len(p):]: shard[k] for k in shard.files if k.startswith(p)}

    out: dict[str, dict[str, np.ndarray]] = {}
    d = take('d/')
    if not d or S.view_digest(d, 29) != row['readers']['D']['sha256']:
        return out
    out['D'] = d
    if route == 'guard_d_only':
        return out
    w_delta = take('w/')
    if w_delta and row['readers']['W']['present'] and row['readers']['W']['sha256']:
        try:
            out['W'] = S.decode_delta(d, w_delta, 29, row['readers']['W']['sha256'])
        except (KeyError, S.SchemaError):
            pass
    if route in ('declared', 'custom_P'):
        p_delta = take('p/')
        if p_delta and row['readers']['P']['present'] and row['readers']['P']['sha256']:
            try:
                out['P'] = S.decode_delta(d, p_delta, 23, row['readers']['P']['sha256'])
            except (KeyError, S.SchemaError):
                pass
    return out


def recompute_activations_and_hazards(
    run_dir: str | Path,
    units: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    boundaries: list[dict[str, Any]],
    run_doc: dict[str, Any],
    manifest_path: str | Path,
    findings,
    *,
    ledgers_by_coord: dict[tuple[str, int, int], list[str]] | None = None,
) -> dict[str, Any]:
    """Recompute first activations (full 6-tuple identity + actual values) and hazards (cells 117/118 +
    discriminating Levitate) from the rebuilt views over the eligible clean population only, and verify
    `coverage.json`, `run.json['first_activation']`, and `run.json['hazard_activation']` when present."""
    from . import a2_manifest as M
    from .observation_parity_gate import discriminating_levitate, manifest_defaults

    run_dir = Path(run_dir)
    manifest = M.load(manifest_path)
    defaults = manifest_defaults(manifest)
    ledgers_by_coord = ledgers_by_coord or {}
    clean_run = _is_clean_run(run_doc)

    bounds = {(b['case'], b['step']): b for b in boundaries}
    rows_by_unit: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        rows_by_unit.setdefault(r['unit'], []).append(r)

    # Accumulate per-(unit, seat) cumulative owner_lines history for discriminating_levitate.
    history_by_unit_seat: dict[tuple[str, int, int], list[str]] = {}
    bounds_by_unit: dict[str, list[dict[str, Any]]] = {}
    for b in boundaries:
        bounds_by_unit.setdefault(b['case'], []).append(b)
    for uname, blist in bounds_by_unit.items():
        cum = [[], []]
        for b in sorted(blist, key=lambda x: x['step']):
            ol = b.get('owner_lines') or ([], [])
            for seat in (0, 1):
                if seat < len(ol) and isinstance(ol[seat], list):
                    cum[seat] = cum[seat] + list(ol[seat])
                history_by_unit_seat[(uname, b['step'], seat)] = list(cum[seat])

    eligible_coords: set[tuple[str, int, int]] = set()
    # Full view cache of eligible clean compared PR rows for activation value verification:
    # (unit, step, seat) -> {reader: view_dict}
    eligible_views: dict[tuple[str, int, int], dict[str, dict[str, np.ndarray]]] = {}
    first_activations: dict[str, dict[str, Any]] = {}
    # Hazard accumulators.
    hazard_compared = 0
    hazard_p_compared = 0
    hazard_nonzero = {r: {name: 0 for name in HAZARD_CELLS} for r in ('D', 'W', 'P')}
    hazard_values: list[dict[str, Any]] = []
    hazard_disc_decisions = 0
    hazard_disc_dw = 0
    hazard_disc_cells: dict[str, dict[str, Any]] = {}

    for u in units:
        uname = u['unit']
        if not clean_run or not _eligible_clean_unit(u):
            continue
        shard_path = (run_dir / 'd_shards' / u['shard']) if u.get('shard') else None
        if shard_path is None or not shard_path.is_file():
            continue
        urows = sorted(rows_by_unit.get(uname, ()), key=lambda r: (r['step'], r['seat']))
        with np.load(shard_path, allow_pickle=False) as shard:
            for r in urows:
                step, seat = r['step'], r['seat']
                coord = (uname, step, seat)
                # Strict eligibility: PR, COMPARED, clean Stage 1, no ledger codes.
                if (r['boundary_kind'] != 'PR' or r['class'] != 'COMPARED'
                        or r['stage1_diffs'] or ledgers_by_coord.get(coord)):
                    continue
                route = r['route']
                allowed_readers = REG.ROUTE_OBLIGATIONS[route]['readers']
                views = _rebuilt_views_for_row(shard, r)
                # Restrict to route readers (e.g. guard_d_only -> D only; literal_L3 -> D, W).
                views = {rn: v for rn, v in views.items() if rn in allowed_readers}
                if not views:
                    continue
                eligible_coords.add(coord)
                eligible_views[coord] = views

                # 1. Recompute first activations with full (case, step, seat, reader, family, cell, value) identity.
                for reader in ('D', 'W', 'P'):
                    view = views.get(reader)
                    if view is None:
                        continue
                    r_defaults = defaults[reader]
                    for kind, field in (('numeric', 'numeric_features'), ('categorical', 'categorical_ids')):
                        arr = np.asarray(view[field])
                        base = r_defaults[kind][:arr.shape[0]]
                        if arr.shape != base.shape:
                            continue
                        for token, col in zip(*np.nonzero(arr != base)):
                            tok_i, col_i = int(token), int(col)
                            akey = _activation_key(reader, tok_i, kind, col_i)
                            if akey not in first_activations:
                                val = float(arr[tok_i, col_i]) if kind == 'numeric' else int(arr[tok_i, col_i])
                                dval = float(base[tok_i, col_i]) if kind == 'numeric' else int(base[tok_i, col_i])
                                first_activations[akey] = {
                                    'case': uname,
                                    'step': step,
                                    'seat': seat,
                                    'reader': reader,
                                    'family': field,
                                    'role': _token_role(tok_i),
                                    'kind': kind,
                                    'token': tok_i,
                                    'column': col_i,
                                    'cell': f'{tok_i}:{kind}:{col_i}',
                                    'value': val,
                                    'default': dval,
                                }

                # 2. Recompute hazards (cells 117 & 118) from actual rebuilt views and bound boundaries.
                if 'D' in views and 'W' in views:
                    hazard_compared += 1
                    row_hvals: dict[str, dict[str, float]] = {}
                    for reader in ('D', 'W', 'P'):
                        view = views.get(reader)
                        if view is None:
                            continue
                        if reader == 'P':
                            hazard_p_compared += 1
                        num = np.asarray(view['numeric_features'])
                        if num.ndim != 2 or num.shape[0] < 1 or num.shape[1] <= 118:
                            continue
                        row_hvals[reader] = {}
                        for hname, col in HAZARD_CELLS.items():
                            v = float(num[0, col])
                            if not np.isfinite(v):
                                findings.fail('HAZARD_NON_FINITE', f'{uname}/{step}/{seat}/{reader}',
                                              f'{hname} (col {col}) is non-finite: {v}')
                                continue
                            row_hvals[reader][hname] = v
                            if v != 0.0:
                                hazard_nonzero[reader][hname] += 1
                    hazard_values.append({
                        'case': uname, 'step': step, 'seat': seat, 'values': row_hvals,
                    })

                    b = bounds.get((uname, step))
                    if b is not None and isinstance(b.get('battle'), dict):
                        disc = discriminating_levitate(b['battle'], seat, history_by_unit_seat.get(coord, []))
                        disc_cols = [col for col in HAZARD_CELLS.values() if disc.get(col)]
                        if disc_cols:
                            hazard_disc_decisions += 1
                            d_num = np.asarray(views['D']['numeric_features'])
                            w_num = np.asarray(views['W']['numeric_features'])
                            any_dw_diff = False
                            for hname, col in HAZARD_CELLS.items():
                                if not disc.get(col):
                                    continue
                                differs = (d_num.shape[1] > col and w_num.shape[1] > col
                                           and float(d_num[0, col]) != float(w_num[0, col]))
                                any_dw_diff = any_dw_diff or differs
                                entry = hazard_disc_cells.setdefault(
                                    hname, {'decisions': 0, 'dw_differences': 0, 'records': []}
                                )
                                entry['decisions'] += 1
                                entry['dw_differences'] += int(differs)
                                entry['records'].append({
                                    'case': uname, 'step': step, 'seat': seat,
                                    'members': disc[col],
                                    'values': {rn: row_hvals[rn][hname] for rn in row_hvals if hname in row_hvals[rn]},
                                })
                            hazard_disc_dw += int(any_dw_diff)

    # 3. Cross-check coverage.json and run.json['first_activation'] against recomputed activations.
    cov_path = run_dir / 'coverage.json'
    cov_map: dict[str, dict[str, Any]] | None = None
    if cov_path.is_file():
        try:
            cov_doc = S.loads(cov_path.read_text(encoding='utf-8'))
            if not isinstance(cov_doc, dict) or cov_doc.get('schema') != 'pokezero.a2.coverage.v1' \
                    or not isinstance(cov_doc.get('activations'), list):
                findings.fail('ACTIVATION_UNREADABLE', 'coverage.json', 'invalid pokezero.a2.coverage.v1 schema')
            else:
                cov_map = {}
                for idx, entry in enumerate(cov_doc['activations']):
                    if not isinstance(entry, dict):
                        findings.fail('ACTIVATION_UNREADABLE', f'coverage.json[{idx}]', 'object required')
                        continue
                    akey = _activation_key(
                        entry.get('reader', ''), entry.get('token', -1),
                        entry.get('kind', ''), entry.get('column', -1),
                    )
                    if akey in cov_map:
                        findings.fail('ACTIVATION_UNREADABLE', f'coverage.json[{idx}]', f'duplicate key {akey}')
                        continue
                    cov_map[akey] = entry
        except (OSError, S.SchemaError, ValueError) as exc:
            findings.fail('ACTIVATION_UNREADABLE', 'coverage.json', str(exc))

    run_fa = run_doc.get('first_activation')
    if run_fa is not None and not isinstance(run_fa, dict):
        findings.fail('ACTIVATION_UNREADABLE', 'run.json.first_activation', 'mapping required')
        run_fa = None

    if cov_map is not None and run_fa is not None:
        cov_coords = {
            k: [v['case'], v['step']] + ([v['seat']] if 'seat' in v else [])
            for k, v in cov_map.items()
        }
        if cov_coords != run_fa:
            findings.fail('ACTIVATION_SUMMARY_DISAGREEMENT', 'coverage.json',
                          'coverage.json activations disagree with run.json first_activation')

    def _verify_claimed_activations(claimed: dict[str, dict[str, Any]], source_label: str) -> None:
        # Check every claimed activation against eligible coordinates and rebuilt views!
        ineligible_n = 0
        for akey, entry in sorted(claimed.items()):
            parsed_k = _parse_activation_key(akey)
            if parsed_k is None:
                findings.fail('ACTIVATION_UNREADABLE', f'{source_label}:{akey}', 'malformed activation key')
                continue
            reader, tok, kind, col = parsed_k
            case, step, seat = entry.get('case'), entry.get('step'), entry.get('seat')
            where_a = f'{source_label}:{akey}'
            if not isinstance(case, str) or not _is_int(step) or (seat is not None and seat not in (0, 1)):
                findings.fail('ACTIVATION_UNREADABLE', where_a, f'invalid coordinate {(case, step, seat)!r}')
                continue

            # Determine exact seat coordinate(s) in eligible_coords.
            if seat is None:
                matching_coords = [c for c in ((case, step, 0), (case, step, 1)) if c in eligible_coords]
            else:
                matching_coords = [(case, step, seat)] if (case, step, seat) in eligible_coords else []

            if not matching_coords:
                if ineligible_n < 20:
                    findings.fail('ACTIVATION_INELIGIBLE_COORDINATE', where_a,
                                  f'claimed coordinate {(case, step, seat)!r} is not an eligible clean compared PR row')
                ineligible_n += 1
                continue

            # Verify the actual rebuilt view value at the claimed coordinate is non-default (and matches 'value' if given)!
            field = 'numeric_features' if kind == 'numeric' else 'categorical_ids'
            r_def = defaults[reader][kind]
            active_here = False
            actual_val = None
            default_val = None
            for coord in matching_coords:
                view = eligible_views[coord].get(reader)
                if view is None:
                    continue
                arr = np.asarray(view[field])
                if 0 <= tok < arr.shape[0] and 0 <= col < arr.shape[1]:
                    v = float(arr[tok, col]) if kind == 'numeric' else int(arr[tok, col])
                    dv = float(r_def[tok, col]) if kind == 'numeric' else int(r_def[tok, col])
                    actual_val, default_val = v, dv
                    if v != dv:
                        active_here = True
                        break

            if not active_here:
                findings.fail('ACTIVATION_VALUE_DEFAULT', where_a,
                              f'rebuilt view at claimed coordinate {(case, step, seat)!r} equals default {default_val!r}')
                continue

            if 'value' in entry and entry['value'] != actual_val:
                findings.fail('ACTIVATION_VALUE_MISMATCH', where_a,
                              f"claimed value {entry['value']!r} != rebuilt view value {actual_val!r}")

            recomp = first_activations.get(akey)
            if recomp is None:
                findings.fail('ACTIVATION_UNSUPPORTED', where_a, 'cell never active in eligible rebuilt views')
            else:
                want_coord = (recomp['case'], recomp['step'], recomp['seat'])
                got_coord = (case, step, seat) if seat is not None else (case, step, recomp['seat'])
                if got_coord != want_coord:
                    findings.fail('ACTIVATION_COORDINATE_MISMATCH', where_a,
                                  f'claimed first coordinate {got_coord} != recomputed {want_coord}')

        for missing_k in sorted(set(first_activations) - set(claimed))[:20]:
            rec = first_activations[missing_k]
            findings.fail('ACTIVATION_MISSING', f'{source_label}:{missing_k}',
                          f"active cell missing from {source_label} (first at {rec['case']}/{rec['step']}/{rec['seat']}={rec['value']})")

    if cov_map is not None:
        _verify_claimed_activations(cov_map, 'coverage.json')
    elif run_fa is not None:
        normalized_fa = {}
        for k, v in run_fa.items():
            if isinstance(v, list) and len(v) in (2, 3):
                normalized_fa[k] = {'case': v[0], 'step': v[1], **({'seat': v[2]} if len(v) == 3 else {})}
            else:
                findings.fail('ACTIVATION_UNREADABLE', f'run.json.first_activation:{k}', f'bad entry {v!r}')
        _verify_claimed_activations(normalized_fa, 'run.json.first_activation')

    # 4. Cross-check run.json['hazard_activation'] against recomputed hazards.
    run_haz = run_doc.get('hazard_activation')
    if isinstance(run_haz, dict):
        if run_haz.get('compared_decisions') != hazard_compared:
            findings.fail('HAZARD_SUMMARY_MISMATCH', 'run.json.hazard_activation.compared_decisions',
                          f"recorded {run_haz.get('compared_decisions')!r} != recomputed {hazard_compared}")
        if run_haz.get('p_compared_decisions') != hazard_p_compared:
            findings.fail('HAZARD_SUMMARY_MISMATCH', 'run.json.hazard_activation.p_compared_decisions',
                          f"recorded {run_haz.get('p_compared_decisions')!r} != recomputed {hazard_p_compared}")
        rec_nz = run_haz.get('nonzero')
        if rec_nz != hazard_nonzero:
            findings.fail('HAZARD_VALUE_MISMATCH', 'run.json.hazard_activation.nonzero',
                          f'recorded nonzero {rec_nz!r} != recomputed {hazard_nonzero!r}')
        rec_disc = run_haz.get('discriminating')
        if isinstance(rec_disc, dict):
            if rec_disc.get('decisions') != hazard_disc_decisions:
                findings.fail('HAZARD_DISCRIMINATING_MISMATCH', 'run.json.hazard_activation.discriminating.decisions',
                              f"recorded {rec_disc.get('decisions')!r} != recomputed {hazard_disc_decisions}")
            if rec_disc.get('dw_differences') != hazard_disc_dw:
                findings.fail('HAZARD_DISCRIMINATING_MISMATCH', 'run.json.hazard_activation.discriminating.dw_differences',
                              f"recorded {rec_disc.get('dw_differences')!r} != recomputed {hazard_disc_dw}")
            rec_cells = rec_disc.get('cells') or {}
            for hname, hinfo in rec_cells.items():
                if not isinstance(hinfo, dict):
                    continue
                recomp_c = hazard_disc_cells.get(hname, {'decisions': 0, 'dw_differences': 0, 'records': []})
                if hinfo.get('decisions') != recomp_c['decisions']:
                    findings.fail('HAZARD_DISCRIMINATING_MISMATCH', f'hazard_activation.discriminating.{hname}',
                                  f"recorded decisions {hinfo.get('decisions')!r} != recomputed {recomp_c['decisions']}")
                recomp_by_coord = {(x['case'], x['step'], x['seat']): x['values'] for x in recomp_c['records']}
                for sample in hinfo.get('first') or ():
                    sc = (sample.get('case'), sample.get('step'), sample.get('seat'))
                    if sc not in recomp_by_coord:
                        findings.fail('HAZARD_DISCRIMINATING_MISMATCH', f'hazard_activation.{hname}:{sc}',
                                      'recorded discriminating coordinate is not a recomputed discriminating decision')
                    elif sample.get('values') != recomp_by_coord[sc]:
                        findings.fail('HAZARD_VALUE_MISMATCH', f'hazard_activation.{hname}:{sc}',
                                      f"recorded values {sample.get('values')!r} != rebuilt {recomp_by_coord[sc]!r}")

    return {
        'eligible_coords': sorted(eligible_coords),
        'eligible_views': eligible_views,
        'first_activations': first_activations,
        'hazards': {
            'compared_decisions': hazard_compared,
            'p_compared_decisions': hazard_p_compared,
            'nonzero': hazard_nonzero,
            'values': hazard_values,
            'discriminating': {
                'decisions': hazard_disc_decisions,
                'dw_differences': hazard_disc_dw,
                'cells': hazard_disc_cells,
            },
        },
    }


# ---------------------------------------------------------------------------------------------------------------
# 6. Directed floors bound to their required discriminating observation (ER §9).

def _match_value_predicate(val: float | int, spec: dict[str, Any], default_val: float | int) -> bool:
    pred = spec.get('predicate', 'non_default')
    if pred == 'non_default':
        return val != default_val
    if pred == 'nonzero':
        return val != 0
    if pred == 'positive':
        return val > 0
    if pred == 'eq':
        return val == spec['expected']
    if pred == 'ge':
        return val >= spec['min_value']
    return False


def check_directed_floors(
    floors: list[dict[str, Any]],
    *,
    derived: dict[str, Any],
    units: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    recomputed_anchors: list[dict[str, Any]],
    run_doc: dict[str, Any],
    findings,
) -> dict[str, dict[str, Any]]:
    """Verify every directed floor against its REQUIRED DISCRIMINATING OBSERVATION from the eligible clean
    population only — never satisfied by a merely clean compared decision in that case."""
    clean_run = _is_clean_run(run_doc)
    eligible_set = set(derived.get('eligible_coords') or ())
    eligible_views = derived.get('eligible_views') or {}
    row_by_coord = {(r['unit'], r['step'], r['seat']): r for r in rows}
    unit_by_name = {u['unit']: u for u in units}
    results: dict[str, dict[str, Any]] = {}

    for spec in floors:
        fid = str(spec.get('floor_id') or spec.get('id') or 'unnamed_floor')
        fkind = spec.get('kind')
        min_dec = int(spec.get('min_decisions', 1))
        if min_dec < 1:
            findings.fail('DIRECTED_FLOOR_EMPTY_SPEC', fid, f'min_decisions={min_dec} < 1')
            continue
        if not clean_run:
            findings.fail('DIRECTED_FLOOR_INELIGIBLE_CREDIT', fid,
                          'control/corrupted run cannot satisfy any directed floor')
            results[fid] = {'met': False, 'count': 0, 'min_decisions': min_dec}
            continue

        target_cases = set(spec['cases']) if spec.get('cases') is not None else None
        req_readers = tuple(spec.get('readers') or ('D', 'W', 'P'))
        req_step = spec.get('step')
        req_seat = spec.get('seat')

        if fkind == 'cell_activation':
            tok = spec.get('token')
            role = spec.get('role')
            ckind = spec.get('cell_kind', 'numeric')
            col = spec.get('column')
            if (tok is None and role is None) or col is None or ckind not in ('numeric', 'categorical'):
                findings.fail('DIRECTED_FLOOR_EMPTY_SPEC', fid, 'cell_activation requires token/role, cell_kind, column')
                continue
            from . import a2_manifest as M
            tokens = (int(tok),) if tok is not None else tuple(range(*M.TOKENS[role]))
            field = 'numeric_features' if ckind == 'numeric' else 'categorical_ids'
            default_val = spec.get('default', 0.0 if ckind == 'numeric' else 0)
            hits = []
            for coord in sorted(eligible_set):
                u, s, seat = coord
                if target_cases is not None and u not in target_cases:
                    continue
                if req_step is not None and s != req_step:
                    continue
                if req_seat is not None and seat != req_seat:
                    continue
                row = row_by_coord[coord]
                # guard_d_only never grants W or P credit!
                if row['route'] == 'guard_d_only' and any(rn in ('W', 'P') for rn in req_readers):
                    continue
                views = eligible_views.get(coord) or {}
                if not all(rn in views for rn in req_readers):
                    continue
                matched_tok = None
                for t in tokens:
                    if all(
                        t < np.asarray(views[rn][field]).shape[0]
                        and col < np.asarray(views[rn][field]).shape[1]
                        and _match_value_predicate(
                            float(np.asarray(views[rn][field])[t, col]) if ckind == 'numeric'
                            else int(np.asarray(views[rn][field])[t, col]),
                            spec, default_val,
                        )
                        for rn in req_readers
                    ):
                        matched_tok = t
                        break
                if matched_tok is not None:
                    hits.append({'case': u, 'step': s, 'seat': seat, 'token': matched_tok})
            met = len(hits) >= min_dec
            if not met:
                findings.fail('DIRECTED_FLOOR_UNMET', fid,
                              f'cell_activation discriminating observations={len(hits)} < {min_dec}')
            results[fid] = {'met': met, 'count': len(hits), 'min_decisions': min_dec, 'hits': hits[:10]}

        elif fkind == 'hazard_discriminating':
            cell_name = spec.get('cell_name')  # 'SELF_HAZARD_EXPECTED', 'OPP_HAZARD_EXPECTED', or None (either)
            haz_disc = (derived.get('hazards') or {}).get('discriminating') or {}
            if cell_name is not None:
                entry = (haz_disc.get('cells') or {}).get(cell_name) or {'decisions': 0, 'dw_differences': 0, 'records': []}
                recs = [x for x in entry['records'] if target_cases is None or x['case'] in target_cases]
                count = len(recs)
                dw_diff = entry['dw_differences']
            else:
                all_recs = [
                    x for c in (haz_disc.get('cells') or {}).values() for x in c['records']
                    if target_cases is None or x['case'] in target_cases
                ]
                count = len({(x['case'], x['step'], x['seat']) for x in all_recs})
                dw_diff = haz_disc.get('dw_differences', 0)
            met = count >= min_dec and dw_diff == 0
            if not met:
                findings.fail('DIRECTED_FLOOR_UNMET', fid,
                              f'hazard_discriminating count={count} (need >= {min_dec}), dw_differences={dw_diff}')
            results[fid] = {'met': met, 'count': count, 'dw_differences': dw_diff, 'min_decisions': min_dec}

        elif fkind == 'anchor_observation':
            anchor_name = spec.get('anchor')
            if not isinstance(anchor_name, str) or not anchor_name:
                findings.fail('DIRECTED_FLOOR_EMPTY_SPEC', fid, 'anchor_observation requires anchor name')
                continue
            allow_carry = bool(spec.get('allow_carry_only', False))
            want_key = spec.get('key')
            want_role = spec.get('role')
            want_expected = spec.get('expected')
            hits = []
            for a in recomputed_anchors:
                if a.get('schema') != 'pokezero.a2.anchor.v1' or a.get('status') != 'ok':
                    continue
                if a.get('anchor') != anchor_name and not str(a.get('anchor', '')).startswith(anchor_name + '.'):
                    continue
                u, s, obs = a.get('case'), a.get('step'), a.get('observer')
                if target_cases is not None and u not in target_cases:
                    continue
                if req_step is not None and s != req_step:
                    continue
                if req_seat is not None and obs != req_seat:
                    continue
                if want_key is not None and a.get('key') != want_key:
                    continue
                if want_role is not None and a.get('role') != want_role:
                    continue
                coord = (u, s, obs)
                if not allow_carry and coord not in eligible_set:
                    continue
                if allow_carry:
                    u_rec = unit_by_name.get(u)
                    if u_rec is None or not _eligible_clean_unit(u_rec):
                        continue
                if not all(a.get(rn) is not None for rn in req_readers):
                    continue
                if want_expected is not None and a.get('expected') != want_expected:
                    continue
                hits.append({'case': u, 'step': s, 'seat': obs, 'anchor': a.get('anchor'), 'key': a.get('key')})
            met = len(hits) >= min_dec
            if not met:
                findings.fail('DIRECTED_FLOOR_UNMET', fid,
                              f'anchor_observation {anchor_name!r} count={len(hits)} < {min_dec}')
            results[fid] = {'met': met, 'count': len(hits), 'min_decisions': min_dec, 'hits': hits[:10]}

        elif fkind == 'expect_coordinate':
            facts_spec = spec.get('facts')
            if not isinstance(facts_spec, list) or not facts_spec:
                findings.fail('DIRECTED_FLOOR_EMPTY_SPEC', fid,
                              'expect_coordinate must declare non-empty discriminating facts')
                continue
            case = spec.get('case')
            step = spec.get('step')
            coords = ([(case, step, req_seat)] if req_seat is not None else [(case, step, 0), (case, step, 1)])
            matched_coords = [c for c in coords if c in eligible_set]
            if not matched_coords:
                findings.fail('DIRECTED_FLOOR_UNMET', fid,
                              f'expect_coordinate {case}/{step} has no eligible clean compared PR row')
                results[fid] = {'met': False, 'count': 0, 'min_decisions': min_dec}
                continue
            # Every declared discriminating fact must be verified against rebuilt views or replayed anchors.
            all_ok = True
            for fact in facts_spec:
                if 'anchor' in fact:
                    sub = [
                        a for a in recomputed_anchors
                        if a.get('case') == case and a.get('step') == step and a.get('status') == 'ok'
                        and a.get('anchor') == fact['anchor']
                        and (fact.get('key') is None or a.get('key') == fact['key'])
                        and (fact.get('expected') is None or a.get('expected') == fact['expected'])
                    ]
                    if not sub:
                        all_ok = False
                elif 'token' in fact and 'column' in fact:
                    ckind = fact.get('cell_kind', 'numeric')
                    field = 'numeric_features' if ckind == 'numeric' else 'categorical_ids'
                    tok, col = int(fact['token']), int(fact['column'])
                    hit = False
                    for c in matched_coords:
                        vs = eligible_views.get(c) or {}
                        if all(rn in vs for rn in req_readers) and all(
                            _match_value_predicate(
                                float(np.asarray(vs[rn][field])[tok, col]) if ckind == 'numeric'
                                else int(np.asarray(vs[rn][field])[tok, col]),
                                fact, fact.get('default', 0),
                            )
                            for rn in req_readers
                        ):
                            hit = True
                            break
                    if not hit:
                        all_ok = False
                else:
                    findings.fail('DIRECTED_FLOOR_EMPTY_SPEC', fid, f'unrecognized fact predicate {fact!r}')
                    all_ok = False
            if not all_ok:
                findings.fail('DIRECTED_FLOOR_UNMET', fid,
                              f'expect_coordinate {case}/{step} did not satisfy all discriminating facts')
            results[fid] = {'met': all_ok, 'count': int(all_ok), 'min_decisions': 1}

        elif fkind == 'twin_positive':
            twin_case = spec.get('twin_case')
            min_step = int(spec.get('discriminating_step', 0))
            twin_u = unit_by_name.get(twin_case)
            if twin_u is None or not _eligible_clean_unit(twin_u):
                findings.fail('DIRECTED_TWIN_NO_DISCRIMINATING_OBS', fid,
                              f'twin {twin_case!r} missing or not an eligible clean unit')
                results[fid] = {'met': False, 'count': 0, 'min_decisions': min_dec}
                continue
            twin_coords = [c for c in eligible_set if c[0] == twin_case and c[1] >= min_step]
            if not twin_coords:
                findings.fail('DIRECTED_TWIN_NO_DISCRIMINATING_OBS', fid,
                              f'twin {twin_case!r} has no eligible clean compared PR decision at/after step {min_step}')
                results[fid] = {'met': False, 'count': 0, 'min_decisions': min_dec}
                continue
            # Also require the discriminating anchor or cell observation on the twin if specified.
            disc_anchor = spec.get('anchor')
            if disc_anchor is not None:
                ahits = [
                    a for a in recomputed_anchors
                    if a.get('case') == twin_case and a.get('step', -1) >= min_step
                    and a.get('status') == 'ok'
                    and (a.get('anchor') == disc_anchor or str(a.get('anchor', '')).startswith(disc_anchor + '.'))
                    and (twin_case, a.get('step'), a.get('observer')) in eligible_set
                ]
                if len(ahits) < min_dec:
                    findings.fail('DIRECTED_TWIN_NO_DISCRIMINATING_OBS', fid,
                                  f'twin {twin_case!r} never reached discriminating anchor {disc_anchor!r}')
                    results[fid] = {'met': False, 'count': len(ahits), 'min_decisions': min_dec}
                    continue
            results[fid] = {'met': True, 'count': len(twin_coords), 'min_decisions': min_dec}

        else:
            findings.fail('DIRECTED_FLOOR_EMPTY_SPEC', fid, f'unknown directed floor kind {fkind!r}')

    return results


# ---------------------------------------------------------------------------------------------------------------
# 7. Exact negative-control signature verification (ER §9; Design v2 §1b).

UNRELATED_REFUSAL_CLASSES = frozenset({'W_REFUSED', 'P_REFUSED', 'D_ERROR', 'GAME_IDENTITY_REFUSED'})


def _lookup_control_signatures(reg_manifest: REG.RegistrationManifest | None):
    if reg_manifest is not None:
        return reg_manifest.controls['signatures']
    return REG.CONTROL_SIGNATURES


def _cell_matches(observed_cell: str | None, expected_cell: str) -> bool:
    if not isinstance(observed_cell, str) or not observed_cell:
        return False
    return observed_cell == expected_cell or observed_cell.startswith(expected_cell + '.')


def _verify_counterpart(sig_name: str, expected_cell: str, firing_coords: set[tuple[str, int, int]],
                        counterpart: dict[str, Any] | None, f) -> None:
    if counterpart is None:
        f.fail('CONTROL_COUNTERPART_MISSING', sig_name, 'control signature requires an independently admitted clean counterpart')
        return
    if not isinstance(counterpart, dict):
        f.fail('CONTROL_COUNTERPART_INVALID', sig_name, 'counterpart must be a mapping')
        return
    if (counterpart.get('fault') is not None or counterpart.get('corrupt') is not None
            or counterpart.get('kind') in REG.CONTROL_KINDS or counterpart.get('clean') is not True):
        f.fail('CONTROL_COUNTERPART_INVALID', sig_name,
               f"counterpart is not an admitted clean run (kind={counterpart.get('kind')!r}, fault={counterpart.get('fault')!r}, clean={counterpart.get('clean')!r})")
        return
    if counterpart.get('findings'):
        f.fail('CONTROL_COUNTERPART_INVALID', sig_name,
               f"counterpart has {len(counterpart['findings'])} finding(s)")
        return
    cp_rows = counterpart.get('rows') or ()
    cp_compared = {
        (r['unit'], r['step'], r['seat'])
        for r in cp_rows
        if r.get('boundary_kind') == 'PR' and r.get('class') == 'COMPARED' and not r.get('stage1_diffs')
    }
    if firing_coords and not (firing_coords & cp_compared):
        f.fail('CONTROL_COUNTERPART_MISMATCH', sig_name,
               f'clean counterpart has no eligible COMPARED PR row covering firing coords {sorted(firing_coords)[:5]}')
    cp_anchors = counterpart.get('anchors')
    if cp_anchors is not None and expected_cell.startswith('S-') and firing_coords:
        ok_coords = {
            (a.get('case'), a.get('step'), a.get('observer'))
            for a in cp_anchors
            if a.get('status') == 'ok' and _cell_matches(a.get('anchor'), expected_cell)
        }
        if not (firing_coords & ok_coords):
            f.fail('CONTROL_COUNTERPART_MISMATCH', sig_name,
                   f'clean counterpart has no passing {expected_cell} anchor at firing coords')


def check_control_signature(
    signature_name: str,
    evidence: dict[str, Any],
    *,
    findings,
    reg_manifest: REG.RegistrationManifest | None = None,
    counterpart: dict[str, Any] | None = None,
) -> bool:
    """Verify a negative-control run or structured control record against the exact signature in
    `registration.controls.signatures`.

    Checks injection applied, kind, route, exact readers (with non-null values), exact cell, exact phase,
    exact outcome, absence of unrelated refusals/errors, no clean credit, and clean counterpart admission.
    """
    signatures = _lookup_control_signatures(reg_manifest)
    if signature_name not in signatures:
        findings.fail('CONTROL_SIGNATURE_UNKNOWN', str(signature_name),
                      f'unknown control signature {signature_name!r}; registered: {sorted(signatures)}')
        return False

    sig = signatures[signature_name]
    before = len(findings.items)

    # 1. No clean credit allowed on any control.
    if evidence.get('scored_clean') is True or evidence.get('credited_to_floors') is True:
        findings.fail('CONTROL_CLEAN_CREDIT_FORBIDDEN', signature_name, 'control run cannot claim clean credit')

    # 2. Kind and route must match registered signature.
    got_kind = evidence.get('kind')
    if got_kind != sig['kind']:
        findings.fail('CONTROL_KIND_MISMATCH', signature_name,
                      f"kind={got_kind!r} != registered {sig['kind']!r}")
    got_route = evidence.get('route')
    if got_route != sig['route']:
        findings.fail('CONTROL_ROUTE_MISMATCH', signature_name,
                      f"route={got_route!r} != registered {sig['route']!r}")

    # 3. Injection must actually be applied and match this signature (never a different fault!).
    inj = evidence.get('injection')
    if not isinstance(inj, dict) or inj.get('applied') is not True or inj.get('name') != signature_name:
        findings.fail('CONTROL_INJECTION_MISMATCH', signature_name,
                      f'injection record {inj!r} does not prove {signature_name!r} was applied')

    # 4. Reject unrelated refusals or harness errors masquerading as a control hit.
    rows = list(evidence.get('rows') or ())
    units = list(evidence.get('units') or ())
    for u in units:
        if u.get('harness_error') is not None or u.get('status') in BRIDGE_FATAL_STATUSES or u.get('status') in WITNESS_FATAL_STATUSES:
            findings.fail('CONTROL_UNRELATED_FAILURE', f"{signature_name}/{u.get('unit')}",
                          f"unit failed with unrelated harness/fatal status {u.get('status')!r}")
    for r in rows:
        cls = r.get('class')
        if cls in UNRELATED_REFUSAL_CLASSES:
            findings.fail('CONTROL_UNRELATED_FAILURE',
                          f"{signature_name}/{r.get('unit')}/{r.get('step')}/{r.get('seat')}",
                          f'unrelated reader refusal {cls} cannot satisfy control {signature_name!r}')

    # 5. Events / observations: check exact cell, phase, readers (non-null!), and outcome.
    want_readers = tuple(sig['readers'])
    want_cell = sig['cell']
    want_phase = sig['phase']
    want_outcome = sig['outcome']

    events = list(evidence.get('events') or ())
    if not events:
        findings.fail('CONTROL_OUTCOME_MISMATCH', signature_name,
                      f'no control firing event recorded for expected outcome {want_outcome!r}')
        return False

    firing_coords: set[tuple[str, int, int]] = set()
    matched_events = 0
    for idx, ev in enumerate(events):
        ew = f'{signature_name}/event[{idx}]'
        if not isinstance(ev, dict):
            findings.fail('CONTROL_OUTCOME_MISMATCH', ew, 'event must be an object')
            continue
        ev_cell = ev.get('cell')
        ev_phase = ev.get('phase')
        ev_outcome = ev.get('outcome')
        ev_readers = tuple(ev.get('readers') or ())
        ev_values = ev.get('values') if isinstance(ev.get('values'), dict) else {}

        cell_ok = _cell_matches(ev_cell, want_cell)
        if not cell_ok:
            findings.fail('CONTROL_CELL_MISMATCH', ew,
                          f'observed cell {ev_cell!r} != registered {want_cell!r}')

        phase_ok = ev_phase == want_phase
        if not phase_ok:
            findings.fail('CONTROL_PHASE_MISMATCH', ew,
                          f'observed phase {ev_phase!r} != registered {want_phase!r}')

        readers_ok = (set(ev_readers) == set(want_readers) and len(ev_readers) == len(want_readers))
        if not readers_ok:
            findings.fail('CONTROL_READERS_MISMATCH', ew,
                          f'observed readers {ev_readers!r} != registered {want_readers!r}')
        elif want_outcome in ('shared_anchor_fail', 'shared_posterior_fail',
                              'independent_reader_fail_with_passing_companion',
                              'historical_regression_detected', 'pin_preserved_conflict_incremented'):
            # Every required reader must carry a non-null value (closes First-Pass P0: D=W=P=null!).
            if any(ev_values.get(rn) is None for rn in want_readers):
                findings.fail('CONTROL_READERS_MISMATCH', ew,
                              f'null/missing reader value(s) in {ev_values!r} for readers {want_readers!r}')
                readers_ok = False

        outcome_ok = ev_outcome == want_outcome
        if not outcome_ok:
            findings.fail('CONTROL_OUTCOME_MISMATCH', ew,
                          f'observed outcome {ev_outcome!r} != registered {want_outcome!r}')
        elif want_outcome == 'shared_anchor_fail' and readers_ok:
            # Readers must agree with one another (shared fault!) and disagree with non-null expected truth.
            vals = [ev_values[rn] for rn in want_readers]
            exp_val = ev.get('expected')
            if exp_val is None or any(v != vals[0] for v in vals[1:]) or vals[0] == exp_val:
                findings.fail('CONTROL_OUTCOME_MISMATCH', ew,
                              f'shared_anchor_fail requires agreeing non-null readers != expected (vals={vals!r}, expected={exp_val!r})')
                outcome_ok = False
        elif want_outcome == 'ownership_diff_on_suspended_seat':
            diffs = ev.get('stage1_diffs') or ()
            if not diffs:
                findings.fail('CONTROL_OUTCOME_MISMATCH', ew,
                              'ownership_diff_on_suspended_seat requires non-empty stage1_diffs')
                outcome_ok = False
        elif want_outcome == 'pin_preserved_conflict_incremented':
            if ev.get('pin_preserved') is not True or ev.get('conflict_delta') != 1:
                findings.fail('CONTROL_OUTCOME_MISMATCH', ew,
                              f"pin_disjoint requires pin_preserved=True and conflict_delta=1 (got {ev.get('pin_preserved')!r}, {ev.get('conflict_delta')!r})")
                outcome_ok = False

        if cell_ok and phase_ok and readers_ok and outcome_ok:
            matched_events += 1
            if ev.get('case') is not None and _is_int(ev.get('step')) and ev.get('seat') in (0, 1):
                firing_coords.add((ev['case'], int(ev['step']), int(ev['seat'])))

    if matched_events == 0:
        findings.fail('CONTROL_OUTCOME_MISMATCH', signature_name, 'no event satisfied the full registered signature')

    # 6. Counterpart admission check.
    if sig.get('counterpart_required'):
        _verify_counterpart(signature_name, want_cell, firing_coords, counterpart, findings)

    return len(findings.items) == before
