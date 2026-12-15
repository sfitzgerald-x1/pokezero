"""A2 source guard, re-simulation evaluation (schema v3).

Every expected assignment is played by the bound December simulator from its branch script and ends in exactly one
of three outcomes:

``REACHED``
    the script's positive semantic witness holds over the simulator's own trace (``a2_source_guard_scripts.reach``),
    and the battle is bound to its census rows (R1). Both real readers are then compared on every boundary, every own
    member and every real slot.
``IMPOSSIBLE``
    removed only by a registered impossibility whose proof names the exact assignment identities.
``NOT_REACHED`` / ``ERROR``
    named, kept in the receipt, and refusing qualification (``REFUSE_NOT_REACHED``, ``REFUSE_EXECUTION_ERROR``).
    A failed setup is fixed by another setup in the script, never excluded.

The attempt loop (setups x seeds) is driven only by the reach predicate. A reader mismatch never causes a retry or a
reclassification: readers run after an assignment is REACHED, on that one battle.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import re
import secrets
import sys
import tarfile
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

SCHEMA = 'pokezero.a2.source_guard.v3'
WITNESS_SCHEMA = 'pokezero.a2.source_guard_witnesses.v1'
IDENTITY_SCHEMA = 'pokezero.a2.source_guard_identity.v2'
READERS = ('own_moves', 'wire')
CHUNK = 960
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.resolve()
WITNESSES = HERE / 'a2_source_guard_witnesses.json'
_HEX40 = re.compile(r'^[0-9a-f]{40}$')
_HEX64 = re.compile(r'^[0-9a-f]{64}$')


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _id(value: Any) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def canonical_label(label: str) -> str:
    """A reader's move label as a canonical real move id: typed Hidden Power stays typed; Return and Frustration lose
    their power suffix."""
    move = _id(label)
    m = re.fullmatch(r'(return|frustration)\d*', move)
    return m.group(1) if m else move


def assignment_key(template: str, assignment: Sequence[tuple]) -> str:
    return template + '|' + ('-' if not assignment else ','.join(f'{r}={v}' + (f':{m}' if m else '') for r, v, m in assignment))


# ------------------------------------------------------------------------------------------------ F1: receipt interface
ROLE_POPULATION = 'population'
ROLE_WITNESS = 'witness'
UNIT_ROLES = (ROLE_POPULATION, ROLE_WITNESS)

Assignment = tuple[tuple[str, str, str | None], ...]
MemberId = tuple[str, int]           # Event Schema v2 stable team member: (side, team_index)
ReaderKey = tuple[int, str, str, str]  # (boundary, reader, member_casefold, canonical_move)


class DenominatorError(ValueError):
    """The parent cannot derive a valid, complete comparison denominator from the simulator result."""


def _assignment_sort_key(assignment: Assignment) -> tuple:
    return tuple((r, v, '' if m is None else m) for r, v, m in assignment)


@dataclass(frozen=True)
class UnitIdentity:
    """Unambiguous obligation identity: ``(role, branch, context, assignment)``.

    ``role`` is ``'population'`` or ``'witness'`` (never a battle role such as OURS/FOE, and never
    inferred from ``assignment == ()``). A fixed branch with ``assignment == ()`` has distinct
    population and witness identities.
    """
    role: str
    branch: str
    context: str
    assignment: Assignment = ()

    def __post_init__(self) -> None:
        if self.role not in UNIT_ROLES:
            raise ValueError(f'invalid unit role {self.role!r}; expected one of {UNIT_ROLES}')
        if not isinstance(self.branch, str) or not self.branch:
            raise ValueError(f'invalid unit branch {self.branch!r}')
        if not isinstance(self.context, str) or not self.context:
            raise ValueError(f'invalid unit context {self.context!r}')
        norm = tuple((str(r), str(v), None if m is None else str(m)) for r, v, m in self.assignment)
        object.__setattr__(self, 'assignment', norm)

    @property
    def template(self) -> str:
        return template_of(self.branch, self.context)

    def as_tuple(self) -> tuple[str, str, str, Assignment]:
        return (self.role, self.branch, self.context, self.assignment)

    def sort_key(self) -> tuple:
        return (self.role, self.branch, self.context, _assignment_sort_key(self.assignment))

    def to_dict(self) -> dict[str, Any]:
        return {
            'role': self.role,
            'branch': self.branch,
            'context': self.context,
            'template': self.template,
            'assignment': [list(item) for item in self.assignment],
        }


class SlotValue(NamedTuple):
    """Expected or observed real-slot value for one ``ReaderKey``."""
    move: str
    pp: int | None
    valid: bool


@dataclass(frozen=True)
class UnitExpectation:
    """Parent-derived expectation for one REACHED unit, computed from retained ``(job, result)``
    and assigned census rows BEFORE worker dispatch."""
    unit: UnitIdentity
    job_sha256: str
    recording_sha256: str
    attempts: int
    seed: tuple[int, ...]
    boundaries: int
    members: Mapping[MemberId, tuple[str, ...]]
    member_names: Mapping[MemberId, str]
    values: Mapping[ReaderKey, SlotValue]
    values_sha256: str


@dataclass(frozen=True)
class ComparisonReceipt:
    """Worker-returned receipt for one REACHED unit, collected strictly by ``unit`` (never zip).

    ``observed`` is a duplicate-preserving tuple of ``(ReaderKey, SlotValue)`` pairs so duplicate
    reader emissions cannot collapse before parent reconciliation. ``worker_receipt`` (and optional
    ``worker_closure_sha256``) are placeholder fields populated by F12 worker initialization.
    """
    unit: UnitIdentity
    job_sha256: str
    recording_sha256: str
    attempts: int
    seed: tuple[int, ...]
    worker_receipt: str | None = None
    worker_closure_sha256: str | None = None
    observed: tuple[tuple[ReaderKey, SlotValue], ...] = ()
    observed_sha256: str | None = None
    roster: tuple[dict[str, Any], ...] = ()
    errors: tuple[dict[str, Any], ...] = ()
    effective: tuple[dict[str, Any], ...] = ()


def job_digest(job: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 of the scheduled simulator job (excluding the per-attempt transport ``id``)."""
    return _sha({k: v for k, v in job.items() if k != 'id'})


def canonical_values_digest(items: Iterable[tuple[ReaderKey, SlotValue]]) -> str:
    """Duplicate-preserving SHA-256 over the sorted ``(ReaderKey, SlotValue)`` sequence."""
    canonical = [
        [list(k), [v.move, v.pp, v.valid]]
        for k, v in sorted(
            items,
            key=lambda kv: (kv[0], kv[1].move, -1 if kv[1].pp is None else kv[1].pp, int(kv[1].valid)),
        )
    ]
    return _sha(canonical)


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _verify_post_consequence_boundary(
    result: Mapping[str, Any],
    boundaries: Sequence[Mapping[str, Any]],
    verdict: Mapping[str, Any] | None,
) -> None:
    """Verify the simulator's owner-boundary inventory includes a non-WAIT reconstruction decision
    request after any p1 payment (and that every request matched by ``reach()`` exists in
    ``boundaries``). A WAIT request alone never satisfies reconstruction."""
    if not any(not (b.get('request') or {}).get('wait') for b in boundaries):
        raise DenominatorError('simulator boundaries contain no non-WAIT p1 decision request')

    trace = result.get('trace')
    has_trace = isinstance(trace, list)
    last_pay_pos: int | None = None
    req_positions: list[tuple[int, int]] = []

    if has_trace:
        try:
            items = SIM.stream(result)
        except SIM.TraceError as error:
            raise DenominatorError(f'invalid simulator trace: {error}') from None
        for idx, (kind, data) in enumerate(items):
            if kind == 'request':
                if not _is_strict_int(data) or not (0 <= data < len(boundaries)):
                    raise DenominatorError(f'trace references out-of-range boundary {data!r}')
                req_positions.append((idx, data))
        if verdict is not None and verdict.get('positions'):
            matched_positions = list(verdict['positions'])
            for pos in matched_positions:
                if not _is_strict_int(pos) or not (0 <= pos < len(items)):
                    raise DenominatorError(f'reach verdict references out-of-range stream position {pos!r}')
                kind, data = items[pos]
                if kind == 'event' and isinstance(data, Mapping) and data.get('k') == 'pay':
                    mon = data.get('mon') or {}
                    if mon.get('side') == 'p1' and (data.get('paid') or 0) > 0:
                        last_pay_pos = pos
                elif kind == 'request':
                    if not (0 <= data < len(boundaries)):
                        raise DenominatorError(f'reach verdict references missing boundary {data!r}')
        if last_pay_pos is None:
            for idx, (kind, data) in enumerate(items):
                if kind == 'event' and isinstance(data, Mapping) and data.get('k') == 'pay':
                    mon = data.get('mon') or {}
                    if mon.get('side') == 'p1' and (data.get('paid') or 0) > 0:
                        last_pay_pos = idx
        if last_pay_pos is not None:
            post_decision = [
                b_idx for pos, b_idx in req_positions
                if pos > last_pay_pos and not (boundaries[b_idx].get('request') or {}).get('wait')
            ]
            if not post_decision:
                raise DenominatorError('missing non-WAIT post-consequence reconstruction boundary after p1 payment')
    else:
        p1_pays = [
            e for e in (result.get('events') or ())
            if isinstance(e, Mapping) and e.get('k') == 'pay'
            and (e.get('mon') or {}).get('side') == 'p1' and (e.get('paid') or 0) > 0
        ]
        if p1_pays:
            last_pay_at = max(int(e.get('at', 0)) for e in p1_pays)
            post_decision = [
                i for i, b in enumerate(boundaries)
                if int(b.get('at', -1)) >= last_pay_at and not (b.get('request') or {}).get('wait')
            ]
            if not post_decision:
                raise DenominatorError('missing non-WAIT post-consequence reconstruction boundary after p1 payment')


def derive_unit_expectation(
    unit: UnitIdentity,
    job: Mapping[str, Any],
    result: Mapping[str, Any],
    rows_by_vid: Mapping[str, Mapping[str, Any]],
    *,
    verdict: Mapping[str, Any] | None = None,
    readers: Sequence[str] = READERS,
) -> UnitExpectation:
    """Derive the complete expected keys AND expected real-slot values in the parent BEFORE
    dispatching to reader workers, using only the assigned census rows and the retained simulator
    result (never reader states or worker-reported boundaries)."""
    active_readers = tuple(readers)
    if not active_readers or len(set(active_readers)) != len(active_readers):
        raise DenominatorError(f'invalid reader roster {active_readers!r}')
    boundaries = result.get('boundaries')
    if not isinstance(boundaries, Sequence) or isinstance(boundaries, (str, bytes)) or not boundaries:
        raise DenominatorError('simulator result has empty boundaries')
    p1_sets = (result.get('sets') or {}).get('p1')
    if not isinstance(p1_sets, Sequence) or isinstance(p1_sets, (str, bytes)) or not p1_sets:
        raise DenominatorError('simulator result has empty p1 sets')

    p1_specs = [
        spec for spec in (list((job.get('roles') or {}).values()) + list(job.get('bench') or ()))
        if isinstance(spec, Mapping) and spec.get('side') == 'p1'
    ]
    if not p1_specs:
        raise DenominatorError('job has no p1 members')
    if len(p1_specs) != len(p1_sets):
        raise DenominatorError(f'p1 member count mismatch: job {len(p1_specs)} vs simulator sets {len(p1_sets)}')

    # Internal member identity is Event Schema v2 stable (side, team_index); casefold name is for ReaderKey only.
    members: dict[MemberId, tuple[str, ...]] = {}
    member_names: dict[MemberId, str] = {}
    reader_members: dict[MemberId, str] = {}
    seen_reader_names: set[str] = set()
    for spec in p1_specs:
        idx = spec.get('index')
        if not _is_strict_int(idx) or not (0 <= idx < len(p1_sets)):
            raise DenominatorError(f'invalid p1 team index {idx!r}')
        mid: MemberId = ('p1', idx)
        if mid in members:
            raise DenominatorError(f'duplicate p1 team member {mid!r}')
        vid = spec.get('variant_id')
        if vid not in rows_by_vid:
            raise DenominatorError(f'unknown census variant_id {vid!r} for {mid!r}')
        sim_set = p1_sets[idx]
        sim_name = str(sim_set.get('name') or '')
        rmember = sim_name.casefold()
        if not rmember:
            raise DenominatorError(f'empty simulator name for {mid!r}')
        if rmember in seen_reader_names:
            raise DenominatorError(f'duplicate p1 reader member name {rmember!r}')
        seen_reader_names.add(rmember)
        raw_census_moves = rows_by_vid[vid].get('moves') or ()
        if not raw_census_moves:
            raise DenominatorError(f'empty census move roster for {mid!r} ({vid})')
        census_moves = tuple(canonical_label(m) for m in raw_census_moves)
        if any(not m for m in census_moves):
            raise DenominatorError(f'empty canonical move id in census roster for {mid!r} ({vid})')
        if len(set(census_moves)) != len(census_moves):
            raise DenominatorError(f'member {mid!r} ({sim_name}) repeats canonical real move in census roster: {census_moves!r}')
        sim_moves = tuple(canonical_label(m) for m in (sim_set.get('moves') or ()))
        if sim_moves != census_moves:
            raise DenominatorError(
                f'census-to-simulator move mismatch for {mid!r} ({sim_name}): census {census_moves!r} vs simulator {sim_moves!r}'
            )
        members[mid] = census_moves
        member_names[mid] = sim_name
        reader_members[mid] = rmember

    _verify_post_consequence_boundary(result, boundaries, verdict)

    values: dict[ReaderKey, SlotValue] = {}
    for b_idx, b in enumerate(boundaries):
        if not isinstance(b, Mapping):
            raise DenominatorError(f'boundary {b_idx} is not a mapping')
        truth_p1 = (b.get('truth') or {}).get('p1')
        if not isinstance(truth_p1, Mapping) or not truth_p1:
            raise DenominatorError(f'boundary {b_idx} missing p1 truth')
        expected_sim_names = set(member_names.values())
        actual_sim_names = set(truth_p1.keys())
        if actual_sim_names != expected_sim_names:
            raise DenominatorError(
                f'boundary {b_idx} truth member mismatch: expected {sorted(expected_sim_names)!r}, got {sorted(actual_sim_names)!r}'
            )
        for mid, census_moves in members.items():
            sim_name = member_names[mid]
            rmember = reader_members[mid]
            entry = truth_p1[sim_name]
            base = entry.get('base') if isinstance(entry, Mapping) else None
            if not isinstance(base, Sequence) or isinstance(base, (str, bytes)) or not base:
                raise DenominatorError(f'boundary {b_idx} member {mid!r} ({sim_name}) missing base slot truth')
            base_moves: list[str] = []
            base_pp: dict[str, int] = {}
            for slot in base:
                if not isinstance(slot, Sequence) or isinstance(slot, (str, bytes)) or len(slot) < 2:
                    raise DenominatorError(f'boundary {b_idx} member {mid!r} malformed base slot {slot!r}')
                move = canonical_label(slot[0])
                pp = slot[1]
                if not move:
                    raise DenominatorError(f'boundary {b_idx} member {mid!r} empty canonical move in base truth')
                if not _is_strict_int(pp) or pp < 0:
                    raise DenominatorError(f'boundary {b_idx} member {mid!r} move {move!r} non-integer PP {pp!r}')
                base_moves.append(move)
                base_pp[move] = pp
            if len(set(base_moves)) != len(base_moves):
                raise DenominatorError(f'boundary {b_idx} member {mid!r} ({sim_name}) repeats canonical move in base truth: {base_moves!r}')
            if Counter(base_moves) != Counter(census_moves):
                raise DenominatorError(
                    f'boundary {b_idx} member {mid!r} ({sim_name}) base truth moves {base_moves!r} != census moves {list(census_moves)!r}'
                )
            for reader in active_readers:
                for move in census_moves:
                    key: ReaderKey = (b_idx, reader, rmember, move)
                    values[key] = SlotValue(move=move, pp=base_pp[move], valid=True)

    if not values:
        raise DenominatorError('derived empty expected reader key/value map')

    seed = result.get('seed')
    if not isinstance(seed, Sequence) or isinstance(seed, (str, bytes)) or not seed:
        raise DenominatorError('simulator result missing seed')
    attempt_idx = job.get('attempt')
    if not _is_strict_int(attempt_idx) or attempt_idx < 0:
        raise DenominatorError(f'invalid job attempt {attempt_idx!r}')

    return UnitExpectation(
        unit=unit,
        job_sha256=job_digest(job),
        recording_sha256=SIM.result_digest(result),
        attempts=attempt_idx + 1,
        seed=tuple(seed),
        boundaries=len(boundaries),
        members=members,
        member_names=member_names,
        values=values,
        values_sha256=canonical_values_digest(values.items()),
    )


def reconcile_unit_receipt(expectation: UnitExpectation, receipt: ComparisonReceipt) -> dict[str, Any]:
    """Reconcile one worker-returned ``ComparisonReceipt`` against its parent-derived
    ``UnitExpectation``. Authoritative for receipt binding, duplicate-aware keyset equality,
    and exact per-key ``(move, pp, valid)`` value equality (never trusts worker counts or an
    empty worker mismatch list)."""
    receipt_errors: list[dict[str, Any]] = []
    if not isinstance(receipt, ComparisonReceipt):
        return {
            'unit': expectation.unit.to_dict(),
            'readers': [],
            'counts': {'expected': len(expectation.values), 'observed': 0, 'missing': len(expectation.values),
                       'extra': 0, 'duplicate': 0, 'mismatches': 0, 'roster': 0, 'errors': 0, 'effective': 0,
                       'receipt_errors': 1},
            'mismatches': [], 'roster': [], 'errors': [], 'effective': [], 'missing': [], 'extra': [], 'duplicate': [],
            'receipt_errors': [{'kind': 'malformed_receipt', 'type': type(receipt).__name__}],
            'keys_sha256': _sha([]),
            'expected_values_sha256': expectation.values_sha256,
            'observed_values_sha256': None,
            'worker_receipt': None,
            'worker_closure_sha256': None,
        }

    if receipt.unit != expectation.unit:
        receipt_errors.append({'kind': 'unit_mismatch', 'expected': expectation.unit.to_dict(),
                               'observed': receipt.unit.to_dict() if isinstance(receipt.unit, UnitIdentity) else repr(receipt.unit)})
    if receipt.job_sha256 != expectation.job_sha256:
        receipt_errors.append({'kind': 'job_digest_mismatch', 'unit': expectation.unit.to_dict(),
                               'expected': expectation.job_sha256, 'observed': receipt.job_sha256})
    if receipt.recording_sha256 != expectation.recording_sha256:
        receipt_errors.append({'kind': 'recording_digest_mismatch', 'unit': expectation.unit.to_dict(),
                               'expected': expectation.recording_sha256, 'observed': receipt.recording_sha256})
    if not _is_strict_int(receipt.attempts) or receipt.attempts != expectation.attempts:
        receipt_errors.append({'kind': 'attempts_mismatch', 'unit': expectation.unit.to_dict(),
                               'expected': expectation.attempts, 'observed': receipt.attempts})
    obs_seed = tuple(receipt.seed) if isinstance(receipt.seed, Sequence) and not isinstance(receipt.seed, (str, bytes)) else None
    if obs_seed != expectation.seed:
        receipt_errors.append({'kind': 'seed_mismatch', 'unit': expectation.unit.to_dict(),
                               'expected': list(expectation.seed), 'observed': receipt.seed})

    valid_observed: list[tuple[ReaderKey, SlotValue]] = []
    raw_obs = receipt.observed
    if not isinstance(raw_obs, Sequence) or isinstance(raw_obs, (str, bytes)):
        receipt_errors.append({'kind': 'malformed_observed_container', 'unit': expectation.unit.to_dict(),
                               'type': type(raw_obs).__name__})
    else:
        for idx, item in enumerate(raw_obs):
            if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
                receipt_errors.append({'kind': 'malformed_observed_entry', 'unit': expectation.unit.to_dict(), 'index': idx})
                continue
            key, val = item[0], item[1]
            if (not isinstance(key, tuple) or len(key) != 4
                    or not _is_strict_int(key[0]) or not isinstance(key[1], str)
                    or not isinstance(key[2], str) or not isinstance(key[3], str)):
                receipt_errors.append({'kind': 'malformed_observed_key', 'unit': expectation.unit.to_dict(), 'index': idx})
                continue
            if isinstance(val, SlotValue):
                sv = val
            elif isinstance(val, tuple) and len(val) == 3:
                sv = SlotValue(val[0], val[1], val[2])
            else:
                receipt_errors.append({'kind': 'malformed_observed_value', 'unit': expectation.unit.to_dict(), 'index': idx})
                continue
            if not isinstance(sv.move, str) or not isinstance(sv.valid, bool) or (sv.pp is not None and not _is_strict_int(sv.pp)):
                receipt_errors.append({'kind': 'malformed_observed_value', 'unit': expectation.unit.to_dict(), 'index': idx})
                continue
            valid_observed.append((key, sv))

    observed_values_sha256 = canonical_values_digest(valid_observed)
    if receipt.observed_sha256 is not None and receipt.observed_sha256 != observed_values_sha256:
        receipt_errors.append({'kind': 'observed_digest_mismatch', 'unit': expectation.unit.to_dict(),
                               'declared': receipt.observed_sha256, 'computed': observed_values_sha256})

    obs_keys = [k for k, _ in valid_observed]
    key_counts = Counter(obs_keys)
    obs_key_set = set(key_counts)
    exp_key_set = set(expectation.values)
    missing = sorted(exp_key_set - obs_key_set)
    extra = sorted(obs_key_set - exp_key_set)
    duplicate = sorted(k for k, n in key_counts.items() if n > 1)

    mismatches: list[dict[str, Any]] = []
    for key, obs in valid_observed:
        b_idx, reader_name, member, move = key
        exp = expectation.values.get(key)
        if exp is None:
            mismatches.append({
                'reader': reader_name, 'boundary': b_idx, 'member': member, 'move': move,
                'expected': None, 'observed': obs.pp,
                'expected_valid': False, 'observed_valid': obs.valid, 'kind': 'extra',
            })
            continue
        if not (obs.move == exp.move and obs.valid is True and _is_strict_int(obs.pp) and obs.pp == exp.pp):
            kind = 'invalid' if (not obs.valid or obs.pp is None) else ('move' if obs.move != exp.move else 'value')
            mismatches.append({
                'reader': reader_name, 'boundary': b_idx, 'member': member, 'move': move,
                'expected': exp.pp, 'observed': obs.pp,
                'expected_valid': exp.valid, 'observed_valid': obs.valid, 'kind': kind,
            })

    if not missing and not extra and not duplicate and not mismatches and observed_values_sha256 != expectation.values_sha256:
        receipt_errors.append({'kind': 'values_digest_mismatch', 'unit': expectation.unit.to_dict(),
                               'expected': expectation.values_sha256, 'observed': observed_values_sha256})

    def _seq_field(name: str, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            receipt_errors.append({'kind': f'malformed_{name}', 'unit': expectation.unit.to_dict()})
            return []
        return list(value)

    roster = _seq_field('roster', receipt.roster)
    errors = _seq_field('errors', receipt.errors)
    effective = _seq_field('effective', receipt.effective)

    return {
        'unit': expectation.unit.to_dict(),
        'job_sha256': expectation.job_sha256,
        'recording_sha256': expectation.recording_sha256,
        'attempts': expectation.attempts,
        'seed': list(expectation.seed),
        'worker_receipt': receipt.worker_receipt,
        'worker_closure_sha256': receipt.worker_closure_sha256,
        'readers': sorted({k[1] for k in obs_key_set}),
        'counts': {
            'expected': len(exp_key_set),
            'observed': len(valid_observed),
            'missing': len(missing),
            'extra': len(extra),
            'duplicate': len(duplicate),
            'mismatches': len(mismatches),
            'roster': len(roster),
            'errors': len(errors),
            'effective': len(effective),
            'receipt_errors': len(receipt_errors),
        },
        'mismatches': mismatches[:20],
        'roster': roster[:5],
        'errors': errors[:5],
        'effective': effective[:3],
        'missing': missing[:10],
        'extra': extra[:10],
        'duplicate': duplicate[:10],
        'receipt_errors': receipt_errors[:10],
        'keys_sha256': _sha(sorted(obs_key_set)),
        'expected_values_sha256': expectation.values_sha256,
        'observed_values_sha256': observed_values_sha256,
    }


def reconcile_chunk_receipts(
    expectations: Mapping[UnitIdentity, UnitExpectation],
    receipts: Sequence[ComparisonReceipt],
) -> tuple[dict[UnitIdentity, dict[str, Any]], list[dict[str, Any]]]:
    """Collect a chunk's ``ComparisonReceipt`` objects strictly by ``receipt.unit`` (never by zip
    order), enforce duplicate-aware ``COMPARED == REACHED`` within the chunk, and verify every
    receipt against its parent-derived ``UnitExpectation``."""
    errors: list[dict[str, Any]] = []
    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        return {}, [{'kind': 'invalid_receipts_container', 'type': type(receipts).__name__}]

    by_unit: dict[UnitIdentity, list[ComparisonReceipt]] = {}
    for idx, receipt in enumerate(receipts):
        if not isinstance(receipt, ComparisonReceipt) or not isinstance(receipt.unit, UnitIdentity):
            errors.append({'kind': 'malformed_receipt', 'index': idx, 'type': type(receipt).__name__})
            continue
        by_unit.setdefault(receipt.unit, []).append(receipt)

    for unit, lst in sorted(by_unit.items(), key=lambda kv: kv[0].sort_key()):
        if unit not in expectations:
            errors.append({'kind': 'unexpected_receipt', 'unit': unit.to_dict(), 'count': len(lst)})
        elif len(lst) > 1:
            errors.append({'kind': 'duplicate_receipt', 'unit': unit.to_dict(), 'count': len(lst)})

    verified_by_unit: dict[UnitIdentity, dict[str, Any]] = {}
    for unit in sorted(expectations, key=lambda u: u.sort_key()):
        lst = by_unit.get(unit)
        if not lst:
            errors.append({'kind': 'missing_receipt', 'unit': unit.to_dict()})
            continue
        verified = reconcile_unit_receipt(expectations[unit], lst[0])
        unit_errs = list(verified.get('receipt_errors') or ())
        if len(lst) > 1:
            dup_err = {'kind': 'duplicate_receipt', 'unit': unit.to_dict(), 'count': len(lst)}
            verified['receipt_errors'] = (unit_errs + [dup_err])[:10]
            verified['counts']['receipt_errors'] += 1
        errors.extend(unit_errs)
        verified_by_unit[unit] = verified

    return verified_by_unit, errors


# ------------------------------------------------------------------------------------------------ execution
def execute(units: Sequence[UnitIdentity], rows_by_vid: Mapping, facts: Mapping, simulate: Callable, on_reached: Callable,
            log: Callable = lambda *a: None, scripts: Mapping | None = None,
            readers: Sequence[str] = READERS, receipt_errors: list[dict[str, Any]] | None = None) -> dict[UnitIdentity, dict]:
    """Play every ``UnitIdentity`` until REACHED or the script's attempts are spent.

    Enforces exact simulator-return cardinality, job identity, attempts and seed, derives each
    REACHED unit's ``UnitExpectation`` (keys AND values) in the parent before dispatching to
    ``on_reached([(unit, job, result), ...])``, and collects returned ``ComparisonReceipt``s
    strictly by ``UnitIdentity`` (never by zip order). Any simulator-return or comparison-receipt
    violation is recorded in ``receipt_errors`` (and on affected unit outcomes) to drive
    ``REFUSE_EXECUTION_RECEIPT``. Returns ``{UnitIdentity: outcome record}``."""
    scripts = S.SCRIPTS if scripts is None else scripts
    all_receipt_errors = receipt_errors if receipt_errors is not None else []
    for u in units:
        if not isinstance(u, UnitIdentity):
            raise TypeError(f'execute() requires UnitIdentity items, got {type(u).__name__}: {u!r}')
    unit_counts = Counter(units)
    unique_units: list[UnitIdentity] = []
    seen_units: set[UnitIdentity] = set()
    for u in units:
        if u in seen_units:
            continue
        seen_units.add(u)
        unique_units.append(u)
        if unit_counts[u] > 1:
            all_receipt_errors.append({'kind': 'duplicate_unit_identity', 'unit': u.to_dict(), 'count': unit_counts[u]})

    unit_index = {u: idx for idx, u in enumerate(unique_units)}
    started = time.time()
    outcomes: dict[UnitIdentity, dict[str, Any]] = {}
    attempt = {u: 0 for u in unique_units}
    pending = list(unique_units)
    budget = S.SETUPS * SIM.SEED_BUDGET
    round_ = 0
    while pending:
        round_ += 1
        for start in range(0, len(pending), CHUNK):
            chunk = pending[start:start + CHUNK]
            jobs: list[dict[str, Any]] = []
            dispatched: list[tuple[UnitIdentity, dict[str, Any], int]] = []
            for u in chunk:
                att = attempt[u]
                try:
                    job = S.instantiate(scripts[u.template], u.assignment, rows_by_vid, facts, attempt=att)
                except (S.ScriptError, KeyError) as error:
                    outcomes[u] = {'outcome': 'ERROR', 'reason': f'script: {error}', 'attempts': att}
                    continue
                job['id'] = f'{unit_index[u]}:{att}'
                job['unit'] = u.to_dict()
                jobs.append(job)
                dispatched.append((u, job, att))
            if not jobs:
                continue
            try:
                results = simulate(jobs)
            except Exception as error:   # noqa: BLE001 - a driver failure is an execution error for every job in it
                for u, _, att in dispatched:
                    outcomes[u] = {'outcome': 'ERROR', 'reason': f'driver: {type(error).__name__}: {error}'[:500], 'attempts': att}
                continue

            # Exact simulator-return cardinality, identity, attempts and seed -> REFUSE_EXECUTION_RECEIPT.
            if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
                err = {'kind': 'sim_invalid_container', 'type': type(results).__name__}
                all_receipt_errors.append(err)
                for u, job, att in dispatched:
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'execution_receipt: invalid simulator return',
                                   'attempts': att + 1, 'seed': list(job['seed']), 'receipt_errors': [err]}
                continue

            dispatched_ids = [job['id'] for _, job, _ in dispatched]
            dispatched_set = set(dispatched_ids)
            returned_by_id: dict[str, list[Mapping[str, Any]]] = {}
            chunk_sim_errors: list[dict[str, Any]] = []
            for r_idx, res in enumerate(results):
                if not isinstance(res, Mapping) or not isinstance(res.get('id'), str):
                    chunk_sim_errors.append({'kind': 'sim_malformed_result', 'index': r_idx})
                    continue
                returned_by_id.setdefault(res['id'], []).append(res)

            missing_ids = [jid for jid in dispatched_ids if jid not in returned_by_id]
            extra_ids = sorted(set(returned_by_id) - dispatched_set)
            dup_ids = sorted(jid for jid, lst in returned_by_id.items() if len(lst) > 1)
            if len(results) != len(jobs):
                chunk_sim_errors.append({'kind': 'sim_cardinality', 'expected': len(jobs), 'observed': len(results)})
            if missing_ids:
                chunk_sim_errors.append({'kind': 'sim_missing_id', 'ids': missing_ids[:20], 'count': len(missing_ids)})
            if extra_ids:
                chunk_sim_errors.append({'kind': 'sim_extra_id', 'ids': extra_ids[:20], 'count': len(extra_ids)})
            if dup_ids:
                chunk_sim_errors.append({'kind': 'sim_duplicate_id', 'ids': dup_ids[:20], 'count': len(dup_ids)})
            all_receipt_errors.extend(chunk_sim_errors)

            reached: list[tuple[UnitIdentity, dict[str, Any], Mapping[str, Any]]] = []
            chunk_expectations: dict[UnitIdentity, UnitExpectation] = {}
            for u, job, att in dispatched:
                jid = job['id']
                lst = returned_by_id.get(jid)
                if not lst:
                    err = {'kind': 'sim_missing_result', 'unit': u.to_dict(), 'job_id': jid}
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'execution_receipt: missing simulator result',
                                   'attempts': att + 1, 'seed': list(job['seed']), 'receipt_errors': [err]}
                    continue
                if len(lst) > 1:
                    err = {'kind': 'sim_duplicate_result', 'unit': u.to_dict(), 'job_id': jid, 'count': len(lst)}
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'execution_receipt: duplicate simulator result',
                                   'attempts': att + 1, 'seed': list(job['seed']), 'receipt_errors': [err]}
                    continue
                result = lst[0]
                expected_seed = SIM.seed(att)
                res_seed = result.get('seed')
                res_seed_list = list(res_seed) if isinstance(res_seed, Sequence) and not isinstance(res_seed, (str, bytes)) else None
                id_errs: list[dict[str, Any]] = []
                if result.get('id') != jid:
                    id_errs.append({'kind': 'sim_id_mismatch', 'unit': u.to_dict(), 'expected': jid, 'observed': result.get('id')})
                if job.get('attempt') != att or list(job.get('seed') or ()) != expected_seed:
                    id_errs.append({'kind': 'sim_job_attempt_seed_mismatch', 'unit': u.to_dict(),
                                    'expected_attempt': att, 'job_attempt': job.get('attempt')})
                if res_seed_list != list(job['seed']):
                    id_errs.append({'kind': 'sim_seed_mismatch', 'unit': u.to_dict(),
                                    'expected': list(job['seed']), 'observed': res_seed})
                if 'attempt' in result and result['attempt'] != att:
                    id_errs.append({'kind': 'sim_attempt_mismatch', 'unit': u.to_dict(),
                                    'expected': att, 'observed': result['attempt']})
                if 'attempts' in result and result['attempts'] != att + 1:
                    id_errs.append({'kind': 'sim_attempts_mismatch', 'unit': u.to_dict(),
                                    'expected': att + 1, 'observed': result['attempts']})
                if id_errs:
                    all_receipt_errors.extend(id_errs)
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'execution_receipt: simulator identity/attempt/seed mismatch',
                                   'attempts': att + 1, 'seed': list(job['seed']), 'receipt_errors': id_errs}
                    continue

                if result.get('exception') or result.get('errors'):
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'simulator: ' + json.dumps(
                        result.get('exception') or result.get('errors'))[:500], 'attempts': att + 1, 'seed': list(job['seed'])}
                    continue
                if not result.get('boundaries') or any('truth' not in b for b in result['boundaries']):
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'missing oracle', 'attempts': att + 1, 'seed': list(job['seed'])}
                    continue
                # C1: the census sets, then the assignment -> job -> executed-command binding, positively. A binding
                # failure is terminal (never retried); a scripted suffix the driver never ran is "not reached".
                problems = [{'kind': 'census_set', 'detail': p} for p in S.binding(job, result, rows_by_vid)]
                bound = S.assignment_binding(scripts[u.template], u.assignment, job, result, rows_by_vid, facts, attempt=att)
                problems += bound['problems']
                if problems:
                    outcomes[u] = {'outcome': 'ERROR', 'reason': 'assignment_binding', 'refusal': S.ASSIGNMENT_BINDING,
                                   'binding': [dict(p, unit=u.to_dict()) for p in problems[:10]],
                                   'attempts': att + 1, 'seed': list(job['seed'])}
                    continue
                try:
                    verdict = S.reach(scripts[u.template], job, result, rows_by_vid)
                except SIM.TraceError as error:   # a driver result without a consistent ordered trace
                    outcomes[u] = {'outcome': 'ERROR', 'reason': f'trace: {error}', 'attempts': att + 1, 'seed': list(job['seed'])}
                    continue
                if verdict['reached'] and bound['truncated']:
                    verdict = {'reached': False, 'failed_step': None, 'step': 'a scripted step never ran (truncated)'}
                if verdict['reached']:
                    try:
                        expectation = derive_unit_expectation(
                            u, job, result, rows_by_vid, verdict=verdict, readers=readers,
                        )
                    except DenominatorError as error:
                        err = {'kind': 'denominator_error', 'unit': u.to_dict(), 'message': str(error)}
                        all_receipt_errors.append(err)
                        outcomes[u] = {'outcome': 'ERROR', 'reason': f'execution_receipt: {error}',
                                       'attempts': att + 1, 'seed': list(job['seed']), 'receipt_errors': [err]}
                        continue
                    outcomes[u] = {'outcome': 'REACHED', 'attempts': expectation.attempts, 'setup': job['setup'],
                                   'seed': list(expectation.seed), 'boundaries': expectation.boundaries,
                                   'job_sha256': expectation.job_sha256, 'tweaks': result.get('tweaks'),
                                   'recording_sha256': expectation.recording_sha256,
                                   'expected_values_sha256': expectation.values_sha256, 'compare': None}
                    reached.append((u, job, result))
                    chunk_expectations[u] = expectation
                    continue
                attempt[u] += 1
                if attempt[u] >= budget:
                    outcomes[u] = {'outcome': 'NOT_REACHED', 'attempts': attempt[u], 'failed_step': verdict.get('failed_step'),
                                   'step': verdict.get('step'), 'seed': list(job['seed']), 'setup': job['setup']}

            # Attach any chunk-level simulator anomalies (e.g. extra/malformed simulator results) to settled outcomes too.
            if chunk_sim_errors:
                for u, _, _ in dispatched:
                    if u in outcomes and not outcomes[u].get('receipt_errors'):
                        outcomes[u]['receipt_errors'] = list(chunk_sim_errors)
                        break

            if reached:
                try:
                    receipts = on_reached(reached)
                except Exception as error:   # noqa: BLE001 - comparison dispatch failure must refuse receipt reconciliation
                    err = {'kind': 'on_reached_exception', 'type': type(error).__name__, 'message': str(error)[:300]}
                    all_receipt_errors.append(err)
                    for u, _, _ in reached:
                        outcomes[u].setdefault('receipt_errors', []).append(err)
                else:
                    verified_by_unit, chunk_errors = reconcile_chunk_receipts(chunk_expectations, receipts)
                    all_receipt_errors.extend(chunk_errors)
                    for u, verified in verified_by_unit.items():
                        outcomes[u]['compare'] = verified
                        if verified.get('receipt_errors'):
                            outcomes[u].setdefault('receipt_errors', []).extend(verified['receipt_errors'])
                    for u in chunk_expectations:
                        if u not in verified_by_unit:
                            outcomes[u]['compare'] = None
                            outcomes[u].setdefault('receipt_errors', []).append({'kind': 'missing_receipt', 'unit': u.to_dict()})
                    orphan_errors = [e for e in chunk_errors if e.get('kind') in ('unexpected_receipt', 'malformed_receipt', 'invalid_receipts_container')]
                    if orphan_errors:
                        outcomes[reached[0][0]].setdefault('receipt_errors', []).extend(orphan_errors)
            log(f'round {round_} chunk {start // CHUNK}: {len(jobs)} simulated, {len(reached)} reached '
                f'({time.time() - started:.0f} s)')
        pending = [u for u in pending if u not in outcomes]
        log(f'round {round_}: {len(outcomes)} settled, {len(pending)} pending')
    return outcomes


# ------------------------------------------------------------------------------------------------ R5: real slots
_RECHARGE_MOVES = frozenset(('hyperbeam', 'blastburn', 'frenzyplant', 'hydrocannon'))
_LOCKED_OR_CHARGING_MOVES = frozenset((
    'solarbeam', 'skyattack', 'razorwind', 'skullbash', 'dig', 'fly', 'dive', 'bounce',
    'bide', 'outrage', 'thrash', 'petaldance', 'rollout', 'iceball', 'uproar',
))


def _is_eligible_ppless_request(moves: Sequence[Mapping], truth_current: Sequence) -> bool:
    """Positive eligibility check for the explicit Gen 3 simulator-supported PP-less active request shapes:
    Struggle (every effective slot at 0 PP or disabled), Recharge (a recharge move in effective slots), or a
    locked/charging continuation (that move in effective slots)."""
    if len(moves) != 1 or not isinstance(moves[0], Mapping) or 'pp' in moves[0]:
        return False
    move_id = S._canon(canonical_label(moves[0].get('id', '')))
    if move_id == 'struggle':
        return bool(truth_current) and all(pp == 0 or bool(disabled) for _, pp, _, disabled in truth_current)
    if move_id == 'recharge':
        return any(S._canon(m) in _RECHARGE_MOVES for m, _, _, _ in truth_current)
    if move_id in _LOCKED_OR_CHARGING_MOVES:
        return any(S._canon(m) == move_id for m, _, _, _ in truth_current)
    return False


def effective_request_problems(result: Mapping) -> list:
    """The simulator's own active request against its effective (current) slot truth: ids and PP in slot order.
    Independent of the readers; a disagreement, missing active/truth, wrong slot count, missing PP on a normal
    request, or an ineligible PP-less request refuses (REFUSE_EFFECTIVE_REQUEST)."""
    problems = []
    for index, b in enumerate(result['boundaries']):
        req = b.get('request')
        if not isinstance(req, Mapping):
            problems.append({'boundary': index, 'reason': 'malformed_request'})
            continue
        fs = req.get('forceSwitch')
        has_force_switch = any(fs) if isinstance(fs, (list, tuple)) else bool(fs)
        is_non_active = bool(req.get('wait')) or has_force_switch or bool(req.get('teamPreview'))
        if is_non_active:
            if req.get('active'):
                problems.append({'boundary': index, 'reason': 'non_active_request_carries_active'})
            continue
        active_list = req.get('active')
        if not isinstance(active_list, list) or len(active_list) != 1 or not isinstance(active_list[0], Mapping):
            problems.append({'boundary': index, 'reason': 'missing_active_request'})
            continue
        moves = active_list[0].get('moves')
        if not isinstance(moves, list) or not moves:
            problems.append({'boundary': index, 'reason': 'empty_active_moves'})
            continue
        side_pokemon = (req.get('side') or {}).get('pokemon') or []
        actives = [p for p in side_pokemon if isinstance(p, Mapping) and p.get('active')]
        if len(actives) != 1:
            problems.append({'boundary': index, 'reason': 'missing_active_member' if not actives else 'multiple_active_members'})
            continue
        name = str(actives[0].get('ident', '')).split(':', 1)[-1].strip()
        truth = ((b.get('truth') or {}).get('p1') or {}).get(name)
        if not isinstance(truth, Mapping) or not isinstance(truth.get('current'), list) or not truth['current']:
            problems.append({'boundary': index, 'member': name, 'reason': 'missing_effective_truth'})
            continue
        truth_current = truth['current']
        if any(not isinstance(m, Mapping) or 'pp' not in m for m in moves):
            if _is_eligible_ppless_request(moves, truth_current):
                continue
            problems.append({'boundary': index, 'member': name, 'reason': 'missing_or_ineligible_pp',
                             'request_moves': [m.get('id') if isinstance(m, Mapping) else None for m in moves],
                             'truth': [(S._canon(m), pp, bool(d)) for m, pp, _, d in truth_current]})
            continue
        if any(type(m.get('pp')) is not int for m in moves):
            problems.append({'boundary': index, 'member': name, 'reason': 'malformed_pp_value'})
            continue
        if len(moves) != len(truth_current):
            problems.append({'boundary': index, 'member': name, 'reason': 'slot_count_mismatch',
                             'request_slots': len(moves), 'truth_slots': len(truth_current)})
            continue
        got = [(S._canon(canonical_label(m.get('id', ''))), m['pp']) for m in moves]
        want = [(S._canon(m), pp) for m, pp, _, _ in truth_current]
        if got != want:
            problems.append({'boundary': index, 'member': name, 'reason': 'effective_slot_mismatch',
                             'request': got, 'truth': want})
    return problems


def expected_unit_keys(job: Mapping, result: Mapping, rows_by_vid: Mapping) -> set:
    """The reader keys a REACHED unit must produce: every recorded boundary, both readers, every own member and every
    real move of its census row. Derived from the assignment's census rows (named as the battle names them), not from
    any reader."""
    members = {}
    for spec in list(job['roles'].values()) + list(job['bench']):
        if spec['side'] == 'p1':
            name = result['sets']['p1'][spec['index']]['name']
            members[name.casefold()] = rows_by_vid[spec['variant_id']]['moves']
    return {(b, reader, member, move) for b in range(len(result['boundaries'])) for reader in READERS
            for member, moves in members.items() for move in moves}


def compare_readers(job: Mapping, result: Mapping, readers: Mapping[str, Callable], maximum_pp: Callable) -> dict:
    """Both real readers against the base (real-slot) oracle on every boundary and own member: an order-free bijection
    of canonical real move ids (no oracle fill for untyped Hidden Power), then PP and validity per real slot. Rejects
    extra reader members and malformed state or PP vectors by name."""
    observed, observed_values, mismatches, roster, errors = [], [], [], [], []
    for reader_name, reader in readers.items():
        for index, b in enumerate(result['boundaries']):
            prefix = tuple(result['lines'][:b['line'] + 1])
            try:
                states = reader(prefix, b['request'], maximum_pp)
                if not isinstance(states, Mapping):
                    raise TypeError(f'reader returned {type(states).__name__}')
            except Exception as error:   # noqa: BLE001 - a raising reader is a reader error, never a mechanics refusal
                errors.append({'reader': reader_name, 'boundary': index, 'type': type(error).__name__, 'message': str(error)[:300]})
                continue
            expected_members = {name.casefold() for name in b['truth']['p1']}
            for raw_key in sorted(states, key=lambda x: str(x).casefold()):
                norm_key = str(raw_key).casefold()
                if norm_key not in expected_members:
                    extra_state = states[raw_key]
                    extra_labels = (list(extra_state[0])
                                    if isinstance(extra_state, (tuple, list)) and len(extra_state) == 2
                                    and isinstance(extra_state[0], (tuple, list)) else None)
                    roster.append({'reader': reader_name, 'boundary': index, 'member': norm_key,
                                   'kind': 'extra_member', 'expected_ids': [], 'observed_ids': extra_labels})
            for name, truth in b['truth']['p1'].items():
                member = name.casefold()
                state = states.get(member)
                want = {m: pp for m, pp, _ in truth['base']}
                if state is None:
                    roster.append({'reader': reader_name, 'boundary': index, 'member': member, 'kind': 'missing',
                                   'expected_ids': sorted(want), 'observed_ids': None})
                    continue
                if not isinstance(state, (tuple, list)) or len(state) != 2:
                    errors.append({'reader': reader_name, 'boundary': index, 'member': member,
                                   'type': 'MalformedState',
                                   'message': f'expected (labels, pps) pair, got {type(state).__name__}'})
                    continue
                labels, pps = state
                if not isinstance(labels, (tuple, list)):
                    errors.append({'reader': reader_name, 'boundary': index, 'member': member,
                                   'type': 'MalformedLabels',
                                   'message': f'labels must be a list or tuple, got {type(labels).__name__}'})
                    continue
                got_ids = [canonical_label(x) for x in labels]
                if pps is not None:
                    if (not isinstance(pps, (tuple, list)) or len(pps) != len(got_ids)
                            or any(type(p) is not int for p in pps)):
                        errors.append({'reader': reader_name, 'boundary': index, 'member': member,
                                       'type': 'MalformedPP',
                                       'message': f'pp vector invalid for {len(got_ids)} labels: {pps!r}'[:300]})
                        continue
                if Counter(got_ids) != Counter(list(want)):
                    if len(set(got_ids)) < len(got_ids):
                        kind = 'duplicate'
                    elif len(got_ids) == len(want):
                        kind = 'wrong'
                    elif len(got_ids) > len(want):
                        kind = 'extra'
                    else:
                        kind = 'missing'
                    roster.append({'reader': reader_name, 'boundary': index, 'member': member, 'kind': kind,
                                   'expected_ids': sorted(want), 'observed_ids': got_ids})
                for slot, move in enumerate(got_ids):
                    key = (index, reader_name, member, move)
                    observed.append(key)
                    expected_pp = want.get(move)
                    got = None if pps is None else pps[slot]
                    observed_values.append((key, SlotValue(move=move, pp=got, valid=(got is not None))))
                    if expected_pp is None or got != expected_pp:
                        mismatches.append({'reader': reader_name, 'boundary': index, 'member': member, 'move': move,
                                           'expected': expected_pp, 'observed': got,
                                           'kind': 'invalid' if got is None else 'value'})
    return {'observed': observed, 'observed_values': observed_values,
            'mismatches': mismatches, 'roster': roster, 'errors': errors}


# ------------------------------------------------------------------------------------------------ R6: adapter leg
def adapter_units(templates: Sequence[str], expected: Mapping[str, Sequence[tuple]]) -> list:
    """The frozen representative rule: per template, the recorded example (the pinned assignment) and the first
    assignment of the template's sorted expected population. Chosen before any adapter or reader runs."""
    out = []
    for template in sorted(templates):
        out.append((template, ()))
        population = sorted(expected.get(template) or ())
        if population and population[0] != ():
            out.append((template, tuple(population[0])))
    return out


def _expected_unit_members(result: Mapping) -> list[str]:
    """Own member identities for one battle, derived from simulator sets/oracle independently of the consumed request
    whenever present."""
    sets_p1 = (result.get('sets') or {}).get('p1')
    if isinstance(sets_p1, Sequence) and sets_p1:
        return [str(m['name']).casefold() for m in sets_p1]
    boundaries = result.get('boundaries') or []
    if boundaries:
        truth_p1 = ((boundaries[0].get('truth') or {}).get('p1'))
        if isinstance(truth_p1, Mapping) and truth_p1:
            return [str(name).casefold() for name in truth_p1]
        pokemon = ((boundaries[0].get('request') or {}).get('side') or {}).get('pokemon') or []
        return [str(p.get('ident', '')).split(':', 1)[-1].strip().casefold() for p in pokemon]
    return []


def adapter_obligations(units: Sequence[tuple], results: Mapping,
                        actionable: Callable[[Mapping], bool]) -> tuple[set, list, dict]:
    """Independently derive the adapter leg's expected key set ``(unit, decision_boundary, reader, member)`` and
    validate full raw-request reconciliation (including trailing raw requests), explicit WAIT non-decisions, non-empty
    decision counts per representative, and member-identity consistency."""
    expected: set = set()
    errors: list = []
    decisions_by_unit: dict = {}
    members_by_unit: dict = {}
    wait_total = 0
    for template, assignment in units:
        name = assignment_key(template, assignment)
        result = results.get(name)
        if result is None:
            errors.append({'unit': name, 'adapter_error': 'no REACHED battle for the representative'})
            continue
        boundaries = result.get('boundaries') or []
        if not boundaries:
            errors.append({'unit': name, 'adapter_error': 'representative battle has no boundaries'})
            continue
        raw = result.get('raw_lines')
        if not isinstance(raw, Sequence):
            errors.append({'unit': name, 'adapter_error': 'representative battle has no raw_lines'})
            continue
        raw_req_indices = [idx for idx, line in enumerate(raw) if isinstance(line, str) and line.startswith('|request|')]
        recorded_req_indices = [b.get('raw_line') for b in boundaries]
        if raw_req_indices != recorded_req_indices:
            errors.append({
                'unit': name,
                'adapter_error': (f'raw request indices {raw_req_indices} differ from recorded boundary raw_lines '
                                  f'{recorded_req_indices}'),
            })
            continue
        members = _expected_unit_members(result)
        if not members:
            errors.append({'unit': name, 'adapter_error': 'representative battle has no own member identities'})
            continue
        decisions = []
        unit_bad = False
        for i, b in enumerate(boundaries):
            raw_idx = recorded_req_indices[i]
            req = b['request']
            if not raw[raw_idx].startswith('|request|') or json.loads(raw[raw_idx][len('|request|'):]) != req:
                errors.append({'unit': name, 'adapter_error': f'the raw request at {raw_idx} differs from boundary {i}'})
                unit_bad = True
                break
            req_members = [str(p.get('ident', '')).split(':', 1)[-1].strip().casefold()
                           for p in (req.get('side') or {}).get('pokemon') or []]
            if set(req_members) != set(members):
                errors.append({'unit': name, 'adapter_error': f'boundary {i} request members {req_members} differ from {members}'})
                unit_bad = True
                break
            is_wait = bool(req.get('wait'))
            is_decision = bool(actionable(req))
            if is_wait and is_decision:
                errors.append({'unit': name, 'adapter_error': f'WAIT boundary {i} was classified as actionable'})
                unit_bad = True
                break
            if not is_wait and not is_decision:
                errors.append({'unit': name, 'adapter_error': f'non-WAIT boundary {i} was skipped as non-decision'})
                unit_bad = True
                break
            if is_decision:
                decisions.append(i)
            else:
                wait_total += 1
        if unit_bad:
            continue
        if not decisions:
            errors.append({'unit': name, 'adapter_error': 'representative has zero actionable decision boundaries'})
            continue
        decisions_by_unit[name] = decisions
        members_by_unit[name] = members
        expected |= {(name, i, r, m) for i in decisions for r in READERS for m in members}
    return expected, errors, {'decisions': decisions_by_unit, 'members': members_by_unit, 'wait_boundaries': wait_total}


def check_adapter_observations(expected: set, observed: Sequence[tuple], differences: Sequence[dict], *,
                               units_count: int, rows: Sequence[dict], wait_boundaries: int = 0) -> dict:
    """Production adapter keyset and equivalence checker over independently derived ``expected`` obligations and
    actual ``observed`` comparison receipts."""
    counts = Counter(observed)
    missing, extra = sorted(expected - set(counts)), sorted(set(counts) - expected)
    duplicate = sorted(k for k, n in counts.items() if n > 1)
    diff_list = list(differences)
    refusals = []
    if not expected or missing:
        refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
    if extra:
        refusals.append('REFUSE_ADAPTER_KEYSET_EXTRA')
    if duplicate:
        refusals.append('REFUSE_ADAPTER_KEYSET_DUPLICATE')
    if any('adapter_error' in d for d in diff_list):
        refusals.append('REFUSE_ADAPTER_ERROR')
    if any('adapter_error' not in d for d in diff_list):
        refusals.append('REFUSE_ADAPTER_EQUIVALENCE')
    return {'units': units_count, 'expected_keys': len(expected), 'observed_keys': len(observed),
            'wait_boundaries': wait_boundaries,
            'missing': missing[:50], 'extra': extra[:50], 'duplicate': duplicate[:50],
            'differences': diff_list[:100], 'difference_count': len(diff_list), 'rows_sha256': _sha(list(rows)),
            'refusals': refusals}


def adapter_leg(units: Sequence[tuple], results: Mapping, encoder_catalog, readers: Mapping[str, Callable],
                maximum_pp: Callable, actionable: Callable[[Mapping], bool], *,
                observe_hook: Callable[[list, list], None] | None = None) -> dict:
    """Each representative battle through the production JaxRecordedAdapter exactly as the live backend ingests it:
    the raw owner channel split at its requests, every non-request segment fed, and an encode only at an actionable
    request (WAIT requests are explicitly parsed as non-decisions and never enter the adapter's own history). The
    encoded own columns are compared with both readers' outputs against independently derived obligations."""
    import numpy as np
    from pokezero import showdown as SD
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter
    pp_cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_OFFSET + i) for i in range(4)]
    valid_cols = [SD.v4_numeric_index(SD.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + i) for i in range(4)]
    count_col = SD.v4_numeric_index(SD.NUMERIC_REVEALED_MOVE_COUNT)
    cat_cols = [SD.CATEGORY_BELIEF_MOVE_OFFSET + i for i in range(4)]
    moves_catalog = encoder_catalog.self_moves.moves
    top = np.asarray(encoder_catalog.self_moves.device.max_pp)
    category = np.asarray(encoder_catalog.self_moves.device.category)
    expected, obl_errors, meta = adapter_obligations(units, results, actionable)
    observed, differences, rows = [], list(obl_errors), []
    adapter = JaxRecordedAdapter(encoder_catalog, owner_side=0)
    for n, (template, assignment) in enumerate(units, 1):
        name = assignment_key(template, assignment)
        if name not in meta['decisions']:
            continue
        result = results[name]
        decisions = meta['decisions'][name]
        try:
            adapter.reset(stream_id=n, battle_id=f'source-guard-adapter-{n}')
            raw = result['raw_lines']
            requests = [b['raw_line'] for b in result['boundaries']]
            fed = 0
            for index, b in enumerate(result['boundaries']):
                segment = tuple(raw[fed:requests[index]])
                if any(x.startswith('|request|') for x in segment):
                    raise ValueError('a request inside a fed segment')
                if segment:
                    adapter.feed(segment)
                fed = requests[index] + 1
                if index not in decisions:
                    continue
                out = adapter.encode(b['request'], owner_side=0)
                numeric, categorical = np.asarray(out['numeric_features']), np.asarray(out['categorical_ids'])
                prefix = tuple(result['lines'][:b['line'] + 1])
                for reader_name, reader in readers.items():
                    states = reader(prefix, b['request'], maximum_pp)
                    for i, row in enumerate(b['request']['side']['pokemon']):
                        member = row['ident'].split(':', 1)[-1].strip().casefold()
                        moves, pps = states.get(member, ([], None))
                        order = sorted(range(len(moves)), key=lambda k: moves_catalog.move_id(moves[k]))
                        want_pp, want_valid, want_cat = [0.0] * 4, [0.0] * 4, [0] * 4
                        for bucket, k in enumerate(order):
                            mid = moves_catalog.move_id(moves[k])
                            want_cat[bucket] = int(category[mid])
                            if pps is not None:
                                want_valid[bucket] = 1.0
                                want_pp[bucket] = float(np.float32(min(1.0, max(0, pps[k]) / max(int(top[mid]), 1))))
                        got = {'pp': [float(x) for x in numeric[1 + i, pp_cols]],
                               'valid': [float(x) for x in numeric[1 + i, valid_cols]],
                               'category': [int(x) for x in categorical[1 + i, cat_cols]],
                               'count': float(numeric[1 + i, count_col])}
                        want = {'pp': want_pp, 'valid': want_valid, 'category': want_cat, 'count': float(len(moves))}
                        observed.append((name, index, reader_name, member))
                        rows.append({'unit': name, 'boundary': index, 'reader': reader_name, 'member': member, **got})
                        if got != want:
                            differences.append({'unit': name, 'boundary': index, 'reader': reader_name, 'member': member,
                                                'observed': got, 'expected': want})
            trailing = raw[fed:]
            if any(isinstance(x, str) and x.startswith('|request|') for x in trailing):
                raise ValueError('trailing raw request after the final recorded boundary')
        except Exception as error:   # noqa: BLE001 - an adapter refusal is a difference by name, with its cause
            cause = error.__cause__ or error.__context__
            differences.append({'unit': name, 'adapter_error': f'{type(error).__name__}: {error}',
                                'cause': None if cause is None else f'{type(cause).__name__}: {cause}'})
    if observe_hook is not None:
        observe_hook(observed, rows)
    return check_adapter_observations(expected, observed, differences, units_count=len(units), rows=rows,
                                      wait_boundaries=meta['wait_boundaries'])


# ------------------------------------------------------------------------------------------------ population
def _branch_template_name(B, branch, context: str) -> str:
    tpl = B.template_name(branch, context) if hasattr(B, 'template_name') else None
    return tpl if isinstance(tpl, str) else template_of(branch.name, context)


def required_template_roster(
    B,
    registration: Mapping | None,
    registered_witnesses: Mapping | None = None,
    *,
    census: Mapping | None = None,
    subset_branches: bool = False,
) -> list[str]:
    """The independently frozen required-template roster.

    In qualifying / full runs (``subset_branches=False``), this is every registered branch/context in
    ``B.BRANCHES`` not registered absent in ``registration['absent']``, unioned with any registered
    witness templates (independent of ``B.required``, ``B.fillers``, ``expected`` and ``production``).
    In diagnostic subset runs where ``inject['branches']`` restricts active branches while retaining
    all branch names for allowlist validation, restricts to branches active under that injected table
    unioned with registered witness templates."""
    absent = set((registration or {}).get('absent') or ())
    if subset_branches and census is not None:
        roster = {
            _branch_template_name(B, b, ctx)
            for b in B.BRANCHES
            if b.name not in absent and B.required(b, census)
            for ctx in b.contexts
        }
    else:
        roster = {
            _branch_template_name(B, b, ctx)
            for b in B.BRANCHES
            if b.name not in absent
            for ctx in b.contexts
        }
    if isinstance(registered_witnesses, Mapping):
        roster |= {t for t in (registered_witnesses.get('witnesses') or ()) if isinstance(t, str)}
    return sorted(roster)


def population(expected: Mapping, production: Mapping, *, roster: Sequence[str] | None = None) -> dict:
    """Exact accounting of the independently derived expected population against the production enumeration, both
    {template: [assignment, ...]} with assignments as tuples of (role, variant_id, move|None).

    When ``roster`` is given, the active template set of both ``expected`` and ``production`` must equal that
    independently frozen roster; any missing or extra template refuses with ``REFUSE_TEMPLATE_ROSTER``."""
    refusals, detail = [], {}
    all_templates = set(expected) | set(production)
    roster_missing, roster_extra = [], []
    if roster is not None:
        roster_set = set(roster)
        all_templates |= roster_set
        roster_missing = sorted(t for t in roster_set if not (expected.get(t) or ()) or not (production.get(t) or ()))
        roster_extra = sorted((set(expected) | set(production)) - roster_set)
    for template in sorted(all_templates):
        e = Counter(map(tuple, expected.get(template) or ()))
        p = Counter(map(tuple, production.get(template) or ()))
        missing, extra = sorted(set(e) - set(p)), sorted(set(p) - set(e))
        dup = sorted(k for k, n in (e + p).items() if e[k] > 1 or p[k] > 1)
        if missing or extra or dup:
            detail[template] = {'missing': missing[:20], 'extra': extra[:20], 'duplicate': dup[:20],
                                'counts': [len(missing), len(extra), len(dup)]}
    if any(d['counts'][0] for d in detail.values()):
        refusals.append('REFUSE_KEYSET_MISSING')
    if any(d['counts'][1] for d in detail.values()):
        refusals.append('REFUSE_KEYSET_EXTRA')
    if any(d['counts'][2] for d in detail.values()):
        refusals.append('REFUSE_KEYSET_DUPLICATE')
    if roster_missing or roster_extra:
        refusals.append('REFUSE_TEMPLATE_ROSTER')
    out = {'refusals': refusals, 'differences': detail,
           'expected': sum(len(v) for v in expected.values()), 'production': sum(len(v) for v in production.values())}
    if roster is not None:
        out.update(roster=sorted(set(roster)), roster_missing=roster_missing, roster_extra=roster_extra)
    return out


# ------------------------------------------------------------------------------------------------ drift witnesses
def witness_check(outcomes: Mapping, units: Sequence, registered: Mapping | None,
                  runtime: Mapping | None = None) -> tuple[list, dict]:
    """Each pinned assignment (the recorded example) must reproduce its registered recording digest in this run, and
    the registered witness document's runtime metadata (schema, Node version & binary sha256, driver sha256, and
    mechanics revision) must equal this run's (refusing REFUSE_WITNESS_RUNTIME on any difference).

    Supports both legacy ``(template, assignment)`` tuples and ``UnitIdentity(role, branch, context, assignment)``
    objects (selecting witnesses strictly by ``unit.role == 'witness'``)."""
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G
    current = {}
    for i, unit in enumerate(units):
        if hasattr(unit, 'role'):
            if getattr(unit, 'role', None) != 'witness':
                continue
            template = getattr(unit, 'template', None) or template_of(unit.branch, unit.context)
            o = outcomes.get(unit, outcomes.get(i, {}))
        else:
            template, assignment = unit
            if assignment != ():
                continue
            o = outcomes.get(i, {})
        if o.get('outcome') == 'REACHED':
            current[template] = {'setup': o['setup'], 'seed': o['seed'], 'recording_sha256': o['recording_sha256']}
    if registered is None:
        return ['REFUSE_WITNESS_UNREGISTERED'], {'current': current}
    expected = runtime if runtime is not None else {
        'schema': WITNESS_SCHEMA,
        'mechanics_revision': G.MECHANICS_REVISION,
        'driver_sha256': SIM.DRIVER_SHA256,
        'node': {'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256},
    }
    runtime_diff = {}
    for field in ('schema', 'mechanics_revision', 'driver_sha256'):
        if registered.get(field) != expected.get(field):
            runtime_diff[field] = {'registered': registered.get(field), 'current': expected.get(field)}
    reg_node = registered.get('node')
    exp_node = expected.get('node') or {}
    if not isinstance(reg_node, Mapping):
        runtime_diff['node'] = {'registered': reg_node, 'current': dict(exp_node)}
    else:
        for subfield in ('version', 'sha256'):
            if reg_node.get(subfield) != exp_node.get(subfield):
                runtime_diff[f'node.{subfield}'] = {'registered': reg_node.get(subfield), 'current': exp_node.get(subfield)}
    reg_witnesses = registered.get('witnesses')
    if not isinstance(reg_witnesses, Mapping):
        runtime_diff['witnesses'] = {'registered': type(reg_witnesses).__name__, 'current': 'dict'}
        reg_witnesses = {}
    drift = {t: {'registered': reg_witnesses.get(t), 'current': current.get(t)}
             for t in sorted(set(reg_witnesses) | set(current))
             if reg_witnesses.get(t) != current.get(t)}
    refusals = []
    if runtime_diff:
        refusals.append('REFUSE_WITNESS_RUNTIME')
    if drift:
        refusals.append('REFUSE_WITNESS_DRIFT')
    return refusals, {'drift': drift, 'runtime_diff': runtime_diff, 'witnesses': len(current)}


def executed_build_check(census: Mapping, registration: Mapping | None,
                         driver_build: Mapping | None = None) -> tuple[list, dict]:
    """Compare the census's executed scan digest and compiled simulator tree — and, when battles ran, the driver's
    verified loaded implementation set — against the registered simulation build expectation."""
    reg_executed = (registration or {}).get('executed_sha256')
    reg_tree = (registration or {}).get('compiled_tree_sha256')
    executed = census.get('executed') if isinstance(census.get('executed'), Mapping) else {}
    got_executed = executed.get('sha256')
    got_tree = executed.get('compiled_tree_sha256')
    differences = {}
    if not reg_executed or got_executed != reg_executed:
        differences['executed_sha256'] = {'registered': reg_executed, 'observed': got_executed}
    if not reg_tree or got_tree != reg_tree:
        differences['compiled_tree_sha256'] = {'registered': reg_tree, 'observed': got_tree}
    driver_summary = None
    if driver_build is not None:
        driver_summary = {k: v for k, v in driver_build.items() if not str(k).startswith('_')}
        if not driver_build.get('ok'):
            differences['driver'] = {'error': driver_build.get('error') or 'driver build not verified',
                                     'compiled_tree_sha256': driver_build.get('compiled_tree_sha256')}
        elif driver_build.get('compiled_tree_sha256') != reg_tree:
            differences['driver_compiled_tree_sha256'] = {'registered': reg_tree,
                                                          'observed': driver_build.get('compiled_tree_sha256')}
        elif int(driver_build.get('batches') or 0) > 0 and int(driver_build.get('files') or 0) <= 0:
            differences['driver'] = {'error': 'driver reported zero loaded files'}
    detail = {
        'registered_executed_sha256': reg_executed,
        'observed_executed_sha256': got_executed,
        'registered_compiled_tree_sha256': reg_tree,
        'observed_compiled_tree_sha256': got_tree,
        'driver': driver_summary,
        'differences': differences,
    }
    return (['REFUSE_EXECUTED_BUILD'] if differences else []), detail


# ------------------------------------------------------------------------------------------------ provenance & workers
IDENTITY = HERE / 'a2_source_guard_identity.json'
# Mandatory roster defined OUTSIDE the manifest (F12 4.1): readers, production catalog & encoder composition,
# _actionable and its delegate, checker modules, and frozen inputs.
MANDATORY_READERS = {
    'pokezero.own_moves': 'src/pokezero/own_moves.py',
    'gpu_engine.private_self_moves': 'gpu_engine/private_self_moves.py',
    'gpu_engine.public_wire': 'gpu_engine/public_wire.py',
    'pokezero.recorded_encoder_runner': 'src/pokezero/recorded_encoder_runner.py',
    'pokezero.belief': 'src/pokezero/belief.py',
    'gpu_engine.public_moves': 'gpu_engine/public_moves.py',
    'gpu_engine.public_belief': 'gpu_engine/public_belief.py',
    'gpu_engine.v4_encoder': 'gpu_engine/v4_encoder.py',
    'pokezero.live_protocol_actor': 'src/pokezero/live_protocol_actor.py',
    'pokezero.local_showdown': 'src/pokezero/local_showdown.py',
    'pokezero.dex': 'src/pokezero/dex.py',
    'pokezero.set_source': 'src/pokezero/set_source.py',
    'pokezero.showdown': 'src/pokezero/showdown.py',
}
MANDATORY_CHECKER = {
    'gpu_engine.a2_source_census': 'gpu_engine/a2_source_census.py',
    'gpu_engine.a2_source_guard': 'gpu_engine/a2_source_guard.py',
    'gpu_engine.a2_source_guard_branches': 'gpu_engine/a2_source_guard_branches.py',
    'gpu_engine.a2_source_guard_run': 'gpu_engine/a2_source_guard_run.py',
    'gpu_engine.a2_source_guard_scripts': 'gpu_engine/a2_source_guard_scripts.py',
    'gpu_engine.a2_source_guard_sim': 'gpu_engine/a2_source_guard_sim.py',
    'gpu_engine.a2_source_guard_expected': 'gpu_engine/a2_source_guard_expected.py',
    'gpu_engine.a2_source_guard_diagnostic': 'gpu_engine/a2_source_guard_diagnostic.py',
    'gpu_engine.a2_source_guard_obligations': 'gpu_engine/a2_source_guard_obligations.py',
}
MANDATORY_INPUTS = (
    'gpu_engine/a2_source_guard_allowlist.json',
    'gpu_engine/a2_source_guard_impossible.json',
    'gpu_engine/a2_source_guard_registration.json',
    'gpu_engine/a2_source_guard_witnesses.json',
    'gpu_engine/a2_source_guard_branch_spec.json',
    'gpu_engine/a2_source_guard_mutation_roster.json',
    'tests/test_gpu_engine_a2_source_guard_mutations.py',
    'tests/fixtures/a2_guard_negative_readers/census_subset.json',
    'tests/fixtures/a2_guard_negative_readers/own_moves_c2950dbbb.py',
    'tests/fixtures/a2_guard_negative_readers/belief_c2950dbbb.py',
    'tests/fixtures/a2_guard_negative_readers/readers.py',
    'tests/fixtures/a2_guard_negative_readers/private_self_moves_c2950dbbb.py',
    'scripts/a2_source_guard_tree_diff.py',
    'gpu_engine/a2_source_guard_carry_forward.json',
)
READER_MODULES = tuple(MANDATORY_READERS)


class WorkerProvenanceError(RuntimeError):
    """Raised inside a spawned reader worker when provenance or runtime binding fails."""

    def __init__(self, refusals: Sequence[str], detail: Mapping | None = None):
        self.refusals = list(refusals)
        self.detail = dict(detail or {})
        super().__init__(f"worker provenance refused: {', '.join(self.refusals)}")


def _catalog_digest(catalog) -> str:
    import numpy as np
    return _sha({
        'names': list(catalog.moves.names),
        'max_pp': [int(x) for x in np.asarray(catalog.device.max_pp).tolist()],
        'move_binding': [int(x) for x in np.asarray(catalog.device.move_binding).tolist()],
    })


def _pressure_species_digest(source) -> str:
    from pokezero import own_moves
    if not hasattr(own_moves, 'pressure_species'):
        raise WorkerProvenanceError(['REFUSE_READER_IDENTITY'], {'why': 'pokezero.own_moves lacks pressure_species'})
    return _sha(sorted(own_moves.pressure_species(source)))


def module_identity(names: Sequence[str], *, checkout_root: Path = REPO_ROOT) -> dict:
    """Import and hash each module, verifying its resolved origin lies inside ``checkout_root`` and recording only
    its normalized repo-relative POSIX origin (never an absolute path) and content sha256."""
    import importlib
    root = Path(checkout_root).resolve()
    out = {}
    for name in names:
        try:
            module = importlib.import_module(name)
        except Exception as error:   # noqa: BLE001
            out[name] = {'sha256': None, 'origin': None, 'inside_checkout': False, 'error': f'{type(error).__name__}: {error}'[:200]}
            continue
        spec = getattr(module, '__spec__', None)
        raw_origin = getattr(spec, 'origin', None) if spec is not None else getattr(module, '__file__', None)
        if not raw_origin or raw_origin in ('built-in', 'frozen'):
            out[name] = {'sha256': None, 'origin': None, 'inside_checkout': False}
            continue
        origin = Path(raw_origin).resolve()
        try:
            rel = origin.relative_to(root).as_posix()
            inside = True
        except ValueError:
            rel = None
            inside = False
        digest = hashlib.sha256(origin.read_bytes()).hexdigest() if origin.is_file() else None
        out[name] = {'sha256': digest, 'origin': rel, 'inside_checkout': inside}
    return out


def repo_import_closure(*, checkout_root: Path = REPO_ROOT) -> dict:
    """Normalized repo-relative origins and sha256s of every currently imported repository module under
    ``checkout_root`` (never third-party installations, never absolute paths)."""
    root = Path(checkout_root).resolve()
    entries = {}
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        spec = getattr(mod, '__spec__', None)
        raw = getattr(spec, 'origin', None) if spec is not None else getattr(mod, '__file__', None)
        if not raw or raw in ('built-in', 'frozen'):
            continue
        try:
            p = Path(raw).resolve()
            rel = p.relative_to(root).as_posix()
        except (OSError, ValueError):
            continue
        if p.is_file():
            entries[name] = {'origin': rel, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
    ordered = sorted(entries.items())
    return {'modules': len(ordered), 'sha256': _sha(ordered), 'origins': {k: v['sha256'] for k, v in ordered},
            'paths': {v['origin']: v['sha256'] for _, v in ordered}}


def source_tree_sha256(root: Path) -> str:
    """Deterministic SHA-256 over all files, symlinks, and empty dirs under ``root``, matching the qualifying runner's
    ``tree_sha256`` algorithm byte for byte."""
    base = Path(root).resolve()
    entries = []
    for cur, dirs, files in os.walk(base):
        dirs.sort()
        files.sort()
        rel_cur = Path(cur).relative_to(base).as_posix()
        if rel_cur != '.':
            entries.append(('D', rel_cur, None))
        for name in files:
            p = Path(cur) / name
            rel = p.relative_to(base).as_posix()
            if p.is_symlink():
                entries.append(('L', rel, os.readlink(p)))
            else:
                entries.append(('F', rel, p))
    entries.sort(key=lambda x: (x[1], x[0]))
    h = hashlib.sha256()
    for kind, rel, payload in entries:
        h.update(f'{kind}\0{rel}\0'.encode())
        if kind == 'L':
            h.update(payload.encode() + b'\0')
        elif kind == 'F':
            sz = payload.stat().st_size
            h.update(f'{sz}\0'.encode())
            with open(payload, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
    return h.hexdigest()


def verify_qualifying_receipt(guard_document: Mapping, runner_receipt: Mapping | None, *,
                              declared_commit: str | None,
                              declared_archive_sha256: str | None) -> tuple[list, dict]:
    """Final post-run verifier binding a completed qualifying ``guard.json`` to the qualifying runner's
    ``--qualifying`` receipt and independently supplied declarations:
    - guard document: qualifying ``SCHEMA``, ``qualifying is True``, explicit empty ``refusals``, ``error is None``,
      ``source_record_verified is True``, and ``source_mutated is False``;
    - runner receipt: ``qualifying is True``, ``status == 'exited'``, ``exit_status == 0``, and
      ``source_mutated is False``;
    - both documents' commit (40-hex) and archive digest (64-hex) match each other and the required
      ``declared_commit`` and ``declared_archive_sha256``;
    - all four source tree digests (guard before/after and runner before/after) are present, 64-hex, and equal."""
    if not isinstance(guard_document, Mapping):
        return ['REFUSE_SOURCE_ARCHIVE_MISSING'], {'why': 'guard document missing'}
    if not isinstance(runner_receipt, Mapping):
        return ['REFUSE_SOURCE_ARCHIVE_MISSING'], {'why': 'runner receipt missing'}
    refusals, diff = [], {}

    if guard_document.get('schema') != SCHEMA:
        diff['guard_schema'] = {'expected': SCHEMA, 'observed': guard_document.get('schema')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    if guard_document.get('qualifying') is not True:
        diff['guard_qualifying'] = {'expected': True, 'observed': guard_document.get('qualifying')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    g_refusals = guard_document.get('refusals')
    if 'refusals' not in guard_document or not isinstance(g_refusals, (list, tuple)) or len(g_refusals) != 0:
        diff['guard_refusals'] = {
            'expected': [],
            'observed': g_refusals if 'refusals' in guard_document else '<missing>',
        }
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    if 'error' not in guard_document or guard_document.get('error') is not None:
        diff['guard_error'] = {
            'expected': None,
            'observed': guard_document.get('error') if 'error' in guard_document else '<missing>',
        }
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')

    raw_prov = guard_document.get('source_provenance')
    if isinstance(raw_prov, Mapping):
        prov = raw_prov
    else:
        prov = {}
        diff['source_provenance'] = 'missing'
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    if prov.get('source_record_verified') is not True:
        diff['source_record_verified'] = {'expected': True, 'observed': prov.get('source_record_verified')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    if prov.get('source_mutated') is not False:
        diff['guard_source_mutated'] = {'expected': False, 'observed': prov.get('source_mutated')}
        refusals.append('REFUSE_SOURCE_MUTATED')

    if runner_receipt.get('qualifying') is not True:
        diff['qualifying'] = {'expected': True, 'observed': runner_receipt.get('qualifying')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    if runner_receipt.get('source_mutated') is not False:
        diff['source_mutated'] = {'expected': False, 'observed': runner_receipt.get('source_mutated')}
        refusals.append('REFUSE_SOURCE_MUTATED')
    exit_status = runner_receipt.get('exit_status')
    if runner_receipt.get('status') != 'exited' or isinstance(exit_status, bool) or exit_status != 0:
        diff['exit'] = {'status': runner_receipt.get('status'), 'exit_status': exit_status}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')

    declared_commit_ok = isinstance(declared_commit, str) and bool(_HEX40.fullmatch(declared_commit))
    declared_archive_ok = isinstance(declared_archive_sha256, str) and bool(_HEX64.fullmatch(declared_archive_sha256))
    if not declared_commit_ok:
        diff['declared_commit'] = {'expected': '40-hex', 'observed': declared_commit}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING' if declared_commit is None else 'REFUSE_SOURCE_ARCHIVE_MISMATCH')
    if not declared_archive_ok:
        diff['declared_archive_sha256'] = {'expected': '64-hex', 'observed': declared_archive_sha256}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING' if declared_archive_sha256 is None else 'REFUSE_SOURCE_ARCHIVE_MISMATCH')

    r_commit = runner_receipt.get('commit')
    r_archive = runner_receipt.get('archive_sha256')
    g_commit = prov.get('source_commit')
    g_archive = prov.get('archive_sha256')
    r_commit_ok = isinstance(r_commit, str) and bool(_HEX40.fullmatch(r_commit))
    r_archive_ok = isinstance(r_archive, str) and bool(_HEX64.fullmatch(r_archive))
    g_commit_ok = isinstance(g_commit, str) and bool(_HEX40.fullmatch(g_commit))
    g_archive_ok = isinstance(g_archive, str) and bool(_HEX64.fullmatch(g_archive))
    if not r_commit_ok or not r_archive_ok:
        diff['identity'] = {'commit': r_commit, 'archive_sha256': r_archive}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    if (not g_commit_ok or (r_commit_ok and g_commit != r_commit)
            or (declared_commit_ok and (r_commit != declared_commit or g_commit != declared_commit))):
        diff['commit'] = {'receipt': r_commit, 'guard': g_commit, 'declared': declared_commit}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    if (not g_archive_ok or (r_archive_ok and g_archive != r_archive)
            or (declared_archive_ok and (r_archive != declared_archive_sha256 or g_archive != declared_archive_sha256))):
        diff['archive_sha256'] = {'receipt': r_archive, 'guard': g_archive, 'declared': declared_archive_sha256}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')

    tb = runner_receipt.get('source_tree_sha256_before')
    ta = runner_receipt.get('source_tree_sha256_after')
    gtb = prov.get('source_tree_sha256_before')
    gta = prov.get('source_tree_sha256_after')
    tb_ok = isinstance(tb, str) and bool(_HEX64.fullmatch(tb))
    ta_ok = isinstance(ta, str) and bool(_HEX64.fullmatch(ta))
    gtb_ok = isinstance(gtb, str) and bool(_HEX64.fullmatch(gtb))
    gta_ok = isinstance(gta, str) and bool(_HEX64.fullmatch(gta))
    if not tb_ok or not ta_ok:
        diff['runner_tree'] = {'before': tb, 'after': ta}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    elif tb != ta:
        diff['runner_tree'] = {'before': tb, 'after': ta}
        refusals.append('REFUSE_SOURCE_MUTATED')
    if not gtb_ok or not gta_ok:
        diff['guard_tree'] = {'before': gtb, 'after': gta}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    elif gtb != gta:
        diff['guard_tree'] = {'before': gtb, 'after': gta}
        refusals.append('REFUSE_SOURCE_MUTATED')
    if tb_ok and ta_ok and gtb_ok and gta_ok and not (gtb == gta == tb == ta):
        diff['tree_match'] = {'runner_before': tb, 'runner_after': ta, 'guard_before': gtb, 'guard_after': gta}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')

    return sorted(set(refusals)), {'differences': diff, 'commit': r_commit, 'archive_sha256': r_archive}


def verify_preliminary_receipt(source_provenance: Mapping, runner_receipt: Mapping | None, *,
                               declared_commit: str | None = None,
                               declared_archive_sha256: str | None = None) -> tuple[list, dict]:
    """Preliminary pre-exit runner-receipt check for ``source_archive_check`` before the guard document is
    finalized. Never substitutes for the final post-run ``verify_qualifying_receipt``."""
    if not isinstance(runner_receipt, Mapping):
        return ['REFUSE_SOURCE_ARCHIVE_MISSING'], {'why': 'runner receipt missing'}
    prov = source_provenance if isinstance(source_provenance, Mapping) else {}
    refusals, diff = [], {}
    if runner_receipt.get('qualifying') is not True:
        diff['qualifying'] = {'expected': True, 'observed': runner_receipt.get('qualifying')}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    if runner_receipt.get('source_mutated') is not False:
        diff['source_mutated'] = {'expected': False, 'observed': runner_receipt.get('source_mutated')}
        refusals.append('REFUSE_SOURCE_MUTATED')
    r_commit = runner_receipt.get('commit')
    r_archive = runner_receipt.get('archive_sha256')
    g_commit = prov.get('source_commit')
    g_archive = prov.get('archive_sha256')
    if not isinstance(r_commit, str) or not _HEX40.fullmatch(r_commit) or not isinstance(r_archive, str) or not _HEX64.fullmatch(r_archive):
        diff['identity'] = {'commit': r_commit, 'archive_sha256': r_archive}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
    else:
        if g_commit != r_commit or (declared_commit is not None and r_commit != declared_commit):
            diff['commit'] = {'receipt': r_commit, 'guard': g_commit, 'declared': declared_commit}
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
        if g_archive != r_archive or (declared_archive_sha256 is not None and r_archive != declared_archive_sha256):
            diff['archive_sha256'] = {'receipt': r_archive, 'guard': g_archive, 'declared': declared_archive_sha256}
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    tb = runner_receipt.get('source_tree_sha256_before')
    ta = runner_receipt.get('source_tree_sha256_after')
    gtb = prov.get('source_tree_sha256_before')
    gta = prov.get('source_tree_sha256_after')
    tb_ok = isinstance(tb, str) and bool(_HEX64.fullmatch(tb))
    ta_ok = isinstance(ta, str) and bool(_HEX64.fullmatch(ta))
    if not tb_ok or not ta_ok:
        diff['runner_tree'] = {'before': tb, 'after': ta}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    elif tb != ta:
        diff['runner_tree'] = {'before': tb, 'after': ta}
        refusals.append('REFUSE_SOURCE_MUTATED')
    elif (gtb is not None and gtb != tb) or (gta is not None and gta != ta):
        diff['tree_match'] = {'runner': tb, 'guard_before': gtb, 'guard_after': gta}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    exit_status = runner_receipt.get('exit_status')
    if runner_receipt.get('status') != 'exited' or isinstance(exit_status, bool) or exit_status != 0:
        diff['exit'] = {'status': runner_receipt.get('status'), 'exit_status': exit_status}
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
    return sorted(set(refusals)), {'differences': diff, 'commit': r_commit, 'archive_sha256': r_archive}


def source_archive_check(env: Mapping[str, str] | None = None, *, out_dir: Path | None = None,
                         checkout_root: Path = REPO_ROOT, source_record_path: Path | None = None,
                         declared_commit: str | None = None, declared_archive_sha256: str | None = None,
                         archive_path: Path | None = None, runner_receipt: Mapping | None = None,
                         compute_tree: bool = False, require_declared: bool = False) -> tuple[list, dict]:
    """Bind the qualifying run to the qualifying runner's verified ``--qualifying`` source identity:
    - ``V2_SOURCE_COMMIT`` (40-hex);
    - the runner's ``source.json`` record beside the run's ``--out`` directory: its commit matches the environment and
      any declaration, and its archive digest (the only archive digest the run reads) matches the declared
      ``--archive-sha256``, which a qualifying run must supply;
    - optional delivered ``archive_path`` verified by sha256 and member byte equality against ``checkout_root``;
    - optional ``runner_receipt`` verified for ``qualifying: true`` and ``source_mutated: false``;
    - optional pre-run ``source_tree_sha256_before`` over ``checkout_root`` (checked again at end of run)."""
    src = os.environ if env is None else env
    commit = src.get('V2_SOURCE_COMMIT')
    archive = None
    root = Path(checkout_root).resolve()
    refusals, diff = [], {}
    if not isinstance(commit, str) or not _HEX40.fullmatch(commit):
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
        diff['env'] = {'V2_SOURCE_COMMIT': commit}
    elif declared_commit is not None and commit != declared_commit:
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
        diff['declared_commit'] = {'declared': declared_commit, 'observed': commit}
    if require_declared and declared_archive_sha256 is None:
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
        diff['declared_archive_sha256'] = 'missing'

    # Verify the runner's source.json record written beside the run's output directory (or out_dir) in qualifying mode.
    rec_path = source_record_path
    if rec_path is None and out_dir is not None:
        rec_path = Path(out_dir).parent / 'source.json'
    source_record_ok = False
    if rec_path is None or not Path(rec_path).is_file():
        refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
        diff['source_record'] = 'missing'
    else:
        try:
            rec = json.loads(Path(rec_path).read_text())
        except (OSError, ValueError):
            rec = None
        if (not isinstance(rec, Mapping) or not isinstance(rec.get('commit'), str)
                or not isinstance(rec.get('archive_sha256'), str) or not _HEX64.fullmatch(rec['archive_sha256'])):
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
            diff['source_record'] = 'malformed'
        else:
            archive = rec['archive_sha256']
            if rec.get('commit') != commit:
                refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                diff['source_record'] = {'record': {'commit': rec.get('commit')}, 'env': {'commit': commit}}
            elif declared_archive_sha256 is not None and archive != declared_archive_sha256:
                refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                diff['declared_archive_sha256'] = {'declared': declared_archive_sha256, 'observed': archive}
            else:
                source_record_ok = True

    # Optional direct archive verification (checks archive sha256 AND mandatory member bytes against checkout_root).
    arch_file = archive_path
    archive_verified = False
    if arch_file is not None:
        arch_p = Path(arch_file)
        if not arch_p.is_file():
            refusals.append('REFUSE_SOURCE_ARCHIVE_MISSING')
            diff['archive_file'] = 'missing'
        else:
            got_arch = hashlib.sha256(arch_p.read_bytes()).hexdigest()
            if got_arch != archive:
                refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                diff['archive_file'] = {'expected': archive, 'observed': got_arch}
            else:
                try:
                    mismatched = []
                    with tarfile.open(arch_p, 'r:*') as tf:
                        members = {m.name.lstrip('./'): m for m in tf.getmembers() if m.isfile()}
                        required = set(MANDATORY_READERS.values()) | set(MANDATORY_CHECKER.values()) | set(MANDATORY_INPUTS)
                        for rel in sorted(required):
                            mem = members.get(rel)
                            disk = root / rel
                            if mem is None or not disk.is_file():
                                mismatched.append(rel)
                                continue
                            data = tf.extractfile(mem).read()
                            if hashlib.sha256(data).hexdigest() != hashlib.sha256(disk.read_bytes()).hexdigest():
                                mismatched.append(rel)
                    if mismatched:
                        refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                        diff['archive_members'] = mismatched[:20]
                    else:
                        archive_verified = True
                except (OSError, tarfile.TarError):
                    refusals.append('REFUSE_SOURCE_ARCHIVE_MISMATCH')
                    diff['archive_file'] = 'unreadable tar archive'

    tree_before = source_tree_sha256(root) if compute_tree else None
    detail = {
        'source_commit': commit,
        'archive_sha256': archive,
        'declared_commit': declared_commit,
        'declared_archive_sha256': declared_archive_sha256,
        'source_record_verified': source_record_ok,
        'archive_verified': archive_verified,
        'source_tree_sha256_before': tree_before,
        'source_tree_sha256_after': None,
        'source_mutated': None,
        'differences': diff,
    }
    if runner_receipt is not None:
        r_refusals, r_detail = verify_preliminary_receipt(
            detail, runner_receipt,
            declared_commit=declared_commit, declared_archive_sha256=declared_archive_sha256,
        )
        refusals += r_refusals
        detail['runner_receipt'] = r_detail
    return sorted(set(refusals)), detail


def provenance_check(declared_sha256: str | None, path: Path = IDENTITY, *,
                     checkout_root: Path = REPO_ROOT) -> tuple[list, dict]:
    """The integrated reader, catalog/encoder/actionability, checker and input identity, declared in a frozen manifest
    whose sha256 is registered separately (``declared_sha256``). Validates the mandatory schema and exact required
    roster defined OUTSIDE the manifest, and verifies every module's resolved origin inside ``checkout_root`` and
    content sha256."""
    if not path.is_file():
        return ['REFUSE_IDENTITY_MISSING'], {}
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if declared_sha256 is None or actual_sha != declared_sha256:
        return ['REFUSE_IDENTITY_UNDECLARED'], {'identity_sha256': actual_sha, 'declared': declared_sha256}
    try:
        declared = json.loads(raw)
    except ValueError:
        return ['REFUSE_IDENTITY_INCOMPLETE'], {'identity_sha256': actual_sha, 'why': 'invalid JSON'}
    if not isinstance(declared, Mapping):
        return ['REFUSE_IDENTITY_INCOMPLETE'], {'identity_sha256': actual_sha, 'why': 'manifest is not a mapping'}
    refusals, diff, incomplete = [], {}, {}
    if declared.get('schema') != IDENTITY_SCHEMA:
        incomplete['schema'] = {'expected': IDENTITY_SCHEMA, 'observed': declared.get('schema')}
    for group, mandatory in (('readers', MANDATORY_READERS), ('checker', MANDATORY_CHECKER)):
        entries = declared.get(group)
        if not isinstance(entries, Mapping):
            incomplete[group] = 'missing or not a mapping'
            continue
        missing = sorted(set(mandatory) - set(entries))
        extra = sorted(set(entries) - set(mandatory))
        if missing or extra:
            incomplete[group] = {'missing': missing, 'extra': extra}
    inputs_decl = declared.get('inputs')
    if not isinstance(inputs_decl, Mapping):
        incomplete['inputs'] = 'missing or not a mapping'
    else:
        missing = sorted(set(MANDATORY_INPUTS) - set(inputs_decl))
        extra = sorted(set(inputs_decl) - set(MANDATORY_INPUTS))
        if missing or extra:
            incomplete['inputs'] = {'missing': missing, 'extra': extra}
    if incomplete:
        refusals.append('REFUSE_IDENTITY_INCOMPLETE')

    root = Path(checkout_root).resolve()
    names_to_load = sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)
                           | set((declared.get('readers') or {}) if isinstance(declared.get('readers'), Mapping) else ())
                           | set((declared.get('checker') or {}) if isinstance(declared.get('checker'), Mapping) else ()))
    loaded = module_identity(names_to_load, checkout_root=root)

    for group, mandatory, code in (('readers', MANDATORY_READERS, 'REFUSE_READER_IDENTITY'),
                                   ('checker', MANDATORY_CHECKER, 'REFUSE_CHECKER_IDENTITY')):
        entries = declared.get(group) if isinstance(declared.get(group), Mapping) else {}
        for name in sorted(set(mandatory) | set(entries)):
            spec_entry = entries.get(name)
            if spec_entry is None:
                continue   # already reported in incomplete
            if isinstance(spec_entry, Mapping):
                want_sha = spec_entry.get('sha256')
                want_origin = spec_entry.get('origin')
            else:
                want_sha = None
                want_origin = None
                if 'REFUSE_IDENTITY_INCOMPLETE' not in refusals:
                    refusals.append('REFUSE_IDENTITY_INCOMPLETE')
                incomplete.setdefault('malformed', []).append(name)
                continue
            expected_origin = mandatory.get(name, want_origin)
            if not isinstance(want_sha, str) or not _HEX64.fullmatch(want_sha) or want_origin != expected_origin:
                if 'REFUSE_IDENTITY_INCOMPLETE' not in refusals:
                    refusals.append('REFUSE_IDENTITY_INCOMPLETE')
                incomplete.setdefault('malformed', []).append(name)
            got = loaded.get(name) or {}
            if (not got.get('inside_checkout') or got.get('origin') != expected_origin
                    or got.get('sha256') != want_sha):
                diff[name] = {
                    'declared_sha256': want_sha,
                    'declared_origin': expected_origin,
                    'loaded_sha256': got.get('sha256'),
                    'loaded_origin': got.get('origin'),
                    'inside_checkout': got.get('inside_checkout'),
                }
                if code not in refusals:
                    refusals.append(code)

    files = {}
    if isinstance(inputs_decl, Mapping):
        for rel, sha in sorted(inputs_decl.items()):
            p = root / rel
            got = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            files[rel] = got
            if got != sha:
                diff[rel] = {'declared': sha, 'loaded': got}
                if 'REFUSE_INPUT_IDENTITY' not in refusals:
                    refusals.append('REFUSE_INPUT_IDENTITY')

    modules_sha256 = _sha(sorted((k, v.get('origin'), v.get('sha256')) for k, v in loaded.items()))
    return sorted(set(refusals)), {
        'schema': declared.get('schema'),
        'identity_sha256': actual_sha,
        'modules_sha256': modules_sha256,
        'loaded': loaded,
        'inputs': files,
        'incomplete': incomplete,
        'differences': diff,
    }


def compute_worker_receipt(*, manifest_sha256: str | None, run_nonce: str, worker_id: str,
                           worker_nonce: str, modules_sha256: str, runtime_sha256: str) -> str:
    """Deterministic worker receipt binding one initialized worker to this run's nonce, the registered manifest,
    and its verified module and runtime identities."""
    return _sha({
        'manifest_sha256': manifest_sha256,
        'run_nonce': run_nonce,
        'worker_id': worker_id,
        'worker_nonce': worker_nonce,
        'modules_sha256': modules_sha256,
        'runtime_sha256': runtime_sha256,
    })


class WorkerRegistry:
    """Parent-side observer of spawned reader worker initializations (F12 4.2).

    A comparison receipt never establishes its own worker's validity: every worker writes its initialization evidence
    during ``_init_reader_worker`` into a parent-owned per-run directory, the parent independently verifies the
    run nonce, manifest digest, module digest, runtime digest and worker receipt, and every comparison receipt's
    ``worker_receipt`` must match a verified worker registered for THIS run."""

    def __init__(self, *, run_nonce: str, manifest_sha256: str | None, expected_modules_sha256: str,
                 expected_runtime_sha256: str, init_dir: Path):
        self.run_nonce = run_nonce
        self.manifest_sha256 = manifest_sha256
        self.expected_modules_sha256 = expected_modules_sha256
        self.expected_runtime_sha256 = expected_runtime_sha256
        self.init_dir = Path(init_dir)
        self.verified_workers: dict[str, dict] = {}
        self.rejected_inits: list[dict] = []
        self.worker_errors: list[dict] = []
        self.receipt_errors: list[dict] = []
        self.units_by_worker: Counter = Counter()
        self.closures_by_worker: dict[str, str] = {}
        self._seen_files: set[str] = set()

    def register_init_record(self, record: Mapping) -> bool:
        """Independently verify one worker initialization record and register it if valid for THIS run."""
        if not isinstance(record, Mapping):
            self.rejected_inits.append({'why': 'init record is not a mapping'})
            return False
        if record.get('status') == 'refused':
            self.worker_errors.append({
                'worker_id': record.get('worker_id'),
                'refusals': list(record.get('refusals') or ['REFUSE_WORKER_PROVENANCE']),
                'detail': record.get('detail'),
            })
            return False
        if record.get('status') != 'ready':
            self.rejected_inits.append({'worker_id': record.get('worker_id'), 'why': f"unexpected status {record.get('status')!r}"})
            return False
        reasons = []
        if record.get('run_nonce') != self.run_nonce:
            reasons.append('run_nonce_mismatch')
        if record.get('manifest_sha256') != self.manifest_sha256:
            reasons.append('manifest_sha256_mismatch')
        if record.get('modules_sha256') != self.expected_modules_sha256:
            reasons.append('modules_sha256_mismatch')
        if record.get('runtime_sha256') != self.expected_runtime_sha256:
            reasons.append('runtime_sha256_mismatch')
        wid = record.get('worker_id')
        wnonce = record.get('worker_nonce')
        claimed = record.get('worker_receipt')
        if not isinstance(wid, str) or not wid or not isinstance(wnonce, str) or not wnonce or not isinstance(claimed, str):
            reasons.append('missing_worker_identity')
        else:
            expected_receipt = compute_worker_receipt(
                manifest_sha256=record.get('manifest_sha256'),
                run_nonce=str(record.get('run_nonce') or ''),
                worker_id=wid,
                worker_nonce=wnonce,
                modules_sha256=str(record.get('modules_sha256') or ''),
                runtime_sha256=str(record.get('runtime_sha256') or ''),
            )
            if claimed != expected_receipt:
                reasons.append('worker_receipt_mismatch')
        if reasons:
            self.rejected_inits.append({'worker_id': wid, 'worker_receipt': claimed, 'reasons': reasons})
            return False
        if claimed in self.verified_workers and self.verified_workers[claimed]['worker_id'] != wid:
            self.rejected_inits.append({'worker_id': wid, 'worker_receipt': claimed, 'reasons': ['duplicate_worker_receipt']})
            return False
        self.verified_workers[claimed] = {
            'worker_id': wid,
            'worker_receipt': claimed,
            'manifest_sha256': record['manifest_sha256'],
            'modules_sha256': record['modules_sha256'],
            'runtime_sha256': record['runtime_sha256'],
            'init_closure_sha256': record.get('init_closure_sha256'),
        }
        return True

    def ingest_init_dir(self) -> None:
        """Read any newly written worker initialization or refusal files from ``self.init_dir``."""
        if not self.init_dir.is_dir():
            return
        for path in sorted(self.init_dir.glob('*.json')):
            if path.name in self._seen_files:
                continue
            self._seen_files.add(path.name)
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                self.rejected_inits.append({'file': path.name, 'why': 'unreadable init record'})
                continue
            self.register_init_record(record)

    def verify_comparison_receipt(self, receipt: Any) -> list[str]:
        """Verify that a comparison receipt (dict or ComparisonReceipt object) carries a ``worker_receipt``
        registered by a verified worker of THIS run."""
        wr = receipt.get('worker_receipt') if isinstance(receipt, Mapping) else getattr(receipt, 'worker_receipt', None)
        closure = (receipt.get('worker_closure_sha256') if isinstance(receipt, Mapping)
                   else getattr(receipt, 'worker_closure_sha256', None))
        if not isinstance(wr, str) or not _HEX64.fullmatch(wr):
            self.receipt_errors.append({'why': 'missing_or_malformed_worker_receipt', 'worker_receipt': wr})
            return ['REFUSE_WORKER_PROVENANCE']
        if wr not in self.verified_workers:
            self.receipt_errors.append({'why': 'unregistered_or_prior_run_worker_receipt', 'worker_receipt': wr})
            return ['REFUSE_WORKER_PROVENANCE']
        self.units_by_worker[wr] += 1
        if isinstance(closure, str):
            self.closures_by_worker[wr] = closure
        return []

    def refusals(self) -> list[str]:
        out = []
        for err in self.worker_errors:
            out.extend(err.get('refusals') or ['REFUSE_WORKER_PROVENANCE'])
        if self.rejected_inits or self.receipt_errors:
            out.append('REFUSE_WORKER_PROVENANCE')
        return sorted(set(out))

    def summary(self) -> dict:
        workers = []
        for wr, info in sorted(self.verified_workers.items()):
            workers.append({
                **info,
                'units_processed': int(self.units_by_worker.get(wr, 0)),
                'post_closure_sha256': self.closures_by_worker.get(wr, info.get('init_closure_sha256')),
            })
        return {
            'run_nonce': self.run_nonce,
            'manifest_sha256': self.manifest_sha256,
            'verified_count': len(workers),
            'active_count': sum(1 for w in workers if w['units_processed'] > 0),
            'workers': workers,
            'rejected_inits': self.rejected_inits[:20],
            'worker_errors': self.worker_errors[:20],
            'receipt_errors': self.receipt_errors[:20],
        }


def _atomic_write_json(path: Path, payload: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload, sort_keys=True) + '\n')
    os.replace(tmp, path)


def reader_pool(workers: int, set_source: str, root: str, rows_by_vid: Mapping, *,
                manifest_path: Path = IDENTITY, declared_manifest_sha256: str | None = None,
                run_nonce: str | None = None, checkout_root: Path = REPO_ROOT,
                expected_runtime: Mapping | None = None, init_dir: Path | None = None,
                qualifying: bool = True):
    """Spawned reader worker pool. Every worker verifies the declared manifest, repo-relative module origins,
    fresh dex, verified Node, mechanics build, catalog and pressure_species before processing any unit."""
    initargs = (
        set_source,
        str(root),
        dict(rows_by_vid),
        str(manifest_path),
        declared_manifest_sha256,
        run_nonce or secrets.token_hex(16),
        str(Path(checkout_root).resolve()),
        dict(expected_runtime or {}),
        str(init_dir) if init_dir is not None else None,
        bool(qualifying),
    )
    return concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                                  initializer=_init_reader_worker, initargs=initargs)


def _init_reader_worker(set_source: str, root: str, rows_by_vid: Mapping,
                        manifest_path: str | None = None, declared_manifest_sha256: str | None = None,
                        run_nonce: str | None = None, checkout_root: str | None = None,
                        expected_runtime: Mapping | None = None, init_dir: str | None = None,
                        qualifying: bool = True) -> None:
    """A spawned reader worker: pre-imports and verifies every mandatory dependency against the registered manifest
    and checkout root, binds fresh dex / verified Node / mechanics build / catalog / pressure_species to the parent's
    runtime identities, records parent-observed initialization evidence, and constructs both real readers."""
    global _READERS, _MAXPP, _ROWS, _WORKER_RECEIPT, _WORKER_CHECKOUT_ROOT, _WORKER_MANIFEST, _WORKER_VERIFIED_CLOSURE
    import importlib
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G

    worker_nonce = secrets.token_hex(16)
    worker_id = f'w-{os.getpid()}-{worker_nonce[:8]}'
    ck_root = Path(checkout_root).resolve() if checkout_root else REPO_ROOT
    m_path = Path(manifest_path) if manifest_path else IDENTITY
    exp_rt = dict(expected_runtime or {})
    init_path = Path(init_dir) if init_dir else None

    def _refuse(codes: Sequence[str], detail: Mapping) -> None:
        unique = sorted(set(codes)) or ['REFUSE_WORKER_PROVENANCE']
        if init_path is not None and init_path.is_dir():
            try:
                _atomic_write_json(init_path / f'error-{worker_id}.json', {
                    'status': 'refused', 'worker_id': worker_id, 'refusals': unique, 'detail': detail,
                })
            except OSError:
                pass
        raise WorkerProvenanceError(unique, detail)

    # 4.3: Pre-import mandatory execution dependencies (including lazy-imported parse_own_moves & _actionable delegate).
    for mod_name in sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)):
        try:
            importlib.import_module(mod_name)
        except Exception as error:   # noqa: BLE001
            code = 'REFUSE_READER_IDENTITY' if mod_name in MANDATORY_READERS else 'REFUSE_CHECKER_IDENTITY'
            _refuse([code], {'module': mod_name, 'error': f'{type(error).__name__}: {error}'[:200]})

    # 4.1: Independently verify the registered manifest and every module's origin inside checkout_root.
    manifest_declared = None
    if qualifying or declared_manifest_sha256 is not None:
        prov_refusals, prov = provenance_check(declared_manifest_sha256, m_path, checkout_root=ck_root)
        if prov_refusals:
            _refuse(prov_refusals, {'incomplete': prov.get('incomplete'), 'differences': prov.get('differences')})
        modules_sha256 = prov['modules_sha256']
        manifest_sha256 = prov['identity_sha256']
        manifest_declared = json.loads(m_path.read_bytes())
    else:
        loaded = module_identity(sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)), checkout_root=ck_root)
        bad_origin = {k: v for k, v in loaded.items() if not v.get('inside_checkout')
                      or v.get('origin') != (MANDATORY_READERS.get(k) or MANDATORY_CHECKER.get(k))}
        if bad_origin:
            codes = []
            if any(k in MANDATORY_READERS for k in bad_origin):
                codes.append('REFUSE_READER_IDENTITY')
            if any(k in MANDATORY_CHECKER for k in bad_origin):
                codes.append('REFUSE_CHECKER_IDENTITY')
            _refuse(codes, {'bad_origin': bad_origin})
        modules_sha256 = _sha(sorted((k, v.get('origin'), v.get('sha256')) for k, v in loaded.items()))
        manifest_sha256 = None

    # 4.4: Bind Node, source lineage/payload, mechanics compiled tree, fresh dex, catalog and pressure_species.
    root_p = Path(root)
    try:
        node_durable, node_path = C.resolve_node()
        source, _, binding = C.bound_source(set_source, root_p)
        ct_sha, _ = C.compiled_dist_manifest(root_p)
        catalog = G.real_catalog(source, root_p, root_p, node=node_path)
        new_history = G.history_factory(source)
        cat_sha = _catalog_digest(catalog)
        ps_sha = _pressure_species_digest(source)
    except WorkerProvenanceError as error:
        _refuse(error.refusals, error.detail)
    except Exception as error:   # noqa: BLE001
        msg = f'{type(error).__name__}: {error}'
        code = 'REFUSE_READER_IDENTITY' if 'REFUSE_READER_IDENTITY' in msg else 'REFUSE_WORKER_PROVENANCE'
        _refuse([code], {'error': msg[:300]})

    worker_runtime = {
        'node': node_durable,
        'source_hash': source.metadata.source_hash,
        'binding': binding,
        'compiled_tree_sha256': ct_sha,
        'catalog_sha256': cat_sha,
        'pressure_species_sha256': ps_sha,
    }
    if exp_rt:
        rt_diff = {k: {'expected': exp_rt.get(k), 'observed': worker_runtime.get(k)}
                   for k in sorted(set(exp_rt) | set(worker_runtime)) if exp_rt.get(k) != worker_runtime.get(k)}
        if rt_diff:
            _refuse(['REFUSE_WORKER_PROVENANCE'], {'runtime_diff': rt_diff})
    runtime_sha256 = _sha(worker_runtime)

    top = {name: int(pp) for name, pp in zip(catalog.moves.names, list(catalog.device.max_pp))}
    _MAXPP = lambda key: top.get(key, 0)
    _READERS = {'own_moves': G.make_own_moves_reader(new_history), 'wire': G.make_wire_reader(catalog, new_history)}
    _ROWS = rows_by_vid
    _WORKER_CHECKOUT_ROOT = ck_root
    _WORKER_MANIFEST = manifest_declared
    init_closure = repo_import_closure(checkout_root=ck_root)
    _WORKER_VERIFIED_CLOSURE = dict(init_closure['origins'])

    receipt = compute_worker_receipt(
        manifest_sha256=manifest_sha256,
        run_nonce=run_nonce or '',
        worker_id=worker_id,
        worker_nonce=worker_nonce,
        modules_sha256=modules_sha256,
        runtime_sha256=runtime_sha256,
    )
    _WORKER_RECEIPT = receipt
    if init_path is not None and init_path.is_dir():
        _atomic_write_json(init_path / f'init-{worker_id}.json', {
            'status': 'ready',
            'worker_id': worker_id,
            'worker_nonce': worker_nonce,
            'run_nonce': run_nonce or '',
            'manifest_sha256': manifest_sha256,
            'modules_sha256': modules_sha256,
            'runtime_sha256': runtime_sha256,
            'init_closure_sha256': init_closure['sha256'],
            'worker_receipt': receipt,
        })


# ------------------------------------------------------------------------------------------------ the qualifying run
def template_of(branch: str, context: str) -> str:
    base = branch.split('/', 1)[0]
    return base if context == '-' else f'{base}_{context.upper()}'


def production_population_obligations(
    census: Mapping, B, impossible_predicates: Mapping, impossible_names,
) -> tuple[dict, dict, list[tuple[str, str, Assignment]], list[tuple[str, str, Assignment, str]]]:
    """Derive production reachable and impossible obligations with full ``(branch, context, assignment)``
    and impossibility rule-name identity, alongside the template-keyed views."""
    rid = {f"{r['species']}#{r['index']}": r['variant_id'] for r in census['rows']}
    by_vid = {r['variant_id']: r for r in census['rows']}
    out, removed = {}, {}
    reachable_triples: list[tuple[str, str, Assignment]] = []
    removed_quads: list[tuple[str, str, Assignment, str]] = []
    for branch in B.BRANCHES:
        if not B.required(branch, census):
            continue
        assignments = [tuple((role, rid[r], m) for role, r, m in a) for a in B.fillers(branch, census)] if branch.varying else [()]
        for context in branch.contexts:
            template = B.template_name(branch, context)
            for a in assignments:
                rows = [by_vid[v] for _, v, _ in a]
                hit = next((n for n in impossible_names if impossible_predicates[n](branch.name, rows, census, a)), None)
                if hit is None:
                    out.setdefault(template, []).append(a)
                    reachable_triples.append((branch.name, context, a))
                else:
                    removed.setdefault(template, []).append((hit, a))
                    removed_quads.append((branch.name, context, a, hit))
    return out, removed, reachable_triples, removed_quads


def production_population(census: Mapping, B, impossible_predicates: Mapping, impossible_names) -> tuple[dict, dict]:
    """{template: [assignment]} from the production branch table, with the registered impossibilities removed by
    exact identity ({template: [(name, assignment)]})."""
    out, removed, _, _ = production_population_obligations(census, B, impossible_predicates, impossible_names)
    return out, removed


def _compare_impossibilities(
    prod_removed: Sequence[tuple[str, str, Assignment, str]],
    expected_impossible: Sequence[tuple[str, str, Assignment, str]],
) -> dict[str, Any]:
    """Exact duplicate-aware ``Pi == I`` comparison including impossibility rule names."""
    prod_counts = Counter(prod_removed)
    exp_counts = Counter(expected_impossible)
    sort_q = lambda q: (q[0], q[1], _assignment_sort_key(q[2]), str(q[3] or ''))
    unproven = sorted(set(prod_counts) - set(exp_counts), key=sort_q)
    missing = sorted(set(exp_counts) - set(prod_counts), key=sort_q)
    duplicate = sorted(
        (q for q in (set(prod_counts) | set(exp_counts)) if prod_counts[q] > 1 or exp_counts[q] > 1),
        key=sort_q,
    )
    unproven_by_tpl: dict[str, list[dict[str, Any]]] = {}
    for b, c, a, rule in unproven:
        unproven_by_tpl.setdefault(template_of(b, c), []).append({'branch': b, 'context': c, 'assignment': a, 'rule': rule})
    missing_by_tpl: dict[str, list[dict[str, Any]]] = {}
    for b, c, a, rule in missing:
        missing_by_tpl.setdefault(template_of(b, c), []).append({'branch': b, 'context': c, 'assignment': a, 'rule': rule})
    exact = not (unproven or missing or duplicate)
    return {
        'exact': exact,
        'refusals': [] if exact else ['REFUSE_IMPOSSIBLE_UNPROVEN'],
        'unproven_by_tpl': unproven_by_tpl,
        'missing_by_tpl': missing_by_tpl,
        'duplicate_count': len(duplicate),
        'production_count': len(prod_removed),
        'expected_count': len(expected_impossible),
    }


def run(set_source: str, root: str, out_dir: Path, *, identity_sha256: str | None, workers: int | None = None,
        record_witnesses: Path | None = None, source_commit: str | None = None,
        archive_sha256: str | None = None, log: Callable = print) -> tuple[int, dict]:
    """The QUALIFYING run: nothing is injectable. ``record_witnesses`` (non-qualifying) writes the witness file."""
    return _evaluate(set_source, root, out_dir, identity_sha256=identity_sha256, workers=workers,
                     record_witnesses=record_witnesses, source_commit=source_commit,
                     archive_sha256=archive_sha256, log=log, inject=None)


def _evaluate(set_source: str, root: str, out_dir: Path, *, identity_sha256: str | None, workers: int | None,
              record_witnesses: Path | None, log: Callable, inject: Mapping | None,
              source_commit: str | None = None, archive_sha256: str | None = None) -> tuple[int, dict]:
    """The evaluation. ``inject`` (the diagnostic harness only; stamps qualifying: false) may replace: census,
    readers, simulate, expected (the obligations document), registration, scripts, adapter, prerequisites,
    witnesses (the registered witness document) and branches (a production branch table module)."""
    from gpu_engine import a2_source_census as C
    from gpu_engine import a2_source_guard as G
    from gpu_engine import a2_source_guard_branches as B
    inject = {k: v for k, v in dict(inject or {}).items() if k != '_diagnostic'} | ({'_diagnostic': True} if inject else {})
    B = inject.get('branches', B)
    scripts = inject.get('scripts', S.SCRIPTS)
    qualifying = record_witnesses is None and not inject
    document = {'schema': SCHEMA, 'qualifying': qualifying, 'set_source': set_source,
                'mechanics_revision': G.MECHANICS_REVISION, 'driver_sha256': SIM.DRIVER_SHA256, 'refusals': [], 'error': None}
    refusals = []
    root_path = Path(root)
    try:
        source, weights, binding = C.bound_source(set_source, root_path)
        census = inject['census'] if 'census' in inject else C.build(source, root_path, root_path, weights=weights, lineage=binding)
    except Exception as error:   # noqa: BLE001 - an unbindable input refuses the run
        document.update(error=f'{type(error).__name__}: {error}', refusals=['REFUSE_INPUT'])
        return G.INPUT_REFUSED, document
    durable = C.durable_census(census)
    census_path = out_dir / 'source_census.json'
    census_path.write_text(json.dumps(durable, sort_keys=True) + '\n')
    node = SIM.node_identity()
    document.update(source_hash=durable.get('source_hash'), binding=durable.get('binding'), executed=durable.get('executed'),
                    node={k: v for k, v in node.items() if not k.startswith('_')},
                    census_sha256=C.census_receipt_sha256(durable))
    rows_by_vid = {r['variant_id']: r for r in durable['rows']}
    facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in durable['tokens']['moves'].items()}

    # R9 provenance first: nothing counts on an undeclared reader, checker, or unverified source archive.
    prov_refusals, prov = provenance_check(identity_sha256)
    refusals += prov_refusals if qualifying else []
    document['provenance'] = prov
    check_archive = qualifying or any(k in inject for k in ('env', 'source_record_path', 'archive_path', 'runner_receipt')) \
        or source_commit is not None or archive_sha256 is not None
    arch_refusals, arch_detail = source_archive_check(
        env=inject.get('env'),
        out_dir=out_dir,
        checkout_root=REPO_ROOT,
        source_record_path=inject.get('source_record_path'),
        declared_commit=source_commit,
        declared_archive_sha256=archive_sha256,
        archive_path=inject.get('archive_path'),
        runner_receipt=inject.get('runner_receipt'),
        compute_tree=qualifying,
        require_declared=qualifying,
    )
    if check_archive:
        refusals += arch_refusals
    document['source_provenance'] = arch_detail

    # Allowlist, uniformity, absence closures and registration (unchanged checks).
    allowlist, impossible = G.load_allowlist(), G.load_impossible()
    allow_refusals, findings, by_token = G.allowlist_verdicts(census, allowlist, {b.name for b in B.BRANCHES})
    refusals += allow_refusals
    uniform_refusals, uniformity = G.species_uniformity(census)
    refusals += uniform_refusals
    absence = B.absence_findings(census)
    refusals += [f'REFUSE_ABSENT_BRANCH_REACHABLE_{n.replace("/", "_")}' for n in absence]
    registration = inject['registration'] if 'registration' in inject else json.loads(G.REGISTRATION.read_text())
    reg_refusals, registration_detail = G.registration_check(census, registration, B)
    refusals += reg_refusals
    document.update(allowlist_sha256=allowlist['sha256'], impossible_sha256=impossible['sha256'],
                    allowlist_findings=findings, species_uniformity=uniformity, absence_findings=absence,
                    registration=registration_detail)

    # R4 / F1 / F14: independent expected population, frozen template roster, exact P == A and Pi == I
    # (with rule names), retained impossibility evidence, disjointness, receipt-keyed execution and positive accounting.
    from gpu_engine import a2_source_guard_branches as _B_MOD
    from gpu_engine import a2_source_guard_expected as E
    registered = inject['witnesses'] if 'witnesses' in inject else (json.loads(WITNESSES.read_text()) if WITNESSES.is_file() else None)
    if inject and 'template_roster' in inject:
        template_roster = sorted(set(inject['template_roster']))
    else:
        template_roster = required_template_roster(
            B, registration, registered,
            census=census, subset_branches=('branches' in inject),
        )
    template_to_branch_ctx: dict[str, tuple[str, str]] = {}
    branch_by_tpl: dict[str, tuple[Any, str]] = {}
    for _b in B.BRANCHES:
        for _ctx in _b.contexts:
            _tpl = _branch_template_name(B, _b, _ctx)
            template_to_branch_ctx[_tpl] = (_b.name, _ctx)
            branch_by_tpl[_tpl] = (_b, _ctx)

    production, removed, prod_reachable, prod_removed_quads = production_population_obligations(
        census, B, G.IMPOSSIBLE_PREDICATES, impossible['by_name'],
    )
    obligations = None
    expected, expected_impossible = None, None
    expected_reachable_triples: list[tuple[str, str, Assignment]] = []
    expected_impossible_quads: list[tuple[str, str, Assignment, str]] = []
    expected_impossible_entries: list[dict[str, Any]] = []
    try:
        if 'expected' in inject:
            obligations = inject['expected']
        else:
            spec = json.loads((HERE / 'a2_source_guard_branch_spec.json').read_text())
            obligations = E.expected_obligations(census, registration, spec)
        expected, expected_impossible = {}, {}
        refusals += list(obligations.get('refusals') or [])
        refusals += [f'REFUSE_ABSENT_BRANCH_REACHABLE_{n.replace("/", "_")}' for n in sorted(obligations.get('absence_reopened') or {})]
        document['absent'] = obligations.get('absent')
        document['absence_reopened'] = obligations.get('absence_reopened')
        for branch, context, assignment in obligations['assignments']:
            norm_a = tuple(map(tuple, assignment))
            expected.setdefault(template_of(branch, context), []).append(norm_a)
            expected_reachable_triples.append((branch, context, norm_a))
        for entry in obligations['impossible']:
            expected_impossible_entries.append(entry)
            rule_name = entry.get('rule')
            removed_items = entry.get('assignments') or ((entry['key'],) if 'key' in entry else ())
            for branch, context, assignment in removed_items:
                norm_a = tuple(map(tuple, assignment))
                expected_impossible.setdefault(template_of(branch, context), []).append(norm_a)
                expected_impossible_quads.append((branch, context, norm_a, rule_name))
    except Exception as error:   # noqa: BLE001 - no independent population: nothing qualifies
        obligations = None
        expected, expected_impossible = None, None
        expected_reachable_triples, expected_impossible_quads, expected_impossible_entries = [], [], []
        refusals.append('REFUSE_EXPECTED_POPULATION')
        document['expected_error'] = f'{type(error).__name__}: {error}'

    prod_reachable_set = set(prod_reachable)
    prod_removed_set = {(b, c, a) for b, c, a, _ in prod_removed_quads}
    expected_reachable_set = set(expected_reachable_triples)
    expected_impossible_set = {(b, c, a) for b, c, a, _ in expected_impossible_quads}

    if expected is not None:
        # Exact P == A (duplicate-aware reachable comparison) bound to the independently frozen template roster.
        pop = population(expected, production, roster=template_roster)
        refusals += pop['refusals']
        # Also verify exact (branch, context, assignment) triple equality for P == A.
        p_counts, a_counts = Counter(prod_reachable), Counter(expected_reachable_triples)
        if set(a_counts) - set(p_counts):
            refusals.append('REFUSE_KEYSET_MISSING')
        if set(p_counts) - set(a_counts):
            refusals.append('REFUSE_KEYSET_EXTRA')
        if any(n > 1 for n in p_counts.values()) or any(n > 1 for n in a_counts.values()):
            refusals.append('REFUSE_KEYSET_DUPLICATE')
        # Exact Pi == I compared WITH rule names.
        imp_cmp = _compare_impossibilities(prod_removed_quads, expected_impossible_quads)
        refusals += imp_cmp['refusals']
        # Disjointness of reachable and impossible accounting.
        if (prod_reachable_set & prod_removed_set) or (expected_reachable_set & expected_impossible_set):
            refusals.append('REFUSE_IMPOSSIBLE_REACHED')
        document['population'] = dict(
            pop,
            impossible_unproven={t: v[:10] for t, v in imp_cmp['unproven_by_tpl'].items()},
            impossible_missing={t: v[:10] for t, v in imp_cmp['missing_by_tpl'].items()},
            impossible_exact=imp_cmp['exact'],
            impossible_expected=imp_cmp['expected_count'],
            impossible_production=imp_cmp['production_count'],
            impossible_proofs=expected_impossible_entries,
        )

    # Retain full impossibility evidence in a digest-bound sidecar (independently inspectable).
    imp_evidence_doc = {
        'schema': 'pokezero.a2.source_guard_impossibility_evidence.v1',
        'set_source': set_source,
        'source_hash': census.get('source_hash'),
        'mechanics_revision': G.MECHANICS_REVISION,
        'expected_impossible': expected_impossible_entries,
        'production_removed': [
            {'branch': b, 'context': c, 'template': template_of(b, c),
             'assignment': [list(x) for x in a], 'rule': r}
            for b, c, a, r in sorted(prod_removed_quads, key=lambda q: (q[0], q[1], _assignment_sort_key(q[2]), str(q[3] or '')))
        ],
        'absent': obligations.get('absent') if obligations is not None else None,
        'counts': {'expected_impossible': len(expected_impossible_quads), 'production_removed': len(prod_removed_quads)},
    }
    imp_evidence_path = out_dir / 'impossibility_evidence.json'
    imp_evidence_path.write_text(json.dumps(imp_evidence_doc, indent=1, sort_keys=True, default=str) + '\n')
    impossibility_evidence_sha256 = hashlib.sha256(imp_evidence_path.read_bytes()).hexdigest()

    script_required_templates = set(production) | set(template_roster) | (set(expected) if expected is not None else set())
    missing_scripts = sorted(t for t in script_required_templates if t not in scripts)
    if missing_scripts:
        refusals.append('REFUSE_SCRIPT_MISSING')
    document['scripts_missing'] = missing_scripts

    # Execution: distinct UnitIdentity(role, branch, context, assignment) obligations for witnesses W and population P.
    # Fixed branches with assignment == () carry distinct witness and population UnitIdentity obligations (never collapsed).
    witness_units: list[UnitIdentity] = []
    for template in sorted(scripts):
        b_name, b_ctx = template_to_branch_ctx.get(template, (scripts[template].family, scripts[template].ctx or '-'))
        witness_units.append(UnitIdentity(ROLE_WITNESS, b_name, b_ctx, ()))
    population_units: list[UnitIdentity] = []
    for b_name, b_ctx, a in sorted(prod_reachable, key=lambda item: (template_of(item[0], item[1]), _assignment_sort_key(item[2]))):
        if template_of(b_name, b_ctx) in scripts:
            population_units.append(UnitIdentity(ROLE_POPULATION, b_name, b_ctx, a))

    raw_units = witness_units + population_units
    raw_unit_counts = Counter(raw_units)
    if any(n > 1 for n in raw_unit_counts.values()):
        refusals.append('REFUSE_KEYSET_DUPLICATE')
    units: list[UnitIdentity] = []
    _seen_u: set[UnitIdentity] = set()
    for _u in raw_units:
        if _u not in _seen_u:
            _seen_u.add(_u)
            units.append(_u)

    scheduled_templates = {u.template for u in population_units}
    if any(t not in scheduled_templates for t in production):
        refusals.append('REFUSE_SCRIPT_UNCONSUMED')

    representatives = set(adapter_units([t for t in production if t in scripts],
                                        {t: production[t] for t in production}))
    rep_results = {}
    if 'readers' in inject and 'maximum_pp' in inject:
        catalog, maximum_pp, new_history = None, inject['maximum_pp'], None   # diagnostic harness: no catalog compile
    else:
        catalog = G.real_catalog(source, root_path, root_path, node=node['_path'])
        top = {name: int(pp) for name, pp in zip(catalog.moves.names, list(catalog.device.max_pp))}
        maximum_pp = lambda key: top.get(key, 0)
        new_history = None if 'readers' in inject else G.history_factory(source)
    global _READERS, _MAXPP, _ROWS, _WORKER_RECEIPT, _WORKER_CHECKOUT_ROOT, _WORKER_MANIFEST, _WORKER_VERIFIED_CLOSURE
    _ROWS = rows_by_vid
    _READERS = inject['readers'] if 'readers' in inject else {'own_moves': G.make_own_moves_reader(new_history),
                                                              'wire': G.make_wire_reader(catalog, new_history)}
    _MAXPP = maximum_pp
    _WORKER_RECEIPT = None
    _WORKER_CHECKOUT_ROOT = REPO_ROOT
    _WORKER_MANIFEST = None
    _WORKER_VERIFIED_CLOSURE = {}
    driver_build: dict = {}
    reg_tree = (registration or {}).get('compiled_tree_sha256')
    reg_non_dist = (durable.get('executed') or {}).get('non_dist') if isinstance(durable.get('executed'), Mapping) else None
    simulate = inject['simulate'] if 'simulate' in inject else (
        lambda jobs: SIM.simulate(jobs, root_path, node, workers=workers,
                                  expected_compiled_tree=reg_tree, expected_non_dist=reg_non_dist,
                                  build_receipt=driver_build)
    )
    wrap_receipts = inject.get('wrap_receipts') if inject else None
    exec_receipt_errors: list[dict[str, Any]] = []

    def keep(items):
        for u, _job, result in items:
            pair = (u.template, u.assignment)
            if pair in representatives:
                k = assignment_key(*pair)
                if u.role == ROLE_POPULATION or k not in rep_results:
                    rep_results[k] = result
    worker_summary = None
    if 'readers' in inject:
        # injected readers are compared in this process (the diagnostic harness)
        def on_reached(items):
            keep(items)
            receipts = [_compare_one((u, job, result)) for u, job, result in items]
            return wrap_receipts(items, receipts) if wrap_receipts is not None else receipts
        outcomes = execute(units, rows_by_vid, facts, simulate, on_reached, log=log, scripts=scripts,
                           receipt_errors=exec_receipt_errors)
    else:
        # the real readers in spawned workers, each verifying manifest/origins/fresh-dex/runtime before any unit
        # (never forked from a process that has started JAX threads)
        ct_sha, _ = C.compiled_dist_manifest(root_path)
        expected_worker_runtime = {
            'node': document['node'],
            'source_hash': source.metadata.source_hash,
            'binding': binding,
            'compiled_tree_sha256': ct_sha,
            'catalog_sha256': _catalog_digest(catalog),
            'pressure_species_sha256': _pressure_species_digest(source),
        }
        parent_loaded = prov.get('loaded') or module_identity(sorted(set(MANDATORY_READERS) | set(MANDATORY_CHECKER)))
        expected_modules_sha = prov.get('modules_sha256') or _sha(
            sorted((k, v.get('origin'), v.get('sha256')) for k, v in parent_loaded.items())
        )
        with tempfile.TemporaryDirectory(prefix='a2-guard-workers-') as init_tmp:
            registry = WorkerRegistry(
                run_nonce=secrets.token_hex(16),
                manifest_sha256=prov.get('identity_sha256') if (qualifying or identity_sha256 is not None) else None,
                expected_modules_sha256=expected_modules_sha,
                expected_runtime_sha256=_sha(expected_worker_runtime),
                init_dir=Path(init_tmp),
            )
            with reader_pool(
                workers or 8, set_source, root, rows_by_vid,
                manifest_path=IDENTITY, declared_manifest_sha256=identity_sha256,
                run_nonce=registry.run_nonce, checkout_root=REPO_ROOT,
                expected_runtime=expected_worker_runtime, init_dir=Path(init_tmp),
                qualifying=qualifying,
            ) as pool:
                def on_reached(items):
                    keep(items)
                    try:
                        records = list(pool.map(_compare_one, [(u, job, result) for u, job, result in items], chunksize=8))
                    except Exception as error:   # noqa: BLE001 - worker provenance or pool failure refuses the run
                        registry.ingest_init_dir()
                        if not registry.worker_errors:
                            registry.worker_errors.append({'refusals': ['REFUSE_WORKER_PROVENANCE'],
                                                           'detail': f'{type(error).__name__}: {error}'[:300]})
                        return []
                    registry.ingest_init_dir()
                    records = wrap_receipts(items, records) if wrap_receipts is not None else records
                    for rec in records:
                        refusals.extend(registry.verify_comparison_receipt(rec))
                    return records
                outcomes = execute(units, rows_by_vid, facts, simulate, on_reached, log=log, scripts=scripts,
                                   receipt_errors=exec_receipt_errors)
            registry.ingest_init_dir()
            refusals += registry.refusals()
            worker_summary = registry.summary()

    # F13: Compare the census's executed scan digest and compiled tree, plus the driver's loaded implementation set.
    check_build = qualifying or bool((registration or {}).get('executed_sha256')) \
        or bool((registration or {}).get('compiled_tree_sha256')) or ('executed' in durable) \
        or (driver_build.get('ok') is False)
    build_refusals, build_detail = executed_build_check(
        durable, registration, driver_build if ('simulate' not in inject and (qualifying or driver_build)) else None,
    )
    if check_build:
        refusals += build_refusals
    document['executed_build'] = build_detail
    document['workers'] = worker_summary

    # Outcomes, duplicate-aware COMPARED == REACHED, REACHED == A via expected.compare_assignments,
    # REACHED_W == W, positive consumption and F14 accounting.
    per_unit, counts = [], Counter()
    mismatch_branches, totals = set(), Counter()
    reached_units: list[UnitIdentity] = []
    compared_units: list[UnitIdentity] = []
    not_reached_pop: list[tuple[str, str, Assignment]] = []
    error_pop: list[tuple[str, str, Assignment]] = []
    worker_receipts_observed: set[str] = set()

    for u in units:
        template, assignment = u.template, u.assignment
        o = outcomes.get(u, {'outcome': 'ERROR', 'reason': 'unsettled'})
        counts[o['outcome']] += 1
        record = {
            'role': u.role, 'branch': u.branch, 'context': u.context, 'unit': u.to_dict(),
            'template': template, 'assignment': assignment_key(template, assignment),
            **{k: v for k, v in o.items() if k != 'compare'},
        }
        c = o.get('compare')
        has_receipt_err = bool(o.get('receipt_errors')) or bool((c or {}).get('receipt_errors'))
        if o['outcome'] == 'REACHED':
            reached_units.append(u)
            if c is not None and not has_receipt_err:
                compared_units.append(u)
        elif u.role == ROLE_POPULATION:
            if o['outcome'] == 'NOT_REACHED':
                not_reached_pop.append((u.branch, u.context, u.assignment))
            elif o['outcome'] == 'ERROR':
                error_pop.append((u.branch, u.context, u.assignment))
        if c is not None:
            for k in ('expected', 'observed', 'missing', 'extra', 'duplicate', 'mismatches', 'roster', 'errors', 'effective'):
                totals[k] += c['counts'][k]
            totals['receipt_errors'] += c['counts'].get('receipt_errors', 0)
            record['compare'] = c
            if c['counts']['mismatches']:
                mismatch_branches.add(scripts[template].family)
            if isinstance(c.get('worker_receipt'), str):
                worker_receipts_observed.add(c['worker_receipt'])
        per_unit.append(record)

    reached_pop_triples = [(u.branch, u.context, u.assignment) for u in reached_units if u.role == ROLE_POPULATION]
    compared_pop_triples = [(u.branch, u.context, u.assignment) for u in compared_units if u.role == ROLE_POPULATION]
    reached_witness_units = [u for u in reached_units if u.role == ROLE_WITNESS]
    compared_witness_units = [u for u in compared_units if u.role == ROLE_WITNESS]

    # Duplicate-aware COMPARED == REACHED (never set conversion).
    compared_equals_reached = (
        Counter(compared_units) == Counter(reached_units)
        and not exec_receipt_errors
        and totals.get('receipt_errors', 0) == 0
    )
    if not compared_equals_reached:
        refusals.append('REFUSE_EXECUTION_RECEIPT')

    # Spec v3: COMPARED == REACHED always comes WITH REACHED == A via expected.compare_assignments.
    assign_reached_cmp = None
    assign_compared_cmp = None
    if obligations is not None and expected is not None:
        norm_impossible = [
            {'assignments': [(b, c, a)], 'key': (b, c, a), 'rule': r}
            for b, c, a, r in expected_impossible_quads
        ]
        norm_obligations = {
            'assignments': expected_reachable_triples,
            'impossible': norm_impossible,
        }
        assign_reached_cmp = E.compare_assignments(
            norm_obligations, reached_pop_triples, not_reached=not_reached_pop, errors=error_pop,
        )
        assign_compared_cmp = E.compare_assignments(
            norm_obligations, compared_pop_triples, not_reached=not_reached_pop, errors=error_pop,
        )
        refusals += assign_reached_cmp['refusals']
        refusals += assign_compared_cmp['refusals']
    else:
        if (set(reached_pop_triples) & prod_removed_set) or (set(compared_pop_triples) & prod_removed_set):
            refusals.append('REFUSE_IMPOSSIBLE_REACHED')

    # Positive consumption from actually REACHED-and-compared population receipts (not just scheduled list).
    consumed_after = {u.template for u in compared_units if u.role == ROLE_POPULATION}
    if any(t not in consumed_after for t in production):
        refusals.append('REFUSE_SCRIPT_UNCONSUMED')

    if counts['NOT_REACHED']:
        refusals.append('REFUSE_NOT_REACHED')
    if counts['ERROR']:
        refusals.append('REFUSE_EXECUTION_ERROR')
    if any(r.get('reason') == 'assignment_binding' for r in per_unit):
        refusals.append(S.ASSIGNMENT_BINDING)
    for name, code in (('missing', 'REFUSE_KEYSET_MISSING'), ('extra', 'REFUSE_KEYSET_EXTRA'),
                       ('duplicate', 'REFUSE_KEYSET_DUPLICATE'), ('roster', 'REFUSE_READER_ROSTER'),
                       ('errors', 'REFUSE_READER_ERROR'), ('effective', 'REFUSE_EFFECTIVE_REQUEST')):
        if totals[name]:
            refusals.append(code)
    refusals += [f'REFUSE_READER_MISMATCH_{b}' for b in sorted(mismatch_branches)]
    exercised = sorted({r for u in per_unit for r in (u.get('compare') or {}).get('readers', [])})
    if exercised != sorted(READERS):
        refusals.append('REFUSE_READER_COVERAGE')
    results_path = out_dir / 'guard_units.jsonl'
    results_path.write_text(''.join(json.dumps(u, sort_keys=True, default=str) + '\n' for u in per_unit))

    # F14 positive counts and full reconciliation accounting.
    imp_set_for_disjoint = expected_impossible_set if expected is not None else prod_removed_set
    disjoint_ok = (
        not (prod_reachable_set & prod_removed_set)
        and (not (expected_reachable_set & expected_impossible_set) if expected is not None else True)
        and not (set(reached_pop_triples) & imp_set_for_disjoint)
        and not (set(compared_pop_triples) & imp_set_for_disjoint)
    )
    document['accounting'] = {
        'A': len(expected_reachable_triples) if expected is not None else None,
        'I': len(expected_impossible_quads) if expected is not None else None,
        'P': len(prod_reachable),
        'Pi': len(prod_removed_quads),
        'W': len(witness_units),
        'REACHED': len(reached_units),
        'REACHED_A': len(reached_pop_triples),
        'REACHED_W': len(reached_witness_units),
        'COMPARED': len(compared_units),
        'COMPARED_A': len(compared_pop_triples),
        'COMPARED_W': len(compared_witness_units),
        'expected_reachable': len(expected_reachable_triples) if expected is not None else None,
        'expected_impossible': len(expected_impossible_quads) if expected is not None else None,
        'expected_witnesses': len(witness_units),
        'compared_equals_reached': compared_equals_reached,
        'reached_equals_A': bool(assign_reached_cmp and assign_reached_cmp['exact']),
        'compared_equals_A': bool(assign_compared_cmp and assign_compared_cmp['exact']),
        'reached_equals_W': Counter(reached_witness_units) == Counter(witness_units),
        'compared_equals_W': Counter(compared_witness_units) == Counter(witness_units),
        'disjoint_reachable_impossible': disjoint_ok,
        'shared_witness_population_executions': 0,
        'witness_population_execution_mode': 'separate',
        'receipt_error_count': len(exec_receipt_errors),
        'receipt_errors': exec_receipt_errors[:20],
        'compare_assignments_reached': assign_reached_cmp,
        'compare_assignments_compared': assign_compared_cmp,
    }

    # Drift witnesses: the recorded examples reproduce their registered recordings and runtime metadata in this run.
    witness_runtime = {'schema': WITNESS_SCHEMA, 'mechanics_revision': G.MECHANICS_REVISION,
                       'driver_sha256': SIM.DRIVER_SHA256, 'node': document['node']}
    if record_witnesses is not None:
        _, current = witness_check(outcomes, units, None)
        record_witnesses.write_text(json.dumps({**witness_runtime, 'witnesses': current['current']},
                                               indent=1, sort_keys=True) + '\n')
    w_refusals, witness_detail = witness_check(outcomes, units, registered, runtime=witness_runtime)
    refusals += w_refusals

    # F6: independent allowlist-to-evidence obligation discharge (consumes by_token and parent-verified
    # population receipts directly — never trusts worker counts).
    from gpu_engine import a2_source_guard_obligations as O
    ob_spec = inject['branch_spec'] if 'branch_spec' in inject else json.loads((HERE / 'a2_source_guard_branch_spec.json').read_text())
    ob_allowlist = inject['allowlist'] if 'allowlist' in inject else allowlist['document']
    if 'obligation_receipts' in inject:
        ob_receipts = inject['obligation_receipts']
    else:
        ob_receipts = []
        for u in compared_units:
            if u.role != ROLE_POPULATION:
                continue
            o_rec = outcomes.get(u) or {}
            c_rec = o_rec.get('compare') or {}
            c_cnt = c_rec.get('counts') or {}
            if (c_cnt.get('expected', 0) <= 0
                    or c_cnt.get('observed', 0) != c_cnt.get('expected', 0)
                    or any(c_cnt.get(k, 0) for k in ('missing', 'extra', 'duplicate', 'mismatches', 'roster', 'errors', 'effective', 'receipt_errors'))
                    or c_rec.get('observed_values_sha256') != c_rec.get('expected_values_sha256')):
                continue
            script_obj = scripts.get(u.template)
            covers = tuple(getattr(script_obj, 'covers', ()) or ())
            ob_receipts.append({
                'unit': u,
                'job_sha256': o_rec['job_sha256'],
                'recording_sha256': o_rec['recording_sha256'],
                'worker_receipt': c_rec.get('worker_receipt'),
                'observed': (c_rec['observed_values_sha256'],),
                'semantic_witness': u.template,
                'predicates': covers if covers else None,
                'verified': True,
            })
    ob_impossible = obligations.get('impossible') if expected is not None and isinstance(obligations, Mapping) else None
    ob_verified_witnesses = None
    if isinstance(registered, Mapping) and isinstance(registered.get('witnesses'), Mapping):
        drifted = set((witness_detail.get('drift') or {}).keys())
        ob_verified_witnesses = set(registered['witnesses'].keys()) - drifted
    ob_scope = None
    if not qualifying and bool(inject.get('_diagnostic')) and 'scripts' in inject and scripts and 'obligation_receipts' not in inject:
        ob_scope = {
            (b.name, ctx)
            for b in B.BRANCHES
            for ctx in b.contexts
            if _branch_template_name(B, b, ctx) in scripts
        } or None
    ob_report = O.evaluate_allowlist_obligations(
        census,
        ob_spec,
        ob_allowlist,
        ob_receipts,
        registration=registration,
        impossible=ob_impossible,
        verified_witnesses=ob_verified_witnesses,
        by_token=by_token,
        registered_witnesses=registered,
        scope=ob_scope,
        qualifying=qualifying,
    )
    refusals += ob_report['refusals']
    (out_dir / 'allowlist_obligations.json').write_text(json.dumps(ob_report, indent=1, sort_keys=True, default=str) + '\n')
    document['allowlist_obligations'] = {
        'schema': ob_report['schema'],
        'scope': ob_report['scope'],
        'counts': ob_report['counts'],
        'representatives': ob_report['representatives'],
        'expected': ob_report['expected'],
        'discharged': ob_report['discharged'],
        'impossible': ob_report['impossible'],
        'closed': ob_report['closed'],
        'inert': ob_report['inert'],
        'out_of_scope': ob_report['out_of_scope'],
        'out_of_scope_tokens': ob_report['out_of_scope_tokens'],
        'missing': ob_report['missing'],
        'refusals': ob_report['refusals'],
        'sha256': hashlib.sha256((out_dir / 'allowlist_obligations.json').read_bytes()).hexdigest(),
    }

    # R6: the adapter leg on unmodified recordings with production input handling.
    # Never filter expected_reps by `if t in scripts`: a missing script must surface as REFUSE_ADAPTER_KEYSET_MISSING.
    expected_rep_templates = (
        sorted(set(expected) | set(template_roster))
        if expected is not None else sorted(set(production) | set(template_roster))
    )
    expected_reps = (
        sorted(adapter_units(expected_rep_templates, expected))
        if expected is not None else sorted(adapter_units(expected_rep_templates, production))
    )
    prod_reps = sorted(representatives)
    if expected is not None:
        if set(expected_reps) - set(prod_reps):
            refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
        if set(prod_reps) - set(expected_reps):
            refusals.append('REFUSE_ADAPTER_KEYSET_EXTRA')
    try:
        from pokezero.live_protocol_actor import _actionable
        if 'adapter' in inject:
            leg = inject['adapter'](expected_reps, rep_results, _READERS, maximum_pp, _actionable)
        else:
            leg = adapter_leg(expected_reps, rep_results,
                              G.compile_self_moves_catalog(source, root_path, root_path, node=node['_path']),
                              _READERS, maximum_pp, _actionable)
        gate_expected, gate_errors, _ = adapter_obligations(expected_reps, rep_results, _actionable)
        gate_refusals = list(leg.get('refusals') or [])
        if gate_errors and 'REFUSE_ADAPTER_ERROR' not in gate_refusals:
            gate_refusals.append('REFUSE_ADAPTER_ERROR')
        if (not expected_reps or not gate_expected
                or leg.get('units') != len(expected_reps)
                or leg.get('expected_keys') != len(gate_expected)
                or int(leg.get('observed_keys') or 0) < len(gate_expected)):
            if 'REFUSE_ADAPTER_KEYSET_MISSING' not in gate_refusals:
                gate_refusals.append('REFUSE_ADAPTER_KEYSET_MISSING')
        leg = dict(leg, refusals=sorted(set(gate_refusals)))
    except Exception as error:   # noqa: BLE001 - import failure or adapter failure refuses, never falls back
        leg = {'refusals': ['REFUSE_ADAPTER_ERROR'], 'error': f'{type(error).__name__}: {error}'}
    refusals += leg['refusals']
    (out_dir / 'adapter_leg.json').write_text(json.dumps(leg, sort_keys=True, default=str) + '\n')

    # R10 / F15: the device-anchor inventory the acceptance gate must cover, derived from the frozen
    # template roster (never filtered by `if t in scripts`), with registered branch, context, actual
    # affected role, real move/slot consequence and restoration/interruption category, bound to the
    # source and mechanics identities.
    _affected_role = B.affected_role if isinstance(getattr(B, 'AFFECTED_ROLE', None), Mapping) else _B_MOD.affected_role
    _branch_consequence = B.branch_consequence if isinstance(getattr(B, 'BRANCH_CATEGORY', None), Mapping) else _B_MOD.branch_consequence
    _branch_schema = B.SCHEMA if isinstance(getattr(B, 'SCHEMA', None), str) else _B_MOD.SCHEMA
    anchor_templates = sorted(set(template_roster) | set(production) | (set(expected) if expected is not None else set()))
    anchor_entries = []
    for t in anchor_templates:
        script_obj = scripts.get(t)
        b_obj, b_ctx = branch_by_tpl.get(t, (None, None))
        if isinstance(b_obj, _B_MOD.Branch):
            cons = _branch_consequence(b_obj, b_ctx)
            role = _affected_role(b_obj.name)
            anchor_entries.append({
                'branch': b_obj.name,
                'context': b_ctx,
                'template': t,
                'family': script_obj.family if script_obj is not None else b_obj.template,
                'effective_pressure_context': script_obj.ctx if script_obj is not None else None,
                'affected_role': role,
                'move_role': script_obj.move_holder if script_obj is not None else role,
                'script_present': script_obj is not None,
                'consequence': cons,
                'category': cons['category'],
                'anchors': b_obj.anchors,
                'summary': b_obj.summary,
                'population_units': len(production.get(t, ())),
            })
        else:
            b_name, b_ctx = template_to_branch_ctx.get(
                t, (script_obj.family, script_obj.ctx or '-') if script_obj is not None else (t, '-'),
            )
            role = (script_obj.move_holder or 'OURS') if script_obj is not None else 'OURS'
            anchor_entries.append({
                'branch': b_name,
                'context': b_ctx,
                'template': t,
                'family': script_obj.family if script_obj is not None else b_name,
                'effective_pressure_context': script_obj.ctx if script_obj is not None else None,
                'affected_role': role,
                'move_role': script_obj.move_holder if script_obj is not None else role,
                'script_present': script_obj is not None,
                'consequence': {'role': role, 'move': script_obj.move if script_obj is not None else None,
                                'slot_kind': 'custom_script', 'category': 'custom_script',
                                'effect': None, 'description': (script_obj.note if script_obj is not None else '') or b_name},
                'category': 'custom_script',
                'anchors': '',
                'summary': (script_obj.note if script_obj is not None else '') or b_name,
                'population_units': len(production.get(t, ())),
            })
    anchor_entries.sort(key=lambda e: (e['branch'], e['context']))
    anchor_inventory_doc = {
        'schema': 'pokezero.a2.source_guard_anchor_inventory.v2',
        'set_source': set_source,
        'source_hash': census.get('source_hash'),
        'census_identity_sha256': (census.get('identity') or {}).get('sha256'),
        'mechanics_revision': G.MECHANICS_REVISION,
        'driver_sha256': SIM.DRIVER_SHA256,
        'branch_table_schema': _branch_schema,
        'entries': anchor_entries,
    }
    (out_dir / 'anchor_inventory.json').write_text(json.dumps(anchor_inventory_doc, indent=1, sort_keys=True, default=str) + '\n')

    # R8: the registered prerequisites (bound to this run's verified mechanics root).
    try:
        if 'prerequisites' in inject:
            prerequisites = inject['prerequisites']
        else:
            from gpu_engine import a2_source_guard_diagnostic as D
            prerequisites = G.run_prerequisites(D, source=source, mechanics_root=root_path)
    except Exception as error:   # noqa: BLE001
        prerequisites = {'status': 'error', 'error': f'{type(error).__name__}: {error}'}
    if prerequisites.get('status') != 'passed':
        refusals.append('REFUSE_PREREQUISITE')

    # F12 4.5: Verify post-run source tree immutability (when qualifying) and record parent import closure separately.
    if qualifying and arch_detail.get('source_tree_sha256_before') is not None:
        tree_after = source_tree_sha256(REPO_ROOT)
        mutated = tree_after != arch_detail['source_tree_sha256_before']
        arch_detail['source_tree_sha256_after'] = tree_after
        arch_detail['source_mutated'] = mutated
        if mutated:
            refusals.append('REFUSE_SOURCE_MUTATED')
    document['import_closure'] = repo_import_closure(checkout_root=REPO_ROOT)

    document.update(outcomes=dict(counts), reader_keys=dict(totals), readers_exercised=exercised,
                    results_sha256=hashlib.sha256(results_path.read_bytes()).hexdigest(),
                    impossibility_evidence_sha256=impossibility_evidence_sha256,
                    worker_receipts_observed=sorted(worker_receipts_observed),
                    witnesses=witness_detail, adapter_leg={k: leg.get(k) for k in ('units', 'expected_keys', 'observed_keys',
                                                                                    'difference_count', 'rows_sha256', 'refusals', 'error')},
                    adapter_leg_sha256=hashlib.sha256((out_dir / 'adapter_leg.json').read_bytes()).hexdigest(),
                    anchor_inventory_sha256=hashlib.sha256((out_dir / 'anchor_inventory.json').read_bytes()).hexdigest(),
                    prerequisites=prerequisites, refusals=sorted(set(refusals)))
    return (G.REFUSE if document['refusals'] else G.PASS), document


_READERS: Mapping = {}
_MAXPP: Callable = lambda key: 0
_WORKER_RECEIPT: str | None = None
_WORKER_CHECKOUT_ROOT: Path = REPO_ROOT
_WORKER_MANIFEST: Mapping | None = None
_WORKER_VERIFIED_CLOSURE: dict[str, str] = {}
_ROWS: Mapping = {}


def _verify_worker_post_closure() -> str | None:
    """Verify any repository module lazily imported during comparison execution (F12 4.3)."""
    if _WORKER_RECEIPT is None:
        return None
    closure = repo_import_closure(checkout_root=_WORKER_CHECKOUT_ROOT)
    origins = closure['origins']
    if origins != _WORKER_VERIFIED_CLOSURE:
        if isinstance(_WORKER_MANIFEST, Mapping):
            for group, code in (('readers', 'REFUSE_READER_IDENTITY'), ('checker', 'REFUSE_CHECKER_IDENTITY')):
                entries = _WORKER_MANIFEST.get(group) or {}
                for name, spec_entry in entries.items():
                    if name in origins and isinstance(spec_entry, Mapping):
                        if origins[name] != spec_entry.get('sha256'):
                            raise WorkerProvenanceError([code], {'lazy_module': name})
        _WORKER_VERIFIED_CLOSURE.clear()
        _WORKER_VERIFIED_CLOSURE.update(origins)
    return closure['sha256']


def _compare_one(args: tuple[UnitIdentity, Mapping[str, Any], Mapping[str, Any]]) -> ComparisonReceipt:
    """One REACHED unit, in a worker: run both readers and effective-request checks, verify any lazily
    imported repository modules (F12 4.3), compute the job and recording digests from the received inputs,
    and return a bound ``ComparisonReceipt``."""
    unit, job, result = args
    c = compare_readers(job, result, _READERS, _MAXPP)
    effective = effective_request_problems(result)
    post_closure_sha = _verify_worker_post_closure()
    obs = tuple(c['observed_values'])
    return ComparisonReceipt(
        unit=unit,
        job_sha256=job_digest(job),
        recording_sha256=SIM.result_digest(result),
        attempts=int(job['attempt']) + 1,
        seed=tuple(result['seed']),
        worker_receipt=_WORKER_RECEIPT,
        worker_closure_sha256=post_closure_sha,
        observed=obs,
        observed_sha256=canonical_values_digest(obs),
        roster=tuple(c['roster']),
        errors=tuple(c['errors']),
        effective=tuple(effective),
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--set-source', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--identity-sha256', default=None, help='the registered sha256 of a2_source_guard_identity.json')
    parser.add_argument('--source-commit', default=None, help='preregistered 40-hex commit matching V2_SOURCE_COMMIT')
    parser.add_argument('--archive-sha256', default=None, help="preregistered 64-hex archive digest; must match the runner's source record (required in qualifying runs)")
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--record-witnesses', default=None, help='non-qualifying: write the witness file here')
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    code, document = run(args.set_source, args.root, out, identity_sha256=args.identity_sha256, workers=args.workers,
                         record_witnesses=Path(args.record_witnesses) if args.record_witnesses else None,
                         source_commit=args.source_commit, archive_sha256=args.archive_sha256)
    (out / 'guard.json').write_text(json.dumps(document, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps({'exit': code, 'outcomes': document.get('outcomes'), 'refusals': document.get('refusals'),
                      'error': document.get('error')}, default=str))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
