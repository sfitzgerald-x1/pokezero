"""The A2 counted entry point and verdict contract (design v2 §4, §5, §9; ER §2, §4, §5; RR §5).

This module owns:
  1. The counted entry (`evaluate_counted` and `python -m gpu_engine.a2_counted --qualifying ...`):
     - Fail-closed; runs only under the held runner's / launcher's `--qualifying` provenance (`V2_SOURCE_COMMIT`,
       `V2_ARCHIVE_SHA256`, and `source.json` when present). Never infers qualification from `run.json['qualifying']`.
     - Requires the frozen Stage 1 RegistrationManifest (`spec_digest`), Stage 2 CampaignFreeze (`freeze_id`), and
       frozen complete RunSpec (`run_spec_digest`), all rooted externally (acyclic binding).
     - Enforces the guarded-tree literal-source refusal (`guard_literal_source`), naming the `literal_L3` route.
     - Checks exact shard inventory (`MISSING_SHARD`, `EXTRA_RUN`), per-shard partition equality, single `exec_id` per
       homogeneous partition against the campaign route matrix, roster & actual pool constructor seeds, route-exact
       exclusions (DW: none; declared PW: 51-cell law 3; custom_P PW: 56-cell recomputed union), consumed-object
       completeness, external equivalence receipts, and bridge floors (excluding slice & controls).
  2. The unified verdict contract (`resolve_dev_verdict`):
     - `PASS_QUALIFYING` (exit 0): counted entry only, with complete valid evidence and zero findings.
     - `NON_QUALIFYING` (exit 3): registered development subset only, with zero findings and no false qualifying claim.
     - `FAIL` (exit 1): any missing or invalid evidence (invalid evidence always takes precedence over NON_QUALIFYING).
  3. Downstream acceptance (`accept_downstream_verdict`, `require_downstream_verdict`):
     - Accepts ONLY `PASS_QUALIFYING` bound to exact `spec_digest`, `freeze_id` and valid `evidence_digest`.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Any

from . import a2_registration as REG
from . import a2_schema as S

VERDICT_SCHEMA = 'pokezero.a2.counted_verdict.v1'
EXIT = MappingProxyType({'PASS_QUALIFYING': 0, 'FAIL': 1, 'NON_QUALIFYING': 3})
REPO_ROOT = Path(__file__).resolve().parents[1]


class CountedRefusal(ValueError):
    """A counted-entry or downstream refusal carrying an exact machine-readable code."""

    def __init__(self, code: str, where: str, detail: str = ''):
        super().__init__(f'{code} at {where}: {detail}' if detail else f'{code} at {where}')
        self.code = code
        self.where = where
        self.detail = str(detail)


# ---------------------------------------------------------------------------------------------------------------
# Guarded-tree literal-source refusal & L3 positive verification (design v2 §9; RR §5).

def is_guarded_tree(root: str | Path | None = None) -> bool:
    """True when this source tree carries the L4 admission guard (`gpu_engine/mechanics_guard.py`)."""
    base = Path(root) if root is not None else REPO_ROOT
    guard_file = base / 'gpu_engine' / 'mechanics_guard.py'
    if guard_file.is_file():
        return True
    mod = sys.modules.get('gpu_engine.mechanics_guard')
    return mod is not None and (hasattr(mod, 'require_admitted_tables') or hasattr(mod, 'compile_admitted_tables'))


def guard_literal_source(
    source_kind: str,
    *,
    route: str | None = None,
    guarded: bool | None = None,
    root: str | Path | None = None,
) -> None:
    """Refuse a literal source on a guarded tree before construction, explicitly naming the `literal_L3` route."""
    tree_guarded = is_guarded_tree(root) if guarded is None else bool(guarded)
    if tree_guarded and (source_kind == 'literal' or route == 'literal_L3'):
        raise CountedRefusal(
            'LITERAL_SOURCE_ON_GUARDED_TREE',
            route or 'source',
            'guarded tree refuses literal source before construction; execute literal witnesses on the '
            f'literal_L3 route ({REG.L3_RECEIPT_WORDING})',
        )


def verify_l3_route_positive(
    freeze: REG.CampaignFreeze,
    manifest: REG.RegistrationManifest,
) -> str:
    """Positively verify the `literal_L3` route against the campaign freeze and carry-forward receipt (RR §5).

    Absence of `mechanics_guard` is never proof of L3: this requires the registered `literal_L3` entry in `freeze`
    and the L3->L4 carry-forward identity receipt with the exact registered wording in `manifest`.
    """
    if 'literal_L3' not in freeze.routes:
        raise CountedRefusal('L3_ROUTE_UNREGISTERED', 'freeze.routes',
                             'campaign freeze has no registered literal_L3 route')
    l3_receipt = manifest.equivalence_receipts['l3_to_l4_identity']
    if l3_receipt['wording'] != REG.L3_RECEIPT_WORDING:
        raise CountedRefusal('L3_WORDING_MISMATCH', 'equivalence_receipts.l3_to_l4_identity',
                             f"expected wording {REG.L3_RECEIPT_WORDING!r}")
    if l3_receipt['l4_literal_refusal_verified'] is not True:
        raise CountedRefusal('L3_REFUSAL_UNVERIFIED', 'equivalence_receipts.l3_to_l4_identity',
                             'L4 literal refusal negative control must be verified')
    return freeze.exec_id_for('literal_L3')


# ---------------------------------------------------------------------------------------------------------------
# Launcher / held-runner `--qualifying` provenance binding.

def require_qualifying_env(
    *,
    env: dict[str, str] | os._Environ | None = None,
    source_json: str | Path | None = None,
    freeze: REG.CampaignFreeze | None = None,
    route: str | None = None,
) -> dict[str, str]:
    """Verify the held runner's / launcher's `--qualifying` environment bindings (fail-closed)."""
    e = os.environ if env is None else env
    commit = e.get('V2_SOURCE_COMMIT')
    archive_sha = e.get('V2_ARCHIVE_SHA256')
    if not commit or not REG.COMMIT_RE.fullmatch(commit):
        raise CountedRefusal('NOT_QUALIFYING_ENTRY', 'env.V2_SOURCE_COMMIT',
                             'counted entry requires held runner --qualifying (40-hex V2_SOURCE_COMMIT)')
    if not archive_sha or not REG.SHA256_RE.fullmatch(archive_sha):
        raise CountedRefusal('NOT_QUALIFYING_ENTRY', 'env.V2_ARCHIVE_SHA256',
                             'counted entry requires held runner --qualifying (64-hex V2_ARCHIVE_SHA256)')
    src_path: Path | None = None
    if source_json is not None:
        src_path = Path(source_json)
        if not src_path.is_file():
            raise CountedRefusal('QUALIFYING_SOURCE_MISSING', str(src_path), 'source.json missing')
    elif e.get('HELD_OUT'):
        candidate = Path(e['HELD_OUT']).parent / 'source.json'
        if candidate.is_file():
            src_path = candidate
    if src_path is not None:
        try:
            doc = S.loads(src_path.read_text(encoding='utf-8'))
        except (OSError, ValueError, S.SchemaError) as exc:
            raise CountedRefusal('QUALIFYING_SOURCE_MISMATCH', str(src_path), str(exc)) from exc
        if not isinstance(doc, dict) or doc.get('commit') != commit or doc.get('archive_sha256') != archive_sha:
            raise CountedRefusal('QUALIFYING_SOURCE_MISMATCH', str(src_path),
                                 'source.json commit/archive_sha256 disagrees with V2_SOURCE_COMMIT/V2_ARCHIVE_SHA256')
    if freeze is not None and route is not None:
        expected_archive = freeze.routes[route]['archive_sha256']
        if archive_sha != expected_archive:
            raise CountedRefusal('QUALIFYING_ARCHIVE_MISMATCH', f'routes.{route}',
                                 f'V2_ARCHIVE_SHA256 {archive_sha} != freeze archive {expected_archive}')
    return {'commit': commit, 'archive_sha256': archive_sha}


# ---------------------------------------------------------------------------------------------------------------
# Unified development verdict resolution (wired from a2_evaluate.evaluate).

def resolve_dev_verdict(
    findings,
    *,
    development_subset: str | None,
    stats: dict[str, Any] | None = None,
    allowed_subsets: tuple[str, ...] | list[str] | set[str] | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Resolve the verdict for a non-counted `a2_evaluate.evaluate` call.

    - Any finding -> FAIL (invalid evidence always takes precedence over NON_QUALIFYING).
    - Registered development subset with zero findings -> NON_QUALIFYING.
    - Unregistered development subset -> FAIL (UNREGISTERED_DEVELOPMENT_SUBSET).
    - No development subset (not called through counted entry) -> FAIL (NOT_COUNTED_ENTRY).
    """
    stats = {} if stats is None else stats
    if findings.items:
        return 'FAIL', findings.items, stats
    if development_subset:
        permitted = set(REG.REGISTERED_DEVELOPMENT_SUBSETS if allowed_subsets is None else allowed_subsets)
        if development_subset in permitted:
            return 'NON_QUALIFYING', [], stats
        findings.fail('UNREGISTERED_DEVELOPMENT_SUBSET', 'run',
                      f'{development_subset!r} is not a registered development subset ({sorted(permitted)})')
        return 'FAIL', findings.items, stats
    findings.fail('NOT_COUNTED_ENTRY', 'run',
                  'only the counted entry (a2_counted --qualifying) with the frozen run specification can qualify')
    return 'FAIL', findings.items, stats


# ---------------------------------------------------------------------------------------------------------------
# Frozen complete RunSpec (pokezero.a2.run_spec.v1).

@dataclass(frozen=True)
class RunSpec:
    """Deeply immutable frozen complete run specification."""
    sha256: str
    registration_sha256: str
    freeze_id: str
    runs: MappingProxyType
    raw: MappingProxyType


def validate_run_spec(
    doc: Any,
    *,
    manifest: REG.RegistrationManifest,
    freeze: REG.CampaignFreeze,
    sha256: str | None = None,
) -> RunSpec:
    """Validate a complete run specification against Stage 1 manifest and Stage 2 campaign freeze."""
    if not isinstance(doc, dict):
        raise CountedRefusal('RUN_SPEC_SCHEMA', '$', 'run spec must be a JSON object')
    req = ('schema', 'registration_sha256', 'freeze_id', 'runs')
    missing = [k for k in req if k not in doc]
    if missing:
        raise CountedRefusal('RUN_SPEC_MISSING_FIELD', f'$.{missing[0]}', f'missing {missing}')
    extra = sorted(set(doc) - set(req))
    if extra:
        raise CountedRefusal('RUN_SPEC_SCHEMA', f'$.{extra[0]}', f'unexpected field(s): {extra}')
    if doc['schema'] != REG.RUN_SPEC_SCHEMA:
        raise CountedRefusal('RUN_SPEC_SCHEMA', '$.schema', f"expected {REG.RUN_SPEC_SCHEMA!r}")
    if doc['registration_sha256'] != manifest.sha256:
        raise CountedRefusal('RUN_SPEC_REGISTRATION_MISMATCH', '$.registration_sha256',
                             f"got {doc['registration_sha256']!r}, expected {manifest.sha256}")
    if doc['freeze_id'] != freeze.freeze_id:
        raise CountedRefusal('RUN_SPEC_FREEZE_MISMATCH', '$.freeze_id',
                             f"got {doc['freeze_id']!r}, expected {freeze.freeze_id}")
    runs = doc['runs']
    if not isinstance(runs, dict) or not runs:
        raise CountedRefusal('RUN_SPEC_EMPTY', '$.runs', 'non-empty runs mapping required')
    seen_bridge_shards: set[int] = set()
    for name, entry in sorted(runs.items()):
        p = f'runs.{name}'
        if not isinstance(name, str) or not name:
            raise CountedRefusal('RUN_SPEC_SCHEMA', p, 'non-empty run name required')
        if not isinstance(entry, dict):
            raise CountedRefusal('RUN_SPEC_SCHEMA', p, 'run entry must be a mapping')
        ereq = ('kind', 'route', 'expected_exec_id', 'expected_units')
        eopt = ('shard_id', 'control_signature')
        emissing = [k for k in ereq if k not in entry or entry[k] is None]
        if emissing:
            raise CountedRefusal('RUN_SPEC_MISSING_FIELD', f'{p}.{emissing[0]}', f'missing/None {emissing}')
        eextra = sorted(set(entry) - set(ereq) - set(eopt))
        if eextra:
            raise CountedRefusal('RUN_SPEC_SCHEMA', f'{p}.{eextra[0]}', f'unexpected field(s): {eextra}')
        kind, route = entry['kind'], entry['route']
        if kind not in REG.UNIT_KINDS:
            raise CountedRefusal('RUN_SPEC_SCHEMA', f'{p}.kind', f'unknown unit kind {kind!r}')
        if route not in REG.UNIT_ALLOWED_ROUTES[kind]:
            raise CountedRefusal('RUN_SPEC_ROUTE_INVALID', f'{p}.route',
                                 f'route {route!r} not permitted for kind {kind!r}')
        want_exec = freeze.exec_id_for(route)
        if entry['expected_exec_id'] != want_exec:
            raise CountedRefusal('EXEC_ID_MISMATCH', f'{p}.expected_exec_id',
                                 f"got {entry['expected_exec_id']!r}, freeze route {route} has {want_exec}")
        units = entry['expected_units']
        if (not isinstance(units, list) or not units
                or not all(isinstance(u, str) and u for u in units)
                or len(set(units)) != len(units)):
            raise CountedRefusal('RUN_SPEC_SCHEMA', f'{p}.expected_units',
                                 'non-empty duplicate-free list of unit ids required')
        if kind == 'a2_bridge':
            sid = entry.get('shard_id')
            if sid is not None:
                if isinstance(sid, bool) or not isinstance(sid, int) or not (0 <= sid < REG.ROSTER_SHARDS):
                    raise CountedRefusal('RUN_SPEC_SCHEMA', f'{p}.shard_id', f'bad shard_id {sid!r}')
                if sid in seen_bridge_shards:
                    raise CountedRefusal('DUPLICATE_SHARD', f'{p}.shard_id', f'duplicate bridge shard {sid}')
                seen_bridge_shards.add(sid)
        if kind in REG.CONTROL_KINDS:
            csig = entry.get('control_signature')
            if csig not in manifest.controls['signatures']:
                raise CountedRefusal('CONTROL_SIGNATURE_INVALID', f'{p}.control_signature',
                                     f'unknown control signature {csig!r}')
    digest = sha256 if sha256 is not None else REG.sha256_bytes(REG.canonical_bytes(doc))
    return RunSpec(
        sha256=digest,
        registration_sha256=manifest.sha256,
        freeze_id=freeze.freeze_id,
        runs=REG.freeze_value(copy.deepcopy(runs)),
        raw=REG.freeze_value(copy.deepcopy(doc)),
    )


def load_run_spec(
    path: str | Path,
    expected_sha256: str | None,
    *,
    manifest: REG.RegistrationManifest,
    freeze: REG.CampaignFreeze,
) -> RunSpec:
    """Load and digest-verify the frozen complete run specification."""
    if expected_sha256 is None or not REG.SHA256_RE.fullmatch(expected_sha256):
        raise CountedRefusal('RUN_SPEC_DIGEST_MISSING', 'expected_sha256',
                             'a full 64-hex run_spec sha256 is required')
    p = Path(path)
    try:
        blob = p.read_bytes()
    except OSError as exc:
        raise CountedRefusal('RUN_SPEC_UNREADABLE', str(p), str(exc)) from exc
    got = REG.sha256_bytes(blob)
    if got != expected_sha256:
        raise CountedRefusal('RUN_SPEC_DIGEST_MISMATCH', str(p),
                             f'run_spec sha256 {got} != expected {expected_sha256}')
    try:
        doc = S.loads(blob.decode('utf-8'))
    except (UnicodeDecodeError, ValueError, S.SchemaError) as exc:
        raise CountedRefusal('RUN_SPEC_UNREADABLE', str(p), str(exc)) from exc
    return validate_run_spec(doc, manifest=manifest, freeze=freeze, sha256=got)


# ---------------------------------------------------------------------------------------------------------------
# Counted evaluation entry point.

def _make_verdict(
    verdict: str,
    findings_items: list[dict[str, Any]],
    *,
    spec_digest: str | None,
    run_spec_digest: str | None,
    freeze_id: str | None,
    evidence_digest: str | None,
    exec_ids: dict[str, str] | None = None,
    launcher_binding: dict[str, str] | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        'schema': VERDICT_SCHEMA,
        'verdict': verdict,
        'exit_code': EXIT[verdict],
        'spec_digest': spec_digest,
        'run_spec_digest': run_spec_digest,
        'freeze_id': freeze_id,
        'evidence_digest': evidence_digest,
        'exec_ids': dict(exec_ids or {}),
        'launcher_binding': dict(launcher_binding) if launcher_binding is not None else None,
        'findings': list(findings_items),
        'n_findings': len(findings_items),
        'stats': dict(stats or {}),
    }


def _check_external_receipts(receipts_dir: str | Path, manifest: REG.RegistrationManifest, f) -> dict[str, str]:
    """Verify every required external equivalence receipt file against its exact registered sha256."""
    base = Path(receipts_dir)
    digests: dict[str, str] = {}
    rc = manifest.equivalence_receipts
    simple = (
        ('real_wire', 'real_wire.json', rc['real_wire']['receipt_sha256']),
        ('eager_xcheck', 'eager_xcheck.json', rc['eager_xcheck']['receipt_sha256']),
        ('w_construction_equivalence', 'w_construction_equivalence.json',
         rc['w_construction_equivalence']['receipt_sha256']),
        ('trainer_equivalence', 'trainer_equivalence.json', rc['trainer_equivalence']['receipt_sha256']),
    )
    for label, filename, want_sha in simple:
        p = base / filename
        if not p.is_file():
            f.fail('RECEIPT_MISSING', label, f'missing {filename}')
            continue
        got = REG.sha256_file(p)
        if got != want_sha:
            f.fail('RECEIPT_DIGEST_MISMATCH', label, f'{got} != registered {want_sha}')
            continue
        digests[label] = got
    for spec_name, want_sha in sorted(rc['l3_to_l4_identity']['specializations'].items()):
        p = base / f'l3_to_l4_{spec_name}.json'
        if not p.is_file():
            f.fail('RECEIPT_MISSING', f'l3_to_l4.{spec_name}', f'missing {p.name}')
            continue
        got = REG.sha256_file(p)
        if got != want_sha:
            f.fail('RECEIPT_DIGEST_MISMATCH', f'l3_to_l4.{spec_name}', f'{got} != registered {want_sha}')
            continue
        digests[f'l3_to_l4.{spec_name}'] = got
    return digests


def evaluate_counted(
    *,
    runs: dict[str, str | Path],
    registration_path: str | Path,
    registration_sha256: str | None,
    freeze_path: str | Path,
    freeze_id: str | None,
    run_spec_path: str | Path,
    run_spec_sha256: str | None,
    lawdep_cells_path: str | Path,
    manifest_path: str | Path,
    capabilities_path: str | Path,
    custom_union_paths: tuple[str | Path, str | Path, str | Path] | None = None,
    roster_path: str | Path | None = None,
    a2_bridge_roster_path: str | Path | None = None,
    receipts_dir: str | Path | None = None,
    qualifying: bool = False,
    env: dict[str, str] | os._Environ | None = None,
    source_json: str | Path | None = None,
    require_full_bridge_population: bool = True,
    check_floors: bool = True,
    check_consumed: bool = True,
    check_manifest_file_digests: bool = True,
    check_runtime_identity: bool = False,
) -> dict[str, Any]:
    """Fail-closed counted evaluation entry point (returns a canonical pokezero.a2.counted_verdict.v1 dict)."""
    from . import a2_evaluate as E

    f = E.Findings()
    launcher_binding: dict[str, str] | None = None
    reg_manifest: REG.RegistrationManifest | None = None
    freeze: REG.CampaignFreeze | None = None
    run_spec: RunSpec | None = None

    # 1. Must be invoked through the counted --qualifying entry under held runner's --qualifying provenance.
    if not qualifying:
        f.fail('NOT_QUALIFYING_ENTRY', 'entry', 'counted evaluation requires --qualifying')
        return _make_verdict('FAIL', f.items, spec_digest=registration_sha256, run_spec_digest=run_spec_sha256,
                             freeze_id=freeze_id, evidence_digest=None)
    try:
        launcher_binding = require_qualifying_env(env=env, source_json=source_json)
    except CountedRefusal as exc:
        f.fail(exc.code, exc.where, exc.detail)
        return _make_verdict('FAIL', f.items, spec_digest=registration_sha256, run_spec_digest=run_spec_sha256,
                             freeze_id=freeze_id, evidence_digest=None)

    # 2. Load Stage 1 RegistrationManifest (fail-closed on any None/missing/mismatched member).
    try:
        reg_manifest = REG.load_registration(registration_path, registration_sha256)
    except REG.RegistrationError as exc:
        f.fail(exc.code, exc.path, exc.detail)
        return _make_verdict('FAIL', f.items, spec_digest=registration_sha256, run_spec_digest=run_spec_sha256,
                             freeze_id=freeze_id, evidence_digest=None, launcher_binding=launcher_binding)

    # 3. Load Stage 2 CampaignFreeze (freeze_id -> route matrix -> exec_ids).
    try:
        freeze = REG.load_campaign_freeze(freeze_path, freeze_id, manifest=reg_manifest)
    except REG.RegistrationError as exc:
        f.fail(exc.code, exc.path, exc.detail)
        return _make_verdict('FAIL', f.items, spec_digest=reg_manifest.sha256, run_spec_digest=run_spec_sha256,
                             freeze_id=freeze_id, evidence_digest=None, launcher_binding=launcher_binding)

    # 4. Load frozen complete RunSpec.
    try:
        run_spec = load_run_spec(run_spec_path, run_spec_sha256, manifest=reg_manifest, freeze=freeze)
    except (CountedRefusal, REG.RegistrationError) as exc:
        code = exc.code
        where = getattr(exc, 'where', getattr(exc, 'path', 'run_spec'))
        f.fail(code, where, exc.detail)
        return _make_verdict('FAIL', f.items, spec_digest=reg_manifest.sha256, run_spec_digest=run_spec_sha256,
                             freeze_id=freeze.freeze_id, evidence_digest=None,
                             exec_ids=dict(freeze.exec_ids), launcher_binding=launcher_binding)

    # 5. Load & digest-verify exclusion files, roster, capabilities and readout manifest implementation.
    try:
        lawdep_cells = REG.load_lawdep_cells(lawdep_cells_path, reg_manifest)
    except REG.RegistrationError as exc:
        f.fail(exc.code, exc.path, exc.detail)
        lawdep_cells = frozenset()

    has_custom_p = any(entry['route'] == 'custom_P' for entry in run_spec.runs.values())
    custom_union_cells: frozenset[tuple[str, str, int]] | None = None
    if custom_union_paths is not None:
        try:
            custom_union_cells = REG.verify_custom_exclusion_union(*custom_union_paths, reg_manifest)
        except REG.RegistrationError as exc:
            f.fail(exc.code, exc.path, exc.detail)
    elif has_custom_p:
        f.fail('EXCLUSION_DIGEST_MISMATCH', 'pw_custom_union',
               'custom_P runs require custom_union_paths (union, setsource, lawdep) for set-equality verification')

    has_bridge = any(entry['kind'] == 'a2_bridge' for entry in run_spec.runs.values())
    if roster_path is not None:
        try:
            REG.verify_roster_file(roster_path, reg_manifest)
        except REG.RegistrationError as exc:
            f.fail(exc.code, exc.path, exc.detail)
    elif has_bridge:
        f.fail('ROSTER_MISSING', 'roster', 'a2_bridge counted evaluation requires the registered 40,000-pair roster')

    if a2_bridge_roster_path is not None:
        try:
            bdoc = S.loads(Path(a2_bridge_roster_path).read_text(encoding='utf-8'))
            REG.verify_a2_bridge_roster(bdoc, reg_manifest)
        except REG.RegistrationError as exc:
            f.fail(exc.code, exc.path, exc.detail)
        except (OSError, ValueError, S.SchemaError) as exc:
            f.fail('ROSTER_DIGEST_MISMATCH', str(a2_bridge_roster_path), str(exc))

    if check_manifest_file_digests:
        caps_p = Path(capabilities_path)
        if not caps_p.is_file() or REG.sha256_file(caps_p) != reg_manifest.capabilities['sha256']:
            f.fail('CAPABILITIES_DIGEST_MISMATCH', str(caps_p), 'capabilities file does not match registered digest')
        man_p = Path(manifest_path)
        if not man_p.is_file() or REG.sha256_file(man_p) != reg_manifest.readout_manifest['json_sha256']:
            f.fail('MANIFEST_DIGEST_MISMATCH', str(man_p), 'readout manifest JSON does not match registered digest')
        impl_p = REPO_ROOT / reg_manifest.readout_manifest['impl_path']
        if not impl_p.is_file() or REG.sha256_file(impl_p) != reg_manifest.readout_manifest['impl_sha256']:
            f.fail('MANIFEST_IMPL_DIGEST_MISMATCH', str(impl_p),
                   'readout manifest implementation file does not match registered digest')

    # Verify literal_L3 route positively if any run uses it.
    if any(entry['route'] == 'literal_L3' for entry in run_spec.runs.values()):
        try:
            verify_l3_route_positive(freeze, reg_manifest)
        except CountedRefusal as exc:
            f.fail(exc.code, exc.where, exc.detail)

    # 6. Exact shard / run inventory check: missing shard and extra run BOTH give FAIL.
    expected_names = set(run_spec.runs.keys())
    submitted_names = set(runs.keys())
    for missing_name in sorted(expected_names - submitted_names):
        f.fail('MISSING_SHARD', missing_name, f'expected run/shard {missing_name!r} is missing from submission')
    for extra_name in sorted(submitted_names - expected_names):
        f.fail('EXTRA_RUN', extra_name, f'submitted run {extra_name!r} is not in the frozen run specification')

    # 7. Per-shard semantic + identity + partition + seed checks.
    seal_digests: dict[str, str] = {}
    seen_units_by_kind: dict[str, set[str]] = {}
    bridge_pairs_seen: dict[int, dict[str, Any]] = {}
    bridge_views = 0
    bridge_turn10 = 0
    bridge_seats = [0, 0]
    slice_pair_set = set(REG.slice_pairs())
    total_stats = dict(runs_checked=0, units=0, rows=0, compared=0, waiting=0, terminal=0, anchors=0,
                       bridge_pairs=0, bridge_views=0, bridge_turn10=0)

    for run_name in sorted(expected_names & submitted_names):
        entry = run_spec.runs[run_name]
        run_dir = Path(runs[run_name])
        if not run_dir.is_dir():
            f.fail('MISSING_SHARD', run_name, f'run directory {run_dir} does not exist')
            continue

        seal_path = run_dir / 'seal.json'
        if seal_path.is_file():
            seal_digests[run_name] = REG.sha256_file(seal_path)

        route = entry['route']
        expected_exec = entry['expected_exec_id']
        route_pw_cells = (lawdep_cells if route == 'declared'
                          else custom_union_cells if route == 'custom_P'
                          else None)

        run_stats, parsed = E.evaluate_run_evidence(
            run_dir,
            lawdep_cells=route_pw_cells,
            manifest=manifest_path,
            capabilities=capabilities_path,
            f=f,
            allow_qualifying_flag=True,
        )
        total_stats['runs_checked'] += 1
        for k in ('units', 'rows', 'compared', 'waiting', 'terminal', 'anchors'):
            total_stats[k] += int(run_stats.get(k, 0))
        if parsed is None:
            continue

        seal_rec = parsed['seal']
        run_doc = parsed['run_doc']
        units = parsed['units']
        rows = parsed['rows']

        # Route and exec_id homogeneity on seal, run.json, every unit and every row.
        if seal_rec.get('exec_id') != expected_exec:
            f.fail('EXEC_ID_MISMATCH', f'{run_name}/seal.json',
                   f"seal exec_id {seal_rec.get('exec_id')!r} != registered {expected_exec}")
        if run_doc.get('exec_id') != expected_exec:
            f.fail('EXEC_ID_MISMATCH', f'{run_name}/run.json',
                   f"run.json exec_id {run_doc.get('exec_id')!r} != registered {expected_exec}")
        if run_doc.get('route') != route:
            f.fail('ROUTE_MISMATCH', f'{run_name}/run.json',
                   f"run.json route {run_doc.get('route')!r} != expected {route!r}")

        # Sealed runtime identity bound to CampaignFreeze route entry & exec_id.
        route_freeze = freeze.routes.get(route)
        has_rt = ((run_dir / 'runtime_identity.json').is_file()
                  or run_doc.get('runtime_identity') is not None
                  or (route_freeze is not None and route_freeze.get('runtime_identity_sha256') is not None))
        if check_runtime_identity or has_rt:
            from . import a2_runtime_identity as RI
            RI.verify_runtime_identity(
                run_dir,
                run_doc=run_doc,
                seal_rec=seal_rec,
                sealed_files=parsed['files'],
                findings=f,
                expected_exec_id=expected_exec,
                expected_route=route,
                route_freeze_entry=route_freeze,
                require_record=True,
            )

        # Completeness and refusal checks.
        comp = run_doc.get('completeness')
        if not isinstance(comp, dict) or comp.get('complete') is not True:
            f.fail('INCOMPLETE_RUN', f'{run_name}/run.json', f'completeness={comp!r}')
        if run_doc.get('refusal') is not None:
            f.fail('RUN_REFUSED', f'{run_name}/run.json', str(run_doc.get('refusal'))[:300])

        # Consumed-object check.
        if check_consumed:
            cc = run_doc.get('consumed_check')
            want_cc_sha = reg_manifest.lineage_and_tables['consumed_registration_sha256']
            if (not isinstance(cc, dict) or cc.get('complete') is not True
                    or cc.get('development_only') is True or cc.get('reasons')):
                f.fail('CONSUMED_CHECK_INCOMPLETE', f'{run_name}/run.json', f'consumed_check={cc!r}')
            elif cc.get('registration_sha256') != want_cc_sha:
                f.fail('CONSUMED_REGISTRATION_MISMATCH', f'{run_name}/run.json',
                       f"got {cc.get('registration_sha256')!r}, expected {want_cc_sha}")

        # Per-shard partition equality (exact unit set, no duplicates across shards of same kind).
        actual_units = [u['unit'] for u in units]
        want_units = list(entry['expected_units'])
        if set(actual_units) != set(want_units):
            missing_u = sorted(set(want_units) - set(actual_units))[:10]
            extra_u = sorted(set(actual_units) - set(want_units))[:10]
            f.fail('SHARD_PARTITION_MISMATCH', run_name,
                   f'missing={missing_u}, extra={extra_u}')
        kind_seen = seen_units_by_kind.setdefault(entry['kind'], set())
        for u in units:
            uname = u['unit']
            if uname in kind_seen:
                f.fail('DUPLICATE_UNIT', f'{run_name}/{uname}', 'unit appears in multiple shards')
            kind_seen.add(uname)
            if u['exec_id'] != expected_exec:
                f.fail('EXEC_ID_MISMATCH', f'{run_name}/{uname}',
                       f"unit exec_id {u['exec_id']!r} != {expected_exec}")
            if u['route'] != route:
                f.fail('ROUTE_MISMATCH', f'{run_name}/{uname}', f"unit route {u['route']!r} != {route!r}")
            if entry['kind'] in ('a2_bridge', 'a2_slice'):
                try:
                    pid = REG.verify_unit_seeds(u)
                except REG.RegistrationError as exc:
                    f.fail(exc.code, f'{run_name}/{uname}', exc.detail)
                    pid = None
                if not REG.SHA256_RE.fullmatch(str(u.get('comparison_digest') or '')):
                    f.fail('COMPARISON_DIGEST_MISSING', f'{run_name}/{uname}',
                           'counted bridge/slice unit requires a valid 64-hex comparison_digest')
                if entry['kind'] == 'a2_bridge' and pid is not None:
                    bridge_pairs_seen[pid] = u['address']
                    if entry.get('shard_id') is not None and REG.shard_of_pair(pid) != entry['shard_id']:
                        f.fail('SHARD_PARTITION_MISMATCH', f'{run_name}/{uname}',
                               f"pair {pid} belongs to shard {REG.shard_of_pair(pid)}, not {entry['shard_id']}")

        for r in rows:
            where = f"{run_name}/{r['unit']}/{r['step']}/{r['seat']}"
            if r['exec_id'] != expected_exec:
                f.fail('EXEC_ID_MISMATCH', where, f"row exec_id {r['exec_id']!r} != {expected_exec}")
            if r['route'] != route:
                f.fail('ROUTE_MISMATCH', where, f"row route {r['route']!r} != {route!r}")
            if entry['kind'] == 'a2_bridge' and r['class'] == 'COMPARED':
                m = REG.PAIR_UNIT_RE.fullmatch(r['unit'])
                pid = int(m.group(1)) if m else None
                if pid is not None and pid not in slice_pair_set:
                    bridge_views += 1
                    bridge_seats[r['seat']] += 1
                    turn = (r.get('frames') or {}).get('turn')
                    if isinstance(turn, int) and not isinstance(turn, bool) and turn >= 10:
                        bridge_turn10 += 1

    # 8. Global A2 bridge roster + address digest + floors.
    total_stats['bridge_pairs'] = len(bridge_pairs_seen)
    total_stats['bridge_views'] = bridge_views
    total_stats['bridge_turn10'] = bridge_turn10
    if has_bridge:
        if require_full_bridge_population:
            want_pairs = set(REG.a2_bridge_pairs())
            if set(bridge_pairs_seen) != want_pairs:
                f.fail('BRIDGE_ROSTER_MISMATCH', 'a2_bridge',
                       f'covered {len(bridge_pairs_seen)} pairs, expected exact {len(want_pairs)} Branch B pairs')
            else:
                recorded_sha = REG.sha256_bytes(REG.canonical_bytes(
                    [dict(pair=p, **bridge_pairs_seen[p]) for p in sorted(bridge_pairs_seen)]))
                want_addr_sha = reg_manifest.a2_choice['addresses_sha256']
                if recorded_sha != want_addr_sha:
                    f.fail('BRIDGE_ADDRESS_DIGEST_MISMATCH', 'a2_bridge',
                           f'bridge addresses sha256 {recorded_sha} != registered {want_addr_sha}')
        if check_floors:
            floors = reg_manifest.a2_choice['floors']
            if bridge_views < floors['compared_views']:
                f.fail('BRIDGE_FLOOR_SHORTFALL', 'a2_bridge.compared_views',
                       f"{bridge_views} < {floors['compared_views']}")
            if bridge_turn10 < floors['turn10_views']:
                f.fail('BRIDGE_FLOOR_SHORTFALL', 'a2_bridge.turn10_views',
                       f"{bridge_turn10} < {floors['turn10_views']}")
            if bridge_views > 0:
                s0 = bridge_seats[0] / bridge_views
                s1 = bridge_seats[1] / bridge_views
                if s0 < floors['seat_share'] or s1 < floors['seat_share']:
                    f.fail('BRIDGE_FLOOR_SHORTFALL', 'a2_bridge.seat_share',
                           f"seat shares ({s0:.4f}, {s1:.4f}) < {floors['seat_share']}")

    # 9. External equivalence receipts.
    receipt_digests: dict[str, str] = {}
    if receipts_dir is not None:
        receipt_digests = _check_external_receipts(receipts_dir, reg_manifest, f)

    # 10. Evidence digest over exact sorted seal digests + external receipt digests.
    evidence_digest = REG.sha256_bytes(REG.canonical_bytes({
        'seals': dict(sorted(seal_digests.items())),
        'receipts': dict(sorted(receipt_digests.items())),
    }))

    verdict = 'PASS_QUALIFYING' if not f.items else 'FAIL'
    return _make_verdict(
        verdict,
        f.items,
        spec_digest=reg_manifest.sha256,
        run_spec_digest=run_spec.sha256,
        freeze_id=freeze.freeze_id,
        evidence_digest=evidence_digest,
        exec_ids=dict(freeze.exec_ids),
        launcher_binding=launcher_binding,
        stats=total_stats,
    )


# ---------------------------------------------------------------------------------------------------------------
# Downstream acceptance gate (design v2 §5; ER §2).

def accept_downstream_verdict(
    verdict_doc: Any,
    *,
    expected_spec_digest: str,
    expected_freeze_id: str,
    expected_evidence_digest: str | None = None,
    expected_run_spec_digest: str | None = None,
) -> tuple[bool, list[str]]:
    """Accept ONLY PASS_QUALIFYING with exact spec_digest, freeze_id and valid evidence_digest."""
    reasons: list[str] = []
    if not isinstance(verdict_doc, dict):
        return False, ['DOWNSTREAM_MALFORMED_VERDICT']
    if verdict_doc.get('schema') != VERDICT_SCHEMA:
        reasons.append('DOWNSTREAM_SCHEMA_MISMATCH')
    if verdict_doc.get('verdict') != 'PASS_QUALIFYING':
        reasons.append('DOWNSTREAM_NOT_PASS_QUALIFYING')
    if verdict_doc.get('exit_code') != 0:
        reasons.append('DOWNSTREAM_NONZERO_EXIT')
    if verdict_doc.get('n_findings') != 0 or verdict_doc.get('findings') != []:
        reasons.append('DOWNSTREAM_HAS_FINDINGS')
    if not REG.SHA256_RE.fullmatch(str(expected_spec_digest)) or verdict_doc.get('spec_digest') != expected_spec_digest:
        reasons.append('DOWNSTREAM_SPEC_DIGEST_MISMATCH')
    if not REG.SHA256_RE.fullmatch(str(expected_freeze_id)) or verdict_doc.get('freeze_id') != expected_freeze_id:
        reasons.append('DOWNSTREAM_FREEZE_ID_MISMATCH')
    ev = verdict_doc.get('evidence_digest')
    if not isinstance(ev, str) or not REG.SHA256_RE.fullmatch(ev):
        reasons.append('DOWNSTREAM_EVIDENCE_DIGEST_MISSING')
    elif expected_evidence_digest is not None and ev != expected_evidence_digest:
        reasons.append('DOWNSTREAM_EVIDENCE_DIGEST_MISMATCH')
    if expected_run_spec_digest is not None and verdict_doc.get('run_spec_digest') != expected_run_spec_digest:
        reasons.append('DOWNSTREAM_RUN_SPEC_DIGEST_MISMATCH')
    return (not reasons), reasons


def require_downstream_verdict(
    verdict_doc: Any,
    *,
    expected_spec_digest: str,
    expected_freeze_id: str,
    expected_evidence_digest: str | None = None,
    expected_run_spec_digest: str | None = None,
) -> dict[str, Any]:
    ok, reasons = accept_downstream_verdict(
        verdict_doc,
        expected_spec_digest=expected_spec_digest,
        expected_freeze_id=expected_freeze_id,
        expected_evidence_digest=expected_evidence_digest,
        expected_run_spec_digest=expected_run_spec_digest,
    )
    if not ok:
        raise CountedRefusal(reasons[0], 'downstream_verdict', f'rejected: {reasons}')
    return verdict_doc


# ---------------------------------------------------------------------------------------------------------------
# CLI.

def _parse_run_args(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f'--run expects NAME=DIR, got {item!r}')
        name, path = item.split('=', 1)
        if not name or name in out:
            raise ValueError(f'duplicate or empty run name {name!r}')
        out[name] = Path(path)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='A2 counted evaluation entry (requires --qualifying and frozen specs).')
    p.add_argument('--qualifying', action='store_true',
                   help='required for counted evaluation (must run under held runner --qualifying)')
    p.add_argument('--registration', required=True)
    p.add_argument('--registration-sha256', required=True)
    p.add_argument('--freeze', required=True)
    p.add_argument('--freeze-id', required=True)
    p.add_argument('--run-spec', required=True)
    p.add_argument('--run-spec-sha256', required=True)
    p.add_argument('--lawdep-cells', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    p.add_argument('--roster', default=None)
    p.add_argument('--a2-bridge-roster', default=None)
    p.add_argument('--custom-union', nargs=3, metavar=('UNION', 'SETSOURCE', 'LAWDEP'), default=None)
    p.add_argument('--receipts-dir', default=None)
    p.add_argument('--source-json', default=None)
    p.add_argument('--run', action='append', default=[], metavar='NAME=DIR')
    p.add_argument('--verdict-out', default=None)
    p.add_argument('--findings-out', default=None)
    p.add_argument('--require-runtime-identity', action='store_true')
    a = p.parse_args(argv)
    runs = _parse_run_args(a.run)
    doc = evaluate_counted(
        runs=runs,
        registration_path=a.registration,
        registration_sha256=a.registration_sha256,
        freeze_path=a.freeze,
        freeze_id=a.freeze_id,
        run_spec_path=a.run_spec,
        run_spec_sha256=a.run_spec_sha256,
        lawdep_cells_path=a.lawdep_cells,
        manifest_path=a.manifest,
        capabilities_path=a.capabilities,
        custom_union_paths=tuple(a.custom_union) if a.custom_union else None,
        roster_path=a.roster,
        a2_bridge_roster_path=a.a2_bridge_roster,
        receipts_dir=a.receipts_dir,
        qualifying=a.qualifying,
        source_json=a.source_json,
        check_runtime_identity=a.require_runtime_identity,
    )
    if a.findings_out:
        with open(a.findings_out, 'w', encoding='utf-8') as fh:
            for item in doc['findings']:
                fh.write(json.dumps(item, sort_keys=True) + '\n')
    if a.verdict_out:
        Path(a.verdict_out).write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    summary = dict(doc, findings=doc['findings'][:100])
    print(json.dumps(summary, sort_keys=True))
    return int(doc['exit_code'])


if __name__ == '__main__':
    sys.exit(main())
