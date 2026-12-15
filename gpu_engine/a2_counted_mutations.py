"""Production-path negatives of the A2 registration manifest, freeze/exec binding and counted entry.

Each case mutates a copy of a REAL sealed run directory (re-sealing through `observation_parity_gate.seal_run` so the
fault reaches the semantic / counted checker rather than failing at a stale seal), runs the real loader / evaluator /
counted entry, and requires the EXACT refusal code:

  1. none_member                — a None member in the registration manifest -> REGISTRATION_NONE_MEMBER
  2. missing_member             — a missing required member in the manifest -> REGISTRATION_MISSING_MEMBER
  3. wrong_roster_digest        — a wrong roster sha256 (manifest and file) -> REGISTRATION_ROSTER_DIGEST_MISMATCH / ROSTER_DIGEST_MISMATCH
  4. pool_shifted_by_one_seed   — actual constructor_seeds shifted by +1    -> POOL_SEED_MISMATCH
  5. old_roster                 — superseded 4,000-pair / p%25==3 roster    -> OLD_ROSTER_REFUSED
  6. extra_run                  — an extra run outside the frozen run spec  -> EXTRA_RUN
  7. missing_shard              — an expected shard omitted from submission -> MISSING_SHARD (FAIL, never NON_QUALIFYING)
  8. qualifying_claim_no_entry  — run.json claims qualifying=true without   -> QUALIFYING_CLAIM_WITHOUT_ENTRY
                                  invoking the counted entry
  9. guarded_literal_source     — literal source on a guarded tree          -> LITERAL_SOURCE_ON_GUARDED_TREE (naming literal_L3)
 10. wrong_exec_id              — row/unit/seal exec_id disagrees with      -> EXEC_ID_MISMATCH
                                  campaign freeze route matrix
 11. bridge_exception_bad_label — bridge exception without exact label      -> BRIDGE_EXCEPTION_LABEL_INVALID

Usage:
    python -m gpu_engine.a2_counted_mutations RUN --lawdep-cells F --manifest F --capabilities F
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile

from . import a2_counted as C
from . import a2_evaluate as E
from . import a2_registration as REG
from . import a2_schema as S

_COMMIT_A = 'a' * 40
_COMMIT_B = 'b' * 40
_COMMIT_C = 'c' * 40
_COMMIT_D = 'd' * 40
_SHA_1 = '1' * 64
_SHA_2 = '2' * 64
_SHA_3 = '3' * 64
_SHA_4 = '4' * 64
_SHA_5 = '5' * 64
_SHA_6 = '6' * 64
_SHA_7 = '7' * 64
_SHA_8 = '8' * 64
_SHA_9 = '9' * 64


def _reseal(run: Path, *, exec_id: str | None = None) -> None:
    from . import observation_parity_gate as G
    old_id = G.RUN_IDENTITY['exec_id']
    if exec_id is not None:
        G.RUN_IDENTITY['exec_id'] = exec_id
    try:
        seal = run / 'seal.json'
        if seal.exists():
            seal.unlink()
        G.seal_run(run)
    finally:
        G.RUN_IDENTITY['exec_id'] = old_id


def complete_test_manifest_doc() -> dict:
    """Fill every pending fail-closed slot in `default_template()` with valid synthetic digests for negative testing."""
    doc = REG.default_template()
    doc['applicability']['amendment_v2'].update({
        'rule_sha256': _SHA_1,
        'impl_sha256': _SHA_2,
        'tests_sha256': _SHA_3,
    })
    doc['expectations_and_witnesses']['legal_corrections'].update({
        'digests_sha256': _SHA_4,
        'commit': _COMMIT_A,
        'expect_files': {'gpu_engine/a2_expect/effect_probes/sample.a2_expect.json': _SHA_5},
        'scenario_files': {'gpu_engine/effect_probes/sample.json': _SHA_6},
    })
    doc['expectations_and_witnesses']['custom_witnesses'].update({
        'inventory_sha256': _SHA_7,
        'guard_census_sha256': _SHA_8,
        'expect_files': {'gpu_engine/a2_expect/custom/sample.a2_expect.json': _SHA_9},
        'scenario_files': {'gpu_engine/effect_probes/custom_sample.json': _SHA_1},
    })
    doc['expectations_and_witnesses']['guard_d_only_witnesses'].update({
        'inventory_sha256': _SHA_2,
        'cases': ['a2_witnesses/guard/sample/base'],
    })
    doc['controls']['historical_patch_allowlist_sha256'] = _SHA_3
    doc['equivalence_receipts']['real_wire']['receipt_sha256'] = _SHA_4
    doc['equivalence_receipts']['eager_xcheck']['receipt_sha256'] = _SHA_5
    doc['equivalence_receipts']['w_construction_equivalence']['receipt_sha256'] = _SHA_6
    doc['equivalence_receipts']['trainer_equivalence']['receipt_sha256'] = _SHA_7
    doc['equivalence_receipts']['l3_to_l4_identity'].update({
        'spec_sha256': _SHA_8,
        'specializations': {'taped': _SHA_9, 'untaped': _SHA_1},
    })
    return doc


def canonical_roster_bytes() -> bytes:
    """Exact bytes of registration/ACCEPTANCE-ROSTER.484d29c6.json (asserted to hash to 484d29c6...)."""
    want = REG.FROZEN_CONSTANTS['roster']
    doc = {
        'address_law': {
            'action_rng': "'gpu-fidelity-actions-v1:{p}'",
            'constructor_seeds': '[BAND_LO + 2p, BAND_LO + 2p + 1]',
            'engine_key': '[719, p]',
            'simulator_seed': '670000000 + p',
            'team_ids': '[2p, 2p+1]',
        },
        'addresses_sha256': want['addresses_sha256'],
        'bridge': {
            'addresses_sha256': want['parent_bridge_addresses_sha256'],
            'pairs': want['parent_bridge_pairs'],
            'rule': want['parent_bridge_rule'],
        },
        'constructor_range': list(want['constructor_range']),
        'first_game': want['first_game'],
        'games': want['games'],
        'layout': REG.unfreeze_value(want['layout']),
        'schema': REG.ROSTER_SCHEMA,
        'settings': REG.unfreeze_value(want['settings']),
    }
    blob = (json.dumps(doc, indent=1, sort_keys=True) + '\n').encode('utf-8')
    assert REG.sha256_bytes(blob) == want['sha256']
    return blob


def make_campaign_freeze_doc(reg_sha: str, *, include_bridge_exception: bool = True) -> dict:
    lin = REG.FROZEN_CONSTANTS['lineage_and_tables']
    base_tc = {'python': '3.13.18', 'jax': '0.12.0', 'node_version': lin['node_version'],
               'node_sha256': _SHA_1, 'backend': 'cpu'}
    base_rt = {
        'arch': 'x86-64',
        'dex_head': lin['dex_head'],
        'dex_compiled_tree_sha256': lin['dex_compiled_tree_sha256'],
        'dex_content_sha256': lin['dex_content_sha256'],
        'consumed_registration_sha256': lin['consumed_registration_sha256'],
    }
    declared_entry = {
        'route': 'declared',
        'stack_base': _COMMIT_A,
        'runner_overlay': _COMMIT_B,
        'archive_sha256': _SHA_2,
        'instrumentation': {'gpu_engine/observation_parity_gate.py': _SHA_3},
        'toolchain': dict(base_tc),
        'runtime': dict(base_rt),
    }
    if include_bridge_exception:
        declared_entry['bridge_exception'] = {
            'launch_tree_commit': _COMMIT_A,
            'launch_tree_sha256': _SHA_4,
            'patched_tree_commit': _COMMIT_C,
            'patched_tree_sha256': _SHA_5,
            'patch_sha256': _SHA_6,
            'ruling_sha256': lin['bridge_exception_ruling_sha256'],
            'label': REG.BRIDGE_EXCEPTION_LABEL,
            'independent_request_key': 'independentActiveRequests',
            'byte_identical_receipt_sha256': _SHA_7,
        }
    l3_entry = {
        'route': 'literal_L3',
        'stack_base': _COMMIT_D,
        'runner_overlay': _COMMIT_B,
        'archive_sha256': _SHA_8,
        'instrumentation': {'gpu_engine/effect_probe.cjs': _SHA_9},
        'toolchain': dict(base_tc),
        'runtime': dict(base_rt),
    }
    return {
        'schema': REG.CAMPAIGN_FREEZE_SCHEMA,
        'registration_sha256': reg_sha,
        'routes': {'declared': declared_entry, 'literal_L3': l3_entry},
    }


def _rewrite_run_for_counted(run: Path, exec_id: str, *, route: str = 'declared', seed_shift: int = 0) -> list[str]:
    """Re-tag a copy of a real sealed run with `exec_id`, populate actual `constructor_seeds` (optionally shifted),
    comparison_digest, complete consumed_check & completeness, and re-seal via `seal_run`."""
    units = S.read((run / 'units.jsonl').read_text(encoding='utf-8').splitlines(), 'unit')
    unit_names = []
    for u in units:
        u['exec_id'] = exec_id
        u['route'] = route
        m = REG.PAIR_UNIT_RE.fullmatch(u['unit'])
        if m:
            pid = int(m.group(1))
            addr = REG.pair_address(pid)
            u['address'] = addr
            u['constructor_seeds'] = [s + seed_shift for s in addr['constructor_seeds']]
            if u.get('comparison_digest') is None:
                u['comparison_digest'] = _SHA_9
        unit_names.append(u['unit'])
    with (run / 'units.jsonl').open('w', encoding='utf-8') as fh:
        for u in units:
            S.write(fh, 'unit', u)

    rows = S.read((run / 'rows.jsonl').read_text(encoding='utf-8').splitlines(), 'row')
    for r in rows:
        r['exec_id'] = exec_id
        r['route'] = route
    with (run / 'rows.jsonl').open('w', encoding='utf-8') as fh:
        for r in rows:
            S.write(fh, 'row', r)

    run_doc = S.loads((run / 'run.json').read_text(encoding='utf-8'))
    run_doc['exec_id'] = exec_id
    run_doc['route'] = route
    run_doc['qualifying'] = True
    run_doc['refusal'] = None
    run_doc['completeness'] = {'complete': True, 'done': len(units), 'expected': len(units), 'reasons': []}
    run_doc['consumed_check'] = {
        'complete': True,
        'development_only': False,
        'reasons': [],
        'registration_sha256': REG.FROZEN_CONSTANTS['lineage_and_tables']['consumed_registration_sha256'],
    }
    (run / 'run.json').write_text(json.dumps(run_doc, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    _reseal(run, exec_id=exec_id)
    return unit_names


def _write_json(path: Path, obj: dict) -> str:
    blob = (json.dumps(obj, indent=1, sort_keys=True) + '\n').encode('utf-8')
    path.write_bytes(blob)
    return REG.sha256_bytes(blob)


def run_mutations(base_run: str | Path, *, lawdep_cells: str | Path, manifest: str | Path,
                  capabilities: str | Path) -> dict:
    """Run all required negative cases by mutating copies of the REAL sealed run directory."""
    base_run = Path(base_run)
    env = {'V2_SOURCE_COMMIT': _COMMIT_A, 'V2_ARCHIVE_SHA256': _SHA_2}
    results = {}

    def _setup_bundle(tmp: Path, *, seed_shift: int = 0, run_exec_override: str | None = None,
                      manifest_mutator=None, freeze_mutator=None, extra_shard_in_spec: bool = False):
        reg_doc = complete_test_manifest_doc()
        if manifest_mutator:
            manifest_mutator(reg_doc)
        reg_p = tmp / 'registration.json'
        reg_sha = _write_json(reg_p, reg_doc)

        freeze_doc = make_campaign_freeze_doc(reg_sha)
        if freeze_mutator:
            freeze_mutator(freeze_doc)
        freeze_p = tmp / 'freeze.json'
        freeze_id = _write_json(freeze_p, freeze_doc)

        declared_exec = REG.compute_exec_id(freeze_doc['routes']['declared'])
        run_copy = tmp / 'shard_0'
        shutil.copytree(base_run, run_copy)
        unit_names = _rewrite_run_for_counted(run_copy, run_exec_override or declared_exec, seed_shift=seed_shift)

        spec_runs = {
            'shard_0': {
                'kind': 'a2_bridge',
                'route': 'declared',
                'shard_id': 0,
                'expected_exec_id': declared_exec,
                'expected_units': unit_names,
            },
        }
        if extra_shard_in_spec:
            spec_runs['shard_1'] = {
                'kind': 'a2_bridge',
                'route': 'declared',
                'shard_id': 1,
                'expected_exec_id': declared_exec,
                'expected_units': ['pair:4003'],
            }
        spec_doc = {
            'schema': REG.RUN_SPEC_SCHEMA,
            'registration_sha256': reg_sha,
            'freeze_id': freeze_id,
            'runs': spec_runs,
        }
        spec_p = tmp / 'run_spec.json'
        spec_sha = _write_json(spec_p, spec_doc)

        roster_p = tmp / 'ACCEPTANCE-ROSTER.json'
        roster_p.write_bytes(canonical_roster_bytes())
        return dict(
            run_copy=run_copy, reg_p=reg_p, reg_sha=reg_sha,
            freeze_p=freeze_p, freeze_id=freeze_id,
            spec_p=spec_p, spec_sha=spec_sha, roster_p=roster_p,
        )

    def _call_counted(b, runs_map, *, roster_p=None, a2_bridge_roster_p=None, qualifying=True):
        return C.evaluate_counted(
            runs=runs_map,
            registration_path=b['reg_p'],
            registration_sha256=b['reg_sha'],
            freeze_path=b['freeze_p'],
            freeze_id=b['freeze_id'],
            run_spec_path=b['spec_p'],
            run_spec_sha256=b['spec_sha'],
            lawdep_cells_path=lawdep_cells,
            manifest_path=manifest,
            capabilities_path=capabilities,
            roster_path=roster_p if roster_p is not None else b['roster_p'],
            a2_bridge_roster_path=a2_bridge_roster_p,
            qualifying=qualifying,
            env=env,
            require_full_bridge_population=False,
            check_floors=False,
            check_manifest_file_digests=False,
        )

    def _record(name, verdict, codes, want):
        hit = verdict == 'FAIL' and bool(set(want) & set(codes))
        results[name] = {'verdict': verdict, 'codes': sorted(set(codes)), 'expected': sorted(want), 'passed': hit}

    # 1. None member in registration manifest.
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(Path(td), manifest_mutator=lambda d: d['applicability']['amendment_v2'].__setitem__('impl_sha256', None))
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('none_member', doc['verdict'], [x['code'] for x in doc['findings']], {'REGISTRATION_NONE_MEMBER'})

    # 2. Missing member in registration manifest.
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(Path(td), manifest_mutator=lambda d: d.pop('slice'))
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('missing_member', doc['verdict'], [x['code'] for x in doc['findings']], {'REGISTRATION_MISSING_MEMBER'})

    # 3a. Wrong roster digest in manifest.
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(Path(td), manifest_mutator=lambda d: d['roster'].__setitem__('sha256', '0' * 64))
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('wrong_roster_digest_manifest', doc['verdict'], [x['code'] for x in doc['findings']],
                {'REGISTRATION_ROSTER_DIGEST_MISMATCH'})

    # 3b. Wrong roster digest on disk (mutated roster file).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        b = _setup_bundle(tmp)
        bad_roster = tmp / 'bad_roster.json'
        bad_roster.write_bytes(b['roster_p'].read_bytes() + b' ')
        doc = _call_counted(b, {'shard_0': b['run_copy']}, roster_p=bad_roster)
        _record('wrong_roster_digest_file', doc['verdict'], [x['code'] for x in doc['findings']],
                {'ROSTER_DIGEST_MISMATCH'})

    # 4. Pool shifted by one seed (actual constructor_seeds checked against registered addresses).
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(Path(td), seed_shift=1)
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('pool_shifted_by_one_seed', doc['verdict'], [x['code'] for x in doc['findings']],
                {'POOL_SEED_MISMATCH'})

    # 5. Old roster (superseded 4,000-pair / p % 10 == 3 A2 bridge roster).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        b = _setup_bundle(tmp)
        old_br = tmp / 'old_a2_bridge_roster.json'
        _write_json(old_br, {
            'schema': REG.A2_BRIDGE_ROSTER_SCHEMA,
            'parent_roster_sha256': REG.FROZEN_CONSTANTS['roster']['sha256'],
            'pairs': 4000,
            'rule': 'p % 10 == 3',
            'addresses_sha256': REG.FROZEN_CONSTANTS['roster']['parent_bridge_addresses_sha256'],
        })
        doc = _call_counted(b, {'shard_0': b['run_copy']}, a2_bridge_roster_p=old_br)
        _record('old_roster', doc['verdict'], [x['code'] for x in doc['findings']], {'OLD_ROSTER_REFUSED'})

    # 6. Extra run submitted outside frozen RunSpec.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        b = _setup_bundle(tmp)
        extra_dir = tmp / 'shard_extra'
        shutil.copytree(b['run_copy'], extra_dir)
        doc = _call_counted(b, {'shard_0': b['run_copy'], 'shard_extra': extra_dir})
        _record('extra_run', doc['verdict'], [x['code'] for x in doc['findings']], {'EXTRA_RUN'})

    # 7. Missing shard (must be FAIL, never NON_QUALIFYING).
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(Path(td), extra_shard_in_spec=True)
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('missing_shard', doc['verdict'], [x['code'] for x in doc['findings']], {'MISSING_SHARD'})

    # 8. Qualifying flag claimed in run.json without the counted entry (through a2_evaluate.evaluate).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        run_copy = tmp / 'run'
        shutil.copytree(base_run, run_copy)
        rd = S.loads((run_copy / 'run.json').read_text(encoding='utf-8'))
        rd['qualifying'] = True
        (run_copy / 'run.json').write_text(json.dumps(rd, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        _reseal(run_copy)
        verdict, findings, _ = E.evaluate(
            run_copy, lawdep_cells=lawdep_cells, manifest=manifest,
            capabilities=capabilities, development_subset='slice-dev',
        )
        _record('qualifying_claim_without_entry', verdict, [x['code'] for x in findings],
                {'QUALIFYING_CLAIM_WITHOUT_ENTRY'})

    # 9. Guarded tree refuses literal source, naming literal_L3 route.
    try:
        C.guard_literal_source('literal', route='literal_L3', guarded=True)
        _record('guarded_literal_source', 'PASS', [], {'LITERAL_SOURCE_ON_GUARDED_TREE'})
    except C.CountedRefusal as exc:
        codes = [exc.code] if 'literal_L3' in exc.detail else []
        _record('guarded_literal_source', 'FAIL', codes, {'LITERAL_SOURCE_ON_GUARDED_TREE'})

    # 10. Wrong exec_id on sealed records vs campaign freeze matrix.
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(Path(td), run_exec_override='f' * 64)
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('wrong_exec_id', doc['verdict'], [x['code'] for x in doc['findings']], {'EXEC_ID_MISMATCH'})

    # 11. Bridge exception with wrong label (claiming identical launch tree instead of evidence-only instrumentation).
    with tempfile.TemporaryDirectory() as td:
        b = _setup_bundle(
            Path(td),
            freeze_mutator=lambda d: d['routes']['declared']['bridge_exception'].__setitem__('label', 'identical launch tree'),
        )
        doc = _call_counted(b, {'shard_0': b['run_copy']})
        _record('bridge_exception_bad_label', doc['verdict'], [x['code'] for x in doc['findings']],
                {'BRIDGE_EXCEPTION_LABEL_INVALID'})

    all_passed = all(v['passed'] for v in results.values())
    return {'all_passed': all_passed, 'cases': results}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Run production-path negatives for A2 registration & counted entry.')
    p.add_argument('run', help='path to a real sealed run directory')
    p.add_argument('--lawdep-cells', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--capabilities', required=True)
    a = p.parse_args(argv)
    out = run_mutations(a.run, lawdep_cells=a.lawdep_cells, manifest=a.manifest, capabilities=a.capabilities)
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out['all_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
