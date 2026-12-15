"""Unit and production-path mutation tests for A2 registration manifest, freeze/exec binding, and counted entry.

Covers:
  - One immutable registration manifest rooted in an externally pinned full sha256 (acyclic two-stage binding);
  - Fail-closed pending slots (applicability amendment v2, legal corrections, equivalence receipts);
  - Canonical address law & roster digests (40,000-pair roster 484d29c6..., Branch B 1,600-pair 78f23f40..., slice 40);
  - Custom-witness PW exclusion union (15526e6c...) coordinate-set equality recomputed from both inputs;
  - freeze_id / exec_id route matrix and the bridge exception (both trees + patch digest + 'evidence-only instrumentation');
  - Guarded-tree literal-source refusal naming the literal_L3 route;
  - Verdict contract: PASS_QUALIFYING (counted only), NON_QUALIFYING (registered dev subset only), FAIL (any fault);
  - Downstream verdict acceptance (PASS_QUALIFYING + spec_digest + freeze_id + evidence_digest only);
  - All 7 required production-path negatives on clean sealed runs (each flipping PASS -> FAIL with exact code):
      1. None or missing member
      2. Wrong roster digest
      3. Pool shifted by one seed (actual constructor_seeds vs registered address)
      4. Old roster
      5. Extra run
      6. Missing shard
      7. Qualifying flag claimed in run.json without the counted entry
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from gpu_engine import a2_counted as C
from gpu_engine import a2_counted_mutations as CM
from gpu_engine import a2_evaluate as E
from gpu_engine import a2_manifest as M
from gpu_engine import a2_registration as REG
from gpu_engine import a2_schema as S
from gpu_engine import observation_parity_gate as G

REPO_ROOT = Path(__file__).resolve().parents[1]
LAWDEP_PATH = REPO_ROOT / 'gpu_engine' / 'a2_registration' / 'A2-P-LAWDEP-CELLS.7a830c8f.json'
CAPS_PATH = REPO_ROOT / 'gpu_engine' / 'a2_registration' / 'A2-READER-CAPABILITIES.v2.json'


def _write_json(path: Path, obj: dict) -> str:
    blob = (json.dumps(obj, indent=1, sort_keys=True) + '\n').encode('utf-8')
    path.write_bytes(blob)
    return REG.sha256_bytes(blob)


def _zero_view(tokens: int) -> dict[str, np.ndarray]:
    return {
        'numeric_features': np.zeros((tokens, 132), dtype=np.float32),
        'categorical_ids': np.zeros((tokens, 41), dtype=np.int32),
        'token_type_ids': np.zeros((tokens,), dtype=np.int32),
        'attention_mask': np.zeros((tokens,), dtype=np.bool_),
        'legal_action_mask': np.zeros((9,), dtype=np.bool_),
        'switch_targets': np.zeros((5,), dtype=np.int32),
    }


def _minimal_manifest_file(path: Path) -> Path:
    writers = {
        f'{role}|{kind}|{col}': {'D': False, 'W': False, 'P': False}
        for role in M.TOKENS
        for kind, width in M.KINDS.items()
        for col in range(width)
    }
    for key in ('own|numeric|63', 'own|numeric|79', 'opponent|numeric|63', 'opponent|numeric|79', 'opponent|numeric|120'):
        writers[key] = {'D': True, 'W': True, 'P': True}
    cells = [
        {'role': 'own', 'kind': 'numeric', 'column': 63, 'names': ['OPP_MOVE_PP_OFFSET']},
        {'role': 'own', 'kind': 'numeric', 'column': 79, 'names': ['OPP_MOVE_PP_VALID_OFFSET']},
        {'role': 'opponent', 'kind': 'numeric', 'column': 63, 'names': ['OPP_MOVE_PP_OFFSET']},
        {'role': 'opponent', 'kind': 'numeric', 'column': 79, 'names': ['OPP_MOVE_PP_VALID_OFFSET']},
        {'role': 'opponent', 'kind': 'numeric', 'column': 120, 'names': ['ITEM_HELD']},
    ]
    doc = {
        'schema': M.SCHEMA,
        'december_recipe': 'sm_law3',
        'recipes': {'sm_law3': {'registered_writers': writers, 'cells': cells}},
    }
    _write_json(path, doc)
    return path


def _build_clean_sealed_run(
    run_dir: Path,
    *,
    pair: int = 3,
    exec_id: str = 'development',
    route: str = 'declared',
    qualifying_flag: bool = False,
    seed_shift: int = 0,
    seeds_none: bool = False,
    comparison_digest: str | None = '9' * 64,
    dw_diff: bool = False,
) -> None:
    """Build a 100%-valid sealed run directory using real a2_schema records, real view deltas, and seal_run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = run_dir / 'd_shards'
    shards_dir.mkdir()
    unit_name = f'pair:{pair}'
    shard_name = f'pair_{pair}.npz'

    d_view = _zero_view(29)
    w_view = _zero_view(29)
    p_view = _zero_view(23)
    if dw_diff:
        w_view['categorical_ids'][1, 0] = 1
    d_sha = S.view_digest(d_view, 29)
    w_sha = S.view_digest(w_view, 29)
    p_sha = S.view_digest(p_view, 23)

    arrays = {}
    for seat in (0, 1):
        for k, v in d_view.items():
            arrays[f'0/{seat}/d/{k}'] = v
        for k, v in S.encode_delta(d_view, w_view, 29).items():
            arrays[f'0/{seat}/w/{k}'] = v
        if route in ('declared', 'custom_P'):
            for k, v in S.encode_delta(d_view, p_view, 23).items():
                arrays[f'0/{seat}/p/{k}'] = v
    shard_path = shards_dir / shard_name
    np.savez_compressed(shard_path, **arrays)
    shard_sha = REG.sha256_file(shard_path)

    req_obj = {'forceSwitch': [True]}
    req_sha = REG.sha256_bytes(REG.canonical_bytes(req_obj))
    boundaries = [
        {
            'schema': 'pokezero.a2.boundary.v1',
            'source': 'bridge',
            'case': unit_name,
            'step': 0,
            'requests': [req_obj, req_obj],
            'owner_lines': [[], []],
            'physical_species': [[], []],
            'dev_rows': [True, True],
            'dev_kind': [0, 0],
            'dev_legal': [[], []],
            'battle': {'ended': False, 'turn': 10, 'sides': [{'pokemon': []}, {'pokemon': []}], 'log': []},
            'facts': {},
            'divergence': None,
        },
        {
            'schema': 'pokezero.a2.boundary.v1',
            'source': 'bridge',
            'case': unit_name,
            'step': 1,
            'requests': [None, None],
            'owner_lines': [[], []],
            'physical_species': [[], []],
            'dev_rows': [False, False],
            'dev_kind': [0, 0],
            'dev_legal': [[], []],
            'battle': {'ended': True, 'turn': 11, 'sides': [{'pokemon': []}, {'pokemon': []}], 'log': []},
            'facts': {},
            'divergence': None,
        },
    ]
    with (run_dir / 'boundaries.jsonl').open('w', encoding='utf-8') as fh:
        for b in boundaries:
            fh.write(S.dumps(b))

    (run_dir / 'anchors.jsonl').write_text('', encoding='utf-8')

    frames = {
        'requested': True, 'policy_valid': True, 'actor_finite': True, 'trainable': True,
        'errors': 0, 'request_refused': False, 'action': 0, 'engine_action': 0,
        'advanced': True, 'turn': 10, 'semantic_mask': True, 'hidden_mask_any': False, 'rows_emitted': 1,
    }
    sim_pr = {'requested': True, 'wait': False, 'force_switch': True, 'kind': 'force_switch',
              'legal': ['switch:1'], 'request_sha256': req_sha}
    sim_nt = {'requested': False, 'wait': False, 'force_switch': False, 'kind': 'none',
              'legal': [], 'request_sha256': None}
    no_reader = {'present': False, 'sha256': None, 'refusal': None, 'ingest': None}

    rows = []
    for seat in (0, 1):
        rows.append({
            'schema': 'pokezero.a2.row.v2',
            'exec_id': exec_id,
            'route': route,
            'unit': unit_name,
            'step': 0,
            'seat': seat,
            'boundary_kind': 'PR',
            'class': 'COMPARED',
            'sim': sim_pr,
            'frames': frames,
            'book': {'status': 'NOT_ENDED', 'bad': False, 'refused_boundaries': 0},
            'prepass': None,
            'submitted_action': 'move 1',
            'stage1_diffs': [],
            'readers': {
                'D': {'present': True, 'sha256': d_sha, 'refusal': None, 'ingest': None},
                'W': {'present': route != 'guard_d_only', 'sha256': w_sha if route != 'guard_d_only' else None,
                      'refusal': None, 'ingest': None},
                'P': {'present': route in ('declared', 'custom_P'),
                      'sha256': p_sha if route in ('declared', 'custom_P') else None,
                      'refusal': None, 'ingest': None},
            },
            'dw': {'n_diffs': 0, 'excluded': 0, 'diffs': []} if route in ('declared', 'literal_L3') else None,
            'pw': {'n_diffs': 0, 'excluded': 0, 'diffs': []} if route in ('declared', 'custom_P') else None,
        })
    for seat in (0, 1):
        rows.append({
            'schema': 'pokezero.a2.row.v2',
            'exec_id': exec_id,
            'route': route,
            'unit': unit_name,
            'step': 1,
            'seat': seat,
            'boundary_kind': 'NT',
            'class': 'TERMINAL',
            'sim': sim_nt,
            'frames': None,
            'book': {'status': '0', 'bad': False, 'refused_boundaries': 0},
            'prepass': None,
            'submitted_action': None,
            'stage1_diffs': [],
            'readers': {'D': no_reader, 'W': no_reader, 'P': no_reader},
            'dw': None,
            'pw': None,
        })
    with (run_dir / 'rows.jsonl').open('w', encoding='utf-8') as fh:
        for r in rows:
            S.write(fh, 'row', r)

    addr = REG.pair_address(pair)
    seeds = None if seeds_none else [s + seed_shift for s in addr['constructor_seeds']]
    unit = {
        'schema': 'pokezero.a2.unit.v2',
        'exec_id': exec_id,
        'route': route,
        'unit': unit_name,
        'unit_kind': 'a2_bridge',
        'status': 'MATCHED_WIN',
        'request_steps': 1,
        'mismatch_step': None,
        'mismatch_phase': None,
        'address': addr,
        'constructor_seeds': seeds,
        'comparison_digest': comparison_digest,
        'harness_error': None,
        'shard': shard_name,
        'shard_sha256': shard_sha,
        'rows': len(rows),
        'boundaries': len(boundaries),
    }
    with (run_dir / 'units.jsonl').open('w', encoding='utf-8') as fh:
        S.write(fh, 'unit', unit)

    run_doc = {
        'schema': 'pokezero.a2.run.v1',
        'exec_id': exec_id,
        'route': route,
        'qualifying': qualifying_flag,
        'refusal': None,
        'completeness': {'complete': True, 'done': 1, 'expected': 1, 'reasons': []},
        'consumed_check': {
            'complete': True,
            'development_only': False,
            'reasons': [],
            'registration_sha256': REG.FROZEN_CONSTANTS['lineage_and_tables']['consumed_registration_sha256'],
        },
    }
    _write_json(run_dir / 'run.json', run_doc)

    old_exec = G.RUN_IDENTITY['exec_id']
    G.RUN_IDENTITY['exec_id'] = exec_id
    try:
        G.seal_run(run_dir)
    finally:
        G.RUN_IDENTITY['exec_id'] = old_exec


class RegistrationManifestTests(unittest.TestCase):
    def test_module_and_data_dir_coexist(self):
        self.assertTrue(Path(REG.__file__).name == 'a2_registration.py')
        self.assertTrue(LAWDEP_PATH.is_file())
        self.assertTrue(CAPS_PATH.is_file())

    def test_default_template_fails_closed_on_pending_slots(self):
        tmpl = REG.default_template()
        fl = REG.manifest_field_list()
        self.assertIn('applicability.amendment_v2.impl_sha256', fl['fail_closed_slots'])
        self.assertIn('expectations_and_witnesses.legal_corrections.digests_sha256', fl['fail_closed_slots'])
        self.assertIn('equivalence_receipts.real_wire.receipt_sha256', fl['fail_closed_slots'])
        with self.assertRaises(REG.RegistrationError) as ctx:
            REG.validate_registration(tmpl)
        self.assertEqual(ctx.exception.code, 'REGISTRATION_NONE_MEMBER')

    def test_load_registration_requires_external_root_digest_and_is_deeply_immutable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'reg.json'
            sha = _write_json(p, CM.complete_test_manifest_doc())
            with self.assertRaises(REG.RegistrationError) as ctx:
                REG.load_registration(p, None)
            self.assertEqual(ctx.exception.code, 'REGISTRATION_ROOT_DIGEST_MISSING')
            with self.assertRaises(REG.RegistrationError) as ctx:
                REG.load_registration(p, '0' * 64)
            self.assertEqual(ctx.exception.code, 'REGISTRATION_ROOT_DIGEST_MISMATCH')
            manifest = REG.load_registration(p, sha)
            self.assertEqual(manifest.sha256, sha)
            with self.assertRaises(TypeError):
                manifest.roster['games'] = 10  # type: ignore[index]
            with self.assertRaises(AttributeError):
                manifest.sha256 = '0' * 64  # type: ignore[misc]

    def test_acyclic_binding_no_self_referential_spec_hash(self):
        reg_src = (REPO_ROOT / 'gpu_engine' / 'a2_registration.py').read_text(encoding='utf-8')
        cnt_src = (REPO_ROOT / 'gpu_engine' / 'a2_counted.py').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'reg.json'
            sha = _write_json(p, CM.complete_test_manifest_doc())
            fp = Path(td) / 'freeze.json'
            fid = _write_json(fp, CM.make_campaign_freeze_doc(sha))
            self.assertNotIn(sha, reg_src)
            self.assertNotIn(fid, reg_src)
            self.assertNotIn(sha, cnt_src)
            self.assertNotIn(fid, cnt_src)
            # Stage 2 CampaignFreeze with mismatched Stage 1 registration_sha256 fails closed.
            manifest = REG.load_registration(p, sha)
            bad_freeze = CM.make_campaign_freeze_doc('f' * 64)
            bfp = Path(td) / 'bad_freeze.json'
            bfid = _write_json(bfp, bad_freeze)
            with self.assertRaises(REG.RegistrationError) as ctx:
                REG.load_campaign_freeze(bfp, bfid, manifest=manifest)
            self.assertEqual(ctx.exception.code, 'FREEZE_SPEC_MISMATCH')

    def test_address_law_and_canonical_roster_digests(self):
        self.assertEqual(len(REG.a2_bridge_pairs()), 1600)
        self.assertEqual(sum(len(REG.a2_bridge_shard_pairs(s)) for s in range(10)), 1600)
        self.assertEqual(REG.addresses_sha256(REG.a2_bridge_pairs()),
                         REG.FROZEN_CONSTANTS['a2_choice']['addresses_sha256'])
        self.assertEqual(len(REG.slice_pairs()), 40)
        self.assertEqual(REG.addresses_sha256(REG.slice_pairs()),
                         REG.FROZEN_CONSTANTS['slice']['addresses_sha256'])
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / 'ACCEPTANCE-ROSTER.484d29c6.json'
            rp.write_bytes(CM.canonical_roster_bytes())
            doc = REG.verify_roster_file(rp)
            self.assertEqual(doc['games'], 40000)

    def test_custom_exclusion_union_set_equality_recomputed_from_inputs(self):
        lawdep_cells = REG.load_lawdep_cells(LAWDEP_PATH)
        self.assertEqual(len(lawdep_cells), 51)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ss_cells = sorted(lawdep_cells | set(REG.CUSTOM_ONLY_EXCLUSION_CELLS))
            self.assertEqual(len(ss_cells), 56)
            ss_p = tmp / 'setsource.json'
            _write_json(ss_p, {
                'schema': REG.P_SETSOURCE_SCHEMA,
                'cells': [{'role': r, 'kind': k, 'columns': [c, c]} for r, k, c in ss_cells],
            })
            union_p = tmp / 'union.json'
            _write_json(union_p, {
                'schema': REG.P_CUSTOM_UNION_SCHEMA,
                'count': 56,
                'intersection': 51,
                'cells': [{'role': r, 'kind': k, 'column': c} for r, k, c in ss_cells],
                'custom_only': [{'role': r, 'kind': k, 'column': c} for r, k, c in REG.CUSTOM_ONLY_EXCLUSION_CELLS],
            })
            got = REG.verify_custom_exclusion_union(union_p, ss_p, LAWDEP_PATH, verify_digests=False)
            self.assertEqual(got, frozenset(ss_cells))

            # Mutate ONE coordinate in union while keeping count == 56: must FAIL set equality!
            mut_cells = list(ss_cells)
            mut_cells[0] = ('field', 'numeric', 99)
            bad_union = tmp / 'bad_union.json'
            _write_json(bad_union, {
                'schema': REG.P_CUSTOM_UNION_SCHEMA,
                'count': 56,
                'intersection': 51,
                'cells': [{'role': r, 'kind': k, 'column': c} for r, k, c in mut_cells],
                'custom_only': [{'role': r, 'kind': k, 'column': c} for r, k, c in REG.CUSTOM_ONLY_EXCLUSION_CELLS],
            })
            with self.assertRaises(REG.RegistrationError) as ctx:
                REG.verify_custom_exclusion_union(bad_union, ss_p, LAWDEP_PATH, verify_digests=False)
            self.assertEqual(ctx.exception.code, 'EXCLUSION_UNION_MISMATCH')

    def test_freeze_id_exec_id_and_bridge_exception(self):
        reg_doc = CM.complete_test_manifest_doc()
        reg = REG.validate_registration(reg_doc)
        fdoc = CM.make_campaign_freeze_doc(reg.sha256, include_bridge_exception=True)
        frz = REG.validate_campaign_freeze(fdoc, manifest=reg)
        self.assertNotEqual(frz.exec_id_for('declared'), frz.exec_id_for('literal_L3'))

        # Changing the patch digest changes exec_id.
        fdoc2 = copy.deepcopy(fdoc)
        fdoc2['routes']['declared']['bridge_exception']['patch_sha256'] = 'f' * 64
        frz2 = REG.validate_campaign_freeze(fdoc2, manifest=reg)
        self.assertNotEqual(frz.exec_id_for('declared'), frz2.exec_id_for('declared'))

        # Wrong label refused.
        bad_label = copy.deepcopy(fdoc)
        bad_label['routes']['declared']['bridge_exception']['label'] = 'identical launch tree'
        with self.assertRaises(REG.RegistrationError) as ctx:
            REG.validate_campaign_freeze(bad_label, manifest=reg)
        self.assertEqual(ctx.exception.code, 'BRIDGE_EXCEPTION_LABEL_INVALID')

        # Forbidden key 'boundaryRequests' refused.
        bad_key = copy.deepcopy(fdoc)
        bad_key['routes']['declared']['bridge_exception']['independent_request_key'] = 'boundaryRequests'
        with self.assertRaises(REG.RegistrationError) as ctx:
            REG.validate_campaign_freeze(bad_key, manifest=reg)
        self.assertEqual(ctx.exception.code, 'BRIDGE_EXCEPTION_FORBIDDEN_KEY')

        # Identical launch and patched trees refused.
        same_trees = copy.deepcopy(fdoc)
        same_trees['routes']['declared']['bridge_exception']['patched_tree_sha256'] = (
            same_trees['routes']['declared']['bridge_exception']['launch_tree_sha256']
        )
        with self.assertRaises(REG.RegistrationError) as ctx:
            REG.validate_campaign_freeze(same_trees, manifest=reg)
        self.assertEqual(ctx.exception.code, 'BRIDGE_EXCEPTION_IDENTICAL_TREES')

    def test_guarded_tree_refuses_literal_source_naming_l3_route(self):
        self.assertTrue(C.is_guarded_tree(REPO_ROOT))
        with self.assertRaises(C.CountedRefusal) as ctx:
            C.guard_literal_source('literal', route='literal_L3', root=REPO_ROOT)
        self.assertEqual(ctx.exception.code, 'LITERAL_SOURCE_ON_GUARDED_TREE')
        self.assertIn('literal_L3', ctx.exception.detail)
        self.assertIn(REG.L3_RECEIPT_WORDING, ctx.exception.detail)
        # Unguarded tree does not raise here.
        C.guard_literal_source('literal', route='literal_L3', guarded=False)


class CountedEntryAndNegativesTests(unittest.TestCase):
    def _make_clean_campaign(self, tmp: Path, *, seed_shift: int = 0, seeds_none: bool = False,
                             extra_spec_shard: bool = False, run_exec_override: str | None = None,
                             manifest_mutator=None, dw_diff: bool = False):
        tmp.mkdir(parents=True, exist_ok=True)
        reg_doc = CM.complete_test_manifest_doc()
        if manifest_mutator:
            manifest_mutator(reg_doc)
        reg_p = tmp / 'registration.json'
        reg_sha = _write_json(reg_p, reg_doc)

        freeze_doc = CM.make_campaign_freeze_doc(reg_sha)
        freeze_p = tmp / 'freeze.json'
        freeze_id = _write_json(freeze_p, freeze_doc)

        exec_id = REG.compute_exec_id(freeze_doc['routes']['declared'])
        run_dir = tmp / 'shard_0'
        _build_clean_sealed_run(
            run_dir, pair=3, exec_id=run_exec_override or exec_id, route='declared',
            qualifying_flag=True, seed_shift=seed_shift, seeds_none=seeds_none, dw_diff=dw_diff,
        )

        spec_runs = {
            'shard_0': {
                'kind': 'a2_bridge',
                'route': 'declared',
                'shard_id': 0,
                'expected_exec_id': exec_id,
                'expected_units': ['pair:3'],
            },
        }
        if extra_spec_shard:
            spec_runs['shard_1'] = {
                'kind': 'a2_bridge',
                'route': 'declared',
                'shard_id': 1,
                'expected_exec_id': exec_id,
                'expected_units': ['pair:4003'],
            }
        spec_p = tmp / 'run_spec.json'
        spec_sha = _write_json(spec_p, {
            'schema': REG.RUN_SPEC_SCHEMA,
            'registration_sha256': reg_sha,
            'freeze_id': freeze_id,
            'runs': spec_runs,
        })
        roster_p = tmp / 'ACCEPTANCE-ROSTER.484d29c6.json'
        roster_p.write_bytes(CM.canonical_roster_bytes())
        manifest_p = _minimal_manifest_file(tmp / 'readout_manifest.json')
        source_p = tmp / 'source.json'
        _write_json(source_p, {'commit': CM._COMMIT_A, 'archive_sha256': CM._SHA_2})
        env = {'V2_SOURCE_COMMIT': CM._COMMIT_A, 'V2_ARCHIVE_SHA256': CM._SHA_2}
        return dict(
            reg_p=reg_p, reg_sha=reg_sha, freeze_p=freeze_p, freeze_id=freeze_id,
            spec_p=spec_p, spec_sha=spec_sha, roster_p=roster_p, manifest_p=manifest_p,
            run_dir=run_dir, source_p=source_p, env=env, exec_id=exec_id,
        )

    def _eval(self, b, runs_map=None, **overrides):
        kw = dict(
            runs={'shard_0': b['run_dir']} if runs_map is None else runs_map,
            registration_path=b['reg_p'],
            registration_sha256=b['reg_sha'],
            freeze_path=b['freeze_p'],
            freeze_id=b['freeze_id'],
            run_spec_path=b['spec_p'],
            run_spec_sha256=b['spec_sha'],
            lawdep_cells_path=LAWDEP_PATH,
            manifest_path=b['manifest_p'],
            capabilities_path=CAPS_PATH,
            roster_path=b['roster_p'],
            qualifying=True,
            env=b['env'],
            source_json=b['source_p'],
            require_full_bridge_population=False,
            check_floors=False,
            check_manifest_file_digests=False,
        )
        kw.update(overrides)
        return C.evaluate_counted(**kw)

    def test_clean_pass_qualifying_and_downstream_contract(self):
        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td))
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'PASS_QUALIFYING', doc['findings'])
            self.assertEqual(doc['exit_code'], 0)
            self.assertEqual(doc['n_findings'], 0)

            ok, reasons = C.accept_downstream_verdict(
                doc,
                expected_spec_digest=b['reg_sha'],
                expected_freeze_id=b['freeze_id'],
                expected_evidence_digest=doc['evidence_digest'],
                expected_run_spec_digest=b['spec_sha'],
            )
            self.assertTrue(ok, reasons)

            # Downstream refuses NON_QUALIFYING, wrong spec_digest, wrong freeze_id, missing evidence_digest.
            for label, mut, want_code in (
                ('non_qualifying', lambda d: d.update(verdict='NON_QUALIFYING', exit_code=3), 'DOWNSTREAM_NOT_PASS_QUALIFYING'),
                ('wrong_spec', lambda d: d.update(spec_digest='0' * 64), 'DOWNSTREAM_SPEC_DIGEST_MISMATCH'),
                ('wrong_freeze', lambda d: d.update(freeze_id='0' * 64), 'DOWNSTREAM_FREEZE_ID_MISMATCH'),
                ('no_evidence', lambda d: d.update(evidence_digest=None), 'DOWNSTREAM_EVIDENCE_DIGEST_MISSING'),
            ):
                bad = copy.deepcopy(doc)
                mut(bad)
                ok2, reasons2 = C.accept_downstream_verdict(
                    bad, expected_spec_digest=b['reg_sha'], expected_freeze_id=b['freeze_id'],
                )
                self.assertFalse(ok2, label)
                self.assertIn(want_code, reasons2, label)

    def test_negative_1_none_and_missing_member(self):
        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(
                Path(td),
                manifest_mutator=lambda d: d['expectations_and_witnesses']['legal_corrections'].__setitem__('digests_sha256', None),
            )
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['REGISTRATION_NONE_MEMBER'])

        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td), manifest_mutator=lambda d: d.pop('slice'))
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['REGISTRATION_MISSING_MEMBER'])

    def test_negative_2_wrong_roster_digest(self):
        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td), manifest_mutator=lambda d: d['roster'].__setitem__('sha256', '0' * 64))
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['REGISTRATION_ROSTER_DIGEST_MISMATCH'])

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            b = self._make_clean_campaign(tmp)
            bad_r = tmp / 'bad_roster.json'
            bad_r.write_bytes(b['roster_p'].read_bytes() + b' ')
            doc = self._eval(b, roster_path=bad_r)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertIn('ROSTER_DIGEST_MISMATCH', [x['code'] for x in doc['findings']])

    def test_negative_3_pool_shifted_by_one_seed_and_missing_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td), seed_shift=1)
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['POOL_SEED_MISMATCH'])

        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td), seeds_none=True)
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['CONSTRUCTOR_SEEDS_MISSING'])

    def test_negative_4_old_roster(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            b = self._make_clean_campaign(tmp)
            # Old 4,000-pair branch A2 bridge roster.
            old_4k = tmp / 'old_4k.json'
            _write_json(old_4k, {
                'schema': REG.A2_BRIDGE_ROSTER_SCHEMA,
                'parent_roster_sha256': REG.FROZEN_CONSTANTS['roster']['sha256'],
                'pairs': 4000,
                'rule': 'p % 10 == 3',
                'addresses_sha256': REG.FROZEN_CONSTANTS['roster']['parent_bridge_addresses_sha256'],
            })
            doc = self._eval(b, a2_bridge_roster_path=old_4k)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['OLD_ROSTER_REFUSED'])

            # Withdrawn p % 25 == 3 rule.
            old_25 = tmp / 'old_25.json'
            _write_json(old_25, {
                'schema': REG.A2_BRIDGE_ROSTER_SCHEMA,
                'parent_roster_sha256': REG.FROZEN_CONSTANTS['roster']['sha256'],
                'pairs': 1600,
                'rule': 'p % 25 == 3',
                'addresses_sha256': '0' * 64,
            })
            doc2 = self._eval(b, a2_bridge_roster_path=old_25)
            self.assertEqual(doc2['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc2['findings']], ['OLD_ROSTER_REFUSED'])

            # Old parent roster with wrong band.
            old_parent = tmp / 'old_parent.json'
            _write_json(old_parent, {
                'schema': REG.ROSTER_SCHEMA,
                'first_game': 0,
                'games': 40000,
                'constructor_range': [1000, 2000],
            })
            doc3 = self._eval(b, roster_path=old_parent)
            self.assertEqual(doc3['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc3['findings']], ['OLD_ROSTER_REFUSED'])

    def test_negative_5_extra_run(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            b = self._make_clean_campaign(tmp)
            extra = tmp / 'extra_shard'
            shutil.copytree(b['run_dir'], extra)
            doc = self._eval(b, runs_map={'shard_0': b['run_dir'], 'extra_shard': extra})
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc['findings']], ['EXTRA_RUN'])

    def test_negative_6_missing_shard_is_fail_never_non_qualifying(self):
        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td), extra_spec_shard=True)
            doc = self._eval(b, runs_map={'shard_0': b['run_dir']})
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertNotEqual(doc['verdict'], 'NON_QUALIFYING')
            self.assertEqual(doc['exit_code'], 1)
            self.assertEqual([x['code'] for x in doc['findings']], ['MISSING_SHARD'])

    def test_negative_7_qualifying_flag_in_run_json_without_entry(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            man_p = _minimal_manifest_file(tmp / 'manifest.json')
            # Clean dev run (qualifying=False) -> NON_QUALIFYING under registered subset 'slice-dev'.
            clean_dev = tmp / 'clean_dev'
            _build_clean_sealed_run(clean_dev, pair=3, qualifying_flag=False)
            v_clean, f_clean, _ = E.evaluate(
                clean_dev, lawdep_cells=LAWDEP_PATH, manifest=man_p,
                capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v_clean, 'NON_QUALIFYING', f_clean)
            self.assertEqual(f_clean, [])

            # Unregistered development subset -> FAIL.
            v_unreg, f_unreg, _ = E.evaluate(
                clean_dev, lawdep_cells=LAWDEP_PATH, manifest=man_p,
                capabilities=CAPS_PATH, development_subset='arbitrary-subset',
            )
            self.assertEqual(v_unreg, 'FAIL')
            self.assertEqual([x['code'] for x in f_unreg], ['UNREGISTERED_DEVELOPMENT_SUBSET'])

            # Without development_subset on a2_evaluate -> FAIL (NOT_COUNTED_ENTRY).
            v_nc, f_nc, _ = E.evaluate(
                clean_dev, lawdep_cells=LAWDEP_PATH, manifest=man_p,
                capabilities=CAPS_PATH, development_subset=None,
            )
            self.assertEqual(v_nc, 'FAIL')
            self.assertEqual([x['code'] for x in f_nc], ['NOT_COUNTED_ENTRY'])

            # Now mutate run.json to claim qualifying=True and re-seal via seal_run:
            # BOTH with development_subset='slice-dev' AND with development_subset=None -> FAIL with QUALIFYING_CLAIM_WITHOUT_ENTRY!
            claimed = tmp / 'claimed_qualifying'
            _build_clean_sealed_run(claimed, pair=3, qualifying_flag=True)
            for dev_sub in ('slice-dev', None):
                v_q, f_q, _ = E.evaluate(
                    claimed, lawdep_cells=LAWDEP_PATH, manifest=man_p,
                    capabilities=CAPS_PATH, development_subset=dev_sub,
                )
                self.assertEqual(v_q, 'FAIL', f'dev_sub={dev_sub}')
                self.assertIn('QUALIFYING_CLAIM_WITHOUT_ENTRY', [x['code'] for x in f_q])

            # Calling a2_counted without --qualifying or without held runner env -> FAIL (NOT_QUALIFYING_ENTRY).
            b = self._make_clean_campaign(tmp / 'camp')
            doc_no_flag = self._eval(b, qualifying=False)
            self.assertEqual(doc_no_flag['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc_no_flag['findings']], ['NOT_QUALIFYING_ENTRY'])
            doc_no_env = self._eval(b, env={})
            self.assertEqual(doc_no_env['verdict'], 'FAIL')
            self.assertEqual([x['code'] for x in doc_no_env['findings']], ['NOT_QUALIFYING_ENTRY'])

    def test_wrong_exec_id_and_local_failure_precedence(self):
        with tempfile.TemporaryDirectory() as td:
            b = self._make_clean_campaign(Path(td), run_exec_override='f' * 64)
            doc = self._eval(b)
            self.assertEqual(doc['verdict'], 'FAIL')
            self.assertIn('EXEC_ID_MISMATCH', [x['code'] for x in doc['findings']])

        # Local semantic failure (DW difference) in a registered development subset -> FAIL (never NON_QUALIFYING).
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            man_p = _minimal_manifest_file(tmp / 'manifest.json')
            bad_dev = tmp / 'bad_dev'
            _build_clean_sealed_run(bad_dev, pair=3, qualifying_flag=False, dw_diff=True)
            v, f, _ = E.evaluate(
                bad_dev, lawdep_cells=LAWDEP_PATH, manifest=man_p,
                capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v, 'FAIL')
            self.assertIn('DW_DIFFERENCE', [x['code'] for x in f])

    def test_mutations_runner_end_to_end_on_clean_sealed_run(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            man_p = _minimal_manifest_file(tmp / 'manifest.json')
            base_run = tmp / 'base_run'
            _build_clean_sealed_run(base_run, pair=3, qualifying_flag=False)
            out = CM.run_mutations(base_run, lawdep_cells=LAWDEP_PATH, manifest=man_p, capabilities=CAPS_PATH)
            self.assertTrue(out['all_passed'], json.dumps(out, indent=1))


if __name__ == '__main__':
    unittest.main()
