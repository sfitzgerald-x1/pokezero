"""Unit and production-path semantic negative tests for `gpu_engine/a2_evaluate_directed.py` (H-zeta).

Every expected value and refusal code is explicitly derived from the specification, never from the
function under test.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gpu_engine import a2_evaluate as E
from gpu_engine import a2_evaluate_directed as D
from gpu_engine import a2_lower_w as LW
from gpu_engine import a2_registration as REG
from gpu_engine import a2_schema as S
from gpu_engine import observation_parity_gate as G

REPO_ROOT = Path(__file__).resolve().parents[1]
LAWDEP_PATH = REPO_ROOT / 'gpu_engine' / 'a2_registration' / 'A2-P-LAWDEP-CELLS.7a830c8f.json'
CAPS_PATH = REPO_ROOT / 'gpu_engine' / 'a2_registration' / 'A2-READER-CAPABILITIES.v2.json'


def _minimal_manifest(path: Path) -> Path:
    from gpu_engine import a2_manifest as M
    writers = {
        f'{role}|{kind}|{col}': {'D': True, 'W': True, 'P': None if role == 'tail' else True}
        for role in M.TOKENS
        for kind, width in M.KINDS.items()
        for col in range(width)
    }
    named = [
        {'role': 'own', 'kind': 'numeric', 'column': 63, 'names': ['OPP_MOVE_PP_OFFSET']},
        {'role': 'own', 'kind': 'numeric', 'column': 79, 'names': ['OPP_MOVE_PP_VALID_OFFSET']},
        {'role': 'opponent', 'kind': 'numeric', 'column': 63, 'names': ['OPP_MOVE_PP_OFFSET']},
        {'role': 'opponent', 'kind': 'numeric', 'column': 79, 'names': ['OPP_MOVE_PP_VALID_OFFSET']},
        {'role': 'opponent', 'kind': 'numeric', 'column': 120, 'names': ['ITEM_HELD']},
    ]
    doc = {
        'schema': M.SCHEMA,
        'december_recipe': 'sm_law3',
        'recipes': {'sm_law3': {'registered_writers': writers, 'cells': named}},
        'inventory': [],
    }
    path.write_text(json.dumps(doc, sort_keys=True), encoding='utf-8')
    return path


def _make_view(tokens: int, *, active_cell: tuple[int, int, float] | None = None,
               haz117: float = 0.0, haz118: float = 0.0, legal_action: int = 0) -> dict[str, np.ndarray]:
    num = np.zeros((tokens, 132), dtype=np.float32)
    cat = np.zeros((tokens, 41), dtype=np.int32)
    if active_cell is not None:
        t, c, val = active_cell
        if t < tokens:
            num[t, c] = np.float32(val)
    num[0, 117] = np.float32(haz117)
    num[0, 118] = np.float32(haz118)
    mask = np.zeros((9,), dtype=np.bool_)
    mask[legal_action] = True
    att = np.zeros((tokens,), dtype=np.bool_)
    att[0] = True
    return {
        'numeric_features': num,
        'categorical_ids': cat,
        'token_type_ids': np.zeros((tokens,), dtype=np.int32),
        'attention_mask': att,
        'legal_action_mask': mask,
        'switch_targets': np.zeros((5,), dtype=np.int32),
    }


def _reseal(run_dir: Path, exec_id: str = 'development') -> None:
    old_id = G.RUN_IDENTITY['exec_id']
    G.RUN_IDENTITY['exec_id'] = exec_id
    try:
        sp = run_dir / 'seal.json'
        if sp.exists():
            sp.unlink()
        G.seal_run(run_dir)
    finally:
        G.RUN_IDENTITY['exec_id'] = old_id


def _build_two_step_run(
    run_dir: Path,
    *,
    status: str = 'MATCHED_TERMINAL',
    unit_kind: str = 'a2_bridge',
    unit_name: str = 'pair:3',
    ended_final: bool = True,
    max_steps: int | None = None,
    haz117: float = 0.0,
    haz118: float = 0.0,
    with_games: bool = True,
    with_coverage: bool = True,
    with_ledgers: bool = False,
    ledger_code_on_step0: str | None = None,
    request_source: str = 'side.activeRequest',
    dw_active_cell: tuple[int, int, float] = (0, 3, 0.5),
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'd_shards').mkdir()
    shard_name = 'unit_0.npz'

    d_v = _make_view(29, active_cell=dw_active_cell, haz117=haz117, haz118=haz118, legal_action=0)
    w_v = _make_view(29, active_cell=dw_active_cell, haz117=haz117, haz118=haz118, legal_action=0)
    p_v = _make_view(23, active_cell=dw_active_cell, haz117=haz117, haz118=haz118, legal_action=0)
    d_sha = S.view_digest(d_v, 29)
    w_sha = S.view_digest(w_v, 29)
    p_sha = S.view_digest(p_v, 23)

    arrays = {}
    for step in (0, 1):
        for seat in (0, 1):
            for k, v in d_v.items():
                arrays[f'{step}/{seat}/d/{k}'] = v
            for k, v in S.encode_delta(d_v, w_v, 29).items():
                arrays[f'{step}/{seat}/w/{k}'] = v
            for k, v in S.encode_delta(d_v, p_v, 23).items():
                arrays[f'{step}/{seat}/p/{k}'] = v
    shard_path = run_dir / 'd_shards' / shard_name
    np.savez_compressed(shard_path, **arrays)
    shard_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()

    req_obj = {'forceSwitch': [True]}
    req_sha = LW.canonical_request_sha256(req_obj)
    final_log = ['|start', '|turn|1', '|turn|2', '|win|p1'] if ended_final else ['|start', '|turn|1', '|turn|2']
    boundaries = [
        {
            'schema': 'pokezero.a2.boundary.v1', 'source': 'bridge' if unit_kind == 'a2_bridge' else 'witness',
            'case': unit_name, 'step': 0, 'requests': [req_obj, req_obj],
            'owner_lines': [[], []], 'physical_species': [[], []],
            'dev_rows': [True, True], 'dev_kind': [0, 0], 'dev_legal': [[], []],
            'battle': {'ended': False, 'turn': 1, 'sides': [{'pokemon': []}, {'pokemon': []}], 'log': ['|start', '|turn|1']},
            'facts': {}, 'divergence': None,
        },
        {
            'schema': 'pokezero.a2.boundary.v1', 'source': 'bridge' if unit_kind == 'a2_bridge' else 'witness',
            'case': unit_name, 'step': 1, 'requests': [req_obj, req_obj],
            'owner_lines': [[], []], 'physical_species': [[], []],
            'dev_rows': [True, True], 'dev_kind': [0, 0], 'dev_legal': [[], []],
            'battle': {'ended': False, 'turn': 2, 'sides': [{'pokemon': []}, {'pokemon': []}], 'log': ['|start', '|turn|1', '|turn|2']},
            'facts': {}, 'divergence': None,
        },
        {
            'schema': 'pokezero.a2.boundary.v1', 'source': 'bridge' if unit_kind == 'a2_bridge' else 'witness',
            'case': unit_name, 'step': 2, 'requests': [None, None],
            'owner_lines': [[], []], 'physical_species': [[], []],
            'dev_rows': [False, False], 'dev_kind': [0, 0], 'dev_legal': [[], []],
            'battle': {'ended': ended_final, 'turn': 3, 'sides': [{'pokemon': []}, {'pokemon': []}], 'log': final_log},
            'facts': {}, 'divergence': None,
        },
    ]
    with gzip.open(run_dir / 'boundaries.jsonl.gz', 'wt', encoding='utf-8') as fh:
        for b in boundaries:
            fh.write(S.dumps(b))

    (run_dir / 'anchors.jsonl').write_text('', encoding='utf-8')

    sim_pr = {'requested': True, 'wait': False, 'force_switch': True, 'kind': 'force_switch',
              'legal': ['switch:1'], 'request_sha256': req_sha}
    sim_end = {'requested': False, 'wait': False, 'force_switch': False, 'kind': 'none',
               'legal': [], 'request_sha256': None}
    no_reader = {'present': False, 'sha256': None, 'refusal': None, 'ingest': None}

    ing_by_step = {
        0: {'prefix_sha256': 'a' * 64, 'lines': 5, 'requests': 1, 'request_positions': [4], 'source': 'captured_stream'},
        1: {'prefix_sha256': 'b' * 64, 'lines': 10, 'requests': 2, 'request_positions': [4, 9], 'source': 'captured_stream'},
    }

    rows = []
    for step in (0, 1):
        for seat in (0, 1):
            ing = ing_by_step[step] if with_ledgers else None
            rows.append({
                'schema': 'pokezero.a2.row.v2', 'exec_id': 'development', 'route': 'declared',
                'unit': unit_name, 'step': step, 'seat': seat, 'boundary_kind': 'PR', 'class': 'COMPARED',
                'sim': sim_pr,
                'frames': {
                    'requested': True, 'policy_valid': True, 'actor_finite': True, 'trainable': True,
                    'errors': 0, 'request_refused': False, 'action': 0, 'engine_action': 0,
                    'advanced': True, 'turn': step, 'semantic_mask': True, 'hidden_mask_any': False, 'rows_emitted': 1,
                },
                'book': {'status': 'NOT_ENDED', 'bad': False, 'refused_boundaries': 0},
                'prepass': {'routing': None, 'view_consistent': True, 'd_kind': 'forced', 'd_legal': ['switch:1']},
                'submitted_action': 'switch 2',
                'stage1_diffs': [],
                'readers': {
                    'D': {'present': True, 'sha256': d_sha, 'refusal': None, 'ingest': None},
                    'W': {'present': True, 'sha256': w_sha, 'refusal': None, 'ingest': ing},
                    'P': {'present': True, 'sha256': p_sha, 'refusal': None, 'ingest': ing},
                },
                'dw': {'n_diffs': 0, 'excluded': 0, 'diffs': []},
                'pw': {'n_diffs': 0, 'excluded': 0, 'diffs': []},
            })
    end_kind = 'NT' if ended_final else 'NS'
    end_cls = 'TERMINAL' if ended_final else 'STOPPED'
    for seat in (0, 1):
        rows.append({
            'schema': 'pokezero.a2.row.v2', 'exec_id': 'development', 'route': 'declared',
            'unit': unit_name, 'step': 2, 'seat': seat, 'boundary_kind': end_kind, 'class': end_cls,
            'sim': sim_end, 'frames': None, 'book': {'status': '0', 'bad': False, 'refused_boundaries': 0},
            'prepass': None, 'submitted_action': None, 'stage1_diffs': [],
            'readers': {'D': no_reader, 'W': no_reader, 'P': no_reader}, 'dw': None, 'pw': None,
        })
    with (run_dir / 'rows.jsonl').open('w', encoding='utf-8') as fh:
        for r in rows:
            S.write(fh, 'row', r)

    addr = REG.pair_address(3) if unit_kind == 'a2_bridge' else None
    unit_rec = {
        'schema': 'pokezero.a2.unit.v2', 'exec_id': 'development', 'route': 'declared',
        'unit': unit_name, 'unit_kind': unit_kind, 'status': status, 'request_steps': 2,
        'mismatch_step': None, 'mismatch_phase': None, 'address': addr,
        'constructor_seeds': None if addr is None else addr['constructor_seeds'],
        'comparison_digest': '9' * 64, 'harness_error': None,
        'shard': shard_name, 'shard_sha256': shard_sha, 'rows': 6, 'boundaries': 3,
    }
    with (run_dir / 'units.jsonl').open('w', encoding='utf-8') as fh:
        S.write(fh, 'unit', unit_rec)

    if with_games:
        game_rec = {
            'schema': 'pokezero.a2.game.v1', 'unit': unit_name, 'status': status, 'request_steps': 2,
            'comparison_digest': '9' * 64, 'first_divergence_step': None, 'eligibility_reason': None,
            'actions': [{'step': 0, 'gate_actions': [0, 0], 'policy': [0, 0]},
                        {'step': 1, 'gate_actions': [0, 0], 'policy': [0, 0]}],
            'inputs': [] if unit_kind == 'a2_bridge' else [
                {'step': 0, 'choices': ['switch 2', 'switch 2'], 'engine_actions': [0, 0]},
                {'step': 1, 'choices': ['switch 2', 'switch 2'], 'engine_actions': [0, 0]},
            ],
            'captured_stream_chunks': [], 'w_lifecycle': [],
        }
        with gzip.open(run_dir / 'games.jsonl.gz', 'wt', encoding='utf-8') as fh:
            fh.write(S.dumps(game_rec))

    if with_ledgers:
        ledgers = []
        for s in (0, 1):
            ing = ing_by_step[s]
            seats = []
            top_codes = []
            for seat in (0, 1):
                scodes = [ledger_code_on_step0] if (s == 0 and seat == 0 and ledger_code_on_step0) else []
                top_codes.extend(scodes)
                seats.append({
                    'seat': seat, 'owner': f'p{seat + 1}',
                    'status': 'matched', 'request_source': request_source,
                    'source_independent': request_source in LW.INDEPENDENT_REQUEST_SOURCES,
                    'captured_stream_source': 'captured_stream',
                    'captured_prefix_sha256': ing['prefix_sha256'],
                    'captured_lines': ing['lines'],
                    'captured_request_count': ing['requests'],
                    'captured_request_positions': ing['request_positions'],
                    'request_position': ing['request_positions'][-1],
                    'request_ordinal': ing['requests'],
                    'request_sha256': req_sha,
                    'request_canonical_sha256': req_sha,
                    'boundary_request_canonical_sha256': req_sha,
                    'wait': False, 'superseded_requests': [], 'corrections': [], 'errors': [],
                    'correction_status': 'none',
                    'correction_summary': {
                        'recorded': {'submitted': 0, 'rejected': 0, 'corrected': 0},
                        'observed': {'errors': 0, 'correction_requests': 0, 'superseded_requests': 0},
                    },
                    'readers': {
                        'W': {'reader': 'W', 'ok': True, 'codes': [], 'expected': ing, 'actual': ing},
                        'P': {'reader': 'P', 'ok': True, 'codes': [], 'expected': ing, 'actual': ing},
                    },
                    'ok': not scodes, 'codes': scodes,
                })
            ledgers.append({
                'schema': 'pokezero.a2.ingest_reconciliation.v1', 'unit': unit_name, 'step': s,
                'ok': not top_codes, 'codes': top_codes, 'request_source': request_source,
                'source_independent': request_source in LW.INDEPENDENT_REQUEST_SOURCES,
                'seats': seats,
            })
        with (run_dir / 'ledgers.jsonl').open('w', encoding='utf-8') as fh:
            for rec in ledgers:
                fh.write(S.dumps(rec))

    # Build expected first_activation + coverage.json directly from our known active cells (hand-derived!).
    active_specs = [(dw_active_cell[0], 'numeric', dw_active_cell[1])]
    if haz117 != 0.0:
        active_specs.append((0, 'numeric', 117))
    if haz118 != 0.0:
        active_specs.append((0, 'numeric', 118))
    first_act = {}
    cov_list = []
    for rn in ('D', 'W', 'P'):
        for tok, kind, col in sorted(set(active_specs)):
            if rn == 'P' and tok >= 23:
                continue
            first_act[f'{rn}|{tok}:{kind}:{col}'] = [unit_name, 0, 0]
            cov_list.append({'case': unit_name, 'step': 0, 'seat': 0, 'reader': rn,
                             'token': tok, 'kind': kind, 'column': col})
    if with_coverage:
        (run_dir / 'coverage.json').write_text(
            json.dumps({'schema': 'pokezero.a2.coverage.v1', 'activations': cov_list}, sort_keys=True) + '\n',
            encoding='utf-8',
        )

    nz_117 = 4 if haz117 != 0.0 else 0
    nz_118 = 4 if haz118 != 0.0 else 0
    run_doc = {
        'schema': 'pokezero.a2.run.v1', 'exec_id': 'development', 'route': 'declared',
        'kind': 'clean', 'fault': None, 'corrupt': None, 'qualifying': False, 'refusal': None,
        'max_steps': max_steps,
        'first_activation': first_act if with_coverage else None,
        'hazard_activation': {
            'cells': {'SELF_HAZARD_EXPECTED': 117, 'OPP_HAZARD_EXPECTED': 118},
            'compared_decisions': 4, 'p_compared_decisions': 4,
            'nonzero': {rn: {'SELF_HAZARD_EXPECTED': nz_117, 'OPP_HAZARD_EXPECTED': nz_118} for rn in ('D', 'W', 'P')},
            'first_difference': None,
            'discriminating': {'decisions': 0, 'dw_differences': 0, 'cells': {}},
        },
        'completeness': {'complete': True, 'done': 1, 'expected': 1, 'reasons': []},
    }
    if run_doc['first_activation'] is None:
        del run_doc['first_activation']
    (run_dir / 'run.json').write_text(json.dumps(run_doc, sort_keys=True) + '\n', encoding='utf-8')
    _reseal(run_dir)
    return run_dir


class VerifierWiringTests(unittest.TestCase):
    def test_verify_consumed_bound_requires_registration_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            f = E.Findings()
            D.verify_consumed_bound(t, expected_units=None, expected_route='declared',
                                    consumed_registration=None, findings=f)
            self.assertEqual([x['code'] for x in f.items], ['CONSUMED_EXPECTED_UNITS_MISSING'])

            f2 = E.Findings()
            D.verify_consumed_bound(t, expected_units=['pair:3'], expected_route=None,
                                    consumed_registration=None, findings=f2)
            self.assertEqual([x['code'] for x in f2.items], ['CONSUMED_ROUTE_MISSING'])

            f3 = E.Findings()
            D.verify_consumed_bound(t, expected_units=['pair:3'], expected_route='declared',
                                    consumed_registration=None, findings=f3)
            self.assertEqual([x['code'] for x in f3.items], ['CONSUMED_REGISTRATION_MISSING'])

            bad_reg = t / 'bad_reg.json'
            bad_reg.write_text(json.dumps({'schema': 'pokezero.a2.consumed_registration.v1'}), encoding='utf-8')
            f4 = E.Findings()
            D.verify_consumed_bound(t, expected_units=['pair:3'], expected_route='declared',
                                    consumed_registration=bad_reg, findings=f4)
            self.assertEqual([x['code'] for x in f4.items], ['CONSUMED_REGISTRATION_BINDING_MISMATCH'])

    def test_verify_w_equivalence_bound_requires_registration_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            f = E.Findings()
            v, _ = D.verify_w_equivalence_bound(t, run_dir=t, expected_units=[], findings=f)
            self.assertEqual(v, 'FAIL')
            self.assertEqual([x['code'] for x in f.items], ['W_EQUIV_EXPECTED_UNITS_MISSING'])

            f2 = E.Findings()
            v2, _ = D.verify_w_equivalence_bound(None, run_dir=t, expected_units=['pair:3'], findings=f2)
            self.assertEqual(v2, 'FAIL')
            self.assertEqual([x['code'] for x in f2.items], ['W_EQUIV_MISSING'])

            f3 = E.Findings()
            v3, _ = D.verify_w_equivalence_bound(t, run_dir=t, expected_units=['pair:3'], findings=f3)
            self.assertEqual(v3, 'FAIL')
            self.assertTrue(any(x['code'].startswith('EQ_') for x in f3.items))


class BoundarySequenceAndStatusTests(unittest.TestCase):
    def test_clean_two_step_run_passes_as_non_qualifying(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run', with_ledgers=True, haz117=0.25)
            v, findings, stats = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(findings, [])
            self.assertEqual(v, 'NON_QUALIFYING')
            self.assertEqual(stats['compared'], 4)
            self.assertEqual(stats['hazard_compared'], 4)

    def test_closed_status_table_rejects_matched_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run', status='MATCHED_UNKNOWN')
            v, findings, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v, 'FAIL')
            self.assertIn('UNKNOWN_UNIT_STATUS', {x['code'] for x in findings})

    def test_showdown_error_and_unresolved_never_shorten_prefix(self):
        for bad_status in ('SHOWDOWN_ERROR', 'UNRESOLVED'):
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                man = _minimal_manifest(t / 'manifest.json')
                run = _build_two_step_run(t / 'run', status=bad_status, unit_kind='legal_witness',
                                          unit_name='w/case', ended_final=False)
                # Mutate mismatch_step=1 to attempt shortening scored prefix.
                units = S.read((run / 'units.jsonl').read_text().splitlines(), 'unit')
                units[0]['mismatch_step'] = 1
                units[0]['mismatch_phase'] = bad_status
                with (run / 'units.jsonl').open('w') as fh:
                    S.write(fh, 'unit', units[0])
                _reseal(run)
                v, findings, _ = E.evaluate(
                    run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
                )
                codes = {x['code'] for x in findings}
                self.assertEqual(v, 'FAIL')
                self.assertIn('UNIT_FATAL_STATUS', codes)
                self.assertIn('FATAL_STATUS_SHORTENED_PREFIX', codes)

    def test_truncated_stream_with_matching_count_fails(self):
        from gpu_engine import a2_directed_mutations as M
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            # Case A: STEP_LIMIT with max_steps=2 truncated to 1 step across boundaries, rows, units, and games.
            run_a = _build_two_step_run(t / 'run_a', status='STEP_LIMIT', ended_final=False, max_steps=2)
            M.mutate_truncated_boundary_matching_count(run_a)
            v_a, f_a, _ = E.evaluate(
                run_a, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v_a, 'FAIL')
            self.assertIn('EXTENT_DISPOSITION_MISMATCH', {x['code'] for x in f_a})

            # Case B: truncated to 1 step claiming MATCHED_TERMINAL while step 1 is not ended.
            run_b = _build_two_step_run(t / 'run_b', status='MATCHED_TERMINAL', ended_final=True)
            M.mutate_truncated_boundary_claimed_terminal(run_b)
            v_b, f_b, _ = E.evaluate(
                run_b, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v_b, 'FAIL')
            self.assertIn('TERMINAL_EXTENT_MISMATCH', {x['code'] for x in f_b})

            # Case C: witness early script termination against expected_scripts.
            run_c = _build_two_step_run(t / 'run_c', status='SCRIPT_END', unit_kind='legal_witness',
                                        unit_name='w/early', ended_final=False)
            v_c, f_c, _ = E.evaluate(
                run_c, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
                expected_scripts={'w/early': [['switch 2', 'switch 2']] * 4},
            )
            self.assertEqual(v_c, 'FAIL')
            self.assertIn('WITNESS_EARLY_TERMINATION', {x['code'] for x in f_c})

    def test_out_of_order_boundaries_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run')
            with gzip.open(run / 'boundaries.jsonl.gz', 'rt') as fh:
                bs = [S.loads(l) for l in fh if l.strip()]
            bs[0], bs[1] = bs[1], bs[0]
            with gzip.open(run / 'boundaries.jsonl.gz', 'wt') as fh:
                for b in bs:
                    fh.write(S.dumps(b))
            _reseal(run)
            v, findings, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v, 'FAIL')
            self.assertIn('BOUNDARY_ORDER_INVALID', {x['code'] for x in findings})


class Stage1AndLedgerTests(unittest.TestCase):
    def test_ledger_code_on_compared_row_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run', with_ledgers=True, ledger_code_on_step0='REQUEST_OWNERSHIP_DIFF')
            v, findings, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            codes = {x['code'] for x in findings}
            self.assertEqual(v, 'FAIL')
            self.assertIn('LEDGER_CODE_ON_COMPARED_ROW', codes)
            self.assertIn('LEDGER_CODE_NONEMPTY', codes)

    def test_non_independent_request_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run', with_ledgers=True, request_source='boundaryRequests')
            v, findings, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            self.assertEqual(v, 'FAIL')
            self.assertIn('LEDGER_SOURCE_NOT_INDEPENDENT', {x['code'] for x in findings})

    def test_tampered_turn_and_illegal_action_fail_stage1(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run')
            rows = S.read((run / 'rows.jsonl').read_text().splitlines(), 'row')
            rows[0]['frames']['turn'] = 10      # battle.turn is 1 -> rescue late-turn floor attack
            rows[0]['frames']['action'] = 3     # only action 0 is legal in legal_action_mask
            rows[0]['book']['status'] = 'EMPTY'
            with (run / 'rows.jsonl').open('w') as fh:
                for r in rows:
                    S.write(fh, 'row', r)
            _reseal(run)
            v, findings, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            codes = {x['code'] for x in findings}
            self.assertEqual(v, 'FAIL')
            self.assertIn('STAGE1_TURN_MISMATCH', codes)
            self.assertIn('STAGE1_ACTION_ILLEGAL', codes)
            self.assertIn('STAGE1_BOOK_EMPTY', codes)


class ComparisonAnchorsActivationHazardTests(unittest.TestCase):
    def test_omitted_cell_false_summary_activation_and_p_only_mask_asymmetry(self):
        from gpu_engine import a2_directed_mutations as M
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')

            # Omitted cell with all 6 family names kept.
            r1 = _build_two_step_run(t / 'r1')
            M.mutate_omitted_cell_family_names_kept(r1)
            v1, f1, _ = E.evaluate(r1, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                                   development_subset='slice-dev')
            self.assertEqual(v1, 'FAIL')
            self.assertIn('COMPARISON_CELL_OMITTED', {x['code'] for x in f1})

            # Self-consistent false summary (DW & PW).
            r2 = _build_two_step_run(t / 'r2')
            M.mutate_false_summary_dw_zero(r2)
            v2, f2, _ = E.evaluate(r2, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                                   development_subset='slice-dev')
            self.assertEqual(v2, 'FAIL')
            self.assertTrue({'DW_COUNT_MISMATCH', 'DW_DIFFERENCE'}.issubset({x['code'] for x in f2}))

            r3 = _build_two_step_run(t / 'r3')
            M.mutate_false_summary_pw_zero(r3)
            v3, f3, _ = E.evaluate(r3, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                                   development_subset='slice-dev')
            self.assertEqual(v3, 'FAIL')
            self.assertTrue({'PW_COUNT_MISMATCH', 'PW_DIFFERENCE'}.issubset({x['code'] for x in f3}))

            # Activation value zeroed with coordinate kept.
            r4 = _build_two_step_run(t / 'r4')
            M.mutate_activation_value_changed_coord_kept(r4)
            v4, f4, _ = E.evaluate(r4, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                                   development_subset='slice-dev')
            self.assertEqual(v4, 'FAIL')
            self.assertIn('ACTIVATION_VALUE_DEFAULT', {x['code'] for x in f4})

            # P-only mask asymmetry: opponent numeric col 43 fails DW, accepted by PW.
            r5 = _build_two_step_run(t / 'r5')
            M.mutate_p_only_mask_asymmetry(r5)
            v5, f5, _ = E.evaluate(r5, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                                   development_subset='slice-dev')
            c5 = {x['code'] for x in f5}
            self.assertEqual(v5, 'FAIL')
            self.assertIn('DW_DIFFERENCE', c5)
            self.assertNotIn('PW_DIFFERENCE', c5)

    def test_anchor_strict_value_and_false_ok_checks(self):
        recomp = [{
            'schema': 'pokezero.a2.anchor.v1', 'case': 'pair:3', 'step': 0, 'observer': 0,
            'side': 0, 'physical': 0, 'anchor': 'S-PP.effective', 'key': 'move:surf',
            'status': 'ok', 'expected': {'fraction': 1.0, 'valid': True},
            'D': {'fraction': 1.0, 'valid': True}, 'W': {'fraction': 1.0, 'valid': True},
            'P': {'fraction': 1.0, 'valid': True}, 'failed': [],
        }]
        altered_val = [dict(recomp[0], D={'fraction': 0.25, 'valid': True})]
        f1 = E.Findings()
        D.check_anchors_strict(recomp, altered_val, f1)
        self.assertIn('ANCHOR_VALUE_MISMATCH', {x['code'] for x in f1.items})

        recomp_fail = [dict(recomp[0], status='fail', failed=['D'], D={'fraction': 0.25, 'valid': True})]
        written_ok = [dict(recomp[0], status='ok')]
        f2 = E.Findings()
        D.check_anchors_strict(recomp_fail, written_ok, f2)
        self.assertIn('ANCHOR_STATUS_FALSE_OK', {x['code'] for x in f2.items})

        null_ok = [dict(recomp[0], D=None, W=None, P=None)]
        f3 = E.Findings()
        D.check_anchors_strict(recomp, null_ok, f3)
        self.assertIn('ANCHOR_VALUE_MISSING', {x['code'] for x in f3.items})

    def test_hazard_summary_mismatch_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run', haz117=0.125)
            rdoc = json.loads((run / 'run.json').read_text())
            rdoc['hazard_activation']['nonzero']['D']['SELF_HAZARD_EXPECTED'] = 0
            rdoc['hazard_activation']['discriminating']['decisions'] = 1
            (run / 'run.json').write_text(json.dumps(rdoc, sort_keys=True) + '\n')
            _reseal(run)
            v, findings, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH, development_subset='slice-dev',
            )
            codes = {x['code'] for x in findings}
            self.assertEqual(v, 'FAIL')
            self.assertIn('HAZARD_VALUE_MISMATCH', codes)
            self.assertIn('HAZARD_DISCRIMINATING_MISMATCH', codes)


class DirectedFloorsAndControlsTests(unittest.TestCase):
    def test_directed_floor_requires_discriminating_observation_not_just_clean_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man = _minimal_manifest(t / 'manifest.json')
            run = _build_two_step_run(t / 'run', dw_active_cell=(0, 3, 0.5), haz117=0.0)
            # Cell (0, 3) IS active -> meets floor; cell (0, 117) is 0.0 -> FAILS floor despite 4 clean rows!
            floors_pass = [{'floor_id': 'f_active', 'kind': 'cell_activation', 'cases': ['pair:3'],
                            'token': 0, 'cell_kind': 'numeric', 'column': 3, 'min_decisions': 4}]
            v_ok, f_ok, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                development_subset='slice-dev', directed_floors=floors_pass,
            )
            self.assertEqual(f_ok, [])
            self.assertEqual(v_ok, 'NON_QUALIFYING')

            floors_fail = [
                {'floor_id': 'f_unmet_cell', 'kind': 'cell_activation', 'cases': ['pair:3'],
                 'token': 0, 'cell_kind': 'numeric', 'column': 117, 'min_decisions': 1},
                {'floor_id': 'f_unmet_haz', 'kind': 'hazard_discriminating', 'min_decisions': 1},
                {'floor_id': 'f_empty_expect', 'kind': 'expect_coordinate', 'case': 'pair:3', 'step': 0, 'facts': []},
                {'floor_id': 'f_twin_unmet', 'kind': 'twin_positive', 'twin_case': 'pair:3',
                 'discriminating_step': 0, 'anchor': 'S-PP'},
            ]
            v_bad, f_bad, _ = E.evaluate(
                run, lawdep_cells=LAWDEP_PATH, manifest=man, capabilities=CAPS_PATH,
                development_subset='slice-dev', directed_floors=floors_fail,
            )
            codes = {x['code'] for x in f_bad}
            self.assertEqual(v_bad, 'FAIL')
            self.assertIn('DIRECTED_FLOOR_UNMET', codes)
            self.assertIn('DIRECTED_FLOOR_EMPTY_SPEC', codes)
            self.assertIn('DIRECTED_TWIN_NO_DISCRIMINATING_OBS', codes)

    def test_control_signatures_exact_and_negatives(self):
        pr_rows = [{'unit': 'w/pp', 'step': 1, 'seat': 0, 'boundary_kind': 'PR', 'class': 'COMPARED', 'stage1_diffs': []}]
        cp = {
            'clean': True, 'kind': 'clean', 'fault': None, 'corrupt': None, 'findings': [],
            'rows': pr_rows,
            'anchors': [{'case': 'w/pp', 'step': 1, 'observer': 0, 'anchor': 'S-PP.effective', 'status': 'ok'}],
        }
        good_ev = {
            'kind': 'fault', 'route': 'declared', 'injection': {'name': 'pp_shared', 'applied': True},
            'units': [{'unit': 'w/pp', 'status': 'SCRIPT_END', 'harness_error': None}],
            'rows': pr_rows,
            'events': [{
                'case': 'w/pp', 'step': 1, 'seat': 0, 'cell': 'S-PP.effective', 'phase': 'PR',
                'readers': ['D', 'W', 'P'],
                'values': {'D': 0.5, 'W': 0.5, 'P': 0.5}, 'expected': 0.25,
                'outcome': 'shared_anchor_fail',
            }],
        }
        f_good = E.Findings()
        self.assertTrue(D.check_control_signature('pp_shared', good_ev, findings=f_good, counterpart=cp))
        self.assertEqual(f_good.items, [])

        # Unknown signature
        f_unk = E.Findings()
        self.assertFalse(D.check_control_signature('not_a_sig', good_ev, findings=f_unk, counterpart=cp))
        self.assertEqual([x['code'] for x in f_unk.items], ['CONTROL_SIGNATURE_UNKNOWN'])

        # Wrong injection
        ev_inj = dict(good_ev, injection={'name': 'item_shared', 'applied': True})
        f_inj = E.Findings()
        D.check_control_signature('pp_shared', ev_inj, findings=f_inj, counterpart=cp)
        self.assertIn('CONTROL_INJECTION_MISMATCH', {x['code'] for x in f_inj.items})

        # Missing counterpart
        f_cp = E.Findings()
        D.check_control_signature('pp_shared', good_ev, findings=f_cp, counterpart=None)
        self.assertIn('CONTROL_COUNTERPART_MISSING', {x['code'] for x in f_cp.items})

        # Control masquerading as clean counterpart
        f_cp2 = E.Findings()
        D.check_control_signature('pp_shared', good_ev, findings=f_cp2,
                                  counterpart=dict(cp, kind='fault', fault='pp_shared'))
        self.assertIn('CONTROL_COUNTERPART_INVALID', {x['code'] for x in f_cp2.items})

        # Control claiming clean floor credit
        f_cr = E.Findings()
        D.check_control_signature('pp_shared', dict(good_ev, scored_clean=True), findings=f_cr, counterpart=cp)
        self.assertIn('CONTROL_CLEAN_CREDIT_FORBIDDEN', {x['code'] for x in f_cr.items})


if __name__ == '__main__':
    unittest.main()
