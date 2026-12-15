"""Counted-standard W-construction equivalence tests (stand-in constructions, strict sealed records, verifier,
and all required negatives: dropped middle boundary, refusal counted as viewed, one-cell output difference, carry,
segmentation, terminal lifecycle, run-digest binding, and stale seal)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpu_engine import a2_construction_equivalence as E
from gpu_engine import a2_counted_w as CW
from gpu_engine import a2_schema as S


def _zero_view(val=0.0):
    return dict(
        numeric_features=np.full((29, 132), val, np.float32),
        categorical_ids=np.zeros((29, 41), np.int32),
        token_type_ids=np.zeros((29,), np.int32),
        attention_mask=np.ones((29,), np.bool_),
        legal_action_mask=np.ones((9,), np.bool_),
        switch_targets=np.zeros((5,), np.int32),
        admitted=True,
    )


class _Ref:
    def __init__(self, *, skew_step=None, refuse_view_at=None, carry_skew=None,
                 bad_segments=False, drop_terminal=False):
        self.refusal = None
        self.lines = []
        self.prefix = hashlib.sha256()
        self.request_count = 0
        self.request_positions = []
        self.raw_line_counts = {}
        self.skew_step = skew_step
        self.refuse_view_at = refuse_view_at
        self.carry_skew = carry_skew
        self.bad_segments = bad_segments
        self.drop_terminal = drop_terminal
        self.segments = []
        self.total_segments = 0
        self.terminal_line = None
        self._feed_calls = 0
        self.adapter = type('A', (), {})()
        self.adapter.state = {'n': np.zeros(1, np.int32)}
        self.adapter.host = type('H', (), {'deferred_activation': None})()

    def feed(self, lines):
        if self.refusal is not None:
            return dict(self.refusal)
        self._feed_calls += 1
        segs = []
        seg = 0
        for line in lines:
            self.prefix.update((line + '\n').encode())
            parts = line.split('|', 2)
            kind = parts[1] if len(parts) > 1 else 'MALFORMED_LINE'
            self.raw_line_counts[kind] = self.raw_line_counts.get(kind, 0) + 1
            if line.startswith('|request|'):
                if seg:
                    segs.append(seg); seg = 0
                self.request_positions.append(len(self.lines))
                self.request_count += 1
            elif line.startswith('|win|') or line == '|tie':
                if seg:
                    segs.append(seg); seg = 0
                if not self.drop_terminal:
                    self.terminal_line = line
            else:
                seg += 1
            self.lines.append(line)
        if seg:
            segs.append(seg)
        if self.bad_segments:
            segs = [sum(segs)] if segs else []
        self.segments = segs
        self.total_segments += len(segs)
        delta = 1 if (self.carry_skew is not None and self._feed_calls >= self.carry_skew) else 0
        self.adapter.state = {'n': np.asarray([len(self.lines) + delta], np.int32)}
        return None

    def view(self):
        if self.refusal is not None:
            return None, dict(self.refusal)
        if self.refuse_view_at is not None and self._feed_calls >= self.refuse_view_at:
            self.refusal = dict(source='B2_PROTOCOL', kind='VIEW_FAIL', column='ALL', reason='ValueError: boom')
            return None, dict(self.refusal)
        arrays = _zero_view(0.0)
        if self.skew_step is not None and self._feed_calls >= self.skew_step:
            arrays['numeric_features'] = arrays['numeric_features'].copy()
            arrays['numeric_features'][0, 1] = np.float32(1.0)
        return arrays, None

    def metadata(self):
        return dict(
            prefix_sha256=self.prefix.hexdigest(),
            lines=len(self.lines),
            request_count=self.request_count,
            request_positions=list(self.request_positions),
            raw_line_counts=dict(self.raw_line_counts),
            terminal_line=self.terminal_line,
            segments=list(self.segments),
            total_segments=self.total_segments,
            refusal=None if self.refusal is None else dict(self.refusal),
        )


class _Factory:
    def __init__(self, *, backend_kw=None, lower_kw=None):
        self.streams, self.battles = set(), set()
        self.backend_kw = backend_kw or {}
        self.lower_kw = lower_kw or {}

    def backend_game(self, *, owner_side, stream_id, battle_id):
        assert (owner_side, stream_id) not in self.streams
        self.streams.add((owner_side, stream_id)); self.battles.add((owner_side, battle_id))
        return _Ref(**self.backend_kw)

    def lower_game(self, *, owner_side, stream_id, battle_id):
        assert (owner_side, stream_id) not in self.streams
        self.streams.add((owner_side, stream_id)); self.battles.add((owner_side, battle_id))
        return _Ref(**self.lower_kw)


def _lower_builder(factory, *, owner_side, stream_id, battle_id):
    return factory.lower_game(owner_side=owner_side, stream_id=stream_id, battle_id=battle_id)


REQ = {'active': [{'moves': [{'id': 'tackle'}]}], 'side': {'pokemon': []}}
UNIT = [
    dict(case='pair:3', step=0, battle={'ended': False}, requests=[REQ, REQ], owner_lines=[['|turn|1'], ['|turn|1']]),
    dict(case='pair:3', step=1, battle={'ended': False}, requests=[REQ, {'wait': True}], owner_lines=[['|move|a'], ['|move|a']]),
    dict(case='pair:3', step=2, battle={'ended': True}, requests=[None, None], owner_lines=[['|win|p1'], ['|win|p1']]),
]


def _make_sealed_run(run_dir, boundaries=UNIT, unit='pair:3', request_steps=2):
    """Build a minimal strictly sealed parity run directory matching UNIT and _zero_view()."""
    run = Path(run_dir)
    (run / 'd_shards').mkdir(parents=True, exist_ok=True)
    v = _zero_view(0.0)
    v_sha = S.view_digest(v, 29)
    p_sha = S.view_digest(v, 23)
    arrays = {}
    rows = []
    for b in boundaries:
        step = int(b['step'])
        for seat in (0, 1):
            req = b['requests'][seat]
            requested = bool(req is not None and not req.get('wait'))
            if step == request_steps:
                bkind = 'NT' if (b.get('battle') or {}).get('ended') else 'NS'
                cls = 'TERMINAL' if bkind == 'NT' else 'STOPPED'
                present = False
            elif requested:
                bkind, cls, present = 'PR', 'COMPARED', True
            else:
                bkind, cls, present = 'PW', 'WAITING', False
            if present:
                prefix = f'{step}/{seat}/'
                for name in S.VIEW_FIELDS:
                    arrays[prefix + 'd/' + name] = v[name]
                for k, val in S.encode_delta(v, v, 29).items():
                    arrays[prefix + 'w/' + k] = val
                for k, val in S.encode_delta(v, v, 23).items():
                    arrays[prefix + 'p/' + k] = val
            sim_kind = 'none' if req is None else ('wait' if req.get('wait') else 'active')
            rows.append(dict(
                schema='pokezero.a2.row.v2', exec_id='development', route='declared', unit=unit,
                step=step, seat=seat, boundary_kind=bkind, **{'class': cls},
                sim=dict(requested=requested, wait=bool(req and req.get('wait')), force_switch=False,
                         kind=sim_kind, legal=[], request_sha256=None),
                frames=None, book=None, prepass=None, submitted_action=None, stage1_diffs=[],
                readers=dict(
                    D=dict(present=present, sha256=v_sha if present else None, refusal=None, ingest=None),
                    W=dict(present=present, sha256=v_sha if present else None, refusal=None, ingest=None),
                    P=dict(present=present, sha256=p_sha if present else None, refusal=None, ingest=None),
                ),
                dw=dict(n_diffs=0, excluded=0, diffs=[]) if present else None,
                pw=dict(n_diffs=0, excluded=0, diffs=[]) if present else None,
            ))
    shard_name = unit.replace(':', '_') + '.npz'
    shard_path = run / 'd_shards' / shard_name
    np.savez_compressed(shard_path, **arrays)
    shard_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
    with (run / 'rows.jsonl').open('w') as fh:
        for r in rows:
            S.write(fh, 'row', r)
    with (run / 'units.jsonl').open('w') as fh:
        S.write(fh, 'unit', dict(
            schema='pokezero.a2.unit.v2', exec_id='development', route='declared', unit=unit,
            unit_kind='a2_bridge', status='MATCHED_TERMINAL', request_steps=request_steps,
            mismatch_step=None, mismatch_phase=None, address=None, constructor_seeds=None,
            comparison_digest=None, harness_error=None, shard=shard_name, shard_sha256=shard_sha,
            rows=len(rows), boundaries=request_steps + 1,
        ))
    (run / 'boundaries.jsonl').write_text(''.join(S.dumps(b) for b in boundaries))
    (run / 'run.json').write_text(json.dumps(dict(kind='clean', exec_id='development')) + '\n')
    files = {}
    for rel in ('rows.jsonl', 'units.jsonl', 'boundaries.jsonl', 'run.json', f'd_shards/{shard_name}'):
        blob = (run / rel).read_bytes()
        recs = sum(1 for x in blob.splitlines() if x.strip()) if rel.endswith('.jsonl') else None
        files[rel] = dict(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob), records=recs)
    with (run / 'seal.json').open('w') as fh:
        S.write(fh, 'seal', dict(schema='pokezero.a2.seal.v2', exec_id='development', files=files))
    return run


class EquivalenceTests(unittest.TestCase):
    def _readers(self, **factory_kw):
        src = type('S', (), {'metadata': type('M', (), {'source_hash': CW.DECLARED_SOURCE_HASH})()})()
        return type('R', (), {'factory': _Factory(**factory_kw), 'source': src,
                              'source_binding': 'DECLARED', 'law_prior': None})()

    def test_identical_constructions_pass_and_verify_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_sealed_run(Path(tmp) / 'run')
            eq_dir = Path(tmp) / 'eq'
            res, coords = E.run_on_dir(self._readers(), run_dir, expected={'pair:3'},
                                       lower_builder=_lower_builder, strict_declared=False)
            res['k1_prior_sha256'] = CW.RULING_K1_PRIOR_SHA256
            seal_sha = CW.seal_equivalence(eq_dir, res, coords)
            self.assertEqual(res['verdict'], 'PASS')
            self.assertEqual(res['schema'], CW.SCHEMA_EQUIVALENCE)
            self.assertEqual(res['totals']['coordinates'], 6)
            self.assertEqual(res['totals']['views_compared'], 3)
            self.assertEqual(res['legs'][0]['exact_step_coverage'], True)
            self.assertEqual(res['legs'][0]['terminal_lines'], ['|win|p1', '|win|p1'])
            self.assertEqual(res['legs'][0]['lower_terminal_lines'], ['|win|p1', '|win|p1'])
            v, findings, stats = CW.verify_equivalence(
                eq_dir, run_dir=run_dir, expected_units={'pair:3'}, expected_seal_sha256=seal_sha)
            self.assertEqual(v, 'PASS', findings)
            self.assertEqual(stats['views_compared'], 3)

    def test_dropped_middle_boundary_fails_with_exact_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_sealed_run(Path(tmp) / 'run')
            # Drop step 1 (middle boundary) and re-seal the parity run.
            kept = [b for b in UNIT if b['step'] != 1]
            (run_dir / 'boundaries.jsonl').write_text(''.join(S.dumps(b) for b in kept))
            seal = S.loads((run_dir / 'seal.json').read_text())
            blob = (run_dir / 'boundaries.jsonl').read_bytes()
            seal['files']['boundaries.jsonl'] = dict(sha256=hashlib.sha256(blob).hexdigest(),
                                                     bytes=len(blob), records=len(kept))
            (run_dir / 'seal.json').write_text(S.dumps(seal))
            res, coords = E.run_on_dir(self._readers(), run_dir, expected={'pair:3'},
                                       lower_builder=_lower_builder, strict_declared=False)
            res['k1_prior_sha256'] = CW.RULING_K1_PRIOR_SHA256
            eq_dir = Path(tmp) / 'eq'
            CW.seal_equivalence(eq_dir, res, coords)
            v, findings, _ = CW.verify_equivalence(eq_dir, run_dir=run_dir, expected_units={'pair:3'})
            self.assertEqual(res['verdict'], 'FAIL')
            self.assertEqual(v, 'FAIL')
            self.assertIn('EQ_MISSING_BOUNDARY', {x['code'] for x in res['findings']})
            self.assertIn('EQ_MISSING_BOUNDARY', {x['code'] for x in findings})
            self.assertFalse(res['legs'][0]['exact_step_coverage'])

    def test_equal_view_refusals_never_counted_as_viewed(self):
        readers = self._readers(backend_kw=dict(refuse_view_at=2), lower_kw=dict(refuse_view_at=2))
        res, coords = E.run(readers, {'pair:3': UNIT}, expected={'pair:3'},
                            expected_steps_by_unit={'pair:3': 3}, lower_builder=_lower_builder)
        self.assertEqual(res['verdict'], 'FAIL')
        self.assertIn('EQ_UNEXPECTED_REFUSAL', {x['code'] for x in res['findings']})
        # Step 1 seat 0 refused on both -> MUST NOT be marked viewed!
        s1_0 = next(c for c in coords if c['step'] == 1 and c['seat'] == 0)
        self.assertTrue(s1_0['refused'])
        self.assertFalse(s1_0['viewed'])
        self.assertEqual(res['totals']['views_compared'], 2)
        self.assertFalse(any(c['refused'] and c['viewed'] for c in coords))

    def test_refusal_counted_as_viewed_in_sealed_record_fails_exact_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_sealed_run(Path(tmp) / 'run')
            eq_dir = Path(tmp) / 'eq'
            res, coords = E.run_on_dir(self._readers(), run_dir, expected={'pair:3'},
                                       lower_builder=_lower_builder, strict_declared=False)
            res['k1_prior_sha256'] = CW.RULING_K1_PRIOR_SHA256
            CW.seal_equivalence(eq_dir, res, coords)
            CW.mutate_refusal_counted_as_viewed(eq_dir)
            v, findings, _ = CW.verify_equivalence(eq_dir, run_dir=run_dir, expected_units={'pair:3'})
            self.assertEqual(v, 'FAIL')
            self.assertIn('EQ_REFUSAL_COUNTED_AS_VIEWED', {x['code'] for x in findings})

    def test_one_cell_output_diff_fails_with_exact_code(self):
        readers = self._readers(lower_kw=dict(skew_step=2))
        res, coords = E.run(readers, {'pair:3': UNIT}, expected={'pair:3'},
                            expected_steps_by_unit={'pair:3': 3}, lower_builder=_lower_builder)
        self.assertEqual(res['verdict'], 'FAIL')
        view_diffs = [x for x in res['findings'] if x['code'] == 'EQ_VIEW_DIFF']
        self.assertTrue(view_diffs)
        self.assertEqual(view_diffs[0]['where'], 'pair:3/1/0')

    def test_carry_segmentation_terminal_and_run_digest_checks(self):
        # Carry difference
        res_c, _ = E.run(self._readers(lower_kw=dict(carry_skew=2)), {'pair:3': UNIT},
                         expected={'pair:3'}, expected_steps_by_unit={'pair:3': 3}, lower_builder=_lower_builder)
        self.assertIn('EQ_CARRY_DIFF', {x['code'] for x in res_c['findings']})
        # Segmentation difference (multi-request boundary where lower collapses segments)
        multi = [
            dict(case='pair:3', step=0, battle={'ended': False}, requests=[REQ, REQ],
                 owner_lines=[['|turn|1', '|request|' + json.dumps(REQ), '|move|a'], ['|turn|1']]),
            dict(case='pair:3', step=1, battle={'ended': True}, requests=[None, None],
                 owner_lines=[['|win|p1'], ['|win|p1']]),
        ]
        res_s, _ = E.run(self._readers(lower_kw=dict(bad_segments=True)), {'pair:3': multi},
                         expected={'pair:3'}, expected_steps_by_unit={'pair:3': 2}, lower_builder=_lower_builder)
        self.assertIn('EQ_SEGMENTATION_MISMATCH', {x['code'] for x in res_s['findings']})
        # Terminal lifecycle difference
        res_t, _ = E.run(self._readers(lower_kw=dict(drop_terminal=True)), {'pair:3': UNIT},
                         expected={'pair:3'}, expected_steps_by_unit={'pair:3': 3}, lower_builder=_lower_builder)
        self.assertIn('EQ_TERMINAL_MISMATCH', {x['code'] for x in res_t['findings']})

    def test_verifier_ignores_false_pass_and_checks_shard_and_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_sealed_run(Path(tmp) / 'run')
            eq_dir = Path(tmp) / 'eq'
            res, coords = E.run_on_dir(self._readers(), run_dir, expected={'pair:3'},
                                       lower_builder=_lower_builder, strict_declared=False)
            res['k1_prior_sha256'] = CW.RULING_K1_PRIOR_SHA256
            # Corrupt one coordinate's lower_view_sha256 while falsely keeping verdict='PASS'.
            coords[0]['lower_view_sha256'] = '0' * 64
            res['legs'][0]['coordinates_sha256'] = CW._coord_sha(coords)
            CW.seal_equivalence(eq_dir, res, coords)
            v, findings, _ = CW.verify_equivalence(eq_dir, run_dir=run_dir, expected_units={'pair:3'})
            codes = {x['code'] for x in findings}
            self.assertEqual(v, 'FAIL')
            self.assertIn('EQ_VIEW_DIFF', codes)
            self.assertIn('EQ_FALSE_PASS', codes)
            # Stale seal check
            CW.mutate_stale_seal(eq_dir)
            v2, f2, _ = CW.verify_equivalence(eq_dir, run_dir=run_dir, expected_units={'pair:3'})
            self.assertEqual(v2, 'FAIL')
            self.assertIn('EQ_SEAL_STALE', {x['code'] for x in f2})

    def test_verifier_catches_run_row_w_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_sealed_run(Path(tmp) / 'run')
            eq_dir = Path(tmp) / 'eq'
            res, coords = E.run_on_dir(self._readers(), run_dir, expected={'pair:3'},
                                       lower_builder=_lower_builder, strict_declared=False)
            res['k1_prior_sha256'] = CW.RULING_K1_PRIOR_SHA256
            coords[0]['run_row_w_sha256'] = 'f' * 64
            res['legs'][0]['coordinates_sha256'] = CW._coord_sha(coords)
            CW.seal_equivalence(eq_dir, res, coords)
            v, findings, _ = CW.verify_equivalence(eq_dir, run_dir=run_dir, expected_units={'pair:3'})
            self.assertEqual(v, 'FAIL')
            self.assertIn('EQ_RUN_DIGEST_MISMATCH', {x['code'] for x in findings})

    def test_coverage_missing_extra_and_duplicate(self):
        res_m, _ = E.run(self._readers(), {'pair:3': UNIT}, expected={'pair:3', 'pair:13'},
                         expected_steps_by_unit={'pair:3': 3}, lower_builder=_lower_builder)
        self.assertEqual(res_m['verdict'], 'FAIL')
        self.assertIn('EQ_MISSING_UNIT', {x['code'] for x in res_m['findings']})
        res_d, _ = E.run(self._readers(), {'pair:3': UNIT + [UNIT[1]]}, expected={'pair:3'},
                         expected_steps_by_unit={'pair:3': 3}, lower_builder=_lower_builder)
        self.assertEqual(res_d['verdict'], 'FAIL')
        self.assertIn('EQ_DUPLICATE_BOUNDARY', {x['code'] for x in res_d['findings']})

    def test_compare_views(self):
        a = {name: np.zeros(2, np.int32) for name in E.VIEW_FIELDS}
        a['admitted'] = True
        b = dict(a, token_type_ids=np.zeros(2, np.int64))
        self.assertEqual(E.compare_views((a, None), (dict(a), None)), [])
        self.assertEqual(E.compare_views((a, None), (b, None))[0]['kind'], 'shape')
        self.assertEqual(E.compare_views((None, {'k': 1}), (None, {'k': 2}))[0]['field'], 'refusal')


if __name__ == '__main__':
    unittest.main()
