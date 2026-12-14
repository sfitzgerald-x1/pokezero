"""Offline W/P replay tool tests: D-shard digest/view reconstruction, projection check, and conditions (a)-(f)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gpu_engine import a2_digest as D
from gpu_engine import a2_replay as rp


def _hex(tag: str) -> str:
    return hashlib.sha256(tag.encode('utf-8')).hexdigest()


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in records))


def _sample_row(source='bridge', case='pair:0', step=0, seat=0, cls='COMPARED'):
    return dict(
        schema='pokezero.observation_parity_row.v1',
        source=source,
        case=case,
        step=step,
        seat=seat,
        d_row_sha256=_hex(f'd:{case}:{step}:{seat}'),
        w_obs_sha256=_hex(f'w:{case}:{step}:{seat}') if cls == 'COMPARED' else None,
        p_obs_sha256=_hex(f'p:{case}:{step}:{seat}') if cls == 'COMPARED' else None,
        transcript_check='pass',
        **{'class': cls},
    )


def _sample_facts(source='bridge', case='pair:0', step=0):
    return dict(
        schema='pokezero.a2.boundary_facts.v1',
        source=source,
        case=case,
        step=step,
        facts=dict(D=[dict(reader='D', observer=0), dict(reader='D', observer=1)],
                   W=[dict(reader='W', observer=0), dict(reader='W', observer=1)],
                   P=[dict(reader='P', observer=0), dict(reader='P', observer=1)]),
    )


def _make_pair_dirs(root: Path, rows: list[dict], facts: list[dict]) -> tuple[Path, Path]:
    on = root / 'online'
    off = root / 'offline'
    on.mkdir()
    off.mkdir()
    _write_jsonl(on / 'rows.jsonl', rows)
    _write_jsonl(off / 'rows.jsonl', rows)
    _write_jsonl(on / 'facts.jsonl', facts)
    _write_jsonl(off / 'facts.jsonl', facts)
    return on, off


class A2ReplayUnitTests(unittest.TestCase):
    def test_recompute_d_row_digest_matches_online_formula(self):
        d = {
            'numeric_features': np.zeros((29, 132), dtype=np.float32),
            'categorical_ids': np.zeros((29, 41), dtype=np.int32),
            'token_type_ids': np.arange(29, dtype=np.int32),
            'attention_mask': np.ones((29,), dtype=bool),
            'legal_action_mask': np.array([1, 1, 0, 0, 1, 0, 0, 0, 0], dtype=bool),
        }
        masks = {
            'requested': np.asarray(True),
            'policy_valid': np.asarray(True),
            'trainable': np.asarray(True),
            'semantic_mask': np.asarray(False),
            'hidden_mask': np.asarray(False),
        }
        row0 = {'owners': np.asarray(0, dtype=np.int32), 'weight': np.asarray(1.0, dtype=np.float32)}
        expected = D.leaves_digest(dict(d=d, masks=masks, rows={'0': row0}))

        shard = {}
        for k, v in d.items():
            shard[f'3/0/d/{k}'] = v
        for k, v in masks.items():
            shard[f'3/0/mask/{k}'] = v
        for k, v in row0.items():
            shard[f'3/0/row0/{k}'] = v
        self.assertEqual(rp.recompute_d_row_digest(shard, 3, 0), expected)

        # No-row boundary matches online formula too.
        no_row_payload = np.asarray(json.dumps({'requested': False}, sort_keys=True))
        shard_nr = {'4/1/no_row': no_row_payload}
        self.assertEqual(rp.recompute_d_row_digest(shard_nr, 4, 1), D.leaves_digest({'dev': no_row_payload}))

    def test_switch_targets_inverts_map_actions_for_every_active(self):
        for active in range(6):
            targets = [p for p in range(6) if p != active]
            # Forward map_actions formula: switch = 4 + target - int(target > active)
            routes = np.array([0, 1, 2, 3] + [4 + t - int(t > active) for t in targets], dtype=np.int32)
            got = rp.switch_targets_from_routes(routes, active)
            self.assertEqual(got.tolist(), targets)

        # Empty switch lanes (target = -1 -> route = 3 < 4) invert to -1.
        routes_empty = np.array([0, 1, 2, 3, 4, 3, 3, 3, 3], dtype=np.int32)
        self.assertEqual(rp.switch_targets_from_routes(routes_empty, 0).tolist(), [1, -1, -1, -1, -1])

    def test_routed_switch_diff_from_species(self):
        phys = (('pikachu', 'snorlax', 'zapdos', 'gengar', 'skarmory', 'swampert'),
                ('blissey', 'tyranitar', 'metagross', 'salamence', 'celebi', 'suicune'))
        request = {'side': {'pokemon': [
            {'details': 'Pikachu, L80'},
            {'details': 'Zapdos, L78'},
            {'details': 'Snorlax, L76'},
        ]}}
        d_view = {'legal_action_mask': np.array([1, 0, 0, 0, 1, 1, 0, 0, 0], dtype=bool),
                  'switch_targets': np.array([2, 1, -1, -1, -1], dtype=np.int32)}
        w_match = {'legal_action_mask': d_view['legal_action_mask'],
                   'switch_targets': np.array([1, 2, -1, -1, -1], dtype=np.int32)}
        self.assertIsNone(rp.routed_switch_diff_from_species(d_view, w_match, request, phys, 0))

        w_bad = {'legal_action_mask': d_view['legal_action_mask'],
                 'switch_targets': np.array([2, 1, -1, -1, -1], dtype=np.int32)}
        diff = rp.routed_switch_diff_from_species(d_view, w_bad, request, phys, 0)
        self.assertIsNotNone(diff)
        self.assertEqual((diff['token'], diff['d'], diff['w']), (0, 'zapdos', 'snorlax'))

    def test_verify_and_load_shard_checks_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'd_shards').mkdir()
            shard_path = root / 'd_shards' / 'pair_0.npz'
            np.savez_compressed(shard_path, **{'0/0/no_row': np.asarray('null')})
            sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
            loaded = rp.verify_and_load_shard(root, {'shard': 'pair_0.npz', 'sha256': sha})
            self.assertIn('0/0/no_row', loaded)
            with self.assertRaises(ValueError):
                rp.verify_and_load_shard(root, {'shard': 'pair_0.npz', 'sha256': '0' * 64})

    def test_check_unit_projection(self):
        log0 = ['|player|p1|A||', '|player|p2|B||', '|switch|p1a: Pikachu|Pikachu, L80|200/200',
                '|switch|p2a: Blissey|Blissey, L78|500/500']
        log1 = log0 + ['|turn|1', '|move|p1a: Pikachu|Thunderbolt|p2a: Blissey',
                       '|-damage|p2a: Blissey|400/500', '|win|A']
        from gpu_engine import a2_wire as wire
        c0 = wire.owner_channels(log0)
        c1 = wire.owner_channels(log1[len(log0):])
        boundaries = [
            {'step': 0, 'battle': {'log': log0}, 'owner_lines': [c0[0], c0[1]]},
            {'step': 1, 'battle': {'log': log1}, 'owner_lines': [c1[0], c1[1]]},
        ]
        chunks = {
            (0, 0): [c0[0] + ['|request|{"side":{}}']],
            (0, 1): [c0[1] + ['|request|{"side":{}}']],
            (1, 0): [c1[0]],
            (1, 1): [c1[1]],
        }
        ok_on, ok_st, steps, mis = rp.check_unit_projection(boundaries, chunks, has_captured_chunks=True, case='pair:0')
        self.assertTrue(ok_on)
        self.assertTrue(ok_st)
        self.assertEqual(steps, 4)
        self.assertEqual(mis, [])

        # Tampering captured stream fails log_vs_streams while log_vs_online stays true.
        bad_chunks = dict(chunks)
        bad_chunks[(1, 0)] = [c1[0] + ['|-nothing']]
        ok_on2, ok_st2, _, mis2 = rp.check_unit_projection(boundaries, bad_chunks, has_captured_chunks=True, case='pair:0')
        self.assertTrue(ok_on2)
        self.assertFalse(ok_st2)
        self.assertEqual(mis2[0]['kind'], 'log_vs_streams')

    def test_compare_runs_all_six_conditions_and_failures(self):
        rows = [_sample_row(step=0, seat=0), _sample_row(step=0, seat=1),
                _sample_row(step=1, seat=0, cls='TERMINAL_BOUNDARY'),
                _sample_row(step=1, seat=1, cls='TERMINAL_BOUNDARY')]
        facts = [_sample_facts(step=0), _sample_facts(step=1)]
        proj = dict(log_vs_online=True, log_vs_streams=True, steps=4, mismatches=[])
        tool_sha = _hex('tool')

        with tempfile.TemporaryDirectory() as td:
            on, off = _make_pair_dirs(Path(td), rows, facts)
            leg = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                  projection=proj, replay_tool_sha256=tool_sha)
            receipt = rp.build_receipt([leg], head='deadbeef', replay_tool_sha256=tool_sha,
                                       backends={'W': _hex('W'), 'P': _hex('P')})
            self.assertEqual(receipt['schema'], 'pokezero.a2.replay_equality.v1')
            self.assertEqual(receipt['verdict'], 'PASS')
            self.assertEqual(leg['conditions'], {c: 'pass' for c in rp.REPLAY_CONDITIONS})
            self.assertEqual(set(leg['d_row_digests_used_online']), {r['d_row_sha256'] for r in rows})

            # (a) missing coordinate
            _write_jsonl(off / 'rows.jsonl', rows[:-1])
            leg_a = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                    projection=proj, replay_tool_sha256=tool_sha)
            self.assertEqual(leg_a['conditions']['a'], 'fail')
            _write_jsonl(off / 'rows.jsonl', rows)

            # (b) observation digest mismatch
            bad_b = [dict(r) for r in rows]
            bad_b[0]['w_obs_sha256'] = _hex('other-w')
            _write_jsonl(off / 'rows.jsonl', bad_b)
            leg_b = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                    projection=proj, replay_tool_sha256=tool_sha)
            self.assertEqual(leg_b['conditions']['b'], 'fail')
            self.assertEqual(leg_b['conditions']['a'], 'pass')

            # (c) refusal mismatch + p_lifecycle mismatch
            bad_c = [dict(r) for r in rows]
            bad_c[0]['w_refusal'] = {'kind': 'wire', 'reason': 'x'}
            _write_jsonl(off / 'rows.jsonl', bad_c)
            leg_c = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                    projection=proj, replay_tool_sha256=tool_sha, p_lifecycle_equal=False)
            self.assertEqual(leg_c['conditions']['c'], 'fail')
            _write_jsonl(off / 'rows.jsonl', rows)

            # (d) facts mismatch
            bad_d = [dict(f) for f in facts]
            bad_d[0] = dict(bad_d[0], facts=dict(bad_d[0]['facts'], W=[dict(reader='W', observer=99), {}]))
            _write_jsonl(off / 'facts.jsonl', bad_d)
            leg_d = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                    projection=proj, replay_tool_sha256=tool_sha)
            self.assertEqual(leg_d['conditions']['d'], 'fail')
            _write_jsonl(off / 'facts.jsonl', facts)

            # (e) projection steps shortfall
            leg_e = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                    projection=dict(proj, steps=3), replay_tool_sha256=tool_sha)
            self.assertEqual(leg_e['conditions']['e'], 'fail')

            # (f) stored D row digest mismatch
            bad_f = [dict(r) for r in rows]
            bad_f[1]['d_row_sha256'] = _hex('tampered-d')
            _write_jsonl(off / 'rows.jsonl', bad_f)
            leg_f = rp.compare_runs(on, off, offline_name='off', online_name='on',
                                    projection=proj, replay_tool_sha256=tool_sha)
            self.assertEqual(leg_f['conditions']['f'], 'fail')
            self.assertEqual(rp.build_receipt([leg_f], head='deadbeef', replay_tool_sha256=tool_sha,
                                              backends={'W': _hex('W'), 'P': _hex('P')})['verdict'], 'FAIL')

    def test_own_from_request_clears_fainted_status(self):
        from gpu_engine import a2_facts
        from gpu_engine import a2_records as R

        phys = (('pikachu', 'snorlax', 'zapdos', 'gengar', 'skarmory', 'swampert'),
                ('blissey', 'tyranitar', 'metagross', 'salamence', 'celebi', 'suicune'))
        held = [None] * 6
        # Simulate public ledger holding pre-faint 'tox' on physical 5 (swampert) and live 'par' on physical 1.
        held[5] = R.MonFacts(5, 'swampert', (('surf', 1),), (None,), (None,), (), None, '', False, None,
                             (0, 0, False, 0), (None, None, None), 'tox')
        held[1] = R.MonFacts(1, 'snorlax', (('bodyslam', 0),), (None,), (None,), (), None, '', False, None,
                             (0, 0, False, 0), (None, None, None), 'par')
        request = {'side': {'pokemon': [
            {'details': 'Swampert, L80', 'condition': '0 fnt', 'moves': ['surf']},
            {'details': 'Snorlax, L78', 'condition': '200/400 par', 'moves': ['bodyslam']},
        ]}}
        out = a2_facts._own_from_request(held, request, 0, phys, None, None, False)
        # Fainted own member ('0 fnt') must have cleared status "", never the public ledger's pre-faint 'tox'.
        self.assertEqual(out[5].status, '')
        # Live own member keeps its request status.
        self.assertEqual(out[1].status, 'par')

    def test_registered_lawdep_cells_51_and_keeps_gated(self):
        from gpu_engine import a2_realwire_registration as reg

        cells = reg.REGISTERED_P_LAWDEP_CELLS
        self.assertEqual(len(cells), 51)
        self.assertEqual(list(cells), sorted(set(cells)))
        self.assertNotIn('opponent:numeric:26', cells)
        self.assertNotIn('opponent:numeric:120', cells)
        self.assertIn('opponent:numeric:43', cells)
        self.assertIn('opponent:categorical:29', cells)


if __name__ == '__main__':
    unittest.main()
