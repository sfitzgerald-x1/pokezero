"""Unit tests for runtime & process identity, warm-cache assertion, closed eligibility table, and
submitted simulator action vs D `map_actions`."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gpu_engine import a2_digest
from gpu_engine import a2_evaluate as E
from gpu_engine import a2_evaluate_directed as D
from gpu_engine import a2_registration as REG
from gpu_engine import a2_runtime_identity as RI


class RuntimeIdentityTests(unittest.TestCase):
    def test_imported_modules_relative_and_hashed(self):
        modules = {m['module']: m for m in RI.imported_modules()}
        entry = modules['gpu_engine.a2_digest']
        self.assertEqual(entry['origin'], 'repo:' + os.path.join('gpu_engine', 'a2_digest.py'))
        with open(a2_digest.__file__, 'rb') as stream:
            self.assertEqual(entry['sha256'], hashlib.sha256(stream.read()).hexdigest())
        self.assertTrue(modules['json']['origin'].startswith('stdlib:'))
        for m in modules.values():                      # never a host path
            self.assertFalse(m['origin'].split(':', 1)[1].startswith(os.sep), m)
        self.assertEqual(sorted(modules), [m['module'] for m in RI.imported_modules()])

    def test_relative_origin(self):
        self.assertEqual(RI.relative_origin('/nowhere/at/all.py'), 'other:all.py')

    def test_callable_origins(self):
        got = RI.callable_origins((('gpu_engine.a2_digest', 'digest'), ('gpu_engine.a2_digest', 'missing')))
        found = got['gpu_engine.a2_digest:digest']
        self.assertEqual(found['file'], 'repo:' + os.path.join('gpu_engine', 'a2_digest.py'))
        self.assertGreater(found['line'], 0)
        self.assertEqual(len(found['source_sha256']), 64)
        self.assertIn('error', got['gpu_engine.a2_digest:missing'])

    def test_identity_record_and_python_reference_backend_listed(self):
        self.assertIn(('pokezero.live_protocol_actor', 'PythonReferenceBackend.encode'), RI.P_CALLABLES)
        record = RI.identity((('gpu_engine.a2_digest', 'digest'),))
        self.assertEqual(record['modules_sha256'], a2_digest.json_digest(record['modules']))
        self.assertEqual(record['module_count'], len(record['modules']))
        json.dumps(record)


class ClosedEligibilityTableTests(unittest.TestCase):
    def test_single_canonical_table_shared_with_evaluator_directed(self):
        self.assertIs(D.BRIDGE_STATUSES, RI.BRIDGE_STATUSES)
        self.assertIs(D.WITNESS_STATUSES, RI.WITNESS_STATUSES)
        self.assertIs(D.PREFIX_SHORTENING_FORBIDDEN_STATUSES, RI.PREFIX_SHORTENING_FORBIDDEN_STATUSES)
        self.assertIs(D.BRIDGE_UNIT_KINDS, RI.BRIDGE_UNIT_KINDS)
        self.assertIs(D.WITNESS_UNIT_KINDS, RI.WITNESS_UNIT_KINDS)

    def test_clean_and_divergence_statuses(self):
        for st in ('MATCHED_TERMINAL', 'MATCHED_WIN', 'MATCHED_TIE', 'MATCHED_THROUGH_TURN20',
                   'MATCHED_THROUGH_TURN200', 'REQUEST_CAP'):
            r = RI.resolve_unit_eligibility('bridge', st, 40)
            self.assertEqual((r.first_ineligible, r.mismatch_step, r.mismatch_phase, r.fatal), (40, None, None, False))

        # STATE_MISMATCH / TERMINAL_MISMATCH at m: step m was played cleanly -> first_ineligible = m + 1.
        r = RI.resolve_unit_eligibility('bridge', 'STATE_MISMATCH', 12, mismatch_step=11)
        self.assertEqual((r.first_ineligible, r.mismatch_step, r.mismatch_phase), (12, 12, 'STATE_MISMATCH'))

        # Pre-action LEGAL_ACTION_MISMATCH at m: step m NOT played -> first_ineligible = m.
        r = RI.resolve_unit_eligibility('bridge', 'LEGAL_ACTION_MISMATCH', 12, mismatch_step=11)
        self.assertEqual((r.first_ineligible, r.mismatch_step, r.mismatch_phase), (11, 11, 'LEGAL_ACTION_MISMATCH'))

        # Turn-cap successor LEGAL_ACTION_MISMATCH at m: step m WAS played -> first_ineligible = m + 1.
        r_succ = RI.resolve_unit_eligibility(
            'bridge', 'LEGAL_ACTION_MISMATCH', 12, mismatch_step=11, last_step={'index': 11},
        )
        self.assertEqual((r_succ.first_ineligible, r_succ.mismatch_step, r_succ.mismatch_phase),
                         (12, 12, 'LEGAL_ACTION_MISMATCH'))
        r_succ2 = RI.resolve_unit_eligibility(
            'bridge', 'LEGAL_ACTION_MISMATCH', 12, mismatch_step=11, played_steps=12,
        )
        self.assertEqual(r_succ2.first_ineligible, 12)

        # NO_REFERENCE_REQUEST without mismatch_step keeps the played prefix.
        r_noreq = RI.resolve_unit_eligibility('bridge', 'NO_REFERENCE_REQUEST', 8, mismatch_step=None, played_steps=7)
        self.assertEqual((r_noreq.first_ineligible, r_noreq.mismatch_step, r_noreq.mismatch_phase),
                         (7, 7, 'NO_REFERENCE_REQUEST'))

    def test_fatal_and_early_script_never_shorten_prefix(self):
        for st in ('SHOWDOWN_ERROR', 'UNRESOLVED', 'HARNESS_ERROR', 'UNRESOLVED_CHANCE_ROLE'):
            r = RI.resolve_unit_eligibility('bridge', st, 10, mismatch_step=3)
            self.assertTrue(r.fatal)
            self.assertEqual(r.first_ineligible, 10)
            self.assertIsNone(r.mismatch_step)
            self.assertIsNone(r.mismatch_phase)

        for st in ('SHOWDOWN_ERROR', 'UNRESOLVED', 'HARNESS_ERROR', 'INITIAL_RANDOM', 'SCRIPT_INVALID_FOR_ENGINE'):
            r = RI.resolve_unit_eligibility('witness', st, 6, mismatch_step=2)
            self.assertTrue(r.fatal)
            self.assertEqual(r.first_ineligible, 6)
            self.assertIsNone(r.mismatch_step)
            self.assertIsNone(r.mismatch_phase)

        r_early = RI.resolve_unit_eligibility('witness', 'SCRIPT_END', 3, script_len=5, ended=False)
        self.assertTrue(r_early.early_script_end)
        self.assertEqual(r_early.first_ineligible, 3)
        self.assertIsNone(r_early.mismatch_step)

    def test_unknown_status_raises(self):
        for domain, bad in (('bridge', 'MATCHED_BOGUS'), ('bridge', 'INITIAL_BOGUS'),
                            ('witness', 'EARLY_OK'), ('unknown', 'TERMINAL')):
            with self.assertRaises(RI.UnknownUnitStatusError) as ctx:
                RI.resolve_unit_eligibility(domain, bad, 5)
            self.assertEqual(ctx.exception.code, 'UNKNOWN_UNIT_STATUS')


class SealedRuntimeRecordAndWarmCacheTests(unittest.TestCase):
    def _sample_record(self, *, execution='eager', exec_id='a' * 64, warm_cache=None, xla_raw=''):
        wc = warm_cache if warm_cache is not None else RI.warm_cache_record(
            execution=execution,
            cache_events={'hits': 3, 'misses': 0, 'keys': [['hit', '0123456789abcdef']]} if execution == 'compiled' else None,
            cache_dir='/cache' if execution == 'compiled' else '',
        )
        return RI.build_runtime_record(
            exec_id=exec_id,
            route='declared',
            execution=execution,
            node_identity={'version': 'v22.22.2', 'sha256': '1' * 64, 'arch': 'x86-64'},
            simulator={'root': 'sim-root', 'head': '2' * 40, 'compiled_tree_sha256': '3' * 64},
            process_info={'pid': 42, 'started_utc': '2026-12-15T00:00:00Z', 'isolated': True, 'kind': 'declared',
                          'registries_at_start': {'dex': 0}},
            interpreter={'version': '3.12.0', 'implementation': 'cpython', 'executable_name': 'python3',
                         'executable_sha256': '4' * 64, 'arch': 'x86-64', 'platform': 'Linux-x86_64'},
            jax_info={'version': '0.4.35', 'jaxlib_version': '0.4.35', 'backend': 'cpu', 'device_kind': 'cpu',
                      'device_count': 1, 'enable_x64': False, 'default_matmul_precision': 'highest',
                      'lowering_id': ('5' * 64) if execution == 'compiled' else None},
            xla_flags=RI.collect_xla_flags({'XLA_FLAGS': xla_raw}),
            thread_caps=RI.collect_thread_caps(4, {'OMP_NUM_THREADS': '2'}),
            warm_cache=wc,
            code_identity={'modules_sha256': '6' * 64, 'module_count': 10, 'callables_sha256': '7' * 64,
                           'callable_errors': []},
            verified_children=[{'event': 'launch', 'role': 'simulator', 'unit': 'pair:3', 'pid': 99,
                                'sha256': '1' * 64, 'root_ok': True, 'proc_verified': True}],
        )

    def test_clean_record_and_exec_id_binding(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rec = self._sample_record(execution='compiled')
            ref = RI.write_runtime_record(run_dir, rec)
            run_doc = {'exec_id': 'a' * 64, 'route': 'declared', 'runtime_identity': ref}
            f = E.Findings()
            got = RI.verify_runtime_identity(
                run_dir, run_doc=run_doc, seal_rec={'exec_id': 'a' * 64},
                sealed_files={'runtime_identity.json': {'sha256': ref['sha256']}},
                findings=f, expected_exec_id='a' * 64, expected_route='declared', require_record=True,
            )
            self.assertIsNotNone(got)
            self.assertEqual(f.items, [])
            # Binding into CampaignFreeze route entry changes exec_id deterministically.
            entry_base = {
                'route': 'declared', 'stack_base': 'a' * 40, 'runner_overlay': 'b' * 40,
                'archive_sha256': 'c' * 64, 'instrumentation': {'f.py': 'd' * 64},
                'toolchain': {'python': '3.12.0', 'jax': '0.4.35', 'node_version': 'v22.22.2',
                              'node_sha256': '1' * 64, 'backend': 'cpu'},
                'runtime': {'arch': 'x86-64',
                            'dex_head': REG.FROZEN_CONSTANTS['lineage_and_tables']['dex_head'],
                            'dex_compiled_tree_sha256': REG.FROZEN_CONSTANTS['lineage_and_tables']['dex_compiled_tree_sha256'],
                            'dex_content_sha256': REG.FROZEN_CONSTANTS['lineage_and_tables']['dex_content_sha256'],
                            'consumed_registration_sha256': REG.FROZEN_CONSTANTS['lineage_and_tables']['consumed_registration_sha256']},
            }
            entry_bound = dict(entry_base, runtime_identity_sha256=rec['runtime_sha256'])
            self.assertNotEqual(REG.compute_exec_id(entry_base), REG.compute_exec_id(entry_bound))

    def test_missing_field_and_cold_cache_and_xla_cap_fail_closed(self):
        # 1. Missing field -> RUNTIME_FIELD_MISSING
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rec = self._sample_record(execution='eager')
            del rec['jax']['device_kind']
            rec['runtime_sha256'] = RI.compute_runtime_sha256(rec)
            ref = RI.write_runtime_record(run_dir, rec)
            f = E.Findings()
            RI.verify_runtime_identity(run_dir, run_doc={'exec_id': 'a' * 64, 'route': 'declared', 'runtime_identity': ref},
                                       findings=f, require_record=True)
            self.assertIn('RUNTIME_FIELD_MISSING', {x['code'] for x in f.items})

        # 2. Cold cache claimed warm -> RUNTIME_WARM_CACHE_COLD
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rec = self._sample_record(execution='compiled', warm_cache={
                'required': True, 'claimed_warm': True, 'cache_dir_configured': True,
                'hits': 0, 'misses': 2, 'probe_passed': True, 'keys_sample': [],
            })
            ref = RI.write_runtime_record(run_dir, rec)
            f = E.Findings()
            RI.verify_runtime_identity(run_dir, run_doc={'exec_id': 'a' * 64, 'route': 'declared', 'runtime_identity': ref},
                                       findings=f, require_record=True)
            self.assertIn('RUNTIME_WARM_CACHE_COLD', {x['code'] for x in f.items})

        # 3. Direct assert_warm_cache raises RUNTIME_WARM_CACHE_COLD
        with self.assertRaises(RI.RuntimeIdentityError) as ctx:
            RI.assert_warm_cache({'required': True, 'claimed_warm': True, 'cache_dir_configured': True,
                                  'hits': 1, 'misses': 1, 'probe_passed': True}, execution='compiled')
        self.assertEqual(ctx.exception.code, 'RUNTIME_WARM_CACHE_COLD')

        # 4. XLA_FLAGS thread cap -> RUNTIME_XLA_THREAD_CAP_FORBIDDEN
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            rec = self._sample_record(execution='eager', xla_raw='--xla_cpu_multi_thread_eigen=true')
            ref = RI.write_runtime_record(run_dir, rec)
            f = E.Findings()
            RI.verify_runtime_identity(run_dir, run_doc={'exec_id': 'a' * 64, 'route': 'declared', 'runtime_identity': ref},
                                       findings=f, require_record=True)
            self.assertIn('RUNTIME_XLA_THREAD_CAP_FORBIDDEN', {x['code'] for x in f.items})


class SubmittedActionMapCheckTests(unittest.TestCase):
    def _boundary(self):
        party0 = [
            {'isActive': True, 'set': {'species': 'Luvdisc'},
             'moveSlots': [{'id': 'toxic'}, {'id': 'protect'}, {'id': 'surf'}, {'id': 'substitute'}]},
            {'isActive': False, 'set': {'species': 'Marowak'}, 'moveSlots': []},
            {'isActive': False, 'set': {'species': 'Aerodactyl'}, 'moveSlots': []},
            {'isActive': False, 'set': {'species': 'Aipom'}, 'moveSlots': []},
            {'isActive': False, 'set': {'species': 'Kyogre'}, 'moveSlots': []},
            {'isActive': False, 'set': {'species': 'Zapdos'}, 'moveSlots': []},
        ]
        req0 = {'active': [{'moves': [{'id': 'toxic'}, {'id': 'protect'}, {'id': 'surf'}, {'id': 'substitute'}]}],
                'side': {'pokemon': []}}
        return {
            'battle': {'sides': [{'pokemon': party0}, {'pokemon': party0}]},
            'requests': [req0, req0],
            'physical_species': [['luvdisc', 'marowak', 'aerodactyl', 'aipom', 'kyogre', 'zapdos'],
                                 ['luvdisc', 'marowak', 'aerodactyl', 'aipom', 'kyogre', 'zapdos']],
        }

    def test_matching_and_mismatched_submitted_actions(self):
        b = self._boundary()
        d_view = {'switch_targets': np.asarray([1, 2, 3, 4, 5], dtype=np.int32)}
        row_sw = {'unit': 'pair:3', 'step': 0, 'seat': 0, 'boundary_kind': 'PR',
                  'frames': {'action': 5, 'engine_action': 5}, 'submitted_action': 'switch 3'}
        f_ok = E.Findings()
        RI.check_submitted_action_against_map(row_sw, b, d_view, f_ok, require_submitted=True)
        self.assertEqual(f_ok.items, [])

        row_bad = dict(row_sw, submitted_action='switch 2')
        f_bad = E.Findings()
        RI.check_submitted_action_against_map(row_bad, b, d_view, f_bad, require_submitted=True)
        self.assertIn('SUBMITTED_ACTION_MAP_MISMATCH', {x['code'] for x in f_bad.items})

        row_mv_bad = {'unit': 'pair:3', 'step': 0, 'seat': 0, 'boundary_kind': 'PR',
                      'frames': {'action': 1, 'engine_action': 1}, 'submitted_action': 'move 3'}
        f_mv = E.Findings()
        RI.check_submitted_action_against_map(row_mv_bad, b, d_view, f_mv, require_submitted=True)
        self.assertIn('SUBMITTED_ACTION_MAP_MISMATCH', {x['code'] for x in f_mv.items})


if __name__ == '__main__':
    unittest.main()
