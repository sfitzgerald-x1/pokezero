"""Mutation table of the table identity gate: each property the gate claims, a deliberate break of it, and the test
that must then fail. ``python -m gpu_engine.table_gate_mutations [--out REPORT.json] [IDS...]`` applies each break to a
temporary copy of the source tree (one subprocess per break) and runs its tests there; ``m0-control`` runs them unbroken.
A break is detected only when each of its expected tests (``expect``) was collected, ran and failed by assertion, and
its other tests passed; an import, collection or setup error makes the row broken, and an expected test that raises
instead of failing makes it errored. Outcomes are read from the test results, not the exit code. Needs what the tests
need (the pinned Showdown checkout and node).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
GATE = 'gpu_engine/table_gate.py'
WORLD = 'gpu_engine/table_gate_world.py'
RULE = 'gpu_engine/table_gate_rule.py'
L = 'tests.test_table_gate.TableGateTests.'
C = 'tests.test_table_gate.ComparatorTests.'
K = 'tests.test_table_gate.CommandLineTests.'
R = 'tests.test_table_gate.RuleTests.'
O = 'tests.test_table_gate.OriginTests.'
GC = 'tests.test_table_gate.GateCommandTests.'
FAILS = tuple(L + t for t in ('test_fail_one_k1_prior_lane', 'test_fail_one_species_pool_mask_bit',
                              'test_fail_one_calculator_class_table_entry',
                              'test_fail_one_category_vocabulary_row_and_the_actor_sees_it'))
SELF, ORACLE, FIXTURE = (L + 'test_self_gate_is_byte_identical_in_every_channel',
                         L + 'test_oracles_direct_encoder_calculator_actor_and_pinned_digest', L + 'test_fixture_is_the_pinned_games')
DISJOINT = L + 'test_bundles_share_no_array'
FLIP, ZERO = C + 'test_every_field_one_flipped_byte_is_found_counted_and_located', C + 'test_negative_zero_is_a_difference'
F_DIGEST = C + 'test_digests_never_cover_float_bytes'
TABLES = 'gpu_engine/table_gate_tables.py'
P = 'tests.test_table_gate.TablesProfileTests.'
T_SELF, T_BYTE, T_REMOVED, T_DTYPE, T_PADDING, T_VACUOUS = (P + t for t in (
    'test_two_interpreters_build_identical_tables', 'test_one_byte_in_one_leaf_is_found', 'test_one_leaf_removed_is_refused',
    'test_a_dtype_changed_with_the_same_bytes_is_found', 'test_a_padding_row_changed_is_found',
    'test_vacuous_comparisons_are_refused'))
T_SCALAR, T_RANKS, T_OMIT_FOLD, T_OMIT_CALC, T_SIX, T_ZERO, V_PRESSURE, T_ACCOUNT = (P + t for t in (
    'test_a_scalar_against_a_one_element_vector_differs', 'test_the_dump_keeps_the_production_shapes',
    'test_symmetric_omission_of_a_fold_read_field_is_refused', 'test_symmetric_omission_of_a_calculator_field_is_refused',
    'test_six_leaves_on_both_sides_are_refused', 'test_zero_byte_and_zero_length_species_axes_are_refused',
    'test_the_pressure_constant_is_found_by_leg_1', 'test_the_build_child_accounts_for_its_first_party_imports'))
MANIFEST_T, V_REPORT, K1_TOTAL = (R + t for t in (
    'test_the_manifest_is_versioned', 'test_the_report_check_admits_only_a_valid_report', 'test_the_k1_total_is_checked'))
O_UNIT, O_REAL = (O + t for t in ('test_a_first_party_module_from_outside_the_tree_refuses',
                                  'test_a_shadowing_import_path_is_caught_in_a_real_interpreter'))
T_IDENT, T_CLI, T_FAILED, T_EXCL, T_SIM, T_CANON, T_LINKS, T_DISPATCH = (GC + t for t in (
    'test_identical_tables_exit_0_and_a_difference_exits_3', 'test_the_command_line_exits_0_3_or_2',
    'test_a_failed_build_exits_2', 'test_the_report_is_created_exclusively', 'test_the_simulator_commit_is_recorded',
    'test_only_a_canonical_commit_id_is_admitted', 'test_a_symbolic_link_in_either_tree_refuses',
    'test_the_dispatcher_imports_nothing_from_the_engine'))
T_ASSUME, T_SKIP, T_SUBMODULES, T_TAMPER, T_BUILD_WRITES = (GC + t for t in (
    'test_an_assume_unchanged_edit_cannot_reach_leg_1', 'test_a_skip_worktree_edit_cannot_reach_leg_1',
    'test_submodules_are_recorded_and_not_materialised', 'test_a_materialised_tree_is_verified_file_by_file',
    'test_a_build_that_changes_its_tree_refuses'))
T_BASE_ONLY, T_HEAD_ONLY, T_FOLDERS, T_STORED_SHAPES, T_OTHER_TREES, T_VACUOUS_REPORT = (GC + t for t in (
    'test_a_base_only_tree_mismatch_refuses', 'test_a_head_only_tree_mismatch_refuses',
    'test_a_stored_report_carries_its_folder_trees', 'test_a_stored_report_is_checked_against_the_manifest_shapes',
    'test_a_report_on_other_trees_refuses', 'test_a_vacuous_report_refuses'))
T_LAST, T_ROUTING, T_RELATIVE, T_STORED_TYPES = (GC + t for t in (
    'test_the_report_is_published_last', 'test_the_build_routing_finds_a_difference_at_the_final_byte',
    'test_a_relative_simulator_root_is_resolved_once', 'test_a_stored_report_refuses_redundant_fields_of_another_type'))
ABSENT, CHANNEL, ROWS, COORDS, EMPTY, HEADER = (K + t for t in (
    'test_refuses_absent_arrays', 'test_refuses_a_missing_channel_or_field', 'test_refuses_a_row_count_other_than_the_state_count',
    'test_refuses_duplicate_or_malformed_coordinates', 'test_refuses_zero_states',
    'test_refuses_headers_that_do_not_name_the_same_states_and_actor'))
ALL = (FIXTURE, L + 'test_mutation_table_sites_are_unique', ORACLE, DISJOINT, SELF) + FAILS + (
    FLIP, ZERO, F_DIGEST, C + 'test_identical_needs_a_measurement', C + 'test_encoder_only_profile_takes_the_observation_alone',
    C + 'test_profiles_cover_the_whole_encoder_output', K + 'test_compare_measures_valid_encodings',
    ABSENT, CHANNEL, ROWS, COORDS, EMPTY, HEADER, MANIFEST_T, V_REPORT, K1_TOTAL, O_UNIT, O_REAL,
    T_SELF, T_BYTE, T_REMOVED, T_DTYPE, T_PADDING, T_VACUOUS, T_SCALAR, T_RANKS, T_OMIT_FOLD, T_OMIT_CALC, T_SIX, T_ZERO,
    V_PRESSURE, T_ACCOUNT, T_IDENT, T_CLI, T_FAILED, T_EXCL, T_SIM, T_CANON, T_LINKS, T_DISPATCH, T_ASSUME, T_SKIP,
    T_SUBMODULES, T_TAMPER, T_BUILD_WRITES, T_BASE_ONLY, T_HEAD_ONLY, T_FOLDERS, T_STORED_SHAPES, T_OTHER_TREES,
    T_VACUOUS_REPORT, T_LAST, T_ROUTING, T_RELATIVE, T_STORED_TYPES)
CALC, ROW = FAILS[2], FAILS[3]
REUSE = 'tests.test_table_gate_full.TableGateReuseTests.test_oracle_lowers_to_the_gates_engine_programs'
CORPUS = 'tests.test_table_gate.CanonicalCorpusTests.'
ALL = ALL + tuple(CORPUS + t for t in ('test_committed_fixture_is_the_canonical_corpus', 'test_lowered_active_hp_is_refused',
                                        'test_first_step_only_is_refused_by_count', 'test_recording_digest_covers_the_compile_spec',
                                        'test_stored_input_changed_is_refused_generated_float_ulp_reproduces'))
ALL = ALL + (REUSE,)
# The rule for computed floats, enforced (job binding, the stored self-comparison, the verdict and its receipt).
J = 'tests.test_table_gate.JobBindingTests.'
J_FIELDS, J_NEW, J_NO_NONCE, J_JOBS, J_REUSE, J_CLAIM, J_WRITE, J_IN_PROCESS = (J + t for t in (
    'test_the_fingerprint_names_every_runtime_field', 'test_a_new_job_has_a_fresh_128_bit_nonce_and_the_live_fingerprint',
    'test_an_encoding_without_a_nonce_cannot_be_compared', 'test_encodings_of_different_jobs_are_refused',
    'test_a_nonce_reused_across_jobs_is_refused', 'test_a_process_on_another_runtime_cannot_claim_the_job',
    'test_a_process_writes_only_its_own_jobs_encodings', 'test_in_process_comparison_admits_the_encoders_own_objects'))
I_OWN, I_LOADER, I_COPY, I_PICKLE, I_HAND, I_REUSED, I_NEVER = (J + t for t in (
    'test_in_process_comparison_admits_the_encoders_own_objects', 'test_in_process_refuses_an_encoding_read_by_the_loader',
    'test_in_process_refuses_a_copy', 'test_in_process_refuses_a_pickle_round_trip',
    'test_in_process_refuses_a_hand_built_encoding', 'test_in_process_refuses_an_object_at_a_reused_id',
    'test_the_job_bound_path_never_uses_the_in_process_comparison'))
V_REQUIRED, V_NONIDENT, V_OTHER_JOB, V_PROCESSES, V_RECEIPT = (J + t for t in (
    'test_the_verdict_requires_a_stored_self_comparison', 'test_a_non_identical_self_comparison_is_refused',
    'test_a_self_comparison_from_another_job_is_refused', 'test_a_self_comparison_needs_two_processes',
    'test_a_receipt_is_checked_against_its_encodings'))
K_JOBS, K_VERDICT = (K + t for t in ('test_compare_refuses_another_job_no_nonce_or_another_runtime',
                                     'test_the_verdict_command_requires_the_same_jobs_identical_self_comparison'))
ALL = ALL + (J_FIELDS, J_NEW, J_NO_NONCE, J_JOBS, J_REUSE, J_CLAIM, J_WRITE, I_OWN, I_LOADER, I_COPY, I_PICKLE, I_HAND,
             I_REUSED, I_NEVER, V_REQUIRED, V_NONIDENT, V_OTHER_JOB, V_PROCESSES, V_RECEIPT, K_JOBS, K_VERDICT)
I_FORGERIES = (I_LOADER, I_COPY, I_PICKLE, I_HAND, I_REUSED)

# Rows deleted with the decision logic (the fifth review's ruling A: the tool decides nothing about the full GPU gate, so
# the code these rows broke no longer exists): m25 (the VALUE rule), m28 and m35 (the exempt list), m32, m33, m34, m38,
# m41 and m46 (the changed paths the PATH rule read: added, renamed and removed files, the merge base, the submodule
# overrides of the diff and its cross-check against the listings) and m43 (.gitmodules as a root).
# Rows retired with the advisory code (the sixth review's scope cut: --advise, the import closure and the field
# classification are deleted, so the code these rows broke no longer exists): m8 (the field classification), m15 and
# m31 (the cross-check of traced files and measured imports against the closure), m26, m27 and m30 (the closure's
# nested, relative and package-shadowing edges) and m29 (the build measurement's opened files).

MUTATIONS = (
    dict(id='m0-control', property='the tests pass unbroken', change='no mutation', tests=ALL, expect=()),
    dict(id='m1-counter-zeroed', property='the gate counts differing bytes', change='differing-byte counter returns 0', file=GATE,
         old='return x.size, int(np.count_nonzero(x != y)), unequal',
         new='return x.size, 0, unequal',
         tests=FAILS + (FLIP,), expect=FAILS + (FLIP,)),
    dict(id='m2-shape-compare', property='the gate compares bytes, not shapes', change='byte comparison replaced by a shape comparison', file=GATE,
         old='    unequal = _bits(a) != _bits(b)\n    return x.size, int(np.count_nonzero(x != y)), unequal',
         new='    unequal = np.zeros(a.shape, bool)\n    return x.size, int(np.count_nonzero(np.asarray(x.shape) != np.asarray(y.shape))), unequal',
         tests=FAILS + (FLIP, ZERO), expect=FAILS + (FLIP, ZERO)),
    dict(id='m3-same-state', property='the stored states are distinct decision states', change='the stored states come back as the first state repeated N times', file=GATE,
         old='    return Snapshot(steps, requested, states, publics), identity',
         new='    return Snapshot(steps, np.repeat(requested[:1], len(steps), 0), [states[0]] * len(steps), [publics[0]] * len(steps)), identity',
         tests=(FIXTURE,), expect=(FIXTURE,)),
    dict(id='m4-actor-skipped', property='the actor outputs are compared', change='actor-forward channels skipped in the comparison', file=GATE,
         old="    if spec['outputs'] is not None:\n        for name in OUTPUT_FIELDS:",
         new="    if False:\n        for name in OUTPUT_FIELDS:",
         tests=(SELF, ROW, FLIP), expect=(SELF, ROW, FLIP)),
    dict(id='m5-calc-skipped', property='the calculator features are compared', change='calculator channel skipped in the comparison', file=GATE,
         old="    if spec['calc'] is not None:\n        groups['calc_features']",
         new="    if False:\n        groups['calc_features']",
         tests=(SELF, CALC, FLIP), expect=(SELF, CALC, FLIP)),
    dict(id='m6-wrong-observer', property='the gate encodes as the production encoder does (independent oracle)', change="gate encodes seat 0's view for both seats (the same in both bundles)", file=GATE,
         old='views = [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,',
         new='views = [encoder.encode(state, trackers.readout(public, j.full(b, 0, j.int32)), tables,',
         tests=(ORACLE, SELF), expect=(ORACLE,)),
    # The three breaks the first review found surviving.
    dict(id='m7-fields-suppressed', property='every field is compared byte for byte (review: suppressed fields kept their byte counts)',
         change='differences in legal_action_mask, move_targets and value_logits suppressed; their bytes still counted', file=GATE,
         old='            size, count, unequal = _compare_arrays(x, y, name)',
         new="            size, count, unequal = _compare_arrays(x, x if name in ('legal_action_mask', 'move_targets', 'value_logits') else y, name)",
         tests=(FLIP, SELF), expect=(FLIP,)),
    dict(id='m9-cached-bundles', property='the determinism control compares two separately built bundles, and the production calculator is exercised (review: one cached bundle for both sides, production calc_features raising)',
         change='bundle B is bundle A itself, and v5_model.calc_features raises',
         edits=((WORLD, '        return cls.gate.Bundle(encoder.compile_tables(cls.metadata, catalog=cls.compile_catalog()), cls.calc_tables())',
                 '        return cls.full_bundle_a()'),
                ('gpu_engine/v5_model.py', '    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer\n    _, v5_params, v5_tables = v5_layer.split_archive(params)',
                 "    raise RuntimeError('mutated: production calc_features')\n    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer\n    _, v5_params, v5_tables = v5_layer.split_archive(params)")),
         tests=(DISJOINT, ORACLE, SELF), expect=(DISJOINT, ORACLE)),
    # The profile's refusals (each guard removed in turn).
    dict(id='m10-zero-states-admitted', property='a comparison of zero states is refused', change='the zero-state guard removed', file=GATE,
         old="    if n == 0:\n        raise Refused(f'{side}: zero decision states",
         new="    if False:\n        raise Refused(f'{side}: zero decision states",
         tests=(EMPTY,), expect=(EMPTY,)),
    dict(id='m11-missing-field-admitted', property='a missing field or channel is refused', change='absent groups and fields skipped instead of refused', file=GATE,
         old="    if not group:\n        raise Refused(f'{side}: the {what} channel is missing')",
         new="    if not group:\n        return",
         tests=(ABSENT, CHANNEL), expect=(ABSENT, CHANNEL)),
    dict(id='m12-row-count-admitted', property='a row count other than the state count is refused', change='the row-count guard removed', file=GATE,
         old="        if value.ndim == 0 or value.shape[0] != n:",
         new="        if value.ndim == 0:",
         tests=(ROWS,), expect=(ROWS,)),
    dict(id='m13-coordinates-admitted', property='duplicate or out-of-order coordinates are refused', change='the ordering guard removed', file=GATE,
         old='    if any(k1 >= k2 for k1, k2 in zip(keys, keys[1:])):',
         new='    if False:',
         tests=(COORDS,), expect=(COORDS,)),
    dict(id='m14-header-ignored', property='both encodings must name the same states and actor parameters', change='the header comparison removed', file=GATE,
         old='        if a.header[name] != b.header[name]:',
         new='        if False:',
         tests=(HEADER,), expect=(HEADER,)),
    # Leg 1, the tables profile.
    dict(id='m16-tables-bytes-ignored', property='tables: a leaf changed by one byte is found', change='byte differences not counted',
         file=TABLES, old='        differing = int(np.count_nonzero(unequal))', new='        differing = 0',
         tests=(T_BYTE, T_SELF), expect=(T_BYTE,)),
    dict(id='m17-tables-one-side-checked', property='tables: a leaf present on one side only is refused (the manifest is checked on BOTH sides)',
         change='only the base side is checked against the manifest', file=TABLES,
         old="    rows = (_validate(base, 'base', manifest), _validate(head, 'head', manifest))",
         new="    rows = (_validate(base, 'base', manifest), _species_rows(head, 'head'))",
         tests=(T_REMOVED,), expect=(T_REMOVED,)),
    dict(id='m18-tables-dtype-ignored', property='tables: a dtype changed with the same bytes is found', change='the dtype comparison removed',
         file=TABLES, old="    if x.dtype != y.dtype:\n        kinds.append('dtype')",
         new="    if False:\n        kinds.append('dtype')",
         tests=(T_DTYPE, T_SELF), expect=(T_DTYPE,)),
    dict(id='m19-tables-padding-skipped', property='tables: K1 padding row 0 is compared', change='row 0 of each K1 array skipped',
         file=TABLES, old='            x, y = base[family][name], head[family][name]',
         new='            x, y = base[family][name], head[family][name]\n'
             '            if is_k1(family, name) and x.ndim and y.ndim:\n                x, y = x[1:], y[1:]',
         tests=(T_PADDING, T_SELF), expect=(T_PADDING, T_SELF)),   # T_SELF: the sliced shapes leave the species axis (check_report)
    dict(id='m20-tables-k1-rows-admitted', property='tables: K1 arrays whose row counts disagree are refused',
         change='the K1 row-count agreement guard removed', file=TABLES,
         old='    if len(set(rows.values())) != 1 or None in rows.values():', new='    if None in rows.values():',
         tests=(T_VACUOUS,), expect=(T_VACUOUS,)),
    # The second review: rank, the leaf manifest, empty measurements, and the redesigned trigger.
    dict(id='m21-tables-rank-collapsed', property='tables: a leaf is compared at its original rank (a scalar is not a one-element vector)',
         change='the comparator makes each leaf contiguous (rank 0 becomes shape (1,)) before comparing shapes', file=TABLES,
         old='    x, y = np.asarray(x), np.asarray(y)\n    kinds = []',
         new='    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)\n    kinds = []',
         tests=(T_SCALAR,), expect=(T_SCALAR,)),
    dict(id='m22-dump-rank-collapsed', property='tables: the dump keeps each production leaf\'s shape (independent oracle of production shapes)',
         change='the dump\'s host copy makes each leaf contiguous (rank 0 becomes shape (1,))', file=TABLES,
         old="    return np.array(jax.device_get(x), order='C', copy=True)",
         new='    return np.ascontiguousarray(np.asarray(jax.device_get(x)))',
         tests=(T_RANKS,), expect=(T_RANKS,)),
    dict(id='m23-manifest-check-removed', property='tables: each side carries exactly the manifest\'s leaves, ranks and dtypes (a leaf missing on both sides is refused)',
         change='the manifest check removed', file=TABLES,
         old="    if problems:\n        raise Refused(f'{side}: the leaves are not the manifest",
         new="    if False:\n        raise Refused(f'{side}: the leaves are not the manifest",
         tests=(T_OMIT_FOLD, T_OMIT_CALC, T_SIX, T_SCALAR), expect=(T_OMIT_FOLD, T_OMIT_CALC, T_SIX, T_SCALAR)),
    dict(id='m24-zero-byte-admitted', property='tables: an empty (zero-byte) required leaf is refused', change='the zero-byte guard removed',
         file=TABLES, old="        if empty:\n            raise Refused(f'{side}: empty required leaves",
         new="        if False:\n            raise Refused(f'{side}: empty required leaves",
         tests=(T_ZERO,), expect=(T_ZERO,)),
    # The third review: the coarse PATH rule, the changed paths of the two trees, and a strictly valid report.
    dict(id='m36-vacuous-report-admitted', property='the report is internally consistent (the assertion on the report the gate has just produced, and on a stored one)',
         change='the consistency check accepts anything', file=RULE,
         old='    from gpu_engine.table_gate_tables import FAMILIES, is_k1\n    if not isinstance(report, dict):',
         new='    from gpu_engine.table_gate_tables import FAMILIES, is_k1\n    return []\n    if not isinstance(report, dict):',
         tests=(V_REPORT, K1_TOTAL, T_VACUOUS_REPORT, T_STORED_SHAPES, T_IDENT),
         expect=(V_REPORT, K1_TOTAL, T_VACUOUS_REPORT, T_STORED_SHAPES)),
    dict(id='m37-report-trees-unchecked', property='a stored report on other trees than its commits\' refuses at its consumer',
         change='the consumer\'s comparison of the stored report\'s trees with the trees re-derived from its commits removed', file=RULE,
         old="    same_trees(report.get('trees'), derived, 'the stored report')", new='    pass',
         tests=(T_OTHER_TREES, T_BASE_ONLY, T_HEAD_ONLY, T_IDENT), expect=(T_OTHER_TREES, T_BASE_ONLY, T_HEAD_ONLY)),
    # The fourth review: the gate takes two commit ids and nothing else (trees from git objects, changed paths from the
    # tree objects, no report input), and the consistency of the report it produces.
    dict(id='m39-checkout-trusted-by-status', property='leg 1 builds from the commits\' trees as git objects hold them, so an assume-unchanged edit in the checkout cannot reach it',
         change='each tree copied from the caller\'s checkout and admitted when git status is clean (the design the review broke)', file=RULE,
         old="    _unpack(_git(repo, 'archive', '--format=tar', identity['commit']), folder)\n    verify_tree(listing, folder)",
         new="    shutil.copytree(repo, folder, ignore=shutil.ignore_patterns('.git'), dirs_exist_ok=True)\n"
             "    if _git(repo, 'status', '--porcelain').strip():\n        raise Refused('the checkout is not clean')",
         tests=(T_ASSUME, T_SKIP), expect=(T_ASSUME, T_SKIP)),
    dict(id='m40-blob-content-unchecked', property='each materialised file is verified against its tree blob (a skip-worktree edit of the same size cannot pass)',
         change='each tree copied from the caller\'s checkout, and the verification compares paths and modes but not blob contents',
         edits=((RULE, "    _unpack(_git(repo, 'archive', '--format=tar', identity['commit']), folder)",
                 "    shutil.copytree(repo, folder, ignore=shutil.ignore_patterns('.git'), dirs_exist_ok=True)"),
                (RULE, '            if _blob_id(data, oid) != oid:', '            if False:')),
         tests=(T_SKIP, T_ASSUME, T_TAMPER), expect=(T_SKIP, T_ASSUME, T_TAMPER)),
    dict(id='m42-gitlink-records-dropped', property='(retargeted) the report records each side\'s submodule commits from the tree listing, and a consumer re-derives them',
         change='gitlink entries dropped from the tree listings', file=RULE,
         old='            listing[path] = (mode, kind, oid)',
         new='            if mode != GITLINK:\n                listing[path] = (mode, kind, oid)',
         tests=(T_SUBMODULES,), expect=(T_SUBMODULES,)),
    dict(id='m44-base-tree-unchecked', property='a stored report whose BASE tree is not its base commit\'s refuses (the review\'s surviving mutation checked the head only)',
         change='only the head tree compared', file=RULE,
         old='    for side in SIDES:\n        if not isinstance(claimed, dict) or claimed.get(side) != derived[side]:',
         new="    for side in ('head',):\n        if not isinstance(claimed, dict) or claimed.get(side) != derived[side]:",
         tests=(T_BASE_ONLY, T_HEAD_ONLY), expect=(T_BASE_ONLY,)),
    dict(id='m45-head-tree-unchecked', property='a stored report whose HEAD tree is not its head commit\'s refuses',
         change='only the base tree compared', file=RULE,
         old='    for side in SIDES:\n        if not isinstance(claimed, dict) or claimed.get(side) != derived[side]:',
         new="    for side in ('base',):\n        if not isinstance(claimed, dict) or claimed.get(side) != derived[side]:",
         tests=(T_BASE_ONLY, T_HEAD_ONLY), expect=(T_HEAD_ONLY,)),
    dict(id='m47-k1-total-unchecked', property='the K1 family\'s differing bytes equal the sum over the K1 leaves (the review\'s surviving mutation)',
         change='the K1 differing-byte total no longer checked', file=RULE,
         old="),\n                differing_bytes=sum(d['differing_bytes'] for d in differing if is_k1(d['family'], d['path'])))",
         new='))',
         tests=(K1_TOTAL, V_REPORT), expect=(K1_TOTAL,)),
    dict(id='m48-tree-unchecked-after-build', property='both materialised trees are verified again after leg 1\'s build',
         change='the verification after the build removed', file=RULE,
         old='        for side in SIDES:\n            verify_tree(listings[side], folders[side])\n', new='',
         tests=(T_BUILD_WRITES,), expect=(T_BUILD_WRITES,)),
    # The fifth review: a comparison, no decision (A); a stored report validated in full (B); canonical commit ids (C);
    # admission: links, module origins, the dispatcher, the simulator root (D); an exclusive report (E); no float digest
    # carried across runs (F).
    dict(id='m49-build-failure-exits-3', property='(A) a failed build exits 2, never 0 or 3',
         change='a failure other than a refusal (a build that raises, a timeout, any exception) exits 3', file=RULE,
         old='        except BaseException:          # noqa: BLE001\n            pass\n        return 2',
         new='        except BaseException:          # noqa: BLE001\n            pass\n        return 2 if isinstance(error, Refused) else 3',
         tests=(T_FAILED, T_CLI), expect=(T_FAILED,)),
    dict(id='m50-identical-exits-1', property='(A) identical tables exit 0: there is no exit 1 and no decision',
         change='identical tables exit 1 (the removed "full gate required" code)', file=RULE,
         old='        write_exclusive(out, text)\n    return code',
         new='        write_exclusive(out, text)\n    return 1 if code == 0 else code',
         tests=(T_CLI, T_EXCL), expect=(T_CLI, T_EXCL)),
    dict(id='m51-stored-shapes-skipped', property='(B) check_stored validates every leaf\'s shape against the manifest\'s rank and dimensions',
         change='the comparison of each recorded shape with the manifest\'s dimensions removed', file=RULE,
         old="            elif shape != entry['shape']:", new='            elif False:',
         tests=(T_STORED_SHAPES, V_REPORT), expect=(T_STORED_SHAPES, V_REPORT)),
    dict(id='m52-unknown-field-admitted', property='(B) a report holds exactly the gate\'s fields: a forged decision field refuses',
         change='the check of the report\'s field set removed', file=RULE,
         old='    if set(report) != REPORT_KEYS:', new='    if False:',
         tests=(V_REPORT, T_STORED_SHAPES), expect=(V_REPORT, T_STORED_SHAPES)),
    dict(id='m53-simulator-commit-unchecked', property='(B, D) a consumer given the simulator checkout refuses a report naming another commit',
         change='the comparison with the given simulator checkout removed', file=RULE,
         old='    if simulator_root is not None:\n        stored = report.get(\'simulator\')',
         new='    if False:\n        stored = report.get(\'simulator\')',
         tests=(T_SIM,), expect=(T_SIM,)),
    dict(id='m54-other-length-id-admitted', property='(C) a commit id is exactly the repository\'s object-format length and resolves to itself',
         change='an id of either length admitted (a 64-digit id on a 40-digit repository), and the self-resolution check removed',
         edits=((RULE, '    if not _is_id(commit, (length,)):', '    if not _is_id(commit):'),
                (RULE, '    if resolved != commit:', '    if False:')),
         tests=(T_CANON, T_CLI), expect=(T_CANON,)),
    dict(id='m55-symlink-admitted', property='(D) a tree holding a symbolic link refuses',
         change='the refusal of symbolic links in the tree listing removed', file=RULE,
         old="    if links:\n        raise Refused(f'{side}: the tree holds", new="    if False:\n        raise Refused(f'{side}: the tree holds",
         tests=(T_LINKS,), expect=(T_LINKS,)),
    dict(id='m56-module-outside-tree-admitted', property='(D) the build child refuses a first-party module loaded from outside the materialised tree',
         change='the origin check admits first-party modules from anywhere', file=TABLES,
         old='            outside = [p for p in places if not _inside(p, tree)]', new='            outside = []',
         tests=(O_UNIT, O_REAL), expect=(O_UNIT, O_REAL)),
    dict(id='m57-dispatcher-imports-engine', property='(D) the parent dispatcher imports nothing from the engine before dispatch',
         change='the dispatcher imports table_gate (and with it the engine) before dispatching gate', file=WORLD,
         old="    argv = sys.argv[1:] if argv is None else list(argv)\n    if argv[:1] == ['gate']:",
         new="    argv = sys.argv[1:] if argv is None else list(argv)\n    from gpu_engine import table_gate  # noqa: F401\n    if argv[:1] == ['gate']:",
         tests=(T_DISPATCH, T_CLI), expect=(T_DISPATCH,)),
    dict(id='m58-simulator-root-optional', property='(D) the simulator root is an explicit, required argument',
         change='--simulator-root made optional', file=RULE,
         old="parser.add_argument('--simulator-root', required=True,", new="parser.add_argument('--simulator-root', required=False,",
         tests=(T_CLI,), expect=(T_CLI,)),
    dict(id='m59-report-overwritten', property='(E) the report is created exclusively: an existing file refuses and is left as it was',
         change='the existing-file check removed, and the report opened for truncation instead of exclusive creation',
         edits=((RULE, '    if out is not None and (out.exists() or out.is_symlink()):', '    if False:'),
                (RULE, 'os.O_WRONLY | os.O_CREAT | os.O_EXCL', 'os.O_WRONLY | os.O_CREAT | os.O_TRUNC')),
         tests=(T_EXCL,), expect=(T_EXCL,)),
    dict(id='m60-float-digest-pinned', property='(F) no digest carried across runs covers float bytes; the pins cover integer, boolean and categorical leaves only',
         change='the digests cover float bytes too (the pinned digests then cover float output)',
         edits=((GATE, '        if not _floating(a.dtype):\n            h.update(a.tobytes())', '        h.update(a.tobytes())'),
                (GATE, '            if not _floating(a.dtype):\n                h.update(a.tobytes())', '            h.update(a.tobytes())')),
         tests=(F_DIGEST, ORACLE, FIXTURE), expect=(F_DIGEST, ORACLE, FIXTURE)),
    # The sixth review: its two surviving comparison mutations (named rows), the report published last, the redundant
    # fields' exact types, and the simulator root resolved once.
    dict(id='m61-review6-base-loaded-twice', property='leg 1 compares the head\'s dump with the base\'s (the sixth review\'s first surviving mutation)',
         change='build_trees loads the base dump twice instead of loading the head dump', file=TABLES,
         old="        (base, _), (head, _) = load(Path(scratch) / 'base-tables.npz'), load(Path(scratch) / 'head-tables.npz')",
         new="        (base, _), (head, _) = load(Path(scratch) / 'base-tables.npz'), load(Path(scratch) / 'base-tables.npz')",
         tests=(T_ROUTING, T_IDENT), expect=(T_ROUTING,)),
    dict(id='m62-review6-final-byte-skipped', property='every byte of every leaf is compared, the last one included (the sixth review\'s second surviving mutation)',
         change='the final byte of every equal-sized leaf left out of the comparison', file=TABLES,
         old='        unequal = bx != by', new='        unequal = bx[:-1] != by[:-1]',
         tests=(T_ROUTING, V_REPORT), expect=(T_ROUTING,)),
    dict(id='m63-report-before-output', property='the report is published last: a failure at the final print or flush leaves no report',
         change='the report created before the command\'s output is printed and flushed (the sixth review\'s ordering)', file=RULE,
         old="    text = json.dumps(report, indent=1, sort_keys=True) + '\\n'\n",
         new="    text = json.dumps(report, indent=1, sort_keys=True) + '\\n'\n    if out is not None:\n        write_exclusive(out, text)\n        out = None\n",
         tests=(T_LAST, T_EXCL), expect=(T_LAST,)),
    dict(id='m64-redundant-types-unchecked', property='a stored report\'s redundant shapes and counts are held to the exact types ([916.0] and true refuse)',
         change='the type checks of the differing leaves\' shapes and the located examples\' byte counts removed',
         edits=((RULE, '        if not all(_shape(side) and side == shape for side in sides):',
                 '        if not all(side == shape for side in sides):'),
                (RULE, "    elif not all(_count(d.get('differing_bytes')) for d in differences):", '    elif False:')),
         tests=(T_STORED_TYPES, V_REPORT), expect=(T_STORED_TYPES, V_REPORT)),
    dict(id='m65-simulator-root-unresolved', property='the simulator root is resolved once to an absolute path before its identity is recorded and the build starts',
         change='the simulator root passed on as given (a relative path stays relative)', file=RULE,
         old='    return Path(root).resolve()', new='    return Path(root)',
         tests=(T_RELATIVE, T_SIM), expect=(T_RELATIVE,)),
    # The direct oracle's reuse of the gate's compiled engine programs (the corpus follow-up).
    dict(id='m66-oracle-layout-differs', property="the oracle's step lowers to the gate's module and compile-cache key",
         change="the oracle's step returns its outputs in another order", file=WORLD,
         old='                return out.step.state, out.trackers, out.step.invalid_actions\n',
         new='                return out.trackers, out.step.state, out.step.invalid_actions\n',
         tests=(REUSE,), expect=(REUSE,)),
    dict(id='m67-cache-key-not-measured', property="the reuse evidence's cache key is JAX's own key (options included)",
         change='the key replaced by the module digest', file=GATE,
         old='        raise _KeyOnly(compilation_cache.get_cache_key(computation, devices, compile_options, backend, ignore),',
         new='        raise _KeyOnly(hashlib.sha256(canonical).hexdigest(),',
         tests=(REUSE,), expect=(REUSE,)),
    dict(id='m68-oracle-compile-options-differ', property="the oracle's ACTUAL compile requests the gate's key (refused before compiling otherwise)",
         change="only the oracle's actual compile options changed (another optimization level)", file=WORLD,
         old="        compiled, identity = self.spec.compile(self.lower(name, *args), expect=expect, label=f'oracle {name}')",
         new="        compiled, identity = table_gate_spec().of(dict(self.spec.compiler_options() or {}, xla_backend_optimization_level=1))"
             ".compile(self.lower(name, *args), expect=expect, label=f'oracle {name}')",
         tests=(REUSE,), expect=(REUSE,)),
    dict(id='m69-probe-and-compile-specs-differ', property='the key a compile is checked against is the key it requests (one spec for probe and compile)',
         change='the actual compile built from another spec than the identity probe', file=GATE,
         old='        return self._compile(lowered), identity',
         new='        return CompileSpec.of(dict(self.compiler_options() or {}, xla_backend_optimization_level=1))._compile(lowered), identity',
         tests=(REUSE,), expect=(REUSE,)),
    dict(id='m70-decision-rows-are-stored-rows', property='coverage counts decision-bearing rows apart from stored rows',
         change='decision-bearing rows counted as every stored row', file=WORLD,
         old='    rows_decided = lambda mask: int((present(mask) & decided).sum())',
         new='    rows_decided = lambda mask: int(present(mask).sum())',
         tests=(FIXTURE,), expect=(FIXTURE,)),
    # The canonical corpus bound to its contents (the second review of the corpus follow-up).
    dict(id='m71-corpus-digest-check-removed', property="a fixture whose stored bytes are not the committed corpus's is refused (143 active-HP values lowered by one)",
         change='the stored-bytes digest check removed', file=WORLD,
         old="    if found != CANONICAL_CORPUS['fixture_sha256']:", new='    if False:',
         tests=(CORPUS + 'test_lowered_active_hp_is_refused', CORPUS + 'test_committed_fixture_is_the_canonical_corpus'),
         expect=(CORPUS + 'test_lowered_active_hp_is_refused',)),
    dict(id='m72-corpus-count-check-removed', property='a truncated corpus is refused by name, by its counts, before its digest is compared',
         change='the count checks removed', file=WORLD,
         old='        if counts[name] != CANONICAL_CORPUS[name]:', new='        if False:',
         tests=(CORPUS + 'test_first_step_only_is_refused_by_count', CORPUS + 'test_committed_fixture_is_the_canonical_corpus'),
         expect=(CORPUS + 'test_first_step_only_is_refused_by_count',)),
    dict(id='m73-recording-digest-ignores-compile-spec', property="a stored recording's digest covers its normalised CompileSpec",
         change='the CompileSpec left out of the recording digest', file=GATE,
         old="                                    'compile_spec=' + repr(_spec(recording.compile_spec).options))).encode()).hexdigest()",
         new="                                    'compile_spec=')).encode()).hexdigest()",
         tests=(CORPUS + 'test_recording_digest_covers_the_compile_spec',), expect=(CORPUS + 'test_recording_digest_covers_the_compile_spec',)),
    # The committed fixture's stored inputs against a newly generated fixture's discrete reproduction (third review).
    dict(id='m74-stored-input-floats-unpinned', property="the committed fixture's stored inputs are pinned byte for byte, its float arrays included",
         change="the stored-bytes digest skips the fixture's float arrays", file=WORLD,
         old='            h.update(a.tobytes())', new="            h.update(b'' if a.dtype.kind == 'f' else a.tobytes())",
         tests=(CORPUS + 'test_stored_input_changed_is_refused_generated_float_ulp_reproduces',), expect=(CORPUS + 'test_stored_input_changed_is_refused_generated_float_ulp_reproduces',)),
    dict(id='m75-reproduction-compares-computed-floats', property="a newly generated fixture is checked on its discrete content only; its computed floats are not compared across runs",
         change='the reproduction check made byte-complete (snapshot_digest, float bytes included)', file=WORLD,
         old='    return table_gate._digest((snap.steps, snap.requested, snap.states, snap.publics))',
         new='    return table_gate.snapshot_digest(snap)',
         tests=(CORPUS + 'test_stored_input_changed_is_refused_generated_float_ulp_reproduces',), expect=(CORPUS + 'test_stored_input_changed_is_refused_generated_float_ulp_reproduces',)),
    # The rule for computed floats, enforced: each guard of the job binding, the self-comparison and the verdict broken.
    dict(id='m76-job-binding-skipped', property='compare refuses two encodings unless both carry one job (nonce and fingerprint)',
         change='the job check removed from compare', file=GATE,
         old="    same_job(a, b)\n    return _measure(a, b, profile, examples)", new="    return _measure(a, b, profile, examples)",
         tests=(J_NO_NONCE, J_JOBS, J_REUSE, K_JOBS), expect=(J_NO_NONCE, J_JOBS, J_REUSE, K_JOBS)),
    dict(id='m77-fingerprint-cublas-dropped', property="the runtime fingerprint records the cuBLAS version (absent on CPU, explicitly)",
         change='cuBLAS dropped from the fingerprint and its field list',
         edits=((GATE, "FINGERPRINT_FIELDS = ('device', 'device_count', 'cpu', 'driver', 'cuda_driver', 'cuda_runtime', 'cublas', 'cudnn',",
                 "FINGERPRINT_FIELDS = ('device', 'device_count', 'cpu', 'driver', 'cuda_driver', 'cuda_runtime', 'cudnn',"),
                (GATE, "        cublas=cuda('cublas_get_version'),\n", '')),
         tests=(J_FIELDS,), expect=(J_FIELDS,)),
    dict(id='m78-self-comparison-not-required', property='the base-against-head verdict requires the stored self-comparison',
         change="the verdict takes the encodings' job without admitting a self-comparison", file=GATE,
         old='    job = admit_self_comparison(self_comparison_record, head)', new='    job = same_job(base, head)',
         tests=(V_REQUIRED, K_VERDICT), expect=(V_REQUIRED, K_VERDICT)),
    dict(id='m79-non-identical-self-comparison-accepted', property='the verdict requires the self-comparison bit-identical',
         change='the identical check on the self-comparison removed', file=GATE,
         old="    if not (record.get('identical') is True and record.get('differing_bytes') == 0",
         new="    if False and (record.get('identical') is True and record.get('differing_bytes') == 0",
         tests=(V_NONIDENT, K_VERDICT), expect=(V_NONIDENT, K_VERDICT)),
    dict(id='m80-nonce-reused-across-jobs', property='two encodings carrying one nonce but different runtime fingerprints are refused',
         change='the fingerprint equality check removed (only the nonce compared)', file=GATE,
         old="    if ja['fingerprint'] != jb['fingerprint']:", new='    if False:',
         tests=(J_REUSE, K_JOBS), expect=(J_REUSE, K_JOBS)),
    dict(id='m81-nonce-equality-removed', property='two encodings of different jobs (nonces differ) are refused',
         change='the nonce equality check removed', file=GATE,
         old="    if ja['nonce'] != jb['nonce']:", new='    if False:',
         tests=(J_JOBS, K_JOBS), expect=(J_JOBS, K_JOBS)),
    dict(id='m82-live-fingerprint-unchecked', property="a process whose live runtime is not the job's cannot encode or write for it",
         change="the live fingerprint no longer checked against the job's", file=GATE,
         old="    if job['fingerprint'] != live:", new='    if False:',
         tests=(J_CLAIM,), expect=(J_CLAIM,)),
    dict(id='m83-self-comparison-of-another-job', property='the verdict requires the self-comparison from the same job',
         change="the self-comparison's job no longer compared with the encodings'", file=GATE,
         old="    if job['nonce'] != head_job['nonce'] or job['fingerprint'] != head_job['fingerprint']:", new='    if False:',
         tests=(V_OTHER_JOB,), expect=(V_OTHER_JOB,)),
    dict(id='m84-in-process-admits-anything', property='the in-process comparison admits only the objects the encoder returned in this process',
         change='the in-process mark check removed', file=GATE,
         old="        if not computed_here(e):", new='        if False:',
         tests=I_FORGERIES + (I_OWN,), expect=I_FORGERIES),
    dict(id='m85-self-comparison-one-process', property='a self-comparison is of two separate processes',
         change='the two-process check removed', file=GATE,
         old="    if not all(isinstance(p, str) and p for p in processes) or processes[0] == processes[1]:", new='    if False:',
         tests=(V_PROCESSES,), expect=(V_PROCESSES,)),
    dict(id='m86-receipt-unchecked', property="a receipt is checked against its encodings and self-comparison (the recomputed verdict)",
         change='the recomputed verdict no longer compared with the receipt', file=GATE,
         old='    if text(receipt) != text(again):', new='    if False:',
         tests=(V_RECEIPT, K_VERDICT), expect=(V_RECEIPT, K_VERDICT)),
    dict(id='m87-write-any-job', property="a process writes only encodings of its own job", change="save_encoded's job check removed", file=GATE,
         old="    if (encoded.header or {}).get('job') != job:", new='    if False:',
         tests=(J_WRITE,), expect=(J_WRITE,)),
    # The in-process mark cannot be acquired: each way a caller could obtain an Encoded given the mark in turn.
    dict(id='m88-loader-acquires-mark', property='an encoding read by the loader is not admitted in-process',
         change='load_encoded marks what it returns as computed here',
         edits=((GATE, "    return Encoded(stored['game'], stored['step'], stored['seat'], groups.get('observation', {}), groups.get('calc'),",
                 "    return _register(Encoded(stored['game'], stored['step'], stored['seat'], groups.get('observation', {}), groups.get('calc'),"),
                (GATE, "                   groups.get('outputs'), text('census'), text('header'))",
                 "                   groups.get('outputs'), text('census'), text('header')))")),
         tests=(I_LOADER, I_OWN), expect=(I_LOADER,)),
    dict(id='m89-copy-acquires-mark', property='a copy (copy.copy, copy.deepcopy) is not admitted in-process',
         change='Encoded gains __copy__ and __deepcopy__ that mark the copy', file=GATE,
         old='    header: dict = field(default_factory=dict)\n',
         new=('    header: dict = field(default_factory=dict)\n\n'
              '    def __copy__(self):\n        new = object.__new__(type(self)); new.__dict__.update(self.__dict__)\n        return _register(new)\n\n'
              '    def __deepcopy__(self, memo):\n        import copy as c\n        new = object.__new__(type(self)); new.__dict__.update(c.deepcopy(self.__dict__, memo))\n'
              '        return _register(new)\n'),
         tests=(I_COPY, I_OWN), expect=(I_COPY,)),
    dict(id='m90-pickle-acquires-mark', property='a pickle round-trip is not admitted in-process',
         change='Encoded gains a __setstate__ that marks the restored object', file=GATE,
         old='    header: dict = field(default_factory=dict)\n',
         new=('    header: dict = field(default_factory=dict)\n\n'
              '    def __setstate__(self, state):\n        self.__dict__.update(state)\n        _register(self)\n'),
         tests=(I_PICKLE, I_OWN), expect=(I_PICKLE,)),
    dict(id='m91-constructor-acquires-mark', property='a hand-built Encoded is not admitted in-process',
         change='every constructed Encoded is marked (__post_init__)', file=GATE,
         old='    header: dict = field(default_factory=dict)\n',
         new='    header: dict = field(default_factory=dict)\n\n    def __post_init__(self):\n        _register(self)\n',
         tests=(I_HAND, I_OWN), expect=(I_HAND,)),
    dict(id='m92-registry-by-reused-id', property='the mark dies with its object: an object at a reused id is not admitted',
         change='a strong registry of ids (not the weakly held objects themselves)',
         edits=((GATE, '_COMPUTED = weakref.WeakValueDictionary()', '_COMPUTED = {}'),
                (GATE, '    _COMPUTED[id(encoded)] = encoded', '    _COMPUTED[id(encoded)] = True'),
                (GATE, '    return _COMPUTED.get(id(encoded)) is encoded', '    return bool(_COMPUTED.get(id(encoded)))')),
         tests=(I_REUSED, I_OWN), expect=(I_REUSED,)),
    dict(id='m93-verdict-through-in-process', property='the base-against-head verdict goes through the job-bound compare only',
         change='the verdict compares base and head with compare_in_process', file=GATE,
         old="    report = compare(base, head, profile='complete', examples=examples)",
         new="    report = compare_in_process(base, head, profile='complete', examples=examples)",
         tests=(I_NEVER,), expect=(I_NEVER,)),
)


def edits(m):
    """A break's edits: (file, old, new) triples."""
    if m.get('edits'):
        return tuple(m['edits'])
    if m.get('file'):
        return ((m['file'], m['old'], m['new']),)
    return ()


def site_line(edit, root=ROOT):
    """The 1-based line of an edit's site; refuses unless the site occurs exactly once."""
    path, old, _ = edit if isinstance(edit, tuple) else (edit['file'], edit['old'], edit['new'])
    text = (root / path).read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path}: the site of the break is not unique ({text.count(old)} occurrences)')
    return text[:text.index(old)].count('\n') + 1


def drive(names):
    """Run the named tests in this process and classify each by its result, not the exit code: passed, failed (an
    assertion failed), errored (the test raised another exception), skipped, or not_run (not collected, or its class
    setup failed). Printed as one JSON line."""
    import unittest
    loader = unittest.TestLoader()
    suite, collection = unittest.TestSuite(), {}
    for name in names:
        try:
            suite.addTests(loader.loadTestsFromName(name))
        except Exception as error:  # noqa: BLE001 - a collection error is a result
            collection[name] = repr(error)[-600:]

    def flat(s):
        for t in s:
            yield from (flat(t) if isinstance(t, unittest.TestSuite) else (t,))
    collected = {t.id(): t for t in flat(suite) if type(t).__name__ not in ('_FailedTest', 'ModuleImportFailure')}

    class Result(unittest.TestResult):
        def __init__(self):
            super().__init__()
            self.passed = []

        def addSuccess(self, test):
            super().addSuccess(test)
            self.passed.append(test.id())
    result = Result()
    suite.run(result)
    owner = lambda t: getattr(t, 'test_case', t).id()   # a subtest's result belongs to its test
    failed = {owner(t) for t, _ in result.failures}
    errored = {owner(t) for t, _ in result.errors}
    skipped = {t.id() for t, _ in result.skipped}
    outcome = {}
    for name in names:
        tid = next((i for i in collected if i == name or i.endswith('.' + name.split('.', 1)[-1])), None)
        if name in collection or tid is None:
            outcome[name] = 'not_run'
        elif tid in errored:
            outcome[name] = 'errored'   # an exception other than an assertion failure, even beside failed assertions
        elif tid in failed:
            outcome[name] = 'failed'
        elif tid in skipped:
            outcome[name] = 'skipped'
        elif tid in result.passed:
            outcome[name] = 'passed'
        else:
            outcome[name] = 'not_run'   # e.g. its class setup raised
    details = [[t.id(), tb[-800:]] for t, tb in result.failures + result.errors]
    print(json.dumps(dict(outcome=outcome, collection=collection, details=details)), flush=True)


def verdict(m, outcome):
    """Four classes (plus the control's clean and a residual mixed): detected: every expected test ran and failed by
    assertion and every other named test passed; broken: a named test was not run (import, syntax, collection or setup
    error); errored: an expected test ran but raised another exception; survived: an expected test passed; clean: the
    control's tests all passed; otherwise mixed."""
    if any(v == 'not_run' for v in outcome.values()):
        return 'broken'
    if not m['expect']:
        return 'clean' if all(v == 'passed' for v in outcome.values()) else 'mixed'
    expected = [outcome[t] for t in m['expect']]
    others = [v for t, v in outcome.items() if t not in m['expect']]
    if all(v == 'failed' for v in expected) and all(v == 'passed' for v in others):
        return 'detected'
    if any(v == 'errored' for v in expected):
        return 'errored'
    if any(v == 'passed' for v in expected):
        return 'survived'
    return 'mixed'


def run(m, *, timeout=1800):
    """Apply one break to a temporary copy of the source tree and run its tests there (one subprocess); the row."""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) / 'source'
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        line = []
        for edit in edits(m):
            line.append(f'{edit[0]}:{site_line(edit, work)}')
            path = work / edit[0]
            path.write_text(path.read_text().replace(edit[1], edit[2]))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(work / p) for p in ('src', '.', 'tests', 'scripts')))
        started = time.monotonic()
        p = subprocess.run([sys.executable, '-m', 'gpu_engine.table_gate_mutations', '--driver', *m['tests']], cwd=work,
                           env=env, capture_output=True, text=True, timeout=timeout)
    try:
        driven = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        driven = dict(outcome={t: 'not_run' for t in m['tests']}, collection={'driver': (p.stdout + p.stderr)[-1500:]},
                      details=[])
    return dict(id=m['id'], property=m['property'], change=m['change'], sites=line,
                expect=list(m['expect']), outcome=driven['outcome'], verdict=verdict(m, driven['outcome']),
                seconds=round(time.monotonic() - started, 1), collection=driven['collection'], details=driven['details'],
                gate_lines=[l for l in p.stderr.splitlines() if l.startswith('TABLE_GATE ')])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--out')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--driver', action='store_true', help='internal: run the named tests here and classify them')
    args = parser.parse_args(argv)
    if args.driver:
        drive(args.ids)
        return 0
    rows = []
    for m in MUTATIONS:
        if args.ids and m['id'] not in args.ids:
            continue
        rows.append(run(m, timeout=args.timeout))
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ('details', 'gate_lines')}, sort_keys=True), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=1, sort_keys=True) + '\n')
    totals = {}
    for r in rows:
        totals[r['verdict']] = totals.get(r['verdict'], 0) + 1
    print(json.dumps(dict(totals=totals), sort_keys=True), flush=True)
    return 0 if all(r['verdict'] in ('detected', 'clean') for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
