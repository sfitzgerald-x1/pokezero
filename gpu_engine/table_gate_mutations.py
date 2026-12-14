"""Mutation table of the table identity gate: each property the gate claims, a deliberate break of it, and the test
that must then fail. ``python -m gpu_engine.table_gate_mutations [--out REPORT.json] [IDS...]`` applies each break to a
temporary copy of the source tree (one subprocess per break) and runs its tests there; ``m0-control`` runs them unbroken.
A break is detected only when each of its expected tests (``expect``) was collected, ran and failed by assertion, and
its other tests passed; an import, collection or setup error makes the row broken, and an expected test that raises
instead of failing makes it errored. Outcomes are read from the test results, not the exit code. Every failing test
and subtest is kept IN FULL (``details``): its outcome, the class, message and traceback frames (file:line) of each
exception in its chain (``__cause__``/``__context__``), and the whole formatted traceback; collection and driver
failures are kept in full too; nothing is sliced. A failure whose exception indicates a broken mutant (SUSPECT: a
syntax, indentation, import or name error, or an AttributeError raised from a mutated file) makes the row ``suspect``,
to be classified by hand, never counted as detected. Needs what the tests need (the pinned Showdown checkout and node).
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
import traceback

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
    C + 'test_profiles_cover_the_whole_encoder_output', K + 'test_diagnose_measures_but_never_exits_0',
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
JOB = 'gpu_engine/table_gate_job.py'
V, A, S, JC = ('tests.test_table_gate.' + c + '.' for c in ('VerdictTests', 'AdversaryTests', 'SupervisorTests',
                                                           'JobCommandLineTests'))
V_OK, V_QUAL, V_FILES, V_R1, V_TAG, V_SWAP, V_R2, V_EQUAL, V_R3, V_ORDER, V_RUNTIME, V_DEVICE, V_R5, V_CPU_REUSE, V_R6, \
    V_R7, V_ACTOR, V_SEQUENCE, V_CACHE = (V + t for t in (
        'test_a_job_gives_its_verdict_and_a_receipt_bound_to_its_manifest_and_files',
        'test_only_gpu_replay_evidence_qualifies', 'test_the_verdict_requires_exactly_the_recording_and_the_three_files',
        'test_r1_a_file_that_is_not_the_recorded_encoding_refuses', 'test_r1_a_file_without_its_roles_tag_refuses',
        'test_r1_head_files_swapped_refuse', 'test_r2_a_child_on_another_tree_or_gate_refuses',
        'test_equal_base_and_head_trees_are_admitted', 'test_r3_every_encoding_must_be_of_the_measured_recording',
        'test_r4_the_launches_must_be_ordered', 'test_r4_every_runtime_field_must_be_equal',
        'test_r4_and_r7_a_child_given_another_device_refuses',
        'test_r5_head_2_must_run_head_1s_compiled_programs_from_the_cache',
        'test_r5_cache_reuse_not_observable_on_cpu_is_recorded_not_shown_and_refused_on_gpu',
        'test_r6_a_non_identical_self_comparison_refuses', 'test_r7_base_on_another_runtime_refuses',
        'test_base_of_another_actor_refuses', 'test_the_refusals_come_in_order',
        'test_the_cache_must_be_the_jobs_fresh_one_and_every_child_must_succeed'))
P1, P2, P3, P4, P5, P6, P7, P8, P_ONE = (V + t for t in (
    'test_probe_1_two_base_encodings_as_the_head_control_refuse',
    'test_probe_2_a_control_of_other_coordinates_and_floats_with_the_same_row_count_refuses',
    'test_probe_3_a_receipt_with_base_and_head_swapped_refuses', 'test_probe_4_base_supplied_twice_refuses',
    'test_probe_5_both_sides_replaced_identically_refuses', 'test_probe_6_no_in_memory_encoding_is_admitted',
    'test_probe_7_another_nonce_carries_no_receipt_and_the_environment_is_not_read',
    'test_probe_8_malformed_records_refuse_at_load', 'test_one_interpreter_probe_one_launch_cannot_be_both_head_runs'))
V_RECHECK, V_IMMUTABLE, V_OMITTED = (V + t for t in (
    'test_check_receipt_recomputes_everything_from_the_files', 'test_records_are_immutable_values',
    'test_constructors_refuse_an_omitted_or_unknown_field'))
ADVERSARY, A_METHODS = A + 'test_every_public_callable_refuses_every_malformed_record', \
    A + 'test_records_define_no_public_method_or_property_of_their_own'
S_RUN, S_FIXTURE, S_MEASURE, S_FAILED, S_ARGS = (S + t for t in (
    'test_each_role_is_its_own_launched_process_and_the_job_gives_a_verdict',
    'test_fixture_mode_measures_the_fixture_and_the_verdict_holds_it_to_the_pins', 'test_a_child_measures_its_runtime_and_compiles',
    'test_no_manifest_from_a_failed_or_unproven_child', 'test_trees_without_the_supervisors_gate_and_bad_arguments_refuse'))
JC_CODES = JC + 'test_verdict_and_check_receipt_exit_codes'
V_REC_ALTERED, V_REC_RECOMPUTED, V_SHA, V_EQ = (V + t for t in (
    'test_r1_a_recording_altered_under_its_retained_digest_refuses', 'test_r3_the_recording_is_recomputed_from_its_bytes',
    'test_sha_fields_are_exactly_64_lowercase_hex', 'test_equality_and_hashing_check_both_records_first'))
A_CLASSIFIED = A + 'test_every_public_callable_is_classified'
V_RECOMPUTED = V + 'test_r3_every_child_must_have_recomputed_the_recordings_logical_digest'
DRIVER = 'tests.test_table_gate.MutationDriverTests.'
V_FALLBACK, V_UNOBSERVED = (V + t for t in ('test_r5_a_failed_compile_identity_measurement_never_qualifies',
                                            'test_r5_an_unobserved_first_head_refuses'))
V_GPU_MISS = V + 'test_r5_a_head_2_miss_on_gpu_evidence_refuses'
D_FULL, D_SUSPECT = DRIVER + 'test_every_failure_is_kept_in_full', DRIVER + 'test_a_broken_mutant_is_suspect_never_detected'
SELF_FILE = 'gpu_engine/table_gate_mutations.py'
DIAGNOSE = K + 'test_diagnose_measures_but_never_exits_0'
ALL = ALL + (V_OK, V_QUAL, V_FILES, V_R1, V_TAG, V_SWAP, V_R2, V_EQUAL, V_R3, V_ORDER, V_RUNTIME, V_DEVICE, V_R5,
             V_CPU_REUSE, V_R6, V_R7, V_ACTOR, V_SEQUENCE, V_CACHE, P1, P2, P3, P4, P5, P6, P7, P8, P_ONE, V_RECHECK,
             V_IMMUTABLE, V_OMITTED, ADVERSARY, A_METHODS, S_RUN, S_FIXTURE, S_MEASURE, S_FAILED, S_ARGS, JC_CODES,
             V_REC_ALTERED, V_REC_RECOMPUTED, V_SHA, V_EQ, A_CLASSIFIED, V_RECOMPUTED, D_FULL, D_SUSPECT, V_FALLBACK,
             V_UNOBSERVED, V_GPU_MISS)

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
         old="    argv = sys.argv[1:] if argv is None else list(argv)\n    if argv[:1] in (['supervise'], ['verdict'], ['check-receipt']):",
         new="    argv = sys.argv[1:] if argv is None else list(argv)\n    from gpu_engine import table_gate  # noqa: F401\n    if argv[:1] in (['supervise'], ['verdict'], ['check-receipt']):",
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
         old="    text = json.dumps(envelope_doc, indent=1, sort_keys=True) + '\\n'\n",
         new="    text = json.dumps(envelope_doc, indent=1, sort_keys=True) + '\\n'\n    if out is not None:\n        write_exclusive(out, text)\n        out = None\n",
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
    # The supervised job (table_gate_job): each refusal of the verdict, the receipt check, the records' validator
    # checklist, the loaders and the supervisor, broken in turn.
    dict(id='m76-file-digest-unchecked', property='R1: every file is the encoding the supervisor recorded for its role',
         change='the file digest check removed', file=JOB,
         old="        if hashlib.sha256(data[role]).hexdigest() != kids[role].encoding:\n            raise Refused(f'{role}: the file is not the encoding",
         new="        if False:\n            raise Refused(f'{role}: the file is not the encoding",
         tests=(V_R1, P3, P4, P5, V_SWAP), expect=(V_R1, P3, P4, P5, V_SWAP)),
    dict(id='m77-launch-tag-unchecked', property="R1: every file carries its role's per-launch tag",
         change='the tag check removed', file=JOB,
         old="        if _tag_of(data[role]) != kids[role].tag:", new="        if False:",
         tests=(V_TAG,), expect=(V_TAG,)),
    dict(id='m78-tree-unchecked', property="R2: each child ran on the tree the manifest names for its role",
         change='the tree check removed', file=JOB,
         old="        if kids[role].tree != (m.base_tree if role == 'base' else m.head_tree):", new="        if False:",
         tests=(V_R2, V_SEQUENCE), expect=(V_R2, V_SEQUENCE)),
    dict(id='m79-gate-unchecked', property="R2: each child ran the job's gate implementation",
         change='the gate check removed', file=JOB,
         old="        if kids[role].gate != m.gate:", new="        if False:", tests=(V_R2,), expect=(V_R2,)),
    dict(id='m80-recording-unchecked', property="R3: every encoding is of the recording the supervisor measured (kind, logical digest)",
         change='the kind and states_from check removed', file=JOB,
         old="        if header.get('kind') != KINDS[m.mode] or header.get('states_from') != m.recording_digest:",
         new="        if False:", tests=(V_R3,), expect=(V_R3,)),
    dict(id='m81-decision-count-unchecked', property="R3: every encoding has the recording's decision count",
         change='the decision count check removed', file=JOB,
         old="        if n != m.decisions:", new="        if False:", tests=(V_R3,), expect=(V_R3,)),
    dict(id='m82-coordinates-unchecked', property="R3: every encoding has the recording's ordered decision coordinates",
         change='the coordinate digest check removed', file=JOB,
         old="        if coordinates != m.coordinates:", new="        if False:", tests=(V_R3, P2), expect=(V_R3, P2)),
    dict(id='m83-launch-order-unchecked', property='R4: base, then head-1, then head-2, none overlapping (one launch is not two)',
         change='the launch order check removed', file=JOB,
         old="    if not (base.exited_ns <= h1.launched_ns and h1.exited_ns <= h2.launched_ns):", new="    if False:",
         tests=(V_ORDER, P_ONE, V_SEQUENCE), expect=(V_ORDER, P_ONE, V_SEQUENCE)),
    dict(id='m84-head-runtime-unchecked', property="R4: the head's two runs have equal runtimes",
         change='the runtime equality check removed', file=JOB,
         old="    if h1.runtime != h2.runtime:", new="    if False:", tests=(V_RUNTIME,), expect=(V_RUNTIME,)),
    dict(id='m85-compile-keys-unchecked', property="R5: head-2 requested head-1's compile keys, in order",
         change='the compile key check removed', file=JOB,
         old="    if [c[0] for c in h2.compiles] != [c[0] for c in h1.compiles]:", new="    if False:",
         tests=(V_R5, V_SEQUENCE), expect=(V_R5, V_SEQUENCE)),
    dict(id='m86-module-digests-unchecked', property="R5: head-2's lowered programs are head-1's (identical lowered program)",
         change='the module digest check removed', file=JOB,
         old="    if [c[1] for c in h2.compiles] != [c[1] for c in h1.compiles]:", new="    if False:",
         tests=(V_R5,), expect=(V_R5,)),
    dict(id='m87-cache-miss-accepted', property='R5: every compile head-2 requested was a persistent-cache hit (cache hit)',
         change='the hit count check removed', file=JOB,
         old="        if hits != len(h2.compiles):", new="        if False:", tests=(V_R5, V_GPU_MISS, V_CPU_REUSE),
         expect=(V_R5, V_GPU_MISS)),
    dict(id='m88-gpu-reuse-not-required', property='R5: on GPU evidence, cache reuse must be shown, never assumed',
         change='unobservable reuse accepted for GPU evidence too', file=JOB,
         old="    if observed or m.evidence[:3] == 'gpu':", new="    if observed:", tests=(V_CPU_REUSE,), expect=(V_CPU_REUSE,)),
    dict(id='m89-self-comparison-skipped', property="R6: head-1 against head-2 is byte-identical before base is measured",
         change='the self-comparison result ignored', file=JOB,
         old="    if not control.identical:\n        raise Refused(f\"the head's self-comparison",
         new="    if False:\n        raise Refused(f\"the head's self-comparison",
         tests=(V_R6, P2, V_SEQUENCE), expect=(V_R6, P2, V_SEQUENCE)),
    dict(id='m90-base-runtime-unchecked', property="R7: base ran on the head's device and runtime",
         change='the base device and runtime check removed', file=JOB,
         old="    if (base.gpu_uuid, base.visible_devices) != (h1.gpu_uuid, h1.visible_devices) or base.runtime != h1.runtime:   # R7",
         new="    if False:   # R7", tests=(V_R7, V_SEQUENCE), expect=(V_R7, V_SEQUENCE)),
    dict(id='m91-check-receipt-trusts-the-summary', property='check_receipt recomputes the digests and comparisons from the files',
         change='check_receipt no longer recomputes the verdict', file=JOB,
         old="    _, again = verdict(m, files)\n    if again != r:", new="    again = r\n    if again != r:",
         tests=(V_RECHECK, P3, P4, P5), expect=(V_RECHECK, P3, P4, P5)),
    dict(id='m92-receipt-manifest-unbound', property="a receipt is checked only against its own manifest's digest",
         change='the manifest digest check removed', file=JOB,
         old="    if digest(m) != r.manifest:", new="    if False:", tests=(V_RECHECK, P7), expect=(V_RECHECK, P7)),
    dict(id='m93-record-subclass-admitted', property='rule 1: a record is exactly its class (a subclass refuses)',
         change='type(v) is cls replaced by isinstance', file=JOB,
         old="    if type(v) is not cls:\n        raise Refused(f'{what}: not a {cls.__name__}",
         new="    if not isinstance(v, cls):\n        raise Refused(f'{what}: not a {cls.__name__}",
         tests=(ADVERSARY, V_IMMUTABLE), expect=(ADVERSARY,)),
    dict(id='m94-record-length-unchecked', property='rule 2: a record has exactly its fields (an over-long or short instance refuses)',
         change='the length check removed', file=JOB,
         old="    if len(v) != len(cls._fields):", new="    if False:", tests=(ADVERSARY, V_IMMUTABLE), expect=(ADVERSARY, V_IMMUTABLE)),
    dict(id='m95-field-types-loose', property='rule 3: every field is exactly its primitive type (a bool is not an int)',
         change='exact field types replaced by isinstance', file=JOB,
         old="        elif type(value) is not want:", new="        elif not isinstance(value, want):",
         tests=(ADVERSARY, P8), expect=(ADVERSARY, P8)),
    dict(id='m96-loader-admits-unknown-keys', property='the loaders require exactly the record\'s keys',
         change='unknown keys admitted by the loader', file=JOB,
         old="    if type(data) is not dict or set(data) != set(cls._fields):\n        keys = sorted(data)",
         new="    if type(data) is not dict or not set(cls._fields) <= set(data):\n        keys = sorted(data)",
         tests=(P8,), expect=(P8,)),
    dict(id='m97-duplicate-json-keys-admitted', property='the loaders refuse duplicate JSON keys',
         change='duplicate keys admitted (last wins)', file=JOB,
         old="data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_keys,",
         new="data = json.loads(raw.decode('utf-8'), object_pairs_hook=dict,", tests=(P8,), expect=(P8,)),
    dict(id='m98-supervisor-trusts-any-pid', property='the supervisor admits only a measurement from the process it launched',
         change='the reported pid check removed', file=JOB,
         old="or reported['pid'] != process.pid:", new="or False:", tests=(S_FAILED,), expect=(S_FAILED,)),
    dict(id='m99-tree-not-rehashed', property="the supervisor refuses a child that changed its tree",
         change='the tree re-hash after exit removed', file=JOB,
         old="        if tree_digest(tree) != before:\n            raise Refused(f'{role}: its tree changed while it ran')",
         new="        if False:\n            raise Refused(f'{role}: its tree changed while it ran')", tests=(S_FAILED,), expect=(S_FAILED,)),
    dict(id='m100-alias-admitted', property='each output is a regular file of its own (no link, no alias)',
         change='the link count check removed', file=JOB,
         old="    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:", new="    if not stat.S_ISREG(info.st_mode):",
         tests=(S_FAILED,), expect=(S_FAILED,)),
    dict(id='m101-child-cache-unverified', property="every child ran with the job's own compile cache, enabled, keeping every entry",
         change="the children's measured cache settings unchecked", file=JOB,
         old="        if (r.cache_enabled, r.compile_cache, r.cache_min_compile_secs, r.cache_min_entry_bytes, r.xla_caches) != (",
         new="        if False and (r.cache_enabled, r.compile_cache, r.cache_min_compile_secs, r.cache_min_entry_bytes, r.xla_caches) != (",
         tests=(V_CACHE, V_RUNTIME), expect=(V_CACHE, V_RUNTIME)),
    dict(id='m102-stale-cache-admitted', property='the compile cache was empty at the start of the job',
         change='the empty-at-start check removed', file=JOB,
         old="    if not v.cache.empty_at_start:", new="    if False:", tests=(V_CACHE,), expect=(V_CACHE,)),
    dict(id='m103-environment-unbounded', property="the children's environment is the fixed set (nothing else inherited)",
         change='variables outside the fixed set admitted', file=JOB,
         old="    if unknown:\n        raise Refused(f'{what}: variables outside the fixed set",
         new="    if False:\n        raise Refused(f'{what}: variables outside the fixed set", tests=(V_CACHE,), expect=(V_CACHE,)),
    dict(id='m104-device-unverified', property="the device a child measured is the physical GPU the supervisor gave it",
         change="the child's measured device uuid unchecked", file=JOB,
         old="    if v.runtime.visible_devices != v.visible_devices or v.runtime.device_uuid != v.gpu_uuid:",
         new="    if v.runtime.visible_devices != v.visible_devices:", tests=(V_RUNTIME,), expect=(V_RUNTIME,)),
    dict(id='m105-diagnose-exits-0', property='diagnose is never read as a pass (exit 4 identical, never 0)',
         change='diagnose exits 0 when identical', file=WORLD,
         old="DIAGNOSE_IDENTICAL, DIAGNOSE_DIFFERENT = 4, 5", new="DIAGNOSE_IDENTICAL, DIAGNOSE_DIFFERENT = 0, 5",
         tests=(DIAGNOSE,), expect=(DIAGNOSE,)),
    dict(id='m106-evidence-class-unbound', property='the evidence class is the job\'s (CPU evidence cannot be read as GPU qualification)',
         change='the evidence class check removed', file=JOB,
         old="    if v.evidence not in EVIDENCE or v.evidence != f'{\"gpu\" if gpu else \"cpu\"}-{v.mode}':",
         new="    if v.evidence not in EVIDENCE:", tests=(V_QUAL,), expect=(V_QUAL,)),
    dict(id='m107-qualifying-unbound', property='only gpu-replay evidence is qualifying in a receipt',
         change='the qualifying check removed', file=JOB,
         old="    if v.evidence not in EVIDENCE or v.qualifying != (v.evidence == QUALIFYING):",
         new="    if v.evidence not in EVIDENCE:", tests=(V_QUAL,), expect=(V_QUAL,)),
    dict(id='m108-tags-not-distinct', property='the three per-launch tags are distinct',
         change='the distinct-tags check removed', file=JOB,
         old="    if len(set(tags)) != len(tags):", new="    if False:", tests=(V_CACHE,), expect=(V_CACHE,)),
    dict(id='m109-verdict-command-exits-0-on-difference', property='the verdict command exits 3 on a difference',
         change='VERDICT_DIFFERENT is 0', file=WORLD,
         old="VERDICT_IDENTICAL, VERDICT_DIFFERENT = 0, 3", new="VERDICT_IDENTICAL, VERDICT_DIFFERENT = 0, 0",
         tests=(JC_CODES,), expect=(JC_CODES,)),
    dict(id='m110-type-by-membership', property='rule 9: field types are checked by identity (a list whose class equals tuple refuses)',
         change="the field and row-tuple type checks by membership in (want,) instead of identity",
         edits=((JOB, "        elif type(value) is not want:", "        elif type(value) not in (want,):"),
                (JOB, "    if type(value) is not tuple:\n        raise Refused(f'{what}: not a tuple')",
                 "    if type(value) not in (tuple,):\n        raise Refused(f'{what}: not a tuple')")),
         tests=(ADVERSARY,), expect=(ADVERSARY,)),
    dict(id='m111-equality-unvalidated', property='rule 9: == and != check both records first',
         change='__eq__ compares without checking', file=JOB,
         old="        check(self, f'{cls.__name__} (left of ==)')\n        check(other, f'{cls.__name__} (right of ==)')\n",
         new="", tests=(V_EQ, ADVERSARY), expect=(V_EQ, ADVERSARY)),
    dict(id='m112-hash-unvalidated', property='rule 9: hash checks the record first',
         change='__hash__ hashes without checking', file=JOB,
         old="        check(self, f'{cls.__name__} (hashed)')\n", new="",
         tests=(V_EQ, ADVERSARY), expect=(V_EQ, ADVERSARY)),
    dict(id='m113-recording-file-unchecked', property='rule 8, R1: the recording given is the one the supervisor measured',
         change='the recording digest check removed', file=JOB,
         old="    if hashlib.sha256(data['recording']).hexdigest() != m.recording_file:", new="    if False:",
         tests=(V_REC_ALTERED,), expect=(V_REC_ALTERED,)),
    dict(id='m114-recording-claims-trusted', property="rule 8, R3: the recording's decisions, coordinates and logical digest are recomputed from its bytes",
         change="the manifest's recording claims trusted", file=JOB,
         old="    if (decisions, coordinates, logical) != (m.decisions, m.coordinates, m.recording_digest):",
         new="    if False:", tests=(V_REC_RECOMPUTED,), expect=(V_REC_RECOMPUTED,)),
    dict(id='m115-sha-syntax-loose', property='rule 9: every embedded sha is exactly 64 lower-case hex characters',
         change='the hex alphabet check removed (length only)', file=JOB,
         old="    return len(value) == n and set(value) <= HEX", new="    return len(value) == n",
         tests=(V_SHA,), expect=(V_SHA,)),
    dict(id='m116-unclassified-callable', property='rule 8: every public callable of the module is classified for the adversary test',
         change='a new public callable that takes a manifest, unclassified', file=JOB,
         old="def check_receipt(r: Receipt, m: Manifest, files: dict) -> Receipt:",
         new="def manifest_nonce(m):\n    return m.nonce\n\n\ndef check_receipt(r: Receipt, m: Manifest, files: dict) -> Receipt:",
         tests=(A_CLASSIFIED, ADVERSARY), expect=(A_CLASSIFIED, ADVERSARY)),
    dict(id='m117-fixture-pins-trusted', property="rule 8b, R3: in fixture mode the recording is held to this gate implementation's registered pins",
         change='the fixture pin check removed', file=JOB,
         old="        if _stored_digest(data['recording']) != pins['fixture_sha256']:", new="        if False:",
         tests=(S_FIXTURE,), expect=(S_FIXTURE,)),
    dict(id='m118-recomputation-absent-admitted', property="R3: a child that did not recompute the recording's logical digest cannot pass",
         change='the absent-recomputation refusal removed', file=JOB,
         old="        if kids[role].recording == ABSENT:", new="        if False:", tests=(V_RECOMPUTED,), expect=(V_RECOMPUTED,)),
    dict(id='m119-other-recomputation-admitted', property="R3: every child recomputed the logical digest the recording states",
         change='the recomputed-digest equality check removed', file=JOB,
         old="        if kids[role].recording != m.recording_digest:", new="        if False:", tests=(V_RECOMPUTED,), expect=(V_RECOMPUTED,)),
    dict(id='m122-ne-through-self', property='rule 9b: __ne__ calls the defining class\'s own __eq__, never the receiver\'s',
         change='__ne__ dispatches through self.__eq__', file=JOB,
         old="        return not __eq__(self, other)", new="        return not self.__eq__(other)",
         tests=(ADVERSARY,), expect=(ADVERSARY,)),
    dict(id='m123-fallback-identity-admitted', property='R5: only measured compile identities (real keys and module digests) qualify',
         change='the compile identity check admits any key, digest and outcome', file=JOB,
         old="        if CACHE_KEY.fullmatch(key) is None or not _hex(module) or module == '0' * 64 or outcome not in OUTCOMES:",
         new="        if False:", tests=(V_FALLBACK,), expect=(V_FALLBACK,)),
    dict(id='m124-unobserved-first-head-admitted', property="R5: every head-1 compile is observed in the job cache when the cache is observable",
         change="the head-1 observation check removed", file=JOB,
         old="        if unobserved:\n            raise Refused(f\"head-1's compiles were not observed",
         new="        if False:\n            raise Refused(f\"head-1's compiles were not observed",
         tests=(V_UNOBSERVED, V_CPU_REUSE), expect=(V_UNOBSERVED, V_CPU_REUSE)),
    dict(id='m120-traceback-truncated', property='the driver keeps every failure in full (no traceback slicing)',
         change="the formatted traceback sliced to its last 800 characters", file=SELF_FILE,
         old="    return dict(exceptions=chain, traceback=''.join(traceback.format_exception(" "exc_type, value, tb)), suspect=suspect)",
         new="    return dict(exceptions=chain, traceback=''.join(traceback.format_exception(" "exc_type, value, tb))[-800:], suspect=suspect)",
         tests=(D_FULL,), expect=(D_FULL,)),
    dict(id='m121-broken-mutant-counted-detected', property='a failure that indicates a broken mutant is suspect, never detected',
         change='the suspect class removed from the verdict', file=SELF_FILE,
         old="    if any(t in suspect for t in outcome) or any(any(t.endswith('.' + s.rsplit('.', 1)[-1]) " "for s in suspect) for t in outcome):",
         new="    if False:", tests=(D_SUSPECT,), expect=(D_SUSPECT,)),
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


SUSPECT = ('SyntaxError', 'IndentationError', 'TabError', 'ImportError', 'ModuleNotFoundError', 'NameError',
           'UnboundLocalError')
MUTATED_ENV = 'TABLE_GATE_MUTATED'


def exception_record(err, mutated=()):
    """One failing test's exception, IN FULL: each exception in the chain (class, message, every traceback frame as
    file, line and function, and how it links to the previous one), the whole formatted traceback, and whether it
    indicates a broken mutant (SUSPECT, or an AttributeError raised in a mutated file)."""
    exc_type, value, tb = err
    chain, seen, link, e = [], set(), 'raised', value
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        frames = [dict(file=f.filename, line=f.lineno, function=f.name)
                  for f in traceback.extract_tb(tb if e is value else e.__traceback__)]
        chain.append(dict(type=f'{type(e).__module__}.{type(e).__qualname__}', message=str(e), link=link, frames=frames))
        if e.__cause__ is not None:
            e, link = e.__cause__, 'cause'
        elif e.__context__ is not None and not e.__suppress_context__:
            e, link = e.__context__, 'context'
        else:
            e = None
    suspect = any(c['type'].rsplit('.', 1)[-1] in SUSPECT for c in chain) or any(
        c['type'].rsplit('.', 1)[-1] == 'AttributeError' and c['frames']
        and any(c['frames'][-1]['file'].replace(os.sep, '/').endswith(f) for f in mutated) for c in chain)
    return dict(exceptions=chain, traceback=''.join(traceback.format_exception(exc_type, value, tb)), suspect=suspect)


def classify(suite, names, collection, mutated=()):
    """Run ``suite`` and classify each named test by its result, not the exit code: passed, failed (an assertion
    failed), errored (the test raised another exception), skipped, or not_run (not collected, or its class setup
    failed); ``details`` keeps every failing test and subtest in full (``exception_record``)."""
    import unittest

    def flat(s):
        for t in s:
            yield from (flat(t) if isinstance(t, unittest.TestSuite) else (t,))
    collected = {t.id(): t for t in flat(suite) if type(t).__name__ not in ('_FailedTest', 'ModuleImportFailure')}
    records = []

    def record(test, subtest, kind, err):
        records.append(dict(test=getattr(test, 'test_case', test).id() if subtest is None else test.id(),
                            subtest=None if subtest is None else str(subtest), kind=kind, **exception_record(err, mutated)))

    class Result(unittest.TestResult):
        def __init__(self):
            super().__init__()
            self.passed = []

        def addSuccess(self, test):
            super().addSuccess(test)
            self.passed.append(test.id())

        def addFailure(self, test, err):
            super().addFailure(test, err)
            record(test, None, 'failure', err)

        def addError(self, test, err):
            super().addError(test, err)
            record(test, None, 'error', err)

        def addSubTest(self, test, subtest, err):
            super().addSubTest(test, subtest, err)
            if err is not None:
                record(test, subtest, 'failure' if issubclass(err[0], test.failureException) else 'error', err)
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
    suspect = sorted({r['test'] for r in records if r['suspect']})
    return dict(outcome=outcome, collection=collection, details=records, suspect=suspect)


def drive(names):
    """Load the named tests in this process and classify them (``classify``); printed as one JSON line."""
    import unittest
    loader = unittest.TestLoader()
    suite, collection = unittest.TestSuite(), {}
    for name in names:
        try:
            suite.addTests(loader.loadTestsFromName(name))
        except Exception as error:  # noqa: BLE001 - a collection error is a result, kept in full
            collection[name] = dict(type=f'{type(error).__module__}.{type(error).__qualname__}',
                                    traceback=''.join(traceback.format_exception(error)))
    mutated = tuple(json.loads(os.environ.get(MUTATED_ENV, '[]')))
    print(json.dumps(classify(suite, names, collection, mutated)), flush=True)


def verdict(m, outcome, suspect=()):
    """Four classes (plus suspect, the control's clean and a residual mixed): broken: a named test was not run (import,
    syntax, collection or setup error); suspect: a named test's failure indicates a broken mutant (``SUSPECT``), to be
    classified by hand, never counted as detected; detected: every expected test ran and failed by assertion and every
    other named test passed; errored: an expected test ran but raised another exception; survived: an expected test
    passed; clean: the control's tests all passed; otherwise mixed."""
    if any(v == 'not_run' for v in outcome.values()):
        return 'broken'
    if any(t in suspect for t in outcome) or any(any(t.endswith('.' + s.rsplit('.', 1)[-1]) for s in suspect) for t in outcome):
        return 'suspect'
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
        env[MUTATED_ENV] = json.dumps(sorted({edit[0] for edit in edits(m)}))
        started = time.monotonic()
        p = subprocess.run([sys.executable, '-m', 'gpu_engine.table_gate_mutations', '--driver', *m['tests']], cwd=work,
                           env=env, capture_output=True, text=True, timeout=timeout)
    try:
        driven = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):   # the driver itself failed: its whole output is kept
        driven = dict(outcome={t: 'not_run' for t in m['tests']}, details=[], suspect=[],
                      collection={'driver': dict(type='driver failure', exit=p.returncode, stdout=p.stdout, stderr=p.stderr)})
    return dict(id=m['id'], property=m['property'], change=m['change'], sites=line,
                expect=list(m['expect']), outcome=driven['outcome'],
                verdict=verdict(m, driven['outcome'], driven.get('suspect', ())),
                seconds=round(time.monotonic() - started, 1), collection=driven['collection'], details=driven['details'],
                suspect=driven.get('suspect', []), gate_lines=[l for l in p.stderr.splitlines() if l.startswith('TABLE_GATE ')])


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
