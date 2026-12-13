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
TR = 'tests.test_table_gate.TriggerTests.'
FAILS = tuple(L + t for t in ('test_fail_one_k1_prior_lane', 'test_fail_one_species_pool_mask_bit',
                              'test_fail_one_calculator_class_table_entry',
                              'test_fail_one_category_vocabulary_row_and_the_actor_sees_it'))
SELF, ORACLE, FIXTURE = (L + 'test_self_gate_is_byte_identical_in_every_channel',
                         L + 'test_oracles_direct_encoder_calculator_actor_and_pinned_digest', L + 'test_fixture_is_the_pinned_games')
DISJOINT, MEASURED = L + 'test_bundles_share_no_array', L + 'test_full_gate_rule_matches_the_measured_reads'
FLIP, ZERO = C + 'test_every_field_one_flipped_byte_is_found_counted_and_located', C + 'test_negative_zero_is_a_difference'
CLASSIFIED = R + 'test_every_belief_table_field_is_classified'
STEP = 'tests.test_table_gate_full.TableGateRuleStepTests.test_full_gate_rule_matches_the_engine_step'
TABLES = 'gpu_engine/table_gate_tables.py'
P = 'tests.test_table_gate.TablesProfileTests.'
T_SELF, T_BYTE, T_REMOVED, T_DTYPE, T_PADDING, T_VACUOUS = (P + t for t in (
    'test_two_interpreters_build_identical_tables', 'test_one_byte_in_one_leaf_is_found', 'test_one_leaf_removed_is_refused',
    'test_a_dtype_changed_with_the_same_bytes_is_found', 'test_a_padding_row_changed_is_found',
    'test_vacuous_comparisons_are_refused'))
T_SCALAR, T_RANKS, T_OMIT_FOLD, T_OMIT_CALC, T_SIX, T_ZERO, V_PRESSURE = (P + t for t in (
    'test_a_scalar_against_a_one_element_vector_differs', 'test_the_dump_keeps_the_production_shapes',
    'test_symmetric_omission_of_a_fold_read_field_is_refused', 'test_symmetric_omission_of_a_calculator_field_is_refused',
    'test_six_leaves_on_both_sides_are_refused', 'test_zero_byte_and_zero_length_species_axes_are_refused',
    'test_the_pressure_constant_needs_the_full_gate_by_value'))
OPENED = R + 'test_the_build_measurement_counts_only_files_opened'
CLOSURE_SYNTH, P_PRESSURE, EXACT, CROSS, V_UNIT, MANIFEST_T = (R + t for t in (
    'test_the_closure_follows_nested_relative_and_submodule_imports', 'test_the_pressure_constant_needs_the_full_gate_by_path',
    'test_path_rule_is_the_roots_less_prefixes_and_exact_exemptions', 'test_the_cross_check_refuses_what_the_closure_misses',
    'test_the_value_rule_requires_the_full_gate_for_fold_read_and_unclassified_leaves',
    'test_the_manifest_is_versioned_and_classified_by_the_rule'))
SHADOW, EXEMPT_SOUND, V_REPORT, K1_TOTAL = (R + t for t in (
    'test_a_package_shadowing_a_module_is_in_the_closure', 'test_the_exempt_list_is_sound_and_a_stale_entry_refuses',
    'test_the_value_rule_admits_only_a_valid_report', 'test_the_k1_total_is_checked'))
T_NEW, T_REMOVED_FILE, T_RENAMED, T_OUTSIDE, T_TREES_DIFF, T_OTHER_TREES, T_VACUOUS_REPORT, T_STALE, T_TAMPER = (TR + t for t in (
    'test_a_new_file_under_a_root_requires_the_full_gate', 'test_a_removed_file_requires_the_full_gate',
    'test_a_renamed_file_counts_as_a_removal_and_an_addition', 'test_changes_outside_the_roots_and_exempt_files_do_not',
    'test_the_diff_is_of_the_two_trees_not_the_merge_base', 'test_a_report_on_other_trees_refuses',
    'test_a_vacuous_report_refuses', 'test_a_stale_exemption_refuses', 'test_a_materialised_tree_is_verified_file_by_file'))
T_ASSUME, T_SKIP, T_GITLINK, T_GITMODULES, T_CROSS, T_BUILD_WRITES, T_BASE_ONLY, T_HEAD_ONLY, T_CLI = (TR + t for t in (
    'test_an_assume_unchanged_edit_cannot_reach_leg_1', 'test_a_skip_worktree_edit_cannot_reach_leg_1',
    'test_a_changed_gitlink_requires_the_full_gate_under_both_ignore_settings', 'test_a_gitmodules_change_requires_the_full_gate',
    'test_the_diff_agrees_with_the_tree_listings', 'test_a_build_that_changes_its_tree_refuses',
    'test_a_base_only_tree_mismatch_refuses', 'test_a_head_only_tree_mismatch_refuses',
    'test_the_command_takes_two_commit_ids_and_nothing_else'))
ABSENT, CHANNEL, ROWS, COORDS, EMPTY, HEADER = (K + t for t in (
    'test_refuses_absent_arrays', 'test_refuses_a_missing_channel_or_field', 'test_refuses_a_row_count_other_than_the_state_count',
    'test_refuses_duplicate_or_malformed_coordinates', 'test_refuses_zero_states',
    'test_refuses_headers_that_do_not_name_the_same_states_and_actor'))
ALL = (FIXTURE, MEASURED, L + 'test_mutation_table_sites_are_unique', ORACLE, DISJOINT, SELF) + FAILS + (
    FLIP, ZERO, C + 'test_identical_needs_a_measurement', C + 'test_encoder_only_profile_takes_the_observation_alone',
    C + 'test_profiles_cover_the_whole_encoder_output', K + 'test_compare_measures_valid_encodings',
    ABSENT, CHANNEL, ROWS, COORDS, EMPTY, HEADER, CLASSIFIED, R + 'test_a_new_field_fails_closed',
    R + 'test_a_removed_classification_fails_closed', R + 'test_a_contradicted_classification_is_refused',
    CLOSURE_SYNTH, P_PRESSURE, EXACT, CROSS, V_UNIT, MANIFEST_T, OPENED, STEP,
    T_SELF, T_BYTE, T_REMOVED, T_DTYPE, T_PADDING, T_VACUOUS, T_SCALAR, T_RANKS, T_OMIT_FOLD, T_OMIT_CALC, T_SIX, T_ZERO,
    V_PRESSURE, SHADOW, EXEMPT_SOUND, V_REPORT, K1_TOTAL, T_NEW, T_REMOVED_FILE, T_RENAMED, T_OUTSIDE, T_TREES_DIFF,
    T_OTHER_TREES, T_VACUOUS_REPORT, T_STALE, T_TAMPER, T_ASSUME, T_SKIP, T_GITLINK, T_GITMODULES, T_CROSS, T_BUILD_WRITES,
    T_BASE_ONLY, T_HEAD_ONLY, T_CLI, TR + 'test_a_stored_report_carries_its_folder_trees')
CALC, ROW = FAILS[2], FAILS[3]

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
    dict(id='m8-field-unclassified', property='the rule classifies every belief-table field (review: entries removed from the trigger lists)',
         change='source_move_evidence removed from the field classification',
         file=RULE, old="    'source_move_evidence': (FOLD, ''),\n", new='',
         tests=(CLASSIFIED, MEASURED, MANIFEST_T), expect=(CLASSIFIED, MEASURED, MANIFEST_T)),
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
    dict(id='m15-trace-outside-closure-admitted', property='every file a measured run executes or reads table data in is in the static closure (the trace cross-checks the closure)',
         change='the cross-check of traced files against the closure removed',
         file=RULE, old='        elif path not in closure and path not in GATE_FILES:', new='        elif False:',
         tests=(CROSS,), expect=(CROSS,)),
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
    dict(id='m25-value-rule-removed', property='the VALUE rule: a differing fold-read or unclassified leaf requires the full gate',
         change='the VALUE rule looks at no differing leaf', file=RULE,
         old="    for d in report['differing']:\n        family, path = d['family'], d['path']",
         new="    for d in ():\n        family, path = d['family'], d['path']",
         tests=(V_UNIT, V_PRESSURE), expect=(V_UNIT, V_PRESSURE)),
    dict(id='m26-closure-nested-edge-dropped', property='the (now advisory) closure follows imports nested in functions',
         change='only top-level import statements are followed', file=RULE,
         old='    for node in ast.walk(ast.parse(tree.read(path), filename=path)):',
         new='    for node in ast.parse(tree.read(path), filename=path).body:',
         tests=(CLOSURE_SYNTH,), expect=(CLOSURE_SYNTH,)),
    dict(id='m27-closure-relative-edge-dropped', property='the (now advisory) closure follows relative imports',
         change='relative imports are skipped', file=RULE,
         old="            base = node.module or ''\n            if node.level:",
         new="            base = node.module or ''\n            if node.level:\n                continue\n            if node.level:",
         tests=(CLOSURE_SYNTH, P_PRESSURE), expect=(CLOSURE_SYNTH, P_PRESSURE)),
    dict(id='m28-exempt-list-permissive', property='the PATH rule exempts exactly the listed files',
         change='an exemption exempts every file in its folder', file=RULE,
         old='    return path in exempt\n',
         new="    return path.rpartition('/')[0] in {e.rpartition('/')[0] for e in exempt}\n",
         tests=(P_PRESSURE, EXACT), expect=(P_PRESSURE, EXACT)),
    dict(id='m29-build-opens-non-files', property='the build measurement counts only regular files it opens as build data',
         change='every path the build tries to open is counted (missing files and folders included)', file=RULE,
         old="isinstance(args[0], (str, bytes, os.PathLike)) and os.path.isfile(args[0]):",
         new="isinstance(args[0], (str, bytes, os.PathLike)):",
         tests=(OPENED,), expect=(OPENED,)),
    # The third review: the coarse PATH rule, the changed paths of the two trees, and a strictly valid report.
    dict(id='m30-package-shadow-resolved-to-module', property='the advisory closure holds both files of a package that shadows a module',
         change='a name resolves to name.py alone when it exists (the precedence the review found inverted)', file=RULE,
         old="    return [candidate for candidate in (base + '/__init__.py', base + '.py') if tree.exists(candidate)]",
         new="    return [candidate for candidate in (base + '.py', base + '/__init__.py') if tree.exists(candidate)][:1]",
         tests=(SHADOW, CLOSURE_SYNTH), expect=(SHADOW,)),
    dict(id='m31-measured-import-outside-closure-admitted', property='the cross-check fails when a measured first-party import lies outside the closure',
         change='the check of measured imports against the closure removed', file=RULE,
         old='        elif first_party(path) and path not in closure and path not in GATE_FILES:', new='        elif False:',
         tests=(SHADOW, CROSS), expect=(SHADOW, CROSS)),
    dict(id='m32-new-file-ignored', property='a new file or package under a root requires the full gate',
         change='added paths dropped from the changed paths', file=RULE,
         old="'--ignore-submodules=none', base_tree, head_tree)", new="'--ignore-submodules=none', '--diff-filter=a', base_tree, head_tree)",
         tests=(T_NEW, T_OUTSIDE), expect=(T_NEW,)),
    dict(id='m33-rename-collapsed', property='a renamed file is the removal of its old path and the addition of its new one',
         change='rename detection on, and a rename read as its new path only',
         edits=((RULE, "'diff-tree', '-r', '--no-renames', '-z',", "'diff-tree', '-r', '--find-renames', '-z',"),
                (RULE, "        if status not in ('A', 'D', 'M', 'T'):\n            raise Refused(f'git diff-tree: unexpected status",
                 "        if status[:1] == 'R':\n            found.append(('A', tokens[k + 2], old_mode, new_mode))\n            k += 3\n"
                 "            continue\n        if status not in ('A', 'D', 'M', 'T'):\n            raise Refused(f'git diff-tree: unexpected status")),
         tests=(T_RENAMED, T_NEW), expect=(T_RENAMED,)),
    dict(id='m34-removed-file-ignored', property='a removed file under a root requires the full gate',
         change='removed paths dropped from the changed paths', file=RULE,
         old="'--ignore-submodules=none', base_tree, head_tree)", new="'--ignore-submodules=none', '--diff-filter=d', base_tree, head_tree)",
         tests=(T_REMOVED_FILE, T_NEW), expect=(T_REMOVED_FILE,)),
    dict(id='m35-stale-exemption-admitted', property='an exempt entry whose file no longer exists refuses',
         change='the existence check of exempt entries removed', file=RULE,
         old="        if not exists(path):\n            problems.append(f'{path}: exempt, but no such file",
         new="        if False:\n            problems.append(f'{path}: exempt, but no such file",
         tests=(EXEMPT_SOUND, T_STALE), expect=(EXEMPT_SOUND, T_STALE)),
    dict(id='m36-vacuous-report-admitted', property='the report is internally consistent (the assertion on the report the gate has just produced, and on a stored one)',
         change='the consistency check accepts anything', file=RULE,
         old='    from gpu_engine.table_gate_tables import FAMILIES, is_k1\n    if not isinstance(report, dict):',
         new='    from gpu_engine.table_gate_tables import FAMILIES, is_k1\n    return []\n    if not isinstance(report, dict):',
         tests=(V_REPORT, K1_TOTAL, T_VACUOUS_REPORT, T_OUTSIDE), expect=(V_REPORT, K1_TOTAL, T_VACUOUS_REPORT)),
    dict(id='m37-report-trees-unchecked', property='a stored report on other trees than its commits\' refuses at its consumer',
         change='the consumer\'s comparison of the stored report\'s trees with the trees re-derived from its commits removed', file=RULE,
         old="    same_trees(report.get('trees'), derived, 'the stored report')", new='    pass',
         tests=(T_OTHER_TREES, T_BASE_ONLY, T_HEAD_ONLY, T_OUTSIDE), expect=(T_OTHER_TREES, T_BASE_ONLY, T_HEAD_ONLY)),
    dict(id='m38-merge-base-diff', property='the changed paths are those of the two trees leg 1 compares, not of the merge base',
         change='the changed paths taken from the merge base to the head (the review\'s finding)', file=RULE,
         old="    changed = changed_paths(repo, trees['base'], trees['head'])",
         new="    changed = changed_paths(repo, _git(repo, 'merge-base', base, head).decode().strip(), trees['head'])",
         tests=(T_TREES_DIFF, T_OUTSIDE), expect=(T_TREES_DIFF,)),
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
                (RULE, '            if _blob_id(data) != oid:', '            if False:')),
         tests=(T_SKIP, T_ASSUME, T_TAMPER), expect=(T_SKIP, T_ASSUME, T_TAMPER)),
    dict(id='m41-gitlink-ignore-honoured', property='a changed gitlink is a changed path whatever git\'s submodule-ignore settings say (ignore = all)',
         change='the diff without the submodule overrides (command line and -c), and without the cross-check against the listings', edits=(
             (RULE, "    out = _git(repo, '-c', 'diff.ignoreSubmodules=none', 'diff-tree', '-r', '--no-renames', '-z',\n"
                    "               '--ignore-submodules=none', base_tree, head_tree)",
              "    out = _git(repo, 'diff-tree', '-r', '--no-renames', '-z',\n               base_tree, head_tree)"),
             (RULE, "    check_changed(found, tree_listing(repo, base_tree), tree_listing(repo, head_tree))\n    return found",
              '    return found')),
         tests=(T_GITLINK,), expect=(T_GITLINK,)),
    dict(id='m42-gitlink-records-dropped', property='a changed gitlink is a changed path (ignore = none)',
         change='gitlink entries dropped from the diff and from the tree listings', edits=(
             (RULE, '        found.append((status, tokens[k + 1], old_mode, new_mode))\n        k += 2',
              '        if GITLINK not in (old_mode, new_mode):\n            found.append((status, tokens[k + 1], old_mode, new_mode))\n        k += 2'),
             (RULE, '            listing[path] = (mode, kind, oid)',
              '            if mode != GITLINK:\n                listing[path] = (mode, kind, oid)')),
         tests=(T_GITLINK,), expect=(T_GITLINK,)),
    dict(id='m43-gitmodules-not-a-root', property='a change to .gitmodules requires the full gate',
         change='.gitmodules removed from the engine roots', file=RULE,
         old="    '.gitmodules': 'the submodule settings: where each submodule (third_party/foul-play) comes from, and whether git '\n"
             "                   'ignores its changes',\n",
         new='',
         tests=(T_GITMODULES, EXACT), expect=(T_GITMODULES, EXACT)),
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
    dict(id='m46-diff-cross-check-removed', property='the diff of the two tree objects is cross-checked against their listings',
         change='the cross-check removed', file=RULE,
         old="    check_changed(found, tree_listing(repo, base_tree), tree_listing(repo, head_tree))\n", new='',
         tests=(T_CROSS, T_NEW), expect=(T_CROSS,)),
    dict(id='m47-k1-total-unchecked', property='the K1 family\'s differing bytes equal the sum over the K1 leaves (the review\'s surviving mutation)',
         change='the K1 differing-byte total no longer checked', file=RULE,
         old="),\n                differing_bytes=sum(d['differing_bytes'] for d in differing if is_k1(d['family'], d['path'])))",
         new='))',
         tests=(K1_TOTAL, V_REPORT), expect=(K1_TOTAL,)),
    dict(id='m48-tree-unchecked-after-build', property='both materialised trees are verified again after leg 1\'s build',
         change='the verification after the build removed', file=RULE,
         old='        for side in SIDES:\n            verify_tree(listings[side], folders[side])\n', new='',
         tests=(T_BUILD_WRITES,), expect=(T_BUILD_WRITES,)),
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
