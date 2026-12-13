#!/usr/bin/env python3
"""Mutation table for scripts/check_declared_differences.py.

Each row disables one fail-closed rule — or re-introduces one deleted fail-open path — in
a temporary copy of ``scripts/check_declared_differences.py`` placed first on ``sys.path``
and runs ``tests.test_check_declared_differences`` in an isolated subprocess.

``m00-control`` runs the unbroken suite. A mutation is ``KILLED`` only when every expected
test in ``expect`` was collected, ran, and failed by assertion (not error/skip), and no
test errored or skipped. Outcomes are read from ``unittest.TestResult``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'scripts' / 'check_declared_differences.py'

B = 'tests.test_check_declared_differences.DeclaredDifferencesBehaviorTests.'
V = 'tests.test_check_declared_differences.VerdictCounterexampleRefusalTests.'
C = 'tests.test_check_declared_differences.CommandLineAndBoundaryTests.'

MUTATIONS = (
    # --- Deleted paths (re-introducing any deleted form must be killed) ---
    dict(
        id='m01-deleted-reduced-mode',
        rule='Deleted path: reduced modes / --mode flag must remain refused',
        old="    parser.add_argument('--declared', action=_StoreOnce, required=True)",
        new="    parser.add_argument('--mode', default='full')\n"
            "    parser.add_argument('--declared', action=_StoreOnce, required=True)",
        expect=(V + 'test_counterexample_reduced_modes_deleted_and_mode_flag_refused',),
    ),
    dict(
        id='m02-deleted-encoder-only-profile',
        rule='Deleted path: encoder-only encoding profile must remain refused',
        old="    if data['profile'] != ENCODING_PROFILE:\n"
            "        raise Refused(f'{source}: only profile={ENCODING_PROFILE!r} is admitted, got {data[\"profile\"]!r}')",
        new="    if data['profile'] not in (ENCODING_PROFILE, 'encoder-only'):\n"
            "        raise Refused(f'{source}: only profile={ENCODING_PROFILE!r} is admitted, got {data[\"profile\"]!r}')",
        extra=(
            "    _check_exact_keys(channels, ENCODING_CHANNELS, f'{source}: channels')",
            "    _check_exact_keys(channels, ENCODING_CHANNELS if data['profile'] == ENCODING_PROFILE else frozenset(('categorical_ids', 'numeric_features', 'structure')), f'{source}: channels')",
        ),
        expect=(V + 'test_counterexample_encoder_only_report_refused',),
    ),
    dict(
        id='m03-deleted-engine-structured-diff',
        rule='Deleted path: engine-tables structured dict alternative must remain refused',
        old="def _parse_engine_table_diff_item(item, loc):\n"
            "    if not isinstance(item, str):\n"
            "        raise Refused(f'{loc}: difference entry must be a native \"<path>: <detail>\" string')",
        new="def _parse_engine_table_diff_item(item, loc):\n"
            "    if isinstance(item, dict) and set(item) == {'path', 'kind', 'detail'}:\n"
            "        return item['path'], dict(item)\n"
            "    if not isinstance(item, str):\n"
            "        raise Refused(f'{loc}: difference entry must be a native \"<path>: <detail>\" string')",
        expect=(V + 'test_counterexample_engine_structured_diff_and_excess_count_refused',),
    ),
    dict(
        id='m04-deleted-random-play-leg',
        rule='Deleted path: random-play CLI options and code path must remain unreachable (exit 2)',
        old="    parser.add_argument('--json', action=_StoreOnce, dest='json_out')",
        new="    parser.add_argument('--random-play', default=None)\n"
            "    parser.add_argument('--json', action=_StoreOnce, dest='json_out')",
        expect=(V + 'test_counterexample_random_play_leg_deleted_and_options_refused',),
    ),

    # --- Hardened closed-schema and CLI checks ---
    dict(
        id='m05-engine-len-exceeds-entries',
        rule='Engine-tables len(differences) > entries_base must refuse',
        old="    if len(diffs) > entries_base:\n"
            "        raise Refused(f'{source}: len(differences)={len(diffs)} exceeds entries_base={entries_base}')",
        new="    if False and len(diffs) > entries_base:\n"
            "        raise Refused(f'{source}: len(differences)={len(diffs)} exceeds entries_base={entries_base}')",
        expect=(V + 'test_counterexample_engine_structured_diff_and_excess_count_refused',),
    ),
    dict(
        id='m06-census-closed-keys',
        rule='Encoding census.{a,b} must close to exact producer keys',
        old="        _check_exact_keys(cs, _CENSUS_SIDE_KEYS, f'{source}: census.{side}')",
        new="        if not isinstance(cs, dict): raise Refused('bad census')",
        expect=(V + 'test_counterexample_census_nested_extra_key_or_missing_key_refused',),
    ),
    dict(
        id='m07-k1-reconcile',
        rule='Table-gate K1 leaf/byte/differing counts must reconcile with report K1 leaves',
        old="    for k, want in k1_want.items():\n"
            "        if k1[k] != want:\n"
            "            raise Refused(f'{source}: k1.{k}={k1[k]} disagrees with report K1 leaves ({want})')",
        new="    for k, want in k1_want.items():\n"
            "        if False and k1[k] != want:\n"
            "            raise Refused(f'{source}: k1.{k}={k1[k]} disagrees with report K1 leaves ({want})')",
        expect=(V + 'test_counterexample_k1_leaf_count_99999_and_shape_kind_reconciliation_refused',),
    ),
    dict(
        id='m08-leaf-kinds-bytes-only',
        rule='Table-gate differing leaf kinds must equal ["bytes"]',
        old="        if kinds != ['bytes']:\n"
            "            raise Refused(f'{loc}: kinds must be [\"bytes\"], got {kinds!r}')",
        new="        if False and kinds != ['bytes']:\n"
            "            raise Refused(f'{loc}: kinds must be [\"bytes\"], got {kinds!r}')",
        expect=(V + 'test_counterexample_k1_leaf_count_99999_and_shape_kind_reconciliation_refused',),
    ),
    dict(
        id='m09-leaf-shape-reconcile',
        rule='Table-gate differing leaf shapes must reconcile with measured shapes',
        old="            if not isinstance(sv, list) or not all(_exact_pos_int(n) for n in sv) or sv != expected_shape:",
        new="            if not isinstance(sv, list) or not all(_exact_pos_int(n) for n in sv):",
        expect=(V + 'test_counterexample_k1_leaf_count_99999_and_shape_kind_reconciliation_refused',),
    ),
    dict(
        id='m10-repeated-cli-args',
        rule='Repeated CLI arguments must refuse',
        old="        if getattr(namespace, self.dest, None) is not None:\n"
            "            raise Refused(f'repeated CLI argument {option_string}')",
        new="        if False and getattr(namespace, self.dest, None) is not None:\n"
            "            raise Refused(f'repeated CLI argument {option_string}')",
        expect=(V + 'test_counterexample_repeated_cli_arguments_refused',),
    ),

    # --- Core fail-closed guards ---
    dict(
        id='m11-missing-leg',
        rule='All three legs mandatory: missing leg must refuse',
        old="    missing_legs = [leg for leg in SECTIONS if leg not in by_leg]\n"
            "    if missing_legs:\n"
            "        raise Refused('missing required leg(s): ' + ', '.join(missing_legs))",
        new="    active_legs = tuple(leg for leg in SECTIONS if leg in by_leg)",
        extra=(
            "    for leg in SECTIONS:\n"
            "        label, data, digest = by_leg[leg]",
            "    encoding_meta = dict(profile='complete', channels_compared=[])\n"
            "    for leg in active_legs:\n"
            "        label, data, digest = by_leg[leg]",
        ),
        expect=(V + 'test_missing_leg_refused',),
    ),
    dict(
        id='m12-duplicate-leg',
        rule='Duplicate leg rejected before matching',
        old="        if leg in by_leg:\n            raise Refused(f'duplicate report for leg {leg!r}')",
        new="        if False and leg in by_leg:\n            raise Refused(f'duplicate report for leg {leg!r}')",
        expect=(V + 'test_duplicate_leg_refused_before_matching',),
    ),
    dict(
        id='m13-unused-required',
        rule='Unused required declaration fails by default (exit 1)',
        old="    passed = (len(unnamed) == 0) and (len(unused_required) == 0)",
        new="    passed = (len(unnamed) == 0)",
        expect=(B + 'test_unused_required_declaration_fails_and_optional_passes_with_receipt',),
    ),
    dict(
        id='m14-optional-reason',
        rule='Per-entry optional=true requires non-empty optional_reason',
        old="            if opt:\n                raise Refused(f'{loc}: optional=true requires a non-empty optional_reason')",
        new="            if opt:\n                return True, ''",
        expect=(V + 'test_malformed_declared_list_and_optional_guards_refused',),
    ),
    dict(
        id='m15-closed-keys',
        rule='Closed schemas refuse unknown extra keys',
        old="    actual = set(mapping)\n    if actual != expected:",
        new="    actual = set(mapping)\n    if expected - actual:",
        expect=(V + 'test_table_gate_leaves_unclosed_unknown_keys_refused',
                V + 'test_contradictory_pricer_and_ordinary_forms_refused'),
    ),
    dict(
        id='m16-engine-uncapped',
        rule='Engine-tables comparison must declare uncapped=true',
        old="    if not uncapped:\n        raise Refused(f'{source}: uncapped must be true (constructor_worlds.tables_differences caps at 20 by default)')",
        new="    if False and not uncapped:\n        raise Refused(f'{source}: uncapped must be true (constructor_worlds.tables_differences caps at 20 by default)')",
        expect=(V + 'test_engine_tables_no_limit_or_truncated_evidence_refused',),
    ),
    dict(
        id='m17-engine-truncated',
        rule='Engine-tables comparison must refuse truncated=true',
        old="    if truncated:\n        raise Refused(f'{source}: comparison is truncated; unnamed differences may remain')",
        new="    if False and truncated:\n        raise Refused(f'{source}: comparison is truncated; unnamed differences may remain')",
        expect=(V + 'test_engine_tables_no_limit_or_truncated_evidence_refused',),
    ),
    dict(
        id='m18-engine-limit',
        rule='Engine-tables limit <= entries_base must refuse',
        old="        if limit <= entries_base or len(diffs) >= limit:\n            raise Refused(f'{source}: limit ({limit}) does not prove uncapped coverage over {entries_base} entries')",
        new="        if False and (limit <= entries_base or len(diffs) >= limit):\n            raise Refused(f'{source}: limit ({limit}) does not prove uncapped coverage over {entries_base} entries')",
        expect=(V + 'test_engine_tables_no_limit_or_truncated_evidence_refused',),
    ),
    dict(
        id='m19-engine-structure-differs',
        rule='Engine-tables "structure differs" early break must refuse',
        old="    if detail.startswith('structure differs'):\n        raise Refused(f'{loc}: structure break stops tables_differences early; later leaves were not compared')",
        new="    if False and detail.startswith('structure differs'):\n        raise Refused(f'{loc}: structure break stops tables_differences early; later leaves were not compared')",
        expect=(V + 'test_engine_tables_structure_differs_refused',),
    ),
    dict(
        id='m20-engine-one-side-only',
        rule='Engine-tables "present on one side only" must refuse',
        old="    if detail.startswith('present on one side only'):\n        raise Refused(f'{loc}: present-on-one-side-only reports only the first extra leaf')",
        new="    if False and detail.startswith('present on one side only'):\n        raise Refused(f'{loc}: present-on-one-side-only reports only the first extra leaf')",
        expect=(V + 'test_engine_tables_present_on_one_side_only_refused',),
    ),
    dict(
        id='m21-engine-unequal-lengths',
        rule='Engine-tables entries_base != entries_head must refuse',
        old="    if entries_base != entries_head:\n        raise Refused(f'{source}: unequal table lengths ({entries_base} vs {entries_head})')",
        new="    if False and entries_base != entries_head:\n        raise Refused(f'{source}: unequal table lengths ({entries_base} vs {entries_head})')",
        expect=(V + 'test_engine_tables_unequal_lengths_refused',),
    ),
    dict(
        id='m22-engine-digest-mismatch',
        rule='Engine-tables unequal digest beside empty differences must refuse',
        old="    if (base_digest == head_digest) is not equal:\n        raise Refused(f'{source}: base_digest/head_digest equality ({base_digest == head_digest}) disagrees with equal={equal!r}')",
        new="    if False and (base_digest == head_digest) is not equal:\n        raise Refused(f'{source}: base_digest/head_digest equality ({base_digest == head_digest}) disagrees with equal={equal!r}')",
        expect=(V + 'test_engine_tables_unequal_digest_beside_empty_list_refused',),
    ),
    dict(
        id='m23-nonfinite-overflow',
        rule='Overflowing JSON floats such as 1e999 must refuse',
        old="            parse_float=_parse_finite_float,",
        new="            parse_float=float,",
        expect=(V + 'test_nonfinite_overflow_1e999_refused',),
    ),
    dict(
        id='m24-exact-bool',
        rule='Booleans compared strictly by type (truncated: 1 must refuse)',
        old="def _exact_bool(value):\n    return type(value) is bool",
        new="def _exact_bool(value):\n    return isinstance(value, (bool, int))",
        expect=(V + 'test_engine_tables_truncated_int_one_refused',),
    ),
    dict(
        id='m25-duplicate-observed-leaf',
        rule='Duplicate observed table-gate leaves must refuse',
        old="        if key in seen:\n            raise Refused(f'{loc}: duplicate differing leaf {family}:{path}')",
        new="        if False and key in seen:\n            raise Refused(f'{loc}: duplicate differing leaf {family}:{path}')",
        expect=(V + 'test_duplicate_observed_table_leaves_refused',),
    ),
    dict(
        id='m26-zeroed-digests',
        rule='Receipt digests must be real SHA-256 of input files, never zeros',
        old="    digest = hashlib.sha256(raw).hexdigest()",
        new="    digest = '0' * 64",
        expect=(C + 'test_receipt_digests_match_actual_file_sha256',),
    ),
    dict(
        id='m27-write-exclusive-trunc',
        rule='write_exclusive uses O_CREAT|O_EXCL, never O_TRUNC',
        old="        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)",
        new="        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)",
        expect=(C + 'test_write_exclusive_refuses_existing_file_without_truncating',),
    ),
    dict(
        id='m28-unnamed-difference',
        rule='Unnamed difference must fail (exit 1)',
        old="    passed = (len(unnamed) == 0) and (len(unused_required) == 0)",
        new="    passed = (len(unused_required) == 0)",
        expect=(B + 'test_table_gate_leaves_unnamed_fails_and_named_passes',),
    ),
)

_RUNNER = r"""
import json, sys, unittest
sys.path.insert(0, sys.argv[1])
loader = unittest.TestLoader()
suite = loader.loadTestsFromName('tests.test_check_declared_differences')
filtered = unittest.TestSuite()
def walk(s):
    for t in s:
        if isinstance(t, unittest.TestSuite):
            walk(t)
        elif not t.id().endswith('.test_mutation_table_sites_are_unique'):
            filtered.addTest(t)
walk(suite)
res = unittest.TestResult()
filtered.run(res)
print(json.dumps({
    'run': res.testsRun,
    'failures': sorted({t.id().split(' ', 1)[0] for t, _ in res.failures}),
    'errors': [[t.id().split(' ', 1)[0], tb.splitlines()[-1]] for t, tb in res.errors],
    'skipped': sorted({t.id().split(' ', 1)[0] for t, _ in res.skipped}),
}))
"""


def _run_suite(stage_dir: Path):
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
    env['PYTHONPATH'] = os.pathsep.join([str(stage_dir), str(ROOT)])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, '-B', '-c', _RUNNER, str(stage_dir)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=60)
    elapsed = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0 or not proc.stdout.strip():
        return dict(status='BROKEN', elapsed=elapsed, stderr=proc.stderr[-1000:])
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    data['elapsed'] = elapsed
    return data


def run_table(selected=None):
    source = TARGET.read_text(encoding='utf-8')
    source_sha = hashlib.sha256(source.encode('utf-8')).hexdigest()
    rows = []

    with tempfile.TemporaryDirectory(prefix='diffscript-mut-ctrl-') as tmp:
        (Path(tmp) / TARGET.name).write_text(source, encoding='utf-8')
        ctrl = _run_suite(Path(tmp))
    ctrl_ok = (ctrl.get('status') != 'BROKEN' and ctrl['run'] > 0
               and not ctrl['failures'] and not ctrl['errors'] and not ctrl['skipped'])
    rows.append(dict(id='m00-control', rule='Unbroken suite passes completely',
                     status='PASS' if ctrl_ok else 'BROKEN', **ctrl))

    for mut in MUTATIONS:
        if selected and mut['id'] not in selected:
            continue
        pairs = [(mut['old'], mut['new'])]
        if 'extra' in mut:
            pairs.append(mut['extra'])
        if any(source.count(o) != 1 for o, _ in pairs):
            rows.append(dict(id=mut['id'], rule=mut['rule'], status='BROKEN',
                             detail='site count mismatch'))
            continue
        mutated = source
        for o, n in pairs:
            mutated = mutated.replace(o, n, 1)
        with tempfile.TemporaryDirectory(prefix=f"diffscript-mut-{mut['id']}-") as tmp:
            (Path(tmp) / TARGET.name).write_text(mutated, encoding='utf-8')
            outcome = _run_suite(Path(tmp))
        if outcome.get('status') == 'BROKEN':
            rows.append(dict(id=mut['id'], rule=mut['rule'], expect=list(mut['expect']), **outcome))
            continue
        failed_set = set(outcome['failures'])
        expect_set = set(mut['expect'])
        if outcome['errors'] or outcome['skipped']:
            status = 'ERRORED'
        elif expect_set <= failed_set:
            status = 'KILLED'
        else:
            status = 'SURVIVED'
        rows.append(dict(
            id=mut['id'],
            rule=mut['rule'],
            status=status,
            expect=list(mut['expect']),
            failed_by_assertion=outcome['failures'],
            errors=outcome['errors'],
            skipped=outcome['skipped'],
            run=outcome['run'],
            elapsed=outcome['elapsed'],
        ))

    ok = (rows[0]['status'] == 'PASS'
          and all(r['status'] == 'KILLED' for r in rows[1:]))
    return dict(
        schema='pokezero.declared-differences-mutations.v1',
        target=str(TARGET.relative_to(ROOT)),
        target_sha256=source_sha,
        all_killed=ok,
        total_mutations=len(rows) - 1,
        killed=sum(1 for r in rows[1:] if r['status'] == 'KILLED'),
        survived=sum(1 for r in rows[1:] if r['status'] == 'SURVIVED'),
        errored=sum(1 for r in rows[1:] if r['status'] in ('ERRORED', 'BROKEN')),
        rows=rows,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='write JSON mutation report to this path')
    parser.add_argument('ids', nargs='*', help='optional mutation IDs to run')
    args = parser.parse_args(argv)
    report = run_table(set(args.ids) if args.ids else None)
    for row in report['rows']:
        print(f"{row['status']:8s} {row['id']:38s} ({row.get('elapsed', 0):.2f}s) {row['rule']}")
    print(f"\nSummary: {report['killed']}/{report['total_mutations']} killed, "
          f"{report['survived']} survived, {report['errored']} errored/broken.")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0 if report['all_killed'] else 1


if __name__ == '__main__':
    sys.exit(main())
