"""Mutation table of the table identity gate: each property the gate claims, a deliberate break of it, and the test
that must then fail. ``python -m gpu_engine.table_gate_mutations [--out REPORT.json] [IDS...]`` applies each break to a
temporary copy of the source tree (one subprocess per break) and runs its tests there; ``m0-control`` runs them unbroken.
A row passes when exactly its expected tests fail (``expect``) and the others pass. Needs what the tests need (the
pinned Showdown checkout and node).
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
L = 'tests.test_table_gate.TableGateTests.'
FAILS = tuple(L + t for t in ('test_fail_one_k1_prior_lane', 'test_fail_one_species_pool_mask_bit',
                              'test_fail_one_calculator_class_table_entry',
                              'test_fail_one_category_vocabulary_row_and_the_actor_sees_it'))
ALL = (L + 'test_fixture_is_the_pinned_games', L + 'test_full_gate_rule_names_real_files_and_fields_the_step_reads',
       L + 'test_mutation_table_sites_are_unique',
       L + 'test_oracles_direct_encoder_and_pinned_digest', L + 'test_self_gate_is_byte_identical_in_every_channel') + FAILS
SELF, ORACLE, FIXTURE = (L + 'test_self_gate_is_byte_identical_in_every_channel', L + 'test_oracles_direct_encoder_and_pinned_digest',
                         L + 'test_fixture_is_the_pinned_games')
CALC, ROW = FAILS[2], FAILS[3]

MUTATIONS = (
    dict(id='m0-control', property='the tests pass unbroken', change='no mutation', tests=ALL, expect=()),
    dict(id='m1-counter-zeroed', property='the gate counts differing bytes', change='differing-byte counter returns 0', file=GATE,
         old='return x.size, int(np.count_nonzero(x != y)), unequal',
         new='return x.size, 0, unequal',
         tests=FAILS, expect=FAILS),
    dict(id='m2-shape-compare', property='the gate compares bytes, not shapes', change='byte comparison replaced by a shape comparison', file=GATE,
         old='    unequal = _bits(a) != _bits(b)\n    return x.size, int(np.count_nonzero(x != y)), unequal',
         new='    unequal = np.zeros(a.shape, bool)\n    return x.size, int(np.count_nonzero(np.asarray(x.shape) != np.asarray(y.shape))), unequal',
         tests=FAILS, expect=FAILS),
    dict(id='m3-same-state', property='the stored states are distinct decision states', change='the stored states come back as the first state repeated N times', file=GATE,
         old='    return Snapshot(steps, requested, states, publics), identity',
         new='    return Snapshot(steps, np.repeat(requested[:1], len(steps), 0), [states[0]] * len(steps), [publics[0]] * len(steps)), identity',
         tests=(FIXTURE,), expect=(FIXTURE,)),
    dict(id='m4-actor-skipped', property='the actor outputs are compared', change='actor-forward channels skipped in the comparison', file=GATE,
         old='    if a.outputs is not None:\n        for name in OUTPUT_FIELDS:',
         new='    if False:\n        for name in OUTPUT_FIELDS:',
         tests=(SELF, ROW), expect=(SELF, ROW)),
    dict(id='m5-calc-skipped', property='the calculator features are compared', change='calculator channel skipped in the comparison', file=GATE,
         old='    if a.calc is not None:\n        if set(a.calc) != set(b.calc):',
         new='    if False:\n        if set(a.calc) != set(b.calc):',
         tests=(SELF, CALC), expect=(SELF, CALC)),
    dict(id='m6-wrong-observer', property='the gate encodes as the production encoder does (independent oracle)', change="gate encodes seat 0's view for both seats (the same in both bundles)", file=GATE,
         old='views = [encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,',
         new='views = [encoder.encode(state, trackers.readout(public, j.full(b, 0, j.int32)), tables,',
         tests=(ORACLE, SELF), expect=(ORACLE,)),
)


def site_line(m, root=ROOT):
    """The 1-based line of a break's site; refuses unless the site occurs exactly once."""
    text = (root / m['file']).read_text()
    if text.count(m['old']) != 1:
        raise ValueError(m['id'] + ': the site of the break is not unique')
    return text[:text.index(m['old'])].count('\n') + 1


def _status(output, test):
    cls, name = test.rsplit('.', 1)
    for verdict in ('ok', 'FAIL', 'ERROR', 'skipped'):
        if f'{name} ({test}) ... {verdict}' in output or f'{name} ({cls}) ... {verdict}' in output:
            return verdict
    for verdict in ('FAIL', 'ERROR'):
        if f'{verdict}: {name} (' in output:
            return verdict
    return 'ERROR' if 'setUpClass' in output else 'unknown'


def run(m, *, timeout=1800):
    """Apply one break to a temporary copy of the source tree and run its tests there; the row's outcome."""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) / 'source'
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        line = None
        if m.get('file'):
            line = site_line(m, work)
            path = work / m['file']
            path.write_text(path.read_text().replace(m['old'], m['new']))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(work / p) for p in ('src', '.', 'tests', 'scripts')))
        started = time.monotonic()
        p = subprocess.run([sys.executable, '-m', 'unittest', '-v', *m['tests']], cwd=work, env=env, capture_output=True,
                           text=True, timeout=timeout)
        output = p.stdout + p.stderr
    status = {t: _status(output, t) for t in m['tests']}
    failed = {t for t, s in status.items() if s in ('FAIL', 'ERROR')}
    return dict(id=m['id'], property=m['property'], change=m['change'], file=m.get('file'), line=line,
                expect=list(m['expect']), status=status, caught=failed == set(m['expect']),
                seconds=round(time.monotonic() - started, 1), gate_lines=[l for l in output.splitlines() if l.startswith('TABLE_GATE ')],
                tail=output[-3000:])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--out')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args(argv)
    rows = []
    for m in MUTATIONS:
        if args.ids and m['id'] not in args.ids:
            continue
        rows.append(run(m, timeout=args.timeout))
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ('tail', 'gate_lines')}, sort_keys=True), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=1, sort_keys=True) + '\n')
    return 0 if all(r['caught'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
