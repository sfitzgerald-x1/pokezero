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
    failed = {t.id() for t, _ in result.failures}
    errored = {t.id() for t, _ in result.errors}
    skipped = {t.id() for t, _ in result.skipped}
    outcome = {}
    for name in names:
        tid = next((i for i in collected if i == name or i.endswith('.' + name.split('.', 1)[-1])), None)
        if name in collection or tid is None:
            outcome[name] = 'not_run'
        elif tid in failed:
            outcome[name] = 'failed'
        elif tid in errored:
            outcome[name] = 'errored'
        elif tid in skipped:
            outcome[name] = 'skipped'
        elif tid in result.passed:
            outcome[name] = 'passed'
        else:
            outcome[name] = 'not_run'   # e.g. its class setup raised
    details = [[t.id(), tb[-800:]] for t, tb in result.failures + result.errors]
    print(json.dumps(dict(outcome=outcome, collection=collection, details=details)), flush=True)


def verdict(m, outcome):
    """detected: every expected test failed by assertion and every other named test passed; clean: the control's tests
    all passed; broken: a named test was not run (collection or setup error); errored: an expected test raised rather
    than failed; survived: an expected test passed; otherwise mixed."""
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
        line = None
        if m.get('file'):
            line = site_line(m, work)
            path = work / m['file']
            path.write_text(path.read_text().replace(m['old'], m['new']))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(work / p) for p in ('src', '.', 'tests', 'scripts')))
        started = time.monotonic()
        p = subprocess.run([sys.executable, '-m', 'gpu_engine.table_gate_mutations', '--driver', *m['tests']], cwd=work,
                           env=env, capture_output=True, text=True, timeout=timeout)
    try:
        driven = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        driven = dict(outcome={t: 'not_run' for t in m['tests']}, collection={'driver': (p.stdout + p.stderr)[-1500:]},
                      details=[])
    return dict(id=m['id'], property=m['property'], change=m['change'], file=m.get('file'), line=line,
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
    return 0 if all(r['verdict'] in ('detected', 'clean') for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
