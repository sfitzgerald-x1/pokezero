"""Mutation evidence for the identity type checks of tests/test_gpu_engine_record_typing.py.

Each row reinstates one earlier, fail-open behaviour in production code: one exact source string (it must occur
exactly once) is rewritten in a FRESH copy of the source tree made for that row alone, and the row's named test is run
there in a child interpreter with PYTHONDONTWRITEBYTECODE=1 and its own PYTHONPYCACHEPREFIX, so no cached code of the
original or of another mutant can run. A child that outlives its timeout is recorded as BROKEN, never as a pass. Every
test and subtest outcome is classified with tests/_mutation_evidence.py: a row counts only when the named test fails
by its own assertions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tests'))

import _mutation_evidence as evidence  # noqa: E402

TEST_NAME = 'test_gpu_engine_record_typing.py'
T = 'tests.test_gpu_engine_record_typing.'
TIMEOUT_SECONDS = 900
# What a fresh tree holds: the production packages, and only the test files the named tests and the harness need.
TREE_DIRS = ('gpu_engine', 'src', 'schemas')
TREE_TEST_FILES = ('__init__.py', '_mutation_evidence.py', TEST_NAME)

# (row id, file, exact original text, rewrite, named test)
ROWS = (
    ('decoded row slot types compared by membership', 'gpu_engine/engine_sleep_blocked_callbacks.py',
     'any(type(dict.__getitem__(row,k))is c for c in t)for k,t',
     'type(dict.__getitem__(row,k))in t for k,t',
     T + 'DecodedRowTypingTests.test_a_mutable_list_whose_class_claims_bool_is_not_a_defrost_flag'),
    ('record digest primitives compared by equality', 'gpu_engine/pin_gate_receipt.py',
     '        if kind is str or kind is int or kind is bool:\n            return v\n',
     '        if kind in (str, int, bool):\n            return v\n',
     T + 'RecordDigestTypingTests.test_a_mutable_list_whose_class_claims_a_primitive_is_not_digested'),
    ('static ledger rule equality without its guard', 'gpu_engine/public_moves.py',
     '        sleep_talk_caller_extra(self)\n'
     '        if type(other) is not PressureLedgerRule:\n'
     '            return False\n'
     '        sleep_talk_caller_extra(other)\n'
     '        return tuple.__getitem__(self, 0) == tuple.__getitem__(other, 0)\n',
     '        return tuple.__eq__(self, other)\n',
     T + 'PressureLedgerRuleStaticKeyTests.test_a_plain_tuple_neither_equals_nor_hashes_like_a_rule'),
    ('decoded mapping keys not required to be exact str', 'gpu_engine/engine_status_residual_callbacks.py',
     'all(type(k)is str for k in dict.keys(value)) and ',
     '',
     T + 'StatusResidualDecodedTests.test_a_str_subclass_key_is_not_an_expected_key'),
)

_MUTATION_TEXT = r'''
import json, sys
spec = json.loads(sys.argv[1])
report = record_run(spec['tests'])
report['applied'] = spec['applied']
with open(spec['out'], 'w') as handle:
    json.dump(report, handle)
'''
_BOOTSTRAP = evidence.BOOTSTRAP_PREFIX + evidence.RECORDER + _MUTATION_TEXT
_TEST_TEXT = (REPO / 'tests' / TEST_NAME).read_text(encoding='utf-8')


def fresh_tree(scratch):
    """A new copy of the source tree for one run; nothing in it has been imported or compiled before."""
    root = Path(scratch) / 'tree'
    for name in TREE_DIRS:
        if (REPO / name).is_dir():
            shutil.copytree(REPO / name, root / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (root / 'tests').mkdir(parents=True)
    for name in TREE_TEST_FILES:
        shutil.copy2(REPO / 'tests' / name, root / 'tests' / name)
    return root


def _child_env(scratch, root):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPYCACHEPREFIX=str(Path(scratch) / 'pycache'),
               PYTHONPATH=os.pathsep.join([str(root), str(root / 'src')]))
    env.setdefault('JAX_PLATFORMS', 'cpu')
    return env


def _run_child(scratch, root, tests, applied):
    """Run the tests in a child; returns (report or None, output, timed_out)."""
    out = str(Path(scratch) / 'report.json')
    spec = dict(tests=list(tests), out=out, applied=applied)
    bootstrap = evidence.write_bootstrap(scratch, _BOOTSTRAP)
    try:
        process = subprocess.run([sys.executable, bootstrap, json.dumps(spec)], cwd=root, capture_output=True,
                                 text=True, env=_child_env(scratch, root), timeout=TIMEOUT_SECONDS)
        output = process.stdout + process.stderr
    except subprocess.TimeoutExpired as error:
        return None, str(error.stdout or '') + str(error.stderr or ''), True, bootstrap
    report = json.loads(Path(out).read_text(encoding='utf-8')) if Path(out).exists() else None
    return report, output, False, bootstrap


def run_row(row):
    """Run one row's named test against a fresh mutated tree; classify every failing record."""
    name, path, old, new, test = row
    original = (REPO / path).read_text(encoding='utf-8')
    if original.count(old) != 1:
        return dict(row=name, path=path, test=test, cls='BROKEN', findings=[dict(reason='text not found exactly once')])
    mutated = original.replace(old, new)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as scratch:
        root = fresh_tree(scratch)
        target = root / path
        target.write_text(mutated, encoding='utf-8')
        applied = [dict(path=path, old=old, new=new, tree=str(root),
                        written_sha256=evidence.sha256_text(target.read_text(encoding='utf-8')))]
        report, output, timed_out, bootstrap = _run_child(scratch, root, [test], applied)
        seconds = round(time.monotonic() - started, 1)
        if timed_out:
            return dict(row=name, path=path, test=test, cls='BROKEN', seconds=seconds,
                        findings=[dict(reason=f'timed out after {seconds}s running {test}')], output=output)
        if report is None:
            return dict(row=name, path=path, test=test, cls='BROKEN', findings=[dict(reason='no report')], output=output)
        mutant = evidence.Mutant(
            root=root, test_files=[root / 'tests' / TEST_NAME], helpers=(),
            sources={str(target): mutated, bootstrap: _BOOTSTRAP},
            written={str(target): evidence.written_spans(original, mutated)}, whole=[bootstrap],
        )
        site = evidence.Site(f'{path}:{name}', name, old.strip(),
                             dict(harness='record_typing', path=path, old=old, new=new,
                                  mutation=evidence.sha256_text(_MUTATION_TEXT)))
        cls, findings = evidence.classify(
            report, mutant, evidence.EMPTY, site,
            lambda t: evidence.function_source(_TEST_TEXT, '.'.join(t.split('.')[-2:])))
    return dict(row=name, path=path, test=test, cls=cls, findings=findings, report=report,
                seconds=seconds, original=old, rewrite=new)


def run_control(tests):
    """The named tests with no rewrite, in a fresh tree: every one must pass."""
    with tempfile.TemporaryDirectory() as scratch:
        root = fresh_tree(scratch)
        report, _output, timed_out, _bootstrap = _run_child(scratch, root, sorted(set(tests)), [dict(control=True)])
    if timed_out or report is None:
        return dict(records=[], run=0, loaded=False, timed_out=timed_out)
    return report


class RecordTypingMutationTests(unittest.TestCase):
    """Every row's reinstated fail-open behaviour makes its named test fail by the test's own assertions."""

    def test_named_tests_pass_unmutated(self):
        report = run_control([row[4] for row in ROWS])
        self.assertTrue(report.get('loaded'))
        self.assertEqual(report.get('run'), len({row[4] for row in ROWS}))
        self.assertEqual([r for r in report['records'] if r['outcome'] != 'PASS'], [])

    def test_every_row_is_detected(self):
        results = [run_row(row) for row in ROWS]
        path = os.environ.get('POKEZERO_RECORD_TYPING_MUTATION_REPORT')
        if path:
            Path(path).write_text(json.dumps(results, indent=1, default=str), encoding='utf-8')
        self.assertEqual(len(results), len(ROWS))
        self.assertEqual([(r['row'], r['cls']) for r in results if r['cls'] != 'DETECTED'], [])


if __name__ == '__main__':
    unittest.main()
