"""The mutation-evidence recorder and classifier (tests/_mutation_evidence.py), tested on a small module in a scratch
directory: each mutant runs its tests in a fresh interpreter through ``RECORDER`` and is classified by ``classify``."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import _mutation_evidence as evidence

TOY = textwrap.dedent('''
    LIMIT = 0


    def admit(x):
        if type(x) is not int or x < LIMIT:
            raise ValueError('an exact int is required')
        return x + 1


    def total(xs):
        return sum(admit(x) for x in xs)
''')

TOY_TESTS = textwrap.dedent('''
    import unittest
    import toy


    class Refusals(unittest.TestCase):
        def assertRefuses(self, error, message, call, *args):
            try:
                call(*args)
            except Exception as error_raised:
                raised = error_raised
            else:
                self.fail('did not raise')
            try:
                self.assertIsInstance(raised, error, repr(raised))
                self.assertIn(message, str(raised))
            except AssertionError as failure:
                raise failure from raised

        def test_refusal_by_assertion(self):
            self.assertEqual(toy.admit(1), 2)   # control
            self.assertRefuses(ValueError, 'exact int', toy.admit, 'a')

        def test_refusal_reached_downstream(self):
            self.assertEqual(toy.total([1, 2]), 5)   # control
            with self.assertRaises(ValueError):
                toy.total(['a'])

        def test_three_subtests(self):
            for value in ('a', 1.5, None):
                with self.subTest(value=repr(value)):
                    self.assertRefuses(ValueError, 'exact int', toy.admit, value)
''')

DRIVER = '''
import json, sys
report = record_run(sys.argv[2:])
report['applied'] = True
with open(sys.argv[1], 'w') as handle:
    json.dump(report, handle)
'''

TESTS = ['test_toy.Refusals.test_refusal_by_assertion', 'test_toy.Refusals.test_refusal_reached_downstream',
         'test_toy.Refusals.test_three_subtests']


def mutate(old, new, tests=TESTS, reviewed=None):
    """Apply one edit to the toy module, run the tests in a fresh interpreter and classify the report."""
    with tempfile.TemporaryDirectory() as root:
        root = Path(root).resolve()
        text = TOY.replace(old, new) if old else TOY
        if old:
            assert TOY.count(old) == 1, old
        (root / 'toy.py').write_text(text)
        (root / 'test_toy.py').write_text(TOY_TESTS)
        toy = str((root / 'toy.py').resolve())
        spans = {}
        if old:   # a one-line edit: the inserted columns of the edited line
            number = text[:text.index(new)].count('\n') + 1
            spans[number] = evidence.inserted_span(TOY.splitlines()[number - 1], text.splitlines()[number - 1])

        def written(filename, line, column=None, end_column=None):
            return (str(Path(filename).resolve()) == toy and line in spans
                    and evidence.in_span(column, end_column, spans[line]))
        out = root / 'report.json'
        subprocess.run([sys.executable, '-c', evidence.RECORDER + DRIVER, str(out), *tests], cwd=root, check=True,
                       capture_output=True, text=True, timeout=120)
        report = json.loads(out.read_text())
        cls, findings = evidence.classify(report, written, reviewed or {}, 'toy', str(root))
        return cls, findings, report


class ClassificationTests(unittest.TestCase):
    def test_the_unmutated_module_passes(self):
        cls, findings, report = mutate(None, None)
        self.assertEqual((cls, findings), ('SURVIVED', []))
        self.assertEqual([r['outcome'] for r in report['records']], ['PASS', 'PASS', 'PASS'])

    def test_an_undefined_name_in_the_mutant_is_broken(self):
        """The edit misspells the exception class: the NameError is the mutant's own defect, even where an assertion
        helper reports it as an assertion failure."""
        cls, findings, _ = mutate("raise ValueError('an exact int is required')",
                                  "raise ValueErorr('an exact int is required')")
        self.assertEqual(cls, 'BROKEN')
        self.assertTrue(all(f['verdict'] == 'BROKEN' for f in findings), findings)
        self.assertTrue(any('NameError' in f['reason'] for f in findings))

    def test_a_name_the_mutant_removed_is_broken_where_it_is_read(self):
        """The edit renames a module constant; the NameError is raised where the old name is read, in unmodified code.
        Its class alone marks the mutant broken."""
        cls, findings, _ = mutate('LIMIT = 0', 'LIMITS = 0')
        self.assertEqual(cls, 'BROKEN')
        self.assertTrue(findings and all('the chain holds NameError' in f['reason'] for f in findings
                                         if f['verdict'] == 'BROKEN'), findings)

    def test_a_harmless_mutant_survives(self):
        cls, findings, _ = mutate('return x + 1', 'return (x + 1)')
        self.assertEqual((cls, findings), ('SURVIVED', []))

    def test_an_exception_raised_on_a_line_the_mutation_wrote_is_broken(self):
        """The edit itself raises (a TypeError from the written line): broken, not a detection."""
        cls, findings, _ = mutate("if type(x) is not int or x < LIMIT:", "if type(x) is not int and len(x) or x < LIMIT:")
        self.assertEqual(cls, 'BROKEN')
        self.assertTrue(any('raised by text the mutation wrote' in f['reason'] for f in findings), findings)

    def test_an_original_operation_on_a_rewritten_line_is_unmodified_code(self):
        """The rewrite removes only the type check; the comparison x < LIMIT on the same line is original code, reached
        because the guard no longer refuses. Its TypeError is classified by expression, not by line: SUSPECT (awaiting
        review), never BROKEN."""
        cls, findings, report = mutate('type(x) is not int or', 'False or')
        self.assertEqual(cls, 'SUSPECT')
        self.assertFalse(any(f['verdict'] == 'BROKEN' for f in findings), findings)
        causes = [link for record in report['records'] for link in record.get('chain', ()) if not link['assertion']]
        self.assertTrue(causes and all(link['cls'] == 'TypeError' for link in causes))

    def test_a_guard_removal_reaching_unmodified_code_is_suspect_until_reviewed(self):
        """With the guard gone, 'a' + 1 raises TypeError in unmodified code. Where an assertion specifies the refusal
        type, that is an assertion failure caused downstream: detected. Where it escapes the test as an error, it is
        SUSPECT until a reviewer classifies it; with the review entry the site is DETECTED."""
        cls, findings, report = mutate('if type(x) is not int or x < LIMIT:', 'if False:')
        self.assertEqual(cls, 'SUSPECT')
        by_test = {(f['test'].split('.')[-1], f['subtest']): f['verdict'] for f in findings}
        # A refusal of the wrong type, caught and chained by the assertion helper, and one escaping the test: both
        # wait for review. The 1.5 subtest raises nothing, a plain assertion failure.
        self.assertEqual(by_test[('test_refusal_by_assertion', None)], 'SUSPECT')
        self.assertEqual(by_test[('test_refusal_reached_downstream', None)], 'SUSPECT')
        self.assertEqual([f['verdict'] for f in findings if (f['subtest'] or '').endswith("(value='1.5')")], ['DETECTED'])
        reviewed = {}
        for record in report['records']:
            if record['outcome'] in ('FAIL', 'ERROR'):
                cause = next((link for link in record['chain'] if not link['assertion']), None)
                if cause is not None:
                    self.assertEqual((cause['cls'], cause['origin'][2]), ('TypeError', 'admit'))
                    reviewed[('toy', record['test'], 'TypeError', 'toy.py:admit')] = (
                        'the contract refuses a non-int before any arithmetic')
        cls, findings, _ = mutate('if type(x) is not int or x < LIMIT:', 'if False:', reviewed=reviewed)
        self.assertEqual(cls, 'DETECTED')
        self.assertIn('reviewed: the contract refuses', next(
            f['reason'] for f in findings if f['test'].endswith('test_refusal_reached_downstream')))

    def test_every_subtest_is_kept_in_full(self):
        """Three failing subtests of one test are three records, none overwriting another, each with its whole chain
        and an untruncated traceback."""
        long = 'x' * 5000
        _, _, report = mutate("raise ValueError('an exact int is required')",
                              f"raise KeyError('{long}')",
                              tests=['test_toy.Refusals.test_three_subtests'])
        records = [r for r in report['records'] if r['subtest'] is not None]
        self.assertEqual(len(records), 3)
        self.assertEqual(len({r['subtest'] for r in records}), 3)
        for record in records:
            self.assertEqual(record['outcome'], 'FAIL')
            self.assertEqual([link['cls'] for link in record['chain']], ['AssertionError', 'KeyError'])
            self.assertIn(long, record['traceback'])
            self.assertIn(long, record['chain'][1]['message'])
            self.assertTrue(record['chain'][1]['origin'][0].endswith('toy.py'))

    def test_the_contract_tests_assertion_helper_keeps_the_raised_exception(self):
        """The guard harness reads its records through tests/test_v6_contract.py's assertRefuses: a refusal of the wrong
        type must reach the failure's chain WITH its traceback (assertRaises would clear it), or its origin is lost."""
        import test_v6_contract as contract

        class Case(contract.RefusalAssertions, unittest.TestCase):
            def runTest(self):
                pass

        def refuse_wrongly():
            raise TypeError('the wrong refusal')
        try:
            Case().assertRefuses(ValueError, 'the wrong refusal', refuse_wrongly)
        except AssertionError as failure:
            cause = failure.__cause__
        else:
            self.fail('assertRefuses accepted a TypeError for a ValueError')
        self.assertIs(type(cause), TypeError)
        self.assertEqual(cause.__traceback__.tb_frame.f_code.co_name, 'assertRefuses')
        frames = []
        tb = cause.__traceback__
        while tb is not None:
            frames.append(tb.tb_frame.f_code.co_name)
            tb = tb.tb_next
        self.assertEqual(frames[-1], 'refuse_wrongly')

    def test_a_skip_or_a_load_failure_is_broken(self):
        cls, findings, _ = mutate(None, None, tests=['test_toy.Refusals.test_absent'])
        self.assertEqual(cls, 'BROKEN')


if __name__ == '__main__':
    unittest.main()
