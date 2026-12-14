"""The mutation-evidence recorder and classifier (tests/_mutation_evidence.py), tested on a small module in a scratch
directory: each mutant runs its tests in a fresh interpreter through ``RECORDER`` and is classified by ``classify``.
The adversaries are mutants that a weaker classifier would count as detected: an assertion the mutant raises itself, an
exception hidden in an exception's context, a stale approval, a failing expression spanning two lines or following
non-ASCII text, an inserted argument handed to an unchanged helper, an assertion raised outside the tests, a skip, and
mixed outcomes under one test."""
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
    FACTOR = 3


    def admit(x):
        if type(x) is not int or x < LIMIT:
            raise ValueError('an exact int is required')
        return x + 1


    def total(xs):
        return sum(admit(x) for x in xs)


    def double(x):
        return admit(x) * 2


    def scaled(x):
        return (x
                * FACTOR)


    def label(x):
        return ('éééééééééééééééééééééééé', admit(x))


    def strict(x):
        assert type(x) is int, 'an exact int is required'
        return x


    def logged(log):
        debug_count = 1
        log(debug_count)
        return 1


    def lazily(log):
        lazy_count = 1
        return map(log, [lazy_count])


    def admit_strictly(x):
        if type(x) is not int:
            raise ValueError('strictly, an exact int is required')
        return strict(x)
''')

TOY_TESTS = textwrap.dedent('''
    import unittest
    import toy


    def check_two(value):
        assert value == 2, 'not two'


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

        def test_double(self):
            self.assertEqual(toy.double(2), 6)

        def test_scaled(self):
            self.assertEqual(toy.scaled(2), 6)

        def test_label(self):
            self.assertEqual(toy.label(1)[1], 2)

        def test_strict_refusal(self):
            self.assertEqual(toy.admit_strictly(4), 4)   # control
            self.assertRefuses(ValueError, 'exact int', toy.admit_strictly, 'a')

        def test_logged(self):
            def log(n):
                assert type(n) is int
            self.assertEqual(toy.logged(log), 1)

        def test_checked(self):
            check_two(toy.admit(1))

        def assertInt(self, n):
            self.assertIs(type(n), int)

        def test_logged_by_a_designated_helper(self):
            self.assertEqual(toy.logged(self.assertInt), 1)

        def test_lazy_nested(self):
            def log(n):
                assert type(n) is int
                return n
            self.assertEqual(list(toy.lazily(log)), [1])

        def test_lazy_lambda(self):
            self.assertEqual(list(toy.lazily(lambda n: self.assertIs(type(n), int) or n)), [1])

        @unittest.skip('a real skip')
        def test_skipped(self):
            pass
''')

DRIVER = '''
import json, sys
report = record_run(sys.argv[2:])
report['applied'] = True
with open(sys.argv[1], 'w') as handle:
    json.dump(report, handle)
'''

NAMES = ('test_refusal_by_assertion', 'test_refusal_reached_downstream', 'test_three_subtests', 'test_double',
         'test_scaled', 'test_label', 'test_strict_refusal', 'test_logged', 'test_checked',
         'test_logged_by_a_designated_helper', 'test_lazy_nested', 'test_lazy_lambda')
TESTS = [f'test_toy.Refusals.{name}' for name in NAMES]
GUARD = 'if type(x) is not int or x < LIMIT:'
RAISE = "raise ValueError('an exact int is required')"


def run(edits, tests=TESTS, approvals=evidence.EMPTY, tests_text=TOY_TESTS):
    """Apply ``edits`` ((old, new) replacements, each of text found exactly once) to the toy module, run the tests in a
    fresh interpreter and classify the report."""
    text = TOY
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        (root / 'toy.py').write_text(text, encoding='utf-8')
        (root / 'test_toy.py').write_text(tests_text, encoding='utf-8')
        out = root / 'report.json'
        subprocess.run([sys.executable, '-c', evidence.RECORDER + DRIVER, str(out), *tests], cwd=root, check=True,
                       capture_output=True, text=True, timeout=120)
        report = json.loads(out.read_text())
        toy = root / 'toy.py'
        mutant = evidence.Mutant(root=root, test_files=[root / 'test_toy.py'], helpers=['Refusals.assertRefuses', 'Refusals.assertInt'],
                                 sources={toy: text},
                                 written={toy: evidence.written_spans(TOY, text)})
        site = evidence.Site('toy:' + json.dumps(edits), 'toy.py', ' / '.join(new for _, new in edits),
                             dict(edits=edits, module=evidence.sha256_text(TOY)))
        cls, findings = evidence.classify(report, mutant, approvals, site,
                                          lambda test: evidence.function_source(tests_text, 'Refusals.' +
                                                                                test.split('.')[-1]))
    return cls, findings, report


def mutate(old, new, **kwargs):
    return run([(old, new)] if old else [], **kwargs)


def by_name(findings):
    return {(f['test'].split('.')[-1], f['subtest'] and f['subtest'].split(') ', 1)[-1]): f for f in findings}


def approve(findings):
    """An approval for every approvable SUSPECT finding, as a reviewer would write it."""
    return evidence.Approvals([evidence.Approval(f['commitment'], f['site'], f['guard'], f['test'], f['subtest'],
                                                 f['summary'], 'the contract refuses a non-int before any arithmetic')
                               for f in findings if f['verdict'] == 'SUSPECT' and 'commitment' in f])


class ClassificationTests(unittest.TestCase):
    def test_the_unmutated_module_passes(self):
        cls, findings, report = mutate(None, None)
        self.assertEqual((cls, findings), ('SURVIVED', []))
        self.assertEqual([r['outcome'] for r in report['records']], ['PASS'] * len(TESTS))

    def test_an_undefined_name_in_the_mutant_is_broken(self):
        """The edit misspells the exception class: the NameError is the mutant's own defect, even where an assertion
        helper reports it as an assertion failure."""
        cls, findings, _ = mutate(RAISE, "raise ValueErorr('an exact int is required')")
        self.assertEqual(cls, 'BROKEN')
        self.assertTrue(any('NameError' in f['reason'] for f in findings))
        self.assertFalse(any(f['verdict'] == 'DETECTED' for f in findings), findings)

    def test_a_name_the_mutant_removed_is_broken_where_it_is_read(self):
        """The edit renames a module constant; the NameError is raised where the old name is read, in unmodified code.
        Its class alone marks the mutant broken."""
        cls, findings, _ = mutate('LIMIT = 0', 'LIMITS = 0')
        self.assertEqual(cls, 'BROKEN')
        self.assertTrue(any('holds NameError' in f['reason'] for f in findings), findings)

    def test_a_harmless_mutant_survives(self):
        cls, findings, _ = mutate('return x + 1', 'return (x + 1)')
        self.assertEqual((cls, findings), ('SURVIVED', []))

    def test_an_exception_raised_by_written_text_is_broken(self):
        cls, findings, _ = mutate(GUARD, 'if type(x) is not int and len(x) or x < LIMIT:')
        self.assertEqual(cls, 'BROKEN')
        self.assertTrue(any('text the mutation wrote' in f['reason'] for f in findings), findings)

    def test_an_original_operation_on_a_rewritten_line_is_unmodified_code(self):
        """The rewrite removes only the type check; the comparison x < LIMIT on the same line is original code, reached
        because the guard no longer refuses. Its TypeError is judged by the failing expression's columns, not by line:
        SUSPECT (awaiting review), never BROKEN."""
        cls, findings, report = mutate('type(x) is not int or', 'False or')
        self.assertEqual(cls, 'SUSPECT')
        self.assertFalse(any(f['verdict'] == 'BROKEN' for f in findings), findings)
        causes = [link for record in report['records'] for link in record.get('chain', ()) if not link['assertion']]
        self.assertTrue(causes and all(link['cls'] == 'TypeError' for link in causes))
        self.assertTrue(all('`x < LIMIT`' in f['summary'] for f in findings if 'summary' in f), findings)

    def test_a_guard_removal_reaching_unmodified_code_is_suspect_until_approved(self):
        """With the guard gone, 'a' + 1 raises TypeError in unmodified code: SUSPECT until a reviewer approves exactly
        that record; with the approvals the site is DETECTED, every approval used and none matched twice."""
        cls, findings, _ = mutate(GUARD, 'if False:')
        self.assertEqual(cls, 'SUSPECT')
        named = by_name(findings)
        self.assertEqual(named[('test_refusal_by_assertion', None)]['verdict'], 'SUSPECT')
        self.assertEqual(named[('test_refusal_reached_downstream', None)]['verdict'], 'SUSPECT')
        self.assertEqual(named[('test_three_subtests', "(value='1.5')")]['verdict'], 'DETECTED')   # did not raise
        self.assertIn('`x + 1` in toy.py:admit', named[('test_refusal_by_assertion', None)]['summary'])
        approvals = approve(findings)
        cls, findings, _ = mutate(GUARD, 'if False:', approvals=approvals)
        self.assertEqual(cls, 'DETECTED')
        self.assertTrue(by_name(findings)[('test_refusal_reached_downstream', None)]['reason'].startswith(
            'approved: the contract refuses'))
        self.assertEqual((approvals.unused(), approvals.collisions()), ([], {}))

    def test_every_subtest_is_kept_in_full(self):
        """Three failing subtests of one test are three records, none overwriting another, each with its whole graph
        and an untruncated traceback."""
        long = 'x' * 5000
        _, _, report = mutate(RAISE, f"raise KeyError('{long}')", tests=['test_toy.Refusals.test_three_subtests'])
        records = [r for r in report['records'] if r['subtest'] is not None]
        self.assertEqual(len(records), 3)
        self.assertEqual(len({r['subtest'] for r in records}), 3)
        for record in records:
            self.assertEqual(record['outcome'], 'FAIL')
            self.assertEqual([link['cls'] for link in record['chain']], ['AssertionError', 'KeyError'])
            self.assertEqual(record['chain'][0]['cause'], 1)
            self.assertIn(long, record['traceback'])
            self.assertIn(long, record['chain'][1]['message'])
            self.assertTrue(record['chain'][1]['frames'][-1]['file'].endswith('toy.py'))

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
        frames = []
        tb = cause.__traceback__
        while tb is not None:
            frames.append(tb.tb_frame.f_code.co_name)
            tb = tb.tb_next
        self.assertEqual((frames[0], frames[-1]), ('assertRefuses', 'refuse_wrongly'))

    def test_a_missing_test_is_broken(self):
        cls, findings, _ = mutate(None, None, tests=['test_toy.Refusals.test_absent'])
        self.assertEqual(cls, 'BROKEN')


class AdversaryTests(unittest.TestCase):
    """Mutants a weaker classifier counts as detected."""

    def test_the_mutants_own_assertion_is_broken(self):
        """The mutant raises AssertionError itself. Escaping the test, or caught and wrapped by the tests' assertion
        helper, it is not the tests' evidence: its frame is in written text."""
        cls, findings, report = mutate(RAISE, "raise AssertionError('self-inflicted')",
                                       tests=['test_toy.Refusals.test_refusal_by_assertion',
                                              'test_toy.Refusals.test_refusal_reached_downstream'])
        self.assertEqual(cls, 'BROKEN')
        self.assertEqual([f['verdict'] for f in findings], ['BROKEN', 'BROKEN'])
        wrapped = next(r for r in report['records'] if r['test'].endswith('test_refusal_by_assertion'))
        self.assertEqual([link['cls'] for link in wrapped['chain']], ['AssertionError', 'AssertionError'])

    def test_an_assertion_raised_outside_the_tests_is_not_their_evidence(self):
        """With the guard of admit_strictly gone, 'a' reaches an assert statement in unmodified module code. That
        AssertionError, wrapped by the helper, was not raised by the tests: it waits for review like any exception."""
        cls, findings, _ = mutate('    if type(x) is not int:\n', '    if False:\n',
                                  tests=['test_toy.Refusals.test_strict_refusal'])
        self.assertEqual(cls, 'SUSPECT')
        self.assertIn('builtins.AssertionError from', findings[0]['summary'])
        self.assertIn('toy.py:strict', findings[0]['summary'])

    def test_an_assertion_in_a_test_callback_reached_through_production_is_not_the_tests(self):
        """The test's fake logger asserts its argument is an int; the mutant changes the counter it is given to 1.0.
        The fixture's assertion fails before the named assertion runs, with production code (logged) between the test
        and the asserting callback: not the test's own evidence, SUSPECT until reviewed."""
        cls, findings, report = mutate('debug_count = 1', 'debug_count = 1.0', tests=['test_toy.Refusals.test_logged'])
        frames = [frame['function'] for frame in report['records'][0]['chain'][0]['frames']
                  if frame['file'].endswith(('toy.py', 'test_toy.py'))]
        self.assertEqual(frames, ['Refusals.test_logged', 'logged', 'Refusals.test_logged.<locals>.log'])
        self.assertEqual(cls, 'SUSPECT')
        self.assertIn('builtins.AssertionError from `type(n) is int` in test_toy.py:Refusals.test_logged.<locals>.log',
                      findings[0]['summary'])

    def test_a_designated_helper_reached_through_production_is_not_the_tests(self):
        """The production-frame defence on its own: the callback is a DESIGNATED helper (assertInt), but production code
        (logged) stands between it and the test."""
        cls, findings, report = mutate('debug_count = 1', 'debug_count = 1.0',
                                       tests=['test_toy.Refusals.test_logged_by_a_designated_helper'])
        functions = [frame['function'] for frame in report['records'][0]['chain'][0]['frames']
                     if frame['file'].endswith(('toy.py', 'test_toy.py'))]
        self.assertEqual(functions, ['Refusals.test_logged_by_a_designated_helper', 'logged', 'Refusals.assertInt'])
        self.assertEqual(cls, 'SUSPECT')

    def test_a_deferred_callback_nested_in_the_test_is_not_the_tests(self):
        """Production returns a lazy map over a function or lambda nested in the test; the test consumes it after
        production has returned, so the traceback holds only the test and its nested callback. The callback's unrelated
        assertion is not the test's own evidence: only the named test's frame and designated helpers are trusted."""
        cls, findings, report = mutate('lazy_count = 1', 'lazy_count = 1.0',
                                       tests=['test_toy.Refusals.test_lazy_nested', 'test_toy.Refusals.test_lazy_lambda'])
        for record in report['records']:
            functions = [frame['function'] for frame in record['chain'][0]['frames']
                         if frame['file'].endswith(('toy.py', 'test_toy.py'))]
            self.assertNotIn('lazily', functions)
            self.assertEqual(len(functions), 2)
        self.assertEqual([f['verdict'] for f in findings], ['SUSPECT', 'SUSPECT'])
        self.assertEqual(cls, 'SUSPECT')

    def test_only_the_tests_own_and_designated_assertions_count(self):
        """The mutant returns x + 2. The named test's own assertEqual fails, and the designated helper assertRefuses
        fails ('did not raise' for 1.5): the tests' own evidence. A helper in the test file that is not designated
        (check_two) is not: SUSPECT until reviewed."""
        cls, findings, _ = mutate('return x + 1', 'return x + 2',
                                  tests=['test_toy.Refusals.test_refusal_by_assertion', 'test_toy.Refusals.test_logged',
                                         'test_toy.Refusals.test_checked'])
        named = {f['test'].split('.')[-1]: f for f in findings}
        self.assertEqual(sorted(named), ['test_checked', 'test_refusal_by_assertion'])
        self.assertEqual(named['test_refusal_by_assertion']['reason'], 'assertion failures raised by the tests')
        self.assertEqual(named['test_checked']['verdict'], 'SUSPECT')
        self.assertEqual(cls, 'SUSPECT')
        cls, findings, _ = mutate(GUARD, 'if type(x) is str:', tests=['test_toy.Refusals.test_three_subtests'])
        helper = next(f for f in findings if f['subtest'].endswith("(value='1.5')"))
        self.assertEqual(helper['reason'], 'assertion failures raised by the tests')

    def test_both_cause_and_context_are_followed(self):
        """The mutant raises an assertion from an explicit assertion cause while handling a NameError of its own. The
        recorded graph holds all three exceptions (the cause and, separately, the context), so the NameError is
        seen."""
        hidden = ("try:\n            undefined_name\n        except NameError:\n"
                  "            raise AssertionError('outer') from AssertionError('a cause')")
        cls, findings, report = mutate(RAISE, hidden, tests=['test_toy.Refusals.test_refusal_reached_downstream'])
        record = report['records'][0]
        self.assertEqual([link['cls'] for link in record['chain']], ['AssertionError', 'AssertionError', 'NameError'])
        self.assertEqual((record['chain'][0]['cause'], record['chain'][0]['context']), (1, 2))
        self.assertEqual(cls, 'BROKEN')
        self.assertIn('NameError', findings[0]['reason'])

    def test_a_cycle_in_the_graph_ends(self):
        """An exception whose cause chain loops back to itself is recorded once per exception."""
        loop = ("first, second = KeyError('a'), LookupError('b')\n        first.__cause__, second.__cause__ = second, "
                "first\n        raise first")
        _, _, report = mutate(RAISE, loop, tests=['test_toy.Refusals.test_refusal_reached_downstream'])
        self.assertEqual(sorted(link['cls'] for link in report['records'][0]['chain']), ['KeyError', 'LookupError'])

    def test_a_stale_approval_does_not_carry_over(self):
        """Approvals written for one mutant classify nothing of another that reaches the same operation with the same
        test and exception class (another rewrite of the guard), nor of the same mutant once its test changed; an
        approval whose words describe another record matches nothing."""
        cls, findings, _ = mutate(GUARD, 'if False:')
        approvals = approve(findings)
        cls, findings, _ = mutate(GUARD, 'if x is None:', approvals=approvals)
        self.assertEqual(cls, 'SUSPECT')
        self.assertTrue(all(f['reason'] == 'no approval for this commitment' for f in findings
                            if f['verdict'] == 'SUSPECT'), findings)
        self.assertEqual(len(approvals.unused()), len(approvals.entries))
        changed = TOY_TESTS.replace("self.assertRefuses(ValueError, 'exact int', toy.admit, 'a')",
                                    "self.assertRefuses(ValueError, 'exact int', toy.admit, 'a')   # edited")
        cls, findings, _ = mutate(GUARD, 'if False:', approvals=approvals, tests_text=changed)
        self.assertEqual(by_name(findings)[('test_refusal_by_assertion', None)]['verdict'], 'SUSPECT')
        relabelled = evidence.Approvals([entry._replace(summary=entry.summary + ' ') for entry in
                                         approvals.entries.values()])
        cls, findings, _ = mutate(GUARD, 'if False:', approvals=relabelled)
        self.assertEqual(cls, 'SUSPECT')
        self.assertTrue(any('restates another' in f['reason'] for f in findings), findings)

    def test_approval_tables_refuse_duplicates_and_report_collisions(self):
        entry = evidence.Approval('a' * 64, 'site', '', 'test', None, 'summary', 'reason')
        with self.assertRaises(ValueError):
            evidence.Approvals([entry, entry._replace(reason='another')])
        with self.assertRaises(ValueError):
            evidence.Approvals([entry._replace(reason=' ')])
        table = evidence.Approvals([entry])
        words = ('site', '', 'test', None, 'summary')
        table.match('a' * 64, ('site:1', 'test', None), words)
        table.match('a' * 64, ('site:2', 'test', None), words)
        self.assertEqual(table.collisions(), {'a' * 64: [('site:1', 'test', None), ('site:2', 'test', None)]})
        self.assertEqual(table.unused(), [])

    def test_a_failing_expression_spanning_two_lines_is_judged_on_both(self):
        """The changed operand is on the second line of a two-line expression whose position starts on the first."""
        cls, findings, report = mutate('            * FACTOR)', '            * None)',
                                       tests=['test_toy.Refusals.test_scaled'])
        frame = report['records'][0]['chain'][0]['frames'][-1]
        self.assertEqual(frame['end_line'], frame['line'] + 1)
        self.assertEqual(cls, 'BROKEN')
        self.assertIn('text the mutation wrote', findings[0]['reason'])

    def test_columns_after_non_ascii_text_are_byte_offsets(self):
        """The inserted failing expression follows 24 two-byte characters: compared in characters it would lie outside
        the inserted span; in bytes, as Python reports columns, it lies inside."""
        old = next(line for line in TOY.split('\n') if 'é' in line)
        new = old[:-1] + ', None + x)'
        self.assertGreaterEqual(old.count('é'), 12)
        cls, findings, report = mutate(old, new, tests=['test_toy.Refusals.test_label'])
        frame = report['records'][0]['chain'][0]['frames'][-1]
        start, end = evidence.line_span(old, new)
        prefix = next(i for i, (a, b) in enumerate(zip(old, new)) if a != b)
        self.assertTrue(frame['col'] >= prefix + len(', None + x'))   # outside the character span
        self.assertTrue(start <= frame['col'] < end)                 # inside the byte span
        self.assertEqual(cls, 'BROKEN')

    def test_an_inserted_argument_to_an_unchanged_helper_is_broken(self):
        """The mutant hands an inserted invalid argument to admit, which is unchanged and raises in its own text. The
        exception passed through the inserted call."""
        cls, findings, report = mutate('return admit(x) * 2', 'return admit(str(x)) * 2',
                                       tests=['test_toy.Refusals.test_double'])
        self.assertEqual(report['records'][0]['chain'][0]['frames'][-1]['function'], 'admit')
        self.assertEqual(cls, 'BROKEN')
        self.assertIn('double', findings[0]['reason'])

    def test_a_real_skip_is_broken(self):
        cls, findings, report = mutate(None, None, tests=['test_toy.Refusals.test_skipped'])
        self.assertEqual([r['outcome'] for r in report['records']], ['SKIP'])
        self.assertEqual(cls, 'BROKEN')

    def test_mixed_outcomes_under_one_test_take_the_worst(self):
        """Subtests of one test classified differently: the site takes the worst."""
        cls, findings, _ = mutate(GUARD, 'if type(x) is str:', tests=['test_toy.Refusals.test_three_subtests'])
        verdicts = {f['subtest'].split(') ', 1)[-1]: f['verdict'] for f in findings}
        self.assertEqual(verdicts, {"(value='1.5')": 'DETECTED', "(value='None')": 'SUSPECT'})
        self.assertEqual(cls, 'SUSPECT')
        cls, findings, _ = mutate(GUARD, 'if type(x) is str or (x is None and len(x)):',
                                  tests=['test_toy.Refusals.test_three_subtests'])
        verdicts = {f['subtest'].split(') ', 1)[-1]: f['verdict'] for f in findings}
        self.assertEqual(verdicts, {"(value='1.5')": 'DETECTED', "(value='None')": 'BROKEN'})
        self.assertEqual(cls, 'BROKEN')


class PositionTests(unittest.TestCase):
    def test_written_spans(self):
        self.assertEqual(evidence.written_spans('a\nbcd\ne', 'a\nbXd\ne'), [(2, 1, 2)])
        self.assertEqual(evidence.written_spans('a\ne', 'a\nnew\ne'), [(2, 0, 4)])
        self.assertEqual(evidence.written_spans('a\nb\ne', 'a\ne'), [])
        self.assertEqual(evidence.line_span('é + x', 'é + y'), (5, 6))

    def test_a_deletion_inside_an_expression_counts_as_written(self):
        mutant = evidence.Mutant(root='/', test_files=[], written={'/m.py': [(3, 10, 10)]})
        frame = dict(file='/m.py', line=3, end_line=3, col=4, end_col=20, function='f', unittest=False)
        self.assertIs(mutant.frame_written(frame), True)
        self.assertIs(mutant.frame_written(dict(frame, col=10)), False)   # begins where the deletion was
        self.assertIsNone(mutant.frame_written(dict(frame, col=None)))

    def test_a_bootstrap_is_written_except_its_passthrough_call(self):
        """A harness's bootstrap file is the mutant's own text everywhere except the declared call that hands control
        to the original consumer."""
        mutant = evidence.Mutant(root='/', test_files=[], whole=['/boot.py'], passthrough=[('/boot.py', 9, 11, 9, 40)])
        frame = dict(file='/boot.py', line=9, end_line=9, col=11, end_col=40, function='mutated', unittest=False)
        self.assertIs(mutant.frame_written(frame), False)
        self.assertIs(mutant.frame_written(dict(frame, col=12)), True)
        self.assertIs(mutant.frame_written(dict(frame, line=3, end_line=3)), True)
        self.assertEqual(evidence.call_positions('def mutated():\n    return original(1)\n', 'mutated', 'original'),
                         [(2, 11, 2, 22)])

    def test_test_sources_include_a_trailing_comment(self):
        text = 'class A:\n    @staticmethod\n    def f():\n        return 1   # note\n'
        self.assertEqual(evidence.function_source(text, 'A.f'), '    @staticmethod\n    def f():\n        return 1   # note')


if __name__ == '__main__':
    unittest.main()
