"""Mutation evidence: record every test outcome in full, and classify a mutant by the CAUSE and LOCATION of each failure.

A mutation harness runs a test suite in a child interpreter with one behavioural change applied (a guard rewritten to
accept v6 values, or a consumer wrapped to convert them). This module is shared by those harnesses. It has two parts.

``RECORDER`` is source text a child runs after it has applied the mutation. It defines ``record_run(test_ids)``, which
runs the named tests and returns every test and subtest record in full: the outcome; for a failure or error, the whole
exception chain through ``__cause__`` and ``__context__`` (each link's class, whether it is an assertion failure, its
traceback frames and its origin frame, the innermost one); and the formatted traceback. Nothing is overwritten per test
id and nothing is truncated.

``classify(report, written, reviewed, site)`` turns such a report into one verdict:

- ``BROKEN``: the run did not load or ran nothing, a test was skipped, the mutation was not applied, a recorded chain
  holds a class that only a defect of the mutant itself produces (``BROKEN_CLASSES``), or a non-assertion exception was
  raised by text the mutation wrote: ``written(filename, line, column, end_column)`` is true when the failing expression
  (the traceback's column span) lies in inserted text. Classification is by the failing expression, not by line: an
  original operation on the same line as a rewritten guard (reached because the guard no longer refuses) is unmodified
  code. A helper that turns such an exception into an assertion failure does not rescue it: assertion records are checked
  for the same causes through their chain.
- ``SURVIVED``: no test failed.
- ``DETECTED``: every failing record is either a plain assertion failure (no other exception in its chain), or one
  whose non-assertion exception, raised in unmodified code (escaping the test, or caught and chained by an assertion
  helper), a reviewer has classified (``reviewed``): the contract requires a refusal before that operation, so reaching
  it is the evidence.
- ``SUSPECT``: a non-assertion exception in unmodified code that nobody has classified yet, or one whose origin is not
  recorded. It is never counted.

An assertion helper that catches the refused exception must keep its traceback (``assertRaises`` clears it) and chain it
into the failure (``raise failure from exception``), so its origin can be classified.

Harness tests require every site to be ``DETECTED``; a ``SUSPECT`` lists the key a reviewer must decide.
"""
from __future__ import annotations

import os

# Classes only a defect of the mutant itself raises: an undefined name, a name used before assignment, a syntax or
# indentation error, a failed import. Wherever they are raised, the mutant is broken, never detected.
BROKEN_CLASSES = frozenset({'NameError', 'UnboundLocalError', 'SyntaxError', 'IndentationError', 'TabError',
                            'ImportError', 'ModuleNotFoundError'})
VERDICTS = ('DETECTED', 'SUSPECT', 'BROKEN', 'SURVIVED')

RECORDER = r'''
import traceback as _traceback, unittest as _unittest

def _links(error):
    """Each exception of the chain through __cause__ and __context__, outermost first, with its frames."""
    out, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        frames = [[f.filename, f.lineno, f.name, getattr(f, 'colno', None), getattr(f, 'end_colno', None)]
                  for f in _traceback.extract_tb(error.__traceback__)]
        out.append(dict(cls=type(error).__name__, module=type(error).__module__,
                        assertion=isinstance(error, AssertionError), message=str(error), frames=frames,
                        origin=frames[-1] if frames else None))
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return out

def record_run(test_ids):
    records = []
    def add(test, subtest, outcome, err=None, reason=None):
        entry = dict(test=test.id(), subtest=None if subtest is None else str(subtest), outcome=outcome)
        if err is not None:
            entry['chain'] = _links(err[1])
            entry['traceback'] = ''.join(_traceback.format_exception(*err))
        if reason is not None:
            entry['reason'] = reason
        records.append(entry)
    class _Recorder(_unittest.TestResult):
        def addSuccess(self, test): add(test, None, 'PASS')
        def addFailure(self, test, err): add(test, None, 'FAIL', err)
        def addError(self, test, err):
            loading = type(test).__name__ in ('_FailedTest', '_ErrorHolder', 'ModuleImportFailure')
            add(test, None, 'LOAD_ERROR' if loading else 'ERROR', err)
        def addSkip(self, test, reason): add(test, None, 'SKIP', reason=reason)
        def addExpectedFailure(self, test, err): add(test, None, 'EXPECTED_FAILURE', err)
        def addUnexpectedSuccess(self, test): add(test, None, 'UNEXPECTED_SUCCESS')
        def addSubTest(self, test, subtest, err):
            if err is not None:
                add(test, subtest, 'FAIL' if issubclass(err[0], test.failureException) else 'ERROR', err)
    suite, loaded = _unittest.TestSuite(), True
    for name in test_ids:
        try:
            suite.addTest(_unittest.defaultTestLoader.loadTestsFromName(name))
        except Exception as error:
            loaded = False
            records.append(dict(test=name, subtest=None, outcome='LOAD_ERROR', chain=_links(error),
                                traceback=_traceback.format_exc()))
    result = _Recorder()
    suite.run(result)
    return dict(records=records, run=result.testsRun, loaded=loaded)
'''


def _relative(path, root):
    """A frame's file relative to the repository root; a file outside it (the standard library, an installed package)
    by its name alone, so a review key does not depend on where the interpreter lives."""
    if not path or path.startswith('<'):
        return path
    try:
        relative = os.path.relpath(path, root)
    except ValueError:
        relative = os.pardir
    return '<outside>/' + os.path.basename(path) if relative.startswith(os.pardir) else relative


def _cause(record):
    """The first non-assertion exception of a record's chain, or None."""
    return next((link for link in record.get('chain') or () if not link['assertion']), None)


def review_key(site, record, root):
    """The key a reviewer decides for one record with a non-assertion exception: site, test, that exception's class
    and its origin (file relative to ``root``, and function)."""
    link = _cause(record)
    origin = link['origin'] or ['', 0, '']
    return (site, record['test'], link['cls'], f'{_relative(origin[0], root)}:{origin[2]}')


def classify_record(record, written, reviewed, site, root):
    """(verdict, reason) for one failing record."""
    chain = record.get('chain') or []
    classes = [link['cls'] for link in chain]
    if set(classes) & BROKEN_CLASSES:
        return 'BROKEN', 'the chain holds ' + ', '.join(sorted(set(classes) & BROKEN_CLASSES))
    for link in chain:
        origin = link['origin']
        if not link['assertion'] and origin and written(*(list(origin[:2]) + list(origin[3:5]))):
            return 'BROKEN', f"{link['cls']} raised by text the mutation wrote ({origin[0]}:{origin[1]})"
    if not chain:
        return 'BROKEN', 'an error with no exception recorded'
    cause = _cause(record)
    if cause is None:
        return 'DETECTED', 'assertion failure'
    key = review_key(site, record, root)
    if cause['origin'] is None:
        return 'SUSPECT', 'origin not recorded: ' + repr(key)
    if key in reviewed:
        return 'DETECTED', 'reviewed: ' + reviewed[key]
    return 'SUSPECT', 'unclassified: ' + repr(key)


def classify(report, written, reviewed=None, site='', root=''):
    """The site's verdict and the verdict of each failing record. ``report`` is ``record_run``'s result plus
    ``applied`` (whether the mutation was applied); ``written(filename, line)`` is true for a line the mutation wrote."""
    reviewed = {} if reviewed is None else reviewed
    records = report.get('records', [])
    findings = []
    if not report.get('loaded') or report.get('run', 0) == 0 or not report.get('applied', True):
        return 'BROKEN', [dict(reason='not loaded, nothing run, or the mutation was not applied')]
    for record in records:
        if record['outcome'] in ('LOAD_ERROR', 'SKIP', 'EXPECTED_FAILURE', 'UNEXPECTED_SUCCESS'):
            findings.append(dict(test=record['test'], subtest=record.get('subtest'), verdict='BROKEN',
                                 reason='outcome ' + record['outcome']))
        elif record['outcome'] in ('FAIL', 'ERROR'):
            verdict, reason = classify_record(record, written, reviewed, site, root)
            findings.append(dict(test=record['test'], subtest=record.get('subtest'), verdict=verdict, reason=reason))
    verdicts = {f['verdict'] for f in findings}
    if 'BROKEN' in verdicts:
        return 'BROKEN', findings
    if 'SUSPECT' in verdicts:
        return 'SUSPECT', findings
    if 'DETECTED' in verdicts:
        return 'DETECTED', findings
    return 'SURVIVED', findings


def inserted_span(old_line, new_line):
    """The (start, end) columns of the text a one-line rewrite inserted into ``new_line``: what remains between the
    longest common prefix and the longest common suffix of the two lines."""
    start = 0
    while start < min(len(old_line), len(new_line)) and old_line[start] == new_line[start]:
        start += 1
    end_new, end_old = len(new_line), len(old_line)
    while end_new > start and end_old > start and old_line[end_old - 1] == new_line[end_new - 1]:
        end_new, end_old = end_new - 1, end_old - 1
    return start, end_new


def in_span(column, end_column, span):
    """Whether a failing expression's columns overlap an inserted span; an unknown column counts as overlapping."""
    if column is None or end_column is None:
        return True
    return column < span[1] and span[0] < end_column


def counts(results):
    return {verdict: sum(1 for r in results if r['cls'] == verdict) for verdict in VERDICTS}
