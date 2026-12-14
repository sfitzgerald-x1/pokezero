"""Mutation evidence: record every test outcome in full, and classify a mutant by the CAUSE and LOCATION of each failure.

A mutation harness runs a test suite in a child interpreter with one behavioural change applied (a guard rewritten to
accept v6 values, or a consumer wrapped to convert them). This module is shared by those harnesses. It fails closed:
anything it cannot attribute is not counted as detection.

``RECORDER`` is source text a child runs after it has applied the mutation. ``record_run(test_ids)`` runs the named
tests and returns every test and subtest record in full: the outcome; for a failure or error, the whole exception graph
(every exception reachable through ``__cause__``, ``__context__`` and exception-group members, each once, with cycle
detection), and for each exception its qualified class, message and every traceback frame (file, qualified function and
the full start and end position of the executing expression, columns as UTF-8 byte offsets, as Python reports them);
and the formatted traceback. Nothing is overwritten per test id and nothing is truncated.

``classify(report, mutant, approvals, site, test_sources)`` turns such a report into one verdict. ``mutant``
(``Mutant``) says what the child executed: the text of each file it changed, the byte spans the mutation wrote, files
written entirely (the harness's own bootstrap) with the call positions in them that only hand control to unmodified
code, and the test files whose assertions are evidence. Each failing record is:

- ``BROKEN`` when its graph holds a class only a defect of the mutant raises (``BROKEN_CLASSES``), or when ANY frame of
  ANY exception in it, assertions included, executes an expression that overlaps text the mutation wrote: the exception
  was raised by, or passed through, the mutant's own text (an inserted argument handed to an unchanged helper passes
  through the inserted call). Overlap is decided on full positions (start and end line, byte columns); an expression
  that contains written text and original text counts as written.
- ``SUSPECT`` (never approvable) when a frame's position is incomplete in a file the mutation changed: its provenance is
  ambiguous.
- ``DETECTED`` when every exception in the graph is an assertion failure that is the named test's own evidence: raised
  by the named test's own frame or a designated assertion helper, with no production frame between the named test and
  the asserting frame (frames of unittest, the standard library and installed packages are passed over, so an
  assertion library a test calls counts as the test). An assertion failure raised anywhere else (the mutated module, a
  helper it calls, a function or lambda nested in the test, a fixture, a fake, an undesignated helper) is not the
  test's evidence; it is treated as any other exception.
- otherwise it holds exceptions not raised by the tests' assertions. It is ``DETECTED`` only through an approval bound to
  its exact commitment (``commitment``): a digest over the site (the original guard or consumer and its rewrite, the
  consumer's source, the harness's mutation text), the named test's source, the subtest, and for each such exception
  its qualified class, normalised message and origin expression (the innermost frame inside the repository: file,
  qualified function and the exact source text of the expression; and the innermost frame outside it, by file name and
  function). Any change to any of these gives a new commitment, which no approval matches: ``SUSPECT`` until reviewed.
  An approval also restates the site, guard, test, subtest and summary it covers, checked against the record, so the
  table says in words what each reviewer approved.

A run that did not load, ran nothing, did not apply the mutation, or skipped a test (or had an expected failure or an
unexpected success) is ``BROKEN``; one with no failing record ``SURVIVED``. A site takes the worst verdict of its
records (BROKEN, then SUSPECT, then DETECTED). ``Approvals`` refuses two entries with one commitment and reports
approvals never matched (``unused``) and commitments matched by records of different sites or tests (``collisions``);
a harness fails on either.

An assertion helper that catches the refused exception must keep its traceback (``assertRaises`` clears it) and chain it
into the failure (``raise failure from exception``), so its origin can be classified.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import re
import tempfile
import threading
from typing import NamedTuple

# Classes only a defect of the mutant itself raises: an undefined name, a name used before assignment, a syntax or
# indentation error, a failed import. Wherever they are raised, the mutant is broken, never detected.
BROKEN_CLASSES = frozenset({'NameError', 'UnboundLocalError', 'SyntaxError', 'IndentationError', 'TabError',
                            'ImportError', 'ModuleNotFoundError'})
VERDICTS = ('DETECTED', 'SUSPECT', 'BROKEN', 'SURVIVED')

# A harness runs its bootstrap as a file of its own, not through ``python -c``: code compiled from a string (a dataclass's
# generated ``__init__``) also reports the file ``'<string>'``, and only the bootstrap is the mutant's own text. The
# prefix restores ``python -c``'s import path: the working directory first.
BOOTSTRAP_PREFIX = "import sys as _sys\n_sys.path[0] = ''\n"

RECORDER = r'''
import itertools as _itertools, os as _os, traceback as _traceback, unittest as _unittest
_UNITTEST_DIR = _os.path.dirname(_os.path.abspath(_unittest.__file__)) + _os.sep

def _frames(error):
    """Every frame of the exception's traceback, outermost first, with the full position of the executing expression
    (line, end line, and columns as UTF-8 byte offsets, from the code object's position table)."""
    out, tb = [], error.__traceback__
    while tb is not None:
        code = tb.tb_frame.f_code
        position = (None, None, None, None)
        if tb.tb_lasti >= 0:
            position = next(_itertools.islice(code.co_positions(), tb.tb_lasti // 2, None), position)
        line = position[0] if position[0] is not None else tb.tb_lineno
        out.append(dict(file=code.co_filename, function=getattr(code, 'co_qualname', code.co_name), line=line,
                        end_line=position[1], col=position[2], end_col=position[3],
                        unittest=_os.path.abspath(code.co_filename).startswith(_UNITTEST_DIR)))
        tb = tb.tb_next
    return out

def _message(error):
    try:
        return str(error)
    except Exception as failure:
        return '<str() raised %s>' % type(failure).__name__

def _graph(root):
    """Every exception reachable from ``root`` through __cause__, __context__ and exception-group members, each once
    (cycles detected by identity), in breadth-first order; links refer to positions in the list."""
    order, index = [root], {id(root): 0}
    def ref(other):
        if other is None:
            return None
        if id(other) not in index:
            index[id(other)] = len(order)
            order.append(other)
        return index[id(other)]
    nodes, i = [], 0
    while i < len(order):
        error = order[i]
        i += 1
        cause, context = ref(error.__cause__), ref(error.__context__)
        members = getattr(error, 'exceptions', None)
        group = [ref(m) for m in members] if type(members) is tuple else []
        kind = type(error)
        nodes.append(dict(cls=kind.__name__, qualname=kind.__module__ + '.' + kind.__qualname__,
                          assertion=isinstance(error, AssertionError), message=_message(error), cause=cause,
                          context=context, suppress_context=bool(error.__suppress_context__), group=group,
                          frames=_frames(error)))
    return nodes

def record_run(test_ids):
    records = []
    def add(test, subtest, outcome, err=None, reason=None):
        entry = dict(test=test.id(), subtest=None if subtest is None else str(subtest), outcome=outcome)
        if err is not None:
            entry['chain'] = _graph(err[1])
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
        def addSkip(self, test, reason):
            subtest = test if type(test).__name__ == '_SubTest' else None
            add(test.test_case if subtest is not None else test, subtest, 'SKIP', reason=reason)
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
            records.append(dict(test=name, subtest=None, outcome='LOAD_ERROR', chain=_graph(error),
                                traceback=_traceback.format_exc()))
    result = _Recorder()
    suite.run(result)
    return dict(records=records, run=result.testsRun, loaded=loaded)
'''


def line_span(old_line, new_line):
    """(start, end) UTF-8 byte offsets of the text a one-line rewrite wrote into ``new_line``: what remains between the
    longest common byte prefix and the longest common byte suffix. A pure deletion gives an empty span at its point."""
    old, new = old_line.encode('utf-8'), new_line.encode('utf-8')
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    end_new, end_old = len(new), len(old)
    while end_new > start and end_old > start and old[end_old - 1] == new[end_new - 1]:
        end_new, end_old = end_new - 1, end_old - 1
    return start, end_new


def written_spans(old_text, new_text):
    """[(line, start, end)] for every byte span ``new_text`` holds that ``old_text`` did not (lines 1-based, columns
    UTF-8 byte offsets). A line replaced one-for-one contributes its ``line_span``; a line inserted, or one of a group
    replaced unevenly, is written entirely. Deleted lines write nothing."""
    old, new = old_text.split('\n'), new_text.split('\n')
    spans = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == 'replace' and i2 - i1 == j2 - j1:
            spans.extend((j1 + k + 1, *line_span(old[i1 + k], new[j1 + k])) for k in range(j2 - j1))
        elif tag in ('replace', 'insert'):
            spans.extend((j + 1, 0, len(new[j].encode('utf-8')) + 1) for j in range(j1, j2))
    return spans


def function_source(text, qualname):
    """The source lines of the function or method ``qualname`` (dotted through classes and functions) in ``text``, from
    its first decorator to the end of its last line (a trailing comment included), or None when it is not defined
    exactly once."""
    found, lines = [], text.split('\n')

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                if name == qualname and not isinstance(child, ast.ClassDef):
                    first = min([child.lineno] + [d.lineno for d in child.decorator_list])
                    found.append('\n'.join(lines[first - 1:child.end_lineno]))
                visit(child, name + '.')
    visit(ast.parse(text), '')
    return found[0] if len(found) == 1 else None


def call_positions(text, function, callee):
    """[(line, col, end_line, end_col)] of each call of the name ``callee`` inside the function ``function`` in
    ``text`` (columns as UTF-8 byte offsets, as a traceback reports the executing call)."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function:
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == callee:
                    out.append((call.lineno, call.col_offset, call.end_lineno, call.end_col_offset))
    return out


def file_key(filename):
    """A filename as a lookup key: the real path of a file, a pseudo file name such as ``'<string>'`` as it is."""
    return filename if not filename or filename.startswith('<') else os.path.realpath(filename)


def write_bootstrap(directory, text):
    """Write a harness's bootstrap into ``directory``; return its path, the file its frames report."""
    path = os.path.join(directory, 'mutation_bootstrap.py')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(text)
    return path


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class Mutant:
    """What one mutation run executed. ``sources``: filename -> the text the child actually compiled for it (files not
    listed are read from disk). ``written``: filename -> [(line, start, end)] byte spans the mutation wrote. ``whole``:
    filenames the mutation wrote entirely (the harness's bootstrap file). ``passthrough``: positions
    (filename, line, col, end_line, end_col) of calls in written text that only hand control to unmodified code (a
    wrapper calling the original consumer); an exception passing through one is classified by its other frames.
    ``test_files``: the test files; ``helpers``: qualified names of the designated assertion helpers in them (see
    ``by_test``)."""

    def __init__(self, *, root, test_files, helpers=(), sources=None, written=None, whole=(), passthrough=()):
        self.root = os.path.realpath(root)
        self.helpers = frozenset(helpers)
        self.test_files = {file_key(str(f)) for f in test_files}
        self.sources = {file_key(str(k)): v for k, v in (sources or {}).items()}
        self.written = {file_key(str(k)): list(v) for k, v in (written or {}).items()}
        self.whole = {file_key(str(f)) for f in whole}
        self.passthrough = {(file_key(str(p[0])), *p[1:]) for p in passthrough}
        self._disk = {}

    def source(self, filename):
        filename = file_key(filename)
        if filename in self.sources:
            return self.sources[filename]
        if filename not in self._disk:
            try:
                with open(filename, encoding='utf-8') as handle:
                    self._disk[filename] = handle.read()
            except (OSError, UnicodeDecodeError, ValueError):
                self._disk[filename] = None
        return self._disk[filename]

    def segment(self, frame):
        """The exact source text of the frame's executing expression, or None when its position or file is unknown."""
        line, end_line, col, end_col = frame['line'], frame['end_line'], frame['col'], frame['end_col']
        text = self.source(frame['file'])
        if text is None or None in (line, end_line, col, end_col):
            return None
        lines = text.split('\n')
        if not 1 <= line <= end_line <= len(lines):
            return None
        chunks = [lines[n - 1].encode('utf-8') for n in range(line, end_line + 1)]
        if line == end_line:
            chunks = [chunks[0][col:end_col]]
        else:
            chunks[0], chunks[-1] = chunks[0][col:], chunks[-1][:end_col]
        return b'\n'.join(chunks).decode('utf-8', 'replace')

    def frame_written(self, frame):
        """True when the frame's executing expression overlaps written text, False when it does not, None when that
        cannot be decided (a position is incomplete in a file the mutation changed)."""
        file = file_key(frame['file'])
        if (file, frame['line'], frame['col'], frame['end_line'], frame['end_col']) in self.passthrough:
            return False
        if file in self.whole:
            return True
        spans = self.written.get(file)
        if not spans:
            return False
        line, end_line, col, end_col = frame['line'], frame['end_line'], frame['col'], frame['end_col']
        if None in (line, end_line, col, end_col):
            return None
        for written_line, start, end in spans:
            if line <= written_line <= end_line:
                low = col if written_line == line else 0
                high = end_col if written_line == end_line else float('inf')
                if (low < start < high) if start == end else (low < end and start < high):
                    return True
        return False

    def relative(self, filename):
        """A file relative to the repository root, or None when it lies outside it."""
        if not filename or filename.startswith('<'):
            return None
        relative = os.path.relpath(file_key(filename), self.root)
        return None if relative.startswith(os.pardir) else relative

    def by_test(self, link, test):
        """Whether an assertion failure is the named test's own evidence: raised by the test's own assertions or a
        designated assertion helper (``helpers``), with no production frame between the named test and the asserting
        frame. From the named test's frame (its qualified name, in a test file) inward, every frame inside the
        repository must be in a test file and be the named test's own frame or a designated helper; frames outside the
        repository (unittest, the standard library, an assertion library) are passed over. Nothing else is trusted: an
        assertion in a function or lambda nested in the test (a callback, possibly called later through a lazy value
        production returned), a fixture, a fake or an undesignated helper does not count; one that genuinely
        establishes required behaviour is designated or reviewed individually."""
        if not link['assertion']:
            return False
        named = '.'.join(test.split('.')[-2:])
        frames = link['frames']
        start = next((i for i, f in enumerate(frames)
                      if f['function'] == named and file_key(f['file']) in self.test_files), None)
        if start is None:
            return False
        for frame in frames[start:]:
            if self.relative(frame['file']) is None:
                continue
            function = frame['function']
            if file_key(frame['file']) not in self.test_files or not (
                    function == named or function in self.helpers):
                return False
        return True


def normalised(message, root):
    message = re.sub(r'0x[0-9a-fA-F]+', '0x?', message)
    for prefix, name in ((os.path.realpath(root), '<repo>'), (os.path.realpath(tempfile.gettempdir()), '<tmp>'),
                         (tempfile.gettempdir(), '<tmp>')):
        message = message.replace(prefix, name)
    return message


def commitment(material):
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True).encode('ascii')).hexdigest()


class Approval(NamedTuple):
    """A reviewer's classification of one record's exceptions as the refusal the contract requires before that
    operation. ``commitment`` is authoritative; the other fields restate it in words and must match the record."""
    commitment: str
    site: str
    guard: str
    test: str
    subtest: object
    summary: str
    reason: str


class Approvals:
    """An approval table. Refuses two entries with one commitment; records which records each approval matched."""

    def __init__(self, entries):
        self.entries = {}
        for entry in entries:
            if type(entry) is not Approval:
                raise TypeError('an approval table holds Approval entries')
            if re.fullmatch(r'[0-9a-f]{64}', entry.commitment) is None or not entry.reason.strip():
                raise ValueError('an approval needs a 64-hex commitment and a written reason: %r' % (entry,))
            if entry.commitment in self.entries:
                raise ValueError('two approvals share the commitment ' + entry.commitment)
            self.entries[entry.commitment] = entry
        self._lock = threading.Lock()
        self.matched = {}

    def reset(self):
        with self._lock:
            self.matched = {}

    def match(self, key, identity, words):
        """The approval for ``key`` when its restated fields equal ``words``; None otherwise (with the reason)."""
        entry = self.entries.get(key)
        if entry is None:
            return None, 'no approval for this commitment'
        if (entry.site, entry.guard, entry.test, entry.subtest, entry.summary) != words:
            return None, 'the approval with this commitment restates another site, test or summary'
        with self._lock:
            self.matched.setdefault(key, set()).add(identity)
        return entry, None

    def unused(self):
        return sorted(set(self.entries) - set(self.matched))

    def collisions(self):
        return {key: sorted(ids) for key, ids in self.matched.items() if len(ids) > 1}


class Site(NamedTuple):
    """One mutation site: ``identity`` is unique within its harness (a guard's file and line), ``name`` and ``guard``
    are the words an approval restates, ``material`` is what its commitment covers."""
    identity: str
    name: str
    guard: str
    material: dict


EMPTY = Approvals(())


def _origin(link, mutant):
    frames = link['frames']
    inside = next((f for f in reversed(frames) if mutant.relative(f['file']) is not None), None)
    outside = frames[-1] if frames and mutant.relative(frames[-1]['file']) is None else None
    expression = None if inside is None else mutant.segment(inside)
    return dict(file=None if inside is None else mutant.relative(inside['file']),
                function=None if inside is None else inside['function'], expression=expression,
                outside=None if outside is None else [os.path.basename(outside['file']), outside['function']])


def classify_record(record, mutant, approvals, site, test_sources):
    """(verdict, finding) for one failing record."""
    chain = record.get('chain') or []
    finding = dict(test=record['test'], subtest=record.get('subtest'), outcome=record['outcome'])
    if not chain:
        return 'BROKEN', dict(finding, reason='a failure with no exception recorded')
    broken = sorted({link['cls'] for link in chain} & BROKEN_CLASSES)
    if broken:
        return 'BROKEN', dict(finding, reason='the exception graph holds ' + ', '.join(broken))
    ambiguous = []
    for link in chain:
        for frame in link['frames']:
            state = mutant.frame_written(frame)
            if state:
                return 'BROKEN', dict(finding, reason=f"{link['qualname']} was raised by or passed through text the "
                                                      f"mutation wrote ({frame['file']}:{frame['line']}, "
                                                      f"{frame['function']})")
            if state is None:
                ambiguous.append(f"{frame['file']}:{frame['line']}")
    if ambiguous:
        return 'SUSPECT', dict(finding, reason='incomplete positions in changed files: ' + ', '.join(ambiguous))
    others = [link for link in chain if not mutant.by_test(link, record['test'])]
    if not others:
        return 'DETECTED', dict(finding, reason="assertion failures raised by the tests")
    links = []
    for link in others:
        origin = _origin(link, mutant)
        if origin['expression'] is None or not origin['expression'].strip():
            return 'SUSPECT', dict(finding, reason=f"the origin expression of {link['qualname']} is unknown")
        links.append(dict(exception=link['qualname'], message=normalised(link['message'], mutant.root), origin=origin))
    test_source = test_sources(record['test'])
    if test_source is None:
        return 'SUSPECT', dict(finding, reason='the source of the test is unknown')
    material = dict(site=site.material, test=record['test'], test_source=sha256_text(test_source),
                    subtest=record.get('subtest'), exceptions=links)
    key = commitment(material)
    summary = '; '.join(f"{l['exception']} from `{l['origin']['expression']}` in {l['origin']['file']}:"
                        f"{l['origin']['function']}" for l in links)
    words = (site.name, site.guard, record['test'], record.get('subtest'), summary)
    finding.update(commitment=key, site=site.name, guard=site.guard, summary=summary, material=material)
    entry, why = approvals.match(key, (site.identity, record['test'], record.get('subtest')), words)
    if entry is None:
        return 'SUSPECT', dict(finding, reason=why)
    return 'DETECTED', dict(finding, reason='approved: ' + entry.reason)


def classify(report, mutant, approvals=EMPTY, site=None, test_sources=lambda test: None):
    """The site's verdict and one finding per non-passing record. ``report`` is ``record_run``'s result plus
    ``applied`` (whether, or how, the mutation was applied)."""
    site = Site('', '', '', {}) if site is None else site
    if not report.get('loaded') or report.get('run', 0) == 0 or not report.get('applied'):
        return 'BROKEN', [dict(reason='not loaded, nothing run, or the mutation was not applied')]
    findings = []
    for record in report.get('records', []):
        if record['outcome'] in ('LOAD_ERROR', 'SKIP', 'EXPECTED_FAILURE', 'UNEXPECTED_SUCCESS'):
            findings.append(dict(test=record['test'], subtest=record.get('subtest'), outcome=record['outcome'],
                                 verdict='BROKEN', reason='outcome ' + record['outcome']))
        elif record['outcome'] in ('FAIL', 'ERROR'):
            verdict, finding = classify_record(record, mutant, approvals, site, test_sources)
            findings.append(dict(finding, verdict=verdict))
    verdicts = {f['verdict'] for f in findings}
    for verdict in ('BROKEN', 'SUSPECT', 'DETECTED'):
        if verdict in verdicts:
            return verdict, findings
    return 'SURVIVED', findings


def counts(results):
    return {verdict: sum(1 for r in results if r['cls'] == verdict) for verdict in VERDICTS}
