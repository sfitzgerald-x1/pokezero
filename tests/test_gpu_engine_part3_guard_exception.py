"""Part 3's one exact-site exception to the structural guard (tests/replay_rule_guard_exceptions.py).

gpu_engine/pin_gate_witness.derive_witnessed_verdict fails a witnessed verdict whose receipt was read from a simulator
checkout other than the registered one: `elif bindings['showdown_commit'] != pgr.SHOWDOWN_REVISION:
failures.append(...)`. That validates the receipt's identity and selects no battle rule, but the branch does more than
refuse (it records a failure), so the guard's general rule reports it. The exception names that one site by file,
enclosing function and exact AST subtree; these tests show it matches exactly once, that a changed or a duplicated
site fails, that it is not applicable below its layer, and that it drops only its own finding.
"""
from __future__ import annotations

import ast
import unittest
from unittest import mock

from tests import replay_rule_guard_exceptions as exceptions
from tests import replay_rule_search as rs

RELATIVE = 'gpu_engine/pin_gate_witness.py'
SITE = "elif bindings['showdown_commit'] != pgr.SHOWDOWN_REVISION:"
KEY = next(key for key in exceptions.GUARD_EXCEPTIONS if key[0] == RELATIVE)
LANDED = ('part 3',)
FINDING = 'branches on a revision'


def _text():
    return (rs.ROOT / RELATIVE).read_text()


def _site_line(text):
    return next(i for i, line in enumerate(text.splitlines(), 1) if line.strip() == SITE)


class Part3GuardExceptionTests(unittest.TestCase):
    def test_the_entry_names_one_site_with_its_rationale(self):
        entry = exceptions.GUARD_EXCEPTIONS[KEY]
        self.assertEqual(KEY[1], 'derive_witnessed_verdict')
        self.assertEqual(entry, {'reason': FINDING,
                                 'rationale': 'receipt-identity validation; selects no battle rule',
                                 'layers_from': 'part 3'})

    def test_the_site_matches_exactly_once_and_only_its_finding_is_dropped(self):
        text = _text()
        line = _site_line(text)
        findings = rs.guard(text)
        self.assertIn((line, FINDING), findings)
        nodes = exceptions.site_matches(text, KEY)
        self.assertEqual([n.lineno for n in nodes], [line])
        self.assertEqual(exceptions.exempt_findings(RELATIVE, text, findings, LANDED),
                         [f for f in findings if f != (line, FINDING)])
        self.assertEqual(exceptions.exact_site_problems({RELATIVE: text}, LANDED), {})

    def test_a_changed_site_is_not_exempt(self):
        text = _text()
        line = _site_line(text)                         # read from the unchanged source; each change keeps the line
        for old, new in (("bindings['showdown_commit'] != pgr.SHOWDOWN_REVISION",
                          "bindings['showdown_commit'] != str(pgr.SHOWDOWN_REVISION)"),
                         ("is not the registered '\n", "is not the expected '\n")):
            with self.subTest(change=new):
                self.assertEqual(text.count(old), 1)
                changed = text.replace(old, new)
                self.assertEqual(exceptions.site_matches(changed, KEY), [])
                self.assertIn((line, FINDING), exceptions.exempt_findings(RELATIVE, changed, rs.guard(changed), LANDED))
                self.assertIn(KEY, exceptions.exact_site_problems({RELATIVE: changed}, LANDED))

    def test_a_duplicated_site_fails(self):
        text = _text()
        tree = ast.parse(text)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'derive_witnessed_verdict')
        duplicated = text + '\n\n' + ast.get_source_segment(text, function) + '\n'
        self.assertEqual(len(exceptions.site_matches(duplicated, KEY)), 2)
        self.assertIn(KEY, exceptions.exact_site_problems({RELATIVE: duplicated}, LANDED))
        findings = rs.guard(duplicated)
        self.assertEqual(exceptions.exempt_findings(RELATIVE, duplicated, findings, LANDED), findings)

    def test_below_its_layer_the_site_must_not_exist(self):
        text = _text()
        self.assertIn(KEY, exceptions.exact_site_problems({RELATIVE: text}, ('part 1', 'part 2')))
        self.assertNotIn(KEY, exceptions.exact_site_problems(
            {RELATIVE: 'def derive_witnessed_verdict():\n    pass\n'}, ('part 1', 'part 2')))
        findings = rs.guard(text)
        self.assertEqual(exceptions.exempt_findings(RELATIVE, text, findings, ('part 1', 'part 2')), findings)

    def test_descendants_of_an_exempt_site_are_still_scanned(self):
        source = ('def verdict(bindings, simulator_revision):\n'
                  '    failures = []\n'
                  '    if bindings is None:\n'
                  '        failures.append("unread")\n'
                  '    elif bindings.simulator_revision != simulator_revision:\n'
                  '        failures.append("other")\n'
                  '        if simulator_revision == "x":\n'
                  '            value = 1\n')
        exempt = next(n for _, n in exceptions._sites(ast.parse(source)) if n.lineno == 5)
        key = ('authored.py', 'verdict', exceptions.subtree_sha256(exempt))
        entry = {'reason': FINDING, 'rationale': 'authored identity check', 'layers_from': 'part 3'}
        with mock.patch.dict(exceptions.GUARD_EXCEPTIONS, {key: entry}, clear=True):
            findings = rs.guard(source)
            self.assertIn((5, FINDING), findings)
            self.assertIn((7, FINDING), findings)
            self.assertEqual(exceptions.exempt_findings('authored.py', source, findings, LANDED),
                             [f for f in findings if f != (5, FINDING)])


if __name__ == '__main__':
    unittest.main()
