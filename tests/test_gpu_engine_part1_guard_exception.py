"""Part 1's one exact-site exception to the structural guard (tests/replay_rule_guard_exceptions.py).

gpu_engine/private_self_moves.parse_own_moves refuses a supplied OwnMoveHistory built for another simulator revision:
`elif history.simulator_revision != simulator_revision: raise ValueError(...)`. The branch only refuses, but it sits
in an elif chain, so its successor branch is its orelse and the guard's general rule (a refusal with no else) does not
see it as one. The exception names that one site by file, enclosing function and exact AST subtree; these tests show
it matches exactly once, that a changed or a duplicated site fails, that it is not applicable below its layer, and
that it drops only its own finding.
"""
from __future__ import annotations

import ast
import unittest
from unittest import mock

from tests import replay_rule_guard_exceptions as exceptions
from tests import replay_rule_search as rs

RELATIVE = 'gpu_engine/private_self_moves.py'
SITE = 'elif history.simulator_revision != simulator_revision:'
KEY = next(key for key in exceptions.GUARD_EXCEPTIONS if key[0] == RELATIVE)
LANDED = ('part 1',)


def _text():
    return (rs.ROOT / RELATIVE).read_text()


def _site_line(text):
    return next(i for i, line in enumerate(text.splitlines(), 1) if line.strip() == SITE)


class Part1GuardExceptionTests(unittest.TestCase):
    def test_the_entry_names_one_site_with_its_rationale(self):
        entry = exceptions.GUARD_EXCEPTIONS[KEY]
        self.assertEqual(KEY[1], 'parse_own_moves')
        self.assertEqual(entry, {'reason': 'branches on a revision',
                                 'rationale': 'revision mismatch refusal; selects no battle rule',
                                 'layers_from': 'part 1'})

    def test_the_site_matches_exactly_once_and_only_its_finding_is_dropped(self):
        text = _text()
        line = _site_line(text)
        findings = rs.guard(text)
        self.assertIn((line, 'branches on a revision'), findings)
        nodes = exceptions.site_matches(text, KEY)
        self.assertEqual([n.lineno for n in nodes], [line])
        self.assertEqual(exceptions.exempt_findings(RELATIVE, text, findings, LANDED),
                         [f for f in findings if f != (line, 'branches on a revision')])
        self.assertEqual(exceptions.exact_site_problems({RELATIVE: text}, LANDED), {})

    def test_a_changed_site_is_not_exempt(self):
        text = _text()
        for old, new in (('history.simulator_revision != simulator_revision', 'history.simulator_revision != str(simulator_revision)'),
                         ("own move history replays simulator revision", "own move history plays simulator revision")):
            with self.subTest(change=new):
                self.assertEqual(text.count(old), 1)
                changed = text.replace(old, new)
                line = _site_line(text)                 # the change keeps the site on its line
                self.assertEqual(exceptions.site_matches(changed, KEY), [])
                self.assertIn((line, 'branches on a revision'),
                              exceptions.exempt_findings(RELATIVE, changed, rs.guard(changed), LANDED))
                self.assertIn(KEY, exceptions.exact_site_problems({RELATIVE: changed}, LANDED))

    def test_a_duplicated_site_fails(self):
        text = _text()
        tree = ast.parse(text)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_own_moves')
        duplicated = text + '\n\n' + ast.get_source_segment(text, function) + '\n'
        self.assertEqual(len(exceptions.site_matches(duplicated, KEY)), 2)
        self.assertIn(KEY, exceptions.exact_site_problems({RELATIVE: duplicated}, LANDED))
        findings = rs.guard(duplicated)
        self.assertEqual(exceptions.exempt_findings(RELATIVE, duplicated, findings, LANDED), findings)

    def test_below_its_layer_the_site_must_not_exist(self):
        text = _text()
        self.assertIn(KEY, exceptions.exact_site_problems({RELATIVE: text}, ()))
        self.assertEqual(exceptions.exact_site_problems({RELATIVE: 'def parse_own_moves():\n    pass\n'}, ()), {})
        findings = rs.guard(text)
        self.assertEqual(exceptions.exempt_findings(RELATIVE, text, findings, ()), findings)

    def test_descendants_of_an_exempt_site_are_still_scanned(self):
        source = ('def chosen(history, simulator_revision):\n'
                  '    if history is None:\n'
                  '        pass\n'
                  '    elif history.simulator_revision != simulator_revision:\n'
                  '        raise ValueError("refused")\n'
                  '    elif history.other:\n'
                  '        if simulator_revision == "x":\n'
                  '            value = 1\n')
        exempt = next(n for _, n in exceptions._sites(ast.parse(source)) if n.lineno == 4)
        key = ('authored.py', 'chosen', exceptions.subtree_sha256(exempt))
        entry = {'reason': 'branches on a revision', 'rationale': 'authored refusal', 'layers_from': 'part 1'}
        with mock.patch.dict(exceptions.GUARD_EXCEPTIONS, {key: entry}, clear=True):
            findings = rs.guard(source)
            self.assertIn((4, 'branches on a revision'), findings)
            self.assertIn((7, 'branches on a revision'), findings)
            self.assertEqual(exceptions.exempt_findings('authored.py', source, findings, LANDED),
                             [f for f in findings if f != (4, 'branches on a revision')])


if __name__ == '__main__':
    unittest.main()
