"""Gen 3 wave 10 (W24 M10 + W20 Lansat/Starf unrefusal): transition.py and state.py differ from Wave 9 by exactly the
declared edits; no JAX import."""
from __future__ import annotations

import ast
import unittest

from tests import gpu_engine_gen3_wave10_delta as wave10

SOURCES = (
    ('transition.py', wave10.W24_W20_TRANSITION_DELTA, wave10.BEFORE_WAVE10_TRANSITION_SHA256),
    ('state.py', wave10.W24_STATE_DELTA, wave10.BEFORE_WAVE10_STATE_SHA256),
)


def _fields(text, name):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name)
    return [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]


class Wave10DeltaTests(unittest.TestCase):
    def test_undoing_the_declared_edits_gives_wave_9s_exact_sources(self):
        for name, delta, before in SOURCES:
            with self.subTest(name):
                self.assertEqual(wave10.sha256(wave10.undo(wave10.live(name), delta)), before)
        self.assertEqual(wave10.sha256(wave10.before_wave10_transition()), wave10.BEFORE_WAVE10_TRANSITION_SHA256)
        self.assertEqual(wave10.sha256(wave10.before_wave10_state()), wave10.BEFORE_WAVE10_STATE_SHA256)

    def test_the_live_identities_are_measured(self):
        for name, expected in (('transition.py', wave10.CURRENT_TRANSITION_SHA256),
                               ('state.py', wave10.CURRENT_STATE_SHA256)):
            with self.subTest(name):
                self.assertEqual(wave10.sha256(wave10.live(name)), expected)

    def test_layouts_append_only_last_item(self):
        self.assertEqual(_fields(wave10.live('transition.py'), 'ChanceInputs'),
                         _fields(wave10.before_wave10_transition(), 'ChanceInputs'))
        self.assertEqual(_fields(wave10.live('transition.py'), 'MoveTable'),
                         _fields(wave10.before_wave10_transition(), 'MoveTable'))
        state = _fields(wave10.live('state.py'), 'BattleState')
        was = _fields(wave10.before_wave10_state(), 'BattleState')
        self.assertEqual((len(was), was[-1]), (114, 'crit_third_draws'))
        self.assertEqual(state, was + ['last_item'])


if __name__ == '__main__':
    unittest.main()
