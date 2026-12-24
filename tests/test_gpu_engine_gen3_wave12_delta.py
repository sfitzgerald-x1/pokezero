"""Gen 3 wave 12 (W27 M15 Snatch / Magic Coat + G9 bounce_accuracy): transition.py and state.py
differ from Wave 11 by exactly the declared edits; no JAX import."""
from __future__ import annotations

import ast
import unittest

from tests import gpu_engine_gen3_wave12_delta as wave12

SOURCES = (
    ('transition.py', wave12.W27_TRANSITION_DELTA, wave12.BEFORE_WAVE12_TRANSITION_SHA256),
    ('state.py', wave12.W27_STATE_DELTA, wave12.BEFORE_WAVE12_STATE_SHA256),
)


def _fields(text, name):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name)
    return [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]


class Wave12DeltaTests(unittest.TestCase):
    def test_undoing_the_declared_edits_gives_wave_11s_exact_sources(self):
        for name, delta, before in SOURCES:
            with self.subTest(name):
                self.assertEqual(wave12.sha256(wave12.undo(wave12.live(name), delta)), before)
        self.assertEqual(wave12.sha256(wave12.before_wave12_transition()), wave12.BEFORE_WAVE12_TRANSITION_SHA256)
        self.assertEqual(wave12.sha256(wave12.before_wave12_state()), wave12.BEFORE_WAVE12_STATE_SHA256)

    def test_the_live_identities_are_measured(self):
        for name, expected in (('transition.py', wave12.CURRENT_TRANSITION_SHA256),
                               ('state.py', wave12.CURRENT_STATE_SHA256)):
            with self.subTest(name):
                self.assertEqual(wave12.sha256(wave12.live(name)), expected)

    def test_layouts_append_only_w27_fields(self):
        self.assertEqual(_fields(wave12.live('transition.py'), 'ChanceInputs'),
                         _fields(wave12.before_wave12_transition(), 'ChanceInputs') + ['bounce_accuracy'])
        self.assertEqual(_fields(wave12.live('transition.py'), 'MoveTable'),
                         _fields(wave12.before_wave12_transition(), 'MoveTable') + ['reflect_steal'])
        state = _fields(wave12.live('state.py'), 'BattleState')
        was = _fields(wave12.before_wave12_state(), 'BattleState')
        self.assertEqual((len(was), was[-1]), (120, 'conversion_type_draws'))
        self.assertEqual(state, was + ['bounce_accuracy_draws'])


if __name__ == '__main__':
    unittest.main()
