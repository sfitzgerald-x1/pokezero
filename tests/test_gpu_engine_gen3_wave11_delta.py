"""Gen 3 wave 11 (W26 M13 copy/change moves + pp_ups + lastMoveUsed + conversion_type): transition.py and state.py
differ from Wave 10 by exactly the declared edits; no JAX import."""
from __future__ import annotations

import ast
import unittest

from tests import gpu_engine_gen3_wave11_delta as wave11

SOURCES = (
    ('transition.py', wave11.W26_TRANSITION_DELTA, wave11.BEFORE_WAVE11_TRANSITION_SHA256),
    ('state.py', wave11.W26_STATE_DELTA, wave11.BEFORE_WAVE11_STATE_SHA256),
)


def _fields(text, name):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name)
    return [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]


class Wave11DeltaTests(unittest.TestCase):
    def test_undoing_the_declared_edits_gives_wave_10s_exact_sources(self):
        for name, delta, before in SOURCES:
            with self.subTest(name):
                self.assertEqual(wave11.sha256(wave11.undo(wave11.live(name), delta)), before)
        self.assertEqual(wave11.sha256(wave11.before_wave11_transition()), wave11.BEFORE_WAVE11_TRANSITION_SHA256)
        self.assertEqual(wave11.sha256(wave11.before_wave11_state()), wave11.BEFORE_WAVE11_STATE_SHA256)

    def test_the_live_identities_are_measured(self):
        for name, expected in (('transition.py', wave11.CURRENT_TRANSITION_SHA256),
                               ('state.py', wave11.CURRENT_STATE_SHA256)):
            with self.subTest(name):
                self.assertEqual(wave11.sha256(wave11.live(name)), expected)

    def test_layouts_append_only_w26_fields(self):
        self.assertEqual(_fields(wave11.live('transition.py'), 'ChanceInputs'),
                         _fields(wave11.before_wave11_transition(), 'ChanceInputs') + ['conversion_type'])
        self.assertEqual(_fields(wave11.live('transition.py'), 'MoveTable'),
                         _fields(wave11.before_wave11_transition(), 'MoveTable') + ['copy'])
        state = _fields(wave11.live('state.py'), 'BattleState')
        was = _fields(wave11.before_wave11_state(), 'BattleState')
        self.assertEqual((len(was), was[-1]), (115, 'last_item'))
        self.assertEqual(state, was + ['mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type',
                                       'conversion_type_draws'])


if __name__ == '__main__':
    unittest.main()
