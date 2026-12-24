"""Gen 3 wave 13 (W25 M12 Metronome / Assist / Mirror Move / Nature Power + caller_pick / metronome):
transition.py and state.py differ from Wave 12 by exactly the declared edits; no JAX import."""
from __future__ import annotations

import ast
import unittest

from tests import gpu_engine_gen3_wave13_delta as wave13

SOURCES = (
    ('transition.py', wave13.W25_TRANSITION_DELTA + wave13.CLOSURE_TRANSITION_DELTA, wave13.BEFORE_WAVE13_TRANSITION_SHA256),
    ('state.py', wave13.W25_STATE_DELTA, wave13.BEFORE_WAVE13_STATE_SHA256),
)


def _fields(text, name):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name)
    return [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]


class Wave13DeltaTests(unittest.TestCase):
    def test_undoing_the_declared_edits_gives_wave_12s_exact_sources(self):
        for name, delta, before in SOURCES:
            with self.subTest(name):
                self.assertEqual(wave13.sha256(wave13.undo(wave13.live(name), delta)), before)
        self.assertEqual(wave13.sha256(wave13.before_wave13_transition()), wave13.BEFORE_WAVE13_TRANSITION_SHA256)
        self.assertEqual(wave13.sha256(wave13.before_wave13_state()), wave13.BEFORE_WAVE13_STATE_SHA256)

    def test_the_live_identities_are_measured(self):
        for name, expected in (('transition.py', wave13.CURRENT_TRANSITION_SHA256),
                               ('state.py', wave13.CURRENT_STATE_SHA256)):
            with self.subTest(name):
                self.assertEqual(wave13.sha256(wave13.live(name)), expected)

    def test_layouts_append_only_w25_fields(self):
        self.assertEqual(_fields(wave13.live('transition.py'), 'ChanceInputs'),
                         _fields(wave13.before_wave13_transition(), 'ChanceInputs') + ['caller_pick', 'metronome'])
        self.assertEqual(_fields(wave13.live('transition.py'), 'MoveTable'),
                         _fields(wave13.before_wave13_transition(), 'MoveTable') + ['callers'])
        state = _fields(wave13.live('state.py'), 'BattleState')
        was = _fields(wave13.before_wave13_state(), 'BattleState')
        self.assertEqual((len(was), was[-1]), (121, 'bounce_accuracy_draws'))
        self.assertEqual(state, was + ['last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker',
                                       'caller_pick_draws', 'metronome_draws'])


if __name__ == '__main__':
    unittest.main()
