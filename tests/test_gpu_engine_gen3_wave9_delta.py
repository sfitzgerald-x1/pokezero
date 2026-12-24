"""Gen 3 wave 9 (W18, W22): transition.py and state.py differ from Wave 8 by exactly the declared edits; no JAX import."""
from __future__ import annotations

import ast
import unittest

from tests import gpu_engine_gen3_wave9_delta as wave9

SOURCES = (
    ('transition.py', wave9.W18_W22_TRANSITION_DELTA, wave9.BEFORE_W18_TRANSITION_SHA256),
    ('state.py', wave9.W18_STATE_DELTA, wave9.BEFORE_W18_STATE_SHA256),
)
# (file, good text occurring once in the live source, bad replacement): plausible wrong integrations, each inside a
# declared edit, so the reversal no longer reaches Wave 8's identity.
MUTANTS = {
    'saved crit_third copy not replayed on a resumed turn': (
        'transition.py', 'jnp.where(resuming[:,None,None],state.crit_third_draws,crit_third_draws)', 'crit_third_draws'),
    'crit_third copy not saved while suspended': (
        'transition.py', 'crit_third_draws=jnp.where(defer_residual[:,None,None],crit_third_draws,0))',
        'crit_third_draws=jnp.zeros_like(crit_third_draws))'),
    'later hits all read hit 1 (W18 x W05)': (
        'transition.py', 'third=crit_third_draws[rows,side,_w05_h-1]', 'third=crit_third_draws[rows,side,0]'),
    'later hits lose Metal Powder transformed flag (W22 x W05)': (
        'transition.py', 'physical,transformed=work.transformed[rows,foe])', 'physical,transformed=work.transformed[rows,side])'),
    'Focus Energy restarts on a holder': ('transition.py', '_fe_start=_fe_use & ~_fe_had', '_fe_start=_fe_use'),
    'Focus Energy survives a faint': ('transition.py', 'residual_volatiles.FAINT_CLEAR|FOCUS_ENERGY)', 'residual_volatiles.FAINT_CLEAR)'),
    'saved copy one hit short': ('state.py', 'crit_third_draws=jnp.zeros((b,2,6),jnp.int32))', 'crit_third_draws=jnp.zeros((b,2,5),jnp.int32))'),
    'Focus Energy on the Truant bit': ('state.py', 'FOCUS_ENERGY = 512', 'FOCUS_ENERGY = 256'),
}


def _fields(text, name):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name)
    return [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]


class Wave9DeltaTests(unittest.TestCase):
    def test_undoing_the_declared_edits_gives_wave_8s_exact_sources(self):
        for name, delta, before in SOURCES:
            with self.subTest(name):
                self.assertEqual(wave9.sha256(wave9.undo(wave9.live(name), delta)), before)
        self.assertEqual(wave9.sha256(wave9.before_wave9_transition()), wave9.BEFORE_W18_TRANSITION_SHA256)
        self.assertEqual(wave9.sha256(wave9.before_wave9_state()), wave9.BEFORE_W18_STATE_SHA256)

    def test_the_live_identities_are_measured(self):
        # FAILS (never skips) until the wave-9 pin step fills both literals with measured values.
        for name, expected in (('transition.py', wave9.CURRENT_TRANSITION_SHA256), ('state.py', wave9.CURRENT_STATE_SHA256)):
            with self.subTest(name):
                self.assertIsNotNone(expected, f'the live identity of gpu_engine/{name} is unmeasured (wave-9 pin step)')
                self.assertEqual(wave9.sha256(wave9.live(name)), expected)

    def test_missing_duplicate_and_undeclared_edits_are_refused(self):
        for name, delta, before in SOURCES:
            text = wave9.live(name)
            for index, pair in enumerate(delta):
                with self.subTest(source=name, pair=index):
                    self.assertEqual(text.count(pair[1]), 1)
                    self.assertNotEqual(*pair)
                    for source, steps in ((wave9.undo(text, (pair,)), delta), (text + pair[1], delta), (text, delta + (pair,))):
                        with self.assertRaises(AssertionError) as caught:
                            wave9.undo(source, steps)
                        self.assertIn(repr(pair[1].splitlines()[0]), str(caught.exception))
                    self.assertNotEqual(wave9.sha256(wave9.undo(text, delta[:index] + delta[index + 1:])), before)

    def test_mutants_of_the_declared_edits_are_caught(self):
        sources = {name: (delta, before) for name, delta, before in SOURCES}
        for label, (name, good, bad) in MUTANTS.items():
            with self.subTest(label):
                delta, before = sources[name]
                text = wave9.live(name)
                self.assertEqual(text.count(good), 1)
                try:
                    restored = wave9.sha256(wave9.undo(text.replace(good, bad), delta))
                except AssertionError:
                    continue
                self.assertNotEqual(restored, before)

    def test_both_layouts_only_append_crit_third(self):
        chance, was = _fields(wave9.live('transition.py'), 'ChanceInputs'), _fields(wave9.before_wave9_transition(), 'ChanceInputs')
        self.assertEqual((len(was), was[-1]), (16, 'held_extra'))
        self.assertEqual(chance, was + ['crit_third'])
        state, was = _fields(wave9.live('state.py'), 'BattleState'), _fields(wave9.before_wave9_state(), 'BattleState')
        self.assertEqual((len(was), was[-1]), (113, 'held_extra_draws'))
        self.assertEqual(state, was + ['crit_third_draws'])
        self.assertEqual(_fields(wave9.live('transition.py'), 'MoveTable'), _fields(wave9.before_wave9_transition(), 'MoveTable'))


if __name__ == '__main__':
    unittest.main()
