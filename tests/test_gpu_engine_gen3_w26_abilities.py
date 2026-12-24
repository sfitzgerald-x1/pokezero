"""Gen 3 batch W26 (M13), PROVISIONAL: Role Play, Skill Swap and Psych Up through the step.

Ability order (WIRE-RULINGS M13.R6; copy_moves wire contract 6): Flash Fire's End and the Air Lock / Cloud Nine End's
WeatherChange run BEFORE the new abilities are installed; Truant's clock is kept; no SwitchIn, Intimidate or Trace Start
is synthesised; Wonder Guard fails both. Psych Up copies the seven stages only (never Focus Energy). Stolen members are
W27's (PENDING-REFIT: W27).
"""
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import test_gpu_engine_gen3_w13 as w13  # noqa: E402
import test_gpu_engine_gen3_w26 as w26  # noqa: E402

AB = w26.AB
ROLEPLAY, SKILLSWAP, PSYCHUP, SPLASH = w26.ROLEPLAY, w26.SKILLSWAP, w26.PSYCHUP, w26.SPLASH
ABILITY = lambda side, name: {'ability': [((side, 0), AB[name])]}


class OrderSourceTests(unittest.TestCase):
    """The End effects precede the installation in transition._copy_and_change (source order)."""

    def test_ends_before_install(self):
        from gpu_engine import transition
        code = inspect.getsource(transition._copy_and_change).split('"""', 2)[2]   # the body, without the docstring
        clear = code.index('copy_moves.clear_flash_fire(')
        weather = code.index('forecasting.update(')
        install = code.index('ability=_set_active(work.ability,work,side,swapped.user_ability)')
        self.assertLess(clear, install)
        self.assertLess(weather, install)
        # No Start is synthesised: the entry / Trace / Intimidate machinery is not called from the member path.
        for name in ('intimidate', 'trace', 'arrival.', 'switch_in'):
            self.assertNotIn(name, code.lower())
        # Truant's clock is kept: neither truant_loaf nor the TRUANT bit is written.
        self.assertNotIn('truant_loaf', code)
        self.assertNotIn('TRUANT', code)


class AbilityTests(w26.W26Harness, unittest.TestCase):
    def test_role_play(self):
        """0 Role Play onto Thick Fat from Flash Fire (FLASH_FIRE set): the bit clears, the user gets Thick Fat. 1 the
        target's Wonder Guard: fails. 2 the target's Intimidate: copied, and no Start (side 1's Attack stage unchanged).
        3 equal abilities: fails."""
        from gpu_engine.absorption import FLASH_FIRE
        lanes = [(ROLEPLAY, w13.merge(ABILITY(0, 'flashfire'), w13.bits(0, FLASH_FIRE))),
                 (ROLEPLAY, ABILITY(1, 'wonderguard')),
                 (ROLEPLAY, ABILITY(1, 'intimidate')),
                 (ROLEPLAY, {})]
        state = self.build(lanes)
        s = self.play(state, self.chance(4))
        ability = np.asarray(s.ability)[:, :, 0]
        self.assertEqual(ability[:, 0].tolist(), [AB['thickfat'], AB['thickfat'], AB['intimidate'], AB['thickfat']])
        self.assertEqual(ability[:, 1].tolist(), [AB['thickfat'], AB['wonderguard'], AB['intimidate'], AB['thickfat']])
        self.assertEqual(int(np.asarray(s.volatile)[0, 0, 0]) & int(FLASH_FIRE), 0)
        np.testing.assert_array_equal(np.asarray(s.boosts), np.asarray(state.boosts))

    def test_skill_swap(self):
        """0 Flash Fire (bit set) swaps with Thick Fat: the user's bit clears, abilities exchanged. 1 Wonder Guard on
        the user: fails. (Truant's kept clock: OrderSourceTests; a step case would also run Truant's own residual.)"""
        from gpu_engine.absorption import FLASH_FIRE
        lanes = [(SKILLSWAP, w13.merge(ABILITY(0, 'flashfire'), w13.bits(0, FLASH_FIRE))),
                 (SKILLSWAP, ABILITY(0, 'wonderguard'))]
        state = self.build(lanes)
        s = self.play(state, self.chance(2))
        ability = np.asarray(s.ability)[:, :, 0]
        self.assertEqual(ability[0].tolist(), [AB['thickfat'], AB['flashfire']])
        self.assertEqual(ability[1].tolist(), [AB['wonderguard'], AB['thickfat']])
        self.assertEqual(int(np.asarray(s.volatile)[0, 0, 0]) & int(FLASH_FIRE), 0)

    def test_psych_up_copies_seven_stages_only(self):
        foe = [1, 2, -1, 0, 0, 3, -2]
        lanes = [(PSYCHUP, {'boosts': [((1, 0, i), v) for i, v in enumerate(foe)]})]
        state = self.build(lanes)
        s = self.play(state, self.chance(1))
        self.assertEqual(np.asarray(s.boosts)[0, 0, 0].tolist(), foe)
        np.testing.assert_array_equal(np.asarray(s.volatile)[0, 0], np.asarray(state.volatile)[0, 0])

    def test_role_play_immunity_cures_poison_before_residual(self):
        edits = w13.merge(ABILITY(1, 'immunity'), {'status': [((0, 0), self.m.PSN)]})
        s = self.play(self.build([(ROLEPLAY, edits)]), self.chance(1))
        self.assertEqual(int(s.ability[0, 0, 0]), AB['immunity'])
        self.assertEqual(int(s.status[0, 0, 0]), self.m.NONE)
        self.assertEqual(int(s.hp[0, 0, 0]), 320)

    def test_skill_swap_wakes_nightmare_target_before_its_action(self):
        from gpu_engine.residual_volatiles import NIGHTMARE
        edits = w13.merge(ABILITY(0, 'insomnia'), ABILITY(1, 'immunity'), w13.ASLEEP(1),
                          w13.bits(1, NIGHTMARE), w26.slots(1, [w26.TACKLE]),
                          {'status': [((0, 0), self.m.PSN)]})
        s = self.play(self.build([(SKILLSWAP, edits)]), self.chance(1))
        self.assertEqual(np.asarray(s.ability)[0, :, 0].tolist(), [AB['immunity'], AB['insomnia']])
        self.assertEqual(np.asarray(s.status)[0, :, 0].tolist(), [self.m.NONE, self.m.NONE])
        self.assertEqual(int(s.status_counter[0, 1, 0]), 0)
        self.assertEqual(int(s.volatile[0, 1, 0]) & int(NIGHTMARE), 0)
        self.assertEqual(int(s.last_move[0, 1, 0]), w26.TACKLE)
        self.assertLess(int(s.hp[0, 0, 0]), 320)


class SnatchRefusalTests(unittest.TestCase):
    def test_stolen_psych_up_requires_snatch_admission_in_w27(self):
        from gpu_engine import ported
        import test_gpu_engine_ported_refusal as refusal

        plist = ported.load()
        pool = refusal.Pool(plist)
        pool.vocabulary = refusal.vocabulary_for(plist, ('moves', 'snatch'))
        members = [pool.member(0, 0, moves=('psychup',)), pool.member(1, 0, moves=('snatch',))]
        self.assertEqual(ported.unported(members, pool.vocabulary, ported=plist, require_complete=True),
                         (ported.Finding(1, 0, 'move', 'snatch', 'unported'),))


if __name__ == '__main__':
    unittest.main()
