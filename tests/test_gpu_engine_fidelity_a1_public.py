"""A1 public ability attribution, isolated for its full device compile."""
import gc
import unittest

import numpy as np

from test_gpu_engine_fidelity_a1 import (
    B, CHARM, CLEARBODY, HYPERCUTTER, INSOMNIA, NONE, REST, SLP, SPLASH, SPORE, VITALSPIRIT, WHITESMOKE,
    FidelityA1Fixture,
)


class FidelityA1PublicTests(FidelityA1Fixture, unittest.TestCase):
    def test_device_reveals_follow_showdown_ability_lines(self):
        """Charm blocked by Clear Body or Hyper Cutter prints -fail [from] ability; at -6 the capped drop
        is zero and nothing prints (White Smoke row). A sleep move into Insomnia prints -immune [from]
        ability (before Sleep Clause's message: the ability handler sorts first by Speed), and Rest by a
        Vital Spirit holder -fail [from] ability. A landed Charm or an ordinary Rest reveals nothing."""
        charm = self.uses(CHARM)
        s = self.build([
            self.merge(charm, {'ability': [((1, 0), CLEARBODY)]}),
            self.merge(charm, {'ability': [((1, 0), HYPERCUTTER)]}),
            self.merge(charm, {'ability': [((1, 0), WHITESMOKE)], 'boosts': [((1, 0, 0), -6)]}),
            self.merge(charm, {'ability': [((1, 0), INSOMNIA)]}),
            self.merge(self.uses(SPORE), {'ability': [((1, 0), INSOMNIA)], 'status': [((1, 3), SLP)]}),
            self.merge(self.uses(SPLASH, REST), {'ability': [((1, 0), VITALSPIRIT)], 'hp': [((1, 0), 150)]}),
            self.merge(self.uses(SPLASH, REST), {'hp': [((1, 0), 150)]}),
        ])
        init = self.t.initialize_with_public(s, self.table)
        actions = self.j.zeros((B, 2), self.j.int32)
        chance = self.chance()
        # Keep the exact arrays; release the eager executables that built them (fixture, public
        # initialisation) before the one B8 compile of step_with_public. Only compiled and tracing caches
        # are dropped: the inputs, the table and every assertion are unchanged.
        self.jax.block_until_ready((init, actions, chance))
        del s
        self.jax.clear_caches()
        gc.collect()
        # The same one B8 compile of step_with_public, in JAX's ahead-of-time spelling (trace and lower, then
        # compile), so the tracing state can be released before the backend compile, where memory peaks.
        stepped = self.jax.jit(lambda st, a, tk, c: self.t.step_with_public(st, a, self.table, tk, chance_inputs=c))
        lowered = stepped.lower(init.state, actions, init.trackers, chance)
        del stepped
        self.jax.clear_caches()
        gc.collect()
        compiled = lowered.compile()
        del lowered
        gc.collect()
        out = compiled(init.state, actions, init.trackers, chance)
        shown = np.asarray(out.trackers.shown_ability)[:, 1, 0]
        self.assertEqual((shown != 0).tolist(), [True, True, False, False, True, True, False, False])
        self.assertEqual(shown[[0, 1, 4, 5]].tolist(), [CLEARBODY, HYPERCUTTER, INSOMNIA, VITALSPIRIT])
        state = out.step.state
        self.assertEqual(np.asarray(state.boosts)[:4, 1, 0, 0].tolist(), [0, 0, -6, -2])
        self.assertEqual(np.asarray(state.status)[[4, 5, 6], 1, 0].tolist(), [NONE, NONE, SLP])
