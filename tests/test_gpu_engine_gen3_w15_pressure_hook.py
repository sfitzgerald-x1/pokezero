"""Gen 3 batch W15, reviewer amendment 1c on the device public PP ledger WITH real belief tables.

tests/test_gpu_engine_gen3_w15_public.py PressureCalledMovePublicTests runs the real step through a harness that passes no
belief tables, so the ledger's Pressure branch (engine_device_public_hooks.move: `extra` only when belief_tables carries
public_foe_targeted and public_pressure) never runs there. This file drives the same two hook calls transition.py makes
for Sleep Talk (the caller line, pp_use=True; the called child line, pp_use=False, count_turn=False,
caller_move=Sleep Talk) with REAL belief tables, observed by the Pressure holder's owner (side 0, observer 0) while side 1
acts. The pattern of the calls and the state is
tests/test_gpu_engine_device_public_move_parity.py
test_sleep_talk_called_move_charges_pressure_extra_pp_to_caller_matching_b2; the belief tables are built as
tests/test_gpu_engine_pursuit_pressure_public_pp.py PursuitPressurePublicPPTests.setUpClass builds them (a reduced
Gen3RandbatSource over the pinned checkout's real source, v4_encoder.compile_encoder over the real dex and the champion
feature masks, engine_device_observation.compile_tables), with a vocabulary-only metadata as the parity test uses, because
the parity test's synthetic dex has no Magnitude, Present or Tri Attack.

Simulator (Showdown 24c80eef): data/mods/gen3/scripts.ts:196-209 deducts Pressure's extra PP from the PP-bearing caller
(Sleep Talk) for each pressureTargets source; sim/pokemon.ts:830-875 gives Magnitude (allAdjacent) and Present, Tri Attack,
Body Slam (normal) the foe as a pressure target and a self move (Rest, Splash) the user; Pressure's onDeductPP returns
nothing when target === source (data/mods/gen4/abilities.ts:377-380). So Sleep Talk is charged 2 for each foe-targeted
called move into a living Pressure holder, 1 without Pressure and 1 for a called self-targeted move; the called slot 0.

Nothing in this file has been run by its author.
"""
import importlib.util
import os
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')

# Engine vocabulary of this file (index = engine move id). Abilities: 1 immunity, 2 pressure.
MOVES = ['_none', 'magnitude', 'present', 'triattack', 'bodyslam', 'rest', 'splash', 'sleeptalk', 'struggle']
IMMUNITY, PRESSURE = 1, 2


@unittest.skipUnless(importlib.util.find_spec('jax') and NODE, 'requires JAX and Node (the real source and dex)')
class PressureCalledMoveHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Construction copied from tests/test_gpu_engine_pursuit_pressure_public_pp.py
        # PursuitPressurePublicPPTests.setUpClass (catalog), with a vocabulary-only metadata as
        # tests/test_gpu_engine_device_public_move_parity.py / test_gpu_engine_device_observation.py use.
        from _showdown_root import engine_showdown_root
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from gpu_engine import engine_device_observation as obs, public_belief, v4_encoder
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import Gen3RandbatSource, RandbatSourceMetadata, load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        root = engine_showdown_root()
        real = load_gen3_randbat_source_cached(root)
        kept = ('snorlax', 'suicune')
        source = Gen3RandbatSource(
            RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'w15-pp-' + real.metadata.source_hash),
            {k: real.universes[k] for k in kept}, move_metadata=real.move_metadata,
            species_metadata=real.species_metadata)
        catalog = v4_encoder.compile_encoder(
            public_belief.compile_source(source), load_showdown_dex_cached(root),
            gen3_category_vocabulary(root, include_feature_pack_v4=True), checkpoint_sha256='a' * 64,
            feature_masks=CHAMPION_CONTRACT['feature_masks'], simulator_revision=ENGINE_MECHANICS_REVISION)
        meta = dict(vocabulary=dict(species=['_none', *kept], types=['_none', 'normal', 'water', 'ghost'],
                                    abilities=['_none', 'immunity', 'pressure'], items=['_none', 'leftovers'],
                                    moves=list(MOVES)))
        cls.belief = obs.compile_tables(meta, catalog=catalog).belief

    def charges(self, belief, called, pressure):
        """move_pp_used [B, 4] of side 1's active as observer 0 reads it after Sleep Talk calls `called` (one engine
        move name per lane); pressure[i]: observer 0's own active holds Pressure (else Immunity)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h, engine_device_trackers as tr
        from gpu_engine.state import empty_state
        b = len(called)
        state = empty_state(b)._replace(
            done=j.zeros(b, bool), species=j.full((b, 2, 6), 1, j.int32), hp=j.full((b, 2, 6), 100, j.int32),
            max_hp=j.full((b, 2, 6), 100, j.int32), level=j.full((b, 2, 6), 80, j.int32),
            ability=j.zeros((b, 2, 6), j.int32).at[:, 0, 0].set(
                j.asarray([PRESSURE if p else IMMUNITY for p in pressure], j.int32)))
        caller = j.full(b, MOVES.index('sleeptalk'), j.int32)
        child = j.asarray([MOVES.index(m) for m in called], j.int32)
        yes = j.ones(b, bool)

        def write(state):
            c = h.initialize(state, belief)
            c = h.move(c, state, 1, caller, yes, pp_use=True)                                        # the caller line
            c = h.move(c, state, 1, child, yes, pp_use=False, count_turn=False, caller_move=caller)  # the called child
            return tr.readout(c.trackers, j.zeros(b, j.int32))
        return np.asarray(jax.jit(write)(state).move_pp_used)[:, 0]

    def test_the_tables_mark_the_called_moves(self):
        """The real catalog's public_foe_targeted: the four foe-targeted moves True, Rest and Sleep Talk False."""
        foe_targeted = np.asarray(self.belief.public_foe_targeted)
        self.assertTrue(foe_targeted[[MOVES.index(m) for m in ('magnitude', 'present', 'triattack', 'bodyslam')]].all())
        self.assertFalse(foe_targeted[[MOVES.index('rest'), MOVES.index('sleeptalk')]].any())
        self.assertTrue(bool(np.asarray(self.belief.public_pressure)[PRESSURE]))
        self.assertFalse(bool(np.asarray(self.belief.public_pressure)[IMMUNITY]))

    def test_sleep_talk_pays_the_extra_for_each_foe_targeted_called_move(self):
        """Magnitude, Present, Tri Attack and the pre-existing Body Slam into Pressure charge Sleep Talk 2; each without
        Pressure 1; the called slot 0."""
        called = ['magnitude', 'magnitude', 'present', 'present', 'triattack', 'triattack', 'bodyslam', 'bodyslam']
        pressure = [True, False] * 4
        used = self.charges(self.belief, called, pressure)
        self.assertEqual(used[:, 0].tolist(), [2, 1, 2, 1, 2, 1, 2, 1])
        self.assertEqual(used[:, 1].tolist(), [0] * 8)

    def test_a_called_self_move_charges_one(self):
        """Rest (target self) into Pressure: Pressure's onDeductPP returns nothing for target === source, so 1."""
        used = self.charges(self.belief, ['rest', 'rest'], [True, False])
        self.assertEqual(used[:, 0].tolist(), [1, 1])
        self.assertEqual(used[:, 1].tolist(), [0, 0])

    def test_without_belief_tables_the_extra_is_never_charged(self):
        """Negative control, the step harness's situation: no tables, so the plain 1 on every lane."""
        called = ['magnitude', 'present', 'triattack', 'bodyslam', 'rest']
        used = self.charges(None, called, [True] * 5)
        self.assertEqual(used[:, 0].tolist(), [1] * 5)
        self.assertEqual(used[:, 1].tolist(), [0] * 5)

    @unittest.expectedFailure
    def test_a_called_splash_into_pressure_charges_one(self):
        """Simulator-correct value: Splash is target self (data/moves.ts Splash), so a called Splash into Pressure
        costs Sleep Talk 1, as the engine's own gpu_engine/pressure.NON_FOE_MOVES charges it.

        EXPECTED FAILURE, open reviewer question: splash is not in pokezero.belief._NEVER_PRESSURED_POOL_MOVES, so the
        public catalog's foe_targeted marks it foe-targeted and both public readers (this device hook and the host
        belief reader) charge 2. Adding it changes the move-catalog contract digest (public_moves.compile_moves puts
        never_pressured in the contract); whether to do so is the reviewer's call. When production adds it, this test
        reports an unexpected success: remove the marker then."""
        used = self.charges(self.belief, ['splash', 'splash'], [True, False])
        self.assertEqual(used[:, 0].tolist(), [1, 1])
        self.assertEqual(used[:, 1].tolist(), [0, 0])


if __name__ == '__main__':
    unittest.main()
