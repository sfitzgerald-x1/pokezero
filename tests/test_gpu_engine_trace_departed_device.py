"""The move proof's TRACE-DEPARTED public class on the faint-and-replace route (gpu_engine/move_proof.PUBLIC_CLASSES).

A Trace holder that faints and is replaced keeps its copied ability in the host public fold's ledger; the device carry
clears it, as the simulator does. tests/test_gpu_engine_offfield_copied_ability.py pins that the host fold's v4 encode
ignores the off-field copy on the switch-out and the faint-and-replace routes, and that the device collector's encoder
ignores it on a present off-field slot. This module adds the device encoder's FAINTED off-field slot: a borrowed ability
held there leaves every output unchanged, while the same value on the active slot is written. A consumer that starts
reading it fails here. Search is not covered (see the trace entries of gpu_engine/effect_probe_device.py ALLOWLIST).
"""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class TraceDepartedDeviceTests(unittest.TestCase):
    def test_device_encoder_masks_a_fainted_off_field_borrowed_ability(self):
        import jax
        import numpy as np
        import jax.numpy as j
        from gpu_engine import engine_device_observation as e
        from test_gpu_engine_device_observation import DeviceObservationTests
        DeviceObservationTests.setUpClass()
        fixture = DeviceObservationTests()
        state, public, owners, legal = fixture.facts(b=2)
        # A present, FAINTED, off-field foe (public slot 1) beside the active foe (public slot 0).
        public = public._replace(species=public.species.at[:, 1].set(2), level=public.level.at[:, 1].set(80),
                                 present=public.present.at[:, 1].set(True), fainted=public.fainted.at[:, 1].set(True))
        tables = DeviceObservationTests.tables
        zero = j.zeros((2, 6), j.int32)
        def leaves(foe):
            out = e.encode(state, public._replace(borrowed_ability=foe, own_borrowed_ability=zero), tables,
                           observer_sides=owners, legal_action_mask=legal)
            return [np.asarray(v) for v in jax.tree_util.tree_leaves(out)]
        cleared = leaves(zero)
        for held in (1, 2):   # the fixture's engine abilities: immunity, pressure
            with self.subTest(held=held):
                kept = leaves(zero.at[:, 1].set(held))
                self.assertEqual(len(kept), len(cleared))
                for index, (x, y) in enumerate(zip(kept, cleared)):
                    self.assertEqual((x.dtype, x.shape), (y.dtype, y.shape), f'held {held} leaf {index}')
                    self.assertEqual(x.tobytes(), y.tobytes(), f'held {held} leaf {index} differs')
                active = leaves(zero.at[:, 0].set(held))      # positive control: the active slot is a written input
                self.assertTrue(any(x.tobytes() != y.tobytes() for x, y in zip(active, cleared)))


if __name__ == '__main__':
    unittest.main()
