"""E1 device/B2 parity fixes on the device encoder (workstream P): a transformed mon's BASE_* columns use B2's exact
normalisation. The Early Bird pin and the stall reset at a |cant| line are hook-level and are checked against B2 by the
effect probe's device mode (gpu_engine/effect_probes/e1_earlybird_rest, e1_shedskin_rest_wake, e1_stall_cant_par)."""
import unittest

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import engine_device_observation as e
import test_gpu_engine_device_observation as fixtures


class TransformedBaseStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DeviceObservationTests.setUpClass()
        cls.fixture = fixtures.DeviceObservationTests()
        cls.tables = cls.fixture.tables

    def test_transformed_opponent_base_stats_are_exactly_rounded(self):
        state, view, owners, legal = self.fixture.facts(b=1)
        donor, own = 1, 3   # the fixture vocabulary's gardevoir (donor) and absol
        view = view._replace(species=view.species.at[0, 0].set(own), transformed=j.zeros((1, 6), bool).at[0, 0].set(True),
                             transform_species=j.zeros((1, 6), j.int32).at[0, 0].set(donor))
        out = jax.jit(lambda s, v:e.encode(s, v, self.tables, observer_sides=owners, legal_action_mask=legal))(state, view)
        base = np.asarray(self.tables.base_stats)[donor].astype(np.float64)
        if self.tables.original_hp is not None and int(np.asarray(self.tables.original_hp)[own]):
            base[0] = float(np.asarray(self.tables.original_hp)[own])
        expected = np.minimum(1.0, base / 200.0).astype(np.float32)
        columns = [e._index('BASE_' + n) for n in ('HP', 'ATK', 'DEF', 'SPA', 'SPD', 'SPE')]
        np.testing.assert_array_equal(np.asarray(out.numeric_features)[0, 7, columns], expected)


if __name__ == '__main__':unittest.main()
