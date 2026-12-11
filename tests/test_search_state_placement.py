"""Exercise per-request buffer placement without starting a device runtime."""
from collections import namedtuple
import unittest
from unittest.mock import Mock

import numpy as np

from gpu_engine.search_state_placement import place_distinct


State = namedtuple("State", ["scalar", "vector", "mask"])
DTYPES = {np.dtype(np.int32), np.dtype(np.bool_)}


class SearchStatePlacementTest(unittest.TestCase):
    def test_transfers_typed_immutable_snapshots_once(self):
        states = [
            State(np.array(1, np.int32), np.array([1], np.int32),
                  np.array([1 + i % 2], np.uint8).view(np.bool_))
            for i in range(32)
        ]

        def put(buffers):
            self.assertEqual(len(buffers), 4)
            for state in states:
                state.vector[0] = 7
            self.assertTrue(all(not b.flags.writeable for b in buffers))
            return buffers

        result = place_distinct(states, State, DTYPES, put)
        self.assertEqual(len({id(state) for state in result}), 32)
        self.assertEqual(result[0].scalar.shape, ())
        self.assertEqual(result[0].vector.shape, (1,))
        self.assertTrue(all(state.vector[0] == 1 for state in result))
        self.assertEqual([state.mask.tobytes() for state in result[:2]], [b"\x01", b"\x02"])
        second = place_distinct(states, State, DTYPES, tuple)
        self.assertEqual(second[0].vector[0], 7)

    def test_declines_partial_or_unsupported_batch_before_transfer(self):
        state = State(np.array(1, np.int32), np.array([1], np.int32), np.array([True]))
        put = Mock(side_effect=AssertionError("unsupported batch reached the device"))
        self.assertIsNone(place_distinct([state] * 31, State, DTYPES, put))
        invalid = state._replace(vector=np.arange(8, dtype=np.int32)[::2])
        self.assertIsNone(place_distinct([state] * 31 + [invalid], State, DTYPES, put))
        put.assert_not_called()
