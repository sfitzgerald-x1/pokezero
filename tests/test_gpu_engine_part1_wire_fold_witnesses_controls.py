"""Exactness controls for part 1's knocked_off_item possession views, moved verbatim out of the wire-fold module.

The witnesses and the three views stay in tests/test_replay_rule_part1_wire_fold_witnesses.py, which is outside the
component glob so it is imported once, under its canonical name. This module imports it canonically (tests.-qualified)
and takes only non-TestCase names from it.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from tests import replay_rule_witness as rw
from tests.test_replay_rule_part1_wire_fold_witnesses import (
    view_device_item_held,
    view_pbf_known_item,
    view_v4_item_held,
)


class PossessionViewsAreExactTests(unittest.TestCase):
    """The three possession views report the observed scalar exactly: a fractional output never matches the
    binary expectation it sits next to (0.25 is not 0, 0.75 is not 1), while the exact binary outputs the
    production writers emit still do. Under the earlier int(round(...)) both fractional cases read as matches."""

    def _assert_exact(self, view, make, expected0, expected1):
        self.assertTrue(rw.same(view(make(0.0)), expected0))
        self.assertTrue(rw.same(view(make(1.0)), expected1))
        self.assertFalse(rw.same(view(make(0.25)), expected0))
        self.assertFalse(rw.same(view(make(0.75)), expected1))

    def test_device_item_held_is_not_rounded(self):
        from gpu_engine import engine_device_observation as dev_obs
        from pokezero import showdown as ref
        col = dev_obs._index('ITEM_HELD')

        def make(value):
            numeric = np.zeros((1, 8, col + 1), np.float32)
            numeric[0, 7, col] = value
            return SimpleNamespace(
                numeric_features=numeric,
                categorical_ids=np.zeros((1, 8, ref.CATEGORY_BELIEF_ITEM_OFFSET + 1), np.int32),
                error=np.zeros((1,), np.int32))

        self._assert_exact(view_device_item_held, make,
                           {'item_held': 0, 'revealed_item': '', 'error': 0},
                           {'item_held': 1, 'revealed_item': '', 'error': 0})

    def test_device_error_bitfield_is_not_collapsed(self):
        from gpu_engine import engine_device_observation as dev_obs
        from pokezero import showdown as ref
        col = dev_obs._index('ITEM_HELD')
        obs = SimpleNamespace(
            numeric_features=np.zeros((1, 8, col + 1), np.float32),
            categorical_ids=np.zeros((1, 8, ref.CATEGORY_BELIEF_ITEM_OFFSET + 1), np.int32),
            error=np.full((1,), 2, np.int32))
        self.assertFalse(rw.same(view_device_item_held(obs), {'item_held': 0, 'revealed_item': '', 'error': 1}))
        self.assertTrue(rw.same(view_device_item_held(obs), {'item_held': 0, 'revealed_item': '', 'error': 2}))

    def test_public_belief_known_item_is_not_rounded(self):
        from pokezero import showdown as ref
        col = ref.v4_numeric_index(ref.NUMERIC_REVEALED_ITEM)

        def make(value):
            numeric = np.zeros((1, 8, col + 1), np.float32)
            numeric[0, 7, col] = value
            return SimpleNamespace(observation=SimpleNamespace(
                numeric_features=numeric, admitted=np.ones((1,), bool)))

        self._assert_exact(view_pbf_known_item, make,
                           {'known_item': 0, 'admitted': True}, {'known_item': 1, 'admitted': True})

    def test_v4_item_held_is_not_rounded(self):
        from pokezero import showdown as ref
        col = ref.v4_numeric_index(ref.NUMERIC_ITEM_HELD)

        def make(value):
            numeric = np.zeros((1, 8, col + 1), np.float32)
            numeric[0, 7, col] = value
            return SimpleNamespace(observation=SimpleNamespace(
                numeric_features=numeric, numeric_written=np.ones((1, 8, col + 1), bool),
                admitted=np.ones((1,), bool)))

        self._assert_exact(view_v4_item_held, make,
                           {'item_held': 0, 'written': True, 'admitted': True},
                           {'item_held': 1, 'written': True, 'admitted': True})


if __name__ == '__main__':
    unittest.main()
