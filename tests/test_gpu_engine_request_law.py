"""The engine's request law: truth table, refusals, and equivalence with every expression it replaced."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from gpu_engine import request_law as law

# Per game: (active HP of each side, forced_switch per side, done)
ORDINARY = ((100, 100), (False, False), False)
DOUBLE_KO = ((0, 0), (False, False), False)
ONE_SIDED_KO = ((0, 100), (False, False), False)
BATON_PIVOT = ((100, 100), (False, True), False)
TERMINAL = ((0, 100), (False, False), True)


def _state(*games):
    hp = np.zeros((len(games), 2, 6), np.int32)
    for row, (active_hp, _, _) in enumerate(games):
        hp[row, :, 0] = active_hp
        hp[row, :, 1:] = 50                     # eligible benches
    return SimpleNamespace(hp=hp, active=np.zeros((len(games), 2), np.int32),
                           forced_switch=np.asarray([g[1] for g in games], bool),
                           done=np.asarray([g[2] for g in games], bool))


def _law(state, suspended=None):
    with mock.patch.object(law, 'suspended_replacement', lambda state, xp: suspended):
        requests = law.seat_requests(state, done=state.done, xp=np)
    return requests, requests.waiting


def _mask(state, *, switches=True):
    mask = np.zeros(state.forced_switch.shape + (9,), bool)
    mask[..., 4:] = switches
    return mask


class TruthTableTests(unittest.TestCase):
    def _row(self, game, suspended=None):
        state = _state(game)
        requests, waiting = _law(state, None if suspended is None else np.asarray([suspended]))
        return requests.requested[0].tolist(), waiting[0].tolist(), requests

    def test_ordinary(self):
        self.assertEqual(self._row(ORDINARY)[:2], ([True, True], [False, False]))

    def test_double_knock_out_with_eligible_benches(self):
        self.assertEqual(self._row(DOUBLE_KO)[:2], ([True, True], [False, False]))

    def test_one_sided_replacement(self):
        self.assertEqual(self._row(ONE_SIDED_KO)[:2], ([True, False], [False, True]))

    def test_live_baton_pivot(self):
        self.assertEqual(self._row(BATON_PIVOT)[:2], ([False, True], [True, False]))

    def test_hazard_knock_out_suspending_the_other_replacement(self):
        # Both actives are down; the second side's replacement is queued behind the first's entry.
        requested, waiting, requests = self._row(DOUBLE_KO, suspended=(False, True))
        self.assertEqual((requested, waiting), ([True, False], [False, True]))
        self.assertEqual(requests.raw_forced[0].tolist(), [True, True])
        self.assertEqual(requests.suspended[0].tolist(), [False, True])
        self.assertEqual(requests.refused.tolist(), [False])

    def test_terminal(self):
        self.assertEqual(self._row(TERMINAL)[:2], ([False, False], [False, False]))


class RefusalTests(unittest.TestCase):
    def test_only_suspended_seats_is_refused_and_no_ordinary_request_is_manufactured(self):
        state = _state(ONE_SIDED_KO)
        requests, waiting = _law(state, np.asarray([[True, False]]))
        self.assertEqual(requests.refused.tolist(), [True])
        self.assertEqual(requests.requested[0].tolist(), [False, False])
        with self.assertRaises(law.RequestBoundaryError):
            law.check_boundary(requests, _mask(state), live=~state.done, xp=np)

    def test_a_requested_forced_seat_needs_a_legal_replacement(self):
        state = _state(ONE_SIDED_KO)
        requests, _ = _law(state)
        law.check_boundary(requests, _mask(state), live=~state.done, xp=np)
        with self.assertRaises(law.RequestBoundaryError):
            law.check_boundary(requests, _mask(state, switches=False), live=~state.done, xp=np)

    def test_a_raw_mask_is_not_a_request(self):
        state = _state(ONE_SIDED_KO)
        requests, _ = _law(state)
        # The waiting side has legal moves in its raw mask; it is still not requested.
        self.assertTrue(_mask(state)[0, 1].any())
        self.assertFalse(requests.requested[0, 1])

    def test_no_suspension_on_this_engine(self):
        self.assertIsNone(law.suspended_replacement(_state(ORDINARY), xp=np))
        requests = law.seat_requests(_state(ORDINARY), xp=np)
        self.assertIsNone(requests.suspended)
        self.assertIsNone(requests.refused)


def _old_benchmark(state):
    hp = np.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    forced = state.forced_switch | (hp <= 0)
    return (~state.done[:, None]) & (~np.any(forced, axis=1)[:, None] | forced)


def _old_step(state):
    hp = np.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    forced = state.forced_switch | (hp <= 0)
    return forced, np.any(forced, axis=1), ~np.any(forced, axis=1)[:, None] | forced


def _old_panel(state):
    hp = np.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    forced = state.forced_switch | (hp <= 0)
    return np.where(np.any(forced, axis=1)[:, None], forced, True) & ~state.done[:, None]


def _random_state(rng, batch=512):
    hp = rng.integers(-1, 3, size=(batch, 2, 6)).astype(np.int32)
    return SimpleNamespace(hp=hp, active=rng.integers(0, 6, size=(batch, 2)).astype(np.int32),
                           forced_switch=rng.random((batch, 2)) < 0.2, done=rng.random(batch) < 0.2)


class EquivalenceTests(unittest.TestCase):
    """The law equals every expression it replaced, on every combination of its inputs."""

    def test_equals_the_replaced_expressions(self):
        rng = np.random.default_rng(20261214)
        for _ in range(8):
            state = _random_state(rng)
            live = ~state.done
            requests = law.seat_requests(state, done=state.done, xp=np)
            np.testing.assert_array_equal(requests.requested, _old_benchmark(state))
            np.testing.assert_array_equal(requests.requested, _old_panel(state))
            forced, replacement, requested = _old_step(state)
            step = law.seat_requests(state, xp=np)
            np.testing.assert_array_equal(step.forced, forced)
            np.testing.assert_array_equal(step.replacement, replacement)
            np.testing.assert_array_equal(step.requested, requested)
            np.testing.assert_array_equal(law.raw_forced(state, xp=np), forced)
            # The stated semantics of every field.
            live = live[:, None]
            np.testing.assert_array_equal(requests.forced, live & forced)
            np.testing.assert_array_equal(requests.replacement, np.any(live & forced, axis=1))
            np.testing.assert_array_equal(requests.requested,
                                          live & (~requests.replacement[:, None] | requests.forced))
            np.testing.assert_array_equal(requests.waiting, live & requests.replacement[:, None] & ~requests.forced)

    def test_migrated_readers_return_the_law(self):
        from gpu_engine import effect_probe, fidelity
        rng = np.random.default_rng(7)
        state = _random_state(rng, batch=64)
        np.testing.assert_array_equal(
            effect_probe.requested_seats(dict(vars(state))), law.seat_requests(state, done=state.done, xp=np).requested)
        one = SimpleNamespace(**{k: v[:1] for k, v in vars(state).items()})
        np.testing.assert_array_equal(fidelity.requested_seats(one), _old_benchmark(one)[0])

    def test_device_form_equals_the_host_form(self):
        import jax.numpy as jnp
        from gpu_engine.benchmark_device_selfplay import request_seats
        rng = np.random.default_rng(11)
        state = _random_state(rng, batch=128)
        device = SimpleNamespace(**{k: jnp.asarray(v) for k, v in vars(state).items()})
        np.testing.assert_array_equal(np.asarray(request_seats(device)), _old_benchmark(state))
        np.testing.assert_array_equal(np.asarray(law.seat_requests(device, done=device.done).requested),
                                      _old_benchmark(state))


if __name__ == '__main__':
    unittest.main()
