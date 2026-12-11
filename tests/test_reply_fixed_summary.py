import unittest
import importlib.util
import numpy as np

from gpu_engine import reply_fixed_summary as summary


class SummaryTests(unittest.TestCase):
    def fixture(self):
        n = 8
        return dict(source=np.zeros(n, int), replay=np.ones(n, int), seat=np.zeros(n, int),
                    turn=np.array([1, 2, 2, 3, 4, 5, 6, 7]), kind=np.zeros(n, int),
                    label=np.array([0, 0, 0, 4, -1, 1, 1, 0]), legal=np.ones((n, 9), bool),
                    move=np.array([10, 10, 10, 0, 0, 20, 20, 30]),
                    species=np.ones(n, int), threatened=np.ones(n, bool))

    def test_strict_past_and_duplicate_turns(self):
        a = self.fixture()
        x, stats = summary.counters(**a)
        np.testing.assert_array_equal(x[0], 0)
        np.testing.assert_array_equal(x[1], x[2])
        self.assertEqual(stats['duplicate_observations'], 1)
        self.assertEqual(x[3, 4], 1)
        self.assertEqual(x[3, 5], 1 / 64)
        self.assertAlmostEqual(x[4, 0], 1 / 3)
        self.assertEqual(x[4, 1], 3 / 64)
        self.assertEqual(x[6, 5], 1 / 64)  # partial row reset the move comparison

    def test_current_and_future_choices_cannot_change_features(self):
        a = self.fixture(); expected, _ = summary.counters(**a)
        for cutoff in np.unique(a['turn']):
            b = {k: v.copy() for k, v in a.items()}
            future = b['turn'] >= cutoff
            b['label'][future] = 8
            b['move'][future] = 99
            actual, _ = summary.counters(**b)
            np.testing.assert_array_equal(actual[a['turn'] <= cutoff], expected[a['turn'] <= cutoff])

    def test_source_game_player_reset(self):
        a = self.fixture()
        for field in ('source', 'replay', 'seat'):
            b = {k: v.copy() for k, v in a.items()}
            b[field][4:] += 1
            x, _ = summary.counters(**b)
            np.testing.assert_array_equal(x[4], 0)

    def test_row_permutation_invariant_between_turns(self):
        a = self.fixture(); expected, _ = summary.counters(**a)
        order = np.array([7, 0, 4, 3, 1, 2, 6, 5])
        actual, _ = summary.counters(**{k: v[order] for k, v in a.items()})
        np.testing.assert_array_equal(actual[np.argsort(order)], expected)

    def test_move_identity_not_move_slot(self):
        a = self.fixture(); a['label'][1:3] = 3
        x, _ = summary.counters(**a)
        self.assertEqual(x[3, 4], 1)
        a['move'][1:3] = 11
        y, _ = summary.counters(**a)
        self.assertEqual(y[3, 4], 0)

    def test_forced_and_partial_do_not_estimate_switch_preference(self):
        a = self.fixture(); a['legal'][0, 4:] = False
        a['legal'][3, :4] = False
        x, _ = summary.counters(**a)
        self.assertEqual(x[1, 1], 0)
        self.assertEqual(x[4, 0], 0)
        self.assertEqual(x[4, 1], 1 / 64)
        self.assertEqual(x[5, 1], 1 / 64)

    def test_public_type_proxy_respects_dual_types_and_padding(self):
        chart = np.ones((4, 4)); chart[1, 2] = 2; chart[1, 3] = .5
        own = np.array([[2, 0], [2, 3], [0, 0], [2, 0]])
        other = np.array([[1, 0], [1, 0], [1, 0], [0, 0]])
        np.testing.assert_array_equal(summary.adverse_matchup(own, other, chart), [True, False, False, False])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional torch runtime')
    def test_initial_adapter_is_zero_and_trainable(self):
        import torch
        from types import SimpleNamespace
        make, _ = summary.build(torch)
        class Base(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(window_size=1, embedding_dim=8, token_type_vocab_size=4)
                self.encoder = torch.nn.Identity()
                self.temporal_gru = None
                self.numeric_projection = torch.nn.Linear(40, 8)
        model = make(Base(), True)
        values = torch.randn(5, len(summary.FEATURES))
        all_tokens, action_tokens = model.history(values)
        self.assertEqual(float(all_tokens.detach().abs().max()), 0)
        self.assertEqual(float(action_tokens.detach().abs().max()), 0)
        (all_tokens.sum() + action_tokens.sum()).backward()
        self.assertGreater(float(model.history.to_all.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.requires_grad for p in model.history.parameters()))


if __name__ == '__main__':
    unittest.main()
