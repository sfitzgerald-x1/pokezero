import unittest
import importlib.util
import numpy as np

from gpu_engine import reply_fixed_summary as summary


class SummaryTests(unittest.TestCase):
    def fixture(self):
        n = 8
        return dict(source=np.zeros(n, int), replay=np.ones(n, int), seat=np.zeros(n, int),
                    turn=np.array([1, 2, 2, 3, 4, 5, 6, 7]), kind=np.zeros(n, int),
                    label=np.array([0, 0, 0, 4, -1, 1, 1, 0]), opportunity=np.ones(n, bool),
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
        a = self.fixture(); a['opportunity'][0] = False
        a['opportunity'][3] = False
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

    def public_fixture(self):
        from types import SimpleNamespace
        dex = SimpleNamespace(species_info=lambda s: SimpleNamespace(types=('Fire',) if s == 'b' else ('Grass',)),
                              effectiveness=lambda a, b: 2 if a == 'Fire' and 'Grass' in b else 1)
        lines = ['|switch|p1a: A|A|100/100', '|switch|p2a: B|B|100/100',
                 '|turn|1', '|switch|p1a: C|C|100/100', '|move|p2a: B|Ember|p1a: C',
                 '|turn|2', '|move|p1a: C|Tackle|p2a: B', '|move|p2a: B|Ember|p1a: C',
                 '|turn|3', '|move|p1a: C|Tackle|p2a: B', '|move|p2a: B|Ember|p1a: C',
                 '|turn|4', '|switch|p1a: A|A|100/100', '|move|p2a: B|Ember|p1a: A', '|turn|5']
        return lines, dex

    def test_public_prefix_all_suffixes(self):
        lines, dex = self.public_fixture(); expected = summary.public_features(lines, dex)
        for i, line in enumerate(lines):
            if not line.startswith('|turn|'):
                continue
            cutoff = int(line.split('|')[2]); prefix = lines[:i+1]
            for suffix in ([], ['|move|p1a: C|Secret Future Move|p2a: B', '|-item|p1a: C|Choice Band', '|turn|99']):
                actual = summary.public_features(prefix+suffix, dex)
                for key in expected:
                    if key[0] <= cutoff:
                        np.testing.assert_array_equal(actual[key], expected[key])
        self.assertEqual(expected[(2, 0)][1], 0)  # unseen bench cannot imply opportunity
        self.assertEqual(expected[(3, 0)][1], 1/64)
        self.assertEqual(expected[(4, 0)][4], 1)
        self.assertEqual(expected[(5, 0)][0], np.float32(1/3))
        self.assertEqual(expected[(4, 1)][1], 0)  # separate seat, no known bench
        np.testing.assert_array_equal(summary.project_public(expected, [3, 3], [0, 0])[0], expected[(3, 0)])

    def test_public_known_lock_and_faint_excluded(self):
        lines, dex = self.public_fixture()
        at = lines.index('|turn|2'); lines[at:at] = ['|-item|p1a: C|Choice Band', '|-start|p1a: C|Encore']
        x = summary.public_features(lines, dex)
        self.assertEqual(x[(3, 0)][1], 0)
        self.assertEqual(x[(4, 0)][5], 0)  # known Encore is not repeat evidence
        lines, dex = self.public_fixture(); at = lines.index('|turn|3')
        lines[at:at] = ['|faint|p1a: A']
        self.assertEqual(summary.public_features(lines, dex)[(4, 0)][1], 1/64)

    def test_struggle_never_estimates_switch_preference(self):
        lines, dex = self.public_fixture()
        lines = [l.replace('|Tackle|', '|Struggle|') for l in lines]
        x = summary.public_features(lines, dex)
        np.testing.assert_array_equal(x[(4, 0)], np.zeros(6))

    def test_each_public_turn_start_lock_resets_repetition(self):
        # Choice Band locks only after a move made while holding it, so it is revealed a turn earlier.
        for lock, before in (('|-start|p1a: C|Encore', '|turn|3'), ('|-mustrecharge|p1a: C', '|turn|3'),
                             ('|-item|p1a: C|Choice Band|[from] move: Trick', '|turn|2')):
            lines, dex = self.public_fixture(); at = lines.index(before); lines.insert(at, lock)
            x = summary.public_features(lines, dex)
            self.assertEqual(x[(4, 0)][4], 0, lock)
            self.assertEqual(x[(4, 0)][5], 0, lock)
            self.assertEqual(x[(4, 0)][1], 1/64, lock)

    def test_item_acquired_after_moving_does_not_lock_yet(self):
        lines, dex = self.public_fixture(); base = summary.public_features(lines, dex)
        lines.insert(lines.index('|turn|3'), '|-item|p1a: C|Choice Band|[from] move: Trick')
        x = summary.public_features(lines, dex)
        np.testing.assert_array_equal(x[(4, 0)], base[(4, 0)])

    def test_traced_trapping_ability_belongs_to_source_and_tracer_temporarily(self):
        lines, dex = self.public_fixture()
        lines.insert(lines.index('|turn|2'), '|-ability|p1a: C|Arena Trap|Trace|[from] ability: Trace|[of] p2a: B')
        x = summary.public_features(lines, dex)
        self.assertEqual(x[(3, 0)][1], 0)       # B's own revealed Arena Trap traps C
        lines, dex = self.public_fixture()
        lines.insert(lines.index('|turn|2'), '|-ability|p2a: B|Arena Trap|Trace|[from] ability: Trace|[of] p1a: C')
        lines.insert(lines.index('|turn|3'), '|switch|p2a: B|B|100/100')
        x = summary.public_features(lines, dex)
        self.assertEqual(x[(3, 0)][1], 0)       # the tracer traps while it stays in
        self.assertEqual(x[(4, 0)][1], 1/64)    # the traced copy ends when it re-enters

    def test_pursuit_intercept_is_the_seats_move(self):
        lines, dex = self.public_fixture()
        at = lines.index('|turn|3') + 1
        lines[at] = '|move|p1a: C|Pursuit|p2a: B|[from] Pursuit'
        x = summary.public_features(lines, dex)
        self.assertEqual(x[(4, 0)][1], 2/64)
        self.assertEqual(x[(4, 0)][4], 0)
        self.assertEqual(x[(4, 0)][5], 1/64)

    def test_drag_consumes_the_choice_and_forced_replacement_is_not_voluntary(self):
        lines, dex = self.public_fixture()
        at = lines.index('|turn|3') + 1
        lines[at:at+1] = ['|drag|p1a: A|A|100/100', '|-damage|p1a: A|0 fnt|[from] Spikes', '|faint|p1a: A',
                          '|switch|p1a: C|C|100/100']
        x = summary.public_features(lines, dex)
        self.assertEqual(x[(4, 0)][1], 1/64)
        self.assertEqual(x[(4, 0)][0], 0)

    def test_forme_change_updates_public_typing(self):
        lines, dex = self.public_fixture()
        lines.insert(lines.index('|turn|2'), '|-formechange|p2a: B|Castform-Sunny|[msg]|[from] ability: Forecast')
        x = summary.public_features(lines, dex)
        self.assertEqual(x[(3, 0)][3], 0)

    def test_non_increasing_turn_marker_is_rejected(self):
        lines, dex = self.public_fixture()
        for bad in ('|turn|5', '|turn|2'):
            with self.assertRaises(ValueError):
                summary.public_features(lines + [bad], dex)

    def test_validation_boundary_resume_has_no_skipped_phase(self):
        for paused in (3, 8):
            def run(pause):
                state = dict(step=0, history=[], best=None)
                while True:
                    if summary.validation_due(state['step'], state['history'], 3, 8):
                        state['history'].append(dict(step=state['step'], score=8-state['step']))
                        state['best'] = state['history'][-1]
                    if state['step'] == 8:
                        return state
                    state['step'] += 1
                    if state['step'] == pause:
                        import json
                        state = json.loads(json.dumps(state))  # interruption before due validation
            self.assertEqual(run(paused), run(-1))
            self.assertEqual([x['step'] for x in run(paused)['history']], [0, 3, 6, 8])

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
