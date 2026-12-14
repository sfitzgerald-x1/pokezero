"""The declared paired-seat scorer (gpu_engine.eval_scorer): score convention, refusals, mirrored pairs, missing cells
and the whole-cluster bootstrap's determinism. Pure Python; no engine, model or device."""

import math
import random
import unittest
import unittest.mock

from gpu_engine import eval_scorer as S
from gpu_engine.eval_scorer import Game, ScorerError, ScorerSpec


TEST_SEED = 7


def _block(**overrides):
    block = dict(bootstrap_draws=4000, bootstrap_generator='python_random.Random', bootstrap_seed=TEST_SEED, cap=0.0,
                 cluster_score='mean_of_two_seats', interval='percentile_bootstrap_whole_cluster', interval_level=.9,
                 interval_order_indices=[200, 3799], loss=0.0, natural_draw=.5, win=1.0)
    block.update(overrides)
    return block


def _small(**overrides):
    return ScorerSpec.from_plan(_block(**dict(dict(bootstrap_draws=200, interval_order_indices=[10, 189]), **overrides)))


def _reference_bootstrap(rows, draws, seed, low, high):
    """An independent statement of the method: resample n whole clusters per draw from random.Random(seed), take the
    resampled mean of each column, sort, and read the two order statistics."""
    n = len(rows)
    rng = random.Random(seed)
    columns = [[] for _ in rows[0]]
    for _ in range(draws):
        picked = [rows[rng.randrange(n)] for _ in range(n)]
        for i, column in enumerate(columns):
            total = 0.0
            for row in picked:
                total += row[i]
            column.append(total / n)
    diff = sorted(b - a for a, b in zip(*columns)) if len(columns) == 2 else None
    out = [[sorted(c)[low], sorted(c)[high]] for c in columns]
    return out, None if diff is None else [diff[low], diff[high]]


def _match(results):
    """Games from {cluster: (seat-0 outcome, seat-1 outcome)} in the candidate's terms: 'w', 'd', 'l', 'c'."""
    games = []
    for cluster, outcomes in results.items():
        for seat, outcome in enumerate(outcomes):
            if outcome == 'c':
                games.append(Game(cluster, seat, 'CAPPED', None))
            else:
                winner = {'w': seat, 'l': 1 - seat, 'd': 2}[outcome]
                games.append(Game(cluster, seat, 'COMPLETE', winner))
    return games


class ScoreConventionTests(unittest.TestCase):
    def test_win_draw_loss_and_cap_score_one_half_zero_zero(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                self.assertEqual(S.game_score(Game(5, seat, 'COMPLETE', seat)), 1.0)
                self.assertEqual(S.game_score(Game(5, seat, 'COMPLETE', 1 - seat)), 0.0)
                self.assertEqual(S.game_score(Game(5, seat, 'COMPLETE', 2)), 0.5)
                self.assertEqual(S.game_score(Game(5, seat, 'CAPPED', None)), 0.0)

    def test_a_natural_draw_is_half_not_zero(self):
        scores = S.cluster_scores(_match({1: ('d', 'd'), 2: ('d', 'l'), 3: ('w', 'd')}), [1, 2, 3])
        self.assertEqual(scores, {1: .5, 2: .25, 3: .75})

    def test_a_cap_is_zero_and_counted_separately(self):
        games = _match({1: ('c', 'w'), 2: ('c', 'c'), 3: ('w', 'w')})
        self.assertEqual(S.cluster_scores(games, [1, 2, 3]), {1: .5, 2: 0.0, 3: 1.0})
        self.assertEqual(S.caps(games), 3)
        self.assertEqual(S.caps(_match({1: ('l', 'l')})), 0)

    def test_cluster_score_is_the_mean_of_the_two_mirrored_seats(self):
        games = _match({10: ('w', 'l'), 11: ('l', 'w'), 12: ('w', 'w'), 13: ('l', 'l')})
        self.assertEqual(S.cluster_scores(games, [10, 11, 12, 13]), {10: .5, 11: .5, 12: 1.0, 13: 0.0})

    def test_malformed_terminals_are_refused(self):
        for label, game in (('capped with a winner', Game(1, 0, 'CAPPED', 0)),
                            ('complete without a winner', Game(1, 0, 'COMPLETE', None)),
                            ('unknown winner code', Game(1, 0, 'COMPLETE', 3)),
                            ('bool winner', Game(1, 0, 'COMPLETE', True)),
                            ('third seat', Game(1, 2, 'COMPLETE', 0)),
                            ('bool seat', Game(1, True, 'COMPLETE', 0)),
                            ('str cluster', Game('1', 0, 'COMPLETE', 0)),
                            ('not a Game', (1, 0, 'COMPLETE', 0))):
            with self.subTest(label=label), self.assertRaises(ScorerError):
                S.game_score(game)


class MatchRefusalTests(unittest.TestCase):
    def test_a_refused_game_leaves_the_whole_match_unscored(self):
        for status in ('REFUSED', 'RUNNING', 'FAILED'):
            games = _match({1: ('w', 'w'), 2: ('w', 'w')})
            games[3] = Game(2, 1, status, None)
            with self.subTest(status=status), self.assertRaisesRegex(ScorerError, 'leaves the match unscored'):
                S.cluster_scores(games, [1, 2])
            with self.subTest(status=status), self.assertRaisesRegex(ScorerError, 'leaves the match unscored'):
                S.caps(games)

    def test_a_missing_cell_leaves_the_match_unscored(self):
        games = _match({1: ('w', 'w'), 2: ('w', 'l')})
        with self.assertRaisesRegex(ScorerError, 'lack a game on a seat .first 2.'):
            S.cluster_scores(games[:3], [1, 2])
        with self.assertRaisesRegex(ScorerError, 'lack a game on a seat .first 3.'):
            S.cluster_scores(games, [1, 2, 3])

    def test_a_cluster_needs_one_game_on_each_seat(self):
        games = _match({1: ('w', 'w')})
        with self.assertRaisesRegex(ScorerError, 'duplicate game at cluster 1 seat 0'):
            S.cluster_scores([games[0], Game(1, 0, 'COMPLETE', 1)], [1])
        with self.assertRaisesRegex(ScorerError, 'duplicate game'):
            S.cluster_scores(games + games[1:], [1])

    def test_an_unexpected_cluster_is_refused(self):
        with self.assertRaisesRegex(ScorerError, 'unexpected game at cluster 9'):
            S.cluster_scores(_match({1: ('w', 'w'), 9: ('w', 'w')}), [1])

    def test_expected_clusters_are_distinct_ints(self):
        for clusters in ([], [1, 1], [1.0], [True]):
            with self.subTest(clusters=clusters), self.assertRaises(ScorerError):
                S.cluster_scores(_match({1: ('w', 'w')}), clusters)


class SpecTests(unittest.TestCase):
    def test_the_plan_block_gives_the_spec(self):
        spec = ScorerSpec.from_plan(_block())
        self.assertEqual((spec.draws, spec.seed, spec.level, spec.order), (4000, TEST_SEED, .9, (200, 3799)))

    def test_a_block_with_another_convention_or_shape_is_refused(self):
        bad = {
            'draw scored zero': _block(natural_draw=0.0),
            'cap scored half': _block(cap=.5),
            'win scored two': _block(win=2.0),
            'loss as str': _block(loss='0'),
            'another cluster score': _block(cluster_score='first_seat'),
            'another interval': _block(interval='wilson'),
            'another generator': _block(bootstrap_generator='numpy'),
            'an extra key': _block(extra=1),
            'a missing key': {k: v for k, v in _block().items() if k != 'bootstrap_seed'},
            'asymmetric indices': _block(interval_order_indices=[199, 3799]),
            'indices out of range': _block(interval_order_indices=[200, 4000]),
            'indices for another level': _block(interval_order_indices=[100, 3899]),
            'indices as a tuple': _block(interval_order_indices=(200, 3799)),
            'bool seed': _block(bootstrap_seed=True),
            'negative seed': _block(bootstrap_seed=-1),
            'float draws': _block(bootstrap_draws=4000.0),
            'int level': _block(interval_level=1),
            'not a dict': [('win', 1.0)],
        }
        for label, block in bad.items():
            with self.subTest(label=label), self.assertRaises(ScorerError):
                ScorerSpec.from_plan(block)


class BootstrapTests(unittest.TestCase):
    def scores(self, count=37, seed=3):
        rng = random.Random(seed)
        return {1000 + 3 * i: rng.choice((0.0, .25, .5, .75, 1.0)) for i in range(count)}

    def test_the_point_score_is_the_mean_of_cluster_scores(self):
        scores = {1: 1.0, 2: .5, 3: .25, 4: 0.0}
        self.assertEqual(S.summary(scores, _small())['score'], math.fsum(scores.values()) / 4)

    def test_the_interval_is_the_named_order_statistics_of_whole_cluster_resamples(self):
        scores = self.scores()
        spec = _small()
        rows = [(scores[c],) for c in sorted(scores)]
        (expected,), _ = _reference_bootstrap(rows, spec.draws, spec.seed, *spec.order)
        result = S.summary(scores, spec)
        self.assertEqual(result['interval'], expected)
        self.assertEqual(result['clusters'], len(scores))
        self.assertLessEqual(result['interval'][0], result['interval'][1])

    def test_the_bootstrap_is_deterministic_and_follows_its_seed(self):
        scores = self.scores()
        first, again = S.summary(scores, _small()), S.summary(dict(reversed(list(scores.items()))), _small())
        self.assertEqual(first, again)   # insertion order does not matter: clusters are resampled in ascending order
        self.assertEqual(S.summary(scores, _small(bootstrap_seed=TEST_SEED + 1))['score'], first['score'])
        rows = [(scores[c],) for c in sorted(scores)]
        spec = _small()
        draws = S._bootstrap(rows, spec.draws, spec.seed)
        self.assertEqual(draws, S._bootstrap(rows, spec.draws, spec.seed))
        self.assertNotEqual(draws, S._bootstrap(rows, spec.draws, spec.seed + 1))

    def test_the_registered_draw_count_and_indices_are_used(self):
        scores = self.scores(count=11)
        spec = ScorerSpec.from_plan(_block())
        rows = [(scores[c],) for c in sorted(scores)]
        (expected,), _ = _reference_bootstrap(rows, 4000, TEST_SEED, 200, 3799)
        self.assertEqual(S.summary(scores, spec)['interval'], expected)

    def test_constant_scores_give_a_degenerate_interval(self):
        self.assertEqual(S.summary({c: .75 for c in range(9)}, _small())['interval'], [.75, .75])
        self.assertEqual(S.summary({4: 1.0}, _small())['interval'], [1.0, 1.0])

    def test_scores_must_be_two_seat_means(self):
        for bad in ({1: .3}, {1: 1}, {1: float('nan')}):
            with self.subTest(bad=bad), self.assertRaises(ScorerError):
                S.summary(bad, _small())


class PairedDifferenceTests(unittest.TestCase):
    def test_the_difference_shares_each_draw_between_sides(self):
        rng = random.Random(11)
        clusters = list(range(50, 90))
        candidate = {c: rng.choice((0.0, .25, .5, .75, 1.0)) for c in clusters}
        reference = {c: rng.choice((0.0, .25, .5, .75, 1.0)) for c in clusters}
        spec = _small()
        result = S.paired_difference(candidate, reference, clusters, spec)
        rows = [(reference[c], candidate[c]) for c in clusters]
        (ref_interval, cand_interval), diff = _reference_bootstrap(rows, spec.draws, spec.seed, *spec.order)
        self.assertEqual(result['interval'], diff)
        self.assertEqual(result['candidate']['interval'], cand_interval)
        self.assertEqual(result['reference']['interval'], ref_interval)
        self.assertEqual(result['estimate'], math.fsum(candidate.values()) / 40 - math.fsum(reference.values()) / 40)
        self.assertEqual(result['clusters'], 40)
        # the candidate side's own interval is the one-sided summary's: the same resampled clusters
        self.assertEqual(S.summary(candidate, spec)['interval'], cand_interval)

    def test_identical_sides_differ_by_exactly_zero(self):
        scores = {c: (c % 5) / 4 for c in range(30)}
        result = S.paired_difference(scores, dict(scores), list(scores), _small())
        self.assertEqual((result['estimate'], result['interval']), (0.0, [0.0, 0.0]))

    def test_mirrored_sides_give_opposite_differences(self):
        rng = random.Random(5)
        a = {c: rng.choice((0.0, .5, 1.0)) for c in range(25)}
        b = {c: rng.choice((0.0, .5, 1.0)) for c in range(25)}
        forward = S.paired_difference(a, b, list(a), _small())
        backward = S.paired_difference(b, a, list(a), _small())
        self.assertEqual(forward['estimate'], -backward['estimate'])
        self.assertEqual(forward['interval'], [-backward['interval'][1], -backward['interval'][0]])

    def test_every_listed_cluster_must_be_scored_on_both_sides(self):
        a, b = {1: 1.0, 2: .5}, {1: 0.0}
        with self.assertRaisesRegex(ScorerError, 'cluster 2 has no score on every side'):
            S.paired_difference(a, b, [1, 2], _small())
        self.assertEqual(S.common_clusters(a, b), [1])
        self.assertEqual(S.paired_difference(a, b, S.common_clusters(a, b), _small())['clusters'], 1)
        with self.assertRaises(ScorerError):
            S.paired_difference(a, b, [], _small())

    def test_a_spec_is_required(self):
        with self.assertRaisesRegex(ScorerError, 'ScorerSpec is required'):
            S.paired_difference({1: 1.0}, {1: 1.0}, [1], _block())


class HostileInputTests(unittest.TestCase):
    """Consumers read the values that were validated, in the same call: exact types before any comparison, fields read
    from the instance itself, and no representation of an untrusted value in a refusal."""

    def test_a_class_attribute_cannot_stand_in_for_a_games_field(self):
        game, mirror = Game(1, 1, 'COMPLETE', 1), Game(1, 0, 'COMPLETE', 0)
        with unittest.mock.patch.object(Game, 'winner', property(lambda self: 2), create=True):
            self.assertEqual(game.winner, 2)                 # the shadow is visible to attribute access
            self.assertEqual(S.game_score(game), 1.0)        # but the score reads the game's own value
            self.assertEqual(S.cluster_scores([game, mirror], [1]), {1: 1.0})

    def test_a_spec_changed_after_validation_is_refused_at_use(self):
        spec = _small()
        object.__setattr__(spec, 'order', (0, 199))
        with self.assertRaisesRegex(ScorerError, 'interval level'):
            S.summary({1: 1.0}, spec)
        spec = _small()
        object.__setattr__(spec, 'extra', 1)
        with self.assertRaisesRegex(ScorerError, 'exactly its fields'):
            S.paired_difference({1: 1.0}, {1: 1.0}, [1], spec)

    def test_subclasses_and_non_exact_values_are_refused(self):
        class Status(str):
            def __eq__(self, other):
                raise RuntimeError('compared')
            __hash__ = str.__hash__

        class Scores(dict):
            def __getitem__(self, key):
                return 1.0

        class Hostile:
            def __repr__(self):
                raise RuntimeError('represented')
            def __eq__(self, other):
                raise RuntimeError('compared')
            __hash__ = object.__hash__

        def sub_game():
            return type('SubGame', (Game,), {})(1, 0, 'COMPLETE', 0)

        refused = {
            'a str-subclass status': lambda: S.game_score(Game(1, 0, Status('COMPLETE'), 0)),
            'a Game subclass': lambda: S.game_score(sub_game()),
            'a dict-subclass score map': lambda: S.summary(Scores({1: .5}), _small()),
            'a non-int cluster key': lambda: S.summary({Hostile(): .5}, _small()),
            'a hostile winner': lambda: S.game_score(Game(1, 0, 'COMPLETE', Hostile())),
            'a hostile plan key': lambda: ScorerSpec.from_plan({Hostile(): 1, **_block()}),
            'a hostile plan value': lambda: ScorerSpec.from_plan(_block(interval=Hostile())),
            'a hostile generator': lambda: ScorerSpec.from_plan(_block(bootstrap_generator=Status(S.GENERATOR))),
            'hostile order indices': lambda: ScorerSpec.from_plan(_block(interval_order_indices=[Hostile(), 3799])),
            'a hostile common side': lambda: S.common_clusters({Hostile(): 1.0}),
        }
        for label, call in refused.items():
            with self.subTest(label=label), self.assertRaises(ScorerError):
                call()


if __name__ == '__main__':
    unittest.main()
