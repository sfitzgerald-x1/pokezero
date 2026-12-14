"""The declared paired-seat scorer (gpu_engine.eval_scorer): exact integer totals, refusals, mirrored pairs, missing
cells, the whole-cluster bootstrap's determinism and exact threshold decisions. Pure Python; no engine, model or
device."""

from fractions import Fraction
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
    """An independent statement of the method in integers: resample n whole clusters per draw from
    random.Random(seed), sum each column's totals, sort, and read the two order statistics."""
    n = len(rows)
    rng = random.Random(seed)
    columns = [[] for _ in rows[0]]
    for _ in range(draws):
        picked = [rows[rng.randrange(n)] for _ in range(n)]
        for i, column in enumerate(columns):
            column.append(sum(row[i] for row in picked))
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
                games.append(Game(cluster, seat, 'COMPLETE', {'w': seat, 'l': 1 - seat, 'd': 2}[outcome]))
    return games


class ScoreConventionTests(unittest.TestCase):
    def test_win_draw_loss_and_cap_score_two_one_zero_zero_half_points(self):
        for seat in (0, 1):
            with self.subTest(seat=seat):
                self.assertEqual(S.game_halves(Game(5, seat, 'COMPLETE', seat)), 2)
                self.assertEqual(S.game_halves(Game(5, seat, 'COMPLETE', 1 - seat)), 0)
                self.assertEqual(S.game_halves(Game(5, seat, 'COMPLETE', 2)), 1)
                self.assertEqual(S.game_halves(Game(5, seat, 'CAPPED', None)), 0)

    def test_a_natural_draw_is_half_not_zero(self):
        totals = S.cluster_totals(_match({1: ('d', 'd'), 2: ('d', 'l'), 3: ('w', 'd')}), [1, 2, 3])
        self.assertEqual(totals, {1: 2, 2: 1, 3: 3})   # scores .5, .25, .75

    def test_a_cap_is_zero_and_counted_separately(self):
        games = _match({1: ('c', 'w'), 2: ('c', 'c'), 3: ('w', 'w')})
        self.assertEqual(S.cluster_totals(games, [1, 2, 3]), {1: 2, 2: 0, 3: 4})
        self.assertEqual(S.caps(games), 3)
        self.assertEqual(S.caps(_match({1: ('l', 'l')})), 0)

    def test_cluster_total_is_the_sum_of_the_two_mirrored_seats(self):
        games = _match({10: ('w', 'l'), 11: ('l', 'w'), 12: ('w', 'w'), 13: ('l', 'l')})
        self.assertEqual(S.cluster_totals(games, [10, 11, 12, 13]), {10: 2, 11: 2, 12: 4, 13: 0})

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
                S.game_halves(game)

    def test_recorded_scores_convert_exactly_to_totals(self):
        self.assertEqual([S.quarters(v) for v in (0.0, .25, .5, .75, 1.0, 1, Fraction(3, 4))], [0, 1, 2, 3, 4, 4, 3])
        for bad in (.3, 1.25, -0.25, True, '0.5', None, float('nan'), float('inf')):
            with self.subTest(bad=bad), self.assertRaises(ScorerError):
                S.quarters(bad)


class MatchRefusalTests(unittest.TestCase):
    def test_a_refused_game_leaves_the_whole_match_unscored(self):
        for status in ('REFUSED', 'RUNNING', 'FAILED'):
            games = _match({1: ('w', 'w'), 2: ('w', 'w')})
            games[3] = Game(2, 1, status, None)
            with self.subTest(status=status), self.assertRaisesRegex(ScorerError, 'leaves the match unscored'):
                S.cluster_totals(games, [1, 2])
            with self.subTest(status=status), self.assertRaisesRegex(ScorerError, 'leaves the match unscored'):
                S.caps(games)

    def test_a_missing_cell_leaves_the_match_unscored(self):
        games = _match({1: ('w', 'w'), 2: ('w', 'l')})
        with self.assertRaisesRegex(ScorerError, 'lack a game on a seat .first 2.'):
            S.cluster_totals(games[:3], [1, 2])
        with self.assertRaisesRegex(ScorerError, 'lack a game on a seat .first 3.'):
            S.cluster_totals(games, [1, 2, 3])

    def test_a_cluster_needs_one_game_on_each_seat(self):
        games = _match({1: ('w', 'w')})
        with self.assertRaisesRegex(ScorerError, 'duplicate game at cluster 1 seat 0'):
            S.cluster_totals([games[0], Game(1, 0, 'COMPLETE', 1)], [1])
        with self.assertRaisesRegex(ScorerError, 'duplicate game'):
            S.cluster_totals(games + games[1:], [1])

    def test_an_unexpected_cluster_is_refused(self):
        with self.assertRaisesRegex(ScorerError, 'unexpected game at cluster 9'):
            S.cluster_totals(_match({1: ('w', 'w'), 9: ('w', 'w')}), [1])

    def test_expected_clusters_are_distinct_ints(self):
        for clusters in ([], [1, 1], [1.0], [True]):
            with self.subTest(clusters=clusters), self.assertRaises(ScorerError):
                S.cluster_totals(_match({1: ('w', 'w')}), clusters)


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
            'unbounded draws': _block(bootstrap_draws=10 ** 5000, interval_order_indices=[0, 10 ** 5000 - 1]),
            'draws above the bound': _block(bootstrap_draws=S._MAX_DRAWS + 2, interval_order_indices=[0, S._MAX_DRAWS + 1]),
            'an unbounded seed': _block(bootstrap_seed=2 ** 64),
            'not a dict': [('win', 1.0)],
        }
        for label, block in bad.items():
            with self.subTest(label=label), self.assertRaises(ScorerError):
                ScorerSpec.from_plan(block)
        with self.assertRaises(ScorerError):   # the constructor itself, not only the plan reader, bounds its inputs
            ScorerSpec(10 ** 5000, 0, .9, (0, 10 ** 5000 - 1))


class BootstrapTests(unittest.TestCase):
    def totals(self, count=37, seed=3):
        rng = random.Random(seed)
        return {1000 + 3 * i: rng.randrange(5) for i in range(count)}

    def test_the_point_score_is_the_exact_sum_over_four_n(self):
        result = S.summary({1: 4, 2: 2, 3: 1, 4: 0}, _small())
        self.assertEqual((result['total'], result['denominator'], result['clusters']), (7, 16, 4))
        self.assertEqual(result['display']['score'], 7 / 16)

    def test_the_interval_is_the_named_order_statistics_of_whole_cluster_resamples(self):
        totals = self.totals()
        spec = _small()
        rows = [(totals[c],) for c in sorted(totals)]
        (expected,), _ = _reference_bootstrap(rows, spec.draws, spec.seed, *spec.order)
        result = S.summary(totals, spec)
        self.assertEqual(result['interval_totals'], expected)
        self.assertTrue(all(type(v) is int for v in result['interval_totals']))
        self.assertLessEqual(*result['interval_totals'])

    def test_the_bootstrap_is_deterministic_and_follows_its_seed(self):
        totals = self.totals()
        first, again = S.summary(totals, _small()), S.summary(dict(reversed(list(totals.items()))), _small())
        self.assertEqual(first, again)   # insertion order does not matter: clusters are resampled in ascending order
        rows = [(totals[c],) for c in sorted(totals)]
        spec = _small()
        draws = S._bootstrap(rows, spec.draws, spec.seed)
        self.assertEqual(draws, S._bootstrap(rows, spec.draws, spec.seed))
        self.assertNotEqual(draws, S._bootstrap(rows, spec.draws, spec.seed + 1))

    def test_the_registered_draw_count_and_indices_are_used(self):
        totals = self.totals(count=11)
        rows = [(totals[c],) for c in sorted(totals)]
        (expected,), _ = _reference_bootstrap(rows, 4000, TEST_SEED, 200, 3799)
        self.assertEqual(S.summary(totals, ScorerSpec.from_plan(_block()))['interval_totals'], expected)

    def test_constant_totals_give_a_degenerate_interval(self):
        self.assertEqual(S.summary({c: 3 for c in range(9)}, _small())['interval_totals'], [27, 27])
        self.assertEqual(S.summary({4: 4}, _small())['interval_totals'], [4, 4])

    def test_totals_must_be_ints_from_zero_to_four(self):
        for bad in ({1: 5}, {1: -1}, {1: .5}, {1: True}):
            with self.subTest(bad=bad), self.assertRaises(ScorerError):
                S.summary(bad, _small())


class PairedDifferenceTests(unittest.TestCase):
    def test_the_difference_shares_each_draw_between_sides(self):
        rng = random.Random(11)
        clusters = list(range(50, 90))
        candidate = {c: rng.randrange(5) for c in clusters}
        reference = {c: rng.randrange(5) for c in clusters}
        spec = _small()
        result = S.paired_difference(candidate, reference, clusters, spec)
        rows = [(reference[c], candidate[c]) for c in clusters]
        (ref_interval, cand_interval), diff = _reference_bootstrap(rows, spec.draws, spec.seed, *spec.order)
        self.assertEqual(result['difference_interval_totals'], diff)
        self.assertEqual(result['candidate']['interval_totals'], cand_interval)
        self.assertEqual(result['reference']['interval_totals'], ref_interval)
        self.assertEqual(result['difference_total'], sum(candidate.values()) - sum(reference.values()))
        self.assertEqual((result['clusters'], result['denominator']), (40, 160))
        self.assertEqual(S.summary(candidate, spec)['interval_totals'], cand_interval)

    def test_one_differing_cluster_gives_exact_quarter_point_bounds_and_its_mirror(self):
        # 50 clusters with the registered draw count and indices: the reference wins cluster 0 outright and the
        # candidate takes three quarters of it; every other cluster is a quarter on both sides. Each resampled
        # difference is minus the number of times cluster 0 was drawn, over 200, exactly.
        clusters = list(range(50))
        reference = {c: 4 if c == 0 else 1 for c in clusters}
        candidate = {c: 3 if c == 0 else 1 for c in clusters}
        spec = ScorerSpec.from_plan(_block())
        rng = random.Random(TEST_SEED)
        counts = sorted(-sum(rng.randrange(50) == 0 for _ in range(50)) for _ in range(4000))
        forward = S.paired_difference(candidate, reference, clusters, spec)
        self.assertEqual(forward['denominator'], 200)
        self.assertEqual(forward['difference_total'], -1)
        self.assertEqual(forward['difference_interval_totals'], [counts[200], counts[3799]])
        low = Fraction(forward['difference_interval_totals'][0], forward['denominator'])
        self.assertEqual(low, Fraction(counts[200], 200))
        self.assertEqual(S.compare(counts[200], 200, Fraction(counts[200], 200)), 0)   # exactly at its own bound
        self.assertEqual(forward['display']['interval'][0], counts[200] / 200)
        backward = S.paired_difference(reference, candidate, clusters, spec)
        self.assertEqual(backward['difference_interval_totals'], [-counts[3799], -counts[200]])
        self.assertEqual(backward['difference_total'], 1)

    def test_identical_sides_differ_by_exactly_zero(self):
        totals = {c: c % 5 for c in range(30)}
        result = S.paired_difference(totals, dict(totals), list(totals), _small())
        self.assertEqual((result['difference_total'], result['difference_interval_totals']), (0, [0, 0]))

    def test_mirrored_sides_give_opposite_differences(self):
        rng = random.Random(5)
        a = {c: rng.choice((0, 2, 4)) for c in range(25)}
        b = {c: rng.choice((0, 2, 4)) for c in range(25)}
        forward = S.paired_difference(a, b, list(a), _small())
        backward = S.paired_difference(b, a, list(a), _small())
        self.assertEqual(forward['difference_total'], -backward['difference_total'])
        low, high = backward['difference_interval_totals']
        self.assertEqual(forward['difference_interval_totals'], [-high, -low])

    def test_every_listed_cluster_must_have_a_total_on_both_sides(self):
        a, b = {1: 4, 2: 2}, {1: 0}
        with self.assertRaisesRegex(ScorerError, 'cluster 2 has no total on every side'):
            S.paired_difference(a, b, [1, 2], _small())
        self.assertEqual(S.common_clusters(a, b), [1])
        self.assertEqual(S.paired_difference(a, b, S.common_clusters(a, b), _small())['clusters'], 1)
        with self.assertRaises(ScorerError):
            S.paired_difference(a, b, [], _small())

    def test_a_spec_is_required(self):
        with self.assertRaisesRegex(ScorerError, 'ScorerSpec is required'):
            S.paired_difference({1: 4}, {1: 4}, [1], _block())


class ExactThresholdTests(unittest.TestCase):
    """Every threshold decision is exact: one integer step below, exactly at, and one step above each threshold."""

    def test_each_side_of_each_threshold(self):
        for threshold, denominator in (('0', 200), ('-0.02', 200), ('0.75', 800), ('-0.0125', 400), (0, 16),
                                       (Fraction(-3, 200), 200)):
            exact = Fraction(threshold) if type(threshold) is not str else Fraction(threshold)
            at = exact * denominator
            self.assertEqual(at.denominator, 1)
            at = int(at)
            with self.subTest(threshold=threshold):
                self.assertEqual(S.compare(at - 1, denominator, threshold), -1)
                self.assertEqual(S.compare(at, denominator, threshold), 0)
                self.assertEqual(S.compare(at + 1, denominator, threshold), 1)

    def test_a_float_rounding_case_is_decided_exactly(self):
        # subtracting two rounded means misses the exact value; the integer totals decide it exactly
        reference, candidate = [1.0] + [0.25] * 49, [0.75] + [0.25] * 49
        self.assertNotEqual(sum(candidate) / 50 - sum(reference) / 50, -0.005)
        self.assertEqual(S.compare(-1, 200, '-0.005'), 0)
        self.assertEqual(S.compare(-3, 200, '-0.015'), 0)
        self.assertEqual(S.compare(-3, 200, '-0.0149'), -1)

    def test_thresholds_and_values_must_be_exact(self):
        for bad in (0.0, -0.015, True, None, 'nan', 'inf', 'x', b'0', '1e999999999', '1' * 65):
            with self.subTest(threshold=bad), self.assertRaises(ScorerError):
                S.compare(1, 2, bad)
        for total, denominator in ((1.0, 2), (1, 0), (True, 2), (1, -2)):
            with self.subTest(total=total, denominator=denominator), self.assertRaises(ScorerError):
                S.compare(total, denominator, '0')


class InputTypeTests(unittest.TestCase):
    """Consumers read the values that were validated, in the same call: exact types before any comparison, fields read
    from the instance itself, and no representation of an unchecked value in a refusal."""

    def test_a_class_attribute_cannot_stand_in_for_a_games_field(self):
        game, mirror = Game(1, 1, 'COMPLETE', 1), Game(1, 0, 'COMPLETE', 0)
        with unittest.mock.patch.object(Game, 'winner', property(lambda self: 2), create=True):
            self.assertEqual(game.winner, 2)                 # the shadow is visible to attribute access
            self.assertEqual(S.game_halves(game), 2)         # but the score reads the game's own value
            self.assertEqual(S.cluster_totals([game, mirror], [1]), {1: 4})

    def test_a_spec_changed_after_validation_is_refused_at_use(self):
        spec = _small()
        object.__setattr__(spec, 'order', (0, 199))
        with self.assertRaisesRegex(ScorerError, 'interval level'):
            S.summary({1: 4}, spec)
        spec = _small()
        object.__setattr__(spec, 'extra', 1)
        with self.assertRaisesRegex(ScorerError, 'exactly its fields'):
            S.paired_difference({1: 4}, {1: 4}, [1], spec)

    def test_subclasses_and_non_exact_values_are_refused(self):
        class Status(str):
            def __eq__(self, other):
                raise RuntimeError('compared')
            __hash__ = str.__hash__

        class Totals(dict):
            def __getitem__(self, key):
                return 4

        class Opaque:
            def __repr__(self):
                raise RuntimeError('represented')
            def __eq__(self, other):
                raise RuntimeError('compared')
            __hash__ = object.__hash__

        refused = {
            'a str-subclass status': lambda: S.game_halves(Game(1, 0, Status('COMPLETE'), 0)),
            'a Game subclass': lambda: S.game_halves(type('SubGame', (Game,), {})(1, 0, 'COMPLETE', 0)),
            'a dict-subclass total map': lambda: S.summary(Totals({1: 2}), _small()),
            'a non-int cluster key': lambda: S.summary({Opaque(): 2}, _small()),
            'an opaque winner': lambda: S.game_halves(Game(1, 0, 'COMPLETE', Opaque())),
            'an opaque plan key': lambda: ScorerSpec.from_plan({Opaque(): 1, **_block()}),
            'an opaque plan value': lambda: ScorerSpec.from_plan(_block(interval=Opaque())),
            'a str-subclass generator': lambda: ScorerSpec.from_plan(_block(bootstrap_generator=Status(S._GENERATOR))),
            'opaque order indices': lambda: ScorerSpec.from_plan(_block(interval_order_indices=[Opaque(), 3799])),
            'an opaque common side': lambda: S.common_clusters({Opaque(): 4}),
            'an opaque threshold': lambda: S.compare(1, 2, Opaque()),
            'a str-subclass threshold': lambda: S.compare(1, 2, Status('0')),
        }
        for label, call in refused.items():
            with self.subTest(label=label), self.assertRaises(ScorerError):
                call()



class ModuleConstantTests(unittest.TestCase):
    def test_the_scorer_reads_no_public_module_constant(self):
        public = [name for name, value in vars(S).items()
                  if name.isupper() and not name.startswith('_') and not callable(value)]
        self.assertEqual(public, [])


if __name__ == '__main__':
    unittest.main()
