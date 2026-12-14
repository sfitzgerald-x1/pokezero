"""The declared scorer of a paired-seat evaluation match, in exact integer arithmetic.

Each cluster is one registered start played twice, once from each seat. A game scores, for the candidate, in HALF
points: a win 2, a natural draw (both sides out at once) 1, a loss 0, a game stopped at the request cap 0 (counted
separately). A cluster's TOTAL is the sum of its two seats (0 to 4): its score, the mean of the two seats, is
total / 4. A match is scored only when every expected cluster has exactly one terminal game on each seat: a refused,
missing, duplicate or unexpected game leaves the whole match unscored, and no partial score is ever produced.

The interval is a whole-cluster percentile bootstrap: each draw resamples n clusters with replacement from a
``random.Random`` seeded by the plan, sums their integer totals, and the interval is the pair of order statistics the
plan names. The paired variant resamples whole clusters once per draw and differences the two sides' integer sums, so
both sides share every draw. Every result is an integer over the denominator 4n; ``compare`` decides a threshold
exactly (the threshold as a decimal string, an int or a Fraction, never a float). Floats appear only as ``display``
values. The bootstrap parameters come from the plan's scorer block (``ScorerSpec.from_plan``); this module holds no
default for them. ``quarters`` turns an externally recorded cluster score (0, .25, .5, .75 or 1) into its exact total.

``v2_engine_evaluation.score`` is the undeclared evaluator's summary and is unchanged: it counts wins only and uses
another interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
import random
from typing import Any, Iterable


_WIN, _NATURAL_DRAW, _LOSS, _CAP = 1.0, 0.5, 0.0, 0.0      # the plan's convention, as its block states it
_HALVES = dict(win=2, natural_draw=1, loss=0, cap=0)     # the same, exactly, in half points
_MAX_DRAWS = 1_000_000                                   # bounds every bootstrap before any arithmetic or allocation
_CLUSTER_TOTAL_MAX = 4                                   # two seats of at most two half points: score = total / 4
_NATURAL_DRAW_WINNER = 2        # the engine's winner code when both sides are out at once
_TERMINAL = ('COMPLETE', 'CAPPED')
_GENERATOR = 'python_random.Random'
_SPEC_KEYS = ('bootstrap_draws', 'bootstrap_generator', 'bootstrap_seed', 'cap', 'cluster_score', 'interval',
             'interval_level', 'interval_order_indices', 'loss', 'natural_draw', 'win')


class ScorerError(ValueError):
    """Every refusal of this module."""


def _int(value: Any) -> bool:
    return type(value) is int


def _number(value: Any) -> bool:
    return type(value) is float or type(value) is int


def _fields(value: Any, kind: type, names: tuple[str, ...]) -> tuple:
    """The instance's own field values, read once from its ``__dict__`` after an exact-type check (a class attribute
    cannot stand in for a field), for the caller to validate and then use."""
    if type(value) is not kind:
        raise ScorerError(f'scorer: a {kind.__name__} is required, not a {type(value).__name__}')
    values = object.__getattribute__(value, '__dict__')
    if type(values) is not dict or set(values) != set(names):
        raise ScorerError(f'scorer: the {kind.__name__} does not carry exactly its fields')
    return tuple(values[name] for name in names)


def _spec(draws: Any, seed: Any, level: Any, order: Any) -> tuple[int, int, int, int]:
    """(draws, seed, low, high), validated; every consumer reads these returned values."""
    if not (_int(draws) and 2 <= draws <= _MAX_DRAWS and _int(seed) and 0 <= seed < 2 ** 64):
        raise ScorerError(f'scorer: the bootstrap needs an int draw count from 2 to {_MAX_DRAWS} and an int seed from 0 '
                          f'below 2**64')
    if type(level) is not float or not 0 < level < 1:
        raise ScorerError('scorer: the interval level is a float strictly between 0 and 1')
    if type(order) is not tuple or len(order) != 2 or not all(map(_int, order)):
        raise ScorerError('scorer: the interval order indices are two ints')
    low, high = order
    if not (0 <= low < high < draws and low + high == draws - 1):
        raise ScorerError('scorer: the order indices must be symmetric within the draws')
    if abs(low - draws * (1 - level) / 2) > .5:
        raise ScorerError('scorer: the order indices do not give the declared interval level')
    return draws, seed, low, high


_SPEC_FIELDS = ('draws', 'seed', 'level', 'order')


@dataclass(frozen=True)
class ScorerSpec:
    """The plan's scorer block, checked: the fixed score convention and the bootstrap's draws, seed and order indices.
    Consumers re-read and re-check the instance's own values at each use (``_checked_spec``)."""
    draws: int
    seed: int
    level: float
    order: tuple[int, int]

    def __post_init__(self):
        _checked_spec(self)

    @classmethod
    def from_plan(cls, block: Any) -> 'ScorerSpec':
        """A spec from the plan's scorer block, refusing any key, convention or type other than the declared ones."""
        if type(block) is not dict or not all(type(key) is str for key in block) or set(block) != set(_SPEC_KEYS):
            raise ScorerError(f'scorer: the plan block must be a dict carrying exactly {list(_SPEC_KEYS)}')
        convention = dict(win=_WIN, natural_draw=_NATURAL_DRAW, loss=_LOSS, cap=_CAP)
        for key, expected in convention.items():
            if not _number(block[key]) or block[key] != expected:
                raise ScorerError(f'scorer: {key} scores {expected}')
        named = dict(cluster_score='mean_of_two_seats', interval='percentile_bootstrap_whole_cluster',
                     bootstrap_generator=_GENERATOR)
        if any(type(block[key]) is not str or block[key] != value for key, value in named.items()):
            raise ScorerError('scorer: only the two-seat cluster mean and the whole-cluster percentile bootstrap from '
                              'random.Random are implemented')
        order = block['interval_order_indices']
        if type(order) is not list or not all(map(_int, order)):
            raise ScorerError('scorer: the interval order indices are a list of two ints')
        return cls(block['bootstrap_draws'], block['bootstrap_seed'], block['interval_level'], tuple(order))


def _checked_spec(spec: Any) -> tuple[int, int, int, int]:
    return _spec(*_fields(spec, ScorerSpec, _SPEC_FIELDS))


@dataclass(frozen=True)
class Game:
    """One game of a match, from the candidate's side. ``winner`` is the engine's code (0, 1, or 2 for a natural draw)
    for a COMPLETE game and None for a CAPPED one; any other status is a refusal."""
    cluster: int
    seat: int
    status: str
    winner: int | None


_GAME_FIELDS = ('cluster', 'seat', 'status', 'winner')


def _game(game: Any) -> tuple[int, int, str, int]:
    """(cluster, seat, status, half points) of one terminal game, read once and checked (exact types before any
    comparison); a refused or malformed game is refused, never scored."""
    cluster, seat, status, winner = _fields(game, Game, _GAME_FIELDS)
    if not _int(cluster) or not _int(seat) or seat not in (0, 1) or type(status) is not str:
        raise ScorerError('scorer: a game has an int cluster, seat 0 or 1 and a str status')
    if status not in _TERMINAL:
        raise ScorerError(f'scorer: cluster {cluster} seat {seat} did not end COMPLETE or CAPPED; a refused or '
                          f'unfinished game leaves the match unscored')
    if status == 'CAPPED':
        if winner is not None:
            raise ScorerError(f'scorer: capped game at cluster {cluster} seat {seat} records a winner')
        return cluster, seat, status, _HALVES['cap']
    if not _int(winner) or winner not in (0, 1, _NATURAL_DRAW_WINNER):
        raise ScorerError(f'scorer: complete game at cluster {cluster} seat {seat} has no valid winner')
    if winner == _NATURAL_DRAW_WINNER:
        return cluster, seat, status, _HALVES['natural_draw']
    return cluster, seat, status, _HALVES['win'] if winner == seat else _HALVES['loss']


def game_halves(game: Game) -> int:
    """The candidate's half points of one terminal game: 2, 1 or 0."""
    return _game(game)[3]


def _clusters(clusters: Iterable[int]) -> list[int]:
    expected = list(clusters)
    if not expected or not all(map(_int, expected)) or len(set(expected)) != len(expected):
        raise ScorerError('scorer: the clusters are distinct ints, at least one')
    return expected


def cluster_totals(games: Iterable[Game], clusters: Iterable[int]) -> dict[int, int]:
    """{cluster: its two seats' half points, 0 to 4} for exactly the expected clusters, each with one game per seat."""
    expected = _clusters(clusters)
    wanted = set(expected)
    seats: dict[int, dict[int, int]] = {}
    for game in games:
        cluster, seat, _, halves = _game(game)
        if cluster not in wanted:
            raise ScorerError(f'scorer: unexpected game at cluster {cluster}')
        pair = seats.setdefault(cluster, {})
        if seat in pair:
            raise ScorerError(f'scorer: duplicate game at cluster {cluster} seat {seat}')
        pair[seat] = halves
    missing = sorted(c for c in expected if set(seats.get(c, ())) != {0, 1})
    if missing:
        raise ScorerError(f'scorer: {len(missing)} clusters lack a game on a seat (first {missing[0]}); the match is '
                          f'unscored')
    return {c: seats[c][0] + seats[c][1] for c in sorted(expected)}


def caps(games: Iterable[Game]) -> int:
    """How many games stopped at the request cap (scored 0 and reported separately)."""
    return sum(_game(game)[2] == 'CAPPED' for game in games)


def quarters(score: Any) -> int:
    """The exact cluster total (0 to 4) of an externally recorded cluster score: a float, int or Fraction equal to 0,
    .25, .5, .75 or 1, refused otherwise."""
    if type(score) not in (float, int, Fraction):
        raise ScorerError('scorer: a recorded cluster score is a float, int or Fraction')
    if type(score) is float and not math.isfinite(score):
        raise ScorerError('scorer: a recorded cluster score is a two-seat mean (0, .25, .5, .75 or 1)')
    total = Fraction(score) * _CLUSTER_TOTAL_MAX
    if total.denominator != 1 or not 0 <= total <= _CLUSTER_TOTAL_MAX:
        raise ScorerError('scorer: a recorded cluster score is a two-seat mean (0, .25, .5, .75 or 1)')
    return int(total)


def _rows(columns: tuple[Any, ...], clusters: Iterable[int]) -> list[tuple[int, ...]]:
    if not all(type(column) is dict and all(map(_int, column)) for column in columns):
        raise ScorerError('scorer: cluster totals are a dict of int cluster to int total')
    rows = []
    for c in sorted(_clusters(clusters)):
        if any(c not in column for column in columns):
            raise ScorerError(f'scorer: cluster {c} has no total on every side')
        row = tuple(column[c] for column in columns)
        if not all(_int(v) and 0 <= v <= _CLUSTER_TOTAL_MAX for v in row):
            raise ScorerError(f'scorer: cluster {c} has a total that is not an int from 0 to 4')
        rows.append(row)
    return rows


def _bootstrap(rows: list[tuple[int, ...]], draws: int, seed: int) -> list[list[int]]:
    """Per column, the resampled integer sums: one ``randrange(n)`` per resampled cluster, shared by every column."""
    n, width = len(rows), len(rows[0])
    rng = random.Random(seed)
    resampled: list[list[int]] = [[] for _ in range(width)]
    for _ in range(draws):
        sums = [0] * width
        for _ in range(n):
            row = rows[rng.randrange(n)]
            for i in range(width):
                sums[i] += row[i]
        for i in range(width):
            resampled[i].append(sums[i])
    return resampled


def _side(total: int, interval: list[int], denominator: int) -> dict[str, Any]:
    return dict(total=total, interval_totals=interval,
                display=dict(score=total / denominator, interval=[v / denominator for v in interval]))


def summary(totals: dict[int, int], spec: ScorerSpec) -> dict[str, Any]:
    """The point score and its whole-cluster percentile interval, as integer totals over ``denominator`` (4n)."""
    draws, seed, low, high = _checked_spec(spec)
    rows = _rows((totals,), list(totals) if type(totals) is dict else ())
    ordered = sorted(_bootstrap(rows, draws, seed)[0])
    n = len(rows)
    return dict(clusters=n, denominator=_CLUSTER_TOTAL_MAX * n,
                **_side(sum(r[0] for r in rows), [ordered[low], ordered[high]], _CLUSTER_TOTAL_MAX * n))


def paired_difference(candidate: dict[int, int], reference: dict[int, int], clusters: Iterable[int],
                      spec: ScorerSpec) -> dict[str, Any]:
    """Candidate minus reference on exactly ``clusters`` (each must have a total on both sides), with the same
    bootstrap: each draw resamples whole clusters once, and the difference is that draw's candidate sum minus its
    reference sum. Every value is an integer over ``denominator`` (4n); the two sides' own intervals come from the
    same draws."""
    draws, seed, low, high = _checked_spec(spec)
    rows = _rows((reference, candidate), clusters)
    ref_draws, cand_draws = _bootstrap(rows, draws, seed)

    def interval(values):
        ordered = sorted(values)
        return [ordered[low], ordered[high]]

    n = len(rows)
    denominator = _CLUSTER_TOTAL_MAX * n
    ref_total, cand_total = sum(r[0] for r in rows), sum(r[1] for r in rows)
    difference = interval([d - a for a, d in zip(ref_draws, cand_draws)])
    return dict(clusters=n, denominator=denominator, difference_total=cand_total - ref_total,
                difference_interval_totals=difference,
                display=dict(estimate=(cand_total - ref_total) / denominator,
                             interval=[v / denominator for v in difference]),
                candidate=_side(cand_total, interval(cand_draws), denominator),
                reference=_side(ref_total, interval(ref_draws), denominator))


def _threshold(value: Any) -> Fraction:
    if type(value) is str:
        try:
            decimal = Decimal(value)
        except InvalidOperation:
            raise ScorerError('scorer: a threshold string is a finite decimal') from None
        if not decimal.is_finite() or len(value) > 64 or not -64 <= decimal.as_tuple().exponent <= 64:
            raise ScorerError('scorer: a threshold string is a finite decimal of at most 64 characters')
        return Fraction(decimal)
    if type(value) is int or type(value) is Fraction:
        return Fraction(value)
    raise ScorerError('scorer: a threshold is a decimal str, an int or a Fraction, never a float')


def compare(total: int, denominator: int, threshold: Any) -> int:
    """-1, 0 or 1 as total / denominator is below, exactly at, or above ``threshold``, decided in exact arithmetic."""
    if not _int(total) or not _int(denominator) or denominator <= 0:
        raise ScorerError('scorer: a value is an int total over a positive int denominator')
    value, bound = Fraction(total, denominator), _threshold(threshold)
    return (value > bound) - (value < bound)


def common_clusters(*sides: dict[int, int]) -> list[int]:
    """The clusters with a total on every side, ascending."""
    if not sides or not all(type(side) is dict and all(map(_int, side)) for side in sides):
        raise ScorerError('scorer: each side is a dict of int cluster to total')
    common = set(sides[0])
    for side in sides[1:]:
        common &= set(side)
    return sorted(common)
