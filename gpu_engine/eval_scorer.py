"""The declared scorer of a paired-seat evaluation match.

Each cluster is one registered start played twice, once from each seat. A game scores, for the candidate:

- a win 1, a natural draw (both sides out at once) 0.5, a loss 0;
- a game stopped at the request cap 0, counted separately.

A cluster's score is the mean of its two seats. A match is scored only when every expected cluster has exactly one
terminal game on each seat: a refused, missing, duplicate or unexpected game leaves the whole match unscored, and no
partial score is ever produced.

The interval is a whole-cluster percentile bootstrap: each draw resamples n clusters with replacement from a
``random.Random`` seeded by the plan, and the interval is the pair of order statistics the plan names. The paired
variant resamples whole clusters once per draw and differences the two resampled means, so both sides share every
draw. The bootstrap parameters come from the plan's scorer block (``ScorerSpec.from_plan``); this module holds no
default for them.

``v2_engine_evaluation.score`` is the undeclared evaluator's summary and is unchanged: it counts wins only and uses
another interval.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Iterable


WIN, NATURAL_DRAW, LOSS, CAP = 1.0, 0.5, 0.0, 0.0
NATURAL_DRAW_WINNER = 2        # the engine's winner code when both sides are out at once
TERMINAL = ('COMPLETE', 'CAPPED')
GENERATOR = 'python_random.Random'
SPEC_KEYS = ('bootstrap_draws', 'bootstrap_generator', 'bootstrap_seed', 'cap', 'cluster_score', 'interval',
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
    if not (_int(draws) and draws >= 2 and _int(seed) and seed >= 0):
        raise ScorerError('scorer: the bootstrap needs an int draw count of at least two and a non-negative int seed')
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
        if type(block) is not dict or not all(type(key) is str for key in block) or set(block) != set(SPEC_KEYS):
            raise ScorerError(f'scorer: the plan block must be a dict carrying exactly {list(SPEC_KEYS)}')
        convention = dict(win=WIN, natural_draw=NATURAL_DRAW, loss=LOSS, cap=CAP)
        for key, expected in convention.items():
            if not _number(block[key]) or block[key] != expected:
                raise ScorerError(f'scorer: {key} scores {expected}')
        named = dict(cluster_score='mean_of_two_seats', interval='percentile_bootstrap_whole_cluster',
                     bootstrap_generator=GENERATOR)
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


def _game(game: Any) -> tuple[int, int, str, float]:
    """(cluster, seat, status, score) of one terminal game, read once and checked (exact types before any comparison);
    a refused or malformed game is refused, never scored."""
    cluster, seat, status, winner = _fields(game, Game, _GAME_FIELDS)
    if not _int(cluster) or not _int(seat) or seat not in (0, 1) or type(status) is not str:
        raise ScorerError('scorer: a game has an int cluster, seat 0 or 1 and a str status')
    if status not in TERMINAL:
        raise ScorerError(f'scorer: cluster {cluster} seat {seat} did not end COMPLETE or CAPPED; a refused or '
                          f'unfinished game leaves the match unscored')
    if status == 'CAPPED':
        if winner is not None:
            raise ScorerError(f'scorer: capped game at cluster {cluster} seat {seat} records a winner')
        return cluster, seat, status, CAP
    if not _int(winner) or winner not in (0, 1, NATURAL_DRAW_WINNER):
        raise ScorerError(f'scorer: complete game at cluster {cluster} seat {seat} has no valid winner')
    if winner == NATURAL_DRAW_WINNER:
        return cluster, seat, status, NATURAL_DRAW
    return cluster, seat, status, WIN if winner == seat else LOSS


def game_score(game: Game) -> float:
    """The candidate's score of one terminal game."""
    return _game(game)[3]


def _clusters(clusters: Iterable[int]) -> list[int]:
    expected = list(clusters)
    if not expected or not all(map(_int, expected)) or len(set(expected)) != len(expected):
        raise ScorerError('scorer: the clusters are distinct ints, at least one')
    return expected


def cluster_scores(games: Iterable[Game], clusters: Iterable[int]) -> dict[int, float]:
    """{cluster: mean of its two seats} for exactly the expected clusters, each with one game per seat."""
    expected = _clusters(clusters)
    wanted = set(expected)
    seats: dict[int, dict[int, float]] = {}
    for game in games:
        cluster, seat, _, score = _game(game)
        if cluster not in wanted:
            raise ScorerError(f'scorer: unexpected game at cluster {cluster}')
        pair = seats.setdefault(cluster, {})
        if seat in pair:
            raise ScorerError(f'scorer: duplicate game at cluster {cluster} seat {seat}')
        pair[seat] = score
    missing = sorted(c for c in expected if set(seats.get(c, ())) != {0, 1})
    if missing:
        raise ScorerError(f'scorer: {len(missing)} clusters lack a game on a seat (first {missing[0]}); the match is '
                          f'unscored')
    return {c: (seats[c][0] + seats[c][1]) / 2 for c in sorted(expected)}


def caps(games: Iterable[Game]) -> int:
    """How many games stopped at the request cap (scored 0 and reported separately)."""
    return sum(_game(game)[2] == 'CAPPED' for game in games)


def _rows(columns: tuple[Any, ...], clusters: Iterable[int]) -> list[tuple[float, ...]]:
    if not all(type(column) is dict and all(map(_int, column)) for column in columns):
        raise ScorerError('scorer: cluster scores are a dict of int cluster to score')
    order = sorted(_clusters(clusters))
    rows = []
    for c in order:
        if any(c not in column for column in columns):
            raise ScorerError(f'scorer: cluster {c} has no score on every side')
        row = tuple(column[c] for column in columns)
        if not all(type(v) is float and v in (0.0, .25, .5, .75, 1.0) for v in row):
            raise ScorerError(f'scorer: cluster {c} has a score that is not a two-seat mean')
        rows.append(row)
    return rows


def _bootstrap(rows: list[tuple[float, ...]], draws: int, seed: int) -> list[list[float]]:
    """Per column, the resampled means: one ``randrange(n)`` per resampled cluster, shared by every column."""
    n, width = len(rows), len(rows[0])
    rng = random.Random(seed)
    resampled: list[list[float]] = [[] for _ in range(width)]
    for _ in range(draws):
        sums = [0.0] * width
        for _ in range(n):
            row = rows[rng.randrange(n)]
            for i in range(width):
                sums[i] += row[i]
        for i in range(width):
            resampled[i].append(sums[i] / n)
    return resampled


def summary(scores: dict[int, float], spec: ScorerSpec) -> dict[str, Any]:
    """Point score (mean of the cluster scores) and its whole-cluster percentile interval."""
    draws, seed, low, high = _checked_spec(spec)
    rows = _rows((scores,), list(scores) if type(scores) is dict else ())
    ordered = sorted(_bootstrap(rows, draws, seed)[0])
    return dict(score=math.fsum(r[0] for r in rows) / len(rows), interval=[ordered[low], ordered[high]],
                clusters=len(rows))


def paired_difference(candidate: dict[int, float], reference: dict[int, float], clusters: Iterable[int],
                      spec: ScorerSpec) -> dict[str, Any]:
    """Candidate minus reference on exactly ``clusters`` (each must be scored on both sides), with the same bootstrap:
    each draw resamples whole clusters once, and the difference is that draw's candidate mean minus its reference
    mean. The two sides' own intervals come from the same draws."""
    draws, seed, low, high = _checked_spec(spec)
    rows = _rows((reference, candidate), clusters)
    ref_draws, cand_draws = _bootstrap(rows, draws, seed)

    def interval(values):
        ordered = sorted(values)
        return [ordered[low], ordered[high]]

    n = len(rows)
    ref_mean = math.fsum(r[0] for r in rows) / n
    cand_mean = math.fsum(r[1] for r in rows) / n
    return dict(estimate=cand_mean - ref_mean, interval=interval([d - a for a, d in zip(ref_draws, cand_draws)]),
                candidate=dict(score=cand_mean, interval=interval(cand_draws)),
                reference=dict(score=ref_mean, interval=interval(ref_draws)), clusters=n)


def common_clusters(*sides: dict[int, float]) -> list[int]:
    """The clusters scored on every side, ascending."""
    if not sides or not all(type(side) is dict and all(map(_int, side)) for side in sides):
        raise ScorerError('scorer: each side is a dict of int cluster to score')
    common = set(sides[0])
    for side in sides[1:]:
        common &= set(side)
    return sorted(common)
