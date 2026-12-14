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
from typing import Any, Iterable, Mapping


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


@dataclass(frozen=True)
class ScorerSpec:
    """The plan's scorer block, checked: the fixed score convention and the bootstrap's draws, seed and order indices."""
    draws: int
    seed: int
    level: float
    order: tuple[int, int]

    def __post_init__(self):
        if not (_int(self.draws) and self.draws >= 2 and _int(self.seed) and self.seed >= 0):
            raise ScorerError('scorer: the bootstrap needs an int draw count of at least two and a non-negative int seed')
        if type(self.level) is not float or not 0 < self.level < 1:
            raise ScorerError('scorer: the interval level is a float strictly between 0 and 1')
        if type(self.order) is not tuple or len(self.order) != 2 or not all(map(_int, self.order)):
            raise ScorerError('scorer: the interval order indices are two ints')
        low, high = self.order
        if not (0 <= low < high < self.draws and low + high == self.draws - 1):
            raise ScorerError('scorer: the order indices must be symmetric within the draws')
        if abs(low - self.draws * (1 - self.level) / 2) > .5:
            raise ScorerError('scorer: the order indices do not give the declared interval level')

    @classmethod
    def from_plan(cls, block: Any) -> 'ScorerSpec':
        """A spec from the plan's scorer block, refusing any key, convention or type other than the declared ones."""
        if type(block) is not dict or set(block) != set(SPEC_KEYS):
            found = sorted(block) if type(block) is dict else []
            raise ScorerError(f'scorer: the plan block must carry exactly {list(SPEC_KEYS)}, not {found}')
        convention = dict(win=WIN, natural_draw=NATURAL_DRAW, loss=LOSS, cap=CAP)
        for key, expected in convention.items():
            if not _number(block[key]) or block[key] != expected:
                raise ScorerError(f'scorer: {key} scores {expected}, not {block[key]!r}')
        if (block['cluster_score'] != 'mean_of_two_seats' or block['interval'] != 'percentile_bootstrap_whole_cluster'
                or block['bootstrap_generator'] != GENERATOR):
            raise ScorerError('scorer: only the two-seat cluster mean and the whole-cluster percentile bootstrap are '
                              'implemented')
        order = block['interval_order_indices']
        if type(order) is not list:
            raise ScorerError('scorer: the interval order indices are a list of two ints')
        return cls(block['bootstrap_draws'], block['bootstrap_seed'], block['interval_level'], tuple(order))


@dataclass(frozen=True)
class Game:
    """One game of a match, from the candidate's side. ``winner`` is the engine's code (0, 1, or 2 for a natural draw)
    for a COMPLETE game and None for a CAPPED one; any other status is a refusal."""
    cluster: int
    seat: int
    status: str
    winner: int | None


def game_score(game: Game) -> float:
    """The candidate's score of one terminal game; a refused or malformed game is refused, never scored."""
    if type(game) is not Game or not _int(game.cluster) or game.seat not in (0, 1) or type(game.seat) is not int:
        raise ScorerError('scorer: a game is a Game with an int cluster and seat 0 or 1')
    if game.status not in TERMINAL:
        raise ScorerError(f'scorer: cluster {game.cluster} seat {game.seat} ended {game.status!r}; a refused or '
                          f'unfinished game leaves the match unscored')
    if game.status == 'CAPPED':
        if game.winner is not None:
            raise ScorerError(f'scorer: capped game at cluster {game.cluster} seat {game.seat} records a winner')
        return CAP
    if type(game.winner) is not int or game.winner not in (0, 1, NATURAL_DRAW_WINNER):
        raise ScorerError(f'scorer: complete game at cluster {game.cluster} seat {game.seat} has no valid winner')
    if game.winner == NATURAL_DRAW_WINNER:
        return NATURAL_DRAW
    return WIN if game.winner == game.seat else LOSS


def cluster_scores(games: Iterable[Game], clusters: Iterable[int]) -> dict[int, float]:
    """{cluster: mean of its two seats} for exactly the expected clusters, each with one game per seat."""
    expected = list(clusters)
    if not expected or not all(map(_int, expected)) or len(set(expected)) != len(expected):
        raise ScorerError('scorer: the expected clusters are distinct ints, at least one')
    wanted = set(expected)
    seats: dict[int, dict[int, float]] = {}
    for game in games:
        score = game_score(game)
        if game.cluster not in wanted:
            raise ScorerError(f'scorer: unexpected game at cluster {game.cluster}')
        pair = seats.setdefault(game.cluster, {})
        if game.seat in pair:
            raise ScorerError(f'scorer: duplicate game at cluster {game.cluster} seat {game.seat}')
        pair[game.seat] = score
    missing = sorted(c for c in expected if set(seats.get(c, ())) != {0, 1})
    if missing:
        raise ScorerError(f'scorer: {len(missing)} clusters lack a game on a seat (first {missing[0]}); the match is '
                          f'unscored')
    return {c: (seats[c][0] + seats[c][1]) / 2 for c in sorted(expected)}


def caps(games: Iterable[Game]) -> int:
    """How many games stopped at the request cap (scored 0 and reported separately)."""
    count = 0
    for game in games:
        game_score(game)
        count += game.status == 'CAPPED'
    return count


def _rows(columns: tuple[Mapping[int, float], ...], clusters: Iterable[int]) -> list[tuple[float, ...]]:
    order = sorted(clusters)
    if not order or len(set(order)) != len(order) or not all(map(_int, order)):
        raise ScorerError('scorer: the bootstrap needs distinct int clusters, at least one')
    rows = []
    for c in order:
        if any(c not in column for column in columns):
            raise ScorerError(f'scorer: cluster {c} has no score on every side')
        row = tuple(column[c] for column in columns)
        if not all(type(v) is float and v in (0.0, .25, .5, .75, 1.0) for v in row):
            raise ScorerError(f'scorer: cluster {c} has a score that is not a two-seat mean')
        rows.append(row)
    return rows


def _bootstrap(rows: list[tuple[float, ...]], spec: ScorerSpec) -> list[list[float]]:
    """Per column, the sorted resampled means: one ``randrange(n)`` per resampled cluster, shared by every column."""
    if type(spec) is not ScorerSpec:
        raise ScorerError('scorer: a ScorerSpec is required')
    n, width = len(rows), len(rows[0])
    rng = random.Random(spec.seed)
    draws: list[list[float]] = [[] for _ in range(width)]
    for _ in range(spec.draws):
        sums = [0.0] * width
        for _ in range(n):
            row = rows[rng.randrange(n)]
            for i in range(width):
                sums[i] += row[i]
        for i in range(width):
            draws[i].append(sums[i] / n)
    return draws


def summary(scores: Mapping[int, float], spec: ScorerSpec) -> dict[str, Any]:
    """Point score (mean of the cluster scores) and its whole-cluster percentile interval."""
    rows = _rows((scores,), scores)
    resampled, = _bootstrap(rows, spec)
    ordered = sorted(resampled)
    low, high = spec.order
    return dict(score=math.fsum(r[0] for r in rows) / len(rows), interval=[ordered[low], ordered[high]],
                clusters=len(rows))


def paired_difference(candidate: Mapping[int, float], reference: Mapping[int, float], clusters: Iterable[int],
                      spec: ScorerSpec) -> dict[str, Any]:
    """Candidate minus reference on exactly ``clusters`` (each must be scored on both sides), with the same bootstrap:
    each draw resamples whole clusters once, and the difference is that draw's candidate mean minus its reference
    mean. The two sides' own intervals come from the same draws."""
    rows = _rows((reference, candidate), clusters)
    ref_draws, cand_draws = _bootstrap(rows, spec)
    low, high = spec.order

    def interval(values):
        ordered = sorted(values)
        return [ordered[low], ordered[high]]

    n = len(rows)
    ref_mean = math.fsum(r[0] for r in rows) / n
    cand_mean = math.fsum(r[1] for r in rows) / n
    return dict(estimate=cand_mean - ref_mean, interval=interval([d - a for a, d in zip(ref_draws, cand_draws)]),
                candidate=dict(score=cand_mean, interval=interval(cand_draws)),
                reference=dict(score=ref_mean, interval=interval(ref_draws)), clusters=n)


def common_clusters(*sides: Mapping[int, float]) -> list[int]:
    """The clusters scored on every side, ascending."""
    if not sides:
        raise ScorerError('scorer: at least one side is required')
    common = set(sides[0])
    for side in sides[1:]:
        common &= set(side)
    return sorted(common)
