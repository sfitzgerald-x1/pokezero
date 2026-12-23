"""Horizon-free policy for the stable and cooldown phases of V2 training."""
from dataclasses import dataclass, replace
import math
from numbers import Real
from typing import Literal, Protocol

from .v5_contract import _binding
from .v2_lr_start import LRStart as StartPolicy

MILLION = 1_000_000
BACKSTOP_STEPS = (50 * MILLION, 75 * MILLION)
FINAL_COOLDOWN = (90 * MILLION, 100 * MILLION)


class LRStart(Protocol):
    """The LR-start owner resolves scaling and computes the warmup rate."""

    @property
    def warmup_updates(self) -> int: ...

    @property
    def scaling(self) -> Literal['linear', 'sqrt']: ...

    @property
    def initial_lr(self) -> float:
        """The already-scaled peak LR, before applying warmup."""
        ...

    def rate_at(self, completed_updates: int) -> float:
        """Rate of the next update. Warmup update W reaches initial_lr."""
        ...


@dataclass(frozen=True)
class CampaignStart:
    """Adapt the reviewed LR-start policy and its already-scaled peak."""

    policy: StartPolicy
    initial_lr: float

    @property
    def warmup_updates(self) -> int:
        return self.policy.warmup_updates

    @property
    def scaling(self) -> str:
        return self.policy.scaling

    def rate_at(self, completed_updates: int) -> float:
        return self.policy.rate(self.initial_lr, completed_updates)


def _positive_rate(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _validate_start(start):
    if (type(start.warmup_updates) is not int or start.warmup_updates <= 0
            or start.scaling not in ('linear', 'sqrt') or not _positive_rate(start.initial_lr)):
        raise ValueError('positive global warmup, linear/sqrt scaling and finite scaled peak LR required')


@dataclass(frozen=True)
class CheckpointAnchor:
    """Values read from a verified, completed parent checkpoint by its loader."""

    sha256: str
    declared_games: int
    completed_updates: int
    applied_lr: float

    def __post_init__(self):
        _binding(self.sha256)
        if (any(type(x) is not int or x <= 0 for x in (self.declared_games, self.completed_updates))
                or not _positive_rate(self.applied_lr)):
            raise ValueError('positive committed games, completed updates and applied LR required')
        object.__setattr__(self, 'applied_lr', float(self.applied_lr))


@dataclass(frozen=True)
class Cooldown:
    parent: CheckpointAnchor
    end_game: int
    # Optional declared re-warm (see ``CampaignSchedule.fork_rewarm``): hold ``hold_rate`` through
    # ``hold_end_game``, then decay linearly to ``final_rate`` at ``end_game``. All three or none.
    hold_rate: float | None = None
    hold_end_game: int | None = None
    final_rate: float | None = None

    def __post_init__(self):
        parent = CheckpointAnchor(**self.parent) if type(self.parent) is dict else self.parent
        if type(parent) is not CheckpointAnchor or type(self.end_game) is not int or self.end_game <= parent.declared_games:
            raise ValueError('finite cooldown must end after the committed parent boundary')
        object.__setattr__(self, 'parent', parent)
        declared = (self.hold_rate, self.hold_end_game, self.final_rate)
        if any(value is not None for value in declared):
            if (not _positive_rate(self.hold_rate) or not _positive_rate(self.final_rate)
                    or type(self.hold_end_game) is not int
                    or not parent.declared_games <= self.hold_end_game < self.end_game):
                raise ValueError('re-warmed fork needs positive hold/final rates and a hold end inside the fork')
            object.__setattr__(self, 'hold_rate', float(self.hold_rate))
            object.__setattr__(self, 'final_rate', float(self.final_rate))

    def rate_at_game(self, game):
        origin = self.parent.declared_games
        if not origin <= game <= self.end_game:
            raise ValueError('game coordinate is outside the finite cooldown')
        if self.hold_rate is not None:
            if game <= self.hold_end_game:
                return self.hold_rate
            fraction = (game - self.hold_end_game) / (self.end_game - self.hold_end_game)
            return self.hold_rate + (self.final_rate - self.hold_rate) * fraction
        fraction = (game - origin) / (self.end_game - origin)
        return self.parent.applied_lr * (1 - .9 * fraction)


@dataclass(frozen=True)
class CampaignSchedule:
    step_down_games: tuple[int, ...] = BACKSTOP_STEPS
    cooldown: Cooldown | None = None
    final_cooldown: tuple[int, int] | None = FINAL_COOLDOWN

    def __post_init__(self):
        if type(self.step_down_games) not in (tuple, list):
            raise ValueError('ordered absolute step-down games required')
        knots = tuple(self.step_down_games)
        if (len(knots) > 2 or any(type(game) is not int or game <= 0 for game in knots)
                or tuple(sorted(set(knots))) != knots):
            raise ValueError('at most two distinct increasing positive step-down games required')
        object.__setattr__(self, 'step_down_games', knots)
        cooldown = Cooldown(**self.cooldown) if type(self.cooldown) is dict else self.cooldown
        if cooldown is not None and (type(cooldown) is not Cooldown
                or any(game >= cooldown.parent.declared_games for game in knots)):
            raise ValueError('cooldown includes only step-downs applied before its parent boundary')
        object.__setattr__(self, 'cooldown', cooldown)
        final = self.final_cooldown
        if final is not None:
            if (type(final) not in (tuple, list) or len(final) != 2
                    or any(type(game) is not int for game in final)
                    or not 0 < final[0] < final[1] or any(game >= final[0] for game in knots)
                    or cooldown is not None):
                raise ValueError('automatic final cooldown must follow all stable-game steps')
            object.__setattr__(self, 'final_cooldown', tuple(final))

    def advance_next_step(self, committed_game):
        """Apply a recorded decision at a committed boundary. Never add a step."""
        if type(committed_game) is not int or committed_game <= 0:
            raise ValueError('positive committed game boundary required to advance a step')
        if self.cooldown is None:
            for index, knot in enumerate(self.step_down_games):
                if knot == committed_game:
                    return self
                if knot > committed_game:
                    steps = self.step_down_games
                    return replace(self, step_down_games=steps[:index] + (committed_game,) + steps[index + 1:])
        return self

    def fork_cooldown(self, start: LRStart, parent: CheckpointAnchor, *, end_game):
        """Freeze a child schedule without changing the parent's future knots."""
        _validate_start(start)
        if self.cooldown is not None or type(parent) is not CheckpointAnchor:
            raise ValueError('cooldown needs an original completed campaign checkpoint')
        if parent.completed_updates < start.warmup_updates:
            raise ValueError('cooldown cannot start before warmup completes')
        if self.final_cooldown is not None and parent.declared_games > self.final_cooldown[0]:
            raise ValueError('diagnostic cooldown must branch before the main run has decayed')
        inherited = tuple(game for game in self.step_down_games if game < parent.declared_games)
        if parent.applied_lr != start.initial_lr * .3 ** len(inherited):
            raise ValueError('parent applied LR differs from its stable campaign rate')
        return CampaignSchedule(inherited, Cooldown(parent, end_game), final_cooldown=None)

    def fork_rewarm(self, start: LRStart, parent: CheckpointAnchor, *, end_game, hold_rate, hold_end_game,
                    final_rate):
        """Branch a fork with a declared rate from any completed campaign checkpoint after warmup.

        Unlike ``fork_cooldown`` the rate does not derive from the parent's applied rate, so a fork may
        branch from a parent that has already decayed (e.g. a completed campaign's final checkpoint). Step-downs
        before the parent stay recorded; the parent's future knots and final cooldown do not apply.
        A re-warmed fork may itself be continued (chained) from its final checkpoint, i.e. once the
        parent's own re-warmed cooldown has reached its declared end game.
        """
        _validate_start(start)
        if type(parent) is not CheckpointAnchor:
            raise ValueError('re-warmed fork needs an original completed campaign checkpoint')
        if self.cooldown is not None and (self.cooldown.hold_rate is None
                                          or self.cooldown.end_game != parent.declared_games):
            raise ValueError('re-warmed fork needs an original completed campaign checkpoint '
                             'or the final checkpoint of a completed re-warmed fork')
        if parent.completed_updates < start.warmup_updates:
            raise ValueError('re-warmed fork cannot start before warmup completes')
        inherited = tuple(game for game in self.step_down_games if game < parent.declared_games)
        return CampaignSchedule(inherited, Cooldown(parent, end_game, hold_rate=hold_rate,
                                                    hold_end_game=hold_end_game, final_rate=final_rate),
                                final_cooldown=None)

    def fork_linear_tail(self, start: LRStart, parent: CheckpointAnchor, *, end_game, final_rate):
        """Branch a linear tail from the parent's own applied rate down to a declared non-zero floor.

        The trunk's schedule and future are unchanged. A trunk that has already cooled, or a rate that is not the
        trunk's stable rate, is refused: a tail starts where the stable phase left off.
        """
        inherited = tuple(game for game in self.step_down_games if game < _tail_origin(parent))
        if self.final_cooldown is not None and parent.declared_games > self.final_cooldown[0]:
            raise ValueError('linear tail must branch before the main run has decayed')
        if self.cooldown is not None:
            raise ValueError('linear tail needs an uncooled campaign checkpoint')
        _validate_start(start)
        if parent.applied_lr != start.initial_lr * .3 ** len(inherited):
            raise ValueError('parent applied LR differs from its stable campaign rate')
        return _linear_tail(start, parent, inherited, end_game, final_rate)

    def validate_next_window(self, start: LRStart, window, completed_updates):
        """Validate a newly bound window. Resume reuses the original cursor/window."""
        _validate_start(start)
        if type(completed_updates) is not int or completed_updates < 0:
            raise ValueError('nonnegative global completed-update cursor required')
        if any(window.start_game < game < window.end_game for game in self.step_down_games):
            raise ValueError('campaign step-down must be at a declared iteration boundary')
        if completed_updates < start.warmup_updates and any(game <= window.start_game for game in self.step_down_games):
            raise ValueError('campaign step-down cannot precede completed warmup')
        final = self.final_cooldown
        if final is not None and (window.start_game < final[0] < window.end_game or window.end_game > final[1]
                                  or window.start_game >= final[0] and completed_updates < start.warmup_updates):
            raise ValueError('final cooldown requires an aligned window within its finite extent after warmup')
        decay = self.cooldown
        if decay is not None:
            parent = decay.parent
            if (window.start_game < parent.declared_games or window.end_game > decay.end_game
                    or completed_updates < parent.completed_updates
                    or window.start_game == parent.declared_games and completed_updates != parent.completed_updates):
                raise ValueError('new window or update cursor is outside the finite cooldown lineage')

    def window_rate(self, start: LRStart, window, *, completed_updates, offset, window_updates):
        """Rate at an update's left edge in a bound window, independent of total games."""
        decay = self.cooldown
        final = self.final_cooldown
        steps = sum(game <= window.start_game for game in self.step_down_games)
        if final is not None and window.start_game >= final[0]:
            position = _window_game(window, offset, window_updates)
            if position >= final[1]:
                raise ValueError('update beyond automatic final cooldown')
            return start.initial_lr * .3 ** steps * (1 - .9 * (position - final[0]) / (final[1] - final[0]))
        if decay is not None and window.start_game >= decay.parent.declared_games:
            if completed_updates < decay.parent.completed_updates:
                raise ValueError('invalid update cursor within the cooldown window')
            return decay.rate_at_game(_window_game(window, offset, window_updates))
        if completed_updates < start.warmup_updates:
            return start.rate_at(completed_updates)
        return start.initial_lr * .3 ** steps


def _tail_origin(parent):
    if type(parent) is not CheckpointAnchor:
        raise ValueError('linear tail needs an original completed campaign checkpoint')
    return parent.declared_games


def _linear_tail(start, parent, inherited, end_game, final_rate):
    """The re-warmed fork record with a zero-length hold at the parent's applied rate, so no serialized field is new."""
    if parent.completed_updates < start.warmup_updates:
        raise ValueError('linear tail cannot start before warmup completes')
    if not _positive_rate(final_rate) or not final_rate < parent.applied_lr:
        raise ValueError('linear tail needs a finite floor above zero and below the parent applied LR')
    return CampaignSchedule(inherited, Cooldown(parent, end_game, hold_rate=parent.applied_lr,
                                                hold_end_game=parent.declared_games, final_rate=final_rate),
                            final_cooldown=None)


LR_TRUNK = 'wsd'                          # the declared name: warmup, then the constant peak
LR_TRUNK_NAMES = (LR_TRUNK, 'constant')   # accepted spellings of the same schedule


def stable_trunk():
    """Warmup, then the scaled peak for as long as the run lasts: no step-down, no final cooldown and no horizon."""
    return CampaignSchedule((), None, None)


def is_stable_trunk(campaign):
    return type(campaign) is CampaignSchedule and campaign == stable_trunk()


def tail_floor(peak, *, end_lr=None, floor_fraction=None):
    """The floor of a linear tail: an absolute rate, or a fraction of the scaled peak. Exactly one, strictly between
    zero and the peak."""
    if not _positive_rate(peak):
        raise ValueError('linear tail needs a finite positive peak LR')
    if (end_lr is None) == (floor_fraction is None):
        raise ValueError('linear tail needs exactly one of an end LR and a floor fraction')
    if floor_fraction is not None:
        if not _positive_rate(floor_fraction) or not floor_fraction < 1:
            raise ValueError('linear tail floor fraction must lie in (0, 1)')
        return float(peak) * float(floor_fraction)
    if not _positive_rate(end_lr) or not end_lr < peak:
        raise ValueError('linear tail end LR must lie above zero and below the peak LR')
    return float(end_lr)


def _window_game(window, offset, updates):
    if type(offset) is not int or type(updates) is not int or not 0 <= offset < updates:
        raise ValueError('invalid update cursor within the cooldown window')
    return window.start_game + (window.end_game - window.start_game) * offset / updates


# ---------------------------------------------------------------------------
# Continuous LR decay (next-run recipe item 1, 2026-12-02).

CONTINUOUS_SHAPES = ('power', 'polynomial')


@dataclass(frozen=True)
class ContinuousSchedule:
    """Smooth multiplier on the scaled peak LR in absolute declared games; replaces step-downs and the final cooldown.

    ``shape='power'``: hold the peak through ``knee_game``, then ``(game / knee_game) ** -alpha`` with alpha derived
    so the multiplier is exactly ``end_fraction`` at ``end_game`` (a power law in games after a stable phase).
    ``shape='polynomial'``: ``end_fraction + (1 - end_fraction) * (1 - game / end_game) ** exponent`` from game 0 (a
    power law in games-to-go; ``exponent`` < 1 keeps the rate high longer and decays fastest near the end).

    The rate of an update is evaluated at the left edge of the update inside its bound window, like the final
    cooldown, so it is a pure function of (window, update offset, window updates, completed updates) and a resumed
    run reproduces every rate. During LR-start warmup the warmup rate is multiplied by the same factor. A separate
    type (not a CampaignSchedule field) so serialized step schedules of existing runs stay byte-identical.
    """
    shape: str
    end_game: int
    end_fraction: float
    knee_game: int | None = None
    exponent: float | None = None

    def __post_init__(self):
        if self.shape not in CONTINUOUS_SHAPES or type(self.end_game) is not int or self.end_game <= 0:
            raise ValueError('continuous decay needs a known shape and a positive integer end game')
        if not _positive_rate(self.end_fraction) or not self.end_fraction < 1:
            raise ValueError('continuous decay end fraction must lie in (0, 1)')
        object.__setattr__(self, 'end_fraction', float(self.end_fraction))
        if self.shape == 'power':
            if (type(self.knee_game) is not int or not 0 < self.knee_game < self.end_game
                    or self.exponent is not None):
                raise ValueError('power decay needs an integer knee game inside (0, end game) and no exponent')
        else:
            if self.knee_game is not None or not _positive_rate(self.exponent):
                raise ValueError('polynomial decay needs a positive exponent and no knee game')
            object.__setattr__(self, 'exponent', float(self.exponent))

    # Interface shared with CampaignSchedule ------------------------------------------------------------
    step_down_games = ()
    final_cooldown = None
    cooldown = None

    @property
    def alpha(self):
        """Power-law exponent of ``shape='power'`` (derived from the end constraint)."""
        if self.shape != 'power':
            raise ValueError('alpha is defined for power decay only')
        return math.log(1 / self.end_fraction) / math.log(self.end_game / self.knee_game)

    def fraction_at(self, game):
        """LR multiplier (of the scaled peak) at an absolute declared game in [0, end_game]."""
        if isinstance(game, bool) or not isinstance(game, Real) or not 0 <= game <= self.end_game:
            raise ValueError('game coordinate is outside the continuous decay')
        if self.shape == 'power':
            if game <= self.knee_game:
                return 1.
            return (game / self.knee_game) ** -self.alpha
        return self.end_fraction + (1 - self.end_fraction) * (1 - game / self.end_game) ** self.exponent

    def area(self, start_game=0, end_game=None):
        """Closed-form integral of the multiplier over [start_game, end_game] in games (peak-LR game units)."""
        end_game = self.end_game if end_game is None else end_game
        if not 0 <= start_game <= end_game <= self.end_game:
            raise ValueError('area bounds must lie inside the continuous decay')
        if self.shape == 'power':
            knee, alpha = self.knee_game, self.alpha
            held = max(0, min(end_game, knee) - start_game)
            lo, hi = max(start_game, knee), end_game
            if hi <= lo:
                return float(held)
            return held + knee / (1 - alpha) * ((hi / knee) ** (1 - alpha) - (lo / knee) ** (1 - alpha))
        p, total, rest = self.exponent, self.end_game, 1 - self.end_fraction
        def primitive(game):
            return self.end_fraction * game - rest * total * (1 - game / total) ** (p + 1) / (p + 1)
        return primitive(end_game) - primitive(start_game)

    def advance_next_step(self, committed_game):
        if type(committed_game) is not int or committed_game <= 0:
            raise ValueError('positive committed game boundary required to advance a step')
        raise ValueError('a continuous decay has no step-down to advance')

    def fork_cooldown(self, start, parent, *, end_game):
        raise ValueError('continuous decay does not support cooldown children')

    def fork_rewarm(self, start, parent, *, end_game, hold_rate, hold_end_game, final_rate):
        raise ValueError('continuous decay does not support re-warmed forks')

    def fork_linear_tail(self, start, parent, *, end_game, final_rate):
        """Branch a linear tail from a cosine/power/polynomial parent's own applied rate."""
        _validate_start(start)
        if _tail_origin(parent) > self.end_game or parent.applied_lr > start.initial_lr:
            raise ValueError('linear tail parent lies outside its continuous decay')
        return _linear_tail(start, parent, (), end_game, final_rate)

    def validate_next_window(self, start: LRStart, window, completed_updates):
        _validate_start(start)
        if type(completed_updates) is not int or completed_updates < 0:
            raise ValueError('nonnegative global completed-update cursor required')
        if not 0 <= window.start_game < window.end_game <= self.end_game:
            raise ValueError('continuous decay window must lie inside [0, end game]')

    def window_rate(self, start: LRStart, window, *, completed_updates, offset, window_updates):
        """Rate at an update's left edge in a bound window (pure function of the cursor; resume-exact)."""
        factor = self.fraction_at(_window_game(window, offset, window_updates))
        if completed_updates < start.warmup_updates:
            return start.rate_at(completed_updates) * factor
        return start.initial_lr * factor


def campaign_from_dict(raw):
    """A persisted campaign record (``asdict`` of either schedule type) back to its typed schedule."""
    if type(raw) is not dict:
        raise ValueError('campaign record must be a JSON object')
    if 'shape' in raw:
        return ContinuousSchedule(**raw)
    return CampaignSchedule(**raw)


CAMPAIGN_TYPES = (CampaignSchedule, ContinuousSchedule)
