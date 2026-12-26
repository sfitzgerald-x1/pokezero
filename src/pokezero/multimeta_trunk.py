"""Optional checked controls shared by monthly recipes, declarations and fused launches."""
from dataclasses import dataclass, asdict
import math

from .v2_campaign_schedule import ContinuousSchedule, LR_TRUNK

STAGE_A_SEED = 1582026


def mandatory_pins(rounds):
    return [r for r in (4500, 5400, 6000, 6750) if r <= rounds]


def check_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('row_permutation_seed must be a nonnegative 63-bit integer')
    return seed


@dataclass(frozen=True)
class PowerSchedule:
    shape: str
    knee_game: int
    end_game: int
    end_fraction: float
    warmup_updates: int
    peak_lr: float

    def __post_init__(self):
        if (self.shape != 'power' or type(self.warmup_updates) is not int or self.warmup_updates <= 0
                or type(self.peak_lr) is not float or not math.isfinite(self.peak_lr) or self.peak_lr <= 0
                or type(self.end_fraction) is not float):
            raise ValueError('continuous_schedule requires power, positive warmup updates and finite float rates')
        self.decay()  # Validate the exact worker schedule.

    def decay(self):
        return ContinuousSchedule(self.shape, self.end_game, self.end_fraction, self.knee_game)

    def covers(self, games, smoke):
        return self.end_game == games or (smoke and self.end_game > games)

    def argv(self):
        return ['--lr-decay', f'power:knee_game={self.knee_game},end_game={self.end_game},end_fraction={self.end_fraction}']


@dataclass(frozen=True)
class CheckpointRetention:
    retain_every_rounds: int = 100
    pin_completed_rounds: tuple[int, ...] = ()
    retain_last_committed: int = 2

    def __post_init__(self):
        self.validate()

    def validate(self):
        if type(self.retain_last_committed) is not int or self.retain_last_committed < 2:
            raise ValueError('retain_last_committed must be at least 2')
        pins = self.pin_completed_rounds
        if (type(self.retain_every_rounds) is not int or self.retain_every_rounds <= 0 or type(pins) is not tuple
                or any(type(r) is not int or r <= 0 for r in pins) or len(set(pins)) != len(pins)):
            raise ValueError('checkpoint retention needs a positive interval and unique positive completed rounds')

    def iterations(self, rounds):
        if any(r > rounds for r in self.pin_completed_rounds):
            raise ValueError('checkpoint milestone beyond the declared horizon')
        return {r - 1 for r in (*range(self.retain_every_rounds, rounds + 1, self.retain_every_rounds),
                                *self.pin_completed_rounds)}

    def argv(self):
        return ['--retain-every-rounds', str(self.retain_every_rounds),
                *(['--retain-last-committed', str(self.retain_last_committed)] if self.retain_last_committed != 2 else []),
                *(arg for r in self.pin_completed_rounds for arg in ('--pin-completed-round', str(r)))]


def _check_controls(schedule, block_games, seed, retention, smoke, rounds):
    if seed is not None:
        check_seed(seed)
    elif schedule is not None or block_games is not None:
        raise ValueError('power and block runs require row_permutation_seed')
    if retention is not None:
        if type(retention) is not CheckpointRetention:
            raise ValueError('typed checkpoint retention required')
        retention.validate()
        if rounds is not None:
            retention.iterations(rounds)
    if schedule is not None and smoke is not True:
        if seed != STAGE_A_SEED:
            raise ValueError(f'production power trunks require row_permutation_seed={STAGE_A_SEED}')
        if retention is None:
            raise ValueError('production power trunks require checkpoint_retention')
        if 100 % retention.retain_every_rounds:
            raise ValueError('retain_every_rounds must divide 100')
        missing = set(mandatory_pins(rounds)) - set(retention.pin_completed_rounds)
        if missing:
            raise ValueError(f'pin_completed_rounds missing mandatory milestones {sorted(missing)}')


def check_plan_controls(plan):
    schedule = getattr(plan, 'continuous_schedule', None)
    retention = getattr(plan, 'checkpoint_retention', None)
    _check_controls(schedule, getattr(getattr(plan, 'set_source_mixture', None), 'block_games', None),
                    getattr(plan, 'row_permutation_seed', None), retention, getattr(plan, 'smoke', False),
                    len(plan.iterations) if schedule is not None or retention is not None else None)


def read_options(values, *, rounds=None):
    """Decode only present fields. No defaults on declaration readback."""
    result = {}
    if 'row_permutation_seed' in values:
        result['row_permutation_seed'] = check_seed(values['row_permutation_seed'])
    if 'continuous_schedule' in values:
        if 'lr_trunk' in values or 'fork_tail_end_lr' in values:
            raise ValueError('continuous_schedule excludes lr_trunk and fork_tail_end_lr')
        try:
            result['continuous_schedule'] = PowerSchedule(**values['continuous_schedule'])
        except TypeError as error:
            raise ValueError('invalid continuous_schedule fields') from error
    if 'checkpoint_retention' in values:
        raw = values['checkpoint_retention']
        if (type(raw) is not dict or set(raw) - {'retain_every_rounds', 'pin_completed_rounds', 'retain_last_committed'}
                or type(raw.get('pin_completed_rounds', [])) is not list):
            raise ValueError('invalid checkpoint_retention fields')
        result['checkpoint_retention'] = CheckpointRetention(
            raw.get('retain_every_rounds', 100), tuple(raw.get('pin_completed_rounds', [])),
            raw.get('retain_last_committed', 2))
    schedule = result.get('continuous_schedule')
    if rounds is None and schedule is not None:
        rounds = schedule.end_game // 20_000
    mixture = values.get('set_source_mixture', {})
    if type(mixture) is not dict:
        raise ValueError('invalid set_source_mixture document')
    block_games = mixture.get('block_games', values.get('block_games'))
    _check_controls(schedule, block_games, result.get('row_permutation_seed'), result.get('checkpoint_retention'),
                    values.get('smoke', False), rounds)
    return result


def trunk_options(trunk, launch):
    """Apply defaults only when compiling new recipes, never to existing manifests."""
    values = dict(trunk)
    rounds = trunk['games'] // 20_000
    power = 'continuous_schedule' in values
    if (power and values.get('smoke') is True) or (not power and trunk['games'] in (120_000_000, 135_000_000)):
        policy = values.get('checkpoint_retention', {})
        if type(policy) is dict:
            values['checkpoint_retention'] = {'pin_completed_rounds': mandatory_pins(rounds), **policy}
    result = read_options(values, rounds=rounds)
    if 'continuous_schedule' in result:
        schedule = result['continuous_schedule']
        if (not schedule.covers(trunk['games'], trunk.get('smoke', False))
                or schedule.warmup_updates != launch.get('lr_warmup_updates')):
            raise ValueError('continuous_schedule must match trunk games and launch warmup')
    else:
        if values.get('lr_trunk', LR_TRUNK) != LR_TRUNK:
            raise ValueError('lr_trunk must be wsd')
        result['lr_trunk'] = LR_TRUNK
    return result


def check_plan(plan):
    schedule, retention = plan.continuous_schedule, plan.checkpoint_retention
    check_plan_controls(plan)
    if schedule is not None and (type(schedule) is not PowerSchedule or plan.lr_trunk is not None
            or plan.fork_tail_end_lr is not None or not schedule.covers(plan.game_offsets[-1], plan.smoke)):
        raise ValueError('plan needs one typed trunk schedule matching the horizon')
    if (schedule is not None or retention is not None or plan.row_permutation_seed is not None) and (
            not plan.compact or plan.set_source_mixture is None):
        raise ValueError('declared multi-meta controls require a compact mixture')


def manifest_options(plan):
    result = {}
    if plan.row_permutation_seed is not None:
        result['row_permutation_seed'] = plan.row_permutation_seed
    if plan.continuous_schedule is not None:
        result['continuous_schedule'] = asdict(plan.continuous_schedule)
    if plan.checkpoint_retention is not None:
        policy = plan.checkpoint_retention
        result['checkpoint_retention'] = dict(retain_every_rounds=policy.retain_every_rounds,
                                              pin_completed_rounds=list(policy.pin_completed_rounds))
        if policy.retain_last_committed != 2:
            result['checkpoint_retention']['retain_last_committed'] = policy.retain_last_committed
    return result
