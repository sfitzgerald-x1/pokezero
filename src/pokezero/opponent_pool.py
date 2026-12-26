"""Named, opt-in historical opponent pools for compact campaign plans.

A plan without a pool keeps its original rule (``v5_run.opponent_history``). A declared pool replaces only the choice of
the 32 historical slots. The historical fraction, the per-game uniform draw and the lane layout stay the same.

``diverse_32_8r_16a_8f`` has three parts:
- 8 recent slots: the last 8 rounds before the current actor (None, as below, until 8 exist).
- 16 aged slots: one checkpoint per age in ``aged_rounds``. The ages are log-spaced multiples of 50 rounds. Each slot
  holds the newest checkpoint at a 50-round boundary that is at least that old, so the aged actors change only when the
  run crosses a boundary, not every round. A slot whose checkpoint does not exist yet (or predates warmup) is None, and
  its games are self-play, as in the original compact rule.
- 8 frozen slots: outsider actors declared by digest. They never change and are present from the first round.

Ordinary outsiders use a directory of ``<archive_sha256>.npz`` files. A specialize pool can instead pin completed
rounds of its verified trunk in slot order. Only the committed parent ledger supplies their artifact paths.
Every actor in one run shares one compiled forward, so an outsider must have the run's exact model metadata. That is
checked when the plan is built. The actor loader checks the archive itself (set source, mechanics, law, calculator).
"""
from bisect import bisect_left
from dataclasses import asdict, dataclass, fields
import hashlib
from operator import attrgetter
from pathlib import Path
import re

DIVERSE_32_8R_16A_8F = 'diverse_32_8r_16a_8f'
OPPONENT_SLOTS = 32
_ITERATION = attrgetter('iteration')
_LABEL = re.compile(r'[a-z0-9][a-z0-9._-]{0,63}')
_DIGEST = re.compile(r'[0-9a-f]{64}')


def _positive(value):
    return type(value) is int and value > 0


@dataclass(frozen=True)
class PoolRule:
    """Slot counts and ages of a named rule. Registered rules are reviewed constants, not run options."""
    name: str
    opponent_rule: str
    recent_slots: int
    aged_rounds: tuple
    quantum_rounds: int
    frozen_slots: int

    def __post_init__(self):
        if not all(_positive(value) for value in (self.recent_slots, self.quantum_rounds, self.frozen_slots)):
            raise ValueError('opponent pool rule: positive slot counts and quantum required')
        ages = self.aged_rounds
        if type(ages) is not tuple or not ages or any(not _positive(age) or age % self.quantum_rounds for age in ages):
            raise ValueError('opponent pool rule: aged slots need positive multiples of the quantum')
        if list(ages) != sorted(set(ages)) or ages[0] <= self.recent_slots:
            raise ValueError('opponent pool rule: aged slots need increasing ages older than the recent window')
        if self.slots != OPPONENT_SLOTS:
            raise ValueError(f'opponent pool rule: the slots sum to {self.slots}, not {OPPONENT_SLOTS}')

    @property
    def aged_slots(self):
        return len(self.aged_rounds)

    @property
    def slots(self):
        return self.recent_slots + self.aged_slots + self.frozen_slots


RULES = {rule.name: rule for rule in (
    # Ages: 50 * (8192 / 50) ** (k / 15) for k = 0..15, rounded to distinct multiples of 50. At 20,000 games a round
    # they run from 1M to 164M games.
    PoolRule(DIVERSE_32_8R_16A_8F, 'UNIFORM_8_RECENT_16_QUANTIZED_LOG_AGE_8_FROZEN_SLOTS_ELSE_CURRENT', 8,
             (50, 100, 150, 200, 250, 300, 400, 550, 750, 1050, 1500, 2100, 2950, 4150, 5850, 8200), 50, 8),
)}


@dataclass(frozen=True)
class FrozenOutsider:
    """One frozen opponent, bound by digest. It duck-types the snapshot fields an actor load reads."""
    label: str
    archive_sha256: str
    checkpoint_sha256: str
    model_sha256: str

    def __post_init__(self):
        if type(self.label) is not str or _LABEL.fullmatch(self.label) is None:
            raise ValueError('frozen outsider: a short lowercase label is required')
        for name in ('archive_sha256', 'checkpoint_sha256', 'model_sha256'):
            value = getattr(self, name)
            if type(value) is not str or _DIGEST.fullmatch(value) is None:
                raise ValueError(f'frozen outsider {self.label}: {name} must be a SHA-256')

    @property
    def archive(self):
        return f'{self.archive_sha256}.npz'

    @property
    def iteration(self):
        """Not a round of this run. In particular not -1, which would admit the initializer exception."""
        return None


def _exact_keys(value, names, context):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError(f'{context}: exactly the fields {", ".join(names)} are required')


@dataclass(frozen=True)
class FrozenAncestors:
    parent_identity: str
    parent_games: int
    parent_checkpoint_sha256: str
    completed_rounds: tuple

    def __post_init__(self):
        for digest in (self.parent_identity, self.parent_checkpoint_sha256):
            if type(digest) is not str or not _DIGEST.fullmatch(digest):
                raise ValueError('frozen ancestors require the parent identity and checkpoint SHA-256')
        rounds = self.completed_rounds
        if (not _positive(self.parent_games) or type(rounds) is not tuple or not all(map(_positive, rounds))
                or len(set(rounds)) != len(rounds)):
            raise ValueError('frozen ancestors require distinct positive completed rounds and a positive cut')

    def check_launch(self, args):
        if args.fork_optimizer != 'carry' or args.fork_lr_schedule != 'carry':
            raise ValueError('frozen ancestors require --fork-optimizer carry and --fork-lr-schedule carry')
        if (args.fork_mode != 'specialize' or args.frozen_outsiders is not None or args.frozen_opponent
                or args.reference_run == 'none' or Path(args.reference_run).resolve() != Path(args.cooldown_child).resolve()
                or args.fork_parent_identity != self.parent_identity or args.fork_parent_games != self.parent_games
                or args.cooldown_parent_sha256 != self.parent_checkpoint_sha256):
            raise ValueError('frozen ancestors require the declared specialize parent and cut')


@dataclass(frozen=True)
class OpponentPool:
    rule: str
    frozen: tuple
    frozen_ancestors: FrozenAncestors | None = None

    def __post_init__(self):
        if type(self.rule) is not str or self.rule not in RULES:
            raise ValueError(f'unknown opponent pool rule {self.rule!r}; registered: {", ".join(RULES)}')
        frozen = tuple(self.frozen)
        object.__setattr__(self, 'frozen', frozen)
        if any(type(outsider) is not FrozenOutsider for outsider in frozen):
            raise ValueError('opponent pool: typed frozen outsiders required')
        if len(frozen) != self.spec.frozen_slots:
            raise ValueError(f'opponent pool {self.rule}: exactly {self.spec.frozen_slots} frozen outsiders required, '
                             f'got {len(frozen)}')
        pins = self.frozen_ancestors
        if pins is not None and (type(pins) is not FrozenAncestors or len(pins.completed_rounds) != len(frozen)):
            raise ValueError('one completed round required per frozen ancestor')
        for name in ('label', 'archive_sha256', 'checkpoint_sha256'):
            if len({getattr(outsider, name) for outsider in frozen}) != len(frozen):
                raise ValueError(f'opponent pool {self.rule}: frozen outsiders repeat a {name}')

    @property
    def spec(self):
        return RULES[self.rule]

    def metadata(self):
        spec = self.spec
        value = dict(rule=self.rule, recent_slots=spec.recent_slots, aged_slots=spec.aged_slots,
                     aged_rounds=list(spec.aged_rounds), quantum_rounds=spec.quantum_rounds,
                     frozen_slots=spec.frozen_slots, frozen=[asdict(outsider) for outsider in self.frozen])
        if self.frozen_ancestors is not None:
            value['frozen_ancestors'] = dict(asdict(self.frozen_ancestors),
                                             completed_rounds=list(self.frozen_ancestors.completed_rounds))
        return value

    @classmethod
    def from_metadata(cls, value):
        """The pool of a declaration. Every recorded slot number must be the registered rule's."""
        pins = None
        if type(value) is dict and 'frozen_ancestors' in value:
            raw = value['frozen_ancestors']
            _exact_keys(raw, tuple(f.name for f in fields(FrozenAncestors)), 'frozen ancestors')
            if type(raw['completed_rounds']) is not list:
                raise ValueError('frozen ancestors require a list of completed rounds')
            pins = FrozenAncestors(**dict(raw, completed_rounds=tuple(raw['completed_rounds'])))
        keys = ('rule', 'recent_slots', 'aged_slots', 'aged_rounds', 'quantum_rounds', 'frozen_slots', 'frozen')
        _exact_keys(value, keys + (('frozen_ancestors',) if pins else ()), 'opponent pool')
        if type(value['frozen']) is not list:
            raise ValueError('opponent pool: frozen outsiders must be a list')
        names = tuple(field.name for field in fields(FrozenOutsider))
        for item in value['frozen']:
            _exact_keys(item, names, 'frozen outsider')
        pool = cls(value['rule'], tuple(FrozenOutsider(**item) for item in value['frozen']), pins)
        if pool.metadata() != value:
            raise ValueError(f'opponent pool: the declared slots differ from the registered rule {pool.rule}')
        return pool

    def check_cut(self, games_per_round):
        pins = self.frozen_ancestors
        if pins is None:
            return
        for number, actor in zip(pins.completed_rounds, self.frozen, strict=True):
            games = number * games_per_round
            if games > pins.parent_games or (games == pins.parent_games) != (
                    actor.checkpoint_sha256 == pins.parent_checkpoint_sha256):
                raise ValueError('frozen ancestor exceeds or disagrees with the fork cut')

    def check_model(self, model_sha256):
        for outsider in self.frozen:
            if outsider.model_sha256 != model_sha256:
                raise ValueError(f'frozen outsider {outsider.label}: its model metadata differs from the run; one '
                                 'collector forward serves every actor')

    def check_lanes(self, lanes):
        """The lane layout needs one lane per actor pairing: self-play, plus two learner seats per slot."""
        needed = 1 + 2 * self.spec.slots
        if type(lanes) is not int or lanes < needed:
            raise ValueError(f'opponent pool {self.rule}: at least {needed} lanes per rank required, got {lanes!r}')

    def select(self, current, past, *, warmup_floor=None):
        """The 32 slots: aged (oldest first), recent, frozen. ``past`` is ordered by iteration and excludes current.

        Always exactly 32 entries, so every slot keeps its declared share of the draws from the first round: an unfilled
        aged or recent slot is None (self-play), never a larger share for the frozen outsiders."""
        spec = self.spec
        floor = 0 if warmup_floor is None else warmup_floor
        start = bisect_left(past, floor, key=_ITERATION)
        recent = max(start, len(past) - spec.recent_slots)
        completed = current.iteration + 1
        aged = []
        for age in reversed(spec.aged_rounds):
            # The checkpoint committed at the last boundary at least ``age`` rounds back (round N is iteration N - 1).
            target = (completed - age) // spec.quantum_rounds * spec.quantum_rounds - 1
            index = bisect_left(past, target, lo=start, hi=recent, key=_ITERATION)
            aged.append(past[index] if index < recent and past[index].iteration == target else None)
        newest = tuple(past[recent:])
        return (*aged, *(None,) * (spec.recent_slots - len(newest)), *newest, *self.frozen)

    def verify_archives(self, directory):
        """Every declared outsider archive must be present with its declared bytes. Returns the resolved directory."""
        root = Path(directory).resolve()
        for outsider in self.frozen:
            path = root / outsider.archive
            if not path.is_file():
                raise ValueError(f'frozen outsider {outsider.label}: archive {outsider.archive} is missing')
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            if digest.hexdigest() != outsider.archive_sha256:
                raise ValueError(f'frozen outsider {outsider.label}: archive bytes differ from the declared SHA-256')
        return root
