"""V2-a refill collector: fixed device lanes over a declared game roster.

A fixed number of lanes plays a roster of N already-constructed games. When a
lane's game ends (COMPLETE, CAPPED or REFUSED) the lane takes the next roster
game of its static actor-pairing group, as in benchmark_device_selfplay.retire.
Per-step semantics mirror v5_device_rollout.make_collector.advance with the
actor-bank path: the same encoder, actor forward, sampling keys
sample_keys(stream, frame, seed), refusal rules, Frames record and per-game
terminal fields. Each game keeps the sampling seed of its original block.

Trainable learner rows are compacted on device into a row buffer each tick,
keyed by (stream, frame, owner). Nothing per lane is transferred to the host
per chunk except a few scalars. When the roster is exhausted, lanes shrink
through fixed smaller layouts so the long-game tail does not keep every lane
busy. At the end, finalize() builds the v5 row store (targets, masks and GAE
with the original equations), vectorized over rows and trajectories.

The production collector and its backend are not modified or replaced.
"""
from dataclasses import dataclass, field, replace
from typing import NamedTuple
import math
import time

import jax
import jax.numpy as j
import numpy as np

from pokezero import v5_contract as contract
from pokezero.v5_model import V5ModelConfig
from . import transition, engine_device_trackers as trackers
from . import engine_device_observation as encoder, v5_model
from . import benchmark_device_selfplay as sampling, request_view
from . import v5_device_rollout as rollout
from . import encoder_numeric, trace_memo
from .v2_collector_options import DEFAULT_MIN_LANES
from .v5_device_rollout import RUNNING, COMPLETE, CAPPED, REFUSED, STATUS

EMPTY = 4  # lane-only status: no roster game assigned; never a game disposition
NOT_ENDED = -1  # per-game book status before the game ends
SCHEMA = 'pokezero.v2_refill_rows.v1'

# Row-store field groups, matching v5_batch_to_torch(training_batch(...), training=True).
DIRECT_FIELDS = ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask',
    'legal_action_mask', 'action_indices', 'action_probabilities', 'value_estimates',
    'opponent_semantic_action_targets', 'opponent_semantic_action_target_mask',
    'hidden_set_targets', 'hidden_set_species', 'hidden_set_target_mask')
TERMINAL_FIELDS = ('ppo_advantages', 'ppo_advantage_mask', 'ppo_value_targets', 'ppo_value_target_mask',
    'survival_targets', 'final_hp_targets', 'pokemon_end_target_mask', 'outcome_targets', 'outcome_target_mask')
CONSTANT_FIELDS = ('history_mask', 'action_probability_mask', 'training_weights', 'value_estimate_mask',
    'search_policy_targets', 'search_policy_target_mask', 'search_value_targets', 'search_value_target_mask')
KEY_FIELDS = ('streams', 'frames', 'owners', 'games', 'turns')


# --------------------------------------------------------------------------
# Roster: every declared game pre-constructed with its block's original calls.

class RosterArrays(NamedTuple):
    """Device-resident roster, read-only inside the kernels (leading axis N)."""
    state: object
    public: object
    truth: object
    streams: object       # [N] int32
    seeds: object         # [N] uint32 original block sampling seed
    learner: object       # [N,2] bool original learner seat mask
    queue: object         # [N] int32 roster indices ordered by group, then roster order
    queue_offset: object  # [G] int32
    queue_count: object   # [G] int32
    format_rows: object = None  # [N] int32 vocabulary row of each game's format id (format conditioning), else None


@dataclass(frozen=True, eq=False)
class Roster:
    device: RosterArrays
    bindings: rollout.Bindings
    actor_archives: tuple      # global actor archive order; params follow this order
    groups: tuple              # static actor pair per group, ((seat0 actor, seat1 actor), ...)
    group_of_game: np.ndarray  # [N] int32
    streams: np.ndarray        # [N] int32
    seeds: np.ndarray          # [N] int64 (uint32 values)
    actor_indices: np.ndarray  # [N,2] int32 (global archive indices)
    learner: np.ndarray        # [N,2] bool
    active: np.ndarray | None = None  # [N] bool games this roster plays (one format of a mixture); None = every game

    @property
    def games(self):return len(self.streams)

    @property
    def counts(self):
        members = self.group_of_game if self.active is None else self.group_of_game[self.active]
        return np.bincount(members, minlength=len(self.groups)).astype(np.int64)


def select_games(roster, active, *, format_rows=None):
    """``roster`` playing only its ``active`` games ([N] bool), in their unchanged roster positions.

    Every array keeps its shape, so rosters that play different subsets share compiled kernels, and a row's game index
    means the same game in each of them. ``format_rows`` ([N] int32, positive) conditions both seats' observations.
    """
    active = np.asarray(active)
    if type(roster) is not Roster or roster.active is not None or roster.device.format_rows is not None:
        raise ValueError('an unselected refill roster required')
    if active.dtype != bool or active.shape != (roster.games,) or not active.any():
        raise ValueError('one bool per roster game and at least one active game required')
    if format_rows is not None:
        format_rows = np.asarray(format_rows)
        if format_rows.shape != (roster.games,) or format_rows.dtype.kind not in 'iu' or np.any(format_rows <= 0):
            raise ValueError('one positive format row per roster game required')
        format_rows = j.asarray(format_rows, j.int32)
    # Active games first within each group; queue_count stops the queue before the others.
    queue = np.concatenate([np.concatenate((np.flatnonzero((roster.group_of_game == g) & active),
                                            np.flatnonzero((roster.group_of_game == g) & ~active)))
                            for g in range(len(roster.groups))]).astype(np.int32)
    counts = np.bincount(roster.group_of_game[active], minlength=len(roster.groups)).astype(np.int32)
    device = roster.device._replace(queue=j.asarray(queue), queue_count=j.asarray(counts), format_rows=format_rows)
    return replace(roster, device=device, active=active.copy())


FORMAT_ERROR = 1 << len(encoder.ERROR_KINDS)   # an observation whose format column was already in use


def condition_observation(observation, rows):
    """``shared_gen3_vocab.apply_format_rows`` for one side's traced observation (B x 29 x 41): the format row goes into
    the field token's unused column. A kernel cannot raise, so a column already in use sets an error bit, which refuses
    the row as every other observation error does."""
    from pokezero.shared_gen3_vocab import FORMAT_COLUMN, FORMAT_TOKEN
    ids = observation.categorical_ids
    held = ids[:, FORMAT_TOKEN, FORMAT_COLUMN]
    used = held != 0
    return observation._replace(
        categorical_ids=ids.at[:, FORMAT_TOKEN, FORMAT_COLUMN].set(j.where(used, held, rows.astype(ids.dtype))),
        error=observation.error | j.where(used, FORMAT_ERROR, 0).astype(observation.error.dtype))


PAD_PREFIX = 'unused-history-slot-'


def history_slots(count):
    """Bucket a history size to the next power of two (0, 1, 2, 4, 8, ...)."""
    if type(count) is not int or count < 0:raise ValueError('nonnegative history size required')
    return 0 if count == 0 else 1 << (count - 1).bit_length()


def canonical_groups(current_archive, past_archives, *, slots=None):
    """Archive order and actor-pair groups fixed by the snapshot history alone.

    Archive 0 is the current actor and archives 1..h the historical ones in the
    given order. Groups are self-play (0, 0) then, per historical archive k,
    (0, k) and (k, 0) for the two learner seats. Iterations with the same number
    of historical slots therefore share one lane layout and one compiled kernel
    set, whatever the planner's per-game draws were. ``slots`` (>= h) pads the
    history with placeholder archives that receive no games, so a growing
    history only changes layout at bucket boundaries (see ``history_slots``);
    callers pass the current actor's parameters for placeholder archives.
    """
    past = tuple(past_archives)
    if slots is not None:
        if type(slots) is not int or slots < len(past):raise ValueError('history slots must cover the real history')
        past = past + tuple(f'{PAD_PREFIX}{k}' for k in range(len(past), slots))
    archives = (current_archive, *past)
    if len(set(archives)) != len(archives):raise ValueError('distinct current and historical archives required')
    groups = ((0, 0),) + tuple(pair for k in range(1, len(archives)) for pair in ((0, k), (k, 0)))
    return archives, groups


def expected_counts(groups, games, historical_fraction):
    """Planner-expected games per canonical group (positive, used for lane layout only)."""
    h = (len(groups) - 1) // 2
    if h == 0:return (float(games),)
    return (games * (1 - historical_fraction),) + (games * historical_fraction / (2 * h),) * (2 * h)


def roster_from_blocks(blocks, *, archives=None, groups=None):
    """Concatenate original construction blocks into one refill roster.

    Each block is (carry, actor_bank, sampling_seed): carry is the
    rollout.initialize(...) result of v5_device_backend._construct(batch)
    (state_from_pool with batch.constructor_seed, _gender, constructor_truth,
    initialize_with_public); actor_bank is the block's original ActorBank from
    actor_bank_from_assignments; sampling_seed is batch.sampling_seed.

    ``archives``/``groups`` (see ``canonical_groups``) fix the archive order and
    group list; groups may then hold zero games. By default both follow first
    appearance in the blocks.
    """
    blocks = tuple(blocks)
    if not blocks:raise ValueError('nonempty declared roster required')
    bindings = blocks[0][1].bindings
    seen = []
    for carry, bank, seed in blocks:
        if type(bank) is not rollout.ActorBank or bank.bindings != bindings:
            raise ValueError('same original bindings and ActorBank per block required')
        if type(carry) is not rollout.Carry or tuple(map(int, np.asarray(carry.streams))) != bank.streams:
            raise ValueError('block carry must hold exactly its bank streams in order')
        if type(seed) is not int or not 0 <= seed < 2**32:raise ValueError('original uint32 block sampling seed required')
        if (np.asarray(carry.status).any() or np.asarray(carry.frames).any()
                or np.asarray(carry.switch_rejected).any() or np.asarray(carry.held_valid).any()
                or (np.asarray(carry.held_engine_action) != -1).any() or np.asarray(carry.known_disabled).any()):
            raise ValueError('fresh unplayed block carry required')
        for digest in bank.actor_archives:
            if digest not in seen:seen.append(digest)
    if archives is None:archives = seen
    elif not set(seen) <= set(archives) or len(set(archives)) != len(archives):
        raise ValueError('explicit archive order must cover every block actor once')
    archives = list(archives)
    lookup = {digest: i for i, digest in enumerate(archives)}
    pairs, learner, streams, seeds = [], [], [], []
    for carry, bank, seed in blocks:
        for row in range(len(bank.streams)):
            pairs.append(tuple(lookup[bank.actor_archives[a]] for a in bank.actor_indices[row]))
            learner.append(bank.learner_mask[row]);streams.append(bank.streams[row]);seeds.append(seed)
    if len(set(streams)) != len(streams):raise ValueError('unique declared streams across the roster required')
    if groups is None:groups = tuple(dict.fromkeys(pairs))
    else:
        groups = tuple(tuple(map(int, g)) for g in groups)
        if not set(pairs) <= set(groups) or len(set(groups)) != len(groups):
            raise ValueError('explicit groups must cover every game actor pair once')
    group_of_game = np.asarray([groups.index(p) for p in pairs], np.int32)
    queue = np.concatenate([np.flatnonzero(group_of_game == g) for g in range(len(groups))]).astype(np.int32)
    counts = np.bincount(group_of_game, minlength=len(groups)).astype(np.int32)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int32)
    cat = lambda *xs: j.concatenate(xs, axis=0)
    device = RosterArrays(
        jax.tree.map(cat, *(b[0].state for b in blocks)),
        jax.tree.map(cat, *(b[0].public for b in blocks)),
        jax.tree.map(cat, *(b[0].truth for b in blocks)),
        j.asarray(np.asarray(streams, np.int32)), j.asarray(np.asarray(seeds, np.uint32)),
        j.asarray(np.asarray(learner, bool)), j.asarray(queue), j.asarray(offsets), j.asarray(counts))
    return Roster(device, bindings, tuple(archives), groups, group_of_game, np.asarray(streams, np.int32),
        np.asarray(seeds, np.int64), np.asarray(pairs, np.int32), np.asarray(learner, bool))


# --------------------------------------------------------------------------
# Static lane layouts: groups own contiguous lane ranges at every level.

def lane_layout(counts, lanes):
    """Partition lanes over groups in proportion to their games (>=1 each)."""
    counts = [int(c) for c in counts]
    if type(lanes) is not int or lanes <= 0 or not counts or min(counts) <= 0:
        raise ValueError('positive lanes and nonempty groups required')
    if lanes < len(counts):raise ValueError('at least one lane per actor-pairing group required')
    total = sum(counts)
    if lanes >= total:
        layout = list(counts);layout[int(np.argmax(counts))] += lanes - total
        return tuple(layout)
    ideal = [lanes * c / total for c in counts]
    layout = [min(c, max(1, int(math.floor(x)))) for c, x in zip(counts, ideal)]
    while sum(layout) > lanes:
        g = max((i for i in range(len(layout)) if layout[i] > 1), key=lambda i: layout[i] - ideal[i])
        layout[g] -= 1
    while sum(layout) < lanes:
        g = max((i for i in range(len(layout)) if layout[i] < counts[i]), key=lambda i: ideal[i] - layout[i])
        layout[g] += 1
    return tuple(layout)


def shrink_levels(layout, *, factor=4, min_lanes=DEFAULT_MIN_LANES):
    """Fixed smaller layouts for the tail, each group scaled by 1/factor."""
    if type(factor) is not int or factor < 2 or type(min_lanes) is not int or min_lanes <= 0:
        raise ValueError('integer shrink factor >=2 and positive minimum lanes required')
    levels = [tuple(layout)]
    while sum(levels[-1]) > min_lanes:
        nxt = tuple(max(1, -(-n // factor)) for n in levels[-1])
        if sum(nxt) < min_lanes:
            nxt = tuple(max(1, -(-n * min_lanes // sum(levels[-1]))) for n in levels[-1])
        if nxt == levels[-1]:break
        levels.append(nxt)
    return tuple(levels)


@dataclass(frozen=True)
class Level:
    layout: tuple
    group_of_lane: np.ndarray  # [L] int32
    group_first: np.ndarray    # [L] int32 first lane of the lane's group
    first_lane: np.ndarray     # [G] int32
    lane_actor: np.ndarray     # [L,2] int32
    forward: tuple             # ((actor, flat lane*2+seat indices or None for all rows), ...)
    refill: bool = True        # False for tail layouts (queue already exhausted)

    @property
    def lanes(self):return int(sum(self.layout))


def make_level(layout, groups, *, refill=True):
    first = np.concatenate(([0], np.cumsum(layout)[:-1])).astype(np.int32)
    group_of_lane = np.repeat(np.arange(len(layout), dtype=np.int32), layout)
    lane_actor = np.asarray(groups, np.int32)[group_of_lane]
    flat = lane_actor.reshape(-1)
    actors = sorted(set(map(int, flat)))
    forward = ((actors[0], None),) if len(actors) == 1 else tuple(
        (a, np.flatnonzero(flat == a).astype(np.int32)) for a in actors)
    return Level(tuple(layout), group_of_lane, first[group_of_lane], first, lane_actor, forward, refill)


# --------------------------------------------------------------------------
# Device carry.

class Lanes(NamedTuple):
    carry: object     # rollout.Carry per lane
    game: object      # [L] int32 roster index, -1 empty
    seed: object      # [L] uint32 sampling seed of the lane's game
    learner: object   # [L,2] bool learner seats of the lane's game
    position: object  # [L,2] int32 learner rows already emitted for the game
    bad: object       # [L,2] bool requested learner seat that was not trainable
    loops: object = None  # LoopLanes with loop telemetry on (2026-12-02), else None


class Book(NamedTuple):
    cursor: object           # [G] int32 next queue position per group
    status: object           # [N] int32 NOT_ENDED or final disposition
    winner: object           # [N] int32
    terminal_frame: object   # [N] int32
    terminal_hp: object      # [N,2,6] int32
    terminal_max_hp: object  # [N,2,6] int32
    bad: object              # [N,2] bool
    rows: object             # () int32 rows in the current row segment
    ticks: object            # () int32
    live: object             # () int32 live lane-steps
    physical: object         # () int32 lane-steps executed
    requested: object        # () int32 requested seat views
    loops: object = None     # LoopBook with loop telemetry on (2026-12-02), else None
    calc_calls: object = None     # () int32 v5 calculator calls (ticks x calls per tick)
    # () int32 A3 capped calls that needed more than one chunk (past their cap; the R2 chunk loop, v5_calc._chunks). Calls
    # nested inside a chunk count once per chunk that runs them. Before R2 this counted fallbacks to the full enumeration,
    # so the trend is not comparable across that change.
    calc_overflow: object = None
    skip_stats: object = None     # dict of () counters with skip diagnostics on (tail skip gate), else None
    refused_boundaries: object = None  # () int32 live boundaries the request law refused (only suspended seats forced)


class Rows(NamedTuple):
    categorical_ids: object
    numeric_features: object
    token_type_ids: object
    attention_mask: object
    legal_action_mask: object
    action_indices: object
    action_probabilities: object
    value_estimates: object
    opponent_semantic_action_targets: object
    opponent_semantic_action_target_mask: object
    hidden_set_targets: object
    hidden_set_species: object
    hidden_set_target_mask: object
    physical: object
    games: object
    owners: object
    streams: object
    frames: object
    positions: object
    turns: object


def row_shapes(model_config):
    """Per-row shape/dtype of the compacted buffer."""
    del model_config
    return Rows((1, 29, 41, j.int32), (1, 29, 132, j.float32), (1, 29, j.int32), (1, 29, j.bool_),
        (9, j.bool_), (j.int32,), (j.float32,), (j.float32,), (j.int32,), (j.bool_,),
        (6, 64, j.float32), (6, j.int32), (6, j.bool_), (12, j.int32),
        (j.int32,), (j.int32,), (j.int32,), (j.int32,), (j.int32,), (j.int32,))


def allocate_rows(capacity, model_config=None):
    return Rows(*(j.zeros((capacity,) + tuple(spec[:-1]), spec[-1]) for spec in row_shapes(model_config)))


ROW_BYTES = sum(int(np.prod(spec[:-1])) * np.dtype(spec[-1]).itemsize for spec in row_shapes(None))


# --------------------------------------------------------------------------
# Optional next-run feature (2026-12-02, recipe item 2): loop telemetry.
# A trace-time option: with it off every kernel, row and report field is the original one.


def selfplay_games(roster):
    """Bool per roster game: its static actor pair is (0, 0), the current actor against itself."""
    pairs = np.asarray(roster.groups, np.int32)[roster.group_of_game]
    return (pairs[:, 0] == 0) & (pairs[:, 1] == 0)


class LoopLanes(NamedTuple):
    """Per lane and seat loop telemetry of the lane's current game."""
    run: object        # [L,2] int32 current voluntary-switch run
    longest: object    # [L,2] int32 longest voluntary-switch run
    struggle: object   # [L,2] bool the seat used Struggle at least once
    switches: object   # [L,2] int32 voluntary switches
    voluntary: object  # [L,2] int32 voluntary decisions
    longest_value: object  # [L,2] float32 the mover's own value at the first switch of its longest run
    start_value: object    # [L,2] float32 the mover's own value at the first switch of its current run
    pending_value: object  # [L,2] float32 the held seat's original value from the refusal tick


class LoopBook(NamedTuple):
    """Per roster game and seat, written when the game ends."""
    longest: object
    struggle: object
    switches: object
    voluntary: object
    longest_value: object


def _empty_loop_lanes(size):
    return LoopLanes(j.zeros((size, 2), j.int32), j.zeros((size, 2), j.int32), j.zeros((size, 2), bool),
                     j.zeros((size, 2), j.int32), j.zeros((size, 2), j.int32), j.zeros((size, 2), j.float32),
                     j.zeros((size, 2), j.float32), j.zeros((size, 2), j.float32))


def sample_keys(streams, frames, seeds):
    """sample_keys(streams, frames, sampling_seed) with one seed per lane."""
    def one(seed, root, request):
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), root), request)
        return jax.vmap(lambda side: jax.random.fold_in(key, side))(j.arange(2))
    return jax.vmap(one)(seeds, streams, frames)


def _select(mask, new, old):
    return sampling.select_rows(mask, new, old)


def _segment_sum(values, segments, count):
    return jax.ops.segment_sum(values, j.asarray(segments), num_segments=count)


SKIP_STATS = ('skipped_forwards', 'skipped_live_rows', 'skipped_requested_rows', 'compared_rows', 'greedy_total',
              'greedy_agree', 'forwards', 'max_ulp')


@dataclass(frozen=True)
class TailCalcGate:
    """One looped calculator width on the final tail, preserving the earlier levels' gate."""
    rows: int
    earlier: int | None = None

    def __post_init__(self):
        if type(self.rows) is not int or self.rows <= 0:
            raise ValueError('positive tail calculator row budget required')
        if self.earlier is not None and (type(self.earlier) is not int or self.earlier < 1):
            raise ValueError('positive live-lane calculator divisor required')


def calc_rows_cap(rows, gate):
    """Rows per calculator call of a level with ``rows`` tick rows under live-lane gate ``gate`` (None: ungated)."""
    if gate is None:
        return None
    if isinstance(gate, TailCalcGate):
        return min(rows, gate.rows)
    if type(gate) is not int or gate < 1:
        raise ValueError('live-lane calculator gate: a positive integer divisor of the tick rows, or None')
    return None if gate == 1 else -(-rows // gate)


def calc_full_above(rows, gate):
    """The live-row count above which the gated tick makes one full call instead of ``gate`` calls of rows / gate
    (a ladder of two static budgets per level: the full tick, or up to gate - 1 calls of rows / gate)."""
    if isinstance(gate, TailCalcGate):
        return None  # trace only the small loop body, no second full-width calculator
    cap = calc_rows_cap(rows, gate)
    return None if cap is None else cap * (gate - 1)


def _counted_calc(params, inputs, config):
    """(features, A3 overflow count of the call) or (None, 0) without the layer."""
    from pokezero import damage_calc as dc
    ops = dc.JaxOps()
    ops.a3_overflow = j.zeros((), j.int32)
    features = v5_model.calc_features(params, inputs, config, ops=ops)
    return features, ops.a3_overflow


def gated_calc_features(params, inputs, config, wanted, cap, *, counters=False, full_above=None):
    """v5_model.calc_features of a tick's rows, computed only for the ``wanted`` rows ([rows] bool) in
    ceil(wanted / cap) calls of ``cap`` rows (one calculator program in a loop); the other rows are zero. With
    ``full_above``, more wanted rows than that make one call on every row instead (unwanted rows then zeroed). The
    calculator is row-local (A3's pooled budgets fall back to the full enumeration past their cap), so every wanted row
    is bitwise its ungated value. ``cap`` None: every row, one call. ``counters``: also return (calls, A3 overflows)."""
    n = inputs['categorical_ids'].shape[0]
    if cap is None:
        features, overflow = _counted_calc(params, inputs, config)
        return (features, (j.ones((), j.int32), overflow)) if counters else features
    slots = -(-n // cap) * cap
    order = j.nonzero(wanted, size=slots, fill_value=n)[0].astype(j.int32)     # wanted rows first, then n (dropped)
    calls = (j.sum(wanted.astype(j.int32)) + cap - 1) // cap

    def rows_of(at):
        return jax.tree.map(lambda x: x[j.minimum(at, n - 1)], inputs)
    shapes = jax.eval_shape(lambda x: v5_model.calc_features(params, x, config), rows_of(order[:cap]))
    if shapes is None:
        return (None, (j.zeros((), j.int32), j.zeros((), j.int32))) if counters else None

    def body(i, carry):
        out, overflow = carry
        at = jax.lax.dynamic_slice(order, (i * cap,), (cap,))
        features, more = _counted_calc(params, rows_of(at), config)
        return jax.tree.map(lambda o, v: o.at[at].set(v, mode='drop'), out, features), overflow + more
    def looped():
        init = jax.tree.map(lambda s: j.zeros((n,) + tuple(s.shape[1:]), s.dtype), shapes)
        features, overflow = jax.lax.fori_loop(0, calls, body, (init, j.zeros((), j.int32)))
        return features, (calls.astype(j.int32), overflow)

    def whole():
        features, overflow = _counted_calc(params, inputs, config)
        keep = lambda v: j.where(wanted.reshape((n,) + (1,) * (v.ndim - 1)), v, j.zeros((), v.dtype))
        return jax.tree.map(keep, features), (j.ones((), j.int32), overflow)

    if full_above is None:
        features, count = looped()
    else:
        features, count = jax.lax.cond(j.sum(wanted.astype(j.int32)) > full_above, whole, looped)
    return (features, count) if counters else features


def calc_tables(params):
    """{layer: tables} of the calculator layers an actor's forward computes features with ('v5_calc': the v5 layer's tables,
    'damage_calc': the v1 layer's); {} without a layer. The features are a function of the rows and these tables only."""
    from pokezero import damage_calc_model as calc_model, v5_calc_model as v5_layer
    out = {}
    _, layer, tables = v5_layer.split_archive(params)
    if layer is not None:
        out['v5_calc'] = tables
    _, calc = calc_model.split_params(params)
    if calc is not None:
        out['damage_calc'] = calc_model.tables_of(calc)
    return out


@jax.jit
def _bits_equal(a, b):
    """Every array of dict `a` bitwise equal to `b`'s (floats compared as their bits, so -0.0 != 0.0 and a NaN equals itself)."""
    def bits(x):
        if j.issubdtype(x.dtype, j.floating):
            return jax.lax.bitcast_convert_type(x, {2: j.uint16, 4: j.uint32, 8: j.uint64}[x.dtype.itemsize])
        return x
    return j.all(j.stack([j.array_equal(bits(a[k]), bits(b[k])) for k in sorted(a)]))


def tables_identical(a, b):
    """Two calculator table dicts are bitwise identical: the same names, shapes, dtypes and bits (the same array objects
    short-circuit; the rest compared on the device)."""
    if set(a) != set(b):
        return False
    pending = []
    for k in a:
        x, y = a[k], b[k]
        if x is y:
            continue
        if tuple(np.shape(x)) != tuple(np.shape(y)) or np.dtype(x.dtype) != np.dtype(y.dtype):
            return False
        pending.append(k)
    return not pending or bool(_bits_equal({k: a[k] for k in pending}, {k: b[k] for k in pending}))


def shared_calc(params, actors):
    """Codex finding #5: one calculator feature set may serve every actor in ``actors`` only when each computes its features with
    the same layers from bitwise-identical tables (or none carries a layer). True then; False when any two differ (a layer present
    in one and not another, another layer, or other tables: e.g. another K1 payload or law), so each computes its own."""
    actors = list(dict.fromkeys(int(a) for a in actors))
    first = calc_tables(params[actors[0]])
    for actor in actors[1:]:
        other = calc_tables(params[actor])
        if set(other) != set(first) or any(not tables_identical(first[k], other[k]) for k in first):
            return False
    return True


# --------------------------------------------------------------------------
# One tick: original advance semantics, then book, row compaction, refill.

def _make_tick(model_config, bindings, level, *, use_request_view, move_retry,
        max_requests, emit_frames, telemetry=False, calc_gate=None, skip_dead_actors=False, skip_diagnostics=False, calc_shared=True):
    move_classes = len(bindings.label_vocabulary.moves)
    lane_actor = level.lane_actor
    G = len(level.layout)

    def advance(lanes, params, tables, format_rows=None):
        engine_tables, observation_tables, labels = tables[:3]
        # Mirrors v5_device_rollout.make_collector.advance (actor-bank path):
        # per-lane seed replaces the batch sampling seed and per-lane static
        # actor/learner assignments replace the per-row bank declaration.
        from . import state as state_module
        c = lanes.carry
        state = c.state;b = len(c.streams);r = j.arange(b)[:, None];sides = j.arange(2)[None, :]
        live = c.status == RUNNING;state = state._replace(done=state.done | ~live)
        raw_requested = sampling.request_seats(state) & live[:, None]
        request_refused = sampling.refused_boundaries(state) & live
        active_requested = raw_requested & ~c.held_valid
        physical = rollout._physical(c.public)
        exec_masks = transition.action_mask(state, engine_tables)
        masks = request_view.shown_mask(state, engine_tables, c.switch_rejected, c.known_disabled) if use_request_view else exec_masks
        disclosed = lambda s: dict(known_disabled=c.known_disabled[:, s]) if move_retry else {}
        observations = [encoder.encode(state, trackers.readout(c.public, j.full(b, s, j.int32)), observation_tables,
            observer_sides=j.full(b, s, j.int32), legal_action_mask=masks[:, s], **disclosed(s)) for s in range(2)]
        if format_rows is not None:   # before both uses below: the actor's inputs and the recorded rows
            lane_rows = format_rows[j.maximum(lanes.game, 0)]
            observations = [condition_observation(o, lane_rows) for o in observations]
        def output_finite(o):
            return o.valid & j.isfinite(o.value) & (j.abs(o.value) <= 1) & j.all(j.isfinite(o.policy_logits), axis=-1)\
                & (j.all(j.isfinite(o.value_logits), axis=-1) if o.value_logits is not None else True)
        inputs = jax.tree.map(lambda *xs: j.stack(xs, axis=1).reshape((2*b,) + xs[0].shape[1:]),
            *(encoder.actor_inputs(o) for o in observations))
        raw_logits = j.zeros((2*b, 9), j.float32);values = j.zeros(2*b, j.float32);finite = j.zeros(2*b, bool)
        skip_acc = dict(skipped_forwards=0, skipped_live_rows=0, skipped_requested_rows=0, compared_rows=0,
                        greedy_total=0, greedy_agree=0, forwards=0, max_ulp=j.zeros((), j.float32))
        # Damage-calculator layer (absent = None): its features depend only on the rows and the actor's tables. When every
        # actor of the level computes them from identical tables (calc_shared, RefillCollector's check: Codex finding #5),
        # they are computed once per tick for every lane rather than once per actor group (one copy of the calculator per
        # program); otherwise each actor group computes its own from its own tables on its own rows.
        # Live-lane gate: only live lanes' rows (a dead lane requests nothing and writes no row), in calls of a static
        # number of rows per level, or one full call when more than gate - 1 calls would be needed.
        wanted = j.repeat(live, 2)
        if calc_shared or level.forward[0][1] is None:
            features, (calc_calls, calc_overflow) = gated_calc_features(
                params[level.forward[0][0]], inputs, model_config, wanted, calc_rows_cap(2 * b, calc_gate),
                counters=True, full_above=calc_full_above(2 * b, calc_gate))
        else:
            features, calc_calls, calc_overflow = None, j.zeros((), j.int32), j.zeros((), j.int32)
        calc = {} if features is None else dict(calc_features=features)

        def own_calc(actor, at, rows):
            """An actor group's own features ({} without a layer) and its (calls, overflows): not calc_shared."""
            n = int(at.shape[0])
            own, counts = gated_calc_features(params[actor], rows, model_config, wanted[at], calc_rows_cap(n, calc_gate),
                                              counters=True, full_above=calc_full_above(n, calc_gate))
            return ({} if own is None else dict(calc_features=own)), counts
        for actor, indices in level.forward:
            if indices is None:
                out = v5_model.forward(params[actor], inputs, model_config, compute_dtype='bfloat16', **calc)
                raw_logits = raw_logits.at[:].set(out.policy_logits);values = values.at[:].set(out.value)
                finite = finite.at[:].set(output_finite(out))
            else:
                at = j.asarray(indices, j.int32)
                sliced = {} if features is None else dict(calc_features=jax.tree.map(lambda x: x[at], features))

                def group(actor=actor, at=at, sliced=sliced):
                    rows = jax.tree.map(lambda x: x[at], inputs)
                    if calc_shared:
                        mine, counts = sliced, (j.zeros((), j.int32), j.zeros((), j.int32))
                    else:
                        mine, counts = own_calc(actor, at, rows)
                    return v5_model.forward(params[actor], rows, model_config, compute_dtype='bfloat16', **mine), counts
                if skip_dead_actors:
                    # Tail layouts: an actor whose rows are all on finished lanes is not run (its rows request nothing
                    # and write no row); its outputs stay at their zero initial values, as for any dead row.
                    shapes = jax.eval_shape(group)
                    zero = lambda: jax.tree.map(lambda s_: j.zeros(s_.shape, s_.dtype), shapes)
                    rows_live = j.repeat(live, 2)[at]
                    run_ = j.any(rows_live)
                    out, counts = jax.lax.cond(run_, group, zero)
                    if skip_diagnostics:
                        # the gate's counters: rows a skipped actor would have served, and the running actors'
                        # outputs inside the conditional against the same forward inline, on identical inputs
                        direct, _ = group()
                        rows_req = active_requested.reshape(-1)[at]
                        legal_rows = j.stack([o.legal_action_mask for o in observations], axis=1).reshape(2 * b, 9)[at]
                        greedy = lambda lg: j.argmax(j.where(legal_rows, lg, -j.inf), axis=-1)
                        same = greedy(out.policy_logits) == greedy(direct.policy_logits)
                        compare = rows_live & run_
                        def ulps(x, y):
                            big = j.maximum(j.abs(x), j.abs(y))
                            _, e = j.frexp(big)
                            unit = j.ldexp(j.ones_like(big), e - 8)          # bf16 spacing at that magnitude
                            return j.where(big > 0, j.abs(x - y) / unit, 0.)
                        worst = j.maximum(j.max(j.where(compare[:, None], ulps(out.policy_logits, direct.policy_logits), 0.)),
                                          j.max(j.where(compare, ulps(out.value, direct.value), 0.)))
                        add = dict(skipped_forwards=(~run_).astype(j.int32),
                                   skipped_live_rows=j.where(run_, 0, j.sum(rows_live, dtype=j.int32)),
                                   skipped_requested_rows=j.where(run_, 0, j.sum(rows_req, dtype=j.int32)),
                                   compared_rows=j.sum(compare, dtype=j.int32),
                                   greedy_total=j.sum(rows_req & run_, dtype=j.int32),
                                   greedy_agree=j.sum(rows_req & run_ & same, dtype=j.int32),
                                   forwards=j.ones((), j.int32))
                        skip_acc = {k: skip_acc[k] + v for k, v in add.items()} | dict(
                            max_ulp=j.maximum(skip_acc['max_ulp'], worst.astype(j.float32)))
                else:
                    out, counts = group()
                calc_calls, calc_overflow = calc_calls + counts[0], calc_overflow + counts[1]
                raw_logits = raw_logits.at[at].set(out.policy_logits);values = values.at[at].set(out.value)
                finite = finite.at[at].set(output_finite(out))
        extra = dict(calc_calls=calc_calls, calc_overflow=calc_overflow)
        extra_skip = extra
        if skip_diagnostics:
            extra_skip['skip'] = {k: j.asarray(v, j.float32 if k == 'max_ulp' else j.int32) for k, v in skip_acc.items()}
        raw_logits = raw_logits.reshape(b, 2, 9);values = values.reshape(b, 2);finite = finite.reshape(b, 2)
        legal = j.stack([o.legal_action_mask for o in observations], axis=1)
        safe_logits = j.where(legal, j.nan_to_num(raw_logits, nan=0., posinf=0., neginf=0.), -j.inf)
        safe_logits = j.where(j.any(legal, axis=-1)[..., None], safe_logits, 0.)
        keys = sample_keys(c.streams, c.frames, lanes.seed)
        actions = jax.vmap(lambda key, logits: jax.random.categorical(key, logits))(
            keys.reshape(-1, 2), safe_logits.reshape(-1, 9)).reshape(b, 2).astype(j.int32)
        probabilities = j.take_along_axis(jax.nn.softmax(safe_logits, axis=-1), actions[..., None], axis=-1)[..., 0]
        engine_actions = j.stack([encoder.map_actions(observations[s], state, j.full(b, s, j.int32), actions[:, s]) for s in range(2)], axis=1)
        errors = j.stack([o.error for o in observations], axis=1)
        dispatch = j.where(c.held_valid, c.held_engine_action, engine_actions)
        in_range = (dispatch >= 0) & (dispatch <= 8)
        clipped = j.clip(dispatch, 0, 8)[..., None]
        exec_ok = in_range & j.take_along_axis(exec_masks, clipped, axis=-1)[..., 0]
        shown_ok = in_range & j.take_along_axis(masks, clipped, axis=-1)[..., 0]
        input_valid = finite & (errors == 0) & j.any(legal, axis=-1) & j.isfinite(probabilities) & (probabilities > 0)
        input_refused = live & j.any(active_requested & ~input_valid, axis=1)
        forced = state_module.forced_seats(state)
        if use_request_view:
            # A shown choice the simulator refuses is re-requested, any number of times in one turn (each refusal discloses
            # one more fact). The other seat's committed choice stays held; any other invalid action still ends REFUSED.
            refusable = active_requested & ~forced & shown_ok & ~exec_ok
            switch_candidate = refusable & ~c.switch_rejected & (dispatch >= 4)
            move_candidate, new_disabled = request_view.imprison_rejection(state, engine_tables, refusable, dispatch)
            candidate = switch_candidate | move_candidate
            other_fail = j.any(raw_requested & ~exec_ok & ~candidate, axis=1)
            row_rejected = live & j.any(candidate, axis=1) & ~input_refused & ~request_refused & ~other_fail
        else:
            candidate = switch_candidate = j.zeros((b, 2), bool)
            new_disabled = j.zeros((b, 2, 4), bool)
            row_rejected = j.zeros(b, bool)
        step_state = state._replace(done=state.done | input_refused | row_rejected)
        out = transition.step_with_public(step_state, dispatch, engine_tables, c.public, belief_tables=observation_tables.belief)
        after = sampling.select_rows(row_rejected, state, out.step.state)
        next_public = sampling.select_rows(row_rejected, c.public, out.trackers)
        refused = input_refused | (live & ~row_rejected & out.step.invalid_actions)
        completed = live & ~refused & after.done
        frame = c.frames + live.astype(j.int32)
        capped = live & ~refused & ~completed & (frame >= max_requests)
        ended = completed | capped | refused
        status = j.where(refused, REFUSED, j.where(completed, COMPLETE, j.where(capped, CAPPED, c.status)))
        keep = row_rejected & ~ended
        # Disclosed facts accumulate over one turn's retries and clear when the step advances.
        next_rejected = keep[:, None] & (c.switch_rejected | switch_candidate)
        next_disabled = keep[:, None, None] & (c.known_disabled | new_disabled)
        next_held_valid = keep[:, None] & raw_requested & ~candidate
        next_held_action = j.where(next_held_valid, dispatch, -1)
        carry = c._replace(state=after, public=next_public, frames=frame, status=status,
            winner=j.where(completed, after.winner, c.winner), terminal_frame=j.where(ended, frame, c.terminal_frame),
            terminal_hp=j.where(completed[:, None, None], after.hp, c.terminal_hp),
            terminal_max_hp=j.where(completed[:, None, None], after.max_hp, c.terminal_max_hp),
            switch_rejected=next_rejected, held_valid=next_held_valid, held_engine_action=next_held_action,
            known_disabled=next_disabled)
        slot = j.clip(dispatch, 0, 3);move = state.moves[r, sides, state.active, slot]
        from .request_law import dispatches_struggle
        from .state import usable_moves, bench_indices, get_locked_move
        locked = get_locked_move(state)
        # The step's own rule: no usable slot, or (Gen 3 W10) none left by Taunt, Torment or a foe's Imprison. A held lock wins.
        struggles = ~locked.held & dispatches_struggle(state, getattr(engine_tables, 'restrictions', None), usable=usable_moves(state))
        move = j.where(locked.held, locked.move, j.where(struggles, engine_tables.struggle, move))
        move_label = labels.move[j.clip(move, 0, len(labels.move)-1)]
        targets = j.take_along_axis(bench_indices(state.active), j.clip(dispatch-4, 0, 4)[..., None], axis=-1)[..., 0]
        species_label = labels.species[j.clip(state.species[r, sides, targets], 0, len(labels.species)-1)]
        semantic = j.where(dispatch < 4, move_label, j.where(species_label >= 0, move_classes+species_label, -1))
        opponent_targets = j.where(row_rejected[:, None], -1, semantic[:, ::-1])
        opponent_mask = active_requested & raw_requested[:, ::-1] & (opponent_targets >= 0) & ~refused[:, None] & ~row_rejected[:, None]
        foe = 1 - sides;positions = j.clip(physical[:, :, 6:], 0, 5)
        hidden = c.truth.probabilities[r[:, :, None], foe[:, :, None], positions]
        hs = c.truth.species[r[:, :, None], foe[:, :, None], positions]
        hm = c.truth.known[r[:, :, None], foe[:, :, None], positions] & (physical[:, :, 6:] >= 0) & active_requested[:, :, None] & ~refused[:, None, None]
        valid = active_requested & input_valid & ~refused[:, None]
        trainable = valid & lanes.learner
        advanced = live & ~refused & ~row_rejected
        choice_rejected = candidate & row_rejected[:, None]
        stack = lambda name: j.stack([getattr(o, name) for o in observations], axis=1)
        record = rollout.Frames(stack('numeric_features'), stack('categorical_ids'), stack('token_type_ids'), stack('attention_mask'),
            legal, c.streams, c.frames, state.turn, active_requested, trainable, valid, errors, actions, dispatch, probabilities, values, finite, advanced, physical,
            opponent_targets, opponent_mask, hidden, hs, hm, j.asarray(lane_actor, j.int32), lanes.learner, None, request_refused, choice_rejected)
        if telemetry:
            # Voluntary decision: execution-based on advancing ticks, using the executed dispatch and the
            # held seat's original decision value when a held switch starts a voluntary-switch run (saved once, on the
            # tick the seat is first held: a repeated refusal of the other seat must not overwrite it).
            acting = raw_requested & ~refused[:, None] & advanced[:, None]
            voluntary = acting & j.any(legal[..., :4], axis=-1) & (j.sum(legal, axis=-1) >= 2)
            extra['voluntary'] = voluntary
            extra['switched'] = voluntary & (dispatch >= 4)
            extra['struggled'] = acting & (dispatch < 4) & struggles
            extra['value'] = values
            extra['hold_save'] = next_held_valid & ~c.held_valid
            extra['use_pending'] = c.held_valid
            extra['clear_pending'] = ~keep[:, None]
        return carry, record, ended, extra

    def compact(rows, count, record, lanes, extra):
        # Trainable learner rows only, in (lane, owner) order, written as one
        # contiguous slab at the running count. Host guarantees slack >= 2L.
        b = len(lanes.game);flat = record.trainable.reshape(-1)
        idx = j.nonzero(flat, size=2*b, fill_value=0)[0]
        def take(x):return x.reshape((2*b,) + x.shape[2:])[idx]
        two = lambda x: j.broadcast_to(x[:, None], (b, 2))
        owner = j.broadcast_to(j.arange(2, dtype=j.int32)[None, :], (b, 2))
        slab = Rows(take(record.categorical_ids)[:, None], take(record.numeric_features)[:, None],
            take(record.token_type_ids)[:, None], take(record.attention_mask)[:, None], take(record.legal_action_mask),
            take(record.actions), take(record.probabilities), take(record.values),
            take(record.semantic_targets), take(record.semantic_mask), take(record.hidden_targets),
            take(record.hidden_species), take(record.hidden_mask), take(record.physical),
            take(two(lanes.game)), take(owner), take(two(record.streams)), take(two(record.frames)),
            take(lanes.position), take(two(record.turns)))
        rows = Rows(*(jax.lax.dynamic_update_slice(buffer, update.astype(buffer.dtype), (count,) + (0,)*(buffer.ndim-1))
            for buffer, update in zip(rows, slab)))
        return rows, count + j.sum(flat, dtype=j.int32)

    def tick(lanes, book, rows, roster, params, tables):
        carry, record, ended, extra = advance(lanes, params, tables, roster.format_rows)
        live = lanes.carry.status == RUNNING
        n = book.status.shape[0]
        bad = lanes.bad | (record.requested & lanes.learner & ~record.trainable)
        # Per-game terminal records at the game's end, keyed by roster index.
        index = j.where(ended, lanes.game, n)
        book = book._replace(
            status=book.status.at[index].set(carry.status, mode='drop'),
            winner=book.winner.at[index].set(carry.winner, mode='drop'),
            terminal_frame=book.terminal_frame.at[index].set(carry.terminal_frame, mode='drop'),
            terminal_hp=book.terminal_hp.at[index].set(carry.terminal_hp, mode='drop'),
            terminal_max_hp=book.terminal_max_hp.at[index].set(carry.terminal_max_hp, mode='drop'),
            bad=book.bad.at[index].set(bad, mode='drop'),
            ticks=book.ticks + 1, live=book.live + j.sum(live, dtype=j.int32),
            physical=book.physical + len(lanes.game), requested=book.requested + j.sum(record.requested, dtype=j.int32),
            calc_calls=book.calc_calls + extra['calc_calls'], calc_overflow=book.calc_overflow + extra['calc_overflow'],
            refused_boundaries=book.refused_boundaries + j.sum(record.request_refused, dtype=j.int32))
        if book.skip_stats is not None and 'skip' in extra:
            book = book._replace(skip_stats={k: (j.maximum(v, extra['skip'][k]) if k == 'max_ulp' else v + extra['skip'][k])
                                             for k, v in book.skip_stats.items()})
        if telemetry:
            old = lanes.loops
            run = j.where(extra['voluntary'], j.where(extra['switched'], old.run + 1, 0), old.run)
            decision_value = j.where(extra['use_pending'], old.pending_value, extra['value'].astype(j.float32))
            start = j.where(extra['switched'] & (old.run == 0), decision_value, old.start_value)
            longer = run > old.longest
            pending_value = j.where(extra['hold_save'], extra['value'].astype(j.float32),
                j.where(extra['clear_pending'], j.zeros_like(old.pending_value), old.pending_value))
            loops = LoopLanes(run, j.maximum(old.longest, run), old.struggle | extra['struggled'],
                old.switches + extra['switched'].astype(j.int32), old.voluntary + extra['voluntary'].astype(j.int32),
                j.where(longer, start, old.longest_value), start, pending_value)
            book = book._replace(loops=LoopBook(*(getattr(book.loops, name).at[index].set(getattr(loops, name), mode='drop')
                for name in LoopBook._fields)))
            lanes = lanes._replace(loops=loops)
        rows, count = compact(rows, book.rows, record, lanes, extra)
        book = book._replace(rows=count)
        lanes = lanes._replace(carry=carry, position=lanes.position + record.trainable.astype(j.int32), bad=bad)
        if level.refill:lanes, book = refill(lanes, book, roster, ended | (lanes.game < 0))
        else:
            # Tail layouts exist only after every queue is exhausted: retire only.
            game = j.where(ended, -1, lanes.game);carry = lanes.carry;retired = (game < 0)[:, None]
            loops = None if lanes.loops is None else LoopLanes(*(j.where(retired, j.zeros_like(x), x) for x in lanes.loops))
            lanes = lanes._replace(game=game, loops=loops, carry=carry._replace(status=j.where(game < 0, EMPTY, carry.status),
                state=carry.state._replace(done=carry.state.done | (game < 0)),
                switch_rejected=j.where(retired, False, carry.switch_rejected),
                held_valid=j.where(retired, False, carry.held_valid),
                held_engine_action=j.where(retired, -1, carry.held_engine_action),
                known_disabled=j.where(retired[..., None], False, carry.known_disabled)))
        return lanes, book, rows, (record if emit_frames else None)

    def refill(lanes, book, roster, available):
        # retire(): every ended lane takes its group's next declared game.
        L = len(lanes.game);N = roster.streams.shape[0]
        cs = j.cumsum(available.astype(j.int32))
        first = j.asarray(level.group_first)
        before = j.where(first > 0, cs[j.maximum(first - 1, 0)], 0)
        group = j.asarray(level.group_of_lane)
        position = book.cursor[group] + cs - before - 1
        fill = available & (position < roster.queue_count[group])
        index = roster.queue[j.clip(roster.queue_offset[group] + position, 0, N - 1)]
        take = lambda tree: jax.tree.map(lambda x: x[index], tree)
        fresh_state = take(roster.state)
        z = j.zeros(L, j.int32)
        fresh = rollout.Carry(fresh_state, take(roster.public), roster.streams[index], z, z, j.full(L, -1, j.int32), z,
            j.zeros_like(fresh_state.hp), j.zeros_like(fresh_state.max_hp), take(roster.truth),
            j.zeros((L, 2), bool), j.zeros((L, 2), bool), j.full((L, 2), -1, j.int32), j.zeros((L, 2, 4), bool))
        carry = _select(fill, fresh, lanes.carry)
        game = j.where(fill, index, j.where(available, -1, lanes.game))
        retired = (game < 0)[:, None]
        carry = carry._replace(status=j.where(game < 0, EMPTY, carry.status),
            state=carry.state._replace(done=carry.state.done | (game < 0)),
            switch_rejected=j.where(retired, False, carry.switch_rejected),
            held_valid=j.where(retired, False, carry.held_valid),
            held_engine_action=j.where(retired, -1, carry.held_engine_action),
            known_disabled=j.where(retired[..., None], False, carry.known_disabled))
        loops = None if lanes.loops is None else LoopLanes(*(j.where((fill | (game < 0))[:, None], j.zeros_like(x), x) for x in lanes.loops))
        lanes = Lanes(carry, game, j.where(fill, roster.seeds[index], lanes.seed),
            j.where(fill[:, None], roster.learner[index], lanes.learner),
            j.where(fill[:, None], 0, lanes.position), j.where(fill[:, None], False, lanes.bad), loops)
        book = book._replace(cursor=book.cursor + _segment_sum(fill.astype(j.int32), level.group_of_lane, G))
        return lanes, book

    return tick, refill


# --------------------------------------------------------------------------
# Collector: compiled chunk per level, host loop, finalization.

@dataclass
class RunResult:
    roster: Roster
    book: Book
    segments: list            # [(Rows, count)]
    stats: dict
    frames: list = field(default_factory=list)  # emit_frames only: [(Frames, level)] per chunk


DEFAULT_ROWS_PER_GAME = 128


class FormatTables(NamedTuple):
    engine: object
    observation: object
    labels: object
    calculator: object = None


class _BoundKernel:
    """Preserve the five-argument API through lowering and AOT compilation."""

    def __init__(self, target, tables, numeric):
        self._target, self._tables, self._numeric = target, tables, numeric

    def __getattr__(self, name):
        return getattr(self._target, name)

    def __call__(self, lanes, book, rows, roster, params):
        return self._target(lanes, book, rows, roster, params, self._tables, self._numeric)

    def eval_shape(self, lanes, book, rows, roster, params):
        return self._target.eval_shape(lanes, book, rows, roster, params, self._tables, self._numeric)

    def trace(self, lanes, book, rows, roster, params):
        traced = self._target.trace(lanes, book, rows, roster, params, self._tables, self._numeric)
        return _BoundTrace(traced, self._tables, self._numeric)

    def lower(self, lanes, book, rows, roster, params):
        lowered = self._target.lower(lanes, book, rows, roster, params, self._tables, self._numeric)
        return _BoundKernel(lowered, self._tables, self._numeric)

    def compile(self, *args, **kwargs):
        return _BoundKernel(self._target.compile(*args, **kwargs), self._tables, self._numeric)


class _BoundTrace(_BoundKernel):
    def lower(self, *args, **kwargs):
        return _BoundKernel(self._target.lower(*args, **kwargs), self._tables, self._numeric)


class RefillCollector:
    """Prepared once per roster layout; compiled kernels are reused per level."""

    def __init__(self, engine_tables, observation_tables, model_config, labels, roster, *, lanes,
            max_requests=4096, chunk_steps=8, shrink_factor=4, min_lanes=DEFAULT_MIN_LANES, rows_per_game=DEFAULT_ROWS_PER_GAME,
            emit_frames=False, donate=True, layout_counts=None, telemetry=False, calc_gate=None,
            skip_dead_actors=False, skip_diagnostics=False):
        from .mechanics_guard import refuse_regression_fixture_world, require_admitted_tables
        refuse_regression_fixture_world(engine_tables, observation_tables, model_config, labels, roster,
            context='v2_collector.RefillCollector')
        if skip_diagnostics and not skip_dead_actors:
            raise ValueError('skip diagnostics need skip_dead_actors')
        self.skip_diagnostics = bool(skip_diagnostics)
        bindings = roster.bindings
        if type(skip_dead_actors) is not bool:
            raise ValueError('boolean skip_dead_actors option required')
        self.skip_dead_actors = skip_dead_actors
        calc_rows_cap(1, calc_gate)          # validates the gate
        self.calc_gate = calc_gate
        if type(telemetry) is not bool:
            raise ValueError('boolean loop telemetry option required')
        self.telemetry = telemetry
        if type(model_config) is not V5ModelConfig or type(bindings) is not rollout.Bindings:
            raise ValueError('explicit model/config bindings required')
        if model_config.arm == 'D':raise ValueError('V2-a refill collector covers A/B; D teacher roots are not retained')
        if model_config.category_vocabulary_sha256 != bindings.category_sha256 or model_config.label_vocabulary.sha256 != bindings.label_vocabulary.sha256:
            raise ValueError('same actual actor category/full-label namespace required')
        if any(type(x) is not int or x <= 0 for x in (chunk_steps, max_requests, lanes, rows_per_game)):
            raise ValueError('finite positive lanes, chunk, request and row bounds required')
        if type(roster) is not Roster:raise ValueError('declared refill roster required')
        require_admitted_tables(engine_tables, observation_tables, context='v2_collector.RefillCollector')
        self._tables = FormatTables(engine_tables, observation_tables, labels)
        self._numeric = encoder_numeric.numeric_tables()
        self.engine_tables = engine_tables;self.observation_tables = observation_tables
        self.model_config = model_config;self.labels = labels;self.roster = roster
        self.max_requests = max_requests;self.chunk_steps = chunk_steps;self.emit_frames = emit_frames
        if layout_counts is None:layout_counts = roster.counts
        elif len(layout_counts) != len(roster.groups) or min(layout_counts) <= 0:
            raise ValueError('one positive expected count per roster group required')
        # Integer-valued expectations (planner shares) keep the layout a pure
        # function of (games, groups, lanes), so rebind() can reuse kernels.
        layout = lane_layout([max(1, int(round(x))) for x in layout_counts], lanes)
        self.min_lanes = min_lanes
        self.levels = tuple(make_level(x, roster.groups, refill=i == 0)
            for i, x in enumerate(shrink_levels(layout, factor=shrink_factor, min_lanes=min(min_lanes, lanes))))
        self.rows_per_game = rows_per_game;self.donate = donate
        self._jit = {};self._exe = {};self.compile_seconds = {}
        self.trace_memo_stats = None   # compile(): the lowering memo's per-helper counters
        self.calc_shared = None   # per level: one calculator feature set for every actor (bind_calc; Codex finding #5)

    def bind_calc(self, params):
        """Per level, whether its actors may share one calculator feature set (shared_calc: identical layers and tables), decided
        from the parameter trees before any kernel is built (the decision is static in the traced tick). A later call whose
        decision differs from the kernels' refuses: their sharing is compiled in. Returns the per-level decision."""
        expected = getattr(getattr(self, '_tables', None), 'calculator', None)
        if expected is not None:
            for actor in params:
                actual = calc_tables(actor)
                if set(actual) != {'v5_calc'} or not tables_identical(actual['v5_calc'], expected):
                    raise ValueError('actor calculator differs from the active format')
        seen = {}   # levels often repeat one actor set: decide each set once
        for level in self.levels:
            actors = tuple(actor for actor, _ in level.forward)
            if actors not in seen:
                seen[actors] = shared_calc(params, actors)
        shared = tuple(seen[tuple(actor for actor, _ in level.forward)] for level in self.levels)
        if self.calc_shared is None:
            self.calc_shared = shared
        elif shared != self.calc_shared:
            raise ValueError(f'calculator sharing {shared} differs from the compiled kernels\' {self.calc_shared}: the actors\' '
                             'calculator tables changed; build a new collector')
        return shared

    def rebind(self, roster):
        """Collect a new roster with the SAME compiled kernels.

        Requires identical groups (actor-index pairs), game count, archive count
        and bindings namespace: the kernels take the roster as an argument and
        bake in only the lane layout, so nothing is retraced or recompiled.
        """
        old = self.roster
        if (type(roster) is not Roster or roster.groups != old.groups or roster.games != old.games
                or len(roster.actor_archives) != len(old.actor_archives)
                or (roster.device.format_rows is None) != (old.device.format_rows is None)
                or roster.bindings.label_vocabulary.sha256 != old.bindings.label_vocabulary.sha256
                or roster.bindings.category_sha256 != old.bindings.category_sha256):
            raise ValueError('rebind requires the same groups, games, archive count and namespaces')
        self.roster = roster
        return self

    # -- jitted pieces (compiled executables are preferred when present) -----
    def _tick(self, level):
        shared = (self.calc_shared[level] if self.calc_shared is not None
                  else True if len(self.levels[level].forward) == 1 else None)   # one actor: trivially its own features
        if shared is None:
            raise ValueError('a level with several actors: bind_calc(params) before building its kernel (Codex finding #5)')
        from .mechanics_guard import require_admitted_tables
        require_admitted_tables(self.engine_tables, self.observation_tables, context='v2_collector.RefillCollector._tick')
        request = request_view.switch_legality_of(self.observation_tables, context='v2_collector._make_tick') == request_view.REQUEST
        gate = self.calc_gate
        if isinstance(gate, TailCalcGate) and (self.levels[level].refill or level != len(self.levels) - 1):
            gate = gate.earlier
        return _make_tick(self.model_config, self.roster.bindings, self.levels[level], use_request_view=request,
            move_retry=request and getattr(self.engine_tables, 'restrictions', None) is not None,
            max_requests=self.max_requests, emit_frames=self.emit_frames,
            telemetry=self.telemetry, calc_gate=gate, calc_shared=shared,
            skip_dead_actors=self.skip_dead_actors and not self.levels[level].refill,
            skip_diagnostics=self.skip_diagnostics and not self.levels[level].refill)

    def _cached(self, key, build):
        if key in self._exe:return self._exe[key]
        if key not in self._jit:self._jit[key] = build()
        return self._jit[key]

    def kernel(self, level):
        def build():
            tick, _ = self._tick(level);steps = self.chunk_steps;spec = self.levels[level]
            def chunk(lanes, book, rows, roster, params, tables, numeric_tables):
                def body(state, _):
                    # Lift the invariant float lookups into this scan trace.
                    # trace_memo only replays operands of the current trace.
                    with encoder_numeric.bind_tables(jax.lax.stop_gradient(numeric_tables)):
                        lanes, book, rows, frames = tick(*state, roster, params, tables)
                    return (lanes, book, rows), frames
                (lanes, book, rows), frames = jax.lax.scan(body, (lanes, book, rows), None, length=steps)
                live = _segment_sum((lanes.game >= 0).astype(j.int32), spec.group_of_lane, len(spec.layout))
                return lanes, book, rows, (live, book.cursor, book.rows), frames
            return jax.jit(chunk, donate_argnums=(0, 1, 2) if self.donate else ())
        return _BoundKernel(self._cached(('kernel', level), build), self._tables, self._numeric)

    def start(self):
        def build():
            _, refill = self._tick(0);spec = self.levels[0];G = len(spec.layout)
            telemetry, diagnostics = self.telemetry, self.skip_diagnostics
            def start(roster):
                L = spec.lanes;N = roster.streams.shape[0]
                seed_index = j.zeros(L, j.int32)
                take = lambda tree: jax.tree.map(lambda x: x[seed_index], tree)
                state = take(roster.state);z = j.zeros(L, j.int32)
                carry = rollout.Carry(state._replace(done=j.ones(L, bool)), take(roster.public), j.zeros(L, j.int32), z,
                    j.full(L, EMPTY, j.int32), j.full(L, -1, j.int32), z, j.zeros_like(state.hp), j.zeros_like(state.max_hp), take(roster.truth),
                    j.zeros((L, 2), bool), j.zeros((L, 2), bool), j.full((L, 2), -1, j.int32), j.zeros((L, 2, 4), bool))
                lanes = Lanes(carry, j.full(L, -1, j.int32), j.zeros(L, j.uint32), j.zeros((L, 2), bool),
                    j.zeros((L, 2), j.int32), j.zeros((L, 2), bool), _empty_loop_lanes(L) if telemetry else None)
                zn = j.zeros(N, j.int32);zero = j.zeros((), j.int32)
                book = Book(j.zeros(G, j.int32), j.full(N, NOT_ENDED, j.int32), j.full(N, -1, j.int32), zn,
                    j.zeros((N, 2, 6), j.int32), j.zeros((N, 2, 6), j.int32), j.zeros((N, 2), bool), zero, zero, zero, zero, zero,
                    LoopBook(*_empty_loop_lanes(N)[1:6]) if telemetry else None, zero, zero,
                    {k: j.zeros((), j.float32 if k == 'max_ulp' else j.int32) for k in SKIP_STATS}
                    if diagnostics else None, zero)
                return refill(lanes, book, roster, j.ones(L, bool))
            return jax.jit(start)
        return self._cached(('start',), build)

    def compactor(self, level):
        """Gather live lanes of layout `level` into layout `level+1`, per group."""
        def build():
            old, new = self.levels[level], self.levels[level + 1]
            def compact(lanes):
                live = lanes.game >= 0;L = new.lanes
                group = j.asarray(old.group_of_lane);first = j.asarray(old.group_first)
                cs = j.cumsum(live.astype(j.int32))
                rank = cs - j.where(first > 0, cs[j.maximum(first - 1, 0)], 0) - 1
                target = j.where(live, j.asarray(new.first_lane)[group] + rank, L)
                source = j.full(L, -1, j.int32).at[target].set(j.arange(len(live), dtype=j.int32), mode='drop')
                moved = jax.tree.map(lambda x: x[j.maximum(source, 0)], lanes)
                empty = source < 0;empty2 = empty[:, None]
                carry = moved.carry._replace(status=j.where(empty, EMPTY, moved.carry.status),
                    state=moved.carry.state._replace(done=moved.carry.state.done | empty),
                    switch_rejected=j.where(empty2, False, moved.carry.switch_rejected),
                    held_valid=j.where(empty2, False, moved.carry.held_valid),
                    held_engine_action=j.where(empty2, -1, moved.carry.held_engine_action),
                    known_disabled=j.where(empty2[..., None], False, moved.carry.known_disabled))
                loops = None if moved.loops is None else LoopLanes(*(j.where(empty2, j.zeros_like(x), x) for x in moved.loops))
                return moved._replace(carry=carry, game=j.where(empty, -1, moved.game), loops=loops)
            return jax.jit(compact)
        return self._cached(('compact', level), build)

    def row_capacity(self):
        return self.rows_per_game * self.roster.games + self.chunk_steps * 2 * self.levels[0].lanes

    def compile(self, params, *, threads=None, progress=None):
        """Explicit lower+compile of every level kernel, the start and compactions."""
        self.bind_calc(params)
        if ('start',) in self._exe:return dict(self.compile_seconds)
        timings = {};device = self.roster.device
        lanes, book = jax.eval_shape(self.start(), device)
        rows = jax.eval_shape(lambda: allocate_rows(self.row_capacity()))
        begin = time.perf_counter();start = self.start().lower(device).compile()
        timings['start'] = time.perf_counter() - begin
        lowered = [];compacts = {}
        # Trace-time memo of the engine's pure helpers: the lowered text is byte-identical, the trace much shorter.
        # POKEZERO_TRACE_MEMO=0 disables it (gpu_engine/trace_memo.py).
        memo = trace_memo.Session()
        for level in range(len(self.levels)):
            begin = time.perf_counter()
            with memo:
                lowered.append(self.kernel(level).lower(lanes, book, rows, device, params))
            timings[f'lower_{self.levels[level].lanes}'] = time.perf_counter() - begin
            if progress:progress(dict(phase='LOWERED', lanes=self.levels[level].lanes, seconds=timings[f'lower_{self.levels[level].lanes}']))
            if level + 1 < len(self.levels):
                begin = time.perf_counter();compact = self.compactor(level)
                compacts[level] = compact.lower(lanes).compile();lanes = jax.eval_shape(compact, lanes)
                timings[f'compact_{self.levels[level].lanes}'] = time.perf_counter() - begin
        memo.close();self.trace_memo_stats = dict(active=memo.active, helpers=memo.stats())
        def build(level):
            begin = time.perf_counter();executable = lowered[level].compile()._target;seconds = time.perf_counter() - begin
            if progress:progress(dict(phase='COMPILED', lanes=self.levels[level].lanes, seconds=seconds))
            return level, executable, seconds
        if threads and threads > 1 and len(lowered) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=threads) as pool:
                built = list(pool.map(build, range(len(lowered))))
        else:built = [build(level) for level in range(len(lowered))]
        for level, executable, seconds in built:
            self._exe[('kernel', level)] = executable;timings[f'compile_{self.levels[level].lanes}'] = seconds
        for level, executable in compacts.items():self._exe[('compact', level)] = executable
        self._exe[('start',)] = start
        self.compile_seconds.update(timings)
        return timings

    # -- host loop -----------------------------------------------------------
    def run(self, params, *, progress=None, observe_book=None):
        """Run to completion, or return the current book if the observer requests a stop."""
        roster = self.roster;counts = roster.counts
        if len(params) != len(roster.actor_archives):raise ValueError('one original parameter tree per roster actor archive required')
        self.bind_calc(params)
        capacity = self.row_capacity();segments = []
        rows = allocate_rows(capacity);level = 0
        lanes, book = self.start()(roster.device)
        jax.block_until_ready((rows, lanes, book))
        stats = dict(levels=[dict(lanes=x.lanes, layout=list(x.layout), chunks=0, ticks=0, seconds=0.,
                                  tail_actor_forwards=0, dead_actor_forwards_min=0, dead_actor_rows_min=0)
                             for x in self.levels],
            skip_dead_actors=self.skip_dead_actors, skip_diagnostics=self.skip_diagnostics,
            compactions=[], chunk_steps=self.chunk_steps, row_capacity=capacity, row_segments=1)
        frames = [];begin = time.perf_counter();queue_end = None;count = 0
        # Snapshot existing cumulative counters only at level boundaries.
        # No new scan outputs or additional per-chunk synchronization.
        boundaries = [(0, 0, 0)]
        while True:
            need = self.chunk_steps * 2 * self.levels[level].lanes
            if capacity - count < need:
                segments.append((rows, count));rows = allocate_rows(capacity);count = 0
                book = book._replace(rows=j.zeros((), j.int32));stats['row_segments'] += 1
            clock = time.perf_counter()
            lanes, book, rows, out, chunk_frames = self.kernel(level)(lanes, book, rows, roster.device, params)
            live, cursor, count = jax.device_get(out)
            now = time.perf_counter();entry = stats['levels'][level]
            entry['chunks'] += 1;entry['ticks'] += self.chunk_steps;entry['seconds'] += now - clock
            live = np.asarray(live);cursor = np.asarray(cursor);count = int(count)
            if self.emit_frames:frames.append((jax.device_get(chunk_frames), level))
            exhausted = bool(np.all(cursor >= counts))
            if exhausted and queue_end is None:queue_end = dict(seconds=now - begin, ticks=sum(x['ticks'] for x in stats['levels']))
            if progress:progress(dict(level=self.levels[level].lanes, live=int(live.sum()), started=int(cursor.sum()),
                rows=count + sum(c for _, c in segments), elapsed_seconds=now - begin))
            if observe_book is not None and observe_book(book):break
            if exhausted and not live.any():break
            while exhausted and level + 1 < len(self.levels) and np.all(live <= np.asarray(self.levels[level + 1].layout)):
                boundaries.append(tuple(map(int, jax.device_get((book.live, book.calc_calls, book.calc_overflow)))))
                clock = time.perf_counter();lanes = jax.block_until_ready(self.compactor(level)(lanes))
                stats['compactions'].append(dict(lanes_from=self.levels[level].lanes, lanes_to=self.levels[level + 1].lanes,
                    live=int(live.sum()), seconds=time.perf_counter() - clock, at_seconds=time.perf_counter() - begin))
                level += 1
            # The next tail chunk cannot refill. Count only actors already
            # dead at its start, using the group counts already on the host.
            # Actors that finish mid-chunk can save additional forwards.
            if level and len(self.levels[level].forward) > 1:
                active = {actor for n, pair in zip(live, roster.groups) if n for actor in pair}
                actors = len(self.levels[level].forward)
                stats['levels'][level]['tail_actor_forwards'] += self.chunk_steps * actors
                stats['levels'][level]['dead_actor_forwards_min'] += self.chunk_steps * (actors - len(active))
                # The current actor can own most of the rows even when
                # nearly every historical actor is idle.
                dead_rows = sum(len(at) for actor, at in self.levels[level].forward if actor not in active)
                stats['levels'][level]['dead_actor_rows_min'] += self.chunk_steps * dead_rows
        total = time.perf_counter() - begin
        segments.append((rows, count))
        book = jax.block_until_ready(book)
        host = jax.device_get(book._replace(status=None, winner=None, terminal_frame=None, terminal_hp=None, terminal_max_hp=None, bad=None, cursor=None))
        stats.update(kernel_seconds=total, queue_exhausted=queue_end,
            tail_seconds=None if queue_end is None else total - queue_end['seconds'],
            tail_ticks=None if queue_end is None else int(host.ticks) - queue_end['ticks'],
            ticks=int(host.ticks), live_lane_steps=int(host.live), physical_lane_steps=int(host.physical),
            requested_views=int(host.requested), occupancy=int(host.live) / max(1, int(host.physical)), calc_shared=list(self.calc_shared),
            calc_calls=int(host.calc_calls), calc_overflow=int(host.calc_overflow),
            request_law_refused_boundaries=int(host.refused_boundaries),
            skip_stats=None if host.skip_stats is None else {k: float(v) for k, v in host.skip_stats.items()},
            not_ended=int(jax.device_get(j.sum(book.status == NOT_ENDED)))
                - (0 if roster.active is None else int((~roster.active).sum())),
            rows=sum(c for _, c in segments))
        # Compactions are sequential, including levels crossed without a tick.
        # Charge each outgoing compaction to the level that initiated it.
        start = total if queue_end is None else queue_end['seconds']
        boundaries.append((int(host.live), int(host.calc_calls), int(host.calc_overflow)))
        for index, entry in enumerate(stats['levels']):
            before = boundaries[min(index, level + 1)]
            after = boundaries[min(index + 1, level + 1)]
            for name, a, b in zip(('live_lane_steps', 'calc_calls', 'calc_overflow'), before, after):
                entry[name] = b - a
            end = stats['compactions'][index]['at_seconds'] if index < level else total
            entry['tail_seconds'] = end - start
            start = end
            entry['seconds_per_tick'] = None if not entry['ticks'] else entry['seconds'] / entry['ticks']
        return RunResult(roster, book, segments, stats, frames)


# --------------------------------------------------------------------------
# Finalization: terminal targets and GAE, vectorized.

def trajectory_gae(values, trajectory, position, rewards_last, *, discount, policy_lambda, value_lambda):
    """Exact v5_loss.gae_targets per complete trajectory, batched over trajectories.

    Each trajectory t has rows at positions 0..len-1 (time order); reward is
    zero except the last row (rewards_last[t]); only the last row terminates.
    The float32 operation order equals the original Torch loop: right-aligned
    trajectories are swept backward one time index at a time.
    """
    values = np.asarray(values, np.float32);trajectory = np.asarray(trajectory, np.int64);position = np.asarray(position, np.int64)
    if not len(values):return np.zeros(0, np.float32), np.zeros(0, np.float32)
    count = int(trajectory.max()) + 1
    length = np.bincount(trajectory, minlength=count)
    width = int(length.max());col = width - length[trajectory] + position
    V = np.zeros((count, width), np.float32);V[trajectory, col] = values
    last = np.zeros((count, width), bool);last[trajectory, col] = position == length[trajectory] - 1
    NV = np.zeros_like(V);NV[:, :-1] = V[:, 1:]
    R = np.zeros_like(V);R[:, -1] = np.asarray(rewards_last, np.float32)
    terminated = last;continues = (~terminated).astype(np.float32)
    delta = (R + (np.float32(discount) * (~terminated).astype(np.float32)) * NV) - V
    def trace(lam):
        k = np.float32(discount * lam);running = np.zeros(count, np.float32);result = np.empty_like(delta)
        for index in range(width - 1, -1, -1):
            running = delta[:, index] + (k * continues[:, index]) * running
            result[:, index] = running
        return result
    advantage = trace(policy_lambda)[trajectory, col]
    target = (trace(value_lambda) + V)[trajectory, col]
    return advantage, target


@jax.jit
def _terminal_rows(games, owners, physical, status, winner, fraction):
    complete = status[games] == COMPLETE
    win = winner[games]
    outcome = j.where(complete, j.where(win == 2, 0., j.where(win == owners, 1., -1.)), 0.).astype(j.float32)
    token = j.arange(12)[None, :]
    side = j.where(token < 6, owners[:, None], 1 - owners[:, None])
    known = complete[:, None] & (physical >= 0)
    end = j.where(known, fraction[games[:, None], side, j.clip(physical, 0, 5)], 0.).astype(j.float32)
    return outcome, complete, end, known, (end > 0).astype(j.float32), status[games]


@dataclass(eq=False)
class RowStore:
    """One iteration's trainable learner rows; arrays may be longer than n."""
    arrays: dict
    n: int
    binding: dict
    stats: dict

    def __len__(self):return self.n

    def keys(self):
        """Host (stream, frame, owner) address of every row."""
        get = lambda name: np.asarray(jax.device_get(self.arrays[name]))[:self.n]
        return np.stack([get('streams'), get('frames'), get('owners')], axis=1)

    def to_numpy(self):
        # Copy whole buffers to the host and slice there: no device-side copy of the row buffer.
        out = {name: np.asarray(jax.device_get(value))[:self.n] for name, value in self.arrays.items()}
        out.update(self._constants(np))
        return out

    def _constants(self, xp, device=None):
        n = self.n
        kw = {} if device is None else dict(device=device)
        if xp is np:
            return dict(history_mask=np.ones((n, 1), bool), action_probability_mask=np.ones(n, bool),
                training_weights=np.ones(n, np.float32), value_estimate_mask=np.ones(n, bool),
                search_policy_targets=np.zeros((n, 9), np.float32), search_policy_target_mask=np.zeros(n, bool),
                search_value_targets=np.zeros(n, np.float32), search_value_target_mask=np.zeros(n, bool))
        torch = xp
        return dict(history_mask=torch.ones((n, 1), dtype=torch.bool, **kw), action_probability_mask=torch.ones(n, dtype=torch.bool, **kw),
            training_weights=torch.ones(n, dtype=torch.float32, **kw), value_estimate_mask=torch.ones(n, dtype=torch.bool, **kw),
            search_policy_targets=torch.zeros((n, 9), dtype=torch.float32, **kw), search_policy_target_mask=torch.zeros(n, dtype=torch.bool, **kw),
            search_value_targets=torch.zeros(n, dtype=torch.float32, **kw), search_value_target_mask=torch.zeros(n, dtype=torch.bool, **kw))

    def to_torch(self, *, device=None, exact_dtypes=True, status_strings=True):
        """DLPack views (no copy) of the row store, v5_batch_to_torch(training=True) keys.

        exact_dtypes converts integer fields to int64 as v5_batch_to_torch does
        (a copy); otherwise integer tensors stay int32 zero-copy views.
        """
        import torch
        out = {}
        for name in DIRECT_FIELDS + TERMINAL_FIELDS + KEY_FIELDS:
            tensor = torch.from_dlpack(self.arrays[name])[:self.n]
            if device is not None:tensor = tensor.to(device)
            out[name] = tensor
        target = out['numeric_features'].device if device is None else device
        out.update(self._constants(torch, target))
        if exact_dtypes:
            from pokezero.v5_loss import INTEGER_FIELDS, FLOAT_FIELDS
            for name in out:
                if name in INTEGER_FIELDS:out[name] = out[name].long()
                elif name in FLOAT_FIELDS:out[name] = out[name].float()
        code = torch.from_dlpack(self.arrays['terminal_status'])[:self.n]
        out['terminal_status_code'] = code
        if status_strings:
            out['terminal_status'] = tuple(np.asarray(STATUS, dtype=object)[np.asarray(code.cpu())].tolist())
        out.update(self.binding)
        return out


def finalize(result, *, loss_config, discount=1., cap_as_tie=False):
    """Build the iteration row store once all roster games have ended.

    ``cap_as_tie`` (2026-12-02, recipe item 2): a turn-capped game ends in a tie (terminal outcome 0) and its learner
    rows become eligible for PPO advantages and value targets, as Showdown scores its turn limit. Off: the original
    row store.
    """
    from pokezero.v5_loss import V5LossConfig
    if type(result) is not RunResult or type(loss_config) is not V5LossConfig:raise ValueError('run result and original loss recipe required')
    if isinstance(discount, bool) or not isinstance(discount, (int, float)) or not np.isfinite(discount) or not 0 <= discount <= 1:
        raise ValueError('finite declared discount required')
    begin = time.perf_counter();roster = result.roster;bindings = roster.bindings
    book = jax.device_get(result.book._replace(rows=None, ticks=None, live=None, physical=None, requested=None, cursor=None,
                                               calc_calls=None, calc_overflow=None, skip_stats=None))
    sampling.raise_refused_boundaries(book.refused_boundaries, 'collector row store')
    status = np.asarray(book.status);winner = np.asarray(book.winner)
    hp = np.asarray(book.terminal_hp);maximum = np.asarray(book.terminal_max_hp);bad = np.asarray(book.bad)
    played = status if roster.active is None else status[roster.active]
    if np.any(played == NOT_ENDED):raise ValueError('every declared roster game must end before finalization')
    if np.any((played < 0) | (played >= len(STATUS))):raise ValueError('literal disposition outside enum')
    if roster.active is not None and np.any(status[~roster.active] != NOT_ENDED):
        raise ValueError('a roster played a game it was not given')
    complete = status == COMPLETE
    if np.any(complete & ~np.isin(winner, (0, 1, 2))):raise ValueError('actual terminal winner required')
    if np.any(complete[:, None, None] & ((maximum <= 0) | (hp < 0) | (hp > maximum))):raise ValueError('literal terminal HP geometry required')
    fraction = np.zeros(hp.shape, np.float32)
    fraction[complete] = (hp[complete] / maximum[complete]).astype(np.float32)  # float64 quotient -> float32, as original
    if len(result.segments) == 1:
        rows, n = result.segments[0]
    else:
        n = sum(c for _, c in result.segments)
        rows = Rows(*(j.concatenate([getattr(seg, name)[:c] for seg, c in result.segments], axis=0) for name in Rows._fields))
    if n == 0:raise ValueError('no valid actual learner decisions')
    # Transfer fixed-shape buffers and trim on the host. Slicing on device
    # specializes JAX primitives to each rank's actual number of valid rows.
    small = jax.device_get(dict(games=rows.games, owners=rows.owners, positions=rows.positions,
        values=rows.value_estimates, streams=rows.streams, frames=rows.frames))
    small = {name: np.asarray(value)[:n] for name, value in small.items()}
    games = np.asarray(small['games']).astype(np.int64);owners = np.asarray(small['owners']).astype(np.int64)
    position = np.asarray(small['positions']).astype(np.int64)
    trajectory = games * 2 + owners
    # Address uniqueness and contiguous per-trajectory positions, vectorized.
    order = np.lexsort((np.asarray(small['frames']), owners, games))
    t_sorted = trajectory[order];p_sorted = position[order]
    starts = np.r_[True, t_sorted[1:] != t_sorted[:-1]]
    expected = np.arange(n) - np.maximum.accumulate(np.where(starts, np.arange(n), 0))
    if not np.array_equal(p_sorted, expected):raise ValueError('duplicate or noncontiguous actual decision address')
    keys = np.stack([np.asarray(small['streams']), np.asarray(small['frames']), owners], axis=1)
    if len(np.unique(keys, axis=0)) != n:raise ValueError('duplicate actual decision address')
    capped = status == CAPPED
    ended = (complete | capped) if cap_as_tie else complete
    eligible = ended[games] & ~bad[games, owners]
    outcome_host = np.where(winner[games] == 2, 0., np.where(winner[games] == owners, 1., -1.)).astype(np.float32)
    if cap_as_tie:
        outcome_host = np.where(capped[games], np.float32(0.), outcome_host).astype(np.float32)
    capacity = rows.games.shape[0]
    advantage = np.zeros(capacity, np.float32);value_target = np.zeros(capacity, np.float32)
    if eligible.any():
        selected = np.flatnonzero(eligible);_, compact_id = np.unique(trajectory[selected], return_inverse=True)
        last_reward = np.zeros(compact_id.max() + 1, np.float32);last_reward[compact_id] = outcome_host[selected]
        a, target = trajectory_gae(np.asarray(small['values'])[selected], compact_id, position[selected], last_reward,
            discount=discount, policy_lambda=loss_config.policy_lambda, value_lambda=loss_config.value_lambda)
        advantage[selected] = a;value_target[selected] = target
    outcome, om, end, end_mask, survival, codes = _terminal_rows(rows.games, rows.owners, rows.physical,
        j.asarray(status), j.asarray(winner), j.asarray(fraction))
    ppo_mask = np.zeros(capacity, bool)
    ppo_mask[:n] = eligible
    ppo_mask = j.asarray(ppo_mask)
    arrays = {name: getattr(rows, name) for name in DIRECT_FIELDS}
    arrays.update(ppo_advantages=j.asarray(advantage), ppo_advantage_mask=ppo_mask,
        ppo_value_targets=j.asarray(value_target), ppo_value_target_mask=ppo_mask,
        survival_targets=survival, final_hp_targets=end, pokemon_end_target_mask=end_mask,
        outcome_targets=outcome, outcome_target_mask=om, terminal_status=codes,
        streams=rows.streams, frames=rows.frames, owners=rows.owners, games=rows.games, turns=rows.turns)
    jax.block_until_ready(arrays)
    binding = dict(schema=contract.TRAINING_CONTRACT_SCHEMA, observation_schema=contract.OBSERVATION_SCHEMA_VERSION_V5,
        category_vocabulary_sha256=bindings.category_sha256, label_vocabulary_sha256=bindings.label_vocabulary.sha256)
    stats = dict(rows=n, trajectories=int(len(np.unique(trajectory))), ppo_rows=int(eligible.sum()),
        finalize_seconds=time.perf_counter() - begin,
        dispositions={name: int((status == code).sum()) for code, name in enumerate(STATUS)})
    if cap_as_tie:
        stats['capped_eligible_rows'] = int((eligible & capped[games]).sum())
    return RowStore(arrays, n, binding, stats)



def game_records(result):
    """Host per-game terminal record in roster order (stream, status, frame, winner); a selected roster's games only."""
    records = terminal_records(result.roster, result.book)
    active = result.roster.active
    return records if active is None else {name: value[active] for name, value in records.items()}


def terminal_records(roster, book):
    status, frame, winner, hp, max_hp = jax.device_get((
        book.status, book.terminal_frame, book.winner, book.terminal_hp, book.terminal_max_hp,
    ))
    return dict(streams=roster.streams, status=np.asarray(status), terminal_frame=np.asarray(frame),
        winner=np.asarray(winner), terminal_hp=np.asarray(hp), terminal_max_hp=np.asarray(max_hp))


# --------------------------------------------------------------------------
# Per-round loop telemetry (2026-12-02, recipe item 2): caps, game-length tail, Struggle, voluntary-switch runs.

LOOP_CLASSES = ('selfplay', 'historical')
LOOP_TAIL = 512        # longest games kept per class and rank (exact p99 while games per class <= 51,200)
LOOP_RUNS = (8, 10, 20)
_LOOP_SUMS = ('games', 'complete', 'capped', 'refused', 'ties', 'length_sum', 'trajectories', 'own_struggle',
              'opponent_struggle', 'voluntary', 'voluntary_switches', 'games_any_run_ge_10', 'capped_any_run_ge_10',
              'own_runs_ge_10_value_negative', 'own_runs_ge_10_value_nonnegative',
              *(f'own_runs_ge_{k}' for k in LOOP_RUNS))


def loop_summary(result):
    """Mergeable per-class loop counts of one collected round (None without loop telemetry).

    Classes: self-play games and historical games. Lengths are frames
    (requests; the cap is max_requests). Own/opponent are relative to each learner trajectory (game, learner seat).
    """
    roster = result.roster
    if result.book.loops is None:
        return None
    status, frames, winner, loops = jax.device_get((result.book.status, result.book.terminal_frame,
                                                    result.book.winner, result.book.loops))
    status, frames, winner = np.asarray(status), np.asarray(frames), np.asarray(winner)
    longest, struggle = np.asarray(loops.longest), np.asarray(loops.struggle, bool)
    longest_value = np.asarray(loops.longest_value)
    switches, voluntary = np.asarray(loops.switches), np.asarray(loops.voluntary)
    selfplay = selfplay_games(roster)
    learner = np.asarray(roster.learner, bool)
    out = {}
    for name, members in (('selfplay', selfplay), ('historical', ~selfplay)):
        index = np.flatnonzero(members if roster.active is None else members & roster.active)
        game, owner = np.nonzero(learner[index])
        game = index[game]
        own_run = longest[game, owner]
        any_run = longest[index].max(axis=1) if len(index) else np.zeros(0, np.int32)
        capped = status[index] == CAPPED
        row = dict(games=len(index), complete=int((status[index] == COMPLETE).sum()), capped=int(capped.sum()),
                   refused=int((status[index] == REFUSED).sum()),
                   ties=int(((status[index] == COMPLETE) & (winner[index] == 2)).sum()),
                   length_sum=int(frames[index].sum()), length_max=int(frames[index].max(initial=0)),
                   length_tail=sorted(map(int, frames[index]), reverse=True)[:LOOP_TAIL],
                   trajectories=len(game), own_struggle=int(struggle[game, owner].sum()),
                   opponent_struggle=int(struggle[game, 1 - owner].sum()),
                   voluntary=int(voluntary[game, owner].sum()), voluntary_switches=int(switches[game, owner].sum()),
                   own_run_max=int(own_run.max(initial=0)), games_any_run_ge_10=int((any_run >= 10).sum()),
                   capped_any_run_ge_10=int(((any_run >= 10) & capped).sum()))
        for k in LOOP_RUNS:
            row[f'own_runs_ge_{k}'] = int((own_run >= k).sum())
        negative = longest_value[game, owner] < 0
        row['own_runs_ge_10_value_negative'] = int(((own_run >= 10) & negative).sum())
        row['own_runs_ge_10_value_nonnegative'] = int(((own_run >= 10) & ~negative).sum())
        out[name] = row
    return out


def combine_loops(parts):
    """Merge per-rank loop summaries (sums, maxima, top-LOOP_TAIL lengths)."""
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    out = {}
    for name in LOOP_CLASSES:
        rows = [p[name] for p in parts]
        merged = {key: sum(r[key] for r in rows) for key in _LOOP_SUMS}
        merged.update(length_max=max(r['length_max'] for r in rows), own_run_max=max(r['own_run_max'] for r in rows),
                      length_tail=sorted((x for r in rows for x in r['length_tail']), reverse=True)[:LOOP_TAIL])
        out[name] = merged
    return out


def derive_loops(raw):
    """Rates and the length tail (p99 from the merged top lengths) for a combined round summary."""
    if raw is None:
        return None
    out = {}
    for name, row in raw.items():
        games, trajectories = row['games'], row['trajectories']
        rank = games - math.ceil(.99 * games)  # 0-based index from the longest game
        derived = dict(row, length_p99=(row['length_tail'][rank] if games and rank < len(row['length_tail']) else None),
                       length_mean=row['length_sum'] / games if games else None,
                       cap_rate=row['capped'] / games if games else None,
                       own_struggle_rate=row['own_struggle'] / trajectories if trajectories else None,
                       opponent_struggle_rate=row['opponent_struggle'] / trajectories if trajectories else None,
                       own_run_ge_10_rate=row['own_runs_ge_10'] / trajectories if trajectories else None,
                       voluntary_switch_share=row['voluntary_switches'] / row['voluntary'] if row['voluntary'] else None)
        derived['length_tail'] = row['length_tail'][:16]
        out[name] = derived
    return out

