"""A2 layout-padding proof: one game alone against the same game inside a batched, multi-level collector roster.

The qualifying D is the trainer's compiled collector tick (v2_collector.RefillCollector). The trainer's kernels close over
their tables, and closed-over arrays enter the lowered program BY VALUE. Padding literal catalogs to one shape would
therefore not make them share one program. A2 compiles one program per distinct catalog and pads no catalog; the
catalog-padding classes are void (see the registered class list). What batching DOES pad is the layout:
- empty lanes;
- refill of a retired lane;
- tail levels and the compaction that moves live games between lanes;
- chunk remainders;
- row-buffer segments;
- actor-pairing groups (including history-slot placeholder groups that receive no games).
This module proves those classes (ruling 4237ff45, item 3):

1. ``drive`` runs a collector exactly as ``RefillCollector.run`` does (same kernels, same compaction rule, same
   row-segment rule) and records, per chunk, the emitted Frames, the lanes before and after, and every row segment. An
   optional ``mutate`` hook edits the lanes between chunks (the inertness perturbation and the reachability mutation).
2. ``reference`` runs each selected game ALONE: a one-game roster sliced from the batched roster, lanes=1, chunk=1, one
   level (the runner's current CollectorLane shape), recording the carry after every tick.
3. ``compare`` checks, bit-exactly (dtype, shape, bytes):
   - every Frames field of every requested lane-step, keyed by (stream, frame);
   - every learner row, keyed by (stream, frame, owner), with the roster index mapped to its stream;
   - the per-game terminal record and bad-seat bits;
   - the successor carry of every live lane at every chunk end, plus the retired carry of a game that ended in a chunk
     and whose lane was not refilled, against the reference carry at the same (stream, frame).
   A key the batched run has and the reference lacks, or the reverse for a compared game, is a difference.
4. ``inertness`` checks that padded lanes are unreachable: no requested lane-step on a lane without a game, no
   duplicate (stream, frame), every row belongs to a requested lane-step of a real game, and no book entry for a game
   that never ran. ``perturb_empty_lanes`` overwrites every leaf of every lane without a game (game < 0) between
   chunks with garbage; the run's outputs for real games must be unchanged. ``make_empty_lane_live`` is the
   reachability mutation: an EMPTY lane given a game and RUNNING status. Inertness must catch it.
5. ``classify`` finds, from the batched trace alone, which registered layout classes each game exercised.
   ``verdict`` counts the classes against the registered list (gpu_engine/a2_registration/a2_padding_classes.json):
   PASS only when every class required for the run's configuration has at least one compared game, no compared game
   attached to it differs, inertness holds, the perturbation changed nothing and the mutation was caught. The CLI
   exits non-zero otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES_PATH = ROOT / 'gpu_engine' / 'a2_registration' / 'a2_padding_classes.json'
SCHEMA_CLASSES = 'pokezero.a2.padding_classes.v1'
SCHEMA_RESULT = 'pokezero.a2.padding_result.v1'
EMPTY = 4   # v2_collector.EMPTY (lane-only status); repeated here so the verdict CLI needs no jax


# --------------------------------------------------------------------------------------------------------------------
# Registered classes and their applicability.

def load_classes(path=CLASSES_PATH):
    document = json.loads(Path(path).read_text())
    if document.get('schema') != SCHEMA_CLASSES:
        raise ValueError(f'{path}: schema {document.get("schema")!r} is not {SCHEMA_CLASSES}')
    ids = [c['id'] for c in document['classes']]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate class ids in the registered padding classes')
    return document


def ran_facts(trace):
    """What the batched run executed: the levels that ran at least one chunk, and the compactions performed. A level
    that never ran produced no D, so it has nothing to prove; every level that ran must be covered."""
    return dict(ran_levels=sorted({c.level for c in trace.chunks}),
                compactions=sorted({x for c in trace.chunks for x in c.compacted_after}))


def config_of(collector):
    """The layout facts of a collector that decide which classes apply: lane count per level, chunk length, roster
    games and games per actor-pairing group (zero for a history-slot placeholder group)."""
    return dict(levels=[int(x.lanes) for x in collector.levels], chunk_steps=int(collector.chunk_steps),
                games=int(collector.roster.games), group_games=[int(x) for x in collector.roster.counts],
                emit_frames=bool(collector.emit_frames), max_requests=int(collector.max_requests),
                rows_per_game=int(collector.rows_per_game))


def required_classes(document, config):
    """{class id: rule} for the registered classes a run with this layout must cover. Applicability is a function of the
    configuration (config_of), never of what a run happened to exercise."""
    levels = list(config['levels'])
    facts = dict(levels=len(levels), lanes=int(levels[0]), chunk_steps=int(config['chunk_steps']),
                 games=int(config['games']), groups=len(config['group_games']),
                 pad_groups=sum(1 for g in config['group_games'] if int(g) == 0),
                 tail_lanes=int(levels[-1]), level_lanes=[int(x) for x in levels],
                 rows_split_possible=int(config['rows_per_game']) < 2 * int(config['max_requests']),
                 ran_levels=list(config.get('ran_levels', range(len(levels)))),
                 compactions=list(config.get('compactions', range(len(levels) - 1))))
    out = {}
    for c in document['classes']:
        if c.get('status') == 'void':
            continue
        level = c.get('level')
        if level is not None and level >= facts['levels']:
            continue
        if eval(c['required_when'], {'__builtins__': {}, 'len': len}, dict(facts)):   # registered expressions over these facts only
            out[c['id']] = c['required_when']
    return out


# --------------------------------------------------------------------------------------------------------------------
# Driving a collector exactly as RefillCollector.run does.

class Chunk(NamedTuple):
    index: int
    level: int
    lanes: int
    game_before: np.ndarray       # [L] roster index per lane before the chunk (-1 empty)
    frames: object                # host rollout.Frames, leaves [C, L, ...]
    game_after: np.ndarray        # [L]
    carry_after: object           # host rollout.Carry, leaves [L, ...] (None when not captured)
    live: np.ndarray              # [G] live lanes per group after the chunk
    cursor: np.ndarray            # [G]
    compacted_after: tuple        # source levels of the compactions that followed this chunk (a cascade may skip a level)
    segment: int                  # row segment the chunk wrote into


class Trace(NamedTuple):
    roster: object
    levels: tuple                 # lane count per level
    layouts: tuple                # per-group layout per level
    chunk_steps: int
    start_game: np.ndarray        # [L0] after start()
    start_carry: object           # host rollout.Carry after start() (None when not captured)
    chunks: list
    segments: list                # [host Rows truncated to count]
    book: object                  # host Book
    mutations: list               # what mutate() reported, per chunk


def _host(tree):
    import jax
    return jax.device_get(tree)


def drive(collector, params, *, mutate=None, capture_carry=True, max_chunks=1_000_000):
    """RefillCollector.run's loop with a record per chunk. ``mutate(lanes, level, chunk_index)`` may return
    (lanes, note) to edit the lanes before a chunk; the note is recorded."""
    import jax
    import jax.numpy as j
    from . import v2_collector as v2
    if not collector.emit_frames:
        raise ValueError('the padding proof needs emit_frames: the per-tick Frames are what it compares')
    roster = collector.roster
    counts = roster.counts
    if collector.calc_shared is None:
        collector.bind_calc(params)   # RefillCollector.run's decision; forced-actor callers set calc_shared themselves
    capacity = collector.row_capacity()
    rows = v2.allocate_rows(capacity)
    level = 0
    lanes, book = collector.start()(roster.device)
    start_game = np.asarray(_host(lanes.game))
    start_carry = _host(lanes.carry) if capture_carry else None
    chunks, segments, notes = [], [], []
    count = 0
    segment = 0
    for index in range(max_chunks):
        need = collector.chunk_steps * 2 * collector.levels[level].lanes
        if capacity - count < need:
            segments.append(_host(jax.tree.map(lambda x: x[:count], rows)))
            rows = v2.allocate_rows(capacity)
            count = 0
            segment += 1
            book = book._replace(rows=j.zeros((), j.int32))
        if mutate is not None:
            edited = mutate(lanes, level, index)
            if edited is not None:
                lanes, note = edited
                notes.append(dict(chunk=index, level=level, note=note))
        before = np.asarray(_host(lanes.game))
        lanes, book, rows, out, frames = collector.kernel(level)(lanes, book, rows, roster.device, params)
        live, cursor, count = (np.asarray(x) for x in _host(out))
        count = int(count)
        after = np.asarray(_host(lanes.game))
        carry = _host(lanes.carry) if capture_carry else None
        chunk = Chunk(index, level, collector.levels[level].lanes, before, _host(frames), after, carry, live, cursor,
                      (), segment)
        chunks.append(chunk)
        exhausted = bool(np.all(cursor >= counts))
        if exhausted and not live.any():
            break
        while exhausted and level + 1 < len(collector.levels) and np.all(live <= np.asarray(collector.levels[level + 1].layout)):
            lanes = collector.compactor(level)(lanes)
            chunks[-1] = chunks[-1]._replace(compacted_after=chunks[-1].compacted_after + (level,))
            level += 1
    else:
        raise RuntimeError(f'the collector did not finish within {max_chunks} chunks')
    segments.append(_host(jax.tree.map(lambda x: x[:count], rows)))
    return Trace(roster, tuple(x.lanes for x in collector.levels), tuple(tuple(x.layout) for x in collector.levels),
                 collector.chunk_steps, start_game, start_carry, chunks, segments, _host(book), notes)


# --------------------------------------------------------------------------------------------------------------------
# Scripted replay in a batched layout: the forced actions and chance tapes of each game, keyed by (stream, frame).

def script_table(entries, *, frames=None):
    """The replay table of recorded per-step inputs: ``entries`` maps (stream, frame) to (policy_actions [2], chance),
    where chance is a lanes=1 ChanceInputs (leaves [1, ...]) or None. Returns {'streams' [S] sorted int32,
    'logits' [S, T, 2, 9] float32, 'chance' (leaves [S, T, ...]) or None}. Missing (stream, frame) cells hold action 0
    and zero chance; a lane never reads them while it is live, because every live step of every game is recorded."""
    import jax
    import jax.numpy as j
    from .observation_parity_gate import forced_logits
    streams = sorted({int(s) for s, _ in entries})
    T = int(frames or (max(f for _, f in entries) + 1))
    slot = {s: i for i, s in enumerate(streams)}
    logits = np.zeros((len(streams), T, 2, 9), np.float32)
    logits[:] = forced_logits(np.zeros(2, np.int32)).reshape(2, 9)
    chance = None
    some = next((c for _, c in entries.values() if c is not None), None)
    if some is not None:
        chance = jax.tree.map(lambda x: np.zeros((len(streams), T) + np.asarray(x).shape[1:], np.asarray(x).dtype), some)
    for (stream, frame), (actions, c) in entries.items():
        logits[slot[stream], frame] = forced_logits(np.asarray(actions)).reshape(2, 9)
        if c is not None:
            def put(table, value):
                table[slot[stream], frame] = np.asarray(value)[0]
                return table
            jax.tree.map(put, chance, c)
    return dict(streams=j.asarray(np.asarray(streams, np.int32)), logits=j.asarray(logits),
                chance=None if chance is None else jax.tree.map(j.asarray, chance))


def script_params(params, carry, level):
    """Per-actor parameter trees for one tick: each lane's forced logits and chance gathered from the replay table
    ('a2_script', carried in the first actor's tree) at the lane's (stream, frame). Rows follow level.forward."""
    import jax
    import jax.numpy as j
    table = params[0]['a2_script']
    streams = table['streams']
    slot = j.clip(j.searchsorted(streams, carry.streams), 0, streams.shape[0] - 1)
    frame = j.clip(carry.frames, 0, table['logits'].shape[1] - 1)
    flat = table['logits'][slot, frame].reshape(-1, 9)                # [2L, 9], row 2*lane + seat
    chance = None if table['chance'] is None else jax.tree.map(lambda x: x[slot, frame], table['chance'])
    out = []
    for actor, tree in enumerate(params):
        rows = [idx for a, idx in level.forward if a == actor]
        mine = flat if not rows or rows[0] is None else flat[j.asarray(rows[0], j.int32)]
        tree = {k: v for k, v in tree.items() if k != 'a2_script'}
        tree['a2_forced_logits'] = mine
        if chance is not None:
            tree['a2_chance'] = chance
        out.append(tree)
    return tuple(out)


def scripted_collector_class():
    """RefillCollector whose tick reads its forced inputs from the replay table by (stream, frame) per lane, so a
    batched chunk scan replays every game's recorded inputs. The tick body is the trainer's; only the parameter tree
    it receives is gathered per lane. Use under observation_parity_gate.forced_actor()."""
    from . import v2_collector as v2

    class ScriptedCollector(v2.RefillCollector):
        def _tick(self, level):
            tick, refill = super()._tick(level)
            spec = self.levels[level]

            def scripted(lanes, book, rows, roster, params):
                return tick(lanes, book, rows, roster, script_params(params, lanes.carry, spec))
            return scripted, refill
    return ScriptedCollector


def recorded_inputs(trace, chance_of=None):
    """(stream, frame) -> (policy actions [2], chance or None) of every requested lane-step of a trace: the inputs a
    replay needs. ``chance_of(stream, frame)`` supplies the chance tape the run used (None: no tape)."""
    steps, _, _ = lane_steps(trace)
    return {key: (np.asarray(value['actions']), None if chance_of is None else chance_of(*key))
            for key, value in steps.items()}


# --------------------------------------------------------------------------------------------------------------------
# One-game reference rosters.

def single_roster(roster, game):
    """The one-game roster of roster index ``game``: its state, public, truth, stream, seed and learner seats, the same
    archive order, and the game's own actor-pairing group."""
    import jax
    import jax.numpy as j
    from . import v2_collector as v2
    d = roster.device
    take = lambda tree: jax.tree.map(lambda x: x[game:game + 1], tree)
    device = v2.RosterArrays(take(d.state), take(d.public), take(d.truth), d.streams[game:game + 1],
                             d.seeds[game:game + 1], d.learner[game:game + 1], j.zeros(1, j.int32), j.zeros(1, j.int32),
                             j.ones(1, j.int32))
    group = (roster.groups[int(roster.group_of_game[game])],)
    return v2.Roster(device, roster.bindings, roster.actor_archives, group, np.zeros(1, np.int32),
                     roster.streams[game:game + 1], roster.seeds[game:game + 1], roster.actor_indices[game:game + 1],
                     roster.learner[game:game + 1])


def reference(make_collector, roster, params, streams):
    """{stream: Trace} of each selected game run alone. ``make_collector(roster)`` builds the reference collector:
    lanes=1, chunk_steps=1, one level, emit_frames=True (the runner's CollectorLane shape). One collector is built per
    actor-pairing group and rebound for each further game (v2_collector.RefillCollector.rebind: the same compiled
    kernels, nothing retraced)."""
    index = {int(s): g for g, s in enumerate(roster.streams)}
    built, out = {}, {}
    for stream in streams:
        alone = single_roster(roster, index[int(stream)])
        group = alone.groups[0]
        if group in built:
            collector = built[group].rebind(alone)
        else:
            collector = built[group] = make_collector(alone)
        if collector.chunk_steps != 1 or len(collector.levels) != 1 or collector.levels[0].lanes != 1:
            raise ValueError('the reference is one game on one lane, one tick per chunk, one level')
        out[int(stream)] = drive(collector, params)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Extraction.

def _fields(record):
    return {name: value for name, value in record._asdict().items() if value is not None}


def lane_steps(trace):
    """(stream, frame) -> {field: value} for every requested lane-step, plus where it ran; and the duplicates."""
    out, where, duplicates = {}, {}, []
    for chunk in trace.chunks:
        f = _fields(chunk.frames)
        requested = np.asarray(f['requested']).any(axis=-1)
        for t, lane in zip(*np.nonzero(requested)):
            key = (int(f['streams'][t, lane]), int(f['frames'][t, lane]))
            if key in out:
                duplicates.append(key)
                continue
            out[key] = {name: np.asarray(value[t, lane]) for name, value in f.items()}
            where[key] = dict(chunk=chunk.index, level=chunk.level, tick=int(t), lane=int(lane), lanes=chunk.lanes)
    return out, where, duplicates


def rows_by_key(trace):
    """(stream, frame, owner) -> {field: value} over every row segment; 'games' is mapped to the game's stream."""
    streams = np.asarray(trace.roster.streams)
    out, duplicates, segment_of = {}, [], {}
    for k, rows in enumerate(trace.segments):
        f = rows._asdict()
        for r in range(len(np.asarray(f['streams']))):
            key = (int(f['streams'][r]), int(f['frames'][r]), int(f['owners'][r]))
            value = {name: np.asarray(x[r]) for name, x in f.items() if name != 'games'}
            game = int(f['games'][r])
            value['game_stream'] = np.asarray(streams[game] if 0 <= game < len(streams) else -1, np.int64)
            if key in out:
                duplicates.append(key)
            out[key] = value
            segment_of.setdefault(key[0], set()).add(k)
    return out, duplicates, segment_of


def book_by_stream(trace):
    from . import v2_collector as v2
    records = v2.terminal_records(trace.roster, trace.book)
    bad = np.asarray(trace.book.bad)
    out = {}
    for g, stream in enumerate(np.asarray(records['streams'])):
        out[int(stream)] = dict(status=np.asarray(records['status'][g]), terminal_frame=np.asarray(records['terminal_frame'][g]),
                                winner=np.asarray(records['winner'][g]), terminal_hp=np.asarray(records['terminal_hp'][g]),
                                terminal_max_hp=np.asarray(records['terminal_max_hp'][g]), bad=np.asarray(bad[g]))
    return out


def _lane_carry(carry, lane):
    import jax
    return jax.tree.map(lambda x: np.asarray(x)[lane], carry)


def carries(trace):
    """('running'|'retired', stream, frame) -> per-lane carry at chunk ends. Running: the lane holds a game. Retired: the
    lane holds no game, and its carry is the successor of a game whose last requested lane-step was on this lane in this
    chunk (the game ended and the lane was not refilled). Empty slots that a compaction filled with a copy of lane 0
    are neither."""
    out = {}
    if trace.start_carry is not None:   # the carry every game starts from (a refill at a chunk end shows frame 0)
        streams, frames = np.asarray(trace.start_carry.streams), np.asarray(trace.start_carry.frames)
        for lane in np.flatnonzero(trace.start_game >= 0):
            out[('running', int(streams[lane]), int(frames[lane]))] = _lane_carry(trace.start_carry, lane)
    for chunk in trace.chunks:
        if chunk.carry_after is None:
            continue
        streams = np.asarray(chunk.carry_after.streams)
        frames = np.asarray(chunk.carry_after.frames)
        f = _fields(chunk.frames)
        requested = np.asarray(f['requested']).any(axis=-1)
        for lane in range(chunk.lanes):
            if chunk.game_after[lane] >= 0:
                out[('running', int(streams[lane]), int(frames[lane]))] = _lane_carry(chunk.carry_after, lane)
                continue
            ticks = np.flatnonzero(requested[:, lane])
            if not len(ticks):
                continue
            t = ticks[-1]
            if int(f['streams'][t, lane]) == int(streams[lane]) and int(f['frames'][t, lane]) + 1 == int(frames[lane]):
                out[('retired', int(streams[lane]), int(frames[lane]))] = _lane_carry(chunk.carry_after, lane)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Bit-exact comparison.

def bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return a.tobytes() == b.tobytes()


def _first_difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return dict(kind='layout', got=[str(a.dtype), list(a.shape)], want=[str(b.dtype), list(b.shape)])
    flat_a, flat_b = np.ascontiguousarray(a).reshape(-1), np.ascontiguousarray(b).reshape(-1)
    raw_a = flat_a.view(np.uint8).reshape(flat_a.size, -1)
    raw_b = flat_b.view(np.uint8).reshape(flat_b.size, -1)
    bad = np.flatnonzero((raw_a != raw_b).any(axis=-1))
    i = int(bad[0])
    return dict(kind='value', cells=int(len(bad)), first_index=[int(x) for x in np.unravel_index(i, a.shape)],
                got=flat_a[i].item(), want=flat_b[i].item())


def _compare_trees(got, want, path=''):
    """Differences between two pytrees of host arrays (paths, first differing cell)."""
    import jax
    got_leaves = jax.tree_util.tree_flatten_with_path(got)[0]
    want_leaves = jax.tree_util.tree_flatten_with_path(want)[0]
    got_map = {jax.tree_util.keystr(p): v for p, v in got_leaves}
    want_map = {jax.tree_util.keystr(p): v for p, v in want_leaves}
    out = []
    for name in sorted(set(got_map) | set(want_map)):
        if name not in got_map or name not in want_map:
            out.append(dict(field=path + name, kind='missing', got=name in got_map, want=name in want_map))
            continue
        if not bits_equal(got_map[name], want_map[name]):
            out.append(dict(field=path + name, **_first_difference(got_map[name], want_map[name])))
    return out


def compare(batched, references):
    """Every difference between the batched trace and the one-game references, per stream, plus the counts of what was
    compared. Only streams with a reference are compared."""
    steps, where, _ = lane_steps(batched)
    rows, _, _ = rows_by_key(batched)
    book = book_by_stream(batched)
    carry = carries(batched)
    diffs = {}
    counts = dict(lane_steps=0, rows=0, games=0, carries_running=0, carries_retired=0)

    def add(stream, entry):
        diffs.setdefault(int(stream), []).append(entry)

    for stream, ref in references.items():
        counts['games'] += 1
        ref_steps, _, _ = lane_steps(ref)
        mine = {k: v for k, v in steps.items() if k[0] == stream}
        for key in sorted(set(ref_steps) | set(mine)):
            if key not in mine or key not in ref_steps:
                add(stream, dict(what='lane_step', key=list(key), kind='missing', batched=key in mine, reference=key in ref_steps))
                continue
            counts['lane_steps'] += 1
            for d in _compare_trees(mine[key], ref_steps[key]):
                add(stream, dict(what='lane_step', key=list(key), at=where[key], **d))
        ref_rows, _, _ = rows_by_key(ref)
        my_rows = {k: v for k, v in rows.items() if k[0] == stream}
        for key in sorted(set(ref_rows) | set(my_rows)):
            if key not in my_rows or key not in ref_rows:
                add(stream, dict(what='row', key=list(key), kind='missing', batched=key in my_rows, reference=key in ref_rows))
                continue
            counts['rows'] += 1
            for d in _compare_trees(my_rows[key], ref_rows[key]):
                add(stream, dict(what='row', key=list(key), **d))
        ref_book = book_by_stream(ref)[stream]
        for d in _compare_trees(book.get(stream, {}), ref_book):
            add(stream, dict(what='book', **d))
        ref_carry = carries(ref)
        for key, value in carry.items():
            if key[1] != stream:
                continue
            if key not in ref_carry:
                add(stream, dict(what='carry', key=list(key), kind='missing', batched=True, reference=False))
                continue
            counts['carries_' + key[0]] += 1
            for d in _compare_trees(value, ref_carry[key]):
                add(stream, dict(what='carry', key=list(key), **d))
    return diffs, counts


# --------------------------------------------------------------------------------------------------------------------
# Inertness: padded lanes are unreachable and their contents change nothing.

def inertness(trace):
    """Violations of unreachability in one trace (an empty list when padded lanes are inert)."""
    from . import v2_collector as v2
    out = []
    real = {int(s) for s in np.asarray(trace.roster.streams)}
    steps, where, duplicates = lane_steps(trace)
    for key in duplicates:
        out.append(dict(rule='duplicate_lane_step', key=list(key)))
    for chunk in trace.chunks:
        f = _fields(chunk.frames)
        requested = np.asarray(f['requested']).any(axis=-1)
        advanced = np.asarray(f['advanced'])
        trainable = np.asarray(f['trainable']).any(axis=-1)
        for t in range(requested.shape[0]):
            for lane in range(chunk.lanes):
                stream = int(f['streams'][t, lane])
                if requested[t, lane] and stream not in real:
                    out.append(dict(rule='requested_lane_without_game', chunk=chunk.index, tick=t, lane=lane, stream=stream))
                if (advanced[t, lane] or trainable[t, lane]) and not requested[t, lane]:
                    out.append(dict(rule='unrequested_lane_acted', chunk=chunk.index, tick=t, lane=lane, stream=stream))
        # A lane's first tick in a chunk plays the game the lane holds: a lane without a game is never requested, and
        # a lane holding roster game g is requested only with g's stream.
        roster_streams = np.asarray(trace.roster.streams)
        for lane in np.flatnonzero(requested[0]):
            g = int(chunk.game_before[lane])
            stream = int(f['streams'][0, lane])
            if g < 0:
                out.append(dict(rule='empty_lane_requested', chunk=chunk.index, lane=int(lane), stream=stream))
            elif int(roster_streams[g]) != stream:
                out.append(dict(rule='stream_game_mismatch', chunk=chunk.index, lane=int(lane), stream=stream,
                                game_stream=int(roster_streams[g])))
    rows, row_duplicates, _ = rows_by_key(trace)
    for key in row_duplicates:
        out.append(dict(rule='duplicate_row', key=list(key)))
    for key, value in rows.items():
        if (key[0], key[1]) not in steps:
            out.append(dict(rule='row_without_requested_lane_step', key=list(key)))
        if int(value['game_stream']) != key[0]:
            out.append(dict(rule='row_game_not_its_stream', key=list(key), game_stream=int(value['game_stream'])))
    played = {k[0] for k in steps}
    records = book_by_stream(trace)
    for (stream, frame) in steps:
        record = records.get(stream)
        if record is not None and int(record['status']) != v2.NOT_ENDED and frame >= int(record['terminal_frame']):
            out.append(dict(rule='lane_step_after_terminal', stream=stream, frame=frame,
                            terminal_frame=int(record['terminal_frame'])))
    for stream, record in records.items():
        if stream not in played and int(record['status']) != v2.NOT_ENDED:
            out.append(dict(rule='book_entry_for_unplayed_game', stream=stream))
    return out


def perturb_empty_lanes(seed=0):
    """A mutate hook: every leaf of every lane holding no game (game < 0) is overwritten with seeded garbage of its
    dtype, except the lane's game index and EMPTY status, which mark it as padding. The note counts what was edited."""
    import jax
    import jax.numpy as j
    rng = np.random.default_rng(seed)

    def garbage(x, empty):
        x = np.asarray(x)
        if x.ndim == 0 or x.shape[0] != len(empty) or not empty.any():
            return x
        out = x.copy()
        shape = (int(empty.sum()),) + x.shape[1:]
        if x.dtype == np.bool_:
            out[empty] = rng.integers(0, 2, shape).astype(bool)
        elif np.issubdtype(x.dtype, np.integer):
            info = np.iinfo(x.dtype)
            out[empty] = rng.integers(max(info.min, -1000), min(info.max, 1000), shape, dtype=np.int64).astype(x.dtype)
        else:
            out[empty] = rng.standard_normal(shape).astype(x.dtype) * 100
        return out

    def mutate(lanes, level, index):
        empty = np.asarray(lanes.game) < 0
        if not empty.any():
            return None
        carry = lanes.carry
        edited = jax.tree.map(lambda x: j.asarray(garbage(x, empty)), carry._replace(status=None))
        carry = edited._replace(status=carry.status)
        rest = {name: (None if value is None else jax.tree.map(lambda x: j.asarray(garbage(x, empty)), value))
                for name, value in lanes._asdict().items() if name not in ('carry', 'game')}
        return lanes._replace(carry=carry, **rest), dict(empty_lanes=int(empty.sum()))
    return mutate


def make_empty_lane_live(roster_index=0, *, once=True):
    """The reachability mutation: the first lane holding no game is given roster game ``roster_index`` and RUNNING
    status. Inertness or the comparison must catch it."""
    import jax.numpy as j
    from .v5_device_rollout import RUNNING
    done = {'fired': False}

    def mutate(lanes, level, index):
        if once and done['fired']:
            return None
        empty = np.flatnonzero(np.asarray(lanes.game) < 0)
        if not len(empty):
            return None
        lane = int(empty[0])
        carry = lanes.carry
        state = carry.state._replace(done=carry.state.done.at[lane].set(False))
        carry = carry._replace(status=carry.status.at[lane].set(RUNNING), state=state)
        done['fired'] = True
        return lanes._replace(carry=carry, game=lanes.game.at[lane].set(roster_index)), dict(lane=lane, level=level)
    return mutate


# --------------------------------------------------------------------------------------------------------------------
# Which registered layout classes each game exercised (from the batched trace alone).

def classify(trace):
    """{class id: sorted streams that exercised it}, from the batched trace alone."""
    from .v5_device_rollout import COMPLETE, CAPPED, REFUSED
    hit = {}

    def mark(name, stream):
        if int(stream) > 0:
            hit.setdefault(name, set()).add(int(stream))

    steps, where, _ = lane_steps(trace)
    by_stream = {}
    for key, at in where.items():
        by_stream.setdefault(key[0], []).append((key[1], at))
    last_level = {}
    for stream, items in by_stream.items():
        items.sort(key=lambda x: x[0])
        levels = sorted({at['level'] for _, at in items})
        for level in levels:
            mark(f'LEVEL_{level}', stream)
        for _, at in items:
            if at['lane'] > 0:
                mark('LANE_NONZERO', stream)
            if at['lanes'] > 1 and at['lane'] == at['lanes'] - 1:
                mark('LANE_LAST', stream)
        if len(levels) > 1:
            lanes = [at['lane'] for _, at in items]
            if len(set(lanes)) > 1:
                mark('MOVED_BY_COMPACTION', stream)
        last = items[-1][1]
        last_level[stream] = last['level']
        mark('GAME_END_MID_CHUNK' if last['tick'] < trace.chunk_steps - 1 else 'GAME_END_AT_CHUNK_END', stream)
    previous = None
    for chunk in trace.chunks:
        f = _fields(chunk.frames)
        requested = np.asarray(f['requested']).any(axis=-1)
        streams = np.asarray(f['streams'])
        frames = np.asarray(f['frames'])
        present = set(streams[requested].tolist())
        if chunk.index == 0 and (trace.start_game < 0).any():
            for s in present:
                mark('START_EMPTY_LANES', s)
        for t in range(requested.shape[0]):
            # a padded lane-tick (no game requested on the lane) beside lanes that are requested at the same tick
            if requested[t].any() and not requested[t].all():
                for s in set(streams[t][requested[t]].tolist()):
                    mark(f'EMPTY_LANES_LEVEL_{chunk.level}', s)
        for t in range(1, requested.shape[0]):
            for lane in np.flatnonzero(requested[t]):
                if streams[t, lane] != streams[t - 1, lane] and frames[t, lane] == 0:
                    mark('REFILL_MID_CHUNK', streams[t, lane])
                    mark('REFILL_MID_CHUNK', streams[t - 1, lane])
        if previous is not None and previous.level == chunk.level:
            last_streams = np.asarray(_fields(previous.frames)['streams'])[-1]
            for lane in np.flatnonzero(requested[0]):
                if streams[0, lane] != last_streams[lane] and frames[0, lane] == 0:
                    mark('REFILL_AT_CHUNK_END', streams[0, lane])
                    mark('REFILL_AT_CHUNK_END', last_streams[lane])
        if chunk is trace.chunks[-1] and requested.any() and not requested[-1].any():
            for s in present:
                mark('RUN_END_REMAINDER', s)
        for source in chunk.compacted_after:
            for s in present:
                if any(at['level'] > source for _, at in by_stream.get(s, ())):
                    mark(f'SPANS_COMPACTION_{source}', s)
        previous = chunk
    for key in carries(trace):
        if key[0] == 'retired':
            mark('RETIRE_LEVEL_0' if last_level.get(key[1]) == 0 else 'RETIRE_TAIL', key[1])
    _, _, segment_of = rows_by_key(trace)
    for stream, segments in segment_of.items():
        if len(segments) > 1:
            mark('ROW_SEGMENT_SPLIT', stream)
    for stream, record in book_by_stream(trace).items():
        status = int(record['status'])
        mark({COMPLETE: 'END_COMPLETE', CAPPED: 'END_CAPPED', REFUSED: 'END_REFUSED'}.get(status, 'END_NOT_ENDED'), stream)
    if len(trace.roster.groups) > 1:
        for stream in by_stream:
            mark('MULTI_GROUP', stream)
    if any(int(n) == 0 for n in trace.roster.counts):
        for stream in by_stream:
            mark('PLACEHOLDER_GROUP', stream)
    return {k: sorted(v) for k, v in sorted(hit.items())}


def select_streams(classes_hit, required, fixed=()):
    """The fixed cross-check streams plus the first stream of every required class (deterministic)."""
    chosen = [int(s) for s in fixed]
    for name in sorted(required):
        streams = classes_hit.get(name) or []
        if streams and not set(streams) & set(chosen):
            chosen.append(int(streams[0]))
    return sorted(set(chosen))


# --------------------------------------------------------------------------------------------------------------------
# The proof and its verdict.

def padding_proof(batched_collector, make_reference, params, *, fixed_streams=(), classes=None,
                  perturb=True, mutation=True, make_batched=None):
    """Run the whole proof and return its result document (see ``verdict``). ``batched_collector`` is the qualifying
    layout (emit_frames on); ``make_reference(roster)`` builds the one-game reference collector; ``make_batched()``
    builds a FRESH batched collector for the perturbed and mutated runs (default: reuse the batched collector, whose
    compiled kernels take the lanes as arguments)."""
    document = classes or load_classes()
    trace = drive(batched_collector, params)
    hit = classify(trace)
    config = dict(config_of(batched_collector), **ran_facts(trace))
    required = required_classes(document, config)
    streams = select_streams(hit, required, fixed_streams)
    references = reference(make_reference, trace.roster, params, streams)
    diffs, counts = compare(trace, references)
    result = dict(schema=SCHEMA_RESULT, config=config, levels=list(trace.levels), layouts=[list(x) for x in trace.layouts],
                  chunk_steps=trace.chunk_steps, chunks=len(trace.chunks),
                  compared_streams=streams, fixed_streams=[int(s) for s in fixed_streams], counts=counts,
                  classes_hit={k: v for k, v in hit.items()},
                  diffs={str(k): v[:50] for k, v in diffs.items()},
                  diff_counts={str(k): len(v) for k, v in diffs.items()},
                  inertness=inertness(trace))
    again = (make_batched or (lambda: batched_collector))
    if perturb:
        perturbed = drive(again(), params, mutate=perturb_empty_lanes(seed=1))
        pd, pc = compare(perturbed, references)
        same = _outputs_equal(trace, perturbed)
        result['perturbation'] = dict(edits=len(perturbed.mutations), outputs_equal_unperturbed=same,
                                      diff_counts={str(k): len(v) for k, v in pd.items()}, counts=pc,
                                      inertness=inertness(perturbed))
    if mutation:
        mutated = drive(again(), params, mutate=make_empty_lane_live(0))
        violations = inertness(mutated)
        md, _ = compare(mutated, references)
        result['mutation'] = dict(fired=bool(mutated.mutations), notes=mutated.mutations,
                                  inertness_violations=len(violations), first=violations[:5],
                                  outputs_equal_unmutated=_outputs_equal(trace, mutated),
                                  diff_counts={str(k): len(v) for k, v in md.items()})
    return result


def _outputs_equal(a, b):
    """Every real-game output of two traces is bit-identical: lane-steps, rows and book records."""
    sa, _, _ = lane_steps(a)
    sb, _, _ = lane_steps(b)
    if set(sa) != set(sb):
        return False
    if any(_compare_trees(sa[k], sb[k]) for k in sa):
        return False
    ra, _, _ = rows_by_key(a)
    rb, _, _ = rows_by_key(b)
    if set(ra) != set(rb) or any(_compare_trees(ra[k], rb[k]) for k in ra):
        return False
    ba, bb = book_by_stream(a), book_by_stream(b)
    if set(ba) != set(bb) or any(_compare_trees(ba[k], bb[k]) for k in ba):
        return False
    scalars = ('cursor', 'ticks', 'live', 'physical', 'requested')
    return not _compare_trees({k: getattr(a.book, k) for k in scalars}, {k: getattr(b.book, k) for k in scalars})


def verdict(result, document):
    """(ok, summary): counts against the registered list. Every required class needs a compared stream and no difference
    on its compared streams; inertness must hold, the perturbation must change nothing, and the mutation must fire and
    be caught."""
    required = required_classes(document, result['config'])
    compared = set(result['compared_streams'])
    differing = {int(k) for k, n in result['diff_counts'].items() if n}
    per_class = {}
    for name, rule in sorted(required.items()):
        streams = set(result['classes_hit'].get(name, ()))
        mine = streams & compared
        per_class[name] = dict(required_when=rule, exercised=len(streams), compared=len(mine),
                               differing=len(mine & differing),
                               passed=bool(mine) and not (mine & differing))
    fixed = set(result.get('fixed_streams') or ())
    problems = []
    for name, entry in per_class.items():
        if not entry['passed']:
            problems.append(f'class {name}: exercised {entry["exercised"]}, compared {entry["compared"]}, '
                            f'differing {entry["differing"]}')
    if fixed - compared:
        problems.append(f'fixed cross-check streams not compared: {sorted(fixed - compared)}')
    if fixed & differing:
        problems.append(f'fixed cross-check streams differ: {sorted(fixed & differing)}')
    if differing:
        problems.append(f'differing streams: {sorted(differing)}')
    if result['inertness']:
        problems.append(f'inertness violations: {len(result["inertness"])}')
    p = result.get('perturbation')
    if p is None:
        problems.append('perturbation not run')
    elif not (p['edits'] and p['outputs_equal_unperturbed'] and not any(p['diff_counts'].values()) and not p['inertness']):
        problems.append(f'perturbation: edits {p["edits"]}, outputs equal {p["outputs_equal_unperturbed"]}, '
                        f'diffs {sum(p["diff_counts"].values())}, inertness {len(p["inertness"])}')
    m = result.get('mutation')
    if m is None:
        problems.append('mutation not run')
    elif not m['fired'] or not (m['inertness_violations'] or any(m['diff_counts'].values()) or not m['outputs_equal_unmutated']):
        problems.append(f'mutation not caught: fired {m["fired"]}, violations {m["inertness_violations"]}')
    elif not m['inertness_violations']:
        problems.append('mutation caught only by output comparison, not by the inertness check')
    ok = not problems
    return ok, dict(verdict='PASS' if ok else 'FAIL', classes=per_class, problems=problems,
                    required=len(required), passed=sum(1 for e in per_class.values() if e['passed']))


def main(argv=None):
    p = argparse.ArgumentParser(description='A2 layout-padding proof verdict: exits non-zero unless every registered '
                                            'class required for the run was compared and passed.')
    p.add_argument('--result', required=True, help='padding_proof result JSON')
    p.add_argument('--classes', default=str(CLASSES_PATH))
    p.add_argument('--out', help='write the verdict JSON here')
    a = p.parse_args(argv)
    document = load_classes(a.classes)
    result = json.loads(Path(a.result).read_text())
    if result.get('schema') != SCHEMA_RESULT:
        print(f'refused: {a.result} is not a {SCHEMA_RESULT} document', file=sys.stderr)
        return 2
    ok, summary = verdict(result, document)
    summary['classes_sha256'] = hashlib.sha256(Path(a.classes).read_bytes()).hexdigest()
    summary['result_sha256'] = hashlib.sha256(Path(a.result).read_bytes()).hexdigest()
    text = json.dumps(summary, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + '\n')
    print(text)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
