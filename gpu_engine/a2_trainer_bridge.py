"""DEVELOPMENT HARNESS, never in a launch: legs (i) and (ii) of the three-way compiled-reader bridge (lead, 19:04Z).

The construction is the launch owner's item (a), `trainer_collector.capture(argv)` (bridge-leg1/trainer_collector.v1.py,
sha256 8a502803…): the trainer's OWN RefillCollector instance, the exact (args, kwargs) it was built from, and the
parameter tree it compiles with. This module builds on it:

  (b) `readout_run(collector, tree, sink)`: the trainer's uninstrumented collector (emit_frames=False, donate=True), run
      by a copy of RefillCollector.run that device_gets (lanes, book, rows) and the kernel's (live, cursor, count) after
      EVERY kernel call, before the next call donates those buffers. The compiled kernel is the trainer's own object
      (collector.kernel(level)); nothing in the tick is changed.
  (c) `twin(init)`: a second instance from the SAME (args, kwargs) with emit_frames=True (a different compiled program),
      run by the same readout copy, which also keeps each chunk's frames.
  (d) `compare_chunks(b, c)`, leg (i): (b) against (c) on every chunk-boundary carry leaf, book field and compacted row
      prefix, plus the final rows, book and the non-timing stats. Bit-exact; the first difference is reported by name.
  `check_args(record, argv)`: the Captain's condition: FAILS if any collector argument the readout was built from
      differs from the registered launch command's.

Leg (ii) (per-tick frames of (c) against the A2 runner's lanes=1 forced replay) consumes (c)'s frames from the sink.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

STAT_TIMING_KEYS = ('kernel_seconds', 'seconds', 'seconds_per_tick', 'at_seconds', 'queue_exhausted', 'tail_seconds')


def _host(tree):
    import jax
    return jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), jax.device_get(tree))


def _leaves(tree):
    import jax
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(path), np.asarray(leaf)) for path, leaf in leaves]


def leaf_digests(tree):
    """[(path, dtype, shape, sha256 of bytes)] for every leaf: the comparison form of a chunk boundary."""
    return [(k, str(v.dtype), list(v.shape), hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
            for k, v in _leaves(tree)]


def digest_record(record):
    """A chunk record reduced to leaf digests (frames kept only as digests too)."""
    out = dict(level=record['level'], chunk=record['chunk'], count=record['count'])
    for field in ('live', 'cursor', 'lanes', 'book', 'rows_prefix', 'frames'):
        if field in record:
            out[field] = leaf_digests(record[field])
    return out


def compare_digest_chunks(b, c):
    """Leg (i) over digest records: the first (chunk, field, leaf) whose dtype, shape or bytes differ."""
    if len(b) != len(c):
        return dict(field='chunk count', b=len(b), c=len(c))
    for x, y in zip(b, c):
        for field in ('level', 'count'):
            if x[field] != y[field]:
                return dict(chunk=x['chunk'], field=field, b=x[field], c=y[field])
        for field in ('live', 'cursor', 'lanes', 'book', 'rows_prefix'):
            for lx, ly in zip(x[field], y[field]):
                if lx != ly:
                    return dict(chunk=x['chunk'], field=field + lx[0], b=lx[1:], c=ly[1:])
            if len(x[field]) != len(y[field]):
                return dict(chunk=x['chunk'], field=field, reason='leaf count differs')
    return None


def readout_run(collector, params, sink=None, *, max_chunks=None, deadline=None):
    """RefillCollector.run, copied, with a host readout after every kernel call. Returns the run's own result plus the
    list of chunk records [{level, chunk, lanes, book, rows_prefix, live, cursor, count, frames?}]. `sink(record)`, when
    given, receives each record as it is taken (so a long run is not held in memory)."""
    import jax
    import jax.numpy as j
    from gpu_engine import v2_collector as V
    roster = collector.roster
    counts = roster.counts
    if len(params) != len(roster.actor_archives):
        raise ValueError('one original parameter tree per roster actor archive required')
    collector.bind_calc(params)
    capacity = collector.row_capacity()
    segments = []
    rows = V.allocate_rows(capacity)
    level = 0
    lanes, book = collector.start()(roster.device)
    jax.block_until_ready((rows, lanes, book))
    chunks = []
    chunk = 0
    count = 0
    while True:
        need = collector.chunk_steps * 2 * collector.levels[level].lanes
        if capacity - count < need:
            segments.append((rows, count))
            rows = V.allocate_rows(capacity)
            count = 0
            book = book._replace(rows=j.zeros((), j.int32))
        lanes, book, rows, out, chunk_frames = collector.kernel(level)(lanes, book, rows, roster.device, params)
        # Read the chunk boundary NOW: the next kernel call donates these buffers.
        live, cursor, count = jax.device_get(out)
        record = dict(level=level, chunk=chunk, lanes=_host(lanes), book=_host(book),
                      rows_prefix=_host(jax.tree_util.tree_map(lambda x: x[:int(count)], rows)),
                      live=np.asarray(live), cursor=np.asarray(cursor), count=int(count))
        if collector.emit_frames:
            record['frames'] = _host(chunk_frames)
        if sink is not None:
            sink(record)
        else:
            chunks.append(record)
        chunk += 1
        live, cursor, count = np.asarray(live), np.asarray(cursor), int(count)
        if (max_chunks is not None and chunk >= max_chunks) or (deadline is not None and _now() >= deadline):
            # The preregistered stopping rule (a chunk count or a wall deadline): the final rows/book compare only
            # when both runs completed; a stopped run reports its chunk prefix.
            return dict(stopped_after_chunks=chunk, book=None, segments=None), chunks
        exhausted = bool(np.all(cursor >= counts))
        if exhausted and not live.any():
            break
        while exhausted and level + 1 < len(collector.levels) and np.all(live <= np.asarray(collector.levels[level + 1].layout)):
            lanes = jax.block_until_ready(collector.compactor(level)(lanes))
            level += 1
    segments.append((rows, count))
    book = jax.block_until_ready(book)
    final = dict(book=_host(book), segments=[(_host(r), int(c)) for r, c in segments])
    return final, chunks


def _now():
    import time
    return time.monotonic()


def twin(init):
    """(c): a second RefillCollector from the trainer's exact (args, kwargs), with emit_frames=True."""
    from gpu_engine import v2_collector as V
    args, kwargs = init
    return V.RefillCollector(*args, **dict(kwargs, emit_frames=True))


def _first_diff(name, a, b):
    la, lb = _leaves(a), _leaves(b)
    if [k for k, _ in la] != [k for k, _ in lb]:
        return dict(field=name, reason='tree structure differs')
    for (key, x), (_, y) in zip(la, lb):
        if x.shape != y.shape or x.dtype != y.dtype:
            return dict(field=name + key, reason=f'shape/dtype {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}')
        if x.tobytes() != y.tobytes():
            idx = np.argwhere(x != y) if x.shape else np.zeros((1, 0), int)
            return dict(field=name + key, first_index=idx[0].tolist() if len(idx) else None)
    return None


def compare_chunks(b_chunks, c_chunks, b_final, c_final):
    """Leg (i): (b) vs (c), bit-exact, at every chunk boundary and on the final rows and book. Returns a verdict dict."""
    out = dict(schema='pokezero.a2.trainer_bridge_leg1.v1', chunks_b=len(b_chunks), chunks_c=len(c_chunks),
               compared=0, first_difference=None)
    if len(b_chunks) != len(c_chunks):
        out['first_difference'] = dict(field='chunk count', b=len(b_chunks), c=len(c_chunks))
        return out
    for x, y in zip(b_chunks, c_chunks):
        for field in ('level', 'count'):
            if x[field] != y[field]:
                out['first_difference'] = dict(chunk=x['chunk'], field=field, b=x[field], c=y[field])
                return out
        for field in ('live', 'cursor', 'lanes', 'book', 'rows_prefix'):
            d = _first_diff(field, x[field], y[field])
            if d:
                out['first_difference'] = dict(chunk=x['chunk'], **d)
                return out
        out['compared'] += 1
    d = _first_diff('final.book', b_final['book'], c_final['book'])
    if d is None and len(b_final['segments']) != len(c_final['segments']):
        d = dict(field='final.segments', reason='segment count differs')
    if d is None:
        for k, ((rb, nb), (rc, nc)) in enumerate(zip(b_final['segments'], c_final['segments'])):
            if nb != nc:
                d = dict(field=f'final.segments[{k}].count', b=nb, c=nc)
                break
            import jax
            d = _first_diff(f'final.segments[{k}]', jax.tree_util.tree_map(lambda v: v[:nb], rb),
                            jax.tree_util.tree_map(lambda v: v[:nc], rc))
            if d:
                break
    out['first_difference'] = d
    out['verdict'] = 'PASS' if d is None else 'FAIL'
    return out


# ---- the Captain's condition: the collector arguments equal the registered launch command's ------------------------

def _flag(argv, name, default=None, cast=str):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv) and not argv[i + 1].startswith('--'):
            return cast(argv[i + 1])
        return True
    for item in argv:
        if item.startswith(name + '='):
            return cast(item.split('=', 1)[1])
    return default


def expected_init_kwargs(argv):
    """The RefillCollector keyword arguments the registered fused argv determines (v2_fused.py's RefillCollector call):
    lanes, the calc live gate and skip-dead-actors. Plan-derived values (max_requests, rows_per_game, layout_counts) come
    from the declaration the argv names and are compared through the trainer-side capture record."""
    return dict(lanes=_flag(argv, '--lanes', 2048, int),
                calc_gate=_flag(argv, '--v5-calc-live-gate', None, int),
                skip_dead_actors=bool(_flag(argv, '--collector-skip-dead-actors', False)))


def check_args(record, registered_argv, trainer_record=None):
    """FAILS (ValueError naming the argument) if the readout's collector was built from any argument that differs from
    the registered launch command: the argv itself (digest), the argv-determined RefillCollector kwargs, and, given the
    trainer-side capture record, every captured field (trainer_collector.check_against_trainer)."""
    registered_sha = hashlib.sha256(json.dumps(list(registered_argv), separators=(',', ':')).encode()).hexdigest()
    if record.get('argv_sha256') != registered_sha:
        raise ValueError('the readout was captured from an argv other than the registered launch command')
    got = record.get('init_kwargs') or {}
    for name, want in expected_init_kwargs(list(registered_argv)).items():
        if name in got and got[name] != want:
            raise ValueError(f'collector argument {name!r} is {got[name]!r}; the registered launch command gives {want!r}')
    if record.get('emit_frames') is not False or record.get('donate') is not True:
        raise ValueError('the uninstrumented readout must be the trainer program (emit_frames=False, donate=True)')
    if trainer_record is not None:
        import importlib.util
        path = Path(__file__).resolve().parents[1] / 'gpu_engine' / 'trainer_collector.py'
        if path.exists():
            spec = importlib.util.spec_from_file_location('trainer_collector', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.check_against_trainer(record, trainer_record)
    return True
