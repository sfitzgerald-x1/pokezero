"""DEVELOPMENT HARNESS, never in a launch: legs (i) and (ii) of the three-way compiled-reader bridge.

The construction is the launch owner's item (a), `trainer_collector.capture(argv)`: the trainer's OWN RefillCollector
instance, the exact (args, kwargs) it was built from, and the parameter tree it compiles with. This module builds on it:

  (b) `readout_run(collector, tree, sink)`: the trainer's uninstrumented collector (emit_frames=False, donate=True), run
      by a copy of RefillCollector.run that device_gets (lanes, book, rows) and the kernel's (live, cursor, count) after
      EVERY kernel call, before the next call donates those buffers. The compiled kernel is the trainer's own object
      (collector.kernel(level)); nothing in the tick is changed.
  (c) `twin(init)`: a second instance from the SAME (args, kwargs) with emit_frames=True (a different compiled program),
      run by the same readout copy, which also keeps each chunk's frames.
  (d) `compare_chunks` / `compare_digest_chunks`, leg (i): (b) against (c) on every chunk-boundary carry leaf, book
      field and compacted row prefix, plus the final rows and book when completed. Bit-exact; empty chunk lists and
      empty leaf lists are refused; the first difference is named as (chunk, field, leaf).
  `check_args(record, argv, trainer_record=..., *, trainer_record_ruling=..., collector_module=...)`: the registered
      condition. FAILS if any collector argument differs from or is missing relative to the registered launch command's,
      or if neither a trainer capture record nor a verified launch-owner written ruling is supplied.

Leg (ii) (per-tick frames of (c) against the A2 runner's lanes=1 forced replay) consumes (c)'s frames from the sink.
"""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

STAT_TIMING_KEYS = ('kernel_seconds', 'seconds', 'seconds_per_tick', 'at_seconds', 'queue_exhausted', 'tail_seconds')
REQUIRED_SCALAR_FIELDS = ('level', 'count')
REQUIRED_TREE_FIELDS = ('live', 'cursor', 'lanes', 'book', 'rows_prefix')
REQUIRED_PLAN_KWARGS = ('max_requests', 'rows_per_game', 'layout_counts')
ALLOWED_INIT_KWARGS = frozenset({
    'lanes', 'calc_gate', 'skip_dead_actors', 'telemetry',
    'max_requests', 'rows_per_game', 'layout_counts',
})
REQUIRED_CAPTURE_FIELDS = (
    'argv', 'argv_sha256', 'init_kwargs', 'init_positional', 'init_array_sha256',
    'roster', 'levels', 'emit_frames', 'donate', 'chunk_steps', 'tree_sha256',
)
_HEX64 = re.compile(r'^[0-9a-f]{64}$')


def _host(tree):
    import jax
    return jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), jax.device_get(tree))


def _leaves(tree):
    import jax
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    out = []
    for path, leaf in leaves:
        key = jax.tree_util.keystr(path)
        arr = np.asarray(leaf)
        if arr.dtype == np.dtype('O'):
            raise ValueError(f'pytree leaf {key!r} has object dtype ({type(leaf).__name__}); expected numeric/bool array')
        out.append((key, arr))
    return out


def leaf_digests(tree):
    """[(path, dtype, shape, sha256 of bytes)] for every leaf: the comparison form of a chunk boundary."""
    return [(k, str(v.dtype), list(v.shape), hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
            for k, v in _leaves(tree)]


def digest_record(record):
    """A chunk record reduced to leaf digests (frames kept only as digests too). Refuses missing or empty fields."""
    if not isinstance(record, dict):
        raise ValueError('chunk record must be a dict')
    for key in ('level', 'chunk', 'count'):
        if key not in record:
            raise ValueError(f'chunk record missing required field {key!r}')
    out = dict(level=record['level'], chunk=record['chunk'], count=record['count'])
    for field in REQUIRED_TREE_FIELDS:
        if field not in record:
            raise ValueError(f'chunk record missing required tree field {field!r}')
        digests = leaf_digests(record[field])
        if not digests:
            raise ValueError(f'chunk record tree field {field!r} has no leaves')
        out[field] = digests
    if 'frames' in record:
        out['frames'] = leaf_digests(record['frames'])
    return out


def digest_final(final):
    """Reduce readout_run's final dict to JSON-able leaf digests."""
    if not isinstance(final, dict):
        raise ValueError('final readout record must be a dict')
    if final.get('stopped_after_chunks') is not None:
        return dict(stopped_after_chunks=int(final['stopped_after_chunks']), book=None, segments=None)
    if final.get('book') is None or final.get('segments') is None:
        raise ValueError('completed final readout record requires book and segments')
    import jax
    book_digests = leaf_digests(final['book'])
    if not book_digests:
        raise ValueError('final.book has no leaves')
    segs = []
    for rows, count in final['segments']:
        n = int(count)
        prefix = jax.tree_util.tree_map(lambda v: np.asarray(v)[:n], rows)
        row_digests = leaf_digests(prefix)
        if not row_digests:
            raise ValueError('final segment has no leaves')
        segs.append(dict(count=n, rows=row_digests))
    if not segs:
        raise ValueError('completed final readout record has empty segments')
    return dict(stopped_after_chunks=None, book=book_digests, segments=segs)


def _compare_digest_leaf_list(chunk_idx, field, bx, cy):
    if not isinstance(bx, (list, tuple)) or not isinstance(cy, (list, tuple)):
        return dict(chunk=chunk_idx, field=field, leaf='', path=field, reason='invalid leaf list',
                    b=type(bx).__name__, c=type(cy).__name__)
    if len(bx) == 0 or len(cy) == 0:
        return dict(chunk=chunk_idx, field=field, leaf='', path=field, reason='empty leaf list',
                    b=len(bx), c=len(cy))
    for lx, ly in zip(bx, cy):
        tx, ty = tuple(lx), tuple(ly)
        if tx != ty:
            leaf_name = tx[0] if tx else (ty[0] if ty else '')
            reason = 'leaf path differs' if (tx and ty and tx[0] != ty[0]) else 'leaf digest/shape/dtype differs'
            return dict(chunk=chunk_idx, field=field, leaf=leaf_name, path=f'{field}{leaf_name}', reason=reason,
                        b=list(tx[1:]) if len(tx) > 1 else list(tx),
                        c=list(ty[1:]) if len(ty) > 1 else list(ty))
    if len(bx) != len(cy):
        extra = (bx if len(bx) > len(cy) else cy)[min(len(bx), len(cy))]
        leaf_name = extra[0] if extra else ''
        return dict(chunk=chunk_idx, field=field, leaf=leaf_name, path=f'{field}{leaf_name}',
                    reason='leaf count differs', b=len(bx), c=len(cy))
    return None


def compare_digest_chunks(b, c):
    """Leg (i) over digest records: the first (chunk, field, leaf) whose dtype, shape or bytes differ.
    Refuses empty chunk lists, chunk count mismatches, chunk index mismatches, and missing/empty fields."""
    if not b or not c:
        return dict(chunk=None, field='chunks', leaf='', path='chunks', reason='empty chunk list',
                    b=len(b), c=len(c))
    if len(b) != len(c):
        return dict(chunk=None, field='chunks', leaf='', path='chunks', reason='chunk count differs',
                    b=len(b), c=len(c))
    for idx, (x, y) in enumerate(zip(b, c)):
        if not isinstance(x, dict) or not isinstance(y, dict):
            return dict(chunk=idx, field='chunk', leaf='', path='chunk', reason='invalid chunk record',
                        b=type(x).__name__, c=type(y).__name__)
        if x.get('chunk') != idx or y.get('chunk') != idx or type(x.get('chunk')) is not int or type(y.get('chunk')) is not int:
            return dict(chunk=idx, field='chunk', leaf='', path='chunk', reason='chunk index mismatch',
                        b=x.get('chunk'), c=y.get('chunk'))
        for field in REQUIRED_SCALAR_FIELDS:
            if field not in x or field not in y:
                return dict(chunk=idx, field=field, leaf='', path=field, reason='missing field',
                            b=x.get(field), c=y.get(field))
            if type(x[field]) is not type(y[field]) or x[field] != y[field]:
                return dict(chunk=idx, field=field, leaf='', path=field, reason='scalar differs',
                            b=x[field], c=y[field])
        for field in REQUIRED_TREE_FIELDS:
            if field not in x or field not in y:
                return dict(chunk=idx, field=field, leaf='', path=field, reason='missing field',
                            b=field in x, c=field in y)
            diff = _compare_digest_leaf_list(idx, field, x[field], y[field])
            if diff is not None:
                return diff
    return None


def compare_final_digests(b_final, c_final, *, expected_chunks=None):
    """Compare digested final records from readout_run (either both stopped at the same chunk or both completed)."""
    if not isinstance(b_final, dict) or not isinstance(c_final, dict):
        return dict(chunk=None, field='final', leaf='', path='final', reason='invalid final record',
                    b=type(b_final).__name__, c=type(c_final).__name__)
    bs, cs = b_final.get('stopped_after_chunks'), c_final.get('stopped_after_chunks')
    if (bs is None) != (cs is None):
        return dict(chunk=None, field='final.stopped_after_chunks', leaf='', path='final.stopped_after_chunks',
                    reason='completion mismatch', b=bs, c=cs)
    if bs is not None:
        if bs != cs or (expected_chunks is not None and bs != expected_chunks):
            return dict(chunk=None, field='final.stopped_after_chunks', leaf='', path='final.stopped_after_chunks',
                        reason='stopped chunk count mismatch', b=bs, c=cs)
        return None
    diff = _compare_digest_leaf_list(None, 'final.book', b_final.get('book'), c_final.get('book'))
    if diff is not None:
        return diff
    b_segs, c_segs = b_final.get('segments'), c_final.get('segments')
    if not isinstance(b_segs, list) or not isinstance(c_segs, list) or not b_segs or not c_segs:
        return dict(chunk=None, field='final.segments', leaf='', path='final.segments',
                    reason='empty or invalid segments', b=len(b_segs) if isinstance(b_segs, list) else None,
                    c=len(c_segs) if isinstance(c_segs, list) else None)
    if len(b_segs) != len(c_segs):
        return dict(chunk=None, field='final.segments', leaf='', path='final.segments',
                    reason='segment count differs', b=len(b_segs), c=len(c_segs))
    for k, (sb, sc) in enumerate(zip(b_segs, c_segs)):
        if sb.get('count') != sc.get('count'):
            return dict(chunk=None, field=f'final.segments[{k}].count', leaf='',
                        path=f'final.segments[{k}].count', reason='segment count differs',
                        b=sb.get('count'), c=sc.get('count'))
        diff = _compare_digest_leaf_list(None, f'final.segments[{k}]', sb.get('rows'), sc.get('rows'))
        if diff is not None:
            return diff
    return None


def verdict_digest_chunks(b, c, *, b_final=None, c_final=None):
    """Structured leg (i) verdict over digested chunks (and optional digested final records)."""
    out = dict(schema='pokezero.a2.trainer_bridge_leg1.v1', chunks_b=len(b), chunks_c=len(c),
               compared=0, first_difference=None, verdict='FAIL')
    diff = compare_digest_chunks(b, c)
    if diff is not None:
        if isinstance(diff.get('chunk'), int):
            out['compared'] = diff['chunk']
        out['first_difference'] = diff
        return out
    out['compared'] = len(b)
    if b_final is not None or c_final is not None:
        diff = compare_final_digests(b_final, c_final, expected_chunks=len(b))
        if diff is not None:
            out['first_difference'] = diff
            return out
        out['prefix_only'] = b_final.get('stopped_after_chunks') is not None
    out['verdict'] = 'PASS'
    return out


def readout_run(collector, params, sink=None, *, max_chunks=None, deadline=None):
    """RefillCollector.run, copied, with a host readout after every kernel call. Returns the run's own result plus the
    list of chunk records [{level, chunk, lanes, book, rows_prefix, live, cursor, count, frames?}]. `sink(record)`, when
    given, receives each record as it is taken (so a long run is not held in memory)."""
    if max_chunks is not None and (type(max_chunks) is not int or max_chunks <= 0):
        raise ValueError(f'max_chunks must be a positive int, got {max_chunks!r}')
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
            segments.append((_host(rows), int(count)))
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
    segments.append((_host(rows), int(count)))
    book = jax.block_until_ready(book)
    final = dict(book=_host(book), segments=segments)
    return final, chunks


def _now():
    import time
    return time.monotonic()


def twin(init):
    """(c): a second RefillCollector from the trainer's exact (args, kwargs), with emit_frames=True."""
    from gpu_engine import v2_collector as V
    args, kwargs = init
    if len(args) != 5:
        raise ValueError(f'expected 5 positional RefillCollector args, got {len(args)}')
    if kwargs.get('emit_frames', False) is not False:
        raise ValueError('trainer init must have emit_frames=False before constructing twin')
    if kwargs.get('donate', True) is not True:
        raise ValueError('trainer init must have donate=True before constructing twin')
    return V.RefillCollector(*args, **dict(kwargs, emit_frames=True))


def _first_byte_diff_index(xc, yc):
    if not xc.shape:
        return []
    bx = xc.view(np.uint8).reshape(xc.shape + (xc.dtype.itemsize,))
    by = yc.view(np.uint8).reshape(yc.shape + (yc.dtype.itemsize,))
    idx = np.argwhere(np.any(bx != by, axis=-1))
    return idx[0].tolist() if len(idx) else None


def _first_diff(name, a, b):
    la, lb = _leaves(a), _leaves(b)
    if not la or not lb:
        return dict(field=name, leaf='', path=name, reason='empty leaf list')
    ka, kb = [k for k, _ in la], [k for k, _ in lb]
    if ka != kb:
        first_key = ''
        for xk, yk in zip(ka, kb):
            if xk != yk:
                first_key = xk
                break
        else:
            first_key = (ka if len(ka) > len(kb) else kb)[min(len(ka), len(kb))]
        return dict(field=name, leaf=first_key, path=f'{name}{first_key}', reason='tree structure differs')
    for (key, x), (_, y) in zip(la, lb):
        if x.shape != y.shape or x.dtype != y.dtype:
            return dict(field=name, leaf=key, path=f'{name}{key}',
                        reason=f'shape/dtype {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}')
        xc, yc = np.ascontiguousarray(x), np.ascontiguousarray(y)
        if xc.tobytes() != yc.tobytes():
            return dict(field=name, leaf=key, path=f'{name}{key}', reason='bytes differ',
                        first_index=_first_byte_diff_index(xc, yc))
    return None


def compare_chunks(b_chunks, c_chunks, b_final, c_final):
    """Leg (i): (b) vs (c), bit-exact, at every chunk boundary and on the final rows and book.
    Refuses empty chunk lists; names every difference with (chunk, field, leaf)."""
    out = dict(schema='pokezero.a2.trainer_bridge_leg1.v1', chunks_b=len(b_chunks), chunks_c=len(c_chunks),
               compared=0, first_difference=None, verdict='FAIL')
    if not b_chunks or not c_chunks:
        out['first_difference'] = dict(chunk=None, field='chunks', leaf='', path='chunks',
                                       reason='empty chunk list', b=len(b_chunks), c=len(c_chunks))
        return out
    if len(b_chunks) != len(c_chunks):
        out['first_difference'] = dict(chunk=None, field='chunks', leaf='', path='chunks',
                                       reason='chunk count differs', b=len(b_chunks), c=len(c_chunks))
        return out
    for idx, (x, y) in enumerate(zip(b_chunks, c_chunks)):
        if x.get('chunk') != idx or y.get('chunk') != idx or type(x.get('chunk')) is not int or type(y.get('chunk')) is not int:
            out['first_difference'] = dict(chunk=idx, field='chunk', leaf='', path='chunk',
                                           reason='chunk index mismatch', b=x.get('chunk'), c=y.get('chunk'))
            return out
        for field in REQUIRED_SCALAR_FIELDS:
            if field not in x or field not in y:
                out['first_difference'] = dict(chunk=idx, field=field, leaf='', path=field,
                                               reason='missing field', b=x.get(field), c=y.get(field))
                return out
            if type(x[field]) is not type(y[field]) or x[field] != y[field]:
                out['first_difference'] = dict(chunk=idx, field=field, leaf='', path=field,
                                               reason='scalar differs', b=x[field], c=y[field])
                return out
        for field in REQUIRED_TREE_FIELDS:
            if field not in x or field not in y:
                out['first_difference'] = dict(chunk=idx, field=field, leaf='', path=field,
                                               reason='missing field', b=field in x, c=field in y)
                return out
            d = _first_diff(field, x[field], y[field])
            if d:
                out['first_difference'] = dict(chunk=idx, **d)
                return out
        out['compared'] += 1
    if not isinstance(b_final, dict) or not isinstance(c_final, dict):
        out['first_difference'] = dict(chunk=None, field='final', leaf='', path='final',
                                       reason='invalid final record')
        return out
    bs, cs = b_final.get('stopped_after_chunks'), c_final.get('stopped_after_chunks')
    if (bs is None) != (cs is None):
        out['first_difference'] = dict(chunk=None, field='final.stopped_after_chunks', leaf='',
                                       path='final.stopped_after_chunks', reason='completion mismatch', b=bs, c=cs)
        return out
    if bs is not None:
        if bs != cs or bs != len(b_chunks):
            out['first_difference'] = dict(chunk=None, field='final.stopped_after_chunks', leaf='',
                                           path='final.stopped_after_chunks', reason='stopped chunk count mismatch',
                                           b=bs, c=cs)
            return out
        out['prefix_only'] = True
        out['verdict'] = 'PASS'
        return out
    d = _first_diff('final.book', b_final['book'], c_final['book'])
    if d is not None:
        out['first_difference'] = dict(chunk=None, **d)
        return out
    b_segs, c_segs = b_final.get('segments'), c_final.get('segments')
    if not b_segs or not c_segs:
        out['first_difference'] = dict(chunk=None, field='final.segments', leaf='', path='final.segments',
                                       reason='empty segments', b=len(b_segs or []), c=len(c_segs or []))
        return out
    if len(b_segs) != len(c_segs):
        out['first_difference'] = dict(chunk=None, field='final.segments', leaf='', path='final.segments',
                                       reason='segment count differs', b=len(b_segs), c=len(c_segs))
        return out
    import jax
    for k, ((rb, nb), (rc, nc)) in enumerate(zip(b_segs, c_segs)):
        if nb != nc:
            out['first_difference'] = dict(chunk=None, field=f'final.segments[{k}].count', leaf='',
                                           path=f'final.segments[{k}].count', reason='segment count differs',
                                           b=nb, c=nc)
            return out
        d = _first_diff(f'final.segments[{k}]',
                        jax.tree_util.tree_map(lambda v: np.asarray(v)[:nb], rb),
                        jax.tree_util.tree_map(lambda v: np.asarray(v)[:nc], rc))
        if d is not None:
            out['first_difference'] = dict(chunk=None, **d)
            return out
    out['prefix_only'] = False
    out['verdict'] = 'PASS'
    return out


# ---- the registered condition: the collector arguments equal the registered launch command's ------------------------

def canonical_argv_sha256(argv):
    return hashlib.sha256(json.dumps(list(argv), separators=(',', ':')).encode('utf-8')).hexdigest()


def replace_out_flag(fused_argv, out_value):
    """Return a copy of fused_argv with only the single --out value replaced. Refuses missing or duplicate --out."""
    if not isinstance(fused_argv, (list, tuple)) or not fused_argv or not all(isinstance(x, str) for x in fused_argv):
        raise ValueError('fused_argv must be a non-empty sequence of strings')
    argv = list(fused_argv)
    positions = [i for i, tok in enumerate(argv) if tok == '--out' or tok.startswith('--out=')]
    if len(positions) != 1:
        raise ValueError(f'fused_argv must contain exactly one --out flag, found {len(positions)}')
    idx = positions[0]
    if argv[idx] == '--out':
        if idx + 1 >= len(argv) or argv[idx + 1].startswith('--'):
            raise ValueError('--out flag is missing its value')
        argv[idx + 1] = str(out_value)
    else:
        argv[idx] = f'--out={out_value}'
    return argv


def _value_flag(argv, name, default=None, cast=str):
    value = default
    i = 0
    while i < len(argv):
        item = argv[i]
        if item == name:
            if i + 1 >= len(argv) or argv[i + 1].startswith('--'):
                raise ValueError(f'flag {name!r} in registered argv is missing its value')
            value = cast(argv[i + 1])
            i += 2
            continue
        if item.startswith(name + '='):
            raw = item.split('=', 1)[1]
            if not raw:
                raise ValueError(f'flag {name!r} in registered argv has an empty value')
            value = cast(raw)
        i += 1
    return value


def _bool_flag(argv, name):
    found = False
    for item in argv:
        if item == name:
            found = True
        elif item.startswith(name + '='):
            raise ValueError(f'boolean flag {name!r} does not take a value ({item!r})')
    return found


def expected_init_kwargs(argv):
    """The RefillCollector keyword arguments the registered fused argv determines (v2_fused.py's RefillCollector call):
    lanes, calc_gate, skip_dead_actors, and telemetry when --loop-telemetry is set. Plan-derived values (max_requests,
    rows_per_game, layout_counts) come from the declaration the argv names and are verified present and compared through
    the trainer-side capture record."""
    argv = list(argv)
    out = dict(
        lanes=_value_flag(argv, '--lanes', 2048, int),
        calc_gate=_value_flag(argv, '--v5-calc-live-gate', None, int),
        skip_dead_actors=_bool_flag(argv, '--collector-skip-dead-actors'),
    )
    if _bool_flag(argv, '--loop-telemetry'):
        out['telemetry'] = True
    return out


def _normalize_record_out(rec):
    norm_argv = replace_out_flag(rec['argv'], '<OUT>')
    out = dict(rec)
    out['argv'] = norm_argv
    out['argv_sha256'] = canonical_argv_sha256(norm_argv)
    return out


def check_against_trainer(record, trainer_record, *, allow_out_diff=False):
    """Strict field-by-field equality of a capture record against the trainer's own record.
    Requires all canonical capture fields in both records; never skips missing fields.
    When allow_out_diff=True (for a pre-recorded trainer record whose --out path differs from a fresh attempt dir),
    both records must still have self-consistent argv_sha256 and byte-identical argv tokens after canonicalizing only
    the single --out value."""
    if not isinstance(record, dict) or not isinstance(trainer_record, dict):
        raise ValueError('both record and trainer_record must be dicts')
    for label, rec in (('record', record), ('trainer_record', trainer_record)):
        missing = [k for k in REQUIRED_CAPTURE_FIELDS if k not in rec]
        if missing:
            raise ValueError(f'{label} missing required capture field(s): {missing!r}')
        if not isinstance(rec['argv'], list) or not rec['argv'] or not all(isinstance(t, str) for t in rec['argv']):
            raise ValueError(f'{label} argv must be a non-empty list of strings')
        if rec['argv_sha256'] != canonical_argv_sha256(rec['argv']):
            raise ValueError(f'{label} argv_sha256 does not match its own argv')
    if record.get('init_positional') != 5:
        raise ValueError(f"record init_positional is {record.get('init_positional')!r}; expected 5")
    for list_field in ('init_array_sha256', 'tree_sha256', 'levels'):
        if not isinstance(record[list_field], list) or not record[list_field]:
            raise ValueError(f'record {list_field!r} must be a non-empty list')
    lhs, rhs = (record, trainer_record)
    if allow_out_diff:
        lhs, rhs = _normalize_record_out(record), _normalize_record_out(trainer_record)
    for name in sorted(set(lhs) | set(rhs)):
        if name == 'shard':
            continue
        if lhs.get(name) != rhs.get(name):
            raise ValueError(f"the harness collector differs from the trainer's in {name!r}")
    return True


def validate_trainer_record_ruling(ruling):
    """Validate a launch-owner written ruling stating that a one-GPU run needs no four-rank trainer record.
    Verifies the file exists, is non-empty, and matches its declared sha256 digest."""
    if not isinstance(ruling, dict):
        raise ValueError('trainer_record_ruling must be a dict with path and sha256')
    path_str = ruling.get('path')
    sha = ruling.get('sha256')
    if not isinstance(path_str, str) or not path_str.strip():
        raise ValueError('trainer_record_ruling missing non-empty path')
    if not isinstance(sha, str) or not _HEX64.fullmatch(sha):
        raise ValueError(f'trainer_record_ruling sha256 must be 64 lowercase hex chars, got {sha!r}')
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f'trainer_record_ruling file does not exist: {path}')
    data = path.read_bytes()
    if not data.strip():
        raise ValueError(f'trainer_record_ruling file is empty: {path}')
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha:
        raise ValueError(f'trainer_record_ruling sha256 mismatch: expected {sha}, got {actual}')
    return True


def _validate_plan_kwargs(got):
    for name in REQUIRED_PLAN_KWARGS:
        if name not in got:
            raise ValueError(f'collector argument {name!r} missing from capture record')
    for name in ('max_requests', 'rows_per_game'):
        v = got[name]
        if type(v) is not int or v <= 0:
            raise ValueError(f'collector argument {name!r} must be a positive int, got {v!r}')
    lc = got['layout_counts']
    if not isinstance(lc, (list, tuple)) or not lc:
        raise ValueError(f"collector argument 'layout_counts' must be a non-empty sequence, got {lc!r}")
    for i, x in enumerate(lc):
        if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
            raise ValueError(f"collector argument 'layout_counts[{i}]' must be a finite positive number, got {x!r}")


def check_args(record, registered_argv, trainer_record=None, *, trainer_record_ruling=None,
               collector_module=None, allow_out_diff=False):
    """FAILS (ValueError naming the argument or defect) if:
      - the capture record's argv or argv_sha256 differs from registered_argv;
      - ANY argv-determined or plan-derived RefillCollector kwarg is missing, has wrong type/value, or is unexpected;
      - emit_frames is not False or donate is not True;
      - neither trainer_record nor a verified launch-owner trainer_record_ruling is supplied (mandatory check);
      - trainer_record differs from record in any field (checked both natively and via collector_module when provided)."""
    if not isinstance(record, dict):
        raise ValueError('capture record must be a dict')
    argv = list(registered_argv)
    if not argv or not all(isinstance(t, str) for t in argv):
        raise ValueError('registered_argv must be a non-empty sequence of strings')
    registered_sha = canonical_argv_sha256(argv)
    if record.get('argv_sha256') != registered_sha:
        raise ValueError('the readout was captured from an argv other than the registered launch command')
    if 'argv' in record and list(record['argv']) != argv:
        raise ValueError('record argv tokens differ from the registered launch command')
    got = record.get('init_kwargs')
    if not isinstance(got, dict):
        raise ValueError('capture record missing init_kwargs dict')
    expected = expected_init_kwargs(argv)
    for name, want in expected.items():
        if name not in got:
            raise ValueError(f'collector argument {name!r} missing from capture record; '
                             f'the registered launch command gives {want!r}')
        if type(got[name]) is not type(want) or got[name] != want:
            raise ValueError(f'collector argument {name!r} is {got[name]!r}; '
                             f'the registered launch command gives {want!r}')
    if 'telemetry' not in expected and 'telemetry' in got:
        if got['telemetry'] is not False:
            raise ValueError(f"collector argument 'telemetry' is {got['telemetry']!r}; "
                             'the registered launch command omits --loop-telemetry')
    _validate_plan_kwargs(got)
    extra = sorted(set(got) - ALLOWED_INIT_KWARGS)
    if extra:
        raise ValueError(f'unexpected collector argument(s) in capture record: {extra!r}')
    if record.get('emit_frames') is not False or record.get('donate') is not True:
        raise ValueError('the uninstrumented readout must be the trainer program (emit_frames=False, donate=True)')
    if trainer_record is not None and trainer_record_ruling is not None:
        raise ValueError('pass either trainer_record or trainer_record_ruling, not both')
    if trainer_record is None and trainer_record_ruling is None:
        raise ValueError('mandatory trainer-record check missing: supply trainer_record or a verified '
                         'launch-owner trainer_record_ruling')
    if trainer_record is not None:
        check_against_trainer(record, trainer_record, allow_out_diff=allow_out_diff)
        if collector_module is not None:
            fn = getattr(collector_module, 'check_against_trainer', None)
            if not callable(fn):
                raise ValueError('supplied collector_module lacks callable check_against_trainer')
            if allow_out_diff:
                fn(_normalize_record_out(record), _normalize_record_out(trainer_record))
            else:
                fn(record, trainer_record)
    else:
        validate_trainer_record_ruling(trainer_record_ruling)
    return True
