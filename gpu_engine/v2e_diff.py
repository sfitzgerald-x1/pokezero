"""Differential harness: a JAX oracle module against its CUDA port, bitwise.

Replays captured real engine-step inputs (gpu_engine.v2e_capture shards) and
optional synthetic lanes through both implementations of one module and
compares every output leaf bit for bit, per lane. Reports lane-steps compared,
differing lane-steps per output leaf, and the first differing (leaf, lane);
the first differing lanes' inputs are written as a repro shard. The report
records a digest of the oracle's imported engine sources, so a re-run against
a newer JAX commit is distinguishable.

Modules are registered in MODULES; each maps (state, actions, trackers,
context) to outputs for both sides. Paths are command-line arguments.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from gpu_engine.v2_bench_collector import log, journal, prepare, actor, construct


def oracle_digest():
    """sha256 over every imported gpu_engine module source, excluding the CUDA side and tools."""
    h = hashlib.sha256();names = []
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if not name.startswith('gpu_engine.') or not path or name.startswith(('gpu_engine.v2e_', 'gpu_engine.v2_')):continue
        names.append(name);h.update(name.encode());h.update(Path(path).read_bytes())
    return h.hexdigest(), names


def unsigned(x):
    import jax
    import jax.numpy as j
    if x.dtype == j.bool_:return x
    width = {1: j.uint8, 2: j.uint16, 4: j.uint32}[x.dtype.itemsize]
    return x if x.dtype == width else jax.lax.bitcast_convert_type(x, width)


def lane_differences(a, b):
    """Per output leaf: bool [L] lanes whose bits differ (structure must match)."""
    import jax
    import jax.numpy as j
    pa, ta = jax.tree_util.tree_flatten_with_path(a);pb, tb = jax.tree_util.tree_flatten_with_path(b)
    if ta != tb:raise ValueError(f'output structures differ: {ta} vs {tb}')
    out = {}
    for (path, x), (_, y) in zip(pa, pb):
        if x.shape != y.shape or x.dtype != y.dtype:raise ValueError(f'{jax.tree_util.keystr(path)}: {x.shape}{x.dtype} vs {y.shape}{y.dtype}')
        d = unsigned(x) != unsigned(y)
        out[jax.tree_util.keystr(path)] = j.any(d.reshape(d.shape[0], -1), axis=1) if d.ndim else d[None]
    return out


# ---------------------------------------------------------------------------
# Modules: (jax_fn, cuda_fn) over (state, actions, trackers, context).

def _identity():
    from gpu_engine import v2e_cuda
    return (lambda s, a, t, c: (s, t)), (lambda s, a, t, c: v2e_cuda.roundtrip((s, t))[0])


def _chance():
    """The six compared ChanceInputs fields plus the key advance, and the fifteen deferred streams, all by name. The
    hand-written CUDA chance kernel draws only CUDA_CHANCE_COMPARED and the key advance; CUDA_CHANCE_DEFERRED
    (effect, shed_skin, random_power, residual_ties, multihit, delayed_accuracy, lock_fatigue, item_pick, quick_claw,
    held_extra, crit_third, conversion_type, bounce_accuracy, caller_pick, metronome) is unsupported until CUDA option A
    / design 13 item 6 draws it. Its side reports each deferred stream as CUDA_DEFERRED_SENTINEL, so this module fails
    on those fifteen leaves."""
    import jax
    from gpu_engine import transition, v2e_cuda
    def reference(s, a, t, c):
        x = chance_scope(transition.sample_chance_inputs(s))
        return dict(draws=x.draws, secondary=x.secondary, next_keys=jax.vmap(lambda k: jax.random.split(k, 2))(s.keys)[:, 0],
            phazing=x.phazing, sleep_talk=x.sleep_talk, entry_ties=x.entry_ties, initial_tie=x.initial_tie,
            **{n: getattr(x, n) for n in CUDA_CHANCE_DEFERRED})
    def cuda(s, a, t, c):
        return cuda_chance_tree(v2e_cuda.chance(s.keys, s.replacement_count), s)
    return reference, cuda


# CUDA chance diagnostic scope (round-2 verdict section 5, "§8.2"). The complete ChanceInputs field set is split by
# name into the six streams the hand-written kernel draws, compared bitwise here and in v2e_cuda_check p2, and the
# twelve appended streams it does not draw. The deferred twelve are unsupported: they are never compared as equal and are
# always reported as differing on every lane. No CUDA parity is claimed until the owner, CUDA option A / design 13
# item 6, implements and qualifies them. A ChanceInputs field in neither tuple is refused by name (chance_scope).
# Gen 3 wave 2 (W05 integration, VERDICT-W05-DESIGN Q9): ChanceInputs.multihit (position 10) is deferred by name; the
# kernel is not widened. Gen 3 wave 3: ChanceInputs.delayed_accuracy (W08, position 11) likewise. Gen 3 wave 5:
# ChanceInputs.lock_fatigue (W06, position 12, [B,2], bound 4) likewise. Gen 3 wave 6: ChanceInputs.item_pick (W19,
# position 13, [B,2], bound 60) likewise.
CUDA_CHANCE_COMPARED = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie')
# Gen 3 batch W21: ChanceInputs.quick_claw and held_extra; W18: crit_third; W26: conversion_type; W27: bounce_accuracy; W25: caller_pick, metronome, deferred by name alike.
CUDA_CHANCE_DEFERRED = (
    'effect', 'shed_skin', 'random_power', 'residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick',
    'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome')
CUDA_CHANCE_KEY_ADVANCE = 'next_keys'
CUDA_CHANCE_OUTPUTS = len(CUDA_CHANCE_COMPARED) + 1     # v2e_cuda.chance: the six streams, then the next keys
# Every deferred stream is drawn in [0, bound) with bound > 0, so -1 differs from the reference on every lane.
CUDA_DEFERRED_SENTINEL = -1


def chance_scope_problems(fields):
    """dict(unscoped=fields in neither tuple, missing=declared names absent from `fields`); both empty when exact."""
    fields = tuple(fields);declared = CUDA_CHANCE_COMPARED + CUDA_CHANCE_DEFERRED
    return dict(unscoped=[f for f in fields if f not in declared], missing=[f for f in declared if f not in fields])


def chance_scope(chance):
    """`chance` (a ChanceInputs) unchanged, or ValueError naming every field outside the declared CUDA scope."""
    problems = chance_scope_problems(type(chance)._fields)
    if problems['unscoped'] or problems['missing']:
        raise ValueError(f'ChanceInputs fields outside the CUDA chance scope: {problems}; classify each as compared '
            'or deferred (CUDA option A / design 13 item 6) before any comparison')
    return chance


def cuda_chance_tree(outputs, state):
    """The CUDA side's chance outputs by name: v2e_cuda.chance's six streams and next keys, plus every deferred
    stream filled with CUDA_DEFERRED_SENTINEL in the reference's shape and dtype. Any other number of kernel outputs
    is refused: an extra output cannot be credited to a deferred stream until the scope above names it."""
    import jax
    import jax.numpy as j
    from gpu_engine import transition
    outputs = tuple(outputs)
    if len(outputs) != CUDA_CHANCE_OUTPUTS:
        raise ValueError(f'v2e_cuda.chance returned {len(outputs)} outputs; the declared CUDA chance scope has '
            f'{CUDA_CHANCE_OUTPUTS} ({CUDA_CHANCE_COMPARED} then {CUDA_CHANCE_KEY_ADVANCE}); amend the scope first')
    abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), state)
    shapes = chance_scope(jax.eval_shape(transition.sample_chance_inputs, abstract))
    tree = dict(zip(CUDA_CHANCE_COMPARED + (CUDA_CHANCE_KEY_ADVANCE,), outputs))
    tree.update({n: j.full(getattr(shapes, n).shape, CUDA_DEFERRED_SENTINEL, getattr(shapes, n).dtype)
        for n in CUDA_CHANCE_DEFERRED})
    return tree


def _negative_control():
    """Harness self-check: the CUDA side flips one bit of state.hp at lane 3, seat 1, slot 2."""
    from gpu_engine import v2e_cuda
    def flipped(s, a, t, c):
        s2, t2 = v2e_cuda.roundtrip((s, t))[0]
        return s2._replace(hp=s2.hp.at[3, 1, 2].set(s2.hp[3, 1, 2] ^ 1)), t2
    return (lambda s, a, t, c: (s, t)), flipped


def _observe(ctx):
    from gpu_engine import v2e_gen, v2e_modules
    fn = v2e_modules.observe(ctx['engine_tables'], ctx['observation_tables'])
    state, _, public = ctx['template']
    generated = v2e_gen.compile_function('observe', fn, (state, public), mode=ctx.get('mode') or 'warp')
    log('GENERATED', module='observe', arena_words=generated.module.arena_words, lane_literals=generated.module.lane_literals,
        library=str(generated.path), **generated.module.stats)
    def cuda(s, a, t, c):
        out, err = generated(s, t)
        return out, err
    def reference(s, a, t, c):
        return fn(s, t), j_zero_err()
    return reference, cuda


def _step(ctx):
    from gpu_engine import v2e_gen, v2e_modules
    fn = v2e_modules.step(ctx['engine_tables'], ctx['observation_tables'])
    state, actions, public = ctx['template']
    generated = v2e_gen.compile_function('step', fn, (state, actions, public), mode=ctx.get('mode') or 'thread')
    log('GENERATED', module='step', arena_words=generated.module.arena_words, lane_literals=generated.module.lane_literals,
        library=str(generated.path), **generated.module.stats)
    def cuda(s, a, t, c):
        return generated(s, a, t)
    def reference(s, a, t, c):
        return fn(s, a, t), j_zero_err()
    return reference, cuda


def j_zero_err():
    import jax.numpy as j
    return j.zeros((1,), j.uint32)


MODULES = dict(identity=_identity, chance=_chance, negative_control=_negative_control, observe=_observe, step=_step)
GENERATED = {'observe', 'step'}


# ---------------------------------------------------------------------------

def load_shard(path):
    with np.load(path) as z:
        leaves = [z[k] for k in sorted((k for k in z.files if k[0] == 'l' and k[1:].isdigit()), key=lambda k: int(k[1:]))]
        return leaves, int(z['tick']), int(z['level'])


def run(module, shard_paths, template, context, *, out, workers=8, repro_lanes=16, lanes=0):
    import jax
    jax_fn, cuda_fn = MODULES[module](dict(context, template=template)) if module in GENERATED else MODULES[module]()
    treedef = jax.tree.structure(template)
    jitted = {}
    def call(fn_name, fn, *args):
        key = (fn_name, args[0].hp.shape[0])
        if key not in jitted:jitted[key] = jax.jit(lambda s, a, t: fn(s, a, t, context))
        return jitted[key](*args)
    totals = {};compared = 0;differing = 0;first = None;begin = time.perf_counter()
    def prefetched(paths):
        # Bounded read-ahead: at most `workers` shards in flight.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(load_shard, p) for p in paths[:workers]]
            for i, path in enumerate(paths):
                loaded = pending[i].result();pending[i] = None
                if i + workers < len(paths):pending.append(pool.submit(load_shard, paths[i + workers]))
                yield path, loaded
    if True:
        for path, (leaves, tick, level) in prefetched(list(shard_paths)):
            if lanes:leaves = [x[:lanes] for x in leaves]   # e.g. an odd lane count, to exercise lane-count-dependent addressing
            state, actions, trackers = jax.tree.unflatten(treedef, [jax.numpy.asarray(x) for x in leaves])
            want = call('jax', jax_fn, state, actions, trackers);got = call('cuda', cuda_fn, state, actions, trackers)
            diffs = lane_differences(want, got);n = state.hp.shape[0];compared += n
            any_lane = np.zeros(n, bool)
            for name, d in diffs.items():
                d = np.asarray(d);totals[name] = totals.get(name, 0) + int(d.sum());any_lane |= d if d.shape == any_lane.shape else d.any()
            differing += int(any_lane.sum())
            if any_lane.any() and first is None:
                lane = int(np.flatnonzero(any_lane)[0]);leaf = next(n for n, d in diffs.items() if np.asarray(d).reshape(-1)[min(lane, np.asarray(d).size - 1)])
                first = dict(shard=str(path), tick=tick, lane=lane, leaf=leaf)
                rows = np.flatnonzero(any_lane)[:repro_lanes]
                np.savez_compressed(Path(out) / f'repro-{module}.npz', lanes=rows, **{f'l{i:03d}': x[rows] for i, x in enumerate(leaves)})
                log('FIRST_DIFFERENCE', module=module, **first)
    seconds = time.perf_counter() - begin
    return dict(module=module, shards=len(shard_paths), lane_steps=compared, lane_steps_differing=differing,
        equal=compared > 0 and bool(totals) and differing == 0, differing_by_leaf={k: v for k, v in totals.items() if v}, output_leaves=len(totals),
        first_difference=first, seconds=seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modules', nargs='+', choices=tuple(MODULES))
    parser.add_argument('--config', required=True)
    parser.add_argument('--reference-run', required=True)
    parser.add_argument('--shards', required=True, help='directory of capture shards')
    parser.add_argument('--out', default=os.environ.get('V2_OUT'))
    parser.add_argument('--arm', default='B', choices=('A', 'B'))
    parser.add_argument('--limit', type=int, default=0, help='first N shards (0: all)')
    parser.add_argument('--build-dir', default=None)
    parser.add_argument('--mode', default=None, choices=('warp', 'thread'), help='generator backend (default per module)')
    parser.add_argument('--lanes', type=int, default=0, help='replay only the first N lanes of each shard (0: all)')
    args = parser.parse_args(argv)
    if args.lanes < 0:parser.error('--lanes must be positive (or 0 for all lanes)')
    out = Path(args.out);out.mkdir(parents=True, exist_ok=True)
    import jax
    import jax.numpy as j
    from gpu_engine import v2e_cuda
    from gpu_engine.v2e_capture import leaf_paths
    v2e_cuda.load(args.build_dir)
    events = journal(args.reference_run);context = prepare(args)
    snapshot, params, _ = actor(args, context['plan'], events)
    backend, roster, _ = construct(context, snapshot, events, games=2048)
    first = lambda tree: jax.tree.map(lambda x: x[:1], tree)
    template = (first(roster.device.state), j.zeros((1, 2), j.int32), first(roster.device.public))
    capture = json.loads(Path(args.shards).parent.joinpath('capture.json').read_text())
    if capture['paths'] != leaf_paths(template):raise ValueError('capture leaf paths differ from the oracle pytrees')
    shards = sorted(Path(args.shards).glob('shard-*.npz'))
    if args.limit:shards = shards[:args.limit]
    if not shards:raise SystemExit(f'no capture shards under {args.shards}')
    if not args.limit and capture.get('shards') is not None and len(shards) != capture['shards']:
        raise SystemExit(f"{len(shards)} shards under {args.shards}, capture.json records {capture['shards']}")
    digest, modules = oracle_digest()
    ctx = dict(engine_tables=context['prepared'].engine_tables, observation_tables=context['prepared'].observation_tables, mode=args.mode)
    report = dict(oracle_digest=digest, oracle_modules=len(modules), source_commit=os.environ.get('V2_SOURCE_COMMIT'),
        capture_commit=capture.get('source_commit'), cuda_library=str(v2e_cuda._loaded['path']), results=[])
    for module in args.modules:
        result = run(module, shards, template, ctx, out=out, lanes=args.lanes);result.update(mode=args.mode, lanes=args.lanes or None)
        report['results'].append(result);log('DIFF', **result)
        (out / 'diff.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
    log('DONE', equal=all(r['equal'] for r in report['results']))
    return 0 if all(r['equal'] for r in report['results']) else 1


if __name__ == '__main__':raise SystemExit(main())
