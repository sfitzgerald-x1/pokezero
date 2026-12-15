"""Identity harness, sections 1-2 of the L3 identity specification: the two functions `v2_collector._make_tick` returns
(tick and refill), lowered on a literal witness's exact input signature at L3 and at L4, compared by normalized lowered
text, canonical IR and persistent compilation-cache key. Lowering only: nothing is compiled or executed.

Driven through the runner (same readers, roster and forced-action instrumentation as a witness execution):
  L3:  A2_IDENTITY_L3=<out dir>   the runner reaches its first collector step on the L3 tree (no admission there), the
       harness takes the concrete arguments of that step as the signature, lowers tick and refill, writes
       signature.pkl and identity.json, and exits 0.
  L4:  A2_IDENTITY_L4=<out dir> A2_IDENTITY_SIGNATURE=<L3 signature.pkl>   the runner reaches CollectorLane.start on
       the L4 tree; before any collector is built the harness lowers the L4 tick and refill on the L3 signature,
       writes identity.json, then attempts the production RefillCollector on the literal tables and records its
       refusal (the negative control; the guard is not bypassed and no collector instance is used), and exits.
A2_IDENTITY_COMPARE=<L3 identity.json> <L4 identity.json> (python -m gpu_engine.a2_l3_identity compare A B) prints the
per-specialization verdict.
"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
INSTRUMENTATION = ('gpu_engine/observation_parity_gate.py', 'gpu_engine/trace_memo.py', 'gpu_engine/table_gate.py',
                   'gpu_engine/v2_collector.py', 'gpu_engine/v5_device_rollout.py', 'gpu_engine/transition.py',
                   'gpu_engine/engine_device_observation.py', 'gpu_engine/a2_l3_identity.py')
_LOC = re.compile(r'\s*loc\([^()]*(?:\([^()]*\)[^()]*)*\)')


def _sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def normalized_text(lowered):
    """The lowered StableHLO text with location metadata stripped."""
    text = lowered.as_text()
    lines = [_LOC.sub('', line) for line in text.splitlines() if not line.startswith('#loc')]
    return '\n'.join(lines)


def identity_of(lowered):
    """normalized-text sha256, canonical-IR sha256 and the persistent cache key under the EFFECTIVE compile options:
    the key is taken from JAX's own compile path for this lowered object's actual .compile() call, stopped at the key."""
    from . import table_gate
    key, ir_sha = table_gate.stop_at_cache_key(lambda: lowered.compile())
    return dict(text_sha256=_sha(normalized_text(lowered)), canonical_ir_sha256=ir_sha, cache_key=key)


def file_digests(paths):
    return {p: (_sha((ROOT / p).read_bytes()) if (ROOT / p).exists() else None) for p in paths}


def payload_digests(readers):
    """The full literal source payload and the compiled table digests (not the abbreviated identifier)."""
    from .a2_digest import tree_digest
    source = readers.source
    return dict(source_hash=getattr(getattr(source, 'metadata', None), 'source_hash', None),
                source_payload_sha256=_sha(pickle.dumps(source, protocol=4)),
                engine_tables_sha256=tree_digest(readers.engine), observation_tables_sha256=tree_digest(readers.tables),
                law_prior_sha256=getattr(readers, 'law_prior_sha256', None))


def make_functions(lane, roster):
    """tick and refill exactly as RefillCollector._tick builds them for this runner's configuration (lanes=1,
    shrink_factor=2, min_lanes=1, level 0 = the refill level, the forced actor's single calculator-free actor)."""
    v2, rd = lane.v2, lane.readers
    layout = v2.lane_layout([max(1, int(round(x))) for x in roster.counts], 1)
    levels = tuple(v2.make_level(x, roster.groups, refill=i == 0)
                   for i, x in enumerate(v2.shrink_levels(layout, factor=2, min_lanes=1)))
    tick, refill = v2._make_tick(rd.engine, rd.tables, rd.model_config, rd.labels, roster.bindings, levels[0],
                                 max_requests=lane.max_requests, emit_frames=True, telemetry=False, calc_gate=None,
                                 calc_shared=True, skip_dead_actors=False, skip_diagnostics=False)
    statics = dict(layout=[list(map(int, getattr(l, 'layout', ()))) for l in levels], lanes=[int(l.lanes) for l in levels],
                   max_requests=int(lane.max_requests), emit_frames=True, telemetry=False, calc_gate=None,
                   calc_shared=True, skip_dead_actors=False, skip_diagnostics=False, chunk_steps=1, donate=False)
    return tick, refill, levels, statics


def lower_pair(lane, roster, signature):
    import jax
    from . import observation_parity_gate as G, trace_memo
    tick, refill, levels, statics = make_functions(lane, roster)
    out = {}
    with G.forced_actor():
        memo = trace_memo.Session()
        with memo:
            lowered_tick = jax.jit(tick).lower(*signature['tick'])
        with memo:
            lowered_refill = jax.jit(refill).lower(*signature['refill'])
        memo.close()
        out['tick'] = identity_of(lowered_tick)
        out['refill'] = identity_of(lowered_refill)
    return out, statics


def _abstract(tree):
    import jax
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(getattr(x, 'shape', ()), getattr(x, 'dtype', None)), tree)


def write(out_dir, name, value):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + '\n')
    print('IDENTITY', name, json.dumps(value, sort_keys=True, default=str)[:4000], flush=True)


def capture_l3(lane, policy_actions, chance):
    """At L3, at the first collector step: the concrete arguments are the signature."""
    import jax
    out = Path(os.environ['A2_IDENTITY_L3'])
    params = lane.params(policy_actions, chance)
    available = jax.numpy.ones(lane.collector.levels[0].lanes, bool)
    signature = dict(tick=_abstract((lane.lanes, lane.book, lane.rows, lane.roster.device, params)),
                     refill=_abstract((lane.lanes, lane.book, lane.roster.device, available)))
    out.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(signature, protocol=4)
    (out / 'signature.pkl').write_bytes(blob)
    lowered, statics = lower_pair(lane, lane.roster, signature)
    write(out, 'identity.json', dict(tree='L3', chance='taped' if chance is not None else 'untaped',
                                     mechanics_guard_imported='gpu_engine.mechanics_guard' in sys.modules,
                                     signature_sha256=_sha(blob), statics=statics, functions=lowered,
                                     payload=payload_digests(lane.readers), files=file_digests(INSTRUMENTATION),
                                     jax=jax.__version__, backend=jax.default_backend(),
                                     devices=[str(d) for d in jax.devices()]))
    sys.exit(0)


def capture_l4(lane, roster):
    """At L4, before any collector is built: lower on the L3 signature, then record the production refusal."""
    import jax
    out = Path(os.environ['A2_IDENTITY_L4'])
    blob = Path(os.environ['A2_IDENTITY_SIGNATURE']).read_bytes()
    signature = pickle.loads(blob)
    lowered, statics = lower_pair(lane, roster, signature)
    refusal = None
    try:
        rd = lane.readers
        lane.v2.RefillCollector(rd.engine, rd.tables, rd.model_config, rd.labels, roster, lanes=1,
                                max_requests=lane.max_requests, chunk_steps=1, shrink_factor=2, min_lanes=1,
                                rows_per_game=2 * lane.max_requests + 8, emit_frames=True, donate=False)
        refusal = dict(refused=False)
    except Exception as error:      # noqa: BLE001 - the expected refusal, recorded exactly
        message = str(error)
        refusal = dict(refused=True, type=f'{type(error).__module__}.{type(error).__name__}', message=message[:600],
                       ordinary_table_admission='lacks ordinary December admission' in message)
    write(out, 'identity.json', dict(tree='L4', signature_sha256=_sha(blob), statics=statics, functions=lowered,
                                     payload=payload_digests(lane.readers), files=file_digests(INSTRUMENTATION),
                                     l4_literal_refusal=refusal, jax=jax.__version__, backend=jax.default_backend(),
                                     devices=[str(d) for d in jax.devices()]))
    sys.exit(0)


def compare(a_path, b_path):
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    verdict = {}
    for fn in ('tick', 'refill'):
        same = {k: a['functions'][fn][k] == b['functions'][fn][k] for k in ('text_sha256', 'canonical_ir_sha256',
                                                                           'cache_key')}
        verdict[fn] = dict(same, identical=all(same.values()))
    checks = dict(signature=a['signature_sha256'] == b['signature_sha256'], statics=a['statics'] == b['statics'],
                  payload=a['payload'] == b['payload'], toolchain=(a['jax'], a['backend']) == (b['jax'], b['backend']),
                  refusal=bool((b.get('l4_literal_refusal') or {}).get('ordinary_table_admission')))
    ok = all(v['identical'] for v in verdict.values()) and all(checks.values())
    result = dict(functions=verdict, checks=checks, verdict='IDENTICAL' if ok else 'NOT IDENTICAL',
                  files_changed=sorted(k for k in a['files'] if a['files'][k] != b['files'].get(k)),
                  wording='executed at L3, with numerical identity shown at L4 (compositional evidence for the wrappers)')
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0 if ok else 6


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'compare':
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    raise SystemExit(__doc__)
