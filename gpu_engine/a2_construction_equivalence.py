"""Two-construction equivalence of the wire reader W (offline, CPU).

W is built two ways from the SAME catalog, compiled encoder functions and public29 append (one
device_protocol_reference.Factory per run):
  backend  Factory.backend_game -> BackendReference: the production owning backend (live_protocol_actor.JaxBackend):
           its own ingest (request segmentation, terminal lifecycle) and its own encode.
  adapter  Factory.game -> Reference: the recorded adapter driven directly (recorded_encoder_runner.JaxRecordedAdapter).
Both are fed, from EMPTY history, the owner streams a parity run persisted (boundaries.jsonl[.gz]: per boundary and
seat the owner-channel lines since the previous boundary and the simulator's request), exactly as the runner fed W
online: the channel under the runner's frozen removal (observation_parity_gate.project_channel), then the seat's
'|request|' line when it has a request; a view at every requested boundary. At every coordinate (unit, step, seat)
the two must agree byte for byte: every view array (dtype, shape, bytes), the admission, the refusal (kind, column,
reason) and its stickiness, and the lifecycle (prefix sha256, request count, raw line counts per kind). The result
lists every coordinate compared and every difference, and one leg per unit {case|pair, boundaries_compared,
views_compared, differing_coordinates, terminal_lines, verdict}; a leg PASSes only with no difference and at least one
view. Both constructions use the run's full declared source and K1 prior (prepare_readers' real-source path), witness
streams included. Also compared after every feed: the owning fold's public state (the observation-relevant carry,
a2_digest.tree_digest).

The Factory refuses a second construction at the same (owner, stream) or (owner, battle) address; the adapter twin is
therefore built at the backend's address after that address is released from the Factory's ledger (recorded as
`address_released` in the result). Fault runs (a pre-tick carry edit) are out of scope: the tool refuses them.
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import a2_records as R

SCHEMA = 'pokezero.a2.w_equivalence.v1'
VIEW_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
               'switch_targets')


def read_boundaries(run_dir):
    """{unit: [boundary dict, ... in step order]} from a run's boundaries.jsonl(.gz)."""
    run_dir = Path(run_dir)
    path = run_dir / 'boundaries.jsonl.gz'
    opener = (lambda: gzip.open(path, 'rt', encoding='utf-8')) if path.exists() else \
        (lambda: (run_dir / 'boundaries.jsonl').open(encoding='utf-8'))
    units = defaultdict(list)
    with opener() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                units[row['case']].append(row)
    for rows in units.values():
        rows.sort(key=lambda r: int(r['step']))
    return dict(units)


def expected_units(run_dir):
    """The units the run itself completed: run.json's witnesses and every pairs.jsonl pair ('pair:<p>'). The legs must
    cover exactly these, so the case list comes from the run, never a hand list."""
    run_dir = Path(run_dir)
    units = set()
    if (run_dir / 'run.json').exists():
        units.update(json.loads((run_dir / 'run.json').read_text()).get('witnesses') or ())
    if (run_dir / 'pairs.jsonl').exists():
        for line in (run_dir / 'pairs.jsonl').read_text().splitlines():
            if line.strip():
                units.add(f"pair:{json.loads(line)['pair']}")
    return units


def _array_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return dict(kind='shape', backend=[str(a.dtype), list(a.shape)], adapter=[str(b.dtype), list(b.shape)])
    if a.tobytes() == b.tobytes():
        return None
    flat = np.flatnonzero(a.reshape(-1).view(np.uint8) != b.reshape(-1).view(np.uint8)) // max(a.dtype.itemsize, 1)
    first = int(flat[0]) if len(flat) else 0
    return dict(kind='value', first_index=[int(x) for x in np.unravel_index(first, a.shape)] if a.shape else [],
                count=int(len(np.unique(flat))))


def compare_views(backend, adapter):
    """Differences between the two constructions' (arrays, refusal) at one coordinate: [] when byte-identical."""
    (va, ra), (vb, rb) = backend, adapter
    diffs = []
    if (va is None) != (vb is None):
        diffs.append(dict(field='view', kind='presence', backend=va is not None, adapter=vb is not None))
    elif va is not None:
        for name in VIEW_FIELDS + ('admitted',):
            d = _array_diff(va[name], vb[name])
            if d is not None:
                diffs.append(dict(field=name, **d))
    if ra != rb:
        diffs.append(dict(field='refusal', kind='value', backend=ra, adapter=rb))
    return diffs


def lifecycle(ref):
    meta = ref.metadata()
    return dict(prefix_sha256=meta['prefix_sha256'], request_count=meta['request_count'],
                raw_line_counts=dict(sorted(meta['raw_line_counts'].items())), refusal=meta['refusal'])


def _carry(ref):
    """Digest of the observation-relevant carry: the owning fold's public state (a2_digest.tree_digest), None once
    refused."""
    from .a2_digest import tree_digest
    if ref.refusal is not None:
        return None
    return tree_digest(ref.adapter.state)


def _address(unit, seat):
    battle = f'{unit}/p{seat + 1}'
    return battle, (int(hashlib.sha256(battle.encode()).hexdigest()[:8], 16) & 0x7fffffff) or 1


def _pair(factory, unit, seat):
    """(backend construction, adapter construction) at one owning address."""
    battle, stream = _address(unit, seat)
    backend = factory.backend_game(owner_side=seat, stream_id=stream, battle_id=battle)
    factory.streams.discard((seat, stream))
    factory.battles.discard((seat, battle))
    adapter = factory.game(owner_side=seat, stream_id=stream, battle_id=battle)
    return backend, adapter


def compare_unit(factory, unit, boundaries, removed=None):
    """Drive both constructions over one unit's persisted boundaries; returns (coordinates, differences, the
    backend's terminal line per seat)."""
    from .observation_parity_gate import project_channel
    removed = Counter() if removed is None else removed
    coordinates, differences = [], []
    refs = [_pair(factory, unit, seat) for seat in (0, 1)]
    for b in boundaries:
        step, requests, lines = int(b['step']), b['requests'], b['owner_lines']
        for seat in (0, 1):
            backend, adapter = refs[seat]
            public = project_channel(list(lines[seat]), removed)
            request = requests[seat]
            fed = public + ([] if request is None else ['|request|' + json.dumps(request)])
            fb, fa = backend.feed(fed), adapter.feed(fed)
            diffs = [] if fb == fa else [dict(field='feed_refusal', kind='value', backend=fb, adapter=fa)]
            requested = R.sim_seat(request)[0]
            viewed = False
            if requested and fb is None and fa is None:
                diffs += compare_views(backend.view(), adapter.view())
                viewed = True
            la, lb = lifecycle(backend), lifecycle(adapter)
            if la != lb:
                diffs.append(dict(field='lifecycle', kind='value', backend=la, adapter=lb))
            ca, cb = _carry(backend), _carry(adapter)
            if ca != cb:
                diffs.append(dict(field='carry', kind='value', backend=ca, adapter=cb))
            coordinates.append(dict(unit=unit, step=step, seat=seat, fed=len(fed), viewed=viewed))
            if diffs:
                differences.append(dict(unit=unit, step=step, seat=seat, diffs=diffs))
    terminal = [refs[seat][0].terminal_line for seat in (0, 1)]
    return coordinates, differences, terminal


def run(readers, units, *, only=None, expected=None):
    """Compare every unit (or those in `only`) with one Factory per run (readers.factory). Returns the result dict."""
    coordinates, differences, legs = [], [], []
    removed = Counter()
    for unit in sorted(units):
        if only is not None and unit not in only:
            continue
        c, d, terminal = compare_unit(readers.factory, unit, units[unit], removed)
        coordinates += c
        differences += d
        views = sum(1 for x in c if x['viewed'])
        legs.append({('pair' if unit.startswith('pair:') else 'case'): unit, 'boundaries_compared': len(units[unit]),
                     'views_compared': views, 'differing_coordinates': len(d), 'terminal_lines': terminal,
                     'verdict': 'PASS' if views and not d else 'FAIL'})
    views = sum(1 for c in coordinates if c['viewed'])
    compared = {c['unit'] for c in coordinates}
    coverage = None
    if expected is not None:
        coverage = dict(expected=len(expected), compared=len(compared & set(expected)),
                        missing=sorted(set(expected) - compared), extra=sorted(compared - set(expected)))
    complete = coverage is None or not coverage['missing']
    return dict(schema=SCHEMA, legs=legs, coverage=coverage, units=len({c['unit'] for c in coordinates}), coordinates=len(coordinates),
                views=views, differing_coordinates=len(differences), differences=differences[:200],
                removed_line_kinds=dict(removed), address_released=True,
                verdict='PASS' if views and not differences and complete and all(
                    leg['verdict'] == 'PASS' for leg in legs) else 'FAIL',
                coordinates_sha256=hashlib.sha256(json.dumps(coordinates, sort_keys=True).encode()).hexdigest())


def main(argv=None):
    from . import observation_parity_gate as G
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True, help="a clean parity run's output directory (boundaries.jsonl[.gz])")
    p.add_argument('--pool', required=True)
    p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', required=True)
    p.add_argument('--recipe', required=True)
    p.add_argument('--unit', action='append', default=None, help='compare only these units')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    import jax
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    run_json = Path(a.run_dir) / 'run.json'
    if run_json.exists():
        doc = json.loads(run_json.read_text())
        if doc.get('fault') or doc.get('kind') not in (None, 'clean'):
            raise SystemExit(f"refused: a {doc.get('kind')} run (fault {doc.get('fault')}) edits W's carry")
    with np.load(a.pool, allow_pickle=False) as z:
        metadata = json.loads(z['metadata_utf8'].tobytes())
    recipe = G.load_recipe(a.recipe)
    # Both constructions on the run's full declared source and its K1 prior (witness streams included): the bridge
    # readers, never a witness literal source.
    readers = G.prepare_readers(a.showdown_root, a.node, metadata, recipe)
    if readers.law_prior is not None:
        raise SystemExit('refused: the equivalence legs run on the declared source and K1, not a literal prior')
    result = run(readers, read_boundaries(a.run_dir), only=set(a.unit) if a.unit else None,
                 expected=None if a.unit else expected_units(a.run_dir))
    result.update(run_dir_name=Path(a.run_dir).name, recipe_sha256=recipe['recipe_sha256'],
                  source_binding=readers.source_binding)
    Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: result[k] for k in ('verdict', 'units', 'coordinates', 'views', 'differing_coordinates')}))
    return 0 if result['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
