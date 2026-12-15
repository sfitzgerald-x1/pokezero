"""Two-construction equivalence of the wire reader W to counted standard (offline, CPU).

W is built two ways from the SAME full declared set source (sets-24c80eef), K1 law prior (50831535...), compiled
catalog, compiled encoder functions, and public29 append (one device_protocol_reference.Factory per run):
  production  Factory.backend_game -> BackendReference over live_protocol_actor.JaxBackend:
              its own ingest (request segmentation, terminal lifecycle) and its own encode.
  lower       a2_lower_w.lower_game -> LowerReference over recorded_encoder_runner.JaxRecordedAdapter
              (contract-free segmented lower adapter, no JaxBackend and no ActorContract).

Counted-standard checks enforced on every run (exact finding codes defined in gpu_engine.a2_counted_w.CODES):
  - Full declared source + K1 prior attestation (EQ_NOT_DECLARED_K1); literal priors and fault runs are refused.
  - Exact step coverage per unit against the run's sealed units.jsonl and rows.jsonl: every step 0..request_steps
    must appear exactly once; no middle boundary may vanish (EQ_MISSING_BOUNDARY, EQ_EXTRA_BOUNDARY,
    EQ_DUPLICATE_BOUNDARY, EQ_ROW_COVERAGE, EQ_MISSING_UNIT, EQ_EXTRA_UNIT).
  - Refusals are NEVER counted as viewed (viewed=True requires non-refused, non-null, admitted views from BOTH
    constructions; clean declared units refuse any refusal with EQ_UNEXPECTED_REFUSAL, and refusal disagreements
    emit EQ_REFUSAL_MISMATCH).
  - Byte equality of every output array (numeric_features, categorical_ids, token_type_ids, attention_mask,
    legal_action_mask, switch_targets), admitted validity, view digest (EQ_VIEW_DIFF), and replayed production W
    agreement with rows.jsonl readers.W.sha256 (EQ_RUN_DIGEST_MISMATCH).
  - Observation-relevant carry equality after every boundary: fold state leaves/bytes, wire host state, and law
    fold inputs (EQ_CARRY_DIFF).
  - Matching request segmentation, request positions, ownership, refusal, and terminal lifecycle at every boundary
    (EQ_SEGMENTATION_MISMATCH, EQ_OWNERSHIP_MISMATCH, EQ_REFUSAL_MISMATCH, EQ_TERMINAL_MISMATCH,
    EQ_LIFECYCLE_MISMATCH).

Output: a sealed directory (`w_equivalence.json`, `coordinates.jsonl`, `seal.json` via `a2_counted_w.seal_equivalence`)
that the A2 evaluator binds by digest and independently re-verifies with `a2_counted_w.verify_equivalence`.
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import a2_counted_w as CW
from . import a2_records as R
from . import a2_schema as S

SCHEMA = CW.SCHEMA_EQUIVALENCE
VIEW_FIELDS = S.VIEW_FIELDS


def _lines(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return fh.read().splitlines()


def read_boundaries(run_dir):
    """({unit: {step: boundary}}, duplicates [(unit, step)], boundaries_sha256) from boundaries.jsonl[.gz]."""
    run_dir = Path(run_dir)
    path = run_dir / 'boundaries.jsonl.gz'
    if not path.exists():
        path = run_dir / 'boundaries.jsonl'
    raw_bytes = path.read_bytes()
    bsha = hashlib.sha256(raw_bytes).hexdigest()
    units = defaultdict(dict)
    duplicates = []
    for line in _lines(path):
        if not line.strip():
            continue
        row = S.loads(line)
        unit, step = row['case'], int(row['step'])
        if step in units[unit]:
            duplicates.append((unit, step))
        else:
            units[unit][step] = row
    return dict(units), duplicates, bsha


def expected_units(run_dir):
    """The units the run itself completed: units.jsonl if present, else run.json's witnesses and pairs.jsonl."""
    run_dir = Path(run_dir)
    units_path = run_dir / 'units.jsonl'
    if units_path.exists():
        return {u['unit'] for u in S.read(_lines(units_path), 'unit')}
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
            if (name in va) != (name in vb):
                diffs.append(dict(field=name, kind='presence', backend=name in va, adapter=name in vb))
                continue
            if name == 'admitted':
                if bool(va[name]) != bool(vb[name]):
                    diffs.append(dict(field='admitted', kind='value', backend=bool(va[name]), adapter=bool(vb[name])))
                continue
            d = _array_diff(va[name], vb[name])
            if d is not None:
                diffs.append(dict(field=name, **d))
    if ra != rb:
        diffs.append(dict(field='refusal', kind='value', backend=ra, adapter=rb))
    return diffs


def _host_wire_summary(adapter):
    host = getattr(adapter, 'host', None)
    if host is None:
        return None
    known = getattr(host, 'known_idents', None)
    known_items = None if known is None else sorted(
        (str(k), repr(v)) for k, v in known.items()) if isinstance(known, dict) else repr(known)
    return dict(
        next_sequence=getattr(host, 'next_sequence', None),
        turn=getattr(host, 'turn', None),
        phase=repr(getattr(host, 'phase', None)),
        live=getattr(host, 'live', None),
        active=getattr(host, 'active', None),
        deferred_activation=getattr(host, 'deferred_activation', None),
        pending_baton=getattr(host, 'pending_baton', None),
        known_idents=known_items,
    )


def _tree_leaves_list(tree):
    if tree is None:
        return []
    try:
        import jax
        return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]
    except Exception:
        if isinstance(tree, dict):
            out = []
            for k in sorted(tree):
                out.extend(_tree_leaves_list(tree[k]))
            return out
        if isinstance(tree, (list, tuple)):
            out = []
            for x in tree:
                out.extend(_tree_leaves_list(x))
            return out
        return [np.asarray(tree)]


def _carry_digest(ref):
    """Canonical sha256 of observation-relevant carry: owning fold state leaves (dtype/shape/bytes), host wire state,
    and host law fold inputs when present. Returns None only if adapter state is None."""
    adapter = getattr(ref, 'adapter', None)
    state = None if adapter is None else getattr(adapter, 'state', None)
    if state is None:
        return None
    h = hashlib.sha256()
    for arr in _tree_leaves_list(state):
        arr = np.ascontiguousarray(arr)
        h.update(f'state|{arr.dtype.str}|{arr.shape}|'.encode())
        h.update(arr.tobytes())
    host_summary = _host_wire_summary(adapter)
    if host_summary is not None:
        h.update(b'host|')
        h.update(json.dumps(host_summary, sort_keys=True, default=str).encode())
    law_inputs = getattr(adapter, 'last_law_inputs', None)
    if law_inputs is not None:
        for arr in _tree_leaves_list(law_inputs):
            arr = np.ascontiguousarray(arr)
            h.update(f'law|{arr.dtype.str}|{arr.shape}|'.encode())
            h.update(arr.tobytes())
    for attr in ('_own_log', '_law_log'):
        log = getattr(adapter, attr, None)
        if log is not None:
            h.update(f'{attr}|{len(log)}|'.encode())
            for line in log:
                h.update((str(line) + '\n').encode())
    return h.hexdigest()


def _compare_carry(backend, lower):
    """Return (backend_sha, lower_sha, detail_or_None) comparing observation-relevant carry byte-for-byte."""
    ba = getattr(backend, 'adapter', None)
    la = getattr(lower, 'adapter', None)
    bs = None if ba is None else getattr(ba, 'state', None)
    ls = None if la is None else getattr(la, 'state', None)
    ca, cb = _carry_digest(backend), _carry_digest(lower)
    if ca != cb:
        return ca, cb, f'carry digest mismatch: backend={ca}, lower={cb}'
    leaves_a, leaves_b = _tree_leaves_list(bs), _tree_leaves_list(ls)
    if len(leaves_a) != len(leaves_b):
        return ca, cb, f'carry leaf count mismatch: backend={len(leaves_a)}, lower={len(leaves_b)}'
    for i, (xa, xb) in enumerate(zip(leaves_a, leaves_b)):
        d = _array_diff(xa, xb)
        if d is not None:
            return ca, cb, f'carry leaf[{i}] diff: {d}'
    if _host_wire_summary(ba) != _host_wire_summary(la):
        return ca, cb, 'host wire state differs'
    return ca, cb, None


def _held_public_line(ref):
    prop = getattr(ref, 'held_public_line', None)
    if isinstance(prop, bool):
        return prop
    backend = getattr(ref, 'backend', None)
    if backend is not None and hasattr(backend, 'held_public_line'):
        return bool(backend.held_public_line)
    adapter = getattr(ref, 'adapter', None)
    host = None if adapter is None else getattr(adapter, 'host', None)
    return getattr(host, 'deferred_activation', None) is not None


@contextmanager
def _observe_feed_segments(ref):
    """Observe non-empty public segment lengths passed to `ref.adapter.feed(...)` during one `ref.feed(...)` call."""
    segs = []
    adapter = getattr(ref, 'adapter', None)
    orig = None if adapter is None else getattr(adapter, 'feed', None)
    if callable(orig):
        def wrapped(lines, *args, **kwargs):
            if len(lines):
                segs.append(len(lines))
            return orig(lines, *args, **kwargs)
        adapter.feed = wrapped
    try:
        yield segs
    finally:
        if callable(orig):
            adapter.feed = orig


class _StreamTracker:
    """Uniform lifecycle tracker around either BackendReference or LowerReference."""

    def __init__(self, ref):
        self.ref = ref
        self.lines = 0
        self.request_positions = []
        self.last_segments = []
        self.total_segments = 0

    def feed(self, fed):
        refused_before = self.ref.refusal is not None
        adapter = getattr(self.ref, 'adapter', None)
        has_adapter_feed = callable(None if adapter is None else getattr(adapter, 'feed', None))
        with _observe_feed_segments(self.ref) as observed:
            res = self.ref.feed(fed)
        if not refused_before:
            for line in fed:
                if line.startswith('|request|'):
                    self.request_positions.append(self.lines)
                self.lines += 1
        meta = self.ref.metadata()
        if has_adapter_feed:
            self.last_segments = [int(x) for x in observed]
            self.total_segments += len(self.last_segments)
        elif isinstance(meta.get('segments'), list):
            self.last_segments = [int(x) for x in meta['segments']]
            self.total_segments = int(meta.get('total_segments', self.total_segments + len(self.last_segments)))
        else:
            self.last_segments = [int(x) for x in observed]
            self.total_segments += len(self.last_segments)
        return res

    def lifecycle(self):
        meta = self.ref.metadata()
        prefix = meta['prefix_sha256']
        if not isinstance(prefix, str) or len(prefix) != 64 or any(c not in '0123456789abcdef' for c in prefix):
            # Stand-in test doubles may return non-sha strings; normalize deterministically for schema validation.
            prefix = hashlib.sha256(str(prefix).encode('utf-8')).hexdigest()
        req_pos = meta.get('request_positions')
        if req_pos is None:
            req_pos = list(self.request_positions)
        else:
            req_pos = [int(x) for x in req_pos]
        lines = int(meta.get('lines', self.lines))
        return dict(
            prefix_sha256=prefix,
            lines=lines,
            request_count=int(meta['request_count']),
            request_positions=req_pos,
            raw_line_counts={str(k): int(v) for k, v in sorted(meta['raw_line_counts'].items())},
            terminal_line=getattr(self.ref, 'terminal_line', meta.get('terminal_line')),
            held_public_line=bool(_held_public_line(self.ref)),
            segments=list(self.last_segments),
            total_segments=int(self.total_segments),
            refusal=None if meta['refusal'] is None else json.loads(json.dumps(meta['refusal'], default=str)),
        )


def lifecycle(ref):
    meta = ref.metadata()
    return dict(prefix_sha256=meta['prefix_sha256'], request_count=meta['request_count'],
                raw_line_counts=dict(sorted(meta['raw_line_counts'].items())),
                terminal_line=getattr(ref, 'terminal_line', meta.get('terminal_line')),
                held_public_line=bool(_held_public_line(ref)),
                refusal=meta['refusal'])


def _address(unit, seat):
    battle = f'{unit}/p{seat + 1}'
    return battle, (int(hashlib.sha256(battle.encode()).hexdigest()[:8], 16) & 0x7fffffff) or 1


def build_lower_game(factory, *, owner_side, stream_id, battle_id, lower_builder=None, allow_legacy_lower=False):
    """Build the lower JaxRecordedAdapter twin on the SAME factory (same catalog, functions, append, law_prior).

    Uses H-beta's contract-free per-request `gpu_engine.a2_lower_w.lower_game` by default (never duplicating
    segmentation). `lower_builder` allows tests or callers to supply a stub matching that exact signature.
    `allow_legacy_lower=True` permits fallback to `factory.game(...)` only before `a2_lower_w` is integrated.
    """
    if lower_builder is not None:
        return lower_builder(factory, owner_side=owner_side, stream_id=stream_id, battle_id=battle_id)
    try:
        from . import a2_lower_w
        return a2_lower_w.lower_game(factory, owner_side=owner_side, stream_id=stream_id, battle_id=battle_id)
    except ImportError:
        if allow_legacy_lower:
            return factory.game(owner_side=owner_side, stream_id=stream_id, battle_id=battle_id)
        raise ImportError(
            'gpu_engine.a2_lower_w.lower_game is required for counted W-construction equivalence '
            '(pass --allow-legacy-lower only for pre-integration nonterminal smoke runs)'
        )


def _pair(factory, unit, seat, *, lower_builder=None, allow_legacy_lower=False):
    """(production BackendReference tracker, lower LowerReference tracker) at one owning address."""
    battle, stream = _address(unit, seat)
    backend = factory.backend_game(owner_side=seat, stream_id=stream, battle_id=battle)
    factory.streams.discard((seat, stream))
    factory.battles.discard((seat, battle))
    lower = build_lower_game(factory, owner_side=seat, stream_id=stream, battle_id=battle,
                             lower_builder=lower_builder, allow_legacy_lower=allow_legacy_lower)
    return _StreamTracker(backend), _StreamTracker(lower)


def _boundary_kind(boundary, step, expected_steps, row):
    if row is not None:
        return row['boundary_kind']
    if step == expected_steps - 1:
        return 'NT' if (boundary.get('battle') or {}).get('ended') else 'NS'
    return None


def compare_unit(factory, unit, boundaries_by_step, *, expected_steps, unit_kind='a2_bridge',
                 rows_by_coord=None, removed=None, lower_builder=None, allow_legacy_lower=False,
                 perturb_lower_view=None, allowed_refusals=None, findings=None):
    """Drive both constructions over one unit's boundaries with exact step coverage and full lifecycle checks."""
    from .observation_parity_gate import project_channel
    removed = Counter() if removed is None else removed
    rows_by_coord = {} if rows_by_coord is None else rows_by_coord
    allowed_ref = set(allowed_refusals or ())
    f = CW._LocalFindings() if findings is None else findings

    want_steps = set(range(expected_steps))
    present_steps = set(boundaries_by_step)
    missing_steps = sorted(want_steps - present_steps)
    extra_steps = sorted(present_steps - want_steps)
    for ms in missing_steps:
        f.fail('EQ_MISSING_BOUNDARY', f'{unit}/{ms}',
               f'boundary step {ms} missing (expected exact 0..{expected_steps - 1})')
    for xs in extra_steps:
        f.fail('EQ_EXTRA_BOUNDARY', f'{unit}/{xs}',
               f'unexpected boundary step {xs} outside 0..{expected_steps - 1}')

    refs = [_pair(factory, unit, seat, lower_builder=lower_builder, allow_legacy_lower=allow_legacy_lower)
            for seat in (0, 1)]
    coordinates = []

    for step in sorted(present_steps):
        b = boundaries_by_step[step]
        requests, lines = b['requests'], b['owner_lines']
        for seat in (0, 1):
            where = f'{unit}/{step}/{seat}'
            bt, lt = refs[seat]
            row = rows_by_coord.get((step, seat))
            diff_codes = []

            def add_diff(code, detail):
                if code not in diff_codes:
                    diff_codes.append(code)
                f.fail(code, where, detail)

            public = project_channel(list(lines[seat]), removed)
            request = requests[seat]
            requested, _, _, sim_kind = R.sim_seat(request)
            bkind = _boundary_kind(b, step, expected_steps, row)
            if bkind is None:
                bkind = 'PR' if requested else 'PW'

            if row is not None:
                if bool(row['sim']['requested']) != bool(requested) or row['sim']['kind'] != sim_kind:
                    add_diff('EQ_OWNERSHIP_MISMATCH',
                             f"boundary requested={requested}/{sim_kind}, row sim={row['sim']['requested']}/{row['sim']['kind']}")

            if bkind in ('NT', 'NS'):
                fed = public
            else:
                fed = public + ([] if request is None else ['|request|' + json.dumps(request)])
            fb = bt.feed(fed)
            fa = lt.feed(fed)
            refused = bool(fb is not None or fa is not None or bt.ref.refusal is not None or lt.ref.refusal is not None)
            if fb != fa:
                add_diff('EQ_REFUSAL_MISMATCH', f'feed refusal backend={fb!r}, lower={fa!r}')

            viewed = False
            b_view_sha = l_view_sha = None
            if bkind == 'PR' and requested and fb is None and fa is None:
                (va, ra) = bt.ref.view()
                (vb, rb) = lt.ref.view()
                if perturb_lower_view is not None and vb is not None and rb is None:
                    vb = perturb_lower_view(vb, unit, step, seat)
                if ra is not None or rb is not None:
                    refused = True
                if ra != rb:
                    add_diff('EQ_REFUSAL_MISMATCH', f'view refusal backend={ra!r}, lower={rb!r}')
                vdiffs = compare_views((va, ra), (vb, rb))
                for d in vdiffs:
                    if d['field'] == 'refusal':
                        add_diff('EQ_REFUSAL_MISMATCH', repr(d))
                    else:
                        add_diff('EQ_VIEW_DIFF', repr(d))
                if va is not None:
                    b_view_sha = S.view_digest(va, 29)
                if vb is not None:
                    l_view_sha = S.view_digest(vb, 29)
                if b_view_sha != l_view_sha:
                    add_diff('EQ_VIEW_DIFF', f'view_digest backend={b_view_sha}, lower={l_view_sha}')
                # Refusals are NEVER counted as viewed: viewed requires BOTH non-refused, non-null, admitted views.
                if (not refused and va is not None and vb is not None
                        and bool(va.get('admitted')) and bool(vb.get('admitted'))):
                    viewed = True

            if refused and (unit, step, seat) not in allowed_ref:
                add_diff('EQ_UNEXPECTED_REFUSAL',
                         f'refusal at clean declared coordinate: backend={bt.ref.refusal!r}, lower={lt.ref.refusal!r}')

            row_w_sha = None if row is None else row['readers']['W']['sha256']
            if row is not None and row['readers']['W']['present'] and row_w_sha is not None:
                if b_view_sha != row_w_sha:
                    add_diff('EQ_RUN_DIGEST_MISMATCH',
                             f'replayed production W {b_view_sha} != row readers.W.sha256 {row_w_sha}')

            bl, ll = bt.lifecycle(), lt.lifecycle()
            if (bl['segments'] != ll['segments'] or bl['total_segments'] != ll['total_segments']
                    or bl['request_positions'] != ll['request_positions']):
                add_diff('EQ_SEGMENTATION_MISMATCH',
                         f"backend segments={bl['segments']} pos={bl['request_positions']}, "
                         f"lower segments={ll['segments']} pos={ll['request_positions']}")
            if bl['terminal_line'] != ll['terminal_line'] or bl['held_public_line'] != ll['held_public_line']:
                add_diff('EQ_TERMINAL_MISMATCH',
                         f"backend term={bl['terminal_line']!r} held={bl['held_public_line']}, "
                         f"lower term={ll['terminal_line']!r} held={ll['held_public_line']}")
            if bl['refusal'] != ll['refusal']:
                add_diff('EQ_REFUSAL_MISMATCH', f"lifecycle refusal backend={bl['refusal']!r}, lower={ll['refusal']!r}")
            if (bl['prefix_sha256'] != ll['prefix_sha256'] or bl['lines'] != ll['lines']
                    or bl['request_count'] != ll['request_count']
                    or bl['raw_line_counts'] != ll['raw_line_counts']):
                add_diff('EQ_LIFECYCLE_MISMATCH', 'prefix/lines/request_count/raw_line_counts differ')

            ca, cb, carry_detail = _compare_carry(bt.ref, lt.ref)
            if carry_detail is not None:
                add_diff('EQ_CARRY_DIFF', carry_detail)

            coord = dict(
                schema=CW.SCHEMA_COORD,
                unit=unit,
                step=int(step),
                seat=int(seat),
                boundary_kind=bkind,
                requested=bool(requested),
                fed_lines=len(fed),
                viewed=bool(viewed),
                refused=bool(refused),
                backend_view_sha256=b_view_sha,
                lower_view_sha256=l_view_sha,
                run_row_w_sha256=row_w_sha,
                backend_carry_sha256=ca,
                lower_carry_sha256=cb,
                backend_lifecycle=bl,
                lower_lifecycle=ll,
                diff_codes=diff_codes,
            )
            coordinates.append(coord)

    b_term = [refs[s][0].lifecycle()['terminal_line'] for s in (0, 1)]
    l_term = [refs[s][1].lifecycle()['terminal_line'] for s in (0, 1)]
    exact_cov = (not missing_steps and not extra_steps and len(present_steps) == expected_steps)
    views_compared = sum(1 for c in coordinates if c['viewed'] and not c['refused'])
    refused_coords = sum(1 for c in coordinates if c['refused'])
    diff_coords = sum(1 for c in coordinates if c['diff_codes'])
    if views_compared == 0:
        f.fail('EQ_EMPTY_RUN', unit, 'zero viewed coordinates')
    leg_ok = (exact_cov and views_compared > 0 and diff_coords == 0 and refused_coords == 0)
    steps_sorted = sorted(present_steps)
    leg = dict(
        unit=unit,
        unit_kind=unit_kind,
        expected_steps=int(expected_steps),
        boundaries_compared=len(present_steps),
        step_range=[steps_sorted[0], steps_sorted[-1]] if steps_sorted else None,
        exact_step_coverage=bool(exact_cov),
        views_compared=int(views_compared),
        refused_coordinates=int(refused_coords),
        differing_coordinates=int(diff_coords),
        terminal_lines=b_term,
        lower_terminal_lines=l_term,
        coordinates_sha256=CW._coord_sha(coordinates),
        verdict='PASS' if leg_ok else 'FAIL',
    )
    return coordinates, leg


def run(readers, units_boundaries, *, expected=None, only=None, expected_steps_by_unit=None,
        unit_kinds=None, rows_by_unit=None, duplicate_boundaries=(), lower_builder=None,
        allow_legacy_lower=False, perturb_lower_view=None, allowed_refusals=None,
        strict_declared=False, exec_id='development', run_seal_sha256=None,
        boundaries_sha256=None, recipe_sha256=None):
    """Compare production W against lower JaxRecordedAdapter across `units_boundaries` ({unit: {step: boundary}} or
    {unit: [boundary, ...]}). Returns `(result_dict, coordinates_list)`."""
    f = CW._LocalFindings()
    expected_steps_by_unit = {} if expected_steps_by_unit is None else dict(expected_steps_by_unit)
    unit_kinds = {} if unit_kinds is None else dict(unit_kinds)
    rows_by_unit = {} if rows_by_unit is None else rows_by_unit

    # Normalize list-form unit boundaries (for unit-test convenience) to {step: boundary} while checking duplicates.
    norm_units = {}
    dups = list(duplicate_boundaries)
    for u_name, raw in units_boundaries.items():
        if isinstance(raw, dict):
            norm_units[u_name] = {int(k): v for k, v in raw.items()}
        else:
            slot = {}
            for b in raw:
                step = int(b['step'])
                if step in slot:
                    dups.append((u_name, step))
                else:
                    slot[step] = b
            norm_units[u_name] = slot

    for u_name, step in dups:
        f.fail('EQ_DUPLICATE_BOUNDARY', f'{u_name}/{step}', 'duplicate boundary step in input')

    source_binding = getattr(readers, 'source_binding', 'DECLARED')
    source_hash = getattr(getattr(getattr(readers, 'source', None), 'metadata', None), 'source_hash', None)
    k1_sha = None
    same_catalog = True
    same_k1 = getattr(readers, 'law_prior', None) is None
    if strict_declared:
        try:
            attest = CW.verify_declared_readers(readers)
            source_binding = attest['source_binding']
            source_hash = attest['source_hash']
            k1_sha = attest['k1_prior_sha256']
        except Exception as error:
            f.fail('EQ_NOT_DECLARED_K1', 'readers', error)
            same_k1 = False
    else:
        if getattr(readers, 'law_prior', None) is not None:
            f.fail('EQ_NOT_DECLARED_K1', 'readers', 'literal law_prior is forbidden on W-construction equivalence')

    target_set = set(norm_units) if only is None else (set(norm_units) & set(only))
    expected_set = set(expected) if expected is not None else (set(only) if only is not None else set(norm_units))
    missing_units = sorted(expected_set - target_set)
    extra_units = sorted(target_set - expected_set)
    for mu in missing_units:
        f.fail('EQ_MISSING_UNIT', mu, 'expected unit missing from boundaries')
    for xu in extra_units:
        f.fail('EQ_EXTRA_UNIT', xu, 'unexpected unit outside expected set')

    all_coords = []
    legs = []
    removed = Counter()
    expected_total_boundaries = 0
    compared_total_boundaries = 0

    for u_name in sorted(target_set):
        u_bounds = norm_units[u_name]
        u_rows = rows_by_unit.get(u_name, {})
        if u_name in expected_steps_by_unit:
            exp_steps = int(expected_steps_by_unit[u_name])
        elif u_rows:
            exp_steps = max(s for s, _ in u_rows) + 1
        elif u_bounds:
            exp_steps = max(u_bounds) + 1
        else:
            exp_steps = 0
        expected_total_boundaries += exp_steps
        u_kind = unit_kinds.get(u_name, 'a2_bridge' if u_name.startswith('pair:') else 'legal_witness')
        coords, leg = compare_unit(
            readers.factory, u_name, u_bounds, expected_steps=exp_steps, unit_kind=u_kind,
            rows_by_coord=u_rows, removed=removed, lower_builder=lower_builder,
            allow_legacy_lower=allow_legacy_lower, perturb_lower_view=perturb_lower_view,
            allowed_refusals=allowed_refusals, findings=f,
        )
        all_coords.extend(coords)
        legs.append(leg)
        compared_total_boundaries += leg['boundaries_compared']

    total_views = sum(1 for c in all_coords if c['viewed'] and not c['refused'])
    total_refused = sum(1 for c in all_coords if c['refused'])
    total_diff_coords = sum(1 for c in all_coords if c['diff_codes'])
    if total_views == 0 and not any(x['code'] == 'EQ_EMPTY_RUN' for x in f.items):
        f.fail('EQ_EMPTY_RUN', 'run', 'zero viewed coordinates across all units')

    verdict = 'PASS' if (not f.items and total_views > 0 and not missing_units and not extra_units
                         and all(leg['verdict'] == 'PASS' for leg in legs)) else 'FAIL'

    coord_blob = ''.join(S.dumps(c) for c in all_coords).encode('utf-8')
    result = dict(
        schema=CW.SCHEMA_EQUIVALENCE,
        exec_id=str(exec_id),
        route='declared',
        verdict=verdict,
        run_seal_sha256=run_seal_sha256,
        boundaries_sha256=boundaries_sha256,
        recipe_sha256=recipe_sha256,
        source_binding=str(source_binding),
        source_hash=source_hash,
        k1_prior_sha256=k1_sha,
        constructions=dict(
            production='pokezero.live_protocol_actor.JaxBackend',
            lower='pokezero.recorded_encoder_runner.JaxRecordedAdapter',
            same_catalog=bool(same_catalog),
            same_k1_prior=bool(same_k1),
            address_released=True,
        ),
        coverage=dict(
            expected_units=len(expected_set),
            compared_units=len(target_set & expected_set),
            missing_units=missing_units,
            extra_units=extra_units,
            expected_boundaries=expected_total_boundaries,
            compared_boundaries=compared_total_boundaries,
            expected_coordinates=2 * expected_total_boundaries,
            compared_coordinates=len(all_coords),
        ),
        totals=dict(
            units=len(legs),
            boundaries=compared_total_boundaries,
            coordinates=len(all_coords),
            views_compared=total_views,
            refused_coordinates=total_refused,
            differing_coordinates=total_diff_coords,
            findings=len(f.items),
        ),
        legs=legs,
        findings=f.items,
        removed_line_kinds={str(k): int(v) for k, v in sorted(removed.items())},
        coordinates_file='coordinates.jsonl',
        coordinates_sha256=hashlib.sha256(coord_blob).hexdigest(),
        coordinates_bytes=len(coord_blob),
        coordinates_records=len(all_coords),
    )
    return result, all_coords


def run_on_dir(readers, run_dir, *, expected=None, only=None, lower_builder=None, allow_legacy_lower=False,
               perturb_lower_view=None, allowed_refusals=None, recipe_sha256=None, strict_declared=True):
    """Run counted W-construction equivalence directly over a sealed parity run directory."""
    run_dir = Path(run_dir)
    run_json = run_dir / 'run.json'
    exec_id = 'development'
    if run_json.exists():
        doc = json.loads(run_json.read_text())
        if doc.get('fault') or doc.get('kind') not in (None, 'clean'):
            raise SystemExit(f"refused: a {doc.get('kind')} run (fault {doc.get('fault')}) edits W's carry")
        exec_id = doc.get('exec_id') or exec_id
        if recipe_sha256 is None:
            recipe_sha256 = (doc.get('recipe') or {}).get('recipe_sha256')

    seal_path = run_dir / 'seal.json'
    run_seal_sha256 = hashlib.sha256(seal_path.read_bytes()).hexdigest() if seal_path.is_file() else None

    units_by_name = {}
    if (run_dir / 'units.jsonl').exists():
        for u in S.read(_lines(run_dir / 'units.jsonl'), 'unit'):
            units_by_name[u['unit']] = u
            exec_id = u['exec_id']
    expected_steps_by_unit = {name: int(u['request_steps']) + 1 for name, u in units_by_name.items()}
    unit_kinds = {name: u['unit_kind'] for name, u in units_by_name.items()}

    rows_by_unit = {}
    if (run_dir / 'rows.jsonl').exists():
        for r in S.read(_lines(run_dir / 'rows.jsonl'), 'row'):
            rows_by_unit.setdefault(r['unit'], {})[(r['step'], r['seat'])] = r

    bounds, dups, bsha = read_boundaries(run_dir)
    exp = set(expected) if expected is not None else (set(only) if only is not None else expected_units(run_dir))

    result, coords = run(
        readers, bounds, expected=exp, only=only, expected_steps_by_unit=expected_steps_by_unit,
        unit_kinds=unit_kinds, rows_by_unit=rows_by_unit, duplicate_boundaries=dups,
        lower_builder=lower_builder, allow_legacy_lower=allow_legacy_lower,
        perturb_lower_view=perturb_lower_view, allowed_refusals=allowed_refusals,
        strict_declared=strict_declared, exec_id=exec_id, run_seal_sha256=run_seal_sha256,
        boundaries_sha256=bsha, recipe_sha256=recipe_sha256,
    )
    # Cross-check run's rows.jsonl exact coverage for every expected unit.
    extra_findings = []
    for u_name in sorted(exp):
        if u_name in expected_steps_by_unit:
            want_coords = {(s, seat) for s in range(expected_steps_by_unit[u_name]) for seat in (0, 1)}
            got = set(rows_by_unit.get(u_name, {}))
            if got != want_coords:
                extra_findings.append(dict(code='EQ_ROW_COVERAGE', where=u_name,
                                           detail=f'rows.jsonl has {len(got)} coords, expected {len(want_coords)}'))
    if run_seal_sha256 is None:
        extra_findings.append(dict(code='EQ_RUN_SEAL_INVALID', where='run/seal.json',
                                   detail='input run lacks seal.json'))
    if extra_findings:
        result['findings'] = list(result['findings']) + extra_findings
        result['totals']['findings'] = len(result['findings'])
        result['verdict'] = 'FAIL'
    return result, coords


def main(argv=None):
    from . import observation_parity_gate as G
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', required=True, help="a clean sealed parity run directory")
    p.add_argument('--pool', required=True)
    p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', required=True)
    p.add_argument('--recipe', required=True)
    p.add_argument('--unit', action='append', default=None, help='expected unit(s); default: all units in run')
    p.add_argument('--out', required=True, help='output directory for sealed w_equivalence.json + coordinates.jsonl + seal.json')
    p.add_argument('--allow-legacy-lower', action='store_true',
                   help='development pre-integration only: allow Factory.game fallback if a2_lower_w is absent')
    a = p.parse_args(argv)
    G.production_precision()
    with np.load(a.pool, allow_pickle=False) as z:
        metadata = json.loads(z['metadata_utf8'].tobytes())
    recipe = G.load_recipe(a.recipe)
    readers = G.prepare_readers(a.showdown_root, a.node, metadata, recipe)
    if readers.law_prior is not None:
        raise SystemExit('refused: the equivalence legs run on the declared source and K1, not a literal prior')
    expected = set(a.unit) if a.unit else None
    result, coords = run_on_dir(readers, a.run_dir, expected=expected, only=expected,
                                allow_legacy_lower=a.allow_legacy_lower, recipe_sha256=recipe['recipe_sha256'])
    seal_sha = CW.seal_equivalence(a.out, result, coords)
    verdict, vfindings, stats = CW.verify_equivalence(
        a.out, run_dir=a.run_dir, expected_units=expected if expected is not None else expected_units(a.run_dir),
        expected_seal_sha256=seal_sha,
    )
    summary = dict(verdict=verdict, tool_verdict=result['verdict'], seal_sha256=seal_sha,
                   findings=len(vfindings), stats=stats,
                   codes=sorted({x['code'] for x in vfindings}))
    print(json.dumps(summary, sort_keys=True))
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
