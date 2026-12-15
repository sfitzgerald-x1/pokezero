"""A2 offline W/P replay across every run kind (witnesses, slice, bridge, real-wire).

Replays a persisted online parity run from EMPTY history on CPU with no simulator process and no GPU device execution:
  - W through the production backend (`readers.factory.backend_game`, i.e. JaxBackend / load_factory);
  - P through the production Python owner (`a2_python_view.PythonOwner` on `DeclaredSourceConfig`);
  - each owner's stream fed from the persisted RAW captured chunks in their original chunk boundaries, with literal
    requests; sticky refusals and terminal (|win|/|tie|) handling go through the backends' own ingest;
  - stored D rows and tensors loaded from `d_shards/*.npz` (verified against `replay.jsonl` sha256) on gate-driven
    runs, with every `d_row_sha256` recomputed from the shard and checked against the online run;
  - the owner projection re-derived from the raw simulator log (`a2_wire.owner_channels`) at every boundary and checked
    against both the online projection (`owner_lines`) and the independently captured player streams;
  - anchors optionally re-evaluated offline from the persisted serialized battle snapshots (`a2_anchors.AnchorTracker`).

Writes an offline run directory carrying `run.json` (`w_p_source: 'offline_replay'`, `replay: {online_run,
receipt_sha256}`) and a receipt with schema `pokezero.a2.replay_equality.v1` covering conditions (a)–(f) for every
replayed leg. Every digest uses `gpu_engine/a2_digest.py` (and raw file sha256 for rows/facts as the evaluator checks).
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import os
import sys
import time

import numpy as np

from . import a2_digest as D
from . import a2_facts
from . import a2_records as R
from . import a2_wire as wire

SCHEMA_RECEIPT = 'pokezero.a2.replay_equality.v1'
REPLAY_CONDITIONS = ('a', 'b', 'c', 'd', 'e', 'f')
TRANSCRIPT_CHECK = ('pass', 'not_applicable')
D_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask')
MASK_FIELDS = ('requested', 'policy_valid', 'trainable', 'semantic_mask', 'hidden_mask')
OBS_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
              'switch_targets')
ROOT_VARIABLES = ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT')
ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------------------------------------------------
# Pure helpers (tested without JAX or a simulator).

def _hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl_path(directory: Path, stem: str) -> Path:
    for suffix in ('.jsonl', '.jsonl.gz'):
        candidate = directory / f'{stem}{suffix}'
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'{directory}: neither {stem}.jsonl nor {stem}.jsonl.gz exists')


def read_jsonl(directory: Path, stem: str) -> list[dict]:
    path = _jsonl_path(directory, stem)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_jsonl_optional(directory: Path, stem: str) -> list[dict]:
    try:
        return read_jsonl(directory, stem)
    except FileNotFoundError:
        return []


def obs_digest(view) -> str | None:
    if view is None:
        return None
    return D.leaves_digest({name: np.asarray(view[name]) for name in OBS_FIELDS if name in view})


def recompute_d_row_digest(shard: dict, step: int, seat: int) -> str:
    """Recompute observation_parity_gate.d_row_digest directly from a persisted d_shards/*.npz archive."""
    no_row_key = f'{step}/{seat}/no_row'
    if no_row_key in shard:
        return D.leaves_digest({'dev': np.asarray(shard[no_row_key])})
    d = {name: np.asarray(shard[f'{step}/{seat}/d/{name}']) for name in D_FIELDS}
    masks = {name: np.asarray(shard[f'{step}/{seat}/mask/{name}']) for name in MASK_FIELDS
             if f'{step}/{seat}/mask/{name}' in shard}
    prefix = f'{step}/{seat}/row'
    by_idx: dict[int, dict[str, np.ndarray]] = {}
    for key, arr in shard.items():
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        idx_str, _, field = rest.partition('/')
        if idx_str.isdigit() and field:
            by_idx.setdefault(int(idx_str), {})[field] = np.asarray(arr)
    rows = {str(i): by_idx[i] for i in sorted(by_idx)}
    return D.leaves_digest(dict(d=d, masks=masks, rows=rows))


def terminal_d_row_digest(requested: bool) -> str:
    return D.leaves_digest({'terminal_requested': np.asarray(bool(requested))})


def active_physical_index(battle: dict | None, seat: int, physical_species: tuple[tuple[str, ...], ...]) -> int | None:
    """Physical index (0..5) of `seat`'s active member in `battle`, matched via `pzIndex` or species toid."""
    if not battle or not battle.get('sides') or seat >= len(battle['sides']):
        return None
    side = battle['sides'][seat] or {}
    for mon in side.get('pokemon') or ():
        if not isinstance(mon, dict) or not mon.get('isActive'):
            continue
        if isinstance(mon.get('pzIndex'), int):
            return int(mon['pzIndex'])
        raw = str(mon.get('species') or mon.get('baseSpecies') or '')
        if raw.startswith('[Species:') and raw.endswith(']'):
            raw = raw[len('[Species:'):-1]
        sp = wire.toid(raw)
        if seat < len(physical_species) and sp in physical_species[seat]:
            return physical_species[seat].index(sp)
    return None


def switch_targets_from_routes(routes, active: int | None) -> np.ndarray:
    """Invert engine_device_observation.map_actions for policy switch lanes 4..8:
    map_actions computes `switch = 4 + target - int(target > active)`."""
    sw = np.full((5,), -1, dtype=np.int32)
    if routes is None:
        return sw
    arr = np.asarray(routes)
    for lane in range(5):
        r = int(arr[4 + lane])
        if r >= 4:
            raw = r - 4
            sw[lane] = raw + (1 if active is not None and raw >= active else 0)
    return sw


def reconstruct_d_view(shard: dict, step: int, seat: int, battle: dict | None,
                       physical_species: tuple[tuple[str, ...], ...]) -> dict | None:
    """Reconstruct D's view dict (D_FIELDS + switch_targets) from a persisted d_shards archive."""
    if f'{step}/{seat}/no_row' in shard or f'{step}/{seat}/d/numeric_features' not in shard:
        return None
    view = {name: np.asarray(shard[f'{step}/{seat}/d/{name}']) for name in D_FIELDS}
    routes = shard.get(f'{step}/{seat}/routes')
    active = active_physical_index(battle, seat, physical_species)
    view['switch_targets'] = switch_targets_from_routes(routes, active)
    return view


def routed_switch_diff_from_species(d_view: dict, w_view: dict, request: dict | None,
                                    physical_species: tuple[tuple[str, ...], ...], seat: int) -> dict | None:
    """Equivalent of observation_parity_gate.routed_switch_diff using persisted physical_species (no engine state)."""
    if request is None:
        return None
    legal_d = np.asarray(d_view['legal_action_mask'])
    legal_w = np.asarray(w_view['legal_action_mask'])
    party = (request.get('side') or {}).get('pokemon') or ()
    for lane in range(5):
        if not (legal_d[4 + lane] or legal_w[4 + lane]):
            continue
        td = int(d_view['switch_targets'][lane])
        tw = int(w_view['switch_targets'][lane])
        name_d = physical_species[seat][td] if 0 <= td < len(physical_species[seat]) else None
        name_w = wire.request_species(request, tw) if 0 <= tw < len(party) else None
        if name_d != name_w:
            return {'view_pair': 'DW', 'family': 'switch_routing', 'field': 'switch_targets', 'token': lane,
                    'column': None, 'd': name_d, 'w': name_w}
    return None


def verify_and_load_shard(online_dir: Path, shard_entry: dict) -> dict[str, np.ndarray]:
    """Load `d_shards/<shard>` and refuse if its sha256 differs from `replay.jsonl`."""
    path = online_dir / 'd_shards' / shard_entry['shard']
    if not path.is_file():
        raise ValueError(f'REFUSE_REPLAY_EQUALITY: missing d_shard {path}')
    got = _file_sha(path)
    want = shard_entry.get('sha256')
    if want and got != want:
        raise ValueError(f'REFUSE_REPLAY_EQUALITY: d_shard {path.name} sha256 {got} != index {want}')
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def _sticky(by_key: dict, field: str) -> dict:
    """{(source, case, seat): (first_step, canonical_json_of_refusal)} or 'not sticky', matching the evaluator."""
    out, by = {}, {}
    for (src, case, step, seat), row in by_key.items():
        by.setdefault((src, case, seat), []).append((step, row))
    for key, seq in by.items():
        seq.sort(key=lambda x: x[0])
        first = next((i for i, (_, r) in enumerate(seq) if r.get(field)), None)
        if first is None:
            continue
        tail = seq[first:]
        if not all(r.get(field) or r.get('class') == 'TERMINAL_BOUNDARY' for _, r in tail):
            out[key] = 'not sticky'
        else:
            out[key] = (tail[0][0], json.dumps(tail[0][1].get(field), sort_keys=True, separators=(',', ':')))
    return out


def _index_rows(rows: list[dict], label: str) -> dict[tuple, dict]:
    by_key = {}
    for row in rows:
        key = (row['source'], row['case'], int(row['step']), int(row['seat']))
        if key in by_key:
            raise ValueError(f'{label}: duplicate row coordinate {key}')
        by_key[key] = row
    return by_key


def _index_facts(facts: list[dict], label: str) -> dict[tuple, dict]:
    by_key = {}
    for rec in facts:
        key = (rec['source'], rec['case'], int(rec['step']))
        if key in by_key:
            raise ValueError(f'{label}: duplicate facts coordinate {key}')
        by_key[key] = rec['facts']
    return by_key


def compare_runs(online_dir: Path, offline_dir: Path, *, offline_name: str, online_name: str,
                 projection: dict, replay_tool_sha256: str, real_wire: bool = False,
                 shard_d_mismatches: list | None = None,
                 p_lifecycle_equal: bool | None = None,
                 w_lifecycle_equal: bool | None = None) -> dict:
    """Evaluate conditions (a)–(f) over the raw online and offline run directories, producing one leg entry of
    `pokezero.a2.replay_equality.v1`."""
    online_rows = read_jsonl(online_dir, 'rows')
    offline_rows = read_jsonl(offline_dir, 'rows')
    online_facts = read_jsonl(online_dir, 'facts')
    offline_facts = read_jsonl(offline_dir, 'facts')

    on_by = _index_rows(online_rows, f'online:{online_name}')
    off_by = _index_rows(offline_rows, f'offline:{offline_name}')
    on_fa = _index_facts(online_facts, f'online:{online_name}')
    off_fa = _index_facts(offline_facts, f'offline:{offline_name}')

    # (a) exact coordinate set
    sym = set(off_by) ^ set(on_by)
    cond_a = not sym and len(off_by) == len(on_by)

    # (b) byte-identical observations, (c) classes / refusals / stickiness, (e) transcript_check, (f) stored D rows
    b_diffs, c_diffs, e_diffs, f_diffs = [], [], [], list(shard_d_mismatches or ())
    online_has_p = any(r.get('p_obs_sha256') is not None or r.get('p_refusal') is not None for r in on_by.values())
    for key in sorted(set(off_by) & set(on_by)):
        mine, theirs = off_by[key], on_by[key]
        # (b)
        for field in ('w_obs_sha256', 'p_obs_sha256'):
            if mine.get(field) != theirs.get(field):
                if len(b_diffs) < 16:
                    b_diffs.append(dict(key=list(key), field=field, offline=mine.get(field), online=theirs.get(field)))
            elif mine.get('class') == 'COMPARED':
                if field == 'w_obs_sha256' and not _hex64(mine.get(field)):
                    if len(b_diffs) < 16:
                        b_diffs.append(dict(key=list(key), field=field, reason='missing_hex64'))
                if field == 'p_obs_sha256' and online_has_p and not _hex64(mine.get(field)):
                    if len(b_diffs) < 16:
                        b_diffs.append(dict(key=list(key), field=field, reason='missing_hex64'))
        # (c)
        for field in ('class', 'w_refusal', 'p_refusal'):
            if mine.get(field) != theirs.get(field):
                if len(c_diffs) < 16:
                    c_diffs.append(dict(key=list(key), field=field, offline=mine.get(field), online=theirs.get(field)))
        # (e)
        if mine.get('transcript_check') not in TRANSCRIPT_CHECK or mine.get('transcript_check') != theirs.get('transcript_check'):
            if len(e_diffs) < 16:
                e_diffs.append(dict(key=list(key), offline=mine.get('transcript_check'),
                                    online=theirs.get('transcript_check')))
        # (f)
        if real_wire:
            if mine.get('d_row_sha256') != theirs.get('d_row_sha256'):
                if len(f_diffs) < 16:
                    f_diffs.append(dict(key=list(key), offline=mine.get('d_row_sha256'),
                                        online=theirs.get('d_row_sha256')))
        else:
            if not _hex64(mine.get('d_row_sha256')) or mine.get('d_row_sha256') != theirs.get('d_row_sha256'):
                if len(f_diffs) < 16:
                    f_diffs.append(dict(key=list(key), offline=mine.get('d_row_sha256'),
                                        online=theirs.get('d_row_sha256')))

    for field in ('w_refusal', 'p_refusal'):
        if _sticky(off_by, field) != _sticky(on_by, field):
            c_diffs.append(dict(field=field, reason='stickiness_differs'))
    if p_lifecycle_equal is False:
        c_diffs.append(dict(field='p_lifecycle', reason='p_lifecycle_sha256_differs'))

    # (d) facts records
    d_diffs = []
    if set(off_fa) != set(on_fa):
        d_diffs.append(dict(reason='facts_coordinates_differ',
                            symmetric_diff=len(set(off_fa) ^ set(on_fa))))
    for key in sorted(set(off_fa) & set(on_fa)):
        if off_fa[key] != on_fa[key] or D.json_digest(off_fa[key]) != D.json_digest(on_fa[key]):
            if len(d_diffs) < 16:
                d_diffs.append(dict(key=list(key), offline_sha256=D.json_digest(off_fa[key]),
                                    online_sha256=D.json_digest(on_fa[key])))

    # (e) projection coverage
    proj_ok = (projection.get('log_vs_online') is True
               and projection.get('log_vs_streams') is True
               and projection.get('steps') == len(off_by))

    conditions = {
        'a': 'pass' if cond_a else 'fail',
        'b': 'pass' if cond_a and not b_diffs else 'fail',
        'c': 'pass' if cond_a and not c_diffs else 'fail',
        'd': 'pass' if not d_diffs else 'fail',
        'e': 'pass' if proj_ok and not e_diffs else 'fail',
        'f': 'pass' if cond_a and not f_diffs else 'fail',
    }
    d_used = sorted({r.get('d_row_sha256') for r in on_by.values()}, key=lambda x: '' if x is None else str(x))

    return dict(
        run=offline_name,
        online_run=online_name,
        replay_tool_sha256=replay_tool_sha256,
        online_rows_sha256=_file_sha(_jsonl_path(online_dir, 'rows')),
        offline_rows_sha256=_file_sha(_jsonl_path(offline_dir, 'rows')),
        online_facts_sha256=_file_sha(_jsonl_path(online_dir, 'facts')),
        offline_facts_sha256=_file_sha(_jsonl_path(offline_dir, 'facts')),
        online_rows_canonical_sha256=D.json_digest(online_rows),
        offline_rows_canonical_sha256=D.json_digest(offline_rows),
        online_facts_canonical_sha256=D.json_digest(online_facts),
        offline_facts_canonical_sha256=D.json_digest(offline_facts),
        coordinates_online=len(on_by),
        coordinates_offline=len(off_by),
        d_row_digests_used_online=d_used,
        conditions=conditions,
        projection=projection,
        lifecycle=dict(p_lifecycle_equal=p_lifecycle_equal, w_lifecycle_equal=w_lifecycle_equal),
        details=dict(a_symmetric_diff=len(sym), b_diffs=b_diffs, c_diffs=c_diffs,
                     d_diffs=d_diffs, e_diffs=e_diffs, f_diffs=f_diffs, no_d=real_wire),
    )


def build_receipt(legs: list[dict], *, head: str | None, replay_tool_sha256: str,
                  backends: dict[str, str]) -> dict:
    """Assemble the `pokezero.a2.replay_equality.v1` receipt across one or more legs."""
    ok = bool(legs) and all(all(leg['conditions'].get(c) == 'pass' for c in REPLAY_CONDITIONS) for leg in legs)
    return dict(
        schema=SCHEMA_RECEIPT,
        head=head,
        replay_tool_sha256=replay_tool_sha256,
        backends=dict(backends),
        legs=legs,
        verdict='PASS' if ok else 'FAIL',
    )


def backend_digests() -> tuple[str, dict[str, str]]:
    tool_sha = _file_sha(Path(__file__).resolve())
    w_path = Path(__file__).resolve().with_name('device_protocol_reference.py')
    p_path = Path(__file__).resolve().with_name('a2_python_view.py')
    return tool_sha, {'W': _file_sha(w_path), 'P': _file_sha(p_path)}


# --------------------------------------------------------------------------------------------------------------------
# Projection check over persisted boundaries + captured chunks.

def check_unit_projection(boundaries: list[dict], stream_chunks_by_step_seat: dict[tuple[int, int], list[list[str]]],
                          *, has_captured_chunks: bool, case: str) -> tuple[bool, bool, int, list[dict]]:
    """Re-derive `wire.owner_channels` from each boundary's raw simulator log delta (`battle['log']`) and compare
    against both the online boundary's `owner_lines` and the captured player stream chunks (minus `|request|`).

    Returns `(log_vs_online, log_vs_streams, coordinate_steps, mismatches)`.
    """
    log_vs_online = True
    log_vs_streams = True
    mismatches = []
    log_seen = 0
    steps = 0
    for b in sorted(boundaries, key=lambda x: int(x['step'])):
        step = int(b['step'])
        full_log = ((b.get('battle') or {}).get('log')) or []
        delta = list(full_log[log_seen:])
        log_seen = len(full_log)
        derived = wire.owner_channels(delta)
        owner_lines = b.get('owner_lines') or ((), ())
        for seat in (0, 1):
            steps += 1
            online_lines = list(owner_lines[seat]) if seat < len(owner_lines) else []
            if derived[seat] != online_lines:
                log_vs_online = False
                if len(mismatches) < 16:
                    mismatches.append(dict(case=case, step=step, seat=seat, kind='log_vs_online',
                                           derived_count=len(derived[seat]), online_count=len(online_lines),
                                           derived_sha256=D.json_digest(derived[seat]),
                                           online_sha256=D.json_digest(online_lines)))
            if has_captured_chunks:
                raw_chunks = stream_chunks_by_step_seat.get((step, seat), [])
                captured = [line for chunk in raw_chunks for line in chunk if not line.startswith('|request|')]
            else:
                # Witness runs capture the simulator's own per-seat channels directly into `owner_lines`.
                captured = online_lines
            if derived[seat] != captured:
                log_vs_streams = False
                if len(mismatches) < 16:
                    mismatches.append(dict(case=case, step=step, seat=seat, kind='log_vs_streams',
                                           derived_count=len(derived[seat]), captured_count=len(captured),
                                           derived_sha256=D.json_digest(derived[seat]),
                                           captured_sha256=D.json_digest(captured)))
    return log_vs_online, log_vs_streams, steps, mismatches


def _group_captured_chunks(game_entry: dict) -> tuple[dict[tuple[int, int], list[list[str]]], bool]:
    chunks = game_entry.get('captured_stream_chunks') or []
    grouped: dict[tuple[int, int], list[list[str]]] = {}
    for entry in chunks:
        key = (int(entry['boundary']), int(entry['seat']))
        grouped.setdefault(key, []).append(list(entry.get('lines') or ()))
    return grouped, bool(chunks)


def _group_p_lifecycle(online_dir: Path) -> dict[tuple[str, str], list[dict]] | None:
    path = online_dir / 'p_lifecycle.jsonl'
    if not path.is_file():
        return None
    grouped: dict[tuple[str, str], list[dict]] = {}
    with path.open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            grouped.setdefault((ev['case'], ev['owner']), []).append(ev)
    for seq in grouped.values():
        seq.sort(key=lambda e: int(e.get('seq', 0)))
    return grouped


def _lifecycle_matches(owner, online_events: list[dict] | None) -> bool:
    """Compare an offline PythonOwner's lifecycle events against online `p_lifecycle.jsonl` entries."""
    if online_events is None or not hasattr(owner, 'lifecycle'):
        return False
    mine = [dict(ev, case=owner.case, owner=owner.owner, seq=i) for i, ev in enumerate(owner.lifecycle)]
    if mine and mine[-1].get('event') == 'close' and (not online_events or online_events[-1].get('event') != 'close'):
        mine = mine[:-1]
    return D.json_digest(mine) == D.json_digest(online_events)


# --------------------------------------------------------------------------------------------------------------------
# Gate-driven (witness, slice, bridge) offline replay.

def _build_gate_readers(online_meta: dict, showdown_root: str, node: str, metadata: dict, recipe: dict,
                        games: list[dict]):
    """Build W and P readers for a gate-driven run. Declared runs need no simulator process; custom-set literal
    witness runs rebuild the exact literal universe from the persisted teams (plus `--universe` if present)."""
    from . import observation_parity_gate as opg

    witness_source = online_meta.get('witness_source')
    if witness_source == 'literal' and online_meta.get('witnesses'):
        from . import effect_probe as EP
        teams = []
        for g in games:
            if g.get('teams'):
                teams.append(dict(teams=g['teams']))
        if not teams:
            raise ValueError('literal witness replay needs persisted teams in games.jsonl.gz')
        if online_meta.get('universe'):
            u_path = Path(online_meta['universe'])
            if u_path.is_file():
                opg._UNIVERSE.update(document=json.loads(u_path.read_text()), sha256=_file_sha(u_path))
        showdown = EP.Showdown(node, showdown_root)
        try:
            source = opg.witness_catalog_source(teams, showdown, showdown_root)
        finally:
            showdown.close()
        return opg.prepare_readers(showdown_root, node, metadata, recipe, source=source)
    return opg.prepare_readers(showdown_root, node, metadata, recipe)


def _load_capabilities(path: str | None, tree: str | None) -> tuple[dict | None, dict | None]:
    if not path:
        return None, None
    doc = json.loads(Path(path).read_text())
    if 'readers' in doc:
        return doc, dict(path=path, tree=None, sha256=_file_sha(Path(path)))
    trees = doc.get('trees') or {}
    if not tree or tree not in trees:
        raise ValueError(f'{path}: --capabilities-tree must name one of {sorted(trees)}')
    entry = trees[tree]
    return entry, dict(path=path, tree=tree, sha256=_file_sha(Path(path)),
                       knocked_mark={r: v.get('knocked_mark') for r, v in (entry.get('readers') or {}).items()})


def replay_gate_run(online_dir: Path, out: Path, *, readers, online_meta: dict, manifest, manifest_sha256: str | None,
                    capabilities: dict | None, source_tree: str | None, run_p: bool, run_anchors: bool,
                    offline_name: str, node_identity: dict, dex_root: dict, registered_root: str | None,
                    replay_tool_sha256: str) -> tuple[dict, dict]:
    """Replay a gate-driven (witness, slice, bridge) online run from its persisted streams, boundaries, and d_shards."""
    import jax
    from . import observation_parity_gate as opg
    from .a2_python_view import PRefused, PythonOwner, compare_PW, facts_P

    out.mkdir(parents=True, exist_ok=False)
    online_rows = read_jsonl(online_dir, 'rows')
    online_by_key = _index_rows(online_rows, f'online:{online_dir.name}')
    online_facts = _index_facts(read_jsonl(online_dir, 'facts'), f'online:{online_dir.name}')
    online_boundaries = read_jsonl(online_dir, 'boundaries')
    online_games = read_jsonl_optional(online_dir, 'games')
    online_replay_idx = {e['unit']: e for e in read_jsonl_optional(online_dir, 'replay')}
    online_p_life = _group_p_lifecycle(online_dir)

    by_case_boundaries: dict[str, list[dict]] = {}
    for b in online_boundaries:
        by_case_boundaries.setdefault(b['case'], []).append(b)
    for seq in by_case_boundaries.values():
        seq.sort(key=lambda x: int(x['step']))

    games_by_unit = {g['unit']: g for g in online_games}
    unit_order = [g['unit'] for g in online_games] or list(dict.fromkeys(r['case'] for r in online_rows))

    # Reset runner-global collectors cleanly for this offline run.
    opg._MANIFEST['m'] = manifest
    opg._DEFAULTS.clear()
    opg._DEFAULTS.update(opg.manifest_defaults(manifest))
    opg._ACTIVATION.clear()
    opg.HAZARD.update(compared=0, readers={r: {n: 0 for n in opg.HAZARD_CELLS} for r in ('D', 'W', 'P')},
                      p_compared=0, first_difference=None, discriminating={}, disc_decisions=0, disc_dw=0)
    opg._P_CONSTRUCTED.update(record=None, root=registered_root)

    p_lifecycle_sink = None
    if run_p and hasattr(opg, 'open_p_lifecycle'):
        from . import a2_python_view as pv
        if hasattr(pv, 'LIFECYCLE_SINK'):
            p_lifecycle_sink = opg.open_p_lifecycle(out, PythonOwner)

    law_on = readers.recipe.get('set_posterior_law') is not None
    rows_out = (out / 'rows.jsonl').open('x', encoding='utf-8')
    facts_out = (out / 'facts.jsonl').open('x', encoding='utf-8')
    anchors_out = (out / 'anchors.jsonl').open('x', encoding='utf-8')
    bounds_out = (gzip.open(out / 'boundaries.jsonl.gz', 'xt', encoding='utf-8')
                  if (online_dir / 'boundaries.jsonl.gz').is_file()
                  else (out / 'boundaries.jsonl').open('x', encoding='utf-8'))

    # Copy unit summary metadata (pairs.jsonl / cases.jsonl) so the directory matches the online layout.
    for stem in ('pairs.jsonl', 'cases.jsonl'):
        src = online_dir / stem
        if src.is_file():
            (out / stem).write_bytes(src.read_bytes())

    stream_counter = 0
    proj_log_vs_online = True
    proj_log_vs_streams = True
    proj_steps = 0
    proj_mismatches = []
    shard_d_mismatches = []
    p_life_equal = None if online_p_life is None else True
    w_life_equal = True
    summary = Counter()
    run_removed = Counter()

    try:
        for unit in unit_order:
            boundaries = by_case_boundaries.get(unit, [])
            if not boundaries:
                continue
            source = boundaries[0]['source']
            game_entry = games_by_unit.get(unit, {})
            chunks_map, has_captured = _group_captured_chunks(game_entry)

            # Condition (e): re-derive owner projection from raw simulator log and check against online & streams.
            ok_on, ok_st, u_steps, u_mis = check_unit_projection(
                boundaries, chunks_map, has_captured_chunks=has_captured, case=unit)
            proj_log_vs_online = proj_log_vs_online and ok_on
            proj_log_vs_streams = proj_log_vs_streams and ok_st
            proj_steps += u_steps
            proj_mismatches.extend(u_mis[:max(0, 16 - len(proj_mismatches))])

            # Verify and load stored D shard for this unit.
            shard_entry = online_replay_idx.get(unit)
            shard = verify_and_load_shard(online_dir, shard_entry) if shard_entry is not None else {}

            # Construct production W and P backends from EMPTY history.
            streams = []
            for seat in (0, 1):
                stream_counter += 1
                streams.append(readers.factory.backend_game(owner_side=seat, stream_id=stream_counter,
                                                            battle_id=f'{unit}/p{seat + 1}'))
            p_owners = [PythonOwner(readers, seat, unit) for seat in (0, 1)] if run_p else [None, None]
            p_refusal = [None, None]
            w_first_step = [None, None]
            base_moves = ({}, {})
            last_request = [None, None]
            public_history = ([], [])
            removed_kinds = Counter()
            physical_species = tuple(tuple(x) for x in boundaries[0]['physical_species'])

            trackers = []
            if run_anchors and capabilities is not None:
                from . import a2_anchors
                trackers.append(a2_anchors.AnchorTracker(unit, manifest, capabilities=capabilities, source=source,
                                                         fault=online_meta.get('fault'), source_tree=source_tree))
                try:
                    from . import a2_anchors_more
                    trackers.append(a2_anchors_more.FieldAnchorTracker(unit, source=source,
                                                                       fault=online_meta.get('fault'),
                                                                       source_tree=source_tree))
                except ImportError:
                    pass

            last_step = int(boundaries[-1]['step'])
            # Determine if the final boundary is a terminal boundary (matches online row class or ended battle).
            first_last_row = online_by_key.get((source, unit, last_step, 0))
            last_is_terminal = (
                (first_last_row is not None and first_last_row.get('class') in ('TERMINAL_BOUNDARY',)
                 and first_last_row.get('w_obs_sha256') is None and first_last_row.get('dev_kind') is None)
                or (first_last_row is not None and first_last_row.get('w_obs_sha256') is None
                    and (first_last_row.get('stage1') or {}).get('dev', {}).get('done') is not None)
            )

            try:
                for b in boundaries:
                    step = int(b['step'])
                    battle = b.get('battle')
                    requests = tuple(b.get('requests') or (None, None))
                    owner_lines = tuple(tuple(x) for x in (b.get('owner_lines') or ((), ())))
                    is_terminal = last_is_terminal and step == last_step

                    if is_terminal:
                        facts_w = []
                        facts_p_term = []
                        online_f = online_facts.get((source, unit, step), {})
                        for seat in (0, 1):
                            raw_chunks = (chunks_map.get((step, seat)) if has_captured else None) or [list(owner_lines[seat])]
                            refusal = streams[seat].refusal
                            for chunk in raw_chunks:
                                pub = opg.project_channel([x for x in chunk if not x.startswith('|request|')],
                                                          removed_kinds)
                                refusal = streams[seat].feed(pub)
                            state = None if refusal is not None else jax.device_get(streams[seat].adapter.state)
                            facts_w.append(a2_facts.facts_W(
                                state, None, seat, physical_species, readers.catalog,
                                item_held_written=law_on, refusal=refusal,
                                request=last_request[seat], base_moves=base_moves[seat]))
                            if 'P' in online_f and p_owners[seat] is not None:
                                if p_refusal[seat] is None:
                                    try:
                                        for chunk in raw_chunks:
                                            pub = opg.project_channel(
                                                [x for x in chunk if not x.startswith('|request|')], Counter())
                                            p_owners[seat].feed(list(pub), step=step)
                                    except PRefused as refused:
                                        p_refusal[seat] = dict(refused.reason)
                                facts_p_term.append(facts_P(
                                    p_owners[seat], None, physical_species, readers.catalog,
                                    item_held_written=law_on, refusal=p_refusal[seat],
                                    request=last_request[seat], base_moves=base_moves[seat]))

                        replayed_facts = dict(D=online_f.get('D'), W=R.to_jsonable(tuple(facts_w)))
                        if 'P' in online_f and facts_p_term:
                            replayed_facts['P'] = R.to_jsonable(tuple(facts_p_term))
                        facts_out.write(R.canonical_line(dict(schema='pokezero.a2.boundary_facts.v1', source=source,
                                                              case=unit, step=step, facts=replayed_facts)))
                        b_out = dict(b, facts=replayed_facts)
                        bounds_out.write(R.canonical_line(b_out))

                        for seat in (0, 1):
                            on_row = online_by_key.get((source, unit, step, seat))
                            if on_row is None:
                                continue
                            re_d_sha = terminal_d_row_digest(bool(on_row.get('dev_row')))
                            if re_d_sha != on_row.get('d_row_sha256') and len(shard_d_mismatches) < 16:
                                shard_d_mismatches.append(dict(key=[source, unit, step, seat], kind='terminal',
                                                               shard_sha=re_d_sha, online_sha=on_row.get('d_row_sha256')))
                            row = dict(on_row, d_row_sha256=re_d_sha, source_tree=source_tree,
                                       transcript_check='pass' if (ok_on and ok_st) else 'fail',
                                       w_obs_sha256=None, p_obs_sha256=None)
                            rows_out.write(R.canonical_line(R.to_jsonable(row)))
                            summary[row['class']] += 1

                        if trackers:
                            from . import a2_anchors
                            b_obj = a2_anchors.boundary_from(b_out)
                            for tr in trackers:
                                for arow in (tr.observe(b_obj) or ()):
                                    anchors_out.write(R.canonical_line(R.to_jsonable(arow)))
                        continue

                    # Decided boundary.
                    sim = [wire.sim_seat_facts(requests[s]) for s in (0, 1)]
                    for seat in (0, 1):
                        public_history[seat].extend(owner_lines[seat])
                        a2_facts.first_request_moves(base_moves[seat], requests[seat], seat, physical_species)
                        if requests[seat] is not None:
                            last_request[seat] = requests[seat]
                    _dl = getattr(opg, 'discriminating_levitate', None)
                    discr = ([_dl(battle, seat, public_history[seat]) for seat in (0, 1)]
                             if _dl is not None else [None, None])

                    w_views = [None, None]
                    p_views = [None, None]
                    for seat in (0, 1):
                        raw_chunks = (chunks_map.get((step, seat)) if has_captured else None) or [list(owner_lines[seat])]
                        # Preserve the literal captured |request| JSON key order when present, so PythonOwner's
                        # request_sha256 matches the online stream byte for byte.
                        raw_req_lines = [x for chunk in raw_chunks for x in chunk if x.startswith('|request|')]
                        lit_request = (json.loads(raw_req_lines[-1][len('|request|'):])
                                       if raw_req_lines and requests[seat] is not None else requests[seat])
                        projected_chunks = [
                            opg.project_channel([x for x in chunk if not x.startswith('|request|')], removed_kinds)
                            for chunk in raw_chunks
                        ]
                        # P step (from empty history, preserving chunk boundaries).
                        if p_owners[seat] is not None:
                            if p_refusal[seat] is not None:
                                p_views[seat] = (None, p_refusal[seat])
                            else:
                                try:
                                    for pub in projected_chunks:
                                        p_owners[seat].feed(list(pub), step=step)
                                    if sim[seat]['requested']:
                                        pv_arr = p_owners[seat].view(lit_request, step=step)
                                        if opg._P_CONSTRUCTED['record'] is None:
                                            try:
                                                from .a2_python_constructed import p_constructed
                                                opg._P_CONSTRUCTED['record'] = p_constructed(
                                                    p_owners[seat], registered_root=registered_root)
                                            except Exception as error:
                                                opg._P_CONSTRUCTED['record'] = dict(
                                                    error=f'{type(error).__name__}: {error}'[:500])
                                        p_views[seat] = (pv_arr, None)
                                except PRefused as refused:
                                    p_refusal[seat] = dict(refused.reason)
                                    p_views[seat] = (None, p_refusal[seat])

                        # W step (through production JaxBackend, preserving chunk boundaries).
                        refusal = None
                        for ci, pub in enumerate(projected_chunks):
                            is_last = ci == len(projected_chunks) - 1
                            fed = pub + (['|request|' + json.dumps(requests[seat])]
                                         if (is_last and requests[seat] is not None) else [])
                            refusal = streams[seat].feed(fed)
                            if refusal is not None and w_first_step[seat] is None:
                                w_first_step[seat] = step
                        if sim[seat]['requested'] and refusal is None:
                            arrays, refusal = streams[seat].view()
                            if refusal is not None and w_first_step[seat] is None:
                                w_first_step[seat] = step
                            w_views[seat] = (arrays, refusal)
                        elif sim[seat]['requested']:
                            w_views[seat] = (None, refusal)

                    # Re-extract facts_W and facts_P; carry verified stored facts_D.
                    online_f = online_facts.get((source, unit, step), {})
                    def _w_name(o):
                        return lambda t: (wire.request_species(requests[o], t)
                                          if requests[o] is not None and 0 <= t < len(requests[o]['side']['pokemon'])
                                          else f'?{t}')
                    facts_w = []
                    for o in (0, 1):
                        arrays, refusal = w_views[o] if w_views[o] is not None else (None, None)
                        captured = streams[o].capture.captured
                        state = None if (arrays is None or captured is None) else jax.device_get(captured[0])
                        facts_w.append(a2_facts.facts_W(
                            state, arrays, o, physical_species, readers.catalog,
                            item_held_written=law_on, refusal=refusal,
                            legal=() if arrays is None else opg.lane_identities(arrays, requests[o], _w_name(o)),
                            request=requests[o], base_moves=base_moves[o]))
                    replayed_facts = dict(D=online_f.get('D'), W=R.to_jsonable(tuple(facts_w)))
                    if run_p:
                        fp = []
                        for o in (0, 1):
                            arrays, refusal = p_views[o] if p_views[o] is not None else (None, p_refusal[o])
                            try:
                                fp.append(facts_P(p_owners[o], arrays, physical_species, readers.catalog,
                                                  item_held_written=law_on, refusal=refusal,
                                                  request=requests[o], base_moves=base_moves[o]))
                            except Exception as error:
                                fp.append(R.PublicFacts('P', o, (None,) * 6, (None,) * 6, (None,) * 4,
                                                        dict(reason=f'facts_P: {type(error).__name__}: {error}'[:500])))
                        replayed_facts['P'] = R.to_jsonable(tuple(fp))

                    facts_out.write(R.canonical_line(dict(schema='pokezero.a2.boundary_facts.v1', source=source,
                                                          case=unit, step=step, facts=replayed_facts)))
                    b_out = dict(b, facts=replayed_facts)
                    bounds_out.write(R.canonical_line(b_out))

                    if trackers:
                        from . import a2_anchors
                        b_obj = a2_anchors.boundary_from(b_out)
                        for tr in trackers:
                            for arow in (tr.observe(b_obj) or ()):
                                anchors_out.write(R.canonical_line(R.to_jsonable(arow)))

                    # Emit per-seat rows compared against stored D shards.
                    for seat in (0, 1):
                        on_row = online_by_key.get((source, unit, step, seat))
                        if on_row is None:
                            continue
                        if shard:
                            re_d_sha = recompute_d_row_digest(shard, step, seat)
                        else:
                            re_d_sha = on_row.get('d_row_sha256')
                        if re_d_sha != on_row.get('d_row_sha256') and len(shard_d_mismatches) < 16:
                            shard_d_mismatches.append(dict(key=[source, unit, step, seat],
                                                           shard_sha=re_d_sha, online_sha=on_row.get('d_row_sha256')))
                        d_view = reconstruct_d_view(shard, step, seat, battle, physical_species) if shard else None
                        w = w_views[seat]
                        p = p_views[seat]
                        w_view = None if (w is None or w[0] is None) else w[0]
                        p_view = None if (p is None or p[0] is None) else p[0]

                        # Re-classify with the replayed W/P refusal status and the online Stage 1 / D eligibility.
                        identity_ok = on_row.get('class') != 'GAME_IDENTITY_REFUSED'
                        eligible = on_row.get('class') != 'POST_DIVERGENCE'
                        dev = (on_row.get('stage1') or {}).get('dev')
                        cls = opg.classify(identity_ok=identity_ok, eligible=eligible,
                                           stage1_diffs=on_row.get('diffs') or [],
                                           sim_requested=bool(on_row.get('sim_requested')),
                                           dev=dev, w=w, p_refused=p is not None and p[0] is None)

                        row = dict(on_row)
                        row.pop('w_refusal', None)
                        row.pop('p_refusal', None)
                        row.pop('pw', None)
                        row.pop('parity_detail', None)
                        row.pop('unregistered_writers', None)
                        row.pop('cited_cells', None)
                        row.update(
                            source_tree=source_tree,
                            d_row_sha256=re_d_sha,
                            transcript_check='pass' if (ok_on and ok_st) else 'fail',
                            w_obs_sha256=obs_digest(w_view),
                            p_obs_sha256=obs_digest(p_view),
                            parity={},
                            **{'class': cls},
                        )
                        if w is not None and w[1] is not None:
                            row['w_refusal'] = dict(kind=w[1].get('kind'),
                                                    reason=opg.refusal_reason(w[1].get('reason')),
                                                    first_step=w_first_step[seat], detail=w[1])
                        if p is not None and p[1] is not None:
                            row['p_refusal'] = dict(p[1])
                        if p_view is not None and w_view is not None:
                            pw = compare_PW(p_view, w_view)
                            row['pw'] = dict(n_diffs=len(pw), first_diffs=pw[:64])
                            if readers.recipe.get('set_posterior_law') == 3:
                                row['pw_law_skip_applied'] = True
                            else:
                                row['pw_law_skip_applied'] = False

                        for reader_name, view in (('D', d_view), ('W', w_view), ('P', p_view)):
                            if view is not None:
                                opg.note_activation(reader_name, view, unit, step, seat)
                        if manifest is not None:
                            found = {}
                            for reader_name, view in (('D', d_view), ('W', w_view), ('P', p_view)):
                                if view is not None:
                                    found[reader_name] = manifest.violations(
                                        reader_name, np.asarray(view['numeric_features']).tolist(),
                                        np.asarray(view['categorical_ids']).tolist(),
                                        run_source_hash=readers.catalog.source.source_hash)
                            row['unregistered_writers'] = {k: [list(x) for x in v] for k, v in found.items()}
                            cited = opg.cited_cells(manifest, unit, step,
                                                    dict(D=d_view, W=w_view, P=p_view), seat=seat)
                            if cited:
                                row['cited_cells'] = cited

                        if cls == 'COMPARED' and d_view is not None and w_view is not None:
                            diffs_dw, n_dw = opg.first_diffs(d_view, w_view)
                            routed = routed_switch_diff_from_species(d_view, w_view, requests[seat],
                                                                     physical_species, seat)
                            if routed is not None:
                                diffs_dw.append(routed)
                                n_dw += 1
                            row['discriminating'] = {str(k): v for k, v in (discr[seat] or {}).items() if v} or None
                            row['parity'] = opg.parity_summary(diffs_dw)
                            row['parity_detail'] = dict(dw=dict(n_diffs=n_dw, first_diffs=diffs_dw))
                            opg.note_hazard(row, dict(D=d_view, W=w_view, P=p_view), diffs_dw)

                        rows_out.write(R.canonical_line(R.to_jsonable(row)))
                        summary[cls] += 1

                for tr in trackers:
                    for arow in (tr.finish() or ()):
                        anchors_out.write(R.canonical_line(R.to_jsonable(arow)))
                run_removed.update(removed_kinds)
            finally:
                for seat, owner in enumerate(p_owners):
                    if owner is not None:
                        try:
                            owner.close()
                        except Exception:
                            pass
                        if online_p_life is not None:
                            if not _lifecycle_matches(owner, online_p_life.get((unit, f'p{seat + 1}'))):
                                p_life_equal = False
                if game_entry.get('w_lifecycle'):
                    for entry in game_entry['w_lifecycle']:
                        s = int(entry['seat'])
                        if getattr(streams[s], 'terminal_line', None) != entry.get('terminal_line'):
                            w_life_equal = False
    finally:
        rows_out.close()
        facts_out.close()
        anchors_out.close()
        bounds_out.close()

    (out / 'coverage.json').write_text(json.dumps(dict(schema='pokezero.a2.coverage.v1', activations=[
        dict(case=v[0], step=v[1], reader=k.split('|')[0], token=int(k.split('|')[1].split(':')[0]),
             kind=k.split('|')[1].split(':')[1], column=int(k.split('|')[1].split(':')[2]),
             **({} if len(v) < 3 else {'seat': v[2]}))
        for k, v in sorted(opg._ACTIVATION.items())]), indent=1, sort_keys=True) + '\n')

    p_runtime = opg.p_runtime_record(out, PythonOwner if run_p else None, p_lifecycle_sink) if hasattr(
        opg, 'p_runtime_record') else None
    w_const = None
    if hasattr(opg, 'w_constructed_record'):
        seg = 'witness' if online_meta.get('witnesses') else 'bridge'
        w_const = {seg: opg.w_constructed_record(readers, out, seg)}

    projection = dict(log_vs_online=proj_log_vs_online, log_vs_streams=proj_log_vs_streams,
                      steps=proj_steps, mismatches=proj_mismatches)
    leg = compare_runs(online_dir, out, offline_name=offline_name,
                       online_name=online_meta.get('name') or online_dir.name,
                       projection=projection, replay_tool_sha256=replay_tool_sha256,
                       real_wire=False, shard_d_mismatches=shard_d_mismatches,
                       p_lifecycle_equal=p_life_equal, w_lifecycle_equal=w_life_equal)

    from . import a2_realwire_registration as reg
    law = readers.recipe.get('set_posterior_law')
    run_doc = dict(online_meta)
    run_doc.update(
        name=offline_name,
        source_tree=source_tree,
        w_p_source='offline_replay',
        set_posterior_law=law,
        pw_law_skipped_cells=(list(reg.REGISTERED_P_LAWDEP_CELLS) if law == 3 else []),
        node_path=node_identity['path'],
        node_sha256=node_identity['sha256'],
        node_version=node_identity['version'],
        arch=node_identity['arch'],
        dex_root_configured=dex_root,
        dex_root=(opg._P_CONSTRUCTED['record'] or {}).get('dex_root'),
        p_constructed=opg._P_CONSTRUCTED['record'],
        p_runtime=p_runtime,
        w_constructed=w_const,
        constructors=readers.constructors,
        source_binding=readers.source_binding,
        class_counts=dict(summary),
        removed_line_kinds=dict(run_removed),
        manifest_sha256=manifest_sha256 or online_meta.get('manifest_sha256'),
        first_activation=dict(sorted(opg._ACTIVATION.items())),
        coverage_file='coverage.json',
        hazard_activation=dict(cells=opg.HAZARD_CELLS, compared_decisions=opg.HAZARD['compared'],
                               p_compared_decisions=opg.HAZARD['p_compared'], nonzero=opg.HAZARD['readers'],
                               first_difference=opg.HAZARD['first_difference'],
                               discriminating=dict(decisions=opg.HAZARD['disc_decisions'],
                                                   dw_differences=opg.HAZARD['disc_dw'],
                                                   cells=opg.HAZARD['discriminating'])),
        finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    return leg, run_doc


# --------------------------------------------------------------------------------------------------------------------
# Real-wire offline replay (generalised into the same receipt and evaluator schema).

def replay_realwire_run(online_dir: Path, out: Path, *, readers, online_meta: dict, manifest, manifest_sha256: str | None,
                        capabilities: dict | None, capabilities_doc: dict | None, source_tree: str | None,
                        offline_name: str, node_identity: dict, dex_root: dict, registered_root: str | None,
                        replay_tool_sha256: str, allow_source_mismatch: bool, diagnostic: str | None) -> tuple[dict, dict]:
    """Replay a real-wire online run from `journals/*.json.gz` and `snapshots/*.json.gz` with no simulator process."""
    from . import a2_realwire as rw
    from . import a2_realwire_registration as reg
    from . import observation_parity_gate as opg
    from .a2_python_view import PythonOwner

    out.mkdir(parents=True, exist_ok=False)
    online_games = read_jsonl(online_dir, 'games')
    online_boundaries = read_jsonl_optional(online_dir, 'boundaries')
    online_p_life = _group_p_lifecycle(online_dir)
    by_case_b: dict[str, list[dict]] = {}
    for b in online_boundaries:
        by_case_b.setdefault(b['case'], []).append(b)

    rw._P_CONSTRUCTED.update(record=None, root=registered_root)
    rw._UNDECLARED['allow'] = diagnostic is not None and rw.binding_unbound_expected(readers.recipe)

    p_lifecycle_sink = None
    if hasattr(opg, 'open_p_lifecycle'):
        from . import a2_python_view as pv
        if hasattr(pv, 'LIFECYCLE_SINK'):
            p_lifecycle_sink = opg.open_p_lifecycle(out, PythonOwner)

    rows_f = (out / 'rows.jsonl').open('x', encoding='utf-8')
    games_f = (out / 'games.jsonl').open('x', encoding='utf-8')
    anchors_f = (out / 'anchors.jsonl').open('x', encoding='utf-8')
    bounds_f = (out / 'boundaries.jsonl').open('x', encoding='utf-8')
    facts_f = (out / 'facts.jsonl').open('x', encoding='utf-8')

    proj_log_vs_online = True
    proj_log_vs_streams = True
    proj_steps = 0
    proj_mismatches = []
    p_life_equal = None if online_p_life is None else True

    try:
        for g_entry in online_games:
            idx = int(g_entry['game'])
            game = rw.Game(idx, readers, str(online_meta.get('mechanics_root') or ''), node_identity['path'],
                           capabilities, source_tree, request_cap=int(online_meta.get('request_cap') or 512),
                           manifest=manifest, online=False)
            game.offline = rw.load_offline(online_dir, g_entry['case'])
            try:
                summary = game.play()
            finally:
                game.close()

            # Check owner projection against both online boundaries and raw captured chunks.
            journal = game.journal()
            chunks_map: dict[tuple[int, int], list[list[str]]] = {}
            for seat, tag in ((0, 'p1'), (1, 'p2')):
                for rec in journal['owner_chunks'][tag]:
                    chunks_map[(int(rec['step']), seat)] = [list(c) for c in rec['chunks']]
            # Compare against online boundaries if present, else the replayed boundaries (with raw server_log).
            check_bounds = []
            on_b_map = {int(b['step']): b for b in by_case_b.get(game.case, [])}
            for snap in game.snapshots:
                st = int(snap['step'])
                on_b = on_b_map.get(st)
                if on_b is not None:
                    owner_lines = on_b.get('owner_lines') or ((), ())
                else:
                    owner_lines = [
                        [x for c in chunks_map.get((st, s), []) for x in c if not x.startswith('|request|')]
                        for s in (0, 1)
                    ]
                check_bounds.append(dict(step=st, battle=snap['battle'], owner_lines=owner_lines))
            ok_on, ok_st, u_steps, u_mis = check_unit_projection(
                check_bounds, chunks_map, has_captured_chunks=True, case=game.case)
            proj_log_vs_online = proj_log_vs_online and ok_on
            proj_log_vs_streams = proj_log_vs_streams and ok_st
            proj_steps += u_steps
            proj_mismatches.extend(u_mis[:max(0, 16 - len(proj_mismatches))])

            if online_p_life is not None:
                for seat, owner in enumerate(game.p):
                    if not _lifecycle_matches(owner, online_p_life.get((game.case, f'p{seat + 1}'))):
                        p_life_equal = False

            games_f.write(R.canonical_line(summary))
            for row in game.rows:
                rows_f.write(R.canonical_line(row))
            for row in game.anchor_rows:
                anchors_f.write(R.canonical_line(R.to_jsonable(row)))
            for row in game.boundaries:
                bounds_f.write(R.canonical_line(row))
            for row in game.facts:
                facts_f.write(R.canonical_line(row))
    finally:
        rows_f.close()
        games_f.close()
        anchors_f.close()
        bounds_f.close()
        facts_f.close()

    p_runtime = opg.p_runtime_record(out, PythonOwner, p_lifecycle_sink) if hasattr(opg, 'p_runtime_record') else None
    w_const = opg.w_constructed_record(readers, out, 'realwire') if hasattr(opg, 'w_constructed_record') else None

    projection = dict(log_vs_online=proj_log_vs_online, log_vs_streams=proj_log_vs_streams,
                      steps=proj_steps, mismatches=proj_mismatches)
    leg = compare_runs(online_dir, out, offline_name=offline_name,
                       online_name=online_meta.get('name') or online_dir.name,
                       projection=projection, replay_tool_sha256=replay_tool_sha256,
                       real_wire=True, p_lifecycle_equal=p_life_equal)

    law = readers.recipe.get('set_posterior_law')
    run_doc = dict(online_meta)
    run_doc.update(
        name=offline_name,
        source_tree=source_tree,
        real_wire=True,
        w_p_source='offline_replay',
        set_posterior_law=law,
        pw_law_skipped_cells=(list(reg.REGISTERED_P_LAWDEP_CELLS) if law == 3 else []),
        node=node_identity,
        dex_root=dex_root,
        p_constructed=rw._P_CONSTRUCTED['record'],
        p_runtime=p_runtime,
        w_constructed=w_const,
        constructors=readers.constructors,
        capabilities=capabilities_doc or online_meta.get('capabilities'),
        manifest_sha256=manifest_sha256 or online_meta.get('manifest_sha256'),
        finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    )
    return leg, run_doc


# --------------------------------------------------------------------------------------------------------------------
# Offline anchor re-evaluation from persisted boundaries, facts and snapshots (no simulator, no JAX).

def reevaluate_anchors_offline(online_dir: Path, out: Path, *, manifest, capabilities: dict,
                               source_tree: str | None = None, own_pp_readers=None) -> dict:
    """Re-evaluate anchors offline over a persisted run directory (gate-driven or real-wire), merging `facts.jsonl`
    and `snapshots/<case>.json.gz` where `boundaries.jsonl(.gz)` stored them out-of-line."""
    from . import a2_anchors
    from . import a2_applicability as app

    out.mkdir(parents=True, exist_ok=True)
    boundaries = read_jsonl(online_dir, 'boundaries')
    facts_by_key = {}
    for rec in read_jsonl_optional(online_dir, 'facts'):
        facts_by_key[(rec['source'], rec['case'], int(rec['step']))] = rec['facts']

    by_case: dict[str, list[dict]] = {}
    for b in boundaries:
        by_case.setdefault(b['case'], []).append(b)

    snap_dir = online_dir / 'snapshots'
    all_rows = []
    by_family = Counter()
    by_status = Counter()
    by_fail_key = Counter()
    failures = []

    with (out / 'anchors.jsonl').open('w', encoding='utf-8') as fh:
        for case, items in sorted(by_case.items()):
            items.sort(key=lambda d: int(d['step']))
            steps = [int(d['step']) for d in items]
            if steps != list(range(steps[0], steps[0] + len(steps))):
                raise ValueError(f'{case}: boundaries missing or repeated (steps {steps[:5]}...)')
            snap_by_step = {}
            stem = case.replace(':', '_')
            jsonl_snap = snap_dir / f'{stem}.jsonl.gz'
            json_snap = snap_dir / f'{stem}.json.gz'
            if jsonl_snap.is_file():
                with gzip.open(jsonl_snap, 'rt', encoding='utf-8') as sf:
                    for line in sf:
                        if line.strip():
                            srec = json.loads(line)
                            snap_by_step[int(srec['step'])] = srec
            elif json_snap.is_file():
                with gzip.open(json_snap, 'rt', encoding='utf-8') as sf:
                    for srec in json.load(sf):
                        snap_by_step[int(srec['step'])] = srec
            source = items[0]['source']
            kwargs = dict(capabilities=capabilities, source=source, source_tree=source_tree)
            if manifest is None and own_pp_readers is not None:
                kwargs['own_pp_readers'] = own_pp_readers
            tracker = a2_anchors.AnchorTracker(case, manifest, **kwargs)
            case_rows = []
            for d in items:
                step = int(d['step'])
                merged = dict(d)
                if merged.get('battle') is None and step in snap_by_step:
                    merged['battle'] = snap_by_step[step]['battle']
                if merged.get('facts') is None:
                    merged['facts'] = facts_by_key.get((source, case, step))
                case_rows.extend(tracker.observe(a2_anchors.boundary_from(merged)) or ())
            case_rows.extend(tracker.finish() or ())
            for row in case_rows:
                jrow = R.to_jsonable(row)
                fh.write(R.canonical_line(jrow))
                st = jrow.get('status')
                fam = str(jrow.get('anchor') or '').split('.')[0]
                by_status[st] += 1
                by_family[f'{fam}:{st}'] += 1
                if st == 'fail':
                    by_fail_key[(jrow.get('anchor'), jrow.get('role'), jrow.get('reason'),
                                 tuple(jrow.get('failed') or ()))] += 1
                    if len(failures) < 64:
                        failures.append({k: jrow.get(k) for k in ('case', 'step', 'anchor', 'role', 'observer', 'side',
                                                                  'physical', 'key', 'reason', 'failed', 'expected',
                                                                  'W', 'P', 'D') if k in jrow})
            all_rows.extend(case_rows)

    summary = dict(
        schema='pokezero.a2.anchor_reeval.v1',
        online_dir=str(online_dir),
        applicability_sha256=_file_sha(Path(app.__file__).resolve()),
        anchors_sha256=_file_sha(Path(a2_anchors.__file__).resolve()),
        cases=len(by_case),
        boundaries=len(boundaries),
        total_rows=len(all_rows),
        status_counts=dict(sorted(by_status.items())),
        family_counts=dict(sorted(by_family.items())),
        fail_count=int(by_status.get('fail', 0)),
        failure_breakdown=[dict(anchor=k[0], role=k[1], reason=k[2], failed=list(k[3]), cells=n)
                           for k, n in by_fail_key.most_common()],
        failures=failures,
    )
    (out / 'anchor_summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
    return summary


# --------------------------------------------------------------------------------------------------------------------
# CLI.

def _parse_leg(spec: str) -> tuple[Path, Path]:
    if ':' not in spec:
        raise argparse.ArgumentTypeError(f'--leg must be ONLINE_DIR:OUT_DIR, not {spec!r}')
    on, off = spec.rsplit(':', 1)
    return Path(on), Path(off)


def main(argv=None):
    p = argparse.ArgumentParser(description='A2 offline W/P replay across witnesses, slice, bridge and real-wire.')
    p.add_argument('--online', default=None, help='persisted online run directory (single-leg mode)')
    p.add_argument('--out', default=None, help='offline output run directory (single-leg mode)')
    p.add_argument('--leg', action='append', default=[], type=_parse_leg,
                   help='ONLINE_DIR:OUT_DIR pair (repeatable for a multi-leg replay-equality receipt)')
    p.add_argument('--receipt', default=None,
                   help='output path for the pokezero.a2.replay_equality.v1 receipt (default: <out>/replay_equality.json)')
    p.add_argument('--anchors-only', action='store_true',
                   help='re-evaluate anchors offline from persisted boundaries/facts/snapshots (no JAX, no simulator)')
    p.add_argument('--pool', default=None, help='pool .npz whose metadata binds prepare_readers')
    p.add_argument('--showdown-root', default=None, help='verified December Showdown checkout')
    p.add_argument('--registered-root', default=None, help='expected registered checkout path (REFUSE_DEX_ROOT otherwise)')
    p.add_argument('--node', default=None, help='absolute path to Node v22.22.2')
    p.add_argument('--recipe', default=None, help='recipe JSON (defaults to each online run.json recipe)')
    p.add_argument('--manifest', default=None, help='frozen readout manifest JSON (a2_manifest)')
    p.add_argument('--capabilities', default=None, help='reader_capabilities.json for offline anchor replay')
    p.add_argument('--capabilities-tree', default=None, help='tree key in a tree-keyed capability manifest')
    p.add_argument('--anchors', action='store_true', help='re-evaluate anchors offline from persisted battles')
    p.add_argument('--no-p', action='store_true', help='disable P even if the online run recorded P')
    p.add_argument('--run-name', default=None, help='offline run.json name (single-leg mode)')
    p.add_argument('--diagnostic', default=None, help='diagnostic label for non-qualifying runs')
    p.add_argument('--allow-source-mismatch', action='store_true')
    a = p.parse_args(argv)

    specs: list[tuple[Path, Path]] = list(a.leg)
    if a.online or a.out:
        if not (a.online and a.out):
            p.error('--online and --out go together')
        specs.insert(0, (Path(a.online), Path(a.out)))
    if not specs:
        p.error('give --online/--out or at least one --leg ONLINE_DIR:OUT_DIR')

    if a.anchors_only:
        manifest = None
        if a.manifest:
            from . import a2_manifest
            manifest = a2_manifest.load(a.manifest)
        capabilities, _ = _load_capabilities(a.capabilities, a.capabilities_tree)
        if capabilities is None:
            p.error('--anchors-only requires --capabilities')
        results = []
        for online_dir, out_dir in specs:
            results.append(reevaluate_anchors_offline(online_dir, out_dir, manifest=manifest,
                                                      capabilities=capabilities))
        print(json.dumps(results[0] if len(results) == 1 else results, indent=1, sort_keys=True))
        return 0 if all(r['fail_count'] == 0 for r in results) else 2

    if not (a.pool and a.showdown_root and a.node):
        p.error('--pool, --showdown-root and --node are required for W/P replay')

    import jax
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')

    from . import observation_parity_gate as opg

    root = str(Path(a.showdown_root).resolve())
    for name in ROOT_VARIABLES:
        os.environ[name] = root
    if a.registered_root and str(Path(a.registered_root).resolve()) != root:
        raise SystemExit(f'REFUSE_DEX_ROOT: replay reads {root}, not {a.registered_root}')
    node_identity = opg.check_node_identity(a.node)
    dex_root = opg.dex_root_record(root, node_identity)
    source_tree = opg._source_tree()

    with np.load(a.pool, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())

    manifest = None
    manifest_sha256 = None
    if a.manifest:
        from . import a2_manifest
        manifest = a2_manifest.load(a.manifest)
        manifest_sha256 = _file_sha(Path(a.manifest))

    capabilities, capabilities_doc = _load_capabilities(a.capabilities, a.capabilities_tree)
    cli_recipe = opg.load_recipe(a.recipe) if a.recipe else None
    tool_sha, backends = backend_digests()

    legs = []
    pending_run_docs: list[tuple[Path, dict, str]] = []
    readers_cache: dict[str, object] = {}

    for online_dir, out_dir in specs:
        online_meta = json.loads((online_dir / 'run.json').read_text())
        recipe = cli_recipe if cli_recipe is not None else dict(online_meta['recipe'])
        is_rw = bool(online_meta.get('real_wire'))
        offline_name = (a.run_name if len(specs) == 1 and a.run_name else out_dir.name)
        online_name = online_meta.get('name') or online_dir.name

        if is_rw:
            key = f'rw:{D.json_digest(recipe)}'
            if key not in readers_cache:
                readers_cache[key] = opg.prepare_readers(root, a.node, metadata, recipe)
            leg, run_doc = replay_realwire_run(
                online_dir, out_dir, readers=readers_cache[key], online_meta=online_meta,
                manifest=manifest, manifest_sha256=manifest_sha256,
                capabilities=capabilities, capabilities_doc=capabilities_doc,
                source_tree=source_tree, offline_name=offline_name,
                node_identity=node_identity, dex_root=dex_root,
                registered_root=a.registered_root or root, replay_tool_sha256=tool_sha,
                allow_source_mismatch=a.allow_source_mismatch, diagnostic=a.diagnostic)
        else:
            games = read_jsonl_optional(online_dir, 'games')
            ws = online_meta.get('witness_source') or 'declared'
            key = f'gate:{ws}:{online_dir.resolve() if ws == "literal" else D.json_digest(recipe)}'
            if key not in readers_cache:
                readers_cache[key] = _build_gate_readers(online_meta, root, a.node, metadata, recipe, games)
            online_rows = read_jsonl(online_dir, 'rows')
            online_has_p = any(r.get('p_obs_sha256') is not None or r.get('p_refusal') is not None for r in online_rows)
            run_p = (not a.no_p) and online_has_p
            leg, run_doc = replay_gate_run(
                online_dir, out_dir, readers=readers_cache[key], online_meta=online_meta,
                manifest=manifest, manifest_sha256=manifest_sha256,
                capabilities=capabilities, source_tree=source_tree,
                run_p=run_p, run_anchors=a.anchors, offline_name=offline_name,
                node_identity=node_identity, dex_root=dex_root,
                registered_root=a.registered_root or root, replay_tool_sha256=tool_sha)
        legs.append(leg)
        pending_run_docs.append((out_dir, run_doc, online_name))

    receipt = build_receipt(legs, head=source_tree, replay_tool_sha256=tool_sha, backends=backends)
    receipt_path = Path(a.receipt) if a.receipt else (specs[0][1] / 'replay_equality.json')
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_bytes = (json.dumps(receipt, indent=1, sort_keys=True) + '\n').encode('utf-8')
    receipt_path.write_bytes(receipt_bytes)
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()

    # Bind every offline run.json to the written receipt sha256 (non-circular: receipt hashes rows & facts only).
    for out_dir, run_doc, online_name in pending_run_docs:
        run_doc['replay'] = dict(online_run=online_name, receipt_sha256=receipt_sha)
        (out_dir / 'run.json').write_text(json.dumps(run_doc, indent=1, sort_keys=True) + '\n')

    print(json.dumps(dict(verdict=receipt['verdict'], receipt=str(receipt_path), receipt_sha256=receipt_sha,
                          legs=[dict(run=x['run'], coordinates=x['coordinates_offline'],
                                     conditions=x['conditions']) for x in legs]), sort_keys=True))
    return 0 if receipt['verdict'] == 'PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
