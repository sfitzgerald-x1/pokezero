"""Mechanical proof for a re-derived stored-state expectation (gpu_engine.table_gate_fixture.STORED_STATE_FIELDS).

When a change to the encoder's request handling moves the encoding of the committed fixture's stored states, the
registered expectation is re-derived, and this tool shows mechanically what moved. Two steps, each in its own tree:

    # the tree whose encoding the registered expectation was derived from
    python -m gpu_engine.table_gate_stored_proof dump BEFORE.npz
    # the integrated tree
    python -m gpu_engine.table_gate_stored_proof prove BEFORE.npz --expectation NEW.json --report REPORT.json

``dump`` encodes the stored states with this tree's tables (bundle A, encoder only), refuses unless the encoding
reproduces the registered per-field expectation, and writes the rows. ``prove`` encodes the same stored states in this
tree, requires the same decision rows (step, game, seat), diffs every row field by field, classifies each (state, seat)
with this tree's request law (``gpu_engine.request_law.seat_requests`` on the stored state: waiting or suspended), and
writes the re-derived expectation (the schema of STORED_STATE_FIELDS) and a report with the old and new digests and
the counts. Exit 0: every changed row is on a waiting or suspended seat; 1: a row changed on another seat (listed);
2: refused (BEFORE is not the registered encoding, or the rows are not the same decision rows).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

COORDINATES = ('game', 'step', 'seat')
EXPECTATION_SCHEMA = 'pokezero.table_gate.stored_state_expectation.v1'
PROVEN, CHANGED_ELSEWHERE, REFUSED = 0, 1, 2


def rows_of(encoded):
    """The decision coordinates and observation fields of an encoder-only encoding, as host arrays."""
    rows = {name: np.ascontiguousarray(np.asarray(getattr(encoded, name))) for name in COORDINATES}
    rows.update({name: np.ascontiguousarray(np.asarray(value)) for name, value in encoded.observation.items()})
    return rows


def seat_law_marks(snap, seat_requests):
    """{(step, game, seat): (waiting, suspended)} for every seat of every stored state, by ``seat_requests`` (the
    request law of the tree that runs it: ``gpu_engine.request_law.seat_requests``)."""
    marks = {}
    for t, state in zip(np.asarray(snap.steps).tolist(), snap.states):
        hp = np.take_along_axis(np.asarray(state.hp), np.clip(np.asarray(state.active), 0, 5)[..., None], axis=2)[..., 0]
        law = seat_requests(state, hp=hp, done=np.asarray(state.done), xp=np)
        waiting = np.asarray(law.waiting, bool)
        suspended = np.zeros_like(waiting) if law.suspended is None else np.asarray(law.suspended, bool)
        for game in range(waiting.shape[0]):
            for seat in range(waiting.shape[1]):
                marks[(int(t), game, seat)] = (bool(waiting[game, seat]), bool(suspended[game, seat]))
    return marks


def _bytes_by_row(value, n):
    flat = np.ascontiguousarray(value).reshape(n, -1)
    return flat if flat.dtype.kind == 'b' else flat.view(np.uint8)


def prove_rows(before, after, marks, fixture):
    """(exit code, report, expectation text or None) for BEFORE and AFTER rows and the seats' request-law marks.

    ``fixture`` is gpu_engine.table_gate_fixture: its registered STORED_STATE_FIELDS bind BEFORE, and its field
    digest computes the new expectation."""
    registered = {name: (kind, sha) for name, kind, sha in fixture.STORED_STATE_FIELDS}
    if set(before) != set(registered) or set(after) != set(registered):
        return REFUSED, dict(refused='the rows are not the registered fields'), None
    old = {name: fixture._stored_state_field_digest(name, kind, before[name]) for name, (kind, _) in registered.items()}
    if old != {name: sha for name, (_, sha) in registered.items()}:
        return REFUSED, dict(refused='BEFORE is not the encoding the registered expectation was derived from'), None
    if any(before[c].shape != after[c].shape or not np.array_equal(before[c], after[c]) for c in COORDINATES):
        return REFUSED, dict(refused='the encodings are not of the same decision rows (step, game, seat)'), None
    n = len(after['step'])
    changed, per_field = set(), {}
    for name in sorted(set(registered) - set(COORDINATES)):
        if before[name].shape != after[name].shape or before[name].dtype != after[name].dtype:
            return REFUSED, dict(refused=f'field {name} changed shape or dtype'), None
        rows = np.flatnonzero(np.any(_bytes_by_row(before[name], n) != _bytes_by_row(after[name], n), axis=1))
        if rows.size:
            per_field[name] = int(rows.size)
            changed.update(int(i) for i in rows)
    keys = [(int(after['step'][i]), int(after['game'][i]), int(after['seat'][i])) for i in range(n)]
    missing = sorted({keys[i] for i in changed} - set(marks))
    if missing:
        return REFUSED, dict(refused='changed rows the request law does not cover', pairs=missing[:20]), None
    on_law = [keys[i] for i in sorted(changed) if any(marks[keys[i]])]
    elsewhere = [keys[i] for i in sorted(changed) if not any(marks[keys[i]])]
    new = {name: fixture._stored_state_field_digest(name, kind, after[name]) for name, (kind, _) in registered.items()}
    expectation = dict(schema=EXPECTATION_SCHEMA, states_from=fixture.STORED_STATE_SNAPSHOT_SHA256, states=n,
                       steps=sorted({k[0] for k in keys}),
                       fields=[[name, kind, new[name]] for name, kind, _ in fixture.STORED_STATE_FIELDS])
    text = json.dumps(expectation, indent=1, sort_keys=True) + '\n'
    report = dict(
        proven=not elsewhere, old_digests=old, new_digests=new,
        fields_changed=sorted(name for name in old if old[name] != new[name]),
        rows_changed_per_field=per_field,
        changed_state_seat_pairs=len(changed),
        changed_on_waiting_or_suspended=len(on_law), changed_on_waiting_or_suspended_pairs=on_law,
        changed_elsewhere=len(elsewhere), changed_elsewhere_pairs=elsewhere[:50],
        stored_rows=n,
        stored_rows_marked_waiting=sum(marks[k][0] for k in keys if k in marks),
        stored_rows_marked_suspended=sum(marks[k][1] for k in keys if k in marks),
        state_seat_pairs=len(marks),
        state_seat_pairs_marked_waiting=sum(w for w, _ in marks.values()),
        state_seat_pairs_marked_suspended=sum(s for _, s in marks.values()),
        expectation_sha256=hashlib.sha256(text.encode()).hexdigest())
    return (PROVEN if not elsewhere else CHANGED_ELSEWHERE), report, text


def _encode():
    from gpu_engine import table_gate as G, table_gate_fixture as F
    from gpu_engine.table_gate_world import CorpusWorld, FIXTURE

    class World(CorpusWorld):
        _cache = {}
    World.build()
    snap, _ = G.load_snapshot(FIXTURE, *World.templates())
    if G.snapshot_digest(snap) != F.STORED_STATE_SNAPSHOT_SHA256:
        raise ValueError('the committed fixture is not the registered stored states')
    return F, snap, G.encode_snapshot(snap, World.engine_tables, World.bundle_a)


def dump(out):
    F, _, encoded = _encode()
    rows = rows_of(encoded)
    found = F.stored_state_field_digests(encoded)
    mismatch = sorted(name for name, _, sha in F.STORED_STATE_FIELDS if found[name] != sha)
    if mismatch:
        print(json.dumps(dict(refused='this tree does not reproduce the registered expectation', fields=mismatch)))
        return REFUSED
    np.savez_compressed(out, **rows)
    print(json.dumps(dict(dumped=str(out), states=int(len(rows['step'])), digests=found,
                          sha256=hashlib.sha256(Path(out).read_bytes()).hexdigest()), sort_keys=True))
    return PROVEN


def prove(before_path, expectation_out, report_out):
    from gpu_engine import request_law
    F, snap, encoded = _encode()
    with np.load(before_path, allow_pickle=False) as data:
        before = {name: data[name] for name in data.files}
    code, report, text = prove_rows(before, rows_of(encoded), seat_law_marks(snap, request_law.seat_requests), F)
    report = dict(report, before_sha256=hashlib.sha256(Path(before_path).read_bytes()).hexdigest())
    if text is not None:
        Path(expectation_out).write_text(text)
    Path(report_out).write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('old_digests', 'new_digests')}, sort_keys=True))
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    d = sub.add_parser('dump')
    d.add_argument('out')
    p = sub.add_parser('prove')
    p.add_argument('before')
    p.add_argument('--expectation', required=True)
    p.add_argument('--report', required=True)
    args = parser.parse_args(argv)
    if args.command == 'dump':
        return dump(args.out)
    return prove(args.before, args.expectation, args.report)


if __name__ == '__main__':
    sys.exit(main())
