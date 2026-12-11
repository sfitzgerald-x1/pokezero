"""CPU preparation and immutable shard manifests for v5 reply supervision.

Prepared calculator groups are the full model inputs. This boundary runs before
training, so a learner never occupies an accelerator while rebuilding replays.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .v5_reply_views import SCHEMA

OBSERVATIONS = ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal_action_mask', 'switch_targets')
FITTING_POPULATION = 'legal-full-label-and-move-partial-v1'


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def opponent_type(rating, *, foulplay=False):
    if foulplay:
        return 5
    if rating <= 0:
        return 1
    return 2 if rating < 1200 else 3 if rating < 1500 else 4


def columns(rows, *, foulplay=False):
    if not rows:
        raise ValueError('nonempty complete replay rows required')
    result = {k: np.stack([r['obs'][k] for r in rows]) for k in OBSERVATIONS}
    for key in ('label', 'forced', 'locked', 'turn', 'kind', 'seat', 'replay', 'vintage', 'rating', 'imputation', 'censor'):
        result[key] = np.asarray([r[key] for r in rows])
    result['opponent_type'] = np.asarray([opponent_type(r['rating'], foulplay=foulplay) for r in rows], np.int64)
    result['numeric_features'][:, :23, 34:36] = 0
    return result


def fitting_masks(data):
    """Exact fitting population, shared by CPU preparation and the learner."""
    from .v5_reply_metrics import decision_mask
    from .g3rb_views import CENSORS
    full = decision_mask(data)
    partial = np.isin(data['censor'], [CENSORS.index('cant'), CENSORS.index('fainted_before_acting')])
    partial &= (np.asarray(data['label']) < 0) & data['legal_action_mask'][:, :4].any(-1)
    return full | partial, partial


def select_fitting_rows(data):
    """Omit only rows that the learner never consumes, before costly packing."""
    take, _ = fitting_masks(data)
    return {key: value[take] for key, value in data.items()}


def prepare_calculator(data, tables, *, chunk=16):
    from pokezero import v5_calc_model as calc
    from pokezero.damage_calc import NumpyOps
    if chunk <= 0:
        raise ValueError('positive CPU preparation chunk required')
    out = {}
    for start in range(0, len(data['label']), chunk):
        numeric = data['numeric_features'][start:start+chunk].copy()
        numeric[:, :23, 34:36] = 0
        features = calc.features_of(data['categorical_ids'][start:start+chunk], numeric, tables, NumpyOps())
        index = features.pop('index')
        flat = {calc.STORE_PREFIX + k: v for k, v in features.items()}
        flat.update({calc.STORE_PREFIX + calc.INDEX_PREFIX + k: v for k, v in index.items()})
        for key, value in flat.items():
            array = np.asarray(value)
            # Retain fp32; fp16 preparation would fail the served/calculated gate.
            if array.dtype.kind == 'f':
                array = array.astype(np.float32)
                if not np.isfinite(array).all():
                    raise ValueError('nonfinite prepared calculator inputs')
            out.setdefault(key, []).append(array)
    return dict(data, **{k: np.concatenate(v) for k, v in out.items()})


def replay_census(raw, stored_rows):
    from .g3rb_views import CENSORS
    result = dict(raw_decisions=len(raw['label']), decisions=stored_rows, verified_replays=1,
                  accepted=int(stored_rows > 0), no_fitting_decisions=int(stored_rows == 0))
    for index, count in zip(*np.unique(raw['censor'], return_counts=True)):
        result['censor:' + CENSORS[int(index)]] = int(count)
    return result


def save_shard(path, data, *, split, groups, binding, census=None, source_groups=None):
    """Publish a shard and its record together; retries cannot orphan the data."""
    path = Path(path)
    if split not in ('train', 'validation', 'holdout') or len(groups) != len(data['label']):
        raise ValueError('explicit split and row-aligned game/replay groups required')
    arrays = dict(data, group=np.asarray(groups, dtype='U'))
    source_groups = sorted(set(groups if source_groups is None else source_groups))
    if not set(groups).issubset(source_groups):
        raise ValueError('stored groups differ from replay source groups')
    census = {} if census is None else census
    fingerprint = hashlib.sha256(json.dumps(dict(split=split, binding=binding, census=census,
                                                source_groups=source_groups), sort_keys=True).encode())
    for key, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        fingerprint.update(json.dumps([key, str(value.dtype), value.shape]).encode())
        fingerprint.update(value.tobytes())
    digest = fingerprint.hexdigest()
    bundle = path.with_name(path.name + '.bundle')
    if path.exists():
        raise FileExistsError('unversioned pre-bundle shard exists: ' + str(path))
    if bundle.exists():
        record = json.loads((bundle / 'record.json').read_text())
        if record.get('content_sha256') != digest or file_digest(record['path']) != record['sha256']:
            raise ValueError('existing reply shard differs or is corrupt')
        return record
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory(prefix='.reply-shard-', dir=path.parent) as temp:
        staged = Path(temp) / 'bundle'; staged.mkdir()
        with (staged / 'rows.npz').open('xb') as f:
            np.savez_compressed(f, **arrays)
        record = dict(schema=SCHEMA, path=str((bundle / 'rows.npz').resolve()),
            sha256=file_digest(staged / 'rows.npz'), split=split, rows=len(groups), binding=binding,
            content_sha256=digest, shard_key=path.name, census=census, source_groups=source_groups)
        (staged / 'record.json').write_text(json.dumps(record, sort_keys=True))
        staged.rename(bundle)
    return record


def recover_manifest(directory):
    """Rebuild the append-only progress index from atomically committed bundles."""
    directory = Path(directory)
    if any(directory.glob('*.npz')):
        raise ValueError('pre-bundle shards require a fresh output directory')
    records = [json.loads(path.read_text()) for path in sorted(directory.glob('*.npz.bundle/record.json'))]
    for record in records:
        if record.get('schema') != SCHEMA or file_digest(record['path']) != record['sha256']:
            raise ValueError('committed reply shard differs or is corrupt')
    temporary = directory / 'manifest.jsonl.partial'
    with temporary.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + '\n')
    temporary.replace(directory / 'manifest.jsonl')
    return {record['shard_key']: record for record in records}


def load_manifest(path, *, splits=('train', 'validation'), materialize=None):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not records or any(r.get('schema') != SCHEMA for r in records):
        raise ValueError('versioned v5 reply shard manifest required')
    bindings = {json.dumps(r['binding'], sort_keys=True) for r in records}
    if len(bindings) != 1:
        raise ValueError('view/calculator bindings differ across shards')
    buckets, seen = {}, {}
    target = Path(materialize) if materialize is not None else None
    if target is not None:
        target.mkdir(parents=True, exist_ok=False)
    # Check separation across ALL manifest splits, even a held-out split that is
    # deliberately not materialized for training. Groups are namespaced by data
    # origin; FP callers must use seed cluster, never file name or run name.
    for record in records:
        shard = Path(record['path'])
        if file_digest(shard) != record['sha256']:
            raise ValueError('reply shard digest differs')
        with np.load(shard, allow_pickle=False) as z:
            groups = z['group']
            if len(groups) != record['rows']:
                raise ValueError('reply shard row count differs')
            for group in set(groups.tolist()) | set(record.get('source_groups', [])):
                previous = seen.setdefault(group, record['split'])
                if previous != record['split']:
                    raise ValueError('replay/seed group crosses split: ' + group)
            if record['rows'] > 0 and record['split'] in splits:
                buckets.setdefault(record['split'], []).append(record if target is not None else {k: z[k] for k in z.files})
    output = {}
    for split in splits:
        shards = buckets.get(split, [])
        if not shards:
            raise ValueError('empty requested split: ' + split)
        if target is None:
            keys = set(shards[0])
            if any(set(shard) != keys for shard in shards):
                raise ValueError('reply shard columns differ')
            output[split] = {k: np.concatenate([shard[k] for shard in shards]) for k in keys}
        else:
            from .v5_reply_store import materialize_split
            output[split] = materialize_split(shards, target / split)
    binding = json.loads(next(iter(bindings)))
    if target is not None:
        record = dict(schema=SCHEMA, binding=binding,
            manifest_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), splits={}, blobs={})
        for split, arrays in output.items():
            record['splits'][split] = {key: dict(shape=list(value.shape), dtype=str(value.dtype),
                bytes=(target / split / (key + '.npy')).stat().st_size,
                mtime_ns=(target / split / (key + '.npy')).stat().st_mtime_ns,
                sha256=file_digest(target / split / (key + '.npy'))) for key, value in arrays.items()}
            record['blobs'][split] = {key: dict(shape=list(value.shape), dtype=str(value.dtype),
                bytes=(target / split / 'blobs' / (key + '.npy')).stat().st_size,
                mtime_ns=(target / split / 'blobs' / (key + '.npy')).stat().st_mtime_ns,
                sha256=file_digest(target / split / 'blobs' / (key + '.npy')))
                for key, value in getattr(arrays, 'blobs', {}).items()}
        (target / 'store.json').write_text(json.dumps(record, sort_keys=True, indent=2))
    return output, binding


def load_store(directory, *, manifest_sha256):
    """Memory-map an already CPU-prepared store; never concatenate on a GPU job."""
    directory = Path(directory)
    record = json.loads((directory / 'store.json').read_text())
    if record['schema'] != SCHEMA or record['manifest_sha256'] != manifest_sha256:
        raise ValueError('prepared store manifest differs')
    sets = {}
    for split, columns in record['splits'].items():
        sets[split] = {}
        for key, layout in columns.items():
            path = directory / split / (key + '.npy')
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            if (list(value.shape) != layout['shape'] or str(value.dtype) != layout['dtype']
                    or path.stat().st_size != layout['bytes'] or path.stat().st_mtime_ns != layout['mtime_ns']):
                raise ValueError('prepared store layout differs')
            sets[split][key] = value
        blobs = {}
        for key, layout in record.get('blobs', {}).get(split, {}).items():
            path = directory / split / 'blobs' / (key + '.npy')
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            if (list(value.shape) != layout['shape'] or str(value.dtype) != layout['dtype']
                    or path.stat().st_size != layout['bytes'] or path.stat().st_mtime_ns != layout['mtime_ns']):
                raise ValueError('prepared calculator blob layout differs')
            blobs[key] = value
        if blobs:
            from .v5_reply_store import PackedColumns
            sets[split] = PackedColumns(sets[split], blobs)
    return sets, record['binding']


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest'); parser.add_argument('out')
    args = parser.parse_args()
    load_manifest(args.manifest, materialize=args.out)
