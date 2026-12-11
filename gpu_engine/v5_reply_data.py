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


def save_shard(path, data, *, split, groups, binding):
    path = Path(path)
    if split not in ('train', 'validation', 'holdout') or len(groups) != len(data['label']):
        raise ValueError('explicit split and row-aligned game/replay groups required')
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez(f, **data, group=np.asarray(groups, dtype='U'))
    return dict(schema=SCHEMA, path=str(path.resolve()), sha256=file_digest(path),
                split=split, rows=len(groups), binding=binding)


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
            for group in set(groups.tolist()):
                previous = seen.setdefault(group, record['split'])
                if previous != record['split']:
                    raise ValueError('replay/seed group crosses split: ' + group)
            if record['split'] in splits:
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
            directory = target / split; directory.mkdir()
            total = sum(record['rows'] for record in shards)
            with np.load(shards[0]['path'], allow_pickle=False) as first:
                # Groups are already audited; variable-length strings need not
                # occupy the learner store or truncate another shard's names.
                keys = set(first.files) - {'group'}
                arrays = {k: np.lib.format.open_memmap(directory / (k + '.npy'), mode='w+',
                    dtype=first[k].dtype, shape=(total,) + first[k].shape[1:]) for k in keys}
            offset = 0
            for record in shards:
                with np.load(record['path'], allow_pickle=False) as shard:
                    if set(shard.files) - {'group'} != keys:
                        raise ValueError('reply shard columns differ')
                    for key in keys:
                        value = shard[key]
                        if value.dtype != arrays[key].dtype or value.shape[1:] != arrays[key].shape[1:]:
                            raise ValueError('reply shard column layout differs')
                        arrays[key][offset:offset+record['rows']] = value
                offset += record['rows']
            for value in arrays.values():
                value.flush()
            output[split] = arrays
    binding = json.loads(next(iter(bindings)))
    if target is not None:
        record = dict(schema=SCHEMA, binding=binding,
            manifest_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), splits={})
        for split, arrays in output.items():
            record['splits'][split] = {key: dict(shape=list(value.shape), dtype=str(value.dtype),
                bytes=(target / split / (key + '.npy')).stat().st_size,
                mtime_ns=(target / split / (key + '.npy')).stat().st_mtime_ns,
                sha256=file_digest(target / split / (key + '.npy'))) for key, value in arrays.items()}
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
    return sets, record['binding']


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest'); parser.add_argument('out')
    args = parser.parse_args()
    load_manifest(args.manifest, materialize=args.out)
