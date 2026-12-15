"""Lossless, memory-mapped reply inputs with sparse calculator blocks.

Only already-quantized calculator floats are narrowed, after an exact round trip
check. Sparse blocks use the calculator's existing bitwise packing contract.
Ordinary observation floats retain their full precision.
"""
from __future__ import annotations

import numpy as np


class PackedColumns(dict):
    def __init__(self, columns, blobs):
        super().__init__(columns)
        self.blobs = blobs


def narrow(key, value):
    value = np.asarray(value)
    if key.startswith('v5_calc.') and value.dtype.kind == 'f':
        small = value.astype(np.float16)
        restored = small.astype(value.dtype)
        if (not np.isfinite(value).all() or not np.array_equal(restored, value)
                or not np.array_equal(np.signbit(restored), np.signbit(value))):
            raise ValueError('calculator input is not exactly representable: ' + key)
        return small
    if value.dtype.kind in 'iu' and value.size:
        lo, hi = int(value.min()), int(value.max())
        candidates = (np.uint8, np.uint16, np.uint32, np.uint64) if lo >= 0 else (np.int8, np.int16, np.int32, np.int64)
        for dtype in candidates:
            bounds = np.iinfo(dtype)
            if lo >= bounds.min and hi <= bounds.max:
                return value.astype(dtype)
    return value


def pack(data):
    import torch
    from pokezero import v5_calc_model as layer
    rows = {k: narrow(k, v) for k, v in data.items() if k != 'group'}
    flat = {k: torch.as_tensor(v) for k, v in rows.items() if k.startswith(layer.STORE_PREFIX)}
    if not flat:
        return rows, {}
    # _unit_live is bit-based and supports the calculator's bool/half blocks.
    packed, blobs = layer.pack_chunk(flat)
    result = {k: v for k, v in rows.items() if not k.startswith(layer.STORE_PREFIX)}
    result.update({k: v.numpy() for k, v in packed.items()})
    return result, {k: v.numpy() for k, v in blobs.items()}


def materialize_split(shards, directory):
    """Two bounded passes: count sparse blocks/dtypes, then stream into maps."""
    from pathlib import Path
    from pokezero import v5_calc_model as layer
    directory = Path(directory); directory.mkdir()
    (directory / 'blobs').mkdir()
    total = sum(record['rows'] for record in shards)
    layouts, blob_layouts, blob_counts = {}, {}, {}
    expected = None
    for record in shards:
        with np.load(record['path'], allow_pickle=False) as z:
            rows, blobs = pack({k: z[k] for k in z.files})
        keys = (set(rows), set(blobs))
        if expected is None:
            expected = keys
        elif keys != expected:
            raise ValueError('reply shard columns differ')
        for values, layouts_ in ((rows, layouts), (blobs, blob_layouts)):
            for key, value in values.items():
                shape, dtype = layouts_.get(key, (value.shape[1:], value.dtype))
                if shape != value.shape[1:]:
                    raise ValueError('reply shard column layout differs')
                layouts_[key] = (shape, np.promote_types(dtype, value.dtype))
        for key, value in blobs.items():
            blob_counts[key] = blob_counts.get(key, 0) + len(value)
    for unit in layer.PACKED:
        count = layer.PACK_PREFIX + unit + '.count'
        if count in layouts:
            layouts.pop(count)
            layouts[layer.PACK_PREFIX + unit + '.base'] = ((), np.dtype('int64'))
    arrays = {k: np.lib.format.open_memmap(directory / (k + '.npy'), mode='w+', dtype=dtype,
        shape=(total,) + shape) for k, (shape, dtype) in layouts.items()}
    blob_arrays = {k: np.lib.format.open_memmap(directory / 'blobs' / (k + '.npy'), mode='w+',
        dtype=dtype, shape=(blob_counts[k] + 1,) + shape) for k, (shape, dtype) in blob_layouts.items()}
    offset, offsets = 0, {k: 0 for k in blobs}
    for record in shards:
        with np.load(record['path'], allow_pickle=False) as z:
            rows, blobs = pack({k: z[k] for k in z.files})
        for unit, members in layer.PACKED.items():
            count_key = layer.PACK_PREFIX + unit + '.count'
            if count_key in rows:
                count = rows.pop(count_key)
                start = offsets[unit + '.' + next(iter(members))]
                rows[layer.PACK_PREFIX + unit + '.base'] = np.cumsum(count, dtype=np.int64) - count + start
        for key, value in rows.items():
            arrays[key][offset:offset+record['rows']] = value
        offset += record['rows']
        for key, value in blobs.items():
            blob_arrays[key][offsets[key]:offsets[key]+len(value)] = value
            offsets[key] += len(value)
    for value in blob_arrays.values():
        value[-1] = 0
    for value in (*arrays.values(), *blob_arrays.values()):
        value.flush()
    return PackedColumns(arrays, blob_arrays)


def batch(data, indices):
    """Gather only this minibatch's packed blocks on the CPU, never the whole store."""
    from pokezero import v5_calc_model as layer
    rows = {k: value[indices] for k, value in data.items() if k.startswith((layer.STORE_PREFIX, layer.PACK_PREFIX))}
    if not getattr(data, 'blobs', None):
        return rows
    for unit, members in layer.PACKED.items():
        rank = rows.pop(layer.PACK_PREFIX + unit + '.rank').astype(np.int64)
        base = rows.pop(layer.PACK_PREFIX + unit + '.base').astype(np.int64)
        address = base.reshape((-1,) + (1,) * (rank.ndim - 1)) + rank
        # Every blob has an appended all-zero block. Missing blocks point there.
        for key in list(members) + (['desc_theirs'] if unit == 'theirs' else []):
            blob = data.blobs[unit + '.' + key]
            dense = blob[np.where(rank >= 0, address, len(blob) - 1)]
            if key == 'desc_theirs':
                rows[layer.STORE_PREFIX + 'move_desc'] = np.concatenate([rows.pop(layer.PACK_PREFIX + 'desc_own'), dense], axis=1)
            else:
                perm = members[key]
                rows[layer.STORE_PREFIX + key] = dense.transpose([perm.index(axis) for axis in range(len(perm))])
    return rows
