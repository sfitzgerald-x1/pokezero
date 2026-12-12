"""Snapshot-backed reply store, with one verification path and atomic publication.

The store retains the committed bundles and a compact row-identity sidecar.
Consumers never verify a source path and then reopen that path for fitting:
verified bytes are copied to an owned snapshot and all minibatches use it.
This format favours bounded per-game decoding over a second integrity protocol.
"""
from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import io
from pathlib import Path
import tempfile

import numpy as np

from . import v5_reply_contract as c, v5_reply_data as data

STORE_SCHEMA = 'pokezero.reply.store.v2'


class Snapshot:
    """A bounded disk snapshot of verified source bytes; close after use.

    The in-process cache contains at most two decoded bundles. Snapshot copies
    are private to this object and their bytes are rechecked before decoding.
    Dataset provenance/censuses are not added to training batches or receipts.
    """
    def __init__(self, dataset, manifest_raw, temporary, records):
        self._dataset = dataset
        self._manifest_raw = manifest_raw
        self._manifest_sha256 = hashlib.sha256(manifest_raw).hexdigest()
        self._temporary = temporary
        self._root = Path(temporary.name)
        self._records = tuple(c.canonical(r) for r in records)
        self._cache = OrderedDict()
        self._index = {}
        self._allowed_roles = frozenset(c.ROLES)
        self._purpose = 'inspect'
        for role in c.ROLES:
            selected = [r for r in records if r['split'] == role and r['rows']]
            stops = np.cumsum([r['rows'] for r in selected], dtype=np.int64).tolist()
            self._index[role] = (tuple(c.canonical(r) for r in selected), tuple(stops))
        from types import MappingProxyType
        self._index = MappingProxyType(self._index)

    @property
    def records(self): return [c.document(r) for r in self._records]
    @property
    def dataset(self): return self._dataset
    @property
    def manifest_raw(self): return self._manifest_raw
    @property
    def manifest_sha256(self): return self._manifest_sha256
    @property
    def allowed_roles(self): return self._allowed_roles
    @property
    def purpose(self): return self._purpose

    def close(self):
        self._cache.clear(); self._temporary.cleanup()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    @c.entrance
    def count(self, role):
        c.require(role in c.ROLES, 'unknown role')
        stops = self._index[role][1]
        return stops[-1] if stops else 0

    def _arrays(self, record_raw):
        identity = hashlib.sha256(record_raw).digest()
        record = c.document(record_raw)
        if identity not in self._cache:
            root = self._root/record['shard_key']
            _, arrays = data.verify_committed_record(
                c.read_bytes(root/'record.json', limit=c.MAX_DOCUMENT),
                c.read_bytes(root/'rows.npz', limit=c.MAX_ARRAY_BYTES), dataset=self.dataset,
                manifest_entry=record)
            self._cache[identity] = arrays
            if len(self._cache) > 2: self._cache.popitem(last=False)
        self._cache.move_to_end(identity)
        return self._cache[identity]

    @c.entrance
    def batch(self, role, indices):
        c.require(role in self.allowed_roles, 'role is not permitted for this consumer')
        indices = np.asarray(indices)
        c.require(indices.ndim == 1 and indices.dtype.kind in 'iu'
            and len(indices) <= c.MAX_ROWS and ((indices >= 0) & (indices < self.count(role))).all(),
            'bounded in-role minibatch indices required')
        declared = self.dataset._declared; layout = c.row_layout(declared['binding'])
        output = {k: np.empty((len(indices),)+shape, dtype) for k, (shape, dtype) in layout.items()}
        records, stops = self._index[role]
        grouped = {}
        for position, index in enumerate(indices):
            shard = bisect.bisect_right(stops, int(index))
            grouped.setdefault(shard, []).append((position, int(index)-(stops[shard-1] if shard else 0)))
        for shard, positions in grouped.items():
            arrays = self._arrays(records[shard])
            dest, source = np.asarray(positions).T
            for name in output: output[name][dest] = arrays[name][source]
        return output

    def fitting_receipt(self):
        """Only fit identities; audit/reconciliation ledgers stay in the store."""
        c.require(getattr(self, 'purpose', None) == 'fit', 'inspection is not a fitting receipt')
        return dict(dataset_sha256=self.dataset.sha256, manifest_sha256=self.manifest_sha256,
                    row_counts={r: self.count(r) for r in ('train', 'validation')})


@c.entrance
def snapshot(manifest, *, dataset, expected_sha256):
    """Consume each manifest and shard once, validating every declared role."""
    manifest = Path(manifest)
    raw = c.pinned_bytes(manifest, limit=c.MAX_INVENTORY, expected=expected_sha256)
    obj = c.document(raw, max_bytes=c.MAX_INVENTORY)
    c.keys(obj, ('schema', 'dataset_sha256', 'records'))
    c.require(obj['schema'] == data.MANIFEST_SCHEMA and obj['dataset_sha256'] == dataset.sha256
        and type(obj['records']) is list, 'manifest dataset differs')
    declared = dataset._declared; records = obj['records']
    c.require(len(records) == len(declared['games']), 'complete dataset role inventory required')
    temporary = tempfile.TemporaryDirectory(prefix='reply-snapshot-')
    target = Path(temporary.name)
    try:
        row_ids = set()
        for ordinal, entry in enumerate(records):
            c.keys(entry, data.RECORD_KEYS)
            c.require(type(entry['ordinal']) is int and entry['ordinal'] == ordinal
                and entry['shard_key'] == f'{ordinal:08d}.bundle', 'duplicate, missing or reordered game record')
            bundle = manifest.parent/entry['shard_key']
            record_raw = c.read_bytes(bundle/'record.json', limit=c.MAX_DOCUMENT)
            arrays_raw = c.read_bytes(bundle/'rows.npz', limit=c.MAX_ARRAY_BYTES)
            record, arrays = data.verify_committed_record(record_raw, arrays_raw,
                dataset=dataset, manifest_entry=entry)
            ids = {value.tobytes() for value in arrays['row_id']}
            c.require(not row_ids.intersection(ids), 'duplicate row across dataset records')
            row_ids.update(ids)
            copied = target/record['shard_key']; copied.mkdir()
            data.atomic_bytes(copied/'record.json', record_raw)
            data.atomic_bytes(copied/'rows.npz', arrays_raw)
        return Snapshot(dataset, raw, temporary, records)
    except BaseException:
        temporary.cleanup()
        raise


def _sidecar(source):
    """Fixed-width row hashes and source ordinals, including role via declaration."""
    total = sum(record['rows'] for record in source.records)
    output = np.empty((total, 40), dtype=np.uint8); offset = 0
    for record_raw in source._records:
        record = c.document(record_raw)
        arrays = source._arrays(record_raw); n = record['rows']
        output[offset:offset+n, :32] = arrays['row_id']
        output[offset:offset+n, 32:] = np.asarray([record['ordinal']], dtype='<u8').view(np.uint8)
        offset += n
    return output


@c.entrance
def materialize(manifest, directory, *, dataset, manifest_sha256):
    """Verify all roles, stage the consumed snapshot, then publish by rename."""
    c.digest(manifest_sha256)
    directory = Path(directory)
    c.require(not directory.exists(), 'store already exists')
    directory.parent.mkdir(parents=True, exist_ok=True)
    with snapshot(manifest, dataset=dataset, expected_sha256=manifest_sha256) as source:
        c.require(source.count('train') > 0 and source.count('validation') > 0,
                  'nonempty train and validation populations required')
        with tempfile.TemporaryDirectory(prefix='.reply-store-', dir=directory.parent) as temp:
            staged = Path(temp)/'complete'; staged.mkdir()
            data.atomic_bytes(staged/'dataset.json', dataset.raw)
            data.atomic_bytes(staged/'manifest.json', source.manifest_raw)
            for record in source.records:
                original = source._root/record['shard_key']; dest = staged/record['shard_key']; dest.mkdir()
                # Copy the owned snapshot, never the source paths. The copy is
                # verified again below by the same committed-record verifier.
                rb = c.read_bytes(original/'record.json', limit=c.MAX_DOCUMENT)
                ab = c.read_bytes(original/'rows.npz', limit=c.MAX_ARRAY_BYTES)
                data.verify_committed_record(rb, ab, dataset=dataset, manifest_entry=record)
                data.atomic_bytes(dest/'record.json', rb); data.atomic_bytes(dest/'rows.npz', ab)
            buffer = io.BytesIO(); np.save(buffer, _sidecar(source), allow_pickle=False)
            sidecar = buffer.getvalue(); data.atomic_bytes(staged/'row-identity.npy', sidecar)
            record = dict(schema=STORE_SCHEMA, dataset_sha256=dataset.sha256,
                manifest_sha256=source.manifest_sha256, identity_sha256=hashlib.sha256(sidecar).hexdigest(),
                rows=sum(r['rows'] for r in source.records))
            raw = c.canonical(record); data.atomic_bytes(staged/'store.json', raw)
            staged.rename(directory)
    return hashlib.sha256(raw).hexdigest()


@c.entrance
def load_store(directory, *, store_sha256, dataset_sha256, expected_binding,
               purpose, expected_target=None, qualification=None):
    """Trainer's loader and diagnostic loader share the exact same verifier.

    Production calculator inputs additionally require independent qualification.
    ``purpose`` is mandatory: a diagnostic load is never a fitting capability.
    """
    c.digest(store_sha256); c.digest(dataset_sha256)
    directory = Path(directory)
    c.require(purpose in ('fit', 'inspect'), 'explicit store consumption purpose required')
    raw = c.pinned_bytes(directory/'store.json', limit=4096, expected=store_sha256)
    record = c.document(raw)
    c.keys(record, ('schema', 'dataset_sha256', 'manifest_sha256', 'identity_sha256', 'rows'))
    c.require(record['schema'] == STORE_SCHEMA and record['dataset_sha256'] == dataset_sha256,
              'store dataset binding differs')
    for key in ('dataset_sha256', 'manifest_sha256', 'identity_sha256'): c.digest(record[key])
    dataset = data.load_dataset(directory/'dataset.json', expected_sha256=dataset_sha256,
                                expected_binding=expected_binding)
    if purpose == 'fit':
        c.require(dataset._declared['purpose'] == 'prepared', 'raw diagnostic datasets cannot be fitted')
        c.require(all(game['imputations'] == 1 for game in dataset._declared['games']
                      if game['role'] in ('train', 'validation')),
                  'replicated audit imputations cannot be fitted')
        if expected_binding['preparation'] is not None:
            from .v5_reply_calculator import require_fit_target
            require_fit_target(expected_binding['preparation'], expected_target=expected_target, qualification=qualification)
    source = snapshot(directory/'manifest.json', dataset=dataset, expected_sha256=record['manifest_sha256'])
    try:
        identity = c.pinned_bytes(directory/'row-identity.npy', limit=c.MAX_ARRAY_BYTES,
                                expected=record['identity_sha256'])
        buffer = io.BytesIO(); np.save(buffer, _sidecar(source), allow_pickle=False)
        c.require(identity == buffer.getvalue() and type(record['rows']) is int
            and record['rows'] == sum(r['rows'] for r in source.records), 'store row identity sidecar differs')
        c.require(source.count('train') and source.count('validation'), 'empty fit role')
        source._purpose = purpose
        source._allowed_roles = frozenset(('train', 'validation')) if purpose == 'fit' else frozenset(c.ROLES)
        return source
    except BaseException:
        source.close()
        raise
