"""Feature repack: the only publisher of calculator-on reply rows.

A committed calculator-off record is read through its pinned dataset and
manifest and re-verified by the shared committed-record verifier. Its
calculator features come from LOADING the one qualified serialized executable
by its bytes and identity digests on the selected accelerator; nothing here
compiles the kernel. The record is republished, unchanged apart from the added
``v5_calc.`` columns, into a calculator-on declaration that binds the
calculator-off dataset and each consumed record's content digest.

The pinned qualification document, selected through the calculator-on target,
is the qualification authority for the executable. The executable's own
manifest state is a producer-written field and is not consulted as authority.
As elsewhere in this package, these are integrity checks against mistakes and
substitution, not a security boundary against hostile code in the producer.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import tempfile

import numpy as np

from . import v5_reply_contract as c, v5_reply_data as data
from .v5_reply_calculator import positive_zero, require_fit_target

RECEIPT_SCHEMA = 'pokezero.reply.loaded-features.v1'
EXECUTION_SCHEMA = 'pokezero.reply.prepared-source.v1'
MAX_EXECUTABLE_BYTES = 512 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024


def _refused(*args, **kwargs):
    raise c.DatasetError('repack capabilities are produced only by the feature repack route')


@dataclass(frozen=True, init=False)
class ExecutedFeatures:
    """Owned immutable output of the loaded qualified executable for one record's rows."""
    _raw: bytes
    _receipt: bytes
    __init__ = _refused

    @property
    def receipt(self): return c.document(self._receipt)

    def arrays(self): return data.read_arrays(self._raw)


@dataclass(frozen=True, init=False)
class LoadedCalculator:
    """One loaded executable on one accelerator; constructed only by load_calculator."""
    __init__ = _refused

    @property
    def target(self): return c.document(self._target_raw)

    @property
    def qualification(self): return c.document(self._proof_raw)

    @c.entrance
    def __call__(self, arrays):
        """B's preparer semantics exactly, executed by the loaded program."""
        import jax
        from pokezero import v5_calc_model as layer
        target = self.target; proof = self.qualification
        c.require(not jax.config.jax_enable_x64
            and jax.config.jax_default_matmul_precision == target['matmul_precision'],
            'calculator configuration changed')
        c.require(type(arrays) is dict and all(isinstance(v, np.ndarray) for v in arrays.values()),
                  'calculator input arrays required')
        arrays = {k: np.frombuffer(v.tobytes(), dtype=v.dtype).reshape(v.shape) for k, v in arrays.items()}
        inputs_sha256 = data.array_digest(arrays)
        cats, nums = arrays['categorical_ids'], arrays['numeric_features']
        n = len(cats)
        c.require(cats.shape == (n, 29, 41) and cats.dtype == np.int32
            and nums.shape == (n, 29, 132) and nums.dtype == np.float32
            and np.isfinite(nums).all() and (cats >= 0).all() and n > 0,
            'calculator observation shape, dtype or values differ')
        c.require(not any(k.startswith(layer.STORE_PREFIX) for k in arrays), 'calculator inputs already prepared')
        chunk = target['chunk']; out = {}
        for start in range(0, n, chunk):
            cc = cats[start:start+chunk]; x = nums[start:start+chunk].copy()
            x[:, :23, 34:36] = 0; count = len(cc)
            if count < chunk:
                cc = np.concatenate((cc, np.repeat(cc[:1], chunk-count, axis=0)))
                x = np.concatenate((x, np.repeat(x[:1], chunk-count, axis=0)))
            features = jax.device_get(self._executable(jax.device_put(cc, self._device), jax.device_put(x, self._device)))
            c.require(type(features) is dict and type(features.get('index')) is dict, 'executable output layout differs')
            flat = {k: v for k, v in features.items() if k != 'index'}
            flat.update({'index.'+k: v for k, v in features['index'].items()})
            for k, v in flat.items():
                value = positive_zero(np.asarray(v)[:count])
                if value.dtype.kind == 'f': value = value.astype(np.float32)
                out.setdefault(layer.STORE_PREFIX+k, []).append(value)
        result = dict(arrays, **{k: np.concatenate(v) for k, v in out.items()})
        buffer = io.BytesIO(); np.savez_compressed(buffer, **result)
        sealed = object.__new__(ExecutedFeatures)
        object.__setattr__(sealed, '_raw', buffer.getvalue())
        object.__setattr__(sealed, '_receipt', c.canonical(dict(schema=RECEIPT_SCHEMA, target=target,
            executable_sha256=proof['executable_sha256'], executable_identity_sha256=proof['executable_identity_sha256'],
            device_kind=self._device.device_kind, rows=n, inputs_sha256=inputs_sha256,
            outputs_sha256=data.array_digest(result))))
        return sealed


@c.entrance
def load_calculator(directory, *, expected_identity, target, qualification, device):
    """Load the qualified executable by its digests through the adapter's device-checked loader.

    ``target`` and ``qualification`` are mandatory external pins (the target pins
    the qualification bytes; the qualification pins the executable's bytes and
    canonical identity). ``expected_identity`` must hash to the qualified identity.
    """
    import jax
    import jaxlib
    from . import offline_target
    from .v5_reply_calculator import kernel_identity
    proof = require_fit_target(target, expected_target=target, qualification=qualification)
    target = c.document(c.canonical(target))
    identity = c.document(c.canonical(expected_identity))
    key = hashlib.sha256(c.canonical(identity)).hexdigest()
    c.require(key == proof['executable_identity_sha256'], 'executable identity differs from its qualification')
    runtime = identity['runtime']; chunk = target['chunk']
    c.require(runtime['jax'] == target['jax'] == jax.__version__ and runtime['jaxlib'] == target['jaxlib'] == jaxlib.__version__,
              'executable runtime differs from the qualified target')
    c.require(identity['signature'][1] == [[[chunk, 29, 41], 'int32', False, None], [[chunk, 29, 132], 'float32', False, None]],
              'executable signature differs from the qualified chunk')
    c.require(target['kernel_sha256'] == kernel_identity(), 'calculator source differs from the qualified kernel')
    c.require(not jax.config.jax_enable_x64 and jax.config.jax_default_matmul_precision == target['matmul_precision'],
              'calculator precision differs')
    artifact = Path(directory)/key
    manifest_raw = c.read_bytes(artifact/'manifest.json', limit=MAX_MANIFEST_BYTES)
    executable_raw = c.read_bytes(artifact/'executable.jax', limit=MAX_EXECUTABLE_BYTES, expected=proof['executable_sha256'])
    manifest = c.document(manifest_raw, max_bytes=MAX_MANIFEST_BYTES)
    c.require(type(manifest) is dict and manifest.get('key') == key
        and manifest.get('executable_sha256') == proof['executable_sha256']
        and manifest.get('state') in ('compiled_unqualified', 'qualified'), 'executable manifest differs from its qualification')
    c.require(getattr(device, 'platform', None) == 'gpu' and getattr(device, 'device_kind', None) == target['device_class'],
              'qualified accelerator device required')
    # Load exactly the bytes hashed above from a private copy. The adapter rechecks
    # identity, runtime, attached target, bytes and envelope, and never compiles.
    # qualification_only=True: the pinned qualification document checked above is
    # the authority; the producer-written manifest state is neither trusted nor changed.
    with tempfile.TemporaryDirectory(prefix='reply-executable-') as temporary:
        copied = Path(temporary)/key; copied.mkdir()
        data.atomic_bytes(copied/'manifest.json', manifest_raw)
        data.atomic_bytes(copied/'executable.jax', executable_raw)
        try:
            executable = offline_target.read_executable(temporary, expected_identity=identity, device=device,
                                                        qualification_only=True)
        except offline_target.OfflineTargetError as error:
            raise c.DatasetError('qualified executable refused: ' + str(error)) from error
    result = object.__new__(LoadedCalculator)
    object.__setattr__(result, '_target_raw', c.canonical(target))
    object.__setattr__(result, '_proof_raw', c.canonical(proof))
    object.__setattr__(result, '_device', device)
    object.__setattr__(result, '_executable', executable)
    object.__setattr__(result, '_manifest_state', manifest['state'])
    return result


@c.entrance
def declaration(source_dataset, manifest, *, manifest_sha256, calculator, preparation):
    """Draft the calculator-on declaration for one committed calculator-off manifest.

    Returns (raw declaration bytes, its expected binding). ``begin`` independently
    re-verifies every binding; this only writes it down.
    """
    c.require(type(source_dataset) is data.Dataset, 'verified calculator-off dataset required')
    raw = c.pinned_bytes(manifest, limit=c.MAX_INVENTORY, expected=manifest_sha256)
    records = c.document(raw, max_bytes=c.MAX_INVENTORY)['records']
    declared = source_dataset.read()
    binding = dict(declared['binding'], calculator=calculator, preparation=preparation)
    result = dict(declared, binding=binding, repack=dict(schema=c.REPACK_SCHEMA,
        source_dataset_sha256=source_dataset.sha256, source_manifest_sha256=manifest_sha256,
        source_content_sha256=[c.digest(r['content_sha256']) for r in records]))
    return c.canonical(result), binding


@dataclass(frozen=True, init=False)
class Repack:
    """A verified calculator-off snapshot paired with its calculator-on repack declaration."""
    __init__ = _refused

    @property
    def dataset(self): return self._dataset

    @property
    def source_dataset(self): return self._source

    def count(self): return len(self._snapshot._records)

    def close(self): self._snapshot.close()
    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    @c.entrance
    def record(self, ordinal):
        """Re-verify one committed calculator-off record from the private snapshot copy."""
        c.integer(ordinal, high=self.count()-1)
        entry = c.document(self._snapshot._records[ordinal])
        root = self._snapshot._root/entry['shard_key']
        record, arrays = data.verify_committed_record(c.read_bytes(root/'record.json', limit=c.MAX_DOCUMENT),
            c.read_bytes(root/'rows.npz', limit=c.MAX_ARRAY_BYTES), dataset=self._source, manifest_entry=entry)
        c.require(record['content_sha256'] == self._dataset._declared['repack']['source_content_sha256'][ordinal],
                  'committed calculator-off record differs from the repack declaration')
        c.require(type(record['execution']) is dict, 'committed calculator-off execution required')
        return record, arrays

    @c.entrance
    def publish(self, directory, features, *, ordinal):
        """Publish one calculator-on record; the only calculator-on row publisher."""
        record, arrays = self.record(ordinal)
        source = record['execution']; binding = self._dataset._declared['binding']; proof = c.document(self._proof_raw)
        if record['rows']:
            c.require(type(features) is ExecutedFeatures, 'features from the loaded qualified executable required')
            receipt = features.receipt
            c.require(receipt['schema'] == RECEIPT_SCHEMA and receipt['target'] == binding['preparation']
                and receipt['executable_sha256'] == proof['executable_sha256']
                and receipt['executable_identity_sha256'] == proof['executable_identity_sha256'],
                'features were not produced by the qualified executable')
            c.require(receipt['inputs_sha256'] == source['outputs_sha256'] == data.array_digest(arrays),
                      "features' input digest differs from the committed record's output digest")
            out = features.arrays()
            c.require(data.array_digest(out) == receipt['outputs_sha256']
                and data.array_digest({k: v for k, v in out.items() if not k.startswith('v5_calc.')}) == source['outputs_sha256'],
                'repacked arrays differ from the committed record and its features')
        else:
            c.require(features is None, 'a record without rows takes no calculator features')
            out = dict(arrays, **{k: np.empty((0,)+shape, dtype) for k, (shape, dtype) in c.row_layout(binding).items()
                                  if k.startswith('v5_calc.')})
        execution = dict(schema=EXECUTION_SCHEMA, source_archive_sha256=binding['source_archive_sha256'],
            resources_sha256=c.sha(binding['resources']), target=binding['preparation'],
            inputs_sha256=source['outputs_sha256'], outputs_sha256=data.array_digest(out))
        c.require(source['source_archive_sha256'] == execution['source_archive_sha256']
            and source['resources_sha256'] == execution['resources_sha256'], 'calculator-off execution identity differs')
        # A Foul Play record of a replay-bound inventory carries its verified request annotation through unchanged
        # (refusals and exclusions included); every other record carries none. data verifies both sides.
        if data.fp_annotated(self._dataset._declared, self._dataset._declared['games'][ordinal]):
            c.require('annotations' in source, 'the calculator-off Foul Play record lacks its required request annotation')
            execution['annotations'] = source['annotations']
        else:
            c.require('annotations' not in source, 'only Foul Play records of a replay-bound inventory carry the request annotation')
        return data._save(directory, out, dataset=self._dataset, ordinal=ordinal, census=record['census'],
                          status=record['status'], execution=execution)


@c.entrance
def begin(manifest, *, source_dataset, manifest_sha256, dataset, qualification):
    """Open a repack: every pin is mandatory and every committed source record is verified."""
    from . import v5_reply_store as store
    c.require(type(source_dataset) is data.Dataset and type(dataset) is data.Dataset, 'verified datasets required')
    off = source_dataset._declared; on = dataset._declared
    c.require(off['purpose'] == 'prepared' and off['binding']['preparation'] is None,
              'repack source must be a prepared calculator-off dataset')
    c.require(on['purpose'] == 'prepared' and on['binding']['preparation'] is not None and 'repack' in on,
              'calculator-on feature repack declaration required')
    repack = on['repack']
    c.require(repack['source_dataset_sha256'] == source_dataset.sha256
        and repack['source_manifest_sha256'] == c.digest(manifest_sha256),
        'repack declaration binds a different calculator-off dataset or manifest')
    same = {k: v for k, v in on.items() if k != 'repack'}
    same['binding'] = dict(on['binding'], calculator=None, preparation=None)
    c.require(same == off, 'calculator-on declaration differs from its calculator-off source beyond the calculator')
    preparation = on['binding']['preparation']
    proof = require_fit_target(preparation, expected_target=preparation, qualification=qualification)
    snapshot = store.snapshot(manifest, dataset=source_dataset, expected_sha256=manifest_sha256)
    try:
        c.require([c.document(r)['content_sha256'] for r in snapshot._records] == repack['source_content_sha256'],
                  'committed calculator-off records differ from the repack declaration')
        result = object.__new__(Repack)
        object.__setattr__(result, '_source', source_dataset)
        object.__setattr__(result, '_dataset', dataset)
        object.__setattr__(result, '_snapshot', snapshot)
        object.__setattr__(result, '_proof_raw', c.canonical(proof))
        return result
    except BaseException:
        snapshot.close()
        raise


@c.entrance
def repack_store(directory, *, repack, calculator):
    """Repack every committed record with the loaded executable, then publish the manifest."""
    c.require(type(repack) is Repack and type(calculator) is LoadedCalculator, 'repack and loaded calculator required')
    for ordinal in range(repack.count()):
        record, arrays = repack.record(ordinal)
        repack.publish(directory, calculator(arrays) if record['rows'] else None, ordinal=ordinal)
    return data.publish_manifest(directory, dataset=repack.dataset)
