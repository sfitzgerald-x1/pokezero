"""Explicit execution and serving target for prepared reply calculator inputs.

An unqualified diagnostic has no fitting or export capability. Production requires an
independently pinned qualification of this preparer and the serving entry point,
not just a hash of a plausible-looking CPU recipe.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import v5_reply_contract as contract

RECIPE = 'serving-jax-positive-zero-v2'
ZERO_POLICY = 'positive-zero-after-feature-quantization'
TARGET_KEYS = ('recipe', 'mode', 'platform', 'device_class', 'precision', 'matmul_precision',
    'chunk', 'tail_padding', 'zero_policy', 'jax', 'jaxlib', 'kernel_sha256',
    'tables_sha256', 'qualification_sha256')


class CalculatorError(contract.DatasetError):
    """Invalid preparation target or incompatible calculator input."""


def boundary(fn):
    import functools
    @functools.wraps(fn)
    def checked(*args, **kwargs):
        try:
            return contract.entrance(fn)(*args, **kwargs)
        except contract.DatasetError as error:
            raise CalculatorError(str(error)) from error
    return checked


@boundary
def validate_target(target):
    contract.keys(target, TARGET_KEYS)
    contract.require(target['recipe'] == RECIPE and target['zero_policy'] == ZERO_POLICY
        and target['tail_padding'] == 'repeat-first-row' and target['precision'] == 'float32'
        and target['matmul_precision'] == 'highest', 'calculator execution contract differs')
    contract.integer(target['chunk'], low=2, high=4096)
    for key in ('jax', 'jaxlib', 'device_class'):
        contract.require(type(target[key]) is str and 0 < len(target[key]) <= 128, 'explicit runtime and device class required')
    for key in ('kernel_sha256', 'tables_sha256'): contract.digest(target[key])
    if target['mode'] == 'diagnostic':
        # GPU diagnostics permit measuring the real preparer before a production
        # qualification exists. Neither CPU nor GPU diagnostics confer fit rights.
        contract.require(target['platform'] in ('cpu', 'cuda')
            and (target['device_class'] == 'cpu') == (target['platform'] == 'cpu')
            and target['qualification_sha256'] is None, 'diagnostics cannot claim qualification')
    else:
        contract.require(target['mode'] == 'production' and target['platform'] == 'cuda'
            and target['device_class'] != 'cpu', 'explicit serving accelerator target required')
        contract.digest(target['qualification_sha256'])
    return target


QUALIFICATION_SCHEMA = 'pokezero.reply.calculator-qualification.v2'
QUALIFICATION_SCOPE = 'loaded-executable-preparer/full-server'
QUALIFICATION_KEYS = ('schema', 'target', 'scope', 'passed', 'evidence_sha256', 'preparer_sha256',
                      'serving_sha256', 'executable_sha256', 'executable_identity_sha256')


@boundary
def require_fit_target(target, *, expected_target, qualification):
    """No device discovery; check externally selected target and evidence bytes.

    The pinned qualification is the authority for the one serialized executable
    that may produce fit-capable features (by its bytes and identity digests),
    loaded by the feature repack, never a fresh compilation of the kernel.
    """
    validate_target(target)
    contract.require(target == expected_target and target['mode'] == 'production',
                     'diagnostic or different calculator target cannot be fitted or exported')
    contract.require(type(qualification) is bytes
        and hashlib.sha256(qualification).hexdigest() == target['qualification_sha256'],
        'independently pinned calculator qualification required')
    proof = contract.document(qualification)
    contract.keys(proof, QUALIFICATION_KEYS)
    contract.require(proof['schema'] == QUALIFICATION_SCHEMA
        and proof['target'] == {k: v for k, v in target.items() if k != 'qualification_sha256'}
        and proof['scope'] == QUALIFICATION_SCOPE and proof['passed'] is True,
        'qualification does not cover the loaded preparer and full serving')
    for k in ('evidence_sha256', 'preparer_sha256', 'serving_sha256', 'executable_sha256',
              'executable_identity_sha256'): contract.digest(proof[k])
    preparer = Path(__file__).with_name('v5_reply_repack.py').read_bytes()
    contract.require(proof['preparer_sha256'] == hashlib.sha256(preparer).hexdigest(),
                     'qualified preparer implementation differs')
    return proof


def kernel_identity():
    from pokezero import damage_calc, v5_calc, v5_calc_classes, v5_calc_model
    result = hashlib.sha256()
    for module in (v5_calc_model, v5_calc, v5_calc_classes, damage_calc):
        result.update(module.__name__.encode() + b'\0' + Path(module.__file__).read_bytes() + b'\0')
    result.update(contract.canonical(dict(field=v5_calc.field_columns(),
        held=v5_calc.HELD_ITEM_COLUMN, layout=damage_calc.LAYOUT)))
    return result.hexdigest()


@boundary
def positive_zero(value):
    value = np.asarray(value)
    contract.require(value.dtype.kind in 'bif', 'calculator numeric, index or mask required')
    if value.dtype.kind != 'f': return value
    contract.require(np.isfinite(value).all(), 'nonfinite calculator output')
    result = value.copy(); result[result == 0] = 0
    return result


@dataclass(frozen=True, init=False)
class PreparedFeatures:
    """Owned immutable result of execution, not a declaration pasted onto arrays."""
    _raw: bytes
    _receipt: bytes

    def __init__(self, *args, **kwargs):
        raise CalculatorError('prepared features are produced only by calculator execution')

    @property
    def receipt(self): return contract.document(self._receipt)

    def arrays(self):
        from .v5_reply_data import read_arrays
        return read_arrays(self._raw)


def _seal_features(arrays, target, inputs_sha256):
    from .v5_reply_data import array_digest
    buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays)
    result = object.__new__(PreparedFeatures)
    object.__setattr__(result, '_raw', buffer.getvalue())
    object.__setattr__(result, '_receipt', contract.canonical(dict(target=target,
        inputs_sha256=inputs_sha256, outputs_sha256=array_digest(arrays))))
    return result


@dataclass(frozen=True, init=False)
class Calculator:
    """One explicit target, fixed-shape JAX program and frozen tables per build."""
    @boundary
    def __init__(self, tables, *, target, qualification=None):
        import jax
        import jaxlib
        from pokezero import damage_calc, v5_calc_model as layer, v5_calc_classes
        validate_target(target)
        # A fresh compilation is diagnostic only. Production features come only
        # from the qualified serialized executable that v5_reply_repack loads.
        contract.require(target['mode'] == 'diagnostic',
                         'production calculator features come only from the loaded qualified executable')
        contract.require(target['kernel_sha256'] == kernel_identity()
            and target['tables_sha256'] == v5_calc_classes.tables_sha256(tables)
            and target['jax'] == jax.__version__ and target['jaxlib'] == jaxlib.__version__,
            'preparation source, tables or runtime differs from selected target')
        contract.require(not jax.config.jax_enable_x64
            and jax.config.jax_default_matmul_precision == target['matmul_precision'],
            'calculator precision differs')
        devices = jax.devices(target['platform'])
        contract.require(len(devices) == 1, 'exactly one selected calculator device required')
        device = devices[0]
        device_class = 'cpu' if device.platform == 'cpu' else device.device_kind
        contract.require(device_class == target['device_class'], 'calculator device class differs')
        object.__setattr__(self, '_target_raw', contract.canonical(target))
        object.__setattr__(self, '_device', device)
        object.__setattr__(self, '_chunk', target['chunk'])
        frozen = {k: jax.device_put(np.array(v, copy=True), device) for k, v in tables.items()}
        object.__setattr__(self, '_function', jax.jit(
            lambda cats, numeric: layer.features_of(cats, numeric, frozen, damage_calc.JaxOps())))

    @property
    def target(self): return contract.document(self._target_raw)

    @boundary
    def __call__(self, data):
        import jax
        from pokezero import v5_calc_model as layer
        contract.require(not jax.config.jax_enable_x64
            and jax.config.jax_default_matmul_precision == self.target['matmul_precision'],
            'calculator configuration changed')
        from .v5_reply_data import array_digest
        data = {k: np.frombuffer(v.tobytes(), dtype=v.dtype).reshape(v.shape) for k, v in data.items()}
        inputs_sha256 = array_digest(data)
        cats, nums = data['categorical_ids'], data['numeric_features']
        n = len(cats)
        contract.require(cats.shape == (n, 29, 41) and cats.dtype == np.int32
            and nums.shape == (n, 29, 132) and nums.dtype == np.float32
            and np.isfinite(nums).all() and (cats >= 0).all() and n > 0,
            'calculator observation shape, dtype or values differ')
        contract.require(not any(k.startswith(layer.STORE_PREFIX) for k in data), 'calculator inputs already prepared')
        out = {}
        for start in range(0, n, self._chunk):
            c = cats[start:start+self._chunk]; x = nums[start:start+self._chunk].copy()
            x[:, :23, 34:36] = 0; count = len(c)
            if count < self._chunk:
                c = np.concatenate((c, np.repeat(c[:1], self._chunk-count, axis=0)))
                x = np.concatenate((x, np.repeat(x[:1], self._chunk-count, axis=0)))
            features = jax.device_get(self._function(jax.device_put(c, self._device), jax.device_put(x, self._device)))
            flat = {k: v for k, v in features.items() if k != 'index'}
            flat.update({'index.'+k: v for k, v in features['index'].items()})
            for k, v in flat.items():
                value = positive_zero(v[:count])
                if value.dtype.kind == 'f': value = value.astype(np.float32)
                out.setdefault(layer.STORE_PREFIX+k, []).append(value)
        arrays = dict(data, **{k: np.concatenate(v) for k, v in out.items()})
        return _seal_features(arrays, self.target, inputs_sha256)
