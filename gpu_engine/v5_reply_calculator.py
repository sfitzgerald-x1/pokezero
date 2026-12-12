"""Prepared reply features from the serving calculator's JAX implementation.

The caller selects and qualifies the execution platform. Replay construction,
packing, and publication remain separate from calculator execution.
"""
from __future__ import annotations

import numpy as np

RECIPE = 'serving-jax-positive-zero-v1'
ZERO_POLICY = 'positive-zero-after-feature-quantization'


def positive_zero(value):
    """Canonicalize floating zero signs without changing nonzero values."""
    value = np.asarray(value)
    if value.dtype.kind != 'f':
        return value
    if not np.isfinite(value).all():
        raise ValueError('nonfinite prepared calculator inputs')
    result = value.copy()
    result[result == 0] = 0
    return result


def validate_binding(binding):
    """Refuse legacy or ambiguous calculator preparation at the fit boundary."""
    if (not isinstance(binding, dict) or binding.get('recipe') != RECIPE
            or binding.get('zero_policy') != ZERO_POLICY
            or binding.get('platform') not in ('cpu', 'cuda')
            or type(binding.get('chunk')) is not int or binding['chunk'] < 2
            or binding.get('tail_padding') != 'repeat-first-row'
            or not all(isinstance(binding.get(key), str) and binding[key]
                       for key in ('jax', 'jaxlib', 'kernel_sha256'))
            or len(binding['kernel_sha256']) != 64
            or set(binding['kernel_sha256']) - set('0123456789abcdef')):
        raise ValueError('calculator preparation recipe differs')


class Calculator:
    """Reuse one fixed-shape JAX program across replay shards.

    Tables are copied to the selected device once and closed over just as in the
    actor's preparation path. The final chunk is padded by its own first row;
    only original rows are returned. Content, indices, and feature quantization
    come from ``features_of`` rather than a second calculator implementation.
    """

    def __init__(self, tables, *, chunk=64, platform='cpu'):
        if type(chunk) is not int or chunk < 2:
            raise ValueError('calculator chunk must be an integer of at least two')
        if platform not in ('cpu', 'cuda'):
            raise ValueError('explicit CPU or CUDA calculator platform required')
        import hashlib
        from pathlib import Path
        import jax
        import jaxlib
        from pokezero import damage_calc, v5_calc, v5_calc_model as calc
        if jax.config.jax_enable_x64 or jax.config.jax_default_matmul_precision != 'highest':
            raise ValueError('calculator requires float32 and highest matmul precision')
        devices = jax.devices(platform)
        if len(devices) != 1:
            raise ValueError('calculator requires exactly one selected device')
        self.device, self.chunk, self.platform = devices[0], chunk, platform
        source = hashlib.sha256()
        for module in (calc, v5_calc, damage_calc):
            source.update(module.__name__.encode() + b'\0' + Path(module.__file__).read_bytes() + b'\0')
        source.update(Path(__file__).read_bytes())
        self.binding = dict(recipe=RECIPE, zero_policy=ZERO_POLICY, platform=platform,
                            chunk=chunk, tail_padding='repeat-first-row', jax=jax.__version__,
                            jaxlib=jaxlib.__version__, kernel_sha256=source.hexdigest())
        frozen = {key: jax.device_put(np.array(value, copy=True), self.device)
                  for key, value in tables.items()}
        ops = damage_calc.JaxOps()

        def features(cats, numeric):
            return calc.features_of(cats, numeric, frozen, ops)

        self.function = jax.jit(features)

    def __call__(self, data):
        import jax
        from pokezero import v5_calc_model as calc
        if jax.config.jax_enable_x64 or jax.config.jax_default_matmul_precision != 'highest':
            raise ValueError('calculator configuration changed')
        total = len(data['label'])
        if total == 0:
            raise ValueError('nonempty calculator input required')
        if any(len(data[key]) != total for key in ('categorical_ids', 'numeric_features')):
            raise ValueError('calculator observation row count differs')
        out = {}
        for start in range(0, total, self.chunk):
            cats = np.asarray(data['categorical_ids'][start:start+self.chunk])
            numeric = np.array(data['numeric_features'][start:start+self.chunk], copy=True)
            numeric[:, :23, 34:36] = 0
            count = len(cats)
            if count < self.chunk:
                cats = np.concatenate((cats, np.repeat(cats[:1], self.chunk-count, axis=0)))
                numeric = np.concatenate((numeric, np.repeat(numeric[:1], self.chunk-count, axis=0)))
            features = jax.device_get(self.function(jax.device_put(cats, self.device),
                                                   jax.device_put(numeric, self.device)))
            flat = {calc.STORE_PREFIX + key: value for key, value in features.items() if key != 'index'}
            flat.update({calc.STORE_PREFIX + calc.INDEX_PREFIX + key: value
                         for key, value in features['index'].items()})
            for key, value in flat.items():
                array = positive_zero(value[:count])
                if array.dtype.kind == 'f':
                    # The serving kernel has already quantized its features.
                    # Float32 here preserves those exact values until packing.
                    array = array.astype(np.float32)
                out.setdefault(key, []).append(array)
        return dict(data, **{key: np.concatenate(parts) for key, parts in out.items()})
