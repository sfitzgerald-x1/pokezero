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


def kernel_identity():
    """Bind executable dependencies and the resolved encoder-column contract."""
    import hashlib
    import json
    from pathlib import Path
    from pokezero import damage_calc, v5_calc, v5_calc_classes, v5_calc_model
    source = hashlib.sha256()
    for module in (v5_calc_model, v5_calc, v5_calc_classes, damage_calc):
        source.update(module.__name__.encode() + b'\0' + Path(module.__file__).read_bytes() + b'\0')
    columns = dict(field=v5_calc.field_columns(), held=v5_calc.HELD_ITEM_COLUMN,
                   layout=damage_calc.LAYOUT)
    source.update(json.dumps(columns, sort_keys=True, separators=(',', ':')).encode() + b'\0')
    source.update(Path(__file__).read_bytes())
    return source.hexdigest()


def require_qualified(binding, payload, *, qualification, expected_sha256):
    """Require an independently pinned preparation contract without device init.

    A well-formed recorded recipe is not qualification. The caller must select a
    qualified contract independently of the store being consumed.
    """
    import hashlib
    import json
    from pathlib import Path
    from pokezero import v5_calc_model as calc
    if (not qualification or not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or set(expected_sha256) - set('0123456789abcdef')):
        raise ValueError('qualified calculator preparation and digest required')
    raw = Path(qualification).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('calculator qualification digest differs')
    expected = json.loads(raw)
    actual = binding.get('calculator_preparation')
    validate_binding(expected)
    validate_binding(actual)
    if actual != expected or actual['kernel_sha256'] != kernel_identity():
        raise ValueError('calculator preparation differs from qualified contract')
    declared = payload.get('metadata', {}).get(calc.METADATA_KEY)
    if declared is None or binding.get('calculator') != declared:
        raise ValueError('prepared calculator declaration differs from checkpoint')
    return expected_sha256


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
        import jax
        import jaxlib
        from pokezero import damage_calc, v5_calc_model as calc
        if jax.config.jax_enable_x64 or jax.config.jax_default_matmul_precision != 'highest':
            raise ValueError('calculator requires float32 and highest matmul precision')
        devices = jax.devices(platform)
        if len(devices) != 1:
            raise ValueError('calculator requires exactly one selected device')
        self.device, self.chunk, self.platform = devices[0], chunk, platform
        self.binding = dict(recipe=RECIPE, zero_policy=ZERO_POLICY, platform=platform,
                            chunk=chunk, tail_padding='repeat-first-row', jax=jax.__version__,
                            jaxlib=jaxlib.__version__, kernel_sha256=kernel_identity())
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
        cats_all = np.asarray(data['categorical_ids'])
        numeric_all = np.asarray(data['numeric_features'])
        if (cats_all.shape != (total, 29, 41) or numeric_all.shape != (total, 29, 132)
                or cats_all.dtype not in (np.dtype('int32'), np.dtype('int64'))
                or numeric_all.dtype != np.dtype('float32') or not np.isfinite(numeric_all).all()
                or (cats_all < 0).any() or (cats_all > np.iinfo(np.int32).max).any()):
            raise ValueError('calculator observation shape, dtype or values differ')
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
