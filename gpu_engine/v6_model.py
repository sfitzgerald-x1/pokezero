"""The JAX v6 actor: v5's evaluation forward with the declared v6 token terms added before the mask.

``gpu_engine.v5_model`` is frozen by its source digest and has no place to add a term, so ``forward`` repeats its
arithmetic; tests compare it with v5's forward at zero v6 weights, and with the Torch v6 model at non-zero ones. The
damage-calculator layers are not carried: a state that has one is refused rather than run without it.

``load_actor`` is the entry point of serving, evaluation and training collection, and runs the admission gate;
``forward`` takes only what it returns, and runs the gate again at each trace.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from pokezero import v6_admission as gate
from pokezero.v5_model import EXPERT_ROLES, MODEL_INPUTS, TOKEN_ROLES
from pokezero.v6_model import V6ModelConfig, check_added_tensors, observation_blocks, parameter_name, parameter_shapes
from pokezero.v6_slot import BELIEF_COLUMNS
from . import v5_model


class Actor(NamedTuple):
    config: V6ModelConfig
    v5: dict             # v5's own actor parameters, by its names
    v6: dict             # the v6 parameters an actor uses, by v6_model.parameter_shapes' names
    property_table: object


def _actor_shapes(config):
    label = parameter_name('labels.appended.v1')   # a training label: never in an actor
    return {name: shape for name, shape in parameter_shapes(config).items() if not name.startswith(label)}


def load_actor(state, config):
    """An ``Actor`` from a v6 model's state (``{name: float32 numpy array}``, the Torch names), holding its own copies. The
    label head and the other auxiliary heads are left out, as v5 leaves its own out, but only after the COMPLETE state
    has been checked: a wrong shape, dtype or non-finite value in a head that would be dropped is refused too."""
    if type(config) is not V6ModelConfig:
        raise ValueError('a v6 model configuration is required')
    gate.require(config.admission, *gate.PURPOSES)
    held = {name: np.array(value) for name, value in state.items()}   # copied first: the copies are checked and used
    base = {name[3:]: value for name, value in held.items() if name.startswith('v5.')}
    if any(name.startswith(('calc_', 'v5_calc')) for name in base):
        raise ValueError('a v6 actor carries no damage-calculator layer')
    v5_model.validate_weights(base, config.base, include_auxiliary=True)
    check_added_tensors(held, config)
    return Actor(config, {name: j.array(base[name]) for name in v5_model.shapes(config.base)},
                 {name: j.array(held['v6.' + name]) for name in _actor_shapes(config)},
                 j.array(held['property_table']) if 'property_table' in held else None)


def _block_checks(config, blocks, batch):
    """Shapes and types at trace time; returns the per-row validity of the values."""
    declared = observation_blocks(config.declaration)
    if set(blocks) != {b.v6_key for b in declared}:
        raise ValueError(f'a v6 forward takes exactly the declared observation blocks: {[b.v6_key for b in declared]}')
    valid = j.ones(batch, bool)
    for block in declared:
        value = blocks[block.v6_key]
        integer = block.v6_dtype == 'int64'
        kinds = (np.dtype('int32'), np.dtype('int64')) if integer else (np.dtype('float32'),)
        if tuple(value.shape) != (batch, *block.v6_shape) or np.dtype(value.dtype) not in kinds:
            raise ValueError('v6 block shape/dtype differs: ' + block.v6_key)
        fine = ((value >= 0) & (value < config.base.category_vocab_size)) if integer else j.isfinite(value)
        if block.v6_kind != 'SLOT':
            inside = np.zeros(value.shape[1], bool)
            inside[list(block.v6_tokens)] = True
            fine = fine & (j.asarray(inside)[None, :, None] | (value == 0))
        valid = valid & j.all(fine.reshape((batch, -1)), axis=-1)
    return valid


def _terms(actor, ids, blocks):
    """The sum of the v6 token terms, float32 ``[rows, 29, width]``; ``ids`` are safe rows."""
    config, embedding = actor.config, actor.v5['category_embedding.weight']
    total = j.zeros((*ids.shape[:2], config.base.width), j.float32)
    for block in observation_blocks(config.declaration):
        name, value = parameter_name(block.v6_key), blocks[block.v6_key]
        if block.v6_kind == 'STATE':
            value = j.where(j.isfinite(value), value, 0)
            total = total + j.matmul(value, actor.v6[name])
        elif block.v6_kind == 'BAG':
            safe = j.clip(value, 0, config.base.category_vocab_size - 1)
            names = embedding[safe] * (safe != 0)[..., None]
            total = total + j.sum(names * actor.v6[name][:, None], axis=-2)
        else:
            value = j.where(j.isfinite(value), value, 0)
            tokens = np.asarray(block.v6_tokens)
            names = embedding[ids[:, tokens][:, :, np.asarray(BELIEF_COLUMNS)]]
            pooled = j.einsum('bskc,bskw->bscw', value, names)
            term = j.matmul(j.einsum('bscw,cwr->bsr', pooled, actor.v6[name + '_down']), actor.v6[name + '_up'])
            total = total.at[:, tokens].add(term)
    if actor.property_table is not None:
        total = total + j.matmul(j.sum(actor.property_table[ids], axis=-2), actor.v6[parameter_name('property.v1')])
    return total


def forward(actor, inputs, blocks):
    """float32 evaluation forward: ``v5_model.Output``. An invalid row (v5's rules, or a block value out of range or
    outside its tokens) stays marked invalid and holds NaN."""
    if type(actor) is not Actor:
        raise ValueError('a v6 actor from load_actor is required')
    gate.require(actor.config.admission, *gate.PURPOSES)
    c, params = actor.config.base, actor.v5
    b = inputs['categorical_ids'].shape[0]
    v5_model._input_shapes(inputs, b)
    cats, numeric, roles, attention, history = (inputs[name] for name in MODEL_INPUTS)
    valid = (j.all(j.isfinite(numeric), axis=(1, 2, 3))
             & j.all((cats >= 0) & (cats < c.category_vocab_size), axis=(1, 2, 3))
             & j.all(roles == j.asarray(TOKEN_ROLES), axis=(1, 2)) & history[:, 0]
             & j.all(attention[:, :, 23:29], axis=(1, 2)) & _block_checks(actor.config, blocks, b))
    safe_cats = j.clip(cats[:, 0], 0, c.category_vocab_size - 1)
    safe_roles = j.clip(roles[:, 0], 0, 15)
    safe_numeric = j.where(j.isfinite(numeric[:, 0]), numeric[:, 0], 0)
    mask = attention[:, 0].at[:, 23:29].set(True)

    def dot(a, w):
        return j.matmul(a, w, precision=jax.lax.Precision.HIGHEST, preferred_element_type=j.float32)

    def linear(a, name):
        return dot(a, params[name + '.weight'].T) + params[name + '.bias']

    def norm(a, name):
        return a * jax.lax.rsqrt(j.mean(a * a, axis=-1, keepdims=True) + c.norm_epsilon) * params[name + '.weight']

    x = (j.sum(params['category_embedding.weight'][safe_cats], axis=-2) + linear(safe_numeric, 'numeric_projection')
         + params['token_type_embedding.weight'][safe_roles] + params['history_position_embedding.weight'][0])
    x = j.where(mask[..., None], x + _terms(actor, safe_cats, blocks), 0)
    head = c.width // c.attention_heads
    for layer in range(c.layers):
        p = f'encoder.layers.{layer}.'
        packed = dot(norm(x, p + 'norm1'), params[p + 'self_attn.in_proj_weight'].T) + params[p + 'self_attn.in_proj_bias']
        q, k, v = [part.reshape((b, 29, c.attention_heads, head)).transpose((0, 2, 1, 3))
                   for part in j.split(packed, 3, axis=-1)]
        scores = dot(q, k.swapaxes(-1, -2)) / j.sqrt(j.asarray(head, j.float32))
        weights = jax.nn.softmax(j.where(mask[:, None, None, :], scores, -j.inf), axis=-1)
        attended = dot(weights, v).transpose((0, 2, 1, 3)).reshape((b, 29, c.width))
        x = x + linear(attended, p + 'self_attn.out_proj')
        a, update = norm(x, p + 'norm2'), j.zeros_like(x)
        for expert in range(3):
            tokens = np.asarray([i for i, role in enumerate(EXPERT_ROLES) if role == expert], np.int32)
            prefix = p + f'role_experts.experts.{expert}.'
            z = jax.nn.gelu(linear(a[:, tokens], prefix + '0'), approximate=False)
            update = update.at[:, tokens].set(linear(z, prefix + '2'))
        x = j.where(mask[..., None], x + update, 0)
    encoded = j.where(mask[..., None], norm(x, 'final_norm'), 0)
    policy = linear(encoded[:, 13:22], 'policy_head')[..., 0]
    if c.treatment:
        scores = dot(encoded, params['value_query']) / j.sqrt(j.asarray(c.width, j.float32))
        pooling = jax.nn.softmax(j.where(mask, scores, -j.finfo(j.float32).max), axis=-1)
        pooled = j.sum(encoded * pooling[..., None], axis=1)
        hidden = jax.nn.gelu(linear(pooled, 'value_head.0'), approximate=False)
        logits = linear(jax.nn.gelu(linear(hidden, 'value_head.2'), approximate=False), 'value_head.4')
        value = j.sum(jax.nn.softmax(logits, axis=-1) * params['value_centers'], axis=-1)
        logits = j.where(valid[:, None], logits, j.nan)
    else:
        logits = None
        mean = j.sum(encoded * (mask.astype(j.float32) / j.sum(mask, axis=-1, keepdims=True))[..., None], axis=1)
        value = j.tanh(linear(mean, 'value_head')[..., 0])
    return v5_model.Output(j.where(valid[:, None], policy, j.nan), j.where(valid, value, j.nan), logits, valid)
