"""Device (JAX) projector for the v6 contract's STATE blocks. Nothing reads it.

It accepts only a ``ProjectionSpec`` (pokezero.v6_state_projector.projection_spec) and has the reference projector's
semantics: int32 counts in, the value for count v with divisor d read from the spec's shared quotient table (no division
at run time), writes to each column's carried tokens, a fact of an open block refused. Indexing the same table makes it
bitwise equal to the reference, eager or under ``jax.jit``.
"""
from __future__ import annotations

import jax.numpy as jnp

from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref


def project(spec, facts, active=None, *, batch):
    """Device projector: ``({block key: float32 (B, 29, width)} for each projectable block, bad [B] bool)``."""
    spec = ref.checked_spec(spec)
    ref.check_batch(batch)
    facts = {} if facts is None else facts
    ref.refuse_open(spec, facts)
    table = jnp.asarray(spec.quotient_table)
    bad = jnp.zeros(batch, bool)
    blocks = {}
    for block in spec.blocks:
        if block.open:
            continue
        out = jnp.zeros((batch, v6.V6_TOKENS, block.width), jnp.float32)
        for column in block.columns:
            if column.fact not in facts:
                continue
            value = facts[column.fact]
            ref.require_int32(value, column.fact)
            value = jnp.asarray(value)
            if value.shape != ref.fact_shape(column, batch):
                raise ValueError('state fact shape: ' + column.fact)
            row_bad = (value < 0) | (value > column.divisor)
            clean = table[column.divisor, jnp.clip(value, 0, column.divisor)]
            if column.scope == ref.MON:
                if active is None:
                    raise ValueError('an active mask [B, 12] is required with a mon fact')
                mask = jnp.asarray(active)
                if mask.shape != (batch, len(column.tokens)) or mask.dtype != jnp.bool_:
                    raise ValueError('active mask [B, 12] bool required')
                row_bad = row_bad & mask
                clean = jnp.where(mask, clean, jnp.float32(0))
            if column.scope in ref._ROW_SCOPES:
                clean = clean[:, None]
            else:
                row_bad = jnp.any(row_bad, axis=-1)
            bad = bad | row_bad
            out = out.at[:, jnp.asarray(column.tokens), column.index].set(clean)
        blocks[block.key] = out
    return blocks, bad
