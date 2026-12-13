"""Device (JAX) projector for the v6 contract's STATE blocks, over the reference fact table
(pokezero.v6_state_projector). Nothing reads it; it must equal the reference projector bitwise.

``tables`` is static (the reference module's fact tables). Each value is divided with the encoder's exact quotient
(encoder_numeric.normalized: a table for whole values, an exact float quotient otherwise), because XLA's own division is
not correctly rounded; the reference writes the float32 nearest the exact quotient too. A fact that is not given leaves
its column at zero; a fact of a block whose divisors are still open is refused.
"""
from __future__ import annotations

import jax.numpy as jnp

from pokezero import v6_contract as v6
from pokezero.v6_state_projector import FIELD, MON, OPEN_REFUSAL, SCOPE_SHAPES, SCOPE_TOKENS, TENDENCY
from . import encoder_numeric as en


def project(facts, active=None, *, batch, tables, open_facts=frozenset()):
    """Device projector: ``({block key: float32 (B, 29, width)}, bad [B] bool)``, the reference's semantics."""
    facts = {} if facts is None else facts
    given_open = sorted(set(facts) & set(open_facts))
    if given_open:
        raise ValueError(OPEN_REFUSAL + ': ' + ', '.join(given_open))
    bad = jnp.zeros(batch, bool)
    blocks = {}
    for table in tables:
        out = jnp.zeros((batch, v6.V6_TOKENS, table.width), jnp.float32)
        for column in table.columns:
            if column.fact not in facts:
                continue
            value = jnp.asarray(facts[column.fact]).astype(jnp.float32)
            if value.shape != (batch,) + SCOPE_SHAPES[column.scope]:
                raise ValueError('state fact shape: ' + column.fact)
            row_bad = ~jnp.isfinite(value) | (value < 0) | (value > column.divisor)
            quotient = en.normalized(jnp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0), int(column.divisor))
            clean = jnp.clip(quotient, jnp.float32(0), jnp.float32(1)).astype(jnp.float32)
            if column.scope in (FIELD, TENDENCY):
                bad |= row_bad
                out = out.at[:, SCOPE_TOKENS[column.scope][0], column.index].set(clean)
            elif column.scope == MON:
                if active is None:
                    raise ValueError('an active mask [B, 12] is required with a mon fact')
                mask = jnp.asarray(active)
                if mask.shape != (batch, 12) or mask.dtype != jnp.bool_:
                    raise ValueError('active mask [B, 12] bool required')
                bad |= jnp.any(row_bad & mask, axis=-1)
                out = out.at[:, 1:13, column.index].set(jnp.where(mask, clean, jnp.float32(0)))
            else:
                bad |= jnp.any(row_bad, axis=-1)
                out = out.at[:, 13:17, column.index].set(clean)
        blocks[table.key] = out
    return blocks, bad
