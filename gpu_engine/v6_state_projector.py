"""Device (JAX) projector for the v6 contract's STATE blocks, over the reference fact table
(pokezero.v6_state_projector). Nothing reads it; it must equal the reference projector bitwise.

``tables`` (static) is the reference module's fact tables; ``divisors`` (traced) is ``divisor_arrays(tables)``, passed
as an argument so that every division is a runtime float32 division, as in the reference. A fact that is not given
leaves its column at zero; a fact of a block whose divisors are still open is refused.
"""
from __future__ import annotations

import jax.numpy as jnp

from pokezero import v6_contract as v6
from pokezero.v6_state_projector import FIELD, MON, OPEN_REFUSAL, SCOPE_SHAPES, SCOPE_TOKENS, TENDENCY


def divisor_arrays(tables):
    """One float32 array of divisors per block table, in table order."""
    return tuple(jnp.asarray([column.divisor for column in table.columns], jnp.float32) for table in tables)


def project(facts, divisors, active=None, *, batch, tables, open_facts=frozenset()):
    """Device projector: ``({block key: float32 (B, 29, width)}, bad [B] bool)``, the reference's semantics."""
    facts = {} if facts is None else facts
    given_open = sorted(set(facts) & set(open_facts))
    if given_open:
        raise ValueError(OPEN_REFUSAL + ': ' + ', '.join(given_open))
    if len(divisors) != len(tables):
        raise ValueError('one divisor array per block table required')
    bad = jnp.zeros(batch, bool)
    blocks = {}
    for table, table_divisors in zip(tables, divisors):
        out = jnp.zeros((batch, v6.V6_TOKENS, table.width), jnp.float32)
        for column in table.columns:
            if column.fact not in facts:
                continue
            value = jnp.asarray(facts[column.fact]).astype(jnp.float32)
            if value.shape != (batch,) + SCOPE_SHAPES[column.scope]:
                raise ValueError('state fact shape: ' + column.fact)
            divisor = table_divisors[column.index]
            row_bad = ~jnp.isfinite(value) | (value < 0) | (value > divisor)
            clean = jnp.clip(jnp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) / divisor,
                             jnp.float32(0), jnp.float32(1)).astype(jnp.float32)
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
