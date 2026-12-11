"""Calc13 for a traced V2 search forward. The evaluator constructs these ops per call."""
from copy import copy
from math import prod

from pokezero import damage_calc as dc, v5_calc as calc


def features(params, inputs, config):
    """Use the actor's own input sanitization, archive tables and single-row padding."""
    import jax
    if (not isinstance(inputs['categorical_ids'], jax.core.Tracer)
            or jax.default_backend() != 'gpu' or jax.config.jax_enable_x64):
        return None  # forward computes the ordinary R2 features
    from . import v5_model
    return v5_model.calc_features(params, inputs, config, ops=SearchCalc13Ops())


def _rank_indices(xp, mask, pos, start, cap):
    """Write each selected row to its unique chunk slot. R2 pads with the last source row."""
    rank = pos - start
    slots = xp.where(mask & (rank >= 0) & (rank < cap), rank, cap)
    rows = xp.arange(mask.size, dtype=xp.int32)
    return xp.full((cap,), mask.size - 1, dtype=xp.int32).at[slots].set(rows, mode='drop')


class SearchCalc13Ops(dc.JaxOps):
    @staticmethod
    def a3_chunk_indices(o, mask, pos, start, cap):
        import jax
        select = lambda: _rank_indices(o.xp, mask, pos, start, cap)
        return jax.lax.platform_dependent(cuda=select, rocm=select,
            default=lambda: calc._chunk_indices(o, mask, pos, start, cap))

    @staticmethod
    def a3_setup_block(o, T, att, mv, dfn, weather, valid, exists, boost_att, prefix, p_move=None, a3=None):
        import jax
        xp = o.xp

        def dense(ops):
            return calc.setup_block(ops, T, att, mv, dfn, weather, valid, exists, boost_att, prefix, p_move, a3)

        computed = valid & exists
        if a3 is None or not computed.size or any(getattr(o, k, None) is not None
                                                   for k in ('a3_trace', 'a3_census', 'a3_flags')):
            return dense(o)
        count = xp.sum(computed, dtype=xp.int32)
        if not isinstance(count, jax.core.Tracer):
            return dense(o)
        shape = computed.shape
        packed_shape = (shape[0], max(1, prod(shape[1:]) // 16))
        cap = prod(packed_shape)
        total = getattr(o, 'a3_overflow', None)

        def dense_branch():
            local = copy(o)
            cols = dense(local)
            return cols, getattr(local, 'a3_overflow', None)

        def compact_branch():
            local = copy(o)
            local.a3_overflow = None
            live = computed.reshape(-1)
            rank = xp.cumsum(live, dtype=xp.int32) - 1
            idx = _rank_indices(xp, live, rank, 0, cap).reshape(packed_shape)
            kept = (xp.arange(cap, dtype=xp.int32) < count).reshape(packed_shape)

            def gather(value):
                return xp.broadcast_to(value, shape).reshape(-1)[idx]

            def fields(data):
                # setup_eval reads scalar cell fields. possible5 has an extra ability axis.
                return {k: gather(v) for k, v in data.items() if k != 'possible5'}

            def boost(uses):
                a, d = boost_att(uses)
                return fields(a), fields(d)

            moves = fields(mv)
            cols = calc.setup_block(local, T, att, moves, dfn, fields(weather), kept, True,
                                    boost, prefix, None if p_move is None else gather(p_move), a3)
            at = xp.clip(rank, 0, cap - 1).reshape(shape)
            restored = {k: xp.where(computed, v.reshape(-1)[at], xp.zeros((), v.dtype))
                        for k, v in cols.items()}
            updated = total
            if total is not None:
                # Each boost has precisely one two-hit _expect. Charge its ORIGINAL cap,
                # including live padding inherited from the enclosing JM chunk.
                hits = xp.sum(kept & (moves['hits'] == 2), dtype=xp.int32)
                updated = total + 2 * (hits > calc._a3_cap(shape, a3['two'])).astype(xp.int32)
            return restored, updated

        # Explicit CPU lowering on a GPU host must still run dense setup.
        fits = jax.lax.platform_dependent(count <= cap, cuda=lambda p: p, rocm=lambda p: p,
                                          default=lambda p: xp.asarray(False))
        cols, updated = jax.lax.cond(fits, compact_branch, dense_branch)
        if total is not None:
            o.a3_overflow = updated
        return cols
