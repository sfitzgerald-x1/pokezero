"""The writer of ``slot.v1``: how much belief weight stands behind each name in an opposing Pokemon's 24 belief buckets.

``lane_rows`` turns a compiled public set source into the belief rows each variant names; ``slot_weights`` sums the lane
weights of the variants that name a bucket's row. It takes the array module (NumPy or ``jax.numpy``) as ``xp``, holds no
data-dependent Python branch and is safe under ``jax.jit``. It reads public belief weights only.
"""
from __future__ import annotations

import numpy as np

from .v6_rows import encode

LANES, FACTS, BUCKETS = 64, 6, 24       # variants per species; ability, item and up to four moves; belief buckets
BELIEF_COLUMNS = tuple(range(9, 33))    # v5's belief name columns: 2 ability, 6 item, 16 move (pinned by a test)


def _identifier(value):
    return ''.join(character for character in str(value or '').lower() if character.isalnum())


def lane_rows(variants, index):
    """int32 ``[species, 64, 6]``: for each species row and variant lane of a compiled source (``SourceTables.variants``,
    whose row 0 is the unknown species), the belief rows of its ability, item and moves; 0 where there is none."""
    table = np.zeros((len(variants), LANES, FACTS), np.int32)
    for species, lanes in enumerate(variants):
        if len(lanes) > LANES:
            raise ValueError(f'a species has at most {LANES} variants')
        for lane, variant in enumerate(lanes):
            if len(variant.moves) > FACTS - 2:
                raise ValueError('a variant names at most four moves')
            names = [('belief:possible_ability:', variant.ability), ('belief:possible_item:', variant.item)]
            names += [('belief:possible_move:', move) for move in variant.moves]
            for fact, (prefix, name) in enumerate(names):
                identifier = _identifier(name)
                table[species, lane, fact] = encode(index, prefix + identifier) if identifier else 0
    return table


def slot_weights(table, species, buckets, posterior, prior, xp=np):
    """float32 ``[rows, 6, 24, 2]``. ``species`` int32 ``[rows, 6]`` indexes ``table`` (an index outside it reads the empty
    row 0), ``buckets`` holds the rows ``[rows, 6, 24]`` of the belief name columns, and ``posterior`` and ``prior`` are
    the float32 lane weights ``[rows, 6, 64]``."""
    rows = species.shape[0]
    if (tuple(table.shape[1:]) != (LANES, FACTS) or tuple(species.shape) != (rows, 6)
            or tuple(buckets.shape) != (rows, 6, BUCKETS)
            or any(tuple(w.shape) != (rows, 6, LANES) or w.dtype != np.float32 for w in (posterior, prior))):
        raise ValueError('slot weights take species [rows, 6], buckets [rows, 6, 24] and float32 lanes [rows, 6, 64]')
    known = xp.where((species > 0) & (species < table.shape[0]), species, 0)
    lanes = xp.asarray(table)[known]                                                   # [rows, 6, 64, 6]
    named = xp.any(lanes[:, :, None] == buckets[:, :, :, None, None], axis=-1)         # [rows, 6, 24, 64]
    named = (named & (buckets > 0)[..., None]).astype(xp.float32)
    weights = xp.stack((posterior, prior), axis=-1)                                    # [rows, 6, 64, 2]
    return xp.matmul(named, weights).astype(xp.float32)
