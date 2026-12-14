"""Canonical content hashes for the observation-parity check (standard library and numpy only).

`leaves_digest(mapping)`: sha256 over the mapping's leaves in sorted key order; nested mappings recurse with
'/'-joined keys. Each leaf contributes its key, its dtype string, its shape and its raw C-order bytes:
    '<key>|<dtype.str>|<shape>|' + bytes
`tree_digest(tree)`: the same over a pytree's leaves, keyed by their flattening index (zero-padded), host copies.
W's and P's constructed-content records (w_constructed, p_constructed) and the runner's per-row digests use these, so
the same content hashes byte-identically in every lane.
"""
import hashlib

import numpy as np


def _feed(h, prefix, value):
    if isinstance(value, dict):
        for key in sorted(value, key=str):
            _feed(h, f'{prefix}/{key}', value[key])
        return
    a = np.ascontiguousarray(np.asarray(value))
    h.update(f'{prefix}|{a.dtype.str}|{a.shape}|'.encode())
    h.update(a.tobytes())


def leaves_digest(mapping):
    """sha256 (hex) over a mapping of arrays (or nested mappings), in sorted key order."""
    h = hashlib.sha256()
    _feed(h, '', mapping)
    return h.hexdigest()


def tree_digest(tree):
    """sha256 (hex) over a pytree's leaves (device arrays copied to host), keyed by flattening index."""
    import jax
    leaves = jax.tree_util.tree_leaves(jax.device_get(tree))
    return leaves_digest({f'{i:05d}': leaf for i, leaf in enumerate(leaves)})
