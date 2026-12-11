"""Throwaway CI probe (never merged): how far jitted A3 on CPU is from jitted A3 off, on this tree."""
import hashlib
import json
import unittest

import numpy as np

import test_v5_calc_a3 as t
from pokezero import damage_calc as dc, v5_calc as v5
from test_damage_calc import to_numpy

import jax


def ulps(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind != 'f':
        return int(np.count_nonzero(a != b)), None, None
    i = {2: np.int16, 4: np.int32, 8: np.int64}[a.itemsize]
    ia, ib = a.view(i).astype(np.int64), b.view(i).astype(np.int64)
    ia = np.where(ia < 0, np.iinfo(i).min - ia, ia)
    ib = np.where(ib < 0, np.iinfo(i).min - ib, ib)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0, np.abs(ia - ib))
    ab = np.where(both_nan, 0, np.abs(a.astype(np.float64) - b.astype(np.float64)))
    return int(np.count_nonzero(d)), int(d.max()) if d.size else 0, float(np.nanmax(ab)) if ab.size else 0.0


def digest(tree):
    h = hashlib.sha256()
    for k in sorted(tree):
        h.update(k.encode()); h.update(np.ascontiguousarray(np.asarray(tree[k])).tobytes())
    return h.hexdigest()[:16]


@t.requires_showdown()
class Probe(unittest.TestCase):
    def test_probe(self):
        cats, nums, ext, CT = t.corpus(24, 97)
        ops = dc.JaxOps()
        T, C = dc.device_tables(ext, ops), dc.device_tables(CT, ops)
        c, x = ops.asarray(cats), ops.asarray(nums)
        variants = dict(off=None, A3=v5.A3, NO_JM=t.NO_JM, TINY=t.TINY, ROOMY=t.ROOMY)
        res = {}
        for mode in ('eager', 'jit'):
            for name, a3 in variants.items():
                if mode == 'jit':
                    out = jax.jit(lambda c_, x_, a3=a3: t.outputs(ops, c_, x_, T, C, a3))(c, x)
                else:
                    out = t.outputs(ops, c, x, T, C, a3)
                res[mode, name] = to_numpy(out)
                print('PROBE digest', mode, name, digest(res[mode, name]), flush=True)
        for (ma, na), (mb, nb) in [(('jit', 'off'), ('eager', 'off'))] + [(('jit', 'off'), ('jit', n)) for n in variants if n != 'off'] + \
                [(('eager', n), ('jit', n)) for n in variants if n != 'off']:
            a, b = res[ma, na], res[mb, nb]
            rows = {k: ulps(a[k], b[k]) for k in sorted(a)}
            rows = {k: v for k, v in rows.items() if v[0]}
            worst = max((v[1] or 0 for v in rows.values()), default=0)
            print('PROBE compare', f'{ma}-{na}', 'vs', f'{mb}-{nb}', 'keys_differ', len(rows), 'max_ulp', worst,
                  json.dumps({k: v for k, v in sorted(rows.items(), key=lambda kv: -(kv[1][1] or 0))[:6]}), flush=True)


if __name__ == '__main__':
    unittest.main()
