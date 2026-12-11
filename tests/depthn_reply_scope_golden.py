"""Golden responses of the live search's root reply rule on the fake engine (tests/test_gpu_engine_depthn_reply_scope.py's fixture).

`scenarios()` runs the live search's reply-model paths (LiveSearchTests' harness: the plain search, a reply archive playing
br_fp with the champion's and with a negated model, the noise gate under jit views, a mixed batch of per-request modes) and
the oracle root decisions M, MT and T (test_depthn_oracle_server's synthetic reducer), all under reply_scope 'root', and
returns them canonicalized (every key ending in 'seconds' and every 'timings' dropped; sorted keys), all under matmul
precision 'highest'. It runs unchanged on the commit before reply_scope existed (it passes reply_scope only where
DepthNLiveSearch takes it), so the fixture is this function's output there, and the test holds this commit's root scope to it.

Generate (on a CPU host with JAX; CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu): python -m tests.depthn_reply_scope_golden OUT.json
"""
from dataclasses import replace
import inspect
import json
import math
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

SERVED = dict(archive_sha256='d' * 64, checkpoint_sha256='7' * 64, view='b')


def root_kw():
    """{'reply_scope': 'root'} where the live search takes the field, else {} (the commit before it: the root rule itself)."""
    from gpu_engine import depthn_live_search as live
    return {'reply_scope': 'root'} if 'reply_scope' in inspect.signature(live.DepthNLiveSearch.__init__).parameters else {}


def canonical(value):
    """JSON-ready, timing-free, key-sorted."""
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
                if not str(k).endswith('seconds') and str(k) != 'timings'}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return canonical(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def dumps(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def same(test, got, want, path='$'):
    """Exact equality except floats, held to 1e-6 relative (another CPU's XLA may round the fake model's float32 last
    bits differently); the bitwise evidence is the generator's own run of both commits on one host."""
    if isinstance(want, dict):
        test.assertIsInstance(got, dict, path);test.assertEqual(sorted(got), sorted(want), path)
        for k in want:same(test, got[k], want[k], f'{path}.{k}')
    elif isinstance(want, list):
        test.assertIsInstance(got, list, path);test.assertEqual(len(got), len(want), path)
        for i, (g, w) in enumerate(zip(got, want)):same(test, g, w, f'{path}[{i}]')
    elif isinstance(want, float) and not isinstance(got, bool) and isinstance(got, (int, float)):
        test.assertTrue(math.isclose(got, want, rel_tol=1e-6, abs_tol=1e-9), f'{path}: {got!r} != {want!r}')
    else:
        test.assertEqual(got, want, path)


def _searches():
    from gpu_engine import depthn_live_search as live
    from gpu_engine.depthn_reply_prior import ReplyPrior
    from tests import test_depthn_search_modes as M
    from tests import test_gpu_engine_depthn_live_search as L
    root = root_kw();out = {}
    L.ReplyPriorTests.setUpClass()
    case = L.ReplyPriorTests('test_the_champion_as_reply_model_plays_averaging_exactly')
    case.setUp()
    try:
        negated = M.Harness.negated(case)
        three = [L.request(f'r{i}', 0, stream=30 + i) for i in range(3)]
        four = [L.request(f'r{i}', 0, stream=40 + i) for i in range(4)]
        out['plain'], _ = case.run_batch(case.search(), three, case.outcomes(3))
        out['champion_reply'], _ = case.run_batch(case.search(reply=ReplyPrior(case.executor, case.evaluator, L.PARAMS[0], identity=SERVED), **root),
                                                  three, case.outcomes(3))
        out['negated_reply'], _ = case.run_batch(case.search(reply=ReplyPrior(case.executor, negated, L.PARAMS[0], identity=SERVED), **root),
                                                 four, case.outcomes(4))
        out['negated_gate_jit'], _ = case.run_batch(case.search(reply=ReplyPrior(case.executor, negated, L.PARAMS[0], mode='jit'),
                                                                root_operator=live.NOISE_GATED_K2, **root), four, case.outcomes(4))
        two = [L.request('o1', 0, stream=70), L.request('o2', 0, stream=71, owner='p2')]
        out['both_owners'], _ = case.run_batch(case.search(reply=ReplyPrior(case.executor, negated, L.PARAMS[0]), **root), two,
                                               {('o1', 0): case.outcome(0), ('o2', 0): case.outcome(1)})
        modes = case.search(depths=(1, 2), replies=dict(H=ReplyPrior(case.executor, negated, L.PARAMS[0], identity=SERVED)), **root)
        mixed = [L.request('x0', 0, stream=320), L.request('x1', 0, stream=321, search_depth=1, reply_model='H'),
                 L.request('x2', 0, stream=322, reply_model='H'), L.request('x3', 0, stream=323, search_depth=1)]
        out['modes'], _ = case.run_batch(modes, mixed, {(f'x{i}', 0): case.outcome(i) for i in range(4)})
    finally:
        case.doCleanups()
    return out


def _oracle():
    """The M, MT, T and no-oracle root decisions of test_depthn_oracle_server's synthetic reducer, on a priced grid whose
    every cell and logit differs, with a reply model that negates the requested worlds' logits (br_fp moves)."""
    from gpu_engine import depthn_live_search as live
    from pokezero import v5_gumbel
    from tests import test_depthn_oracle_server as O
    from tests.test_depthn_oracle_contract import roster
    s = O.server()
    worlds = (O.root_world(0), O.root_world(1, moves=(2, 3, 1, 0)))
    legal = (True, True, True) + (False,) * 6
    grid = tuple(tuple(round((a - b) / 10 + a * b / 97 - .2, 6) for b in range(9)) for a in range(9))
    first = v5_gumbel.WorldPrices(True, legal, (.3, -.2, .1) + (0.,) * 6, grid)
    second = v5_gumbel.WorldPrices(True, legal, (-.4, .25, .05) + (0.,) * 6, tuple(tuple(-x for x in row) for row in grid))
    root = dict(request_id='r', status='PRICED', rows=[0], root_legal=(True, True, True) + (False,) * 6, root_logits=(.2, .1, 0.) + (0.,) * 6)
    batch = NS(worlds=NS(pairs=[worlds]));item = NS(made=NS(worlds=worlds), detached=NS(address=NS(owner=0)))
    def negate(blocks, *args, **kwargs):
        return ([tuple(replace(w, opponent_logits=tuple(-x for x in w.opponent_logits)) if w is not None and w.opponent_requested else w
                       for w in pair) for pair in blocks], 0., None)
    s.reply.apply.side_effect = negate
    cases = {'M': dict(mode='M', action=dict(kind='move', id='rest')), 'MT': dict(mode='MT', action=dict(kind='move', id='rest'), team=roster()),
             'T': dict(mode='T', team=roster()), 'none': None}
    out = {}
    with patch.object(live.backups, 'backup_learner_max_fast', return_value=(first, second)), \
            patch.object(s, '_effect_guard', return_value={}):
        for name, oracle in cases.items():
            req = dict(owner='p1', lines=[], **({} if oracle is None else dict(oracle=oracle)))
            out[name] = s._decide_root(root, object(), batch, [dict(cause=None)], {'r': item}, {'r': req}, [], [], None, reply_name='FP')
        worlds[1].state.moves[0, 1, 0] = (1, 3, 0, 0)   # rest leaves world 1: the whole decision refuses
        req = dict(owner='p1', lines=[], oracle=cases['M'])
        out['M_unavailable'] = s._decide_root(root, object(), batch, [dict(cause=None)], {'r': item}, {'r': req}, [], [], None, reply_name='FP')
    return out


def scenarios():
    """Under JAX matmul precision 'highest' (production serving's; every response's pricer identity records it), whatever
    this process's environment says."""
    import jax
    previous = jax.config.jax_default_matmul_precision
    jax.config.update('jax_default_matmul_precision', 'highest')
    try:
        return canonical(dict(searches=_searches(), oracle=_oracle()))
    finally:
        jax.config.update('jax_default_matmul_precision', previous)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], 'w') as f:
        f.write(dumps(scenarios()) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
