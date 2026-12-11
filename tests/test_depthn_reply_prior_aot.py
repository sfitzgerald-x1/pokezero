"""The reply prior's executable-cache key names the reply model (gpu_engine.depthn_reply_prior.ReplyPrior).

A modes server hosts several reply models (FP, H) in one process and one executable cache. Their programs close over the
evaluator (its config and precision) and the views, and two reply models can have the same input signature. So the key
carries each model's declared identity (archive, checkpoint, view) and the evaluator's own identity: an executable written
for one reply model is never returned to another, and the same model in a later process still hits.

CPU: the pinned CPU XLA build cannot execute a deserialized fused kernel (tests/test_depthn_aot.py), so the hit test uses an
aliasing evaluator, and the no-sharing test executes only freshly compiled programs.
"""
import tempfile
import types
import unittest
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gpu_engine.depthn_aot import ExecutableCache
from gpu_engine.depthn_reply_prior import ReplyPrior


class Output(NamedTuple):
    policy_logits: object


class Scaled:
    """A reply model whose program is params * inputs * scale (a fused kernel): models that differ only in `scale` share
    every input signature."""
    def __init__(self, scale, name):
        self.scale, self.params, self.identity = scale, {'w': jnp.ones(9, jnp.float32)}, ('stub', name, 'float32')

    def __call__(self, params, inputs):
        return Output(params['w'] * inputs['a'] * self.scale)


class Aliasing:
    """A reply model whose program returns its input (an aliasing executable the CPU build can deserialize and run)."""
    def __init__(self, name, identity=True):
        self.params = {'w': jnp.ones(9, jnp.float32)}
        if identity:
            self.identity = ('stub', name, 'float32')

    def __call__(self, params, inputs):
        return Output(inputs['a'])


def views(state, public, owner):
    return None, None, None, {'a': np.full((1, 9), float(state), np.float32)}


WORLDS = [types.SimpleNamespace(state=np.float32(2.0), public=np.float32(0.0))]


def declared(name):
    return dict(archive_sha256=name * 64, checkpoint_sha256=name.upper() * 64, view='b')


class ReplyPriorKeyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def cache(self):
        return ExecutableCache(self.directory, source='a' * 40, static=('modes', 1), device=jax.devices()[0])

    def prior(self, evaluator, identity, cache):
        return ReplyPrior(None, evaluator, views=views, self_moves=False, identity=identity, program_cache=cache)

    def test_two_reply_models_with_one_signature_never_share_an_executable(self):
        cache = self.cache()
        fp = self.prior(Scaled(1.0, 'fp'), declared('a'), cache)
        human = self.prior(Scaled(2.0, 'h'), declared('b'), cache)
        np.testing.assert_array_equal(fp.logits(WORLDS, 0), np.full((1, 9), 2.0, np.float32))
        np.testing.assert_array_equal(human.logits(WORLDS, 0), np.full((1, 9), 4.0, np.float32))
        self.assertEqual((cache.events['hits'], cache.events['misses'], cache.events['writes']), (0, 2, 2))
        self.assertEqual(len(list(self.directory.glob('*.jax'))), 2)

    def test_the_declared_identity_alone_separates_models(self):
        # the same evaluator identity (as two archives loaded through one evaluator class at one precision would have
        # if the archive were not part of it), told apart by the declared archive and checkpoint
        cache = self.cache()
        self.prior(Scaled(1.0, 'same'), declared('a'), cache).logits(WORLDS, 0)
        self.prior(Scaled(1.0, 'same'), declared('b'), cache).logits(WORLDS, 0)
        self.assertEqual((cache.events['hits'], cache.events['misses']), (0, 2))

    def test_the_same_reply_model_in_a_later_process_hits(self):
        self.prior(Aliasing('fp'), declared('a'), self.cache()).logits(WORLDS, 0)
        later = self.cache()
        np.testing.assert_array_equal(self.prior(Aliasing('fp'), declared('a'), later).logits(WORLDS, 0),
                                      np.full((1, 9), 2.0, np.float32))
        self.assertEqual((later.events['hits'], later.events['misses']), (1, 0))
        other = self.cache()
        self.prior(Aliasing('h'), declared('b'), other).logits(WORLDS, 0)
        self.assertEqual((other.events['hits'], other.events['misses']), (0, 1))

    def test_a_reply_model_with_no_identity_compiles_without_the_cache(self):
        prior = self.prior(Aliasing('anon', identity=False), None, self.cache())
        self.assertIsNone(prior.program_cache)
        np.testing.assert_array_equal(prior.logits(WORLDS, 0), np.full((1, 9), 2.0, np.float32))
        self.assertEqual(list(self.directory.glob('*.jax')), [])


if __name__ == '__main__':
    unittest.main()
