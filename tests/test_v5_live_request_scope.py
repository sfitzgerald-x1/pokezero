"""The live v5 actor's request scope (v5_live_protocol._request_scope): the factory's and the adapter's catalog walks run
once per decision, at its entry, and every refusal kind still refuses the next decision.

Uses test_gpu_engine_v5_live_protocol's literal fixture (faked archive loader and raw head; the original public fold,
own request, encoder and append execute). Each refusal case breaks one binding, decides, expects the refusal and the
poisoned actor, then restores the binding so the shared factory stays usable."""
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax

from gpu_engine import v5_live_protocol as p, v4_encoder
from pokezero.live_protocol_runtime import CompiledEncoderFunctions


class RequestScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Live serving runs under the pinned default matmul precision 'highest' (the server's --matmul-precision) and the
        # actor refuses a decision outside it, so the whole class runs inside that pin.
        precision = jax.default_matmul_precision('highest')
        precision.__enter__()
        cls.addClassCleanup(precision.__exit__, None, None, None)
        import test_gpu_engine_v5_live_protocol as fixture
        fixture.V5LiveProtocolTests.setUpClass()
        cls.base = fixture.V5LiveProtocolTests
        cls.addClassCleanup(fixture.V5LiveProtocolTests.doClassCleanups)
        cls.clock = patch.object(p, 'time', SimpleNamespace(monotonic=lambda: 100.))
        cls.clock.start(); cls.addClassCleanup(cls.clock.stop)
        cls.stream = 900

    def fresh(self):
        type(self).stream += 1
        actor = self.base.factory.create_actor()
        with jax.default_matmul_precision('highest'):
            actor.begin_game(battle_id=f'scope-{self.stream}', owner='p1', seed=42, stream_id=self.stream)
            request = self.base.f.fixture.request(0)
            lines = tuple(self.base.f.fixture.public.prefix) + ('|turn|1', '|request|' + json.dumps(request))
            actor.accept_owner_stream(battle_id=actor.battle_id, owner='p1', generation=actor.generation,
                                      prefix_sha256=actor.prefix_sha256, lines=lines)
        return actor

    def decide(self, actor):
        return actor.decide(actor.snapshot_boundary(), rng=random.Random(5))

    def test_walks_run_once_per_decision(self):
        actor = self.fresh()
        self.decide(actor)   # compiled; now count one warm decision
        actor = self.fresh()
        plans = structure = 0
        original_plan, original_require = v4_encoder._check_catalog_plan, CompiledEncoderFunctions.require_catalog

        def plan(*a, **k):
            nonlocal plans; plans += 1
            return original_plan(*a, **k)

        def require(self_, catalog):
            nonlocal structure; structure += 1
            return original_require(self_, catalog)
        from gpu_engine import replay_rules_device
        rechecks = accessor = 0
        original_check, original_rules = replay_rules_device.check, v4_encoder.catalog_rules

        def check(*a, **k):
            nonlocal rechecks; rechecks += 1
            return original_check(*a, **k)

        def catalog_rules(*a, **k):
            nonlocal accessor; accessor += 1
            return original_rules(*a, **k)
        with patch.object(v4_encoder, '_check_catalog_plan', plan), \
                patch.object(CompiledEncoderFunctions, 'require_catalog', require), \
                patch.object(replay_rules_device, 'check', check), patch.object(v4_encoder, 'catalog_rules', catalog_rules):
            self.decide(actor)
        # Entry: _checked's walk and plan check, the adapter's checked_catalog walk. Then the catalog's replay-rule
        # admission is re-authenticated on use: each retained-admission check (one per public dispatch) and each
        # direct rules read walks the plan exactly once, and nothing else walks it.
        self.assertGreaterEqual(rechecks, 1)
        self.assertEqual(plans, 1 + rechecks + accessor)
        self.assertEqual(structure, 2)
        self.assertEqual(actor.status, 'ACTIVE')

    def refused(self, message, break_, restore):
        actor = self.fresh()
        break_()
        try:
            with self.assertRaisesRegex(ValueError, message):
                self.decide(actor)
            self.assertEqual(actor.status, 'POISONED')
        finally:
            restore()
        self.decide(self.fresh())   # restored: decisions succeed again

    def test_factory_record_drift_refuses(self):
        factory = self.base.factory; forward = factory.forward
        self.refused('original immutable v5 protocol factory',
                     lambda: object.__setattr__(factory, 'forward', lambda inputs: forward(inputs)),
                     lambda: object.__setattr__(factory, 'forward', forward))

    def test_encoder_function_drift_refuses(self):
        encoder = self.base.factory.encoder; step = encoder.step
        self.refused('function namespace drift',
                     lambda: object.__setattr__(encoder, 'step', jax.jit(lambda s, c: step(s, c))),
                     lambda: object.__setattr__(encoder, 'step', step))

    def test_catalog_structure_drift_refuses(self):
        catalog = self.base.factory.catalog; masks = catalog.masks
        self.refused('namespace drift: structure',
                     lambda: object.__setattr__(catalog, 'masks', v4_encoder.Masks(**vars(masks))),
                     lambda: object.__setattr__(catalog, 'masks', masks))

    def test_adapter_drift_refuses(self):
        adapter = self.base.factory.adapter; tables = adapter.tables
        self.refused('original live v5 observation adapter',
                     lambda: object.__setattr__(adapter, 'tables', tables._replace()),
                     lambda: object.__setattr__(adapter, 'tables', tables))

    def test_catalog_plan_drift_refuses(self):
        # A plan-level refusal (v4_encoder.check_catalog) with the structure guard intact: the plan check itself.
        original = v4_encoder._check_catalog_plan

        def refuse(*a, **k):
            raise ValueError('original encoder catalog edges required')
        self.refused('original encoder catalog edges', lambda: setattr(v4_encoder, '_check_catalog_plan', refuse),
                     lambda: setattr(v4_encoder, '_check_catalog_plan', original))

    def test_precision_drift_refuses_outside_the_decision_recipe(self):
        with jax.enable_x64(True):
            with self.assertRaisesRegex(ValueError, 'precision drift'):
                p.check_factory(self.base.factory)

    def test_traced_check_refuses(self):
        with self.assertRaisesRegex(ValueError, 'cannot be traced'):
            jax.jit(lambda x: p._checked(self.base.factory) or x)(jax.numpy.zeros(()))

    def test_scope_is_per_thread_and_restored(self):
        with jax.default_matmul_precision('highest'):
            with p._request_scope(self.base.factory):
                self.assertIs(p._REQUEST.factory, self.base.factory)
            self.assertIsNone(getattr(p._REQUEST, 'factory', None))


if __name__ == '__main__':
    unittest.main()
