"""Shared compiled encoder functions accept a catalog whose move ledger carries the registry's compiled rules.

MoveTables.rules is a gpu_engine.replay_rules_device.CompiledRules, an interned static record. The catalog structure
guard (live_protocol_runtime._catalog_structure_guard) admits exactly such a record as an immutable leaf: identity-checked
at bind and again at every validate, never traversed. Any other custom object is still refused.
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import unittest

APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class CompiledFunctionsOverRegistryRulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v4_encoder as fixture
        fixture.V4EncoderTests.setUpClass()
        f = fixture.V4EncoderTests
        from gpu_engine import v4_encoder
        cls.catalogs = {revision: v4_encoder.compile_encoder(f.source, f.inputdex, f.vocab, checkpoint_sha256='a' * 64,
                                                             feature_masks=f.masks, simulator_revision=revision)
                        for revision in (APRIL, DECEMBER)}

    def holder(self, catalog):
        import jax
        from pokezero.live_protocol_runtime import CompiledEncoderFunctions
        with jax.default_matmul_precision('highest'), jax.enable_x64(False):
            return CompiledEncoderFunctions(catalog)

    def test_a_production_compiled_catalog_builds_at_both_revisions(self):
        import jax
        for revision, catalog in self.catalogs.items():
            with self.subTest(revision=revision[:8]):
                self.assertEqual(catalog.moves.device.rules.revision, revision)
                holder = self.holder(catalog)
                with jax.default_matmul_precision('highest'), jax.enable_x64(False):
                    holder.require_catalog(catalog)

    def test_any_other_custom_object_is_still_refused(self):
        from pokezero.live_protocol_runtime import _catalog_structure_guard

        class Lookalike:
            revision = DECEMBER
        catalog = self.catalogs[DECEMBER]
        for bad in (Lookalike(), object()):
            with self.subTest(slot='rules', bad=type(bad).__name__):
                forged = replace(catalog, moves=replace(catalog.moves, device=catalog.moves.device._replace(rules=bad)))
                with self.assertRaisesRegex(ValueError, 'immutable compiled catalog constants required'):
                    _catalog_structure_guard(forged)
        from gpu_engine.replay_rules_device import CompiledRules
        shell = object.__new__(CompiledRules)   # the right type, not a registry record
        forged = replace(catalog, moves=replace(catalog.moves, device=catalog.moves.device._replace(rules=shell)))
        with self.assertRaisesRegex(ValueError, 'immutable compiled catalog constants required'):
            _catalog_structure_guard(forged)
        elsewhere = replace(catalog, moves=replace(catalog.moves, ids={**catalog.moves.ids, 'x': Lookalike()}))
        with self.assertRaisesRegex(ValueError, 'immutable compiled catalog constants required'):
            _catalog_structure_guard(elsewhere)

    def test_mutating_the_rules_record_after_bind_is_caught_at_validate(self):
        from gpu_engine import replay_rules_device
        from pokezero import replay_rules
        from pokezero.live_protocol_runtime import _catalog_structure_guard
        catalog = self.catalogs[DECEMBER]
        validate = _catalog_structure_guard(catalog)
        validate()
        rules = catalog.moves.device.rules
        original = object.__getattribute__(rules, '_rules')
        object.__setattr__(rules, '_rules', replay_rules.described_rules(APRIL))
        try:
            with self.assertRaisesRegex(ValueError, 'namespace drift: replay rules'):
                validate()
        finally:
            object.__setattr__(rules, '_rules', original)
        validate()
        self.assertIs(rules, replay_rules_device.compiled(replay_rules.described_rules(DECEMBER)))


if __name__ == '__main__':
    unittest.main()
