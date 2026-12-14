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


    def test_the_identity_covers_the_rules(self):
        """Two catalogs that differ only in their rules have the same fold binding but different identities: the holder's
        identity (catalog_identity) and the world binding's encoder_identity both carry the rules' registry digest."""
        import numpy as np
        from gpu_engine import constructor_worlds as cw
        from pokezero.live_protocol_runtime import catalog_identity
        april, december = self.catalogs[APRIL], self.catalogs[DECEMBER]
        self.assertEqual(np.asarray(april.binding).tolist(), np.asarray(december.binding).tolist())
        self.assertNotEqual(catalog_identity(april), catalog_identity(december))
        self.assertNotEqual(cw.encoder_identity(april), cw.encoder_identity(december))
        self.assertNotEqual(self.holder(april).identity, self.holder(december).identity)
        self.assertEqual(self.holder(december).identity, catalog_identity(december))


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class RealServingConstructorsTests(unittest.TestCase):
    """The constructors the evaluators use, on a catalog compiled by the production compile_encoder at December:
    v5_live_protocol.load_factory (its CompiledEncoderFunctions holder) and the JaxBackend each actor builds. Only the
    archive loader and the model head are faked."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v5_observation as fixtures
        from gpu_engine import v4_encoder
        from pokezero import live_protocol_actor as live
        fixtures.V5ObservationTests.setUpClass()
        f = fixtures.V5ObservationTests
        cls.config = f.adapter.model_config
        base = f.catalog
        cls.masks = f.fixture.masks
        cls.catalogs = {revision: v4_encoder.compile_encoder(base.source, base.dex, base.vocabulary, simulator_revision=revision,
                                                             checkpoint_sha256=base.checkpoint_sha256, feature_masks=cls.masks)
                        for revision in (APRIL, DECEMBER)}
        cls.live = live

    def contract(self, revision, catalog):
        """The fixture catalog's contract for `revision`. A declarable mechanics revision is declared the way serving
        declares it (ActorContract.for_set_source(None, revision), where the tree has that declaration); the champion's
        revision is the champion contract's own. The fixture's checkpoint, vocabulary, source and model then replace
        the champion's bindings, as callers do."""
        from dataclasses import replace
        from pokezero import v5_contract
        live = self.live
        if revision != live.ActorContract.champion().showdown_revision and hasattr(live.ActorContract, 'for_set_source'):
            base = live.ActorContract.for_set_source(None, revision)
        else:
            base = replace(live.ActorContract.champion(), showdown_revision=revision)
        return replace(base, checkpoint_sha256=catalog.checkpoint_sha256, category_vocab_sha256=live._vocab_sha(catalog.vocabulary),
                       belief_set_source_hash=catalog.source.source_hash, model_config_sha256=v5_contract._sha(self.config.metadata()),
                       feature_masks=tuple((k, self.masks[k]) for k in live.MASK_NAMES),
                       categorical_vocab_size=catalog.vocabulary.size)

    def factory(self, contract, catalog):
        import jax
        import jax.numpy as j
        from unittest.mock import patch
        from gpu_engine import v5_live_protocol as p

        def forward(params, inputs, config, **kwargs):
            count = inputs['history_mask'].shape[0]
            return p.model.Output(j.zeros((count, 9), j.float32), j.full(count, .2, j.float32), None, inputs['history_mask'][:, 0])
        with patch.object(p.model, 'load', return_value=({}, self.config, {'weights_archive_sha256': 'b' * 64})), \
                patch.object(p.model, 'forward', side_effect=forward), jax.default_matmul_precision('highest'):
            return p.load_factory('/synthetic-only', catalog=catalog, contract=contract, expected_archive_sha256='b' * 64,
                                  expected_checkpoint_sha256=catalog.checkpoint_sha256,
                                  expected_category_vocabulary_sha256=self.config.category_vocabulary_sha256,
                                  expected_label_vocabulary_sha256=self.config.label_vocabulary.sha256, enable_v5=True)

    def test_load_factory_and_its_jax_backend_build_on_the_december_catalog(self):
        """On the integrated tree December is declarable, so the December serving path is the DECLARED one: the contract
        is ActorContract.for_set_source('sets-24c80eef', December), the catalog is compiled by the serving module itself
        (compile_declared_catalog, the production compile_encoder at December) over the real December set source and
        its verified mechanics checkout, and the fake model is sized to that source's own vocabularies. Only model.load
        and model.forward are faked; load_factory, its CompiledEncoderFunctions holder, create_actor and the JaxBackend
        begin_game builds are real."""
        import os
        import jax
        import jax.numpy as j
        import numpy as np
        from unittest.mock import patch
        from gpu_engine import v5_live_protocol as p
        from gpu_engine.private_team import vocabulary_binding
        from pokezero import mechanics_revision, set_source, v5_contract
        from pokezero.v5_model import V5ModelConfig
        root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        if not root:
            self.skipTest('needs the verified December checkout (POKEZERO_ENGINE_SHOWDOWN_ROOT)')
        import test_set_source_python_reader as reader
        tables = set_source.load('sets-24c80eef', set_source_root=root, mechanics_root=root)
        vocabulary = tables.category_vocabulary
        config = V5ModelConfig(vocabulary.size, np.asarray(vocabulary_binding(vocabulary), dtype='>u4').tobytes().hex(),
                               tables.label_vocabulary, width=8, layers=1, attention_heads=2, expert_width=8,
                               value_hidden=(8, 8))
        contract = replace(self.live.ActorContract.for_set_source('sets-24c80eef', mechanics_revision=DECEMBER),
                           checkpoint_sha256='c' * 64, model_config_sha256=v5_contract._sha(config.metadata()))
        checkout = reader._verified(root, contract)
        catalog = p.compile_declared_catalog(contract, checkout=checkout, source=tables.world.source, vocabulary=vocabulary,
                                             checkpoint_sha256=contract.checkpoint_sha256)
        self.assertEqual(catalog.moves.device.rules.revision, DECEMBER)
        metadata = {'weights_archive_sha256': 'b' * 64}
        set_source.write_declaration(metadata, 'sets-24c80eef')
        mechanics_revision.write_declaration(metadata, DECEMBER)

        def forward(params, inputs, config, **kwargs):
            count = inputs['history_mask'].shape[0]
            return p.model.Output(j.zeros((count, 9), j.float32), j.full(count, .2, j.float32), None, inputs['history_mask'][:, 0])
        with patch.object(p.model, 'load', return_value=({}, config, metadata)), \
                patch.object(p.model, 'forward', side_effect=forward), jax.default_matmul_precision('highest'):
            factory = p.load_factory('/synthetic-only', catalog=catalog, contract=contract, expected_archive_sha256='b' * 64,
                                     expected_checkpoint_sha256=contract.checkpoint_sha256,
                                     expected_category_vocabulary_sha256=config.category_vocabulary_sha256,
                                     expected_label_vocabulary_sha256=config.label_vocabulary.sha256, enable_v5=True,
                                     expected_set_source='sets-24c80eef', expected_mechanics_revision=DECEMBER)
            self.assertIs(factory.catalog.moves.device.rules, catalog.moves.device.rules)
            with jax.enable_x64(False):
                actor = factory.create_actor()
                actor.begin_game(battle_id='rules-guard', owner='p1', seed=42, stream_id=1)
                actor.close_game()

    def test_a_catalog_replaying_another_revision_than_the_contract_is_refused(self):
        catalog = self.catalogs[DECEMBER]
        with self.assertRaises(ValueError) as caught:
            self.factory(self.contract(APRIL, catalog), catalog)
        self.assertEqual(type(caught.exception).__name__, 'SimulatorRevisionMismatch')


class RegistryDigestPinTests(unittest.TestCase):
    """The revision -> rules-digest mapping each contract revision relies on, pinned. A change to a rules record is a
    deliberate update of these literals, never a silent drift."""

    PINNED = {
        APRIL: '98d28562f7a49a8e7bd35550f85d9b585c16a9b320747240d9f9cad86838ae23',
        DECEMBER: 'bace50d1a3e920cc20ac92ac28448eaaed6804068cac4ab81c3cdfee5b90fceb',
    }

    def test_each_revisions_rules_hash_to_the_pinned_digest(self):
        from pokezero import replay_rules
        self.assertEqual(set(replay_rules.DESCRIBED_REVISIONS), set(self.PINNED))
        for revision, digest in self.PINNED.items():
            with self.subTest(revision=revision[:8]):
                self.assertEqual(replay_rules.described_rules(revision).digest, digest)


if __name__ == '__main__':
    unittest.main()
