"""The sleep fold's replay rules are one of the encoder catalog's admitted rule aliases.

public_sleep.SleepTables.rules holds the move ledger's interned CompiledRules record, and the catalog carries it twice:
catalog.sleep.rules and catalog.context.sleep.rules. v4_encoder registers both paths with the catalog admission, so
v4_encoder.catalog_rules (and every entry point that admits a catalog) refuses a catalog whose sleep tables replay a
different revision from its move ledger, whichever object carries the foreign tables.
"""
from dataclasses import replace
import importlib.util
import unittest

from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION
SLEEP_PATHS = (('sleep', 'rules'), ('context', 'sleep', 'rules'))


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class SleepRuleAliasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v4_encoder as fixture
        from gpu_engine import replay_rules_device, v4_encoder

        fixture.V4EncoderTests.setUpClass()
        cls.f = fixture.V4EncoderTests()
        cls.v4_encoder = v4_encoder
        cls.rd = replay_rules_device
        cls.catalogs = {revision: cls._compile(revision) for revision in (APRIL, DECEMBER)}

    @classmethod
    def _compile(cls, revision):
        return cls.v4_encoder.compile_encoder(
            cls.f.source, cls.f.inputdex, cls.f.vocab, checkpoint_sha256='a' * 64,
            feature_masks=dict(cls.f.masks), simulator_revision=revision)

    def test_both_sleep_aliases_are_registered(self):
        registered = set(self.rd.rule_paths(self.v4_encoder.Catalog))
        for path in SLEEP_PATHS:
            self.assertIn(path, registered)

    def test_a_genuine_catalog_holds_the_admitted_record_in_both_sleep_aliases(self):
        for revision, catalog in self.catalogs.items():
            with self.subTest(revision=revision[:8]):
                expected = self.rd.compiled_for_revision(revision)
                self.assertIs(self.v4_encoder.catalog_rules(catalog), expected)
                self.assertIs(catalog.sleep.rules, expected)
                self.assertIs(catalog.context.sleep, catalog.sleep)
                self.assertIs(catalog.context.sleep.rules, expected)

    def test_a_mixed_sleep_revision_is_refused_in_either_alias(self):
        for base, donor in ((APRIL, DECEMBER), (DECEMBER, APRIL)):
            foreign = self.catalogs[donor].sleep
            # the catalog's own sleep tables replaced (in place and by copy), and only the context's
            variants = []
            mutated = self._compile(base)
            object.__setattr__(mutated, 'sleep', foreign)
            variants.append(('catalog.sleep in place', mutated))
            variants.append(('catalog.sleep by copy', replace(self._compile(base), sleep=foreign)))
            genuine = self._compile(base)
            variants.append(('context.sleep', replace(genuine, context=genuine.context._replace(sleep=foreign))))
            for kind, catalog in variants:
                with self.subTest(base=base[:8], donor=donor[:8], kind=kind):
                    with self.assertRaises(ValueError):
                        self.v4_encoder.catalog_rules(catalog)
                    with self.assertRaises(ValueError):
                        self.rd.admit_engine(catalog)


if __name__ == '__main__':
    unittest.main()
