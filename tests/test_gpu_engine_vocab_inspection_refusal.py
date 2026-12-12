"""Inspection-builder output for an extended vocabulary is not accepted where a compiled encoder catalog is checked.

pokezero.vocab_extension_inspection returns catalog ARRAYS for an extended vocabulary (no device catalog can be compiled
from one). Three ways those arrays could try to reach a checked boundary, each refused:
- the arrays themselves, passed as a catalog;
- a copy of a genuine compiled v4 catalog with its ability and item tables rebuilt from the arrays;
- the genuine registered catalog itself with those tables swapped in place.
Boundaries: v4_encoder.check_catalog (the checked host boundary), engine_own_facts.compile_own_facts and
engine_retained_encoder_driver.prepare (the checked driver), and v5_observation.compile_adapter (the catalog binding of
the v5 live factory, v5_live_protocol.load_factory). The low-level fold (v4_encoder.fold_chunk and its jitted wrappers)
does not check catalog provenance and is not tested here.
"""
import dataclasses
import unittest

import jax.numpy as j

from gpu_engine import engine_own_facts as own
from gpu_engine import engine_retained_encoder_driver as driver
from gpu_engine import public_abilities, public_items, v4_encoder, v5_observation
from pokezero import vocab_extension_inspection as inspection
from pokezero.category_vocab import ExtendedCategoryVocabulary
import gpu_engine_leftovers_callers_fixture as fixture

V4_ABILITIES = ('Natural Cure', 'Early Bird', 'Shed Skin', 'Trace', 'Pressure', 'Truant', 'Levitate', 'Arena Trap',
                'Shadow Tag', 'Magnet Pull', 'Shield Dust')
NEW = ('ability:damp', 'belief:possible_ability:damp', 'belief:possible_ability:raindish',
       'belief:possible_item:chestoberry')
CATALOG_REFUSED = 'original (compiled v4 )?encoder catalog'


class InspectionOutputRefusalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LeftoversOwningCallerTests.setUpClass()
        f = fixture.LeftoversOwningCallerTests
        cls.catalog, cls.request, cls.own = f.f.catalog, f.request, f.own
        v = cls.catalog.vocabulary
        extension = tuple(t for t in NEW if not v.is_enumerated(t))
        assert extension, 'the fixture vocabulary already enumerates every probe name'
        cls.ext = ExtendedCategoryVocabulary(tokens=v.tokens, oov_buckets=v.oov_buckets, aliases=dict(v.aliases),
                                             extension=extension)
        source = cls.catalog.source
        cls.ability_arrays = inspection.ability_catalog_arrays(source, cls.ext, ability_names=V4_ABILITIES)
        cls.item_arrays = inspection.item_catalog_arrays(source, cls.ext)
        a, i = cls.ability_arrays, cls.item_arrays
        assert 'damp' in a.ids and 'chestoberry' in i.ids
        # Device tables rebuilt by hand from the arrays, carrying the genuine catalog's bindings.
        cls.abilities = public_abilities.AbilityCatalog(a.names, a.ids, public_abilities.AbilityTables(
            j.asarray(a.predicate, j.int32), j.asarray(a.category, j.int32), j.asarray(a.ids['pressure'], j.int32),
            source.device.binding, cls.catalog.abilities.device.binding))
        cls.items = public_items.ItemCatalog(i.names, i.ids, public_items.ItemTables(
            j.asarray(i.predicate, j.int32), j.asarray(i.category, j.int32), source.device.binding,
            cls.catalog.items.device.binding))

    def boundaries(self, catalog):
        return {'check_catalog': lambda: v4_encoder.check_catalog(catalog),
                'compile_own_facts': lambda: own.compile_own_facts(self.request, catalog),
                'compile_adapter': lambda: v5_observation.compile_adapter(catalog, model_config=None)}

    def assert_refused(self, catalog):
        for name, call in self.boundaries(catalog).items():
            with self.assertRaisesRegex(ValueError, CATALOG_REFUSED, msg=name):
                call()

    def assert_genuine_catalog_accepted(self):
        self.assertIs(v4_encoder.check_catalog(self.catalog), self.catalog)
        # The catalog check passes; the adapter then refuses only the missing model configuration.
        with self.assertRaisesRegex(ValueError, 'explicit v5 model/source namespace required'):
            v5_observation.compile_adapter(self.catalog, model_config=None)

    def test_the_arrays_are_refused_as_a_catalog(self):
        self.assert_genuine_catalog_accepted()
        for arrays in (self.ability_arrays, self.item_arrays):
            self.assertIs(type(arrays), inspection.CatalogArrays)
            self.assert_refused(arrays)

    def test_a_copy_spliced_with_the_rebuilt_tables_is_refused(self):
        for changes in (dict(abilities=self.abilities), dict(items=self.items),
                        dict(abilities=self.abilities, items=self.items)):
            self.assert_refused(dataclasses.replace(self.catalog, **changes))
        self.assert_genuine_catalog_accepted()

    def test_the_registered_catalog_with_tables_swapped_in_place_is_refused(self):
        fake = lambda _: driver.FakeScores(j.zeros(9), j.array(1, j.int32))
        prepare = lambda: driver.prepare(self.request, self.own, public_mode='retained-full', fake_forward=fake)
        original = self.catalog.abilities, self.catalog.items
        try:
            for name, table in (('abilities', self.abilities), ('items', self.items)):
                object.__setattr__(self.catalog, name, table)
                self.assert_refused(self.catalog)
                with self.assertRaisesRegex(ValueError, CATALOG_REFUSED):
                    prepare()
                object.__setattr__(self.catalog, 'abilities', original[0])
                object.__setattr__(self.catalog, 'items', original[1])
        finally:
            object.__setattr__(self.catalog, 'abilities', original[0])
            object.__setattr__(self.catalog, 'items', original[1])
        self.assert_genuine_catalog_accepted()
        prepare()   # the restored genuine catalog drives again


if __name__ == '__main__':
    unittest.main()
