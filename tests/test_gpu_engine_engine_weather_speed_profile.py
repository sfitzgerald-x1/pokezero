"""Actual-array Speed profile controls; literal source fixtures, no games/model."""
from copy import deepcopy
from dataclasses import replace
import unittest

import jax
import jax.numpy as j
import numpy as np

from gpu_engine import engine_weather_speed_profile as speed
from gpu_engine import engine_public_events as public, engine_request_source as source
from gpu_engine import items, public_belief, transition, v4_encoder
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from gpu_engine.state import empty_state
from pokezero.category_vocab import CategoryVocabulary
from pokezero.dex import normalize_id
from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
import test_gpu_engine_engine_own_facts as fixtures
import test_gpu_engine_v4_encoder as v4_fixture


class WeatherSpeedProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.DeviceOwnFactsTests.setUpClass()
        cls.f = fixtures.DeviceOwnFactsTests
        # Deliberately retain unsafe IDs in immutable metadata. Source variants
        # are unchanged Leftovers variants; injected physical values MUST fail.
        cls.metadata = deepcopy(cls.f.metadata)
        cls.metadata['vocabulary']['items'] += ['machobrace', 'quickclaw', 'starfberry']
        cls.table = transition.tables_from_metadata(cls.metadata)
        cls.engine = public.compile_catalog(cls.metadata, cls.table, public_moves=cls.f.catalog.moves,
            dex=cls.f.catalog.dex,
            exposure=public.HealthExposure(source.SHOWDOWN, 'gen3randombattle', True, False))
        cls.rules = source.load_source_rules(cls.f.f.root, cls.metadata, node=cls.f.f.node)
        cls.profile = cls.compile()

    @classmethod
    def compile(cls, metadata=None, **kwargs):
        return speed.compile_profile(cls.metadata if metadata is None else metadata,
            catalog=cls.f.catalog, engine_catalog=cls.engine, rules=cls.rules, **kwargs)

    def state(self, batch=1):
        state = empty_state(batch, seed=17)
        species = j.broadcast_to(j.arange(1, 7, dtype=j.int32), (batch, 2, 6))
        return state._replace(species=species, ability=species, base_ability=species,
            item=j.ones((batch, 2, 6), j.int32), stats=j.full((batch, 2, 6, 6), 199, j.int32),
            hp=j.full((batch, 2, 6), 199, j.int32), max_hp=j.full((batch, 2, 6), 199, j.int32),
            done=j.zeros(batch, bool))

    def streams(self, batch=1):
        return j.arange(501, 501 + batch, dtype=j.int32)

    def birth(self, state, profile=None, streams=None):
        return speed.qualify_birth(state, self.streams(state.item.shape[0]) if streams is None else streams,
            profile=self.profile if profile is None else profile)

    def retain(self, record, state, profile=None, streams=None):
        return speed.retain(record, state, self.streams(state.item.shape[0]) if streams is None else streams,
            profile=self.profile if profile is None else profile)

    def test_checks_all_twelve_actual_members_despite_unchanged_safe_source_inventory(self):
        state = self.state(4)
        source_items = {v.item for rows in self.f.catalog.source.variants for v in rows}
        self.assertEqual(source_items, {'Leftovers'})
        self.assertEqual(self.birth(state).qualified_birth.tolist(), [True] * 4)
        injected = state.item.at[0, 1, 5].set(3).at[1, 0, 4].set(4).at[2, 1, 2].set(5)
        record = self.birth(state._replace(item=injected))
        self.assertEqual(record.qualified_birth.tolist(), [False, False, False, True])
        # Same original metadata/catalog/source, not a membership assumption.
        self.assertIs(speed.check_profile(self.profile), self.profile.device)

    def test_unsafe_birth_stays_false_after_item_consumption(self):
        state = self.state(3)
        bad = state._replace(item=state.item.at[0, 1, 5].set(3).at[1, 0, 5].set(4).at[2, 1, 4].set(5))
        birth = self.birth(bad)
        consumed = bad._replace(item=j.zeros_like(bad.item))
        retained = self.retain(birth, consumed)
        self.assertEqual(retained.qualified_birth.tolist(), [False] * 3)
        self.assertEqual(self.retain(retained, state).qualified_birth.tolist(), [False] * 3)

    def test_supported_old_swap_and_zero_closure_and_new_unsafe_item_latch(self):
        state = self.state(2); birth = self.birth(state)
        # Existing production item writes consume old item to0; a lawful
        # old-item swap also cannot introduce anything outside the safe set.
        consumed = state._replace(item=state.item.at[0, 0, 5].set(0))
        swapped = consumed._replace(item=consumed.item.at[0, 1, 4].set(0).at[0, 0, 5].set(1))
        retained = self.retain(birth, swapped)
        self.assertEqual(retained.qualified_birth.tolist(), [True, True])
        unsafe = swapped._replace(item=swapped.item.at[1, 1, 5].set(4))
        refused = self.retain(retained, unsafe)
        self.assertEqual(refused.qualified_birth.tolist(), [True, False])
        self.assertEqual(self.retain(refused, consumed).qualified_birth.tolist(), [True, False])

    def test_none_at_birth_is_only_explicit_math_scope(self):
        itemless = self.state()._replace(item=j.zeros((1, 2, 6), j.int32))
        self.assertEqual(self.birth(itemless).qualified_birth.tolist(), [False])
        explicit = self.compile(allow_none_at_birth=True)
        self.assertEqual(self.birth(itemless, explicit).qualified_birth.tolist(), [True])
        self.assertFalse(bool(j.all(explicit.device.binding == self.profile.device.binding)))
        with self.assertRaises(ValueError):
            self.compile(allow_none_at_birth=1)

    def test_every_inactive_member_stat_stage_status_and_id_bounds(self):
        state = self.state(7)
        state = state._replace(stats=state.stats.at[0, 1, 5, 5].set(0).at[1, 0, 4, 5].set(2501),
            boosts=state.boosts.at[2, 1, 3, 4].set(-7).at[3, 0, 5, 4].set(7),
            status=state.status.at[4, 1, 5].set(7),
            item=state.item.at[5, 0, 5].set(-1))
        self.assertEqual(self.birth(state).qualified_birth.tolist(), [False] * 6 + [True])
        boundary = self.state()._replace(stats=self.state().stats.at[..., 5].set(2500),
            boosts=self.state().boosts.at[..., 4].set(6), status=j.full((1, 2, 6), 6, j.int32))
        self.assertEqual(self.birth(boundary).qualified_birth.tolist(), [True])
        for value in (0, 99):
            self.assertEqual(self.birth(self.state()._replace(
                species=self.state().species.at[0, 1, 5].set(value))).qualified_birth.tolist(), [False])

    def test_unowned_copied_ability_and_changed_base_stats_are_sticky_unknown(self):
        state = self.state(3); birth = self.birth(state)
        changed = state._replace(ability=state.ability.at[0, 1, 5].set(1),
            base_ability=state.base_ability.at[1, 0, 4].set(1),
            stats=state.stats.at[2, 1, 5, 5].add(1))
        retained = self.retain(birth, changed)
        self.assertEqual(retained.qualified_birth.tolist(), [False] * 3)
        self.assertEqual(self.retain(retained, state).qualified_birth.tolist(), [False] * 3)
        for value in (0, -1, 99):
            bad = state._replace(ability=state.ability.at[0, 1, 5].set(value))
            self.assertFalse(bool(self.birth(bad).qualified_birth[0]))

    def test_stream_namespace_and_batch_identity_bound_per_row(self):
        state = self.state(3); birth = self.birth(state)
        for name in ('engine_binding', 'source_binding', 'profile_binding'):
            wrong = birth._replace(**{name:getattr(birth, name).at[1, 0].add(1)})
            self.assertEqual(self.retain(wrong, state).qualified_birth.tolist(), [True, False, True])
        self.assertEqual(self.retain(birth, state, streams=j.array([501, 999, 503], j.int32)).qualified_birth.tolist(),
            [True, False, True])
        duplicates = self.birth(state, streams=j.array([501, 501, 503], j.int32))
        self.assertEqual(duplicates.qualified_birth.tolist(), [False, False, True])
        self.assertEqual(self.birth(state, streams=j.array([501, 0, 503], j.int32)).qualified_birth.tolist(),
            [True, False, True])
        with self.assertRaises(ValueError):
            self.retain(birth, self.state(2))

    def test_turn0_is_conservative_and_not_claimed_as_birth_attestation(self):
        state = self.state()._replace(turn=j.array([1], j.int32))
        self.assertEqual(self.birth(state).qualified_birth.tolist(), [False])
        # The proper carry can advance its turn; it is never reminted from a
        # later safe state or held-item scan.
        self.assertEqual(self.retain(self.birth(self.state()), state).qualified_birth.tolist(), [True])
        for changed in (self.state()._replace(done=j.ones(1, bool)),
                self.state()._replace(hp=self.state().hp.at[0, 1, 5].add(-1)),
                self.state()._replace(hp=j.zeros((1, 2, 6), j.int32))):
            self.assertEqual(self.birth(changed).qualified_birth.tolist(), [False])

    def test_fresh_batches_and_B8_record_layout_on_jitted_internal_path(self):
        data = speed.check_profile(self.profile)
        born = jax.jit(lambda state, streams:speed.qualify_birth_device(state, streams, data))
        retain = jax.jit(lambda record, state, streams:speed.retain_device(record, state, streams, data))
        for batch in (1, 8, 3):
            state = self.state(batch); streams = self.streams(batch)
            record = jax.block_until_ready(born(state, streams))
            self.assertEqual(record.qualified_birth.tolist(), [True] * batch)
            for binding in (record.engine_binding, record.source_binding, record.profile_binding):
                self.assertEqual(binding.shape, (batch, 8))
            self.assertTrue(all(v.shape[0] == batch for v in record))
            current = state._replace(item=state.item.at[0, 1, 5].set(3))
            refused = jax.block_until_ready(retain(record, current, streams))
            self.assertEqual(refused.qualified_birth.tolist(), [False] + [True] * (batch - 1))
            self.assertFalse(bool(retain(refused, state, streams).qualified_birth[0]))

    def test_exact_array_types_reject_float_wide_boolean_and_wrong_shapes(self):
        state = self.state()
        for name in ('item', 'ability', 'base_ability', 'status', 'stats', 'boosts'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.birth(state._replace(**{name:getattr(state, name).astype(j.float32)}))
        with self.assertRaises(ValueError):
            self.birth(state, streams=np.array([501], np.int64))
        with self.assertRaises(ValueError):
            self.birth(state._replace(item=j.ones((1, 2, 5), j.int32)))
        with self.assertRaises(ValueError):
            self.retain(self.birth(state)._replace(qualified_birth=j.ones(1, j.int32)), state)

    def test_original_profile_catalog_metadata_rules_and_device_edges_required(self):
        with self.assertRaises(ValueError):
            speed.check_profile(replace(self.profile))
        changed = deepcopy(self.metadata); changed['vocabulary']['items'][1] = 'quickclaw'
        with self.assertRaises(ValueError):
            self.compile(changed)
        old = self.profile.device
        object.__setattr__(self.profile, 'device', old._replace(birth_items=j.ones_like(old.birth_items)))
        try:
            with self.assertRaises(ValueError):
                self.birth(self.state())
        finally:
            object.__setattr__(self.profile, 'device', old)
        original = self.metadata['schema']; self.metadata['schema'] = 'changed-after-compile'
        try:
            with self.assertRaises(ValueError):
                self.birth(self.state())
        finally:
            self.metadata['schema'] = original
        with self.assertRaises(ValueError):
            speed.compile_profile(self.metadata, catalog=replace(self.f.catalog), engine_catalog=self.engine, rules=self.rules)
        with self.assertRaises(ValueError):
            speed.compile_profile(self.metadata, catalog=self.f.catalog, engine_catalog=replace(self.engine), rules=self.rules)
        with self.assertRaises(ValueError):
            speed.compile_profile(self.metadata, catalog=self.f.catalog, engine_catalog=self.engine, rules=replace(self.rules))


class DefenceBerrySpeedMathTests(unittest.TestCase):
    """R4 retained-FULL amend: Apicot/Ganlon are speed-math items, NOT historical generator items.

    Eating either changes one defence stage only: Apicot spd, Ganlon def (pinned simulator data/items.ts:276-278,
    2412-2414); Gen 3 moves the eat to the residual at hp <= maxhp/4 (data/mods/gen3/items.ts:13-23, 102-112).
    Neither has a Speed hook. Bound-source membership, metadata binding, actual birth qualification and sticky
    refusal are unchanged: only the allowlist consulted for the bound source inventory grows."""
    BERRIES = ('apicotberry', 'ganlonberry')

    @classmethod
    def setUpClass(cls):
        WeatherSpeedProfileTests.setUpClass()
        cls.w = WeatherSpeedProfileTests
        cls.metadata = deepcopy(cls.w.metadata)
        names = cls.metadata['vocabulary']['items']
        names += [n for n in cls.BERRIES if n not in names]
        cls.ids = {n: i for i, n in enumerate(names) if i}
        cls.both = cls.bound(('Leftovers', 'Apicot Berry', 'Ganlon Berry'))
        cls.apicot_only = cls.bound(('Leftovers', 'Apicot Berry'))
        cls.profile = cls.compile(cls.both)

    @classmethod
    def bound(cls, shown):
        """Literal bound source over the module's fixture species/abilities; every member may hold each shown item."""
        species = cls.metadata['vocabulary']['species'][1:]
        abilities = cls.metadata['vocabulary']['abilities'][1:]
        variants = {name: Gen3RandbatSpeciesUniverse(name, 80, tuple(Gen3RandbatVariant(
            'speed-' + name + '-' + normalize_id(item), 'fixture', name, 'fixture', 80, ('Surf', 'Hidden Power Ice'),
            ability, item) for item in shown)) for name, ability in zip(species, abilities)}
        literal = Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None,
            'literal-speed-berry-source'), variants)
        labels = set(cls.w.f.vocab.tokens) | {'belief:possible_item:' + normalize_id(item) for item in shown}
        catalog = v4_encoder.compile_encoder(public_belief.compile_source(literal), cls.w.f.dex,
            CategoryVocabulary(tuple(sorted(labels))), checkpoint_sha256='a' * 64,
            feature_masks=v4_fixture.V4EncoderTests.masks, simulator_revision=ENGINE_MECHANICS_REVISION)
        table = transition.tables_from_metadata(cls.metadata)
        engine = public.compile_catalog(cls.metadata, table, public_moves=catalog.moves, dex=catalog.dex,
            exposure=public.HealthExposure(source.SHOWDOWN, 'gen3randombattle', True, False))
        rules = source.load_source_rules(cls.w.f.f.root, cls.metadata, node=cls.w.f.f.node)
        return dict(catalog=catalog, engine=engine, rules=rules, table=table)

    @classmethod
    def compile(cls, bound, metadata=None, **kwargs):
        return speed.compile_profile(cls.metadata if metadata is None else metadata, catalog=bound['catalog'],
            engine_catalog=bound['engine'], rules=bound['rules'], **kwargs)

    def state(self, batch, item):
        return WeatherSpeedProfileTests.state(self, batch)._replace(item=j.asarray(item, j.int32))

    def streams(self, batch):
        return j.arange(701, 701 + batch, dtype=j.int32)

    def birth(self, state, profile=None):
        return speed.qualify_birth(state, self.streams(state.item.shape[0]),
            profile=self.profile if profile is None else profile)

    def retain(self, record, state, profile=None):
        return speed.retain(record, state, self.streams(state.item.shape[0]),
            profile=self.profile if profile is None else profile)

    def test_bound_source_preparation_keeps_generator_union_and_actual_membership(self):
        self.assertEqual(speed.SPEED_MATH_ITEMS, speed.SOURCE_ITEMS + self.BERRIES)
        self.assertFalse(set(self.BERRIES) & set(speed.SOURCE_ITEMS))  # the historical generator union is unchanged
        present = {normalize_id(v.item) for rows in self.both['catalog'].source.variants for v in rows}
        self.assertEqual(present, {'leftovers', 'apicotberry', 'ganlonberry'})
        names = self.metadata['vocabulary']['items']
        want = [False] + [n in present for n in names[1:]]
        # Birth/current tables are the ACTUAL bound source items, not the allowlist (machobrace etc. stay False).
        self.assertEqual(np.asarray(self.profile.device.birth_items).tolist(), want)
        self.assertEqual(np.asarray(self.profile.device.current_items).tolist(), [True] + want[1:])
        self.assertIs(speed.check_profile(self.profile), self.profile.device)
        narrower = self.compile(self.apicot_only)
        self.assertFalse(bool(np.asarray(narrower.device.birth_items)[self.ids['ganlonberry']]))
        self.assertFalse(bool(j.all(narrower.device.binding == self.profile.device.binding)))
        # Metadata binding: the berry source/rules under metadata that lacks the berries is refused.
        with self.assertRaises(ValueError):
            self.compile(self.both, metadata=self.w.metadata)

    def test_actual_birth_consumption_retains_qualification_and_unchanged_speed_for_both_berries(self):
        apicot, ganlon, leftovers = (self.ids[n] for n in ('apicotberry', 'ganlonberry', 'leftovers'))
        pinch = np.asarray(self.both['table'].items.pinch_stat)
        self.assertEqual((int(pinch[apicot]), int(pinch[ganlon])), (3, 1))  # spd, def; the Speed stage is 4
        held = [[[apicot] * 6] * 2, [[ganlon] * 6] * 2, [[apicot, ganlon, leftovers] * 2] * 2]
        state = self.state(3, held)
        birth = self.birth(state)
        self.assertEqual(birth.qualified_birth.tolist(), [True] * 3)
        # The production residual eat at hp <= maxhp/4 over the berry metadata's own item tables.
        hurt = state._replace(hp=j.full((3, 2, 6), 40, j.int32))
        item, boosts = items.consume_pinch(self.both['table'].items, hurt.item, hurt.boosts, hurt.hp, hurt.max_hp)
        h, base = np.asarray(held), np.asarray(state.boosts)
        berry = (h == apicot) | (h == ganlon)
        self.assertEqual(np.asarray(item).tolist(), np.where(berry, 0, h).tolist())
        raised = np.zeros(base.shape, np.int32)
        raised[..., 3] += h == apicot
        raised[..., 1] += h == ganlon
        np.testing.assert_array_equal(np.asarray(boosts), np.minimum(6, base + raised))
        eaten = hurt._replace(item=item, boosts=boosts)
        # Unchanged Speed: stored Spe and the Spe stage are exactly the birth values for every member.
        np.testing.assert_array_equal(np.asarray(eaten.stats[..., 5]), np.asarray(state.stats[..., 5]))
        np.testing.assert_array_equal(np.asarray(eaten.boosts[..., 4]), base[..., 4])
        retained = self.retain(birth, eaten)
        self.assertEqual(retained.qualified_birth.tolist(), [True] * 3)
        self.assertEqual(self.retain(retained, eaten).qualified_birth.tolist(), [True] * 3)
        np.testing.assert_array_equal(np.asarray(retained.birth_spe), np.asarray(state.stats[..., 5]))

    def test_unsupported_speed_affecting_source_item_still_refuses(self):
        for shown in ('Macho Brace', 'Quick Claw', 'Starf Berry'):
            with self.subTest(item=shown):
                self.assertNotIn(normalize_id(shown), speed.SPEED_MATH_ITEMS)
                bound = self.bound(('Leftovers', 'Apicot Berry', 'Ganlon Berry', shown))
                with self.assertRaisesRegex(ValueError, 'unsupported or unmapped bound source speed inventory'):
                    self.compile(bound)

    def test_item_absent_from_the_bound_source_is_refused_and_sticky(self):
        apicot, ganlon, starf = (self.ids[n] for n in ('apicotberry', 'ganlonberry', 'starfberry'))
        narrower = self.compile(self.apicot_only)
        state = self.state(3, j.full((3, 2, 6), apicot, j.int32))
        absent = state._replace(item=state.item.at[0, 1, 5].set(ganlon).at[1, 0, 2].set(starf))
        # Ganlon is on the speed-math allowlist but absent from THIS bound source: never admitted at birth.
        self.assertEqual(self.birth(absent, narrower).qualified_birth.tolist(), [False, False, True])
        self.assertEqual(self.birth(absent).qualified_birth.tolist(), [True, False, True])
        birth = self.birth(state, narrower)
        swapped = state._replace(item=state.item.at[2, 0, 0].set(ganlon))
        refused = self.retain(birth, swapped, narrower)
        self.assertEqual(refused.qualified_birth.tolist(), [True, True, False])
        self.assertEqual(self.retain(refused, state, narrower).qualified_birth.tolist(), [True, True, False])

    def test_invalid_prior_birth_stays_refused_after_berry_consumption(self):
        apicot, ganlon, quick = (self.ids[n] for n in ('apicotberry', 'ganlonberry', 'quickclaw'))
        clean = self.state(4, [[[apicot, ganlon] * 3] * 2] * 4)
        # Row 0 holds an unsupported item at birth; row 1 is not turn 0; row 2 is not at full HP; row 3 is valid.
        invalid = clean._replace(item=clean.item.at[0, 0, 3].set(quick), turn=clean.turn.at[1].set(1),
            hp=clean.hp.at[2, 1, 4].add(-1))
        birth = self.birth(invalid)
        self.assertEqual(birth.qualified_birth.tolist(), [False, False, False, True])
        hurt = invalid._replace(item=invalid.item.at[0, 0, 3].set(0), hp=j.full((4, 2, 6), 40, j.int32))
        item, boosts = items.consume_pinch(self.both['table'].items, hurt.item, hurt.boosts, hurt.hp, hurt.max_hp)
        eaten = hurt._replace(item=item, boosts=boosts)
        retained = self.retain(birth, eaten)
        self.assertEqual(retained.qualified_birth.tolist(), [False, False, False, True])
        self.assertEqual(self.retain(retained, clean).qualified_birth.tolist(), [False, False, False, True])
        # A record born under another profile (the Leftovers-only source) is never adopted by this one.
        leftovers = self.state(4, j.full((4, 2, 6), self.ids['leftovers'], j.int32))
        foreign = self.birth(leftovers, self.w.profile)
        self.assertEqual(foreign.qualified_birth.tolist(), [True] * 4)
        self.assertEqual(self.retain(foreign, leftovers).qualified_birth.tolist(), [False] * 4)


if __name__ == '__main__':
    unittest.main()
