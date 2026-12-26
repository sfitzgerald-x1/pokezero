"""Cross-meta collection: shared-vocabulary loads, per-format rosters and tables, merged rows, format conditioning, and a
tiny collect -> train -> specialize run.

CPU only. The collector runs its real sampling, refill, finalize and row code over the inert encoder, actor and engine
stand-ins of test_gpu_engine_v2_collector; the trainer is the real one on a tiny model. The registry holds one real
lineage, so a second record is patched in. No test builds a real set source or team pool.
"""
from dataclasses import dataclass, replace
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import weakref

import numpy as np

import test_multimeta_train_foundation as foundation
from _torch_state import torch_state_module_setup
from pokezero import mixture_runtime, set_source, set_source_mixture as mixtures, shared_gen3_vocab as shared
from pokezero.v5_contract import MAX_VARIANTS, LabelVocabulary

try:
    import jax
    import jax.numpy as j
    import torch
except ImportError:
    torch = None

setUpModule = torch_state_module_setup()

OLDER, NEWER = 'gen3-older', 'gen3-newer'
PINS = {OLDER: foundation.HISTORICAL, NEWER: foundation.TARGET}
ROWS = {OLDER: 20, NEWER: 21, mixtures.UNKNOWN_FORMAT: 22, mixtures.LIVE_FORMAT: 23}
TAGS = {OLDER: 3., NEWER: 5.}
CATEGORY_SIZE = 64


def shared_vocabulary():
    foundation.SharedVocabularyTests.setUpClass()
    return foundation.SharedVocabularyTests.vocabulary


class SharedLoadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocabulary = shared_vocabulary()

    def setUp(self):
        patched = foundation.lineages()
        patched.start()
        self.addCleanup(patched.stop)

    def load(self, name, *, moves=('move1',), items=('leftovers',), species='species3', labels=None, **options):
        """``set_source.load`` with only the table build replaced: it returns the record's own identities."""
        from pokezero.category_vocab import build_category_vocabulary
        record = set_source.lineage(name)
        own = labels or LabelVocabulary('a' * 64, (*moves, 'struggle'), ((species, 2),))
        variants = [NS(species=species, moves=moves, ability='ability5', item=item) for item in (*items, None)]
        parts = dict(world=NS(source=NS(universes={species: NS(variants=variants)})), generator_weights=object(),
                     category_vocabulary=build_category_vocabulary([f'species:{species}'], oov_buckets=16),
                     label_vocabulary=own, k1_tables=None, coverage=None)
        identities = {key: getattr(record, key) for key in record._fields if key not in ('lineage', 'k1_tables_sha256')}
        with patch.object(set_source, 'measure', return_value=(identities, parts)):
            return parts, set_source.load(name, set_source_root='/unused', mechanics_root='/unused',
                                          dex=NS(species_info=lambda name: None), **options)

    def test_two_pins_load_onto_the_same_rows_and_axes(self):
        _, one = self.load(foundation.HISTORICAL, moves=('move1',), items=('leftovers',), shared_vocabulary=self.vocabulary)
        _, two = self.load(foundation.TARGET, moves=('move2', 'move1'), species='species7',
                           items=tuple(sorted(foundation.SharedVocabularyTests.noeffect))[:3],
                           shared_vocabulary=self.vocabulary)
        self.assertIs(one.category_vocabulary, two.category_vocabulary)
        self.assertEqual(one.label_vocabulary, two.label_vocabulary)
        self.assertEqual(one.source_label_vocabulary.species, ('species3',))
        self.assertEqual(two.source_label_vocabulary.moves, ('move2', 'move1', 'struggle'))
        self.assertNotEqual(one.lineage, two.lineage)

    def test_the_default_load_is_the_single_source_one(self):
        parts, tables = self.load(foundation.HISTORICAL, moves=('anymove',))   # no shared admission on this path
        self.assertIs(tables.category_vocabulary, parts['category_vocabulary'])
        self.assertIs(tables.label_vocabulary, parts['label_vocabulary'])
        self.assertIsNone(tables.source_label_vocabulary)

    def test_names_outside_the_shared_vocabulary_are_refused(self):
        for changes, message in ((dict(items=('berryjuice',)), 'Berry Juice'), (dict(items=('pinkbow',)), 'past-generation'),
                                 (dict(moves=('unlisted',)), 'no shared-vocabulary row'),
                                 (dict(species='unlisted'), 'no shared-vocabulary row'),
                                 (dict(labels=LabelVocabulary('a' * 64, ('move1',), (('species391', 1),))),
                                  'outside the shared species axis')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self.load(foundation.HISTORICAL, shared_vocabulary=self.vocabulary, **changes)
        for wrong in (self.vocabulary.category, replace(self.vocabulary, binding='0' * 64),
                      replace(self.vocabulary, labels=None)):
            with self.assertRaises(ValueError):
                self.load(foundation.HISTORICAL, shared_vocabulary=wrong)

    def test_label_axes_do_not_depend_on_a_format(self):
        labels = self.vocabulary.labels
        self.assertEqual(len(labels.species), 389)
        self.assertEqual({count for _, count in labels.species_variants}, {MAX_VARIANTS})
        self.assertEqual((labels.moves, labels.species), (tuple(sorted(labels.moves)), tuple(sorted(labels.species))))
        self.assertIn('struggle', labels.moves)
        self.assertEqual([m for m in labels.moves if m.startswith('hiddenpower')], ['hiddenpower'])
        other = foundation.SharedVocabularyTests.build(format_ids=('gen3-january',))
        self.assertEqual(other.labels, labels)
        self.assertNotEqual(other.binding, self.vocabulary.binding)

    def test_the_runtime_document_round_trips_and_refuses_edits(self):
        document = self.vocabulary.document()
        restored = shared.from_document(document)
        self.assertEqual((restored.binding, restored.labels, restored.format_ids),
                         (self.vocabulary.binding, self.vocabulary.labels, self.vocabulary.format_ids))
        self.assertEqual(restored.format_row(OLDER), self.vocabulary.format_row(OLDER))
        for changes in (dict(tokens=document['tokens'][1:]), dict(label_species=document['label_species'][1:]),
                        dict(format_ids=[*document['format_ids'], 'gen3-january']), dict(schema='other'), dict(extra=1),
                        dict(category_vocabulary_binding='0' * 64)):
            with self.subTest(changes=sorted(changes)), self.assertRaises(ValueError):
                shared.from_document({**document, **changes})


class ConditioningDeclarationTests(unittest.TestCase):
    def setUp(self):
        patched = foundation.lineages()
        patched.start()
        self.addCleanup(patched.stop)

    def test_dropout_rates_and_the_format_draw_are_independent(self):
        plain = foundation.mixture_for()
        mixed = foundation.mixture_for(condition=True, unknown_per_10000=1500, live_per_10000=1000)
        draws = [mixed.assign(stream) for stream in range(20_000)]
        self.assertEqual([draw.index for draw in draws], [plain.assign(stream).index for stream in range(20_000)])
        for name, rate in ((mixtures.UNKNOWN_FORMAT, .15), (mixtures.LIVE_FORMAT, .10)):
            self.assertAlmostEqual(sum(d.conditioning_id == name for d in draws) / len(draws), rate, delta=.01)
        self.assertTrue(all(d.conditioning_id in (d.format_id, *mixtures.RESERVED_FORMATS) for d in draws))
        only_unknown = replace(mixed, live_per_10000=0)
        for stream, draw in enumerate(draws[:2000]):   # a live rate never moves a hidden game
            self.assertEqual(only_unknown.assign(stream).conditioning_id == mixtures.UNKNOWN_FORMAT,
                             draw.conditioning_id == mixtures.UNKNOWN_FORMAT)

    def test_new_fields_are_written_only_when_set(self):
        plain = foundation.mixture_for(unknown_per_10000=5)
        self.assertFalse({'condition', 'live_per_10000'} & set(plain.document()))
        for mixture in (plain, foundation.mixture_for(condition=True),
                        foundation.mixture_for(condition=True, live_per_10000=9)):
            self.assertEqual(mixtures.from_document(mixture.document()), mixture)
        for changes in (dict(live_per_10000=9), dict(condition=1), dict(condition=True, live_per_10000=-1),
                        dict(condition=True, live_per_10000=10_000), dict(condition=True, live_per_10000=True),
                        dict(condition=True, unknown_per_10000=5000, live_per_10000=5000)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                foundation.mixture_for(**changes)

    def test_one_format_is_only_a_conditioned_target(self):
        alone = (mixtures.MixtureFormat('gen3-january', foundation.TARGET, 1),)
        target = foundation.mixture_for(formats=alone, condition=True, live_per_10000=8000, unknown_per_10000=2000)
        self.assertEqual({target.assign(stream).conditioning_id for stream in range(500)}, set(mixtures.RESERVED_FORMATS))
        self.assertEqual(set(target.conditioning_ids), set(mixtures.RESERVED_FORMATS))   # needs no row of its own
        self.assertEqual(mixtures.from_document(target.document()), target)
        for changes in (dict(), dict(condition=True), dict(condition=True, live_per_10000=8000),
                        dict(condition=True, live_per_10000=8000, unknown_per_10000=2001)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                foundation.mixture_for(formats=alone, **changes)

    def test_the_runtime_names_every_format_in_order(self):
        mixture = foundation.mixture_for()
        formats = [dict(format_id=item.format_id, set_source=item.set_source, root=f'/sets/{item.format_id}',
                        constructor_pool=dict(path='/pool', sha256='e' * 64), gender_policy=None)
                   for item in mixture.formats]
        runtime = dict({key: None for key in mixture_runtime.SHARED_KEYS}, formats=formats)
        runtime[mixtures.SHA_KEY] = mixture.sha256
        mixture_runtime.check_document(runtime, mixture)
        member = mixture_runtime.member_runtime(runtime, 1)
        self.assertEqual(member['set_source'], dict(name=foundation.TARGET, root=f'/sets/{NEWER}'))
        self.assertFalse({'formats', mixtures.SHA_KEY} & set(member))
        for bad in (dict(runtime, formats=formats[::-1]), dict(runtime, formats=formats[:1]), dict(runtime, set_source={}),
                    dict(runtime, **{mixtures.SHA_KEY: '0' * 64}),
                    {key: value for key, value in runtime.items() if key != 'versions'}):
            with self.assertRaises(ValueError):
                mixture_runtime.check_document(bad, mixture)

    def test_the_pool_binding_covers_every_pool_and_its_order(self):
        rows = [(OLDER, 'a' * 64), (NEWER, 'b' * 64)]
        digest = mixture_runtime.pool_binding(rows)
        self.assertEqual(digest, mixture_runtime.pool_binding(iter(rows)))
        for other in (rows[::-1], rows[:1], [(OLDER, 'b' * 64), (NEWER, 'a' * 64)]):
            self.assertNotEqual(mixture_runtime.pool_binding(other), digest)
        with self.assertRaises(ValueError):
            mixture_runtime.pool_binding([(OLDER, 'short')])


@unittest.skipUnless(os.environ.get('POKEZERO_CENSUS_DECLARATION'), 'requires the nine-format runtime fixture')
class PreparedTableCensusTests(unittest.TestCase):
    def test_all_nine_admitted_table_trees(self):
        from gpu_engine import mixture_collection as mc
        from pokezero import v5_worker
        from pokezero.live_protocol_actor import ActorContract
        inputs = v5_worker.load_inputs(
            declaration=os.environ['POKEZERO_CENSUS_DECLARATION'],
            expected_declaration_sha256=os.environ['POKEZERO_CENSUS_DECLARATION_SHA256'],
            runtime=os.environ['POKEZERO_CENSUS_RUNTIME'],
            expected_runtime_sha256=os.environ['POKEZERO_CENSUS_RUNTIME_SHA256'],
            arm=os.environ['POKEZERO_CENSUS_ARM'], enable_v5=True)
        plan = inputs.plan
        formats = plan.set_source_mixture.formats
        self.assertEqual({item.set_source for item in formats}, {'sets-' + pin for pin in (
            '1d8968ac', 'a83c88b8', '2079c747', '636de89d', 'db93869d',
            '0490edb4', 'c211813a', '51d66c40', '24c80eef')})
        contract = ActorContract.for_set_source(formats[0].set_source, plan.mechanics_revision)
        checkout = v5_worker.verify_mechanics_checkout(inputs.runtime, contract, context='mixture table census')
        collector = mc.MixtureCollector(plan, *mixture_runtime.prepare_formats(inputs, checkout=checkout), lanes=2048)
        self.addCleanup(collector.close)
        reference = collector._tables[formats[0].format_id]
        for name, tables in collector._tables.items():
            census = collector.table_census[name]
            print(name, len(census), 'leaves', sum(x['bytes'] for x in census.values()), 'bytes',
                  {k: (x['original_shape'], x['shape']) for k, x in census.items() if x['original_shape'] != x['shape']})
            self.assertEqual(jax.tree.structure(reference), jax.tree.structure(tables))
            for path, value in census.items():
                with self.subTest(format=name, path=path):
                    expected = collector.table_census[formats[0].format_id][path]
                    self.assertEqual((value['shape'], value['dtype']), (expected['shape'], expected['dtype']))


@unittest.skipIf(torch is None, 'jax and torch required')
class CollectorTests(unittest.TestCase):
    """Two formats over one nine-game round. A format's stand-in tables stamp its tag into every row it encodes, so a row
    shows which format's tables produced it; the stand-in actor adds the format row it was shown to its value."""

    @classmethod
    def setUpClass(cls):
        from tests import test_gpu_engine_v2_collector as fixture
        from gpu_engine import mechanics_guard, transition, engine_device_observation as encoder
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from test_engine_mechanics_guard import _real_december_sources
        cls.fixture, cls.revision = fixture, ENGINE_MECHANICS_REVISION

        @jax.tree_util.register_dataclass
        @dataclass(frozen=True, eq=False)
        class Tagged(fixture.StandInObservationTables):
            tag: float = 0.

        _, compiled = _real_december_sources()

        def admitted(tag):
            engine, observation = fixture.StandInEngineTables(j.array(2, j.int32)), Tagged(tag=tag)
            metadata = {'source_commit_label': cls.revision, 'mechanics_revision': cls.revision}
            catalog = NS(source=compiled, masks=NS(switch_legality='request'))
            with patch.object(transition, 'tables_from_metadata', return_value=engine), \
                    patch.object(encoder, 'compile_tables', return_value=observation):
                return mechanics_guard.compile_admitted_tables(metadata, catalog, context='mixture fixture')

        cls.tables = {name: admitted(tag) for name, tag in dict(TAGS, plain=0.).items()}
        cls.blocks, cls.labels, config, cls.bindings = fixture.declaration()
        cls.config = replace(config, category_vocab_size=CATEGORY_SIZE)
        cls.streams = np.concatenate([np.asarray(carry.streams) for carry, _, _ in cls.blocks])

    def setUp(self):
        torch.set_num_threads(1)
        from contextlib import ExitStack
        from gpu_engine import encoder_numeric, engine_device_observation as encoder, v5_model
        lineages = foundation.lineages(self.config)
        lineages.start()
        self.addCleanup(lineages.stop)
        fixture = self.fixture

        def encode(state, view, tables, **options):
            result = fixture.encode(state, view, tables, **options)
            hp, maximum = state.hp[:, 0, 0], state.max_hp[:, 0, 0]
            numeric = result.numeric_features.at[:, 1, 0].set(tables.tag)
            numeric = numeric.at[:, 1, 1].set(encoder_numeric.ratio(hp, maximum))
            numeric = numeric.at[:, 1, 2:4].set(encoder_numeric.ratio(hp, maximum, pair=True))
            return result._replace(numeric_features=numeric)

        def forward(params, inputs, config, **options):
            result = fixture.forward(params, inputs, config, **options)
            row = inputs['categorical_ids'][:, 0, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN]
            return result._replace(value=result.value + row / 1000.)

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(fixture.seams())
        stack.enter_context(patch.object(encoder, 'encode', encode))
        stack.enter_context(patch.object(v5_model, 'forward', forward))

    def mixture(self, **changes):
        """A mixture that gives both formats games of this round, and hides ids when it declares a rate."""
        for seed in range(2000):
            mixture = foundation.mixture_for(self.config, **dict(dict(sampling_seed=seed), **changes))
            draws = [mixture.assign(int(stream)) for stream in self.streams]
            if ({d.index for d in draws} == set(range(len(mixture.formats)))
                    and {d.conditioning_id for d in draws} >= set(mixture.conditioning_ids)
                    and all(sum(d.index == i for d in draws) >= 2 for i in range(len(mixture.formats)))):
                return mixture
        raise AssertionError('no sampling seed covers the fixture round')

    def plan(self, mixture, **identity):
        from pokezero.v5_loss import V5LossConfig
        return NS(model=self.config, loss=V5LossConfig(), discount=1., max_requests=self.fixture.MAX_REQUESTS,
                  set_source_mixture=mixture, mechanics_revision=self.revision, self_moves=True,
                  **foundation.training_fields(**identity))

    def collector(self, mixture, tables=None, **options):
        from gpu_engine import mixture_collection
        tables = tables or {item.format_id: item.format_id for item in mixture.formats}
        devices = {item.format_id: NS(format_id=item.format_id, set_source=item.set_source,
                                      source_hash=set_source.lineage(item.set_source).source_hash,
                                      prepared=NS(engine_tables=self.tables[tables[item.format_id]][0],
                                                  observation_tables=self.tables[tables[item.format_id]][1]))
                   for item in mixture.formats}
        backend = lambda device, shared: NS(labels=self.labels, check_plan=lambda plan: None, close=lambda: None)
        with patch.object(mixture_collection, 'FormatBackend', backend):
            return mixture_collection.MixtureCollector(
                self.plan(mixture), NS(format_row=ROWS.__getitem__), mixtures.FormatRouter(mixture, devices), lanes=4,
                collector_options=dict(chunk_steps=self.fixture.CHUNK, rows_per_game=8, min_lanes=2), **options)

    def collect(self, collector):
        from gpu_engine import v2_collector as v2
        return collector.collect(lambda prepared, backend: (v2.roster_from_blocks(self.blocks), dict(SELFPLAY=9), 0),
                                 lambda roster: self.fixture.params_for(roster.actor_archives), streams=self.streams)

    def assert_routed(self, collected, mixture):
        """Every row carries its own game's format tables and conditioning row, and the actor saw that row."""
        rows = collected.store.to_numpy()
        for index, stream in enumerate(rows['streams']):
            draw = mixture.assign(int(stream))
            self.assertEqual(rows['numeric_features'][index, 0, 1, 0], TAGS[draw.format_id])
            shown = ROWS[draw.conditioning_id] if mixture.condition else 0
            self.assertEqual(rows['categorical_ids'][index, 0, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN], shown)
            turn, hp = rows['numeric_features'][index, 0, 0, :2]
            self.assertAlmostEqual(float(rows['value_estimates'][index]), float(np.clip((hp - turn) / 20, -.9, .9)) + shown / 1000,
                                   places=5)
        return rows

    def test_each_game_is_played_once_on_its_own_format(self):
        from gpu_engine import v2_fused
        mixture = self.mixture(condition=True, unknown_per_10000=2500, live_per_10000=2500)
        events, guards = [], []
        collector = self.collector(mixture, progress=lambda event, **data: events.append((event, data)),
                                   compile_guard=guards.append)
        collected = self.collect(collector)
        rows = self.assert_routed(collected, mixture)
        np.testing.assert_array_equal(collected.records['streams'], self.streams)
        self.assertTrue((collected.records['status'] >= 0).all())
        self.assertEqual(sum(row['games'] for row in collected.formats.values()), len(self.streams))
        self.assertEqual(sum(row['rows'] for row in collected.formats.values()), len(collected.store))
        self.assertEqual(sum(collected.store.stats['dispositions'].values()), len(self.streams))
        self.assertEqual((collected.stats['not_ended'], collected.stats['rows']), (0, len(collected.store)))
        summary = v2_fused.collector_levels(collected.stats)
        self.assertEqual([row['lanes'] for row in summary['levels']], [4, 2])
        self.assertEqual(sum(row['ticks'] for row in summary['levels']), collected.stats['ticks'])
        self.assertEqual(sum(row['compactions'] for row in summary['levels']), len(collected.stats['compactions']))
        self.assertAlmostEqual(sum(row['tail_seconds'] for row in summary['levels']), summary['tail_seconds'])
        np.testing.assert_array_equal(self.streams[rows['games']], rows['streams'])   # one round-wide game index
        first, second = [item.format_id for item in mixture.formats]
        self.assertEqual(list(collected.compile_timings), [first])
        kernels = collector.collectors[first][1]._exe
        for key, executable in kernels.items():
            self.assertIs(executable, collector.collectors[second][1]._exe[key])
            if key[0] == 'kernel':
                hlo = executable.as_text()
                self.assertIn('f32[715,715,2]', hlo)
                self.assertFalse(any('constant(' in line and 'f32[715,715' in line for line in hlo.splitlines()))
        levels = len(collector.collectors[first][1].levels)
        reuse = [data for event, data in events if event == 'MIXTURE_EXECUTABLE_REUSE']
        self.assertEqual([(x['format'], x['compile_cache_hit'], x['chunk_compilations']) for x in reuse],
                         [(first, False, levels), (second, True, 0)])
        again = self.collect(collector)   # the same kernels, the same rows
        self.assertIsNone(again.compile_timings)
        self.assertEqual(len(guards), 1)
        self.assertEqual(collector.executables.chunk_compilations, levels)
        np.testing.assert_array_equal(again.store.keys(), collected.store.keys())

        # Independent five-argument collectors, preserving each format's exact
        # roster and GAE batch geometry. Compare every field including signed zeros.
        from gpu_engine import mixture_collection as mc, v2_collector as v2
        stores, records = [], []
        for name in (first, second):
            roster = collector.collectors[name][1].roster
            single = v2.RefillCollector(*self.tables[name], self.config, self.labels, roster, lanes=4,
                max_requests=self.fixture.MAX_REQUESTS, layout_counts=[1] * len(roster.groups), **collector.options)
            # Exercise the original literal fallback for the reference run.
            from contextlib import nullcontext
            from gpu_engine import encoder_numeric
            with patch.object(encoder_numeric, 'bind_tables', lambda _: nullcontext()):
                result = single.run(self.fixture.params_for(roster.actor_archives))
            stores.append(v2.finalize(result, loss_config=collector.plan.loss, discount=collector.plan.discount))
            records.append(v2.game_records(result))
        expected = mc.merge_stores(stores)
        self.assertEqual(expected.stats['dispositions'], collected.store.stats['dispositions'])
        for actual, reference in ((rows, expected.to_numpy()), (collected.records, mc.merge_records(records, self.streams))):
            self.assertEqual(set(actual), set(reference))
            for key, value in actual.items():
                with self.subTest(field=key):
                    self.assertEqual((value.shape, value.dtype), (reference[key].shape, reference[key].dtype))
                    self.assertTrue(value.tobytes() == reference[key].tobytes())

    def test_reuse_cannot_substitute_another_admitted_format(self):
        from gpu_engine import mechanics_guard, mixture_collection as mc, v2_collector as v2
        mixture = self.mixture()
        collector = self.collector(mixture)
        older, newer = (collector.router.for_format(name) for name in (OLDER, NEWER))
        with self.assertRaisesRegex(ValueError, 'built on source'):
            mixtures.FormatRouter(mixture, {OLDER: newer, NEWER: older})
        with patch.object(newer, 'format_id', OLDER), patch.object(mc, 'FormatBackend', return_value=NS(
                labels=self.labels, check_plan=lambda plan: None)):
            with self.assertRaisesRegex(ValueError, 'wrong format'):
                mc.MixtureCollector(self.plan(mixture), collector.shared, collector.router, lanes=4)
        roster = v2.roster_from_blocks(self.blocks)
        params = self.fixture.params_for(roster.actor_archives)
        counts = [1] * len(roster.groups)
        collector._collector(OLDER, roster, counts, params)
        with patch.object(newer.prepared, 'observation_tables', older.prepared.observation_tables):
            with self.assertRaisesRegex(ValueError, 'admitted tables changed'):
                collector._collector(NEWER, roster, counts, params)
        engine, obs = self.tables[NEWER]
        with self.assertRaises(mechanics_guard.EngineMechanicsMismatch):
            v2.RefillCollector(engine, replace(obs, tag=123.), self.config, self.labels, roster, lanes=4)

    def test_format_backend_rejects_another_pool_and_swapped_prepared_tables(self):
        from gpu_engine import mechanics_guard, mixture_collection as mc, source_provenance as sp
        from test_engine_mechanics_guard import _make_admitted_dec_prepared
        prepared, pool, _, _, metadata = _make_admitted_dec_prepared()
        receipt = dict(pool_sha256='f' * 64, metadata_sha256=sp._sha(metadata), arrays={})
        other = sp.ConstructorPool({}, sp._json(metadata), sp._json(receipt), sp._sha(receipt))
        device = NS(prepared=prepared, pool=other, gender_policy=None, segments=None,
                    format_id=NEWER, set_source=foundation.TARGET)
        with self.assertRaisesRegex(ValueError, 'constructor pool receipt differs'):
            mc.FormatBackend(device, None)
        device.pool = pool
        with self.assertRaisesRegex(ValueError, 'declared set source'):
            mc.FormatBackend(device, None).check_plan(self.plan(self.mixture()))
        swapped = _make_admitted_dec_prepared(tag=200)[0]
        object.__setattr__(prepared, 'observation_tables', swapped.observation_tables)
        with self.assertRaisesRegex(mechanics_guard.EngineMechanicsMismatch, 'substituted or mutated'):
            mc.FormatBackend(device, None)

    def test_without_conditioning_the_merged_rows_are_the_single_source_rows(self):
        from gpu_engine import v2_collector as v2
        from pokezero.v5_loss import V5LossConfig
        mixture = self.mixture()
        merged = self.collect(self.collector(mixture, dict.fromkeys(TAGS, 'plain')))
        roster = v2.roster_from_blocks(self.blocks)
        self.assertIsNone(roster.active)
        self.assertIsNone(roster.device.format_rows)
        single = v2.RefillCollector(*self.tables['plain'], self.config, self.labels, roster, lanes=4,
                                    max_requests=self.fixture.MAX_REQUESTS, chunk_steps=self.fixture.CHUNK, rows_per_game=8)
        result = single.run(self.fixture.params_for(roster.actor_archives))
        store = v2.finalize(result, loss_config=V5LossConfig())
        order = [np.lexsort(value.keys().T[::-1]) for value in (merged.store, store)]
        ours, theirs = merged.store.to_numpy(), store.to_numpy()
        self.assertEqual(set(ours), set(theirs))
        for name in ours:
            with self.subTest(field=name):
                left, right = ours[name][order[0]], theirs[name][order[1]]
                if name in ('ppo_advantages', 'ppo_value_targets'):   # GAE batches of another size may round differently
                    np.testing.assert_allclose(left, right, rtol=0, atol=1e-6)
                else:
                    np.testing.assert_array_equal(left, right)
        self.assertEqual(merged.store.stats['dispositions'], store.stats['dispositions'])
        for name, value in v2.game_records(result).items():
            np.testing.assert_array_equal(merged.records[name], value)

    def test_block_rotation_constructs_only_the_active_format_and_reuses_kernels(self):
        from gpu_engine import mixture_collection as mc, v2_collector as v2
        base = self.mixture()
        mixture = replace(base, formats=tuple(replace(f, weight=1) for f in base.formats), block_games=5000)
        guards, built = [], []
        collector = self.collector(mixture, compile_guard=guards.append)

        def build(prepared, backend):
            built.append(backend)
            return (v2.roster_from_blocks(blocks),)

        with patch.object(mc, '_host_rows', side_effect=AssertionError('unexpected staging')):
            for block, name in enumerate((NEWER, OLDER, NEWER), 1):
                blocks = []
                for carry, bank, seed in self.blocks:
                    ids = tuple(s + block * 5000 for s in bank.streams)
                    blocks.append((carry._replace(streams=carry.streams + block * 5000), replace(bank, streams=ids), seed))
                streams = self.streams + block * 5000
                collected = collector.collect(build, lambda r: self.fixture.params_for(r.actor_archives), streams=streams)
                self.assertEqual(collected.assignments, mc.round_formats(mixture, streams))
                self.assertEqual(collected.formats[name]['games'], len(streams))
                self.assertTrue(all(isinstance(v, jax.Array) for v in collected.store.arrays.values()))
                self.assertEqual(len(built), block)
                self.assertIs(built[-1], collector.backends[name])
                self.assertEqual(collected.compile_timings is None, block > 1)
            with self.assertRaisesRegex(ValueError, 'planned streams'):
                collector.collect(build, lambda r: None, streams=streams + 1)
        self.assertEqual(len(guards), 1)

    def test_single_active_format_keeps_device_store_and_clears_segments(self):
        from gpu_engine import mixture_collection as mc, v2_collector as v2
        mixture = self.mixture()
        draw = next(a for a in mc.round_formats(mixture, self.streams) if a.index == 1)
        finalize = v2.finalize
        captured = []

        def capture(result, **options):
            store = finalize(result, **options)
            self.assertTrue(result.segments)
            captured.append((result.segments, store))
            return store

        with patch.object(mc, 'round_formats', return_value=[draw] * len(self.streams)), \
                patch.object(mc, '_host_rows', side_effect=AssertionError('unexpected staging')), \
                patch.object(v2, 'finalize', capture):
            collected = self.collect(self.collector(mixture))
        (segments, store), = captured
        self.assertEqual(segments, [])
        self.assertIs(collected.store, store)
        self.assertTrue(all(isinstance(value, jax.Array) for value in store.arrays.values()))
        self.assertEqual(len(store.keys()), store.n)

    def test_collect_releases_capacity_before_next_run_and_merges_exact_rows(self):
        from gpu_engine import mixture_collection as mc, v2_collector as v2
        run, finalize, merge = v2.RefillCollector.run, v2.finalize, mc.merge_stores

        def checked_run(collector, params):
            self.assertTrue(all(ref() is None for ref in buffers))
            return run(collector, params)

        def capture(result, **options):
            store = finalize(result, **options)
            self.assertGreater(len(store.arrays['categorical_ids']), store.n)
            buffers.extend(weakref.ref(rows.categorical_ids) for rows, _ in result.segments)
            buffers.extend(weakref.ref(value) for value in store.arrays.values())
            expected.append({name: np.asarray(value)[:store.n].copy() for name, value in store.arrays.items()})
            return store

        def checked_merge(parts):
            self.assertGreaterEqual(len(parts), 2)
            self.assertTrue(all(ref() is None for ref in buffers))
            for part in parts:
                for value in part.arrays.values():
                    self.assertIsInstance(value, np.ndarray)
                    self.assertEqual(len(value), part.n)
                    self.assertTrue(value.flags.owndata)
            return merge(parts)

        buffers, expected = [], []
        mixture = self.mixture()
        with patch.object(v2.RefillCollector, 'run', checked_run), \
                patch.object(v2, 'finalize', capture), patch.object(mc, 'merge_stores', checked_merge):
            store = self.collect(self.collector(mixture)).store
            self.assertEqual(len(expected), len(mixture.formats))
            self.assertEqual(set(store.arrays), set(expected[0]))
            for name, value in store.arrays.items():
                reference = np.concatenate([part[name] for part in expected])
                self.assertIsInstance(value, jax.Array)
                self.assertEqual((value.shape, value.dtype), (reference.shape, reference.dtype))
                self.assertEqual(np.asarray(value).tobytes(), reference.tobytes(), name)
        # Single-format host-staged store still returns JAX-device arrays from merge_stores.
        staged = v2.RowStore(expected[0], len(expected[0]['games']), dict(store.binding), dict(store.stats))
        one = mc.merge_stores([staged])
        for name, value in one.arrays.items():
            self.assertIsInstance(value, jax.Array)
            self.assertEqual(np.asarray(value).tobytes(), expected[0][name].tobytes(), name)

    def test_merge_refuses_repeats_and_other_namespaces(self):
        from gpu_engine import mixture_collection, v2_collector as v2
        store = self.collect(self.collector(self.mixture())).store
        with self.assertRaisesRegex(ValueError, 'collected by two formats'):
            mixture_collection.merge_stores([store, store])
        other = v2.RowStore(store.arrays, store.n, dict(store.binding, category_vocabulary_sha256='9' * 64), store.stats)
        with self.assertRaisesRegex(ValueError, 'one shared vocabulary'):
            mixture_collection.merge_stores([store, other])
        host = {name: np.asarray(value).copy() for name, value in store.arrays.items()}
        host['frames'] += host['frames'].max() + 1   # same games, distinct decisions
        with self.assertRaisesRegex(ValueError, 'collected by two formats'):
            mixture_collection.merge_stores([store, replace(store, arrays=host)])
        for frames in (host['frames'].astype(np.float32), host['frames'][:, None]):
            with self.assertRaisesRegex(ValueError, 'frames differs in type or row shape'):
                mixture_collection.merge_stores([store, replace(store, arrays=dict(host, frames=frames))])
        host.pop('frames')
        with self.assertRaisesRegex(ValueError, 'one shared vocabulary'):
            mixture_collection.merge_stores([store, replace(store, arrays=host)])
        with self.assertRaises(ValueError):
            mixture_collection.merge_stores([])
        records = dict(streams=np.array([1, 2]), status=np.array([0, 0]))
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            mixture_collection.merge_records([records], np.array([1, 2, 3]))

    def test_selection_and_the_format_column_fail_closed(self):
        from gpu_engine import v2_collector as v2
        roster = v2.roster_from_blocks(self.blocks)
        active = np.arange(roster.games) % 2 == 0
        rows = np.full(roster.games, 20)
        selected = v2.select_games(roster, active, format_rows=rows)
        self.assertEqual((selected.games, int(selected.counts.sum())), (roster.games, int(active.sum())))
        for bad in (lambda: v2.select_games(selected, active), lambda: v2.select_games(roster, ~(active | True)),
                    lambda: v2.select_games(roster, active[1:]), lambda: v2.select_games(roster, active.astype(int)),
                    lambda: v2.select_games(roster, active, format_rows=rows * 0),
                    lambda: v2.select_games(roster, active, format_rows=rows[1:])):
            with self.assertRaises(ValueError):
                bad()
        from gpu_engine import engine_device_observation as encoder
        ids = j.zeros((2, 29, 41), j.int32).at[1, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN].set(7)
        blank = encoder.Observation(*(None,) * len(encoder.Observation._fields))
        result = v2.condition_observation(blank._replace(categorical_ids=ids, error=j.zeros(2, j.int32)), j.array([20, 21]))
        self.assertEqual(result.categorical_ids[:, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN].tolist(), [20, 7])
        self.assertEqual(result.error.tolist(), [0, v2.FORMAT_ERROR])   # an occupied column refuses its row

    def test_constructor_truth_moves_to_the_shared_species_axis(self):
        from gpu_engine import mixture_collection, v5_device_rollout as rollout
        truth = rollout.ConstructorTruth(None, j.array([[0, 1, -1]], j.int32), None)
        carry = rollout.Carry(*(None,) * len(rollout.Carry._fields))._replace(truth=truth)
        backend = mixture_collection.FormatBackend.__new__(mixture_collection.FormatBackend)
        backend.species_rows = j.array([40, 12, -1], j.int32)
        with patch.object(mixture_collection.RuntimeBackend, '_construct', lambda self, batch: carry):
            self.assertEqual(backend._construct(None).truth.species.tolist(), [[40, 12, -1]])

    def test_collect_train_specialize_and_collect_the_live_meta(self):
        from gpu_engine import mixture_actor, v5_model
        from pokezero import v2_trainer as v2t, v5_training as v5
        from pokezero.v2_campaign_schedule import stable_trunk
        from pokezero.v2_lr_start import LRStart
        from test_v2_lr_start import fixture as learner
        _, loss, train, base, _ = learner()
        config = replace(base, lr_start=LRStart('sqrt', 3), campaign=stable_trunk())
        declared = (None, self.revision, None, None)

        def learn(runtime, collected, name, window):
            store = v2t.row_store(collected.store.to_torch(device='cpu'), self.config, loss, store_id=name)
            before = {key: value.clone() for key, value in runtime.model.state_dict().items()}
            report = v2t.Trainer(runtime).train(store, window=v5.DeclaredGameWindow(*window))
            self.assertTrue(report['updates'])
            self.assertTrue(any(not torch.equal(value, before[key]) for key, value in runtime.model.state_dict().items()))

        trunk_mixture = self.mixture(condition=True, unknown_per_10000=2500, live_per_10000=2500)
        trunk = v2t.create(self.config, loss, train, config, enable_v5=True, device='cpu', self_moves=True,
                           set_source_mixture=trunk_mixture, mechanics_revision=self.revision)
        collected = self.collect(self.collector(trunk_mixture))
        self.assert_routed(collected, trunk_mixture)
        learn(trunk, collected, 'trunk', (0, 9, 18))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = v2t.save_checkpoint(root / 'trunk.pt', trunk, run_declaration=declared)

            # The run's own next collector reads the archive; every other reader refuses it.
            plan = self.plan(trunk_mixture)
            exported = mixture_actor.export(root / 'trunk.pt', root / 'trunk.npz', plan=plan,
                                            expected_checkpoint_sha256=receipt['sha256'])
            expected = dict(expected_archive_sha256=exported['weights_archive_sha256'],
                            expected_checkpoint_sha256=receipt['sha256'])
            params, model, metadata = mixture_actor.load(root / 'trunk.npz', plan=plan, **expected)
            self.assertEqual((model, mixtures.read_declaration(metadata)), (self.config, trunk_mixture))
            for name, value in params.items():
                np.testing.assert_array_equal(np.asarray(value), trunk.model.state_dict()[name].numpy())
            with self.assertRaisesRegex(ValueError, 'set-source mixture'):
                mixture_actor.load(root / 'trunk.npz', plan=self.plan(foundation.mixture_for(self.config)), **expected)
            # The same mixture, but another run's id, pools or team rows: not this declaration's weights.
            others = [self.plan(trunk_mixture, **change) for change in (
                dict(pool_sha256='8' * 64), dict(run_id='other'), dict(team_start=2), dict(games=10))]
            for other in others:
                with self.subTest(other=(other.run_id, other.pool_sha256[:1])), \
                        self.assertRaisesRegex(ValueError, 'another id, pool identity or team rows'):
                    mixture_actor.load(root / 'trunk.npz', plan=other, **expected)
            # Not stated is not the same as no ancestor, and an ancestor's archive is read only by a run that names it.
            self.assertIsNone(metadata['trained_from'])
            ancestor = dict(mixture_runtime.training_identity(plan), declaration_identity='9' * 64)
            mixture_actor.load(root / 'trunk.npz', plan=others[0], inherited=[ancestor], **expected)
            with self.assertRaisesRegex(ValueError, 'another id, pool identity or team rows'):
                mixture_actor.load(root / 'trunk.npz', plan=others[0], inherited=[dict(ancestor, run_id='third')], **expected)
            for stated in ([], [ancestor]):
                path = root / f'lineage-{len(stated)}.npz'
                again = mixture_actor.export(root / 'trunk.pt', path, plan=plan, trained_from=stated,
                                             parent_checkpoint_sha256='a'*64 if stated else None,
                                             expected_checkpoint_sha256=receipt['sha256'])
                _, _, read = mixture_actor.load(path, plan=plan, expected_archive_sha256=again['weights_archive_sha256'],
                                                expected_checkpoint_sha256=receipt['sha256'])
                self.assertEqual(read['trained_from'], stated)
                if stated:
                    self.assertEqual(read['parent_checkpoint_sha256'], 'a'*64)
                else:
                    self.assertNotIn('parent_checkpoint_sha256', read)
            with self.assertRaisesRegex(ValueError, 'a training lineage is'):
                mixture_actor.export(root / 'trunk.pt', root / 'refused.npz', plan=plan, trained_from=[dict(run_id='trunk')])
            self.assertFalse((root / 'refused.npz').exists())
            with self.assertRaises(ValueError):
                v5_model.load(root / 'trunk.npz', enable_v5=True, expected_mechanics_revision=self.revision,
                              expected_category_vocabulary_sha256=self.config.category_vocabulary_sha256,
                              expected_label_vocabulary_sha256=self.config.label_vocabulary.sha256, **expected)

            # The new meta: one format on the parent's own vocabularies, always shown as live/latest or unknown.
            live = self.mixture(formats=(mixtures.MixtureFormat(NEWER, foundation.TARGET, 1),), condition=True,
                                live_per_10000=5000, unknown_per_10000=5000)
            child = v2t.load_specialized(
                root / 'trunk.pt', parent_checkpoint_sha256=receipt['sha256'], optimizer='reset', lr_schedule='reset',
                parent_declaration=dict(set_source=None, set_source_mixture=trunk_mixture, mechanics_revision=self.revision,
                                        set_posterior_law=None, v5_calc_sha256=None),
                model_config=self.config, loss_config=loss, train_config=train, v2_config=config, device='cpu',
                self_moves=True, set_source=None, set_source_mixture=live, mechanics_revision=self.revision)
            for name, value in trunk.model.state_dict().items():
                self.assertTrue(torch.equal(value, child.model.state_dict()[name]), name)
            collected = self.collect(self.collector(live))
            rows = self.assert_routed(collected, live)
            shown = set(rows['categorical_ids'][:, 0, shared.FORMAT_TOKEN, shared.FORMAT_COLUMN].tolist())
            self.assertEqual(shown, {ROWS[name] for name in mixtures.RESERVED_FORMATS})
            learn(child, collected, 'live', (0, 9, 18))
            saved = v2t.save_checkpoint(root / 'child.pt', child, run_declaration=declared)
            resumed = v2t.load_checkpoint(root / 'child.pt', enable_v5=True, device='cpu', expected_self_moves=True,
                                          expected_checkpoint_sha256=saved['sha256'], set_source_mixture=live,
                                          mechanics_revision=self.revision)
            self.assertEqual(resumed.set_source_mixture, live)

    def test_restart_cache_modes_are_refused_for_a_mixture_launch(self):
        import json
        import os
        from gpu_engine import restart_compilation_cache as restart, v2_fused
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            declaration = root / 'declaration.json'
            declaration.write_text(json.dumps(mixtures.write_declaration({}, self.mixture())))
            cache_dir = root / 'jax-cache'
            cache_dir.mkdir()
            previous = os.environ.get(restart.CACHE_ENV)
            os.environ[restart.CACHE_ENV] = str(cache_dir)
            try:
                for mode in restart.MODES:
                    args = v2_fused.parse_args(['--declaration', str(declaration), '--declaration-sha256', '0' * 64,
                                                '--runtime', str(root / 'runtime.json'), '--runtime-sha256', '0' * 64,
                                                '--reference-run', str(root / 'reference'),
                                                '--out', str(root / 'out'), '--restart-cache', mode])
                    with self.subTest(site='RestartCache', mode=mode), self.assertRaisesRegex(
                            ValueError, '--restart-cache is refused for a set-source mixture'):
                        restart.RestartCache(args, world_size=1)
                    with self.subTest(site='v2_fused.prepare', mode=mode), self.assertRaisesRegex(
                            ValueError, '--restart-cache is refused for a set-source mixture'):
                        plan = self.plan(self.mixture())
                        stub_inputs = NS(plan=plan, runtime={}, gender_policy=None)
                        with patch('pokezero.v5_worker.load_inputs', return_value=stub_inputs), \
                                patch('pokezero.mechanics_revision.require_launch'), \
                                patch('gpu_engine.mechanics_guard.require_metadata_engine_mechanics'), \
                                patch('gpu_engine.mechanics_guard.require_engine_mechanics_revision'):
                            v2_fused.prepare(args)
            finally:
                if previous is None:
                    os.environ.pop(restart.CACHE_ENV, None)
                else:
                    os.environ[restart.CACHE_ENV] = previous


if __name__ == '__main__':
    unittest.main()
