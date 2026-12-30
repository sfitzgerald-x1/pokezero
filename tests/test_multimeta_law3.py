"""Fast declaration guards and nightly Multi-Meta producer, device and wire tests."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

PINS = '1d8968ac a83c88b8 2079c747 636de89d db93869d 0490edb4 c211813a 51d66c40 24c80eef'.split()
APRIL = os.getenv('POKEZERO_SHOWDOWN_ROOT')
ENGINE = os.getenv('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.getenv('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


def digest(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class CodecTests(unittest.TestCase):
    def setUp(self):
        # Import only stdlib modules, without executing the training package initializer.
        package = ModuleType('codec_fixture')
        package.__path__ = [str(Path(__file__).resolve().parents[1] / 'src/pokezero')]
        self.enterContext(patch.dict(sys.modules, {package.__name__: package}))
        self.codec = c = importlib.import_module(package.__name__ + '.mixture_layers')
        m = c.mixtures
        members = tuple(m.MixtureFormat('f'+str(i), 'sets-'+pin, 1) for i, pin in enumerate(PINS))
        self.mix = m.SetSourceMixture(members, 42, 'a'*64, 1813, 'b'*64, 2500, 2500, True, 5000)
        self.rev = c.mechanics_revision.DECLARABLE[0]
        self.plan = NS(set_source_mixture=self.mix, mechanics_revision=self.rev, self_moves=True, set_posterior_law=3)
        self.off = dict(mechanics_revision=self.rev, self_moves=True)
        m.write_declaration(self.off, self.mix)
        self.on = dict(self.off, **c.fields(self.mix, self.rev, 3))

    def read(self, doc):
        return self.codec.read_layers(doc, self.plan, 'test')

    def test_golden_and_issuance(self):
        c = self.codec
        self.assertEqual(digest(self.off), '7b3934de8f65d80c2f6328d1615a88c871a689234300c0ab6147081ba5015bef')
        self.assertEqual(c.fields(self.mix, self.rev, None), {})
        root = '9aa62c08effad6d1203ba2c337a54c161d46c4ce40a6683810581c4ad79be5da'
        self.assertEqual(c.origin(self.plan), (None, self.rev, 3, None, self.mix.sha256, root))
        admitted = self.read(c.loads(json.dumps(self.on)))
        self.assertEqual(list(admitted), [(f.format_id, f.set_source) for f in self.mix.formats])
        for item in admitted.values():
            self.assertEqual(item.law_sha256, c.law.run_declaration(3, item.set_source)[1])
            with self.assertRaises(FrozenInstanceError):
                item.source_hash = 'wrong'
        with self.assertRaises(TypeError):
            admitted['extra'] = None
        self.plan.set_posterior_law = None
        self.assertEqual(c.origin(self.plan), (None, self.rev, None, None))
        self.assertFalse(self.read(self.off))
        with self.assertRaises(ValueError):
            self.read(self.on)

    def test_partial_null_narrowing_and_non_json(self):
        c = self.codec
        for key in (*c.FIELDS, 'self_moves', 'mechanics_revision', 'set_source_mixture_sha256'):
            for doc in (dict(self.on, **{key: None}), {k: v for k, v in self.on.items() if k != key}):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    self.read(doc)
        for key in c.FORBIDDEN:
            with self.assertRaises(ValueError):
                self.read(dict(self.on, **{key: None}))
        for value in (True, 2, 3., '3', None):
            with self.assertRaises(ValueError):
                self.read(dict(self.on, set_posterior_law=value))
        with self.assertRaises(ValueError):
            c.loads('{"formats":[{"name":"x","name":"y"}]}')
        with self.assertRaises(ValueError):
            self.read(dict(self.on, set_posterior_law_sha256=self.on[c.law.SHA_KEY].upper()))

    def test_rehashed_foreign_and_inactive_members(self):
        for edit in (lambda r: r.reverse(), lambda r: r.pop(), lambda r: r.append(r[0]),
                     lambda r: r[-1].update(extra=True), lambda r: r[0].pop('law_sha256'),
                     *[lambda r, k=k: r[-1].update({k: r[0][k]}) for k in self.on['mixture_law']['formats'][0]]):
            doc = deepcopy(self.on)
            edit(doc['mixture_law']['formats'])
            doc['set_posterior_law_sha256'] = digest(doc['mixture_law'])
            with self.assertRaises(ValueError):
                self.read(doc)
        for update in (dict(version=3.), dict(formats=tuple(self.on['mixture_law']['formats'])),
                       dict(mechanics_revision=None), dict(schema='other'), dict(unexpected=1)):
            body = dict(self.on['mixture_law'], **update)
            with self.assertRaises(ValueError):
                self.read(dict(self.on, mixture_law=body, set_posterior_law_sha256=digest(body)))

    def test_child_root_is_its_own(self):
        c = self.codec
        target = replace(self.mix, formats=self.mix.formats[-1:], live_per_10000=7500)
        replay = replace(self.mix, formats=(replace(self.mix.formats[-1], weight=27,
                         unknown_per_10000=1500, live_per_10000=8500), *self.mix.formats[:2]))
        for mix in (target, replay):
            child = NS(**dict(vars(self.plan), set_source_mixture=mix))
            c.compatible(self.plan, child)
            self.assertNotEqual(c.roots(child)[c.law.SHA_KEY], c.roots(self.plan)[c.law.SHA_KEY])
            with self.assertRaises(ValueError):
                c.read_layers(self.on, child, 'child')
            child.set_posterior_law = None
            with self.assertRaises(ValueError):
                c.compatible(self.plan, child)


class ProducerTests(unittest.TestCase):
    def test_compact_worker_and_v1_bytes(self):
        from tests import test_v5_run_token_backward as plans
        from pokezero import set_source_mixture as m, mixture_layers as c, v5_run
        fixture = plans.PlanTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        model = fixture.compact.model
        mix = m.SetSourceMixture(tuple(m.MixtureFormat('f'+str(i), 'sets-'+p, 1) for i, p in enumerate(PINS)),
                                 17, model.category_vocabulary_sha256, model.category_vocab_size,
                                 model.label_vocabulary.sha256)
        off = replace(fixture.compact, set_source_mixture=mix, mechanics_revision=c.mechanics_revision.DECLARABLE[0],
                      self_moves=True)
        plan = replace(off, set_posterior_law=3)
        doc = fixture.declaration(plan)
        self.assertEqual(fixture.read(doc), plan)
        self.assertEqual(v5_run._json({k: v for k, v in plan.manifest().items() if k not in c.FIELDS}),
                         v5_run._json(off.manifest()))
        for kwargs in (dict(set_posterior_law=True), dict(set_posterior_law=2), dict(self_moves=False),
                       dict(v5_calc_sha256='a'*64), dict(mechanics_revision=None)):
            with self.assertRaises(ValueError):
                replace(plan, **kwargs)
        doc['mixture_law']['formats'].reverse()
        doc['set_posterior_law_sha256'] = digest(doc['mixture_law'])
        with self.assertRaises(ValueError):
            fixture.read(doc)

    def test_checkpoint_archive_restore_and_no_warm_start(self):
        from gpu_engine import mixture_actor as actor, v2_fused as fused
        from pokezero import mixture_layers as c, set_source_mixture as m, v2_trainer as trainer
        from tests.test_multimeta_train_foundation import training_fields
        from tests.test_v2_lr_start import fixture
        model, loss, train, config, _ = fixture()
        mixture = m.SetSourceMixture(tuple(m.MixtureFormat('f'+str(i), 'sets-'+p, 1) for i, p in enumerate(PINS)),
                                     42, model.category_vocabulary_sha256, model.category_vocab_size,
                                     model.label_vocabulary.sha256)
        args = dict(mechanics_revision=c.mechanics_revision.DECLARABLE[0], set_source_mixture=mixture,
                    set_posterior_law=3)
        plan = NS(model=model, loss=loss, train=train, self_moves=True, **args, **training_fields())
        self.assertIsNone(fused.run_provenance(plan, reference_run='none', first=None))
        binding = fused.mixture_scratch_binding(plan, 'e'*64)
        runtime = fused.create_mixture_scratch(plan, config, binding, device='cpu')
        origin = fused._run_declaration(plan)
        self.assertEqual(runtime.declared_origin, origin)
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pt, npz = root / 'train.pt', root / 'actor.npz'
        for wrong in (origin[:4], (*origin[:5], 'a'*64)):
            with self.assertRaises(ValueError):
                trainer.save_checkpoint(pt, runtime, run_declaration=wrong)
        receipt = trainer.save_checkpoint(pt, runtime, run_declaration=origin)
        pins = dict(expected_checkpoint_sha256=receipt['sha256'])
        metadata = actor.export(pt, npz, plan=plan, trained_from=[], **pins)
        self.assertEqual(metadata['schema'], actor.LAW_SCHEMA)
        self.assertEqual(metadata[c.law.SHA_KEY], binding[c.law.SHA_KEY])
        params, _, _ = actor.load(npz, plan=plan, expected_archive_sha256=metadata['weights_archive_sha256'], **pins)
        for name, tensor in params.items():
            self.assertEqual(tensor.tobytes(), runtime.model.state_dict()[name].numpy().tobytes())
        for change in (dict(set_posterior_law=None), dict(law_warm_start=True), dict(calc_warm_start=True),
                       dict(set_source_mixture=replace(mixture, sampling_seed=99)), {}):
            opts = dict(args, **change)
            if change:
                with self.assertRaises(ValueError):
                    trainer.load_checkpoint(pt, enable_v5=True, device='cpu', expected_self_moves=True, **pins, **opts)
            else:
                cold = trainer.load_checkpoint(pt, enable_v5=True, device='cpu', expected_self_moves=True, **pins, **opts)
                self.assertEqual(cold.declared_origin, origin)
        plan.set_posterior_law = None
        with self.assertRaises(ValueError):
            actor.load(npz, plan=plan, expected_archive_sha256=metadata['weights_archive_sha256'], **pins)


class ForkTests(unittest.TestCase):
    version = 3

    @classmethod
    def setUpClass(cls):
        from tests.test_multimeta_frozen_ancestors import FrozenTests
        cls.fixture = FrozenTests
        for name in ('resolve', 'specialize', 'export'):
            setattr(cls, name, vars(FrozenTests)[name])
        FrozenTests.setUpClass.__func__(cls)

    def test_frozen_and_cold_resume(self):
        from pokezero.mixture_layers import roots
        self.assertNotEqual(roots(self.child), roots(self.trunk))
        self.fixture.test_cold_reload_rollback_and_initializer(self)
        self.fixture.test_committed_child_cold_resume(self)


class RecipeAndBlendTests(unittest.TestCase):
    version = 3

    @classmethod
    def setUpClass(cls):
        from tests.test_multimeta_wise_ft_and_promotion import ActorTests
        ActorTests.setUpClass.__func__(cls)

    def test_derived_pins_and_replay(self):
        from tests.test_multimeta_wise_ft_and_promotion import ActorTests
        from tests.test_multimeta_segments_and_eval import SegmentedPlanTests, builder
        self.assertEqual(self.meta['schema'], self.actor.WISE_LAW_SCHEMA)
        self.assertEqual(self.meta['mixture_law'], self.child.manifest()['mixture_law'])
        ActorTests.test_checked_load_and_tampering(self)
        SegmentedPlanTests.test_monthly_packed_child_launch_and_worker_readback(self)
        for version in (2, None, True, 3.0):
            with self.assertRaises(ValueError):
                builder.check_recipe(dict(self.recipe, options=dict(self.recipe['options'], set_posterior_law=version)))
        with self.assertRaises(ValueError):
            builder.check_recipe(dict(self.recipe, schema=builder.SCHEMA))



class DeviceTests(unittest.TestCase):
    def test_dynamic_lanes_and_exact_executable_buckets(self):
        from collections import namedtuple
        import jax
        import jax.numpy as j
        from gpu_engine import mixture_collection as mc
        Tables = namedtuple('Tables', 'observation')
        Observation = namedtuple('Observation', 'features belief')
        Belief = namedtuple('Belief', 'law law_logp')
        cache = mc.ExecutableCache()
        roster = NS(games=2, groups=(1,), actor_archives=('a',), device=j.zeros(2),
                    bindings=NS(category_sha256='a'*64, label_vocabulary=NS(sha256='b'*64)))
        collector = NS(roster=roster, min_lanes=2, levels=[NS(layout=1, refill=False)],
                       model_config=NS(metadata=lambda: {}), bind_calc=lambda _: False, max_requests=4,
                       chunk_steps=2, rows_per_game=4, row_capacity=lambda: 8, donate=False,
                       emit_frames=True, telemetry=False, calc_gate=False, skip_dead_actors=False,
                       skip_diagnostics=False, _numeric=None, _exe={}, _jit={}, compile_seconds={})

        def compile_chunk(params, *, threads):
            def chunk(tables):
                return tables.observation.belief.law_logp.sum()
            collector._exe[0] = jax.jit(chunk).lower(collector._tables).compile()
            return {}
        collector.compile = compile_chunk
        with patch.object(mc.request_view, 'switch_legality_of', return_value='request'):
            for size, version, value, hit in ((2, 3, 5, False), (2, 3, 7, True), (2, 3, 5, True),
                                               (3, 3, 7, False), (2, 0, 5, False)):
                belief = Belief(j.int32(version), j.full((size, 64), value, j.int32))
                collector._tables = Tables(Observation(None, belief))
                self.assertEqual(cache.bind(collector, (), lambda _: None, None) is None, hit)
                self.assertEqual(int(collector._exe[0](collector._tables)), size * 64 * value)
        self.assertEqual(cache.chunk_compilations, 3)

    def test_strike_and_contradictory_reveal_on_both_seats(self):
        from fractions import Fraction
        import jax.numpy as j
        import numpy as np
        from gpu_engine import device_set_posterior as dsp, engine_device_law as fold, engine_device_belief as belief
        from pokezero import set_posterior_law as host
        from tests.test_gpu_engine_device_law_fold import carry, TABLES, words, lanes
        logp = host.logp_row((Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)))
        for seat in (0, 1):
            ix = (0, seat, 0)
            c = carry()
            c = fold.settle(c._replace(species=c.species.at[ix].set(1),
                            belief_mask=c.belief_mask.at[ix].set(words(0, 1, 2))), TABLES)
            side, slot = j.array([seat]), j.array([0])
            support, use = fold.support(c.law, c, TABLES, side, slot)
            self.assertEqual(lanes(support[0]), [0, 1, 2])
            counts = j.zeros((1, 64), j.int32).at[0, :2].set(j.array([4, 16]))
            verdict = dsp.LawVerdict(j.zeros(1, j.int32), counts, use, ~use)
            c = fold.apply(c, side, slot, verdict, support, use, direction=seat)
            expected = (host.LOG_Q[4], host.LOG_Q[16], 0)
            np.testing.assert_array_equal(c.law.loglik[ix][:3], expected)
            support, _ = fold.support(c.law, c, TABLES, side, slot)
            self.assertEqual(lanes(support[0]), [0, 1])
            weights = belief.law_weights(dsp.unpack(support), c.law.loglik[ix][None] +
                                         j.array([*logp, *([0]*61)], j.int32), j.array([False]))
            np.testing.assert_allclose(weights[0, :3], host.weights((True, True, False), expected, logp), rtol=1e-6)
            c = fold.settle(c._replace(belief_mask=c.belief_mask.at[ix].set(words(2))), TABLES)
            self.assertTrue(c.law.conflict[ix])
            self.assertFalse(c.law.loglik[ix].any())
            self.assertEqual(lanes(fold.support(c.law, c, TABLES, side, slot)[0][0]), [2])

    def test_unregistered_and_implicit_targets(self):
        from gpu_engine import mixture_evaluation as evaluation, mixture_live_protocol as wire
        with self.assertRaises(ValueError):
            evaluation.target_ruleset('gen3rb-2026-04')
        for name in (None, 'gen3rb-2027-01'):
            with self.assertRaises(ValueError):
                evaluation.wire_ruleset(name)
        with self.assertRaises(ValueError):
            wire._target(None, None, 'gen3rb-2027-01')


@unittest.skipUnless(APRIL and ENGINE, 'requires the champion and engine checkouts')
class TargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from gpu_engine import mixture_actor as actor, cross_contract_evaluation as cross
        from pokezero import mixture_layers as c, shared_gen3_vocab as vocab
        from tests import test_mixture_live_protocol as wire
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.shared = vocab.load_shared_gen3_vocabulary(ENGINE, format_ids=[i.format_id for i in wire.formats()])
        cls.old, cls.mixture, cls.model = wire.synthetic(root / 'off.npz', cls.shared.binding, cls.shared.labels)
        cls.path = root / 'on.npz'
        metadata, _ = cross._metadata(cls.old)
        metadata.update(c.fields(cls.mixture, cross.ENGINE_MECHANICS_REVISION, 3),
                        schema=actor.LAW_SCHEMA, checkpoint_metadata_sha256='c'*64)
        with np.load(cls.old, allow_pickle=False) as old:
            actor._write(cls.path, metadata, {k: old[k] for k in old.files if k != 'metadata_json'})

    def test_owning_encodes(self):
        from tests.test_mixture_live_protocol import MixtureWireTests
        for root, name, token, legality in ((APRIL, 'gen3rb-2026-04', 'UNKNOWN', 'execution'),
                                            (ENGINE, 'gen3rb-2026-12', 'LIVE', 'request')):
            MixtureWireTests.check_wire(self, root, token, legality, version=3, ruleset=name,
                                        set_source_root=root, vocabulary_root=ENGINE)

    def test_cross_separate_folds_and_trace_census(self):
        import jax
        from gpu_engine import cross_contract_evaluation as cross, engine_device_observation as observation
        from gpu_engine import public_belief, v4_encoder, transition, mechanics_guard
        from tests.test_cross_contract_evaluation import digest as file_digest
        for root, name in ((APRIL, cross.APRIL), (ENGINE, 'gen3rb-2026-12')):
            opts = dict(ruleset=name, set_source_root=root)
            world = cross._world(APRIL, ENGINE, 'april' if name == cross.APRIL else 'december', **opts)
            for pins in ({}, dict(expected_sha256=file_digest(self.path)), dict(checkpoint='1'*64)):
                with self.assertRaises(ValueError):
                    cross._reader(self.path, 'mixture', world, **pins)
            pins = dict(expected_sha256=file_digest(self.path), checkpoint='1'*64)
            reader = cross._reader(self.path, 'mixture', world, **pins)
            if name == cross.APRIL:
                catalog = v4_encoder.compile_encoder(public_belief.compile_source(world.source), world.dex,
                    reader.vocabulary, simulator_revision=cross.ENGINE_MECHANICS_REVISION,
                    checkpoint_sha256='1'*64, feature_masks=reader.masks)
                engine = mechanics_guard._admit_trace_copy(transition.tables_from_metadata(world.metadata),
                                                           world.metadata, catalog, context='April trace')
                trace = observation.compile_tables(world.metadata, catalog=catalog)
                with self.assertRaises(ValueError):
                    mechanics_guard.require_admitted_tables(engine, trace, context='April trace')
                print('April trace', {jax.tree_util.keystr(p): (x.shape, str(x.dtype))
                                      for p, x in jax.tree_util.tree_leaves_with_path(trace)})
                with self.assertRaises(ValueError):
                    cross._reader(self.path, 'mixture', world, token='gen3-2026-12', **pins)
            with patch.object(cross, '_world', return_value=world):
                result = cross.evaluate(candidate=self.path, opponent=self.old, games=2, max_requests=4,
                                        candidate_sha256=pins['expected_sha256'], candidate_checkpoint_sha256='1'*64,
                                        engine_root=ENGINE, april_root=APRIL, **opts)
            self.assertEqual([x[1] for x in result['terminals']], [0, 1])
            self.assertEqual(result['candidate']['law'], 3)
            self.assertIsNone(result['opponent']['law'])
            self.assertEqual(result['candidate']['target']['ruleset'], name)


@unittest.skipUnless(os.environ.get('POKEZERO_CENSUS_DECLARATION'), 'requires nine registered constructor pools')
class CensusTests(unittest.TestCase):
    def test_real_shapes_and_cold_replay(self):
        self.replay()

    def replay(self, calculator=None):
        import jax
        import jax.numpy as j
        import numpy as np
        from gpu_engine import mixture_collection as mc, v2_fused as fused, v2_collector as v2, v5_model
        from pokezero import mixture_runtime, v5_worker, v5_run
        from pokezero.live_protocol_actor import ActorContract
        env = os.environ
        inputs = v5_worker.load_inputs(declaration=env['POKEZERO_CENSUS_DECLARATION'],
            expected_declaration_sha256=env['POKEZERO_CENSUS_DECLARATION_SHA256'],
            runtime=env['POKEZERO_CENSUS_RUNTIME'],
            expected_runtime_sha256=env['POKEZERO_CENSUS_RUNTIME_SHA256'], arm=env['POKEZERO_CENSUS_ARM'], enable_v5=True)
        plan = replace(inputs.plan, set_posterior_law=3, self_moves=True, max_requests=8,
                       historical_window=1, historical_anchor_slots=0)
        if calculator:
            plan = calculator.admitted_plan(inputs, plan)
        first_batch = plan.iterations[0][0]
        small_plan = replace(plan, iterations=((replace(first_batch, games=replace(first_batch.games, game_count=4)),),),
                             continuous_schedule=None, checkpoint_retention=None)
        formats = plan.set_source_mixture.formats
        self.assertEqual({f.set_source for f in formats}, {'sets-'+p for p in PINS})
        contract = ActorContract.for_set_source(formats[0].set_source, plan.mechanics_revision)
        checkout = v5_worker.verify_mechanics_checkout(inputs.runtime, contract, context='law census')
        shared, router = mixture_runtime.prepare_formats(replace(inputs, plan=plan), checkout=checkout)
        options = dict(chunk_steps=2, rows_per_game=16, emit_frames=True, donate=False)
        runner = mc.MixtureCollector(plan, shared, router, lanes=4, collector_options=options)
        self.addCleanup(runner.close)
        baseline = runner.table_census[formats[0].format_id]
        current = v5_run.Snapshot(-1, 'init.pt', '1'*64, 'init.npz', '2'*64, v5_run._sha(plan.model.metadata()))
        weights = {k: j.zeros(shape, j.float32) for k, shape in v5_model.shapes(plan.model).items()}
        buckets, cold = {}, {}
        if calculator:
            from tests.test_v5_calc_model import random_params
            weights.update(jax.device_put(random_params(133, plan.model.width)))

        def actors(name, count):
            if calculator:
                from pokezero.mixture_v5_calc import bind_actor
                return (jax.device_put(bind_actor(weights, router.calc_bundle.by_format[name])),) * count
            return (weights,) * count

        def run(collector, params):
            result = collector.run(params)
            rows = v2.finalize(result, loss_config=plan.loss, discount=plan.discount, cap_as_tie=True).to_numpy()
            self.assertGreater(len(rows['action_indices']), 0)
            return rows, v2.game_records(result), result.frames

        def compare(left, right):
            self.assertEqual(jax.tree.structure(left), jax.tree.structure(right))
            for x, y in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
                a, b = np.asarray(x), np.asarray(y)
                self.assertEqual((a.shape, a.dtype, a.tobytes()), (b.shape, b.dtype, b.tobytes()))

        for item in formats:
            name = item.format_id
            before, after = runner._admitted[name], runner._tables[name]
            b, a = before.observation.belief, after.observation.belief
            self.assertEqual(int(a.law), 3)
            for key in ('law_strike', 'law_p1', 'law_count', 'law_logp', 'law_valid', 'variant_move', 'engine_move'):
                self.assertIs(getattr(a, key), getattr(b, key))
            self.assertFalse(np.asarray(a.law_count)[0])
            self.assertTrue((np.asarray(a.law_count)[1:] > 0).all())
            census = runner.table_census[name]
            print(name, 'padding and baseline differences',
                  {p: row for p, row in census.items() if row['shape'] != row['original_shape'] or baseline.get(p) != row})
            backend = runner.backends[name]
            roster, _, _ = fused.construct(dict(plan=small_plan, prepared=backend.prepared), backend,
                                            0, current, (), None)
            params = actors(name, len(roster.actor_archives))
            counts = [max(1, int(c)) for c in roster.counts]
            collector, _ = runner._collector(name, roster, counts, params)
            signature = mc._signature(collector, params)
            buckets.setdefault(signature, []).append(name)
            independent = v2.RefillCollector(before.engine, before.observation, plan.model, before.labels, roster,
                lanes=4, max_requests=plan.max_requests, layout_counts=counts, **options)
            if calculator:
                independent._tables = before
                if cold:
                    with self.assertRaises(ValueError):
                        collector.bind_calc(actors(next(iter(cold)), len(params)))
            cold[name] = run(independent, params)
            compare(run(collector, params), cold[name])
            if item == formats[0]:
                prepared = backend.prepared
                expected = replace(contract, self_moves=True, set_posterior_law=3)
                with self.assertRaises(ValueError):
                    mixture_runtime.check_prepared_law(prepared, contract)
                for key in ('law_p1', 'law_strike', 'law_valid'):
                    leaves, tree = jax.tree.flatten(getattr(b, key))
                    index = next(i for i, leaf in enumerate(leaves) if np.asarray(leaf).size)
                    leaf = np.asarray(leaves[index]).copy()
                    leaf.flat[0] = 0 if leaf.flat[0] else 1
                    leaves[index] = leaf
                    changed = b._replace(**{key: tree.unflatten(leaves)})
                    bad = replace(prepared, observation_tables=before.observation._replace(belief=changed))
                    with self.assertRaises(ValueError):
                        mixture_runtime.check_prepared_law(bad, expected)
                with patch.object(backend, 'prepared', runner.backends[formats[1].format_id].prepared):
                    with self.assertRaises(ValueError):
                        runner._collector(name, roster, counts, params)
        if calculator:
            calculator.parity(plan, shared, router.calc_bundle, cold, actors)
        print('exact executable buckets', list(buckets.values()), 'chunk compilations', runner.executables.chunk_compilations)
        self.assertEqual(len(runner.executables._programs), len(buckets))
        for names in buckets.values():
            if len(names) > 1:
                for name in (names[0], names[1], names[0]):
                    held = runner.collectors[name][1]
                    params = actors(name, len(held.roster.actor_archives))
                    rebound, timings = runner._collector(name, held.roster, [max(1, int(c)) for c in held.roster.counts], params)
                    self.assertIsNone(timings)
                    self.assertIs(rebound._tables, runner._tables[name])
                    compare(run(rebound, params), cold[name])
