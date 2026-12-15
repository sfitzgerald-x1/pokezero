"""scripts/build_v2_scratch_initializer.py for a plan that declares its set source, mechanics revision and calculator
commitment.

The fused learner's fresh start loads the initializer's actor archive as its round-0 actor with the plan's declarations
as expectations (gpu_engine.v2_fused.load_actor), so the initializer's checkpoint and archive must declare them. The
initializer stays pre-calculator: the fused start adds exactly the calculator layer (v2_fused.load_scratch_weights).
Under a calculator commitment its iteration -1 export is admitted only through the verified layer provenance that
Store.snapshot mints itself from the run's own journal (gpu_engine.layer_provenance); no caller value grants it.

Fixture: the worker test's bound declaration and runtime (test_v5_worker), a synthetic lineage for its vocabularies and a
stand-in registered mechanics revision (test_set_source_run), the source archive of this tree
(test_build_v2_scratch_initializer). Every build is a real 512x3 initializer on the CPU."""
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from pokezero import v5_phasec as phase, v5_run as run
from pokezero.live_protocol_actor import ActorContract
# Module imports, so unittest does not collect those modules' tests here too.
import test_build_v2_scratch_initializer as builder_tests
import test_set_source_run as source_tests
import test_v5_worker as worker_tests

DEC = source_tests.DEC
REV = source_tests._engine_revision()
CALC = '9' * 64
SEED = 2_000_000_000
COMMIT = 'c' * 40
DECLARED = dict(set_source=DEC, mechanics_revision=REV)
LAW = 3


def accepts(test, call):
    """call() must return; any exception fails the asking test (it does not error it)."""
    try:
        return call()
    except Exception as error:  # noqa: BLE001
        test.fail(f'expected acceptance, got {type(error).__name__}: {error}')


def metadata_of_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)['metadata']


def metadata_of_archive(path):
    import numpy as np
    with np.load(path) as archive:
        return json.loads(archive['metadata_json'].tobytes())


@unittest.skipIf(torch is None, 'requires Torch')
class DeclaredInitializerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import build_v2_scratch_initializer as tool
        from pokezero.category_vocab import CategoryVocabulary
        from test_v5_contract import vocabulary
        cls.tool = tool
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = root = Path(cls.directory.name)
        cls.recipe, cls.contract, cls.base_declaration, cls.base_runtime, cls.runtime_document = \
            worker_tests.WorkerTests.fixture(None, root)
        cls.source = builder_tests.write_archive(root / 'source.tgz', builder_tests.source_files(builder_tests.tree_root()))
        vocab = CategoryVocabulary(tuple('unit' + str(i) for i in range(111)), 16, {})
        cls.lineage = source_tests._synthetic_lineage(vocab, vocabulary(), cls.contract)
        with cls.patched():
            cls.runtimes = dict(declared=cls.runtime_record('declared', revision=REV, commit=REV),
                                sets_only=cls.runtime_record('sets-only'))
            cls.plans = dict(declared=cls.plan_record('declared', **DECLARED),
                             calculator=cls.plan_record('calculator', **DECLARED, v5_calc_sha256=CALC),
                             law_calculator=cls.plan_record('law-calculator', **DECLARED, set_posterior_law=LAW,
                                                            v5_calc_sha256=CALC),
                             sets_only=cls.plan_record('sets-only', set_source=DEC))
        cls.built = {}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def patched(cls, *, lineage=True):
        """The fixture's champion contract; with ``lineage``, the synthetic lineage and the stand-in registered revision.
        (An undeclared build runs without them: under the lineage its label vocabulary would name the set source.)"""
        from pokezero import mechanics_revision, set_source
        stack = ExitStack()
        stack.enter_context(patch.object(ActorContract, 'champion', return_value=cls.contract))
        stack.enter_context(patch.object(phase, 'GAMES_PER_ARM', 4))
        if not lineage:
            return stack
        stack.enter_context(patch.object(set_source, 'LINEAGES', MappingProxyType({DEC: cls.lineage})))
        stack.enter_context(patch.object(mechanics_revision, 'DECLARABLE', (REV,)))
        stack.enter_context(patch('pokezero.mechanics_revision.champion_revision',
                                  return_value=cls.contract.showdown_revision))
        return stack

    @classmethod
    def runtime_record(cls, name, *, revision=None, commit=None):
        """The fixture runtime on the lineage's vocabulary document, declaring the set source (and the revision)."""
        from pokezero import set_source
        vocab = json.loads(Path(cls.runtime_document['category_vocabulary']['path']).read_bytes())
        document = dict(tokens=vocab['tokens'], oov_buckets=vocab['oov_buckets'], aliases=vocab['aliases'],
                        category_vocab_sha256=cls.lineage.category_vocabulary_sha256, source_hash=cls.lineage.source_hash)
        set_source.write_declaration(document, DEC)
        category = worker_tests.record(cls.root / f'vocabulary-{name}.json', document)
        runtime = dict(cls.runtime_document, category_vocabulary=category, set_source=dict(name=DEC, root='/unit/december'),
                       **({} if revision is None else {'mechanics_revision': revision}))
        if commit is not None:
            runtime['showdown'] = dict(runtime['showdown'], commit=commit)
        return worker_tests.record(cls.root / f'runtime-{name}.json', runtime)

    @classmethod
    def plan_record(cls, name, **declared):
        return worker_tests.record(cls.root / f'plan-{name}.json', replace(cls.recipe, **declared).manifest())

    @classmethod
    def arguments(cls, out, plan, runtime):
        return dict(declaration=cls.plans[plan]['path'], declaration_sha256=cls.plans[plan]['sha256'],
                    runtime=cls.runtimes[runtime]['path'], runtime_sha256=cls.runtimes[runtime]['sha256'], arm='B0',
                    seed=SEED, source_commit=COMMIT, out=out, **cls.source)

    @classmethod
    def build(cls, out, plan, runtime='declared'):
        with cls.patched():
            return cls.tool.build(**cls.arguments(out, plan, runtime))

    def result(self, name):
        """The declared build for plan ``name``, made once; a refusal fails the asking test (it does not error it)."""
        if name not in self.built:
            self.built[name] = accepts(self, lambda: self.build(self.root / f'build-{name}', name))
        return self.built[name]

    def plan(self, name):
        with self.patched():
            return self.tool.declared_plan(declaration=self.plans[name]['path'], declaration_sha256=self.plans[name]['sha256'],
                                           runtime=self.runtimes['declared']['path'],
                                           runtime_sha256=self.runtimes['declared']['sha256'], arm='B0')[0]

    def first_snapshot(self, out):
        from pokezero import checkpoint_self_moves as encoding
        _, _, events = encoding.verified_run(out)
        initial = [e['payload'] for e in events if e['kind'] == 'SNAPSHOT' and e['payload']['iteration'] == -1]
        self.assertEqual(len(initial), 1)
        return run.Snapshot(**initial[0])

    # -- (a) the checkpoint and the archive declare the run's set source and mechanics revision ----------------------
    def test_a_declared_build_declares_its_set_source_and_mechanics_revision(self):
        from pokezero import mechanics_revision, set_source
        for name in ('declared', 'calculator'):
            result = self.result(name); out = self.root / f'build-{name}'
            with self.subTest(plan=name), self.patched():
                checkpoint = metadata_of_checkpoint(out / self.tool.CHECKPOINT)
                archive = metadata_of_archive(out / result['snapshot']['archive'])
                for metadata in (checkpoint, archive):
                    self.assertEqual(set_source.read_declaration(metadata), set_source.run_declaration(DEC))
                    self.assertEqual(mechanics_revision.read_declaration(metadata, context='unit'), REV)

    def test_the_archive_loads_with_the_runs_expectations(self):
        """Under a calculator commitment the archive loads only with the reference run's own proof (of_reference_run)."""
        from gpu_engine import layer_provenance, v5_model
        for name in ('declared', 'calculator'):
            result = self.result(name); plan = self.plan(name)
            out = self.root / f'build-{name}'
            with self.subTest(plan=name), self.patched():
                calculator = {} if plan.v5_calc_sha256 is None else dict(
                    expected_v5_calc_sha256=CALC, pre_layer=layer_provenance.of_reference_run(out, self.first_snapshot(out)))
                v5_model.load(out / result['snapshot']['archive'], expected_archive_sha256=result['archive_sha256'],
                    expected_checkpoint_sha256=result['checkpoint_sha256'],
                    expected_category_vocabulary_sha256=plan.model.category_vocabulary_sha256,
                    expected_label_vocabulary_sha256=plan.model.label_vocabulary.sha256, enable_v5=True,
                    expected_set_source=DEC, expected_mechanics_revision=REV,
                    expected_set_posterior_law=plan.set_posterior_law, **calculator)

    # -- (b) the fused learner's round-0 actor load -----------------------------------------------------------------
    def test_the_round_zero_actor_load_accepts_the_declared_initializer(self):
        """The fused fresh start's admission of the builder's archive: v2_fused.load_actor on the iteration -1 snapshot,
        with the reference run's provenance (v2_fused.run_provenance) under the 'first' role when the plan commits a
        calculator. This fixture's commitment is a stand-in digest with no tables, so no v5_calc is passed and the
        production zero padding (v2_fused.load_actor's pre-layer branch, padded from the run's admitted committed
        tables) is NOT exercised here; it is exercised by #2110's
        tests.test_declared_binding.FusedPreLayerProvenanceTests.test_the_initializer_is_admitted_and_padded_from_the_committed_tables
        (load_actor with v5_calc=(tables, layer), asserting the v5_calc parameters appear)."""
        from gpu_engine import v2_fused
        for name in ('declared', 'calculator'):
            self.result(name); out = self.root / f'build-{name}'
            with self.subTest(plan=name), self.patched():
                plan = self.plan(name); first = self.first_snapshot(out)
                provenance = v2_fused.run_provenance(plan, reference_run=out, first=first)
                proof = {} if provenance is None else dict(provenance=provenance, loads=frozenset({'first'}))
                self.assertEqual(provenance is None, plan.v5_calc_sha256 is None)
                params = v2_fused.load_actor(plan, first, out, **proof)
                self.assertTrue(params)

    def test_the_round_zero_actor_load_refuses_an_undeclared_initializer_naming_both(self):
        """What the builder made before this change, for a declared plan: an undeclared checkpoint and archive."""
        from gpu_engine import v2_fused
        from pokezero import v2_trainer
        original = v2_trainer.create

        def undeclared(*args, set_source=None, mechanics_revision=None, **kwargs):
            return original(*args, **kwargs)

        out = self.root / 'undeclared'
        # The pre-change builder fails at its own save (shown in test_the_unfixed_builder_fails_at_build); the round-0
        # refusal is shown on the same undeclared checkpoint, saved and exported without the run's declarations.
        save = v2_trainer.save_checkpoint

        def undeclared_save(path, runtime, *, run_declaration=None):
            return save(path, runtime)
        with self.patched(), patch.object(v2_trainer, 'create', side_effect=undeclared), \
                patch.object(v2_trainer, 'save_checkpoint', side_effect=undeclared_save), \
                patch.object(run.Store, 'snapshot', autospec=True, side_effect=self.undeclared_snapshot):
            result = self.tool.build(**self.arguments(out, 'declared', 'declared'))
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        with self.patched(), self.assertRaises(EngineMechanicsMismatch) as caught:
            v2_fused.load_actor(self.plan('declared'), self.first_snapshot(out), out)
        self.assertIn(REV, str(caught.exception))
        self.assertIn('undeclared mechanics revision', str(caught.exception))
        self.assertTrue(result['archive_sha256'])

    @staticmethod
    def undeclared_snapshot(store, checkpoint, *, iteration):
        """Store.snapshot without the plan's expectations: the archive an undeclared export of the checkpoint makes
        (the unit model's labels and category binding are the synthetic lineage's, so the absent-direction lookups are
        silenced for it)."""
        import uuid
        from gpu_engine import v5_model
        from pokezero import set_source
        path = store.resolve(checkpoint['path'], checkpoint['sha256'])
        relative = f'artifacts/actor-{iteration}-{uuid.uuid4().hex}.npz'
        with patch.object(set_source, 'name_of_label_vocabulary', return_value=None), \
                patch.object(set_source, 'name_of_category_binding', return_value=None):
            metadata = v5_model.export(path, store.path / relative, expected_checkpoint_sha256=checkpoint['sha256'],
                                       enable_v5=True, self_moves=store.plan.self_moves,
                                       off_provenance=store.checkpoint_provenance(checkpoint))
        value = run.Snapshot(iteration=iteration, checkpoint=checkpoint['path'], checkpoint_sha256=checkpoint['sha256'],
                             archive=relative, archive_sha256=metadata['weights_archive_sha256'],
                             model_sha256=run._sha(store.plan.model.metadata()))
        store.emit('SNAPSHOT', **value.__dict__)
        return value

    def test_the_unfixed_builder_fails_at_build(self):
        """Without the declarations in create, the builder's own save (against the plan's declaration) refuses,
        naming both sources."""
        from pokezero import v2_trainer
        original = v2_trainer.create

        def undeclared(*args, set_source=None, mechanics_revision=None, **kwargs):
            return original(*args, **kwargs)

        with self.patched(), patch.object(v2_trainer, 'create', side_effect=undeclared), \
                self.assertRaises(ValueError) as caught:
            self.tool.build(**self.arguments(self.root / 'unfixed', 'declared', 'declared'))
        self.assertIn(f"checkpoint save: built on set source 'pinned', but this consumer is built on '{DEC}'",
                      str(caught.exception))

    # -- (c) an undeclared plan's build is exactly as before ---------------------------------------------------------
    def test_an_undeclared_build_passes_no_declaration_and_no_proof(self):
        """create receives exactly the keywords it received before; the iteration -1 export receives no expectation and
        no proof (the byte comparison with the previous builder is in the evidence receipt)."""
        from gpu_engine import v5_model
        from pokezero import v2_trainer
        seen = dict(create=[], export=[], save=[])
        create, export, save = v2_trainer.create, v5_model.export, v2_trainer.save_checkpoint

        def record_save(*args, **kwargs):
            seen['save'].append(sorted(kwargs)); return save(*args, **kwargs)

        def record_create(*args, **kwargs):
            seen['create'].append(sorted(kwargs)); return create(*args, **kwargs)

        def record_export(*args, **kwargs):
            seen['export'].append(sorted(kwargs)); return export(*args, **kwargs)

        arguments = dict(self.arguments(self.root / 'undeclared-plan', 'declared', 'declared'),
                         declaration=self.base_declaration['path'], declaration_sha256=self.base_declaration['sha256'],
                         runtime=self.base_runtime['path'], runtime_sha256=self.base_runtime['sha256'])
        with self.patched(lineage=False), patch.object(v2_trainer, 'create', side_effect=record_create), \
                patch.object(v5_model, 'export', side_effect=record_export), \
                patch.object(v2_trainer, 'save_checkpoint', side_effect=record_save):
            self.tool.build(**arguments)
        self.assertEqual(seen['save'], [[]])
        self.assertEqual(seen['create'], [['device', 'enable_v5', 'self_moves']])
        self.assertEqual(seen['export'], [['enable_v5', 'expected_checkpoint_sha256', 'off_provenance', 'self_moves']])

    # -- (d) the builder refuses what a training launch would refuse, before writing anything ------------------------
    def test_a_set_source_without_its_mechanics_revision_is_refused_by_the_builder(self):
        out = self.root / 'sets-only'
        with self.assertRaises(ValueError) as caught:
            self.build(out, 'sets_only', 'sets_only')
        self.assertIn(f"scratch initializer: set source '{DEC}' is declared without a mechanics revision", str(caught.exception))
        self.assertFalse(out.exists())

    def test_a_runtime_whose_mechanics_differ_from_the_plans_is_refused_by_the_builder(self):
        """The declared plan (set source and revision) on the sets-only runtime (no revision): the worker's
        runtime/plan equality, before any weights or output."""
        out = self.root / 'runtime-mechanics-mismatch'
        with self.assertRaises(ValueError) as caught:
            self.build(out, 'declared', 'sets_only')
        self.assertIn('scratch initializer runtime: built on mechanics revision', str(caught.exception))
        self.assertIn(REV, str(caught.exception))
        self.assertFalse(out.exists())

    def test_a_runtime_whose_set_source_differs_from_the_plans_is_refused_by_the_builder(self):
        """An undeclared plan on the sets-only runtime (set source declared, no revision): the source equality refuses
        on its own (the mechanics on both sides are absent and equal). The other direction, a declared plan on a
        runtime without a set source, is refused earlier by the runtime's own vocabulary check, before the builder's."""
        plan = self.plan_record('undeclared-on-sets-runtime')
        out = self.root / 'runtime-source-mismatch'
        arguments = dict(self.arguments(out, 'sets_only', 'sets_only'), declaration=plan['path'],
                         declaration_sha256=plan['sha256'])
        with self.patched(), self.assertRaises(ValueError) as caught:
            self.tool.build(**arguments)
        self.assertIn('scratch initializer runtime: built on set source', str(caught.exception))
        self.assertIn(DEC, str(caught.exception))
        self.assertFalse(out.exists())

    def test_a_revision_that_is_not_declarable_is_refused_by_the_builder(self):
        from pokezero import mechanics_revision
        out = self.root / 'undeclarable'
        with self.patched(), patch.object(mechanics_revision, 'DECLARABLE', ()), self.assertRaises(ValueError) as caught:
            self.tool.build(**self.arguments(out, 'declared', 'declared'))
        self.assertIn('mechanics revision', str(caught.exception))
        self.assertFalse(out.exists())

    # -- the calculator commitment: only the run's own proven iteration -1 initializer may omit the layer ----------
    def test_a_plan_committing_a_calculator_builds_a_pre_layer_initializer(self):
        result = self.result('calculator'); out = self.root / 'build-calculator'
        archive = metadata_of_archive(out / result['snapshot']['archive'])
        self.assertNotIn('v5_calc', archive)
        self.assertFalse([name for name in archive['tensor_sha256'] if name.startswith('v5_calc')])
        self.assertNotIn('v5_calc', metadata_of_checkpoint(out / self.tool.CHECKPOINT))

    def test_the_trainers_per_round_export_refuses_a_calculator_less_checkpoint(self):
        """v2_fused's per-round export passes the run's expectations (_run_expectations) and never the flag."""
        from gpu_engine import v2_fused, v5_model
        from pokezero import checkpoint_self_moves as encoding
        self.result('calculator'); out = self.root / 'build-calculator'
        plan = self.plan('calculator')
        expectations = v2_fused._run_expectations(plan)
        self.assertEqual(expectations, dict(expected_set_source=DEC, expected_mechanics_revision=REV,
                                            expected_v5_calc_sha256=CALC, expected_set_posterior_law=None))
        first = self.first_snapshot(out)
        _, proof = encoding.original_initializer(out, first)
        with self.patched(), self.assertRaises(ValueError) as caught:
            v5_model.export(out / self.tool.CHECKPOINT, self.root / 'per-round.npz',
                            expected_checkpoint_sha256=first.checkpoint_sha256, enable_v5=True,
                            self_moves=plan.self_moves, off_provenance=proof, **expectations)
        self.assertIn('the run commits a calculator but the artifact carries none', str(caught.exception))


    def test_the_archive_without_its_proof_is_refused_under_the_commitment(self):
        """The same archive, loaded under the calculator commitment with no proof, refuses: nothing but the reference
        run's own proof admits the missing layer."""
        from gpu_engine import v5_model
        result = self.result('calculator'); out = self.root / 'build-calculator'; plan = self.plan('calculator')
        with self.patched(), self.assertRaises(ValueError) as caught:
            v5_model.load(out / result['snapshot']['archive'], expected_archive_sha256=result['archive_sha256'],
                expected_checkpoint_sha256=result['checkpoint_sha256'],
                expected_category_vocabulary_sha256=plan.model.category_vocabulary_sha256,
                expected_label_vocabulary_sha256=plan.model.label_vocabulary.sha256, enable_v5=True,
                expected_set_source=DEC, expected_mechanics_revision=REV, expected_v5_calc_sha256=CALC,
                expected_set_posterior_law=plan.set_posterior_law)
        self.assertIn('the run commits a calculator but the artifact carries none', str(caught.exception))

    def test_the_initializer_checkpoint_snapshotted_at_another_iteration_gets_no_proof(self):
        """Store.snapshot mints the proof only for iteration -1 AND a CHECKPOINT record of iteration -1: the builder's
        checkpoint snapshotted as round 0 is refused by the store (the record's iteration is bound to the snapshot's),
        and a record relabelled to iteration 0 is refused by the provenance itself."""
        from gpu_engine import layer_provenance
        import shutil
        self.result('calculator'); plan = self.plan('calculator')
        out = self.root / 'snapshot-elsewhere'   # a copy, so the shared build is never written to
        shutil.copytree(self.root / 'build-calculator', out)
        first = self.first_snapshot(out)
        record = dict(iteration=-1, path=first.checkpoint, sha256=first.checkpoint_sha256)
        with self.patched():
            store = run.Store(out, plan, resume=True)
            with self.assertRaises(ValueError) as caught:
                store.snapshot(record, iteration=0)
            self.assertIn("the checkpoint record's iteration -1 is not the snapshot iteration 0", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                layer_provenance.of_initializer_checkpoint(out, dict(record, iteration=0),
                                                           expected_declaration_sha256=run._sha(plan.manifest()))
            self.assertIn('the checkpoint record is the iteration -1 CHECKPOINT dict', str(caught.exception))

    # -- the declared save: derived from the plan, the initializer's explicit pre-layer state ------------------------
    def test_a_plan_declaring_law_and_calculator_builds_saves_exports_and_admits_its_initializer(self):
        """The checkpoint declares the source and revision and NEITHER addition; the manifest keeps both; the archive
        is admitted under the plan's full declaration only with the reference run's proof."""
        from gpu_engine import layer_provenance, v5_model
        from pokezero import mechanics_revision, posterior_law_flag, set_source, v5_calc_model as v5_layer
        result = self.result('law_calculator'); out = self.root / 'build-law_calculator'; plan = self.plan('law_calculator')
        with self.patched():
            payload = torch.load(out / self.tool.CHECKPOINT, map_location='cpu', weights_only=False)
            metadata = payload['metadata']
            self.assertEqual(set_source.read_declaration(metadata), set_source.run_declaration(DEC))
            self.assertEqual(mechanics_revision.read_declaration(metadata, context='unit'), REV)
            self.assertEqual(posterior_law_flag.read_declaration(metadata, context='unit'), (None, None))
            self.assertNotIn(v5_layer.METADATA_KEY, metadata)
            self.assertNotIn(v5_layer.TABLES_KEY, payload)
            manifest = json.loads((out / 'declaration.json').read_bytes())
            self.assertEqual((manifest['set_posterior_law'], manifest['v5_calc_sha256']), (LAW, CALC))
            v5_model.load(out / result['snapshot']['archive'], expected_archive_sha256=result['archive_sha256'],
                expected_checkpoint_sha256=result['checkpoint_sha256'],
                expected_category_vocabulary_sha256=plan.model.category_vocabulary_sha256,
                expected_label_vocabulary_sha256=plan.model.label_vocabulary.sha256, enable_v5=True,
                expected_set_source=DEC, expected_mechanics_revision=REV, expected_set_posterior_law=LAW,
                expected_v5_calc_sha256=CALC,
                pre_layer=layer_provenance.of_reference_run(out, self.first_snapshot(out)))

    def test_the_builders_save_derives_its_declaration_from_the_plan(self):
        """The actual save call: run_declaration = (plan.set_source, plan.mechanics_revision, None, None), whatever the
        plan's law and commitment."""
        from pokezero import v2_trainer
        save, seen = v2_trainer.save_checkpoint, []

        def record(*args, **kwargs):
            seen.append(kwargs.get('run_declaration', 'absent')); return save(*args, **kwargs)
        with self.patched(), patch.object(v2_trainer, 'save_checkpoint', side_effect=record):
            accepts(self, lambda: self.tool.build(**self.arguments(self.root / 'observed-save', 'law_calculator', 'declared')))
        plan = self.plan('law_calculator')
        self.assertEqual(seen, [(plan.set_source, plan.mechanics_revision, None, None)])
        self.assertEqual(seen, [(DEC, REV, None, None)])

    def runtime(self, plan, **declared):
        from pokezero import v2_trainer
        return v2_trainer.create(plan.model, plan.loss, plan.train, enable_v5=True, device='cpu',
                                 self_moves=plan.self_moves, **declared)

    def test_the_save_refuses_another_source_revision_or_an_addition_for_the_initializer(self):
        """A runtime created as the initializer (source and revision only) saves only with exactly that pre-layer
        declaration: another revision, another source, the plan's law or its commitment, or none at all refuse."""
        from pokezero import v2_trainer
        plan = self.plan('law_calculator'); saves = self.root / 'saves-initializer'; saves.mkdir()
        with self.patched():
            trainer = self.runtime(plan, **DECLARED)
            for index, declaration in enumerate(((DEC, '0' * 40, None, None), ('sets-other', REV, None, None),
                                                 (DEC, REV, LAW, None), (DEC, REV, None, CALC), (DEC, REV, LAW, CALC),
                                                 None)):
                with self.subTest(declaration=declaration), self.assertRaises(ValueError) as caught:
                    v2_trainer.save_checkpoint(saves / f'{index}.pt', trainer, run_declaration=declaration)
                self.assertIn('checkpoint save', str(caught.exception))
                self.assertFalse((saves / f'{index}.pt').exists())

    def test_a_declared_runtime_carrying_the_law_cannot_be_saved_as_the_initializer(self):
        """A December runtime created with the plan's law (as the training run creates it) refuses the pre-layer
        declaration and refuses to be saved without a declaration: a trained declared save cannot take the
        initializer's path."""
        from pokezero import v2_trainer
        plan = self.plan('law_calculator'); saves = self.root / 'saves-trained'; saves.mkdir()
        with self.patched():
            trainer = self.runtime(plan, **DECLARED, set_posterior_law=LAW)
            for index, declaration in enumerate(((DEC, REV, None, None), None)):
                with self.subTest(declaration=declaration), self.assertRaises(ValueError) as caught:
                    v2_trainer.save_checkpoint(saves / f'{index}.pt', trainer, run_declaration=declaration)
                self.assertIn('checkpoint save', str(caught.exception))
                self.assertFalse((saves / f'{index}.pt').exists())


if __name__ == '__main__':
    unittest.main()
