"""scripts/build_v2_scratch_initializer.py: deterministic builds, producer provenance, and the run root the fused learner
binds.

Builds a real 512x3 initializer on the CPU from the worker test fixture's declaration and runtime (tiny category
vocabulary), twice, and reads it back through the fused learner's own start-up path."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import inspect
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from pokezero import v5_phasec as phase, v5_run as run, v5_worker
from pokezero.live_protocol_actor import ActorContract
import test_v5_worker as worker_tests   # a module import, so unittest does not collect WorkerTests here too
from test_v5_worker import record, refuses

COMMIT = 'c' * 40
SEED = 2_000_000_000
RESULT_KEYS = ['archive_sha256', 'arm', 'category_vocab_size', 'checkpoint_sha256', 'inputs', 'model_sha256', 'producer',
               'schema', 'seed', 'shape', 'snapshot']
PRODUCER_KEYS = ['builder_sha256', 'commit_declared', 'compared_files', 'not_covered', 'source_archive_sha256']
NOT_COVERED = 'non-.py data files, the contents of modules already imported, the Python interpreter and the installed packages'
INPUT_KEYS = ['declaration_file_sha256', 'runtime_declared_source_commit', 'runtime_file_sha256', 'store_declaration_sha256']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_root():
    return Path(__file__).resolve().parents[1]


def source_files(root):
    """The files the producer source check compares: every .py under src/pokezero and gpu_engine (cache directories
    included, as the check traverses them), and the builder."""
    files = {}
    for package in ('src/pokezero', 'gpu_engine'):
        for path in sorted((root / package).rglob('*.py')):
            files[path.relative_to(root).as_posix()] = path.read_bytes()
    files['scripts/build_v2_scratch_initializer.py'] = (root / 'scripts/build_v2_scratch_initializer.py').read_bytes()
    return files


def write_archive(path, files, extra=()):
    """files: {name: bytes}; extra: prepared TarInfo members (with bytes or None) for the malformed cases."""
    with tarfile.open(path, 'w:gz') as bundle:
        for name, blob in sorted(files.items()):
            info = tarfile.TarInfo(name); info.size = len(blob); info.mtime = 0
            bundle.addfile(info, io.BytesIO(blob))
        for info, blob in extra:
            bundle.addfile(info, None if blob is None else io.BytesIO(blob))
    return dict(source_archive=str(path), source_archive_sha256=sha(path))

def accepts(test, call):
    """call() must return; any exception fails the test (it does not error it)."""
    try:
        return call()
    except Exception as error:  # noqa: BLE001
        test.fail(f'expected acceptance, got {type(error).__name__}: {error}')


@unittest.skipIf(torch is None, 'requires Torch')
class ScratchInitializerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import build_v2_scratch_initializer as tool
        cls.tool = tool
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.recipe, cls.contract, cls.declaration, cls.runtime, cls.runtime_document = \
            worker_tests.WorkerTests.fixture(None, root)
        cls.files = source_files(tree_root())
        cls.source = write_archive(root / 'source.tgz', cls.files)
        cls.results = [cls.build(root / name) for name in ('first', 'second')]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def patched(cls):
        """The fixture's category contract (the worker tests' own patches)."""
        stack = ExitStack()
        stack.enter_context(patch.object(ActorContract, 'champion', return_value=cls.contract))
        stack.enter_context(patch.object(phase, 'GAMES_PER_ARM', 4))
        return stack

    @classmethod
    def arguments(cls, out, **changes):
        return dict(dict(declaration=cls.declaration['path'], declaration_sha256=cls.declaration['sha256'],
                         runtime=cls.runtime['path'], runtime_sha256=cls.runtime['sha256'], arm='B0', seed=SEED,
                         source_commit=COMMIT, out=out, **cls.source), **changes)

    @classmethod
    def build(cls, out, **changes):
        with cls.patched():
            return cls.tool.build(**cls.arguments(out, **changes))

    def fresh(self, name):
        return Path(self.directory.name) / name

    # -- determinism and the bound digest --------------------------------------------------------------------------
    def test_two_builds_are_byte_identical(self):
        first, second = self.results
        root = Path(self.directory.name)
        self.assertEqual(sha(root / 'first' / self.tool.CHECKPOINT), sha(root / 'second' / self.tool.CHECKPOINT))
        self.assertEqual(first['checkpoint_sha256'], second['checkpoint_sha256'])
        self.assertEqual(first['archive_sha256'], second['archive_sha256'])
        self.assertEqual(sha(root / 'first' / first['snapshot']['archive']), sha(root / 'second' / second['snapshot']['archive']))
        self.assertEqual(sha(root / 'first' / 'declaration.json'), sha(root / 'second' / 'declaration.json'))
        strip = lambda r: dict(r, snapshot={k: v for k, v in r['snapshot'].items() if k != 'archive'})
        self.assertEqual(strip(first), strip(second))   # only the actor archive's UUID file name differs
        self.assertNotEqual(first['snapshot']['archive'], second['snapshot']['archive'])

    def test_the_result_records_producer_inputs_and_outputs(self):
        result = self.results[0]; out = self.fresh('first')
        self.assertEqual(sorted(result), RESULT_KEYS)
        self.assertEqual(sorted(result['producer']), PRODUCER_KEYS)
        self.assertEqual(sorted(result['inputs']), INPUT_KEYS)
        self.assertEqual(result['schema'], 'pokezero.v2_scratch_initializer.v3')
        self.assertEqual(result['producer'], dict(commit_declared=COMMIT,
                                                  source_archive_sha256=self.source['source_archive_sha256'],
                                                  builder_sha256=sha(Path(self.tool.__file__)),
                                                  compared_files=len(self.files), not_covered=NOT_COVERED))
        self.assertEqual(result['producer']['builder_sha256'],
                         hashlib.sha256(self.files['scripts/build_v2_scratch_initializer.py']).hexdigest())
        # Both declaration digests, named apart: the input file's and the Store's canonical one.
        canonical = run._sha(json.loads((out / 'declaration.json').read_bytes()))
        self.assertEqual(result['inputs'], dict(declaration_file_sha256=self.declaration['sha256'],
                                                runtime_file_sha256=self.runtime['sha256'],
                                                store_declaration_sha256=canonical,
                                                runtime_declared_source_commit=self.runtime_document['source_commit']))
        self.assertNotEqual(canonical, self.declaration['sha256'])
        self.assertNotEqual(result['inputs']['runtime_declared_source_commit'], result['producer']['commit_declared'])
        self.assertEqual((result['seed'], result['arm']), (SEED, 'B0'))
        self.assertEqual(result['shape'], dict(width=512, layers=3, attention_heads=8, expert_width=512))
        self.assertEqual(result['category_vocab_size'], self.recipe.model.category_vocab_size)
        self.assertEqual(result['model_sha256'], run._sha(self.recipe.model.metadata()))
        self.assertEqual(result['checkpoint_sha256'], sha(out / self.tool.CHECKPOINT))
        self.assertEqual(result['archive_sha256'], result['snapshot']['archive_sha256'])
        self.assertEqual(json.loads((out / 'result.json').read_text()), result)

    def test_the_fused_learner_binds_the_digest_the_result_names(self):
        """gpu_engine.v2_fused's scratch start: the one initial SNAPSHOT, its model binding, the fixed-startup anchor, the
        original-initializer proof, and load_scratch_weights into a fresh runtime."""
        from gpu_engine import v2_fused
        from pokezero import checkpoint_self_moves as encoding, v2_trainer as v2t
        from pokezero.v2_fused_state import FIXED_ROLE_FP32
        result = self.results[0]; out = self.fresh('first')
        _, _, events = encoding.verified_run(out)
        initial = [e['payload'] for e in events if e['kind'] == 'SNAPSHOT' and e['payload']['iteration'] == -1]
        self.assertEqual(len(initial), 1)
        first = run.Snapshot(**initial[0])
        self.assertEqual(first.model_sha256, run._sha(self.recipe.model.metadata()))
        self.assertEqual(first.checkpoint_sha256, result['checkpoint_sha256'])
        v2_fused.check_fixed_startup_anchor(
            NS(fixed_token_startup=True, learner_token_backward=[FIXED_ROLE_FP32, result['checkpoint_sha256']]), first)
        with self.assertRaisesRegex(ValueError, 'original reference checkpoint'):
            v2_fused.check_fixed_startup_anchor(NS(fixed_token_startup=True, learner_token_backward=[FIXED_ROLE_FP32, 'f' * 64]), first)
        initializer, proof = encoding.original_initializer(out, first)
        runtime = v2t.create(self.recipe.model, self.recipe.loss, self.recipe.train, enable_v5=True, device='cpu',
                             self_moves=self.recipe.self_moves)
        with torch.no_grad():
            for parameter in runtime.model.parameters():
                parameter.zero_()
        v2_fused.load_scratch_weights(runtime, out / first.checkpoint, initializer, proof, self.recipe.train,
                                      checkpoint_sha256=first.checkpoint_sha256, run_declaration=(None,) * 4)
        saved = torch.load(out / self.tool.CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
        loaded = runtime.model.state_dict()
        self.assertEqual(sorted(saved), sorted(loaded))
        self.assertTrue(all(torch.equal(saved[k], loaded[k]) for k in saved))

    def test_the_checkpoint_runtime_carries_the_plans_declarations(self):
        """A plan and matching runtime that declare a set source and mechanics revision build the initializer runtime
        with both, so the checkpoint records the declarations the run's store records."""
        from types import MappingProxyType
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source, v2_trainer as v2t
        from pokezero.category_vocab import CategoryVocabulary
        import test_set_source_run as source_tests
        from test_v5_contract import vocabulary

        class Stop(Exception):
            pass

        seen = {}
        declared_plan = v5_worker._declared_plan

        def december(*args, **kwargs):
            return replace(declared_plan(*args, **kwargs), set_source='sets-24c80eef',
                           mechanics_revision=ENGINE_MECHANICS_REVISION)

        def create(*args, **kwargs):
            seen.update(kwargs)
            raise Stop

        vocab_doc = json.loads(Path(self.runtime_document['category_vocabulary']['path']).read_bytes())
        unit_vocab = CategoryVocabulary(tuple(vocab_doc['tokens']), vocab_doc['oov_buckets'], dict(vocab_doc['aliases']))
        lineage = source_tests._synthetic_lineage(unit_vocab, vocabulary(), self.contract)
        with (patch.object(set_source, 'LINEAGES', MappingProxyType({'sets-24c80eef': lineage})),
              patch.object(mechanics_revision, 'DECLARABLE', (ENGINE_MECHANICS_REVISION,)),
              patch('pokezero.mechanics_revision.champion_revision', return_value=self.contract.showdown_revision)):
            cat_doc = dict(tokens=vocab_doc['tokens'], oov_buckets=vocab_doc['oov_buckets'],
                           aliases=vocab_doc['aliases'], category_vocab_sha256=lineage.category_vocabulary_sha256,
                           source_hash=lineage.source_hash)
            set_source.write_declaration(cat_doc, 'sets-24c80eef')
            cat_rec = worker_tests.record(self.fresh('december-vocab.json'), cat_doc)
            dec_runtime = dict(self.runtime_document, category_vocabulary=cat_rec,
                               showdown=dict(self.runtime_document['showdown'], commit=ENGINE_MECHANICS_REVISION),
                               set_source=dict(name='sets-24c80eef', root='/unit/december'),
                               mechanics_revision=ENGINE_MECHANICS_REVISION)
            rt_rec = worker_tests.record(self.fresh('december-runtime.json'), dec_runtime)
            with patch.object(v5_worker, '_declared_plan', december), patch.object(v2t, 'create', create):
                with self.assertRaises(Stop):
                    self.build(self.fresh('december-declared'), runtime=rt_rec['path'],
                               runtime_sha256=rt_rec['sha256'])
        self.assertEqual(seen['set_source'], 'sets-24c80eef')
        self.assertEqual(seen['mechanics_revision'], ENGINE_MECHANICS_REVISION)
        self.assertFalse(self.fresh('december-declared').exists())

    def test_the_seed_decides_the_weights(self):
        other = self.build(self.fresh('other-seed'), seed=SEED + 1)
        self.assertNotEqual(other['checkpoint_sha256'], self.results[0]['checkpoint_sha256'])
        self.assertEqual(other['model_sha256'], self.results[0]['model_sha256'])

    # -- B2: arm -----------------------------------------------------------------------------------------------------
    def test_the_arm_is_an_exact_str_and_the_published_arm_is_derived(self):
        class Alias(str):
            def __ne__(self, other):
                return False

            def __eq__(self, other):
                return True

            __hash__ = str.__hash__

        for label, arm in dict(lying_subclass=Alias('Z9'), mismatch='A0', missing=None, non_string=b'B0',
                               integer=0).items():
            with self.subTest(label):
                pattern = 'selected arm differs' if label == 'mismatch' else 'explicit str arm'
                refuses(self, pattern, lambda: self.build(self.fresh(f'arm-{label}'), arm=arm))
                with self.patched():
                    refuses(self, pattern, lambda: self.tool.declared_plan(
                        declaration=self.declaration['path'], declaration_sha256=self.declaration['sha256'],
                        runtime=self.runtime['path'], runtime_sha256=self.runtime['sha256'], arm=arm))
        self.assertIs(type(self.results[0]['arm']), str)
        self.assertEqual(self.results[0]['arm'], self.recipe.model.arm + str(self.recipe.model.replicate))

    def test_the_command_line_entry(self):
        cli = lambda **changes: [item for key, value in dict(dict(
            declaration=self.declaration['path'], declaration_sha256=self.declaration['sha256'], runtime=self.runtime['path'],
            runtime_sha256=self.runtime['sha256'], arm='B0', seed=str(SEED), source_commit=COMMIT,
            source_archive=self.source['source_archive'], source_archive_sha256=self.source['source_archive_sha256'],
            out=str(self.fresh('cli'))), **changes).items() if value is not None for item in ('--' + key.replace('_', '-'), value)]
        with self.patched():
            refuses(self, 'selected arm differs', lambda: self.tool.main(cli(arm='A0', out=str(self.fresh('cli-a0')))))
            with patch('sys.stderr', io.StringIO()):
                with self.assertRaises(SystemExit) as stop:
                    self.tool.main(cli(arm=None))
            self.assertEqual(stop.exception.code, 2)

    # -- inputs ------------------------------------------------------------------------------------------------------
    def test_refusals(self):
        root = Path(self.directory.name)
        for seed in (-1, 2 ** 32, True, 1.0, '7'):
            with self.subTest(seed=seed):
                refuses(self, 'uint32 seed', lambda: self.build(self.fresh(f'seed-{seed!r}'), seed=seed))
        with self.assertRaisesRegex(FileExistsError, 'fresh run directory'):
            self.build(self.fresh('first'), seed=1)
        refuses(self, 'declaration digest differs', lambda: self.build(self.fresh('wrong-digest'), declaration_sha256='0' * 64))
        edited = self.recipe.manifest()
        edited['model'] = dict(edited['model'], layers=6, expert_width=2048)   # a literal bank must keep 512x3
        deeper = record(root / 'literal-deeper.json', json.loads(run._json(edited)))
        refuses(self, 'literal banks require the original', lambda: self.build(
            self.fresh('literal-deeper'), declaration=deeper['path'], declaration_sha256=deeper['sha256']))
        edited['model'] = dict(edited['model'], layers=4, expert_width=512)
        unlisted = record(root / 'unlisted.json', json.loads(run._json(edited)))
        refuses(self, 'outside RUN_SHAPES', lambda: self.build(
            self.fresh('unlisted'), declaration=unlisted['path'], declaration_sha256=unlisted['sha256']))
        self.assertFalse(any(self.fresh(name).exists() and any(self.fresh(name).iterdir())
                             for name in ('wrong-digest', 'literal-deeper', 'unlisted')))

    def test_registered_documents_decode_strictly(self):
        root = Path(self.directory.name)
        blob = Path(self.declaration['path']).read_bytes()
        self.assertTrue(blob.startswith(b'{'))
        for label, raw in dict(repeated=b'{"run_id":"shadow",' + blob[1:], array=b'[' + blob + b']').items():
            path = root / f'strict-{label}.json'; path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            with self.subTest(label):
                pattern = 'repeats a JSON member' if label == 'repeated' else 'must be a JSON object'
                refuses(self, pattern, lambda: self.tool.registered_document(str(path), digest, 'declaration'))
                refuses(self, pattern, lambda: self.build(self.fresh(f'strict-{label}'), declaration=str(path),
                                                          declaration_sha256=digest))
        runtime_blob = Path(self.runtime['path']).read_bytes()
        raw = b'{"schema":"shadow",' + runtime_blob[1:]
        path = root / 'strict-runtime.json'; path.write_bytes(raw)
        refuses(self, 'repeats a JSON member', lambda: self.build(self.fresh('strict-runtime'), runtime=str(path),
                                                                  runtime_sha256=hashlib.sha256(raw).hexdigest()))

    def test_a_segmented_training_declaration_is_refused(self):
        root = Path(self.directory.name)
        document = self.recipe.manifest(); document['pool_sha256'] = 'e' * 64   # a material plan's digest
        segmented = record(root / 'segmented.json', json.loads(run._json(document)))
        refuses(self, 'segmented training declaration', lambda: self.build(
            self.fresh('segmented'), declaration=segmented['path'], declaration_sha256=segmented['sha256']))

    def test_the_start_up_recipe_check_is_enforced(self):
        from gpu_engine import v2_bench_trainer
        real = v2_bench_trainer.configurations

        def drifted(*args, **kwargs):
            model, loss, train, *rest = real(*args, **kwargs)
            return (model, loss, replace(train, seed=train.seed + 1), *rest)
        with patch.object(v2_bench_trainer, 'configurations', drifted):
            refuses(self, 'start-up configuration', lambda: self.build(self.fresh('drifted'), seed=3))

    # -- rules 7 and 8: the scoped public surface, classified explicitly -------------------------------------------
    def test_the_scoped_public_surface_is_classified_and_every_taker_refuses_malformed_input(self):
        """Every public callable of the builder module (functions, classes and callable instances, found with
        callable()), plus the scoped readers in v5_run, the profiler guard and v5_worker's declaration-key admission,
        is classified in TABLE: a taker, with the exact parameter names it takes caller-supplied input through and an
        adversary driver, or not a taker. Public callables the builder module merely imports are listed in IMPORTED
        with a reason. An unclassified public callable fails this test. So does a taker with no driver.

        Exempt, in words (not closed by this PR): generic V5ModelConfig and build_v5_model, which build research
        shapes outside any run declaration, and Plan.manifest() on a hand-corrupted configuration, an older API."""
        from gpu_engine import v2_profile_learner as profile
        tool = self.tool
        root = Path(self.directory.name)

        class Int(int):
            pass

        class Alias(str):
            def __ne__(self, other):
                return False

        carrier = dict(width=512, layers=6, attention_heads=8, expert_width=2048, value_hidden=(512, 512), value_bins=101,
                       dropout=.1)
        malformed_carriers = [NS(**{k: v for k, v in carrier.items() if k != name}) for name in run.RUN_SHAPE_FIELDS]
        for name in run.RUN_SHAPE_FIELDS:
            for value in (True, float(carrier[name]), Int(carrier[name]), str(carrier[name]), 0, None):
                malformed_carriers.append(NS(**dict(carrier, **{name: value})))

        def carriers(function, pattern):
            def drive():
                for bad in malformed_carriers:
                    with self.subTest(function=function.__name__, carrier=vars(bad)):
                        refuses(self, pattern, lambda: function(bad))
            return drive

        blob = Path(self.declaration['path']).read_bytes()
        repeated = root / 'surface-repeated.json'; repeated.write_bytes(b'{"run_id":"shadow",' + blob[1:])
        document_cases = {
            'declaration digest': (dict(declaration_sha256='0' * 64), 'digest differs'),
            'declaration repeated member': (dict(declaration=str(repeated), declaration_sha256=sha(repeated)), 'repeats a JSON member'),
            'declaration relative path': (dict(declaration='plan.json'), 'absolute declaration path'),
            'runtime digest': (dict(runtime_sha256='0' * 64), 'digest differs'),
            'arm str subclass': (dict(arm=Alias('B0')), 'explicit str arm'),
            'arm non-str': (dict(arm=b'B0'), 'explicit str arm'),
        }
        build_cases = dict(document_cases, **{
            'seed bool': (dict(seed=True), 'uint32 seed'),
            'commit label malformed': (dict(source_commit='C' * 40), 'commit label must be 40 lowercase hex'),
            'archive digest': (dict(source_archive_sha256='0' * 64), 'archive digest differs'),
            'archive relative path': (dict(source_archive='source.tgz'), 'absolute producer source archive'),
        })

        def drive_build():
            for label, (changes, pattern) in build_cases.items():
                with self.subTest(build=label):
                    refuses(self, pattern, lambda: self.build(self.fresh(f'surface-{len(label)}-{hash(label) & 0xffff}'), **changes))

        def drive_declared_plan():
            arguments = dict(declaration=self.declaration['path'], declaration_sha256=self.declaration['sha256'],
                             runtime=self.runtime['path'], runtime_sha256=self.runtime['sha256'], arm='B0')
            for label, (changes, pattern) in document_cases.items():
                with self.subTest(declared_plan=label), self.patched():
                    refuses(self, pattern, lambda: tool.declared_plan(**dict(arguments, **changes)))

        def drive_registered_document():
            for label, (path, digest, pattern) in {
                    'digest': (self.declaration['path'], '0' * 64, 'digest differs'),
                    'repeated member': (str(repeated), sha(repeated), 'repeats a JSON member'),
                    'relative path': ('plan.json', self.declaration['sha256'], 'absolute declaration path'),
                    'malformed digest': (self.declaration['path'], 'A' * 64, '64 lowercase hex')}.items():
                with self.subTest(registered_document=label):
                    refuses(self, pattern, lambda: tool.registered_document(path, digest, 'declaration'))

        def drive_verify_source():
            for label, (changes, pattern) in {
                    'digest': (dict(archive_sha256='0' * 64), 'archive digest differs'),
                    'malformed digest': (dict(archive_sha256='A' * 64), '64 lowercase hex'),
                    'relative path': (dict(archive='source.tgz'), 'absolute producer source archive')}.items():
                with self.subTest(verify_source=label):
                    refuses(self, pattern, lambda: tool.verify_source(**dict(dict(
                        archive=self.source['source_archive'], archive_sha256=self.source['source_archive_sha256']), **changes)))

        def drive_main():
            argv = lambda **changes: [item for key, value in dict(dict(
                declaration=self.declaration['path'], declaration_sha256=self.declaration['sha256'], runtime=self.runtime['path'],
                runtime_sha256=self.runtime['sha256'], arm='B0', seed=str(SEED), source_commit=COMMIT,
                source_archive=self.source['source_archive'], source_archive_sha256=self.source['source_archive_sha256'],
                out=str(self.fresh('surface-cli'))), **changes).items() for item in ('--' + key.replace('_', '-'), value)]
            with self.patched():
                refuses(self, 'selected arm differs', lambda: tool.main(argv(arm='A0')))
                refuses(self, 'archive digest differs', lambda: tool.main(argv(source_archive_sha256='0' * 64)))
                refuses(self, 'commit label must be 40 lowercase hex', lambda: tool.main(argv(source_commit='HEAD')))

        def drive_load_inputs():
            with tempfile.TemporaryDirectory() as directory:
                fixture_root = Path(directory)
                recipe, contract, _, runtime, _ = worker_tests.WorkerTests.fixture(None, fixture_root)
                for label, model in dict(omitted={k: v for k, v in recipe.manifest()['model'].items() if k != 'layers'},
                                         extra=dict(recipe.manifest()['model'], depth=2),
                                         non_object=sorted(recipe.manifest()['model'].items())).items():
                    document = recipe.manifest(); document['model'] = model
                    declared = record(fixture_root / f'{label}.json', json.loads(run._json(document)))
                    with self.subTest(load_inputs=label):
                        with patch.object(ActorContract, 'champion', return_value=contract), patch.object(phase, 'GAMES_PER_ARM', 4):
                            refuses(self, 'declared model', lambda: v5_worker.load_inputs(
                                declaration=declared['path'], expected_declaration_sha256=declared['sha256'],
                                runtime=runtime['path'], expected_runtime_sha256=runtime['sha256'], arm='B0', enable_v5=True))

        TABLE = {
            (tool, 'registered_document'): ('taker', ['path', 'sha256', 'what'], drive_registered_document),
            (tool, 'verify_source'): ('taker', ['archive', 'archive_sha256'], drive_verify_source),
            (tool, 'declared_plan'): ('taker', ['declaration', 'declaration_sha256', 'runtime', 'runtime_sha256', 'arm'],
                                      drive_declared_plan),
            (tool, 'build'): ('taker', ['declaration', 'declaration_sha256', 'runtime', 'runtime_sha256', 'arm', 'seed',
                                        'source_commit', 'source_archive', 'source_archive_sha256', 'out'], drive_build),
            (tool, 'main'): ('taker', ['argv'], drive_main),
            (run, 'run_shape'): ('taker', ['model'], carriers(run.run_shape, 'model shape')),
            (run, 'declared_run_shape'): ('taker', ['model'], carriers(run.declared_run_shape, 'model shape')),
            (run, 'checked_run_shapes'): ('not a taker', [], None),
            (profile, 'check_profile_model'): ('taker', ['model'], carriers(profile.check_profile_model, 'declared run shape')),
            (v5_worker, 'load_inputs'): ('taker', ['declaration', 'expected_declaration_sha256', 'runtime',
                                                   'expected_runtime_sha256', 'arm', 'enable_v5', 'material',
                                                   'require_engine_mechanics'], drive_load_inputs),
        }
        IMPORTED = {'asdict': 'dataclasses.asdict, imported to serialise the snapshot',
                    'Path': 'pathlib.Path, imported for file paths'}
        public = {name for name, value in vars(tool).items() if not name.startswith('_') and callable(value)}
        owned = {name for module, name in TABLE if module is tool}
        self.assertEqual(public, owned | set(IMPORTED), 'an unclassified public callable in the builder module')
        self.assertFalse(owned & set(IMPORTED))
        for (module, name), (kind, parameters, driver) in TABLE.items():
            with self.subTest(callable=name):
                self.assertIn(kind, ('taker', 'not a taker'))
                self.assertEqual(list(inspect.signature(getattr(module, name)).parameters), parameters)
                if kind == 'taker':
                    self.assertIsNotNone(driver, f'{name} is a taker with no adversary driver')
                else:
                    self.assertEqual((parameters, driver), ([], None))
        for (module, name), (kind, parameters, driver) in TABLE.items():
            if kind == 'taker':
                driver()


class ProducerSourceTests(unittest.TestCase):
    """verify_source on its own (no build): the files this process imported against a source archive."""
    @classmethod
    def setUpClass(cls):
        import build_v2_scratch_initializer as tool
        cls.tool = tool
        cls.directory = tempfile.TemporaryDirectory()
        cls.files = source_files(tree_root())
        cls.source = write_archive(Path(cls.directory.name) / 'source.tgz', cls.files)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def path(self, name):
        return Path(self.directory.name) / name

    def verify(self, source=None):
        source = source or self.source
        return self.tool.verify_source(archive=source['source_archive'], archive_sha256=source['source_archive_sha256'])

    def fixture_tree(self, name):
        """A copy of the executing sources on disk, laid out like a checkout, and _imported_sources pointing at it."""
        tree = self.path(name)
        for relative, blob in self.files.items():
            target = tree / relative; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(blob)
        roots = {'src/pokezero': tree / 'src/pokezero', 'gpu_engine': tree / 'gpu_engine'}
        return tree, patch.object(self.tool, '_imported_sources', return_value=(roots, tree / 'scripts/build_v2_scratch_initializer.py'))

    def test_the_imported_files_equal_the_archive(self):
        self.assertEqual(accepts(self, self.verify), len(self.files))
        roots, builder = self.tool._imported_sources()
        import gpu_engine
        import pokezero
        self.assertEqual(roots, {'src/pokezero': Path(pokezero.__file__).parent, 'gpu_engine': Path(gpu_engine.__file__).parent})
        self.assertEqual(builder, Path(self.tool.__file__))
        # The roots follow the imported module objects, wherever they were imported from.
        tree, _ = self.fixture_tree('imported-elsewhere')
        with patch.object(pokezero, '__file__', str(tree / 'src/pokezero/__init__.py')), \
                patch.object(gpu_engine, '__file__', str(tree / 'gpu_engine/__init__.py')):
            self.assertEqual(self.tool._imported_sources()[0],
                             {'src/pokezero': tree / 'src/pokezero', 'gpu_engine': tree / 'gpu_engine'})
        # The archive claim on a fixture tree: archived, then one file altered after archiving.
        tree, imported = self.fixture_tree('altered-after-archiving')
        with imported:
            self.assertEqual(accepts(self, self.verify), len(self.files))
            (tree / 'gpu_engine/v2_fused.py').write_bytes(self.files['gpu_engine/v2_fused.py'] + b'\n# altered\n')
            refuses(self, 'differs from the producer source archive', self.verify)

    def test_archive_content_refusals(self):
        refuses(self, 'archive digest differs', lambda: self.verify(dict(self.source, source_archive_sha256='0' * 64)))
        for label, files in {
            'a source file altered under a retained digest': dict(self.files, **{'src/pokezero/v5_run.py': self.files['src/pokezero/v5_run.py'] + b'\n# x\n'}),
            'the builder altered': dict(self.files, **{'scripts/build_v2_scratch_initializer.py': b'# another builder\n'}),
            'the builder missing': {k: v for k, v in self.files.items() if not k.startswith('scripts/')},
            'a package file missing': {k: v for k, v in self.files.items() if k != 'gpu_engine/v2_fused.py'},
            'an extra package file': dict(self.files, **{'gpu_engine/extra_module.py': b'x = 1\n'}),
        }.items():
            with self.subTest(label):
                altered = write_archive(self.path(f'content-{len(label)}-{hash(label) & 0xffff}.tgz'), files)
                refuses(self, 'differs from the producer source archive', lambda: self.verify(altered))

    def test_archive_structure_refusals(self):
        def member(name, kind=tarfile.REGTYPE, blob=b'x = 1\n', target=''):
            info = tarfile.TarInfo(name); info.type = kind; info.mtime = 0; info.linkname = target
            info.size = len(blob) if kind == tarfile.REGTYPE else 0
            return info, (blob if kind == tarfile.REGTYPE else None)
        retained = 'gpu_engine/v2_fused.py'
        others = {k: v for k, v in self.files.items() if k != retained}
        cases = {
            'an absolute member path': (self.files, [member('/gpu_engine/absolute.py')], 'not canonical'),
            'a parent-directory member path': (self.files, [member('gpu_engine/../escape.py')], 'not canonical'),
            'a backslash member path': (self.files, [member('gpu_engine\\\\back.py')], 'not canonical'),
            'a non-normalised member path': (self.files, [member('gpu_engine//double.py')], 'not canonical'),
            'a dot-prefixed member path': (self.files, [member('./gpu_engine/dot.py')], 'not canonical'),
            'a repeated member': (self.files, [member(retained, blob=self.files[retained])], 'repeats a member'),
            'a symlink member': (others, [member(retained, tarfile.SYMTYPE, target='v2_distributed.py')], 'not a regular file or directory'),
            'a hardlink member': (others, [member(retained, tarfile.LNKTYPE, target='gpu_engine/v2_distributed.py')], 'not a regular file or directory'),
            'a device member': (self.files, [member('gpu_engine/device', tarfile.CHRTYPE)], 'not a regular file or directory'),
            'a fifo member': (self.files, [member('src/pokezero/pipe', tarfile.FIFOTYPE)], 'not a regular file or directory'),
            'a symlinked package root': ({k: v for k, v in self.files.items() if not k.startswith('gpu_engine/')},
                                         [member('gpu_engine', tarfile.SYMTYPE, target='src/pokezero')], 'not a regular file or directory'),
        }
        for label, (files, extra, pattern) in cases.items():
            with self.subTest(label):
                malformed = write_archive(self.path(f'structure-{len(label)}-{hash(label) & 0xffff}.tgz'), files, extra)
                refuses(self, pattern, lambda: self.verify(malformed))
        # Directory entries are allowed, as directories.
        directories = [member(name, tarfile.DIRTYPE) for name in ('src/', 'src/pokezero/', 'gpu_engine/', 'scripts/')]
        with_directories = write_archive(self.path('directories.tgz'), self.files, directories)
        self.assertEqual(accepts(self, lambda: self.verify(with_directories)), len(self.files))

    def test_executing_trees_hold_no_symlinks(self):
        cases = {}
        tree, imported = self.fixture_tree('symlinked-file')
        (tree / 'gpu_engine/alias.py').symlink_to('v2_fused.py')
        cases['a symlinked file'] = (imported, 'symlink')
        tree, imported = self.fixture_tree('symlinked-directory')
        (tree / 'gpu_engine/linked').symlink_to(tree / 'src/pokezero', target_is_directory=True)
        cases['a symlinked subdirectory'] = (imported, 'symlink')
        tree, _ = self.fixture_tree('symlinked-builder')
        builder = tree / 'scripts/build_v2_scratch_initializer.py'; real = tree / 'scripts/real_builder.py'
        builder.rename(real); builder.symlink_to(real.name)
        roots = {'src/pokezero': tree / 'src/pokezero', 'gpu_engine': tree / 'gpu_engine'}
        cases['a symlinked builder'] = (patch.object(self.tool, '_imported_sources', return_value=(roots, builder)), 'builder file is not a regular file')
        tree, _ = self.fixture_tree('symlinked-root')
        (tree / 'gpu_engine').rename(tree / 'gpu_engine_real'); (tree / 'gpu_engine').symlink_to('gpu_engine_real', target_is_directory=True)
        roots = {'src/pokezero': tree / 'src/pokezero', 'gpu_engine': tree / 'gpu_engine'}
        cases['a symlinked package root'] = (patch.object(self.tool, '_imported_sources', return_value=(roots, tree / 'scripts/build_v2_scratch_initializer.py')),
                                             'not a plain directory')
        for label, (imported, pattern) in cases.items():
            with self.subTest(label), imported:
                refuses(self, pattern, self.verify)

    def test_the_archive_is_read_once_and_parsed_from_that_snapshot(self):
        archive = self.source['source_archive']
        real_read, real_open = Path.read_bytes, tarfile.open
        reads, opens = [], []

        def read_bytes(path):
            if str(path) == archive:
                reads.append(str(path))
            return real_read(path)

        def spy(*args, **kwargs):
            opens.append((args, sorted(kwargs)))
            return real_open(*args, **kwargs)
        with patch.object(Path, 'read_bytes', autospec=True, side_effect=read_bytes), \
                patch.object(self.tool.tarfile, 'open', side_effect=spy):
            accepts(self, self.verify)
        self.assertEqual(reads, [archive], 'the supplied archive must be read exactly once')
        self.assertEqual(opens, [((), ['fileobj', 'mode'])])

    def test_cache_directories_are_traversed(self):
        tree, imported = self.fixture_tree('cache-directory-extra')
        (tree / 'gpu_engine/__pycache__').mkdir(exist_ok=True)
        (tree / 'gpu_engine/__pycache__/extra.py').write_bytes(b'x = 1\n')
        with imported:
            refuses(self, 'differs from the producer source archive', self.verify)
        tree, imported = self.fixture_tree('cache-directory-symlink')
        (tree / 'src/pokezero/__pycache__').mkdir(exist_ok=True)
        (tree / 'src/pokezero/__pycache__/link').symlink_to(tree / 'gpu_engine')
        with imported:
            refuses(self, 'symlink', self.verify)
        tree, imported = self.fixture_tree('cache-directory-bytecode')
        (tree / 'gpu_engine/__pycache__').mkdir(exist_ok=True)
        (tree / 'gpu_engine/__pycache__/v2_fused.cpython-313.pyc').write_bytes(b'not hashed')
        with imported:
            self.assertEqual(accepts(self, self.verify), len(self.files))

    def test_an_enumeration_failure_refuses(self):
        tree, imported = self.fixture_tree('unreadable-subtree')
        failing = str(tree / 'gpu_engine')
        real = self.tool.os.scandir

        def scandir(path='.'):
            if str(path) == failing:
                raise PermissionError(13, 'injected enumeration failure', failing)
            return real(path)
        with imported, patch.object(self.tool.os, 'scandir', side_effect=scandir):
            refuses(self, 'could not be enumerated', self.verify)

if __name__ == '__main__':
    unittest.main()
