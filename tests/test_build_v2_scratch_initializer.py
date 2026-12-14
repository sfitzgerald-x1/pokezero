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
import os
from pathlib import Path
import subprocess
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
PRODUCER_KEYS = ['builder_sha256', 'commit', 'commit_verified_by', 'not_covered', 'source_archive_sha256']
INPUT_KEYS = ['declaration_file_sha256', 'runtime_declared_source_commit', 'runtime_file_sha256', 'store_declaration_sha256']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_root():
    return Path(__file__).resolve().parents[1]


def source_files(root):
    """The files the producer source check compares: every .py under src/pokezero and gpu_engine, and the builder."""
    files = {}
    for package in ('src/pokezero', 'gpu_engine'):
        for path in sorted((root / package).rglob('*.py')):
            if '__pycache__' not in path.parts:
                files[path.relative_to(root).as_posix()] = path.read_bytes()
    files['scripts/build_v2_scratch_initializer.py'] = (root / 'scripts/build_v2_scratch_initializer.py').read_bytes()
    return files


def write_archive(path, files):
    with tarfile.open(path, 'w:gz') as bundle:
        for name, blob in sorted(files.items()):
            info = tarfile.TarInfo(name); info.size = len(blob); info.mtime = 0
            bundle.addfile(info, io.BytesIO(blob))
    return dict(source_archive=str(path), source_archive_sha256=sha(path))


def no_git(*args, **kwargs):
    return subprocess.CompletedProcess(args[0], 128, '', 'fatal: not a git repository')


def fake_git(head, status=''):
    def run_(command, **kwargs):
        if command[-2:] == ['rev-parse', 'HEAD']:
            return subprocess.CompletedProcess(command, 0, head + '\n', '')
        return subprocess.CompletedProcess(command, 0, status, '')
    return run_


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
    def patched(cls, git=no_git, commit=COMMIT):
        """The fixture's contract, and by default the launcher branch: no git tree, the launcher-declared commit."""
        stack = ExitStack()
        stack.enter_context(patch.object(ActorContract, 'champion', return_value=cls.contract))
        stack.enter_context(patch.object(phase, 'GAMES_PER_ARM', 4))
        stack.enter_context(patch.object(cls.tool.subprocess, 'run', side_effect=git))
        stack.enter_context(patch.dict(os.environ, {'V2_SOURCE_COMMIT': commit}))
        return stack

    @classmethod
    def arguments(cls, out, **changes):
        return dict(dict(declaration=cls.declaration['path'], declaration_sha256=cls.declaration['sha256'],
                         runtime=cls.runtime['path'], runtime_sha256=cls.runtime['sha256'], arm='B0', seed=SEED,
                         source_commit=COMMIT, out=out, **cls.source), **changes)

    @classmethod
    def build(cls, out, *, git=no_git, environment_commit=COMMIT, **changes):
        with cls.patched(git, environment_commit):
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
        self.assertEqual(result['schema'], 'pokezero.v2_scratch_initializer.v2')
        self.assertEqual(result['producer'], dict(commit=COMMIT, commit_verified_by='launcher-declared',
                                                  source_archive_sha256=self.source['source_archive_sha256'],
                                                  builder_sha256=sha(Path(self.tool.__file__)),
                                                  not_covered='non-.py data files, the Python interpreter and the installed packages'))
        self.assertEqual(result['producer']['builder_sha256'],
                         hashlib.sha256(self.files['scripts/build_v2_scratch_initializer.py']).hexdigest())
        # Both declaration digests, named apart: the input file's and the Store's canonical one.
        canonical = run._sha(json.loads((out / 'declaration.json').read_bytes()))
        self.assertEqual(result['inputs'], dict(declaration_file_sha256=self.declaration['sha256'],
                                                runtime_file_sha256=self.runtime['sha256'],
                                                store_declaration_sha256=canonical,
                                                runtime_declared_source_commit=self.runtime_document['source_commit']))
        self.assertNotEqual(canonical, self.declaration['sha256'])
        self.assertNotEqual(result['inputs']['runtime_declared_source_commit'], result['producer']['commit'])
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
                                      checkpoint_sha256=first.checkpoint_sha256)
        saved = torch.load(out / self.tool.CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
        loaded = runtime.model.state_dict()
        self.assertEqual(sorted(saved), sorted(loaded))
        self.assertTrue(all(torch.equal(saved[k], loaded[k]) for k in saved))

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
        """Every public callable of the builder module, plus the scoped readers in v5_run, the profiler guard and
        v5_worker's declaration-key admission, is classified here: a taker (with the exact parameter names it takes
        caller-supplied records through) or not a taker. An unclassified public callable fails this test.

        Exempt, in words (not closed by this PR): generic V5ModelConfig and build_v5_model, which build research
        shapes outside any run declaration, and Plan.manifest() on a hand-corrupted configuration, an older API."""
        from gpu_engine import v2_profile_learner as profile
        tool = self.tool
        builder = {name for name, value in vars(tool).items()
                   if not name.startswith('_') and inspect.isfunction(value) and value.__module__ == tool.__name__}
        table = {
            (tool, 'registered_document'): ('taker', ['path', 'sha256', 'what']),
            (tool, 'verify_source'): ('taker', ['commit', 'archive', 'archive_sha256']),
            (tool, 'declared_plan'): ('taker', ['declaration', 'declaration_sha256', 'runtime', 'runtime_sha256', 'arm']),
            (tool, 'build'): ('taker', ['declaration', 'declaration_sha256', 'runtime', 'runtime_sha256', 'arm', 'seed',
                                        'source_commit', 'source_archive', 'source_archive_sha256', 'out']),
            (tool, 'main'): ('taker', ['argv']),
            (run, 'run_shape'): ('taker', ['model']),
            (run, 'declared_run_shape'): ('taker', ['model']),
            (run, 'checked_run_shapes'): ('not a taker', []),
            (profile, 'check_profile_model'): ('taker', ['model']),
            (v5_worker, 'load_inputs'): ('taker', ['declaration', 'expected_declaration_sha256', 'runtime',
                                                   'expected_runtime_sha256', 'arm', 'enable_v5', 'material']),
        }
        self.assertEqual({name for module, name in table if module is tool}, builder,
                         'an unclassified public callable in the builder module')
        for (module, name), (kind, parameters) in table.items():
            with self.subTest(callable=name):
                self.assertEqual(list(inspect.signature(getattr(module, name)).parameters), parameters)

        class Int(int):
            pass

        carrier = dict(width=512, layers=6, attention_heads=8, expert_width=2048, value_hidden=(512, 512), value_bins=101,
                       dropout=.1)
        malformed_carriers = [NS(**{k: v for k, v in carrier.items() if k != name}) for name in ('width', 'layers', 'attention_heads', 'expert_width')]
        for name in ('width', 'layers', 'attention_heads', 'expert_width'):
            for value in (True, float(carrier[name]), Int(carrier[name]), str(carrier[name]), 0, None):
                malformed_carriers.append(NS(**dict(carrier, **{name: value})))
        for function, pattern in ((run.run_shape, 'model shape'), (run.declared_run_shape, 'model shape'),
                                  (profile.check_profile_model, 'declared run shape')):
            for bad in malformed_carriers:
                with self.subTest(function=function.__name__, carrier=vars(bad)):
                    refuses(self, pattern, lambda: function(bad))
        # Builder takers: each caller-supplied input altered under otherwise valid arguments.
        root = Path(self.directory.name)
        blob = Path(self.declaration['path']).read_bytes()
        repeated = root / 'surface-repeated.json'; repeated.write_bytes(b'{"run_id":"shadow",' + blob[1:])

        class Alias(str):
            def __ne__(self, other):
                return False
        builder_cases = {
            'declaration digest': (dict(declaration_sha256='0' * 64), 'digest differs'),
            'declaration repeated member': (dict(declaration=str(repeated), declaration_sha256=sha(repeated)), 'repeats a JSON member'),
            'declaration relative path': (dict(declaration='plan.json'), 'absolute declaration path'),
            'runtime digest': (dict(runtime_sha256='0' * 64), 'digest differs'),
            'arm str subclass': (dict(arm=Alias('B0')), 'explicit str arm'),
            'arm non-str': (dict(arm=b'B0'), 'explicit str arm'),
            'seed bool': (dict(seed=True), 'uint32 seed'),
            'commit malformed': (dict(source_commit='C' * 40), '40 lowercase hex'),
            'archive digest': (dict(source_archive_sha256='0' * 64), 'archive digest differs'),
        }
        for label, (changes, pattern) in builder_cases.items():
            with self.subTest(builder=label):
                refuses(self, pattern, lambda: self.build(self.fresh(f'surface-{len(label)}-{hash(label) & 0xffff}'), **changes))
        for label, (changes, pattern) in builder_cases.items():
            plan_changes = {k: v for k, v in changes.items() if k in table[(tool, 'declared_plan')][1]}
            if plan_changes:
                with self.subTest(declared_plan=label):
                    arguments = dict(declaration=self.declaration['path'], declaration_sha256=self.declaration['sha256'],
                                     runtime=self.runtime['path'], runtime_sha256=self.runtime['sha256'], arm='B0')
                    with self.patched():
                        refuses(self, pattern, lambda: tool.declared_plan(**dict(arguments, **plan_changes)))
        # v5_worker's declaration-key admission, through its public loader.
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


class ProducerSourceTests(unittest.TestCase):
    """verify_source on its own (no build): the executing tree against a source archive."""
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

    # -- B1: producer source ---------------------------------------------------------------------------------------
    def test_the_producer_source_check(self):
        root = Path(self.directory.name)
        verify = lambda **kw: self.tool.verify_source(**dict(dict(commit=COMMIT, archive=self.source['source_archive'],
                                                                  archive_sha256=self.source['source_archive_sha256']), **kw))
        # The git branch: HEAD read, the three paths clean.
        with patch.object(self.tool.subprocess, 'run', side_effect=fake_git(COMMIT)):
            self.assertEqual(accepts(self, verify), 'git')
        with patch.object(self.tool.subprocess, 'run', side_effect=fake_git('d' * 40)):
            refuses(self, 'differs from the clean executing tree', verify)
        # A dirty tree refuses; it never falls through to the launcher-declared commit.
        with patch.object(self.tool.subprocess, 'run', side_effect=fake_git(COMMIT, ' M src/pokezero/v5_run.py\n')), \
                patch.dict(os.environ, {'V2_SOURCE_COMMIT': COMMIT}):
            refuses(self, 'differs from the clean executing tree', verify)
        # The launcher branch: no git tree; the commit is the launcher's label, the archive check is the verification.
        with patch.object(self.tool.subprocess, 'run', side_effect=no_git), patch.dict(os.environ, {'V2_SOURCE_COMMIT': COMMIT}):
            self.assertEqual(accepts(self, verify), 'launcher-declared')
            refuses(self, 'launcher-recorded source', lambda: verify(commit='d' * 40))
        with patch.object(self.tool.subprocess, 'run', side_effect=no_git), patch.dict(os.environ, {}, clear=True):
            refuses(self, 'launcher-recorded source', verify)
        with patch.object(self.tool.subprocess, 'run', side_effect=no_git), patch.dict(os.environ, {'V2_SOURCE_COMMIT': COMMIT}):
            refuses(self, 'archive digest differs', lambda: verify(archive_sha256='0' * 64))
            for label, files in {
                'a source file altered under a retained digest': dict(self.files, **{'src/pokezero/v5_run.py': self.files['src/pokezero/v5_run.py'] + b'\n# x\n'}),
                'the builder altered': dict(self.files, **{'scripts/build_v2_scratch_initializer.py': b'# another builder\n'}),
                'the builder missing': {k: v for k, v in self.files.items() if not k.startswith('scripts/')},
                'a package file missing': {k: v for k, v in self.files.items() if k != 'gpu_engine/v2_fused.py'},
                'an extra package file': dict(self.files, **{'gpu_engine/extra_module.py': b'x = 1\n'}),
            }.items():
                with self.subTest(label):
                    altered = write_archive(root / f'archive-{len(label)}-{hash(label) & 0xffff}.tgz', files)
                    refuses(self, 'differs from the producer source archive',
                            lambda: verify(archive=altered['source_archive'], archive_sha256=altered['source_archive_sha256']))
            for bad, pattern in ((('commit', 'C' * 40), '40 lowercase hex'), (('commit', COMMIT[:39]), '40 lowercase hex'),
                                 (('archive', 'relative.tgz'), 'absolute producer source archive'),
                                 (('archive_sha256', 'A' * 64), '64 lowercase hex')):
                with self.subTest(bad=bad):
                    refuses(self, pattern, lambda: verify(**dict([bad])))

    def test_the_real_executing_tree_verifies_by_git(self):
        root = tree_root()
        git = lambda *a: subprocess.run(['git', '-C', str(root), *a], capture_output=True, text=True)
        head = git('rev-parse', 'HEAD')
        dirty = git('status', '--porcelain', '--', 'src/pokezero', 'gpu_engine', 'scripts/build_v2_scratch_initializer.py')
        if head.returncode or dirty.stdout.strip():
            self.skipTest('needs a clean git checkout of the executing tree')
        self.assertEqual(accepts(self, lambda: self.tool.verify_source(
            commit=head.stdout.strip(), archive=self.source['source_archive'],
            archive_sha256=self.source['source_archive_sha256'])), 'git')


if __name__ == '__main__':
    unittest.main()
