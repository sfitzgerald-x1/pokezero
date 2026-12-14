"""scripts/build_v2_scratch_initializer.py: deterministic builds, and the run root the fused learner binds.

Builds a real 512x3 initializer on the CPU from the worker test fixture's declaration and runtime (tiny category
vocabulary), twice, and reads it back through the fused learner's own start-up path."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from pokezero import v5_phasec as phase, v5_run as run
from pokezero.live_protocol_actor import ActorContract
from test_v5_worker import WorkerTests, record


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipIf(torch is None, 'requires Torch')
class ScratchInitializerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import build_v2_scratch_initializer as tool
        cls.tool = tool
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.recipe, cls.contract, cls.declaration, cls.runtime, _ = WorkerTests.fixture(None, root)
        cls.results = [cls.build(root / name, seed=2_000_000_000) for name in ('first', 'second')]

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def patched(cls):
        stack = ExitStack()
        stack.enter_context(patch.object(ActorContract, 'champion', return_value=cls.contract))
        stack.enter_context(patch.object(phase, 'GAMES_PER_ARM', 4))
        return stack

    @classmethod
    def build(cls, out, *, seed, declaration=None, arm='B0'):
        declaration = declaration or cls.declaration
        with cls.patched():
            return cls.tool.build(declaration=declaration['path'], declaration_sha256=declaration['sha256'],
                                  runtime=cls.runtime['path'], runtime_sha256=cls.runtime['sha256'], arm=arm,
                                  seed=seed, out=out)

    def test_two_builds_are_byte_identical(self):
        first, second = self.results
        root = Path(self.directory.name)
        self.assertEqual(sha(root / 'first' / self.tool.CHECKPOINT), sha(root / 'second' / self.tool.CHECKPOINT))
        self.assertEqual(first['checkpoint_sha256'], second['checkpoint_sha256'])
        self.assertEqual(first['snapshot']['archive_sha256'], second['snapshot']['archive_sha256'])
        self.assertEqual(sha(root / 'first' / first['snapshot']['archive']), sha(root / 'second' / second['snapshot']['archive']))
        self.assertEqual(sha(root / 'first' / 'declaration.json'), sha(root / 'second' / 'declaration.json'))
        # Only the actor archive's file name (a fresh UUID per build) differs.
        strip = lambda r: dict(r, snapshot={k: v for k, v in r['snapshot'].items() if k != 'archive'})
        self.assertEqual(strip(first), strip(second))
        self.assertNotEqual(first['snapshot']['archive'], second['snapshot']['archive'])

    def test_result_names_the_declared_shape_and_vocabulary(self):
        result = self.results[0]
        self.assertEqual(result['schema'], self.tool.RESULT_SCHEMA)
        self.assertEqual(result['shape'], dict(width=512, layers=3, attention_heads=8, expert_width=512))
        self.assertEqual(result['category_vocab_size'], self.recipe.model.categorical_vocab_size)
        self.assertEqual(result['model_sha256'], run._sha(self.recipe.model.metadata()))
        self.assertEqual((result['declaration_sha256'], result['runtime_sha256'], result['arm'], result['seed']),
                         (self.declaration['sha256'], self.runtime['sha256'], 'B0', 2_000_000_000))
        on_disk = json.loads((Path(self.directory.name) / 'first' / 'result.json').read_text())
        self.assertEqual(on_disk, result)

    def test_the_fused_learner_binds_the_digest_the_result_names(self):
        """gpu_engine.v2_fused's scratch start: the one initial SNAPSHOT, its model binding, the fixed-startup anchor, the
        original-initializer proof, and load_scratch_weights into a fresh runtime."""
        from gpu_engine import v2_fused
        from pokezero import checkpoint_self_moves as encoding, v2_trainer as v2t
        from pokezero.v2_fused_state import FIXED_ROLE_FP32
        result = self.results[0]; out = Path(self.directory.name) / 'first'
        _, _, events = encoding.verified_run(out)
        initial = [e['payload'] for e in events if e['kind'] == 'SNAPSHOT' and e['payload']['iteration'] == -1]
        self.assertEqual(len(initial), 1)
        first = run.Snapshot(**initial[0])
        self.assertEqual(first.model_sha256, run._sha(self.recipe.model.metadata()))
        self.assertEqual(first.checkpoint_sha256, result['checkpoint_sha256'])
        self.assertEqual(first.checkpoint_sha256, sha(out / self.tool.CHECKPOINT))
        anchored = NS(fixed_token_startup=True, learner_token_backward=[FIXED_ROLE_FP32, result['checkpoint_sha256']])
        v2_fused.check_fixed_startup_anchor(anchored, first)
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
        other = self.build(Path(self.directory.name) / 'other-seed', seed=2_000_000_001)
        self.assertNotEqual(other['checkpoint_sha256'], self.results[0]['checkpoint_sha256'])
        self.assertEqual(other['model_sha256'], self.results[0]['model_sha256'])

    def test_refusals(self):
        root = Path(self.directory.name)
        for seed in (-1, 2 ** 32, True, 1.0, '7'):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, 'uint32 seed'):
                    self.build(root / f'seed-{seed!r}', seed=seed)
        with self.assertRaises(FileExistsError):
            self.build(root / 'first', seed=1)
        wrong = dict(self.declaration, sha256='0' * 64)
        with self.assertRaisesRegex(ValueError, 'digest differs'):
            self.build(root / 'wrong-digest', seed=1, declaration=wrong)
        edited = self.recipe.manifest()
        edited['model'] = dict(edited['model'], layers=6, expert_width=2048)   # a literal bank must keep 512x3
        with self.assertRaisesRegex(ValueError, 'literal banks require the original'):
            self.build(root / 'literal-deeper', seed=1, declaration=record(root / 'literal-deeper.json',
                                                                           json.loads(run._json(edited))))
        edited['model'] = dict(edited['model'], layers=4, expert_width=512)
        with self.assertRaisesRegex(ValueError, 'outside RUN_SHAPES'):
            self.build(root / 'unlisted', seed=1, declaration=record(root / 'unlisted.json', json.loads(run._json(edited))))
        self.assertFalse(any((root / name).exists() and any((root / name).iterdir())
                             for name in ('wrong-digest', 'literal-deeper', 'unlisted')))

    def test_the_start_up_recipe_check_is_enforced(self):
        root = Path(self.directory.name)
        from gpu_engine import v2_bench_trainer
        real = v2_bench_trainer.configurations

        def drifted(*args, **kwargs):
            model, loss, train, *rest = real(*args, **kwargs)
            return (model, loss, replace(train, seed=train.seed + 1), *rest)
        with patch.object(v2_bench_trainer, 'configurations', drifted):
            with self.assertRaisesRegex(ValueError, 'start-up configuration'):
                self.build(root / 'drifted', seed=3)


if __name__ == '__main__':
    unittest.main()
