"""Pin separation between ENGINE_MECHANICS_REVISION (24c80eef) and ActorContract.champion() (f76228a1).

Guards:
1. Two distinct named string constants:
   - gpu_engine.mechanics_pin.ENGINE_MECHANICS_REVISION (24c80eef, dependency-free)
   - pokezero.live_protocol_actor.CHAMPION_SHOWDOWN_REVISION / ActorContract.champion().showdown_revision (f76228a1)
   and engine-side literal sites (engine_public_events.SHOWDOWN, engine_request_source.SHOWDOWN,
   request_source_rules.cjs PIN) all agree with ENGINE_MECHANICS_REVISION.
2. Both directions refuse at startup against real Showdown checkouts (no skips; missing checkout fails):
   - ActorContract.champion() (April) refuses a December (24c80eef, POKEZERO_ENGINE_SHOWDOWN_ROOT) checkout
     in _require_source and PythonBackend;
   - a contract declaring December mechanics (ENGINE_MECHANICS_REVISION, with the set source that goes with it,
     sets-24c80eef: main's actor contract admits 24c80eef only declared) refuses an April (f76228a1,
     POKEZERO_SHOWDOWN_ROOT) checkout in _require_source and in its declared Python reader's checkout verification.
3. Missing or unbuilt POKEZERO_ENGINE_SHOWDOWN_ROOT fails closed instead of skipping.
"""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from _showdown_root import (
    ENGINE_SHOWDOWN_ROOT_ENV,
    engine_showdown_root,
    showdown_root,
)
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import v5_contract
from pokezero.category_vocab import build_category_vocabulary
from pokezero.live_protocol_actor import (
    CHAMPION_SHOWDOWN_REVISION,
    ActorContract,
    PythonBackend,
    _vocab_sha,
)
from pokezero.live_protocol_runtime import _require_source
from pokezero.local_showdown import LocalShowdownConfig
from pokezero.observation import ObservationFeatureMasks
from pokezero.randbat import load_gen3_randbat_source_cached

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ENGINE_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
EXPECTED_CHAMPION_REVISION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DEC_SETS = 'sets-24c80eef'   # the set source that goes with the engine's December mechanics
HEX40 = re.compile(r'^[0-9a-f]{40}$')


def _require_april_root() -> Path:
    root = showdown_root()
    if not (root / 'data').is_dir() or not (root / 'dist' / 'sim' / 'dex.js').is_file():
        raise RuntimeError(
            f'POKEZERO_SHOWDOWN_ROOT={root} is not a built April (f76228a1) Showdown checkout'
        )
    return root


class MechanicsPinIdentityTests(unittest.TestCase):
    def test_engine_and_champion_revisions_are_distinct_hex_str_constants(self):
        champion = ActorContract.champion()
        self.assertIs(type(ENGINE_MECHANICS_REVISION), str)
        self.assertIs(type(CHAMPION_SHOWDOWN_REVISION), str)
        self.assertIs(type(champion.showdown_revision), str)
        self.assertRegex(ENGINE_MECHANICS_REVISION, HEX40)
        self.assertRegex(CHAMPION_SHOWDOWN_REVISION, HEX40)
        self.assertEqual(ENGINE_MECHANICS_REVISION, EXPECTED_ENGINE_REVISION)
        self.assertEqual(CHAMPION_SHOWDOWN_REVISION, EXPECTED_CHAMPION_REVISION)
        self.assertEqual(champion.showdown_revision, CHAMPION_SHOWDOWN_REVISION)
        self.assertNotEqual(ENGINE_MECHANICS_REVISION, champion.showdown_revision)

    def test_mechanics_pin_module_imports_without_heavy_dependencies(self):
        code = (
            "import sys; "
            "from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION; "
            "assert ENGINE_MECHANICS_REVISION == '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'; "
            "heavy = [m for m in ('jax', 'numpy', 'torch') if m in sys.modules]; "
            "assert not heavy, f'unexpected heavy imports: {heavy}'"
        )
        subprocess.run(
            [sys.executable, '-B', '-c', code],
            cwd=str(REPO_ROOT),
            env={**os.environ, 'PYTHONPATH': f"{REPO_ROOT / 'src'}:{REPO_ROOT}"},
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_engine_sites_refer_to_engine_mechanics_revision(self):
        from gpu_engine import engine_public_events, engine_request_source

        self.assertEqual(engine_public_events.SHOWDOWN, ENGINE_MECHANICS_REVISION)
        self.assertEqual(engine_request_source.SHOWDOWN, ENGINE_MECHANICS_REVISION)
        cjs = (REPO_ROOT / 'gpu_engine' / 'request_source_rules.cjs').read_text(encoding='utf-8')
        match = re.search(r"const PIN = '([0-9a-f]{40})';", cjs)
        self.assertIsNotNone(match, 'request_source_rules.cjs missing PIN constant')
        self.assertEqual(match.group(1), ENGINE_MECHANICS_REVISION)

    def test_missing_engine_checkout_fails_closed_never_skips(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENGINE_SHOWDOWN_ROOT_ENV, None)
            with self.assertRaisesRegex(RuntimeError, ENGINE_SHOWDOWN_ROOT_ENV):
                engine_showdown_root()
        with patch.dict(os.environ, {ENGINE_SHOWDOWN_ROOT_ENV: '   '}, clear=False):
            with self.assertRaisesRegex(RuntimeError, ENGINE_SHOWDOWN_ROOT_ENV):
                engine_showdown_root()
        with tempfile.TemporaryDirectory() as empty_dir:
            with patch.dict(os.environ, {ENGINE_SHOWDOWN_ROOT_ENV: empty_dir}, clear=False):
                with self.assertRaisesRegex(RuntimeError, 'not a built Showdown checkout'):
                    engine_showdown_root()


class BothDirectionRefusalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.april_root = _require_april_root()
        cls.dec_root = engine_showdown_root()
        with patch('pokezero.category_vocab.logger.warning'):
            cls.vocab = build_category_vocabulary(['request_kind:move'])
        base = ActorContract.champion()
        masks = dict(base.feature_masks)
        masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
        cls.masks = ObservationFeatureMasks(**masks)
        cls.april_contract = replace(
            base,
            category_vocab_sha256=_vocab_sha(cls.vocab),
            categorical_vocab_size=cls.vocab.size,
        )
        cls.dec_source = load_gen3_randbat_source_cached(cls.dec_root)
        cls.april_source = load_gen3_randbat_source_cached(cls.april_root)
        # December mechanics are declared, with the set source that goes with them (main's actor contract admits
        # 24c80eef only declared); its reader is a DeclaredSourceConfig over that set source's tables.
        from pokezero import set_source
        cls.dec_contract = ActorContract.for_set_source(DEC_SETS, ENGINE_MECHANICS_REVISION)
        cls.dec_tables = set_source.load(DEC_SETS, set_source_root=cls.dec_root, mechanics_root=cls.dec_root)

    def _dec_config(self, root: Path):
        from pokezero.local_showdown import DeclaredSourceConfig
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
        from test_set_source_python_reader import _verified   # #2110's verifier on a real checkout
        masks = self.dec_contract.encoder_masks()
        masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
        return DeclaredSourceConfig(showdown_root=str(root), observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                                    feature_masks=ObservationFeatureMasks(**masks),
                                    category_vocab=self.dec_tables.category_vocabulary, set_belief_source=True,
                                    set_source=DEC_SETS, set_source_tables=self.dec_tables,
                                    mechanics_checkout=_verified(root, self.dec_contract))

    def _env_config(self, root: Path) -> LocalShowdownConfig:
        return LocalShowdownConfig(
            showdown_root=str(root),
            set_belief_source=True,
            category_vocab=self.vocab,
            observation_spec=v5_contract.V4_SPEC,
            feature_masks=self.masks,
        )

    def test_champion_april_actor_refuses_december_root_at_startup(self):
        champion = ActorContract.champion()
        self.assertEqual(champion.showdown_revision, EXPECTED_CHAMPION_REVISION)
        self.assertNotEqual(self.dec_source.metadata.source_hash, champion.belief_set_source_hash)
        # Positive control: April root accepted by _require_source and PythonBackend.
        _require_source(SimpleNamespace(showdown_root=self.april_root, node_binary='node'), champion)
        ok_backend = PythonBackend(
            self.april_contract,
            config=self._env_config(self.april_root),
            battle_id='april-ok',
            owner='p1',
            stream_id=1,
        )
        ok_backend.close()
        # Refusal: December root rejected by _require_source and PythonBackend (naming both revisions).
        from pokezero.belief import SimulatorRevisionError
        april_vs_dec = (
            f'contract requires simulator revision {self.april_contract.showdown_revision}'
            f'.*{self.dec_contract.showdown_revision}'
        )
        with self.assertRaisesRegex(SimulatorRevisionError, april_vs_dec):
            _require_source(SimpleNamespace(showdown_root=self.dec_root, node_binary='node'), champion)
        with self.assertRaisesRegex(SimulatorRevisionError, april_vs_dec):
            PythonBackend(
                self.april_contract,
                config=self._env_config(self.dec_root),
                battle_id='dec-refused',
                owner='p1',
                stream_id=2,
            )

    def test_december_mechanics_contract_refuses_april_root_at_startup(self):
        self.assertEqual((self.dec_contract.showdown_revision, self.dec_contract.mechanics_revision),
                         (ENGINE_MECHANICS_REVISION, ENGINE_MECHANICS_REVISION))
        self.assertNotEqual(self.april_source.metadata.source_hash, self.dec_contract.belief_set_source_hash)
        # Positive control: December root accepted by _require_source and PythonBackend.
        _require_source(SimpleNamespace(showdown_root=self.dec_root, node_binary='node'), self.dec_contract)
        ok_backend = PythonBackend(
            self.dec_contract,
            config=self._dec_config(self.dec_root),
            battle_id='dec-ok',
            owner='p1',
            stream_id=3,
        )
        ok_backend.close()
        # Refusal: April root rejected by _require_source and PythonBackend (naming both revisions).
        from pokezero.belief import SimulatorRevisionError
        dec_vs_april = (
            f'contract requires simulator revision {self.dec_contract.showdown_revision}'
            f'.*{self.april_contract.showdown_revision}'
        )
        with self.assertRaisesRegex(SimulatorRevisionError, dec_vs_april):
            _require_source(SimpleNamespace(showdown_root=self.april_root, node_binary='node'), self.dec_contract)
        with self.assertRaisesRegex(ValueError, f"the mechanics checkout is at '{EXPECTED_CHAMPION_REVISION}'"):
            PythonBackend(
                self.dec_contract,
                config=self._dec_config(self.april_root),
                battle_id='april-refused',
                owner='p1',
                stream_id=4,
            )

    def test_load_source_rules_refuses_april_root_with_named_error_and_accepts_engine_root(self):
        import json
        from gpu_engine import engine_request_source as req

        self.assertTrue(issubclass(req.EngineShowdownRevisionError, ValueError))
        base = Path(req.__file__).parent
        tree = json.loads(subprocess.check_output(
            ['node', '-e',
             'console.log(JSON.stringify(require(process.argv[1]).compiledTree(process.argv[2])))',
             str(base / 'gender_policy.cjs'), str(self.dec_root / 'dist')],
            text=True, timeout=30,
        ))
        metadata = dict(
            schema='mechanics-pin-split-test',
            source_commit_label=ENGINE_MECHANICS_REVISION,
            compiled_tree=tree,
            vocabulary=dict(
                species=['_none', 'pikachu'],
                moves=['_none', 'surf'],
                types=['_none', 'normal', 'electric', 'water'],
                abilities=['_none', 'static'],
                items=['_none', 'leftovers'],
            ),
            moves=[None, dict(id='surf', base_power=95, type=3, source_type='Water',
                              category='Special', pp=15, accuracy=100, priority=0, flags={})],
            type_chart=[[1] * 4 for _ in range(4)],
        )
        # Positive control: engine root passes.
        rules = req.load_source_rules(self.dec_root, metadata)
        self.assertIsInstance(rules, req.SourceRules)
        # Refusal: April root raises the named EngineShowdownRevisionError, not CalledProcessError.
        with self.assertRaises(Exception) as ctx:
            req.load_source_rules(self.april_root, metadata)
        self.assertIs(type(ctx.exception), req.EngineShowdownRevisionError)
        self.assertIn(EXPECTED_CHAMPION_REVISION, str(ctx.exception))
        self.assertIn(ENGINE_MECHANICS_REVISION, str(ctx.exception))
        # Refusal: April metadata label on engine root also raises the named error.
        april_meta = dict(metadata, source_commit_label=EXPECTED_CHAMPION_REVISION)
        with self.assertRaises(Exception) as ctx_meta:
            req.load_source_rules(self.dec_root, april_meta)
        self.assertIs(type(ctx_meta.exception), req.EngineShowdownRevisionError)
        self.assertIn(EXPECTED_CHAMPION_REVISION, str(ctx_meta.exception))
        self.assertIn(ENGINE_MECHANICS_REVISION, str(ctx_meta.exception))


class LoadSourceRulesHeadFailsClosedTests(unittest.TestCase):
    """load_source_rules refuses, by name and before any later stage runs, a checkout whose HEAD it cannot read."""

    METADATA = dict(source_commit_label=ENGINE_MECHANICS_REVISION, compiled_tree={}, vocabulary={})

    def setUp(self):
        from gpu_engine import engine_request_source as req
        self.req = req
        self.calls = []
        self.real_run = req.subprocess.run

    def recorded(self, git_result):
        """A subprocess.run stand-in: git rev-parse HEAD gets `git_result`; any other command is recorded and refused,
        so a test fails if the loader reaches the rule generator after a HEAD it could not verify."""
        def run(cmd, *args, **kwargs):
            self.calls.append((list(cmd), kwargs))
            if list(cmd[:1]) == ['git'] and 'rev-parse' in cmd:
                return git_result(cmd, kwargs)
            raise AssertionError(f'later stage reached after an unverified HEAD: {cmd!r}')
        return run

    def assert_refused(self, phrase):
        with self.assertRaises(Exception) as ctx:
            self.req.load_source_rules('/nonexistent-showdown-root', self.METADATA)
        self.assertIs(type(ctx.exception), self.req.EngineShowdownRevisionError)
        self.assertIn('unverifiable', str(ctx.exception))
        self.assertIn(phrase, str(ctx.exception))
        self.assertIn(ENGINE_MECHANICS_REVISION, str(ctx.exception))
        self.assertEqual(len(self.calls), 1, self.calls)
        self.assertEqual(self.calls[0][0][:1], ['git'])
        self.assertEqual(self.calls[0][1].get('timeout'), self.req.GIT_HEAD_TIMEOUT_SECONDS)
        return ctx.exception

    def test_a_root_without_git_is_refused_by_name(self):
        # A real git run in an empty directory outside any repository: rev-parse exits non-zero.
        with tempfile.TemporaryDirectory() as tmp:
            ceiling = str(Path(tmp).resolve().parent)
            def real_git(cmd, kwargs):
                with patch.dict(os.environ, {'GIT_CEILING_DIRECTORIES': ceiling}):
                    return self.real_run(['git', '-C', tmp] + list(cmd[3:]), **kwargs)
            with patch.object(self.req.subprocess, 'run', side_effect=self.recorded(real_git)):
                self.assert_refused('exited')
        self.assertTrue(self.req.GIT_HEAD_TIMEOUT_SECONDS > 0)

    def test_a_nonzero_git_exit_is_refused_by_name(self):
        result = lambda cmd, kwargs: subprocess.CompletedProcess(cmd, 128, '', 'fatal: not a git repository')
        with patch.object(self.req.subprocess, 'run', side_effect=self.recorded(result)):
            self.assert_refused('exited 128')

    def test_a_git_timeout_is_caught_and_refused_by_name(self):
        def timeout(cmd, kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs.get('timeout'))
        with patch.object(self.req.subprocess, 'run', side_effect=self.recorded(timeout)):
            exc = self.assert_refused('timed out')
        self.assertIs(type(exc.__cause__), subprocess.TimeoutExpired)

    def test_git_that_cannot_run_is_refused_by_name(self):
        def missing(cmd, kwargs):
            raise FileNotFoundError(2, 'No such file or directory', 'git')
        with patch.object(self.req.subprocess, 'run', side_effect=self.recorded(missing)):
            exc = self.assert_refused('could not run')
        self.assertIs(type(exc.__cause__), FileNotFoundError)

    def test_a_readable_but_different_head_is_still_refused_as_a_mismatch(self):
        april = lambda cmd, kwargs: subprocess.CompletedProcess(cmd, 0, EXPECTED_CHAMPION_REVISION + '\n', '')
        with patch.object(self.req.subprocess, 'run', side_effect=self.recorded(april)):
            with self.assertRaises(Exception) as ctx:
                self.req.load_source_rules('/nonexistent-showdown-root', self.METADATA)
        self.assertIs(type(ctx.exception), self.req.EngineShowdownRevisionError)
        self.assertIn('mismatch', str(ctx.exception))
        self.assertIn(EXPECTED_CHAMPION_REVISION, str(ctx.exception))
        self.assertEqual(len(self.calls), 1, self.calls)


class RequireEngineOriginTests(unittest.TestCase):
    """Readers that run code from a verified origin's checkout refuse a non-engine origin by name, first."""

    def setUp(self):
        from gpu_engine import engine_request_source as req
        self.req = req
        self.calls = []

    def origin(self, revision=ENGINE_MECHANICS_REVISION):
        import json
        return self.req.VerifiedRulesOrigin('/nonexistent-showdown-root', 'node',
            json.dumps(dict(revision=revision, sha256='0' * 64), sort_keys=True), '{}', '0' * 64)

    def head(self, value, code=0):
        def run(cmd, *args, **kwargs):
            self.calls.append(list(cmd))
            if list(cmd[:1]) == ['git'] and 'rev-parse' in cmd:
                return subprocess.CompletedProcess(cmd, code, value, '')
            raise AssertionError(f'unexpected process: {cmd!r}')
        return patch.object(self.req.subprocess, 'run', side_effect=run)

    def test_engine_origin_with_engine_head_is_returned(self):
        origin = self.origin()
        with self.head(ENGINE_MECHANICS_REVISION + '\n'):
            self.assertIs(self.req.require_engine_origin(origin), origin)

    def test_a_recorded_non_engine_revision_is_refused_by_name_before_any_process(self):
        with self.head(ENGINE_MECHANICS_REVISION + '\n'), self.assertRaises(Exception) as ctx:
            self.req.require_engine_origin(self.origin(EXPECTED_CHAMPION_REVISION))
        self.assertIs(type(ctx.exception), self.req.EngineShowdownRevisionError)
        self.assertIn(EXPECTED_CHAMPION_REVISION, str(ctx.exception))
        self.assertEqual(self.calls, [])

    def test_a_non_engine_checkout_head_is_refused_by_name(self):
        with self.head(EXPECTED_CHAMPION_REVISION + '\n'), self.assertRaises(Exception) as ctx:
            self.req.require_engine_origin(self.origin())
        self.assertIs(type(ctx.exception), self.req.EngineShowdownRevisionError)
        self.assertIn('mismatch', str(ctx.exception))
        self.assertIn(EXPECTED_CHAMPION_REVISION, str(ctx.exception))

    def test_an_unreadable_checkout_head_is_refused_by_name(self):
        with self.head('', code=128), self.assertRaises(Exception) as ctx:
            self.req.require_engine_origin(self.origin())
        self.assertIs(type(ctx.exception), self.req.EngineShowdownRevisionError)
        self.assertIn('unverifiable', str(ctx.exception))

    def test_only_a_verified_origin_is_accepted(self):
        from types import SimpleNamespace as NS
        fake = NS(root='/x', node='node', source_tree_json='{"revision": "%s"}' % ENGINE_MECHANICS_REVISION,
                  compiled_tree_json='{}', generator_sha256='0' * 64)
        with self.head(ENGINE_MECHANICS_REVISION + '\n'), self.assertRaisesRegex(ValueError, 'verified pinned-source loader'):
            self.req.require_engine_origin(fake)
        for broken in ('not json', '[]', '{"revision": 1}', '{}'):
            origin = self.req.VerifiedRulesOrigin('/x', 'node', broken, '{}', '0' * 64)
            with self.subTest(source_tree_json=broken), self.head(ENGINE_MECHANICS_REVISION + '\n'), \
                    self.assertRaises(self.req.EngineShowdownRevisionError):
                self.req.require_engine_origin(origin)

    def test_recoil_and_status_residual_check_the_origin_before_their_first_process(self):
        import ast
        for path, function in (('gpu_engine/engine_recoil_callbacks.py', 'compile_recoil'),
                               ('gpu_engine/engine_status_residual_callbacks.py', 'compile_status_residual')):
            with self.subTest(function=function):
                tree = ast.parse((REPO_ROOT / path).read_text())
                fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
                assigns = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'origin' for t in n.targets)]
                self.assertEqual(len(assigns), 1)
                call = assigns[0].value
                self.assertTrue(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                                and call.func.attr == 'require_engine_origin', ast.unparse(call))
                inner = call.args[0]
                self.assertTrue(isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                                and inner.func.attr == '_rules_origin', ast.unparse(inner))
                runs = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == 'run' and isinstance(n.func.value, ast.Name) and n.func.value.id == 'subprocess']
                self.assertTrue(runs)
                self.assertLess(assigns[0].lineno, min(runs))


if __name__ == '__main__':
    unittest.main()
