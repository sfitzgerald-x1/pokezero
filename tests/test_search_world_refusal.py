"""The search crate refuses a declared world, and its native oracle refuses an engine at another revision.

pokezero_search (rust/pokezero-search) carries its own rules and set tables, those of the champion's world, and is not
enrolled with the replay-rule registry. pokezero.search_world holds the refusals:

* require_undeclared: a world that declares a set source (a declarable pin) or a simulator revision other than the
  champion's refuses by name (SEARCH_CRATE_DECLARED_WORLD) before the crate is imported;
* require_native_oracle_revision: the crate's conditioned step and resume (ordinary_law, conditioned_future) refuse
  (REFUSE_NATIVE_ORACLE_REVISION) unless the engine's battle is at the champion's revision.

The scan lists every site in src, gpu_engine and scripts that reaches the crate (an import, or the module name handed to
an import function) and fails on one that is neither behind a refusal call earlier in the same function nor a named
exemption that touches only allowlisted, non-search attributes of the crate.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from pokezero import replay_rules as rr
from pokezero import search_world as sw

ROOT = Path(__file__).resolve().parents[1]
SEARCHED = ('src/pokezero', 'gpu_engine', 'scripts')
CRATE = 'pokezero_search'
APRIL, DECEMBER = rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION
REFUSALS = frozenset(('require_undeclared', 'require_undeclared_source', 'require_undeclared_environment',
                      'require_native_oracle_revision'))

# Attributes of the crate that run nothing: identities, feature flags and the deadline timer.
INERT = frozenset(('__file__', '__version__', 'ENGINE_FEATURES', 'MODEL_FEATURE_ENABLED', 'CONDITIONED_ORACLE_ENABLED',
                   'TRAINING_ROOT_STATS_VERSION', 'JointDeadline'))

# (path, function) -> (the crate attributes it may touch, why it is exempt). Each touches only INERT attributes.
EXEMPT = {
    ('src/pokezero/joint_budget.py', 'new_joint_deadline'): (frozenset({'JointDeadline'}),
        'builds the search deadline timer; runs no search'),
    ('src/pokezero/public_projection.py', 'identity_witness'): (frozenset({'__file__', '__version__', 'MODEL_FEATURE_ENABLED'}),
        "records the loaded crate's file, model flag and binary hash in a witness"),
    ('src/pokezero/truth_differential.py', 'identity_witness'): (frozenset({'__file__', '__version__', 'MODEL_FEATURE_ENABLED'}),
        "records the loaded crate's file, model flag and binary hash in a witness"),
    ('src/pokezero/root_prior_correspondence.py', 'input_binding'): (frozenset({'__file__'}),
        "hashes the crate's extension file (native_extension_path) into an input binding"),
    ('src/pokezero/failure_capture.py', 'runtime_build'): (frozenset({'__file__'}),
        "locates the loaded crate's binary to identify the build"),
    ('gpu_engine/source_provenance.py', 'attest_native_runtime'): (frozenset({'__file__', 'CONDITIONED_ORACLE_ENABLED'}),
        "hashes the crate's binary and Python sources and reads its oracle flag (an attestation; no step)"),
    ('gpu_engine/source_provenance.py', '_runtime'): (frozenset(),
        "compares the attested consumer names; touches no module"),
    ('scripts/cert_execution_manifest.py', '_engine_provenance'): (frozenset(),
        'checks that the build stamp names both installed consumers; touches no module'),
    ('scripts/cert_sweep_readout.py', '_contract_gates'): (frozenset(),
        'checks that the build stamp names both installed consumers; touches no module'),
    ('scripts/engine_build_fingerprint.py', '_installed_binaries'): (frozenset({'__file__'}),
        "locates both consumers' installed extension files"),
    ('scripts/engine_build_fingerprint.py', '_installed_artifacts'): (frozenset({'__file__'}),
        "hashes both consumers' installed extension files"),
    ('scripts/price_uniform_rollout_leaves.py', '_native_extension_sha256'): (frozenset({'__file__'}),
        "hashes the loaded crate's extension file for provenance"),
    ('scripts/run_policy_opponent_root_profile.py', 'load_image_receipt'): (frozenset(),
        "checks that an image receipt binds both consumers' files; touches no module"),
    ('scripts/v4_boundary_encode_differential.py', 'native_build_identity'): (
        frozenset({'__file__', '__version__', 'ENGINE_FEATURES', 'MODEL_FEATURE_ENABLED'}),
        "records the loaded crate's version, feature flags and binary hash"),
}


def crate_exports():
    """Every name the crate's module definition adds (rust/pokezero-search/src/lib.rs), by its Python name."""
    text = (ROOT / 'rust/pokezero-search/src/lib.rs').read_text()
    names = set(re.findall(r'm\.add\(\s*"([A-Za-z_][A-Za-z0-9_]*)"', text))
    names |= set(re.findall(r'wrap_pyfunction!\(\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)\s*,', text))
    classes = set(re.findall(r'add_class::<\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)\s*>', text))
    renamed = {}
    for path in (ROOT / 'rust/pokezero-search/src').glob('*.rs'):
        for py, rust in re.findall(r'#\[pyclass\([^\]]*name\s*=\s*"([A-Za-z_][A-Za-z0-9_]*)"[^\]]*\)\]\s*(?:#\[[^\]]*\]\s*)*'
                                   r'pub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)', path.read_text()):
            renamed[rust] = py
    names |= {renamed.get(c, c) for c in classes} | classes
    return frozenset(names)


def _files():
    for top in SEARCHED:
        for path in sorted((ROOT / top).rglob('*.py')):
            if '__pycache__' not in path.parts:
                yield path.relative_to(ROOT).as_posix(), path


def _scopes(tree):
    """(function name or '<module>', node) for the module and every function, innermost last."""
    out = [('<module>', tree)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name, node))
    return out


def _innermost(scopes, lineno):
    best = scopes[0]
    for name, node in scopes[1:]:
        if node.lineno <= lineno <= node.end_lineno and node.lineno >= best[1].__dict__.get('lineno', 0):
            best = (name, node)
    return best


def _docstrings(tree):
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            lines.add(id(node.value))
    return lines


def sites(text):
    """[(line, scope name, scope node)] for every reach of the crate in Python source."""
    tree = ast.parse(text)
    scopes, docs, out = _scopes(tree), _docstrings(tree), []
    for node in ast.walk(tree):
        hit = None
        if isinstance(node, ast.Import) and any(a.name.split('.')[0] == CRATE for a in node.names):
            hit = node.lineno
        elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] == CRATE:
            hit = node.lineno
        elif (isinstance(node, ast.Constant) and node.value == CRATE and id(node) not in docs):
            hit = node.lineno
        if hit is not None:
            name, scope = _innermost(scopes, hit)
            out.append((hit, name, scope))
    return out


def refused_before(scope, line):
    for node in ast.walk(scope):
        if isinstance(node, ast.Call) and getattr(node, 'lineno', line) < line:
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name in REFUSALS:
                return True
    return False


def crate_attributes(scope, exports):
    """Every crate export the scope touches: an attribute, a getattr name or a bare call."""
    used = set()
    for node in ast.walk(scope):
        if isinstance(node, ast.Attribute) and node.attr in exports | INERT:
            used.add(node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'getattr'
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value in exports | INERT):
            used.add(node.args[1].value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in exports:
            used.add(node.func.id)
    return used


def findings(files=None, exports=None):
    exports = crate_exports() if exports is None else exports
    out, seen = [], []
    for relative, path in (files if files is not None else _files()):
        text = path.read_text() if hasattr(path, 'read_text') else path
        for line, name, scope in sites(text):
            seen.append((relative, line, name))
            exempt = EXEMPT.get((relative, name))
            if exempt is not None:
                extra = crate_attributes(scope, exports) - exempt[0]
                if extra:
                    out.append((relative, line, name, f'exempt site touches {sorted(extra)}'))
                continue
            if not refused_before(scope, line):
                out.append((relative, line, name, 'reaches the crate with no refusal before it'))
    return out, seen


def cli_guard_findings(files=None):
    """Every file that declares --showdown-root must pass its resolved root/revision to
    require_undeclared_environment and never invoke require_undeclared_environment at module scope."""
    out, checked = [], []
    for relative, path in (files if files is not None else _files()):
        text = path.read_text() if hasattr(path, 'read_text') else path
        tree = ast.parse(text)
        docs = _docstrings(tree)
        has_cli_root = any(
            isinstance(node, ast.Constant) and node.value == '--showdown-root' and id(node) not in docs
            for node in ast.walk(tree)
        )
        if not has_cli_root:
            continue
        scopes = _scopes(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name != 'require_undeclared_environment':
                continue
            scope_name, _ = _innermost(scopes, node.lineno)
            checked.append((relative, node.lineno, scope_name))
            if scope_name == '<module>':
                out.append((relative, node.lineno, scope_name,
                            'cli --showdown-root tool calls require_undeclared_environment at module scope'))
            kw_names = {kw.arg for kw in node.keywords}
            if not (kw_names & {'showdown_root', 'simulator_revision'}):
                out.append((relative, node.lineno, scope_name,
                            'cli --showdown-root tool calls require_undeclared_environment without showdown_root'))
    return out, checked


class ScanTests(unittest.TestCase):
    def test_the_crate_exports_are_read_from_its_module_definition(self):
        exports = crate_exports()
        for name in ('puct_search_multi', 'env_step', 'encode_decision', 'branch_events', 'conditioned_step',
                     'conditioned_resume', 'JointLegalityCache', 'NativeJointGenerator', 'MODEL_FEATURE_ENABLED'):
            self.assertIn(name, exports)

    def test_every_site_is_behind_the_refusal_or_a_named_exemption(self):
        out, seen = findings()
        self.assertEqual(out, [], 'crate sites without a refusal:\n' + '\n'.join(map(repr, out)))
        files = {relative for relative, _, _ in seen}
        for expected in ('src/pokezero/engine_search.py', 'src/pokezero/informed_policy.py', 'src/pokezero/joint_serving.py',
                         'gpu_engine/ordinary_law.py', 'gpu_engine/conditioned_future.py', 'scripts/bench_crate_search.py'):
            self.assertIn(expected, files)
        used = {(r, n) for r, _, n in seen}
        self.assertEqual(sorted(set(EXEMPT) - used), [], 'stale exemptions')

    def test_the_inert_allowlist_holds_no_search_step_or_encode_entry(self):
        for name in INERT - {'__file__', '__version__'}:
            self.assertNotRegex(name.lower(), r'search|step|encode|resume|leaf|fold|session|generator|rollout|policy')

    # Deliberate-break rows: the scan catches each way a site can escape.
    def test_break_a_new_import_without_a_refusal(self):
        text = 'def f(x):\n    import pokezero_search\n    return pokezero_search.puct_search_multi(x)\n'
        out, _ = findings([('src/pokezero/new.py', text)])
        self.assertEqual([o[3] for o in out], ['reaches the crate with no refusal before it'])

    def test_break_a_refusal_after_the_import(self):
        text = ('def f(x):\n    import pokezero_search\n    require_undeclared("f", simulator_revision=x)\n'
                '    return pokezero_search.env_step(x)\n')
        self.assertTrue(findings([('src/pokezero/new.py', text)])[0])

    def test_break_an_import_function_given_the_name(self):
        text = 'from importlib import import_module\ndef f(x):\n    return import_module("pokezero_search").env_step(x)\n'
        self.assertTrue(findings([('gpu_engine/new.py', text)])[0])

    def test_break_an_exempt_site_that_starts_searching(self):
        path = 'src/pokezero/joint_budget.py'
        text = (ROOT / path).read_text().replace('return JointDeadline(seconds)',
            'import pokezero_search\n    pokezero_search.puct_search_multi(seconds)\n    return JointDeadline(seconds)')
        out, _ = findings([(path, text)])
        self.assertTrue(out)
        self.assertEqual({o[3] for o in out}, {"exempt site touches ['puct_search_multi']"})

    def test_a_refused_site_passes(self):
        text = ('def f(x):\n    require_undeclared("f", simulator_revision=x)\n    import pokezero_search\n'
                '    return pokezero_search.env_step(x)\n')
        self.assertEqual(findings([('src/pokezero/new.py', text)])[0], [])

    def test_every_cli_showdown_root_tool_guards_its_resolved_root(self):
        out, checked = cli_guard_findings()
        self.assertEqual(out, [], 'CLI --showdown-root tools reading env instead of resolved root:\n' + '\n'.join(map(repr, out)))
        checked_files = {relative for relative, _, _ in checked}
        for expected in ('scripts/gen3_sleeptalk_probe.py', 'scripts/engine_transition_differential.py',
                         'scripts/attest_damage_arithmetic_tail.py', 'scripts/depth_tactics_probe.py',
                         'scripts/force_switch_prior_replay.py', 'scripts/hc_depth_grid.py',
                         'scripts/public_projection_census.py', 'scripts/run_mcts_depth_eval.py',
                         'scripts/v4_boundary_encode_differential.py'):
            self.assertIn(expected, checked_files)

    def test_break_cli_tool_guarding_at_module_scope_or_without_root(self):
        mod_level = (
            'require_undeclared_environment("scripts/bad.py")\n'
            'import pokezero_search\n'
            'def main():\n'
            '    p.add_argument("--showdown-root")\n'
        )
        out, _ = cli_guard_findings([('scripts/bad.py', mod_level)])
        self.assertEqual(len(out), 2)
        fn_without_root = (
            'def main():\n'
            '    p.add_argument("--showdown-root")\n'
            '    require_undeclared_environment("scripts/bad2.py")\n'
        )
        out2, _ = cli_guard_findings([('scripts/bad2.py', fn_without_root)])
        self.assertEqual([o[3] for o in out2],
                         ['cli --showdown-root tool calls require_undeclared_environment without showdown_root'])


class DeclarationTests(unittest.TestCase):
    def source(self, source_hash):
        return types.SimpleNamespace(metadata=types.SimpleNamespace(source_hash=source_hash))

    def test_undeclared_and_champion_worlds_pass(self):
        from pokezero.search_tables import SEARCH_TABLE_PINS
        for kwargs in (dict(simulator_revision=None), dict(simulator_revision=APRIL),
                       dict(simulator_revision=APRIL, set_source=self.source(SEARCH_TABLE_PINS['pinned'].source_hash)),
                       dict(simulator_revision=APRIL, set_source=self.source('unit-source')),
                       dict(simulator_revision=APRIL, set_source_name=None)):
            self.assertIsNone(sw.require_undeclared('t', **kwargs), kwargs)

    def test_the_revision_is_required(self):
        # No caller of the revision guard may leave its world's revision to a default.
        with self.assertRaises(TypeError):
            sw.require_undeclared('t', set_source=None)
        import inspect
        self.assertIs(inspect.signature(sw.require_undeclared).parameters['simulator_revision'].default,
                      inspect.Parameter.empty)
        from pokezero.joint_serving import JointSession
        self.assertIs(inspect.signature(JointSession).parameters['simulator_revision'].default, inspect.Parameter.empty)

    def test_construction_guards_check_the_source_only(self):
        from pokezero.search_tables import SEARCH_TABLE_PINS
        self.assertIsNone(sw.require_undeclared_source('t', set_source=self.source('unit-source')))
        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
            sw.require_undeclared_source('t', set_source=self.source(SEARCH_TABLE_PINS['sets-24c80eef'].source_hash))
        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')

    def test_any_other_revision_or_a_declared_source_refuses(self):
        from pokezero.search_tables import SEARCH_TABLE_PINS
        for kwargs in (dict(simulator_revision=DECEMBER), dict(simulator_revision='0' * 40),
                       dict(simulator_revision=APRIL, set_source=self.source(SEARCH_TABLE_PINS['sets-24c80eef'].source_hash)),
                       dict(simulator_revision=APRIL, set_source_name='sets-24c80eef')):
            with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                sw.require_undeclared('t', **kwargs)
            self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')

    def test_the_key_is_not_a_december_name(self):
        text = (ROOT / 'src/pokezero/search_world.py').read_text()
        self.assertNotIn('24c80eef', text)
        self.assertNotIn('SUCCESSOR_REVISION', text)

    def _git_checkout(self, commit: str | None) -> Path:
        import tempfile
        folder = Path(tempfile.mkdtemp(prefix='sw-git-'))
        self.addCleanup(lambda: __import__('shutil').rmtree(folder, ignore_errors=True))
        if commit is not None:
            git_dir = folder / '.git'
            git_dir.mkdir()
            (git_dir / 'HEAD').write_text(commit + '\n', encoding='utf-8')
        return folder

    def test_resolved_root_matrix_has_no_environment_fallback(self):
        april_dir = self._git_checkout(APRIL)
        december_dir = self._git_checkout(DECEMBER)
        non_git_dir = self._git_checkout(None)
        cases = (
            # (env_root, passed_root, should_refuse)
            (april_dir, april_dir, False),
            (april_dir, december_dir, True),
            (december_dir, april_dir, False),
            (None, april_dir, False),
            (None, december_dir, True),
            # Explicit root whose revision cannot be read still MUST NOT fall back to a December env var.
            (december_dir, non_git_dir, False),
            # No explicit root or revision: falls back to POKEZERO_SHOWDOWN_ROOT.
            (april_dir, None, False),
            (december_dir, None, True),
            (None, None, False),
        )
        for env_root, passed_root, should_refuse in cases:
            with self.subTest(env=str(env_root), passed=str(passed_root)):
                env = {k: v for k, v in os.environ.items() if k not in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_SET_SOURCE')}
                if env_root is not None:
                    env['POKEZERO_SHOWDOWN_ROOT'] = str(env_root)
                with patch.dict(os.environ, env, clear=True):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            sw.require_undeclared_environment('t', showdown_root=passed_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                    else:
                        self.assertIsNone(sw.require_undeclared_environment('t', showdown_root=passed_root))

    def test_an_explicit_revision_is_checked_without_the_environment_and_contradictions_refuse(self):
        april_dir = self._git_checkout(APRIL)
        december_dir = self._git_checkout(DECEMBER)
        env = {k: v for k, v in os.environ.items() if k not in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_SET_SOURCE')}
        # A tool that holds a revision passes it to require_undeclared; the environment plays no part.
        with patch.dict(os.environ, {**env, 'POKEZERO_SHOWDOWN_ROOT': str(december_dir)}, clear=True):
            self.assertIsNone(sw.require_undeclared('t', simulator_revision=APRIL))
        with patch.dict(os.environ, {**env, 'POKEZERO_SHOWDOWN_ROOT': str(april_dir)}, clear=True):
            with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                sw.require_undeclared('t', simulator_revision=DECEMBER)
            self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
        # The environment guard takes a root only; its revision is the checkout's.
        import inspect
        self.assertNotIn('simulator_revision', inspect.signature(sw.require_undeclared_environment).parameters)
        # Contradictory root + revision must refuse whichever one is non-champion.
        for kwargs in (dict(showdown_root=april_dir, simulator_revision=DECEMBER),
                       dict(showdown_root=december_dir, simulator_revision=APRIL)):
            with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                sw.require_undeclared('t', **kwargs)
            self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')

def _roots():
    april = os.environ.get('POKEZERO_SHOWDOWN_ROOT', '').strip()
    december = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT', '').strip()
    return (Path(april) if april else None), (Path(december) if december else None)


def _built(root):
    return root is not None and (root / 'dist' / 'sim' / 'dex.js').is_file()


class _CrateImportTrap:
    """sys.modules['pokezero_search'] stand-in that records any use."""

    def __init__(self):
        self.used = []

    def install(self, case):
        module = types.ModuleType(CRATE)
        trap = self

        def __getattr__(name):
            trap.used.append(name)
            raise AttributeError(name)
        module.__getattr__ = __getattr__
        patcher = patch.dict(sys.modules, {CRATE: module})
        patcher.start()
        case.addCleanup(patcher.stop)
        return module


def _policy_scope(policy):
    # The class and module globals the collector's policy was actually built from (a test's own import of the module
    # can be a different module object once an earlier test's sys.modules patch is undone).
    import inspect
    cls = type(policy)
    return cls, inspect.unwrap(cls.select_action_with_context).__globals__


def _context(revision):
    return types.SimpleNamespace(public_materialization_state=types.SimpleNamespace(
        belief_engine=types.SimpleNamespace(simulator_revision=revision)))


@unittest.skipUnless(all(_built(r) for r in _roots()), 'needs the April and December simulator checkouts')
class RealCallerTests(unittest.TestCase):
    """Each caller refuses a declared world before it imports the crate; removing the refusal lets it through."""

    def setUp(self):
        self.april, self.december = _roots()
        self.trap = _CrateImportTrap()
        self.trap.install(self)
        # The policy imports the engine binding at construction; the held venv has none, and these tests never step it.
        engine = patch.dict(sys.modules, {'poke_engine': sys.modules.get('poke_engine') or types.ModuleType('poke_engine')})
        engine.start()
        self.addCleanup(engine.stop)

    def collector(self, root):
        # The collector's real factory and policy class; only the model artifacts are stand-ins (the search never runs).
        import tempfile
        from pokezero import engine_search, neural_policy
        from pokezero.collection import policy_from_spec
        folder = Path(tempfile.mkdtemp(prefix='world-refusal-'))
        for name in ('checkpoint.pt', 'model.ts'):
            (folder / name).write_text('{}')
        config = MagicMock()   # the checkpoint's contract fields are fixed; anything else the constructor reads stays a stand-in
        config.configure_mock(observation_schema_version='world-refusal-fixture', token_count=4, categorical_feature_count=2,
                                       numeric_feature_count=3, stats_block_enabled=False, exact_state_enabled=False,
                                       transition_token_budget=0, tier2_residuals=False, tier2_investment=False)
        layout = {'schema_version': 'world-refusal-fixture', 'token_count': 4, 'categorical_feature_count': 2,
                  'numeric_feature_count': 3, 'default_feature_masks': {}}
        (folder / 'tables.json').write_text(json.dumps({'layout': layout}))
        env = {'POKEZERO_SHOWDOWN_ROOT': str(root), 'POKEZERO_BELIEF_SET_SOURCE': '1'}
        spec = f'engine-mcts:{folder}/checkpoint.pt?depth=1&sims=4&batch=1&model={folder}/model.ts&tables={folder}/tables.json'
        with patch.dict(os.environ, env), \
                patch.object(neural_policy, 'load_transformer_checkpoint_payload', lambda path: {}), \
                patch.object(neural_policy, 'parse_transformer_model_config', lambda payload: config), \
                patch.object(engine_search, '_fence_calibration_seam', lambda *a, **k: None):
            return policy_from_spec(spec)

    def test_a_declared_set_source_refuses_at_construction(self):
        # A declared pin, loaded as a run that declares it loads it: every caller builds this class with it.
        from pokezero import engine_search
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.search_tables import load_source
        source = load_source('sets-24c80eef', str(self.december))
        with self.assertRaises(sw.DeclaredWorldSearchRefused):
            engine_search.EngineMctsPolicy(dex=load_showdown_dex_cached(str(self.december)), set_source=source)
        self.assertEqual(self.trap.used, [])
        with patch.object(engine_search, 'require_undeclared_source', lambda *a, **k: None):   # break row
            engine_search.EngineMctsPolicy(dex=load_showdown_dex_cached(str(self.december)), set_source=source)

    def test_collector_on_a_december_checkout_refuses_at_decision(self):
        import random
        from pokezero import engine_search
        policy = self.collector(self.december)   # its sets carry no declared pin; its world's revision does
        with patch.object(_policy_scope(policy)[0], '_search', side_effect=AssertionError('searched')):
            with self.assertRaises(sw.DeclaredWorldSearchRefused):
                policy.select_action_with_context(_context(DECEMBER), rng=random.Random(0))
        self.assertEqual(self.trap.used, [])

    def test_collector_refuses_a_declared_revision_at_decision(self):
        import random
        from pokezero import engine_search
        policy = self.collector(self.april)
        with patch.object(_policy_scope(policy)[0], '_search', side_effect=AssertionError('searched')):
            with self.assertRaises(sw.DeclaredWorldSearchRefused):
                policy.select_action_with_context(_context(DECEMBER), rng=random.Random(0))
        self.assertEqual(self.trap.used, [])

    def test_break_collector_without_the_refusal_reaches_the_search(self):
        import random
        from pokezero import engine_search
        policy = self.collector(self.april)
        cls, scope = _policy_scope(policy)
        with patch.dict(scope, {'require_undeclared': lambda *a, **k: None}), \
                patch.object(cls, '_search', side_effect=AssertionError('searched')):
            with self.assertRaisesRegex(AssertionError, 'searched'):
                policy.select_action_with_context(_context(DECEMBER), rng=random.Random(0))

    def test_april_search_path_is_unchanged(self):
        # The undeclared (April) path: the refusal is transparent and the search receives exactly its arguments.
        import random
        from pokezero import engine_search
        policy = self.collector(self.april)
        seen = []
        rng = random.Random(0)
        context = _context(APRIL)
        cls, _ = _policy_scope(policy)
        with patch.object(cls, '_search', lambda self, c, *, rng: seen.append((c, rng)) or 'decision'):
            self.assertEqual(policy.select_action_with_context(context, rng=rng), 'decision')
        self.assertEqual(seen, [(context, rng)])
        self.assertIsNone(sw.require_undeclared('t', simulator_revision=APRIL, set_source=policy._set_source))

    def foulplay(self, root, **changes):
        from pokezero import foulplay_bridge as fp
        config = fp.ControlledFoulPlayConfig(checkpoint=Path('/authored-champion'), showdown_root=root, games=1,
            engine_model_path=Path('/none/model.ts'), engine_tables_path=Path('/none/tables.json'), **changes)
        return fp, config

    def build(self, fp, config):
        from pokezero.local_showdown import LocalShowdownConfig
        from pokezero.rollout import RolloutConfig
        return fp._build_policy(config=config, model=None, result=None, value_model=None, value_result=None,
                                env_config=LocalShowdownConfig(showdown_root=config.showdown_root),
                                rollout_config=RolloutConfig(), policy_id='witness')

    def test_live_actor_search_seat_refuses_a_declared_world(self):
        fp, config = self.foulplay(self.december, policy_mode='engine-mcts')
        with self.assertRaises(sw.DeclaredWorldSearchRefused):
            self.build(fp, config)
        self.assertEqual(self.trap.used, [])

    def test_evaluation_bank_search_opponent_refuses_a_declared_world(self):
        fp, config = self.foulplay(self.december, policy_mode='raw', opponent_policy_mode='engine-mcts')
        with self.assertRaises(sw.DeclaredWorldSearchRefused):
            self.build(fp, fp._opponent_seat_config(config))
        self.assertEqual(self.trap.used, [])

    def test_live_actor_root_puct_seat_refuses_a_declared_world(self):
        fp, config = self.foulplay(self.december, policy_mode='root-puct')
        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
            self.build(fp, config)
        self.assertIn('foulplay_bridge._build_policy[root-puct]', str(caught.exception))

    def probe(self, root):
        from pokezero import foulplay_bridge as fp
        from pokezero.local_showdown import LocalShowdownConfig
        from pokezero.rollout import RolloutConfig
        _, config = self.foulplay(root, policy_mode='root-puct')
        return fp._LiveFoulPlayContinuationProbe(config=config, model=None, result=None, value_model=None,
            value_result=None, env_config=LocalShowdownConfig(showdown_root=root), rollout_config=RolloutConfig(),
            policy_id='witness')

    def test_continuation_probe_refuses_a_declared_world(self):
        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
            self.probe(self.december)
        self.assertIn('_LiveFoulPlayContinuationProbe', str(caught.exception))
        self.probe(self.april)   # the April world builds it as before

    def test_break_continuation_probe_without_the_refusal_is_built(self):
        with patch.object(sw, 'require_undeclared', lambda *a, **k: None):
            self.assertIsNotNone(self.probe(self.december))

    def test_break_foulplay_without_the_refusal_constructs_the_search(self):
        from pokezero import engine_search
        fp, config = self.foulplay(self.december, policy_mode='engine-mcts')
        with patch.object(engine_search, 'require_undeclared', lambda *a, **k: None), \
                patch.object(sw, 'require_undeclared', lambda *a, **k: None):
            try:
                policy = self.build(fp, config)
            except sw.DeclaredWorldSearchRefused:
                self.fail('refused with the refusal removed')
            except Exception:
                return   # construction went past the refusal into the search's own set-up
            self.assertIsInstance(policy, engine_search.EngineMctsPolicy)

    def test_informed_root_refuses_a_declared_set_source(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.informed_policy import InformedRootPolicy
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.search_tables import load_source
        source = load_source('sets-24c80eef', str(self.december))
        with patch.dict(os.environ, {'POKEZERO_ENUMERATE_ROLLS': '1'}), \
                self.assertRaises(sw.DeclaredWorldSearchRefused):
            InformedRootPolicy(dex=load_showdown_dex_cached(str(self.december)), set_source=source, device='cpu',
                               checkpoint_path='/none', model_path='/none', tables_path='/none', trace_path='/none/t.jsonl')
        self.assertEqual(self.trap.used, [])


class _GuardAdmitted(BaseException):
    """Sentinel raised by a stub downstream of the guard to prove the call passed the refusal."""


def _stub_poke_engine():
    mod = types.ModuleType('poke_engine')
    mod.Move = lambda **k: types.SimpleNamespace(**k)
    mod.Pokemon = lambda **k: types.SimpleNamespace(**k)
    mod.Side = lambda **k: types.SimpleNamespace(**k)
    mod.State = lambda **k: types.SimpleNamespace(to_string=lambda: 'stub-state', **k)
    return mod


def _load_script(name: str, relpath: str):
    import importlib.util
    scripts_dir = str(ROOT / 'scripts')
    added = scripts_dir not in sys.path
    if added:
        sys.path.insert(0, scripts_dir)
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(name, None)
        if added and scripts_dir in sys.path:
            sys.path.remove(scripts_dir)


def _env_patch(env_root: Path | None):
    clean = {k: v for k, v in os.environ.items() if k not in ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_SET_SOURCE')}
    if env_root is not None:
        clean['POKEZERO_SHOWDOWN_ROOT'] = str(env_root)
    return patch.dict(os.environ, clean, clear=True)


@unittest.skipUnless(all(_built(r) for r in _roots()), 'needs the April and December simulator checkouts')
class CliVsEnvironmentMatrixTests(unittest.TestCase):
    """Full matrix of CLI/config root vs POKEZERO_SHOWDOWN_ROOT on real tool entry points.

    Cells: (April-env, April-CLI), (April-env, December-CLI), (December-env, April-CLI),
    (unset-env, April-CLI), (unset-env, December-CLI).
    """

    def setUp(self):
        self.april, self.december = _roots()
        self.trap = _CrateImportTrap()
        self.trap.install(self)
        engine = patch.dict(sys.modules, {'poke_engine': sys.modules.get('poke_engine') or _stub_poke_engine()})
        engine.start()
        self.addCleanup(engine.stop)

    def _matrix(self):
        return (
            ('april_env_april_cli', self.april, self.april, False),
            ('april_env_december_cli', self.april, self.december, True),
            ('december_env_april_cli', self.december, self.april, False),
            ('unset_env_april_cli', None, self.april, False),
            ('unset_env_december_cli', None, self.december, True),
        )

    def test_gen3_sleeptalk_probe_cli_vs_env_matrix(self):
        # Importing the module under POKEZERO_SHOWDOWN_ROOT=December must NOT refuse before CLI parsing.
        with _env_patch(self.december):
            probe = _load_script('_test_stprobe_matrix', 'scripts/gen3_sleeptalk_probe.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(entry='main', cell=label):
                self.trap.used.clear()
                seen_roots = []

                def _admitted(root):
                    seen_roots.append(root)
                    raise _GuardAdmitted(root)

                with _env_patch(env_root), patch.object(probe, '_move_flag_sets', side_effect=_admitted):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            probe.main(['--showdown-root', str(cli_root), '--seeds', '0'])
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(seen_roots, [])
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaises(_GuardAdmitted):
                            probe.main(['--showdown-root', str(cli_root), '--seeds', '0'])
                        self.assertEqual(seen_roots, [str(cli_root)])

            with self.subTest(entry='engine_fanout', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            probe.engine_fanout(set(), showdown_root=cli_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        # Admitted: reaches pokezero_search.branch_events (recorded by the trap).
                        probe.engine_fanout(set(), showdown_root=cli_root)
                        self.assertIn('branch_events', self.trap.used)

        # Deliberate break: removing the refusal lets December-CLI reach the crate.
        self.trap.used.clear()
        with _env_patch(self.april), patch.object(sw, 'require_undeclared_environment', lambda *a, **k: None):
            probe.engine_fanout(set(), showdown_root=self.december)
            self.assertIn('branch_events', self.trap.used)

    def test_engine_transition_differential_cli_vs_env_matrix(self):
        # Importing the differential (and fidelity_gate_events transitively) under December env must succeed.
        with _env_patch(self.december):
            etd = _load_script('_test_etd_matrix', 'scripts/engine_transition_differential.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(entry='main', cell=label):
                self.trap.used.clear()
                seen_roots = []

                def _admitted(root):
                    seen_roots.append(str(root))
                    raise _GuardAdmitted(root)

                with _env_patch(env_root), patch.object(etd, 'load_showdown_dex', side_effect=_admitted):
                    argv = ['--showdown-root', str(cli_root), '--skip-build-check', '--games', '1']
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            etd.main(argv)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(seen_roots, [])
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaises(_GuardAdmitted):
                            etd.main(argv)
                        self.assertEqual(seen_roots, [str(cli_root)])

            with self.subTest(entry='evaluate_boundary_strict', cell=label):
                self.trap.used.clear()
                from collections import Counter
                pre = types.SimpleNamespace(p1_hp=100, p2_hp=100)
                state = types.SimpleNamespace(to_string=lambda: 'stub-state')
                kwargs = dict(
                    states=[state],
                    slot_sides={'p1': 'side_one', 'p2': 'side_two'},
                    choices={'p1': 'tackle', 'p2': 'splash'},
                    party_display={'p1': ['Snorlax'], 'p2': ['Starmie']},
                    turn=1,
                    pre_features=pre,
                    observed=pre,
                    step_lines=[],
                    observed_boosts={'p1': {}, 'p2': {}},
                    active_changed={'p1': False, 'p2': False},
                    counts=Counter(),
                    showdown_root=cli_root,
                )
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            etd.evaluate_boundary_strict(**kwargs)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        etd.evaluate_boundary_strict(**kwargs)
                        self.assertIn('branch_events', self.trap.used)

    def test_force_switch_prior_replay_cli_vs_env_matrix(self):
        with _env_patch(self.december):
            mod = _load_script('_test_fspr_matrix', 'scripts/force_switch_prior_replay.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(cell=label):
                self.trap.used.clear()
                with _env_patch(env_root), \
                        patch.object(mod, 'build_tables', side_effect=_GuardAdmitted):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            mod.run_replay(showdown_root=cli_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaises(_GuardAdmitted):
                            mod.run_replay(showdown_root=cli_root)

    def test_hc_depth_grid_cli_vs_env_matrix(self):
        with _env_patch(self.december):
            grid = _load_script('_test_hc_grid_matrix', 'scripts/hc_depth_grid.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(cell=label):
                self.trap.used.clear()
                ns = types.SimpleNamespace(showdown_root=str(cli_root))
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            grid._provenance(ns)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        # Admitted: reaches pokezero_search.__file__ / ENGINE_FEATURES on the trap.
                        with self.assertRaises(AttributeError):
                            grid._provenance(ns)
                        self.assertTrue(self.trap.used)

    def test_v4_boundary_and_golden_encoder_backends_cli_vs_env_matrix(self):
        with _env_patch(self.december):
            v4 = _load_script('_test_v4_matrix', 'scripts/v4_boundary_encode_differential.py')
            backends = _load_script('_test_geb_matrix', 'scripts/golden_encoder_backends.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(entry='v4.run_gate', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root), \
                        patch.object(v4.exporter, 'build_tables', side_effect=_GuardAdmitted):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            v4.run_gate(showdown_root=cli_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaises(_GuardAdmitted):
                            v4.run_gate(showdown_root=cli_root)

            with self.subTest(entry='RustBackend', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            backends.RustBackend(tables_json='{}', header={}, showdown_root=cli_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'encode_decision'):
                            backends.RustBackend(tables_json='{}', header={}, showdown_root=cli_root)
                        self.assertIn('encode_decision', self.trap.used)

    def test_validate_rust_encoder_and_depth_tactics_probe_cli_vs_env_matrix(self):
        with _env_patch(self.december):
            vre = _load_script('_test_vre_matrix', 'scripts/validate_rust_encoder.py')
            dtp = _load_script('_test_dtp_matrix', 'scripts/depth_tactics_probe.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(entry='validate_rust_encoder._compare_backends', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root), \
                        patch.object(vre, 'PythonReferenceBackend', return_value=object()):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            vre._compare_backends(
                                types.SimpleNamespace(decision_rows=[]), {},
                                showdown_root=cli_root, tables_json='{}',
                                row_limit=0, example_cap=0, json_out=None,
                            )
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'encode_decision'):
                            vre._compare_backends(
                                types.SimpleNamespace(decision_rows=[]), {},
                                showdown_root=cli_root, tables_json='{}',
                                row_limit=0, example_cap=0, json_out=None,
                            )
                        self.assertIn('encode_decision', self.trap.used)

            with self.subTest(entry='depth_tactics_probe._options', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            dtp._options('stub', root=True, showdown_root=cli_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaises(AttributeError):
                            dtp._options('stub', root=True, showdown_root=cli_root)
                        self.assertIn('env_options', self.trap.used)

    def test_public_projection_and_attestation_and_leaf_pricer_cli_vs_env_matrix(self):
        from pokezero.public_projection import render_projection_mismatch
        with _env_patch(self.december):
            attest = _load_script('_test_attest_matrix', 'scripts/attest_damage_arithmetic_tail.py')
            pricer = _load_script('_test_pricer_matrix', 'scripts/price_uniform_rollout_leaves.py')

        for label, env_root, cli_root, should_refuse in self._matrix():
            with self.subTest(entry='render_projection_mismatch', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root):
                    kwargs = dict(
                        state_string='stub',
                        slot_sides={'p1': 'side_one', 'p2': 'side_two'},
                        party_display={'p1': ['Snorlax'], 'p2': ['Starmie']},
                        turn=1,
                        choices={'p1': 'tackle', 'p2': 'splash'},
                        observed_lines=[],
                        pre_features=None,
                        showdown_root=cli_root,
                    )
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            render_projection_mismatch(**kwargs)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        _, diag = render_projection_mismatch(**kwargs)
                        self.assertIn('branch_events', self.trap.used)
                        self.assertIn('render_error', diag)

            with self.subTest(entry='attest._native_modules', cell=label):
                self.trap.used.clear()
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            attest._native_modules(showdown_root=cli_root)
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        _, mod, err = attest._native_modules(showdown_root=cli_root)
                        self.assertIsNone(err)
                        self.assertIsNotNone(mod)

            with self.subTest(entry='price_uniform_rollout_leaves._native_pricer', cell=label):
                self.trap.used.clear()
                rev = DECEMBER if cli_root == self.december else APRIL
                with _env_patch(env_root):
                    if should_refuse:
                        with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                            pricer._native_pricer(
                                ['stub'], [0], rollouts=1, max_plies=1, seed=0,
                                threads=1, branch_on_damage=False, simulator_revision=rev,
                            )
                        self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')
                        self.assertEqual(self.trap.used, [])
                    else:
                        with self.assertRaises(pricer.UniformLeafWriterError):
                            pricer._native_pricer(
                                ['stub'], [0], rollouts=1, max_plies=1, seed=0,
                                threads=1, branch_on_damage=False, simulator_revision=rev,
                            )
                        self.assertIn('price_uniform_rollout_rows', self.trap.used)


if __name__ == '__main__':
    unittest.main()
