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
REFUSALS = frozenset(('require_undeclared', 'require_undeclared_environment', 'require_native_oracle_revision'))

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


class DeclarationTests(unittest.TestCase):
    def source(self, source_hash):
        return types.SimpleNamespace(metadata=types.SimpleNamespace(source_hash=source_hash))

    def test_undeclared_and_champion_worlds_pass(self):
        from pokezero.search_tables import SEARCH_TABLE_PINS
        for kwargs in ({}, dict(simulator_revision=APRIL), dict(set_source=self.source(SEARCH_TABLE_PINS['pinned'].source_hash)),
                       dict(set_source=self.source('unit-source')), dict(set_source_name=None)):
            self.assertIsNone(sw.require_undeclared('t', **kwargs), kwargs)

    def test_any_other_revision_or_a_declared_source_refuses(self):
        from pokezero.search_tables import SEARCH_TABLE_PINS
        for kwargs in (dict(simulator_revision=DECEMBER), dict(simulator_revision='0' * 40),
                       dict(set_source=self.source(SEARCH_TABLE_PINS['sets-24c80eef'].source_hash)),
                       dict(set_source_name='sets-24c80eef')):
            with self.assertRaises(sw.DeclaredWorldSearchRefused) as caught:
                sw.require_undeclared('t', **kwargs)
            self.assertEqual(caught.exception.code, 'SEARCH_CRATE_DECLARED_WORLD')

    def test_the_key_is_not_a_december_name(self):
        text = (ROOT / 'src/pokezero/search_world.py').read_text()
        self.assertNotIn('24c80eef', text)
        self.assertNotIn('SUCCESSOR_REVISION', text)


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
        folder = Path(tempfile.mkdtemp(prefix='n90-'))
        for name in ('checkpoint.pt', 'model.ts'):
            (folder / name).write_text('{}')
        config = MagicMock()   # the checkpoint's contract fields are fixed; anything else the constructor reads stays a stand-in
        config.configure_mock(observation_schema_version='n90-fixture', token_count=4, categorical_feature_count=2,
                                       numeric_feature_count=3, stats_block_enabled=False, exact_state_enabled=False,
                                       transition_token_budget=0, tier2_residuals=False, tier2_investment=False)
        layout = {'schema_version': 'n90-fixture', 'token_count': 4, 'categorical_feature_count': 2,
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
        with patch.object(engine_search, 'require_undeclared', lambda *a, **k: None):   # break row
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


if __name__ == '__main__':
    unittest.main()
