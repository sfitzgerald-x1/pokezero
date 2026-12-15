"""Nightly: F13 (simulator/runtime & prerequisite identity) and F12 (worker provenance & immutable source archive)
tests for the A2 source guard.

Every test exercises the production checkers directly (no refusal is constructed in the test). No local paths, job
names, pod names or user names are hardcoded: tests needing a live mechanics checkout read environment variables
(``POKEZERO_ENGINE_SHOWDOWN_ROOT`` and ``POKEZERO_NODE``) and skip with a reason when unset.
"""
from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gpu_engine import a2_source_census as C
from gpu_engine import a2_source_guard as G
from gpu_engine import a2_source_guard_run as R
from gpu_engine import a2_source_guard_sim as SIM


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _make_fake_node(directory: Path, version: str = C.NODE_VERSION, body_extra: str = '') -> tuple[Path, str]:
    """Create a tiny executable stub named ``node`` in ``directory`` returning ``version`` on ``--version``."""
    exe = directory / 'node'
    script = f"#!/bin/sh\n# {body_extra}\nif [ \"$1\" = \"--version\" ]; then echo '{version}'; exit 0; fi\nexit 1\n"
    exe.write_text(script)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return exe, _sha_file(exe)


def _make_synthetic_checkout(root: Path) -> tuple[str, dict[str, str]]:
    """Build a minimal synthetic mechanics checkout with the required dist/ simulator files."""
    files = {
        'dist/sim/index.js': b'module.exports = {index: true};\n',
        'dist/sim/battle.js': b'module.exports = {Battle: function() {}};\n',
        'dist/sim/pokemon.js': b'module.exports = {Pokemon: function() {}};\n',
        'dist/sim/dex.js': b'module.exports = {Dex: {}};\n',
        'dist/data/moves.js': b'module.exports = {Moves: {}};\n',
        'node_modules/ts-chacha20/build/src/chacha20.js': b'module.exports = {chacha: 1};\n',
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    return C.compiled_dist_manifest(root)


class WitnessRuntimeTests(unittest.TestCase):
    """F13: witness_check enforces schema, Node version & sha256, driver sha256, and mechanics revision."""

    def _valid_registered(self) -> dict:
        return {
            'schema': R.WITNESS_SCHEMA,
            'mechanics_revision': G.MECHANICS_REVISION,
            'driver_sha256': SIM.DRIVER_SHA256,
            'node': {'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256},
            'witnesses': {'T': {'setup': 0, 'seed': [1, 2, 3, 4], 'recording_sha256': 'a' * 64}},
        }

    def _outcomes(self) -> dict:
        return {0: {'outcome': 'REACHED', 'setup': 0, 'seed': [1, 2, 3, 4], 'recording_sha256': 'a' * 64}}

    def test_matching_runtime_and_witness_passes(self):
        refusals, detail = R.witness_check(self._outcomes(), [('T', ())], self._valid_registered())
        self.assertEqual(refusals, [])
        self.assertEqual(detail['runtime_diff'], {})
        self.assertEqual(detail['drift'], {})

    def test_every_runtime_field_mismatch_refuses_witness_runtime(self):
        cases = [
            ('schema', lambda d: d.__setitem__('schema', 'pokezero.a2.source_guard_witnesses.v0')),
            ('missing_schema', lambda d: d.pop('schema')),
            ('mechanics_revision', lambda d: d.__setitem__('mechanics_revision', '0' * 40)),
            ('driver_sha256', lambda d: d.__setitem__('driver_sha256', 'f' * 64)),
            ('node_version', lambda d: d['node'].__setitem__('version', 'v20.0.0')),
            ('node_sha256', lambda d: d['node'].__setitem__('sha256', '1' * 64)),
            ('missing_node', lambda d: d.pop('node')),
        ]
        for label, mutate in cases:
            with self.subTest(case=label):
                reg = self._valid_registered()
                mutate(reg)
                refusals, detail = R.witness_check(self._outcomes(), [('T', ())], reg)
                self.assertIn('REFUSE_WITNESS_RUNTIME', refusals)
                self.assertTrue(detail['runtime_diff'])

    def test_unit_identity_selects_witnesses_strictly_by_role(self):
        from collections import namedtuple
        UnitId = namedtuple('UnitId', ('role', 'branch', 'context', 'assignment'))
        pop_unit = UnitId('population', 'FORCE_SWITCH', '-', ())
        wit_unit = UnitId('witness', 'FORCE_SWITCH', '-', ())
        outcomes = {
            pop_unit: {'outcome': 'REACHED', 'setup': 0, 'seed': [9], 'recording_sha256': 'b' * 64},
            wit_unit: {'outcome': 'REACHED', 'setup': 0, 'seed': [1, 2, 3, 4], 'recording_sha256': 'a' * 64},
        }
        reg = self._valid_registered()
        reg['witnesses'] = {'FORCE_SWITCH': {'setup': 0, 'seed': [1, 2, 3, 4], 'recording_sha256': 'a' * 64}}
        refusals, detail = R.witness_check(outcomes, [pop_unit, wit_unit], reg)
        self.assertEqual(refusals, [])
        self.assertEqual(detail['witnesses'], 1)


class NodeIdentityTests(unittest.TestCase):
    """F13: one shared selection routine enforcing absolute path, PATH agreement, version, and preregistered sha256."""

    def test_sim_and_census_share_constants_and_selection_routine(self):
        self.assertEqual(SIM.NODE_VERSION, C.NODE_VERSION)
        self.assertEqual(SIM.NODE_SHA256, C.NODE_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            exe, sha = _make_fake_node(d)
            env = {'POKEZERO_NODE': str(exe), 'PATH': f'{d}:{os.environ.get("PATH", "")}'}
            with mock.patch.dict(os.environ, env, clear=False):
                durable, runtime_path = C.resolve_node(expected_version=C.NODE_VERSION, expected_sha256=sha)
                census_id = C.node_identity(expected_version=C.NODE_VERSION, expected_sha256=sha)
                sim_id = SIM.node_identity(expected_version=C.NODE_VERSION, expected_sha256=sha)
            self.assertEqual(durable, {'version': C.NODE_VERSION, 'sha256': sha})
            self.assertEqual(census_id, durable)
            self.assertNotIn('node_path', census_id)
            self.assertNotIn('_path', census_id)
            self.assertEqual(runtime_path, str(exe.resolve()))
            self.assertEqual(sim_id, {'version': C.NODE_VERSION, 'sha256': sha, '_path': str(exe.resolve())})

    def test_refuses_relative_path_wrong_path_wrong_version_and_wrong_sha256(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            d1, d2 = Path(tmp1), Path(tmp2)
            exe1, sha1 = _make_fake_node(d1, version=C.NODE_VERSION, body_extra='one')
            exe2, _ = _make_fake_node(d2, version=C.NODE_VERSION, body_extra='two')
            wrong_ver, sha_ver = _make_fake_node(Path(tempfile.mkdtemp(dir=tmp2)), version='v20.1.0')

            # Relative POKEZERO_NODE
            with mock.patch.dict(os.environ, {'POKEZERO_NODE': 'relative/node', 'PATH': str(d1)}, clear=False):
                with self.assertRaisesRegex(C.CensusInputError, 'REFUSE_NODE_IDENTITY'):
                    C.node_identity(expected_sha256=sha1)
                with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_NODE_IDENTITY'):
                    SIM.node_identity(expected_sha256=sha1)

            # PATH node disagrees with POKEZERO_NODE
            with mock.patch.dict(os.environ, {'POKEZERO_NODE': str(exe1), 'PATH': str(d2)}, clear=False):
                with self.assertRaisesRegex(C.CensusInputError, 'REFUSE_NODE_IDENTITY'):
                    C.node_identity(expected_sha256=sha1)
                with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_NODE_IDENTITY'):
                    SIM.node_identity(expected_sha256=sha1)

            # Wrong version
            with mock.patch.dict(os.environ, {'POKEZERO_NODE': str(wrong_ver), 'PATH': str(wrong_ver.parent)}, clear=False):
                with self.assertRaisesRegex(C.CensusInputError, 'REFUSE_NODE_IDENTITY'):
                    C.node_identity(expected_sha256=sha_ver)
                with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_NODE_IDENTITY'):
                    SIM.node_identity(expected_sha256=sha_ver)

            # Matching version, wrong binary sha256
            with mock.patch.dict(os.environ, {'POKEZERO_NODE': str(exe1), 'PATH': str(d1)}, clear=False):
                with self.assertRaisesRegex(C.CensusInputError, 'REFUSE_NODE_IDENTITY'):
                    C.node_identity(expected_sha256='0' * 64)
                with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_NODE_IDENTITY'):
                    SIM.node_identity(expected_sha256='0' * 64)


class CensusPathAndMetadataTests(unittest.TestCase):
    """F13: durable path-free source_census.json + path-independent digest; arity sweep: mandatory species_metadata."""

    def test_durable_census_strips_node_path_and_digest_is_path_independent(self):
        c1 = {'schema': C.SCHEMA, 'source_hash': 'abc',
              'node': {'node_path': '/path/one/bin/node', 'node_version': C.NODE_VERSION, 'node_sha256': C.NODE_SHA256}}
        c2 = {'schema': C.SCHEMA, 'source_hash': 'abc',
              'node': {'_path': '/completely/different/bin/node', 'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256}}
        d1, d2 = C.durable_census(c1), C.durable_census(c2)
        self.assertEqual(d1, d2)
        self.assertEqual(d1['node'], {'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256})
        serialized = json.dumps(d1, sort_keys=True)
        self.assertNotIn('node_path', serialized)
        self.assertNotIn('/path/one', serialized)
        self.assertEqual(C.census_receipt_sha256(c1), C.census_receipt_sha256(c2))

    def test_build_refuses_missing_or_empty_species_metadata(self):
        variant = SimpleNamespace(species='Snorlax', variant_id='snorlax-1', level=71, moves=('bodyslam',), ability='thickfat', item='leftovers')
        universe = SimpleNamespace(variants=(variant,))
        meta = SimpleNamespace(source_hash='deadbeef')
        no_meta = SimpleNamespace(universes={'snorlax': universe}, metadata=meta)
        empty_types = SimpleNamespace(universes={'snorlax': universe}, metadata=meta, species_metadata={'snorlax': {'types': []}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(C.CensusInputError, 'REFUSE_SPECIES_METADATA'):
                C.build(no_meta, root, root)
            with self.assertRaisesRegex(C.CensusInputError, 'REFUSE_SPECIES_METADATA'):
                C.build(empty_types, root, root)


class PrerequisiteRootForwardingTests(unittest.TestCase):
    """F13: G.run_prerequisites forwards the qualifying run's verified mechanics_root to the prerequisite module."""

    def test_run_prerequisites_forwards_mechanics_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / 'fake_prereq.py'
            suite.write_text(
                'def run_prerequisites(harness, source=None, *, mechanics_root=None):\n'
                '    return {"passed": True, "seen_root": str(mechanics_root)}\n'
            )
            custom_root = Path(tmp) / 'verified-root'
            custom_root.mkdir()
            with mock.patch.object(G, 'PREREQUISITES', suite):
                out = G.run_prerequisites(object(), source=None, mechanics_root=custom_root)
            self.assertEqual(out['status'], 'passed')
            self.assertEqual(out['result']['seen_root'], str(custom_root))


class ExecutedBuildBindingTests(unittest.TestCase):
    """F13: bind_executed, compiled_dist_manifest, driver loaded-file verification, and executed_build_check."""

    def test_bind_executed_and_verify_driver_loaded_on_synthetic_checkout(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as outside:
            root = Path(tmp)
            ct_sha, ct_map = _make_synthetic_checkout(root)
            loaded_census = [
                str(root / 'dist/sim/index.js'),
                str(root / 'dist/sim/dex.js'),
                str(root / 'node_modules/ts-chacha20/build/src/chacha20.js'),
            ]
            executed = C.bind_executed(root, root, loaded_census)
            self.assertEqual(executed['compiled_tree_sha256'], ct_sha)
            self.assertEqual(executed['compiled_tree_files'], len(ct_map))
            self.assertIn('node_modules/ts-chacha20/build/src/chacha20.js', executed['non_dist'])

            # Driver loaded report with matching hashes passes
            driver_files = [
                'dist/sim/battle.js',
                'dist/sim/pokemon.js',
                'dist/sim/dex.js',
                'node_modules/ts-chacha20/build/src/chacha20.js',
            ]
            driver_loaded = [[str(root / rel), _sha_file(root / rel)] for rel in driver_files]
            verified = SIM.verify_driver_loaded(
                root, driver_loaded, expected_compiled_tree=ct_sha, expected_non_dist=executed['non_dist'],
            )
            self.assertEqual(verified['compiled_tree_sha256'], ct_sha)
            self.assertEqual(verified['files'], len(driver_files))

            # Clean executed_build_check passes
            reg = {'executed_sha256': executed['sha256'], 'compiled_tree_sha256': ct_sha}
            driver_receipt = {'ok': True, 'batches': 1, 'files': verified['files'], 'sha256': verified['sha256'],
                              'compiled_tree_sha256': ct_sha}
            self.assertEqual(R.executed_build_check({'executed': executed}, reg, driver_receipt)[0], [])

            # Mutated census executed sha256 or compiled tree refuses REFUSE_EXECUTED_BUILD
            self.assertEqual(
                R.executed_build_check({'executed': dict(executed, sha256='0' * 64)}, reg, driver_receipt)[0],
                ['REFUSE_EXECUTED_BUILD'],
            )
            self.assertEqual(
                R.executed_build_check({'executed': dict(executed, compiled_tree_sha256='0' * 64)}, reg, driver_receipt)[0],
                ['REFUSE_EXECUTED_BUILD'],
            )
            self.assertEqual(
                R.executed_build_check({'executed': executed}, {}, driver_receipt)[0],
                ['REFUSE_EXECUTED_BUILD'],
            )
            self.assertEqual(
                R.executed_build_check({'executed': executed}, reg, {'ok': False, 'error': 'mismatch'})[0],
                ['REFUSE_EXECUTED_BUILD'],
            )
            self.assertEqual(
                R.executed_build_check({'executed': executed}, reg, {})[0],
                ['REFUSE_EXECUTED_BUILD'],
            )

            # Driver loaded file outside mechanics root refuses
            ext = Path(outside) / 'rogue.js'
            ext.write_bytes(b'module.exports = {};\n')
            with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_EXECUTED_BUILD'):
                SIM.verify_driver_loaded(root, driver_loaded + [[str(ext), _sha_file(ext)]], expected_compiled_tree=ct_sha)

            # Driver forged digest refuses
            tampered = list(driver_loaded)
            tampered[0] = [tampered[0][0], '0' * 64]
            with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_EXECUTED_BUILD'):
                SIM.verify_driver_loaded(root, tampered, expected_compiled_tree=ct_sha)

            # Driver missing required simulator entrypoint refuses
            with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_EXECUTED_BUILD'):
                SIM.verify_driver_loaded(root, driver_loaded[1:], expected_compiled_tree=ct_sha)

            # Undeclared non-dist file refuses when expected_non_dist is bound
            extra_nm = root / 'node_modules/extra/index.js'
            extra_nm.parent.mkdir(parents=True, exist_ok=True)
            extra_nm.write_bytes(b'module.exports = 1;\n')
            with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_EXECUTED_BUILD'):
                SIM.verify_driver_loaded(
                    root, driver_loaded + [[str(extra_nm), _sha_file(extra_nm)]],
                    expected_compiled_tree=ct_sha, expected_non_dist=executed['non_dist'],
                )


class ProvenanceManifestTests(unittest.TestCase):
    """F12 4.1: mandatory schema & roster defined outside the manifest, plus checkout-root origin enforcement."""

    def _build_valid_manifest(self) -> tuple[Path, str, dict]:
        import importlib.util
        spec = importlib.util.spec_from_file_location('a2_identity_gen', R.REPO_ROOT / 'scripts' / 'a2_source_guard_identity.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        doc = mod.build(R.REPO_ROOT)
        tmp = Path(tempfile.mkdtemp())
        path = tmp / 'identity.json'
        path.write_text(json.dumps(doc, indent=1, sort_keys=True) + '\n')
        return path, _sha_file(path), doc

    def test_identity_generator_roster_matches_mandatory_roster(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('a2_identity_gen', R.REPO_ROOT / 'scripts' / 'a2_source_guard_identity.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.SCHEMA, R.IDENTITY_SCHEMA)
        self.assertEqual(mod.READERS, R.MANDATORY_READERS)
        self.assertEqual(mod.CHECKER, R.MANDATORY_CHECKER)
        self.assertEqual(mod.INPUTS, R.MANDATORY_INPUTS)

    def test_complete_v2_manifest_passes_and_emits_no_absolute_paths(self):
        path, sha, _ = self._build_valid_manifest()
        refusals, detail = R.provenance_check(sha, path, checkout_root=R.REPO_ROOT)
        self.assertEqual(refusals, [])
        self.assertEqual(detail['differences'], {})
        self.assertEqual(detail['incomplete'], {})
        for info in detail['loaded'].values():
            self.assertTrue(info['inside_checkout'])
            self.assertFalse(Path(info['origin']).is_absolute())

    def test_incomplete_manifest_refuses_identity_incomplete(self):
        path, _, doc = self._build_valid_manifest()
        doc['readers'].pop('gpu_engine.public_moves')
        path.write_text(json.dumps(doc, sort_keys=True))
        refusals, detail = R.provenance_check(_sha_file(path), path, checkout_root=R.REPO_ROOT)
        self.assertIn('REFUSE_IDENTITY_INCOMPLETE', refusals)
        self.assertIn('gpu_engine.public_moves', detail['incomplete']['readers']['missing'])

    def test_module_outside_checkout_root_refuses_reader_and_checker_identity(self):
        path, sha, _ = self._build_valid_manifest()
        with tempfile.TemporaryDirectory() as other_root:
            refusals, detail = R.provenance_check(sha, path, checkout_root=Path(other_root))
        self.assertIn('REFUSE_READER_IDENTITY', refusals)
        self.assertIn('REFUSE_CHECKER_IDENTITY', refusals)
        self.assertFalse(detail['loaded']['pokezero.own_moves']['inside_checkout'])
        self.assertIsNone(detail['loaded']['pokezero.own_moves']['origin'])

    def test_tampered_reader_checker_and_input_digests_refuse_by_name(self):
        for group, key, expected_code in (
            ('readers', 'pokezero.own_moves', 'REFUSE_READER_IDENTITY'),
            ('checker', 'gpu_engine.a2_source_guard_run', 'REFUSE_CHECKER_IDENTITY'),
            ('inputs', 'gpu_engine/a2_source_guard_registration.json', 'REFUSE_INPUT_IDENTITY'),
        ):
            with self.subTest(group=group, key=key):
                path, _, doc = self._build_valid_manifest()
                if group == 'inputs':
                    doc[group][key] = '0' * 64
                else:
                    doc[group][key]['sha256'] = '0' * 64
                path.write_text(json.dumps(doc, sort_keys=True))
                refusals, _ = R.provenance_check(_sha_file(path), path, checkout_root=R.REPO_ROOT)
                self.assertEqual(refusals, [expected_code])


def _spawn_worker_init_probe(args):
    """Top-level helper for spawned-process worker provenance test."""
    try:
        R._init_reader_worker(*args)
        return ('ok', R._WORKER_RECEIPT)
    except R.WorkerProvenanceError as error:
        return ('refused', error.refusals, error.detail)


class WorkerProvenanceTests(unittest.TestCase):
    """F12 4.2, 4.3, 4.4: parent-observed worker init, receipt binding, replay refusal, lazy imports,
    mandatory pressure_species, and fresh dex."""

    def _make_init_record(self, *, run_nonce: str, manifest_sha: str, modules_sha: str, runtime_sha: str,
                          worker_id: str = 'w-1', worker_nonce: str = 'n-1') -> dict:
        wr = R.compute_worker_receipt(
            manifest_sha256=manifest_sha, run_nonce=run_nonce, worker_id=worker_id,
            worker_nonce=worker_nonce, modules_sha256=modules_sha, runtime_sha256=runtime_sha,
        )
        return {
            'status': 'ready', 'worker_id': worker_id, 'worker_nonce': worker_nonce, 'run_nonce': run_nonce,
            'manifest_sha256': manifest_sha, 'modules_sha256': modules_sha, 'runtime_sha256': runtime_sha,
            'init_closure_sha256': 'c' * 64, 'worker_receipt': wr,
        }

    def test_valid_worker_receipt_unregistered_receipt_and_prior_run_replay(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            reg1 = R.WorkerRegistry(
                run_nonce='run-nonce-1', manifest_sha256='m' * 64,
                expected_modules_sha256='d' * 64, expected_runtime_sha256='r' * 64,
                init_dir=Path(tmp1),
            )
            init1 = self._make_init_record(
                run_nonce='run-nonce-1', manifest_sha='m' * 64, modules_sha='d' * 64, runtime_sha='r' * 64,
            )
            (Path(tmp1) / 'init-w-1.json').write_text(json.dumps(init1))
            reg1.ingest_init_dir()
            self.assertEqual(reg1.refusals(), [])
            self.assertEqual(reg1.verify_comparison_receipt({'worker_receipt': init1['worker_receipt']}), [])
            # Also accepts dataclass/object receipt with worker_receipt attribute
            self.assertEqual(reg1.verify_comparison_receipt(SimpleNamespace(worker_receipt=init1['worker_receipt'])), [])
            self.assertEqual(reg1.summary()['workers'][0]['units_processed'], 2)

            # Unregistered worker receipt refuses REFUSE_WORKER_PROVENANCE
            self.assertEqual(reg1.verify_comparison_receipt({'worker_receipt': 'e' * 64}), ['REFUSE_WORKER_PROVENANCE'])
            self.assertEqual(reg1.verify_comparison_receipt({'worker_receipt': None}), ['REFUSE_WORKER_PROVENANCE'])
            self.assertIn('REFUSE_WORKER_PROVENANCE', reg1.refusals())

            # Prior-run worker receipt replayed into Run 2 (new run_nonce) refuses BOTH init replay and receipt replay
            reg2 = R.WorkerRegistry(
                run_nonce='run-nonce-2', manifest_sha256='m' * 64,
                expected_modules_sha256='d' * 64, expected_runtime_sha256='r' * 64,
                init_dir=Path(tmp2),
            )
            (Path(tmp2) / 'replayed.json').write_text(json.dumps(init1))
            reg2.ingest_init_dir()
            self.assertEqual(reg2.verified_workers, {})
            self.assertEqual(reg2.verify_comparison_receipt({'worker_receipt': init1['worker_receipt']}),
                             ['REFUSE_WORKER_PROVENANCE'])
            self.assertIn('REFUSE_WORKER_PROVENANCE', reg2.refusals())

    def test_spawned_worker_with_different_reader_dependency_refuses_reader_identity(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('a2_identity_gen', R.REPO_ROOT / 'scripts' / 'a2_source_guard_identity.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        doc = mod.build(R.REPO_ROOT)
        doc['readers']['pokezero.own_moves']['sha256'] = '0' * 64
        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / 'identity.json'
            m_path.write_text(json.dumps(doc, sort_keys=True))
            m_sha = _sha_file(m_path)
            init_dir = Path(tmp) / 'init'
            init_dir.mkdir()
            ctx = multiprocessing.get_context('spawn')
            args = ('sets-24c80eef', tmp, {}, str(m_path), m_sha, 'nonce-x', str(R.REPO_ROOT), {}, str(init_dir), True)
            with ctx.Pool(1) as pool:
                outcome = pool.apply(_spawn_worker_init_probe, (args,))
            self.assertEqual(outcome[0], 'refused')
            self.assertIn('REFUSE_READER_IDENTITY', outcome[1])
            reg = R.WorkerRegistry(
                run_nonce='nonce-x', manifest_sha256=m_sha,
                expected_modules_sha256='0' * 64, expected_runtime_sha256='0' * 64,
                init_dir=init_dir,
            )
            reg.ingest_init_dir()
            self.assertIn('REFUSE_READER_IDENTITY', reg.refusals())

    def test_spawned_worker_loading_shadowed_reader_from_outside_checkout_refuses(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('a2_identity_gen', R.REPO_ROOT / 'scripts' / 'a2_source_guard_identity.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        doc = mod.build(R.REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / 'identity.json'
            m_path.write_text(json.dumps(doc, sort_keys=True))
            m_sha = _sha_file(m_path)
            init_dir = Path(tmp) / 'init'
            init_dir.mkdir()
            shadow = Path(tmp) / 'shadow_src' / 'pokezero'
            shadow.mkdir(parents=True)
            (shadow / '__init__.py').write_text('')
            (shadow / 'own_moves.py').write_text(
                'class OwnMoveHistory:\n'
                '    def __init__(self, **kw): pass\n'
                'def pressure_species(s): return frozenset()\n'
            )
            env = dict(os.environ, PYTHONPATH=f"{Path(tmp) / 'shadow_src'}:{R.REPO_ROOT / 'src'}:{R.REPO_ROOT}")
            code = (
                'import sys; from gpu_engine import a2_source_guard_run as R\n'
                'try:\n'
                '    R._init_reader_worker("sets-24c80eef", sys.argv[1], {}, sys.argv[2], sys.argv[3], '
                '"nonce-s", sys.argv[4], {}, sys.argv[5], True)\n'
                '    sys.exit(0)\n'
                'except R.WorkerProvenanceError as e:\n'
                '    print(",".join(e.refusals)); sys.exit(2)\n'
            )
            proc = subprocess.run(
                [sys.executable, '-c', code, tmp, str(m_path), m_sha, str(R.REPO_ROOT), str(init_dir)],
                env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn('REFUSE_READER_IDENTITY', proc.stdout)
            reg = R.WorkerRegistry(
                run_nonce='nonce-s', manifest_sha256=m_sha,
                expected_modules_sha256='0' * 64, expected_runtime_sha256='0' * 64,
                init_dir=init_dir,
            )
            reg.ingest_init_dir()
            self.assertIn('REFUSE_READER_IDENTITY', reg.refusals())

    def test_lazy_import_post_closure_detects_manifest_mismatch(self):
        old = (R._WORKER_RECEIPT, R._WORKER_CHECKOUT_ROOT, R._WORKER_MANIFEST, dict(R._WORKER_VERIFIED_CLOSURE))
        try:
            R._WORKER_RECEIPT = 'a' * 64
            R._WORKER_CHECKOUT_ROOT = R.REPO_ROOT
            R._WORKER_MANIFEST = {'readers': {'pokezero.own_moves': {'origin': 'src/pokezero/own_moves.py', 'sha256': '0' * 64}}}
            R._WORKER_VERIFIED_CLOSURE = {}
            with self.assertRaises(R.WorkerProvenanceError) as caught:
                R._verify_worker_post_closure()
            self.assertIn('REFUSE_READER_IDENTITY', caught.exception.refusals)
        finally:
            R._WORKER_RECEIPT, R._WORKER_CHECKOUT_ROOT, R._WORKER_MANIFEST = old[0], old[1], old[2]
            R._WORKER_VERIFIED_CLOSURE.clear()
            R._WORKER_VERIFIED_CLOSURE.update(old[3])

    def test_history_factory_unconditionally_requires_pressure_species(self):
        class OldHistory:
            def __init__(self, simulator_revision=None):
                self.simulator_revision = simulator_revision

        class BoundHistory:
            def __init__(self, *, simulator_revision, pressure_species):
                self.simulator_revision = simulator_revision
                self.pressure_species = pressure_species

        # Constructor lacking pressure_species must raise, never silently fall back
        fake_old = SimpleNamespace(OwnMoveHistory=OldHistory, pressure_species=lambda src: frozenset({'zapdos'}))
        with mock.patch.dict(sys.modules, {'pokezero.own_moves': fake_old}), mock.patch('pokezero.own_moves', fake_old):
            with self.assertRaises(TypeError):
                G.history_factory(object())

        # Integrated constructor receives both simulator_revision and pressure_species
        fake_bound = SimpleNamespace(OwnMoveHistory=BoundHistory, pressure_species=lambda src: frozenset({'suicune'}))
        with mock.patch.dict(sys.modules, {'pokezero.own_moves': fake_bound}), mock.patch('pokezero.own_moves', fake_bound):
            factory = G.history_factory(object())
            inst = factory()
        self.assertEqual(inst.simulator_revision, G.MECHANICS_REVISION)
        self.assertEqual(inst.pressure_species, frozenset({'suicune'}))

    def test_catalog_constructors_use_fresh_dex_never_cached(self):
        import pokezero.dex as dex_mod
        sentinel_dex = object()
        seen_calls = []

        def fake_fresh(root, *, node='node'):
            seen_calls.append((Path(root), node))
            return sentinel_dex

        def forbid_cached(*args, **kwargs):
            raise AssertionError('load_showdown_dex_cached must never be called by source guard catalog constructors')

        fake_moves = SimpleNamespace(names=('tackle',), device=SimpleNamespace(max_pp=[56], binding=[1]))
        with (
            mock.patch.object(dex_mod, 'load_showdown_dex', side_effect=fake_fresh),
            mock.patch.object(dex_mod, 'load_showdown_dex_cached', side_effect=forbid_cached),
            mock.patch('gpu_engine.public_belief.compile_source', return_value=object()),
            mock.patch('pokezero.set_source.category_vocabulary', return_value=object()),
            mock.patch('gpu_engine.public_moves.compile_moves', return_value=fake_moves),
            mock.patch('gpu_engine.v4_encoder.compile_encoder', return_value='enc'),
        ):
            G.real_catalog(object(), Path('/fake/mech'), Path('/fake/set'), node='/fake/node')
            G.compile_self_moves_catalog(object(), Path('/fake/mech'), Path('/fake/set'), node='/fake/node')
        self.assertEqual(seen_calls, [(Path('/fake/mech'), '/fake/node'), (Path('/fake/mech'), '/fake/node')])


class SourceArchiveProvenanceTests(unittest.TestCase):
    """F12 4.5 + Spec v3: verify V2_SOURCE_COMMIT, the source.json archive digest, delivered archive, and runner receipt."""

    def _make_archive_for_repo(self, dest: Path, *, omit: set[str] | None = None,
                               replace: dict[str, bytes] | None = None) -> str:
        omit = set(omit or ())
        replace = dict(replace or {})
        required = sorted(set(R.MANDATORY_READERS.values()) | set(R.MANDATORY_CHECKER.values()) | set(R.MANDATORY_INPUTS))
        with tarfile.open(dest, 'w:gz') as tf:
            for rel in required:
                if rel in omit:
                    continue
                if rel in replace:
                    payload = replace[rel]
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
                else:
                    tf.add(R.REPO_ROOT / rel, arcname=rel)
        return _sha_file(dest)

    def test_verified_source_record_and_archive_pass(self):
        commit = 'a' * 40
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / 'out'
            out_dir.mkdir()
            arch_path = run_dir / 'src.tgz'
            arch_sha = self._make_archive_for_repo(arch_path)
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': arch_sha}))
            env = {
                'V2_SOURCE_COMMIT': commit,
            }
            refusals, detail = R.source_archive_check(
                env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT,
                declared_commit=commit, declared_archive_sha256=arch_sha, archive_path=arch_path,
            )
            self.assertEqual(refusals, [])
            self.assertTrue(detail['source_record_verified'])
            self.assertTrue(detail['archive_verified'])

    def test_optional_archive_corrupted_refuses_mismatch(self):
        commit = 'a' * 40
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / 'out'
            out_dir.mkdir()
            env = {'V2_SOURCE_COMMIT': commit}

            # Corrupted tar bytes whose own digest matches source.json and declaration must still fail tar verification.
            bad_tar = run_dir / 'corrupted.tgz'
            bad_tar.write_bytes(b'not a valid gzip or tar archive payload')
            bad_sha = _sha_file(bad_tar)
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': bad_sha}))
            refusals, detail = R.source_archive_check(
                env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT,
                declared_commit=commit, declared_archive_sha256=bad_sha, archive_path=bad_tar,
            )
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)
            self.assertTrue(detail['source_record_verified'])
            self.assertFalse(detail['archive_verified'])
            self.assertEqual(detail['differences'].get('archive_file'), 'unreadable tar archive')

            # Archive altered after recording source.json also refuses with archive_verified=False.
            altered = run_dir / 'altered.tgz'
            good_sha = self._make_archive_for_repo(altered)
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': good_sha}))
            altered.write_bytes(altered.read_bytes() + b'corrupt')
            refusals, detail = R.source_archive_check(
                env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT,
                declared_commit=commit, declared_archive_sha256=good_sha, archive_path=altered,
            )
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)
            self.assertFalse(detail['archive_verified'])

    def test_optional_archive_missing_mandatory_member_refuses_mismatch(self):
        commit = 'a' * 40
        omitted = 'gpu_engine/a2_source_guard_obligations.py'
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / 'out'
            out_dir.mkdir()
            arch_path = run_dir / 'missing_member.tgz'
            arch_sha = self._make_archive_for_repo(arch_path, omit={omitted})
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': arch_sha}))
            refusals, detail = R.source_archive_check(
                env={'V2_SOURCE_COMMIT': commit}, out_dir=out_dir, checkout_root=R.REPO_ROOT,
                declared_commit=commit, declared_archive_sha256=arch_sha, archive_path=arch_path,
            )
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)
            self.assertTrue(detail['source_record_verified'])
            self.assertFalse(detail['archive_verified'])
            self.assertIn(omitted, detail['differences'].get('archive_members', []))

    def test_optional_archive_changed_mandatory_member_refuses_mismatch(self):
        commit = 'a' * 40
        changed = 'gpu_engine/a2_source_guard_obligations.py'
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / 'out'
            out_dir.mkdir()
            arch_path = run_dir / 'changed_member.tgz'
            original = (R.REPO_ROOT / changed).read_bytes()
            arch_sha = self._make_archive_for_repo(arch_path, replace={changed: original + b'\n# altered\n'})
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': arch_sha}))
            refusals, detail = R.source_archive_check(
                env={'V2_SOURCE_COMMIT': commit}, out_dir=out_dir, checkout_root=R.REPO_ROOT,
                declared_commit=commit, declared_archive_sha256=arch_sha, archive_path=arch_path,
            )
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)
            self.assertTrue(detail['source_record_verified'])
            self.assertFalse(detail['archive_verified'])
            self.assertIn(changed, detail['differences'].get('archive_members', []))

    def test_missing_and_mismatched_source_archive_evidence_refuse(self):
        commit = 'a' * 40
        arch = 'b' * 64
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out_dir = run_dir / 'out'
            out_dir.mkdir()
            # Missing env vars & source.json
            refusals, _ = R.source_archive_check(env={}, out_dir=out_dir, checkout_root=R.REPO_ROOT)
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISSING', refusals)

            # Env present, source.json missing
            env = {'V2_SOURCE_COMMIT': commit}
            refusals, _ = R.source_archive_check(env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT)
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISSING', refusals)

            # source.json disagrees with the declared archive digest
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': 'c' * 64}))
            refusals, _ = R.source_archive_check(env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT,
                                                 declared_archive_sha256=arch)
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)

            # source.json disagrees with the environment's commit
            (run_dir / 'source.json').write_text(json.dumps({'commit': 'd' * 40, 'archive_sha256': arch}))
            refusals, _ = R.source_archive_check(env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT)
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', refusals)

            # a qualifying check without a declared archive digest refuses
            (run_dir / 'source.json').write_text(json.dumps({'commit': commit, 'archive_sha256': arch}))
            refusals, _ = R.source_archive_check(env=env, out_dir=out_dir, checkout_root=R.REPO_ROOT, require_declared=True)
            self.assertIn('REFUSE_SOURCE_ARCHIVE_MISSING', refusals)


    def test_verify_qualifying_receipt_checks_qualifying_mutation_and_identities(self):
        commit, arch, tree = 'a' * 40, 'b' * 64, 'c' * 64
        guard_doc = {
            'schema': R.SCHEMA,
            'qualifying': True,
            'refusals': [],
            'error': None,
            'source_provenance': {
                'source_commit': commit, 'archive_sha256': arch,
                'source_record_verified': True, 'archive_verified': False,
                'source_tree_sha256_before': tree, 'source_tree_sha256_after': tree,
                'source_mutated': False,
            },
        }
        good_receipt = {
            'qualifying': True, 'source_mutated': False, 'commit': commit, 'archive_sha256': arch,
            'source_tree_sha256_before': tree, 'source_tree_sha256_after': tree,
            'status': 'exited', 'exit_status': 0,
        }
        self.assertEqual(R.verify_qualifying_receipt(guard_doc, good_receipt, declared_commit=commit, declared_archive_sha256=arch)[0], [])
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISSING', R.verify_qualifying_receipt(
            guard_doc, dict(good_receipt, qualifying=False), declared_commit=commit, declared_archive_sha256=arch)[0])
        self.assertIn('REFUSE_SOURCE_MUTATED', R.verify_qualifying_receipt(
            guard_doc, dict(good_receipt, source_mutated=True), declared_commit=commit, declared_archive_sha256=arch)[0])
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', R.verify_qualifying_receipt(
            guard_doc, dict(good_receipt, archive_sha256='f' * 64), declared_commit=commit, declared_archive_sha256=arch)[0])
        # the loaded checkout is bound to the runner's extracted source by content: a different tree refuses
        self.assertIn('REFUSE_SOURCE_ARCHIVE_MISMATCH', R.verify_qualifying_receipt(
            guard_doc, dict(good_receipt, source_tree_sha256_before='e' * 64, source_tree_sha256_after='e' * 64),
            declared_commit=commit, declared_archive_sha256=arch)[0])


class LiveDecemberRuntimeBindingTests(unittest.TestCase):
    """End-to-end F13 checks on the real December mechanics checkout and verified Node binary.
    Skips with a reason when ``POKEZERO_ENGINE_SHOWDOWN_ROOT`` or ``POKEZERO_NODE`` is not configured."""

    @classmethod
    def setUpClass(cls):
        root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        node_env = os.environ.get('POKEZERO_NODE')
        if not root or not Path(root).is_dir():
            raise unittest.SkipTest('POKEZERO_ENGINE_SHOWDOWN_ROOT not configured')
        if not node_env or not Path(node_env).is_file():
            raise unittest.SkipTest('POKEZERO_NODE not configured')
        cls.root = Path(root)
        cls.registration = json.loads(G.REGISTRATION.read_text())

    def test_compiled_tree_and_driver_loaded_verification_on_real_simulator(self):
        ct_sha, _ = C.compiled_dist_manifest(self.root)
        self.assertEqual(ct_sha, self.registration['compiled_tree_sha256'])
        node = SIM.node_identity()
        self.assertEqual(node['version'], C.NODE_VERSION)
        self.assertEqual(node['sha256'], C.NODE_SHA256)
        job = {
            'id': 'live-build-check',
            'format': SIM.FORMAT,
            'seed': SIM.seed(0),
            'p1': [{'species': 'Suicune', 'level': 74, 'ability': 'pressure', 'item': 'leftovers',
                    'moves': ['surf', 'icebeam', 'calmmind', 'substitute']}],
            'p2': [{'species': 'Ditto', 'level': 100, 'ability': 'limber', 'item': 'leftovers',
                    'moves': ['transform']}],
            'steps': [{'p1': 'use surf', 'p2': 'use transform'}],
        }
        receipt = {}
        results = SIM.simulate([job], self.root, node, workers=1,
                               expected_compiled_tree=self.registration['compiled_tree_sha256'],
                               build_receipt=receipt)
        self.assertEqual(len(results), 1)
        self.assertTrue(receipt['ok'])
        self.assertEqual(receipt['compiled_tree_sha256'], self.registration['compiled_tree_sha256'])
        self.assertGreater(receipt['files'], 0)

        # Wrong declared compiled_tree refuses via production SIM.simulate
        bad_receipt = {}
        with self.assertRaisesRegex(SIM.SimulatorError, 'REFUSE_EXECUTED_BUILD'):
            SIM.simulate([job], self.root, node, workers=1, expected_compiled_tree='0' * 64, build_receipt=bad_receipt)
        self.assertFalse(bad_receipt['ok'])

    def test_real_census_binds_executed_build_and_omits_node_path(self):
        source, weights, binding = C.bound_source('sets-24c80eef', self.root)
        census = C.build(source, self.root, self.root, weights=weights, lineage=binding)
        self.assertEqual(census['executed']['sha256'], self.registration['executed_sha256'])
        self.assertEqual(census['executed']['compiled_tree_sha256'], self.registration['compiled_tree_sha256'])
        self.assertEqual(census['node'], {'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256})
        serialized = json.dumps(census, sort_keys=True)
        self.assertNotIn('node_path', serialized)
        self.assertNotIn(str(Path(os.environ['POKEZERO_NODE']).resolve()), serialized)
        refusals, _ = R.executed_build_check(census, self.registration)
        self.assertEqual(refusals, [])


if __name__ == '__main__':
    unittest.main()
