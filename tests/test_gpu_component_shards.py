"""Component shards retain discovery blocks and fail closed."""
import ast
import contextlib
import hashlib
import io
import json
import os
import random
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

from scripts.run_gpu_component_shard import (
    partition_suite, run_suite, run_process_blocks, _valid_receipt, _digest, _resource_snapshot,
    _manifest, _isolation_units, _one_case_suite, _discover_modules, partition_tier, load_heavy_modules,
    load_extended_modules, HEAVY_MANIFEST, EXTENDED_MANIFEST,
    assign_weighted, load_light_weights, LIGHT_WEIGHTS, _child, main,
)


ROOT = Path(__file__).resolve().parents[1]


class ComponentShardTests(unittest.TestCase):
    def test_runtime_cache_boundaries_keep_class_inputs_and_failed_cases(self):
        # Exercise a real fixture hook through unittest without importing JAX, constructing a source session, or
        # executing the scientific test body: ColorChangeOwningTests' setUp releases compiled heaps before each case.
        path = ROOT / 'tests' / 'test_gpu_engine_color_change_owning.py'
        source = ast.parse(path.read_text())
        case = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'ColorChangeOwningTests')
        hooks = [node for node in case.body if isinstance(node, ast.FunctionDef) and node.name in ('setUp', 'release_compilers')]
        self.assertEqual(sorted(node.name for node in hooks), ['release_compilers', 'setUp'])
        events = []
        namespace = {
            'jax': mock.Mock(clear_caches=lambda: events.append('clear'),
                block_until_ready=lambda values: events.append(('ready', values))),
            'gc': mock.Mock(collect=lambda: events.append('collect')),
        }
        exec(compile(ast.Module(body=hooks, type_ignores=[]), str(path), 'exec'), namespace)
        shared_input = object()
        class Synthetic(unittest.TestCase):
            setUp = namespace['setUp']
            release_compilers = namespace['release_compilers']
            @classmethod
            def setUpClass(cls):
                events.append('class_setup')
                cls.prepared = shared_input
            def test_first(self):
                self.assertIs(self.prepared, shared_input)
                events.append('first')
                self.fail('intentional control')
            def test_second(self):
                self.assertIs(self.prepared, shared_input)
                events.append('second')
        result = unittest.TestResult()
        unittest.TestSuite([Synthetic('test_first'), Synthetic('test_second')]).run(result)
        release = [('ready', ()), 'clear', 'collect']
        self.assertEqual(events, ['class_setup', *release, 'first', *release, 'second'])
        self.assertEqual(result.testsRun, 2)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(result.errors, [])
        self.assertEqual(result.skipped, [])

    def isolated(self, root, index=0, count=1, resource_interval_seconds=0, isolate_standard_classes=(),
                 low_optimization_cases=()):
        # Actual fresh parent AND child interpreters, no mocked process runner
        # and no real component discovery/JAX imports in these tiny fixtures.
        code = """
import json, sys, unittest
from scripts.run_gpu_component_shard import run_process_blocks
suite = unittest.TestLoader().discover(sys.argv[1], 'test_gpu_engine*.py')
raise SystemExit(run_process_blocks(suite, int(sys.argv[2]), int(sys.argv[3]), start_dir=sys.argv[1],
    resource_interval_seconds=float(sys.argv[4]), isolate_standard_classes=json.loads(sys.argv[5]),
    low_optimization_cases=json.loads(sys.argv[6])))
"""
        environment = dict(os.environ)
        environment['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT), environment.get('PYTHONPATH', '')])
        result = subprocess.run([sys.executable, '-c', code, str(root), str(index), str(count),
            str(resource_interval_seconds), json.dumps(isolate_standard_classes), json.dumps(low_optimization_cases)],
            cwd=ROOT, env=environment, text=True, capture_output=True, timeout=30)
        summaries = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        terminal = [row for row in summaries if row.get('process_blocks_terminal')]
        self.assertEqual(len(terminal), 1, (result.returncode, result.stdout, result.stderr))
        return result, terminal[0]

    def test_low_optimization_is_only_in_named_original_case_process(self):
        from scripts.run_gpu_component_shard import LOW_OPTIMIZATION_XLA_FLAGS
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); log = root/'flags.jsonl'
            (root/'test_gpu_engine_flags.py').write_text(textwrap.dedent(f'''
                import json, os, unittest
                from pathlib import Path
                class Case(unittest.TestCase):
                    def setUp(self):
                        with Path({str(log)!r}).open('a') as stream:
                            stream.write(json.dumps(dict(case=self._testMethodName,
                                flags=os.environ.get('XLA_FLAGS'), pid=os.getpid()))+'\\n')
                    def test_heavy(self):pass
                    def test_light(self):pass
            '''))
            with mock.patch.dict(os.environ, {'XLA_FLAGS': 'canonical-parent-flags'}):
                result, terminal = self.isolated(root, low_optimization_cases=[
                    'test_gpu_engine_flags.Case.test_heavy'])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(terminal['passed'])
            self.assertEqual(terminal['expected_test_cases'], 2)
            self.assertEqual(terminal['tests_run'], 2)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row['case'] for row in rows], ['test_heavy', 'test_light'])
            self.assertEqual([row['flags'] for row in rows],
                [LOW_OPTIMIZATION_XLA_FLAGS, 'canonical-parent-flags'])
            self.assertNotEqual(rows[0]['pid'], rows[1]['pid'])

    def test_low_optimization_rejects_unknown_case_and_unsafe_custom_isolation(self):
        class Case(unittest.TestCase):
            def test_original(self):self.fail('must not run')
        identity = unittest.TestCase.id(Case('test_original'))
        class Custom(unittest.TestSuite):
            def run(self, result, debug=False):raise AssertionError('must not run')
        for suite, chosen in ((unittest.TestSuite([unittest.TestSuite([Case('test_original')])]), 'unknown'),
                              (unittest.TestSuite([Custom([Case('test_original')])]), identity)):
            with self.subTest(chosen=chosen), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError), mock.patch('subprocess.Popen') as launch:
                    run_process_blocks(suite, 0, 1, start_dir=folder, stream=io.StringIO(),
                        low_optimization_cases=[chosen])
                launch.assert_not_called()

    def test_low_optimization_keeps_original_duplicate_case_multiplicity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # unittest discovers both original class aliases. Keep both actual
            # case objects; never deduplicate or reload by their shared ID.
            (root/'test_gpu_engine_alias.py').write_text(textwrap.dedent('''
                import unittest
                class Case(unittest.TestCase):
                    def test_heavy(self):pass
                Alias = Case
            '''))
            result, terminal = self.isolated(root, low_optimization_cases=[
                'test_gpu_engine_alias.Case.test_heavy'])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(terminal['passed'])
            self.assertEqual(terminal['expected_test_cases'], 2)
            self.assertEqual(terminal['tests_run'], 2)
            self.assertEqual([row['case_index'] for row in terminal['blocks']], [0, 1])

    def test_real_standard_cases_have_fresh_heap_and_complete_original_fixture_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = root / 'events.jsonl'
            (root / 'test_gpu_engine_heavy.py').write_text(textwrap.dedent(f'''
                import json, os, unittest
                from pathlib import Path
                retained = []
                def emit(label):
                    with Path({str(log)!r}).open('a') as stream:
                        stream.write(json.dumps(dict(label=label, pid=os.getpid()))+'\\n')
                def setUpModule():
                    emit('module_setup')
                    unittest.addModuleCleanup(emit, 'module_cleanup')
                def tearDownModule():emit('module_teardown')
                class Case(unittest.TestCase):
                    @classmethod
                    def setUpClass(cls):
                        cls.prepared = object()
                        emit('class_setup')
                        cls.addClassCleanup(emit, 'class_cleanup')
                    @classmethod
                    def tearDownClass(cls):emit('class_teardown')
                    def setUp(self):
                        self.assertIsNotNone(self.prepared)
                        emit('case_setup')
                        self.addCleanup(emit, 'case_cleanup')
                    def tearDown(self):emit('case_teardown')
                    def test_a(self):
                        self.assertEqual(retained, [])
                        retained.append(bytearray(1024 * 1024))
                        emit('a')
                    def test_b(self):
                        self.assertEqual(retained, [])
                        emit('b')
            '''))
            result, terminal = self.isolated(root, resource_interval_seconds=0.02,
                isolate_standard_classes=['test_gpu_engine_heavy.Case'])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(terminal['passed'])
            self.assertEqual(terminal['selected_blocks'], [0])
            self.assertEqual(terminal['expected_test_cases'], 2)
            self.assertEqual(terminal['tests_run'], 2)
            self.assertEqual([row['case_index'] for row in terminal['blocks']], [0, 1])
            self.assertTrue(all(row['valid_terminal_receipt'] for row in terminal['blocks']))
            events = [json.loads(line) for line in log.read_text().splitlines()]
            pids = list(dict.fromkeys(row['pid'] for row in events))
            self.assertEqual(len(pids), 2)
            for pid, body in zip(pids, ('a', 'b')):
                self.assertEqual([row['label'] for row in events if row['pid'] == pid],
                    ['module_setup', 'class_setup', 'case_setup', body, 'case_teardown',
                     'case_cleanup', 'class_teardown', 'class_cleanup', 'module_teardown', 'module_cleanup'])

    def test_explicit_case_policy_keeps_custom_suites_and_package_load_tests_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = self.fixture(root)
            result, terminal = self.isolated(root, isolate_standard_classes=[
                'test_gpu_engine_alpha.Case', 'zz_shard_package.Case',
                'zz_shard_package.test_gpu_engine_nested.Case'])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(terminal['tests_run'], 5)
            self.assertEqual([row['case_index'] for row in terminal['blocks']], [None] * 3)
            events = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row['label'] for row in events],
                ['custom_reverse', 'alpha_b', 'alpha_a', 'beta', 'custom_package', 'package', 'nested'])
            self.assertEqual(len({row['pid'] for row in events}), 3)
            self.assertIn('custom_or_mixed_suite', result.stdout)

    def test_plain_load_tests_and_custom_case_run_keep_shared_fixture_state(self):
        for kind in ('module_load_tests', 'package_load_tests', 'custom_case_run'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                body = textwrap.dedent('''
                    import unittest
                    class Case(unittest.TestCase):
                        @classmethod
                        def setUpClass(cls):cls.counter = 0
                        def test_a(self):
                            type(self).counter += 1
                            self.assertEqual(self.counter, 1)
                        def test_b(self):
                            type(self).counter += 1
                            self.assertEqual(self.counter, 2)
                ''')
                if kind == 'custom_case_run':
                    body += '    def run(self, result):return super().run(result)\n'
                if kind == 'module_load_tests':
                    body += 'def load_tests(loader, tests, pattern):return tests\n'
                if kind == 'package_load_tests':
                    package = root / 'hook_package'; package.mkdir()
                    (package / '__init__.py').write_text(
                        'def load_tests(loader, tests, pattern):\n'
                        ' from .test_gpu_engine_hook import Case\n'
                        ' return loader.loadTestsFromTestCase(Case)\n')
                    (package / 'test_gpu_engine_hook.py').write_text(body)
                    name = 'hook_package.test_gpu_engine_hook.Case'
                else:
                    (root / 'test_gpu_engine_hook.py').write_text(body)
                    name = 'test_gpu_engine_hook.Case'
                result, terminal = self.isolated(root, isolate_standard_classes=[name])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(terminal['tests_run'], 2)
                self.assertEqual(len(terminal['blocks']), 1)
                self.assertIsNone(terminal['blocks'][0]['case_index'])
                self.assertIn('custom_case_run' if kind == 'custom_case_run' else 'load_tests', result.stdout)

    def test_case_policy_does_not_add_custom_suite_iteration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = root / 'events'
            (root / 'test_gpu_engine_iterator.py').write_text(textwrap.dedent(f'''
                import unittest
                from pathlib import Path
                def emit(label):
                    with Path({str(log)!r}).open('a') as stream:stream.write(label+'\\n')
                class Case(unittest.TestCase):
                    def test_a(self):emit('body_a')
                    def test_b(self):emit('body_b')
                class Custom(unittest.TestSuite):
                    def __iter__(self):
                        emit('custom_iterator')
                        return super().__iter__()
                def load_tests(loader, tests, pattern):return Custom([Case('test_a'), Case('test_b')])
            '''))
            original, _ = self.isolated(root)
            self.assertEqual(original.returncode, 0, original.stderr)
            expected = log.read_text().splitlines(); log.write_text('')
            opted_in, terminal = self.isolated(root, isolate_standard_classes=['test_gpu_engine_iterator.Case'])
            self.assertEqual(opted_in.returncode, 0, opted_in.stderr)
            self.assertEqual(log.read_text().splitlines(), expected)
            self.assertEqual(terminal['tests_run'], 2)
            self.assertIsNone(terminal['blocks'][0]['case_index'])

    def test_fresh_case_failure_skip_and_abrupt_exit_cannot_hide_other_cases(self):
        for body, expected_run in [("self.fail('control')", 2), ("self.skipTest('control')", 2),
                ('os._exit(0)', None), ('os._exit(7)', None), ('os.kill(os.getpid(), 15)', None)]:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); done = root / 'second_case_ran'
                (root / 'test_gpu_engine_disposition.py').write_text(
                    'import os, unittest\nfrom pathlib import Path\nclass Case(unittest.TestCase):\n'
                    f' def test_a(self):{body}\n def test_b(self):Path({str(done)!r}).touch()\n')
                result, terminal = self.isolated(root,
                    isolate_standard_classes=['test_gpu_engine_disposition.Case'])
                self.assertEqual(result.returncode, 1)
                self.assertFalse(terminal['passed'])
                self.assertEqual(terminal['expected_test_cases'], 2)
                self.assertEqual(terminal['tests_run'], expected_run)
                self.assertEqual(len(terminal['blocks']), 2)
                self.assertFalse(terminal['blocks'][0]['valid_terminal_receipt'])
                self.assertTrue(terminal['blocks'][1]['valid_terminal_receipt'])
                self.assertTrue(done.exists())

    def test_child_case_policy_drift_refuses_even_when_discovered_ids_stay_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); ran = root / 'body_ran'
            (root / 'test_gpu_engine_policy.py').write_text(textwrap.dedent(f'''
                import sys, unittest
                from pathlib import Path
                class Case(unittest.TestCase):
                    def test_a(self):Path({str(ran)!r}).touch()
                    def test_b(self):pass
                if '--_child-plan' in sys.argv:
                    Case.run = lambda self, result:unittest.TestCase.run(self, result)
            '''))
            result, terminal = self.isolated(root, isolate_standard_classes=['test_gpu_engine_policy.Case'])
            self.assertEqual(result.returncode, 1)
            self.assertFalse(terminal['passed'])
            self.assertIsNone(terminal['tests_run'])
            self.assertFalse(ran.exists())
            self.assertIn('case isolation policy differs', result.stderr)

    def test_fresh_case_fixture_errors_are_terminal_failures(self):
        for hook in ('setUpClass', 'tearDownClass', 'setUpModule', 'tearDownModule', 'class_cleanup'):
            with self.subTest(hook=hook), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                body = ('import unittest\ndef fail():raise RuntimeError("fixture control")\n'
                    'class Case(unittest.TestCase):\n def test_a(self):pass\n def test_b(self):pass\n')
                if hook in ('setUpModule', 'tearDownModule'):
                    body += f'def {hook}():fail()\n'
                elif hook == 'class_cleanup':
                    body += ' @classmethod\n def setUpClass(cls):cls.addClassCleanup(fail)\n'
                else:
                    body += f' @classmethod\n def {hook}(cls):fail()\n'
                (root / 'test_gpu_engine_fixture.py').write_text(body)
                result, terminal = self.isolated(root,
                    isolate_standard_classes=['test_gpu_engine_fixture.Case'])
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(terminal['passed'])
                self.assertEqual(terminal['expected_test_cases'], 2)
                self.assertEqual(terminal['tests_run'], 0 if hook in ('setUpClass', 'setUpModule') else 2)
                self.assertEqual(terminal['errors'], 2)
                self.assertEqual(len(terminal['blocks']), 2)
                self.assertTrue(all(not row['valid_terminal_receipt'] for row in terminal['blocks']))

    def test_fresh_case_receipt_requires_exact_authorized_case_and_original_block(self):
        cases = [dict(kind='case', type='fixture.Case', count=1, id='fixture.Case.test_' + suffix)
            for suffix in ('a', 'b')]
        block = dict(kind='suite', type='unittest.suite.TestSuite', count=2, children=cases)
        plan = dict(manifest=[block], execution_units=[dict(block_index=0, case_index=i) for i in range(2)])
        receipt = dict(schema='component-block-terminal.v1', plan_sha256=_digest(plan), block_index=0,
            case_index=0, block_manifest=block, declared_count=1, tests_run=1, observed_ids=[cases[0]['id']],
            failures=0, errors=0, skipped=0, expected_failures=0, unexpected_successes=0, successful=True)
        self.assertTrue(_valid_receipt(receipt, plan, 0, 0))
        for key, value in [('case_index', None), ('case_index', False), ('case_index', 1),
                ('observed_ids', [cases[1]['id']]), ('observed_ids', [cases[0]['id']] * 2),
                ('block_manifest', cases[0]), ('declared_count', 2), ('tests_run', 2)]:
            with self.subTest(key=key, value=value):
                self.assertFalse(_valid_receipt(dict(receipt, **{key:value}), plan, 0, 0))
        for index in (-1, True, 2):
            with self.subTest(index=index):
                self.assertFalse(_valid_receipt(receipt, plan, 0, index))
        unauthorized = dict(plan, execution_units=[])
        self.assertFalse(_valid_receipt(dict(receipt, plan_sha256=_digest(unauthorized)), unauthorized, 0, 0))

    def test_real_isolated_class_source_keeps_every_case_object_and_nested_manifests(self):
        # A real class whose low-optimization case isolates every case of it in the workflow.
        name, class_name = 'test_gpu_engine_color_change_owning', 'ColorChangeOwningTests'
        path = ROOT / 'tests' / (name + '.py')
        tree = ast.parse(path.read_text())
        case = next(node for node in tree.body if isinstance(node, ast.ClassDef)
            and node.name == class_name)
        count = sum(isinstance(node, ast.FunctionDef) and node.name.startswith('test') for node in case.body)
        self.assertGreater(count, 1)
        module = types.ModuleType(name); module.unittest = unittest
        # Method bodies remain unexecuted: no JAX/source fixture imports or setup.
        with mock.patch.dict(sys.modules, {name: module}):
            exec(compile(ast.Module(body=[case], type_ignores=[]), str(path), 'exec'), module.__dict__)
            suite = unittest.TestSuite([unittest.TestLoader().loadTestsFromTestCase(getattr(module, class_name))])
            original = list(next(iter(suite)))
            units, decisions = _isolation_units([suite], [0], [name + '.' + class_name])
            self.assertEqual(len(units), count)
            self.assertTrue(decisions[0]['case_isolation'])
            self.assertEqual([row['case_index'] for row in units], list(range(count)))
            ids = []
            for offset in range(count):
                selected = _one_case_suite(suite, offset)
                self.assertIs(next(iter(next(iter(selected)))), original[offset])
                ids.append(_manifest(selected)['children'][0]['children'][0]['id'])
            self.assertEqual(ids, [unittest.TestCase.id(case) for case in original])
            self.assertEqual(_manifest(suite)['count'], count)

    def test_resource_samples_preserve_real_success_skip_and_crash_dispositions(self):
        for body, expected, child_exit in [('pass', 0, 0), ("self.skipTest('control')", 1, 1),
                ('os._exit(7)', 1, 7), ('os.kill(os.getpid(), signal.SIGTERM)', 1, -15)]:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'test_gpu_engine_sample.py').write_text(
                    'import os, signal, time, unittest\nclass Case(unittest.TestCase):\n'
                    f' def test_sample(self):\n  time.sleep(0.12)\n  {body}\n')
                result, terminal = self.isolated(root, resource_interval_seconds=0.02)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertEqual(terminal['passed'], expected == 0)
                self.assertEqual(terminal['blocks'][0]['returncode'], child_exit)
                samples = [json.loads(line) for line in result.stdout.splitlines()
                    if line.startswith('{') and json.loads(line).get('resource_snapshot')]
                self.assertGreaterEqual(len(samples), 3)
                self.assertTrue(all(sample['process_block'] == 0 for sample in samples))
                self.assertTrue(all(sample['monotonic_ns'] > 0 for sample in samples))
                if child_exit in (7, -15):
                    self.assertIsNone(terminal['tests_run'])
                else:
                    self.assertEqual(terminal['tests_run'], 1)

    def test_linux_resource_samples_only_emit_allowed_numeric_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); proc = root / 'proc'; groups = root / 'cgroups'
            proc.mkdir(); groups.mkdir()
            (proc / 'meminfo').write_text('MemTotal: 1000 kB\nMemAvailable: 700 kB\nPrivate: 999 kB\n')
            (proc / 'vmstat').write_text('oom_kill 4\nprivate 999\n')
            for pid in (101, 102):
                folder = proc / str(pid); (folder / 'task' / str(pid)).mkdir(parents=True)
                stat = ['S'] + ['0'] * 21
                stat[1] = '101' if pid == 102 else '1'
                stat[11], stat[12], stat[19] = '123', '45', '999'
                (folder / 'stat').write_text(f'{pid} (PRIVATE_PROCESS_NAME) ' + ' '.join(stat))
                (folder / 'status').write_text('Name: PRIVATE_NAME\nVmRSS: 123 kB\nVmHWM: 234 kB\n'
                    'VmSize: 345 kB\nThreads: 6\nPrivate: 999\n')
                (folder / 'cmdline').write_text('PRIVATE_ARGUMENT')
                (folder / 'environ').write_text('PRIVATE_ENVIRONMENT')
                (folder / 'task' / str(pid) / 'children').write_text('102' if pid == 101 else '')
            (proc / '101' / 'cgroup').write_text('0::/PRIVATE_CGROUP_PATH\n')
            group = groups / 'PRIVATE_CGROUP_PATH'; group.mkdir()
            for name, value in [('memory.current', '500'), ('memory.peak', '900'),
                    ('memory.max', 'max'), ('memory.swap.current', '20'),
                    ('memory.events', 'oom 1\noom_kill 2\nprivate 999\n')]:
                (group / name).write_text(value)
            read_text = Path.read_text
            def checked_read(path, *args, **kwargs):
                self.assertNotIn(path.name, ('cmdline', 'environ'))
                return read_text(path, *args, **kwargs)
            with mock.patch.object(Path, 'read_text', autospec=True, side_effect=checked_read):
                sample = _resource_snapshot(101, 8, proc=proc, cgroups=groups)
            self.assertNotIn('PRIVATE', json.dumps(sample))
            self.assertEqual(sample['vm'], dict(total_bytes=1024000, available_bytes=716800, oom_kill=4))
            self.assertEqual(sample['cgroup'], dict(current_bytes=500, peak_bytes=900, swap_bytes=20, oom=1, oom_kill=2))
            self.assertEqual([row['pid'] for row in sample['processes']], [101, 102])
            for row in sample['processes']:
                self.assertEqual(row['user_ticks'], 123)
                self.assertEqual(row['system_ticks'], 45)
                self.assertEqual(row['start_ticks'], 999)
                self.assertEqual(row['rss_bytes'], 123 * 1024)
                self.assertEqual(row['peak_rss_bytes'], 234 * 1024)
                self.assertEqual(row['virtual_bytes'], 345 * 1024)
                self.assertEqual(row['threads'], 6)
                self.assertTrue(all(type(value) is int for value in row.values()))
            # Disappearing processes or unavailable Linux/cgroup counters do
            # not affect the block's assertions or exit status.
            missing = _resource_snapshot(404, 8, proc=root / 'missing', cgroups=groups)
            self.assertEqual((missing['processes'], missing['vm'], missing['cgroup']), ([], {}, {}))
            (proc / '101' / 'cgroup').write_text('0::/../../PRIVATE_ESCAPE\n')
            self.assertEqual(_resource_snapshot(101, 8, proc=proc, cgroups=groups)['cgroup'], {})

    def test_resource_sampling_interval_must_be_finite_and_nonnegative(self):
        for interval in (-1, float('nan'), float('inf')):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                run_process_blocks(None, 0, 1, start_dir='.', resource_interval_seconds=interval)

    def fixture(self, root):
        log = root / 'events.jsonl'
        emit = f"""
import json, os, sys, unittest
from pathlib import Path
def emit(label):
 with Path({str(log)!r}).open('a') as stream:
  stream.write(json.dumps(dict(label=label, pid=os.getpid(), exe=sys.executable))+'\\n')
"""
        (root / 'test_gpu_engine_alpha.py').write_text(emit + """
class Case(unittest.TestCase):
 def test_a(self):emit('alpha_a')
 def test_b(self):emit('alpha_b')
class Reverse(unittest.TestSuite):
 def run(self, result, debug=False):
  emit('custom_reverse')
  self._tests.reverse()
  return super().run(result, debug)
def load_tests(loader, tests, pattern):
 return Reverse([Case('test_a'), Case('test_b')])
""")
        (root / 'test_gpu_engine_beta.py').write_text(emit + """
class Case(unittest.TestCase):
 def test_ok(self):emit('beta')
""")
        package = root / 'zz_shard_package'
        package.mkdir()
        (package / '__init__.py').write_text(emit + """
class Case(unittest.TestCase):
 def test_package(self):emit('package')
class Custom(unittest.TestSuite):
 def run(self, result, debug=False):
  emit('custom_package')
  return super().run(result, debug)
def load_tests(loader, tests, pattern):
 from . import test_gpu_engine_nested
 return Custom([tests, loader.loadTestsFromModule(test_gpu_engine_nested)])
""")
        (package / 'test_gpu_engine_nested.py').write_text("""
import unittest
from . import emit
class Case(unittest.TestCase):
 def test_nested(self):emit('nested')
""")
        return log

    def test_real_process_blocks_keep_custom_run_load_tests_and_nested_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = self.fixture(root)
            result, terminal = self.isolated(root, resource_interval_seconds=0.02)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(terminal['passed'])
            self.assertEqual(terminal['selected_blocks'], [0, 1, 2])
            self.assertEqual(terminal['expected_test_cases'], 5)
            self.assertEqual(terminal['tests_run'], 5)
            self.assertEqual([row['tests_run'] for row in terminal['blocks']], [2, 1, 2])
            events = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([e['label'] for e in events],
                ['custom_reverse', 'alpha_b', 'alpha_a', 'beta', 'custom_package', 'package', 'nested'])
            self.assertEqual(len({e['pid'] for e in events}), 3)
            self.assertTrue(all(e['pid'] != os.getpid() and e['exe'] == sys.executable for e in events))
            self.assertEqual(len({events[i]['pid'] for i in (0, 1, 2)}), 1)
            self.assertEqual(len({events[i]['pid'] for i in (4, 5, 6)}), 1)

    def test_real_process_selection_preserves_original_top_level_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = self.fixture(root)
            result, terminal = self.isolated(root, 0, 2)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(terminal['selected_blocks'], [0, 2])
            self.assertEqual(terminal['tests_run'], 4)
            self.assertNotIn('beta', [json.loads(line)['label'] for line in log.read_text().splitlines()])

    def test_real_case_lookup_helper_named_id_does_not_override_discovered_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'test_gpu_engine_control.py').write_text(textwrap.dedent('''
                import unittest
                class Case(unittest.TestCase):
                 def id(self, name):return {'fixture': 7}[name]
                 def test_a(self):self.assertEqual(self.id('fixture'),7)
                 def test_b(self):pass
            '''))
            result,terminal=self.isolated(root)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue(terminal['passed'])
            self.assertEqual(terminal['expected_test_cases'],2)
            self.assertEqual(terminal['tests_run'],2)

    def test_real_process_skip_failure_empty_and_abrupt_exits_fail_closed(self):
        for label, body in [('skip', "self.skipTest('deliberate control')"),
                ('failure', "self.fail('deliberate control')"), ('exit_zero', 'os._exit(0)'),
                ('crash', 'os._exit(7)'), ('empty', 'pass')]:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = f"import os, unittest\nclass Case(unittest.TestCase):\n def test_control(self):{body}\n"
                if label == 'empty':
                    source += 'def load_tests(loader, tests, pattern):return unittest.TestSuite()\n'
                (root / 'test_gpu_engine_control.py').write_text(source)
                result, terminal = self.isolated(root)
                self.assertEqual(result.returncode, 1)
                self.assertFalse(terminal['passed'])
                self.assertFalse(terminal['blocks'][0]['valid_terminal_receipt'])
                if label in ('exit_zero', 'crash'):
                    self.assertIsNone(terminal['tests_run'])
                if label == 'skip':self.assertEqual(terminal['skipped'], 1)
                if label == 'failure':self.assertEqual(terminal['failures'], 1)

    def test_real_custom_run_dropping_or_repeating_cases_cannot_false_pass(self):
        for body, actual in [('self._tests[0](result)', 1),
                ('self._tests[0](result); self._tests[0](result)', 2)]:
            with self.subTest(body=body), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'test_gpu_engine_control.py').write_text(textwrap.dedent(f"""
                    import unittest
                    class Case(unittest.TestCase):
                     def test_a(self):pass
                     def test_b(self):pass
                    class Custom(unittest.TestSuite):
                     def run(self, result, debug=False):
                      {body}
                      return result
                    def load_tests(loader, tests, pattern):return Custom([Case('test_a'), Case('test_b')])
                """))
                result, terminal = self.isolated(root)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(terminal['expected_test_cases'], 2)
                self.assertEqual(terminal['tests_run'], actual)
                self.assertFalse(terminal['passed'])

    def test_real_child_rediscovery_identity_or_count_drift_refuses_before_running(self):
        for choice in ("[Case('test_b')]", "[Case('test_a'), Case('test_b')]"):
            with self.subTest(choice=choice), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'test_gpu_engine_control.py').write_text(textwrap.dedent(f"""
                    import sys, unittest
                    class Case(unittest.TestCase):
                     def test_a(self):pass
                     def test_b(self):pass
                    def load_tests(loader, tests, pattern):
                     cases = {choice} if '--_child-plan' in sys.argv else [Case('test_a')]
                     return unittest.TestSuite(cases)
                """))
                result, terminal = self.isolated(root)
                self.assertEqual(result.returncode, 1)
                self.assertFalse(terminal['passed'])
                self.assertIsNone(terminal['tests_run'])
                self.assertIn('rediscovery manifest/index/count differs', result.stderr)

    def test_terminal_receipt_requires_exact_plan_index_counts_and_observed_cases(self):
        manifest = dict(kind='case', type='fixture.Case', count=1, id='fixture.Case.test_ok')
        plan = dict(manifest=[manifest])
        good = dict(schema='component-block-terminal.v1', plan_sha256=_digest(plan), block_index=0,
            block_manifest=manifest, declared_count=1, tests_run=1, observed_ids=[manifest['id']],
            failures=0, errors=0, skipped=0, expected_failures=0, unexpected_successes=0, successful=True)
        self.assertTrue(_valid_receipt(good, plan, 0))
        for key, value in [('plan_sha256', 'wrong'), ('block_index', True), ('block_index', 1),
                ('declared_count', True), ('tests_run', 0), ('tests_run', 2), ('tests_run', True),
                ('observed_ids', []), ('observed_ids', [manifest['id']] * 2), ('skipped', 1),
                ('failures', 1), ('errors', 1), ('unexpected_successes', 1), ('successful', False)]:
            with self.subTest(key=key, value=value):
                self.assertFalse(_valid_receipt(dict(good, **{key:value}), plan, 0))
    def test_four_shards_cover_every_block_once_and_keep_custom_suites(self):
        called = []
        class Pass(unittest.TestCase):
            def runTest(self):
                pass
        class CustomSuite(unittest.TestSuite):
            def run(self, result, debug=False):
                called.append("custom")
                return super().run(result, debug)
        blocks = [CustomSuite([Pass(), Pass()])] + [
            unittest.TestSuite([Pass(), Pass()]) for _ in range(7)]
        original = unittest.TestSuite(blocks)
        parts = [partition_suite(original, i, 4) for i in range(4)]
        indices = [index for _, selected, _ in parts for index in selected]
        self.assertEqual(sorted(indices), list(range(8)))
        self.assertEqual(len(set(indices)), 8)
        self.assertEqual([suite.countTestCases() for suite, _, _ in parts], [4]*4)
        self.assertIs(next(iter(parts[0][0])), blocks[0])
        for suite, _, total in parts:
            self.assertEqual(total, 8)
            self.assertEqual(run_suite(suite, stream=io.StringIO()), 0)
        self.assertEqual(called, ["custom"])

    def test_original_discovery_retains_nested_packages_and_package_tests(self):
        source = "import unittest\nclass Case(unittest.TestCase):\n def test_ok(self):pass\n"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules), \
                mock.patch.object(sys, "path", sys.path.copy()):
            root = Path(tmp)
            (root / "test_gpu_engine_shard_fixture_flat.py").write_text(source)
            package = root / "shard_fixture_package"
            package.mkdir()
            (package / "__init__.py").write_text(source)
            (package / "test_gpu_engine_shard_fixture_nested.py").write_text(source)
            discovered = unittest.TestLoader().discover(str(root), "test_gpu_engine*.py")
            self.assertEqual(discovered.countTestCases(), 3)
            parts = [partition_suite(discovered, i, 2)[0] for i in range(2)]
            self.assertEqual(sum(suite.countTestCases() for suite in parts), 3)
            for suite in parts:
                self.assertEqual(run_suite(suite, stream=io.StringIO()), 0)

    def test_light_and_heavy_tiers_are_disjoint_complete_and_all_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules):   # the fixture modules leave with the directory
            root = Path(tmp); self.fixture(root)
            (root / 'test_gpu_engine_gamma.py').write_text('import unittest\nclass Case(unittest.TestCase):\n def test_g(self):pass\n')
            (root / 'test_gpu_engine_broken.py').write_text('raise ImportError("fixture import failure")\n')
            (root / 'test_gpu_engine_skipped.py').write_text('import unittest\nraise unittest.SkipTest("fixture import-time skip")\n')
            sys.path.insert(0, str(root))
            try:
                suite, modules = _discover_modules(dict(start_dir=str(root), pattern='test_gpu_engine*.py'))
            finally:
                sys.path.remove(str(root))
            self.assertEqual(modules, ['test_gpu_engine_alpha', 'test_gpu_engine_beta', 'test_gpu_engine_broken',
                                       'test_gpu_engine_gamma', 'test_gpu_engine_skipped', 'zz_shard_package'])
            # a heavy module that fails to import is still light: its import failure must fail per pull request
            heavy = frozenset({'test_gpu_engine_beta', 'zz_shard_package', 'test_gpu_engine_broken'})
            def tier(name, count):   # every shard of a tier, an empty shard (more shards than blocks) refused
                out = []
                for k in range(count):
                    try:out += partition_tier(suite, modules, k, count, name, heavy)[1]
                    except ValueError as error:self.assertIn('empty component shard', str(error))
                return out
            for count in (1, 2, 3):
                with self.subTest(count=count):
                    light, heavy_ix = tier('light', count), tier('heavy', count)
                    self.assertEqual(sorted(light), [0, 2, 3, 4]);self.assertEqual(sorted(heavy_ix), [1, 5])
                    self.assertEqual(len(light), len(set(light)));self.assertEqual(len(heavy_ix), len(set(heavy_ix)))
                    self.assertEqual(sorted(light + heavy_ix), list(range(len(modules))))
                    for k in range(count):   # the default tier is partition_suite's own selection
                        self.assertEqual(partition_tier(suite, modules, k, count)[1], partition_suite(suite, k, count)[1])
            with self.assertRaises(ValueError):partition_tier(suite, modules, 2, 3, 'heavy', heavy)   # an empty tier shard
            with self.assertRaisesRegex(ValueError, 'does not have'):partition_tier(suite, modules, 0, 1, 'light', heavy | {'test_gpu_engine_gone'})
            with self.assertRaises(ValueError):partition_tier(suite, modules[:-1] + [None], 0, 1, 'light', heavy)
            with self.assertRaises(ValueError):partition_tier(suite, modules, 0, 1, 'medium', heavy)

    def test_light_heavy_and_extended_tiers_are_disjoint_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules):   # the fixture modules leave with the directory
            root = Path(tmp); self.fixture(root)
            (root / 'test_gpu_engine_gamma.py').write_text('import unittest\nclass Case(unittest.TestCase):\n def test_g(self):pass\n')
            (root / 'test_gpu_engine_broken.py').write_text('raise ImportError("fixture import failure")\n')
            (root / 'test_gpu_engine_skipped.py').write_text('import unittest\nraise unittest.SkipTest("fixture import-time skip")\n')
            sys.path.insert(0, str(root))
            try:
                suite, modules = _discover_modules(dict(start_dir=str(root), pattern='test_gpu_engine*.py'))
            finally:
                sys.path.remove(str(root))
            heavy = frozenset({'test_gpu_engine_beta', 'zz_shard_package'})
            # an extended module that fails to import is light too: its import failure must fail per pull request
            extended = frozenset({'test_gpu_engine_gamma', 'test_gpu_engine_broken'})
            def tier(name, count):
                out = []
                for k in range(count):
                    try:out += partition_tier(suite, modules, k, count, name, heavy, extended)[1]
                    except ValueError as error:self.assertIn('empty component shard', str(error))
                return out
            for count in (1, 2, 3):
                with self.subTest(count=count):
                    got = {name: tier(name, count) for name in ('light', 'heavy', 'extended')}
                    self.assertEqual({name: sorted(ix) for name, ix in got.items()},
                                     dict(light=[0, 2, 4], heavy=[1, 5], extended=[3]))
                    every = [i for ix in got.values() for i in ix]   # each block in exactly one tier, none dropped
                    self.assertEqual(sorted(every), list(range(len(modules))))
            # without an extended manifest the light tier is unchanged
            self.assertEqual(partition_tier(suite, modules, 0, 1, 'light', heavy)[1], [0, 2, 3, 4])
            with self.assertRaisesRegex(ValueError, 'both the heavy and extended'):
                partition_tier(suite, modules, 0, 1, 'light', heavy, extended | {'test_gpu_engine_beta'})
            with self.assertRaisesRegex(ValueError, 'extended manifest names modules discovery does not have'):
                partition_tier(suite, modules, 0, 1, 'extended', heavy, extended | {'test_gpu_engine_gone'})

    def test_fresh_process_honors_nightly_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = self.fixture(root)
            code = """
import sys, unittest
from scripts.run_gpu_component_shard import run_process_blocks
suite = unittest.TestLoader().discover(sys.argv[1], 'test_gpu_engine*.py')
raise SystemExit(run_process_blocks(suite, 0, 1, start_dir=sys.argv[1], tier='light',
    excluded={'test_gpu_engine_beta'}))
"""
            result = subprocess.run([sys.executable, '-c', code, str(root)], cwd=ROOT,
                                    text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            events = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([event['label'] for event in events],
                             ['custom_reverse', 'alpha_b', 'alpha_a', 'custom_package', 'package', 'nested'])

    def test_real_extended_process_blocks_run_only_their_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = self.fixture(root)
            code = """
import json, sys, unittest
from scripts.run_gpu_component_shard import run_process_blocks
suite = unittest.TestLoader().discover(sys.argv[1], 'test_gpu_engine*.py')
raise SystemExit(run_process_blocks(suite, 0, 1, start_dir=sys.argv[1], tier=sys.argv[2],
    heavy=frozenset({'test_gpu_engine_beta'}), extended=frozenset({'test_gpu_engine_alpha'})))
"""
            environment = dict(os.environ)
            environment['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT), environment.get('PYTHONPATH', '')])
            seen = {}
            for tier in ('light', 'heavy', 'extended'):
                result = subprocess.run([sys.executable, '-c', code, str(root), tier], cwd=ROOT, env=environment, text=True,
                                        capture_output=True, timeout=30)
                terminal = [json.loads(l) for l in result.stdout.splitlines() if l.startswith('{') and 'process_blocks_terminal' in l]
                self.assertEqual(result.returncode, 0, result.stderr);self.assertTrue(terminal[0]['passed'])
                seen[tier] = terminal[0]['selected_blocks']
            self.assertEqual(seen, dict(light=[2], heavy=[1], extended=[0]))
            labels = [json.loads(line)['label'] for line in log.read_text().splitlines()]
            self.assertEqual(labels.count('alpha_a'), 1);self.assertEqual(labels.count('beta'), 1);self.assertEqual(labels.count('nested'), 1)

    def test_real_tiered_process_blocks_run_only_their_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); log = self.fixture(root)
            code = """
import json, sys, unittest
from scripts.run_gpu_component_shard import run_process_blocks
suite = unittest.TestLoader().discover(sys.argv[1], 'test_gpu_engine*.py')
raise SystemExit(run_process_blocks(suite, 0, 1, start_dir=sys.argv[1], tier=sys.argv[2], heavy=frozenset({'test_gpu_engine_beta'})))
"""
            environment = dict(os.environ)
            environment['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT), environment.get('PYTHONPATH', '')])
            seen = {}
            for tier in ('light', 'heavy'):
                result = subprocess.run([sys.executable, '-c', code, str(root), tier], cwd=ROOT, env=environment, text=True,
                                        capture_output=True, timeout=30)
                terminal = [json.loads(l) for l in result.stdout.splitlines() if l.startswith('{') and 'process_blocks_terminal' in l]
                self.assertEqual(result.returncode, 0, result.stderr);self.assertTrue(terminal[0]['passed'])
                seen[tier] = terminal[0]['selected_blocks']
            self.assertEqual(seen, dict(light=[0, 2], heavy=[1]))
            labels = [json.loads(line)['label'] for line in log.read_text().splitlines()]
            self.assertEqual(labels.count('beta'), 1);self.assertEqual(labels.count('nested'), 1)

    def test_heavy_manifest_names_existing_unique_modules_with_their_measurements(self):
        heavy = load_heavy_modules()
        self.assertTrue(heavy)
        for name in heavy:
            self.assertTrue((ROOT / 'tests' / f'{name}.py').is_file(), name)
        data = json.loads(HEAVY_MANIFEST.read_text())
        for entry in data['modules']:
            self.assertIn(entry['reason'], ('wall', 'memory', 'wall+memory'), entry['module'])
        for bad in ({'schema': 'x', 'modules': [{'module': 'test_gpu_engine_a'}]}, {'schema': 'gpu-component-heavy.v1', 'modules': []},
                    {'schema': 'gpu-component-heavy.v1', 'modules': [{'module': 'test_gpu_engine_a'}, {'module': 'test_gpu_engine_a'}]},
                    {'schema': 'gpu-component-heavy.v1', 'modules': [{'module': 'other_a'}]},
                    {'schema': 'gpu-component-heavy.v1', 'modules': ['test_gpu_engine_a']}):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'heavy.json';path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):load_heavy_modules(path)

    def test_extended_manifest_names_existing_light_modules_disjoint_from_heavy(self):
        extended, heavy = load_extended_modules(), load_heavy_modules()
        self.assertTrue(extended);self.assertFalse(extended & heavy)
        for name in extended:   # discovery has every listed module (checked by file, without importing the engine)
            self.assertTrue((ROOT / 'tests' / f'{name}.py').is_file(), name)
        data = json.loads(EXTENDED_MANIFEST.read_text())
        self.assertEqual([e['module'] for e in data['modules']], sorted(e['module'] for e in data['modules']))
        self.assertEqual(sorted(e['rank'] for e in data['modules']), list(range(1, len(data['modules']) + 1)))
        for entry in data['modules']:
            self.assertEqual(entry['reason'], 'pull-request wall budget', entry['module'])
            if 'hosted_wall_min' in entry:
                # Hosted rebalancing records the actual containing-shard memory
                # gate; it must not relabel that measurement as an isolated peak.
                self.assertNotIn('isolated_wall_min', entry)
                self.assertNotIn('isolated_peak_gib', entry)
                self.assertGreater(entry['hosted_wall_min'], 0, entry['module'])
                self.assertGreater(entry['hosted_shard_peak_gib'], 0, entry['module'])
                self.assertLessEqual(entry['hosted_shard_peak_gib'], entry['hosted_shard_bar_gib'], entry['module'])
                self.assertLessEqual(entry['hosted_shard_bar_gib'], 12, entry['module'])
                self.assertGreater(entry['hosted_run_id'], 0)
                self.assertGreater(entry['hosted_job_id'], 0)
                self.assertRegex(entry['hosted_head'], r'^[0-9a-f]{40}$')
                self.assertIn('complete containing shard', entry['measurement_scope'])
            else:
                self.assertLessEqual(entry['isolated_wall_min'], 10, entry['module'])
                self.assertLessEqual(entry['isolated_peak_gib'], 10.5, entry['module'])
        for bad in ({'schema': 'gpu-component-heavy.v1', 'modules': [{'module': 'test_gpu_engine_a'}]},
                    {'schema': 'gpu-component-extended.v1', 'modules': []},
                    {'schema': 'gpu-component-extended.v1', 'modules': [{'module': 'test_gpu_engine_a'}, {'module': 'test_gpu_engine_a'}]},
                    {'schema': 'gpu-component-extended.v1', 'modules': [{'module': 'other_a'}]},
                    {'schema': 'gpu-component-extended.v1', 'modules': ['test_gpu_engine_a']}):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'extended.json';path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):load_extended_modules(path)

    def test_extended_tier_runs_nightly_and_by_hand(self):
        workflow = (ROOT / '.github' / 'workflows' / 'gpu-engine-components-extended.yml').read_text()
        self.assertEqual(workflow.count('python scripts/run_gpu_component_shard.py'), 1)
        self.assertIn("python scripts/run_gpu_component_shard.py --tier extended --index '${{ matrix.shard }}' --count 4"
                      " --process-blocks", workflow)
        self.assertIn('        shard: [0, 1, 2, 3]\n', workflow)
        triggers = workflow[workflow.index('\non:\n'):workflow.index('\npermissions:')]
        self.assertNotIn('push:', triggers)
        self.assertIn('  workflow_dispatch:\n', triggers)
        self.assertIn('  workflow_call:\n', triggers)
        self.assertNotIn('pull_request:', triggers)
        nightly = (ROOT / '.github' / 'workflows' / 'ci-nightly.yml').read_text()
        self.assertIn('  schedule:', nightly)
        self.assertIn('    uses: ./.github/workflows/gpu-engine-components-extended.yml', nightly)
        self.assertIn('python scripts/run_component_memory_check.py', workflow)   # the same memory gate as the light tier
        self.assertEqual(workflow.count('runs-on: ubuntu-latest'), 2)
        light = (ROOT / '.github' / 'workflows' / 'gpu-engine-components.yml').read_text()
        # Moving a module must preserve every existing case-specific compiler setting.
        cases = re.findall(r'--low-optimization-case (test_gpu_engine_\S+)', light)
        self.assertTrue(cases)
        expected = {case for case in cases if case.split('.')[0] in load_extended_modules()}
        actual = re.findall(r'--low-optimization-case (test_gpu_engine_\S+)', workflow)
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(set(actual), expected)

    def test_nightly_light_excludes_archival_and_manual_modules(self):
        workflow = (ROOT / '.github' / 'workflows' / 'gpu-engine-components.yml').read_text()
        self.assertNotIn('pull_request:', workflow)
        self.assertIn('    uses: ./.github/workflows/gpu-engine-components.yml',
                      (ROOT / '.github' / 'workflows' / 'ci-nightly.yml').read_text())
        cases = unittest.TestSuite([unittest.FunctionTestCase(lambda: None) for _ in range(4)])
        modules = ['test_gpu_engine_live', 'test_gpu_engine_archive',
                   'test_gpu_engine_extended', 'test_gpu_engine_heavy']
        kwargs = dict(heavy={modules[3]}, extended={modules[2]})
        _, indices, _ = partition_tier(cases, modules, 0, 1, 'light', **kwargs)
        self.assertEqual(indices, [0, 1])
        _, indices, _ = partition_tier(cases, modules, 0, 1, 'light', excluded={modules[1]}, **kwargs)
        self.assertEqual(indices, [0])
        with self.assertRaises(ValueError):
            partition_tier(cases, modules, 0, 1, 'extended', excluded={modules[2]}, **kwargs)

    def test_invalid_partition_and_empty_discovery_fail(self):
        suite = unittest.TestSuite([unittest.TestSuite()])
        for index, count in ((0, 0), (0, True), (True, 4), (-1, 4), (4, 4)):
            with self.subTest(index=index, count=count), self.assertRaises(ValueError):
                partition_suite(suite, index, count)
        with self.assertRaisesRegex(ValueError, "empty"):
            partition_suite(unittest.TestSuite(), 0, 4)

    def test_runner_rejects_failure_skip_and_zero_tests(self):
        class Pass(unittest.TestCase):
            def runTest(self):
                pass
        class Fail(unittest.TestCase):
            def runTest(self):
                self.fail("deliberate control")
        class Skip(unittest.TestCase):
            @unittest.skip("deliberate control")
            def runTest(self):
                pass
        for cases, expected in (([Pass()], 0), ([Fail()], 1), ([Skip()], 1), ([], 1)):
            with self.subTest(expected=expected, cases=len(cases)):
                self.assertEqual(run_suite(unittest.TestSuite(cases), stream=io.StringIO()), expected)


LIGHT_WORKFLOW = ROOT / '.github' / 'workflows' / 'gpu-engine-components.yml'
NIGHTLY_EXCLUSIONS = ROOT / 'tests' / 'gpu_component_nightly_exclusions.json'
LIGHT_SHARD_BUDGET_SECONDS = 6600   # 110 minutes: 40 minutes of headroom under the light job's 150-minute limit
REMEDY = ('Re-measure the light shards and regenerate tests/gpu_component_light_weights.json, or raise the light '
          "workflow's --count and its matrix together. Never raise the 150-minute job limit.")
LIGHT_COMMAND = re.compile(r"python scripts/run_gpu_component_shard\.py --tier light --index '\$\{\{ matrix\.shard \}\}'"
                           r" --count (\d+) --weights (\S+) --process-blocks")


def light_eligible_modules():
    """The light tier's eligible module names, from files and manifests alone (no test module is imported):
    sorted tests/test_gpu_engine*.py stems, minus the heavy and extended manifests' modules, minus the nightly
    exclusions' historical and manual lists. For importable modules this is partition_tier's light eligible set,
    because discovery of tests/ yields one block per such file, named by its stem."""
    heavy, extended = load_heavy_modules(), load_extended_modules()
    exclusions = json.loads(NIGHTLY_EXCLUSIONS.read_text())
    omitted = set(heavy) | set(extended) | set(exclusions['historical']) | set(exclusions['manual'])
    stems = sorted(path.stem for path in (ROOT / 'tests').glob('test_gpu_engine*.py'))
    return [stem for stem in stems if stem not in omitted]


class WeightedShardTests(unittest.TestCase):
    MODULES = ['test_gpu_engine_a', 'test_gpu_engine_b', 'test_gpu_engine_c', 'test_gpu_engine_d']
    SECONDS = {'test_gpu_engine_a': 10, 'test_gpu_engine_b': 1, 'test_gpu_engine_c': 1, 'test_gpu_engine_d': 10}

    def write_table(self, folder, modules=None, default=5, name='weights.json', **extra):
        path = Path(folder) / name
        path.write_text(json.dumps(dict(schema='gpu-component-light-weights.v1', default_seconds=default,
            modules=self.SECONDS if modules is None else modules, **extra)))
        return path

    def suite(self, modules=None):
        # One plain block per module, each a single FunctionTestCase: no JAX, no discovery.
        blocks = []
        for name in (self.MODULES if modules is None else modules):
            def case():
                pass
            case.__name__ = case.__qualname__ = name.replace('test_gpu_engine_', 'case_')
            blocks.append(unittest.TestSuite([unittest.FunctionTestCase(case)]))
        return unittest.TestSuite(blocks)

    # ---- the pure packing function

    def test_weighted_assignment_is_a_disjoint_exact_cover_ascending_per_bin(self):
        generator = random.Random(20261221)
        for trial in range(40):
            names = [f'test_gpu_engine_m{i}' for i in range(generator.randrange(0, 60))]
            weights = {name: generator.randrange(0, 500) for name in names if generator.random() < 0.8}
            count = generator.randrange(1, 9)
            with self.subTest(trial=trial, items=len(names), count=count):
                bins = assign_weighted(names, count, weights, 177)
                self.assertEqual(len(bins), count)
                every = [position for positions in bins for position in positions]
                self.assertEqual(sorted(every), list(range(len(names))))
                self.assertEqual(len(every), len(set(every)))
                for positions in bins:
                    self.assertEqual(positions, sorted(set(positions)))

    def test_weighted_assignment_is_deterministic_and_independent_of_input_order(self):
        generator = random.Random(7)
        names = [f'test_gpu_engine_m{i}' for i in range(50)]
        weights = {name: generator.choice((0, 5, 5, 60, 600)) for name in names}
        first = assign_weighted(names, 6, weights, 30)
        self.assertEqual(assign_weighted(list(names), 6, dict(weights), 30), first)
        shuffled = names[:]
        generator.shuffle(shuffled)
        again = assign_weighted(shuffled, 6, weights, 30)
        # Unique names: the placement order is (-weight, name), so each bin holds the same names in any input order.
        self.assertEqual([sorted(shuffled[p] for p in positions) for positions in again],
                         [sorted(names[p] for p in positions) for positions in first])

    def test_weighted_assignment_balance_is_within_the_largest_single_weight(self):
        generator = random.Random(1690)
        for trial in range(60):
            names = [f'test_gpu_engine_m{i}' for i in range(generator.randrange(1, 80))]
            weights = {name: generator.choice((generator.randrange(0, 50), generator.randrange(0, 3500))) for name in names}
            count = generator.randrange(1, 30)
            with self.subTest(trial=trial, items=len(names), count=count):
                bins = assign_weighted(names, count, weights, 1)
                totals = [sum(weights[names[p]] for p in positions) for positions in bins]
                self.assertLessEqual(max(totals) - min(totals), max(weights.values()))
                self.assertEqual(sum(totals), sum(weights.values()))

    def test_weighted_assignment_unknown_names_ties_and_repeated_names(self):
        # unknown names weigh the default: b(7) and c(7) first, by name, then a(5)
        self.assertEqual(assign_weighted(['a', 'b', 'c'], 3, {'a': 5}, 7), [[1], [2], [0]])
        # equal weights: name order, then the lowest bin index among equal totals
        self.assertEqual(assign_weighted(['c', 'a', 'b'], 2, {}, 1), [[0, 1], [2]])
        # zero-weight items never raise a total, so both land on the same least-loaded bin (the lowest index)
        self.assertEqual(assign_weighted(['a', 'b'], 3, {'a': 0, 'b': 0}, 1), [[0, 1], [], []])
        # a repeated name is ordered by its position, so the result stays a function of the input
        self.assertEqual(assign_weighted(['x', 'x', 'y'], 2, {'x': 3, 'y': 3}, 1), [[0, 2], [1]])
        self.assertEqual(assign_weighted(['x', 'x', 'y'], 2, {'x': 3, 'y': 3}, 1),
                         assign_weighted(('x', 'x', 'y'), 2, {'x': 3, 'y': 3}, 1))
        self.assertEqual(assign_weighted([], 2, {}, 1), [[], []])
        self.assertEqual(assign_weighted(['a'], 2, {}, 1), [[0], []])

    def test_weighted_assignment_refuses_invalid_inputs(self):
        good = dict(names=['a', 'b'], count=2, weights={'a': 1}, default=1)
        for key, value in [('count', 0), ('count', -1), ('count', True), ('count', 1.5), ('count', None),
                ('default', 0), ('default', -3), ('default', True), ('default', 2.0), ('default', None),
                ('weights', None), ('weights', [('a', 1)]), ('weights', {'a': -1}), ('weights', {'a': True}),
                ('weights', {'a': 1.5}), ('weights', {'a': '3'}), ('weights', {1: 2}),
                ('names', ['a', 3]), ('names', [None]), ('names', 'ab'), ('names', b'ab')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                assign_weighted(**dict(good, **{key: value}))

    # ---- the table loader

    def test_light_weights_loader_returns_table_default_and_file_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_table(folder, measured=dict(tier='light'))
            table, default, digest = load_light_weights(path)
            self.assertEqual(table, self.SECONDS)
            self.assertEqual(default, 5)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_light_weights_loader_refuses_malformed_tables(self):
        good = dict(schema='gpu-component-light-weights.v1', default_seconds=5, modules={'test_gpu_engine_a': 1})
        bad = [[1, 2], dict(good, schema='gpu-component-heavy.v1'), {k: v for k, v in good.items() if k != 'schema'},
               {k: v for k, v in good.items() if k != 'default_seconds'}, dict(good, default_seconds=0),
               dict(good, default_seconds=-1), dict(good, default_seconds=True), dict(good, default_seconds=1.5),
               {k: v for k, v in good.items() if k != 'modules'}, dict(good, modules=['test_gpu_engine_a']),
               dict(good, modules={'test_gpu_engine_a': -1}), dict(good, modules={'test_gpu_engine_a': True}),
               dict(good, modules={'test_gpu_engine_a': 2.5}), dict(good, modules={'test_gpu_engine_a': '2'}),
               dict(good, modules={'other_a': 1}), dict(good, modules={'test_gpu_engine-a': 1})]
        for number, data in enumerate(bad):
            with self.subTest(number=number), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'weights.json'
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load_light_weights(path)

    # ---- partition_tier with weights

    def test_partition_tier_weights_are_light_only_and_none_keeps_the_stride(self):
        modules = self.MODULES + ['test_gpu_engine_h', 'test_gpu_engine_x']
        suite = self.suite(modules)
        tiers = dict(heavy={'test_gpu_engine_h'}, extended={'test_gpu_engine_x'})
        weights = (dict(self.SECONDS), 5)
        for tier in ('all', 'heavy', 'extended'):
            with self.subTest(tier=tier), self.assertRaisesRegex(ValueError, 'duration weights require the light tier'):
                partition_tier(suite, modules, 0, 1, tier, weights=weights, **tiers)
        eligible = [0, 1, 2, 3]
        for count in (1, 2, 3, 4):
            for k in range(count):
                with self.subTest(count=count, shard=k):
                    self.assertEqual(partition_tier(suite, modules, k, count, 'light', weights=None, **tiers)[1],
                                     eligible[k::count])
        for bad in ({'test_gpu_engine_a': 1}, [dict(self.SECONDS), 5], (dict(self.SECONDS),), (dict(self.SECONDS), 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                partition_tier(suite, modules, 0, 1, 'light', weights=bad, **tiers)

    def test_partition_tier_weights_pack_the_same_eligible_blocks(self):
        modules = self.MODULES + ['test_gpu_engine_h', 'test_gpu_engine_x']
        suite = self.suite(modules)
        tiers = dict(heavy={'test_gpu_engine_h'}, extended={'test_gpu_engine_x'})
        weights = (dict(self.SECONDS), 5)
        # a(10), d(10), b(1), c(1): a -> 0, d -> 1, b -> 0 (tie, lowest bin), c -> 1
        self.assertEqual([partition_tier(suite, modules, k, 2, 'light', weights=weights, **tiers)[1] for k in range(2)],
                         [[0, 1], [2, 3]])
        self.assertEqual([partition_tier(suite, modules, k, 2, 'light', **tiers)[1] for k in range(2)], [[0, 2], [1, 3]])
        # exclusions and tier membership are applied first, exactly as without weights
        got = [partition_tier(suite, modules, k, 2, 'light', excluded={'test_gpu_engine_c'}, weights=weights, **tiers)
               for k in range(2)]
        self.assertEqual([indices for _, indices, _ in got], [[0, 1], [3]])
        self.assertEqual([total for _, _, total in got], [6, 6])
        self.assertIs(next(iter(got[1][0])), list(suite)[3])
        with self.assertRaisesRegex(ValueError, 'empty component shard'):
            partition_tier(suite, modules, 4, 5, 'light', weights=weights, **tiers)

    # ---- plan and child agreement

    def child_plan(self, folder, selected, **extra):
        suite = self.suite()
        plan = dict(schema='component-block-plan.v1', discovery=dict(start_dir=str(folder), pattern='test_gpu_engine*.py'),
            index=0, count=2, selected_blocks=selected, manifest=[_manifest(block) for block in suite],
            low_optimization_cases=[], isolate_standard_classes=[],
            execution_units=[dict(block_index=i, case_index=None) for i in selected], isolation_decisions=[],
            tier='light', heavy_modules=[], extended_modules=[], **extra)
        path = Path(folder) / 'plan.json'
        path.write_text(json.dumps(plan, sort_keys=True) + '\n')
        return path, _digest(plan)

    def test_child_repacks_with_the_planned_table_and_refuses_the_stride(self):
        with tempfile.TemporaryDirectory() as folder:
            table = self.write_table(folder)
            digest = hashlib.sha256(table.read_bytes()).hexdigest()
            rediscover = lambda spec: (self.suite(), list(self.MODULES))
            with mock.patch('scripts.run_gpu_component_shard._discover_modules', side_effect=rediscover), \
                    mock.patch('sys.stderr', new=io.StringIO()):
                plan_path, plan_sha = self.child_plan(folder, [0, 1], weights_sha256=digest, weights_path=str(table))
                receipt = Path(folder) / 'receipt.json'
                self.assertEqual(_child(plan_path, plan_sha, 1, receipt), 0)
                self.assertTrue(json.loads(receipt.read_text())['successful'])
                # the same selection without the table is the stride's [0, 2]: the existing check refuses it
                plan_path, plan_sha = self.child_plan(folder, [0, 1])
                with self.assertRaisesRegex(ValueError, 'rediscovery manifest/index/count differs'):
                    _child(plan_path, plan_sha, 1, Path(folder) / 'other.json')

    def test_child_refuses_a_changed_or_incomplete_weights_table_before_discovery(self):
        with tempfile.TemporaryDirectory() as folder:
            table = self.write_table(folder)
            digest = hashlib.sha256(table.read_bytes()).hexdigest()
            with mock.patch('scripts.run_gpu_component_shard._discover_modules') as rediscover:
                plan_path, plan_sha = self.child_plan(folder, [0, 1], weights_sha256=digest, weights_path=str(table))
                self.write_table(folder, modules=dict(self.SECONDS, test_gpu_engine_b=11))
                with self.assertRaisesRegex(ValueError, 'child weights table changed'):
                    _child(plan_path, plan_sha, 0, Path(folder) / 'receipt.json')
                for extra in (dict(weights_sha256=digest), dict(weights_path=str(table)),
                              dict(weights_sha256=None, weights_path=str(table))):
                    plan_path, plan_sha = self.child_plan(folder, [0, 1], **extra)
                    with self.subTest(extra=sorted(extra)), self.assertRaisesRegex(ValueError, 'weights table plan incomplete'):
                        _child(plan_path, plan_sha, 0, Path(folder) / 'receipt.json')
                rediscover.assert_not_called()
            self.assertFalse((Path(folder) / 'receipt.json').exists())

    def test_process_blocks_refuse_weights_outside_the_light_tier(self):
        with tempfile.TemporaryDirectory() as folder:
            table = self.write_table(folder)
            for tier in ('all', 'heavy', 'extended'):
                with self.subTest(tier=tier), mock.patch('scripts.run_gpu_component_shard._discover_modules') as rediscover, \
                        mock.patch('subprocess.Popen') as launch:
                    with self.assertRaisesRegex(ValueError, 'duration weights require the light tier'):
                        run_process_blocks(unittest.TestSuite(), 0, 1, start_dir=folder, stream=io.StringIO(),
                            tier=tier, weights_path=table)
                    rediscover.assert_not_called()
                    launch.assert_not_called()

    def test_real_weighted_process_blocks_children_reproduce_the_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'suite'
            root.mkdir()
            log = ComponentShardTests.fixture(self, root)
            # beta(100) -> bin 0; alpha(1) -> bin 1; zz_shard_package (default 1) -> bin 1. The stride's shard 1 is [1].
            table = self.write_table(tmp, modules={'test_gpu_engine_alpha': 1, 'test_gpu_engine_beta': 100}, default=1)
            code = """
import sys, unittest
from scripts.run_gpu_component_shard import run_process_blocks
suite = unittest.TestLoader().discover(sys.argv[1], 'test_gpu_engine*.py')
raise SystemExit(run_process_blocks(suite, 1, 2, start_dir=sys.argv[1], tier='light', weights_path=sys.argv[2]))
"""
            environment = dict(os.environ)
            environment['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT), environment.get('PYTHONPATH', '')])
            result = subprocess.run([sys.executable, '-c', code, str(root), str(table)], cwd=ROOT, env=environment,
                                    text=True, capture_output=True, timeout=30)
            terminal = [json.loads(l) for l in result.stdout.splitlines() if l.startswith('{') and 'process_blocks_terminal' in l]
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(terminal[0]['passed'])
            self.assertEqual(terminal[0]['selected_blocks'], [0, 2])
            self.assertEqual(terminal[0]['tests_run'], 4)
            labels = [json.loads(line)['label'] for line in log.read_text().splitlines()]
            self.assertNotIn('beta', labels)
            self.assertEqual(sorted(labels), sorted(['custom_reverse', 'alpha_b', 'alpha_a', 'custom_package', 'package', 'nested']))

    # ---- the command line

    def run_main(self, *arguments, folder):
        heavy = Path(folder) / 'heavy.json'
        heavy.write_text(json.dumps(dict(schema='gpu-component-heavy.v1', modules=[dict(module='test_gpu_engine_h')])))
        extended = Path(folder) / 'extended.json'
        extended.write_text(json.dumps(dict(schema='gpu-component-extended.v1', modules=[dict(module='test_gpu_engine_x')])))
        modules = self.MODULES + ['test_gpu_engine_h', 'test_gpu_engine_x']
        argv = ['run_gpu_component_shard.py', '--heavy-manifest', str(heavy), '--extended-manifest', str(extended), *arguments]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch('scripts.run_gpu_component_shard._discover_modules',
                        side_effect=lambda spec: (self.suite(modules), list(modules))) as rediscover, \
                mock.patch('scripts.run_gpu_component_shard.run_suite') as run, \
                mock.patch('scripts.run_gpu_component_shard.run_process_blocks') as blocks, \
                mock.patch.object(sys, 'argv', argv), mock.patch.object(sys, 'path', sys.path.copy()), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main()
            except SystemExit as stop:
                code = ('exit', stop.code)
            run.assert_not_called()
            blocks.assert_not_called()
            discovered = rediscover.called
        return code, [json.loads(line) for line in out.getvalue().splitlines() if line.startswith('{')], err.getvalue(), discovered

    def test_plan_only_prints_every_shard_and_runs_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            table = self.write_table(folder)
            code, lines, _, _ = self.run_main('--tier', 'light', '--count', '2', '--plan-only', '--weights', str(table),
                                              folder=folder)
            self.assertEqual(code, 0)
            self.assertEqual(lines[:2], [
                dict(shard=0, count=2, tier='light', modules=['test_gpu_engine_a', 'test_gpu_engine_b'],
                     projected_seconds=11, unweighted_modules=0),
                dict(shard=1, count=2, tier='light', modules=['test_gpu_engine_c', 'test_gpu_engine_d'],
                     projected_seconds=11, unweighted_modules=0)])
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[2]['plan_summary'])
            self.assertEqual((lines[2]['max_projected_seconds'], lines[2]['mean_projected_seconds']), (11, 11.0))
            self.assertEqual(lines[2]['weights_sha256'], hashlib.sha256(table.read_bytes()).hexdigest())
            # without --weights: the stride's shards, nothing to project from
            code, lines, _, _ = self.run_main('--tier', 'light', '--count', '2', '--plan-only', folder=folder)
            self.assertEqual(code, 0)
            self.assertEqual([line['modules'] for line in lines[:2]],
                             [['test_gpu_engine_a', 'test_gpu_engine_c'], ['test_gpu_engine_b', 'test_gpu_engine_d']])
            self.assertEqual([line['unweighted_modules'] for line in lines[:2]], [2, 2])
            self.assertIsNone(lines[0]['projected_seconds'])
            self.assertIsNone(lines[2]['max_projected_seconds'])
            # an unmeasured module takes the default and is counted
            table = self.write_table(folder, modules={'test_gpu_engine_a': 10}, default=4, name='partial.json')
            code, lines, _, _ = self.run_main('--tier', 'light', '--count', '1', '--plan-only', '--weights', str(table),
                                              folder=folder)
            self.assertEqual(code, 0)
            self.assertEqual((lines[0]['projected_seconds'], lines[0]['unweighted_modules']), (22, 3))
            # more shards than eligible blocks: the empty shard is shown and the plan fails, as the run would
            code, lines, _, _ = self.run_main('--tier', 'light', '--count', '5', '--plan-only', '--weights', str(table),
                                              folder=folder)
            self.assertEqual(code, 1)
            self.assertEqual(lines[4]['modules'], [])
            self.assertEqual(lines[5]['empty_shards'], 1)

    def test_command_line_refuses_weights_off_light_and_plan_only_with_a_run(self):
        with tempfile.TemporaryDirectory() as folder:
            table = self.write_table(folder)
            broken = Path(folder) / 'broken.json'
            broken.write_text('{"schema": "gpu-component-light-weights.v1"}')
            for arguments, message in [
                    (('--tier', 'heavy', '--index', '0', '--count', '1', '--weights', str(table)), '--weights requires the light tier'),
                    (('--index', '0', '--count', '1', '--weights', str(table)), '--weights requires the light tier'),
                    (('--tier', 'light', '--index', '0', '--count', '1', '--weights', str(broken)), 'default_seconds'),
                    (('--tier', 'light', '--index', '0', '--count', '1', '--weights', str(Path(folder) / 'gone.json')), 'gone.json'),
                    (('--tier', 'light', '--count', '2', '--plan-only', '--process-blocks'), '--plan-only runs no test'),
                    (('--tier', 'light', '--plan-only'), '--plan-only requires a positive --count')]:
                with self.subTest(arguments=arguments):
                    code, _, err, discovered = self.run_main(*arguments, folder=folder)
                    self.assertEqual(code, ('exit', 2))
                    self.assertIn(message, err)
                    self.assertFalse(discovered)

    # ---- guards on the committed table and the light workflow (no test module is imported)

    def committed_table(self):
        if not LIGHT_WEIGHTS.is_file():
            self.fail(f'{LIGHT_WEIGHTS.relative_to(ROOT).as_posix()} is missing; the light workflow packs its shards by it. '
                      + REMEDY)
        return load_light_weights()

    def light_workflow_count(self):
        workflow = LIGHT_WORKFLOW.read_text()
        commands = LIGHT_COMMAND.findall(workflow)
        self.assertEqual(len(commands), 1, 'the light workflow must run one weighted light shard command: '
                         '--tier light --index <matrix.shard> --count N --weights <table> --process-blocks')
        return workflow, int(commands[0][0]), commands[0][1]

    def test_committed_light_weights_name_only_light_eligible_modules(self):
        # Discovery of tests/ descends only into packages; with none, its blocks are exactly the module files.
        self.assertEqual(sorted(path.parent.name for path in (ROOT / 'tests').glob('*/__init__.py')), [],
                         'a test package under tests/ adds discovery blocks light_eligible_modules does not list')
        table, default, _ = self.committed_table()
        self.assertGreater(default, 0)
        eligible = set(light_eligible_modules())
        stale = sorted(set(table) - eligible)
        self.assertEqual(stale, [], 'tests/gpu_component_light_weights.json names modules that are not light-eligible '
                         '(removed, renamed, heavy, extended or excluded). ' + REMEDY)

    def test_committed_light_weights_measure_most_light_modules(self):
        table, _, _ = self.committed_table()
        eligible = light_eligible_modules()
        self.assertTrue(eligible)
        unmeasured = [name for name in eligible if name not in table]
        self.assertLessEqual(10 * len(unmeasured), len(eligible),
            f'{len(unmeasured)} of {len(eligible)} light-eligible modules have no measured weight (at most 10% may '
            f'take the default), for example {unmeasured[:10]}. ' + REMEDY)

    def test_committed_light_weights_project_every_shard_within_budget(self):
        table, default, _ = self.committed_table()
        _, count, _ = self.light_workflow_count()
        eligible = light_eligible_modules()
        bins = assign_weighted(eligible, count, table, default)
        self.assertTrue(all(bins), f'--count {count} leaves a light shard with no module; lower the count')
        totals = [sum(table.get(eligible[p], default) for p in positions) for positions in bins]
        worst = max(totals)
        self.assertLessEqual(worst, LIGHT_SHARD_BUDGET_SECONDS,
            f'with --count {count} the heaviest light shard projects {worst} s ({worst / 60:.0f} min), above the '
            f'{LIGHT_SHARD_BUDGET_SECONDS} s ({LIGHT_SHARD_BUDGET_SECONDS // 60} min) budget; unmeasured modules take '
            f'{default} s. ' + REMEDY)

    def test_light_workflow_matrix_count_and_weights_agree(self):
        workflow, count, table = self.light_workflow_count()
        matrices = re.findall(r'\n        shard: \[([0-9, ]*)\]\n', workflow)
        self.assertEqual(len(matrices), 1)
        shards = [int(value) for value in matrices[0].split(',') if value.strip()]
        self.assertEqual(shards, list(range(count)),
                         f'the light matrix must list shards 0..{count - 1} for --count {count}; change both together')
        self.assertEqual(table, 'tests/gpu_component_light_weights.json')
        self.assertEqual(table, LIGHT_WEIGHTS.relative_to(ROOT).as_posix())
        self.assertEqual(workflow.count('python scripts/run_gpu_component_shard.py'), 1)
        self.assertIn('--exclude-modules tests/gpu_component_nightly_exclusions.json', workflow)
        self.assertIn('    timeout-minutes: 150\n', workflow, 'the light job limit stays 150 minutes. ' + REMEDY)
