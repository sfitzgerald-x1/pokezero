"""The strict CI runner (scripts/run_ci_unittest.py) and the Torch-state fixtures (tests/_torch_state.py).

Runner: each selector is loaded and run on its own result, so module and class fixtures run exactly once per selector
and nothing carries over between selectors; Torch's settings are read before each selector is LOADED, so a change
made at import time, through an import or in a load_tests hook is charged to the selector that loaded it.

Fixtures: a module's settings are restored after it, and a decorated class's after each of its tests, whatever the
outcome; a changed inter-op thread count or float32 matmul precision is refused, not reset.

``assert_changed`` is the designated assertion helper: it examines the runner's actual result for the expected
selectors and the expected setting differences.
"""
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts import run_ci_unittest as runner

try:
    import torch
except ImportError:  # the nightly installs Torch; without it the Torch cases below cannot run
    torch = None

from _torch_state import restore_after_each_test

# No module set-up here: these tests start nested unittest runs, and unittest keeps module clean-ups on one
# process-wide stack that every top-level run drains when it ends, so a nested run would execute this module's
# clean-up early. Each test here restores what it changes instead (setUp clean-ups and the class decorator).


def assert_changed(test, outcomes, expected):
    """Designated assertion helper: the runner's outcomes name exactly the expected selectors, in order, and each
    selector left exactly the expected settings changed (``expected``: selector -> {setting: (before, after)})."""
    test.assertEqual([o.name for o in outcomes], list(expected), 'the runner reported other selectors')
    for outcome in outcomes:
        test.assertEqual(outcome.changed, expected[outcome.name], f'settings left changed by {outcome.name}')


class _Modules:
    """Generated test modules in a fresh importable folder, unloaded again afterwards."""

    def __init__(self, test, **modules):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.prefix = f'_guard_{os.getpid()}_{id(test)}_'
        for name, body in modules.items():
            Path(folder.name, self.prefix + name + '.py').write_text(textwrap.dedent(body).replace('PREFIX_', self.prefix))
        sys.path.insert(0, folder.name)
        test.addCleanup(sys.path.remove, folder.name)
        test.addCleanup(lambda: [sys.modules.pop(self.prefix + n, None) for n in list(modules)])
        importlib.invalidate_caches()

    def __call__(self, name):
        return self.prefix + name


EVENTS = []


def quietly(names, snapshot=lambda: None, stream=None):
    return runner.run_selection(names, snapshot, stream=io.StringIO() if stream is None else stream)


class FixtureIsolationTests(unittest.TestCase):
    """Every selector gets its own module and class set-up and teardown, each exactly once."""
    FIXTURES = """
        import unittest
        from tests.test_ci_unittest_state_guard import EVENTS
        def setUpModule(): EVENTS.append('setUpModule NAME')
        def tearDownModule(): EVENTS.append('tearDownModule NAME')
        class C(unittest.TestCase):
            @classmethod
            def setUpClass(cls): EVENTS.append('setUpClass NAME')
            @classmethod
            def tearDownClass(cls): EVENTS.append('tearDownClass NAME')
            def test_a(self): EVENTS.append('test_a NAME')
            def test_b(self): EVENTS.append('test_b NAME')
    """

    def setUp(self):
        EVENTS.clear()

    def test_two_single_method_selectors_from_one_class_each_get_their_set_up_and_teardown(self):
        mods = _Modules(self, one=self.FIXTURES.replace('NAME', 'one'))
        outcomes = quietly([mods('one') + '.C.test_a', mods('one') + '.C.test_b'])
        self.assertEqual(EVENTS, ['setUpModule one', 'setUpClass one', 'test_a one', 'tearDownClass one', 'tearDownModule one',
                                  'setUpModule one', 'setUpClass one', 'test_b one', 'tearDownClass one', 'tearDownModule one'])
        self.assertEqual([(o.tests_run, o.failures, o.errors) for o in outcomes], [(1, 0, 0), (1, 0, 0)])

    def test_consecutive_modules_set_up_and_tear_down_exactly_once(self):
        mods = _Modules(self, one=self.FIXTURES.replace('NAME', 'one'), two=self.FIXTURES.replace('NAME', 'two'))
        quietly([mods('one'), mods('two')])
        self.assertEqual(EVENTS, [f'{event} {name}' for name in ('one', 'two') for event in
                                  ('setUpModule', 'setUpClass', 'test_a', 'test_b', 'tearDownClass', 'tearDownModule')])

    def test_counts_failures_errors_skips_and_the_strict_contract(self):
        mods = _Modules(self, mixed="""
            import unittest
            class C(unittest.TestCase):
                def test_pass(self): pass
                def test_fail(self): self.fail('x')
                def test_error(self): raise RuntimeError('x')
                def test_skip(self): self.skipTest('x')
                @unittest.expectedFailure
                def test_expected(self): self.fail('x')
                @unittest.expectedFailure
                def test_unexpected(self): pass
        """, clean="""
            import unittest
            class C(unittest.TestCase):
                def test_pass(self): pass
        """, empty="""
            import unittest
            HELPER = 1
        """)
        mixed, = quietly([mods('mixed')])
        self.assertEqual(mixed[1:7], (6, 1, 1, 1, 1, 1))
        self.assertTrue(runner.failed((mixed,)))
        self.assertFalse(runner.failed(quietly([mods('clean')])))
        for field in ('failures', 'errors', 'skipped', 'unexpected_successes'):
            with self.subTest(field=field):
                clean, = quietly([mods('clean')])
                self.assertTrue(runner.failed((clean._replace(**{field: 1}),)))
        clean, = quietly([mods('clean')])
        self.assertFalse(runner.failed((clean._replace(expected_failures=1),)))
        self.assertTrue(runner.failed((clean._replace(tests_run=0),)))
        with self.assertRaisesRegex(ValueError, 'At least one test selector is required'):
            runner.run_selection([])
        with self.assertRaisesRegex(ValueError, 'No tests found for'):
            quietly([mods('clean') + '.C.test_pass', mods('empty')])


class ChargingTests(unittest.TestCase):
    """Changes are charged to the selector that LOADED the changing code, with fake settings (no Torch needed)."""

    def modules(self, **bodies):
        state = _Modules(self, state="SETTINGS = dict(mkldnn=True, threads=2)\n")
        mods = _Modules(self, **{name: body.replace('STATE', state('state')) for name, body in bodies.items()})
        settings = importlib.import_module(state('state')).SETTINGS
        return mods, (lambda: dict(settings))

    def test_a_change_at_import_time_is_charged_to_the_selector_that_imports_it(self):
        mods, snapshot = self.modules(clean="""
            import unittest
            class C(unittest.TestCase):
                def test_a(self): pass
        """, imported="""
            import unittest, STATE as s
            s.SETTINGS['mkldnn'] = False
            class C(unittest.TestCase):
                def test_a(self): pass
        """)
        outcomes = quietly([mods('clean'), mods('imported')], snapshot)
        assert_changed(self, outcomes, {mods('clean'): {}, mods('imported'): {'mkldnn': (True, False)}})

    def test_an_indirect_import_is_charged_to_the_selector_that_loads_it(self):
        mods, snapshot = self.modules(helper="""
            import STATE as s
            s.SETTINGS['threads'] = 1
        """, user="""
            import unittest, PREFIX_helper
            class C(unittest.TestCase):
                def test_a(self): pass
        """, clean="""
            import unittest
            class C(unittest.TestCase):
                def test_a(self): pass
        """)
        outcomes = quietly([mods('clean'), mods('user')], snapshot)
        assert_changed(self, outcomes, {mods('clean'): {}, mods('user'): {'threads': (2, 1)}})

    def test_a_load_tests_hook_and_a_single_method_selector_are_charged(self):
        mods, snapshot = self.modules(hook="""
            import unittest, STATE as s
            class C(unittest.TestCase):
                def test_a(self): pass
            def load_tests(loader, tests, pattern):
                s.SETTINGS['mkldnn'] = False
                return tests
        """, method="""
            import unittest, STATE as s
            class C(unittest.TestCase):
                def test_a(self): s.SETTINGS['threads'] = 3
                def test_b(self): pass
        """)
        outcomes = quietly([mods('hook'), mods('method') + '.C.test_b', mods('method') + '.C.test_a'], snapshot)
        assert_changed(self, outcomes, {mods('hook'): {'mkldnn': (True, False)}, mods('method') + '.C.test_b': {},
                                        mods('method') + '.C.test_a': {'threads': (2, 3)}})

    def test_restoring_in_teardown_class_cleanup_or_teardown_module_is_not_a_change(self):
        mods, snapshot = self.modules(by_class="""
            import unittest, STATE as s
            class C(unittest.TestCase):
                @classmethod
                def setUpClass(cls): cls.saved = s.SETTINGS['threads']; s.SETTINGS['threads'] = 1
                @classmethod
                def tearDownClass(cls): s.SETTINGS['threads'] = cls.saved
                def test_a(self): pass
        """, by_cleanup="""
            import unittest, STATE as s
            class C(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    cls.addClassCleanup(s.SETTINGS.__setitem__, 'mkldnn', s.SETTINGS['mkldnn']); s.SETTINGS['mkldnn'] = False
                def test_a(self): pass
        """, by_module="""
            import unittest, STATE as s
            SAVED = []
            def setUpModule(): SAVED.append(s.SETTINGS['threads']); s.SETTINGS['threads'] = 1
            def tearDownModule(): s.SETTINGS['threads'] = SAVED.pop()
            class C(unittest.TestCase):
                def test_a(self): pass
        """, leaking="""
            import unittest, STATE as s
            class C(unittest.TestCase):
                @classmethod
                def setUpClass(cls): s.SETTINGS['threads'] = 4; s.SETTINGS['mkldnn'] = False
                def test_a(self): pass
        """)
        names = [mods(n) for n in ('by_class', 'leaking', 'by_cleanup', 'by_module')]
        outcomes = quietly(names, snapshot)
        assert_changed(self, outcomes, {names[0]: {}, names[1]: {'threads': (2, 4), 'mkldnn': (True, False)},
                                        names[2]: {}, names[3]: {}})
        self.assertTrue(runner.failed(outcomes))
        self.assertFalse(runner.failed(tuple(o for o in outcomes if o.name != names[1])))


@unittest.skipIf(torch is None, 'the Torch cases need Torch')
class TorchSettingsTests(unittest.TestCase):
    """The runner reads every Torch setting it names, and the fixtures restore or refuse them."""

    def setUp(self):
        state = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                 torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.mkldnn.enabled,
                 torch.get_default_dtype(), torch.get_float32_matmul_precision())
        def put_back():
            torch.set_num_threads(state[0]); torch.use_deterministic_algorithms(state[1], warn_only=state[2])
            torch.backends.mkldnn.enabled = state[3]; torch.set_default_dtype(state[4])
            torch.set_float32_matmul_precision(state[5])
        self.addCleanup(put_back)

    CHANGE_ALL = """
        import torch
        def change_all():
            torch.set_num_threads(torch.get_num_threads() + 1)
            torch.use_deterministic_algorithms(not torch.are_deterministic_algorithms_enabled(),
                                               warn_only=not torch.is_deterministic_algorithms_warn_only_enabled())
            torch.backends.mkldnn.enabled = not torch.backends.mkldnn.enabled
            torch.set_default_dtype(torch.float64 if torch.get_default_dtype() == torch.float32 else torch.float32)
    """

    def test_the_snapshot_reads_every_named_setting(self):
        state = runner.torch_global_state()
        self.assertEqual(tuple(state), runner.TORCH_SETTINGS)
        self.assertEqual(state, dict(threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                                     deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                     deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                                     mkldnn=torch.backends.mkldnn.enabled, default_dtype=str(torch.get_default_dtype()),
                                     float32_matmul_precision=torch.get_float32_matmul_precision()))

    def test_a_real_leak_is_named_with_each_changed_setting(self):
        before = runner.torch_global_state()
        mods = _Modules(self, leaking=self.CHANGE_ALL + """
        import unittest
        class C(unittest.TestCase):
            def test_a(self): change_all()
        """)
        stream = io.StringIO()
        outcomes = quietly([mods('leaking')], runner.torch_global_state, stream)
        after = runner.torch_global_state()
        expected = {k: (before.get(k), after.get(k)) for k in ('threads', 'deterministic_algorithms', 'deterministic_warn_only',
                                                               'mkldnn', 'default_dtype')}
        self.assertTrue(all(old != new for old, new in expected.values()),
                        f'the leaking module changed only some settings: {expected}; {outcomes}; {stream.getvalue()[-1500:]}')
        assert_changed(self, outcomes, {mods('leaking'): expected})

    def test_the_module_set_up_restores_after_a_passing_failing_erroring_or_skipped_test(self):
        for ending in ('pass', "self.fail('x')", "raise RuntimeError('x')", "self.skipTest('x')"):
            with self.subTest(ending=ending):
                mods = _Modules(self, restored=textwrap.dedent(self.CHANGE_ALL) + textwrap.dedent(f"""
                import unittest
                from _torch_state import torch_state_module_setup
                setUpModule = torch_state_module_setup()
                class C(unittest.TestCase):
                    def test_a(self):
                        change_all()
                        {ending}
                """))
                assert_changed(self, quietly([mods('restored')], runner.torch_global_state), {mods('restored'): {}})

    def test_the_module_clean_up_runs_when_a_later_set_up_step_fails(self):
        mods = _Modules(self, failing=self.CHANGE_ALL + """
        import unittest
        from _torch_state import torch_state_module_setup
        _record = torch_state_module_setup()
        def setUpModule():
            _record()
            change_all()
            raise RuntimeError('a later set-up step fails')
        class C(unittest.TestCase):
            def test_a(self): pass
        """)
        outcome, = quietly([mods('failing')], runner.torch_global_state)
        self.assertEqual((outcome.errors, outcome.changed), (1, {}))

    def test_the_per_test_decorator_restores_after_each_ending_and_a_failing_set_up(self):
        mods = _Modules(self, decorated=self.CHANGE_ALL + """
        import unittest, torch
        from _torch_state import restore_after_each_test
        START = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                 torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.mkldnn.enabled, torch.get_default_dtype())
        def now():
            return (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                    torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.mkldnn.enabled, torch.get_default_dtype())
        @restore_after_each_test
        class A(unittest.TestCase):
            def test_1_fails(self): change_all(); self.fail('x')
            def test_2_errors(self): change_all(); raise RuntimeError('x')
            def test_3_skips(self): change_all(); self.skipTest('x')
            def test_4_receives_the_start(self): self.assertEqual(now(), START)
        @restore_after_each_test
        class B(unittest.TestCase):
            def setUp(self): change_all(); raise RuntimeError('set-up fails after changing')
            def test_x(self): pass
        class C(unittest.TestCase):
            def test_receives_the_start(self): self.assertEqual(now(), START)
        """)
        outcome, = quietly([mods('decorated')], runner.torch_global_state)
        # test_1 fails, test_2 and B's set-up error, test_3 skips; test_4 and C pass only if every ending was restored.
        self.assertEqual(outcome[1:5], (6, 1, 2, 1))
        self.assertEqual(outcome.changed, {})

    def test_a_changed_checked_setting_is_refused_not_reset(self):
        other = 'high' if torch.get_float32_matmul_precision() != 'high' else 'medium'
        mods = _Modules(self, drift=f"""
        import unittest, torch
        from _torch_state import torch_state_module_setup
        setUpModule = torch_state_module_setup()
        class C(unittest.TestCase):
            def test_a(self): torch.set_float32_matmul_precision({other!r})
        """)
        before = torch.get_float32_matmul_precision()
        outcome, = quietly([mods('drift')], runner.torch_global_state)
        self.assertEqual(outcome.errors, 1)   # the module clean-up raised TorchStateDrift
        self.assertEqual(outcome.changed, {'float32_matmul_precision': (before, other)})


@unittest.skipIf(torch is None, 'the Torch cases need Torch')
@restore_after_each_test
class PortableRestorationTests(unittest.TestCase):
    """On any machine: a test that switches mkldnn off and one that changes warn-only mode, then the next test of the
    class must receive the settings the class started with (the decorator restores them after every test)."""

    @classmethod
    def setUpClass(cls):
        # Start from warn-only mode ON (deterministic mode off), so a restoration that drops warn_only is visible.
        outer = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        cls.addClassCleanup(lambda: torch.use_deterministic_algorithms(outer[0], warn_only=outer[1]))
        torch.use_deterministic_algorithms(False, warn_only=True)
        cls.start = (torch.backends.mkldnn.enabled, torch.is_deterministic_algorithms_warn_only_enabled(),
                     torch.are_deterministic_algorithms_enabled())

    def test_1_switches_mkldnn_off(self):
        torch.backends.mkldnn.enabled = False

    def test_2_changes_warn_only_mode(self):
        torch.use_deterministic_algorithms(True, warn_only=False)

    def test_3_receives_the_original_settings(self):
        self.assertEqual(self.start[1], True, 'the class must start with warn-only mode on')
        self.assertEqual((torch.backends.mkldnn.enabled, torch.is_deterministic_algorithms_warn_only_enabled(),
                          torch.are_deterministic_algorithms_enabled()), self.start)


class LearnerModuleTests(unittest.TestCase):
    """The learner modules that change Torch settings leave them unchanged, judged by the runner itself in a fresh
    interpreter (so the modules' own state, such as a class registry, is not shared with this process). The nightly
    runs one small module here; a mutation harness names others through POKEZERO_TORCH_STATE_MODULES."""
    MODULES = tuple(os.environ.get('POKEZERO_TORCH_STATE_MODULES', 'tests.test_v5_model_types').split(','))
    CHILD = ("import io, json, sys\n"
             "from scripts import run_ci_unittest as runner\n"
             "outcomes = runner.run_selection(sys.argv[1:], stream=io.StringIO())\n"
             "print('OUTCOMES=' + json.dumps([o._asdict() for o in outcomes]))\n")

    def test_each_named_learner_module_leaves_torch_settings_unchanged(self):
        process = subprocess.run([sys.executable, '-c', self.CHILD, *self.MODULES], cwd=Path(__file__).resolve().parents[1],
                                 capture_output=True, text=True, timeout=3600)
        lines = [line for line in process.stdout.splitlines() if line.startswith('OUTCOMES=')]
        self.assertEqual(len(lines), 1, process.stderr[-3000:])
        outcomes = tuple(runner.SelectorOutcome(**dict(o, changed={k: tuple(v) for k, v in o['changed'].items()}))
                         for o in json.loads(lines[0][len('OUTCOMES='):]))
        self.assertFalse(any(o.failures or o.errors or o.skipped for o in outcomes), 'a learner module did not pass')
        assert_changed(self, outcomes, {name: {} for name in self.MODULES})

if __name__ == '__main__':
    unittest.main()
