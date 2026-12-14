"""The strict CI runner refuses a selector that leaves Torch's process-global settings changed."""
import contextlib
import importlib
import io
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts import run_ci_unittest as runner

try:
    import torch
except ImportError:  # pragma: no cover - the runner's guard is inert without Torch
    torch = None

# Each changes all four settings to values that differ from whatever the process holds when the module is imported.
CHANGE = """
import torch
def change():
    torch.set_num_threads(torch.get_num_threads() + 1)
    torch.use_deterministic_algorithms(not torch.are_deterministic_algorithms_enabled())
    torch.backends.mkldnn.enabled = not torch.backends.mkldnn.enabled
    torch.set_default_dtype(torch.float64 if torch.get_default_dtype() == torch.float32 else torch.float32)
def saved():
    return (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.mkldnn.enabled, torch.get_default_dtype())
def restore(state):
    threads, deterministic, warn_only, mkldnn, dtype = state
    torch.set_num_threads(threads); torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.backends.mkldnn.enabled = mkldnn; torch.set_default_dtype(dtype)
"""
MODULES = {
    'leaks_in_setupclass': """
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls): change()
    def test_a(self): pass
""",
    'restores_in_teardownclass': """
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.state = saved(); change()
    @classmethod
    def tearDownClass(cls): restore(cls.state)
    def test_a(self): pass
""",
    'restores_by_class_cleanup': """
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.addClassCleanup(restore, saved()); change()
    def test_a(self): pass
""",
    'restores_in_teardownmodule': """
STATE = []
def setUpModule(): STATE.append(saved()); change()
def tearDownModule(): restore(STATE.pop())
class T(unittest.TestCase):
    def test_a(self): pass
""",
}


@unittest.skipIf(torch is None, 'the guard compares Torch settings')
class StateGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        prefix = f'_state_guard_{id(cls)}_'
        for name, body in MODULES.items():
            Path(folder.name, prefix + name + '.py').write_text('import unittest\n' + CHANGE + textwrap.dedent(body))
        sys.path.insert(0, folder.name)
        cls.addClassCleanup(sys.path.remove, folder.name)
        cls.addClassCleanup(lambda: [sys.modules.pop(prefix + name, None) for name in MODULES])
        cls.prefix = prefix
        importlib.invalidate_caches()

    def setUp(self):
        # The leaking module changes this process's settings; put them back after each case.
        state = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
                 torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.mkldnn.enabled, torch.get_default_dtype())
        def restore():
            threads, deterministic, warn_only, mkldnn, dtype = state
            torch.set_num_threads(threads); torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
            torch.backends.mkldnn.enabled = mkldnn; torch.set_default_dtype(dtype)
        self.addCleanup(restore)

    def run_quietly(self, *names):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = runner.run_selected([self.prefix + name for name in names])
        return status, stderr.getvalue()

    def test_a_selector_that_leaves_every_setting_changed_is_refused_and_named(self):
        status, output = self.run_quietly('leaks_in_setupclass')
        self.assertEqual(status, 1)
        leak = [line for line in output.splitlines() if line.startswith('TORCH GLOBAL STATE LEAK: ')]
        self.assertEqual(len(leak), 1, output)
        self.assertIn(self.prefix + 'leaks_in_setupclass left ', leak[0])
        for key in ('threads', 'deterministic_algorithms', 'mkldnn', 'default_dtype'):
            self.assertIn(key + ' ', leak[0])

    def test_restoring_in_teardown_class_cleanup_or_teardown_module_passes(self):
        # The comparison runs after the selector's own class and module teardown.
        for name in ('restores_in_teardownclass', 'restores_by_class_cleanup', 'restores_in_teardownmodule'):
            with self.subTest(name):
                status, output = self.run_quietly(name)
                self.assertEqual(status, 0, output)
                self.assertNotIn('TORCH GLOBAL STATE LEAK', output)

    def test_only_the_leaking_selector_is_named_among_several(self):
        status, output = self.run_quietly('restores_in_teardownclass', 'leaks_in_setupclass', 'restores_by_class_cleanup')
        self.assertEqual(status, 1)
        named = [line.split(': ', 1)[1].split(' left ')[0] for line in output.splitlines()
                 if line.startswith('TORCH GLOBAL STATE LEAK: ')]
        self.assertEqual(named, [self.prefix + 'leaks_in_setupclass'])

    def test_without_torch_state_the_runner_keeps_its_original_contract(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = runner.run_selected([self.prefix + 'leaks_in_setupclass'], snapshot=lambda: None)
        self.assertEqual(status, 0, stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
