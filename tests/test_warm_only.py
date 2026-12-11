import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

from gpu_engine import warm_only


def compile_entry(backend, module, executable_devices, options, host_callbacks):
    raise AssertionError('compiler ran')


class WarmOnlyTests(unittest.TestCase):
    def test_installs_idempotently_and_refuses_before_compiler(self):
        compiler = SimpleNamespace(backend_compile_and_load=compile_entry)
        warm_only._install(compiler, '0.12.0')
        guard = compiler.backend_compile_and_load
        warm_only._install(compiler, '0.12.0')
        self.assertIs(compiler.backend_compile_and_load, guard)
        with mock.patch.object(warm_only, 'refuse', side_effect=SystemExit(78)) as refuse:
            with self.assertRaises(SystemExit):
                guard(None, None, None, None, None)
        refuse.assert_called_once_with('backend compilation refused')

    def test_unknown_runtime_and_changed_entrypoint_fail_closed(self):
        for version, entry in [('other', compile_entry), ('0.12.0', lambda: None), ('0.12.0', None)]:
            compiler = SimpleNamespace(backend_compile_and_load=entry)
            with self.assertRaises(RuntimeError):
                warm_only._install(compiler, version)
            self.assertIs(compiler.backend_compile_and_load, entry)

    def test_miss_exits_even_inside_exception_handler(self):
        code = '''from gpu_engine.warm_only import refuse
try:
    refuse('test')
except BaseException:
    print('swallowed')
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, warm_only.EXIT_CODE)
        self.assertEqual(result.stdout, '')
        self.assertIn('WARM_ONLY_MISS: test', result.stderr)

    def test_real_jax_cold_compile_exits(self):
        code = '''import jax
import numpy as np
from gpu_engine.warm_only import install
jax.config.update('jax_enable_compilation_cache', False)
install()
jax.jit(lambda x: x + 1)(np.ones(3, dtype=np.float32))
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, warm_only.EXIT_CODE, result.stderr)
        self.assertIn('backend compilation refused', result.stderr)

    def test_aot_hit_and_missing_corrupt_changed_source_refusal(self):
        import jax
        import numpy as np
        from gpu_engine.depthn_aot import ExecutableCache
        args = (np.arange(3, dtype=np.int32),)
        def build():
            return jax.jit(lambda x: x)
        with tempfile.TemporaryDirectory() as directory:
            def cache(source='a' * 40, warm=False):
                return ExecutableCache(directory, source=source, static=(), device=jax.devices()[0], warm_only=warm)
            cache().acquire('identity', build, args)
            loaded, lower, compile_time = cache(warm=True).acquire('identity', mock.Mock(side_effect=AssertionError('traced')), args)
            self.assertEqual((lower, compile_time), (0., 0.))
            self.assertEqual(np.asarray(loaded(*args)).tobytes(), args[0].tobytes())
            for source, corrupt in [('b' * 40, False), ('a' * 40, True)]:
                if corrupt:
                    next(Path(directory).glob('*.jax')).write_bytes(b'broken')
                builder = mock.Mock(side_effect=AssertionError('traced'))
                with mock.patch.object(warm_only, 'refuse', side_effect=SystemExit(78)):
                    with self.assertRaises(SystemExit):
                        cache(source, warm=True).acquire('identity', builder, args)
                builder.assert_not_called()


if __name__ == '__main__':
    unittest.main()
