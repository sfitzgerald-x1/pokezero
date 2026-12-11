from contextlib import ExitStack, redirect_stderr
import io
import os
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

    def test_same_name_calling_convention_drift_is_rejected(self):
        def optional(backend, module, executable_devices, options, host_callbacks=None):
            pass
        def keyword_only(backend, module, executable_devices, options, *, host_callbacks):
            pass
        def positional_only(backend, module, executable_devices, options, host_callbacks, /):
            pass
        for entry in (optional, keyword_only, positional_only):
            with self.subTest(entry=entry.__name__):
                compiler = SimpleNamespace(backend_compile_and_load=entry)
                with self.assertRaises(RuntimeError):
                    warm_only._install(compiler, '0.12.0')
                self.assertIs(compiler.backend_compile_and_load, entry)

    def test_refusal_wrapper_accepts_any_call_shape(self):
        compiler = SimpleNamespace(backend_compile_and_load=compile_entry)
        warm_only._install(compiler, '0.12.0')
        for args, kwargs in [((), {}), ((None,) * 4, {}), ((), {'unexpected': None})]:
            with mock.patch.object(warm_only, 'refuse', side_effect=SystemExit(78)):
                with self.assertRaises(SystemExit) as exit:
                    compiler.backend_compile_and_load(*args, **kwargs)
                self.assertEqual(exit.exception.code, 78)

    def test_signature_drift_and_missing_private_module_exit_process(self):
        scripts = [
            '''from jax._src import compiler
from gpu_engine.warm_only import install
def changed(backend, module, executable_devices, options, host_callbacks=None):
    pass
compiler.backend_compile_and_load = changed
install()
''',
            '''import builtins
import jax
from gpu_engine.warm_only import install
original = builtins.__import__
def missing(name, globals=None, locals=None, fromlist=(), level=0):
    if name == 'jax._src' and 'compiler' in fromlist:
        raise ImportError('private compiler removed')
    return original(name, globals, locals, fromlist, level)
builtins.__import__ = missing
install()
''',
            '''import builtins
import jax
from gpu_engine.warm_only import install
jax.__version__ = 'unknown'
original = builtins.__import__
def forbidden(name, globals=None, locals=None, fromlist=(), level=0):
    if name == 'jax._src' and 'compiler' in fromlist:
        raise AssertionError('version check did not precede private import')
    return original(name, globals, locals, fromlist, level)
builtins.__import__ = forbidden
install()
''',
        ]
        for code in scripts:
            with self.subTest(code=code):
                result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 78, result.stderr)
                self.assertEqual(result.stderr, '')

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
        self.assertEqual(result.stderr, '')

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
        self.assertEqual(result.stderr, '')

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

    def test_blocked_stderr_does_not_delay_exit(self):
        read, write = os.pipe()
        try:
            os.set_blocking(write, False)
            try:
                while True:
                    os.write(write, b'x' * 4096)
            except BlockingIOError:
                pass
            os.set_blocking(write, True)
            code = '''import os
from gpu_engine import warm_only
warm_only.install()
assert os.get_blocking(1), 'stdout flags changed'
assert os.get_blocking(2), 'stderr flags changed'
warm_only.refuse('blocked pipe')
'''
            process = subprocess.Popen([sys.executable, '-c', code], stdout=write, stderr=write)
            try:
                self.assertEqual(process.wait(timeout=5), warm_only.EXIT_CODE)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        finally:
            os.close(read)
            os.close(write)

    def test_unknown_installed_runtime_uses_fatal_exit(self):
        code = '''import jax
from gpu_engine.warm_only import install
jax.__version__ = 'unknown'
install()
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 78, result.stderr)
        self.assertEqual(result.stderr, '')

    def test_real_miss_in_non_main_thread_exits_process(self):
        code = '''import threading
import jax
import numpy as np
from gpu_engine.warm_only import install
jax.config.update('jax_enable_compilation_cache', False)
install()
def work():
    jax.jit(lambda x: x + 1)(np.ones(3, dtype=np.float32))
worker = threading.Thread(target=work)
worker.start()
worker.join()
raise AssertionError('process survived')
'''
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 78, result.stderr)
        self.assertEqual(result.stderr, '')

    def test_persistent_cache_populate_guarded_hit_and_new_shape_miss(self):
        code = '''import sys
import jax
import numpy as np
from gpu_engine.warm_only import install
jax.config.update('jax_compilation_cache_dir', sys.argv[1])
jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
counts = []
jax.monitoring.register_event_listener(lambda event, **kw: counts.append(event))
if sys.argv[2] != 'populate':
    install()
x = np.arange(int(sys.argv[3]), dtype=np.int32)
compiled = jax.jit(lambda x: x).lower(x).compile()
assert np.asarray(compiled(x)).tobytes() == x.tobytes()
if sys.argv[2] == 'hit':
    assert '/jax/compilation_cache/cache_hits' in counts, counts
    assert '/jax/compilation_cache/cache_misses' not in counts, counts
'''
        with tempfile.TemporaryDirectory() as directory:
            for mode, size, expected in [('populate', 3, 0), ('hit', 3, 0), ('miss', 4, 78)]:
                result = subprocess.run([sys.executable, '-c', code, directory, mode, str(size)], capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_aot_hit_with_global_guard_and_corruption_without_warning(self):
        code = '''import sys
from pathlib import Path
import jax
import numpy as np
from unittest import mock
from gpu_engine.depthn_aot import ExecutableCache
from gpu_engine.warm_only import install
args = (np.arange(3, dtype=np.int32),)
cache = ExecutableCache(sys.argv[1], source='a'*40, static=(), device=jax.devices()[0], warm_only=sys.argv[2] != 'populate')
if sys.argv[2] != 'populate':
    install()
if sys.argv[2] == 'corrupt':
    next(Path(sys.argv[1]).glob('*.jax')).write_bytes(b'broken')
with mock.patch('gpu_engine.depthn_aot.LOG.warning', side_effect=AssertionError('fatal path logged synchronously')):
    compiled, _, _ = cache.acquire('identity', lambda: jax.jit(lambda x: x), args)
    assert np.asarray(compiled(*args)).tobytes() == args[0].tobytes()
'''
        with tempfile.TemporaryDirectory() as directory:
            for mode, expected in [('populate', 0), ('hit', 0), ('corrupt', 78)]:
                result = subprocess.run([sys.executable, '-c', code, directory, mode], capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, expected, result.stderr)


class WarmOnlyServerTests(unittest.TestCase):
    def options(self, extra=()):
        from scripts import depthn_live_server as server
        base = ['--showdown-root', 's', '--node-binary', 'n', '--metadata', 'm', '--expected-metadata-sha256', 'a'*64,
                '--vocabulary', 'v', '--expected-vocabulary-sha256', 'b'*64, '--port', '9000', '--warmup-requests', 'w.jsonl',
                '--champion-archive', 'c.npz', '--champion-archive-sha256', 'c'*64, '--champion-checkpoint-sha256', 'd'*64]
        with mock.patch.dict(os.environ, {'JAX_DEFAULT_MATMUL_PRECISION': 'highest'}):
            return server.options(base + list(extra))

    def test_both_caches_required_and_workers_rejected(self):
        for extra in [[], ['--aot-cache', 'a'], ['--compilation-cache', 'b'],
                      ['--aot-cache', 'a', '--compilation-cache', 'b', '--prepare-workers', '1']]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.options(['--warm-only'] + extra)
        args = self.options(['--warm-only', '--aot-cache', 'a', '--compilation-cache', 'b'])
        self.assertTrue(args.warm_only)
        self.assertFalse(self.options().warm_only)

    def test_build_installs_before_constructor_and_model_work(self):
        import jax
        from scripts import depthn_live_server as server
        from gpu_engine import atomic_compilation_cache
        args = self.options(['--warm-only', '--aot-cache', 'a', '--compilation-cache', 'b'])
        events = []
        def constructor(args):
            events.append('constructor')
            raise LookupError('stop before model work')
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(warm_only, 'install', side_effect=lambda **kw: events.append('install')))
            stack.enter_context(mock.patch.object(server, 'aot_source', return_value='a'*40))
            stack.enter_context(mock.patch.object(server, 'matmul_precision', return_value='highest'))
            stack.enter_context(mock.patch.object(atomic_compilation_cache, 'install', return_value=True))
            stack.enter_context(mock.patch('pokezero.owning_worker_runtime.configure_compilation_cache'))
            stack.enter_context(mock.patch.object(jax, 'devices', return_value=[SimpleNamespace(platform='gpu')]))
            stack.enter_context(mock.patch.object(server, 'build_constructor', side_effect=constructor))
            model = stack.enter_context(mock.patch.object(server.evaluators, 'load_v2_from_arguments'))
            with self.assertRaisesRegex(LookupError, 'stop before model work'):
                server.build(args)
            model.assert_not_called()
        self.assertEqual(events, ['install', 'constructor'])

    def test_header_only_advertises_enabled_mode(self):
        from scripts import depthn_live_server as server
        args = self.options()
        search = SimpleNamespace(tree_commit='a'*40, rung='r', max_requests=1, min_price_seconds=0,
                                 session_cap=1, refuse_classes=(), pricer_identity={})
        with mock.patch.object(server, 'world_prior_record', return_value={}):
            self.assertNotIn('warm_only', server.header(args, search))
            args.warm_only = True
            self.assertIs(server.header(args, search)['warm_only'], True)


if __name__ == '__main__':
    unittest.main()
