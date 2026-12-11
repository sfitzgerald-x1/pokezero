"""Fail closed before JAX backend compilation in a cache-only serving process.

This is intentionally process-wide and irreversible. Cache loads are allowed;
tracing/lowering is not a backend compile. The internal JAX adapter is explicitly
version-gated: an unvalidated runtime must not silently weaken the guarantee.
"""
import inspect
import os


EXIT_CODE = 78
SUPPORTED_JAX = ('0.12.0',)
PARAMETERS = ('backend', 'module', 'executable_devices', 'options', 'host_callbacks')


def refuse(reason):
    """Exit even from a serving thread or an exception-catching request handler."""
    try:
        os.write(2, ('WARM_ONLY_MISS: ' + reason + '\n').encode())
    finally:
        # Raising an Exception is not sufficient: request handlers may catch it
        # and keep the process (and its device allocation) alive indefinitely.
        os._exit(EXIT_CODE)


def _install(compiler, version):
    if version not in SUPPORTED_JAX:
        raise RuntimeError('warm-only requires a validated JAX runtime')
    original = getattr(compiler, 'backend_compile_and_load', None)
    if getattr(original, '_warm_only', False):
        return
    if not callable(original) or tuple(inspect.signature(original).parameters) != PARAMETERS:
        raise RuntimeError('warm-only cannot validate the JAX compile entrypoint')

    def deny(backend, module, executable_devices, options, host_callbacks):
        refuse('backend compilation refused')

    deny._warm_only = True
    compiler.backend_compile_and_load = deny


def install():
    """Install before model/constructor initialization; refuse unknown runtimes."""
    import jax
    from jax._src import compiler
    _install(compiler, jax.__version__)
