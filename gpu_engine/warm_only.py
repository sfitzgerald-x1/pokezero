"""Fail closed before JAX backend compilation in a cache-only serving process.

This is intentionally process-wide and irreversible. Cache loads are allowed;
tracing/lowering is not a backend compile. The internal JAX adapter is explicitly
version-gated: an unvalidated runtime must not silently weaken the guarantee.

The fatal path only exits with status 78; it performs no I/O and leaves ordinary
logging descriptors unchanged. The launcher must record exit status and enforce
a startup deadline as the backstop for kernel-level stalls.
"""
import inspect
import os


EXIT_CODE = 78
SUPPORTED_JAX = ('0.12.0',)
PARAMETERS = ('backend', 'module', 'executable_devices', 'options', 'host_callbacks')


def refuse(reason):
    """Exit without diagnostics; the caller's reason is for inspection only."""
    # A catchable exception could leave an executor or request handler alive.
    os._exit(EXIT_CODE)


def _install(compiler, version):
    if version not in SUPPORTED_JAX:
        raise RuntimeError('warm-only requires a validated JAX runtime')
    original = getattr(compiler, 'backend_compile_and_load', None)
    if getattr(original, '_warm_only', False):
        return
    if not callable(original):
        raise RuntimeError('warm-only cannot validate the JAX compile entrypoint')
    parameters = inspect.signature(original).parameters.values()
    actual = tuple((p.name, p.kind, p.default) for p in parameters)
    expected = tuple((name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                      inspect.Parameter.empty) for name in PARAMETERS)
    if actual != expected:
        raise RuntimeError('warm-only cannot validate the JAX compile entrypoint')

    def deny(*args, **kwargs):
        refuse('backend compilation refused')

    deny._warm_only = True
    compiler.backend_compile_and_load = deny


def install():
    """Install before initialization; unknown runtimes use the same fatal exit."""
    try:
        import jax
        if jax.__version__ not in SUPPORTED_JAX:
            raise RuntimeError('warm-only requires a validated JAX runtime')
        from jax._src import compiler
        _install(compiler, jax.__version__)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        refuse('unvalidated compiler runtime')
