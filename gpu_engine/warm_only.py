"""Fail closed before JAX backend compilation in a cache-only serving process.

This is intentionally process-wide and irreversible. Cache loads are allowed;
tracing/lowering is not a backend compile. The internal JAX adapter is explicitly
version-gated: an unvalidated runtime must not silently weaken the guarantee.

Fatal diagnostics use one best-effort non-blocking write, then process exit. The
launcher must record exit status and enforce a startup deadline: this is not a
kernel-stall guarantee, and the diagnostic line is not a durable receipt.
"""
import inspect
import os


EXIT_CODE = 78
SUPPORTED_JAX = ('0.12.0',)
PARAMETERS = ('backend', 'module', 'executable_devices', 'options', 'host_callbacks')
_diagnostic_fd = None


def _prepare_diagnostic():
    global _diagnostic_fd
    try:
        os.set_blocking(2, False)
        _diagnostic_fd = 2
    except OSError:
        _diagnostic_fd = None


def refuse(reason):
    """Best-effort marker and unconditional exit; never call warning handlers."""
    try:
        if _diagnostic_fd is not None:
            os.write(_diagnostic_fd, ('WARM_ONLY_MISS: ' + reason + '\n').encode())
    except OSError:
        pass
    finally:
        # A catchable exception could leave an executor or request handler alive.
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
    """Install before initialization; unknown runtimes use the same fatal exit."""
    _prepare_diagnostic()
    import jax
    from jax._src import compiler
    try:
        _install(compiler, jax.__version__)
    except (RuntimeError, TypeError, ValueError):
        refuse('unvalidated compiler runtime')
