"""Fail closed before JAX backend compilation in a cache-only serving process.

This is intentionally process-wide and irreversible. Cache loads are allowed;
tracing/lowering is not a backend compile. The internal JAX adapter is explicitly
version-gated: an unvalidated runtime must not silently weaken the guarantee.
"""
import inspect
import json
import os
from pathlib import Path
import threading
import time


EXIT_CODE = 78
SUPPORTED_JAX = ('0.12.0',)
PARAMETERS = ('backend', 'module', 'executable_devices', 'options', 'host_callbacks')
DIAGNOSTIC_SECONDS = 0.1
_receipt_directory = None


def refuse(reason):
    """Bound diagnostic work, then exit even if a handler or filesystem blocks.

    Receipt and stderr writers are independent daemon threads: neither a full
    pipe nor an unavailable cache filesystem can postpone process termination.
    Receipts are best effort, not an admission or cleanup acknowledgement.
    """
    def receipt():
        if _receipt_directory is not None:
            root = Path(_receipt_directory)
            root.mkdir(parents=True, exist_ok=True)
            name = f'warm-only-miss-{os.getpid()}-{time.time_ns()}.json'
            temporary = root / ('.' + name)
            with temporary.open('w') as stream:
                stream.write(json.dumps(dict(event='WARM_ONLY_MISS', reason=reason, exit_code=EXIT_CODE)) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, root / name)

    def diagnostic():
        os.write(2, ('WARM_ONLY_MISS: ' + reason + '\n').encode())

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    try:
        events = []
        for action in (receipt, diagnostic):
            done = threading.Event()
            def attempt(action=action, done=done):
                try:
                    action()
                except BaseException:
                    pass
                finally:
                    done.set()
            threading.Thread(target=attempt, daemon=True).start()
            events.append(done)
        for done in events:
            done.wait(max(0., deadline - time.monotonic()))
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


def install(*, receipt_directory=None):
    """Install before initialization; unknown runtimes use the same fatal exit."""
    global _receipt_directory
    _receipt_directory = receipt_directory
    import jax
    from jax._src import compiler
    try:
        _install(compiler, jax.__version__)
    except (RuntimeError, TypeError, ValueError):
        refuse('unvalidated compiler runtime')
