"""Fixtures that leave Torch's process-global settings as a module, or a test, found them.

Several learner modules pin one thread or deterministic algorithms for their own tests, and on a CPU without bfloat16
support Torch itself switches the mkldnn backend flag off after a bfloat16 matmul under CPU autocast. CI runs many
modules in one process, so a change that is not put back alters the numerics of everything after it.

A module that changes them assigns:

    setUpModule = torch_state_module_setup()

which records the settings and, immediately, registers the module clean-up that restores them
(``unittest.addModuleCleanup``), so a failing or skipped set-up after that point cannot skip it. A class whose own
tests change them is decorated with ``@restore_after_each_test``; its clean-up is registered before the class's own
``setUp`` runs, so a failing, erroring or skipped test is restored as well.

``RESTORED`` settings are put back. ``CHECKED`` settings are only compared: the inter-op thread count cannot be reset
once Torch has started parallel work, and the float32 matmul precision is a contract of its own; a change to either
raises ``TorchStateDrift`` at clean-up instead of being silently reset. scripts/run_ci_unittest.py additionally refuses
any selector that leaves any of them changed.
"""
import unittest

RESTORED = ('threads', 'deterministic_algorithms', 'deterministic_warn_only', 'mkldnn', 'default_dtype')
CHECKED = ('interop_threads', 'float32_matmul_precision')


class TorchStateDrift(AssertionError):
    """A checked Torch setting changed under a module or test and was not put back."""


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def snapshot(torch):
    return dict(threads=torch.get_num_threads(), deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                mkldnn=torch.backends.mkldnn.enabled, default_dtype=torch.get_default_dtype(),
                interop_threads=torch.get_num_interop_threads(),
                float32_matmul_precision=torch.get_float32_matmul_precision())


def restore(torch, state):
    """Put the RESTORED settings back, then refuse if a CHECKED setting differs."""
    if torch.get_num_threads() != state['threads']:
        torch.set_num_threads(state['threads'])
    torch.use_deterministic_algorithms(state['deterministic_algorithms'], warn_only=state['deterministic_warn_only'])
    torch.backends.mkldnn.enabled = state['mkldnn']
    torch.set_default_dtype(state['default_dtype'])
    now = snapshot(torch)
    drift = {key: (state[key], now[key]) for key in CHECKED if now[key] != state[key]}
    if drift:
        raise TorchStateDrift('Torch settings changed and not put back: ' +
                              ', '.join(f'{key} {old!r} -> {new!r}' for key, (old, new) in drift.items()))


def torch_state_module_setup():
    """A ``setUpModule`` that records the settings and at once registers the clean-up that restores them."""
    def setUpModule():
        torch = _torch()
        if torch is not None:
            unittest.addModuleCleanup(restore, torch, snapshot(torch))
    return setUpModule


def restore_after_each_test(cls):
    """Class decorator: every test of ``cls`` restores the settings it found, whatever its outcome. The clean-up is
    registered before the class's own ``setUp`` runs."""
    original = cls.setUp

    def setUp(self):
        torch = _torch()
        if torch is not None:
            self.addCleanup(restore, torch, snapshot(torch))
        original(self)

    cls.setUp = setUp
    return cls
