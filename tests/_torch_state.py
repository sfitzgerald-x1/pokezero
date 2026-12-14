"""Module fixtures that leave Torch's process-global settings as the module found them.

Several learner modules pin one thread or deterministic algorithms for their own tests, and a CPU bfloat16 autocast
step can switch the mkldnn backend flag off. CI runs many modules in one process, so a module that does not put those
settings back changes the numerics of every module after it. A module that changes them assigns:

    setUpModule, tearDownModule = torch_state_fixtures()

A class whose own tests change them (on arm64, a CPU bfloat16 autocast step switched mkldnn off) is decorated with
@restore_after_each_test, so a later test in the same module does not inherit the change.

scripts/run_ci_unittest.py refuses any selector that leaves these settings changed.
"""


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def snapshot(torch):
    return (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(), torch.backends.mkldnn.enabled, torch.get_default_dtype())


def restore(torch, state):
    threads, deterministic, warn_only, mkldnn, dtype = state
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    torch.backends.mkldnn.enabled = mkldnn
    torch.set_default_dtype(dtype)


def torch_state_fixtures():
    """(setUpModule, tearDownModule) that save the settings before the module's tests and restore them after."""
    saved = []

    def setUpModule():
        torch = _torch()
        if torch is not None:
            saved.append(snapshot(torch))

    def tearDownModule():
        if saved:
            restore(_torch(), saved.pop())

    return setUpModule, tearDownModule


def restore_after_each_test(cls):
    """Class decorator: every test of `cls` restores the settings it found when it finishes."""
    original = cls.setUp

    def setUp(self):
        torch = _torch()
        if torch is not None:
            self.addCleanup(restore, torch, snapshot(torch))
        original(self)

    cls.setUp = setUp
    return cls
