"""Run an explicit unittest selection and require real, unskipped execution.

Each selector runs as its own top-level suite, so its class and module teardown finish before the next selector
starts. When Torch is installed, the runner also requires every selector to leave Torch's process-global settings
(thread count, deterministic-algorithms mode, the mkldnn backend flag and the default dtype) as it found them: a
module that changes them for its own tests must restore them, or a later module in the same process runs under them.
"""
import sys
import unittest


def torch_global_state():
    """Torch's process-global settings that change numerics for later tests, or None without Torch."""
    try:
        import torch
    except ImportError:
        return None
    return {
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "default_dtype": str(torch.get_default_dtype()),
    }


class _SelectorSuite(unittest.TestSuite):
    """The selected suites in order, each run as a top-level suite, with Torch's global settings compared around it."""

    def __init__(self, named, snapshot):
        super().__init__([suite for _, suite in named])
        self.named, self.snapshot, self.leaks = named, snapshot, []

    def run(self, result, debug=False):
        for name, suite in self.named:
            if result.shouldStop:
                break
            before = self.snapshot()
            # Each selector suite runs as a top-level suite (this run() does not mark the result as entered), so
            # unittest tears down its last class and module before the comparison below.
            suite.run(result)
            after = self.snapshot()
            if before != after:
                self.leaks.append((name, {key: (before[key], after[key]) for key in before if before[key] != after[key]}))
        return result


def run_selected(names, snapshot=torch_global_state):
    if not names:
        raise ValueError("At least one test selector is required")

    loader = unittest.TestLoader()
    named = []
    for name in names:
        selected = loader.loadTestsFromName(name)
        if not selected.countTestCases():
            raise ValueError(f"No tests found for {name}")
        named.append((name, unittest.TestSuite([selected])))

    suite = _SelectorSuite(named, snapshot)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for name, changed in suite.leaks:
        details = ", ".join(f"{key} {old!r} -> {new!r}" for key, (old, new) in changed.items())
        print(f"TORCH GLOBAL STATE LEAK: {name} left {details}", file=sys.stderr)
    return int(not result.wasSuccessful() or bool(result.skipped) or result.testsRun == 0 or bool(suite.leaks))


if __name__ == "__main__":
    raise SystemExit(run_selected(sys.argv[1:]))
