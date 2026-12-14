"""Run an explicit unittest selection and require real, unskipped execution, with Torch's global settings unchanged.

Each selector is loaded and run on its own, with its own result, so unittest's module and class fixture bookkeeping
starts fresh for it: its module and class set-up run before its tests, and its class and module teardown after them,
each exactly once, whatever ran before it. The selectors' counts are added up. The run fails on any failure, error,
unexpected success or skip, when a selector selects no tests, or when nothing ran.

When Torch is installed, its process-global settings (``TORCH_SETTINGS``) are read before a selector is LOADED and
after its last teardown: a module that changes them when it is imported (directly, through an import, or in a
``load_tests`` hook), in its fixtures or in its tests is charged to the selector that loaded it. A selector that leaves
any of them changed fails the run and is named with the settings it changed.
"""
import sys
import unittest
from typing import NamedTuple

TORCH_SETTINGS = ('threads', 'interop_threads', 'deterministic_algorithms', 'deterministic_warn_only', 'mkldnn',
                  'default_dtype', 'float32_matmul_precision')


def torch_global_state():
    """Torch's process-global settings that change numerics for later tests (``TORCH_SETTINGS``), or None without
    Torch."""
    try:
        import torch
    except ImportError:
        return None
    return {
        'threads': torch.get_num_threads(),
        'interop_threads': torch.get_num_interop_threads(),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'mkldnn': torch.backends.mkldnn.enabled,
        'default_dtype': str(torch.get_default_dtype()),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
    }


class SelectorOutcome(NamedTuple):
    """One selector's own result: its counts and the settings it left changed (setting -> (before, after))."""
    name: str
    tests_run: int
    failures: int
    errors: int
    skipped: int
    expected_failures: int
    unexpected_successes: int
    changed: dict


def run_selection(names, snapshot=torch_global_state, stream=None):
    """Load and run each selector in turn on its own result; return one ``SelectorOutcome`` per selector. Raises
    ValueError for an empty selection or a selector that selects no tests (the selectors before it have run)."""
    if not names:
        raise ValueError("At least one test selector is required")
    loader = unittest.TestLoader()
    outcomes = []
    for name in names:
        before = snapshot()
        selected = loader.loadTestsFromName(name)
        if not selected.countTestCases():
            raise ValueError(f"No tests found for {name}")
        # A fresh runner and result per selector: unittest's fixture state (the previous class and module, whether a
        # class or module set-up failed) lives on the result, so nothing carries over from the selector before.
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(selected)
        after = snapshot()
        changed = {} if before is None else {key: (before[key], after[key]) for key in before if before[key] != after[key]}
        outcomes.append(SelectorOutcome(name, result.testsRun, len(result.failures), len(result.errors),
                                        len(result.skipped), len(result.expectedFailures),
                                        len(result.unexpectedSuccesses), changed))
    return tuple(outcomes)


def failed(outcomes):
    """Whether the selection fails the strict contract."""
    return (sum(o.tests_run for o in outcomes) == 0
            or any(o.failures or o.errors or o.skipped or o.unexpected_successes or o.changed for o in outcomes))


def run_selected(names, snapshot=torch_global_state):
    outcomes = run_selection(names, snapshot)
    for outcome in outcomes:
        if outcome.changed:
            details = ", ".join(f"{key} {old!r} -> {new!r}" for key, (old, new) in outcome.changed.items())
            print(f"TORCH GLOBAL STATE LEAK: {outcome.name} left {details}", file=sys.stderr)
    totals = {field: sum(getattr(o, field) for o in outcomes)
              for field in ('tests_run', 'failures', 'errors', 'skipped', 'expected_failures', 'unexpected_successes')}
    print("SELECTION: " + f"{len(outcomes)} selectors, " + ", ".join(f"{key}={value}" for key, value in totals.items()),
          file=sys.stderr)
    return int(failed(outcomes))


if __name__ == "__main__":
    raise SystemExit(run_selected(sys.argv[1:]))
