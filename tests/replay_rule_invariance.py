"""Witness helpers for a required site that is identical at both simulator revisions.

A revision-invariant site's witness test calls `assert_identical_at_both_revisions` with a function that runs
the same inputs through the module against one simulator checkout and returns the output. The helper runs it at
both described revisions and asserts that the outputs are equal. It never skips: a missing checkout fails, so
the invariance is always shown at both revisions.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from pokezero import replay_rules as rr

ROOT_VARIABLES = ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT')


def _head(root):
    try:
        return subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return None


def simulator_roots():
    """{revision: checkout path} for each described revision whose checkout the environment names."""
    roots = {}
    for variable in ROOT_VARIABLES:
        root = os.environ.get(variable)
        if root and Path(root).is_dir():
            head = _head(root)
            if head in rr.DESCRIBED_REVISIONS:
                roots[head] = Path(root)
    return roots


def assert_identical_at_both_revisions(case, produce, roots=None):
    """Assert that `produce(revision, checkout)` returns the same output at both described revisions.

    `produce` runs the same inputs through the module under test against the given simulator checkout. A
    missing checkout fails the test."""
    roots = simulator_roots() if roots is None else roots
    missing = [revision for revision in rr.DESCRIBED_REVISIONS if revision not in roots]
    case.assertEqual(missing, [], 'the invariance needs a simulator checkout at each described revision')
    outputs = {revision: produce(revision, roots[revision]) for revision in rr.DESCRIBED_REVISIONS}
    champion, successor = (outputs[revision] for revision in rr.DESCRIBED_REVISIONS)
    case.assertEqual(champion, successor, 'the site is not identical at both revisions')
    return champion
