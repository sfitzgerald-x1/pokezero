"""Decide whether a qualifying source-guard run counts for a frozen tree.

A run counts for the frozen tree when every path the run executed or bound is byte-identical in both trees, and
every other difference is either a test file ADDED under tests/ or a named enrolment table that only GAINS lines.
Anything else refuses by name.

    python scripts/a2_source_guard_tree_diff.py --repo . --run-commit RUN --frozen-commit FROZEN \\
        --guard guard.json [--enrolment-path PATH ...] [--out verdict.json]

The bound paths are the run's observed import closure (``import_closure.paths`` in guard.json), the guard's mandatory
reader and checker modules and its mandatory inputs. Both commits are read from git; nothing is checked out.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SCHEMA = 'pokezero.a2.source_guard_tree_diff.v1'


def _git(repo: str, *args: str) -> str:
    return subprocess.run(['git', '-C', repo, *args], check=True, capture_output=True, text=True).stdout


def tree_listing(repo: str, commit: str) -> dict[str, str]:
    """path -> blob sha1 for every file in the commit's tree."""
    out = {}
    for line in _git(repo, 'ls-tree', '-r', '--full-tree', commit).splitlines():
        meta, path = line.split('\t', 1)
        _, kind, sha = meta.split()
        if kind == 'blob':
            out[path] = sha
    return out


def bound_paths(guard: Mapping) -> set[str]:
    """Every repository path the run executed (its observed import closure) or bound (mandatory modules and inputs)."""
    from gpu_engine import a2_source_guard_run as R   # the run's own rosters, never a copy
    closure = (guard.get('import_closure') or {}).get('paths')
    if not isinstance(closure, Mapping) or not closure:
        raise ValueError('guard.json has no import_closure.paths: the run did not record what it executed')
    return set(closure) | set(R.MANDATORY_READERS.values()) | set(R.MANDATORY_CHECKER.values()) | set(R.MANDATORY_INPUTS)


def only_added_lines(repo: str, frozen: str, run: str, path: str) -> bool:
    """True when the file in ``frozen`` is the file in ``run`` with lines only added (no line removed or changed)."""
    diff = _git(repo, 'diff', '--unified=0', '--no-color', run, frozen, '--', path)
    for line in diff.splitlines():
        if line.startswith('---') or line.startswith('+++'):
            continue
        if line.startswith('-'):
            return False
    return True


def decide(repo: str, run_commit: str, frozen_commit: str, guard: Mapping,
           enrolment_paths: Iterable[str] = ()) -> dict:
    run_tree, frozen_tree = tree_listing(repo, run_commit), tree_listing(repo, frozen_commit)
    bound = bound_paths(guard)
    enrolment = set(enrolment_paths)
    refusals, findings = [], {'bound_changed': [], 'bound_missing': [], 'removed': [], 'changed': [],
                              'added_outside_tests': [], 'enrolment_not_additive': [], 'added_tests': [],
                              'enrolment_added_lines': []}
    for path in sorted(bound):
        a, b = run_tree.get(path), frozen_tree.get(path)
        if a is None or b is None:
            findings['bound_missing'].append(path)
        elif a != b:
            findings['bound_changed'].append(path)
    for path in sorted(set(run_tree) | set(frozen_tree)):
        if path in bound:
            continue
        a, b = run_tree.get(path), frozen_tree.get(path)
        if a == b:
            continue
        if b is None:
            findings['removed'].append(path)
        elif a is None:
            (findings['added_tests'] if path.startswith('tests/') else findings['added_outside_tests']).append(path)
        elif path in enrolment:
            (findings['enrolment_added_lines'] if only_added_lines(repo, frozen_commit, run_commit, path)
             else findings['enrolment_not_additive']).append(path)
        else:
            findings['changed'].append(path)
    for key, code in (('bound_changed', 'REFUSE_TREE_BOUND_PATH_CHANGED'), ('bound_missing', 'REFUSE_TREE_BOUND_PATH_MISSING'),
                      ('removed', 'REFUSE_TREE_PATH_REMOVED'), ('changed', 'REFUSE_TREE_PATH_CHANGED'),
                      ('added_outside_tests', 'REFUSE_TREE_ADDED_OUTSIDE_TESTS'),
                      ('enrolment_not_additive', 'REFUSE_TREE_ENROLMENT_NOT_ADDITIVE')):
        if findings[key]:
            refusals.append(code)
    return {'schema': SCHEMA, 'run_commit': run_commit, 'frozen_commit': frozen_commit, 'counts': not refusals,
            'refusals': refusals, 'bound_paths': len(bound),
            'bound_sha256': hashlib.sha256(json.dumps(sorted(bound)).encode()).hexdigest(), 'findings': findings}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', default='.')
    ap.add_argument('--run-commit', required=True)
    ap.add_argument('--frozen-commit', required=True)
    ap.add_argument('--guard', required=True, help="the qualifying run's guard.json")
    ap.add_argument('--enrolment-path', action='append', default=[], help='an enrolment table that may only gain lines')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    verdict = decide(args.repo, args.run_commit, args.frozen_commit, json.loads(Path(args.guard).read_text()),
                     args.enrolment_path)
    text = json.dumps(verdict, indent=1, sort_keys=True) + '\n'
    (Path(args.out).write_text(text) if args.out else sys.stdout.write(text))
    return 0 if verdict['counts'] else 2


if __name__ == '__main__':
    sys.exit(main())
