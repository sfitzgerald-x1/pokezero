"""Decide whether a qualifying source-guard run on a candidate commit carries forward to a frozen commit.

Terms (the carry-forward ruling):
- the candidate is an ancestor of the frozen commit, and both are exact commit ids;
- Git tree entries (path, mode, type, object id) are compared, never file digests alone;
- outside tests/ nothing differs;
- under tests/ the only permitted differences are (1) NEW regular files named in the policy's ``allowed_new_tests``,
  each a ``tests/test_*.py`` file, and (2) the policy's exact enrolment table, changed by added lines only, every
  existing line unchanged and in order;
- refused: deletions, renames (a deletion plus an addition), modified existing files, mode or type changes,
  symlinks, submodules, helpers, package initializers and any fixture.
Every permitted delta is recorded with its old and new object ids.

The policy file (gpu_engine/a2_source_guard_carry_forward.json) and this script are bound into the qualifying run's
identity before the run, so the verifier and its exceptions are frozen with it.

    python scripts/a2_source_guard_tree_diff.py --repo . --candidate CANDIDATE --frozen FROZEN [--out verdict.json]

Standard library only. Exit 0 when the run carries forward, 2 when it does not.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Mapping, Sequence

SCHEMA = 'pokezero.a2.source_guard_tree_diff.v2'
POLICY = Path(__file__).resolve().parents[1] / 'gpu_engine' / 'a2_source_guard_carry_forward.json'
POLICY_SCHEMA = 'pokezero.a2.source_guard_carry_forward.v1'
_HEX40 = re.compile(r'[0-9a-f]{40}')
REGULAR = ('100644', '100755')


def _git(repo: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-C', repo, *args], check=check, capture_output=True, text=True)


def tree_entries(repo: str, commit: str) -> dict[str, tuple[str, str, str]]:
    """path -> (mode, type, object id) for every entry of the commit's full tree (blobs, symlinks, submodules)."""
    out = {}
    for line in _git(repo, 'ls-tree', '-r', '--full-tree', commit).stdout.splitlines():
        meta, path = line.split('\t', 1)
        mode, kind, oid = meta.split()
        out[path] = (mode, kind, oid)
    return out


def load_policy(path: Path = POLICY) -> dict:
    policy = json.loads(Path(path).read_text())
    if policy.get('schema') != POLICY_SCHEMA:
        raise ValueError(f'carry-forward policy schema {policy.get("schema")!r}')
    table = policy.get('enrolment_table')
    allowed = policy.get('allowed_new_tests')
    if not isinstance(table, str) or not table.startswith('tests/') or not isinstance(allowed, list):
        raise ValueError('carry-forward policy needs enrolment_table under tests/ and an allowed_new_tests list')
    for p in allowed:
        if not (isinstance(p, str) and p.startswith('tests/') and fnmatch(Path(p).name, 'test_*.py')
                and '/fixtures/' not in p and Path(p).name != '__init__.py'):
            raise ValueError(f'allowed new test {p!r} is not a tests/**/test_*.py file outside fixtures')
    return policy


def additive_only(repo: str, candidate: str, frozen: str, path: str) -> bool:
    """True when the frozen file is the candidate file with lines only added: every candidate line kept, in order."""
    old = _git(repo, 'show', f'{candidate}:{path}').stdout.splitlines()
    new = _git(repo, 'show', f'{frozen}:{path}').stdout.splitlines()
    i = 0
    for line in new:
        if i < len(old) and line == old[i]:
            i += 1
    return i == len(old) and len(new) > len(old)


def decide(repo: str, candidate: str, frozen: str, policy: Mapping) -> dict:
    refusals, deltas, findings = [], [], []
    for name, commit in (('candidate', candidate), ('frozen', frozen)):
        if not _HEX40.fullmatch(commit or '') or _git(repo, 'cat-file', '-t', commit, check=False).stdout.strip() != 'commit':
            refusals.append('REFUSE_CARRY_COMMIT')
            findings.append({'why': f'{name} is not an exact commit id', 'commit': commit})
    if refusals:
        return {'schema': SCHEMA, 'carries': False, 'refusals': sorted(set(refusals)), 'findings': findings, 'deltas': []}
    if _git(repo, 'merge-base', '--is-ancestor', candidate, frozen, check=False).returncode != 0:
        refusals.append('REFUSE_CARRY_NOT_ANCESTOR')
    old, new = tree_entries(repo, candidate), tree_entries(repo, frozen)
    table, allowed = policy['enrolment_table'], set(policy['allowed_new_tests'])
    for path in sorted(set(old) | set(new)):
        a, b = old.get(path), new.get(path)
        if a == b:
            continue
        entry = {'path': path, 'old': a, 'new': b}
        if not path.startswith('tests/'):
            refusals.append('REFUSE_CARRY_OUTSIDE_TESTS'); findings.append(dict(entry, why='changed outside tests/'))
        elif a is None:
            if b[1] != 'blob' or b[0] not in REGULAR:
                refusals.append('REFUSE_CARRY_TYPE'); findings.append(dict(entry, why='new entry is not a regular file'))
            elif path not in allowed:
                refusals.append('REFUSE_CARRY_UNLISTED_ADDITION'); findings.append(dict(entry, why='new file not in allowed_new_tests'))
            else:
                deltas.append(dict(entry, kind='new_test'))
        elif b is None:
            refusals.append('REFUSE_CARRY_DELETION'); findings.append(dict(entry, why='deleted or renamed'))
        elif a[:2] != b[:2]:
            refusals.append('REFUSE_CARRY_TYPE'); findings.append(dict(entry, why='mode or type changed'))
        elif path == table and a[1] == 'blob' and a[0] in REGULAR:
            if additive_only(repo, candidate, frozen, path):
                deltas.append(dict(entry, kind='enrolment_rows_added'))
            else:
                refusals.append('REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'); findings.append(dict(entry, why='enrolment table changed beyond added rows'))
        else:
            refusals.append('REFUSE_CARRY_MODIFIED'); findings.append(dict(entry, why='existing file modified'))
    return {'schema': SCHEMA, 'candidate': candidate, 'frozen': frozen, 'carries': not refusals,
            'refusals': sorted(set(refusals)), 'findings': findings, 'deltas': deltas,
            'policy': {'enrolment_table': table, 'allowed_new_tests': sorted(allowed)}}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', default='.')
    ap.add_argument('--candidate', required=True, help='the exact commit the qualifying run executed')
    ap.add_argument('--frozen', required=True, help='the exact frozen commit')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    verdict = decide(args.repo, args.candidate, args.frozen, load_policy())
    text = json.dumps(verdict, indent=1, sort_keys=True) + '\n'
    (Path(args.out).write_text(text) if args.out else sys.stdout.write(text))
    return 0 if verdict['carries'] else 2


if __name__ == '__main__':
    sys.exit(main())
