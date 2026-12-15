"""Decide whether a qualifying source-guard run on a candidate commit carries forward to a frozen commit.

Terms (the carry-forward ruling):
- the candidate is an ancestor of the frozen commit, and both are exact commit ids;
- Git tree entries (path, mode, type, object id) are compared, never file digests alone;
- outside tests/ nothing differs;
- under tests/ the only permitted differences are
  (1) NEW regular files named in the policy's ``allowed_new_tests``, each a ``tests/test_*.py`` file outside fixtures;
  (2) the policy's exact enrolment table, whose HAND table may gain rows and may convert exactly the policy's named
      ``conversions`` rows from three fields to four: the original three fields kept and only a witness reference
      appended, that witness test existing at the frozen commit; every other line byte-identical, no duplicate key,
      and the table still a literal;
  (3) the policy's ``pr_files``: those exact paths may change only to the blobs the named pull request's merge commit
      introduced. The trusted wrapper establishes that merge commit at freeze from the forge (the pull request merged,
      and its merge commit) and passes it here; this script corroborates it with git (an ancestor of frozen whose
      message names the pull request) and compares the blobs;
- none of those permitted paths may be a path the qualifying run executed or bound (its recorded import closure and
  its mandatory modules and inputs);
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
import ast
import difflib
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
    conversions = policy.get('conversions', [])
    if not isinstance(conversions, list) or any(not (isinstance(k, list) and len(k) == 2 and all(isinstance(x, str) for x in k))
                                                for k in conversions):
        raise ValueError('conversions must be a list of [rule, path] keys')
    pr = policy.get('pr_files')
    if pr is not None:
        if not (isinstance(pr, dict) and isinstance(pr.get('pull_request'), int) and 'merge_commit' not in pr
                and isinstance(pr.get('paths'), list) and pr['paths']
                and all(isinstance(x, str) and x.startswith('tests/') and '/fixtures/' not in x for x in pr['paths'])):
            raise ValueError('pr_files needs pull_request (int) and paths under tests/ outside fixtures; its merge commit is established at freeze, never in the policy')
    return policy


def _hand(text: str):
    """The enrolment HAND table: {key: value} plus each key's source line span, refusing a nonliteral table or a
    duplicate key."""
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'HAND' for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise ValueError('HAND is not a dict literal')
            values, spans = {}, {}
            for k, v in zip(node.value.keys, node.value.values):
                key, val = ast.literal_eval(k), ast.literal_eval(v)
                if key in values:
                    raise ValueError(f'duplicate HAND key {key!r}')
                values[key], spans[key] = val, (k.lineno, v.end_lineno)
            return values, spans
    raise ValueError('no HAND table')


def _witness_path(ref) -> str | None:
    """The test file a witness reference names: 'tests/x.py' or a dotted test id 'tests.test_x.Class.method'."""
    if not isinstance(ref, str):
        return None
    if ref.endswith('.py'):
        return ref
    parts = ref.split('.')
    return '/'.join(parts[:2]) + '.py' if len(parts) >= 2 and parts[0] == 'tests' else None


def enrolment_change(repo: str, candidate: str, frozen: str, path: str, conversions, frozen_entries) -> list[str]:
    """Problems with the enrolment table's change (empty when it is only added rows and the named conversions)."""
    old_text = _git(repo, 'show', f'{candidate}:{path}').stdout
    new_text = _git(repo, 'show', f'{frozen}:{path}').stdout
    try:
        old, old_spans = _hand(old_text)
        new, new_spans = _hand(new_text)
    except (ValueError, SyntaxError) as error:
        return [f'table: {error}']
    named = {tuple(k) for k in conversions}
    problems = []
    for key in old:
        if key not in new:
            problems.append(f'row removed: {key!r}')
        elif new[key] != old[key]:
            if key not in named:
                problems.append(f'unnamed row changed: {key!r}')
                continue
            o, n = old[key], new[key]
            if not (isinstance(o, tuple) and isinstance(n, tuple) and len(o) == 3 and len(n) == 4 and n[:3] == o):
                problems.append(f'conversion is not three fields kept plus one appended: {key!r}')
                continue
            witness = _witness_path(n[3])
            if witness is None or witness not in frozen_entries:
                problems.append(f'conversion witness {n[3]!r} does not exist at frozen: {key!r}')
    for key in named:
        if key in old and key in new and new[key] == old[key]:
            continue
    allowed_old = set().union(*[set(range(a, b + 1)) for k, (a, b) in old_spans.items() if k in named]) if named else set()
    allowed_new = set().union(*[set(range(a, b + 1)) for k, (a, b) in new_spans.items() if k in named or k not in old])
    old_lines, new_lines = old_text.splitlines(), new_text.splitlines()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        if any(i + 1 not in allowed_old for i in range(i1, i2)) or any(j + 1 not in allowed_new for j in range(j1, j2)):
            problems.append(f'lines outside permitted rows changed (candidate {i1 + 1}-{i2}, frozen {j1 + 1}-{j2})')
    return problems


def executed_paths(guard: Mapping) -> set[str]:
    """Every repository path the qualifying run executed (its recorded import closure) or bound (mandatory modules and
    inputs), read from the run's own guard document."""
    from gpu_engine import a2_source_guard_run as R
    closure = (guard.get('import_closure') or {}).get('paths')
    if not isinstance(closure, Mapping) or not closure:
        raise ValueError("the run's guard document has no import_closure.paths")
    return set(closure) | set(R.MANDATORY_READERS.values()) | set(R.MANDATORY_CHECKER.values()) | set(R.MANDATORY_INPUTS)


def decide(repo: str, candidate: str, frozen: str, policy: Mapping, executed: set[str],
           pr_merge_commit: str | None = None) -> dict:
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
    pr = policy.get('pr_files') or {}
    pr_paths = set(pr.get('paths') or ())
    merged = {}
    if pr_paths:
        merge = pr_merge_commit or ''
        if not _HEX40.fullmatch(merge):
            refusals.append('REFUSE_CARRY_PR_IDENTITY')
            findings.append({'why': 'no forge-verified merge commit supplied for the named pull request'})
        elif (_git(repo, 'merge-base', '--is-ancestor', merge, frozen, check=False).returncode != 0
                or not re.search(rf"(?:^|[\s(])#{pr['pull_request']}(?:[\s),:]|$)",
                                 _git(repo, 'log', '-1', '--format=%s', merge, check=False).stdout.strip())):
            refusals.append('REFUSE_CARRY_PR_IDENTITY')
            findings.append({'why': 'pr_files merge commit is not an ancestor of frozen naming its pull request', 'commit': merge})
        if _HEX40.fullmatch(merge) and _git(repo, 'cat-file', '-t', merge, check=False).stdout.strip() == 'commit':
            merged = tree_entries(repo, merge)
    permitted = allowed | {table} | pr_paths
    touched = sorted(permitted & executed)
    if touched:
        refusals.append('REFUSE_CARRY_EXECUTED_PATH')
        findings.append({'why': 'a path the policy lets change was executed or bound by the run', 'paths': touched})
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
            problems = enrolment_change(repo, candidate, frozen, path, policy.get('conversions', []), new)
            if not problems:
                deltas.append(dict(entry, kind='enrolment_rows_added_or_converted'))
            else:
                refusals.append('REFUSE_CARRY_ENROLMENT_NOT_ADDITIVE'); findings.append(dict(entry, why=problems))
        elif path in pr_paths and a[1] == 'blob':
            if merged.get(path) == b:
                deltas.append(dict(entry, kind='pull_request_blob', pull_request=pr['pull_request']))
            else:
                refusals.append('REFUSE_CARRY_PR_BLOB'); findings.append(dict(entry, why='frozen blob is not the pull request merge blob'))
        else:
            refusals.append('REFUSE_CARRY_MODIFIED'); findings.append(dict(entry, why='existing file modified'))
    return {'schema': SCHEMA, 'candidate': candidate, 'frozen': frozen, 'carries': not refusals,
            'refusals': sorted(set(refusals)), 'findings': findings, 'deltas': deltas,
            'policy': {'enrolment_table': table, 'allowed_new_tests': sorted(allowed),
                       'conversions': sorted(map(list, policy.get('conversions', []))), 'pr_files': pr or None}}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', default='.')
    ap.add_argument('--candidate', required=True, help='the exact commit the qualifying run executed')
    ap.add_argument('--frozen', required=True, help='the exact frozen commit')
    ap.add_argument('--guard', required=True, help="the qualifying run's guard.json (its executed and bound paths)")
    ap.add_argument('--pr-merge-commit', default=None,
                    help="the named pull request's merge commit, as the trusted wrapper verified it on the forge at freeze")
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    verdict = decide(args.repo, args.candidate, args.frozen, load_policy(),
                     executed_paths(json.loads(Path(args.guard).read_text())), args.pr_merge_commit)
    text = json.dumps(verdict, indent=1, sort_keys=True) + '\n'
    (Path(args.out).write_text(text) if args.out else sys.stdout.write(text))
    return 0 if verdict['carries'] else 2


if __name__ == '__main__':
    sys.exit(main())
