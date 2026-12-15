"""The trusted carry-forward wrapper, run once at freeze: it establishes the named pull request's merge on the forge,
then runs the carry-forward verifier and writes the receipt.

    python scripts/a2_source_guard_carry_forward_freeze.py --repo . --candidate CANDIDATE --frozen FROZEN \\
        --guard guard.json --out CARRY-FORWARD-RECEIPT.json

The forge step (only when the policy names ``pr_files``): ``gh pr view <N> --json number,state,mergedAt,mergeCommit``
must report that number, state MERGED, a merge time and a 40-hex merge commit. The raw response's sha256 is recorded.
The verifier then corroborates that merge commit with git and compares the named files' tree entries. No caller supplies
the merge commit or the receipt. Exit 0 when the run carries forward, 2 when it does not, 3 when the forge refuses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a2_source_guard_tree_diff as T  # noqa: E402

SCHEMA = 'pokezero.a2.source_guard_carry_forward_receipt.v1'


def forge_merge(number: int, run=subprocess.run) -> tuple[str | None, dict]:
    """(merge commit or None, evidence) for the pull request, from the forge's own record."""
    proc = run(['gh', 'pr', 'view', str(number), '--json', 'number,state,mergedAt,mergeCommit'],
               capture_output=True, text=True)
    evidence = {'pull_request': number, 'returncode': proc.returncode,
                'response_sha256': hashlib.sha256(proc.stdout.encode()).hexdigest()}
    if proc.returncode != 0:
        return None, dict(evidence, why='forge query failed')
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None, dict(evidence, why='forge response is not JSON')
    oid = ((data.get('mergeCommit') or {}).get('oid') or '')
    ok = (data.get('number') == number and data.get('state') == 'MERGED' and bool(data.get('mergedAt'))
          and re.fullmatch(r'[0-9a-f]{40}', oid) is not None)
    evidence.update(state=data.get('state'), merged_at=data.get('mergedAt'), merge_commit=oid or None)
    return (oid if ok else None), (evidence if ok else dict(evidence, why='not merged on the forge'))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', default='.')
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--guard', required=True, help="the qualifying run's guard.json")
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    policy = T.load_policy()
    guard_bytes = Path(args.guard).read_bytes()
    merge, forge = None, None
    if policy.get('pr_files'):
        merge, forge = forge_merge(policy['pr_files']['pull_request'])
    verdict = T.decide(args.repo, args.candidate, args.frozen, policy, T.executed_paths(json.loads(guard_bytes)), merge)
    receipt = {'schema': SCHEMA, 'verdict': verdict, 'forge': forge,
               'guard_sha256': hashlib.sha256(guard_bytes).hexdigest(),
               'policy_sha256': hashlib.sha256(T.POLICY.read_bytes()).hexdigest(),
               'verifier_sha256': hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest()}
    Path(args.out).write_text(json.dumps(receipt, indent=1, sort_keys=True) + '\n')
    if forge is not None and merge is None:
        return 3
    return 0 if verdict['carries'] else 2


if __name__ == '__main__':
    sys.exit(main())
