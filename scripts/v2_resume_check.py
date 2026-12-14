"""Decide whether a native fused run may be resubmitted as a resume after an attempt ended. Run it first, every time.

usage: python scripts/v2_resume_check.py OUT ATTEMPT

OUT is the run's output folder; ATTEMPT is the run name of the attempt that ended. Prints one JSON decision and exits 0
only for ``RESUBMIT_ALLOWED``. The decision is derived from the evidence this tool reads itself, never from a verdict
written by the run: every receipt's category is re-derived from its own evidence (pokezero.v2_gate_refusal), and the
coordinator's exit record is read only for its raw codes.

Hard stops (exit 3):

- ``GATE_REFUSED``: a valid refusal receipt is bound to ATTEMPT, or to the run's current committed state from any
  attempt. A rank-state gate found corruption; do not resubmit.
- ``INCOMPLETE_EVIDENCE``: ATTEMPT's ranks exited with the reserved refusal code but no valid receipt exists, or a
  receipt for ATTEMPT is unreadable or contradicts its own evidence.
- ``CONTRADICTION``: the coordinator's record for ATTEMPT shows ranks that all exited 0 while a refusal receipt for
  ATTEMPT exists.

Receipts bound to an earlier attempt and an earlier committed state are reported as stale and do not stop a resume.
So are leftover temporary files from an interrupted publication, which are never receipts.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from pokezero.v2_gate_refusal import checked_attempt, read_receipts  # noqa: E402

GATE_REFUSAL_EXIT = 79     # gpu_engine.v2_distributed.GATE_REFUSAL_EXIT; a test keeps the two equal
HARD_STOP_EXIT = 3


def _exit_codes(out, attempt):
    """The raw per-rank exit codes the coordinator recorded for ATTEMPT, or None when it recorded none for it."""
    try:
        record = json.loads((Path(out) / 'rank-exit.json').read_bytes())
    except FileNotFoundError:
        return None
    if type(record) is not dict or record.get('attempt') != attempt:
        return None
    codes = record.get('codes')
    if type(codes) is not dict or any(type(key) is not str or type(value) is not int for key, value in codes.items()):
        raise ValueError('the coordinator exit record has malformed codes')
    return codes


def decide(out, attempt):
    out = Path(out)
    attempt = checked_attempt(attempt)
    try:
        current = hashlib.sha256((out / 'state.json').read_bytes()).hexdigest()
    except FileNotFoundError:
        current = None
    valid, invalid, partial = read_receipts(out)
    ours = [name for name, receipt in valid if receipt['attempt'] == attempt]
    at_head = [name for name, receipt in valid if receipt['attempt'] != attempt
               and current is not None and receipt['state_sha256'] == current]
    stale = [name for name, receipt in valid if receipt['attempt'] != attempt and name not in at_head]
    unreadable = [dict(name=name, reason=reason) for name, reason in invalid]
    codes = _exit_codes(out, attempt)
    reserved = codes is not None and any(value == GATE_REFUSAL_EXIT for value in codes.values())
    all_zero = codes is not None and bool(codes) and all(value == 0 for value in codes.values())
    reasons = []
    if ours or at_head:
        reasons.append('GATE_REFUSED')
    if invalid:
        reasons.append('INCOMPLETE_EVIDENCE')    # an unverifiable receipt is never treated as absent
    if reserved and not ours:
        reasons.append('INCOMPLETE_EVIDENCE')
    if ours and all_zero:
        reasons.append('CONTRADICTION')
    decision = 'HARD_STOP' if reasons else 'RESUBMIT_ALLOWED'
    return dict(decision=decision, reasons=sorted(set(reasons)), attempt=attempt, state_sha256=current,
                receipts=sorted(ours), receipts_at_current_state=sorted(at_head), stale_receipts=sorted(stale),
                unreadable=unreadable, partial=sorted(partial), exit_codes=codes)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        result = decide(*argv)
    except (ValueError, OSError) as error:
        result = dict(decision='HARD_STOP', reasons=['INCOMPLETE_EVIDENCE'], error=f'{type(error).__name__}: {error}')
    print(json.dumps(result, sort_keys=True))
    return 0 if result['decision'] == 'RESUBMIT_ALLOWED' else HARD_STOP_EXIT


if __name__ == '__main__':
    raise SystemExit(main())
