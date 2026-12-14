"""Decide whether a native fused run with rank-state digests may be resubmitted as a resume after an attempt ended.
Run it first, every time.

usage: python scripts/v2_resume_check.py OUT ATTEMPT

OUT is the run's output folder; ATTEMPT is the run name of the attempt that ended. Prints one JSON decision and exits 0
only for ``RESUBMIT_ALLOWED``. The decision is derived from the evidence this tool reads itself, never from a verdict
written by the run: every receipt's category is re-derived from its own evidence (pokezero.v2_gate_refusal), and the
coordinator's exit record is read only for its raw codes, after a strict check of its form.

Hard stops (exit 3):

- ``UNCLEARED_REFUSALS``: the rule the trainer's admission applies (pokezero.v2_gate_refusal.admission_findings).
  ``OUT/refusals`` holds any entry at all (a receipt from any attempt or round, valid or not, hidden, or a leftover
  temporary file from an interrupted publication), or that path is not an absent or empty plain folder, or the
  coordinator's last exit record shows the reserved refusal exit or cannot be read. The decision prints the clearing
  instruction; a person, never code, moves the evidence into ``OUT/refusals-cleared/<UTC timestamp>/`` beside a
  one-paragraph note of what was investigated.
- ``GATE_REFUSED``: a valid refusal receipt is bound to ATTEMPT, or to the run's current committed state from any
  attempt. A rank-state gate found corruption; do not resubmit.
- ``INCOMPLETE_EVIDENCE``: ATTEMPT's ranks exited with the reserved refusal code but no valid receipt exists for it,
  a receipt is unreadable or contradicts its own evidence, or the inputs cannot be read.
- ``CONTRADICTION``: the coordinator's record for ATTEMPT shows ranks that all exited 0 while a refusal receipt for
  ATTEMPT exists.

Receipts bound to an earlier attempt and an earlier committed state are listed as stale, for the person reading; they
stop a resume like any other entry.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from pokezero.v2_gate_refusal import (  # noqa: E402
    RESERVED_EXIT, admission_findings, checked_attempt, clearing_instruction, read_exit_record, read_receipts)

GATE_REFUSAL_EXIT = RESERVED_EXIT
HARD_STOP_EXIT = 3


def decide(out, attempt):
    out = Path(out)
    attempt = checked_attempt(attempt)
    try:
        current = hashlib.sha256((out / 'state.json').read_bytes()).hexdigest()
    except FileNotFoundError:
        current = None
    findings = admission_findings(out)
    valid, invalid, partial = read_receipts(out)
    record = read_exit_record(out)            # raises on a malformed record: a hard stop
    codes = record['codes'] if record is not None and record['attempt'] == attempt else None
    ours = [name for name, receipt in valid if receipt['attempt'] == attempt]
    at_head = [name for name, receipt in valid if receipt['attempt'] != attempt
               and current is not None and receipt['state_sha256'] == current]
    stale = [name for name, receipt in valid if receipt['attempt'] != attempt and name not in at_head]
    unreadable = [dict(name=name, reason=reason) for name, reason in invalid]
    reserved = codes is not None and RESERVED_EXIT in codes.values()
    ranks = [] if codes is None else [value for key, value in codes.items() if key.isdigit()]
    all_zero = bool(ranks) and all(value == 0 for value in ranks)
    reasons = []
    if findings:
        reasons.append('UNCLEARED_REFUSALS')
    if ours or at_head:
        reasons.append('GATE_REFUSED')
    if invalid:
        reasons.append('INCOMPLETE_EVIDENCE')    # an unverifiable receipt is never treated as absent
    if reserved and not ours:
        reasons.append('INCOMPLETE_EVIDENCE')
    if ours and all_zero:
        reasons.append('CONTRADICTION')
    decision = 'HARD_STOP' if reasons else 'RESUBMIT_ALLOWED'
    result = dict(decision=decision, reasons=sorted(set(reasons)), attempt=attempt, state_sha256=current,
                  findings=findings, receipts=sorted(ours), receipts_at_current_state=sorted(at_head),
                  stale_receipts=sorted(stale), unreadable=unreadable, partial=sorted(partial), exit_codes=codes,
                  exit_record_attempt=None if record is None else record['attempt'])
    if findings:
        result['instruction'] = clearing_instruction(out)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        result = decide(*argv)
    except (ValueError, OSError) as error:
        result = dict(decision='HARD_STOP', reasons=['INCOMPLETE_EVIDENCE'], error=f'{type(error).__name__}: {error}',
                      instruction=clearing_instruction(argv[0]))
    print(json.dumps(result, sort_keys=True))
    return 0 if result['decision'] == 'RESUBMIT_ALLOWED' else HARD_STOP_EXIT


if __name__ == '__main__':
    raise SystemExit(main())
