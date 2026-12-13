"""The one loader of DepthN live telemetry rows, and its check: every reader takes its rows from read_rows, which parses
each line and refuses (or, where the reader excludes and counts, skips) a row never acknowledged, before the reader can
read any of its fields.

A row never acknowledged carries the key `acknowledgement`: depthn_live_actor (with maybe-trapped switches on) emits
`'abandoned'` (the transport did not send the choice, or a sent maybe-trapped switch was refused and its re-decision could
not start before the deadline) or `'closed'` (the game ended before the acknowledgement). Its played_action_index may not
be the action played, so nothing in it may be read as live play. The check is on the KEY, whatever its value (a future or
malformed value, None, '', False or 0 included): fail closed.

require_acknowledged is the same check for a row a function receives already parsed (from read_rows, through its
caller): a function that reads played_action_index, attempted_action_index or search.policy_target from a parameter
calls it on that parameter first.

tests/test_depthn_row_ack.py holds the registry of the raw-parser entry points (each calls read_rows, each has a test),
and a source scan that fails on code reading those keys from a row that did not come from read_rows (or is not
guarded, or is not on the scan's reasoned exempt list). What the scan cannot see is stated there."""
from __future__ import annotations

import json
from pathlib import Path

ACK_KEY = 'acknowledgement'
CODE = 'unacknowledged_row'


class UnacknowledgedRow(ValueError):
    """A telemetry row whose choice was never acknowledged."""
    code = CODE


def is_unacknowledged(row) -> bool:
    """Whether `row` (a parsed telemetry row) carries the acknowledgement marker, with any value."""
    return isinstance(row, dict) and ACK_KEY in row


def require_acknowledged(row):
    """`row`, unchanged, unless it carries the acknowledgement marker (any value): then UnacknowledgedRow."""
    if is_unacknowledged(row):
        raise UnacknowledgedRow(f"telemetry row never acknowledged ({ACK_KEY}={row[ACK_KEY]!r})")
    return row


class Rows(list):
    """The rows read_rows kept, in file order. `numbers`: each kept row's 1-based line number (parallel to the list);
    `skipped`: with unacknowledged='skip', the decision_index (None when absent) of each row left out as never
    acknowledged, in file order."""

    def __init__(self):
        super().__init__()
        self.numbers, self.skipped = [], []


def read_rows(source, *, unacknowledged='refuse', missing='empty', parse=None, skip_blank=True, parse_errors='raise'):
    """Every DepthN telemetry row of `source`, parsed and checked, as Rows.

    source: a path (str or Path), the file's bytes, or an iterable of lines (bytes or str).
    unacknowledged: 'refuse' raises UnacknowledgedRow at the first row never acknowledged (the reader refuses the game or
        input); 'skip' leaves such rows out and records their decision_index in Rows.skipped (the reader excludes and
        counts them).
    missing (a path that does not exist): 'empty' returns no rows; 'raise' raises FileNotFoundError.
    parse: one line (bytes or str) -> one row; json.loads by default (a reader with its own strictness passes its parser).
    skip_blank: blank lines are skipped (else parsed, so a strict parser refuses them).
    parse_errors: 'raise', or 'skip' to leave out a line `parse` refuses with ValueError (the scorer's tolerance)."""
    if unacknowledged not in ('refuse', 'skip') or missing not in ('empty', 'raise') or parse_errors not in ('raise', 'skip'):
        raise ValueError('read_rows: unknown mode')
    parse = json.loads if parse is None else parse
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            if missing == 'raise':
                raise FileNotFoundError(str(path))
            return Rows()
        lines = path.read_bytes().splitlines()
    elif isinstance(source, (bytes, bytearray)):
        lines = bytes(source).splitlines()
    else:
        lines = list(source)
    rows = Rows()
    for number, line in enumerate(lines, 1):
        if skip_blank and not line.strip():
            continue
        try:
            row = parse(line)
        except ValueError:
            if parse_errors == 'skip':
                continue
            raise
        if is_unacknowledged(row):
            if unacknowledged == 'refuse':
                require_acknowledged(row)
            rows.skipped.append(row.get('decision_index'))
            continue
        rows.append(row)
        rows.numbers.append(number)
    return rows
