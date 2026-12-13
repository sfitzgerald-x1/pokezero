"""The one check every reader of DepthN live telemetry rows makes, immediately after parsing a row and before reading any
of its fields: a row carrying the key `acknowledgement` was never acknowledged, so its played_action_index may not be the
action played and nothing in it may be read as live play.

depthn_live_actor (with maybe-trapped switches on) emits such a row as `acknowledgement: 'abandoned'` (the transport did
not send the choice, or a sent maybe-trapped switch was refused and its re-decision could not start before the deadline)
or `'closed'` (the game ended before the acknowledgement). The check is on the KEY, whatever its value (a future or
malformed value, None, '', False or 0 included): fail closed.

tests/test_depthn_row_ack.py scans the repository for every site that parses these rows or reads played_action_index,
the trapped-switch correction or the telemetry files, and fails if one does not go through this module (or is not on its
reasoned exempt list)."""
from __future__ import annotations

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
