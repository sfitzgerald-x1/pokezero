"""Directed witness for the Gen 3 sleep skippedTime refund (shared by the reader tests and the simulator check).

The sequence a real 24c80eef wire showed both public readers getting wrong: a Pokemon uses Rest, makes one plain
sleeping attempt, then a Sleep Talk attempt, then switches out. WITNESS_LINES is its public protocol;
SIMULATOR_STATE is the simulator's own statusState for the sleeper at two boundaries, per revision. The simulator
check (test_sleep_refund_witness_simulator) plays the same choices on both checkouts and requires both the
public lines (normalised by `normalised`) and these states. The reader tests derive their expected values from
SIMULATOR_STATE only: a Rest sleeper's net attempt count is startTime - time and its stored run is skippedTime.
"""

APRIL = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
DECEMBER = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"

SLEEPER = "Snorlax"
OPENING = ["|switch|p1a: Snorlax|Snorlax, L80|100/100", "|switch|p2a: Absol|Absol, L80|100/100", "|turn|1"]
# Absol is faster (base Speed 75 against 30), so it moves first each turn; the switch goes before it.
BEFORE_SWITCH = OPENING + [
    "|move|p2a: Absol|Splash|p2a: Absol",
    "|move|p1a: Snorlax|Rest|p1a: Snorlax",
    "|-status|p1a: Snorlax|slp|[from] move: Rest",
    "|-heal|p1a: Snorlax|100/100 slp|[silent]",
    "|upkeep",
    "|turn|2",
    "|move|p2a: Absol|Splash|p2a: Absol",
    "|cant|p1a: Snorlax|slp",
    "|upkeep",
    "|turn|3",
    "|move|p2a: Absol|Splash|p2a: Absol",
    "|cant|p1a: Snorlax|slp",
    "|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax",
    "|move|p1a: Snorlax|Tackle|p2a: Absol|[from]move: Sleep Talk",
    "|-damage|p2a: Absol|90/100",
    "|upkeep",
    "|turn|4",
]
WITNESS_LINES = BEFORE_SWITCH + [
    "|switch|p1a: Gardevoir|Gardevoir, L80|100/100",
    "|move|p2a: Absol|Splash|p2a: Absol",
    "|upkeep",
    "|turn|5",
]

# statusState of the sleeper: after turn 3 (still active) and after the switch-out (benched).
SIMULATOR_STATE = {
    APRIL: {"active": {"time": 1, "skippedTime": 1, "startTime": 3}, "bench": {"time": 1, "skippedTime": 1, "startTime": 3}},
    DECEMBER: {"active": {"time": 1, "skippedTime": 1, "startTime": 3}, "bench": {"time": 2, "skippedTime": 0, "startTime": 3}},
}


def expected_counters(revision: str, boundary: str) -> tuple[int, int]:
    """(net attempts, stored run) a public reader must hold: startTime - time and skippedTime."""
    state = SIMULATOR_STATE[revision][boundary]
    return state["startTime"] - state["time"], state["skippedTime"]


_KEPT = ("switch", "drag", "-status", "cant", "move", "upkeep", "turn", "-curestatus", "faint")


def normalised(lines):
    """The sleep-relevant public skeleton: kind, actor, and for moves only whether the line is a called child."""
    out = []
    for line in lines:
        parts = line.split("|")
        kind = parts[1] if len(parts) > 1 else ""
        if kind not in _KEPT:
            continue
        if kind in ("upkeep",):
            out.append((kind,))
        elif kind == "turn":
            out.append((kind, parts[2]))
        elif kind in ("switch", "drag"):
            out.append((kind, parts[2], parts[3].split(",")[0]))
        elif kind == "move":
            out.append((kind, parts[2], "[from]" in line, parts[3] if "[from]" not in line else ""))
        elif kind in ("-status", "cant", "-curestatus"):
            out.append((kind, parts[2], parts[3]))
        else:
            out.append((kind, parts[2]))
    return out
