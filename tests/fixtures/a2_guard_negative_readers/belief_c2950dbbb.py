"""The names pokezero/own_moves.py imported from pokezero/belief.py at c2950dbbb, copied VERBATIM from that commit's
belief.py (git blob 1fd7075ec292d267068631dd4dc37086cf59057a), so the historical negative reader runs with the dependencies it had.

Line ranges copied (1-based, inclusive): 19-20, 23-35, 43-46, 47-47, 50-59, 62-74, 2405-2407, 2702-2717, 2780-2790, 2945-2946.
Nothing here is edited; only the imports these definitions need are added above them.
"""
from __future__ import annotations

import re
from typing import Any, NamedTuple, Optional



class SimulatorRevisionError(ValueError):
    """The ledger was given an unregistered simulator revision, or needs one it was not given."""


class _SimulatorRules(NamedTuple):
    """The revision-dependent Gen 3 rules the public ledger replays, for one simulator revision."""

    revision: str
    # Pressure's extra PP for a foe-targeted move CALLED by Sleep Talk is charged to Sleep Talk.
    # f76228a1: data/mods/gen3/scripts.ts excludes Sleep Talk from that charge (no extra PP).
    # 24c80eef: callerMoveForPressure (upstream #12220) charges it to the caller (+1 PP).
    sleep_talk_pressure_charges_caller: bool
    # A Pokemon whose item Knock Off removed loses any item it holds again each time it switches in.
    # f76228a1: a knocked-off Pokemon can never receive an item (Trick, Thief and Covet fail), so the
    # state does not arise. 24c80eef (upstream #12374): it can, and sim/battle-actions.ts switchIn
    # clears the item (pokemon.itemKnockedOff, gens 3-4).
    knocked_off_item_lost_on_switch_in: bool


_SIMULATOR_RULES: tuple[_SimulatorRules, ...] = (
    _SimulatorRules("f76228a1354b5d0f307ca2d16101294ad3a2308b", False, False),
    _SimulatorRules("24c80eefdadc02bbcac1d3a3e69c9f89dad244f7", True, True),
)


REGISTERED_SIMULATOR_REVISIONS: tuple[str, ...] = tuple(rules.revision for rules in _SIMULATOR_RULES)


def _registered_simulator_revision(revision: Any) -> Optional[str]:
    """``None`` (no revision given) or an exact registered revision string; anything else refuses."""

    if revision is None:
        return None
    if type(revision) is not str or revision not in REGISTERED_SIMULATOR_REVISIONS:
        raise SimulatorRevisionError(
            f"unregistered simulator revision {revision!r}; registered: {REGISTERED_SIMULATOR_REVISIONS}"
        )
    return revision


def _simulator_rules(revision: Any, *, needed_for: str) -> _SimulatorRules:
    """The registered rules of ``revision``; refuses a missing or unregistered revision."""

    if revision is None:
        raise SimulatorRevisionError(
            f"{needed_for} differs between the registered simulator revisions; construct the belief "
            "engine with the simulator_revision of the world it replays"
        )
    checked = _registered_simulator_revision(revision)
    for rules in _SIMULATOR_RULES:
        if rules.revision == checked:
            return rules
    raise SimulatorRevisionError(f"unregistered simulator revision {revision!r}")


_CALLER_MOVES = frozenset(
    {"metronome", "mirrormove", "sleeptalk", "assist", "naturepower", "copycat"}
)


def _called_move_source(raw_line: Optional[str]) -> Optional[str]:
    """Normalized caller move if a ``|move|`` line was invoked by another move, else None.

    Handles both protocol forms — ``[from]move: Sleep Talk`` and the bare ``[from] Sleep Talk`` —
    and deliberately does NOT match ``[from]lockedmove`` (Thrash/Outrage continuations ARE the
    mon's own move) or other non-caller effects."""
    if not raw_line:
        return None
    marker = raw_line.find("[from]")
    if marker == -1:
        return None
    tag = raw_line[marker + len("[from]"):].split("|")[0].strip()
    lowered = tag.lower()
    if lowered.startswith("move:"):
        tag = tag[len("move:"):].strip()
    return _normalize_identifier(tag)


_NEVER_PRESSURED_POOL_MOVES = frozenset({
    # target: "self"
    "agility", "batonpass", "bellydrum", "bulkup", "calmmind", "destinybond", "dragondance",
    "endure", "milkdrink", "moonlight", "morningsun", "protect", "recover", "refresh", "rest",
    "slackoff", "sleeptalk", "softboiled", "substitute", "swordsdance", "synthesis", "tailglow",
    "wish",
    # target: "allyTeam"
    "aromatherapy", "healbell",
    # retargeted to self for every pool carrier (see above)
    "curse",
})


def _normalize_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())
