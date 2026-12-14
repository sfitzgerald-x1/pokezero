"""Opponent facts of a rule set: what an external opponent needs to play in a named world.

A second, separate registry keyed by rule-set name (``rulesets.RULESETS``). It is for evaluation code only: training,
the engine and the ladder never import it (a test scans the tree), and ``rulesets`` never reads it. A rule set may have
no opponent record.

``OPPONENT_WORLDS[ruleset][opponent]`` is an immutable record. For Foul Play it binds the set-prediction file the
opponent reads, by sha256 and size. A name is never reinterpreted: a changed opponent fact is a new rule-set name.
"""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple

SCHEMA = 'pokezero.ruleset_opponent.v1'
OPPONENTS = ('foulplay',)


class RuleSetOpponentError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> RuleSetOpponentError:
    return RuleSetOpponentError(message)


class OpponentWorld(NamedTuple):
    """One opponent's facts in one rule set."""
    opponent: str
    ruleset: str
    set_prediction_file_sha256: str
    set_prediction_file_bytes: int

    def identity(self) -> dict[str, Any]:
        """The canonical value of the record: every field and the schema. The record is checked first."""
        _require_intact(self)
        return dict(zip(OpponentWorld._fields, tuple.__iter__(self)), schema=SCHEMA)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(OpponentWorld.identity(self), sort_keys=True, separators=(',', ':'),
                                         ensure_ascii=True, allow_nan=False).encode()).hexdigest()

    def __eq__(self, other: Any) -> bool:
        _require_intact(self)
        if type(other) is not OpponentWorld:
            if any(base is tuple for base in type(other).__mro__):
                raise _refuse('rule-set opponent: a record is compared only with a record')
            return False
        _require_intact(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not OpponentWorld.__eq__(self, other)

    def __hash__(self) -> int:
        _require_intact(self)
        return tuple.__hash__(self)


OPPONENT_WORLDS: Mapping[str, Mapping[str, OpponentWorld]] = MappingProxyType({
    'gen3rb-2026-12': MappingProxyType({
        'foulplay': OpponentWorld(
            opponent='foulplay', ruleset='gen3rb-2026-12',
            set_prediction_file_sha256='29d2047e869b05d083cee48716fe8bb5ac14a925c8f7cfc6aa3d7143562a4302',
            set_prediction_file_bytes=87194),
    }),
})


def _intact(record: Any) -> bool:
    """The validator checklist: exact class, exact length before any field is read, exact field types, then values."""
    if type(record) is not OpponentWorld or tuple.__len__(record) != len(OpponentWorld._fields):
        return False
    opponent, ruleset, sha, size = (tuple.__getitem__(record, i) for i in range(4))
    return (type(opponent) is str and any(opponent == known for known in OPPONENTS)
            and type(ruleset) is str and 0 < len(ruleset) <= 64
            and type(sha) is str and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
            and type(size) is int and size > 0)


def _require_intact(record: Any) -> None:
    if not _intact(record):
        raise _refuse('rule-set opponent: the record is not an intact opponent record')


def _registry() -> Mapping[str, Mapping[str, OpponentWorld]]:
    """The registry, checked as a whole: read-only mappings; every key a registered rule-set name; every inner key an
    opponent naming its own record, whose rule set is its outer key."""
    from . import rulesets
    registered = rulesets._registry()
    if type(OPPONENT_WORLDS) is not MappingProxyType:
        raise _refuse('rule-set opponent: the registry is not a read-only mapping')
    for name, worlds in OPPONENT_WORLDS.items():
        if type(name) is not str or name not in registered or type(worlds) is not MappingProxyType or not worlds:
            raise _refuse(f'rule-set opponent: the entry {name!r} is not a non-empty read-only mapping of a registered '
                          f'rule set')
        for opponent, record in worlds.items():
            if (type(opponent) is not str or not _intact(record) or tuple.__getitem__(record, 0) != opponent
                    or tuple.__getitem__(record, 1) != name):
                raise _refuse(f"rule-set opponent: the entry {name!r}/{opponent!r} is not an intact record of its keys")
    return OPPONENT_WORLDS


def opponent_world(ruleset: Any, opponent: Any) -> OpponentWorld:
    """The facts of ``opponent`` in rule set ``ruleset`` (by name: the rule set must be usable, ``rulesets.get``)."""
    from . import rulesets
    try:
        rulesets.get(ruleset)
    except rulesets.RuleSetError as error:
        raise _refuse(f'rule-set opponent: {error}') from None
    worlds = _registry().get(ruleset)
    if type(opponent) is not str or worlds is None or opponent not in worlds:
        raise _refuse(f"rule-set opponent: rule set '{ruleset}' has no record for opponent {opponent!r}")
    return worlds[opponent]
