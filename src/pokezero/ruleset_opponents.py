"""Opponent facts of a rule set: what an external opponent needs to play in a named world.

A separate registry, for evaluation code only: training, the engine and the ladder never import it (a test scans the
tree), ``rulesets`` never reads it, and nothing here is part of a rule set's identity. A rule set may have no opponent
record.

Each record is keyed by (rule-set name, opponent, revision). For Foul Play it binds the set-prediction file the
opponent reads, by sha256 and size. A key is never reinterpreted: corrected opponent facts are a NEW revision under the
same rule set (the rule set's own pair and name are unchanged), and a consumer names the revision it uses; there is no
"latest" default. As in ``rulesets``, lookups select only from the literal records (``_RECORDS``), checked on every call
against the digests stored beside them (a consistency check, not an independent anchor), and return a fresh record whose
named fields resolve to exactly its slots; ``OPPONENT_WORLDS`` is a read-only view that no lookup reads. Integers are
bounded (``MAX_REVISION``, ``MAX_FILE_BYTES``) before they are compared, formatted or serialised. A freeze hashes the
record's slots itself, as for rule sets.
"""
from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple

SCHEMA = 'pokezero.ruleset_opponent.v2'
OPPONENTS = ('foulplay',)


class RuleSetOpponentError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> RuleSetOpponentError:
    return RuleSetOpponentError(message)


class OpponentWorld(NamedTuple):
    """One revision of one opponent's facts in one rule set."""
    opponent: str
    ruleset: str
    revision: int
    set_prediction_file_sha256: str
    set_prediction_file_bytes: int

    # Every method calls a module-level function (never another method through ``self`` or the class).
    def identity(self) -> dict[str, Any]:
        """The canonical value of the record: every field, read from its slots, and the schema. Checked first."""
        return _identity(self)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical(_identity(self))).hexdigest()

    def __eq__(self, other: Any) -> bool:
        return _equal(self, other)

    def __ne__(self, other: Any) -> bool:
        return not _equal(self, other)

    def __hash__(self) -> int:
        return tuple.__hash__(_require_intact(self))


_FIELDS = tuple(OpponentWorld._fields)
_CLASS_LAYOUT = tuple(vars(OpponentWorld).items())
_PROPERTY_ACCESSORS = tuple((key, value.fget, value.fset, value.fdel) for key, value in _CLASS_LAYOUT
                            if type(value) is property)
# Bounds checked before any comparison, formatting or serialisation of an int.
MAX_REVISION = 10 ** 6
MAX_FILE_BYTES = 2 ** 40
_CLASS_MRO = (OpponentWorld, tuple, object)

# THE RECORDS, in field order, and each one's pinned sha256 of its canonical JSON (same order).
_RECORDS = (
    ('foulplay', 'gen3rb-2026-12', 1, '29d2047e869b05d083cee48716fe8bb5ac14a925c8f7cfc6aa3d7143562a4302', 87194),
)
_PINNED_SHA256 = (
    (('gen3rb-2026-12', 'foulplay', 1), '228f2955551af1b672825e02e91f439e8ea9dc5073f73cd0b9ac19620fbf5e54'),
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def _class_intact() -> bool:
    from .rulesets import _layout_intact
    return _layout_intact(OpponentWorld, _CLASS_LAYOUT, _CLASS_MRO, _PROPERTY_ACCESSORS)


def _values_ok(values: Any) -> bool:
    """A record's slots: exact length and types; a known opponent; a rule-set name by the rule-set grammar; a revision
    that is an int from 1 to MAX_REVISION (not a bool); a full sha256; a size from 1 to MAX_FILE_BYTES."""
    from .rulesets import _hex, _name
    if type(values) is not tuple or len(values) != len(_FIELDS):
        return False
    opponent, ruleset, revision, sha, size = values
    return (type(opponent) is str and any(opponent == known for known in OPPONENTS) and _name(ruleset)
            and type(revision) is int and 1 <= revision <= MAX_REVISION and _hex(sha, 64)
            and type(size) is int and 1 <= size <= MAX_FILE_BYTES)


def _slots(record: Any) -> tuple:
    return tuple(tuple.__getitem__(record, index) for index in range(len(_FIELDS)))


def _require_intact(record: Any) -> tuple:
    if (not _class_intact() or type(record) is not OpponentWorld or tuple.__len__(record) != len(_FIELDS)
            or not _values_ok(_slots(record))):
        raise _refuse('rule-set opponent: the record is not an intact opponent record')
    from .rulesets import _fields_resolve_to_slots
    slots = _slots(record)
    if not _fields_resolve_to_slots(record, _FIELDS, slots):
        raise _refuse('rule-set opponent: a named field of the record does not resolve to its value')
    return slots


def _record(values: tuple) -> OpponentWorld:
    """A fresh record built from checked slots, checked as a consumer reads it."""
    record = tuple.__new__(OpponentWorld, values)
    _require_intact(record)
    return record


def _identity(record: Any) -> dict[str, Any]:
    return dict(zip(_FIELDS, _require_intact(record)), schema=SCHEMA)


def _equal(record: Any, other: Any) -> bool:
    mine = _require_intact(record)
    if type(other) is not OpponentWorld:
        if any(base is tuple for base in type(other).__mro__):
            raise _refuse('rule-set opponent: a record is compared only with a record')
        return False
    return mine == _require_intact(other)


def _key(values: tuple) -> tuple:
    return (values[1], values[0], values[2])


def _snapshot() -> tuple:
    """The literal records, checked on every call: the class intact; each record well formed, hashing to its pinned
    digest under its own key, in the pinned order; each rule set registered (``rulesets``'s own checked records); one
    record per key."""
    from . import rulesets
    try:
        names = {values[0] for values in rulesets._snapshot()}
    except rulesets.RuleSetError as error:
        raise _refuse(f'rule-set opponent: {error}') from None
    records, pinned = _RECORDS, _PINNED_SHA256
    if not _class_intact() or type(records) is not tuple or type(pinned) is not tuple or len(records) != len(pinned):
        raise _refuse('rule-set opponent: the registry is not intact')
    keys = []
    for values, pin in zip(records, pinned):
        if not _values_ok(values) or type(pin) is not tuple or len(pin) != 2 or type(pin[0]) is not tuple:
            raise _refuse('rule-set opponent: a registered record is not intact')
        key = _key(values)
        if (len(pin[0]) != 3 or any(type(a) is not type(b) or a != b for a, b in zip(pin[0], key)) or not rulesets._hex(pin[1], 64)
                or hashlib.sha256(_canonical(dict(zip(_FIELDS, values), schema=SCHEMA))).hexdigest() != pin[1]):
            raise _refuse(f'rule-set opponent: the record {key!r} is not its pinned record')
        if key[0] not in names:
            raise _refuse(f'rule-set opponent: the record {key!r} names no registered rule set')
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise _refuse('rule-set opponent: the registry holds two records under one key')
    return records


# A read-only view of the records by (rule set, opponent, revision), for reading and documentation. No lookup reads it.
OPPONENT_WORLDS: Mapping[tuple, OpponentWorld] = MappingProxyType(
    {_key(values): _record(values) for values in _snapshot()})


def opponent_world(ruleset: Any, opponent: Any, revision: Any) -> OpponentWorld:
    """Revision ``revision`` of ``opponent``'s facts in rule set ``ruleset``. Each argument is exactly a str (or, for the
    revision, an int), checked before anything else reads it; the rule set must be usable (``rulesets.get``)."""
    from . import rulesets
    if (type(ruleset) is not str or type(opponent) is not str or type(revision) is not int
            or not 1 <= revision <= MAX_REVISION):
        raise _refuse(f'rule-set opponent: the rule set and the opponent are exactly a str, the revision exactly an int '
                      f'from 1 to {MAX_REVISION}')
    try:
        rulesets.get(ruleset)
    except rulesets.RuleSetError as error:
        raise _refuse(f'rule-set opponent: {error}') from None
    for values in _snapshot():
        if _key(values) == (ruleset, opponent, revision):
            return _record(values)
    raise _refuse(f"rule-set opponent: rule set '{ruleset}' has no record for opponent {opponent!r} revision {revision}")
