"""A declared mechanics revision: the Showdown commit a run's engine mechanics follow, when it is not the champion's.

The champion contract (``live_protocol_actor.ActorContract.champion``) is the April model and keeps its own
``showdown_revision``. A run whose engine follows another revision declares it here; absent means the champion's, and
every undeclared document, checkpoint, archive and contract is byte-identical to before this module existed.

The same rules as ``pokezero.set_source``:
- names in, records out: a caller hands in a revision string, and it is accepted only if it is exactly a ``str`` in
  the registry below;
- the champion's own revision is never declared (absent means it), so one revision never has two spellings;
- a declaration is written only when declared, and every consumer compares the producer's declaration with its own,
  refusing a difference by naming both sides.

The registry holds the declarable non-champion mechanics revisions (the December GPU engine's
``ENGINE_MECHANICS_REVISION``).
"""

from __future__ import annotations

from typing import Any, Mapping
from types import MappingProxyType

KEY = 'mechanics_revision'
# Declarable revisions, each exactly 40 lowercase hex characters. Not the champion's (absent means it).
DECLARABLE: tuple[str, ...] = ('24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',)


class MechanicsRevisionError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> MechanicsRevisionError:
    return MechanicsRevisionError(message)


def _hex40(value: Any) -> bool:
    return type(value) is str and len(value) == 40 and all(c in '0123456789abcdef' for c in value)


# The champion's Showdown revision, as a literal: ActorContract's own validation reads this module, so building the
# champion contract here would recurse. tests/test_declared_binding.py pins it equal to ActorContract.champion()'s.
_CHAMPION_REVISION = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'


def champion_revision() -> str:
    return _CHAMPION_REVISION


def _registry() -> tuple[str, ...]:
    """The declarable revisions, checked as a whole on every read: exactly a tuple of distinct 40-hex strs, none the
    champion's."""
    registry = DECLARABLE
    if (type(registry) is not tuple or not all(_hex40(value) for value in registry)
            or len(set(registry)) != len(registry) or champion_revision() in registry):
        raise _refuse('mechanics revision: the registry is malformed')
    return registry


def describe(revision: str | None) -> str:
    """The text a refusal prints for a declaration: the revision, or the champion's."""
    return f"the champion's ({champion_revision()})" if revision is None else revision


def check(value: Any, *, context: str = KEY) -> str | None:
    """``value`` as declared: None (the champion's) or a registered revision, exactly a str."""
    if value is None:
        return None
    if type(value) is not str:
        raise _refuse(f'{context}: a mechanics revision is a str, not {type(value).__name__}')
    if value == champion_revision():
        raise _refuse(f"{context}: the champion's mechanics revision is never declared; an absent {KEY} means it")
    registry = _registry()
    if not any(value == registered for registered in registry):
        raise _refuse(f'{context}: no declarable mechanics revision {value!r} (declarable: {list(registry)})')
    return value


def effective(value: Any, *, context: str = KEY) -> str:
    """The Showdown revision a declaration means: the champion's for None, else the declared revision."""
    value = check(value, context=context)
    return champion_revision() if value is None else value


def write_declaration(document: dict, revision: Any) -> dict:
    """``document`` declaring ``revision`` (in place; returned for chaining): the key for a declared revision, none for
    the champion's. Writing None removes an existing declaration; an existing declaration of another revision, or a
    malformed one, is refused rather than overwritten."""
    revision = check(revision)
    if type(document) is not dict:
        raise _refuse('mechanics revision: a declaration is written into a dict')
    if KEY in document:
        recorded = read_declaration(document, context='existing declaration')
        if revision is not None and recorded != revision:
            raise _refuse(f"mechanics revision: the document already declares {recorded}; it cannot be rewritten as "
                          f"{revision}")
    if revision is None:
        document.pop(KEY, None)
    else:
        document[KEY] = revision
    return document


def read_declaration(document: Mapping, *, context: str = KEY) -> str | None:
    """The revision a document records: absent -> None. A present key must carry a registered revision."""
    if type(document) is not dict and type(document) is not MappingProxyType:
        raise _refuse(f'{context}: a declaration is read from a mapping')
    if KEY not in document:
        return None
    revision = check(document[KEY], context=context)
    if revision is None:
        raise _refuse(f"{context}: a recorded {KEY} key must carry a revision (absent = the champion's)")
    return revision


def require_supported(set_source: Any, revision: Any, *, context: str) -> None:
    """Refuse, by name, the one unsupported pairing: the default (April) set source on a declared mechanics revision.

    The supported pairings are the champion's (neither declared), a declared set source on the champion's mechanics, and
    a declared set source on a declared mechanics revision. The default set source is read from the mechanics checkout,
    so it cannot follow other mechanics; a run on other mechanics declares the set source that goes with them."""
    if set_source is None and check(revision, context=context) is not None:
        raise _refuse(f"{context}: the default set source on mechanics revision {revision} is unsupported: the default "
                      f"set source is read from the mechanics checkout. Declare the set source that goes with these "
                      f"mechanics (for example sets-24c80eef with 24c80eef)")


def require_launch(set_source: Any, revision: Any, *, context: str) -> None:
    """A TRAINING LAUNCH that declares a set source must also declare its mechanics revision. December sets on the
    champion's (April) mechanics stay constructible for tests of the set-source mechanism, but no run trains on that
    pairing: main's engine follows the engine's own revision, so a launch declaring only the set source is refused by
    name here, at the fused trainer's admission."""
    if set_source is not None and check(revision, context=context) is None:
        raise _refuse(f"{context}: set source '{set_source}' is declared without a mechanics revision; a training launch "
                      f"declares both (December sets on the champion's mechanics are for tests of the mechanism only)")


def require_equal(recorded: Any, expected: Any, *, context: str) -> None:
    """Refuse a consumer whose mechanics revision differs from the producer's, naming both (absent on both sides is
    equal)."""
    if check(recorded, context=context) != check(expected, context=context):
        raise _refuse(f'{context}: built on mechanics revision {describe(recorded)}, but this consumer is built on '
                      f'{describe(expected)}')
