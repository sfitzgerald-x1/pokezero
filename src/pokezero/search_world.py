"""Refuse the native search crate on a declared world.

The search crate (``pokezero_search``, rust/pokezero-search) carries its own copy of the battle rules and of the set
tables: those of the champion's world, the champion's simulator revision and the default (``pinned``) set source. It is
not enrolled with the replay-rule registry (pokezero.replay_rules) and the structural guard cannot read it. Until the
crate is brought to another world, every entry point that would run it refuses a world that declares anything else:

* a declared set source: ``set_source.check`` names a pin (absent means ``pinned``), or a loaded set source is one
  of the declarable pins (search_tables.SEARCH_TABLE_PINS other than ``pinned``);
* a simulator revision other than the champion's (``replay_rules.CHAMPION_REVISION``).

The key is the declaration, not one later revision by name: any later rule set refuses too. A world that declares
nothing, or declares exactly the champion's, takes the search path it always took.

A caller refuses BEFORE importing ``pokezero_search``: tests/test_search_world_refusal.py lists every import site in
src, gpu_engine and scripts and fails on one that is not behind ``require_undeclared`` or a named exemption.
"""
from __future__ import annotations

import os
from typing import Any

from . import replay_rules as rr

CODE = 'SEARCH_CRATE_DECLARED_WORLD'


class DeclaredWorldSearchRefused(RuntimeError):
    """The search crate was asked to run on a world it was not built for."""

    def __init__(self, where: str, reason: str):
        super().__init__(f'{CODE}: {where}: {reason}')
        self.code, self.where, self.reason = CODE, where, reason


def _source_hash(set_source: Any) -> Any:
    metadata = getattr(set_source, 'metadata', None)
    return getattr(metadata, 'source_hash', getattr(set_source, 'source_hash', None))


def set_source_declaration(*, set_source: Any = None, set_source_name: Any = None) -> str | None:
    """The set source the world declares that the crate was not built for, or None."""
    if set_source_name is not None:
        from .set_source import check
        declared = check(set_source_name)
        if declared is not None:
            return f'declared set source {declared!r}'
    if set_source is not None:
        source_hash = _source_hash(set_source)
        declared = _declarable_source_hashes().get(source_hash)
        if declared is not None:
            return f'set source {declared!r} (a declarable pin, not the pinned source)'
    return None


def _declarable_source_hashes() -> dict:
    """source hash -> pin name, for every registered pin a run can declare (all but the default ``pinned``)."""
    from .search_tables import DEFAULT_SEARCH_TABLES, SEARCH_TABLE_PINS
    return {pin.source_hash: name for name, pin in SEARCH_TABLE_PINS.items() if name != DEFAULT_SEARCH_TABLES}


def _root_revision(showdown_root: Any) -> str | None:
    """The simulator commit checked out at ``showdown_root``, or None when absent or unreadable."""
    if showdown_root is None:
        return None
    text = os.fspath(showdown_root)
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    text = text.strip()
    if not text:
        return None
    from .local_showdown import checkout_simulator_revision
    return checkout_simulator_revision(text)


def require_undeclared_source(where: str, *, set_source: Any = None, set_source_name: Any = None) -> None:
    """Refuse a declared set source by name (DeclaredWorldSearchRefused), at construction.

    For an object built before its world exists (a policy, a posterior): it guards only the source it is given. The
    world's simulator revision is not known yet, so it is not taken here; every decision that object makes passes its
    world's revision to require_undeclared, where the argument is required."""
    reason = set_source_declaration(set_source=set_source, set_source_name=set_source_name)
    if reason is not None:
        raise DeclaredWorldSearchRefused(where, reason)


def require_undeclared(where: str, *, simulator_revision: Any, showdown_root: Any = None,
                       set_source: Any = None, set_source_name: Any = None) -> None:
    """Refuse (DeclaredWorldSearchRefused) before the crate is imported, if the world declares anything else.

    ``simulator_revision`` is required: the caller names its world's revision (its context's, its checkout's, or the
    one it resolved), never a default. None is an explicit "no revision known", which only a caller that also passes
    ``showdown_root`` or a world that has no simulator may state."""
    require_undeclared_source(where, set_source=set_source, set_source_name=set_source_name)
    if showdown_root is not None:
        root_revision = _root_revision(showdown_root)
        if root_revision is not None and root_revision != rr.CHAMPION_REVISION:
            raise DeclaredWorldSearchRefused(where, "the world's simulator revision is not the crate's")
    if simulator_revision is not None and simulator_revision != rr.CHAMPION_REVISION:
        raise DeclaredWorldSearchRefused(where, "the world's simulator revision is not the crate's")


def context_revision(context: Any) -> Any:
    """The simulator revision a policy context's world declares (its belief engine's), or None."""
    materialization = getattr(context, 'public_materialization_state', None)
    revision = getattr(getattr(materialization, 'belief_engine', None), 'simulator_revision', None)
    return revision if type(revision) is str else None   # a revision is an exact string; anything else declares none


def require_undeclared_environment(where: str, *, showdown_root: Any = None, set_source: Any = None,
                                   set_source_name: Any = None) -> None:
    """Refuse the crate on a declared world for a CLI or script tool.

    The tool's world is a checkout: the ``showdown_root`` it resolved, or, only when it passes none, the checkout
    ``POKEZERO_SHOWDOWN_ROOT`` names. Its revision is always read from that checkout, never defaulted; a tool that
    already holds a revision calls require_undeclared with it. ``POKEZERO_SET_SOURCE`` is consulted only when neither
    ``set_source`` nor ``set_source_name`` is given.
    """
    resolved_root = showdown_root
    if resolved_root is None:
        resolved_root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    source_name = set_source_name
    if source_name is None and set_source is None:
        source_name = os.environ.get('POKEZERO_SET_SOURCE')
    require_undeclared(where, simulator_revision=_root_revision(resolved_root), showdown_root=resolved_root,
                       set_source=set_source, set_source_name=source_name)


ORACLE_CODE = 'REFUSE_NATIVE_ORACLE_REVISION'


class NativeOracleRevisionRefused(ValueError):
    """The crate's native correspondence oracle was asked to check a battle at a revision it does not implement."""

    def __init__(self, where: str):
        super().__init__(f"{ORACLE_CODE}: {where}: the engine's revision is not the native oracle's")
        self.code, self.where = ORACLE_CODE, where


def require_native_oracle_revision(where: str, rules: Any = None) -> None:
    """Refuse the native correspondence oracle (pokezero_search's conditioned step and resume, and the poke_engine
    successor built for it) unless the engine's battle is at the crate's own revision, the champion's.

    An oracle at another revision is not truth: a state checked against other rules either mismatches or agrees where
    both are wrong. ``rules``: the engine's record, replay_rules.engine_rules() unless given.
    """
    record = rr.engine_rules() if rules is None else rules
    if record.revision != rr.CHAMPION_REVISION:
        raise NativeOracleRevisionRefused(where)
