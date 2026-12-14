"""Rule sets: one name for the rules and the world a run plays in.

A rule set names the pair a run ALREADY declares, (``set_source``, ``mechanics_revision``), together with the facts of
that world that sit nowhere else: the battle format, the compiled simulator tree, and the repository path of the team
generator. It adds no declaration key: a run is attached to a rule set by its existing pair, read back with
``of(set_source, mechanics_revision)``. Every model-side identity (vocabularies, labels, law, calculator) stays where it
is (``set_source.LINEAGES``, the run's plan) and is reached through ``declared_binding.effective_binding`` and
``ActorContract.for_set_source``; this module only maps a name to a pair and back.

- ``of(None, None)`` is the April (champion) rule set: an undeclared run plays in it.
- A name is never reinterpreted: a corrected or upgraded record is a NEW name. ``RULESETS`` is a read-only mapping and
  the module has no way to add or replace an entry at run time.
- A record whose mechanics revision is not yet declarable (``mechanics_revision.DECLARABLE``) stays in the registry, and
  ``get`` and ``of`` refuse it by name until the revision is registered; no change here is needed then.
- Nothing on an existing undeclared route reads this module (a test scans the tree for importers). Opponent facts
  (``ruleset_opponents``) are a separate registry that this module never reads.

Records are immutable named tuples of primitives, checked like ``set_source.SetSourceLineage`` on every read.
"""
from __future__ import annotations

import hashlib
import json
import re
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple

SCHEMA = 'pokezero.ruleset.v1'
FORMAT = 'gen3randombattle'


class RuleSetError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> RuleSetError:
    return RuleSetError(message)


class RuleSet(NamedTuple):
    """The rules and the world of one named rule set: no opponent, model or run facts."""
    name: str
    format: str
    set_source: str | None             # a registered set-source pin, or None (the default source)
    mechanics_revision: str | None     # a declarable 40-hex Showdown revision, or None (the champion's)
    simulator_compiled_tree_sha256: str
    team_builder: str                  # the repository path of the team generator

    def identity(self) -> dict[str, Any]:
        """The canonical value of the record: every field and the schema. The record is checked first."""
        _require_intact(self)
        return dict(zip(RuleSet._fields, tuple.__iter__(self)), schema=SCHEMA)

    # No method reaches another through ``self``: each calls the defining class's implementation by name.
    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical(RuleSet.identity(self))).hexdigest()

    def __eq__(self, other: Any) -> bool:
        _require_intact(self)
        if type(other) is not RuleSet:
            if any(base is tuple for base in type(other).__mro__):
                raise _refuse('rule set: a rule-set record is compared only with a rule-set record')
            return False
        _require_intact(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not RuleSet.__eq__(self, other)

    def __hash__(self) -> int:
        _require_intact(self)
        return tuple.__hash__(self)


_TEAM_BUILDER = 'gpu_engine/regenerate_packed.cjs'

RULESETS: Mapping[str, RuleSet] = MappingProxyType({
    # The champion's world: the default set source on the champion's mechanics (neither declared).
    'gen3rb-2026-04': RuleSet(
        name='gen3rb-2026-04', format=FORMAT, set_source=None, mechanics_revision=None,
        simulator_compiled_tree_sha256='d22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01',
        team_builder=_TEAM_BUILDER),
    # The December sets on the December mechanics. Refused by get/of until the revision is declarable.
    'gen3rb-2026-12': RuleSet(
        name='gen3rb-2026-12', format=FORMAT, set_source='sets-24c80eef',
        mechanics_revision='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
        simulator_compiled_tree_sha256='291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059',
        team_builder=_TEAM_BUILDER),
})


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


_NAME = re.compile(r'[a-z0-9][a-z0-9.-]{0,63}')
_PATH_PART = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')


def _hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(c in '0123456789abcdef' for c in value)


def _name(value: Any) -> bool:
    return type(value) is str and _NAME.fullmatch(value) is not None


def _repository_path(value: Any) -> bool:
    """A relative POSIX path inside the repository: no empty, '.' or '..' part, no leading slash."""
    return (type(value) is str and 0 < len(value) <= 256 and value.isascii()
            and all(_PATH_PART.fullmatch(part) and part.strip('.') for part in value.split('/')))


def _intact(record: Any) -> bool:
    """The validator checklist, in order: the exact class, the exact length before any field is read, the exact type
    of every field (None only where a field may be undeclared), then every value."""
    if type(record) is not RuleSet or tuple.__len__(record) != len(RuleSet._fields):
        return False
    name, format_, set_source, revision, tree, builder = (tuple.__getitem__(record, i) for i in range(6))
    return (_name(name) and type(format_) is str and format_ == FORMAT
            and (set_source is None or _name(set_source))
            and (revision is None or _hex(revision, 40))
            and _hex(tree, 64) and _repository_path(builder))


def _require_intact(record: Any) -> None:
    if not _intact(record):
        raise _refuse('rule set: the record is not an intact rule-set record')


def _registry() -> Mapping[str, RuleSet]:
    """The registry, checked as a whole on every read: a read-only mapping of names to intact records naming
    themselves; the default set source only on the champion's mechanics; each set source registered; one record per pair,
    and exactly one undeclared (April) record."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source
    registry = RULESETS
    if type(registry) is not MappingProxyType:
        raise _refuse('rule set: the registry is not a read-only mapping')
    pairs = []
    for name, record in registry.items():
        if type(name) is not str or not _intact(record) or tuple.__getitem__(record, 0) != name:
            raise _refuse(f'rule set: the registered entry {name!r} is not an intact record of its name')
        set_source, revision = tuple.__getitem__(record, 2), tuple.__getitem__(record, 3)
        if set_source is None and revision is not None:
            raise _refuse(f"rule set '{name}': the default set source is registered on a declared mechanics revision")
        if revision == declared_mechanics.champion_revision():
            raise _refuse(f"rule set '{name}': the champion's mechanics revision is never declared (None means it)")
        try:
            declared_source.check(set_source, context=f"rule set '{name}'")
        except declared_source.SetSourceError as error:
            raise _refuse(str(error)) from None
        pairs.append((set_source, revision))
    if len(set(pairs)) != len(pairs) or pairs.count((None, None)) != 1:
        raise _refuse('rule set: the registry does not hold exactly one record per (set_source, mechanics_revision) pair '
                      'and exactly one undeclared record')
    return registry


def _admitted(record: RuleSet) -> RuleSet:
    """A registered record whose pair is usable on this tree: its revision declarable and the pair supported."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source
    name, set_source, revision = (tuple.__getitem__(record, i) for i in (0, 2, 3))
    context = f"rule set '{name}'"
    try:
        declared_source.check(set_source, context=context)
        declared_mechanics.check(revision, context=context)
        declared_mechanics.require_supported(set_source, revision, context=context)
    except (declared_source.SetSourceError, declared_mechanics.MechanicsRevisionError) as error:
        raise _refuse(f'{context} is registered but not usable on this tree: {error}') from None
    return record


def get(name: Any) -> RuleSet:
    """The registered rule set ``name``, refused by name when unknown or not yet usable."""
    registry = _registry()
    if type(name) is not str or name not in registry:
        raise _refuse(f'rule set: no rule set named {name!r} (registered: {sorted(registry)})')
    return _admitted(registry[name])


def of(set_source: Any, mechanics_revision: Any) -> RuleSet:
    """The rule set of a run's declared pair (None, None: April). The pair is first checked by its own modules (exact
    types; a registered pin; a declarable revision; a supported pairing); a pair with no record is refused, naming it."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source
    try:
        name = declared_source.check(set_source, context='rule set')
        revision = declared_mechanics.check(mechanics_revision, context='rule set')
        declared_mechanics.require_supported(name, revision, context='rule set')
    except (declared_source.SetSourceError, declared_mechanics.MechanicsRevisionError) as error:
        raise _refuse(f'rule set: the declared pair is not admitted ({error})') from None
    registry = _registry()
    matches = [record for record in registry.values()
               if (tuple.__getitem__(record, 2), tuple.__getitem__(record, 3)) == (name, revision)]
    if len(matches) != 1:
        raise _refuse(f"rule set: no rule set for set source '{declared_source.describe(name)}' on mechanics revision "
                      f"{declared_mechanics.describe(revision)} (registered: {sorted(registry)})")
    return _admitted(matches[0])
