"""Rule sets: one name for the rules and the world a run plays in.

A rule set's record has two kinds of field:
- the identity the RUN declares: the pair (``set_source``, ``mechanics_revision``) its declaration already carries;
- facts the record adds for evaluation: the battle ``format``, the compiled simulator tree and the repository path of
  the team generator.

It adds no declaration key: a run is attached to a rule set by its existing pair, read back with
``of(set_source, mechanics_revision)``. Every model-side identity (vocabularies, labels, law, calculator) stays where it
is (``set_source.LINEAGES``, the run's plan) and is reached through ``declared_binding.effective_binding`` and
``ActorContract.for_set_source``. Opponent facts (``ruleset_opponents``) are a separate registry that this module never
reads; they are never part of a rule set's identity.

- ``of(None, None)`` is the April (champion) rule set: an undeclared run plays in it.
- One pair, one name. A name is never reinterpreted: a new rule-set name needs a DISTINCT pair. Each literal record
  is checked against the digest of its canonical bytes stored beside it (``_PINNED_SHA256``). That is a consistency
  check inside this module, not an independent trust anchor.
- Lookups select only from the module's literal records (``_RECORDS``), checked on every call against those digests
  and against the record class's own layout, and return a fresh record whose every named field resolves to exactly its
  slot. ``RULESETS`` is a read-only view built from them for reading and documentation; no lookup reads it.
- A record whose mechanics revision is not yet declarable (``mechanics_revision.DECLARABLE``) stays registered, and
  ``get`` and ``of`` refuse it, naming it, until the revision is registered; no change here is needed then.
- A consumer that freezes a run hashes the complete canonical value of the record's slots with its own code and
  compares it with its own external pin (docs/rulesets.md). It never treats the record's ``sha256`` as an independent
  oracle, and it never compares only the declaration pair.
- Existing undeclared routes do not read this module to interpret archives; the sole deliberate exception is
  ``v5_evaluation._require_undeclared_checkout``, which reads the rule set's compiled-tree pin to authenticate the
  measured Showdown checkout (a test scans the tree for importers).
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
    """One named rule set: the run-declared pair and the evaluation-side facts of its world."""
    name: str
    format: str
    set_source: str | None             # run-declared: a registered set-source pin, or None (the default source)
    mechanics_revision: str | None     # run-declared: a 40-hex Showdown revision, or None (the champion's)
    simulator_compiled_tree_sha256: str
    team_builder: str                  # the repository path of the team generator

    # Every method calls a module-level function, never another method through ``self`` or the class (either could be
    # shadowed); each function checks the record, and the class's own layout, first.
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


# The class's own layout as created: every attribute (the field descriptors included) and its method resolution order.
# A record is intact only while the class still has exactly these, so no field can be shadowed or deleted.
_FIELDS = tuple(RuleSet._fields)
_CLASS_LAYOUT = tuple(vars(RuleSet).items())
_PROPERTY_ACCESSORS = tuple((key, value.fget, value.fset, value.fdel) for key, value in _CLASS_LAYOUT
                            if type(value) is property)
_CLASS_MRO = (RuleSet, tuple, object)

# THE RECORDS: literal tuples of primitives, in field order. Lookups select only from these.
_TEAM_BUILDER = 'gpu_engine/regenerate_packed.cjs'
_RECORDS = (
    # The champion's world: the default set source on the champion's mechanics (neither declared).
    ('gen3rb-2026-04', FORMAT, None, None, 'd22c0cc51aa32b983c2946108834418e824b0056a727e121e19dc56919350a01',
     _TEAM_BUILDER),
    # The December sets on the December mechanics. Refused by get/of until the revision is declarable.
    ('gen3rb-2026-12', FORMAT, 'sets-24c80eef', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
     '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', _TEAM_BUILDER),
    ('gen3rb-2026-03', 'gen3randombattle', 'sets-1d8968ac', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-05', 'gen3randombattle', 'sets-a83c88b8', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-06', 'gen3randombattle', 'sets-2079c747', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-07', 'gen3randombattle', 'sets-636de89d', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-08', 'gen3randombattle', 'sets-db93869d', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-09', 'gen3randombattle', 'sets-0490edb4', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-10', 'gen3randombattle', 'sets-c211813a', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
    ('gen3rb-2026-11', 'gen3randombattle', 'sets-51d66c40', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', '291c46c77cf9b43193ee5888861bdc7193f2b58e91fb4b65cf07a14ef9e1c059', 'gpu_engine/regenerate_packed.cjs'),
)
# The baseline: each name's sha256 of its record's canonical JSON. A record that hashes otherwise is refused.
_PINNED_SHA256 = (
    ('gen3rb-2026-04', '2346a67aec018d907c17578f092fed68763c43e071e623a9d1003de2587bcd5e'),
    ('gen3rb-2026-12', '7bcd4519f40ff51e5f33ddc066e51526c146bdd8d9aecb791e933cd6d6c26d28'),
    ('gen3rb-2026-03', '98a86b7787f440515218ebba51d0fa01de8e2a7c1c382deaab3b2bd3f080f590'),
    ('gen3rb-2026-05', '1bc77138b1982b3718921f976d61b39a8a46f9e00abe478bbf40792ada329563'),
    ('gen3rb-2026-06', '44ad16f8d45ea12a2cfafdee8a84544a2577ebe1b68250567c434d6c3ec0ab92'),
    ('gen3rb-2026-07', '6fc6d384273ee251cc875a963fc2efa09647d04a143be91d106d62145d216332'),
    ('gen3rb-2026-08', '2e449c39cde0b69b9016eaeda9f547a561e800f16efa806738b0badbbd4ccf99'),
    ('gen3rb-2026-09', '0cd08f2b3dcedab3d0d86b6167f6dc106d08e23d87acc4522da89eca4f165fa5'),
    ('gen3rb-2026-10', '9b25a5b383c89f3968bbdf4411a0e0b0eca7fe04714d03d0891047afec964549'),
    ('gen3rb-2026-11', 'e2c4f9c2e5cc7afe095b4659939172a1fee1c8e1e51d5881aee47c19781b9679'),
)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


_NAME = re.compile(r'[a-z0-9][a-z0-9.-]{0,63}')
_PATH_PART = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*')


def _hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(c in '0123456789abcdef' for c in value)


def _name(value: Any) -> bool:
    """A rule-set (or set-source) name: exactly a str of lowercase letters, digits, '.' and '-'."""
    return type(value) is str and _NAME.fullmatch(value) is not None


def _repository_path(value: Any) -> bool:
    """A relative POSIX path inside the repository: no empty, '.' or '..' part, no leading slash."""
    return (type(value) is str and 0 < len(value) <= 256 and value.isascii()
            and all(_PATH_PART.fullmatch(part) and part.strip('.') for part in value.split('/')))


# Class attributes Python itself may add after creation (lazily evaluated annotations); never a field or a method.
_LAZY_CLASS_ATTRIBUTES = frozenset({'__annotations__', '__annotate__', '__annotate_func__', '__annotations_cache__'})


def _slot_name_cache_ok(namespace: Any) -> bool:
    """A class's own attributes hold no slot-name cache, or hold exactly an empty built-in list under ``__slotnames__``.
    The standard library's copy and pickle machinery (``copyreg._slotnames``) caches that on a class the first time it
    inspects an instance's state; for a class with no named slots (a named tuple, or a class whose only slot is
    ``__weakref__``) the cache is exactly ``[]``. Any other value under that name is refused, whenever it appeared."""
    if '__slotnames__' not in namespace:
        return True
    value = namespace['__slotnames__']
    return type(value) is list and len(value) == 0


def _layout_intact(cls: type, layout: tuple, mro: tuple, accessors: tuple = ()) -> bool:
    """``cls`` still has exactly the attributes (by identity) and bases it was created with, and each property still has
    its original accessor functions (``sha256``'s getter included): nothing shadowed, added, deleted, rebased or
    re-initialised."""
    if type(cls) is not type or len(cls.__mro__) != len(mro) or any(a is not b for a, b in zip(cls.__mro__, mro)):
        return False
    current = dict(vars(cls))
    if any(type(key) is not str for key in current):
        return False
    apart = _LAZY_CLASS_ATTRIBUTES | {'__slotnames__'}
    return (_slot_name_cache_ok(current)
            and all(key in current and current[key] is value for key, value in layout if key not in apart)
            and set(current) - apart == {key for key, _ in layout} - apart
            and all(type(current[key]) is property and current[key].fget is fget and current[key].fset is fset
                    and current[key].fdel is fdel for key, fget, fset, fdel in accessors))


def _same(resolved: Any, slot: Any) -> bool:
    """``resolved`` is exactly ``slot``: the same object, or the same exact type and value (never loose equality:
    True is not 1, 1.0 is not 1)."""
    return resolved is slot or (type(resolved) is type(slot) and resolved == slot)


def _fields_resolve_to_slots(record: Any, fields: tuple, slots: tuple) -> bool:
    """Every named field, read the way a consumer reads it (``getattr``), is exactly its validated slot."""
    try:
        return all(_same(getattr(record, field), slot) for field, slot in zip(fields, slots))
    except Exception:   # noqa: BLE001 - whatever a resolved attribute does, the record is refused
        return False


def _class_intact() -> bool:
    return _layout_intact(RuleSet, _CLASS_LAYOUT, _CLASS_MRO, _PROPERTY_ACCESSORS)


def _values_ok(values: Any) -> bool:
    """A record's slots as a plain tuple: exact length, exact types, every value well formed."""
    if type(values) is not tuple or len(values) != len(_FIELDS):
        return False
    name, format_, set_source, revision, tree, builder = values
    return (_name(name) and type(format_) is str and format_ == FORMAT
            and (set_source is None or _name(set_source))
            and (revision is None or _hex(revision, 40))
            and _hex(tree, 64) and _repository_path(builder))


def _slots(record: Any) -> tuple:
    return tuple(tuple.__getitem__(record, index) for index in range(len(_FIELDS)))


def _require_intact(record: Any) -> tuple:
    """The validator checklist, in order: the class's own layout, the exact class, the exact length before any slot is
    read, every slot's type and value, then every named field resolving to exactly its slot. Returns the slots, the only
    values a caller reads."""
    if (not _class_intact() or type(record) is not RuleSet or tuple.__len__(record) != len(_FIELDS)
            or not _values_ok(_slots(record))):
        raise _refuse('rule set: the record is not an intact rule-set record')
    slots = _slots(record)
    if not _fields_resolve_to_slots(record, _FIELDS, slots):
        raise _refuse('rule set: a named field of the record does not resolve to its value')
    return slots


def _identity(record: Any) -> dict[str, Any]:
    return dict(zip(_FIELDS, _require_intact(record)), schema=SCHEMA)


def _equal(record: Any, other: Any) -> bool:
    """Both operands intact records (another tuple-derived value refuses; any other value compares unequal)."""
    mine = _require_intact(record)
    if type(other) is not RuleSet:
        if any(base is tuple for base in type(other).__mro__):
            raise _refuse('rule set: a rule-set record is compared only with a rule-set record')
        return False
    return mine == _require_intact(other)


def _snapshot() -> tuple:
    """The literal records, checked as a whole on every call: the record class intact; each record well formed and
    hashing to its pinned digest, in the pinned order and names; each set source registered; the default set source only
    on the champion's mechanics; the champion's revision never spelled out; one record per pair; exactly one
    undeclared record."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source
    records, pinned = _RECORDS, _PINNED_SHA256
    if (not _class_intact() or type(records) is not tuple or type(pinned) is not tuple or len(records) != len(pinned)
            or not all(type(pin) is tuple and len(pin) == 2 and _name(pin[0]) and _hex(pin[1], 64) for pin in pinned)):
        raise _refuse('rule set: the registry is not intact')
    pairs = []
    for values, (name, digest) in zip(records, pinned):
        if not _values_ok(values) or values[0] != name:
            raise _refuse(f"rule set '{name}': the registered record is not an intact record of its name")
        if hashlib.sha256(_canonical(dict(zip(_FIELDS, values), schema=SCHEMA))).hexdigest() != digest:
            raise _refuse(f"rule set '{name}': the registered record is not its pinned record")
        set_source, revision = values[2], values[3]
        if set_source is None and revision is not None:
            raise _refuse(f"rule set '{name}': the default set source is registered on a declared mechanics revision")
        if revision == declared_mechanics.champion_revision():
            raise _refuse(f"rule set '{name}': the champion's mechanics revision is never declared (None means it)")
        try:
            declared_source.check(set_source, context=f"rule set '{name}'")
        except declared_source.SetSourceError as error:
            raise _refuse(str(error)) from None
        pairs.append((set_source, revision))
    names = [values[0] for values in records]
    if len(set(names)) != len(names) or len(set(pairs)) != len(pairs) or pairs.count((None, None)) != 1:
        raise _refuse('rule set: the registry does not hold one record per name and per (set_source, mechanics_revision) '
                      'pair, and exactly one undeclared record')
    # Several monthly set sources may share one mechanics revision (a format version selects sets only). One revision is
    # one compiled simulator, so records that share it must name the same tree.
    trees: dict[Any, str] = {}
    for values in records:
        if trees.setdefault(values[3], values[4]) != values[4]:
            raise _refuse(f"rule set '{values[0]}': its mechanics revision is registered with another compiled simulator tree")
    return records


def _record(values: tuple) -> RuleSet:
    """A fresh record built from checked slots (never through the class's constructor), checked as a consumer reads it:
    every named field must resolve to exactly its slot."""
    record = tuple.__new__(RuleSet, values)
    _require_intact(record)
    return record


def _admitted(values: tuple) -> RuleSet:
    """The record of checked ``values`` if its pair is usable on this tree: revision declarable, pairing supported."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source
    name, set_source, revision = values[0], values[2], values[3]
    context = f"rule set '{name}'"
    try:
        declared_source.check(set_source, context=context)
        declared_mechanics.check(revision, context=context)
        declared_mechanics.require_supported(set_source, revision, context=context)
    except (declared_source.SetSourceError, declared_mechanics.MechanicsRevisionError) as error:
        raise _refuse(f'{context} is registered but not usable on this tree: {error}') from None
    return _record(values)


def _names(records: tuple) -> list[str]:
    return [values[0] for values in records]


# A read-only view of the records, for reading and documentation. No lookup reads it.
RULESETS: Mapping[str, RuleSet] = MappingProxyType({values[0]: _record(values) for values in _snapshot()})


def get(name: Any) -> RuleSet:
    """The registered rule set ``name`` (exactly a str), refused by name when unknown or not yet usable."""
    if type(name) is not str:
        raise _refuse('rule set: a rule-set name is exactly a str')
    records = _snapshot()
    for values in records:
        if values[0] == name:
            return _admitted(values)
    raise _refuse(f'rule set: no rule set named {name!r} (registered: {sorted(_names(records))})')


def of(set_source: Any, mechanics_revision: Any) -> RuleSet:
    """The rule set of a run's declared pair (None, None: April). Each half is exactly a str or None, checked before
    anything else reads it. A registered pair returns its record (refused, naming it, while its revision is not
    declarable); any other pair is checked by its own modules and then refused, naming the pair."""
    from . import mechanics_revision as declared_mechanics, set_source as declared_source
    if not (set_source is None or type(set_source) is str) or not (mechanics_revision is None or type(mechanics_revision) is str):
        raise _refuse('rule set: a declared pair is exactly a str or None for each of set_source and mechanics_revision')
    records = _snapshot()
    for values in records:
        if values[2] == set_source and values[3] == mechanics_revision:
            return _admitted(values)
    try:
        declared_source.check(set_source, context='rule set')
        declared_mechanics.check(mechanics_revision, context='rule set')
        declared_mechanics.require_supported(set_source, mechanics_revision, context='rule set')
    except (declared_source.SetSourceError, declared_mechanics.MechanicsRevisionError) as error:
        raise _refuse(f'rule set: the declared pair is not admitted ({error})') from None
    raise _refuse(f"rule set: no rule set for set source '{declared_source.describe(set_source)}' on mechanics revision "
                  f"{declared_mechanics.describe(mechanics_revision)} (registered: {sorted(_names(records))})")
