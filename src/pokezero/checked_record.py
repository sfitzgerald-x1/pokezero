"""Checked records: immutable named tuples that are read only after their class, their slots and every named field
have been checked.

A module defines a ``NamedTuple`` class and seals it once, at import, with a LITERAL field order:

    _SEAL = checked_record.seal(MyRecord, ('a', 'b'))

The seal captures the class's attributes (by identity), its method resolution order and every property's accessor
functions (``capture``). One attribute may appear later without breaking the seal: the exact empty slot-name cache that
copy, pickle and state probes add to a class with no named slots (``empty_slot_name_cache``). Afterwards the module reads a record only through ``checked_slots`` and builds one only through ``build``:

    slots = checked_record.checked_slots(_SEAL, record, values_ok)    # the slots as a plain tuple, or None
    record = checked_record.build(_SEAL, values, values_ok)           # a fresh checked record, or None

A record passes when: its class still has exactly the sealed layout (nothing shadowed, added, deleted, rebased or
re-initialised); it is exactly of that class and of the sealed length; ``values_ok`` accepts its slots; and every named
field, read with ``getattr`` the way a consumer reads it, is exactly its slot (the same object, or the same exact type
and value: never loose equality, so True is not 1). Field ORDER comes from the literal given to ``seal``, never from the
class's mutable ``_fields``. Each caller raises its own module's error on None and never formats the untrusted record.

Out of scope, as for any Python module: rebinding a module's private globals (its seal included) or replacing code.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

# Class attributes Python itself may add after creation (lazily evaluated annotations); never a field or a method.
LAZY_CLASS_ATTRIBUTES = frozenset({'__annotations__', '__annotate__', '__annotate_func__', '__annotations_cache__'})


class Seal(NamedTuple):
    """A record class as it was when sealed."""
    record_class: type
    fields: tuple
    layout: tuple       # (attribute name, value) pairs of the class's own dictionary
    mro: tuple
    accessors: tuple    # (property name, fget, fset, fdel) for every property of the class


def capture(cls: type) -> tuple[tuple, tuple, tuple]:
    """(layout, method resolution order, property accessors) of ``cls`` as it is now."""
    if type(cls) is not type:
        raise TypeError('checked record: capture a class')
    layout = tuple(vars(cls).items())
    accessors = tuple((key, value.fget, value.fset, value.fdel) for key, value in layout if type(value) is property)
    return layout, tuple(cls.__mro__), accessors


def seal(record_class: type, fields: tuple) -> Seal:
    """Seal ``record_class`` (a named tuple class) with the literal field order ``fields``, which must be its fields."""
    if (type(record_class) is not type or not any(base is tuple for base in record_class.__mro__) or type(fields) is not tuple
            or not fields or not all(type(field) is str for field in fields) or tuple(record_class._fields) != fields):
        raise TypeError('checked record: seal a named tuple class with its literal field order')
    layout, mro, accessors = capture(record_class)
    return Seal(record_class, fields, layout, mro, accessors)


def empty_slot_name_cache(key: Any, value: Any) -> bool:
    """The one attribute a class may gain after it was sealed: ``__slotnames__`` holding exactly an empty built-in list.
    The standard library's copy and pickle machinery (``copyreg._slotnames``) caches that on a class the first time it
    inspects an instance's state; for a class with no named slots (a named tuple, or a class whose only slot is
    ``__weakref__``) the cache is exactly ``[]``. Anything else under that name, or any other new attribute, is not
    allowed."""
    return type(key) is str and key == '__slotnames__' and type(value) is list and len(value) == 0


def layout_intact(cls: type, layout: tuple, mro: tuple, accessors: tuple = ()) -> bool:
    """``cls`` still has exactly the attributes (by identity) and bases it was created with, and each property still has
    its original accessor functions: nothing shadowed, added, deleted, rebased or re-initialised."""
    if type(cls) is not type or len(cls.__mro__) != len(mro) or any(a is not b for a, b in zip(cls.__mro__, mro)):
        return False
    current = dict(vars(cls))
    if any(type(key) is not str for key in current):
        return False
    sealed = {key for key, _ in layout}
    added = set(current) - sealed - LAZY_CLASS_ATTRIBUTES
    return (all(key in current and current[key] is value for key, value in layout if key not in LAZY_CLASS_ATTRIBUTES)
            and all(empty_slot_name_cache(key, current[key]) for key in added)
            and all(type(current[key]) is property and current[key].fget is fget and current[key].fset is fset
                    and current[key].fdel is fdel for key, fget, fset, fdel in accessors))


def class_intact(sealed: Seal) -> bool:
    """The sealed class still has its sealed layout."""
    return layout_intact(sealed.record_class, sealed.layout, sealed.mro, sealed.accessors)


def same(resolved: Any, slot: Any) -> bool:
    """``resolved`` is exactly ``slot``: the same object, or the same exact type and value (never loose equality:
    True is not 1, 1.0 is not 1)."""
    return resolved is slot or (type(resolved) is type(slot) and resolved == slot)


def fields_resolve_to_slots(record: Any, fields: tuple, slots: tuple) -> bool:
    """Every named field, read the way a consumer reads it (``getattr``), is exactly its validated slot."""
    try:
        return all(same(getattr(record, field), slot) for field, slot in zip(fields, slots))
    except Exception:   # noqa: BLE001 - whatever a resolved attribute does, the record is refused
        return False


def slots(sealed: Seal, record: Any) -> tuple | None:
    """The record's slots as a plain tuple, in the sealed order, if it is exactly of the sealed class and length."""
    if type(record) is not sealed.record_class or tuple.__len__(record) != len(sealed.fields):
        return None
    return tuple(tuple.__getitem__(record, index) for index in range(len(sealed.fields)))


def checked_slots(sealed: Seal, record: Any, values_ok: Callable[[tuple], bool], *,
                  intact: Callable[[Seal], bool] = class_intact) -> tuple | None:
    """The record's slots if the class is intact (``intact``), the record is exactly of the class and length,
    ``values_ok`` accepts its slots, and every named field resolves to exactly its slot; None otherwise."""
    if not intact(sealed):
        return None
    values = slots(sealed, record)
    if values is None or not values_ok(values) or not fields_resolve_to_slots(record, sealed.fields, values):
        return None
    return values


def build(sealed: Seal, values: Any, values_ok: Callable[[tuple], bool], *,
          intact: Callable[[Seal], bool] = class_intact) -> Any:
    """A fresh record of the sealed class holding ``values`` (a plain tuple in the sealed order), built without the
    class's constructor and checked as a consumer reads it; None if anything fails."""
    if type(values) is not tuple or len(values) != len(sealed.fields) or not values_ok(values):
        return None
    record = tuple.__new__(sealed.record_class, values)
    return record if checked_slots(sealed, record, values_ok, intact=intact) is not None else None
