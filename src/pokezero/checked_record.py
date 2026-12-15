"""Checked records: immutable named tuples that are read only after their class, their slots and every named field
have been checked.

A module defines a ``NamedTuple`` class and seals it once, at import, with a LITERAL field order:

    _SEAL = checked_record.seal(MyRecord, ('a', 'b'))

The seal captures the class's attributes (by identity), its method resolution order and every property's accessor
functions (``capture``). One attribute is handled apart: the slot-name cache that copy, pickle and state probes add to a
class with no named slots (``__slotnames__``). Whenever it is present, before or after sealing, it must be exactly an
empty built-in list (``_slot_name_cache_ok``); it is otherwise left out of the layout comparison. Afterwards the module reads a record only through ``checked_slots`` and builds one only through ``build``:

    slots = checked_record.checked_slots(_SEAL, record, values_ok)    # the slots as a plain tuple, or None
    record = checked_record.build(_SEAL, values, values_ok)           # a fresh checked record, or None

A record passes when: its class still has exactly the sealed layout (nothing shadowed, added, deleted, rebased or
re-initialised); it is exactly of that class and of the sealed length; ``values_ok`` accepts its slots; and every named
field, read with ``getattr`` the way a consumer reads it, is exactly its slot (the same object, or the same exact type
and value: never loose equality, so True is not 1). Field ORDER comes from the literal given to ``seal``, never from the
class's mutable ``_fields``. Each caller raises its own module's error on None and never formats the untrusted record.

Every public name of this module (``Seal``, ``LAZY_CLASS_ATTRIBUTES``) is documentation: the functions read private
bindings taken at import, and read a seal's parts by position, so rebinding a public name or shadowing a ``Seal`` field
changes nothing. Out of scope, as for any Python module: rebinding a module's private globals (its seal included) or
replacing code.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

# Class attributes Python itself may add after creation (lazily evaluated annotations); never a field or a method.
LAZY_CLASS_ATTRIBUTES = frozenset({'__annotations__', '__annotate__', '__annotate_func__', '__annotations_cache__'})
_LAZY_CLASS_ATTRIBUTES = LAZY_CLASS_ATTRIBUTES


class Seal(NamedTuple):
    """A record class as it was when sealed."""
    record_class: type
    fields: tuple
    layout: tuple       # (attribute name, value) pairs of the class's own dictionary
    mro: tuple
    accessors: tuple    # (property name, fget, fset, fdel) for every property of the class


_SEAL_CLASS = Seal
_RECORD_CLASS, _FIELDS, _LAYOUT, _MRO, _ACCESSORS = range(5)   # positions in a Seal


def _part(sealed: Any, position: int) -> Any:
    """A seal's part, read by position from an exact Seal (never through its named fields)."""
    if type(sealed) is not _SEAL_CLASS or tuple.__len__(sealed) != 5:
        raise TypeError('checked record: a seal made by seal() is required')
    return tuple.__getitem__(sealed, position)


def _slot_name_cache_ok(namespace: Any) -> bool:
    """A class's own attributes hold no slot-name cache, or hold exactly an empty built-in list under ``__slotnames__``.
    The standard library's copy and pickle machinery (``copyreg._slotnames``) caches that on a class the first time it
    inspects an instance's state; for a class with no named slots (a named tuple, or a class whose only slot is
    ``__weakref__``) the cache is exactly ``[]``. Any other value under that name is refused, whenever it appeared."""
    if '__slotnames__' not in namespace:
        return True
    value = namespace['__slotnames__']
    return type(value) is list and len(value) == 0


def capture(cls: type) -> tuple[tuple, tuple, tuple]:
    """(layout, method resolution order, property accessors) of ``cls`` as it is now."""
    if type(cls) is not type or not _slot_name_cache_ok(dict(vars(cls))):
        raise TypeError('checked record: capture a class whose slot-name cache, if any, is exactly an empty list')
    layout = tuple(vars(cls).items())
    accessors = tuple((key, value.fget, value.fset, value.fdel) for key, value in layout if type(value) is property)
    return layout, tuple(cls.__mro__), accessors


def seal(record_class: type, fields: tuple) -> Seal:
    """Seal ``record_class`` (a named tuple class) with the literal field order ``fields``, which must be its fields."""
    if (type(record_class) is not type or not any(base is tuple for base in record_class.__mro__) or type(fields) is not tuple
            or not fields or not all(type(field) is str for field in fields) or tuple(record_class._fields) != fields):
        raise TypeError('checked record: seal a named tuple class with its literal field order')
    layout, mro, accessors = capture(record_class)
    return tuple.__new__(_SEAL_CLASS, (record_class, fields, layout, mro, accessors))


def layout_intact(cls: type, layout: tuple, mro: tuple, accessors: tuple = ()) -> bool:
    """``cls`` still has exactly the attributes (by identity) and bases it was created with, and each property still has
    its original accessor functions: nothing shadowed, added, deleted, rebased or re-initialised. The slot-name cache is
    compared apart: whenever present it must be exactly an empty built-in list."""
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


def class_intact(sealed: Seal) -> bool:
    """The sealed class still has its sealed layout."""
    return layout_intact(_part(sealed, _RECORD_CLASS), _part(sealed, _LAYOUT), _part(sealed, _MRO), _part(sealed, _ACCESSORS))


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
    record_class, fields = _part(sealed, _RECORD_CLASS), _part(sealed, _FIELDS)
    if type(record) is not record_class or tuple.__len__(record) != len(fields):
        return None
    return tuple(tuple.__getitem__(record, index) for index in range(len(fields)))


def checked_slots(sealed: Seal, record: Any, values_ok: Callable[[tuple], bool], *,
                  intact: Callable[[Seal], bool] = class_intact) -> tuple | None:
    """The record's slots if the class is intact (``intact``), the record is exactly of the class and length,
    ``values_ok`` accepts its slots, and every named field resolves to exactly its slot; None otherwise."""
    if not intact(sealed):
        return None
    values = slots(sealed, record)
    if values is None or not values_ok(values) or not fields_resolve_to_slots(record, _part(sealed, _FIELDS), values):
        return None
    return values


def build(sealed: Seal, values: Any, values_ok: Callable[[tuple], bool], *,
          intact: Callable[[Seal], bool] = class_intact) -> Any:
    """A fresh record of the sealed class holding ``values`` (a plain tuple in the sealed order), built without the
    class's constructor and checked as a consumer reads it; None if anything fails."""
    if type(values) is not tuple or len(values) != len(_part(sealed, _FIELDS)) or not values_ok(values):
        return None
    record = tuple.__new__(_part(sealed, _RECORD_CLASS), values)
    return record if checked_slots(sealed, record, values_ok, intact=intact) is not None else None
