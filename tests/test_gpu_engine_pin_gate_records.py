"""Registered immutable records of the pin-move gate receipt (gpu_engine/pin_gate_receipt.py).

Equality and hashing are exact (same registered type, exact element types), the record types cannot
be subclassed or altered, every path that derives an instance re-validates it, a value built with
tuple.__new__ is refused at every reader, and every name on each record type's public surface is
classified. Pure stdlib.
"""
from __future__ import annotations

from collections import namedtuple
import copy
import pickle
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpu_engine import pin_gate_receipt as pgr

RECORD_TYPES = (
    pgr.CauseSpec,
    pgr.UnreachableCause,
    pgr.DeclaredRandomMismatch,
    pgr.DeclaredDirectedMismatch,
    pgr.DeclaredMismatches,
    pgr.FormCheck,
)
VALIDATORS = {
    pgr.CauseSpec: pgr.validate_cause_spec,
    pgr.UnreachableCause: pgr.validate_unreachable_cause,
    pgr.DeclaredRandomMismatch: pgr.validate_declared_random_mismatch,
    pgr.DeclaredDirectedMismatch: pgr.validate_declared_directed_mismatch,
    pgr.DeclaredMismatches: pgr.validate_declared_mismatches,
    pgr.FormCheck: pgr.validate_form_check,
}

# Honest field values by field name. A record type that gains a field needs a value here.
FIELD_VALUES = {
    pgr.CauseSpec: dict(id='pressure_sleep_talk', label='Pressure with Sleep Talk calling a move into Pressure'),
    pgr.UnreachableCause: dict(cause='grudge_recoil_ko', reason='no set carries Grudge',
                               census_path='census.json', census_sha256='a' * 64),
    pgr.DeclaredRandomMismatch: dict(pair=3, step=17, field='0:1:hp', reason='named difference',
                                     optional=True, optional_reason='seen only on some seeds'),
    pgr.DeclaredDirectedMismatch: dict(scenario='pin_x', case='case_0', seed=(1, 2, 3, 4), step=1, field='0:0:hp',
                                       reason='named difference', optional=False, optional_reason=''),
    pgr.FormCheck: dict(qualifying=False, reason=pgr.NONQUALIFYING_REASON, findings=('a named finding',),
                        waived_random_observations=1, random_waiver_keys=2, waived_directed_observations=3,
                        directed_waiver_keys=4),
}


class _Str(str):
    """A str lookalike: equal to, and hashing like, the plain str it wraps."""


def honest(cls):
    if cls is pgr.DeclaredMismatches:
        return pgr.DeclaredMismatches(
            pgr.DECLARED_MISMATCHES_SCHEMA,
            (honest(pgr.DeclaredRandomMismatch),),
            (honest(pgr.DeclaredDirectedMismatch),),
        )
    values = FIELD_VALUES[cls]
    return cls(**{field: values[field] for field in cls._fields})


def first_str_field(cls):
    record = honest(cls)
    return next(field for field, item in zip(cls._fields, record) if type(item) is str)


def forged_values(cls):
    """Honest values with the first str field swapped for an equal str lookalike."""
    record = honest(cls)
    values = list(record)
    index = cls._fields.index(first_str_field(cls))
    values[index] = _Str(values[index])
    return tuple(values)


def forge(cls):
    """A same-type instance built with tuple.__new__ that tuple equality cannot tell from the honest one."""
    return tuple.__new__(cls, forged_values(cls))


def other_type(cls):
    return RECORD_TYPES[(RECORD_TYPES.index(cls) + 1) % len(RECORD_TYPES)]


_MISSING = object()


def assignment_refused(cls, attr, value):
    """Try a class attribute assignment; undo it if it went through so later tests are unaffected."""
    before = cls.__dict__.get(attr, _MISSING)
    try:
        setattr(cls, attr, value)
    except TypeError:
        return True
    if before is _MISSING:
        type.__delattr__(cls, attr)
    else:
        type.__setattr__(cls, attr, before)
    return False


def deletion_refused(cls, attr):
    before = cls.__dict__.get(attr, _MISSING)
    try:
        delattr(cls, attr)
    except TypeError:
        return True
    type.__setattr__(cls, attr, before)
    return False


class RecordEqualityTests(unittest.TestCase):
    def test_a_plain_tuple_is_never_equal(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                record = honest(cls)
                plain = tuple(record)
                self.assertFalse(record == plain)
                self.assertFalse(plain == record)
                self.assertTrue(record != plain)
                self.assertTrue(plain != record)
                self.assertNotEqual(hash(record), hash(plain))

    def test_a_forged_element_type_is_refused_by_equality_and_hash(self):
        # True standing for 1 in an int field.
        record = pgr.DeclaredRandomMismatch(1, 0, '0:1:hp', 'named difference', False, '')
        forged = tuple.__new__(pgr.DeclaredRandomMismatch, (True, 0, '0:1:hp', 'named difference', False, ''))
        cases = [('bool for int', record, forged)]
        # An equal str lookalike in a str field, for every record type.
        cases += [(f'{cls.__name__} str lookalike', honest(cls), forge(cls)) for cls in RECORD_TYPES]
        for label, record, forged in cases:
            with self.subTest(case=label):
                with self.assertRaises(pgr.Refused):
                    record == forged
                with self.assertRaises(pgr.Refused):
                    forged == record
                with self.assertRaises(pgr.Refused):
                    record != forged
                with self.assertRaises(pgr.Refused):
                    forged != record
                with self.assertRaises(pgr.Refused):
                    hash(forged)
                self.assertFalse(record == tuple(forged))
                self.assertNotEqual(hash(record), hash(tuple(forged)))


class RecordTypeTests(unittest.TestCase):
    def test_registered_record_types_cannot_be_subclassed(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                with self.assertRaises(TypeError):
                    class _Overriding(cls):
                        __slots__ = ()
                        _validator = staticmethod(lambda value, loc='': value)
                with self.assertRaises(TypeError):
                    type('Sub', (cls,), {'__slots__': ()})
                with self.assertRaises(TypeError):
                    type.__new__(type(cls), 'Sub', (cls,), {'__slots__': ()})
                with self.assertRaises(TypeError):
                    type(cls)('Fresh', (tuple,), {'__slots__': ()})

    def test_record_types_are_frozen(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                registered = cls._validator
                self.assertIs(registered, VALIDATORS[cls])
                self.assertTrue(assignment_refused(cls, '_validator', staticmethod(lambda value, loc='': value)))
                self.assertTrue(assignment_refused(cls, '__eq__', tuple.__eq__))
                self.assertTrue(assignment_refused(cls, '__hash__', tuple.__hash__))
                self.assertTrue(assignment_refused(cls, 'extra', 1))
                self.assertTrue(deletion_refused(cls, '_replace'))
                self.assertIs(cls._validator, registered)


class DerivedInstanceTests(unittest.TestCase):
    def test_replace_revalidates(self):
        record = honest(pgr.DeclaredRandomMismatch)
        with self.assertRaises(pgr.Refused):
            record._replace(pair=True)
        with self.assertRaises(pgr.Refused):
            record._replace(field=_Str('0:1:hp'))
        with self.assertRaises(pgr.Refused):
            record.__replace__(pair=True)
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                field = first_str_field(cls)
                honest_value = getattr(honest(cls), field)
                with self.assertRaises(pgr.Refused):
                    honest(cls)._replace(**{field: _Str(honest_value)})
                with self.assertRaises(pgr.Refused):
                    honest(cls).__replace__(**{field: _Str(honest_value)})
                # A forged receiver is refused even when the change would make it honest.
                with self.assertRaises(pgr.Refused):
                    forge(cls)._replace(**{field: str(honest_value)})

    def test_make_copy_deepcopy_and_pickle_revalidate(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                with self.assertRaises(pgr.Refused):
                    cls._make(forged_values(cls))
                with self.assertRaises(pgr.Refused):
                    cls._make.__func__(tuple, tuple(honest(cls)))
                forged = forge(cls)
                with self.assertRaises(pgr.Refused):
                    copy.copy(forged)
                with self.assertRaises(pgr.Refused):
                    copy.deepcopy(forged)
                with self.assertRaises(pgr.Refused):
                    pickle.dumps(forged)

                values = forged_values(cls)

                class _Crafted:
                    def __reduce__(self):
                        return pgr._rebuild_record, (cls, values)

                with self.assertRaises(pgr.Refused):
                    pickle.loads(pickle.dumps(_Crafted()))

    def test_a_tuple_new_forgery_is_refused_at_every_reader(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                forged = forge(cls)
                with self.assertRaises(pgr.Refused):
                    VALIDATORS[cls](forged)
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest(forged)
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest((honest(cls), forged))
                # Exact element types, but a value its validator refuses.
                values = list(honest(cls))
                values[cls._fields.index(first_str_field(cls))] = ''
                invalid = tuple.__new__(cls, values)
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest(invalid)
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest((invalid,))
                with self.assertRaises(pgr.Refused):
                    forged._asdict()
                with self.assertRaises(pgr.Refused):
                    forged == honest(cls)
                with self.assertRaises(pgr.Refused):
                    hash(forged)
                # The constructor builds without checking; the readers refuse what it built.
                built = cls.__new__(cls, *forged_values(cls))
                with self.assertRaises(pgr.Refused):
                    VALIDATORS[cls](built)
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest(built)
                lookalike = namedtuple(cls.__name__, cls._fields)(*honest(cls))
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest(lookalike)


# Every name on a record type's public surface (dir() of the type), with its classification:
#   safe          reads elements, or yields a plain tuple, str, int, iterator or None; never a record
#   revalidating  validates its receiver (and any record it derives) with the registered validator
#   refused       raises on every call
#   constructor   builds a value without checking it; every reader and every method refuses it
#   data          not callable
# Field accessors (the names in _fields) read one element and are checked separately.
SURFACE = {
    '__add__': 'safe', '__mul__': 'safe', '__rmul__': 'safe', '__getitem__': 'safe', '__iter__': 'safe',
    '__len__': 'safe', '__repr__': 'safe', '__str__': 'safe', '__format__': 'safe', '__sizeof__': 'safe',
    '__dir__': 'safe', '__getattribute__': 'safe', '__subclasshook__': 'safe', '__getstate__': 'safe',
    '__eq__': 'revalidating', '__ne__': 'revalidating', '__hash__': 'revalidating',
    '_replace': 'revalidating', '__replace__': 'revalidating', '_make': 'revalidating',
    '_asdict': 'revalidating', '__reduce__': 'revalidating', '__reduce_ex__': 'revalidating',
    '_validator': 'revalidating',
    '__lt__': 'refused', '__le__': 'refused', '__gt__': 'refused', '__ge__': 'refused',
    '__contains__': 'refused', 'count': 'refused', 'index': 'refused', '__getnewargs__': 'refused',
    '__class_getitem__': 'refused', '__init__': 'refused', '__init_subclass__': 'refused',
    '__setattr__': 'refused', '__delattr__': 'refused',
    '__new__': 'constructor', '__class__': 'constructor',
    '__doc__': 'data', '__module__': 'data', '__slots__': 'data', '__match_args__': 'data',
    '_fields': 'data', '_field_defaults': 'data', '__firstlineno__': 'data', '__static_attributes__': 'data',
}
# Names whose presence depends on the interpreter version.
VERSION_DEPENDENT = frozenset(('__getstate__', '__firstlineno__', '__static_attributes__'))

SAFE_CALLS = {
    '__add__': lambda fn, r: fn(r, ()),
    '__mul__': lambda fn, r: fn(r, 1),
    '__rmul__': lambda fn, r: fn(r, 1),
    '__getitem__': lambda fn, r: fn(r, slice(None)),
    '__iter__': lambda fn, r: fn(r),
    '__len__': lambda fn, r: fn(r),
    '__repr__': lambda fn, r: fn(r),
    '__str__': lambda fn, r: fn(r),
    '__format__': lambda fn, r: fn(r, ''),
    '__sizeof__': lambda fn, r: fn(r),
    '__dir__': lambda fn, r: fn(r),
    '__getattribute__': lambda fn, r: fn(r, '_fields'),
    '__subclasshook__': lambda fn, r: fn(tuple),
    '__getstate__': lambda fn, r: fn(r),
}

REVALIDATING_CALLS = {
    '__eq__': lambda fn, r, h: fn(r, h),
    '__ne__': lambda fn, r, h: fn(r, h),
    '__hash__': lambda fn, r, h: fn(r),
    '_replace': lambda fn, r, h: fn(r),
    '__replace__': lambda fn, r, h: fn(r),
    '_asdict': lambda fn, r, h: fn(r),
    '__reduce__': lambda fn, r, h: fn(r),
    '__reduce_ex__': lambda fn, r, h: fn(r, 2),
    '_validator': lambda fn, r, h: fn(r),
}


def refused_calls(cls, record):
    field = cls._fields[0]
    first = record[0]
    return {
        '__lt__': lambda: record < tuple(record),
        '__le__': lambda: tuple(record) <= record,
        '__gt__': lambda: record > tuple(record),
        '__ge__': lambda: tuple(record) >= record,
        '__contains__': lambda: first in record,
        'count': lambda: record.count(first),
        'index': lambda: record.index(first),
        '__getnewargs__': lambda: record.__getnewargs__(),
        '__class_getitem__': lambda: cls[int],
        '__init__': lambda: record.__init__(*record),
        '__init_subclass__': lambda: cls.__init_subclass__(),
        '__setattr__': lambda: setattr(record, field, first),
        '__delattr__': lambda: delattr(record, field),
    }


class PublicSurfaceTests(unittest.TestCase):
    def test_every_public_name_is_classified(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                names = set(dir(cls))
                self.assertEqual(names - set(SURFACE) - set(cls._fields), set())
                self.assertEqual(set(SURFACE) - names - VERSION_DEPENDENT, set())
                for name in names - set(cls._fields):
                    self.assertEqual(callable(getattr(cls, name)), SURFACE[name] != 'data', name)
                for field in cls._fields:
                    self.assertFalse(callable(getattr(cls, field)), field)
                classified = {name for name in names if SURFACE.get(name) in ('safe', 'revalidating', 'refused')}
                probed = (set(SAFE_CALLS) | set(REVALIDATING_CALLS) | set(refused_calls(cls, honest(cls)))
                          | {'_make'})
                self.assertEqual(classified - probed, set())

    def test_refused_names_refuse(self):
        for cls in RECORD_TYPES:
            record = honest(cls)
            for name, call in refused_calls(cls, record).items():
                with self.subTest(record=cls.__name__, name=name):
                    with self.assertRaises((TypeError, AttributeError)):
                        call()

    def test_revalidating_names_refuse_foreign_and_forged_receivers(self):
        for cls in RECORD_TYPES:
            record = honest(cls)
            foreign = {
                'forged': forge(cls),
                'plain tuple': tuple(record),
                'other record type': honest(other_type(cls)),
                'lookalike': namedtuple(cls.__name__, cls._fields)(*record),
            }
            for name, call in REVALIDATING_CALLS.items():
                fn = getattr(cls, name)
                for label, receiver in foreign.items():
                    with self.subTest(record=cls.__name__, name=name, receiver=label):
                        with self.assertRaises(pgr.Refused):
                            call(fn, receiver, record)
            for label, operand in foreign.items():
                with self.subTest(record=cls.__name__, operand=label):
                    if label == 'forged':
                        with self.assertRaises(pgr.Refused):
                            cls.__eq__(record, operand)
                        with self.assertRaises(pgr.Refused):
                            cls.__ne__(record, operand)
                    else:
                        self.assertIs(cls.__eq__(record, operand), False)
                        self.assertIs(cls.__ne__(record, operand), True)
                        self.assertFalse(record == operand)
                        self.assertTrue(record != operand)
                        if label != 'lookalike':
                            # A foreign tuple subclass on the left answers with its own equality; a
                            # plain tuple or another record type defers to, or matches, the record's.
                            self.assertFalse(operand == record)
                            self.assertTrue(operand != record)
            with self.subTest(record=cls.__name__, name='_make', receiver='foreign class'):
                with self.assertRaises(pgr.Refused):
                    cls._make.__func__(other_type(cls), tuple(record))

    def test_safe_names_yield_no_record_from_a_forged_receiver(self):
        for cls in RECORD_TYPES:
            forged = forge(cls)
            for name, call in SAFE_CALLS.items():
                if not hasattr(cls, name):
                    continue
                with self.subTest(record=cls.__name__, name=name):
                    result = call(getattr(cls, name), forged)
                    self.assertNotIsInstance(result, RECORD_TYPES)


class HonestRecordTests(unittest.TestCase):
    def test_honest_records_compare_hash_replace_copy_and_pickle(self):
        for cls in RECORD_TYPES:
            with self.subTest(record=cls.__name__):
                a, b = honest(cls), honest(cls)
                self.assertIsNot(a, b)
                self.assertIs(VALIDATORS[cls](a), a)
                self.assertTrue(a == b)
                self.assertFalse(a != b)
                self.assertEqual(hash(a), hash(b))
                self.assertEqual(len({a, b}), 1)
                self.assertEqual(a._asdict(), dict(zip(cls._fields, tuple(a))))
                for derived in (a._replace(), a.__replace__(), cls._make(tuple(a)), copy.copy(a),
                                copy.deepcopy(a), pickle.loads(pickle.dumps(a))):
                    self.assertIs(type(derived), cls)
                    self.assertEqual(derived, a)
                    self.assertEqual(hash(derived), hash(a))
        record = honest(pgr.DeclaredRandomMismatch)
        changed = record._replace(step=18)
        self.assertIs(type(changed), pgr.DeclaredRandomMismatch)
        self.assertEqual(changed.step, 18)
        self.assertNotEqual(changed, record)

    def test_record_digest_is_unchanged_for_honest_records(self):
        random_entry = pgr.DeclaredRandomMismatch(3, 17, '0:1:hp', 'named difference', True, 'seen only on some seeds')
        cases = (
            (pgr.CauseSpec('pressure_sleep_talk', 'Pressure with Sleep Talk calling a move into Pressure'),
             '21a1c5a99fb0e1e105603053d5b3915e2a0fe0b652a04c38e58f8b6eb0047233'),
            (pgr.UnreachableCause('grudge_recoil_ko', 'no set carries Grudge', 'census.json', 'a' * 64),
             'e8fb65cc9ef768097761c46e785a48796f1cb3f15b7392bf57623e7a9e1b7805'),
            (random_entry, '0867f520053b9c2c8428d4551be6e03d662e8726ac4653acbcf3a0d7a03f72a0'),
            # The named-mismatches schema is now v2 (waivers per case and seed), so this example's digest
            # covers the new schema string; the encoding itself is unchanged.
            (pgr.DeclaredMismatches(pgr.DECLARED_MISMATCHES_SCHEMA, (random_entry,), ()),
             'a0557f4594d43804125e2e7b0c3b411bbabc12d7dd74998665b2c04af4a7e9e6'),
            (pgr.CAUSES, '33dd8f1378fe3110291552f62e002c0266b669e16cb5d495f087e0df42d72e90'),
        )
        for record, digest in cases:
            with self.subTest(record=type(record).__name__):
                self.assertEqual(pgr.record_digest(record), digest)


if __name__ == '__main__':
    unittest.main()
