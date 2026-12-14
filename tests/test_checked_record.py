"""The checked-record helper (pokezero.checked_record) on a toy record class of its own.

``assert_state_probes_leave_reads_working`` is the one test shape for the slot-name cache allowance: run every ordinary
copy, pickle and state probe on a record (each from a class with no cache yet), and require that afterwards the record
class still reads as intact. The same shape covers the evaluation plan's handle and output records in
tests/test_evaluation_plan.py.
"""
import copy
import pickle
import unittest
from typing import NamedTuple
from unittest import mock

from pokezero import checked_record


class Toy(NamedTuple):
    name: str
    size: int


TOY_FIELDS = ('name', 'size')
TOY_SEAL = checked_record.seal(Toy, TOY_FIELDS)


def toy_ok(values):
    return len(values) == 2 and type(values[0]) is str and type(values[1]) is int and values[1] > 0


def state_probes(value):
    """Every ordinary way to ask an object for its state or a reduction, the parent class's included."""
    return {'__getstate__': lambda: value.__getstate__(), '__reduce__': lambda: value.__reduce__(),
            '__reduce_ex__(2)': lambda: value.__reduce_ex__(2), 'copy.copy': lambda: copy.copy(value),
            'copy.deepcopy': lambda: copy.deepcopy(value), 'pickle.dumps': lambda: pickle.dumps(value),
            'object.__getstate__': lambda: object.__getstate__(value),
            'object.__reduce_ex__(2)': lambda: object.__reduce_ex__(value, 2),
            'object.__reduce__': lambda: object.__reduce__(value)}


def assert_state_probes_leave_reads_working(test, cls, make, read, refusals):
    """For each probe, from a class without the slot-name cache: the probe either returns or raises one of
    ``refusals`` (a clean refusal of that operation), and afterwards ``read()`` still works and the class holds, at
    most, the exact empty cache."""
    for label, probe in state_probes(make()).items():
        with test.subTest(probe=label):
            if '__slotnames__' in vars(cls):
                delattr(cls, '__slotnames__')
            try:
                probe()
            except refusals:
                pass
            read()
            if '__slotnames__' in vars(cls):
                test.assertIs(type(vars(cls)['__slotnames__']), list)
                test.assertEqual(vars(cls)['__slotnames__'], [])


class SealTests(unittest.TestCase):
    def test_a_seal_needs_the_classes_own_literal_field_order(self):
        for label, fields in (('another order', ('size', 'name')), ('missing', ('name',)), ('a list', ['name', 'size']),
                              ('empty', ())):
            with self.subTest(case=label), self.assertRaises(TypeError):
                checked_record.seal(Toy, fields)
        with self.assertRaises(TypeError):
            checked_record.seal(dict, ('a',))

    def test_build_and_read_back(self):
        record = checked_record.build(TOY_SEAL, ('a', 1), toy_ok)
        self.assertIs(type(record), Toy)
        self.assertEqual(checked_record.checked_slots(TOY_SEAL, record, toy_ok), ('a', 1))
        for label, values in (('a bool size', ('a', True)), ('a short tuple', ('a',)), ('a list', ['a', 1]), ('zero', ('a', 0))):
            with self.subTest(case=label):
                self.assertIsNone(checked_record.build(TOY_SEAL, values, toy_ok))

    def test_a_shadowed_or_added_attribute_fails_the_seal(self):
        record = checked_record.build(TOY_SEAL, ('a', 1), toy_ok)
        for field in TOY_FIELDS:
            with self.subTest(field=field), mock.patch.object(Toy, field, 'x'):
                self.assertFalse(checked_record.class_intact(TOY_SEAL))
                self.assertIsNone(checked_record.checked_slots(TOY_SEAL, record, toy_ok))
        with mock.patch.object(Toy, 'extra', 1, create=True):
            self.assertFalse(checked_record.class_intact(TOY_SEAL))
        self.assertTrue(checked_record.class_intact(TOY_SEAL))

    def test_a_field_not_reading_back_as_its_slot_is_refused_even_when_the_layout_passes(self):
        record = checked_record.build(TOY_SEAL, ('a', 1), toy_ok)
        for field, value in (('name', 'b'), ('size', True), ('size', 1.0)):
            with self.subTest(field=field, value=value), mock.patch.object(checked_record, 'layout_intact', return_value=True), \
                    mock.patch.object(Toy, field, value):
                self.assertIsNone(checked_record.checked_slots(TOY_SEAL, record, toy_ok))

    def test_state_probes_leave_reads_working(self):
        assert_state_probes_leave_reads_working(
            self, Toy, lambda: checked_record.build(TOY_SEAL, ('a', 1), toy_ok),
            lambda: self.assertTrue(checked_record.class_intact(TOY_SEAL)), (TypeError,))

    def test_the_slot_name_cache_must_be_exactly_an_empty_list_whenever_present(self):
        class ListLike(list):
            pass
        others = {'a non-empty list': ['x'], 'a tuple': (), 'a list subclass': ListLike(), 'None': None}

        def fresh():
            class Fresh(NamedTuple):
                name: str
            return Fresh
        # Present before sealing: only the exact empty list may be sealed.
        for label, value in others.items():
            cls = fresh()
            cls.__slotnames__ = value
            with self.subTest(case=f'sealed holding {label}'), self.assertRaises(TypeError):
                checked_record.seal(cls, ('name',))
        cls = fresh()
        cls.__slotnames__ = []
        sealed = checked_record.seal(cls, ('name',))
        self.assertTrue(checked_record.class_intact(sealed))
        # Present at sealing and changed afterwards: appended to, or replaced by another value.
        cls.__slotnames__.append('x')
        self.assertFalse(checked_record.class_intact(sealed))
        cls.__slotnames__.clear()
        self.assertTrue(checked_record.class_intact(sealed))
        for label, value in others.items():
            with self.subTest(case=f'replaced by {label}'), mock.patch.object(cls, '__slotnames__', value):
                self.assertFalse(checked_record.class_intact(sealed))
        # Added after sealing: the same rule.
        later = fresh()
        sealed_later = checked_record.seal(later, ('name',))
        for label, value in others.items():
            with self.subTest(case=f'added as {label}'), mock.patch.object(later, '__slotnames__', value, create=True):
                self.assertFalse(checked_record.class_intact(sealed_later))
        later.__slotnames__ = []
        self.assertTrue(checked_record.class_intact(sealed_later))
        del later.__slotnames__
        self.assertTrue(checked_record.class_intact(sealed_later))

    def test_a_seal_is_read_by_position(self):
        record = checked_record.build(TOY_SEAL, ('a', 1), toy_ok)

        class Other(NamedTuple):
            name: str
            size: int
        for field, value in (('record_class', Other), ('fields', ('size', 'name')), ('layout', ()),
                             ('accessors', (('_make', None, None, None),))):
            with self.subTest(field=field), mock.patch.object(checked_record.Seal, field, property(lambda self, v=value: v)):
                self.assertTrue(checked_record.class_intact(TOY_SEAL))
                self.assertEqual(checked_record.checked_slots(TOY_SEAL, record, toy_ok), ('a', 1))
                self.assertIs(type(checked_record.build(TOY_SEAL, ('b', 2), toy_ok)), Toy)
        self.assertRaises(TypeError, checked_record.class_intact, tuple(TOY_SEAL))


if __name__ == '__main__':
    unittest.main()
