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

    def test_only_the_exact_empty_slot_name_cache_is_allowed(self):
        self.assertTrue(checked_record.empty_slot_name_cache('__slotnames__', []))

        class ListLike(list):
            pass
        for label, (key, value) in {'a non-empty cache': ('__slotnames__', ['x']), 'a tuple': ('__slotnames__', ()),
                                    'a list subclass': ('__slotnames__', ListLike()), 'None': ('__slotnames__', None),
                                    'another name': ('__slotnamez__', [])}.items():
            with self.subTest(case=label):
                self.assertFalse(checked_record.empty_slot_name_cache(key, value))
                with mock.patch.object(Toy, key, value, create=True):
                    self.assertFalse(checked_record.class_intact(TOY_SEAL))


if __name__ == '__main__':
    unittest.main()
