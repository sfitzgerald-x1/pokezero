"""Exact typing, equality and hashing of the record, rule and key objects of the engine mechanics pin move.

Every check here is a type check by identity. A membership test (``type(x) in kinds``, ``kind in registry``) compares
classes with ==, which a metaclass can override, so a mutable list whose class claims equality with ``bool`` passed as
a decoded boolean and was then digested twice with two digests. Equality and hashing of a record validate their
receiver first, and a malformed variant (a str subclass, a bool for an int, an int for a bool, a list whose class
claims equality, a plain tuple, a subclass) never equals or hashes like a registered record: it is refused before it
is compared. A rule that is the static aux data of a pytree node is checked at that boundary, because its equality
and hash are the compile-cache key.

Covered objects:
- gpu_engine/engine_sleep_blocked_callbacks.exact_row / exact_rows: the decoded simulator rows of the sleep and
  before-move readers (their MOVE_ROW_TYPES and STATUS_ROW_TYPES schemas);
- gpu_engine/pin_gate_receipt: record_digest, and the six registered records (CauseSpec, UnreachableCause,
  DeclaredRandomMismatch, DeclaredDirectedMismatch, DeclaredMismatches, PinnedUnreachable), and the unreachable
  declaration list reader;
- gpu_engine/public_moves.PressureLedgerRule (a static pytree node inside MoveTables) and the Python ledger's rule
  rows (pokezero.belief._SimulatorRules) as public_moves reads them.
"""
from __future__ import annotations

import copy
import importlib.util
import pickle
import unittest

from gpu_engine import pin_gate_receipt as pgr


class _ClaimsEquality(type):
    """A metaclass whose classes compare equal to every class (and hash like type itself)."""

    def __eq__(cls, other):
        return True

    def __ne__(cls, other):
        return False

    __hash__ = type.__hash__


class MutableList(list, metaclass=_ClaimsEquality):
    """A mutable list whose class claims to be bool, int, str, tuple, list or any record type."""


class MutableTuple(tuple, metaclass=_ClaimsEquality):
    """A tuple subclass whose class claims to be tuple or any record type."""


class _Str(str):
    """A str lookalike: equal to, and hashing like, the plain str it wraps."""


def _hashes_like(kind):
    class _HashesLike(_ClaimsEquality):
        def __hash__(cls):
            return hash(kind)
    return _HashesLike


# ---------------------------------------------------------------------------------------------------------------
# Decoded simulator rows (engine_sleep_blocked_callbacks.exact_row)
# ---------------------------------------------------------------------------------------------------------------

# Written out here, not read from the module under test: the before-move reader's move row (the sleep reader's row
# plus a boolean defrost flag) and its status row.
HONEST_MOVE_ROW = {'requested': 'sacredfire', 'id': 'sacredfire', 'placeholderFor': None, 'realMove': None,
                   'type': 'Fire', 'exists': True, 'gen': 2, 'sleepUsable': False, 'defrost': True}
HONEST_STATUS_ROW = {'id': 'frz', 'priority': 10, 'callback': 'a' * 64}
# Per key: values of the wrong exact type for that slot.
WRONG_VALUES = {
    str: (_Str('x'), MutableList(), None, 1, True, b'x'),
    int: (True, False, 2.0, _Str('2'), MutableList(), None),
    bool: (1, 0, 1.0, MutableList(), MutableList([True]), None, _Str('true')),
}
MOVE_SLOT_KINDS = {'requested': str, 'id': str, 'placeholderFor': str, 'realMove': str, 'type': str,
                   'exists': bool, 'gen': int, 'sleepUsable': bool, 'defrost': bool}
STATUS_SLOT_KINDS = {'id': str, 'priority': int, 'callback': str}


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class DecodedRowTypingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import engine_before_move_blocked_callbacks as blocked
        from gpu_engine import engine_sleep_blocked_callbacks as sleep
        cls.blocked, cls.sleep = blocked, sleep

    def test_honest_rows_are_exact(self):
        self.assertIs(self.sleep.exact_row(dict(HONEST_MOVE_ROW), self.blocked.MOVE_ROW_TYPES), True)
        self.assertIs(self.sleep.exact_row(dict(HONEST_STATUS_ROW), self.blocked.STATUS_ROW_TYPES), True)
        sleep_row = {k: v for k, v in HONEST_MOVE_ROW.items() if k != 'defrost'}
        self.assertIs(self.sleep.exact_row(sleep_row, self.sleep.MOVE_ROW_TYPES), True)
        alias = dict(HONEST_MOVE_ROW, placeholderFor='Hidden Power')
        self.assertIs(self.sleep.exact_row(alias, self.blocked.MOVE_ROW_TYPES), True)
        self.assertIs(self.sleep.exact_rows([dict(HONEST_MOVE_ROW)] * 3, 3, self.blocked.MOVE_ROW_TYPES), True)

    def test_a_mutable_list_whose_class_claims_bool_is_not_a_defrost_flag(self):
        flag = MutableList()
        self.assertTrue(type(flag) == bool)  # the class claims equality with bool
        row = dict(HONEST_MOVE_ROW, defrost=flag)
        self.assertFalse(self.sleep.exact_row(row, self.blocked.MOVE_ROW_TYPES))
        self.assertFalse(self.sleep.exact_rows([row], 1, self.blocked.MOVE_ROW_TYPES))

    def test_every_slot_refuses_every_wrong_exact_type(self):
        for honest, schema_name, kinds in ((HONEST_MOVE_ROW, 'MOVE_ROW_TYPES', MOVE_SLOT_KINDS),
                                           (HONEST_STATUS_ROW, 'STATUS_ROW_TYPES', STATUS_SLOT_KINDS)):
            schema = getattr(self.blocked, schema_name)
            for key, kind in kinds.items():
                for value in WRONG_VALUES[kind]:
                    if value is None and key in ('placeholderFor', 'realMove'):
                        continue
                    with self.subTest(schema=schema_name, key=key, value=type(value).__name__):
                        self.assertFalse(self.sleep.exact_row(dict(honest, **{key: value}), schema))

    def test_keys_must_be_exact_str(self):
        for key in ('defrost', 'gen'):
            with self.subTest(key=key):
                row = {(_Str(k) if k == key else k): v for k, v in HONEST_MOVE_ROW.items()}
                self.assertTrue(row.keys() == HONEST_MOVE_ROW.keys())  # the lookalike key compares equal
                self.assertFalse(self.sleep.exact_row(row, self.blocked.MOVE_ROW_TYPES))

    def test_row_and_list_containers_are_exact(self):
        class Row(dict):
            pass
        self.assertFalse(self.sleep.exact_row(Row(HONEST_MOVE_ROW), self.blocked.MOVE_ROW_TYPES))
        self.assertFalse(self.sleep.exact_row({**HONEST_MOVE_ROW, 'extra': 1}, self.blocked.MOVE_ROW_TYPES))
        short = {k: v for k, v in HONEST_MOVE_ROW.items() if k != 'defrost'}
        self.assertFalse(self.sleep.exact_row(short, self.blocked.MOVE_ROW_TYPES))
        self.assertFalse(self.sleep.exact_rows(MutableList([dict(HONEST_MOVE_ROW)]), 1, self.blocked.MOVE_ROW_TYPES))
        self.assertFalse(self.sleep.exact_rows((dict(HONEST_MOVE_ROW),), 1, self.blocked.MOVE_ROW_TYPES))


# ---------------------------------------------------------------------------------------------------------------
# Registered records of the gate receipt (pin_gate_receipt)
# ---------------------------------------------------------------------------------------------------------------

def _random_entry():
    return pgr.DeclaredRandomMismatch(3, 17, '0:1:hp', 'named difference', True, 'seen only on some seeds')


def _directed_entry():
    return pgr.DeclaredDirectedMismatch('pin_x', 'case_0', (1, 2, 3, 4), 1, '0:0:hp', 'named difference', False, '')


def honest_records():
    """One honest instance of each registered record type, nested fields non-empty."""
    return {
        pgr.CauseSpec: pgr.CauseSpec('pressure_sleep_talk', 'Pressure with Sleep Talk calling a move into Pressure'),
        pgr.UnreachableCause: pgr.UnreachableCause('grudge_recoil_ko', 'no set carries Grudge', 'census.json',
                                                   'a' * 64),
        pgr.DeclaredRandomMismatch: _random_entry(),
        pgr.DeclaredDirectedMismatch: _directed_entry(),
        pgr.DeclaredMismatches: pgr.DeclaredMismatches(pgr.DECLARED_MISMATCHES_SCHEMA, (_random_entry(),),
                                                       (_directed_entry(),)),
        pgr.PinnedUnreachable: pgr.PINNED_UNREACHABLE['grudge_recoil_ko'],
    }


# Per record type: (field index, malformed value) pairs; each makes an exact-typed but malformed instance.
def malformed_fields(cls, record):
    values = tuple(tuple.__iter__(record))
    out = []
    for index, value in enumerate(values):
        if type(value) is str:
            out += [(index, _Str(value)), (index, MutableList(list(value)))]
        elif type(value) is bool:
            out += [(index, int(value)), (index, MutableList())]
        elif type(value) is int:
            out += [(index, True if value else False), (index, float(value)), (index, MutableList([value]))]
        elif type(value) is tuple:
            out += [(index, MutableList(list(value))), (index, MutableTuple(value))]
    return out


def forged(cls, record, index, value):
    values = list(tuple.__iter__(record))
    values[index] = value
    return tuple.__new__(cls, values)


class RecordDigestTypingTests(unittest.TestCase):
    def test_a_mutable_list_whose_class_claims_a_primitive_is_not_digested(self):
        value = MutableList(['a'])
        self.assertTrue(type(value) == str)  # the class claims equality with str, int and bool
        for carrier in (value, (value,), ('x', value), ((1, value),)):
            with self.subTest(carrier=repr(carrier)):
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest(carrier)

    def test_a_tuple_whose_class_claims_tuple_is_not_digested(self):
        with self.assertRaises(pgr.Refused):
            pgr.record_digest(MutableTuple(('a', 1)))
        with self.assertRaises(pgr.Refused):
            pgr.record_digest((MutableTuple(('a', 1)),))

    def test_a_class_claiming_to_be_a_record_type_is_not_one(self):
        for cls, record in honest_records().items():
            fake_type = _hashes_like(cls)('Fake' + cls.__name__, (tuple,), {})
            fake = fake_type(tuple.__iter__(record))
            with self.subTest(record=cls.__name__):
                self.assertTrue(type(fake) == cls)  # the fake class claims equality with the record class
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest(fake)
                with self.assertRaises(pgr.Refused):
                    pgr.record_digest((record, fake))
                self.assertIs(record.__eq__(fake), False)
                self.assertIs(record.__ne__(fake), True)
                self.assertNotIn(fake, {record})
                with self.assertRaises((TypeError, pgr.Refused)):
                    cls._make.__func__(fake_type, tuple.__iter__(record))
                with self.assertRaises((TypeError, pgr.Refused)):
                    pgr._rebuild_record(fake_type, tuple(tuple.__iter__(record)))

    def test_honest_digests_are_stable_and_repeatable(self):
        for cls, record in honest_records().items():
            with self.subTest(record=cls.__name__):
                digest = pgr.record_digest(record)
                self.assertIs(type(digest), str)
                self.assertEqual(len(digest), 64)
                self.assertEqual(pgr.record_digest(copy.deepcopy(record)), digest)
                self.assertEqual(pgr.record_digest(pickle.loads(pickle.dumps(record))), digest)
        self.assertEqual(pgr.record_digest((1, 'a', True)), pgr.record_digest((1, 'a', True)))


class RegisteredRecordEqualityTests(unittest.TestCase):
    def test_honest_records_compare_and_hash_by_value(self):
        again = honest_records()
        for cls, record in honest_records().items():
            with self.subTest(record=cls.__name__):
                self.assertIs(record == again[cls], True)
                self.assertIs(record != again[cls], False)
                self.assertEqual(hash(record), hash(again[cls]))
                self.assertIn(again[cls], {record})

    def test_a_plain_tuple_neither_equals_nor_hashes_like_a_record(self):
        for cls, record in honest_records().items():
            plain = tuple(tuple.__iter__(record))
            with self.subTest(record=cls.__name__):
                self.assertIs(record == plain, False)
                self.assertIs(plain == record, False)
                self.assertIs(record != plain, True)
                self.assertNotEqual(hash(record), hash(plain))
                self.assertNotIn(plain, {record})
                self.assertNotIn(record, {plain})

    def test_every_malformed_field_is_refused_by_equality_hash_and_digest(self):
        for cls, record in honest_records().items():
            for index, value in malformed_fields(cls, record):
                bad = forged(cls, record, index, value)
                with self.subTest(record=cls.__name__, field=cls._fields[index], value=type(value).__name__):
                    with self.assertRaises(pgr.Refused):
                        record == bad
                    with self.assertRaises(pgr.Refused):
                        bad == record
                    with self.assertRaises(pgr.Refused):
                        hash(bad)
                    with self.assertRaises(pgr.Refused):
                        pgr.record_digest(bad)
                    with self.assertRaises(pgr.Refused):
                        pgr.record_digest((record, bad))

    def test_wrong_arity_instances_are_refused(self):
        for cls, record in honest_records().items():
            values = tuple(tuple.__iter__(record))
            for bad in (tuple.__new__(cls, values + ('extra',)), tuple.__new__(cls, values[:-1])):
                with self.subTest(record=cls.__name__, length=len(bad)):
                    with self.assertRaises(pgr.Refused):
                        record == bad
                    with self.assertRaises(pgr.Refused):
                        hash(bad)
                    with self.assertRaises(pgr.Refused):
                        pgr.record_digest(bad)

    def test_unbound_methods_refuse_a_foreign_receiver(self):
        for cls, record in honest_records().items():
            for name, receiver in (('plain tuple', tuple(tuple.__iter__(record))), ('none', None)):
                with self.subTest(record=cls.__name__, receiver=name):
                    with self.assertRaises(pgr.Refused):
                        cls.__eq__(receiver, record)
                    with self.assertRaises(pgr.Refused):
                        cls.__ne__(receiver, record)
                    with self.assertRaises(pgr.Refused):
                        cls.__hash__(receiver)
                    with self.assertRaises(pgr.Refused):
                        cls._replace(receiver)
                    with self.assertRaises(pgr.Refused):
                        cls._asdict(receiver)

    def test_record_types_cannot_be_subclassed(self):
        for cls in honest_records():
            with self.subTest(record=cls.__name__):
                with self.assertRaises(TypeError):
                    type('Sub', (cls,), {})

    def test_the_unreachable_list_reader_needs_an_exact_list_or_tuple(self):
        for entries in (MutableList(), MutableTuple(()), MutableList([]), {'causes': []}, 'abc'):
            with self.subTest(entries=type(entries).__name__):
                with self.assertRaises(pgr.Refused):
                    pgr._validate_unreachable_entries(entries, 'causes')
        self.assertEqual(pgr._validate_unreachable_entries([], 'causes'), ())
        self.assertEqual(pgr._validate_unreachable_entries((), 'causes'), ())


# ---------------------------------------------------------------------------------------------------------------
# The public PP ledger's static rule (public_moves.PressureLedgerRule)
# ---------------------------------------------------------------------------------------------------------------

@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class PressureLedgerRuleStaticKeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import public_moves
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        cls.jax, cls.p = jax, public_moves
        cls.april = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
        cls.december = ENGINE_MECHANICS_REVISION
        cls.R = public_moves.PressureLedgerRule
        cls.refusal = public_moves.UnregisteredSimulatorRevision

    def malformed(self):
        R, april = self.R, self.april

        class Overriding(R):
            pass
        return [('str subclass', tuple.__new__(R, (_Str(april),))),
                ('mutable list claiming str', tuple.__new__(R, (MutableList(list(april)),))),
                ('bytes', tuple.__new__(R, (april.encode(),))),
                ('bool', tuple.__new__(R, (True,))),
                ('unregistered', tuple.__new__(R, ('0' * 40,))),
                ('extra element', tuple.__new__(R, (april, True))),
                ('empty', tuple.__new__(R, ())),
                ('subclass', tuple.__new__(Overriding, (april,)))]

    def aux(self, value):
        return self.jax.tree_util.tree_structure(value).node_data()[1]

    def test_registered_rules_compare_and_hash_by_revision(self):
        a, a2, d = (self.p.pressure_ledger_rule(r) for r in (self.april, self.april, self.december))
        self.assertIs(a == a2, True)
        self.assertIs(a != a2, False)
        self.assertEqual(hash(a), hash(a2))
        self.assertIs(a == d, False)
        self.assertIs(a != d, True)
        self.assertEqual(tuple(a), (self.april,))

    def test_a_plain_tuple_neither_equals_nor_hashes_like_a_rule(self):
        rule = self.p.pressure_ledger_rule(self.april)
        plain = (self.april,)
        self.assertIs(rule == plain, False)
        self.assertIs(plain == rule, False)
        self.assertIs(rule != plain, True)
        self.assertNotEqual(hash(rule), hash(plain))
        self.assertNotIn(plain, {rule})
        self.assertNotIn(rule, {plain})

    def test_a_malformed_rule_is_refused_before_it_is_compared_or_hashed(self):
        rule = self.p.pressure_ledger_rule(self.april)
        for name, bad in self.malformed():
            with self.subTest(malformed=name):
                with self.assertRaises(self.refusal):
                    bad == rule
                with self.assertRaises(self.refusal):
                    hash(bad)
                if type(bad) is self.R:
                    with self.assertRaises(self.refusal):
                        rule == bad
                    with self.assertRaises(self.refusal):
                        rule != bad
                else:
                    self.assertIs(rule.__eq__(bad), False)

    def test_methods_never_dispatch_through_an_unvalidated_receiver(self):
        R, rule = self.R, self.p.pressure_ledger_rule(self.april)
        for name, receiver in (('plain tuple', (self.april,)), ('none', None), ('str', self.april)):
            with self.subTest(receiver=name):
                with self.assertRaises(self.refusal):
                    R.__eq__(receiver, rule)
                with self.assertRaises(self.refusal):
                    R.__ne__(receiver, rule)
                with self.assertRaises(self.refusal):
                    R.__hash__(receiver)

        class Answering(R):
            def __eq__(self, other):
                return True

            def __hash__(self):
                return hash(rule)
        sub = tuple.__new__(Answering, (self.april,))
        with self.assertRaises(self.refusal):
            R.__ne__(sub, rule)
        with self.assertRaises(self.refusal):
            R.__eq__(sub, rule)
        with self.assertRaises(self.refusal):
            R.__hash__(sub)
        self.assertIs(rule.__eq__(sub), False)
        self.assertIs(rule.__ne__(sub), True)
        with self.assertRaises(self.refusal):
            self.p.sleep_talk_caller_extra(sub)

    def test_a_derived_instance_is_refused_at_the_caching_boundary(self):
        rule = self.p.pressure_ledger_rule(self.april)
        for name, derived in (('replace', rule._replace(simulator_revision=_Str(self.april))),
                              ('replace unregistered', rule._replace(simulator_revision='0' * 40)),
                              ('make', self.R._make([_Str(self.april)]))):
            with self.subTest(derived=name):
                with self.assertRaises(self.refusal):
                    hash(derived)
                with self.assertRaises(self.refusal):
                    rule == derived
                with self.assertRaises(self.refusal):
                    self.jax.tree_util.tree_flatten(derived)
        self.assertIs(rule._replace(simulator_revision=self.december) == self.p.pressure_ledger_rule(self.december),
                      True)

    def test_the_pytree_aux_data_is_the_validated_rule(self):
        rule = self.p.pressure_ledger_rule(self.april)
        aux = self.aux(rule)
        self.assertIs(type(aux), self.R)
        self.assertIs(aux == self.p.pressure_ledger_rule(self.april), True)
        self.assertEqual(hash(aux), hash(self.p.pressure_ledger_rule(self.april)))
        self.assertIs(aux == self.aux(self.p.pressure_ledger_rule(self.december)), False)
        self.assertIs(aux == (self.april,), False)
        self.assertNotEqual(hash(aux), hash((self.april,)))
        self.assertEqual(self.jax.tree_util.tree_structure(rule),
                         self.jax.tree_util.tree_structure(self.p.pressure_ledger_rule(self.april)))
        self.assertNotEqual(self.jax.tree_util.tree_structure(rule), self.jax.tree_util.tree_structure((self.april,)))
        self.assertIs(self.jax.tree_util.tree_unflatten(self.jax.tree_util.tree_structure(rule), []) == rule, True)

    def test_a_malformed_rule_never_reaches_a_compile_key(self):
        for name, bad in self.malformed():
            if type(bad) is not self.R:
                continue
            with self.subTest(malformed=name):
                with self.assertRaises(self.refusal):
                    self.jax.tree_util.tree_flatten(bad)
                with self.assertRaises(self.refusal):
                    self.jax.tree_util.tree_structure((bad, 1))

    def test_jit_cache_keys_follow_the_registered_revision_only(self):
        jax = self.jax
        traces = []

        def body(rule, x):
            traces.append(tuple.__getitem__(rule, 0))
            return x + 1
        f = jax.jit(body)
        x = jax.numpy.int32(1)
        f(self.p.pressure_ledger_rule(self.april), x)
        f(self.p.pressure_ledger_rule(self.april), x)
        self.assertEqual(traces, [self.april])
        f(self.p.pressure_ledger_rule(self.december), x)
        self.assertEqual(traces, [self.april, self.december])
        for name, bad in self.malformed():
            if type(bad) is not self.R:
                continue
            with self.subTest(malformed=name):
                with self.assertRaises(self.refusal):
                    f(bad, x)
        self.assertEqual(traces, [self.april, self.december])

    def test_python_ledger_rule_rows_are_checked_by_identity(self):
        from pokezero import belief
        rows = belief._SIMULATOR_RULES
        self.assertIs(self.p._simulator_rule_rows(rows), rows)
        honest = rows[1]
        values = tuple(tuple.__iter__(honest))
        Rules = type(honest)

        class SubRules(Rules):
            pass
        bad_rows = [
            ('int for bool', tuple.__new__(Rules, (values[0], 1, values[2]))),
            ('int for second bool', tuple.__new__(Rules, (values[0], values[1], 1))),
            ('str subclass revision', tuple.__new__(Rules, (_Str(values[0]), values[1], values[2]))),
            ('list claiming bool', tuple.__new__(Rules, (values[0], MutableList(), values[2]))),
            ('extra element', tuple.__new__(Rules, values + (True,))),
            ('short', tuple.__new__(Rules, values[:2])),
            ('plain tuple', values),
            ('subclass', tuple.__new__(SubRules, values)),
        ]
        for name, row in bad_rows:
            with self.subTest(row=name):
                with self.assertRaises(ImportError):
                    self.p._simulator_rule_rows((rows[0], row))
        with self.assertRaises(ImportError):
            self.p._simulator_rule_rows(list(rows))
        with self.assertRaises(ImportError):
            self.p._simulator_rule_rows(MutableTuple(rows))


if __name__ == '__main__':
    unittest.main()
