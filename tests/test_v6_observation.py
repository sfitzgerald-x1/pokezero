"""Device assembly of the v6 STATE blocks (gpu_engine.v6_observation, W2a) and the fact sources that feed it
(gpu_engine.v6_fact_sources, W2b).

Oracles: the reference projector (pokezero.v6_state_projector) on the same int32 facts; the hand-written fact map of
tests/test_v6_state_projector.py (EXPECTED); the quotient table; and producer arrays written out here in #2094's
documented layout, int32 [B, 2, 2] = (absolute side, (Reflect, Light Screen)), turns remaining.
"""
import ast
import importlib.util
import re
import unittest
from pathlib import Path

import numpy as np

from pokezero import v6_contract as v6
from pokezero import v6_state_projector as ref
import test_v6_state_projector as projector_tests

HAS_JAX = importlib.util.find_spec('jax') is not None
REPO = Path(__file__).resolve().parent.parent
CLOSED = projector_tests.CLOSED


def catalogue():
    return v6.V6Declaration(v6.V0_CATALOGUE)


def assembly():
    from gpu_engine import v6_observation as module
    return module


def sources():
    from gpu_engine import v6_fact_sources as module
    return module


BIG = 2 ** 32 + 7   # stream and frame identifiers above 2**32: truncation through int32 would change them


def addresses(owners, stream=BIG, frame=BIG + 100):
    """Decision addresses (stream, frame, owner), one row per owner, with large identifiers."""
    return np.array([[stream + i, frame + i, owner] for i, owner in enumerate(owners)], np.int64)


MIXED = addresses((0, 1))          # mixed owners
OBSERVERS = np.array([0, 1], np.int32)


def closed_values():
    return {f: v for f, v in projector_tests.VALUES.items() if projector_tests.EXPECTED[f][0] in CLOSED}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AssemblerTests(projector_tests.RefusalAssertions, unittest.TestCase):
    def test_output_equals_the_reference_bitwise(self):
        for declaration, values in ((catalogue(), closed_values()),
                                    (projector_tests.filled_declaration(), projector_tests.VALUES)):
            assembler = assembly().V6Assembler(declaration)
            active = np.ones((2, 12), bool)
            active[1, 3] = False
            want = ref.project_declaration(declaration, values, active, batch=2)
            self.assertSameBlocks(assembler._assemble_unbound(values, active, batch=2)[:2], want, declaration.v6_digest)
            self.assertEqual(assembler.projectable, ref.projectable(declaration))

    def test_compiled_once_per_signature_and_reused(self):
        assembler = assembly().V6Assembler(catalogue())
        values = closed_values()
        active = np.ones((2, 12), bool)
        for _ in range(3):
            assembler._assemble_unbound(values, active, batch=2)
        self.assertEqual(assembler.traces, 1)
        assembler._assemble_unbound({'self_reflect_turns': values['self_reflect_turns']}, batch=2)
        self.assertEqual(assembler.traces, 2)   # another signature: a second trace
        assembler._assemble_unbound({'self_reflect_turns': np.array([5, 0], np.int32)}, batch=2)
        self.assertEqual(assembler.traces, 2)   # same signature, new values: no retrace

    def test_the_4294967297_case(self):
        """With x64 off, jax.jit wraps an int64 4294967297 to the count 1 before the projector sees it; the assembler
        refuses it on the host instead."""
        import jax
        from gpu_engine import v6_state_projector as device
        self.assertFalse(jax.config.read('jax_enable_x64'))
        big = np.array([4294967297, 2], np.int64)
        wrapped, bad = jax.jit(lambda f: device.project({'self_reflect_turns': f}, batch=2))(big)
        self.assertEqual(float(np.asarray(wrapped['state.side_timers.v1'])[0, 0, 0]), float(ref.quotient_table()[5, 1]))
        self.assertFalse(np.asarray(bad).any())   # the hazard: silently a legal count
        assembler = assembly().V6Assembler(catalogue())
        self.assertRefuses(ValueError, assembly().RANGE_REFUSAL, assembler._assemble_unbound, {'self_reflect_turns': big}, batch=2)
        self.assertRefuses(ValueError, '4294967297', assembler._assemble_unbound, {'self_reflect_turns': big}, batch=2)
        self.assertEqual(assembler.traces, 0)
        for value in (np.array([2 ** 31, 0], np.int64), np.array([-2 ** 31 - 1, 0], np.int64),
                      np.array([2 ** 32, 0], np.uint64)):
            self.assertRefuses(ValueError, assembly().RANGE_REFUSAL, assembler._assemble_unbound, {'self_reflect_turns': value},
                               batch=2)

    def test_integer_and_boolean_inputs_are_converted_exactly(self):
        assembler = assembly().V6Assembler(catalogue())
        want = ref.project({'self_reflect_turns': np.array([5, 2], np.int32), 'opp_set_hail': np.array([1, 0], np.int32)},
                           batch=2)
        for reflect, hail in ((np.array([5, 2], np.int64), np.array([True, False])),
                              (np.array([5, 2], np.uint8), np.array([1, 0], np.int16)),
                              ([5, 2], [True, False])):
            got = self.built(assembler._assemble_unbound, {'self_reflect_turns': reflect, 'opp_set_hail': hail}, batch=2)
            self.assertSameBlocks(got[:2], want, (str(reflect), str(hail)))
        import jax.numpy as jnp
        got = assembler._assemble_unbound({'self_reflect_turns': jnp.array([5, 2]), 'opp_set_hail': jnp.array([1, 0])}, batch=2)
        self.assertSameBlocks(got[:2], want, 'concrete jax arrays')
        prepared, _ = assembler._prepare_unbound_facts({'self_reflect_turns': np.array([5, 2], np.int64)}, batch=2)
        self.assertEqual(prepared['self_reflect_turns'].dtype, np.int32)
        extremes, _ = assembler._prepare_unbound_facts({'self_reflect_turns': np.array([2 ** 31 - 1, -2 ** 31], np.int64)},
                                                       batch=2)
        self.assertEqual(extremes['self_reflect_turns'].tolist(), [2 ** 31 - 1, -2 ** 31])
        blocks, bad = assembler._assemble_unbound({'self_reflect_turns': np.array([2 ** 31 - 1, -2 ** 31], np.int64)},
                                                  batch=2)
        self.assertEqual(np.asarray(bad).tolist(), [True, True])   # in range for int32, out of range for the column

    def test_floats_and_other_kinds_are_refused(self):
        assembler = assembly().V6Assembler(catalogue())
        for value in (np.array([1.0, 2.0], np.float32), np.array([1.0, 2.0]), [1.0, 2.0], np.array([1 + 0j, 0j]),
                      np.array(['1', '2']), np.array([1, None], object)):
            self.assertRefuses(TypeError, assembly().TYPE_REFUSAL, assembler._assemble_unbound, {'self_reflect_turns': value},
                               batch=2)
        self.assertRefuses(TypeError, 'the active mask is a bool array', assembler._assemble_unbound,
                           {'stockpile_count': np.zeros((2, 12), np.int32)}, np.ones((2, 12), np.int32), batch=2)

    def test_traced_values_are_refused(self):
        import jax
        assembler = assembly().V6Assembler(catalogue())
        with self.assertRaises(TypeError) as caught:
            jax.jit(lambda f: assembler._assemble_unbound({'self_reflect_turns': f}, batch=2))(np.array([1, 2], np.int32))
        self.assertIn(assembly().HOST_REFUSAL, str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            jax.jit(lambda a: assembler._assemble_unbound({'stockpile_count': np.zeros((2, 12), np.int32)}, a, batch=2))(
                np.ones((2, 12), bool))
        self.assertIn(assembly().HOST_REFUSAL, str(caught.exception))

    def test_one_fixed_declaration_per_run(self):
        assembler = assembly().V6Assembler(catalogue())
        values = closed_values()
        other = projector_tests.reopened_declaration()   # another declaration (the catalogue's STATE blocks are filled)
        with self.assertRaises(ValueError) as caught:
            assembler._assemble_unbound(values, np.ones((2, 12), bool), batch=2, declaration=other)
        message = str(caught.exception)
        self.assertIn(assembly().OTHER_DECLARATION, message)
        self.assertIn(catalogue().v6_digest, message)
        self.assertIn(other.v6_digest, message)
        self.built(assembler._assemble_unbound, values, np.ones((2, 12), bool), batch=2,
                   declaration=catalogue())   # control
        self.assertRefuses(ValueError, 'a V6Declaration is required', assembler._assemble_unbound, values, batch=2,
                           declaration=v6.V0_CATALOGUE)
        self.assertRefuses(ValueError, 'a V6Declaration is required', assembly().V6Assembler, v6.V0_CATALOGUE)
        swapped = assembly().V6Assembler(catalogue())
        object.__setattr__(swapped, '_declaration', other)   # surgery: caught at the next call
        self.assertRefuses(ValueError, assembly().OTHER_DECLARATION, swapped._assemble_unbound, {}, batch=2)

    def test_open_facts_and_unknown_keys(self):
        # Every catalogue STATE block is closed; the refusal is shown on a declaration that reopens the duration blocks.
        self.assertEqual(ref.open_facts(), frozenset())
        reopened = projector_tests.reopened_declaration()
        self.assertEqual(len(ref.open_facts(reopened)), 7)
        refusing = assembly().V6Assembler(reopened)
        for fact in sorted(ref.open_facts(reopened)):
            value = projector_tests.VALUES[fact]
            self.assertRefuses(ValueError, ref.OPEN_REFUSAL, refusing._assemble_unbound, {fact: value}, np.ones((2, 12), bool),
                               batch=2)
        assembler = assembly().V6Assembler(catalogue())
        prepared, _ = self.built(assembler._prepare_unbound_facts, {'toxic_stage': np.zeros(2, np.float64),
                                                                    'self_reflect_turns': [1, 2]}, batch=2)
        self.assertEqual(sorted(prepared), ['self_reflect_turns'])   # an unknown key is dropped, never converted
        self.assertRefuses(ValueError, 'a positive batch size is required', assembler._assemble_unbound, {}, batch=0)

    def test_prepared_inputs_are_fresh_copies(self):
        assembler = assembly().V6Assembler(catalogue())
        reflect = np.array([5, 2], np.int32)
        active = np.ones((2, 12), bool)
        prepared, mask = assembler._prepare_unbound_facts({'self_reflect_turns': reflect, 'stockpile_count':
                                                          np.zeros((2, 12), np.int32)}, active, batch=2)
        self.assertFalse(np.shares_memory(prepared['self_reflect_turns'], reflect))
        self.assertFalse(np.shares_memory(mask, active))

    def test_a_given_mask_is_checked_whether_or_not_a_pokemon_fact_reads_it(self):
        assembler = assembly().V6Assembler(catalogue())
        screens = {'self_reflect_turns': np.array([5, 2], np.int32)}
        for mask, shown in ((True, 'bool ()'), (np.ones((1, 5), bool), 'bool (1, 5)'), (np.ones((2, 11), bool), '(2, 11)'),
                            (np.ones((2, 12), np.int32), 'int32')):
            with self.subTest(mask=shown):
                self.assertRefuses(TypeError, assembly().MASK_REFUSAL, assembler._assemble_unbound, screens, mask,
                                   batch=2)
        self.built(assembler._assemble_unbound, screens, np.ones((2, 12), bool), batch=2)   # control

    def test_the_optional_declaration_is_revalidated_before_its_digest_is_compared(self):
        """The catalogue's blocks over another v5 base: refused by the contract, never compared as if it were the
        catalogue."""
        assembler = assembly().V6Assembler(catalogue())
        other_base = catalogue().v6_base.replace(catalogue().v6_payload()['base']['contract_descriptor_sha256'], 'f' * 64)
        forged = v6.V6Declaration(catalogue().v6_blocks, other_base)
        self.assertTrue(forged.v6_same_blocks(catalogue()))
        for call in (lambda: assembler._assemble_unbound({}, batch=2, declaration=forged),
                     lambda: assembler.assemble({}, OBSERVERS, MIXED, batch=2, declaration=forged)):
            with self.assertRaises(ValueError) as caught:
                call()
            self.assertNotIn(assembly().OTHER_DECLARATION, str(caught.exception))
        self.built(assembler._assemble_unbound, {}, batch=2, declaration=catalogue())   # control

    def test_batch_is_an_exact_int_everywhere(self):
        assembler = assembly().V6Assembler(catalogue())
        for batch in (2.0, True, np.int64(2), 0, -1):
            with self.subTest(batch=repr(batch)):
                self.assertRefuses(ValueError, 'a positive batch size is required', assembly().checked_addresses, MIXED,
                                   batch)
                self.assertRefuses(ValueError, 'a positive batch size is required', assembler.assemble, {}, OBSERVERS,
                                   MIXED, batch=batch)
                self.assertRefuses(ValueError, 'a positive batch size is required', assembler._assemble_unbound, {},
                                   batch=batch)

    def test_missing_facts_are_zero(self):
        assembler = assembly().V6Assembler(catalogue())
        blocks, bad = assembler._assemble_unbound({}, batch=3)
        self.assertEqual(sorted(blocks), sorted(CLOSED))
        self.assertFalse(any(np.asarray(v).any() for v in blocks.values()))
        self.assertFalse(np.asarray(bad).any())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FactSourceTests(projector_tests.RefusalAssertions, unittest.TestCase):
    """The screens source through the one public operation, and its arithmetic through the private unbound reader."""

    def turns(self):
        # Absolute sides, (Reflect, Light Screen): row 0 has side 0 = (5, 2), side 1 = (3, 0); row 1 the reverse values.
        return np.array([[[5, 2], [3, 0]], [[1, 4], [0, 5]]], np.int32)

    def unbound(self, turns, observers):
        return sources()._unbound_source_facts({'screens': turns}, observers)

    def assembled(self, turns=None, owners=(0, 1)):
        turns = self.turns() if turns is None else turns
        return assembly().V6Assembler(catalogue()).assemble({'screens': turns}, np.array(owners, np.int32),
                                                             addresses(owners), batch=len(owners))

    def expected_timers(self, turns, owners):
        q = ref.quotient_table()
        columns = v6.v0_catalogue_block('state.side_timers.v1').v6_columns
        out = np.zeros((len(owners), 29, len(columns)), np.float32)
        for row, observer in enumerate(owners):
            own, opp = turns[row, observer], turns[row, 1 - observer]
            values = {'own_reflect_turns': own[0], 'own_light_screen_turns': own[1],
                      'opponent_reflect_turns': opp[0], 'opponent_light_screen_turns': opp[1]}
            for index, column in enumerate(columns):
                out[row, 0, index] = q[5, values[column]] if column in values else np.float32(0)
        return out

    def test_every_source_emits_known_distinct_facts(self):
        known = {fact for facts in ref.FACTS.values() for _, fact, _ in facts}
        seen = set()
        for name, source in sources().SOURCES.items():
            self.assertEqual(name, source.name)
            self.assertTrue(set(source.facts) <= known, source.facts)
            self.assertFalse(set(source.facts) & seen)
            seen |= set(source.facts)
            for fact in source.facts:
                self.assertIn(projector_tests.EXPECTED[fact][3], (projector_tests.OWN, projector_tests.OPPONENT))
        self.assertEqual(sources().sourced_facts(), frozenset(seen))

    def test_screens_facts_are_observer_relative(self):
        turns = self.turns()
        for observer, own_row0, opp_row0 in ((0, (5, 2), (3, 0)), (1, (3, 0), (5, 2))):
            facts = self.unbound(turns, np.array([observer, observer], np.int32))
            self.assertEqual(sorted(facts), sorted(sources().SOURCES['screens'].facts))
            self.assertEqual((int(facts['self_reflect_turns'][0]), int(facts['self_light_screen_turns'][0])), own_row0)
            self.assertEqual((int(facts['opp_reflect_turns'][0]), int(facts['opp_light_screen_turns'][0])), opp_row0)
            for fact in facts.values():
                self.assertIs(type(fact), np.ndarray)
                self.assertEqual(fact.dtype, np.int32)
        mixed = self.unbound(turns, np.array([1, 0], np.int32))
        self.assertEqual([int(v) for v in mixed['self_reflect_turns']], [3, 1])
        self.assertEqual([int(v) for v in mixed['opp_light_screen_turns']], [2, 5])
        invalid = self.unbound(turns, np.array([0, 2], np.int32))   # the unbound reader marks it; assemble refuses it
        self.assertEqual([int(v) for v in invalid['self_reflect_turns']], [5, -1])
        for wrong in (turns.astype(np.int64), turns.astype(np.float32), turns.tolist()):   # the source itself never converts
            self.assertRefuses(TypeError, sources().SOURCE_REFUSAL, self.unbound, wrong, np.array([0, 1], np.int32))
        self.assertRefuses(ValueError, 'one int32 observer side per row', self.unbound, turns,
                           np.array([0, 1], np.int64))

    def test_screens_through_the_one_operation_land_in_the_contract_columns(self):
        """Each screen fact lands in its side-timer column on the field token as count / 5 (the contract's divisor);
        Safeguard and Mist stay zero. Mixed owners, large identifiers."""
        turns = self.turns()
        out = self.assembled(turns, (0, 1))
        self.assertFalse(np.asarray(out.bad).any())
        np.testing.assert_array_equal(np.asarray(out.blocks['state.side_timers.v1']), self.expected_timers(turns, (0, 1)))
        self.assertEqual(out.addresses.tolist(), addresses((0, 1)).tolist())

    def test_team_guards_fill_the_other_four_side_timers(self):
        """Safeguard and Mist, (3, 1) on side 0 and (0, 5) on side 1, seen by each side."""
        guards = np.array([[[3, 1], [0, 5]]] * 2, np.int32)
        out = assembly().V6Assembler(catalogue()).assemble({'team_guards': guards}, OBSERVERS, MIXED, batch=2)
        columns = v6.v0_catalogue_block('state.side_timers.v1').v6_columns
        timers, q = np.asarray(out.blocks['state.side_timers.v1']), ref.quotient_table()
        for row, (own, opponent) in enumerate((((3, 1), (0, 5)), ((0, 5), (3, 1)))):
            want = dict(own_safeguard_turns=own[0], own_mist_turns=own[1], opponent_safeguard_turns=opponent[0],
                        opponent_mist_turns=opponent[1])
            self.assertLessEqual(set(want), set(columns))
            for index, column in enumerate(columns):
                self.assertEqual(timers[row, 0, index], q[5, want.get(column, 0)], column)

    def test_a_fact_written_by_another_component_is_refused_not_dropped(self):
        assembler = assembly().V6Assembler(catalogue())
        given = {'opponent_disabled_move': np.zeros((2, 12), np.int32)}
        self.assertRefuses(ValueError, ref.ELSEWHERE_REFUSAL, assembler._assemble_unbound, given, batch=2)

    def test_two_decisions_that_differ_only_by_owner(self):
        """The same stream and frame seen by both players: each row's facts are its own owner's view."""
        turns = np.array([[[5, 2], [3, 0]], [[5, 2], [3, 0]]], np.int32)   # one battle state, both rows
        both = np.array([[BIG, BIG + 1, 0], [BIG, BIG + 1, 1]], np.int64)
        out = assembly().V6Assembler(catalogue()).assemble({'screens': turns}, OBSERVERS, both, batch=2)
        timers = np.asarray(out.blocks['state.side_timers.v1'])
        np.testing.assert_array_equal(timers, self.expected_timers(turns, (0, 1)))
        self.assertFalse(np.array_equal(timers[0], timers[1]))   # own and opponent exchanged between the two views
        self.assertEqual(out.addresses.tolist(), both.tolist())

    def test_the_observer_is_bound_to_the_address_owner(self):
        assembler = assembly().V6Assembler(catalogue())
        for observers in ((1, 0), (0, 0), (1, 1), (0, 2), (-1, 1)):
            with self.subTest(observers=observers):
                self.assertRefuses(ValueError, assembly().OBSERVER_REFUSAL, assembler.assemble,
                                   {'screens': self.turns()}, np.array(observers, np.int32), MIXED, batch=2)

    def test_the_one_address_validator(self):
        assembler = assembly().V6Assembler(catalogue())
        turns = {'screens': self.turns()}
        good = addresses((0, 1))
        cases = (
            (good.astype(np.int32), 'int32'), (good.tolist(), 'list'), (good.astype('>i8'), '>i8'),
            (addresses((0, 1, 0)), '(3, 3)'), (good[:, :2].copy(), '(2, 2)'),
            (np.array([[-1, 5, 0], [3, 5, 1]], np.int64), 'negative stream'),
            (np.array([[1, -5, 0], [3, 5, 1]], np.int64), 'negative frame'),
            (np.array([[1, 5, 2], [3, 5, 1]], np.int64), 'owner 2'), (np.array([[1, 5, 0], [3, 5, 3]], np.int64), 'owner 3'),
            (np.array([[1, 5, 1], [1, 5, 1]], np.int64), 'repeats'))
        for wrong, message in cases:
            with self.subTest(message=message):
                self.assertRefuses(ValueError, assembly().ADDRESS_REFUSAL, assembler.assemble, turns, OBSERVERS, wrong,
                                   batch=2)
                self.assertRefuses(ValueError, assembly().ADDRESS_REFUSAL, assembly().checked_addresses, wrong, 2)
        self.built(assembler.assemble, turns, OBSERVERS, good, batch=2)   # control

    def test_counts_must_agree(self):
        """Producer rows, observer count and address count must all equal the batch."""
        assembler = assembly().V6Assembler(catalogue())
        three = np.concatenate([self.turns(), self.turns()[:1]])
        self.assertRefuses(ValueError, assembly().INPUT_REFUSAL, assembler.assemble, {'screens': three}, OBSERVERS,
                           MIXED, batch=2)
        self.assertRefuses(ValueError, assembly().INPUT_REFUSAL, assembler.assemble, {'screens': self.turns()[:1]},
                           OBSERVERS, MIXED, batch=2)
        self.assertRefuses(ValueError, assembly().INPUT_REFUSAL, assembler.assemble, {'screens': self.turns()},
                           np.array([0, 1, 0], np.int32), MIXED, batch=2)
        self.assertRefuses(ValueError, assembly().ADDRESS_REFUSAL, assembler.assemble, {'screens': self.turns()},
                           OBSERVERS, MIXED[:1].copy(), batch=2)
        self.assertRefuses(ValueError, assembly().ADDRESS_REFUSAL, assembler.assemble, {'screens': self.turns()},
                           OBSERVERS, np.zeros((0, 3), np.int64), batch=2)

    def test_inputs_are_never_converted(self):
        """With x64 off, an int64 observer of 4294967296 or count of 4294967297 would wrap to a valid 0 or 1."""
        assembler = assembly().V6Assembler(catalogue())
        turns = self.turns()
        for wrong in (turns.astype(np.int64), turns.astype(np.float32), turns.astype('>i4'), turns.tolist()):
            self.assertRefuses(TypeError, assembly().INPUT_REFUSAL, assembler.assemble, {'screens': wrong}, OBSERVERS,
                               MIXED, batch=2)
        for wrong in (np.array([4294967296, 1], np.int64), np.array([0.0, 1.0]), [0, 1]):
            self.assertRefuses(TypeError, assembly().INPUT_REFUSAL, assembler.assemble, {'screens': turns}, wrong,
                               MIXED, batch=2)
        self.assertRefuses(ValueError, "no fact source named ['timers']", assembler.assemble, {'timers': turns},
                           OBSERVERS, MIXED, batch=2)
        self.assertRefuses(TypeError, assembly().INPUT_REFUSAL, assembler.assemble, [('screens', turns)], OBSERVERS,
                           MIXED, batch=2)

    def test_admission_is_host_only(self):
        """The reviewer's case: a jitted wrapper around the public operation with int64 4294967297 / 4294967296 inputs
        would see them wrapped to 1 / 0. Traced producers and observers are refused before any device operation."""
        import jax
        import jax.numpy as jnp
        assembler = assembly().V6Assembler(catalogue())
        wide = self.turns().astype(np.int64)
        wide[0, 0, 0] = 4294967297
        sides = np.array([4294967296, 1], np.int64)
        with self.assertRaises(TypeError) as caught:
            jax.jit(lambda data, s: assembler.assemble({'screens': data}, s, MIXED, batch=2))(wide, sides)
        self.assertIn(assembly().HOST_REFUSAL, str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            jax.jit(lambda s: assembler.assemble({'screens': self.turns()}, s, MIXED, batch=2))(OBSERVERS)
        self.assertIn(assembly().HOST_REFUSAL, str(caught.exception))
        self.assertEqual(assembler.traces, 0)
        # A concrete int32 device array is admitted: the documented provenance limit.
        out = assembler.assemble({'screens': jnp.asarray(self.turns())}, jnp.asarray(OBSERVERS), MIXED, batch=2)
        np.testing.assert_array_equal(np.asarray(out.blocks['state.side_timers.v1']),
                                      self.expected_timers(self.turns(), (0, 1)))

    def test_the_result_is_frozen(self):
        """The reviewer's cases: setflags(write=True) and a stride change on a returned header change nothing held;
        the block mapping is read-only; the result's attributes cannot be replaced."""
        import warnings
        out = self.assembled()
        header = out.addresses
        self.assertFalse(header.flags.writeable)
        with self.assertRaises(ValueError):
            header.setflags(write=True)
        with self.assertRaises(ValueError):
            header[0, 0] = 5
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            header.strides = (0, 8)
        self.assertEqual(header.tolist()[1], header.tolist()[0])   # this header now repeats a row ...
        self.assertEqual(out.addresses.tolist(), addresses((0, 1)).tolist())   # ... the next one does not
        another = out.addresses
        another.shape = (6,)
        self.assertEqual(out.addresses.shape, (2, 3))
        with self.assertRaises(TypeError):
            out.blocks['state.side_timers.v1'] = None
        with self.assertRaises(TypeError):
            del out.blocks['state.hail.v1']
        for name in ('blocks', 'bad', 'addresses', '_addresses'):
            with self.assertRaises(AttributeError):
                setattr(out, name, None)

    def test_the_result_owns_its_inputs(self):
        turns, sides, rows = self.turns(), OBSERVERS.copy(), addresses((0, 1))
        out = assembly().V6Assembler(catalogue()).assemble({'screens': turns}, sides, rows, batch=2)
        before = np.asarray(out.blocks['state.side_timers.v1']).copy()
        turns[:] = 0
        sides[:] = 1
        rows[:, 0] = 1
        self.assertEqual(out.addresses.tolist(), addresses((0, 1)).tolist())
        np.testing.assert_array_equal(np.asarray(out.blocks['state.side_timers.v1']), before)

    def test_large_identifiers_and_mixed_owners_are_kept_exactly(self):
        """The reviewer's two surviving mutations: a stream truncated through int32, and every owner replaced by 0."""
        rows = np.array([[2 ** 40 + 3, 2 ** 33 + 1, 1], [2 ** 40 + 3, 2 ** 33 + 2, 0], [5, 2 ** 35, 1]], np.int64)
        turns = np.concatenate([self.turns(), self.turns()[:1]])
        out = self.built(assembly().V6Assembler(catalogue()).assemble, {'screens': turns}, rows[:, 2].astype(np.int32),
                         rows, batch=3)
        self.assertEqual(out.addresses.tolist(), rows.tolist())
        self.assertEqual(out.addresses[:, 2].tolist(), [1, 0, 1])
        self.assertEqual(out.addresses.dtype, np.int64)

    def test_the_result_is_built_only_by_the_assembler(self):
        """The reviewer's cases: a result built publicly over a bytearray (which could then be changed), and a result
        built publicly with substituted addresses, are both refused."""
        out = self.assembled()
        buffer = bytearray(addresses((0, 1)).tobytes())
        self.assertRefuses(TypeError, assembly().RESULT_REFUSAL, assembly().Assembled, dict(out.blocks), out.bad,
                           buffer, 2)
        substituted = addresses((1, 0)).tobytes()
        self.assertRefuses(TypeError, assembly().RESULT_REFUSAL, assembly().Assembled, dict(out.blocks), out.bad,
                           substituted, 2)
        self.assertRefuses(TypeError, assembly().RESULT_REFUSAL, assembly().Assembled)
        self.assertIs(type(out), assembly().Assembled)   # control: the assembler builds one

    def test_the_active_mask_is_admitted_by_exact_type(self):
        import jax.numpy as jnp

        class ArrayLike:
            def __array__(self, dtype=None, copy=None):
                return np.ones((2, 12), bool)
        assembler = assembly().V6Assembler(catalogue())
        turns = {'screens': self.turns()}
        good = np.ones((2, 12), bool)
        other_bytes = np.frombuffer(bytes([2] * 24), bool).reshape(2, 12)
        for label, mask in (('nested list', good.tolist()), ('masked array', np.ma.masked_array(good)),
                            ('__array__ object', ArrayLike()), ('bool bytes 2', other_bytes),
                            ('int32', good.astype(np.int32)), ('shape (2, 11)', np.ones((2, 11), bool))):
            with self.subTest(mask=label):
                self.assertRefuses(TypeError, assembly().MASK_REFUSAL, assembler.assemble, turns, OBSERVERS, MIXED,
                                   mask, batch=2)
        for label, mask in (('numpy bool', good), ('device bool', jnp.asarray(good))):
            with self.subTest(mask=label):
                self.built(assembler.assemble, turns, OBSERVERS, MIXED, mask, batch=2)

    def test_negative_identifiers_are_refused_on_every_row(self):
        assembler = assembly().V6Assembler(catalogue())
        for label, row in (('negative stream', [-1, BIG, 1]), ('negative frame', [BIG, -1, 1])):
            rows = np.array([[BIG + 5, BIG + 6, 0], row], np.int64)
            with self.subTest(case=label):
                self.assertRefuses(ValueError, assembly().ADDRESS_REFUSAL, assembler.assemble, {'screens': self.turns()},
                                   OBSERVERS, rows, batch=2)
                self.assertRefuses(ValueError, assembly().ADDRESS_REFUSAL, assembly().checked_addresses, rows, 2)

    def test_same_owner_rows_keep_their_order_and_values(self):
        """Three decisions of the same owner with distinct streams, frames and screen values: row i of the result
        carries address i and producer row i (positional; W5 must supply aligned rows)."""
        rows = np.array([[BIG + 11, BIG + 21, 0], [BIG + 12, BIG + 22, 0], [5, 2 ** 35, 0]], np.int64)
        turns = np.array([[[1, 0], [0, 0]], [[2, 0], [0, 0]], [[3, 0], [0, 0]]], np.int32)   # own Reflect 1, 2, 3
        out = self.built(assembly().V6Assembler(catalogue()).assemble, {'screens': turns}, np.zeros(3, np.int32), rows,
                         batch=3)
        timers = np.asarray(out.blocks['state.side_timers.v1'])
        column = v6.v0_catalogue_block('state.side_timers.v1').v6_columns.index('own_reflect_turns')
        q = ref.quotient_table()
        for i in range(3):
            self.assertEqual(out.addresses[i].tolist(), rows[i].tolist())
            self.assertEqual(timers[i, 0, column], q[5, i + 1])
        swapped = rows[[1, 0, 2]].copy()   # the documented limit: exchanged addresses of the same owner pass here
        again = self.built(assembly().V6Assembler(catalogue()).assemble, {'screens': turns}, np.zeros(3, np.int32),
                           swapped, batch=3)
        self.assertEqual(again.addresses.tolist(), swapped.tolist())

    def test_two_sources_emitting_one_fact_are_refused(self):
        from unittest import mock
        twin = sources().SOURCES['screens']._replace(name='twin')
        with mock.patch.object(sources(), 'SOURCES', {'screens': sources().SOURCES['screens'], 'twin': twin}):
            self.assertRefuses(ValueError, 'facts emitted by two sources', assembly().V6Assembler(catalogue()).assemble,
                               {'screens': self.turns(), 'twin': self.turns()}, OBSERVERS, MIXED, batch=2)

    def test_a_source_emitting_other_facts_than_declared_is_refused(self):
        from unittest import mock
        liar = sources().SOURCES['screens']._replace(facts=('self_reflect_turns', 'opp_reflect_turns'))
        with mock.patch.object(sources(), 'SOURCES', {'screens': liar}):
            self.assertRefuses(ValueError, 'fact source screens emitted', assembly().V6Assembler(catalogue()).assemble,
                               {'screens': self.turns()}, OBSERVERS, MIXED, batch=2)

    def test_the_fact_level_paths_are_private_and_unbound(self):
        """The public surface: the assembler's assemble, digest and projectable; the result's four read-only
        properties; in the sources, the descriptive table and its record type. Every fact-level path is private."""
        module = sources()
        defined = {n for n, v in vars(module).items()
                   if not n.startswith('_') and callable(v) and getattr(v, '__module__', None) == module.__name__}
        self.assertEqual(defined, {'FactSource', 'sourced_facts'})
        for name in ('facts_from', 'observer_relative', 'screen_facts'):
            self.assertNotIn(name, dir(sources()))
        for name in ('_unbound_source_facts', '_observer_relative', '_screen_facts'):
            self.assertIn(name, dir(sources()))
        self.assertEqual({n for n in dir(assembly().Assembled) if not n.startswith('_')},
                         {'addresses', 'bad', 'batch', 'blocks'})
        public = {n for n in dir(assembly().V6Assembler) if not n.startswith('_')}
        self.assertEqual(public, {'assemble', 'digest', 'projectable'})
        private_fact_paths = {n for n in dir(assembly().V6Assembler) if n.startswith('_') and not n.startswith('__')
                              and ('fact' in n or 'assemble' in n)}
        self.assertEqual(private_fact_paths, {'_assemble_unbound', '_prepare_unbound_facts'})


class SourceTests(unittest.TestCase):
    # NAMED ALLOWANCE, accepted BY NAME. Key: (file, the hit line's exact stripped text), never a line number. Value:
    # (kind, hits with this text in that file, one-line reason). Any other hit fails, and so does an unused allowance.
    ALLOWED = {
        ('gpu_engine/mechanic_proof_verify.py', "'gpu_engine/v6_observation.py',"):
            ('path string', 1, "SOURCE_CLOSURE_FILES entry: the verifier hashes this module's bytes; a str in a tuple, never an import"),
    }

    def test_nothing_imports_the_new_modules(self):
        hits, used = [], {}
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name in ('v6_observation.py', 'v6_fact_sources.py', 'v6_collection.py'):   # the v6 collector
                    continue
                for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
                    if re.search(r'\bv6_observation\b|\bv6_fact_sources\b', line):
                        entry = (path.relative_to(REPO).as_posix(), line.strip())
                        if entry in self.ALLOWED:
                            used[entry] = used.get(entry, 0) + 1
                        else:
                            hits.append(f'{path.relative_to(REPO)}:{number}')
        self.assertEqual(hits, [])
        # the allowance is used, exactly as often as it says: a stale or miscounted allowance fails
        self.assertEqual(used, {entry: uses for entry, (kind, uses, reason) in self.ALLOWED.items()})

    def test_imports(self):
        def imported(path):
            names = set()
            for node in ast.walk(ast.parse((REPO / path).read_text())):
                if isinstance(node, ast.Import):
                    names.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.update(('.' * node.level) + (node.module or '') + ':' + a.name for a in node.names)
            return names
        self.assertEqual(imported('gpu_engine/v6_observation.py'),
                         {'__future__:annotations', 'jax', 'numpy', 'types:MappingProxyType', 'pokezero:v6_contract',
                          'pokezero:v6_state_projector', '.:v6_fact_sources', '.:v6_state_projector'})
        self.assertEqual(imported('gpu_engine/v6_fact_sources.py'),
                         {'__future__:annotations', 'types:MappingProxyType', 'typing:Callable', 'typing:NamedTuple',
                          'numpy'})


if __name__ == '__main__':
    unittest.main()
