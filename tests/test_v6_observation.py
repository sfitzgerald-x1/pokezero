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


def rows_for(n, start=9):
    """Decision addresses (stream, frame, owner) for n rows."""
    return np.array([[100, start + i, 0] for i in range(n)], np.int64)


ROWS2 = rows_for(2)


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
            self.assertSameBlocks(assembler.assemble(values, active, batch=2, rows=ROWS2)[:2], want, declaration.v6_digest)
            self.assertEqual(assembler.projectable, ref.projectable(declaration))

    def test_compiled_once_per_signature_and_reused(self):
        assembler = assembly().V6Assembler(catalogue())
        values = closed_values()
        active = np.ones((2, 12), bool)
        for _ in range(3):
            assembler.assemble(values, active, batch=2, rows=ROWS2)
        self.assertEqual(assembler.traces, 1)
        assembler.assemble({'self_reflect_turns': values['self_reflect_turns']}, batch=2, rows=ROWS2)
        self.assertEqual(assembler.traces, 2)   # another signature: a second trace
        assembler.assemble({'self_reflect_turns': np.array([5, 0], np.int32)}, batch=2, rows=ROWS2)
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
        self.assertRefuses(ValueError, assembly().RANGE_REFUSAL, assembler.assemble, {'self_reflect_turns': big}, batch=2, rows=ROWS2)
        self.assertRefuses(ValueError, '4294967297', assembler.assemble, {'self_reflect_turns': big}, batch=2, rows=ROWS2)
        self.assertEqual(assembler.traces, 0)
        for value in (np.array([2 ** 31, 0], np.int64), np.array([-2 ** 31 - 1, 0], np.int64),
                      np.array([2 ** 32, 0], np.uint64)):
            self.assertRefuses(ValueError, assembly().RANGE_REFUSAL, assembler.assemble, {'self_reflect_turns': value},
                               batch=2, rows=ROWS2)

    def test_integer_and_boolean_inputs_are_converted_exactly(self):
        assembler = assembly().V6Assembler(catalogue())
        want = ref.project({'self_reflect_turns': np.array([5, 2], np.int32), 'opp_set_hail': np.array([1, 0], np.int32)},
                           batch=2)
        for reflect, hail in ((np.array([5, 2], np.int64), np.array([True, False])),
                              (np.array([5, 2], np.uint8), np.array([1, 0], np.int16)),
                              ([5, 2], [True, False])):
            got = self.built(assembler.assemble, {'self_reflect_turns': reflect, 'opp_set_hail': hail}, batch=2, rows=ROWS2)
            self.assertSameBlocks(got[:2], want, (str(reflect), str(hail)))
        import jax.numpy as jnp
        got = assembler.assemble({'self_reflect_turns': jnp.array([5, 2]), 'opp_set_hail': jnp.array([1, 0])}, batch=2, rows=ROWS2)
        self.assertSameBlocks(got[:2], want, 'concrete jax arrays')
        prepared, _ = assembler.prepare_facts({'self_reflect_turns': np.array([5, 2], np.int64)})
        self.assertEqual(prepared['self_reflect_turns'].dtype, np.int32)
        extremes, _ = assembler.prepare_facts({'self_reflect_turns': np.array([2 ** 31 - 1, -2 ** 31], np.int64)})
        self.assertEqual(extremes['self_reflect_turns'].tolist(), [2 ** 31 - 1, -2 ** 31])
        blocks, bad, _ = assembler.assemble({'self_reflect_turns': np.array([2 ** 31 - 1, -2 ** 31], np.int64)},
                                            batch=2, rows=ROWS2)
        self.assertEqual(np.asarray(bad).tolist(), [True, True])   # in range for int32, out of range for the column

    def test_floats_and_other_kinds_are_refused(self):
        assembler = assembly().V6Assembler(catalogue())
        for value in (np.array([1.0, 2.0], np.float32), np.array([1.0, 2.0]), [1.0, 2.0], np.array([1 + 0j, 0j]),
                      np.array(['1', '2']), np.array([1, None], object)):
            self.assertRefuses(TypeError, assembly().TYPE_REFUSAL, assembler.assemble, {'self_reflect_turns': value},
                               batch=2, rows=ROWS2)
        self.assertRefuses(TypeError, 'the active mask is a bool array', assembler.assemble,
                           {'stockpile_count': np.zeros((2, 12), np.int32)}, np.ones((2, 12), np.int32), batch=2, rows=ROWS2)

    def test_traced_values_are_refused(self):
        import jax
        assembler = assembly().V6Assembler(catalogue())
        with self.assertRaises(TypeError) as caught:
            jax.jit(lambda f: assembler.assemble({'self_reflect_turns': f}, batch=2, rows=ROWS2))(np.array([1, 2], np.int32))
        self.assertIn(assembly().HOST_REFUSAL, str(caught.exception))
        with self.assertRaises(TypeError) as caught:
            jax.jit(lambda a: assembler.assemble({'stockpile_count': np.zeros((2, 12), np.int32)}, a, batch=2, rows=ROWS2))(
                np.ones((2, 12), bool))
        self.assertIn(assembly().HOST_REFUSAL, str(caught.exception))

    def test_one_fixed_declaration_per_run(self):
        assembler = assembly().V6Assembler(catalogue())
        values = closed_values()
        other = projector_tests.filled_declaration()
        with self.assertRaises(ValueError) as caught:
            assembler.assemble(values, np.ones((2, 12), bool), batch=2, rows=ROWS2, declaration=other)
        message = str(caught.exception)
        self.assertIn(assembly().OTHER_DECLARATION, message)
        self.assertIn(catalogue().v6_digest, message)
        self.assertIn(other.v6_digest, message)
        self.built(assembler.assemble, values, np.ones((2, 12), bool), batch=2, rows=ROWS2,
                   declaration=catalogue())   # control
        self.assertRefuses(ValueError, 'a V6Declaration is required', assembler.assemble, values, batch=2, rows=ROWS2,
                           declaration=v6.V0_CATALOGUE)
        self.assertRefuses(ValueError, 'a V6Declaration is required', assembly().V6Assembler, v6.V0_CATALOGUE)
        swapped = assembly().V6Assembler(catalogue())
        object.__setattr__(swapped, '_declaration', other)   # surgery: caught at the next call
        self.assertRefuses(ValueError, assembly().OTHER_DECLARATION, swapped.assemble, {}, batch=2, rows=ROWS2)

    def test_open_facts_and_unknown_keys(self):
        assembler = assembly().V6Assembler(catalogue())
        for fact in sorted(ref.open_facts()):
            value = projector_tests.VALUES[fact]
            self.assertRefuses(ValueError, ref.OPEN_REFUSAL, assembler.assemble, {fact: value}, np.ones((2, 12), bool),
                               batch=2, rows=ROWS2)
        prepared, _ = self.built(assembler.prepare_facts, {'toxic_stage': np.zeros(2, np.float64),
                                                            'self_reflect_turns': [1, 2]})
        self.assertEqual(sorted(prepared), ['self_reflect_turns'])   # an unknown key is dropped, never converted
        self.assertRefuses(ValueError, 'a positive batch size is required', assembler.assemble, {}, batch=0, rows=ROWS2)

    def test_rows_are_bound_by_identity_and_owned(self):
        assembler = assembly().V6Assembler(catalogue())
        rows = rows_for(2)
        out = assembler.assemble({'self_reflect_turns': np.array([5, 2], np.int32)}, batch=2, rows=rows)
        self.assertIsNot(out.rows, rows)
        self.assertFalse(out.rows.flags.writeable)
        rows[0, 1] = 777   # the caller's array changes; the returned rows do not
        self.assertEqual(out.rows.tolist(), rows_for(2).tolist())
        for wrong, message in ((rows_for(2).astype(np.int32), 'int32'), (rows_for(2).tolist(), 'list'),
                               (rows_for(3), '(3, 3)'), (rows_for(2)[:, :2].copy(), '(2, 2)'),
                               (np.array([[100, 9, 0], [100, 9, 0]], np.int64), 'a decision address repeats')):
            with self.subTest(message=message):
                self.assertRefuses(ValueError, assembly().ROWS_REFUSAL, assembler.assemble, {}, batch=2, rows=wrong)
        self.assertRefuses(ValueError, 'a decision address repeats', assembler.assemble, {}, batch=2,
                           rows=np.array([[100, 9, 0], [100, 9, 0]], np.int64))

    def test_prepared_inputs_are_fresh_copies(self):
        assembler = assembly().V6Assembler(catalogue())
        reflect = np.array([5, 2], np.int32)
        active = np.ones((2, 12), bool)
        prepared, mask = assembler.prepare_facts({'self_reflect_turns': reflect, 'stockpile_count':
                                                  np.zeros((2, 12), np.int32)}, active)
        self.assertFalse(np.shares_memory(prepared['self_reflect_turns'], reflect))
        self.assertFalse(np.shares_memory(mask, active))

    def test_missing_facts_are_zero(self):
        assembler = assembly().V6Assembler(catalogue())
        blocks, bad, _ = assembler.assemble({}, batch=3, rows=rows_for(3))
        self.assertEqual(sorted(blocks), sorted(CLOSED))
        self.assertFalse(any(np.asarray(v).any() for v in blocks.values()))
        self.assertFalse(np.asarray(bad).any())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FactSourceTests(projector_tests.RefusalAssertions, unittest.TestCase):
    def turns(self):
        # Absolute sides, (Reflect, Light Screen): row 0 has side 0 = (5, 2), side 1 = (3, 0); row 1 the reverse values.
        return np.array([[[5, 2], [3, 0]], [[1, 4], [0, 5]]], np.int32)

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
            facts = sources().facts_from({'screens': (turns, ROWS2)}, np.array([observer, observer], np.int32), ROWS2)
            self.assertEqual(sorted(facts), sorted(sources().SOURCES['screens'].facts))
            self.assertEqual((int(facts['self_reflect_turns'][0]), int(facts['self_light_screen_turns'][0])), own_row0)
            self.assertEqual((int(facts['opp_reflect_turns'][0]), int(facts['opp_light_screen_turns'][0])), opp_row0)
            for fact in facts.values():
                self.assertEqual(np.asarray(fact).dtype, np.int32)
        mixed = sources().facts_from({'screens': (turns, ROWS2)}, np.array([1, 0], np.int32), ROWS2)
        self.assertEqual([int(v) for v in mixed['self_reflect_turns']], [3, 1])
        self.assertEqual([int(v) for v in mixed['opp_light_screen_turns']], [2, 5])

    def test_screens_through_the_assembler_land_in_the_contract_columns(self):
        """Each screen fact lands in its side-timer column on the field token as count / 5 (the contract's divisor);
        Safeguard and Mist stay zero."""
        turns = self.turns()
        observers = np.array([0, 1], np.int32)
        facts = sources().facts_from({'screens': (turns, ROWS2)}, observers, ROWS2)
        blocks, bad, _ = assembly().V6Assembler(catalogue()).assemble({k: np.asarray(v) for k, v in facts.items()},
                                                                      batch=2, rows=ROWS2)
        self.assertFalse(np.asarray(bad).any())
        timers = np.asarray(blocks['state.side_timers.v1'])
        columns = v6.v0_catalogue_block('state.side_timers.v1').v6_columns
        q = ref.quotient_table()
        for row, observer in enumerate(observers):
            own, opp = turns[row, observer], turns[row, 1 - observer]
            expected = {'own_reflect_turns': own[0], 'own_light_screen_turns': own[1],
                        'opponent_reflect_turns': opp[0], 'opponent_light_screen_turns': opp[1]}
            for index, column in enumerate(columns):
                want = q[5, expected[column]] if column in expected else np.float32(0)
                self.assertEqual(timers[row, 0, index], want, (row, column))
            self.assertFalse(np.delete(timers[row], 0, axis=0).any())

    def test_an_invalid_observer_marks_the_row_bad(self):
        turns = self.turns()
        facts = sources().facts_from({'screens': (turns, ROWS2)}, np.array([0, 2], np.int32), ROWS2)
        self.assertEqual([int(v) for v in facts['self_reflect_turns']], [5, -1])
        blocks, bad, _ = assembly().V6Assembler(catalogue()).assemble({k: np.asarray(v) for k, v in facts.items()},
                                                                      batch=2, rows=ROWS2)
        self.assertEqual(np.asarray(bad).tolist(), [False, True])
        facts = sources().facts_from({'screens': (turns, ROWS2)}, np.array([-1, 1], np.int32), ROWS2)
        self.assertEqual([int(v) for v in facts['opp_light_screen_turns']], [-1, 4])   # row 1, observer 1: side 0

    def test_refusals(self):
        turns = self.turns()
        observers = np.array([0, 1], np.int32)
        for wrong in (turns.astype(np.int64), turns.astype(np.float32), turns.tolist()):
            self.assertRefuses(TypeError, sources().SOURCE_REFUSAL, sources().facts_from, {'screens': (wrong, ROWS2)},
                               observers, ROWS2)
        self.assertRefuses(ValueError, 'a per-side producer array is [B, 2, 2]', sources().facts_from,
                           {'screens': (turns[:, :1], ROWS2)}, observers, ROWS2)
        self.assertRefuses(ValueError, 'a per-side producer array is [B, 2, 2]', sources().facts_from,
                           {'screens': (np.zeros((2, 2, 4), np.int32), ROWS2)}, observers, ROWS2)
        self.assertRefuses(ValueError, 'one int32 observer side per row', sources().facts_from,
                           {'screens': (turns, ROWS2)}, np.array([0], np.int32), ROWS2)
        self.assertRefuses(ValueError, 'one int32 observer side per row', sources().facts_from,
                           {'screens': (turns, ROWS2)}, np.array([0.0, 1.0]), ROWS2)
        self.assertRefuses(ValueError, "no fact source named ['timers']", sources().facts_from,
                           {'timers': (turns, ROWS2)}, observers, ROWS2)

    def test_observer_sides_are_never_converted(self):
        """With x64 off, an int64 observer side of 4294967296 would wrap to 0 (a valid side); it is refused instead."""
        big = np.array([4294967296, 1], np.int64)
        self.assertRefuses(ValueError, 'one int32 observer side per row is required, got dtype int64',
                           sources().facts_from, {'screens': (self.turns(), ROWS2)}, big, ROWS2)
        self.assertRefuses(ValueError, 'one int32 observer side per row is required', sources().facts_from,
                           {'screens': (self.turns(), ROWS2)}, [0, 1], ROWS2)

    def test_rows_are_bound_by_identity(self):
        turns = self.turns()
        observers = np.array([0, 1], np.int32)
        other = rows_for(2, start=50)
        self.assertRefuses(ValueError, 'the rows of screens differ', sources().facts_from, {'screens': (turns, other)},
                           observers, ROWS2)
        swapped = ROWS2[::-1].copy()
        self.assertRefuses(ValueError, 'the rows of screens differ', sources().facts_from,
                           {'screens': (turns, swapped)}, observers, ROWS2)   # same rows, another order
        for wrong in (ROWS2.astype(np.int32), ROWS2.tolist(), ROWS2[:, :2].copy()):
            self.assertRefuses(ValueError, sources().ROWS_REFUSAL, sources().facts_from, {'screens': (turns, wrong)},
                               observers, ROWS2)
            self.assertRefuses(ValueError, sources().ROWS_REFUSAL, sources().facts_from, {'screens': (turns, ROWS2)},
                               observers, wrong)
        self.assertRefuses(ValueError, 'give screens as (array, rows)', sources().facts_from, {'screens': turns},
                           observers, ROWS2)
        self.built(sources().facts_from, {'screens': (turns, ROWS2.copy())}, observers, ROWS2)   # control: equal bytes

    def test_two_sources_emitting_one_fact_are_refused(self):
        from unittest import mock
        twin = sources().SOURCES['screens']._replace(name='twin')
        with mock.patch.object(sources(), 'SOURCES', {'screens': sources().SOURCES['screens'], 'twin': twin}):
            self.assertRefuses(ValueError, 'facts emitted by two sources', sources().facts_from,
                               {'screens': (self.turns(), ROWS2), 'twin': (self.turns(), ROWS2)},
                               np.array([0, 1], np.int32), ROWS2)

    def test_a_source_emitting_other_facts_than_declared_is_refused(self):
        from unittest import mock
        liar = sources().SOURCES['screens']._replace(facts=('self_reflect_turns', 'opp_reflect_turns'))
        with mock.patch.object(sources(), 'SOURCES', {'screens': liar}):
            self.assertRefuses(ValueError, 'fact source screens emitted', sources().facts_from,
                               {'screens': (self.turns(), ROWS2)}, np.array([0, 1], np.int32), ROWS2)


class SourceTests(unittest.TestCase):
    def test_nothing_imports_the_new_modules(self):
        hits = []
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in sorted((REPO / top).rglob('*.py')):
                if path.name in ('v6_observation.py', 'v6_fact_sources.py'):
                    continue
                for number, line in enumerate(path.read_text(errors='replace').splitlines(), 1):
                    if re.search(r'\bv6_observation\b|\bv6_fact_sources\b', line):
                        hits.append(f'{path.relative_to(REPO)}:{number}')
        self.assertEqual(hits, [])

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
                         {'__future__:annotations', 'jax', 'numpy', 'typing:NamedTuple', 'pokezero:v6_contract',
                          'pokezero:v6_state_projector',
                          '.:v6_state_projector'})
        self.assertEqual(imported('gpu_engine/v6_fact_sources.py'),
                         {'__future__:annotations', 'types:MappingProxyType', 'typing:Callable', 'typing:NamedTuple',
                          'jax.numpy', 'numpy'})


if __name__ == '__main__':
    unittest.main()
