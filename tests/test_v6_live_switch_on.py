"""The v6 live switch-on: the filled catalogue, every block writer, the W5 admission gate, and the v6 model, training and
collection entry points.

Oracles: expected values written out here or computed by plain Python loops; the reference STATE projector; the v5 Torch
and JAX models for the zero-weight identity; and the Torch v6 model for the JAX one at non-zero weights. The vocabulary is
synthetic (the committed extension groups over 128 base rows), so only ``RealVocabularyTests`` needs Showdown. Its base
is not the registered v4 one, so ``setUpModule`` replaces the DECLARED base identity by this vocabulary's; the comparison
itself is the code under test, and ``RealVocabularyTests`` puts the real declaration back. ``bag.overflow.v1`` is not
admitted: the tests of its forward and writer paths admit it with ``allow_bag``, a test-only change of the gate's table.
``RealObservationTests`` feeds the collector from the real retained public encoder.
"""
import copy
from dataclasses import replace
import functools
import importlib
import importlib.util
import io
import pickle
import random
import tempfile
import threading
import unittest
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest import mock

import numpy as np

from pokezero import showdown, v5_contract, v5_data
from pokezero import (v6_admission as gate, v6_bags, v6_catalogue, v6_contract as v6, v6_data, v6_labels, v6_property,
                      v6_rows, v6_slot, v6_state_projector as ref, v6_substitute)
from pokezero import vocab_extension_groups as groups
from pokezero.category_vocab import CategoryVocabulary, ExtendedCategoryVocabulary, _extended_row_index
from pokezero.v5_model import MODEL_INPUTS, V5ModelConfig
from pokezero.v6_model import V6ModelConfig, observation_blocks, parameter_name, parameter_shapes
from _torch_state import torch_state_module_setup
import test_v5_contract as fixtures
import test_v5_data as data_fixture
import test_v5_training as training_fixture
import test_v6_contract as contract
import test_vocab_extension_groups as group_tests

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_JAX = importlib.util.find_spec('jax') is not None
_torch_setup = torch_state_module_setup()
REAL_DECLARED_BASE = groups.declared_base_identity


_module_patch = None


def setUpModule():
    global _module_patch
    _torch_setup()
    synthetic = groups.base_identity(vocabulary())
    _module_patch = mock.patch.object(groups, 'declared_base_identity', lambda **configuration: synthetic)
    _module_patch.start()


def tearDownModule():
    global _module_patch
    if _module_patch is not None:
        _module_patch.stop()
        _module_patch = None


V0_DIGEST = '1b10a5f0abf33ab8e7f6ec7d942552bf611ec2cbff9fa01d54bc40a7ffec370e'
ADMITTABLE = ('rows.universe.v1', 'rows.unknown.v1', 'labels.appended.v1', 'property.v1', 'slot.v1',
              'state.side_timers.v1')
WITHOUT_FACTS = ('state.hail.v1', 'state.delayed.v1', 'state.restrict.v1', 'state.locked.v1', 'state.stockpile.v1',
                 'rows.charge.v1', 'bag.overflow.v1', 'bag.disabled_move.v1', 'state.substitute_evidence.v1')
WITH_BAG = ADMITTABLE + ('bag.overflow.v1',)   # admitted only under allow_bag
BASE_ROWS = 128
ROWS = BASE_ROWS + 898
VOLATILES = ('',) + tuple(sorted(showdown.TRACKED_VOLATILES | {showdown.MUST_RECHARGE_VOLATILE}))   # the tracker's names


def allow_bag(test):
    """TEST ONLY: drop the one missing fact of bag.overflow.v1 for this test, so that its verified forward and writer
    paths stay covered while the live gate refuses the block."""
    made = tuple(entry for entry in gate.PRODUCERS['bag.overflow.v1'] if entry[1].source is not None)
    patch = mock.patch.object(gate, 'PRODUCERS', MappingProxyType(dict(gate.PRODUCERS, **{'bag.overflow.v1': made})))
    patch.start()
    test.addCleanup(patch.stop)


def vocabulary():
    named = ('move:surf', 'move:rest', 'move:recharge', 'move:slot:1', 'species:blissey', 'ability:torrent',
             'belief:possible_move:surf', 'belief:possible_move:rest', 'belief:possible_ability:naturalcure',
             'belief:possible_item:leftovers') + tuple('volatile:' + name for name in VOLATILES[1:])
    tokens = named + tuple(f'filler:{i}' for i in range(BASE_ROWS - 1 - 16 - len(named)))
    extension = tuple(groups.group1(include_turn_merged=False, include_feature_pack_v4=True)) + v6_rows.UNKNOWN_ROWS + (
        v6_rows.CHARGE_ROWS)
    return ExtendedCategoryVocabulary(tokens=tokens, oov_buckets=16, aliases={'species:blissey-x': 'species:blissey'},
                                      extension=extension)


def admitted(purpose='training', keys=ADMITTABLE):
    declaration = v6_catalogue.live_declaration(*keys)
    return gate.admit(declaration, purpose=purpose, expected_declaration_sha256=declaration.v6_digest,
                      expected_catalogue_sha256=v6_catalogue.catalogue_sha256())


@functools.lru_cache(maxsize=2)
def bound(extended=True):
    """The synthetic vocabulary, bound, with or without its extension rows."""
    return v6_rows.bind_vocabulary(vocabulary() if extended else vocabulary().without_extension())


def base_config(held, *, arm='B', labels=None):
    return V5ModelConfig(held.size, held.category_sha256, labels or fixtures.vocabulary(), arm=arm, **contract.SMALL)


def model_config(purpose='training', keys=ADMITTABLE, arm='B', labels=None):
    held = bound('rows.universe.v1' in keys)
    return V6ModelConfig(base_config(held, arm=arm, labels=labels), admitted(purpose, keys), held)


def block_data(n, declaration, seed=3):
    """Random legal data for each observation block of an admittable declaration."""
    rng, out = np.random.default_rng(seed), {}
    for block in observation_blocks(declaration):
        value = np.zeros((n, *block.v6_shape), np.dtype(block.v6_dtype))
        if block.v6_kind == 'SLOT':
            value[:] = rng.random(value.shape, np.float32)
        elif block.v6_kind == 'STATE':
            value[:, list(block.v6_tokens)] = ref.quotient_table()[5, rng.integers(0, 6, (n, len(block.v6_tokens), 8))]
        else:
            value[:, list(block.v6_tokens)] = rng.integers(0, ROWS, (n, len(block.v6_tokens), 6))
        out[block.v6_key] = value
    return out


def actor_inputs(n):
    made = contract.columns(n)
    return {name: made[name] for name in MODEL_INPUTS}


def prepared_inputs(n, config):
    """The same rows as ``actor_inputs(n)``, through v5's own JAX input preparation."""
    from gpu_engine import v5_model
    return v5_model.prepare_inputs(contract.columns(
        n, label_vocabulary_sha256=config.base.label_vocabulary.sha256,
        category_vocabulary_sha256=config.base.category_vocabulary_sha256), config.base)


def built_model(config, *, nonzero=False):
    import torch
    from pokezero.v6_model import build_v6_model
    torch.manual_seed(5)
    model = build_v6_model(config, enable_v6=True).eval()
    if nonzero:
        with torch.no_grad():
            for value in model.v6.values():
                value.normal_(std=.1)
            model.v5.category_embedding.weight[config.base_rows:].normal_(std=.1)
    return model


def torch_forward(model, inputs, blocks, **kw):
    import torch
    with torch.no_grad():
        return model(blocks={k: torch.from_numpy(v.copy()) for k, v in blocks.items()},
                     **{k: torch.from_numpy(v.copy()) for k, v in inputs.items()}, **kw)


def state_arrays(model):
    return {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}


class CatalogueTests(contract.RefusalAssertions, unittest.TestCase):
    def test_v0_is_unchanged_and_live_only_fills_and_appends(self):
        self.assertEqual(v6.V6Declaration(v6.V0_CATALOGUE).v6_digest, V0_DIGEST)
        live = v6_catalogue.LIVE_CATALOGUE
        self.assertEqual([b.v6_key for b in live[:-1]], [b.v6_key for b in v6.V0_CATALOGUE])
        self.assertEqual(live[-1].v6_key, 'state.substitute_evidence.v1')
        self.assertFalse(any(b.v6_is_open for b in live))
        self.assertEqual({b.v6_status for b in live}, {'DECLARED_ONLY'})
        changed = [new.v6_key for old, new in zip(v6.V0_CATALOGUE, live) if old != new]
        self.assertEqual(changed, ['rows.universe.v1', 'labels.appended.v1', 'property.v1', 'slot.v1', 'rows.charge.v1'])
        self.assertNotEqual(v6_catalogue.catalogue_sha256(), V0_DIGEST)

    def test_nothing_is_unwritten_in_the_live_catalogue(self):
        self.assertEqual(ref.not_projectable_yet(v6_catalogue.live_declaration()), ())

    def test_every_named_writer_exists(self):
        for key, name in ref.WRITTEN_ELSEWHERE.items():
            module, attribute = name.rsplit('.', 1)
            self.assertTrue(callable(getattr(importlib.import_module(module), attribute)), key)

    def test_the_filled_columns(self):
        self.assertEqual(v6_catalogue.CHARGE_MOVES, groups.CHARGE_MOVES)
        self.assertEqual(v6_rows.CHARGE_ROWS, groups.group3(include_turn_merged=False, include_feature_pack_v4=True))
        moves = v6_catalogue.live_block('labels.appended.v1').v6_columns
        self.assertEqual(len(set(moves)), len(moves))
        self.assertIn('taunt', moves)
        self.assertIn('fly', moves)
        self.assertNotIn('surf', moves)   # a base name
        self.assertRefuses(ValueError, 'not in the live v6 catalogue', v6_catalogue.live_block, 'rows.other.v1')


class RowsTests(contract.RefusalAssertions, unittest.TestCase):
    def test_index_equals_the_vocabularys_own_resolution(self):
        made = vocabulary()
        self.assertEqual((made.base_size, made.size), (BASE_ROWS, ROWS))
        self.assertEqual(dict(v6_rows.row_index(made)), dict(_extended_row_index(made)))

    def test_a_name_without_a_row_is_refused_and_empty_is_zero(self):
        index = v6_rows.row_index(vocabulary())
        self.assertEqual(v6_rows.encode(index, ''), 0)
        self.assertEqual(v6_rows.encode(index, 'Move:Surf'), 1)
        self.assertRefuses(ValueError, v6_rows.NO_ROW, v6_rows.encode, index, 'move:notamove')

    def test_only_the_declared_lineage(self):
        made = vocabulary()
        short = ExtendedCategoryVocabulary(tokens=made.tokens, aliases={}, extension=made.extension[:-1])
        swapped = ExtendedCategoryVocabulary(tokens=made.tokens, aliases={},
                                             extension=made.extension[:-2] + made.extension[:-3:-1])
        for wrong in (short, swapped, made.without_extension(), CategoryVocabulary(('a',))):
            self.assertRefuses(ValueError, v6_rows.LINEAGE_REFUSAL, v6_rows.row_index, wrong)
        self.assertRefuses(ValueError, v6_rows.LINEAGE_REFUSAL, v6_rows.bind_vocabulary, short)
        self.assertRefuses(ValueError, v6_rows.LINEAGE_REFUSAL, v6_rows.bind_vocabulary, 'a vocabulary')

    def other_bases(self):
        """Vocabularies of the same size and extension over another base: reordered, re-aliased, another spare count."""
        made = vocabulary()
        same = dict(oov_buckets=16, aliases=made.aliases, extension=made.extension)
        swapped = (made.tokens[1], made.tokens[0]) + made.tokens[2:]
        return {'reordered': ExtendedCategoryVocabulary(tokens=swapped, **same),
                'aliases': ExtendedCategoryVocabulary(tokens=made.tokens, **dict(same, aliases={})),
                'spare rows': ExtendedCategoryVocabulary(tokens=made.tokens[:-1], **dict(same, oov_buckets=17))}

    def test_a_same_size_vocabulary_over_another_base_is_refused(self):
        for name, wrong in self.other_bases().items():
            with self.subTest(name):
                self.assertEqual((wrong.size, wrong.extension), (ROWS, vocabulary().extension))
                for call in (v6_rows.row_index, v6_rows.bind_vocabulary):
                    self.assertRefuses(ValueError, v6_rows.BASE_REFUSAL, call, wrong)
                self.assertRefuses(ValueError, v6_rows.BASE_REFUSAL, v6_rows.bind_vocabulary, wrong.without_extension())
        with mock.patch.object(groups, 'declared_base_identity', REAL_DECLARED_BASE):   # the synthetic base is not v4's
            self.assertRefuses(ValueError, v6_rows.BASE_REFUSAL, v6_rows.bind_vocabulary, vocabulary())

    def test_a_bound_vocabulary_owns_what_it_checked(self):
        given = vocabulary()
        held = v6_rows.bind_vocabulary(given)
        before = held.category_sha256, dict(held.index), held.property_table().tobytes()
        given.aliases['species:other'] = 'move:surf'   # the caller's dict, after the check
        self.assertEqual((held.category_sha256, dict(held.index), held.property_table().tobytes()), before)
        self.assertEqual(held.category_sha256, v6_rows.category_identity(vocabulary()))
        self.assertEqual((held.size, held.base_rows, held.extended), (ROWS, BASE_ROWS, True))
        self.assertEqual(before[2], v6_property.property_table(vocabulary()).tobytes())
        with self.assertRaises(AttributeError):
            held._vocabulary = given
        with self.assertRaises(TypeError):
            held.index['move:surf'] = 2
        for table in (held.property_table(), held.volatile_rows(VOLATILES)):
            with self.assertRaises(ValueError):
                table.setflags(write=True)
        for call in (v6_rows.V6Vocabulary, lambda: v6_rows.V6Vocabulary(object(), 1, 2, 3), lambda: pickle.dumps(held)):
            self.assertRefuses(TypeError, v6_rows.BOUND_REFUSAL, call)

    def test_the_plain_base_binds_and_resolves_as_the_plain_vocabulary(self):
        held, plain = bound(False), vocabulary().without_extension()
        self.assertEqual((held.size, held.base_rows, held.extended), (BASE_ROWS, BASE_ROWS, False))
        self.assertEqual(dict(held.index), {name: plain.encode(name) for name in held.index})
        self.assertIn('species:blissey-x', held.index)
        self.assertNotEqual(held.category_sha256, bound().category_sha256)

    def test_volatile_rows_follow_the_names_given(self):
        held = bound()
        self.assertEqual(held.volatile_rows(VOLATILES).tolist(), [0] + [held.index['volatile:' + n] for n in VOLATILES[1:]])
        self.assertRefuses(ValueError, v6_rows.NO_ROW, held.volatile_rows, ('', 'notavolatile'))
        for wrong in (VOLATILES[1:], list(VOLATILES), ('', 'confusion', 'confusion'), ('', 'confusion', ''), ()):
            self.assertRefuses(ValueError, 'distinct volatile names', held.volatile_rows, wrong)

    @unittest.skipUnless(HAS_JAX, 'the engine modules import JAX')
    def test_the_identities_and_names_are_the_engines_own(self):
        from gpu_engine import private_team, public_active
        self.assertEqual(VOLATILES, public_active.NAMES)
        for made in (vocabulary(), vocabulary().without_extension()):
            engine = np.asarray(private_team.vocabulary_binding(made), dtype='>u4').tobytes().hex()
            self.assertEqual(v6_rows.category_identity(made), engine)

    def test_unknown_rows_and_dropout(self):
        made = vocabulary()
        index, mapping = v6_rows.row_index(made), v6_rows.unknown_row_map(made)
        for name, unknown in (('move:surf', 'move:#unknown'), ('move:taunt', 'move:#unknown'),
                              ('belief:possible_move:rest', 'belief:possible_move:#unknown'),
                              ('belief:possible_item:leftovers', 'belief:possible_item:#unknown'),
                              ('belief:possible_ability:naturalcure', 'belief:possible_ability:#unknown'),
                              ('ability:torrent', 'ability:#unknown'), ('species:blissey', 'species:#unknown')):
            self.assertEqual(mapping[index[name]], index[unknown], name)
        for name in ('move:slot:1', 'volatile:substitute', 'volatile:fly', 'filler:0', 'move:#unknown'):
            self.assertEqual(mapping[index[name]], index[name], name)
        self.assertEqual(mapping[0], 0)
        ids = np.array([[index['move:surf'], 0, index['volatile:fly']], [index['move:surf']] * 3], np.int64)
        dropped = np.array([[True, True, True], [False, True, False]])
        surf, unknown = index['move:surf'], index['move:#unknown']
        self.assertEqual(v6_rows.drop_names(ids, dropped, mapping).tolist(),
                         [[unknown, 0, index['volatile:fly']], [surf, unknown, surf]])
        self.assertRefuses(ValueError, 'outside the vocabulary', v6_rows.drop_names, np.array([ROWS]), np.array([True]), mapping)


class LabelAndPropertyTests(contract.RefusalAssertions, unittest.TestCase):
    def test_label_classes_append_after_the_plain_ones(self):
        plain, moves = fixtures.vocabulary(), v6_catalogue.LABEL_MOVES
        classes = v6_labels.class_order(plain, moves)
        count = len(plain.opponent_classes)
        self.assertEqual(classes[:count], plain.opponent_classes)
        self.assertEqual(classes[count:], tuple('MOVE:' + m for m in moves))
        targets = v6_labels.opponent_targets(classes, [None, 'MOVE:surf', 'MOVE:' + moves[2]])
        self.assertEqual((targets.dtype, targets.tolist()), (np.dtype('int64'), [-1, classes.index('MOVE:surf'), count + 2]))
        self.assertRefuses(ValueError, v6_labels.NO_CLASS, v6_labels.opponent_targets, classes, ['MOVE:notamove'])
        self.assertRefuses(ValueError, 'repeats a class', v6_labels.class_order, plain, ('surf',))
        self.assertRefuses(ValueError, 'repeats a class', v6_labels.class_order, plain, ('taunt', 'taunt'))
        for wrong in ('Taunt', 'will-o-wisp', '', 3):
            self.assertRefuses(ValueError, 'a canonical move id', v6_labels.class_order, plain, (wrong,))

    def test_property_rows(self):
        made = vocabulary()
        index, table = v6_rows.row_index(made), v6_property.property_table(made)
        self.assertEqual((table.dtype, table.shape), (np.dtype('float32'), (ROWS, 36)))
        cell = lambda name, column: float(table[index[name], v6_property.COLUMNS.index(column)])
        for name in ('move:surf', 'belief:possible_move:surf'):
            self.assertEqual(cell(name, 'is_move'), 1)
            self.assertEqual(cell(name, 'move_base_power'), float(np.float32(95 / 250)))
            self.assertEqual(cell(name, 'move_type_water'), 1)
            self.assertEqual(cell(name, 'move_status_category'), 0)
        self.assertEqual(cell('move:rest', 'move_status_category'), 1)
        self.assertEqual(cell('move:fly', 'move_charge'), 1)
        self.assertEqual(cell('move:hiddenpowerdragon', 'move_type_dragon'), 1)
        self.assertEqual(np.flatnonzero(table[index['ability:torrent']]).tolist(), [1])
        self.assertEqual(np.flatnonzero(table[index['belief:possible_item:leftovers']]).tolist(), [2])
        self.assertEqual(np.flatnonzero(table[index['move:recharge']]).tolist(), [0])
        for name in ('move:#unknown', 'move:slot:1', 'species:blissey', 'volatile:fly'):
            self.assertFalse(table[index[name]].any(), name)
        self.assertFalse(table[0].any())
        self.assertEqual(v6_property.table_sha256(table), v6_property.table_sha256(v6_property.property_table(made)))
        self.assertRefuses(ValueError, 'no census entry', v6_property.move_numbers, 'notamove')


class SlotTests(contract.RefusalAssertions, unittest.TestCase):
    def fixture(self):
        index = v6_rows.row_index(vocabulary())
        variant = lambda ability, item, *moves: SimpleNamespace(ability=ability, item=item, moves=moves)
        table = v6_slot.lane_rows(((), (variant('Natural Cure', 'Leftovers', 'Surf'),
                                        variant('Natural Cure', None, 'Surf', 'Rest'))), index)
        species = np.array([[1, 0, 1, 9, -1, 1]], np.int32)
        buckets = np.zeros((1, 6, 24), np.int64)
        buckets[..., 0] = index['belief:possible_ability:naturalcure']
        buckets[..., 2] = index['belief:possible_item:leftovers']
        buckets[..., 8] = index['belief:possible_move:rest']
        buckets[..., 9] = index['belief:possible_move:surf']
        posterior, prior = (np.zeros((1, 6, 64), np.float32) for _ in range(2))
        posterior[..., :2], prior[..., :2] = (.25, .75), (.5, .5)
        return table, species, buckets, posterior, prior

    def test_weights_are_the_summed_lanes_that_name_the_bucket(self):
        out = v6_slot.slot_weights(*self.fixture())
        self.assertEqual((out.dtype, out.shape), (np.dtype('float32'), (1, 6, 24, 2)))
        want = np.zeros((24, 2), np.float32)
        want[0], want[2], want[8], want[9] = (1, 1), (.25, .5), (.75, .5), (1, 1)
        for slot in range(6):
            np.testing.assert_array_equal(out[0, slot], want if slot in (0, 2, 5) else np.zeros((24, 2)))

    def test_belief_columns_are_v5s(self):
        from pokezero import showdown
        self.assertEqual((showdown.CATEGORY_BELIEF_ABILITY_OFFSET, showdown.CATEGORY_BELIEF_ITEM_OFFSET,
                          showdown.CATEGORY_BELIEF_MOVE_OFFSET), (9, 11, 17))
        self.assertEqual(v6_slot.BELIEF_COLUMNS, tuple(range(9, 33)))

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_jax_equals_numpy_under_jit(self):
        import jax
        import jax.numpy as j
        given = self.fixture()
        got = jax.jit(lambda *a: v6_slot.slot_weights(*a, xp=j))(*(j.asarray(a, j.int32 if a.dtype == np.int64 else None)
                                                                   for a in given))
        np.testing.assert_array_equal(np.asarray(got), v6_slot.slot_weights(*given))


class OverflowTests(contract.RefusalAssertions, unittest.TestCase):
    def test_seventh_to_twelfth_in_tracker_order(self):
        rng = np.random.default_rng(1)
        name_rows = np.array([0] + rng.permutation(np.arange(1, 20)).tolist(), np.int64)
        flags = rng.random((5, 12, 20)) < np.linspace(0, 1, 5)[:, None, None]
        flags[..., 0] = False
        out = v6_bags.overflow_rows(flags, name_rows)
        for row in range(5):
            for token in range(29):
                held = [int(name_rows[n]) for n in range(20) if flags[row, token - 1, n]] if 1 <= token <= 12 else []
                self.assertEqual(out[row, token].tolist(), (held[6:12] + [0] * 6)[:6])
        flags[0, 0, 0] = True
        self.assertRefuses(ValueError, 'the empty volatile name', v6_bags.overflow_rows, flags, name_rows)

    def test_the_row_table_has_one_rank_and_stays_inside_the_vocabulary(self):
        flags, name_rows = np.zeros((1, 12, 20), bool), np.arange(20, dtype=np.int64)
        v6_bags.overflow_rows(flags, name_rows, vocabulary_rows=20)   # control
        self.assertRefuses(ValueError, 'one row per name', v6_bags.overflow_rows, flags, name_rows[:, None])
        for high in (20, 2 ** 32 + 1):
            wrong = np.append(name_rows[:-1], high)
            self.assertRefuses(ValueError, 'a row of the vocabulary', v6_bags.overflow_rows, flags, wrong, vocabulary_rows=20)


START = '|-start|p2a: Blissey|Disable|Surf'


class DisabledMoveTests(contract.RefusalAssertions, unittest.TestCase):
    """bag.disabled_move.v1's lifecycle, from public lines only."""

    def held(self, *lines):
        return v6_bags.fold_lines(lines).p2

    def test_start_and_end(self):
        self.assertEqual(self.held(START), 'surf')
        for end in ('|-end|p2a: Blissey|Disable', '|-end|p2a: Blissey|move: Disable'):
            self.assertEqual(self.held(START, end), '')
        self.assertEqual(self.held(START, '|-end|p2a: Blissey|Taunt', '|-end|p1a: Blissey|Disable'), 'surf')

    def test_every_exit_clears_without_an_end_line(self):
        for leave in ('|switch|p2a: Swampert|Swampert, L80|100/100', '|drag|p2a: Swampert|Swampert, L80|100/100',
                      '|switch|p2a: Swampert|Swampert, L80|100/100|[from] Baton Pass', '|faint|p2a: Blissey'):
            with self.subTest(leave=leave):
                self.assertEqual(self.held(START, leave), '')
                back = '|switch|p2a: Blissey|Blissey, L80|100/100'
                self.assertEqual(self.held(START, leave, back), '')              # it does not revive on re-entry
                self.assertEqual(self.held(START, leave.replace('p2a', 'p1a')), 'surf')   # the other side's exit

    def test_failed_repeat_and_other_lines_change_nothing(self):
        for line in ('|-fail|p2a: Blissey', '|move|p1a: Swampert|Disable|p2a: Blissey', '|cant|p2a: Blissey|Disable|Surf',
                     '|-start|p2a: Blissey|Encore', '|turn|7', '|upkeep', '|', 'plain text'):
            self.assertEqual(self.held(START, line), 'surf', line)
            self.assertEqual(self.held(line), '', line)

    def test_an_unrevealed_move_is_recorded_only_when_named(self):
        self.assertEqual(self.held('|-start|p2a: Blissey|Disable|Taunt'), 'taunt')   # never seen before this line
        for unnamed in ('|-start|p2a: Blissey|Disable', '|-start|p2a: Blissey|Disable|[from] move: Disable'):
            self.assertEqual(self.held(unnamed), '')

    def test_private_lines_are_refused_and_the_state_holds_no_hidden_value(self):
        request = '|request|{"active":[{"moves":[{"id":"surf","disabled":true}]}]}'
        self.assertRefuses(ValueError, v6_bags.PRIVATE_REFUSAL, v6_bags.fold, v6_bags.DisabledMoves(), request)
        self.assertEqual(v6_bags.DisabledMoves._fields, ('p1', 'p2'))   # two public names: no remaining length, no roll
        index, short = v6_rows.row_index(vocabulary()), v6_bags.fold_lines((START, '|turn|2'))
        waited = v6_bags.fold_lines((START, '|turn|2', '|turn|3', '|turn|4'))   # the length is never counted or guessed
        rows = [v6_bags.disabled_rows([state], [0], [0], index).tobytes() for state in (short, waited)]
        self.assertEqual(rows[0], rows[1])
        self.assertRefuses(ValueError, 'a public Pokemon identity', v6_bags.fold, short, '|faint|nobody')

    def test_rows_are_the_opponents_only(self):
        index = v6_rows.row_index(vocabulary())
        state = v6_bags.fold_lines((START,))
        out = v6_bags.disabled_rows([state] * 3, [0, 1, 0], [2, 2, -1], index)
        want = np.zeros((3, 29, 1), np.int64)
        want[0, 9, 0] = index['move:surf']   # p1 observes p2's active Pokemon at token 7 + 2; p2 sees nothing of its own
        np.testing.assert_array_equal(out, want)

    def test_the_array_step_follows_the_fold(self):
        events = {START: (True, 5, False), '|-end|p2a: Blissey|Disable': (False, 0, True), '|turn|3': (False, 0, False),
                  '|switch|p2a: Swampert|Swampert, L80|100/100': (False, 0, True), '|faint|p2a: Blissey': (False, 0, True)}
        modules = [np]
        if HAS_JAX:
            import jax.numpy as j
            modules.append(j)
        rng = random.Random(4)
        for xp in modules:
            state, held = v6_bags.DisabledMoves(), xp.zeros(1, xp.int32)
            for line in rng.choices(sorted(events), k=40):
                started, row, cleared = events[line]
                state = v6_bags.fold(state, line)
                held = v6_bags.disabled_step(held, xp.array([started]), xp.array([row]), xp.array([cleared]), xp)
                self.assertEqual(int(held[0]), 5 if state.p2 else 0)


class SubstituteTests(contract.RefusalAssertions, unittest.TestCase):
    def test_written_out_cases(self):
        fresh = v6_substitute.create((400,))
        toss = lambda level: v6_substitute.event_bounds('seismictoss', level, damage_proven=True)
        self.assertEqual(v6_substitute.parts(None), (0, 0))
        self.assertEqual(v6_substitute.parts(fresh), (64, 64))
        self.assertEqual(v6_substitute.parts(v6_substitute.survive(fresh, toss(50))), (32, 32))
        ordinary = v6_substitute.event_bounds('surf', 80, damage_proven=True)
        self.assertEqual(ordinary, (1, None))
        self.assertEqual(v6_substitute.parts(v6_substitute.survive(fresh, ordinary)), (64, 0))   # 63.36 up, 0.64 down
        self.assertEqual(v6_substitute.event_bounds('psywave', 81, damage_proven=True), (40, 121))
        self.assertEqual(v6_substitute.event_bounds('sonicboom', 80, damage_proven=True), (20, 20))
        self.assertEqual(v6_substitute.event_bounds(None, 80, damage_proven=False), (0, None))
        self.assertRefuses(ValueError, v6_substitute.CONTRADICTION, v6_substitute.survive, fresh, (100, 100))
        two = v6_substitute.create((400, 200))
        self.assertEqual(v6_substitute.survive(two, toss(60)).starts, (100,))   # a 50 HP Substitute would have broken

    def test_bounds_hold_the_truth(self):
        rng = random.Random(8)
        for _ in range(400):
            classes = [rng.randint(120, 700) for _ in range(rng.randint(1, 4))]
            start = rng.choice(classes) // 4
            left, held = start, v6_substitute.create(classes)
            for _ in range(6):
                move, level = rng.choice(('seismictoss', 'sonicboom', 'psywave', 'surf')), rng.randint(1, 100)
                low, high = v6_substitute.event_bounds(move, level, damage_proven=True)
                damage = rng.randint(max(1, low), high if high is not None else 60)
                if damage >= left:
                    break
                left, held = left - damage, v6_substitute.survive(held, (low, high))
                upper, lower = v6_substitute.parts(held)
                self.assertTrue(lower * start <= 64 * left <= upper * start, (start, left, held))

    def test_lifecycle(self):
        step = v6_substitute.step
        state = step(v6_substitute.Substitutes(), 1, 'start', creator_max_hps=(400,))
        hit = step(state, 1, 'damage', bounds=(50, 50))
        self.assertEqual(step(hit, 1, 'baton_pass'), hit)
        self.assertEqual(step(hit, 1, 'start', creator_max_hps=(400,)), state)
        for event in ('break', 'leave', 'faint'):
            self.assertEqual(step(hit, 1, event), v6_substitute.Substitutes())
        self.assertRefuses(ValueError, 'without a Substitute', step, state, 0, 'damage', bounds=(1, None))
        self.assertRefuses(ValueError, 'not a public Substitute event', step, state, 1, 'hidden')

    def test_facts_reach_their_tokens(self):
        state = v6_substitute.step(v6_substitute.Substitutes(), 1, 'start', creator_max_hps=(400,))
        state = v6_substitute.step(state, 1, 'damage', bounds=(50, 50))
        active = np.zeros((2, 12), bool)
        active[:, 0] = active[:, 8] = True
        facts = v6_substitute.substitute_facts([state, state], [0, 1], active)
        key = 'state.substitute_evidence.v1'
        blocks, bad = ref.project_declaration(v6_catalogue.live_declaration(key), facts, active, batch=2)
        want = np.zeros((2, 29, 2), np.float32)
        want[0, 9] = want[1, 1] = .5   # the opponent's token for observer 0, the own token for observer 1
        np.testing.assert_array_equal(blocks[key], want)
        self.assertFalse(np.asarray(bad).any())


class AdmissionTests(contract.RefusalAssertions, unittest.TestCase):
    def call(self, declaration, **change):
        stated = dict(purpose='training', expected_declaration_sha256=declaration.v6_digest,
                      expected_catalogue_sha256=v6_catalogue.catalogue_sha256())
        return gate.admit(declaration, **dict(stated, **change))

    def test_positive_control(self):
        declaration = v6_catalogue.live_declaration(*ADMITTABLE)
        for purpose in gate.PURPOSES:
            self.assertIs(gate.require(self.call(declaration, purpose=purpose), purpose), declaration)
        self.call(v6.V6Declaration(()))   # no block, nothing missing

    def test_stated_digests(self):
        declaration = v6_catalogue.live_declaration(*ADMITTABLE)
        self.assertRefuses(ValueError, gate.DIGEST_REFUSAL, self.call, declaration, expected_declaration_sha256='0' * 64)
        self.assertRefuses(ValueError, gate.CATALOGUE_REFUSAL, self.call, declaration, expected_catalogue_sha256=V0_DIGEST)
        for wrong in (None, 'latest', 'A' * 64):
            self.assertRefuses(ValueError, 'a stated SHA-256', self.call, declaration, expected_declaration_sha256=wrong)
            self.assertRefuses(ValueError, 'a stated SHA-256', self.call, declaration, expected_catalogue_sha256=wrong)

    def test_types_and_purposes(self):
        declaration = v6_catalogue.live_declaration(*ADMITTABLE)
        self.assertRefuses(ValueError, 'a V6Declaration is required', gate.admit, declaration.v6_blocks, purpose='training',
                           expected_declaration_sha256='0' * 64, expected_catalogue_sha256='0' * 64)
        for wrong in ('play', None, True):
            self.assertRefuses(ValueError, gate.PURPOSE_REFUSAL, self.call, declaration, purpose=wrong)
        serving = self.call(declaration, purpose='serving')
        self.assertRefuses(ValueError, gate.PURPOSE_REFUSAL, gate.require, serving, 'training')
        self.assertRefuses(ValueError, gate.PURPOSE_REFUSAL, gate.require, serving)

    def test_blocks_are_the_live_catalogues(self):
        timers = v6_catalogue.live_block('state.side_timers.v1')
        for wrong in (timers._replace(v6_rules=('edited',)), timers._replace(v6_name='state.other'),
                      v6.v0_catalogue_block('slot.v1')):
            self.assertRefuses(ValueError, gate.BLOCK_REFUSAL, self.call, v6.V6Declaration((wrong,)))
        for key in ('rows.universe.v1', 'rows.unknown.v1', 'labels.appended.v1', 'rows.charge.v1'):
            self.assertRefuses(ValueError, gate.COMPANION_REFUSAL, self.call, v6_catalogue.live_declaration(key))

    def test_an_unwritten_block_is_refused_and_an_admission_does_not_outlive_it(self):
        declaration = v6_catalogue.live_declaration(*ADMITTABLE)
        before = self.call(declaration)
        with mock.patch.object(ref, 'WRITTEN_ELSEWHERE', MappingProxyType({})):
            self.assertRefuses(ValueError, ref.ADMISSION_CONDITION, self.call, declaration)
            self.assertRefuses(ValueError, ref.ADMISSION_CONDITION, gate.require, before, 'training')
        gate.require(before, 'training')   # control

    def test_blocks_without_engine_facts_are_refused_by_name(self):
        self.assertEqual(tuple(sorted(ADMITTABLE + WITHOUT_FACTS)), tuple(sorted(gate.PRODUCERS)))
        self.assertEqual(set(gate.PRODUCERS), {b.v6_key for b in v6_catalogue.LIVE_CATALOGUE})
        full = v6_catalogue.live_declaration()
        self.assertEqual({key for key, _, _ in gate.missing_facts(full)}, set(WITHOUT_FACTS))
        for purpose in gate.PURPOSES:
            self.assertRefuses(ValueError, gate.FACTS_REFUSAL, self.call, full, purpose=purpose)
        for block_name in WITHOUT_FACTS:
            block_names = ('rows.universe.v1', 'rows.unknown.v1', block_name) if block_name == 'rows.charge.v1' else (block_name,)
            self.assertRefuses(ValueError, block_name, self.call, v6_catalogue.live_declaration(*block_names))

    def test_the_volatile_overflow_keeps_its_writer_and_is_not_admitted(self):
        self.assertEqual((len(ADMITTABLE), len(WITHOUT_FACTS)), (6, 9))
        declaration = v6_catalogue.live_declaration('bag.overflow.v1')
        self.assertEqual(ref.not_projectable_yet(declaration), ())
        self.assertEqual(ref.WRITTEN_ELSEWHERE['bag.overflow.v1'], 'pokezero.v6_bags.overflow_rows')
        for keys in (('bag.overflow.v1',), WITH_BAG):
            for purpose in gate.PURPOSES:
                self.assertRefuses(ValueError, 'more than six volatiles', self.call, v6_catalogue.live_declaration(*keys),
                                   purpose=purpose)
        allow_bag(self)
        before = self.call(declaration)
        self.doCleanups()
        self.assertRefuses(ValueError, gate.FACTS_REFUSAL, gate.require, before, 'training')   # nor by an old admission

    @unittest.skipUnless(HAS_JAX, 'the engine modules import JAX')
    def test_every_named_producer_exists(self):
        for key, entries in gate.PRODUCERS.items():
            self.assertTrue(entries, key)
            for fact, producer in entries:
                self.assertNotEqual(producer.source is None, producer.missing == '', (key, fact))
                if producer.source is not None:
                    module, path = producer.source.split(':')
                    held = importlib.import_module(module)
                    *owners, last = path.split('.')
                    for name in owners:
                        held = getattr(held, name)
                    self.assertTrue(hasattr(held, last) or last in getattr(held, '__annotations__', {}), producer.source)

    def test_an_admission_cannot_be_forged_copied_or_changed(self):
        for call in (gate.Admission, lambda: gate.Admission(object(), 1, 2, 3, 4), lambda: copy.deepcopy(self.good()),
                     lambda: pickle.dumps(self.good())):
            self.assertRefuses(TypeError, gate.ADMISSION_REFUSAL, call)
        with self.assertRaises(AttributeError):
            self.good()._purpose = 'serving'
        self.assertRefuses(TypeError, gate.ADMISSION_REFUSAL, gate.require, v6_catalogue.live_declaration(), 'training')
        with self.assertRaises(AttributeError):
            gate.require(object.__new__(gate.Admission), 'training')

    def good(self):
        return self.call(v6_catalogue.live_declaration(*ADMITTABLE))


class ConfigurationTests(contract.RefusalAssertions, unittest.TestCase):
    def test_configuration(self):
        config = model_config()
        self.assertEqual(config.opponent_classes, fixtures.vocabulary().opponent_classes + tuple(
            'MOVE:' + m for m in v6_catalogue.LABEL_MOVES))
        self.assertEqual(config.base_rows, BASE_ROWS)
        self.assertRefuses(ValueError, 'the v6 name embedding has', V6ModelConfig,
                           replace(config.base, category_vocab_size=ROWS + 1), config.admission, bound())
        self.assertRefuses(TypeError, gate.ADMISSION_REFUSAL, V6ModelConfig, config.base, config.declaration, bound())
        self.assertRefuses(ValueError, 'auxiliary heads', model_config, 'training', ADMITTABLE, 'A')
        for wrong in ((config, bound()), (config.base, vocabulary()), (config.base, BASE_ROWS)):
            self.assertRefuses(ValueError, 'an exact v5 model configuration', V6ModelConfig, wrong[0], config.admission, wrong[1])

    def test_the_vocabulary_is_the_one_the_v5_configuration_names(self):
        from pokezero.v6_model import VOCABULARY_REFUSAL
        config = model_config()
        reordered = v6_rows.category_identity(RowsTests().other_bases()['reordered'])
        for wrong in ('b' * 64, reordered, bound(False).category_sha256):
            self.assertRefuses(ValueError, VOCABULARY_REFUSAL, V6ModelConfig,
                               replace(config.base, category_vocabulary_sha256=wrong), config.admission, bound())
        self.assertRefuses(ValueError, 'exactly when rows.universe.v1', V6ModelConfig, base_config(bound(False)),
                           config.admission, bound(False))
        self.assertRefuses(ValueError, 'exactly when rows.universe.v1', V6ModelConfig, base_config(bound()),
                           admitted(keys=('slot.v1',)), bound())

    def test_the_property_table_is_derived_from_the_vocabulary(self):
        config = model_config()
        self.assertEqual(config.property_table().tobytes(), v6_property.property_table(vocabulary()).tobytes())
        self.assertEqual(config.metadata()['property_table_sha256'],
                         v6_property.table_sha256(v6_property.property_table(vocabulary())))
        self.assertIsNone(model_config(keys=('slot.v1',)).property_table())

    def test_an_invalid_class_order_is_refused_at_configuration(self):
        plain = fixtures.vocabulary()
        labels = replace(plain, moves=plain.moves + ('taunt',))   # an appended class of the live catalogue
        self.assertRefuses(ValueError, 'repeats a class', model_config, labels=labels)
        model_config(keys=('slot.v1',), labels=labels)   # control: no appended classes declared


@unittest.skipUnless(HAS_TORCH, 'requires Torch')
class TorchModelTests(contract.RefusalAssertions, unittest.TestCase):
    def test_a_fresh_v6_model_gives_v5s_exact_outputs(self):
        import torch
        from pokezero.v5_model import build_v5_model
        from pokezero.v6_model import plain_output
        allow_bag(self)
        for arm, keys in (('B', WITH_BAG), ('A', ('slot.v1', 'state.side_timers.v1', 'bag.overflow.v1')), ('B', ())):
            config = model_config(keys=keys, arm=arm) if keys else V6ModelConfig(
                base_config(bound(False)), self.empty(), bound(False))
            model = built_model(config)
            plain = build_v5_model(config.base, enable_v5=True).eval()
            plain.load_state_dict(model.v5.state_dict())
            inputs = actor_inputs(3)
            inputs['categorical_ids'] %= BASE_ROWS   # v5 names only
            blocks = {k: v % config.base.category_vocab_size if v.dtype == np.int64 else v
                      for k, v in block_data(3, config.declaration).items()}
            output = plain_output(torch_forward(model, inputs, blocks, include_auxiliary=config.base.treatment), config)
            with torch.no_grad():
                want = plain(**{k: torch.from_numpy(v) for k, v in inputs.items()}, include_auxiliary=config.base.treatment)
            for name, value in vars(want).items():
                got = getattr(output, name)
                self.assertTrue(got is value is None or torch.equal(got, value), (arm, keys, name))

    def empty(self):
        declaration = v6.V6Declaration(())
        return gate.admit(declaration, purpose='training', expected_declaration_sha256=declaration.v6_digest,
                          expected_catalogue_sha256=v6_catalogue.catalogue_sha256())

    def test_forward_shapes_and_every_block_reaches_the_output(self):
        import torch
        allow_bag(self)
        config = model_config(keys=WITH_BAG)
        model = built_model(config, nonzero=True)
        inputs, blocks = actor_inputs(4), block_data(4, config.declaration)
        output = torch_forward(model, inputs, blocks, include_auxiliary=True)
        self.assertEqual(tuple(output.policy_logits.shape), (4, 9))
        self.assertEqual(tuple(output.value.shape), (4,))
        self.assertEqual(tuple(output.value_logits.shape), (4, 101))
        self.assertEqual(tuple(output.opponent_semantic_logits.shape), (4, len(config.opponent_classes)))
        self.assertEqual({n: tuple(p.shape) for n, p in model.v6.items()}, parameter_shapes(config))
        for key in blocks:
            without = torch_forward(model, inputs, dict(blocks, **{key: np.zeros_like(blocks[key])}))
            self.assertFalse(torch.equal(output.policy_logits, without.policy_logits), key)
        with torch.no_grad():
            model.v6[parameter_name('property.v1')].zero_()
        self.assertFalse(torch.equal(output.policy_logits, torch_forward(model, inputs, blocks).policy_logits))

    def test_refusals(self):
        import torch
        from pokezero.v6_model import BLOCK_REFUSAL, build_v6_model
        allow_bag(self)
        config = model_config(keys=WITH_BAG)
        model = built_model(config)
        inputs, blocks = actor_inputs(2), block_data(2, config.declaration)
        self.assertRefuses(ValueError, BLOCK_REFUSAL, torch_forward, model, inputs, {})
        for key, change, message in (
                ('state.side_timers.v1', lambda v: v.astype(np.float64), BLOCK_REFUSAL),
                ('slot.v1', lambda v: v[:1], BLOCK_REFUSAL),
                ('slot.v1', lambda v: np.full_like(v, np.nan), 'block values are finite'),
                ('bag.overflow.v1', lambda v: np.full_like(v, ROWS), 'a bag name id is a row'),
                ('state.side_timers.v1', lambda v: np.ones_like(v), 'outside its declared tokens')):
            self.assertRefuses(ValueError, message, torch_forward, model, inputs, dict(blocks, **{key: change(blocks[key])}))
        with self.assertRaises(ValueError):   # the v5 part alone would drop every v6 term
            model.v5(**{k: torch.from_numpy(v) for k, v in inputs.items()})
        self.assertRefuses(ValueError, 'explicit v6 model', build_v6_model, config)

    def test_a_forward_does_not_outlive_its_admission(self):
        config = model_config()
        model = built_model(config)
        inputs, blocks = actor_inputs(2), block_data(2, config.declaration)
        torch_forward(model, inputs, blocks)   # control
        with mock.patch.object(ref, 'WRITTEN_ELSEWHERE', MappingProxyType({})):
            self.assertRefuses(ValueError, ref.ADMISSION_CONDITION, torch_forward, model, inputs, blocks)
        stale = dict(gate.PRODUCERS, **{'slot.v1': (('posterior lane weights', gate.Producer(None, 'withdrawn')),)})
        with mock.patch.object(gate, 'PRODUCERS', MappingProxyType(stale)):
            self.assertRefuses(ValueError, gate.FACTS_REFUSAL, torch_forward, model, inputs, blocks)
        torch_forward(model, inputs, blocks)

    def test_a_reentrant_forward_is_refused_and_the_outer_one_is_unchanged(self):
        import torch
        from pokezero.v6_model import BUSY_REFUSAL
        config = model_config()
        model = built_model(config, nonzero=True)
        inputs, blocks = actor_inputs(2), block_data(2, config.declaration)
        other = {name: np.zeros_like(value) for name, value in blocks.items()}
        want, raised = torch_forward(model, inputs, blocks), []

        def again(module, arguments):   # runs after the v6 term is set and before the encoder takes it
            try:
                torch_forward(model, inputs, other)
            except RuntimeError as error:
                raised.append(str(error))
        hook = model.v5.numeric_projection.register_forward_pre_hook(again)
        try:
            got = torch_forward(model, inputs, blocks)
        finally:
            hook.remove()
        self.assertEqual(raised, [BUSY_REFUSAL])
        self.assertTrue(torch.equal(got.policy_logits, want.policy_logits) and torch.equal(got.value, want.value))
        self.assertIsNone(model._term)
        self.assertRefuses(ValueError, 'exactly the declared observation blocks', torch_forward, model, inputs, {})
        self.assertTrue(torch.equal(torch_forward(model, inputs, blocks).value, want.value))   # a refusal frees the model

    def test_a_concurrent_forward_is_refused_and_the_running_one_is_unchanged(self):
        import torch
        from pokezero.v6_model import BUSY_REFUSAL
        config = model_config()
        model = built_model(config, nonzero=True)
        inputs, blocks = actor_inputs(2), block_data(2, config.declaration)
        want, inside, leave, got = torch_forward(model, inputs, blocks), threading.Event(), threading.Event(), []

        def wait(module, arguments):
            inside.set()
            leave.wait(60)
        hook = model.v5.numeric_projection.register_forward_pre_hook(wait)
        worker = threading.Thread(target=lambda: got.append(torch_forward(model, inputs, blocks)))
        worker.start()
        try:
            self.assertTrue(inside.wait(60))
            self.assertRefuses(RuntimeError, BUSY_REFUSAL, torch_forward, model, inputs, blocks)
        finally:
            leave.set()
            worker.join(60)
            hook.remove()   # after the worker has left the hook
        self.assertEqual(len(got), 1)
        self.assertTrue(torch.equal(got[0].policy_logits, want.policy_logits))


@unittest.skipUnless(HAS_TORCH, 'requires Torch')
class TrainingTests(contract.RefusalAssertions, unittest.TestCase):
    ADDRESSES = tuple(v5_contract.DecisionAddress(100, 9 + index, 0) for index in range(2))   # data_fixture.row's

    def batch(self, config, known=(False,)):
        """One row per entry of ``known``: whether that decision has the fixture's plain opponent label (MOVE:surf)."""
        rows = [data_fixture.row(index, status='COMPLETE') for index in range(len(known))]
        rows = [row if has else replace(row, labels=replace(row.labels, opponent_next_action=None))
                for row, has in zip(rows, known)]
        n = len(rows)
        base = replace(data_fixture.base_batch(rows), ppo_advantages=(.25, -.5)[:n], ppo_value_targets=(.4, .1)[:n],
                       returns=(1.,) * n)
        made = v5_data.attach_batch(base, rows)
        columns = dict(made.v5_columns, category_vocabulary_sha256=config.base.category_vocabulary_sha256)
        return v6_data.V6Batch(replace(made, v5_columns=MappingProxyType(columns)), config.declaration,
                               block_data(n, config.declaration))

    def labels(self, config, *actions):
        from pokezero import v6_training as training
        return training.opponent_labels(config, self.ADDRESSES[:len(actions)], actions)

    def test_labels_join_by_address_and_not_by_position(self):
        from pokezero import v6_training as training
        config = model_config()
        batch = self.batch(config, (True, False))
        fly = config.opponent_classes.index('MOVE:fly')
        self.assertGreaterEqual(fly, len(fixtures.vocabulary().opponent_classes))
        for order in (1, -1):
            labels = training.opponent_labels(config, self.ADDRESSES[::order], ('MOVE:surf', 'MOVE:fly')[::order])
            joined = training._joined_targets(labels, batch, config)
            self.assertEqual((joined.dtype, joined.tolist()), (np.dtype('int64'), [0, fly]))
        unknown = self.labels(config, 'MOVE:surf', None)
        self.assertEqual((unknown.labelled, unknown.targets), ((True, False), (0, -1)))
        self.assertEqual(training._joined_targets(unknown, batch, config).tolist(), [0, -1])

    def test_label_joins_are_refused_unless_complete_and_consistent(self):
        from pokezero import v6_training as training
        config = model_config()
        batch, join = self.batch(config, (True, False)), training._joined_targets
        good = self.labels(config, 'MOVE:surf', 'MOVE:fly')
        plain = len(fixtures.vocabulary().opponent_classes)
        reordered = (good.classes[1], good.classes[0]) + good.classes[2:]
        appended = good.classes[:plain] + good.classes[plain:][::-1]
        far = replace(good, addresses=((100, 9, 0), (100, 99, 0)))
        for wrong, message in (
                (self.labels(config, 'MOVE:surf'), 'decisions without a label entry [(100, 10, 0)]'),
                (far, 'entries for no decision [(100, 99, 0)]'),
                (replace(good, classes=reordered), 'another class order'),          # the plain prefix
                (replace(good, classes=appended), 'another class order'),           # the appended part
                (replace(good, declaration_sha256='0' * 64), 'another declaration'),
                (replace(good, addresses=good.addresses[::-1]), training.CONTRADICTION),   # two decisions swapped
                (self.labels(config, 'MOVE:recover', 'MOVE:fly'), training.CONTRADICTION),
                (self.labels(config, None, 'MOVE:fly'), training.CONTRADICTION),
                (self.labels(config, 'MOVE:fly', 'MOVE:fly'), training.CONTRADICTION),
                (self.labels(config, 'MOVE:surf', 'MOVE:recover'), training.CONTRADICTION),
                (None, 'an OpponentLabels record is required'),
                (np.array([0, plain]), 'an OpponentLabels record is required')):
            self.assertRefuses(ValueError, message, join, wrong, batch, config)
        without = model_config(keys=('slot.v1',))
        self.assertIsNone(join(None, batch, without))
        self.assertRefuses(ValueError, 'read only with labels.appended.v1', join, good, batch, without)

    def test_a_label_record_is_checked_and_immutable(self):
        from pokezero import v6_training as training
        config = model_config()
        good = self.labels(config, 'MOVE:surf', None)
        for change, message in (
                (dict(addresses=good.addresses[:1] * 2), 'a decision address repeats'),
                (dict(addresses=list(good.addresses)), 'every column is a tuple'),
                (dict(addresses=good.addresses[:1]), 'per decision'),
                (dict(addresses=((100, 9, 2), (100, 10, 0))), 'original owner0/1'),
                (dict(targets=(-1, -1)), 'a known action has a class index'),
                (dict(targets=(0, 0)), 'a known action has a class index'),
                (dict(targets=(len(good.classes), -1)), 'a known action has a class index'),
                (dict(targets=(True, -1)), 'a known action has a class index'),
                (dict(classes=good.classes + good.classes[:1]), 'distinct class names')):
            self.assertRefuses(ValueError, message, replace, good, **change)
        with self.assertRaises(AttributeError):
            good.targets = (1, -1)
        self.assertRefuses(ValueError, v6_labels.NO_CLASS, self.labels, config, 'MOVE:notamove')
        self.assertRefuses(ValueError, 'typed decision addresses', training.opponent_labels, config, [(100, 9, 0)], [None])

    def test_a_step_an_evaluation_and_a_checkpoint(self):
        import torch
        from pokezero import v6_training as training
        from pokezero.v5_loss import V5LossConfig
        config = model_config()
        model = built_model(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        self.assertRefuses(ValueError, 'an OpponentLabels record is required', training.train_step, model,
                           self.batch(config), optimizer, V5LossConfig(), expected_rows=1)
        given = dict(expected_rows=1, labels=self.labels(config, 'MOVE:fly'))   # an appended class
        metrics = training.train_step(model, self.batch(config), optimizer, V5LossConfig(), **given)
        self.assertEqual(metrics['opponent_action_loss_count'], 1)
        self.assertTrue(np.isfinite(metrics['loss']))
        for name, value in model.v6.items():
            self.assertTrue(value.detach().any(), name)   # every zero-start output weight moved in one step
        after = training.evaluate(model, self.batch(config), V5LossConfig(), **given)
        self.assertTrue(np.isfinite(after['loss']))
        self.assertNotEqual(after['opponent_action_loss'], metrics['opponent_action_loss'])   # the step changed the model
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'v6.pt'
            digest = training.save_checkpoint(path, model)
            self.assertRefuses(FileExistsError, '', training.save_checkpoint, path, model)
            load = dict(expected_checkpoint_sha256=digest)
            loaded = training.load_checkpoint(path, config, **load)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)
            self.assertRefuses(ValueError, 'not the one the caller expects', training.load_checkpoint, path, config,
                               **dict(load, expected_checkpoint_sha256='0' * 64))
            other = model_config(keys=ADMITTABLE[:3] + ADMITTABLE[4:])
            self.assertRefuses(ValueError, 'another configuration or declaration', training.load_checkpoint, path, other, **load)
            from gpu_engine import v5_model
            with self.assertRaises(ValueError):   # no v5 loader takes it
                v5_model.export(path, Path(folder) / 'out.npz', expected_checkpoint_sha256=digest, enable_v5=True)

    def test_a_checkpoint_is_checked_whole_before_it_is_loaded(self):
        import hashlib
        import torch
        from pokezero import v6_training as training
        config = model_config()
        model = built_model(config)
        label, head = 'v6.labels_appended_v1_bias', 'v5.opponent_semantic_head.weight'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'v6.pt'
            training.save_checkpoint(path, model)
            payload = torch.load(io.BytesIO(path.read_bytes()), map_location='cpu', weights_only=True)

            def load(change):
                state = {name: value.clone() for name, value in payload['state_dict'].items()}
                change(state)
                data = io.BytesIO()
                torch.save(dict(payload, state_dict=state), data)
                path.write_bytes(data.getvalue())
                return training.load_checkpoint(path, config, expected_checkpoint_sha256=hashlib.sha256(
                    data.getvalue()).hexdigest())
            load(lambda state: None)   # control
            for name in (label, head, 'v6.slot_v1_up'):
                for change in (lambda s, n=name: s.update({n: s[n].double()}), lambda s, n=name: s.update({n: s[n].half()}),
                               lambda s, n=name: s[n].view(-1)[:1].fill_(float('nan')),
                               lambda s, n=name: s[n].view(-1)[:1].fill_(float('inf')),
                               lambda s, n=name: s.update({n: s[n][:-1].clone()})):
                    self.assertRefuses(ValueError, 'finite float32 checkpoint tensor shape required: ' + name, load, change)
            self.assertRefuses(ValueError, 'v6 tensor keys differ', load, lambda s: s.pop(label))
            self.assertRefuses(ValueError, 'v6 tensor keys differ', load, lambda s: s.update(extra=torch.zeros(1)))
            self.assertRefuses(ValueError, 'another property table', load, lambda s: s['property_table'].mul_(2))
            self.assertRefuses(ValueError, 'value-bin centers', load, lambda s: s['v5.value_centers'].mul_(2))

    def test_the_batch_is_the_models_own(self):
        from pokezero import v6_training as training
        config = model_config()
        self.assertRefuses(ValueError, training.BATCH_REFUSAL, training.batch_tensors, self.batch(config), config,
                           expected_rows=2)
        other = model_config(keys=ADMITTABLE[:-1])
        self.assertRefuses(ValueError, training.BATCH_REFUSAL, training.batch_tensors, self.batch(other), config,
                           expected_rows=1)
        self.assertRefuses(ValueError, 'a V6Batch is required', training.batch_tensors, training_fixture.batch(), config,
                           expected_rows=1)

    def test_each_entry_point_requires_its_purpose(self):
        import torch
        from pokezero import v6_training as training
        from pokezero.v5_loss import V5LossConfig
        config = model_config('serving')
        model = built_model(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        self.assertRefuses(ValueError, gate.PURPOSE_REFUSAL, training.train_step, model, self.batch(config), optimizer,
                           V5LossConfig(), expected_rows=1)
        self.assertRefuses(ValueError, gate.PURPOSE_REFUSAL, training.evaluate, model, self.batch(config), V5LossConfig(),
                           expected_rows=1)
        self.assertRefuses(ValueError, gate.PURPOSE_REFUSAL, training.save_checkpoint, 'never-written', model)


@unittest.skipUnless(HAS_TORCH and HAS_JAX, 'requires Torch and JAX')
class JaxActorTests(contract.RefusalAssertions, unittest.TestCase):
    def actor(self, *, nonzero, purpose='serving', keys=ADMITTABLE, labels=None):
        from gpu_engine import v6_model
        config = model_config(purpose, keys, labels=labels)
        model = built_model(config, nonzero=nonzero)
        return v6_model.load_actor(state_arrays(model), config), model

    def test_zero_weights_equal_v5s_jax_forward(self):
        from gpu_engine import v5_model, v6_model
        actor, _ = self.actor(nonzero=False)
        inputs = prepared_inputs(3, actor.config)
        got = v6_model.forward(actor, inputs, self.device(block_data(3, actor.config.declaration)))
        want = v5_model.forward(actor.v5, inputs, actor.config.base)
        self.assertTrue(np.asarray(got.valid).all())
        for name in want._fields:
            np.testing.assert_array_equal(np.asarray(getattr(got, name)), np.asarray(getattr(want, name)), name)

    def device(self, blocks):
        import jax.numpy as j
        return {k: j.asarray(v, j.int32 if v.dtype == np.int64 else None) for k, v in blocks.items()}

    def test_non_zero_weights_equal_torch_under_jit(self):
        import jax
        from gpu_engine import v6_model
        allow_bag(self)
        actor, model = self.actor(nonzero=True, keys=WITH_BAG)
        inputs, blocks = actor_inputs(3), block_data(3, actor.config.declaration)
        prepared = prepared_inputs(3, actor.config)
        got = jax.jit(lambda i, b: v6_model.forward(actor, i, b))(prepared, self.device(blocks))
        want = torch_forward(model, inputs, blocks)
        for name in ('policy_logits', 'value', 'value_logits'):
            np.testing.assert_allclose(np.asarray(getattr(got, name)), getattr(want, name).numpy(), atol=2e-5, rtol=2e-5,
                                       err_msg=name)

    def test_a_bad_block_row_is_invalid_and_the_others_are_not(self):
        from gpu_engine import v6_model
        allow_bag(self)
        actor, _ = self.actor(nonzero=True, keys=WITH_BAG)
        prepared = prepared_inputs(3, actor.config)
        blocks = block_data(3, actor.config.declaration)
        blocks['bag.overflow.v1'][0, 1, 0] = ROWS
        blocks['state.side_timers.v1'][1, 5, 0] = 1   # outside the field token
        out = v6_model.forward(actor, prepared, self.device(blocks))
        self.assertEqual(np.asarray(out.valid).tolist(), [False, False, True])
        self.assertTrue(np.isnan(np.asarray(out.value)[:2]).all() and np.isfinite(np.asarray(out.value)[2]))
        self.assertRefuses(ValueError, 'exactly the declared observation blocks', v6_model.forward, actor, prepared, {})

    def test_loading_is_strict(self):
        from gpu_engine import v6_model
        actor, model = self.actor(nonzero=False)
        state, config = state_arrays(model), actor.config
        self.assertFalse(any(name.startswith('labels_') for name in actor.v6))   # a training label never reaches play
        missing = {k: v for k, v in state.items() if k != 'v6.' + parameter_name('state.side_timers.v1')}
        self.assertRefuses(ValueError, 'v6 tensor keys differ', v6_model.load_actor, missing, config)
        self.assertRefuses(ValueError, 'another property table', v6_model.load_actor,
                           dict(state, property_table=state['property_table'] * 2), config)
        self.assertRefuses(ValueError, 'no damage-calculator layer', v6_model.load_actor,
                           dict(state, **{'v5.calc_projection.weight': np.zeros(1, np.float32)}), config)
        self.assertRefuses(ValueError, 'a v6 model configuration', v6_model.load_actor, state, config.base)

    def test_tensors_an_actor_drops_are_checked_too(self):
        from gpu_engine import v6_model
        actor, model = self.actor(nonzero=False)
        state = state_arrays(model)
        for name in ('v6.labels_appended_v1_weight', 'v6.labels_appended_v1_bias', 'v5.hidden_species_head.weight',
                     'v6.slot_v1_up'):
            bad = state[name].copy()
            bad.flat[0] = np.nan
            for wrong in (state[name].astype(np.float64), state[name].astype(np.float16), bad, state[name][:-1]):
                self.assertRefuses(ValueError, 'tensor shape required: ' + name.removeprefix('v5.'), v6_model.load_actor,
                                   dict(state, **{name: wrong}), actor.config)

    def test_an_actor_owns_its_tensors(self):
        from gpu_engine import v6_model
        _, model = self.actor(nonzero=True)
        state = state_arrays(model)
        before = {name: value.copy() for name, value in state.items()}
        actor = v6_model.load_actor(state, model.config)
        for value in state.values():
            value.fill(7)
        for name, value in actor.v5.items():
            np.testing.assert_array_equal(np.asarray(value), before['v5.' + name], name)
        for name, value in actor.v6.items():
            np.testing.assert_array_equal(np.asarray(value), before['v6.' + name], name)
        np.testing.assert_array_equal(np.asarray(actor.property_table), before['property_table'])

    # ---- collection ----
    def source(self, *, reverse=False):
        """A compiled literal set source: three Blissey variants and two Swampert ones (not a Showdown source)."""
        from gpu_engine import public_belief
        from pokezero.randbat import (Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant,
                                      RandbatSourceMetadata)
        facts = (('Leftovers', ('Surf',)), ('', ('Surf', 'Rest')), ('Leftovers', ('Rest',)))

        def universe(species, count):
            rows = tuple(Gen3RandbatVariant(f'{species}-{i}', 'set', species, 'role', 80, moves, 'Natural Cure', item)
                         for i, (item, moves) in enumerate(facts[:count]))
            return Gen3RandbatSpeciesUniverse(species, 80, rows[::-1] if reverse else rows)
        raw = Gen3RandbatSource(RandbatSourceMetadata('gen3randombattle', 3, None, None, None, '0' * 16),
                                {'blissey': universe('Blissey', 3), 'swampert': universe('Swampert', 2)})
        labels = v5_contract.LabelVocabulary.from_public_source(raw, move_ids=fixtures.vocabulary().moves,
                                                                expected_source_hash='0' * 16)
        return public_belief.compile_source(raw), labels

    def collector(self, keys=ADMITTABLE):
        from gpu_engine import v6_collection
        source, labels = self.source()
        actor, _ = self.actor(nonzero=True, purpose='training', keys=keys, labels=labels)
        return v6_collection.V6Collector(actor, source=source)

    def step(self, n=6):
        from gpu_engine import v6_collection
        rng = np.random.default_rng(11)
        owners = np.array([0, 0, 1, 0, 1, 0][:n], np.int32)
        inputs = actor_inputs(n)
        inputs['categorical_ids'][:, 0, 7:13, 9:33] = SlotTests().fixture()[2]
        volatiles = rng.random((n, 12, len(VOLATILES))) < .4
        volatiles[..., 0] = False

        def lanes():
            out = np.zeros((n, 6, 64), np.float32)
            out[..., :3] = rng.dirichlet(np.ones(3), (n, 6))
            return out
        source, labels = self.source()
        upstream = v6_collection.Upstream(
            v5_contract.TRAINING_CONTRACT_SCHEMA, v5_contract.OBSERVATION_SCHEMA_VERSION_V5, bound().category_sha256,
            labels.sha256, 'PUBLIC', np.asarray(source.device.binding).astype('>u4').tobytes().hex(),
            np.ones(n, bool), np.zeros(n, np.int32))
        return v6_collection.Step(
            upstream=upstream,
            producers={name: rng.integers(0, 6, (n, 2, 2)).astype(np.int32) for name in ('screens', 'team_guards')},
            observers=owners, addresses=np.array([[7, 2 ** 33 + i, o] for i, o in enumerate(owners)], np.int64),
            inputs=inputs, legal=np.ones((n, 9), bool), species=np.ones((n, 6), np.int32), posterior=lanes(),
            prior=lanes(), volatiles=volatiles)

    def test_one_selection_keeps_every_row_with_its_own_decision(self):
        """Several decisions of the SAME owner in one batch: each selected row's address, blocks and value are what that
        step row gives when it is selected alone."""
        import jax
        allow_bag(self)   # so that all three writer calls run
        collector, step = self.collector(WITH_BAG), self.step()
        mask, key = np.array([False, True, True, True, False, True]), jax.random.PRNGKey(0)
        out = collector.decide(step, mask, key)
        names = bound().volatile_rows(VOLATILES)
        held = [int(names[k]) for k in np.flatnonzero(step.volatiles[1, 0])]
        self.assertEqual(out.blocks['bag.overflow.v1'][0, 1].tolist(), (held[6:12] + [0] * 6)[:6])
        self.assertEqual(out.selection.tolist(), [1, 2, 3, 5])
        self.assertEqual(out.addresses.tolist(), step.addresses[[1, 2, 3, 5]].tolist())
        self.assertGreater(np.sum(out.addresses[:, 2] == 0), 1)
        self.assertEqual({k: v.dtype for k, v in out.blocks.items()}, {
            'slot.v1': np.dtype('float32'), 'state.side_timers.v1': np.dtype('float32'), 'bag.overflow.v1': np.dtype('int64')})
        for i, row in enumerate(out.selection):
            alone = collector.decide(step, np.arange(6) == row, key)
            self.assertEqual(alone.addresses.tolist(), [step.addresses[row].tolist()])
            for name in out.blocks:
                np.testing.assert_array_equal(alone.blocks[name][0], out.blocks[name][i], name)
            np.testing.assert_allclose(alone.values[0], out.values[i], atol=1e-5)
        timers, own = out.blocks['state.side_timers.v1'], step.producers['screens'][1, 0]
        columns = v6_catalogue.live_block('state.side_timers.v1').v6_columns
        self.assertEqual(timers[0, 0, columns.index('own_reflect_turns')], ref.quotient_table()[5, own[0]])
        self.assertTrue(((out.probabilities > 0) & (out.probabilities <= 1)).all())
        self.assertIsNone(collector.decide(step, np.zeros(6, bool), key))

    def test_collection_refusals(self):
        import jax
        from gpu_engine import v6_collection
        collector, step, key = self.collector(), self.step(), jax.random.PRNGKey(0)
        every = np.ones(6, bool)
        self.assertRefuses(ValueError, 'one row per possible decision', collector.decide,
                           step._replace(addresses=step.addresses[1:]), every, key)
        self.assertRefuses(ValueError, 'one row per possible decision', collector.decide, step, np.ones(6, np.int32), key)
        self.assertRefuses(ValueError, 'a Step is required', collector.decide, tuple(step), every, key)
        self.assertRefuses(ValueError, 'observer side', collector.decide, step._replace(observers=1 - step.observers), every, key)
        late = {k: v + 6 for k, v in step.producers.items()}
        self.assertRefuses(ValueError, 'outside its declared range', collector.decide, step._replace(producers=late), every, key)
        self.assertRefuses(ValueError, 'both side-condition producers', collector.decide,
                           step._replace(producers={'screens': step.producers['screens']}), every, key)
        self.assertRefuses(ValueError, 'a legal action', collector.decide,
                           step._replace(legal=np.zeros((6, 9), bool)), every, key)
        self.assertRefuses(ValueError, 'a set source is given exactly', v6_collection.V6Collector, collector._actor)

    def refuses(self, step, message, *, mask=None, error=ValueError, collector=None):
        """``decide`` refuses the step, before the sampler is called."""
        import jax
        from gpu_engine import v6_collection
        collector = collector or self.collector()
        mask = np.ones(6, bool) if mask is None else mask
        with mock.patch.object(v6_collection.jax.random, 'categorical', side_effect=AssertionError('sampled')) as sample:
            self.assertRefuses(error, message, collector.decide, step, mask, jax.random.PRNGKey(0))
        sample.assert_not_called()

    def test_a_selected_row_with_an_upstream_error_is_refused(self):
        """Its actor tensors are finite and in range: only the stated error and admission say it is bad."""
        import jax
        from gpu_engine import v6_collection
        collector, step = self.collector(), self.step()
        collector.decide(step, np.ones(6, bool), jax.random.PRNGKey(0))   # control: the same tensors are taken
        error, admitted = np.zeros(6, np.int32), np.ones(6, bool)
        error[3], admitted[3] = 4, False
        for change in (dict(error=error), dict(admitted=admitted), dict(error=error, admitted=admitted)):
            wrong = step._replace(upstream=step.upstream._replace(**change))
            self.refuses(wrong, f'{v6_collection.UPSTREAM_REFUSAL}: step rows [3]', collector=collector)
            out = collector.decide(wrong, np.arange(6) != 3, jax.random.PRNGKey(0))   # the caller leaves it out itself
            self.assertEqual(out.selection.tolist(), [0, 1, 2, 4, 5])
        self.refuses(step._replace(upstream=step.upstream._replace(error=error.astype(np.int64))), 'its error int32',
                     collector=collector)
        self.refuses(step._replace(upstream=step.upstream._replace(error=error[1:])), 'one row per possible decision',
                     collector=collector)
        self.refuses(step._replace(upstream=None), 'the Upstream statement', collector=collector)

    def test_a_step_stated_under_other_identities_is_refused(self):
        from gpu_engine import v6_collection
        collector, step = self.collector(), self.step()
        same_size = v6_rows.category_identity(RowsTests().other_bases()['reordered'])
        namespaces = 'exact category/label namespaces'
        for change, message in (
                (dict(category_vocabulary_sha256=same_size), namespaces),
                (dict(category_vocabulary_sha256=bound(False).category_sha256), namespaces),
                (dict(label_vocabulary_sha256=fixtures.vocabulary().sha256), namespaces),
                (dict(schema=v6.TRAINING_CONTRACT_SCHEMA_V6), namespaces),
                (dict(observation_schema='pokezero.observation.v4'), namespaces),
                (dict(view='PRIVILEGED'), v6_collection.VIEW_REFUSAL),
                (dict(view=None), v6_collection.VIEW_REFUSAL),
                (dict(source_sha256='0' * 64), v6_collection.SOURCE_REFUSAL)):
            with self.subTest(change=change):
                self.refuses(step._replace(upstream=step.upstream._replace(**change)), message, collector=collector)

    def test_the_slot_source_is_the_one_the_labels_name(self):
        from gpu_engine import v6_collection
        source, labels = self.source()
        actor, _ = self.actor(nonzero=True, purpose='training', labels=labels)
        for wrong in (self.source(reverse=True)[0], replace(source, variants=source.variants[:1] + source.variants[:0:-1]),
                      source.variants):
            self.assertRefuses(ValueError, v6_collection.SOURCE_REFUSAL, v6_collection.V6Collector, actor, source=wrong)
        collector = v6_collection.V6Collector(actor, source=source)
        with self.assertRaises(ValueError):
            collector._lane_rows.setflags(write=True)
        timers, _ = self.actor(nonzero=True, purpose='training', keys=('state.side_timers.v1',), labels=labels)
        self.assertRefuses(ValueError, 'a set source is given exactly', v6_collection.V6Collector, timers, source=source)

    def test_an_unselected_bad_row_changes_nothing(self):
        import jax
        from gpu_engine import v6_collection
        collector, step, key = self.collector(), self.step(), jax.random.PRNGKey(3)
        mask, bad = np.array([False, True, True, True, False, True]), [0, 4]
        want = collector.decide(step, mask, key)

        def spoiled(value, junk):
            out = np.array(value)
            out[bad] = junk
            return out
        junk = dict(categorical_ids=2 ** 32 + 1, numeric_features=np.nan, token_type_ids=-1, attention_mask=False,
                    history_mask=False)
        wrong = v6_collection.Step(
            producers={name: spoiled(value, 99) for name, value in step.producers.items()},
            observers=spoiled(step.observers, 7), addresses=spoiled(step.addresses, -1),
            inputs={name: spoiled(value, junk[name]) for name, value in step.inputs.items()},
            legal=spoiled(step.legal, False), species=spoiled(step.species, 99), posterior=spoiled(step.posterior, np.nan),
            prior=spoiled(step.prior, -1), volatiles=spoiled(step.volatiles, True),
            upstream=step.upstream._replace(admitted=spoiled(step.upstream.admitted, False),
                                            error=spoiled(step.upstream.error, 9)))
        got = collector.decide(wrong, mask, key)
        for name in ('selection', 'addresses', 'actions', 'probabilities', 'values'):
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name), name)
        self.assertEqual(set(got.blocks), set(want.blocks))
        for name in want.blocks:
            np.testing.assert_array_equal(got.blocks[name], want.blocks[name], name)
        self.refuses(wrong, v6_collection.UPSTREAM_REFUSAL, collector=collector)

    def test_ids_are_checked_before_they_are_narrowed(self):
        from gpu_engine import v6_collection
        collector, step = self.collector(), self.step()
        integer, outside = v6_collection.INTEGER_REFUSAL, v6_collection.RANGE_REFUSAL
        wrapped = 2 ** 32 + 1   # int32 would hold 1: a valid name row, role and species
        self.assertEqual(int(np.array([wrapped]).astype(np.int32)[0]), 1)

        def put(value, at, new, dtype=None):
            out = np.array(value, dtype)
            out[at] = new
            return out
        cats, roles, species = step.inputs['categorical_ids'], step.inputs['token_type_ids'], step.species
        given = lambda **change: step._replace(inputs=dict(step.inputs, **change))
        cases = [(given(categorical_ids=put(cats, (2, 0, 3, 4), value)), outside, ValueError) for value in (wrapped, ROWS, -1)]
        cases += [(given(token_type_ids=put(roles, (2, 0, 3), value)), outside, ValueError) for value in (wrapped, 16, -1)]
        cases += [(step._replace(species=put(species, (2, 3), value, np.int64)), outside, ValueError)
                  for value in (wrapped, 3, -1)]
        cases += [(given(categorical_ids=cats.astype(np.float32)), integer, TypeError),
                  (given(categorical_ids=cats.astype(np.uint32)), integer, TypeError),
                  (given(token_type_ids=roles.astype(np.float64)), integer, TypeError),
                  (step._replace(species=species.astype(np.float32)), integer, TypeError),
                  (step._replace(species=species.astype(bool)), integer, TypeError)]
        numeric = step.inputs['numeric_features']
        cases += [(given(numeric_features=numeric.astype(np.float64)), v6_collection.FLOAT_REFUSAL, ValueError),
                  (given(numeric_features=put(numeric, (2, 0, 3, 4), np.nan)), v6_collection.FLOAT_REFUSAL, ValueError),
                  (given(attention_mask=step.inputs['attention_mask'].astype(np.int32)), 'a bool array', ValueError),
                  (step._replace(posterior=put(step.posterior, (2, 3, 0), np.nan)), v6_collection.FLOAT_REFUSAL, ValueError),
                  (step._replace(prior=put(step.prior, (2, 3, 0), -.5)), 'a lane weight is negative', ValueError),
                  (step._replace(prior=put(step.prior, (2, 3, 3), .5)), 'its species does not have', ValueError),
                  (step._replace(species=put(species, (2, 3), 2)), 'its species does not have', ValueError)]
        for number, (wrong, message, error) in enumerate(cases):
            with self.subTest(number=number):
                self.refuses(wrong, message, error=error, collector=collector)
        for value in (wrapped, ROWS, -1):   # the check every int64 block goes through
            self.assertRefuses(ValueError, outside, v6_collection._ids, np.array([[value]]), 'bag', ROWS)

    def test_a_non_finite_actor_output_is_refused(self):
        import jax
        from gpu_engine import v5_model, v6_collection
        collector, step = self.collector(), self.step()
        clean = v5_model.Output(np.zeros((6, 9), np.float32), np.zeros(6, np.float32), None, np.ones(6, bool))
        collector._forward = lambda *arguments: clean
        collector.decide(step, np.ones(6, bool), jax.random.PRNGKey(0))   # control
        for name, at in (('policy_logits', (2, 5)), ('value', 2)):
            for bad in (np.nan, np.inf, -np.inf):
                value = np.array(getattr(clean, name))
                value[at] = bad
                collector._forward = lambda *arguments, out=clean._replace(**{name: value}): out
                self.refuses(step, f'{v6_collection.ACTOR_REFUSAL}: step rows [2]', collector=collector)

    def test_side_counters_are_int32_at_the_engine_leaf(self):
        from gpu_engine import v6_collection
        names = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
        leaves = {name: np.array([[i, i + 1]], np.int32) for i, name in enumerate(names)}
        made = v6_collection.side_condition_producers(SimpleNamespace(**leaves))
        self.assertEqual({k: v.tolist() for k, v in made.items()}, {'screens': [[[0, 1], [1, 2]]], 'team_guards': [[[2, 3], [3, 4]]]})
        for name in names:
            wide = SimpleNamespace(**dict(leaves, **{name: leaves[name].astype(np.int64)}))
            self.assertRefuses(TypeError, v6_collection.COUNTER_REFUSAL, v6_collection.side_condition_producers, wide)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RealObservationTests(contract.RefusalAssertions, unittest.TestCase):
    """The real retained public path into the collector: a public protocol fold, the v4 encoder, the v5 adapter, then
    ``observed_step`` and ``decide``. The catalog's plain vocabulary is that fixture's own, so its base identity is declared
    for this class only; the declaration has no rows block, because no encoder accepts an extended vocabulary."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v5_observation as observations
        from gpu_engine import v5_model, v6_collection, v6_model
        observations.V5ObservationTests.setUpClass()
        cls.real = observations.V5ObservationTests()
        given = cls.real.catalog.vocabulary
        identity = groups.base_identity(given)
        patch = mock.patch.object(groups, 'declared_base_identity', lambda **configuration: identity)
        patch.start()
        cls.addClassCleanup(patch.stop)
        cls.held = v6_rows.bind_vocabulary(given)
        base = cls.real.adapter.model_config
        config = V6ModelConfig(base, admitted(keys=('slot.v1', 'state.side_timers.v1')), cls.held)
        rng = np.random.default_rng(2)
        shapes = {'v5.' + n: s for n, s in v5_model.shapes(base, include_auxiliary=True).items()}
        shapes.update({'v6.' + n: s for n, s in parameter_shapes(config).items()})
        state = {name: rng.normal(0, .1, shape).astype(np.float32) for name, shape in shapes.items()}
        edges = np.linspace(-1, 1, base.value_bins + 1, dtype=np.float32)
        state['v5.value_centers'] = (edges[:-1] + edges[1:]) / 2
        cls.collector = v6_collection.V6Collector(v6_model.load_actor(state, config), source=cls.real.catalog.source)

    def step(self, second=None):
        """One public state seen by both owners; ``second`` replaces owner 1's observation."""
        import jax.numpy as j
        from gpu_engine import state as engine, v6_collection
        made = [self.real.append(0), self.real.append(1) if second is None else second]
        observation = type(made[0])(*(j.concatenate(parts) for parts in zip(*made)))
        battle = engine.empty_state(1)._replace(reflect_counter=j.asarray([[3, 0]], j.int32))
        producers = {name: np.repeat(value, 2, axis=0)
                     for name, value in v6_collection.side_condition_producers(battle).items()}
        return v6_collection.observed_step(
            observation, self.real.adapter, producers=producers, observers=np.array([0, 1], np.int32),
            addresses=np.array([[1, 5, 0], [1, 5, 1]], np.int64), species=np.asarray(self.real.state.beliefs.species)[0])

    def test_a_real_public_observation_is_collected(self):
        import jax
        step = self.step()
        self.assertEqual(np.asarray(step.upstream.error).tolist(), [0, 0])
        out = self.collector.decide(step, np.ones(2, bool), jax.random.PRNGKey(0))
        self.assertEqual(out.addresses.tolist(), [[1, 5, 0], [1, 5, 1]])
        self.assertTrue(np.asarray(step.legal)[[0, 1], out.actions].all())
        self.assertTrue(np.isfinite(out.values).all() and (out.probabilities > 0).all())
        column = v6_catalogue.live_block('state.side_timers.v1').v6_columns.index('own_reflect_turns')
        self.assertEqual(out.blocks['state.side_timers.v1'][:, 0, column].tolist(), [ref.quotient_table()[5, 3], 0])
        want, variants = np.zeros((2, 6, 24, 2), np.float32), self.real.catalog.source.variants
        plain = lambda name: ''.join(c for c in name.lower() if c.isalnum())
        for row, slot, bucket in np.ndindex(2, 6, 24):
            token = int(np.asarray(step.inputs['categorical_ids'])[row, 0, 7 + slot, 9 + bucket])
            for lane, variant in enumerate(variants[int(step.species[row, slot])]):
                named = {'belief:possible_ability:' + plain(variant.ability), 'belief:possible_item:' + plain(variant.item)}
                named |= {'belief:possible_move:' + plain(move) for move in variant.moves}
                if token and token in {self.held.index.get(name) for name in named}:
                    want[row, slot, bucket] += (step.posterior[row, slot, lane], step.prior[row, slot, lane])
        np.testing.assert_allclose(out.blocks['slot.v1'], want, atol=1e-6, rtol=0)
        self.assertTrue(want[0].any() and want[1].any())

    def test_a_row_the_real_encoder_refuses_is_refused_here(self):
        import jax
        from gpu_engine import v6_collection
        encoded, key = self.real.encoded[1], jax.random.PRNGKey(0)
        bad = self.step(self.real.append(1, encoded=encoded._replace(observation=encoded.observation._replace(
            admitted=self.real.j.asarray([False])))))
        self.assertNotEqual(int(np.asarray(bad.upstream.error)[1]), 0)
        self.assertRefuses(ValueError, f'{v6_collection.UPSTREAM_REFUSAL}: step rows [1]', self.collector.decide, bad,
                           np.ones(2, bool), key)
        first = np.array([True, False])
        got, want = (self.collector.decide(step, first, key) for step in (bad, self.step()))
        for name in ('actions', 'probabilities', 'values'):
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name), name)

    def test_the_source_of_another_catalog_is_refused(self):
        from gpu_engine import v6_collection
        source = self.real.catalog.source
        reordered = replace(source, variants=tuple(lanes[::-1] for lanes in source.variants))
        self.assertRefuses(ValueError, v6_collection.SOURCE_REFUSAL, v6_collection.V6Collector, self.collector._actor,
                           source=reordered)


@unittest.skipUnless(group_tests.HAS_SHOWDOWN, 'needs a built Showdown checkout')
class RealVocabularyTests(contract.RefusalAssertions, unittest.TestCase):
    def setUp(self):   # the committed declaration, not the synthetic one
        patch = mock.patch.object(groups, 'declared_base_identity', REAL_DECLARED_BASE)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_real_vocabulary_binds_and_a_reordered_one_does_not(self):
        from pokezero import randbat_vocab
        made = randbat_vocab.gen3_category_vocabulary(group_tests.ROOT, include_feature_pack_v4=True,
                                                      include_gen3_universe=True, extension_groups=3)
        self.assertEqual(v6_rows.bind_vocabulary(made).size, made.size)
        self.assertEqual(v6_rows.bind_vocabulary(made.without_extension()).size, made.base_size)
        swapped = ExtendedCategoryVocabulary(tokens=(made.tokens[1], made.tokens[0]) + made.tokens[2:],
                                             oov_buckets=made.oov_buckets, aliases=made.aliases, extension=made.extension)
        self.assertEqual(swapped.size, made.size)
        self.assertRefuses(ValueError, v6_rows.BASE_REFUSAL, v6_rows.bind_vocabulary, swapped)

    def test_the_real_vocabulary_has_every_row_and_a_property_table(self):
        from pokezero import randbat_vocab
        made = randbat_vocab.gen3_category_vocabulary(group_tests.ROOT, include_feature_pack_v4=True,
                                                      include_gen3_universe=True, extension_groups=3)
        self.assertEqual(len(made.extension), 898)
        self.assertEqual(dict(v6_rows.row_index(made)), dict(_extended_row_index(made)))
        self.assertEqual(v6_rows.unknown_row_map(made).shape, (made.size,))
        self.assertTrue(np.isfinite(v6_property.property_table(made)).all())


if __name__ == '__main__':
    unittest.main()
