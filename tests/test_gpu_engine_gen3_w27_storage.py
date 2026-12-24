"""Gen 3 batch W27 storage: the appended bounce_accuracy stream, its saved copy and every registration.

WIRE-RULINGS M15.R6 / G9, X12, X13. The stream: ChanceInputs.bounce_accuracy [B,2] int32, bound 100, salt 4582575,
appended after W26's conversion_type; the saved copy: BattleState.bounce_accuracy_draws [B,2] int32 (default 0), appended after
conversion_type_draws, indexed by the reflecting holder. Consumers read both by name, never by position. Saved-copy policy (the
random_power / residual_ties / multihit rule): a resumed step replays the state's copy, a suspended successor saves the
value it used, every other successor saves 0; a repeated suspension keeps the original draw.

Registrations under test: finite_law.COORDINATES / chance_fields, fidelity.py and v2e_regress.py mirrors,
ordinary_law.JAX_ONLY_CHANCE / BANK / CAPSULE, engine_baton_pass_callbacks.SUSPENSION_FIELDS, the keyword-only
conditioned_future._complete_key bank, future_state policies, finite_gameplay_comparison layouts, ordinary_panel's
historical decoder, table_gate's added leaf and generation, phase_d_tail.SAVED_OPERANDS, pending_chance._Residual, the
name-keyed consumers and v2e_diff's CUDA deferred set. ManifestStepTests binds the whole W05 -> W27 layout step with the
integration manifests' own readers.
"""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))
SALT, BOUND = 4582575, 100


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LayoutTests(unittest.TestCase):
    def test_appended_by_name_after_the_w05_fields(self):
        from gpu_engine import transition
        from gpu_engine.state import BattleState
        fields = list(BattleState._fields)
        self.assertEqual(fields.count('bounce_accuracy_draws'), 1)
        self.assertEqual(fields.index('bounce_accuracy_draws'), fields.index('conversion_type_draws') + 1)
        self.assertEqual(fields[-7], 'bounce_accuracy_draws')
        chance = list(transition.ChanceInputs._fields)
        self.assertEqual(chance.count('bounce_accuracy'), 1)
        self.assertEqual(chance.index('bounce_accuracy'), chance.index('conversion_type') + 1)
        self.assertEqual(chance[-3], 'bounce_accuracy')
        self.assertIsNone(transition.ChanceInputs._field_defaults['bounce_accuracy'])
        self.assertEqual(transition.MoveTable._fields[-2], 'reflect_steal')
        self.assertIsNone(transition.MoveTable._field_defaults['reflect_steal'])

    def test_empty_state_default(self):
        from gpu_engine.state import empty_state
        s = empty_state(3, seed=27)
        self.assertEqual(np.asarray(s.bounce_accuracy_draws).shape, (3, 2))
        self.assertEqual(np.asarray(s.bounce_accuracy_draws).dtype, np.int32)
        self.assertEqual(np.asarray(s.bounce_accuracy_draws).tolist(), [[0, 0]] * 3)


class ManifestStepTests(unittest.TestCase):
    """The W05 -> W27 step, read from the live source text (no JAX). tests/test_gpu_engine_gen3_int_wave2_manifest.py
    checks the unchanged prefix through W05; here the exact names after it, and that nothing else follows."""
    DELTA = {
        'battle_state': ('bounce_accuracy_draws',),
        'chance_inputs': ('bounce_accuracy',),
        'move_table': ('reflect_steal',),
        'coordinates': ('bounce_accuracy.0:100', 'bounce_accuracy.1:100'),
        'suspension_fields': ('bounce_accuracy_draws',),
        'storage_generations': ('bounce_accuracy_draws',),
        'key_banks': ('bounce_accuracy_draws',),
        'complete_key_kwonly': ('saved_bounce_accuracy',),
        'jax_only_chance': ('bounce_accuracy',),
    }

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_gen3_int_wave1_manifest as manifest
        import test_gpu_engine_gen3_int_wave2_manifest as wave2
        cls.manifest, cls.wave2 = manifest, wave2
        cls.live = wave2.before_wave13(wave2.extract2(manifest.read_tree))
        cls.before_w27 = {k: (v[:-len(cls.DELTA[k])] if k in cls.DELTA else v) for k, v in cls.live.items()}

    def problems(self, delta, live=None):
        return self.manifest.chain_problems(self.before_w27, self.live if live is None else live, ('W27',),
                                            {'W27': delta})

    def test_live_tree_is_w05_plus_exactly_the_w27_delta(self):
        self.assertEqual(self.manifest.apply_delta(self.before_w27, 'W27', self.DELTA), self.live)
        self.assertEqual(self.problems(self.DELTA), [])
        self.assertEqual((len(self.live['chance_inputs']), len(self.live['battle_state']), len(self.live['move_table'])),
                         (19, 121, 54))

    def test_a_dropped_edit_or_an_undeclared_append_is_rejected(self):
        for key, names in self.DELTA.items():
            for kept in (names[:n] for n in range(len(names))):
                delta = {k: v for k, v in self.DELTA.items() if k != key}
                if kept:
                    delta[key] = kept
                with self.subTest(dropped=key, kept=kept):
                    self.assertNotEqual(self.problems(delta), [])
            with self.subTest(appended=key):
                self.assertNotEqual(self.problems(self.DELTA, {**self.live, key: (*self.live[key], 'undeclared')}), [])

    def test_the_native_wire_never_enters_the_delta(self):
        self.assertEqual(set(self.DELTA) & set(self.manifest.INVARIANT), set())
        for key in self.manifest.INVARIANT:
            with self.subTest(key=key):
                self.assertEqual(self.live[key], self.wave2.W05_LAYOUT[key])


class FiniteLawTests(unittest.TestCase):
    def test_coordinates_and_chance_fields(self):
        from gpu_engine import finite_law as f
        names = [name for name, _ in f.COORDINATES]
        self.assertEqual(f.COORDINATES[-2:], (('bounce_accuracy.0', 100), ('bounce_accuracy.1', 100)))
        self.assertEqual(f.BOUNCE_ACCURACY_BOUND, BOUND)
        self.assertEqual(tuple(f.BOUNCE_ACCURACY_COORDINATES), ('bounce_accuracy.0', 'bounce_accuracy.1'))
        self.assertEqual(names.count('bounce_accuracy.0'), 1)
        values = {name: 0 for name in names}
        values['bounce_accuracy.0'], values['bounce_accuracy.1'] = 12, 87
        self.assertEqual(f.chance_fields(values)['bounce_accuracy'], [12, 87])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(unittest.TestCase):
    def test_distinct_salt_and_its_mirrors(self):
        from gpu_engine import fidelity, transition, v2e_regress
        self.assertEqual((transition.BOUNCE_ACCURACY_SALT, transition.BOUNCE_ACCURACY_BOUND), (SALT, BOUND))
        self.assertEqual((fidelity.BOUNCE_ACCURACY_SALT, fidelity.BOUNCE_ACCURACY_BOUND), (SALT, BOUND))
        self.assertEqual((v2e_regress.BOUNCE_ACCURACY_SALT, v2e_regress.BOUNCE_ACCURACY_BOUND), (SALT, BOUND))
        self.assertEqual(v2e_regress.BOUNCE_ACCURACY_DRAWS, 'state.bounce_accuracy_draws')
        others = {(module.__name__, name): getattr(module, name) for module in (transition, fidelity, v2e_regress)
                  for name in dir(module) if name.endswith('_SALT') and not name.startswith('BOUNCE_ACCURACY')}
        self.assertNotIn(SALT, set(v for v in others.values() if isinstance(v, int)), others)

    def test_exact_reference_sample(self):
        """The sample is fold_in(split key [:,1], 4582575) -> randint((2,), 0, 100), restated independently here, and it is
        what sample_chance_inputs returns."""
        import jax
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state = empty_state(4, seed=2727)
        state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
        split = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        want = jax.vmap(lambda k: jax.random.randint(jax.random.fold_in(k, SALT), (2,), 0, BOUND))(split)
        got = transition.bounce_accuracy_chance(split)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        sampled = transition.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(sampled.bounce_accuracy), np.asarray(want))
        self.assertEqual(np.asarray(sampled.bounce_accuracy).dtype, np.int32)
        self.assertTrue(((np.asarray(want) >= 0) & (np.asarray(want) < BOUND)).all())

    def test_predecessor_streams_are_bit_identical(self):
        """No positional regeneration: every pre-W13 stream against W13's independent literal reference (produced at the
        predecessor revision named there), and residual_ties and multihit against their own samplers."""
        import jax
        import jax.numpy as j
        import test_gpu_engine_gen3_w13 as w13
        from gpu_engine import multihit, transition
        from gpu_engine.state import empty_state
        state = empty_state(4, seed=1313)
        state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
        sampled = transition.sample_chance_inputs(state)
        for field in w13.PREDECESSOR_STREAM_FIELDS:
            with self.subTest(field=field):
                got = np.asarray(getattr(sampled, field))
                np.testing.assert_array_equal(got, np.asarray(w13.PREDECESSOR_STREAM_REFERENCE[field]).astype(got.dtype))
        split = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        np.testing.assert_array_equal(np.asarray(sampled.residual_ties), np.asarray(transition.residual_ties_chance(split)))
        np.testing.assert_array_equal(np.asarray(sampled.multihit), np.asarray(multihit.multihit_chance(split)))

    def test_none_equals_the_sampled_stream(self):
        import test_gpu_engine_gen3_w27 as w27
        harness = type('H', (w27.W27Harness, unittest.TestCase), {})
        harness.setUpClass()
        h = harness('setUpClass')
        import jax
        state = h.build([(w27.TOXIC, w27.FOE(w27.MAGICCOAT))] * 4)
        split = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        sampled = np.asarray(h.t.bounce_accuracy_chance(split))
        a = h.play(state, h.chance(4, bounce=sampled))
        b = h.play(state, h.chance(4)._replace(bounce_accuracy=None))
        np.testing.assert_array_equal(np.asarray(a.status), np.asarray(b.status))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SavedCopyTests(unittest.TestCase):
    """The W13 SuspendedReplayTests / RepeatedPauseTests constructions (Baton Pass pauses the turn), with the W27 table and
    a bounce_accuracy input. Mixed: paused and unpaused lanes in one batch. Repeated: the second pause keeps the original
    copy against a different fresh input."""
    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_gen3_w13 as w13
        import test_gpu_engine_gen3_w27 as w27
        cls.w13, cls.w27 = w13, w27
        cls.H = type('H', (w27.W27Harness, unittest.TestCase), {})
        cls.H.setUpClass()

    def setUp(self):
        self.h = self.H('setUpClass')

    B = np.asarray([[3, 97], [50, 1], [7, 7]], np.int32)
    C = np.asarray([[96, 2], [49, 98], [92, 92]], np.int32)
    PAUSED = np.asarray([[True], [True], [False]])

    def test_saved_on_paused_lanes_only_mixed_batch(self):
        h, w13 = self.h, self.w13
        paused = h.play(h.build(w13.SuspendedReplayTests.LANES), h.chance(3, bounce=self.B))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(paused.bounce_accuracy_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.bounce_accuracy_draws), np.where(self.PAUSED, self.B, 0))
        resumed = h.play(paused, h.chance(3, bounce=self.C), actions=[[4, 0], [4, 0], [0, 0]])
        self.assertEqual(np.asarray(resumed.bounce_accuracy_draws).tolist(), [[0, 0]] * 3)

    def test_a_repeated_pause_keeps_the_original_copy(self):
        import jax.numpy as j
        h, w13 = self.h, self.w13
        first = h.play(h.build(w13.RepeatedPauseTests.LANES), h.chance(3, bounce=self.B))
        np.testing.assert_array_equal(np.asarray(first.bounce_accuracy_draws), np.where(self.PAUSED, self.B, 0))
        resume = [[4, 0], [4, 0], [0, 0]]
        second = h.play(first, h.chance(3, bounce=self.C), actions=resume)
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True, False])
        np.testing.assert_array_equal(np.asarray(second.bounce_accuracy_draws), np.where(self.PAUSED, self.B, 0))
        # Negative control: the copy comes from the STATE (a different saved value survives against fresh B).
        swapped = h.play(first._replace(bounce_accuracy_draws=j.asarray(np.where(self.PAUSED, self.C, 0), j.int32)),
                         h.chance(3, bounce=self.B), actions=resume)
        np.testing.assert_array_equal(np.asarray(swapped.bounce_accuracy_draws), np.where(self.PAUSED, self.C, 0))
        third = h.play(second, h.chance(3, bounce=self.C), actions=[[5, 0], [5, 0], [0, 0]])
        self.assertEqual(np.asarray(third.bounce_accuracy_draws).tolist(), [[0, 0]] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConditionedFutureTests(unittest.TestCase):
    def test_validation(self):
        from gpu_engine import conditioned_future as c
        self.assertEqual((c.SAVED_BOUNCE_ACCURACY, c.BOUNCE_ACCURACY_BOUND), ('bounce_accuracy_draws', BOUND))
        self.assertEqual(c._saved_bounce_accuracy({}), (0, 0))
        self.assertEqual(c._saved_bounce_accuracy({'pending_residual': True, 'bounce_accuracy_draws': [4, 99]}), (4, 99))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_BOUNCE_ACCURACY_BLOCK'):
            c._saved_bounce_accuracy({'pending_residual': True})
        for bad in ([0, 100], [-1, 0], [0, 0, 0], [0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                c._saved_bounce_accuracy({'pending_residual': True, 'bounce_accuracy_draws': bad})

    def test_keyword_only_bank_joins_the_key(self):
        from gpu_engine import conditioned_future as c, future_state as mapping
        order = tuple((f'{mapping.PARTY_ORDER_FIELD}[{s}][{i}]', i) for s in range(2) for i in range(6))
        physical = SimpleNamespace(key=(('hp', 1), *order), certificate=None, raw_jax=(), raw_native=None)
        args = (physical, (), c._NO_BLOCK, (0, 0), (0, 0))
        ties, hits = c._NO_RESIDUAL_TIES, c._NO_MULTIHIT
        older = dict(saved_delayed_accuracy=(0, 0), saved_lock_fatigue=(0, 0), saved_item_pick=(0, 0),
                     saved_quick_claw=-1, saved_held_extra=((0,) * 15,) * 2, saved_crit_third=c._NO_CRIT_THIRD,
                     last_item=(0, 0), saved_conversion_type=(0, 0))
        a = c._complete_key(*args, saved_residual_ties=ties, saved_multihit=hits, **older, saved_bounce_accuracy=(0, 5))
        b = c._complete_key(*args, saved_residual_ties=ties, saved_multihit=hits, **older, saved_bounce_accuracy=(0, 6))
        self.assertNotEqual(a.key, b.key)
        self.assertIn(('saved.bounce_accuracy_draws[1]', 5), a.key)
        with self.assertRaises(TypeError):                       # missing: never silently zero
            c._complete_key(*args, saved_residual_ties=ties, saved_multihit=hits, **older)
        with self.assertRaises(TypeError):                       # not positional
            c._complete_key(*args, ties, hits, (0, 5), **older)
        with self.assertRaises(ValueError):                      # a partial bank refuses
            c._complete_key(*args, saved_residual_ties=ties, saved_multihit=hits, **older, saved_bounce_accuracy=(0,))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RegistrationTests(unittest.TestCase):
    def test_ordinary_law_bank_and_capsule(self):
        from gpu_engine import conditioned_future as c, ordinary_law as o
        self.assertEqual(o.JAX_ONLY_CHANCE[-3:], ('bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(o.BOUNCE_ACCURACY_BANK, (('bounce_accuracy_draws.0', 'bounce_accuracy.0', BOUND),
                                                  ('bounce_accuracy_draws.1', 'bounce_accuracy.1', BOUND)))
        self.assertEqual(o.BANK[-2:], o.BOUNCE_ACCURACY_BANK)
        self.assertIn(c.SAVED_BOUNCE_ACCURACY, o.BANK_FIELDS)
        self.assertEqual(o.CAPSULE[-2:], (c.SAVED_CONVERSION_TYPE, c.SAVED_BOUNCE_ACCURACY))
        self.assertNotIn('bounce_accuracy_draws', c.CAPSULE_FIELDS)     # the version-1 native wire is unchanged

    def test_baton_suspension_and_tail_operands(self):
        from gpu_engine import engine_baton_pass_callbacks as baton, pending_chance, phase_d_tail
        self.assertEqual(baton.SUSPENSION_FIELDS[-4:],
                         ('conversion_type_draws', 'bounce_accuracy_draws', 'caller_pick_draws', 'metronome_draws'))
        self.assertEqual(phase_d_tail.SAVED_OPERANDS[-3:],
                         (('bounce_accuracy_draws', 'bounce_accuracy'),
                          ('caller_pick_draws', 'caller_pick'), ('metronome_draws', 'metronome')))
        self.assertEqual(pending_chance._Residual._fields[-3:], ('bounce_accuracy', 'caller_pick', 'metronome'))

    def test_future_state_policy(self):
        from gpu_engine import future_state as f
        self.assertEqual(f.BOUNCE_ACCURACY_FIELD, 'bounce_accuracy_draws')
        self.assertIn('W27', f.FIELD_POLICY[f.BOUNCE_ACCURACY_FIELD])
        self.assertTrue(f.NATIVE_PATHS[f.BOUNCE_ACCURACY_FIELD][0].startswith('EXTERNAL_CHANCE: bounce_accuracy'))
        self.assertEqual(f.SHAPES[f.BOUNCE_ACCURACY_FIELD], (2,))

    def test_name_keyed_consumers(self):
        from gpu_engine import (device_rollout_truth, effect_probe, move_proof, v2e_diff, v2e_regress,
                                v5_depth1_provider)
        self.assertIn('bounce_accuracy', device_rollout_truth.OPTIONAL_CAPSULE_FIELDS)
        self.assertIn('bounce_accuracy', v5_depth1_provider.KEY_DERIVED_CHANCE)
        self.assertEqual(v5_depth1_provider.grid_chance_shapes()['bounce_accuracy'], (1, 2))
        self.assertEqual(move_proof.LATE_TAPE_STREAMS[-1], 'bounce_accuracy')
        self.assertEqual((effect_probe.OPTIONAL_TAPE['bounce_accuracy'], effect_probe.BOUNDS['bounce_accuracy']),
                         ([0, 0], BOUND))
        self.assertEqual(v2e_diff.CUDA_CHANCE_DEFERRED[-3:], ('bounce_accuracy', 'caller_pick', 'metronome'))     # the CUDA chance gap
        self.assertEqual(v2e_regress.INTEGRITY_COUNTERS[-2:], ('bounce_accuracy_integrity_failures', 'caller_integrity_failures'))

    def test_finite_gameplay_layouts_zero_fill_and_refuse(self):
        from gpu_engine import finite_gameplay_comparison as g
        self.assertEqual(g.BOUNCE_ACCURACY_FIELDS, ('bounce_accuracy_draws',))
        self.assertEqual(g.PRE_CALLER_FIELDS - g.PRE_BOUNCE_ACCURACY_FIELDS, frozenset(g.BOUNCE_ACCURACY_FIELDS))
        self.assertEqual(g.STATE_SCHEMAS[:4], (g.STATE_FIELDS, g.PRE_CALLER_FIELDS, g.PRE_BOUNCE_ACCURACY_FIELDS, g.PRE_COPY_FIELDS))
        self.assertEqual(g.no_bounce_accuracy()['bounce_accuracy_draws'].tolist(), [[0, 0]])
        # The leaf on any layout older than W26's is not an accepted schema.
        for older in g.STATE_SCHEMAS[3:]:
            with self.subTest(fields=len(older)):
                self.assertNotIn(older | frozenset(g.BOUNCE_ACCURACY_FIELDS), g.STATE_SCHEMAS)

    def test_restore_zero_fills_the_complete_w26_layout(self):
        from gpu_engine import finite_gameplay_comparison as g
        from gpu_engine.state import empty_state
        values = {k: np.asarray(v) for k, v in empty_state(1, seed=3)._asdict().items() if k in g.PRE_BOUNCE_ACCURACY_FIELDS}
        self.assertEqual(set(values), set(g.PRE_BOUNCE_ACCURACY_FIELDS))
        state = g.restore_state(values)
        self.assertEqual(np.asarray(state.bounce_accuracy_draws).tolist(), [[0, 0]])

    def test_ordinary_panel_historical_root(self):
        from gpu_engine import ordinary_panel
        from gpu_engine.state import empty_state
        raw = {k: np.asarray(v)[0].tolist() for k, v in empty_state(1, seed=5)._asdict().items()}
        w25 = ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker',
               'caller_pick_draws', 'metronome_draws')
        older = {k: v for k, v in raw.items() if k not in ('bounce_accuracy_draws', *w25)}
        self.assertEqual(np.asarray(ordinary_panel._batched(older).bounce_accuracy_draws).tolist(), [[0, 0]])
        orphan = {k: v for k, v in raw.items() if k not in ('conversion_type_draws', *w25)}
        with self.assertRaisesRegex(ValueError, 'bounce_accuracy copy on a layout from before W26: refused'):
            ordinary_panel._batched(orphan)

    def test_table_gate_leaf_and_generation(self):
        """Wave 11's v15 omits W27+W25, Wave 12's v16 omits W25; the live schema is v17."""
        from gpu_engine import table_gate as G
        leaf = 'state.bounce_accuracy_draws'
        w25 = ('state.caller_pick_draws', 'state.last_attacked_move', 'state.last_attacker',
               'state.metronome_draws', 'state.prev_attacked_move', 'state.prev_attacker')
        self.assertEqual(G.CURRENT_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v17')
        self.assertEqual(G.V16_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v16')
        self.assertEqual(G.V15_SNAPSHOT_SCHEMA, 'pokezero.table_gate.snapshot.v15')
        self.assertEqual(G.ADDED_LEAVES[leaf], G.make_added_leaf(leaf, (2,), 'int32', 0))
        self.assertEqual(G.SNAPSHOT_SCHEMAS[G.V16_SNAPSHOT_SCHEMA].omitted_leaves, w25)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[G.V15_SNAPSHOT_SCHEMA].omitted_leaves, tuple(sorted((leaf, *w25))))
        self.assertIn(leaf, G.SNAPSHOT_SCHEMAS[G.V14_SNAPSHOT_SCHEMA].omitted_leaves)
        for name in (G.LEGACY_SNAPSHOT_SCHEMA, G.V2_SNAPSHOT_SCHEMA, G.V3_SNAPSHOT_SCHEMA, G.V4_SNAPSHOT_SCHEMA):
            self.assertIn(leaf, G.SNAPSHOT_SCHEMAS[name].omitted_leaves)
        self.assertEqual(G.SNAPSHOT_SCHEMAS[G.CURRENT_SNAPSHOT_SCHEMA].omitted_leaves, ())

    def test_recorded_chance_packets_are_optional_by_name(self):
        from gpu_engine import device_recorded_reencoding as d, transition
        packet = {k: np.zeros(s, np.int32) for k, s in dict(
            draws=(1, 2, 12), phazing=(1, 2), secondary=(1, 2), sleep_talk=(1, 2), entry_ties=(1, 2),
            initial_tie=(1,)).items()}
        self.assertIsNone(d.decode_chance(packet).bounce_accuracy)
        packet['bounce_accuracy'] = np.asarray([[5, 99]], np.int32)
        self.assertEqual(np.asarray(d.decode_chance(packet).bounce_accuracy).tolist(), [[5, 99]])
        packet['bounce_accuracy'] = np.asarray([[5, 100]], np.int32)
        with self.assertRaisesRegex(ValueError, 'bounce_accuracy'):
            d.decode_chance(packet)
        self.assertIn('bounce_accuracy', transition.ChanceInputs._fields)


if __name__ == '__main__':
    unittest.main()
