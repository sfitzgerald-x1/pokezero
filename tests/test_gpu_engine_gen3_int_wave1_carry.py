"""Gen 3 wave-1 integration: the three further carry consumers and the storage validation (verdict section 5).

For each repaired reader, a CURRENT block (all ten ChanceInputs fields, the real [B,8] residual_ties), a HISTORICAL
block (captured before W03b's random_power and / or W13's residual_ties) and a MALFORMED block:
- v5_depth1_provider.GridBatch (check_grid_chance): no positional zip of ten fields against eight shapes;
- device_selfplay_profile._validate: see tests/test_gpu_engine_device_selfplay_profile.py
  (test_current_historical_and_malformed_chance_blocks, including a real sampled block);
- device_rollout_truth.chance_capsule / child_step: a pre-W13 (and pre-W03b) capsule is admitted as
  device_recorded_reencoding.decode_chance admits it; a malformed capsule refuses by name;
- finite_gameplay_comparison._state_values: a malformed supplied layout WITH a matching malformed packet refuses for a
  present appended leaf (W03b random_power_draws, W13 residual_tie_draws), not only a malformed packet against a correct
  layout; ChanceControl.begin checks a present appended input stream whole.

Gen 3 wave 2 (W05 multi-hit refit on K, VERDICT-W05-DESIGN Q7 and section 3): the CURRENT block now has eleven
ChanceInputs fields (multihit [B,2,20] at position 10) and the current state 85 leaves (multihit_draws at 83, wave 4's
stockpile_layers at 84). K's
ten-field block (multihit absent / None) and K's complete 83-field layout are kept as actual HISTORICAL cases beside the
earlier admitted widths, and malformed multihit banks refuse. The optional raw `multihit` input stream never becomes an
optional saved-state operand: a suspended root's saved copy is its own state leaf.

Gen 3 wave 3..12: appends delayed_accuracy (11), lock_fatigue (12), item_pick (13), quick_claw (14), held_extra (15),
crit_third (16), conversion_type (17), and bounce_accuracy (18) -> 19 ChanceInputs fields; state reaches 121 leaves.
Earlier blocks remain admitted as historical cases beside K's.

Nothing in this file has been run by its author.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

HAS_JAX = bool(importlib.util.find_spec('jax'))
REQUIRED = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie')
# Gen 3 batch W05 (VERDICT-W05-DESIGN Q2, frozen and reviewed): the multihit stream's per-column bounds, restated from the
# ruling (not read from the implementation under test). A bank is [seat][column], 2 x 20.
W05_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
W05_ZERO = [[0] * 20, [0] * 20]
W05_BANK = [[bound - 1 for bound in W05_BOUNDS], [column % 4 for column in range(20)]]   # every column's top; small values
W05_SAVED = [[column % 4 for column in range(20)], [(column + 1) % 4 for column in range(20)]]   # differs from W05_BANK
# Gen 3 batch W18 (G8 binding text, wave-9 integration): crit_third [seat][hit-1], 2 x 6, bound 3.
W18_ZERO = [[0] * 6, [0] * 6]
W18_BANK = [[1, 0, 2, 0, 1, 0], [2, 2, 0, 1, 0, 0]]
W18_SAVED = [[(cell + 1) % 3 for cell in row] for row in W18_BANK]   # differs from W18_BANK in every cell


def _zeros_block(batch=1):
    """K's ten-field block: every field through residual_ties, multihit absent (None, key-derived)."""
    import jax.numpy as j
    from gpu_engine import transition
    z = lambda *shape: j.zeros(shape, j.int32)
    return transition.ChanceInputs(z(batch, 2, 12), z(batch, 2), z(batch, 2), z(batch, 2), z(batch, 2), z(batch),
                                   effect=z(batch, 2, len(transition.EFFECT_BOUNDS)), shed_skin=z(batch, 2),
                                   random_power=z(batch, 2), residual_ties=z(batch, transition.RESIDUAL_TIES_COLUMNS))


def _w05_block(batch=1, bank=None):
    """W05's eleven-field block: K's ten fields and a [B,2,20] multihit bank (zero unless given), later streams absent."""
    import jax.numpy as j
    value = j.zeros((batch, 2, 20), j.int32) if bank is None else j.asarray([bank] * batch, j.int32)
    return _zeros_block(batch)._replace(multihit=value)


def _w08_block(batch=1, bank=None):
    """W08's twelve-field block: W05's eleven and a [B,2] delayed_accuracy roll (at the top of its bound, 99)."""
    import jax.numpy as j
    return _w05_block(batch, bank)._replace(delayed_accuracy=j.full((batch, 2), 99, j.int32))


def _w06_block(batch=1, bank=None):
    """W06's thirteen-field block: W08's twelve and a zero [B,2] lock_fatigue."""
    import jax.numpy as j
    return _w08_block(batch, bank)._replace(lock_fatigue=j.zeros((batch, 2), j.int32))


def _current_block(batch=1, bank=None, third=None, bounce=(0, 0)):
    """Current block through W27: W06's block plus crit_third ([B,2,6] zero unless given) and bounce_accuracy ([B,2])."""
    import jax.numpy as j
    value = j.zeros((batch, 2, 6), j.int32) if third is None else j.asarray([third] * batch, j.int32)
    return _w06_block(batch, bank)._replace(crit_third=value,
                                            bounce_accuracy=j.asarray([list(bounce)] * batch, j.int32))


def _sampled_block(batch=1):
    from gpu_engine import transition
    from gpu_engine.state import empty_state
    return transition.sample_chance_inputs(empty_state(batch, seed=1313))


# ---------------------------------------------------------------------------------------------------------------------
# 1. v5_depth1_provider.GridBatch

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class GridBatchChanceTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import v5_depth1_provider as provider
        self.p = provider

    def grid(self, chance):
        """A GridBatch whose single fake root passes the root checks, so the chance check is reached; a cell that is
        not a GridCell then refuses AFTER the chance check (so reaching that refusal proves the chance block passed)."""
        class Root:
            pass
        root = Root()
        root.prepared = object(); root.history = NS(catalog=object(), owner=0)
        root.root = NS(address='address'); root.public = object()
        with patch.object(self.p.worlds, 'HypotheticalRoot', Root):
            return self.p.GridBatch((root,), (chance,), (object(),))

    def test_shapes_are_named_for_every_field_and_match_a_real_sampled_block(self):
        from gpu_engine import transition
        shapes = self.p.grid_chance_shapes()
        self.assertEqual(tuple(shapes), transition.ChanceInputs._fields)
        self.assertEqual(shapes['residual_ties'], (1, 8))
        self.assertEqual(shapes['multihit'], (1, 2, 20))                      # W05: CI position 10
        self.assertEqual(tuple(shapes).index('multihit'), 10)
        self.assertEqual(shapes['delayed_accuracy'], (1, 2))                  # W08: CI position 11
        self.assertEqual(tuple(shapes).index('delayed_accuracy'), 11)
        self.assertEqual(shapes['lock_fatigue'], (1, 2))                      # W06: CI position 12
        self.assertEqual(tuple(shapes).index('lock_fatigue'), 12)
        self.assertEqual(shapes['item_pick'], (1, 2))                         # W19: CI position 13
        self.assertEqual(tuple(shapes).index('item_pick'), 13)
        self.assertEqual((shapes['quick_claw'], shapes['held_extra']), ((1,), (1, 2, 15)))  # W21: CI 14, 15
        self.assertEqual(shapes['crit_third'], (1, 2, 6))                     # W18: CI position 16
        self.assertEqual(tuple(shapes).index('crit_third'), 16)
        self.assertEqual(shapes['conversion_type'], (1, 2))                   # W26: CI position 17
        self.assertEqual(tuple(shapes).index('conversion_type'), 17)
        self.assertEqual(shapes['bounce_accuracy'], (1, 2))                   # W27: CI position 18
        self.assertEqual(tuple(shapes).index('bounce_accuracy'), 18)
        self.assertEqual((shapes['caller_pick'], shapes['metronome']), ((1, 2), (1, 2)))   # W25: CI 19, 20
        self.assertEqual(tuple(shapes)[19:], ('caller_pick', 'metronome'))
        self.assertEqual(len(shapes), 21)
        sampled = _sampled_block(1)
        for name in transition.ChanceInputs._fields:
            self.assertEqual(tuple(getattr(sampled, name).shape), shapes[name], name)
        self.assertEqual(set(self.p.KEY_DERIVED_CHANCE), set(transition.ChanceInputs._fields) - set(REQUIRED))

    def test_current_block_passes(self):
        # Before the repair: zip(chance, eight shapes, strict=True) raised for every ten-field block.
        # The current block (zero banks, nonzero W05 / W18 / W27 banks, explicit W26 conversion_type) and a real sample.
        import jax.numpy as j
        for chance in (_current_block(), _current_block(bank=W05_BANK, third=W18_BANK, bounce=(99, 99)),
                       _current_block()._replace(conversion_type=j.asarray([[5, 12252239]], j.int32)), _sampled_block(1)):
            self.p.check_grid_chance(chance)
            with self.assertRaisesRegex(ValueError, 'typed in-bounds grid root index'):
                self.grid(chance)

    def test_historical_block_passes(self):
        from gpu_engine import transition
        block = _zeros_block()
        self.assertIsNone(block.multihit)
        self.assertIsNone(_w05_block().delayed_accuracy)
        self.assertIsNone(_w05_block().bounce_accuracy)
        for chance in (_w05_block(bank=W05_BANK),                               # W05's eleven-field block (before W08..W27)
                       transition.ChanceInputs(*_w05_block()[:11]),             # the same, positional
                       block,                                                   # K's ten-field block (before W05)
                       transition.ChanceInputs(*block[:10]),                    # the same, positional
                       transition.ChanceInputs(*_current_block()[:11]),         # W05's eleven-field block (before W06)
                       _current_block()._replace(lock_fatigue=None),
                       transition.ChanceInputs(*block[:6]),                     # six-field explicit caller
                       transition.ChanceInputs(*block[:8]),                     # before W03b
                       transition.ChanceInputs(*block[:9]),                     # before W13
                       block._replace(random_power=None), block._replace(residual_ties=None),
                       block._replace(effect=None, shed_skin=None)):
            self.p.check_grid_chance(chance)
            with self.assertRaisesRegex(ValueError, 'typed in-bounds grid root index'):
                self.grid(chance)

    def test_malformed_block_refuses_by_name(self):
        import jax.numpy as j
        block = _zeros_block()
        cases = [('residual_ties', j.zeros((1, 2), j.int32)), ('residual_ties', j.zeros((1, 8), j.float32)),
                 ('residual_ties', j.zeros((2, 8), j.int32)), ('random_power', j.zeros((1, 8), j.int32)),
                 ('random_power', j.zeros((1, 2), j.float32)), ('effect', j.zeros((1, 2, 4), j.int32)),
                 # Gen 3 batch W06: lock_fatigue [1,2] int32 (v5_depth1_provider.grid_chance_shapes)
                 ('lock_fatigue', j.zeros((1, 8), j.int32)), ('lock_fatigue', j.zeros((1, 2), j.float32)),
                 ('lock_fatigue', j.zeros((2, 2), j.int32)),
                 # W27: the appended bounce_accuracy stream refuses by name the same way.
                 ('bounce_accuracy', j.zeros((1, 8), j.int32)), ('bounce_accuracy', j.zeros((1, 2), j.float32)),
                 ('bounce_accuracy', j.zeros((2, 2), j.int32))]
        cases += [(name, None) for name in REQUIRED]                            # a required stream is never key-derived
        for name, value in cases:
            chance = block._replace(**{name: value})
            with self.subTest(name=name, value=None if value is None else (value.shape, str(value.dtype))):
                with self.assertRaisesRegex(ValueError, 'chance layout required: ' + name):
                    self.p.check_grid_chance(chance)
                with self.assertRaisesRegex(ValueError, 'chance layout required: ' + name):
                    self.grid(chance)
        with self.assertRaisesRegex(ValueError, 'original chance block required'):
            self.grid(tuple(block))

    def test_malformed_multihit_bank_refuses_by_name(self):
        """W05 only: a wrong-shape or non-int32 bank refuses by name (bounds are _chance's, not this name check's)."""
        import jax.numpy as j
        block = _zeros_block()
        for value in (j.zeros((1, 2, 19), j.int32), j.zeros((1, 20), j.int32), j.zeros((2, 2, 20), j.int32),
                      j.zeros((1, 2, 20), j.float32), j.zeros((1, 2, 20), j.bool_), j.zeros((1, 2, 20), j.int16)):
            chance = block._replace(multihit=value)
            with self.subTest(shape=value.shape, dtype=str(value.dtype)):
                with self.assertRaisesRegex(ValueError, 'chance layout required: multihit'):
                    self.p.check_grid_chance(chance)
                with self.assertRaisesRegex(ValueError, 'chance layout required: multihit'):
                    self.grid(chance)

    def test_malformed_delayed_accuracy_refuses_by_name(self):
        """W08 only: a wrong-shape or non-int32 roll refuses by name."""
        import jax.numpy as j
        for value in (j.zeros((1, 1), j.int32), j.zeros((2,), j.int32), j.zeros((2, 2), j.int32),
                      j.zeros((1, 2), j.float32), j.zeros((1, 2), j.bool_), j.zeros((1, 2), j.int16)):
            chance = _w05_block()._replace(delayed_accuracy=value)
            with self.subTest(shape=value.shape, dtype=str(value.dtype)):
                with self.assertRaisesRegex(ValueError, 'chance layout required: delayed_accuracy'):
                    self.p.check_grid_chance(chance)
                with self.assertRaisesRegex(ValueError, 'chance layout required: delayed_accuracy'):
                    self.p.check_grid_chance_presence((chance,))

    def test_malformed_crit_third_bank_refuses_by_name(self):
        """W18 only: a wrong-shape or non-int32 bank refuses by name."""
        import jax.numpy as j
        block = _w05_block()
        for value in (j.zeros((1, 2), j.int32), j.zeros((1, 2, 5), j.int32), j.zeros((2, 2, 6), j.int32),
                      j.zeros((1, 2, 6), j.float32), j.zeros((1, 2, 6), j.bool_)):
            chance = block._replace(crit_third=value)
            with self.subTest(shape=value.shape, dtype=str(value.dtype)):
                with self.assertRaisesRegex(ValueError, 'chance layout required: crit_third'):
                    self.p.check_grid_chance(chance)
                with self.assertRaisesRegex(ValueError, 'chance layout required: crit_third'):
                    self.grid(chance)

    def test_malformed_conversion_type_refuses_by_name(self):
        """W26 only: a wrong-shape or non-int32 conversion_type refuses by name (bounds are _chance's)."""
        import jax.numpy as j
        block = _current_block()
        for value in (j.zeros((1, 3), j.int32), j.zeros((2,), j.int32), j.zeros((2, 2), j.int32),
                      j.zeros((1, 2), j.float32), j.zeros((1, 2), j.int16)):
            with self.subTest(shape=value.shape, dtype=str(value.dtype)):
                with self.assertRaisesRegex(ValueError, 'chance layout required: conversion_type'):
                    self.p.check_grid_chance(block._replace(conversion_type=value))

    def test_an_undeclared_appended_field_refuses_by_name(self):
        shapes = self.p.grid_chance_shapes()
        with patch.object(self.p, 'grid_chance_shapes',
                          lambda: {k: v for k, v in shapes.items() if k != 'delayed_accuracy'}):
            with self.assertRaisesRegex(ValueError, 'undeclared delayed_accuracy'):
                self.p.check_grid_chance(_current_block())
        with patch.object(self.p, 'grid_chance_shapes', lambda: {k: v for k, v in shapes.items() if k != 'residual_ties'}):
            with self.assertRaisesRegex(ValueError, 'undeclared residual_ties'):
                self.p.check_grid_chance(_zeros_block())
        with patch.object(self.p, 'grid_chance_shapes', lambda: {k: v for k, v in shapes.items() if k != 'multihit'}):
            with self.assertRaisesRegex(ValueError, 'undeclared multihit'):
                self.p.check_grid_chance(_current_block())
        # Gen 3 batch W06, W18 and W27: the same for lock_fatigue, crit_third and bounce_accuracy
        with patch.object(self.p, 'grid_chance_shapes', lambda: {k: v for k, v in shapes.items() if k != 'lock_fatigue'}):
            with self.assertRaisesRegex(ValueError, 'undeclared lock_fatigue$'):
                self.p.check_grid_chance(_current_block())
        with patch.object(self.p, 'grid_chance_shapes', lambda: {k: v for k, v in shapes.items() if k != 'crit_third'}):
            with self.assertRaisesRegex(ValueError, 'undeclared crit_third'):
                self.p.check_grid_chance(_current_block())
        with patch.object(self.p, 'grid_chance_shapes', lambda: {k: v for k, v in shapes.items() if k != 'bounce_accuracy'}):
            with self.assertRaisesRegex(ValueError, 'undeclared bounce_accuracy'):
                self.p.check_grid_chance(_current_block())

    def test_a_grid_mixing_k_and_current_blocks_refuses_by_name(self):
        """W05: one grid either supplies or key-derives multihit in every world; K's ten-field block beside an
        eleven-field one is refused by name, never filled from the other world."""
        self.p.check_grid_chance_presence((_current_block(), _current_block(bank=W05_BANK)))
        self.p.check_grid_chance_presence((_zeros_block(), _zeros_block()))
        self.p.check_grid_chance_presence((_w05_block(), _w05_block(bank=W05_BANK)))
        self.p.check_grid_chance_presence((_w08_block(), _w08_block(bank=W05_BANK)))
        self.p.check_grid_chance_presence((_w06_block(), _w06_block(bank=W05_BANK)))
        import jax.numpy as j
        for older, newer, names in ((_zeros_block(), _w05_block(), 'multihit'),
                                    (_w05_block(), _w08_block(), 'delayed_accuracy'),
                                    (_w08_block(), _w06_block(), 'lock_fatigue'),
                                    (_w06_block(), _current_block()._replace(bounce_accuracy=None), 'crit_third'),
                                    (_current_block()._replace(bounce_accuracy=None), _current_block(), 'bounce_accuracy'),
                                    (_current_block(), _current_block()._replace(conversion_type=j.zeros((1, 2), j.int32)), 'conversion_type'),
                                    (_w05_block(), _w06_block(), 'delayed_accuracy,lock_fatigue'),
                                    (_zeros_block(), _w06_block(), 'multihit,delayed_accuracy,lock_fatigue')):
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, self.p.MIXED_CHANCE_PRESENCE + ': ' + names + '$'):
                    self.p.check_grid_chance_presence((older, newer))


# ---------------------------------------------------------------------------------------------------------------------
# 2. device_selfplay_profile._validate: tested in tests/test_gpu_engine_device_selfplay_profile.py
#    (test_current_historical_and_malformed_chance_blocks, on its real-shape fixture and a real sampled block).

# ---------------------------------------------------------------------------------------------------------------------
# 3. device_rollout_truth: the historical chance-capsule reader.

def _capsule(**overrides):
    """K's ten-field capsule (no multihit, no bounce_accuracy) unless those are given; `name=...` drops a field."""
    z = lambda *shape: np.zeros(shape, int).tolist()
    capsule = dict(draws=z(1, 2, 12), phazing=z(1, 2), secondary=z(1, 2), sleep_talk=z(1, 2), entry_ties=z(1, 2),
                   initial_tie=z(1), effect=z(1, 2, 5), shed_skin=z(1, 2), random_power=[[17, 30299]],
                   residual_ties=[[1, 0, 1, 1, 0, 0, 1, 0]])
    capsule.update(overrides)
    return {k: v for k, v in capsule.items() if v is not ...}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RolloutTruthCapsuleTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import device_rollout_truth as drt
        self.drt = drt

    def child(self, capsule):
        """The real child_step with only the observation action mapper and the executor stubbed."""
        import jax.numpy as j
        from gpu_engine import engine_device_observation as obs
        seen = []
        executor = NS(advance=lambda s, p, physical, chance: seen.append((physical, chance)) or chance)
        fields = dict(actions=j.zeros((1, 2), j.int32), observations=(None, None))
        group = dict(selector=dict(owner=0), chance=capsule)
        with patch.object(obs, 'map_actions', lambda view, s, side, choice: j.zeros((1,), j.int32)):
            out = self.drt.child_step(executor, NS(state=None, public=None), fields, group, 3, 4)
        self.assertEqual(len(seen), 1)
        return out

    def test_current_capsule(self):
        from gpu_engine import transition
        # The current capsule carries all twenty-one fields (through W27's [1,2] and W25's caller_pick/metronome [1,2]).
        current = _capsule(multihit=[W05_BANK], delayed_accuracy=[[99, 3]], lock_fatigue=[[0, 3]], item_pick=[[3, 59]],
                           quick_claw=[4], held_extra=[[[99] * 6 + [9] * 9, [0] * 15]], crit_third=[W18_BANK],
                           conversion_type=[[5, 12252239]], bounce_accuracy=[[3, 99]],
                           caller_pick=[[232792559, 0]], metronome=[[0, 335]])
        arrays = self.drt.chance_capsule(current)
        self.assertEqual(tuple(arrays), transition.ChanceInputs._fields)
        self.assertTrue(all(a.dtype == np.int32 for a in arrays.values()))
        self.assertEqual(arrays['multihit'].tolist(), [W05_BANK])
        out = self.child(current)
        self.assertEqual(np.asarray(out.residual_ties).tolist(), [[1, 0, 1, 1, 0, 0, 1, 0]])
        self.assertEqual(np.asarray(out.random_power).tolist(), [[17, 30299]])
        self.assertEqual(np.asarray(out.multihit).tolist(), [W05_BANK])
        self.assertEqual(np.asarray(out.delayed_accuracy).tolist(), [[99, 3]])
        self.assertEqual(np.asarray(out.lock_fatigue).tolist(), [[0, 3]])
        self.assertEqual(np.asarray(out.item_pick).tolist(), [[3, 59]])
        self.assertEqual((np.asarray(out.quick_claw).tolist(), np.asarray(out.held_extra).tolist()),
                         ([4], [[[99] * 6 + [9] * 9, [0] * 15]]))
        self.assertEqual(np.asarray(out.crit_third).tolist(), [W18_BANK])
        self.assertEqual(np.asarray(out.conversion_type).tolist(), [[5, 12252239]])
        self.assertEqual(np.asarray(out.bounce_accuracy).tolist(), [[3, 99]])
        # W05's eleven-field capsule is now a historical one: later fields absent, key-derived.
        w05 = self.child(_capsule(multihit=[W05_BANK]))
        self.assertIsNone(w05.item_pick); self.assertIsNone(w05.quick_claw); self.assertIsNone(w05.held_extra)
        self.assertIsNone(w05.crit_third); self.assertIsNone(w05.conversion_type); self.assertIsNone(w05.bounce_accuracy)
        sampled = {k: np.asarray(v).tolist() for k, v in _sampled_block(1)._asdict().items()}   # as the bank's _host
        self.assertEqual(set(self.drt.chance_capsule(sampled)), set(transition.ChanceInputs._fields))

    def test_historical_capsules(self):
        # Before the repair: only effect / shed_skin could be absent, so a pre-W13 capture was rejected.
        # W05: _capsule() is K's ten-field capture (multihit absent), so each case below also lacks multihit.
        for absent in ((), ('residual_ties',), ('random_power', 'residual_ties'),
                       ('effect', 'shed_skin', 'random_power', 'residual_ties'), ('random_power',)):
            with self.subTest(absent=absent):
                capsule = _capsule(**{name: ... for name in absent})
                self.assertNotIn('multihit', capsule)
                self.assertEqual(set(self.drt.chance_capsule(capsule)), set(capsule))
                out = self.child(capsule)
                for name in (*absent, 'multihit', 'delayed_accuracy', 'lock_fatigue', 'crit_third', 'conversion_type', 'bounce_accuracy'):
                    self.assertIsNone(getattr(out, name), name)       # the step derives it from the keys
        # W05's eleven-field capture keeps its bank; later streams are derived.
        out = self.child(_capsule(multihit=[W05_BANK]))
        self.assertEqual(np.asarray(out.multihit).tolist(), [W05_BANK])
        self.assertIsNone(out.delayed_accuracy)
        self.assertIsNone(out.lock_fatigue)
        self.assertIsNone(out.crit_third)
        self.assertIsNone(out.bounce_accuracy)
        # Gen 3 batch W06: each stream is optional on its own.
        out = self.child(_capsule(lock_fatigue=[[0, 3]]))
        self.assertIsNone(out.multihit)
        self.assertIsNone(out.delayed_accuracy)
        self.assertEqual(np.asarray(out.lock_fatigue).tolist(), [[0, 3]])
        legacy = self.drt.chance_capsule(_capsule(effect=[[[0, 0, 0, 1], [15, 0, 3, 0]]]))   # pre-infatuation width
        self.assertEqual(legacy['effect'].shape, (1, 2, 4))
        # K's ten-field capture keeps its own residual_ties / random_power values.
        out = self.child(_capsule())
        self.assertEqual(np.asarray(out.residual_ties).tolist(), [[1, 0, 1, 1, 0, 0, 1, 0]])
        self.assertEqual(np.asarray(out.random_power).tolist(), [[17, 30299]])

    def test_malformed_capsules_refuse_by_name(self):
        cases = dict(
            missing_draws=(_capsule(draws=...), 'draws'),
            unknown=(_capsule(other=[[0]]), 'other'),
            ties_two_columns=(_capsule(residual_ties=[[0, 0]]), 'residual_ties'),
            ties_two_rows=(_capsule(residual_ties=[[0] * 8, [0] * 8]), 'residual_ties'),
            ties_bound=(_capsule(residual_ties=[[2] + [0] * 7]), 'residual_ties'),
            ties_negative=(_capsule(residual_ties=[[-1] + [0] * 7]), 'residual_ties'),
            ties_float=(_capsule(residual_ties=[[0.5] * 8]), 'residual_ties'),
            ties_none=(_capsule(residual_ties=None), 'residual_ties'),
            power_bound=(_capsule(random_power=[[0, 30300]]), 'random_power'),
            power_shape=(_capsule(random_power=[[0] * 8]), 'random_power'),
            effect_bound=(_capsule(effect=[[[16, 0, 0, 0, 0], [0] * 5]]), 'effect'),
            # W05 only: malformed multihit banks.
            multihit_one_seat=(_capsule(multihit=[[[0] * 20]]), 'multihit'),
            multihit_nineteen_columns=(_capsule(multihit=[[[0] * 19] * 2]), 'multihit'),
            multihit_two_rows=(_capsule(multihit=[W05_BANK, W05_BANK]), 'multihit'),
            multihit_unbatched=(_capsule(multihit=W05_BANK), 'multihit'),
            multihit_column0_bound=(_capsule(multihit=[[[8] + [0] * 19, [0] * 20]]), 'multihit'),
            multihit_column19_bound=(_capsule(multihit=[[[0] * 19 + [4], [0] * 20]]), 'multihit'),
            multihit_negative=(_capsule(multihit=[[[-1] + [0] * 19, [0] * 20]]), 'multihit'),
            multihit_float=(_capsule(multihit=[[[0.5] * 20] * 2]), 'multihit'),
            multihit_bool_cell=(_capsule(multihit=[[[True] + [0] * 19, [0] * 20]]), 'multihit'),
            multihit_none=(_capsule(multihit=None), 'multihit'),
            # W08 only: malformed delayed_accuracy rolls.
            delayed_unbatched=(_capsule(delayed_accuracy=[0, 0]), 'delayed_accuracy'),
            delayed_two_rows=(_capsule(delayed_accuracy=[[0, 0], [0, 0]]), 'delayed_accuracy'),
            delayed_bound=(_capsule(delayed_accuracy=[[0, 100]]), 'delayed_accuracy'),
            delayed_negative=(_capsule(delayed_accuracy=[[-1, 0]]), 'delayed_accuracy'),
            delayed_float=(_capsule(delayed_accuracy=[[0.5, 0.5]]), 'delayed_accuracy'),
            delayed_none=(_capsule(delayed_accuracy=None), 'delayed_accuracy'),
            # Gen 3 batch W06: lock_fatigue [1,2], bound transition.LOCK_FATIGUE_BOUND (4)
            fatigue_bound=(_capsule(lock_fatigue=[[0, 4]]), 'lock_fatigue'),
            fatigue_negative=(_capsule(lock_fatigue=[[-1, 0]]), 'lock_fatigue'),
            fatigue_shape=(_capsule(lock_fatigue=[[0] * 8]), 'lock_fatigue'),
            fatigue_two_rows=(_capsule(lock_fatigue=[[0, 0], [0, 0]]), 'lock_fatigue'),
            fatigue_float=(_capsule(lock_fatigue=[[0.5, 0.5]]), 'lock_fatigue'),
            fatigue_none=(_capsule(lock_fatigue=None), 'lock_fatigue'),
            # W19 only: malformed item_pick streams.
            item_pick_bound=(_capsule(item_pick=[[0, 60]]), 'item_pick'),
            item_pick_negative=(_capsule(item_pick=[[-1, 0]]), 'item_pick'),
            item_pick_shape=(_capsule(item_pick=[[0]]), 'item_pick'),
            item_pick_bool=(_capsule(item_pick=[[True, 0]]), 'item_pick'),
            item_pick_none=(_capsule(item_pick=None), 'item_pick'),
            # Gen 3 batch W21 only: malformed I4 streams.
            quick_claw_bound=(_capsule(quick_claw=[5]), 'quick_claw'),
            quick_claw_sentinel=(_capsule(quick_claw=[-1]), 'quick_claw'),    # -1 is a state value, never a draw
            quick_claw_shape=(_capsule(quick_claw=[[0, 0]]), 'quick_claw'),
            held_extra_columns=(_capsule(held_extra=[[[0] * 14] * 2]), 'held_extra'),
            held_extra_band_bound=(_capsule(held_extra=[[[0] * 6 + [10] + [0] * 8, [0] * 15]]), 'held_extra'),
            held_extra_none=(_capsule(held_extra=None), 'held_extra'),
            # W18 only: malformed crit_third banks.
            third_bound=(_capsule(crit_third=[[[3] + [0] * 5, [0] * 6]]), 'crit_third'),
            third_negative=(_capsule(crit_third=[[[-1] + [0] * 5, [0] * 6]]), 'crit_third'),
            third_shape=(_capsule(crit_third=[[0] * 6]), 'crit_third'),
            third_five_hits=(_capsule(crit_third=[[[0] * 5] * 2]), 'crit_third'),
            third_float=(_capsule(crit_third=[[[0.5] * 6] * 2]), 'crit_third'),
            third_bool_cell=(_capsule(crit_third=[[[True] + [0] * 5, [0] * 6]]), 'crit_third'),
            third_none=(_capsule(crit_third=None), 'crit_third'),
            # W26 only: malformed conversion_type inputs.
            conversion_bound=(_capsule(conversion_type=[[0, 12252240]]), 'conversion_type'),
            conversion_negative=(_capsule(conversion_type=[[-1, 0]]), 'conversion_type'),
            conversion_shape=(_capsule(conversion_type=[[0, 0, 0]]), 'conversion_type'),
            conversion_float=(_capsule(conversion_type=[[0.5, 0.5]]), 'conversion_type'),
            conversion_none=(_capsule(conversion_type=None), 'conversion_type'),
            # W27 only: malformed bounce_accuracy streams.
            bounce_bound=(_capsule(bounce_accuracy=[[0, 100]]), 'bounce_accuracy'),
            bounce_negative=(_capsule(bounce_accuracy=[[-1, 0]]), 'bounce_accuracy'),
            bounce_shape=(_capsule(bounce_accuracy=[[0] * 8]), 'bounce_accuracy'),
            bounce_float=(_capsule(bounce_accuracy=[[0.5, 0.5]]), 'bounce_accuracy'),
            # Batch W25: each caller stream at its bound.
            caller_pick_bound=(_capsule(caller_pick=[[232792560, 0]]), 'caller_pick'),
            metronome_bound=(_capsule(metronome=[[0, 336]]), 'metronome'))
        for label, (capsule, name) in cases.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, name):
                    self.drt.chance_capsule(capsule)
                with self.assertRaisesRegex(ValueError, name):
                    self.child(capsule)
        with self.assertRaises(ValueError):
            self.drt.chance_capsule([['not', 'a', 'dict']])

    def test_capsule_streams_are_optional_inputs_not_saved_operands(self):
        # The saved operands of a suspended root are its state's leaves, which the step replays (transition.py
        # random_power_draws / residual_tie_draws / multihit_draws = where(resuming, state.<copy>, input)); the capsule
        # carries none.
        from gpu_engine import state as engine_state
        self.assertTrue({'effect', 'shed_skin', 'random_power', 'residual_ties'} <= set(self.drt.OPTIONAL_CAPSULE_FIELDS))
        self.assertEqual(set(self.drt.OPTIONAL_CAPSULE_FIELDS),
                         {'effect', 'shed_skin', 'random_power', 'residual_ties', 'multihit', 'delayed_accuracy',
                          'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type',
                          'bounce_accuracy', 'caller_pick', 'metronome'})
        self.assertTrue({'random_power_draws', 'residual_tie_draws', 'multihit_draws', 'delayed_accuracy_draws',
                         'lock_fatigue_draws', 'item_pick_draws', 'quick_claw_draw', 'held_extra_draws',
                         'crit_third_draws', 'conversion_type_draws', 'bounce_accuracy_draws',
                         'caller_pick_draws', 'metronome_draws'}
                        <= set(engine_state.BattleState._fields))
        self.assertFalse(set(self.drt.OPTIONAL_CAPSULE_FIELDS) & set(engine_state.BattleState._fields))
        self.assertNotIn('multihit_draws', self.drt.OPTIONAL_CAPSULE_FIELDS)


# ---------------------------------------------------------------------------------------------------------------------
# 4. finite_gameplay_comparison: storage validation.

def _arrays(**overrides):
    from gpu_engine.state import empty_state
    d = {k: np.asarray(v) for k, v in empty_state(1, seed=7)._asdict().items()}
    d.update({k: np.asarray(v) for k, v in overrides.items()})
    return d


def _packet(fields, **overrides):
    d = _arrays(**overrides)
    return ({k: d[k].tolist() for k in fields},
            {k: {'shape': list(d[k].shape[1:]), 'dtype': str(d[k].dtype)} for k in fields})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StorageLayoutTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import finite_gameplay_comparison as g
        self.g = g

    def test_current_layout(self):
        ties = np.asarray([[1, 0, 1, 0, 0, 0, 0, 1]], np.int32); power = np.asarray([[3, 30299]], np.int32)
        bank = np.asarray([W05_BANK], np.int32); bounce = np.asarray([[4, 99]], np.int32)
        packet, layout = _packet(self.g.STATE_FIELDS, residual_tie_draws=ties, random_power_draws=power,
                                 multihit_draws=bank, bounce_accuracy_draws=bounce, pending_residual=np.asarray([True]))
        self.assertIn('multihit_draws', packet)
        state = self.g.decode_state(packet, layout)
        np.testing.assert_array_equal(np.asarray(state.bounce_accuracy_draws), bounce)
        self.assertEqual(np.asarray(state.bounce_accuracy_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
        np.testing.assert_array_equal(np.asarray(state.random_power_draws), power)
        np.testing.assert_array_equal(np.asarray(state.multihit_draws), bank)
        self.assertEqual(np.asarray(state.multihit_draws).dtype, np.int32)

    def test_historical_layouts(self):
        g = self.g
        for fields in (g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS, g.PRE_SIDE_CONDITION_FIELDS):
            for own_layout in (True, False):
                with self.subTest(fields=len(fields), own_layout=own_layout):
                    packet, layout = _packet(fields)
                    if not own_layout:
                        layout = _packet(g.STATE_FIELDS)[1]
                    state = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                    self.assertEqual(np.asarray(state.residual_tie_draws).tolist(), [[0] * 8])
                    if fields != g.PRE_RESIDUAL_TIES_FIELDS:
                        self.assertEqual(np.asarray(state.random_power_draws).tolist(), [[0, 0]])
                    self.assertEqual(np.asarray(state.multihit_draws).tolist(), [W05_ZERO])      # W05: neutral bank
                    self.assertEqual(np.asarray(state.crit_third_draws).tolist(), [W18_ZERO])    # W18: neutral bank
                    self.assertEqual(np.asarray(state.bounce_accuracy_draws).tolist(), [[0, 0]])   # W27: neutral copy

    def test_w26s_complete_layout_is_a_historical_layout(self):
        """W27: W26's complete 120-field layout (the current layout before W27) keeps its own saved copies, its multihit
        bank included, and gains only the zero bounce_accuracy copy, with its own layout or the current one."""
        g = self.g
        self.assertEqual(len(g.PRE_BOUNCE_ACCURACY_FIELDS), 120)
        self.assertNotIn('bounce_accuracy_draws', g.PRE_BOUNCE_ACCURACY_FIELDS)
        ties = np.asarray([[0, 1, 1, 0, 0, 0, 0, 0]], np.int32); bank = np.asarray([W05_BANK], np.int32)
        for own_layout in (True, False):
            with self.subTest(own_layout=own_layout):
                packet, layout = _packet(g.PRE_BOUNCE_ACCURACY_FIELDS, residual_tie_draws=ties, multihit_draws=bank,
                                         pending_residual=np.asarray([True]))
                if not own_layout:
                    layout = _packet(g.STATE_FIELDS)[1]
                state = g.decode_state(packet, layout)
                np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
                np.testing.assert_array_equal(np.asarray(state.multihit_draws), bank)
                self.assertEqual(np.asarray(state.bounce_accuracy_draws).tolist(), [[0, 0]])
                self.assertEqual(np.asarray(state.bounce_accuracy_draws).dtype, np.int32)

    def test_ks_complete_layout_is_a_historical_layout(self):
        """W05: K's complete 83-field layout (the current layout before W05) is an actual historical generation: it keeps
        its own saved copies and gains only the neutral zero multihit bank, with its own layout or the current one."""
        g = self.g
        self.assertEqual(len(g.PRE_MULTIHIT_FIELDS), 83)
        self.assertNotIn('multihit_draws', g.PRE_MULTIHIT_FIELDS)
        ties = np.asarray([[0, 1, 1, 0, 0, 0, 0, 0]], np.int32); power = np.asarray([[30299, 4]], np.int32)
        for own_layout in (True, False):
            with self.subTest(own_layout=own_layout):
                packet, layout = _packet(g.PRE_MULTIHIT_FIELDS, residual_tie_draws=ties, random_power_draws=power,
                                         pending_residual=np.asarray([True]))
                if not own_layout:
                    layout = _packet(g.STATE_FIELDS)[1]
                state = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
                np.testing.assert_array_equal(np.asarray(state.random_power_draws), power)
                self.assertEqual(np.asarray(state.multihit_draws).tolist(), [W05_ZERO])
                self.assertEqual(np.asarray(state.multihit_draws).dtype, np.int32)

    def test_w05s_complete_layout_is_a_historical_layout(self):
        """W18: W05's complete 84-field layout (the current layout before W18) keeps its own saved copies and gains only the
        neutral zero crit_third bank, with its own layout or the current one."""
        g = self.g
        self.assertEqual(len(g.PRE_CRIT_THIRD_FIELDS), 84)
        self.assertNotIn('crit_third_draws', g.PRE_CRIT_THIRD_FIELDS)
        for own_layout in (True, False):
            with self.subTest(own_layout=own_layout):
                packet, layout = _packet(g.PRE_CRIT_THIRD_FIELDS, multihit_draws=np.asarray([W05_SAVED], np.int32),
                                         pending_residual=np.asarray([True]))
                if not own_layout:
                    layout = _packet(g.STATE_FIELDS)[1]
                state = g.decode_state(packet, layout)
                self.assertEqual(np.asarray(state.multihit_draws).tolist(), [W05_SAVED])
                self.assertEqual(np.asarray(state.crit_third_draws).tolist(), [W18_ZERO])
                self.assertEqual(np.asarray(state.crit_third_draws).dtype, np.int32)

    def test_malformed_layout_with_matching_malformed_packet_refuses(self):
        # Before the repair the explicit appended-leaf check ran only when the packet LACKED the leaf, so each of these
        # (supplied spec and packet drifted together) decoded a wrongly shaped / typed saved copy.
        g = self.g
        cases = [(g.STATE_FIELDS, 'residual_tie_draws', [7], 'int32', [[0] * 7]),              # W13, current layout
                 (g.STATE_FIELDS, 'residual_tie_draws', [2], 'int32', [[0, 0]]),
                 (g.STATE_FIELDS, 'residual_tie_draws', [8], 'int64', [[0] * 8]),
                 (g.STATE_FIELDS, 'random_power_draws', [3], 'int32', [[0, 0, 0]]),            # W03b, current layout
                 (g.STATE_FIELDS, 'random_power_draws', [2], 'int64', [[0, 0]]),
                 (g.PRE_RESIDUAL_TIES_FIELDS, 'random_power_draws', [8], 'int32', [[0] * 8]),   # W03b, its own layout
                 (g.PRE_RESIDUAL_TIES_FIELDS, 'random_power_draws', [2], 'int16', [[0, 0]]),
                 (g.PRE_RANDOM_POWER_FIELDS, 'reflect_counter', [3], 'int32', [[0, 0, 0]]),    # W04, its own layout
                 (g.PRE_SIDE_CONDITION_FIELDS, 'shed_skin_draws', [2], 'int64', [[0, 0]]),
                 # W05: the multihit leaf on the current layout, and W13's leaf on K's (now historical) own layout.
                 (g.STATE_FIELDS, 'multihit_draws', [2, 19], 'int32', [[[0] * 19] * 2]),
                 (g.STATE_FIELDS, 'multihit_draws', [1, 20], 'int32', [[[0] * 20]]),
                 (g.STATE_FIELDS, 'multihit_draws', [20], 'int32', [[0] * 20]),
                 (g.STATE_FIELDS, 'multihit_draws', [2, 20], 'int64', [W05_ZERO]),
                 (g.PRE_MULTIHIT_FIELDS, 'residual_tie_draws', [7], 'int32', [[0] * 7]),
                 # W21: its two leaves on the current layout, and W05's leaf on W05's (now historical) own layout.
                 (g.STATE_FIELDS, 'quick_claw_draw', [1], 'int32', [[-1]]),
                 (g.STATE_FIELDS, 'quick_claw_draw', [], 'int64', [-1]),
                 (g.STATE_FIELDS, 'held_extra_draws', [2, 14], 'int32', [[[0] * 14] * 2]),
                 (g.PRE_HELD_EXTRA_FIELDS, 'multihit_draws', [2, 19], 'int32', [[[0] * 19] * 2]),
                 # W18: the crit_third leaf on the current layout, and W05's leaf on the (now historical) W21 layout.
                 (g.STATE_FIELDS, 'crit_third_draws', [2, 5], 'int32', [[[0] * 5] * 2]),
                 (g.STATE_FIELDS, 'crit_third_draws', [2, 6], 'int64', [W18_ZERO]),
                 (g.PRE_CRIT_THIRD_FIELDS, 'multihit_draws', [2, 19], 'int32', [[[0] * 19] * 2]),
                 # W27: the bounce_accuracy leaf on the current layout, and W05's leaf on the (now historical) W26 layout.
                 (g.STATE_FIELDS, 'bounce_accuracy_draws', [3], 'int32', [[0, 0, 0]]),
                 (g.STATE_FIELDS, 'bounce_accuracy_draws', [2], 'int64', [[0, 0]]),
                 (g.PRE_BOUNCE_ACCURACY_FIELDS, 'multihit_draws', [1, 20], 'int32', [[[0] * 20]])]
        for fields, name, shape, dtype, value in cases:
            with self.subTest(fields=len(fields), name=name, shape=shape, dtype=dtype):
                packet, layout = _packet(fields)
                packet[name] = value; layout[name] = {'shape': shape, 'dtype': dtype}
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: ' + name):
                    g.decode_state(packet, layout)

    def test_malformed_packet_against_a_correct_layout_still_refuses(self):
        g = self.g
        for name, value in (('residual_tie_draws', [[0] * 7]), ('random_power_draws', [[0, 0, 0]]),
                            # W05: a malformed current multihit copy (shape, bound, sign, float, bool cell)
                            ('multihit_draws', [[[0] * 20]]), ('multihit_draws', [[[0] * 19] * 2]),
                            ('multihit_draws', [[[8] + [0] * 19, [0] * 20]]),
                            ('multihit_draws', [[[0] * 19 + [4], [0] * 20]]),
                            ('multihit_draws', [[[-1] + [0] * 19, [0] * 20]]),
                            ('multihit_draws', [[[0.0] * 20] * 2]),
                            ('multihit_draws', [[[True] + [0] * 19, [0] * 20]]),
                            # W21: malformed current I4 leaves
                            ('quick_claw_draw', [5]), ('quick_claw_draw', [-2]), ('quick_claw_draw', [[0]]),
                            ('held_extra_draws', [[[0] * 14] * 2]),
                            ('held_extra_draws', [[[100] + [0] * 14, [0] * 15]]),
                            # W18: a malformed current crit_third copy (shape, bound, sign, float, bool cell)
                            ('crit_third_draws', [[[0] * 6]]), ('crit_third_draws', [[[3] + [0] * 5, [0] * 6]]),
                            ('crit_third_draws', [[[-1] + [0] * 5, [0] * 6]]), ('crit_third_draws', [[[0.0] * 6] * 2]),
                            ('crit_third_draws', [[[True] + [0] * 5, [0] * 6]])):
            with self.subTest(name=name, value=value):
                packet, layout = _packet(g.STATE_FIELDS)
                packet[name] = value
                with self.assertRaisesRegex(ValueError, name):
                    g.decode_state(packet, layout)

    def test_the_multihit_leaf_never_makes_an_older_layout(self):
        """W05: the leaf on any layout before K's complete one, or the current layout without K's leaf, refuses."""
        g = self.g
        for fields in (g.PRE_RESIDUAL_TIES_FIELDS | frozenset(g.MULTIHIT_FIELDS),
                       g.PRE_RANDOM_POWER_FIELDS | frozenset(g.MULTIHIT_FIELDS),
                       g.STATE_FIELDS - frozenset(g.RESIDUAL_TIES_FIELDS),
                       # W27: its leaf without W05's, and on the W03b layout.
                       g.STATE_FIELDS - frozenset(g.MULTIHIT_FIELDS),
                       g.PRE_RESIDUAL_TIES_FIELDS | frozenset(g.BOUNCE_ACCURACY_FIELDS)):
            with self.subTest(fields=sorted(set(g.STATE_FIELDS) ^ set(fields))):
                packet, layout = _packet(fields)
                with self.assertRaises(ValueError):
                    g.decode_state(packet, layout)

    def control(self, folder):
        control = object.__new__(self.g.ChanceControl)
        control.control = Path(folder) / 'chance.json'
        return control

    def chance(self, **extra):
        return dict(draws=np.zeros((1, 2, 12), int).tolist(), phazing=[[0, 0]], secondary=[[0, 0]],
                    sleep_talk=[[0, 0]], entry_ties=[[0, 0]], initial_tie=[0], **extra)

    def test_chance_control_current_historical_and_malformed_input_streams(self):
        g = self.g
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                packet, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([pending]))
                captured = lambda chance: dict(before=dict(state=packet), chance=chance, stream_id=1, request=2)
                with self.subTest(pending=pending, block='current'):
                    value = control.begin(captured(self.chance(random_power=[[5, 6]], residual_ties=[[1] * 8],
                                                               multihit=[W05_BANK])), layout)
                    self.assertEqual(value['random_power'], [0, 0] if pending else [5, 6])
                    self.assertEqual(value['residual_ties'], [0] * 8 if pending else [1] * 8)
                    self.assertEqual(value['multihit'], W05_ZERO if pending else W05_BANK)
                    self.assertNotIn('lock_fatigue', value)              # W05's eleven-field capture
                    self.assertEqual(json.loads(control.control.read_text()), value)
                with self.subTest(pending=pending, block='w06'):
                    # Gen 3 batch W06: the saved lock_fatigue_draws copy on a suspended turn, else the input
                    value = control.begin(captured(self.chance(multihit=[W05_BANK], lock_fatigue=[[1, 3]])), layout)
                    self.assertEqual(value['lock_fatigue'], [0, 0] if pending else [1, 3])
                    self.assertEqual(json.loads(control.control.read_text()), value)
                    self.assertNotIn('bounce_accuracy', value)       # W05's eleven-field capture: no bounce tape key
                with self.subTest(pending=pending, block='current_with_bounce_accuracy'):
                    # W27: the appended bounce_accuracy stream; the saved copy on a pending turn.
                    value = control.begin(captured(self.chance(random_power=[[5, 6]], residual_ties=[[1] * 8],
                                                               multihit=[W05_BANK], bounce_accuracy=[[7, 98]])), layout)
                    self.assertEqual(value['bounce_accuracy'], [0, 0] if pending else [7, 98])
                    self.assertEqual(json.loads(control.control.read_text()), value)
                with self.subTest(pending=pending, block='k_ten_field'):
                    # K's ten-field capture (no multihit stream) on the current layout: no multihit tape key.
                    value = control.begin(captured(self.chance(random_power=[[5, 6]], residual_ties=[[1] * 8])), layout)
                    self.assertEqual(value['residual_ties'], [0] * 8 if pending else [1] * 8)
                    self.assertNotIn('multihit', value)
                with self.subTest(pending=pending, block='historical'):
                    value = control.begin(captured(self.chance()), layout)
                    self.assertNotIn('random_power', value); self.assertNotIn('residual_ties', value)
                    self.assertNotIn('multihit', value); self.assertNotIn('lock_fatigue', value)
                # Before the repair a second row was sliced away ([0]) and, on a suspended turn, the captured input
                # stream was never looked at; both now refuse.
                for name, bad in (('residual_ties', [[0] * 8, [0] * 8]), ('residual_ties', [[0] * 7]),
                                  ('residual_ties', [[2] + [0] * 7]), ('random_power', [[0, 0], [0, 0]]),
                                  ('random_power', [[0, 30300]]), ('random_power', [[0.5, 0.5]]),
                                  # W05 only: malformed multihit input streams, checked whole on either turn.
                                  ('multihit', [W05_BANK, W05_BANK]), ('multihit', [[[0] * 19] * 2]),
                                  ('multihit', [[[8] + [0] * 19, [0] * 20]]), ('multihit', [[[-1] + [0] * 19, [0] * 20]]),
                                  ('multihit', [[[0.5] * 20] * 2]), ('multihit', [[[True] + [0] * 19, [0] * 20]]),
                                  # Gen 3 batch W06: finite_gameplay_comparison LOCK_FATIGUE_BOUND (4)
                                  ('lock_fatigue', [[0, 0], [0, 0]]), ('lock_fatigue', [[0] * 8]),
                                  ('lock_fatigue', [[0, 4]]), ('lock_fatigue', [[0.5, 0.5]]),
                                  # W19 only: malformed item_pick input streams, checked whole on either turn.
                                  ('item_pick', [[0, 0], [0, 0]]), ('item_pick', [[0]]), ('item_pick', [[0, 60]]),
                                  ('item_pick', [[-1, 0]]), ('item_pick', [[0.5, 0.5]]), ('item_pick', [[True, 0]]),
                                  # W27 only: malformed bounce_accuracy input streams.
                                  ('bounce_accuracy', [[0, 0], [0, 0]]), ('bounce_accuracy', [[0, 100]]),
                                  ('bounce_accuracy', [[0.5, 0.5]])):
                    with self.subTest(pending=pending, name=name, bad=bad):
                        with self.assertRaisesRegex(ValueError, 'actual original finite chance operands required'):
                            control.begin(captured(self.chance(**{name: bad})), layout)

    def test_chance_control_replays_the_saved_multihit_copy_not_the_input(self):
        """W05: on a suspended turn the tape's multihit is the state's saved copy, never the captured input (an optional
        raw input is not a saved-state operand); on a closed turn it is the input."""
        g = self.g
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                with self.subTest(pending=pending):
                    packet, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([pending]),
                                             multihit_draws=np.asarray([W05_SAVED if pending else W05_ZERO], np.int32))
                    value = control.begin(dict(before=dict(state=packet), chance=self.chance(multihit=[W05_BANK]),
                                               stream_id=1, request=2), layout)
                    self.assertEqual(value['multihit'], W05_SAVED if pending else W05_BANK)
                    self.assertEqual(json.loads(control.control.read_text())['multihit'], value['multihit'])
            # A suspended turn saved as K's complete 83-field packet has no saved multihit copy. Whether that same packet
            # is decoded against its own historical layout or against the current layout (which _state_values
            # also admits, and whose decode fills the absent bank with zeros), a capture carrying the W05 stream refuses
            # exactly: neither the captured input nor the decoded zero bank is replayed in place of the original bank.
            packet, own_layout = _packet(g.PRE_MULTIHIT_FIELDS, pending_residual=np.asarray([True]))
            self.assertNotIn('multihit_draws', packet)
            current_layout = _packet(g.STATE_FIELDS)[1]
            self.assertIn('multihit_draws', current_layout)
            for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                with self.subTest(pending=True, packet='k_83_field', layout=label):
                    # The decode itself still admits the packet (historical 83-field states are not rejected wholesale).
                    decoded = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                    self.assertEqual(np.asarray(decoded.multihit_draws).tolist(), [W05_ZERO])
                    control.control.unlink(missing_ok=True)
                    with self.assertRaisesRegex(ValueError, '^actual original finite chance operands required: multihit$'):
                        control.begin(dict(before=dict(state=packet), chance=self.chance(multihit=[W05_BANK]),
                                           stream_id=1, request=2), layout, installations=g.FRESH_CONSTRUCTION)
                    self.assertFalse(control.control.exists())     # nothing was written for the refused turn

    def test_chance_control_replays_or_refuses_the_saved_lock_fatigue_copy(self):
        """Gen 3 batch W06, the W05 rule above for the fourth optional stream: a suspended turn replays the state's saved
        copy; one saved as W05's complete 84-field packet never had a copy, so a capture carrying the stream refuses exactly
        and writes no tape, against its own layout or the current one, while the same packet closed replays the input."""
        g = self.g
        current_layout = _packet(g.STATE_FIELDS)[1]
        self.assertIn('lock_fatigue_draws', current_layout)
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                captured = lambda packet: dict(before=dict(state=packet), chance=self.chance(lock_fatigue=[[1, 3]]),
                                               stream_id=1, request=2)
                with self.subTest(pending=pending, packet='current'):
                    packet, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([pending]),
                                             lock_fatigue_draws=np.asarray([[3, 2] if pending else [0, 0]], np.int32))
                    value = control.begin(captured(packet), layout)
                    self.assertEqual(value['lock_fatigue'], [3, 2] if pending else [1, 3])
                    self.assertEqual(json.loads(control.control.read_text())['lock_fatigue'], value['lock_fatigue'])
                packet, own_layout = _packet(g.PRE_LOCK_FIELDS, pending_residual=np.asarray([pending]))
                self.assertNotIn('lock_fatigue_draws', packet)
                for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                    with self.subTest(pending=pending, packet='pre_lock', layout=label):
                        self.assertEqual(
                            np.asarray(g.decode_state(packet, layout,
                                                      installations=g.FRESH_CONSTRUCTION).lock_fatigue_draws).tolist(),
                            [[0, 0]])
                        control.control.unlink(missing_ok=True)
                        if pending:
                            with self.assertRaisesRegex(ValueError,
                                                        '^actual original finite chance operands required: lock_fatigue$'):
                                control.begin(captured(packet), layout, installations=g.FRESH_CONSTRUCTION)
                            self.assertFalse(control.control.exists())
                        else:
                            self.assertEqual(control.begin(captured(packet), layout,
                                                           installations=g.FRESH_CONSTRUCTION)['lock_fatigue'], [1, 3])

    def test_chance_control_refuses_a_bounce_accuracy_copy_the_saved_packet_never_had(self):
        """W27: a suspended turn saved as W26's complete 120-field packet has no saved bounce_accuracy copy; a capture
        carrying the stream refuses exactly and writes no tape, while the packet's own multihit copy does not refuse. A
        capture without the stream, and a packet that carries the leaf, replay as before."""
        g = self.g
        bank = np.asarray([W05_SAVED], np.int32)
        packet, own_layout = _packet(g.PRE_BOUNCE_ACCURACY_FIELDS, pending_residual=np.asarray([True]), multihit_draws=bank)
        self.assertNotIn('bounce_accuracy_draws', packet)
        current_layout = _packet(g.STATE_FIELDS)[1]
        captured = lambda saved, chance: dict(before=dict(state=saved), chance=chance, stream_id=1, request=2)
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                with self.subTest(packet='w26', layout=label):
                    control.control.unlink(missing_ok=True)
                    with self.assertRaisesRegex(ValueError,
                                                '^actual original finite chance operands required: bounce_accuracy$'):
                        control.begin(captured(packet, self.chance(multihit=[W05_BANK], bounce_accuracy=[[7, 98]])), layout)
                    self.assertFalse(control.control.exists())
                    value = control.begin(captured(packet, self.chance(multihit=[W05_BANK])), layout)
                    self.assertEqual(value['multihit'], W05_SAVED)
                    self.assertNotIn('bounce_accuracy', value)
            for saved in ([[31, 4]], [[0, 0]]):
                with self.subTest(packet='current', saved=saved):
                    own, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([True]),
                                          bounce_accuracy_draws=np.asarray(saved, np.int32))
                    value = control.begin(captured(own, self.chance(bounce_accuracy=[[7, 98]])), layout)
                    self.assertEqual(value['bounce_accuracy'], saved[0])

    def test_chance_control_historical_packet_positive_controls(self):
        """W05 positive controls beside the refusal above: the same K 83-field packet still works, against its own
        layout and the current one, when the turn is closed (the captured input is replayed) or when the capture is
        bank-less (no multihit tape key; K's own saved copies are replayed); an actual current pending packet replays its
        own saved bank, and an ordinary fresh current packet replays the input."""
        g = self.g
        ties = np.asarray([[0, 1, 1, 0, 0, 0, 0, 0]], np.int32); power = np.asarray([[30299, 4]], np.int32)
        current_layout = _packet(g.STATE_FIELDS)[1]
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                packet, own_layout = _packet(g.PRE_MULTIHIT_FIELDS, residual_tie_draws=ties, random_power_draws=power,
                                             pending_residual=np.asarray([pending]))
                for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                    captured = lambda chance: dict(before=dict(state=packet), chance=chance, stream_id=1, request=2)
                    if not pending:
                        with self.subTest(pending=pending, packet='k_83_field', layout=label, capture='w05'):
                            # Closed historical decoding: the step's own input, not a saved copy.
                            value = control.begin(captured(self.chance(multihit=[W05_BANK])), layout,
                                                  installations=g.FRESH_CONSTRUCTION)
                            self.assertEqual(value['multihit'], W05_BANK)
                            self.assertEqual(json.loads(control.control.read_text())['multihit'], W05_BANK)
                    with self.subTest(pending=pending, packet='k_83_field', layout=label, capture='bank_less'):
                        # Bank-less historical capture (K's ten-field ChanceInputs): no multihit key on the tape.
                        value = control.begin(captured(self.chance(random_power=[[5, 6]], residual_ties=[[1] * 8])),
                                              layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertNotIn('multihit', value)
                        self.assertEqual(value['random_power'], power[0].tolist() if pending else [5, 6])
                        self.assertEqual(value['residual_ties'], ties[0].tolist() if pending else [1] * 8)
            for pending in (False, True):
                with self.subTest(pending=pending, packet='current'):
                    # An actual current pending copy replays its own saved bank; an ordinary fresh copy replays the input.
                    packet, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([pending]),
                                             multihit_draws=np.asarray([W05_SAVED if pending else W05_ZERO], np.int32))
                    value = control.begin(dict(before=dict(state=packet), chance=self.chance(multihit=[W05_BANK]),
                                               stream_id=1, request=2), layout)
                    self.assertEqual(value['multihit'], W05_SAVED if pending else W05_BANK)

    def test_chance_control_delayed_accuracy(self):
        """W08: the input roll on a closed turn, the saved copy on a suspended one; a suspended W05 84-field packet has no
        saved copy, so a capture carrying the stream refuses and writes no tape; a malformed input refuses on either turn."""
        g = self.g
        self.assertEqual(len(g.PRE_FUTURE_ATTACK_FIELDS), 84)
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                with self.subTest(pending=pending, packet='current'):
                    packet, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([pending]),
                                             delayed_accuracy_draws=np.asarray([[7, 98]], np.int32))
                    value = control.begin(dict(before=dict(state=packet), chance=self.chance(delayed_accuracy=[[99, 3]]),
                                               stream_id=1, request=2), layout)
                    self.assertEqual(value['delayed_accuracy'], [7, 98] if pending else [99, 3])
                    self.assertEqual(json.loads(control.control.read_text()), value)
                for bad in ([[0, 100]], [[-1, 0]], [[0]], [[0, 0], [0, 0]], [[0.5, 0.5]], [[True, 0]]):
                    with self.subTest(pending=pending, bad=bad):
                        with self.assertRaisesRegex(ValueError, 'actual original finite chance operands required'):
                            control.begin(dict(before=dict(state=packet), chance=self.chance(delayed_accuracy=bad),
                                               stream_id=1, request=2), layout)
            for pending in (False, True):
                packet, own_layout = _packet(g.PRE_FUTURE_ATTACK_FIELDS, pending_residual=np.asarray([pending]))
                for label, layout in (('historical_layout', own_layout), ('current_layout', _packet(g.STATE_FIELDS)[1])):
                    captured = lambda chance: dict(before=dict(state=packet), chance=chance, stream_id=1, request=2)
                    with self.subTest(pending=pending, packet='w05', layout=label):
                        control.control.unlink(missing_ok=True)
                        self.assertNotIn('delayed_accuracy',
                                         control.begin(captured(self.chance()), layout, installations=g.FRESH_CONSTRUCTION))
                        control.control.unlink()
                        if pending:
                            with self.assertRaisesRegex(
                                    ValueError, '^actual original finite chance operands required: delayed_accuracy$'):
                                control.begin(captured(self.chance(delayed_accuracy=[[99, 3]])), layout,
                                              installations=g.FRESH_CONSTRUCTION)
                            self.assertFalse(control.control.exists())
                        else:
                            value = control.begin(captured(self.chance(delayed_accuracy=[[99, 3]])), layout,
                                                  installations=g.FRESH_CONSTRUCTION)
                            self.assertEqual(value['delayed_accuracy'], [99, 3])

    def test_chance_control_w21_streams(self):
        """Gen 3 batch W21: held_extra follows the multihit rule. The tape's quick_claw is the EFFECTIVE roll (I4.R3): the
        input on a move request; the kept quick_claw_draw on a suspended turn AND on a plain replacement request (-1 goes on
        the tape as itself). A kept roll the saved packet never had refuses; W17's 111-field packet closed replays both
        inputs; malformed input streams refuse on any turn."""
        g = self.g
        saved_row = [[7] * 6 + [3] * 9, [1] * 15]
        fresh_row = [[99] * 6 + [9] * 9, [0] * 15]
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            captured = lambda packet, **streams: dict(before=dict(state=packet), chance=self.chance(**streams),
                                                      stream_id=1, request=2)
            for label, pending, forced, kept in (('move', False, False, False), ('suspended', True, True, True),
                                                 ('replacement', False, True, True)):
                for roll in (0, 3, -1):
                    with self.subTest(turn=label, saved_roll=roll):
                        packet, layout = _packet(
                            g.STATE_FIELDS, pending_residual=np.asarray([pending]),
                            forced_switch=np.asarray([[forced, False]]), quick_claw_draw=np.asarray([roll], np.int32),
                            held_extra_draws=np.asarray([saved_row if pending else [[0] * 15] * 2], np.int32))
                        value = control.begin(captured(packet, quick_claw=[2], held_extra=[fresh_row]), layout)
                        self.assertEqual(value['quick_claw'], roll if kept else 2)
                        self.assertEqual(value['held_extra'], saved_row if pending else fresh_row)
                        value = control.begin(captured(packet), layout)
                        self.assertNotIn('quick_claw', value); self.assertNotIn('held_extra', value)
            old, own_layout = _packet(g.PRE_HELD_EXTRA_FIELDS, pending_residual=np.asarray([False]))
            for layout in (own_layout, _packet(g.STATE_FIELDS)[1]):
                value = control.begin(captured(old, quick_claw=[2], held_extra=[fresh_row]), layout)
                self.assertEqual((value['quick_claw'], value['held_extra']), (2, fresh_row))
            for name, pending, streams in (('held_extra', True, dict(held_extra=[fresh_row])),
                                           ('quick_claw', True, dict(quick_claw=[2])),
                                           ('quick_claw', False, dict(quick_claw=[2]))):
                old, own_layout = _packet(g.PRE_HELD_EXTRA_FIELDS, pending_residual=np.asarray([pending]),
                                          forced_switch=np.asarray([[True, False]]))
                with self.subTest(refused=name, pending=pending), self.assertRaisesRegex(
                        ValueError, f'^actual original finite chance operands required: {name}$'):
                    control.begin(captured(old, **streams), own_layout)
            packet, layout = _packet(g.STATE_FIELDS)
            for name, bad in (('quick_claw', [5]), ('quick_claw', [-1]), ('quick_claw', [True]), ('quick_claw', [0, 0]),
                              ('held_extra', [[[0] * 14] * 2]), ('held_extra', [[[0] * 14 + [10], [0] * 15]]),
                              ('held_extra', [[[0.0] * 15] * 2])):
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(
                        ValueError, 'actual original finite chance operands required: ' + name):
                    control.begin(captured(packet, **{name: bad}), layout)

    def test_chance_control_replays_or_refuses_the_saved_crit_third_copy(self):
        """W18 (wave-9 integration), the same rule: a suspended turn replays the state's saved copy, a closed one the input;
        a suspended W21-layout packet has no saved copy, so a capture carrying the stream refuses and writes nothing, while
        a capture without it keeps its historical reading."""
        g = self.g
        current_layout = _packet(g.STATE_FIELDS)[1]
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                with self.subTest(pending=pending, packet='current'):
                    packet, layout = _packet(g.STATE_FIELDS, pending_residual=np.asarray([pending]),
                                             crit_third_draws=np.asarray([W18_SAVED if pending else W18_ZERO], np.int32))
                    value = control.begin(dict(before=dict(state=packet), chance=self.chance(crit_third=[W18_BANK]),
                                               stream_id=1, request=2), layout)
                    self.assertEqual(value['crit_third'], W18_SAVED if pending else W18_BANK)
                    self.assertEqual(json.loads(control.control.read_text())['crit_third'], value['crit_third'])
                    for bad in ([W18_BANK, W18_BANK], [[[0] * 5] * 2], [[[3] + [0] * 5, [0] * 6]], [[[0.5] * 6] * 2],
                                [[[True] + [0] * 5, [0] * 6]]):
                        with self.assertRaisesRegex(ValueError, 'actual original finite chance operands required'):
                            control.begin(dict(before=dict(state=packet), chance=self.chance(crit_third=bad), stream_id=1,
                                               request=2), layout)
                packet, own_layout = _packet(g.PRE_CRIT_THIRD_FIELDS, pending_residual=np.asarray([pending]),
                                             multihit_draws=np.asarray([W05_SAVED if pending else W05_ZERO], np.int32))
                for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                    with self.subTest(pending=pending, packet='w21', layout=label):
                        self.assertEqual(np.asarray(g.decode_state(packet, layout).crit_third_draws).tolist(), [W18_ZERO])
                        captured = lambda chance: dict(before=dict(state=packet), chance=chance, stream_id=1, request=2)
                        value = control.begin(captured(self.chance(multihit=[W05_BANK])), layout)
                        self.assertNotIn('crit_third', value)
                        self.assertEqual(value['multihit'], W05_SAVED if pending else W05_BANK)
                        control.control.unlink(missing_ok=True)
                        carrying = captured(self.chance(multihit=[W05_BANK], crit_third=[W18_BANK]))
                        if pending:
                            with self.assertRaisesRegex(ValueError,
                                                        '^actual original finite chance operands required: crit_third$'):
                                control.begin(carrying, layout)
                            self.assertFalse(control.control.exists())     # nothing was written for the refused turn
                        else:
                            self.assertEqual(control.begin(carrying, layout)['crit_third'], W18_BANK)

    # The same rule for the two older optional streams: a suspended turn replays a saved random_power / residual_ties copy
    # only when the actual saved packet carries that leaf. The complete layout immediately before each leaf is the
    # historical case: PRE_RANDOM_POWER_FIELDS (W04, no random_power_draws) and PRE_RESIDUAL_TIES_FIELDS (W03b, which has
    # random_power_draws but no residual_tie_draws).

    def test_chance_control_refuses_a_random_power_copy_the_saved_packet_never_had(self):
        """A suspended turn saved as the complete W04 packet has no saved random_power copy. Against its own layout or the
        current one, a capture carrying a valid random_power stream refuses exactly and writes no tape; the decode itself
        is still admitted with the neutral zero copy."""
        g = self.g
        packet, own_layout = _packet(g.PRE_RANDOM_POWER_FIELDS, pending_residual=np.asarray([True]))
        self.assertNotIn('random_power_draws', packet)
        current_layout = _packet(g.STATE_FIELDS)[1]
        self.assertIn('random_power_draws', current_layout)
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                for streams in (dict(random_power=[[5, 6]]),
                                # several streams: random_power's block is reached first, so it refuses first
                                dict(random_power=[[5, 6]], residual_ties=[[1] * 8], multihit=[W05_BANK])):
                    with self.subTest(pending=True, packet='w04', layout=label, streams=sorted(streams)):
                        decoded = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertEqual(np.asarray(decoded.random_power_draws).tolist(), [[0, 0]])
                        control.control.unlink(missing_ok=True)
                        with self.assertRaisesRegex(ValueError,
                                                    '^actual original finite chance operands required: random_power$'):
                            control.begin(dict(before=dict(state=packet), chance=self.chance(**streams),
                                               stream_id=1, request=2), layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertFalse(control.control.exists())     # nothing was written for the refused turn

    def test_chance_control_random_power_positive_controls(self):
        """Beside the refusal above: the same W04 packet closed replays the captured stream; a W04 capture without the
        stream keeps its historical reading (no tape key) pending or closed; a packet that actually carries
        random_power_draws replays its saved copy, including a legitimate all-zero one."""
        g = self.g
        current_layout = _packet(g.STATE_FIELDS)[1]
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                packet, own_layout = _packet(g.PRE_RANDOM_POWER_FIELDS, pending_residual=np.asarray([pending]))
                captured = lambda chance: dict(before=dict(state=packet), chance=chance, stream_id=1, request=2)
                for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                    if not pending:
                        with self.subTest(pending=pending, packet='w04', layout=label, capture='random_power'):
                            # Closed historical decoding: the step's own input, not a saved copy.
                            value = control.begin(captured(self.chance(random_power=[[5, 6]])), layout,
                                                  installations=g.FRESH_CONSTRUCTION)
                            self.assertEqual(value['random_power'], [5, 6])
                            self.assertEqual(json.loads(control.control.read_text())['random_power'], [5, 6])
                    with self.subTest(pending=pending, packet='w04', layout=label, capture='without_random_power'):
                        decoded = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertEqual(np.asarray(decoded.random_power_draws).tolist(), [[0, 0]])
                        value = control.begin(captured(self.chance()), layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertNotIn('random_power', value)
                        self.assertEqual(json.loads(control.control.read_text()), value)
            for fields in (g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_MULTIHIT_FIELDS, g.PRE_LOCK_FIELDS, g.STATE_FIELDS):
                for saved in ([[30299, 4]], [[0, 0]]):
                    packet, own_layout = _packet(fields, pending_residual=np.asarray([True]),
                                                 random_power_draws=np.asarray(saved, np.int32))
                    self.assertIn('random_power_draws', packet)
                    for label, layout in (('own_layout', own_layout), ('current_layout', current_layout)):
                        with self.subTest(pending=True, fields=len(fields), saved=saved, layout=label):
                            chance = self.chance(random_power=[[5, 6]])
                            value = control.begin(dict(before=dict(state=packet), chance=chance, stream_id=1, request=2),
                                                  layout, installations=g.FRESH_CONSTRUCTION)
                            self.assertEqual(value['random_power'], saved[0])
                            self.assertEqual(json.loads(control.control.read_text())['random_power'], saved[0])

    def test_chance_control_refuses_a_residual_ties_copy_the_saved_packet_never_had(self):
        """A suspended turn saved as the complete W03b packet has no saved residual_ties copy. Against its own layout or
        the current one, a capture carrying a valid residual_ties stream refuses exactly and writes no tape; the packet's
        own random_power copy does not refuse, and the decode itself is still admitted with the neutral zero copy."""
        g = self.g
        packet, own_layout = _packet(g.PRE_RESIDUAL_TIES_FIELDS, pending_residual=np.asarray([True]),
                                     random_power_draws=np.asarray([[30299, 4]], np.int32))
        self.assertNotIn('residual_tie_draws', packet)
        self.assertIn('random_power_draws', packet)
        current_layout = _packet(g.STATE_FIELDS)[1]
        self.assertIn('residual_tie_draws', current_layout)
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                for streams in (dict(residual_ties=[[1] * 8]),
                                dict(random_power=[[5, 6]], residual_ties=[[1] * 8]),
                                dict(random_power=[[5, 6]], residual_ties=[[1] * 8], multihit=[W05_BANK])):
                    with self.subTest(pending=True, packet='w03b', layout=label, streams=sorted(streams)):
                        decoded = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertEqual(np.asarray(decoded.residual_tie_draws).tolist(), [[0] * 8])
                        control.control.unlink(missing_ok=True)
                        with self.assertRaisesRegex(ValueError,
                                                    '^actual original finite chance operands required: residual_ties$'):
                            control.begin(dict(before=dict(state=packet), chance=self.chance(**streams),
                                               stream_id=1, request=2), layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertFalse(control.control.exists())     # nothing was written for the refused turn

    def test_chance_control_residual_ties_positive_controls(self):
        """Beside the refusal above: the same W03b packet closed replays the captured stream; a W03b capture without the
        stream keeps its historical reading (no tape key; its own saved random_power copy on a suspended turn) pending
        or closed; a packet that actually carries residual_tie_draws replays its saved copy, including a legitimate
        all-zero one."""
        g = self.g
        power = np.asarray([[30299, 4]], np.int32)
        current_layout = _packet(g.STATE_FIELDS)[1]
        with tempfile.TemporaryDirectory() as folder:
            control = self.control(folder)
            for pending in (False, True):
                packet, own_layout = _packet(g.PRE_RESIDUAL_TIES_FIELDS, random_power_draws=power,
                                             pending_residual=np.asarray([pending]))
                captured = lambda chance: dict(before=dict(state=packet), chance=chance, stream_id=1, request=2)
                for label, layout in (('historical_layout', own_layout), ('current_layout', current_layout)):
                    if not pending:
                        with self.subTest(pending=pending, packet='w03b', layout=label, capture='residual_ties'):
                            # Closed historical decoding: the step's own input, not a saved copy.
                            value = control.begin(captured(self.chance(residual_ties=[[1] * 8])), layout,
                                                  installations=g.FRESH_CONSTRUCTION)
                            self.assertEqual(value['residual_ties'], [1] * 8)
                            self.assertEqual(json.loads(control.control.read_text())['residual_ties'], [1] * 8)
                    with self.subTest(pending=pending, packet='w03b', layout=label, capture='without_residual_ties'):
                        decoded = g.decode_state(packet, layout, installations=g.FRESH_CONSTRUCTION)
                        self.assertEqual(np.asarray(decoded.residual_tie_draws).tolist(), [[0] * 8])
                        value = control.begin(captured(self.chance(random_power=[[5, 6]])), layout,
                                              installations=g.FRESH_CONSTRUCTION)
                        self.assertNotIn('residual_ties', value)
                        self.assertEqual(value['random_power'], power[0].tolist() if pending else [5, 6])
                        self.assertEqual(json.loads(control.control.read_text()), value)
            for fields in (g.PRE_MULTIHIT_FIELDS, g.PRE_LOCK_FIELDS, g.STATE_FIELDS):
                for saved in ([[0, 1, 1, 0, 0, 0, 0, 0]], [[0] * 8]):
                    packet, own_layout = _packet(fields, pending_residual=np.asarray([True]),
                                                 residual_tie_draws=np.asarray(saved, np.int32))
                    self.assertIn('residual_tie_draws', packet)
                    for label, layout in (('own_layout', own_layout), ('current_layout', current_layout)):
                        with self.subTest(pending=True, fields=len(fields), saved=saved, layout=label):
                            chance = self.chance(residual_ties=[[1] * 8])
                            value = control.begin(dict(before=dict(state=packet), chance=chance, stream_id=1, request=2),
                                                  layout, installations=g.FRESH_CONSTRUCTION)
                            self.assertEqual(value['residual_ties'], saved[0])
                            self.assertEqual(json.loads(control.control.read_text())['residual_ties'], saved[0])


if __name__ == '__main__':
    unittest.main()
