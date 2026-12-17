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


def _zeros_block(batch=1):
    import jax.numpy as j
    from gpu_engine import transition
    z = lambda *shape: j.zeros(shape, j.int32)
    return transition.ChanceInputs(z(batch, 2, 12), z(batch, 2), z(batch, 2), z(batch, 2), z(batch, 2), z(batch),
                                   effect=z(batch, 2, len(transition.EFFECT_BOUNDS)), shed_skin=z(batch, 2),
                                   random_power=z(batch, 2), residual_ties=z(batch, transition.RESIDUAL_TIES_COLUMNS))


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
        sampled = _sampled_block(1)
        for name in transition.ChanceInputs._fields:
            self.assertEqual(tuple(getattr(sampled, name).shape), shapes[name], name)
        self.assertEqual(set(self.p.KEY_DERIVED_CHANCE), set(transition.ChanceInputs._fields) - set(REQUIRED))

    def test_current_block_passes(self):
        # Before the repair: zip(chance, eight shapes, strict=True) raised for every ten-field block.
        for chance in (_zeros_block(), _sampled_block(1)):
            self.p.check_grid_chance(chance)
            with self.assertRaisesRegex(ValueError, 'typed in-bounds grid root index'):
                self.grid(chance)

    def test_historical_block_passes(self):
        from gpu_engine import transition
        block = _zeros_block()
        for chance in (transition.ChanceInputs(*block[:6]),                     # six-field explicit caller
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
                 ('random_power', j.zeros((1, 2), j.float32)), ('effect', j.zeros((1, 2, 4), j.int32))]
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

    def test_an_undeclared_appended_field_refuses_by_name(self):
        shapes = self.p.grid_chance_shapes()
        with patch.object(self.p, 'grid_chance_shapes', lambda: {k: v for k, v in shapes.items() if k != 'residual_ties'}):
            with self.assertRaisesRegex(ValueError, 'undeclared residual_ties'):
                self.p.check_grid_chance(_zeros_block())


# ---------------------------------------------------------------------------------------------------------------------
# 2. device_selfplay_profile._validate: tested in tests/test_gpu_engine_device_selfplay_profile.py
#    (test_current_historical_and_malformed_chance_blocks, on its real-shape fixture and a real sampled block).

# ---------------------------------------------------------------------------------------------------------------------
# 3. device_rollout_truth: the historical chance-capsule reader.

def _capsule(**overrides):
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
        arrays = self.drt.chance_capsule(_capsule())
        self.assertEqual(tuple(arrays), transition.ChanceInputs._fields)
        self.assertTrue(all(a.dtype == np.int32 for a in arrays.values()))
        out = self.child(_capsule())
        self.assertEqual(np.asarray(out.residual_ties).tolist(), [[1, 0, 1, 1, 0, 0, 1, 0]])
        self.assertEqual(np.asarray(out.random_power).tolist(), [[17, 30299]])
        sampled = {k: np.asarray(v).tolist() for k, v in _sampled_block(1)._asdict().items()}   # as the bank's _host
        self.assertEqual(set(self.drt.chance_capsule(sampled)), set(transition.ChanceInputs._fields))

    def test_historical_capsules(self):
        # Before the repair: only effect / shed_skin could be absent, so a pre-W13 capture was rejected.
        for absent in (('residual_ties',), ('random_power', 'residual_ties'),
                       ('effect', 'shed_skin', 'random_power', 'residual_ties'), ('random_power',)):
            with self.subTest(absent=absent):
                capsule = _capsule(**{name: ... for name in absent})
                self.assertEqual(set(self.drt.chance_capsule(capsule)), set(capsule))
                out = self.child(capsule)
                for name in absent:
                    self.assertIsNone(getattr(out, name), name)       # the step derives it from the keys
        legacy = self.drt.chance_capsule(_capsule(effect=[[[0, 0, 0, 1], [15, 0, 3, 0]]]))   # pre-infatuation width
        self.assertEqual(legacy['effect'].shape, (1, 2, 4))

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
            effect_bound=(_capsule(effect=[[[16, 0, 0, 0, 0], [0] * 5]]), 'effect'))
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
        # random_power_draws / residual_tie_draws = where(resuming, state.<copy>, input)); the capsule carries none.
        from gpu_engine import state as engine_state
        self.assertEqual(set(self.drt.OPTIONAL_CAPSULE_FIELDS), {'effect', 'shed_skin', 'random_power', 'residual_ties'})
        self.assertTrue({'random_power_draws', 'residual_tie_draws'} <= set(engine_state.BattleState._fields))
        self.assertFalse(set(self.drt.OPTIONAL_CAPSULE_FIELDS) & set(engine_state.BattleState._fields))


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
        packet, layout = _packet(self.g.STATE_FIELDS, residual_tie_draws=ties, random_power_draws=power,
                                 pending_residual=np.asarray([True]))
        state = self.g.decode_state(packet, layout)
        np.testing.assert_array_equal(np.asarray(state.residual_tie_draws), ties)
        np.testing.assert_array_equal(np.asarray(state.random_power_draws), power)

    def test_historical_layouts(self):
        g = self.g
        for fields in (g.PRE_RESIDUAL_TIES_FIELDS, g.PRE_RANDOM_POWER_FIELDS, g.PRE_SIDE_CONDITION_FIELDS):
            for own_layout in (True, False):
                with self.subTest(fields=len(fields), own_layout=own_layout):
                    packet, layout = _packet(fields)
                    if not own_layout:
                        layout = _packet(g.STATE_FIELDS)[1]
                    state = g.decode_state(packet, layout)
                    self.assertEqual(np.asarray(state.residual_tie_draws).tolist(), [[0] * 8])
                    if fields != g.PRE_RESIDUAL_TIES_FIELDS:
                        self.assertEqual(np.asarray(state.random_power_draws).tolist(), [[0, 0]])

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
                 (g.PRE_SIDE_CONDITION_FIELDS, 'shed_skin_draws', [2], 'int64', [[0, 0]])]
        for fields, name, shape, dtype, value in cases:
            with self.subTest(fields=len(fields), name=name, shape=shape, dtype=dtype):
                packet, layout = _packet(fields)
                packet[name] = value; layout[name] = {'shape': shape, 'dtype': dtype}
                with self.assertRaisesRegex(ValueError, 'actual state shape/type changed: ' + name):
                    g.decode_state(packet, layout)

    def test_malformed_packet_against_a_correct_layout_still_refuses(self):
        g = self.g
        for name, value in (('residual_tie_draws', [[0] * 7]), ('random_power_draws', [[0, 0, 0]])):
            with self.subTest(name=name):
                packet, layout = _packet(g.STATE_FIELDS)
                packet[name] = value
                with self.assertRaisesRegex(ValueError, name):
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
                    value = control.begin(captured(self.chance(random_power=[[5, 6]], residual_ties=[[1] * 8])), layout)
                    self.assertEqual(value['random_power'], [0, 0] if pending else [5, 6])
                    self.assertEqual(value['residual_ties'], [0] * 8 if pending else [1] * 8)
                    self.assertEqual(json.loads(control.control.read_text()), value)
                with self.subTest(pending=pending, block='historical'):
                    value = control.begin(captured(self.chance()), layout)
                    self.assertNotIn('random_power', value); self.assertNotIn('residual_ties', value)
                # Before the repair a second row was sliced away ([0]) and, on a suspended turn, the captured input
                # stream was never looked at; both now refuse.
                for name, bad in (('residual_ties', [[0] * 8, [0] * 8]), ('residual_ties', [[0] * 7]),
                                  ('residual_ties', [[2] + [0] * 7]), ('random_power', [[0, 0], [0, 0]]),
                                  ('random_power', [[0, 30300]]), ('random_power', [[0.5, 0.5]])):
                    with self.subTest(pending=pending, name=name, bad=bad):
                        with self.assertRaisesRegex(ValueError, 'actual original finite chance operands required'):
                            control.begin(captured(self.chance(**{name: bad})), layout)


if __name__ == '__main__':
    unittest.main()
