"""The confusion secondary's living-target gate, isolated: Signal Beam's and Psybeam's 10% confusion never lands on a target the
hit knocked out (secondary.apply_chance_effects: `get(state.hp) > 0`; Showdown's addVolatile fails on a fainted target).

The two-engine probes signalbeam_blocks / psybeam_blocks end on a KO of a level-5 Smeargle, which also has Own Tempo, so they do
not isolate this gate. Here the roll always triggers. For each move's susceptible pair, only target HP differs; separate zero-HP
Own Tempo controls exercise both blocks. The probes gpu_engine/effect_probes/{signalbeam,psybeam}_ko.json are the Showdown side (a susceptible
level-5 Zigzagoon knocked out by the hit). Light by design: the secondary call only, no step compile.
"""
import importlib.util
import unittest

import numpy as np

from test_gpu_engine_psybeam import OWNTEMPO, PSYBEAM, SIGNALBEAM, metadata

HAS_JAX = bool(importlib.util.find_spec('jax'))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LivingTargetGateTests(unittest.TestCase):
    def run_cases(self, cases):
        import jax.numpy as j
        from gpu_engine import secondary
        from gpu_engine.state import empty_state
        table = secondary.from_metadata(metadata())
        lanes = len(cases)
        s = empty_state(lanes, seed=11)
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        arrays['hp'][:] = 100;arrays['max_hp'][:] = 100;arrays['done'][:] = False
        for lane, (_, target_hp, ability) in enumerate(cases):
            arrays['hp'][lane, 1, 0] = target_hp
            arrays['ability'][lane, 1, 0] = ability
        before = type(s)(**{k: j.asarray(v) for k, v in arrays.items()})
        move = j.asarray([c[0] for c in cases], j.int32)
        out, attempted = secondary.apply_chance_effects(before, j.zeros(lanes, j.int32), move, j.zeros(lanes, j.int32),
                                                        j.full(lanes, 3, j.int32), table, eligible=j.ones(lanes, bool),
                                                        substitute_hit=j.zeros(lanes, bool))
        return before, out, np.asarray(attempted)

    def test_a_knocked_out_susceptible_target_is_never_confused(self):
        # (move, target HP after the hit, target ability: 0 = none, which refuses nothing)
        cases = [(SIGNALBEAM, 0, 0), (PSYBEAM, 0, 0),          # KO'd by the hit: the gate alone stops it
                 (SIGNALBEAM, 1, 0), (PSYBEAM, 1, 0),          # one HP left: confused for 2+3
                 (SIGNALBEAM, 0, OWNTEMPO), (PSYBEAM, 0, OWNTEMPO)]   # both blocks at once (the blocks probes' case)
        before, out, attempted = self.run_cases(cases)
        self.assertEqual(np.asarray(out.confusion_counter)[:, 1, 0].tolist(), [0, 0, 5, 5, 0, 0])
        # A fainted target is not even an attempt (no lifecycle write to refuse); Own Tempo on a living target is.
        self.assertEqual(attempted.tolist(), [False, False, True, True, False, False])
        # Nothing else moves: not the fainted target's other leaves, nor the user's, nor any other mon's.
        for name in out._fields:
            if name != 'confusion_counter':
                np.testing.assert_array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(before, name)), name)
        changed = np.asarray(out.confusion_counter) != np.asarray(before.confusion_counter)
        self.assertEqual(np.argwhere(changed).tolist(), [[2, 1, 0], [3, 1, 0]])

    def test_the_gate_reads_only_the_target_slot(self):
        """A fainted bench member or a fainted user does not stop the confusion on a living active target."""
        import jax.numpy as j
        from gpu_engine import secondary
        from gpu_engine.state import empty_state
        table = secondary.from_metadata(metadata())
        s = empty_state(2, seed=12)
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        arrays['hp'][:] = 100;arrays['max_hp'][:] = 100;arrays['done'][:] = False
        arrays['hp'][0, 1, 1:] = 0           # lane 0: the target's whole bench fainted
        arrays['hp'][1, 0, 0] = 0            # lane 1: the user fainted (its own recoil, say) after the hit
        s = type(s)(**{k: j.asarray(v) for k, v in arrays.items()})
        out, attempted = secondary.apply_chance_effects(s, j.zeros(2, j.int32), j.asarray([SIGNALBEAM, PSYBEAM], j.int32),
                                                        j.zeros(2, j.int32), j.full(2, 1, j.int32), table,
                                                        eligible=j.ones(2, bool), substitute_hit=j.zeros(2, bool))
        self.assertEqual(np.asarray(out.confusion_counter)[:, 1, 0].tolist(), [3, 3])
        self.assertEqual(np.asarray(attempted).tolist(), [True, True])


class ProbeTests(unittest.TestCase):
    def test_ko_probes_isolate_the_gate(self):
        """The KO probes' target refuses nothing: no Own Tempo, no Shield Dust, no item, and the roll axis includes a trigger."""
        import json
        from pathlib import Path
        from gpu_engine import effect_probe as probe
        root = Path(__file__).resolve().parents[1] / 'gpu_engine/effect_probes'
        for move in ('signalbeam', 'psybeam'):
            s = probe.load_scenario(root / f'{move}_ko.json')
            target = s['teams'][1][0]
            self.assertEqual((target['species'], target['ability'], target['item'], target['level']), ('Zigzagoon', 'Pickup', '', 5))
            self.assertEqual(s['teams'][0], json.loads((root / f'{move}.json').read_text())['teams'][0])
            self.assertIn(move, s['teams'][0][0]['moves'])
            self.assertEqual([c['case_id'] for c in probe.enumerate_cases(s)], ['roll=0', 'roll=99'])


if __name__ == '__main__':
    unittest.main()
