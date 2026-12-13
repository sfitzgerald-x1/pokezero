"""Psybeam's 10% confusion secondary: Signal Beam's one-entry effect (gpu_engine/secondary.py), on authored tables and lanes.

Showdown f76228a1 data/moves.ts psybeam: secondary {chance: 10, volatileStatus: 'confusion'}, no Gen 3 override. The
two-engine probes gpu_engine/effect_probes/psybeam*.json are the Showdown gate. Light by design: the table and the
secondary call only (no step compile); the step's confusion code is Signal Beam's, covered by test_gpu_engine_fidelity_b.
"""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying', 'psychic', 'bug',
         'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, PSYCHIC, BUG = 1, 11, 12
MOVES = ['_none', 'splash', 'signalbeam', 'psybeam', 'psychic', 'tackle']
SPLASH, SIGNALBEAM, PSYBEAM, PSYCHIC_MOVE, TACKLE = range(1, 6)
ABILITIES = ['_none', 'serenegrace', 'shielddust', 'owntempo']
SERENEGRACE, SHIELDDUST, OWNTEMPO = range(1, 4)
B = 8


def metadata(moves=MOVES):
    def row(name, power, typ, category, flags=None):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=20,
                    accuracy=100, priority=0, flags=flags or {'protect': 1})
    rows = [None, row('splash', 0, NORMAL, 'Status', {}), row('signalbeam', 75, BUG, 'Physical'),
            row('psybeam', 65, PSYCHIC, 'Special'), row('psychic', 90, PSYCHIC, 'Special'),
            row('tackle', 35, NORMAL, 'Physical', {'contact': 1, 'protect': 1})]
    rows = [None if r is None else dict(r, id=name) for r, name in zip(rows, moves)]
    return {'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableTests(unittest.TestCase):
    def test_psybeam_row_is_signal_beams_entry(self):
        from gpu_engine import mechanics as m, secondary
        t = secondary.from_metadata(metadata())
        self.assertEqual(int(np.asarray(t.chance)[PSYBEAM]), 10)
        self.assertEqual(np.flatnonzero(np.asarray(t.confusion)).tolist(), [SIGNALBEAM, PSYBEAM])
        for field in t._fields:
            value = np.asarray(getattr(t, field))
            if value.shape[:1] == (len(MOVES),):
                np.testing.assert_array_equal(value[PSYBEAM], value[SIGNALBEAM], field)
        self.assertEqual(int(np.asarray(t.status)[PSYBEAM]), m.NONE)

    def test_every_other_row_and_field_is_unchanged(self):
        """The tables with Psybeam named equal the tables where its slot holds an unknown move, except Psybeam's own
        chance and confusion cells: no other move's row, and no ability-indexed field, changes."""
        from gpu_engine import secondary
        named = secondary.from_metadata(metadata())
        renamed = list(MOVES);renamed[PSYBEAM] = 'notamove'
        other = secondary.from_metadata(metadata(renamed))
        differing = {}
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = sorted({int(i) for i in np.argwhere(a != b)[:, 0]}) if a.ndim else ([0] if a != b else [])
            if rows:differing[field] = rows
        self.assertEqual(differing, {'chance': [PSYBEAM], 'confusion': [PSYBEAM]})

    def test_constants(self):
        from gpu_engine import secondary
        self.assertEqual(secondary.CONFUSION_MOVES[:2], ('signalbeam', 'psybeam'))
        self.assertEqual(secondary.EXTRA_CHANCES['psybeam'], 10)
        self.assertNotIn('psybeam', secondary.EFFECTS)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceEffectTests(unittest.TestCase):
    """secondary.apply_chance_effects with Psybeam (side 0 acts on side 1), one authored lane per case."""
    def test_gates(self):
        import jax.numpy as j
        from gpu_engine import secondary
        from gpu_engine.state import empty_state
        table = secondary.from_metadata(metadata())
        # (move, roll, duration roll, edits, eligible, substitute hit)
        cases = [
            (PSYBEAM, 9, 3, {}, True, False),                                                # 0 confusion 2+3
            (PSYBEAM, 10, 0, {}, True, False),                                               # 1 no trigger at 10
            (PSYBEAM, 9, 0, {'ability': [((1, 0), OWNTEMPO)]}, True, False),                 # 2 Own Tempo
            (PSYBEAM, 9, 0, {'confusion_counter': [((1, 0), 2)]}, True, False),              # 3 already confused
            (PSYBEAM, 9, 0, {'ability': [((1, 0), SHIELDDUST)]}, True, False),               # 4 Shield Dust
            (PSYBEAM, 9, 0, {}, True, True),                                                 # 5 Substitute hit
            (PSYBEAM, 19, 1, {'ability': [((0, 0), SERENEGRACE)]}, True, False),             # 6 Serene Grace: 20
            (PSYCHIC_MOVE, 0, 0, {}, True, False),                                           # 7 Psychic: no confusion
        ]
        s = empty_state(B, seed=7)
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        arrays['hp'][:] = 100;arrays['max_hp'][:] = 100;arrays['done'][:] = False
        for lane, (_, _, _, edits, _, _) in enumerate(cases):
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        s = type(s)(**{k: j.asarray(v) for k, v in arrays.items()})
        col = lambda i, dtype=j.int32: j.asarray([c[i] for c in cases], dtype)
        out, attempted = secondary.apply_chance_effects(s, j.zeros(B, j.int32), col(0), col(1), col(2), table,
                                                        eligible=col(4, bool), substitute_hit=col(5, bool))
        self.assertEqual(np.asarray(out.confusion_counter)[:, 1, 0].tolist(), [5, 0, 0, 2, 0, 0, 3, 0])
        self.assertEqual(np.asarray(attempted).tolist(), [True, False, True, True, False, False, True, False])
        for name in out._fields:
            if name != 'confusion_counter':
                np.testing.assert_array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(s, name)), name)


class ProbeAndLedgerTests(unittest.TestCase):
    def test_probes_mirror_signal_beams(self):
        """psybeam, psybeam_blocks and psybeam_slow are Signal Beam's probes with the move swapped; psybeam_chance adds the
        chance threshold, Serene Grace and the Dark immunity."""
        from gpu_engine import effect_probe as probe
        directory = ROOT / 'gpu_engine/effect_probes'
        for name in ('psybeam', 'psybeam_blocks', 'psybeam_slow'):
            mine = json.loads((directory / f'{name}.json').read_text())
            theirs = json.loads((directory / f"{name.replace('psybeam', 'signalbeam')}.json").read_text())
            swapped = copy.deepcopy(theirs['teams'])
            for team in swapped:
                for mon in team:mon['moves'] = ['psybeam' if x == 'signalbeam' else x for x in mon['moves']]
            self.assertEqual(mine['teams'], swapped, name)
            for key in ('script', 'axes', 'tape', 'tape_steps', 'expect', 'require_fields'):
                self.assertEqual(mine.get(key), theirs.get(key), (name, key))
            self.assertEqual(mine['move'], name)
        chance = probe.load_scenario(directory / 'psybeam_chance.json')
        self.assertEqual([c['case_id'] for c in probe.enumerate_cases(chance)], ['roll=9', 'roll=10', 'roll=19', 'roll=20'])

    def test_ledger_registration(self):
        from gpu_engine.coverage import ledger, registry
        self.assertEqual(registry()['psybeam']['status'], 'SELECTED_EFFECT_IMPLEMENTED')
        row = ledger(dict(move_slots=1, move_frequency=[{'id': 'psybeam', 'count': 1}]), root=ROOT)['rows'][0]
        self.assertIn('tests/test_gpu_engine_psybeam.py', row['check_references'])

    def test_regress_plugin_declares_allowances(self):
        from gpu_engine.v2e_regress import ALL, ALLOWED, PLUGINS
        self.assertTrue(all(e in ALLOWED for e in PLUGINS['PSY']))
        self.assertIs(ALLOWED['psybeam'], ALL)


if __name__ == '__main__':
    unittest.main()
