"""Mechanics batch 1: ten table-level Gen 3 moves (Swagger, Mud-Slap, Rock Smash, Flash, Water Pulse, Icy Wind,
Blizzard, Dynamic Punch, Rock Tomb, Leer) and Keen Eye's accuracy guard.

Two kinds of check:
- the rows against the pinned simulator's own Gen 3 move data (gpu_engine/move_proof.load_facts, which reads
  Dex.forGen(3) through node), when a built Showdown checkout is available: chance, status, stages and confusion;
- identity: with the ten moves named, every table equals the tables where their slots hold unknown moves, except
  the ten moves' own cells and Keen Eye's accuracy cells (no other move's or ability's row changes).

The two-engine proofs are the records under gpu_engine/move_proofs (tests/test_gpu_engine_move_proof.py).
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH = ('swagger', 'mudslap', 'rocksmash', 'flash', 'waterpulse', 'icywind', 'blizzard', 'dynamicpunch', 'rocktomb',
         'leer')
STAGES = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
OTHER_MOVES = ('splash', 'irontail', 'mudshot', 'signalbeam', 'psybeam', 'charm', 'icebeam', 'tackle')
ABILITIES = ['_none', 'clearbody', 'hypercutter', 'keeneye', 'owntempo', 'shielddust', 'serenegrace', 'whitesmoke']


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


MOVES = ['_none', *OTHER_MOVES, *BATCH]


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def tables(self, moves):
        from gpu_engine import effects, secondary
        meta = metadata(moves)
        return dict(effects=effects.from_metadata(meta), secondary=secondary.from_metadata(meta))

    def test_only_the_batch_cells_and_keen_eye_change(self):
        named = self.tables(MOVES)
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = self.tables(renamed)
        batch_rows = {MOVES.index(m) for m in BATCH}
        keen_eye = ABILITIES.index('keeneye')
        for family in ('effects', 'secondary'):
            for field in named[family]._fields:
                a, b = getattr(named[family], field), getattr(other[family], field)
                if a is None or b is None:
                    self.assertIs(a, b, field);continue
                a, b = np.asarray(a), np.asarray(b)
                self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
                rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
                self.assertTrue(rows <= batch_rows, (family, field, sorted(rows - batch_rows)))
        # Keen Eye's row is the one ability row that differs from the code before the batch: accuracy only.
        from gpu_engine import effects, secondary
        for table in (named['effects'].drop_block, named['secondary'].drop_block):
            row = np.asarray(table)[keen_eye].tolist()
            self.assertEqual(row, [False, False, False, False, False, True, False])
        for ability in ('clearbody', 'whitesmoke'):
            self.assertTrue(np.asarray(named['secondary'].drop_block)[ABILITIES.index(ability)].all())
            self.assertTrue(np.asarray(named['secondary'].clear_body)[ABILITIES.index(ability)])

    def test_secondary_drop_block_keeps_iron_tails_rows(self):
        """Iron Tail's Def drop is blocked by exactly the abilities that blocked it before (Clear Body, White Smoke)."""
        t = self.tables(MOVES)['secondary']
        block = np.asarray(t.drop_block)[:, 1]
        self.assertEqual(block.tolist(), np.asarray(t.clear_body).tolist())


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """Each batch row against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        from gpu_engine import effects, mechanics as m, secondary
        meta = metadata(MOVES)
        cls.e, cls.s, cls.m = effects.from_metadata(meta), secondary.from_metadata(meta), m

    def stages(self, boosts):
        return [int((boosts or {}).get(k, 0)) for k in STAGES]

    def test_secondary_rows(self):
        status_code = {'frz': self.m.FRZ, 'par': self.m.PAR, 'brn': self.m.BRN, 'psn': self.m.PSN}
        for move in BATCH:
            with self.subTest(move=move):
                i = MOVES.index(move)
                entries = self.facts[move]['secondaries']
                if self.facts[move]['category'] == 'Status':
                    self.assertEqual(entries, []);self.assertEqual(int(np.asarray(self.s.chance)[i]), 0);continue
                self.assertEqual(len(entries), 1)
                entry = entries[0]
                self.assertEqual(int(np.asarray(self.s.chance)[i]), entry['chance'])
                self.assertEqual(int(np.asarray(self.s.status)[i]), status_code.get(entry['status'], self.m.NONE))
                self.assertEqual(bool(np.asarray(self.s.confusion)[i]), entry['volatileStatus'] == 'confusion')
                want = self.stages(entry['boosts'])
                speed_only = want == [0, 0, 0, 0, -1, 0, 0]
                self.assertEqual(bool(np.asarray(self.s.speed_drop)[i]), speed_only)
                got = np.asarray(self.s.target_drops)[i].tolist()
                self.assertEqual(got, [0] * 7 if speed_only else want)

    def test_primary_rows(self):
        for move in BATCH:
            with self.subTest(move=move):
                i = MOVES.index(move)
                f = self.facts[move]
                self.assertEqual(np.asarray(self.e.target_boosts)[i].tolist(),
                                 self.stages(f['boosts']) if f['category'] == 'Status' else [0] * 7)
                self.assertEqual(bool(np.asarray(self.e.confuse)[i]), f['volatileStatus'] == 'confusion')
                self.assertEqual(int(np.asarray(self.e.status)[i]), 0)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class EveryImplementedRowTests(unittest.TestCase):
    """Every move with a non-neutral cell in the secondary or primary effect tables, built over the whole Gen 3 move
    list, against the simulator's own Gen 3 data: so a changed row of any move (not only this batch's) fails here."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effects, mechanics as m, move_proof, secondary
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        meta = metadata(cls.moves)
        cls.e, cls.s, cls.m = effects.from_metadata(meta), secondary.from_metadata(meta), m
        cls.status = {'par': m.PAR, 'brn': m.BRN, 'psn': m.PSN, 'tox': m.TOX, 'slp': m.SLP, 'frz': m.FRZ}

    def stages(self, boosts):
        return [int((boosts or {}).get(k, 0)) for k in STAGES]

    def implemented(self):
        a = lambda t: np.asarray(t)
        s, e = self.s, self.e
        rows = (a(s.chance) > 0) | (a(s.status) != 0) | a(s.confusion) | a(s.speed_drop) | a(s.spd_drop) | a(s.flinch) \
            | a(s.self_omni) | a(s.target_drops).any(1) | a(s.self_boosts).any(1) | a(e.target_boosts).any(1) | a(e.confuse)
        return [self.moves[i] for i in np.flatnonzero(rows)]

    def test_rows_cover_more_than_the_batch(self):
        self.assertTrue(set(BATCH) <= set(self.implemented()))
        self.assertGreater(len(self.implemented()), 30)

    def test_secondary_rows_match_the_simulator(self):
        a = lambda t: np.asarray(t)
        for move in self.implemented():
            f = self.facts[move]
            i = self.moves.index(move)
            if f['category'] == 'Status':continue
            with self.subTest(move=move):
                entries = f['secondaries']
                self.assertEqual(len(entries), 1, entries)
                entry = entries[0]
                self.assertEqual(int(a(self.s.chance)[i]), entry['chance'])
                self.assertEqual(int(a(self.s.status)[i]), self.status.get(entry['status'], self.m.NONE))
                self.assertEqual(bool(a(self.s.confusion)[i]), entry['volatileStatus'] == 'confusion')
                self.assertEqual(bool(a(self.s.flinch)[i]), entry['volatileStatus'] == 'flinch')
                target = [0] * 7
                target[3] -= int(bool(a(self.s.spd_drop)[i]))
                target[4] -= int(bool(a(self.s.speed_drop)[i]))
                target = [x + y for x, y in zip(target, a(self.s.target_drops)[i].tolist())]
                self.assertEqual(target, self.stages(entry['boosts']))
                own = a(self.s.self_boosts)[i].tolist()
                if a(self.s.self_omni)[i]:own = [x + y for x, y in zip(own, [1, 1, 1, 1, 1, 0, 0])]
                self.assertEqual(own, self.stages((entry['self'] or {}).get('boosts')))

    def test_primary_rows_match_the_simulator(self):
        a = lambda t: np.asarray(t)
        for move in self.implemented():
            f = self.facts[move]
            i = self.moves.index(move)
            if f['category'] != 'Status':continue
            with self.subTest(move=move):
                self.assertEqual(a(self.e.target_boosts)[i].tolist(),
                                 self.stages(f['boosts']) if f['target'] != 'self' else [0] * 7)
                self.assertEqual(bool(a(self.e.confuse)[i]), f['volatileStatus'] == 'confusion')


if __name__ == '__main__':
    unittest.main()
