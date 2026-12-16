"""Gen 3 batch R3: damage-move rows in gpu_engine/damage_moves.py.

Members ported: Absorb, Leech Life and Mega Drain (family D06, drain [1,2]). They join Giga Drain's existing drain
row and reuse its step path unchanged (transition.py drain block: heal max(1, floor(dealt/2)), ceil through a
Substitute, Liquid Ooze reversal).

Member left out: Double Kick (family D04). Its multihit:2 row would make Double Kick a multi-hit contact move, which
the chance planners refuse for the whole table (chance_consumers.py and phase_d_chance.py, CONTACT_MULTIHIT: the
contact abilities read one roll per action, while Gen 3 runs DamagingHit after every hit). It waits for the multi-hit
mechanism (M01).

Four kinds of check:
- rows: each member's cells against the simulator's numbers, written here as literals with their source lines;
- identity: with the batch named, every damage-move table equals the one where those slots hold unknown moves,
  except the batch's own drain cells;
- simulator data (needs node and a built Showdown): the rows against gpu_engine/move_proof.load_facts, and every
  drain or multi-hit row over the whole Gen 3 move list;
- behaviour: one step per lane, the new moves draining exactly as Giga Drain does.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH = ('absorb', 'leechlife', 'megadrain')
LEFT_OUT = ('doublekick',)
OTHER_MOVES = ('gigadrain', 'bonemerang', 'seismictoss', 'sonicboom', 'doubleedge', 'counter', 'mirrorcoat',
               'hiddenpowerfire', 'tackle', 'splash')
ABILITIES = ['_none', 'rockhead', 'liquidooze']
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH, *LEFT_OUT]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones).
SIMULATOR = {
    # data/moves.ts:20-33 (drain [1,2] at :29); data/mods/gen5/moves.ts:2-5 flags only; data/mods/gen3/moves.ts:6-9 pp 20.
    'absorb': dict(drain=[1, 2], multihit=None, basePower=20, type='Grass', category='Special'),
    # data/moves.ts:10195-10208 (drain [1,2] at :10204); data/mods/gen6/moves.ts:52-56 basePower 20, pp 15;
    # data/mods/gen5/moves.ts:494-497 flags {contact, protect, mirror, metronome}.
    'leechlife': dict(drain=[1, 2], multihit=None, basePower=20, type='Bug', category='Physical'),
    # data/moves.ts:11576-11590 (drain [1,2] at :11585); data/mods/gen5/moves.ts:550-553 flags only;
    # data/mods/gen3/moves.ts:391-394 pp 10.
    'megadrain': dict(drain=[1, 2], multihit=None, basePower=40, type='Grass', category='Special'),
    # data/moves.ts:3936-3950 (multihit 2 at :3945, flags contact at :3944); no gen3-gen8 mod entry. LEFT OUT.
    'doublekick': dict(drain=None, multihit=2, basePower=30, type='Fighting', category='Physical'),
}


def metadata(moves, contact=()):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags={'protect': 1, 'contact': int(name in contact)}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's damage-move cells against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import damage_moves
        cls.t = damage_moves.from_metadata(metadata(MOVES))

    def cell(self, field, move):
        return int(np.asarray(getattr(self.t, field))[MOVES.index(move)])

    def test_drain_rows_take_the_simulator_denominator(self):
        for move in BATCH:
            with self.subTest(move=move):
                num, den = SIMULATOR[move]['drain']
                self.assertEqual(num, 1)                              # drain_amount is a fixed [1,2] half
                self.assertEqual(self.cell('drain_den', move), den)
                self.assertEqual(self.cell('hits', move), 1)          # multihit absent: one hit
                for field in ('level_damage', 'constant_damage', 'recoil_den', 'struggle', 'counter_kind',
                              'hidden_power'):
                    self.assertEqual(self.cell(field, move), 0, field)

    def test_giga_drain_and_bonemerang_rows_unchanged(self):
        self.assertEqual(self.cell('drain_den', 'gigadrain'), 2)       # data/moves.ts:6574 drain [1,2]
        self.assertEqual(self.cell('hits', 'bonemerang'), 2)           # data/moves.ts:1671 multihit 2
        self.assertEqual(np.asarray(self.t.drain_den).nonzero()[0].tolist(),
                         sorted(MOVES.index(m) for m in ('gigadrain', *BATCH)))
        self.assertEqual(np.asarray(self.t.hits).tolist(),
                         [2 if m == 'bonemerang' else 1 for m in MOVES])

    def test_double_kick_is_left_out(self):
        """Double Kick (multihit 2, contact) stays one hit: a multi-hit contact row is refused by the chance planners
        (CONTACT_MULTIHIT), so it is not in this batch's ported fragment."""
        self.assertEqual(SIMULATOR['doublekick']['multihit'], 2)
        self.assertEqual(self.cell('hits', 'doublekick'), 1)
        self.assertEqual(self.cell('drain_den', 'doublekick'), 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import damage_moves
        named = damage_moves.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = damage_moves.from_metadata(metadata(renamed))
        batch_rows = {MOVES.index(m) for m in BATCH}
        changed_fields = set()
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            self.assertTrue(rows <= batch_rows, (field, sorted(rows - batch_rows)))
            if rows:changed_fields.add(field)
        self.assertEqual(changed_fields, {'drain_den'})


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The rows against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import damage_moves, move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.t = damage_moves.from_metadata(metadata(MOVES))
        cls.moves = ['_none'] + sorted(cls.facts)
        cls.all = damage_moves.from_metadata(metadata(cls.moves))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)

    def test_batch_rows(self):
        for move in BATCH:
            with self.subTest(move=move):
                f = self.facts[move]
                self.assertEqual(f['drain'][0], 1)
                self.assertEqual(int(np.asarray(self.t.drain_den)[MOVES.index(move)]), f['drain'][1])
                self.assertIsNone(f['multihit'])
                self.assertEqual(f['fns']['move'], [])                # no handler beyond the plain drain field

    def test_every_drain_row_matches_the_simulator(self):
        """Over the whole Gen 3 move list: drain_den is nonzero exactly for the ported [1,2] drain moves, and each
        simulator drain move without a row is a known unported one (Dream Eater, M11b)."""
        den = np.asarray(self.all.drain_den)
        for i, move in enumerate(self.moves[1:], start=1):
            drain = self.facts[move]['drain']
            with self.subTest(move=move):
                if den[i]:
                    self.assertEqual(drain, [1, int(den[i])])
                elif drain:
                    self.assertIn(move, {'dreameater'})
        self.assertEqual({self.moves[i] for i in np.flatnonzero(den)}, {'gigadrain', *BATCH})

    def test_no_multi_hit_contact_row(self):
        """The invariant behind leaving Double Kick out: no move with hits > 1 makes contact (chance_consumers.py and
        phase_d_chance.py refuse such a table), and every hits row equals the simulator's fixed multihit."""
        hits = np.asarray(self.all.hits)
        for i in np.flatnonzero(hits > 1):
            move = self.moves[int(i)]
            with self.subTest(move=move):
                self.assertFalse(self.facts[move]['flags'].get('contact'))
                self.assertEqual(self.facts[move]['multihit'], int(hits[i]))
        self.assertTrue(self.facts['doublekick']['flags'].get('contact'))


NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)
B = 8
STEP_MOVES = ['_none', 'gigadrain', 'absorb', 'megadrain', 'leechlife', 'splash', 'protect', 'struggle']
GIGADRAIN, ABSORB, MEGADRAIN, LEECHLIFE, SPLASH, PROTECT, STRUGGLE = range(1, 8)
STEP_TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost',
              'steel', 'fire', 'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
NORMAL, BUG, GRASS = 1, 7, 12
LIQUIDOOZE = 2
# The engine's catalog powers for these moves (Gen 3 view): Absorb 20, Mega Drain 40, Leech Life 20 (above),
# Giga Drain 60 (data/mods/gen4/moves.ts:589-592), Struggle 50.
POWER = {GIGADRAIN: 60, ABSORB: 20, MEGADRAIN: 40, LEECHLIFE: 20, STRUGGLE: 50}
TYPE = {GIGADRAIN: GRASS, ABSORB: GRASS, MEGADRAIN: GRASS, LEECHLIFE: BUG}
PHYSICAL = {LEECHLIFE, STRUGGLE}
ALWAYS = {SPLASH, PROTECT, STRUGGLE}
PRIORITY = {PROTECT: 3}
PROTECTABLE = {GIGADRAIN, ABSORB, MEGADRAIN, LEECHLIFE, STRUGGLE}
CONTACT = {LEECHLIFE, STRUGGLE}


def step_metadata():
    rows = [None] + [{'id': name, 'source_type': 'Normal', 'category': 'Physical' if i in PHYSICAL else
                      ('Special' if i in POWER else 'Status'),
                      'flags': {'protect': int(i in PROTECTABLE), 'contact': int(i in CONTACT)}}
                     for i, name in enumerate(STEP_MOVES) if i]
    return {'vocabulary': {'moves': STEP_MOVES, 'types': STEP_TYPES, 'abilities': ABILITIES,
                           'items': ['_none', 'leftovers'], 'species': ['_none', 'a', 'b', 'c', 'd', 'e', 'f']},
            'moves': rows}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DrainBehaviourTests(unittest.TestCase):
    """Absorb, Mega Drain and Leech Life heal through the existing drain path exactly as Giga Drain does
    (pattern: tests/test_gpu_engine_fidelity_a2.py test_giga_drain_heals_half_and_liquid_ooze_reverses)."""
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import damage_moves, effects, items, transition
        from gpu_engine.state import BattleState, empty_state
        cls.jax, cls.j, cls.t, cls.State, cls.empty = jax, j, transition, BattleState, staticmethod(empty_state)
        meta = step_metadata();n = len(STEP_MOVES)
        num = np.ones((18, 18), np.int32)
        cls.table = transition.MoveTable(
            j.asarray([POWER.get(i, 0) for i in range(n)], j.int32), j.asarray([TYPE.get(i, NORMAL) for i in range(n)], j.int32),
            j.asarray([i in PHYSICAL for i in range(n)]), j.asarray([100] * n, j.int32),
            j.asarray([i in ALWAYS for i in range(n)]), j.asarray([PRIORITY.get(i, 0) for i in range(n)], j.int32),
            j.asarray(num), j.ones((18, 18), j.int32), j.array(STRUGGLE),
            effects=effects.from_metadata(meta), items=items.from_metadata(meta),
            damage_moves=damage_moves.from_metadata(meta))
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        """Side 0 faster, both actives at full 300 HP using Splash; lanes: per-lane {field: [(index, value), ...]}."""
        j = self.j;s = self.empty(B, seed=4243)
        s = s._replace(hp=j.full_like(s.hp, 300), max_hp=j.full_like(s.max_hp, 300),
            stats=j.full_like(s.stats, 200).at[..., 0].set(300).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (B, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(B, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, edits in enumerate(lanes):
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        return self.State(**{k: j.asarray(v) for k, v in arrays.items()})

    def chance(self):
        """No crit, max damage roll, accuracy roll 0, Protect succeeds (as fidelity A2's fixed block)."""
        j = self.j;draws = np.zeros((B, 2, 12), np.int32);draws[:, :, 1:3] = 99;draws[:, :, 4] = 15;draws[:, :, 5] = 15
        z = j.zeros((B, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(draws), phazing=z, secondary=j.full((B, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(B, j.int32))

    def play(self, s, table=None):
        out = self.step(s, self.j.zeros((B, 2), self.j.int32), self.table if table is None else table, self.chance())
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()))
        return out.state

    @staticmethod
    def lane(move, *extra, foe=SPLASH):
        out = {'moves': [((0, 0, 0), move), ((1, 0, 0), foe)]}
        for part in extra:
            for k, v in part.items():out.setdefault(k, []).extend(v)
        return out

    def lanes(self):
        low = {'hp': [((0, 0), 100)]}
        return [
            self.lane(ABSORB, low),                                                        # heal floor(dealt/2)
            self.lane(MEGADRAIN, low),
            self.lane(LEECHLIFE, low),
            self.lane(GIGADRAIN, low),                                                     # the existing row, same law
            self.lane(ABSORB, {'ability': [((1, 0), LIQUIDOOZE)]}),                        # Ooze: drainer loses it
            self.lane(ABSORB, low, {'substitute_hp': [((1, 0), 5)]}),                      # sub: ceil(5/2)
            self.lane(ABSORB, low, {'hp': [((1, 0), 1)]}),                                 # min 1
            self.lane(MEGADRAIN, low, foe=PROTECT),                                        # Protect: nothing
        ]

    def test_new_drain_moves_heal_like_giga_drain(self):
        s = self.build(self.lanes())
        out = self.play(s)
        foe = 300 - np.asarray(out.hp)[:, 1, 0];own = np.asarray(out.hp)[:, 0, 0]
        for k in range(4):
            with self.subTest(lane=k):
                self.assertGreater(int(foe[k]), 2)
                self.assertEqual(int(own[k]), 100 + int(foe[k]) // 2)
        self.assertEqual(int(own[4]), 300 - int(foe[4]) // 2)
        self.assertEqual((int(out.substitute_hp[5, 1, 0]), int(foe[5]), int(own[5])), (0, 0, 100 + 3))
        self.assertEqual((int(out.hp[6, 1, 0]), int(own[6])), (0, 101))
        self.assertEqual((int(foe[7]), int(own[7])), (0, 100))

    def test_the_drain_row_is_what_heals(self):
        """With the batch's drain cells zeroed the same hits heal nothing: the behaviour comes from the R3 rows."""
        dm = self.table.damage_moves
        zeroed = dm.drain_den.at[self.j.asarray([ABSORB, MEGADRAIN, LEECHLIFE])].set(0)
        table = self.table._replace(damage_moves=dm._replace(drain_den=zeroed))
        s = self.build(self.lanes())
        out = self.play(s, table)
        own = np.asarray(out.hp)[:, 0, 0]
        self.assertEqual(own[[0, 1, 2, 5, 6, 7]].tolist(), [100] * 6)
        self.assertEqual(int(own[4]), 300)
        self.assertGreater(int(own[3]), 100)                                               # Giga Drain still drains


if __name__ == '__main__':
    unittest.main()
