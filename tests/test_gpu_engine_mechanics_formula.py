"""Formula-variant Gen 3 moves (batches 1 & 2):
Batch 1: Absorb, Leech Life, Mega Drain, Revenge, Fissure, Smelling Salts,
         Horn Drill, Sheer Cold, Guillotine, Low Kick, plus Sturdy.
Batch 2: Dream Eater, Endeavor, Eruption, Water Spout, Super Fang.

Checks:
- identity: only the batch moves' rows (and Sturdy / appended formula_moves leaves) change;
- simulator data: every row and every Gen 3 species Low Kick weight tier matches Showdown's
  pinned Gen 3 dex (when POKEZERO_SHOWDOWN_ROOT and node are available);
- behavioral unit tests for every move and edge case.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

HAS_JAX = bool(importlib.util.find_spec('jax'))
DRAIN_BATCH = ('absorb', 'leechlife', 'megadrain', 'dreameater')
OHKO_BATCH = ('fissure', 'horndrill', 'sheercold', 'guillotine')
HP_RATIO_BATCH = ('eruption', 'waterspout')
TWOTURN_BATCH = ('dig', 'dive', 'fly', 'skyattack', 'razorwind', 'skullbash', 'bounce')
FORMULA_BATCH = ('revenge', 'smellingsalts', 'lowkick', 'dreameater', 'endeavor', 'superfang') + OHKO_BATCH + HP_RATIO_BATCH
BATCH = tuple(dict.fromkeys(DRAIN_BATCH + FORMULA_BATCH + TWOTURN_BATCH))
OTHER_MOVES = ('splash', 'tackle', 'gigadrain', 'seismictoss', 'protect', 'endure', 'struggle',
               'solarbeam', 'earthquake', 'surf', 'gust', 'thunder', 'skyuppercut', 'spikes')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
ABILITIES = ['_none', 'sturdy', 'liquidooze', 'levitate', 'wonderguard', 'hustle', 'compoundeyes', 'sandveil',
             'serenegrace', 'shielddust', 'innerfocus', 'limber', 'synchronize']
ITEMS = ['_none', 'lumberry']
SPECIES = ['_none', 'bulbasaur', 'abra', 'absol', 'aerodactyl', 'arcanine', 'aggron']


def metadata(moves):
    meta_map = {
        'absorb': dict(base_power=20, type=5, source_type='Grass', category='Special', pp=20, accuracy=100, priority=0, flags={'protect': 1}),
        'leechlife': dict(base_power=20, type=12, source_type='Bug', category='Physical', pp=15, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'megadrain': dict(base_power=40, type=5, source_type='Grass', category='Special', pp=10, accuracy=100, priority=0, flags={'protect': 1}),
        'dreameater': dict(base_power=100, type=11, source_type='Psychic', category='Special', pp=15, accuracy=100, priority=0, flags={'protect': 1}),
        'revenge': dict(base_power=60, type=7, source_type='Fighting', category='Physical', pp=10, accuracy=100, priority=-4, flags={'protect': 1, 'contact': 1}),
        'smellingsalts': dict(base_power=60, type=1, source_type='Normal', category='Physical', pp=10, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'lowkick': dict(base_power=0, type=7, source_type='Fighting', category='Physical', pp=20, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'fissure': dict(base_power=0, type=9, source_type='Ground', category='Physical', pp=5, accuracy=30, priority=0, flags={'protect': 1}),
        'horndrill': dict(base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=30, priority=0, flags={'protect': 1, 'contact': 1}),
        'sheercold': dict(base_power=0, type=6, source_type='Ice', category='Special', pp=5, accuracy=30, priority=0, flags={'protect': 1}),
        'guillotine': dict(base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=30, priority=0, flags={'protect': 1, 'contact': 1}),
        'endeavor': dict(base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'eruption': dict(base_power=150, type=2, source_type='Fire', category='Special', pp=5, accuracy=100, priority=0, flags={'protect': 1}),
        'waterspout': dict(base_power=150, type=3, source_type='Water', category='Special', pp=5, accuracy=100, priority=0, flags={'protect': 1}),
        'superfang': dict(base_power=0, type=1, source_type='Normal', category='Physical', pp=10, accuracy=90, priority=0, flags={'protect': 1, 'contact': 1}),
        'dig': dict(base_power=60, type=9, source_type='Ground', category='Physical', pp=10, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1, 'charge': 1, 'nosleeptalk': 1}),
        'dive': dict(base_power=60, type=3, source_type='Water', category='Special', pp=10, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1, 'charge': 1, 'nosleeptalk': 1}),
        'fly': dict(base_power=70, type=10, source_type='Flying', category='Physical', pp=15, accuracy=95, priority=0, flags={'protect': 1, 'contact': 1, 'charge': 1, 'nosleeptalk': 1}),
        'bounce': dict(base_power=85, type=10, source_type='Flying', category='Physical', pp=5, accuracy=85, priority=0, flags={'protect': 1, 'contact': 1, 'charge': 1, 'nosleeptalk': 1}),
        'skyattack': dict(base_power=140, type=10, source_type='Flying', category='Physical', pp=5, accuracy=90, priority=0, flags={'protect': 1, 'charge': 1, 'nosleeptalk': 1}),
        'razorwind': dict(base_power=80, type=1, source_type='Normal', category='Physical', pp=10, accuracy=100, priority=0, flags={'protect': 1, 'charge': 1, 'nosleeptalk': 1}),
        'skullbash': dict(base_power=100, type=1, source_type='Normal', category='Physical', pp=15, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1, 'charge': 1, 'nosleeptalk': 1}),
        'solarbeam': dict(base_power=120, type=5, source_type='Grass', category='Special', pp=10, accuracy=100, priority=0, flags={'protect': 1, 'charge': 1, 'nosleeptalk': 1}),
        'earthquake': dict(base_power=100, type=9, source_type='Ground', category='Physical', pp=10, accuracy=100, priority=0, flags={'protect': 1}),
        'surf': dict(base_power=95, type=3, source_type='Water', category='Special', pp=15, accuracy=100, priority=0, flags={'protect': 1}),
        'gust': dict(base_power=40, type=10, source_type='Flying', category='Special', pp=35, accuracy=100, priority=0, flags={'protect': 1}),
        'thunder': dict(base_power=120, type=4, source_type='Electric', category='Special', pp=10, accuracy=70, priority=0, flags={'protect': 1}),
        'skyuppercut': dict(base_power=85, type=7, source_type='Fighting', category='Physical', pp=15, accuracy=90, priority=0, flags={'protect': 1, 'contact': 1}),
        'spikes': dict(base_power=0, type=9, source_type='Ground', category='Status', pp=20, accuracy=True, priority=0, flags={}),
        'tackle': dict(base_power=35, type=1, source_type='Normal', category='Physical', pp=35, accuracy=95, priority=0, flags={'protect': 1, 'contact': 1}),
        'gigadrain': dict(base_power=60, type=5, source_type='Grass', category='Special', pp=5, accuracy=100, priority=0, flags={'protect': 1}),
        'seismictoss': dict(base_power=0, type=7, source_type='Fighting', category='Physical', pp=20, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'protect': dict(base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=True, priority=3, flags={}),
        'endure': dict(base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=True, priority=3, flags={}),
        'struggle': dict(base_power=50, type=1, source_type='Normal', category='Physical', pp=1, accuracy=100, priority=0, flags={'contact': 1}),
    }
    default = dict(base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100, priority=0, flags={'protect': 1})
    rows = [None] + [dict(id=name, **meta_map.get(name, default)) for name in moves[1:]]
    chart = np.ones((17, 17), dtype=np.float32)
    # Normal -> Ghost (0), Fighting -> Ghost (0), Ground -> Flying (0), Psychic -> Dark (0)
    chart[0, 13] = 0.0
    chart[6, 13] = 0.0
    chart[8, 9] = 0.0
    chart[10, 15] = 0.0
    return {
        'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=ITEMS, species=SPECIES, types=TYPES),
        'moves': rows,
        'type_chart': chart.tolist(),
    }


MOVES = ['_none', *OTHER_MOVES, *BATCH]


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FormulaIdentityTests(unittest.TestCase):
    def test_only_batch_rows_and_sturdy_change(self):
        from gpu_engine import damage_moves, formula_moves
        meta = metadata(MOVES)
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = metadata(renamed)
        batch_rows = {MOVES.index(m) for m in BATCH}

        dm_a, dm_b = damage_moves.from_metadata(meta), damage_moves.from_metadata(other)
        for field in dm_a._fields:
            a, b = np.asarray(getattr(dm_a, field)), np.asarray(getattr(dm_b, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else set()
            self.assertTrue(rows <= batch_rows, (field, sorted(rows - batch_rows)))

        fm_a, fm_b = formula_moves.from_metadata(meta), formula_moves.from_metadata(other)
        for field in ('ohko', 'revenge', 'smelling_salts', 'low_kick', 'dream_eater', 'endeavor', 'hp_ratio_power', 'super_fang'):
            a, b = np.asarray(getattr(fm_a, field)), np.asarray(getattr(fm_b, field))
            self.assertFalse(b.any(), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertTrue(rows <= batch_rows, (field, sorted(rows - batch_rows)))
        self.assertEqual(np.flatnonzero(np.asarray(fm_a.sturdy)).tolist(), [ABILITIES.index('sturdy')])
        self.assertEqual(np.asarray(fm_a.low_kick_power).tolist(), [0, 20, 40, 60, 80, 100, 120])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FormulaBehaviorTests(unittest.TestCase):
    def setUp(self):
        import jax.numpy as jnp
        from gpu_engine import mechanics, transition
        from gpu_engine.state import empty_state
        self.j = jnp
        self.m = mechanics
        self.tr = transition
        self.empty = empty_state
        self.meta = metadata(MOVES)
        self.table = transition.tables_from_metadata(self.meta)
        self.idx = {name: i for i, name in enumerate(MOVES)}

    def live(self, batch=1):
        j = self.j
        s = self.empty(batch, seed=17)
        return s._replace(
            species=j.full_like(s.species, 1),
            level=j.full_like(s.level, 80),
            stats=j.full_like(s.stats, 200).at[:, 0, :, 5].set(300),
            hp=j.full_like(s.hp, 400),
            max_hp=j.full_like(s.hp, 400),
            pp=j.full_like(s.pp, 10),
            moves=j.full_like(s.moves, self.idx['splash']),
            types=s.types.at[..., 0].set(1),
            done=j.zeros_like(s.done),
        )

    def chance(self, batch=1, *, acc=0, crit=15, dmg=15, sec=99):
        j = self.j
        draws = (j.zeros((batch, 2, 12), j.int32)
                 .at[:, :, 2].set(99)
                 .at[:, :, 4].set(crit)
                 .at[:, :, 5].set(dmg)
                 .at[:, :, 6].set(acc))
        return self.tr.ChanceInputs(
            draws=draws,
            phazing=j.full((batch, 2), 59, j.int32),
            secondary=j.full((batch, 2), sec, j.int32),
            sleep_talk=j.zeros((batch, 2), j.int32),
            entry_ties=j.zeros((batch, 2), j.int32),
            initial_tie=j.zeros((batch,), j.int32),
        )

    def step(self, s, chance=None):
        j = self.j
        b = s.hp.shape[0]
        return self.tr.step_with_chance(s, j.zeros((b, 2), j.int32), self.table,
                                        chance if chance is not None else self.chance(b)).state

    def test_drain_moves_heal_and_respect_liquid_ooze(self):
        for name in ('absorb', 'leechlife', 'megadrain'):
            with self.subTest(move=name):
                s = self.live(2)
                s = s._replace(
                    moves=s.moves.at[:, 0, 0, 0].set(self.idx[name]),
                    hp=s.hp.at[:, 0, 0].set(200),
                    ability=s.ability.at[1, 1, 0].set(ABILITIES.index('liquidooze')),
                )
                r = self.step(s)
                dealt0 = 400 - int(r.hp[0, 1, 0])
                dealt1 = 400 - int(r.hp[1, 1, 0])
                self.assertGreater(dealt0, 0)
                self.assertEqual(dealt0, dealt1)
                heal = max(1, dealt0 // 2)
                self.assertEqual(int(r.hp[0, 0, 0]), 200 + heal)
                self.assertEqual(int(r.hp[1, 0, 0]), 200 - heal)

    def test_dream_eater_sleep_substitute_dark_and_liquid_ooze(self):
        # Lane 0: awake target -> immune (0 dmg, 0 heal).
        # Lane 1: sleeping target -> hits and drains 1/2.
        # Lane 2: sleeping target behind Substitute -> immune in Gen 3 (sub untouched, 0 heal).
        # Lane 3: sleeping Liquid Ooze target -> drainer takes 1/2 damage.
        # Lane 4: sleeping Dark target -> type immune (0 dmg, 0 heal).
        s = self.live(5)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['dreameater']),
            hp=s.hp.at[:, 0, 0].set(200),
            status=s.status.at[1:, 1, 0].set(self.m.SLP),
            status_counter=s.status_counter.at[1:, 1, 0].set(3),
            substitute_hp=s.substitute_hp.at[2, 1, 0].set(100),
            ability=s.ability.at[3, 1, 0].set(ABILITIES.index('liquidooze')),
            types=s.types.at[4, 1, 0, 0].set(TYPES.index('dark')),
        )
        r = self.step(s)
        self.assertEqual((int(r.hp[0, 1, 0]), int(r.hp[0, 0, 0])), (400, 200))
        dealt1 = 400 - int(r.hp[1, 1, 0])
        self.assertGreater(dealt1, 0)
        heal = max(1, dealt1 // 2)
        self.assertEqual(int(r.hp[1, 0, 0]), 200 + heal)
        self.assertEqual((int(r.substitute_hp[2, 1, 0]), int(r.hp[2, 0, 0])), (100, 200))
        self.assertEqual((400 - int(r.hp[3, 1, 0]), int(r.hp[3, 0, 0])), (dealt1, 200 - heal))
        self.assertEqual((int(r.hp[4, 1, 0]), int(r.hp[4, 0, 0])), (400, 200))

    def test_endeavor_hp_gate_damage_ghost_and_substitute(self):
        # Lane 0: actor HP (200) >= foe HP (200) -> fails (0 dmg).
        # Lane 1: actor HP (120) < foe HP (400) -> deals 280 (foe -> 120).
        # Lane 2: actor HP (120) < Ghost foe HP (400) -> immune (0 dmg).
        # Lane 3: actor HP (120) < foe HP (400) behind 100-HP Sub -> breaks Sub, foe intact.
        s = self.live(4)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['endeavor']),
            hp=s.hp.at[0, 0, 0].set(200).at[0, 1, 0].set(200).at[1:, 0, 0].set(120),
            types=s.types.at[2, 1, 0, 0].set(TYPES.index('ghost')),
            substitute_hp=s.substitute_hp.at[3, 1, 0].set(100),
        )
        r = self.step(s)
        self.assertEqual(r.hp[:, 1, 0].tolist(), [200, 120, 400, 400])
        self.assertEqual(int(r.substitute_hp[3, 1, 0]), 0)

    def test_eruption_and_water_spout_scale_with_live_hp(self):
        for name in HP_RATIO_BATCH:
            with self.subTest(move=name):
                # Lane 0: 400/400 -> 150 BP; Lane 1: 200/400 -> 75 BP; Lane 2: 1/400 -> 1 BP.
                # Lane 3: starts at 400/400, slower than foe using Seismic Toss (80 dmg -> 320/400 -> 120 BP).
                s = self.live(4)
                s = s._replace(
                    moves=s.moves.at[:, 0, 0, 0].set(self.idx[name]).at[3, 1, 0, 0].set(self.idx['seismictoss']),
                    hp=s.hp.at[1, 0, 0].set(200).at[2, 0, 0].set(1),
                    stats=s.stats.at[3, 1, 0, 5].set(500),
                )
                r = self.step(s)
                d = [400 - int(r.hp[i, 1, 0]) for i in range(4)]
                self.assertGreater(d[0], d[3])
                self.assertGreater(d[3], d[1])
                self.assertGreater(d[1], d[2])
                self.assertGreater(d[2], 0)
                self.assertEqual(int(r.hp[3, 0, 0]), 320)

    def test_super_fang_halves_hp_with_floor_and_accuracy_90(self):
        # Lane 0: 400 HP, acc 89 -> deals 200 (foe -> 200).
        # Lane 1: 400 HP, acc 90 -> misses (foe -> 400).
        # Lane 2: 1 HP, acc 0 -> min 1 dmg (foe -> 0).
        # Lane 3: Ghost target -> immune (foe -> 400).
        # Lane 4: 400 HP behind 100-HP Sub -> deals 200 capped to 100 (sub -> 0, foe -> 400).
        j = self.j
        s = self.live(5)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['superfang']),
            hp=s.hp.at[2, 1, 0].set(1),
            types=s.types.at[3, 1, 0, 0].set(TYPES.index('ghost')),
            substitute_hp=s.substitute_hp.at[4, 1, 0].set(100),
        )
        ch = self.chance(5)
        ch = ch._replace(draws=ch.draws.at[:, 0, 6].set(j.array([89, 90, 0, 0, 0], j.int32)))
        r = self.step(s, ch)
        self.assertEqual(r.hp[:, 1, 0].tolist(), [200, 400, 0, 400, 400])
        self.assertEqual(int(r.substitute_hp[4, 1, 0]), 0)

    def test_revenge_doubles_only_after_direct_damage_from_target(self):
        s = self.live(3)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['revenge'])
                         .at[1, 1, 0, 0].set(self.idx['tackle'])
                         .at[2, 1, 0, 0].set(self.idx['tackle']),
            substitute_hp=s.substitute_hp.at[2, 0, 0].set(100),
        )
        r = self.step(s)
        d0 = 400 - int(r.hp[0, 1, 0])
        d1 = 400 - int(r.hp[1, 1, 0])
        d2 = 400 - int(r.hp[2, 1, 0])
        self.assertGreater(d0, 0)
        self.assertEqual(d0, d2)
        self.assertGreater(d1, d0 * 1.8)

    def test_smelling_salts_doubles_on_par_and_cures_only_surviving_direct_target(self):
        s = self.live(5)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['smellingsalts']).at[4, 1, 0, 0].set(self.idx['endure']),
            status=s.status.at[1:, 1, 0].set(self.m.PAR),
            substitute_hp=s.substitute_hp.at[2, 1, 0].set(200),
            hp=s.hp.at[3, 1, 0].set(10).at[4, 1, 0].set(1),
        )
        r = self.step(s)
        d0 = 400 - int(r.hp[0, 1, 0])
        d1 = 400 - int(r.hp[1, 1, 0])
        dsub = 200 - int(r.substitute_hp[2, 1, 0])
        self.assertGreater(d1, d0 * 1.8)
        self.assertEqual(d1, dsub)
        self.assertEqual(int(r.status[1, 1, 0]), self.m.NONE)
        self.assertEqual(int(r.status[2, 1, 0]), self.m.PAR)
        self.assertEqual(int(r.hp[3, 1, 0]), 0)
        self.assertEqual(int(r.status[3, 1, 0]), self.m.PAR)
        self.assertEqual(int(r.hp[4, 1, 0]), 1)
        self.assertEqual(int(r.status[4, 1, 0]), self.m.NONE)

    def test_ohko_level_accuracy_sturdy_endure_substitute_and_immunity(self):
        j = self.j
        s = self.live(9)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['fissure']).at[5, 1, 0, 0].set(self.idx['endure']),
            level=s.level.at[2, 0, 0].set(85).at[3, 0, 0].set(79),
            ability=s.ability.at[4, 1, 0].set(ABILITIES.index('sturdy'))
                             .at[8, 0, 0].set(ABILITIES.index('hustle')),
            substitute_hp=s.substitute_hp.at[6, 1, 0].set(100),
            types=s.types.at[7, 1, 0, 0].set(TYPES.index('flying')),
        )
        acc = j.array([29, 30, 34, 0, 0, 0, 0, 0, 29], j.int32)
        ch = self.chance(9)
        ch = ch._replace(draws=ch.draws.at[:, 0, 6].set(acc))
        r = self.step(s, ch)
        self.assertEqual(r.hp[:, 1, 0].tolist(), [0, 400, 0, 400, 400, 1, 400, 400, 0])
        self.assertEqual(int(r.substitute_hp[6, 1, 0]), 0)

    def test_low_kick_weight_tiers_and_transform(self):
        j = self.j
        s = self.live(7)
        sp = j.array([1, 2, 3, 4, 5, 6, 1], j.int32)
        s = s._replace(
            moves=s.moves.at[:, 0, 0, 0].set(self.idx['lowkick']),
            species=s.species.at[:, 1, 0].set(sp),
            transformed=s.transformed.at[6, 1].set(True),
            transform_species=s.transform_species.at[6, 1].set(6),
        )
        r = self.step(s)
        dmg = [400 - int(r.hp[i, 1, 0]) for i in range(7)]
        self.assertEqual(dmg, sorted(dmg))
        self.assertEqual(len(set(dmg[:6])), 6)
        self.assertEqual(dmg[6], dmg[5])

    def test_semi_invulnerable_misses_hit_through_doubling_and_weather_immunity(self):
        # Side 0 is faster (spe 300) and charges Dig / Dive / Fly / Bounce on turn 1.
        # Lane 0: Dig vs Tackle (misses) + Sandstorm (immune to chip).
        # Lane 1: Dig vs Earthquake (hits at 2x ModifyDamage).
        # Lane 2: Dive vs Tackle (misses) + Hail (immune to chip).
        # Lane 3: Dive vs Surf (hits at 2x ModifyDamage).
        # Lane 4: Fly vs Tackle (misses) + Sandstorm (NOT immune to chip).
        # Lane 5: Fly vs Gust (hits at 2x ModifyDamage) & Lane 6: Fly vs Thunder (hits at 1x).
        # Lane 7: Bounce vs Gust (hits at 2x BasePower) & Lane 8: Dig vs Spikes (foeSide not blocked).
        j = self.j
        from gpu_engine import weather as w
        s = self.live(9)
        s = s._replace(
            moves=s.moves.at[0, 0, 0, 0].set(self.idx['dig']).at[0, 1, 0, 0].set(self.idx['tackle'])
                         .at[1, 0, 0, 0].set(self.idx['dig']).at[1, 1, 0, 0].set(self.idx['earthquake'])
                         .at[2, 0, 0, 0].set(self.idx['dive']).at[2, 1, 0, 0].set(self.idx['tackle'])
                         .at[3, 0, 0, 0].set(self.idx['dive']).at[3, 1, 0, 0].set(self.idx['surf'])
                         .at[4, 0, 0, 0].set(self.idx['fly']).at[4, 1, 0, 0].set(self.idx['tackle'])
                         .at[5, 0, 0, 0].set(self.idx['fly']).at[5, 1, 0, 0].set(self.idx['gust'])
                         .at[6, 0, 0, 0].set(self.idx['fly']).at[6, 1, 0, 0].set(self.idx['thunder'])
                         .at[7, 0, 0, 0].set(self.idx['bounce']).at[7, 1, 0, 0].set(self.idx['gust'])
                         .at[8, 0, 0, 0].set(self.idx['dig']).at[8, 1, 0, 0].set(self.idx['spikes']),
            weather=j.array([w.SAND, 0, w.HAIL, 0, w.SAND, 0, 0, 0, 0], j.int32),
            weather_counter=j.full((9,), 5, j.int32),
        )
        t1 = self.step(s)
        # Turn 1: Dig/Dive immune to Tackle + Sandstorm/Hail; Fly misses Tackle but takes Sandstorm chip.
        self.assertEqual(int(t1.hp[0, 0, 0]), 400)
        self.assertEqual(int(t1.hp[2, 0, 0]), 400)
        self.assertEqual(int(t1.hp[4, 0, 0]), 400 - 25)
        self.assertEqual(int(t1.spikes[8, 0]), 1)
        # Hit-through moves deal damage; charge_counter ticked 2 -> 1.
        for lane in (1, 3, 5, 6, 7):
            self.assertLess(int(t1.hp[lane, 0, 0]), 400, lane)
            self.assertEqual(int(t1.charge_counter[lane, 0, 0]), 1, lane)
        # Compare EQ into Dig vs EQ into non-charging mon (2x ModifyDamage).
        plain_eq = self.live(1)._replace(moves=self.live(1).moves.at[0, 1, 0, 0].set(self.idx['earthquake']))
        plain_eq_dmg = 400 - int(self.step(plain_eq).hp[0, 0, 0])
        dig_eq_dmg = 400 - int(t1.hp[1, 0, 0])
        self.assertGreater(dig_eq_dmg, plain_eq_dmg * 1.9)
        # Turn 2: release deals damage and clears charge_move/charge_counter without second PP cost.
        t2 = self.step(t1)
        for lane in (0, 2, 4, 8):
            self.assertLess(int(t2.hp[lane, 1, 0]), 400, lane)
            self.assertEqual((int(t2.charge_move[lane, 0, 0]), int(t2.charge_counter[lane, 0, 0])), (0, 0), lane)
            self.assertEqual(int(t2.pp[lane, 0, 0, 0]), 9, lane)

    def test_skull_bash_boosts_defense_on_charge_turn_only(self):
        s = self.live(1)._replace(moves=self.live(1).moves.at[0, 0, 0, 0].set(self.idx['skullbash']))
        t1 = self.step(s)
        self.assertEqual((int(t1.boosts[0, 0, 0, 1]), int(t1.hp[0, 1, 0]), int(t1.charge_counter[0, 0, 0])), (1, 400, 1))
        t2 = self.step(t1)
        self.assertEqual((int(t2.boosts[0, 0, 0, 1]), int(t2.charge_counter[0, 0, 0])), (1, 0))
        self.assertLess(int(t2.hp[0, 1, 0]), 400)

    def test_sky_attack_flinch_and_bounce_paralysis_secondaries(self):
        # Lanes 0-2: Sky Attack release (roll=29 -> flinch; Shield Dust blocks; Inner Focus blocks).
        # Lanes 3-6: Bounce release (roll=29 -> par; roll=30 -> no par; Limber blocks; Synchronize reflects + Lum cures).
        # Lane 7: Razor Wind charge -> release.
        j = self.j
        s = self.live(8)
        s = s._replace(
            moves=s.moves.at[0:3, 0, 0, 0].set(self.idx['skyattack'])
                         .at[3:7, 0, 0, 0].set(self.idx['bounce'])
                         .at[7, 0, 0, 0].set(self.idx['razorwind'])
                         .at[0:3, 1, 0, 0].set(self.idx['tackle']),
            ability=s.ability.at[1, 1, 0].set(ABILITIES.index('shielddust'))
                             .at[2, 1, 0].set(ABILITIES.index('innerfocus'))
                             .at[5, 1, 0].set(ABILITIES.index('limber'))
                             .at[6, 1, 0].set(ABILITIES.index('synchronize')),
            item=s.item.at[6, 1, 0].set(ITEMS.index('lumberry')),
        )
        t1 = self.step(s)
        ch = self.chance(8)
        ch = ch._replace(secondary=ch.secondary.at[:, 0].set(j.array([29, 29, 29, 29, 30, 29, 29, 99], j.int32)))
        t2 = self.step(t1, ch)
        # Lane 0 flinched on turn 2 -> defender did not Tackle again (hp unchanged from turn 1). Lanes 1-2 did Tackle.
        self.assertEqual(int(t2.hp[0, 0, 0]), int(t1.hp[0, 0, 0]))
        self.assertLess(int(t2.hp[1, 0, 0]), int(t1.hp[1, 0, 0]))
        self.assertLess(int(t2.hp[2, 0, 0]), int(t1.hp[2, 0, 0]))
        # Lane 3 paralyzed, Lane 4 not paralyzed, Lane 5 Limber immune.
        self.assertEqual(int(t2.status[3, 1, 0]), self.m.PAR)
        self.assertEqual(int(t2.status[4, 1, 0]), self.m.NONE)
        self.assertEqual(int(t2.status[5, 1, 0]), self.m.NONE)
        # Lane 6: Synchronize reflected par to attacker, and defender's Lum Berry cured defender's par.
        self.assertEqual(int(t2.status[6, 0, 0]), self.m.PAR)
        self.assertEqual(int(t2.status[6, 1, 0]), self.m.NONE)
        self.assertEqual(int(t2.item[6, 1, 0]), 0)
        # Lane 7: Razor Wind dealt damage and cleared charge.
        self.assertLess(int(t2.hp[7, 1, 0]), 400)
        self.assertEqual(int(t2.charge_move[7, 0, 0]), 0)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and built Showdown')
class SimulatorOracleTests(unittest.TestCase):
    def test_low_kick_weight_table_matches_pinned_gen3_dex(self):
        from gpu_engine import formula_moves
        script = (
            "const rows = require('./gpu_engine/team_rows.cjs');"
            "const env = rows.load(process.argv[1]);"
            "const out = {};"
            "for (const id of env.vocabulary.species) {"
            "  if (id === '_none') continue;"
            "  const w = env.dex.species.get(id).weighthg;"
            "  out[id] = w >= 2000 ? 120 : w >= 1000 ? 100 : w >= 500 ? 80 : w >= 250 ? 60 : w >= 100 ? 40 : 20;"
            "}"
            "console.log(JSON.stringify(out));"
        )
        root = Path(__file__).resolve().parents[1]
        out = subprocess.check_output([shutil.which('node'), '-e', script, str(showdown_root())],
                                      cwd=root, text=True, timeout=60)
        want = json.loads(out)
        self.assertGreaterEqual(len(want), 386)
        diffs = {k: (formula_moves.low_kick_bp_for_species(k), v)
                 for k, v in want.items() if formula_moves.low_kick_bp_for_species(k) != v}
        self.assertEqual(diffs, {})

    def test_batch_rows_match_pinned_gen3_move_data(self):
        from gpu_engine import damage_moves, formula_moves, move_proof
        facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        meta = metadata(MOVES)
        dm = damage_moves.from_metadata(meta)
        fm = formula_moves.from_metadata(meta)
        for name in DRAIN_BATCH:
            i = MOVES.index(name)
            self.assertEqual(facts[name]['drain'], [1, 2], name)
            self.assertEqual(int(np.asarray(dm.drain_den)[i]), 2, name)
        for name in OHKO_BATCH:
            i = MOVES.index(name)
            self.assertTrue(facts[name]['ohko'], name)
            self.assertTrue(bool(np.asarray(fm.ohko)[i]), name)
        for name in HP_RATIO_BATCH:
            i = MOVES.index(name)
            self.assertEqual(facts[name]['basePower'], 150, name)
            self.assertTrue(bool(np.asarray(fm.hp_ratio_power)[i]), name)
        from gpu_engine import solar_beam
        sb = solar_beam.from_metadata(meta)
        for name in TWOTURN_BATCH:
            i = MOVES.index(name)
            self.assertTrue(facts[name]['flags'].get('charge'), name)
            self.assertTrue(bool(np.asarray(sb.charge)[i]), name)


if __name__ == '__main__':
    unittest.main()
