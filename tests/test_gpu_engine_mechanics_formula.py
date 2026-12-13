"""Formula-variant Gen 3 moves (batch 1): Absorb, Leech Life, Mega Drain, Revenge,
Fissure, Smelling Salts, Horn Drill, Sheer Cold, Guillotine, Low Kick, plus Sturdy.

Checks:
- identity: only the batch moves' rows (and Sturdy / appended formula_moves leaves) change;
- simulator data: every row and every Gen 3 species Low Kick weight tier matches Showdown's
  pinned Gen 3 dex (when POKEZERO_SHOWDOWN_ROOT and node are available);
- behavioral unit tests: drain/Liquid Ooze, Revenge doubling (direct hit vs Substitute vs
  unhit), Smelling Salts doubling + paralysis cure (surviving vs KO vs Substitute vs Endure),
  OHKO level gate/accuracy/Sturdy/Endure/Substitute/immunity, Low Kick tiers + Transform.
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
DRAIN_BATCH = ('absorb', 'leechlife', 'megadrain')
OHKO_BATCH = ('fissure', 'horndrill', 'sheercold', 'guillotine')
FORMULA_BATCH = ('revenge', 'smellingsalts', 'lowkick') + OHKO_BATCH
BATCH = DRAIN_BATCH + FORMULA_BATCH
OTHER_MOVES = ('splash', 'tackle', 'gigadrain', 'seismictoss', 'protect', 'endure', 'struggle')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
ABILITIES = ['_none', 'sturdy', 'liquidooze', 'levitate', 'wonderguard', 'hustle', 'compoundeyes', 'sandveil']
SPECIES = ['_none', 'bulbasaur', 'abra', 'absol', 'aerodactyl', 'arcanine', 'aggron']


def metadata(moves):
    meta_map = {
        'absorb': dict(base_power=20, type=5, source_type='Grass', category='Special', pp=20, accuracy=100, priority=0, flags={'protect': 1}),
        'leechlife': dict(base_power=20, type=12, source_type='Bug', category='Physical', pp=15, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'megadrain': dict(base_power=40, type=5, source_type='Grass', category='Special', pp=10, accuracy=100, priority=0, flags={'protect': 1}),
        'revenge': dict(base_power=60, type=7, source_type='Fighting', category='Physical', pp=10, accuracy=100, priority=-4, flags={'protect': 1, 'contact': 1}),
        'smellingsalts': dict(base_power=60, type=1, source_type='Normal', category='Physical', pp=10, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'lowkick': dict(base_power=0, type=7, source_type='Fighting', category='Physical', pp=20, accuracy=100, priority=0, flags={'protect': 1, 'contact': 1}),
        'fissure': dict(base_power=0, type=9, source_type='Ground', category='Physical', pp=5, accuracy=30, priority=0, flags={'protect': 1}),
        'horndrill': dict(base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=30, priority=0, flags={'protect': 1, 'contact': 1}),
        'sheercold': dict(base_power=0, type=6, source_type='Ice', category='Special', pp=5, accuracy=30, priority=0, flags={'protect': 1}),
        'guillotine': dict(base_power=0, type=1, source_type='Normal', category='Physical', pp=5, accuracy=30, priority=0, flags={'protect': 1, 'contact': 1}),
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
    # Normal -> Ghost (0), Fighting -> Ghost (0), Ground -> Flying (0)
    chart[0, 13] = 0.0
    chart[6, 13] = 0.0
    chart[8, 9] = 0.0
    return {
        'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none'], species=SPECIES, types=TYPES),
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
        for field in ('ohko', 'revenge', 'smelling_salts', 'low_kick'):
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

    def chance(self, batch=1, *, acc=0, crit=15, dmg=15):
        j = self.j
        draws = (j.zeros((batch, 2, 12), j.int32)
                 .at[:, :, 2].set(99)
                 .at[:, :, 4].set(crit)
                 .at[:, :, 5].set(dmg)
                 .at[:, :, 6].set(acc))
        return self.tr.ChanceInputs(
            draws=draws,
            phazing=j.full((batch, 2), 59, j.int32),
            secondary=j.full((batch, 2), 99, j.int32),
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
        for name in DRAIN_BATCH:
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

    def test_revenge_doubles_only_after_direct_damage_from_target(self):
        # Lane 0: foe uses Splash (no damage) -> 60 BP.
        # Lane 1: foe uses Tackle (direct hit) -> 120 BP.
        # Lane 2: foe uses Tackle into actor's Substitute -> 60 BP.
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
        # Lane 0: unparalyzed target -> 60 BP.
        # Lane 1: paralyzed surviving target -> 120 BP, cures par.
        # Lane 2: paralyzed target behind Substitute -> 120 BP to Sub, keeps par.
        # Lane 3: paralyzed target KO'd -> keeps par on fainted mon.
        # Lane 4: paralyzed target at 1 HP using Endure -> survives at 1 HP and cures par.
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
        # Lane 0: level 80 vs 80, acc roll 29 -> KO (30 + 0 = 30).
        # Lane 1: level 80 vs 80, acc roll 30 -> miss.
        # Lane 2: level 85 vs 80, acc roll 34 -> KO (30 + 5 = 35).
        # Lane 3: level 79 vs 80, acc roll 0 -> level-immune (0 dmg).
        # Lane 4: Sturdy defender -> blocked.
        # Lane 5: Enduring defender -> 1 HP.
        # Lane 6: Substitute defender -> Sub broken, foe HP intact.
        # Lane 7: Flying defender vs Fissure -> immune.
        # Lane 8: Hustle attacker, level 80 vs 80, acc roll 29 -> still hits (bypasses ModifyAccuracy).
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
        # Species 1..6 map to BP 20, 40, 60, 80, 100, 120.
        # Lane 6: Bulbasaur (20) transformed into Aggron (120) -> deals same damage as Aggron.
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


if __name__ == '__main__':
    unittest.main()
