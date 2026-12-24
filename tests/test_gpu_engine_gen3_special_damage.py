"""Gen 3 batch M11d-mod: Low Kick, Fury Cutter, Beat Up, High Jump Kick and Jump Kick in the module
gpu_engine/special_damage.py (not wired yet).

Design: docs/gen3/g11_low_kick_weight.md (weight data), docs/gen3/g07_volatile_bits.md 1.2 (fury_cutter_mult,
fury_cutter_turns), docs/gen3/g01_multi_hit.md (Beat Up hits). The wire batch (W17) adds the leaves and call sites.

Four kinds of check:
- rows: the module's constants and each member's table cell against the simulator's numbers, written here as
  literals with their source lines; species columns from literal Gen 3 species rows;
- identity: with the members named, the table equals the one where those slots hold unknown moves, except the
  members' own cells;
- simulator data (needs node and a built Showdown): each member's Gen 3 data and handler names against
  gpu_engine/move_proof.load_facts;
- behaviour: Low Kick thresholds (exact boundaries) and the transformed weight, the Fury Cutter volatile through hits,
  misses and residuals, Beat Up's hitter order and per-hit damage, the crash gate and amount, eagerly and under jit.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH = ('lowkick', 'furycutter', 'beatup', 'highjumpkick', 'jumpkick')
OTHER_MOVES = ('tackle', 'crosschop', 'bonemerang', 'struggle', 'batonpass', 'triplekick')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH]
SPECIES = ['_none', 'machamp', 'pikachu', 'shedinja', 'skarmory', 'snorlax']

# Gen 3 species rows: (weighthg, base atk, base def). weighthg = weightkg * 10 (sim/dex-species.ts:322); no gen3-gen8
# mod pokedex overrides weightkg (grep count 0 in data/mods/gen[3-8]/pokedex.ts). Base stats resolve through the mods.
SPECIES_DATA = {
    'machamp': (1300, 130, 80),   # data/pokedex.ts:1664 (atk 130, def 80), :1667 (weightkg 130)
    'pikachu': (60, 55, 30),      # data/pokedex.ts:539 (weightkg 6); Gen 3 stats data/mods/gen5/pokedex.ts:52 (def 30)
    'shedinja': (12, 90, 45),     # data/pokedex.ts:5645 (atk 90, def 45), :5649 (weightkg 1.2)
    'skarmory': (505, 80, 140),   # data/pokedex.ts:4641 (atk 80, def 140), :4644 (weightkg 50.5)
    'snorlax': (4600, 110, 65),   # data/pokedex.ts:3210 (atk 110, def 65), :3213 (weightkg 460)
}

# The simulator's Gen 3 view of each member (Dex.forGen(3); the Gen 3 scripts' init re-derives damaging categories
# from type, data/mods/gen3/scripts.ts:4-15).
SIMULATOR = {
    # data/moves.ts:10449-10488 (accuracy 100 :10451, basePower 0 :10452, basePowerCallback :10453-10471, pp 20
    # :10474, contact :10476, target normal :10484, Fighting :10485); data/mods/gen7/moves.ts:534-537 drops onTryHit.
    'lowkick': dict(type='Fighting', category='Physical', basePower=0, accuracy=100, pp=20, priority=0,
                    target='normal', contact=True, move_fns={'basePowerCallback'}, condition_fns=set()),
    # data/moves.ts:6311-6343 (accuracy 95 :6313, pp 20 :6325, contact :6327, condition :6328-6339, Bug :6341);
    # data/mods/gen4/moves.ts:540-551 (basePower 10, onRestart); data/mods/gen3/moves.ts:325-330 (onHit).
    'furycutter': dict(type='Bug', category='Physical', basePower=10, accuracy=95, pp=20, priority=0,
                       target='normal', contact=True, move_fns={'basePowerCallback', 'onHit'},
                       condition_fns={'onStart', 'onRestart'}),
    # data/moves.ts:1150-1172 (accuracy 100 :1152, pp 10 :1162, flags without contact :1164, Dark :1170);
    # data/mods/gen4/moves.ts:72-78 (basePower 10, basePowerCallback); data/mods/gen3/moves.ts:31-56 (onModifyMove,
    # condition onModifySpA / onFoeModifySpD). Static category is Special because Dark is a Gen 3 special type.
    'beatup': dict(type='Dark', category='Special', basePower=10, accuracy=100, pp=10, priority=0,
                   target='normal', contact=False, move_fns={'basePowerCallback', 'onModifyMove'},
                   condition_fns={'onModifySpA', 'onFoeModifySpD'}),
    # data/moves.ts:8904-8920 (accuracy 90 :8906, contact :8912, Fighting :8918); data/mods/gen4/moves.ts:672-682
    # (pp 20); data/mods/gen3/moves.ts:357-367 (basePower 85, onMoveFail).
    'highjumpkick': dict(type='Fighting', category='Physical', basePower=85, accuracy=90, pp=20, priority=0,
                         target='normal', contact=True, move_fns={'onMoveFail'}, condition_fns=set()),
    # data/moves.ts:9845-9862 (accuracy 95 :9847, contact :9854, Fighting :9860); data/mods/gen4/moves.ts:707-717
    # (pp 25); data/mods/gen3/moves.ts:372-382 (basePower 70, onMoveFail).
    'jumpkick': dict(type='Fighting', category='Physical', basePower=70, accuracy=95, pp=25, priority=0,
                     target='normal', contact=True, move_fns={'onMoveFail'}, condition_fns=set()),
}
# data/moves.ts:10456-10468: Low Kick base power by target weighthg.
SIM_LOW_KICK = ((2000, 120), (1000, 100), (500, 80), (250, 60), (100, 40))
SIM_LOW_KICK_FLOOR = 20
# data/mods/gen4/moves.ts:542 basePower 10; :546 doubles while < 16; :549 duration 2; data/moves.ts:6319 cap 160.
SIM_FURY_CUTTER = dict(base=10, max_multiplier=16, duration=2, cap=160)
# data/mods/gen4/moves.ts:77 Beat Up returns 10 per hit.
SIM_BEAT_UP_POWER = 10


def metadata(moves, species=SPECIES):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Physical', pp=10,
                          accuracy=100, priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=list(species),
                               types=TYPES), 'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def low_kick_reference(weight):
    """data/moves.ts:10456-10468 in plain integers."""
    for minimum, bp in SIM_LOW_KICK:
        if weight >= minimum:
            return bp
    return SIM_LOW_KICK_FLOOR


def beat_up_reference(level, attack, defense, crit, roll):
    """One Gen 3 Beat Up hit in plain integers: sim/battle-actions.ts:1776 base damage, then
    data/mods/gen3/scripts.ts:51-136 for a Special '???' move with identity events: +2, crit x2 (modify 2 is exact
    on integers), no STAB, neutral, then randomizer floor(d * roll / 100) and the minimum 1."""
    base = ((2 * level // 5 + 2) * SIM_BEAT_UP_POWER * attack) // defense // 50
    base += 2
    if crit:
        base *= 2
    return max(1, base * roll // 100)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import special_damage
        self.s = special_damage
        self.t = special_damage.from_metadata(metadata(MOVES), SPECIES_DATA)

    def test_constants_match_the_simulator(self):
        self.assertEqual(tuple(self.s.LOW_KICK_STEPS), SIM_LOW_KICK)
        self.assertEqual(self.s.LOW_KICK_FLOOR_POWER, SIM_LOW_KICK_FLOOR)
        self.assertEqual(self.s.FURY_CUTTER_BASE_POWER, SIM_FURY_CUTTER['base'])
        self.assertEqual(self.s.FURY_CUTTER_MAX_MULTIPLIER, SIM_FURY_CUTTER['max_multiplier'])
        self.assertEqual(self.s.FURY_CUTTER_DURATION, SIM_FURY_CUTTER['duration'])
        self.assertEqual(self.s.FURY_CUTTER_POWER_CAP, SIM_FURY_CUTTER['cap'])
        self.assertEqual(self.s.BEAT_UP_POWER, SIM_BEAT_UP_POWER)
        self.assertEqual(set(self.s.CRASH_MOVES), {'highjumpkick', 'jumpkick'})

    def test_each_member_has_exactly_its_own_cell(self):
        for field, names in (('low_kick', ['lowkick']), ('fury_cutter', ['furycutter']), ('beat_up', ['beatup']),
                             ('crash', ['highjumpkick', 'jumpkick'])):
            with self.subTest(field=field):
                got = np.asarray(getattr(self.t, field))
                self.assertEqual(got.shape, (len(MOVES),))
                self.assertEqual(np.flatnonzero(got).tolist(), sorted(MOVES.index(n) for n in names))

    def test_species_columns(self):
        for name, (weight, atk, dfn) in SPECIES_DATA.items():
            i = SPECIES.index(name)
            with self.subTest(species=name):
                self.assertEqual(int(self.t.weight_hg[i]), weight)
                self.assertEqual(int(self.t.base_atk[i]), atk)
                self.assertEqual(int(self.t.base_def[i]), dfn)
        self.assertEqual((int(self.t.weight_hg[0]), int(self.t.base_atk[0]), int(self.t.base_def[0])), (0, 0, 0))

    def test_missing_species_is_refused(self):
        partial = {k: v for k, v in SPECIES_DATA.items() if k != 'skarmory'}
        with self.assertRaises(ValueError) as caught:
            self.s.from_metadata(metadata(MOVES), partial)
        self.assertIn('skarmory', str(caught.exception))

    def test_a_vocabulary_with_missingno_is_ready_without_a_row_for_it(self):
        """The pool vocabulary lists missingno and the generated file does not: its row is 0, the others are unchanged.
        Any other species without a row still leaves the table not ready."""
        species = SPECIES + ['missingno']
        for build in (lambda meta: self.s.from_metadata(meta, SPECIES_DATA),
                      lambda meta: self.s.wire_from_metadata(dict(meta, special_damage_species=SPECIES_DATA))):
            table = build(metadata(MOVES, species))
            self.assertTrue(bool(table.species_ready))
            for field in ('weight_hg', 'base_atk', 'base_def'):
                got = np.asarray(getattr(table, field)).tolist()
                self.assertEqual(got, np.asarray(getattr(self.t, field)).tolist() + [0], field)
        other = dict(metadata(MOVES, species + ['mew']), special_damage_species=SPECIES_DATA)
        self.assertFalse(bool(self.s.wire_from_metadata(other).species_ready))

    def test_a_species_file_with_a_missingno_row_is_refused(self):
        doc = dict(schema=self.s.SPECIES_SCHEMA, generator='test', simulator_commit=self.s.SIMULATOR_COMMIT,
                   columns=['weighthg', 'base_atk', 'base_def'], species={'pikachu': [60, 55, 30]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'species.json'
            path.write_text(json.dumps(doc), encoding='utf-8')
            self.assertEqual(self.s.load_species_data(path), doc['species'])
            doc['species']['missingno'] = [15908, 136, 0]
            path.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaises(ValueError):
                self.s.load_species_data(path)

    def test_bad_species_values_are_refused(self):
        for bad in ((0, 1, 1), (10, 1), (10.0, 1, 1), (10, -5, 1), (True, 1, 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.s.from_metadata(metadata(MOVES), dict(SPECIES_DATA, pikachu=bad))

    def test_identity_only_the_batch_cells_change(self):
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = self.s.from_metadata(metadata(renamed), SPECIES_DATA)
        batch_rows = {MOVES.index(m) for m in BATCH}
        for field in ('low_kick', 'fury_cutter', 'beat_up', 'crash'):
            a, b = np.asarray(getattr(self.t, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            self.assertTrue({int(i) for i in np.flatnonzero(a != b)} <= batch_rows, field)
            self.assertFalse(b.any(), field)
        for field in ('weight_hg', 'base_atk', 'base_def'):
            self.assertTrue(np.array_equal(np.asarray(getattr(self.t, field)), np.asarray(getattr(other, field))))


@unittest.skipUnless(shutil.which('node'), 'requires node')
class GeneratorTests(unittest.TestCase):
    """The offline generator's species filter over an authored dex (no Showdown checkout needed)."""
    SCRIPT = r"""
const g = require(process.argv[1]);
const mon = (id, num, weighthg, atk, def) => ({id, num, weighthg, baseStats: {atk, def}, exists: true, gen: 1});
const rows = (...all) => g.speciesRows({species: {all: () => all}});
const error = (...all) => { try { rows(...all); return null; } catch (e) { return e.message; } };
const pikachu = mon('pikachu', 25, 60, 55, 30);
process.stdout.write(JSON.stringify({
  names: g.NON_DEX_SPECIES,
  rows: rows(pikachu, mon('missingno', 0, 15908, 136, 0)),
  unknown: error(pikachu, mon('glitch', 0, 10, 10, 10)),
  zero: error(mon('pikachu', 25, 60, 55, 0)),
}));
"""

    def test_missingno_is_skipped_and_nothing_else_is(self):
        done = subprocess.run([shutil.which('node'), '-e', self.SCRIPT,
                               str(ROOT / 'gpu_engine/generate_gen3_special_damage.cjs')],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        got = json.loads(done.stdout)
        self.assertEqual(got['rows'], {'pikachu': [60, 55, 30]})
        self.assertIn('NON_DEX_SPECIES', got['unknown'] or '')
        self.assertIn('three positive integers', got['zero'] or '')
        if HAS_JAX:
            from gpu_engine import special_damage
            self.assertEqual(tuple(got['names']), special_damage.NON_DEX_SPECIES)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """Each member's Gen 3 data against the pinned simulator (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_member_data(self):
        for move in BATCH:
            with self.subTest(move=move):
                fact, want = self.facts[move], SIMULATOR[move]
                for key in ('type', 'category', 'basePower', 'accuracy', 'pp', 'priority', 'target'):
                    self.assertEqual(fact[key], want[key], key)
                self.assertEqual(bool(fact['flags'].get('contact')), want['contact'])
                self.assertTrue(fact['flags'].get('protect'))
                self.assertEqual(fact['secondaries'], [])
                self.assertIsNone(fact['multihit'])   # Beat Up sets multihit in onModifyMove, not in data
                self.assertIsNone(fact['recoil'])
                self.assertIsNone(fact['drain'])
                self.assertFalse(fact['ohko'])
                self.assertEqual(fact['critRatio'], 1)
                # The behaviour lives in these handlers (move_proof FACTS_SCRIPT fns), read in the module docstring.
                self.assertTrue(want['move_fns'] <= set(fact['fns']['move']), fact['fns'])
                self.assertTrue(want['condition_fns'] <= set(fact['fns']['condition']), fact['fns'])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    def setUp(self):
        import jax
        import jax.numpy as j
        from gpu_engine import special_damage
        self.jax, self.j, self.s = jax, j, special_damage
        self.t = special_damage.from_metadata(metadata(MOVES), SPECIES_DATA)
        self.LOWKICK, self.FURY, self.BEATUP, self.HJK, self.JK = (MOVES.index(m) for m in BATCH)
        self.TACKLE, self.CROSSCHOP = MOVES.index('tackle'), MOVES.index('crosschop')

    def ints(self, x):
        return np.asarray(x).astype(int).tolist()

    # ---------------------------------------------------------- Low Kick

    def test_low_kick_thresholds_including_exact_boundaries(self):
        weights = [1, 99, 100, 249, 250, 499, 500, 999, 1000, 1999, 2000, 9999]
        got = self.ints(self.s.low_kick_power(self.j.array(weights)))
        self.assertEqual(got, [low_kick_reference(w) for w in weights])
        self.assertEqual(got, [20, 20, 40, 40, 60, 60, 80, 80, 100, 100, 120, 120])

    def test_low_kick_power_of_real_species(self):
        j = self.j
        species = j.array([SPECIES.index(n) for n in ('pikachu', 'shedinja', 'skarmory', 'machamp', 'snorlax')])
        w = self.s.target_weight_hg(self.t, species, j.zeros(5, bool), j.zeros(5, j.int32))
        self.assertEqual(self.ints(w), [60, 12, 505, 1300, 4600])
        self.assertEqual(self.ints(self.s.low_kick_power(w)), [20, 20, 80, 100, 120])

    def test_transformed_target_uses_the_donor_weight(self):
        j = self.j
        snorlax, pikachu = SPECIES.index('snorlax'), SPECIES.index('pikachu')
        w = self.s.target_weight_hg(self.t, j.array([snorlax, snorlax]), j.array([True, False]),
                                    j.array([pikachu, 0]))
        # sim/pokemon.ts:1313: a Snorlax transformed into Pikachu weighs 60 (Low Kick 20), not 4600 (120).
        self.assertEqual(self.ints(w), [60, 4600])
        self.assertEqual(self.ints(self.s.low_kick_power(w)), [20, 120])

    # ---------------------------------------------------------- Fury Cutter

    def test_fury_cutter_power(self):
        got = self.ints(self.s.fury_cutter_power(self.j.array([0, 1, 2, 4, 8, 16])))
        self.assertEqual(got, [10, 10, 20, 40, 80, 160])

    def test_fury_cutter_consecutive_hits_then_a_miss(self):
        """One user hitting every turn: 10, 20, 40, 80, 160, 160; a miss lets the volatile expire at that
        turn's residual, so the next hit is 10 again."""
        j, s, t = self.j, self.s, self.t
        move = j.array([self.FURY])
        mult, turns = j.array([0]), j.array([0])
        powers = []
        for landed in (True, True, True, True, True, True, False, True):
            power = s.fury_cutter_power(mult)
            if landed:
                powers.append(int(power[0]))
            r = s.fury_cutter_use(t, move, mult, turns, damage_calculated=j.array([landed]), on_hit=j.array([landed]))
            mult, turns = r.multiplier, r.turns
            if landed:
                self.assertEqual(self.ints(turns), [2])
            r = s.fury_cutter_residual(mult, turns, eligible=j.array([True]))
            mult, turns = r.multiplier, r.turns
        self.assertEqual(powers, [10, 20, 40, 80, 160, 160, 10])
        # After the last hit (fresh start then restart) and its residual: multiplier 2, one turn left.
        self.assertEqual((self.ints(mult), self.ints(turns)), ([2], [1]))

    def test_fury_cutter_use_cases(self):
        j = self.j
        cases = [  # (move, mult, turns, damage_calculated, on_hit) -> (mult, turns)
            ((self.FURY, 0, 0, True, True), (2, 2)),     # callback starts at 1, onHit restarts to 2
            ((self.FURY, 0, 0, True, False), (1, 2)),    # e.g. no onHit (a Substitute hit): started only
            ((self.FURY, 0, 0, False, False), (0, 0)),   # miss: nothing
            ((self.FURY, 4, 1, True, True), (8, 2)),
            ((self.FURY, 16, 1, True, True), (16, 2)),   # capped at 16, duration still reset
            ((self.FURY, 4, 1, False, False), (4, 1)),   # miss keeps the old volatile until it ages out
            ((self.FURY, 2, 1, True, False), (2, 1)),    # callback on a present volatile adds nothing
            ((self.TACKLE, 4, 1, True, True), (4, 1)),   # not Fury Cutter
        ]
        a = list(zip(*[c[0] for c in cases]))
        r = self.s.fury_cutter_use(self.t, j.array(a[0]), j.array(a[1]), j.array(a[2]),
                                   damage_calculated=j.array(a[3]), on_hit=j.array(a[4]))
        self.assertEqual(self.ints(r.multiplier), [c[1][0] for c in cases])
        self.assertEqual(self.ints(r.turns), [c[1][1] for c in cases])

    def test_fury_cutter_residual_and_clear(self):
        j = self.j
        r = self.s.fury_cutter_residual(j.array([2, 4, 8, 0, 4]), j.array([2, 1, 1, 0, 1]),
                                        eligible=j.array([True, True, False, True, True]))
        self.assertEqual(self.ints(r.multiplier), [2, 0, 8, 0, 0])
        self.assertEqual(self.ints(r.turns), [1, 0, 1, 0, 0])
        c = self.s.fury_cutter_clear(j.array([4, 4]), j.array([1, 1]), eligible=j.array([True, False]))
        self.assertEqual((self.ints(c.multiplier), self.ints(c.turns)), ([0, 4], [0, 1]))

    # ---------------------------------------------------------- Beat Up

    def test_beat_up_hitters_follow_current_party_order(self):
        j = self.j
        # side.pokemon order after switches: physical 2, 0, 1, 3, 4, 5. Physical 2 is paralysed, 1 and 4 fainted.
        order = j.array([[2, 0, 1, 3, 4, 5], [0, 1, 2, 3, -1, -1], [0, 1, 2, 3, 4, 5]])
        hp = j.array([[100, 0, 50, 10, 0, 20], [5, 5, 5, 5, 0, 0], [0, 0, 0, 0, 0, 0]])
        status = j.array([[0, 0, 1, 0, 0, 0], [3, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        r = self.s.beat_up_hitters(order, hp, status)
        self.assertEqual(self.ints(r.slots), [[0, 3, 5, -1, -1, -1], [1, 2, 3, -1, -1, -1], [-1] * 6])
        self.assertEqual(self.ints(r.count), [3, 3, 0])

    def test_beat_up_stats_use_original_species(self):
        j = self.j
        party = j.array([[SPECIES.index(n) for n in ('snorlax', 'pikachu', 'machamp', 'shedinja', 'skarmory',
                                                      'snorlax')]])
        hitters = self.s.BeatUpHitters(j.array([[2, 0, 1, -1, -1, -1]]), j.array([3]))
        attack, defense = self.s.beat_up_stats(self.t, party, hitters, j.array([SPECIES.index('skarmory')]))
        self.assertEqual(self.ints(attack), [[130, 110, 55, 0, 0, 0]])
        self.assertEqual(self.ints(defense), [140])

    def test_beat_up_hit_damage(self):
        j = self.j
        cases = [(100, 110, 140, False, 100), (100, 110, 140, True, 100), (100, 110, 140, False, 85),
                 (100, 55, 65, False, 100), (50, 130, 30, True, 93), (1, 55, 140, False, 85)]
        a = list(zip(*cases))
        got = self.ints(self.s.beat_up_hit_damage(level=j.array(a[0]), attack=j.array(a[1]), defense=j.array(a[2]),
                                                  critical=j.array(a[3]), roll=j.array(a[4])))
        self.assertEqual(got, [beat_up_reference(*c) for c in cases])
        # Hand values: L100 Snorlax-Atk 110 into Skarmory-Def 140: floor(floor(42*10*110/140)/50) = 6, +2 = 8;
        # crit 16; roll 85 floor(6.8) = 6. Pikachu-Atk 55 into Snorlax-Def 65: floor(355/50) = 7, +2 = 9.
        self.assertEqual(got[:4], [8, 16, 6, 9])

    def test_beat_up_loop_stops_at_a_faint(self):
        j = self.j
        r = self.s.beat_up_apply_unsubstituted(j.array([20, 10, 50, 7]),
            j.array([[8, 8, 8, 0, 0, 0], [8, 8, 8, 0, 0, 0], [8, 8, 8, 0, 0, 0], [3, 3, 3, 3, 3, 3]]),
            j.array([3, 3, 0, 6]))
        self.assertEqual(self.ints(r.hp), [0, 0, 50, 0])
        self.assertEqual(self.ints(r.hits), [3, 2, 0, 3])
        self.assertEqual(self.ints(r.total), [20, 10, 0, 7])
        self.assertEqual(self.ints(r.last), [4, 2, 0, 1])

    # ---------------------------------------------------------- High Jump Kick / Jump Kick

    def test_crash_gate(self):
        j = self.j
        cases = [  # (move, reached, landed, Ghost type immunity, Foresight) -> crash
            ((self.HJK, True, False, False, False), True),    # miss or Protect
            ((self.JK, True, False, False, False), True),
            ((self.HJK, True, True, False, False), False),    # landed (a Substitute hit included)
            ((self.HJK, True, False, True, False), False),    # Ghost target: runImmunity('Fighting') fails, no crash
            ((self.HJK, True, False, True, True), True),      # Ghost under Foresight: immunity negated, crash
            ((self.JK, True, False, True, True), True),
            ((self.HJK, True, False, False, False), True),    # blocked by Wonder Guard only (onTryHit): crash
            ((self.HJK, False, False, False, False), False),  # never reached tryMoveHit (BeforeMove, no target)
            ((self.CROSSCHOP, True, False, False, False), False),
        ]
        a = list(zip(*[c[0] for c in cases]))
        # NegateImmunity (sim/pokemon.ts:2272-2275) with Foresight's onNegateImmunity (data/moves.ts:6117-6119).
        resolved = self.s.resolved_fighting_immunity(j.array(a[3]), j.array(a[4]))
        self.assertEqual(np.asarray(resolved).tolist(), [False, False, False, True, False, False, False, False, False])
        got = np.asarray(self.s.crash_applies(self.t, j.array(a[0]), reached_try_move_hit=j.array(a[1]),
                                              landed=j.array(a[2]), resolved_fighting_immune=resolved)).tolist()
        self.assertEqual(got, [c[1] for c in cases])
        self.assertEqual(got, [True, True, False, False, True, True, True, False, False])

    def test_crash_damage_is_half_capped_by_target_half_max_hp(self):
        j = self.j
        full = j.array([100, 101, 1, 0, 400, 400, 7])
        target_max = j.array([300, 300, 300, 300, 301, 1000, 1])
        # floor(d/2) clamped to [1, floor(target.maxhp/2)]; Shedinja's max HP 1 gives a 0 cap.
        self.assertEqual(self.ints(self.s.crash_damage(full, target_max)), [50, 50, 1, 1, 150, 200, 0])

    def test_crash_event_returns_the_amount_and_mask(self):
        """battle.damage on the user (sim/battle.ts:2135-2171): skipped at 0 HP; a living user's Damage event runs even
        for amount 0 (lane 3: :2135 lets 0 through, :2155 runs the event); the Damage event (Focus Band,
        data/items.ts:2271-2276) is the caller's, so crash_event subtracts nothing."""
        j = self.j
        user_hp = j.array([120, 30, 0, 120, 120, 50, 51])
        ev = self.s.crash_event(user_hp, j.array([50, 50, 50, 0, 50, 50, 50]),
                                applies=j.array([True, True, True, True, False, True, True]))
        self.assertEqual(set(ev._fields), {'amount', 'applies', 'lethal'})          # no HP output
        self.assertEqual(self.ints(ev.amount), [50, 50, 0, 0, 0, 50, 50])
        self.assertEqual(np.asarray(ev.applies).tolist(), [True, True, False, True, False, True, True])
        # lethal: amount >= user HP (Focus Band's `damage >= target.hp`, data/items.ts:2273): the SAVE mask, not the
        # draw mask (lane 3 draws but cannot be saved: 0 >= 120 is false).
        self.assertEqual(np.asarray(ev.lethal).tolist(), [False, True, False, False, False, True, False])
        self.assertEqual(self.ints(user_hp), [120, 30, 0, 120, 120, 50, 51])
        # The no-item convenience (not for the full engine): pokemon.damage floored at 0.
        self.assertEqual(self.ints(self.s.apply_crash_no_item(user_hp, ev)), [70, 0, 0, 120, 120, 0, 1])

    def test_focus_band_eligible_crash_returns_amount_without_subtracting(self):
        """A missed High Jump Kick into a Ghost under Foresight: it crashes (immunity negated). getDamage 400 against
        a target with max HP 301 gives clampIntRange(200, 1, 150) = 150 (data/mods/gen3/moves.ts:364), lethal to a
        100 HP user, so Focus Band's Damage handler is eligible; the module returns 150 and leaves HP to the caller."""
        j = self.j
        resolved = self.s.resolved_fighting_immunity(j.array([True]), j.array([True]))
        crash = self.s.crash_applies(self.t, j.array([self.HJK]), reached_try_move_hit=j.array([True]),
                                     landed=j.array([False]), resolved_fighting_immune=resolved)
        self.assertEqual(np.asarray(crash).tolist(), [True])
        amount = self.s.crash_damage(j.array([400]), j.array([301]))
        self.assertEqual(self.ints(amount), [150])
        ev = self.s.crash_event(j.array([100]), amount, applies=crash)
        self.assertEqual((self.ints(ev.amount), np.asarray(ev.applies).tolist(), np.asarray(ev.lethal).tolist()),
                         ([150], [True], [True]))
        # What the caller's gate does when Focus Band activates: return target.hp - 1 (data/items.ts:2275) = 99,
        # leaving the user at 1 HP (the caller's work, not this module's); without the band the user faints (the
        # no-item convenience gives 0).
        self.assertEqual(self.ints(self.s.apply_crash_no_item(j.array([100]), ev)), [0])

    def test_zero_amount_crash_still_runs_the_damage_event(self):
        """A missed High Jump Kick into a Foresight-negated Shedinja (Bug/Ghost, max HP 1): runImmunity('Fighting') is
        true under Foresight (data/moves.ts:6117-6119), so it crashes; the cap floor(target.maxhp / 2) = floor(1/2) = 0
        and clampIntRange(floor(d/2), 1, 0) = 0 (data/mods/gen3/moves.ts:364; the same 0 cap as the Shedinja lane of
        test_crash_damage_is_half_capped_by_target_half_max_hp). battle.damage(0) still reaches spreadDamage's Damage event (sim/battle.ts:
        2135-2155) and pokemon.damage / `-damage` (:2171-2188), and Focus Band's onDamage calls randomChance(1, 10)
        BEFORE `damage >= target.hp` (data/items.ts:2273): applies (the draw mask) is True, lethal (the save mask)
        is False, the amount is 0."""
        j = self.j
        resolved = self.s.resolved_fighting_immunity(j.array([True]), j.array([True]))
        crash = self.s.crash_applies(self.t, j.array([self.HJK]), reached_try_move_hit=j.array([True]),
                                     landed=j.array([False]), resolved_fighting_immune=resolved)
        self.assertEqual(np.asarray(crash).tolist(), [True])
        amount = self.s.crash_damage(j.array([60]), j.array([1]))
        self.assertEqual(self.ints(amount), [0])
        ev = self.s.crash_event(j.array([100]), amount, applies=crash)
        self.assertEqual(self.ints(ev.amount), [0])
        self.assertEqual(np.asarray(ev.applies).tolist(), [True])
        self.assertEqual(np.asarray(ev.lethal).tolist(), [False])
        self.assertEqual(self.ints(self.s.apply_crash_no_item(j.array([100]), ev)), [100])

    # ---------------------------------------------------------- power resolution and jit

    def test_resolve_power(self):
        j = self.j
        moves = j.array([self.LOWKICK, self.FURY, self.BEATUP, self.HJK, self.TACKLE])
        power = j.array([0, 10, 10, 85, 35])
        got = self.s.resolve_power(self.t, moves, power, target_weight=j.array([505, 505, 505, 505, 505]),
                                   fury_cutter_multiplier=j.array([4, 4, 4, 4, 4]))
        self.assertEqual(self.ints(got), [80, 40, 10, 85, 35])

    def test_jit_matches_eager(self):
        j = self.j
        t, s = self.t, self.s
        moves = j.array([self.LOWKICK, self.FURY, self.HJK, self.JK])
        mult, turns = j.array([0, 2, 0, 0]), j.array([0, 1, 0, 0])
        weight = j.array([2000, 99, 1000, 250])
        full, target_max, user_hp = j.array([90, 90, 90, 90]), j.array([200, 200, 200, 200]), j.array([60, 60, 60, 60])
        flags = j.array([True, True, False, False])

        def run(moves, mult, turns, weight, full, target_max, user_hp, flags):
            fc = s.fury_cutter_use(t, moves, mult, turns, damage_calculated=flags, on_hit=flags)
            crash = s.crash_applies(t, moves, reached_try_move_hit=j.ones_like(flags), landed=flags,
                                    resolved_fighting_immune=j.zeros_like(flags))
            ev = s.crash_event(user_hp, s.crash_damage(full, target_max), applies=crash)
            return (s.resolve_power(t, moves, j.zeros_like(mult), target_weight=weight, fury_cutter_multiplier=mult),
                    fc.multiplier, fc.turns, crash, s.apply_crash_no_item(user_hp, ev), ev.amount, ev.lethal)

        eager = run(moves, mult, turns, weight, full, target_max, user_hp, flags)
        compiled = self.jax.jit(run)(moves, mult, turns, weight, full, target_max, user_hp, flags)
        for a, b in zip(eager, compiled):
            self.assertTrue(bool(j.array_equal(a, b)))
        self.assertEqual(self.ints(eager[0]), [120, 20, 0, 0])
        self.assertEqual(self.ints(eager[4]), [60, 60, 15, 15])
        self.assertEqual(self.ints(eager[5]), [0, 0, 45, 45])                  # floor(90 / 2) = 45 <= 200 // 2
        self.assertEqual(np.asarray(eager[6]).tolist(), [False, False, False, False])

    def test_works_on_batched_party_shapes(self):
        """The wire batch may call these on [B,2,6] leaves (e.g. the faint clear and the residual)."""
        j = self.j
        mult = j.array([[[1, 2, 4, 8, 16, 0], [0, 2, 0, 0, 0, 0]]])
        turns = j.array([[[2, 1, 2, 1, 2, 0], [0, 1, 0, 0, 0, 0]]])
        r = self.s.fury_cutter_residual(mult, turns, eligible=j.ones((1, 2, 6), bool))
        self.assertEqual(self.ints(r.multiplier), [[[1, 0, 4, 0, 16, 0], [0, 0, 0, 0, 0, 0]]])
        self.assertEqual(self.ints(r.turns), [[[1, 0, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]]])


if __name__ == '__main__':
    unittest.main()
