"""Gen 3 batch M13-mod: copy and change moves in the module gpu_engine/copy_moves.py (not wired yet).

Members: Mimic, Sketch, Role Play, Skill Swap, Conversion, Conversion 2, Camouflage, Psych Up (census group G10,
design docs/gen3/g10_callers_copy.md; proposed leaves `mimic_restore`, `pp_ups`, `last_used_move`/`last_used_type` and
the `conversion_type` chance stream in g10 2.1-2.4, NEEDS ALLOCATION IN g07 / g01). The wire batch (W26) adds the
leaves and the call sites.

Four kinds of check:
- rows: the module's constants and each member's table cells against the simulator's numbers, written here as
  literals with their source lines;
- identity: with the members named, the table equals the one where those slots hold unknown moves, except the
  members' own cells;
- simulator data (needs node and a built Showdown): each member's Gen 3 data, the failmimic/nosketch flags and the
  Conversion 2 candidate order against gpu_engine/move_proof.load_facts;
- behaviour: the pure functions, eagerly and under jit.
"""
import importlib.util
import math
from pathlib import Path
import shutil
import unittest

import numpy as np

from _showdown_root import DECEMBER_SHOWDOWN_REVISION, engine_showdown_root

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH = ('mimic', 'sketch', 'roleplay', 'skillswap', 'conversion', 'conversion2', 'camouflage', 'psychup')
# The engine's type vocabulary order (gpu_engine/generate_teams.cjs:8-9, :67): ids 1..17.
TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire',
         'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
T = {name: i for i, name in enumerate(TYPES)}
ABILITIES = ['_none', 'wonderguard', 'flashfire', 'airlock', 'cloudnine', 'trace', 'forecast', 'intimidate',
             'levitate']

# The simulator's Gen 3 view of each member (Dex.forGen(3): the nearest mod entry per field).
SIMULATOR = {
    # data/moves.ts:11848-11885 (accuracy true :11850, pp 10 :11854, target normal :11881); flags
    # data/mods/gen3/moves.ts:405; onHit data/mods/gen4/moves.ts:884-904.
    'mimic': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=10, priority=0, target='normal',
                  flags={'protect', 'bypasssub', 'allyanim', 'failencore', 'noassist', 'failmimic'},
                  move_fns={'onHit'}),
    # data/moves.ts:16557-16593 (pp 1 :16563, target normal :16589); flags data/mods/gen3/moves.ts:555; onHit
    # data/mods/gen4/moves.ts:1204-1225.
    'sketch': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=1, priority=0, target='normal',
                   flags={'bypasssub', 'failencore', 'noassist', 'failmimic', 'nosketch'}, move_fns={'onHit'}),
    # data/moves.ts:15328-15349 (Psychic :15346, flags :15336, onTryHit :15337, onHit :15341); no mod entry.
    'roleplay': dict(type='Psychic', category='Status', basePower=0, accuracy=True, pp=10, priority=0,
                     target='normal', flags={'bypasssub', 'allyanim', 'metronome'}, move_fns={'onTryHit', 'onHit'}),
    # data/moves.ts:16594-16610 (flags :16602, onHit :16603); no mod entry.
    'skillswap': dict(type='Psychic', category='Status', basePower=0, accuracy=True, pp=10, priority=0,
                      target='normal', flags={'protect', 'mirror', 'bypasssub', 'allyanim', 'metronome'},
                      move_fns={'onHit'}),
    # data/moves.ts:2798-2816 (pp 30 :2804, target self :2812); flags data/mods/gen4/moves.ts:189; onHit
    # data/mods/gen3/moves.ts:122-137.
    'conversion': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=30, priority=0,
                       target='self', flags={'metronome'}, move_fns={'onHit'}),
    # data/moves.ts:2817-2851 (flags :2825, target normal :2847); onHit data/mods/gen3/moves.ts:141-161.
    'conversion2': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=30, priority=0,
                        target='normal', flags={'bypasssub', 'metronome'}, move_fns={'onHit'}),
    # data/moves.ts:2157-2186 (pp 20 :2164, flags :2166, target self :2182); onHit data/mods/gen4/moves.ts:170-173.
    'camouflage': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=20, priority=0,
                       target='self', flags={'snatch', 'metronome'}, move_fns={'onHit'}),
    # data/moves.ts:14216-14250 (pp 10 :14222); flags data/mods/gen4/moves.ts:1061; onHit data/mods/gen5/moves.ts:643.
    'psychup': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=10, priority=0,
                    target='normal', flags={'snatch', 'bypasssub', 'metronome'}, move_fns={'onHit'}),
}
# Moves other than the members, with the Gen 3 numbers the tests rely on.
OTHER = {
    'tackle': ('normal', 35, {}), 'thunderbolt': ('electric', 15, {}), 'thunderwave': ('electric', 20, {}),
    'ember': ('fire', 25, {}), 'surf': ('water', 15, {}), 'recover': ('normal', 20, {}),
    'shadowball': ('ghost', 15, {}),
    'hydropump': ('water', 5, {}),  # data/moves.ts:9083 pp 5 (data/mods/gen5/moves.ts:463-466 changes basePower only)
    'curse': ('_none', 10, {}),  # Gen 3 Curse is '???' (data/mods/gen4/moves.ts:287), id 0 in the metadata
    # data/mods/gen3/moves.ts:613: Struggle {..., failmimic, nosketch}.
    'struggle': ('normal', 1, {'contact': 1, 'protect': 1, 'failmimic': 1, 'nosketch': 1}),
    # data/mods/gen4/moves.ts:861: Metronome {noassist, failcopycat, nosleeptalk, failmimic}.
    'metronome': ('normal', 10, {'failmimic': 1}),
    # data/moves.ts:8634-8650: Hidden Power is Normal (:8648), pp 15; the aliases carry their own dex type.
    'hiddenpower': ('normal', 15, {}), 'hiddenpowerfire': ('fire', 15, {}), 'hiddenpowerice': ('ice', 15, {}),
}
MOVES = ['_none', *OTHER, *BATCH]
M = {name: i for i, name in enumerate(MOVES)}

# Gen 3 failmimic / nosketch holders in this vocabulary (the flags above).
SIM_FAIL_MIMIC = {'mimic', 'sketch', 'struggle', 'metronome'}
SIM_NO_SKETCH = {'sketch', 'struggle'}
# data/mods/gen4/moves.ts:897: Mimic's copy gets min(5, move.pp).
SIM_MIMIC_PP_CAP = 5
# Gen 3 ability flags: Wonder Guard {failroleplay, noreceiver, failskillswap, breakable} (data/mods/gen8/abilities.ts:1205);
# Trace and Forecast {} in Gen 3 (data/mods/gen3/abilities.ts:242, :87).
SIM_FAIL_ROLE_PLAY = {'wonderguard'}
SIM_FAIL_SKILL_SWAP = {'wonderguard'}
# Gen 3 dex.types.all() order (sim/dex-data.ts:334-342), traced by hand through the mod load (sim/dex.ts:717-731: a
# mod's own typechart keys first, then each missing parent key appended in the parent's order; a mod without a
# typechart file reuses its parent's table, :720-722). Chain gen3 -> gen4 -> gen5 -> gen6 -> gen7 -> gen8 -> base
# (data/mods/gen{3,4,5,6,7}/scripts.ts:2; gen8/scripts.ts:1-3 has no parent). Files: gen5/typechart.ts electric :2,
# grass :24, steel :46, fairy :71; gen6/typechart.ts dark :2; gen8/typechart.ts stellar :2; then data/typechart.ts
# key order (bug :2, dragon :52, fighting :126, fire :151, flying :177, ghost :202, ground :253, ice :279, normal :306,
# poison :329, psychic :356, rock :381, water :458). NOT alphabetical: sorting reproduces the M13 review defect.
SIM_TYPE_ALL = ['electric', 'grass', 'steel', 'fairy', 'dark', 'stellar', 'bug', 'dragon', 'fighting', 'fire',
                'flying', 'ghost', 'ground', 'ice', 'normal', 'poison', 'psychic', 'rock', 'water']
# dex.types.names() (sim/dex-data.ts:319-325) drops isNonstandard: Fairy (gen5/typechart.ts:73) and Stellar
# (gen8/typechart.ts:4), both 'Future'.
SIM_TYPE_NAMES = ['electric', 'grass', 'steel', 'dark', 'bug', 'dragon', 'fighting', 'fire', 'flying', 'ghost',
                  'ground', 'ice', 'normal', 'poison', 'psychic', 'rock', 'water']
# The M13 reviewer's two anchors, checked against the chart lines in SIM_CHART_CELLS and the order above.
SIM_CONVERSION2_VS_ELECTRIC = ['electric', 'grass', 'dragon', 'ground']
SIM_CONVERSION2_VS_NORMAL = ['steel', 'ghost', 'rock']
# Salts in use or reserved in docs/gen3/g01_multi_hit.md 3.3 and transition.py (as tests/test_gpu_engine_gen3_callers.py
# lists them), plus caller_pick and metronome.
OTHER_SALTS = (271828, 1618033, 1414213, 314159, 982451653, 1732050, 2236067, 2449489, 2645751, 2828427, 3162277,
               3316624, 3464101, 3605551, 3741657, 3872983, 4123105, 4242640, 4358898)
# sim/pokemon.ts:382: 3 PP Ups unless noPPBoosts; Gen 3 noPPBoosts holders data/moves.ts:16564 (Sketch), :18225
# (Struggle).
SIM_PP_UPS = 3
SIM_NO_PP_BOOSTS = {'sketch', 'struggle'}
# The chart cells these tests use (attack, defend) -> multiplier; every other cell is 1 in the test chart.
SIM_CHART_CELLS = {
    ('normal', 'ghost'): 0,        # data/typechart.ts:216 ghost damageTaken Normal 3
    ('normal', 'rock'): 0.5,       # data/typechart.ts:396 rock damageTaken Normal 2
    ('normal', 'steel'): 0.5,      # data/mods/gen5/typechart.ts:63 steel damageTaken Normal 2
    ('ghost', 'dark'): 0.5,        # data/mods/gen6/typechart.ts:14 dark damageTaken Ghost 2 (Gen 3's dark entry)
    ('ghost', 'normal'): 0,        # data/typechart.ts:316 normal damageTaken Ghost 3
    ('ghost', 'steel'): 0.5,       # data/mods/gen5/typechart.ts:59 steel damageTaken Ghost 2
    ('electric', 'dragon'): 0.5,   # data/typechart.ts:57 dragon damageTaken Electric 2
    ('electric', 'electric'): 0.5, # data/mods/gen5/typechart.ts:8 electric damageTaken Electric 2
    ('electric', 'grass'): 0.5,    # data/mods/gen5/typechart.ts:30 grass damageTaken Electric 2
    ('electric', 'ground'): 0,     # data/typechart.ts:259 ground damageTaken Electric 3
}


def chart(cells=SIM_CHART_CELLS):
    out = np.ones((17, 17))
    for (attack, defend), value in cells.items():
        out[T[attack] - 1, T[defend] - 1] = value
    return out.tolist()


def metadata(moves=MOVES, abilities=ABILITIES, type_chart=None):
    rows = [None]
    for name in moves[1:]:
        if name in OTHER:
            typ, pp, flags = OTHER[name]
        elif name in SIMULATOR:
            want = SIMULATOR[name]
            typ, pp, flags = want['type'].lower(), want['pp'], {f: 1 for f in want['flags']}
        else:  # a renamed member keeps its original row (identity test)
            original = BATCH[[f'unknown{M[b]}' for b in BATCH].index(name)]
            want = SIMULATOR[original]
            typ, pp, flags = want['type'].lower(), want['pp'], {f: 1 for f in want['flags']}
        rows.append(dict(id=name, base_power=0, type=T[typ], source_type=typ, category='Status', pp=pp,
                         accuracy=100, priority=0, flags=flags))
    return {'vocabulary': dict(moves=list(moves), abilities=list(abilities), items=['_none'], species=['_none', 'a'],
                               types=TYPES), 'moves': rows, 'type_chart': type_chart or chart()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import copy_moves
        self.c = copy_moves
        self.t = copy_moves.from_metadata(metadata())

    def test_constants_match_the_simulator(self):
        self.assertEqual(self.c.MIMIC_PP_CAP, SIM_MIMIC_PP_CAP)
        self.assertEqual(set(self.c.FAIL_ROLE_PLAY), SIM_FAIL_ROLE_PLAY)
        self.assertEqual(set(self.c.FAIL_SKILL_SWAP), SIM_FAIL_SKILL_SWAP)
        self.assertEqual(set(self.c.CANT_SUPPRESS), set())
        self.assertEqual(set(self.c.ENDS_FLASH_FIRE), {'flashfire'})            # data/abilities.ts:1352-1354
        self.assertEqual(set(self.c.ENDS_WEATHER_SUPPRESSION), {'airlock', 'cloudnine'})  # :100-103, :553-556
        # Conversion's own type stream (g10_callers_copy.md 2.4): bound lcm(1..17), a salt no other stream uses.
        self.assertEqual(self.c.CONVERSION_TYPE_BOUND, 12252240)
        self.assertEqual(math.lcm(*range(1, 18)), 12252240)
        self.assertEqual(self.c.CONVERSION_TYPE_SALT, 4472135)
        self.assertNotIn(self.c.CONVERSION_TYPE_SALT, OTHER_SALTS)
        self.assertFalse(hasattr(self.c, 'CALLER_PICK_SALT'))  # the shared caller_pick draw is gone from this module
        self.assertEqual(list(self.c.GEN3_TYPE_NAMES), SIM_TYPE_NAMES)
        self.assertEqual(self.c.PP_UPS, SIM_PP_UPS)
        self.assertEqual(set(self.c.NO_PP_BOOSTS), SIM_NO_PP_BOOSTS)
        self.assertEqual(self.c.MEMBERS, BATCH)

    def test_each_member_has_exactly_its_own_cell(self):
        fields = dict(mimic='mimic', sketch='sketch', role_play='roleplay', skill_swap='skillswap',
                      conversion='conversion', conversion2='conversion2', camouflage='camouflage', psych_up='psychup')
        for field, name in fields.items():
            with self.subTest(field=field):
                got = np.asarray(getattr(self.t, field))
                self.assertEqual(got.shape, (len(MOVES),))
                self.assertEqual(np.flatnonzero(got).tolist(), [M[name]])
        self.assertEqual(int(self.t.mimic_id), M['mimic'])
        self.assertEqual(int(self.t.sketch_id), M['sketch'])
        self.assertEqual(int(self.t.struggle), M['struggle'])
        self.assertEqual(int(self.t.normal_type), T['normal'])

    def test_flag_columns(self):
        self.assertEqual({MOVES[i] for i in np.flatnonzero(np.asarray(self.t.fail_mimic))}, SIM_FAIL_MIMIC)
        self.assertEqual({MOVES[i] for i in np.flatnonzero(np.asarray(self.t.no_sketch))}, SIM_NO_SKETCH)

    def test_pp_column(self):
        base = np.asarray(self.t.base_pp).tolist()
        for name in BATCH:
            self.assertEqual(base[M[name]], SIMULATOR[name]['pp'], name)
        self.assertEqual(base[M['thunderbolt']], 15)
        self.assertEqual(base[M['recover']], 20)
        self.assertEqual(base[0], 0)

    def test_conversion_type_column(self):
        got = np.asarray(self.t.conversion_type).tolist()
        for name in ('hiddenpower', 'hiddenpowerfire', 'hiddenpowerice'):
            self.assertEqual(got[M[name]], T['normal'], name)  # slot id 'hiddenpower', dex type Normal
        self.assertEqual(got[M['thunderbolt']], T['electric'])
        self.assertEqual(got[M['ember']], T['fire'])
        self.assertEqual(got[M['conversion']], T['normal'])  # Gen 3 does not exclude Conversion itself
        excluded = {MOVES[i] if i else '_none' for i in np.flatnonzero(np.asarray(self.t.conversion_excluded))}
        self.assertEqual(excluded, {'_none', 'curse'})

    def test_copy_key_joins_hidden_power(self):
        key = np.asarray(self.t.copy_key).tolist()
        self.assertEqual(len({key[M[n]] for n in ('hiddenpower', 'hiddenpowerfire', 'hiddenpowerice')}), 1)
        self.assertEqual(len({key[M[n]] for n in ('tackle', 'thunderbolt', 'hiddenpowerfire')}), 3)

    def test_ability_columns(self):
        for field, want in (('fail_role_play', {'wonderguard'}), ('fail_skill_swap', {'wonderguard'}),
                            ('cant_suppress', set()), ('ends_flash_fire', {'flashfire'}),
                            ('ends_weather', {'airlock', 'cloudnine'})):
            with self.subTest(field=field):
                got = {ABILITIES[i] for i in np.flatnonzero(np.asarray(getattr(self.t, field)))}
                self.assertEqual(got, want)

    def test_conversion2_order_and_rows(self):
        order = np.asarray(self.t.conversion2_order).tolist()
        self.assertEqual([TYPES[i] for i in order], SIM_TYPE_NAMES)
        rows = np.asarray(self.t.conversion2_candidates)
        self.assertEqual(rows.shape, (len(TYPES), 17))
        self.assertFalse(rows[0].any())  # '???' resists nothing
        names = lambda attack: [TYPES[order[i]] for i in np.flatnonzero(rows[T[attack]])]
        self.assertEqual(names('normal'), SIM_CONVERSION2_VS_NORMAL)
        self.assertEqual(names('normal'), ['steel', 'ghost', 'rock'])
        self.assertEqual(names('ghost'), ['steel', 'dark', 'normal'])
        self.assertEqual(names('electric'), SIM_CONVERSION2_VS_ELECTRIC)
        self.assertEqual(names('electric'), ['electric', 'grass', 'dragon', 'ground'])
        self.assertEqual(names('fire'), [])

    def test_pp_boost_column(self):
        got = {MOVES[i] for i in np.flatnonzero(np.asarray(self.t.no_pp_boosts))}
        self.assertEqual(got, SIM_NO_PP_BOOSTS)

    def test_type_vocabulary_must_be_the_gen3_types(self):
        meta = metadata()
        meta['vocabulary']['types'] = [('fairy' if t == 'dark' else t) for t in TYPES]
        with self.assertRaises(ValueError):
            self.c.from_metadata(meta)

    def test_identity_only_the_batch_cells_change(self):
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = self.c.from_metadata(metadata(renamed))
        batch_rows = {M[m] for m in BATCH}
        for field in self.t._fields:
            a, b = np.asarray(getattr(self.t, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            if a.shape == (len(MOVES),):
                self.assertTrue({int(i) for i in np.flatnonzero(a != b)} <= batch_rows, field)
        for field in self.c.CopyTable._fields[:8]:
            self.assertFalse(np.asarray(getattr(other, field)).any(), field)
        self.assertEqual((int(other.mimic_id), int(other.sketch_id)), (-1, -1))

    def test_typeless_move_other_than_curse_is_refused(self):
        meta = metadata()
        meta['moves'][M['tackle']] = dict(meta['moves'][M['tackle']], type=0)
        with self.assertRaises(ValueError):
            self.c.from_metadata(meta)


@unittest.skipUnless(HAS_JAX and shutil.which('node'), 'requires JAX and node')
class SimulatorDataTests(unittest.TestCase):
    """Each member's Gen 3 data against the pinned simulator (the oracle), not against constants in the code.

    The oracle is the PINNED engine (December, 24c80eef) checkout, never POKEZERO_SHOWDOWN_ROOT (April in the nightly,
    whose gen3 type order puts 'ghost' second): engine_showdown_root() (tests/_showdown_root.py:64-81) fails closed
    (RuntimeError, never a skip) when POKEZERO_ENGINE_SHOWDOWN_ROOT is unset or not a built checkout. It checks presence
    only, so the checked-out commit is read here (pokezero.local_showdown.checkout_simulator_revision, as
    tests/test_pressure_pp_charge.py's pinned-root class does) and must be DECEMBER_SHOWDOWN_REVISION before any fact
    is loaded or compared. A wrong or unreadable revision fails setUpClass with a message naming the root.
    """
    @classmethod
    def setUpClass(cls):
        from pokezero.local_showdown import checkout_simulator_revision
        from gpu_engine import move_proof
        root = engine_showdown_root()   # raises RuntimeError (fail closed) when unset or not a built checkout
        revision = checkout_simulator_revision(root)
        if revision != DECEMBER_SHOWDOWN_REVISION:
            raise AssertionError(
                f'the engine Showdown root {root} is at {revision!r} (None: no readable git revision), not the pinned '
                f'DECEMBER_SHOWDOWN_REVISION {DECEMBER_SHOWDOWN_REVISION}; point POKEZERO_ENGINE_SHOWDOWN_ROOT at a git '
                'checkout of that commit')
        cls.all = move_proof.load_facts(shutil.which('node'), root)
        cls.facts = cls.all['moves']

    def test_member_data(self):
        for move in BATCH:
            with self.subTest(move=move):
                fact, want = self.facts[move], SIMULATOR[move]
                for key in ('type', 'category', 'basePower', 'accuracy', 'pp', 'priority', 'target'):
                    self.assertEqual(fact[key], want[key], key)
                self.assertEqual({k for k, v in fact['flags'].items() if v}, want['flags'])
                self.assertEqual(fact['secondaries'], [])
                self.assertIsNone(fact['boosts'])
                self.assertIsNone(fact['volatileStatus'])
                self.assertTrue(want['move_fns'] <= set(fact['fns']['move']), fact['fns'])

    def test_failmimic_and_nosketch_flags(self):
        for move in OTHER:
            if move not in self.facts:
                continue
            with self.subTest(move=move):
                flags = self.facts[move]['flags']
                self.assertEqual(bool(flags.get('failmimic')), move in SIM_FAIL_MIMIC)
                self.assertEqual(bool(flags.get('nosketch')), move in SIM_NO_SKETCH)

    def test_conversion2_rows_follow_the_simulator_chart(self):
        from gpu_engine import copy_moves
        type_chart = self.all['typeChart']
        # move_proof.py:300-302 fills typeChart from gen3.types.all() in order and JSON keeps that key order.
        # Never sort it: sorting reproduces the alphabetical-order defect of the M13 review.
        self.assertEqual(list(type_chart), SIM_TYPE_ALL)
        names = [t for t in type_chart if t not in ('fairy', 'stellar')]  # both isNonstandard 'Future' in Gen 3
        self.assertEqual(names, SIM_TYPE_NAMES)
        cells = {}
        for attack in TYPES[1:]:
            for defend in TYPES[1:]:
                code = type_chart[defend].get(attack.capitalize(), 0)
                cells[(attack, defend)] = [1, 2, 0.5, 0][code]
        table = copy_moves.from_metadata(metadata(type_chart=chart(cells)))
        order = np.asarray(table.conversion2_order).tolist()
        rows = np.asarray(table.conversion2_candidates)
        for attack in TYPES[1:]:
            with self.subTest(attack=attack):
                want = [t for t in SIM_TYPE_NAMES if type_chart[t].get(attack.capitalize(), 0) in (2, 3)]
                self.assertEqual([TYPES[order[i]] for i in np.flatnonzero(rows[T[attack]])], want)
        # The reviewer's anchors on the real Gen 3 chart.
        got = lambda attack: [TYPES[order[i]] for i in np.flatnonzero(rows[T[attack]])]
        self.assertEqual(got('electric'), ['electric', 'grass', 'dragon', 'ground'])
        self.assertEqual(got('normal'), ['steel', 'ghost', 'rock'])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    def setUp(self):
        import jax
        import jax.numpy as j
        from gpu_engine import copy_moves
        self.jax, self.j, self.c = jax, j, copy_moves
        self.t = copy_moves.from_metadata(metadata())

    def ints(self, x):
        return np.asarray(x).astype(int).tolist()

    def a(self, x):
        return self.j.asarray(x)

    # Mimic -------------------------------------------------------------------------------------------------------
    def run_mimic(self, cases):
        """cases: (moves, pp, transformed, last, sub_hp, eligible, move); mimic_restore starts at [-1]*4."""
        cols = list(zip(*cases))
        n = len(cases)
        return self.c.mimic(self.t, self.a([M[x] for x in cols[6]]), self.a([[M[x] for x in r] for r in cols[0]]),
            self.a(cols[1]), self.a([[-1] * 4] * n), self.a(cols[2]), self.a([M[x] for x in cols[3]]),
            self.a(cols[4]), eligible=self.a(cols[5]))

    def mimic1(self, moves, pp, restore, last):
        """One eligible, untransformed Mimic against a target without Substitute."""
        return self.c.mimic(self.t, self.a([M['mimic']]), self.a([[M[x] for x in moves]]), self.a([pp]),
                            self.a([restore]), self.a([False]), self.a([M[last]]), self.a([0]),
                            eligible=self.a([True]))

    def sketch1(self, moves, pp, restore, last):
        return self.c.sketch(self.t, self.a([M['sketch']]), self.a([[M[x] for x in moves]]), self.a([pp]),
                             self.a([restore]), self.a([False]), self.a([M[last]]), self.a([0]),
                             eligible=self.a([True]))

    def test_mimic_copies_into_the_mimic_slot_with_pp_min_5(self):
        user = ['mimic', 'tackle', 'ember', 'surf']
        r = self.run_mimic([(user, [9, 56, 40, 24], False, 'thunderbolt', 0, True, 'mimic'),
                            (['tackle', 'ember', 'mimic', '_none'], [56, 40, 7, 0], False, 'recover', 0, True, 'mimic')])
        self.assertEqual(np.asarray(r.success).tolist(), [True, True])
        self.assertEqual(self.ints(r.moves), [[M['thunderbolt'], M['tackle'], M['ember'], M['surf']],
                                              [M['tackle'], M['ember'], M['recover'], 0]])
        self.assertEqual(self.ints(r.pp), [[5, 56, 40, 24], [56, 40, 5, 0]])
        # Mimic's own PP, kept by baseMoveSlots, recorded on the overwritten slot only.
        self.assertEqual(self.ints(r.mimic_restore), [[9, -1, -1, -1], [-1, -1, 7, -1]])
        self.assertEqual(np.asarray(r.written).tolist(), [[True, False, False, False], [False, False, True, False]])

    def test_mimic_failures(self):
        user = ['mimic', 'tackle', 'ember', 'hiddenpowerfire']
        pp = [9, 56, 40, 24]
        cases = [
            (user, pp, True, 'thunderbolt', 0, True, 'mimic'),     # transformed (gen4 moves.ts:885)
            (user, pp, False, '_none', 0, True, 'mimic'),          # no lastMove
            (user, pp, False, 'thunderbolt', 30, True, 'mimic'),   # target Substitute
            (user, pp, False, 'struggle', 0, True, 'mimic'),       # failmimic (gen3 moves.ts:613)
            (user, pp, False, 'metronome', 0, True, 'mimic'),      # failmimic (gen4 moves.ts:861)
            (user, pp, False, 'sketch', 0, True, 'mimic'),         # failmimic (gen3 moves.ts:555)
            (user, pp, False, 'tackle', 0, True, 'mimic'),         # already known (gen4 moves.ts:888)
            (user, pp, False, 'hiddenpowerice', 0, True, 'mimic'), # both are slot id 'hiddenpower'
            (user, pp, False, 'thunderbolt', 0, False, 'mimic'),   # never reached onHit
            (user, pp, False, 'thunderbolt', 0, True, 'tackle'),   # not Mimic
            (['tackle', 'ember', 'surf', '_none'], [1, 1, 1, 0], False, 'thunderbolt', 0, True, 'mimic'),  # no slot
        ]
        r = self.run_mimic(cases)
        self.assertEqual(np.asarray(r.success).tolist(), [False] * len(cases))
        self.assertEqual(self.ints(r.moves), [[M[x] for x in c[0]] for c in cases])
        self.assertEqual(self.ints(r.pp), [c[1] for c in cases])
        self.assertEqual(self.ints(r.mimic_restore), [[-1] * 4] * len(cases))
        self.assertFalse(np.asarray(r.written).any())

    def test_mimic_revert_restores_mimic_with_its_pp(self):
        user = ['mimic', 'tackle', 'ember', 'surf']
        r = self.run_mimic([(user, [9, 56, 40, 24], False, 'thunderbolt', 0, True, 'mimic')] * 3)
        pp = r.pp.at[:, 0].set(2)  # the copied move was used three times
        back = self.c.mimic_revert(self.t, r.moves, pp, r.mimic_restore, eligible=self.a([True, False, True]))
        self.assertEqual(self.ints(back.moves), [[M[x] for x in user], [M['thunderbolt'], M['tackle'], M['ember'],
                                                 M['surf']], [M[x] for x in user]])
        self.assertEqual(self.ints(back.pp), [[9, 56, 40, 24], [2, 56, 40, 24], [9, 56, 40, 24]])
        self.assertEqual(self.ints(back.mimic_restore), [[-1] * 4, [9, -1, -1, -1], [-1] * 4])
        # No Mimic copy recorded: nothing to restore, the leaves stay at their defaults.
        idle = self.c.mimic_revert(self.t, self.a([[M['tackle'], 0, 0, 0]]), self.a([[3, 0, 0, 0]]),
                                   self.a([[-1] * 4]), eligible=self.a([True]))
        self.assertEqual(self.ints(idle.moves), [[M['tackle'], 0, 0, 0]])
        self.assertEqual(self.ints(idle.pp), [[3, 0, 0, 0]])
        self.assertEqual(self.ints(idle.mimic_restore), [[-1] * 4])

    def test_mimic_revert_on_party_shapes(self):
        j = self.j
        moves = j.full((1, 2, 6, 4), M['tackle'], j.int32)
        pp = j.full((1, 2, 6, 4), 10, j.int32)
        restore = j.full((1, 2, 6, 4), -1, j.int32).at[0, 1, 3, 2].set(4)
        back = self.c.mimic_revert(self.t, moves, pp, restore, eligible=j.ones((1, 2, 6), j.bool_))
        self.assertEqual(int(back.moves[0, 1, 3, 2]), M['mimic'])
        self.assertEqual(int(back.pp[0, 1, 3, 2]), 4)
        self.assertEqual(int((np.asarray(back.moves) != M['tackle']).sum()), 1)
        self.assertEqual(int((np.asarray(back.pp) != 10).sum()), 1)
        self.assertTrue((np.asarray(back.mimic_restore) == -1).all())

    def test_second_temporary_mimic_through_sketch(self):
        """Sketch copies Mimic (gen3 moves.ts:403-405 no nosketch; gen4 moves.ts:1208 checks the CURRENT slots, where
        the first Mimic is overwritten), then the sketched Mimic overwrites itself (gen4 :891, first current 'mimic').
        clearVolatile restores both base slots (sim/pokemon.ts:1541), each with its own PP."""
        # 1. Mimic (7 PP, 6 after its deduction) copies Thunderbolt into slot 0.
        r = self.mimic1(['mimic', 'sketch', 'tackle', 'ember'], [6, 1, 56, 40], [-1, -1, -1, -1], 'thunderbolt')
        self.assertTrue(bool(r.success[0]))
        self.assertEqual(self.ints(r.mimic_restore), [[6, -1, -1, -1]])
        # 2. The foe used Mimic; Sketch (0 PP after its deduction) copies it permanently into slot 1, pp 10.
        s = self.sketch1(['thunderbolt', 'sketch', 'tackle', 'ember'], [5, 0, 56, 40], [6, -1, -1, -1], 'mimic')
        self.assertTrue(bool(s.success[0]))
        self.assertEqual(self.ints(s.moves), [[M['thunderbolt'], M['mimic'], M['tackle'], M['ember']]])
        self.assertEqual(self.ints(s.pp), [[5, 10, 56, 40]])
        self.assertEqual(self.ints(s.mimic_restore), [[6, -1, -1, -1]])
        # 3. The sketched Mimic (9 PP after its deduction) copies Surf into slot 1: a SECOND record.
        r = self.mimic1(['thunderbolt', 'mimic', 'tackle', 'ember'], [5, 9, 56, 40], [6, -1, -1, -1], 'surf')
        self.assertTrue(bool(r.success[0]))
        self.assertEqual(self.ints(r.moves), [[M['thunderbolt'], M['surf'], M['tackle'], M['ember']]])
        self.assertEqual(self.ints(r.pp), [[5, 5, 56, 40]])
        self.assertEqual(self.ints(r.mimic_restore), [[6, 9, -1, -1]])
        # 4. Departure: both slots return to Mimic with their own PP.
        back = self.c.mimic_revert(self.t, r.moves, r.pp, r.mimic_restore, eligible=self.a([True]))
        self.assertEqual(self.ints(back.moves), [[M['mimic'], M['mimic'], M['tackle'], M['ember']]])
        self.assertEqual(self.ints(back.pp), [[6, 9, 56, 40]])
        self.assertEqual(self.ints(back.mimic_restore), [[-1] * 4])

    def test_two_base_mimics_overwrite_the_first_current_one(self):
        """After step 4 above both base slots are Mimic. Using slot 1's Mimic overwrites slot 0 (indexOf, gen4
        moves.ts:891), whose PP is the record; the next Mimic overwrites slot 1."""
        r = self.mimic1(['mimic', 'mimic', 'tackle', 'ember'], [6, 8, 56, 40], [-1] * 4, 'surf')
        self.assertEqual(self.ints(r.moves), [[M['surf'], M['mimic'], M['tackle'], M['ember']]])
        self.assertEqual(self.ints(r.pp), [[5, 8, 56, 40]])
        self.assertEqual(self.ints(r.mimic_restore), [[6, -1, -1, -1]])
        r = self.mimic1(['surf', 'mimic', 'tackle', 'ember'], [5, 7, 56, 40], [6, -1, -1, -1], 'thunderbolt')
        self.assertEqual(self.ints(r.moves), [[M['surf'], M['thunderbolt'], M['tackle'], M['ember']]])
        self.assertEqual(self.ints(r.mimic_restore), [[6, 7, -1, -1]])
        back = self.c.mimic_revert(self.t, r.moves, r.pp, r.mimic_restore, eligible=self.a([True]))
        self.assertEqual(self.ints(back.pp), [[6, 7, 56, 40]])

    def test_mimic_restore_is_int8_on_every_write(self):
        """Reviewer verdict M13: the saved `mimic_restore` leaf is int8 [B,2,6,4] (48 bytes per battle row, replacing
        `mimic_slot` + `mimic_pp`, 2 x [B,2,6] int32 = 96 bytes: net -48). The Mimic write takes its value from the
        int32 PP array and would promote; every path that writes the leaf must return int8: Mimic, the second Mimic
        after Sketch, and the revert. The values are the ones of test_second_temporary_mimic_through_sketch."""
        j = self.j
        int8 = np.dtype(np.int8)
        self.assertEqual(np.dtype(self.c.MIMIC_RESTORE_DTYPE), int8)

        def run(moves, pp, restore, last, fn):
            return fn(self.t, self.a([M[fn.__name__]]), j.asarray([[M[x] for x in moves]], j.int32),
                      j.asarray([pp], j.int32), j.asarray([restore], j.int8), self.a([False]), self.a([M[last]]),
                      self.a([0]), eligible=self.a([True]))

        # 1. Mimic: int8 leaf in, int32 PP array, record written from the PP array.
        r = run(['mimic', 'sketch', 'tackle', 'ember'], [6, 1, 56, 40], [-1] * 4, 'thunderbolt', self.c.mimic)
        self.assertEqual(np.asarray(r.mimic_restore).dtype, int8)
        self.assertEqual(self.ints(r.mimic_restore), [[6, -1, -1, -1]])
        # 2. Sketch copies Mimic (passes the leaf through, still int8).
        s = run(['thunderbolt', 'sketch', 'tackle', 'ember'], [5, 0, 56, 40], self.ints(r.mimic_restore)[0], 'mimic',
                self.c.sketch)
        self.assertEqual(np.asarray(s.mimic_restore).dtype, int8)
        # 3. The second Mimic, after Sketch: a second record, still int8.
        r = run(['thunderbolt', 'mimic', 'tackle', 'ember'], [5, 9, 56, 40], self.ints(s.mimic_restore)[0], 'surf',
                self.c.mimic)
        self.assertEqual(np.asarray(r.mimic_restore).dtype, int8)
        self.assertEqual(self.ints(r.mimic_restore), [[6, 9, -1, -1]])
        # 4. Revert: int8 records reset to -1, int8; the PP array keeps its own int32 dtype.
        back = self.c.mimic_revert(self.t, r.moves, r.pp, r.mimic_restore, eligible=self.a([True]))
        self.assertEqual(np.asarray(back.mimic_restore).dtype, int8)
        self.assertEqual(self.ints(back.mimic_restore), [[-1] * 4])
        self.assertEqual(np.asarray(back.pp).dtype, np.dtype(np.int32))
        self.assertEqual(self.ints(back.pp), [[6, 9, 56, 40]])
        # The write is an explicit cast, not dtype inheritance: an int32 record array also comes back int8, from the
        # Mimic write, the revert (eligible and not) and under jit.
        wide = j.full((1, 4), -1, j.int32)
        m = self.c.mimic(self.t, self.a([M['mimic']]), j.asarray([[M['mimic'], M['tackle'], 0, 0]], j.int32),
                         j.asarray([[9, 56, 0, 0]], j.int32), wide, self.a([False]), self.a([M['surf']]), self.a([0]),
                         eligible=self.a([True]))
        self.assertEqual(np.asarray(m.mimic_restore).dtype, int8)
        self.assertEqual(self.ints(m.mimic_restore), [[9, -1, -1, -1]])
        for eligible in (True, False):
            got = self.c.mimic_revert(self.t, m.moves, m.pp, m.mimic_restore.astype(j.int32),
                                      eligible=self.a([eligible]))
            self.assertEqual(np.asarray(got.mimic_restore).dtype, int8, eligible)
        jitted = self.jax.jit(lambda moves, pp, restore: self.c.mimic_revert(
            self.t, moves, pp, restore, eligible=j.array([True])).mimic_restore)(m.moves, m.pp, wide.at[0, 0].set(9))
        self.assertEqual(np.asarray(jitted).dtype, int8)
        self.assertEqual(self.ints(jitted), [[-1] * 4])

    # Sketch ------------------------------------------------------------------------------------------------------
    def test_sketch(self):
        user = ['sketch', 'tackle', '_none', '_none']
        pp = [0, 56, 0, 0]
        cases = [
            ('thunderbolt', False, 0, True),   # copied, pp = move.pp = 15
            ('metronome', False, 0, True),     # failmimic but not nosketch: copied, pp 10
            ('struggle', False, 0, True),      # nosketch (gen3 moves.ts:613)
            ('sketch', False, 0, True),        # nosketch (gen3 moves.ts:555)
            ('tackle', False, 0, True),        # already known
            ('thunderbolt', True, 0, True),    # transformed (gen4 moves.ts:1205)
            ('thunderbolt', False, 1, True),   # target Substitute
            ('_none', False, 0, True),         # no lastMove
            ('thunderbolt', False, 0, False),  # never reached onHit
        ]
        n = len(cases)
        cols = list(zip(*cases))
        r = self.c.sketch(self.t, self.a([M['sketch']] * n), self.a([[M[x] for x in user]] * n), self.a([pp] * n),
                          self.a([[-1, 6, -1, -1]] * n), self.a(cols[1]), self.a([M[x] for x in cols[0]]),
                          self.a(cols[2]), eligible=self.a(cols[3]))
        self.assertEqual(np.asarray(r.success).tolist(), [True, True] + [False] * (n - 2))
        self.assertEqual(self.ints(r.moves)[0], [M['thunderbolt'], M['tackle'], 0, 0])
        self.assertEqual(self.ints(r.pp)[0], [15, 56, 0, 0])
        self.assertEqual(self.ints(r.moves)[1], [M['metronome'], M['tackle'], 0, 0])
        self.assertEqual(self.ints(r.pp)[1], [10, 56, 0, 0])
        self.assertEqual(self.ints(r.moves)[2:], [[M[x] for x in user]] * (n - 2))
        # Sketch never touches the Mimic records.
        self.assertEqual(self.ints(r.mimic_restore), [[-1, 6, -1, -1]] * n)
        self.assertEqual(np.asarray(r.written).tolist(), [[True, False, False, False]] * 2 + [[False] * 4] * (n - 2))

    def test_sketched_slot_keeps_the_sketch_slot_pp_ups(self):
        """Sketch's slot has ppUps 0 (data/moves.ts:16564 noPPBoosts; sim/pokemon.ts:382), and the sketched slot keeps
        it (data/mods/gen4/moves.ts:1218): calculatePP(5-PP move, 0) = 5, not 8 (sim/battle.ts:2407-2412)."""
        pp_ups = self.c.constructor_pp_ups(self.t, self.a([[M['sketch'], M['tackle'], M['surf'], 0]]))
        self.assertEqual(self.ints(pp_ups), [[0, 3, 3, 0]])
        s = self.sketch1(['sketch', 'tackle', 'surf', '_none'], [0, 56, 24, 0], [-1] * 4, 'hydropump')
        self.assertTrue(bool(s.success[0]))
        self.assertEqual(self.ints(s.moves), [[M['hydropump'], M['tackle'], M['surf'], 0]])
        self.assertEqual(self.ints(s.pp), [[5, 56, 24, 0]])  # pp = move.pp (:1217)
        # maxpp: Hydro Pump 5 (ppUps 0), Tackle 35*8/5 = 56, Surf 15*8/5 = 24, empty 0.
        self.assertEqual(self.ints(self.c.slot_max_pp(self.t, s.moves, pp_ups)), [[5, 56, 24, 0]])
        # The same move in a set slot (ppUps 3): 5*8/5 = 8.
        self.assertEqual(self.ints(self.c.slot_max_pp(self.t, self.a([[M['hydropump'], 0, 0, 0]]),
                                                      self.a([[3, 0, 0, 0]]))), [[8, 0, 0, 0]])
        # Transformed (sim/pokemon.ts:1341, calculatePP(move, this.ppUps[i] || 0)) into Surf, Hydro Pump, Tackle,
        # Thunderbolt with the user's constructor ppUps [0, 3, 3, 0]: 15, 8, 56, 15.
        moves = self.a([[M['surf'], M['hydropump'], M['tackle'], M['thunderbolt']]])
        self.assertEqual(self.ints(self.c.slot_max_pp(self.t, moves, pp_ups)), [[15, 8, 56, 15]])
        # A Mimic copy takes the Mimic slot's ppUps (data/mods/gen4/moves.ts:898): 8 from a set Mimic, 5 from a
        # sketched Mimic (its slot's ppUps is Sketch's 0). Struggle is noPPBoosts: 1 either way.
        self.assertEqual(self.ints(self.c.slot_max_pp(self.t, self.a([[M['hydropump'], M['hydropump'], M['struggle'],
                                                                       M['struggle']]]), self.a([[3, 0, 3, 0]]))),
                         [[8, 5, 1, 1]])

    # Role Play / Skill Swap --------------------------------------------------------------------------------------
    def ab(self, names):
        return self.a([ABILITIES.index(x) for x in names])

    def test_role_play(self):
        user = ['intimidate', 'levitate', 'levitate', 'wonderguard', 'flashfire', 'airlock', 'trace', 'levitate']
        target = ['levitate', 'levitate', 'wonderguard', 'levitate', 'levitate', 'levitate', 'forecast', 'trace']
        move = ['roleplay'] * 7 + ['skillswap']
        r = self.c.role_play(self.t, self.a([M[x] for x in move]), self.ab(user), self.ab(target),
                             eligible=self.a([True] * 8))
        # equal fails; a Wonder Guard target fails (failroleplay); a Wonder Guard user may copy; Trace and Forecast
        # have no flags in Gen 3; Skill Swap's id is not Role Play.
        self.assertEqual(np.asarray(r.success).tolist(), [True, False, False, True, True, True, True, False])
        self.assertEqual([ABILITIES[i] for i in self.ints(r.user_ability)],
                         ['levitate', 'levitate', 'levitate', 'levitate', 'levitate', 'levitate', 'forecast',
                          'levitate'])
        self.assertEqual(self.ints(r.target_ability), self.ints(self.ab(target)))
        self.assertEqual(np.asarray(r.user_flash_fire_ends).tolist(), [False] * 4 + [True] + [False] * 3)
        self.assertFalse(np.asarray(r.target_flash_fire_ends).any())
        self.assertEqual(np.asarray(r.weather_change).tolist(), [False] * 5 + [True] + [False] * 2)

    def test_skill_swap(self):
        user = ['intimidate', 'levitate', 'wonderguard', 'levitate', 'flashfire', 'levitate', 'cloudnine']
        target = ['levitate', 'levitate', 'levitate', 'wonderguard', 'trace', 'flashfire', 'intimidate']
        r = self.c.skill_swap(self.t, self.a([M['skillswap']] * 7), self.ab(user), self.ab(target),
                              eligible=self.a([True] * 7))
        self.assertEqual(np.asarray(r.success).tolist(), [True, False, False, False, True, True, True])
        self.assertEqual([ABILITIES[i] for i in self.ints(r.user_ability)],
                         ['levitate', 'levitate', 'wonderguard', 'levitate', 'trace', 'flashfire', 'intimidate'])
        self.assertEqual([ABILITIES[i] for i in self.ints(r.target_ability)],
                         ['intimidate', 'levitate', 'levitate', 'wonderguard', 'flashfire', 'levitate', 'cloudnine'])
        self.assertEqual(np.asarray(r.user_flash_fire_ends).tolist(), [False] * 4 + [True, False, False])
        self.assertEqual(np.asarray(r.target_flash_fire_ends).tolist(), [False] * 5 + [True, False])
        self.assertEqual(np.asarray(r.weather_change).tolist(), [False] * 6 + [True])
        idle = self.c.skill_swap(self.t, self.a([M['skillswap']]), self.ab(['intimidate']), self.ab(['levitate']),
                                 eligible=self.a([False]))
        self.assertFalse(bool(idle.success[0]))
        self.assertEqual(self.ints(idle.user_ability), self.ints(self.ab(['intimidate'])))

    def test_clear_flash_fire(self):
        j = self.j
        volatile = j.asarray([2 | 4, 2, 4, 2 | 256], j.uint32)
        got = self.c.clear_flash_fire(volatile, j.asarray([True, True, True, False]))
        self.assertEqual(self.ints(got), [4, 0, 4, 2 | 256])
        self.assertEqual(got.dtype, j.uint32)

    # Conversion / Conversion 2 / Camouflage ----------------------------------------------------------------------
    def conv(self, moves, types, draws, eligible=True):
        n = len(draws)
        return self.c.conversion(self.t, self.a([M['conversion']] * n), self.a([[M[x] for x in moves]] * n),
                                 self.a([[T[x] for x in types]] * n), self.a(draws), eligible=self.a([eligible] * n))

    def test_conversion_samples_slot_types_in_order_with_duplicates(self):
        r = self.conv(['conversion', 'thunderbolt', 'thunderwave', 'ember'], ['normal', '_none'], [0, 1, 2, 3, 5])
        self.assertTrue(np.asarray(r.success).all())
        # candidates [Electric, Electric, Fire]: Conversion's own Normal is the user's type
        want = [T['electric'], T['electric'], T['fire'], T['electric'], T['fire']]
        self.assertEqual(self.ints(r.new_type), want)
        self.assertEqual(self.ints(r.types), [[t, 0] for t in want])

    def test_conversion_keeps_its_own_normal_and_reads_hidden_power_as_normal(self):
        r = self.conv(['conversion', 'hiddenpowerfire', 'surf', '_none'], ['water', 'ground'], [0, 1, 2])
        self.assertEqual(self.ints(r.new_type), [T['normal'], T['normal'], T['normal']])
        r = self.conv(['conversion', 'thunderbolt', 'ember', 'surf'], ['electric', 'fire'], [0, 1, 2, 3])
        self.assertEqual(self.ints(r.new_type), [T['normal'], T['water'], T['normal'], T['water']])

    def test_conversion_failures(self):
        r = self.conv(['conversion', 'curse', '_none', '_none'], ['normal', '_none'], [0])  # Curse is excluded
        self.assertFalse(bool(r.success[0]))
        self.assertEqual(self.ints(r.types), [[T['normal'], 0]])
        r = self.conv(['conversion', 'thunderbolt', 'ember', '_none'], ['normal', '_none'], [0], eligible=False)
        self.assertFalse(bool(r.success[0]))
        self.assertEqual(self.ints(r.new_type), [0])

    def conv2(self, last, last_type, types, draws, eligible=True, move='conversion2'):
        n = len(draws)
        return self.c.conversion2(self.t, self.a([M[move]] * n), self.a([[T[x] for x in types]] * n),
                                  self.a([M[last]] * n), self.a([T[last_type]] * n), self.a(draws),
                                  eligible=self.a([eligible] * n))

    def test_conversion2_picks_a_resisting_type_in_name_order(self):
        r = self.conv2('thunderbolt', 'electric', ['electric', '_none'], [0, 1, 2, 3, 4])
        self.assertTrue(np.asarray(r.success).all())
        # electric, grass, dragon, ground (Gen 3 names() order): the user's own Electric is NOT excluded in Gen 3
        self.assertEqual(self.ints(r.new_type), [T['electric'], T['grass'], T['dragon'], T['ground'], T['electric']])
        r = self.conv2('shadowball', 'ghost', ['water', 'ice'], [0, 1, 2])
        self.assertEqual(self.ints(r.types), [[T['steel'], 0], [T['dark'], 0], [T['normal'], 0]])

    def test_conversion2_reviewer_anchors(self):
        """M13 review: against Electric the candidates are Electric, Grass, Dragon, Ground in that order; against
        Normal: Steel, Ghost, Rock. Draw k picks the k-th candidate (sample over draw % n)."""
        r = self.conv2('thunderbolt', 'electric', ['water', '_none'], [0, 1, 2, 3])
        self.assertEqual([TYPES[i] for i in self.ints(r.new_type)], ['electric', 'grass', 'dragon', 'ground'])
        r = self.conv2('tackle', 'normal', ['water', '_none'], [0, 1, 2])
        self.assertEqual([TYPES[i] for i in self.ints(r.new_type)], ['steel', 'ghost', 'rock'])

    def test_conversion2_uses_the_resolved_type_and_struggle_is_normal(self):
        # Hidden Power: lastMoveUsed.type after onModifyMove (data/mods/gen3/moves.ts:352) is the user's HP type.
        r = self.conv2('hiddenpowerfire', 'electric', ['water', '_none'], [3])
        self.assertEqual(self.ints(r.new_type), [T['ground']])
        # Struggle reads as Normal (data/mods/gen3/moves.ts:147) whatever type was recorded (its '???').
        r = self.conv2('struggle', '_none', ['water', '_none'], [0, 1, 2])
        self.assertEqual(self.ints(r.new_type), [T['steel'], T['ghost'], T['rock']])

    def test_conversion2_failures(self):
        cases = [self.conv2('_none', '_none', ['water', '_none'], [0]),            # no lastMoveUsed
                 self.conv2('tackle', '_none', ['water', '_none'], [0]),           # '???' (e.g. Beat Up) resists nothing
                 self.conv2('ember', 'fire', ['water', '_none'], [0]),             # no Fire resister in this test chart
                 self.conv2('thunderbolt', 'electric', ['water', '_none'], [0], eligible=False),
                 self.conv2('thunderbolt', 'electric', ['water', '_none'], [0], move='conversion')]
        for r in cases:
            self.assertFalse(bool(r.success[0]))
            self.assertEqual(self.ints(r.types), [[T['water'], 0]])

    def test_camouflage(self):
        types = [['water', '_none'], ['normal', 'flying'], ['flying', 'normal'], ['ghost', 'poison'],
                 ['water', '_none']]
        moves = ['camouflage'] * 4 + ['conversion']
        r = self.c.camouflage(self.t, self.a([M[x] for x in moves]), self.a([[T[x] for x in p] for p in types]),
                              eligible=self.a([True] * 5))
        self.assertEqual(np.asarray(r.success).tolist(), [True, False, False, True, False])
        self.assertEqual(self.ints(r.types), [[T['normal'], 0], [T['normal'], T['flying']],
                                              [T['flying'], T['normal']], [T['normal'], 0], [T['water'], 0]])

    # Psych Up ----------------------------------------------------------------------------------------------------
    def test_psych_up_copies_all_seven_stages(self):
        user = [[1, 0, 0, 0, 0, 0, 0], [2, 2, 2, 2, 2, 2, 2], [0] * 7]
        target = [[-1, 2, -3, 4, -5, 6, -6], [0] * 7, [6] * 7]
        moves = self.a([M['psychup'], M['psychup'], M['tackle']])
        got = self.c.psych_up(self.t, moves, self.a(user), self.a(target), eligible=self.a([True, True, True]))
        self.assertEqual(self.ints(got), [target[0], target[1], user[2]])
        got = self.c.psych_up(self.t, moves, self.a(user), self.a(target), eligible=self.a([False] * 3))
        self.assertEqual(self.ints(got), user)

    # Shared ------------------------------------------------------------------------------------------------------
    def test_clear_last_used(self):
        move, typ = self.c.clear_last_used(self.a([5, 6]), self.a([3, 4]), eligible=self.a([True, False]))
        self.assertEqual((self.ints(move), self.ints(typ)), ([0, 6], [0, 4]))

    def test_record_last_used(self):
        move, typ = self.c.record_last_used(self.a([5, 6, 0]), self.a([3, 4, 0]), self.a([M['struggle'], 9, 7]),
                                            self.a([0, T['fire'], T['ghost']]), eligible=self.a([True, False, True]))
        self.assertEqual((self.ints(move), self.ints(typ)), ([M['struggle'], 6, 7], [0, 4, T['ghost']]))

    def test_pick_is_uniform_over_the_bound(self):
        bound = self.c.CONVERSION_TYPE_BOUND
        for n in range(1, 18):
            self.assertEqual(bound % n, 0, n)
        # 240 consecutive draws: draw % n; for n = 17, 240 = 14 * 17 + 2, so ranks 0 and 1 get 15 and the rest 14.
        want = {1: [240], 2: [120, 120], 3: [80, 80, 80], 4: [60, 60, 60, 60], 17: [15, 15] + [14] * 15}
        for n, counts_want in want.items():
            with self.subTest(n=n):
                mask = self.j.zeros((240, 17), self.j.bool_).at[:, :n].set(True)
                index, ok = self.c.pick(mask, self.j.arange(240))
                self.assertTrue(np.asarray(ok).all())
                counts = np.bincount(np.asarray(index), minlength=17)
                self.assertEqual(counts.tolist(), counts_want + [0] * (17 - n))
                self.assertEqual(self.ints(index[:n]), list(range(n)))
        # One whole cycle of 17 * 14 = 238 draws over 17 candidates: exactly 14 each.
        mask = self.j.ones((238, 17), self.j.bool_)
        index, _ = self.c.pick(mask, self.j.arange(238))
        self.assertEqual(np.bincount(np.asarray(index), minlength=17).tolist(), [14] * 17)
        index, ok = self.c.pick(self.a([[False, True, False, True]]), self.a([3]))
        self.assertEqual((self.ints(index), np.asarray(ok).tolist()), ([3], [True]))
        _, ok = self.c.pick(self.a([[False] * 4]), self.a([3]))
        self.assertFalse(bool(ok[0]))

    def test_conversion_type_stream_is_independent_of_caller_pick(self):
        """Assist samples the move (data/mods/gen4/moves.ts:65), then Conversion / Conversion 2 sample the type
        (data/mods/gen3/moves.ts:133, :157). With Assist's two Conversion candidates and two types, a shared draw
        would allow only (0,0) and (1,1); separate streams reach all four (g10_callers_copy.md 2.4)."""
        from gpu_engine import callers
        keys = self.jax.random.split(self.jax.random.PRNGKey(0), 64)
        assist = np.asarray(callers.caller_pick_chance(keys))
        typ = np.asarray(self.c.conversion_type_chance(keys))
        self.assertEqual(typ.shape, (64, 2))
        self.assertTrue(((typ >= 0) & (typ < 12252240)).all())
        self.assertEqual({(int(a) % 2, int(b) % 2) for a, b in zip(assist.ravel(), typ.ravel())},
                         {(0, 0), (0, 1), (1, 0), (1, 1)})

    def test_jit_matches_eager(self):
        t, c, j = self.t, self.c, self.j
        moves = self.a([[M['mimic'], M['thunderbolt'], M['ember'], M['tackle']]] * 2)
        pp = self.a([[9, 15, 25, 35]] * 2)
        types = self.a([[T['normal'], 0], [T['water'], T['ice']]])
        boosts = self.a([[0] * 7, [1] * 7])
        abil = self.ab(['flashfire', 'levitate'])

        def run(moves, pp, types, boosts, abil):
            r = c.mimic(t, moves[:, 0], moves, pp, j.full((2, 4), -1, j.int32), j.array([False, False]),
                        j.array([M['surf'], M['tackle']]), j.array([0, 0]), eligible=j.array([True, True]))
            back = c.mimic_revert(t, r.moves, r.pp, r.mimic_restore, eligible=j.array([True, True]))
            conv = c.conversion(t, j.array([M['conversion']] * 2), moves, types, j.array([1, 2]),
                                eligible=j.array([True, True]))
            conv2 = c.conversion2(t, j.array([M['conversion2']] * 2), types, j.array([M['thunderbolt'], 0]),
                                  j.array([T['electric'], 0]), j.array([2, 0]), eligible=j.array([True, True]))
            camo = c.camouflage(t, j.array([M['camouflage']] * 2), types, eligible=j.array([True, True]))
            swap = c.skill_swap(t, j.array([M['skillswap']] * 2), abil, abil[::-1], eligible=j.array([True, True]))
            psych = c.psych_up(t, j.array([M['psychup']] * 2), boosts, boosts[::-1], eligible=j.array([True, True]))
            return (r.moves, r.pp, r.success, back.moves, back.pp, conv.types, conv.success, conv2.types,
                    conv2.success, camo.types, swap.user_ability, swap.user_flash_fire_ends, psych)

        eager = run(moves, pp, types, boosts, abil)
        compiled = self.jax.jit(run)(moves, pp, types, boosts, abil)
        for x, y in zip(eager, compiled):
            self.assertTrue(bool(j.array_equal(x, y)))
        self.assertEqual(self.ints(eager[0])[0], [M['surf'], M['thunderbolt'], M['ember'], M['tackle']])
        self.assertEqual(self.ints(eager[2]), [True, False])  # the second user already knows Tackle
        self.assertEqual(self.ints(eager[3])[0], [M['mimic'], M['thunderbolt'], M['ember'], M['tackle']])
        # draw 2 over [electric, grass, dragon, ground] (Gen 3 names() order) is Dragon
        self.assertEqual(self.ints(eager[7]), [[T['dragon'], 0], [T['water'], T['ice']]])


if __name__ == '__main__':
    unittest.main()
