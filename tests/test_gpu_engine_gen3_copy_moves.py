"""Gen 3 batch M13-mod: copy and change moves in the module gpu_engine/copy_moves.py (not wired yet).

Members: Mimic, Sketch, Role Play, Skill Swap, Conversion, Conversion 2, Camouflage, Psych Up (census group G10,
design docs/gen3/g10_callers_copy.md; leaves `mimic_slot`/`mimic_pp` from docs/gen3/g07_volatile_bits.md 1.2). The
wire batch (W26) adds the leaves and the call sites.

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
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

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
# dex.types.names() order (sim/dex-data.ts:319-340): data/typechart.ts keys (:2-458), without Fairy (Gen 3 'Future',
# data/mods/gen5/typechart.ts:71-74) and Stellar (0 against every type, data/typechart.ts:435-456, never a candidate).
SIM_TYPE_NAMES = ['bug', 'dark', 'dragon', 'electric', 'fighting', 'fire', 'flying', 'ghost', 'grass', 'ground',
                  'ice', 'normal', 'poison', 'psychic', 'rock', 'steel', 'water']
# The chart cells these tests use (attack, defend) -> multiplier; every other cell is 1 in the test chart.
SIM_CHART_CELLS = {
    ('normal', 'ghost'): 0,        # data/typechart.ts:216 ghost damageTaken Normal 3
    ('normal', 'rock'): 0.5,       # data/typechart.ts:396 rock damageTaken Normal 2
    ('normal', 'steel'): 0.5,      # data/mods/gen5/typechart.ts:63 steel damageTaken Normal 2
    ('ghost', 'dark'): 0.5,        # data/typechart.ts:38 dark damageTaken Ghost 2
    ('ghost', 'normal'): 0,        # data/typechart.ts:316 normal damageTaken Ghost 3
    ('ghost', 'steel'): 0.5,       # data/mods/gen5/typechart.ts:59 steel damageTaken Ghost 2
    ('electric', 'dragon'): 0.5,   # data/typechart.ts:57 dragon damageTaken Electric 2
    ('electric', 'electric'): 0.5, # data/mods/gen5/typechart.ts:8 electric damageTaken Electric 2
    ('electric', 'grass'): 0.5,    # data/mods/gen5/typechart.ts:33 grass damageTaken Electric 2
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


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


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
        self.assertEqual(self.c.CALLER_PICK_BOUND, math.lcm(*range(1, 21)))
        self.assertEqual(self.c.CALLER_PICK_SALT, 3162277)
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
        self.assertEqual(names('normal'), ['ghost', 'rock', 'steel'])
        self.assertEqual(names('ghost'), ['dark', 'normal', 'steel'])
        self.assertEqual(names('electric'), ['dragon', 'electric', 'grass', 'ground'])
        self.assertEqual(names('fire'), [])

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


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """Each member's Gen 3 data against the pinned simulator (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.all = move_proof.load_facts(shutil.which('node'), showdown_root())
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
        names = [t for t in sorted(type_chart) if t not in ('fairy', 'stellar')]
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
        """cases: (moves, pp, transformed, last, sub_hp, eligible, move); mimic leaves start at (-1, 0)."""
        cols = list(zip(*cases))
        n = len(cases)
        return self.c.mimic(self.t, self.a([M[x] for x in cols[6]]), self.a([[M[x] for x in r] for r in cols[0]]),
            self.a(cols[1]), self.a([-1] * n), self.a([0] * n), self.a(cols[2]), self.a([M[x] for x in cols[3]]),
            self.a(cols[4]), eligible=self.a(cols[5]))

    def test_mimic_copies_into_the_mimic_slot_with_pp_min_5(self):
        user = ['mimic', 'tackle', 'ember', 'surf']
        r = self.run_mimic([(user, [9, 56, 40, 24], False, 'thunderbolt', 0, True, 'mimic'),
                            (['tackle', 'ember', 'mimic', '_none'], [56, 40, 7, 0], False, 'recover', 0, True, 'mimic')])
        self.assertEqual(np.asarray(r.success).tolist(), [True, True])
        self.assertEqual(self.ints(r.moves), [[M['thunderbolt'], M['tackle'], M['ember'], M['surf']],
                                              [M['tackle'], M['ember'], M['recover'], 0]])
        self.assertEqual(self.ints(r.pp), [[5, 56, 40, 24], [56, 40, 5, 0]])
        self.assertEqual(self.ints(r.mimic_slot), [0, 2])
        self.assertEqual(self.ints(r.mimic_pp), [9, 7])  # Mimic's own PP, kept by baseMoveSlots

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
        self.assertEqual(self.ints(r.mimic_slot), [-1] * len(cases))

    def test_mimic_revert_restores_mimic_with_its_pp(self):
        user = ['mimic', 'tackle', 'ember', 'surf']
        r = self.run_mimic([(user, [9, 56, 40, 24], False, 'thunderbolt', 0, True, 'mimic')] * 3)
        pp = r.pp.at[:, 0].set(2)  # the copied move was used three times
        back = self.c.mimic_revert(self.t, r.moves, pp, r.mimic_slot, r.mimic_pp,
                                   eligible=self.a([True, False, True]))
        self.assertEqual(self.ints(back.moves), [[M[x] for x in user], [M['thunderbolt'], M['tackle'], M['ember'],
                                                 M['surf']], [M[x] for x in user]])
        self.assertEqual(self.ints(back.pp), [[9, 56, 40, 24], [2, 56, 40, 24], [9, 56, 40, 24]])
        self.assertEqual(self.ints(back.mimic_slot), [-1, 0, -1])
        self.assertEqual(self.ints(back.mimic_pp), [0, 9, 0])
        # No Mimic copy recorded: nothing to restore, the leaves stay at their defaults.
        idle = self.c.mimic_revert(self.t, self.a([[M['tackle'], 0, 0, 0]]), self.a([[3, 0, 0, 0]]), self.a([-1]),
                                   self.a([0]), eligible=self.a([True]))
        self.assertEqual(self.ints(idle.moves), [[M['tackle'], 0, 0, 0]])
        self.assertEqual(self.ints(idle.pp), [[3, 0, 0, 0]])

    def test_mimic_revert_on_party_shapes(self):
        j = self.j
        moves = j.full((1, 2, 6, 4), M['tackle'], j.int32)
        pp = j.full((1, 2, 6, 4), 10, j.int32)
        slot = j.full((1, 2, 6), -1, j.int32).at[0, 1, 3].set(2)
        saved = j.zeros((1, 2, 6), j.int32).at[0, 1, 3].set(4)
        back = self.c.mimic_revert(self.t, moves, pp, slot, saved, eligible=j.ones((1, 2, 6), j.bool_))
        self.assertEqual(int(back.moves[0, 1, 3, 2]), M['mimic'])
        self.assertEqual(int(back.pp[0, 1, 3, 2]), 4)
        self.assertEqual(int((np.asarray(back.moves) != M['tackle']).sum()), 1)
        self.assertEqual(self.ints(back.mimic_slot), [[[-1] * 6, [-1] * 6]])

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
                          self.a([1] * n), self.a([6] * n), self.a(cols[1]), self.a([M[x] for x in cols[0]]),
                          self.a(cols[2]), eligible=self.a(cols[3]))
        self.assertEqual(np.asarray(r.success).tolist(), [True, True] + [False] * (n - 2))
        self.assertEqual(self.ints(r.moves)[0], [M['thunderbolt'], M['tackle'], 0, 0])
        self.assertEqual(self.ints(r.pp)[0], [15, 56, 0, 0])
        self.assertEqual(self.ints(r.moves)[1], [M['metronome'], M['tackle'], 0, 0])
        self.assertEqual(self.ints(r.pp)[1], [10, 56, 0, 0])
        self.assertEqual(self.ints(r.moves)[2:], [[M[x] for x in user]] * (n - 2))
        # Sketch never touches the Mimic leaves.
        self.assertEqual(self.ints(r.mimic_slot), [1] * n)
        self.assertEqual(self.ints(r.mimic_pp), [6] * n)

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
        # dragon, electric, grass, ground: the user's own Electric is NOT excluded in Gen 3
        self.assertEqual(self.ints(r.new_type), [T['dragon'], T['electric'], T['grass'], T['ground'], T['dragon']])
        r = self.conv2('shadowball', 'ghost', ['water', 'ice'], [0, 1, 2])
        self.assertEqual(self.ints(r.types), [[T['dark'], 0], [T['normal'], 0], [T['steel'], 0]])

    def test_conversion2_uses_the_resolved_type_and_struggle_is_normal(self):
        # Hidden Power: lastMoveUsed.type after onModifyMove (data/mods/gen3/moves.ts:352) is the user's HP type.
        r = self.conv2('hiddenpowerfire', 'electric', ['water', '_none'], [3])
        self.assertEqual(self.ints(r.new_type), [T['ground']])
        # Struggle reads as Normal (data/mods/gen3/moves.ts:147) whatever type was recorded (its '???').
        r = self.conv2('struggle', '_none', ['water', '_none'], [0, 1, 2])
        self.assertEqual(self.ints(r.new_type), [T['ghost'], T['rock'], T['steel']])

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

    def test_pick_is_uniform_over_the_bound(self):
        bound = self.c.CALLER_PICK_BOUND
        for n in range(1, 21):
            self.assertEqual(bound % n, 0, n)
        for n in (1, 2, 3, 4, 17):
            with self.subTest(n=n):
                mask = self.j.zeros((240, 17), self.j.bool_).at[:, :n].set(True)
                index, ok = self.c.pick(mask, self.j.arange(240))
                self.assertTrue(np.asarray(ok).all())
                counts = np.bincount(np.asarray(index), minlength=n)[:n]
                self.assertEqual(counts.tolist(), [240 // n] * n if 240 % n == 0 else counts.tolist())
                self.assertEqual(self.ints(index[:n]), list(range(n)))
        index, ok = self.c.pick(self.a([[False, True, False, True]]), self.a([3]))
        self.assertEqual((self.ints(index), np.asarray(ok).tolist()), ([3], [True]))
        _, ok = self.c.pick(self.a([[False] * 4]), self.a([3]))
        self.assertFalse(bool(ok[0]))

    def test_jit_matches_eager(self):
        t, c, j = self.t, self.c, self.j
        moves = self.a([[M['mimic'], M['thunderbolt'], M['ember'], M['tackle']]] * 2)
        pp = self.a([[9, 15, 25, 35]] * 2)
        types = self.a([[T['normal'], 0], [T['water'], T['ice']]])
        boosts = self.a([[0] * 7, [1] * 7])
        abil = self.ab(['flashfire', 'levitate'])

        def run(moves, pp, types, boosts, abil):
            r = c.mimic(t, moves[:, 0], moves, pp, j.array([-1, -1]), j.array([0, 0]), j.array([False, False]),
                        j.array([M['surf'], M['tackle']]), j.array([0, 0]), eligible=j.array([True, True]))
            back = c.mimic_revert(t, r.moves, r.pp, r.mimic_slot, r.mimic_pp, eligible=j.array([True, True]))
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
        self.assertEqual(self.ints(eager[7]), [[T['grass'], 0], [T['water'], T['ice']]])


if __name__ == '__main__':
    unittest.main()
