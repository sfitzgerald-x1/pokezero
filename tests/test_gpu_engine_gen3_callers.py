"""Gen 3 batch M12-mod: the caller module gpu_engine/callers.py (Metronome, Assist, Mirror Move, Nature Power).

Module only: nothing here runs the step (the wire batch W25 connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module constants against the simulator's numbers, written here as literals with
  their source lines (the eligibility flags of every move the callers can reach in these fixtures);
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts, and the
  Metronome candidate list against the simulator's own Gen 3 filter;
- behaviour: each pick's exact law, Mirror Move's fail rules, Nature Power's self-targeted accuracy roll, the
  unrolled caller chain (up to Metronome -> Assist -> Nature Power -> Swift), Pressure's slot and the record leaves.

Moves named `fixture*`, and the flags given to `curse` and `spikes` here, are test fixtures, not simulator claims;
only `curse` and `spikes`' membership of noMirror is taken from the simulator.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_MOVES = ('metronome', 'assist', 'mirrormove', 'naturepower')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', 'assist', 'curse', 'hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire', 'metronome', 'mirrormove',
         'naturepower', 'sleeptalk', 'spikes', 'struggle', 'swift', 'fixturea', 'fixtureb']
# Move nums (data/moves.ts: assist :609, curse :3270, hiddenpower :8635, hiddenpowerbug :8652, hiddenpowerfire :8727,
# metronome :11795, mirrormove :12038, naturepower :12609, sleeptalk :16871, spikes :17508, struggle :18219,
# swift :18639). The fixture moves get fixture nums above every Gen 3 num.
NUMS = {'assist': 274, 'curse': 174, 'hiddenpower': 237, 'hiddenpowerbug': 237, 'hiddenpowerfire': 237,
        'metronome': 118, 'mirrormove': 119, 'naturepower': 267, 'sleeptalk': 214, 'spikes': 191, 'struggle': 165,
        'swift': 129, 'fixturea': 1001, 'fixtureb': 1002}
# The Gen 3 Metronome candidate count of the pinned simulator, measured by a cluster run of SimulatorDataTests'
# diagnostic (simulator 336; the load_facts vocabulary 335, missing only 'hiddenpower').
METRONOME_COUNT = 336

# The simulator's Gen 3 view (Dex.forGen(3)) of each member and of the moves whose flags decide the chains.
SIMULATOR = {
    # data/moves.ts:11794-11820 (accuracy true :11796, pp 10 :11800, target self :11817, Normal :11818);
    # flags data/mods/gen4/moves.ts:861.
    'metronome': dict(accuracy=True, basePower=0, category='Status', type='Normal', pp=10, target='self',
                      flags={'noassist': 1, 'failcopycat': 1, 'nosleeptalk': 1, 'failmimic': 1}),
    # data/moves.ts:608-642 (accuracy true :610, pp 20 :615, target self :639); flags data/mods/gen3/moves.ts:25.
    'assist': dict(accuracy=True, basePower=0, category='Status', type='Normal', pp=20, target='self',
                   flags={'metronome': 1, 'noassist': 1, 'nosleeptalk': 1}),
    # data/moves.ts:12037-12060 (accuracy true :12039, pp 20 :12044, Flying :12057); data/mods/gen3/moves.ts:428-446
    # (flags :430, target self :445).
    'mirrormove': dict(accuracy=True, basePower=0, category='Status', type='Flying', pp=20, target='self',
                       flags={'metronome': 1, 'failencore': 1, 'nosleeptalk': 1, 'noassist': 1}),
    # data/moves.ts:12608-12636 (pp 20 :12615, Normal :12634); accuracy 95 data/mods/gen3/moves.ts:449; flags
    # data/mods/gen4/moves.ts:982; target self data/mods/gen5/moves.ts:603.
    'naturepower': dict(accuracy=95, basePower=0, category='Status', type='Normal', pp=20, target='self',
                        flags={'metronome': 1}),
    # data/moves.ts:18638-18650; Special there, Physical in the Gen 3 dex (Normal is not a special type,
    # data/mods/gen3/scripts.ts:4-14).
    'swift': dict(accuracy=True, basePower=60, category='Physical', type='Normal', pp=20, target='allAdjacentFoes',
                  flags={'protect': 1, 'mirror': 1, 'metronome': 1}),
    # flags data/mods/gen6/moves.ts:115 (accuracy true data/moves.ts:16872).
    'sleeptalk': dict(accuracy=True, flags={'nosleeptalk': 1, 'noassist': 1, 'failcopycat': 1}),
    # flags data/mods/gen3/moves.ts:613.
    'struggle': dict(flags={'contact': 1, 'protect': 1, 'noassist': 1, 'failencore': 1, 'failmimic': 1,
                            'nosketch': 1}),
    # data/moves.ts:8643 (no gen3-gen8 mod sets its flags; data/mods/gen7/moves.ts:376-379 clears isNonstandard).
    'hiddenpower': dict(flags={'protect': 1, 'mirror': 1, 'metronome': 1}),
    # data/moves.ts:8661.
    'hiddenpowerbug': dict(flags={'protect': 1, 'mirror': 1}),
    # data/moves.ts:8736.
    'hiddenpowerfire': dict(flags={'protect': 1, 'mirror': 1}),
}
FIXTURE_FLAGS = {'curse': {'metronome': 1}, 'spikes': {'metronome': 1},
                 'fixturea': {'protect': 1, 'mirror': 1, 'metronome': 1},
                 'fixtureb': {'protect': 1, 'mirror': 1, 'metronome': 1}}
# data/mods/gen3/moves.ts:433-435.
NO_MIRROR = ('assist', 'curse', 'doomdesire', 'focuspunch', 'futuresight', 'magiccoat', 'metronome', 'mimic',
             'mirrormove', 'naturepower', 'psychup', 'roleplay', 'sketch', 'sleeptalk', 'spikes', 'spitup', 'taunt',
             'teeterdance', 'transform')
NATURE_POWER_ACCURACY = 95      # data/mods/gen3/moves.ts:449
# docs/gen3/g01_multi_hit.md section 3.3.
CALLER_PICK_SALT = 3162277
CALLER_PICK_BOUND = 232792560
METRONOME_SALT = 3316624
OTHER_SALTS = (271828, 1618033, 1414213, 314159, 982451653, 1732050, 2236067, 2449489, 2645751, 2828427, 3464101,
               3605551, 3741657, 3872983, 4123105, 4242640, 4358898)
# Metronome candidates of the fixture vocabulary in the simulator's draw order, num ascending
# (data/mods/gen4/moves.ts:872): mirrormove 119, swift 129, curse 174, spikes 191, hiddenpower 237 (ONE candidate for
# the whole family), naturepower 267, assist 274, fixturea 1001, fixtureb 1002.
FIXTURE_METRONOME = ['mirrormove', 'swift', 'curse', 'spikes', 'hiddenpower', 'naturepower', 'assist', 'fixturea',
                     'fixtureb']
FIXTURE_ASSIST = ['curse', 'hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire', 'naturepower', 'spikes', 'swift',
                  'fixturea', 'fixtureb']
HP = FIXTURE_METRONOME.index('hiddenpower')     # the draw that picks Hidden Power in the fixture table (4)

# The simulator's own Gen 3 Metronome list: the filter of data/mods/gen4/moves.ts:863-869, then its sort by num (:872),
# so `order` is the draw order. `nums` maps every gen <= 3 id to its num (the typed Hidden Powers all have the id
# 'hiddenpower', sim/dex-moves.ts:479). `hp` is each Hidden Power entry as getByID gives it.
METRONOME_SCRIPT = r"""
const {Dex} = require(process.argv[1] + '/dist/sim');
const gen3 = Dex.forGen(3);
const pool = gen3.moves.all().filter(m => (!m.isNonstandard || m.isNonstandard === 'Unobtainable') &&
  m.flags['metronome']);
pool.sort((a, b) => a.num - b.num);
const nums = {};
for (const m of gen3.moves.all()) if (m.exists && m.gen <= 3) nums[m.id] = m.num;
const hp = {};
for (const id of ['hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire']) {
  const m = gen3.moves.getByID(id);
  hp[id] = {id: m.id, num: m.num, type: m.type, flags: m.flags};
}
const collapsed = gen3.moves.all().filter(m => m.id === 'hiddenpower').length;
console.log(JSON.stringify({order: pool.map(m => m.id), nums, hp, collapsed}));
"""


def flags_of(name):
    if name in SIMULATOR:
        return dict(SIMULATOR[name]['flags'])
    return dict(FIXTURE_FLAGS.get(name, {}))


def metadata(moves, flags=None, nums=None):
    flags = flags or {}
    nums = NUMS if nums is None else nums
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10,
                          accuracy=True, priority=0, flags=flags.get(name, flags_of(name)), num=nums.get(name))
                     for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'hustle'], items=['_none'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def ix(name):
    return MOVES.index(name)


def tx(name):
    return TYPES.index(name)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import callers
        cls.c = callers
        cls.t = callers.from_metadata(metadata(MOVES))

    def test_names_and_constants(self):
        c = self.c
        self.assertEqual((c.METRONOME, c.ASSIST, c.MIRROR_MOVE, c.NATURE_POWER, c.SWIFT), BATCH_MOVES + ('swift',))
        self.assertEqual(c.NATURE_POWER_ACCURACY, NATURE_POWER_ACCURACY)
        self.assertEqual(c.NATURE_POWER_CALLEE, 'swift')                     # data/mods/gen3/moves.ts:451
        self.assertEqual(tuple(c.NO_MIRROR), NO_MIRROR)
        self.assertEqual(len(NO_MIRROR), 19)
        self.assertEqual(c.ASSIST_MAX_CANDIDATES, 20)                        # 5 other members x 4 slots
        self.assertEqual(c.MAX_CALL_DEPTH, 3)

    def test_stream_allocation(self):
        """g01_multi_hit.md 3.3: caller_pick salt 3162277, bound lcm(1..20); metronome salt 3316624."""
        c = self.c
        self.assertEqual(c.CALLER_PICK_SALT, CALLER_PICK_SALT)
        self.assertEqual(c.CALLER_PICK_BOUND, CALLER_PICK_BOUND)
        self.assertEqual(int(np.lcm.reduce(np.arange(1, 21, dtype=np.int64))), CALLER_PICK_BOUND)
        for n in range(1, 21):
            self.assertEqual(CALLER_PICK_BOUND % n, 0, n)
        self.assertLess(CALLER_PICK_BOUND, 2 ** 31)
        self.assertEqual(c.METRONOME_SALT, METRONOME_SALT)
        for salt in (CALLER_PICK_SALT, METRONOME_SALT):
            self.assertNotIn(salt, OTHER_SALTS)
        self.assertNotEqual(CALLER_PICK_SALT, METRONOME_SALT)

    def test_kind_row(self):
        want = {'metronome': self.c.KIND_METRONOME, 'assist': self.c.KIND_ASSIST,
                'mirrormove': self.c.KIND_MIRROR_MOVE, 'naturepower': self.c.KIND_NATURE_POWER}
        self.assertEqual(np.asarray(self.t.kind).tolist(), [want.get(n, 0) for n in MOVES])
        self.assertEqual(len(set(want.values()) | {0}), 5)

    def test_metronome_rows(self):
        """Candidates: a real move with flags.metronome, in num order. Metronome itself (gen4 :861), Sleep Talk (gen6
        :115) and Struggle (gen3 :613) have none; Assist, Mirror Move, Nature Power, Swift and the base Hidden Power do.
        The typed Hidden Powers (data/moves.ts:8661, :8736) are not candidates of their own: their rank is Hidden
        Power's, so a proof inverts a pick that resolved to a user's typed id."""
        names = [MOVES[i] for i in np.asarray(self.t.metronome_moves).tolist()]
        self.assertEqual(names, FIXTURE_METRONOME)
        self.assertEqual(int(self.t.metronome_count), len(FIXTURE_METRONOME))
        self.assertEqual(self.c.metronome_bound(self.t), len(FIXTURE_METRONOME))
        rank = np.asarray(self.t.metronome_rank).tolist()
        want = [HP if n.startswith('hiddenpower') else FIXTURE_METRONOME.index(n) if n in FIXTURE_METRONOME else -1
                for n in MOVES]
        self.assertEqual(rank, want)
        for name in ('metronome', 'sleeptalk', 'struggle', '_none'):
            self.assertEqual(rank[ix(name)], -1, name)
        for name in ('hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire'):
            self.assertEqual(rank[ix(name)], HP, name)
        self.assertEqual(names.count('hiddenpower'), 1)
        self.assertNotIn('hiddenpowerbug', names)
        self.assertNotIn('hiddenpowerfire', names)

    def test_hidden_power_rows(self):
        """hidden_power marks the family; hidden_power_by_type gives each type's typed id ('_none' -> Dark,
        data/mods/gen3/moves.ts:352: the fixture has no hiddenpowerdark, so the canonical id; likewise a type with no
        typed id in the vocabulary)."""
        self.assertEqual(np.asarray(self.t.hidden_power).tolist(), [n.startswith('hiddenpower') for n in MOVES])
        by_type = np.asarray(self.t.hidden_power_by_type).tolist()
        self.assertEqual(len(by_type), len(TYPES))
        want = [ix('hiddenpower' + t) if 'hiddenpower' + t in MOVES else ix('hiddenpower') for t in TYPES]
        self.assertEqual(by_type, want)
        self.assertEqual(by_type[tx('bug')], ix('hiddenpowerbug'))
        self.assertEqual(by_type[tx('fire')], ix('hiddenpowerfire'))
        self.assertEqual(by_type[tx('water')], ix('hiddenpower'))
        self.assertEqual(by_type[tx('_none')], ix('hiddenpower'))

    def test_hidden_power_is_one_candidate_whatever_the_rows_say(self):
        """sim/dex-moves.ts:479 gives every typed Hidden Power the id 'hiddenpower', so a loader keyed by id can hold a
        placeholder's flags under 'hiddenpower' (the load_facts vocabulary does). The module takes the candidate from
        the base Hidden Power's simulator facts, so: (a) a 'hiddenpower' row without flags.metronome, (b) typed rows
        wrongly flagged, and (c) a vocabulary with typed ids but no base id all give exactly ONE candidate at num 237."""
        c = self.c
        placeholder = {'hiddenpower': {'protect': 1, 'mirror': 1}}
        flagged = {'hiddenpowerbug': {'protect': 1, 'mirror': 1, 'metronome': 1},
                   'hiddenpowerfire': {'protect': 1, 'mirror': 1, 'metronome': 1}}
        for flags in (placeholder, flagged):
            t = c.from_metadata(metadata(MOVES, flags), metronome_count=len(FIXTURE_METRONOME))
            self.assertEqual([MOVES[i] for i in np.asarray(t.metronome_moves).tolist()], FIXTURE_METRONOME)
        typed_only = [m for m in MOVES if m != 'hiddenpower']
        t = c.from_metadata(metadata(typed_only), metronome_count=len(FIXTURE_METRONOME))
        names = [typed_only[i] for i in np.asarray(t.metronome_moves).tolist()]
        self.assertEqual(names, [('hiddenpowerbug' if n == 'hiddenpower' else n) for n in FIXTURE_METRONOME])
        family = np.asarray(t.family).tolist()
        self.assertEqual(family[typed_only.index('hiddenpowerfire')], typed_only.index('hiddenpowerbug'))
        move, ok = c.metronome_pick(t, np.asarray([HP, HP]), np.asarray([tx('fire'), tx('bug')]))
        self.assertEqual([typed_only[i] for i in np.asarray(move).tolist()], ['hiddenpowerfire', 'hiddenpowerbug'])
        self.assertTrue(np.asarray(ok).all())

    def test_assist_rows(self):
        """Callable: a real move without flags.noassist. Nature Power has none in Gen 3 (gen4 :982)."""
        got = np.asarray(self.t.assist_callable).tolist()
        self.assertEqual(got, [n in FIXTURE_ASSIST for n in MOVES])
        for name in ('metronome', 'assist', 'mirrormove', 'sleeptalk', 'struggle', '_none'):
            self.assertFalse(got[ix(name)], name)
        self.assertTrue(got[ix('naturepower')])

    def test_no_mirror_row(self):
        self.assertEqual(np.asarray(self.t.no_mirror).tolist(), [n in NO_MIRROR for n in MOVES])
        for name in BATCH_MOVES:
            self.assertIn(name, NO_MIRROR)

    def test_family_and_swift(self):
        family = np.asarray(self.t.family).tolist()
        self.assertEqual(family[ix('hiddenpowerbug')], ix('hiddenpower'))   # sim/pokemon.ts:1639
        self.assertEqual(family[ix('hiddenpower')], ix('hiddenpower'))
        self.assertEqual([f for i, f in enumerate(family) if not MOVES[i].startswith('hiddenpower')],
                         [i for i, n in enumerate(MOVES) if not n.startswith('hiddenpower')])
        self.assertEqual(int(self.t.swift), ix('swift'))

    def test_call_depth_is_three(self):
        """Metronome -> Assist -> Nature Power -> Swift with the Gen 3 flags above (not one level)."""
        c = self.c
        kinds = {n: c.CALLER_KINDS[n] for n in BATCH_MOVES}
        depth = c.max_call_depth(MOVES, kinds, set(FIXTURE_METRONOME), set(FIXTURE_ASSIST), set(NO_MIRROR))
        self.assertEqual(depth, 3)

    def test_refusals(self):
        c = self.c
        with self.assertRaisesRegex(ValueError, 'METRONOME_COUNT'):
            c.from_metadata(metadata(MOVES), metronome_count=len(FIXTURE_METRONOME) + 1)
        c.from_metadata(metadata(MOVES), metronome_count=len(FIXTURE_METRONOME))
        with self.assertRaisesRegex(ValueError, 'NATURE_POWER_CALLEE'):
            c.from_metadata(metadata([m for m in MOVES if m != 'swift']))
        cyclic = dict(metronome={'metronome': 1, 'noassist': 1})
        with self.assertRaisesRegex(ValueError, 'CALLER_CYCLE'):
            c.from_metadata(metadata(MOVES, cyclic))
        with self.assertRaisesRegex(ValueError, 'CALLER_CYCLE'):
            c.from_metadata(metadata(MOVES, dict(assist={'metronome': 1})))
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            md = metadata(MOVES)
            md['moves'] = md['moves'][:-1]
            c.from_metadata(md)

    def test_order_sources_and_refusals(self):
        """The draw order is num order (data/mods/gen4/moves.ts:872): from the rows' nums or the simulator's list."""
        c = self.c
        no_nums = metadata(MOVES, nums={})
        with self.assertRaisesRegex(ValueError, 'METRONOME_ORDER'):
            c.from_metadata(no_nums)
        t = c.from_metadata(no_nums, metronome_order=FIXTURE_METRONOME)
        self.assertEqual(np.asarray(t.metronome_moves).tolist(), [ix(n) for n in FIXTURE_METRONOME])
        # Any hiddenpower* id in the given order stands for the one Hidden Power candidate.
        alias = ['hiddenpowerfire' if n == 'hiddenpower' else n for n in FIXTURE_METRONOME]
        t = c.from_metadata(no_nums, metronome_order=alias)
        self.assertEqual(np.asarray(t.metronome_moves).tolist(), [ix(n) for n in FIXTURE_METRONOME])
        for bad in (FIXTURE_METRONOME[:-1], FIXTURE_METRONOME + ['fixtureb'], FIXTURE_METRONOME[:-1] + ['metronome']):
            with self.assertRaisesRegex(ValueError, 'METRONOME_ORDER'):
                c.from_metadata(no_nums, metronome_order=bad)
        with self.assertRaisesRegex(ValueError, 'METRONOME_ORDER'):
            c.from_metadata(metadata(MOVES, nums=dict(NUMS, fixtureb=NUMS['fixturea'])))
        # Hidden Power needs no row num: HIDDEN_POWER_NUM (data/moves.ts:8635).
        self.assertEqual(c.HIDDEN_POWER_NUM, 237)
        t = c.from_metadata(metadata(MOVES, nums={k: v for k, v in NUMS.items() if not k.startswith('hiddenpower')}))
        self.assertEqual(np.asarray(t.metronome_moves).tolist(), [ix(n) for n in FIXTURE_METRONOME])
        # Typed ids without vocabulary types cannot be resolved per user.
        md = metadata(MOVES)
        del md['vocabulary']['types']
        with self.assertRaisesRegex(ValueError, 'HIDDEN_POWER_TYPES'):
            c.from_metadata(md)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import callers
        named = callers.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = callers.from_metadata(metadata(renamed, {f'unknown{i}': flags_of(m)
                                                        for i, m in enumerate(MOVES) if m in BATCH_MOVES},
                                               dict(NUMS, **{f'unknown{i}': NUMS[m]
                                                             for i, m in enumerate(MOVES) if m in BATCH_MOVES})))
        members = {ix(m) for m in BATCH_MOVES}
        allowed = {'kind': members, 'no_mirror': members}
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            self.assertEqual(rows, allowed.get(field, set()), field)
        self.assertFalse(np.asarray(other.kind).any())                   # unknown names are not callers


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import callers, move_proof
        cls.c = callers
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.moves = ['_none'] + sorted(cls.facts)
        out = subprocess.run([shutil.which('node'), '-e', METRONOME_SCRIPT, str(showdown_root())], check=True,
                             capture_output=True, text=True, timeout=600)
        sim = json.loads(out.stdout)
        cls.simulator_order = sim['order']                    # the simulator's draw order (num ascending)
        cls.simulator_metronome = sorted(sim['order'])
        cls.nums, cls.hp, cls.collapsed = sim['nums'], sim['hp'], sim['collapsed']
        # Rows carry the simulator's num, so the module derives the order itself (no metronome_order given).
        rows = [None] + [dict(id=n, flags=cls.facts[n]['flags'], num=cls.nums.get(n)) for n in cls.moves[1:]]
        cls.md = {'vocabulary': dict(moves=cls.moves, types=TYPES), 'moves': rows}
        try:
            cls.all = callers.from_metadata(cls.md, metronome_count=len(cls.simulator_metronome))
        except ValueError as error:
            # Diagnostic only: name the moves behind a count mismatch (the two lists come from different filters:
            # load_facts keeps exists && gen <= 3, the simulator's Metronome keeps !isNonstandard || Unobtainable).
            sim = cls.simulator_metronome
            vocab = [n for n in cls.moves[1:] if (cls.facts[n]['flags'] or {}).get('metronome')]
            raise ValueError(f'{error}; simulator only {sorted(set(sim) - set(vocab))}; vocabulary only '
                             f'{sorted(set(vocab) - set(sim))}; simulator duplicates '
                             f'{sorted({n for n in sim if sim.count(n) > 1})}') from error

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            if move.startswith('hiddenpower'):
                continue        # load_facts keys by m.id, which folds them (test_hidden_power_entries)
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)

    def test_hidden_power_entries(self):
        """Every typed Hidden Power has the id 'hiddenpower' (sim/dex-moves.ts:479), num 237 and no metronome flag; only
        the base entry has flags.metronome (data/moves.ts:8643). So load_facts holds ONE 'hiddenpower' key, and the
        simulator's Metronome list holds 'hiddenpower' once."""
        self.assertGreater(self.collapsed, 1)
        for move in ('hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire'):
            with self.subTest(move=move):
                self.assertEqual(self.hp[move]['id'], 'hiddenpower')
                self.assertEqual(self.hp[move]['num'], 237)
                self.assertEqual(self.hp[move]['flags'], SIMULATOR[move]['flags'])
        self.assertEqual((self.hp['hiddenpowerbug']['type'], self.hp['hiddenpowerfire']['type']), ('Bug', 'Fire'))
        self.assertEqual(self.c.HIDDEN_POWER_NUM, self.hp['hiddenpower']['num'])
        self.assertIn('hiddenpower', self.facts)
        self.assertNotIn('hiddenpowerbug', self.facts)
        self.assertEqual(self.simulator_order.count('hiddenpower'), 1)
        self.assertFalse([n for n in self.simulator_order if n.startswith('hiddenpower') and n != 'hiddenpower'])

    def test_handlers(self):
        """Each caller acts in onHit; the base onTryHit of Mirror Move and Nature Power is removed in Gen 3."""
        for move in BATCH_MOVES:
            with self.subTest(move=move):
                fns = self.facts[move]['fns']['move']
                self.assertIn('onHit', fns)
                self.assertNotIn('onTryHit', fns)

    def test_metronome_candidates_equal_the_simulator_filter(self):
        """data/mods/gen4/moves.ts:863-872 run by the simulator itself, against the table built from load_facts: the
        same 336 moves in the same (num) order, so every draw picks the simulator's move."""
        got = [self.moves[i] for i in np.asarray(self.all.metronome_moves).tolist()]
        self.assertEqual(got, self.simulator_order)
        self.assertEqual(sorted(got), self.simulator_metronome)
        self.assertEqual(len(self.simulator_order), METRONOME_COUNT)
        self.assertEqual(int(self.all.metronome_count), METRONOME_COUNT)
        self.assertEqual(self.c.metronome_bound(self.all), METRONOME_COUNT)
        self.c.from_metadata(self.md, metronome_count=METRONOME_COUNT)
        # The simulator's own list given as the order builds the same table.
        again = self.c.from_metadata(self.md, metronome_count=METRONOME_COUNT, metronome_order=self.simulator_order)
        self.assertEqual(np.asarray(again.metronome_moves).tolist(), np.asarray(self.all.metronome_moves).tolist())
        for move in ('assist', 'mirrormove', 'naturepower'):
            self.assertIn(move, self.simulator_metronome)
        for move in ('metronome', 'sleeptalk', 'struggle'):
            self.assertNotIn(move, self.simulator_metronome)

    def test_three_literal_positions(self):
        """Draw d picks the candidate of num-rank d % 336. Pound (num 1, data/moves.ts:13652, flags.metronome :13659),
        Karate Chop (num 2, :9880, flags :9888; isNonstandard cleared by data/mods/gen7/moves.ts:492-494) and Psycho
        Boost (num 354, the last Gen 3 num, :14161, flags :14168; cleared by data/mods/gen7/moves.ts:723-725) sit at
        positions 0, 1 and 335."""
        import jax.numpy as j
        order = self.simulator_order
        self.assertEqual((order[0], order[1], order[METRONOME_COUNT - 1]), ('pound', 'karatechop', 'psychoboost'))
        draws = [0, 1, METRONOME_COUNT - 1, METRONOME_COUNT, METRONOME_COUNT + 1]
        move, ok = self.c.metronome_pick(self.all, j.asarray(draws, j.int32), j.zeros(len(draws), j.int32))
        self.assertEqual([self.moves[i] for i in np.asarray(move).tolist()],
                         ['pound', 'karatechop', 'psychoboost', 'pound', 'karatechop'])
        self.assertTrue(np.asarray(ok).all())
        # Hidden Power sits between the candidates of lower and higher num.
        h = order.index('hiddenpower')
        self.assertLess(self.nums[order[h - 1]], 237)
        self.assertGreater(self.nums[order[h + 1]], 237)
        move, _ = self.c.metronome_pick(self.all, j.asarray([h], j.int32), j.asarray([tx('fire')], j.int32))
        # This vocabulary (load_facts) has no typed ids, so the user's Hidden Power is the 'hiddenpower' id itself.
        self.assertEqual(self.moves[int(np.asarray(move)[0])], 'hiddenpower')

    def test_assist_and_mirror_rows_over_the_whole_gen3_move_list(self):
        got = np.asarray(self.all.assist_callable).tolist()
        self.assertEqual(got, [n != '_none' and not self.facts[n]['flags'].get('noassist') for n in self.moves])
        self.assertEqual(np.asarray(self.all.no_mirror).tolist(), [n in NO_MIRROR for n in self.moves])
        for move in NO_MIRROR:
            self.assertIn(move, self.facts)                                # every noMirror id is a Gen 3 move

    def test_chain_depth_over_the_whole_gen3_move_list(self):
        c = self.c
        kinds = {n: c.CALLER_KINDS[n] for n in BATCH_MOVES}
        metronome = set(self.simulator_metronome)
        assist = {n for n in self.moves[1:] if not self.facts[n]['flags'].get('noassist')}
        self.assertEqual(c.max_call_depth(self.moves, kinds, metronome, assist, set(NO_MIRROR)), 3)


def lane(**over):
    base = dict(move='fixtureb', met=0, pick=0, party=[[0] * 4 for _ in range(6)], user=0, last=0, attacker=-1,
                foe_last=[0] * 6, foe_moves=[[0] * 4 for _ in range(6)], np_hit=True, hp=0)
    base.update(over)
    return base


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The module's lane functions, one lane per case."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import callers, mechanics
        cls.j, cls.c, cls.m = j, callers, mechanics
        cls.t = callers.from_metadata(metadata(MOVES))

    def arr(self, values, dtype=None):
        return self.j.asarray(values, dtype or self.j.int32)

    def mv(self, *names):
        return self.arr([ix(n) for n in names])

    def party(self, *members):
        out = [[0] * 4 for _ in range(6)]
        for i, names in enumerate(members):
            out[i] = [ix(n) if n else 0 for n in names] + [0] * (4 - len(names))
        return out

    def run_lanes(self, lanes):
        a = self.arr
        return self.c.resolve(
            self.t, a([ix(x['move']) for x in lanes]), metronome_draw=a([x['met'] for x in lanes]),
            caller_pick_draw=a([x['pick'] for x in lanes]), ordered_party_moves=a([x['party'] for x in lanes]),
            user_position=a([x['user'] for x in lanes]), last_attacked_move=a([x['last'] for x in lanes]),
            last_attacker=a([x['attacker'] for x in lanes]), foe_last_move=a([x['foe_last'] for x in lanes]),
            foe_moves=a([x['foe_moves'] for x in lanes]), nature_power_hit=a([x['np_hit'] for x in lanes], bool),
            hp_type=a([x['hp'] for x in lanes]))

    # ---- Metronome
    def test_metronome_exact_law(self):
        """Each candidate exactly once over one period of the bound, in num order; the draw wraps modulo N. Hidden
        Power resolves to the user's own typed id (here a Fire Hidden Power user)."""
        n = len(FIXTURE_METRONOME)
        move, ok = self.c.metronome_pick(self.t, self.arr(list(range(2 * n))), self.arr([tx('fire')] * (2 * n)))
        names = [MOVES[i] for i in np.asarray(move).tolist()]
        resolved = ['hiddenpowerfire' if x == 'hiddenpower' else x for x in FIXTURE_METRONOME]
        self.assertEqual(names, resolved * 2)
        self.assertTrue(np.asarray(ok).all())
        rank = np.asarray(self.t.metronome_rank)
        self.assertEqual(rank[np.asarray(move)].tolist(), list(range(n)) * 2)  # the proof mapping inverts the pick
        # Three literal positions of the fixture order: draw 0 Mirror Move (num 119), 4 Hidden Power (237), 8 fixtureb.
        move, _ = self.c.metronome_pick(self.t, self.arr([0, 4, 8]), self.arr([tx('bug')] * 3))
        self.assertEqual(np.asarray(move).tolist(), [ix('mirrormove'), ix('hiddenpowerbug'), ix('fixtureb')])

    def test_metronome_hidden_power_resolves_per_user(self):
        """Two users draw Hidden Power: each gets its own typed id (useMove('hiddenpower', user) reads the user's hpType,
        data/mods/gen3/moves.ts:351-354). A user with no typed id in the vocabulary, or type 0 ('Dark' default, :352,
        no hiddenpowerdark here), gets the canonical id; the step resolves its type and power from the user's
        hidden_power_type/power either way (variable_moves.py:40-43)."""
        move, ok = self.c.metronome_pick(self.t, self.arr([HP, HP, HP, HP + len(FIXTURE_METRONOME), HP]),
                                         self.arr([tx('bug'), tx('fire'), tx('water'), tx('fire'), 0]))
        self.assertEqual([MOVES[i] for i in np.asarray(move).tolist()],
                         ['hiddenpowerbug', 'hiddenpowerfire', 'hiddenpower', 'hiddenpowerfire', 'hiddenpower'])
        self.assertTrue(np.asarray(ok).all())
        # Non-Hidden-Power picks ignore hp_type.
        move, _ = self.c.metronome_pick(self.t, self.arr([0, 0]), self.arr([tx('bug'), tx('fire')]))
        self.assertEqual(np.asarray(move).tolist(), [ix('mirrormove')] * 2)

    def test_metronome_with_no_candidates_fails(self):
        # Every move keeps its flags except `metronome`. The simulator's noassist on Assist, Metronome and Mirror Move
        # (data/mods/gen3/moves.ts:25, data/mods/gen4/moves.ts:861, data/mods/gen3/moves.ts:430) stays, so the caller
        # graph stays acyclic (empty flags would let Assist call itself: CALLER_CYCLE). The Hidden Power ids are left
        # out: the module makes Hidden Power a candidate from the base entry's simulator facts, not from row flags.
        moves = [m for m in MOVES if not m.startswith('hiddenpower')]
        md = metadata(moves, {n: {k: v for k, v in flags_of(n).items() if k != 'metronome'} for n in moves[1:]})
        t = self.c.from_metadata(md)
        self.assertEqual(int(t.metronome_count), 0)
        self.assertEqual(self.c.metronome_bound(t), 1)
        _, ok = self.c.metronome_pick(t, self.arr([0, 5]), self.arr([0, 0]))
        self.assertEqual(np.asarray(ok).tolist(), [False, False])

    # ---- Assist
    def test_assist_candidates_exclude_user_noassist_and_empty(self):
        party = self.party(['fixturea', 'swift'], ['metronome', 'naturepower', 'fixturea'], [], ['struggle', 'curse'],
                           [None, 'sleeptalk'], ['hiddenpowerbug'])
        got = np.asarray(self.c.assist_candidates(self.t, self.arr([party]), self.arr([0])))[0]
        want = np.zeros((6, 4), bool)
        want[1, 1] = want[1, 2] = True          # naturepower, fixturea (metronome is noassist)
        want[3, 1] = True                       # curse (struggle is noassist)
        want[5, 0] = True                       # hiddenpowerbug
        self.assertTrue(np.array_equal(got, want))
        # The user's own slots join when another member is the user.
        got = np.asarray(self.c.assist_candidates(self.t, self.arr([party]), self.arr([1])))[0]
        self.assertTrue(got[0, 0] and got[0, 1] and not got[1].any())

    def test_assist_exact_law_with_duplicates(self):
        """sample() over the candidate list, duplicates counted: fixturea twice, swift once -> 2/3 and 1/3."""
        party = self.party(['assist'], ['fixturea'], ['fixturea', 'swift'])
        draws = list(range(6))
        move, ok = self.c.assist_pick(self.t, self.arr([party] * 6), self.arr([0] * 6), self.arr(draws),
                                      self.arr([0] * 6))
        names = [MOVES[i] for i in np.asarray(move).tolist()]
        self.assertEqual(names, ['fixturea', 'fixturea', 'swift'] * 2)
        self.assertTrue(np.asarray(ok).all())

    def test_assist_hidden_power_is_the_users_own(self):
        """Teammates hold Hidden Power Bug and Hidden Power Fire. To the simulator both slots are 'hiddenpower'
        (sim/pokemon.ts:376-381, sim/dex-moves.ts:479), each one candidate (data/mods/gen4/moves.ts:52-61), and the
        call takes the Assist USER's hpType (data/mods/gen3/moves.ts:351-354): every Hidden Power pick is the user's
        own typed id, with the 2-of-3 weight of two slots."""
        party = self.party(['assist'], ['hiddenpowerbug'], ['hiddenpowerfire', 'swift'])
        draws = [0, 1, 2] * 2
        hp = [tx('fire')] * 3 + [tx('bug')] * 3
        move, ok = self.c.assist_pick(self.t, self.arr([party] * 6), self.arr([0] * 6), self.arr(draws), self.arr(hp))
        self.assertEqual([MOVES[i] for i in np.asarray(move).tolist()],
                         ['hiddenpowerfire', 'hiddenpowerfire', 'swift', 'hiddenpowerbug', 'hiddenpowerbug', 'swift'])
        self.assertTrue(np.asarray(ok).all())

    def test_assist_twenty_candidates_uniform_over_the_bound(self):
        """Five other members x four callable slots = 20; every residue class of the bound has the same size."""
        party = self.party(['assist'], *([['fixturea', 'fixtureb', 'swift', 'curse']] * 5))
        draws = list(range(40)) + [CALLER_PICK_BOUND - 1]
        move, ok = self.c.assist_pick(self.t, self.arr([party] * len(draws)), self.arr([0] * len(draws)),
                                      self.arr(draws), self.arr([0] * len(draws)))
        cycle = ['fixturea', 'fixtureb', 'swift', 'curse'] * 5
        names = [MOVES[i] for i in np.asarray(move).tolist()]
        self.assertEqual(names[:40], cycle * 2)
        self.assertEqual(names[40], cycle[(CALLER_PICK_BOUND - 1) % 20])
        self.assertTrue(np.asarray(ok).all())

    def test_assist_without_candidates_fails(self):
        party = self.party(['assist', 'fixturea'], ['metronome', 'sleeptalk'], ['mirrormove'])
        _, ok = self.c.assist_pick(self.t, self.arr([party]), self.arr([0]), self.arr([7]), self.arr([0]))
        self.assertEqual(np.asarray(ok).tolist(), [False])

    def test_assist_follows_party_order_not_roster_order(self):
        """data/mods/gen4/moves.ts:49-62 walks side.pokemon, and every switch-in swaps the incoming and outgoing
        members' positions in it (sim/battle-actions.ts:145-153). The same physical roster in different party orders
        therefore picks different moves for the same draw. Roster (physical order): 0 fixtureb, 1 fixturea, 2 swift,
        3 curse.
        - order A, identity (user = physical 0 at position 0): candidates fixturea, swift, curse;
        - order B, [0, 3, 1, 2, 4, 5] (user at position 0): candidates curse, fixturea, swift;
        - order C, [2, 1, 0, 3, 4, 5]: physical 2 switched in for physical 0, which Showdown swaps into positions 0 and 2
          (:151-153); the user (physical 2) is at position 0, candidates fixturea, fixtureb, curse. Read in raw roster
          order with the user's physical index 2, the same draw 1 would pick fixturea instead of fixtureb."""
        c = self.c
        roster = self.party(['fixtureb'], ['fixturea'], ['swift'], ['curse'])
        ident, b_order, c_order = [0, 1, 2, 3, 4, 5], [0, 3, 1, 2, 4, 5], [2, 1, 0, 3, 4, 5]
        orders = [ident, b_order, ident, b_order, c_order]
        draws = [0, 0, 1, 1, 1]
        ordered = c.party_order_moves(self.arr([roster] * len(orders)), self.arr(orders))
        got = np.asarray(ordered)
        self.assertEqual(got[1].tolist(), [roster[i] for i in b_order])            # the gather is party_order[k]
        self.assertEqual(got[4].tolist(), [roster[i] for i in c_order])
        move, ok = c.assist_pick(self.t, ordered, self.arr([0] * len(orders)), self.arr(draws),
                                 self.arr([0] * len(orders)))
        self.assertEqual([MOVES[i] for i in np.asarray(move).tolist()],
                         ['fixturea', 'curse', 'swift', 'fixturea', 'fixtureb'])
        self.assertTrue(np.asarray(ok).all())
        # The same draw with the raw roster order and the physical user index picks a different move (the old contract).
        raw, _ = c.assist_pick(self.t, self.arr([roster]), self.arr([2]), self.arr([1]), self.arr([0]))
        self.assertEqual(MOVES[int(np.asarray(raw)[0])], 'fixturea')
        # Through resolve: Assist with the ordered party.
        out = self.run_lanes([lane(move='assist', party=got[i].tolist(), pick=draws[i]) for i in range(len(orders))])
        self.assertEqual([MOVES[i] for i in np.asarray(out.move).tolist()],
                         ['fixturea', 'curse', 'swift', 'fixturea', 'fixtureb'])

    # ---- Mirror Move
    def mirror(self, cases, hp=None):
        a = self.arr
        return self.c.mirror_move_pick(self.t, a([ix(x[0]) if x[0] else 0 for x in cases]), a([x[1] for x in cases]),
                                       a([x[2] for x in cases]), a([x[3] for x in cases]),
                                       a(hp if hp is not None else [0] * len(cases)))

    def test_mirror_move_rules(self):
        """data/mods/gen3/moves.ts:436-443: a record, a source with a lastMove, not noMirror, the source has it."""
        foe_moves = [[0] * 4 for _ in range(6)]
        foe_moves[2] = [ix('fixturea'), ix('spikes'), ix('hiddenpowerbug'), 0]
        live = [0, 0, ix('fixturea'), 0, 0, 0]
        cases = [
            ('fixturea', 2, live, foe_moves),                       # replays fixturea
            ('fixturea', -1, live, foe_moves),                      # no attackedBy entry
            (None, 2, live, foe_moves),                             # entry without a move id
            ('fixturea', 2, [0] * 6, foe_moves),                    # source left the field: lastMove null
            ('spikes', 2, live, foe_moves),                         # noMirror (:434)
            ('fixtureb', 2, live, foe_moves),                       # source lacks it (e.g. it came from Metronome)
            ('struggle', 2, live, foe_moves),                       # Struggle is never in a move slot
            ('hiddenpower', 2, live, foe_moves),                    # hasMove folds hiddenpower* (pokemon.ts:1639)
            ('fixturea', 3, live, foe_moves),                       # another member: no lastMove, no such move
        ]
        move, ok = self.mirror(cases)
        self.assertEqual(np.asarray(ok).tolist(), [True, False, False, False, False, False, False, True, False])
        self.assertEqual(np.asarray(move).tolist()[0], ix('fixturea'))
        self.assertEqual(np.asarray(move).tolist()[7], ix('hiddenpower'))

    def test_mirror_move_hidden_power_is_the_users_own(self):
        """The foe (Hidden Power Bug) hit the user. The simulator records 'hiddenpower' (sim/pokemon.ts:940-944), the
        foe hasMove it (:1639), and useMove takes the Mirror Move USER's hpType (data/mods/gen3/moves.ts:351-354):
        a Fire user replays Hidden Power Fire, a Bug user Hidden Power Bug, whichever typed id was recorded."""
        foe_moves = [[0] * 4 for _ in range(6)]
        foe_moves[2] = [ix('hiddenpowerbug'), 0, 0, 0]
        live = [0, 0, ix('hiddenpowerbug'), 0, 0, 0]
        cases = [('hiddenpowerbug', 2, live, foe_moves), ('hiddenpowerbug', 2, live, foe_moves),
                 ('hiddenpowerfire', 2, live, foe_moves)]
        move, ok = self.mirror(cases, hp=[tx('fire'), tx('bug'), tx('bug')])
        self.assertEqual(np.asarray(ok).tolist(), [True, True, True])
        self.assertEqual([MOVES[i] for i in np.asarray(move).tolist()],
                         ['hiddenpowerfire', 'hiddenpowerbug', 'hiddenpowerbug'])

    def test_has_move_hidden_power_fold(self):
        moves = self.arr([[ix('hiddenpowerbug'), 0, 0, 0], [ix('hiddenpower'), 0, 0, 0], [0, 0, 0, 0]])
        got = self.c.has_move(self.t, moves, self.mv('hiddenpower', 'hiddenpowerbug', 'hiddenpower'))
        self.assertEqual(np.asarray(got).tolist(), [True, True, False])

    # ---- Nature Power
    def test_nature_power_accuracy_is_the_users_own_roll(self):
        """95 against the user itself: its accuracy and evasion stages, Hustle, Compound Eyes, Sand Veil."""
        m = self.m
        cases = [  # (accuracy stage, evasion stage, hustle, compound eyes, sand veil)
            (0, 0, False, False, False), (0, 1, False, False, False), (1, 0, False, False, False),
            (0, 0, True, False, False), (0, 0, False, True, False), (0, 0, False, False, True), (-1, 2, True, False, True)]
        for a, e, h, ce, sv in cases:
            with self.subTest(a=a, e=e, h=h, ce=ce, sv=sv):
                count = m.accuracy_count(NATURE_POWER_ACCURACY, a, e, hustle=h, compound_eyes=ce, sand_veil=sv)
                rolls = [r for r in (count - 1, count) if 0 <= r < 100]
                got = self.c.nature_power_hit(self.arr([a] * len(rolls)), self.arr([e] * len(rolls)), self.arr(rolls),
                                              hustle=h, compound_eyes=ce, sand_veil=sv)
                self.assertEqual(np.asarray(got).tolist(), [r < count for r in rolls])
        self.assertEqual(m.accuracy_count(95, 0, 0), 95)
        self.assertLess(m.accuracy_count(95, 0, 0, hustle=True), 95)        # Hustle checks the type in Gen 3

    # ---- the chain
    def test_resolve(self):
        np_party = self.party(['assist'], ['naturepower', 'metronome'])
        foe_moves = [[0] * 4 for _ in range(6)]
        foe_moves[2] = [ix('fixturea'), 0, 0, 0]
        foe_last = [0, 0, ix('fixturea'), 0, 0, 0]
        lanes = [
            lane(),                                                              # 0 not a caller
            lane(move='naturepower'),                                            # 1 -> swift
            lane(move='naturepower', np_hit=False),                              # 2 misses
            lane(move='metronome', met=FIXTURE_METRONOME.index('assist'), party=np_party),   # 3 depth 3
            lane(move='metronome', met=FIXTURE_METRONOME.index('mirrormove'), last=ix('fixturea'), attacker=2,
                 foe_last=foe_last, foe_moves=foe_moves),                        # 4 metronome -> mirror move
            lane(move='assist', party=self.party(['assist'], ['metronome'])),    # 5 assist has nothing
            lane(move='mirrormove'),                                             # 6 mirror move has no record
            lane(move='metronome', met=FIXTURE_METRONOME.index('fixtureb')),     # 7 plain metronome call
            lane(move='assist', party=np_party, np_hit=False),                   # 8 assist -> naturepower misses
            lane(move='metronome', met=FIXTURE_METRONOME.index('naturepower')),  # 9 metronome -> np -> swift
        ]
        out = self.run_lanes(lanes)
        n = lambda *names: [ix(x) if x else 0 for x in names]
        K = self.c
        self.assertEqual(np.asarray(out.move).tolist(), n('fixtureb', 'swift', 'naturepower', 'swift', 'fixturea',
                                                          'assist', 'mirrormove', 'fixtureb', 'naturepower', 'swift'))
        self.assertEqual(np.asarray(out.ok).tolist(), [True, True, False, True, True, False, False, True, False, True])
        self.assertEqual(np.asarray(out.depth).tolist(), [0, 1, 0, 3, 2, 0, 0, 1, 1, 2])
        self.assertEqual(np.asarray(out.failed_kind).tolist(),
                         [0, 0, K.KIND_NATURE_POWER, 0, 0, K.KIND_ASSIST, K.KIND_MIRROR_MOVE, 0, K.KIND_NATURE_POWER, 0])
        chain = np.asarray(out.chain).tolist()
        self.assertEqual(chain[0], n('fixtureb', None, None, None))
        self.assertEqual(chain[1], n('naturepower', 'swift', None, None))
        self.assertEqual(chain[3], n('metronome', 'assist', 'naturepower', 'swift'))
        self.assertEqual(chain[4], n('metronome', 'mirrormove', 'fixturea', None))
        self.assertEqual(chain[8], n('assist', 'naturepower', None, None))
        self.assertEqual(np.asarray(out.metronome_used).tolist(),
                         [False, False, False, True, True, False, False, True, False, True])
        self.assertEqual(np.asarray(out.caller_pick_used).tolist(),
                         [False, False, False, True, False, False, False, False, True, False])
        self.assertEqual(np.asarray(out.nature_power_rolled).tolist(),
                         [False, True, True, True, False, False, False, False, True, True])
        # The executed move is never a caller when the chain succeeded (the unrolled depth suffices).
        kinds = np.asarray(self.t.kind)[np.asarray(out.move)]
        self.assertFalse((kinds[np.asarray(out.ok)] > 0).any())

    def test_resolve_hidden_power(self):
        """Through the chain: Metronome -> Hidden Power for a Bug and a Fire user; Metronome -> Assist -> a teammate's
        Hidden Power Bug for a Fire user; Mirror Move replaying Hidden Power Bug for a Fire user."""
        foe_moves = [[0] * 4 for _ in range(6)]
        foe_moves[2] = [ix('hiddenpowerbug'), 0, 0, 0]
        foe_last = [0, 0, ix('hiddenpowerbug'), 0, 0, 0]
        lanes = [
            lane(move='metronome', met=HP, hp=tx('bug')),
            lane(move='metronome', met=HP, hp=tx('fire')),
            lane(move='metronome', met=FIXTURE_METRONOME.index('assist'), hp=tx('fire'),
                 party=self.party(['assist'], ['hiddenpowerbug'])),
            lane(move='mirrormove', last=ix('hiddenpowerbug'), attacker=2, foe_last=foe_last, foe_moves=foe_moves,
                 hp=tx('fire')),
        ]
        out = self.run_lanes(lanes)
        self.assertEqual([MOVES[i] for i in np.asarray(out.move).tolist()],
                         ['hiddenpowerbug', 'hiddenpowerfire', 'hiddenpowerfire', 'hiddenpowerfire'])
        self.assertEqual(np.asarray(out.ok).tolist(), [True] * 4)
        self.assertEqual(np.asarray(out.depth).tolist(), [1, 1, 2, 1])
        self.assertEqual(np.asarray(out.chain).tolist()[2],
                         [ix('metronome'), ix('assist'), ix('hiddenpowerfire'), 0])

    def test_immediate_caller_and_pressure_slot(self):
        lanes = [lane(), lane(move='naturepower'),
                 lane(move='metronome', met=FIXTURE_METRONOME.index('assist'),
                      party=self.party(['assist'], ['naturepower']))]
        out = self.run_lanes(lanes)
        caller = self.c.immediate_caller(out)
        self.assertEqual(np.asarray(caller).tolist(), [0, ix('naturepower'), ix('naturepower')])
        user_moves = self.arr([[ix('fixtureb'), 0, 0, 0], [ix('swift'), ix('naturepower'), 0, 0],
                               [ix('metronome'), ix('fixturea'), 0, 0]])
        slot = self.c.pressure_slot(user_moves, caller)
        # Lane 2: Swift's Pressure PP would go to Nature Power, which the Metronome user does not know: nothing.
        self.assertEqual(np.asarray(slot).tolist(), [-1, 1, -1])

    # ---- the record leaves
    def cell(self, rec, side=1, index=0):
        """[(move, source, prev_move, prev_source)] per lane for the mon `index` on `side`."""
        fields = [np.asarray(f)[:, side, index].tolist() for f in rec]
        return [tuple(v) for v in zip(*fields)]

    def test_record_clear_and_trim(self):
        rec = self.c.empty_record(2)
        self.assertEqual(rec._fields, ('move', 'source', 'prev_move', 'prev_source'))
        for leaf, fill in zip(rec, (0, -1, 0, -1)):
            self.assertEqual((leaf.shape, str(leaf.dtype)), ((2, 2, 6), 'int32'))
            self.assertTrue((np.asarray(leaf) == fill).all())
        rec = self.c.record_attack(rec, 1, self.arr([0, 3]), self.mv('fixturea', 'swift'), self.arr([2, 4]),
                                   self.arr([True, False], bool))
        self.assertEqual(self.cell(rec)[0], (ix('fixturea'), 2, 0, -1))      # the first entry pushes down nothing
        self.assertEqual(self.cell(rec, 1, 3)[1], (0, -1, 0, -1))           # not recorded
        # Turn start: side 1's record survives while its source (side 0's index 2) is active, else it is dropped.
        kept = self.c.turn_start_trim(rec, self.arr([[2, 0], [0, 0]]))
        self.assertEqual(self.cell(kept)[0], (ix('fixturea'), 2, 0, -1))
        dropped = self.c.turn_start_trim(rec, self.arr([[5, 0], [0, 0]]))
        self.assertEqual(self.cell(dropped)[0], (0, -1, 0, -1))
        cleared = self.c.clear_record(rec, 1, self.arr([0, 0]), self.arr([True, True], bool))
        self.assertEqual(self.cell(cleared)[0], (0, -1, 0, -1))

    def test_record_update_law(self):
        """The two kept entries are the newest and the newest from another source (sim/pokemon.ts:938-954 push / last;
        sim/battle.ts:1737-1744 prune). Entries a (source 2), b (source 5), c (source 2): the list is [a, b, c]; Showdown
        keeps [b] when 5 is active at turn start, [a, c] (last c) when 2 is, nothing otherwise. A same-source entry
        replaces the newest without pushing it down. clear_record empties both entries."""
        c = self.c
        rec = c.empty_record(4)
        step = lambda r, name, src: c.record_attack(r, 1, self.arr([0] * 4), self.mv(*[name] * 4), self.arr([src] * 4),
                                                    self.arr([True] * 4, bool))
        rec = step(rec, 'fixturea', 2)
        rec = step(rec, 'fixturea', 2)                                       # same source: replaces, no push
        self.assertEqual(self.cell(rec)[0], (ix('fixturea'), 2, 0, -1))
        rec = step(rec, 'swift', 5)
        self.assertEqual(self.cell(rec)[0], (ix('swift'), 5, ix('fixturea'), 2))
        rec = step(rec, 'fixtureb', 2)
        self.assertEqual(self.cell(rec)[0], (ix('fixtureb'), 2, ix('swift'), 5))
        trimmed = c.turn_start_trim(rec, self.arr([[5, 0], [2, 0], [3, 0], [5, 0]]))
        self.assertEqual(self.cell(trimmed), [(ix('swift'), 5, 0, -1), (ix('fixtureb'), 2, 0, -1), (0, -1, 0, -1),
                                              (ix('swift'), 5, 0, -1)])
        cleared = c.clear_record(rec, 1, self.arr([0] * 4), self.arr([True, False, True, False], bool))
        self.assertEqual(self.cell(cleared)[0], (0, -1, 0, -1))
        self.assertEqual(self.cell(cleared)[1], (ix('fixtureb'), 2, ix('swift'), 5))
        # The other side and the other members are untouched.
        for leaf, fill in zip(rec, (0, -1, 0, -1)):
            rest = np.asarray(leaf).copy()
            rest[:, 1, 0] = fill
            self.assertTrue((rest == fill).all())

    def test_mirror_move_after_a_delayed_attack(self):
        """M12 amendment, the reviewer's counterexample and its controls. Foe side 0, Mirror Move user side 1 index 0.
        A (foe 0) set Future Sight (data/mods/gen4/moves.ts:553-587) or Doom Desire (data/mods/gen3/moves.ts:220-249).
        On the impact turn the turn-start foe active hits the user with fixturea (standing in for Tackle); at residual
        the delayed attack lands with A as source (data/conditions.ts:395-419, sim/battle-actions.ts:616-643,
        :1053-1056). At the next turn start Showdown prunes entries of inactive sources (sim/battle.ts:1737-1744).
        Lanes:
          0 Future Sight, A switched to B (foe 1): B's fixturea survives the pruning and Mirror Move replays it;
          1 the same with Doom Desire;
          2 Future Sight, A stayed in and hit with fixturea: A's Future Sight entry is last and survives, so Mirror
            Move fails through noMirror (data/mods/gen3/moves.ts:433-435), although A has a lastMove and knows it;
          3 the same with Doom Desire;
          4 Future Sight, B hit, and a third member C (foe 2) is active at the turn start: nothing survives.
        The single-record helper failed lanes 0 and 1: the delayed entry overwrote fixturea, then the pruning emptied
        the record. The 'futuresight' / 'doomdesire' rows here carry no flags (test fixture); only their noMirror
        membership is a simulator fact."""
        c = self.c
        moves = MOVES + ['doomdesire', 'futuresight']
        t = c.from_metadata(metadata(moves))
        fs, dd, tackle = moves.index('futuresight'), moves.index('doomdesire'), ix('fixturea')
        self.assertTrue(bool(t.no_mirror[fs]) and bool(t.no_mirror[dd]))
        n = 5
        delayed = [fs, dd, fs, dd, fs]
        hitter = [1, 1, 0, 0, 1]                           # the impact turn's opposing active, which hits the user
        user_active = [0] * n
        rec = c.empty_record(n)
        rec = c.turn_start_trim(rec, self.arr([[h, u] for h, u in zip(hitter, user_active)]))   # impact turn start
        zeros = self.arr([0] * n)
        rec = c.record_attack(rec, 1, zeros, self.arr([tackle] * n), self.arr(hitter), self.arr([True] * n, bool))
        rec = c.record_attack(rec, 1, zeros, self.arr(delayed), self.arr([0] * n), self.arr([True] * n, bool))
        # Right after the impact, getLastAttackedBy is the delayed attack in every lane.
        self.assertEqual(self.cell(rec), [(fs, 0, tackle, 1), (dd, 0, tackle, 1), (fs, 0, 0, -1), (dd, 0, 0, -1),
                                          (fs, 0, tackle, 1)])
        next_active = [1, 1, 0, 0, 2]
        rec = c.turn_start_trim(rec, self.arr([[a, u] for a, u in zip(next_active, user_active)]))
        self.assertEqual(self.cell(rec), [(tackle, 1, 0, -1), (tackle, 1, 0, -1), (fs, 0, 0, -1), (dd, 0, 0, -1),
                                          (0, -1, 0, -1)])
        # Mirror Move: each opposing member's lastMove and slots as they stand at that turn.
        foe_last, foe_moves = [], []
        for lane_ in range(n):
            last = [0] * 6
            last[next_active[lane_]] = tackle                # the active foe has moved (lastMove non-null)
            slots = [[0] * 4 for _ in range(6)]
            slots[0] = [delayed[lane_], tackle, 0, 0]       # A knows its delayed move and fixturea
            slots[1] = [tackle, 0, 0, 0]
            foe_last.append(last)
            foe_moves.append(slots)
        move, ok = c.mirror_move_pick(t, rec.move[:, 1, 0], rec.source[:, 1, 0], self.arr(foe_last),
                                      self.arr(foe_moves), self.arr([0] * n))
        self.assertEqual(np.asarray(ok).tolist(), [True, True, False, False, False])
        self.assertEqual(np.asarray(move).tolist()[:2], [tackle, tackle])
        # Control lanes fail only through noMirror: the same record with a non-noMirror move would be mirrored.
        _, ok_plain = c.mirror_move_pick(t, self.arr([tackle, tackle]), self.arr([0, 0]), self.arr(foe_last[2:4]),
                                         self.arr(foe_moves[2:4]), self.arr([0, 0]))
        self.assertEqual(np.asarray(ok_plain).tolist(), [True, True])

    # ---- streams and tracing
    def keys(self, n):
        import jax
        return jax.vmap(lambda key: jax.random.split(key, 2))(
            jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jax.random.PRNGKey(11),
                                                              self.j.arange(n, dtype=self.j.uint32)))[:, 1]

    def test_samplers_shape_bounds_and_own_salt(self):
        import jax
        keys = self.keys(64)
        pick = np.asarray(self.c.caller_pick_chance(keys))
        self.assertEqual(pick.shape, (64, 2))
        self.assertTrue(((pick >= 0) & (pick < CALLER_PICK_BOUND)).all())
        want = np.asarray(jax.vmap(lambda key: jax.random.randint(
            jax.random.fold_in(key, CALLER_PICK_SALT), (2,), 0, CALLER_PICK_BOUND))(keys))
        self.assertTrue(np.array_equal(pick, want))
        bound = self.c.metronome_bound(self.t)
        met = np.asarray(self.c.metronome_chance(keys, bound))
        self.assertEqual(met.shape, (64, 2))
        self.assertTrue(((met >= 0) & (met < bound)).all())
        want = np.asarray(jax.vmap(lambda key: jax.random.randint(
            jax.random.fold_in(key, METRONOME_SALT), (2,), 0, bound))(keys))
        self.assertTrue(np.array_equal(met, want))

    def test_jit(self):
        import jax
        lanes = [lane(move='naturepower'), lane(move='metronome', met=FIXTURE_METRONOME.index('swift'))]
        a = self.arr
        fn = jax.jit(lambda mv, md, pd, hit: self.c.resolve(
            self.t, mv, metronome_draw=md, caller_pick_draw=pd, ordered_party_moves=a([x['party'] for x in lanes]),
            user_position=a([0, 0]), last_attacked_move=a([0, 0]), last_attacker=a([-1, -1]), foe_last_move=a([[0] * 6] * 2),
            foe_moves=a([x['foe_moves'] for x in lanes]), nature_power_hit=hit, hp_type=a([0, 0])))
        out = fn(self.mv('naturepower', 'metronome'), a([0, FIXTURE_METRONOME.index('swift')]), a([0, 0]),
                 a([True, True], bool))
        self.assertEqual(np.asarray(out.move).tolist(), [ix('swift'), ix('swift')])
        self.assertEqual(out.chain.shape, (2, 4))


if __name__ == '__main__':
    unittest.main()
