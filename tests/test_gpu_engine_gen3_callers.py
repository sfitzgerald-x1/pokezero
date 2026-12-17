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
MOVES = ['_none', 'assist', 'curse', 'hiddenpower', 'hiddenpowerbug', 'metronome', 'mirrormove', 'naturepower',
         'sleeptalk', 'spikes', 'struggle', 'swift', 'fixturea', 'fixtureb']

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
# Metronome candidates of the fixture vocabulary, in vocabulary order (flags.metronome set, real move).
FIXTURE_METRONOME = ['assist', 'curse', 'hiddenpower', 'mirrormove', 'naturepower', 'spikes', 'swift', 'fixturea',
                     'fixtureb']
FIXTURE_ASSIST = ['curse', 'hiddenpower', 'hiddenpowerbug', 'naturepower', 'spikes', 'swift', 'fixturea', 'fixtureb']

METRONOME_SCRIPT = r"""
const {Dex} = require(process.argv[1] + '/dist/sim');
const gen3 = Dex.forGen(3);
const ids = gen3.moves.all().filter(m => (!m.isNonstandard || m.isNonstandard === 'Unobtainable') &&
  m.flags['metronome']).map(m => m.id).sort();
console.log(JSON.stringify(ids));
"""


def flags_of(name):
    if name in SIMULATOR:
        return dict(SIMULATOR[name]['flags'])
    return dict(FIXTURE_FLAGS.get(name, {}))


def metadata(moves, flags=None):
    flags = flags or {}
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10,
                          accuracy=True, priority=0, flags=flags.get(name, flags_of(name))) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'hustle'], items=['_none'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def ix(name):
    return MOVES.index(name)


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
        """Candidates: a real move with flags.metronome. Metronome itself (gen4 :861), Sleep Talk (gen6 :115), Struggle
        (gen3 :613) and the Hidden Power aliases (data/moves.ts:8661) have none; Assist, Mirror Move, Nature Power,
        Swift and the base Hidden Power do."""
        names = [MOVES[i] for i in np.asarray(self.t.metronome_moves).tolist()]
        self.assertEqual(names, FIXTURE_METRONOME)
        self.assertEqual(int(self.t.metronome_count), len(FIXTURE_METRONOME))
        self.assertEqual(self.c.metronome_bound(self.t), len(FIXTURE_METRONOME))
        rank = np.asarray(self.t.metronome_rank).tolist()
        self.assertEqual(rank, [FIXTURE_METRONOME.index(n) if n in FIXTURE_METRONOME else -1 for n in MOVES])
        for name in ('metronome', 'sleeptalk', 'struggle', 'hiddenpowerbug', '_none'):
            self.assertEqual(rank[ix(name)], -1, name)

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


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import callers
        named = callers.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH_MOVES else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = callers.from_metadata(metadata(renamed, {f'unknown{i}': flags_of(m)
                                                        for i, m in enumerate(MOVES) if m in BATCH_MOVES}))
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
        rows = [None] + [dict(id=n, flags=cls.facts[n]['flags']) for n in cls.moves[1:]]
        cls.md = {'vocabulary': dict(moves=cls.moves), 'moves': rows}
        out = subprocess.run([shutil.which('node'), '-e', METRONOME_SCRIPT, str(showdown_root())], check=True,
                             capture_output=True, text=True, timeout=600)
        cls.simulator_metronome = json.loads(out.stdout)
        cls.all = callers.from_metadata(cls.md, metronome_count=len(cls.simulator_metronome))

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)

    def test_handlers(self):
        """Each caller acts in onHit; the base onTryHit of Mirror Move and Nature Power is removed in Gen 3."""
        for move in BATCH_MOVES:
            with self.subTest(move=move):
                fns = self.facts[move]['fns']['move']
                self.assertIn('onHit', fns)
                self.assertNotIn('onTryHit', fns)

    def test_metronome_candidates_equal_the_simulator_filter(self):
        """data/mods/gen4/moves.ts:863-869 run by the simulator itself, against the table built from load_facts."""
        got = sorted(self.moves[i] for i in np.asarray(self.all.metronome_moves).tolist())
        self.assertEqual(got, self.simulator_metronome)
        self.assertEqual(int(self.all.metronome_count), len(self.simulator_metronome))
        self.assertEqual(self.c.metronome_bound(self.all), len(self.simulator_metronome))
        for move in ('assist', 'mirrormove', 'naturepower'):
            self.assertIn(move, self.simulator_metronome)
        for move in ('metronome', 'sleeptalk', 'struggle'):
            self.assertNotIn(move, self.simulator_metronome)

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
                foe_last=[0] * 6, foe_moves=[[0] * 4 for _ in range(6)], np_hit=True)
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
            caller_pick_draw=a([x['pick'] for x in lanes]), party_moves=a([x['party'] for x in lanes]),
            user=a([x['user'] for x in lanes]), last_attacked_move=a([x['last'] for x in lanes]),
            last_attacker=a([x['attacker'] for x in lanes]), foe_last_move=a([x['foe_last'] for x in lanes]),
            foe_moves=a([x['foe_moves'] for x in lanes]), nature_power_hit=a([x['np_hit'] for x in lanes], bool))

    # ---- Metronome
    def test_metronome_exact_law(self):
        """Each candidate exactly once over one period of the bound; the draw wraps modulo N."""
        n = len(FIXTURE_METRONOME)
        move, ok = self.c.metronome_pick(self.t, self.arr(list(range(2 * n))))
        names = [MOVES[i] for i in np.asarray(move).tolist()]
        self.assertEqual(names, FIXTURE_METRONOME * 2)
        self.assertTrue(np.asarray(ok).all())
        rank = np.asarray(self.t.metronome_rank)
        self.assertEqual(rank[np.asarray(move)].tolist(), list(range(n)) * 2)  # the proof mapping inverts the pick

    def test_metronome_with_no_candidates_fails(self):
        md = metadata(MOVES, {n: {} for n in MOVES[1:]})
        t = self.c.from_metadata(md)
        self.assertEqual(int(t.metronome_count), 0)
        self.assertEqual(self.c.metronome_bound(t), 1)
        _, ok = self.c.metronome_pick(t, self.arr([0, 5]))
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
        move, ok = self.c.assist_pick(self.t, self.arr([party] * 6), self.arr([0] * 6), self.arr(draws))
        names = [MOVES[i] for i in np.asarray(move).tolist()]
        self.assertEqual(names, ['fixturea', 'fixturea', 'swift'] * 2)
        self.assertTrue(np.asarray(ok).all())

    def test_assist_twenty_candidates_uniform_over_the_bound(self):
        """Five other members x four callable slots = 20; every residue class of the bound has the same size."""
        party = self.party(['assist'], *([['fixturea', 'fixtureb', 'swift', 'curse']] * 5))
        draws = list(range(40)) + [CALLER_PICK_BOUND - 1]
        move, ok = self.c.assist_pick(self.t, self.arr([party] * len(draws)), self.arr([0] * len(draws)),
                                      self.arr(draws))
        cycle = ['fixturea', 'fixtureb', 'swift', 'curse'] * 5
        names = [MOVES[i] for i in np.asarray(move).tolist()]
        self.assertEqual(names[:40], cycle * 2)
        self.assertEqual(names[40], cycle[(CALLER_PICK_BOUND - 1) % 20])
        self.assertTrue(np.asarray(ok).all())

    def test_assist_without_candidates_fails(self):
        party = self.party(['assist', 'fixturea'], ['metronome', 'sleeptalk'], ['mirrormove'])
        _, ok = self.c.assist_pick(self.t, self.arr([party]), self.arr([0]), self.arr([7]))
        self.assertEqual(np.asarray(ok).tolist(), [False])

    # ---- Mirror Move
    def mirror(self, cases):
        a = self.arr
        return self.c.mirror_move_pick(self.t, a([ix(x[0]) if x[0] else 0 for x in cases]), a([x[1] for x in cases]),
                                       a([x[2] for x in cases]), a([x[3] for x in cases]))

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
    def test_record_clear_and_trim(self):
        j = self.j
        b = 2
        last = j.zeros((b, 2, 6), j.int32)
        attacker = j.full((b, 2, 6), -1, j.int32)
        last, attacker = self.c.record_attack(last, attacker, 1, self.arr([0, 3]), self.mv('fixturea', 'swift'),
                                              self.arr([2, 4]), self.arr([True, False], bool))
        self.assertEqual(int(last[0, 1, 0]), ix('fixturea'))
        self.assertEqual(int(attacker[0, 1, 0]), 2)
        self.assertEqual(int(last[1, 1, 3]), 0)                     # not recorded
        self.assertEqual(int(attacker[1, 1, 3]), -1)
        # Turn start: side 1's record survives while its source (side 0's index 2) is active, else it is dropped.
        kept = self.c.turn_start_trim(last, attacker, self.arr([[2, 0], [0, 0]]))
        self.assertEqual(int(kept[0][0, 1, 0]), ix('fixturea'))
        dropped = self.c.turn_start_trim(last, attacker, self.arr([[5, 0], [0, 0]]))
        self.assertEqual(int(dropped[0][0, 1, 0]), 0)
        self.assertEqual(int(dropped[1][0, 1, 0]), -1)
        cleared = self.c.clear_record(last, attacker, 1, self.arr([0, 0]), self.arr([True, True], bool))
        self.assertEqual(int(cleared[0][0, 1, 0]), 0)
        self.assertEqual(int(cleared[1][0, 1, 0]), -1)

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
            self.t, mv, metronome_draw=md, caller_pick_draw=pd, party_moves=a([x['party'] for x in lanes]),
            user=a([0, 0]), last_attacked_move=a([0, 0]), last_attacker=a([-1, -1]), foe_last_move=a([[0] * 6] * 2),
            foe_moves=a([x['foe_moves'] for x in lanes]), nature_power_hit=hit))
        out = fn(self.mv('naturepower', 'metronome'), a([0, FIXTURE_METRONOME.index('swift')]), a([0, 0]),
                 a([True, True], bool))
        self.assertEqual(np.asarray(out.move).tolist(), [ix('swift'), ix('swift')])
        self.assertEqual(out.chain.shape, (2, 4))


if __name__ == '__main__':
    unittest.main()
