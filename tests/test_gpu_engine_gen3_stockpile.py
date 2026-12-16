"""Gen 3 batch M09d-mod: Stockpile, Spit Up and Swallow in the module gpu_engine/stockpile.py (not wired yet).

Members: Stockpile, Spit Up, Swallow (census group G8, design docs/gen3/g07_volatile_bits.md: the per-mon counter
leaf `stockpile_layers`, 0..3, no volatile bit). The wire batch (W16) adds the leaf and the call sites.

Four kinds of check:
- rows: the module's constants and each member's table cell against the simulator's numbers, written here as
  literals with their source lines;
- identity: with the members named, the table equals the one where those slots hold unknown moves, except the
  members' own cells;
- simulator data (needs node and a built Showdown): each member's Gen 3 data and handler names against
  gpu_engine/move_proof.load_facts;
- behaviour: the pure functions (onTry failures, Spit Up power, Stockpile layers, Swallow's heal with modify's
  half-down rounding, the AfterMove removal, the switch/faint clear), eagerly and under jit.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH = ('stockpile', 'spitup', 'swallow')
OTHER_MOVES = ('tackle', 'recover', 'splash', 'struggle', 'sleeptalk', 'batonpass')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
MOVES = ['_none', *OTHER_MOVES, *BATCH]

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones; the Gen 3
# scripts' init re-derives damaging categories from type, data/mods/gen3/scripts.ts:4-15, run by sim/dex.ts:759).
SIMULATOR = {
    # data/moves.ts:17967-18019 (accuracy true :17969, flags {snatch, metronome} :17975, onTry :17976-17978,
    # volatileStatus :17979, target self :18015); data/mods/gen3/moves.ts:591-610 pp 10 and the boost-free condition.
    'stockpile': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=10, priority=0, target='self',
                      volatileStatus='stockpile', move_fns={'onTry'},
                      condition_fns={'onStart', 'onRestart', 'onEnd'}),
    # data/moves.ts:17669-17691 (accuracy 100 :17671, basePowerCallback :17673-17676, pp 10 :17679,
    # flags {protect, metronome} :17681, onTry :17682-17684, onAfterMove :17685-17687, target normal :17688,
    # Normal :17689); no gen3-gen8 mod entry; Physical by type in Gen 3 (data/mods/gen3/scripts.ts:5-12).
    'spitup': dict(type='Normal', category='Physical', basePower=0, accuracy=100, pp=10, priority=0, target='normal',
                   volatileStatus=None, move_fns={'basePowerCallback', 'onTry', 'onAfterMove'}, condition_fns=set()),
    # data/moves.ts:18580-18605 (accuracy true :18582, pp 10 :18586, flags {snatch, heal, metronome} :18588,
    # target self :18601); onTry data/mods/gen4/moves.ts:1353-1358; onHit data/mods/gen7/moves.ts:941-951.
    'swallow': dict(type='Normal', category='Status', basePower=0, accuracy=True, pp=10, priority=0, target='self',
                    volatileStatus=None, move_fns={'onTry', 'onHit'}, condition_fns=set()),
}
# data/mods/gen3/moves.ts:601 (and data/moves.ts:17977): Stockpile fails at 3 layers.
SIM_MAX_LAYERS = 3
# data/moves.ts:17675: Spit Up's base power is layers * 100.
SIM_SPIT_UP_POWER = {1: 100, 2: 200, 3: 300}
# data/mods/gen7/moves.ts:945 healAmount [0.25, 0.5, 1]; sim/battle.ts:2374 modifier = trunc(x * 4096).
SIM_SWALLOW_MODIFIER = (1024, 2048, 4096)


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags={}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none'], items=['_none'], species=['_none', 'a'],
                               types=TYPES), 'moves': rows, 'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def modify_reference(value, modifier):
    """sim/battle.ts:2365-2376 in plain integers: trunc((trunc(value * modifier) + 2048 - 1) / 4096)."""
    return (value * modifier + 2047) // 4096


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    def setUp(self):
        from gpu_engine import stockpile
        self.s = stockpile
        self.t = stockpile.from_metadata(metadata(MOVES))

    def test_constants_match_the_simulator(self):
        self.assertEqual(self.s.MAX_LAYERS, SIM_MAX_LAYERS)
        self.assertEqual(self.s.SPIT_UP_POWER_PER_LAYER, SIM_SPIT_UP_POWER[1])
        self.assertEqual(tuple(self.s.SWALLOW_MODIFIER), SIM_SWALLOW_MODIFIER)
        # trunc(0.25 * 4096), trunc(0.5 * 4096), trunc(1 * 4096) (sim/battle.ts:2374).
        self.assertEqual(tuple(int(x * 4096) for x in (0.25, 0.5, 1)), SIM_SWALLOW_MODIFIER)

    def test_each_member_has_exactly_its_own_cell(self):
        for field, name in (('stockpile', 'stockpile'), ('spit_up', 'spitup'), ('swallow', 'swallow')):
            with self.subTest(field=field):
                got = np.asarray(getattr(self.t, field))
                self.assertEqual(got.shape, (len(MOVES),))
                self.assertEqual(np.flatnonzero(got).tolist(), [MOVES.index(name)])

    def test_identity_only_the_batch_cells_change(self):
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = self.s.from_metadata(metadata(renamed))
        batch_rows = {MOVES.index(m) for m in BATCH}
        for field in self.t._fields:
            a, b = np.asarray(getattr(self.t, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            self.assertTrue({int(i) for i in np.flatnonzero(a != b)} <= batch_rows, field)
            self.assertFalse(b.any(), field)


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
                for key in ('type', 'category', 'basePower', 'accuracy', 'pp', 'priority', 'target', 'volatileStatus'):
                    self.assertEqual(fact[key], want[key], key)
                self.assertEqual(fact['secondaries'], [])
                self.assertIsNone(fact['boosts'])
                self.assertIsNone(fact['heal'])
                # The behaviour lives in these handlers (move_proof FACTS_SCRIPT fns), read in the module docstring.
                self.assertTrue(want['move_fns'] <= set(fact['fns']['move']), fact['fns'])
                self.assertTrue(want['condition_fns'] <= set(fact['fns']['condition']), fact['fns'])

    def test_stockpile_flags(self):
        # snatch (M15 eligibility) on the self moves; protect only on Spit Up (data/moves.ts:17681).
        self.assertTrue(self.facts['stockpile']['flags'].get('snatch'))
        self.assertTrue(self.facts['swallow']['flags'].get('snatch'))
        self.assertTrue(self.facts['swallow']['flags'].get('heal'))
        self.assertTrue(self.facts['spitup']['flags'].get('protect'))
        self.assertFalse(self.facts['spitup']['flags'].get('contact'))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    def setUp(self):
        import jax
        import jax.numpy as j
        from gpu_engine import stockpile
        self.jax, self.j, self.s = jax, j, stockpile
        self.t = stockpile.from_metadata(metadata(MOVES))
        self.STOCKPILE, self.SPITUP, self.SWALLOW = (MOVES.index(m) for m in BATCH)
        self.TACKLE, self.RECOVER = MOVES.index('tackle'), MOVES.index('recover')

    def ints(self, x):
        return np.asarray(x).astype(int).tolist()

    def test_try_fails(self):
        j = self.j
        moves = j.array([self.STOCKPILE] * 4 + [self.SPITUP] * 4 + [self.SWALLOW] * 4 + [self.TACKLE] * 2)
        layers = j.array([0, 1, 2, 3] * 3 + [0, 3])
        got = np.asarray(self.s.try_fails(self.t, moves, layers)).tolist()
        # Stockpile fails only at 3 (data/moves.ts:17977); Spit Up (:17683) and Swallow (gen4 moves.ts:1356) only at 0.
        self.assertEqual(got, [False, False, False, True, True, False, False, False, True, False, False, False,
                               False, False])

    def test_spit_up_power(self):
        j = self.j
        moves = j.array([self.SPITUP] * 4 + [self.TACKLE, self.SWALLOW])
        layers = j.array([0, 1, 2, 3, 3, 3])
        power = j.array([0, 0, 0, 0, 40, 0])
        got = self.ints(self.s.spit_up_power(self.t, moves, power, layers))
        self.assertEqual(got, [0, SIM_SPIT_UP_POWER[1], SIM_SPIT_UP_POWER[2], SIM_SPIT_UP_POWER[3], 40, 0])

    def test_stockpile_gain(self):
        j = self.j
        moves = j.array([self.STOCKPILE] * 4 + [self.STOCKPILE, self.SWALLOW])
        layers = j.array([0, 1, 2, 3, 1, 1])
        eligible = j.array([True] * 4 + [False, True])
        got = self.ints(self.s.stockpile_gain(self.t, moves, layers, eligible=eligible))
        self.assertEqual(got, [1, 2, 3, 3, 1, 1])

    def test_swallow_amount_is_modify_half_down(self):
        j = self.j
        max_hp = [1, 2, 3, 4, 301, 302, 303, 304, 714]
        for layers in (1, 2, 3):
            with self.subTest(layers=layers):
                got = self.ints(self.s.swallow_amount(j.array(max_hp), j.full(len(max_hp), layers)))
                want = [modify_reference(hp, SIM_SWALLOW_MODIFIER[layers - 1]) for hp in max_hp]
                self.assertEqual(got, want)
        # Hand values: 303/4 = 75.75 -> 76 and 302/4 = 75.5 -> 75 (half rounds down), 301/2 = 150.5 -> 150.
        self.assertEqual(self.ints(self.s.swallow_amount(j.array([303, 302, 301, 301, 1, 1, 3]),
                                                         j.array([1, 1, 2, 3, 1, 3, 1]))),
                         [76, 75, 150, 301, 0, 1, 1])
        # layers || 1 (data/mods/gen7/moves.ts:944): 0 reads as one layer.
        self.assertEqual(self.ints(self.s.swallow_amount(j.array([303]), j.array([0]))), [76])

    def test_swallow_heals_and_always_removes(self):
        j = self.j
        cases = [  # (move, hp, max_hp, layers, eligible) -> (hp, layers, healed)
            ((self.SWALLOW, 100, 303, 1, True), (176, 0, True)),
            ((self.SWALLOW, 100, 303, 2, True), (251, 0, True)),   # modify(303, 0.5) = 151 (151.5 rounds down)
            ((self.SWALLOW, 250, 303, 3, True), (303, 0, True)),   # capped at max HP
            ((self.SWALLOW, 300, 303, 1, True), (303, 0, True)),
            ((self.SWALLOW, 303, 303, 2, True), (303, 0, False)),  # full HP: -fail heal, stockpile still removed
            ((self.SWALLOW, 0, 1, 1, True), (0, 0, False)),        # max HP 1: modify gives 0, nothing healed
            ((self.SWALLOW, 50, 303, 0, True), (50, 0, False)),    # no layers: failed at onTry, never here
            ((self.SWALLOW, 100, 303, 2, False), (100, 2, False)), # did not execute
            ((self.RECOVER, 100, 303, 2, True), (100, 2, False)),  # not Swallow
        ]
        args = list(zip(*[c[0] for c in cases]))
        r = self.s.swallow(self.t, j.array(args[0]), j.array(args[1]), j.array(args[2]), j.array(args[3]),
                           eligible=j.array(args[4]))
        self.assertEqual(self.ints(r.hp), [c[1][0] for c in cases])
        self.assertEqual(self.ints(r.layers), [c[1][1] for c in cases])
        self.assertEqual(np.asarray(r.healed).tolist(), [c[1][2] for c in cases])

    def test_spit_up_after_move_removes_whenever_runmove_reached_aftermove(self):
        j = self.j
        moves = j.array([self.SPITUP, self.SPITUP, self.SPITUP, self.TACKLE, self.SWALLOW])
        layers = j.array([3, 2, 0, 3, 3])
        reached = j.array([True, False, True, True, True])
        got = self.ints(self.s.spit_up_after_move(self.t, moves, layers, reached=reached))
        self.assertEqual(got, [0, 2, 0, 3, 3])

    def test_clear_on_switch_or_faint(self):
        j = self.j
        got = self.ints(self.s.clear(j.array([3, 2, 1, 0]), eligible=j.array([True, False, True, True])))
        self.assertEqual(got, [0, 2, 0, 0])

    def test_sequence_three_stockpiles_fourth_fails_then_spit_up(self):
        """One user: Stockpile x4 (the fourth fails), Spit Up at 300 power, then Spit Up again fails."""
        j = self.j
        t, s = self.t, self.s
        layers = j.array([0])
        history = []
        for _ in range(4):
            move = j.array([self.STOCKPILE])
            acts = ~s.try_fails(t, move, layers)
            history.append(bool(acts[0]))
            layers = s.stockpile_gain(t, move, layers, eligible=acts)
        self.assertEqual(history, [True, True, True, False])
        self.assertEqual(self.ints(layers), [3])
        move = j.array([self.SPITUP])
        self.assertFalse(bool(s.try_fails(t, move, layers)[0]))
        self.assertEqual(self.ints(s.spit_up_power(t, move, j.array([0]), layers)), [300])
        layers = s.spit_up_after_move(t, move, layers, reached=j.array([True]))
        self.assertEqual(self.ints(layers), [0])
        self.assertTrue(bool(s.try_fails(t, move, layers)[0]))

    def test_jit_matches_eager(self):
        j = self.j
        t, s = self.t, self.s
        moves = j.array([self.STOCKPILE, self.SPITUP, self.SWALLOW, self.TACKLE])
        layers = j.array([2, 3, 1, 0])
        hp, max_hp = j.array([10, 20, 30, 40]), j.array([303, 303, 303, 303])
        eligible = j.array([True, True, True, True])

        def run(moves, layers, hp, max_hp, eligible):
            r = s.swallow(t, moves, hp, max_hp, layers, eligible=eligible)
            return (s.try_fails(t, moves, layers), s.spit_up_power(t, moves, j.zeros_like(layers), layers),
                    s.stockpile_gain(t, moves, layers, eligible=eligible), r.hp, r.layers, r.healed,
                    s.spit_up_after_move(t, moves, layers, reached=eligible), s.clear(layers, eligible=eligible))

        eager = run(moves, layers, hp, max_hp, eligible)
        compiled = self.jax.jit(run)(moves, layers, hp, max_hp, eligible)
        for a, b in zip(eager, compiled):
            self.assertTrue(bool(j.array_equal(a, b)))
        self.assertEqual(self.ints(eager[1]), [0, 300, 0, 0])
        self.assertEqual(self.ints(eager[3]), [10, 20, 106, 40])

    def test_works_on_batched_party_shapes(self):
        """The wire batch may call these on [B,2,6] leaves (e.g. clear at the faint block)."""
        j = self.j
        layers = j.arange(12, dtype=j.int32).reshape(1, 2, 6) % 4
        hp = j.array([[[0, 5, 0, 5, 0, 5], [5, 0, 5, 0, 5, 0]]])
        got = self.s.clear(layers, eligible=hp <= 0)
        self.assertEqual(self.ints(got), [[[0, 1, 0, 3, 0, 1], [2, 0, 0, 0, 2, 0]]])


if __name__ == '__main__':
    unittest.main()
