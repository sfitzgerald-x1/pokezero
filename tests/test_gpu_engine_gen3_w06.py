"""Gen 3 batch W06 part a (M03: Thrash, Outrage, Petal Dance, Rollout, Ice Ball, Defense Curl, Uproar, Bide) through the
real step. W06 part a of 2.

Binding rulings: docs/gen3/WIRE-RULINGS.md "M03" (R1-R10), X12 (residual order), X16 (the one locked choice), X24 (the
literal fragment delta), X25 (Bide's self source); the frozen allocation (ten BattleState leaves after W05's
multihit_draws, ChanceInputs.lock_fatigue [B,2] bound 4 salt 4358898); WAVE-PLAN v3.1 (residual_ties column 3 = Uproar,
the amended saved policy).

Engine changes under test (the module gpu_engine/locked_moves.py is frozen; its own tests are
tests/test_gpu_engine_gen3_locked_moves.py):
- gpu_engine/state.py: the ten leaves, their neutral defaults, active_lock and get_locked_move (the ONE getLockedMove);
  usable_moves / legal_actions offer only the locked slot;
- gpu_engine/transition.py: MoveTable.locked_moves, ChanceInputs.lock_fatigue (+ its saved leaf), the locked choice
  before priority, Bide's BeforeMove (release, self release, abort), the PP exemption, Rollout's ModifyMove and power,
  Protect on lockedmove, the self volatiles, Defense Curl, the Uproar wake and the sleep refusals, Bide accumulation, the
  Uproar residual (order 10 / subOrder 11, residual_ties column 3), the unnumbered tail and fatigue, the faint union;
- gpu_engine/residual_order.py: the Uproar kind (events 20-21, tie pair 10);
- gpu_engine/ported/m03.json: the eight ids.

W17 kicks (unadmitted) are covered by an admission-refusal boundary control plus the helper-level test; W08 delayed
damage is live and tested through the step. The W05 multi-hit and W13 residual interactions are in
tests/test_gpu_engine_gen3_int_wave5.py.
"""
import ast
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, ICE, FIGHTING, ROCK, GHOST, DRAGON, GRASS = 1, 6, 7, 13, 14, 15, 5
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'thrash', 'outrage', 'petaldance', 'rollout', 'iceball', 'defensecurl',
         'uproar', 'bide', 'sing', 'protect', 'rest']
(STRUGGLE, SPLASH, TACKLE, THRASH, OUTRAGE, PETALDANCE, ROLLOUT, ICEBALL, DEFENSECURL, UPROAR, BIDE, SING, PROTECT,
 REST) = range(1, 15)
ABILITIES = ['_none', 'owntempo']
OWNTEMPO = 1
BATCH = ('thrash', 'outrage', 'petaldance', 'rollout', 'iceball', 'defensecurl', 'uproar', 'bide')


def fragment():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm03.json').read_text(encoding='utf-8'))


def source_tree(name):
    return ast.parse((ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m03.json (batch W06), the X24 literal delta (no JAX)."""
    def test_exact_admissions_refusals_and_no_retirement(self):
        doc = fragment()
        self.assertEqual(doc['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(doc['batch'], 'W06')
        self.assertEqual([e['id'] for e in doc['moves']], list(BATCH))
        self.assertEqual({e['id'] for e in doc['moves']}, set(BATCH))
        self.assertEqual({c['id']: (c['kind'], c['invalid_with']) for c in doc['conditional']},
                         {m: ('move', {'items': ['focusband', 'kingsrock']}) for m in BATCH if m != 'defensecurl'})
        self.assertEqual((doc['abilities'], doc['items'], doc['retires']), ([], [], []))
        self.assertEqual(doc['noop'], {'moves': [], 'abilities': [], 'items': []})
        for e in doc['moves']:
            self.assertEqual(e['test'], 'tests/test_gpu_engine_gen3_w06.py')
            self.assertRegex(e['source'], r'^data/(mods/gen3/)?moves\.ts:\d+$')
        # No caller is admitted with them (Metronome / Mirror Move / Assist / Sleep Talk stay with their own batches).
        for caller in ('metronome', 'mirrormove', 'assist', 'sleeptalk', 'jumpkick', 'highjumpkick'):
            self.assertNotIn(caller, {e['id'] for e in doc['moves']})


class ResidualOrderTests(unittest.TestCase):
    """The Uproar kind in gpu_engine/residual_order.py (no JAX; a static enumeration of the step's own keys)."""
    def test_uproar_is_appended_with_its_own_tie_pair(self):
        from gpu_engine import residual_order as ro
        self.assertEqual(ro.KINDS[-2:], ('uproar', 'taunt'))
        self.assertEqual(ro.EVENTS, 24)
        self.assertEqual(ro.EVENT_KIND[20:22], ('uproar', 'uproar'))
        self.assertEqual(ro.EVENT_SIDES[20:22], (0, 1))
        self.assertEqual(ro.EVENT_SUBORDER[20:22], (11, 11))
        self.assertEqual(ro.TIE_PAIR[20:22], (10, 10))
        # Every older event keeps its index, subOrder and tie pair.
        self.assertEqual(ro.EVENT_SUBORDER[:20], (3, 3, 4, 4, 5, 5, 6, 6, 9, 9, 14, 14, 19, 19, 1, 1, 7, 7, 8, 8))
        self.assertEqual(ro.TIE_PAIR[:20], tuple(k for k in range(10) for _ in (0, 1)))
        self.assertEqual(ro.kind_events('uproar'), (20, 22))

    def test_positions_after_the_append(self):
        from gpu_engine import residual_order as ro
        self.assertEqual(dict(ro.POSITIONS), {
            'ingrain': frozenset({0, 1, 12}), 'ability': frozenset({1, 2, 3, 13}), 'heal': frozenset({2, 4, 5, 14}),
            'seed': frozenset({3, 6, 7, 15}), 'status': frozenset({4, 8, 9, 16}), 'nightmare': frozenset({5, 10, 11, 17}),
            'curse': frozenset({6, 12, 13, 18}), 'wrap': frozenset({7, 14, 15, 19}), 'uproar': frozenset({8, 16, 17, 20}),
            'encore': frozenset({9, 18, 19, 21}), 'taunt': frozenset({10, 20, 21, 22}), 'yawn': frozenset({11, 22, 23})})
        self.assertEqual(sum(len(v) for v in ro.POSITIONS.values()), 46)
        self.assertEqual(list(ro.speed_gaps()), [-1, 0, 1])

    def test_the_uproar_pair_reads_residual_ties_column_3(self):
        tree = source_tree('transition.py')
        consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        self.assertEqual(ast.literal_eval(consts['UPROAR_RESIDUAL_TIE_COLUMN']), 3)
        # The W13 column table literal is unchanged (first assignment; W10 rebinds it below with taunt: 4).
        w13_col = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'RESIDUAL_TIE_COLUMN' for t in n.targets))
        self.assertEqual(ast.literal_eval(w13_col), {'ingrain': 0, 'nightmare': 1, 'curse': 2})
        tie = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'tie' for t in n.targets) and 'residual_tie_draws' in ast.unparse(n))
        self.assertIn('residual_tie_draws[:, UPROAR_RESIDUAL_TIE_COLUMN, None] ^ sides', ast.unparse(tie))


class AllocationSourceTests(unittest.TestCase):
    """The frozen allocation, from the source (no JAX)."""
    def test_battle_state_leaves_in_order_after_stockpile_layers(self):
        tree = source_tree('state.py')
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]
        at = fields.index('stockpile_layers')
        self.assertEqual(fields[at - 1], 'active_move_actions')
        self.assertEqual(fields[at + 1:at + 11], ['locked_move', 'locked_counter', 'locked_aux', 'bide_damage',
                                                  'bide_source', 'locked_stamp', 'lock_clock', 'charge_stamp',
                                                  'recharge_stamp', 'lock_fatigue_draws'])

    def test_chance_input_salt_bound_and_saved_policy(self):
        tree = source_tree('transition.py')
        consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        self.assertEqual(ast.literal_eval(consts['LOCK_FATIGUE_SALT']), 4358898)
        self.assertEqual(ast.literal_eval(consts['LOCK_FATIGUE_BOUND']), 4)
        chance = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        fields = [s for s in chance.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual([f.target.id for f in fields[-5:]], ['residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick'])
        self.assertIsInstance(fields[-2].value, ast.Constant);self.assertIsNone(fields[-2].value.value)
        text = ast.unparse(tree)
        # Amended saved policy: a resume replays the ORIGINAL saved copy; the end of the step saves it on suspension and
        # zeroes it otherwise (the resumed value is carried unchanged through a repeated suspension).
        self.assertIn('lock_fatigue_draws = jnp.where(resuming[:, None], state.lock_fatigue_draws, lock_fatigue_draws)', text)
        self.assertIn('lock_fatigue_draws=jnp.where(defer_residual[:, None], lock_fatigue_draws, 0)', text)
        # The fatigue draw is read only by fatigue_confusion (never draws[s][7]).
        reads = [n for n in ast.walk(tree) if isinstance(n, ast.Subscript) and ast.unparse(n.value) == 'lock_fatigue_draws']
        self.assertTrue(reads)
        for n in reads:self.assertIn(ast.unparse(n.slice), ('(:, _w06_side)', ':, _w06_side'))

    def test_one_locked_choice_function(self):
        """X16: get_locked_move is the single dispatcher (W07 extends its external tuple); no second one exists."""
        for name in ('state.py', 'transition.py'):
            tree = source_tree(name)
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith('locked_choice')]
            self.assertEqual(len(calls), 1 if name == 'state.py' else 0, name)

    def test_the_kick_crash_seam_signature(self):
        """M03.R9 / W17's G1 ruling: the kick wire calls exactly _lock_kick_crash(state, side, table, crash_event, *,
        focus_band, user_hp)."""
        tree = source_tree('transition.py')
        seam = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_lock_kick_crash']
        self.assertEqual(len(seam), 1)
        a = seam[0].args
        self.assertEqual([x.arg for x in a.args], ['state', 'side', 'table', 'crash_event'])
        self.assertEqual([x.arg for x in a.kwonlyargs], ['focus_band', 'user_hp'])
        self.assertEqual((a.posonlyargs, a.defaults, a.kw_defaults, a.vararg, a.kwarg), ([], [], [None, None], None, None))


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('thrash', 90, NORMAL, 'Physical', 100, dict(pm, contact=1), pp=20),          # data/moves.ts:19380
            row('outrage', 90, DRAGON, 'Special', 100, dict(pm, contact=1), pp=15),          # data/moves.ts:13087 (Gen 3 power)
            row('petaldance', 70, GRASS, 'Special', 100, dict(pm, contact=1), pp=20),        # data/moves.ts:13296 (Gen 3 power)
            row('rollout', 30, ROCK, 'Physical', 90, dict(pm, contact=1), pp=20),            # data/moves.ts:15368
            row('iceball', 30, ICE, 'Special', 90, dict(pm, contact=1), pp=20),              # data/moves.ts:9241
            row('defensecurl', 0, NORMAL, 'Status', True, {'snatch': 1}, pp=40),            # data/moves.ts:3428
            row('uproar', 50, NORMAL, 'Physical', 100, dict(pm, sound=1), pp=10),           # data/moves.ts:20217 (Gen 3)
            row('bide', 0, NORMAL, 'Physical', 100, dict(pm, contact=1), pp=10),            # data/mods/gen3/moves.ts:57
            row('sing', 0, NORMAL, 'Status', 55, dict(pm, sound=1), pp=15),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=4),
            row('rest', 0, 11, 'Status', True, {}, pp=10)]
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


class StepHarness:
    """step_with_chance on authored states (the W03 harness: side 0 is faster and uses its slot-0 move)."""
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, transition, locked_moves
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.locks, cls.State, cls.empty = transition, mechanics, locked_moves, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes, foe_move=SPLASH):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=4306)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            arrays['moves'][lane, 1, :, 0] = foe_move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0, crit=15, roll=15, duration=0, fatigue=0):
        """Accuracy rolls 0 (hit) for both sides unless side 0's is given; no thaw / paralysis / self-hit; draws[s][7] =
        `duration`; ChanceInputs.lock_fatigue = `fatigue` for both sides."""
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy;d[:, :, 7] = duration
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   lock_fatigue=j.full((n, 2), fatigue, j.int32))

    def play(self, s, chance, actions=None):
        import jax.numpy as j
        a = j.zeros((s.hp.shape[0], 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, a, self.table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    def slot(self, s, name, side, slot, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon, slot]


def lock(side, slot, move, counter, aux=0, stamp=1, mon=0):
    """Edits that place one live lock volatile on side's mon (its stamp and the mon's clock)."""
    return {'locked_move': [((side, mon, slot), move)], 'locked_counter': [((side, mon, slot), counter)],
            'locked_aux': [((side, mon, slot), aux)], 'locked_stamp': [((side, mon, slot), stamp)],
            'lock_clock': [((side, mon), stamp)]}


def merge(*edits):
    out = {}
    for e in edits:
        for k, v in e.items():out.setdefault(k, []).extend(v)
    return out


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableTests(StepHarness, unittest.TestCase):
    def test_lock_rows_and_appended_fields(self):
        self.assertEqual(self.t.MoveTable._fields[44:47], ('gated_moves', 'stockpile', 'locked_moves'))
        self.assertIsNone(self.t.MoveTable._field_defaults['locked_moves'])
        self.assertEqual(self.t.ChanceInputs._fields[12:], ('lock_fatigue', 'item_pick'))   # W19's stream follows
        L = self.locks
        kinds = np.asarray(self.table.locked_moves.kind).tolist()
        want = {THRASH: L.KIND_LOCKEDMOVE, OUTRAGE: L.KIND_LOCKEDMOVE, PETALDANCE: L.KIND_LOCKEDMOVE,
                ROLLOUT: L.KIND_ROLLOUT, ICEBALL: L.KIND_ROLLOUT, UPROAR: L.KIND_UPROAR, BIDE: L.KIND_BIDE}
        self.assertEqual(kinds, [want.get(i, L.KIND_NONE) for i in range(len(MOVES))])
        self.assertEqual(np.flatnonzero(np.asarray(self.table.locked_moves.defense_curl)).tolist(), [DEFENSECURL])

    def test_neutral_defaults_and_sampled_shape(self):
        import jax
        s = self.empty(3)
        for name in ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp'):
            self.assertEqual(np.asarray(getattr(s, name)).shape, (3, 2, 6, 5), name)
            self.assertFalse(np.asarray(getattr(s, name)).any(), name)
        for name in ('lock_clock', 'bide_damage', 'charge_stamp', 'recharge_stamp'):
            self.assertEqual(np.asarray(getattr(s, name)).shape, (3, 2, 6), name)
            self.assertFalse(np.asarray(getattr(s, name)).any(), name)
        self.assertTrue((np.asarray(s.bide_source) == -1).all())
        self.assertEqual(np.asarray(s.lock_fatigue_draws).shape, (3, 2))
        keys = jax.random.split(jax.random.PRNGKey(0), 64)
        v = np.asarray(self.t.lock_fatigue_chance(keys))
        self.assertEqual(v.shape, (64, 2));self.assertTrue(((v >= 0) & (v < 4)).all())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ThrashTests(StepHarness, unittest.TestCase):
    def test_first_turn_adds_lockedmove_and_pays_pp(self):
        L = self.locks
        c = self.chance(2, duration=0)
        c = c._replace(draws=c.draws.at[1, 0, 7].set(1))   # lane 1: draws[0][7] = 1, trueDuration 3
        s = self.play(self.build([(THRASH, {}), (THRASH, {})]), c)
        # trueDuration 2 + (v & 1), then the tail residual: duration 2 -> 1, trueDuration -1.
        self.assertEqual(self.slot(s, 'locked_move', 0, L.SLOT_LOCKEDMOVE).tolist(), [THRASH, THRASH])
        self.assertEqual(self.slot(s, 'locked_counter', 0, L.SLOT_LOCKEDMOVE).tolist(), [1, 1])
        self.assertEqual(self.slot(s, 'locked_aux', 0, L.SLOT_LOCKEDMOVE).tolist(), [1, 2])
        self.assertEqual(self.slot(s, 'locked_stamp', 0, L.SLOT_LOCKEDMOVE).tolist(), [1, 1])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9, 9])

    def test_locked_turn_is_pp_exempt_overrides_the_choice_and_fatigue_confuses(self):
        L = self.locks
        # Slot 0 holds Tackle: Thrash is not in the moveset, so slot 0 is only the transport index; the executed move is
        # the locked identity (contract C1), and no PP moves. (An already-confused holder is the module test's case:
        # here confusion's own BeforeMove roll would also be read.)
        edits = lock(0, L.SLOT_LOCKEDMOVE, THRASH, 1, aux=1)
        lanes = [(TACKLE, edits), (TACKLE, merge(edits, {'ability': [((0, 0), OWNTEMPO)]}))]
        s = self.play(self.build(lanes), self.chance(2, fatigue=3))
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [10, 10])
        self.assertFalse(self.slot(s, 'locked_move', 0, L.SLOT_LOCKEDMOVE).any())
        self.assertFalse(self.slot(s, 'locked_stamp', 0, L.SLOT_LOCKEDMOVE).any())
        # Fatigue: 2 + lock_fatigue (3) = 5; Own Tempo: none.
        self.assertEqual(self.at(s, 'confusion_counter', 0).tolist(), [5, 0])
        # A completed turn leaves no saved fatigue draw.
        self.assertFalse(np.asarray(s.lock_fatigue_draws).any())
        # Thrash (90) ran, not Tackle (35): compare with the same lane unlocked.
        tackle = self.play(self.build([(TACKLE, {})]), self.chance(1))
        self.assertGreater(int(320 - self.at(s, 'hp', 1)[0]), int(320 - self.at(tackle, 'hp', 1)[0]))

    def test_a_miss_and_protect(self):
        L = self.locks
        # Lane 0: first turn misses (evasion +1, roll 99): no lockedmove. Lane 1: a held lock with trueDuration 3 blocked
        # by the foe's Protect: duration reset to 2, then the tail ticks it to 1.
        evades = {'boosts': [((1, 0, 6), 1)], 'moves': [((1, 0, 0), SPLASH)]}
        held = lock(0, L.SLOT_LOCKEDMOVE, THRASH, 1, aux=3)
        s0 = self.build([(THRASH, evades), (THRASH, held)], foe_move=PROTECT)
        s = self.play(s0, self.chance(2, accuracy=[99, 0]))
        self.assertEqual(self.slot(s, 'locked_move', 0, L.SLOT_LOCKEDMOVE).tolist()[0], 0)
        self.assertEqual(self.slot(s, 'locked_counter', 0, L.SLOT_LOCKEDMOVE).tolist()[1], 1)
        self.assertEqual(self.slot(s, 'locked_aux', 0, L.SLOT_LOCKEDMOVE).tolist()[1], 2)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RolloutAndDefenseCurlTests(StepHarness, unittest.TestCase):
    def test_rollout_volatile_advances_only_on_a_landed_hit(self):
        L = self.locks
        evades = {'boosts': [((1, 0, 6), 1)]}
        s = self.play(self.build([(ROLLOUT, {}), (ROLLOUT, evades)]), self.chance(2, accuracy=[0, 99]))
        # Landed: hitCount 1, duration 2 -> tail 1. Missed: the ModifyMove volatile (duration 1) ends at the tail.
        self.assertEqual(self.slot(s, 'locked_move', 0, L.SLOT_ROLLOUT).tolist(), [ROLLOUT, 0])
        self.assertEqual(self.slot(s, 'locked_aux', 0, L.SLOT_ROLLOUT).tolist(), [1, 0])
        self.assertEqual(self.slot(s, 'locked_counter', 0, L.SLOT_ROLLOUT).tolist(), [1, 0])

    def test_rollout_power_doubles_per_hit_and_after_defense_curl(self):
        L = self.locks
        lanes = [(ROLLOUT, {}), (ROLLOUT, lock(0, L.SLOT_ROLLOUT, ROLLOUT, 1, aux=1)),
                 (ROLLOUT, merge(lock(0, L.SLOT_ROLLOUT, ROLLOUT, 1, aux=1), {'volatile': [((0, 0), L.DEFENSE_CURL)]}))]
        s = self.play(self.build(lanes), self.chance(3))
        lost = 320 - self.at(s, 'hp', 1)
        self.assertLess(lost[0], lost[1]);self.assertLess(lost[1], lost[2])
        reference = self.table._replace(power=self.table.power.at[ROLLOUT].set(60), locked_moves=None)
        import jax.numpy as j
        out = self.step(self.build([(ROLLOUT, {})]), j.zeros((1, 2), j.int32), reference, self.chance(1))
        self.assertEqual(int(lost[1]), int(320 - np.asarray(out.state.hp)[0, 1, 0]))

    def test_defense_curl_sets_bit_11_and_def_plus_one(self):
        L = self.locks
        s = self.play(self.build([(DEFENSECURL, {}), (DEFENSECURL, {'boosts': [((0, 0, 1), 6)]})]), self.chance(2))
        self.assertTrue(((self.at(s, 'volatile', 0) & L.DEFENSE_CURL) != 0).all())
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 1].tolist(), [1, 6])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UproarTests(StepHarness, unittest.TestCase):
    def test_wake_before_substitute_and_ghost_immunity(self):
        L = self.locks
        asleep = {'status': [((1, 0), self.m.SLP)], 'status_counter': [((1, 0), 3)]}
        lanes = [(UPROAR, asleep), (UPROAR, merge(asleep, {'substitute_hp': [((1, 0), 80)]})),
                 (UPROAR, merge(asleep, {'types': [((1, 0, 0), GHOST)]}))]
        s = self.play(self.build(lanes), self.chance(3, duration=1))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [0, 0, self.m.SLP])
        self.assertEqual(self.slot(s, 'locked_move', 0, L.SLOT_UPROAR).tolist(), [UPROAR, UPROAR, 0])

    def test_sleep_is_refused_at_the_primary_setter_and_rest(self):
        L = self.locks
        held = lock(0, L.SLOT_UPROAR, UPROAR, 3)
        s = self.play(self.build([(UPROAR, held)], foe_move=SING), self.chance(1))
        self.assertEqual(self.at(s, 'status', 0).tolist(), [0])
        # The foe holds Uproar (and is locked into it, moving second): side 0's Rest fails before its heal.
        rest = merge(lock(1, L.SLOT_UPROAR, UPROAR, 3), {'hp': [((0, 0), 100)]})
        s = self.play(self.build([(REST, rest)]), self.chance(1))
        self.assertEqual(self.at(s, 'status', 0).tolist(), [0])
        self.assertLessEqual(int(self.at(s, 'hp', 0)[0]), 100)

    def test_uproar_residual_ticks_and_ends(self):
        L = self.locks
        s = self.play(self.build([(SPLASH, lock(0, L.SLOT_UPROAR, UPROAR, 1)), (SPLASH, lock(0, L.SLOT_UPROAR, UPROAR, 3))]),
                      self.chance(2))
        self.assertEqual(self.slot(s, 'locked_move', 0, L.SLOT_UPROAR).tolist(), [0, UPROAR])
        self.assertEqual(self.slot(s, 'locked_counter', 0, L.SLOT_UPROAR).tolist(), [0, 2])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BideTests(StepHarness, unittest.TestCase):
    def bide(self, damage, source, counter=1, side=0):
        L = self.locks
        return merge(lock(side, L.SLOT_BIDE, BIDE, counter), {'bide_damage': [((side, 0), damage)],
                                                              'bide_source': [((side, 0), source)]})

    def test_start_accumulates_the_foe_hit_and_source(self):
        L = self.locks
        s = self.play(self.build([(BIDE, {})], foe_move=TACKLE), self.chance(1))
        self.assertEqual(self.slot(s, 'locked_move', 0, L.SLOT_BIDE).tolist(), [BIDE])
        self.assertEqual(self.slot(s, 'locked_counter', 0, L.SLOT_BIDE).tolist(), [L.BIDE_DURATION - 1])
        self.assertEqual(self.at(s, 'bide_damage', 0).tolist(), [320 - int(self.at(s, 'hp', 0)[0])])
        self.assertEqual(self.at(s, 'bide_source', 0).tolist(), [0])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9])

    def test_release_fail_self_source_and_ghost(self):
        L = self.locks
        lanes = [(BIDE, self.bide(50, 0)), (BIDE, self.bide(0, -1)), (BIDE, self.bide(50, L.BIDE_SOURCE_SELF)),
                 (BIDE, merge(self.bide(50, 0), {'types': [((1, 0, 0), GHOST)]})),
                 (BIDE, merge(self.bide(50, 3), {'substitute_hp': [((1, 0), 80)]}))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [220, 320, 320, 320, 320])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320, 320, 220, 320, 320])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 0])   # 100 >= 80: broken (retargeted source 3)
        # No PP on any release / failure lane; Bide removed with its payload.
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [10] * len(lanes))
        self.assertFalse(self.slot(s, 'locked_move', 0, L.SLOT_BIDE).any())
        self.assertTrue((self.at(s, 'bide_source', 0) == -1).all())
        self.assertFalse(self.at(s, 'bide_damage', 0).any())

    def test_nonfinal_bide_ends_before_pp(self):
        L = self.locks
        s = self.play(self.build([(BIDE, self.bide(0, -1, counter=3))]), self.chance(1))
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [10])
        self.assertEqual(self.slot(s, 'locked_counter', 0, L.SLOT_BIDE).tolist(), [2])

    def test_kick_crash_at_helper_level(self):
        """X25 / M03.R9 through transition._lock_kick_crash: CrashEvent.applies is the mask; an initial 0 records the self
        source; an activated Focus Band at 1 HP stops the relay."""
        import jax.numpy as j
        from gpu_engine import special_damage
        s = self.build([(SPLASH, self.bide(10, 0, counter=2))] * 3)
        hp = j.asarray([320, 320, 1])
        # Lane 0: an initial-zero crash (applies, amount 0). Lane 1: a 40 crash. Lane 2: a crash at 1 HP whose Focus Band
        # activates and returns 0 (the interrupted zero): Bide keeps its old total and source.
        event = special_damage.crash_event(hp, j.asarray([0, 40, 40]), applies=j.asarray([True, True, True]))
        out = self.t._lock_kick_crash(s, 0, self.table, event, focus_band=j.asarray([False, False, True]), user_hp=hp)
        self.assertEqual(self.at(out, 'bide_damage', 0).tolist(), [10, 50, 10])
        self.assertEqual(self.at(out, 'bide_source', 0).tolist(), [self.locks.BIDE_SOURCE_SELF] * 2 + [0])

    def test_real_kick_crash_into_bide_admission_boundary(self):
        """W17 admission-refusal boundary control: Jump Kick and High Jump Kick remain refused by the ported registry
        until W17 wires their crash site into transition._lock_kick_crash."""
        from gpu_engine import ported
        listed = ported.load()
        for move in ('jumpkick', 'highjumpkick'):
            self.assertNotIn(move, listed.moves, f'{move} admitted without wiring W17 crash into _lock_kick_crash')
        self.assertTrue(callable(self.t._lock_kick_crash))

    def test_delayed_damage_into_bide(self):
        """W06 x W08: an order-11 Future Sight impact reaching a Bide holder stores its dealt HP and the original caster
        party index (future_source); an impact absorbed by a Substitute adds nothing."""
        import jax.numpy as j
        meta = transition_metadata()
        futuresight_id = len(MOVES)
        meta['vocabulary'] = dict(meta['vocabulary'], moves=list(MOVES) + ['futuresight'])
        meta['moves'] = list(meta['moves']) + [dict(id='futuresight', base_power=80, type=TYPES.index('psychic'),
                                                    source_type='Psychic', category='Special', pp=15, accuracy=90,
                                                    priority=0, flags={'metronome': 1, 'futuremove': 1})]
        table = self.t.tables_from_metadata(meta)
        s = self.build([(BIDE, self.bide(0, -1, counter=3)),
                        (BIDE, merge(self.bide(0, -1, counter=3), {'substitute_hp': [((0, 0), 80)]}))])
        s = s._replace(future_counter=s.future_counter.at[:, 0].set(1),
                       future_move=s.future_move.at[:, 0].set(futuresight_id),
                       future_damage=s.future_damage.at[:, 0].set(55),
                       future_source=s.future_source.at[:, 0].set(2))
        c = self.chance(2)._replace(delayed_accuracy=j.zeros((2, 2), j.int32))
        out = self.step(s, j.zeros((2, 2), j.int32), table, c).state
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [265, 320])
        self.assertEqual(self.at(out, 'substitute_hp', 0).tolist(), [0, 25])
        self.assertEqual(self.at(out, 'bide_damage', 0).tolist(), [55, 0])
        self.assertEqual(self.at(out, 'bide_source', 0).tolist(), [2, -1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WhirlwindDepartureMirrorTests(StepHarness, unittest.TestCase):
    """engine_whirlwind_callbacks._departed mirrors entry.depart's W06 lock clears on the departing active only."""

    def test_departed_clears_departing_active_locks_and_keeps_bench(self):
        from types import SimpleNamespace
        import jax.numpy as j
        from gpu_engine import engine_whirlwind_callbacks as ww
        from gpu_engine.state import LOCK_MON_LEAVES, LOCK_SLOT_LEAVES
        L = self.locks
        for drag_side in (0, 1):
            with self.subTest(drag_side=drag_side):
                s = self.build([(TACKLE, {})])
                # Populate every lock leaf on active (slot 0) AND bench (slot 1) on drag_side, plus opposing active.
                opp = 1 - drag_side
                for name in LOCK_SLOT_LEAVES:
                    arr = (getattr(s, name).at[0, drag_side, 0, L.SLOT_BIDE].set(7)
                           .at[0, drag_side, 1, L.SLOT_LOCKEDMOVE].set(5)
                           .at[0, opp, 0, L.SLOT_ROLLOUT].set(4))
                    s = s._replace(**{name: arr})
                for name in LOCK_MON_LEAVES:
                    arr = (getattr(s, name).at[0, drag_side, 0].set(4)
                           .at[0, drag_side, 1].set(3)
                           .at[0, opp, 0].set(2))
                    s = s._replace(**{name: arr})
                # p.side is the phazer's side; _departed clears 1 - p.side == drag_side.
                after = ww._departed(SimpleNamespace(before=s, side=j.asarray([opp], j.int32)),
                                     j.asarray([1], j.int32))
                for name in LOCK_SLOT_LEAVES:
                    arr = np.asarray(getattr(after, name))
                    self.assertEqual(int(arr[0, drag_side, 0, L.SLOT_BIDE]), 0, name)
                    self.assertEqual(int(arr[0, drag_side, 1, L.SLOT_LOCKEDMOVE]), 5, name)
                    self.assertEqual(int(arr[0, opp, 0, L.SLOT_ROLLOUT]), 4, name)
                for name in LOCK_MON_LEAVES:
                    arr = np.asarray(getattr(after, name))
                    self.assertEqual(int(arr[0, drag_side, 0]), -1 if name == 'bide_source' else 0, name)
                    self.assertEqual(int(arr[0, drag_side, 1]), 3, name)
                    self.assertEqual(int(arr[0, opp, 0]), 2, name)

    # Every per-mon leaf entry.depart clears on the departing member, with its cleared value.
    EXTERNAL = ('recharge_counter', 'charge_move', 'charge_counter', 'recharge_stamp', 'charge_stamp')
    CLEARED = dict({name: 0 for name in (
        'boosts', 'volatile', 'confusion_counter', 'protect_counter', 'substitute_hp', 'choice_move', 'last_move',
        'encore_move', 'encore_counter', 'perish_counter', 'yawn_counter', 'partial_trap_counter', 'stockpile_layers',
        'locked_move', 'locked_counter', 'locked_aux', 'locked_stamp', 'lock_clock', 'bide_damage',
        'taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter',
        'fury_cutter_mult', 'fury_cutter_turns') + EXTERNAL},
        attract_source=-1, partial_trap_source=-1, bide_source=-1, lock_on_target=-1)
    # What phazing.drag itself writes after entry.depart returns.
    INSTALLED = ('active', 'active_turns', 'trapped', 'baton_pass', 'last_action_kind', 'last_action_index', 'party_order')

    def populated(self, drag_side):
        """Live values on the departing active (4), its bench ally (3) and the opposing active (2) in every such leaf."""
        s = self.build([(TACKLE, {})])
        opp = 1 - drag_side
        for name in self.CLEARED:
            leaf = getattr(s, name)
            s = s._replace(**{name: leaf.at[0, drag_side, 0].set(4).at[0, drag_side, 1].set(3).at[0, opp, 0].set(2)})
        return s._replace(active_move_actions=s.active_move_actions.at[0].set(5))

    def mirrored(self, s, drag_side):
        from types import SimpleNamespace
        import jax.numpy as j
        from gpu_engine import engine_whirlwind_callbacks as ww
        return ww._departed(SimpleNamespace(before=s, side=j.asarray([1 - drag_side], j.int32)), j.asarray([1], j.int32))

    def test_departed_clears_live_external_payloads_and_stamps_on_the_departing_member_only(self):
        for drag_side in (0, 1):
            after = self.mirrored(self.populated(drag_side), drag_side)
            for name in self.EXTERNAL:
                with self.subTest(drag_side=drag_side, leaf=name):
                    leaf = np.asarray(getattr(after, name))[0]
                    self.assertEqual((int(leaf[drag_side, 0]), int(leaf[drag_side, 1]), int(leaf[1 - drag_side, 0])),
                                     (0, 3, 2))

    def test_departed_equals_the_real_depart_and_an_omitted_clear_is_rejected(self):
        """The oracle is entry.depart itself, the call phazing.drag makes. Mutants: one leaf's clear omitted on the
        departing member, and one leaf cleared on the whole side; engine_whirlwind_callbacks.equal rejects each."""
        import jax.numpy as j
        from gpu_engine import engine_whirlwind_callbacks as ww, entry
        for drag_side in (0, 1):
            s = self.populated(drag_side)
            real = entry.depart(s, j.asarray([drag_side], j.int32), None, eligible=j.ones(1, bool))
            after = self.mirrored(s, drag_side)
            for name in s._fields:
                if name in self.INSTALLED:continue
                with self.subTest(drag_side=drag_side, leaf=name):
                    np.testing.assert_array_equal(np.asarray(getattr(after, name)), np.asarray(getattr(real, name)))
            # The state the drag hands to install: the real departure plus the drag's own installation writes.
            installed = real._replace(**{name: getattr(after, name) for name in self.INSTALLED})
            self.assertEqual(np.asarray(ww.equal(after, installed)).tolist(), [True])
            for name, cleared in self.CLEARED.items():
                with self.subTest(drag_side=drag_side, mutant=name):
                    leaf = getattr(after, name)
                    self.assertTrue(bool((np.asarray(leaf)[0, drag_side, 0] == cleared).all()))
                    omitted = after._replace(**{name: leaf.at[0, drag_side, 0].set(getattr(s, name)[0, drag_side, 0])})
                    self.assertEqual(np.asarray(ww.equal(omitted, installed)).tolist(), [False])
                    whole_side = after._replace(**{name: leaf.at[0, drag_side].set(cleared)})
                    self.assertEqual(np.asarray(ww.equal(whole_side, installed)).tolist(), [False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RequestTests(StepHarness, unittest.TestCase):
    def test_only_the_locked_slot_is_offered(self):
        from gpu_engine.state import usable_moves
        L = self.locks
        edits = merge(lock(0, L.SLOT_LOCKEDMOVE, THRASH, 1, aux=2), {'moves': [((0, 0, 1), THRASH), ((0, 0, 2), TACKLE)]})
        s = self.build([(TACKLE, edits)])
        # Slot 1 is the first slot holding the locked id (slot 2 is Tackle); a duplicate later slot is not offered.
        self.assertEqual(np.asarray(usable_moves(s))[0, 0].tolist(), [False, True, False, False])


if __name__ == '__main__':
    unittest.main()
