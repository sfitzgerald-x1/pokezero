"""Gen 3 batch M16: the doubles-only ids Helping Hand and Follow Me.

Owner decision: both keep their own move ids but get no doubles-only engine state. In Gen 3 singles the simulator
gives neither any effect:
- Helping Hand (data/moves.ts:8579-8612, no gen3-gen8 mod entry) targets adjacentAlly (:8608). In singles
  getRandomTarget returns null for that target (sim/battle.ts:2537-2538), so the Gen 3 useMove prints -notarget and
  returns (data/mods/gen3/scripts.ts:190-194). runMove has already spent its PP (sim/battle-actions.ts:339).
- Follow Me (data/mods/gen3/moves.ts:303-320 over data/mods/gen5/moves.ts:258-261 over data/moves.ts:6045-6080)
  keeps the inherited onTry `return this.activePerHalf > 1` (data/moves.ts:6055-6057), which Gen 3's tryMoveHit runs
  before any effect (data/mods/gen3/scripts.ts:302-304), so its slot condition is never set. PP is spent as for any
  move.
Their priorities (5 and 3) still order the turn.

The engine has no row for either move. The generic Status path spends one PP and does nothing else, as for Splash
(admitted as a no-op by batch B00). This batch adds:
- gpu_engine/ported/m16.json: both ids as no-op moves;
- gpu_engine/move_proof_contract.py: Helping Hand's one-turn volatile in TURN_LOCAL and Gen 3 Follow Me's one-turn slot
  condition in TURN_LOCAL_SLOT. defining_state now counts both as compared, so the move proof can run them.

Checks:
- contract: defining_state and filler_allowed for both moves, and the fail-closed cases that must not change;
- fragment: the schema and the admitted ids;
- rows: no engine table gives either move a row of its own (identity against unknown ids). The one exception is the
  non-foe target column, which already listed both (gpu_engine/pressure.py NON_FOE_MOVES);
- simulator data (needs node and a built Showdown): the literals below against gpu_engine/move_proof.load_facts;
- behaviour: one step per lane. Each move leaves the same state as Splash except the move id, spends exactly one PP,
  and its priority makes it act before a faster-ordered foe's move.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH = ('helpinghand', 'followme')
FRAGMENT = ROOT / 'gpu_engine' / 'ported' / 'm16.json'

# The simulator's Gen 3 view of each member (Dex.forGen(3): the gen3 mod entry over the inherited ones).
SIMULATOR = {
    # data/moves.ts:8579-8612: accuracy true :8581, basePower 0 :8582, Status :8583, pp 20 :8585, priority 5 :8586,
    # flags :8587, volatileStatus 'helpinghand' :8588, target adjacentAlly :8608, Normal :8609. No mod entry in
    # data/mods/gen3-gen8/moves.ts.
    'helpinghand': dict(accuracy=True, basePower=0, category='Status', pp=20, priority=5, target='adjacentAlly',
                        type='Normal', flags={'bypasssub': 1, 'noassist': 1, 'failcopycat': 1},
                        volatileStatus='helpinghand', slotCondition=None, sideCondition=None),
    # data/moves.ts:6045-6080: accuracy true :6047, basePower 0 :6048, Status :6049, pp 20 :6051, flags :6053,
    # target self :6076, Normal :6077; data/mods/gen5/moves.ts:258-261 priority 3; data/mods/gen3/moves.ts:303-320
    # volatileStatus undefined :305, slotCondition 'followme' :306.
    'followme': dict(accuracy=True, basePower=0, category='Status', pp=20, priority=3, target='self', type='Normal',
                     flags={'noassist': 1, 'failcopycat': 1}, volatileStatus=None, slotCondition='followme',
                     sideCondition=None),
}
# Function-valued fields (move_proof FACTS_SCRIPT `fns`, sorted). Helping Hand: onTryHit :8589, condition onStart
# :8594, onRestart :8598, onBasePower :8603. Follow Me: inherited onTry (data/moves.ts:6055); its condition merges the
# base one with the gen3 onStart (data/mods/gen3/moves.ts:309) and onFoeRedirectTarget (:313) (sim/dex.ts:737-743).
HANDLERS = {
    'helpinghand': {'move': ['onTryHit'], 'condition': ['onBasePower', 'onRestart', 'onStart'], 'self': []},
    'followme': {'move': ['onTry'], 'condition': ['onFoeRedirectTarget', 'onStart'], 'self': []},
}


def move_facts(move_id):
    """A move dict shaped like move_proof.load_facts()['moves'][id], built from the literals above."""
    s = SIMULATOR[move_id]
    return dict(id=move_id, type=s['type'], category=s['category'], basePower=s['basePower'], accuracy=s['accuracy'],
                priority=s['priority'], pp=s['pp'], target=s['target'], flags=dict(s['flags']), status=None,
                volatileStatus=s['volatileStatus'], boosts=None, self=None, secondaries=[],
                sideCondition=s['sideCondition'], slotCondition=s['slotCondition'], pseudoWeather=None)


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


class ContractTests(unittest.TestCase):
    """move_proof_contract: what the comparison declares about the two moves' own state (pure, no JAX)."""
    def setUp(self):
        from gpu_engine import move_proof_contract as mc
        self.mc = mc

    def test_helping_hand_volatile_is_turn_local(self):
        self.assertIn('helpinghand', self.mc.TURN_LOCAL)
        self.assertNotIn('helpinghand', self.mc.MAPPED_VOLATILES)       # no engine leaf: declared, not compared
        move = move_facts('helpinghand')
        self.assertEqual(self.mc.defining_state(move), [('volatile helpinghand', True)])
        self.assertTrue(self.mc.filler_allowed(move))

    def test_follow_me_slot_condition_is_turn_local(self):
        self.assertIn('followme', self.mc.TURN_LOCAL_SLOT)
        self.assertNotIn('followme', self.mc.COMPARED_SLOT)
        move = move_facts('followme')
        self.assertEqual(self.mc.defining_state(move), [('slot condition followme', True)])
        self.assertTrue(self.mc.filler_allowed(move))

    def test_the_volatile_map_is_not_widened_for_follow_me(self):
        """Follow Me's later-generation volatile (data/moves.ts:6054) is still not compared: only the Gen 3 slot
        condition is declared one-turn."""
        self.assertNotIn('followme', self.mc.TURN_LOCAL)
        move = dict(move_facts('followme'), volatileStatus='followme', slotCondition=None)
        self.assertEqual(self.mc.defining_state(move), [('volatile followme', False)])
        self.assertFalse(self.mc.filler_allowed(move))

    def test_other_slot_and_volatile_rules_unchanged(self):
        wish = dict(move_facts('followme'), id='wish', slotCondition='Wish')
        self.assertEqual(self.mc.defining_state(wish), [('slot condition Wish', True)])
        other = dict(move_facts('followme'), id='x', slotCondition='healingwish')
        self.assertEqual(self.mc.defining_state(other), [('slot condition healingwish', False)])
        snatch = dict(move_facts('helpinghand'), id='snatch', volatileStatus='snatch', target='self')
        self.assertEqual(self.mc.defining_state(snatch), [('volatile snatch', False)])
        self.assertEqual(set(self.mc.TURN_LOCAL) - {'helpinghand'},
                         {'protect', 'endure', 'pursuit', 'stall-expiring', 'substitutebroken'})
        self.assertEqual(dict(self.mc.COMPARED_SLOT), {'wish': 'wish'})

    def test_not_compared_no_longer_names_them(self):
        text = ' '.join(self.mc.NOT_COMPARED)
        self.assertNotIn('Helping Hand', text)
        self.assertNotIn('Follow Me', text)
        for name in ('Snatch', 'Magic Coat', 'Stockpile', 'Taunt'):      # still not compared
            self.assertIn(name, text)

    def test_reasons_cite_the_simulator(self):
        self.assertIn('data/moves.ts:8592-8593', self.mc.TURN_LOCAL['helpinghand'])
        self.assertIn('sim/battle.ts:2537-2538', self.mc.TURN_LOCAL['helpinghand'])
        self.assertIn('data/mods/gen3/moves.ts:303-320', self.mc.TURN_LOCAL_SLOT['followme'])
        self.assertIn('data/moves.ts:6055-6057', self.mc.TURN_LOCAL_SLOT['followme'])


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m16.json in schema pokezero.ported.fragment.v1 (gpu_engine/ported.py)."""
    def setUp(self):
        self.doc = json.loads(FRAGMENT.read_text(encoding='utf-8'))

    def test_schema_and_members(self):
        from gpu_engine import ported
        self.assertEqual(self.doc['schema'], ported.SCHEMA)
        self.assertEqual(self.doc['batch'], 'M16')
        plist = ported.build([(FRAGMENT.name, self.doc)])
        self.assertEqual(plist.noop_moves, frozenset(BATCH))
        self.assertEqual(plist.moves, frozenset(BATCH))
        self.assertEqual((plist.abilities, plist.items, plist.rules, plist.retired), (frozenset(), frozenset(), (), ()))
        sources = {e.id: e.source for e in plist.entries}
        self.assertEqual(sources, {'helpinghand': 'data/moves.ts:8579', 'followme': 'data/mods/gen3/moves.ts:303'})
        for entry in self.doc['noop']['moves']:
            self.assertEqual(entry['test'], 'tests/test_gpu_engine_gen3_doubles_ids.py')

    def test_the_union_admits_both(self):
        from gpu_engine import ported
        self.assertIn('M16', ported.PORTED.batches)
        for move in BATCH:
            self.assertIn(move, ported.MOVES)
            self.assertIn(move, ported.PORTED.noop_moves)


TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
OTHER_MOVES = ('splash', 'tackle', 'protect', 'sleeptalk', 'encore', 'struggle')
MOVES = ['_none', *OTHER_MOVES, *BATCH]
FLAGS = {'tackle': {'protect': 1, 'contact': 1}, 'protect': {}, 'splash': {}, 'sleeptalk': {'nosleeptalk': 1},
         'encore': {'protect': 1}, 'struggle': {'contact': 1, 'protect': 1}}


def metadata(moves, flags_of):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=20, accuracy=100,
                          priority=0, flags=dict(flags_of(name))) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'pressure', 'soundproof'],
                               items=['_none', 'leftovers'], species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """No engine table holds a row for either move: with the two ids named, every name-keyed table equals the one
    where their slots hold unknown ids with the same flags. The only difference is the non-foe target column."""
    MODULES = ('effects', 'secondary', 'damage_moves', 'critical', 'sleep_talk', 'encore', 'phazing', 'focus_punch',
               'variable_moves', 'sustain', 'self_destruct', 'linked_traps', 'pursuit', 'baton', 'solar_beam')

    @classmethod
    def setUpClass(cls):
        import importlib
        named_flags = lambda name: SIMULATOR[name]['flags'] if name in SIMULATOR else FLAGS.get(name, {})
        cls.renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        back = dict(zip(cls.renamed, MOVES))
        cls.named = metadata(MOVES, named_flags)
        cls.other = metadata(cls.renamed, lambda name: named_flags(back[name]))
        cls.mod = {name: importlib.import_module(f'gpu_engine.{name}') for name in cls.MODULES + ('pressure',)}
        cls.rows = {MOVES.index(m) for m in BATCH}

    def compare(self, a_table, b_table, label):
        changed = {}
        for field in a_table._fields:
            a, b = getattr(a_table, field), getattr(b_table, field)
            if a is None or b is None:
                self.assertIs(a, b, (label, field));continue
            a, b = np.asarray(a), np.asarray(b)
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), (label, field))
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            if rows:changed[field] = rows
        return changed

    def test_no_table_row_of_their_own(self):
        for name in self.MODULES:
            with self.subTest(module=name):
                m = self.mod[name]
                self.assertEqual(self.compare(m.from_metadata(self.named), m.from_metadata(self.other), name), {})

    def test_non_foe_target_column(self):
        """Both moves were already non-foe targets in the PP-cost table (gpu_engine/pressure.py:17-26). This matches
        the simulator: Helping Hand returns before the extra-PP loop (data/mods/gen3/scripts.ts:190-194 before
        :196-210), and Follow Me's only cost target is its user (sim/pokemon.ts:868; data/mods/gen4/abilities.ts:377-379
        returns nothing when target === source)."""
        m = self.mod['pressure']
        a, b = m.from_metadata(self.named), m.from_metadata(self.other)
        self.assertEqual(self.compare(a, b, 'pressure'), {'targets_foe': self.rows})
        for move in BATCH:
            self.assertFalse(bool(np.asarray(a.targets_foe)[MOVES.index(move)]), move)

    def test_generic_flag_columns(self):
        """The flag-derived columns these moves do read: both can be picked by Gen 3 Sleep Talk, which skips only
        nosleeptalk and charge moves (data/mods/gen3/moves.ts:565), and neither carries a Protect flag."""
        st = self.mod['sleep_talk'].from_metadata(self.named)
        ef = self.mod['effects'].from_metadata(self.named)
        for move in BATCH:
            i = MOVES.index(move)
            self.assertTrue(bool(np.asarray(st.callable)[i]), move)
            self.assertFalse(bool(np.asarray(ef.protectable)[i]), move)


@unittest.skipUnless(shutil.which('node') and showdown_root(), 'requires node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 data (the oracle)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            with self.subTest(move=move):
                f = self.facts[move]
                for key, value in want.items():
                    self.assertEqual(f[key], value, key)
                self.assertEqual(f['secondaries'], [])
                self.assertIsNone(f['status'])
                self.assertIsNone(f['boosts'])

    def test_handlers(self):
        for move, want in HANDLERS.items():
            with self.subTest(move=move):
                self.assertEqual(self.facts[move]['fns'], want)

    def test_contract_on_the_simulator_rows(self):
        from gpu_engine import move_proof_contract as mc
        self.assertEqual(mc.defining_state(self.facts['helpinghand']), [('volatile helpinghand', True)])
        self.assertEqual(mc.defining_state(self.facts['followme']), [('slot condition followme', True)])


NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)
B = 9
STEP_MOVES = ['_none', 'splash', 'helpinghand', 'followme', 'tackle', 'struggle']
SPLASH, HELPINGHAND, FOLLOWME, TACKLE, STRUGGLE = range(1, 6)
STEP_TYPES = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost',
              'steel', 'fire', 'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
NORMAL = 1
# Synthetic power for the foe's attacking move (not a batch member) and Struggle.
POWER = {TACKLE: 40, STRUGGLE: 50}
PHYSICAL = {TACKLE, STRUGGLE}
ALWAYS = {SPLASH, HELPINGHAND, FOLLOWME, STRUGGLE}                       # accuracy true (SIMULATOR above)
PRIORITY = {HELPINGHAND: SIMULATOR['helpinghand']['priority'], FOLLOWME: SIMULATOR['followme']['priority']}
STEP_FLAGS = {HELPINGHAND: SIMULATOR['helpinghand']['flags'], FOLLOWME: SIMULATOR['followme']['flags'],
              TACKLE: {'protect': 1, 'contact': 1}, STRUGGLE: {'protect': 1, 'contact': 1}}
# State leaves that hold a move id.
MOVE_ID_FIELDS = ('moves', 'choice_move', 'last_move', 'encore_move', 'charge_move', 'transform_moves')
# What a move with an effect would change on either active.
SUBSTANCE = ('hp', 'status', 'status_counter', 'boosts', 'volatile', 'confusion_counter', 'substitute_hp', 'item',
             'ability', 'types', 'stats', 'protect_counter', 'disabled', 'trap_source', 'spikes', 'wish_counter',
             'weather', 'encore_counter', 'perish_counter', 'yawn_counter', 'partial_trap_counter', 'attract_source')


def step_metadata():
    rows = [None] + [{'id': name, 'source_type': 'Normal',
                      'category': 'Physical' if i in PHYSICAL else 'Status',
                      'flags': dict(STEP_FLAGS.get(i, {}))}
                     for i, name in enumerate(STEP_MOVES) if i]
    return {'vocabulary': {'moves': STEP_MOVES, 'types': STEP_TYPES, 'abilities': ['_none', 'rockhead', 'liquidooze'],
                           'items': ['_none', 'leftovers'], 'species': ['_none', 'a', 'b', 'c', 'd', 'e', 'f']},
            'moves': rows}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class GenericStatusBehaviourTests(unittest.TestCase):
    """The generic Status path changes nothing but PP for both moves (pattern: tests/test_gpu_engine_gen3_r3.py
    DrainBehaviourTests)."""
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import damage_moves, effects, items, transition
        from gpu_engine.state import BattleState, empty_state
        cls.jax, cls.j, cls.t, cls.State, cls.empty = jax, j, transition, BattleState, staticmethod(empty_state)
        meta = step_metadata();n = len(STEP_MOVES)
        cls.table = transition.MoveTable(
            j.asarray([POWER.get(i, 0) for i in range(n)], j.int32), j.asarray([NORMAL] * n, j.int32),
            j.asarray([i in PHYSICAL for i in range(n)]), j.asarray([100] * n, j.int32),
            j.asarray([i in ALWAYS for i in range(n)]), j.asarray([PRIORITY.get(i, 0) for i in range(n)], j.int32),
            j.ones((18, 18), j.int32), j.ones((18, 18), j.int32), j.array(STRUGGLE),
            effects=effects.from_metadata(meta), items=items.from_metadata(meta),
            damage_moves=damage_moves.from_metadata(meta))
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        """Side 0 faster, both actives at full 300 HP; every slot Splash unless a lane edits it. Every lane gets lane
        0's PRNG keys so that lanes can be compared leaf for leaf."""
        j = self.j;s = self.empty(B, seed=1616)
        s = s._replace(hp=j.full_like(s.hp, 300), max_hp=j.full_like(s.max_hp, 300),
            stats=j.full_like(s.stats, 200).at[..., 0].set(300).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (B, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(B, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        arrays['keys'][:] = arrays['keys'][0]
        for lane, edits in enumerate(lanes):
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        return self.State(**{k: j.asarray(v) for k, v in arrays.items()})

    def chance(self):
        """No crit, max damage roll, accuracy roll 0 (as R3's fixed block)."""
        j = self.j;draws = np.zeros((B, 2, 12), np.int32);draws[:, :, 1:3] = 99;draws[:, :, 4] = 15;draws[:, :, 5] = 15
        z = j.zeros((B, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(draws), phazing=z, secondary=j.full((B, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(B, j.int32))

    @staticmethod
    def lane(move, foe=SPLASH, slow_and_low=False):
        out = {'moves': [((0, 0, 0), move), ((1, 0, 0), foe)]}
        if slow_and_low:
            out['stats'] = [((0, 0, 5), 100)]                                  # foe (200) now moves first at priority 0
            out['hp'] = [((0, 0), 1)]
        return out

    def lanes(self):
        return [
            self.lane(SPLASH), self.lane(HELPINGHAND), self.lane(FOLLOWME),                        # 0-2: foe Splash
            self.lane(SPLASH, TACKLE), self.lane(HELPINGHAND, TACKLE), self.lane(FOLLOWME, TACKLE),  # 3-5: foe hits
            self.lane(SPLASH, TACKLE, True), self.lane(HELPINGHAND, TACKLE, True),                   # 6-8: user slower
            self.lane(FOLLOWME, TACKLE, True),
        ]

    def run_lanes(self):
        s = self.build(self.lanes())
        out = self.step(s, self.j.zeros((B, 2), self.j.int32), self.table, self.chance())
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()))
        before = {k: np.array(v) for k, v in s._asdict().items()}
        after = {k: np.array(v) for k, v in out.state._asdict().items()}
        return before, after

    @staticmethod
    def relabel(arrays, lane, move, to):
        """Lane `lane` of every leaf, with move id `move` written as `to` in the move-id leaves."""
        return {k: (np.where(v[lane] == move, to, v[lane]) if k in MOVE_ID_FIELDS else v[lane]) for k, v in arrays.items()}

    def assertSameLane(self, after, lane, base, move, to):
        got, want = self.relabel(after, lane, move, to), self.relabel(after, base, -1, -1)
        for k in want:
            with self.subTest(lane=lane, base=base, leaf=k):
                np.testing.assert_array_equal(got[k], want[k])

    def test_same_state_as_splash(self):
        _, after = self.run_lanes()
        self.assertSameLane(after, 1, 0, HELPINGHAND, SPLASH)
        self.assertSameLane(after, 2, 0, FOLLOWME, SPLASH)
        self.assertSameLane(after, 4, 3, HELPINGHAND, SPLASH)
        self.assertSameLane(after, 5, 3, FOLLOWME, SPLASH)
        self.assertSameLane(after, 8, 7, FOLLOWME, HELPINGHAND)

    def test_nothing_changes_but_pp(self):
        before, after = self.run_lanes()
        for lane in (0, 1, 2):                                                  # Splash, Helping Hand, Follow Me
            with self.subTest(lane=lane):
                for k in SUBSTANCE:
                    if k in before:
                        np.testing.assert_array_equal(after[k][lane], before[k][lane], err_msg=k)
                pp = before['pp'][lane].copy();pp[0, 0, 0] -= 1;pp[1, 0, 0] -= 1     # both actives' slot 0, one each
                np.testing.assert_array_equal(after['pp'][lane], pp)
        for lane in (4, 5):                                                     # the foe's hit lands as on Splash
            self.assertLess(int(after['hp'][lane, 0, 0]), 300)
            self.assertEqual(int(after['hp'][lane, 0, 0]), int(after['hp'][3, 0, 0]))
            self.assertEqual(int(after['pp'][lane, 0, 0, 0]), 9)

    def test_priority_orders_the_turn(self):
        """A slower user at 1 HP: Splash (priority 0) is knocked out before it acts and keeps its PP; Helping Hand
        (priority 5) and Follow Me (priority 3) act first, spend one PP, then fall to the same hit."""
        _, after = self.run_lanes()
        self.assertEqual([int(after['hp'][lane, 0, 0]) for lane in (6, 7, 8)], [0, 0, 0])
        self.assertEqual([int(after['pp'][lane, 0, 0, 0]) for lane in (6, 7, 8)], [10, 9, 9])
        self.assertEqual([int(after['pp'][lane, 1, 0, 0]) for lane in (6, 7, 8)], [9, 9, 9])


if __name__ == '__main__':
    unittest.main()
