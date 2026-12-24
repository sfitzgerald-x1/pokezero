"""Gen 3 batch W11 (M09a wire): Lock-On, Mind Reader, Foresight, Odor Sleuth and Minimize through the real step.

Integrated on wave 6 (W05, W07, W08 and the rest) and W10. Cross-batch items are real tests elsewhere: the pair on Triple
Kick's later hits (W05) and on a delayed impact (W08, X11) in tests/test_gpu_engine_gen3_int_wave7.py; the pair against Fly
and Dig, the lower-level OHKO included (W07, X6), in tests/test_gpu_engine_gen3_w07.py. Still owed: PENDING_REFIT below
(Minimize's x2 through W07's X9 pair; W21's item-aware accuracy). Nothing here was run by its author.

Engine changes under test (the module gpu_engine/markers.py is batch M09a-mod's, frozen, tested in
tests/test_gpu_engine_gen3_markers.py):
- gpu_engine/state.py: lock_on_counter and lock_on_target ([B,2,6] int32; 0 and -1 in empty_state), appended after
  W10's disable_move;
- gpu_engine/transition.py: MoveTable.markers (appended, default None) built by tables_from_metadata; Foresight's
  resolved effectiveness (markers.effectiveness) feeding the step's immunity; the pair's sure hit (markers.sure_hit_pair)
  OR-ed into always_hit and passed to ohko.accuracy(sure_hit=...); Foresight's accuracy-only evasion
  (markers.evasion_stage); the Minimize factor computed by the one helper (transition.minimize_final_pair ->
  markers.final_factor) and NOT applied yet (named refusal MINIMIZE_FINAL_PAIR_PENDING_W07); the three set
  sites; the lockon residual tick; the faint union (bits 10, 12, 13 and both leaves);
- gpu_engine/entry.py (depart_clear), gpu_engine/baton.py (BATON_VOLATILE_COPY gains LOCK_ON; baton_copy of the leaves);
- gpu_engine/ported/m09a.json: the five members, the Minimize conditional, the four W02 OHKO rules retired;
- the posterior sets (src/pokezero/set_posterior.py, gpu_engine/device_set_posterior.py): Astonish, Extrasensory and
  Needle Arm join Stomp in CONDITIONAL_POWER_MOVES;
- both chance planners (X20): Minimize's evasion +1 joins the self-boost delta; a root foresight holder adds min(e, 0).

Simulator (Showdown 24c80eef, Gen 3 view; the line numbers are the module's and WIRE-RULINGS M09a's citations):
- Lock-On data/moves.ts:10401-10432 (onTryHit :10410-10412, onHit :10414, duration 2 :10419, onSourceInvulnerability /
  onSourceAccuracy by pair :10420-10426), accuracy 100 data/mods/gen3/moves.ts:387-390, noCopy false
  data/mods/gen4/moves.ts:763-768; Mind Reader data/moves.ts:11905-11926, accuracy 100 data/mods/gen3/moves.ts:399-402;
- Foresight data/moves.ts:6098-6130 (onNegateImmunity :6118, onModifyBoost :6120-6124), Odor Sleuth :13000-13018;
- Minimize data/moves.ts:11927-11954 (x2 :11940-11944), evasion +1 data/mods/gen4/moves.ts:908-910, no Gen 3 sure hit
  data/mods/gen5/moves.ts:563-569; Gen 3 OHKO accuracy data/mods/gen3/scripts.ts:368-388.

Harness: tests/test_gpu_engine_gen3_w13.py's (320 HP, level 100, every stat 200, side 0 faster at Speed 301 uses its
slot-0 move, side 1 Splash unless stated, both Normal; no crit (draw 15), the maximum damage roll (draw 15); side 0's
accuracy draw as stated, side 1's 0).
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w11.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, GRASS, FIGHTING, POISON, GROUND, PSYCHIC, GHOST = 1, 5, 7, 8, 9, 11, 14

MEMBERS = ('lockon', 'mindreader', 'foresight', 'odorsleuth', 'minimize')
DOUBLED = ('astonish', 'extrasensory', 'needlearm', 'stomp')      # WIRE-RULINGS M09a.2
OHKO_RULES = ('W02:fissure', 'W02:guillotine', 'W02:horndrill', 'W02:sheercold')
# markers.py:56-58 (docs/gen3/g07_volatile_bits.md section 1.1).
MINIMIZE_BIT, FORESIGHT_BIT, LOCK_ON_BIT = 1024, 4096, 8192
# Proof items still owed. A record, not skipped tests: scripts/run_gpu_component_shard.py counts every skip as a failure
# (the tests/test_gpu_engine_gen3_w07.py PENDING_REFIT convention).
PENDING_REFIT = {
    'all four doubled attacks deal x2 into a minimized target':
        'X9: multiply transition.minimize_final_pair into _w07_final_num / _w07_final_den, then retire m09a.json\'s '
        'minimize conditional. Computed but not applied today; admission refuses the pool (MINIMIZE_FINAL_PAIR_PENDING_W07)',
    'item-aware accuracy beside the markers':
        'W21: Bright Powder / Lax Incense beside the sure hit and Foresight on the ordinary accuracy roll',
}


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm09a.json').read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m09a.json (X24 literal admission), no JAX."""

    def test_schema_members_conditional_and_retirements(self):
        d = fragment_doc()
        self.assertEqual(d['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(d['batch'], 'W11')
        self.assertEqual([e['id'] for e in d['moves']], list(MEMBERS))
        self.assertEqual({e['id']: e['family'] for e in d['moves']},
                         {'lockon': 'S22', 'mindreader': 'S22', 'foresight': 'S23', 'odorsleuth': 'S23',
                          'minimize': 'SG-minimize'})
        for e in d['moves']:
            self.assertEqual(e['test'], TEST)
            self.assertRegex(e['source'], r'^data/(mods/gen[3-8]/)?moves\.ts:\d+$')
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(sorted(d['retires']), sorted(OHKO_RULES))
        rule, = d['conditional']
        self.assertEqual((rule['id'], rule['kind']), ('minimize', 'move'))
        self.assertEqual(rule['invalid_with'], {'moves': sorted(DOUBLED)})
        self.assertIn('MINIMIZE_FINAL_PAIR_PENDING_W07', rule['reason'])

    def test_the_loaded_list(self):
        from gpu_engine import ported
        plist = ported.load()
        self.assertLessEqual(set(MEMBERS), plist.moves)
        self.assertLessEqual({tuple(r.split(':')) for r in OHKO_RULES}, set(plist.retired))
        # Glare's Foresight conditional (W01) is NOT retired: Glare's own Ghost immunity (effects.immune_type) does not
        # read the foresight-resolved effectiveness.
        self.assertNotIn(('W01', 'glare'), set(plist.retired))
        vocabulary = dict(moves=['_none', *MEMBERS, *DOUBLED, 'bodyslam', 'fissure', 'glare', 'fly'],
                          abilities=['_none'], items=['_none'], species=['_none', 'a'], types=TYPES)
        mv = vocabulary['moves'].index

        def member(team, slot, moves):
            ids = tuple(mv(x) for x in moves) + (0,) * (4 - len(moves))
            return ported.Member(team, slot, 1, (1, 0), ids, 0, 0)
        # Minimize beside each doubled move anywhere in the pool refuses by name; Body Slam is the negative control.
        for move in DOUBLED:
            with self.subTest(move=move):
                found = ported.unported([member(0, 0, ('minimize',)), member(1, 0, (move,))], vocabulary, ported=plist)
                self.assertIn(ported.Finding(0, 0, 'move', 'minimize', f'W11:minimize:invalid_with:move:{move}'), found)
        self.assertEqual(ported.unported([member(0, 0, ('minimize',)), member(1, 0, ('bodyslam',))], vocabulary,
                                         ported=plist), ())
        # The OHKO rows beside Lock-On / Mind Reader and beside Fly (W07) are admitted now: X6 is wired.
        self.assertEqual(ported.unported([member(0, 0, ('fissure',)), member(1, 0, ('lockon', 'mindreader', 'fly'))],
                                         vocabulary, ported=plist), ())
        # Glare beside Foresight still refuses (W01 rule kept).
        found = ported.unported([member(0, 0, ('glare',)), member(1, 0, ('foresight',))], vocabulary, ported=plist)
        self.assertIn(ported.Finding(0, 0, 'move', 'glare', 'W01:glare:invalid_with:move:foresight'), found)


class SourceTests(unittest.TestCase):
    """The appended leaves, table field, named refusal and one-mechanism rules (AST / text; no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.transition_text = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.transition = ast.parse(cls.transition_text)
        cls.state = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))

    @staticmethod
    def fields(tree, name):
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
        return [s.target.id for s in node.body if isinstance(s, ast.AnnAssign)]

    def test_leaves_follow_w10(self):
        names = self.fields(self.state, 'BattleState')
        at = names.index('disable_move')                      # W10's last leaf
        self.assertEqual(names[at + 1:at + 3], ['lock_on_counter', 'lock_on_target'])
        self.assertEqual(names.count('lock_on_counter'), 1)

    def test_markers_table_field_and_named_refusal(self):
        self.assertIn('markers', self.fields(self.transition, 'MoveTable'))
        self.assertIn("MINIMIZE_FINAL_PAIR_PENDING_W07 = 'MINIMIZE_FINAL_PAIR_PENDING_W07'", self.transition_text)
        # One helper computes the factor, and it is applied nowhere yet (PENDING_REFIT): the refit multiplies it into W07's
        # one final_num / final_den pair.
        self.assertEqual(self.transition_text.count('marker_rules.final_factor('), 1)
        uses = [line for line in self.transition_text.splitlines() if '_w11_final' in line and 'gen3_damage' in line]
        self.assertEqual(uses, [])

    def test_one_sure_hit_mechanism_by_pair(self):
        # Two sources, one function: the acting active's hit, and the stored source of a W08 delayed impact (X11).
        self.assertEqual(self.transition_text.count('marker_rules.sure_hit_pair('), 2)
        self.assertNotIn('marker_rules.sure_hit(', self.transition_text)
        self.assertIn('sure_hit=_w11_sure', self.transition_text)
        self.assertEqual(self.transition_text.count('sure_hit=_w11_delayed_sure'), 1)

    def test_no_permanent_getattr_fallback_for_the_leaves(self):
        """The engine reads the leaves unconditionally. engine_baton_pass_callbacks.py is not listed: its receipt check
        runs on reduced state fixtures without either batch's leaves, so its read is guarded, and only there."""
        for name in ('baton.py', 'entry.py', 'transition.py'):
            text = (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')
            with self.subTest(module=name):
                self.assertNotIn("hasattr(state, \"lock_on_counter\")", text)
                self.assertNotIn("hasattr(state,'lock_on_counter')", text)
                self.assertNotIn("hasattr(s,'lock_on_counter')", text)
                self.assertNotIn("getattr(state,'lock_on", text)


W11_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'lockon', 'mindreader', 'foresight', 'odorsleuth', 'minimize',
             'astonish', 'stomp', 'extrasensory', 'needlearm', 'bodyslam', 'fissure', 'protect', 'megakick', 'strength',
             'karatechop', 'batonpass']
(STRUGGLE, SPLASH, TACKLE, LOCKON, MINDREADER, FORESIGHT, ODORSLEUTH, MINIMIZE, ASTONISH, STOMP, EXTRASENSORY, NEEDLEARM,
 BODYSLAM, FISSURE, PROTECT, MEGAKICK, STRENGTH, KARATECHOP, BATONPASS) = range(1, 20)


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    contact = dict(pm, contact=1)
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, contact),
            row('lockon', 0, NORMAL, 'Status', 100, pm, pp=5),                       # gen3/moves.ts:387-390
            row('mindreader', 0, NORMAL, 'Status', 100, pm, pp=5),                   # gen3/moves.ts:399-402
            row('foresight', 0, NORMAL, 'Status', 100, dict(pm, bypasssub=1), pp=40),
            row('odorsleuth', 0, NORMAL, 'Status', 100, dict(pm, bypasssub=1), pp=40),
            row('minimize', 0, NORMAL, 'Status', True, {'snatch': 1}, pp=20),
            row('astonish', 30, GHOST, 'Physical', 100, dict(contact, minimize=1), pp=15),
            row('stomp', 65, NORMAL, 'Physical', 100, dict(contact, minimize=1), pp=20),
            row('extrasensory', 80, PSYCHIC, 'Special', 100, dict(pm, minimize=1), pp=30),
            row('needlearm', 60, GRASS, 'Physical', 100, dict(contact, minimize=1), pp=15),
            row('bodyslam', 85, NORMAL, 'Physical', 100, contact, pp=15),
            row('fissure', 0, GROUND, 'Physical', 30, pm, pp=5),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('megakick', 120, NORMAL, 'Physical', 75, contact, pp=5),
            row('strength', 80, NORMAL, 'Physical', 100, contact, pp=15),
            row('karatechop', 50, FIGHTING, 'Physical', 100, contact, pp=25),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40)]
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[FIGHTING - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=W11_MOVES, abilities=['_none', 'thickfat'], items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def LOCK(side, target, counter=2, mon=0, extra=0):
    """A preset lock: the LOCK_ON bit (with any extra bits) and both leaves on (side, mon)."""
    return {'volatile': [((side, mon), LOCK_ON_BIT | extra)], 'lock_on_counter': [((side, mon), counter)],
            'lock_on_target': [((side, mon), target)]}


FOE = lambda move: {'moves': [((1, 0, 0), move)]}
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
SUB = lambda side, hp: {'substitute_hp': [((side, 0), hp)]}
BITS = lambda side, value, mon=0: {'volatile': [((side, mon), value)]}
EVASION = lambda stage: {'boosts': [((1, 0, 6), stage)]}
LEVEL = lambda side, level: {'level': [((side, 0), level)]}
GHOST_POISON = {'types': [((1, 0, 0), GHOST), ((1, 0, 1), POISON)]}


def has(volatile, bit):
    return ((np.asarray(volatile).astype(np.uint64) & bit) != 0).tolist()


class StepHarness:
    """step_with_chance on authored states (tests/test_gpu_engine_gen3_w13.py's harness with this batch's table)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.meta = transition_metadata()
        cls.table = transition.tables_from_metadata(cls.meta)
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=1111)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0, crit=15, roll=15):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.zeros((n, 8), j.int32))

    def play(self, s, chance, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    def with_move(self, s, move, side=0):
        import jax.numpy as j
        moves = np.array(s.moves);moves[:, side, :, 0] = move
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(StepHarness, unittest.TestCase):
    def test_rows_and_empty_leaves(self):
        from gpu_engine import markers
        self.assertIsNone(self.t.MoveTable._field_defaults['markers'])
        mk = self.table.markers
        self.assertEqual(np.asarray(mk.lock_on).tolist(), [n in ('lockon', 'mindreader') for n in W11_MOVES])
        self.assertEqual(np.asarray(mk.foresight).tolist(), [n in ('foresight', 'odorsleuth') for n in W11_MOVES])
        self.assertEqual(np.asarray(mk.minimize).tolist(), [n == 'minimize' for n in W11_MOVES])
        self.assertEqual(np.asarray(mk.minimize_flag).tolist(), [n in DOUBLED for n in W11_MOVES])
        self.assertEqual(np.asarray(mk.self_boosts)[MINIMIZE].tolist(), list(markers.MINIMIZE_BOOSTS))
        s = self.empty(2, seed=1)
        np.testing.assert_array_equal(np.asarray(s.lock_on_counter), 0)
        np.testing.assert_array_equal(np.asarray(s.lock_on_target), -1)
        self.assertEqual((np.asarray(s.lock_on_counter).dtype, np.asarray(s.lock_on_target).shape),
                         (np.dtype('int32'), (2, 2, 6)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LockOnTests(StepHarness, unittest.TestCase):
    def test_both_setters_lock_the_target_pair_and_expire_after_two_residuals(self):
        """0 Lock-On, 1 Mind Reader: the user holds LOCK_ON with target = the foe's party index 0, counter 2 ticked to 1
        at this residual; at the next residual it reaches 0 and ends silently (bit cleared, target -1). 2 control."""
        lanes = [(LOCKON, {}), (MINDREADER, {}), (SPLASH, {})]
        s = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(has(self.at(s, 'volatile', 0), LOCK_ON_BIT), [True, True, False])
        self.assertEqual(self.at(s, 'lock_on_counter', 0).tolist(), [1, 1, 0])
        self.assertEqual(self.at(s, 'lock_on_target', 0).tolist(), [0, 0, -1])
        self.assertEqual(np.asarray(s.pp)[:2, 0, 0, 0].tolist(), [9, 9])
        s = self.play(self.with_move(s, SPLASH), self.chance(3))
        self.assertEqual(has(self.at(s, 'volatile', 0), LOCK_ON_BIT), [False] * 3)
        self.assertEqual(self.at(s, 'lock_on_counter', 0).tolist(), [0] * 3)
        self.assertEqual(self.at(s, 'lock_on_target', 0).tolist(), [-1] * 3)

    def test_the_next_move_is_a_sure_hit_on_the_locked_target_only(self):
        """Turn 1 Lock-On (lane 0) / Splash (lane 1); turn 2 Mega Kick (accuracy 75) with draw 90, a miss unless locked:
        lane 0 hits, lane 1 misses. Lane 2: turn 2 the foe switches to party 1 (target replacement): the lock covers
        party 0 only, so the move misses the newcomer (data/moves.ts:10421-10426 compare the Pokemon)."""
        lanes = [(LOCKON, {}), (SPLASH, {}), (LOCKON, {})]
        s = self.play(self.build(lanes), self.chance(3))
        s = self.play(self.with_move(s, MEGAKICK), self.chance(3, accuracy=90), actions=[[0, 0], [0, 0], [0, 4]])
        self.assertEqual(np.asarray(s.active)[:, 1].tolist(), [0, 0, 1])
        hp = np.asarray(s.hp)
        self.assertLess(int(hp[0, 1, 0]), 320)
        self.assertEqual(int(hp[1, 1, 0]), 320)
        self.assertEqual(int(hp[2, 1, 1]), 320)

    def test_preset_pairs(self):
        """Mega Kick, draw 90. 0 locked on party 0 (the foe active): hits. 1 locked on party 2 (not the target): misses.
        2 no lock: misses. 3 the FOE holds a lock on us: our move still misses (the source must be the holder)."""
        lanes = [(MEGAKICK, LOCK(0, 0)), (MEGAKICK, LOCK(0, 2)), (MEGAKICK, {}), (MEGAKICK, LOCK(1, 0))]
        s = self.play(self.build(lanes), self.chance(4, accuracy=90))
        hp = self.at(s, 'hp', 1).tolist()
        self.assertLess(hp[0], 320)
        self.assertEqual(hp[1:], [320, 320, 320])

    def test_repeat_fails_and_keeps_the_lock(self):
        """A user holding lockon (counter 1) uses Lock-On again: onTryHit false (data/moves.ts:10410-10412), so the
        counter is not refreshed: this residual ends it (0, -1, bit clear), where a refresh would leave 1."""
        lanes = [(LOCKON, LOCK(0, 0, counter=1)), (MINDREADER, LOCK(0, 3, counter=1))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'lock_on_counter', 0).tolist(), [0, 0])
        self.assertEqual(self.at(s, 'lock_on_target', 0).tolist(), [-1, -1])
        self.assertEqual(has(self.at(s, 'volatile', 0), LOCK_ON_BIT), [False, False])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9, 9])

    def test_protect_and_substitute_stop_the_setters(self):
        """0 / 1 the foe's Protect (priority +3) blocks Lock-On and Mind Reader; 2 / 3 an 80-HP Substitute fails them
        (no bypasssub, data/mods/gen4/moves.ts:1309-1318); 4 control."""
        lanes = [(LOCKON, FOE(PROTECT)), (MINDREADER, FOE(PROTECT)), (LOCKON, SUB(1, 80)), (MINDREADER, SUB(1, 80)),
                 (LOCKON, {})]
        s = self.play(self.build(lanes), self.chance(5))
        self.assertEqual(has(self.at(s, 'volatile', 0), LOCK_ON_BIT), [False] * 4 + [True])
        self.assertEqual(self.at(s, 'lock_on_target', 0).tolist(), [-1] * 4 + [0])

    def test_departure_faint_and_target_departure(self):
        """0 the holder switches out (action 4): its bit and leaves clear, the newcomer holds none. 1 the holder (1 HP)
        faints to a faster foe's Tackle: all three marker bits and both leaves clear (faint union). 2 the TARGET switches
        out: the holder keeps its lock (2 -> 1, target still party 0)."""
        lanes = [(SPLASH, LOCK(0, 0, extra=MINIMIZE_BIT)),
                 (SPLASH, merge(LOCK(0, 0, extra=MINIMIZE_BIT | FORESIGHT_BIT), {'hp': [((0, 0), 1)]}, FASTER_FOE,
                                FOE(TACKLE))),
                 (SPLASH, LOCK(0, 0))]
        s = self.play(self.build(lanes), self.chance(3), actions=[[4, 0], [0, 0], [0, 4]])
        counter, target, volatile = (np.asarray(s.lock_on_counter), np.asarray(s.lock_on_target), np.asarray(s.volatile))
        self.assertEqual((int(counter[0, 0, 0]), int(target[0, 0, 0]), int(volatile[0, 0, 0])), (0, -1, 0))
        self.assertEqual((int(counter[0, 0, 1]), int(target[0, 0, 1])), (0, -1))
        self.assertEqual(int(np.asarray(s.hp)[1, 0, 0]), 0)
        self.assertEqual((int(counter[1, 0, 0]), int(target[1, 0, 0])), (0, -1))
        self.assertEqual(int(volatile[1, 0, 0]) & (MINIMIZE_BIT | FORESIGHT_BIT | LOCK_ON_BIT), 0)
        self.assertEqual((int(counter[2, 0, 0]), int(target[2, 0, 0])), (1, 0))
        self.assertTrue(has(volatile[2, 0, 0], LOCK_ON_BIT))

    def test_baton_pass_copies_only_lockon_with_its_leaves(self):
        """baton.copy_to_recipient then entry.depart (the step's order): the recipient holds LOCK_ON with the same counter
        and the ORIGINAL target identity (no remap); minimize and foresight (noCopy) do not pass; the passer's leaves
        reset (X8, M09a.3)."""
        import jax.numpy as j
        from gpu_engine import baton, entry
        s = self.build([(SPLASH, LOCK(0, 3, counter=2, extra=MINIMIZE_BIT | FORESIGHT_BIT))])
        out = baton.copy_to_recipient(s, 0, j.asarray([1]), eligible=j.asarray([True]))
        self.assertEqual(int(np.asarray(out.volatile)[0, 0, 1]) & (MINIMIZE_BIT | FORESIGHT_BIT | LOCK_ON_BIT), LOCK_ON_BIT)
        self.assertEqual((int(np.asarray(out.lock_on_counter)[0, 0, 1]), int(np.asarray(out.lock_on_target)[0, 0, 1])),
                         (2, 3))
        gone = entry.depart(out, j.array([0]), None, eligible=j.array([True]))
        self.assertEqual((int(np.asarray(gone.lock_on_counter)[0, 0, 0]), int(np.asarray(gone.lock_on_target)[0, 0, 0])),
                         (0, -1))
        self.assertEqual((int(np.asarray(gone.lock_on_counter)[0, 0, 1]), int(np.asarray(gone.lock_on_target)[0, 0, 1])),
                         (2, 3))
        # Not eligible: nothing moves.
        same = baton.copy_to_recipient(s, 0, j.asarray([1]), eligible=j.asarray([False]))
        self.assertEqual(int(np.asarray(same.lock_on_target)[0, 0, 1]), -1)

    def test_baton_receipt_refuses_a_live_lock(self):
        """The Baton receipt mirror owns no lockon transfer: _quiet requires the neutral pair on each checked mon (source
        text; the full receipt harness is tests/test_gpu_engine_baton_*)."""
        text = (ROOT / 'gpu_engine' / 'engine_baton_pass_callbacks.py').read_text(encoding='utf-8')
        self.assertIn('good &= (s.lock_on_counter[r,seat,mon]==0)&(s.lock_on_target[r,seat,mon]==-1)', text)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OhkoUnderLockTests(StepHarness, unittest.TestCase):
    def test_lower_level_fails_and_higher_level_is_a_sure_hit(self):
        """Fissure. 0 locked, user level 50 < 100, draw 0: the level check fails before the Accuracy event (no damage).
        1 locked, level 100 > 50, draw 99: the sure hit replaces the roll (30 + 50 = 80 would miss): the foe faints.
        2 the same without the lock: misses. 3 no lock, draw 0: hits (control)."""
        lanes = [(FISSURE, merge(LOCK(0, 0), LEVEL(0, 50))), (FISSURE, merge(LOCK(0, 0), LEVEL(1, 50))),
                 (FISSURE, LEVEL(1, 50)), (FISSURE, LEVEL(1, 50))]
        state = self.build(lanes)
        chance = self.chance(4, accuracy=99)
        import jax.numpy as j
        draws = np.array(chance.draws);draws[0, 0, 6] = 0;draws[3, 0, 6] = 0
        s = self.play(state, chance._replace(draws=j.asarray(draws)))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 0, 320, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ForesightTests(StepHarness, unittest.TestCase):
    def test_dual_type_ghost_loses_normal_and_fighting_immunity(self):
        """Ghost/Poison foe. 0 FORESIGHT + Strength: hits. 1 Strength without it: immune. 2 FORESIGHT + Karate Chop:
        hits. 3 Karate Chop without it: immune."""
        lanes = [(STRENGTH, merge(GHOST_POISON, BITS(1, FORESIGHT_BIT))), (STRENGTH, GHOST_POISON),
                 (KARATECHOP, merge(GHOST_POISON, BITS(1, FORESIGHT_BIT))), (KARATECHOP, GHOST_POISON)]
        s = self.play(self.build(lanes), self.chance(4))
        hp = self.at(s, 'hp', 1).tolist()
        self.assertLess(hp[0], 320);self.assertEqual(hp[1], 320)
        self.assertLess(hp[2], 320);self.assertEqual(hp[3], 320)

    def test_the_setters_through_the_step(self):
        """Turn 1 Foresight / Odor Sleuth / Splash on a Ghost/Poison foe; turn 2 Strength: hits after both setters only.
        Foresight bypasses an 80-HP Substitute (lane 3) and is blocked by Protect (lane 4)."""
        lanes = [(FORESIGHT, GHOST_POISON), (ODORSLEUTH, GHOST_POISON), (SPLASH, GHOST_POISON),
                 (FORESIGHT, merge(GHOST_POISON, SUB(1, 80))), (FORESIGHT, merge(GHOST_POISON, FOE(PROTECT)))]
        s = self.play(self.build(lanes), self.chance(5))
        self.assertEqual(has(self.at(s, 'volatile', 1), FORESIGHT_BIT), [True, True, False, True, False])
        s = self.play(self.with_move(s, STRENGTH), self.chance(5))
        hp = self.at(s, 'hp', 1).tolist()
        self.assertLess(hp[0], 320);self.assertLess(hp[1], 320);self.assertEqual(hp[2], 320)

    def test_positive_evasion_reads_zero_and_negative_stays(self):
        """Draw 90. 0 evasion +1 with FORESIGHT, Strength (100): read as 0, hits. 1 evasion +1 without it: 75, misses.
        2 evasion -1 with FORESIGHT, Mega Kick (75): the negative stage stays (75 x 4/3 = 100), hits. The stored stage is
        unchanged (+1 / -1)."""
        lanes = [(STRENGTH, merge(EVASION(1), BITS(1, FORESIGHT_BIT))), (STRENGTH, EVASION(1)),
                 (MEGAKICK, merge(EVASION(-1), BITS(1, FORESIGHT_BIT)))]
        s = self.play(self.build(lanes), self.chance(3, accuracy=90))
        hp = self.at(s, 'hp', 1).tolist()
        self.assertLess(hp[0], 320);self.assertEqual(hp[1], 320);self.assertLess(hp[2], 320)
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, 6].tolist(), [1, 1, -1])


# Using Bide is the one self-targeted move with a Gen 3 accuracy roll (100): its target is the user, so the user's OWN
# evasion and OWN foresight count, and a lock on the FOE does not (data/moves.ts:10421-10426 compare the hit's target).
# (label, own evasion, Lock-On on the foe, own foresight, the foe's foresight, Bide starts), accuracy draw 90.
BIDE_CASES = (
    ('+6 with Lock-On', 6, True, False, False, False), ('+6 without', 6, False, False, False, False),
    ('+2 with Lock-On', 2, True, False, False, False), ('+2 without', 2, False, False, False, False),
    ('+6, own foresight', 6, False, True, False, True), ('+6, own foresight, Lock-On', 6, True, True, False, True),
    ('+2, own foresight', 2, False, True, False, True), ('+6, only the foe has foresight', 6, False, False, True, False),
    ('+0', 0, False, False, False, True), ('+0 with Lock-On', 0, True, False, False, True))
BIDE_DRAW = 90
BIDE_ORACLE = r'''
const path=require('node:path');const {Battle}=require(path.join(process.argv[1],'dist/sim/battle.js'));
const cases=JSON.parse(process.argv[2]),draw=Number(process.argv[3]);
const out=cases.map(([label,evasion,lock,own,foe])=>{
  const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4]});
  const team=move=>[{name:'Snorlax',species:'Snorlax',ability:'Immunity',item:'',moves:[move],level:100,nature:'Hardy',
    evs:{hp:0,atk:0,def:0,spa:0,spd:0,spe:0},ivs:{hp:31,atk:31,def:31,spa:31,spd:31,spe:31}}];
  b.setPlayer('p1',{name:'A',team:team('bide')});b.setPlayer('p2',{name:'B',team:team('splash')});
  if(b.requestState==='teampreview')b.makeChoices('team 1','team 1');
  const p=b.p1.active[0],q=b.p2.active[0];
  p.boosts.evasion=evasion;
  if(lock&&!p.addVolatile('lockon',q))throw Error('lockon not set');
  if(own&&!p.addVolatile('foresight',q))throw Error('foresight not set');
  if(foe&&!q.addVolatile('foresight',p))throw Error('foresight not set');
  let rolls=0;b.randomChance=(n,d)=>{if(d!==100)return false;rolls++;return draw<n;};
  b.makeChoices('move bide','move splash');
  return [label,!!p.volatiles.bide,rolls];
});
process.stdout.write(JSON.stringify(out));
'''


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BideSelfAccuracyTests(StepHarness, unittest.TestCase):
    """The PR #2160 review finding, engine side and simulator side of the same BIDE_CASES."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        meta = transition_metadata()
        meta['moves'] = [*meta['moves'], dict(id='bide', base_power=0, type=NORMAL, source_type='Normal', category='Physical',
                                              pp=10, accuracy=100, priority=0,           # data/mods/gen3/moves.ts:57
                                              flags={'protect': 1, 'mirror': 1, 'contact': 1})]
        meta['vocabulary'] = dict(meta['vocabulary'], moves=[*W11_MOVES, 'bide'])
        cls.table = cls.t.tables_from_metadata(meta)

    def test_engine(self):
        from gpu_engine import locked_moves
        bide = len(W11_MOVES)
        lanes = [(bide, merge({'boosts': [((0, 0, 6), evasion)]},
                              LOCK(0, 0, extra=FORESIGHT_BIT if own else 0) if lock else BITS(0, FORESIGHT_BIT if own else 0),
                              BITS(1, FORESIGHT_BIT if foe else 0)))
                 for _, evasion, lock, own, foe, _ in BIDE_CASES]
        s = self.play(self.build(lanes), self.chance(len(lanes), accuracy=BIDE_DRAW))
        started = np.asarray(s.locked_move)[:, 0, 0, locked_moves.SLOT_BIDE] == bide
        self.assertEqual([(case[0], bool(hit)) for case, hit in zip(BIDE_CASES, started)],
                         [(case[0], case[-1]) for case in BIDE_CASES])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * len(lanes))
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 6].tolist(), [case[1] for case in BIDE_CASES])   # stored stage kept

    def test_simulator(self):
        """The pinned December simulator on the same cases: one accuracy roll per case, and the same outcomes."""
        node = os.environ.get('NODE') or shutil.which('node')
        if node is None:
            self.skipTest('node unavailable')
        from _showdown_root import engine_showdown_root_str
        got = json.loads(subprocess.check_output([node, '-e', BIDE_ORACLE, engine_showdown_root_str(),
                                                  json.dumps(BIDE_CASES), str(BIDE_DRAW)], text=True))
        self.assertEqual(got, [[case[0], case[-1], 1] for case in BIDE_CASES])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MinimizeTests(StepHarness, unittest.TestCase):
    def test_evasion_plus_one_and_the_volatile(self):
        """0 Minimize: evasion +1, minimize bit. 1 at +6: capped, the bit set. 2 already minimized: +1 again (the boost
        still applies; onRestart null keeps the volatile)."""
        lanes = [(MINIMIZE, {}), (MINIMIZE, {'boosts': [((0, 0, 6), 6)]}), (MINIMIZE, BITS(0, MINIMIZE_BIT))]
        s = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 6].tolist(), [1, 6, 1])
        self.assertEqual(has(self.at(s, 'volatile', 0), MINIMIZE_BIT), [True, True, True])

    def test_no_gen3_sure_hit_against_a_minimized_target(self):
        """A minimized foe at evasion +1, draw 90: Strength misses and Stomp misses (no onAccuracy in Gen 3,
        data/mods/gen5/moves.ts:563-569); Body Slam the same."""
        minimized = merge(EVASION(1), BITS(1, MINIMIZE_BIT))
        lanes = [(STRENGTH, minimized), (STOMP, minimized), (BODYSLAM, minimized)]
        s = self.play(self.build(lanes), self.chance(3, accuracy=90))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320])

    def test_the_named_helper_and_that_nothing_is_applied_yet(self):
        """transition.minimize_final_pair: 2/1 and pending for each doubled move into a minimized target, 1/1 into an
        ordinary one and for Body Slam. Until the X9 refit (PENDING_REFIT) the factor is NOT applied: each doubled move
        deals the same damage to a minimized and an ordinary target (no second final-stage scaling)."""
        import jax.numpy as j
        moves = j.asarray([W11_MOVES.index(m) for m in (*DOUBLED, 'bodyslam')] * 2, j.int32)
        volatile = j.asarray([MINIMIZE_BIT] * 5 + [0] * 5, j.uint32)
        num, den, pending = self.t.minimize_final_pair(self.table.markers, moves, volatile)
        self.assertEqual(np.asarray(num).tolist(), [2, 2, 2, 2, 1] + [1] * 5)
        self.assertEqual(np.asarray(den).tolist(), [1] * 10)
        self.assertEqual(np.asarray(pending).tolist(), [True] * 4 + [False] * 6)
        self.assertEqual(self.t.MINIMIZE_FINAL_PAIR_PENDING_W07, 'MINIMIZE_FINAL_PAIR_PENDING_W07')
        move_ids = [ASTONISH, STOMP, EXTRASENSORY, NEEDLEARM, BODYSLAM]
        lanes = ([(m, BITS(1, MINIMIZE_BIT)) for m in move_ids] + [(m, {}) for m in move_ids])
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        hp = self.at(s, 'hp', 1).tolist()
        self.assertEqual(hp[:5], hp[5:])
        self.assertTrue(all(h < 320 for h in hp))


class PosteriorTests(unittest.TestCase):
    """WIRE-RULINGS M09a.2 (posterior form RULED): the four doubled moves are in BOTH CONDITIONAL_POWER_MOVES sets and
    are refused against a minimized and an ordinary target; Body Slam is the negative control; a miss is no strike."""

    def test_host_set(self):
        from pokezero import set_posterior as host
        self.assertLessEqual(set(DOUBLED), set(host.CONDITIONAL_POWER_MOVES))
        self.assertNotIn('bodyslam', host.CONDITIONAL_POWER_MOVES)

    @unittest.skipUnless(HAS_JAX, 'gpu_engine.device_set_posterior requires jax')
    def test_device_set_equals_host(self):
        from pokezero import set_posterior as host
        from gpu_engine import device_set_posterior as device
        self.assertEqual(host.CONDITIONAL_POWER_MOVES, device.CONDITIONAL_POWER_MOVES)
        self.assertLessEqual(set(DOUBLED), set(device.CONDITIONAL_POWER_MOVES))

    @staticmethod
    def lines(move, *, minimized, miss=False):
        out = ['|switch|p1a: Abra|Abra, L80, M|100/100', '|switch|p2a: Snorlax|Snorlax, L70, M|100/100', '|turn|1']
        if minimized:
            out += ['|move|p1a: Abra|Minimize|p1a: Abra', '|-boost|p1a: Abra|evasion|1']
        if miss:
            out += [f'|move|p2a: Snorlax|{move}|p1a: Abra|[miss]', '|-miss|p2a: Snorlax|p1a: Abra']
        else:
            out += [f'|move|p2a: Snorlax|{move}|p1a: Abra', '|-damage|p1a: Abra|60/100']
        return out + ['|turn|2']

    def test_all_four_refused_against_minimized_and_ordinary_targets(self):
        from pokezero import set_posterior as host
        names = {'astonish': 'Astonish', 'extrasensory': 'Extrasensory', 'needlearm': 'Needle Arm', 'stomp': 'Stomp'}
        for move, shown in names.items():
            for minimized in (True, False):
                with self.subTest(move=move, minimized=minimized):
                    strike, = host.parse_strikes(self.lines(shown, minimized=minimized), 'p1')
                    self.assertEqual(strike['reason'], 'conditional-power:' + move)
                    # A miss deals nothing: no strike enters the likelihood (refused or admitted).
                    self.assertEqual(host.parse_strikes(self.lines(shown, minimized=minimized, miss=True), 'p1'), [])
        for minimized in (True, False):
            strike, = host.parse_strikes(self.lines('Body Slam', minimized=minimized), 'p1')
            self.assertFalse(str(strike['reason'] or '').startswith('conditional-power:'), strike['reason'])


class PlannerHelperTests(unittest.TestCase):
    """X20, both planners: the shared declarations as pure functions (no pins, no JAX)."""

    def test_marker_evasions_in_both_planners(self):
        from gpu_engine import chance_consumers, phase_d_chance
        zero = [[0] * 6, [0] * 6]
        seen = [[0] * 6, [FORESIGHT_BIT] + [0] * 5]
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner.MARKER_FORESIGHT_BIT, FORESIGHT_BIT)
                f = planner._marker_evasions
                table = {'markers': {'self_boosts': [[0] * 7]}}
                self.assertEqual(f(table, {'volatile': seen}, 0, [{0}, {0}], {2, -1}), (-1, 0, 2))
                self.assertEqual(f(table, {'volatile': zero}, 0, [{0}, {0}], {2, -1}), (-1, 2))
                self.assertEqual(f({'markers': None}, {'volatile': seen}, 0, [{0}, {0}], {2}), (2,))
                # A benched holder is not a participant: no cut.
                self.assertEqual(f(table, {'volatile': [[0] * 6, [0, FORESIGHT_BIT, 0, 0, 0, 0]]}, 0, [{0}, {0}], {2}),
                                 (2,))

    def test_the_two_planners_carry_the_same_w11_program(self):
        texts = [(ROOT / 'gpu_engine' / n).read_text(encoding='utf-8') for n in ('chance_consumers.py', 'phase_d_chance.py')]
        for snippet in ('delta |= {_at(t, "markers", "self_boosts", move, [0]*7)[field] for move in selected[s]}',
                        'evasions = _marker_evasions(t, data, s, participants, stages[1-s][1])',
                        'for e in evasions:'):
            for text in texts:
                self.assertEqual(text.count(snippet), 1, snippet)

        def body(text):
            tree = ast.parse(text)
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_marker_evasions')
            return ast.dump(node)
        self.assertEqual(body(texts[0]), body(texts[1]))


PLANNER_CAP = 100_000_000


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MinimizePlannerTests(StepHarness, unittest.TestCase):
    """X20 through the REAL plan_for_state of both planners: the foe's Minimize (evasion +1) before side 0's Strength,
    in both speed orders, declares the evasion +1 accuracy cut on draws.0.6; failure control (the foe uses Mega Kick, no
    evasion change) and a control whose host table carries no markers rows (the cut is then absent: the declaration is
    W11's). Minimize is self-targeted and accuracy true, so no immunity or ability control exists for it (INFERRED).
    Needs the measured source / domain pins: with stale ones plan_for_state refuses first (CONSUMER_SOURCE_DRIFT /
    CONSUMER_DOMAIN_DRIFT) and this class FAILS; it is never skipped for that."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.host_rows = staticmethod(table)

    def root(self, lanes, foe_moves):
        """Each mon's four slots name four distinct moves (future_state's DUPLICATE_MOVE_ID guard): slot 0 Strength on
        side 0 and Mega Kick on side 1, slots 1-3 Splash, Tackle, Protect; then side 1's ACTIVE slot 0 is the lane's foe
        move (Minimize, or Mega Kick as the failure control)."""
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        moves[..., 1:] = (SPLASH, TACKLE, PROTECT)
        moves[:, 0, :, 0] = STRENGTH
        moves[:, 1, :, 0] = MEGAKICK
        moves[:, 1, 0, 0] = foe_moves
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    def host_table(self, *, wired=True):
        from gpu_engine import markers
        t = self.host_rows(self.meta)
        if wired:
            real = markers.from_metadata(self.meta)
            t['markers'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        return t

    def plan(self, planner, state, index, actions, *, wired=True):
        native = self.mapping.native_input_from_jax(state, index, self.meta, module=self.fake)
        self.assertIsInstance(native, self.mapping.NativeInput, getattr(native, 'gaps', native))
        plan = planner.plan_for_state(state, index, actions, self.host_table(wired=wired), self.meta, cap=PLANNER_CAP,
                                      native_input=native)
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    @staticmethod
    def cuts(plan):
        return {o for axis in plan.law.axes if axis.coordinate == 'draws.0.6' for o in axis.observations}

    def test_both_speed_orders_and_controls(self):
        from fractions import Fraction
        from gpu_engine.finite_law import Observation
        from gpu_engine import mechanics
        # The planner's own form: Fraction(mechanics.accuracy_count(value, a, e, ...)) (chance_consumers.py accuracy).
        plus_one = Observation('less_than', Fraction(mechanics.accuracy_count(100, 0, 1)))
        lanes = [(STRENGTH, {}), (STRENGTH, FASTER_FOE), (STRENGTH, {})]
        state = self.root(lanes, [MINIMIZE, MINIMIZE, MEGAKICK])
        for planner in self.planners:
            for lane in (0, 1):
                with self.subTest(planner=planner.__name__, lane=lane):
                    self.assertIn(plus_one, self.cuts(self.plan(planner, state, lane, (0, 0))))
                    self.assertNotIn(plus_one, self.cuts(self.plan(planner, state, lane, (0, 0), wired=False)))
            with self.subTest(planner=planner.__name__, control='megakick'):
                self.assertNotIn(plus_one, self.cuts(self.plan(planner, state, 2, (0, 0))))


if __name__ == '__main__':
    unittest.main()
