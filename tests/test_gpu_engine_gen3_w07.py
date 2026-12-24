"""Gen 3 batch W07 (M04 wire): Fly, Dig, Dive, Bounce, Skull Bash, Razor Wind and Sky Attack through the real step.

Wave-6 integration over W05 (tests/test_gpu_engine_gen3_int_wave6_cross.py holds the W07 x W05 / W15 / W19 cross tests).
Engine changes under test (the module gpu_engine/two_turn.py is batch M04-mod's, frozen, tested in
tests/test_gpu_engine_gen3_two_turn.py):
- gpu_engine/transition.py: MoveTable.two_turn / MoveTable.move_targets (appended after W05's multihit and held_extra,
  default None), built by tables_from_metadata (_w07_tables): the two-turn rows, the simulator-derived target column (each
  row's `target`, else the committed census src/pokezero/data/gen3_move_mechanics.json; a move in neither, an unknown
  target or a row / census disagreement raises) and the release-only Bounce / Sky Attack secondary rows. In the step: each
  member's onTryMove at the Solar Beam site (charge on the shared charge_move / charge_counter leaves, Skull Bash's Def
  +1), the MoveAborted clear, the Invulnerability event from the target's REAL charge (raw semi-invulnerable flag to
  ohko.accuracy, post-Lock-On miss removed from `hit`), Bounce's BasePower x2, the Fly / Dig / Dive final x2 through the
  X9 pair, the Dig / Dive weather immunity and the shared residual expiry;
- gpu_engine/mechanics.py: gen3_damage(final_num=1, final_den=1), the one final ModifyDamage pair (X9);
- gpu_engine/ported/m04.json: the seven moves (X24 literal), no retirement.

Simulator (Showdown 24c80eef, Gen 3 view): the members' onTryMove (data/moves.ts:5912-5922 Fly, :3600-3610 Dig,
:3765-3779 Dive, :1718-1728 Bounce, :16639-16650 Skull Bash, :14795-14805 Razor Wind, :16665-16675 Sky Attack),
twoturnmove (data/conditions.ts:287-323), the volatiles' onInvulnerability lists (Fly :5926, Bounce :1732, Dig :3617, Dive
:3786), Fly / Dig / Dive onSourceModifyDamage (:5931-5935, :3622-3626, :3791-3794), Bounce onSourceBasePower
(:1737-1741), Bounce's 30% paralysis (:1743-1746), Sky Attack's 30% flinch (:16676-16679), Dig / Dive onImmunity
(:3613-3615, :3782-3784), the Gen 3 tryMoveHit order (data/mods/gen3/scripts.ts:306-388), Sleep Talk's charge exclusion
(data/mods/gen3/moves.ts:565).

Harness: tests/test_gpu_engine_gen3_w04.py's StepHarness (jitted step_with_chance; every stat 200, HP 320, level 100,
both Normal; side 0 faster at Speed 301; no crit (draw 15), the maximum damage roll (draw 15), side 1's accuracy draw 0)
with this file's vocabulary. Hand numbers (level 100, Atk = Def = 200, roll 100, neutral, no STAB): a 40 BP hit deals
floor(42 * 40 / 50) + 2 = 35; x2 at the final stage 70; an 80 BP hit (Bounce's BasePower x2) floor(42 * 80 / 50) + 2 = 69.
"""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w04 as w04  # noqa: E402

ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w07.py'
TYPES = w04.TYPES
NORMAL, WATER, ELECTRIC, GRASS, FIGHTING, GROUND, FLYING, GHOST, DRAGON = (TYPES.index(t) for t in (
    'normal', 'water', 'electric', 'grass', 'fighting', 'ground', 'flying', 'ghost', 'dragon'))

MEMBERS = ('fly', 'dig', 'dive', 'bounce', 'skullbash', 'razorwind', 'skyattack')
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'fly', 'dig', 'dive', 'bounce', 'skullbash', 'razorwind', 'skyattack',
         'gust', 'twister', 'earthquake', 'surf', 'skyuppercut', 'thunder', 'fissure', 'solarbeam', 'curse', 'growl',
         'screech']
(STRUGGLE, SPLASH, TACKLE, FLY, DIG, DIVE, BOUNCE, SKULLBASH, RAZORWIND, SKYATTACK, GUST, TWISTER, EARTHQUAKE, SURF,
 SKYUPPERCUT, THUNDER, FISSURE, SOLARBEAM, CURSE, GROWL, SCREECH) = range(1, len(MOVES))
SAND, HAIL = 3, 4   # gpu_engine/weather.py:12
# The committed census's Gen 3 targets (src/pokezero/data/gen3_move_mechanics.json, Dex.forGen(3) move.target).
CENSUS_TARGET = {'struggle': 'randomNormal', 'splash': 'self', 'tackle': 'normal', 'fly': 'any', 'dig': 'normal',
                 'dive': 'normal', 'bounce': 'any', 'skullbash': 'normal', 'razorwind': 'allAdjacentFoes',
                 'skyattack': 'any', 'gust': 'any', 'twister': 'allAdjacentFoes', 'earthquake': 'allAdjacent',
                 'surf': 'allAdjacentFoes', 'skyuppercut': 'normal', 'thunder': 'normal', 'fissure': 'normal',
                 'solarbeam': 'normal', 'curse': 'normal', 'growl': 'allAdjacentFoes', 'screech': 'normal'}


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm04.json').read_text(encoding='utf-8'))


def metadata(*, targets=False):
    """The W07 vocabulary. Rows carry no `target` unless targets=True (then each row carries the census value): the
    table build reads the committed census for a pool generated before the row field existed."""
    def row(name, power, typ, category, accuracy, flags, pp=10):
        out = dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                   accuracy=accuracy, priority=0, flags=flags)
        if targets:
            out['target'] = CENSUS_TARGET[name]
        return out
    pm = {'protect': 1, 'mirror': 1}
    charge = dict(pm, charge=1, nosleeptalk=1)
    contact = lambda f: dict(f, contact=1)
    rows = [None,
            row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}, pp=1),
            row('splash', 0, NORMAL, 'Status', True, {}, pp=40),
            row('tackle', 35, NORMAL, 'Physical', 95, contact(pm), pp=35),
            row('fly', 70, FLYING, 'Physical', 95, contact(charge), pp=15),
            row('dig', 60, GROUND, 'Physical', 100, contact(charge)),
            row('dive', 60, WATER, 'Special', 100, contact(charge)),
            row('bounce', 85, FLYING, 'Physical', 85, contact(charge), pp=5),
            row('skullbash', 100, NORMAL, 'Physical', 100, contact(charge), pp=15),
            row('razorwind', 80, NORMAL, 'Physical', 100, charge),
            row('skyattack', 140, FLYING, 'Physical', 90, charge, pp=5),
            row('gust', 40, FLYING, 'Physical', 100, pm, pp=35),
            row('twister', 40, DRAGON, 'Special', 100, pm, pp=20),
            row('earthquake', 100, GROUND, 'Physical', 100, pm),
            row('surf', 95, WATER, 'Special', 100, pm, pp=15),
            row('skyuppercut', 85, FIGHTING, 'Physical', 90, contact(pm), pp=15),
            row('thunder', 120, ELECTRIC, 'Special', 70, pm),
            row('fissure', 0, GROUND, 'Physical', 30, pm, pp=5),
            row('solarbeam', 120, GRASS, 'Special', 100, charge),
            row('curse', 0, 0, 'Status', True, {}),
            row('growl', 0, NORMAL, 'Status', 100, pm, pp=40),
            row('screech', 0, NORMAL, 'Status', 85, pm, pp=40)]
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[FIGHTING - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=list(MOVES), abilities=['_none', 'thickfat'], items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


# --------------------------------------------------------------------------- no JAX


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m04.json (X24 literal delta): exactly the seven members, no retirement."""

    def test_literal_admission_and_sources(self):
        d = fragment_doc()
        self.assertEqual((d['schema'], d['batch']), ('pokezero.ported.fragment.v1', 'W07'))
        self.assertEqual({e['id']: (e['family'], e['source']) for e in d['moves']}, {
            'fly': ('S12', 'data/mods/gen3/moves.ts:299'), 'dig': ('S12', 'data/mods/gen3/moves.ts:197'),
            'dive': ('S12', 'data/mods/gen3/moves.ts:214'), 'bounce': ('S12', 'data/mods/gen5/moves.ts:84'),
            'skullbash': ('S13b', 'data/mods/gen5/moves.ts:766'), 'razorwind': ('S13b', 'data/mods/gen7/moves.ts:777'),
            'skyattack': ('S13b', 'data/moves.ts:16655')})
        for e in d['moves']:
            self.assertEqual(e['test'], TEST)
        self.assertEqual((d['abilities'], d['items'], d['retires']), ([], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(sorted(c['id'] for c in d['conditional']), sorted(MEMBERS))
        for c in d['conditional']:
            self.assertEqual(c['invalid_with'], {'items': ['focusband', 'kingsrock'],
                                                 'moves': ['assist', 'metronome', 'mirrormove']}, c['id'])

    def test_the_list_admits_the_seven_and_w11_retires_w02s_rules(self):
        from gpu_engine import ported
        plist = ported.load()
        self.assertIn('W07', plist.batches)
        self.assertLessEqual(set(MEMBERS), plist.moves)
        # W02's OHKO rules name fly / dig / dive / bounce beside Lock-On / Mind Reader. W07 alone keeps them; W11 (which
        # wires the Lock-On half of X6: InvulnerabilityTests below) retires all four.
        folder = ROOT / 'gpu_engine' / 'ported'
        before_w11 = ported.build([(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
                                   for p in sorted(folder.glob('*.json')) if p.name != 'm09a.json'])
        rules = {(r.batch, r.id): r for r in before_w11.rules}
        for ohko in ('fissure', 'guillotine', 'horndrill', 'sheercold'):
            named = dict(rules[('W02', ohko)].invalid_with)['move']
            self.assertLessEqual({'lockon', 'mindreader', 'fly', 'dig', 'dive', 'bounce'}, set(named), ohko)
            self.assertIn(('W02', ohko), set(plist.retired))
            self.assertNotIn(('W02', ohko), {(r.batch, r.id) for r in plist.rules})


class StepSourceTests(unittest.TestCase):
    """The appended fields, the X9 pair and the absence of any new leaf or lock function (AST; no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.transition = ast.parse(cls.source)
        cls.mechanics = ast.parse((ROOT / 'gpu_engine' / 'mechanics.py').read_text(encoding='utf-8'))
        cls.state = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        cls.entry = ast.parse((ROOT / 'gpu_engine' / 'entry.py').read_text(encoding='utf-8'))

    @staticmethod
    def fields(tree, name):
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
        return [s for s in node.body if isinstance(s, ast.AnnAssign)]

    def test_the_two_fields_follow_w05s_with_default_none(self):
        fields = self.fields(self.transition, 'MoveTable')
        names = [f.target.id for f in fields]
        at = names.index('random_power')
        self.assertEqual(names[at + 1:], ['multihit', 'held_extra', 'power_markers', 'berries', 'future_attack',
                                          'gated_moves', 'stockpile', 'locked_moves', 'two_turn', 'move_targets',
                                          'restrictions', 'markers', 'special_damage'])
        for f in fields[at + 1:]:
            self.assertIsInstance(f.value, ast.Constant);self.assertIsNone(f.value.value)

    def test_gen3_damage_appends_the_one_final_pair(self):
        fn = next(n for n in ast.walk(self.mechanics) if isinstance(n, ast.FunctionDef) and n.name == 'gen3_damage')
        names = [a.arg for a in fn.args.kwonlyargs]
        self.assertEqual(names[-2:], ['final_num', 'final_den'])
        self.assertEqual([d.value for d in fn.args.kw_defaults[-2:]], [1, 1])
        self.assertEqual(sum(1 for n in names if n.startswith('final')), 2)   # no second final keyword

    def test_every_move_hit_damage_call_passes_the_pair(self):
        calls = [n for n in ast.walk(self.transition) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == 'gen3_damage']
        hits = [c for c in calls if any(k.arg == 'power' and isinstance(k.value, ast.Name)
                                        and k.value.id in ('power', '_w05_power') for k in c.keywords)
                and not any(k.arg == 'effectiveness_num' and isinstance(k.value, ast.Name)
                            and k.value.id == '_kick_num' for k in c.keywords)]
        self.assertEqual(len(hits), 4)   # damage, damage2, damage2_cc and W05's per-hit _w05_damage (hits 3 to 5)
        for call in hits:
            kw = {k.arg: k.value for k in call.keywords}
            self.assertEqual((kw['final_num'].id, kw['final_den'].id), ('_w07_final_num', '_w07_final_den'))
        # The confusion self-hit (power 40) and W17's kick crash (_crash_full) are not move hits: no final factor.
        others = [c for c in calls if c not in hits]
        self.assertEqual(len(others), 2)
        for call in others:
            self.assertNotIn('final_num', {k.arg for k in call.keywords})

    def test_no_new_leaf_stamp_or_lock_function(self):
        """W07 adds no leaf: the charge's stamp and the mon's clock are W06's (M03.R8), and the one lock choice is
        state.get_locked_move. The step's lock functions are exactly W06's."""
        leaves = {f.target.id for f in self.fields(self.state, 'BattleState')}
        for name in ('lock', 'two_turn', 'semi_invulnerable'):
            self.assertNotIn(name, leaves)
        self.assertLessEqual({'charge_move', 'charge_counter', 'charge_stamp', 'recharge_stamp', 'lock_clock'}, leaves)
        defs = {n.name for n in ast.walk(self.transition) if isinstance(n, ast.FunctionDef)}
        self.assertEqual({d for d in defs if 'lock' in d.lower()},
                         {'_lock_put', '_lock_stamp_starts', '_lock_stamp_ends', '_lock_kick_crash', 'lock_fatigue_chance'},
                         'no second lock-choice function')
        # W17 checks Beat Up / Low Kick reachability before draws. W06 resolves the queued move before priority.
        callers = [fn.name for fn in self.transition.body if isinstance(fn, ast.FunctionDef)
                   for call in ast.walk(fn) if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                   and call.func.id == 'get_locked_move' and ast.unparse(call) == 'get_locked_move(state)']
        self.assertCountEqual(callers, ['_reachable_moves', 'step_with_chance'])

    def test_departure_clears_the_shared_charge_leaves(self):
        """entry.depart already zeroes charge_move and charge_counter on every departure (entry.py:117-121); W07 reuses
        them, so a departing two-turn holder loses its charge with no new code."""
        depart = next(n for n in ast.walk(self.entry) if isinstance(n, ast.FunctionDef) and n.name == 'depart')
        names = {n.value for n in ast.walk(depart) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertLessEqual({'charge_move', 'charge_counter'}, names)

    def test_expiry_and_abort_are_gated_on_the_two_turn_table(self):
        """The shared residual (expiry, duration 2) and the MoveAborted clear run for a two-turn table even without Solar
        Beam in the vocabulary."""
        self.assertIn('    if table.solar_beam is not None or table.two_turn is not None:\n'
                      '        # Gen 3 batch W07 (M04.R2): twoturnmove', self.source)
        self.assertIn('        if table.solar_beam is not None or table.two_turn is not None:\n'
                      '            # twoturnmove\'s onMoveAborted', self.source)
        self.assertEqual(self.source.count('charging.residual('), 1)
        # Two MoveAborted sites: an ordinary BeforeMove failure, and (W07 x W06) Bide's duration-1 fail / release.
        self.assertEqual(self.source.count('charging.clear('), 2)
        for gate in ('eligible & ~before.can_act', '_w06_bide_aborted'):
            self.assertEqual(self.source.count(f'charging.clear(work,side,eligible={gate})'), 1, gate)


# --------------------------------------------------------------------------- JAX


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from gpu_engine import mechanics, transition
        cls.t, cls.m = transition, mechanics

    def test_rows_targets_and_release_only_secondary_rows(self):
        table = self.t.tables_from_metadata(metadata())
        self.assertIsNone(self.t.MoveTable._field_defaults['two_turn'])
        self.assertIsNone(self.t.MoveTable._field_defaults['move_targets'])
        self.assertEqual(np.asarray(table.two_turn.charge).tolist(), [n in MEMBERS for n in MOVES])
        self.assertFalse(bool(np.asarray(table.two_turn.charge)[SOLARBEAM]))   # Solar Beam keeps its own module
        foe = np.asarray(table.move_targets.foe).tolist()
        self.assertEqual(foe, [False] + [CENSUS_TARGET[n] not in ('self',) for n in MOVES[1:]])
        self.assertEqual(np.asarray(table.move_targets.retarget).tolist(), [n == 'curse' for n in MOVES])
        self.assertEqual(int(table.move_targets.ghost_type), GHOST)
        chance = np.asarray(table.secondary.chance)
        status = np.asarray(table.secondary.status)
        flinch = np.asarray(table.secondary.flinch)
        self.assertEqual((int(chance[BOUNCE]), int(status[BOUNCE]), bool(flinch[BOUNCE])), (30, self.m.PAR, False))
        self.assertEqual((int(chance[SKYATTACK]), int(status[SKYATTACK]), bool(flinch[SKYATTACK])), (30, self.m.NONE, True))
        for name in ('fly', 'dig', 'dive', 'skullbash', 'razorwind'):
            self.assertEqual(int(chance[MOVES.index(name)]), 0, name)
        # The other rows are the module's own (Twister 20% flinch, Thunder 30% par).
        self.assertEqual((int(chance[TWISTER]), bool(flinch[TWISTER])), (20, True))
        self.assertEqual((int(chance[THUNDER]), int(status[THUNDER])), (30, self.m.PAR))
        # High crit kept (critical.py HIGH_CRIT).
        from gpu_engine import critical
        self.assertLessEqual({'razorwind', 'skyattack'}, set(critical.HIGH_CRIT))

    def test_row_targets_equal_to_the_census_build_the_same_table(self):
        a = self.t.tables_from_metadata(metadata())
        b = self.t.tables_from_metadata(metadata(targets=True))
        np.testing.assert_array_equal(np.asarray(a.move_targets.foe), np.asarray(b.move_targets.foe))

    def test_absent_unknown_and_disagreeing_targets_refuse(self):
        meta = metadata()
        meta['vocabulary']['moves'] = MOVES + ['notamove']
        meta['moves'] = meta['moves'] + [dict(meta['moves'][TACKLE], id='notamove')]
        with self.assertRaisesRegex(ValueError, "missing Showdown move target for real move 'notamove'"):
            self.t.tables_from_metadata(meta)
        meta['moves'][-1] = dict(meta['moves'][-1], target='bogus')
        with self.assertRaisesRegex(ValueError, "unknown Showdown move target: 'bogus'"):
            self.t.tables_from_metadata(meta)
        bad = metadata(targets=True)
        bad['moves'][FLY] = dict(bad['moves'][FLY], target='self')
        with self.assertRaisesRegex(ValueError, 'TARGET_COLUMN_MISMATCH'):
            self.t.tables_from_metadata(bad)

    def test_a_vocabulary_without_members_keeps_the_pre_w07_table(self):
        table = self.t.tables_from_metadata(w04.transition_metadata())
        self.assertIsNone(table.two_turn);self.assertIsNone(table.move_targets)


class Harness(w04.StepHarness):
    """The W04 step harness with this file's vocabulary."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.meta = metadata()
        cls.table = cls.t.tables_from_metadata(cls.meta)

    def chances(self, n, *, accuracy=0, secondary=99, foe_secondary=99, crit=15, roll=15):
        """The harness's chance block with side 0's accuracy draw and both sides' secondary rolls per lane."""
        import jax.numpy as j
        base = self.chance(n, crit=crit, roll=roll)
        draws = np.array(base.draws)
        draws[:, 0, 6] = np.broadcast_to(np.asarray(accuracy), (n,))
        sec = np.zeros((n, 2), np.int32)
        sec[:, 0] = np.broadcast_to(np.asarray(secondary), (n,))
        sec[:, 1] = np.broadcast_to(np.asarray(foe_secondary), (n,))
        return base._replace(draws=j.asarray(draws), secondary=j.asarray(sec))

    def hit(self, power, physical, *, stab=False, final=(1, 1), defense_stage=0):
        """The step's own damage function on the harness numbers (level 100, 200 / 200, neutral, roll 100)."""
        return int(np.asarray(self.m.gen3_damage(level=100, power=power, attack=200, defense=200,
            defense_stage=defense_stage, physical=physical, stab=stab, roll=100, final_num=final[0], final_den=final[1])))


def charging(move, counter=1, side=0):
    return {'charge_move': [((side, 0), move)], 'charge_counter': [((side, 0), counter)]}


FOE = w04.FOE
FASTER_FOE = w04.FASTER_FOE
merge = w04.merge


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChargeReleaseTests(Harness, unittest.TestCase):

    RELEASE = {'fly': (70, True, False), 'dig': (60, True, False), 'dive': (60, False, False),
               'bounce': (85, True, False), 'skullbash': (100, True, True), 'razorwind': (80, True, True),
               'skyattack': (140, True, False)}

    def test_each_member_charges_then_releases(self):
        """Charge turn: charge_move = the move, charge_counter 2 then 1 after the residual, no hit, PP spent, no accuracy
        draw (side 0's accuracy draw is 99: every member would miss it). Release turn (the same request: the slot is the
        lock): both leaves clear, the hit lands with accuracy draw 0, no PP. Skull Bash's Def +1 on the charge turn."""
        lanes = [(MOVES.index(n), {}) for n in MEMBERS]
        n = len(lanes)
        s = self.play(self.build(lanes), self.chances(n, accuracy=99))
        self.assertEqual(self.at(s, 'charge_move', 0).tolist(), [MOVES.index(m) for m in MEMBERS])
        self.assertEqual(self.at(s, 'charge_counter', 0).tolist(), [1] * n)
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * n)
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * n)
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 1].tolist(), [int(m == 'skullbash') for m in MEMBERS])
        from gpu_engine.state import legal_actions
        mask = np.asarray(legal_actions(s))[:, 0]
        self.assertEqual(mask[:, :4].tolist(), [[True, False, False, False]] * n)
        self.assertFalse(mask[:, 4:].any())   # trapped while charging
        s = self.play(s, self.chances(n, accuracy=0))
        self.assertEqual(self.at(s, 'charge_move', 0).tolist(), [0] * n)
        self.assertEqual(self.at(s, 'charge_counter', 0).tolist(), [0] * n)
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * n)
        want = [320 - self.hit(*self.RELEASE[m][:2], stab=self.RELEASE[m][2]) for m in MEMBERS]
        self.assertEqual(self.at(s, 'hp', 1).tolist(), want)
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 1].tolist(), [int(m == 'skullbash') for m in MEMBERS])

    def test_the_charge_turn_reads_no_accuracy_crit_roll_or_secondary_draw(self):
        lanes = [(MOVES.index(n), {}) for n in MEMBERS]
        n = len(lanes)
        state = self.build(lanes)
        base = self.play(state, self.chances(n))
        for kw in (dict(accuracy=99), dict(crit=0), dict(roll=0), dict(secondary=0)):
            other = self.play(state, self.chances(n, **kw))
            for field in base._fields:
                with self.subTest(field=field, **kw):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))

    def test_skull_bash_at_plus_six_still_charges(self):
        s = self.play(self.build([(SKULLBASH, {'boosts': [((0, 0, 1), 6)]})]), self.chances(1))
        self.assertEqual((int(self.at(s, 'charge_move', 0)[0]), int(np.asarray(s.boosts)[0, 0, 0, 1])), (SKULLBASH, 6))

    def test_solar_beam_is_unchanged(self):
        s = self.play(self.build([(SOLARBEAM, {})]), self.chances(1))
        self.assertEqual((int(self.at(s, 'charge_move', 0)[0]), int(self.at(s, 'charge_counter', 0)[0])), (SOLARBEAM, 1))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class InvulnerabilityTests(Harness, unittest.TestCase):
    """Side 0 (faster) charges a member this step; side 1 then uses the listed move on it."""

    def rows(self):
        h = self.hit
        return [
            (FLY, TACKLE, 320), (FLY, GUST, 320 - 70), (FLY, TWISTER, 320 - h(40, False, final=(2, 1))),
            (FLY, SKYUPPERCUT, 320 - h(85, True)), (FLY, THUNDER, 320 - h(120, False)), (FLY, EARTHQUAKE, 320),
            (FLY, SURF, 320), (FLY, FISSURE, 320),
            (BOUNCE, GUST, 320 - 69), (BOUNCE, TWISTER, 320 - h(80, False)), (BOUNCE, SKYUPPERCUT, 320 - h(85, True)),
            (BOUNCE, THUNDER, 320 - h(120, False)), (BOUNCE, TACKLE, 320), (BOUNCE, EARTHQUAKE, 320),
            (DIG, EARTHQUAKE, 320 - h(100, True, final=(2, 1))), (DIG, TACKLE, 320), (DIG, SURF, 320), (DIG, GUST, 320),
            (DIG, FISSURE, 320),
            (DIVE, SURF, 320 - h(95, False, final=(2, 1))), (DIVE, EARTHQUAKE, 320), (DIVE, THUNDER, 320),
            (DIVE, TACKLE, 320),
            # Controls: a non-semi-invulnerable charge is hit normally (Skull Bash's Def +1 does not touch a Special
            # hit); no charge at all.
            (SKULLBASH, SURF, 320 - h(95, False)), (RAZORWIND, GUST, 320 - 35), (SKYATTACK, EARTHQUAKE, 320 - h(100, True)),
            (SPLASH, GUST, 320 - 35), (SPLASH, EARTHQUAKE, 320 - h(100, True)), (SPLASH, FISSURE, 0),
        ]

    def test_hit_through_doubling_and_misses(self):
        rows = self.rows()
        lanes = [(own, FOE(foe)) for own, foe, _ in rows]
        s = self.play(self.build(lanes), self.chances(len(lanes)))
        got = self.at(s, 'hp', 0).tolist()
        for lane, (own, foe, want) in enumerate(rows):
            with self.subTest(holder=MOVES[own], move=MOVES[foe]):
                self.assertEqual(got[lane], want)
        # The miss still spends the attacker's PP (the move line precedes the Invulnerability event).
        self.assertEqual(np.asarray(s.pp)[:, 1, 0, 0].tolist(), [9] * len(rows))

    def test_the_literal_hand_numbers(self):
        self.assertEqual((self.hit(40, True), self.hit(40, True, final=(2, 1)), self.hit(80, True)), (35, 70, 69))

    def test_a_status_move_misses_a_semi_invulnerable_target(self):
        """Growl (allAdjacentFoes) against Fly misses (no Atk drop); against a Skull Bash charge it lands."""
        s = self.play(self.build([(FLY, FOE(GROWL)), (SKULLBASH, FOE(GROWL))]), self.chances(2))
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 0].tolist(), [0, -1])

    def test_curse_retargets_unless_ghost(self):
        """Non-Ghost Curse is declared `normal` but ModifyMove makes it `self` (data/mods/gen4/moves.ts:271-276): the
        effective column never meets the Invulnerability event; Ghost Curse keeps the foe target."""
        from gpu_engine import two_turn
        import jax.numpy as j
        t = self.table.move_targets
        got = two_turn.effective_targeted(t.foe, t.retarget, j.asarray([CURSE, CURSE, TACKLE, SPLASH]),
                                          j.asarray([False, True, False, True]))
        self.assertEqual(np.asarray(got).tolist(), [False, True, True, False])
        # Through the step: a non-Ghost Curse user against a flying foe gets its stages (+1 Atk, +1 Def, -1 Spe).
        s = self.play(self.build([(FLY, FOE(CURSE))]), self.chances(1))
        self.assertEqual(np.asarray(s.boosts)[0, 1, 0, :5].tolist(), [1, 1, 0, 0, -1])

    def test_ohko_against_a_semi_invulnerable_target(self):
        """X6, the half without Lock-On: an OHKO move misses Fly / Dig at the Invulnerability event whatever the levels;
        controls: the same user KOs an uncharged target, and a lower-level user fails the level rule (gen3/scripts.ts:
        368-377)."""
        low = {'level': [((1, 0), 50)]}
        rows = [(FLY, {}, 320), (DIG, {}, 320), (SPLASH, {}, 0), (FLY, low, 320), (DIG, low, 320), (SPLASH, low, 320)]
        lanes = [(own, merge(FOE(FISSURE), edits)) for own, edits, _ in rows]
        s = self.play(self.build(lanes), self.chances(len(lanes)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [want for *_, want in rows])

    def test_lock_on_reaches_a_semi_invulnerable_target(self):
        """X6, the Lock-On half (WIRE-RULINGS X6 Proof): side 1 holds LOCK_ON on side 0's party 0. A lower-level Fissure
        KOs a Fly / Dig target (the OHKO block, its level check included, is skipped there: gen3/scripts.ts:369) and
        Tackle hits it. Controls: no lock and a lock on another party member miss; the same locked lower-level user
        against an uncharged target still fails the level check."""
        low = {'level': [((1, 0), 50)]}
        lock = lambda target: {'volatile': [((1, 0), 8192)], 'lock_on_counter': [((1, 0), 2)],
                               'lock_on_target': [((1, 0), target)]}
        tackled = 320 - self.hit(35, True, stab=True)
        rows = [(FLY, FISSURE, merge(low, lock(0)), 0), (DIG, FISSURE, merge(low, lock(0)), 0),
                (FLY, FISSURE, low, 320), (FLY, FISSURE, merge(low, lock(2)), 320),
                (SPLASH, FISSURE, merge(low, lock(0)), 320),
                (FLY, TACKLE, lock(0), tackled), (DIG, TACKLE, lock(0), tackled), (FLY, TACKLE, lock(2), 320)]
        s = self.play(self.build([(own, merge(FOE(foe), edits)) for own, foe, edits, _ in rows]), self.chances(len(rows)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [want for *_, want in rows])

    def test_the_raw_semi_invulnerable_operand_of_the_ohko_block(self):
        """two_turn.semi_invulnerable is the RAW flag (Fly, Bounce, Dig, Dive; not Skull Bash / Razor Wind / Sky Attack /
        Solar Beam), and ohko.accuracy on such a lane returns the Accuracy-event result (sure_hit) with no level gate."""
        from gpu_engine import ohko, two_turn
        import jax.numpy as j
        charges = j.asarray([FLY, BOUNCE, DIG, DIVE, SKULLBASH, RAZORWIND, SKYATTACK, SOLARBEAM, 0])
        self.assertEqual(np.asarray(two_turn.semi_invulnerable(self.table.two_turn, charges)).tolist(),
                         [True] * 4 + [False] * 5)
        out = ohko.accuracy(self.table.ohko, j.asarray([FISSURE] * 3), j.asarray([50, 50, 100]), j.asarray([100] * 3),
                            j.asarray([0] * 3), ordinary_hit=j.asarray([True] * 3), semi_invulnerable=j.asarray([True, False, False]))
        self.assertEqual(np.asarray(out.hit).tolist(), [False, False, True])
        self.assertEqual(np.asarray(out.level_fail).tolist(), [False, True, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LifecycleTests(Harness, unittest.TestCase):

    def test_moveaborted_clears_the_charge(self):
        """Sleep (lane 0) and a flinch (lane 1: side 1 faster, Twister 20% with roll 0) abort the release: both leaves
        clear and nothing is hit. Lane 2 (control): the same Twister without the flinch; Skull Bash releases."""
        slp = {'status': [((0, 0), self.m.SLP)], 'status_counter': [((0, 0), 3)]}
        lanes = [(FLY, merge(charging(FLY), slp)),
                 (SKULLBASH, merge(charging(SKULLBASH), FASTER_FOE, FOE(TWISTER))),
                 (SKULLBASH, merge(charging(SKULLBASH), FASTER_FOE, FOE(TWISTER)))]
        s = self.play(self.build(lanes), self.chances(3, foe_secondary=[99, 0, 99]))
        self.assertEqual(self.at(s, 'charge_move', 0).tolist(), [0, 0, 0])
        self.assertEqual(self.at(s, 'charge_counter', 0).tolist(), [0, 0, 0])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320 - self.hit(100, True, stab=True)])

    def test_faint_clears_the_charge(self):
        lanes = [(SKULLBASH, merge(charging(SKULLBASH), FASTER_FOE, FOE(TACKLE), {'hp': [((0, 0), 1)]}))]
        s = self.play(self.build(lanes), self.chances(1))
        self.assertEqual((int(self.at(s, 'hp', 0)[0]), int(self.at(s, 'charge_move', 0)[0]),
                          int(self.at(s, 'charge_counter', 0)[0])), (0, 0, 0))

    def test_expiry_through_the_shared_residual(self):
        from gpu_engine import solar_beam
        import jax.numpy as j
        s = self.build([(FLY, charging(FLY, 2)), (DIG, charging(DIG, 1))])
        out = solar_beam.residual(s, eligible=j.ones(2, bool))
        self.assertEqual(self.at(out, 'charge_move', 0).tolist(), [FLY, 0])
        self.assertEqual(self.at(out, 'charge_counter', 0).tolist(), [1, 0])

    def test_the_request_and_pp_lock_for_a_move_the_user_does_not_know(self):
        """Lane 0: the charge holds Fly, which none of the active's slots holds (a called charge): the request offers
        slot 0 alone (state.usable_moves), no switch; the release executes Fly and charges no PP. Lane 1 (control): Fly in
        slot 2 is the one legal slot."""
        lanes = [(SPLASH, charging(FLY)), (SPLASH, merge(charging(FLY), {'moves': [((0, 0, 2), FLY)]}))]
        state = self.build(lanes)
        from gpu_engine.state import legal_actions
        mask = np.asarray(legal_actions(state))[:, 0]
        self.assertEqual(mask[:, :4].tolist(), [[True, False, False, False], [False, False, True, False]])
        self.assertFalse(mask[:, 4:].any())
        s = self.play(state, self.chances(2), actions=[[0, 0], [2, 0]])
        self.assertEqual(self.at(s, 'charge_move', 0).tolist(), [0, 0])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320 - self.hit(70, True)] * 2)
        self.assertEqual(np.asarray(s.pp)[:, 0, 0].tolist(), [[10, 10, 10, 10]] * 2)

    def test_dig_and_dive_holders_skip_sand_and_hail(self):
        sand = {'weather': [((), SAND)], 'weather_counter': [((), 5)]}
        hail = {'weather': [((), HAIL)], 'weather_counter': [((), 5)]}
        rows = [(DIG, sand, 320), (DIVE, sand, 320), (FLY, sand, 300), (SKULLBASH, sand, 300),
                (DIG, hail, 320), (DIVE, hail, 320), (BOUNCE, hail, 300)]
        s = self.play(self.build([(own, edits) for own, edits, _ in rows]), self.chances(len(rows)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [want for *_, want in rows])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [300] * len(rows))   # the Splash user is not immune


# Tests owed by later batches, which are not in this tree. A record, not skipped tests: the component runner
# (scripts/run_gpu_component_shard.py) counts every skip as a failure. The named batch adds each test when it lands.
# W06's two entries (the charge in the oldest-answerer lock choice; Baton Pass of a live charge with its stamp) are paid:
# tests/test_gpu_engine_gen3_w06_lifecycle.py and tests/test_gpu_engine_gen3_w07_public.py. W11's X6 entry is paid:
# InvulnerabilityTests.test_lock_on_reaches_a_semi_invulnerable_target.
PENDING_REFIT = {
    'Minimize factor multiplies into the pair':
        'W11 landed without it: Minimize\'s final factor must multiply into _w07_final_num / _w07_final_den (one pair, no '
        'second scaling). Until then admission refuses the pool (m09a.json, MINIMIZE_FINAL_PAIR_PENDING_W07)',
}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ReleaseSecondaryTests(Harness, unittest.TestCase):

    def test_bounce_paralysis_on_release_only(self):
        brn = {'status': [((1, 0), self.m.BRN)]}
        rows = [  # (edits, accuracy, secondary, foe status after)
            (charging(BOUNCE), 0, 0, self.m.PAR), (charging(BOUNCE), 0, 29, self.m.PAR),
            (charging(BOUNCE), 0, 30, self.m.NONE),
            (merge(charging(BOUNCE), brn), 0, 0, self.m.BRN),        # failure control: already statused
            (charging(BOUNCE), 99, 0, self.m.NONE),                  # the release misses (85%): nothing
            ({}, 0, 0, self.m.NONE),                                 # the charge turn: no hit, no secondary
        ]
        s = self.play(self.build([(BOUNCE, e) for e, *_ in rows]),
                      self.chances(len(rows), accuracy=[a for _, a, _, _ in rows], secondary=[x for _, _, x, _ in rows]))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [want for *_, want in rows])

    def test_sky_attack_flinch_on_release_only_and_only_moving_first(self):
        tackle = 320 - self.hit(35, True, stab=True)
        rows = [  # (edits, secondary, side 0 HP after: side 1 Tackles)
            (charging(SKYATTACK), 0, 320),                         # release first, roll 0: flinched
            (charging(SKYATTACK), 29, 320),
            (charging(SKYATTACK), 30, tackle),                     # roll 30: no flinch
            ({}, 0, tackle),                                       # charge turn: no hit, no flinch
            (merge(charging(SKYATTACK), FASTER_FOE), 0, tackle),   # moving second: the foe already moved
        ]
        lanes = [(SKYATTACK, merge(FOE(TACKLE), e)) for e, *_ in rows]
        s = self.play(self.build(lanes), self.chances(len(rows), secondary=[x for _, x, _ in rows]))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [want for *_, want in rows])


PLANNER_ACTIONS = (0, 1)   # side 0 its slot-0 move, side 1 Splash (slot 1)
PLANNER_CAP = 100_000_000


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TwoTurnPlannerTests(Harness, unittest.TestCase):
    """Both planners (chance_consumers and phase_d_chance) through plan_for_state on REAL states (X20; the W04 pattern,
    tests/test_gpu_engine_gen3_w04.py SideConditionPlannerTests). The host table carries the real SecondaryTable chance
    and status rows (tables_from_metadata), so Bounce and Sky Attack declare the shared secondary roll of their seat; the
    same table with the two W07 rows zeroed (the pre-W07 rows) does not. A root holding a member's charge is refused by
    the mapper (future_state.py UNMAPPED_CHARGE_STATE: only the Solar Beam release is mapped), so the release turn itself
    is not plannable; the charge-turn root over-declares the roll it does not read (sound: no outcome varies along it,
    ChargeReleaseTests.test_the_charge_turn_reads_no_accuracy_crit_roll_or_secondary_draw).

    transition.py and mechanics.py are source-pinned: until scripts/refresh_source_pins.py has measured the reviewed pins,
    every plan here refuses first with CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT (named in the failure message)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.host_rows = staticmethod(table)

    def root(self, lanes, *, seat=0):
        """Every mon's slots 1-3 are Splash, Growl, Screech; side 1's slot 0 Tackle unless seat=1, where the lane's
        move goes to side 1's slot 0 and side 0's slot 0 is Tackle."""
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        lane_moves = moves[:, 0, :, 0].copy()
        moves[..., 1:] = (SPLASH, GROWL, SCREECH)
        moves[:, 1, :, 0] = TACKLE
        if seat == 1:
            moves[:, 1, :, 0] = lane_moves;moves[:, 0, :, 0] = TACKLE
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    def host_table(self, *, wired=True):
        t = self.host_rows(self.meta)
        real = self.table.secondary
        chance = np.asarray(real.chance).tolist();status = np.asarray(real.status).tolist()
        if not wired:
            chance[BOUNCE] = chance[SKYATTACK] = 0;status[BOUNCE] = status[SKYATTACK] = 0
        t['secondary']['chance'], t['secondary']['status'] = chance, status
        return t

    def native(self, state, index):
        out = self.mapping.native_input_from_jax(state, index, self.meta, module=self.fake)
        self.assertIsInstance(out, self.mapping.NativeInput, getattr(out, 'gaps', out))
        return out

    def plan(self, planner, state, index, actions, *, wired=True):
        plan = planner.plan_for_state(state, index, actions, self.host_table(wired=wired), self.meta,
                                      cap=PLANNER_CAP, native_input=self.native(state, index))
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    @staticmethod
    def declared(plan):
        return {axis.coordinate for axis in plan.axes if axis.observations}

    def test_the_release_only_rolls_are_declared_in_both_planners_and_both_speed_orders(self):
        cases = [(move, speed, seat) for move in (BOUNCE, SKYATTACK, SKULLBASH) for speed in ({}, FASTER_FOE)
                 for seat in (0, 1)]
        for seat in (0, 1):
            rows = [(move, speed) for move, speed, s in cases if s == seat]
            state = self.root([(move, speed) for move, speed in rows], seat=seat)
            actions = PLANNER_ACTIONS if seat == 0 else (1, 0)
            for planner in self.planners:
                for lane, (move, speed) in enumerate(rows):
                    with self.subTest(planner=planner.__name__, move=MOVES[move], faster_foe=bool(speed), seat=seat):
                        coordinate = f'secondary.{seat}'
                        wired = self.declared(self.plan(planner, state, lane, actions))
                        before = self.declared(self.plan(planner, state, lane, actions, wired=False))
                        self.assertEqual(coordinate in wired, move != SKULLBASH)
                        self.assertNotIn(coordinate, before)

    def test_a_charged_root_is_refused_by_both_planners(self):
        state = self.root([(BOUNCE, charging(BOUNCE)), (SKYATTACK, merge(charging(SKYATTACK), FASTER_FOE))])
        for planner in self.planners:
            for lane in range(2):
                with self.subTest(planner=planner.__name__, lane=lane):
                    out = planner.plan_for_state(state, lane, PLANNER_ACTIONS, self.host_table(), self.meta,
                                                 cap=PLANNER_CAP)
                    self.assertIsInstance(out, self.mapping.Refused, getattr(out, 'gaps', out))
                    self.assertIn(('side_one.charge', 'UNMAPPED_CHARGE_STATE'), [(g.field, g.code) for g in out.gaps])


if __name__ == '__main__':
    unittest.main()
