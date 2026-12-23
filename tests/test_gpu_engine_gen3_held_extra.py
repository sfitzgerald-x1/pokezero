"""Gen 3 batch I4-mod: the held-item module gpu_engine/held_extra.py (Bright Powder, Lax Incense, Macho Brace, Quick
Claw, Focus Band, King's Rock, Shell Bell).

Module only: nothing here runs the step (the wire batch W21-I4-wire connects the module to gpu_engine/transition.py).

Four kinds of check:
- rows: each member's cells and the module constants against the simulator's numbers, written here as literals with
  their source lines;
- identity: with the members named, the table equals the one where their slots hold unknown names, except the
  members' own cells;
- simulator data (needs node and a built Showdown): the literals against gpu_engine/move_proof.load_facts (the Gen 3
  item handlers, and King's Rock's move list parsed from its handler);
- behaviour: the accuracy law with an accuracy item (binary64 product, then the integer test for the Q12 modifier),
  the one-modifier ModifySpe chain with Macho Brace, Quick Claw's 65535 and its -1 'no roll' sentinel, Focus Band's
  cap, draw-versus-activation, confusion self-hit and kick-crash events and its Endure / False Swipe / Substitute
  exclusions, King's Rock's chance, gates and draws (Twineedle, Bide), Shell Bell's heal, the hit selectors from
  Python ints and arrays, and the two chance streams.
"""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
BATCH_ITEMS = ('brightpowder', 'laxincense', 'machobrace', 'quickclaw', 'focusband', 'kingsrock', 'shellbell')
OTHER_ITEMS = ('leftovers', 'choiceband', 'lumberry', 'scopelens')
ITEMS = ['_none', *OTHER_ITEMS, *BATCH_ITEMS]
# Moves: listed King's Rock moves, Hidden Power (base id and a typed alias) and unlisted moves (Bite, Headbutt,
# Thunderbolt, Tickle and Twineedle are not in the Gen 3 list, data/mods/gen3/items.ts:142).
KR_MOVES_HERE = ('tackle', 'twister', 'surf', 'feintattack', 'struggle', 'hiddenpower', 'hiddenpowerfire')
OTHER_MOVES = ('bite', 'headbutt', 'thunderbolt', 'tickle', 'splash', 'twineedle')
MOVES = ['_none', *OTHER_MOVES, *KR_MOVES_HERE]

# The simulator's Gen 3 view of each member.
SIMULATOR = {
    # data/mods/gen4/items.ts:24-32: onModifyAccuracyPriority 5, `return accuracy * 0.9` (Gen 3 inherits gen4; the
    # base chainModify([3686, 4096]) at data/items.ts:677-682 is overridden).
    'brightpowder': dict(accuracy_factor=0.9, accuracy_priority=5),
    # data/mods/gen3/items.ts:164-171 `return accuracy * 0.95`; priority 5 from data/mods/gen4/items.ts:226.
    'laxincense': dict(accuracy_factor=0.95, accuracy_priority=5),
    # data/items.ts:3677-3679 onModifySpe chainModify(0.5); data/mods/gen6/items.ts:94-97 isNonstandard null.
    'machobrace': dict(speed_q12=2048),
    # data/mods/gen3/items.ts:301-306 (gen4 hooks removed); data/mods/gen3/scripts.ts:43-45 speed = 65535;
    # sim/battle.ts:1832 quickClawRoll = randomChance(1, 5).
    'quickclaw': dict(speed=65535, numerator=1, denominator=5),
    # data/items.ts:2271-2277: onDamagePriority -40, randomChance(1, 10), damage >= target.hp, return target.hp - 1.
    'focusband': dict(numerator=1, denominator=10, damage_priority=-40),
    # data/mods/gen3/items.ts:138-152: chance 10 flinch on the listed moves; onModifyMovePriority -1 (data/items.ts:3230).
    'kingsrock': dict(chance=10, move_priority=-1),
    # data/items.ts:5682-5687: onAfterMoveSecondarySelfPriority -1, heal(move.totalDamage / 8).
    'shellbell': dict(divisor=8, priority=-1),
}
# data/mods/gen3/items.ts:142, in order.
KINGS_ROCK_MOVES = (
    'aerialace', 'aeroblast', 'aircutter', 'armthrust', 'barrage', 'beatup', 'bide', 'bind', 'blastburn', 'bonerush',
    'bonemerang', 'bounce', 'brickbreak', 'bulletseed', 'clamp', 'cometpunch', 'crabhammer', 'crosschop', 'cut', 'dig',
    'dive', 'doublekick', 'doubleslap', 'doubleedge', 'dragonbreath', 'dragonclaw', 'dragonrage', 'drillpeck',
    'earthquake', 'eggbomb', 'endeavor', 'eruption', 'explosion', 'extremespeed', 'falseswipe', 'feintattack',
    'firespin', 'flail', 'fly', 'frenzyplant', 'frustration', 'furyattack', 'furycutter', 'furyswipes', 'gust',
    'hiddenpower', 'highjumpkick', 'hornattack', 'hydrocannon', 'hydropump', 'hyperbeam', 'iceball', 'iciclespear',
    'jumpkick', 'karatechop', 'leafblade', 'lowkick', 'machpunch', 'magicalleaf', 'magnitude', 'megakick', 'megapunch',
    'megahorn', 'meteormash', 'mudshot', 'muddywater', 'nightshade', 'outrage', 'overheat', 'payday', 'peck',
    'petaldance', 'pinmissile', 'poisontail', 'pound', 'psychoboost', 'psywave', 'quickattack', 'rage', 'rapidspin',
    'razorleaf', 'razorwind', 'return', 'revenge', 'reversal', 'rockblast', 'rockthrow', 'rollingkick', 'rollout',
    'sandtomb', 'scratch', 'seismictoss', 'selfdestruct', 'shadowpunch', 'shockwave', 'signalbeam', 'silverwind',
    'skullbash', 'skyattack', 'skyuppercut', 'slam', 'slash', 'snore', 'solarbeam', 'sonicboom', 'spikecannon',
    'spitup', 'steelwing', 'strength', 'struggle', 'submission', 'surf', 'swift', 'tackle', 'takedown', 'thrash',
    'triplekick', 'twister', 'uproar', 'visegrip', 'vinewhip', 'vitalthrow', 'volttackle', 'watergun', 'waterpulse',
    'waterfall', 'weatherball', 'whirlpool', 'wingattack', 'wrap',
)
# docs/gen3/g01_multi_hit.md section 3.3: the quick_claw and held_extra salts.
QUICK_CLAW_SALT = 3464101
HELD_EXTRA_SALT = 4242640
# Salts already used by ChanceInputs (gpu_engine/transition.py:457-465, :493-497) and the other g01 3.3 allocations.
OTHER_SALTS = (271828, 1618033, 1414213, 314159, 982451653, 1732050, 2236067, 2449489, 2645751, 2828427, 3162277,
               3316624, 3605551, 3741657, 3872983, 4123105, 4358898)

# Accuracy counts (rolls 0..99 that hit) at stages 0/0 with no ability, worked by hand in binary64:
# 0.9 is 0.9 + 2.2e-17 and 0.95 is 0.95 - 4.4e-17, so each product below rounds to the value shown (the error is
# under half an ulp), and the count is ceil(product) (data/mods/gen3/scripts.ts:386, sim/prng.ts:115-117).
BRIGHT_POWDER_COUNTS = {100: 90, 95: 86, 90: 81, 85: 77, 80: 72, 75: 68, 70: 63, 60: 54, 55: 50, 50: 45, 30: 27}
LAX_INCENSE_COUNTS = {100: 95, 95: 91, 90: 86, 85: 81, 80: 76, 75: 72, 70: 67, 60: 57, 55: 53, 50: 48, 30: 29}


def metadata(items, moves):
    return {'vocabulary': dict(moves=list(moves), abilities=['_none', 'serenegrace'], items=list(items),
                               species=['_none', 'a'], types=['_none', 'normal'])}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(unittest.TestCase):
    """Each member's cells and the module constants against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import held_extra
        cls.h = held_extra
        cls.t = held_extra.from_metadata(metadata(ITEMS, MOVES))

    def test_item_rows(self):
        codes = {'brightpowder': 1, 'laxincense': 2}
        self.assertEqual(np.asarray(self.t.evasion_item).tolist(), [codes.get(i, 0) for i in ITEMS])
        self.assertEqual(np.asarray(self.t.evasion_item).dtype, np.int32)
        for field, name in (('macho_brace', 'machobrace'), ('quick_claw', 'quickclaw'), ('focus_band', 'focusband'),
                            ('kings_rock', 'kingsrock'), ('shell_bell', 'shellbell')):
            with self.subTest(field=field):
                row = np.asarray(getattr(self.t, field))
                self.assertEqual(row.tolist(), [i == name for i in ITEMS])
                self.assertEqual(row.dtype, np.bool_)
                self.assertEqual(row.shape, (len(ITEMS),))

    def test_kings_rock_move_row(self):
        """Listed moves, and every Hidden Power alias (one battle id 'hiddenpower', sim/dex-moves.ts:479)."""
        row = np.asarray(self.t.kings_rock_move)
        self.assertEqual(row.tolist(), [mv in KR_MOVES_HERE for mv in MOVES])
        self.assertEqual(row.dtype, np.bool_)

    def test_module_constants_equal_the_simulator(self):
        h = self.h
        self.assertEqual(set(h.MEMBERS), set(BATCH_ITEMS))
        self.assertEqual(h.EVASION_FACTORS[h.EVASION_ITEMS['brightpowder']], SIMULATOR['brightpowder']['accuracy_factor'])
        self.assertEqual(h.EVASION_FACTORS[h.EVASION_ITEMS['laxincense']], SIMULATOR['laxincense']['accuracy_factor'])
        self.assertEqual(h.MACHO_BRACE_Q12, SIMULATOR['machobrace']['speed_q12'])
        self.assertEqual(h.MACHO_BRACE_Q12, int(0.5 * 4096))               # sim/battle.ts:2361 trunc
        self.assertEqual(h.QUICK_CLAW_SPEED, SIMULATOR['quickclaw']['speed'])
        self.assertEqual(h.QUICK_CLAW_BOUND, SIMULATOR['quickclaw']['denominator'])
        self.assertEqual(h.FOCUS_BAND_BOUND, SIMULATOR['focusband']['denominator'])
        self.assertEqual(h.KINGS_ROCK_CHANCE, SIMULATOR['kingsrock']['chance'])
        self.assertEqual(h.KINGS_ROCK_MOVES, KINGS_ROCK_MOVES)
        self.assertEqual(len(set(h.KINGS_ROCK_MOVES)), len(h.KINGS_ROCK_MOVES))
        self.assertEqual(h.SHELL_BELL_DIVISOR, SIMULATOR['shellbell']['divisor'])
        self.assertEqual(h.SPEED_CAP, 10000)                                # sim/pokemon.ts:658
        self.assertEqual(h.PARALYSIS_Q12, int(0.25 * 4096))                 # data/mods/gen4/conditions.ts:11
        self.assertEqual(h.DOUBLED_Q12, 2 * 4096)

    def test_stream_allocation(self):
        h = self.h
        self.assertEqual(h.QUICK_CLAW_SALT, QUICK_CLAW_SALT)
        self.assertEqual(h.HELD_EXTRA_SALT, HELD_EXTRA_SALT)
        self.assertFalse({h.QUICK_CLAW_SALT, h.HELD_EXTRA_SALT} & set(OTHER_SALTS))
        # Final layout [B, 2, 15]: King's Rock hits 1-6 (random(100), sim/battle-actions.ts:1403), Focus Band hits 1-6,
        # delayed, confusion self-hit, kick crash (randomChance(1, 10), data/items.ts:2273).
        self.assertEqual(h.HELD_EXTRA_WIDTH, 15)
        self.assertEqual(h.HELD_EXTRA_BOUNDS, (100, 100, 100, 100, 100, 100, 10, 10, 10, 10, 10, 10, 10, 10, 10))
        self.assertEqual(h.KINGS_ROCK_COLUMNS, (0, 1, 2, 3, 4, 5))
        self.assertEqual(h.FOCUS_BAND_COLUMNS, (6, 7, 8, 9, 10, 11))
        self.assertEqual(h.FOCUS_BAND_DELAYED_COLUMN, 12)
        self.assertEqual(h.FOCUS_BAND_CONFUSION_COLUMN, 13)
        self.assertEqual(h.FOCUS_BAND_CRASH_COLUMN, 14)
        self.assertEqual(h.NO_QUICK_CLAW_ROLL, -1)                          # sim/battle.ts:273 starts false


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_cells_change(self):
        from gpu_engine import held_extra
        named = held_extra.from_metadata(metadata(ITEMS, MOVES))
        renamed_items = [i if i not in BATCH_ITEMS else f'unknown{n}' for n, i in enumerate(ITEMS)]
        renamed_moves = [mv if mv not in KR_MOVES_HERE else f'unknown{n}' for n, mv in enumerate(MOVES)]
        other = held_extra.from_metadata(metadata(renamed_items, renamed_moves))
        allowed = {'evasion_item': {ITEMS.index('brightpowder'), ITEMS.index('laxincense')},
                   'macho_brace': {ITEMS.index('machobrace')}, 'quick_claw': {ITEMS.index('quickclaw')},
                   'focus_band': {ITEMS.index('focusband')}, 'kings_rock': {ITEMS.index('kingsrock')},
                   'shell_bell': {ITEMS.index('shellbell')},
                   'kings_rock_move': {MOVES.index(mv) for mv in KR_MOVES_HERE},
                   # Gen 3 batch W20 appended the two I3 berries; this vocabulary names neither.
                   'lansat': set(), 'starf': set()}
        self.assertEqual(set(named._fields), set(allowed))
        for field in named._fields:
            a, b = np.asarray(getattr(named, field)), np.asarray(getattr(other, field))
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]}
            self.assertEqual(rows, allowed[field], field)
            self.assertFalse(b.any(), field)                        # unknown names carry no cell


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals against the pinned simulator's Gen 3 item data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        facts = move_proof.load_facts(shutil.which('node'), showdown_root())
        cls.items, cls.moves = facts['items'], facts['moves']

    def handlers(self, item):
        self.assertIn(item, self.items)                              # a Gen 3 battle item (gen <= 3, not nonstandard)
        return self.items[item]['handlers']

    def test_bright_powder_and_lax_incense(self):
        for item in ('brightpowder', 'laxincense'):
            with self.subTest(item=item):
                h = self.handlers(item)
                self.assertEqual(int(h['onModifyAccuracyPriority']), SIMULATOR[item]['accuracy_priority'])
                src = h['onModifyAccuracy']
                factor = SIMULATOR[item]['accuracy_factor']
                self.assertRegex(src, r'accuracy\s*\*\s*' + re.escape(repr(factor)) + r'(?![0-9])')
                self.assertNotIn('chainModify', src)                 # a returned product, not a Q12 chain

    def test_macho_brace(self):
        h = self.handlers('machobrace')
        self.assertRegex(h['onModifySpe'], r'chainModify\(\s*0\.5\s*\)')

    def test_quick_claw_has_no_handler(self):
        """The Gen 3 effect lives in getActionSpeed (data/mods/gen3/scripts.ts:36-47), not in an item handler."""
        h = self.handlers('quickclaw')
        for key in ('onFractionalPriority', 'onBeforeTurn', 'onCustap'):
            self.assertNotIn(key, h)

    def test_focus_band(self):
        h = self.handlers('focusband')
        self.assertEqual(int(h['onDamagePriority']), SIMULATOR['focusband']['damage_priority'])
        src = h['onDamage']
        self.assertRegex(src, r'randomChance\(\s*1\s*,\s*10\s*\)')
        self.assertRegex(src, r'damage\s*>=\s*target\.hp')
        self.assertRegex(src, r'target\.hp\s*-\s*1')
        self.assertIn('Move', src)

    def test_kings_rock_list_and_chance(self):
        h = self.handlers('kingsrock')
        self.assertEqual(int(h['onModifyMovePriority']), SIMULATOR['kingsrock']['move_priority'])
        src = h['onModifyMove']
        listed = src[src.index('[') + 1:src.index(']')]
        names = tuple(re.findall(r'["\']([a-z0-9]+)["\']', listed))
        self.assertEqual(names, KINGS_ROCK_MOVES)
        self.assertRegex(src, r'chance:\s*10\b')
        self.assertIn('flinch', src)

    def test_kings_rock_moves_are_gen3_moves(self):
        for move in KINGS_ROCK_MOVES:
            with self.subTest(move=move):
                self.assertIn(move, self.moves)

    def test_shell_bell(self):
        h = self.handlers('shellbell')
        self.assertEqual(int(h['onAfterMoveSecondarySelfPriority']), SIMULATOR['shellbell']['priority'])
        self.assertRegex(h['onAfterMoveSecondarySelf'], r'totalDamage\s*/\s*8')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra, mechanics
        cls.j, cls.h, cls.m = j, held_extra, mechanics
        cls.t = held_extra.from_metadata(metadata(ITEMS, MOVES))

    def test_item_counts_at_neutral_stages(self):
        for base, want in BRIGHT_POWDER_COUNTS.items():
            with self.subTest(item='brightpowder', base=base):
                self.assertEqual(self.h.accuracy_count(base, 0, 0, evasion_item=1), want)
        for base, want in LAX_INCENSE_COUNTS.items():
            with self.subTest(item='laxincense', base=base):
                self.assertEqual(self.h.accuracy_count(base, 0, 0, evasion_item=2), want)

    def test_no_item_is_the_existing_law(self):
        for base in (100, 95, 85, 70, 50, 30, 0):
            for a, e in ((0, 0), (1, 0), (0, 1), (-2, 3), (6, -6)):
                for kw in ({}, {'hustle': True}, {'compound_eyes': True}, {'sand_veil': True},
                           {'hustle': True, 'sand_veil': True}):
                    self.assertEqual(self.h.accuracy_count(base, a, e, **kw), self.m.accuracy_count(base, a, e, **kw))
        self.assertTrue(np.array_equal(self.h.accuracy_counts()[0], np.asarray(self.m._ACCURACY_COUNTS, np.int32)))
        self.assertEqual(self.h.accuracy_counts().shape, (3, 6, 101, 13, 13))

    def test_integer_product_takes_the_q12_modifier(self):
        """Bright Powder's 90 is an integer, so Hustle's 3277/4096 applies: (90*3277 + 2047) // 4096 = 72
        (sim/battle.ts:946-950). Lax Incense's 95 gives 76; Sand Veil (3276) on 90 gives 72; Compound Eyes on 70*0.9 =
        63 gives 82."""
        self.assertEqual(self.h.accuracy_count(100, 0, 0, evasion_item=1, hustle=True), 72)
        self.assertEqual(self.h.accuracy_count(100, 0, 0, evasion_item=2, hustle=True), 76)
        self.assertEqual(self.h.accuracy_count(100, 0, 0, evasion_item=1, sand_veil=True), 72)
        self.assertEqual(self.h.accuracy_count(70, 0, 0, evasion_item=1, compound_eyes=True), 82)
        self.assertEqual(self.h.accuracy_count(100, 0, 0, evasion_item=1, compound_eyes=True), 100)   # 117, clamped

    def test_fractional_product_skips_the_modifier(self):
        """Evasion +1: 100 / (4/3) is 75.0 and Hustle makes it 60. 75.0 * 0.9 = 67.5 is not an integer, so runEvent
        applies no Q12 modifier and the count is ceil(67.5) = 68, more than without the item. Lax Incense: 71.25 ->
        72."""
        self.assertEqual(self.m.accuracy_count(100, 0, 1, hustle=True), 60)
        self.assertEqual(self.h.accuracy_count(100, 0, 1, evasion_item=1, hustle=True), 68)
        self.assertEqual(self.h.accuracy_count(100, 0, 1, evasion_item=1), 68)
        self.assertEqual(self.h.accuracy_count(100, 0, 1, evasion_item=2), 72)
        self.assertEqual(self.h.accuracy_count(100, -1, 0, evasion_item=1), 68)   # accuracy -1 is the same 75.0

    def test_domain_is_checked(self):
        for bad in (dict(evasion_item=3), dict(evasion_item=True)):
            with self.assertRaises(ValueError):
                self.h.accuracy_count(100, 0, 0, **bad)
        with self.assertRaises(ValueError):
            self.h.accuracy_count(101, 0, 0, evasion_item=1)

    def test_lane_function_reads_the_target_item(self):
        j = self.j
        items = [ITEMS.index(i) for i in ('brightpowder', 'brightpowder', 'laxincense', 'laxincense', '_none',
                                          '_none', 'kingsrock', 'brightpowder')]
        rolls = [89, 90, 94, 95, 99, 100 - 1, 99, 0]
        always = [False] * 7 + [True]
        got = self.h.accuracy_hit(self.t, j.asarray(items), j.asarray([100] * 8), j.asarray([0] * 8),
                                  j.asarray([0] * 8), j.asarray(rolls), always_hit=j.asarray(always))
        self.assertEqual(np.asarray(got).tolist(), [True, False, True, False, True, True, True, True])

    def test_lane_function_equals_mechanics_for_non_holders(self):
        j = self.j
        rng = np.random.default_rng(3)
        n = 256
        acc, a, e, roll = (rng.integers(0, 101, n), rng.integers(-6, 7, n), rng.integers(-6, 7, n),
                           rng.integers(0, 100, n))
        hu, ce, sv = rng.integers(0, 2, n).astype(bool), rng.integers(0, 2, n).astype(bool), rng.integers(0, 2, n).astype(bool)
        ce &= ~hu
        items = rng.choice([ITEMS.index(i) for i in ('_none', 'leftovers', 'quickclaw', 'kingsrock')], n)
        got = self.h.accuracy_hit(self.t, j.asarray(items), j.asarray(acc), j.asarray(a), j.asarray(e), j.asarray(roll),
                                  hustle=j.asarray(hu), compound_eyes=j.asarray(ce), sand_veil=j.asarray(sv))
        want = self.m.accuracy_hit(j.asarray(acc), j.asarray(a), j.asarray(e), j.asarray(roll), hustle=j.asarray(hu),
                                   compound_eyes=j.asarray(ce), sand_veil=j.asarray(sv))
        self.assertEqual(np.asarray(got).tolist(), np.asarray(want).tolist())

    def test_lane_function_literal_boundaries_for_holders(self):
        """Literal hit counts worked by hand in binary64 (data/mods/gen3/scripts.ts:342-386, sim/battle.ts:946-950),
        not taken from the module:
        - 100, evasion +1, Hustle, Bright Powder: 100 / (4/3) = 75.0; * 0.9 = 67.5, not an integer, so no Q12
          modifier; ceil -> 68.
        - 70, Compound Eyes, Bright Powder: 70 * 0.9 = 63.0 (an integer); (63*5324 + 2047) // 4096 = 82.
        - 85, accuracy +2, evasion -1, Sand Veil, Lax Incense: 85 * 5/3 * 4/3 = 188.9; * 0.95 = 179.4, not an
          integer; ceil 180, clamped to 100.
        - 55, accuracy -3, evasion +2, Hustle + Sand Veil, Lax Incense: 55 / 2 = 27.5; / (5/3) = 16.5; * 0.95 =
          15.675, not an integer; ceil -> 16.
        - 100, Hustle, Lax Incense: 100 * 0.95 = 95.0 (an integer); (95*3277 + 2047) // 4096 = 76.
        Roll count - 1 hits and roll count misses (random(100) < count)."""
        j = self.j
        cases = [(100, 0, 1, True, False, False, 'brightpowder', 68),
                 (70, 0, 0, False, True, False, 'brightpowder', 82),
                 (85, 2, -1, False, False, True, 'laxincense', 100),
                 (55, -3, 2, True, False, True, 'laxincense', 16),
                 (100, 0, 0, True, False, False, 'laxincense', 76)]
        for acc, a, e, hu, ce, sv, item, count in cases:
            code = 1 if item == 'brightpowder' else 2
            with self.subTest(case=(acc, a, e, hu, ce, sv, item)):
                self.assertEqual(self.h.accuracy_count(acc, a, e, evasion_item=code, hustle=hu, compound_eyes=ce,
                                                       sand_veil=sv), count)
                got = self.h.accuracy_hit(self.t, j.asarray([ITEMS.index(item)] * 2), j.asarray([acc] * 2),
                                          j.asarray([a] * 2), j.asarray([e] * 2), j.asarray([count - 1, count]),
                                          hustle=j.asarray([hu] * 2), compound_eyes=j.asarray([ce] * 2),
                                          sand_veil=j.asarray([sv] * 2))
                self.assertEqual(np.asarray(got).tolist(), [True, False])

    def test_jit(self):
        import jax
        j = self.j
        fn = jax.jit(lambda it, r: self.h.accuracy_hit(self.t, it, j.asarray([100, 100]), j.asarray([0, 0]),
                                                       j.asarray([0, 0]), r))
        got = fn(j.asarray([ITEMS.index('brightpowder'), ITEMS.index('_none')]), j.asarray([90, 90]))
        self.assertEqual(np.asarray(got).tolist(), [False, True])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra, mechanics
        cls.j, cls.h, cls.m = j, held_extra, mechanics
        cls.t = held_extra.from_metadata(metadata(ITEMS, MOVES))

    def speed(self, items, speeds, **kw):
        j = self.j
        return np.asarray(self.h.action_speed(self.t, j.asarray([ITEMS.index(i) for i in items]), j.asarray(speeds),
                                              **{k: j.asarray(v) for k, v in kw.items()})).tolist()

    def test_macho_brace_halves_with_showdown_rounding(self):
        """modify(101, 2048/4096) = trunc((101*2048 + 2047) / 4096) = 50 (sim/battle.ts:2365-2376)."""
        self.assertEqual(self.speed(['machobrace', 'machobrace', 'leftovers'], [101, 200, 101]), [50, 100, 101])

    def test_one_modifier_for_the_whole_chain(self):
        """Macho Brace and paralysis chain to 512/4096 and round ONCE: speed 5 gives (5*512 + 2047) >> 12 = 1, where
        two separate roundings (5 -> 2 -> 0) would give 0. With Swift Swim the chain is 4096 (101 stays 101), and with
        Swift Swim and paralysis 1024 (101 -> 25)."""
        self.assertEqual(self.speed(['machobrace'] * 4, [5, 200, 101, 101], paralyzed=[True, True, False, True],
                                    doubled=[False, False, True, True]), [1, 25, 101, 25])

    def test_equals_the_present_composition_without_the_new_items(self):
        """No Macho Brace and no active Quick Claw: entry.speed_modifier's x2, then mechanics.paralyzed_speed, as
        transition._speeds does now."""
        j = self.j
        speeds = np.arange(1, 801)
        for doubled in (False, True):
            for par in (False, True):
                want = self.m.paralyzed_speed(j.asarray(speeds) * (2 if doubled else 1), j.asarray(par))
                for item in ('_none', 'leftovers', 'quickclaw', 'focusband'):
                    got = self.h.action_speed(self.t, j.full(speeds.shape, ITEMS.index(item)), j.asarray(speeds),
                                              doubled=doubled, paralyzed=par, quick_claw_draw=1)
                    with self.subTest(doubled=doubled, par=par, item=item):
                        self.assertEqual(np.asarray(got).tolist(), np.asarray(want).tolist())

    def test_quick_claw(self):
        """65535 only for a holder in a turn whose draw is 0 (randomChance(1, 5)); -1 is 'no roll yet' (turn 0)."""
        got = self.speed(['quickclaw', 'quickclaw', 'quickclaw', 'quickclaw', 'leftovers', 'quickclaw'],
                         [100, 100, 100, 100, 100, 50], quick_claw_draw=[0, 1, 4, -1, 0, 0],
                         paralyzed=[False, False, False, False, False, True])
        self.assertEqual(got, [65535, 100, 100, 100, 100, 65535])        # paralysis does not undo it (scripts.ts:43-45)

    def test_no_roll_sentinel(self):
        """quickClawRoll starts false (sim/battle.ts:273) and the leads switch in before the first endTurn roll
        (sim/battle.ts:2000-2002, :3013-3030, :1831-1832). The sentinel is -1, not 0: with the default (no
        quick_claw_draw passed) and with -1 a holder keeps its speed; a draw of 0 would be a lucky turn."""
        self.assertEqual(self.h.NO_QUICK_CLAW_ROLL, -1)
        self.assertEqual(self.speed(['quickclaw'], [100]), [100])
        self.assertEqual(self.speed(['quickclaw', 'quickclaw'], [100, 100], quick_claw_draw=[-1, 0]), [100, 65535])

    def test_draw_kept_through_resumed_steps(self):
        """The draw changes only when a move request is answered (endTurn rolled before it, sim/battle.ts:1831-1834);
        resumed steps (replacements, suspended actions, the residual) keep the saved value. Lead entry keeps -1."""
        j = self.j
        got = self.h.turn_quick_claw_draw(j.asarray([-1, -1, 0, 0, 3]), j.asarray([4, 0, 2, 2, 0]),
                                          ordinary_turn=j.asarray([False, True, False, True, True]))
        self.assertEqual(np.asarray(got).tolist(), [-1, 0, 0, 2, 0])
        self.assertEqual(np.asarray(got).dtype, np.int32)

    def test_both_holders_tie(self):
        self.assertEqual(self.speed(['quickclaw', 'quickclaw'], [300, 20], quick_claw_draw=[0, 0]), [65535, 65535])

    def test_fainted_active(self):
        """A fainted active keeps the step's rule (its unboosted stat, here `fainted_speed`); Quick Claw still sets
        65535 because getActionSpeed has no HP check (data/mods/gen3/scripts.ts:36-47, sim/pokemon.ts:1918-1925)."""
        j = self.j
        got = self.h.action_speed(self.t, j.asarray([ITEMS.index('machobrace'), ITEMS.index('quickclaw'),
                                                     ITEMS.index('quickclaw')]), j.asarray([300, 300, 300]),
                                  alive=j.asarray([False, False, False]), fainted_speed=j.asarray([150, 150, 150]),
                                  quick_claw_draw=j.asarray([0, 0, 2]))
        self.assertEqual(np.asarray(got).tolist(), [150, 65535, 150])

    def test_cap(self):
        self.assertEqual(self.speed(['_none', 'machobrace'], [12000, 30000]), [10000, 10000])

    def test_modifier_values(self):
        j = self.j
        mb, no = ITEMS.index('machobrace'), ITEMS.index('_none')
        got = self.h.speed_modifier_q12(self.t, j.asarray([no, mb, mb, mb, mb, no]),
                                        doubled=j.asarray([False, False, True, False, True, True]),
                                        paralyzed=j.asarray([False, False, False, True, True, True]))
        self.assertEqual(np.asarray(got).tolist(), [4096, 2048, 4096, 512, 1024, 2048])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FocusBandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra
        cls.j, cls.h = j, held_extra
        cls.t = held_extra.from_metadata(metadata(ITEMS, MOVES))

    def arr(self, v, dtype=None):
        return self.j.asarray(v, dtype)

    def test_activation(self):
        fb, no = ITEMS.index('focusband'), ITEMS.index('leftovers')
        items = [fb, fb, fb, fb, fb, fb, fb, no, fb]
        hp = [100, 100, 100, 100, 100, 1, 100, 100, 0]
        damage = [100, 250, 99, 100, 100, 40, 100, 300, 50]
        roll = [0, 0, 0, 1, 9, 0, 0, 0, 0]
        enduring = [False] * 6 + [True, False, False]
        got = self.h.focus_band_event(self.t, self.arr(items), self.arr(hp), self.arr(damage), self.arr(roll),
                                      enduring=self.arr(enduring))
        # damage >= hp needed (row 2 is 99 < 100); roll 0 only; Endure first (row 6); a non-holder (row 7);
        # a fainted target (row 8).
        self.assertEqual(np.asarray(got.activated).tolist(),
                         [True, True, False, False, False, True, False, False, False])
        # The bool interface the existing callers use returns the same activation.
        plain = self.h.focus_band_activates(self.t, self.arr(items), self.arr(hp), self.arr(damage), self.arr(roll),
                                            enduring=self.arr(enduring))
        self.assertEqual(np.asarray(plain).tolist(), [True, True, False, False, False, True, False, False, False])
        # The roll is the first operand (data/items.ts:2273): every holder row with HP draws, lethal or not; Endure at
        # 100 HP leaves a truthy 99, so the handler still runs (row 6). No draw for a non-holder or at 0 HP
        # (sim/battle.ts:2139).
        self.assertEqual(np.asarray(got.drawn).tolist(), [True, True, True, True, True, True, True, False, False])

    def test_substitute_hit_never_activates(self):
        got = self.h.focus_band_event(self.t, self.arr([ITEMS.index('focusband')] * 2), self.arr([50, 50]),
                                      self.arr([80, 80]), self.arr([0, 0]), substitute_hit=self.arr([True, False]))
        self.assertEqual(np.asarray(got.activated).tolist(), [False, True])
        self.assertEqual(np.asarray(got.drawn).tolist(), [False, True])     # no Damage event on the Pokemon

    def test_non_lethal_hit_draws_without_activating(self):
        """randomChance(1, 10) runs before `damage >= target.hp` (data/items.ts:2273): a 40-damage hit on 100 HP
        with draw 0 consumes the roll and does not activate. A lethal recoil / residual (not a Move effect) also
        draws and does not activate."""
        fb = ITEMS.index('focusband')
        got = self.h.focus_band_event(self.t, self.arr([fb, fb, fb]), self.arr([100, 100, 30]),
                                      self.arr([40, 100, 45]), self.arr([0, 0, 0]),
                                      move_effect=self.arr([True, True, False]))
        self.assertEqual(np.asarray(got.drawn).tolist(), [True, True, True])
        self.assertEqual(np.asarray(got.activated).tolist(), [False, True, False])

    def test_zero_relay_at_one_hp_stops_the_handler(self):
        """Endure (priority -10, data/mods/gen4/moves.ts:434-438) returns hp - 1 before Focus Band (-40). At 1 HP
        that is 0, which stops the event (sim/battle.ts:929-937): no draw (row 0). At 50 HP it is 49: the roll is
        drawn and Focus Band sees 49 < 50, so no activation (row 1). Row 2: damage 0 into 1 HP is not lethal, so
        Endure returns nothing and the roll is drawn (a 0 initial relay does not stop the loop: only a handler's
        return does, sim/battle.ts:929). Row 3: not a Move effect, so Endure ignores it; the lethal residual at 1 HP
        draws and does not activate."""
        fb = ITEMS.index('focusband')
        got = self.h.focus_band_event(self.t, self.arr([fb, fb, fb, fb]), self.arr([1, 50, 1, 1]),
                                      self.arr([30, 80, 0, 30]), self.arr([0, 0, 0, 0]),
                                      enduring=self.arr([True, True, True, True]),
                                      move_effect=self.arr([True, True, True, False]))
        self.assertEqual(np.asarray(got.drawn).tolist(), [False, True, True, True])
        self.assertEqual(np.asarray(got.activated).tolist(), [False, False, False, False])

    def test_confusion_self_hit_survival(self):
        """Gen 3 confusion damage has effectType 'Move' (data/mods/gen4/conditions.ts:77-84; sim/battle.ts:2131,
        :2155, :2229-2238), so a confused holder at 30 HP taking a 45-damage self-hit survives at 1 HP when its own
        side's confusion column (13) is 0. Column 13 is read, not the hit-1 column 6 (set to 7 here)."""
        j = self.j
        row = j.asarray([[0, 0, 0, 0, 0, 0, 7, 7, 7, 7, 7, 7, 7, 0, 7],
                         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0]], j.int32)
        roll = self.h.focus_band_confusion_roll(row)
        self.assertEqual(np.asarray(roll).tolist(), [0, 3])
        fb = ITEMS.index('focusband')
        hp = self.arr([30, 30])
        got = self.h.focus_band_event(self.t, self.arr([fb, fb]), hp, self.arr([45, 45]), roll)
        self.assertEqual(np.asarray(got.activated).tolist(), [True, False])
        self.assertEqual(np.asarray(got.drawn).tolist(), [True, True])
        cap = self.h.capacity(hp, focus_band=got.activated)
        self.assertEqual(np.asarray(cap).tolist(), [29, 30])
        self.assertEqual(np.asarray(hp - j.minimum(cap, 45)).tolist(), [1, 0])

    def test_kick_crash_event(self):
        """The Jump Kick / High Jump Kick crash is this.damage(..., source, source, move) (data/mods/gen3/moves.ts:
        360-365, :375-380): Move damage on the user, read from its own side's crash column 14, independent of the
        hit-1 column 6 and of the confusion column 13."""
        j = self.j
        row = j.asarray([[0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5, 5, 5, 0],
                         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9]], j.int32)
        roll = self.h.focus_band_crash_roll(row)
        self.assertEqual(np.asarray(roll).tolist(), [0, 9])
        fb = ITEMS.index('focusband')
        got = self.h.focus_band_event(self.t, self.arr([fb, fb]), self.arr([20, 20]), self.arr([50, 50]), roll)
        self.assertEqual(np.asarray(got.activated).tolist(), [True, False])
        self.assertEqual(np.asarray(got.drawn).tolist(), [True, True])

    def test_capacity(self):
        """transition.py:1596 with `enduring | focus_band`: hp - 1 (0 at 1 HP), the Substitute's HP on a sub hit."""
        got = self.h.capacity(self.arr([100, 100, 1, 100, 100]), substitute_hp=self.arr([0, 0, 0, 25, 0]),
                              substitute_hit=self.arr([False, False, False, True, False]),
                              enduring=self.arr([False, True, False, False, False]),
                              focus_band=self.arr([True, False, True, True, False]))
        self.assertEqual(np.asarray(got).tolist(), [99, 99, 0, 25, 100])

    def test_rolls_by_hit(self):
        row = self.j.arange(15)[None, :] + self.j.zeros((2, 1), self.j.int32)
        want_fb = {1: 6, 2: 7, 3: 8, 4: 9, 5: 10, 6: 11}
        want_kr = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
        for hit in range(1, 7):
            self.assertEqual(np.asarray(self.h.focus_band_roll(hit, row)).tolist(), [want_fb[hit]] * 2)
            self.assertEqual(np.asarray(self.h.kings_rock_roll(hit, row)).tolist(), [want_kr[hit]] * 2)
        self.assertEqual(np.asarray(self.h.focus_band_delayed_roll(row)).tolist(), [12, 12])
        self.assertEqual(np.asarray(self.h.focus_band_confusion_roll(row)).tolist(), [13, 13])
        self.assertEqual(np.asarray(self.h.focus_band_crash_roll(row)).tolist(), [14, 14])
        for bad in (0, 7, 1.0, True):
            with self.assertRaises(ValueError):
                self.h.focus_band_roll(bad, row)
            with self.assertRaises(ValueError):
                self.h.kings_rock_roll(bad, row)

    def test_hit_selector_from_arrays(self):
        """The caller table's first row: the selector works from a traced loop index and from per-lane array
        indexing. An out-of-range array hit gives an inert roll (10 for Focus Band, 100 for King's Rock)."""
        import jax
        j = self.j
        row = j.arange(15)[None, :] + j.zeros((4, 1), j.int32)
        fb = jax.jit(lambda h, r: self.h.focus_band_roll(h, r))
        kr = jax.jit(lambda h, r: self.h.kings_rock_roll(h, r))
        self.assertEqual(np.asarray(fb(j.int32(3), row)).tolist(), [8] * 4)
        self.assertEqual(np.asarray(kr(j.int32(3), row)).tolist(), [2] * 4)
        hits = j.asarray([1, 6, 0, 7], j.int32)
        self.assertEqual(np.asarray(fb(hits, row)).tolist(), [6, 11, 10, 10])
        self.assertEqual(np.asarray(kr(hits, row)).tolist(), [0, 5, 100, 100])
        # Inside a traced loop: sum of the Focus Band columns for hits 1..6 is 6 + 7 + ... + 11 = 51.
        total = jax.lax.fori_loop(1, 7, lambda h, acc: acc + self.h.focus_band_roll(h, row), j.zeros(4, j.int32))
        self.assertEqual(np.asarray(total).tolist(), [51] * 4)
        with self.assertRaises(ValueError):
            self.h.focus_band_roll(j.asarray([1.0, 2.0]), row)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KingsRockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra
        cls.j, cls.h = j, held_extra
        cls.t = held_extra.from_metadata(metadata(ITEMS, MOVES))

    def mv(self, *names):
        return self.j.asarray([MOVES.index(n) for n in names])

    def it(self, *names):
        return self.j.asarray([ITEMS.index(n) for n in names])

    def test_chance(self):
        got = self.h.kings_rock_chance(self.t, self.it('kingsrock', 'kingsrock', 'kingsrock', 'kingsrock', 'kingsrock',
                                                       'leftovers', 'kingsrock'),
                                       self.mv('tackle', 'twister', 'hiddenpowerfire', 'bite', 'tickle', 'tackle',
                                               'surf'),
                                       serene_grace=self.j.asarray([False, False, False, False, False, False, True]))
        self.assertEqual(np.asarray(got).tolist(), [10, 10, 10, 0, 0, 0, 20])

    def test_roll_boundary_and_serene_grace(self):
        """random(100) < chance (sim/battle-actions.ts:1403-1407): 9 flinches, 10 does not; 19 with Serene Grace."""
        got = self.h.kings_rock_event(self.t, self.it(*['kingsrock'] * 4), self.mv(*['tackle'] * 4),
                                      self.j.asarray([9, 10, 19, 20]),
                                      serene_grace=self.j.asarray([False, False, True, True]))
        self.assertEqual(np.asarray(got.flinched).tolist(), [True, False, True, False])
        self.assertEqual(np.asarray(got.drawn).tolist(), [True, True, True, True])
        plain = self.h.kings_rock_flinch(self.t, self.it(*['kingsrock'] * 4), self.mv(*['tackle'] * 4),
                                         self.j.asarray([9, 10, 19, 20]),
                                         serene_grace=self.j.asarray([False, False, True, True]))
        self.assertEqual(np.asarray(plain).tolist(), [True, False, True, False])

    def test_gates(self):
        """Rows: plain, ineligible hit, fainted target, Shield Dust, Substitute, Inner Focus, Focus Punch."""
        n = 7
        flags = lambda i: self.j.asarray([k == i for k in range(n)])
        got = self.h.kings_rock_event(self.t, self.it(*['kingsrock'] * n), self.mv(*['tackle'] * n),
                                      self.j.zeros(n, self.j.int32), eligible=~flags(1), target_alive=~flags(2),
                                      shield_dust=flags(3), substitute_hit=flags(4), inner_focus=flags(5),
                                      focus_punch=flags(6))
        self.assertEqual(np.asarray(got.flinched).tolist(), [True] + [False] * 6)
        # The roll is consumed in secondaries() for every target that is not `false` (sim/battle-actions.ts:1399):
        # a fainted target, a Substitute (null target, :1123-1126), Inner Focus and Focus Punch all draw; Shield Dust
        # filters the secondary out first (data/abilities.ts:4229-4233); an ineligible hit never reaches it.
        self.assertEqual(np.asarray(got.drawn).tolist(), [True, False, True, False, True, True, True])

    def test_substitute_draw_ignores_shield_dust(self):
        """Against a Substitute, ModifySecondaries runs on a null target (sim/battle.ts:791, :1077, :1094), so the
        substitute holder's Shield Dust does not filter the roll: drawn, no flinch."""
        got = self.h.kings_rock_event(self.t, self.it('kingsrock'), self.mv('tackle'), self.j.zeros(1, self.j.int32),
                                      shield_dust=self.j.asarray([True]), substitute_hit=self.j.asarray([True]))
        self.assertEqual((np.asarray(got.drawn).tolist(), np.asarray(got.flinched).tolist()), ([True], [False]))

    def test_unlisted_moves_and_other_items(self):
        got = self.h.kings_rock_event(self.t, self.it('kingsrock', 'kingsrock', 'leftovers', '_none'),
                                      self.mv('bite', 'headbutt', 'tackle', 'tackle'), self.j.zeros(4, self.j.int32))
        self.assertEqual(np.asarray(got.flinched).tolist(), [False] * 4)
        self.assertEqual(np.asarray(got.drawn).tolist(), [False] * 4)       # no secondary was appended

    def test_twineedle_gets_no_kings_rock_secondary(self):
        """data/mods/gen3/items.ts:142 does not list Twineedle: chance 0, no roll, no flinch."""
        got = self.h.kings_rock_event(self.t, self.it('kingsrock'), self.mv('twineedle'), self.j.zeros(1, self.j.int32))
        chance = self.h.kings_rock_chance(self.t, self.it('kingsrock'), self.mv('twineedle'))
        self.assertEqual(np.asarray(chance).tolist(), [0])
        self.assertEqual((np.asarray(got.drawn).tolist(), np.asarray(got.flinched).tolist()), ([False], [False]))

    def test_bide_release_has_no_kings_rock_secondary(self):
        """Bide's release goes straight to tryMoveHit (data/mods/gen3/moves.ts:84-95): no ModifyMove, no secondary,
        although 'bide' is in the list."""
        got = self.h.kings_rock_chance(self.t, self.it('kingsrock', 'kingsrock'), self.mv('tackle', 'tackle'),
                                       bide_release=self.j.asarray([True, False]))
        self.assertEqual(np.asarray(got).tolist(), [0, 10])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ShellBellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import held_extra
        cls.j, cls.h = j, held_extra
        cls.t = held_extra.from_metadata(metadata(ITEMS, MOVES))

    def test_heal(self):
        """max(1, total // 8) (sim/battle.ts:2301-2302), capped at max HP; nothing at 0 HP, full HP, no damage, or
        without the item."""
        j = self.j
        sb, no = ITEMS.index('shellbell'), ITEMS.index('leftovers')
        items = [sb] * 10 + [no]
        total = [0, 1, 7, 8, 15, 16, 100, 100, 100, 100, 100]
        hp = [50, 50, 50, 50, 50, 50, 50, 95, 0, 100, 50]
        out = self.h.shell_bell(self.t, j.asarray(items), j.asarray(total), j.asarray(hp), j.asarray([100] * 11))
        self.assertEqual(np.asarray(out.hp).tolist(), [50, 51, 51, 51, 51, 52, 62, 100, 0, 100, 50])
        self.assertEqual(np.asarray(out.healed).tolist(),
                         [False, True, True, True, True, True, True, True, False, False, False])

    def test_failed_move(self):
        j = self.j
        out = self.h.shell_bell(self.t, j.asarray([ITEMS.index('shellbell')]), j.asarray([80]), j.asarray([10]),
                                j.asarray([100]), eligible=j.asarray([False]))
        self.assertEqual((np.asarray(out.hp).tolist(), np.asarray(out.healed).tolist()), ([10], [False]))

    def test_bide_release_does_not_heal(self):
        """Bide's BeforeMove returns false after its release (data/mods/gen3/moves.ts:95-97): no
        AfterMoveSecondarySelf, so 80 damage at 10/100 HP heals nothing; the ordinary row heals 80 // 8 = 10."""
        j = self.j
        out = self.h.shell_bell(self.t, j.asarray([ITEMS.index('shellbell')] * 2), j.asarray([80, 80]),
                                j.asarray([10, 10]), j.asarray([100, 100]), bide_release=j.asarray([True, False]))
        self.assertEqual((np.asarray(out.hp).tolist(), np.asarray(out.healed).tolist()), ([10, 20], [False, True]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import held_extra
        cls.h = held_extra
        base = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jax.random.PRNGKey(7), j.arange(2048, dtype=j.uint32))
        cls.keys = jax.vmap(lambda key: jax.random.split(key, 2))(base)[:, 1]

    def test_quick_claw_stream(self):
        v = np.asarray(self.h.quick_claw_chance(self.keys))
        self.assertEqual(v.shape, (2048,))
        self.assertEqual(set(v.tolist()), {0, 1, 2, 3, 4})

    def test_held_extra_stream(self):
        v = np.asarray(self.h.held_extra_chance(self.keys))
        self.assertEqual(v.shape, (2048, 2, 15))
        self.assertTrue((v >= 0).all())
        for col, bound in enumerate((100, 100, 100, 100, 100, 100, 10, 10, 10, 10, 10, 10, 10, 10, 10)):
            with self.subTest(col=col):
                self.assertEqual(int(v[..., col].max()), bound - 1)

    def test_streams_are_deterministic(self):
        a = np.asarray(self.h.held_extra_chance(self.keys))
        b = np.asarray(self.h.held_extra_chance(self.keys))
        self.assertTrue(np.array_equal(a, b))


if __name__ == '__main__':
    unittest.main()
