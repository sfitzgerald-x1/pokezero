"""Gen 3 W03 F2 regression: False Swipe is a valid but uncomputed move row of the damage calculator.

F2 added 'falseswipe' to damage_calc.NOT_COMPUTED (src/pokezero/damage_calc.py:61-68). damage_calc.computable then
refuses it, move_record returns None, and build_tables.move_attrs stops after the flag columns for both the action row
('move:falseswipe') and the belief row ('belief:possible_move:falseswipe'). False Swipe's onDamage caps a hit at the
target's HP - 1, so a KO probability computed from its 16 rolls would be wrong. "Uncomputed" is the only correct
answer.

WHAT FAILS ON THE PRE-F2 CODE, AND WHY
- RowTests.test_false_swipe_rows_are_valid_but_uncomputed: `assertFalse(tables['mv_computed'][row])` fails on both
  rows. Without the NOT_COMPUTED entry, False Swipe is a 40-power, 100%-accurate, Physical, Normal move (asserted from
  the dex in the same test), so computable() accepts it and move_attrs writes its record.
- KoTests.test_false_swipe_contributes_no_ko_in_either_direction: the first failure is
  `assertEqual(F[0, :, COL['A_ko1']].max(), 0.0)` in the "mine" direction. The target has 2% HP (a few HP points).
  Every roll of a computed 40-power STAB hit KOs it, so A_ko1 reads about 1.0. In the "theirs" direction
  C_opp_ko1 fails the same way.
- V5Tests.test_v5_tables_keep_false_swipe_uncomputed and
  V5Tests.test_v5_false_swipe_contributes_no_ko_in_either_direction fail the same way. v5_calc.build_tables inherits
  the rows from damage_calc.build_tables, and extend_tables only rewrites FIXED_LEVEL moves.
- ExtensionTests.test_base_rows_of_an_extended_build_stay_uncomputed fails the same way. The base rows of an extended
  build are damage_calc's own rows.
- KoTests.test_without_f2_the_same_matchup_shows_a_ko is the counterfactual. It patches NOT_COMPUTED back to its
  pre-F2 value and shows that this exact matchup then yields a KO chance for False Swipe in both directions. This proves
  the fixture discriminates. It passes on both the old and the new code.
- These pass on the pre-F2 code as well: ExtensionTests.test_extension_rows_*, because extension move rows are
  rewritten from the move registry, where False Swipe is not allowed and not in VERIFIED_MOVES; and
  ConditionalPowerSetTests, which tests F1, not F2.

No pin, digest or table identity is written or read here; no test needs a regenerated one.

CPU only. Numpy backend for the calculators; no jitted engine step. ConditionalPowerSetTests imports
gpu_engine.device_set_posterior, which imports jax at module level; nothing is traced or jitted.
"""
import importlib.util
import unittest
from unittest import mock

import numpy as np

from pokezero import damage_calc as dc, damage_calc_extension as ext, v5_calc as v5
from _showdown_root import requires_showdown
from test_damage_calc import dex

# ----------------------------------------------------------------------------------------------------------------------
# Fixture: one decision. Own side: Snorlax (active, token 1) and Raticate (bench, token 2; switch token 17).
# Opponent: Linoone (active, token 7) and Zangoose (bench, token 8). All four are pure Normal types, so a Normal move is
# neutral, STAB and never immune. Every target stands at a few HP, so any computed hit of a 35-40 power STAB move KOs.

OWN = ('snorlax', 'raticate')
OPP = ('linoone', 'zangoose')
LEVEL = 80
OWN_STATS = (300, 250, 200, 150, 200, 150)   # hp atk def spa spd spe (the encoder's ACTUAL columns, / 714)
OWN_HP = 6                                   # current HP of every own mon
OPP_HP_FRACTION = 0.02                       # shown HP of every opponent mon
COMMON_TOKENS = tuple(f'species:{s}' for s in OWN + OPP) + ('type:normal',)
MOVE_TOKENS = ('move:falseswipe', 'belief:possible_move:falseswipe', 'move:tackle', 'belief:possible_move:tackle')
FALSE_SWIPE_ROWS = ('move:falseswipe', 'belief:possible_move:falseswipe')
TACKLE_ROWS = ('move:tackle', 'belief:possible_move:tackle')

# Every KO column the v1 calculator defines, READ from damage_calc.A/B/C/D_COLUMNS (damage_calc.py:129-143), split by
# direction: my moves onto them, and their moves onto me.
MY_KO_COLUMNS = (
    'A_guaranteed_ko', 'A_possible_ko', 'A_hits_to_ko', 'A_ko1', 'A_ko_n_computed', 'A_ko2', 'A_ko3', 'A_worst_ko1',
    'B_own_ko1',
    'C_my_guaranteed_ko', 'C_my_possible_ko', 'C_my_ko1', 'C_my_ko_n_computed', 'C_my_ko2', 'C_my_ko3',
    'D_my_ko1')
THEIR_KO_COLUMNS = (
    'B_in_ko1', 'B_in_ko_n_computed', 'B_in_ko2', 'B_in_ko3', 'B_in_worst_ko1',
    'C_opp_guaranteed_ko', 'C_opp_possible_ko', 'C_opp_ko1', 'C_opp_ko_n_computed', 'C_opp_ko2', 'C_opp_ko3',
    'C_opp_worst_ko1',
    'D_their_ko1')
KO_COLUMNS = MY_KO_COLUMNS + THEIR_KO_COLUMNS
MY_COMPUTED = ('A_computed', 'B_own_computed', 'C_my_computed', 'D_my_computed')
THEIR_COMPUTED = ('B_in_computed', 'C_opp_computed', 'D_their_computed')

# Token positions in the [B, 29, K] feature tensor (damage_calc.compute's assembly).
OWN_ACTIVE_TOKEN, OPP_ACTIVE_TOKEN, OPP_BENCH_TOKEN, MOVE_TOKEN, SWITCH_TOKEN = 1, 7, 8, 13, 17


def nums_width():
    """The widest numeric row the v1 and v5 layers read (as test_v5_calc.synthetic5 widens it)."""
    return max(132, max(v5.field_columns().values()) + 1, v5.CONFLICT_LANE + 1)


def row_map(text):
    return {t: i for i, t in enumerate(text) if t}


def observation(row, *, mine=None, theirs=None):
    """(cats [1,29,41], nums [1,29,W]) for the fixture. ``mine``: my one move (the action token at 13 and the belief
    move of every own mon); ``theirs``: their one revealed move (on both opponent mons). None: no move on that side."""
    L = dc.LAYOUT
    cats = np.zeros((1, 29, 41), np.int32)
    nums = np.zeros((1, 29, nums_width()), np.float32)

    def mon(token, species, *, active, opponent, move):
        tc, tn = cats[0, token], nums[0, token]
        tc[0] = row[f'species:{species}']
        tc[L['CAT_TYPE'][0]] = row['type:normal']
        tn[L['LEVEL']] = LEVEL / 100
        tn[L['PRESENT']] = 1.0
        tn[L['ACTIVE']] = 1.0 if active else 0.0
        if opponent:
            tn[L['HP_FRACTION']] = OPP_HP_FRACTION
        else:
            for column, value in zip(L['ACTUAL'], OWN_STATS):
                tn[column] = value / 714
            tn[L['HP_FRACTION']] = OWN_HP / OWN_STATS[0]
        if move is not None:
            tc[L['CAT_MOVE']] = row[f'belief:possible_move:{move}']
            if opponent:
                tn[L['PP_VALID']] = 1.0   # revealed

    for slot, species in enumerate(OWN):
        mon(1 + slot, species, active=slot == 0, opponent=False, move=mine)
    for slot, species in enumerate(OPP):
        mon(7 + slot, species, active=slot == 0, opponent=True, move=theirs)
    if mine is not None:
        cats[0, MOVE_TOKEN, 0] = row[f'move:{mine}']
        nums[0, MOVE_TOKEN, L['PRESENT']] = 1.0
    cats[0, SWITCH_TOKEN, 0] = row[f'species:{OWN[1]}']
    nums[0, SWITCH_TOKEN, L['PRESENT']] = 1.0
    return cats, nums


def v1_features(calc, tables, text, **moves):
    """Raw v1 features F [1,29,K] and the raw dict, numpy backend, through ``calc`` (damage_calc or a selected one)."""
    o = calc.NumpyOps()
    cats, nums = observation(row_map(text), **moves)
    F, _, raw = calc.compute(o.asarray(cats), o.asarray(nums), calc.device_tables(tables, o), o, want_raw=True)
    return np.asarray(F), raw


def v5_cells(calc, tables, text, **moves):
    """v5 compute output (M2 point semantics), numpy backend."""
    o = dc.NumpyOps()
    cats, nums = observation(row_map(text), **moves)
    return calc.compute(o.asarray(cats), o.asarray(nums), dc.device_tables(tables, o), o)


def plain_tables():
    tables, meta = dc.build_tables(COMMON_TOKENS + MOVE_TOKENS, dex())
    return tables, meta['text']


class FixtureTests(unittest.TestCase):
    def test_the_ko_column_list_is_every_ko_column_the_calc_defines(self):
        """The split above names each KO column of damage_calc.COLUMNS exactly once. A new column fails here."""
        self.assertEqual(len(set(KO_COLUMNS)), len(KO_COLUMNS))
        self.assertEqual(sorted(KO_COLUMNS), sorted(c for c in dc.COLUMNS if 'ko' in c.lower()))
        self.assertTrue(set(MY_COMPUTED + THEIR_COMPUTED) <= set(dc.COLUMNS))


@requires_showdown()
class RowTests(unittest.TestCase):
    def test_false_swipe_is_an_ordinary_40_power_normal_move_to_the_dex(self):
        """Precondition: without NOT_COMPUTED, nothing else would refuse it (computable's other rules)."""
        info = dex().move_info('falseswipe')
        self.assertIsNotNone(info)
        self.assertEqual(int(info.base_power), 40)
        self.assertEqual(info.gen3_category, 'Physical')
        self.assertEqual(dc.normalize_id(info.type), 'normal')
        self.assertIn('falseswipe', dc.NOT_COMPUTED)
        self.assertNotIn('falseswipe', dc.SPECIAL_MOVES)
        for species in OWN + OPP:
            self.assertEqual([dc.normalize_id(t) for t in dex().species_info(species).types], ['normal'], species)

    def test_false_swipe_rows_are_valid_but_uncomputed(self):
        tables, text = plain_tables()
        row = row_map(text)
        self.assertFalse(dc.computable('falseswipe', dex()))
        self.assertIsNone(dc.move_record('falseswipe', dex()))
        for token in FALSE_SWIPE_ROWS:
            with self.subTest(token=token):
                r = row[token]
                self.assertTrue(tables['mv_valid'][r])
                self.assertFalse(tables['mv_computed'][r])
                # the zero-table defaults (damage_calc.build_tables), not a record
                self.assertEqual(int(tables['mv_bp'][r]), 0)
                self.assertEqual(int(tables['mv_type'][r]), -1)
                self.assertEqual(int(tables['mv_hits'][r]), 1)
                self.assertEqual(int(tables['mv_acc'][r]), 0)
                self.assertFalse(tables['mv_phys'][r])
                self.assertFalse(tables['mv_ko_n'][r])
                self.assertFalse(tables['mv_generic_hp'][r])

    def test_tackle_rows_remain_computed(self):
        tables, text = plain_tables()
        row = row_map(text)
        record = dc.move_record('tackle', dex())
        self.assertIsNotNone(record)
        self.assertGreater(record['bp'], 0)
        for token in TACKLE_ROWS:
            with self.subTest(token=token):
                r = row[token]
                self.assertTrue(tables['mv_valid'][r])
                self.assertTrue(tables['mv_computed'][r])
                self.assertTrue(tables['mv_ko_n'][r])
                for name, value in record.items():
                    self.assertEqual(tables['mv_' + name][r], value, name)
                self.assertEqual(int(tables['mv_type'][r]), dc.TY['normal'])


@requires_showdown()
class KoTests(unittest.TestCase):
    """v1 features of the fixture, one direction at a time (the other side has no move)."""

    def assert_no_ko(self, F, direction):
        for column in KO_COLUMNS:
            with self.subTest(direction=direction, column=column):
                self.assertEqual(float(np.abs(F[0, :, dc.COL[column]]).max()), 0.0)
        for column in MY_COMPUTED + THEIR_COMPUTED:
            with self.subTest(direction=direction, column=column):
                self.assertEqual(float(np.abs(F[0, :, dc.COL[column]]).max()), 0.0)

    def test_false_swipe_contributes_no_ko_in_either_direction(self):
        tables, text = plain_tables()
        F, raw = v1_features(dc, tables, text, mine='falseswipe')
        self.assert_no_ko(F, 'mine')
        mine = {k: np.asarray(v) for k, v in raw['mine'].items()}
        self.assertFalse(mine['computed'][0, 0, 0])
        self.assertEqual(int(mine['base'][0, 0, 0]), 0)
        F, raw = v1_features(dc, tables, text, theirs='falseswipe')
        self.assert_no_ko(F, 'theirs')
        theirs = {k: np.asarray(v) for k, v in raw['theirs'].items()}
        self.assertFalse(theirs['computed'][0, 0, 0, 0])
        self.assertEqual(int(theirs['base'][0, 0, 0, 0]), 0)

    def test_tackle_remains_computed_with_non_zero_rolls(self):
        """The control: the same matchup, Tackle in place of False Swipe."""
        tables, text = plain_tables()
        o = dc.NumpyOps()
        F, raw = v1_features(dc, tables, text, mine='tackle')
        base = np.asarray(raw['mine']['base'])[0, 0, 0]
        self.assertTrue(np.asarray(raw['mine']['computed'])[0, 0, 0])
        self.assertTrue((np.asarray(dc.rolls16(o, np.asarray([base], np.int32))) > 0).all())
        for column, token in (('A_computed', MOVE_TOKEN), ('A_ko1', MOVE_TOKEN), ('A_ko_n_computed', MOVE_TOKEN),
                              ('A_min_frac', MOVE_TOKEN), ('C_my_ko1', OWN_ACTIVE_TOKEN),
                              ('C_my_ko1', OPP_ACTIVE_TOKEN), ('D_my_ko1', OPP_BENCH_TOKEN),
                              ('B_own_ko1', SWITCH_TOKEN)):
            with self.subTest(direction='mine', column=column, token=token):
                self.assertGreater(float(F[0, token, dc.COL[column]]), 0.0)
        F, raw = v1_features(dc, tables, text, theirs='tackle')
        base = np.asarray(raw['theirs']['base'])[0, 0, 0, 0]
        self.assertTrue(np.asarray(raw['theirs']['computed'])[0, 0, 0, 0])
        self.assertTrue((np.asarray(dc.rolls16(o, np.asarray([base], np.int32))) > 0).all())
        for column, token in (('C_opp_computed', OWN_ACTIVE_TOKEN), ('C_opp_ko1', OWN_ACTIVE_TOKEN),
                              ('C_opp_ko_n_computed', OWN_ACTIVE_TOKEN), ('B_in_ko1', SWITCH_TOKEN),
                              ('D_their_ko1', OPP_BENCH_TOKEN)):
            with self.subTest(direction='theirs', column=column, token=token):
                self.assertGreater(float(F[0, token, dc.COL[column]]), 0.0)

    def test_without_f2_the_same_matchup_shows_a_ko(self):
        """Counterfactual: with NOT_COMPUTED as it was before F2, this matchup gives False Swipe a KO chance in both
        directions. The fixture therefore discriminates F2."""
        with mock.patch.object(dc, 'NOT_COMPUTED', dc.NOT_COMPUTED - {'falseswipe'}):
            tables, text = plain_tables()
            row = row_map(text)
            for token in FALSE_SWIPE_ROWS:
                self.assertTrue(tables['mv_computed'][row[token]], token)
            F, _ = v1_features(dc, tables, text, mine='falseswipe')
            self.assertGreater(float(F[0, MOVE_TOKEN, dc.COL['A_ko1']]), 0.0)
            self.assertGreater(float(F[0, OWN_ACTIVE_TOKEN, dc.COL['C_my_ko1']]), 0.0)
            F, _ = v1_features(dc, tables, text, theirs='falseswipe')
            self.assertGreater(float(F[0, OWN_ACTIVE_TOKEN, dc.COL['C_opp_ko1']]), 0.0)


def v5_ko_columns(out):
    """Every v5 column whose name carries a KO quantity, from the mine, theirs and mon groups."""
    for group in ('mine', 'theirs', 'mon'):
        for name, value in out[group].items():
            if 'ko' in name:
                yield group, name, np.asarray(value)


@requires_showdown()
class V5Tests(unittest.TestCase):
    def v5_tables(self):
        tables, meta = v5.build_tables(COMMON_TOKENS + MOVE_TOKENS, dex())
        return tables, meta['text']

    def test_v5_tables_keep_false_swipe_uncomputed(self):
        tables, text = self.v5_tables()
        row = row_map(text)
        for token in FALSE_SWIPE_ROWS:
            with self.subTest(token=token):
                self.assertTrue(tables['mv_valid'][row[token]])
                self.assertFalse(tables['mv_computed'][row[token]])
                self.assertFalse(tables['mv_fixed_level'][row[token]])
                self.assertFalse(tables['mv_ko_n'][row[token]])
        for token in TACKLE_ROWS:
            with self.subTest(token=token):
                self.assertTrue(tables['mv_computed'][row[token]])

    def test_v5_false_swipe_contributes_no_ko_in_either_direction(self):
        tables, text = self.v5_tables()
        for direction, moves in (('mine', dict(mine='falseswipe')), ('theirs', dict(theirs='falseswipe'))):
            out = v5_cells(v5, tables, text, **moves)
            self.assertFalse(np.asarray(out['valid_mine']).any())
            self.assertFalse(np.asarray(out['valid_theirs']).any())
            names = []
            for group, name, value in v5_ko_columns(out):
                names.append(name)
                with self.subTest(direction=direction, group=group, column=name):
                    self.assertEqual(float(np.abs(value).max()), 0.0)
            self.assertIn('ko1', names)
            self.assertIn('ko2', names)
            self.assertIn('ko3', names)

    def test_v5_tackle_remains_computed(self):
        tables, text = self.v5_tables()
        out = v5_cells(v5, tables, text, mine='tackle')
        self.assertTrue(np.asarray(out['valid_mine'])[0, 0, 0, 0])
        for name in ('computed', 'ko1', 'ko_n_computed', 'max_frac'):
            with self.subTest(direction='mine', column=name):
                self.assertGreater(float(np.asarray(out['mine'][name])[0, 0, 0, 0]), 0.0)
        out = v5_cells(v5, tables, text, theirs='tackle')
        self.assertTrue(np.asarray(out['valid_theirs'])[0, 0, 0, 0])
        for name in ('computed', 'ko1', 'ko_n_computed', 'max_frac'):
            with self.subTest(direction='theirs', column=name):
                self.assertGreater(float(np.asarray(out['theirs'][name])[0, 0, 0, 0]), 0.0)


@requires_showdown()
class ExtensionTests(unittest.TestCase):
    """damage_calc_extension: extension move rows are rewritten from the move registry (move_record, build_v5_tables);
    base rows of an extended build are damage_calc's own."""

    def extended(self, v5_layer=False):
        build = ext.build_v5_tables if v5_layer else ext.build_tables
        tables, meta = build(COMMON_TOKENS, dex(), extension=MOVE_TOKENS)
        self.assertGreaterEqual(meta['first_extension_row'], len(COMMON_TOKENS) + 1)
        return tables, meta['text']

    def test_extension_rows_keep_false_swipe_uncomputed_and_tackle_computed(self):
        self.assertIsNone(ext.move_record('falseswipe', dex()))
        self.assertIsNone(ext.move_record('falseswipe', dex(), v5=True))
        tackle = ext.move_record('tackle', dex())
        self.assertIsNotNone(tackle)
        self.assertFalse(tackle['ko_n'])
        for v5_layer in (False, True):
            tables, text = self.extended(v5_layer)
            row = row_map(text)
            for token in FALSE_SWIPE_ROWS:
                with self.subTest(v5=v5_layer, token=token):
                    self.assertGreaterEqual(row[token], ext.first_extension_row(COMMON_TOKENS, 16))
                    self.assertTrue(tables['mv_valid'][row[token]])
                    self.assertFalse(tables['mv_computed'][row[token]])
                    self.assertFalse(tables['mv_ko_n'][row[token]])
                    self.assertEqual(int(tables['mv_bp'][row[token]]), 0)
            for token in TACKLE_ROWS:
                with self.subTest(v5=v5_layer, token=token):
                    self.assertTrue(tables['mv_computed'][row[token]])
                    self.assertEqual(int(tables['mv_bp'][row[token]]), tackle['bp'])

    def test_extension_rows_contribute_no_false_swipe_ko(self):
        tables, text = self.extended()
        calc = ext.calculator_for(tables)
        for direction, moves in (('mine', dict(mine='falseswipe')), ('theirs', dict(theirs='falseswipe'))):
            F, _ = v1_features(calc, tables, text, **moves)
            for column in KO_COLUMNS:
                with self.subTest(layer='v1', direction=direction, column=column):
                    self.assertEqual(float(np.abs(F[0, :, dc.COL[column]]).max()), 0.0)
        tables5, text5 = self.extended(v5_layer=True)
        calc5 = ext.v5_calculator_for(tables5)
        for direction, moves in (('mine', dict(mine='falseswipe')), ('theirs', dict(theirs='falseswipe'))):
            out = v5_cells(calc5, tables5, text5, **moves)
            for group, name, value in v5_ko_columns(out):
                with self.subTest(layer='v5', direction=direction, group=group, column=name):
                    self.assertEqual(float(np.abs(value).max()), 0.0)

    def test_extension_tackle_rows_remain_computed(self):
        """The control on extension rows: computed, KO in one use, and KO within n uses off (the rewriter's rule)."""
        tables, text = self.extended()
        F, _ = v1_features(ext.calculator_for(tables), tables, text, mine='tackle')
        self.assertGreater(float(F[0, MOVE_TOKEN, dc.COL['A_computed']]), 0.0)
        self.assertGreater(float(F[0, MOVE_TOKEN, dc.COL['A_ko1']]), 0.0)
        self.assertEqual(float(F[0, MOVE_TOKEN, dc.COL['A_ko_n_computed']]), 0.0)
        F, _ = v1_features(ext.calculator_for(tables), tables, text, theirs='tackle')
        self.assertGreater(float(F[0, OWN_ACTIVE_TOKEN, dc.COL['C_opp_ko1']]), 0.0)
        tables5, text5 = self.extended(v5_layer=True)
        out = v5_cells(ext.v5_calculator_for(tables5), tables5, text5, mine='tackle')
        self.assertGreater(float(np.asarray(out['mine']['ko1'])[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(np.asarray(out['mine']['ko_n_computed'])[0, 0, 0, 0]), 0.0)

    def test_base_rows_of_an_extended_build_stay_uncomputed(self):
        """Base rows in an extended build are damage_calc's rows: F2 decides them (fails on the pre-F2 code)."""
        for build in (ext.build_tables, ext.build_v5_tables):
            tables, meta = build(COMMON_TOKENS + MOVE_TOKENS, dex(), extension=('move:tackle',))
            first = meta['first_extension_row']
            text = meta['text']
            base = {t: i for i, t in enumerate(text[:first]) if t}
            for token in FALSE_SWIPE_ROWS:
                with self.subTest(build=build.__name__, token=token):
                    self.assertTrue(tables['mv_valid'][base[token]])
                    self.assertFalse(tables['mv_computed'][base[token]])
            for token in TACKLE_ROWS:
                with self.subTest(build=build.__name__, token=token):
                    self.assertTrue(tables['mv_computed'][base[token]])
            self.assertEqual(text[first], 'move:tackle')
            self.assertTrue(tables['mv_computed'][first])


class ConditionalPowerSetTests(unittest.TestCase):
    """The host and device set-posterior refusal sets agree and both hold False Swipe (F1)."""

    @unittest.skipIf(importlib.util.find_spec('jax') is None, 'gpu_engine.device_set_posterior requires jax')
    def test_host_and_device_conditional_power_sets_are_equal_and_hold_false_swipe(self):
        from pokezero import set_posterior as host
        from gpu_engine import device_set_posterior as device
        self.assertEqual(host.CONDITIONAL_POWER_MOVES, device.CONDITIONAL_POWER_MOVES)
        self.assertIn('falseswipe', host.CONDITIONAL_POWER_MOVES)
        self.assertIn('falseswipe', device.CONDITIONAL_POWER_MOVES)


if __name__ == '__main__':
    unittest.main()
