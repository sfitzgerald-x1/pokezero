"""Fixed-damage moves in the v5 calculator against the scalar reference (PREREG-M-I entry 2026-12-03, fixed-damage
immunity).

Seismic Toss (Fighting) and Night Shade (Ghost) deal the user's level. v5_calc tables them with base power 0, which
damage_calc.damage() reports as not computed and so never immune: a Seismic Toss into a Ghost or a Night Shade into a
Normal type was predicted to deal the level (r5a wires 66/68 turn 5: a Lv 74 Deoxys-Defense Seismic Toss into
Misdreavus, |-immune| in the protocol, predicted 74). The calculator now applies the hit's immunity itself
(v5_calc._immune): the type chart and Wonder Guard on a hit that is not super effective, as Showdown does (sim
runImmunity; data/mods/gen4/abilities.ts wonderguard, inherited by Gen 3, a traced Wonder Guard included); the
reference (v5_calc_reference.cell) states the same rule.

The other gen3-pool moves whose damage is not the plain base-power formula ride along: Flail and Reversal (base power
from the user's HP) and Return (102) are computed through damage() and take its immunity; Counter and Mirror Coat (twice
the damage taken) are computed by neither twin.

Two more differences these corpora found, fixed with it: damage() let a hit resisted down to a base of 0 (a weak hit at
0.25x: Reversal at full HP into a Crobat) roll 0, where Gen 3 deals at least 1 (data/mods/gen3/scripts.ts modifyDamage)
and the reference already did; and v5_calc_reference.ko_fixed used the first use's accuracy for every use (the kernel
and ko_case use each use's own: Sand Veil only while a sandstorm lasts; a move-set sandstorm is not in the gen3 pool).

The corpora are the twin tests' own (CellTests, MineMixtureTests, TheirsMixtureTests, A3's) with ``with_fixed_damage``
applied: every one of my mons carries Seismic Toss, Night Shade and two of Flail / Reversal / Return / Counter / Mirror
Coat among its first four moves (a boosting move kept, so both setup blocks run on these cells); two of my mons per row
are Ghosts (Misdreavus and Gengar hold Levitate), Normal types, Shedinja, or a Trace user holding a traced Wonder Guard;
a Substitute stands on both actives of every other row. Under point semantics half their slots are such species too,
with the same moves revealed (their K1 posterior slots are left alone under the mixtures). The twin tests compare every
cell with the reference; these tests add the specific values of the immune cells (immune 1, log2_eff -3, damage 0,
KO-in-1 0, hits-to-KO at the cap, no Substitute broken, the setup blocks' damage and KO-in-1 0), the mon KO sums
against the reference's cells, A3's bitwise equality on such a corpus, and the coverage of every case. numpy, Torch and
JAX eager on CPU (jitted JAX on CPU is too slow for the mixtures).
"""
from fnmatch import fnmatchcase
import unittest

import numpy as np

from pokezero import damage_calc as dc, v5_calc as v5, v5_calc_reference as v5ref
from _showdown_root import requires_showdown
from test_damage_calc import dex, pool, to_numpy
import test_v5_calc as tv
import test_v5_calc_a3 as ta3
import test_v5_calc_classes as tcl

try:
    import torch
except ImportError:
    torch = None
try:
    import jax  # noqa: F401
except ImportError:
    jax = None

FIXED = ('seismictoss', 'nightshade')
VARIABLE = ('flail', 'reversal', 'return')      # base power from the formula's inputs: computed through damage()
EXCLUDED = ('counter', 'mirrorcoat')            # twice the damage taken: computed by neither twin
OTHERS = VARIABLE + EXCLUDED
# (species, ability; None = its pool ability): Ghosts, Normal types, Shedinja, Trace users holding a traced Wonder Guard
OWN_TARGETS = (('misdreavus', None), ('snorlax', None), ('gengar', None), ('gardevoir', 'wonderguard'),
               ('shedinja', None), ('porygon2', 'wonderguard'), ('dusclops', None), ('blissey', None))
OPP_TARGETS = OWN_TARGETS + (('sableye', None), ('absol', None))
NIGHT_SHADE = 'belief:possible_move:nightshade'   # not in the gen3 pool: appended to the vocabulary
IMMUNE_ZERO = ('min_frac', 'expected_frac', 'max_frac', 'expected_frac_of_max', 'capped_expected_frac',
               'crit_max_frac', 'ko1', 'breaks_sub')


def _species(cats, nums, rows, b, t, name, ability):
    """Token t of row b as species ``name`` (its types; ``ability`` or its pool ability, revealed on their side)."""
    L = dc.LAYOUT
    cats[b, t, 0] = rows['species:' + name]
    types = [dc.normalize_id(x) for x in dex().species_info(name).types][:2]
    for k, col in enumerate(L['CAT_TYPE']):
        cats[b, t, col] = rows['type:' + types[k]] if k < len(types) else 0
    ability = ability or dc.normalize_id(pool()[name]['sets'][0]['abilities'][0])
    cats[b, t, L['CAT_ABILITY']] = rows['belief:possible_ability:' + ability]
    if t >= 7:
        cats[b, t, L['CAT_ABILITY'] + 1] = 0
        nums[b, t, L['REVEALED_ABILITY']] = 1.0


def _moves(cats, nums, rows, boosts, b, t, fill):
    """Token t's first four moves (mine: in bucket order; theirs: revealed) as its boosting moves among them, then
    ``fill``; every other bucket cleared."""
    L = dc.LAYOUT
    lo, pv = L['CAT_MOVE'], L['PP_VALID']
    current = [int(cats[b, t, lo + k]) for k in range(16)
               if cats[b, t, lo + k] > 0 and (t <= 6 or nums[b, t, pv + k] > 0.5)][:4]
    new = ([r for r in current if r in boosts] + [rows['belief:possible_move:' + m] for m in fill])[:4]
    cats[b, t, lo:lo + 16] = 0
    nums[b, t, pv:pv + 16] = 0.0
    for k, r in enumerate(new):
        cats[b, t, lo + k] = r
        nums[b, t, pv + k] = 1.0


def with_fixed_damage(opponents=True):
    """The corpus edit (the module docstring): ``edit(cats, nums, tables, text)`` -> the same; ``opponents=False``
    leaves their slots alone (the K1 posterior's species and moves) but for the Substitute. The edited vocabulary is
    kept as ``edit.text``."""
    def edit(cats, nums, tables, text):
        if NIGHT_SHADE not in text:   # appended: existing rows keep their ids
            tables, meta = dc.build_tables(list(text[1:]) + [NIGHT_SHADE], dex())
            text = meta['text']
        rows = {t: r for r, t in enumerate(text) if t}
        boosts = {rows['belief:possible_move:' + m] for m in tv.BOOST_MOVES if 'belief:possible_move:' + m in rows}
        F, L = v5.field_columns(), dc.LAYOUT
        cats, nums = cats.copy(), nums.copy()
        for b in range(len(cats)):
            for i in range(6):
                t = 1 + i
                if nums[b, t, L['PRESENT']] < 0.5:
                    continue
                if i in (0, 3):
                    _species(cats, nums, rows, b, t, *OWN_TARGETS[(2 * b + i // 3) % len(OWN_TARGETS)])
                _moves(cats, nums, rows, boosts, b, t, FIXED + (OTHERS[(b + i) % 5], OTHERS[(b + i + 2) % 5]))
            for j in range(6 if opponents else 0):
                t = 7 + j
                if nums[b, t, L['PRESENT']] < 0.5:
                    continue
                if (b + j) % 2 == 0:
                    _species(cats, nums, rows, b, t, *OPP_TARGETS[(3 * b + j // 2) % len(OPP_TARGETS)])
                _moves(cats, nums, rows, boosts, b, t, FIXED + (OTHERS[(b + j + 1) % 5], OTHERS[(b + j + 3) % 5]))
            if b % 2 == 0:   # a Substitute standing on both actives (a quarter or an eighth of max HP left)
                for t in range(1, 13):
                    free = [c for c in L['VOLATILE'] if cats[b, t, c] == 0]
                    if nums[b, t, L['PRESENT']] > 0.5 and nums[b, t, L['ACTIVE']] > 0.5 and free:
                        cats[b, t, free[0]] = rows['volatile:substitute']
                        nums[b, t, F['SUB_HP_FRACTION']] = 0.25 if b % 4 == 0 else 0.125
        edit.text = text
        return cats, nums, tables, text
    return edit


def _case(move_id, dfn, wonder_guard):
    """'type' (an immune type), 'wonderguard' (Wonder Guard on a hit that is not super effective) or None."""
    mtype = v5ref.FIXED_LEVEL.get(move_id) or dc.normalize_id(dex().move_info(move_id).type)
    eff = dex().effectiveness(mtype.capitalize(), tuple(t.capitalize() for t in dfn['types'] if t))
    if eff == 0:
        return 'type'
    if wonder_guard and dfn['ability'] == 'wonderguard' and eff < 2:
        return 'wonderguard'
    return None


def check_cell(test, seen, label, move_id, att, dfn, cell, valid, mixture=False, wonder_guard=True):
    """The specific values of one cell of a fixed-damage, variable-power or excluded move (``cell``: column -> value;
    ``dfn``: the defender as decoded, after entry); counts its case in ``seen`` (keys label:move:case:detail)."""
    def tag(*parts):
        key = ':'.join((label, move_id) + parts)
        seen[key] = seen.get(key, 0) + 1

    msg = f'{label} {move_id} into {dfn.get("species")} {dfn["types"]} {dfn["ability"]}'
    if move_id in EXCLUDED:
        if att['ok'] and dfn['ok'] and att['hp'] > 0 and dfn['hp'] > 0:
            test.assertFalse(valid, msg)
            test.assertFalse(v5ref.computable(move_id, dex()), msg)
            tag('not computed')
        return
    if not valid or move_id not in FIXED + VARIABLE:
        return
    case = _case(move_id, dfn, wonder_guard)
    sub = 'substitute' if dfn.get('substitute') else ''
    if case is not None:
        if mixture:   # a weighted mean over the classes, every one immune
            test.assertAlmostEqual(cell['immune'], 1.0, delta=1e-6, msg=msg)
            test.assertEqual((cell['env_min_frac'], cell['env_max_frac']), (0.0, 0.0), msg)
        else:
            test.assertEqual(cell['immune'], 1.0, msg)
        test.assertEqual(cell['log2_eff'], -3.0, msg)
        for n in IMMUNE_ZERO:
            test.assertEqual(cell[n], 0.0, f'{msg}: {n}')
        test.assertEqual((cell['hits_to_ko_min'], cell['hits_to_ko_max']), (8.0, 8.0), msg)
        for prefix in ('atk_boost_', 'def_boost_'):
            if cell.get(prefix + 'computed', 0.0) > 0:
                for u in (1, 2):
                    test.assertEqual((cell[f'{prefix}expected_frac_{u}'], cell[f'{prefix}ko1_{u}']), (0.0, 0.0),
                                     f'{msg}: {prefix}{u}')
                tag(case, 'setup')
        tag(case, sub)
    elif move_id in FIXED:
        test.assertEqual(cell['immune'], 0.0, msg)
        test.assertGreater(cell['max_frac'], 0.0, msg)
        if not mixture:   # the standing (or a fresh) Substitute breaks iff the level reaches its HP
            breaks = cell['hit_chance'] if att['level'] >= max(dfn['sub_hp'], 1) else 0.0
            test.assertEqual(cell['breaks_sub'], breaks, msg)
        tag('hits', 'wonderguard' if dfn['ability'] == 'wonderguard' else
            'levitate' if dfn['ability'] == 'levitate' else sub)


def require(test, seen, *patterns):
    for pattern in patterns:
        n = sum(v for k, v in seen.items() if fnmatchcase(k, pattern))
        test.assertGreater(n, 0, f'no coverage: {pattern} {dict(sorted(seen.items()))}')


def _sides(cats, nums, text, b):
    F = v5.field_columns()
    row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
    own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
    opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
    return row, [v5ref.after_entry(m, own_l) for m in row['own']], [v5ref.after_entry(m, opp_l) for m in row['opp']]


def point_cases(test, res):
    """Every cell of a point-semantics run (CellTests' result) through check_cell, and the mon KO sums (sum over their
    mons of the best KO-in-1 / KO-in-2 over the four moves) against the reference's cells. Returns the case counts."""
    from pokezero import damage_calc_reference as ref
    ref._DEX[0] = dex()
    F = v5.field_columns()
    cats, nums, text = res['cats'], res['nums'], res['text']
    seen = {}
    for b in range(len(cats)):
        row, own, opp = _sides(cats, nums, text, b)
        remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
        permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
        for direction, att_side, raw_side, dfn_side, base in (('mine', own, row['own'], opp, 0),
                                                               ('theirs', opp, row['opp'], own, 6)):
            cells, valid = res[direction], res['valid_' + direction]
            for i, att in enumerate(att_side):
                best = np.zeros((6, 2))
                for k, move_id in enumerate(att.get('moves', [])[:4]):
                    for j, dfn in enumerate(dfn_side):
                        ok = bool(valid[b, i, k, j])
                        check_cell(test, seen, direction, move_id, att, dfn,
                                   {n: float(v[b, i, k, j]) for n, v in cells.items()}, ok)
                        if ok:
                            c = v5ref.cell(att, move_id, dfn, row['weather'], remaining, permanent, dex())
                            best[j] = np.maximum(best[j], (c['ko1'], c['ko2']))
                keep = att['present'] and raw_side[i]['hp'] > 0 and att['sp_ok'] and att['max_hp'] > 0
                for n, name in enumerate(('sum_ko1_dealt', 'sum_ko2_dealt')):
                    exp = float(best[:, n].sum()) if keep else 0.0
                    got = float(res['mon'][name][b, base + i])
                    test.assertLessEqual(abs(got - exp), 4e-6 * max(1.0, exp), (b, direction, i, name, got, exp))
                    if keep and n == 0:
                        seen['mon sums'] = seen.get('mon sums', 0) + 1
    return seen


@requires_showdown()
class FixedDamageCellTests(unittest.TestCase):
    """Point semantics (cell_block, setup_eval through both setup blocks, the mon KO sums): CellTests' comparison of every
    cell with the reference on the edited corpus, then the specific values and the coverage of every case."""

    def check(self, ops):
        res = tv.CellTests.check(self, ops, edit=with_fixed_damage())
        seen = point_cases(self, res)
        require(self, seen,
                'mine:seismictoss:type:*', 'mine:nightshade:type:*',          # into a Ghost; into a Normal type
                'theirs:seismictoss:type:*', 'theirs:nightshade:type:*',
                '*:seismictoss:wonderguard:*',                                # a traced Wonder Guard, not super effective
                '*:nightshade:hits:wonderguard', '*:seismictoss:hits:wonderguard',   # super effective: it hits
                '*:type:substitute', '*:hits:substitute', '*:nightshade:hits:levitate', '*:type:setup',
                *(f'*:{m}:type:*' for m in VARIABLE), *(f'*:{m}:not computed' for m in EXCLUDED), 'mon sums')
        print(f'{ops.name} fixed-damage point cases: {dict(sorted(seen.items()))}')

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())

    def duels(self, cases):
        """One row per case (attacker, defender, defender's ability or None, move, level, my Atk or None): my active the
        attacker with ``move`` its only move, their active the defender, both at full HP and the case's level, no
        stages, status, or item of mine; the rest of each row synthetic. Every cell column against the reference;
        returns the kernel's cell per case."""
        from pokezero import damage_calc_reference as ref
        ref._DEX[0] = dex()
        cats, nums, tables, text = with_fixed_damage()(*tv.synthetic(len(cases), 5))
        rows = {t: r for r, t in enumerate(text) if t}
        L, F = dc.LAYOUT, v5.field_columns()
        active = lambda b, lo: next(i for i in range(6) if nums[b, lo + i, L['ACTIVE']] > 0.5)
        for b, (attacker, defender, ability, move, level, atk) in enumerate(cases):
            me, them = active(b, 1), active(b, 7)
            _species(cats, nums, rows, b, 1 + me, attacker, None)
            _species(cats, nums, rows, b, 7 + them, defender, ability)
            for t in (1 + me, 7 + them):
                nums[b, t, L['LEVEL']] = level / 100
                nums[b, t, L['HP_FRACTION']] = 1.0
                nums[b, t, list(L['BOOST'])] = 0.0
                cats[b, t, L['CAT_STATUS']] = 0
            cats[b, 1 + me, L['CAT_ITEM']] = 0
            if atk is not None:
                nums[b, 1 + me, L['ACTUAL'][1]] = atk / 714
            _moves(cats, nums, rows, set(), b, 1 + me, (move,))
        ops = dc.NumpyOps()
        out = v5.compute(cats, nums, dc.device_tables(v5.extend_tables(tables, text, dex()), ops), ops)
        cells = []
        for b, (attacker, defender, _, move, level, _) in enumerate(cases):
            me, them = active(b, 1), active(b, 7)
            got = {n: float(v[b, me, 0, them]) for n, v in out['mine'].items()}
            self.assertTrue(bool(out['valid_mine'][b, me, 0, them]))
            row, own, opp = _sides(cats, nums, text, b)
            self.assertEqual((own[me]['species'], own[me]['level'], own[me]['moves'], opp[them]['species']),
                             (attacker, level, [move], defender))
            remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
            permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
            exp = v5ref.cell(own[me], move, opp[them], row['weather'], remaining, permanent, dex())
            for n in v5.CELL_COLUMNS:
                self.assertAlmostEqual(got[n], exp[n], delta=2e-6 * max(1.0, abs(exp[n])), msg=(b, n))
            cells.append((got, opp[them]))
        return cells

    def test_evidence_wire(self):
        """r5a wires 66/68 turn 5: Lv 74 Deoxys-Defense's Seismic Toss into Misdreavus (Ghost, Levitate) is immune, and
        the twins agree; a Night Shade into a Normal type and a Seismic Toss into a traced Wonder Guard likewise; Night
        Shade into Shedinja (super effective) hits for the level."""
        cells = self.duels((('deoxysdefense', 'misdreavus', None, 'seismictoss', 74, None),
                            ('dusclops', 'snorlax', None, 'nightshade', 74, None),
                            ('blissey', 'gardevoir', 'wonderguard', 'seismictoss', 74, None),
                            ('dusclops', 'shedinja', None, 'nightshade', 74, None)))
        for got, _ in cells[:3]:
            self.assertEqual((got['immune'], got['log2_eff'], got['max_frac'], got['ko1']), (1.0, -3.0, 0.0, 0.0))
        got, _ = cells[3]   # 74 damage into Shedinja's 1 HP: KO-in-1 at the move's accuracy
        self.assertEqual((got['immune'], got['hit_chance'], got['ko1']), (0.0, 1.0, 1.0))

    def test_resisted_to_zero_deals_one(self):
        """A weak hit resisted down to a base of 0 still deals 1 (Gen 3 modifyDamage): Reversal at full HP (power 20)
        from a Lv 80 Snorlax with 20 Atk into a Lv 80 Crobat (Poison/Flying: 0.25x, no STAB), base 1 + 2 = 3 -> 0;
        a critical hit doubles it to 6 -> 1. Every roll is 1."""
        (got, them), = self.duels((('snorlax', 'crobat', None, 'reversal', 80, 20),))
        one = float(np.float32(1) / np.float32(max(them['hp'], 1)))
        self.assertEqual((got['immune'], got['log2_eff']), (0.0, -2.0))
        self.assertEqual((got['min_frac'], got['max_frac'], got['crit_max_frac']), (one, one, one))


@requires_showdown()
class FixedDamageMixtureTests(unittest.TestCase):
    """Mixture semantics (cell_block and setup_eval per class, class_envelope over every class): MineMixtureTests'
    and TheirsMixtureTests' comparison with the reference on the edited corpora (their K1 slots kept), then the
    specific values: Night Shade into a Normal K1 species (Snorlax, Blissey: every defender class immune), Blissey's
    Seismic Toss (a K1 candidate) into my Ghosts and traced Wonder Guards."""
    M, R = tcl.TheirsMixtureTests.M, tcl.TheirsMixtureTests.R   # read by TheirsMixtureTests.check

    def mine(self, ops):
        res = tcl.MineMixtureTests.check(self, ops, edit=with_fixed_damage(opponents=False))
        seen = {}
        cats, nums, text, cells, valid = res['cats'], res['nums'], res['text'], res['mine'], res['valid_mine']
        for b in range(len(cats)):
            row, own, opp = _sides(cats, nums, text, b)
            for j, them in enumerate(opp):
                if not row['opp'][j]['present'] or them['species'] not in tcl.K1['species']:
                    continue
                for i, att in enumerate(own):
                    for k, move_id in enumerate(att.get('moves', [])[:4]):
                        # the classes' abilities are the posterior's, not the row's: no Wonder Guard case here
                        check_cell(self, seen, 'mine', move_id, att, them,
                                   {n: float(v[b, i, k, j]) for n, v in cells.items()}, bool(valid[b, i, k, j]),
                                   mixture=True, wonder_guard=False)
        require(self, seen, 'mine:nightshade:type:*', 'mine:nightshade:type:setup', 'mine:seismictoss:hits:*')
        print(f'{ops.name} fixed-damage mine mixture cases: {dict(sorted(seen.items()))}')

    def theirs(self, ops):
        M, R = self.M, self.R
        res = tcl.TheirsMixtureTests.check(self, ops, edit=with_fixed_damage(opponents=False))
        seen = {}
        cats, nums, text, cells, valid = res['cats'], res['nums'], res['text'], res['theirs'], res['valid_theirs']
        for b in range(len(cats)):
            row, own, opp = _sides(cats, nums, text, b)
            for j, them in enumerate(opp):
                if not row['opp'][j]['present'] or them['species'] not in tcl.K1['species']:
                    continue
                for m, _, move, _, in_pool, _ in v5ref.their_candidates(row['opp'][j], tcl.K1['species'][them['species']],
                                                                        M, R):
                    if not in_pool:
                        continue
                    for i, me in enumerate(own):
                        check_cell(self, seen, 'theirs', move, them, me,
                                   {n: float(v[b, j, m, i]) for n, v in cells.items()}, bool(valid[b, j, m, i]),
                                   mixture=True)
        require(self, seen, 'theirs:seismictoss:type:*')
        print(f'{ops.name} fixed-damage theirs mixture cases: {dict(sorted(seen.items()))}')

    def test_numpy_backend(self):
        self.mine(dc.NumpyOps())
        self.theirs(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.mine(dc.TorchOps('cpu'))
        self.theirs(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.mine(dc.JaxOps())
        self.theirs(dc.JaxOps())


@requires_showdown()
class FixedDamageA3Tests(unittest.TestCase):
    """A3 and candidate compaction stay bitwise the full enumeration with immune fixed-damage cells present (A3's
    corpus with the edit), under point and mixture semantics."""
    run_ops = ta3.A3BitwiseTests.run_ops

    @classmethod
    def setUpClass(cls):
        cls.edit = with_fixed_damage(opponents=False)
        cls.data = ta3.corpus(24, 97, edit=cls.edit)

    def test_corpus_has_immune_fixed_cells(self):
        cats, nums, ext, CT = self.data
        ops = dc.NumpyOps()
        L = dc.LAYOUT
        rows = [self.edit.text.index('belief:possible_move:' + m) for m in FIXED]
        for classes in (None, dc.device_tables(CT, ops)):
            out = v5.compute(cats, nums, dc.device_tables(ext, ops), ops, law_lanes=True, classes=classes)
            s_idx = to_numpy(out['raw']['s_idx'])
            moves = np.take_along_axis(cats[:, 1:7, L['CAT_MOVE']:L['CAT_MOVE'] + 16], s_idx, -1)
            immune = (np.isin(moves, rows)[..., None] & to_numpy(out['valid_mine'])
                      & (to_numpy(out['mine']['immune']) > 0.5))
            self.assertGreater(int(immune.sum()), 0, f'classes={classes is not None}')
            print(f'A3 corpus: {int(immune.sum())} immune fixed-damage mine cells (classes={classes is not None})')

    def test_numpy(self):
        self.run_ops(dc.NumpyOps(), classes=True)
        self.run_ops(dc.NumpyOps(), classes=False)

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch(self):
        self.run_ops(dc.TorchOps('cpu'), classes=True)
        self.run_ops(dc.TorchOps('cpu'), classes=False)

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_eager(self):
        self.run_ops(dc.JaxOps(), classes=True, variants=(None,))


if __name__ == '__main__':
    unittest.main()
