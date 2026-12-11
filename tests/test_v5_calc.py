"""v5 inputs calculator (pokezero.v5_calc): repeated-use semantics against the scalar reference.

KO-in-1/2/3 of my active's four moves onto their active, on synthetic rows from the gen3 randbats pool, under every
weather timing the pool can produce (move weather with 1, 2 and 5 turns left, permanent ability weather, none) and with
and without a held White Herb, in the numpy, Torch and JAX backends. CPU only.
"""
import unittest

import numpy as np

from pokezero import damage_calc as dc, damage_calc_reference as ref, v5_calc as v5, v5_calc_reference as v5ref
from _showdown_root import requires_showdown, showdown_root
from test_damage_calc import dex, synthetic, to_numpy

try:
    import torch
except ImportError:
    torch = None
try:
    import jax  # noqa: F401
except ImportError:
    jax = None

# (weather, remaining turns at the decision, permanent)
SCENARIOS = (('raindance', 1, False), ('raindance', 2, False), ('raindance', 5, False), ('raindance', 5, True),
             ('sunnyday', 1, False), ('sunnyday', 2, False), ('sunnyday', 5, True), ('', 0, False))


def active_pairs(o, T, cats, nums):
    """My active's move dicts vs their active (shape [B, 4]), as v1's group A builds them."""
    own, opp, my, _, _, _ = dc._decode(o, o.i32(o.asarray(cats)), o.f32(o.asarray(nums)), T)
    own_act = own['active'] & own['present']
    opp_act = opp['active'] & opp['present']
    my_idx, opp_idx = o.argmax(own_act, -1), o.argmax(opp_act, -1)
    me = {k: dc._gather1(o, v, my_idx) for k, v in own.items()}
    them = {k: dc._gather1(o, v, opp_idx) for k, v in opp.items()}
    shape = tuple(my['present'].shape)
    att = {k: o.broadcast_to(me[k][:, None], shape) for k in dc.ATT_KEYS}
    dfn = {k: o.broadcast_to(them[k][:, None], shape) for k in dc.DEF_KEYS}
    mv = dc._bc(o, my, shape)
    valid = my['present'] & my['computed'] & me['ok'][:, None] & them['ok'][:, None] & mv['ko_n']
    return att, dfn, mv, me, them, valid


@requires_showdown()
class RepeatedUseTests(unittest.TestCase):
    def check(self, ops, rows=60, seed=11):
        cats, nums, tables, text = synthetic(rows, seed)
        T = dc.device_tables(tables, ops)
        att, dfn, mv, me, them, valid = active_pairs(ops, T, cats, nums)
        shape = tuple(valid.shape)
        checked = 0
        for weather, remaining, permanent in SCENARIOS:
            for herb in (False, True):
                code = dc.WX[weather] if weather else 0
                W = ops.asarray(np.full(shape, code, np.int32))
                rem = ops.asarray(np.full(shape, remaining, np.int32))
                perm = ops.asarray(np.full(shape, permanent, bool))
                sup = dc._is(att['ability'], dc.SUPPRESSORS) | dc._is(dfn['ability'], dc.SUPPRESSORS)
                tgt = dc._target(ops, {k: ops.broadcast_to(them[k][:, None], shape) for k in
                                       ('hp', 'max_hp', 'd1', 'd2', 'ability', 'status', 'tox_stage', 'leftovers')}, W, sup)
                kos = [to_numpy(x) for x in v5.repeated_use_ko(ops, T, att, mv, dfn, tgt, W, rem, perm, sup,
                                                                ops.asarray(np.full(shape, herb, bool)))]
                ok = to_numpy(valid)
                ref._DEX[0] = dex()
                for b in range(rows):
                    row = ref.decode_row(cats[b], nums[b], text, dex())
                    me_r = next((m for m in row['own'] if m['active'] and m['present']), None)
                    them_r = next((m for m in row['opp'] if m['active'] and m['present']), None)
                    for k, (present, move_id) in enumerate(row['my_moves']):
                        if not ok[b, k] or not present or not move_id or me_r is None or them_r is None:
                            continue
                        exp = v5ref.ko_case(me_r, move_id, them_r, weather, remaining, permanent, dex(),
                                            white_herb=herb)
                        for u in range(3):
                            if exp[u] is None:
                                continue
                            self.assertAlmostEqual(float(kos[u][b, k]), exp[u], delta=2e-6,
                                                   msg=f'{ops.name} row {b} move {move_id} {weather}/{remaining}/'
                                                       f'{permanent} herb={herb} ko{u + 1}')
                            checked += 1
        self.assertGreater(checked, 500)
        return checked

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())

    def test_move_weather_runs_out_between_uses(self):
        """With 1 turn of rain left, use 2 sees no rain; with permanent rain every use does."""
        o = dc.NumpyOps()
        mv = dict(special=np.zeros(3, np.int32))
        weather = np.full(3, dc.WX['raindance'], np.int32)
        sup = np.zeros(3, bool)
        ws, phases = v5.use_weather(o, mv, weather, np.array([1, 2, 5]), np.zeros(3, bool), sup)
        self.assertEqual([w.tolist() for w in ws], [[dc.WX['raindance']] * 3, [0, dc.WX['raindance'], dc.WX['raindance']],
                                                    [0, 0, dc.WX['raindance']]])
        ws, _ = v5.use_weather(o, mv, weather, np.array([1, 1, 1]), np.ones(3, bool), sup)
        self.assertTrue(all((w == dc.WX['raindance']).all() for w in ws))



def with_field(cats, nums, seed):
    """Synthetic rows with realistic field state: weather turns (move weather 1-5, or permanent) and Spikes layers."""
    rng = np.random.default_rng(seed)
    F = v5.field_columns()
    nums = nums.copy()
    L = dc.LAYOUT
    for b in range(len(cats)):
        if cats[b, 0, L['FIELD_WEATHER']] > 0:
            if rng.random() < 0.4:
                nums[b, 0, F['WEATHER_PERMANENT']] = 1.0
                nums[b, 0, F['WEATHER_TURNS']] = 1.0
            else:
                nums[b, 0, F['WEATHER_TURNS']] = rng.integers(1, 6) / 5.0
        nums[b, 0, F['SELF_HAZARDS']] = rng.integers(0, 4) / 3.0
        nums[b, 0, F['OPP_HAZARDS']] = rng.integers(0, 4) / 3.0
        nums[b, 0, F['SLEEP_CLAUSE_BLOCKS_SELF']] = float(rng.random() < 0.3)
        nums[b, 0, F['SLEEP_CLAUSE_BLOCKS_OPP']] = float(rng.random() < 0.3)
    return nums


BOOST_MOVES = ('swordsdance', 'calmmind', 'bulkup', 'dragondance', 'curse', 'tailglow', 'bellydrum', 'agility')


def with_boosts(cats, nums, text, seed, p=0.5):
    """Boosting moves (and Agility, which is no damage boost) written into move slots: my mons one of their first four
    moves, theirs one of their first four revealed buckets, each with probability ``p``."""
    rng = np.random.default_rng(seed + 2)
    L = dc.LAYOUT
    rows = {m: text.index('belief:possible_move:' + m) for m in BOOST_MOVES if 'belief:possible_move:' + m in text}
    names = sorted(rows)
    cats = cats.copy()
    for b in range(len(cats)):
        for t in range(1, 13):
            if rng.random() >= p:
                continue
            ks = [k for k in range(16) if cats[b, t, L['CAT_MOVE'] + k] > 0
                  and (t <= 6 or nums[b, t, L['PP_VALID'] + k] > 0.5)][:4]
            if ks:
                cats[b, t, L['CAT_MOVE'] + ks[rng.integers(len(ks))]] = rows[names[rng.integers(len(names))]]
    return cats


@requires_showdown()
class CellTests(unittest.TestCase):
    """mine and theirs cells (point semantics, bench mons after entry) against v5_calc_reference.cell, and their setup
    blocks against v5_calc_reference.setup_cells."""

    def check(self, ops, rows=40, seed=23, edit=None):
        """``edit(cats, nums, tables, text)`` -> the same, applied to the corpus before the run (focused cases)."""
        cats, nums, tables, text = synthetic(rows, seed)
        nums = with_field(cats, nums, seed)
        cats = with_boosts(cats, nums, text, seed)
        if edit is not None:
            cats, nums, tables, text = edit(cats, nums, tables, text)
        T = dc.device_tables(v5.extend_tables(tables, text, dex()), ops)
        out = v5.compute(ops.asarray(cats), ops.asarray(nums), T, ops)
        mine = {k: to_numpy(v) for k, v in out['mine'].items()}
        theirs = {k: to_numpy(v) for k, v in out['theirs'].items()}
        vm, vt = to_numpy(out['valid_mine']), to_numpy(out['valid_theirs'])
        F = v5.field_columns()
        ref._DEX[0] = dex()
        checked, bad = 0, []
        seen = dict.fromkeys(('mine_atk', 'mine_def', 'theirs_atk', 'theirs_def', 'drum_on', 'drum_off', 'combined',
                              'ghost_curse'), 0)
        setup_names = {'mine': v5.MINE_SETUP, 'theirs': v5.THEIRS_SETUP}
        for b in range(rows):
            row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
            remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
            permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
            own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
            opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
            own = [v5ref.after_entry(m, own_l) for m in row['own']]
            opp = [v5ref.after_entry(m, opp_l) for m in row['opp']]
            for direction, att_side, dfn_side, cells, valid in (('mine', own, opp, mine, vm),
                                                                  ('theirs', opp, own, theirs, vt)):
                for i, att in enumerate(att_side):
                    for k, move_id in enumerate(att.get('moves', [])[:4]):
                        for j, dfn in enumerate(dfn_side):
                            alive = att['ok'] and dfn['ok'] and att['hp'] > 0 and dfn['hp'] > 0
                            if alive and move_id in v5ref.STATUS_MOVES:
                                blocked = bool(nums[b, 0, F['SLEEP_CLAUSE_BLOCKS_SELF' if direction == 'mine' else
                                                         'SLEEP_CLAUSE_BLOCKS_OPP']] > 0.5)
                                got = tuple(float(cells[n][b, i, k, j]) for n in ('status_can_land',
                                                                                    'status_block_prob', 'hit_chance'))
                                exp = v5ref.status_cell(att, move_id, dfn, row['weather'], blocked)
                                if any(abs(g - e) > 2e-6 for g, e in zip(got, exp)):
                                    bad.append((direction, b, i, k, j, move_id, 'status', got, exp))
                                checked += 1
                                continue
                            expected_valid = alive and v5ref.computable(move_id, dex())
                            if bool(valid[b, i, k, j]) != expected_valid:
                                bad.append((direction, b, i, k, j, move_id, 'validity'))
                                continue
                            if not expected_valid:
                                for name in setup_names[direction]:
                                    if float(cells[name][b, i, k, j]) != 0.0:
                                        bad.append((direction, b, i, k, j, move_id, name, 'nonzero on an invalid cell'))
                                continue
                            exp = v5ref.cell(att, move_id, dfn, row['weather'], remaining, permanent, dex())
                            exp.update(v5ref.setup_cells(att, move_id, dfn, row['weather'], remaining, permanent,
                                                         dex(), opponent_driven='def' if direction == 'mine' else 'atk'))
                            self.assertEqual(set(exp) - set(v5.CELL_COLUMNS), set(setup_names[direction]))
                            for name, value in exp.items():
                                got = float(cells[name][b, i, k, j])
                                if abs(got - value) > 2e-6 * max(1.0, abs(value)):
                                    bad.append((direction, b, i, k, j, move_id, name, got, value))
                            checked += 1
                            seen[direction + '_atk'] += exp['atk_boost_computed'] > 0
                            seen[direction + '_def'] += exp['def_boost_computed'] > 0
                            for mon, offensive in ((att, True), (dfn, False)):
                                choice = v5ref.boost_choice(mon, offensive)
                                if choice == 'bellydrum':
                                    seen['drum_on' if 2 * mon['hp'] > max(mon['max_hp'], 1) and mon['boosts']['atk'] < 6
                                         else 'drum_off'] += 1
                                if choice in ('calmmind', 'bulkup', 'dragondance', 'curse'):
                                    seen['combined'] += 1
                                if 'curse' in mon.get('moves', [])[:4] and 'ghost' in mon['types']:
                                    seen['ghost_curse'] += 1
        self.assertEqual(bad[:5], [])
        self.assertGreater(checked, 300)
        for key in ('mine_atk', 'mine_def', 'theirs_atk', 'theirs_def', 'drum_on', 'combined'):
            self.assertGreater(seen[key], 0, f'no coverage: {key} {seen}')
        print(f'{ops.name} setup coverage {seen}')
        return dict(cats=cats, nums=nums, text=text, mine=mine, theirs=theirs, valid_mine=vm, valid_theirs=vt,
                    mon={k: to_numpy(v) for k, v in out['mon'].items()})

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())


def with_pp(cats, nums, seed):
    """PP state on every move bucket: own buckets valid with probability 0.8, any fraction k/64 on both sides."""
    rng = np.random.default_rng(seed + 1)
    F = v5.field_columns()
    L = dc.LAYOUT
    nums = nums.copy()
    for b in range(len(cats)):
        for t in range(1, 13):
            for k in range(16):
                nums[b, t, F['OPP_MOVE_PP_OFFSET'] + k] = rng.integers(0, 65) / 64.0
                if t <= 6:
                    nums[b, t, L['PP_VALID'] + k] = float(rng.random() < 0.8)
    return nums


@requires_showdown()
class DescriptorTests(unittest.TestCase):
    """move_desc (per-move descriptors, both sides) against v5_calc_reference.descriptors."""

    def check(self, ops, rows=120, seed=31):
        cats, nums, tables, text = synthetic(rows, seed)
        nums = with_pp(cats, with_field(cats, nums, seed), seed)
        T = dc.device_tables(v5.extend_tables(tables, text, dex()), ops)
        out = v5.compute(ops.asarray(cats), ops.asarray(nums), T, ops)
        desc = {k: to_numpy(v) for k, v in out['move_desc'].items()}
        self.assertEqual(tuple(desc['pp_left'].shape), (rows, 12, 4))
        F = v5.field_columns()
        ref._DEX[0] = dex()
        bad, checked, nonzero = [], 0, dict.fromkeys(v5.DESC_COLUMNS, 0)
        for b in range(rows):
            row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
            own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
            opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
            own = [v5ref.after_entry(m, own_l) for m in row['own']]
            opp = [v5ref.after_entry(m, opp_l) for m in row['opp']]
            act = lambda side: next((m for m in side if m['active'] and m['present']), None)
            for base, side, foe in ((0, own, act(opp)), (6, opp, act(own))):
                for i, mon in enumerate(side):
                    exp = v5ref.descriptors(mon, row['weather'], foe, dex()) if mon['present'] else []
                    for k in range(4):
                        e = exp[k] if k < len(exp) else dict.fromkeys(v5.DESC_COLUMNS, 0.0)
                        for name in v5.DESC_COLUMNS:
                            got = float(desc[name][b, base + i, k])
                            if abs(got - e[name]) > 2e-6:
                                bad.append((b, base + i, k, mon.get('buckets', [])[k:k + 1], name, got, e[name]))
                            nonzero[name] += e[name] != 0
                        checked += k < len(exp)
        self.assertEqual(bad[:5], [])
        self.assertGreater(checked, 1500)
        for name, n in nonzero.items():
            self.assertGreater(n, 5, f'no coverage of {name}')
        return nonzero

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())



EXTRA_TOKENS = ('volatile:leechseed', 'volatile:yawn', 'volatile:confusion', 'volatile:mustrecharge')
STATE_ABILITIES = ('swiftswim', 'chlorophyll', 'shadowtag', 'arenatrap', 'magnetpull', 'levitate', 'earlybird',
                   'liquidooze', 'sandveil', 'cloudnine')


def synthetic5(rows, seed):
    """synthetic() with the volatile tokens v5 reads added to the vocabulary (appended: existing rows keep their ids),
    numeric rows widened to every column v5 reads."""
    cats, nums, _, text = synthetic(rows, seed)
    tokens = list(text[1:]) + [t for t in EXTRA_TOKENS if t not in text]
    tables, meta = dc.build_tables(tokens, dex())
    width = max(nums.shape[2], max(v5.field_columns().values()) + 1, v5.CONFLICT_LANE + 1)
    wide = np.zeros(nums.shape[:2] + (width,), np.float32)
    wide[..., :nums.shape[2]] = nums
    return cats, wide, tables, meta['text']


def with_state(cats, nums, text, seed):
    """Per-mon clocks and volatiles v5's scalars read: sleep turns and Rest, stall counter, confusion and its turns,
    Truant loaf, recharge, Leech Seed, Wish pending per side, abilities that change speed, trapping and residuals."""
    rng = np.random.default_rng(seed + 3)
    F = v5.field_columns()
    L = dc.LAYOUT
    cats, nums = cats.copy(), nums.copy()
    row = {t: i for i, t in enumerate(text) if t}
    abil = [a for a in STATE_ABILITIES if 'belief:possible_ability:' + a in row]
    for b in range(len(cats)):
        if cats[b, 0, L['FIELD_WEATHER']] == 0 and rng.random() < 0.5:   # ability weather (Drizzle / Drought)
            cats[b, 0, L['FIELD_WEATHER']] = row['weather:raindance' if rng.random() < 0.5 else 'weather:sunnyday']
            nums[b, 0, F['WEATHER_PERMANENT']] = 1.0
            nums[b, 0, F['WEATHER_TURNS']] = 1.0
        nums[b, 0, F['SELF_WISH_PENDING']] = float(rng.random() < 0.3)
        nums[b, 0, F['OPP_WISH_PENDING']] = float(rng.random() < 0.3)
        for t in range(1, 13):
            tc, tn = cats[b, t], nums[b, t]
            if tn[L['PRESENT']] < 0.5:
                continue
            if rng.random() < 0.15:
                tc[L['CAT_STATUS']] = row['status:slp']
            if text[tc[L['CAT_STATUS']]] == 'status:slp':
                tn[F['SLEEP_TURNS']] = int(rng.integers(0, 5)) / 5
                tn[F['REST_SLEEP']] = float(rng.random() < 0.4)
            if rng.random() < 0.3 and abil:
                a = row['belief:possible_ability:' + abil[rng.integers(len(abil))]]
                tc[L['CAT_ABILITY']] = a
                if t >= 7:   # revealed, or unrevealed between it and a second possible ability
                    other = row['belief:possible_ability:' + abil[rng.integers(len(abil))]]
                    tc[L['CAT_ABILITY'] + 1] = 0 if rng.random() < 0.5 else (other if other != a else 0)
                    tn[L['REVEALED_ABILITY']] = float(tc[L['CAT_ABILITY'] + 1] == 0)
            if tn[L['ACTIVE']] > 0.5:
                tn[F['STALL_COUNTER']] = int(rng.integers(0, 5)) / 8
                tn[F['TRUANT_LOAF']] = float(rng.random() < 0.15)
                free = [c for c in L['VOLATILE'][1:] if tc[c] == 0]
                for vol in ('volatile:leechseed', 'volatile:confusion', 'volatile:mustrecharge', 'volatile:yawn'):
                    if free and rng.random() < 0.3:
                        tc[free.pop()] = row[vol]
                        if vol == 'volatile:confusion':
                            tn[F['CONFUSION_TURNS']] = int(rng.integers(0, 5)) / 5
        for j in range(6):
            nums[b, 23 + j, v5.CONFLICT_LANE] = float(rng.random() < 0.2)
    return cats, nums


@requires_showdown()
class ScalarTests(unittest.TestCase):
    """pair, mon and field scalars against v5_calc_reference.pair_cell / mon_scalars / field_scalars."""

    def check(self, ops, rows=40, seed=41):
        cats, nums, tables, text = synthetic5(rows, seed)
        nums = with_field(cats, nums, seed)
        cats = with_boosts(cats, nums, text, seed)
        cats, nums = with_state(cats, nums, text, seed)
        T = dc.device_tables(v5.extend_tables(tables, text, dex()), ops)
        out = v5.compute(ops.asarray(cats), ops.asarray(nums), T, ops, law_lanes=True)
        pair = {k: to_numpy(v) for k, v in out['pair'].items()}
        mon = {k: to_numpy(v) for k, v in out['mon'].items()}
        field = {k: to_numpy(v) for k, v in out['field'].items()}
        self.assertEqual(set(pair), set(v5.PAIR_COLUMNS))
        self.assertEqual(set(mon), set(v5.MON_COLUMNS))
        self.assertEqual(set(field), set(v5.FIELD_COLUMNS))
        F = v5.field_columns()
        ref._DEX[0] = dex()
        bad, seen = [], {}
        count = lambda key: seen.__setitem__(key, seen.get(key, 0) + 1)
        close = lambda got, exp: abs(got - exp) <= 2e-6 * max(1.0, abs(exp))
        for b in range(rows):
            row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
            remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
            permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
            own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
            opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
            own = [v5ref.after_entry(m, own_l) for m in row['own']]
            opp = [v5ref.after_entry(m, opp_l) for m in row['opp']]
            for i, me in enumerate(own):
                for j, them in enumerate(opp):
                    ok = me['ok'] and them['ok'] and me['hp'] > 0 and them['hp'] > 0
                    exp = v5ref.pair_cell(me, them, row['weather']) if ok else dict.fromkeys(v5.PAIR_COLUMNS, 0.0)
                    for name, value in exp.items():
                        if not close(float(pair[name][b, i, j]), value):
                            bad.append(('pair', b, i, j, name, float(pair[name][b, i, j]), value))
                    if ok:
                        count('pair')
                        for name in ('tie', 'speed_ability_possible', 'i_trap_them', 'they_trap_me'):
                            count(name) if exp[name] else None
                        count('boost_flips') if exp['first_after_my_boost'] != exp['p_first'] else None
                        count('par_flips') if exp['first_if_they_paralysed'] != exp['p_first'] else None

            def ko_sums(att_side, dfn_side):
                sums = []
                for att in att_side:
                    k1 = k2 = 0.0
                    for dfn in dfn_side:
                        best1 = best2 = 0.0
                        for move_id in att.get('moves', [])[:4]:
                            if (att['ok'] and dfn['ok'] and att['hp'] > 0 and dfn['hp'] > 0
                                    and move_id not in v5ref.STATUS_MOVES and v5ref.computable(move_id, dex())):
                                c = v5ref.cell(att, move_id, dfn, row['weather'], remaining, permanent, dex())
                                best1, best2 = max(best1, c['ko1']), max(best2, c['ko2'])
                        k1, k2 = k1 + best1, k2 + best2
                    sums.append((k1, k2))
                return sums

            for base, side, raw, foes, pending, sums in (
                    (0, own, row['own'], opp, nums[b, 0, F['SELF_WISH_PENDING']] > 0.5, ko_sums(own, opp)),
                    (6, opp, row['opp'], own, nums[b, 0, F['OPP_WISH_PENDING']] > 0.5, ko_sums(opp, own))):
                for i, d in enumerate(side):
                    exp = v5ref.mon_scalars(d, raw[i], foes, row['weather'], remaining, permanent, bool(pending), sums[i])
                    for name, value in exp.items():
                        if not close(float(mon[name][b, base + i]), value):
                            bad.append(('mon', b, base + i, name, float(mon[name][b, base + i]), value))
                    for name in ('residual_frac_per_turn', 'leech_drain_frac', 'wish_hp_after', 'entry_ko', 'sum_ko1_dealt'):
                        count(name) if exp[name] else None
                    count('faint_clock') if 0 < exp['residual_faint_turns'] < v5ref.FAINT_CAP else None
                    count('wake') if 0 < exp['wake_chance'] < 1 else None
                    count('acts') if 0 < exp['acts_chance'] < 1 else None
                    count('protect') if 0 < exp['protect_success'] < 1 else None
            conflicts = [bool(nums[b, 23 + j, v5.CONFLICT_LANE] > 0.5) for j in range(6)]
            exp = v5ref.field_scalars(row, conflicts)
            for name, value in exp.items():
                if not close(float(field[name][b]), value):
                    bad.append(('field', b, name, float(field[name][b]), value))
        self.assertEqual(bad[:5], [])
        for key in ('pair', 'i_trap_them', 'they_trap_me', 'speed_ability_possible', 'boost_flips', 'par_flips',
                    'residual_frac_per_turn', 'leech_drain_frac', 'wish_hp_after', 'faint_clock', 'wake', 'acts',
                    'protect', 'sum_ko1_dealt'):
            self.assertGreater(seen.get(key, 0), 0, f'no coverage: {key} {seen}')
        print(f'{ops.name} scalar coverage {seen}')

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())

    def test_speed_matches_showdown_rounding(self):
        """Paralysed speeds: (stat * 1024 + 2047) >> 12, not stat // 4 (103 -> 26); Swift Swim + paralysis -> 2048."""
        o = dc.NumpyOps()
        mon = dict(spe=np.array([103, 103, 103, 101]), b_spe=np.zeros(4, np.int32),
                   status=np.array([dc.ST['par'], dc.ST['par'], 0, dc.ST['par']]),
                   ability=np.array([0, dc.AB['swiftswim'], dc.AB['swiftswim'], 0]))
        got = v5.speed(o, mon, np.full(4, dc.WX['raindance']), np.zeros(4, bool))
        self.assertEqual(got.tolist(), [26, 51, 206, 25])



def reference_features(raw, masks):
    """PREREG 1.5 written out independently: per column type, clip and scale, zero where absent, round to float16."""
    frac_cur = {'min_frac', 'expected_frac', 'max_frac', 'capped_expected_frac', 'crit_max_frac', 'env_min_frac',
                'env_max_frac', 'recoil_frac', 'pursuit_switch_frac'}
    frac_max = {'expected_frac_of_max', 'heal_frac', 'residual_frac_per_turn', 'leech_drain_frac', 'wish_hp_after',
                'entry_hp_frac'}
    caps = {'hits_to_ko_min': 8, 'hits_to_ko_max': 8, 'residual_faint_turns': 16, 'pp_left': 64, 'base_power': 150,
            'priority': 5}
    out = {}
    for group, names in v5.GROUPS.items():
        cols = []
        for name in names:
            x = np.asarray(raw[group][name], np.float32)
            if name in frac_cur or name.endswith(('_expected_frac_1', '_expected_frac_2')):
                x = np.clip(x, np.float32(0), np.float32(4)) * np.float32(2) + np.float32(-1)
            elif name in frac_max:
                x = np.clip(x, np.float32(-1), np.float32(4)) * np.float32(4) + np.float32(-1)
            elif name in caps:
                x = x * np.float32(1 / caps[name]) + np.float32(0)
            elif name.startswith(('sum_ko', 'alive_', 'unrevealed_', 'hp_total_', 'conflict_')):
                x = x * np.float32(1 / 6) + np.float32(0)
            elif name == 'log2_eff':
                x = x * np.float32(0.5) + np.float32(0)
            elif name == 'speed_log_ratio':
                x = np.clip(x, np.float32(-2), np.float32(2)) * np.float32(0.5) + np.float32(0)
            elif name.endswith('_entropy'):
                x = x * np.float32(1 / np.log(4.0)) + np.float32(0)
            elif name == 'sd_expected_frac':
                x = x * np.float32(2) + np.float32(0)
            if group in ('mine', 'theirs'):
                status = masks['status_' + group]
                mask = (status if name in ('status_can_land', 'status_block_prob') else
                        masks[group] | status if name in ('hit_chance', 'p_move', 'locked_out', 'reserved', 'in_pool')
                        else masks[group])
                for prefix in ('atk_boost_', 'def_boost_'):
                    if name.startswith(prefix):
                        mask = np.asarray(raw[group][prefix + 'computed']) > 0.5
            else:
                mask = masks.get(group)
            if mask is not None:
                x = np.where(mask, x, np.float32(0))
            cols.append(x)
        out[group] = np.stack(cols, -1).astype(np.float16)
    return out


@requires_showdown()
class FeatureTests(unittest.TestCase):
    """Canonical float16 features: shapes, the normalisation against an independent writing of PREREG 1.5, and the
    agreement of the three backends on the canonical values (measured: equal, or one float16 step apart)."""

    @classmethod
    def setUpClass(cls):
        cats, nums, tables, text = synthetic5(48, 53)
        nums = with_pp(cats, with_field(cats, nums, 53), 53)
        cats = with_boosts(cats, nums, text, 53)
        cls.cats, cls.nums = with_state(cats, nums, text, 53)
        cls.tables = v5.extend_tables(tables, text, dex())
        cls.ref = {}

    def features(self, ops):
        T = dc.device_tables(self.tables, ops)
        out = v5.compute(ops.asarray(self.cats), ops.asarray(self.nums), T, ops, law_lanes=True)
        feats = {k: to_numpy(v) for k, v in v5.features(out, ops).items()}
        raw = {g: {k: to_numpy(v) for k, v in out[g].items()} for g in v5.GROUPS}
        masks = {k: to_numpy(v) for k, v in out['masks'].items()}
        return feats, raw, masks

    def test_shapes_dtype_and_normalisation(self):
        feats, raw, masks = self.features(dc.NumpyOps())
        b = len(self.cats)
        shapes = dict(mine=(b, 6, 4, 6, 44), theirs=(b, 6, 4, 6, 48), move_desc=(b, 12, 4, 7), pair=(b, 6, 6, 9),
                      mon=(b, 12, 17), field=(b, 7))
        for group, shape in shapes.items():
            self.assertEqual(feats[group].shape, shape, group)
            self.assertEqual(feats[group].dtype, np.float16, group)
        expected = reference_features(raw, masks)
        for group in shapes:
            self.assertTrue(np.array_equal(feats[group].view(np.uint16), expected[group].view(np.uint16)), group)
        self.assertEqual(len(v5.normalisation_sha256()), 64)

    def cross(self, ops):
        base, _, _ = self.features(dc.NumpyOps())
        feats, _, _ = self.features(ops)
        report = {}
        for group in v5.GROUPS:
            a, b = base[group].astype(np.float32), feats[group].astype(np.float32)
            differ = a != b
            ulp = np.abs(base[group].view(np.int16).astype(np.int32) - feats[group].view(np.int16).astype(np.int32))
            report[group] = (int(differ.sum()), int(a.size), int(ulp.max()))
            self.assertLessEqual(int(ulp.max()), 1, f'{ops.name} {group} differs by more than one float16 step')
        print(f'{ops.name} vs numpy canonical features (differing, total, max float16 steps): {report}')

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_canonical(self):
        self.cross(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_canonical(self):
        self.cross(dc.JaxOps())


@requires_showdown()
class SetupTableTests(unittest.TestCase):
    """The boosting-move table (kernel and reference copies) against the Showdown source the tests run on."""

    def test_boosts_match_source(self):
        import re
        root = showdown_root()
        base = (root / 'data' / 'moves.ts').read_text()
        gen4 = (root / 'data' / 'mods' / 'gen4' / 'moves.ts').read_text()

        def boosts(src, move):
            m = re.search(r'^\t' + move + r': \{\n(.*?)^\t\},', src, re.S | re.M)
            if m is None:
                return None
            b = re.search(r'^\t\tboosts: \{([^}]*)\}', m.group(1), re.M)
            return None if b is None else {k: int(v) for k, v in re.findall(r'(\w+): (-?\d+)', b.group(1))}

        for move in ('swordsdance', 'calmmind', 'bulkup', 'dragondance', 'tailglow', 'agility'):
            src = boosts(gen4, move) or boosts(base, move)
            kernel = {k.rstrip('_'): v for k, v in v5.SETUP_BOOSTS[move].items()}
            self.assertEqual(kernel, src, move)
            self.assertEqual(v5ref.SETUP_BOOSTS[move], src, move)
        self.assertIn('move.self = { boosts: { atk: 1, def: 1, spe: -1 } }', gen4)
        self.assertIn("this.boost({ atk: 12 }, target);", base)
        self.assertIn('target.hp <= target.maxhp / 2 || target.boosts.atk >= 6', base)
        for move in ('curse', 'bellydrum'):
            self.assertEqual({k.rstrip('_'): v for k, v in v5.SETUP_BOOSTS[move].items()}, v5ref.SETUP_BOOSTS[move])


if __name__ == '__main__':
    unittest.main()
