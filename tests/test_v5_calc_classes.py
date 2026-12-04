"""K1 class tables (pokezero.v5_calc_classes): the dense arrays against workstream P's payload, and the class weights
from posterior lanes against a loop over variants, in the numpy, Torch and JAX backends.

The payload is a subset of the frozen K1 tables (payload sha256 20cbe0f2..., T1 passed): Hariyama (6 defender classes),
Crawdaunt (6 attacker classes for Hidden Power), Latias (Soul Dew), trappers, Swift Swim / Chlorophyll holders, and
species with a single class.
"""
import json
from pathlib import Path
import unittest

import numpy as np

from pokezero import damage_calc as dc, v5_calc as v5, v5_calc_classes as cl
from _showdown_root import requires_showdown
from test_damage_calc import dex, synthetic, to_numpy

try:
    import torch
except ImportError:
    torch = None
try:
    import jax  # noqa: F401
except ImportError:
    jax = None

K1 = json.loads((Path(__file__).parent / 'fixtures' / 'k1_tables_subset.json').read_text())


@requires_showdown()
class ClassTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, tables, text = synthetic(1, 0)
        cls.text = text
        cls.ext = v5.extend_tables(tables, text, dex())
        cls.T = cl.build(K1, text, dex(), mv_key=cls.ext['mv_key'])

    def test_tables_match_the_payload(self):
        T, text = self.T, self.text
        rows = {t[len('species:'):]: r for r, t in enumerate(text) if t.startswith('species:')}
        order = sorted(K1['species'])
        checked = 0
        for s, name in enumerate(order, start=1):
            sp = K1['species'][name]
            if name in rows:
                self.assertEqual(T['cl_species'][rows[name]], s)
            n = len(sp['variant_ids'])
            self.assertEqual(T['n_variants'][s], n)
            self.assertFalse(T['var_exists'][s, n:].any())
            for v in range(n):
                self.assertEqual(T['var_def'][s, v], sp['var_def_class'][v])
                self.assertEqual(T['var_spe'][s, v], sp['var_spe_class'][v])
                self.assertEqual(list(T['var_has'][s, v, :len(sp['pool'])]), list(map(bool, sp['var_has_move'][v])))
                self.assertEqual(list(T['var_atk'][s, v, :len(sp['pool'])]), sp['var_atk_class'][v])
                self.assertEqual(bool(T['var_item_leftovers'][s, v]), sp['var_item'][v] == 'leftovers')
            for d, rec in enumerate(sp['def_class']):
                self.assertEqual((T['def_def'][s, d], T['def_spd'][s, d], T['def_max_hp'][s, d]),
                                 (rec['def'], rec['spd'], rec['max_hp']))
                self.assertEqual(bool(T['def_leftovers'][s, d]), rec['leftovers'])
            for p, classes in enumerate(sp['atk_class']):
                for a, rec in enumerate(classes):
                    if rec.get('status'):
                        continue
                    self.assertEqual(T['atk_stat'][s, p, a], rec['stat'])
                    self.assertEqual(bool(T['atk_choice_band'][s, p, a]), rec['choice_band'])
                    if rec.get('hidden_power'):
                        self.assertEqual(T['atk_hp_type'][s, p, a], dc.TY[dc.normalize_id(rec['hidden_power'][0])])
                    checked += 1
            for p, move in enumerate(sp['pool']):
                key = 'hiddenpower' if move.startswith('hiddenpower') else move
                if 'belief:possible_move:' + key in text or 'move:' + key in text:
                    self.assertGreater(T['pool_key'][s, p], 0, (name, move))
        self.assertGreater(checked, 50)
        # the Hariyama / Crawdaunt maxima reach the declared capacity
        h, c = order.index('hariyama') + 1, order.index('crawdaunt') + 1
        self.assertEqual(int(T['def_valid'][h].sum()), 6)
        self.assertEqual(int(T['atk_valid'][c].sum(-1).max()), 6)
        self.assertEqual(len(cl.tables_sha256(T)), 64)

    def weights_case(self, seed):
        """Random supports and weights per opponent slot over the payload's species."""
        rng = np.random.default_rng(seed)
        order = sorted(K1['species'])
        b = 8
        species = rng.integers(0, len(order) + 1, (b, 6)).astype(np.int32)      # 0 = no source species
        lanes = np.zeros((b, 6, 64), np.float32)
        for r in range(b):
            for j in range(6):
                s = species[r, j]
                if not s:
                    continue
                n = int(self.T['n_variants'][s])
                support = rng.random(n) < 0.6
                support[rng.integers(n)] = True
                w = rng.random(n) * support
                lanes[r, j, :n] = (w / w.sum()).astype(np.float32)
        return species, lanes

    def reference(self, species, lanes):
        order = sorted(K1['species'])
        b = species.shape[0]
        T = self.T
        Cd, Cs, P, Ca = T['def_valid'].shape[-1], T['spe_valid'].shape[-1], T['var_has'].shape[-1], T['atk_valid'].shape[-1]
        out = dict(p_def=np.zeros((b, 6, Cd)), p_spe=np.zeros((b, 6, Cs)), p_move=np.zeros((b, 6, P)),
                   p_atk=np.zeros((b, 6, P, Ca)), p_leftovers=np.zeros((b, 6)), p_choice_band=np.zeros((b, 6)))
        for r in range(b):
            for j in range(6):
                s = species[r, j]
                if not s:
                    continue
                sp = K1['species'][order[s - 1]]
                for v in range(len(sp['variant_ids'])):
                    w = float(lanes[r, j, v])
                    if not w:
                        continue
                    out['p_def'][r, j, sp['var_def_class'][v]] += w
                    out['p_spe'][r, j, sp['var_spe_class'][v]] += w
                    out['p_leftovers'][r, j] += w * (sp['var_item'][v] == 'leftovers')
                    out['p_choice_band'][r, j] += w * (sp['var_item'][v] == 'choiceband')
                    for p, has in enumerate(sp['var_has_move'][v]):
                        if has:
                            out['p_move'][r, j, p] += w
                            out['p_atk'][r, j, p, sp['var_atk_class'][v][p]] += w
                pm = out['p_move'][r, j][:, None]
                out['p_atk'][r, j] = np.where(pm > 0, out['p_atk'][r, j] / np.where(pm > 0, pm, 1), 0)
        return out

    def check(self, ops):
        species, lanes = self.weights_case(3)
        T = dc.device_tables(self.T, ops)
        got = {k: to_numpy(v) for k, v in cl.class_weights(ops, T, ops.asarray(species), ops.asarray(lanes)).items()}
        exp = self.reference(species, lanes)
        for key, value in exp.items():
            self.assertLess(float(np.abs(got[key] - value).max()), 2e-6, (ops.name, key))
        self.assertLess(float(np.abs(got['mass'] - (species > 0)).max()), 2e-6)

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())



def _assign(cats, nums, rows, b, j, name, rng, lanes=None):
    """Their slot j of row b as K1 species ``name`` with posterior lanes: a random support over its variants and random
    weights (some slots a single variant), or ``lanes`` ('uniform': every existing variant equally)."""
    L = dc.LAYOUT
    t = 7 + j
    cats[b, t, 0] = rows['species:' + name]
    types = [dc.normalize_id(x) for x in dex().species_info(name).types][:2]
    for k, col in enumerate(L['CAT_TYPE']):
        cats[b, t, col] = rows.get('type:' + types[k], 0) if k < len(types) else 0
    sp = K1['species'][name]
    n = len(sp['variant_ids'])
    exists = np.array(sp['var_exists'][:n], bool)
    if lanes == 'uniform':
        w = exists.astype(np.float64)
    else:
        support = exists & (rng.random(n) < (0.2 if rng.random() < 0.3 else 0.7))
        if not support.any():
            support[np.flatnonzero(exists)[rng.integers(exists.sum())]] = True
        w = rng.random(n) * support
    nums[b, 23 + j, :64] = 0
    nums[b, 23 + j, :n] = (w / w.sum()).astype(np.float32)


def with_posterior(cats, nums, text, seed):
    """Their revealed slots as K1 species (the subset's, with their types), each with posterior lanes: a random support
    over the species' variants and random weights (some slots a single variant)."""
    rng = np.random.default_rng(seed + 7)
    rows = {t: r for r, t in enumerate(text) if t}
    names = [n for n in sorted(K1['species']) if 'species:' + n in rows]
    cats, nums = cats.copy(), nums.copy()
    L = dc.LAYOUT
    for b in range(len(cats)):
        for j in range(6):
            if nums[b, 7 + j, L['PRESENT']] < 0.5:
                continue
            _assign(cats, nums, rows, b, j, names[rng.integers(len(names))], rng)
    return cats, nums


ITEM_REVEALS = ('leftovers', 'choiceband', 'whiteherb', 'lumberry', 'salacberry', 'souldew', 'silkscarf')
# workstream P's gate-P cases (species, held, revealed item): White Herb used (Deoxys: White Herb with Psycho Boost and
# Superpower), a berry consumed (Gyarados: Lum), Leftovers knocked off (Snorlax), a Trick swap (Blissey holding a
# Choice Band its sets never carry)
HELD_CASES = (('deoxys', 0.0, None), ('gyarados', 0.0, None), ('snorlax', 0.0, None), ('blissey', 1.0, 'choiceband'))


def with_items(cats, nums, text, seed, cases=HELD_CASES):
    """P's item-held bit in its real column (v5_calc.HELD_ITEM_COLUMN, the v4 column of showdown.NUMERIC_ITEM_HELD,
    tokens 7-12; the calculator reads it through ``held_column``) on present opponent slots: no longer held for about a
    third (Knock Off, consumed, a Trick that returned nothing), a revealed current item for about a quarter (a Trick swap:
    possibly an item no variant holds); 0 on absent tokens; the first present, alive slots carry ``cases`` with uniform
    lanes. Returns (cats, nums, column, {case species: (row, slot)})."""
    rng = np.random.default_rng(seed + 13)
    rows = {t: r for r, t in enumerate(text) if t}
    L = dc.LAYOUT
    cats = cats.copy()
    column = v5.HELD_ITEM_COLUMN
    wide = np.array(nums, np.float32, copy=True)
    wide[:, 7:13, column] = 0.0
    items = [rows['belief:possible_item:' + it] for it in ITEM_REVEALS if 'belief:possible_item:' + it in rows]
    reveal = lambda b, t, row: (cats.__setitem__((b, t, L['CAT_ITEM']), row),
                                cats.__setitem__((b, t, slice(L['CAT_ITEM'] + 1, L['CAT_ITEM'] + 6)), 0),
                                wide.__setitem__((b, t, L['REVEALED_ITEM']), 1.0))
    slots = [(b, j) for b in range(len(cats)) for j in range(6)
             if wide[b, 7 + j, L['PRESENT']] > 0.5 and wide[b, 7 + j, L['HP_FRACTION']] > 0]
    placed = {}
    for (b, j), (name, held, item) in zip(slots, [c for c in cases if 'species:' + c[0] in rows]):
        _assign(cats, wide, rows, b, j, name, rng, lanes='uniform')
        wide[b, 7 + j, column] = held
        cats[b, 7 + j, L['CAT_ITEM']:L['CAT_ITEM'] + 6] = 0
        wide[b, 7 + j, L['REVEALED_ITEM']] = 0.0
        if item is not None:
            reveal(b, 7 + j, rows['belief:possible_item:' + item])
        placed[name] = (b, j)
    for b in range(len(cats)):
        for j in range(6):
            t = 7 + j
            if wide[b, t, L['PRESENT']] < 0.5 or (b, j) in placed.values():
                continue
            wide[b, t, column] = 0.0 if rng.random() < 0.35 else 1.0
            if items and rng.random() < 0.25:
                reveal(b, t, items[int(rng.integers(len(items)))])
    return cats, wide, column, placed


def pool_boost(sp, lanes, them, offensive):
    """Their likeliest boosting move over the pool (highest p_move, ties table order) and its p_move, or (None, 0)."""
    from pokezero import v5_calc_reference as v5ref
    keys = ('atk', 'spa') if offensive else ('def', 'spd')
    ghost = 'ghost' in them['types']
    found = [(v5ref.pool_move_probability(sp, p, lanes), -p, m) for p, m in enumerate(sp['pool'])
             if any(v5ref.SETUP_BOOSTS.get(m, {}).get(k, 0) > 0 for k in keys) and not (m == 'curse' and ghost)]
    best = max(found) if found else None
    return (best[2], best[0]) if best and best[0] > 0 else (None, 0.0)


@requires_showdown()
class HeldItemCaseTests(unittest.TestCase):
    """Workstream P's item-held semantics on the forced gate-P slots (with_items: uniform lanes), each against the same
    slot held: Leftovers knocked off (no Leftovers in the residuals or the item scalars), White Herb used (Deoxys' Psycho
    Boost and Superpower drop at the second use: KO-in-2/3 never higher, somewhere lower), a berry consumed (Gyarados:
    no Lum), a Trick swap (Blissey holding a Choice Band: the swapped-away Leftovers no longer applies). The kernel
    against the scalar twin on these slots is the mixture tests' (they run on with_items too)."""

    def test_cases(self):
        import test_v5_calc as tv
        ops = dc.NumpyOps()
        seed = 91
        cats, nums, tables, text = tv.synthetic5(16, seed)
        nums = tv.with_field(cats, nums, seed)
        cats = tv.with_boosts(cats, nums, text, seed)
        cats, nums = tv.with_state(cats, nums, text, seed)
        ext = v5.extend_tables(tables, text, dex())
        CT = cl.build(K1, text, dex(), mv_key=ext['mv_key'])
        cats, nums = with_posterior(cats, nums, text, seed)
        cats, nums, col, placed = with_items(cats, nums, text, seed)
        self.assertEqual(set(placed), {'deoxys', 'gyarados', 'snorlax', 'blissey'})
        T, C = dc.device_tables(ext, ops), dc.device_tables(CT, ops)
        run = lambda c, x: v5.compute(c, x, T, ops, classes=C, held_column=col)
        out = run(cats, nums)
        held = nums.copy()
        for name in ('deoxys', 'gyarados', 'snorlax'):
            b, j = placed[name]
            held[b, 7 + j, col] = 1.0
        base = run(cats, held)
        untricked = cats.copy(), nums.copy()
        b, j = placed['blissey']
        untricked[1][b, 7 + j, dc.LAYOUT['REVEALED_ITEM']] = 0.0
        untricked[0][b, 7 + j, dc.LAYOUT['CAT_ITEM']] = 0
        own = run(*untricked)
        mon = lambda o, name, n: float(o['mon'][n][placed[name][0], 6 + placed[name][1]])
        # Leftovers knocked off
        self.assertEqual(mon(out, 'snorlax', 'p_leftovers'), 0.0)
        self.assertGreater(mon(base, 'snorlax', 'p_leftovers'), 0.0)
        self.assertLess(mon(out, 'snorlax', 'residual_frac_per_turn'), mon(base, 'snorlax', 'residual_frac_per_turn'))
        # White Herb used: candidates 0 (Psycho Boost) and 2 (Superpower) of Deoxys
        b, j = placed['deoxys']
        valid = out['valid_theirs'][b, j]
        for m in (0, 2):
            for key in ('ko2', 'ko3'):
                got, was = out['theirs'][key][b, j, m], base['theirs'][key][b, j, m]
                self.assertTrue(np.all(got[valid[m]] <= was[valid[m]] + 1e-7), (m, key))
        lower = [(m, key) for m in (0, 2) for key in ('ko2', 'ko3')
                 if np.any(out['theirs'][key][b, j, m] < base['theirs'][key][b, j, m] - 1e-7)]
        self.assertTrue(lower, 'a used White Herb must let the second use drop somewhere')
        # a berry consumed
        self.assertEqual(mon(out, 'gyarados', 'p_lum'), 0.0)
        self.assertGreater(mon(base, 'gyarados', 'p_lum'), 0.0)
        # a Trick swap: the revealed Choice Band with certainty, the swapped-away Leftovers gone
        self.assertEqual(mon(out, 'blissey', 'p_choice_band'), 1.0)
        self.assertEqual(mon(out, 'blissey', 'p_leftovers'), 0.0)
        self.assertEqual(mon(own, 'blissey', 'p_choice_band'), 0.0)
        self.assertEqual(mon(own, 'blissey', 'p_leftovers'), 1.0)
        self.assertLess(mon(out, 'blissey', 'residual_frac_per_turn'), mon(own, 'blissey', 'residual_frac_per_turn') + 1e-7)
        print('held-item cases:', {name: placed[name] for name in placed}, 'White Herb drops seen at', lower)

    def test_the_law_tables_carry_the_column(self):
        """features_of reads the held column only from tables carrying LAW_HELD_KEY (build adds it under a declared law
        once P names the column); without it every item counts as held, as before."""
        import test_v5_calc as tv
        from pokezero import v5_calc_model as cm
        from pokezero import showdown as s             # P's column (9a74e25a4): looked up, never hard-coded
        self.assertEqual(v5.HELD_ITEM_COLUMN, s.v4_numeric_index(s.NUMERIC_ITEM_HELD))
        ops = dc.NumpyOps()
        cats, nums, tables, text = tv.synthetic5(6, 17)
        ext = v5.extend_tables(tables, text, dex())
        CT = cl.build(K1, text, dex(), mv_key=ext['mv_key'])
        cats, nums = with_posterior(cats, nums, text, 17)
        cats, nums, col, _ = with_items(cats, nums, text, 17)
        merged = {cm.CALC_PREFIX + k: v for k, v in ext.items()}
        merged.update({cm.CLASS_PREFIX + k: v for k, v in CT.items()})
        merged.update({'rung.M': np.zeros(10, np.int32), 'rung.R': np.zeros(2, np.int32)})
        law = dict(merged, **{v5.LAW_HELD_KEY: np.zeros(col + 1, np.int32)})
        T, C = dc.device_tables(ext, ops), dc.device_tables(CT, ops)
        with_column = v5.features(v5.compute(cats, nums, T, ops, law_lanes=True, classes=C, held_column=col), ops)
        without = v5.features(v5.compute(cats, nums, T, ops, law_lanes=True, classes=C), ops)
        for group in ('mine', 'theirs', 'mon'):
            self.assertTrue(np.array_equal(cm.features_of(cats, nums, law, ops)[group].view(np.uint16),
                                           with_column[group].view(np.uint16)), group)
            self.assertTrue(np.array_equal(cm.features_of(cats, nums, merged, ops)[group].view(np.uint16),
                                           without[group].view(np.uint16)), group)
        self.assertFalse(np.array_equal(with_column['mon'], without['mon']))


@requires_showdown()
class MineMixtureTests(unittest.TestCase):
    """``mine`` cells as mixtures over their defender classes against the scalar twin: v5_calc_reference.defender_classes,
    after_entry, cell, setup_cells, status_cell, mix (every class evaluated)."""

    def check(self, ops, rows=24, seed=61, edit=None):
        """``edit(cats, nums, tables, text)`` -> the same, applied to the corpus before the run (focused cases)."""
        import test_v5_calc as tv
        from pokezero import damage_calc_reference as ref, v5_calc_reference as v5ref
        cats, nums, tables, text = tv.synthetic5(rows, seed)
        nums = tv.with_field(cats, nums, seed)
        cats = tv.with_boosts(cats, nums, text, seed)
        cats, nums = tv.with_state(cats, nums, text, seed)
        cats, nums = with_posterior(cats, nums, text, seed)
        cats, nums, held_col, _ = with_items(cats, nums, text, seed)
        if edit is not None:
            cats, nums, tables, text = edit(cats, nums, tables, text)
        ext = v5.extend_tables(tables, text, dex())
        CT = cl.build(K1, text, dex(), mv_key=ext['mv_key'])
        out = v5.compute(ops.asarray(cats), ops.asarray(nums), dc.device_tables(ext, ops), ops,
                         classes=dc.device_tables(CT, ops), held_column=held_col)
        mine = {k: to_numpy(v) for k, v in out['mine'].items()}
        valid, status = to_numpy(out['valid_mine']), to_numpy(out['masks']['status_mine'])
        F = v5.field_columns()
        ref._DEX[0] = dex()
        bad, checked, mixed, statuses, truncated = [], 0, 0, 0, 0
        for b in range(rows):
            row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
            remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
            permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
            own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
            opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
            blocked = bool(nums[b, 0, F['SLEEP_CLAUSE_BLOCKS_SELF']] > 0.5)
            own = [v5ref.after_entry(m, own_l) for m in row['own']]
            for j, them in enumerate(row['opp']):
                name = them['species']
                if not them['present'] or name not in K1['species']:
                    continue
                classes = [(d, w, v5ref.after_entry(view, opp_l)) for d, w, view in
                           v5ref.defender_classes(them, K1['species'][name], nums[b, 23 + j, :64],
                                                  held=bool(nums[b, 7 + j, held_col] > 0.5))]
                d_move, d_p = pool_boost(K1['species'][name], nums[b, 23 + j, :64], them, False)
                for i, att in enumerate(own):
                    for k, move_id in enumerate(att.get('moves', [])[:4]):
                        alive = [(w, d) for _, w, d in classes if att['ok'] and d['ok'] and att['hp'] > 0 and d['hp'] > 0]
                        if move_id in v5ref.STATUS_MOVES:
                            if not alive:
                                continue
                            parts = []
                            keep = v5ref.kept_classes([w for w, _ in alive], them['active'])
                            for w, d in [alive[q] for q in keep]:
                                can, _, acc = v5ref.status_cell(att, move_id, d, row['weather'], blocked)
                                can0, _, _ = v5ref.status_cell(att, move_id, dict(d, ability5=''), row['weather'], blocked)
                                parts.append((w, dict(can=can, block=float(can0 > can), acc=acc)))
                            total = sum(w for w, _ in parts)
                            exp = {n: sum(w / total * c[n] for w, c in parts) for n in ('can', 'block', 'acc')}
                            got = tuple(float(mine[n][b, i, k, j]) for n in ('status_can_land', 'status_block_prob',
                                                                              'hit_chance'))
                            if any(abs(g - e) > 2e-6 for g, e in zip(got, (exp['can'], exp['block'], exp['acc']))):
                                bad.append(('status', b, i, k, j, move_id, got, exp))
                            statuses += 1
                            continue
                        ok = bool(alive) and v5ref.computable(move_id, dex())
                        if bool(valid[b, i, k, j]) != ok:
                            bad.append(('validity', b, i, k, j, move_id))
                            continue
                        if not ok:
                            continue
                        cells, pmods = [], []
                        for w, d in alive:
                            c = v5ref.cell(att, move_id, d, row['weather'], remaining, permanent, dex())
                            c.update({k: v for k, v in v5ref.setup_cells(att, move_id, d, row['weather'], remaining,
                                                                           permanent, dex(), opponent_driven='def').items()
                                      if k.startswith('atk_boost_')})
                            c['def_boost_computed'] = float(d_move is not None)
                            for u in (1, 2):
                                vals = (v5ref.cell(att, move_id, v5ref.boosted(d, d_move, u, ('def', 'spd')),
                                                   row['weather'], remaining, permanent, dex()) if d_move
                                        else dict(expected_frac=0.0, ko1=0.0, ko2=0.0))
                                for n in ('expected_frac', 'ko1', 'ko2'):
                                    c[f'def_boost_{n}_{u}'] = vals[n]
                            c['def_boost_p_move'] = d_p
                            cells.append((w, c))
                            pmods.append(float(d['ability'] in dc.DEF_MOD_ABILITIES and not them['ab_known']))
                        exp = v5ref.mix_budget(cells, pmods, them['active'])
                        for n, value in exp.items():
                            got = float(mine[n][b, i, k, j])
                            if abs(got - value) > 4e-6 * max(1.0, abs(value)):
                                bad.append((b, i, k, j, move_id, n, got, value))
                        checked += 1
                        mixed += len(cells) > 1
                        truncated += exp['truncated_mass'] > 0
        self.assertEqual(bad[:5], [])
        self.assertGreater(checked, 200)
        self.assertGreater(mixed, 50)
        print(f'{ops.name} mine mixtures: {checked} damage cells ({mixed} over several classes, {truncated} truncated), '
              f'{statuses} status cells')
        return dict(cats=cats, nums=nums, text=text, mine=mine, valid_mine=valid)

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())



@requires_showdown()
class TheirsMixtureTests(unittest.TestCase):
    """``theirs`` cells over their candidate axis (top M - R pool moves, R reserved revealed slots), each a mixture
    over the move's attacker classes, against the scalar twin (their_candidates, attacker_classes, cell, status_cell,
    the setup rules, mix)."""
    M, R = 10, 2

    def check(self, ops, rows=6, seed=71, edit=None):
        """``edit(cats, nums, tables, text)`` -> the same, applied to the corpus before the run (focused cases)."""
        import test_v5_calc as tv
        from pokezero import damage_calc_reference as ref, v5_calc_reference as v5ref
        self.assertEqual(dc.move_record('hiddenpowerfire', dex())['bp'], 70)   # the K1 classes' Hidden Power power
        cats, nums, tables, text = tv.synthetic5(rows, seed)
        nums = tv.with_field(cats, nums, seed)
        cats = tv.with_boosts(cats, nums, text, seed)
        cats, nums = tv.with_state(cats, nums, text, seed)
        cats, nums = with_posterior(cats, nums, text, seed)
        cats, nums, held_col, _ = with_items(cats, nums, text, seed)
        if edit is not None:
            cats, nums, tables, text = edit(cats, nums, tables, text)
        ext = v5.extend_tables(tables, text, dex())
        CT = cl.build(K1, text, dex(), mv_key=ext['mv_key'])
        out = v5.compute(ops.asarray(cats), ops.asarray(nums), dc.device_tables(ext, ops), ops,
                         classes=dc.device_tables(CT, ops), M=self.M, R=self.R, held_column=held_col)
        theirs = {k: to_numpy(v) for k, v in out['theirs'].items()}
        valid, status = to_numpy(out['valid_theirs']), to_numpy(out['masks']['status_theirs'])
        self.assertEqual(theirs['ko1'].shape[1:], (6, self.M, 6))
        F = v5.field_columns()
        ref._DEX[0] = dex()
        bad, checked, mixed, statuses, reserved = [], 0, 0, 0, 0
        zero = lambda: dict(expected_frac=0.0, ko1=0.0, ko2=0.0)
        for b in range(rows):
            row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
            remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
            permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
            own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
            opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
            blocked = bool(nums[b, 0, F['SLEEP_CLAUSE_BLOCKS_OPP']] > 0.5)
            own = [v5ref.after_entry(m, own_l) for m in row['own']]
            for j, them in enumerate(row['opp']):
                name = them['species']
                if not them['present'] or name not in K1['species']:
                    continue
                sp, lanes = K1['species'][name], nums[b, 23 + j, :64]
                boost_move, boost_p = pool_boost(sp, lanes, them, True)
                for m, p, move, is_res, in_pool, bucket in v5ref.their_candidates(them, sp, self.M, self.R):
                    if not in_pool:
                        for i, me in enumerate(own):
                            ok = them['ok'] and me['ok'] and me['hp'] > 0
                            got = tuple(float(theirs[n][b, j, m, i]) for n in ('p_move', 'reserved', 'in_pool', 'computed'))
                            if got != ((1.0, 1.0, 0.0, 0.0) if ok else (0.0, 0.0, 0.0, 0.0)):
                                bad.append(('outside pool', b, j, m, i, move, got))
                        reserved += 1
                        continue
                    classes = [(a, w, v5ref.after_entry(view, opp_l))
                               for a, w, view in v5ref.attacker_classes(them, sp, p, lanes,
                                                                        held=bool(nums[b, 7 + j, held_col] > 0.5))]
                    p_move = v5ref.pool_move_probability(sp, p, lanes)
                    for i, me in enumerate(own):
                        alive = [(w, c) for _, w, c in classes if them['ok'] and c['hp'] > 0 and me['ok'] and me['hp'] > 0]
                        ids = [move if move != 'hiddenpower' else 'hiddenpower' + c['hidden_power'][0].lower()
                               for _, c in alive]
                        if move in v5ref.STATUS_MOVES:
                            if not alive:
                                continue
                            keep = v5ref.kept_classes([w for w, _ in alive], them['active'])
                            parts = [(w, v5ref.status_cell(c, move, me, row['weather'], blocked))
                                     for w, c in [alive[q] for q in keep]]
                            total = sum(w for w, _ in parts)
                            exp = tuple(sum(w / total * x[n] for w, x in parts) for n in range(3))
                            got = tuple(float(theirs[n][b, j, m, i]) for n in ('status_can_land', 'status_block_prob',
                                                                                'hit_chance'))
                            if any(abs(g - e) > 2e-6 for g, e in zip(got, exp)):
                                bad.append(('status', b, j, m, i, move, got, exp))
                            statuses += 1
                            continue
                        ok = bool(alive) and v5ref.computable(ids[0] if ids else move, dex())
                        if bool(valid[b, j, m, i]) != ok:
                            bad.append(('validity', b, j, m, i, move))
                            continue
                        if not ok:
                            continue
                        cells, pmods = [], []
                        for (w, c), move_id in zip(alive, ids):
                            cell = v5ref.cell(c, move_id, me, row['weather'], remaining, permanent, dex())
                            for prefix, boost, stats, mover in (('atk_boost_', boost_move, ('atk', 'spa'), 'att'),
                                                                ('def_boost_', v5ref.boost_choice(me, False), ('def', 'spd'), 'dfn')):
                                cell[prefix + 'computed'] = float(boost is not None)
                                for u in (1, 2):
                                    if boost is None:
                                        vals = zero()
                                    elif mover == 'att':
                                        vals = v5ref.cell(v5ref.boosted(c, boost, u, stats), move_id, me, row['weather'],
                                                          remaining, permanent, dex())
                                    else:
                                        vals = v5ref.cell(c, move_id, v5ref.boosted(me, boost, u, stats), row['weather'],
                                                          remaining, permanent, dex())
                                    for n in ('expected_frac', 'ko1', 'ko2'):
                                        cell[f'{prefix}{n}_{u}'] = vals[n]
                            cell['atk_boost_p_move'] = boost_p if boost_move else 0.0
                            cells.append((w, cell))
                            mtype = dc.normalize_id(dex().move_info(move_id).type)
                            item_mod = (c['item'] in ('choiceband', 'thickclub', 'lightball', 'souldew')
                                        or dc.TYPE_BOOST_ITEMS.get(c['item']) == mtype) and not them['rev_it']
                            ab_mod = c['ability'] in dc.OFF_MOD_ABILITIES and not them['ab_known']
                            pmods.append(float(item_mod or ab_mod))
                        exp = v5ref.mix_budget(cells, pmods, them['active'])
                        exp.update(p_move=p_move, reserved=float(is_res), in_pool=1.0)
                        for n, value in exp.items():
                            got = float(theirs[n][b, j, m, i])
                            if abs(got - value) > 4e-6 * max(1.0, abs(value)):
                                bad.append((b, j, m, i, move, n, got, value))
                        checked += 1
                        mixed += len(cells) > 1
        self.assertEqual(bad[:5], [])
        self.assertGreater(checked, 100)
        self.assertGreater(mixed, 10)
        print(f'{ops.name} theirs mixtures: {checked} damage cells ({mixed} over several classes), {statuses} status '
              f'cells, {reserved} reserved outside the pool')
        return dict(cats=cats, nums=nums, text=text, theirs=theirs, valid_theirs=valid)

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())



@requires_showdown()
class ScalarMixtureTests(unittest.TestCase):
    """pair and their mons' scalars over the posterior (speed classes, abilities, defender classes, items, entropies,
    the candidate tail) against the scalar twin."""
    M, R = 10, 2

    def check(self, ops, rows=8, seed=81):
        import math
        import test_v5_calc as tv
        from pokezero import damage_calc_reference as ref, v5_calc_reference as v5ref
        cats, nums, tables, text = tv.synthetic5(rows, seed)
        nums = tv.with_field(cats, nums, seed)
        cats = tv.with_boosts(cats, nums, text, seed)
        cats, nums = tv.with_state(cats, nums, text, seed)
        ext = v5.extend_tables(tables, text, dex())
        CT = cl.build(K1, text, dex(), mv_key=ext['mv_key'])
        cats, nums = with_posterior(cats, nums, text, seed)
        cats, nums, held_col, _ = with_items(cats, nums, text, seed)
        out = v5.compute(ops.asarray(cats), ops.asarray(nums), dc.device_tables(ext, ops), ops,
                         classes=dc.device_tables(CT, ops), M=self.M, R=self.R, held_column=held_col)
        pair = {k: to_numpy(v) for k, v in out['pair'].items()}
        mon = {k: to_numpy(v) for k, v in out['mon'].items()}
        theirs = {k: to_numpy(v) for k, v in out['theirs'].items()}
        valid_t = to_numpy(out['valid_theirs'])
        F = v5.field_columns()
        ref._DEX[0] = dex()
        bad, pairs, mons = [], 0, 0
        close = lambda g, e: abs(g - e) <= 4e-6 * max(1.0, abs(e))
        for b in range(rows):
            row = v5ref.decode_row(cats[b], nums[b], text, dex(), F)
            remaining = int(np.floor(nums[b, 0, F['WEATHER_TURNS']] * 5 + 0.5))
            permanent = bool(nums[b, 0, F['WEATHER_PERMANENT']] > 0.5)
            own_l = int(np.floor(nums[b, 0, F['SELF_HAZARDS']] * 3 + 0.5))
            opp_l = int(np.floor(nums[b, 0, F['OPP_HAZARDS']] * 3 + 0.5))
            pending = bool(nums[b, 0, F['OPP_WISH_PENDING']] > 0.5)
            own = [v5ref.after_entry(m, own_l) for m in row['own']]
            for j, raw in enumerate(row['opp']):
                name = raw['species']
                if not raw['present'] or name not in K1['species']:
                    continue
                sp, lanes = K1['species'][name], nums[b, 23 + j, :64]
                them = v5ref.after_entry(raw, opp_l)
                ex = [v for v, e in enumerate(sp['var_exists']) if e]
                lane = lambda v: float(lanes[v])
                pab = lambda a: sum(lane(v) for v in ex if sp['var_ability'][v] == a)
                # speed classes
                spe_w, spe_rep = {}, {}
                for v in ex:
                    c = sp['var_spe_class'][v]
                    spe_rep.setdefault(c, v)
                    spe_w[c] = spe_w.get(c, 0.0) + lane(v)
                classes = []
                for c in sorted(spe_w):
                    if spe_w[c] > 0:
                        ab = sp['var_ability'][spe_rep[c]]
                        view = dict(them, stats=dict(them['stats'], spe=sp['spe_class'][c]['spe']),
                                    ability=ab if ab in dc.AB else '')
                        classes.append((spe_w[c], view))
                spe_moves = [(v5ref.pool_move_probability(sp, p, lanes), -p, v5ref.SETUP_BOOSTS[m]['spe'])
                             for p, m in enumerate(sp['pool']) if v5ref.SETUP_BOOSTS.get(m, {}).get('spe', 0) > 0]
                best = max(spe_moves) if spe_moves else None
                their_add = best[2] if best and best[0] > 0 else 0
                for i, me in enumerate(own):
                    ok = me['ok'] and me['hp'] > 0 and them['ok'] and them['hp'] > 0
                    if not ok:
                        continue
                    first = lambda a, c: 1.0 if a > c else 0.5 if a == c else 0.0
                    parts = []
                    for w, tc in classes:
                        sup = me['ability'] in ref._SUPPRESS or tc['ability'] in ref._SUPPRESS
                        s_i, s_j = v5ref.speed_of(me, row['weather'], sup), v5ref.speed_of(tc, row['weather'], sup)
                        dbl = not sup and ((tc['ability'] == 'swiftswim' and row['weather'] == 'raindance')
                                           or (tc['ability'] == 'chlorophyll' and row['weather'] == 'sunnyday'))
                        parts.append((w, dict(
                            p_first=first(s_i, s_j), tie=float(s_i == s_j), speed_ability_possible=float(dbl),
                            speed_log_ratio=float(np.log(np.float32(max(s_i, 1)) / np.float32(max(s_j, 1)))),
                            first_after_my_boost=first(v5ref.speed_of(me, row['weather'], sup, v5ref._speed_boost(me)), s_j),
                            first_after_their_boost=first(s_i, v5ref.speed_of(tc, row['weather'], sup, their_add)),
                            first_if_they_paralysed=first(s_i, v5ref.speed_of(tc, row['weather'], sup, paralysed=True)))))
                    total = sum(w for w, _ in parts)
                    q = [w / total for w, _ in parts]
                    top = max(range(len(parts)), key=lambda k: (q[k], -k))
                    exp = {n: (parts[top][1][n] if n == 'speed_log_ratio' else sum(qk * p[n] for qk, (_, p) in zip(q, parts)))
                           for n in parts[0][1]}
                    flying = 'flying' in them['types']
                    my_ab = me.get('ability5', '')
                    exp['i_trap_them'] = (1.0 if my_ab == 'shadowtag' else (0.0 if flying else 1.0 - pab('levitate'))
                                          if my_ab == 'arenatrap' else float(my_ab == 'magnetpull' and 'steel' in them['types']))
                    grounded = 'flying' not in me['types'] and me['ability'] != 'levitate'
                    exp['they_trap_me'] = (pab('shadowtag') + pab('arenatrap') * grounded
                                           + pab('magnetpull') * ('steel' in me['types']))
                    for n, e in exp.items():
                        if not close(float(pair[n][b, i, j]), e):
                            bad.append(('pair', b, i, j, n, float(pair[n][b, i, j]), e))
                    pairs += 1
                # their mon's scalars over its defender classes
                if not (raw['present'] and raw['hp'] > 0 and raw['sp_ok']):
                    continue
                ko = [0.0, 0.0]
                for i in range(6):
                    for n, key in enumerate(('ko1', 'ko2')):
                        ko[n] += float(np.max(np.where(valid_t[b, j, :, i], theirs[key][b, j, :, i], 0.0)))
                parts = []
                held = bool(nums[b, 7 + j, held_col] > 0.5)
                for d, w, view in v5ref.defender_classes(raw, sp, lanes, held=held):
                    parts.append((w, v5ref.mon_scalars(v5ref.after_entry(view, opp_l), raw, own, row['weather'],
                                                       remaining, permanent, pending, ko)))
                total = sum(w for w, _ in parts)
                q = [w / total for w, _ in parts]
                top = max(range(len(parts)), key=lambda k: (q[k], -k))
                exp = {n: (parts[top][1][n] if n == 'residual_faint_turns' else sum(qk * p[n] for qk, (_, p) in zip(q, parts)))
                       for n in parts[0][1]}
                cb, lf, lm = v5ref.item_probabilities(raw, sp, lanes, held)
                exp.update(p_choice_band=cb, p_leftovers=lf, p_lum=lm)
                pd = [w for _, w, _ in v5ref.defender_classes(raw, sp, lanes, held=held)]
                exp['def_class_entropy'] = -sum(x * math.log(x) for x in pd if x > 0)
                num = den = 0.0
                pmove = []
                for p, m in enumerate(sp['pool']):
                    pm_ = v5ref.pool_move_probability(sp, p, lanes)
                    pmove.append(pm_)
                    if dex().move_info('hiddenpower' if m.startswith('hiddenpower') else m).gen3_category == 'Status':
                        continue
                    weights = [w for _, w, _ in v5ref.attacker_classes(raw, sp, p, lanes, held=held)] if pm_ > 0 else []
                    num += pm_ * -sum(x * math.log(x) for x in weights if x > 0)
                    den += pm_
                exp['atk_class_entropy'] = num / den if den > 0 else 0.0
                covered = sum(pmove[p] for _, p, _, _, in_pool, _ in v5ref.their_candidates(raw, sp, self.M, self.R)
                              if in_pool and p is not None)
                exp['tail_move_mass'] = max(sum(pmove) - covered, 0.0) / 4.0
                for n, e in exp.items():
                    if not close(float(mon[n][b, 6 + j]), e):
                        bad.append(('mon', b, j, n, float(mon[n][b, 6 + j]), e))
                mons += 1
        self.assertEqual(bad[:5], [])
        self.assertGreater(pairs, 20)
        self.assertGreater(mons, 8)
        print(f'{ops.name} scalar mixtures: {pairs} pairs, {mons} of their mons')

    def test_numpy_backend(self):
        self.check(dc.NumpyOps())

    @unittest.skipIf(torch is None, 'requires torch')
    def test_torch_backend(self):
        self.check(dc.TorchOps('cpu'))

    @unittest.skipIf(jax is None, 'requires jax')
    def test_jax_backend(self):
        self.check(dc.JaxOps())


if __name__ == '__main__':
    unittest.main()
