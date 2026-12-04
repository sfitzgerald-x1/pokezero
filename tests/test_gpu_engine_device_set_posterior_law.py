"""The shared set-posterior law's device strike kernels (workstream P, P3) against set_posterior's damage core.

- D8 (gpu_engine/device_set_posterior_out.strike_out): our hit on their active from a shown 100%, per defender variant,
  roll for roll against tier2._strike_damage with our exact mon as the attacker, and the public-percent fit against
  set_posterior._public_hp_bounds.
- D7 law ports (device_set_posterior.strike's optional inputs): a Sleep Talk callee outside a variant's set fits 0 and is
  not a core refusal; a hit on our fresh, unbroken Substitute fits 0 < roll < its HP.
Authored tables and dex as tests/test_gpu_engine_device_set_posterior.py; the production parity on r5a is a separate script.
"""
import random
import unittest
from types import SimpleNamespace

import numpy as np

import test_gpu_engine_device_set_posterior as base
from test_gpu_engine_device_set_posterior import A, HAS_JAX, I, M, SPECIES, STATUS, T, TYPES, WEATHERS

NAMES = ('hp', 'atk', 'def', 'spa', 'spd', 'spe')
BOOSTS = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')


def out_case(**over):
    c = dict(atk_species='alpha', atk_types=('normal',), level=80, stats=[250, 200, 150, 180, 160, 170], hp=250,
             ability='_none', item='_none', moves=['tackle', 'flamethrower', 'hiddenpowerfire', 'earthquake'],
             move=M['tackle'], observed_move='tackle', crit=False, weather=0, pursuit=False, attacker_status=0,
             attacker_boosts=[0] * 7, flash_fire=False, def_species='latias', def_types=('grass',), def_level=80,
             def_stats=[300, 180, 170, 160, 150, 140], def_ability='_none', def_item='_none', defender_boosts=[0] * 7,
             defender_status=0, after_percent=80, effectiveness=0)
    c.update(over)
    if c['def_species'] == c['atk_species']:
        c['def_types'] = c['atk_types']
    return c


def out_tables(cases):
    rows = [dict(species=c['def_species'], species_types=c['def_types'], level=c['def_level'], stats=c['def_stats'],
                 ability=c['def_ability'], item=c['def_item'], moves=['tackle']) for c in cases]
    from gpu_engine import device_set_posterior as dsp
    return dsp.assemble(base.variant_arrays(rows), base.metadata(), flail=SimpleNamespace(id='flail', base_power=0),
                        source_hash='authored')


def out_inputs(cases):
    import jax.numpy as j
    from gpu_engine import device_set_posterior_out as dso
    col = lambda values, dtype=np.int32:j.asarray(np.asarray(values, dtype))
    hp_type = [next((T[x[len('hiddenpower'):]] for x in c['moves'] if x.startswith('hiddenpower') and len(x) > 11), 0)
               for c in cases]
    return dso.StrikeOutInputs(species=j.arange(1, len(cases) + 1, dtype=j.int32), move=col([c['move'] for c in cases]),
        crit=col([c['crit'] for c in cases], bool), weather=col([c['weather'] for c in cases]),
        pursuit=col([c['pursuit'] for c in cases], bool), attacker_level=col([c['level'] for c in cases]),
        attacker_stats=col([c['stats'] for c in cases]), attacker_hp=col([c['hp'] for c in cases]),
        attacker_boosts=col([c['attacker_boosts'] for c in cases]), attacker_ability=col([A[c['ability']] for c in cases]),
        attacker_item=col([I[c['item']] for c in cases]), attacker_species=col([SPECIES.index(c['atk_species']) for c in cases]),
        attacker_types=col([[T[t] for t in c['atk_types']] + [0] * (2 - len(c['atk_types'])) for c in cases]),
        attacker_status=col([c['attacker_status'] for c in cases]), attacker_flash_fire=col([c['flash_fire'] for c in cases], bool),
        attacker_hp_type=col(hp_type), attacker_hp_power=col([70 if t else 0 for t in hp_type]),
        defender_boosts=col([c['defender_boosts'] for c in cases]), defender_status=col([c['defender_status'] for c in cases]),
        after_percent=col([c['after_percent'] for c in cases]), effectiveness=col([c['effectiveness'] for c in cases]),
        precondition=col([0] * len(cases)))


def host_out(c):
    """tier2._strike_damage with our exact mon as the attacker, and set_posterior's public-hp fit: (rolls, ambiguous,
    fit) or None when the core gives no rolls."""
    from pokezero import set_posterior as SP, tier2
    dex = base.FakeDex({c['atk_species']: c['atk_types'], c['def_species']: c['def_types']})
    attacker = tier2.StrikeParticipant(species_key=c['atk_species'], level=c['level'], stats=dict(zip(NAMES, c['stats'])),
        ability='' if c['ability'] == '_none' else c['ability'], item='' if c['item'] == '_none' else c['item'],
        moves=tuple(c['moves']))
    defender = tier2.StrikeParticipant(species_key=c['def_species'], level=c['def_level'], stats=dict(zip(NAMES, c['def_stats'])),
        ability='' if c['def_ability'] == '_none' else c['def_ability'], item='' if c['def_item'] == '_none' else c['def_item'])
    context = tier2.StrikeContext(attacker_species=c['atk_species'], defender_species=c['def_species'],
        attacker_status=STATUS[c['attacker_status']] or None, defender_status=STATUS[c['defender_status']] or None,
        attacker_boosts=dict(zip(BOOSTS, c['attacker_boosts'])), defender_boosts=dict(zip(BOOSTS, c['defender_boosts'])),
        attacker_hp_fraction=max(0.0, min(1.0, float(c['hp']) / float(c['stats'][0]))), attacker_flash_fire=c['flash_fire'])
    token = SimpleNamespace(crit=c['crit'], weather=WEATHERS[c['weather']], pursuit_intercept=c['pursuit'])
    result = tier2._strike_damage(attacker=attacker, defender=defender, defender_types=tuple(t.title() for t in c['def_types']),
        observed_move=c['observed_move'], token=token, context=context, dex=dex, require_move_in_set=True,
        pinch_ambiguity_band=tier2.Tier2Config().pinch_ambiguity_band, split_choice_band_baseline=False)
    if result is None or len(result.rolls) != 16:
        return None
    top = c['def_stats'][0]
    lo, hi = SP._public_hp_bounds(c['after_percent'], top)
    return list(result.rolls), result.ambiguous, sum(lo <= max(0, top - r) <= hi for r in result.rolls)


def random_out_cases(n, seed):
    rng = random.Random(seed)
    moves = [('tackle', 'tackle'), ('earthquake', 'earthquake'), ('flamethrower', 'flamethrower'), ('surf', 'surf'),
             ('icebeam', 'icebeam'), ('hiddenpowerfire', 'hiddenpower'), ('hiddenpowerice', 'hiddenpower'),
             ('hiddenpowerground', 'hiddenpower'), ('flail', 'flail'), ('solarbeam', 'solarbeam'), ('facade', 'facade'),
             ('explosion', 'explosion'), ('pursuit', 'pursuit'), ('return', 'return'), ('megahorn', 'megahorn'),
             ('thunderbolt', 'thunderbolt'), ('bodyslam', 'bodyslam')]
    cases = []
    for _ in range(n):
        held, observed = rng.choice(moves)
        ability = rng.choice(['_none', 'guts', 'hugepower', 'hustle', 'blaze', 'swarm', 'overgrow', 'torrent', 'cloudnine',
                              'plus', 'minus', 'static'])
        status = rng.choice([0, 0, 1, 2, 3, 5])
        special = observed == 'hiddenpower' or held in ('flamethrower', 'surf', 'icebeam', 'solarbeam', 'pursuit', 'thunderbolt')
        if ability == 'guts' and status and special:
            status = 0   # tier2 also multiplies SpA for Guts (Showdown: Atk only): the counted departure
        top = rng.randint(150, 400)
        stats = [top] + [rng.randint(40, 450) for _ in range(5)]
        cases.append(out_case(atk_species=rng.choice(['alpha', 'marowak', 'pikachu']),
            atk_types=rng.choice([('normal',), ('fire',), ('water', 'ground'), ('grass',), ('bug', 'fighting'), ('dark',)]),
            level=rng.randint(50, 100), stats=stats, hp=rng.choice([top, rng.randint(1, top), top // 3, top // 3 + 1]),
            ability=ability, item=rng.choice(['_none', 'leftovers', 'choiceband', 'silkscarf', 'thickclub', 'lightball', 'charcoal']),
            moves=[held, 'tackle', 'toxic', 'surf'], move=M[observed], observed_move=observed, crit=rng.random() < .2,
            weather=rng.choice([0, 0, 1, 2, 3]), pursuit=observed == 'pursuit' and rng.random() < .5, attacker_status=status,
            attacker_boosts=[rng.randint(-6, 6) for _ in range(7)], flash_fire=rng.random() < .2,
            def_species=rng.choice(['latias', 'alpha']), def_types=rng.choice([('grass',), ('fire',), ('water', 'ground'),
                ('normal',), ('flying', 'water'), ('rock', 'bug'), ('fire', 'grass')]), def_level=rng.randint(50, 100),
            def_stats=[rng.randint(150, 500)] + [rng.randint(40, 450) for _ in range(5)],
            def_ability=rng.choice(['_none', 'thickfat', 'marvelscale', 'minus', 'plus', 'cloudnine', 'static']),
            def_item=rng.choice(['_none', 'leftovers', 'souldew']), defender_boosts=[rng.randint(-6, 6) for _ in range(7)],
            defender_status=rng.choice([0, 0, 1, 2]), after_percent=rng.choice([0, 1, 50, 98, 99, rng.randint(0, 99)])))
    return cases


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OutgoingTests(unittest.TestCase):
    def run_out(self, cases):
        import jax
        from gpu_engine import device_set_posterior_out as dso
        tables = out_tables(cases)
        out = dso.compile_out_tables(base.FakeDex({}), 512)
        return jax.device_get(jax.jit(lambda t, o, y: dso.strike_out(t, o, y))(tables, out, out_inputs(cases)))

    def check(self, cases, result, minimum):
        compared = 0
        for n, c in enumerate(cases):
            want = host_out(c)
            if want is None:
                self.assertTrue(bool(result.immune[n, 0]) or bool(result.unsupported[n, 0]), (n, c))
                self.assertEqual(int(result.counts[n, 0]), 0)
                continue
            self.assertFalse(bool(result.unsupported[n, 0]), (n, c))
            self.assertEqual(np.asarray(result.rolls)[n, 0].tolist(), want[0], (n, c))
            self.assertEqual(bool(result.ambiguous[n, 0]), want[1], (n, c))
            self.assertEqual(int(result.counts[n, 0]), want[2], (n, c))
            compared += 1
        self.assertGreaterEqual(compared, minimum)

    def test_random_outgoing_strikes_match_tier2_roll_for_roll(self):
        cases = random_out_cases(600, 20261203)
        self.check(cases, self.run_out(cases), 400)

    def test_named_outgoing_modifiers(self):
        cases = [out_case(item='choiceband'), out_case(def_ability='thickfat', move=M['flamethrower'], observed_move='flamethrower'),
                 out_case(def_ability='marvelscale', defender_status=1), out_case(def_item='souldew', move=M['flamethrower'],
                     observed_move='flamethrower'),
                 out_case(ability='blaze', hp=83, move=M['flamethrower'], observed_move='flamethrower'),        # 83/250 = 0.332: band
                 out_case(ability='blaze', hp=70, move=M['flamethrower'], observed_move='flamethrower'),
                 out_case(ability='plus', def_ability='minus', move=M['flamethrower'], observed_move='flamethrower'),
                 out_case(weather=2, def_ability='cloudnine', move=M['flamethrower'], observed_move='flamethrower'),
                 out_case(moves=['flail'], move=M['flail'], observed_move='flail', hp=10),
                 out_case(moves=['flail'], move=M['flail'], observed_move='flail', hp=83),                     # 83/250 near 16/48
                 out_case(after_percent=0, def_stats=[60, 50, 50, 50, 50, 50]),                                  # a KO fits r >= max
                 out_case(after_percent=99, def_stats=[400, 300, 300, 300, 300, 300]),                           # below full: 99
                 out_case(move=M['hiddenpower'], observed_move='hiddenpower', moves=['hiddenpowerground'], def_types=('flying',))]
        result = self.run_out(cases)
        self.check(cases, result, len(cases) - 1)
        self.assertTrue(bool(result.immune[-1, 0]));self.assertEqual(int(result.counts[-1, 0]), 0)
        self.assertTrue(bool(result.ambiguous[4, 0]))
        self.assertGreater(int(result.counts[10, 0]), 0)

    def test_public_fit_is_the_host_bounds(self):
        import jax.numpy as j
        from pokezero import set_posterior as SP
        from gpu_engine import device_set_posterior_out as dso
        tops = list(range(1, 260))
        for shown in (0, 1, 2, 33, 50, 98, 99, 100):
            rolls = j.asarray(np.tile(np.arange(0, 300, 19, dtype=np.int32)[:16], (len(tops), 1)))
            got = np.asarray(dso.public_hp_fit(rolls, j.asarray(tops, j.int32), j.full(len(tops), shown, j.int32)))
            for i, top in enumerate(tops):
                lo, hi = SP._public_hp_bounds(shown, top)
                want = [lo <= max(0, top - int(r)) <= hi for r in np.asarray(rolls)[i]]
                self.assertEqual(got[i].tolist(), want, (shown, top))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IncomingLawPortTests(unittest.TestCase):
    def strike(self, cases, **law):
        import jax
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        x = base.inputs_for(cases)._replace(**{k: j.asarray(np.asarray(v)) for k, v in law.items()})
        return jax.device_get(jax.jit(dsp.strike)(base.tables_for(cases), x))

    def test_sleep_talk_callee_outside_the_set_fits_zero_without_refusal(self):
        inside = base.base_case(moves=['tackle', 'surf'], move=M['tackle'], observed_move='tackle', observed=20)
        outside = base.base_case(moves=['surf', 'flamethrower'], move=M['tackle'], observed_move='tackle', observed=20)
        plain = self.strike([inside, outside])
        self.assertTrue(bool(plain.unsupported[1, 0]))            # today: core-unsupported
        talk = self.strike([inside, outside], sleep_talk=[True, True], sub_hp=[0, 0])
        self.assertFalse(bool(talk.unsupported[1, 0]));self.assertEqual(int(talk.counts[1, 0]), 0)
        self.assertFalse(bool(talk.ambiguous[1, 0]));self.assertFalse(bool(talk.effdis[1, 0]))
        np.testing.assert_array_equal(talk.rolls[0], plain.rolls[0]);self.assertEqual(int(talk.counts[0, 0]), int(plain.counts[0, 0]))

    def test_fresh_substitute_fits_below_its_hp(self):
        cases = [base.base_case(observed=-1, ko=False), base.base_case(observed=-1, ko=True, hp_before=5)]
        want = base.tier2_rolls(cases[0])[0]
        result = self.strike(cases, sleep_talk=[False, False], sub_hp=[60, 60])
        self.assertEqual(int(result.counts[0, 0]), sum(0 < r < 60 for r in want))
        self.assertEqual(int(result.counts[1, 0]), sum(0 < r < 60 for r in base.tier2_rolls(cases[1])[0]))   # sub precedes KO
        off = self.strike(cases, sleep_talk=[False, False], sub_hp=[0, 0])
        plain = self.strike(cases)
        np.testing.assert_array_equal(off.counts, plain.counts)

    def test_law_inputs_at_their_off_values_equal_today_kernel(self):
        cases = base.random_cases(200, 7)
        plain = self.strike(cases)
        off = self.strike(cases, sleep_talk=[False] * len(cases), sub_hp=[0] * len(cases))
        for name in ('rolls', 'counts', 'unsupported', 'ambiguous', 'immune', 'effdis', 'typeboost', 'move_bits'):
            np.testing.assert_array_equal(getattr(off, name), getattr(plain, name), name)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LawVerdictTests(unittest.TestCase):
    def verdict(self, counts, support, *, unsupported=(), ambiguous=(), effdis=(), precondition=0, normal=True, move_bits=0):
        import jax.numpy as j
        from gpu_engine import device_set_posterior as dsp
        lanes = lambda idx:j.asarray(np.isin(np.arange(64), list(idx))[None])
        c = np.zeros((1, 64), np.int32); c[0, :len(counts)] = counts
        result = dsp.StrikeResult(j.zeros((1, 64, 16), j.int32), j.asarray(c), lanes(unsupported), lanes(ambiguous),
            lanes(()), lanes(effdis), lanes(()), j.asarray([move_bits], j.int32))
        words = np.zeros((1, 2), np.uint32)
        for v in support:words[0, v // 32] |= np.uint32(1 << (v % 32))
        out = dsp.law_reduce(result, j.asarray(words), j.asarray([precondition], j.int32), normal=j.asarray([normal]))
        return dsp.REASONS[int(out.reason[0])], np.asarray(out.counts)[0, :len(counts)].tolist(), bool(out.admitted[0]), bool(out.conflict[0])

    def test_reference_order(self):
        from gpu_engine import device_set_posterior as dsp
        self.assertEqual(self.verdict([3, 0, 5], (0, 1, 2)), ('', [3, 0, 5], True, False))
        self.assertEqual(self.verdict([3, 0, 5], (1,)), ('single-variant', [0, 0, 0], False, True))       # S1 fits 0
        self.assertEqual(self.verdict([3, 0, 5], (0,)), ('single-variant', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([0, 0, 5], (0,), unsupported=(0,)), ('single-variant', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([0, 0, 0], (0, 1)), ('', [0, 0, 0], False, True))                    # off-model
        self.assertEqual(self.verdict([3, 0, 5], (0, 2), ambiguous=(2,), unsupported=(1,)), ('ambiguous-band', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([3, 0, 5], (0, 2), effdis=(0,), unsupported=(2,)), ('effectiveness-disagreement', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([3, 0, 5], (0, 2), normal=False), ('no-support', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([3, 0, 5], ()), ('no-support', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([3, 0, 5], (0, 2), precondition=dsp.bit('hit-substitute')), ('hit-substitute', [0, 0, 0], False, False))
        self.assertEqual(self.verdict([3, 0, 5], (1,), move_bits=1 << dsp.CODE['multi-hit']), ('multi-hit', [0, 0, 0], False, False))

if __name__ == '__main__':
    unittest.main()
