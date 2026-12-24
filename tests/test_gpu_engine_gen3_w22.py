"""Gen 3 batch W22 (I6): Metal Powder, on the device helper, the ordinary step, the confusion self-hit and Pursuit.

Binding text: docs/gen3/WIRE-RULINGS.md "W22: I6 (Metal Powder)". The rule at the pinned simulator (data/items.ts:3996-4012,
no Gen 3-8 override changes the handler): onModifyDefPriority 2, onModifyDef returns chainModify(2) when
`pokemon.species.name === 'Ditto' && !pokemon.transformed`. Defense only (never Special Defense, so never a Gen 3 Special
hit, never Beat Up), the holder's CURRENT item (X18), applied after the crit drops positive Defense stages
(sim/battle-actions.ts:1744-1769), and composed with the holder's ability in one ModifyDef chain (Q12).

gpu_engine.items.defense_modifier takes a REQUIRED keyword `transformed` (no default), threaded at every caller.

Wave-9 integration (on a base with W05 and W18): W05's per-hit damage path and W18's crit function are now exercised against
a Metal Powder Ditto (IntegratedPredecessorTests). The delayed-launch and kick-crash paths are still not wired into the step
and stay PENDING-REFIT (UnwiredDefenseReaderTests fails when a later batch wires either).
"""
import importlib.util
import inspect
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))

TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying', 'psychic',
         'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, ELECTRIC, FIGHTING, PSYCHIC = 1, 4, 7, 11
MOVES = ['_none', 'struggle', 'splash', 'tackle', 'trick', 'explosion', 'thunderbolt', 'armthrust', 'slash']
STRUGGLE, SPLASH, TACKLE, TRICK, EXPLOSION, THUNDERBOLT, ARMTHRUST, SLASH = range(1, 9)
ABILITIES = ['_none', 'limber', 'marvelscale']
LIMBER, MARVELSCALE = 1, 2
ITEMS = ['_none', 'metalpowder', 'leftovers', 'souldew', 'deepseascale']
POWDER, LEFTOVERS, SOULDEW, SCALE = range(1, 5)
# Slot k of every side defaults to species k+1, so slot 0 is Mew unless a lane names Ditto.
SPECIES = ['_none', 'mew', 'snorlax', 'latias', 'clamperl', 'smeargle', 'ditto']
MEW, SNORLAX, LATIAS, CLAMPERL, SMEARGLE, DITTO = range(1, 7)
PAR = 1
FOCUS_ENERGY = 1 << 9   # state.FOCUS_ENERGY (Gen 3 batch W18)


def metadata():
    def row(name, power, typ, category, accuracy=100, flags=None, priority=0):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=10,
                    accuracy=accuracy, priority=priority, flags={'protect': 1} if flags is None else flags)
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, {'contact': 1, 'protect': 1}),
            row('trick', 0, PSYCHIC, 'Status', 100, {'protect': 1, 'mirror': 1}),
            row('explosion', 250, NORMAL, 'Physical', 100, {'protect': 1}),
            row('thunderbolt', 95, ELECTRIC, 'Special', 100, {'protect': 1}),
            row('armthrust', 15, FIGHTING, 'Physical', 100, {'contact': 1, 'protect': 1}),
            row('slash', 70, NORMAL, 'Physical', 100, {'contact': 1, 'protect': 1})]
    chart = np.ones((17, 17))   # every matchup neutral: the lanes isolate the Defense factor
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS, species=SPECIES, types=TYPES),
            'moves': rows, 'type_chart': chart.tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import combat, items
        cls.j, cls.items, cls.combat = j, items, combat
        cls.t = items.from_metadata(metadata())

    def pair(self, item, species, physical, transformed):
        j = self.j
        num, den = self.items.defense_modifier(self.t, j.asarray(item), j.asarray(species), physical, transformed=transformed)
        return int(num), int(den)

    def test_two_columns_are_appended_and_hold_only_their_rows(self):
        self.assertEqual(self.items.ItemTable._fields[-8:-6], ('metal_powder', 'ditto_species'))
        self.assertEqual(np.flatnonzero(np.asarray(self.t.metal_powder)).tolist(), [POWDER])
        self.assertEqual(np.flatnonzero(np.asarray(self.t.ditto_species)).tolist(), [DITTO])
        # A vocabulary without either name has all-False columns of its own lengths.
        plain = self.items.from_metadata({'vocabulary': dict(items=['_none', 'leftovers'], species=['_none', 'mew'])})
        self.assertEqual(np.asarray(plain.metal_powder).tolist(), [False, False])
        self.assertEqual(np.asarray(plain.ditto_species).tolist(), [False, False])

    def test_transformed_is_a_required_keyword_without_default(self):
        parameter = inspect.signature(self.items.defense_modifier).parameters['transformed']
        self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(parameter.default, inspect.Parameter.empty)
        j = self.j
        with self.assertRaises(TypeError):
            self.items.defense_modifier(self.t, j.asarray(POWDER), j.asarray(DITTO), True)

    def test_def_x2_only_for_an_untransformed_ditto_holding_it(self):
        cases = [
            # (item, species, physical, transformed) -> (num, den)
            ((POWDER, DITTO, True, False), (2, 1)),     # the one admitted case
            ((POWDER, DITTO, True, True), (1, 1)),      # a transformed Ditto loses it
            ((POWDER, DITTO, False, False), (1, 1)),    # never Special Defense (a Gen 3 Special hit)
            ((POWDER, MEW, True, False), (1, 1)),       # a non-Ditto holder
            ((POWDER, MEW, True, True), (1, 1)),        # a non-Ditto transformed into Ditto (species stays Mew; flag set)
            ((0, DITTO, True, False), (1, 1)),          # Ditto without the item
            ((LEFTOVERS, DITTO, True, False), (1, 1)),  # Ditto holding another item
            # Earlier items are unchanged by the new keyword (untransformed holders).
            ((SOULDEW, LATIAS, False, False), (3, 2)),
            ((SOULDEW, LATIAS, True, False), (1, 1)),
            ((SCALE, CLAMPERL, False, False), (2, 1)),
            ((SCALE, CLAMPERL, True, False), (1, 1)),
        ]
        for args, expected in cases:
            with self.subTest(case=args):
                self.assertEqual(self.pair(*args), expected)

    def test_vectorized_flag_and_posterior_shapes(self):
        j = self.j
        item = j.asarray([POWDER, POWDER, POWDER, 0])
        species = j.asarray([DITTO, DITTO, MEW, DITTO])
        transformed = j.asarray([False, True, False, False])
        num, den = self.items.defense_modifier(self.t, item, species, True, transformed=transformed)
        self.assertEqual((np.asarray(num).tolist(), np.asarray(den).tolist()), ([2, 1, 1, 1], [1, 1, 1, 1]))
        # device_set_posterior.strike's call shape: [B,1] defender item and species, [B,64] per-variant category.
        physical = j.asarray(np.tile(np.arange(64) % 2 == 0, (2, 1)))
        num, den = self.items.defense_modifier(self.t, j.asarray([[POWDER], [0]]), j.asarray([[DITTO], [DITTO]]), physical,
                                               transformed=False)
        self.assertEqual(np.asarray(num).shape, (2, 64))
        self.assertEqual(np.asarray(num)[0].tolist(), [2, 1] * 32)
        self.assertEqual(np.asarray(num)[1].tolist(), [1] * 64)

    def test_marvel_scale_composes_through_one_q12_chain(self):
        """Marvel Scale (onModifyDefPriority 6) then Metal Powder (priority 2): chainModify 1.5 then 2. Showdown's event
        modifier is ((6144 * 8192 + 2048) >> 12) = 12288; the engine's composed fraction is 6/2, i.e. 12288 / 4096."""
        j = self.j
        c = self.combat.from_metadata(metadata())
        item_num, item_den = self.items.defense_modifier(self.t, j.asarray(POWDER), j.asarray(DITTO), True, transformed=False)
        num, den = self.combat.defense_modifier(c, j.asarray(MARVELSCALE), j.asarray(PAR), True, item_num=item_num,
                                                item_den=item_den)
        self.assertEqual((int(num), int(den)), (6, 2))
        self.assertEqual(int(num) * 4096 // int(den), (6144 * 8192 + 2048) >> 12)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DamageArithmeticTests(unittest.TestCase):
    """mechanics.gen3_damage with the helper's factor: the Defense stat event, its crit interaction and Explosion."""

    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import items, mechanics as m, special_damage
        cls.j, cls.m, cls.items, cls.special = j, m, items, special_damage
        cls.t = items.from_metadata(metadata())

    def factor(self, item, species, physical, transformed=False):
        j = self.j
        num, den = self.items.defense_modifier(self.t, j.asarray(item), j.asarray(species), physical, transformed=transformed)
        return int(num), int(den)

    def damage(self, *, defense, item=POWDER, species=DITTO, physical=True, transformed=False, stage=0, crit=False,
               power=102, attack=277, stab=True, halve=False):
        num, den = self.factor(item, species, physical, transformed)
        return int(self.m.gen3_damage(level=100, power=power, attack=attack, defense=defense, defense_stage=stage,
            physical=physical, critical=crit, stab=stab, defense_num=num, defense_den=den, halve_defense=halve, roll=100))

    def test_physical_hit_against_no_item_and_a_non_ditto_holder(self):
        # L100, power 102, Atk 277, STAB, Def 153: hand arithmetic of mechanics.gen3_damage at roll 100. With the item
        # Def' = 306: 42*102*277 // 306 = 3878, // 50 = 77, + 2 = 79, STAB modify -> 118. Without: // 153 = 7756, // 50 =
        # 155, + 2 = 157, STAB -> 235. (The same pair, 118 and 235, is pinned for another engine at
        # tests/test_engine_stat_modifier_fidelity.py:291-293.)
        self.assertEqual(self.damage(defense=153), 118)
        self.assertEqual(self.damage(defense=153, item=0), 235)
        self.assertEqual(self.damage(defense=153, species=MEW), 235)
        self.assertEqual(self.damage(defense=153, transformed=True), 235)

    def test_special_hit_is_unchanged(self):
        self.assertEqual(self.factor(POWDER, DITTO, False), (1, 1))
        self.assertEqual(self.damage(defense=153, physical=False), self.damage(defense=153, physical=False, item=0))

    def test_crit_ignores_positive_defense_stages_and_keeps_the_item(self):
        boosted_crit = self.damage(defense=153, stage=2, crit=True)
        self.assertEqual(boosted_crit, self.damage(defense=153, stage=0, crit=True))
        self.assertNotEqual(boosted_crit, self.damage(defense=153, stage=0, crit=True, item=0))
        # Without the crit the +2 stage applies (control).
        self.assertNotEqual(self.damage(defense=153, stage=2), self.damage(defense=153, stage=0))

    def test_explosion_halves_the_post_modifier_defense(self):
        # floor(modify(153, x2) / 2) = 153; halving first and doubling after would be 152.
        halved = self.damage(defense=153, power=250, attack=200, stab=False, halve=True)
        self.assertEqual(halved, self.damage(defense=153, item=0, power=250, attack=200, stab=False))
        wrong = self.damage(defense=152, item=0, power=250, attack=200, stab=False)
        self.assertNotEqual(halved, wrong)

    def test_beat_up_is_unaffected(self):
        # Gen 3 Beat Up is Special with '???' (data/mods/gen3/moves.ts:31-55) and replaces the target's SpD with its
        # species' base Def: special_damage.beat_up_hit_damage takes no Defense modifier at all, and the helper gives a
        # Special hit no Metal Powder factor.
        self.assertNotIn('defense_num', inspect.signature(self.special.beat_up_hit_damage).parameters)
        self.assertEqual(self.factor(POWDER, DITTO, False), (1, 1))


class StepHarness:
    """step_with_chance on authored lanes: side 0 (faster) uses its slot-0 move, side 1 Splash. Every HP 1000, every stat 200,
    level 100, Normal types (STAB on Normal moves), a neutral type chart, roll 100 (draws[s][5] = 15)."""

    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import mechanics as m, transition
        from gpu_engine.state import BattleState, empty_state
        cls.jax, cls.j, cls.m, cls.t, cls.State = jax, j, m, transition, BattleState
        cls.empty = staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(metadata())
        cls.step = staticmethod(jax.jit(lambda s, a, c: transition.step_with_chance(s, a, cls.table, c)))

    def build(self, lanes):
        j = self.j;n = len(lanes);s = self.empty(n, seed=2222)
        s = s._replace(hp=j.full_like(s.hp, 1000), max_hp=j.full_like(s.max_hp, 1000),
            stats=j.full_like(s.stats, 200).at[..., 0].set(1000).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH).at[:, 0, 0, 0].set(TACKLE).at[:, 0, 0, 1].set(TACKLE),
            pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, edits in enumerate(lanes):
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy()
        arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v) for k, v in arrays.items()})

    def chance(self, n, draws=()):
        """Hit, no crit, max damage roll, no thaw/paralysis/self-hit."""
        j = self.j;d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        for lane, edits in enumerate(draws):
            for (side, column), value in edits.items():d[lane, side, column] = value
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.zeros((n, 2, 4), j.int32))

    def play(self, s, chance, a0=0, a1=0):
        actions = self.j.zeros((s.hp.shape[0], 2), self.j.int32).at[:, 0].set(a0).at[:, 1].set(a1)
        out = self.step(s, actions, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()))
        return out.state

    def hit(self, *, power, num=1, den=1, defense=200, stage=0, crit=False, physical=True, stab=True, halve=False,
            typeless=False):
        return int(self.m.gen3_damage(level=100, power=power, attack=200, defense=defense, defense_stage=stage,
            physical=physical, critical=crit, stab=stab, typeless=typeless, defense_num=num, defense_den=den,
            halve_defense=halve, roll=100))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StepTests(StepHarness, unittest.TestCase):
    def test_the_ordinary_hit_reads_the_targets_item_species_and_flag(self):
        ditto = {'species': [((1, 0), DITTO)], 'item': [((1, 0), POWDER)]}
        boosted = dict(ditto, boosts=[((1, 0, 1), 2)])
        lanes = [
            dict(ditto),                                                                         # 0 x2
            {'species': [((1, 0), DITTO)]},                                                      # 1 no item
            {'item': [((1, 0), POWDER)]},                                                        # 2 Mew holder
            dict(ditto, transformed=[((1,), True)]),                                             # 3 transformed Ditto
            {'item': [((1, 0), POWDER)], 'transformed': [((1,), True)],
             'transform_species': [((1,), DITTO)]},                                              # 4 Mew transformed into Ditto
            dict(boosted),                                                                       # 5 crit, Def +2
            dict(boosted),                                                                       # 6 no crit, Def +2
            {'species': [((1, 0), DITTO)], 'boosts': [((1, 0, 1), 2)]},                         # 7 crit, Def +2, no item
            dict(ditto, ability=[((1, 0), MARVELSCALE)], status=[((1, 0), PAR)]),                # 8 Marvel Scale chain
            dict(ditto, moves=[((0, 0, 0), THUNDERBOLT)]),                                       # 9 Special: unchanged
            dict(ditto, moves=[((0, 0, 0), EXPLOSION)], stats=[((1, 0, 2), 153)]),               # 10 Explosion, odd Def
        ]
        crit = {(0, 4): 0}
        out = self.play(self.build(lanes), self.chance(len(lanes), [{}, {}, {}, {}, {}, crit, {}, crit]))
        taken = (1000 - np.asarray(out.hp)[:, 1, 0]).tolist()
        expected = [
            self.hit(power=35, num=2),
            self.hit(power=35),
            self.hit(power=35),
            self.hit(power=35),
            self.hit(power=35),
            self.hit(power=35, num=2, stage=2, crit=True),
            self.hit(power=35, num=2, stage=2),
            self.hit(power=35, stage=2, crit=True),
            self.hit(power=35, num=6, den=2),
            self.hit(power=95, physical=False, stab=False),
            self.hit(power=250, num=2, defense=153, halve=True),
        ]
        self.assertEqual(taken, expected)
        # The lanes discriminate: the factor moves lane 0 off lane 1, and the crit lane keeps it (5 vs 7).
        self.assertNotEqual(expected[0], expected[1])
        self.assertNotEqual(expected[5], expected[7])
        self.assertEqual(expected[5], self.hit(power=35, num=2, crit=True))

    def test_the_confusion_self_hit_composes_the_holders_item_and_ability(self):
        confused = {'confusion_counter': [((0, 0), 3)]}
        lanes = [
            dict(confused, species=[((0, 0), DITTO)], item=[((0, 0), POWDER)]),                                     # 0 x2
            dict(confused, species=[((0, 0), DITTO)]),                                                              # 1 none
            dict(confused, item=[((0, 0), POWDER)]),                                                                # 2 Mew
            dict(confused, species=[((0, 0), DITTO)], item=[((0, 0), POWDER)], transformed=[((0,), True)]),         # 3 lost
            dict(confused, species=[((0, 0), DITTO)], item=[((0, 0), POWDER)], ability=[((0, 0), MARVELSCALE)],
                 status=[((0, 0), PAR)]),                                                                           # 4 x3
            dict(confused, species=[((0, 0), DITTO)], item=[((0, 0), POWDER)], ability=[((0, 0), MARVELSCALE)]),    # 5 x2
        ]
        self_hit = {(0, 3): 99}
        out = self.play(self.build(lanes), self.chance(len(lanes), [self_hit] * len(lanes)))
        lost = (1000 - np.asarray(out.hp)[:, 0, 0]).tolist()
        own = lambda num=1, den=1: self.hit(power=40, num=num, den=den, typeless=True, stab=False)
        self.assertEqual(lost, [own(2), own(), own(), own(), own(6, 2), own(2)])
        self.assertNotEqual(own(2), own())
        # Nobody hit the foe.
        self.assertEqual(np.asarray(out.hp)[:, 1, 0].tolist(), [1000] * len(lanes))

    def test_trick_moves_the_item_away_and_the_next_hit_follows_the_current_item(self):
        """X18: the hit reads the item held NOW. Turn 1 side 0 Tricks (lane 0) or Splashes (lane 1) at a Metal Powder
        Ditto; turn 2 side 0 Tackles (slot 1)."""
        ditto = {'species': [((1, 0), DITTO)], 'item': [((1, 0), POWDER)]}
        lanes = [dict(ditto, moves=[((0, 0, 0), TRICK)]), dict(ditto, moves=[((0, 0, 0), SPLASH)])]
        first = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(np.asarray(first.item)[:, :, 0].tolist(), [[POWDER, 0], [0, POWDER]])
        self.assertEqual(np.asarray(first.hp)[:, 1, 0].tolist(), [1000, 1000])
        second = self.play(first, self.chance(2), a0=1)
        taken = (1000 - np.asarray(second.hp)[:, 1, 0]).tolist()
        self.assertEqual(taken, [self.hit(power=35), self.hit(power=35, num=2)])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IntegratedPredecessorTests(StepHarness, unittest.TestCase):
    """The two proofs W22 owed to W05 and W18 (verdict section 6.4), on the integrated tree. Side 0 uses Arm Thrust (count
    sample 7: five hits; Fighting, no STAB) or Slash with Focus Energy (critRatio 2 + 2 = 4: crit_third[0][0] == 0)."""

    def with_streams(self, chance, *, third, crit_rolls=15):
        """Both appended streams: the 16-way crit rolls of hits 2-5 `crit_rolls`, maximum damage rolls, no contact proc;
        `third` [n,6] is side 0's crit_third row."""
        j = self.j;n = chance.draws.shape[0]
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = crit_rolls;e[:, :, 1] = 15
        m = np.zeros((n, 2, 20), np.int32);m[:, :, 0] = 7;m[:, :, 1:9] = 15;m[:, :, [1, 3, 5, 7]] = crit_rolls
        m[:, :, 11] = 99;m[:, :, 12:16] = 59
        t = np.ones((n, 2, 6), np.int32);t[:, 0] = third
        return chance._replace(effect=j.asarray(e), multihit=j.asarray(m), crit_third=j.asarray(t),
                               phazing=j.full((n, 2), 59, j.int32))

    def test_w05_multi_hit_into_a_metal_powder_ditto(self):
        """Every hit of the loop takes the x2 factor on an untransformed Metal Powder Ditto, and none on the controls."""
        ditto = {'species': [((1, 0), DITTO)], 'moves': [((0, 0, 0), ARMTHRUST)]}
        powder = dict(ditto, item=[((1, 0), POWDER)])
        lanes = [powder, ditto, dict(powder, transformed=[((1,), True)]), dict(powder, species=[((1, 0), MEW)])]
        out = self.play(self.build(lanes), self.with_streams(self.chance(4), third=np.ones((4, 6), np.int32)))
        plain, halved = self.hit(power=15, stab=False), self.hit(power=15, stab=False, num=2)
        self.assertNotEqual(plain, halved)
        self.assertEqual((1000 - np.asarray(out.hp)[:, 1, 0]).tolist(), [5 * halved, 5 * plain, 5 * plain, 5 * plain])

    def test_w18_crit_against_a_boosted_metal_powder_ditto(self):
        """Def +2: a ratio-4 crit (crit_third 0, 16-way roll 15) ignores the stages and keeps x2; crit_third 1 with the
        16-way roll 0 does not crit, so the stages apply. Without the item the same crit uses the bare Defense."""
        user = {'moves': [((0, 0, 0), SLASH)], 'volatile': [((0, 0), FOCUS_ENERGY)], 'species': [((1, 0), DITTO)],
                'boosts': [((1, 0, 1), 2)]}
        powder = dict(user, item=[((1, 0), POWDER)])
        third = np.ones((3, 6), np.int32);third[0, 0] = third[2, 0] = 0
        chance = self.with_streams(self.chance(3, [{}, {(0, 4): 0}, {}]), third=third)
        out = self.play(self.build([powder, powder, user]), chance)
        expected = [self.hit(power=70, num=2, stage=2, crit=True), self.hit(power=70, num=2, stage=2),
                    self.hit(power=70, stage=2, crit=True)]
        self.assertEqual((1000 - np.asarray(out.hp)[:, 1, 0]).tolist(), expected)
        self.assertEqual(expected[0], self.hit(power=70, num=2, crit=True))
        self.assertEqual(len(set(expected)), 3)

    def test_all_three_batches_on_one_loop(self):
        """W05 x W18 x W22: Focus Energy (ratio 3 on Arm Thrust) and a Def +2 Metal Powder Ditto. The 16-way roll 3 crits on
        every hit (stages ignored, x2 kept); roll 4 does not (stages applied, x2 kept). crit_third 0 is not read."""
        lane = {'moves': [((0, 0, 0), ARMTHRUST)], 'volatile': [((0, 0), FOCUS_ENERGY)], 'species': [((1, 0), DITTO)],
                'item': [((1, 0), POWDER)], 'boosts': [((1, 0, 1), 2)]}
        for roll in (3, 4):
            with self.subTest(roll=roll):
                chance = self.with_streams(self.chance(1, [{(0, 4): roll}]), third=np.zeros((1, 6), np.int32),
                                           crit_rolls=roll)
                out = self.play(self.build([lane]), chance)
                self.assertEqual(1000 - int(np.asarray(out.hp)[0, 1, 0]),
                                 5 * self.hit(power=15, stab=False, num=2, stage=2, crit=roll == 3))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PursuitTests(unittest.TestCase):
    def test_the_intercept_passes_the_targets_flag_and_dark_is_special(self):
        """Pursuit's interception is Special in Gen 3 (Dark), so a Metal Powder Ditto takes the same damage as without the
        item, transformed or not; the call carries the target side's actual flag."""
        import jax.numpy as j
        from gpu_engine import items, pursuit, transition
        from gpu_engine.state import empty_state
        meta = metadata()
        meta = dict(meta, vocabulary=dict(meta['vocabulary'], moves=MOVES + ['pursuit']))
        meta['moves'] = meta['moves'] + [dict(id='pursuit', base_power=40, type=16, source_type='Dark', category='Special',
                                              pp=10, accuracy=100, priority=0, flags={'contact': 1, 'protect': 1})]
        table = transition.tables_from_metadata(meta)
        n = 4;s = empty_state(n, seed=31)
        s = s._replace(hp=j.full_like(s.hp, 1000), max_hp=j.full_like(s.max_hp, 1000), stats=j.full_like(s.stats, 200),
            level=j.full_like(s.level, 100), done=j.zeros(n, bool),
            species=s.species.at[:, 1, 0].set(j.asarray([DITTO, DITTO, DITTO, DITTO])),
            item=s.item.at[:, 1, 0].set(j.asarray([POWDER, 0, POWDER, POWDER])),
            transformed=s.transformed.at[:, 1].set(j.asarray([False, False, True, False])),
            moves=s.moves.at[:, 0, 0, 0].set(len(MOVES)))
        chance = j.zeros((n, 12), j.int32).at[:, 4].set(15).at[:, 5].set(15)
        # Gen 3 batch W18: a direct caller passes the pursuer's crit_third[s][0] column (1 = no crit at ratio 4).
        out, used, _ = pursuit.intercept(s, 0, j.zeros(n, j.int32), j.full(n, len(MOVES)), chance, table, eligible=True,
                                         contact_roll=j.full(n, 59, j.int32), crit_third=j.ones(n, j.int32))
        self.assertTrue(bool(j.all(used)))
        taken = (1000 - np.asarray(out.hp)[:, 1, 0]).tolist()
        self.assertEqual(len(set(taken)), 1, taken)
        self.assertEqual([int(x) for x in items.defense_modifier(table.items, j.asarray(POWDER), j.asarray(DITTO), False,
                                                                 transformed=False)], [1, 1])


class FragmentTests(unittest.TestCase):
    """X24 literal delta for gpu_engine/ported/i6.json: exactly _ids('item', 'metalpowder'), no retirements."""

    @staticmethod
    def _ids(kind, names):
        return frozenset((kind, n) for n in (names.split() if isinstance(names, str) else names))

    def test_the_fragment_admits_exactly_metal_powder_and_retires_nothing(self):
        from gpu_engine import ported
        doc = ported.loads_fragment((ROOT / 'gpu_engine' / 'ported' / 'i6.json').read_text(encoding='utf-8'))
        self.assertEqual(doc['batch'], 'W22')
        admitted = set()
        for kind in ported.KINDS:
            plural = ported.PLURAL[kind]
            for row in doc.get(plural, []) + doc.get('noop', {}).get(plural, []):
                admitted.add((kind, row if isinstance(row, str) else row['id']))
        admitted |= {(rule['kind'], rule['id']) for rule in doc.get('conditional', [])}
        self.assertEqual(frozenset(admitted), self._ids('item', 'metalpowder'))
        self.assertEqual(doc.get('retires', []), [])
        self.assertEqual(doc.get('conditional', []), [])

    def test_the_loaded_list_admits_it_once(self):
        from gpu_engine import ported
        plist = ported.load()
        self.assertIn('metalpowder', plist.admitted('item'))
        owners = []
        for path in sorted((ROOT / 'gpu_engine' / 'ported').glob('*.json')):
            doc = json.loads(path.read_text(encoding='utf-8'))
            rows = doc.get('items', []) + doc.get('noop', {}).get('items', [])
            if any((row if isinstance(row, str) else row['id']) == 'metalpowder' for row in rows):
                owners.append(path.name)
        self.assertEqual(owners, ['i6.json'])

    def test_the_proof_family_is_today_with_the_table_leaf(self):
        """gpu_engine/proof_families.json: I-metalpowder moves from WAIT (W22) to TODAY now that i6.json admits it; its
        numerical class is the item-table leaf .items.metal_powder (gpu_engine/items.py ItemTable)."""
        doc = json.loads((ROOT / 'gpu_engine' / 'proof_families.json').read_text(encoding='utf-8'))
        family = doc['families']['I-metalpowder']
        self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None))
        self.assertEqual(family['members'], [{'kind': 'item', 'key': 'metalpowder'}])
        check = doc['spec']['member_checks']['I-metalpowder']['metalpowder']
        self.assertEqual(check['numerical'], {'class': 'table', 'leaves': ['.items.metal_powder']})
        self.assertEqual(len(check['boundaries']), 2)


class WiredDefenseReaderTests(unittest.TestCase):
    """W08 (future_attack.use_damage) and W17 (special_damage.crash_damage) are both wired on this integrated head;
    every held.defense_modifier call in transition.py must pass transformed=<flag>."""

    def test_every_transition_defense_modifier_passes_transformed(self):
        import ast
        source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        for name in ('use_damage(', 'crash_damage('):
            with self.subTest(wired=name):
                self.assertIn(name, source)
        tree = ast.parse(source)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == 'defense_modifier'
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == 'held']
        self.assertGreaterEqual(len(calls), 4)
        for call in calls:
            self.assertIn('transformed', {kw.arg for kw in call.keywords}, ast.unparse(call))


if __name__ == '__main__':
    unittest.main()
