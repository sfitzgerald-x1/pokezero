"""Recorded December protocol tests for constructor PP recounts, encounter-scoped current abilities,
knocked-off received-item zero-item refusal, and catalog replay-rule alias authentication.

Every battle transcript in tests/fixtures/constructor_ability_lifetime/recorded_24c80eef.json was
recorded by tests/fixtures/constructor_ability_lifetime/generate.cjs on the verified December
Showdown checkout (24c80eef). Expected PP and possession values come directly from Showdown's own
requests and internal state in each recording.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import jax.numpy as j
import numpy as np

from gpu_engine import constructor_worlds as cw, phase_d_transform as transform_facts
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from gpu_engine.state import empty_state
from pokezero.dex import normalize_id

FIXTURE = Path(__file__).parent / 'fixtures' / 'constructor_ability_lifetime' / 'recorded_24c80eef.json'
DECEMBER = ENGINE_MECHANICS_REVISION
COPY_PP = 5

SPECIES = ['', 'tyranitar', 'dusclops', 'snorlax', 'chansey', 'porygon2', 'ditto', 'alakazam', 'mew', 'sableye']
MOVES = ['', 'pursuit', 'crunch', 'splash', 'quickattack', 'transform', 'watergun', 'skillswap', 'roleplay', 'knockoff', 'trick', 'thunderwave']
FOE_TARGETED = [False, True, True, False, True, True, True, True, True, True, True, True]
ABILITIES = ['', 'pressure', 'trace', 'sandstream', 'immunity', 'naturalcure', 'limber', 'synchronize', 'keeneye']
ITEMS = ['_none', 'leftovers', 'choiceband', 'lumberry']


def load_scenarios():
    data = json.loads(FIXTURE.read_text())
    assert data['root_head'] == DECEMBER
    return data['scenarios']


def tables(revision=DECEMBER):
    return cw._table(
        np.zeros((len(SPECIES), 2), np.int32),
        species_names=SPECIES,
        move_names=MOVES,
        foe_targeted=FOE_TARGETED,
        pressure=[a == 'pressure' for a in ABILITIES],
        ability_names=ABILITIES,
        item_names=ITEMS,
        simulator_revision=revision,
    )


def owner_world(p1_species, p2_species, p2_abilities, observed_moves, b2_pp_used):
    """Build (state, carry) for fill_peer_pressure tests."""
    import test_gpu_engine_constructor_worlds_carry as base
    sp = np.zeros((2, 6), np.int32)
    ab = np.zeros((2, 6), np.int32)
    for i, name in enumerate(p1_species):
        sp[0, i] = SPECIES.index(name)
    for i, (name, ability) in enumerate(zip(p2_species, p2_abilities)):
        sp[1, i] = SPECIES.index(name)
        ab[1, i] = ABILITIES.index(ability)
    mapping = np.where(sp > 0, np.arange(6), -1).astype(np.int32)
    state = empty_state(1)._replace(species=j.asarray(sp[None]), base_ability=j.asarray(ab[None]))
    t = base.carry(sp, mapping)
    obs = np.zeros((1, 2, 6, 4), np.int32)
    used = np.zeros((1, 2, 6, 4), np.int32)
    for col, (m, u) in enumerate(zip(observed_moves, b2_pp_used)):
        obs[0, 0, 0, col] = MOVES.index(m)
        used[0, 0, 0, col] = u
    return state, t._replace(observed_moves=j.asarray(obs), pp_used=j.asarray(used))


def peer_copied_world(donor_species, copied_moves):
    """Build (state, carry) with peer p2 active transformed and holding `copied_moves` at fresh 5 PP."""
    import test_gpu_engine_constructor_worlds_carry as base
    sp = np.zeros((2, 6), np.int32)
    sp[0, 0] = SPECIES.index(donor_species)
    sp[1, 0] = SPECIES.index('ditto')
    mapping = np.where(sp > 0, np.arange(6), -1).astype(np.int32)
    moves = np.zeros((1, 2, 6, 4), np.int32)
    pp = np.zeros((1, 2, 6, 4), np.int32)
    for k, m in enumerate(copied_moves):
        moves[0, 1, 0, k] = MOVES.index(m)
        pp[0, 1, 0, k] = COPY_PP
    state = empty_state(1)._replace(
        species=j.asarray(sp[None]),
        moves=j.asarray(moves),
        pp=j.asarray(pp),
        transformed=j.asarray([[False, True]]),
        active=j.zeros((1, 2), j.int32),
    )
    carry = base.carry(sp, mapping)._replace(copied_pp_used=j.zeros((1, 2, 4), j.int32))
    return state, carry


def show_copied_tracker_leaves(lines, donor_species, copied_moves):
    """Run phase_d_transform.tracker_leaves on real protocol lines for a transformed peer p2."""
    from gpu_engine import public_belief, v4_encoder
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo
    from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata

    variant = Gen3RandbatVariant('snorlax-fixture', 'authored', 'snorlax', 'authored', 80, ('tackle',), 'immunity', 'leftovers')
    raw = Gen3RandbatSource(
        RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'ability-lifetime-fixture'),
        {'snorlax': Gen3RandbatSpeciesUniverse('snorlax', 80, (variant,))},
        move_metadata={'tackle': dict(type='Normal', category='Physical')},
        species_metadata={'snorlax': dict(gender='N', types=['Normal'], baseStats={k: 100 for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')})},
    )
    dex = ShowdownDex(
        {'tackle': MoveInfo('tackle', 'Tackle', 'Normal', 'Physical', 'Physical', 50, 100, 0, False, False, False, None, {}, 'normal', False, pp=35)},
        {'snorlax': SpeciesInfo('snorlax', 'Snorlax', ('Normal',), raw.species_metadata['snorlax']['baseStats'])},
        {},
    )
    vocab = CategoryVocabulary((
        'ability:immunity', 'belief:possible_ability:immunity', 'belief:possible_item:leftovers',
        'field', 'item:leftovers', 'move:tackle', 'pokemon:opponent', 'pokemon:self', 'species:snorlax', 'status:none', 'type:normal',
    ))
    masks = dict(exact_state=True, feature_pack_last_move=True, investment_belief_narrowing=False,
                 item_belief_narrowing=False, stats_block=True, tier2_investment=True, tier2_residuals=True, transition_token_budget=0)
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(raw), dex, vocab,
                                         checkpoint_sha256='a' * 64, feature_masks=masks, simulator_revision=DECEMBER)

    # Remap the donor species through the engine vocabulary; tracker_leaves reads facts['lines'] via line_facts.
    vocabulary = dict(species=SPECIES, moves=MOVES, abilities=ABILITIES)
    state_ns = NS(
        mons=NS(species=np.zeros((1, 2, 6), np.int32)),
        context=NS(abilities=NS(
            transformed=np.asarray([[[False] * 6, [True] + [False] * 5]], bool),
            transform_species=np.zeros((1, 2, 6), np.int32),
        )),
    )
    own_species = np.zeros(6, np.int32)
    own_species[0] = SPECIES.index(donor_species)
    own_moves = np.zeros((6, 4), np.int32)
    for k, m in enumerate(copied_moves):
        own_moves[0, k] = MOVES.index(m)
    own = dict(species=own_species, transformed=False, active=0, moves=own_moves, transform_moves=own_moves[0])
    facts = transform_facts.history(lines)
    leaves = transform_facts.tracker_leaves(state_ns, catalog, vocabulary, 0, facts, own, np.zeros((1, 2, 6), np.int32))
    return np.asarray(leaves['copied_pp_used'])[0, 1].tolist()


def request_pp(scenario, side, req_index=-1):
    req = scenario['requests'][side][req_index]['request']
    return {m['id']: (m['pp'], m['maxpp']) for m in req['active'][0]['moves']}


class PursuitInterceptOwnerRecountTests(unittest.TestCase):
    """Paid [from] Pursuit lines enter owner_moves so fill_peer_pressure adds silent peer Pressure."""

    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_scenarios()
        cls.tables = tables()

    def test_pursuit_intercept_of_surviving_switching_pressure_holder_charges_two(self):
        sc = self.scenarios['pursuit_pressure_survive']
        pp, maxpp = request_pp(sc, 'p1')['pursuit']
        showdown_spent = maxpp - pp
        self.assertEqual(showdown_spent, 2)

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.owner_moves, (('tyranitar', 'pursuit', 'dusclops', True, False),))

        # B2 charged 1 because Dusclops's Gen 3 Pressure is silent on p1's channel; fill_peer_pressure adds +1 -> 2.
        state, carry = owner_world(['tyranitar'], ['dusclops', 'snorlax'], ['pressure', 'immunity'], ['pursuit', 'crunch'], [1, 0])
        out = cw.fill_peer_pressure(state, carry, 0, facts, self.tables, carry)
        self.assertEqual(int(np.asarray(out.pp_used)[0, 0, 0, 0]), showdown_spent)
        self.assertIs(cw.fill_peer_pressure(state, out, 0, facts, self.tables, carry), out)

        # Spaced, unspaced and move:-prefixed Pursuit tags all count; non-Pursuit [from] lines stay excluded.
        for tag in ('[from]Pursuit', '[from] move: Pursuit', '[from]move: Pursuit'):
            with self.subTest(tag=tag):
                rewritten = [l.replace('[from] Pursuit', tag) for l in sc['p1_lines']]
                self.assertEqual(cw.line_facts(rewritten, 0).owner_moves, (('tyranitar', 'pursuit', 'dusclops', True, False),))
        for tag in ('[from]lockedmove', '[from] move: Metronome', '[from] Sleep Talk', '[from] move: Sleep Talk'):
            with self.subTest(excluded=tag):
                rewritten = [l.replace('[from] Pursuit', tag) for l in sc['p1_lines']]
                self.assertEqual(cw.line_facts(rewritten, 0).owner_moves, ())

    def test_pursuit_intercept_ko_of_switching_pressure_holder_charges_two(self):
        sc = self.scenarios['pursuit_pressure_ko']
        pp, maxpp = request_pp(sc, 'p1')['pursuit']
        showdown_spent = maxpp - pp
        self.assertEqual(showdown_spent, 2)
        self.assertIn('|faint|p2a: Dusclops', sc['p1_lines'])

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.owner_moves, (('tyranitar', 'pursuit', 'dusclops', True, False),))

        state, carry = owner_world(['tyranitar'], ['dusclops', 'snorlax'], ['pressure', 'immunity'], ['pursuit', 'crunch'], [1, 0])
        out = cw.fill_peer_pressure(state, carry, 0, facts, self.tables, carry)
        self.assertEqual(int(np.asarray(out.pp_used)[0, 0, 0, 0]), showdown_spent)

    def test_pursuit_intercept_of_non_pressure_holder_control_charges_one(self):
        sc = self.scenarios['pursuit_non_pressure_control']
        pp, maxpp = request_pp(sc, 'p1')['pursuit']
        showdown_spent = maxpp - pp
        self.assertEqual(showdown_spent, 1)

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.owner_moves, (('tyranitar', 'pursuit', 'snorlax', True, False),))

        state, carry = owner_world(['tyranitar'], ['snorlax', 'chansey'], ['immunity', 'naturalcure'], ['pursuit', 'crunch'], [1, 0])
        out = cw.fill_peer_pressure(state, carry, 0, facts, self.tables, carry)
        self.assertIs(out, carry)
        self.assertEqual(int(np.asarray(out.pp_used)[0, 0, 0, 0]), showdown_spent)


class TraceAbilityLifetimeTests(unittest.TestCase):
    """Encounter-scoped current-ability ledger for copied-slot charges across Trace departure and re-entry."""

    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_scenarios()
        cls.tables = tables()

    def test_trace_departure_and_reentry_does_not_charge_pressure_on_copied_slot(self):
        sc = self.scenarios['trace_departure_reentry']
        qa_pp, _ = request_pp(sc, 'p2')['quickattack']
        splash_pp, _ = request_pp(sc, 'p2')['splash']
        self.assertEqual((qa_pp, splash_pp), (4, 4))

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.transform[1].donor, 'snorlax')
        self.assertEqual(dict(facts.transform[1].copied_uses), {'splash': 1, 'quickattack': 1})

        state, carry = peer_copied_world('snorlax', ['quickattack', 'splash'])
        fixed = cw.fix_copied_pp(state, 0, facts, self.tables)
        filled = cw.fill_copied_pp(fixed, carry, 0, facts, self.tables)
        self.assertEqual(np.asarray(fixed.pp)[0, 1, 0, :2].tolist(), [qa_pp, splash_pp])
        self.assertEqual(np.asarray(filled.copied_pp_used)[0, 1, :2].tolist(), [COPY_PP - qa_pp, COPY_PP - splash_pp])
        self.assertEqual(show_copied_tracker_leaves(sc['p1_lines'], 'snorlax', ['quickattack', 'splash'])[:2],
                         [COPY_PP - qa_pp, COPY_PP - splash_pp])

    def test_trace_pressure_control_charges_two_while_still_running_pressure(self):
        sc = self.scenarios['trace_pressure_control']
        qa_pp, _ = request_pp(sc, 'p2')['quickattack']
        splash_pp, _ = request_pp(sc, 'p2')['splash']
        self.assertEqual((qa_pp, splash_pp), (3, 5))

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.transform[1].donor, 'porygon2')
        self.assertEqual(dict(facts.transform[1].copied_uses), {'quickattack': 2})

        state, carry = peer_copied_world('porygon2', ['quickattack', 'splash'])
        fixed = cw.fix_copied_pp(state, 0, facts, self.tables)
        filled = cw.fill_copied_pp(fixed, carry, 0, facts, self.tables)
        self.assertEqual(np.asarray(fixed.pp)[0, 1, 0, :2].tolist(), [qa_pp, splash_pp])
        self.assertEqual(np.asarray(filled.copied_pp_used)[0, 1, :2].tolist(), [COPY_PP - qa_pp, COPY_PP - splash_pp])
        self.assertEqual(show_copied_tracker_leaves(sc['p1_lines'], 'porygon2', ['quickattack', 'splash'])[:2],
                         [COPY_PP - qa_pp, COPY_PP - splash_pp])

    def test_redaction_ledger_over_attribution_never_decides_copied_charges(self):
        """A [from] ability: Pressure tag over-attributes to both subject and [of] in private_reveals' redaction ledger,
        but never causes the current-ability ledger to charge Pressure against a non-Pressure active."""
        lines = [
            '|switch|p1a: Snorlax|Snorlax, M|461/461',
            '|switch|p2a: Ditto|Ditto, M|237/237',
            '|turn|1',
            '|move|p2a: Ditto|Transform|p1a: Snorlax',
            '|-transform|p2a: Ditto|p1a: Snorlax',
            '|-damage|p2a: Ditto|50/100|[from] ability: Pressure|[of] p1a: Snorlax',
            '|turn|2',
            '|move|p2a: Ditto|Quick Attack|p1a: Snorlax',
        ]
        facts = cw.line_facts(lines, 0)
        self.assertEqual(dict(facts.transform[1].copied_uses), {'quickattack': 1})


class SkillSwapRolePlayTransformAbilityLifetimeTests(unittest.TestCase):
    """Skill Swap, Role Play, Transform and -endability update the encounter-scoped current-ability ledger."""

    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_scenarios()
        cls.tables = tables()

    def test_skill_swap_moves_pressure_between_actives_for_both_owner_and_copied_charges(self):
        sc = self.scenarios['skill_swap_pressure']
        # Turn 2: p1 Dusclops used Water Gun into Skill-Swapped Alakazam (now running Pressure) -> 2 PP charged.
        p1_pp, p1_maxpp = request_pp(sc, 'p1')['watergun']
        self.assertEqual(p1_maxpp - p1_pp, 2)
        # Turn 5: transformed p2 Ditto used copied Water Gun into Skill-Swapped Dusclops (now Synchronize) -> 1 PP charged.
        p2_pp, _ = request_pp(sc, 'p2')['watergun']
        self.assertEqual(p2_pp, 4)

        facts = cw.line_facts(sc['p1_lines'], 0)
        # Copied slot against Skill-Swapped Dusclops: NO Pressure charge (1, not 2).
        self.assertEqual(dict(facts.transform[1].copied_uses), {'watergun': 1})
        state, carry = peer_copied_world('dusclops', ['watergun', 'splash'])
        fixed = cw.fix_copied_pp(state, 0, facts, self.tables)
        filled = cw.fill_copied_pp(fixed, carry, 0, facts, self.tables)
        self.assertEqual(int(np.asarray(fixed.pp)[0, 1, 0, 0]), p2_pp)
        self.assertEqual(int(np.asarray(filled.copied_pp_used)[0, 1, 0]), COPY_PP - p2_pp)
        self.assertEqual(show_copied_tracker_leaves(sc['p1_lines'], 'dusclops', ['watergun', 'splash'])[0], COPY_PP - p2_pp)

        # Owner recount against Skill-Swapped Alakazam (base Synchronize, running Pressure; B2 did not fold Skill Swap -> 1):
        # fill_peer_pressure adds +1 -> 2.
        own_state, own_carry = owner_world(['dusclops'], ['alakazam', 'ditto'], ['synchronize', 'limber'], ['watergun', 'splash'], [1, 4])
        recounted = cw.fill_peer_pressure(own_state, own_carry, 0, facts, self.tables, own_carry)
        self.assertEqual(int(np.asarray(recounted.pp_used)[0, 0, 0, 0]), p1_maxpp - p1_pp)

    def test_role_play_pressure_control_and_departure_reentry(self):
        # Control: Mew Role Played Pressure and stayed on the field -> copied Water Gun pays 2 PP (5 -> 3).
        ctrl = self.scenarios['role_play_pressure_control']
        ctrl_pp, _ = request_pp(ctrl, 'p2')['watergun']
        self.assertEqual(ctrl_pp, 3)
        ctrl_facts = cw.line_facts(ctrl['p1_lines'], 0)
        self.assertEqual(dict(ctrl_facts.transform[1].copied_uses), {'watergun': 2})
        state, carry = peer_copied_world('mew', ['roleplay', 'watergun', 'splash'])
        self.assertEqual(int(np.asarray(cw.fix_copied_pp(state, 0, ctrl_facts, self.tables).pp)[0, 1, 0, 1]), ctrl_pp)
        self.assertEqual(show_copied_tracker_leaves(ctrl['p1_lines'], 'mew', ['roleplay', 'watergun', 'splash'])[1], COPY_PP - ctrl_pp)

        # Departure & re-entry: Mew Role Played Pressure, left, returned (reverted to Synchronize) -> copied Water Gun pays 1 PP (5 -> 4).
        reentry = self.scenarios['role_play_departure_reentry']
        re_pp, _ = request_pp(reentry, 'p2')['watergun']
        self.assertEqual(re_pp, 4)
        re_facts = cw.line_facts(reentry['p1_lines'], 0)
        self.assertEqual(dict(re_facts.transform[1].copied_uses), {'splash': 1, 'watergun': 1})
        state2, carry2 = peer_copied_world('snorlax', ['watergun', 'splash'])
        fixed2 = cw.fix_copied_pp(state2, 0, re_facts, self.tables)
        filled2 = cw.fill_copied_pp(fixed2, carry2, 0, re_facts, self.tables)
        self.assertEqual(int(np.asarray(fixed2.pp)[0, 1, 0, 0]), re_pp)
        self.assertEqual(int(np.asarray(filled2.copied_pp_used)[0, 1, 0]), COPY_PP - re_pp)
        self.assertEqual(show_copied_tracker_leaves(reentry['p1_lines'], 'snorlax', ['watergun', 'splash'])[0], COPY_PP - re_pp)

    def test_peer_ability_override_suppresses_base_pressure_charge_until_departure(self):
        """A silent-Pressure peer whose current ability is overridden (Role Play, Transform, -endability)
        does not get charged Pressure by fill_peer_pressure during that encounter, and resumes after re-entry."""
        for label, override_line in (
            ('role_play', '|-ability|p2a: Dusclops|Immunity|Pressure|[from] move: Role Play|[of] p1a: Snorlax'),
            ('transform', '|-transform|p2a: Dusclops|p1a: Snorlax'),
            ('endability', '|-endability|p2a: Dusclops'),
        ):
            with self.subTest(override=label):
                lines = [
                    '|switch|p1a: Snorlax|Snorlax, M|461/461',
                    '|switch|p2a: Dusclops|Dusclops, M|221/221',
                    '|turn|1',
                    override_line,
                    '|move|p1a: Snorlax|Water Gun|p2a: Dusclops',     # overridden: no Pressure charge
                    '|turn|2',
                    '|switch|p2a: Chansey|Chansey, M|641/641',
                    '|turn|3',
                    '|switch|p2a: Dusclops|Dusclops, M|221/221',      # re-entered: base Pressure restored
                    '|move|p1a: Snorlax|Water Gun|p2a: Dusclops',     # silent base Pressure: +1
                ]
                facts = cw.line_facts(lines, 0)
                want_second = 'acquired_silent' if label == 'role_play' else 'base'
                self.assertEqual(facts.owner_move_peer_state, ('unpressured', want_second))
                state, carry = owner_world(['snorlax'], ['dusclops', 'chansey'], ['pressure', 'naturalcure'], ['watergun'], [2])
                out = cw.fill_peer_pressure(state, carry, 0, facts, self.tables, carry)
                # 2 base uses + 0 (overridden) + 1 (after re-entry) = 3.
                self.assertEqual(int(np.asarray(out.pp_used)[0, 0, 0, 0]), 3)


class KnockedHolderZeroRefusalTests(unittest.TestCase):
    """fix_knocked_items refuses a contradictory 0 item when lines show a knocked holder possesses a received item."""

    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_scenarios()
        cls.tables = tables(DECEMBER)

    @staticmethod
    def knocked_state(snorlax_item_name):
        s = empty_state(1)
        sp = np.zeros((2, 6), np.int32)
        sp[0, 0] = SPECIES.index('sableye')
        sp[0, 1] = SPECIES.index('alakazam')
        sp[1, 0] = SPECIES.index('snorlax')
        item = np.zeros((2, 6), np.int32)
        item[1, 0] = ITEMS.index(snorlax_item_name) if snorlax_item_name else 0
        return s._replace(species=j.asarray(sp[None]), item=j.asarray(item[None]))

    def test_knock_off_then_trick_receipt_refuses_contradictory_zero_world_item(self):
        sc = self.scenarios['knock_off_trick_holding']
        snorlax_internal = sc['requests']['p1'][-1]['internal']['p2'][0]
        self.assertEqual((snorlax_internal['itemKnockedOff'], snorlax_internal['item']), (True, 'choiceband'))

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.knocked, ((), (('snorlax', 'leftovers'),)))
        self.assertEqual(facts.knocked_holding, ((), (('snorlax', 'choiceband'),)))

        # Materializing the confirmed Choice Band is admitted and marks item_knocked.
        admitted = cw.fix_knocked_items(self.knocked_state('choiceband'), 0, facts, self.tables)
        self.assertTrue(bool(np.asarray(admitted.item_knocked)[0, 1, 0]))
        self.assertEqual(int(np.asarray(admitted.item)[0, 1, 0]), ITEMS.index('choiceband'))

        # Materializing 0 (losing the confirmed receipt) or a wrong item is refused.
        for bad in ('', 'leftovers'):
            with self.subTest(world_item=bad or '_none'), self.assertRaises(cw.KnockedItemUnavailable):
                cw.fix_knocked_items(self.knocked_state(bad), 0, facts, self.tables)

    def test_knock_off_then_trick_then_consumption_admits_zero_world_item(self):
        sc = self.scenarios['knock_off_trick_consumed']
        snorlax_internal = sc['requests']['p1'][-1]['internal']['p2'][0]
        self.assertEqual((snorlax_internal['itemKnockedOff'], snorlax_internal['item']), (True, ''))
        self.assertIn('|-enditem|p2a: Snorlax|Lum Berry|[eat]', sc['p1_lines'])

        facts = cw.line_facts(sc['p1_lines'], 0)
        self.assertEqual(facts.knocked, ((), (('snorlax', 'leftovers'),)))
        self.assertEqual(facts.knocked_holding, ((), ()))

        # Received item was consumed (-enditem): zero is admitted and nonzero is refused.
        fixed = cw.fix_knocked_items(self.knocked_state(''), 0, facts, self.tables)
        self.assertTrue(bool(np.asarray(fixed.item_knocked)[0, 1, 0]))
        self.assertEqual(int(np.asarray(fixed.item)[0, 1, 0]), 0)
        with self.assertRaises(cw.KnockedItemUnavailable):
            cw.fix_knocked_items(self.knocked_state('lumberry'), 0, facts, self.tables)

    def test_knock_off_without_later_receipt_admits_zero_world_item(self):
        sc = self.scenarios['knock_off_trick_holding']
        # Slice through turn 1 (after Knock Off, before Trick).
        cut = sc['p1_lines'].index('|turn|2')
        lines = sc['p1_lines'][:cut]
        facts = cw.line_facts(lines, 0)
        self.assertEqual(facts.knocked, ((), (('snorlax', 'leftovers'),)))
        self.assertEqual(facts.knocked_holding, ((), ()))

        fixed = cw.fix_knocked_items(self.knocked_state(''), 0, facts, self.tables)
        self.assertTrue(bool(np.asarray(fixed.item_knocked)[0, 1, 0]))
        self.assertEqual(int(np.asarray(fixed.item)[0, 1, 0]), 0)
        with self.assertRaises(cw.KnockedItemUnavailable):
            cw.fix_knocked_items(self.knocked_state('leftovers'), 0, facts, self.tables)


class CatalogRulesAliasSweepTests(unittest.TestCase):
    """encoder_identity and catalog_simulator_revision authenticate via v4_encoder.catalog_rules."""

    def test_encoder_identity_and_catalog_simulator_revision_refuse_tampered_rule_aliases(self):
        from unittest.mock import patch
        from gpu_engine import public_moves, replay_rules_device, v4_encoder
        from tests.test_gpu_engine_constructor_worlds import catalog as build_catalog

        cat = build_catalog('alias-sweep-source')
        self.assertEqual(cw.catalog_simulator_revision(cat), DECEMBER)
        self.assertIn(('replay_rules_sha256', v4_encoder.catalog_rules(cat).digest), cw.encoder_identity(cat))

        april_rules = public_moves.ledger_rules('f76228a1354b5d0f307ca2d16101294ad3a2308b')
        tampered = {
            'context.moves.rules': replace(cat, context=cat.context._replace(moves=cat.context.moves._replace(rules=april_rules))),
            'tendency.moves.device.rules': replace(cat, tendency=replace(cat.tendency, moves=replace(cat.tendency.moves, device=cat.tendency.moves.device._replace(rules=april_rules)))),
            'features.move_tables.rules': replace(cat, features=cat.features._replace(move_tables=cat.features.move_tables._replace(rules=april_rules))),
            'moves.device.rules': replace(cat, moves=replace(cat.moves, device=cat.moves.device._replace(rules=april_rules))),
        }
        for name, bad in tampered.items():
            with self.subTest(alias=name):
                # Unpatched: refused by catalog authentication.
                with self.assertRaises((ValueError, replay_rules_device.ReplayRuleError)):
                    cw.encoder_identity(bad)
                with self.assertRaises((ValueError, replay_rules_device.ReplayRuleError)):
                    cw.catalog_simulator_revision(bad)
                # Even bypassing check_catalog: alias consistency check refuses every consumed alias mismatch.
                with patch.object(v4_encoder, 'check_catalog', return_value=bad):
                    with self.assertRaises(replay_rules_device.ReplayRuleError):
                        cw.encoder_identity(bad)
                    with self.assertRaises(replay_rules_device.ReplayRuleError):
                        cw.catalog_simulator_revision(bad)


if __name__ == '__main__':
    unittest.main()
