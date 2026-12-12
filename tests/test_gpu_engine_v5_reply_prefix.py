"""Small literal-source tests of the real prefix interpreters; no encoder mocks."""
import copy
import unittest
import numpy as np
from gpu_engine import v5_reply_prefix as p, v5_reply_views as views
from tests import test_gpu_engine_g3rb_views as fixtures


class PrefixAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.tables = fixtures.RequestTests().tables(); self.team = fixtures.RequestTests().team()
        # OwnMoveHistory deliberately refuses incomplete teams. The inherited
        # request-only fixture has three; add three distinct initial identities.
        for name in ('Snorlax', 'Jynx', 'Blissey'):
            self.team.append(dict(self.team[1], nick=name, species=name.lower(), details=f'{name}, L80'))
        self.start = ['|start', '|switch|p1a: Gengar|Gengar, L80|230/230',
            '|switch|p2a: Aero|Aerodactyl, L80|230/230']

    def request(self, suffix=(), *, team=None, start=None):
        return p.request(self.tables, team or self.team, (start or self.start)+list(suffix)+['|turn|1'], 'p1', 'move')

    def test_mixed_lane_uncertainty_refuses_untouched_other_moves(self):
        with self.assertRaisesRegex(p.PrefixError, 'pressure_lane_ambiguous'):
            self.request(['|move|p1a: Gengar|Thunderbolt|p2a: Aero']*12)

    def test_disabled_uncertain_lane_does_not_poison_known_moves(self):
        req = self.request(['|move|p1a: Gengar|Thunderbolt|p2a: Aero']*12+
            ['|-start|p1a: Gengar|Disable|Thunderbolt'])
        moves = req['active'][0]['moves']
        self.assertTrue(moves[0]['disabled']); self.assertFalse(moves[1]['disabled'])

    def test_public_pressure_resolves_each_lane(self):
        req = self.request(['|-ability|p2a: Aero|Pressure']+['|move|p1a: Gengar|Thunderbolt|p2a: Aero']*12)
        self.assertEqual(req['active'][0]['moves'][0]['pp'], 0)
        self.assertTrue(req['active'][0]['moves'][0]['disabled'])
        self.assertFalse(req['active'][0]['moves'][1]['disabled'])

    def test_public_nonpressure_and_mixed_stays_bound_exactly(self):
        req = self.request(['|-ability|p2a: Aero|Rock Head']+['|move|p1a: Gengar|Thunderbolt|p2a: Aero']*12)
        self.assertEqual(req['active'][0]['moves'][0]['pp'], 12)
        req = self.request(['|-ability|p2a: Aero|Pressure']+['|move|p1a: Gengar|Thunderbolt|p2a: Aero']*6+
            ['|-ability|p2a: Aero|Rock Head']+['|move|p1a: Gengar|Thunderbolt|p2a: Aero']*6)
        self.assertEqual(req['active'][0]['moves'][0]['pp'], 6)

    def test_foe_transform_does_not_keep_original_nonpressure_cost(self):
        from types import SimpleNamespace as NS
        self.tables.universes = {'snorlax': NS(variants=[NS(ability='thickfat')])}
        start = ['|start', '|switch|p1a: Gengar|Gengar, L80|230/230',
                 '|switch|p2a: Other|Snorlax, L80|230/230']
        with self.assertRaisesRegex(p.PrefixError, 'pressure_lane_ambiguous'):
            self.request(['|-transform|p2a: Other|p1a: Gengar']+
                ['|move|p1a: Gengar|Thunderbolt|p2a: Other']*12, start=start)
        known = self.request(['|-transform|p2a: Other|p1a: Gengar', '|-ability|p2a: Other|Levitate']+
                ['|move|p1a: Gengar|Thunderbolt|p2a: Other']*12, start=start)
        self.assertEqual(known['active'][0]['moves'][0]['pp'], 12)

    def test_known_free_caller_uses_shared_pp_ledger(self):
        req = self.request(['|move|p1a: Gengar|Thunderbolt|p2a: Aero|[from] move: Sleep Talk']*30)
        self.assertEqual(req['active'][0]['moves'][0]['pp'], 24)

    def test_unknown_caller_and_nonmove_changes_refuse_on_either_actor(self):
        for line, cause in (
            ('|move|p1a: Gengar|Thunderbolt|p2a: Aero|[from] move: Mystery', 'own_pp_move_cost_unavailable'),
            ('|-activate|p2a: Aero|Grudge|p1a: Gengar', 'own_pp_nonmove_change_unavailable'),
            ('|-activate|p2a: Aero|move: Spite|p1a: Gengar', 'own_pp_nonmove_change_unavailable'),
            ('|-enditem|p1a: Gengar|Leppa Berry|[eat]', 'own_pp_nonmove_change_unavailable')):
            with self.subTest(line=line), self.assertRaisesRegex(p.PrefixError, cause): self.request([line])

    def test_unknown_whole_pp_state_is_not_established_all_disabled_struggle(self):
        team = copy.deepcopy(self.team); team[0]['item'] = 'choiceband'
        with self.assertRaisesRegex(p.PrefixError, 'own_pp_nonmove_change_unavailable'):
            self.request(['|move|p1a: Gengar|Ice Punch|p2a: Aero',
                '|-start|p1a: Gengar|Disable|Ice Punch',
                '|-activate|p2a: Aero|move: Spite|p1a: Gengar'], team=team)

    def test_charging_recharge_and_choice_changes_censor_before_next_label(self):
        for suffix, cause in ((['|-prepare|p1a: Gengar|Solar Beam'], 'active_charging'),
                (['|-mustrecharge|p1a: Gengar'], 'active_recharge'),
                (['|-item|p1a: Gengar|Choice Band'], 'choice_lock_uncertain')):
            with self.subTest(cause=cause), self.assertRaisesRegex(p.PrefixError, cause): self.request(suffix)
        req = self.request(['|-mustrecharge|p1a: Gengar', '|cant|p1a: Gengar|recharge'])
        self.assertEqual(len(req['active'][0]['moves']), 4)

    def test_original_choice_lock_and_struggle_reset_uncertainty(self):
        team = copy.deepcopy(self.team); team[0]['item'] = 'choiceband'
        req = self.request(['|move|p1a: Gengar|Ice Punch|p2a: Aero'], team=team)
        self.assertEqual([not m['disabled'] for m in req['active'][0]['moves']], [False, True, False, False])
        with self.assertRaisesRegex(p.PrefixError, 'choice_lock_uncertain'):
            self.request(['|move|p1a: Gengar|Struggle|p2a: Aero'], team=team)

    def test_both_sethp_orders_update_own_exact_hp(self):
        for event in ('|-sethp|p1a: Gengar|150/300|p2a: Aero|120/400',
                      '|-sethp|p2a: Aero|120/400|p1a: Gengar|150/300'):
            req = self.request([event])
            self.assertEqual(req['side']['pokemon'][0]['condition'], '150/300')

    def test_split_input_and_zero_denominator_refused(self):
        for event, reason in (('|split|p1','split_source_unsupported'), ('|-damage|p1a: Gengar|1/0','malformed_hp')):
            with self.subTest(event=event), self.assertRaisesRegex(p.PrefixError, reason): self.request([event])

    def test_changed_own_facts_refuse_only_affected_seat(self):
        cases = [(['|move|p1a: Gengar|Mimic|p2a: Aero', '|move|p1a: Gengar|Rock Slide|p2a: Aero'], 'retrospective_move_origin'),
            (['|-item|p1a: Gengar|Leftovers|[from] move: Trick', '|-heal|p1a: Gengar|100/230|[from] item: Leftovers'], 'retrospective_item_origin'),
            (['|-ability|p1a: Gengar|Pressure|[from] move: Skill Swap'], 'retrospective_ability_origin')]
        for suffix, cause in cases:
            reasons = p.original_team_refusals(self.start+suffix)
            self.assertEqual(reasons['p1'], (cause,)); self.assertEqual(reasons['p2'], ())

    def test_transform_facts_preserve_original_draw_and_end_at_switch(self):
        import random
        from gpu_engine import g3rb_views as human
        tables = fixtures.TeamTests().tables()
        start = ['|start', '|switch|p1a: Gengar|Gengar, L80|230/230',
            '|switch|p2a: Snorlax|Snorlax, L80|230/230', '|turn|1']
        suffix = ['|move|p1a: Gengar|Transform|p2a: Snorlax', '|-transform|p1a: Gengar|p2a: Snorlax',
            '|move|p2a: Snorlax|Body Slam|p1a: Gengar', '|turn|2',
            '|move|p1a: Gengar|Body Slam|p2a: Snorlax', '|turn|3',
            '|switch|p1a: Jynx|Jynx, L80|230/230', '|turn|4',
            '|switch|p1a: Gengar|Gengar, L80|230/230', '|turn|5',
            '|move|p1a: Gengar|Thunderbolt|p2a: Snorlax']
        # Literal fixture Gengar does not have Transform; the audit compares the
        # same original fact inventory, varying only the copied move afterwards.
        a = start+suffix
        b = [x.replace('|p1a: Gengar|Body Slam|', '|p1a: Gengar|Ice Beam|') for x in a]
        fa, la = human.facts(p.original_team_lines(a)); fb, lb = human.facts(p.original_team_lines(b))
        self.assertEqual((fa, la), (fb, lb))
        self.assertNotIn('bodyslam', fa['p1']['Gengar']['moves'])
        self.assertIn('thunderbolt', fa['p1']['Gengar']['moves'])
        self.assertEqual(p.original_team_refusals(a)['p1'], ())
        # Draw a supported real source-fixture team after removing this fixture's
        # deliberately unavailable original Transform; both arms do this equally.
        for facts in (fa, fb): facts['p1']['Gengar']['moves'].remove('transform')
        ta = human.draw_team(tables, fa['p1'], la['p1'], random.Random(8))
        tb = human.draw_team(tables, fb['p1'], lb['p1'], random.Random(8))
        self.assertIsNotNone(ta); self.assertEqual(ta, tb)

    def test_transform_decisions_censor_without_later_choice_and_other_stays_match(self):
        transformed = self.start+['|-transform|p1a: Gengar|p2a: Aero', '|turn|2']
        for later in ('|move|p1a: Gengar|Rock Slide|p2a: Aero', '|switch|p1a: Starmie|Starmie, L80|200/200'):
            # The later action is never given to request construction.
            with self.subTest(later=later), self.assertRaisesRegex(p.PrefixError, 'active_transformed'):
                p.request(self.tables, self.team, transformed, 'p1', 'move')
        baseline = self.request()
        self.assertEqual(baseline, p.request(self.tables, self.team, self.start+['|turn|1'], 'p1', 'move'))
        after = transformed+['|move|p1a: Gengar|Rock Slide|p2a: Aero',
            '|switch|p1a: Starmie|Starmie, L80|200/200', '|turn|3']
        clean = self.start+['|switch|p1a: Starmie|Starmie, L80|200/200', '|turn|3']
        self.assertEqual(p.request(self.tables, self.team, after, 'p1', 'move'),
                         p.request(self.tables, self.team, clean, 'p1', 'move'))

    def test_locked_is_only_the_validated_move_mask_not_choice_or_pp(self):
        for n in range(5):
            legal = np.array([True]*n+[False]*(4-n)+[True]*5)
            self.assertEqual(p.locked(legal), n == 1)
            self.assertFalse(p.locked(legal, forced=True))

    def test_unrated_source_forms_are_valid_but_other_types_are_not(self):
        from unittest.mock import patch
        row = dict(id='fixture', index=1, vintage='strict', log='\n'.join(self.start+['|turn|1']))
        for fields in ({}, {'rating': None}, {'rating': 0}, {'rating': 1200.5}):
            with self.subTest(fields=fields), patch('gpu_engine.g3rb_views.draw_team', return_value=None):
                result = views.human_decisions(self.tables, dict(row, **fields))
                self.assertEqual(result.admission['decision_attempted'], 2)
        for value in (True, False, [], {}, '1200', float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(views.ViewError):
                views.human_decisions(self.tables, dict(row, rating=value))

    def test_no_optional_counter_drops_refused_decisions(self):
        from unittest.mock import patch
        row = dict(id='fixture', index=1, vintage='strict', rating=0,
            log='\n'.join(self.start+['|turn|1','|move|p1a: Gengar|Mimic|p2a: Aero',
                '|move|p1a: Gengar|Rock Slide|p2a: Aero', '|move|p2a: Aero|Tackle|p1a: Gengar']))
        with patch('gpu_engine.g3rb_views.draw_team', return_value=None):
            decisions = views.human_decisions(self.tables, row)
        self.assertEqual(decisions.admission['decision_attempted'], 2)
        self.assertEqual(decisions.admission['decision_discarded'], 2)
        self.assertEqual(decisions[0]['causes'], ('retrospective_move_origin',))
        self.assertEqual(decisions[1]['causes'], ('seat_team_unmatched',))
