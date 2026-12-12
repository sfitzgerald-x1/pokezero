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
        cases = [(['|-transform|p1a: Gengar|p2a: Aero', '|move|p1a: Gengar|Rock Slide|p2a: Aero'], 'retrospective_move_origin'),
            (['|-item|p1a: Gengar|Leftovers|[from] move: Trick', '|-heal|p1a: Gengar|100/230|[from] item: Leftovers'], 'retrospective_item_origin'),
            (['|-ability|p1a: Gengar|Pressure|[from] move: Skill Swap'], 'retrospective_ability_origin')]
        for suffix, cause in cases:
            reasons = p.original_team_refusals(self.start+suffix)
            self.assertEqual(reasons['p1'], (cause,)); self.assertEqual(reasons['p2'], ())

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
            log='\n'.join(self.start+['|turn|1','|-transform|p1a: Gengar|p2a: Aero',
                '|move|p1a: Gengar|Rock Slide|p2a: Aero', '|move|p2a: Aero|Tackle|p1a: Gengar']))
        with patch('gpu_engine.g3rb_views.draw_team', return_value=None):
            decisions = views.human_decisions(self.tables, row)
        self.assertEqual(decisions.admission['decision_attempted'], 2)
        self.assertEqual(decisions.admission['decision_discarded'], 2)
        self.assertEqual(decisions[0]['causes'], ('retrospective_move_origin',))
        self.assertEqual(decisions[1]['causes'], ('seat_team_unmatched',))
