"""The Python view (P) of the observation-parity check: comparison rules and refusal semantics (nightly).

The production backend is replaced by a recording fake here; the real backend runs in the witness pilot."""
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import a2_python_view as pv


def view(tokens=pv.TOKENS):
    return dict(numeric_features=np.zeros((tokens, 132), np.float32),
                categorical_ids=np.zeros((tokens, 41), np.int32),
                token_type_ids=np.arange(tokens, dtype=np.int32) % 16,
                attention_mask=np.ones(tokens, bool), legal_action_mask=np.ones(9, bool),
                switch_targets=np.array([1, 2, -1, -1, -1], np.int32), admitted=True)


REQUEST = {'rqid': 3, 'side': {'id': 'p1', 'pokemon': []}, 'active': [{'moves': []}]}


class FakeBackend:
    instances = []

    def __init__(self, contract, *, config, battle_id, owner, stream_id):
        self.ingested, self.fail_on = [], None
        FakeBackend.instances.append(self)

    def ingest(self, lines):
        if self.fail_on is not None and any(self.fail_on in line for line in lines):
            raise ValueError('unsupported line')
        self.ingested.extend(lines)

    def encode(self, snapshot):
        v = view()
        return SimpleNamespace(**{k: v[k] for k in pv.VIEW_SHAPES if k != 'switch_targets'}), (1, 2, -1, -1, -1)

    def close(self):
        pass


def owner():
    from pokezero.live_protocol_actor import ActorContract
    readers = SimpleNamespace(contract=ActorContract.champion(), python_config=object())
    with patch('pokezero.live_protocol_actor.PythonReferenceBackend', FakeBackend, create=True):
        return pv.PythonOwner(readers, 0, 'scenario/base', allow_undeclared=True)


class CompareTests(unittest.TestCase):
    def test_equal_views_and_w_tail_ignored(self):
        w = view(29)
        w['numeric_features'][23:] = 7.0
        self.assertEqual(pv.compare_PW(view(), w), [])

    def test_categorical_and_lane_coordinates(self):
        p, w = view(), view(29)
        p['categorical_ids'][8, 5] = 11
        p['legal_action_mask'][4] = False
        p['attention_mask'][2] = False
        diffs = pv.compare_PW(p, w)
        self.assertEqual([(d['field'], d['token'], d['column']) for d in diffs],
                         [('attention_mask', 2, None), ('legal_action_mask', 4, None), ('categorical_ids', 8, 5)])
        self.assertTrue(all(d['view_pair'] == 'PW' for d in diffs))
        self.assertEqual((diffs[2]['p'], diffs[2]['w']), (11, 0))

    def test_one_ulp_only_on_the_four_cumulative_writers(self):
        from gpu_engine.encoder_parity_policy import cumulative_columns
        cumulative = sorted(cumulative_columns())
        self.assertEqual(len(cumulative), 4)
        other = next(c for c in range(132) if c not in cumulative)
        p, w = view(), view(29)
        one = np.nextafter(np.float32(0.5), np.float32(1))
        two = np.nextafter(one, np.float32(1))
        p['numeric_features'][0, cumulative] = 0.5; w['numeric_features'][0, cumulative] = one
        self.assertEqual(pv.compare_PW(p, w), [])
        w['numeric_features'][0, cumulative[0]] = two
        self.assertEqual([(d['token'], d['column']) for d in pv.compare_PW(p, w)], [(0, cumulative[0])])
        w['numeric_features'][0, cumulative[0]] = one
        p['numeric_features'][1, other] = 0.5; w['numeric_features'][1, other] = one
        self.assertEqual([(d['token'], d['column']) for d in pv.compare_PW(p, w)], [(1, other)])

    def test_non_finite_is_a_difference_and_json_safe(self):
        p, w = view(), view(29)
        p['numeric_features'][3, 9] = np.nan
        diffs = pv.compare_PW(p, w)
        self.assertEqual(len(diffs), 1)
        json.dumps(diffs, allow_nan=False)

    def test_admission_difference_stops_the_comparison(self):
        p = view(); p['admitted'] = False
        self.assertEqual([d['field'] for d in pv.compare_PW(p, view(29))], ['admitted'])

    def test_column_ledger_counts_cells_and_keeps_first_coordinate(self):
        p, w = view(), view(29)
        p['categorical_ids'][8, 5] = 11
        ledger = pv.ColumnLedger()
        ledger.add('a/base', 2, 0, pv.compare_PW(p, w))
        ledger.add('b/base', 4, 1, pv.compare_PW(p, w))
        (row,) = ledger.document()['columns']
        self.assertEqual((row['mismatched_cells'], row['first']['case'], row['first']['step']), (2, 'a/base', 2))


class OwnerTests(unittest.TestCase):
    def test_view_ingests_each_request_once_after_the_public_lines(self):
        o = owner()
        o.feed(['|turn|1'])
        o.view(REQUEST); o.view(REQUEST)
        backend = FakeBackend.instances[-1]
        self.assertEqual(backend.ingested, ['|turn|1', '|request|' + json.dumps(REQUEST)])

    def test_refusal_is_sticky(self):
        o = owner()
        FakeBackend.instances[-1].fail_on = '-weird'
        with self.assertRaises(pv.PRefused) as first:
            o.feed(['|-weird|p1a: X'], step=3)
        self.assertEqual(first.exception.reason['first_step'], 3)
        with self.assertRaises(pv.PRefused) as later:
            o.view(REQUEST, step=4)
        self.assertEqual(later.exception.reason, first.exception.reason)
        with self.assertRaises(pv.PRefused):
            o.feed(['|turn|2'])

    def test_requests_never_enter_as_public_lines(self):
        o = owner()
        with self.assertRaises(pv.PRefused):
            o.feed(['|request|' + json.dumps(REQUEST)])

    def test_unrequested_seat_has_no_view_and_is_not_refused(self):
        o = owner()
        for request in (None, {'wait': True, 'side': {'id': 'p1', 'pokemon': []}}):
            with self.assertRaises(ValueError):
                o.view(request)
        self.assertIsNone(o.refusal)

    def test_a_plain_configuration_is_refused(self):
        from pokezero.live_protocol_actor import ActorContract
        readers = SimpleNamespace(contract=ActorContract.champion(), python_config=object())
        with patch('pokezero.live_protocol_actor.PythonReferenceBackend', FakeBackend, create=True):
            o = pv.PythonOwner(readers, 0, 'x/base')
        with self.assertRaises(pv.PRefused) as error:
            o.feed([])
        self.assertIn('DeclaredSourceConfig', error.exception.reason['reason'])

    def test_construction_failure_refuses_every_later_call(self):
        from pokezero.live_protocol_actor import ActorContract
        readers = SimpleNamespace(contract=ActorContract.champion(), python_config=object())
        with patch('pokezero.live_protocol_actor.PythonReferenceBackend', create=True, side_effect=ValueError('contract differs')):
            o = pv.PythonOwner(readers, 1, 'x/base', allow_undeclared=True)
        with self.assertRaises(pv.PRefused) as error:
            o.feed([])
        self.assertEqual(error.exception.reason['stage'], 'construct')


class FactsTests(unittest.TestCase):
    def test_facts_map_the_ledger_by_species_and_index_sleep_clause_by_victim_side(self):
        from pokezero.belief import RevealedPokemonBelief as B
        own = [B('p1', 'Gengar', active=True, revealed_moves=('Hypnosis',), move_uses=(('hypnosis', 1),))]
        opp = [B('p2', 'Suicune'), B('p2', 'Snorlax', active=True, status='slp', sleep_turns=2,
                                     revealed_moves=('Rest', 'Body Slam'), move_uses=(('bodyslam', 2),),
                                     revealed_item='Leftovers')]
        engine = SimpleNamespace(resolved_player_view=lambda slot: SimpleNamespace(self_pokemon=own, opponent_pokemon=opp),
                                 sleep_clause_holders={'p1': 'p2:snorlax', 'p2': None}, _knocked_off={'p2:suicune'})
        parser = SimpleNamespace(volatiles={'p1': set(), 'p2': {'encore'}}, encore_elapsed={'p1': 0, 'p2': 1},
                                 induced_sleep_victims={'p1': {'p2:snorlax'}, 'p2': set()})
        owner = SimpleNamespace(owner_side=0, owner='p1', refusal=None, step=3,
                                backend=SimpleNamespace(env=SimpleNamespace(_parser=parser, _belief_engine=engine)))
        physical = (('gengar', 'a', 'b', 'c', 'd', 'e'), ('f', 'snorlax', 'g', 'h', 'suicune', 'i'))
        catalog = SimpleNamespace(vocabulary=SimpleNamespace(tokens=()))
        facts = pv.facts_P(owner, view(), physical, catalog, item_held_written=False)
        self.assertEqual((facts.reader, facts.observer, facts.refusal), ('P', 0, None))
        snorlax = facts.opponent[1]
        self.assertEqual((snorlax.species, snorlax.moves, snorlax.shown_item, snorlax.sleep_raw[0], snorlax.knocked_mark),
                         ('snorlax', (('rest', 0), ('bodyslam', 2)), 'leftovers', 2, False))
        self.assertEqual((facts.opponent[4].species, facts.opponent[4].knocked_mark), ('suicune', True))
        self.assertEqual(facts.own[0].moves, (('hypnosis', 1),))
        self.assertEqual(facts.sleep_clause[1], (1, (False, True, False, False, False, False)))
        self.assertEqual(facts.sleep_clause[0], (-1, (False,) * 6))
        self.assertEqual((facts.active[1].volatiles, facts.active[1].encore_elapsed), (('encore',), 1))

    def test_own_side_is_completed_from_the_request_as_for_the_other_readers(self):
        from pokezero.belief import RevealedPokemonBelief as B
        own = [B('p1', 'Gengar', active=True, revealed_moves=('Hypnosis',), move_uses=(('hypnosis', 1),))]
        engine = SimpleNamespace(resolved_player_view=lambda slot: SimpleNamespace(self_pokemon=own, opponent_pokemon=[]),
                                 sleep_clause_holders={'p1': None, 'p2': None})
        parser = SimpleNamespace(volatiles={'p1': set(), 'p2': set()}, encore_elapsed={'p1': 0, 'p2': 0},
                                 induced_sleep_victims={'p1': set(), 'p2': set()})
        owner = SimpleNamespace(owner_side=0, owner='p1', refusal=None, step=1,
                                backend=SimpleNamespace(env=SimpleNamespace(_parser=parser, _belief_engine=engine)))
        request = {'side': {'id': 'p1', 'pokemon': [
            {'details': 'Gengar, L80, M', 'condition': '200/250', 'active': True,
             'moves': ['hypnosis', 'thunderbolt', 'icepunch', 'explosion']},
            {'details': 'Snorlax, L74, M', 'condition': '300/400 slp', 'moves': ['rest', 'bodyslam', 'curse', 'earthquake']}]}}
        physical = (('gengar', 'snorlax', 'a', 'b', 'c', 'd'), ('e', 'f', 'g', 'h', 'i', 'j'))
        catalog = SimpleNamespace(vocabulary=SimpleNamespace(tokens=()))
        from gpu_engine import a2_facts
        base = a2_facts.first_request_moves({}, request, 0, physical)
        facts = pv.facts_P(owner, view(), physical, catalog, item_held_written=False, request=request, base_moves=base)
        self.assertEqual(facts.own[0].moves, (('hypnosis', 1), ('thunderbolt', 0), ('icepunch', 0), ('explosion', 0)))
        self.assertEqual((facts.own[1].species, facts.own[1].status, facts.own[1].moves[0]), ('snorlax', 'slp', ('rest', 0)))

    def test_copied_slots_are_the_target_moves_and_never_transform_itself(self):
        from pokezero.belief import RevealedPokemonBelief as B
        own = [B('p1', 'Snorlax', active=True, revealed_moves=('Body Slam', 'Curse'))]
        opp = [B('p2', 'Ditto', active=True, transformed=True, transform_species='Snorlax',
                 revealed_moves=('Transform', 'Body Slam'))]
        engine = SimpleNamespace(resolved_player_view=lambda slot: SimpleNamespace(self_pokemon=own, opponent_pokemon=opp),
                                 sleep_clause_holders={'p1': None, 'p2': None})
        parser = SimpleNamespace(volatiles={'p1': set(), 'p2': set()}, encore_elapsed={'p1': 0, 'p2': 0},
                                 induced_sleep_victims={'p1': set(), 'p2': set()})
        owner = SimpleNamespace(owner_side=0, owner='p1', refusal=None, step=1,
                                backend=SimpleNamespace(env=SimpleNamespace(_parser=parser, _belief_engine=engine)))
        physical = (('snorlax', 'a', 'b', 'c', 'd', 'e'), ('ditto', 'f', 'g', 'h', 'i', 'j'))
        facts = pv.facts_P(owner, view(), physical, SimpleNamespace(vocabulary=SimpleNamespace(tokens=())),
                           item_held_written=False)
        self.assertEqual(facts.opponent[0].copied_slots, ('bodyslam',))

    def test_refused_owner_gives_only_the_refusal(self):
        owner = SimpleNamespace(owner_side=1, owner='p2', refusal=dict(reason='ValueError: x', first_step=2), step=4)
        facts = pv.facts_P(owner, None, (('a',) * 6, ('b',) * 6), None, item_held_written=False)
        self.assertEqual(facts.refusal, dict(reason='ValueError: x', first_step=2))
        self.assertEqual(facts.opponent, (None,) * 6)


if __name__ == '__main__':
    unittest.main()
