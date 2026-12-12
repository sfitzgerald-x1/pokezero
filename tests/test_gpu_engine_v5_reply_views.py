"""Request/suffix mutations use real reconstruction functions, not mocked labels.

The small table is a literal source fixture, not production qualification.
Showdown-backed cases exercise the real encoder and are explicitly skipped when
its external fixture is unavailable. Neither suite qualifies a served model.
"""
import copy
import hashlib
import random
from types import SimpleNamespace
import unittest

import numpy as np
from gpu_engine import g3rb_views as human, v5_reply_views as views
from tests import test_gpu_engine_g3rb_views as fixtures
from _showdown_root import requires_showdown, showdown_root


class RequestBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tables = fixtures.RequestTests().tables()
        self.team = fixtures.RequestTests().team()
        for name in ('Snorlax', 'Jynx', 'Blissey'):
            self.team.append(dict(self.team[1], nick=name, species=name.lower(), details=f'{name}, L80'))
        self.prefix = ['|start', '|switch|p1a: Gengar|Gengar, L80|230/230',
            '|switch|p2a: X|Aerodactyl, L80|230/230', '|turn|1']

    def test_pp_and_disabled_state_alone_select_struggle(self):
        prefix = self.prefix[:-1]
        for move, uses in [('Thunderbolt', 24), ('Ice Punch', 24), ('Hypnosis', 32), ('Explosion', 8)]:
            prefix += [f'|move|p1a: Gengar|{move}|p2a: X'] * uses
        exhausted = views.human_request(self.tables, self.team, prefix+['|turn|2'], 'p1', 'move')
        self.assertEqual(exhausted['active'][0]['moves'], [human.STRUGGLE])
        usable = views.human_request(self.tables, self.team, self.prefix, 'p1', 'move')
        self.assertNotIn('struggle', [m['id'] for m in usable['active'][0]['moves']])
        # Mirror case: no observed move is needed; a later switch cannot alter it.
        self.assertEqual(human.choice(exhausted, 'switch starmie'), 'switch 3')
        self.assertEqual(human.choice(exhausted, 'move struggle'), 'move 1')

    def test_uncertain_pressure_bound_and_pp_changes_refuse_before_any_label(self):
        team = copy.deepcopy(self.team); team[0]['moves'] = ['thunderbolt']
        half = self.prefix[:-1] + ['|move|p1a: Gengar|Thunderbolt|p2a: X'] * 12 + ['|turn|13']
        with self.assertRaises(views.AvailabilityError):
            views.human_request(self.tables, team, half, 'p1', 'move')
        for change in ('|-enditem|p1a: Gengar|Leppa Berry|[eat]',
                '|-activate|p1a: Gengar|move: Spite|Thunderbolt|4',
                '|-transform|p1a: Gengar|p2a: X'):
            with self.subTest(change=change), self.assertRaises(views.AvailabilityError):
                views.human_request(self.tables, team, self.prefix+[change], 'p1', 'move')

    def test_uncertain_request_is_counted_without_encoder_or_label_access(self):
        # Only the imputed team/encoder boundary is mocked; decision slicing,
        # prefix PP reconstruction and the censor route are the real functions.
        from unittest.mock import patch
        prefix = self.prefix[:-1]
        for move, uses in [('Thunderbolt', 12), ('Ice Punch', 12), ('Hypnosis', 16), ('Explosion', 4)]:
            prefix += [f'|move|p1a: Gengar|{move}|p2a: X'] * uses
        prefix += ['|turn|100']
        def forbidden(*_):
            self.fail('unestablished request must not encode a guessed observation')
        factory = SimpleNamespace(session=lambda *_: SimpleNamespace(encode=forbidden))
        for suffix in ('|move|p1a: Gengar|Struggle|p2a: X', '|switch|p1a: Starmie|Starmie, L80|200/200'):
            admission = {}
            row = dict(id='uncertain', index=1, vintage='strict', log='\n'.join(prefix+[suffix]))
            with patch.object(human, 'draw_team', side_effect=[self.team, None]):
                rows = views.human_rows(self.tables, factory, row, admission=admission)
            self.assertEqual(rows, [])
            self.assertEqual(admission['request_availability_unestablished'], 1)
            self.assertEqual(admission['decision_attempted'], 2)
            self.assertEqual(admission['censor:seat_team_unmatched:p2'], 1)
            self.assertNotIn('decision_encoded', admission)

    def test_all_disabled_is_not_only_zero_pp(self):
        team = copy.deepcopy(self.team); team[0]['moves'] = ['hypnosis']
        req = views.human_request(self.tables, team,
            self.prefix[:-1]+['|-start|p1a: Gengar|move: Taunt', '|turn|1'], 'p1', 'move')
        self.assertEqual(req['active'][0]['moves'], [human.STRUGGLE])

    def test_later_label_cannot_inject_struggle(self):
        logs = [self.prefix+[suffix] for suffix in (
            '|move|p1a: Gengar|Struggle|p2a: X', '|cant|p1a: Gengar|par',
            '|switch|p1a: Starmie|Starmie, L80|200/200')]
        requests = []
        for log in logs:
            end, seat, kind, *_ = human.decisions(log)[0]
            requests.append(views.human_request(self.tables, self.team, human.seat_lines(log[:end], seat), seat, kind))
        self.assertEqual(requests[0], requests[1]); self.assertEqual(requests[0], requests[2])
        self.assertIsNone(human.choice(requests[0], 'move struggle'))

    def test_malformed_choice_is_not_a_prefix_or_negative_switch(self):
        obs = dict(legal_action_mask=np.ones(9, bool), switch_targets=np.array([-1, 2, 3, 4, 5]))
        for choice in ('switch 0', 'switch 1', 'switch -1', 'move 1 trailing', 'move １', 'move 0', [], 1):
            self.assertIsNone(views.decode_choice(choice, obs))
        self.assertEqual(views.decode_choice('move 1', obs), 0)
        self.assertEqual(views.decode_choice('switch 3', obs), 5)
        for bad in ({}, dict(obs, legal_action_mask=np.ones(8, bool)),
                dict(obs, switch_targets=np.array([1, 2, 3, 4, 9]))):
            with self.assertRaises(views.ViewError):
                views.decode_choice('switch 2', bad)

    def test_metadata_projection_is_narrow_monotonic_and_nonmutating(self):
        kept = ['|player|p1|one||', '|start', '|turn|1', '|-item|p1a: Gengar|Leftovers']
        raw = ['|rated|label', '|seed|1,2,3,4'] + kept[:3] + ['|player|p2|'] + kept[3:]
        original = list(raw)
        self.assertEqual(views.human_encoding_lines(raw), kept)
        self.assertEqual(raw, original)
        for n in range(len(raw)+1):
            prefix = views.human_encoding_lines(raw[:n])
            self.assertEqual(prefix, kept[:len(prefix)])
        malformed = ['|rated|label|extra', '|seed|1,2,3', '|seed|1,2,3,４', '|player|p3|', '|start', '|rated|late']
        self.assertEqual(views.human_encoding_lines(malformed), malformed)
        for bad in ('|start', [None], ['x'*65537], ['']*100001):
            with self.assertRaises(views.ViewError):
                views.human_encoding_lines(bad)

    def test_root_support_ladder_golden(self):
        for hard, valid, expected, reason, conflict in (
                ([False, False], [True, False], [True, True], 2, False),
                ([True, False], [False, True], [True, False], 2, True),
                ([True, True], [False, True], [False, True], 0, False)):
            support, r, c = views.root_support(hard, valid)
            self.assertEqual(support.tolist(), expected)
            self.assertEqual((r,c), (reason,conflict))

    def test_malformed_human_input_has_one_error_boundary(self):
        for row in ([], {}, {'log': []}, {'log': '|turn|1'}):
            with self.assertRaises(views.ViewError):
                views.human_rows(self.tables, None, row)
        for count in (0, -1, True, 65):
            with self.assertRaises(views.ViewError):
                views.human_rows(self.tables, None, {}, imputations=count)


class AdmissionLedgerTests(unittest.TestCase):
    setUp = RequestBoundaryTests.setUp

    def test_raw_refusal_reports_all_discarded_candidates(self):
        for change in ({'rating': True}, {'id': ''}):
            row = dict(id='ledger', index=1, vintage='strict', log='\n'.join(self.prefix))
            row.update(change)
            with self.subTest(change=change), self.assertRaises(views.ViewError) as caught:
                views.human_decisions(self.tables, row)
            counts = caught.exception.admission
            self.assertEqual(counts['decision_attempted'], 2)
            self.assertEqual(counts['decision_discarded'], 2)
            self.assertTrue(counts['decision_count_known'])
            self.assertEqual(counts['game_refused'], 1)
            self.assertTrue(caught.exception.cause)
        for row in ({'log': []}, dict(id='split', index=0, vintage='strict', log='\n'.join(self.prefix+['|split|p1']))):
            with self.assertRaises(views.ViewError) as caught:
                views.human_decisions(self.tables, row)
            self.assertFalse(caught.exception.admission['decision_count_known'])

    def test_retained_censor_and_unmatched_decision_are_both_counted(self):
        from unittest.mock import patch
        row = dict(id='ledger', index=1, vintage='strict',
                   log='\n'.join(self.prefix+['|cant|p1a: Gengar|par']))
        obs = dict(legal_action_mask=np.ones(9, bool), switch_targets=np.arange(1, 6))
        factory = SimpleNamespace(session=lambda *_: SimpleNamespace(encode=lambda *_: obs))
        with patch.object(human, 'draw_team', side_effect=[self.team, None]):
            rows = views.human_rows(self.tables, factory, row)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows.admission['censor:cant'], 1)
        self.assertEqual(rows.admission['censor:seat_team_unmatched'], 1)
        self.assertEqual(rows.admission['decision_discarded'], 1)
        self.assertEqual(rows.admission['decision_attempted'], 2)

    def test_early_encore_keeps_move_partial_supervision_and_prefix_identical(self):
        from unittest.mock import patch
        suffix = ['|move|p2a: Snorlax|Encore|p1a: Gengar', '|-start|p1a: Gengar|Encore',
                  '|move|p1a: Gengar|Thunderbolt|p2a: Snorlax']
        row = dict(id='ledger', index=1, vintage='strict',log='\n'.join(self.prefix+suffix))
        obs = dict(legal_action_mask=np.ones(9,bool),switch_targets=np.arange(1,6))
        factory = SimpleNamespace(session=lambda *_:SimpleNamespace(encode=lambda *_:obs))
        with patch.object(human,'draw_team',side_effect=[self.team,None]):
            rows = views.human_rows(self.tables,factory,row)
        self.assertEqual(rows[0]['label'],-1)
        self.assertEqual(views.CENSORS[rows[0]['censor']], 'executed_move_substituted')
        self.assertIn('executed_move_substituted',views.PARTIAL_CENSORS)
        self.assertEqual(rows.admission['censor:executed_move_substituted:p1'],1)
        self.assertEqual(rows.admission['decision_retained'],1)
        with patch.object(human,'draw_team',side_effect=[self.team,None]):
            before = views.human_decisions(self.tables,row)
        row['log'] = '\n'.join(self.prefix+['|move|p1a: Gengar|Thunderbolt|p2a: Snorlax'])
        with patch.object(human,'draw_team',side_effect=[self.team,None]):
            after = views.human_decisions(self.tables,row)
        self.assertTrue(before[0]['legacy_contested'])
        self.assertEqual(before[0]['request'],after[0]['request'])

    def test_encoder_refusal_discards_prior_rows_and_all_remaining_candidates(self):
        from unittest.mock import Mock, patch
        row = dict(id='ledger', index=1, vintage='strict',
            log='\n'.join(self.prefix+['|cant|p1a: Gengar|par', '|turn|2', '|cant|p1a: Gengar|par']))
        obs = dict(legal_action_mask=np.ones(9, bool), switch_targets=np.arange(1, 6))
        factory = SimpleNamespace(session=lambda *_: SimpleNamespace(
            encode=Mock(side_effect=[obs, views.ViewError('fixture_refusal')])))
        with patch.object(human, 'draw_team', side_effect=[self.team, None]), self.assertRaises(views.ViewError) as caught:
            views.human_rows(self.tables, factory, row)
        counts = caught.exception.admission
        self.assertEqual(counts['decision_attempted'], 4)
        self.assertEqual(counts['decision_discarded'], 4)
        self.assertEqual(counts['encoded_rows_discarded'], 1)
        self.assertEqual(counts['decision_encoded'], 0)
        self.assertEqual(counts['decision_retained'], 0)
        self.assertEqual(counts['decision_encoding_attempted'], 2)
        self.assertEqual(counts['rejection_cause'], 'fixture_refusal')

    def test_shared_counter_success_refusal_success_is_only_additive(self):
        from unittest.mock import patch
        row = dict(id='ledger', index=1, vintage='strict',
            log='\n'.join(self.prefix+['|move|p1a: Gengar|Struggle|p2a: Snorlax']))
        obs = dict(legal_action_mask=np.ones(9, bool), switch_targets=np.arange(1, 6))
        factory = SimpleNamespace(session=lambda *_: SimpleNamespace(encode=lambda *_: obs))
        aggregate = {}; individual = []
        for fields in ({}, {'rating': True}, {}):
            with patch.object(human, 'draw_team', side_effect=[self.team, None]):
                try:
                    result = views.human_rows(self.tables, factory, dict(row, **fields), admission=aggregate)
                    individual.append(result.admission)
                except views.ViewError as error:
                    individual.append(error.admission)
        first, refused, last = individual
        self.assertEqual(first, last)
        self.assertEqual((first['game_refused'], refused['game_refused'], last['game_refused']), (0, 1, 0))
        self.assertEqual(first['censor:label_undecodable:p1'], 1)
        for ledger in individual+[aggregate]:
            self.assertEqual(ledger['decision_attempted'], ledger['decision_retained']+ledger['decision_discarded'])
        expected = {}
        for ledger in individual: views.merge_admission(expected, ledger)
        self.assertEqual(aggregate, expected)
        self.assertEqual(aggregate['game_attempted'], 3)
        self.assertEqual(aggregate['game_refused'], 1)
        self.assertEqual(aggregate['decision_encoded'], 2)
        self.assertEqual(aggregate['encoded_rows_discarded'], 0)
        self.assertNotIn('rejection_cause', aggregate)
        self.assertNotIn('decision_count_known', aggregate)


class RetrospectiveTeamTests(unittest.TestCase):
    def setUp(self):
        self.tables = fixtures.TeamTests().tables()
        self.prefix = ['|start', '|switch|p1a: Gengar|Gengar, L80|230/230',
            '|switch|p2a: Snorlax|Snorlax, L80|230/230', '|turn|1']

    def teams(self, log):
        facts, lead = human.facts(log)
        return {seat: human.draw_team(self.tables, facts[seat], lead[seat], random.Random(17))
                for seat in ('p1', 'p2')}

    def test_own_suffix_can_condition_own_team_but_never_peer_team(self):
        a = self.teams(self.prefix+['|move|p1a: Gengar|Thunderbolt|p2a: Snorlax'])
        b = self.teams(self.prefix+['|move|p1a: Gengar|Hidden Power Fire|p2a: Snorlax'])
        self.assertNotEqual(a['p1'], b['p1'])
        self.assertEqual(a['p2'], b['p2'])
        # Once the excepted team is fixed, later revealed moves are not read by
        # request reconstruction. Their only permitted path is through that team.
        for team in (a['p1'], b['p1']):
            first = views.human_request(self.tables, team, self.prefix, 'p1', 'move')
            again = views.human_request(self.tables, copy.deepcopy(team), self.prefix, 'p1', 'move')
            self.assertEqual(first, again)

    def test_future_bench_revelation_leaves_other_seat_team_unchanged(self):
        base = self.teams(self.prefix)
        changed = self.teams(self.prefix+['|switch|p1a: Jynx|Jynx, L80, F|230/230'])
        self.assertNotEqual(base['p1'], changed['p1'])
        self.assertEqual(base['p2'], changed['p2'])


@requires_showdown()
class RealEncoderSuffixTests(unittest.TestCase):
    """Real source, request builder, parser, law fold and 29-token encoder."""
    @classmethod
    def setUpClass(cls):
        import os
        import shutil
        import jax
        from gpu_engine import v4_encoder, public_belief, private_team
        from pokezero import v5_contract
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.v5_model import V5ModelConfig
        jax.config.update('jax_enable_x64', False)
        jax.config.update('jax_default_matmul_precision', 'highest')
        node = os.environ.get('POKEZERO_NODE_BINARY') or shutil.which('node')
        if node is None:
            raise unittest.SkipTest('needs node for the real source fixture')
        cls.tables = human.Tables(showdown_root(), node)
        vocabulary = gen3_category_vocabulary(showdown_root(), include_turn_merged=True, include_feature_pack_v4=True)
        catalog = v4_encoder.compile_encoder(public_belief.compile_source(cls.tables.source), cls.tables.dex,
            vocabulary, checkpoint_sha256='a'*64, feature_masks=ActorContract.champion().encoder_masks())
        census = v5_contract.source_variant_census(cls.tables.source)
        labels = v5_contract.LabelVocabulary(census['source_rows_sha256'], tuple(catalog.moves.names[1:]), census['species_variants'])
        category = np.asarray(private_team.vocabulary_binding(vocabulary), dtype='>u4').tobytes().hex()
        config = V5ModelConfig(vocabulary.size, category, labels, width=8, layers=1, attention_heads=2,
            expert_width=8, value_hidden=(8, 8))
        cls.factory = views.Factory(source=cls.tables.source, dex=cls.tables.dex, vocabulary=vocabulary,
            config=config, checkpoint_sha256='a'*64)
        cls.prefix = ['|gametype|singles', '|player|p1|one', '|player|p2|two', '|gen|3',
            '|tier|[Gen 3] Random Battle', '|start', '|switch|p1a: Gengar|Gengar, L80|230/230',
            '|switch|p2a: Snorlax|Snorlax, L80|300/300', '|turn|1']

    def run_rows(self, suffix):
        admission = {}
        row = dict(log='\n'.join(self.prefix+suffix), id='suffix-fixture', index=1, vintage='strict', rating=0)
        rows = views.human_rows(self.tables, self.factory, row, admission=admission)
        return {(r['seat'], r['turn'], r['kind']):r for r in rows}, admission

    def assert_observation_equal(self, a, b):
        self.assertEqual(set(a), set(b))
        for key in a:
            self.assertEqual(a[key].dtype, b[key].dtype)
            self.assertEqual(a[key].shape, b[key].shape)
            self.assertEqual(a[key].tobytes(), b[key].tobytes(), key)

    def test_static_dex_trapping_catalog_is_gen3_format_source(self):
        dex = self.tables.dex
        self.assertEqual(set(dex.species_info('dugtrio').abilities), {'arenatrap','sandveil'})
        self.assertIn('arenatrap',dex.species_info('dugtrio').maybe_trap_abilities)
        self.assertEqual(dex.species_info('magneton').maybe_trap_abilities, ())
        self.assertEqual(dex.type_chart['ghost'].get('trapped',0),0)

    def test_struggle_versus_censored_suffix_has_identical_real_observation(self):
        a, counts = self.run_rows(['|move|p1a: Gengar|Struggle|p2a: Snorlax'])
        b, _ = self.run_rows(['|cant|p1a: Gengar|par'])
        self.assert_observation_equal(a[(0,1,0)]['obs'], b[(0,1,0)]['obs'])
        self.assertEqual(a[(0,1,0)]['label'], -1)
        self.assertEqual(a[(0,1,0)]['censor'], human.CENSORS.index('label_undecodable'))
        self.assertEqual(counts['censor:label_undecodable'], 1)
        self.assertEqual(counts['decision_attempted'], counts['decision_encoded'])
        self.assertNotEqual(a[(0,1,0)]['decision'], a[(1,1,0)]['decision'])
        self.assertEqual(a[(0,1,0)]['locked'], b[(0,1,0)]['locked'])
        self.assert_observation_equal(a[(1,1,0)]['obs'], b[(1,1,0)]['obs'])

    def test_real_encoder_struggle_request_keeps_switch_choices(self):
        facts, lead = human.facts(self.prefix)
        team = human.draw_team(self.tables, facts['p1'], lead['p1'], random.Random(7))
        prefix = list(self.prefix)
        for move in team[0]['moves']:
            entry = self.tables.rw.fresh_move_entry(self.tables.dex, move)
            prefix += [f'|move|p1a: Gengar|{entry["move"]}|p2a: Snorlax'] * entry['maxpp']
        prefix += ['|turn|2']
        req = views.human_request(self.tables, team, prefix, 'p1', 'move')
        self.assertEqual(req['active'][0]['moves'], [human.STRUGGLE])
        obs = self.factory.session('p1', 'exhausted').encode(prefix, req)
        self.assertTrue(obs['legal_action_mask'][0])
        self.assertFalse(obs['legal_action_mask'][1:4].any())
        self.assertTrue(obs['legal_action_mask'][4:].any())
        self.assertEqual(views.decode_choice(human.choice(req, 'move struggle'), obs), 0)
        switch = 'switch ' + team[1]['species']
        self.assertGreaterEqual(views.decode_choice(human.choice(req, switch), obs), 4)

    def test_future_move_uses_cannot_change_current_legal_set_or_pp(self):
        # Facts are identical (one move family revealed), but a mistakenly
        # full-log request would exhaust that move and alter the current input.
        move = '|move|p1a: Gengar|Thunderbolt|p2a: Snorlax'
        a, _ = self.run_rows([move])
        b, _ = self.run_rows([move] * 24)
        self.assert_observation_equal(a[(0,1,0)]['obs'], b[(0,1,0)]['obs'])
        self.assertEqual(a[(0,1,0)]['label'], b[(0,1,0)]['label'])
        self.assert_observation_equal(a[(1,1,0)]['obs'], b[(1,1,0)]['obs'])

    def test_future_own_bench_reveal_cannot_change_peer_observation(self):
        a, _ = self.run_rows(['|cant|p1a: Gengar|par'])
        b, _ = self.run_rows(['|cant|p1a: Gengar|par',
            '|switch|p1a: Jynx|Jynx, L80, F|230/230'])
        self.assert_observation_equal(a[(1,1,0)]['obs'], b[(1,1,0)]['obs'])

    def test_private_pin_and_host_likelihood_cannot_change_public_root(self):
        import jax.numpy as j
        facts, lead = human.facts(self.prefix)
        team = human.draw_team(self.tables, facts['p1'], lead['p1'], random.Random(7))
        req = views.human_request(self.tables, team, self.prefix, 'p1', 'move')
        session = self.factory.session('p1', 'private-state')
        before = session.encode(self.prefix, req)
        adapter = session.adapter
        beliefs = adapter.state.beliefs
        adapter.state = adapter.state._replace(beliefs=beliefs._replace(
            pin=j.zeros_like(beliefs.pin), pin_active=j.ones_like(beliefs.pin_active)))
        # Inject valid nonzero likelihoods into the actual adapter's cached host
        # inputs, not a mock of the public-boundary implementation.
        from gpu_engine.set_posterior_features import compile_law_inputs
        public = views.peer_law_inputs(adapter, self.factory.tail, 0)
        private = adapter.law_fold(0).state(adapter.law_history(req))
        for row in private['rows'].values():
            row['loglik'] = [-1000*i for i in range(len(row['loglik']))]
        adapter.last_law_state = private
        adapter.last_law_inputs = compile_law_inputs(private, self.factory.catalog, adapter.state, owner=0, law=3)
        self.assertFalse(np.array_equal(np.asarray(public.weights), np.asarray(adapter.last_law_inputs.weights)))
        after = session.encode(self.prefix, req)
        self.assert_observation_equal(before, after)

    def test_real_transform_attribution_and_seat_requests(self):
        from gpu_engine import v5_reply_prefix as rules
        start = self.prefix + ['|switch|p1a: Ditto|Ditto, L80|200/200',
            '|move|p2a: Snorlax|Body Slam|p1a: Ditto', '|turn|2',
            '|move|p1a: Ditto|Transform|p2a: Snorlax', '|-transform|p1a: Ditto|p2a: Snorlax',
            '|turn|3']
        logs = [start + [copied, '|turn|4', '|switch|p1a: Gengar|Gengar, L80|230/230',
            '|turn|5', '|move|p1a: Gengar|Thunderbolt|p2a: Snorlax'] for copied in (
                '|move|p1a: Ditto|Body Slam|p2a: Snorlax',
                '|move|p1a: Ditto|Ice Beam|p2a: Snorlax')]
        decisions, outputs = [], []
        for log in logs:
            row = dict(id='transform-source-fixture', index=1, vintage='strict', log='\n'.join(log))
            ds = views.human_decisions(self.tables, row)
            self.assertEqual(ds.admission.get('seat_team_unmatched', 0), 0)
            decisions.append({(d['seat'], d['turn'], d['kind']):d for d in ds})
            outputs.append({(r['seat'], r['turn']):r for r in views.human_rows(self.tables, self.factory, row)})
        for turn in (1, 5):
            a, b = (d[('p1', turn, 'move')] for d in decisions)
            self.assertEqual(a['causes'], ()); self.assertEqual(a['request'], b['request'])
        for side in (0, 1):
            self.assert_observation_equal(outputs[0][(side, 1)]['obs'], outputs[1][(side, 1)]['obs'])
        for ds in decisions:
            self.assertEqual(ds[('p1', 3, 'move')]['causes'], ('active_transformed',))
        # Vary this decision's action itself, not a request helper's unused argument.
        for action in ('|move|p1a: Ditto|Body Slam|p2a: Snorlax',
                       '|switch|p1a: Gengar|Gengar, L80|230/230'):
            row = dict(id='transform-label-fixture', index=1, vintage='strict', log='\n'.join(start+[action]))
            mine = next(d for d in views.human_decisions(self.tables, row) if d['seat'] == 'p1' and d['turn'] == 3)
            self.assertEqual(mine['causes'], ('active_transformed',))
        facts, _ = human.facts(rules.original_team_lines(logs[0]))
        self.assertEqual(facts['p1']['Ditto']['moves'], ['transform'])

    def test_real_trace_suffix_preserves_original_draw_and_running_ability(self):
        from gpu_engine import v5_reply_prefix as rules
        opening = self.prefix + ['|cant|p1a: Gengar|par',
            '|switch|p1a: Porygon2|Porygon2, L80|200/200',
            '|switch|p2a: Ninjask|Ninjask, L80|200/200',
            '|-ability|p1a: Porygon2|Speed Boost|Trace|[from] ability: Trace|[of] p2a: Ninjask',
            '|turn|2']
        logs = [opening + tail for tail in (
            ['|cant|p1a: Porygon2|par'],
            ['|cant|p1a: Porygon2|par', '|-ability|p1a: Porygon2|Speed Boost|boost'])]
        decisions, rows = [], []
        for log in logs:
            row = dict(id='trace-source-fixture', index=1, vintage='strict', log='\n'.join(log))
            result = views.human_decisions(self.tables, row)
            self.assertEqual(result.admission.get('seat_team_unmatched', 0), 0)
            decisions.append({(d['seat'], d['turn'], d['kind']): d for d in result})
            rows.append({(r['seat'], r['turn'], r['kind']): r for r in views.human_rows(self.tables, self.factory, row)})
            facts, lead = human.facts(rules.original_team_lines(log))
            self.assertEqual(facts['p1']['Porygon2']['ability'], 'trace')
            self.assertIsNotNone(human.draw_team(self.tables, facts['p1'], lead['p1'], random.Random(4)))
        for seat in ('p1', 'p2'):
            a, b = (ds[(seat, 1, 'move')] for ds in decisions)
            self.assertEqual(a['request'], b['request'])
            side = int(seat[1])-1
            self.assert_observation_equal(rows[0][(side, 1, 0)]['obs'], rows[1][(side, 1, 0)]['obs'])
        req = decisions[1][('p1', 2, 'move')]['request']
        own = next(m for m in req['side']['pokemon'] if m['active'])
        self.assertEqual((own['ability'], own['baseAbility']), ('speedboost', 'trace'))
        # Independent authoritative packet differs from inherited construction
        # precisely in the current (not original) own ability. Compare real tokens.
        facts, lead = human.facts(rules.original_team_lines(logs[1]))
        seed = int(__import__('hashlib').sha256(b'trace-source-fixture:p1:0').hexdigest()[:16], 16)
        team = human.draw_team(self.tables, facts['p1'], lead['p1'], random.Random(seed))
        expected = human.request(self.tables, team, opening, 'p1', 'move', struggle=False)
        next(m for m in expected['side']['pokemon'] if m['active'])['ability'] = 'speedboost'
        actual_obs = self.factory.session('p1', 'trace-actual').encode(opening, req)
        expected_obs = self.factory.session('p1', 'trace-authoritative').encode(opening, expected)
        self.assert_observation_equal(actual_obs, expected_obs)
        back = opening + ['|switch|p1a: Gengar|Gengar, L80|230/230',
            '|switch|p1a: Porygon2|Porygon2, L80|200/200', '|turn|3']
        restored = views.human_request(self.tables, team, back, 'p1', 'move')
        self.assertEqual(next(m for m in restored['side']['pokemon'] if m['active'])['ability'], 'trace')

    def test_unsupported_seat_does_not_change_supported_real_session(self):
        from unittest.mock import patch
        suffix = ['|move|p1a: Gengar|Thunderbolt|p2a: Snorlax',
                  '|move|p2a: Snorlax|Body Slam|p1a: Gengar']
        baseline, _ = self.run_rows(suffix)
        real_draw = human.draw_team
        def one_seat(tables, facts, lead, rng):
            return None if lead == 'Gengar' else real_draw(tables, facts, lead, rng)
        with patch.object(human, 'draw_team', side_effect=one_seat):
            retained, counts = self.run_rows(suffix)
        self.assertEqual(set(retained), {(1, 1, 0)})
        self.assert_observation_equal(retained[(1, 1, 0)]['obs'], baseline[(1, 1, 0)]['obs'])
        self.assertEqual(counts['censor:seat_team_unmatched:p1'], 1)

    def test_unknown_metadata_is_rejected_by_real_parser(self):
        # Not a projection-helper assertion: the session must really refuse it.
        facts, lead = human.facts(self.prefix)
        team = human.draw_team(self.tables, facts['p1'], lead['p1'], random.Random(7))
        req = views.human_request(self.tables, team, self.prefix, 'p1', 'move')
        bad = self.prefix+['|-unrecognized-private-evidence|p1a: Gengar|1']
        with self.assertRaises(views.ViewError):
            self.factory.session('p1', 'bad').encode(bad, req)


if __name__ == '__main__':
    unittest.main()
