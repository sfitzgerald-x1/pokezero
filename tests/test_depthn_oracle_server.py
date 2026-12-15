"""Synthetic CPU conformance for the live server, materializer and root reducer."""
from collections import namedtuple
from dataclasses import replace
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gpu_engine import depthn_live_search as live, phase_d_oracle as oracle
from gpu_engine import phase_d_protocol_world as pw, v5_public_world
from pokezero import determinization as det, v5_gumbel
from tests import test_depthn_world_range as ranges
from tests.test_depthn_oracle_contract import roster
from tests.test_gpu_engine_depthn_live_search import request


def server():
    s = live.DepthNLiveSearch.__new__(live.DepthNLiveSearch)
    s.rung, s.W, s.tree_commit, s.archive_sha256 = 'DN2W8', 8, 'tree', 'a' * 64
    s.pricer_identity, s.session_modes, s.max_requests = {}, {}, 8
    s.modes = dict(depths=[1, 2], default_depth=2, reply_models=['O', 'FP'], default_reply='FP')
    s.reply = NS(mode='jit', identity={}, apply=Mock(side_effect=AssertionError('unexpected reply forward')))
    s.replies, s.reply_completed = {'FP': s.reply}, 0
    s.clock, s.min_price_seconds = lambda: 3., 4.
    s.constructor = NS(catalog=NS(dex=None), metadata={'vocabulary': {'moves': ['', 'tackle', 'rest', 'hiddenpowerice']}},
                       allow_oracle=True)   # the server's --allow-oracle
    return s


def root_world(index, moves=(1, 2, 3, 0), order=(0, 1, 2, 3, 4, 5)):
    # The chosen peer is p2. Its physical slots can have a different encoder order in each world.
    sets = np.zeros((1, 2, 6, 4), dtype=int)
    sets[0, 1, 0] = moves
    field = np.zeros((1, 2, 6), dtype=int)
    state = NS(active=np.zeros((1, 2), dtype=int), moves=sets, recharge_counter=field.copy(), charge_move=field.copy(),
               species=np.asarray([[range(1, 7), range(1, 7)]]))
    return NS(index=index, state=state, public=NS(own_order=np.asarray([[range(6), order]])))


class OracleServer(unittest.TestCase):
    def test_mixed_wire_exact_echo_and_baseline_absence_on_refusal(self):
        s = server()
        action = dict(kind='switch', id='p2: Starmie', species='starmie')
        oracles = [None, dict(mode='M', action=action), dict(mode='T', team=roster()), dict(mode='MT', action=action, team=roster())]
        reqs = [request(f'b{i}', 0, **({'oracle': value} if value else {})) for i, value in enumerate(oracles)]
        rows = s.process_many(reqs)  # budget 3s below the synthetic server's 4s minimum
        for row, req in zip(rows, reqs):
            self.assertEqual(row['cause'], 'expired_in_queue')
            projected = live.protocol_request(req)
            if 'oracle' in req:
                self.assertEqual(row['oracle'], req['oracle'])
                self.assertEqual(projected['oracle'], req['oracle'])
            else:
                self.assertFalse(any('oracle' in k for k in row))
                self.assertEqual(set(projected), set(live.PROTOCOL_KEYS))
        invalid = dict(reqs[0], oracle=None)
        self.assertEqual(s.process_many([invalid])[0]['cause'], 'bad_request')
        bad, good = s.process_many([dict(reqs[0], request_id='same'), dict(reqs[1], request_id='same')])
        self.assertNotIn('oracle', bad)
        self.assertEqual(good['oracle'], reqs[1]['oracle'])
        self.assertTrue(all('duplicate' in r['refusal'] for r in (bad, good)))
        # Oracle modes are served at any depth, under any reply model (O: the evaluator's own root prior) and under the
        # --reply-below-root bank: these are admitted (and expire in the queue like the rest).
        for other in (dict(reqs[1], battle_id='unseen', reply_model='O'), dict(reqs[1], battle_id='shallow', search_depth=1)):
            admitted = s.process_many([other])[0]
            self.assertEqual((admitted['cause'], admitted['oracle']), ('expired_in_queue', reqs[1]['oracle']))
        s.child_opponent_actor = 1
        altered = s.process_many([dict(reqs[1], battle_id='different-continuation')])[0]
        self.assertEqual(altered['cause'], 'expired_in_queue')
        # ... but a tree scope is refused where the bank prices below the root, and a malformed scope is a bad request
        before = dict(s.session_modes)
        tree = s.process_many([dict(reqs[1], battle_id='tree-on-bank', reply_scope='tree')])[0]
        self.assertIn('MODE_NOT_SERVED', tree['refusal'])
        self.assertEqual(s.session_modes, before)
        for bad in ('leaf', 1, None):
            row = s.process_many([dict(reqs[1], battle_id='bad-scope', reply_scope=bad)])[0]
            self.assertEqual(row['cause'], 'bad_request');self.assertIn('reply_scope', row['refusal'])

    def test_oracle_requests_need_allow_oracle(self):
        """Without --allow-oracle (the constructor's allow_oracle off, the default) an oracle request is refused bad_request
        ORACLE_NOT_SERVED before any work and echoes no oracle; a request without one is admitted as before."""
        action = dict(kind='switch', id='p2: Starmie', species='starmie')
        oracle_request = request('b1', 0, oracle=dict(mode='M', action=action))
        for constructor in (dict(allow_oracle=False), {}):
            with self.subTest(constructor=constructor):
                s = server();s.constructor = NS(catalog=NS(dex=None), metadata={}, **constructor)
                refused, plain = s.process_many([oracle_request, request('b2', 0)])
                self.assertEqual(refused['cause'], 'bad_request');self.assertIn('ORACLE_NOT_SERVED', refused['refusal'])
                self.assertNotIn('oracle', refused)
                self.assertEqual(plain['cause'], 'expired_in_queue')   # admitted (then expires on the fixture's 3 s budget)
        allowed = server().process_many([oracle_request])[0]
        self.assertEqual((allowed['cause'], allowed['oracle']), ('expired_in_queue', oracle_request['oracle']))

    def test_distribution_overflow_is_bad_request_not_server_error(self):
        action = dict(kind='move', id='rest')
        for mode in ('D', 'P'):
            for weights in ([10**400], [1e308, 1e308], [-1.], [float('nan')], [float('inf')]):
                entries = [dict(action=dict(kind='move', id=name), p=p) for name, p in zip(('rest', 'tackle'), weights)]
                value = dict(mode=mode, distribution=entries, **({'action': action} if mode == 'D' else {}))
                with self.subTest(mode=mode, weights=weights):
                    row = server().process_many([request('bad-distribution', 0, oracle=value)])[0]
                    self.assertEqual(row['cause'], 'bad_request')
                    self.assertNotIn('oracle', row)
                    self.assertIn('FP_DISTRIBUTION_', row['refusal'])

    def test_the_server_flag_sets_allow_oracle(self):
        from scripts import depthn_live_server as S
        argv = ['--showdown-root', 's', '--node-binary', 'n', '--metadata', 'm', '--expected-metadata-sha256', 'a' * 64, '--vocabulary',
                'v', '--expected-vocabulary-sha256', 'b' * 64, '--port', '9000', '--warmup-requests', 'w.jsonl', '--champion-archive',
                'c.npz', '--champion-archive-sha256', 'c' * 64, '--champion-checkpoint-sha256', 'd' * 64]
        made = []
        with patch.dict(os.environ, {'JAX_DEFAULT_MATMUL_PRECISION': 'highest'}), \
                patch('gpu_engine.phase_d_protocol_constructor.load_inputs', return_value=('catalog', 'source', 'metadata', 'config')), \
                patch('gpu_engine.phase_d_protocol_constructor.ProtocolConstructor', side_effect=lambda **kw: made.append(kw)):
            from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
            for extra, want in (([], False), (['--allow-oracle'], True)):
                args = S.options(argv + extra)
                args.set_source = 'sets-24c80eef'
                args.mechanics_revision = ENGINE_MECHANICS_REVISION
                S.build_constructor(args)
                self.assertIs(made[-1]['allow_oracle'], want)
                S.worker_constructor({k: getattr(args, k) for k in S.CONSTRUCTOR_ARGUMENTS})   # a prepare worker's, from the same arguments
                self.assertEqual((len(made), made[-1]['allow_oracle']), (2 * (1 + want), want))

    def test_point_mass_changes_only_root_and_missing_identity_refuses_whole_decision(self):
        s = server()
        worlds = (root_world(0), root_world(1, moves=(2, 3, 1, 0)))
        legal = (True, True, True) + (False,) * 6
        # Rest appears in opponent lane 1 of the first world, lane 0 of the second.
        grid = tuple(tuple(.5 if (a, b) in ((0, 0), (1, 1)) else -.5 for b in range(9)) for a in range(9))
        prices = v5_gumbel.WorldPrices(True, legal, (0.,) * 9, grid)
        root = dict(request_id='r', status='PRICED', rows=[0], root_legal=(True, True) + (False,) * 7, root_logits=(0.,) * 9)
        req = dict(owner='p1', lines=[], oracle=dict(mode='M', action=dict(kind='move', id='rest')))
        batch = NS(worlds=NS(pairs=[worlds]))
        item = NS(made=NS(worlds=worlds), detached=NS(address=NS(owner=0)))
        def run():
            return s._decide_root(root, object(), batch, [dict(cause=None)], {'r': item}, {'r': req}, [], [], None, reply_name='FP')
        with patch.object(live.backups, 'backup_learner_max_fast', return_value=(prices, prices)) as backup, \
                patch.object(s, '_effect_guard', return_value={}) as guard:
            decision = run()
            self.assertEqual(decision['status'], 'COMPLETE')
            self.assertEqual(decision['reply_prior']['operator'], 'oracle_point_mass')
            self.assertEqual(tuple(decision['q_values'][:2]), (0., 0.))
            self.assertEqual(guard.call_args.kwargs['reply_legal'], [tuple(i == k for i in range(9)) for k in (1, 0)])
            self.assertEqual(backup.call_count, 1)
            # Losing one priced cell on the committed column refuses the root even when other columns have values.
            unknown = [list(row) for row in grid]
            unknown[0][1] = None
            backup.return_value = (replace(prices, joint_values=unknown), prices)
            self.assertEqual(run()['status'], 'REFUSED')
            s.reply.apply.assert_not_called()
            backup.return_value = (prices, prices)
            req['oracle'].update(mode='MT', team=roster())
            self.assertEqual(run()['q_values'], decision['q_values'])
            worlds[1].state.moves[0, 1, 0] = (1, 3, 0, 0)
            refusal = run()
            self.assertEqual(refusal['status'], 'REFUSED')
            self.assertIn('ORACLE_ACTION_UNAVAILABLE: world 1', refusal['refusal'])
            s.reply.apply.assert_not_called()
            self.assertEqual(prices.opponent_legal, legal)
            s.reply.apply.side_effect = lambda blocks, *args, **kwargs: (blocks, 0., None)
            req['oracle'] = dict(mode='T', team=roster())
            truth = run()
            del req['oracle']
            baseline = run()
            for result in (truth, baseline):
                self.assertEqual(result['reply_prior']['operator'], 'br_fp')
                self.assertEqual(result['status'], 'COMPLETE')
            self.assertEqual(baseline['q_values'], truth['q_values'])
            self.assertNotEqual(baseline['q_values'], decision['q_values'])
            self.assertEqual(s.reply.apply.call_count, 2)

    def test_switch_order_synthetic_moves_and_waiting_seat(self):
        worlds = (root_world(0), root_world(1, order=(0, 2, 5, 1, 3, 4)))
        rows = roster()
        vocab = dict(species=[''] + [oracle.species(m) for m in rows], moves=['', 'tackle', 'rest', 'hiddenpowerice'])
        grid = ((0.,) * 9,) * 9
        def resolve(action, *, team=None, mask=(True,) * 9, waiting=False):
            req = dict(owner='p1', lines=[], oracle=dict(action=action))
            if team: req['oracle']['team'] = team
            p = v5_gumbel.WorldPrices(not waiting, mask, (0.,) * 9, grid)
            return oracle.root_replies([(p, p)], worlds, req, vocab)[0]
        pick = lambda result: [p.opponent_legal.index(True) for p in result]
        self.assertEqual(pick(resolve(dict(kind='switch', id='p2: Starmie', species='starmie'), team=rows)), [4, 6])
        self.assertEqual(pick(resolve(dict(kind='move', id='hiddenpower'))), [2, 2])
        for w in worlds: w.state.charge_move[0, 1, 0] = 2
        sole = (True,) + (False,) * 8
        self.assertEqual(pick(resolve(dict(kind='move', id='rest'), mask=sole)), [0, 0])
        for w in worlds: w.state.recharge_counter[0, 1, 0] = 1
        self.assertEqual(pick(resolve(dict(kind='move', id='recharge'), mask=sole)), [0, 0])
        for w in worlds:
            w.state.recharge_counter.fill(0)
            w.state.charge_move.fill(0)
        with patch.object(pw, '_oracle_struggling', return_value=np.ones((1, 2), bool)):
            self.assertEqual(pick(resolve(dict(kind='move', id='struggle'), mask=sole)), [0, 0])
        self.assertTrue(all(not p.opponent_requested for p in resolve(dict(kind='pass'), mask=(False,) * 9, waiting=True)))
        with self.assertRaisesRegex(ValueError, 'PASS_MISMATCH'):
            resolve(dict(kind='pass'))

    def test_choice_locked_materialization_is_redrawn_before_a_world_counts(self):
        from tests.test_phase_d_batch2_facts import ProductionTransport
        public, start, inputs, physical, world = ProductionTransport().fixture()
        public.context.battle_id = 'oracle-redraw'
        meta = inputs.metadata
        meta['vocabulary'].update(moves=('', 'tackle', 'rest'), items=('', 'choiceband'), types=('', 'normal', 'flying', 'steel', 'fire', 'ice'))
        meta['moves'].append(dict(pp=10))
        # Both packed starts and both physical states contain Rest. The first has Choice Band's Tackle lock.
        def packed_party(names):
            return ']'.join('|'.join([n, '', '', '', 'tackle,rest', '', '', '', '', '', '', '']) for n in names)
        start = replace(start, player_teams={'p1': packed_party('abcdef'), 'p2': packed_party('ghijkl')})
        unlocked = physical._replace(moves=physical.moves.at[0, 1, 0, 1].set(2),
                                     done=physical.done.at[0].set(False))
        locked = unlocked._replace(item=physical.item.at[0, 1, 0].set(1), choice_move=physical.choice_move.at[0, 1, 0].set(1))
        condition = oracle.DrawCondition('p2', dict(kind='move', id='rest'), 'g')
        self.assertTrue(condition.accepts(start))
        with patch.object(pw, '_gen3_randbat_belief_start_override_result', return_value=(start,None)), \
                patch.object(pw, 'battle_spec_from_payload', return_value=world), \
                patch.object(pw, 'map_spec', side_effect=[NS(state=s) for s in (locked, unlocked, unlocked)]) as mapper, \
                patch.object(pw.public_worlds, '_revealed', return_value=()), patch.object(pw, '_set_posteriors', return_value={}), \
                patch.object(pw.states, '_rebase', return_value=inputs.root.public):
            result = pw.world_range(public,inputs.root,start=0,stop=2,lines=inputs.lines,catalog=inputs.catalog,
                                    source=NS(original=inputs.source.original,binding_sha256='same'),metadata=meta,config=None,
                                    battle_id=public.context.battle_id,seed=17,count=2,condition=condition)
        self.assertTrue(all(w.state is not None for w in result.worlds), [w.refusals for w in result.worlds])
        checks = [next(c for c in w['checks'] if c['kind'] == 'ORACLE_ACTION_CONDITION') for w in result.mapper_diagnostics]
        self.assertEqual([(c['attempts'], c['first_match'], c['accepted'], c['legal_rejections']) for c in checks],
                         [(2,False,True,1),(1,True,True,0)])
        self.assertEqual([call.kwargs['seed'] for call in mapper.call_args_list],
                         [result.worlds[0].kernel_seed]*2 + [result.worlds[1].kernel_seed])

    def test_true_team_is_constant_across_partitioned_worlds_and_keys_still_vary(self):
        con, prepared = ranges.WorldRanges().fixture(count=32)
        truth = pw.TrueRoster(12345, roster())
        observed = []
        def materialize(public, start, *, prepared, seed, host_key, **kw):
            self.assertIs(prepared.truth, truth)
            observed.append((start, seed))
            return pw.ProtocolWorld(np.asarray([start]), np.asarray([seed]), ())
        prepared = replace(prepared, truth=truth)
        with patch.object(v5_public_world, 'materialize', side_effect=materialize), \
                patch.object(pw, '_gen3_randbat_belief_start_override_result', side_effect=AssertionError('sampled a true team')):
            left, right = (con.sample_range(prepared, a, b) for a, b in ((0, 11), (11, 32)))
            made = pw.assemble([right, left], count=32)
            different = roster()
            different[4]['moves'] = ['spore']
            other = con.sample_range(replace(prepared, truth=pw.TrueRoster(12345, different)), 0, 0)
            with self.assertRaisesRegex(ValueError, 'same root'):
                pw.assemble([other, left, right], count=32)
        game = pw.game_lines_sha256(prepared.lines)
        expected = [pw.world_seeds(prepared.public, prepared.root, game, con.seed, i) for i in range(32)]
        self.assertEqual(observed, [(12345, seed) for _, seed in expected])
        self.assertEqual(len({w.kernel_seed for w in made.worlds}), 32)
        self.assertEqual(made.seeds, tuple(seed for seed, _ in expected))

    def test_exact_private_roster_checks_the_unseen_bench_and_restores_hp(self):
        names = 'hp max_hp stats moves item ability base_ability active transformed status species level gender hidden_power_type hidden_power_power'.split()
        State = namedtuple('State', names)
        mon = np.full((1, 2, 6), 1, int)
        move = np.broadcast_to([1, 2, 0, 0], (1, 2, 6, 4)).copy()
        state = State(mon * 200, mon * 200, np.full((1, 2, 6, 6), 95), move, mon, mon, mon * 0,
                      np.zeros((1, 2), int), np.zeros((1, 2), bool), mon * 0,
                      np.asarray([[range(1, 7), range(1, 7)]]), mon * 80, mon * -1, mon, mon * 70)
        rows = roster()
        inputs = NS(truth=NS(team=rows), root=NS(view={'hp_percent': np.asarray([[60]])}),
                    metadata={'vocabulary': dict(moves=['', 'tackle', 'rest'], items=['', 'leftovers'], abilities=['', 'pressure'],
                                                 species=[''] + [oracle.species(r) for r in rows])})
        world = NS(party_species={'p2': [oracle.species(r) for r in rows]})
        exact = pw._exact_peer(state, inputs, world, 1, {0: 0})
        self.assertEqual(list(exact.hp[0, 1]), [120] + [200] * 5)
        self.assertEqual(list(exact.base_ability[0, 1]), [1] * 6)
        self.assertEqual(list(exact.gender[0, 1]), [0] * 6)
        self.assertEqual(list(state.hp[0, 1]), [200] * 6)
        for field, value, reason in (('level', 79, 'LEVEL'), ('gender', 2, 'GENDER'), ('species', 2, 'SPECIES')):
            altered = getattr(state, field).copy()
            altered[0, 1, 5] = value
            with self.assertRaisesRegex(ValueError, 'ORACLE_TEAM_' + reason + '_MISMATCH'):
                pw._exact_peer(state._replace(**{field:altered}), inputs, world, 1, {0:0})
        state.moves[0, 1, 5] = [2, 1, 0, 0]
        with self.assertRaisesRegex(ValueError, 'ORACLE_TEAM_MOVES_MISMATCH: zapdos'):
            pw._exact_peer(state, inputs, world, 1, {0: 0})
        state.moves[0, 1, 5] = [1, 2, 0, 0]
        inputs.metadata['vocabulary'].update(types=['', 'ice'], moves=['', 'tackle', 'rest', 'hiddenpower'])
        rows[5]['moves'] = ['tackle', 'hiddenpowerice70']
        state.moves[0, 1, 5] = [1, 3, 0, 0]
        self.assertEqual(pw._exact_peer(state, inputs, world, 1, {0:0}).hidden_power_power[0, 1, 5], 70)
        for wrong in ('hiddenpowerfire70', 'hiddenpowerice69'):
            rows[5]['moves'][1] = wrong
            with self.assertRaisesRegex(ValueError, 'ORACLE_TEAM_HIDDEN_POWER_MISMATCH'):
                pw._exact_peer(state, inputs, world, 1, {0:0})
        rows[5]['moves'][1] = 'hiddenpowerice70'
        rows[5]['details'] = 'Unown-V, L80'
        world.party_species['p2'][5] = 'Unown-V'
        names = inputs.metadata['vocabulary']['species']
        names[6] = 'Unown'  # The engine spec collapses this forme before materialization.
        with self.assertRaisesRegex(ValueError, 'NAMESPACE_UNAVAILABLE'):
            pw._exact_peer(state, inputs, world, 1, {0: 0})
        names.append('Unown-V')
        self.assertEqual(pw._exact_peer(state, inputs, world, 1, {0: 0}).species[0, 1, 5], 7)

    def test_switched_current_private_team_packs_the_same_start_as_the_truth_ladder(self):
        from tests import test_depthn_opponent_view_parity as ref
        from pokezero.dex import normalize_id
        source = ref.SOURCE
        known = ref.team_rows(ref.FP_TEAM)
        # The synthetic Zapdos has ambiguous Return80. Use a possible randbat with proven happiness.
        known[4]['moves'][1] = 'return102'
        rows = []
        for i, mon in enumerate(known):
            mon.update(item=normalize_id(mon['item']), ability=normalize_id(mon['ability']))
            level = det._level_from_details(mon['details'])
            spread = det._gen3_randbat_fixture_spread(mon, species=mon['species'], moves=tuple(mon['moves']),
                                                       item=mon['item'], level=level, set_source=source)
            maximum = det._computed_stats(det._base_stats_for_species(source, mon['species']), level=level, **spread)['hp']
            rows.append(dict(ident='p2: ' + mon['species'], details=mon['details'], stats=mon['stats'],
                             moves=mon['moves'], baseAbility=normalize_id(mon['ability']), active=i == 3,
                             item=normalize_id(mon['item']), condition=f'{maximum}/{maximum}'))
        rows[0], rows[3] = rows[3], rows[0]
        rows[0]['item'] = ''  # Skarmory really lost its initial item.
        public = ref.public_root(ref.team_rows(ref.OUR_TEAM))
        expected, _ = ref.P.true_start(public, known, ref.round0_request(known), source, 0)
        oracle.validate(dict(mode='T', team=rows), 'p1')
        lines = ('|switch|p2a: Snorlax|Snorlax, L80, M|100/100', '|switch|p2a: Skarmory|Skarmory, L79, F|100/100',
                 '|-enditem|p2a: Skarmory|Leftovers|[from] move: Knock Off')
        got = oracle.true_start(public, rows, ('snorlax', 'skarmory'), source, 0, lines)
        self.assertEqual(got, expected)
        rows[3]['stats'] = dict(rows[3]['stats'], atk=1)
        with self.assertRaisesRegex(ValueError, 'ORACLE_PEER_TEAM_UNAVAILABLE'):
            oracle.true_start(public, rows, ('snorlax', 'skarmory'), source, 0, lines)


if __name__ == '__main__':
    unittest.main()
