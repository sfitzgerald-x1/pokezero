"""Per-request search modes of the live depth-N search on the fake engine (LiveSearchTests' harness): depth 1 vs 2 and the reply
model (O: the evaluator's own root_peer_logits; a hosted reply archive: br_fp), each request's own, on one search.

- DepthNPricer.price(depth=1) is the depth-2 call's turn 1 alone: the same P1 program (nothing compiled), bitwise the same t1
  fields, no ply below; its refusal summary refuses no cell a deeper pricer alone would; the depth-N backups refuse it;
- a search without modes is unchanged (keys, decisions) and refuses a request naming a mode;
- with modes, every (depth, reply) a request names plays exactly what the matching single-mode computation plays: (2, O) the plain
  search, (2, H) the --reply-archive search, (1, O) averaging on the depth-2 frame's backup_depth1 prices, (1, H) the same after
  the reply model's substitution; a mixed batch prices each depth in its own call, answers in order;
- configuration and request validation; warmup runs every non-default mode and refuses READY when one never completes; prepare
  workers refuse modes.
These hold the rule before reply_scope (the reply model at the root only): the searches here serve reply_scope 'root', which
must reproduce it exactly. The tree scope's own tests: tests/test_gpu_engine_depthn_reply_scope.py.
"""
from collections import namedtuple
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import constructor_worlds as cw, depthn_backups as backups, depthn_live_search as live, search_hedge as hedge
from pokezero import v5_gumbel as original
from tests import test_gpu_engine_constructor_worlds as CW
from tests import test_gpu_engine_depthn_live_search as L   # its harness; a module alias, so its TestCases are not collected here
from tests.test_gpu_engine_depthn_live_search import KEYS, PARAMS, Codex, request

MODE_KEYS = KEYS | {'reply_prior', 'search_depth', 'reply_model'}
SERVED = dict(archive_sha256='d' * 64, checkpoint_sha256='7' * 64, view='b')
T1 = ('pre', 'root_peer_requested', 'root_peer_legal', 'root_peer_logits', 't1_status', 't1_value', 't1_error', 't1_own_requested',
      't1_own_legal', 't1_own_logits', 't1_peer_requested', 't1_peer_legal', 't1_peer_logits')


class Harness:
    setUpClass = classmethod(L.LiveSearchTests.setUpClass.__func__);make_pricers = classmethod(L.LiveSearchTests.make_pricers.__func__)
    setUp, search, outcome, run_batch = L.LiveSearchTests.setUp, L.LiveSearchTests.search, L.LiveSearchTests.outcome, L.LiveSearchTests.run_batch

    def negated(self):
        """A reply model unlike the evaluator (its logits negated), so br_fp moves some roots."""
        Out = namedtuple('Out', 'policy_logits');champion = self.evaluator
        class Negated:
            identity = ('champion', 'cd' * 32, 'bfloat16')
            meta = champion.meta
            def __call__(self, params, inputs):return Out(-champion(params, inputs).policy_logits)
        return Negated()

    def reply(self):
        from gpu_engine.depthn_reply_prior import ReplyPrior
        return ReplyPrior(self.executor, self.negated(), PARAMS[0], identity=SERVED)

    def modes(self, **kw):
        kw.setdefault('depths', (1, 2));kw.setdefault('replies', dict(H=self.reply()));kw.setdefault('reply_scope', 'root')
        return self.search(**kw)

    def direct(self, reqs, outcomes, bucket):
        """The requests' roots through constructor_worlds on `bucket`'s pricer: (made, depth-2 frame)."""
        constructor = self.cw.constructor(8);pricer = self.pricers[8][bucket]
        with Codex(outcomes):prepared = cw.prepare_roots(constructor, [{k: r[k] for k in live.PROTOCOL_KEYS} for r in reqs])
        made = cw.build(constructor, prepared, pricer, PARAMS, binding=self.cw.binding, recipe=self.cw.recipe, only_complete=True)
        frame, _ = cw.price(pricer, made, self.cw.binding, self.cw.recipe, PARAMS)
        return made, frame, pricer


class PricerDepthOneTests(Harness, unittest.TestCase):
    def test_depth_one_is_the_depth_two_calls_turn_one_alone(self):
        reqs = [request(f'p{i}', 0, stream=200 + i) for i in range(3)];outcomes = {(f'p{i}', 0): self.outcome(i) for i in range(3)}
        made, frame2, pricer = self.direct(reqs, outcomes, 4)
        programs = set(pricer.programs)
        frame1 = pricer.price(made.requests, self.cw.binding, self.cw.recipe, PARAMS, worlds=made.worlds, depth=1)
        self.assertEqual(pricer.compiles, ());self.assertEqual(set(pricer.programs), programs)   # P1 reused: nothing compiled
        self.assertEqual((frame1.depth, frame1.k_own, frame1.k_opp, frame1.nodes), (1, (), (), ()))
        self.assertEqual((frame1.timing['depth'], frame1.timing['plies'], frame1.timing['k_own']), (1, (), ()))
        self.assertEqual(frame1.leaf_status.shape[2], 0)
        for name in T1:
            np.testing.assert_array_equal(getattr(frame1, name), getattr(frame2, name), err_msg=name)
        for root in made.roots:
            for r in root.get('rows', ()):
                self.assertEqual(backups.backup_depth1(frame1, r), backups.backup_depth1(frame2, r))
                with self.assertRaisesRegex(ValueError, 'depth-1 frame'):backups.backup_learner_max_fast(frame1, r)
                with self.assertRaisesRegex(ValueError, 'depth-1 frame'):backups.backup(frame1, r)
        self.assertEqual([x['cause'] for x in backups.refusal_summary(frame1)['roots']],
                         [x['cause'] if x['cause'] in backups.DEPTH1_CAUSES else None for x in backups.refusal_summary(frame2)['roots']])
        for one, two in zip(frame1.world_reports, frame2.world_reports):   # a world complete at depth 2 is complete at depth 1, no ply below
            for a, b in zip(one, two):
                if b['status'] == 'COMPLETE':self.assertEqual((a['status'], a['ply_required'], a['ply_unknown']), ('COMPLETE', {}, {}))
        with self.assertRaisesRegex(ValueError, 'price depth 1 or'):
            pricer.price(made.requests, self.cw.binding, self.cw.recipe, PARAMS, worlds=made.worlds, depth=3)
        empty = pricer.price((), self.cw.binding, self.cw.recipe, PARAMS, depth=1)
        self.assertEqual((empty.depth, empty.t1_status.shape[0]), (1, 0))

    def test_a_cell_only_a_deeper_pricer_refuses_prices_at_depth_one(self):
        reqs = [request('q0', 0, stream=210)];outcomes = {('q0', 0): self.outcome(0)}
        made, frame2, pricer = self.direct(reqs, outcomes, 1)
        frame1 = pricer.price(made.requests, self.cw.binding, self.cw.recipe, PARAMS, worlds=made.worlds, depth=1)
        a, r = map(int, np.argwhere(np.asarray(frame1.t1_status[0, 0]) == 2)[0])
        def coded(frame):
            status, error = np.array(frame.t1_status), np.array(frame.t1_error)
            status[0, 0, a, r] = 3;error[0, 0, a, r] = 5   # PEER_VIEW_ERROR: set after D3 priced the cell
            return replace(frame, t1_status=status, t1_error=error)
        self.assertEqual(backups.refusal_summary(coded(frame2))['roots'][0]['cause'], 'turn1_depth2_only')
        self.assertIsNone(backups.refusal_summary(coded(frame1))['roots'][0]['cause'])
        self.assertIsNotNone(backups.depth1_world(coded(frame1), 0, 0).joint_values[a][r])


class ModeTests(Harness, unittest.TestCase):
    def test_a_search_without_modes_is_unchanged_and_refuses_a_mode(self):
        s = self.search();self.assertIsNone(s.modes)
        rows, _ = self.run_batch(s, [request('n0', 0, stream=300), request('n1', 0, stream=301, search_depth=1)],
                                 {('n0', 0): self.outcome(0), ('n1', 0): self.outcome(1)})
        self.assertEqual(set(rows[0]), KEYS);self.assertEqual(rows[0]['status'], 'COMPLETE')
        self.assertEqual((rows[1]['cause'], rows[1]['refusal']), ('bad_request', 'MODE_NOT_SERVED: this server serves no per-request modes'))

    def test_each_mode_plays_its_single_mode_computation(self):
        outcome = {('m', 0): self.outcome(2)}
        def one(search, **mode):
            rows, _ = self.run_batch(search, [request('m', 0, stream=310, **mode)], outcome)
            return rows[0]
        plain = one(self.search());legacy = one(self.search(reply=self.reply(), reply_scope='root'))
        made, frame, _ = self.direct([request('m', 0, stream=310)], outcome, 1);root = made.roots[0]
        depth1 = [backups.backup_depth1(frame, r) for r in root['rows']]
        want1 = live.decide(depth1, root['root_logits'], root['root_legal'])
        flat = [w for pair in depth1 for w in pair]
        negated = [original.WorldPrices(w.opponent_requested, w.opponent_legal, tuple(-x for x in w.opponent_logits) if w.opponent_requested
                   else w.opponent_logits, w.joint_values) for w in flat]
        want1h = hedge.averaging(negated, root['root_legal'])
        for mode, expect in ((dict(), plain), (dict(search_depth=2, reply_model='O'), plain), (dict(reply_model='H'), legacy),
                             (dict(search_depth=1), want1), (dict(search_depth=1, reply_model='H'), None)):
            with self.subTest(mode=mode):
                row = one(self.modes(), **mode)
                self.assertEqual(set(row), MODE_KEYS);self.assertEqual(row['status'], 'COMPLETE')
                depth, name = mode.get('search_depth', 2), mode.get('reply_model', 'O')
                self.assertEqual((row['search_depth'], row['reply_model'], row['pricer']['depth']), (depth, name, depth))
                if name == 'O':self.assertIsNone(row['reply_prior'])
                else:self.assertEqual({k: row['reply_prior'][f'reply_{k}'] for k in SERVED}, SERVED)
                if expect is None:   # (1, H): averaging on the depth-1 worlds after the reply model's substitution
                    self.assertEqual((row['action_index'], row['q_values']), (hedge.top_action(want1h.strategy), list(want1h.q)))
                    self.assertEqual((row['reply_prior']['champion_action_index'], row['reply_prior']['champion_q_values']),
                                     (want1['action_index'], want1['q_values']))
                else:
                    self.assertEqual((row['action_index'], row['q_values']), (expect['action_index'], expect['q_values']))
                    if depth == 2:
                        self.assertEqual((row['completed_q'], row['root_value'], row['effect_guard']),
                                         (expect['completed_q'], expect['root_value'], expect['effect_guard']))
                        if name == 'H':
                            timeless = lambda r:{k: v for k, v in r.items() if k != 'seconds'}
                            self.assertEqual(timeless(row['reply_prior']), timeless(expect['reply_prior']))
        self.assertNotEqual(want1['q_values'], plain['q_values'], 'depth 1 should price differently from depth 2 here')

    def test_a_mixed_batch_prices_each_depth_in_its_own_call(self):
        s = self.modes();calls = [];real = s._price
        def recording(gated, bucket, depth=2, **kw):calls.append((len(gated), depth));return real(gated, bucket, depth=depth, **kw)
        reqs = [request('x0', 0, stream=320), request('x1', 0, stream=321, search_depth=1, reply_model='H'),
                request('x2', 0, stream=322, reply_model='H'), request('x3', 0, stream=323, search_depth=1)]
        with patch.object(s, '_price', recording):
            rows, _ = self.run_batch(s, reqs, {(f'x{i}', 0): self.outcome(i) for i in range(4)})
        self.assertEqual(calls, [(2, 2), (2, 1)])   # one price call per depth, in order of first appearance
        self.assertEqual([r['request_id'] for r in rows], [r['request_id'] for r in reqs])
        self.assertEqual([(r['search_depth'], r['reply_model']) for r in rows], [(2, 'O'), (1, 'H'), (2, 'H'), (1, 'O')])
        self.assertEqual([r['batch_size'] for r in rows], [4] * 4)
        self.assertEqual({r['bucket'] for r in rows}, {2})
        for row, req in zip(rows, reqs):   # the same request alone, on the same bucket, plays the same
            with Codex({(req['battle_id'], 0): self.outcome(int(req['battle_id'][1]))}):alone = self.modes()._batch([req], bucket=2)
            self.assertEqual((row['status'], row['action_index'], row['q_values']), (alone[0]['status'], alone[0]['action_index'], alone[0]['q_values']))

    def test_requests_and_configuration_are_checked(self):
        s = self.modes()
        self.assertEqual(s.modes['depths'], [1, 2]);self.assertEqual(s.modes['reply_models'], ['O', 'H'])
        self.assertEqual((s.modes['default_depth'], s.modes['default_reply']), (2, 'O'));self.assertIsNone(s.reply)
        self.assertEqual(s.modes['replies']['H'], dict(SERVED, views='eager'))
        for mode, problem in ((dict(search_depth=3), 'MODE_NOT_SERVED: search_depth 3'), (dict(reply_model='X'), "MODE_NOT_SERVED: reply_model 'X'"),
                              (dict(search_depth='1'), 'MALFORMED_REQUEST: search_depth'), (dict(search_depth=True), 'MALFORMED_REQUEST: search_depth'),
                              (dict(reply_model=5), 'MALFORMED_REQUEST: reply_model')):
            with self.subTest(mode=mode):
                row, refusal = s._admit(request('v', 0, **mode), 1)
                self.assertTrue(refusal.startswith(problem), refusal)
        held = self.modes()   # one mode per constructor session (battle, owner, stream): a second mode there is refused
        self.assertIsNone(held._admit(request('c', 0, stream=5), 1)[1]);self.assertIsNone(held._admit(request('c', 1, stream=5), 1)[1])
        self.assertTrue(held._admit(request('c', 1, stream=5, search_depth=1), 1)[1].startswith('MODE_SESSION_CONFLICT'))
        self.assertIsNone(held._admit(request('c', 1, stream=6, search_depth=1), 1)[1])   # its own stream
        held.reset_sessions();self.assertIsNone(held._admit(request('c', 1, stream=5, search_depth=1), 1)[1])
        two = self.modes(depths=(2,), replies=dict(H=self.reply()), default_reply='H')
        self.assertIs(two.reply, two.replies['H']);self.assertEqual(two._admit(request('v', 0, search_depth=1), 1)[1][:15], 'MODE_NOT_SERVED')
        self.assertIsNone(self.search(depths=(1, 2)).replies.get('H'))   # depths alone: O is the only reply model
        for bad in (dict(depths=(1,)), dict(depths=(2, 3)), dict(depths=()), dict(depths=(1, 2), default_depth=3),
                    dict(depths=(1, 2), replies=dict(O=self.reply())), dict(depths=(1, 2), replies={'a b': self.reply()}),
                    dict(depths=(1, 2), replies=dict(H=object())), dict(depths=(1, 2), default_reply='H'),
                    dict(depths=(1, 2), reply=self.reply()), dict(default_reply='O', replies=dict(H=self.reply()), depths=(2,), default_depth=1)):
            with self.subTest(bad=sorted(bad)), self.assertRaises(ValueError):self.search(**bad)
        with self.assertRaisesRegex(ValueError, 'serial search only'):s.attach_pool(NS(workers=()))

    def test_warmup_runs_every_mode_and_refuses_one_that_never_completes(self):
        from gpu_engine.depthn_reply_prior import ReplyPrior
        outcomes = {('w0', 0): self.outcome(0), ('w1', 0): self.outcome(1)}
        with Codex(outcomes):s = self.modes();warm = s.warmup([request('w0', 0), request('w1', 0)])
        self.assertEqual(set(warm['modes']), set(s.modes) | {'passes', 'replies_seats_seconds'})
        self.assertEqual(set(warm['modes']['replies_seats_seconds']['H']), {0, 1})
        report = warm['modes']['passes']
        self.assertEqual(set(report), {'1-O', '1-H', '2-H'})   # every served mode but the default (2, O)
        self.assertTrue(all(r['complete'] >= 1 for r in report.values()))
        with Codex(outcomes), patch.object(ReplyPrior, 'apply', side_effect=RuntimeError('broken archive')), \
                self.assertRaisesRegex(RuntimeError, 'mode 1-H completed no saved request'):
            self.modes().warmup([request('w0', 0), request('w1', 0)])
        with Codex(outcomes), patch.object(ReplyPrior, 'warm', side_effect=RuntimeError('no compile')), \
                self.assertRaisesRegex(RuntimeError, "hosted reply model 'H' did not compile both seats"):
            self.modes().warmup([request('w0', 0), request('w1', 0)])


if __name__ == '__main__':
    unittest.main()
