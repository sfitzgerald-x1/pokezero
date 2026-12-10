"""The live search's reply scope (gpu_engine.depthn_live_search's module docstring, Reply scope) on the fake engine.

- root reproduces the rule before the field: the fixture is tests/depthn_reply_scope_golden.py's scenarios on the commit
  before reply_scope (the reply-model searches and the M/T/MT oracle decisions), held to this commit's root scope;
- tree: the reply model prices every opponent decision of the tree. The pricer's opponent_prior substitutes its logits at
  every requested opponent decision below the root (own decisions keep the evaluator's), they drive the top-k selection (depth
  3) and the backups' weighting; a view error or an unusable prior refuses the cell (codes 5 and 6); under O, at depth 1, or
  with no reply model, tree is root exactly;
- the reply model's below-root program is keyed by its identity and chunk (the server's flags, AOT static term and header:
  tests/test_depthn_reply_scope_server.py).
"""
from dataclasses import replace
import json
from pathlib import Path
from typing import NamedTuple
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from gpu_engine import constructor_worlds as cw, depthn_backups as backups, depthn_live_search as live
from gpu_engine import device_depthn_pricer as dn
from gpu_engine.depthn_reply_prior import TREE_CHUNK, ReplyPrior
from tests import depthn_reply_scope_golden as G
from tests import test_depthn_search_modes as M   # its Harness; a module alias, so its TestCases are not collected here
from tests import test_gpu_engine_constructor_worlds as CW
from tests.test_gpu_engine_depthn_live_search import PARAMS, TREE, Codex, request

GOLDEN = Path(__file__).resolve().parent / 'fixtures' / 'depthn_reply_scope' / 'root_golden.json'


def timeless(reply):
    """A reply_prior record without its timing and its scope fields (scope, tree)."""
    return None if reply is None else {k: v for k, v in reply.items() if k not in ('seconds', 'scope', 'tree')}


def decided(row):
    return {k: row.get(k) for k in ('status', 'cause', 'refusal', 'action_index', 'q_values', 'completed_q', 'root_value', 'effect_guard')}


def close_worlds(test, got, want):
    """Two backed-up worlds equal up to float32 rounding (the fake model's forward in another batch position)."""
    for g, w in zip(got, want):
        test.assertEqual(g is None, w is None)
        if w is None:continue
        test.assertEqual((g.opponent_requested, g.opponent_legal), (w.opponent_requested, w.opponent_legal))
        np.testing.assert_allclose(g.opponent_logits, w.opponent_logits, rtol=1e-6, atol=1e-6)
        for a, b in zip(g.joint_values, w.joint_values):
            test.assertEqual([x is None for x in a], [x is None for x in b])
            np.testing.assert_allclose([x for x in a if x is not None], [x for x in b if x is not None], rtol=1e-6, atol=1e-6)


class RootGoldenTests(unittest.TestCase):
    """reply_scope root against the commit before the field (GOLDEN: the generator's run there; module docstring)."""
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(GOLDEN.read_text())
        cls.now = G.scenarios()

    def test_the_fixture_is_the_generators_run_before_the_field(self):
        self.assertEqual(set(self.golden), {'source_commit', 'generator', 'scenarios'})
        self.assertEqual(self.golden['generator'], 'tests/depthn_reply_scope_golden.py')
        self.assertEqual(set(self.golden['scenarios']), {'searches', 'oracle'})
        self.assertEqual(G.root_kw(), {'reply_scope': 'root'})   # this commit runs the scenarios under root explicitly

    def test_root_scope_reproduces_the_reply_model_searches_before_the_field(self):
        want = self.golden['scenarios']['searches']
        self.assertEqual(set(self.now['searches']), set(want))
        for name in want:
            with self.subTest(scenario=name):G.same(self, self.now['searches'][name], want[name], name)

    def test_m_t_and_mt_decide_as_before_the_field(self):
        want = self.golden['scenarios']['oracle']
        self.assertEqual(set(want), {'M', 'MT', 'T', 'none', 'M_unavailable'})
        for name in want:
            with self.subTest(oracle=name):G.same(self, self.now['oracle'][name], want[name], name)
        self.assertEqual(want['M_unavailable']['status'], 'REFUSED')
        self.assertEqual((want['M']['reply_prior']['operator'], want['T']['reply_prior']['operator']), ('oracle_point_mass', 'br_fp'))


class TreeScopeTests(M.Harness, unittest.TestCase):
    def tree_modes(self, **kw):
        kw.setdefault('depths', (1, 2));kw.setdefault('replies', dict(H=self.reply()))
        return self.search(**kw)

    def one(self, search, battle='m', i=2, **mode):
        rows, _ = self.run_batch(search, [request(battle, 0, stream=310, **mode)], {(battle, 0): self.outcome(i)})
        return rows[0]

    def test_the_scope_is_configured_and_requested(self):
        s = self.tree_modes();self.assertEqual((s.reply_scope, s.tree_chunk), ('tree', TREE_CHUNK))
        self.assertEqual(self.tree_modes(reply_scope='root', tree_chunk=64).reply_scope, 'root')
        for bad in (dict(reply_scope='leaf'), dict(reply_scope=None, tree_chunk=0), dict(tree_chunk=True)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):self.tree_modes(**bad)
        for value, problem in (('leaf', 'MALFORMED_REQUEST: reply_scope'), (1, 'MALFORMED_REQUEST: reply_scope')):
            row, refusal = s._admit(request('v', 0, reply_scope=value), 1)
            self.assertTrue(refusal.startswith(problem), refusal)
        self.assertIsNone(s._admit(request('v', 0, stream=7, reply_scope='root'), 1)[1])
        # a non-default scope is its own arm's mode: one constructor session serves one
        self.assertTrue(s._admit(request('v', 1, stream=7), 1)[1].startswith('MODE_SESSION_CONFLICT'))

    def test_under_o_and_at_depth_one_tree_is_root(self):
        for mode in (dict(search_depth=2, reply_model='O'), dict(search_depth=1, reply_model='H'), dict(search_depth=1, reply_model='O')):
            with self.subTest(**mode):
                s = self.tree_modes();tree = self.one(s, reply_scope='tree', **mode)
                root = self.one(self.tree_modes(), reply_scope='root', **mode)
                self.assertEqual(tree['status'], 'COMPLETE');self.assertEqual(decided(tree), decided(root))
                self.assertEqual(timeless(tree['reply_prior']), timeless(root['reply_prior']))
                self.assertIsNone(s.replies['H']._tree)   # no below-root program was built
                if mode['reply_model'] == 'H':
                    self.assertEqual((tree['reply_prior']['scope'], tree['reply_prior']['tree']), ('tree', []))
                    self.assertNotIn('scope', root['reply_prior'])
                else:self.assertIsNone(tree['reply_prior'])

    def test_a_search_without_a_reply_model_is_unchanged_by_the_scope(self):
        rows = {scope: self.one(self.search(reply_scope=scope), i=1) for scope in ('tree', 'root')}
        self.assertEqual(rows['tree'], {**rows['root'], 'timings': rows['tree']['timings'], 'decision_seconds': rows['tree']['decision_seconds']})

    def test_tree_prices_the_opponent_below_the_root_with_the_reply_model(self):
        reqs = [request(f't{i}', 0, stream=330 + i, reply_model='H') for i in range(3)]
        outcomes = {(f't{i}', 0): self.outcome(i) for i in range(3)}
        tree, _ = self.run_batch(self.tree_modes(), reqs, outcomes)
        root, _ = self.run_batch(self.tree_modes(), [dict(r, reply_scope='root') for r in reqs], outcomes)
        moved = 0
        for t, r in zip(tree, root):
            self.assertEqual((t['status'], r['status']), ('COMPLETE', 'COMPLETE'))
            record = t['reply_prior'];self.assertEqual((record['operator'], record['scope']), ('br_fp', 'tree'))
            (ply,) = record['tree'];self.assertGreater(ply['nodes'], 0);self.assertEqual(ply['refused'], 0)
            self.assertEqual((ply['calls'], ply['rows']), (-(-ply['nodes'] // TREE_CHUNK), -(-ply['nodes'] // TREE_CHUNK) * TREE_CHUNK))
            moved += t['q_values'] != r['q_values']
        self.assertGreater(moved, 0, 'a negated reply model below the root should move some root\'s q')

    def frames(self, n=3, chunk=8, bucket=4):
        reqs = [request(f'p{i}', 0, stream=340 + i) for i in range(n)];outcomes = {(f'p{i}', 0): self.outcome(i) for i in range(n)}
        made, frame, pricer = self.direct(reqs, outcomes, bucket)
        reply = self.reply();tree, _ = cw.price(pricer, made, self.cw.binding, self.cw.recipe, PARAMS, opponent_prior=reply.tree(chunk))
        return made, frame, tree

    def test_the_pricer_substitutes_the_reply_logits_at_every_requested_turn_two_decision(self):
        made, root, tree = self.frames()
        for name in ('pre', 'root_peer_requested', 'root_peer_legal', 'root_peer_logits', 't1_status', 't1_value', 't1_error', 't1_own_requested',
                     't1_own_legal', 't1_own_logits', 't1_peer_requested', 't1_peer_legal'):   # the root and our own moves: the evaluator's
            np.testing.assert_array_equal(getattr(tree, name), getattr(root, name), err_msg=name)
        cells = (np.asarray(root.t1_status) == 2) & np.asarray(root.t1_peer_requested)
        self.assertTrue(cells.any())
        np.testing.assert_allclose(np.asarray(tree.t1_peer_logits)[cells], -np.asarray(root.t1_peer_logits)[cells], rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(tree.t1_peer_logits)[~cells], np.asarray(root.t1_peer_logits)[~cells])
        self.assertNotIn('tree_prior', root.timing)
        (ply,) = tree.timing['tree_prior'];m = int(cells.sum())
        self.assertEqual((ply['nodes'], ply['calls'], ply['rows'], ply['refused']), (m, -(-m // 8), -(-m // 8) * 8, 0))
        # the backups weight the turn-2 opponent by the substituted logits: the root frame with the tree's t1_peer_logits
        # backs up to the tree frame's worlds
        weighted = replace(root, t1_peer_logits=tree.t1_peer_logits)
        differ = 0
        for r in (r for rt in made.roots for r in rt.get('rows', ())):
            close_worlds(self, backups.backup(tree, r), backups.backup(weighted, r))
            differ += backups.backup(tree, r) != backups.backup(root, r)
        self.assertGreater(differ, 0)

    def test_view_errors_and_unusable_priors_refuse_their_cells(self):
        reqs = [request('e0', 0, stream=350), request('e1', 0, stream=351, owner='p2')]
        outcomes = {('e0', 0): self.outcome(0), ('e1', 0): self.outcome(1)}
        made, frame, pricer = self.direct(reqs, outcomes, 2)
        cells = (np.asarray(frame.t1_status) == 2) & np.asarray(frame.t1_peer_requested)
        order = np.argwhere(cells.reshape(-1, 81))   # the prior's row order: (world row, node) in C order
        seen = []
        def prior(states, publics, owners):
            start = len(seen) * prior.chunk;seen.append(np.asarray(owners).tolist())
            index = np.arange(start, start + prior.chunk)
            return np.tile(np.arange(9, dtype=np.float32), (prior.chunk, 1)), index != 1, index == 0
        prior.chunk = 16
        coded, _ = cw.price(pricer, made, self.cw.binding, self.cw.recipe, PARAMS, opponent_prior=prior)
        status = np.asarray(coded.t1_status).reshape(-1, 81);error = np.asarray(coded.t1_error).reshape(-1, 81)
        logits = np.asarray(coded.t1_peer_logits).reshape(-1, 81, 9)
        (w0, n0), (w1, n1) = order[0], order[1]
        self.assertEqual((status[w0, n0], error[w0, n0], status[w1, n1], error[w1, n1]), (3, dn.PEER_VIEW_ERROR, 3, dn.PEER_PRIOR_REFUSED))
        np.testing.assert_array_equal(logits[w0, n0], 0.);np.testing.assert_array_equal(logits[w1, n1], 0.)
        for w, n in order[2:]:
            self.assertEqual(status[w, n], 2);np.testing.assert_array_equal(logits[w, n], np.arange(9, dtype=np.float32))
        (ply,) = coded.timing['tree_prior'];self.assertEqual((ply['nodes'], ply['refused']), (len(order), 2))
        owners = [o for call in seen for o in call][:len(order)]   # each node's learner seat (padding repeats the call's first)
        self.assertLessEqual(set(owners), {0, 1});self.assertEqual(len(seen), -(-len(order) // prior.chunk))
        refused = {x['cause'] for x in backups.refusal_summary(coded)['roots']} - {None}
        self.assertTrue(refused, 'an errored requested cell refuses its root')

    def test_depth_three_selects_and_backs_up_by_the_reply_model(self):
        from tests.test_gpu_engine_depthn_guard_inputs import fake_labels
        shallow = live.make_pricers(self.executor, self.evaluator, PARAMS, worlds=8, buckets=(1,), block_lanes=81, blocks_per_call=4, labels=fake_labels)
        deep = live.make_pricers(self.executor, self.evaluator, PARAMS, worlds=8, buckets=(1,), block_lanes=81, blocks_per_call=4, labels=fake_labels,
                                 depth=live.DEEP, widths=(3, 3), programs=shallow[1].programs)
        self.assertEqual((deep[1].depth, deep[1].k_own, deep[1].k_opp), (3, (3, 3), (3, 3)));self.assertIs(deep[1].programs, shallow[1].programs)
        reqs = [request('d0', 0, stream=360)];outcomes = {('d0', 0): self.outcome(0)}
        constructor = self.cw.constructor(8)
        with Codex(outcomes):prepared = cw.prepare_roots(constructor, [{k: r[k] for k in live.PROTOCOL_KEYS} for r in reqs])
        made = cw.build(constructor, prepared, deep[1], PARAMS, binding=self.cw.binding, recipe=self.cw.recipe, only_complete=True)
        root, _ = cw.price(deep[1], made, self.cw.binding, self.cw.recipe, PARAMS)
        tree, _ = cw.price(deep[1], made, self.cw.binding, self.cw.recipe, PARAMS, opponent_prior=self.reply().tree(64))
        self.assertEqual(len(tree.timing['tree_prior']), 2)   # plies 2 and 3: every opponent decision below the root
        self.assertTrue(all(p['nodes'] > 0 and p['refused'] == 0 for p in tree.timing['tree_prior']))
        for frame in (root, tree):   # the ply-2 opponent slots are the top 3 of the frame's (substituted) turn-2 logits
            want = np.asarray(dn.prior_maps(jnp.asarray(frame.t1_peer_legal), jnp.asarray(frame.t1_peer_logits), jnp.asarray(frame.t1_peer_requested), 3))
            expanded = np.asarray(frame.t1_status) == 2
            np.testing.assert_array_equal(np.asarray(frame.t1_opp_actions)[expanded], want[expanded])
        self.assertFalse(np.array_equal(np.asarray(root.t1_opp_actions), np.asarray(tree.t1_opp_actions)))
        np.testing.assert_array_equal(np.asarray(tree.t1_own_actions), np.asarray(root.t1_own_actions))   # our own slots: our policy

    def test_a_depth_three_mode_serves_both_scopes(self):
        from tests.test_gpu_engine_depthn_guard_inputs import fake_labels
        shallow = live.make_pricers(self.executor, self.evaluator, PARAMS, worlds=8, buckets=(1,), block_lanes=81, blocks_per_call=4, labels=fake_labels)
        deep = live.make_pricers(self.executor, self.evaluator, PARAMS, worlds=8, buckets=(1,), block_lanes=81, blocks_per_call=4, labels=fake_labels,
                                 depth=live.DEEP, widths=(3, 3), programs=shallow[1].programs)
        with self.assertRaisesRegex(ValueError, 'deep_pricers'):self.tree_modes(pricers=shallow, depths=(1, 2, 3))
        with self.assertRaisesRegex(ValueError, 'deep_pricers'):self.tree_modes(pricers=shallow, deep_pricers=deep)
        s = self.tree_modes(pricers=shallow, depths=(1, 2, 3), deep_pricers=deep)
        tree = self.one(s, battle='d1', search_depth=3, reply_model='H')
        root = self.one(self.tree_modes(pricers=shallow, depths=(1, 2, 3), deep_pricers=deep), battle='d1', search_depth=3, reply_model='H',
                        reply_scope='root')
        for row in (tree, root):
            self.assertEqual((row['status'], row['search_depth'], row['pricer']['depth'], row['pricer']['k']), ('COMPLETE', 3, 3, [[3, 3], [3, 3]]))
        self.assertEqual(len(tree['reply_prior']['tree']), 2);self.assertNotIn('tree', root['reply_prior'])
        o = self.one(self.tree_modes(pricers=shallow, depths=(1, 2, 3), deep_pricers=deep), battle='d2', search_depth=3, reply_model='O')
        self.assertEqual(o['status'], 'COMPLETE');self.assertIsNone(o['reply_prior'])

    def test_a_mixed_batch_prices_each_depth_and_below_root_model_in_its_own_call(self):
        s = self.tree_modes();calls = [];real = s._price
        def recording(gated, bucket, depth=2, below=None):
            calls.append((len(gated), depth, below is not None));return real(gated, bucket, depth=depth, below=below)
        reqs = [request('x0', 0, stream=320), request('x1', 0, stream=321, search_depth=1, reply_model='H'),
                request('x2', 0, stream=322, reply_model='H'), request('x3', 0, stream=323, search_depth=1),
                request('x4', 0, stream=324, reply_model='H', reply_scope='root')]
        outcomes = {(f'x{i}', 0): self.outcome(i % 4) for i in range(5)}
        with patch.object(s, '_price', recording):rows, _ = self.run_batch(s, reqs, outcomes)
        # (2, O) and (2, H) under root price on the evaluator below the root; (2, H) under tree in its own call
        self.assertEqual(calls, [(2, 2, False), (2, 1, False), (1, 2, True)])
        self.assertEqual([r['request_id'] for r in rows], [r['request_id'] for r in reqs])
        self.assertEqual([(r['reply_prior'] or {}).get('scope') for r in rows], [None, 'tree', 'tree', None, None])

    def test_warmup_compiles_a_tree_mode_at_every_bucket(self):
        outcomes = {('w0', 0): self.outcome(0), ('w1', 0): self.outcome(1)}
        with Codex(outcomes):s = self.tree_modes();warm = s.warmup([request('w0', 0), request('w1', 0)])
        self.assertEqual(set(warm['modes']['passes']), {'1-O', '1-H', '2-H', '2-H-b2', '2-H-b4'})
        self.assertIsNotNone(s.replies['H']._tree)
        with Codex(outcomes):r = self.tree_modes(reply_scope='root');warm = r.warmup([request('w0', 0), request('w1', 0)])
        self.assertEqual(set(warm['modes']['passes']), {'1-O', '1-H', '2-H'});self.assertIsNone(r.replies['H']._tree)

    def test_the_bank_route_keeps_root_and_refuses_a_tree_request(self):
        from tests.test_gpu_engine_depthn_guard_inputs import fake_labels
        bank = CW.PARAMS[:2]
        pricers = live.make_pricers(self.executor, self.evaluator, bank, worlds=8, buckets=(1,), block_lanes=81, blocks_per_call=4, labels=fake_labels)
        reply = ReplyPrior(self.executor, self.evaluator, params=bank[1])
        arguments = dict(constructor=self.cw.constructor(8, rung='DN2W8'), pricers=pricers, params=bank, binding=self.cw.binding,
                         recipe=self.cw.recipe, tree_commit=TREE, child_opponent_actor=1, reply=reply)
        s = live.DepthNLiveSearch(**arguments)
        self.assertEqual(s.reply_scope, 'root')
        with self.assertRaisesRegex(ValueError, 'actor-bank route'):live.DepthNLiveSearch(**arguments, reply_scope='tree')
        self.assertTrue(s._admit(request('b', 0, reply_scope='tree'), 1)[1].startswith('MODE_NOT_SERVED'))
        self.assertIsNone(s._below(None, 'tree'))


class Out(NamedTuple):
    policy_logits: object


class Peer(NamedTuple):
    error: object


class Scaled:
    def __init__(self, scale, name):
        self.scale, self.params, self.identity = scale, {'w': jnp.ones(9, jnp.float32)}, ('stub', name, 'float32')

    def __call__(self, params, inputs):
        return Out(params['w'] * inputs['a'] * self.scale)


def views(state, public, owner):
    """A traceable stand-in for the reply views: one node's peer inputs [1, 9] = state + owner, its view error public < 0."""
    return None, Peer(jnp.asarray([public < 0], jnp.int32)), None, {'a': jnp.full((1, 9), state + owner, jnp.float32)}


class Recording:
    def __init__(self):self.identities = []

    def acquire(self, identity, build, args, signature=None):
        self.identities.append(identity);return build(), 0., 0.


def declared(name):
    return dict(archive_sha256=name * 64, checkpoint_sha256=name.upper() * 64, view='b')


class ReplyTreeProgramTests(unittest.TestCase):
    def test_the_tree_program_is_keyed_by_the_reply_identity_and_chunk(self):
        cache = Recording()
        fp = ReplyPrior(None, Scaled(1., 'fp'), views=views, self_moves=False, identity=declared('a'), program_cache=cache)
        human = ReplyPrior(None, Scaled(2., 'h'), views=views, self_moves=False, identity=declared('b'), program_cache=cache)
        states, publics, owners = jnp.arange(4, dtype=jnp.float32), jnp.asarray([0., -1., 0., 0.]), np.asarray([0, 1, 0, 1])
        prior = fp.tree(4);self.assertEqual(prior.chunk, 4)
        logits, usable, error = jax.device_get(prior(states, publics, owners))
        np.testing.assert_array_equal(logits, np.repeat(np.asarray([0., 2., 2., 4.], np.float32)[:, None], 9, axis=1))
        np.testing.assert_array_equal(usable, [True] * 4);np.testing.assert_array_equal(error, [False, True, False, False])
        logits, _, _ = jax.device_get(human.tree(4)(states, publics, owners))
        np.testing.assert_array_equal(logits[:, 0], [0., 4., 4., 8.])
        fp.tree(8)(jnp.arange(8, dtype=jnp.float32), jnp.zeros(8), np.zeros(8, np.int32))
        names = [(i[1], i[3]) for i in cache.identities]
        self.assertEqual(names, [(('tree', 4), fp._aot_identity), (('tree', 4), human._aot_identity), (('tree', 8), fp._aot_identity)])
        self.assertTrue(all(i[0] == 'reply' for i in cache.identities));self.assertNotEqual(fp._aot_identity, human._aot_identity)
        with self.assertRaises(ValueError):prior(states, publics, owners[:3])
        with self.assertRaises(ValueError):fp.tree(0)


if __name__ == '__main__':
    unittest.main()
