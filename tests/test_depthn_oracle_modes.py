"""Oracle modes L, X and D (pokezero.foulplay_oracle, gpu_engine.phase_d_oracle) and the generalized oracle client.

- the wire: L {mode, action}; X adds lambda in [0, 1]; D adds distribution (1-9 distinct actions, finite weights >= 0, positive
  total; a pass only alone and only when FP passes); payload builds them, capture refuses D without a distribution source;
- the root decision (test_depthn_oracle_server's synthetic reducer): X at lambda 1 is M and at lambda 0 is L exactly; L plays
  the configured model's prior (br_fp, or the evaluator's own under O) on the conditioned worlds; X inside (0, 1) the mixture;
  D its distribution renormalized over each world's legal replies (a one-entry D is M); refusals;
- the client: any rung, depth 1-3 and reply model with an oracle mode; X's lambda rides on the oracle; reply_scope rides on
  every request and a COMPLETE response must name it; the root operator expected per mode and reply model.
"""
from copy import deepcopy
import json
import math
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from gpu_engine import depthn_live_search as live
from gpu_engine import phase_d_oracle as rules
from pokezero import depthn_live_actor as client_module
from pokezero import foulplay_oracle as oracle
from pokezero import v5_foulplay
from pokezero import v5_gumbel
from pokezero.live_protocol_actor import OwnerSnapshot
from tests import test_depthn_oracle_server as O
from tests.test_depthn_fp_first_client import packet

REST = dict(kind='move', id='rest')
TACKLE = dict(kind='move', id='tackle')
LEGAL = (True, True, True) + (False,) * 6
GRID = tuple(tuple(round((a - b) / 10 + a * b / 97 - .2, 6) for b in range(9)) for a in range(9))


class WireTests(unittest.TestCase):
    def test_arms_and_the_root_operator_of_each_mode(self):
        self.assertEqual({k: oracle.ARM_MODES[k] for k in ('S+L', 'S+X', 'S+D')}, {'S+L': 'L', 'S+X': 'X', 'S+D': 'D'})
        for (mode, reply, lam), want in {(None, 'FP', None): 'br_fp', (None, 'O', None): None, (None, 'H', None): 'br_fp',
                                          ('M', 'FP', None): 'oracle_point_mass', ('M', 'O', None): 'oracle_point_mass',
                                          ('MT', 'H', None): 'oracle_point_mass', ('T', 'O', None): 'own_prior', ('T', 'FP', None): 'br_fp',
                                          ('L', 'FP', None): 'br_fp', ('L', 'O', None): 'own_prior', ('X', 'FP', 0): 'br_fp',
                                          ('X', 'O', 0.): 'own_prior', ('X', 'FP', 1): 'oracle_point_mass', ('X', 'H', .5): 'oracle_mixture',
                                          ('X', 'O', .25): 'oracle_mixture', ('D', 'FP', None): 'oracle_distribution',
                                          ('D', 'O', None): 'oracle_distribution'}.items():
            with self.subTest(mode=mode, reply=reply, lam=lam):self.assertEqual(oracle.root_operator(mode, reply, lam), want)

    def test_validate_l_x_and_d(self):
        good = [dict(mode='L', action=REST), dict(mode='X', action=REST, **{'lambda': 0}), dict(mode='X', action=REST, **{'lambda': 1.}),
                dict(mode='X', action=REST, **{'lambda': .3}), dict(mode='D', action=REST, distribution=[dict(action=REST, p=1)]),
                dict(mode='D', action=REST, distribution=[dict(action=REST, p=.7), dict(action=TACKLE, p=0)]),
                dict(mode='D', action=REST, distribution=[dict(action=TACKLE, p=2)]),
                dict(mode='D', action=dict(kind='pass'), distribution=[dict(action=dict(kind='pass'), p=1)]),
                dict(mode='D', action=REST, distribution=[dict(action=dict(kind='switch', id='p2: Starmie', species='starmie'), p=1)])]
        for value in good:
            with self.subTest(value=value):oracle.validate(value, value['mode'], 'p2')
        bad = [dict(mode='L', action=REST, team=[]), dict(mode='L'), dict(mode='X', action=REST),
               *(dict(mode='X', action=REST, **{'lambda': v}) for v in (-.1, 1.1, True, float('nan'), '0.5', None)),
               dict(mode='M', action=REST, **{'lambda': 1}), dict(mode='D', action=REST),
               *(dict(mode='D', action=REST, distribution=v) for v in ([], [dict(action=REST, p=1)] * 2, [dict(action=REST)],
                                                                      [dict(action=REST, p=-1)], [dict(action=REST, p=float('inf'))],
                                                                      [dict(action=REST, p=0)], [dict(action=REST, p=True)],
                                                                      [dict(action=dict(kind='move', id='Rest'), p=1)],
                                                                      [dict(action=REST, p=1), dict(action=dict(kind='pass'), p=1)],
                                                                      [dict(action=dict(kind='pass'), p=1)],
                                                                      [dict(action=dict(kind='move', id=f'm{i}'), p=1) for i in range(10)],
                                                                      [dict(action=dict(kind='switch', id='p1: Starmie', species='starmie'), p=1)])),
               dict(mode='D', action=dict(kind='pass'), distribution=[dict(action=REST, p=1)])]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):oracle.validate(value, value['mode'], 'p2')
        rules.validate(dict(mode='X', action=REST, **{'lambda': .5}), 'p1')   # the server boundary: the client's schema
        with self.assertRaises(ValueError):rules.validate(dict(mode='X', action=REST, **{'lambda': 2}), 'p1')

    def test_payload_and_capture(self):
        fp = packet('p2')
        self.assertEqual(oracle.payload('L', fp, 0), dict(mode='L', action=dict(kind='move', id='recover')))
        self.assertEqual(oracle.payload('X', fp, 0, lam=.25), {'mode': 'X', 'action': dict(kind='move', id='recover'), 'lambda': .25})
        d = oracle.payload('D', fp, 0, distribution=[(0, 3), (1, 1), (0, 1)])
        self.assertEqual(d, dict(mode='D', action=dict(kind='move', id='recover'),
                                 distribution=[dict(action=dict(kind='move', id='recover'), p=4.), dict(action=dict(kind='move', id='hiddenpower'), p=1.)]))
        for mode, options in (('X', {}), ('M', dict(lam=.5)), ('D', {}), ('L', dict(distribution=[(0, 1)])), ('X', dict(lam=1.5))):
            with self.subTest(mode=mode, options=options), self.assertRaises(ValueError):oracle.payload(mode, fp, 0, **options)
        with self.assertRaisesRegex(oracle.CaptureFailure, 'distribution'):oracle.capture('D', [], 'p2', 0)

    def test_p_limit_is_optional_strict_and_only_allowed_for_p(self):
        value = dict(mode='P', distribution=[dict(action=REST, p=1)])
        oracle.validate(value, 'P', 'p2')
        for limit in (0, .25, 1.):
            oracle.validate(dict(value, unsupported_mass_limit=limit), 'P', 'p2')
            self.assertEqual(oracle.payload('P', packet('p2'), None, distribution=[(0, 1)],
                                           unsupported_mass_limit=limit)['unsupported_mass_limit'], limit)
        for limit in (-1, 1.01, True, None, '1', float('nan'), float('inf'), 10**400):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                oracle.validate(dict(value, unsupported_mass_limit=limit), 'P', 'p2')
        with self.assertRaises(ValueError):
            oracle.validate(dict(value, mode='D', action=REST, unsupported_mass_limit=1), 'D', 'p2')

    def test_d_duplicate_accumulation_preserves_original_request_bytes(self):
        value = oracle.payload('D', packet('p2'), 0, distribution=[(0, .1), (0, .2), (0, .3)])
        expected = dict(mode='D', action=dict(kind='move', id='recover'),
                        distribution=[dict(action=dict(kind='move', id='recover'), p=.6000000000000001)])
        self.assertEqual(client_module.encoded(value), client_module.encoded(expected))
        self.assertEqual(oracle.payload('P', packet('p2'), None,
            distribution=[(0, .1), (0, .2), (0, .3)])['distribution'][0]['p'], .6)

    def test_each_source_weight_is_validated_before_duplicate_merging(self):
        for mode in ('D', 'P'):
            for weights in ([(0, -1), (0, 2)], [(0, 2), (0, -1)], [(0, 10**400)],
                            [(0, float('inf'))], [(0, float('nan'))], [(0, True)],
                            [(0, 1e308), (0, 1e308)], [(0, 1e308), (1, 1e308)]):
                with self.subTest(mode=mode, weights=weights), self.assertRaisesRegex(ValueError, 'FP_DISTRIBUTION_'):
                    oracle.payload(mode, packet('p2'), 0, distribution=weights)
        self.assertEqual(oracle.payload('P', packet('p2'), None, distribution=[(0, 0), (0, 2)])['distribution'][0]['p'], 2.)
        history = [('p2', '|request|' + json.dumps(packet('p2')))]
        with self.assertRaises(oracle.ProjectionFailure):
            oracle.capture('P', history, 'p2', None, distribution=[(0, 10**400)])


def decide(s, req, worlds, reply_name='FP', **kw):
    pairs = [worlds[i:i+2] for i in range(0, len(worlds), 2)]
    root = dict(request_id='r', status='PRICED', rows=list(range(len(pairs))), root_legal=(True, True, True) + (False,) * 6, root_logits=(.2, .1, 0.) + (0.,) * 6)
    batch = NS(worlds=NS(pairs=pairs));item = NS(made=NS(worlds=worlds), detached=NS(address=NS(owner=0)))
    return s._decide_root(root, object(), batch, [dict(cause=None) for _ in pairs], {'r': item}, {'r': req}, [], [], None, reply_name=reply_name, **kw)


def negate(blocks, *args, **kwargs):
    from dataclasses import replace
    return ([tuple(replace(w, opponent_logits=tuple(-x for x in w.opponent_logits)) if w is not None and w.opponent_requested else w
                   for w in pair) for pair in blocks], 0., None)


class RootDecisionTests(unittest.TestCase):
    """The root opponent prior of each mode on the synthetic reducer: world 0 holds rest in lane 1 and tackle in lane 0,
    world 1 rest in lane 0 and tackle in lane 2 (test_depthn_oracle_server.root_world)."""
    def setUp(self):
        self.s = O.server();self.s.reply.apply.side_effect = negate
        self.worlds = (O.root_world(0), O.root_world(1, moves=(2, 3, 1, 0)))
        self.first = v5_gumbel.WorldPrices(True, LEGAL, (.3, -.2, .1) + (0.,) * 6, GRID)
        self.second = v5_gumbel.WorldPrices(True, LEGAL, (-.4, .25, .05) + (0.,) * 6, tuple(tuple(-x for x in row) for row in GRID))
        stack = [patch.object(live.backups, 'backup_learner_max_fast', return_value=(self.first, self.second)),
                 patch.object(self.s, '_effect_guard', return_value={})]
        for p in stack:p.start();self.addCleanup(p.stop)

    def run_mode(self, oracle_value, reply_name='FP', **kw):
        req = dict(owner='p1', lines=[], **({} if oracle_value is None else dict(oracle=oracle_value)))
        return decide(self.s, req, self.worlds, reply_name, **kw)

    def played(self, worlds):
        """live.decide on these worlds (the reference the root's averaging must match)."""
        return live.decide([tuple(worlds)], (.2, .1, 0.) + (0.,) * 6, (True, True, True) + (False,) * 6)

    def test_x_at_its_endpoints_is_m_and_l(self):
        m = self.run_mode(dict(mode='M', action=REST));l = self.run_mode(dict(mode='L', action=REST))
        x1 = self.run_mode(dict(mode='X', action=REST, **{'lambda': 1}));x0 = self.run_mode(dict(mode='X', action=REST, **{'lambda': 0.}))
        for a, b in ((x1, m), (x0, l)):
            self.assertEqual(a['status'], 'COMPLETE')
            self.assertEqual({k: v for k, v in a.items() if k != 'reply_prior'}, {k: v for k, v in b.items() if k != 'reply_prior'})
            self.assertEqual({k: v for k, v in a['reply_prior'].items() if k != 'seconds'}, {k: v for k, v in b['reply_prior'].items() if k != 'seconds'})
        self.assertEqual((m['reply_prior']['operator'], l['reply_prior']['operator']), ('oracle_point_mass', 'br_fp'))
        self.assertNotEqual(m['q_values'], l['q_values'])

    def test_distribution_only_has_no_committed_action_channel(self):
        q = [dict(action=REST, p=.7), dict(action=TACKLE, p=.3)]
        value = dict(mode='P', distribution=q)
        rules.validate(value, 'p1')
        with self.assertRaises(ValueError):
            rules.validate(dict(value, action=REST), 'p1')
        with self.assertRaises(ValueError):
            rules.validate(dict(mode='P'), 'p1')
        p = oracle.payload('P', packet('p2'), None, distribution=[(0, 3), (1, 1)])
        self.assertNotIn('action', p)
        self.assertEqual(p['mode'], 'P')
        self.assertEqual(oracle.root_operator('P', 'FP'), 'oracle_distribution')
        with self.assertRaisesRegex(oracle.CaptureFailure, 'distribution'):
            oracle.capture('P', [], 'p2', None)

    def test_distribution_only_prices_reply_and_never_filters_worlds(self):
        value = dict(mode='P', distribution=[dict(action=REST, p=.7), dict(action=TACKLE, p=.3)])
        with patch.object(rules, 'root_replies', side_effect=AssertionError('must not use a committed move')), \
                patch.object(rules, 'draw_condition', side_effect=AssertionError('must not condition')):
            result = self.run_mode(value)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(result['reply_prior']['operator'], 'oracle_distribution')
        conditioned = self.run_mode(dict(value, mode='D', action=REST))
        self.assertEqual(result['q_values'], conditioned['q_values'])

    def test_p_partial_support_strict_refusal_and_explicit_permissive_limit(self):
        # Tackle is absent only in world 1: losses are [0, .25], NOT a pooled .125 limit.
        self.worlds[1].state.moves[0, 1, 0] = (2, 3, 0, 0)
        value = dict(mode='P', distribution=[dict(action=REST, p=3), dict(action=TACKLE, p=1)])
        with patch.object(rules, 'root_replies', side_effect=AssertionError('must not condition')):
            strict = self.run_mode(value)
            low = self.run_mode(dict(value, unsupported_mass_limit=.125))
            allowed = self.run_mode(dict(value, unsupported_mass_limit=.25))
        for result, limit in ((strict, 0.), (low, .125)):
            self.assertEqual(result['status'], 'REFUSED')
            self.assertEqual(live.refusal_cause(result['refusal']), 'oracle_unsupported_mass')
            self.assertEqual(result['oracle_distribution_support'], oracle.distribution_support([0., .25], limit))
        self.assertEqual(allowed['status'], 'COMPLETE')
        self.assertEqual(allowed['oracle_distribution_support'], oracle.distribution_support([0., .25], .25))
        d = self.run_mode(dict(value, mode='D', action=REST))
        self.assertEqual(d['status'], 'COMPLETE')  # D's old renormalization contract is unchanged.
        self.assertNotIn('oracle_distribution_support', d)
        self.assertEqual(d['q_values'], allowed['q_values'])

    def test_p_support_survives_response_assembly_on_success_and_refusal(self):
        self.worlds = tuple(O.root_world(i, moves=(2, 3, 1, 0) if i % 2 else (1, 2, 3, 0)) for i in range(8))
        value = dict(mode='P', distribution=[dict(action=REST, p=3), dict(action=dict(kind='move', id='surf'), p=1)])
        for limit in (0., .25):
            sent = dict(value, unsupported_mass_limit=limit)
            result = self.run_mode(sent)
            for world in self.worlds:world.refusals = ()
            item = live.cw.Prepared('r', None, NS(worlds=self.worlds), LEGAL, 0., None)
            row = dict(self.s._response('r', 1), oracle=sent)
            rows = self.s._assemble([(0, {}, row)], [item], [result],
                {0: dict(classify_seconds=0., structure_seconds=0.)}, {},
                dict(price_end=0., build_seconds=0., price_seconds=0., chosen=1), 0., {0: 0.})
            response = rows[0]
            self.assertEqual(response['oracle'], sent)
            self.assertEqual(response['oracle_distribution_support'], oracle.distribution_support([.25] * 8, limit))
            self.assertEqual(response['cause'], 'oracle_unsupported_mass' if limit == 0 else None)
            client_module.check_oracle_support(dict(oracle=sent, rung=self.s.rung), response)

    def test_p_full_loss_never_redraws_or_drops_a_world(self):
        self.worlds[1].state.moves[0, 1, 0] = (1, 3, 0, 0)
        for limit in (0., 1.):
            value = dict(mode='P', distribution=[dict(action=REST, p=1)], unsupported_mass_limit=limit)
            result = self.run_mode(value)
            self.assertEqual(result['status'], 'REFUSED')
            self.assertEqual(result['oracle_distribution_support'], oracle.distribution_support([0., 1.], limit, empty_worlds=[1]))
        self.assertIn('ORACLE_DISTRIBUTION_UNSUPPORTED', result['refusal'])

    def test_p_rounded_unit_loss_with_surviving_support_completes_on_server_and_client(self):
        self.worlds = tuple(O.root_world(i, moves=(2, 3, 1, 0) if i % 2 else (1, 2, 3, 0)) for i in range(8))
        value = dict(mode='P', distribution=[dict(action=REST, p=1),
                     dict(action=dict(kind='move', id='surf'), p=1e20)], unsupported_mass_limit=1.)
        result = self.run_mode(value)
        self.assertEqual(result['status'], 'COMPLETE')
        support = result['oracle_distribution_support']
        self.assertEqual(support, oracle.distribution_support([1.] * 8, 1.))
        self.assertEqual(support['empty_support_worlds'], 0)
        client_module.check_oracle_support(dict(oracle=value, rung='DN2W8'),
            dict(result, requested_worlds=8, constructed_worlds=8))
        strict = self.run_mode(dict(value, unsupported_mass_limit=0.))
        self.assertEqual(live.refusal_cause(strict['refusal']), 'oracle_unsupported_mass')

    def test_p_missing_prices_refuse_and_waiting_worlds_have_zero_loss(self):
        value = dict(mode='P', distribution=[dict(action=REST, p=1)])
        with self.assertRaisesRegex(ValueError, 'UNPRICED_WORLD'):
            rules.distribution([(None, self.second)], self.worlds, dict(owner='p1', oracle=value), {})
        with self.assertRaisesRegex(ValueError, 'WORLD_COUNT_MISMATCH'):
            rules.distribution([], [], dict(owner='p1', oracle=value), {})
        waiting = v5_gumbel.WorldPrices(False, (False,) * 9, (0.,) * 9, GRID)
        support = {}
        passing = dict(mode='P', distribution=[dict(action=dict(kind='pass'), p=1)])
        self.assertEqual(rules.distribution([(waiting, waiting)], self.worlds,
            dict(owner='p1', oracle=passing), {}, support=support), [(waiting, waiting)])
        self.assertEqual(support, oracle.distribution_support([0., 0.], 0.))

    def test_p_zero_weight_and_subnormal_missing_mass(self):
        missing = dict(kind='move', id='surf')
        for weight in (0., math.ulp(0.)):
            value = dict(mode='P', distribution=[dict(action=REST, p=1e308), dict(action=missing, p=weight)])
            result = self.run_mode(value)
            self.assertEqual(result['status'], 'REFUSED' if weight else 'COMPLETE')
            self.assertEqual(result['oracle_distribution_support']['unsupported_worlds'], 2 if weight else 0)

    def test_l_keeps_the_configured_model_on_the_conditioned_worlds(self):
        l = self.run_mode(dict(mode='L', action=REST));base = self.run_mode(None)
        self.assertEqual((l['action_index'], l['q_values']), (base['action_index'], base['q_values']))   # the synthetic worlds are fixed
        want = self.played([w for pair in negate([(self.first, self.second)])[0] for w in pair])
        self.assertEqual(l['q_values'], want['q_values'])
        own = self.run_mode(dict(mode='L', action=REST), reply_name='O')   # O: the evaluator's own root prior
        self.assertEqual(own['reply_prior'], dict(operator='own_prior', views=None, seconds=0.))
        self.assertEqual(own['q_values'], self.played((self.first, self.second))['q_values'])

    def mixed(self, worlds, lanes, lam):
        out = []
        for w, lane in zip(worlds, lanes):
            prior = v5_gumbel._probabilities(w.opponent_logits, w.opponent_legal)
            p = tuple((1 - lam) * prior[i] + (lam if i == lane else 0.) for i in range(9))
            support = tuple(bool(w.opponent_legal[i]) and p[i] > 0 for i in range(9))
            out.append(v5_gumbel.WorldPrices(True, support, tuple(math.log(p[i]) if support[i] else 0. for i in range(9)), w.joint_values))
        return out

    def test_x_inside_the_interval_plays_the_mixture(self):
        model = [w for pair in negate([(self.first, self.second)])[0] for w in pair]
        for reply_name, worlds in (('FP', model), ('O', (self.first, self.second))):
            with self.subTest(reply=reply_name):
                x = self.run_mode(dict(mode='X', action=REST, **{'lambda': .4}), reply_name=reply_name, tree=[])
                self.assertEqual(x['q_values'], self.played(self.mixed(worlds, (1, 0), .4))['q_values'])
                record = x['reply_prior'];self.assertEqual((record['operator'], record['lambda']), ('oracle_mixture', .4))
                self.assertEqual(record['model']['operator'], 'br_fp' if reply_name == 'FP' else 'own_prior')
                if reply_name == 'FP':self.assertEqual((record['scope'], record['tree']), ('tree', []))
        missing = self.run_mode(dict(mode='X', action=dict(kind='move', id='hiddenpower'), **{'lambda': .4}))
        self.assertEqual(missing['status'], 'COMPLETE')   # hiddenpowerice is in both worlds' legal lanes
        self.worlds[1].state.moves[0, 1, 0] = (1, 3, 0, 0)
        refused = self.run_mode(dict(mode='X', action=REST, **{'lambda': .4}))
        self.assertEqual(refused['status'], 'REFUSED');self.assertIn('ORACLE_ACTION_UNAVAILABLE: world 1', refused['refusal'])

    def test_d_renormalizes_its_distribution_over_each_worlds_legal_replies(self):
        m = self.run_mode(dict(mode='M', action=REST))
        one = self.run_mode(dict(mode='D', action=REST, distribution=[dict(action=REST, p=2.)]))
        self.assertEqual((one['action_index'], one['q_values']), (m['action_index'], m['q_values']))
        self.assertEqual(one['reply_prior']['operator'], 'oracle_distribution')
        two = self.run_mode(dict(mode='D', action=REST, distribution=[dict(action=REST, p=3.), dict(action=TACKLE, p=1.),
                                                                       dict(action=dict(kind='move', id='surf'), p=5.)]))
        def restricted(w, lanes):
            return v5_gumbel.WorldPrices(True, tuple(i in lanes for i in range(9)),
                                         tuple(math.log(lanes[i]) if i in lanes else 0. for i in range(9)), w.joint_values)
        want = self.played((restricted(self.first, {1: .75, 0: .25}), restricted(self.second, {0: .75, 2: .25})))
        self.assertEqual(two['q_values'], want['q_values'])
        only = self.run_mode(dict(mode='D', action=REST, distribution=[dict(action=dict(kind='move', id='surf'), p=1.)]))
        self.assertEqual(only['status'], 'REFUSED');self.assertIn('ORACLE_DISTRIBUTION_UNSUPPORTED', only['refusal'])
        twice = (O.root_world(0, moves=(2, 2, 1, 0)), O.root_world(1, moves=(2, 2, 1, 0)))   # rest in two legal lanes
        ambiguous = decide(self.s, dict(owner='p1', lines=[], oracle=dict(mode='D', action=TACKLE, distribution=[dict(action=REST, p=1.)])),
                           twice)
        self.assertEqual(ambiguous['status'], 'REFUSED');self.assertIn('ORACLE_DISTRIBUTION_AMBIGUOUS', ambiguous['refusal'])


class Answering:
    """A client's exchange answered in-process: the root operator its mode implies, the scope it asked, the oracle echoed."""
    def __init__(self, client, **changes):
        self.client, self.changes, self.seen = client, changes, []
        client._exchange = self

    def __call__(self, blob, *_):
        assert struct.unpack('!I', blob[:4])[0] == len(blob) - 4
        req = json.loads(blob[4:]);self.seen.append(req)
        out = dict(schema=client_module.wire.SCHEMA, request_id=req['request_id'], rung=req['rung'], status='COMPLETE', cause=None,
                   effect_guard={'tripped': False}, action_index=0, q_values=[.1] * 9, search_depth=req.get('search_depth'),
                   reply_model=req.get('reply_model'))
        operator = oracle.root_operator(self.client.oracle_mode, req.get('reply_model'), self.client.oracle_lambda)
        if operator is not None:
            out['reply_prior'] = dict(operator=operator, **({'scope': 'tree'} if req.get('reply_scope') == 'tree' and operator != 'own_prior' else {}))
        if 'oracle' in req:out['oracle'] = deepcopy(req['oracle'])
        if req.get('oracle', {}).get('mode') == 'P':
            count = client_module.CLIENT_WORLD_COUNTS[req['rung']]
            out.update(requested_worlds=count, constructed_worlds=count)
            out['oracle_distribution_support'] = oracle.distribution_support([0.] * count, req['oracle'].get('unsupported_mass_limit', 0.))
        out.update(self.changes)
        return out


class ClientTests(unittest.TestCase):
    root = OwnerSnapshot('namespace', 'battle', 'p1', 13, 14, 0, (), '0' * 64, 0, None)

    def client(self, **kw):
        kw.setdefault('rung', 'DN2W8');kw.setdefault('search_depth', 2);kw.setdefault('reply_model', 'FP')
        return client_module.Client('127.0.0.1', 1, **kw)

    def ask(self, client, value=None):
        if client.oracle_mode is None:return client.request(self.root, decision_index=0, started=client_module.clock())
        with client.oracle_scope(self.root, value):
            return client.request(self.root, decision_index=0, started=client_module.clock())

    def test_construction(self):
        for kw in (dict(rung='DN2W16', search_depth=3, reply_model='O', oracle_mode='L'), dict(search_depth=1, reply_model='H', oracle_mode='D'),
                   dict(oracle_mode='X', oracle_lambda=0), dict(oracle_mode='X', oracle_lambda=.5, reply_scope='root'), dict(reply_scope='tree')):
            with self.subTest(kw=kw):self.client(**kw)
        for kw in (dict(search_depth=None, reply_model=None, oracle_mode='M'), dict(oracle_mode='X'), dict(oracle_mode='M', oracle_lambda=.5),
                   dict(oracle_mode='X', oracle_lambda=1.5), dict(oracle_mode='X', oracle_lambda=True), dict(oracle_mode='Q'),
                   dict(reply_scope='leaf'), dict(search_depth=4)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):self.client(**kw)
        self.assertEqual(self.client(reply_scope='tree').mode(), dict(search_depth=2, reply_model='FP', reply_scope='tree'))
        self.assertEqual(self.client().mode(), dict(search_depth=2, reply_model='FP'))

    def test_distribution_only_capture_and_client_round_trip(self):
        fp = packet('p2')
        history = [('p2', '|request|' + json.dumps(fp))]
        value = oracle.capture('P', history, 'p2', 'unused current choice', distribution=[(0, 3), (4, 1)])
        self.assertEqual(set(value), {'mode', 'distribution'})
        self.assertEqual([row['action']['kind'] for row in value['distribution']], ['move', 'switch'])
        client = self.client(oracle_mode='P')
        answering = Answering(client)
        response = self.ask(client, value)
        self.assertFalse(response['client_refused'], response)
        self.assertEqual(answering.seen[0]['oracle'], value)
        self.assertEqual(response['oracle'], value)
        with self.assertRaises(ValueError):rules.validate(dict(value, action=REST), 'p1')
        passing = dict(mode='P', distribution=[dict(action=dict(kind='pass'), p=1)])
        rules.validate(passing, 'p1')
        bad = dict(mode='P', distribution=passing['distribution'] + [dict(action=REST, p=1)])
        with self.assertRaises(ValueError):rules.validate(bad, 'p1')

    def test_p_counted_refusal_preserves_support_and_does_not_retry(self):
        client = self.client(oracle_mode='P')
        value = dict(mode='P', distribution=[dict(action=REST, p=1)])
        support = oracle.distribution_support([0., .5] * 4, 0.)
        answering = Answering(client, status='REFUSED', cause='oracle_unsupported_mass',
                              oracle_distribution_support=support, action_index=None, q_values=None)
        response = self.ask(client, value)
        self.assertFalse(response['client_refused'], response)
        self.assertEqual(response['oracle_distribution_support'], support)
        self.assertEqual(client_module.searched_action(response, NS()), (None, 'oracle_unsupported_mass'))
        self.assertIn('oracle_unsupported_mass', client_module.CAUSES)
        self.assertEqual(len(answering.seen), 1)

    def test_p_rejects_missing_forged_or_over_limit_support_echo(self):
        value = dict(mode='P', distribution=[dict(action=REST, p=1)], unsupported_mass_limit=.25)
        good = oracle.distribution_support([0., .25] * 4, .25)
        bad = [None, {}, dict(good, unsupported_mass_limit=0.), dict(good, mean_unsupported_mass=0.),
               dict(good, world_count=True), oracle.distribution_support([0., .5] * 4, .25),
               dict(good, private='not-a-telemetry-field')]
        for record in bad:
            with self.subTest(record=record):
                client = self.client(oracle_mode='P')
                Answering(client, oracle_distribution_support=record)
                response = self.ask(client, value)
                self.assertTrue(response['oracle_operator_mismatch'])
                self.assertNotIn('oracle_distribution_support', response)
        client = self.client(oracle_mode='P'); answering = Answering(client)
        def missing(*args):
            result = answering(*args);del result['oracle_distribution_support'];return result
        client._exchange = missing
        self.assertTrue(self.ask(client, value)['oracle_operator_mismatch'])
        client = self.client();Answering(client, oracle_distribution_support=good)
        self.assertTrue(self.ask(client)['oracle_operator_mismatch'])

    def test_p_requires_complete_world_accounting_for_every_rung_and_measured_status(self):
        value = dict(mode='P', distribution=[dict(action=REST, p=1)])
        for rung, count in client_module.CLIENT_WORLD_COUNTS.items():
            for status, cause, loss in (('COMPLETE', None, 0.), ('REFUSED', 'oracle_unsupported_mass', .5)):
                good = oracle.distribution_support([loss] * count, 0.)
                mutations = [dict(requested_worlds=None), dict(constructed_worlds=None),
                             dict(requested_worlds=count - 1), dict(constructed_worlds=count - 1),
                             dict(requested_worlds=float(count)), dict(constructed_worlds=True),
                             dict(oracle_distribution_support=oracle.distribution_support([loss] * 2, 0.)),
                             dict(requested_worlds=2, constructed_worlds=2,
                                  oracle_distribution_support=oracle.distribution_support([loss] * 2, 0.)),
                             dict(requested_worlds=count * 2, constructed_worlds=count * 2,
                                  oracle_distribution_support=oracle.distribution_support([loss] * (count * 2), 0.))]
                for changes in [None, *mutations, 'omit-requested', 'omit-constructed', 'omit-both']:
                    with self.subTest(rung=rung, status=status, changes=changes):
                        client = self.client(rung=rung, oracle_mode='P')
                        answering = Answering(client, status=status, cause=cause, oracle_distribution_support=good)
                        def respond(*args):
                            row = answering(*args)
                            if type(changes) is dict:row.update(changes)
                            elif changes:
                                for key in ('requested_worlds', 'constructed_worlds'):
                                    if changes == 'omit-both' or key.startswith(changes[5:]):row.pop(key)
                            return row
                        client._exchange = respond
                        response = self.ask(client, value)
                        if changes is None:
                            self.assertFalse(response['client_refused'], response)
                        else:
                            self.assertTrue(response['oracle_operator_mismatch'], response)
                            self.assertNotIn('oracle_distribution_support', response)

    def test_p_total_loss_uses_empty_support_not_rounded_loss_ratio(self):
        value = dict(mode='P', distribution=[dict(action=REST, p=1)], unsupported_mass_limit=1.)
        partial = oracle.distribution_support([1.] * 8, 1.)
        empty = oracle.distribution_support([1.] * 8, 1., empty_worlds=[3])
        for status, support, accepted in (('COMPLETE', partial, True), ('COMPLETE', empty, False),
                                          ('REFUSED', empty, True)):
            client = self.client(oracle_mode='P')
            Answering(client, status=status, cause=None if status == 'COMPLETE' else 'depthn_refused',
                      oracle_distribution_support=support)
            result = self.ask(client, value)
            self.assertEqual(not result['client_refused'], accepted, result)
            if accepted:self.assertEqual(result['oracle_distribution_support'], support)
        missing_flag = deepcopy(partial);del missing_flag['worlds'][0]['empty_support']
        wrong_flag = deepcopy(partial);wrong_flag['worlds'][0]['empty_support'] = 0
        inconsistent = oracle.distribution_support([.5] * 8, 1., empty_worlds=[0])
        for support in (missing_flag, wrong_flag, inconsistent, dict(partial, empty_support_worlds=1)):
            client = self.client(oracle_mode='P');Answering(client, oracle_distribution_support=support)
            self.assertTrue(self.ask(client, value)['oracle_operator_mismatch'])

    def test_p_only_cause_rejected_in_d(self):
        client = self.client(oracle_mode='D')
        Answering(client, status='REFUSED', cause='oracle_unsupported_mass')
        response = self.ask(client, dict(mode='D', action=REST, distribution=[dict(action=REST, p=1)]))
        self.assertTrue(response['oracle_operator_mismatch'])
        self.assertTrue(response['client_refused'])

    def test_x_sends_its_lambda_and_the_scope(self):
        client = self.client(rung='DN2W16', search_depth=3, reply_model='H', oracle_mode='X', oracle_lambda=.25, reply_scope='tree')
        answering = Answering(client)
        response = self.ask(client, lambda **options: oracle.payload('X', packet('p2'), 0, **options))
        self.assertFalse(response['client_refused']);(sent,) = answering.seen
        self.assertEqual((sent['search_depth'], sent['reply_model'], sent['reply_scope'], sent['oracle']['lambda']), (3, 'H', 'tree', .25))
        with self.assertRaises(oracle.ProjectionFailure), client.oracle_scope(self.root, dict(mode='X', action=REST, **{'lambda': .5})):
            pass   # another lambda than the client's

    def test_the_operator_and_scope_each_mode_expects(self):
        cases = [(dict(oracle_mode='L'), dict(mode='L', action=REST)), (dict(oracle_mode='D', reply_model='O'),
                  dict(mode='D', action=REST, distribution=[dict(action=REST, p=1)])), (dict(), None), (dict(reply_model='O'), None),
                 (dict(oracle_mode='M', reply_model='H'), dict(mode='M', action=REST))]
        for kw, value in cases:
            for scope in (None, 'tree', 'root'):
                with self.subTest(kw=kw, scope=scope):
                    client = self.client(reply_scope=scope, **kw);Answering(client)
                    response = self.ask(client, value)
                    self.assertFalse(response['client_refused'], response.get('refusal'))
        client = self.client(oracle_mode='L');Answering(client, reply_prior=dict(operator='oracle_point_mass'))
        self.assertTrue(self.ask(client, dict(mode='L', action=REST))['oracle_operator_mismatch'])
        client = self.client(oracle_mode='L');Answering(client, oracle_coverage={'worlds': 8})
        self.assertFalse(self.ask(client, dict(mode='L', action=REST))['client_refused'])   # an action oracle may report coverage
        client = self.client(oracle_mode='T', reply_model='O');Answering(client, oracle_coverage={'worlds': 8})
        self.assertTrue(self.ask(client, dict(mode='T', team=packet('p2')['side']['pokemon']))['oracle_operator_mismatch'])
        client = self.client(reply_scope='tree');Answering(client, reply_prior=dict(operator='br_fp'))   # a root-scope server's record
        response = self.ask(client);self.assertTrue(response['client_refused']);self.assertIn('reply scope', response['refusal'])
        client = self.client(reply_scope='root');Answering(client, reply_prior=dict(operator='br_fp', scope='tree'))
        self.assertTrue(self.ask(client)['client_refused'])

    def test_any_rung_depth_and_reply_model_binds_the_fp_first_transport(self):
        for arm, kw in (('S+X', dict(rung='DN2W8', search_depth=3, reply_model='O', oracle_mode='X', oracle_lambda=.5)),
                        ('S+L', dict(rung='DN2W16', search_depth=1, reply_model='FP', oracle_mode='L')),
                        ('S+D', dict(search_depth=2, reply_model='H', oracle_mode='D')),
                        ('S+M', dict(rung='DN2W32', deadline_seconds=6., reserve_seconds=.15, retry_on_timeout=True, oracle_mode='M'))):
            with self.subTest(arm=arm):
                client = self.client(**kw)
                v5_foulplay.check_fp_first_transport(NS(fp_first_arm=arm), NS(backend=NS(client=client)), client.oracle_scope)
        for arm, kw in (('S+M', dict(rung='DN2W32', deadline_seconds=6., oracle_mode='M')), ('S+X', dict(oracle_mode='L')),
                        ('S', dict(search_depth=None, reply_model=None))):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                client = self.client(**kw)
                v5_foulplay.check_fp_first_transport(NS(fp_first_arm=arm), NS(backend=NS(client=client)), client.oracle_scope if client.oracle_mode else None)


if __name__ == '__main__':
    unittest.main()
