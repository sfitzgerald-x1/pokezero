"""Explicit offline retry budgets, without changing the legacy serving defaults."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pokezero import depthn_live_actor as live
from pokezero import phase_d_search_server as wire


def client(**kw):
    options = dict(rung='DN2W32', deadline_seconds=20., reserve_seconds=.15,
                   retry_on_timeout=True, retry_wire_budget_seconds=20.,
                   search_depth=2, reply_model='H', reply_scope='tree')
    options.update(kw)
    return live.Client('127.0.0.1', 1, **options)


class RetryBudgetTests(unittest.TestCase):
    def test_legacy_defaults_and_validation_are_unchanged(self):
        legacy = client(deadline_seconds=6., retry_wire_budget_seconds=None)
        with patch.object(live, 'clock', return_value=101.):
            self.assertAlmostEqual(legacy.budget(100.), 1.85)
        with self.assertRaises(ValueError):
            client(retry_wire_budget_seconds=None)
        no_retry = client(retry_on_timeout=False, retry_wire_budget_seconds=None, deadline_seconds=3.)
        with patch.object(live, 'clock', return_value=101.):
            self.assertAlmostEqual(no_retry.budget(100.), 1.85)

    def test_explicit_budget_subtracts_encoding_and_reserve(self):
        c = client()
        with patch.object(live, 'clock', return_value=102.):
            self.assertAlmostEqual(c.budget(100.), 17.85)
        self.assertEqual(c.deadline, 20.)

    def test_invalid_explicit_options_fail_closed(self):
        cases = [dict(retry_wire_budget_seconds=v) for v in (True, False, 0, -.1, .15, 21., float('nan'), float('inf'), '20')]
        cases += [dict(retry_on_timeout=False), dict(rung='DN2W16'), dict(deadline_seconds=31.),
                  dict(retry_on_timeout=1), dict(deadline_seconds=True)]
        for options in cases:
            with self.subTest(options=options), self.assertRaises(ValueError):
                client(**options)

    def test_one_retry_keeps_root_and_wire_budget_with_new_request_id(self):
        c = client()
        snapshot = SimpleNamespace(battle_id='fixture', owner='p1', stream_id=1, generation=1,
                                   prefix_sha256='0'*64, lines=('|turn|1',), own_request_line='|request|{}')
        seen = []
        def exchange(packet, sent, budget):
            request = json.loads(packet[4:]); seen.append((request, budget))
            if len(seen) == 1:
                raise TimeoutError('test timeout')
            return dict(schema=wire.SCHEMA, request_id=request['request_id'], rung=request['rung'],
                        status='COMPLETE', cause=None, action_index=0, q_values=[.1, .2],
                        effect_guard=dict(tripped=False), archive_sha256='a'*64,
                        search_depth=2, reply_model='H', reply_scope='tree')
        with patch.object(live, 'clock', return_value=100.), patch.object(c, '_exchange', side_effect=exchange):
            response = c.request(snapshot, decision_index=0, started=100.)
        self.assertEqual(response['status'], 'COMPLETE')
        self.assertEqual(len(response['attempts']), 2)
        self.assertEqual(response['attempts'][0]['cause'], 'timeout')
        a, b = (row[0].copy() for row in seen)
        self.assertNotEqual(a.pop('request_id'), b.pop('request_id'))
        self.assertEqual(a, b)
        self.assertAlmostEqual(a['budget_seconds'], 19.85)
        self.assertTrue(all(0 < budget <= 20 for _, budget in seen))

    def test_no_third_attempt_or_retry_for_non_timeout(self):
        snapshot = SimpleNamespace(battle_id='fixture', owner='p1', stream_id=1, generation=1,
                                   prefix_sha256='0'*64, lines=('|turn|1',), own_request_line='|request|{}')
        for error, count in ((TimeoutError('timeout'), 2), (ConnectionRefusedError('refused'), 1)):
            c = client()
            with patch.object(live, 'clock', return_value=100.), patch.object(c, '_exchange', side_effect=error) as exchange:
                response = c.request(snapshot, decision_index=0, started=100.)
            self.assertEqual(exchange.call_count, count)
            self.assertEqual(len(response['attempts']), count)
            self.assertEqual(response['status'], 'REFUSED')


if __name__ == '__main__':
    unittest.main()
