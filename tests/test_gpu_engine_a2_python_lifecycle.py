"""The Python owner view's ordered lifecycle record (replay contract): init, feed, request, view, refusal, sticky
calls and close, in call order, without a simulator (a stand-in backend)."""
import types
import unittest
from unittest import mock

import numpy as np

from gpu_engine import a2_python_view as P


class _Backend:
    def __init__(self, contract, *, config, battle_id, owner, stream_id):
        self.ingested = []
        self.fail_on = None

    def ingest(self, lines):
        if self.fail_on is not None and any(self.fail_on in line for line in lines):
            raise ValueError('stand-in refusal')
        self.ingested.extend(lines)

    def encode(self, snapshot):
        obs = types.SimpleNamespace(**{name: np.zeros(shape, dtype)
                                       for name, (shape, dtype) in P.VIEW_SHAPES.items() if name != 'switch_targets'})
        return obs, np.full(5, -1, np.int32)

    def close(self):
        pass


def _request():
    return {'active': [{'moves': [{'id': 'tackle', 'move': 'Tackle'}]}],
            'side': {'id': 'p1', 'pokemon': [{'details': 'Snorlax, L80, M', 'condition': '100/100', 'active': True}]}}


class LifecycleTests(unittest.TestCase):
    def owner(self):
        contract = types.SimpleNamespace(namespace='ns')
        with mock.patch.object(P, '_bindings', return_value=(contract, {'config': 1})), \
                mock.patch('pokezero.live_protocol_actor.PythonBackend', _Backend):
            return P.PythonOwner(None, 0, 'case-a')

    def test_ordered_events(self):
        owner = self.owner()
        owner.feed(['|turn|1'], step=0)
        view = owner.view(_request(), step=0)
        self.assertTrue(view['admitted'])
        owner.view(_request(), step=0)                  # the same request is not ingested again
        owner.close()
        events = [e['event'] for e in owner.lifecycle]
        self.assertEqual(events, ['init', 'feed', 'request', 'view', 'view', 'close'])
        self.assertEqual(owner.lifecycle[0]['config_sha256'], P._config_sha({'config': 1}))
        self.assertFalse(owner.lifecycle[0]['refused'])
        self.assertEqual(owner.lifecycle[1]['lines'], 1)
        meta = owner.metadata()
        self.assertEqual(meta['lifecycle_events'], 6)
        self.assertEqual(meta['lifecycle_sha256'], owner.lifecycle_sha256())

    def test_identical_streams_identical_lifecycle(self):
        a, b = self.owner(), self.owner()
        for owner in (a, b):
            owner.feed(['|turn|1'], step=0)
            owner.view(_request(), step=0)
        self.assertEqual(a.lifecycle_sha256(), b.lifecycle_sha256())
        b.feed(['|turn|2'], step=1)
        self.assertNotEqual(a.lifecycle_sha256(), b.lifecycle_sha256())

    def test_refusal_recorded_once_then_sticky(self):
        owner = self.owner()
        owner.backend.fail_on = '|bad|'
        with self.assertRaises(P.PRefused):
            owner.feed(['|bad|x'], step=3)
        with self.assertRaises(P.PRefused):
            owner.view(_request(), step=4)
        with self.assertRaises(P.PRefused):
            owner.feed(['|turn|5'], step=5)
        events = [(e['event'], e.get('step')) for e in owner.lifecycle]
        self.assertEqual(events, [('init', None), ('refuse', 3), ('refused_view', 4), ('refused_feed', 5)])
        self.assertEqual(owner.lifecycle[1]['stage'], 'feed')

    def test_construct_refusal(self):
        owner = P.PythonOwner(object(), 1, 'case-b')       # no contract: refused at construction, not raised
        self.assertTrue(owner.lifecycle[0]['refused'])
        with self.assertRaises(P.PRefused):
            owner.feed(['|turn|1'], step=0)
        self.assertEqual(owner.lifecycle[-1], dict(event='refused_feed', step=0))


if __name__ == '__main__':
    unittest.main()
