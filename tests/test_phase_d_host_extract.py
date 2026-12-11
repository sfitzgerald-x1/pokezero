"""Compare the protocol constructor's writable owner fields before freezing."""
import os
import unittest
from unittest.mock import patch

from gpu_engine import phase_d_live_worlds as live


class HostExtractTests(unittest.TestCase):
    def test_protocol_own_fields_match_device_defaults(self):
        from test_phase_d_device_worlds import WorldsTests

        WorldsTests.setUpClass()
        fixture = WorldsTests()
        for owner in (0, 1):
            adapter = fixture.adapter(owner)
            request = fixture.request(owner)
            args = (request, adapter.state, adapter.catalog, fixture.source, fixture.metadata, owner)
            facts = {'replacement': None}
            with self.subTest(owner=owner):
                with patch.dict(os.environ, POKEZERO_SEARCH_HOST_EXTRACT='0'), patch.object(
                    live.materializer, '_empty_arrays', side_effect=AssertionError('host path in control')
                ):
                    expected, joined = live._exact_own(*args, protocol_facts=facts)
                with patch.dict(os.environ, POKEZERO_SEARCH_HOST_EXTRACT='1'), patch.object(
                    live, 'empty_state', side_effect=AssertionError('rebuilt device defaults')
                ):
                    actual, actual_joined = live._exact_own(*args, protocol_facts=facts)
                    self.assertEqual(actual_joined, joined)
                    self.assertEqual(tuple(actual), tuple(expected))
                    for key, value in expected.items():
                        self.assertEqual(actual[key].dtype, value.dtype, key)
                        self.assertEqual(actual[key].shape, value.shape, key)
                        self.assertEqual(actual[key].tobytes(), value.tobytes(), key)

                    # Poison a scalar and a bench default, then start a new decision.
                    actual['last_action_index'][()] = 4
                    actual['happiness'][:] = 0
                    again, _ = live._exact_own(*args, protocol_facts=facts)
                    for key in ('last_action_index', 'happiness'):
                        self.assertEqual(again[key].tobytes(), expected[key].tobytes(), key)

                del request['side']['pokemon'][0]['stats']
                for flag in ('0', '1'):
                    with patch.dict(os.environ, POKEZERO_SEARCH_HOST_EXTRACT=flag), self.assertRaises(live.Refusal) as cm:
                        live._exact_own(*args, protocol_facts=facts)
                    self.assertEqual((cm.exception.kind, cm.exception.detail), ('OWN_EXACT_STATS_UNAVAILABLE', ''))
