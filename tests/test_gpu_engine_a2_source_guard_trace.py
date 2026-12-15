"""Nightly: the simulator driver's ordered trace and the semantic stream built from it.

The stream must come from the driver's exact interleaving of log lines, events, requests (both sides), setups and
choices, never from log positions. The real-simulator tests run one pinned script on the bound December simulator
and skip, with a reason, when no mechanics checkout is configured (POKEZERO_ENGINE_SHOWDOWN_ROOT).
"""
import json
import os
import unittest
from pathlib import Path

from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'a2_guard_negative_readers' / 'census_subset.json'


def result(trace, log, events=(), boundaries=()):
    return {'trace': [dict(e, seq=n) for n, e in enumerate(trace)], 'log': list(log), 'events': list(events),
            'boundaries': list(boundaries)}


class StreamFromTraceTests(unittest.TestCase):
    def test_a_request_before_an_event_at_the_same_log_position_keeps_its_order(self):
        # The case log positions cannot order: a request, then an action, with no log line between them.
        log = ['|turn|1', '|move|p1a: X|Tackle|p2a: Y']
        trace = [{'kind': 'line', 'at': 0}, {'kind': 'request', 'side': 'p1', 'boundary': 0, 'wait': False},
                 {'kind': 'event', 'event': 0}, {'kind': 'line', 'at': 1}]
        items = SIM.stream(result(trace, log, events=[{'k': 'run'}], boundaries=[{'at': 1}]))
        self.assertEqual([k for k, _ in items], ['line', 'request', 'event', 'line'])

    def test_the_public_copy_of_a_split_block_is_dropped(self):
        log = ['|split|p1', '|-damage|p1a: X|50/100', '|-damage|p1a: X|50/100', '|turn|2']
        trace = [{'kind': 'line', 'at': i} for i in range(4)]
        items = SIM.stream(result(trace, log))
        self.assertEqual(items, [('line', '|-damage|p1a: X|50/100'), ('line', '|turn|2')])

    def test_p2_requests_choices_and_setups_are_their_own_items(self):
        trace = [{'kind': 'setup'}, {'kind': 'request', 'side': 'p2', 'wait': True},
                 {'kind': 'choice', 'side': 'p1', 'choice': 'move 1', 'choice_index': None}]
        kinds = [k for k, _ in SIM.stream(result(trace, []))]
        self.assertEqual(kinds, ['setup', 'request_p2', 'choice'])

    def test_a_result_without_a_trace_refuses(self):
        with self.assertRaises(SIM.TraceError):
            SIM.stream({'log': [], 'events': [], 'boundaries': []})

    def test_a_gap_in_the_sequence_refuses(self):
        r = result([{'kind': 'line', 'at': 0}], ['|turn|1'])
        r['trace'][0]['seq'] = 1
        with self.assertRaises(SIM.TraceError):
            SIM.stream(r)

    def test_a_missing_log_line_refuses(self):
        with self.assertRaises(SIM.TraceError):
            SIM.stream(result([{'kind': 'line', 'at': 0}], ['|turn|1', '|turn|2']))

    def test_a_missing_or_repeated_event_refuses(self):
        trace = [{'kind': 'event', 'event': 0}, {'kind': 'event', 'event': 0}]
        with self.assertRaises(SIM.TraceError):
            SIM.stream(result(trace, [], events=[{'k': 'run'}, {'k': 'run'}]))

    def test_a_missing_request_refuses(self):
        with self.assertRaises(SIM.TraceError):
            SIM.stream(result([], [], boundaries=[{'at': 0}]))

    def test_the_recording_digest_covers_the_trace(self):
        base = {'lines': [], 'boundaries': [], 'events': [], 'choices': [], 'sets': {}, 'seed': [1, 2, 3, 4],
                'raw_lines': [], 'trace': [{'seq': 0, 'kind': 'setup'}], 'log': [], 'tweaks': []}
        other = dict(base, trace=[{'seq': 0, 'kind': 'choice'}])
        self.assertNotEqual(SIM.result_digest(base), SIM.result_digest(other))
        self.assertNotEqual(SIM.result_digest(base), SIM.result_digest(dict(base, log=['|turn|1'])))
        self.assertNotEqual(SIM.result_digest(base), SIM.result_digest(dict(base, tweaks=[{'p1': {'hp': 1}}])))

    def test_the_digest_ignores_wall_clock_timestamps(self):
        base = {'lines': ['|t:|1700000000', '|turn|1'], 'boundaries': [], 'events': [], 'choices': [], 'sets': {},
                'seed': [1, 2, 3, 4], 'raw_lines': ['|t:|1700000000'], 'trace': [], 'log': ['|t:|1700000000', '|turn|1'],
                'tweaks': []}
        later = dict(base, lines=['|t:|1700000005', '|turn|1'], raw_lines=['|t:|1700000005'],
                     log=['|t:|1700000005', '|turn|1'])
        self.assertEqual(SIM.result_digest(base), SIM.result_digest(later))
        self.assertNotEqual(SIM.result_digest(base), SIM.result_digest(dict(base, log=['|t:|1700000000', '|turn|2'])))

    def test_a_line_out_of_order_refuses(self):
        with self.assertRaises(SIM.TraceError):
            SIM.stream(result([{'kind': 'line', 'at': 1}, {'kind': 'line', 'at': 0}], ['|turn|1', '|turn|2']))


class RealTraceTests(unittest.TestCase):
    """One pinned script on the bound December simulator: the trace is complete and the payments carry their
    before/after PP and their Pressure attribution."""

    @classmethod
    def setUpClass(cls):
        root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
        if not root or not Path(root).is_dir():
            raise unittest.SkipTest('POKEZERO_ENGINE_SHOWDOWN_ROOT is not set to a mechanics checkout')
        census = json.loads(FIXTURE.read_text())
        rows = {r['variant_id']: r for r in census['rows']}
        facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in census['tokens']['moves'].items()}
        cls.job = S.instantiate(S.SCRIPTS['PRESSURE_FOE_HOLDER'], (), rows, facts, attempt=0)
        cls.job['id'] = 'trace-test'
        [cls.result] = SIM.simulate([cls.job], Path(root), SIM.node_identity())
        if cls.result.get('exception'):
            raise AssertionError(cls.result['exception'])

    def test_the_trace_is_complete_and_ordered(self):
        trace = self.result['trace']
        self.assertEqual([e['seq'] for e in trace], list(range(len(trace))))
        items = SIM.stream(self.result)          # raises on any inconsistency with the log, events or requests
        self.assertTrue(any(k == 'request' for k, _ in items))
        self.assertTrue(any(k == 'choice' for k, _ in items))
        steps = [e['step'] for e in trace if e['kind'] == 'choice']
        self.assertEqual(steps, sorted(steps))

    def test_every_payment_carries_its_before_and_after(self):
        pays = [e for e in self.result['events'] if e['k'] == 'pay']
        self.assertTrue(pays)
        for e in pays:
            if e['slot'] >= 0:
                self.assertEqual(e['pp_before'] - e['pp_after'], e['paid'], e)

    def test_every_event_carries_its_action_and_actions_nest(self):
        events = self.result['events']
        actions = {e['aid']: e for e in events if e['k'] == 'action'}
        self.assertTrue(actions)
        for e in events:
            if e['k'] in ('pay', 'pressure'):
                self.assertIn(e['action'], actions, e)
        for a in actions.values():
            if a['parent'] is not None:
                self.assertEqual(a['root'], actions[a['parent']]['root'])
        self.assertEqual(sorted(e['aid'] for e in events if e['k'] == 'action_end'), sorted(actions))

    def test_the_pressure_surcharge_follows_its_deductpp_under_the_same_root_action(self):
        from gpu_engine import a2_source_guard_sim as SIM_
        events = self.result['events']
        pays = [e for e in events if e['k'] == 'pay' and e['mon']['side'] == 'p1']
        found = False
        for base in pays:
            sur = SIM_.surcharge(self.result, base)
            if sur['paid']:
                found = True
                self.assertEqual((sur['unlinked'], sur['broken']), (0, 0))
                self.assertEqual(sur['nominal'], 1)
                self.assertTrue(all(h == 'pressure' for h in sur['holders']))
        self.assertTrue(found, 'the holder context must produce a Pressure surcharge under the base payment\'s root action')

    def test_actors_are_stable_team_members(self):
        for e in self.result['events']:
            for field in ('mon', 'user', 'holder', 'foe', 'donor'):
                if e.get(field):
                    self.assertIn(e[field]['side'], ('p1', 'p2'))
                    self.assertIsInstance(e[field]['member'], int, e)

    def test_pressure_events_name_their_charged_move_and_slot(self):
        for e in self.result['events']:
            if e['k'] == 'pressure' and e['extra'] > 0:
                pay = self.result['events'][e['surcharge_seq']]
                self.assertEqual((pay['move'], pay['slot']), (e['charged_move'], e['charged_slot']))
                self.assertIn(e['seq'], pay['surcharge_of'])

    def test_actions_carry_the_slot_and_pp_of_their_move(self):
        for e in self.result['events']:
            if e['k'] == 'action':
                self.assertIn('slot', e)
                self.assertIn('pp_before', e)

    def test_transform_keeps_the_slots_it_replaced(self):
        for e in self.result['events']:
            if e['k'] == 'transform':
                self.assertIn('moves_before', e)

if __name__ == '__main__':
    unittest.main()
