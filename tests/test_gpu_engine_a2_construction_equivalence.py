"""The two-construction equivalence tool's comparison logic, on stand-in constructions (no simulator, no compile)."""
import unittest

import numpy as np

from gpu_engine import a2_construction_equivalence as E


class _Ref:
    def __init__(self, *, skew=None):
        self.refusal = None
        self.lines = []
        self.request_count = 0
        self.skew = skew
        self.adapter = type('A', (), {})()
        self.adapter.state = {'n': np.zeros(1, np.int32)}
        self.terminal_line = None

    def feed(self, lines):
        self.lines += lines
        self.request_count += sum(1 for x in lines if x.startswith('|request|'))
        self.adapter.state = {'n': np.asarray([len(self.lines)], np.int32)}
        if any(x.startswith('|win|') for x in lines):
            self.terminal_line = '|win|p1'
        return None

    def view(self):
        arrays = {name: np.zeros(3, np.float32) for name in E.VIEW_FIELDS}
        arrays['admitted'] = True
        if self.skew is not None and len(self.lines) >= self.skew:
            arrays['numeric_features'] = np.asarray([0, 1, 0], np.float32)
        return arrays, None

    def metadata(self):
        return dict(prefix_sha256=str(len(self.lines)), request_count=self.request_count,
                    raw_line_counts={'x': len(self.lines)}, refusal=self.refusal)


class _Factory:
    def __init__(self, skew=None):
        self.streams, self.battles, self.skew = set(), set(), skew

    def backend_game(self, *, owner_side, stream_id, battle_id):
        assert (owner_side, stream_id) not in self.streams
        self.streams.add((owner_side, stream_id)); self.battles.add((owner_side, battle_id))
        return _Ref()

    def game(self, *, owner_side, stream_id, battle_id):
        assert (owner_side, stream_id) not in self.streams      # the backend's address was released
        self.streams.add((owner_side, stream_id)); self.battles.add((owner_side, battle_id))
        return _Ref(skew=self.skew)


REQ = {'active': [{'moves': [{'id': 'tackle'}]}], 'side': {'pokemon': []}}
UNIT = [dict(case='pair:3', step=0, requests=[REQ, REQ], owner_lines=[['|turn|1'], ['|turn|1']]),
        dict(case='pair:3', step=1, requests=[REQ, {'wait': True}], owner_lines=[['|move|a'], ['|move|a']]),
        dict(case='pair:3', step=2, requests=[None, None], owner_lines=[['|win|p1'], ['|win|p1']])]


class EquivalenceTests(unittest.TestCase):
    def test_identical_constructions_pass(self):
        readers = type('R', (), {'factory': _Factory()})()
        result = E.run(readers, {'pair:3': UNIT})
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(result['coordinates'], 6)
        self.assertEqual(result['views'], 3)                   # both seats at step 0, seat 0 at step 1
        self.assertEqual(result['legs'][0]['pair'], 'pair:3')
        self.assertEqual(result['legs'][0]['boundaries_compared'], 3)
        self.assertEqual(result['legs'][0]['terminal_lines'], ['|win|p1', '|win|p1'])
        self.assertEqual(result['schema'], 'pokezero.a2.w_equivalence.v1')

    def test_a_differing_view_fails_with_coordinate(self):
        readers = type('R', (), {'factory': _Factory(skew=3)})()
        result = E.run(readers, {'pair:3': UNIT})
        self.assertEqual(result['verdict'], 'FAIL')
        first = result['differences'][0]
        self.assertEqual((first['step'], first['seat']), (1, 0))
        self.assertEqual(first['diffs'][0]['field'], 'numeric_features')
        self.assertEqual(first['diffs'][0]['first_index'], [1])

    def test_coverage_from_the_run(self):
        readers = type('R', (), {'factory': _Factory()})()
        result = E.run(readers, {'pair:3': UNIT}, expected={'pair:3', 'pair:13'})
        self.assertEqual(result['coverage']['missing'], ['pair:13'])
        self.assertEqual(result['verdict'], 'FAIL')
        result = E.run(type('R', (), {'factory': _Factory()})(), {'pair:3': UNIT}, expected={'pair:3'})
        self.assertEqual(result['verdict'], 'PASS')

    def test_compare_views(self):
        a = {name: np.zeros(2, np.int32) for name in E.VIEW_FIELDS}
        a['admitted'] = True
        b = dict(a, token_type_ids=np.zeros(2, np.int64))
        self.assertEqual(E.compare_views((a, None), (dict(a), None)), [])
        self.assertEqual(E.compare_views((a, None), (b, None))[0]['kind'], 'shape')
        self.assertEqual(E.compare_views((None, {'k': 1}), (None, {'k': 2}))[0]['field'], 'refusal')


if __name__ == '__main__':
    unittest.main()
