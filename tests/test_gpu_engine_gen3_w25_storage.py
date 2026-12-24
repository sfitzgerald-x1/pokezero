"""W25 storage contracts, checked directly from source without importing the runtime."""
import ast
from pathlib import Path
import unittest

from tests.test_gpu_engine_gen3_int_wave1_manifest import module_constants

ENGINE = Path(__file__).resolve().parents[1] / 'gpu_engine'
RECORD = ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker')
STREAMS = ('caller_pick_draws', 'metronome_draws')


class CallerStorageTests(unittest.TestCase):
    def test_only_the_current_layout_carries_the_complete_record_and_streams(self):
        storage = module_constants((ENGINE / 'finite_gameplay_comparison.py').read_text())
        schemas = storage['STATE_SCHEMAS']
        self.assertEqual((len(schemas), len(set(schemas))), (22, 22))
        self.assertEqual(schemas[1], storage['PRE_CALLER_FIELDS'])
        self.assertEqual(storage['CALLER_FIELDS'], RECORD + STREAMS)
        self.assertEqual(schemas[0], schemas[1] | set(RECORD + STREAMS))
        for older in schemas[1:]:
            self.assertTrue(older.isdisjoint(RECORD + STREAMS))

    def test_snapshot_fills_and_stream_order(self):
        gate = ast.parse((ENGINE / 'table_gate.py').read_text())
        leaves = next(n.value for n in gate.body if isinstance(n, ast.Assign)
                      and ast.unparse(n.targets[0]) == '_PRESCRIBED_ADDED_LEAVES')
        self.assertEqual(ast.literal_eval(leaves)[-6:], (
            ('state.last_attacked_move', (2, 6), 'int32', 0),
            ('state.last_attacker', (2, 6), 'int32', -1),
            ('state.prev_attacked_move', (2, 6), 'int32', 0),
            ('state.prev_attacker', (2, 6), 'int32', -1),
            ('state.caller_pick_draws', (2,), 'int32', 0),
            ('state.metronome_draws', (2,), 'int32', 0),
        ))
        tail = module_constants((ENGINE / 'phase_d_tail.py').read_text())
        self.assertEqual(tail['SAVED_OPERANDS'][-2:], tuple(zip(STREAMS, ('caller_pick', 'metronome'))))
