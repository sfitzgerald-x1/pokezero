"""Child process for the item_shared agreement test: install the fault (or none), then read the three readers' view of
a knocked-off Pokemon that received an item, after it returns by switch-in and by drag-in, all at the engine's December
revision (tests/test_gpu_engine_knocked_item_strip.py's witnesses):
- W, the compiled wire fold, and P, the belief ledger: (removed, current, revealed) of p1's Snorlax;
- D, the device public hooks on the engine's own steps: the carry's item_removed of the receiving member.
usage: python tests/a2_faults_item_child.py item_shared|none"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')]
name = sys.argv[1]
record = None
if name != 'none':
    from gpu_engine import a2_faults
    record = a2_faults.install(name)

import test_gpu_engine_knocked_item_strip as k

DEC = k.DECEMBER
wire = k.CompiledWireStripTests();type(wire).setUpClass()
base = k.PREFIX + k.KNOCK_P1 + k.TARGET_P1 + k.OUT_P1
lines = {'bench': base, 'switch': base + k.SWITCH_P1, 'drag': base + k.DRAG_P1}
W = {at: list(wire.fold(x, DEC)[0]['snorlax'][:3]) for at, x in lines.items()}
P = {at: list(wire.reference(x, DEC)[0]['snorlax']) for at, x in lines.items()}

device = k.DevicePossessionStripTests();type(device).setUpClass()
played = device.play()
names = [lane[0] for lane in k.LANES]
D = {back: k.DevicePossessionStripTests.facts(*played[3], names.index(f'target_{back}'), 1)[2] for back in ('switch', 'drag')}
D['bench'] = k.DevicePossessionStripTests.facts(*played[2], names.index('target_switch'), 1)[2]
print(json.dumps(dict(record=record, W=W, P=P, D=D)))
