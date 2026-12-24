"""Gen 3 batch W18 (F-CRIT): public view of Focus Energy and of the crit_third stream.

What is wired (READ in gpu_engine/transition.py, the Focus Energy block after Destiny Bond):
- the device public bag bit 'focusenergy' (public_active.NAMES, from pokezero.showdown.TRACKED_VOLATILES) is written from
  the actual bit 9 on every Focus Energy use (engine_device_public_hooks.volatile), and follows a Baton Pass (baton_copy);
- the CPU public lifecycle trace marks every Focus Energy use UNKNOWN (fail closed, as Destiny Bond): no owning receipt
  exists yet for '-start|X|move: Focus Energy' or the repeat '-fail'. The ruling's "public start line kept", "Baton Pass
  silent" and "repeat fail line" receipts are therefore NOT PROVED here (REVIEWER NEEDED; listed, not skipped, because the
  nightly component tier refuses any skipped test);
- crit_third never reaches a public tracker: it is an engine chance input and a saved state leaf only.

Run:
    python -B -m pytest tests/test_gpu_engine_gen3_w18_public.py
"""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.transition = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')

    def test_focus_energy_writes_the_device_bag_bit(self):
        self.assertIn("device_public.volatile(_device_public,work,side,'focusenergy',", self.transition)

    def test_focus_energy_fails_closed_on_the_cpu_trace(self):
        start = self.transition.index('_fe_use=acts & table.critical.focus_energy[move]')
        block = self.transition[start:start + 1200]
        self.assertIn('status_callbacks.unknown(_public_trace,_fe_use)', block)

    def test_crit_third_is_not_a_public_tracker(self):
        hooks = (ROOT / 'gpu_engine' / 'engine_device_trackers.py').read_text(encoding='utf-8')
        self.assertNotIn('crit_third', hooks)
        public = (ROOT / 'gpu_engine' / 'engine_device_public_hooks.py').read_text(encoding='utf-8')
        self.assertNotIn('crit_third', public)

    def test_the_adapter_reads_crit_third_only_at_the_getdamage_roll(self):
        hooks = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        reads = [i for i in range(len(hooks)) if hooks.startswith('c.crit_third[', i)]
        self.assertEqual(len(reads), 1)
        gate = hooks.rindex("if(from.includes('getDamage')&&n===1&&d===3){", 0, reads[0])
        # The read is inside that branch: no other random-call branch opens between the gate and the read.
        self.assertNotIn('if(from.includes(', hooks[gate + 1:reads[0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BagNameTests(unittest.TestCase):
    def test_focusenergy_is_a_tracked_bag_column(self):
        from gpu_engine.public_active import NAMES
        self.assertIn('focusenergy', NAMES)

    def test_the_device_bag_follows_a_baton_pass_like_the_host_parser(self):
        """Wave-9 integration: baton_copy carries the bag entry, as pokezero.showdown._BATON_PASS_TRANSFERRED_VOLATILES does
        and as baton.py carries the actual bit. Lane 0 a Baton Pass to physical 1; lane 1 an ordinary switch: nothing."""
        import jax.numpy as j
        import numpy as np
        import test_gpu_engine_gen3_w13_public as w13_public
        from gpu_engine import engine_device_public_hooks as h
        from pokezero.showdown import _BATON_PASS_TRANSFERRED_VOLATILES
        self.assertIn('focusenergy', _BATON_PASS_TRANSFERRED_VOLATILES)
        s = w13_public._hook_state(2);yes = j.ones(2, bool);zero = j.zeros(2, j.int32)
        c = h.volatile(h.initialize(s), s, 0, 'focusenergy', yes, yes)
        passed = s._replace(active=s.active.at[:, 0].set(1))
        c = h.install(c, passed, 0, yes)
        c = h.baton_copy(c, passed, 0, zero, j.asarray([True, False]))
        c = h.withdraw(c, passed, 0, zero, yes)
        slot = np.asarray(c.trackers.physical_to_public)[:, 0, 1]
        bag = np.asarray(c.trackers.public_volatiles)[np.arange(2), 0, slot]
        self.assertEqual(bag[:, h.VOLATILE_NAMES.index('focusenergy')].tolist(), [True, False])


if __name__ == '__main__':
    unittest.main()
