"""Gen 3 batch W09 (WIRE-RULINGS I1 rule 5; PROVISIONAL): the I1 berries' traced refusal and device public writes.

The simulator's lines (Showdown 24c80eef): a status berry or Persim prints -enditem|X|<berry>|[eat] (eatItem,
sim/pokemon.ts:1791-1832), then -curestatus|X|<status>|[msg] (cureStatus, :1697-1705) or -end|X|confusion
(removeVolatile); a sleep cure also ends Nightmare (-end|X|Nightmare|[silent]). Leppa prints -enditem|X|Leppa Berry|[eat]
then -activate|X|item: Leppa Berry|<move>|[consumed] (data/items.ts:3372-3396).

What W09 writes: no new receipt kind. A traced (lifecycle) lane that eats is refused with
engine_status_callbacks.unknown. The device carry writes the eat through the existing item_changes hook (the -enditem,
the cure via observe, the confusion end) and the Nightmare end through _nightmare_sync's volatile hook; the two lines it
cannot project are refused by name through the one appended hook, engine_device_public_hooks.w09_unprojected: Leppa's
-activate (no PP-restore writer; the Python observer makes own PP unavailable after it) and every line of the residual
action's closing Update (printed after |upkeep, after turn_end's observation order). Nothing is dropped silently.

Nothing in this file has been run by its author.
"""
import ast
import sys
import unittest
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w09 as w09  # noqa: E402
from test_gpu_engine_gen3_w09 import (  # noqa: E402
    HAS_JAX, SPLASH, CHERI, CHESTO, PERSIM, LEPPA, LEFTOVERS, PAR, SLP, NIGHTMARE, own, own_slots, merge)


class FakeDevice:
    """Records the transition's device hook calls (operands as numpy)."""

    def __init__(self):
        self.calls = []

    def item_changes(self, c, before, after, use):
        self.calls.append(('item_changes', np.asarray(use).tolist(), np.asarray(before.item)[:, 0, 0].tolist(),
                           np.asarray(after.item)[:, 0, 0].tolist(), np.asarray(after.confusion_counter)[:, 0, 0].tolist()))
        return c

    def w09_unprojected(self, c, use):
        self.calls.append(('w09_unprojected', np.asarray(use).tolist()))
        return c

    def volatile(self, c, state, side, name, value, use):
        self.calls.append(('volatile', side, name, np.asarray(use).tolist()))
        return c

    def named(self, name):
        return [call for call in self.calls if call[0] == name]


class Tape(NamedTuple):
    refusal: object


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DevicePublicTests(w09.W09Harness, unittest.TestCase):
    def run_update(self, lanes, eligible=True):
        from gpu_engine import transition
        fake = FakeDevice()
        s = self.build(lanes)
        with mock.patch.object(transition, 'device_public', fake):
            out = transition._w09_update(s, self.table, eligible, _device_public=object())
        return s, out, fake

    def test_status_berry_eat_goes_through_item_changes(self):
        _, out, fake = self.run_update([(SPLASH, own(item=CHERI, status=PAR)), (SPLASH, own(item=LEFTOVERS, status=PAR))])
        changes = fake.named('item_changes')
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0][1], [True, False])
        self.assertEqual(changes[0][2], [CHERI, LEFTOVERS])
        self.assertEqual(changes[0][3], [0, LEFTOVERS])
        self.assertEqual(fake.named('w09_unprojected'), [('w09_unprojected', [False, False])])

    def test_persim_end_confusion_is_visible_to_item_changes(self):
        _, out, fake = self.run_update([(SPLASH, own(item=PERSIM, confusion_counter=3))])
        change = fake.named('item_changes')[0]
        self.assertEqual((change[1], change[4]), ([True], [0]))

    def test_leppa_activate_is_refused_by_name(self):
        _, out, fake = self.run_update([(SPLASH, merge(own(item=LEPPA), own_slots('pp', (0, 7, 7, 7)))),
                                        (SPLASH, merge(own(item=LEPPA), own_slots('pp', (5, 7, 7, 7))))])
        self.assertEqual(fake.named('w09_unprojected'), [('w09_unprojected', [True, False])])
        self.assertEqual(fake.named('item_changes')[0][1], [True, False])

    def test_chesto_ends_nightmare_publicly(self):
        _, out, fake = self.run_update([(SPLASH, own(item=CHESTO, status=SLP, status_counter=3, volatile=NIGHTMARE))])
        ended = [call for call in fake.named('volatile') if call[2] == 'nightmare' and call[1] == 0]
        self.assertEqual(len(ended), 1)
        self.assertEqual(ended[0][3], [True])

    def test_no_table_writes_nothing(self):
        from gpu_engine import transition
        fake = FakeDevice()
        s = self.build([(SPLASH, own(item=CHERI, status=PAR))])
        with mock.patch.object(transition, 'device_public', fake):
            transition._w09_update(s, self.table._replace(berries=None), True, _device_public=object())
        self.assertEqual(fake.calls, [])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TracedRefusalTests(w09.W09Harness, unittest.TestCase):
    def test_eating_lanes_are_refused_unknown(self):
        import jax.numpy as j
        from gpu_engine import engine_status_callbacks as status_callbacks
        s = self.build([(SPLASH, own(item=CHERI, status=PAR)), (SPLASH, own(item=LEFTOVERS, status=PAR)),
                        (SPLASH, merge(own(item=LEPPA), own_slots('pp', (0, 7, 7, 7))))])
        tape = Tape(j.zeros(3, j.int32))
        out, tape = self.t._w09_update(s, self.table, True, tape)
        refusal = np.asarray(tape.refusal)
        unknown = status_callbacks.UNKNOWN_STATUS
        self.assertEqual([bool(int(r) & unknown) for r in refusal], [True, False, True])
        self.assertEqual(np.asarray(out.item)[:, 0, 0].tolist(), [0, LEFTOVERS, 0])

    def test_no_table_returns_the_tape_unchanged(self):
        import jax.numpy as j
        s = self.build([(SPLASH, own(item=CHERI, status=PAR))])
        tape = Tape(j.zeros(1, j.int32))
        out, back = self.t._w09_update(s, self.table._replace(berries=None), True, tape)
        self.assertIs(back, tape)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HookTests(unittest.TestCase):
    def test_w09_unprojected_marks_bad_public_value(self):
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as hooks
        from gpu_engine import engine_device_trackers as tr

        class T(NamedTuple):
            error: object
        c = hooks.Context(T(j.zeros(3, j.int32)))
        c = hooks.w09_unprojected(c, np.asarray([True, False, True]))
        self.assertEqual(np.asarray(c.trackers.error).tolist(), [tr.BAD_PUBLIC_VALUE, 0, tr.BAD_PUBLIC_VALUE])

    def test_active_change_mask(self):
        from gpu_engine import transition
        h = w09.W09Harness
        h.setUpClass()
        harness = h()
        a = harness.build([(SPLASH, own(item=CHERI)), (SPLASH, own(item=CHERI))])
        b = a._replace(item=a.item.at[0, 0, 0].set(0))
        self.assertEqual(np.asarray(transition._w09_active_change(a, b)).tolist(), [True, False])


class SourceTests(unittest.TestCase):
    """No JAX: the hook is appended once and used at exactly its two places; the post-residual Update writes no device
    hook of its own."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)
        cls.hooks = (ROOT / 'gpu_engine' / 'engine_device_public_hooks.py').read_text(encoding='utf-8')

    def test_hook_appended_last_and_names_both_uses(self):
        tree = ast.parse(self.hooks)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        self.assertEqual(functions[-1].name, 'w09_unprojected')
        doc = ast.get_docstring(functions[-1])
        self.assertIn('-activate|X|item: Leppa Berry|<move>|[consumed]', doc)
        self.assertIn('|upkeep', doc)

    def test_hook_call_sites(self):
        calls = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == 'w09_unprojected']
        self.assertEqual(sorted(ast.unparse(c.args[1]) for c in calls),
                         sorted(['_w09_leppa', '_w09_post_residual & _w09_active_change(_w09_residual_before, work)']))

    def test_post_residual_updates_pass_no_device_context(self):
        for name in ('_lum_update', '_w09_update'):
            for node in ast.walk(self.tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
                        and len(node.args) > 2 and ast.unparse(node.args[2]) == '_w09_post_residual'):
                    self.assertNotIn('_device_public', {k.arg for k in node.keywords}, ast.unparse(node))

    def test_traced_refusal_uses_status_unknown(self):
        fn = next(n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef) and n.name == '_w09_update')
        text = ast.unparse(fn)
        self.assertIn('status_callbacks.unknown(_status_trace, _w09_eaten)', text)
        self.assertIn('device_public.item_changes(_device_public, _device_before, state, _w09_eaten)', text)


if __name__ == '__main__':
    unittest.main()
