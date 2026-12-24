"""Gen 3 batch W24 (PROVISIONAL, written ahead): the public side of M10 and last_item.

- The device carry: every M10 line this carry cannot yet project (Recycle's -item or -fail, Thief's / Covet's
  -enditem [silent] + -item, Trick's Mail -fail) refuses its lane by name (engine_device_public_hooks.w24_unprojected,
  BAD_PUBLIC_VALUE), never a silent drop; Sticky Hold's -activate against Thief / Covet reveals the ability.
- The last consumed item is public (g09 item state): every eat prints -enditem|X|Item|[eat], every use a bare
  -enditem|X|Item, and Recycle its -item|X|Item|[from] move: Recycle (sim/pokemon.ts:1791-1866; data/moves.ts:14826-14846).
  constructor_worlds.line_facts reads LineFacts.last_item from those lines and complete_carry writes it into each world
  (fix_last_item), refusing (LAST_ITEM_UNAVAILABLE) rather than inventing an empty history.
- The simulator comparison: effect_probe.cjs snapshots lastItem and effect_probe.compare_lane compares it with the
  active position's last_item (move_proof_contract.COMPARED names it).

Nothing in this file has been run by its author (written without a shell).
"""
import ast
from collections import namedtuple
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))

LINES = ['|switch|p1a: Lax|Snorlax, L71, M|100/100', '|switch|p2a: Bird|Zapdos, L76|100/100', '|turn|1',
         '|move|p1a: Lax|Splash|p1a: Lax', '|-enditem|p1a: Lax|Lum Berry|[eat]', '|upkeep', '|turn|2']
RECYCLE = ['|move|p1a: Lax|Recycle|p1a: Lax', '|-item|p1a: Lax|Lum Berry|[from] move: Recycle', '|upkeep', '|turn|3']
HERB = ['|move|p2a: Bird|Splash|p2a: Bird', '|-enditem|p2a: Bird|White Herb', '|upkeep', '|turn|4']
REMOVALS = ['|move|p1a: Lax|Thief|p2a: Bird', '|-enditem|p2a: Bird|Leftovers|[silent]|[from] move: Thief|[of] p1a: Lax',
            '|-item|p1a: Lax|Leftovers|[from] move: Thief|[of] p2a: Bird',
            '|move|p2a: Bird|Knock Off|p1a: Lax', '|-enditem|p1a: Lax|Leftovers|[from] move: Knock Off|[of] p2a: Bird',
            '|upkeep', '|turn|5']
ITEM_NAMES = ['_none', '#noeffect', 'leftovers', 'lumberry', 'whiteherb']


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == name]


class DeviceHookSourceTests(unittest.TestCase):
    """transition.py's device calls for M10 (no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))

    def test_every_unprojected_m10_line_refuses_its_lane(self):
        masks = sorted(ast.unparse(c.args[1]) for c in _calls(self.tree, 'w24_unprojected'))
        self.assertEqual(masks, sorted(['_trick_mail', '_recycle.restored | _recycle.failed', '_take.taken']))

    def test_sticky_hold_against_a_take_reveals_the_ability(self):
        reveals = [ast.unparse(c) for c in _calls(self.tree, 'reveal_ability')]
        self.assertIn('device_public.reveal_ability(_device_public, work, foe, _take.sticky_blocked)', reveals)

    def test_the_hook_marks_bad_public_value(self):
        hooks = ast.parse((ROOT / 'gpu_engine' / 'engine_device_public_hooks.py').read_text(encoding='utf-8'))
        hook = next(n for n in ast.walk(hooks) if isinstance(n, ast.FunctionDef) and n.name == 'w24_unprojected')
        self.assertIn('tr.BAD_PUBLIC_VALUE', ast.unparse(hook))


class LineFactsTests(unittest.TestCase):
    """LineFacts.last_item per side from the public lines (the last consumed item is public)."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import constructor_worlds
        cls.cw = constructor_worlds

    def facts(self, lines, owner=0):
        return self.cw.line_facts(lines, owner).last_item

    def test_eat_use_and_recycle(self):
        self.assertEqual(self.facts(LINES), ('lumberry', ''))
        self.assertEqual(self.facts(LINES, owner=1), ('lumberry', ''))          # public: the same for either owner
        self.assertEqual(self.facts(LINES + RECYCLE), ('', ''))
        self.assertEqual(self.facts(LINES + RECYCLE + HERB), ('', 'whiteherb'))

    def test_removals_never_set_it(self):
        self.assertEqual(self.facts(LINES[:3] + REMOVALS), ('', ''))
        self.assertEqual(self.facts(LINES + REMOVALS), ('lumberry', ''))

    def test_the_position_keeps_it_across_a_switch(self):
        switch = ['|switch|p1a: Muk|Muk, L84, M|100/100', '|upkeep', '|turn|3']
        self.assertEqual(self.facts(LINES + switch), ('lumberry', ''))

    def test_default_is_empty(self):
        self.assertEqual(self.cw.LineFacts((), None).last_item, ('', ''))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FixLastItemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import constructor_worlds
        cls.cw = constructor_worlds
        cls.tables = constructor_worlds._table(np.zeros((2, 2), np.int32), species_names=['', 'snorlax'],
                                               item_names=ITEM_NAMES, simulator_revision=None)

    def facts(self, last):
        return self.cw.LineFacts((), None, last_item=last)

    def test_writes_the_line_item(self):
        import jax.numpy as j
        S = namedtuple('S', 'item last_item')
        state = S(j.zeros((1, 2, 6), j.int32), j.zeros((1, 2), j.int32))
        out = self.cw.fix_last_item(state, 0, self.facts(('lumberry', 'whiteherb')), self.tables)
        self.assertEqual(np.asarray(out.last_item).tolist(), [[3, 4]])
        again = self.cw.fix_last_item(out, 0, self.facts(('lumberry', 'whiteherb')), self.tables)
        self.assertIs(again, out)                                              # a second pass is a no-op

    def test_refusals(self):
        import jax.numpy as j
        S = namedtuple('S', 'item last_item')
        state = S(j.zeros((1, 2, 6), j.int32), j.zeros((1, 2), j.int32))
        with self.assertRaises(self.cw.LastItemUnavailable):
            self.cw.fix_last_item(state, 0, self.facts(('sitrusberry', '')), self.tables)
        Legacy = namedtuple('Legacy', 'item')
        with self.assertRaisesRegex(self.cw.LastItemUnavailable, 'LAST_ITEM_LEAF_REQUIRED'):
            self.cw.fix_last_item(Legacy(j.zeros((1, 2, 6), j.int32)), 0, self.facts(('lumberry', '')), self.tables)
        legacy = Legacy(j.zeros((1, 2, 6), j.int32))
        self.assertIs(self.cw.fix_last_item(legacy, 0, self.facts(('', '')), self.tables), legacy)   # no leaf, no claim
        self.assertIs(self.cw.fix_last_item(legacy, 0, None, self.tables), legacy)

    def test_symmetric_zero_when_the_lines_show_no_consumption(self):
        """Review fix 7: a position the lines show nothing eaten or used for is written 0, not left as found."""
        import jax.numpy as j
        S = namedtuple('S', 'item last_item')
        stale = S(j.zeros((1, 2, 6), j.int32), j.asarray([[5, 4]], j.int32))
        out = self.cw.fix_last_item(stale, 0, self.facts(('', '')), self.tables)
        self.assertEqual(np.asarray(out.last_item).tolist(), [[0, 0]])
        out = self.cw.fix_last_item(stale, 0, self.facts(('lumberry', '')), self.tables)
        self.assertEqual(np.asarray(out.last_item).tolist(), [[3, 0]])
        zero = S(j.zeros((1, 2, 6), j.int32), j.zeros((1, 2), j.int32))
        self.assertIs(self.cw.fix_last_item(zero, 0, self.facts(('', '')), self.tables), zero)   # already 0: unchanged

    def test_without_lines_only_a_proven_zero_history_stands(self):
        """Review fix 7: facts None (a request without lines) proves 0 only from the state itself (a fresh or never-started
        root); a started root is refused by name, as is a state without the progress leaves."""
        import jax.numpy as j
        S = namedtuple('S', 'item last_item turn entry_pending done')
        base = dict(item=j.zeros((1, 2, 6), j.int32), last_item=j.zeros((1, 2), j.int32))
        fresh = S(**base, turn=j.zeros((1,), j.int32), entry_pending=j.ones((1, 2), bool), done=j.zeros((1,), bool))
        self.assertIs(self.cw.fix_last_item(fresh, 0, None, self.tables), fresh)
        template = S(**base, turn=j.zeros((1,), j.int32), entry_pending=j.zeros((1, 2), bool), done=j.ones((1,), bool))
        self.assertIs(self.cw.fix_last_item(template, 0, None, self.tables), template)
        stale = template._replace(last_item=j.asarray([[5, 0]], j.int32))   # a proven-zero root carrying a stale value
        self.assertEqual(np.asarray(self.cw.fix_last_item(stale, 0, None, self.tables).last_item).tolist(), [[0, 0]])
        started = S(**base, turn=j.asarray([3], j.int32), entry_pending=j.zeros((1, 2), bool), done=j.zeros((1,), bool))
        with self.assertRaisesRegex(self.cw.LastItemUnavailable, 'LAST_ITEM_LINES_REQUIRED'):
            self.cw.fix_last_item(started, 0, None, self.tables)
        entered = started._replace(turn=j.zeros((1,), j.int32))          # turn 0, entries made: an entry eat is possible
        with self.assertRaisesRegex(self.cw.LastItemUnavailable, 'LAST_ITEM_LINES_REQUIRED'):
            self.cw.fix_last_item(entered, 0, None, self.tables)
        Bare = namedtuple('Bare', 'item last_item')
        with self.assertRaisesRegex(self.cw.LastItemUnavailable, 'LAST_ITEM_LINES_REQUIRED'):
            self.cw.fix_last_item(Bare(**base), 0, None, self.tables)
        # With lines the same started root completes (nothing eaten: 0).
        self.assertIs(self.cw.fix_last_item(started, 0, self.facts(('', '')), self.tables), started)

    def test_named_completion_refusal(self):
        self.assertEqual(self.cw._completion_kind(self.cw.LastItemUnavailable('x')), 'LAST_ITEM_UNAVAILABLE')


class SimulatorComparisonTests(unittest.TestCase):
    """The comparator reads lastItem (no simulator run here)."""

    def test_snapshot_and_compare(self):
        cjs = (ROOT / 'gpu_engine' / 'effect_probe.cjs').read_text(encoding='utf-8')
        self.assertIn("last_item:p.lastItem || ''", cjs)
        probe = (ROOT / 'gpu_engine' / 'effect_probe.py').read_text(encoding='utf-8')
        self.assertIn("check(p + 'last_item', mon['last_item'], held_last)", probe)

    def test_contract_names_it(self):
        from gpu_engine import move_proof_contract
        self.assertIn('last item', move_proof_contract.COMPARED[0])


if __name__ == '__main__':
    unittest.main()
