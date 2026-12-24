"""Gen 3 batch W10 (M08) public surface. Nothing here was run by its author.

- Imprison's PRIVATE legal mask versus the OBSERVED request (WIRE-RULINGS M08.R1; restrictions.py WIRE CONTRACT 1): the
  public mask (transition.observed_action_mask) and maybeDisabled never depend on WHICH moves the opposing imprisoner
  knows, only on whether a living imprisoner is active; the private mask (transition.action_mask) does.
- The public volatile lines: the device public bag carries taunt / disable / torment / imprison / grudge
  (engine_device_public_hooks.derived_volatiles, transition's use-site device_public.volatile writes), Baton carries
  taunt and grudge only (baton_copy), and Spite's PP loss / Grudge's PP wipe are PP changes, not bag bits.
- The player-view request mask (request_view.request_mask / shown_mask, the 'request' switch-legality convention) shows
  the observed request, and a refused seat's retry the execution mask. Consumers on the declared 'execution' convention
  (request_view.require_execution_view) and the server's engine_legal field keep the execution mask by design.
"""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))

from test_gpu_engine_gen3_w10 import (GROWL, IMPRISON, IMPRISON_MOVE, TACKLE, TORMENT, GRUDGE,  # noqa: E402
                                      StepHarness, bits, merge, slot)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ImprisonPrivacyTests(StepHarness, unittest.TestCase):
    def lanes(self):
        """Side 1 [Tackle, Growl, Splash, Splash] in every lane. 0 imprisoner knows Tackle; 1 knows Growl; 2 knows
        neither; 3 no Imprison (control). Lanes 0-2 differ only in the imprisoner's private move set."""
        foe = merge(slot(1, 0, TACKLE), slot(1, 1, GROWL))
        empty = merge(slot(0, 2, 0), slot(0, 3, 0))
        return [(IMPRISON_MOVE, merge(foe, empty, bits(0, IMPRISON), slot(0, 1, TACKLE))),
                (IMPRISON_MOVE, merge(foe, empty, bits(0, IMPRISON), slot(0, 1, GROWL))),
                (IMPRISON_MOVE, merge(foe, empty, bits(0, IMPRISON), slot(0, 1, 0))),
                (IMPRISON_MOVE, merge(foe, empty, slot(0, 1, TACKLE)))]

    def test_private_mask_differs(self):
        private = np.asarray(self.t.action_mask(self.build(self.lanes()), self.table))[:, 1, :4]
        self.assertEqual(private.tolist(), [[False, True, True, True], [True, False, True, True],
                                            [True, True, True, True], [True, True, True, True]])

    def test_observed_request_does_not_leak(self):
        public, maybe = self.t.observed_action_mask(self.build(self.lanes()), self.table)
        public, maybe = np.asarray(public)[:, 1], np.asarray(maybe)[:, 1]
        for lane in (1, 2):
            np.testing.assert_array_equal(public[lane], public[0])
        self.assertEqual(public[0, :4].tolist(), [True] * 4)
        self.assertEqual(maybe.tolist(), [True, True, True, False])     # an active imprisoner, whatever it knows

    def test_switch_columns_are_unchanged(self):
        state = self.build(self.lanes())
        private = np.asarray(self.t.action_mask(state, self.table))
        public, _ = self.t.observed_action_mask(state, self.table)
        np.testing.assert_array_equal(np.asarray(public)[..., 4:], private[..., 4:])
        np.testing.assert_array_equal(np.asarray(public)[:, 0], private[:, 0])   # side 0 is not imprisoned

    def test_player_view_request_mask_uses_the_observed_request(self):
        """The player-view request mask (gpu_engine/request_view.request_mask, which the 'request' switch-legality
        collectors show the model) carries the OBSERVED move lanes: identical whatever the imprisoner knows, and equal to
        observed_action_mask's lanes; its switch lanes are unchanged."""
        from gpu_engine import request_view
        state = self.build(self.lanes())
        shown = np.asarray(request_view.request_mask(state, self.table))
        public, _ = self.t.observed_action_mask(state, self.table)
        np.testing.assert_array_equal(shown[..., :4], np.asarray(public)[..., :4])
        for lane in (1, 2):
            np.testing.assert_array_equal(shown[lane, 1, :4], shown[0, 1, :4])
        self.assertEqual(shown[0, 1, :4].tolist(), [True] * 4)
        # The private mask differs in lane 0 (Tackle hidden-disabled), so the request is not the private mask.
        private = np.asarray(self.t.action_mask(state, self.table))
        self.assertFalse(np.array_equal(shown[0, 1, :4], private[0, 1, :4]))

    def test_a_rejected_seat_is_shown_the_execution_mask(self):
        """request_view.shown_mask (WIRE-RULINGS M08.R1): a seat flagged as switch-refused this tick gets the
        execution mask's switch lanes (revealing a hidden trap) while its move lanes stay the observed request
        so a refused switch never leaks the foe's private Imprison set; an unflagged seat keeps the request."""
        import jax.numpy as jnp
        from gpu_engine import request_view
        state = self.build(self.lanes())
        flags = np.zeros((4, 2), bool);flags[0, 1] = True
        shown = np.asarray(request_view.shown_mask(state, self.table, jnp.asarray(flags)))
        private = np.asarray(self.t.action_mask(state, self.table))
        request = np.asarray(request_view.request_mask(state, self.table))
        np.testing.assert_array_equal(shown[0, 1, 4:], private[0, 1, 4:])
        np.testing.assert_array_equal(shown[0, 1, :4], request[0, 1, :4])
        self.assertEqual(shown[0, 1, :4].tolist(), [True, True, True, True])
        self.assertEqual(private[0, 1, :4].tolist(), [False, True, True, True])
        np.testing.assert_array_equal(shown[1, 1], request[1, 1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DispatchedStruggleTests(StepHarness, unittest.TestCase):
    def test_labels_name_struggle_where_the_step_dispatches_it(self):
        """request_law.dispatches_struggle (the collectors' executed-move label). Side 1: 0 only Status moves under Taunt;
        1 every slot shared with a living imprisoner; 2 no restriction. The step itself runs Struggle in 0 and 1. Without
        the restriction table only the visible PP / Disable / Choice / Encore surface counts."""
        from gpu_engine import request_law
        from gpu_engine.state import usable_moves
        from test_gpu_engine_gen3_w10 import LEAF, SPLASH, STRUGGLE
        shared = merge(slot(0, 1, TACKLE), bits(0, IMPRISON), {'moves': [((1, 0, k), TACKLE) for k in range(4)]})
        state = self.build([(SPLASH, LEAF('taunt_counter', 1, 2)), (SPLASH, shared), (SPLASH, {})])
        usable = usable_moves(state)
        got = np.asarray(request_law.dispatches_struggle(state, self.table.restrictions, usable=usable))
        self.assertEqual(got.tolist(), [[False, True], [False, True], [False, False]])
        self.assertFalse(np.asarray(request_law.dispatches_struggle(state, None, usable=usable)).any())
        after = self.play(state, self.chance(3))
        self.assertEqual(self.at(after, 'last_move', 1).tolist(), [STRUGGLE, STRUGGLE, SPLASH])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class EncoderRequestTests(unittest.TestCase):
    """The device encoder's request rows under Taunt and Torment (WIRE-RULINGS M08.R1): a visibly disabled slot is present
    with ACTIVE 0 (src/pokezero/showdown.py's action writer), Struggle is the only row when no slot is left, a hard lock
    wins, and a foe's Imprison changes nothing.

    The encoder fixture's dex has no M08 or Status move, so its tables carry an authored RestrictionTable that calls Surf
    (1) a Status move. Owner 0's active is physical 1 with moves [Surf 1, Body Slam 2]."""

    @classmethod
    def setUpClass(cls):
        from typing import NamedTuple
        import jax.numpy as j
        import test_gpu_engine_device_observation as fixture
        from gpu_engine import engine_device_observation as e, restrictions
        fixture.DeviceObservationTests.setUpClass()
        cls.fixture, cls.e = fixture.DeviceObservationTests(), e
        cls.State = NamedTuple('Restricted', [(n, object) for n in fixture.State._fields
                                              + ('recharge_counter', 'taunt_counter', 'last_move', 'volatile')])
        # The fixture vocabulary holds no M08 move, so compile_tables leaves the field None.
        assert cls.fixture.tables.restrictions is None
        cls.tables = cls.fixture.tables._replace(restrictions=restrictions.RestrictionTable(
            kind=j.zeros(4, j.int32), is_status=j.asarray([False, True, False, False]), canon=j.arange(4, dtype=j.int32),
            struggle=j.asarray(3, j.int32)))

    def state(self, *, side=0, taunt=0, volatile=0, last_move=0, charge=0):
        import jax.numpy as j
        s = self.fixture.facts(b=1)[0]
        leaf = lambda value, dtype=j.int32: j.zeros((1, 2, 6), dtype).at[0, side, 1].set(value)
        return self.State(**s._replace(charge_move=leaf(charge))._asdict(), recharge_counter=leaf(0),
                          taunt_counter=leaf(taunt), last_move=leaf(last_move), volatile=leaf(volatile, j.uint32))

    def encode(self, state, tables=None):
        _, public, owners, legal = self.fixture.facts(b=1)
        return self.e.encode(state, public, self.tables if tables is None else tables, observer_sides=owners,
                             legal_action_mask=legal)

    def rows(self, out, name):
        return np.asarray(out.numeric_features)[0, 13:17, self.e._index(name)].tolist()

    def assert_same(self, a, b):
        import jax
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    def test_visible_restrictions_disable_their_slot_only(self):
        for label, edit, active in (('none', {}, [1, 1, 0, 0]), ('taunt', dict(taunt=1), [0, 1, 0, 0]),
                                    ('torment', dict(volatile=TORMENT, last_move=2), [1, 0, 0, 0]),
                                    ('torment, no record', dict(volatile=TORMENT), [1, 1, 0, 0])):
            with self.subTest(label):
                out = self.encode(self.state(**edit))
                self.assertEqual(self.rows(out, 'PRESENT'), [1, 1, 0, 0])
                self.assertEqual(self.rows(out, 'ACTIVE'), active)

    def test_no_slot_left_shows_struggle_alone(self):
        out = self.encode(self.state(taunt=1, volatile=TORMENT, last_move=2))
        self.assertEqual((self.rows(out, 'PRESENT'), self.rows(out, 'ACTIVE')), ([1, 0, 0, 0], [1, 0, 0, 0]))
        self.assertEqual(int(out.categorical_ids[0, 13, 0]), self.fixture.catalog.vocabulary.encode('move:struggle'))

    def test_a_hard_lock_wins(self):
        self.assert_same(self.encode(self.state(charge=1)), self.encode(self.state(charge=1, taunt=1)))

    def test_neutral_leaves_and_every_foe_leaf_change_nothing(self):
        """The foe's Imprison is hidden from this request; its own Taunt and Torment are not the owner's."""
        plain = self.encode(self.fixture.facts(b=1)[0], tables=self.fixture.tables)
        for state in (self.state(), self.state(side=1, volatile=IMPRISON),
                      self.state(side=1, taunt=1, volatile=TORMENT, last_move=2)):
            self.assert_same(plain, self.encode(state))


class PublicLineTests(unittest.TestCase):
    """Literal registration of the public lines (no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.hooks = (ROOT / 'gpu_engine' / 'engine_device_public_hooks.py').read_text(encoding='utf-8')
        cls.transition = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')

    def test_tracked_names(self):
        from pokezero.showdown import TRACKED_VOLATILES
        for name in ('taunt', 'disable', 'torment', 'imprison', 'grudge'):
            self.assertIn(name, TRACKED_VOLATILES, name)

    def test_use_site_writes(self):
        for side, name, flag in (('foe', 'taunt', '_w10_taunt_start.started'), ('foe', 'torment', '_w10_torment.started'),
                                 ('foe', 'disable', '_w10_disable.succeeded'),
                                 ('side', 'imprison', '_w10_imprison.started'),
                                 ('side', 'grudge', '_w10_grudge_set.started')):
            self.assertIn(f"device_public.volatile(_device_public,work,{side},'{name}',{flag},{flag})", self.transition)

    def test_derived_bag_and_baton_carry(self):
        start = self.hooks.index('def derived_volatiles(')
        end = self.hooks.index('def weather(', start)
        body = self.hooks[start:end]
        for name in ("('taunt',", "('disable',", "('torment',", "('imprison',", "('grudge',"):
            self.assertIn(name, body, name)
        start = self.hooks.index('def baton_copy(')
        names_start = self.hooks.index('names={', start)
        names_end = self.hooks.index('}', names_start) + 1
        block = self.hooks[names_start:names_end]
        self.assertIn("'taunt'", block);self.assertIn("'grudge'", block)
        for absent in ("'disable'", "'torment'", "'imprison'"):
            self.assertNotIn(absent, block, absent)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PublicStateTests(StepHarness, unittest.TestCase):
    """The state the public lines are derived from, after a real step: Spite and Grudge change PP only; Torment and
    Grudge set their bits; no restriction writes a bit outside 20-22."""

    def test_bits_stay_in_their_allocation(self):
        from test_gpu_engine_gen3_w10 import GRUDGE_MOVE, TORMENT_MOVE
        s = self.play(self.build([(TORMENT_MOVE, {}), (GRUDGE_MOVE, {})]), self.chance(2))
        self.assertEqual(int(np.asarray(s.volatile)[0, 1, 0]) & ~(TORMENT | GRUDGE), 0)
        self.assertEqual(int(np.asarray(s.volatile)[0, 1, 0]) & TORMENT, TORMENT)
        self.assertEqual(int(np.asarray(s.volatile)[1, 0, 0]) & GRUDGE, GRUDGE)
        self.assertEqual(int(np.asarray(s.volatile)[1, 0, 0]) & ~GRUDGE & ((1 << 23) - (1 << 20)), 0)


if __name__ == '__main__':
    unittest.main()
