"""Gen 3 batch W10 (M08) public surface. Nothing here was run by its author.

- Imprison's PRIVATE legal mask versus the OBSERVED request (WIRE-RULINGS M08.R1; restrictions.py WIRE CONTRACT 1): the
  public mask (transition.observed_action_mask) and maybeDisabled never depend on WHICH moves the opposing imprisoner
  knows, only on whether a living imprisoner is active; the private mask (transition.action_mask) does.
- The public volatile lines: the device public bag carries taunt / disable / torment / imprison / grudge
  (engine_device_public_hooks.derived_volatiles, transition's use-site device_public.volatile writes), Baton carries
  taunt and grudge only (baton_copy), and Spite's PP loss / Grudge's PP wipe are PP changes, not bag bits.
- The player-view request mask (request_view.request_mask / shown_mask, the 'request' switch-legality convention) shows
  the observed request, and a refused seat's retry the execution mask's switch lanes or, after a hidden Imprison refusal,
  the request without the refused slot (CollectorImprisonRetryTests, through both training collectors). Consumers on the declared 'execution' convention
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

    def test_a_refused_move_discloses_its_own_slot_only(self):
        """request_view.imprison_rejection (sim/side.ts:741-771). Side 1 chooses: 0 Tackle, imprisoned: refused, slot 0
        disclosed; 1 Tackle, but the foe knows Growl: accepted, and Growl's slot is not disclosed; 2 / 3 accepted. A
        switch action, an ineligible seat and a table without restrictions refuse nothing."""
        import jax.numpy as jnp
        from types import SimpleNamespace
        from gpu_engine import request_view
        state = self.build(self.lanes())
        yes, zero = jnp.ones((4, 2), bool), jnp.zeros((4, 2), jnp.int32)
        rejected, disclosed = request_view.imprison_rejection(state, self.table, yes, zero)
        self.assertEqual(np.asarray(rejected).tolist(), [[False, True]] + [[False, False]] * 3)
        want = np.zeros((4, 2, 4), bool);want[0, 1, 0] = True
        np.testing.assert_array_equal(np.asarray(disclosed), want)
        for eligible, action, table in ((yes, zero + 4, self.table), (~yes, zero, self.table),
                                        (yes, zero, SimpleNamespace(combat=None))):
            rejected, disclosed = request_view.imprison_rejection(state, table, eligible, action)
            self.assertFalse(np.asarray(rejected).any() or np.asarray(disclosed).any())

    def test_evaluation_retries_accumulate_without_disclosing_the_next_slot(self):
        from types import SimpleNamespace
        import jax.numpy as j
        from gpu_engine import mixture_evaluation_device as mixture, v2_engine_evaluation_device as v2, request_view
        state = self.build([(IMPRISON_MOVE, merge(bits(0, IMPRISON), slot(0, 1, TACKLE), slot(0, 2, GROWL),
                                                slot(0, 3, 0), slot(1, 0, TACKLE), slot(1, 1, GROWL)))])
        yes = j.ones((1, 2), bool)
        deciding = j.asarray([[False, True]])  # seat zero already committed
        for module in (v2, mixture):
            batch = SimpleNamespace(switch_rejected=deciding, known_disabled=j.zeros((1, 2, 4), bool))
            for index in range(3):
                shown = request_view.shown_mask(state, self.table, batch.switch_rejected, batch.known_disabled)
                self.assertEqual(shown[0, 1, :4].tolist(), [i >= index for i in range(4)])
                ok = j.asarray([[True, index == 2]])
                retry, switches, disabled, rejected = module._retry_choices(
                    batch, state, self.table, j.asarray([[0, index]]), yes, deciding, ~yes, yes, ok, yes[:, 0])
                self.assertEqual(rejected.tolist(), [index < 2])
                self.assertEqual(retry.tolist(), [[False, index < 2]])
                self.assertEqual(switches.tolist(), deciding.tolist())
                self.assertEqual(disabled[0, 1].tolist(), [i <= index and i < 2 for i in range(4)])
                batch.known_disabled = disabled

    def test_shown_mask_removes_known_slots_and_never_empties_a_request(self):
        """Lane 0 slot 0 known: only it leaves the request. Lane 1 every slot known (the simulator never gets there):
        slot 0, Struggle, stays. Lanes 2 / 3 nothing known: the plain request."""
        import jax.numpy as jnp
        from gpu_engine import request_view
        state, flags = self.build(self.lanes()), jnp.zeros((4, 2), bool)
        known = np.zeros((4, 2, 4), bool);known[0, 1, 0] = True;known[1, 1] = True
        plain = np.asarray(request_view.shown_mask(state, self.table, flags))
        shown = np.asarray(request_view.shown_mask(state, self.table, flags, jnp.asarray(known)))
        self.assertEqual(shown[0, 1, :4].tolist(), [False, True, True, True])
        self.assertEqual(shown[1, 1, :4].tolist(), [True, False, False, False])
        np.testing.assert_array_equal(shown[2:], plain[2:])
        np.testing.assert_array_equal(shown[:, 0], plain[:, 0])
        np.testing.assert_array_equal(shown[..., 4:], plain[..., 4:])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class CollectorImprisonRetryTests(StepHarness, unittest.TestCase):
    """A shown-legal move refused by a foe's hidden Imprison, end to end through BOTH compiled collectors
    (v5_device_rollout.make_collector and v2_collector.RefillCollector): the real masks, restriction table and
    transition.step_with_chance. The actor, the encoder and the admission check are authored, and the public carry is held
    fixed (step_with_public's own CPU compile is too large here; tests/test_gpu_engine_gen3_r4.py).

    Side 1 always picks its lowest legal slot, side 0 a random legal move; three requests per game. Side 0's active holds
    the IMPRISON bit unless stated:
      0 shares Tackle: slot 0 refused, slot 1 executes; the next turn's request is whole again, so slot 0 is refused again.
      1 shares Tackle and Growl: slots 0 and 1 refused in turn, slot 2 executes.
      2 shares every move: no refusal, the first choice becomes Struggle (sim/side.ts:709-720).
      3 as 1 without the bit (control).
      4 a faulty encoder shows side 1's slot 0, which has no PP: not a simulator refusal, so the game ends REFUSED."""

    GAMES, TICKS = 5, 3

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from dataclasses import replace
        from tests.test_gpu_engine_v2_collector import StandInObservationTables
        from unittest.mock import patch
        import jax.numpy as j
        import test_gpu_engine_v5_device_rollout as rollout_fixture
        from test_gpu_engine_gen3_w10 import GRUDGE_MOVE, PROTECT, SPLASH, TRANSITION_MOVES, transition_metadata
        from gpu_engine import engine_device_observation as e, engine_device_public_hooks as h, mechanics_guard
        from gpu_engine import v2_collector as v2, v5_device_rollout as d, v5_model
        from pokezero.v5_model import TOKEN_ROLES
        cls.d = d

        def team(side, *moves):
            """The active's slots; a missing one is empty, with no PP."""
            slots = tuple(moves) + (0,) * (4 - len(moves))
            return merge(*(slot(side, k, move) for k, move in enumerate(slots)),
                         {'pp': [((side, 0, k), 0) for k, move in enumerate(slots) if not move]})
        four = team(1, TACKLE, GROWL, SPLASH, PROTECT)
        state = cls.build(cls(), [
            (GRUDGE_MOVE, merge(four, team(0, GRUDGE_MOVE, TACKLE), bits(0, IMPRISON))),
            (GRUDGE_MOVE, merge(four, team(0, GRUDGE_MOVE, TACKLE, GROWL), bits(0, IMPRISON))),
            (GRUDGE_MOVE, merge(team(1, TACKLE, GROWL, SPLASH), team(0, GRUDGE_MOVE, TACKLE, GROWL, SPLASH), bits(0, IMPRISON))),
            (GRUDGE_MOVE, merge(four, team(0, GRUDGE_MOVE, TACKLE, GROWL))),
            (GRUDGE_MOVE, merge(four, team(0, GRUDGE_MOVE, TACKLE), bits(0, IMPRISON), {'pp': [((1, 0, 0), 0)]}))])

        def encode(state, view, tables, *, observer_sides, legal_action_mask, known_disabled):
            b = len(observer_sides);rows = j.arange(b)
            no_pp = state.pp[rows, observer_sides, state.active[rows, observer_sides], 0] == 0
            legal = legal_action_mask.at[:, 0].set(legal_action_mask[:, 0] | (no_pp & ~state.done))   # game 4's fault
            numeric = j.zeros((b, 29, 132), j.float32).at[:, 0, 0].set(observer_sides.astype(j.float32))
            numeric = numeric.at[:, 0, 1:5].set(known_disabled.astype(j.float32))
            return e.Observation(numeric, j.zeros((b, 29, 41), j.int32), j.broadcast_to(j.array(TOKEN_ROLES, j.int32), (b, 29)),
                                 j.ones((b, 29), bool), legal, j.broadcast_to(j.arange(1, 6, dtype=j.int32), (b, 5)),
                                 j.zeros(b, j.int32), j.zeros(len(e.ERROR_KINDS), j.int32),
                                 j.broadcast_to(j.arange(4, dtype=j.int32), (b, 4)))

        def forward(params, inputs, config, *, compute_dtype):
            side = inputs['numeric_features'][:, 0, 0, 0];n = len(side)
            lowest = -20. * j.arange(9, dtype=j.float32)
            uniform = j.where(j.arange(9) < 4, 0., -60.)
            logits = j.where((side > .5)[:, None], lowest, uniform)
            return v5_model.Output(logits, j.full(n, .25, j.float32), j.zeros((n, 101), j.float32), j.ones(n, bool))

        def step(state, actions, table, public, *, belief_tables):
            return h.PublicStepResult(cls.t.step_with_chance(state, actions, table, cls.t.sample_chance_inputs(state)), public)

        _, _, _, config, bindings = rollout_fixture.fixture()
        vocabulary = replace(config.label_vocabulary, moves=tuple(TRANSITION_MOVES[1:]))   # label = engine move id - 1
        config = replace(config, label_vocabulary=vocabulary);bindings = replace(bindings, label_vocabulary=vocabulary)
        labels = d.compile_labels(transition_metadata(), vocabulary)
        observation = StandInObservationTables()
        streams = tuple(range(301, 301 + cls.GAMES));archive = '2' * 64
        bank = d.actor_bank_from_assignments(bindings, (archive,), current_archive=archive, assignments=tuple(
            {'stream_id': stream, 'learner_side': 1, 'opponent': {'archive_sha256': archive}} for stream in streams))
        carry = d.initialize((state, h.initialize(state).trackers), np.asarray(streams, np.int32))
        params, options = ({'actor': j.array(0)},), dict(chunk_steps=cls.TICKS, max_requests=cls.TICKS)
        with patch.object(mechanics_guard, 'require_admitted_tables', lambda *a, **kw: None), \
                patch.object(e, 'encode', encode), patch.object(v5_model, 'forward', forward), \
                patch.object(cls.t, 'step_with_public', step):
            collect = d.make_collector(cls.table, observation, config, labels, bindings, sampling_seed=17, actor_bank=bank,
                                       **options)
            cls.v5 = d.boundary(collect(carry, params))
            cls.v2 = v2.RefillCollector(cls.table, observation, config, labels, v2.roster_from_blocks([(carry, bank, 17)]),
                                        lanes=cls.GAMES, min_lanes=cls.GAMES, emit_frames=True, **options).run(params)
        cls.frames = {'v5': cls.v5.frames, 'v2': cls.v2.frames[0][0]}

    def each(self, field):
        """One Frames field as a [game][tick] array, for v5_device_rollout then v2_collector."""
        return [np.swapaxes(np.asarray(getattr(self.frames[name], field)), 0, 1) for name in ('v5', 'v2')]

    def test_single_refusal_holds_the_opponent_and_clears_after_the_turn(self):
        for rejected in self.each('choice_rejected'):
            self.assertEqual(rejected[0].tolist(), [[False, True], [False, False], [False, True]])
        for advanced in self.each('advanced'):
            self.assertEqual(advanced[0].tolist(), [False, True, False])
        for legal in self.each('legal_action_mask'):
            self.assertEqual(legal[0, :, 1, :4].tolist(), [[True] * 4, [False, True, True, True], [True] * 4])
        for requested in self.each('requested'):
            self.assertEqual(requested[0].tolist(), [[True, True], [False, True], [True, True]])   # side 0 held at tick 1
        for actions in self.each('engine_actions'):
            self.assertEqual(actions[0, :, 1].tolist(), [0, 1, 0])
            self.assertEqual(actions[0, 0, 0], actions[0, 1, 0])
        pp = np.asarray(self.v5.carry.state.pp)
        self.assertEqual(pp[0, 1, 0].tolist(), [10, 9, 10, 10])          # Growl executed once, Tackle never

    def test_repeated_refusals_accumulate_until_a_legal_move(self):
        for rejected in self.each('choice_rejected'):
            self.assertEqual(rejected[1].tolist(), [[False, True], [False, True], [False, False]])
        for advanced in self.each('advanced'):
            self.assertEqual(advanced[1].tolist(), [False, False, True])
        for legal in self.each('legal_action_mask'):
            self.assertEqual(legal[1, :, 1, :4].tolist(), [[True] * 4, [False, True, True, True], [False, False, True, True]])
        for requested in self.each('requested'):
            self.assertEqual(requested[1].tolist(), [[True, True], [False, True], [False, True]])
        for actions in self.each('engine_actions'):
            self.assertEqual(actions[1, :, 1].tolist(), [0, 1, 2])
            self.assertEqual(len(set(actions[1, :, 0].tolist())), 1)     # the committed choice survives both refusals
        pp = np.asarray(self.v5.carry.state.pp)
        self.assertEqual(pp[1, 1, 0].tolist(), [10, 10, 9, 10])
        self.assertEqual(int(pp[1, 0, 0].sum()), 29)                     # side 0 moved once

    def test_the_encoder_is_told_the_disclosed_slots_only(self):
        for numeric in self.each('numeric_features'):
            known = numeric[:, :, :, 0, 1:5].astype(int)
            self.assertEqual(known[0, :, 1].tolist(), [[0] * 4, [1, 0, 0, 0], [0] * 4])
            self.assertEqual(known[1, :, 1].tolist(), [[0] * 4, [1, 0, 0, 0], [1, 1, 0, 0]])
            self.assertFalse(known[:, :, 0].any())                       # never the opponent's view
            self.assertFalse(known[2:].any())

    def test_the_first_request_does_not_leak_the_imprisoner(self):
        """Games 0, 1 and 3 differ only in side 0's private moves and its IMPRISON bit: side 1's first row is the same."""
        for field in ('legal_action_mask', 'numeric_features', 'engine_actions'):
            for value in self.each(field):
                for game in (1, 3):
                    np.testing.assert_array_equal(value[game, 0, 1], value[0, 0, 1])
        for legal in self.each('legal_action_mask'):
            self.assertEqual(legal[0, 0, 1, :4].tolist(), [True] * 4)
        # The validator's private masks do differ between these games (the moves and the bit are unchanged at the end).
        private = np.asarray(self.t.action_mask(self.v5.carry.state, self.table))[:, 1, :4]
        self.assertEqual(private[[0, 1, 3]].tolist(), [[False, True, True, True], [False, False, True, True], [True] * 4])

    def test_no_legal_slot_executes_struggle_without_a_refusal(self):
        for rejected in self.each('choice_rejected'):
            self.assertFalse(rejected[2].any())
        for advanced in self.each('advanced'):
            self.assertEqual(advanced[2].tolist(), [True] * 3)
        for legal in self.each('legal_action_mask'):
            self.assertEqual(legal[2, 0, 1, :4].tolist(), [True, True, True, False])
        for target in self.each('semantic_targets'):
            self.assertEqual(target[2, :, 0].tolist(), [0] * 3)          # side 0's label of side 1's move: struggle
        state = self.v5.carry.state
        self.assertEqual(np.asarray(state.pp)[2, 1, 0].tolist(), [10, 10, 10, 0])
        self.assertLess(int(np.asarray(state.hp)[2, 0, 0]), 320)

    def test_labels_and_training_rows(self):
        """Every request of the refused seat is a trainable row, as for a hidden trap. A refusal tick labels no opponent
        move; the tick that executes labels side 0's held move for side 1 and nothing for the held seat."""
        for trainable in self.each('trainable'):
            self.assertTrue(trainable[:4, :, 1].all());self.assertFalse(trainable[:, :, 0].any())
        for target in self.each('semantic_targets'):
            self.assertEqual(target[1, :2].tolist(), [[-1, -1], [-1, -1]])
            self.assertGreaterEqual(int(target[1, 2, 1]), 0)
        for mask in self.each('semantic_mask'):
            self.assertEqual(mask[1].tolist(), [[False, False], [False, False], [False, True]])

    def test_other_invalid_actions_still_end_refused(self):
        d = self.d
        want = [d.CAPPED] * 4 + [d.REFUSED]
        self.assertEqual(np.asarray(self.v5.carry.status).tolist(), want)
        self.assertEqual(np.asarray(self.v2.book.status).tolist(), want)
        for rejected in self.each('choice_rejected'):
            self.assertFalse(rejected[3:].any())
        for requested in self.each('requested'):
            self.assertEqual(requested[4].tolist(), [[True, True], [False, False], [False, False]])
        self.assertFalse(np.asarray(self.v5.carry.known_disabled).any())
        self.assertFalse(np.asarray(self.v5.carry.held_valid).any())

    def test_both_collectors_agree(self):
        a, b = self.frames['v5'], self.frames['v2']
        requested = np.asarray(a.requested)
        for field in ('requested', 'choice_rejected', 'advanced', 'trainable', 'semantic_mask'):
            np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)), field)
        for field in ('legal_action_mask', 'numeric_features', 'actions', 'engine_actions', 'probabilities', 'semantic_targets'):
            np.testing.assert_array_equal(np.asarray(getattr(a, field))[requested], np.asarray(getattr(b, field))[requested],
                                          field)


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

    def encode(self, state, tables=None, **options):
        _, public, owners, legal = self.fixture.facts(b=1)
        return self.e.encode(state, public, self.tables if tables is None else tables, observer_sides=owners,
                             legal_action_mask=legal, **options)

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

    def test_a_disclosed_slot_is_disabled_and_nothing_known_changes_nothing(self):
        """known_disabled (a hidden Imprison refusal, request_view.imprison_rejection): that slot stays present with
        ACTIVE 0; with every slot disclosed Struggle is the only row; all False equals no argument."""
        import jax.numpy as j
        known = lambda *slots: j.asarray([[k in slots for k in range(4)]])
        out = self.encode(self.state(), known_disabled=known(0))
        self.assertEqual((self.rows(out, 'PRESENT'), self.rows(out, 'ACTIVE')), ([1, 1, 0, 0], [0, 1, 0, 0]))
        out = self.encode(self.state(), known_disabled=known(0, 1, 2, 3))
        self.assertEqual((self.rows(out, 'PRESENT'), self.rows(out, 'ACTIVE')), ([1, 0, 0, 0], [1, 0, 0, 0]))
        self.assertEqual(int(out.categorical_ids[0, 13, 0]), self.fixture.catalog.vocabulary.encode('move:struggle'))
        self.assert_same(self.encode(self.state()), self.encode(self.state(), known_disabled=known()))
        with self.assertRaisesRegex(ValueError, 'disclosed move slots'):
            self.encode(self.state(), known_disabled=j.zeros((1, 3), bool))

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
