"""Suspended replacements: the step's own ownership against every production reader of the request.

A double knock-out into Spikes is stepped on the engine until the first replacement faints on entry and the
second is suspended (queued behind it). That stepped state, and nothing derived from the request law, is fed to
each production reader exactly as production feeds it:

* the step itself, whose ownership is measured by behaviour: a seat is owned when an out-of-range action on it
  alone makes the step invalid (the request law is not consulted);
* the collectors' requested seats (benchmark_device_selfplay.request_seats, as v2_collector and the v5 rollout
  call it on the lane state);
* the table-backed action mask the collectors pass to the observation;
* the v5 rollout's frames: requested, policy-valid, trainable, opponent-target and hidden-target masks, and the
  learner rows they admit.

Every reader must give the suspended seat no request and no row. The regression class reads no request-law API,
so it runs unchanged on a tree without the suspension hook, where it fails.

The refusal classes then inject the one boundary the law refuses (every raw-forced seat suspended): the step
must refuse it without changing the state, the collectors must end the lane, count it under
request_law_refused_boundaries and refuse to build a training batch. A sweep over stepped double knock-outs
witnesses that the step never produces that boundary: whenever it suspends a replacement and the game is live,
the other side is forced.
"""
from __future__ import annotations

from contextlib import ExitStack
import importlib.util
import itertools
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

HAS_JAX = bool(importlib.util.find_spec('jax'))
OUT_OF_RANGE = 99


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class _Engine(unittest.TestCase):
    """A small table-backed engine and a stepped suspended boundary."""
    NAMES = ['_none', 'batonpass', 'pursuit', 'splash', 'struggle', 'tackle']

    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import baton, combat, effects, entry, items, pursuit, transition
        from gpu_engine.state import empty_state
        cls.jax, cls.j, cls.tr, cls.empty = jax, j, transition, staticmethod(empty_state)
        types = ['_none', 'normal', 'fighting', 'flying', 'poison', 'ground', 'rock', 'bug', 'ghost', 'steel', 'fire',
                 'water', 'grass', 'electric', 'psychic', 'ice', 'dragon', 'dark']
        meta = {'vocabulary': {'moves': cls.NAMES, 'types': types, 'abilities': ['_none'],
                               'items': ['_none'], 'species': ['_none', 'gardevoir', 'snorlax']}}
        n = len(cls.NAMES)
        cls.table = transition.MoveTable(j.array([0, 0, 40, 0, 50, 400]), j.array([0, 1, 17, 1, 0, 1]),
            j.zeros(n, bool), j.full(n, 100), j.ones(n, bool), j.zeros(n, j.int32), j.ones((18, 18), j.int32),
            j.ones((18, 18), j.int32), j.array(4), effects=effects.from_metadata(meta), entry=entry.from_metadata(meta),
            items=items.from_metadata(meta), combat=combat.from_metadata(meta), pursuit=pursuit.from_metadata(meta),
            baton=baton.from_metadata(meta))
        cls._step = staticmethod(jax.jit(lambda s, a: transition.step(s, a, cls.table)))

    def fresh(self, batch=1, *, seed=91):
        j = self.j
        s = self.empty(batch, seed=seed)
        shape = s.hp.shape
        return s._replace(hp=j.full_like(s.hp, 1000), max_hp=j.full_like(s.hp, 1000),
            stats=j.full_like(s.stats, 200).at[:, 0, :, 5].set(300), level=j.full_like(s.level, 73),
            pp=j.full_like(s.pp, 10), moves=j.full_like(s.moves, self.NAMES.index('tackle')),
            species=j.broadcast_to(j.array([1, 2], j.int32)[None, :, None], shape), gender=j.ones(shape, j.int32),
            types=s.types.at[..., 0].set(1), done=j.zeros_like(s.done))

    def double_knock_out(self, s, *, entrant_hp=(1, 1000), spikes=(1, 0)):
        """Both actives down; each side's party slot 1 has the given HP; Spikes layers per side."""
        j = self.j
        hp = s.hp.at[:, :, 0].set(0).at[:, 0, 1].set(entrant_hp[0]).at[:, 1, 1].set(entrant_hp[1])
        return s._replace(hp=hp, spikes=j.broadcast_to(j.asarray(spikes, s.spikes.dtype), s.spikes.shape))

    def step(self, s, actions):
        return self._step(s, self.j.asarray(np.asarray(actions), self.j.int32))

    def suspended(self):
        """(boundary, forced side, suspended side): the step's own suspension, stepped from a double knock-out."""
        # Both entrants have 1 HP into Spikes: whichever enters first faints, and the other's switch is queued.
        start = self.double_knock_out(self.fresh(), entrant_hp=(1, 1), spikes=(1, 1))
        boundary = self.step(start, [[4, 4]]).state
        queued = np.asarray(boundary.queued_switch_target)[0]
        self.assertFalse(bool(np.asarray(boundary.done)[0]))
        self.assertEqual(int((queued >= 0).sum()), 1, 'the step suspends exactly one replacement')
        suspended = int(np.flatnonzero(queued >= 0)[0])
        return boundary, 1 - suspended, suspended

    def owned(self, s, actions):
        """[2] the seats the step reads, by behaviour: an out-of-range action on that seat alone invalidates it."""
        base = self.step(s, actions)
        self.assertFalse(bool(np.asarray(base.invalid_actions)[0]), 'the probe needs a valid baseline')
        out = []
        for seat in range(2):
            probe = np.array(actions)
            probe[0, seat] = OUT_OF_RANGE
            out.append(bool(np.asarray(self.step(s, probe).invalid_actions)[0]))
        return out


class SuspendedBoundaryRegression(_Engine):
    """Zero ownership differences at the step's own suspended boundary (fails without the suspension hook)."""

    def test_the_step_reads_only_the_forced_side(self):
        s, forced, suspended = self.suspended()
        actions = np.zeros((1, 2), np.int32)
        actions[0, forced] = 5                 # party slot 2 (slot 0 is the first fainted active, slot 1 the entrant)
        owned = self.owned(s, actions)
        self.assertTrue(owned[forced])
        self.assertFalse(owned[suspended])
        # The suspended seat's input changes nothing: its queued switch installs whatever it submits.
        other = actions.copy()
        other[0, suspended] = 3
        a, b = self.step(s, actions).state, self.step(s, other).state
        for name in ('hp', 'active', 'forced_switch', 'queued_switch_target', 'turn', 'keys'):
            np.testing.assert_array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name)), name)

    def test_the_collectors_request_exactly_the_seats_the_step_reads(self):
        from gpu_engine import benchmark_device_selfplay as sampling
        s, forced, suspended = self.suspended()
        actions = np.zeros((1, 2), np.int32)
        actions[0, forced] = 5
        requested = np.asarray(sampling.request_seats(s))[0].tolist()
        self.assertEqual(requested, self.owned(s, actions))

    def test_the_action_mask_offers_the_forced_side_only_switches(self):
        s, forced, suspended = self.suspended()
        mask = np.asarray(self.tr.action_mask(s, self.table))[0]
        self.assertFalse(mask[forced, :4].any())
        self.assertTrue(mask[forced, 4:].any())

    def test_rollout_frames_admit_no_row_on_the_suspended_seat(self):
        frames, forced, suspended = run_rollout(self, *self.suspended())
        self.assertTrue(bool(frames.requested[0, 0, forced]))
        for name in ('requested', 'policy_valid', 'trainable', 'semantic_mask'):
            self.assertFalse(bool(np.asarray(getattr(frames, name))[0, 0, suspended]), name)
        self.assertFalse(bool(np.asarray(frames.hidden_mask)[0, 0, suspended].any()), 'hidden_mask')
        # One side requested: no opponent target on either seat, and the forced seat is the only learner row.
        self.assertFalse(bool(np.asarray(frames.semantic_mask)[0, 0].any()))
        self.assertEqual(np.flatnonzero(np.asarray(frames.trainable)[0, 0]).tolist(), [forced])


def run_rollout(case, s, forced, suspended, *, steps=1):
    """The v5 rollout's own advance on boundary `s`: the real action mask, request seats, step and row masks.

    Only the observation encoder and the actor are inert (the encoder passes the production mask through; the actor
    gives equal logits), and the public trackers are carried unchanged. Both seats are learners."""
    import jax.numpy as j
    from gpu_engine import engine_device_observation as e, engine_device_public_hooks as h, transition, v5_model
    from gpu_engine import v5_device_rollout as d
    from pokezero.v5_contract import LabelVocabulary
    from pokezero.v5_model import TOKEN_ROLES, V5ModelConfig
    vocab = LabelVocabulary('0' * 64, ('tackle', 'struggle'), (('gardevoir', 2), ('snorlax', 2)))
    config = V5ModelConfig(16, '1' * 64, vocab, arm='B', width=16, layers=1, attention_heads=4, expert_width=16)
    bindings = d.Bindings('1' * 64, vocab, '4' * 64, ('2' * 64, '3' * 64), (True, True), '5' * 64)
    labels = d.compile_labels({'vocabulary': {'moves': list(case.NAMES), 'species': ['_none', 'gardevoir', 'snorlax']}},
                              vocab)
    public = h.initialize(case.fresh()).trackers
    shape = s.hp.shape
    truth = d.ConstructorTruth(j.zeros(shape + (64,), j.float32).at[..., 0].set(1),
                               j.broadcast_to(j.array([0, 1], j.int32)[None, :, None], shape), j.ones(shape, bool))
    carry = d.initialize((case.fresh(), public), np.array([101], np.int32), truth=truth)._replace(state=s)

    def encode(state, view, tables, *, observer_sides, legal_action_mask):
        from gpu_engine.state import bench_indices
        b = len(observer_sides)
        targets = bench_indices(state.active)[j.arange(b), observer_sides]   # request order = bench order here
        return e.Observation(j.zeros((b, 29, 132), j.float32), j.zeros((b, 29, 41), j.int32),
            j.broadcast_to(j.array(TOKEN_ROLES, j.int32), (b, 29)), j.ones((b, 29), bool), legal_action_mask,
            targets.astype(j.int32), j.zeros(b, j.int32),
            j.zeros(len(e.ERROR_KINDS), j.int32), j.broadcast_to(j.arange(4, dtype=j.int32), (b, 4)))

    def forward(params, inputs, config, *, compute_dtype):
        b = inputs['numeric_features'].shape[0]
        return v5_model.Output(j.zeros((b, 9)), j.full(b, .2), j.zeros((b, 101)), j.ones(b, bool))

    def step_with_public(state, actions, table, trackers, *, belief_tables=None, chance_inputs=None):
        return h.PublicStepResult(transition.step(state, actions, table), trackers)

    from typing import NamedTuple
    from gpu_engine import mechanics_guard
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source
    from tests.test_engine_mechanics_guard import _real_december_sources
    class _SuspFeatures(NamedTuple):
        switch_legality: str = 'request'
    class _SuspObs(NamedTuple):
        belief: object = None
        features: object = _SuspFeatures()
    _, compiled_src = _real_december_sources()
    dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION, 'mechanics_revision': ENGINE_MECHANICS_REVISION}
    set_source.write_declaration(dec_meta, 'sets-24c80eef')
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
    dec_cat = NS(source=compiled_src, masks=NS(switch_legality='request'))
    with patch.object(transition, 'tables_from_metadata', return_value=case.table), \
            patch.object(e, 'compile_tables', return_value=_SuspObs()):
        eng_tbl, obs_tbl = mechanics_guard.compile_admitted_tables(
            dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context='test_request_law_suspension',
        )
    with ExitStack() as stack:
        for target, name, value in ((e, 'encode', encode), (v5_model, 'forward', forward),
                                    (transition, 'step_with_public', step_with_public)):
            stack.enter_context(patch.object(target, name, value))
        collect = d.make_collector(eng_tbl, obs_tbl, config, labels, bindings, sampling_seed=7,
                                   chunk_steps=steps, max_requests=8)
        out = d.boundary(collect(carry, ({'seat': j.array(0)}, {'seat': j.array(1)})))
    return out.frames if steps == 1 else out, forced, suspended


class _Refused(_Engine):
    def refused_state(self):
        """A live boundary whose only fainted active is suspended (its queued switch is the only switch pending)."""
        j = self.j
        s = self.fresh()
        return s._replace(hp=s.hp.at[:, 1, 0].set(0), queued_switch_target=s.queued_switch_target.at[:, 1].set(2),
                          forced_switch=j.zeros_like(s.forced_switch))


class RefusedBoundary(_Refused):
    def test_the_law_refuses_it_and_requests_nothing(self):
        from gpu_engine import request_law as law, benchmark_device_selfplay as sampling
        s = self.refused_state()
        requests = law.seat_requests(s, done=s.done, xp=self.j)
        self.assertEqual(np.asarray(requests.refused).tolist(), [True])
        self.assertEqual(np.asarray(sampling.request_seats(s)).tolist(), [[False, False]])
        self.assertEqual(np.asarray(sampling.refused_boundaries(s)).tolist(), [True])
        with self.assertRaises(law.RequestBoundaryError):
            law.check_boundary(requests, self.tr.action_mask(s, self.table), live=~s.done, xp=self.j)

    def test_the_step_refuses_it_and_leaves_the_state_unchanged(self):
        s = self.refused_state()
        for actions in ([[0, 0]], [[0, 4]], [[4, 0]]):
            result = self.step(s, actions)
            self.assertEqual(np.asarray(result.invalid_actions).tolist(), [True], actions)
            for name in s._fields:
                np.testing.assert_array_equal(np.asarray(getattr(result.state, name)), np.asarray(getattr(s, name)), name)

    def test_the_rollout_ends_the_lane_counts_it_and_refuses_the_batch(self):
        from gpu_engine import request_law as law, v5_device_rollout as d
        from pokezero.v5_loss import V5LossConfig
        out, _, _ = run_rollout(self, self.refused_state(), 0, 1, steps=2)
        f, carry = out.frames, out.carry
        self.assertEqual(np.asarray(carry.status).tolist(), [d.REFUSED])
        self.assertEqual(np.asarray(f.request_refused)[:, 0].tolist(), [True, False])
        self.assertFalse(np.asarray(f.requested).any())
        self.assertFalse(np.asarray(f.trainable).any())
        rollout = d.Rollout(carry._replace(state=None, public=None, truth=None), f)
        with self.assertRaisesRegex(law.RequestBoundaryError, 'request_law_refused_boundaries=1'):
            d.training_batch((rollout,), d.Bindings('1' * 64, f_vocab(), '4' * 64, ('2' * 64, '3' * 64), (True, True),
                                                     '5' * 64), battle_ids=('g101',), seeds=(0,), loss_config=V5LossConfig())

    def test_the_named_failure_reports_the_count(self):
        from gpu_engine import benchmark_device_selfplay as sampling, request_law as law
        sampling.raise_refused_boundaries(0, 'nothing refused')
        with self.assertRaisesRegex(law.RequestBoundaryError, 'collector row store: request_law_refused_boundaries=3'):
            sampling.raise_refused_boundaries(np.int32(3), 'collector row store')


def f_vocab():
    from pokezero.v5_contract import LabelVocabulary
    return LabelVocabulary('0' * 64, ('tackle', 'struggle'), (('gardevoir', 2), ('snorlax', 2)))


class RefusedBoundaryIsNotProduced(_Engine):
    """Reachability witness: every suspension the step creates on a live game leaves the other side forced.

    The step suspends the second replacement only when the first entrant faints on entry and both sides still
    have a living Pokemon; the first entrant's side is then forced in the same step, and a finished game clears
    every suspension. The sweep steps double knock-outs over entrant HP, Spikes on either side, which side is
    faster and how many Pokemon each side has left, then follows each suspension through the next replacement
    (where the first side's next entrant may faint again)."""

    def test_no_stepped_boundary_is_refused(self):
        from gpu_engine import request_law as law
        j = self.j
        cases = []
        for entrant, spikes, faster, left in itertools.product(((1, 1000), (1, 1), (1000, 1), (1000, 1000)),
                ((1, 0), (0, 1), (1, 1), (3, 3)), (0, 1), ((6, 6), (2, 6), (6, 2), (2, 2), (3, 3))):
            s = self.double_knock_out(self.fresh(), entrant_hp=entrant, spikes=spikes)
            stats = s.stats.at[:, :, :, 5].set(200).at[:, faster, :, 5].set(300)
            hp = s.hp
            for side in range(2):
                hp = hp.at[:, side, left[side]:].set(0)     # party slots past `left` have fainted
                hp = hp.at[:, side, 2:left[side]].set(1)    # the rest enter into Spikes at 1 HP
            cases.append(s._replace(stats=stats, hp=hp))
        batch = self.jax.tree.map(lambda *xs: j.concatenate(xs, axis=0), *cases)
        suspensions = refusals = 0
        state = batch
        for depth in range(4):
            mask = np.asarray(self.tr.action_mask(state, self.table))
            requests = law.seat_requests(state, done=state.done, xp=j)
            refused = np.asarray(requests.refused) & ~np.asarray(state.done)
            refusals += int(refused.sum())
            queued = np.asarray(state.queued_switch_target) >= 0
            live = ~np.asarray(state.done)
            forced = np.asarray(requests.forced)
            suspensions += int((queued.any(axis=1) & live).sum())
            # every live suspension leaves the other side forced
            self.assertFalse(np.any(live[:, None] & queued & ~forced[:, ::-1]), depth)
            self.assertFalse(np.any(~live[:, None] & queued), depth)
            # requested seats take their first legal action; others submit 0
            first = np.argmax(mask, axis=-1)
            actions = np.where(np.asarray(requests.requested), first, 0)
            state = self.step(state, actions).state
        self.assertGreater(suspensions, 0, 'the sweep must reach suspended replacements')
        self.assertEqual(refusals, 0)


if __name__ == '__main__':
    unittest.main()
