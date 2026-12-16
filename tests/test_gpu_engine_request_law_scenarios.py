"""The suspended-replacement scenarios on the real engine and the production row path.

pin_n28_spikes_ko_suspended_request (a Spikes knock-out on entry suspends the other side's replacement), its seat
mirror and its no-trigger control are stepped on the engine with the scenario's chance tapes; the effect probe first
certifies that every step's engine state equals the simulator's. At every request boundary the v5 rollout's own
advance then runs on that state: the collectors' requested seats, the table-backed action mask, the row masks and
the step kernel with the scenario's tape. Only the actor (forced to the scripted action), the observation encoder
(passing the production mask through) and the public trackers are inert; the rollout is checked to carry exactly
the certified trajectory.

Each seat's frames are compared with two independent references:
* the simulator's request at the successor revision (requested, wait, force switch; transcribed from the
  scenario's independent seat facts), and
* the step's own ownership, measured by behaviour: an out-of-range action on that seat alone invalidates the step.

Ownership differences counted: requested, a row on a waiting seat, policy-valid / trainable / opponent-target /
hidden-target masks on an unrequested seat (a trainable seat is a learner row), and the legal set of a requested
seat. The observation's request kind on the same kind of stepped states is checked by the copies test. The test
reads no request-law API, so it runs unchanged on a tree without the suspension hook; there it reports the
differences at the suspended boundary and fails.

Needs node, a December (24c80eef) Showdown root in POKEZERO_ENGINE_SHOWDOWN_ROOT, JAX and a generated team pool in
POKEZERO_GPU_TEAM_POOL.
"""
from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
POOL = os.environ.get('POKEZERO_GPU_TEAM_POOL')
SHOWDOWN = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
HAS_JAX = bool(importlib.util.find_spec('jax'))
FIXTURES = ROOT / 'tests/fixtures/request_law_scenarios'

# The simulator's seat facts at 24c80eef, per scenario and request step: ((requested, kind) for p1, for p2).
# Steps 0-1 are ordinary turns for both seats. Transcribed from the scenarios' independent seat-fact files
# (sim/battle.ts getRequests 1448-1493; data/mods/gen3/scripts.ts checkFainted 16-33).
ACTIVE, FORCE, WAIT = 'active', 'force_switch', 'wait'
SIM = {
    'pin_n28_spikes_ko_suspended_request': {0: ((True, ACTIVE), (True, ACTIVE)), 1: ((True, ACTIVE), (True, ACTIVE)),
        2: ((True, FORCE), (True, FORCE)), 3: ((True, FORCE), (False, WAIT)), 4: ((True, ACTIVE), (True, ACTIVE))},
    'a2_seat_spikes_ko_suspended_p2': {0: ((True, ACTIVE), (True, ACTIVE)), 1: ((True, ACTIVE), (True, ACTIVE)),
        2: ((True, FORCE), (True, FORCE)), 3: ((False, WAIT), (True, FORCE)), 4: ((True, ACTIVE), (True, ACTIVE))},
    'a2_seat_spikes_ko_control': {0: ((True, ACTIVE), (True, ACTIVE)), 1: ((True, ACTIVE), (True, ACTIVE)),
        2: ((True, FORCE), (True, FORCE)), 3: ((True, ACTIVE), (True, ACTIVE))},
}
# The simulator's legal sets at the replacement boundaries (switch targets by species id).
SIM_LEGAL = {
    ('pin_n28_spikes_ko_suspended_request', 3, 0): ['switch:blissey', 'switch:skarmory', 'switch:starmie', 'switch:swampert'],
    ('a2_seat_spikes_ko_suspended_p2', 3, 1): ['switch:blissey', 'switch:skarmory', 'switch:starmie', 'switch:swampert'],
}
OUT_OF_RANGE = 99


def scenario_path(name):
    committed = ROOT / f'gpu_engine/effect_probes/{name}.json'
    return committed if committed.exists() else FIXTURES / f'{name}.json'


def toid(text):
    return re.sub(r'[^a-z0-9]', '', str(text).lower())


@unittest.skipUnless(NODE and POOL and SHOWDOWN and HAS_JAX,
                     'requires node, POKEZERO_ENGINE_SHOWDOWN_ROOT, POKEZERO_GPU_TEAM_POOL and JAX')
class SuspendedScenarioOwnership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effect_probe as probe
        cls.probe = probe
        cls.metadata, _ = probe.load_pool(POOL, None)
        cls.sd = probe.Showdown(NODE, SHOWDOWN)
        cls.engine = probe.Engine(cls.metadata, 1)
        cls.collector = None
        cls.found = {}

    @classmethod
    def tearDownClass(cls):
        cls.sd.close()

    # -- the engine trajectory the effect probe certifies ------------------------------------------------------
    def trajectory(self, scenario):
        """[(state before step k, engine actions [1,2], chance inputs)] as run_scenario steps them."""
        probe, engine = self.probe, self.engine
        prepared = self.sd.ask(cmd='prepare', teams=scenario['teams'])
        engine.explicit_genders = prepared.get('genders')
        case = probe.enumerate_cases(scenario)[0]
        ties = [probe.step_inputs(scenario, case, 0)[1]['initial_tie']]
        state = engine.start(prepared['rows'], initial_ties=ties)
        out, last = [], None
        for step, script in enumerate(scenario['script']):
            if bool(np.asarray(state.done)[0]):
                break
            body, aux = probe.step_inputs(scenario, case, step)
            if bool(np.asarray(state.pending_residual)[0]) and last is not None:
                body, aux = last[0], dict(last[1], entry_ties=aux['entry_ties'])
            else:
                last = (body, aux)
            active = np.asarray(state.active)[0]
            actions = np.asarray([[max(0, probe.engine_action(script[s], int(active[s]))) for s in range(2)]], np.int32)
            tape = dict(schema=probe.TAPE_SCHEMA, nonce=f"{scenario['move']}:0:{step}", **body,
                        entry_ties=list(aux['entry_ties']), resuming=bool(np.asarray(state.pending_residual)[0]))
            chance = engine.chance([tape], [aux])
            out.append((state, actions, chance))
            state = engine.advance(state, actions, [tape], [aux]).state
        return prepared, ties, out

    def owned(self, state, actions, chance):
        base = self.engine.step(state, self.engine.jax.numpy.asarray(actions), chance)
        self.assertFalse(bool(np.asarray(base.invalid_actions)[0]))
        owned = []
        for seat in range(2):
            probe_actions = actions.copy()
            probe_actions[0, seat] = OUT_OF_RANGE
            owned.append(bool(np.asarray(self.engine.step(state, self.engine.jax.numpy.asarray(probe_actions), chance).invalid_actions)[0]))
        return owned

    # -- the production row path -------------------------------------------------------------------------------
    def rollout(self, prepared, ties, steps):
        """Per boundary: the v5 rollout's frames record, from its own advance on the scenario's states.

        Production pieces: the collectors' requested seats, the table-backed action mask, the row masks (policy-valid,
        trainable, opponent and hidden targets) and the step kernel (step_with_chance with the scenario's tape, as the
        effect probe certifies it). Inert: the actor (forced to the scripted action), the observation encoder (it passes
        the production mask through, with request order = bench order and no error) and the public trackers (carried
        unchanged; the step's public path is not compiled here). The observation's request kind on these states is
        checked by the copies test.
        """
        import jax.numpy as j
        from gpu_engine import engine_device_observation as encoder, engine_device_public_hooks as h, transition, v5_model
        from gpu_engine import v5_device_rollout as d
        from gpu_engine.state import bench_indices
        from pokezero.v5_contract import LabelVocabulary
        from pokezero.v5_model import TOKEN_ROLES, V5ModelConfig
        table = self.engine.table
        moves = dict.fromkeys('hiddenpower' if m.startswith('hiddenpower') else m for m in self.metadata['vocabulary']['moves'][1:])
        vocab = LabelVocabulary('0' * 64, tuple(moves),
                                tuple((s, 1) for s in self.metadata['vocabulary']['species'][1:]))
        config = V5ModelConfig(16, '1' * 64, vocab, arm='B', width=16, layers=1, attention_heads=4, expert_width=16)
        bindings = d.Bindings('1' * 64, vocab, '4' * 64, ('2' * 64, '3' * 64), (True, True), '5' * 64)
        labels = d.compile_labels(self.metadata, vocab)
        state0 = steps[0][0]
        shape = state0.hp.shape
        truth = d.ConstructorTruth(j.zeros(shape + (64,), j.float32).at[..., 0].set(1), j.zeros(shape, j.int32),
                                   j.ones(shape, bool))
        carry = d.initialize((state0, h.initialize(state0).trackers), np.array([101], np.int32), truth=truth)
        forced = {}

        def encode(state, view, tables, *, observer_sides, legal_action_mask):
            b = len(observer_sides)
            targets = bench_indices(state.active)[j.arange(b), observer_sides]
            return encoder.Observation(j.zeros((b, 29, 132), j.float32), j.zeros((b, 29, 41), j.int32),
                j.broadcast_to(j.array(TOKEN_ROLES, j.int32), (b, 29)), j.ones((b, 29), bool), legal_action_mask,
                targets.astype(j.int32), j.zeros(b, j.int32), j.zeros(len(encoder.ERROR_KINDS), j.int32),
                j.broadcast_to(j.arange(4, dtype=j.int32), (b, 4)))

        def forward(params, inputs, config, *, compute_dtype, **kwargs):
            forced['chance'] = params['chance']
            b = inputs['numeric_features'].shape[0]
            return v5_model.Output(j.broadcast_to(params['logits'], (b, 9)), j.zeros(b, j.float32), None, j.ones(b, bool))

        def step_with_public(state, actions, table, public, *, belief_tables=None, chance_inputs=None):
            return h.PublicStepResult(transition.step_with_chance(state, actions, table, forced['chance']), public)

        records = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(encoder, 'encode', encode))
            stack.enter_context(patch.object(v5_model, 'forward', forward))
            stack.enter_context(patch.object(transition, 'step_with_public', step_with_public))
            if type(self).collector is None:
                from typing import NamedTuple
                from gpu_engine import mechanics_guard
                from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
                from pokezero import mechanics_revision, set_source
                from tests.test_engine_mechanics_guard import _real_december_sources
                class _ScenFeatures(NamedTuple):
                    switch_legality: str = 'request'
                class _ScenObs(NamedTuple):
                    belief: object = None
                    features: object = _ScenFeatures()
                _, compiled_src = _real_december_sources()
                dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION, 'mechanics_revision': ENGINE_MECHANICS_REVISION}
                set_source.write_declaration(dec_meta, 'sets-24c80eef')
                mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
                dec_cat = SimpleNamespace(source=compiled_src, masks=SimpleNamespace(switch_legality='request'))
                with patch.object(transition, 'tables_from_metadata', return_value=table), \
                        patch.object(encoder, 'compile_tables', return_value=_ScenObs()):
                    eng_tbl, obs_tbl = mechanics_guard.compile_admitted_tables(
                        dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context='test_request_law_scenarios',
                    )
                type(self).collector = d.make_collector(eng_tbl, obs_tbl, config, labels, bindings,
                                                        sampling_seed=7, chunk_steps=1, max_requests=64)
            for state, actions, chance in steps:
                for name in state._fields:      # the rollout carries exactly the certified trajectory
                    np.testing.assert_array_equal(np.asarray(getattr(carry.state, name)), np.asarray(getattr(state, name)), name)
                mask = np.asarray(transition.action_mask(carry.state, table))[0]
                params = []
                for s in range(2):
                    legal = [p for p in range(9) if mask[s, p]]
                    a = int(actions[0, s])      # with request order = bench order, policy lane = engine lane
                    choice = a if a in legal else (legal[0] if legal else 0)
                    logits = np.full(9, -1e9, np.float32)
                    logits[choice] = 0.
                    params.append({'logits': j.asarray(logits), 'chance': chance})
                out = type(self).collector(carry, tuple(params))
                carry = out.carry
                records.append(d.boundary(out.frames))
        return records

    # -- comparison ----------------------------------------------------------------------------------------------
    def differences(self, name):
        scenario = self.probe.load_scenario(scenario_path(name))
        result = self.probe.run_scenario(scenario, self.engine, self.sd, self.metadata)
        self.assertEqual(result['status_counts'], {'EXACT': 1}, f'{name}: the engine trajectory must be the simulator\'s')
        prepared, ties, steps = self.trajectory(scenario)
        frames = self.rollout(prepared, ties, steps)
        vocab = self.metadata['vocabulary']
        diffs = []
        for k, ((state, actions, chance), f) in enumerate(zip(steps, frames)):
            owned = self.owned(state, actions, chance)
            sim = SIM[name][k]
            requested = [bool(np.asarray(sim[s][0])) for s in range(2)]
            for s in range(2):
                dev = lambda field: np.asarray(getattr(f, field))[0, 0, s]
                found = []
                if bool(dev('requested')) != requested[s] or owned[s] != requested[s]:
                    found.append('requested')
                if sim[s][1] == WAIT and bool(dev('requested')):
                    found.append('row_on_waiting_seat')
                if not requested[s]:
                    for field in ('policy_valid', 'trainable', 'semantic_mask'):
                        if bool(dev(field)):
                            found.append(f'{field}_on_unrequested_seat')
                    if bool(np.asarray(dev('hidden_mask')).any()):
                        found.append('hidden_mask_on_unrequested_seat')
                if bool(dev('semantic_mask')) and not all(requested):
                    found.append('opponent_target_without_both_requested')
                legal = SIM_LEGAL.get((name, k, s))
                if legal is not None:
                    mask = np.asarray(dev('legal_action_mask'))
                    active = int(np.asarray(state.active)[0, s])
                    bench = [p for p in range(6) if p != active]
                    names = sorted('switch:' + toid(vocab['species'][int(np.asarray(state.species)[0, s, bench[lane - 4]])])
                                   for lane in range(4, 9) if mask[lane]) + sorted(
                        'move:' + toid(vocab['moves'][int(np.asarray(state.moves)[0, s, active, lane])]) for lane in range(4) if mask[lane])
                    if names != sorted(legal):
                        found.append('legal_set')
                if found:
                    diffs.append(dict(step=k, seat=s, differences=found))
        return diffs

    def test_pin_n28_spikes_ko_suspended_request(self):
        self.assertEqual(self.differences('pin_n28_spikes_ko_suspended_request'), [])

    def test_seat_mirror(self):
        self.assertEqual(self.differences('a2_seat_spikes_ko_suspended_p2'), [])

    def test_no_trigger_control(self):
        self.assertEqual(self.differences('a2_seat_spikes_ko_control'), [])


if __name__ == '__main__':
    unittest.main()
