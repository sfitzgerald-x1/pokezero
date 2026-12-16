"""Posterior-law binding and per-policy public knowledge in PROGRESS evals."""
from contextlib import ExitStack
from types import SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch


class EvalFoldTests(unittest.TestCase):
    def test_candidate_compiles_the_archived_law_and_rejects_a_mismatch(self):
        from gpu_engine import mechanics_guard, v2_engine_eval_runner as runner, v5_model
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, posterior_law_flag as law, set_source, v5_deferred_evaluation, v5_phasec, v5_run
        from pokezero.v5_model import V5ModelConfig

        config = Mock()
        config.metadata.return_value = {}
        snapshot = SimpleNamespace(model_sha256=v5_run._sha({}), checkpoint_sha256='b' * 64, archive_sha256='c' * 64)
        request = SimpleNamespace(run_directory='run', declaration_sha256='d' * 64, snapshot=snapshot, archive_path='actor')
        base = {'self_moves': True}
        set_source.write_declaration(base, 'sets-24c80eef')
        mechanics_revision.write_declaration(base, ENGINE_MECHANICS_REVISION)
        declaration = law.write_declaration({'model': {}, **base}, *law.run_declaration(3, 'sets-24c80eef'))
        actor = {k: v for k, v in declaration.items() if k != 'model'}
        engine_stub = object()
        with ExitStack() as stack:
            stack.enter_context(patch.object(v5_deferred_evaluation, 'read_evaluation_declaration', return_value=declaration))
            stack.enter_context(patch.object(V5ModelConfig, 'from_metadata', return_value=config))
            stack.enter_context(patch.object(v5_phasec, 'category_binding', return_value='vocab'))
            stack.enter_context(patch.object(v5_model, 'load', return_value=('params', config, actor)))
            compile_tables = stack.enter_context(patch.object(mechanics_guard, 'compile_admitted_observation_tables'))
            catalog = Mock()
            runner._candidate(request, None, {}, catalog, engine_tables=engine_stub)
            contract, = catalog.call_args.args
            self.assertEqual(contract.encoder_masks()['set_posterior_law'], 3)
            self.assertTrue(contract.self_moves)
            compile_tables.assert_called_once_with(
                {},
                catalog.return_value,
                engine_tables=engine_stub,
                declared=ENGINE_MECHANICS_REVISION,
                context='v2_engine_eval_runner._candidate',
            )
            for bad in (dict(base), {**actor, law.SHA_KEY: '0' * 64}):
                with self.subTest(archive=bad), patch.object(v5_model, 'load', return_value=('params', config, bad)):
                    with self.assertRaisesRegex(ValueError, 'set_posterior_law'):
                        runner._candidate(request, None, {}, catalog, engine_tables=engine_stub)
            compile_tables.assert_called_once()

    def test_each_player_reads_its_own_fold_across_ticks_and_seats(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from gpu_engine import engine_device_observation, mechanics_guard, transition, v2_engine_evaluation_device as device
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source

        class State(NamedTuple):
            done: object
            winner: object

        class EngStub(NamedTuple):
            tag: int

        class _ReqFeatures(NamedTuple):
            switch_legality: str = 'request'

        class ObsStub(NamedTuple):
            belief: int
            features: object = _ReqFeatures()

        seats = jnp.array([0, 1])
        state = State(jnp.zeros(2, bool), seats)
        eng_stub = EngStub(1)
        tables_a = ObsStub(3)
        tables_b = ObsStub(1)
        from test_engine_mechanics_guard import _real_december_sources
        dec_meta = {'source_commit_label': ENGINE_MECHANICS_REVISION}
        set_source.write_declaration(dec_meta, 'sets-24c80eef')
        mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
        _, compiled_src = _real_december_sources()
        dec_cat = SimpleNamespace(source=compiled_src, masks=SimpleNamespace(switch_legality='request'))
        with (patch.object(transition, 'tables_from_metadata', return_value=eng_stub),
              patch.object(engine_device_observation, 'compile_tables', side_effect=[tables_a, tables_b])):
            eng_stub, tables_a = mechanics_guard.compile_admitted_tables(
                dec_meta, dec_cat, declared=ENGINE_MECHANICS_REVISION, context='test_eval_folds')
            tables_b = mechanics_guard.compile_admitted_observation_tables(
                dec_meta, dec_cat, engine_tables=eng_stub, declared=ENGINE_MECHANICS_REVISION, context='test_eval_folds')
        own, foe, steps = [], [], []
        chance = object()

        def initialize(raw, engine, *, belief_tables):
            return raw, jnp.full(2, belief_tables, dtype=jnp.int32)

        def step(before, actions, engine, public, *, belief_tables, chance_inputs):
            self.assertIs(chance_inputs, chance)
            steps.append((int(public[0]), belief_tables, np.asarray(actions).tolist()))
            return SimpleNamespace(step=SimpleNamespace(state=before, invalid_actions=jnp.zeros(2, bool)),
                                   trackers=public + belief_tables)

        def observe(state, public, owners, legal, tables):
            own.append((int(public[0]), owners.tolist()))
            return SimpleNamespace(legal_action_mask=legal[:, 0], error=jnp.zeros(2, int))

        def opponent(params, state, public, owners, legal, seeds, requests):
            foe.append((int(public[0]), owners.tolist()))
            return jnp.ones(2, int), jnp.ones(2, bool)

        legal = jnp.ones((2, 2, 9), bool)
        logits = jnp.zeros((2, 9), dtype=jnp.float32).at[:, 0].set(1.0)
        output = SimpleNamespace(policy_logits=logits, value=jnp.zeros(2), valid=jnp.ones(2, bool))
        with ExitStack() as stack:
            stack.enter_context(jax.disable_jit())
            for mod, name, impl in (
                    (device.transition, 'initialize_with_public', initialize),
                    (device.transition, 'step_with_public', step),
                    (device.transition, 'action_mask', lambda *_: legal),
                    (device.request_view, 'shown_mask', lambda *_: legal),
                    (device.sampling, 'request_seats', lambda _: jnp.ones((2, 2), bool)),
                    (device.sampling, 'refused_boundaries', lambda _: jnp.zeros(2, bool)),
                    (device.state_module, 'forced_seats', lambda _: jnp.zeros((2, 2), bool)),
                    (device, '_observe', observe),
                    (device.encoder, 'actor_inputs', lambda observation: {}),
                    (device.encoder, 'map_actions', lambda obs, state, owners, actions: actions),
                    (device.v5_model, 'forward', lambda *args, **kw: output)):
                stack.enter_context(patch.object(mod, name, impl))
            draw = stack.enter_context(patch.object(device.transition, 'sample_chance_inputs', return_value=chance))
            play = device.make_batch(eng_stub, tables_a, None, opponent, opponent_tables=tables_b, max_requests=3)
            status, _, requests = play(state, seats, seats, jnp.ones(2, bool), None, None)

        np.testing.assert_array_equal(requests, [3, 3])
        np.testing.assert_array_equal(status, [device.CAPPED] * 2)
        self.assertEqual(own, [(v, [0, 1]) for v in (3, 6, 9)])
        self.assertEqual(foe, [(v, [1, 0]) for v in (1, 2, 3)])
        self.assertEqual(draw.call_count, 3)
        self.assertEqual(steps, [(n * law, law, [[0, 1], [1, 0]]) for n in (1, 2, 3) for law in (3, 1)])
