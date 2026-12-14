"""The Python reader under a declared set-posterior law: refused wherever it would serve, constructible only as the
named reference-only view (nightly). No checkpoint, process or model forward."""
from dataclasses import replace
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from pokezero.live_protocol_actor import (LiveProtocolActor, PythonBackend, PythonReferenceBackend,
                                          require_servable_backend)
from pokezero.showdown import PYTHON_LAW_NOT_THREADED, PythonLawNotThreaded, observation_from_player_state
import test_live_protocol_runtime as runtime_fixtures

ROOT = Path(__file__).resolve().parents[1]


def law_env(env, law):
    return replace(env, feature_masks=replace(env.feature_masks, set_posterior_law=law))


class LawFixture(unittest.TestCase):
    """The real factory path (live_protocol_runtime.champion_actor_factory -> backend(kind='python-owning') ->
    PythonBackend) over the authored production-history fixture, with the contract's law set as asked (the same
    binding as FactoryTests.bind, the law added before the factory binds the contract)."""
    def runTest(self):   # a fixture holder, not a test case of its own
        pass

    def setUp(self):
        self.addCleanup(patch.stopall)
        patch('subprocess.Popen', side_effect=AssertionError('no process')).start()
        patch('subprocess.run', side_effect=AssertionError('no runtime')).start()

    def factory(self, *, law, kind='python-owning'):
        from types import SimpleNamespace
        from test_saved_player_projection import ProductionHistoryTests
        from pokezero.live_protocol_actor import ActorContract, _mask_values, _vocab_sha
        history = ProductionHistoryTests(); history.setUp(); self.addCleanup(history.doCleanups)
        history.source.metadata = SimpleNamespace(source_hash='b' * 16)
        vocab, env = history.config.category_vocab, law_env(history.config, law)
        contract, policy, torch = runtime_fixtures.actor_fixtures.RawTransformerBindingTests().fixture()
        cfg = policy.result.model_config
        cfg.policy_id = 'authored-raw'
        cfg.category_vocab = tuple(vocab.tokens)
        cfg.categorical_vocab_size = vocab.size
        contract = replace(contract, category_vocab_sha256=_vocab_sha(vocab), categorical_vocab_size=vocab.size,
                           belief_set_source_hash='b' * 16, feature_masks=_mask_values(env.feature_masks),
                           set_posterior_law=law)
        for key, value in contract.feature_masks:
            setattr(cfg, {'exact_state': 'exact_state_enabled', 'stats_block': 'stats_block_enabled'}.get(key, key), value)
        model = policy.model
        model.eval = lambda: model
        model.to = lambda device: model
        patch.object(ActorContract, 'champion', return_value=contract).start()
        patch('pokezero.neural_policy.require_torch', return_value=torch).start()
        patch('pokezero.live_protocol_runtime._checkpoint_sha', return_value=contract.checkpoint_sha256).start()
        patch('pokezero.live_protocol_runtime._require_source').start()
        patch('pokezero.live_protocol_actor.require_contract_simulator_revision').start()
        config = runtime_fixtures.ControlledFoulPlayConfig(
            checkpoint=Path('/authored-champion'), showdown_root=Path('/authored-source'), policy_mode='raw',
            device='cpu', belief_set_source=True, allow_search_fallback=False, opponent_crash_retries=0,
            encoder_kind=kind, games=2)
        env = replace(env, showdown_root=config.showdown_root, node_binary=config.node_binary,
                      category_vocab=vocab, set_belief_source=None)
        try:
            factory = runtime_fixtures.champion_actor_factory(config)
        except PythonLawNotThreaded as error:   # selection refused (the factory is never built)
            factory = error
        return factory, (model, policy.result, env), contract, env


class ServingRefusalTests(unittest.TestCase):
    def setUp(self):
        self.fixture = LawFixture(); self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)

    def test_python_owning_serving_refuses_by_name_under_a_declared_law(self):
        # the real factory refuses at selection: champion_actor_factory builds no python-owning factory under a law
        for law in (2, 3):
            factory, _, _, _ = self.fixture.factory(law=law)
            self.assertIsInstance(factory, PythonLawNotThreaded)
            self.assertIn(PYTHON_LAW_NOT_THREADED, str(factory))
            self.assertIn('python-owning', str(factory))

    def test_the_runtime_backend_refuses_under_a_declared_law(self):
        # live_protocol_runtime.backend itself, reached with a law-off factory and a law contract
        factory, runtime, off_contract, _ = self.fixture.factory(law=None)
        law_contract = replace(off_contract, set_posterior_law=3)
        backend = factory.backend_factory
        # the factory binds the champion contract; let a law contract past its identity check to reach the selection
        with patch.object(type(off_contract), '__eq__', lambda a, b: True):
            with self.assertRaisesRegex(PythonLawNotThreaded, 'live_protocol_runtime.backend python-owning'):
                backend(law_contract, env_config=runtime[2], battle_id='authored-runtime', owner='p1', stream_id=1)

    def test_law_off_still_constructs_and_serves(self):
        factory, runtime, contract, _ = self.fixture.factory(law=None)
        actor = factory.actor(runtime)
        actor.begin_game(battle_id='authored-law-off', owner='p1', seed=0, stream_id=1)
        self.assertIs(type(actor._backend), PythonBackend)
        actor.close_game()

    def reference(self, law=3):
        _, _, contract, env = self.fixture.factory(law=law)
        return PythonReferenceBackend(contract, config=replace(env, set_belief_source=True),
                                      battle_id='authored-reference', owner='p1', stream_id=7), contract

    @staticmethod
    def snapshot(backend, contract):
        import hashlib
        from pokezero.live_protocol_actor import OwnerSnapshot
        from test_saved_player_projection import leads, request
        lines = tuple(leads())
        line = request('p1')
        backend.ingest(lines + (line,))
        prefix = hashlib.sha256()
        for item in lines:
            prefix.update((item + '\n').encode())
        return OwnerSnapshot(contract.namespace, 'authored-reference', 'p1', 0, 7, 0, lines, prefix.hexdigest(), 1, line)

    def test_the_reference_entry_constructs_and_encodes_under_the_law(self):
        backend, contract = self.reference()
        observation, _ = backend.encode(self.snapshot(backend, contract))
        self.assertGreater(len(observation.numeric_features), 0)
        # outside the reference backend's own encode, the very same env refuses by name
        with self.assertRaisesRegex(PythonLawNotThreaded, PYTHON_LAW_NOT_THREADED):
            backend.env.observe('p1')
        # and the production backend's encode, on the same env, refuses too
        with self.assertRaisesRegex(PythonLawNotThreaded, PYTHON_LAW_NOT_THREADED):
            PythonBackend.encode(backend, self.snapshot_again(backend, contract))

    def snapshot_again(self, backend, contract):
        import hashlib
        from pokezero.live_protocol_actor import OwnerSnapshot
        from test_saved_player_projection import leads, request
        lines, line = tuple(leads()), request('p1')
        prefix = hashlib.sha256()
        for item in lines:
            prefix.update((item + '\n').encode())
        return OwnerSnapshot(contract.namespace, 'authored-reference', 'p1', 0, 7, 0, lines, prefix.hexdigest(), 1, line)

    def test_no_flag_or_forged_capability_from_elsewhere_lifts_the_refusal(self):
        from pokezero import showdown
        backend, contract = self.reference()
        backend.ingest(tuple(__import__('test_saved_player_projection').leads())
                       + (__import__('test_saved_player_projection').request('p1'),))
        state = backend.env._state_for_player('p1')
        config = backend.env.config
        kwargs = dict(category_vocab=config.category_vocab, spec=config.observation_spec,
                      feature_masks=config.feature_masks)
        for extra in (dict(law_reference_only=True), dict(reference_only=True)):
            with self.assertRaises(TypeError):
                observation_from_player_state(state, **kwargs, **extra)
        backend.env._law_reference_only = True          # an attribute a caller might set changes nothing
        with self.assertRaisesRegex(PythonLawNotThreaded, PYTHON_LAW_NOT_THREADED):
            backend.env.observe('p1')
        for forged in ((object(), backend), (showdown._LAW_REFERENCE_ISSUED[0], object()),
                       (showdown._LAW_REFERENCE_ISSUED[0], PythonBackend.__new__(PythonBackend)), 'capability'):
            token = showdown._LAW_REFERENCE.set(forged)
            try:
                with self.assertRaisesRegex(PythonLawNotThreaded, PYTHON_LAW_NOT_THREADED):
                    observation_from_player_state(state, **kwargs)
            finally:
                showdown._LAW_REFERENCE.reset(token)
        with self.assertRaises(RuntimeError):
            showdown._issue_law_reference_capability()

    def test_contract_and_masks_disagreeing_cannot_serve(self):
        # contract law-off, masks law 3 (and the reverse): refused, never a law-less Python view served
        _, _, off_contract, _ = self.fixture.factory(law=None)
        _, _, law_contract, law_env_config = self.fixture.factory(law=3)
        for contract, env in ((off_contract, replace(law_env_config, set_belief_source=True)),
                              (law_contract, replace(law_env(law_env_config, None), set_belief_source=True))):
            actor = LiveProtocolActor(contract,
                                      backend_factory=lambda c, env=env, **identity: PythonBackend(c, config=env, **identity),
                                      policy_factory=lambda c: self.fail('no policy for a refused backend'))
            with self.assertRaises(ValueError):
                actor.begin_game(battle_id=f'authored-disagree-{id(env)}', owner='p1', seed=0, stream_id=1)

    def test_direct_construction_into_an_actor_refuses_by_name(self):
        _, _, contract, env = self.fixture.factory(law=3)
        actor = LiveProtocolActor(contract,
                                  backend_factory=lambda c, **identity: PythonBackend(
                                      c, config=replace(env, set_belief_source=True), **identity),
                                  policy_factory=lambda c: self.fail('no policy for a refused backend'))
        with self.assertRaisesRegex(PythonLawNotThreaded, PYTHON_LAW_NOT_THREADED):
            actor.begin_game(battle_id='authored-direct', owner='p1', seed=0, stream_id=1)

    def test_handing_the_reference_product_to_an_actor_refuses(self):
        for law in (None, 3):
            _, _, contract, env = self.fixture.factory(law=law)
            actor = LiveProtocolActor(
                contract,
                backend_factory=lambda c, **identity: PythonReferenceBackend(
                    c, config=replace(env, set_belief_source=True), **identity),
                policy_factory=lambda c: self.fail('no policy is built for a refused backend'))
            with self.assertRaisesRegex(PythonLawNotThreaded, 'reference-only Python view cannot serve'):
                actor.begin_game(battle_id=f'authored-reference-actor-{law}', owner='p1', seed=0, stream_id=1)
            with self.assertRaisesRegex(PythonLawNotThreaded, 'reference-only'):
                require_servable_backend(contract, PythonReferenceBackend.__new__(PythonReferenceBackend),
                                         context='direct')


class EncoderChokePointTests(unittest.TestCase):
    def setUp(self):
        from test_saved_player_projection import ProductionHistoryTests, leads, request
        history = ProductionHistoryTests(); history.setUp(); self.addCleanup(history.doCleanups)
        self.config = history.config
        from pokezero.local_showdown import LocalShowdownEnv
        env = LocalShowdownEnv(replace(self.config, set_belief_source=True))
        for line in tuple(leads()) + (request('p1'),):
            env._apply_event(dict(type='stream', stream='p1' if line.startswith('|request|') else 'omniscient',
                                  lines=[line]))
            env._sync_incremental_state()
        self.state = env._state_for_player('p1')

    def encode(self, law):
        masks = replace(self.config.feature_masks, set_posterior_law=law)
        return observation_from_player_state(self.state, category_vocab=self.config.category_vocab,
                                             spec=self.config.observation_spec, feature_masks=masks)

    def test_every_python_observation_refuses_under_a_declared_law(self):
        for law in (2, 3):
            with self.assertRaisesRegex(PythonLawNotThreaded, PYTHON_LAW_NOT_THREADED):
                self.encode(law)

    def test_law_off_encodes_unchanged(self):
        first, second = self.encode(None), self.encode(None)
        for name in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask'):
            self.assertEqual(__import__('numpy').asarray(getattr(first, name)).tobytes(),
                             __import__('numpy').asarray(getattr(second, name)).tobytes(), name)


class StateGateRegressionTests(unittest.TestCase):
    """The state gate's law-off Python reader (pin_gate's warm env and fidelity.run_one_game build exactly this
    config; the legal mask comes from the request) still constructs and runs on a real simulator under the refusal."""
    def test_the_state_gates_law_off_env_constructs_resets_and_steps(self):
        from tests._showdown_root import engine_showdown_root   # fails closed without the pinned checkout
        import shutil
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
        from pokezero.observation import ObservationFeatureMasks
        source = (ROOT / 'gpu_engine/pin_gate.py').read_text()
        self.assertIn('feature_masks=ObservationFeatureMasks(transition_token_budget=0)', source)
        node = shutil.which('node')
        self.assertIsNotNone(node)
        env = LocalShowdownEnv(LocalShowdownConfig(showdown_root=engine_showdown_root(), node_binary=node,
                                                   feature_masks=ObservationFeatureMasks(transition_token_budget=0)))
        try:
            result = env.reset(seed=670000001)
            steps = 0
            while env.terminal() is None and steps < 6:
                players = env.requested_players()
                self.assertTrue(players)
                actions = {}
                for player in players:
                    observation = env.observe(player)
                    legal = __import__('numpy').flatnonzero(__import__('numpy').asarray(observation.legal_action_mask))
                    self.assertGreater(len(legal), 0)
                    actions[player] = int(legal[0])
                env.step(actions)
                steps += 1
            self.assertGreater(steps, 0)
        finally:
            env.close()


# Every production site that constructs the Python reader, classified. A site that SERVES an actor must route through a
# guarded selection (LiveProtocolActor.begin_game's require_servable_backend, which every actor runs); the others build
# the Python view for comparison, reference or capture and never hand it to a forward pass.
CLASSIFIED = {
    'src/pokezero/live_protocol_runtime.py': 'serving: champion_actor_factory backend (refused under a declared law)',
    'gpu_engine/mc_ladder_captures.py': 'serving: LiveProtocolActor capture (refused in LiveProtocolActor.begin_game)',
    'src/pokezero/v5_teacher_public_root.py': 'not an actor: teacher public-root reconstruction',
    'gpu_engine/v5_owning_history.py': 'not an actor: owning-history reference',
    'gpu_engine/owning_python_reference.py': 'not an actor: owning Python reference',
    'gpu_engine/finite_gameplay_comparison.py': 'not an actor: finite gameplay comparison',
    'gpu_engine/fresh200_owner_reference.py': 'not an actor: fresh-200 owner reference',
}


class ConstructionSiteScanTests(unittest.TestCase):
    def test_every_python_reader_construction_site_is_classified(self):
        found = set()
        for top in ('src', 'gpu_engine', 'scripts'):
            for path in (ROOT / top).rglob('*.py'):
                text = path.read_text(errors='replace')
                if re.search(r'\bPythonBackend\(', text):
                    rel = path.relative_to(ROOT).as_posix()
                    if rel != 'src/pokezero/live_protocol_actor.py':
                        found.add(rel)
        self.assertEqual(found - set(CLASSIFIED), set(),
                         'a new site constructs the Python reader: classify it (serving sites need the law refusal)')

    def test_the_actor_and_the_serving_selections_carry_the_refusal(self):
        actor = (ROOT / 'src/pokezero/live_protocol_actor.py').read_text()
        begin = actor[actor.index('    def begin_game'):]
        begin = begin[:begin.index('\n    def ', 10)]
        self.assertIn('require_servable_backend(self.contract, self._backend', begin)
        runtime = (ROOT / 'src/pokezero/live_protocol_runtime.py').read_text()
        self.assertIn("require_python_law_threaded(c.set_posterior_law", runtime)
        bridge = (ROOT / 'src/pokezero/live_protocol_bridge.py').read_text()
        self.assertIn("context='OwningActorFactory python-owning'", bridge)
        legacy = (ROOT / 'src/pokezero/foulplay_bridge.py').read_text()
        self.assertIn("context='foulplay_bridge legacy-mixed encoder'", legacy)


if __name__ == '__main__':
    unittest.main()
