"""PromotionTests uses only stdlib. ActorTests runs with the CPU engine dependencies."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('promotion', ROOT / 'src/pokezero/multimeta_promotion.py')
promotion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(promotion)


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.panel = dict(latest='latest', own={str(i): f'id{i}' for i in range(9)},
                          unknown=['a', 'b', 'c', 'excluded'], excluded='excluded',
                          candidate='a'*64, parent='b'*64, opponents=['max_damage', 'c'*64])
        self.rows = []
        self.by_world = {}

        def actor(digest, token):
            return dict(archive_sha256=digest, conditioning_id=token, trained_from=[])

        def receipt(world, token, who, other):
            games = [[i, seat, 1, False, seat if who == 'candidate' else 2]
                     for i in range(10) for seat in range(2)]
            return dict(schema='pokezero.mixture_evaluation_receipt.v1', ruleset=world, first_cluster=0,
                        candidate=actor(self.panel[who], token), bank_sha256='d'*64, ruleset_sha256='e'*64,
                        opponent=other if other == 'max_damage' else actor(other, token), max_requests=2,
                        clusters=10, games=games, result=dict(games=20, ci90=[0, 0]),
                        bank_checked_against_training_seeds=True, bank_unchecked_reasons=[])

        for world, token in dict(self.panel['own'], **dict.fromkeys(self.panel['unknown'], 'unknown'),
                                 latest='live/latest').items():
            for who in ('candidate', 'parent'):
                rows = [receipt(world, token, who, other) for other in self.panel['opponents']]
                self.by_world[world, who] = rows
                self.rows.extend(rows)
        self.direct = receipt('latest', 'live/latest', 'candidate', self.panel['parent'])

    def run_gate(self):
        return promotion.evaluate(self.panel, self.rows, self.direct, samples=101, seed=42)

    def test_pass_and_scoring(self):
        report = self.run_gate()
        self.assertEqual(report['decision'], 'PROMOTE')
        self.assertEqual(report['macros']['own']['lower'], 50)
        self.assertEqual(report['worlds']['a']['confidence'], 1 - .05/13)
        self.assertEqual(report['direct']['estimate'], 100)
        self.assertEqual(report['worlds']['0']['seeds'], 10)
        self.assertEqual(promotion.game_score(0, True, None), 0)
        self.assertEqual(promotion.game_score(0, False, 1), 0)

    def test_failed_gates(self):
        for row in self.rows:
            for game in row['games']:
                game[-1] = 2
        for world in ('latest', '0', 'a'):
            for row in self.by_world[world, 'candidate']:
                for game in row['games']:
                    game[-1] = 1 - game[1]
        for game in self.direct['games']:
            game[-1] = 2
        report = self.run_gate()
        self.assertEqual(report['decision'], 'REJECT')
        self.assertEqual(set(report['failed_gates']),
                         {'latest.score', '0.score', 'a.score', 'own', 'unknown', 'direct.score'})

    def test_cluster_resampling_and_bounds(self):
        for row in [self.direct, *self.by_world['latest', 'candidate']]:
            for game in row['games'][:8]:
                game[-1] = 1 - game[1]
        report = self.run_gate()
        self.assertEqual(report, self.run_gate())
        self.assertEqual(report['worlds']['latest']['estimate'], 10)
        self.assertEqual(set(report['failed_gates']), {'latest.score', 'direct.lower'})
        self.assertEqual(report['direct']['lower'] % 10, 0)

    def test_caps_and_single_cell(self):
        for w in ('latest', *self.panel['own']):
            self.by_world[w, 'candidate'][0]['games'][0][2:] = [2, True, None]
        for row in self.by_world['a', 'candidate']:
            for game in row['games']:
                game[-1] = 2
            row['games'][0][-1] = 1
        failed = self.run_gate()['failed_gates']
        for name in ('latest.caps', 'historical.caps', '1.caps', 'a.score'):
            self.assertIn(name, failed)
        self.assertNotIn('unknown', failed)

    def test_equal_world_weights_and_percentile_ranks(self):
        # Double a losing world's seed count. It still gets one ninth of the macro.
        for role in ('candidate', 'parent'):
            for row in self.by_world['0', role]:
                row['games'] += [[g[0] + 10, *g[1:]] for g in row['games']]
                row['clusters'] = 20
                row['result']['games'] = 40
                if role == 'candidate':
                    for game in row['games']:
                        game[-1] = 1 - game[1]
        report = self.run_gate()
        self.assertAlmostEqual(report['macros']['own']['estimate'], 350 / 9)
        self.assertEqual(report['worst_world'], '0')
        self.assertEqual(report['failed_gates'], ['0.score'])
        strata = [(1, 0, list(range(520)))]
        self.assertEqual(promotion._summary(strata, 100, 260)[2], 1)
        self.assertEqual(promotion._summary(strata, 100)[2], 25)

    def test_incumbent_required_when_declared(self):
        self.panel['incumbent'] = 'f'*64
        with self.assertRaisesRegex(ValueError, 'direct duel'):
            self.run_gate()
        self.direct['opponent']['archive_sha256'] = self.panel['incumbent']
        self.assertEqual(self.run_gate()['decision'], 'PROMOTE')

    def test_bad_evidence(self):
        for change in (dict(bank_checked_against_training_seeds=False), dict(bank_unchecked_reasons=['missing']),
                       dict(refused_games=1), dict(games=[]), dict(bank_sha256='f'*64)):
            with patch.dict(self.rows[0], change), self.assertRaises(ValueError):
                self.run_gate()
        for g in self.rows[0]['games'][:2]:
            g[0] = 99
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            self.run_gate()
        for g in self.rows[0]['games'][:2]:
            g[0] = 0
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'missing paired'):
            self.run_gate()


class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from gpu_engine import mixture_actor as actor, mixture_evaluation
        from pokezero import mixture_runtime, rulesets
        from tests import test_multimeta_segments_and_eval as fixtures

        cls.actor, cls.evaluation = actor, mixture_evaluation
        # Use the existing registered trunk and January fork, with small weight tensors.
        fixtures.SegmentedPlanTests.setUpClass.__func__(cls)
        cls.latest = rulesets.get('gen3rb-2027-01')
        cls.history = rulesets.get('gen3rb-2025-06')
        cls.token = fixtures.FORMATS[fixtures.JUNE]
        cls.enterClassContext(patch.object(actor.v5_model, 'shapes', lambda c, **kw: {
            'weight': (3,), 'value_centers': (c.value_bins,)}))
        cls.pins = {}
        cls.paths = []
        lineage = []
        for role, name, plan, value in [('parent', 'trunk', cls.trunk, -2.), ('child', 'specialize', cls.child, 3.)]:
            launch = cls.launches[name]
            path = cls.root / (role + '.npz')
            cls.paths.append(path)
            edges = np.linspace(-1, 1, plan.model.value_bins + 1, dtype=np.float32)
            weights = dict(weight=np.full(3, value, np.float32), value_centers=(edges[:-1] + edges[1:]) / 2)
            metadata = dict(schema=actor.ARCHIVE_SCHEMA, model=plan.model.metadata(),
                            training_identity=mixture_runtime.training_identity(plan), trained_from=lineage,
                            self_moves=bool(plan.self_moves), tensor_sha256=actor._digests(weights),
                            parameter_count=3 + plan.model.value_bins, torch_source_sha256=actor.v5_model.TORCH_SOURCE_SHA256,
                            contract_source_sha256=actor.v5_model.CONTRACT_SOURCE_SHA256,
                            source_contract_sha256=actor.v5_model._sha(actor.contract.contract_descriptor()), **actor._FIELDS)
            metadata['checkpoint_sha256'] = ('a' if role == 'parent' else 'b') * 64
            actor.mixtures.write_declaration(metadata, plan.set_source_mixture)
            actor.mechanics.write_declaration(metadata, plan.mechanics_revision)
            result = actor._write(path, metadata, weights)
            cls.pins[role] = dict(declaration=launch['declaration'], runtime=launch['runtime'], plan_arm='B0',
                                  checkpoint_sha256=metadata['checkpoint_sha256'],
                                  archive_sha256=result['weights_archive_sha256'])
            lineage = [mixture_runtime.ancestor_identity(json.loads(Path(launch['declaration']['path']).read_bytes()))]
        cls.out = cls.root / 'derived.npz'
        cls.meta = actor.export_wise_ft(*cls.paths, cls.out, **cls.pins, alpha=.6)
        cls.side = dict(archive=dict(path=str(cls.out), sha256=cls.meta['weights_archive_sha256']),
                        wise_ft=dict(**cls.pins, alpha=.6), conditioning_id='live/latest')

    def test_float32_and_buffers(self):
        import numpy as np
        blend = self.actor.interpolate
        a = dict(x=np.array([2, -1], np.float32), y=np.array([3], np.int32))
        b = dict(a, x=np.array([1, 4], np.float32))
        for alpha in (.6, .8):
            got = blend(a, b, alpha)
            self.assertEqual(got['x'].dtype, np.float32)
            np.testing.assert_array_equal(got['x'], np.float32(1-alpha)*a['x'] + np.float32(alpha)*b['x'])
            np.testing.assert_array_equal(got['y'], a['y'])
        for alpha in (False, 0., 1., -.1, 1.1, '0.6', float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                blend(a, b, alpha)
        for bad in ({}, dict(b, x=b['x'][:1]), dict(b, x=b['x'].astype(float)), dict(b, y=a['y']+1)):
            with self.assertRaises(ValueError):
                blend(a, bad, .6)

    def test_checked_load_and_tampering(self):
        import numpy as np
        digest = self.side['archive']['sha256']
        params, meta, _, _ = self.actor.load_wise_ft(self.out, expected_archive_sha256=digest, **self.side['wise_ft'])
        np.testing.assert_allclose(params['weight'], 1., atol=2e-7)
        for role in self.pins:
            self.assertEqual(meta['wise_ft'][role]['archive_sha256'], self.pins[role]['archive_sha256'])
        with self.assertRaises(ValueError):
            self.actor.load(self.out, plan=self.child, expected_archive_sha256=digest, expected_checkpoint_sha256='b'*64)
        for key in ('parent', 'child'):
            with patch.dict(self.pins[key], archive_sha256='f'*64), self.assertRaises(ValueError):
                self.evaluation.load_side(self.side, self.latest, role='candidate')
        for change in (dict(archive=dict(self.side['archive'], sha256='f'*64)),
                       dict(wise_ft=dict(self.side['wise_ft'], alpha=.8))):
            with self.assertRaises(ValueError):
                self.evaluation.load_side(dict(self.side, **change), self.latest, role='candidate')

    def test_incompatible_sources(self):
        from types import SimpleNamespace
        source = self.actor._source
        left, right = [source(self.pins[k]) for k in ('parent', 'child')]
        fork, pin, options = right
        for bad in [(fork, pin, dict(options, revision='0'*40)),
                    (SimpleNamespace(plan=fork.plan, vocabulary={}), pin, options)]:
            with patch.object(self.actor, '_source', side_effect=[left, bad]), self.assertRaisesRegex(ValueError, 'incompatible'):
                self.actor.export_wise_ft(*self.paths, self.out, **self.pins, alpha=.6)

    def test_evaluation(self):
        actor = self.evaluation.load_side(self.side, self.latest, role='candidate')
        self.assertEqual(actor.identity()['wise_ft'], self.meta['wise_ft'])
        self.assertEqual(actor.ancestors[0].plan, self.trunk)
        self.assertEqual(self.evaluation.bank_unchecked_reasons([actor], self.latest, (900000000, 900000001)), [])
        with self.assertRaises(ValueError):
            self.evaluation.load_side(dict(self.side, conditioning_id=self.token), self.latest, role='candidate')

    def test_registered_panel_and_unchecked_bank(self):
        from types import SimpleNamespace
        from gpu_engine import v2_engine_eval_runner as runner, v2_engine_evaluation as scoring
        header = self.pins['parent']['declaration']
        document = dict(schema=self.evaluation.SCHEMA, ruleset=self.latest.name, set_source_root=str(self.root),
                        constructor_metadata=header, bank=header, plan_bank={}, panel=[0, 1],
                        max_requests=2, candidate=self.side, opponent='max_damage')
        cells = [scoring.Cell(0, 7, seat, ('a', 'b')) for seat in (0, 1)]
        outcomes = [scoring.Terminal(7, 0, 1, False, 2), scoring.Terminal(7, 1, 2, True, None)]
        self.enterContext(patch.object(runner, '_bank_slice', return_value=([{}], 0, (900000000, 900000001))))
        self.enterContext(patch.object(runner, '_declared_schedule', return_value=cells))
        self.enterContext(patch.object(runner, '_declared_decode', return_value=(None, None)))
        self.enterContext(patch.object(self.evaluation, 'build_world', return_value=SimpleNamespace(metadata={}, show={})))
        self.enterContext(patch.object(self.evaluation, 'make_match', return_value=(None, None)))
        play = self.enterContext(patch.object(runner, '_play', return_value=outcomes))
        receipt = self.evaluation.evaluate(document, batch_size=2)
        self.assertEqual(receipt['result']['score'], .25)
        self.assertTrue(receipt['bank_checked_against_training_seeds'])
        play.return_value = outcomes[:1]
        with self.assertRaisesRegex(ValueError, 'missing terminals'):
            self.evaluation.evaluate(document, batch_size=2)
        with patch.object(self.evaluation, 'bank_unchecked_reasons', return_value=['missing']), \
                self.assertRaisesRegex(ValueError, 'checked bank'):
            self.evaluation.evaluate(document, batch_size=2)

    def test_serving_ordinary_mask_and_conditioning(self):
        import jax.numpy as jnp
        from types import SimpleNamespace
        from gpu_engine import engine_device_observation as encoder, v2_engine_evaluation_device as device
        from pokezero import mixture_serving as serving
        side = dict(self.pins['parent'], conditioning_id=self.token, ancestors=[])
        side['archive'] = dict(path=str(self.paths[0]), sha256=side.pop('archive_sha256'))
        self.enterContext(patch.object(serving.mechanics_guard, 'require_admitted_tables'))
        world = SimpleNamespace(engine='engine', tables={True: 'tables'})
        self.enterContext(patch.object(self.evaluation, 'build_world', return_value=world))
        actor = serving.bind(expected=None, side=side, ruleset=self.history.name, set_source_root=str(self.root),
                             constructor_metadata=side['declaration'])
        blank = encoder.Observation(*(None,) * len(encoder.Observation._fields))
        observation = blank._replace(categorical_ids=jnp.zeros((1, 29, 41), jnp.int32), error=jnp.zeros(1, jnp.int32),
                                     legal_action_mask=jnp.arange(9)[None, :] == 2)
        observe = self.enterContext(patch.object(device, '_observe', return_value=observation))
        self.enterContext(patch.object(encoder, 'actor_inputs', lambda obs: obs.categorical_ids))
        self.enterContext(patch.object(encoder, 'map_actions', lambda obs, state, sides, actions: actions))
        output = SimpleNamespace(policy_logits=jnp.arange(9.)[None, :], value=jnp.zeros(1), valid=jnp.ones(1, bool))
        forward = self.enterContext(patch.object(device.v5_model, 'forward', return_value=output))
        action, valid = actor.choose(None, None, None, None, None, None)
        self.assertEqual((action.tolist(), valid.tolist()), ([2], [True]))
        self.assertEqual(int(forward.call_args.args[1][0, 0, 40]), self.shared.format_row(self.token))
        self.assertEqual(forward.call_args.kwargs['compute_dtype'], 'float32')
        observe.return_value = observation._replace(legal_action_mask=jnp.zeros((1, 9), bool))
        self.assertEqual(actor.choose(None, None, None, None, None, None)[1].tolist(), [False])

    def test_serving(self):
        from types import SimpleNamespace
        from pokezero import mixture_serving as serving
        with self.assertRaises(ValueError):
            self.actor.mixtures.refuse_actor_export(self.meta, context='test')
        header = self.side['wise_ft']['parent']['declaration']
        self.enterContext(patch.object(serving.mechanics_guard, 'require_admitted_tables'))
        world = SimpleNamespace(engine='engine', tables={True: 'tables'})
        with patch.object(self.evaluation, 'build_world', return_value=world), \
                patch.object(self.evaluation, 'policy_opponent', return_value=lambda params: params) as policy:
            for i, (target, token) in enumerate([(self.latest, 'live/latest'), (self.history, 'unknown'),
                                                  (self.history, self.token)]):
                options = dict(ruleset=target.name, side=dict(self.side, conditioning_id=token),
                               constructor_metadata=header, set_source_root=str(self.root))
                path = self.root / f'contract{i}.json'
                actor = serving.export(path, **options)
                self.assertEqual(actor.contract['format_row'], self.shared.format_row(token))
                policy.assert_called_with(self.child.model, 'tables', self.shared.format_row(token))
                self.assertIn('weight', serving.bind(expected=json.loads(path.read_bytes()), **options).choose())
                with self.assertRaises(ValueError):
                    serving.bind(expected=dict(actor.contract, action_count=10), **options)
            for token in (None, 'live/latest', 'invalid'):
                with self.assertRaises(ValueError):
                    serving.bind(expected=None, **dict(options, side=dict(self.side, conditioning_id=token)))
