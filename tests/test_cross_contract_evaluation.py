"""CPU JAX integration with real April and December teams and small synthetic actor archives."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from gpu_engine import champion, cross_contract_device as device, cross_contract_evaluation as cross
from gpu_engine import mixture_actor, mixture_evaluation, v5_model
from pokezero import mechanics_revision, multimeta_promotion, posterior_law_flag, set_posterior_tables, set_source
from pokezero import set_source_mixture as mixtures, shared_gen3_vocab, v5_calc_model, v5_contract
from pokezero.dex import load_showdown_dex
from pokezero.live_protocol_actor import ActorContract
from pokezero.v5_model import V5ModelConfig
from pokezero.v5_phasec import category_binding

APRIL = os.getenv('POKEZERO_SHOWDOWN_ROOT')
ENGINE = os.getenv('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.getenv('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(path, model, *, mixture=None, layer=None, tables=None):
    params = {k: np.zeros(shape, np.float32) for k, shape in v5_model.shapes(model).items()}
    edges = np.linspace(-1, 1, model.value_bins + 1, dtype=np.float32)
    params['value_centers'] = (edges[1:] + edges[:-1]) / 2
    meta = dict(model=model.metadata(), self_moves=True, checkpoint_sha256='1' * 64,
                source_contract_sha256=v5_model._sha(v5_contract.contract_descriptor()),
                torch_source_sha256=v5_model.TORCH_SOURCE_SHA256,
                contract_source_sha256=v5_model.CONTRACT_SOURCE_SHA256, **mixture_actor._FIELDS)
    if mixture is not None:
        meta.update(schema=mixture_actor.ARCHIVE_SCHEMA, trained_from=[],
                    training_identity=dict(run_id='synthetic', pool_sha256='2' * 64, team_rows=[0, 2]))
        mixtures.write_declaration(meta, mixture)
        mechanics_revision.write_declaration(meta, cross.ENGINE_MECHANICS_REVISION)
    else:
        meta.update(schema=v5_model.ARCHIVE_SCHEMA, v5_calc=layer, checkpoint_sha256='3' * 64)
        posterior_law_flag.write_declaration(meta, *posterior_law_flag.run_declaration(3))
        params.update(v5_calc_model.archive_arrays(tables, v5_calc_model.zero_layer(model.width)))
    meta.update(parameter_count=sum(x.size for x in params.values()), tensor_sha256=mixture_actor._digests(params))
    mixture_actor._write(path, meta, params)
    return path


class DeviceChecks(unittest.TestCase):
    def test_split_loop_caps_and_refuses_only_divergent_fold_rows(self):
        from collections import namedtuple
        from types import SimpleNamespace

        State = namedtuple('State', 'done winner hp')
        raw = State(jnp.zeros(2, bool), jnp.full(2, -1), jnp.ones(2, jnp.int32))
        features = SimpleNamespace(switch_legality=device.request_view.EXECUTION)
        own = SimpleNamespace(features=features, belief=object())
        rival = SimpleNamespace(features=features, belief=object())
        seats = jnp.array([0, 1], jnp.int32)
        requested = jnp.ones((2, 2), bool)

        def choose(*args):
            return jnp.zeros_like(seats), ~raw.done, jnp.ones((2, 2), jnp.int32)

        def step(state, actions, engine, public, *, belief_tables, chance_inputs):
            if belief_tables is rival.belief:
                state = state._replace(hp=state.hp.at[1].set(0))
            result = device.transition.StepResult(state, raw.done, raw.done)
            return device.transition.device_public.PublicStepResult(result, public)

        run = device._batch(None, own, rival, choose, choose, max_requests=2)
        with jax.disable_jit(), \
                mock.patch.object(device.transition, 'initialize_with_public', return_value=(raw, seats)), \
                mock.patch.object(device.sampling, 'request_seats', return_value=requested), \
                mock.patch.object(device.sampling, 'refused_boundaries', return_value=raw.done), \
                mock.patch.object(device.transition, 'action_mask', return_value=jnp.ones((2, 2, 9), bool)), \
                mock.patch.object(device.state_module, 'forced_seats', return_value=~requested), \
                mock.patch.object(device.transition, 'sample_chance_inputs', side_effect=[object(), object()]) as draw, \
                mock.patch.object(device.transition, 'step_with_public', side_effect=step) as advance:
            status, _, requests, totals = run(raw, seats, seats, ~raw.done, None, None, None, own, rival, ())
        np.testing.assert_array_equal(status, [device.CAPPED, device.REFUSED])
        np.testing.assert_array_equal(requests, [2, 1])
        np.testing.assert_array_equal(totals, [[2, 2], [1, 1]])
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(advance.call_count, 4)
        for first, second in zip(advance.call_args_list[::2], advance.call_args_list[1::2]):
            self.assertIs(first.kwargs['chance_inputs'], second.kwargs['chance_inputs'])

    def test_state_mismatch_is_per_lane(self):
        left = dict(active=jnp.zeros((2, 2), jnp.int32), hp=jnp.ones((2, 2, 6)), optional=None)
        right = dict(left, hp=left['hp'].at[1, 0, 5].set(0))
        np.testing.assert_array_equal(jax.jit(device._different)(left, right), [False, True])

    def test_only_public_reveals_replace_source_possibilities(self):
        from types import SimpleNamespace
        from pokezero import showdown
        # Only the first of two slots is public. Neither revealed ID has
        # an April lexical row. The second slot must contribute no lookups.
        present = jnp.array([[True, False, False, False, False, False]])
        values = jnp.array([[1, 1, 0, 0, 0, 0]])
        view = SimpleNamespace(present=present, item=values, ability=values)
        lexical = jnp.array([0, 0])
        tables = SimpleNamespace(items=jnp.array([0, 900]), abilities=jnp.array([0, 915]),
                                 belief=SimpleNamespace(engine_item=lexical, engine_ability=lexical))
        ids = jnp.zeros((1, 29, 41), jnp.int32)
        obs = device.encoder.Observation(categorical_ids=ids, **{
            key: None for key in device.encoder.Observation._fields if key != 'categorical_ids'})
        legal = jnp.ones((1, 2, 9), bool)
        with mock.patch.object(device.trackers, 'readout', return_value=view), \
                mock.patch.object(device.encoder, 'encode', return_value=obs):
            result = device._observe(None, None, jnp.array([1]), legal, tables)
        expected = ids.at[:, (7, 23), showdown.CATEGORY_BELIEF_ITEM_OFFSET].set(900)
        expected = expected.at[:, (7, 23), showdown.CATEGORY_BELIEF_ABILITY_OFFSET].set(915)
        np.testing.assert_array_equal(result.categorical_ids, expected)
        legacy = SimpleNamespace(tokens=range(899), oov_buckets=16)
        safe, counts = jax.jit(lambda ids: device._categories(ids, legacy))(result.categorical_ids)
        np.testing.assert_array_equal(safe, ids)
        np.testing.assert_array_equal(counts, [[4, 4]])

    def test_nonfinite_and_illegal_logits(self):
        from types import SimpleNamespace
        observation = SimpleNamespace(legal_action_mask=jnp.array([[False, True, True]] * 2),
                                      error=jnp.zeros(2, jnp.int32))
        output = v5_model.Output(jnp.array([[99., 0., 1.], [jnp.nan, 1., 0.]]),
                                 jnp.zeros(2), None, jnp.ones(2, bool))
        actions, valid = device._choose(output, observation)
        np.testing.assert_array_equal(actions, [2, 1])
        np.testing.assert_array_equal(valid, [True, False])


@unittest.skipUnless(APRIL and ENGINE, 'requires both built Showdown checkouts')
class CrossContractGames(unittest.TestCase):
    # As in test_gpu_engine_gen3_closure.py, run battles eagerly on CPU to
    # avoid compiling both real-table engine folds inside the request loop.
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.world = cross._world(APRIL, ENGINE)
        base = shared_gen3_vocab.load_shared_gen3_vocabulary(ENGINE, format_ids=())
        ids = [f'month-{i}' for i in range(1813 - base.size)]
        cls.shared = shared_gen3_vocab.load_shared_gen3_vocabulary(ENGINE, format_ids=ids)
        cls.vocabulary = cls.root / 'shared.json'
        cls.vocabulary.write_text(json.dumps(cls.shared.document()))
        formats = [mixtures.MixtureFormat(name, pin, 1) for name, pin in zip(ids, set_source.check_registry())]
        cls.mixture = mixtures.SetSourceMixture(formats, 17, cls.shared.binding, 1813, cls.shared.labels.sha256,
                                                unknown_per_10000=500, live_per_10000=500, condition=True)
        dims = dict(width=8, attention_heads=2, expert_width=8, value_hidden=(8, 8), value_bins=5)
        cls.model = V5ModelConfig(1813, cls.shared.binding, cls.shared.labels, layers=3, **dims)
        cls.a = archive(cls.root / 'a.npz', cls.model, mixture=cls.mixture)
        legacy = cls.world.legacy
        model = V5ModelConfig(916, category_binding(legacy), cls.world.labels, layers=6, **dims)
        dex = load_showdown_dex(APRIL)
        k1 = set_posterior_tables.build(cls.world.source, dex, set_posterior_tables.k1_prior(cls.world.source))
        vocab = cls.root / 'legacy.json'
        vocab.write_text(json.dumps(dict(tokens=legacy.tokens)))
        runtime = dict(showdown=cls.world.april, category_vocabulary=dict(path=str(vocab), sha256=digest(vocab)))
        tables, calc, _ = v5_calc_model.build(runtime, model, k1, dex=dex, set_posterior_law=3)
        cls.b = archive(cls.root / 'b.npz', model, layer=v5_calc_model.declaration(calc, width=model.width),
                        tables=tables)

    def test_legacy_mirrored_games(self):
        # Check the actual device inputs on every decision. An all-zero actor
        # would otherwise give the same logits even if its token went missing.
        forward = v5_model.forward
        seen = set()

        def checked(params, inputs, config, **options):
            size = config.category_vocab_size
            seen.add(size)
            category = {1813: self.shared.category, 916: self.world.legacy}[size]
            expected = self.shared.format_row(mixtures.UNKNOWN_FORMAT) if size == 1813 else 0
            ids = inputs['categorical_ids'][:, 0, 0]
            correct = (ids[:, 40] == expected) & (ids[:, 2] == category.encode('field'))
            result = forward(params, inputs, config, **options)
            return result._replace(valid=result.valid & correct)

        with mock.patch.object(cross, '_world', return_value=self.world), jax.default_device(jax.devices('cpu')[0]), \
                mock.patch.object(v5_model, 'forward', checked), jax.disable_jit():
            r = cross.evaluate(candidate=self.a, opponent=self.b,
                               batch_size=4, games=4, seed=71)
        self.assertEqual(seen, {1813, 916})
        self.assertEqual((r['world'], r['set_source'], r['team_generator_commit'], r['team_seed_domain']),
                         ('april', cross.APRIL, self.world.april['commit'], 'pokezero-cross-contract-april-v1'))
        self.assertEqual(r['legacy_oov']['occurrences'], 0)
        self.assertGreater(r['legacy_oov']['checked'], 0)
        self.assertEqual(r['schema'], cross.SCHEMA)
        self.assertNotEqual(r['schema'], mixture_evaluation.RECEIPT_SCHEMA)
        self.assertFalse(r['promotion_eligible'])
        with self.assertRaises(ValueError):
            multimeta_promotion._games(r)
        self.assertEqual(r['mechanics_revision'], cross.ENGINE_MECHANICS_REVISION)
        for key in ('refused', 'state_mismatches', 'illegal_actions', 'nonfinite_logits'):
            self.assertEqual(r[key], 0)
        for side, path, schema, size, binding in (
                ('candidate', self.a, mixture_actor.ARCHIVE_SCHEMA, 1813, self.shared.binding),
                ('opponent', self.b, v5_model.ARCHIVE_SCHEMA, 916, category_binding(self.world.legacy))):
            info = r[side]
            self.assertEqual((info['schema'], info['archive_sha256']), (schema, digest(path)))
            self.assertEqual((info['category_vocab_size'], info['category_vocabulary_sha256']), (size, binding))
            self.assertTrue(info['self_moves'])
        self.assertEqual(r['candidate']['format_row'], self.shared.format_row(mixtures.UNKNOWN_FORMAT))
        self.assertEqual(r['conditioning_token'], mixtures.UNKNOWN_FORMAT)
        self.assertEqual((r['opponent']['law'], r['opponent']['calc'], r['opponent']['layers']),
                         (3, 'pokezero.v5_calc.2', 6))
        self.assertEqual((r['games'], r['mirrored_pairs'], r['candidate_p1'], r['candidate_p2']), (4, 2, 2, 2))
        self.assertEqual([g[:2] for g in r['terminals']], [[71, 0], [71, 1], [72, 0], [72, 1]])
        points = [multimeta_promotion.game_score(s, c, w) for _, s, _, c, w in r['terminals']]
        self.assertEqual(r['score'], sum(points) / 4)
        self.assertEqual(r['paired_cluster_se'], abs(sum(points[:2]) - sum(points[2:])) / 4)
        self.assertEqual(sum(r[k] for k in ('wins', 'ties', 'losses', 'caps')), 4)
        self.assertEqual(r['games_per_second'], 4 / r['wall_seconds'])
        self.assertEqual(r['bank_sha256'], v5_model._sha(cross._bank(self.world, 71, 4)))

    def test_december_mirrored_games(self):
        with jax.default_device(jax.devices('cpu')[0]), jax.disable_jit():
            r = cross.evaluate(candidate=self.a, opponent=self.b, world='december', seed=13, games=2)
        self.assertEqual((r['world'], r['set_source'], r['team_generator_commit'], r['team_seed_domain']),
                         ('december', 'sets-24c80eef', cross.ENGINE_MECHANICS_REVISION,
                          'pokezero-cross-contract-december-v1'))
        self.assertEqual(r['conditioning_token'], mixtures.UNKNOWN_FORMAT)
        self.assertEqual(r['opponent']['belief_source_hash'], self.world.source.metadata.source_hash)
        self.assertEqual(r['candidate']['belief_source_hash'], r['belief_source_hash'])
        self.assertNotEqual(r['belief_source_hash'], r['opponent']['belief_source_hash'])
        self.assertEqual([g[:2] for g in r['terminals']], [[13, 0], [13, 1]])
        for key in ('refused', 'state_mismatches', 'illegal_actions', 'nonfinite_logits', 'caps'):
            self.assertEqual(r[key], 0)
        self.assertGreater(r['legacy_oov']['occurrences'], 0)

    def test_december_psybeam_and_strict_april(self):
        from pokezero.showdown import CATEGORY_BELIEF_MOVE_OFFSET
        # December seed 13 leads P2 with Ledian and Psybeam in slot four.
        # The same private team is seen once by each reader in the mirror.
        raw, seen = [], {}
        observe, forward = device._observe, v5_model.forward

        def observed(*args, **kwargs):
            obs = observe(*args, **kwargs)
            if args[4].belief.law is not None:
                jax.debug.callback(lambda ids, legal: raw.append((np.asarray(ids), np.asarray(legal))),
                                   obs.categorical_ids, obs.legal_action_mask)
            return obs

        def checked(params, inputs, config, **options):
            size = config.category_vocab_size
            jax.debug.callback(lambda ids: seen.update({size: np.asarray(ids)}), inputs['categorical_ids'][:, 0])
            return forward(params, inputs, config, **options)

        with jax.default_device(jax.devices('cpu')[0]), mock.patch.object(device, '_observe', observed), \
                mock.patch.object(v5_model, 'forward', checked), jax.disable_jit():
            r = cross.evaluate(candidate=self.a, opponent=self.b, world='december', seed=13,
                               games=2, batch_size=3, max_requests=1)
            jax.effects_barrier()
        self.assertEqual(len(raw), 1)
        ids, legal = raw[0]
        self.assertTrue(legal[0, 3])
        self.assertFalse(self.world.legacy.is_enumerated('move:psybeam'))
        self.assertEqual(seen[1813][1, 16, 0], self.shared.category.encode('move:psybeam'))
        self.assertIn(self.shared.category.encode('belief:possible_move:psybeam'),
                      seen[1813][1, 1, CATEGORY_BELIEF_MOVE_OFFSET:CATEGORY_BELIEF_MOVE_OFFSET + 4])
        self.assertEqual(seen[916][0, 16, 0], 0)
        # Count only the real lanes, including both private and action tokens.
        missing = ids[:2] > len(self.world.legacy.tokens)
        self.assertEqual(int(missing.sum()), 2)
        np.testing.assert_array_equal(seen[916][:2], np.where(missing, 0, ids[:2]))
        checked_count = int(np.count_nonzero(ids[:2]))
        self.assertEqual(r['legacy_oov'], dict(occurrences=2, checked=checked_count, rate=2 / checked_count))

        april = cross._bank(self.world, 13, 2)
        fields = april[0]['teams']['p2'].split('|')
        fields[4] = 'psybeam,' + fields[4].split(',', 1)[1]
        april[0]['teams']['p2'] = '|'.join(fields)
        with jax.disable_jit(), mock.patch.object(cross, '_world', return_value=self.world), \
                mock.patch.object(cross, '_bank', return_value=april), self.assertRaisesRegex(ValueError, 'OOV'):
            cross.evaluate(candidate=self.a, opponent=self.b, world='april', seed=13)

    def test_identical_policies_swap_seats(self):
        with mock.patch.object(cross, '_world', return_value=self.world), \
                jax.default_device(jax.devices('cpu')[0]), jax.disable_jit():
            r = cross.evaluate(candidate=self.a, opponent=self.a, candidate_vocabulary=self.vocabulary,
                               opponent_vocabulary=self.vocabulary, seed=71, games=2, batch_size=3)
        left, right = r['terminals']
        self.assertEqual((left[1], right[1]), (0, 1))
        self.assertEqual(left[2:], right[2:])
        self.assertEqual((r['caps'], r['score'], r['wins'] - r['losses']), (0, .5, 0))

    def test_invalid_binding_and_token(self):
        from dataclasses import replace
        with self.assertRaisesRegex(ValueError, 'archive SHA256'):
            cross._reader(self.a, 'mixture', self.world, expected_sha256='0' * 64)
        meta, _ = cross._metadata(self.b)
        meta['model']['category_vocabulary_sha256'] = '0' * 64
        wrong = self.root / 'wrong-legacy.npz'
        with np.load(self.b, allow_pickle=False) as data:
            mixture_actor._write(wrong, meta, {k: data[k] for k in data.files if k != 'metadata_json'})
        with self.assertRaisesRegex(ValueError, 'namespace'):
            cross._reader(wrong, 'auto', self.world)
        # Historical April v5 checkpoints use the full April dex move label vocabulary;
        # admit both verified April vocabularies while refusing any other digest.
        dex_model = V5ModelConfig(916, category_binding(self.world.legacy), self.world.dex_labels,
                                  layers=6, width=8, attention_heads=2, expert_width=8, value_hidden=(8, 8), value_bins=5)
        dex_v5 = self.root / 'b-dex-labels.npz'
        with np.load(self.b, allow_pickle=False) as orig:
            dex_meta, _ = cross._metadata(self.b)
            dex_meta['model'] = dex_model.metadata()
            dex_tensors = {k: orig[k] for k in orig.files if k != 'metadata_json'}
            dex_meta['tensor_sha256'] = mixture_actor._digests(dex_tensors)
            mixture_actor._write(dex_v5, dex_meta, dex_tensors)
        dex_reader = cross._reader(dex_v5, 'v5', self.world)
        self.assertEqual(dex_reader.identity['kind'], 'v5')
        bad_lbl_meta, _ = cross._metadata(dex_v5)
        bad_lbl_meta['model']['label_vocabulary_sha256'] = '0' * 64
        bad_lbl = self.root / 'wrong-label.npz'
        with np.load(dex_v5, allow_pickle=False) as orig:
            mixture_actor._write(bad_lbl, bad_lbl_meta, {k: orig[k] for k in orig.files if k != 'metadata_json'})
        with self.assertRaisesRegex(ValueError, 'namespace'):
            cross._reader(bad_lbl, 'v5', self.world)
        bad = archive(self.root / 'tampered.npz', replace(self.model, category_vocabulary_sha256='0' * 64),
                      mixture=self.mixture)
        with self.assertRaisesRegex(ValueError, 'vocabular'):
            cross._reader(bad, 'mixture', self.world, vocabulary=self.vocabulary)
        with self.assertRaisesRegex(ValueError, 'conditioning token'):
            cross._reader(self.a, 'mixture', self.world, token='bogus', vocabulary=self.vocabulary)
        for token, value in (('LIVE', mixtures.LIVE_FORMAT), ('month-0', 'month-0')):
            self.assertEqual(cross._token(token, self.mixture, self.shared), (value, self.shared.format_row(value)))

    def test_wise_ft_requires_external_archive_pin(self):
        meta, _ = cross._metadata(self.a)
        meta['schema'] = mixture_actor.WISE_SCHEMA
        path = self.root / 'blend.npz'
        mixture_actor._write(path, meta, {})
        spec = self.root / 'blend.json'
        pins = dict(parent={}, child={}, alpha=.5)
        spec.write_text(json.dumps(pins))
        trunk = mock.Mock()
        trunk.plan.set_source_mixture = self.mixture
        fork = mock.Mock(vocabulary=self.shared.document())
        fork.plan.model = self.model
        with mock.patch.object(mixture_actor, 'load_wise_ft', return_value=({}, meta, trunk, fork)) as load:
            for kind in ('mixture', 'auto'):
                for pin in (None, ''):
                    with self.subTest(kind=kind, pin=pin), self.assertRaisesRegex(ValueError, 'explicit archive SHA256'):
                        cross._reader(path, kind, self.world, wise_ft=spec, expected_sha256=pin)
                with self.assertRaisesRegex(ValueError, 'archive SHA256 differs'):
                    cross._reader(path, kind, self.world, wise_ft=spec, expected_sha256='0' * 64)
            load.assert_not_called()
            pin = digest(path)
            reader = cross._reader(path, 'mixture', self.world, wise_ft=spec, expected_sha256=pin)
            load.assert_called_once_with(path, expected_archive_sha256=pin, **pins)
            self.assertEqual(reader.identity['archive_sha256'], pin)

    def test_champion_refuses_wrong_config_with_9375_identity(self):
        config = champion.Config(width=8, feedforward=8, heads=2)
        params = {k: np.zeros(shape, np.float32) for k, shape in champion.shapes(config).items()}
        path = self.root / 'champion.npz'
        mixture_actor._write(path, dict(schema='pokezero.gpu_champion_forward.v1', config=asdict(config),
                                        checkpoint_sha256=ActorContract.champion().checkpoint_sha256,
                                        parameter_count=sum(x.size for x in params.values())), params)
        with self.assertRaisesRegex(ValueError, 'original 9375 champion'):
            cross._reader(path, 'auto', self.world, expected_sha256=digest(path))

    def test_champion_is_a_distinct_23_token_reader(self):
        config = champion.Config()
        path = self.root / 'champion-default.npz'
        loaded = mixture_actor._write(path, dict(schema='pokezero.gpu_champion_forward.v1', config=asdict(config),
                                                 checkpoint_sha256=ActorContract.champion().checkpoint_sha256), {})
        with mock.patch.object(champion, 'load', return_value=({}, config, loaded)):
            info = cross._reader(path, 'auto', self.world, expected_sha256=digest(path)).identity
        self.assertEqual((info['kind'], info['self_moves'], info['law'], info['calc']), ('champion', False, None, None))
