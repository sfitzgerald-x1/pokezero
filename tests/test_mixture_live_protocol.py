"""Mixture-only wire admission and real Showdown owner-stream integration."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from gpu_engine import cross_contract_evaluation as cross, mixture_actor, mixture_evaluation
from gpu_engine import mixture_live_protocol as wire, v5_live_protocol as legacy, v5_model
from pokezero import foulplay_bridge, set_source, set_source_mixture as mixtures
from pokezero import shared_gen3_vocab as vocab, v5_foulplay
from pokezero.live_protocol_actor import ActorContract
from pokezero.local_showdown import LocalShowdownConfig
from pokezero.showdown import _legal_action_mask
from pokezero.v5_model import V5ModelConfig
from pokezero.v5_python_collection import OwningEnv
from test_cross_contract_evaluation import archive, digest

APRIL = os.getenv('POKEZERO_SHOWDOWN_ROOT')
DECEMBER = os.getenv('POKEZERO_ENGINE_SHOWDOWN_ROOT')
OWN = 'gen3-2026-12'


def formats():
    return [mixtures.MixtureFormat(OWN if pin == cross.DECEMBER else f'month-{i}', pin, 1)
            for i, pin in enumerate(set_source.check_registry())]


def synthetic(path, binding, labels):
    mixture = mixtures.SetSourceMixture(formats(), 17, binding, 1813, labels.sha256,
                                        unknown_per_10000=500, live_per_10000=500, condition=True)
    model = V5ModelConfig(1813, binding, labels, width=8, attention_heads=2, expert_width=8,
                          value_hidden=(8, 8), value_bins=5)
    return archive(path, model, mixture=mixture), mixture, model


class GuardTests(unittest.TestCase):
    def test_schema_and_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path, _, model = synthetic(root / 'actor.npz', 'a' * 64,
                                       vocab.shared_label_vocabulary(['tackle'], ['ditto']))
            with self.assertRaisesRegex(ValueError, 'explicit original public v5'):
                legacy.load_factory(path, catalog=None, contract=ActorContract.champion(), enable_v5=True,
                    expected_archive_sha256=digest(path), expected_checkpoint_sha256='1' * 64,
                    expected_category_vocabulary_sha256=model.category_vocabulary_sha256,
                    expected_label_vocabulary_sha256=model.label_vocabulary.sha256,
                    expected_mechanics_revision=cross.ENGINE_MECHANICS_REVISION)
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(data['metadata_json'].tobytes())
                params = {k: data[k] for k in data.files if k != 'metadata_json'}
            for key, value in [('schema', v5_model.ARCHIVE_SCHEMA), ('self_moves', False),
                               ('v5_calc', {}), ('set_posterior_law', 3)]:
                bad = root / (key + '.npz')
                mixture_actor._write(bad, dict(meta, **{key: value}), params)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    wire.load_mixture_factory(bad)
            for key in ('expected_checkpoint_sha256', 'expected_archive_sha256'):
                with self.assertRaisesRegex(ValueError, 'SHA256 differs'):
                    wire.load_mixture_factory(path, **{key: '0' * 64})

    def test_single_source_remains_strict(self):
        declared = ActorContract.for_set_source(cross.DECEMBER, cross.ENGINE_MECHANICS_REVISION)
        with self.assertRaisesRegex(ValueError, 'declared operation'):
            v5_foulplay._refuse_declared(declared)
        with self.assertRaises(ValueError):
            replace(declared, categorical_vocab_size=1813)
        with self.assertRaises(ValueError):
            replace(declared, mixture_training='b' * 64, categorical_vocab_size=1813)
        self.assertNotIn('mixture_training', declared.identity())

    def test_explicit_panel_entry(self):
        config = SimpleNamespace(showdown_root=Path('target'), owning_allow_maybe_trapped_switches=True,
                                 resolved_foulplay_python=Path('python'), foulplay_root=Path('opponent'))
        pins = dict(expected_archive_sha256='1' * 64, expected_checkpoint_sha256='2' * 64)
        protocol = dict(foulplay_python=dict(path='python'))
        with patch('pokezero.v5_evaluation._require_foulplay_source') as check, \
                patch.object(wire, 'load_mixture_factory') as load, patch.object(v5_foulplay, 'run_panel') as panel:
            asyncio.run(v5_foulplay.load_and_run_mixture(config, 'actor.npz', conditioning_token=OWN,
                        foulplay_protocol=protocol, game_offsets=(0,), **pins))
            check.assert_called_once_with(protocol, (config.foulplay_root,))
            load.assert_called_once_with('actor.npz', showdown_root=config.showdown_root, world=None,
                conditioning_token=OWN, deterministic=True, compute_dtype='float32',
                allow_maybe_trapped_switches=True, **pins)
            panel.assert_awaited_once_with(config, load.return_value, enable_v5=True, game_offsets=(0,))


@unittest.skipUnless(DECEMBER, 'requires built engine checkout for the training vocabulary')
class MixtureWireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        ids = [item.format_id for item in formats()]
        cls.shared = vocab.load_shared_gen3_vocabulary(DECEMBER, format_ids=ids)
        cls.path, cls.mixture, cls.model = synthetic(Path(tmp.name) / 'actor.npz', cls.shared.binding, cls.shared.labels)

    def test_tokens(self):
        for expected, aliases in [(mixtures.UNKNOWN_FORMAT, ('unknown', 'UNKNOWN', 'UNKNOWN_FORMAT')),
                                  (mixtures.LIVE_FORMAT, ('live', 'LIVE', 'LIVE_FORMAT', 'live/latest')),
                                  (OWN, (OWN,))]:
            for alias in aliases:
                self.assertEqual(wire._token(alias, self.mixture, self.shared),
                                 cross._token(expected, self.mixture, self.shared))
        with self.assertRaisesRegex(ValueError, 'undeclared'):
            wire._token('gen3-2027-01', self.mixture, self.shared)

    def test_vocabulary_mismatch(self):
        for name, binding, labels in [('category', '0' * 64, self.shared.labels),
                                      ('labels', self.shared.binding, replace(self.shared.labels,
                                                                             source_binding_sha256='0' * 64))]:
            path, _, _ = synthetic(self.path.with_name(name + '.npz'), binding, labels)
            with self.assertRaisesRegex(ValueError, '1813-entry'):
                wire.load_mixture_factory(path, showdown_root=DECEMBER)

    def check_wire(self, root, token, legality):
        env = OwningEnv(LocalShowdownConfig(showdown_root=Path(root), set_belief_source=False))
        try:
            env.reset(seed=51087)
            opening = {seat: tuple(lines) for seat, lines in env.owner_lines.items()}
        finally:
            env.close()
        with jax.default_matmul_precision('highest'), jax.enable_x64(False):
            factory = wire.load_mixture_factory(self.path, showdown_root=root, conditioning_token=token,
                expected_archive_sha256=digest(self.path), expected_checkpoint_sha256='1' * 64)
            self.assertEqual(factory.config, self.model)
            self.assertTrue(factory.catalog.masks.self_moves)
            self.assertIsNone(factory.catalog.masks.set_posterior_law)
            self.assertEqual(factory.contract.switch_legality, legality)
            self.assertEqual(factory.catalog.masks.switch_legality, legality)
            legacy.prime_evaluation(factory, battle_id='prime', seed=51087, owner_lines=opening)
            actor = factory.create_actor()
            actor.begin_game(battle_id='wire', owner='p1', stream_id=1, seed=51087)
            try:
                actor.accept_owner_stream(battle_id='wire', owner='p1', generation=actor.generation,
                    prefix_sha256=actor.prefix_sha256, lines=opening['p1'])
                snapshot = actor.snapshot_boundary()
                decision = actor.decide(snapshot, rng=random.Random(7))
                request = json.loads(snapshot.own_request_line.split('|', 2)[2])
                mask = _legal_action_mask(request, allow_maybe_trapped=legality == 'request')
                self.assertEqual(actor.decision_observation(snapshot).legal_action_mask, mask)
                self.assertTrue(mask[decision.action_index])
                self.assertTrue(actor.choice(snapshot).startswith(('move ', 'switch ')))
                inputs = actor._backend.last_inputs
                appended = actor._backend.last_capture[3]
            finally:
                actor.close_game()

            value, row = cross._token(token, self.mixture, self.shared)
            expected = mixture_evaluation.shown_as(appended, row).categorical_ids[:, None]
            original = inputs['categorical_ids']
            np.testing.assert_array_equal(expected, vocab.apply_format_rows(np.asarray(original), np.array([row])))
            # Inspect the exact model input independently of the all-zero policy's logits.
            with jax.disable_jit(), patch.object(v5_model, 'forward', wraps=v5_model.forward) as forward:
                factory.forward(inputs)
                np.testing.assert_array_equal(forward.call_args.args[1]['categorical_ids'], expected)
                occupied = jnp.concatenate([original, expected])
                with self.assertRaisesRegex(ValueError, 'already holds'):
                    factory.forward(dict(inputs, categorical_ids=occupied))
                forward.assert_called_once()
            self.assertEqual(int(original[0, 0, vocab.FORMAT_TOKEN, vocab.FORMAT_COLUMN]), 0)

            config = foulplay_bridge.ControlledFoulPlayConfig(checkpoint=self.path, showdown_root=Path(root),
                policy_mode='raw', device='cpu', belief_set_source=True, allow_search_fallback=False,
                opponent_crash_retries=0, encoder_kind='jax-owning', owning_decision_timeout_seconds=60.,
                seed_start=7, games=1, foulplay_random_seed=101)
            with patch.object(foulplay_bridge, '_validate_external_paths'), patch(
                    'pokezero.live_protocol_runtime._checkpoint_sha', return_value='1' * 64):
                recipe = v5_foulplay._recipe(config, factory)
            for key, item in dict(archive_schema=mixture_actor.ARCHIVE_SCHEMA, conditioning_token=value,
                                  set_source_mixture_sha256=self.mixture.sha256, format_row=row,
                                  category_vocab_size=1813).items():
                self.assertEqual(recipe[key], item)
                self.assertEqual(json.loads(factory.metadata)[key], item)
            self.assertEqual(recipe['archive_sha256'], digest(self.path))
            with self.assertRaises(ValueError):
                replace(factory.contract, category_vocab_sha256='0' * 64)

    @unittest.skipUnless(APRIL, 'requires built April checkout')
    def test_april_unknown(self):
        self.check_wire(APRIL, 'UNKNOWN', 'execution')

    def test_december_own(self):
        self.check_wire(DECEMBER, OWN, 'request')

    def test_december_unknown(self):
        self.check_wire(DECEMBER, 'UNKNOWN', 'request')
