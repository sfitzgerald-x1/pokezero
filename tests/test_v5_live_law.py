"""The set-posterior law on the live raw path (workstream P): archive declaration checks at serving, and the law inputs
through the live actor's compiled-function seam.

- take_declaration refuses any (set_posterior_law, set_posterior_law_sha256) that differs from the serving catalog's
  (law 3 on a law-off catalog, law off on a law catalog, a hash bound to another prior or source); law off on both sides
  returns the caller's contract and catalog objects unchanged.
- archive_law reads only the archive metadata's declared version.
- A law catalog served through load_factory: the captured B2 encode is the compiled law encode, fed the adapter's
  incremental host-fold law inputs, and the v5 tail comes from those same inputs (lanes 0-63 are the inputs' lanes).
- The recorded adapter on the compiled-function seam encodes exactly as without it.

Literal test source: the host fold is a stub returning fixed law rows (the real-source host fold is gated separately)
and the K1 prior is the literal prior of test_set_posterior_law_b2.
"""
from dataclasses import replace
import json
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pokezero import posterior_law_flag as flag
from pokezero.set_posterior_tables import K1_PRIOR_SHA256


def _catalog(law, source_hash='5' * 16):
    return SimpleNamespace(masks=SimpleNamespace(set_posterior_law=law, self_moves=False),
                           source=SimpleNamespace(source_hash=source_hash))


class TakeDeclaration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import v5_live_protocol as p
        cls.p = p

    def contract(self, law):
        return SimpleNamespace(set_posterior_law=law, self_moves=False)

    def metadata(self, law, sha=None):
        document = {}
        if law is not None:
            flag.write_declaration(document, law, sha or flag.declaration(law, prior_sha256=K1_PRIOR_SHA256,
                                                                         source_binding='5' * 16)[1])
        return document

    def test_law_off_on_both_sides_is_unchanged(self):
        contract, catalog = self.contract(None), _catalog(None)
        got = self.p.take_declaration({}, contract=contract, catalog=catalog)
        self.assertIs(got[0], contract); self.assertIs(got[1], catalog)
        self.assertEqual(self.p.catalog_law_declaration(catalog), (None, None))

    def test_law_archive_on_law_catalog_is_accepted(self):
        for law in (2, 3):
            contract, catalog = self.contract(law), _catalog(law)
            self.assertEqual(self.p.catalog_law_declaration(catalog),
                             flag.declaration(law, prior_sha256=K1_PRIOR_SHA256, source_binding='5' * 16))
            got = self.p.take_declaration(self.metadata(law), contract=contract, catalog=catalog)
            self.assertIs(got[0], contract); self.assertIs(got[1], catalog)

    def test_mismatches_refuse(self):
        cases = (('law 3 archive, law-off catalog', self.metadata(3), None),
                 ('law-off archive, law 3 catalog', {}, 3),
                 ('law 2 archive, law 3 catalog', self.metadata(2), 3),
                 ('wrong law hash', self.metadata(3, sha='f' * 64), 3),
                 ('version without hash', {'set_posterior_law': 3}, 3))
        for name, metadata, law in cases:
            with self.subTest(name), self.assertRaises(ValueError):
                self.p.take_declaration(metadata, contract=self.contract(law), catalog=_catalog(law))
        # A law hash bound to another source.
        with self.assertRaisesRegex(ValueError, 'declaration'):
            self.p.take_declaration(self.metadata(3), contract=self.contract(3), catalog=_catalog(3, source_hash='6' * 16))
        # The contract's version must be the catalog's.
        with self.assertRaisesRegex(ValueError, 'contract and catalog'):
            self.p.take_declaration(self.metadata(3), contract=self.contract(None), catalog=_catalog(3))

    def test_archive_law_reads_the_declared_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            for law in (None, 3):
                path = Path(tmp, f'{law}.npz')
                metadata = self.metadata(law)
                np.savez_compressed(path, metadata_json=np.frombuffer(json.dumps(metadata).encode(), np.uint8),
                                    weight=np.zeros(2, np.float32))
                self.assertEqual(self.p.archive_law(path), law)
            path = Path(tmp, 'bad.npz')
            np.savez_compressed(path, metadata_json=np.frombuffer(json.dumps({'set_posterior_law': 3}).encode(), np.uint8))
            with self.assertRaisesRegex(ValueError, 'sha256'):
                self.p.archive_law(path)


class _Fold:
    """The host fold stub: fixed law rows, recording each history it was asked for."""
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def state(self, lines):
        self.calls.append(tuple(lines))
        return self.payload


class LiveLawSeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        import test_set_posterior_law_b2 as law_fixture
        from gpu_engine import v5_live_protocol as p
        from pokezero import live_protocol_actor as live, v5_contract as contract
        law_fixture.LawB2.setUpClass()
        cls.jax, cls.j, cls.p, cls.live = jax, j, p, live
        cls.law = law_fixture.LawB2
        cls.fixture = cls.law.on
        # An undeclared contract is at the champion's revision (24c80eef needs its declaration), so the law catalog is
        # compiled again at that revision, as test_gpu_engine_v5_live_protocol does.
        from gpu_engine import v4_encoder
        cls.april = live.ActorContract.champion().showdown_revision
        cls.catalog = v4_encoder.compile_encoder(cls.law.base.source, cls.law.base.inputdex, cls.law.base.vocab,
            checkpoint_sha256='a' * 64, feature_masks=dict(cls.law.base.masks, set_posterior_law=3), simulator_revision=cls.april)
        adapter, _ = cls.law().adapter()
        cls.config = adapter.model_config
        masks = cls.law.base.masks
        cls.contract = live.ActorContract('a' * 64, live._vocab_sha(cls.catalog.vocabulary), cls.catalog.source.source_hash,
            contract._sha(cls.config.metadata()), tuple((k, masks[k]) for k in live.MASK_NAMES), cls.april,
            categorical_vocab_size=cls.catalog.vocabulary.size, set_posterior_law=3)

        def forward(params, inputs, config, **kwargs):
            count = inputs['history_mask'].shape[0]
            return p.model.Output(j.zeros((count, 9), j.float32), j.full(count, .2, j.float32), None, inputs['history_mask'][:, 0])
        prior = cls.law.prior
        cls.patches = [patch.object(p.model, 'forward', side_effect=forward),
                       patch('pokezero.set_posterior_tables.k1_prior', lambda *a, **k: prior),
                       patch('gpu_engine.device_set_posterior.bound_source', lambda *a, **k: None)]
        for item in cls.patches:
            item.start(); cls.addClassCleanup(item.stop)
        cls.addClassCleanup(cls._clear_logp)
        cls.metadata = {'weights_archive_sha256': 'b' * 64}
        flag.write_declaration(cls.metadata, *p.catalog_law_declaration(cls.catalog))
        with jax.default_matmul_precision('highest'):
            cls.factory = cls.make_factory(cls.metadata)

    @classmethod
    def _clear_logp(cls):
        from gpu_engine import set_posterior_features
        set_posterior_features._LAW_LOGP.clear()

    @classmethod
    def make_factory(cls, metadata, catalog=None, contract=None):
        with patch.object(cls.p.model, 'load', return_value=({}, cls.config, dict(metadata))):
            return cls.p.load_factory('/synthetic-only', catalog=catalog or cls.catalog, contract=contract or cls.contract,
                expected_archive_sha256='b' * 64, expected_checkpoint_sha256='a' * 64,
                expected_category_vocabulary_sha256=cls.config.category_vocabulary_sha256,
                expected_label_vocabulary_sha256=cls.config.label_vocabulary.sha256, enable_v5=True, deterministic=False)

    def feed(self, actor):
        lines = tuple(self.fixture.public.prefix) + ('|turn|1', '|request|' + json.dumps(self.fixture.request(0)))
        actor.accept_owner_stream(battle_id=actor.battle_id, owner=actor.owner, generation=actor.generation,
                                  prefix_sha256=actor.prefix_sha256, lines=lines)
        return lines

    def test_law_archive_needs_a_law_factory(self):
        from gpu_engine import v4_encoder
        plain = v4_encoder.compile_encoder(self.law.base.source, self.law.base.inputdex, self.law.base.vocab,
            checkpoint_sha256='a' * 64, feature_masks=dict(self.law.base.masks), simulator_revision=self.april)
        with self.jax.default_matmul_precision('highest'):
            with self.assertRaisesRegex(ValueError, 'declaration'):
                self.make_factory(self.metadata, catalog=plain, contract=replace(self.contract, set_posterior_law=None))
            with self.assertRaisesRegex(ValueError, 'declaration'):
                self.make_factory({'weights_archive_sha256': 'b' * 64})
        self.assertIsNotNone(self.factory.encoder.law_encode_step)

    def test_live_seam_carries_the_incremental_host_fold_law_inputs(self):
        from gpu_engine import set_posterior_features as F, v4_encoder as E, v5_observation as V5
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter
        folds = []

        def law_fold(adapter, owner_side, *, fresh=False):
            self.assertFalse(fresh)
            if owner_side not in adapter._law_folds:
                adapter._law_folds[owner_side] = _Fold(self.law.payload); folds.append(adapter._law_folds[owner_side])
            return adapter._law_folds[owner_side]
        # A constant clock: the first decision compiles the law encode, append and forward on CPU (the deadline test is
        # test_gpu_engine_v5_live_protocol's).
        with (self.jax.default_matmul_precision('highest'), patch.object(JaxRecordedAdapter, 'law_fold', law_fold),
              patch.object(self.p, 'time', SimpleNamespace(monotonic=lambda: 100.))):
            actor = self.factory.create_actor()
            actor.begin_game(battle_id='law', owner='p1', seed=42, stream_id=1)
            try:
                lines = self.feed(actor)
                snapshot = actor.snapshot_boundary()
                actor.decide(snapshot, rng=random.Random(3))
                backend = actor._backend
                self.assertEqual(backend._compiled_functions.calls, 1)
                self.assertEqual(len(folds), 1)
                history = folds[0].calls[-1]
                self.assertEqual(history[:-1], tuple(l for l in lines if not l.startswith('|request|')))
                self.assertTrue(history[-1].startswith('|request|'))
                inputs = backend.adapter.last_law_inputs
                _, state, encoded, appended, side = backend.last_capture
                expected = F.compile_law_inputs(self.law.payload, self.catalog, state, owner=0, law=3, prior=self.law.prior)
                for a, b in zip(expected, inputs):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                own = E.parse_own_requests(self.catalog, [self.fixture.request(0)], owner_sides=[0])
                direct = self.factory.encoder.law_encode_step(state, own, side, inputs)
                for a, b in zip(self.jax.tree.leaves(direct), self.jax.tree.leaves(encoded)):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                tail = V5.append_law_device(encoded, state, self.factory.adapter, observer_sides=side, law_inputs=inputs)
                self.assertTrue(bool(np.asarray(appended.admitted).all()))
                for name in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask'):
                    np.testing.assert_array_equal(np.asarray(getattr(tail, name)), np.asarray(getattr(appended, name)))
                    np.testing.assert_array_equal(np.asarray(backend.last_inputs[name])[:, 0], np.asarray(getattr(appended, name)))
                width = np.asarray(inputs.weights).shape[-1]
                np.testing.assert_array_equal(np.asarray(appended.numeric_features)[0, 23:, :width], np.asarray(inputs.weights)[0])
                # The serialised public observation (PublicPosterior law rows) round-trips the same tail.
                old, public = actor.decision_v5_observation(snapshot, frame=0)
                np.testing.assert_array_equal(np.asarray(public.numeric_features, np.float32),
                                              np.asarray(appended.numeric_features)[0])
            finally:
                actor.close_game()

    def test_recorded_adapter_on_the_compiled_seam_encodes_as_without_it(self):
        from pokezero.live_protocol_runtime import CompiledEncoderFunctions
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter

        def law_fold(adapter, owner_side, *, fresh=False):
            return _Fold(self.law.payload)
        out = []
        with self.jax.default_matmul_precision('highest'), patch.object(JaxRecordedAdapter, 'law_fold', law_fold):
            for functions in (None, CompiledEncoderFunctions(self.catalog)):
                adapter = JaxRecordedAdapter(self.catalog, owner_side=0, compiled_functions=functions)
                adapter.reset(stream_id=5, battle_id='seam')
                adapter.feed(tuple(self.fixture.public.prefix) + ('|turn|1',))
                out.append(adapter.encode(self.fixture.request(0), owner_side=0))
            self.assertIsNotNone(adapter.law_encode_step)
            self.assertIs(adapter.law_encode_step, functions.law_encode_step)
        for name in out[0]:
            np.testing.assert_array_equal(out[0][name], out[1][name])


if __name__ == '__main__':
    unittest.main()
