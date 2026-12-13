"""Matched-data control: recipe, content digests, pins, the single entrance and the incumbent loop (authored fixtures).

The entrance tests build a fit-capable calculator-off store with the dataset layer's own publisher
(``v5_reply_c_fixtures``); only the v4 re-encoding (``reconstruct``) and the incumbent extractor and
tables (``load_encoder``) are replaced by authored stand-ins, because they need real replays. The real
reconstruction is exercised by the cluster small-store run.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_engine import human_reply_train as hr
from gpu_engine import v5_reply_contract as contract
from gpu_engine import v5_reply_control as ctl
from gpu_engine import v5_reply_views as views

HAS_TORCH = importlib.util.find_spec('torch') is not None
REAL_LOAD_ENCODER = ctl.load_encoder          # the entrance tests stub it; the loader test uses the real one
V3_CONTROL_KEYS = {'schema', 'signature', 'registered', 'state_dict', 'generation_sha256', 'predictions_sha256', 'wrapper'}


class RecipeTest(unittest.TestCase):
    def test_registered_recipe_values(self):
        r = ctl.RECIPE
        self.assertEqual((r['seed'], r['epochs'], r['batch'], r['lr'], r['new_lr'], r['weight_decay'], r['clip']),
                         (0, 8, 512, 6e-5, 3e-4, 0.01, 1.0))
        self.assertEqual((r['warmup'], r['final_lr_fraction'], r['eval_every'], r['band_dropout']), (200, 0.1, 300, 0.15))
        self.assertEqual(ctl.check_recipe(dict(r)), dict(r))

    def test_the_recipe_cannot_be_mutated_through_an_alias(self):
        with self.assertRaises(TypeError):
            ctl.RECIPE['warmup'] = 10
        copy_ = ctl.registered_recipe(); copy_['warmup'] = 10
        self.assertEqual(ctl.RECIPE['warmup'], 200)
        self.assertEqual(ctl.registered_recipe()['warmup'], 200)
        with self.assertRaises(ctl.ControlError):
            ctl.check_recipe(copy_)

    def test_mutated_recipes_refuse(self):
        mutations = dict(wrong_schedule=dict(eval_every=500), v5_warmup=dict(warmup=0.05), float_warmup=dict(warmup=200.0),
                         seed_one=dict(seed=1), other_batch=dict(batch=256), trunk_lr=dict(lr=1e-4), no_floor=dict(final_lr_fraction=0.0),
                         history_on=dict(history=True))
        for name, change in mutations.items():
            with self.subTest(name), self.assertRaises(ctl.ControlError):
                ctl.check_recipe(dict(ctl.RECIPE, **change))
        with self.assertRaises(ctl.ControlError):
            ctl.check_recipe({k: v for k, v in ctl.RECIPE.items() if k != 'warmup'})
        with self.assertRaises(ctl.ControlError):
            ctl.check_recipe(dict(ctl.RECIPE, v5_warmup_fraction=0.05))

    def test_fixed_warmup_then_cosine_to_ten_percent(self):
        for total in (300, 31928, 100000):
            self.assertAlmostEqual(ctl.lr_factor(0, 200, total, .1), 1 / 200)
            self.assertAlmostEqual(ctl.lr_factor(199, 200, total, .1), 1.0)
            self.assertAlmostEqual(ctl.lr_factor(200, 200, total, .1), 1.0)
            self.assertAlmostEqual(ctl.lr_factor(total, 200, total, .1), 0.1)
        self.assertEqual(ctl.lr_factor(199, 200, 100000, .1), 1.0)       # the warm-up never scales with the run
        mid = 200 + (31928 - 200) // 2
        self.assertAlmostEqual(ctl.lr_factor(mid, 200, 31928, .1), .1 + .9 * .5 * (1 + math.cos(math.pi * (mid - 200) / (31928 - 200))))

    def test_schedule_counts(self):
        self.assertEqual(ctl.schedule(2042945, ctl.RECIPE), (3991, 31928, 8))   # the incumbent's own population
        self.assertEqual(ctl.schedule(1100, ctl.RECIPE), (3, 24, 8))
        self.assertEqual(ctl.schedule(1100, ctl.RECIPE, max_steps=4), (3, 4, 2))
        self.assertEqual(ctl.schedule(1100, ctl.RECIPE, batch=100), (11, 88, 8))
        with self.assertRaises(ctl.ControlError):
            ctl.schedule(1100, ctl.RECIPE, max_steps=25)

    def test_selection_is_strict_with_step_zero_eligible(self):
        best = dict(step=0, val_nll=1.0)
        self.assertFalse(ctl.improves(best, dict(val_nll=1.0)))
        self.assertTrue(ctl.improves(best, dict(val_nll=0.9)))


class TargetTest(unittest.TestCase):
    def legal(self, moves=True):
        m = np.zeros(9, bool); m[5] = True
        if moves:
            m[:2] = True
        return m

    def test_all_three_partial_classes_are_partial_targets(self):
        self.assertEqual(ctl.PARTIAL, tuple(views.PARTIAL_CENSORS))
        for censor in ctl.PARTIAL:
            self.assertEqual(ctl.target(censor, np.int64(-1), self.legal(), False), (-1, True))

    def test_refusals(self):
        with self.assertRaises(ctl.ControlError):
            ctl.target('executed_move_substituted', np.int64(-1), self.legal(), True)
        with self.assertRaises(ctl.ControlError):
            ctl.target('cant', np.int64(-1), self.legal(moves=False), False)
        with self.assertRaises(ctl.ControlError):
            ctl.target('label_undecodable', np.int64(-1), self.legal(), False)
        with self.assertRaises(ctl.ControlError):
            ctl.target('none', np.int64(3), self.legal(), False)
        self.assertEqual(ctl.target('none', np.int64(5), self.legal(), False), (5, False))

    def test_a_missing_partial_class_is_refused(self):
        with mock.patch.object(views, 'PARTIAL_CENSORS', ('cant', 'fainted_before_acting')):
            with self.assertRaises(ctl.ControlError):
                ctl.reconstruct(None, None, dict(index=0), [])

    def test_real_reconstruct_refuses_a_foreign_or_duplicate_row(self):
        legal = np.zeros(9, bool); legal[0] = True
        item = dict(imputation=np.int64(0), decision=np.int64(1), seat=np.int64(0), replay=np.int64(11), censor=np.int64(0),
                    label=np.int64(0), forced=np.bool_(False), obs=dict(legal_action_mask=legal))
        with self.assertRaises(ctl.ControlError):
            ctl.reconstruct(None, None, dict(index=12), [item])
        with self.assertRaises(ctl.ControlError):
            ctl.reconstruct(None, None, dict(index=11), [item, dict(item)])


def v4_row(seed, legal, label, censor, *, seat, decision, replay, turn, kind, rating):
    """One authored v4-shaped corrected row (stands in for ``reconstruct``)."""
    rng = np.random.default_rng(seed)
    cat = rng.integers(1, 40, (23, 41)).astype(np.int32); cat[17:22, hr.SLOT_ID_COL] = np.arange(30, 35)
    partial = views.CENSORS[int(censor)] in ctl.PARTIAL
    return dict(categorical_ids=cat, numeric_features=rng.random((23, 132)).astype(np.float32),
                token_type_ids=(np.arange(23) % 16).astype(np.int16), attention_mask=np.ones(23, bool), legal=np.asarray(legal, bool),
                label=-1 if partial else int(label), partial=partial, censor=int(censor), replay=int(replay), seat=int(seat),
                turn=int(turn), kind=int(kind), imputation=0, decision=int(decision), rating=float(rating))


def control_block(n_train=40, n_val=10, seed=3):
    """Authored corrected rows as preallocated columns in canonical order, every class present."""
    rng = np.random.default_rng(seed); rows = []
    codes = [views.CENSORS.index(c) for c in ('none',) + ctl.PARTIAL]
    for i in range(n_train + n_val):
        legal = rng.random(9) < .6; legal[0] = True
        censor = codes[i % 4] if i % 5 == 0 else codes[0]
        label = int(rng.choice(np.flatnonzero(legal)))
        rows.append(v4_row(seed * 1000 + i, legal, label, censor, seat=i % 2, decision=i, replay=7, turn=i, kind=0,
                           rating=1000 + i % 700))
    arrays = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
    arrays['row_id'] = np.stack([np.frombuffer(contract.row_id('human:g', i % 2, i, 0), np.uint8) for i in range(len(rows))])
    assert arrays['row_id'].shape[1] == 32
    arrays['game'] = np.zeros(len(rows), np.int64); arrays['role'] = (np.arange(len(rows)) >= n_train).astype(np.int64)
    return arrays


class FinalizeTest(unittest.TestCase):
    def test_finalization_is_the_incumbent_recipe_on_the_whole_block(self):
        raw = control_block()
        arrays = ctl.finalize(copy.deepcopy(raw))
        ref = copy.deepcopy(raw); ref['numeric_features'] = ref['numeric_features'].astype(np.float32)
        ref['label'] = ref['label'].astype(np.int64)
        hr.redact_own_credit(ref['numeric_features']); perm = hr.shuffle_bench(ref, 0)
        for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal', 'label'):
            self.assertTrue(np.array_equal(arrays[k], ref[k]), k)
        self.assertTrue(np.array_equal(arrays['bench_perm'], perm))
        self.assertTrue(np.array_equal(arrays['band'], hr.band_of(ref['rating'])))
        census = ctl.census_of(arrays)
        self.assertEqual((census['train']['rows'], census['validation']['rows']), (40, 10))
        self.assertTrue(all(v > 0 for v in census['train']['partial'].values()))

    def test_out_of_order_roles_refuse(self):
        raw = control_block(5, 5); raw['role'] = raw['role'][::-1].copy()
        with self.assertRaises(ctl.ControlError):
            ctl.finalize(raw)

    def test_a_substituted_row_without_its_partial_flag_refuses(self):
        raw = control_block(20, 5)
        i = int(np.flatnonzero(raw['censor'] == views.CENSORS.index('executed_move_substituted'))[0])
        raw['partial'][i] = False
        with self.assertRaises(ctl.ControlError):
            ctl.finalize(raw)

    def test_no_full_label_validation_row_refuses(self):
        raw = control_block(20, 5); val = raw['role'] == 1
        raw['censor'][val] = views.CENSORS.index('cant'); raw['label'][val] = -1; raw['partial'][val] = True
        raw['legal'][val, 0] = True
        with self.assertRaises(ctl.ControlError):
            ctl.finalize(raw)


class ContentDigestTest(unittest.TestCase):
    def setUp(self):
        self.arrays = ctl.finalize(control_block())

    def test_every_fitting_field_byte_changes_the_digest(self):
        base = ctl.content_sha256(self.arrays)
        for name, _ in ctl.CONTENT_FIELDS:
            other = dict(self.arrays); other[name] = other[name].copy(); flat = other[name].reshape(-1)
            flat[3] = (not flat[3]) if other[name].dtype == bool else flat[3] + 1
            with self.subTest(name):
                self.assertNotEqual(ctl.content_sha256(other), base)

    def test_dtype_and_shape_are_bound(self):
        other = dict(self.arrays); other['label'] = other['label'].astype(np.int32)
        with self.assertRaises(ctl.ControlError):
            ctl.content_sha256(other)
        other = dict(self.arrays); other['token_type_ids'] = other['token_type_ids'][:, :22]
        self.assertNotEqual(ctl.content_sha256(other), ctl.content_sha256(self.arrays))

    def test_row_identities_are_exactly_32_bytes(self):
        self.assertEqual(self.arrays['row_id'].shape[1], 32)
        self.assertEqual(len(contract.row_id('human:g', 0, 0, 0)), 32)
        for bad in (self.arrays['row_id'][:, :16], self.arrays['row_id'].view(np.int8), self.arrays['row_id'].reshape(-1),
                    np.concatenate([self.arrays['row_id'], self.arrays['row_id'][:, :1]], 1)):
            other = dict(self.arrays, row_id=np.ascontiguousarray(bad))
            with self.subTest(shape=bad.shape, dtype=str(bad.dtype)):
                with self.assertRaisesRegex(ctl.ControlError, '32 bytes'):
                    ctl.content_sha256(other)
                with self.assertRaisesRegex(ctl.ControlError, '32 bytes'):
                    ctl.rows_sha256(other['row_id'], self.arrays['role'])

    def test_fields_must_share_rows_and_declared_widths(self):
        for name, value in (('label', self.arrays['label'][:-1]), ('legal', self.arrays['legal'][:, :8]),
                            ('bench_perm', self.arrays['bench_perm'][:, :4])):
            with self.subTest(name), self.assertRaisesRegex(ctl.ControlError, 'shape'):
                ctl.content_sha256(dict(self.arrays, **{name: np.ascontiguousarray(value)}))
        with self.assertRaises(ctl.ControlError):
            ctl.rows_sha256(self.arrays['row_id'], self.arrays['role'][:-1])

    def test_the_validation_digest_is_the_validation_rows_alone(self):
        val = self.arrays['role'] == 1
        subset = {k: v[val] for k, v in self.arrays.items()}
        self.assertEqual(ctl.validation_sha256(self.arrays), ctl.content_sha256(subset))
        other = dict(self.arrays); other['numeric_features'] = other['numeric_features'].copy()
        other['numeric_features'][0] += 1               # a training row
        self.assertEqual(ctl.validation_sha256(other), ctl.validation_sha256(self.arrays))
        self.assertNotEqual(ctl.content_sha256(other), ctl.content_sha256(self.arrays))

    def test_documented_definition(self):
        h = hashlib.sha256(ctl.CONTENT_SCHEMA.encode())
        for name, dtype in ctl.CONTENT_FIELDS:
            value = np.ascontiguousarray(self.arrays[name])
            header = json.dumps(dict(dtype=dtype, name=name, shape=list(value.shape)), sort_keys=True, separators=(',', ':')).encode()
            for part in (header, value.tobytes()):
                h.update(len(part).to_bytes(8, 'little')); h.update(part)
        self.assertEqual(h.hexdigest(), ctl.content_sha256(self.arrays))


# ---- the entrance ---------------------------------------------------------------------------------------------------------------

def control_store(directory, games):
    """A fit-capable calculator-off store whose human games declare JSON source bytes (the control re-reads them)."""
    import v5_reply_c_fixtures as fx
    from gpu_engine import v5_reply_data as data, v5_reply_prepare as prep, v5_reply_store as store
    directory = Path(directory)
    view = fx.binding('a' * 64)
    doc = fx.declaration(view, games).read(); sources = {}
    for game in doc['games']:
        if game['origin'] == 'human':
            raw = contract.canonical(dict(id=game['native_id'], index=game['source_index'], log='', vintage='outside', rating=None))
            game['input_sha256'] = hashlib.sha256(raw).hexdigest(); sources[game['ordinal']] = raw
    raw = contract.canonical(doc)
    dataset = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), view)
    build = directory/'build'
    for ordinal, (_, role, n, rating) in enumerate(games):
        values = fx.rows(dataset, ordinal, n, rating, seed=ordinal)
        execution = dict(schema='pokezero.reply.prepared-source.v1', source_archive_sha256=view['source_archive_sha256'],
                         resources_sha256=contract.sha(view['resources']), target=None,
                         inputs_sha256=data.array_digest(values), outputs_sha256=data.array_digest(values))
        token = None
        if data.fp_annotated(dataset._declared, dataset._declared['games'][ordinal]):
            # the shared fixture's test-only stand-in for prepare_archive_batch's verified child result and annotation
            columns = prep.annotation_columns(['ow00000' if label >= 4 else 'om00000' for label in values['label']])
            execution['annotations'] = prep._annotation(columns, values)
            token = object(); prep._VERIFIED_RESULTS[token] = {
                ordinal: prep.result_digest(ordinal, dataset._declared['games'][ordinal]['game_id'], values, columns)}
        try:
            prepared = prep._seal(values, dataset=dataset, ordinal=ordinal, census=fx.census(values),
                                  status='excluded' if role in fx.NON_FIT_EXCLUDED else 'accepted', execution=execution,
                                  verified=token)
        finally:
            prep._VERIFIED_RESULTS.pop(token, None)
        data.save_prepared(build, prepared, dataset=dataset)
    manifest_sha256 = data.publish_manifest(build, dataset=dataset)
    store_sha256 = store.materialize(build/'manifest.json', directory/'store', dataset=dataset, manifest_sha256=manifest_sha256)
    return dict(store=directory/'store', pins=dict(store_sha256=store_sha256, dataset_sha256=dataset.sha256,
                manifest_sha256=manifest_sha256, binding=view), sources=sources, games=doc['games'])


def fake_reconstruct(tables, model, row, admitted):
    return [v4_row(int(a['decision']) * 7 + int(a['replay']), a['obs']['legal_action_mask'], a['label'], a['censor'],
                   seat=a['seat'], decision=a['decision'], replay=a['replay'], turn=a['turn'], kind=a['kind'], rating=a['rating'])
            for a in admitted]


@unittest.skipUnless(HAS_TORCH, 'torch')
class EntranceTest(unittest.TestCase):
    """The single entrance on an authored store: pins, roster, pre-snapshot hold-out refusal, binding, resume."""

    def setUp(self):
        import v5_reply_c_fixtures as fx
        import torch
        from pokezero import neural_policy as neural
        self.torch = torch; self.fx = fx
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); root = Path(self.tmp.name)
        self.env = control_store(root/'s', fx.DEFAULT_GAMES)
        config = neural.TransformerPolicyConfig(policy_id='unit', window_size=1, categorical_vocab_size=40, token_type_vocab_size=16,
            categorical_feature_count=41, numeric_feature_count=132, token_count=23, embedding_dim=16, transformer_layers=1,
            attention_heads=4, feedforward_dim=32, dropout=0., observation_schema_version='pokezero.observation.v4',
            value_activation='tanh', transition_token_budget=0, category_vocab=tuple('unit%04d' % i for i in range(23)),
            category_oov_buckets=16)
        torch.manual_seed(0)
        self.base = root/'base.pt'
        neural.save_transformer_checkpoint(self.base, neural.EntityTokenTransformerPolicy(config), result=neural.TransformerTrainingResult(
            model_config=config, training_config=neural.TransformerTrainingConfig(), epochs=()))
        self.extractor = root/'extractor.pt'; self.extractor.write_bytes(b'extractor')
        validation = [g['game_id'] for g in self.env['games'] if g['role'] == 'validation' and g['origin'] == 'human']
        self.roster_ids = sorted(validation + ['human:not-in-store'])
        self.assertTrue(all(g.startswith(ctl.ROSTER_PREFIX) for g in self.roster_ids))
        self.roster = root/'roster.json'; self.roster.write_bytes(contract.canonical(self.roster_ids))
        archive, archive_sha256 = fx.source_archive()
        self.archive = archive
        self.roster_pin, pin_sha = self.pin_document(self.roster_ids)
        self.pins_doc = dict(schema=ctl.PINS_SCHEMA, store=self.env['pins'],
                             roster=dict(file_sha256=hashlib.sha256(self.roster.read_bytes()).hexdigest(),
                                         membership_sha256=ctl.roster_sha256(self.roster_ids), games=len(self.roster_ids),
                                         pin_document_sha256=pin_sha),
                             extractor_sha256=hashlib.sha256(b'extractor').hexdigest(),
                             base_checkpoint_sha256=hashlib.sha256(self.base.read_bytes()).hexdigest(),
                             source_archive_sha256=archive_sha256, build_pin_sha256=None)
        def load_encoder(extractor, pins, **kw):            # the real extractor pin check; no real tables or model
            ctl.need(ctl._file_sha256(extractor) == pins['extractor_sha256'], 'extractor differs from its pin')
            return None, None
        patches = [mock.patch.object(ctl, 'reconstruct', fake_reconstruct), mock.patch.object(ctl, 'load_encoder', load_encoder)]
        for p in patches:
            p.start(); self.addCleanup(p.stop)

    def pin_document(self, ids, **extra):
        """An authored roster pin document naming ``ids``' membership digest and size."""
        path = Path(self.tmp.name)/('roster-pin-%d.json' % len(list(Path(self.tmp.name).glob('roster-pin-*.json'))))
        path.write_bytes(contract.canonical(dict(schema='pokezero.reply.matched-control.roster-pin.v1', games=len(ids),
                                                 roster_sha256=ctl.roster_sha256(ids), **extra)))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def pins(self, doc=None):
        path = Path(self.tmp.name)/('pins-%d.json' % len(list(Path(self.tmp.name).glob('pins-*.json'))))
        path.write_bytes(contract.canonical(doc or self.pins_doc))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def kwargs(self, out, **overrides):
        pins, sha = self.pins()
        kw = dict(pins=pins, pins_sha256=sha, store=self.env['store'], roster=self.roster, roster_pin=self.roster_pin,
                  extractor=self.extractor,
                  base_checkpoint=self.base, source_archive=self.archive, showdown_root='unused', node='unused',
                  sources=self.env['sources'].get, mode='diagnostic', out=out, resume=False, device='cpu', threads=1,
                  stop_after=None, diagnostic_overrides=dict(max_steps=4, batch=4, ckpt_every=2), log=lambda *_: None)
        kw.update(overrides)
        return kw

    def out(self, name='run'):
        return Path(self.tmp.name)/name

    def build_pin(self, **change):
        """(path, digest) of an authored build-head pin naming the store binding's source archive."""
        from gpu_engine import v5_reply_train as fit
        doc = dict(schema=fit.BUILD_PIN_SCHEMA, purpose='diagnostic', build_commit='a' * 40,
                   build_source_archive_sha256=self.env['pins']['binding']['source_archive_sha256'], closure_table_sha256='c' * 64)
        doc.update(change)
        path = Path(self.tmp.name)/('build-pin-%d.json' % len(list(Path(self.tmp.name).glob('build-pin-*.json'))))
        path.write_bytes(contract.canonical(doc))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def with_build(self, digest):
        return self.pins(dict(self.pins_doc, build_pin_sha256=digest))

    def registered_pins(self, digest):
        """(path, digest) of an authored Captain's registered pins file naming ``digest``."""
        from gpu_engine import v5_reply_train as fit
        path = Path(self.tmp.name)/('registered-pins-%d.json' % len(list(Path(self.tmp.name).glob('registered-pins-*.json'))))
        path.write_bytes(contract.canonical(dict(schema=fit.REGISTERED_PINS_SCHEMA, registered_build_pin_sha256=digest)))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def registered(self, purpose='registered', named=None, **kw):
        """Registered-request keyword arguments with a build pin of ``purpose`` and a pins file naming ``named``."""
        path, digest = self.build_pin(purpose=purpose); pins, sha = self.with_build(digest)
        file, file_sha = self.registered_pins(digest if named is None else named)
        return self.kwargs(self.out('r'), mode='registered', device='cuda:0', diagnostic_overrides=None, pins=pins, pins_sha256=sha,
                           build_pin=path, registered_pins=file, registered_pins_sha256=file_sha, **kw)

    def refused_before_configuration(self, kwargs, message):
        from gpu_engine import v5_reply_worker as worker
        with mock.patch.object(worker, 'configure', side_effect=AssertionError('configured')):
            with self.assertRaisesRegex(ValueError, message):
                ctl.train_control(**kwargs)
        self.assertFalse(self.out('r').exists())

    def test_a_registered_fit_refuses_a_diagnostic_purpose_pin(self):
        self.refused_before_configuration(self.registered(purpose='diagnostic'), 'diagnostic-purpose build pin')

    def test_a_registered_fit_takes_its_build_pin_digest_from_the_captains_pins_file(self):
        self.refused_before_configuration(self.registered(named='9' * 64), "not the Captain's registered build pin")
        kw = self.registered(); kw.update(registered_pins=None, registered_pins_sha256=None)
        self.refused_before_configuration(kw, "Captain's registered pins file")
        kw = self.registered(); kw.update(registered_pins_sha256='0' * 64)
        self.refused_before_configuration(kw, 'digest differs')
        path, digest = self.build_pin(); file, file_sha = self.registered_pins(digest)
        self.refused_before_configuration(self.kwargs(self.out('r'), registered_pins=file, registered_pins_sha256=file_sha),
                                          'registered fits only')

    def test_a_correct_build_pin_passes_and_is_bound(self):
        path, digest = self.build_pin()
        pins, sha = self.with_build(digest)
        report = ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha, build_pin=path))
        self.assertEqual(report['signature']['build'], dict(build_pin_sha256=digest, purpose='diagnostic', build_commit='a' * 40,
            build_source_archive_sha256=self.env['pins']['binding']['source_archive_sha256'], closure_table_sha256='c' * 64))
        control = self.torch.load(self.out()/'control.pt', map_location='cpu', weights_only=False)
        self.assertEqual(control['signature']['build'], report['signature']['build'])

    def test_a_diagnostic_fit_without_a_build_pin_records_it_absent(self):
        report = ctl.train_control(**self.kwargs(self.out()))
        self.assertIsNone(report['signature']['build'])
        path, _ = self.build_pin()
        with self.assertRaisesRegex(ctl.ControlError, 'requires its digest in the pinned record'):
            ctl.train_control(**self.kwargs(self.out('x'), build_pin=path))
        _, digest = self.build_pin(); pins, sha = self.with_build(digest)
        with self.assertRaisesRegex(ctl.ControlError, 'its pin is required'):
            ctl.train_control(**self.kwargs(self.out('y'), pins=pins, pins_sha256=sha))

    def test_a_wrong_build_archive_refuses(self):
        path, digest = self.build_pin(build_source_archive_sha256='0' * 64)
        pins, sha = self.with_build(digest)
        with self.assertRaisesRegex(ValueError, 'different build source archive'):
            ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha, build_pin=path))
        self.assertFalse(self.out().exists())

    def test_build_pin_bytes_that_do_not_match_the_digest_refuse(self):
        _, digest = self.build_pin()
        other, _ = self.build_pin(closure_table_sha256='d' * 64)
        pins, sha = self.with_build(digest)
        with self.assertRaisesRegex(ValueError, 'build-head pin differs from its digest'):
            ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha, build_pin=other))
        self.assertFalse(self.out().exists())

    def test_a_registered_fit_without_a_build_pin_refuses(self):
        from gpu_engine import v5_reply_worker as worker
        with mock.patch.object(worker, 'configure', side_effect=AssertionError('configured')):
            with self.assertRaisesRegex(ctl.ControlError, 'requires the pinned build head'):
                ctl.train_control(**self.kwargs(self.out(), mode='registered', device='cuda:0', diagnostic_overrides=None))
        self.assertFalse(self.out().exists())

    def test_resume_under_a_different_build_pin_refuses(self):
        path, digest = self.build_pin(); pins, sha = self.with_build(digest)
        ctl.train_control(**self.kwargs(self.out('b'), pins=pins, pins_sha256=sha, build_pin=path, stop_after=2))
        other, other_digest = self.build_pin(closure_table_sha256='e' * 64); pins, sha = self.with_build(other_digest)
        with self.assertRaisesRegex(ctl.ControlError, 'signature'):
            ctl.train_control(**self.kwargs(self.out('b'), pins=pins, pins_sha256=sha, build_pin=other, resume=True))

    def test_no_array_route_and_one_entrance(self):
        self.assertNotIn('arrays', inspect.signature(ctl.train_control).parameters)
        self.assertFalse(hasattr(ctl, 'train'))
        self.assertFalse(hasattr(ctl, 'population'))

    def test_a_diagnostic_fit_binds_its_population_and_numerics_before_the_first_update(self):
        from gpu_engine import v5_reply_train as fit
        out = self.out(); published = []
        original = fit.publish_generation

        def spy(directory, document, files):
            published.append(dict(copy.deepcopy(document), files=sorted(files))); return original(directory, document, files)
        with mock.patch.object(fit, 'publish_generation', spy):
            report = ctl.train_control(**self.kwargs(out))
        self.assertFalse(report['registered'])
        first = published[0]
        self.assertEqual(first['step'], 0)                             # before any update
        signature = first['signature']
        self.assertEqual(signature, report['signature'])
        self.assertTrue(all(d['signature'] == signature for d in published))
        self.assertTrue(published[-1]['complete'])
        self.assertEqual(signature['roles']['train']['rows'], 22); self.assertEqual(signature['roles']['validation']['rows'], 8)
        self.assertEqual(signature['archive_rows_not_consumed'], 16)
        self.assertEqual(signature['fitting_receipt']['dataset_sha256'], self.env['pins']['dataset_sha256'])
        # exactly one numerics record, the effective one: the fast path is off during the fit
        self.assertEqual([k for k in signature if 'numeric' in k or k == 'incumbent_exact'], [])
        numerics = signature['worker']['numerics']
        self.assertIs(numerics['blas']['mha_fastpath'], False)              # track 1's own read-back, fast path expected off
        self.assertTrue(numerics['deterministic_algorithms'])
        self.assertIn('cublaslt_workspace_bytes', numerics['blas'])
        self.assertIn('source_archive_sha256', signature['worker'])
        document, files, digest = fit.read_generation(out)
        self.assertEqual(document['signature'], signature); self.assertEqual(digest, report['generation_sha256'])
        self.assertEqual(hashlib.sha256(files['predictions.npy']).hexdigest(), report['predictions_sha256'])
        # served-mode (band 0) predictions: only in the complete generation, bound there and in control.pt v4
        # track 1's file inventory stays exact; the complete generation alone binds them (selected.pt bytes, document digest)
        self.assertTrue(all(d['files'] == sorted(fit.STATE_FILES) for d in published))
        self.assertTrue(all('served_predictions_sha256' not in d for d in published[:-1]))
        self.assertEqual(document['served_predictions_sha256'], report['served_predictions_sha256'])
        raw = bytes(fit._load_torch(files['selected.pt'])['served_predictions'].numpy().tobytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), report['served_predictions_sha256'])
        control = self.torch.load(out/'control.pt', map_location='cpu', weights_only=False)
        self.assertEqual(control['schema'], 'pokezero.reply.matched-control.v4')
        self.assertEqual(set(control), V3_CONTROL_KEYS | {'served_predictions_sha256'})
        self.assertEqual(control['served_predictions_sha256'], report['served_predictions_sha256'])
        served = np.load(io.BytesIO(raw), allow_pickle=False)
        self.assertEqual((served.dtype, served.shape), (np.dtype(np.float32), (8, 9)))
        self.assertTrue(np.allclose(served.sum(1), 1, atol=1e-5))
        # The bound digest is the finalized population's: rebuild it through the same snapshot independently.
        from gpu_engine import v5_reply_store as store
        p = self.env['pins']
        with store.load_store(self.env['store'], store_sha256=p['store_sha256'], dataset_sha256=p['dataset_sha256'],
                              expected_binding=p['binding'], purpose='fit', expected_target=None, qualification=None) as snap:
            arrays, census = ctl.materialize(snap, self.env['sources'].get, tables=None, model=None, roster=frozenset(self.roster_ids))
        self.assertEqual(signature['population_sha256'], ctl.content_sha256(arrays))
        self.assertEqual(signature['validation_sha256'], ctl.validation_sha256(arrays))
        self.assertEqual(report['history'][0]['step'], 0)
        self.assertEqual(report['total_steps'], 4)
        control = self.torch.load(out/'control.pt', map_location='cpu', weights_only=False)
        self.assertEqual(control['signature']['validation_sha256'], signature['validation_sha256'])
        self.assertEqual(control['generation_sha256'], digest)

    def test_the_control_readback_requires_the_fast_path_off(self):
        from gpu_engine import v5_reply_worker as worker
        torch = self.torch
        worker.configure('cpu', 1, 0)
        with self.assertRaisesRegex(ctl.ControlError, 'fast path must be off'):     # the process runs it on
            ctl.control_numerics('cpu', 1)
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            record = ctl.control_numerics('cpu', 1)
            self.assertIs(record['blas']['mha_fastpath'], False)
            self.assertEqual(record, worker.effective_numerics('cpu', 1, mha_fastpath=False))   # one read-back implementation
            with self.assertRaisesRegex(ctl.ControlError, 'thread'):
                ctl.control_numerics('cpu', 2)
        finally:
            torch.backends.mha.set_fastpath_enabled(True)

    def test_the_accelerator_lt_workspace_is_read_and_asserted_with_the_fast_path_expected_off(self):
        import os
        from gpu_engine import v5_reply_worker as worker
        cuda_api = self.torch.backends.cuda
        self.torch.backends.mha.set_fastpath_enabled(False)
        try:
            with mock.patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}), \
                    mock.patch.object(cuda_api, 'cublas_workspace_size', return_value=4096 * 1024 * 8):
                states = []
                for size in (1 << 20, 1 << 22):                                   # two distinct valid Lt sizes
                    with mock.patch.object(cuda_api, 'cublaslt_workspace_size', return_value=size):
                        states.append(worker.blas_state(True, mha_fastpath=False))
                self.assertEqual([x['cublaslt_workspace_bytes'] for x in states], [1 << 20, 1 << 22])
                self.assertNotEqual(states[0], states[1])
                for bad in (None, 0):                                                # unreadable, or not positive
                    patch = mock.patch.object(cuda_api, 'cublaslt_workspace_size', None) if bad is None else \
                        mock.patch.object(cuda_api, 'cublaslt_workspace_size', return_value=bad)
                    with self.subTest(bad=bad), patch, self.assertRaisesRegex(ValueError, 'cublaslt|cuBLASLt'):
                        worker.blas_state(True, mha_fastpath=False)
                with mock.patch.object(cuda_api, 'cublaslt_workspace_size', return_value=1 << 20), \
                        self.assertRaisesRegex(ValueError, 'default attention fast path is required'):
                    worker.blas_state(True)                                          # the v5 trainer's expectation
        finally:
            self.torch.backends.mha.set_fastpath_enabled(True)

    def lt(self, value):
        """The control path's read-back with an effective cuBLASLt size injected (a CPU worker reads none)."""
        from gpu_engine import v5_reply_worker as worker
        real = worker.blas_state
        holder = dict(value=value)

        def blas_state(cuda, *, mha_fastpath=True):
            state = real(cuda, mha_fastpath=mha_fastpath)
            return dict(state, cublaslt_workspace_bytes=holder['value'])
        return holder, mock.patch.object(worker, 'blas_state', blas_state)

    def test_two_distinct_lt_workspaces_give_different_signatures_and_never_resume_across(self):
        _, patch = self.lt(1 << 20)
        with patch:
            a = ctl.train_control(**self.kwargs(self.out('a')))
            ctl.train_control(**self.kwargs(self.out('b'), stop_after=2))
        _, patch = self.lt(1 << 22)
        with patch:
            c = ctl.train_control(**self.kwargs(self.out('c')))
            with self.assertRaisesRegex(ctl.ControlError, 'worker context: .*cublaslt_workspace_bytes'):
                ctl.train_control(**self.kwargs(self.out('b'), resume=True))
        self.assertEqual((a['signature']['worker']['numerics']['blas']['cublaslt_workspace_bytes'],
                          c['signature']['worker']['numerics']['blas']['cublaslt_workspace_bytes']), (1 << 20, 1 << 22))
        self.assertNotEqual(a['signature'], c['signature'])

    def test_an_lt_workspace_drift_refuses_at_publication(self):
        holder, patch = self.lt(1 << 20)
        original = ctl.hr.predict; calls = [0]

        def predict(*a, **k):
            calls[0] += 1
            if calls[0] == 4:                     # the step-0 validation, after the record was read, before the first publication
                holder['value'] = 1 << 22
            return original(*a, **k)
        with patch, mock.patch.object(ctl.hr, 'predict', predict), \
                self.assertRaisesRegex(ctl.ControlError, 'changed during the fit: .*blas'):
            ctl.train_control(**self.kwargs(self.out()))

    def test_the_fast_path_left_on_refuses_at_entry(self):
        with mock.patch.object(ctl.hr, 'set_exact', lambda torch: None), \
                self.assertRaisesRegex(ctl.ControlError, 'fast path must be off'):
            ctl.train_control(**self.kwargs(self.out()))
        self.assertFalse(self.out().exists())

    def test_numerics_changed_during_the_fit_refuse_at_the_next_publication(self):
        original = ctl.hr.predict

        def predict(*a, **k):
            self.torch.backends.mha.set_fastpath_enabled(True)        # the loop now runs with the fast path on
            return original(*a, **k)
        with mock.patch.object(ctl.hr, 'predict', predict), self.assertRaisesRegex(ctl.ControlError, 'fast path must be off'):
            ctl.train_control(**self.kwargs(self.out()))
        self.assertTrue(self.torch.backends.mha.get_fastpath_enabled())

    def test_the_real_encoder_loader_reads_the_pinned_bytes_once_and_checks_the_tables(self):
        from gpu_engine import g3rb_views as old
        seen = []
        identity = dict(source_sha256='a' * 64, dex_sha256='b' * 64, reconstruction_sha256='c' * 64)
        pins = dict(self.pins_doc, store=dict(self.env['pins'], binding=dict(self.env['pins']['binding'], resources=dict(
            self.env['pins']['binding']['resources'], **identity))))

        def load_model(path, root):
            seen.append(Path(path)); return dict(bytes=Path(path).read_bytes())
        with mock.patch.object(old, 'Tables', lambda root, node: 'tables'), mock.patch.object(old, 'load_model', load_model), \
                mock.patch.object(ctl, 'tables_identity', lambda tables: dict(identity)):
            tables, model = REAL_LOAD_ENCODER(self.extractor, pins, showdown_root='r', node='n')
            self.assertEqual(model['bytes'], b'extractor')
            self.assertNotEqual(seen[0], self.extractor)                   # a private copy of the pinned bytes
            self.assertFalse(seen[0].exists())
        with mock.patch.object(old, 'Tables', lambda root, node: 'tables'), \
                mock.patch.object(ctl, 'tables_identity', lambda tables: dict(identity, dex_sha256='d' * 64)):
            with self.assertRaisesRegex(ctl.ControlError, 'reconstruction tables differ'):
                REAL_LOAD_ENCODER(self.extractor, pins, showdown_root='r', node='n')

    def test_registered_mode_requires_an_accelerator_and_no_overrides(self):
        cases = ((dict(mode='registered'), 'exact recipe'), (dict(mode='registered', diagnostic_overrides=None), 'accelerator'),
                 (dict(mode='registered', device='cuda:0'), 'exact recipe'),
                 (dict(mode='diagnostic', diagnostic_overrides=None), 'diagnostic overrides'),
                 (dict(mode='diagnostic', diagnostic_overrides=dict(warmup=10)), 'diagnostic overrides'), (dict(mode='other'), 'mode'))
        for kw, message in cases:
            with self.subTest(kw), self.assertRaisesRegex(ctl.ControlError, message):
                ctl.train_control(**self.kwargs(self.out('r'), **kw))
            self.assertFalse(self.out('r').exists())

    def test_a_registered_fit_requires_the_pinned_registered_roster(self):
        self.assertEqual(dict(ctl.REGISTERED_ROSTER), dict(membership_sha256='5c667db16ab5ff96a04667af8fe8fd094c844569775f9d119f061b4c35636b66',
                         games=872, pin_document_sha256='e5c925e20e82a46dea2183d547d80c5b6146070c0003d8357bc3174cb7bc5999'))
        from gpu_engine import v5_reply_worker as worker
        with mock.patch.object(worker, 'configure', side_effect=AssertionError('configured')):   # past the build-head requirement
            with self.assertRaisesRegex(ctl.ControlError, 'registered roster'):
                ctl.train_control(**self.registered())
        self.assertFalse(self.out('r').exists())

    def test_a_declared_holdout_game_refuses_before_any_snapshot(self):
        env = control_store(Path(self.tmp.name)/'h', self.fx.DEFAULT_GAMES + (self.fx.HOLDOUT_GAME,))
        doc = dict(self.pins_doc, store=env['pins']); pins, sha = self.pins(doc)
        from gpu_engine import v5_reply_store as store
        with mock.patch.object(store, 'load_store', side_effect=AssertionError('snapshot acquired')) as load:
            with self.assertRaisesRegex(ValueError, 'prohibited'):
                ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha, store=env['store'], sources=env['sources'].get))
            load.assert_not_called()

    def test_the_entrance_restores_the_attention_fast_path(self):
        self.assertTrue(self.torch.backends.mha.get_fastpath_enabled())
        ctl.train_control(**self.kwargs(self.out()))
        self.assertTrue(self.torch.backends.mha.get_fastpath_enabled())
        with self.assertRaisesRegex(ctl.ControlError, 'explicit resume'):
            ctl.train_control(**self.kwargs(self.out()))                       # refused: existing output
        self.assertTrue(self.torch.backends.mha.get_fastpath_enabled())

    def test_a_smaller_genuine_store_refuses_against_the_pins(self):
        env = control_store(Path(self.tmp.name)/'small', self.fx.DEFAULT_GAMES[:1] + self.fx.DEFAULT_GAMES[3:])
        with self.assertRaisesRegex(ValueError, 'snapshot digest differs'):
            ctl.train_control(**self.kwargs(self.out(), store=env['store'], sources=env['sources'].get))
        self.assertFalse(self.out().exists())

    def test_a_modified_store_record_refuses(self):
        record = sorted((self.env['store']).rglob('rows.npz'))[0]
        raw = bytearray(record.read_bytes()); raw[len(raw) // 2] ^= 1; record.write_bytes(bytes(raw))
        with self.assertRaisesRegex(ValueError, 'differ'):
            ctl.train_control(**self.kwargs(self.out()))

    def test_pin_record_and_identity_refusals(self):
        _, sha = self.pins()
        with self.assertRaisesRegex(ValueError, 'snapshot digest differs'):
            ctl.train_control(**self.kwargs(self.out(), pins_sha256='0' * 64))                     # record digest
        cases = dict(roster_file=(dict(roster=dict(self.pins_doc['roster'], file_sha256='1' * 64)), 'snapshot digest differs'),
                     roster_membership=(dict(roster=dict(self.pins_doc['roster'], membership_sha256='2' * 64)), 'pinned registered roster'),
                     roster_size=(dict(roster=dict(self.pins_doc['roster'], games=1)), 'pinned registered roster'),
                     roster_unbound=(dict(roster={k: v for k, v in self.pins_doc['roster'].items() if k != 'pin_document_sha256'}),
                                     'roster pins required'),
                     extractor=(dict(extractor_sha256='3' * 64), 'extractor differs'),
                     base=(dict(base_checkpoint_sha256='4' * 64), 'base trunk differs'),
                     archive=(dict(source_archive_sha256='5' * 64), 'snapshot digest differs'),
                     calculator=(dict(store=dict(self.env['pins'], binding=dict(self.env['pins']['binding'], calculator={'x': 1}))),
                                 'calculator-off'),
                     store=(dict(store=dict(self.env['pins'], store_sha256='6' * 64)), 'snapshot digest differs'),
                     extra=(dict(extra='x'), 'pin record required'))
        for name, (change, message) in cases.items():
            pins, sha = self.pins(dict(self.pins_doc, **change))
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha))
            self.assertFalse(self.out().exists())

    def test_an_unprefixed_roster_refuses(self):
        ids = sorted(g.split(':', 1)[1] for g in self.roster_ids); self.roster.write_bytes(contract.canonical(ids))
        doc = dict(self.pins_doc, roster=dict(self.pins_doc['roster'], file_sha256=hashlib.sha256(self.roster.read_bytes()).hexdigest(),
                                               membership_sha256=ctl.roster_sha256(ids)))
        pins, sha = self.pins(doc)
        with self.assertRaisesRegex(ctl.ControlError, 'human:'):
            ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha))

    def test_wrong_source_bytes_refuse(self):
        sources = dict(self.env['sources']); first = min(sources); sources[first] = sources[first] + b' '
        with self.assertRaisesRegex(ctl.ControlError, 'source bytes'):
            ctl.train_control(**self.kwargs(self.out(), sources=sources.get))

    def test_a_roster_game_in_training_refuses(self):
        train = next(g['game_id'] for g in self.env['games'] if g['role'] == 'train' and g['origin'] == 'human')
        ids = sorted(self.roster_ids + [train]); self.roster.write_bytes(contract.canonical(ids))
        pin, pin_sha = self.pin_document(ids)
        doc = dict(self.pins_doc, roster=dict(file_sha256=hashlib.sha256(self.roster.read_bytes()).hexdigest(),
                                               membership_sha256=ctl.roster_sha256(ids), games=len(ids), pin_document_sha256=pin_sha))
        pins, sha = self.pins(doc)
        with self.assertRaisesRegex(ctl.ControlError, 'training game'):
            ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha, roster_pin=pin))

    def test_the_roster_pin_document_is_rehashed_and_must_name_the_roster(self):
        with self.assertRaisesRegex(ValueError, 'snapshot digest differs'):        # other bytes than the pinned digest
            other, _ = self.pin_document(self.roster_ids, note='x')
            ctl.train_control(**self.kwargs(self.out(), roster_pin=other))
        wrong, wrong_sha = self.pin_document(self.roster_ids[:1])                 # a genuine document of another roster
        pins, sha = self.pins(dict(self.pins_doc, roster=dict(self.pins_doc['roster'], pin_document_sha256=wrong_sha)))
        with self.assertRaisesRegex(ctl.ControlError, 'roster pin document differs'):
            ctl.train_control(**self.kwargs(self.out(), pins=pins, pins_sha256=sha, roster_pin=wrong))
        self.assertFalse(self.out().exists())

    def substituted(self, mutate):
        """materialize() returns the genuine census with arrays changed after their digests were taken."""
        original = ctl.materialize

        def wrapped(*a, **k):
            arrays, census = original(*a, **k)
            mutate(arrays)
            return arrays, census
        return mock.patch.object(ctl, 'materialize', wrapped)

    def test_first_fit_substitutions_refuse_before_any_update(self):
        def stale_legal(a):
            i = int(np.flatnonzero(a['role'] == 0)[0]); j = int(np.flatnonzero(~a['legal'][i])[0]); a['legal'][i, j] = True

        def wrong_features(a):
            a['numeric_features'][0, 3, 5] += 1

        def wrong_labels(a):
            i = int(np.flatnonzero((a['role'] == 0) & ~a['partial'])[0])
            a['label'][i] = int(np.flatnonzero(a['legal'][i] & (np.arange(9) != a['label'][i]))[0])

        def validation_in_training_positions(a):        # contents copied, identities and roles unchanged
            t = np.flatnonzero(a['role'] == 0)[:3]; v = np.flatnonzero(a['role'] == 1)[:3]
            for name, _ in ctl.CONTENT_FIELDS:
                if name not in ('row_id', 'role'):
                    a[name][t] = a[name][v]
        for name, mutate in dict(stale_legal=stale_legal, wrong_features=wrong_features, wrong_labels=wrong_labels,
                                 validation_in_training_positions=validation_in_training_positions).items():
            out = self.out(name)
            with self.subTest(name), self.substituted(mutate), self.assertRaisesRegex(ctl.ControlError, 'bound content digest'):
                ctl.train_control(**self.kwargs(out))
            self.assertFalse(out.exists())
            self.assertTrue(self.torch.backends.mha.get_fastpath_enabled())   # restored after a refusal past set_exact

    def test_resume_equals_a_straight_run_and_refuses_a_changed_context_or_signature(self):
        straight = ctl.train_control(**self.kwargs(self.out('a')))
        stopped = ctl.train_control(**self.kwargs(self.out('b'), stop_after=2))
        self.assertEqual(stopped['stopped_at'], 2)
        with self.assertRaisesRegex(ctl.ControlError, 'explicit resume'):     # an existing run requires an explicit resume
            ctl.train_control(**self.kwargs(self.out('b')))
        with self.assertRaisesRegex(ctl.ControlError, 'worker context'):
            ctl.train_control(**self.kwargs(self.out('b'), resume=True, threads=2))
        with self.assertRaisesRegex(ctl.ControlError, 'signature'):
            ctl.train_control(**self.kwargs(self.out('b'), resume=True, diagnostic_overrides=dict(max_steps=4, batch=4, ckpt_every=1)))
        resumed = ctl.train_control(**self.kwargs(self.out('b'), resume=True))
        self.assertEqual(resumed['resumed_from_step'], 2)
        for key in ('final_train_state_sha256', 'best_state_sha256', 'history', 'applied_lr', 'signature', 'predictions_sha256',
                    'served_predictions_sha256', 'best'):
            self.assertEqual(resumed[key], straight[key], key)

    def test_served_predictions_are_the_selected_models_when_the_best_generation_is_not_the_last(self):
        """Selection keeps step 0; the served-mode forward runs on that selected state, not the final one."""
        from gpu_engine import v5_reply_train as fit
        seen = []
        real = ctl.served_predictions
        def spy(model, store, rows, torch, embed_tokens):
            seen.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            return real(model, store, rows, torch, embed_tokens)
        with mock.patch.object(ctl, 'improves', return_value=False), mock.patch.object(ctl, 'served_predictions', side_effect=spy):
            report = ctl.train_control(**self.kwargs(self.out('a')))
        self.assertEqual(report['best']['step'], 0); self.assertEqual(report['total_steps'], 4)
        self.assertNotEqual(report['best_state_sha256'], report['final_train_state_sha256'])
        self.assertEqual(len(seen), 1)
        control = self.torch.load(self.out('a')/'control.pt', map_location='cpu', weights_only=False)
        document, files, _ = fit.read_generation(self.out('a'))
        final = fit._load_torch(files['state.pt'])['model']; selected = fit._load_torch(files['selected.pt'])
        self.assertEqual(selected['step'], 0); self.assertEqual(document['step'], 4)
        same = lambda a, b: set(a) == set(b) and all(self.torch.equal(a[k], b[k]) for k in a)
        self.assertTrue(same(seen[0], control['state_dict'])); self.assertTrue(same(seen[0], selected['model']))
        self.assertFalse(same(seen[0], final))                        # not the final training state
        raw = bytes(selected['served_predictions'].numpy().tobytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), control['served_predictions_sha256'])
        self.assertEqual(document['served_predictions_sha256'], control['served_predictions_sha256'])

    def test_served_predictions_over_more_than_one_batch_keep_block_order(self):
        """A validation set over 2,048 rows: two batches of the scoring routine, in block order, one row per input row."""
        from pokezero.neural_policy import load_transformer_checkpoint
        torch = self.torch
        base, _ = load_transformer_checkpoint(self.base, map_location='cpu')
        HumanReply, embed_tokens = hr.build(torch)
        r = dict(ctl.RECIPE)
        model = HumanReply(base.eval(), bands=r['bands'], history=r['history'], events=r['events'], ignore_gender=r['ignore_gender'])
        torch.manual_seed(1)
        with torch.no_grad():                                          # nonzero band embeddings: band 0 must matter
            model.band.normal_(0, 0.5) if model.band is not None else None
        rng = np.random.default_rng(0); n, n_train = 2300, 200
        legal = rng.random((n, 9)) < 0.6; legal[np.arange(n), rng.integers(0, 9, n)] = True
        arrays = dict(categorical_ids=rng.integers(0, 40, (n, 23, 41)).astype(np.int32),
                      numeric_features=rng.normal(size=(n, 23, 132)).astype(np.float32),
                      token_type_ids=rng.integers(0, 16, (n, 23)).astype(np.int64), attention_mask=np.ones((n, 23), bool),
                      legal=legal, label=np.zeros(n, np.int64), partial=np.zeros(n, bool), band=rng.integers(1, 5, n).astype(np.int64))
        role = np.r_[np.zeros(n_train, np.int8), np.ones(n - n_train, np.int8)]
        store = hr.Store(arrays, torch, 'cpu'); val = np.flatnonzero(role == 1)
        self.assertGreater(len(val), 2048)
        sizes = []; real_inputs = store.inputs
        def counted(idx, *a, **k):
            sizes.append((int(idx[0]), len(idx), k.get('band_override'))); return real_inputs(idx, *a, **k)
        with mock.patch.object(store, 'inputs', side_effect=counted):
            served = ctl.served_predictions(model, store, val, torch, embed_tokens)
        self.assertEqual(sizes, [(n_train, 2048, 0), (n_train + 2048, len(val) - 2048, 0)])    # two batches, block order, band 0
        self.assertEqual((served.dtype, served.shape), (np.dtype(np.float32), (len(val), 9)))
        self.assertTrue(np.all(served[~legal[val]] == 0)); self.assertTrue(np.allclose(served.sum(1), 1, atol=1e-5))
        # the scoring producer's inline forward over the same batches gives the same bytes
        parts = []
        with torch.no_grad():
            for lo in range(0, len(val), 2048):
                idx = torch.as_tensor(val[lo:lo + 2048])
                logits = model(**store.inputs(idx, embed_tokens, model, band_override=0))
                parts.append(torch.softmax(hr.masked_logits(logits, store.legal[idx]), -1).cpu().numpy())
        self.assertTrue(np.array_equal(served, np.concatenate(parts)))
        # row order: a reversed row list gives the reversed predictions (each row's output is its own)
        back = ctl.served_predictions(model, store, val[::-1].copy(), torch, embed_tokens)
        self.assertTrue(np.allclose(back[::-1], served, atol=1e-5))
        # band 0 is not the rows' own band
        own = hr.predict(model, store, val, torch, embed_tokens)
        self.assertFalse(np.allclose(own, served))

    def test_tampered_served_predictions_or_their_digest_never_recover(self):
        """The complete generation's served bytes and digest are checked against each other before any export."""
        from gpu_engine import v5_reply_train as fit
        with mock.patch.object(ctl, '_export_files', side_effect=RuntimeError('interrupted')), self.assertRaises(RuntimeError):
            ctl.train_control(**self.kwargs(self.out('a')))
        document, files, _ = fit.read_generation(self.out('a'))
        self.assertTrue(document['complete'])
        selected = fit._load_torch(files['selected.pt'])
        def republish(doc, selected_value):
            doc = {k: v for k, v in doc.items() if k != 'files'}
            fit.publish_generation(self.out('a'), doc, dict(files, **{'selected.pt': fit._torch_bytes(selected_value)}))
        # (1) one served byte changed, document digest unchanged
        bad = dict(selected); tensor = selected['served_predictions'].clone(); tensor[-1] ^= 1; bad['served_predictions'] = tensor
        republish(dict(document, previous=document['previous']), bad)
        with self.assertRaisesRegex(ctl.ControlError, 'served-mode predictions differ from the generation record'):
            ctl.train_control(**self.kwargs(self.out('a'), resume=True))
        # (2) the document digest changed, bytes unchanged
        republish(dict(document, served_predictions_sha256='0' * 64), selected)
        with self.assertRaisesRegex(ctl.ControlError, 'served-mode predictions differ from the generation record'):
            ctl.train_control(**self.kwargs(self.out('a'), resume=True))
        # (3) served bytes missing from the complete generation
        missing = {k: v for k, v in selected.items() if k != 'served_predictions'}
        republish(document, missing)
        with self.assertRaisesRegex(ctl.ControlError, 'complete generation only'):
            ctl.train_control(**self.kwargs(self.out('a'), resume=True))
        # (4) a byte of selected.pt changed on disk: the generation's own file digest refuses
        republish(document, selected)
        current, _, _ = fit.read_generation(self.out('a'))
        pointer = json.loads((self.out('a')/fit.POINTER).read_bytes())
        path = self.out('a')/fit.GENERATIONS/pointer['generation']/'selected.pt'
        raw = bytearray(path.read_bytes()); raw[-20] ^= 1; path.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            ctl.train_control(**self.kwargs(self.out('a'), resume=True))
        self.assertFalse((self.out('a')/'control.pt').exists())

    def test_served_mode_predictions_change_no_selection_or_existing_digest(self):
        """With the band-0 forward replaced by a constant (no forward at all), selection and every existing output are identical."""
        from gpu_engine import v5_reply_train as fit
        calls = []
        real = ctl.served_predictions
        def spy(model, store, rows, torch, embed_tokens):
            calls.append(len(rows)); return real(model, store, rows, torch, embed_tokens)
        with mock.patch.object(ctl, 'served_predictions', side_effect=spy):
            with_served = ctl.train_control(**self.kwargs(self.out('a')))
        self.assertEqual(calls, [8])                                   # once, for the selected model, over validation
        with mock.patch.object(ctl, 'served_predictions', side_effect=lambda m, s, rows, *a: np.zeros((len(rows), 9), np.float32)):
            without = ctl.train_control(**self.kwargs(self.out('b')))
        for key in ('final_train_state_sha256', 'best_state_sha256', 'history', 'applied_lr', 'signature', 'predictions_sha256',
                    'best', 'total_steps', 'identity'):
            self.assertEqual(with_served[key], without[key], key)
        self.assertNotEqual(with_served['served_predictions_sha256'], without['served_predictions_sha256'])
        (_, a, _), (_, b, _) = fit.read_generation(self.out('a')), fit.read_generation(self.out('b'))
        for name in ('state.pt', 'predictions.npy'):
            self.assertEqual(a[name], b[name], name)
        sa, sb = fit._load_torch(a['selected.pt']), fit._load_torch(b['selected.pt'])
        self.assertEqual(sa['step'], sb['step'])
        self.assertTrue(all(self.torch.equal(sa['model'][k], sb['model'][k]) for k in sa['model']))
        # the routine is the scoring producer's: human_reply_train.predict with band 0 and batch 2048
        with mock.patch.object(ctl.hr, 'predict', return_value='p') as predict:
            self.assertEqual(real('m', 's', 'r', 't', 'e'), 'p')
        predict.assert_called_once_with('m', 's', 'r', 't', 'e', band=0, size=2048)
        self.assertEqual(ctl.hr.BANDS[ctl.SERVED_BAND], 'unknown')

    def test_a_tampered_generation_never_resumes(self):
        ctl.train_control(**self.kwargs(self.out('b'), stop_after=2))
        documents = list((self.out('b')/'generations').glob('g*/generation.json'))
        self.assertEqual(len(documents), 1)
        doc = json.loads(documents[0].read_bytes()); doc['signature']['validation_sha256'] = '0' * 64
        documents[0].write_bytes(contract.canonical(doc))
        with self.assertRaisesRegex(ValueError, 'digest differs'):
            ctl.train_control(**self.kwargs(self.out('b'), resume=True))

    def test_resume_under_a_changed_pin_record_refuses(self):
        ctl.train_control(**self.kwargs(self.out('b'), stop_after=2))
        pin, pin_sha = self.pin_document(self.roster_ids, note='another valid pin document')
        other = dict(self.pins_doc, roster=dict(self.pins_doc['roster'], pin_document_sha256=pin_sha))   # valid, different record
        pins, sha = self.pins(other)
        with self.assertRaisesRegex(ctl.ControlError, 'signature'):
            ctl.train_control(**self.kwargs(self.out('b'), resume=True, pins=pins, pins_sha256=sha, roster_pin=pin))

    def test_export_recovery_after_an_interruption(self):
        straight = ctl.train_control(**self.kwargs(self.out('a')))
        keys = ('final_train_state_sha256', 'best_state_sha256', 'history', 'applied_lr', 'signature', 'predictions_sha256',
                'served_predictions_sha256', 'generation_sha256', 'best', 'total_steps')
        # interrupted before control.pt (after the complete generation), and between control.pt and the report
        for name, target in (('b', '_export_files'), ('c', '_write')):
            with self.subTest(name):
                with mock.patch.object(ctl, target, side_effect=RuntimeError('interrupted')), self.assertRaises(RuntimeError):
                    ctl.train_control(**self.kwargs(self.out(name)))
                self.assertFalse((self.out(name)/'report.json').exists())
                with self.assertRaisesRegex(ctl.ControlError, 'explicit resume'):
                    ctl.train_control(**self.kwargs(self.out(name)))
                recovered = ctl.train_control(**self.kwargs(self.out(name), resume=True))
                self.assertTrue(recovered['export_recovered']); self.assertFalse(straight['export_recovered'])
                for key in keys:
                    self.assertEqual(recovered[key], straight[key], key)
                ref = self.torch.load(self.out('a')/'control.pt', map_location='cpu', weights_only=False)
                got = self.torch.load(self.out(name)/'control.pt', map_location='cpu', weights_only=False)
                self.assertEqual(ref['generation_sha256'], got['generation_sha256'])
                self.assertEqual(ref['served_predictions_sha256'], got['served_predictions_sha256'])
                self.assertEqual(set(ref), set(got))
                self.assertTrue(all(self.torch.equal(ref['state_dict'][k], got['state_dict'][k]) for k in ref['state_dict']))
                with self.assertRaisesRegex(ctl.ControlError, 'already complete and exported'):
                    ctl.train_control(**self.kwargs(self.out(name), resume=True))

    def test_the_loop_applies_the_registered_optimizer_and_schedule(self):
        from gpu_engine import v5_reply_train as fit
        ctl.train_control(**self.kwargs(self.out('b'), stop_after=2))
        document, files, _ = fit.read_generation(self.out('b'))
        self.assertEqual(document['step'], 2)
        state = fit._load_torch(files['state.pt'])
        groups = state['optimizer']['param_groups']
        self.assertEqual(len(groups), 2)
        for group, base_lr in zip(groups, (6e-5, 3e-4)):
            self.assertAlmostEqual(group['lr'], base_lr * ctl.lr_factor(2, 200, 4, .1), places=15)
            self.assertEqual(group['weight_decay'], 0.01)
            self.assertEqual(group['initial_lr'], base_lr)
        self.assertEqual(document['signature']['recipe'], dict(ctl.RECIPE))
        self.assertTrue(document['signature']['worker']['numerics']['deterministic_algorithms'])

    def test_step_zero_wins_a_tie(self):
        constant = lambda model, store, rows, *a, **k: np.full((len(rows), 9), 1 / 9, np.float32)
        with mock.patch.object(ctl.hr, 'predict', constant):
            report = ctl.train_control(**self.kwargs(self.out()))
        self.assertEqual(report['history'][0]['val_nll'], report['history'][-1]['val_nll'])
        self.assertEqual(report['best']['step'], 0)

    def test_a_nonfinite_validation_score_refuses_selection(self):
        nan = lambda probs, labels, partial=None: np.full(len(labels), np.nan)     # the selection score only
        with mock.patch.object(ctl.hr, 'label_nll', nan), self.assertRaisesRegex(ctl.ControlError, 'finite'):
            ctl.train_control(**self.kwargs(self.out()))

    def test_loss_counts_each_partial_class_as_some_legal_move(self):
        torch = self.torch
        legal = torch.tensor([[True, True, False, False, False, True, False, False, False]] * 3)
        logits = torch.randn(3, 9)
        terms = hr.loss_terms(torch, logits, legal, torch.tensor([-1, -1, -1]), torch.tensor([True, True, True]))
        logp = torch.log_softmax(logits.masked_fill(~legal, -1e9), -1)
        self.assertTrue(torch.allclose(terms, -torch.logsumexp(logp[:, :2], -1)))


if __name__ == '__main__':
    unittest.main()
