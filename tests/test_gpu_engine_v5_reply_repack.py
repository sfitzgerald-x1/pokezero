"""Feature repack: the only calculator-on publisher. The loaded executable is mocked here.

A real executable needs the qualified accelerator; these tests replace only the
loaded program object and exercise every repack, publication, verification and
fit-loading boundary with real bytes.
"""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_reply_calculator as calc, v5_reply_contract as c, v5_reply_data as data
from gpu_engine import v5_reply_prepare as prep, v5_reply_repack as repack, v5_reply_store as store
from gpu_engine import v5_reply_views as views
from test_gpu_engine_v5_reply_contract import arrays, fixture, qualification


def calculator_off(root, *, checkpoint='4'*64):
    """A committed calculator-off store through the real preparation publisher (views mocked)."""
    base = fixture(purpose='prepared'); doc = base.read(); logs = {}
    doc['binding']['checkpoint_sha256'] = checkpoint
    for game in doc['games']:
        log = '|turn|%d' % (game['ordinal']+1)
        raw = c.canonical(dict(id=game['native_id'], index=game['source_index'], log=log, rating=None, vintage='relaxed'))
        logs[game['ordinal']] = raw
        game.update(source_sha256=hashlib.sha256(log.encode()).hexdigest(), canonical_sha256=c.human_content(log),
                    input_sha256=hashlib.sha256(raw).hexdigest())
    raw = c.canonical(doc); ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
    for ordinal, source in logs.items():
        values = arrays(ds, ordinal, n=4+ordinal)
        values['numeric_features'][:, :, :8] = np.arange(8, dtype=np.float32) * (ordinal+1)
        values['numeric_features'][:, :23, 34:36] = 0
        values['categorical_ids'][:, :, 0] = np.arange(len(values['label']))[:, None] % 7
        rows = views.AdmissionRows(dict(decision_attempted=len(values['label']), decision_encoded=len(values['label']),
            decision_discarded=0, decision_count_known=True))
        for i in range(len(values['label'])):
            row = {k: values[k][i].item() for k in c.SCALARS if k not in ('game', 'opponent_type')}
            row['obs'] = {k: values[k][i] for k in c.OBSERVATIONS}
            rows.append(row)
        if ordinal == 2:  # one counted refusal: a committed record with zero rows
            error = views.ViewError('unsupported source'); ledger = dict(rows.admission)
            views.reject_game(error, ledger, attempted=3, count_known=True)
            effect = dict(side_effect=error)
        else:
            effect = dict(return_value=rows)
        with patch.object(prep, 'view_binding', return_value=ds.expected_binding), \
                patch.object(views, 'human_rows', **effect):
            prep.prepare_source(root/'build', dataset=ds, ordinal=ordinal, source_raw=source,
                                factory=object(), session=object())
    manifest_sha = data.publish_manifest(root/'build', dataset=ds)
    return ds, manifest_sha


def production_target():
    import jax
    import jaxlib
    on = fixture(calculator=True).expected_binding
    target = dict(on['preparation'], mode='production', platform='cuda', device_class='test-accelerator',
                  jax=jax.__version__, jaxlib=jaxlib.__version__, kernel_sha256=calc.kernel_identity())
    return on['calculator'], target


IDENTITY = dict(schema=3, source='0'*40, program='prepared', target_sha256='1'*64,
    runtime=dict(python='cpython-313', jax=None, jaxlib=None, plugins=[None, None, None, None]),
    signature=[['builtins', 'tuple', None, [None, None]],
               [[[64, 29, 41], 'int32', False, None], [[64, 29, 132], 'float32', False, None]]],
    config=['cpython-313'])


def qualified(target, *, executable=b'executable bytes', identity=None, **changes):
    import jax
    import jaxlib
    identity = dict(identity or IDENTITY, runtime=dict(IDENTITY['runtime'], jax=jax.__version__, jaxlib=jaxlib.__version__))
    proof = dict(qualification(target), executable_sha256=hashlib.sha256(executable).hexdigest(),
                 executable_identity_sha256=hashlib.sha256(c.canonical(identity)).hexdigest(), **changes)
    raw = c.canonical(proof)
    return dict(target, qualification_sha256=hashlib.sha256(raw).hexdigest()), raw, identity


def fake_program(candidates):
    """Stands in for the loaded executable: deterministic, row-local, with signed zeros."""
    layout = c.calculator_layout(candidates)
    def run(cats, nums):
        cats = np.asarray(cats); nums = np.asarray(nums); b = len(cats); out = {'index': {}}
        seed = nums[:, 0, :8].sum(-1) + cats[:, 0, 0]
        for key, (shape, dtype) in layout.items():
            name = key[len('v5_calc.'):]
            if dtype.kind == 'f':
                value = np.broadcast_to((seed % 5).reshape((b,)+(1,)*len(shape)), (b,)+shape).astype(np.float32)
                value = np.where(value == 0, np.float32(-0.0), value)
            elif dtype.kind == 'b':
                value = np.ones((b,)+shape, bool)
            else:
                value = np.zeros((b,)+shape, np.int32)
            if name.startswith('index.'): out['index'][name[6:]] = value
            else: out[name] = value
        return out
    return run


def loaded(target, raw, *, program=None):
    """The loaded-calculator object with only its executable replaced (no accelerator here)."""
    import jax
    result = object.__new__(repack.LoadedCalculator)
    object.__setattr__(result, '_target_raw', c.canonical(target))
    object.__setattr__(result, '_proof_raw', c.canonical(c.document(raw)))
    object.__setattr__(result, '_device', jax.devices('cpu')[0])
    object.__setattr__(result, '_executable', program or fake_program(target_candidates(target)))
    object.__setattr__(result, '_manifest_state', 'compiled_unqualified')
    return result


def target_candidates(target):
    from pokezero import v5_calc_model
    return v5_calc_model.RUNG_DEFAULT['M']


def calculator_off_mixed(root):
    """A committed calculator-off store mixing human records (real preparation publisher, views mocked) and Foul Play
    records of a replay-bound inventory: train and validation rows, a zero-row refusal and an exclusion, each with its
    request annotation (its result digest registered as prepare_archive_batch registers its verified child results:
    test-only)."""
    from test_gpu_engine_v5_reply_prepare import FAKE_REPLAY_ID
    roles = ('train', 'validation', 'holdout', 'train', 'validation', 'validation', 'excluded')
    base = fixture(purpose='prepared', roles=roles); doc = base.read(); logs = {}; clusters = []
    doc['binding']['resources']['replay_environment'] = FAKE_REPLAY_ID
    for game in doc['games']:
        i = game['ordinal']
        if i < 3:
            log = '|turn|%d' % (i+1)
            raw = c.canonical(dict(id=game['native_id'], index=game['source_index'], log=log, rating=None, vintage='relaxed'))
            logs[i] = raw
            game.update(source_sha256=hashlib.sha256(log.encode()).hexdigest(), canonical_sha256=c.human_content(log),
                        input_sha256=hashlib.sha256(raw).hexdigest())
        else:
            seed = [11 + i, 12 + i]; group = 'seed:' + c.sha([seed])
            journal, trajectory = (hashlib.sha256(f'{k}-{i}'.encode()).hexdigest() for k in ('journal', 'trajectory'))
            raw = c.canonical(dict(game_id=f'archive:{i}', cluster_index=i, split=game['role'], battle_seed=seed[0],
                                   fp_seed=seed[1], journal_file_sha256=journal, trajectory_sha256=trajectory, decision_count=9))
            clusters.append(dict(id=group, seeds=[seed], members=[f'fp:archive:{i}']))
            game.update(origin='fp', native_id=f'archive:{i}', game_id=f'fp:archive:{i}', seed=seed, split_group=group,
                        input_sha256=hashlib.sha256(raw).hexdigest(), source_sha256=journal, trajectory_sha256=trajectory,
                        canonical_sha256=None)
    doc['clusters'] = sorted(clusters, key=lambda x: x['id'])
    raw = c.canonical(doc); ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
    for ordinal, source in logs.items():
        values = arrays(ds, ordinal, n=4+ordinal)
        values['numeric_features'][:, :23, 34:36] = 0
        rows = views.AdmissionRows(dict(decision_attempted=len(values['label']), decision_encoded=len(values['label']),
            decision_discarded=0, decision_count_known=True))
        for i in range(len(values['label'])):
            row = {k: values[k][i].item() for k in c.SCALARS if k not in ('game', 'opponent_type')}
            row['obs'] = {k: values[k][i] for k in c.OBSERVATIONS}
            rows.append(row)
        with patch.object(prep, 'view_binding', return_value=ds.expected_binding), \
                patch.object(views, 'human_rows', return_value=rows):
            prep.prepare_source(root/'build', dataset=ds, ordinal=ordinal, source_raw=source, factory=object(), session=object())
    for ordinal, n, status in ((3, 9, 'accepted'), (4, 7, 'accepted'), (5, 0, 'refused'), (6, 0, 'excluded')):
        values = arrays(ds, ordinal, n=n); values['opponent_type'][:] = 5
        values['numeric_features'][:, :23, 34:36] = 0
        ledger = dict(decision_attempted=n, decision_encoded=n, decision_discarded=0, decision_count_known=True)
        if status == 'refused': ledger = dict(decision_attempted=3, decision_encoded=0, decision_discarded=3,
                                              decision_count_known=True, **{'censor:game_refused:replay': 3})
        if status == 'excluded': ledger = dict(decision_attempted=0, decision_encoded=0, decision_discarded=0,
                                               decision_count_known=False, **{'censor:role_not_materialized': 0})
        codes = (['om00000', 'im0a110', 'im2a001'] * 3)[:n]   # move labels: chosen_kind m, any availability but Struggle-only
        columns = prep.annotation_columns(codes)
        token = object(); prep._VERIFIED_RESULTS[token] = {ordinal: prep.result_digest(ordinal, ds.read()['games'][ordinal]['game_id'],
                                                                                       values, columns)}
        try:
            prep._commit(root/'build', dataset=ds, ordinal=ordinal, arrays=values, keep=np.ones(n, bool), ledger=ledger,
                         status=status, encoded=n, inputs_sha256=data.array_digest(values), verified=token,
                         annotation=prep._annotation(columns, values))
        finally:
            prep._VERIFIED_RESULTS.pop(token, None)
    return ds, data.publish_manifest(root/'build', dataset=ds)


class RepackTests(unittest.TestCase):
    def setUp(self):
        import jax
        jax.config.update('jax_enable_x64', False); jax.config.update('jax_default_matmul_precision', 'highest')
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.off, self.manifest_sha = calculator_off(self.root)
        self.calculator, base = production_target()
        self.target, self.qualification, self.identity = qualified(base)
        raw, self.binding = repack.declaration(self.off, self.root/'build/manifest.json', manifest_sha256=self.manifest_sha,
            calculator=self.calculator, preparation=self.target)
        self.on = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), self.binding)

    def begin(self, **changes):
        options = dict(source_dataset=self.off, manifest_sha256=self.manifest_sha, dataset=self.on,
                       qualification=self.qualification)
        options.update(changes)
        return repack.begin(self.root/'build/manifest.json', **options)

    def test_calculator_off_declarations_are_unchanged_and_calculator_on_requires_the_repack(self):
        doc = self.off.read(); self.assertNotIn('repack', doc)
        raw = c.canonical(doc)
        self.assertEqual(c.declaration(raw, expected_sha256=hashlib.sha256(raw).hexdigest(),
                                       expected_binding=doc['binding']), doc)
        for name, value in (('calculator-off with a repack binding', dict(doc, repack=self.on.read()['repack'])),
                            ('calculator-on without a repack binding', {k: v for k, v in self.on.read().items() if k != 'repack'}),
                            ('authored calculator-on', dict(self.on.read(), purpose='authored')),
                            ('short record list', dict(self.on.read(), repack=dict(self.on.read()['repack'],
                                source_content_sha256=self.on.read()['repack']['source_content_sha256'][:-1])))):
            raw = c.canonical(value)
            with self.subTest(name), self.assertRaises(c.DatasetError):
                c.declaration(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_binding=value['binding'])

    def test_end_to_end_repack_reads_back_through_fit_loader(self):
        with self.begin() as session:
            manifest_sha = repack.repack_store(self.root/'on', repack=session, calculator=loaded(self.target, self.qualification))
        store_sha = store.materialize(self.root/'on/manifest.json', self.root/'store', dataset=self.on, manifest_sha256=manifest_sha)
        def fit(**changes):
            options = dict(store_sha256=store_sha, dataset_sha256=self.on.sha256, expected_binding=self.binding,
                           purpose='fit', expected_target=self.target, qualification=self.qualification)
            options.update(changes)
            return store.load_store(self.root/'store', **options)
        program = fake_program(target_candidates(self.target))
        with fit() as consumed:
            for role in ('train', 'validation'):
                got = consumed.batch(role, np.arange(consumed.count(role)))
                ordinal = {'train': 0, 'validation': 1}[role]
                source = data.read_arrays((self.root/'build'/f'{ordinal:08d}.bundle'/'rows.npz').read_bytes())
                expected = program(source['categorical_ids'], source['numeric_features'])
                for key, value in source.items(): self.assertTrue(np.array_equal(got[key], value), key)
                flat = {k: v for k, v in expected.items() if k != 'index'}
                flat.update({'index.'+k: v for k, v in expected['index'].items()})
                for key, value in flat.items():
                    value = np.where(value == 0, np.float32(0), value) if value.dtype.kind == 'f' else value
                    self.assertTrue(np.array_equal(got['v5_calc.'+key], value), key)
                    if value.dtype.kind == 'f': self.assertFalse(np.signbit(got['v5_calc.'+key][got['v5_calc.'+key] == 0]).any())
        # the zero-row refused record carries empty calculator columns, not invented features
        record = c.document((self.root/'on/00000002.bundle/record.json').read_bytes())
        self.assertEqual((record['rows'], record['status']), (0, 'refused'))
        for changed in (None, self.qualification + b' ', c.canonical(dict(c.document(self.qualification), passed=False))):
            with self.subTest(qualification=changed), self.assertRaises(c.DatasetError): fit(qualification=changed)

    def test_mixed_human_and_foul_play_store_repacks_with_annotations_and_fit_loads(self):
        """Review of B7: the repack rebuilt the execution without the Foul Play request annotation, so every
        replay-bound Foul Play record failed. It now carries the verified annotation through unchanged."""
        root = self.root/'mixed'; root.mkdir()
        off, manifest_sha = calculator_off_mixed(root)
        raw, binding = repack.declaration(off, root/'build/manifest.json', manifest_sha256=manifest_sha,
                                          calculator=self.calculator, preparation=self.target)
        on = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), binding)
        with repack.begin(root/'build/manifest.json', source_dataset=off, manifest_sha256=manifest_sha, dataset=on,
                          qualification=self.qualification) as session:
            published = repack.repack_store(root/'on', repack=session, calculator=loaded(self.target, self.qualification))
        for ordinal in range(len(off.read()['games'])):
            before = c.document((root/'build'/f'{ordinal:08d}.bundle'/'record.json').read_bytes())
            after = c.document((root/'on'/f'{ordinal:08d}.bundle'/'record.json').read_bytes())
            self.assertEqual(after['execution'].get('annotations'), before['execution'].get('annotations'))
            self.assertEqual('annotations' in after['execution'], ordinal >= 3)
            self.assertEqual((after['status'], after['rows']), (before['status'], before['rows']))
        store_sha = store.materialize(root/'on/manifest.json', root/'store', dataset=on, manifest_sha256=published)
        with store.load_store(root/'store', store_sha256=store_sha, dataset_sha256=on.sha256, expected_binding=binding,
                              purpose='fit', expected_target=self.target, qualification=self.qualification) as consumed:
            self.assertEqual((consumed.count('train'), consumed.count('validation')), (4 + 9, 5 + 7))
            for role in ('train', 'validation'):
                consumed.batch(role, np.arange(consumed.count(role)))

    def test_a_foul_play_source_record_without_its_annotation_is_refused(self):
        root = self.root/'mixed'; root.mkdir()
        off, manifest_sha = calculator_off_mixed(root)
        raw, binding = repack.declaration(off, root/'build/manifest.json', manifest_sha256=manifest_sha,
                                          calculator=self.calculator, preparation=self.target)
        on = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), binding)
        with repack.begin(root/'build/manifest.json', source_dataset=off, manifest_sha256=manifest_sha, dataset=on,
                          qualification=self.qualification) as session:
            real = repack.Repack.record
            def stripped(self_, ordinal):
                record, values = real(self_, ordinal); record['execution'].pop('annotations', None); return record, values
            def added(self_, ordinal):
                record, values = real(self_, ordinal); record['execution']['annotations'] = {}; return record, values
            with patch.object(repack.Repack, 'record', stripped), \
                    self.assertRaisesRegex(c.DatasetError, 'lacks its required request annotation'):
                session.publish(root/'on', None, ordinal=5)
            with patch.object(repack.Repack, 'record', added), \
                    self.assertRaisesRegex(c.DatasetError, 'only Foul Play records of a replay-bound inventory'):
                session.publish(root/'on', loaded(self.target, self.qualification)(real(session, 0)[1]), ordinal=0)
        self.assertFalse((root/'on').exists() and any((root/'on').glob('*.bundle')))

    def test_padding_and_chunking_follow_the_preparer(self):
        calls = []
        program = fake_program(target_candidates(self.target))
        def recorded(cats, nums):
            calls.append((np.asarray(cats).copy(), np.asarray(nums).copy())); return program(cats, nums)
        target = dict(self.target)
        with self.begin() as session:
            record, values = session.record(1)
            n = len(values['label']); self.assertGreater(64, n)
            features = loaded(target, self.qualification, program=recorded)(values)
        (cats, nums), = calls
        self.assertEqual(cats.shape, (64, 29, 41))
        self.assertTrue((cats[n:] == cats[:1]).all() and (nums[n:] == nums[:1]).all())
        self.assertTrue((nums[:, :23, 34:36] == 0).all())
        receipt = features.receipt
        self.assertEqual(receipt['inputs_sha256'], record['execution']['outputs_sha256'])
        for key, value in features.arrays().items():
            if key.startswith('v5_calc.') and value.dtype.kind == 'f': self.assertEqual(value.dtype, np.float32)

    def test_input_digest_mismatch_refuses(self):
        calculator = loaded(self.target, self.qualification)
        with self.begin() as session:
            _, other = session.record(1)
            with self.assertRaisesRegex(c.DatasetError, 'input digest'):
                session.publish(self.root/'on', calculator(other), ordinal=0)
            _, values = session.record(0); changed = {k: v.copy() for k, v in values.items()}
            changed['numeric_features'][0, 0, 0] += 1
            with self.assertRaisesRegex(c.DatasetError, 'input digest'):
                session.publish(self.root/'on', calculator(changed), ordinal=0)
            with self.assertRaisesRegex(c.DatasetError, 'no calculator features'):
                session.publish(self.root/'on', calculator(values), ordinal=2)

    def test_record_from_another_calculator_off_dataset_refuses(self):
        other_root = self.root/'other'; other_root.mkdir()
        other, other_sha = calculator_off(other_root, checkpoint='f'*64)
        with self.assertRaisesRegex(c.DatasetError, 'different calculator-off dataset'):
            repack.begin(other_root/'build/manifest.json', source_dataset=other, manifest_sha256=other_sha,
                         dataset=self.on, qualification=self.qualification)
        doc = self.on.read(); doc['repack'] = dict(doc['repack'], source_dataset_sha256=other.sha256,
                                                   source_manifest_sha256=other_sha)
        raw = c.canonical(doc); relabelled = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), self.binding)
        with self.assertRaisesRegex(c.DatasetError, 'beyond the calculator'):
            repack.begin(other_root/'build/manifest.json', source_dataset=other, manifest_sha256=other_sha,
                         dataset=relabelled, qualification=self.qualification)
        doc = self.on.read(); doc['repack']['source_content_sha256'][0] = 'e'*64
        raw = c.canonical(doc); changed = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), self.binding)
        with self.assertRaisesRegex(c.DatasetError, 'records differ'): self.begin(dataset=changed)
        with self.assertRaisesRegex(c.DatasetError, 'SHA256'): self.begin(manifest_sha256=None)

    def test_cpu_or_unqualified_features_cannot_be_presented_as_production(self):
        with self.begin() as session:
            _, values = session.record(0)
            sealed = calc._seal_features(dict(values), self.target, data.array_digest(values))
            self.assertIs(type(sealed), calc.PreparedFeatures)
            with self.assertRaisesRegex(c.DatasetError, 'loaded qualified executable required'):
                session.publish(self.root/'on', sealed, ordinal=0)
            with self.assertRaisesRegex(c.DatasetError, 'loaded qualified executable required'):
                session.publish(self.root/'on', None, ordinal=0)
        for constructor in (repack.ExecutedFeatures, repack.LoadedCalculator, repack.Repack):
            with self.subTest(constructor.__name__), self.assertRaises(c.DatasetError): constructor()
        with self.assertRaisesRegex(c.DatasetError, 'loaded qualified executable'):
            calc.Calculator({}, target=self.target, qualification=self.qualification)

    def test_load_refuses_cpu_device_and_other_executable_bytes(self):
        import jax
        aot = self.root/'aot'; key = hashlib.sha256(c.canonical(self.identity)).hexdigest(); (aot/key).mkdir(parents=True)
        (aot/key/'executable.jax').write_bytes(b'executable bytes')
        (aot/key/'manifest.json').write_bytes(c.canonical(dict(identity=self.identity, key=key, state='compiled_unqualified',
            executable_sha256=hashlib.sha256(b'executable bytes').hexdigest())))
        cpu = jax.devices('cpu')[0]
        def load(**changes):
            options = dict(expected_identity=self.identity, target=self.target, qualification=self.qualification, device=cpu)
            options.update(changes)
            return repack.load_calculator(aot, **options)
        with self.assertRaisesRegex(c.DatasetError, 'accelerator device'): load()
        (aot/key/'executable.jax').write_bytes(b'other executable')
        with self.assertRaisesRegex(c.DatasetError, 'digest differs'): load()
        with self.assertRaisesRegex(c.DatasetError, 'identity differs'):
            load(expected_identity=dict(self.identity, target_sha256='2'*64))
        with self.assertRaises(c.DatasetError): load(qualification=None)
        with self.assertRaises(c.DatasetError): load(qualification=self.qualification + b'\n')

    def test_features_from_another_executable_or_altered_qualification_refuse(self):
        other_target, other_raw, _ = qualified(production_target()[1], executable=b'another executable')
        with self.begin() as session:
            _, values = session.record(0)
            with self.assertRaisesRegex(c.DatasetError, 'qualified executable'):
                session.publish(self.root/'on', loaded(other_target, other_raw)(values), ordinal=0)
        forged = dict(c.document(self.qualification), executable_sha256='5'*64)
        with self.assertRaises(c.DatasetError): self.begin(qualification=c.canonical(forged))
        with self.assertRaises(c.DatasetError): self.begin(qualification=None)

    def test_existing_routes_cannot_publish_calculator_on_rows(self):
        game = self.on.read()['games'][0]
        with patch.object(views, 'human_rows', side_effect=AssertionError('must not encode')), \
                self.assertRaisesRegex(c.DatasetError, 'feature repack'):
            prep.prepare_source(self.root/'prepared', dataset=self.on, ordinal=0, source_raw=b'{}',
                                factory=object(), session=object())
        with self.begin() as session:
            _, values = session.record(0)
        sealed = prep._seal(dict(values), dataset=self.on, ordinal=0, census={}, status='accepted', execution=None)
        with self.assertRaisesRegex(c.DatasetError, 'feature repack'):
            data.save_prepared(self.root/'prepared', sealed, dataset=self.on)
        with self.assertRaises(c.DatasetError):
            data.save_shard(self.root/'raw', dict(values), dataset=self.on, ordinal=0, census={})
        self.assertEqual(game['role'], 'train')


if __name__ == '__main__': unittest.main()
