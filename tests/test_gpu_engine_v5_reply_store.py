"""Real bytes through publication, recovery, mutation refusal and fit loading."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_data as data, v5_reply_store as store
from test_gpu_engine_v5_reply_contract import fixture, arrays, census


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.build = self.root/'build'; self.dest = self.root/'store'
        self.dataset = fixture()

    def populate(self, *, calculator=False):
        if calculator: self.dataset = fixture(calculator=True)
        for i in range(len(self.dataset.read()['games'])):
            values = arrays(self.dataset, i, n=4)
            for j, name in enumerate(c.PARTIAL_CENSORS, 1):
                values['label'][j] = -1; values['censor'][j] = c.CENSORS.index(name)
            data.save_shard(self.build, values, dataset=self.dataset, ordinal=i, census=census(values))
        self.manifest_sha = data.publish_manifest(self.build, dataset=self.dataset)

    def materialize(self):
        self.store_sha = store.materialize(self.build/'manifest.json', self.dest,
            dataset=self.dataset, manifest_sha256=self.manifest_sha)

    def load(self, *, purpose='inspect', **extra):
        return store.load_store(self.dest, store_sha256=self.store_sha, dataset_sha256=self.dataset.sha256,
            expected_binding=self.dataset.expected_binding, purpose=purpose, **extra)

    def test_complete_roundtrip_three_partial_classes_and_paired_row_identity(self):
        self.populate(); self.materialize()
        with self.load() as loaded:
            result = loaded.batch('train', np.array([3, 0, 2, 1, 1]))
            self.assertEqual(result['label'].tolist(), [-1, 0, -1, -1, -1])
            self.assertEqual(result['censor'].tolist(), [c.CENSORS.index('executed_move_substituted'),
                0, c.CENSORS.index('fainted_before_acting'), c.CENSORS.index('cant'), c.CENSORS.index('cant')])
            self.assertEqual(result['row_id'][3].tobytes(), result['row_id'][4].tobytes())
            with self.assertRaises(c.DatasetError): loaded.fitting_receipt()
            self.assertEqual(loaded.count('holdout'), 4)
            self.assertEqual(loaded.purpose, 'inspect')
        with self.assertRaisesRegex(c.DatasetError, 'diagnostic datasets'): self.load(purpose='fit')

    def test_recovery_uses_same_verifier_and_stable_source_order(self):
        for i in (2, 0, 1):
            values = arrays(self.dataset, i)
            first = data.save_shard(self.build, values, dataset=self.dataset, ordinal=i, census=census(values))
            self.assertEqual(first, data.save_shard(self.build, values, dataset=self.dataset, ordinal=i, census=census(values)))
        recovered = data.recover_manifest(self.build, dataset=self.dataset, complete=True)
        self.assertEqual([r['ordinal'] for r in recovered], [0, 1, 2])
        first = data.publish_manifest(self.build, dataset=self.dataset)
        self.assertEqual(first, data.publish_manifest(self.build, dataset=self.dataset))

    def test_manifest_mutations_cannot_reinterpret_committed_bytes(self):
        self.populate(); original = (self.build/'manifest.json').read_bytes()
        for field, value in (('split', 'train'), ('binding_sha256', '0'*64), ('source_groups', []),
                              ('census', {}), ('rows', 3)):
            obj = c.document(original); obj['records'][2][field] = value
            raw = c.canonical(obj); (self.build/'manifest.json').write_bytes(raw)
            with self.subTest(field=field), self.assertRaises(c.DatasetError):
                store.snapshot(self.build/'manifest.json', dataset=self.dataset,
                    expected_sha256=hashlib.sha256(raw).hexdigest())
        (self.build/'manifest.json').write_bytes(original)
        obj = c.document(original); obj['records'][1] = obj['records'][0]
        raw = c.canonical(obj); (self.build/'manifest.json').write_bytes(raw)
        with self.assertRaises(c.DatasetError):
            store.snapshot(self.build/'manifest.json', dataset=self.dataset, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_committed_metadata_mutations_are_recomputed_not_just_hashed_npz(self):
        self.populate()
        record_path = self.build/'00000000.bundle'/'record.json'; original = record_path.read_bytes()
        for change in ('census', 'binding_sha256', 'source_groups', 'content_sha256'):
            record = c.document(original)
            if change == 'census': record[change]['causes']['invented'] = 1
            elif change == 'binding_sha256': record[change] = '0'*64
            elif change == 'source_groups': record[change] = ['another']
            else: record[change] = 'f'*64
            record_path.write_bytes(c.canonical(record))
            with self.subTest(change=change), self.assertRaises(c.DatasetError):
                data.recover_manifest(self.build, dataset=self.dataset)
        record_path.write_bytes(original)

    def test_mutated_arrays_with_updated_npz_hash_still_fail_content_digest(self):
        self.populate(); root = self.build/'00000000.bundle'
        record = c.document((root/'record.json').read_bytes())
        values = {k: v.copy() for k, v in data.read_arrays((root/'rows.npz').read_bytes()).items()}
        values['numeric_features'][0, 0, 0] = 1
        with (root/'rows.npz').open('wb') as stream: np.savez_compressed(stream, **values)
        record['arrays_sha256'] = hashlib.sha256((root/'rows.npz').read_bytes()).hexdigest()
        (root/'record.json').write_bytes(c.canonical(record))
        with self.assertRaisesRegex(c.DatasetError, 'content digest'):
            data.recover_manifest(self.build, dataset=self.dataset)

    def test_source_replacement_after_snapshot_cannot_change_consumed_rows(self):
        self.populate()
        with store.snapshot(self.build/'manifest.json', dataset=self.dataset, expected_sha256=self.manifest_sha) as snap:
            (self.build/'manifest.json').write_text('{}')
            (self.build/'00000000.bundle'/'rows.npz').write_bytes(b'changed')
            self.assertEqual(snap.manifest_sha256, self.manifest_sha)
            self.assertEqual(snap.batch('train', np.array([0]))['label'].tolist(), [0])

    def test_interrupted_materialization_never_publishes_partial_store(self):
        self.populate()
        with patch.object(store, '_sidecar', side_effect=OSError('injected disk error')):
            with self.assertRaises(OSError): self.materialize()
        self.assertFalse(self.dest.exists())
        self.materialize()
        with self.load() as result: self.assertEqual(result.count('validation'), 4)

    def test_sidecar_and_actual_store_arrays_are_checked_by_trainer_loader(self):
        self.populate(); self.materialize()
        path = self.dest/'row-identity.npy'; raw = path.read_bytes()
        path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        with self.assertRaises(c.DatasetError): self.load()
        path.write_bytes(raw)
        path = self.dest/'00000000.bundle'/'rows.npz'; raw = path.read_bytes()
        path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        with self.assertRaises(c.DatasetError): self.load()

    def test_cpu_diagnostic_store_readback_is_not_permission_to_fit(self):
        self.populate(calculator=True); self.materialize()
        with self.load(purpose='inspect') as inspected:
            self.assertEqual(inspected.batch('train', np.array([0]))['v5_calc.mine'].shape, (1, 6, 4, 6, 44))
            with self.assertRaises(c.DatasetError): inspected.fitting_receipt()
        with self.assertRaises(c.DatasetError):
            self.load(purpose='fit', expected_target=self.dataset.expected_binding['preparation'], qualification=b'{}')

    def test_zero_row_refusal_retains_identity_and_all_role_accounting(self):
        values = arrays(self.dataset, 0)
        data.save_shard(self.build, values, dataset=self.dataset, ordinal=0, census=census(values))
        with self.assertRaises(c.DatasetError): data.publish_manifest(self.build, dataset=self.dataset)
        values = arrays(self.dataset, 1)
        data.save_shard(self.build, values, dataset=self.dataset, ordinal=1, census=census(values))
        empty = arrays(self.dataset, 2, n=0); stats = census(empty)
        stats.update(attempted=10, discarded=10, causes={'source_refused': 10})
        record = data.save_shard(self.build, empty, dataset=self.dataset, ordinal=2,
                                census=stats, status='refused')
        self.assertEqual(record['source_groups'], ['human:game-2'])
        self.manifest_sha = data.publish_manifest(self.build, dataset=self.dataset)
        self.materialize()
        with self.load() as result: self.assertEqual(result.count('holdout'), 0)

    def test_excluded_status_cannot_silently_discard_a_training_source(self):
        empty = arrays(self.dataset, 0, n=0)
        with self.assertRaisesRegex(c.DatasetError, 'excluded status'):
            data.save_shard(self.build, empty, dataset=self.dataset, ordinal=0,
                            census=census(empty), status='excluded')
        with self.assertRaisesRegex(c.DatasetError, 'admission cause'):
            data.save_shard(self.build, empty, dataset=self.dataset, ordinal=0,
                            census=census(empty), status='refused')

    def test_replicated_audit_population_cannot_be_loaded_for_fitting(self):
        doc = self.dataset.read(); doc['games'][0]['imputations'] = 4
        raw = c.canonical(doc)
        self.dataset = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])
        self.populate(); self.materialize()
        with self.load(purpose='inspect') as inspected:
            self.assertEqual(inspected.count('train'), 4)
            with self.assertRaises(c.DatasetError): inspected.fitting_receipt()
        with self.assertRaises(c.DatasetError): self.load(purpose='fit')

    def test_inventory_limits_are_independent_of_bounded_record_limits(self):
        for i in range(3):
            values = arrays(self.dataset, i, n=4); stats = census(values)
            stats['causes'] = {str(k)+'x'*140: 0 for k in range(12)}
            data.save_shard(self.build, values, dataset=self.dataset, ordinal=i, census=stats)
        self.manifest_sha = data.publish_manifest(self.build, dataset=self.dataset)
        manifest = self.build/'manifest.json'
        self.assertGreater(manifest.stat().st_size, 4096)
        self.assertNotIn(b'"builder_sha256"', manifest.read_bytes())
        with patch.object(c, 'MAX_DOCUMENT', 4096):
            # Each committed record fits; the aggregate inventory is larger.
            with store.snapshot(manifest, dataset=self.dataset, expected_sha256=self.manifest_sha) as snap:
                self.assertEqual(snap.count('validation'), 4)
        with patch.object(c, 'MAX_INVENTORY', 128):
            with self.assertRaises(c.DatasetError): data.publish_manifest(self.build, dataset=self.dataset)

    def test_all_public_pins_refuse_null_missing_and_malformed(self):
        self.populate(); self.materialize()
        for bad in (None, '', 'abc', 'g'*64, 123):
            calls = [lambda: store.snapshot(self.build/'manifest.json', dataset=self.dataset, expected_sha256=bad),
                lambda: store.materialize(self.build/'manifest.json', self.root/'other', dataset=self.dataset, manifest_sha256=bad),
                lambda: store.load_store(self.dest, store_sha256=bad, dataset_sha256=self.dataset.sha256,
                    expected_binding=self.dataset.expected_binding, purpose='inspect'),
                lambda: store.load_store(self.dest, store_sha256=self.store_sha, dataset_sha256=bad,
                    expected_binding=self.dataset.expected_binding, purpose='inspect'),
                lambda: data.load_dataset(self.dest/'dataset.json', expected_sha256=bad,
                    expected_binding=self.dataset.expected_binding)]
            for call in calls:
                with self.subTest(pin=bad), self.assertRaises(c.DatasetError): call()
        with self.assertRaises(c.DatasetError): store.snapshot(self.build/'manifest.json', dataset=self.dataset)
        with self.assertRaises(c.DatasetError): store.load_store(self.dest, dataset_sha256=self.dataset.sha256,
            expected_binding=self.dataset.expected_binding, purpose='inspect')
        # Another internally valid population under the SAME dataset is not the pinned generation.
        other = self.root/'other-build'
        for i in range(3):
            values = arrays(self.dataset, i, n=2)
            data.save_shard(other, values, dataset=self.dataset, ordinal=i, census=census(values))
        other_manifest = data.publish_manifest(other, dataset=self.dataset)
        with self.assertRaises(c.DatasetError):
            store.snapshot(other/'manifest.json', dataset=self.dataset, expected_sha256=self.manifest_sha)
        other_store = self.root/'other-store'
        other_sha = store.materialize(other/'manifest.json', other_store, dataset=self.dataset, manifest_sha256=other_manifest)
        self.assertNotEqual(other_sha, self.store_sha)
        with self.assertRaises(c.DatasetError): store.load_store(other_store, store_sha256=self.store_sha,
            dataset_sha256=self.dataset.sha256, expected_binding=self.dataset.expected_binding, purpose='inspect')

    def test_public_record_and_batches_cannot_alias_role_index_or_cache(self):
        self.populate(); self.materialize()
        with self.load() as loaded:
            validation = loaded.batch('validation', np.array([0]))
            inspected = loaded.records
            inspected[0].update(inspected[1])
            inspected[0]['census']['full'] = 999
            inspected.clear()
            declared = loaded.dataset.read(); declared['games'][0]['role'] = 'validation'
            train = loaded.batch('train', np.array([0]))
            self.assertNotEqual(train['row_id'][0].tobytes(), validation['row_id'][0].tobytes())
            expected = train['row_id'].copy(); train['row_id'][:] = 0
            self.assertTrue(np.array_equal(loaded.batch('train', np.array([0]))['row_id'], expected))
            for name, value in (('records', []), ('allowed_roles', {'holdout'}), ('purpose', 'fit')):
                with self.assertRaises(AttributeError): setattr(loaded, name, value)

    def test_orphan_bundle_without_input_identity_is_not_adopted(self):
        self.build.mkdir(); (self.build/'00000000.bundle').mkdir()
        with self.assertRaises(c.DatasetError): data.recover_manifest(self.build, dataset=self.dataset)


if __name__ == '__main__': unittest.main()
