"""Mocked view boundary and real publisher tests; not a replay qualification."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_data as data, v5_reply_prepare as prep, v5_reply_views as views
from test_gpu_engine_v5_reply_contract import fixture, arrays


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = c.canonical(dict(id='game-0', index=0, log='|turn|1', rating=None, vintage='relaxed'))
        old = fixture(); doc = old.read()
        doc['games'][0].update(source_sha256=hashlib.sha256(b'|turn|1').hexdigest(),
                              input_sha256=hashlib.sha256(self.raw).hexdigest())
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), old.expected_binding)
        values = arrays(self.ds, n=4)
        rows = views.AdmissionRows(dict(decision_attempted=6, decision_encoded=4, decision_discarded=2,
            decision_count_known=True, **{'censor:prefix_unknown': 2, 'censor:prefix_unknown:p1': 2}))
        for i in range(4):
            row = {k: values[k][i].item() for k in c.SCALARS if k not in ('game', 'opponent_type')}
            row['obs'] = {k: values[k][i] for k in c.OBSERVATIONS}
            if i: row.update(censor=c.CENSORS.index(c.PARTIAL_CENSORS[i-1]), label=-1)
            rows.append(row)
        self.rows = rows

    def run_source(self, **extra):
        with patch.object(prep, 'view_binding', return_value=self.ds.expected_binding):
            return prep.prepare_source(self.root/'build', dataset=self.ds, ordinal=0,
                source_raw=self.raw, factory=object(), **extra)

    def test_all_partial_classes_survive_the_shared_publisher(self):
        with patch.object(views, 'human_rows', return_value=self.rows) as called:
            record = self.run_source()
        self.assertEqual(called.call_args.kwargs, {'imputations': 1})
        self.assertEqual(record['rows'], 4)
        self.assertEqual(record['census']['partial'], 3)
        self.assertEqual(record['census']['causes'], {'prefix_unknown': 2})
        self.assertEqual(record['census']['attempted'], 6)

    def test_refused_game_ledger_is_preserved_without_caller_aggregate(self):
        error = views.ViewError('unsupported source'); ledger = dict(self.rows.admission)
        views.reject_game(error, ledger, attempted=6, count_known=True, encoded=2)
        with patch.object(views, 'human_rows', side_effect=error): record = self.run_source()
        self.assertEqual(record['status'], 'refused')
        self.assertEqual(record['census']['discarded'], 6)
        self.assertEqual(record['rows'], 0)

    def test_input_mutation_refuses_before_encoding(self):
        self.raw = self.raw.replace(b'null', b'1500')
        with patch.object(views, 'human_rows', side_effect=AssertionError('should not encode')):
            with self.assertRaises(c.DatasetError): self.run_source()

    def test_archive_reader_refusal_is_counted_but_io_is_fatal(self):
        from gpu_engine import fp_journal_archive as archive
        source = dict(game_id='archive:0', cluster_index=0, split='train', battle_seed=11, fp_seed=12,
                      journal_file_sha256='a'*64, decision_count=7)
        self.raw = c.canonical(source); doc = self.ds.read(); seed = [11, 12]
        group = 'seed:'+c.sha([seed]); doc['clusters'] = [dict(id=group, seeds=[seed])]
        doc['games'][0].update(origin='fp', native_id='archive:0', game_id='fp:archive:0', seed=seed,
            split_group=group, input_sha256=hashlib.sha256(self.raw).hexdigest(), source_sha256='a'*64)
        raw = c.canonical(doc); self.ds = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), self.ds.expected_binding)
        with patch.object(archive, 'load_replay_bundle', side_effect=archive.ArchiveError('unfinished or capped game')):
            record = self.run_source(env=object())
        self.assertEqual(record['status'], 'refused'); self.assertEqual(record['census']['discarded'], 7)
        with patch.object(archive, 'load_replay_bundle', side_effect=archive.ArchiveError('unavailable', code='io_error')):
            with self.assertRaises(OSError): self.run_source(env=object())

    def test_operational_errors_remain_fatal(self):
        with patch.object(views, 'human_rows', side_effect=OSError('runtime unavailable')):
            with self.assertRaises(OSError): self.run_source()


if __name__ == '__main__': unittest.main()
