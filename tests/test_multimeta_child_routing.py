"""Small host-only fixtures for child source routing, independent of the training package initializer."""
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import MappingProxyType, ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PINS = '0490edb4 1d8968ac 2079c747 24c80eef 51d66c40 636de89d a83c88b8 c211813a db93869d'.split()


class Games:
    def __init__(self, stream_start, count):
        self.stream_start, self.count = stream_start, count

    def __len__(self):
        return self.count


class ChildRoutingTests(unittest.TestCase):
    def setUp(self):
        package = ModuleType('pokezero')
        package.__path__ = [str(ROOT / 'src/pokezero')]
        self.enterContext(patch.dict(sys.modules, {'pokezero': package}))
        for name in ('mixture_schedule', 'set_source', 'set_source_mixture', 'mixture_runtime'):
            sys.modules.pop('pokezero.' + name, None)
        self.runtime = importlib.import_module('pokezero.mixture_runtime')
        self.m = m = self.runtime.mixtures
        formats = tuple(m.MixtureFormat(f'f{i}', 'sets-' + pin, 1) for i, pin in enumerate(PINS))
        self.trunk = m.SetSourceMixture(formats, 42, 'a'*64, 100, 'b'*64, 2500, 2500, True, 5000)
        source = m.declared_source
        target = source.LINEAGES[formats[0].set_source]._replace(pin='sets-aaaaaaaa', source_hash='a'*16)
        self.enterContext(patch.object(source, 'LINEAGES', MappingProxyType({**source.LINEAGES, target.pin: target})))
        self.target = m.MixtureFormat('new', target.pin, 27, 1500, 8500)

    def test_original_bytes_and_readback(self):
        m = self.m
        for block, rule, digest in (
                (None, 'sha256(json[seed,"format",stream])-integer-weights',
                 '0329aa0f2fb21136ee20a4488f5e68ce5ed246b11f23493a83c200a7e95c2a33'),
                (5000, 'smooth-weighted-round-robin-v1',
                 '09d4c6a0b093a0001966cfcece2d9523cb33a1992bcde36fbef47457427ec4cf')):
            mixture = replace(self.trunk, block_games=block)
            legacy = dict(schema='pokezero.set_source_mixture.v1', sampling_rule=rule, sampling_seed=42,
                          unknown_per_10000=2500, live_per_10000=2500, condition=True,
                          vocabulary=dict(category_vocabulary_binding='a'*64, category_vocab_size=100,
                                          label_vocabulary_sha256='b'*64),
                          formats=[dict(format_id=f.format_id, set_source=f.set_source, weight=1,
                                        set_source_sha256=m.declared_source.lineage(f.set_source).sha256)
                                   for f in mixture.formats])
            if block:
                legacy['block_games'] = block
            payload = json.dumps(legacy, sort_keys=True, separators=(',', ':')).encode()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
            self.assertEqual(m._json(mixture.document()).encode(), payload)
            self.assertEqual(mixture.sha256, digest)
            self.assertEqual(m.read_declaration({m.KEY: json.loads(payload), m.SHA_KEY: digest}), mixture)

    def child(self, weight=27):
        return replace(self.trunk, formats=(replace(self.target, weight=weight), *self.trunk.formats),
                       unknown_per_10000=1500, live_per_10000=0)

    def test_repeated_ranks_masks_and_local_tables(self):
        m = self.m
        for weight, ranks, per_rank, histogram, expected in (
                (27, 3, (390, 390, 332, 388), (0, 500, 0), [368, 64, 125, 19]),
                (9, 2, (278, 222, 278, 222), (500, 0, 0), [246, 42, 247, 41])):
            child = self.child(weight)
            self.assertEqual(child.conditioning_ids, self.trunk.conditioning_ids)
            tables = {f.format_id: NS(source_hash=m.declared_source.lineage(f.set_source).source_hash)
                      for f in child.formats}
            router = m.FormatRouter(child, tables)
            restored = m.read_declaration(json.loads(json.dumps(m.write_declaration({}, child))))
            counts = Counter()
            weights = (weight,) + (1,)*9
            ranges = tuple((180_000 + i * 20000, 20000) for i in range(500))
            offsets = m.mixture_schedule.prefixes(42, weights, ranges, 5000)
            for before, after in zip(offsets, offsets[1:]):
                self.assertEqual(after[0] - before[0], ranks * 10000)
                self.assertEqual(sum(after) - sum(before), 40000)
            self.assertEqual(child.document()['sampling_rule'], 'smooth-weighted-round-robin-v1')
            rounds = [[child.assign(start + rank * 5000).index for rank in range(4)] for start, _ in ranges]
            self.assertEqual(tuple(column.count(0) for column in zip(*rounds)), per_rank)
            totals = Counter(row.count(0) for row in rounds)
            self.assertEqual(tuple(totals[n] for n in (2, 3, 4)), histogram)
            for (start, _), rank_ids in zip(ranges[:9], rounds):
                self.assertEqual(rank_ids.count(0), ranks)
                for rank, index in enumerate(rank_ids):
                    first = start + rank*5000
                    groups = m.mixture_schedule.lanes(42, weights, first, 16, 5000)
                    self.assertEqual(groups[index], tuple(range(16)))
                    for stream in reversed(range(first, first + 16)):
                        game, table = router.for_game(stream)
                        self.assertEqual(game, restored.assign(stream))
                        self.assertEqual(game.index, index)
                        self.assertIs(table, tables[child.formats[index].format_id])
                        self.assertIn(game.conditioning_id, (m.UNKNOWN_FORMAT, game.format_id if index else m.LIVE_FORMAT))
                        counts[bool(index), game.conditioning_id == m.UNKNOWN_FORMAT] += 1
            self.assertEqual([counts[k] for k in ((False, False), (False, True), (True, False), (True, True))], expected)
            self.assertEqual(offsets[9], (ranks * 90000,) + ((4 - ranks)*10000,)*9)
            batches = [[NS(games=Games(start + n, min(2048, count - n))) for n in range(0, count, 2048)]
                       for start, count in ranges[:9]]
            plan = NS(set_source_mixture=restored, iterations=batches)
            self.assertEqual(self.runtime.packed_offsets(plan)[::10], offsets[:10])
            other = replace(child, sampling_seed=43)
            self.assertTrue(any(child.assign(s) != other.assign(s) for s in range(5000, 5100)))

    def test_rate_validation_and_resume_identity(self):
        m, child = self.m, self.child()
        for unknown, live in ((None, 8500), (True, 1), (-1, 1), (1500, 8501), (0, 1.5)):
            with self.assertRaises(m.MixtureError):
                replace(self.target, unknown_per_10000=unknown, live_per_10000=live)
        unsafe = replace(child, formats=(replace(self.target, live_per_10000=8499), *child.formats[1:]))
        for changed in (replace(child, block_games=10000), replace(child, sampling_seed=43), unsafe):
            with self.assertRaises(m.MixtureError):
                m.require_equal(child, changed, context='resume')
            with self.assertRaisesRegex(m.MixtureError, 'digest'):
                m.read_declaration({m.KEY: changed.document(), m.SHA_KEY: child.sha256})
        self.assertIn('new', unsafe.conditioning_ids)
        shared = NS(format_row=self.trunk.conditioning_ids.index)
        child.check_conditioning(shared)
        with self.assertRaises(ValueError):
            unsafe.check_conditioning(shared)
        from gpu_engine.mixture_evaluation import conditioning_row
        target = NS(name='new', set_source=self.target.set_source)
        with self.assertRaisesRegex(ValueError, 'never trained'):
            conditioning_row(child, shared, target, 'new')
        with self.assertRaises(ValueError):
            conditioning_row(unsafe, shared, target, m.LIVE_FORMAT)

    def test_monthly_child_jobs_and_recipe(self):
        from tools import monthly_metas as metas
        package = sys.modules['pokezero']
        package.rulesets = NS(of=lambda *_: NS(simulator_compiled_tree_sha256='tree'))
        sys.modules['pokezero.v5_contract'] = NS(_binding=None)
        parent = [dict(format_id=f.format_id, set_source=f.set_source,
                       pool_segments=dict(path=f'/unit/parent/{f.set_source}/manifest.json')) for f in self.trunk.formats]
        manifests = [dict(segments=[dict(seed_start=100, team_rows=100)])] * 9
        self.enterContext(patch.object(self.runtime, 'segment_manifests', return_value=manifests))
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(redirect_stdout(io.StringIO()))
        for weight, target_teams in ((27, 15_000_000), (9, 10_000_000)):
            folder = root / str(weight)
            folder.mkdir()
            rows = [dict(vars(self.target), weight=weight),
                    *[dict(format_id=f.format_id, set_source=f.set_source, weight=1) for f in self.trunk.formats]]
            child = dict(formats=rows, games=10_000_000, addresses=dict(stream_start=180_000), source_commit='b'*40, sampling_seed=42,
                         unknown_per_10000=1500, live_per_10000=0)
            draft = dict(trunk=dict(formats=parent), specialize=child,
                         runtime=dict(source_commit='a'*40, showdown=dict(commit='unit', compiled_tree_sha256='tree')))
            path = folder / 'draft.json'
            args = [str(path), '--checkouts', '/unit', '--pools', str(folder / 'pools'), '--specialize',
                    '--row-permutation-seed', '123', '--out']
            jobs = folder / 'jobs'
            path.write_text(json.dumps(draft))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                metas.write_jobs(metas.build_parser().parse_args(['jobs', *args, str(jobs), '--seed-start', '199']), ())
            self.assertFalse(jobs.exists())
            self.assertEqual(metas.main(['jobs', *args, str(jobs)]), 0)
            cursor, counts = 200, {}
            for row in rows:
                job = json.loads((jobs / (row['set_source'] + '.json')).read_bytes())
                self.assertEqual((job['seed_start'], job['row_start']), (cursor, 0))
                counts[row['format_id']] = sum(job['segment_teams'])
                cursor += counts[row['format_id']]
                Path(job['out']).mkdir(parents=True)
                Path(job['out'], 'manifest.json').write_text('{}')
            self.assertEqual((counts['new'], cursor), (target_teams, 20_000_200))
            out = folder / 'recipe.json'
            self.assertEqual(metas.main(['recipe', *args, str(out)]), 0)
            result = json.loads(out.read_bytes())
            self.assertEqual(result['trunk'], draft['trunk'])
            run = result['specialize']
            self.assertEqual(result['runtime'], draft['runtime'])
            self.assertEqual(run['source_commit'], 'b'*40)
            self.assertEqual(run['format_team_counts'], counts)
            self.assertEqual((run['block_games'], run['pool_addressing'], run['row_permutation_seed']), (5000, 'packed', 123))
            self.assertEqual(run['formats'][0]['live_per_10000'], 8500)
            self.assertNotIn('live_per_10000', run['formats'][1])
            for record, changes, error in (
                    (child['addresses'], dict(stream_start=5000), '180000'),
                    (child, dict(live_per_10000=1000), 'replay'),
                    (rows[1], dict(unknown_per_10000=1500, live_per_10000=1000), 'replay')):
                with patch.dict(record, changes):
                    path.write_text(json.dumps(draft))
                    with self.assertRaisesRegex(ValueError, error):
                        metas._draft(metas.build_parser().parse_args(['jobs', *args, str(jobs)]), ())
            for changes in (dict(set_source=rows[1]['set_source']), dict(live_per_10000=8499)):
                rows[0] = dict(vars(self.target), **changes)
                path.write_text(json.dumps(draft))
                with self.assertRaises(ValueError):
                    metas._draft(metas.build_parser().parse_args(['jobs', *args, str(jobs)]), ())
