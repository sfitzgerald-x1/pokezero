"""Stream routing, packed addressing and monthly block jobs without accelerator dependencies."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from gpu_engine import pool_segments
from pokezero import mixture_runtime, mixture_schedule as schedule, rulesets, set_source_mixture as mixtures
from tools import monthly_metas as metas


PINS = ('1d8968ac', '2079c747', '24c80eef', '0490edb4', '51d66c40', '636de89d', 'a83c88b8', 'c211813a', 'db93869d')


class Games:
    def __init__(self, start, count):
        self.stream_start, self.count = start, count

    def __len__(self):
        return self.count


class RankBlockTests(unittest.TestCase):
    def setUp(self):
        formats = tuple(mixtures.MixtureFormat(f'f{i}', f'sets-{pin}', 1) for i, pin in enumerate(sorted(PINS)))
        self.legacy = mixtures.SetSourceMixture(formats, 42, 'a' * 64, 100, 'b' * 64, 2500, 2500, True)
        self.block = replace(self.legacy, block_games=5000)

    def test_identity_and_per_game_mask(self):
        self.assertEqual(self.legacy.sha256, '0329aa0f2fb21136ee20a4488f5e68ce5ed246b11f23493a83c200a7e95c2a33')
        self.assertEqual([self.legacy.assign(i).index for i in range(10)], [0, 0, 4, 4, 0, 5, 4, 0, 7, 8])
        self.assertNotIn('block_games', self.legacy.document())
        doc = mixtures.write_declaration({}, self.block)
        self.assertEqual(mixtures.read_declaration(doc), self.block)
        self.assertNotEqual(self.block.sha256, self.legacy.sha256)
        for bad in (0, -1, True, 1.5, '5000'):
            with self.assertRaises(mixtures.MixtureError):
                replace(self.block, block_games=bad)
        doc[mixtures.KEY]['block_games'] = 2500
        with self.assertRaisesRegex(mixtures.MixtureError, 'digest'):
            mixtures.read_declaration(doc)
        with self.assertRaises(mixtures.MixtureError):
            mixtures.require_equal(self.block, self.legacy, context='resume')
        seen = set()
        for stream in range(5000):
            old, new = self.legacy.assign(stream), self.block.assign(stream)
            self.assertEqual(new.index, 0)
            self.assertEqual(new.conditioning_id, new.format_id if old.conditioning_id == old.format_id
                             else old.conditioning_id)
            seen.add(new.conditioning_id)
        self.assertEqual(seen, {'f0', *mixtures.RESERVED_FORMATS})

    def test_quota_and_rank_diversity_across_cycle_boundaries(self):
        for weights in ((3, 1, 7, 2), (2, 6, 4), (1,) * 9, (8,) * 9):
            for start in (0, 1, 37, 1000000):
                counts = Counter(schedule.block_index(weights, b * 5000, 5000)
                                 for b in range(start, start + sum(weights)))
                self.assertEqual(tuple(counts[i] for i in range(len(weights))), weights)
        for r in range(100):
            ranks = [self.block.assign((4 * r + i) * 5000).index for i in range(4)]
            self.assertEqual(len(set(ranks)), 4)

    def test_packed_teams_exactly_once_in_reverse_batch_order(self):
        weights = (1,) * 9
        rounds = tuple(tuple(NS(games=Games(start + n, min(2048, 20000 - n))) for n in range(0, 20000, 2048))
                       for start in (45000, 65000, 85000))
        plan = NS(iterations=rounds, set_source_mixture=self.block, pool_addressing='packed')
        offsets = mixture_runtime.packed_offsets(plan)
        self.assertEqual(offsets[20], (10000,) * 8 + (0,))
        self.assertEqual(offsets[-1], (20000,) * 3 + (10000,) * 6)
        for n in (2, 3):
            manifests = [dict(segments=[dict(row_start=0, team_rows=t)] if t else []) for t in offsets[n * 10]]
            self.assertEqual(mixture_runtime.require_coverage(NS(**dict(vars(plan), iterations=rounds[:n])),
                                                            manifests, context='test'), offsets[:n * 10 + 1])
        manifests[-1]['segments'].clear()
        with self.assertRaisesRegex(ValueError, 'exactly'):
            mixture_runtime.require_coverage(plan, manifests, context='test')
        addresses = set()
        for i, batch in reversed(list(enumerate(b for batches in rounds for b in batches))):
            start = batch.games.stream_start
            groups = schedule.lanes(42, weights, start, len(batch.games), 5000)
            for fmt, lanes in enumerate(groups):
                for pos, lane in enumerate(lanes):
                    self.assertEqual(self.block.assign(start + lane).index, fmt)
                    for seat in (0, 1):
                        row = offsets[i][fmt] + pos * 2 + seat
                        self.assertLess(row, offsets[i + 1][fmt])
                        addresses.add((fmt, row))
        self.assertEqual(len(addresses), 120000)

    def test_unaligned_weighted_batches_and_cache_keys(self):
        weights = (3, 2, 1)
        ranges = ((4999, 2), (5001, 9999), (15000, 7007))
        for size in (5000, 2500, None, 5000):
            mixture = replace(self.block, formats=tuple(replace(f, weight=w) for f, w in zip(self.block.formats, weights)),
                              block_games=size)
            totals = [0] * len(weights)
            offsets = schedule.prefixes(42, weights, ranges, size)
            for batch, (start, count) in enumerate(ranges):
                groups = schedule.lanes(42, weights, start, count, size)
                self.assertEqual(groups, mixture.lanes(range(start, start + count)))
                for i, lanes in enumerate(groups):
                    totals[i] += 2 * len(lanes)
                self.assertEqual(offsets[batch + 1], tuple(totals))

    def test_unaligned_draft_warns_without_rewriting_streams(self):
        draft = dict(trunk=dict(formats=[], games=40000, smoke=True, addresses=dict(stream_start=10000001)))
        with redirect_stderr(io.StringIO()) as errors:
            recipe = metas.draft_options(draft, packed=True, smoke_games=None, format_block_games=5000)
        self.assertIn('two blocks', errors.getvalue())
        self.assertEqual(recipe['trunk']['addresses']['stream_start'], 10000001)

    def test_monthly_jobs_and_recipe(self):
        revision = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
        tree = rulesets.of('sets-24c80eef', revision).simulator_compiled_tree_sha256
        draft = dict(trunk=dict(formats=[], games=200000000, sampling_seed=42, addresses=dict(stream_start=45000)),
                     runtime=dict(showdown=dict(commit=revision, compiled_tree_sha256=tree)), specialize=None)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder).resolve()
            path = root / 'draft.json'
            path.write_text(json.dumps(draft))
            args = [str(path), '--checkouts', str(root), '--pools', str(root), '--packed',
                    '--smoke-games', '40000', '--format-block-games', '5000']
            for month in metas.load():
                if month.month < '2026-03' or month.month == '2026-04':
                    args.extend(['--exclude', month.name])
            self.assertEqual(metas.main(['jobs', *args, '--out', str(root / 'jobs')]), 0)
            jobs = {}
            for path in (root / 'jobs').glob('*.json'):
                job = json.loads(path.read_bytes())
                jobs[job['set_source']] = sum(job['segment_teams'])
                Path(job['out']).mkdir()
                Path(job['out'], 'manifest.json').write_text('{}')
            out = root / 'recipe.json'
            self.assertEqual(metas.main(['recipe', *args, '--out', str(out)]), 0)
            trunk = json.loads(out.read_bytes())['trunk']
            self.assertEqual(trunk['block_games'], 5000)
            self.assertEqual([f['weight'] for f in trunk['formats']], [1] * 9)
            self.assertEqual(trunk['format_team_counts'], {f['format_id']: jobs[f['set_source']] for f in trunk['formats']})
            self.assertEqual(sorted(jobs.values()), [0] + [10000] * 8)
