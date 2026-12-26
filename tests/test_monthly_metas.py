"""The monthly Gen 3 meta manifest and tools/monthly_metas.py.

Standard library only: no package import, JAX, Torch, Node or Showdown checkout. Values the tool shares with modules that
need more are compared with those modules' text.
"""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / 'tools' / 'monthly_metas.py'
APRIL, DECEMBER = 'f76228a1354b5d0f307ca2d16101294ad3a2308b', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
# Independent expectation, written out by hand: month, commit prefix, commit date, verified rules.
EXPECTED = (
    ('2025-10', 'b1192c40e5', '2025-10-01', 'ad9d7add'), ('2025-11', '08bcb39912', '2025-11-25', 'ad9d7add'),
    ('2025-12', '08bcb39912', '2025-11-25', 'ad9d7add'), ('2026-01', 'ad9d7add4b', '2026-01-01', 'ad9d7add'),
    ('2026-02', 'ccdc32dd7c', '2026-02-01', 'f76228a1'), ('2026-03', '1d8968acdf', '2026-03-01', 'f76228a1'),
    ('2026-04', 'f76228a135', '2026-04-16', 'f76228a1'), ('2026-05', 'a83c88b8eb', '2026-05-13', 'a83c88b8'),
    ('2026-06', '2079c747df', '2026-06-01', 'db93869d'), ('2026-07', '636de89dd2', '2026-07-05', 'db93869d'),
    ('2026-08', 'db93869dcc', '2026-08-01', 'db93869d'), ('2026-09', '0490edb43b', '2026-09-13', '24c80eef'),
    ('2026-10', 'c211813aa6', '2026-10-01', '24c80eef'), ('2026-11', '51d66c4096', '2026-11-29', '24c80eef'),
    ('2026-12', '24c80eefda', '2026-12-10', '24c80eef'))
BLOCKED = ('gen3rb-2026-04',)
GIB = 2 ** 30


def load_tool():
    key = '_tool_monthly_metas'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TOOL)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


metas = load_tool()


def literal(path, name):
    """The literal a module assigns to ``name`` at top level."""
    for node in ast.parse((REPO / path).read_text(encoding='utf-8')).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f'{path} assigns no {name}')


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(metas.MANIFEST.read_text(encoding='utf-8'))
        self.table, self.versions = metas.items_table.load_table(), metas.rule_versions()

    def refused(self, message, change):
        document = copy.deepcopy(self.document)
        change(document)
        with self.assertRaisesRegex(metas.MetaError, message):
            metas.check_manifest(document, self.table, self.versions)

    def test_the_months_are_the_hand_written_list(self):
        self.assertEqual(tuple((item.month, item.commit[:10], item.commit_date, item.rules) for item in metas.load()), EXPECTED)
        self.assertEqual(metas.load()[0].commit, 'b1192c40e5d1ff87605d742fb3e22e30fa489e57')
        for item in metas.load()[1:]:
            self.assertEqual(item.commit, metas.in_force(self.table, item.month)['showdown_commit'])

    def test_verified_rules_are_exactly_the_documented_ones(self):
        text = (REPO / 'docs/search_tables.md').read_text(encoding='utf-8')
        rows = re.findall(r'^\| `([0-9a-f]{8})` \| ([0-9, -]+) \|', text, re.M)
        documented = {month: version for version, months in rows for month in months.split(', ')}
        self.assertEqual({item.month: item.rules for item in metas.load()}, documented)

    def test_each_commit_is_the_version_in_force(self):
        self.assertIsNone(metas.in_force(self.table, '2025-10'))
        # Two versions of one day: the later in the table. Two of one month: the later date.
        self.assertEqual(metas.in_force(self.table, '2026-01')['showdown_commit'][:8], 'ad9d7add')
        self.assertEqual(metas.in_force(self.table, '2026-07')['showdown_commit'][:8], '636de89d')

    def test_wrong_commits_dates_and_rules_are_refused(self):
        months = {item['name'][7:]: index for index, item in enumerate(self.document['months'])}

        def put(month, **values):
            return lambda document: document['months'][months[month]].update(values)
        for message, change in (
                ('the version in force was', put('2026-07', commit='3ca9da44890610d588764621d731482a27f401ba',
                                                 commit_date='2026-07-01')),
                ('the version in force was', put('2026-06', commit_date='2026-06-02')),
                ('40 lowercase hex digits', put('2026-06', commit='2079c747df')),
                ('40 lowercase hex digits', put('2026-06', commit='main')),
                ('unknown generator rules', put('2026-06', rules='2026-04')),
                ("rules 'a83c88b8' port", put('2026-05', rules='db93869d')),
                ('unknown generator rules', put('2026-12', rules=None)),
                ('of the same commit has other rules', put('2025-12', rules='db93869d')),
                ('the version in force was', put('2025-10', commit_date='2025-10-02')),
                ('the version in force was', put('2025-10', commit='b1192c40e5'.ljust(40, '0'))),
                ('the version in force was', put('2025-11', commit_date='2025-11-26')),
                ('positive int', put('2026-06', weight=0)), ('positive int', put('2026-06', weight=True)),
                ('exactly the keys', put('2026-06', note='x'))):
            with self.subTest(message=message):
                self.refused(message, change)

    def test_a_missing_repeated_or_unknown_month_is_refused(self):
        self.refused('each once and in order', lambda document: document['months'].pop())
        self.refused('each once and in order', lambda document: document['months'].append(document['months'][0]))
        self.refused('each once and in order', lambda document: document['months'].reverse())
        self.refused('each once and in order', lambda document: document['months'][-1].update(name='gen3rb-2027-01'))
        self.refused('the manifest schema', lambda document: document.update(schema='other'))


class MixtureTests(unittest.TestCase):
    def test_blocked_months_are_refused_by_name_until_excluded(self):
        with self.assertRaises(metas.MetaError) as caught:
            metas.mix(metas.load())
        self.assertEqual(tuple(re.findall(r'^  (gen3rb-[0-9-]+): ', str(caught.exception), re.M)), BLOCKED)
        self.assertIn('never declares', str(caught.exception))
        formats = metas.mix(metas.load(), BLOCKED)
        self.assertEqual([item.format_id for item in formats],
                         [f'gen3-{month}' for month in metas.MONTHS if month not in ('2025-12', '2026-04')])

    def test_a_commit_that_served_two_months_is_one_format_with_both_weights(self):
        formats = metas.mix(metas.load(), ['gen3rb-2026-04'])
        self.assertEqual(len(formats), 13)
        self.assertEqual(len({item.set_source for item in formats}), 13)
        shared = formats[1]
        self.assertEqual((shared.format_id, shared.set_source, shared.months),
                         ('gen3-2025-11', 'sets-08bcb399', ('gen3rb-2025-11', 'gen3rb-2025-12')))
        self.assertEqual([item.weight for item in formats], [715, 1429, 715, 715, *[714] * 9])
        # Excluding one of the two leaves the other's weight, under the same id.
        alone = metas.mix(metas.load(), ['gen3rb-2026-04', 'gen3rb-2025-11'])[1]
        self.assertEqual((alone.format_id, alone.months), ('gen3-2025-11', ('gen3rb-2025-12',)))

    def test_weights_keep_their_ratios_and_add_up(self):
        self.assertEqual(metas.normalise([1, 3]), [2500, 7500])
        self.assertEqual(metas.normalise([1, 1, 1]), [3334, 3333, 3333])
        for weights in ([1] * 13, [5, 7, 11], [1, 9999]):
            self.assertEqual(sum(metas.normalise(weights)), metas.WEIGHT_TOTAL)
        with self.assertRaisesRegex(metas.MetaError, 'rounds to nothing'):
            metas.normalise([1, 10 ** 6])

    def test_unknown_exclusions_and_a_single_format_are_refused(self):
        with self.assertRaisesRegex(metas.MetaError, 'names no month'):
            metas.mix(metas.load(), ['gen3rb-2027-01'])
        with self.assertRaisesRegex(metas.MetaError, 'at least two'):   # two months left, but of one commit
            metas.mix(metas.load(), [f'gen3rb-{month}' for month in metas.MONTHS if month not in ('2025-11', '2025-12')])

    def test_an_unregistered_or_differently_registered_format_is_refused(self):
        formats = metas.mix(metas.load(), BLOCKED)
        pins = {item.set_source: NS(showdown_commit=item.commit, rules=item.rules) for item in formats}
        metas.require_registered(formats, pins)
        for name, pin, message in (('sets-2079c747', None, 'is not registered'),
                                   ('sets-2079c747', NS(showdown_commit=pins['sets-2079c747'].showdown_commit, rules='24c80eef'), "rules '24c80eef'"),
                                   ('sets-2079c747', NS(showdown_commit='0' * 40, rules='db93869d'), 'with commit 0000')):
            changed = {key: value for key, value in dict(pins, **{name: pin}).items() if value is not None}
            with self.subTest(message=message), self.assertRaisesRegex(metas.MetaError, message):
                metas.require_registered(formats, changed)


class PoolTests(unittest.TestCase):
    def sizes(self, games, formats):
        return tuple(metas.segment_sizes(games, formats, bytes_per_team=384, limit=8 * GIB).values())

    def test_segments_cover_the_run_and_fit_in_memory(self):
        self.assertEqual(self.sizes(100_000_000, 13), (125, 1_600_000, 8))
        self.assertEqual(self.sizes(200_000_000, 2), (40, 10_000_000, 50))   # the job in docs/set_source.md
        self.assertEqual(self.sizes(200_000_000, 13), (250, 1_600_000, 8))
        for games in (100_000_000, 150_000_000, 200_000_000):
            for formats in range(2, 65):
                segments, teams, shards = self.sizes(games, formats)
                self.assertEqual(segments * teams, 2 * games)
                self.assertEqual((teams % metas.TEAMS_PER_ROUND, teams % shards), (0, 0))
                self.assertLessEqual(384 * formats * teams, 8 * GIB)
        for games, formats, message in ((200_000_001, 2, 'whole number'), (0, 2, 'whole number'), (200_000_000, 600, 'do not fit')):
            with self.subTest(message=message), self.assertRaisesRegex(metas.MetaError, message):
                self.sizes(games, formats)

    def test_a_job_has_the_segment_tools_keys(self):
        showdown = dict(root='/unit/showdown', commit=DECEMBER)
        recipe = dict(runtime=dict(showdown=showdown), trunk=dict(addresses=dict(team_start=20)))
        item = metas.mix(metas.load(), BLOCKED)[0]
        document = metas.job(recipe, item, metas.segment_sizes(100_000_000, 13, bytes_per_team=384, limit=8 * GIB),
                             schema='unit', checkouts=Path('/unit/checkouts'), pools=Path('/unit/pools'), seed_start=7)
        self.assertEqual(set(document), set(literal('tools/build_pool_segments.py', 'KEYS')))
        self.assertEqual((document['set_source'], document['row_start'], document['seed_start'], document['showdown']),
                         ('sets-b1192c40', 20, 7, showdown))
        self.assertEqual((document['snapshot_root'], document['out']),
                         ('/unit/checkouts/sets-b1192c40', '/unit/pools/sets-b1192c40'))

    def test_the_recipe_names_every_finished_manifest(self):
        formats, draft = metas.mix(metas.load(), BLOCKED), dict(schema='unit', trunk=dict(run_id='trunk', formats=[]))
        with tempfile.TemporaryDirectory() as folder:
            pools = Path(folder)
            for item in formats[:-1]:
                (pools / item.set_source).mkdir()
                (pools / item.set_source / 'manifest.json').write_text(item.set_source)
            with self.assertRaisesRegex(metas.MetaError, 'gen3rb-2026-12: .* no manifest.json'):
                metas.fill(draft, formats, checkouts=pools, pools=pools)
            rows = metas.fill(draft, formats[:-1], checkouts=Path('/unit'), pools=pools)['trunk']['formats']
        segmented = ('format_id', 'set_source', 'root', 'pool_segments')   # mixture_runtime.SEGMENTED_KEYS
        self.assertEqual({tuple(sorted(row)) for row in rows}, {tuple(sorted((*segmented, 'weight')))})
        self.assertEqual(rows[0]['pool_segments']['sha256'], hashlib.sha256(b'sets-b1192c40').hexdigest())
        self.assertEqual((rows[0]['root'], draft['trunk']['formats']), ('/unit/sets-b1192c40', []))
        with self.assertRaisesRegex(metas.MetaError, 'empty trunk.formats'):
            metas.fill(dict(trunk=dict(formats=rows)), formats, checkouts=Path('/unit'), pools=Path('/unit'))


class CommitTests(unittest.TestCase):
    def test_registration_names_the_exact_commit_and_only_verified_rules(self):
        roots = dict(checkouts=Path('/unit/checkouts'), mechanics_root=Path('/unit/pin'), out=Path('/unit/out'))
        argv = metas.register_argv(metas.load(), '2026-06', **roots)
        options = dict(zip(argv[2::2], argv[3::2]))
        self.assertEqual((options['--expect-commit'][:8], options['--rules'], options['--showdown-root']),
                         ('2079c747', 'db93869d', '/unit/checkouts/sets-2079c747'))
        accepted = set(re.findall(r"add_argument\('(--[a-z-]+)'", Path(argv[1]).read_text(encoding='utf-8')))
        self.assertLessEqual(set(options), accepted)
        for item in metas.registrable(metas.load()):
            command = metas.register_argv(metas.load(), item.month, **roots)
            self.assertEqual(command[command.index('--rules') + 1], item.rules)
            self.assertEqual(command[command.index('--expect-commit') + 1], item.commit)
        for month, message in (('2025-12', 'shared commit of gen3rb-2025-11'),
                               ('2026-04', 'never declares'), ('2027-01', 'no month')):
            with self.subTest(month=month), self.assertRaisesRegex(metas.MetaError, message):
                metas.register_argv(metas.load(), month, **roots)

    def test_checkouts_are_listed_once_per_commit(self):
        pins = [item.pin for item in metas.registrable(metas.load())]
        self.assertEqual(len(pins), len(set(pins)))
        self.assertEqual(len(pins), 13)   # 15 months less 2026-04 and the second month of 08bcb399
        self.assertNotIn(f'sets-{APRIL[:8]}', pins)

    def test_equal_generator_files_prove_rules_and_repeated_sets(self):
        months = metas.load()
        files = {item.name: (item.commit, item.commit) for item in months}
        files['gen3rb-2025-11'] = files['gen3rb-2025-12'] = ('ad9d7add', 'november')
        files['gen3rb-2026-01'] = ('ad9d7add', 'january')
        files['gen3rb-2026-10'] = files['gen3rb-2026-09']
        found = metas.compare(months, files)
        self.assertIsNone(found['gen3rb-2025-11']['same_teams_ts_as'])
        self.assertIsNone(found['gen3rb-2025-12']['same_sets_as'])   # same commit
        self.assertEqual(found['gen3rb-2026-01'], dict(rules='ad9d7add', same_teams_ts_as='gen3rb-2025-11',
                                                     same_sets_as=None))
        self.assertEqual(found['gen3rb-2026-10']['same_sets_as'], 'gen3rb-2026-09')
        files['gen3rb-2026-05'] = files['gen3rb-2026-06']
        with self.assertRaisesRegex(metas.MetaError, "not 'db93869d'"):
            metas.compare(months, files)

    def test_probe_reads_the_full_commit_and_refuses_another(self):
        def answer(clone, *args):
            if args[0] == 'show':
                return '2025-11-26'
            name = args[-1]
            return name.partition('^')[0] if name.endswith('^{commit}') else f'blob of {name}'
        with mock.patch.object(metas, 'git', side_effect=answer):
            row = metas.probe(metas.load(), 'unit')[1]
        self.assertEqual(row['commit'], metas.load()[1].commit)
        self.assertEqual((row['commit_date'], row['committer_date_utc']), ('2025-11-25', '2025-11-26'))
        with mock.patch.object(metas, 'git', return_value='f' * 40), self.assertRaisesRegex(metas.MetaError, 'not a commit'):
            metas.probe(metas.load(), 'unit')


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the pure schedule without executing pokezero.__init__.
        spec = importlib.util.spec_from_file_location('_schedule', REPO / 'src/pokezero/mixture_schedule.py')
        cls.schedule = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.schedule)
        cls.weights = tuple(f.weight for f in metas.mix(metas.load(), BLOCKED))
        cls.rounds = ((10_000_001, 20_000), (10_020_001, 20_000))
        cls.offsets = cls.schedule.prefixes(2, cls.weights, cls.rounds)

    def test_thirteen_formats_match_canonical_stream_draws_and_batch_prefixes(self):
        self.assertEqual(len(self.weights), 13)
        totals = [0] * 13
        for r, (start, count) in enumerate(self.rounds):
            groups = self.schedule.lanes(2, self.weights, start, count)
            for lane in range(count):
                payload = json.dumps([2, 'format', start + lane], separators=(',', ':')).encode()
                point = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') * 10_000 >> 64
                for i, weight in enumerate(self.weights):
                    if point < weight:
                        break
                    point -= weight
                position = (totals[i] - self.offsets[r][i]) // 2
                self.assertEqual(groups[i][position], lane)
                totals[i] += 2
            self.assertEqual(tuple(totals), self.offsets[r + 1])
        self.assertEqual(sum(totals), 80_000)
        batches = tuple((start + n, min(count - n, 2048)) for start, count in self.rounds
                        for n in range(0, count, 2048))
        self.assertEqual(self.schedule.prefixes(2, self.weights, batches)[::10], self.offsets)

    def test_exact_segments_and_one_team_short(self):
        from gpu_engine import pool_segments
        sizes = list(metas.packed_sizes(self.offsets, bytes_per_team=384, limit=8 * GIB))
        self.assertEqual([s['segment_teams'] for s in sizes], [[n] for n in self.offsets[-1]])
        for i, total in enumerate(self.offsets[-1]):
            split = self.offsets[1][i]
            manifest = dict(segments=[dict(row_start=0, team_rows=split), dict(row_start=split, team_rows=total - split)])
            pool_segments.require_packed(manifest, self.offsets, i, context='test')
            manifest['segments'][-1]['team_rows'] -= 1
            with self.assertRaisesRegex(ValueError, 'exactly'):
                pool_segments.require_packed(manifest, self.offsets, i, context='test')

    def test_variable_segments_and_unequal_shards_cover_every_seed_once(self):
        from tools import build_pool_segments as builder
        offsets = ((0,), (200_002,), (400_004,), (600_014,))
        sizes, = metas.packed_sizes(offsets, bytes_per_team=1, limit=400_004)
        self.assertEqual(sizes, dict(segments=2, segment_teams=[400_004, 200_010], shards_per_segment=3))
        job = dict(row_start=0, seed_start=91, out='/unit', **sizes)
        cursor = 0
        for i in range(6):
            shard = builder.shard_of(job, i)
            self.assertEqual((shard['row_start'], shard['seeds'][0]), (cursor, cursor + 91))
            cursor = shard['seeds'][1] - 91
            if i == 2:
                self.assertEqual(cursor, 400_004)
        self.assertEqual(cursor, 600_014)

    def test_packed_smoke_jobs_and_recipe_agree(self):
        formats = metas.mix(metas.load(), BLOCKED)
        world = NS(simulator_compiled_tree_sha256='tree')
        package = NS(rulesets=NS(of=lambda pin, commit: world))
        modules = {'pokezero': package, 'pokezero.mixture_schedule': self.schedule}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, modules), \
                mock.patch.object(metas, '_formats', return_value=formats), contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder).resolve()
            draft = dict(trunk=dict(formats=[], sampling_seed=2, games=200_000_000,
                                    addresses=dict(team_start=20_000_000, stream_start=self.rounds[0][0])),
                         runtime=dict(showdown=dict(commit='unit', compiled_tree_sha256='tree')), specialize=None)
            path = root / 'draft.json'
            path.write_text(json.dumps(draft))
            args = [str(path), '--checkouts', str(root), '--pools', str(root), '--packed', '--smoke-games', '40000']
            self.assertEqual(metas.main(['jobs', *args, '--out', str(root / 'jobs')]), 0)
            for item, expected in zip(formats, self.offsets[-1]):
                job = json.loads((root / 'jobs' / f'{item.set_source}.json').read_bytes())
                self.assertEqual((job['row_start'], job['segment_teams'], job['shards_per_segment']), (0, [expected], 1))
                Path(job['out']).mkdir()
                Path(job['out'], 'manifest.json').write_text('{}')
            out = root / 'recipe.json'
            self.assertEqual(metas.main(['recipe', *args, '--out', str(out)]), 0)
            trunk = json.loads(out.read_bytes())['trunk']
            self.assertEqual((trunk['games'], trunk['pool_addressing'], trunk['smoke']), (40_000, 'packed', True))
            self.assertEqual([member['weight'] for member in trunk['formats']], list(self.weights))

    def test_jobs_refuse_invalid_drafts_before_pin_lookup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'draft.json'
            for formats, games, smoke, message in (([{}], 200_000_000, None, 'empty trunk.formats'),
                                                    ([], 40_000, None, 'trunk.games'),
                                                    ([], 125_000_000, None, 'trunk.games'),
                                                    ([], 200_000_000, 50_000, 'trunk.games'),
                                                    ([], 200_000_000, 100_000_000, 'trunk.games')):
                path.write_text(json.dumps(dict(trunk=dict(formats=formats, games=games))))
                with self.assertRaisesRegex(metas.MetaError, message):
                    metas.write_jobs(NS(draft=path, packed=True, smoke_games=smoke), ())

    def test_training_identity_binds_only_packed_addressing(self):
        # Load the stdlib modules under a private package without running pokezero.__init__.
        spec = importlib.util.spec_from_loader('_monthly', loader=None, is_package=True)
        package = importlib.util.module_from_spec(spec)
        package.__path__ = [str(REPO / 'src/pokezero')]
        with mock.patch.dict(sys.modules, {'_monthly': package}):
            runtime = importlib.import_module('_monthly.mixture_runtime')

        class Games:
            team_start = 10

            def __len__(self):
                return 20

        plan = NS(run_id='trunk', pool_sha256='a' * 64, iterations=[[NS(games=Games())]])
        legacy = dict(run_id='trunk', pool_sha256='a' * 64, team_rows=[10, 50])
        self.assertEqual(json.dumps(runtime.training_identity(plan)), json.dumps(legacy))
        plan.pool_addressing = 'global'
        self.assertEqual(json.dumps(runtime.training_identity(plan)), json.dumps(legacy))
        plan.pool_addressing = 'packed'
        committed = runtime.training_identity(plan)
        self.assertEqual(committed, dict(legacy, pool_addressing='packed'))
        del plan.pool_addressing
        self.assertNotEqual(runtime.training_identity(plan), committed)
        lineage = [dict(identity, declaration_identity='b' * 64) for identity in (committed, legacy)]
        self.assertEqual(runtime.check_lineage(lineage, context='unit'), lineage)
        with self.assertRaisesRegex(ValueError, 'training lineage'):
            runtime.check_lineage([dict(lineage[0], pool_addressing='global')], context='unit')

    def test_smoke_is_explicit_at_declaration_and_launch(self):
        draft = dict(trunk=dict(formats=[], games=200_000_000))
        for games in (40_000, 60_000, 80_000, 100_000):
            trunk = metas.draft_options(draft, packed=True, smoke_games=games)['trunk']
            self.assertEqual(trunk, dict(formats=[], games=games, smoke=True, pool_addressing='packed'))
        self.assertEqual(metas.draft_options(draft, packed=False, smoke_games=None), draft)
        for smoke in (True, False):
            self.schedule.check_launch(smoke, smoke)
            with self.assertRaisesRegex(ValueError, '--smoke'):
                self.schedule.check_launch(smoke, not smoke)


class HygieneTests(unittest.TestCase):
    def test_the_tool_needs_only_the_standard_library(self):
        imported = set()
        for node in ast.parse(TOOL.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name.partition('.')[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.partition('.')[0])
        imported.remove('gen3_generator_items_table')
        if hasattr(sys, 'stdlib_module_names'):
            self.assertLessEqual(imported, sys.stdlib_module_names)
        else:  # Python 3.9
            self.assertEqual(imported, {'__future__', 'argparse', 'dataclasses', 'hashlib', 'json', 'math',
                                        'os', 'pathlib', 're', 'subprocess', 'sys'})

    def test_values_shared_with_heavier_modules_are_theirs(self):
        self.assertEqual(metas.CHAMPION, literal('src/pokezero/mechanics_revision.py', '_CHAMPION_REVISION'))
        self.assertEqual(metas.WEIGHT_TOTAL, literal('tools/build_multimeta_plan.py', 'WEIGHT_TOTAL'))
        self.assertEqual(metas.TEAMS_PER_ROUND, 2 * literal('src/pokezero/v5_phasec.py', 'CAMPAIGN_GAMES_PER_ROUND'))
        for name in ('GENERATOR', 'SETS'):
            self.assertEqual(getattr(metas, name), literal('src/pokezero/search_tables.py', name))

    def test_no_file_names_a_person_host_or_private_path(self):
        private = re.compile(r'/(Users|home|root|mnt|scratch)/|[\w.]+@[\w-]+\.\w|https?://|\b\d{1,3}(\.\d{1,3}){3}\b')
        for path in (TOOL, metas.MANIFEST):
            self.assertIsNone(private.search(path.read_text(encoding='utf-8')), path.name)

    def test_the_command_reports_a_refusal_and_exits_2(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(metas.main(['check']), 0)
            self.assertEqual(metas.main(['register', '2026-04', '--checkouts', 'c', '--mechanics-root', 'm', '--out', 'o']), 2)
        self.assertEqual(len(out.getvalue().splitlines()), 15)
        self.assertIn('REFUSED: MetaError: gen3rb-2026-04', err.getvalue())


if __name__ == '__main__':
    unittest.main()
