"""Snapshot pools, segmented pools of a 200M cross-meta run, and evaluation of its checkpoints.

CPU only. Other months are the synthetic records of test_set_source_lineages_and_builder, and the pools hold a few teams of
one ported member. The Showdown generator, the gender policy program and the device kernels are stand-ins, except in
``RealCheckoutTests``, which needs Node and the built 24c80eef checkout and is skipped without them.
"""
import ast
import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from typing import NamedTuple
import unittest
from unittest import mock

import numpy as np

from pokezero import mixture_runtime, rulesets, set_source, set_source_mixture as mixtures, shared_gen3_vocab as shared_vocab
from pokezero import v5_worker
from gpu_engine import mechanics_guard, mixture_evaluation as evaluation, pool_segments, ported, source_provenance, team_pool
from gpu_engine import v2_pool_assembly
import test_set_source_lineages_and_builder as lineages
import test_v5_phasec as phasec_tests

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax = None

DEC, REVISION, TREE = lineages.DEC, lineages.REVISION, lineages.TREE
JUNE, SEPTEMBER, JANUARY, FORMATS = lineages.JUNE, lineages.SEPTEMBER, lineages.JANUARY, lineages.FORMATS
MILLION = lineages.MILLION
builder, job_tool = lineages.builder, lineages.tool('build_pool_segments')
REAL_ROOT = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF', '').strip()
MEMBER = dict(species=['pikachu'], types=['electric', 'fighting'], items=['lightball', 'berryjuice'], abilities=['static'],
              moves=['quickattack', 'surf', 'thunderbolt', 'thunderwave', 'unitmove'])   # the last is on no ported list


def level_of(seed):
    return 1 + seed % 100


def stream(teams, seed_start, *, item='lightball', move='surf', **header):
    """A generator stream of ``teams`` teams; a team's levels show which seed drew it."""
    referenced = ported.load().referenced_ids()
    vocabulary = {key: ['_none', *sorted((set(referenced[key]) | set(MEMBER[key])) - {'_none'})] for key in ported.VOCABULARY_KEYS}
    vocabulary['natures'] = ['_none', 'serious']
    row = {key: {name: index for index, name in enumerate(names)} for key, names in vocabulary.items()}
    generator = set_source.set_generator(DEC)
    head = dict(dict(kind='header', schema='pokezero.gpu-team-stream.v1', team_count=teams, seed_start=seed_start,
                     format=generator['format'], seed_domain=generator['seed_domain'], source_commit_label=REVISION,
                     compiled_tree=dict(sha256=TREE), vocabulary=vocabulary), **header)
    member = dict(species=row['species']['pikachu'], types=[row['types']['electric'], 0], stats=[200] * 6,
                  moves=[row['moves'][name] for name in ('quickattack', move, 'thunderbolt', 'thunderwave')], pp=[8] * 4,
                  item=row['items'][item], ability=row['abilities']['static'], nature=1, ivs=[31] * 6, evs=[84] * 6,
                  hidden_power_type=row['types']['fighting'], hidden_power_power=70)
    rows = [dict(kind='team', index=index, seed=seed_start + index, members=[dict(member, level=level_of(seed_start + index))] * 6)
            for index in range(teams)]
    return [head, *rows, dict(kind='terminal', team_count=teams)]


def draw(out, teams, seed_start, *, source=DEC, tree=TREE, **options):
    """``team_pool.generate_snapshot`` with only the checkouts and the Node program replaced."""
    with tempfile.TemporaryDirectory() as scratch:
        records = Path(scratch) / 'stream'
        records.write_text(''.join(json.dumps(record) + '\n' for record in stream(teams, seed_start, **options)))
        command = [sys.executable, '-c', 'import sys; sys.stdout.write(open(sys.argv[1]).read())', str(records)]
        return team_pool.write_stream(command, Path(out), teams=teams, seed_start=seed_start,
                                      finish=lambda arrays, header: team_pool.bind_snapshot(
                                          arrays, header, set_source=source, compiled_tree_sha256=tree, context='unit'))


def fake_policy(pool, showdown, out):
    data = json.dumps(dict(provenance=dict(pool_sha256=pool['sha256']), rule='unit'), sort_keys=True).encode()
    Path(out).write_bytes(data)
    return dict(path=str(out), sha256=hashlib.sha256(data).hexdigest())


def bind(path, value):
    data = value if type(value) is bytes else json.dumps(value).encode()
    Path(path).write_bytes(data)
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest())


class Games(NamedTuple):
    """The part of a compact plan's game roster that segments read."""
    team_start: int
    count: int

    def __len__(self):
        return self.count


def batch(team_start, games):
    return NS(games=Games(team_start, games))


class SnapshotPoolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.enterContext(lineages.registered(JUNE, SEPTEMBER))

    def test_the_header_names_the_month_and_the_mechanics_and_the_plan_builder_takes_it(self):
        result = draw(self.root / 'june.npz', 3, 700, source=JUNE)
        self.assertEqual((result['teams'], result['seed_start'], result['sha256']),
                         (3, 700, hashlib.sha256((self.root / 'june.npz').read_bytes()).hexdigest()))
        pool = builder.read_pool(self.root / 'june.npz')
        generator = set_source.set_generator(JUNE)
        self.assertEqual((pool.header[set_source.BANK_KEY], pool.header[set_source.BANK_SHA_KEY]),
                         (generator, set_source.set_generator_sha256(generator)))
        self.assertNotEqual(generator['showdown_commit'], REVISION)
        self.assertEqual((pool.header['source_commit_label'], pool.header['compiled_tree']['sha256']), (REVISION, TREE))
        showdown = dict(compiled_tree_sha256=TREE)
        builder.check_pools([dict(format_id=FORMATS[JUNE], set_source=JUNE)], [pool], 3, showdown, 'unit')
        with self.assertRaisesRegex(ValueError, 'drawn by generator'):
            builder.check_pools([dict(format_id=FORMATS[SEPTEMBER], set_source=SEPTEMBER)], [pool], 3, showdown, 'unit')
        with np.load(self.root / 'june.npz') as archive:
            self.assertEqual(archive['seeds'].tolist(), [700, 701, 702])
            self.assertEqual(archive['level'][:, 0].tolist(), [level_of(seed) for seed in (700, 701, 702)])

    def test_a_stream_that_is_not_the_months_is_refused_and_nothing_is_written(self):
        other = set_source.set_generator(SEPTEMBER)
        cases = ((dict(compiled_tree=dict(sha256='0' * 64)), 'verified mechanics build'),
                 (dict(source_commit_label='b' * 40), 'b' * 40),
                 (dict(seed_domain='other'), 'seed domain'), (dict(format='gen4randombattle'), 'seed domain or format'),
                 ({set_source.BANK_KEY: other}, 'already names a generator'),
                 (dict(item='berryjuice'), 'Berry Juice'))
        for options, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                draw(self.root / 'refused.npz', 2, 0, source=JUNE, **options)
        with self.assertRaises(mechanics_guard.UnportedMechanics):
            draw(self.root / 'refused.npz', 2, 0, source=JUNE, move='unitmove')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_unregistered_months_and_bad_requests_are_refused_before_any_checkout_is_read(self):
        def generate(**changes):
            team_pool.generate_snapshot(self.root / 'pool.npz', **dict(dict(
                set_source=JUNE, snapshot_root='/unit/none', showdown=dict(commit=REVISION), teams=2, seed_start=0), **changes))
        with self.assertRaisesRegex(ValueError, 'no declarable lineage'):
            generate(set_source='sets-00000000')
        for changes in (dict(teams=0), dict(seed_start=-1), dict(seed_start=2**32 - 1)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, '32-bit seed range'):
                generate(**changes)
        (self.root / 'pool.npz').write_bytes(b'kept')
        with self.assertRaises(FileExistsError):
            generate()
        self.assertEqual((self.root / 'pool.npz').read_bytes(), b'kept')


class SegmentFileTests(unittest.TestCase):
    """Three segments of eight teams at rows 20..44, seeds 1000..1024, written by the command in shards of four."""

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name).resolve()
        cls.job = dict(schema=job_tool.SCHEMA, set_source=DEC, snapshot_root='/unit/snapshot',
                       showdown=dict(root='/unit/showdown', commit=REVISION, compiled_tree_sha256=TREE, node=None),
                       row_start=20, seed_start=1000, segments=3, segment_teams=8, shards_per_segment=2, out=str(cls.root / 'out'))
        (cls.root / 'job.json').write_text(json.dumps(cls.job))
        cls.early = cls.command('segment', '0')
        cls.codes = [cls.command('shard', str(index)) for index in (5, 0, 3, 1, 4, 2)]   # any order
        cls.codes += [cls.command('segment', str(index)) for index in range(3)] + [cls.command('manifest')]
        cls.reference = dict(path=str(cls.root / 'out' / 'manifest.json'),
                             sha256=hashlib.sha256((cls.root / 'out' / 'manifest.json').read_bytes()).hexdigest())
        cls.manifest = json.loads((cls.root / 'out' / 'manifest.json').read_bytes())

    @classmethod
    def command(cls, *step):
        def generate(out, *, set_source, snapshot_root, showdown, teams, seed_start):
            return draw(out, teams, seed_start, source=set_source)
        with mock.patch.object(team_pool, 'generate_snapshot', generate), \
                mock.patch.object(v2_pool_assembly, 'generate_gender_policy', fake_policy), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return job_tool.main([str(cls.root / 'job.json'), *step])

    def changed(self, edit):
        manifest = copy.deepcopy(self.manifest)
        edit(manifest)
        return manifest

    def prepared(self):
        """What a segment load reads of the admitted ``Prepared``; its admission is replaced where this is used."""
        header = v2_pool_assembly.pool_metadata(self.manifest['anchor']['path'])
        return NS(pool_sha256=self.manifest['anchor']['sha256'], metadata_json=json.dumps(header, sort_keys=True))

    def test_the_command_writes_contiguous_segments_and_never_overwrites(self):
        self.assertEqual((self.early, self.codes), (2, [0] * 10))
        self.assertEqual([(s['row_start'], s['team_rows'], s['seed_start']) for s in self.manifest['segments']],
                         [(20, 8, 1000), (28, 8, 1008), (36, 8, 1016)])
        for step in (('shard', '0'), ('segment', '0'), ('manifest',), ('shard', '6'), ('segment', '3')):
            with self.subTest(step=step):
                self.assertEqual(self.command(*step), 2)
        self.assertEqual(hashlib.sha256(Path(self.reference['path']).read_bytes()).hexdigest(), self.reference['sha256'])
        for index, segment in enumerate(self.manifest['segments']):
            with np.load(segment['pool']['path']) as archive:
                self.assertEqual(archive['seeds'].tolist(), list(range(1000 + 8 * index, 1008 + 8 * index)))

    def test_zero_draws_generate_only_a_preparation_anchor(self):
        out = self.root / 'anchor-only'
        out.mkdir()
        job = job_tool.check_job(dict(self.job, out=str(out), row_start=0, segments=0, segment_teams=[],
                                      shards_per_segment=1))
        with mock.patch.object(team_pool, 'generate_snapshot',
                               side_effect=lambda path, **kw: draw(path, kw['teams'], kw['seed_start'])):
            record = job_tool.join_manifest(job)
        manifest = pool_segments.check_manifest(json.loads(Path(record['path']).read_bytes()), context='test')
        self.assertEqual(manifest['segments'], [])
        self.assertEqual(pool_segments.require_memory([manifest], context='test'), 0)
        self.assertEqual(pool_segments.training_seeds(manifest, 'packed', 0, 40000), [])
        pool_segments.require_packed(manifest, ((0,), (0,)), 0, context='test')
        with self.assertRaisesRegex(ValueError, 'exactly'):
            pool_segments.require_packed(manifest, ((0,), (2,)), 0, context='test')

    def test_a_job_states_a_registered_source_on_its_own_simulator(self):
        for changes, message in ((dict(segment_teams=9), 'multiple'), (dict(segments=0), 'positive'), (dict(row_start=-1), 'nonnegative'),
                                 (dict(seed_start=2**32 - 1), '32-bit'), (dict(out='relative'), 'absolute'),
                                 (dict(schema='other'), 'schema'), (dict(set_source='sets-00000000'), 'no declarable lineage'),
                                 (dict(showdown=dict(self.job['showdown'], compiled_tree_sha256='0' * 64)), 'simulator tree')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                job_tool.check_job(dict(self.job, **changes))

    def test_gaps_overlaps_and_repeats_are_refused(self):
        def segment(index, **values):
            return lambda manifest: manifest['segments'][index].update(values)
        first = self.manifest['segments'][0]
        cases = ((segment(1, row_start=29), 'gap or overlap'), (segment(1, row_start=27), 'gap or overlap'),
                 (segment(2, seed_start=1007), 'same team seeds'), (segment(2, seed_start=2**32 - 1), 'outside 32 bits'),
                 (segment(2, pool=first['pool']), 'named twice'), (segment(2, gender_policy=first['gender_policy']), 'named twice'),
                 (segment(0, team_rows=0), 'nonnegative ints'), (segment(0, note=1), "unexpected \\['note'\\]"),
                 (lambda manifest: manifest.update(segments=[]), 'at least one'),
                 (lambda manifest: manifest.update(schema='other'), 'schema'),
                 (lambda manifest: manifest.update(set_generator_sha256='0' * 64), 'not drawn by the generator'),
                 (lambda manifest: manifest.update(static_metadata_sha256='short'), 'three digests'))
        pool_segments.check_manifest(self.manifest, context='unit')
        for edit, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                pool_segments.check_manifest(self.changed(edit), context='unit')

    def test_rows_name_one_segment_and_their_seeds(self):
        at = lambda start, stop: pool_segments.segment_at(self.manifest, start, stop, context='unit')
        self.assertEqual([at(row, row + 1) for row in range(20, 44)], [0] * 8 + [1] * 8 + [2] * 8)
        for start, stop, message in ((19, 20, 'no segment'), (44, 45, 'no segment'), (26, 30, 'cross the end'), (28, 28, 'cross')):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, message):
                at(start, stop)
        self.assertEqual(pool_segments.seeds_of_rows(self.manifest, 26, 38), [(1006, 1008), (1008, 1016), (1016, 1018)])
        self.assertEqual(pool_segments.seeds_of_rows(self.manifest, 0, 20), [])

    def test_the_files_are_read_back_and_a_changed_one_is_refused(self):
        pool_segments.verify_files(self.manifest, context='unit')
        path = Path(self.manifest['segments'][1]['pool']['path'])
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, 'segment 1: the pool digest or size differs'):
            pool_segments.verify_files(self.manifest, context='unit')
        path.write_bytes(original)
        shifted = self.changed(lambda manifest: manifest['segments'][2].update(seed_start=2000))
        with self.assertRaisesRegex(ValueError, 'other teams than its segment states'):
            pool_segments.verify_files(shifted, context='unit')
        anchored = self.changed(lambda manifest: manifest.update(static_metadata_sha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'static pool metadata'):
            pool_segments.verify_files(anchored, context='unit')
        genders = self.changed(lambda manifest: manifest.update(gender_semantics_sha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'gender assignment policy'):
            pool_segments.verify_files(genders, context='unit')

    def test_a_loaded_team_costs_the_stated_bytes(self):
        pool = source_provenance.load_constructor_pool(self.manifest['segments'][0]['pool']['path'])
        self.assertEqual(sum(array.nbytes for array in pool.arrays.values()), 8 * pool_segments.RESIDENT_BYTES_PER_TEAM)
        big = self.changed(lambda manifest: manifest['segments'][2].update(team_rows=10 * MILLION))
        self.assertEqual(pool_segments.require_memory([big, big], context='unit'), 2 * 10 * MILLION * 384)
        with self.assertRaisesRegex(ValueError, 'above the 8 GiB limit'):
            pool_segments.require_memory([big] * 3, context='unit')

    def test_distinct_members_are_the_pools_members(self):
        random = np.random.default_rng(5)
        pool = dict(species=random.integers(1, 3, (400, 6)), types=random.integers(0, 2, (400, 6, 2)),
                    moves=random.integers(0, 3, (400, 6, 4)), item=random.integers(0, 2, (400, 6)),
                    ability=random.integers(1, 3, (400, 6)))

        def members(arrays):
            return {(species, *types, item, ability, *sorted(moves)) for species, types, moves, item, ability in zip(
                arrays['species'].reshape(-1).tolist(), arrays['types'].reshape(-1, 2).tolist(),
                arrays['moves'].reshape(-1, 4).tolist(), arrays['item'].reshape(-1).tolist(), arrays['ability'].reshape(-1).tolist())}
        for chunk in (7, 1 << 18):
            small = pool_segments.distinct_members(pool, chunk=chunk)
            self.assertEqual(members(small), members(pool))
            self.assertEqual(len(small['species']), len(members(pool)))
        with self.assertRaisesRegex(ValueError, 'packed range'):
            pool_segments.distinct_members(dict(pool, species=pool['species'] + 2**16))

    @unittest.skipIf(jax is None, 'JAX required')
    def test_a_segment_loads_only_beside_its_own_anchor(self):
        with self.assertRaisesRegex(ValueError, 'exact admitted'):   # the real admission check
            pool_segments.load(self.prepared(), self.manifest, 0, context='unit')
        with mock.patch.object(mechanics_guard, 'require_admitted_prepared'):
            pool, policy = pool_segments.load(self.prepared(), self.manifest, 1, context='unit')
            self.assertEqual(pool.arrays['level'][:, 0].tolist(), [level_of(seed) for seed in range(1008, 1016)])
            self.assertEqual(policy['provenance']['pool_sha256'], self.manifest['segments'][1]['pool']['sha256'])
            other = self.prepared()
            other.pool_sha256 = '0' * 64
            with self.assertRaisesRegex(ValueError, 'another anchor pool'):
                pool_segments.load(other, self.manifest, 0, context='unit')
            swapped = self.changed(lambda manifest: manifest['segments'][0]['pool'].update(
                path=manifest['segments'][1]['pool']['path']))
            with self.assertRaisesRegex(ValueError, 'pool digest differs'):
                pool_segments.load(self.prepared(), swapped, 0, context='unit')

    @unittest.skipIf(jax is None, 'JAX required')
    def test_a_run_crosses_segments_and_a_resumed_run_deals_the_same_teams(self):
        from gpu_engine import mixture_collection, v5_device_rollout as rollout
        batches = [batch(start, 2) for start in range(20, 44, 4)]
        loads, dealt = [], []
        load = pool_segments.load

        def construct(backend, round_batch):   # the rows as RuntimeBackend._construct indexes them
            rows = np.arange(round_batch.games.team_start, round_batch.games.team_start + 4) - backend.material_address[1]
            dealt.append((backend.pool.arrays['level'][rows, 0].tolist(), backend.gender_policy['provenance']['pool_sha256'],
                          backend.material_address))
            truth = rollout.ConstructorTruth(None, jnp.zeros((1, 1), jnp.int32), None)
            return rollout.Carry(*(None,) * len(rollout.Carry._fields))._replace(truth=truth)

        def backend():
            result = mixture_collection.FormatBackend.__new__(mixture_collection.FormatBackend)
            result.device, result.segments, result.prepared = NS(format_id='unit'), self.manifest, self.prepared()
            result.species_rows = jnp.array([0, -1], jnp.int32)
            result.progress = lambda event, **fields: loads.append((event, fields['segment']))
            return result

        def play(runner, some):
            dealt.clear()
            for one in some:
                runner._construct(one)
            return list(dealt)

        def checked_load(*arguments, **options):
            self.assertIsNone(running.pool)   # the old segment is let go before the next is read
            return load(*arguments, **options)
        with mock.patch.object(mixture_collection.RuntimeBackend, '_construct', construct), \
                mock.patch.object(mechanics_guard, 'require_admitted_prepared'), \
                mock.patch.object(pool_segments, 'load', checked_load):
            running = backend()
            whole = play(running, batches)
            self.assertEqual([levels for levels, *_ in whole],
                             [[level_of(980 + row) for row in range(start, start + 4)] for start in range(20, 44, 4)])
            self.assertEqual(loads, [('MIXTURE_POOL_SEGMENT', index) for index in range(3)])   # each file once
            self.assertEqual([address for *_, address in whole[::2]],
                             [(s['pool']['sha256'], s['row_start']) for s in self.manifest['segments']])
            for done in range(1, len(batches)):
                with self.subTest(resumed_after=done):
                    running = backend()
                    self.assertEqual(play(running, batches[done:]), whole[done:])
            for start, message in ((26, 'cross the end'), (44, 'no segment')):
                running = backend()
                with self.subTest(start=start), self.assertRaisesRegex(ValueError, message):
                    running._construct(batch(start, 2))
                self.assertIsNone(running.loaded)


def month_manifest(root, name, spans, *, label=''):
    """A manifest record of ``spans`` [(first row, teams)] with small stand-in files; seeds follow the rows."""
    generator, segments, seed = set_source.set_generator(name), [], 0
    for index, (row, teams) in enumerate(spans):
        stem = root / f'{name}{label}-{index}'
        payload = f'teams of {stem.name}'.encode()
        segments.append(dict(row_start=row, team_rows=teams, seed_start=seed, pool=bind(f'{stem}.npz', payload),
                             pool_bytes=len(payload), gender_policy=bind(f'{stem}.gender.json', dict(unit=stem.name))))
        seed += teams
    return bind(root / f'{name}{label}-manifest.json', dict(
        schema=pool_segments.SCHEMA, set_source=name, set_generator_sha256=set_source.set_generator_sha256(generator),
        compiled_tree_sha256=TREE, static_metadata_sha256='d' * 64, gender_semantics_sha256='e' * 64,
        anchor=bind(root / f'{name}{label}-anchor.npz', f'anchor of {name}{label}'.encode()), segments=segments))


def spans(first, teams, count):
    return [(first + index * teams, teams) for index in range(count)]


class PackedSmokeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.enterContext(lineages.registered(JUNE, SEPTEMBER, JANUARY))
        self.recipe = lineages.recipe(self.root)
        self.recipe['specialize'] = None
        self.trunk = self.recipe['trunk']
        self.trunk.update(games=40_000, smoke=True, pool_addressing='packed')
        self.profile = phasec_tests.profile()
        self.shared = lineages.shared_vocabulary(FORMATS[JUNE], FORMATS[SEPTEMBER])
        self.mixture = builder.trunk_mixture(self.trunk, self.shared)
        first = self.trunk['addresses']['stream_start']
        self.groups = self.mixture.lanes(range(first, first + 40_000))
        for member, lanes in zip(self.trunk['formats'], self.groups):
            del member['constructor_pool'], member['gender_policy']
            split = 2 * sum(lane < 20_000 for lane in lanes)
            member['pool_segments'] = month_manifest(self.root, member['set_source'],
                                                     [(0, split), (split, 2 * len(lanes) - split)])

    def build(self):
        return builder.build(self.recipe, self.profile, self.shared, files_of=lambda *a, **kw: None)

    @unittest.skipIf(jax is None, 'JAX required')
    def test_evaluation_refuses_a_declaration_stripped_of_packed_addressing(self):
        from gpu_engine import mixture_actor
        runs = self.build()
        launch = builder.write(self.recipe, runs, self.profile, self.shared, self.root / 'plan')['trunk']
        spec = dict(declaration=launch['declaration'], runtime=launch['runtime'], plan_arm='B0',
                    archive=dict(path='/unit/actor.npz', sha256='a' * 64), checkpoint_sha256='b' * 64,
                    conditioning_id=FORMATS[JUNE], ancestors=[])
        target = rulesets.get('gen3rb-2025-06')
        committed = mixture_runtime.training_identity(runs['trunk'][0])
        metadata = dict(training_identity=committed, trained_from=[])
        with mock.patch.object(mixture_actor, 'load', return_value=('weights', None, metadata)) as load:
            evaluation.load_side(spec, target, role='candidate')
            declaration = json.loads(Path(spec['declaration']['path']).read_bytes())
            self.assertEqual(declaration.pop('pool_addressing'), 'packed')
            spec['declaration'] = bind(self.root / 'stripped.json', declaration)
            with self.assertRaisesRegex(evaluation.MixtureEvaluationError, 'pool addressing'):
                evaluation.load_side(spec, target, role='candidate')
            stripped = mixture_runtime.training_identity(load.call_args.kwargs['plan'])
            self.assertEqual(committed, dict(stripped, pool_addressing='packed'))
            self.assertNotIn('pool_addressing', stripped)

    def test_block_recipe_plan_worker_and_shards_agree(self):
        from gpu_engine import v2_fused
        from pokezero.v2_distributed import shard_bounds
        metas = lineages.tool('monthly_metas')
        self.trunk.update(formats=[])
        self.trunk['addresses']['stream_start'] = 10 * MILLION
        draft, recipe = self.root / 'draft.json', self.root / 'recipe.json'
        draft.write_text(json.dumps(self.recipe))
        formats = []
        for pin in (JUNE, SEPTEMBER):
            directory = self.root / pin
            directory.mkdir()
            record = month_manifest(directory, pin, [(0, 20000), (20000, 20000)])
            shutil.copyfile(record['path'], directory / 'manifest.json')
            formats.append(NS(format_id=FORMATS[pin], set_source=pin, months=(pin,), weight=1))
        with mock.patch.object(metas, '_formats', return_value=formats), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(metas.main(['recipe', str(draft), '--out', str(recipe), '--pools', str(self.root),
                                         '--checkouts', str(self.root), '--packed', '--format-block-games', '5000']), 0)
        self.recipe = json.loads(recipe.read_bytes())
        runs = self.build()
        plan = runs['trunk'][0]
        launch = builder.write(self.recipe, runs, self.profile, self.shared, self.root / 'plan')['trunk']
        declaration = json.loads(Path(launch['declaration']['path']).read_bytes())
        runtime = json.loads(Path(launch['runtime']['path']).read_bytes())
        self.assertEqual(declaration[mixtures.KEY]['block_games'], 5000)
        self.assertEqual(declaration['row_permutation_seed'], 1582026)
        self.assertEqual(v5_worker._load_mixture_inputs(declaration, runtime, 'B0', launch['declaration']['sha256'],
                                                       material=None).plan, plan)
        for rank in range(4):
            streams = list(v2_fused._round_streams(plan, 1, shard_bounds(20000, rank, 4)))
            start = 10 * MILLION + 20000 + rank * 5000
            self.assertEqual(streams, list(range(start, start + 5000)))
            self.assertEqual({plan.set_source_mixture.assign(i).index for i in streams}, {rank % 2})
        self.recipe['trunk']['format_team_counts'][FORMATS[JUNE]] += 2
        with self.assertRaisesRegex(ValueError, 'format_team_counts'):
            self.build()

    def test_short_plan_round_trip_and_refusals(self):
        from gpu_engine import v2_fused
        runs = self.build()
        plan = runs['trunk'][0]
        launch = builder.write(self.recipe, runs, self.profile, self.shared, self.root / 'plan')['trunk']
        self.assertEqual((launch['smoke'], launch['pool_addressing'], plan.game_offsets), (True, 'packed', (0, 20000, 40000)))
        self.assertIn('--smoke', launch['argv'])
        declaration = json.loads(Path(launch['declaration']['path']).read_bytes())
        runtime = json.loads(Path(launch['runtime']['path']).read_bytes())
        inputs = v5_worker._load_mixture_inputs(declaration, runtime, 'B0', launch['declaration']['sha256'], material=None)
        self.assertEqual(inputs.plan, plan)
        with self.assertRaisesRegex(ValueError, 'trains on'):
            evaluation._run_unchecked(inputs, NS(set_source=JUNE), (0, 1))
        args = v2_fused.parse_args([a for a in launch['argv'] if a != '--smoke'])
        with mock.patch.object(v5_worker, '_probe'), self.assertRaisesRegex(ValueError, '--smoke'):
            v2_fused.prepare(args)
        del declaration['smoke']
        with self.assertRaisesRegex(ValueError, 'supported horizon'):
            v5_worker._declared_plan(declaration, self.profile, 'B0', self.shared.category)
        self.trunk['smoke'] = False
        with self.assertRaisesRegex(ValueError, 'stable trunk'):
            self.build()
        self.trunk.update(smoke=True, games=100_000_000)
        with self.assertRaisesRegex(ValueError, 'smoke'):
            self.build()
        self.trunk.update(games=40_000)
        self.trunk['formats'][0]['pool_segments'] = month_manifest(
            self.root, JUNE, [(0, 2 * len(self.groups[0]) - 1)], label='-short')
        with self.assertRaisesRegex(ValueError, 'exactly'):
            self.build()

    @unittest.skipIf(jax is None, 'JAX required')
    def test_packed_and_global_play_identical_teams_across_rank_slices_and_resume(self):
        self.assert_packed_matches_global()

    @unittest.skipIf(jax is None, 'JAX required')
    def test_block_packed_and_global_agree_across_rank_slices_and_resume(self):
        self.trunk.update(block_games=5000, row_permutation_seed=1582026)
        self.trunk['addresses']['stream_start'] = 10 * MILLION
        for member in self.trunk['formats']:
            member['weight'] = 1
            member['pool_segments'] = month_manifest(self.root, member['set_source'],
                                                     [(0, 20000), (20000, 20000)], label='-blocks')
        self.mixture = builder.trunk_mixture(self.trunk, self.shared)
        self.groups = self.mixture.lanes(range(10 * MILLION, 10 * MILLION + 40000))
        self.assert_packed_matches_global()

    def assert_packed_matches_global(self):
        from gpu_engine import mixture_collection as collection, v5_device_rollout as rollout
        from dataclasses import replace
        class Observation(NamedTuple):
            belief: object = None
        plan = self.build()['trunk'][0]
        first = plan.iterations[0][0].games.team_start
        manifests = mixture_runtime.segment_manifests(self.trunk['formats'], compiled_tree_sha256=TREE)
        truth = rollout.ConstructorTruth(None, jnp.zeros((1, 1), jnp.int32), None)
        carry = rollout.Carry(*(None,) * len(rollout.Carry._fields))._replace(truth=truth)
        dense = np.arange(80_000).reshape(40_000, 2)
        played = np.full_like(dense, -1)

        def construct(backend, batch, *, team_indices=None):
            if team_indices is None:
                team_indices = np.asarray([g.team_indices for g in batch.games])
            local = team_indices - backend.material_address[1]
            self.assertEqual(local.shape, (len(batch.games), 2))
            self.assertTrue(np.all(local >= 0))
            backend.roster = backend.pool[local]
            return carry

        def load(prepared, manifest, index, **kw):
            segment = manifest['segments'][index]
            start = segment['row_start'] - manifest['segments'][0]['row_start']
            return manifest['data'][start:start + segment['team_rows']], {}

        def initialize(result, device, shared):
            result.device, result.prepared, result.segments = device, None, device.segments
            result.labels = None
            result.species_rows = jnp.array([0, -1], jnp.int32)

        def collector(packed):
            devices = {}
            for i, item in enumerate(self.mixture.formats):
                data = (dense + i * 80_000)
                manifest = (dict(manifests[i], data=data[list(self.groups[i])].ravel()) if packed else
                            dict(segments=[dict(row_start=first, team_rows=80_000, pool=dict(sha256='unit'))],
                                 data=data.ravel()))
                devices[item.format_id] = NS(format_id=item.format_id, set_source=item.set_source, segments=manifest,
                    prepared=NS(engine_tables=None, observation_tables=Observation()))
            router = NS(mixture=self.mixture, for_format=devices.__getitem__)
            return collection.MixtureCollector(replace(plan, pool_addressing='packed' if packed else 'global'),
                                               self.shared, router, lanes=4)

        with mock.patch.object(collection.RuntimeBackend, '_construct', construct), \
                mock.patch.object(collection.FormatBackend, 'check_plan'), \
                mock.patch.object(collection.FormatBackend, '__init__', initialize), \
                mock.patch.object(pool_segments, 'load', load):
            for r in (1, 0):   # cold resume directly into the second file
                global_run, packed_run = collector(False), collector(True)
                for batch in plan.iterations[r]:
                    begin = batch.games.first_ordinal
                    for i, item in enumerate(self.mixture.formats):
                        a, b = (run.backends[item.format_id] for run in (global_run, packed_run))
                        a._construct(batch)
                        b._construct(batch)
                        active = np.array([self.mixture.assign(g.stream_id).index == i for g in batch.games])
                        for rank in range(4):
                            lo = r * 20_000 + rank * 5000
                            lanes = np.flatnonzero(active)
                            lanes = lanes[(begin + lanes >= lo) & (begin + lanes < lo + 5000)]
                            np.testing.assert_array_equal(a.roster[lanes], b.roster[lanes])
                            played[begin + lanes] = b.roster[lanes]
        self.assertTrue(np.all(played >= 0))
        self.assertEqual(len(np.unique(played)), 80_000)


class SegmentedPlanTests(unittest.TestCase):
    """The 200M trunk and its January fork over segments, written once; then its checkpoints under a declared rule set."""

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name).resolve()
        cls.enterClassContext(lineages.registered(JUNE, SEPTEMBER, JANUARY))
        cls.recipe = lineages.recipe(cls.root)
        if getattr(cls, 'version', None) == 3:
            cls.recipe['schema'] = builder.LAW_SCHEMA
            cls.recipe['options']['set_posterior_law'] = 3
        cls.trunk_spans = spans(20 * MILLION, 10 * MILLION, 40)
        cls.manifests = {name: month_manifest(cls.root, name, cls.trunk_spans) for name in (JUNE, SEPTEMBER)}
        cls.manifests[JANUARY] = month_manifest(cls.root, JANUARY, spans(0, 8 * MILLION, 2))
        for member in (*cls.recipe['trunk']['formats'], cls.recipe['specialize']['format']):
            del member['constructor_pool'], member['gender_policy']
            member['pool_segments'] = cls.manifests[member['set_source']]
        cls.profile, cls.shared = phasec_tests.profile(), lineages.shared_vocabulary(FORMATS[JUNE], FORMATS[SEPTEMBER])
        cls.read_back = []
        cls.runs = builder.build(cls.recipe, cls.profile, cls.shared, pool_of=None,
                                 files_of=lambda manifest, *, context: cls.read_back.append(manifest['set_source']))
        cls.trunk, cls.child = (cls.runs[name][0] for name in ('trunk', 'specialize'))
        cls.launches = builder.write(cls.recipe, cls.runs, cls.profile, cls.shared, cls.root / 'plan')

    def inputs(self, name, **options):
        launch = self.launches[name]
        declaration, runtime = (json.loads(Path(launch[key]['path']).read_bytes()) for key in ('declaration', 'runtime'))
        return v5_worker._load_mixture_inputs(declaration, runtime, 'B0', launch['declaration']['sha256'],
                                              **dict(dict(material=None), **options))

    def test_the_200m_plan_is_built_and_the_worker_reads_it_back(self):
        self.assertEqual(self.read_back, [JUNE, SEPTEMBER, JANUARY])
        self.assertEqual(self.trunk.pool_sha256, mixture_runtime.segment_binding(
            [(FORMATS[name], self.manifests[name]['sha256']) for name in (JUNE, SEPTEMBER)]))
        self.assertIsNotNone(self.launches['trunk']['argv'])
        inputs = self.inputs('trunk')
        self.assertEqual((inputs.plan, inputs.gender_policy), (self.trunk, {}))
        with self.assertRaisesRegex(ValueError, 'pool_segments manifest per format'):
            self.inputs('trunk', material='/unit/material')

    def test_monthly_packed_child_launch_and_worker_readback(self):
        from pokezero import opponent_pool, v5_run
        from tools import monthly_metas
        draft = copy.deepcopy(self.recipe)
        child = draft['specialize']
        child.pop('format')
        child['addresses']['stream_start'] = 180_000
        child['parent']['checkpoint_sha256'] = 'a' * 64
        frozen = tuple(opponent_pool.FrozenOutsider(f'actor-{i}', f'{i:064x}', f'{i+10:064x}',
                                                   v5_run._sha(self.trunk.model.metadata())) for i in range(8))
        pool = opponent_pool.OpponentPool(opponent_pool.DIVERSE_32_8R_16A_8F, frozen)
        child.update(unknown_per_10000=1500, live_per_10000=0, historical_anchor_slots=0, historical_window=32,
                     historical_fraction=.75, opponent_pool=pool.metadata(), frozen_outsiders='/unit/outsiders',
                     formats=[dict(format_id=FORMATS[JANUARY], set_source=JANUARY, weight=6,
                                   unknown_per_10000=1500, live_per_10000=8500),
                              *[dict(format_id=FORMATS[name], set_source=name, weight=1) for name in (JUNE, SEPTEMBER)]])
        root = self.root / 'packed-child'
        root.mkdir()
        bind(root / 'draft.json', draft)
        args = [str(root / 'draft.json'), '--specialize', '--checkouts', '/unit', '--pools', str(root / 'pools'),
                '--row-permutation-seed', '73']
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(monthly_metas.main(['jobs', *args, '--out', str(root / 'jobs')]), 0)
            cursor = 400 * MILLION
            for name, count in zip((JANUARY, JUNE, SEPTEMBER), (12, 2, 2)):
                job = json.loads((root / 'jobs' / f'{name}.json').read_bytes())
                self.assertEqual((job['seed_start'], job['row_start'], sum(job['segment_teams'])),
                                 (cursor, 0, count * MILLION))
                folder = Path(job['out'])
                folder.mkdir(parents=True)
                record = month_manifest(folder, name, [(0, count * MILLION)])
                manifest = v5_worker._record(record)
                manifest['segments'][0]['seed_start'] = cursor
                bind(folder / 'manifest.json', manifest)
                cursor += count * MILLION
            self.assertEqual(monthly_metas.main(['recipe', *args, '--out', str(root / 'recipe.json')]), 0)
        recipe = json.loads((root / 'recipe.json').read_bytes())
        self.assertEqual(recipe['trunk'], self.recipe['trunk'])
        runs = builder.build(recipe, self.profile, self.shared, files_of=lambda *a, **k: None)
        self.assertEqual(runs['trunk'][0], self.trunk)
        plan = runs['specialize'][0]
        self.assertEqual((plan.model, plan.opponent_pool, plan.historical_fraction), (self.trunk.model, pool, .75))
        launches = builder.write(recipe, runs, self.profile, self.shared, root / 'plan')
        launch = json.loads((root / 'plan/launch.json').read_bytes())['specialize']
        declaration, runtime = (v5_worker._record(launch[k]) for k in ('declaration', 'runtime'))
        parent_runtime = v5_worker._record(launches['trunk']['runtime'])
        self.assertEqual(runtime['category_vocabulary'], parent_runtime['category_vocabulary'])
        self.assertNotIn(FORMATS[JANUARY], self.shared.format_ids)
        self.assertNotEqual(runtime[mixtures.SHA_KEY], parent_runtime[mixtures.SHA_KEY])
        with self.assertRaisesRegex(ValueError, 'another set-source mixture'):
            mixture_runtime.check_document(parent_runtime, plan.set_source_mixture)
        loaded = v5_worker._load_mixture_inputs(declaration, runtime, 'B0', launch['declaration']['sha256'], material=None)
        self.assertEqual(loaded.plan, plan)
        self.assertEqual(builder.declaration_identity(loaded.plan.manifest()), builder.declaration_identity(declaration))
        identity = builder.declaration_identity(self.trunk.manifest())
        self.assertEqual(launch['argv'], [
            '--declaration', launch['declaration']['path'], '--declaration-sha256', launch['declaration']['sha256'],
            '--runtime', launch['runtime']['path'], '--runtime-sha256', launch['runtime']['sha256'], '--plan-arm', 'B0',
            '--out', '/unit/january', '--lr-start', 'sqrt', '--lr-warmup-updates', '8000', '--campaign-anneal',
            '--recipe', 'R2x1', '--learner-matmul-precision', 'high', '--row-order', 'file', '--row-permutation-seed', '73',
            '--frozen-outsiders', '/unit/outsiders', '--fork-parent-games', '150000000', '--fork-parent-identity', identity,
            '--reference-run', '/unit/trunk', '--cooldown-child', '/unit/trunk', '--cooldown-parent-sha256', 'a'*64,
            '--fork-mode', 'specialize', '--fork-optimizer', 'carry', '--fork-lr-schedule', 'carry',
            '--fork-linear-tail', '--fork-tail-end-lr', '2.5e-05'])
        packed = recipe['specialize']
        packed['formats'][0]['live_per_10000'] -= 1
        with self.assertRaisesRegex(ValueError, 'never trains'):
            builder.specialize_mixture(packed, self.shared, self.trunk.set_source_mixture)
        bad = copy.deepcopy(declaration)
        bad[mixtures.KEY]['formats'][0]['live_per_10000'] -= 1
        bad[mixtures.SHA_KEY] = mixtures.from_document(bad[mixtures.KEY]).sha256
        with self.assertRaisesRegex(ValueError, 'no row'):
            mixture_runtime.metadata(dict(runtime, **{mixtures.SHA_KEY: bad[mixtures.SHA_KEY]}), bad)
        packed['formats'][0]['live_per_10000'] += 1
        packed['historical_anchor_slots'] = 8
        with self.assertRaisesRegex(ValueError, 'exclusive'):
            builder.specialize_plan(recipe, self.profile, self.shared, self.trunk)
        packed['historical_anchor_slots'] = 0
        packed['addresses']['team_start'] = self.recipe['trunk']['addresses']['team_start']
        with self.assertRaisesRegex(ValueError, 'reuses'):
            builder.specialize_plan(recipe, self.profile, self.shared, self.trunk)
        packed['formats'][0]['set_source'] = JUNE
        with self.assertRaisesRegex(ValueError, 'repeated set source'):
            builder.check_recipe(recipe)

    def test_child_seed_ranges_are_exclusive_even_across_sources(self):
        trunk = [(10, 20, 'trunk', 'a'), (10, 30, 'trunk', 'b')]
        child = [(30, 50, 'specialize', 'c')]
        builder.check_child_seeds(trunk + child)
        for start in (9, 29, 49):
            with self.assertRaisesRegex(ValueError, 'overlapping'):
                builder.check_child_seeds(trunk + child + [(start, start+2, 'specialize', 'a')])

    def test_the_run_plays_every_segment_in_order_and_holds_one_per_format(self):
        manifests = mixture_runtime.segment_manifests(self.recipe['trunk']['formats'], compiled_tree_sha256=TREE)
        self.assertEqual(pool_segments.require_memory(manifests, context='unit'), 2 * 10 * MILLION * 384)
        visited = [pool_segments.segment_at(manifests[0], one.games.team_start, one.games.team_start + 2 * len(one.games),
                                            context='unit') for batches in self.trunk.iterations for one in batches]
        self.assertEqual(visited, sorted(visited))
        self.assertEqual(set(visited), set(range(40)))
        first, last = builder.rows_used(self.trunk)
        self.assertEqual((first, last), (20 * MILLION, 420 * MILLION))
        seeds = pool_segments.seeds_of_rows(manifests[0], first, last)
        self.assertEqual(sum(stop - start for start, stop in seeds), 400 * MILLION)   # one draw per constructed team

    def test_segments_that_do_not_fit_the_plan_are_refused(self):
        early = [(20 * MILLION, 10 * MILLION - 2), (30 * MILLION - 2, 10 * MILLION + 2), *self.trunk_spans[2:]]
        cases = (('crossing', early, 'cross the end'), ('short', self.trunk_spans[:-1], 'no segment holds'),
                 ('late', spans(30 * MILLION, 10 * MILLION, 39), 'no segment holds'),
                 ('large', spans(20 * MILLION, 20 * MILLION, 20), 'GiB limit'))
        for label, changed, message in cases:
            members = copy.deepcopy(self.recipe['trunk']['formats'])
            for member in members:
                member['pool_segments'] = month_manifest(self.root, member['set_source'], changed, label=f'-{label}')
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, message):
                builder.check_segments(members, self.trunk, self.recipe['runtime']['showdown'], 'unit',
                                       files_of=lambda manifest, *, context: None)
        swapped = copy.deepcopy(self.recipe['trunk']['formats'])
        swapped[0]['pool_segments'] = self.manifests[SEPTEMBER]
        with self.assertRaisesRegex(ValueError, 'another set source or simulator build'):
            mixture_runtime.segment_manifests(swapped, compiled_tree_sha256=TREE)

    def test_two_runs_never_draw_one_seed(self):
        builder.check_fresh_seeds({JUNE: [('trunk', [(10, 20)]), ('specialize', [(0, 10), (20, 30)])], SEPTEMBER: [('trunk', [(0, 30)])]})
        with self.assertRaisesRegex(ValueError, f"specialize: it draws team seeds of '{JUNE}' that trunk also draws"):
            builder.check_fresh_seeds({JUNE: [('trunk', [(10, 20)]), ('specialize', [(19, 21)])]})

    def test_a_runtime_is_segmented_for_every_format_or_none(self):
        runtime = json.loads(Path(self.launches['trunk']['runtime']['path']).read_bytes())
        mixture = self.trunk.set_source_mixture
        mixture_runtime.check_document(runtime, mixture)
        self.assertIsNone(mixture_runtime.member_runtime(runtime, 0)['constructor_pool'])
        plain = dict(format_id=FORMATS[SEPTEMBER], set_source=SEPTEMBER, root='/unit', constructor_pool=dict(path='/p', sha256='f' * 64),
                     gender_policy=None)
        mixed = dict(runtime, formats=[runtime['formats'][0], plain])
        with self.assertRaisesRegex(ValueError, 'or every one'):
            mixture_runtime.check_document(mixed, mixture)
        with self.assertRaisesRegex(ValueError, 'or none does'):
            mixture_runtime.formats_binding(mixed['formats'])
        rows = [(FORMATS[JUNE], 'a' * 64)]
        self.assertNotEqual(mixture_runtime.segment_binding(rows), mixture_runtime.pool_binding(rows))

    def test_a_missing_segment_stops_the_worker_but_not_an_evaluation(self):
        path = Path(self.root / f'{SEPTEMBER}-39.npz')
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'missing or has another size'):
            self.inputs('trunk')
        self.assertEqual(self.inputs('trunk', verify_pool_files=False).plan, self.trunk)

    # ------------------------------------------------------------------------------------------- the evaluation

    def test_a_policy_is_shown_only_an_id_its_run_trained(self):
        june, january = rulesets.get('gen3rb-2025-06'), rulesets.get('gen3rb-2027-01')
        trunk, child = self.trunk.set_source_mixture, self.child.set_source_mixture
        row = lambda mixture, target, name: evaluation.conditioning_row(mixture, self.shared, target, name)
        self.assertEqual(row(trunk, june, FORMATS[JUNE]), self.shared.format_row(FORMATS[JUNE]))
        for mixture, target in ((trunk, june), (trunk, january), (child, january)):
            for name in mixtures.RESERVED_FORMATS:
                self.assertEqual(row(mixture, target, name), self.shared.format_row(name))
        for mixture, target, name, message in ((trunk, june, FORMATS[SEPTEMBER], 'plays'), (trunk, january, FORMATS[JANUARY], 'never trained'),
                                               (child, january, FORMATS[JANUARY], 'never trained'),
                                               (child, june, FORMATS[JUNE], 'never trained'), (trunk, june, None, 'state one of')):
            with self.subTest(name=name, target=target.name), self.assertRaisesRegex(ValueError, message):
                row(mixture, target, name)
        plain = mixtures.SetSourceMixture(**dict({key: getattr(trunk, key) for key in (
            'formats', 'sampling_seed', 'category_vocabulary_binding', 'category_vocab_size', 'label_vocabulary_sha256')}))
        self.assertIsNone(row(plain, june, None))
        with self.assertRaisesRegex(ValueError, 'conditioning_id is null'):
            row(plain, june, FORMATS[JUNE])

    def spec(self, name, conditioning_id):
        launch = self.launches[name]
        return dict(declaration=launch['declaration'], runtime=launch['runtime'], plan_arm='B0',
                    archive=dict(path='/unit/actor.npz', sha256='a' * 64), checkpoint_sha256='b' * 64,
                    conditioning_id=conditioning_id, ancestors=[])

    def ancestor(self, name):
        launch = self.launches[name]
        return dict(declaration=launch['declaration'], runtime=launch['runtime'], plan_arm='B0')

    def lineage(self, name):
        """What an archive of a run started from ``name`` states."""
        return [mixture_runtime.ancestor_identity(json.loads(Path(self.launches[name]['declaration']['path']).read_bytes()))]

    @unittest.skipIf(jax is None, 'JAX required')
    def test_the_trunk_and_its_fork_load_against_their_own_declarations(self):
        from gpu_engine import mixture_actor
        june, january = rulesets.get('gen3rb-2025-06'), rulesets.get('gen3rb-2027-01')
        def archive(path, *, plan, **kwargs):
            return 'weights', None, dict(trained_from=[], training_identity=mixture_runtime.training_identity(plan))

        with mock.patch.object(mixture_actor, 'load', side_effect=archive) as load, \
                mock.patch.object(pool_segments, 'check_presence', side_effect=AssertionError('no pool is opened')):
            trunk = evaluation.load_side(self.spec('trunk', FORMATS[JUNE]), june, role='candidate')
            child = evaluation.load_side(self.spec('specialize', mixtures.LIVE_FORMAT), january, role='candidate')
            self.assertEqual((trunk.plan, child.plan, trunk.params), (self.trunk, self.child, 'weights'))
            self.assertEqual((trunk.format_row, child.format_row),
                             (self.shared.format_row(FORMATS[JUNE]), self.shared.format_row(mixtures.LIVE_FORMAT)))
            self.assertEqual(load.call_args.kwargs, dict(plan=self.child, expected_archive_sha256='a' * 64,
                                                         expected_checkpoint_sha256='b' * 64))
            load.reset_mock()
            with self.assertRaisesRegex(ValueError, 'never trained'):
                evaluation.load_side(self.spec('specialize', FORMATS[JANUARY]), january, role='candidate')
            with self.assertRaisesRegex(ValueError, 'mechanics are not those'):
                evaluation.load_side(self.spec('trunk', FORMATS[JUNE]), NS(name='unit', mechanics_revision='0' * 40), role='candidate')
            load.assert_not_called()
        identity = trunk.identity()
        self.assertEqual((identity['conditioning_id'], identity['trained_formats']), (FORMATS[JUNE], [FORMATS[JUNE], FORMATS[SEPTEMBER]]))
        self.assertNotIn('/unit', json.dumps(identity))
        self.assertNotIn(str(self.root), json.dumps(identity))

    def side(self, name, *, trained_from=(), ancestors=(), **changes):
        """A loaded policy as the bank check reads it. ``trained_from=None``: the archive does not state its lineage."""
        runtime = json.loads(Path(self.launches[name]['runtime']['path']).read_bytes())
        return NS(**dict(dict(plan=self.runs[name][0], runtime=runtime, ancestors=tuple(ancestors),
                              trained_from=None if trained_from is None else list(trained_from)), **changes))

    def test_a_bank_the_run_trained_on_is_refused(self):
        june, january = rulesets.get('gen3rb-2025-06'), rulesets.get('gen3rb-2027-01')
        side = self.side('trunk')
        self.assertEqual(evaluation.bank_unchecked_reasons([side], june, (500 * MILLION, 500 * MILLION + 9)), [])
        self.assertEqual(evaluation.bank_unchecked_reasons([side], january, (0, 9)), [])   # never drew January
        with self.assertRaisesRegex(ValueError, 'trains on'):
            evaluation.bank_unchecked_reasons([side], june, (400 * MILLION - 1, 400 * MILLION + 8))
        plain = self.side('trunk', runtime=dict(formats=[dict(set_source=JUNE, constructor_pool={})]))
        [reason] = evaluation.bank_unchecked_reasons([plain], june, (0, 9))   # stated as unchecked, not as fresh
        self.assertIn('plain pool', reason)
        [reason] = evaluation.bank_unchecked_reasons([self.side('trunk', trained_from=None)], june, (500 * MILLION, 500 * MILLION + 9))
        self.assertIn('does not state which runs', reason)

    def test_a_specialized_child_is_held_out_only_from_a_checked_parent(self):
        """The child's own declaration names January alone; its weights have also seen the trunk's June teams."""
        june, january = rulesets.get('gen3rb-2025-06'), rulesets.get('gen3rb-2027-01')
        seen, fresh = (100, 109), (500 * MILLION, 500 * MILLION + 9)
        stated = self.lineage('trunk')
        missing = self.side('specialize', trained_from=stated)
        for target in (june, january):   # which months the parent trained is itself unknown without its declaration
            for addresses in (seen, fresh) if target is june else (fresh,):
                with self.subTest(target=target.name, addresses=addresses):
                    [reason] = evaluation.bank_unchecked_reasons([missing], target, addresses)
                    self.assertIn("descends from ['trunk']", reason)
        for trained_from, message in ((None, 'does not state which runs'), ((), 'names no parent')):
            with self.subTest(trained_from=trained_from):
                [reason] = evaluation.bank_unchecked_reasons([self.side('specialize', trained_from=trained_from)], june, seen)
                self.assertIn(message, reason)
        parent = self.side('trunk')
        checked = self.side('specialize', trained_from=stated, ancestors=[evaluation.Ancestor(parent.plan, parent.runtime)])
        with self.assertRaisesRegex(ValueError, "run 'trunk' trains on"):
            evaluation.bank_unchecked_reasons([checked], june, seen)
        with self.assertRaisesRegex(ValueError, "run 'january' trains on"):
            evaluation.bank_unchecked_reasons([checked], january, seen)
        self.assertEqual(evaluation.bank_unchecked_reasons([checked], june, fresh), [])
        plain = evaluation.Ancestor(self.trunk, dict(formats=[dict(set_source=JUNE, constructor_pool={})]))
        [reason] = evaluation.bank_unchecked_reasons([self.side('specialize', trained_from=stated, ancestors=[plain])], june, fresh)
        self.assertIn('plain pool', reason)
        # An overlap is refused even when something else could not be checked.
        with self.assertRaisesRegex(ValueError, "run 'trunk' trains on"):
            evaluation.bank_unchecked_reasons([missing, parent], june, seen)

    def test_supplied_ancestors_are_the_runs_the_archive_names(self):
        load = lambda specs, stated: evaluation.load_ancestors(specs, stated, context='unit')
        stated = self.lineage('trunk')
        with mock.patch.object(pool_segments, 'check_presence', side_effect=AssertionError('no pool is opened')):
            [found] = load([self.ancestor('trunk')], stated)
        self.assertEqual((found.plan, set(found.runtime)), (self.trunk, set(mixture_runtime.SHARED_KEYS)))
        self.assertEqual(stated[0], dict(mixture_runtime.training_identity(self.trunk),
                                         declaration_identity=self.launches['specialize']['parent']['declaration_identity']))
        self.assertEqual(load([], stated), ())
        for specs, names, message in (([self.ancestor('specialize')], stated, "not the run 'trunk'"),
                                      ([self.ancestor('trunk')], [], 'names none'), ([self.ancestor('trunk')], None, 'names none'),
                                      ([self.ancestor('trunk')] * 2, stated, 'names 1 ancestor runs, not 2')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load(specs, names)

    @unittest.skipIf(jax is None, 'JAX required')
    def test_a_registration_is_played_under_its_rule_set_and_the_receipt_has_no_path(self):
        from gpu_engine import v2_engine_eval_runner as runner, v2_engine_evaluation
        bank = bind(self.root / 'bank.json', b'the bank')
        document = dict(schema=evaluation.SCHEMA, ruleset='gen3rb-2027-01', set_source_root='/unit/sets',
                        constructor_metadata=bind(self.root / 'constructor.json', {}), bank=bank, plan_bank={}, panel=[3, 4],
                        max_requests=5, candidate=self.spec('specialize', mixtures.LIVE_FORMAT),
                        opponent=self.spec('trunk', mixtures.UNKNOWN_FORMAT))
        for changes, message in ((dict(schema='other'), 'schema'), (dict(note=1), 'unexpected'), (dict(panel=[3]), 'panel'),
                                 (dict(max_requests=0), 'positive'), (dict(opponent='random'), 'the opponent'),
                                 (dict(candidate=dict(document['candidate'], ancestors=None)), 'ancestors is a list'),
                                 (dict(candidate=dict(document['candidate'], ancestors=[{}])), 'an ancestor of the candidate')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                evaluation.check_registration(dict(document, **changes))

        trunk, stated = self.side('trunk'), self.lineage('trunk')

        def side(spec, target, *, role):
            plan = self.child if role == 'candidate' else self.trunk
            name = 'specialize' if role == 'candidate' else 'trunk'
            runtime = json.loads(Path(self.launches[name]['runtime']['path']).read_bytes())
            return evaluation.Side(spec, runtime, plan, self.shared, role, self.shared.format_row(spec['conditioning_id']),
                                   stated if role == 'candidate' else [],
                                   tuple(evaluation.Ancestor(trunk.plan, trunk.runtime) for _ in spec['ancestors']))
        supplied = dict(document, candidate=dict(document['candidate'], ancestors=[self.ancestor('trunk')]))
        outcome = NS(seed=1, seat=0, requests=4, capped=False, winner=0)
        with mock.patch.object(evaluation, 'load_side', side), \
                mock.patch.object(runner, '_bank_slice', return_value=(['row'], 3, (900 * MILLION, 900 * MILLION + 1))) as sliced, \
                mock.patch.object(evaluation, 'build_world', return_value=NS(metadata={}, show={})) as world, \
                mock.patch.object(runner, '_declared_schedule', return_value=['cell']), \
                mock.patch.object(runner, '_declared_decode', return_value=('arrays', 'genders')), \
                mock.patch.object(evaluation, 'make_match', return_value=('execute', 'rival')), \
                mock.patch.object(runner, '_play', return_value=[outcome]) as play, \
                mock.patch.object(v2_engine_evaluation, 'score', return_value=dict(wins=1)):
            certified = evaluation.evaluate(supplied, batch_size=2)
            receipt = evaluation.evaluate(document, batch_size=2)
        self.assertEqual((certified['bank_checked_against_training_seeds'], certified['bank_unchecked_reasons']), (True, []))
        self.assertIs(receipt['bank_checked_against_training_seeds'], False)
        [reason] = receipt['bank_unchecked_reasons']
        self.assertIn('were not supplied', reason)
        self.assertEqual((receipt['candidate']['pool_sha256'], receipt['candidate']['trained_from']),
                         (self.child.pool_sha256, stated))
        self.assertEqual((sliced.call_args.kwargs['set_source'], sliced.call_args.kwargs['ruleset_tree']), (JANUARY, TREE))
        self.assertEqual(world.call_args.args[0].name, 'gen3rb-2027-01')
        self.assertEqual(play.call_args.args, (['cell'], 'arrays', 'genders', 'execute', 'candidate', 'rival', 2))
        self.assertEqual((receipt['ruleset'], receipt['set_source'], receipt['candidate']['conditioning_id'],
                          receipt['opponent']['conditioning_id'], receipt['games'], receipt['result']),
                         ('gen3rb-2027-01', JANUARY, mixtures.LIVE_FORMAT, mixtures.UNKNOWN_FORMAT, [[1, 0, 4, False, 0]], dict(wins=1)))
        for text in ('/unit', str(self.root)):
            self.assertNotIn(text, json.dumps(receipt))


@unittest.skipIf(jax is None, 'JAX required')
class ConditionedPlayTests(unittest.TestCase):
    """``make_batch``'s real tick over stand-in kernels: which row does each policy's network see? Table admission is
    replaced; tests/test_engine_mechanics_guard.py covers it."""

    def shown(self, candidate_row, opponent_row):
        from gpu_engine import engine_device_observation as encoder, v2_engine_evaluation_device as device

        class State(NamedTuple):
            done: object
            winner: object

        class Tables(NamedTuple):
            belief: int = 1
            features: object = NS(switch_legality='request')
        state, seats = State(jnp.zeros(2, bool), jnp.array([0, 1])), jnp.array([0, 1])
        legal, seen = jnp.ones((2, 2, 9), bool), []
        blank = encoder.Observation(*(None,) * len(encoder.Observation._fields))

        def observe(state, public, owners, legal, tables, *, known_disabled=None):
            return blank._replace(categorical_ids=jnp.zeros((2, 29, 41), jnp.int32), error=jnp.zeros(2, jnp.int32),
                                  legal_action_mask=legal[:, 0])

        def forward(params, ids, config, *, compute_dtype):
            seen.append((int(params), config, ids[:, shared_vocab.FORMAT_TOKEN, shared_vocab.FORMAT_COLUMN].tolist()))
            return NS(policy_logits=jnp.zeros((2, 9)), value=jnp.zeros(2), valid=jnp.ones(2, bool))

        def side(name, params, row):
            return evaluation.Side({}, {}, NS(self_moves=True, model=name), None, jnp.array(params), row)
        with contextlib.ExitStack() as stack:
            stack.enter_context(jax.disable_jit())
            for module, name, value in (
                    (mechanics_guard, 'require_admitted_tables', lambda *args, **options: None),
                    (device.request_view, 'switch_legality_of', lambda *args, **options: 'request'),
                    (device.transition, 'initialize_with_public', lambda raw, engine, *, belief_tables: (raw, jnp.zeros(2))),
                    (device.transition, 'step_with_public', lambda before, actions, engine, public, **options: NS(
                        step=NS(state=before, invalid_actions=jnp.zeros(2, bool)), trackers=public)),
                    (device.transition, 'action_mask', lambda *args: legal),
                    (device.transition, 'sample_chance_inputs', lambda *args: None),
                    (device.request_view, 'shown_mask', lambda *args: legal),
                    (device.sampling, 'request_seats', lambda state: jnp.ones((2, 2), bool)),
                    (device.sampling, 'refused_boundaries', lambda state: jnp.zeros(2, bool)),
                    (device.state_module, 'forced_seats', lambda state: jnp.zeros((2, 2), bool)),
                    (device, '_observe', observe),
                    (device.encoder, 'actor_inputs', lambda observation: observation.categorical_ids),
                    (device.encoder, 'map_actions', lambda observation, state, owners, actions: actions),
                    (device.v5_model, 'forward', forward)):
                stack.enter_context(mock.patch.object(module, name, value))
            world = evaluation.World({}, {}, None, 'engine', {True: Tables()})
            execute, rival = evaluation.make_match(world, side('own', 1, candidate_row), side('foe', 2, opponent_row), max_requests=2)
            status, _, requests = execute(state, seats, seats, jnp.ones(2, bool), jnp.array(1), rival)
            self.assertIs(device._observe, observe)   # the module's own reader is left as it was
        self.assertEqual((status.tolist(), requests.tolist()), ([device.CAPPED] * 2, [2, 2]))
        self.assertEqual([entry[:2] for entry in seen], [(1, 'own'), (2, 'foe')] * 2)
        return [entry[2] for entry in seen]

    def test_each_policy_sees_its_own_row_on_every_request(self):
        self.assertEqual(self.shown(20, 22), [[20, 20], [22, 22]] * 2)

    def test_a_policy_without_format_ids_sees_none(self):
        self.assertEqual(self.shown(None, 22), [[0, 0], [22, 22]] * 2)
        self.assertEqual(self.shown(20, None), [[20, 20], [0, 0]] * 2)

    def test_the_conditioned_batch_is_the_frozen_one_but_for_the_format_row(self):
        from gpu_engine import mixture_evaluation_device as conditioned, v2_engine_evaluation_device as device
        self.assertIs(evaluation.batch_factory(None), device.make_batch)
        factory = evaluation.batch_factory(20)
        self.assertEqual((factory.func, factory.args, factory.keywords),
                         (conditioned.make_conditioned_batch, (), dict(format_row=20)))

        def statements(function):   # its code without comments, layout or docstring
            tree = ast.parse(inspect.getsource(function))
            self.assertIsNotNone(ast.get_docstring(tree.body[0]))
            del tree.body[0].body[0]
            return ast.unparse(tree)
        expected = statements(device.make_batch)
        for old, new, count in (
                ('def make_batch(', 'def make_conditioned_batch(', 1),
                ('*, max_requests, opponent_tables=None', '*, max_requests, format_row, opponent_tables=None', 1),
                ('v2_engine_evaluation_device.make_batch', 'mixture_evaluation_device.make_conditioned_batch', 5),
                ('own = _observe(state, batch.public, seats, own_legal, candidate_tables, **disclosed(seats, candidate_legality))',
                 'own = condition_observation(device._observe(state, batch.public, seats, own_legal, candidate_tables, **disclosed(seats, candidate_legality)), '
                 'jnp.full(len(seats), format_row, jnp.int32))', 1)):
            self.assertEqual(expected.count(old), count, old)
            expected = expected.replace(old, new)
        self.assertEqual(statements(conditioned.make_conditioned_batch), expected)
        # the same names mean the same objects in both modules
        for name in ('jax', 'jnp', 'sampling', 'encoder', 'request_view', 'state_module', 'transition', 'v5_model', 'Batch',
                     '_choose', 'disposition', 'CAPPED', 'COMPLETE', 'REFUSED', 'RUNNING'):
            self.assertIs(vars(conditioned)[name], vars(device)[name], name)


@unittest.skipUnless(REAL_ROOT, 'needs Node and the built 24c80eef checkout (POKEZERO_SEARCH_TABLES_ROOT_24C80EEF)')
class RealCheckoutTests(unittest.TestCase):
    """December as its own snapshot: the one registered month, so the only one a real checkout can show here."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(REAL_ROOT).resolve()
        cls.node = str(Path(os.environ.get('NODE') or shutil.which('node')).resolve(strict=True))
        cls.programs = lineages.REPO / 'gpu_engine'
        code = 'const p=require(process.argv[1]); console.log(p.compiledTree(process.argv[2]).sha256);'
        cls.tree = subprocess.check_output([cls.node, '-e', code, str(cls.programs / 'gender_policy.cjs'), str(cls.root / 'dist')],
                                           text=True).strip()
        cls.showdown = dict(root=str(cls.root), commit=REVISION, compiled_tree_sha256=cls.tree,
                            node=dict(path=cls.node, sha256=hashlib.sha256(Path(cls.node).read_bytes()).hexdigest()))
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.out = Path(directory.name).resolve()

    def test_one_checkout_given_twice_writes_the_original_stream(self):
        run = lambda program, *roots: subprocess.check_output(
            [self.node, str(self.programs / program), *roots, '32', '650000000', REVISION])
        original = run('generate_teams.cjs', str(self.root))
        self.assertEqual(run('generate_snapshot_teams.cjs', str(self.root), str(self.root)), original)
        self.assertEqual(len(original.splitlines()), 34)

    @unittest.skipIf(jax is None, 'JAX required')
    def test_a_real_pool_is_written_and_builds_the_evaluation_world(self):
        shards = []
        for index in range(2):
            path, seeds = self.out / f'shard-{index}.npz', [100 + 8 * index, 108 + 8 * index]
            result = team_pool.generate_snapshot(path, set_source=DEC, snapshot_root=self.root, showdown=self.showdown,
                                                 teams=8, seed_start=seeds[0])
            shards.append(dict(path=str(path), sha256=result['sha256'], row_start=8 * index, seeds=seeds))
        segment = pool_segments.write_segment(shards, self.out / 'segment.npz', self.out / 'segment.gender.json', showdown=self.showdown)
        anchor = pool_segments.write_anchor(segment['pool']['path'], self.out / 'anchor.npz', teams=4)
        manifest = pool_segments.write_manifest(self.out / 'manifest.json', set_source=DEC, anchor=anchor, segments=[segment])
        self.assertEqual(manifest['sha256'], hashlib.sha256((self.out / 'manifest.json').read_bytes()).hexdigest())
        header = v2_pool_assembly.pool_metadata(segment['pool']['path'])
        set_source.check_bank_generator(header, DEC)
        self.assertEqual((header['completed_teams'], header['compiled_tree']['sha256']), (16, self.tree))
        target = rulesets.get('gen3rb-2026-12')
        if self.tree != target.simulator_compiled_tree_sha256:
            self.skipTest('the pool was written; this build is not the rule set\'s, so its evaluation world is refused')
        shared = shared_vocab.load_shared_gen3_vocabulary(self.root, format_ids=('gen3-2026-12',))
        world = evaluation.build_world(target, dict(showdown=self.showdown), shared, set_source_root=str(self.root),
                                       metadata=header, self_moves=[True, True])
        self.assertEqual(set(world.tables), {True})
        mechanics_guard.require_admitted_tables(world.engine, world.tables[True], context='unit')


if __name__ == '__main__':
    unittest.main()
