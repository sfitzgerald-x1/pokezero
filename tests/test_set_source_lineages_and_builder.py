"""Several registered monthly set sources, the snapshot registration tool and the cross-meta plan builder.

CPU only. The registry holds one real lineage, so other months are synthetic records patched in for a test; their digests
are obvious fillers, never values of a real Showdown commit. ``RealSnapshotTests`` runs the registration code on the real
24c80eef checkout and must reproduce the records already registered for it.
"""
import contextlib
import copy
from dataclasses import replace
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import MappingProxyType, SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

from pokezero import mechanics_revision, rulesets, search_tables as ST, set_source, set_source_mixture as mixtures
from pokezero import shared_gen3_vocab as shared_vocab, v5_run, v5_worker
import test_multimeta_train_foundation as foundation
import test_v5_phasec as phasec_tests

REPO = Path(__file__).resolve().parents[1]
DEC, REVISION = foundation.HISTORICAL, foundation.MECHANICS
OTHER_REVISION = '0123456789abcdef0123456789abcdef01234567'
JUNE, SEPTEMBER, JANUARY = 'sets-aaaaaaaa', 'sets-bbbbbbbb', 'sets-cccccccc'
MONTHS = {JUNE: '2025-06', SEPTEMBER: '2025-09', JANUARY: '2027-01'}
MILLION = 1_000_000


def tool(name):
    """A module of tools/, loaded by path: the folder is not a package."""
    key = f'_tool_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / 'tools' / f'{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


register, builder = tool('register_set_source_snapshot'), tool('build_multimeta_plan')


def month_records(name, **changes):
    """(pin, lineage, rule-set values, rule-set digest) of a synthetic month."""
    fill = name[-1]
    pin = replace(ST.SEARCH_TABLE_PINS[DEC], name=name, showdown_commit=fill * 40, sets_sha256=fill * 64, source_hash=fill * 16)
    record = set_source.LINEAGES[DEC]._replace(lineage=f'randbat-{name[5:]}-1', pin=name, pin_sha256=pin.sha256,
                                               source_hash=pin.source_hash, source_payload_sha256=fill * 64)._replace(**changes)
    values, _, digest = register.ruleset_record(MONTHS[name], name, REVISION)
    return pin, record, values, digest


@contextlib.contextmanager
def registered(*names, **changes):
    """The synthetic months registered beside December. ``changes`` applies to the last one's lineage."""
    months = [month_records(name, **(changes if name == names[-1] else {})) for name in names]
    with mock.patch.object(ST, 'SEARCH_TABLE_PINS', MappingProxyType(
                {**ST.SEARCH_TABLE_PINS, **{pin.name: pin for pin, *_ in months}})), \
            mock.patch.object(set_source, 'LINEAGES', MappingProxyType(
                {**set_source.LINEAGES, **{record.pin: record for _, record, *_ in months}})), \
            mock.patch.object(rulesets, '_RECORDS', (*rulesets._RECORDS, *(values for *_, values, _ in months))), \
            mock.patch.object(rulesets, '_PINNED_SHA256', (*rulesets._PINNED_SHA256,
                                                         *((values[0], digest) for *_, values, digest in months))):
        yield


def shared_vocabulary(*format_ids):
    foundation.SharedVocabularyTests.setUpClass()
    return foundation.SharedVocabularyTests.build(format_ids=format_ids)


class LineageRegistryTests(unittest.TestCase):
    def test_the_real_registry_passes_its_own_audit(self):
        self.assertEqual(set_source.check_registry(), tuple(set_source.LINEAGES))
        self.assertIn(DEC, set_source.check_registry())

    def test_several_months_resolve_on_one_mechanics_revision(self):
        with registered(JUNE, SEPTEMBER):
            self.assertEqual(set_source.check_registry()[-2:], (JUNE, SEPTEMBER))
            digests = {set_source.lineage(name).sha256 for name in (DEC, JUNE, SEPTEMBER)}
            self.assertEqual(len(digests), 3)
            for name in (DEC, JUNE, SEPTEMBER):
                world = rulesets.of(name, REVISION)
                self.assertEqual((world.set_source, world.mechanics_revision), (name, REVISION))
                self.assertEqual(set_source.name_of_source_hash(set_source.lineage(name).source_hash), name)
                self.assertEqual(set_source.set_generator(name)['set_source'], name)
            self.assertEqual(rulesets.get('gen3rb-2025-06').set_source, JUNE)
        with self.assertRaisesRegex(ValueError, 'no declarable lineage'):
            set_source.lineage(JUNE)

    def test_the_audit_refuses_lineages_that_share_an_identity(self):
        december = set_source.LINEAGES[DEC]
        for field in ('lineage', 'source_payload_sha256'):
            with self.subTest(field=field), registered(JUNE, **{field: getattr(december, field)}):
                with self.assertRaisesRegex(ValueError, f'its {field} is also that of'):
                    set_source.check_registry()
        for changes in (dict(source_hash=december.source_hash), dict(pin_sha256='0' * 64)):   # not its own pin's
            with self.subTest(changes=sorted(changes)), registered(JUNE, **changes):
                with self.assertRaisesRegex(ValueError, 'search-table pin is not the one'):
                    set_source.check_registry()

    def test_unregistered_months_and_other_mechanics_are_refused(self):
        with registered(JUNE):
            with self.assertRaisesRegex(ValueError, 'no declarable mechanics revision'):
                rulesets.of(JUNE, OTHER_REVISION)
            with self.assertRaisesRegex(ValueError, 'no rule set'):
                rulesets.of(JUNE, None)
            with mock.patch.object(mechanics_revision, 'DECLARABLE', (REVISION, OTHER_REVISION)):
                with self.assertRaisesRegex(ValueError, 'no rule set'):
                    rulesets.of(JUNE, OTHER_REVISION)
        with self.assertRaisesRegex(ValueError, 'no declarable lineage'):
            rulesets.of(JUNE, REVISION)

    def test_one_mechanics_revision_is_one_simulator_build(self):
        _, record, values, _ = month_records(JUNE)
        other = (*values[:4], 'd' * 64, values[5])
        digest = hashlib.sha256(rulesets._canonical(dict(zip(rulesets.RuleSet._fields, other), schema=rulesets.SCHEMA))).hexdigest()
        with registered(JUNE), mock.patch.object(rulesets, '_RECORDS', (*rulesets._RECORDS[:-1], other)), \
                mock.patch.object(rulesets, '_PINNED_SHA256', (*rulesets._PINNED_SHA256[:-1], (other[0], digest))):
            with self.assertRaisesRegex(ValueError, 'another compiled simulator tree'):
                rulesets.get('gen3rb-2025-06')


class SnapshotAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = shared_vocabulary('gen3-2025-06')

    def names(self, **changes):
        return dict(dict(species=['species3'], moves=['move1'], abilities=['ability5'], items=['leftovers']), **changes)

    def test_items_are_sorted_into_their_own_rows_and_the_shared_row(self):
        effect, no_effect = (sorted(getattr(foundation.SharedVocabularyTests, name)) for name in ('effect', 'noeffect'))
        mail = foundation.SharedVocabularyTests.mail
        audit = register.audit_names(self.names(items=[*effect, mail, *no_effect]), self.shared)
        self.assertEqual((len(audit['items_with_their_own_row']), len(audit['items_on_the_shared_no_effect_row'])), (61, 54))
        self.assertEqual((audit['refused'], audit['counts']['items']), ([], 115))

    def test_every_refused_name_is_reported_not_only_the_first(self):
        refused = sorted(shared_vocab.REFUSED_ITEMS)
        self.assertEqual(len(refused), 14)
        self.assertIn('berryjuice', refused)
        audit = register.audit_names(self.names(items=['leftovers', *refused, 'lifeorb'], moves=['move1', 'futuremove'],
                                                species=['Unlisted'], abilities=['unlisted']), self.shared)
        found = {(row['kind'], row['name']): row['reason'] for row in audit['refused']}
        self.assertEqual(set(found), {*(('items', name) for name in (*refused, 'lifeorb')), ('moves', 'futuremove'),
                                      ('species', 'Unlisted'), ('abilities', 'unlisted')})
        self.assertIn('Berry Juice', found['items', 'berryjuice'])
        self.assertIn('not a Gen 3 item', found['items', 'lifeorb'])

    def test_names_are_spelled_as_the_loader_admits_them(self):
        variants = [NS(species='mrmime', moves=('psychic', 'encore'), ability='soundproof', item=''),
                    NS(species='mrmime', moves=('psychic',), ability='soundproof', item='leftovers')]
        source = NS(universes=dict(mrmime=NS(variants=variants)))
        names = register.names_of(source, NS(species_info=lambda name: NS(name='Mr. Mime')))
        self.assertEqual(names, dict(species=['Mr. Mime'], moves=['encore', 'psychic'], abilities=['soundproof'],
                                     items=['leftovers']))


class SnapshotCheckoutTests(unittest.TestCase):
    """The file and commit checks on a small git repository. No Node: the executed-build digest is patched."""

    def setUp(self):
        if shutil.which('git') is None:
            self.fail('git is required')
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve() / 'checkout'
        self.root.mkdir()
        self.git('init', '-q')
        self.write(ST.SETS, '{"pikachu": {}}\n')
        self.write(ST.GENERATOR, 'generator\n')
        self.write('.gitignore', 'dist/\n')
        self.commit()
        self.write(ST.BUILT_GENERATOR, 'built\n')
        patched = mock.patch.object(ST, 'executed_digest', return_value='e' * 64)
        patched.start()
        self.addCleanup(patched.stop)

    def write(self, name, text):
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_bytes(text.encode())

    def git(self, *args):
        environment = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull, GIT_AUTHOR_NAME='unit',
                           GIT_AUTHOR_EMAIL='unit@example.invalid', GIT_COMMITTER_NAME='unit',
                           GIT_COMMITTER_EMAIL='unit@example.invalid', GIT_AUTHOR_DATE='2026-06-03T12:00:00Z',
                           GIT_COMMITTER_DATE='2026-06-03T12:00:00Z')
        return subprocess.run(['git', '-C', str(self.root), *args], check=True, capture_output=True, text=True,
                              env=environment).stdout.strip()

    def commit(self):
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'unit')

    def test_a_snapshot_is_its_exact_files_and_reads_the_same_twice(self):
        snapshot = register.read_snapshot(self.root)
        self.assertEqual(snapshot, register.read_snapshot(self.root, expected_commit=snapshot.commit))
        self.assertEqual(snapshot.commit, self.git('rev-parse', 'HEAD'))
        self.assertEqual(snapshot.sets_sha256, hashlib.sha256(b'{"pikachu": {}}\n').hexdigest())
        self.assertEqual(snapshot.built_generator_sha256, hashlib.sha256(b'built\n').hexdigest())
        self.assertEqual((snapshot.committed, snapshot.pin_name), ('2026-06-03', f'sets-{snapshot.commit[:8]}'))
        self.write(ST.SETS, '{"pikachu": {"level": 80}}\n')
        self.commit()
        self.assertNotEqual(register.read_snapshot(self.root).sets_sha256, snapshot.sets_sha256)

    def test_modified_unbuilt_old_or_foreign_checkouts_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'not the expected'):
            register.read_snapshot(self.root, expected_commit='f' * 40)
        self.write(ST.SETS, '{"pikachu": {"level": 1}}\n')
        with self.assertRaisesRegex(ValueError, 'modified tracked files'):
            register.read_snapshot(self.root)
        self.git('checkout', '--', '.')
        shutil.rmtree(self.root / 'dist')
        with self.assertRaisesRegex(ValueError, 'not built'):
            register.read_snapshot(self.root)
        self.git('rm', '-q', ST.SETS)
        self.commit()
        with self.assertRaisesRegex(ValueError, 'predates the present Gen 3 layout'):
            register.read_snapshot(self.root)
        with tempfile.TemporaryDirectory() as plain, self.assertRaisesRegex(ValueError, 'not a git checkout'):
            register.read_snapshot(plain)

    def test_duplicate_keys_in_the_set_list_are_refused(self):
        self.write(ST.SETS, '{"pikachu": {}, "pikachu": {}}\n')
        self.commit()
        with self.assertRaisesRegex(ValueError, 'duplicate key'):
            register.read_snapshot(self.root)

    def test_a_refusal_writes_a_report_without_registry_text_or_paths(self):
        out = self.root.parent / 'out'
        arguments = ['--showdown-root', str(self.root), '--mechanics-root', str(self.root), '--out', str(out), '--month']
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(register.main([*arguments, '2026-05']), 2)   # the commit is from June
            with self.assertRaises(FileExistsError):
                register.main([*arguments, '2026-05'])
        document, report = json.loads((out / 'registration.json').read_text()), (out / 'REPORT.md').read_text()
        self.assertEqual(document['status'], 'REFUSED')
        self.assertIn('after 2026-05', report)
        self.assertFalse({'pin', 'lineage', 'snippets'} & set(document))
        self.assertNotIn('## Registration', report)
        for text in (json.dumps(document), report):
            self.assertNotIn(str(self.root.parent), text)


class SnapshotRuleTests(unittest.TestCase):
    def snapshot(self, **changes):
        pin = ST.SEARCH_TABLE_PINS[DEC]
        fields = dict(commit='a' * 40, committed='2026-06-03', sets_sha256='a' * 64, generator_sha256=pin.generator_sha256,
                      built_generator_sha256='b' * 64, executed_sha256='c' * 64)
        return register.Snapshot(**dict(fields, **changes))

    def test_a_registered_snapshot_is_never_registered_again(self):
        register.check_new(self.snapshot())
        pin = ST.SEARCH_TABLE_PINS[DEC]
        for changes, message in ((dict(commit=pin.showdown_commit), 'deals the sets of registered pin'),
                                 (dict(sets_sha256=pin.sets_sha256), 'deals the sets of registered pin'),
                                 (dict(commit=ST.SEARCH_TABLE_PINS['pinned'].showdown_commit), 'never declared'),
                                 (dict(commit=pin.showdown_commit[:8] + '0' * 32), 'taken by another commit')):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                register.check_new(self.snapshot(**changes))

    def test_generator_rules_are_matched_or_stated_never_guessed(self):
        self.assertEqual(register.choose_rules(self.snapshot())[0], '24c80eef')
        with self.assertRaisesRegex(ValueError, 'whose rules are'):
            register.choose_rules(self.snapshot(), 'f76228a1')
        unknown = self.snapshot(generator_sha256='d' * 64)
        with self.assertRaisesRegex(ValueError, '--rules'):
            register.choose_rules(unknown)
        with self.assertRaisesRegex(ValueError, 'unknown generator rules'):
            register.choose_rules(unknown, 'later')
        self.assertEqual(register.choose_rules(unknown, '24c80eef')[0], '24c80eef')

    def test_months_and_seeds(self):
        self.assertEqual(register.check_month('2026-07', '2026-06-03'), '2026-07')
        for month in ('2026-05', '2026-13', '202606', None):
            with self.subTest(month=month), self.assertRaises(ValueError):
                register.check_month(month, '2026-06-03')
        seeds = register.default_seeds('0001000200030004' + 'a' * 24, 3)
        self.assertEqual(seeds, ['1,2,3,0', '1,2,3,1', '1,2,3,2'])

    def test_context_counts_merge_into_a_payload_the_loader_accepts(self):
        snapshot = self.snapshot()
        same, varies = {str(i): ['1', '1'] for i in range(16)}, {str(i): ['1', '1'] if i else ['2', '0'] for i in range(16)}
        weights = dict(species=dict(free=dict(contexts=same), dependent=dict(contexts=varies)))
        samples = [dict(seed=f'1,2,3,{i}', sets=12, teams=2, counts=dict(free=[1] * 16, dependent=[i + 1] * 16)) for i in range(2)]
        payload = register.merge_contexts(snapshot, weights, samples)
        self.assertEqual(payload['counts'], dict(dependent=[3] * 16))
        self.assertEqual(payload, register.merge_contexts(snapshot, weights, samples))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'contexts.json'
            register._write_json(path, payload)
            pin = replace(ST.SEARCH_TABLE_PINS[DEC], name='unit', showdown_commit=snapshot.commit,
                          executed_sha256=snapshot.executed_sha256)
            with register.candidate_pin(pin, dict(p1_contexts=(str(path), payload['sha256']))):
                self.assertEqual(ST.pack_payload('unit', 'p1_contexts')['sets'], 24)
            self.assertNotIn('unit', ST.SEARCH_TABLE_PINS)   # registered for that block only
        with self.assertRaisesRegex(ValueError, 'never drew'):
            register.merge_contexts(snapshot, weights, [dict(samples[0], counts=dict(free=[1] * 16))])
        with self.assertRaisesRegex(ValueError, 'outside the weight table'):
            register.merge_contexts(snapshot, weights, [dict(samples[0], counts=dict(other=[1] * 16))])

    def test_the_prior_mixes_contexts_by_their_counts(self):
        varied = ((1, 3), *((2, 2),) * 15)
        table = NS(species=dict(free=NS(contexts=((1, 3),) * 16, denominator=4, variant_ids=('a', 'b')),
                                dependent=NS(contexts=varied, denominator=4, variant_ids=('a', 'b')),
                                extra=NS(contexts=((4, 0),) * 16, denominator=4, variant_ids=('a', 'never'))))
        prior = register.mixed_prior(NS(universes=('free', 'dependent')), table, dict(counts=dict(dependent=[1, 1, *[0] * 14])))
        self.assertEqual(prior, dict(free=(Fraction(1, 4), Fraction(3, 4)), dependent=(Fraction(3, 8), Fraction(5, 8))))
        self.assertEqual(register.zero_weight_variants(table), ['extra: never'])

    def test_the_registry_text_evaluates_to_the_measured_records(self):
        pin, record, values, digest = month_records(JUNE)
        _, canonical, _ = register.ruleset_record(MONTHS[JUNE], JUNE, REVISION)
        pack = {kind: (f'/elsewhere/{name.format("aaaaaaaa")}', 'f' * 64) for kind, name in register.TABLE_FILES.items()}
        authored = register.Authored(pin, pack, record, {}, [])
        register.check_registration(authored, values, digest)
        text = {where: body for _, where, body in register.snippets(authored, values, canonical, digest)}
        scope = dict(SearchTablePin=ST.SearchTablePin, SetSourceLineage=set_source.SetSourceLineage, MappingProxyType=MappingProxyType)
        self.assertEqual(eval('{' + text['SEARCH_TABLE_PINS'] + '}', scope), {JUNE: pin})
        self.assertEqual(eval('{' + text['LINEAGES'] + '}', scope), {JUNE: record})
        self.assertEqual({kind: tuple(row) for kind, row in eval('{' + text['PACK'] + '}', scope)[JUNE].items()},
                         {kind: (Path(path).name, sha) for kind, (path, sha) in pack.items()})
        self.assertEqual(eval('(' + text['_RECORDS'] + ')', {}), (values,))
        self.assertEqual(eval('(' + text['_PINNED_SHA256'] + ')', {}), ((values[0], digest),))
        self.assertEqual(eval('(' + text['MONTHLY'] + ')', {}), ((values[0], canonical, digest),))
        self.assertNotIn('/elsewhere', json.dumps(list(text.values())))
        clash = replace(authored, record=record._replace(lineage=set_source.LINEAGES[DEC].lineage))
        with self.assertRaisesRegex(ValueError, 'its lineage is also that of'):
            register.check_registration(clash, values, digest)
        self.assertNotIn(JUNE, set_source.LINEAGES)


class RealSnapshotTests(unittest.TestCase):
    """The registration code on the real 24c80eef checkout, with the tables already in the repository."""

    def test_authoring_the_registered_commit_reproduces_its_records(self):
        from pokezero.randbat import Gen3RandbatSource
        raw = os.environ.get('POKEZERO_SEARCH_TABLES_ROOT_24C80EEF', '').strip()
        if not raw:
            self.skipTest('needs the built 24c80eef checkout')
        root = Path(raw).resolve()
        snapshot, pin = register.read_snapshot(root), ST.SEARCH_TABLE_PINS[DEC]
        self.assertEqual((snapshot.commit, snapshot.sets_sha256, snapshot.generator_sha256, snapshot.built_generator_sha256,
                          snapshot.executed_sha256),
                         (pin.showdown_commit, pin.sets_sha256, pin.generator_sha256, pin.built_generator_sha256,
                          pin.executed_sha256))
        rules, _ = register.choose_rules(snapshot)
        register.check_mechanics(root, REVISION)
        with tempfile.TemporaryDirectory() as cache:
            source = Gen3RandbatSource.from_showdown_root(root, rules=rules, cache_dir=cache)
        dex = set_source._fresh_dex(root)
        shared = shared_vocab.load_shared_gen3_vocabulary(root, format_ids=('gen3-2026-12',))
        self.assertEqual(register.audit_names(register.names_of(source, dex), shared)['refused'], [])
        tables = {kind: ST.DATA / name for kind, (name, _) in ST.PACK[DEC].items()}
        authored = register.author(snapshot, source, tables, name=DEC, lineage=set_source.LINEAGES[DEC].lineage, rules=rules,
                                   showdown_root=root, mechanics_root=root, dex=dex)
        self.assertEqual((authored.pin, authored.record), (pin, set_source.LINEAGES[DEC]))


# ---------------------------------------------------------------------------------------------------- the builder

TREE = rulesets.RULESETS['gen3rb-2026-12'].simulator_compiled_tree_sha256
FORMATS = {JUNE: 'gen3-2025-06', SEPTEMBER: 'gen3-2025-09', JANUARY: 'gen3-2027-01'}


def addresses(start, seeds):
    """Stream 0 is not a legal game, so games start at ``start`` + 1."""
    return dict(stream_start=start + 1, identity_seed_start=start, gender_root_start=start, team_start=2 * start,
                constructor_seed_start=seeds, sampling_seed_start=seeds, gender_seed=60, gender_domain=7)


def recipe(root):
    """A 200M trunk over two months and an 8M linear tail onto January, with small stand-in files."""
    def bind(name, value):
        payload = value if type(value) is bytes else json.dumps(value).encode()
        (root / name).write_bytes(payload)
        return dict(path=str(root / name), sha256=hashlib.sha256(payload).hexdigest())

    def member(name):
        pool = bind(f'{name}.npz', f'pool of {name}'.encode())
        return dict(format_id=FORMATS[name], set_source=name, root=f'/unit/{name}', constructor_pool=pool,
                    gender_policy=bind(f'{name}-gender.json', dict(provenance=dict(pool_sha256=pool['sha256']))))
    return dict(
        schema=builder.SCHEMA, mechanics_revision=REVISION,
        control_inventory=bind('inventory.json', phasec_tests.original_metadata()),
        runtime=dict(source_commit='a' * 40,
                     showdown=dict(root='/unit/showdown', commit=REVISION, compiled_tree_sha256=TREE, node=bind('node', b'not run')),
                     versions=dict(python='unit', jax='unit', numpy='unit', torch='unit', torch_cuda='unit'),
                     memory_policy=dict(environment=dict(zip(v5_worker.ENV_KEYS, ('false', None, None))), torch_fraction=None),
                     precision_policy=dict(training='bfloat16', inference='bfloat16', jax_x64=False, jax_matmul='highest',
                                           torch_matmul='high')),
        model=dict(layers=6, expert_width=2048),
        options=dict(self_moves=True, train_both_seats=True, historical_anchor_slots=8, learner_matmul_precision='high'),
        launch=dict(recipe='R2x1', lr_scaling='sqrt', lr_warmup_updates=8000),
        trunk=dict(run_id='trunk', games=200 * MILLION, out='/unit/trunk', selection_seed=1, sampling_seed=2,
                   unknown_per_10000=1500, live_per_10000=1000, addresses=addresses(10 * MILLION, 10_000),
                   formats=[dict(member(JUNE), weight=4000), dict(member(SEPTEMBER), weight=6000)]),
        specialize=dict(run_id='january', games=8 * MILLION, out='/unit/january', selection_seed=3, sampling_seed=4,
                        unknown_per_10000=1000, addresses=addresses(0, 0), format=member(JANUARY), optimizer='carry',
                        lr_schedule='carry', tail_end_lr=2.5e-5,
                        parent=dict(games=150 * MILLION, checkpoint_sha256=None)))


def pool_for(name, teams=420 * MILLION, *, seeds=None, **changes):
    """``seeds``: what the rows record; by default the range from 0, which the header states."""
    generator = set_source.set_generator(name)
    return builder.Pool(teams, dict(dict(completed_teams=teams, compiled_tree=dict(sha256=TREE), source_commit_label=REVISION,
                                         seed_start=0, set_generator=generator,
                                         set_generator_sha256=set_source.set_generator_sha256(generator)), **changes),
                        seeds or (0, teams))


class PlanBuilderTests(unittest.TestCase):
    """The full 200M declaration is built once; the refusals stop before it or use its parts."""

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name).resolve()
        cls.enterClassContext(registered(*MONTHS))
        cls.recipe, cls.profile = recipe(cls.root), phasec_tests.profile()
        cls.shared = shared_vocabulary(FORMATS[JUNE], FORMATS[SEPTEMBER])
        cls.runs = builder.build(cls.recipe, cls.profile, cls.shared, pool_of=cls.pool_of)
        cls.trunk, cls.child = (cls.runs[name][0] for name in ('trunk', 'specialize'))

    @staticmethod
    def pool_of(path):
        return pool_for(Path(path).stem)

    def changed(self, *path, value):
        """The recipe with one nested value replaced."""
        result = copy.deepcopy(self.recipe)
        target = result
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        return result

    def test_the_trunk_is_a_200m_stable_lr_mixture_on_the_shared_vocabulary(self):
        plan = self.trunk
        self.assertEqual((plan.game_offsets[-1], len(plan.iterations), plan.lr_trunk, plan.fork_tail_end_lr),
                         (200 * MILLION, 10_000, 'wsd', None))
        self.assertEqual((plan.set_source, plan.mechanics_revision), (None, REVISION))
        self.assertEqual([(f.set_source, f.weight) for f in plan.set_source_mixture.formats], [(JUNE, 4000), (SEPTEMBER, 6000)])
        self.assertEqual((plan.model.category_vocabulary_sha256, plan.model.category_vocab_size), (self.shared.binding, self.shared.size))
        self.assertNotEqual(plan.model.category_vocab_size, 916)   # not the champion's vocabulary
        self.assertEqual(set(plan.set_source_mixture.conditioning_ids),
                         {FORMATS[JUNE], FORMATS[SEPTEMBER], *mixtures.RESERVED_FORMATS})
        self.assertEqual(builder.teams_needed(plan), 420 * MILLION)

    def test_january_specializes_the_same_model_on_ids_the_trunk_trained(self):
        plan = self.child
        self.assertEqual((plan.game_offsets[-1], plan.lr_trunk, plan.fork_tail_end_lr), (8 * MILLION, None, 2.5e-5))
        self.assertEqual(plan.model, self.trunk.model)
        self.assertEqual([f.set_source for f in plan.set_source_mixture.formats], [JANUARY])
        self.assertEqual(set(plan.set_source_mixture.conditioning_ids), set(mixtures.RESERVED_FORMATS))
        self.assertFalse(FORMATS[JANUARY] in self.shared.format_ids)
        self.assertAlmostEqual(builder.peak_rate(self.trunk.train, self.recipe['launch']), 1.18e-4, delta=1e-6)
        reset = self.changed('specialize', 'lr_schedule', value='reset')
        with self.assertRaisesRegex(ValueError, 'tail_end_lr belongs to a carried schedule'):
            builder.specialize_plan(reset, self.profile, self.shared, self.trunk)
        reset['specialize']['tail_end_lr'] = None
        self.assertEqual(builder.specialize_plan(reset, self.profile, self.shared, self.trunk).lr_trunk, 'wsd')

    def test_the_folder_is_accepted_by_the_worker_and_the_launcher(self):
        from pokezero.v2_distributed import recipe_train
        from pokezero.v2_fused_state import declaration_identity
        out = self.root / 'plan'
        launches = builder.write(self.recipe, self.runs, self.profile, self.shared, out)
        self.assertEqual(json.loads((out / 'launch.json').read_text()), launches)
        self.assertIsNone(launches['specialize']['argv'])   # no parent checkpoint exists yet
        self.assertEqual(launches['specialize']['unresolved'], ['specialize.parent.checkpoint_sha256'])
        argv = launches['trunk']['argv']
        self.assertEqual(argv[argv.index('--reference-run') + 1], 'none')
        declaration = json.loads((out / 'trunk-declaration.json').read_bytes())
        self.assertEqual(v5_run._sha(declaration), launches['trunk']['declaration']['sha256'])
        self.assertEqual(json.loads((out / 'trunk-runtime.json').read_bytes())[mixtures.SHA_KEY],
                         self.trunk.set_source_mixture.sha256)
        identity = declaration_identity(declaration)
        self.assertEqual(launches['specialize']['parent'],
                         dict(games=150 * MILLION, checkpoint_sha256=None, declaration_identity=identity))
        self.assertNotIn('parent', launches['trunk'])
        # The trunk commits the declaration it trains under, whose train section the launch's --recipe replaced.
        effective = replace(self.trunk, train=recipe_train(self.trunk.train, self.recipe['launch']['recipe'])).manifest()
        self.assertNotEqual(v5_run._sha(effective), launches['trunk']['declaration']['sha256'])
        self.assertEqual(declaration_identity(effective), identity)
        ready = self.changed('specialize', 'parent', 'checkpoint_sha256', value='a' * 64)
        records = tuple(launches['specialize'][key] for key in ('declaration', 'runtime'))
        for schedule, floor in (('carry', 2.5e-5), ('reset', None)):
            ready['specialize'].update(lr_schedule=schedule, tail_end_lr=floor)
            argv = builder.launch_argv(ready, 'specialize', records, trunk_identity=identity)
            self.assertEqual(argv[argv.index('--fork-mode') + 1], 'specialize')
            self.assertEqual((argv[argv.index('--fork-parent-games') + 1], argv[argv.index('--fork-parent-identity') + 1]),
                             (str(150 * MILLION), identity))
            builder.check_argv(argv)
        with self.assertRaisesRegex(ValueError, 'names the trunk it starts from'):
            builder.launch_argv(ready, 'specialize', records)
        with self.assertRaisesRegex(ValueError, 'the launcher refuses'):
            builder.check_argv([*argv, '--fork-tail-end-lr', '1e-5'])
        with self.assertRaises(FileExistsError):
            builder.write(self.recipe, self.runs, self.profile, self.shared, out)
        self.assertTrue((out / 'launch.json').is_file())   # an existing folder is never touched

    def test_child_source_changes_only_child_runtime(self):
        out = self.root / 'source-plan'
        original = builder.write(self.recipe, self.runs, self.profile, self.shared, out)
        before = {p.name: p.read_bytes() for p in out.glob('*.json')}
        # Runtime records include absolute vocabulary paths. Rebuild at the same location.
        out.rename(self.root / 'original-source-plan')
        changed = self.changed('specialize', 'source_commit', value='b' * 40)
        builder.check_recipe(changed)
        updated = builder.write(changed, self.runs, self.profile, self.shared, out)
        self.assertEqual(changed['runtime'], self.recipe['runtime'])
        for name in ('trunk-runtime.json', 'trunk-declaration.json'):
            self.assertEqual((out / name).read_bytes(), before[name])
        previous = json.loads(before['specialize-runtime.json'])
        self.assertEqual(previous['source_commit'], self.recipe['runtime']['source_commit'])
        payload = (out / 'specialize-runtime.json').read_bytes()
        self.assertEqual(json.loads(payload), dict(previous, source_commit='b' * 40))
        digest = updated['specialize']['runtime']['sha256']
        self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
        self.assertNotEqual(digest, original['specialize']['runtime']['sha256'])

    def test_packed_child_live_is_target_only(self):
        target = dict(self.recipe['specialize']['format'], weight=3, unknown_per_10000=1500, live_per_10000=8500)
        replay = dict(self.recipe['trunk']['formats'][0], weight=1)
        child = dict(formats=[target, replay], block_games=5000, sampling_seed=4, unknown_per_10000=1500,
                     live_per_10000=self.recipe['trunk']['live_per_10000'])
        with self.assertRaisesRegex(builder.PlanError, 'replay'):
            builder.specialize_mixture(child, self.shared, self.trunk.set_source_mixture)
        replay.update(unknown_per_10000=1500, live_per_10000=0)
        builder.specialize_mixture(child, self.shared, self.trunk.set_source_mixture)
        child['live_per_10000'] = 0
        replay['live_per_10000'] = 1000
        with self.assertRaisesRegex(builder.PlanError, 'replay'):
            builder.specialize_mixture(child, self.shared, self.trunk.set_source_mixture)

    def test_a_refused_folder_is_removed(self):
        out, member = self.root / 'refused', self.recipe['trunk']['formats'][0]['constructor_pool']
        original = Path(member['path']).read_bytes()
        self.addCleanup(Path(member['path']).write_bytes, original)
        Path(member['path']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'digest differs'):
            builder.write(self.recipe, dict(trunk=self.runs['trunk']), self.profile, self.shared, out)
        self.assertFalse(out.exists())

    def test_power_smoke_launch_round_trips_through_worker_and_resume_checks(self):
        from gpu_engine.v2_fused import parse_args
        from pokezero.v2_fused_state import check_declared_learner_options
        recipe = self.changed('specialize', value=None)
        recipe['launch']['lr_warmup_updates'] = 24000
        recipe['trunk'].update(games=60_000, smoke=True, block_games=5000, row_permutation_seed=1582026, continuous_schedule=dict(
            shape='power', knee_game=90_000_000, end_game=135_000_000, end_fraction=.5,
            warmup_updates=24000, peak_lr=1.18e-4))
        runs = builder.build(recipe, self.profile, self.shared, pool_of=self.pool_of)
        out = self.root / 'power-smoke'
        builder.write(recipe, runs, self.profile, self.shared, out)
        argv = json.loads((out / 'launch.json').read_bytes())['trunk']['argv']
        document = json.loads((out / 'trunk-declaration.json').read_bytes())
        self.assertNotIn('lr_trunk', document)
        self.assertEqual(document['row_permutation_seed'], 1582026)
        self.assertEqual(document['continuous_schedule'], recipe['trunk']['continuous_schedule'])
        plan = v5_worker._declared_plan(document, self.profile, 'B0', self.shared.category)
        effective = replace(plan, train=replace(plan.train, learning_rate=builder.peak_rate(plan.train, recipe['launch'])))
        for extra in ([], ['--require-resume']):
            args = parse_args(argv + extra)
            self.assertEqual(args.checkpoint_retention.retain_every_rounds, 100)
            check_declared_learner_options(effective, lr_trunk=args.lr_trunk, fork_tail_end_lr=None,
                row_permutation_seed=args.row_permutation_seed, row_order=args.row_order, lr_decay=args.lr_decay,
                warmup_updates=args.lr_start.warmup_updates, checkpoint_retention=args.checkpoint_retention)
        for changed in (dict(lr_trunk='wsd'), dict(row_permutation_seed=None), dict(continuous_schedule={})):
            with self.assertRaises(ValueError):
                v5_worker._declared_plan(dict(document, **changed), self.profile, 'B0', self.shared.category)
        recipe['trunk']['continuous_schedule']['peak_lr'] *= 2
        with self.assertRaisesRegex(ValueError, 'peak_lr'):
            builder.trunk_plan(recipe, self.profile, self.shared)

    def test_a_trunk_alone_is_a_complete_recipe(self):
        with mock.patch.object(builder, 'trunk_plan', return_value=self.trunk):
            runs = builder.build(self.changed('specialize', value=None), self.profile, self.shared, pool_of=self.pool_of)
        self.assertEqual(list(runs), ['trunk'])

    def test_weights_and_format_id_rates_are_refused_unless_clean(self):
        for path, value, message in ((('trunk', 'formats', 0, 'weight'), 3999, 'add up to 10000'),
                                     (('trunk', 'formats', 0, 'weight'), 4000., 'add up to 10000'),
                                     (('trunk', 'formats', 0, 'weight'), 0, 'add up to 10000'),
                                     (('trunk', 'unknown_per_10000'), 0, 'must train both rows'),
                                     (('trunk', 'live_per_10000'), 0, 'must train both rows'),
                                     (('trunk', 'live_per_10000'), 8500, 'leaves some games their own format id')):
            with self.subTest(path=path, value=value), self.assertRaisesRegex(ValueError, message):
                builder.trunk_mixture(self.changed(*path, value=value)['trunk'], self.shared)
        for value in (10_000, -1, True):
            with self.subTest(child=value), self.assertRaisesRegex(ValueError, '0..9999'):
                builder.specialize_mixture(self.changed('specialize', 'unknown_per_10000', value=value)['specialize'], self.shared,
                                           self.trunk.set_source_mixture)
        only_unknown = replace(self.trunk.set_source_mixture, live_per_10000=0)
        with self.assertRaisesRegex(ValueError, 'never trains'):
            builder.specialize_mixture(self.recipe['specialize'], self.shared, only_unknown)

    def test_unregistered_sources_and_mismatched_mechanics_are_refused(self):
        unknown = self.changed('trunk', 'formats', 0, 'set_source', value='sets-00000000')
        with self.assertRaisesRegex(ValueError, 'no declarable lineage'):
            builder.trunk_plan(unknown, self.profile, self.shared)
        for revision in (OTHER_REVISION, None):
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, 'no declarable mechanics|no rule set'):
                builder.trunk_plan(self.changed('mechanics_revision', value=revision), self.profile, self.shared)
        with self.assertRaisesRegex(ValueError, "not that of rule set 'gen3rb-2025-06'"):
            builder.trunk_plan(self.changed('runtime', 'showdown', 'compiled_tree_sha256', value='0' * 64), self.profile, self.shared)
        # A lineage without a rule set on these mechanics is not enough.
        with mock.patch.object(rulesets, '_RECORDS', rulesets._RECORDS[:2]), \
                mock.patch.object(rulesets, '_PINNED_SHA256', rulesets._PINNED_SHA256[:2]):
            with self.assertRaisesRegex(ValueError, 'no rule set'):
                builder.trunk_plan(self.recipe, self.profile, self.shared)

    def test_the_recipe_has_exactly_its_keys_and_supported_lengths(self):
        cases = ((('trunk', 'games'), 199 * MILLION, 'declared to one of'), (('trunk', 'games'), 200 * MILLION + 1, 'whole number'),
                 (('trunk', 'formats'), self.recipe['trunk']['formats'][:1], 'at least two'), (('note',), 'x', 'unexpected'),
                 (('schema',), 'other', 'schema'), (('launch', 'lr_warmup_updates'), 0, 'warmup'),
                 (('specialize', 'optimizer'), 'keep', 'one of'), (('specialize', 'run_id'), 'trunk', 'its own run id'),
                 (('specialize', 'format', 'format_id'), FORMATS[JUNE], 'names one set source'))
        for path, value, message in cases:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                builder.check_recipe(self.changed(*path, value=value))

    def test_a_child_needs_a_gate_a_supported_tail_and_fresh_addresses(self):
        cases = ((('parent', 'games'), 90 * MILLION, 'trunk gate'), (('games',), 5 * MILLION, 'linear tail lasts'),
                 (('tail_end_lr',), 1., 'end LR'), (('tail_end_lr',), None, 'exactly one'),
                 (('addresses',), addresses(10 * MILLION, 0), 'reuses'))
        for path, value, message in cases:
            with self.subTest(path=path, value=value), self.assertRaisesRegex(ValueError, message):
                builder.specialize_plan(self.changed('specialize', *path, value=value), self.profile, self.shared, self.trunk)

    def test_pools_must_match_reach_the_last_team_and_name_their_generator(self):
        members, showdown = self.recipe['trunk']['formats'], self.recipe['runtime']['showdown']
        needed = builder.teams_needed(self.trunk)
        good = [pool_for(JUNE), pool_for(SEPTEMBER)]
        builder.check_pools(members, good, needed, showdown, 'unit')
        short = 420 * MILLION - 1
        cases = (([good[0], pool_for(SEPTEMBER, short)], 'same number of teams'),
                 ([pool_for(JUNE, short), pool_for(SEPTEMBER, short)], 'its pools hold'),
                 (good[::-1], 'drawn by generator'),
                 ([good[0], pool_for(SEPTEMBER, set_generator=None)], 'drawn by generator'),
                 ([good[0], pool_for(SEPTEMBER, compiled_tree=dict(sha256='0' * 64))], 'simulator build'),
                 ([good[0], pool_for(SEPTEMBER, source_commit_label='b' * 40)], 'b' * 40))
        for pools, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                builder.check_pools(members, pools, needed, showdown, 'unit')

    def test_a_pool_is_counted_from_its_rows(self):
        def save(name, stated, seeds=(7, 8, 9), dtype=np.uint32):
            header = np.frombuffer(json.dumps(dict(completed_teams=stated)).encode(), dtype=np.uint8)
            ledger = {} if seeds is None else dict(seeds=np.array(seeds, dtype))
            np.savez(self.root / name, level=np.ones((3, 6), np.uint8), metadata_utf8=header, **ledger)
            return self.root / name
        pool = builder.read_pool(save('three.npz', 3))
        self.assertEqual((pool.teams, pool.seeds), (3, (7, 10)))
        with self.assertRaisesRegex(ValueError, 'holds 3 teams'):
            builder.read_pool(save('four.npz', 4))
        for index, (seeds, dtype, message) in enumerate((
                (None, None, 'no seed ledger'), ((7, 8), np.uint32, 'no seed ledger'), ((7, 8, 9), np.float64, 'no seed ledger'),
                ((7, 9, 10), np.uint32, 'not contiguous'), ((9, 8, 7), np.uint32, 'not contiguous'),
                ((7, 7, 7), np.uint32, 'not contiguous'), ((2**32 - 1, 0, 1), np.uint32, 'not contiguous'))):
            with self.subTest(seeds=seeds, dtype=dtype), self.assertRaisesRegex(ValueError, message):
                builder.read_pool(save(f'ledger-{index}.npz', 3, seeds, dtype))

    def test_a_plain_pool_without_its_true_seed_range_is_never_compared(self):
        self.assertEqual(builder.pool_seeds(pool_for(JUNE, 10, seed_start=5, seeds=(5, 15)), 'unit'), (5, 15))
        missing = pool_for(JUNE, 10)
        del missing.header['seed_start']
        for pool in (missing, *(pool_for(JUNE, 10, seed_start=start) for start in (None, '0', 0., False, -1, 2**32 - 9)),
                     pool_for(JUNE, 0)):
            with self.subTest(header=pool.header.get('seed_start')), self.assertRaisesRegex(ValueError, 'no valid seed range'):
                builder.pool_seeds(pool, 'unit')
        for seeds in ((1, 11), (0, 9)):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, 'but its rows record'):
                builder.pool_seeds(pool_for(JUNE, 10, seeds=seeds), 'unit')

        # The whole build refuses it too, and compares true ranges: a child on the trunk's own month and seeds.
        def build(pool_of, child=self.child, value=self.recipe):
            with mock.patch.object(builder, 'trunk_plan', return_value=self.trunk), \
                    mock.patch.object(builder, 'specialize_plan', return_value=child):
                return builder.build(value, self.profile, self.shared, pool_of=pool_of)

        def without_start(path):
            pool = self.pool_of(path)
            if Path(path).stem == SEPTEMBER:
                del pool.header['seed_start']
            return pool
        with self.assertRaisesRegex(ValueError, "'gen3-2025-09' pool: its header states no valid seed range"):
            build(without_start)
        with self.assertRaisesRegex(ValueError, 'but its rows record'):
            build(lambda path: pool_for(Path(path).stem, seeds=(1, 420 * MILLION + 1)))
        member = {key: value for key, value in self.recipe['trunk']['formats'][0].items() if key != 'weight'}
        same_month = self.changed('specialize', 'format', value=member)
        self.assertEqual(list(build(self.pool_of, value=same_month)), ['trunk', 'specialize'])   # its rows stop at the trunk's
        shifted = iter((0, 0, 16 * MILLION))   # the child's file starts at a seed the trunk's rows reach
        with self.assertRaisesRegex(ValueError, 'that .* also draws'):
            def shifted_pool(path):
                start = next(shifted)
                return pool_for(Path(path).stem, seed_start=start, seeds=(start, start + 420 * MILLION))
            build(shifted_pool, value=same_month)

    def test_a_gender_policy_belongs_to_its_pool(self):
        members = copy.deepcopy(self.recipe['trunk']['formats'])
        members[0]['gender_policy'] = members[1]['gender_policy']
        with self.assertRaisesRegex(ValueError, 'another pool'):
            builder.check_genders(members, 'unit')
        members[0]['gender_policy'] = None
        with self.assertRaisesRegex(ValueError, 'needs its pool'):
            builder.check_genders(members, 'unit')

    def test_the_recipe_vocabularies_are_the_mixtures(self):
        """v5_phasec builds a mixture on the vocabularies it names, and on no others."""
        mixture, arguments = self.trunk.set_source_mixture, dict(arm='B')
        good = self.profile.configurations(self.shared.labels, category_vocabulary=self.shared.category,
                                           set_source_mixture=mixture, **arguments)
        self.assertEqual(good['model'].category_vocab_size, self.shared.size)
        other = shared_vocabulary(FORMATS[JUNE])
        with self.assertRaisesRegex(ValueError, 'category vocabulary is not the shared one'):
            self.profile.configurations(self.shared.labels, category_vocabulary=other.category, set_source_mixture=mixture, **arguments)
        with self.assertRaisesRegex(ValueError, 'label vocabulary is not the shared one'):
            self.profile.configurations(phasec_tests.vocabulary(), category_vocabulary=self.shared.category,
                                        set_source_mixture=mixture, **arguments)
        with self.assertRaisesRegex(ValueError, 'exclusive'):
            self.profile.configurations(self.shared.labels, category_vocabulary=self.shared.category, set_source=DEC,
                                        set_source_mixture=mixture, **arguments)
        with self.assertRaisesRegex(ValueError, 'original category size differs'):   # undeclared runs are unchanged
            self.profile.configurations(self.shared.labels, category_vocabulary=self.shared.category, **arguments)


if __name__ == '__main__':
    unittest.main()
