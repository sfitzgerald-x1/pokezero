"""Source-level contracts and mutations; no serving qualification is asserted."""
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_data as data
from gpu_engine import v5_reply_calculator as calc


def fixture(*, calculator=False, roles=('train', 'validation', 'holdout'), purpose='authored'):
    from pokezero.posterior_law_flag import run_declaration
    from pokezero import v5_calc, v5_calc_model
    calc_declaration = v5_calc_model.declaration(dict(version=v5_calc.VERSION,
        rung=dict(v5_calc_model.RUNG_DEFAULT), normalisation_sha256=v5_calc.normalisation_sha256(),
        tables_sha256='2'*64), width=32)
    target = dict(recipe=calc.RECIPE, mode='diagnostic', platform='cpu', device_class='cpu',
        precision='float32', matmul_precision='highest', chunk=64, tail_padding='repeat-first-row',
        zero_policy=calc.ZERO_POLICY, jax='fixture', jaxlib='fixture', kernel_sha256='1'*64,
        tables_sha256='2'*64, qualification_sha256=None)
    view = dict(schema=c.VIEW_SCHEMA, view='b', source_archive_sha256='3'*64,
        resources=dict(source_sha256='a'*64, dex_sha256='b'*64, encoder_binding='d'*64, adapter_binding='e'*64,
                       reconstruction_sha256='c'*64),
        checkpoint_sha256='4'*64, category_vocabulary_sha256='5'*64, category_vocab_size=100,
        label_vocabulary_sha256='6'*64, self_moves=True, set_posterior_law=3,
        law_sha256=run_declaration(3)[1], law_prior_sha256='7'*64, law_evidence='protocol-root-peer', gender_blind=True,
        bench_order='reconstructed-request', calculator=calc_declaration if calculator else None,
        preparation=target if calculator else None, fitting_population=c.FITTING_POPULATION, censors=list(c.CENSORS))
    games = [dict(ordinal=i, origin='human', native_id=f'game-{i}', game_id=f'human:game-{i}',
        source_index=i, source_sha256=hashlib.sha256(str(i).encode()).hexdigest(), input_sha256='0'*64, imputations=1, role=role,
        canonical_sha256=hashlib.sha256(('canonical-'+str(i)).encode()).hexdigest(), trajectory_sha256=None,
        seed=None, split_group=f'human:game-{i}') for i, role in enumerate(roles)]
    doc = dict(schema=c.SCHEMA, binding=view, purpose=purpose, roles=list(c.ROLES), clusters=[], games=games)
    if calculator:  # calculator-on declarations exist only as prepared feature repacks
        doc.update(purpose='prepared', repack=dict(schema=c.REPACK_SCHEMA, source_dataset_sha256='8'*64,
            source_manifest_sha256='9'*64, source_content_sha256=['a'*64]*len(games)))
    raw = c.canonical(doc)
    return data.Dataset(raw, hashlib.sha256(raw).hexdigest(), view)


def arrays(dataset, ordinal=0, n=3):
    from pokezero.v5_model import TOKEN_ROLES
    doc = dataset.read(); view = doc['binding']
    result = {key: np.zeros((n,)+shape, dtype) for key, (shape, dtype) in c.row_layout(view).items()}
    result['token_type_ids'][:] = TOKEN_ROLES
    result['attention_mask'][:] = True
    result['legal_action_mask'][:, :2] = True
    result['switch_targets'][:] = -1
    result['decision'][:] = np.arange(n)
    result['game'][:] = ordinal
    result['replay'][:] = doc['games'][ordinal]['source_index']
    result['opponent_type'][:] = 1
    for i in range(n):
        result['row_id'][i] = np.frombuffer(c.row_id(doc['games'][ordinal]['game_id'], 0, i, 0), np.uint8)
    return result


def qualification(target):
    """An authored loaded-executable qualification document for a production target."""
    from gpu_engine import v5_reply_repack
    return dict(schema='pokezero.reply.calculator-qualification.v2',
        target={k: v for k, v in target.items() if k != 'qualification_sha256'},
        scope='loaded-executable-preparer/full-server', passed=True, evidence_sha256='9'*64,
        preparer_sha256=hashlib.sha256(Path(v5_reply_repack.__file__).read_bytes()).hexdigest(),
        serving_sha256='8'*64, executable_sha256='7'*64, executable_identity_sha256='6'*64)


def census(values):
    partial = np.isin(values['censor'], [c.CENSORS.index(k) for k in c.PARTIAL_CENSORS])
    n = len(partial)
    return dict(attempted=n, encoded=n, discarded=0, filtered=0, fitting=n,
                full=n-int(partial.sum()), partial=int(partial.sum()), causes={}, count_known=True)


class DeclarationTests(unittest.TestCase):
    def test_complete_namespace_and_binding(self):
        ds = fixture()
        self.assertEqual(ds.read()['roles'], list(c.ROLES))
        for key in ds.expected_binding:
            if key == 'calculator': value = {'changed': True}
            elif key == 'preparation': value = {}
            else: value = None
            wrong = ds.read(); wrong['binding'][key] = value
            raw = c.canonical(wrong)
            with self.subTest(key=key), self.assertRaises(c.DatasetError):
                c.declaration(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_binding=ds.expected_binding)

    def test_duplicate_game_content_or_noncanonical_group_refuses(self):
        ds = fixture()
        for key in ('game_id', 'source_sha256', 'split_group'):
            doc = ds.read(); doc['games'][1][key] = doc['games'][0][key]
            raw = c.canonical(doc)
            with self.subTest(key=key), self.assertRaises(c.DatasetError):
                data.Dataset(raw, hashlib.sha256(raw).hexdigest(), ds.expected_binding)

    def test_native_archive_identity_is_case_sensitive_not_a_file_path(self):
        native = 'capture/arm:STAGE:0001.a0'
        self.assertEqual(c.game_identity('fp', native), 'fp:'+native)
        self.assertNotEqual(c.game_identity('fp', native), c.game_identity('fp', native.lower()))
        for bad in ('', 'bad\nidentity', '../escape', 'native?query'):
            with self.assertRaises(c.DatasetError): c.game_identity('fp', bad)

    def test_widened_native_identity_keeps_every_previously_accepted_identity(self):
        import random, re
        old = '[A-Za-z0-9][A-Za-z0-9_.:/-]{0,255}'
        alphabet = 'Aa0_.:/-+?# \n\\%@'
        rng = random.Random(0)
        samples = ['capture/arm:STAGE:0001.a0', 'gen3randombattle-1234567890', 'v2f-5af1dd1c7b:E_D1h:0000.a0',
                   'archive/v2e-cpu-r2-20261111/screen-r2:x', 'a'*256]
        samples += [rng.choice('Aa0') + ''.join(rng.choice(alphabet) for _ in range(rng.randrange(0, 12)))
                    for _ in range(20000)]
        for native in samples:
            if re.fullmatch(old, native):  # accepted on 2be24ec0: byte-identical identity now
                self.assertEqual(c.game_identity('fp', native), 'fp:' + native)
                self.assertEqual(c.game_identity('human', native), 'human:' + native)
        plus = 'v2c-14106444bf:S+M+T:0001.a0'
        self.assertIsNone(re.fullmatch(old, plus))
        self.assertEqual(c.game_identity('fp', plus), 'fp:' + plus)
        self.assertNotEqual(c.game_identity('fp', plus), c.game_identity('fp', plus.replace('+', '-')))
        for bad in ('+leading', 'a'*257, 'with space', 'tab\there', 'q?x', 'h#x', 'back\\slash', 'pct%20', 'at@x', '../escape', ''):
            with self.subTest(bad=bad), self.assertRaises(c.DatasetError): c.game_identity('fp', bad)

    def test_legacy_cache_index_is_not_a_game_identity(self):
        ds = fixture(); doc = ds.read()
        doc['games'][1]['source_index'] = doc['games'][0]['source_index']
        raw = c.canonical(doc)
        accepted = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), ds.expected_binding)
        self.assertNotEqual(accepted.read()['games'][0]['game_id'], accepted.read()['games'][1]['game_id'])

    def test_seed_cluster_roles_are_checked_before_any_rows(self):
        ds = fixture(); doc = ds.read()
        seeds = [[1, 4], [2, 5]]; group = 'seed:'+c.sha(seeds)
        doc['clusters'] = [dict(id=group, seeds=seeds, members=['fp:game-0', 'fp:game-1'])]
        for i in (0, 1):
            doc['games'][i].update(origin='fp', game_id='fp:game-'+str(i), source_index=0, seed=seeds[i],
                canonical_sha256=None, trajectory_sha256=c.sha(['trajectory', i]), split_group=group)
        raw = c.canonical(doc)
        with self.assertRaisesRegex(c.DatasetError, 'crosses'):
            data.Dataset(raw, hashlib.sha256(raw).hexdigest(), ds.expected_binding)
        doc['games'][1]['role'] = 'train'; raw = c.canonical(doc)
        self.assertEqual(data.Dataset(raw, hashlib.sha256(raw).hexdigest(), ds.expected_binding).read(), doc)
        doc['clusters'][0]['seeds'][1] = seeds[0]; raw = c.canonical(doc)
        with self.assertRaises(c.DatasetError): data.Dataset(raw, hashlib.sha256(raw).hexdigest(), ds.expected_binding)

    def test_raw_digest_and_bounded_json(self):
        ds = fixture()
        with self.assertRaises(c.DatasetError): data.Dataset(ds.raw, 'a'*64, ds.expected_binding)
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}', b'['*18+b'0'+b']'*18, b'\xff', b'{'):
            with self.subTest(raw=raw), self.assertRaises(c.DatasetError): c.document(raw)
        with self.assertRaises(c.DatasetError): c.document(b' '*(c.MAX_DOCUMENT+1))


class RowTests(unittest.TestCase):
    def check(self, values, ds=None):
        ds = ds or fixture()
        return c.rows(values, dataset=ds.read(), source_ordinals=[0], role='train')

    def test_three_partial_targets_and_full_label_have_one_vocabulary(self):
        ds = fixture(); values = arrays(ds, n=4)
        for i, name in enumerate(c.PARTIAL_CENSORS, 1):
            values['censor'][i] = c.CENSORS.index(name); values['label'][i] = -1
        fit, partial = self.check(values, ds)
        self.assertTrue(fit.all()); self.assertEqual(partial.tolist(), [False, True, True, True])
        for i in range(1, 4):
            wrong = copy.deepcopy(values); wrong['kind'][i] = 1; wrong['forced'][i] = True
            wrong['legal_action_mask'][i] = [False]*4 + [True]*5
            with self.assertRaises(c.DatasetError): self.check(wrong, ds)

    def test_shape_dtype_role_category_sentinel_and_duplicate_identity_mutations(self):
        values = arrays(fixture())
        changes = [dict(numeric_features=values['numeric_features'][:1]),
            dict(label=np.full(3, -2, np.int64)), dict(censor=np.full(3, 99, np.int64)),
            dict(token_type_ids=np.zeros((3, 29), np.int32)),
            dict(attention_mask=np.zeros((3, 29), bool)),
            dict(categorical_ids=np.full((3, 29, 41), 100, np.int32)),
            dict(label=np.ones(3, np.float32)), dict(row_id=np.zeros((3, 32), np.uint8)),
            dict(numeric_features=np.full((3, 29, 132), np.nan, np.float32))]
        for changeset in changes:
            with self.subTest(keys=list(changeset)), self.assertRaises(c.DatasetError):
                self.check(dict(values, **changeset))
        wrong = copy.deepcopy(values)
        for key in wrong: wrong[key][1] = wrong[key][0]
        with self.assertRaisesRegex(c.DatasetError, 'duplicate'): self.check(wrong)

    def test_calculator_complete_declared_axes(self):
        ds = fixture(calculator=True); values = arrays(ds)
        self.assertEqual(len([k for k in values if k.startswith('v5_calc.')]), 18)
        self.check(values, ds)
        for key in list(values):
            if not key.startswith('v5_calc.'): continue
            wrong = dict(values); del wrong[key]
            with self.subTest(missing=key), self.assertRaises(c.DatasetError): self.check(wrong, ds)
        wrong = dict(values); wrong['v5_calc.index.own_active'] = np.full(3, 6, np.int32)
        with self.assertRaises(c.DatasetError): self.check(wrong, ds)

    def test_npz_headers_are_bounded_before_allocation(self):
        import zipfile
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(descr='<f4', fortran_order=False, shape=(2**40,)))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as archive: archive.writestr('bad.npy', header.getvalue())
        with self.assertRaises(c.DatasetError): data.read_arrays(buffer.getvalue())
        with self.assertRaises(c.DatasetError): data.read_arrays(b'not a zip')


class TargetTests(unittest.TestCase):
    def test_correctly_hashed_cpu_recipe_is_never_gpu_qualification(self):
        target = fixture(calculator=True).expected_binding['preparation']
        calc.validate_target(target)
        proof = c.canonical(dict(target=target, passed=True))
        with self.assertRaises(calc.CalculatorError):
            calc.require_fit_target(target, expected_target=target, qualification=proof)
        wrong = dict(target, mode='production', qualification_sha256=hashlib.sha256(proof).hexdigest())
        with self.assertRaises(calc.CalculatorError): calc.validate_target(wrong)

    def test_production_target_requires_full_serving_scope_not_a_small_recipe(self):
        from unittest.mock import patch
        target = fixture(calculator=True).expected_binding['preparation']
        target = dict(target, mode='production', platform='cuda', device_class='test-accelerator')
        proof = qualification(target)
        raw = c.canonical(proof); target['qualification_sha256'] = hashlib.sha256(raw).hexdigest()
        # No accelerator discovery is performed by the consumption boundary.
        with patch('jax.devices', side_effect=AssertionError('device discovery')):
            calc.require_fit_target(target, expected_target=target, qualification=raw)
        legacy = {k: v for k, v in proof.items() if k not in ('executable_sha256', 'executable_identity_sha256')}
        for changed in (dict(proof, scope='small-aot-function'), dict(proof, scope='public-jit-preparer/full-server'),
                        dict(legacy, scope='public-jit-preparer/full-server'), legacy,
                        dict(proof, preparer_sha256=hashlib.sha256(Path(calc.__file__).read_bytes()).hexdigest())):
            raw = c.canonical(changed); target['qualification_sha256'] = hashlib.sha256(raw).hexdigest()
            with self.subTest(changed=sorted(changed.items())), self.assertRaises(calc.CalculatorError):
                calc.require_fit_target(target, expected_target=target, qualification=raw)

    def test_gpu_qualification_probe_is_not_a_fitting_capability(self):
        target = fixture(calculator=True).expected_binding['preparation']
        target = dict(target, platform='cuda', device_class='test-accelerator')
        calc.validate_target(target)
        with self.assertRaises(calc.CalculatorError):
            calc.require_fit_target(target, expected_target=target, qualification=b'{}')

    def test_no_implicit_execution_platform(self):
        with self.assertRaises(calc.CalculatorError): calc.Calculator({})


class IdentityMutationTests(unittest.TestCase):
    def declare(self, doc):
        raw = c.canonical(doc)
        return data.Dataset(raw, hashlib.sha256(raw).hexdigest(), doc['binding'])

    def test_canonical_human_duplicates_with_distinct_aliases_and_framing(self):
        base = '|player|p1|Alice\n|turn|1\n|move|p1a: A|Tackle|p2a: B'
        for second in (base+'\n', base.replace('\n', '\r\n'),
                       'ignored framing\n'+base+'\n|request|{}\n'):
            self.assertNotEqual(hashlib.sha256(base.encode()).hexdigest(), hashlib.sha256(second.encode()).hexdigest())
            self.assertEqual(c.human_content(base), c.human_content(second))
            for roles in (('train', 'train'), ('train', 'validation')):
                doc = fixture(roles=roles).read()
                for game, log in zip(doc['games'], (base, second)):
                    game.update(source_sha256=hashlib.sha256(log.encode()).hexdigest(), canonical_sha256=c.human_content(log))
                with self.assertRaisesRegex(c.DatasetError, 'canonical human'): self.declare(doc)

    def test_real_archive_reader_original_and_wrapped_copy_share_trajectory(self):
        from test_fp_journal_archive import JournalArchiveTests
        from gpu_engine import fp_journal_archive as archive
        fixture_case = JournalArchiveTests(); fixture_case.setUp()
        try:
            original = dict(fixture_case.row)
            first = archive.load_replay_bundle(original)
            path = Path(original['journal_path']).with_name('wrapped.json')
            path.write_text(json.dumps({'source_game': fixture_case.game}))
            wrapped = dict(original, game_id='other:alias', journal_path=str(path), game_pointer='/source_game',
                           journal_file_sha256=archive.file_sha256(path))
            second = archive.load_replay_bundle(wrapped)
            self.assertEqual(c.trajectory(first), c.trajectory(second))
            self.assertNotEqual(original['journal_file_sha256'], wrapped['journal_file_sha256'])
            doc = fixture(roles=('train', 'train')).read(); seeds = [[102, 202]]; group = 'seed:'+c.sha(seeds)
            for game, row in zip(doc['games'], (original, wrapped)):
                name = c.game_identity('fp', row['game_id'])
                game.update(origin='fp', native_id=row['game_id'], game_id=name, split_group=group, seed=seeds[0],
                    canonical_sha256=None, trajectory_sha256=c.trajectory(first), source_sha256=row['journal_file_sha256'])
            doc['clusters'] = [dict(id=group, seeds=seeds, members=sorted(g['game_id'] for g in doc['games']))]
            with self.assertRaisesRegex(c.DatasetError, 'trajectory'): self.declare(doc)
            doc['games'][1]['role'] = 'excluded'
            self.declare(doc)  # already-excluded wrapped copy cannot become eligible
            doc['games'][1].update(role='train', trajectory_sha256='d'*64)
            self.declare(doc)  # distinct trajectories, explicitly frozen same-seed membership
            doc['clusters'][0]['members'].pop()
            with self.assertRaisesRegex(c.DatasetError, 'membership'): self.declare(doc)
            doc['clusters'][0]['members'] = sorted(g['game_id'] for g in doc['games'])
            for g in doc['games']: g.update(role='excluded', trajectory_sha256=None)
            self.declare(doc)
            for g in doc['games']: g['role'] = 'train'
            with self.assertRaises(c.DatasetError): self.declare(doc)
        finally: fixture_case.doCleanups()

    def test_equivalent_captures_in_other_evidence_formats_cannot_both_fit(self):
        """Short vs full request digests, and owner turns present vs absent: both read, one fits."""
        from test_fp_journal_archive import JournalArchiveTests
        from gpu_engine import fp_journal_archive as archive
        fixture_case = JournalArchiveTests(); fixture_case.setUp()
        try:
            original = dict(fixture_case.row); first = archive.load_replay_bundle(original)
            root = Path(original['journal_path']).parent
            full = json.loads(json.dumps(fixture_case.game))
            for entry in full['opponent_moves']: entry['request_sha256'] = entry['request_sha256'] + 'f'*52
            (root/'full.json').write_text(json.dumps(full))
            full_row = dict(original, game_id='other:full', journal_path=str(root/'full.json'),
                            journal_file_sha256=archive.file_sha256(root/'full.json'))
            telemetry = Path(original['telemetry_path']).read_text().splitlines()
            (root/'turnless.jsonl').write_text('\n'.join(json.dumps({k: v for k, v in json.loads(x).items() if k != 'turn'})
                                                         for x in telemetry if x.strip())+'\n')
            turnless_row = dict(original, game_id='other:turnless', telemetry_path=str(root/'turnless.jsonl'),
                                telemetry_sha256=archive.file_sha256(root/'turnless.jsonl'))
            c.eligible_representation(first)  # the frozen inventory's one representation
            for variant, reason in ((full_row, '12-hex'), (turnless_row, 'owner turns')):
                second = archive.load_replay_bundle(variant)  # the reader supports both evidence formats
                self.assertNotEqual(c.trajectory(first), c.trajectory(second))
                with self.assertRaisesRegex(c.DatasetError, reason): c.eligible_representation(second)
                doc = fixture(roles=('train', 'train')).read(); seeds = [[102, 202]]; group = 'seed:'+c.sha(seeds)
                for game, row, bundle in zip(doc['games'], (original, variant), (first, second)):
                    game.update(origin='fp', native_id=row['game_id'], game_id=c.game_identity('fp', row['game_id']),
                        split_group=group, seed=seeds[0], canonical_sha256=None, trajectory_sha256=c.trajectory(bundle),
                        source_sha256=row['journal_file_sha256'])
                doc['clusters'] = [dict(id=group, seeds=seeds, members=sorted(g['game_id'] for g in doc['games']))]
                doc['games'][1]['role'] = 'excluded'
                self.declare(doc)  # the other representation may enter only as excluded (zero rows)
        finally: fixture_case.doCleanups()

    def test_diagnostic_arrays_cannot_be_promoted_under_valid_production_target(self):
        diagnostic = fixture(calculator=True); values = arrays(diagnostic)
        doc = diagnostic.read(); doc['purpose'] = 'prepared'
        target = doc['binding']['preparation']; target.update(mode='production', platform='cuda', device_class='test-accelerator')
        proof = qualification(target)
        raw = c.canonical(proof); target['qualification_sha256'] = hashlib.sha256(raw).hexdigest()
        production = self.declare(doc)
        calc.require_fit_target(target, expected_target=target, qualification=raw)
        c.rows(values, dataset=doc, source_ordinals=[0], role='train')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(c.DatasetError, 'raw arrays'):
                data.save_shard(Path(directory)/'build', values, dataset=production, ordinal=0, census=census(values))
        with self.assertRaises(calc.CalculatorError): calc.PreparedFeatures()
        from gpu_engine.v5_reply_prepare import PreparedSource
        with self.assertRaises(c.DatasetError): PreparedSource()

    def test_calculator_target_is_read_only_and_detached(self):
        # Mock only construction: exercise the actual frozen public property.
        from dataclasses import FrozenInstanceError
        instance = object.__new__(calc.Calculator)
        target = fixture(calculator=True).expected_binding['preparation']
        object.__setattr__(instance, '_target_raw', c.canonical(target))
        inspected = instance.target; inspected['mode'] = 'production'
        self.assertEqual(instance.target, target)
        with self.assertRaises(FrozenInstanceError): instance.target = inspected


if __name__ == '__main__': unittest.main()
