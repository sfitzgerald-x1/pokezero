"""PromotionTests uses only stdlib. ActorTests runs with the CPU engine dependencies."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('promotion', ROOT / 'src/pokezero/multimeta_promotion.py')
promotion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(promotion)


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.panel = dict(latest='latest', own={w: f'id{i}' for i, w in enumerate(
                              [*map(str, range(6)), *sorted(promotion.REPLAY)])},
                          unknown=[*sorted(promotion.REPLAY), 'excluded'], excluded='excluded',
                          candidate='a'*64, parent='b'*64, opponents=['8'*64, 'c'*64])
        self.rows = []
        self.by_world = {}

        def actor(digest, token):
            return dict(archive_sha256=digest, conditioning_id=token, trained_from=[], run_id='unit-' + digest[0],
                        plan_arm='B0', checkpoint_sha256=digest, declaration_sha256=digest, runtime_sha256=digest,
                        set_source_mixture_sha256=digest, pool_sha256=digest, trained_formats=['x', 'y'])

        def receipt(world, token, who, other):
            games = [[i, seat, 1, False, seat if who == 'candidate' else 2]
                     for i in range(10) for seat in range(2)]
            return dict(schema='pokezero.mixture_evaluation_receipt.v1', ruleset=world, first_cluster=0,
                        candidate=actor(self.panel[who], token), bank_sha256='d'*64, ruleset_sha256='e'*64,
                        opponent=actor(other, token), max_requests=2,
                        clusters=10, games=games, result=dict(games=20, ci90=[0, 0]),
                        bank_checked_against_training_seeds=True, bank_unchecked_reasons=[])

        for world, token in [*self.panel['own'].items(), *dict.fromkeys(self.panel['unknown'], 'unknown').items(),
                             ('latest', 'live/latest')]:
            for who in ('candidate', 'parent'):
                rows = [receipt(world, token, who, other) for other in self.panel['opponents']]
                self.by_world[world if token != 'unknown' else world + '/unknown', who] = rows
                self.rows.extend(rows)
        self.direct = receipt('latest', 'live/latest', 'candidate', self.panel['parent'])

    def run_gate(self):
        return promotion.evaluate(self.panel, self.rows, self.direct, samples=101, seed=42, confirm=False)

    def test_pass_and_scoring(self):
        report = self.run_gate()
        self.assertEqual(report['decision'], 'SYNTHETIC_PASS')
        self.assertEqual(report['macros']['own']['lower'], 50)
        cells = {(r['ruleset'], r['conditioning_id']): r for r in report['cells']}
        self.assertEqual((len(cells), len({w for w, _ in cells})), (14, 11))
        self.assertEqual(cells['gen3rb-2026-03', 'unknown']['confidence'], 1 - .05/13)
        self.assertEqual(report['direct']['estimate'], 100)
        self.assertEqual(cells['0', 'id0']['seeds'], 10)
        self.assertEqual(promotion.game_score(0, True, None), 0)
        self.assertEqual(promotion.game_score(0, False, 1), 0)

    def test_failed_gates(self):
        for row in self.rows:
            for game in row['games']:
                game[-1] = 2
        for world in ('latest', '0', 'gen3rb-2026-03/unknown'):
            for row in self.by_world[world, 'candidate']:
                for game in row['games']:
                    game[-1] = 1 - game[1]
        for game in self.direct['games']:
            game[-1] = 2
        report = self.run_gate()
        self.assertEqual(report['decision'], 'REJECT')
        self.assertEqual(set(report['failed_gates']),
                         {'latest/live/latest.score', '0/id0.score', 'gen3rb-2026-03/unknown.score', 'own', 'unknown', 'direct.score'})

    def test_cluster_resampling_and_bounds(self):
        for row in [self.direct, *self.by_world['latest', 'candidate']]:
            for game in row['games'][:8]:
                game[-1] = 1 - game[1]
        report = self.run_gate()
        self.assertEqual(report, self.run_gate())
        self.assertEqual(next(r for r in report['cells'] if r['ruleset'] == 'latest')['estimate'], 10)
        self.assertEqual(set(report['failed_gates']), {'latest/live/latest.score', 'direct.lower'})
        self.assertEqual(report['direct']['lower'] % 10, 0)

    def test_caps_and_single_cell(self):
        for w in ('latest', *self.panel['own']):
            self.by_world[w, 'candidate'][0]['games'][0][2:] = [2, True, None]
        for row in self.by_world['gen3rb-2026-03/unknown', 'candidate']:
            for game in row['games']:
                game[-1] = 2
            row['games'][0][-1] = 1
        failed = self.run_gate()['failed_gates']
        for name in ('latest/live/latest.caps', 'historical.caps', '1/id1.caps', 'gen3rb-2026-03/unknown.score'):
            self.assertIn(name, failed)
        self.assertNotIn('unknown', failed)
        self.assertNotIn('gen3rb-2026-03/unknown.caps', failed)
        self.assertIn('gen3rb-2026-03/id6.caps', failed)

    def test_equal_world_weights_and_percentile_ranks(self):
        # Double a losing world's seed count. It still gets one ninth of the macro.
        for role in ('candidate', 'parent'):
            for row in self.by_world['0', role]:
                row['games'] += [[g[0] + 10, *g[1:]] for g in row['games']]
                row['clusters'] = 20
                row['result']['games'] = 40
                if role == 'candidate':
                    for game in row['games']:
                        game[-1] = 1 - game[1]
        report = self.run_gate()
        self.assertAlmostEqual(report['macros']['own']['estimate'], 350 / 9)
        self.assertEqual(report['worst_cell'], dict(ruleset='0', conditioning_id='id0'))
        self.assertEqual(report['failed_gates'], ['0/id0.score'])
        strata = [(1, 0, list(range(520)))]
        self.assertEqual(promotion._summary(strata, 100, 260)[2], 1)
        self.assertEqual(promotion._summary(strata, 100)[2], 25)

    def test_incumbent_required_when_declared(self):
        self.panel['incumbent'] = 'f'*64
        with self.assertRaisesRegex(ValueError, 'direct duel'):
            self.run_gate()
        self.direct['opponent']['archive_sha256'] = self.panel['incumbent']
        self.assertEqual(self.run_gate()['decision'], 'SYNTHETIC_PASS')

    def test_partition_and_duplicate(self):
        for change in (dict(unknown=['a', 'b', 'c', 'excluded']),
                       dict(unknown=[*self.panel['unknown'][:2], 'excluded', 'excluded']),
                       dict(latest='0'), dict(excluded='0')):
            with patch.dict(self.panel, change), self.assertRaises(ValueError):
                self.run_gate()
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.run_gate()

    def test_shared_seed_adverse_covariance(self):
        # Six wins, four losses against a tie baseline. With perfect correlation
        # the nine-world macro has exactly one world's sampling distribution.
        for row in self.rows:
            if row['ruleset'] in self.panel['own'] and row['candidate']['archive_sha256'] == self.panel['candidate']:
                for game in row['games'][:8]:
                    game[-1] = 1 - game[1]
                row['games'].reverse()

        def macro():
            return promotion.evaluate(self.panel, self.rows, self.direct, confirm=False,
                                      samples=4001, seed=7)['macros']['own']
        shared = macro()
        self.assertEqual(shared['lower'], -20)
        for row in self.rows:
            world = row['ruleset']
            if world in self.panel['own']:
                index = list(self.panel['own']).index(world) + 1
                row['bank_sha256'] = f'{index:064x}'
                for game in row['games']:
                    game[0] += 10 * index
        independent = macro()
        self.assertEqual(shared['estimate'], independent['estimate'])
        self.assertGreater(independent['lower'], -.65)

    def test_cli_defaults_to_confirmation(self):
        import hashlib
        import io
        import runpy
        import sys
        import tempfile

        script = str(ROOT / 'tools/evaluate_multimeta_promotion.py')
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            def pin(i, receipt):
                blob = json.dumps(receipt).encode()
                path = Path(folder) / str(i)
                path.write_bytes(blob)
                return dict(path=path.name, sha256=hashlib.sha256(blob).hexdigest())

            manifest = Path(folder) / 'manifest.json'
            manifest.write_text(json.dumps(dict(panel=self.panel, direct=pin('direct', self.direct),
                                                receipts=[pin(i, row) for i, row in enumerate(self.rows)])))

            def run(*args):
                with patch.object(sys, 'argv', [script, str(manifest), *args]), patch.object(sys, 'path', sys.path.copy()), \
                        patch.object(sys, 'stdout', io.StringIO()) as output:
                    runpy.run_path(script, run_name='__main__')
                    return json.loads(output.getvalue())

            with self.assertRaisesRegex(ValueError, 'cluster count'):
                run()
            with self.assertRaisesRegex(ValueError, 'draws'):
                run('--samples', '1')
            self.assertEqual(run('--synthetic-test', '--samples', '1')['decision'], 'SYNTHETIC_PASS')

    def test_max_damage_is_diagnostic_only(self):
        first = self.panel['opponents'][0]
        self.panel['opponents'][0] = 'max_damage'
        for row in self.rows:
            if row['opponent']['archive_sha256'] == first:
                row['opponent'] = 'max_damage'
        with self.assertRaisesRegex(ValueError, 'max_damage'):
            promotion.evaluate(self.panel, self.rows, self.direct)
        self.assertEqual(self.run_gate()['decision'], 'SYNTHETIC_PASS')

    def prepare_confirmation(self):
        trunk = dict(run_id='unit-b', pool_sha256=self.panel['parent'], team_rows=[0, 10],
                     declaration_identity='1'*64)
        for row in [*self.rows, self.direct]:
            for side in (row['candidate'], row['opponent']):
                if side['archive_sha256'] == self.panel['parent']:
                    side['ancestor_identity'] = trunk
                elif side['archive_sha256'] == self.panel['candidate']:
                    side.update(trained_from=[dict(trunk)], parent_checkpoint_sha256='b'*64,
                                archive_parent_checkpoint_sha256='b'*64)
            n = 8000 if row['ruleset'] == 'latest' else 4000
            row.update(max_requests=250, clusters=n, source_commit='a'*40, registration_sha256='a'*64,
                       inference=promotion.INFERENCE, result=dict(games=n*2))
            win = row['candidate']['archive_sha256'] == self.panel['candidate']
            row['games'] = [(i, seat, 1, False, seat if win else 2) for i in range(n) for seat in (0, 1)]

    def test_raw_confirmation_rejects_swapped_launch_and_comparator(self):
        self.prepare_confirmation()
        original = self.panel['parent']
        self.panel['parent'] = '7'*64
        for row in [*self.rows, self.direct]:
            for side in (row['candidate'], row['opponent']):
                if side['archive_sha256'] == original:
                    side.update(archive_sha256=self.panel['parent'], checkpoint_sha256='9'*64)
                elif side['archive_sha256'] == self.panel['candidate']:
                    # The substituted launch agrees with the new comparator, but the archive hasn't changed.
                    side['parent_checkpoint_sha256'] = '9'*64
        with self.assertRaisesRegex(ValueError, 'archive parent checkpoint'):
            promotion.evaluate(self.panel, self.rows, self.direct)

    def test_confirmation_requires_exact_parent(self):
        from contextlib import ExitStack

        self.prepare_confirmation()
        other = dict(self.direct['opponent']['ancestor_identity'], declaration_identity='2'*64)
        for digest, change, error in [
                (self.panel['candidate'], dict(trained_from=[]), 'lineage'),
                (self.panel['candidate'], dict(trained_from=[other]), 'lineage'),
                (self.panel['candidate'], dict(parent_checkpoint_sha256=None), 'parent checkpoint'),
                (self.panel['candidate'], dict(archive_parent_checkpoint_sha256=None), 'archive parent checkpoint'),
                (self.panel['parent'], dict(checkpoint_sha256='9'*64), 'parent checkpoint'),
                (self.panel['opponents'][0], dict(checkpoint_sha256='c'*64), 'distinct opponent')]:
            with self.subTest(change=change), ExitStack() as stack:
                for row in [*self.rows, self.direct]:
                    for side in (row['candidate'], row['opponent']):
                        if side['archive_sha256'] == digest:
                            stack.enter_context(patch.dict(side, change))
                with self.assertRaisesRegex(ValueError, error):
                    promotion.evaluate(self.panel, self.rows, self.direct)

    def test_confirmation(self):
        with self.assertRaisesRegex(ValueError, 'draws'):
            promotion.evaluate(self.panel, self.rows, self.direct, samples=1)
        self.prepare_confirmation()

        def confirm():
            return promotion.evaluate(self.panel, self.rows, self.direct)
        for row in (self.rows[0], self.rows[-1], self.direct):
            with patch.dict(row, clusters=1, games=row['games'][:2], result=dict(games=2)), \
                    self.assertRaisesRegex(ValueError, 'cluster count'):
                confirm()
        for change, error in [(dict(source_commit='b'*40), 'source differs'), (dict(max_requests=1), 'cap'),
                              (dict(code_fingerprint='c'*64), 'source differs'),
                              (dict(inference='sample'), 'inference'), (dict(bank_unchecked_reasons=['x']), 'unchecked')]:
            with patch.dict(self.direct, change), self.assertRaisesRegex(ValueError, error):
                confirm()
        for actor in (self.rows[0]['candidate'], self.rows[1]['opponent'], self.direct['opponent']):
            with patch.dict(actor, clear=True, archive_sha256=actor['archive_sha256'],
                            conditioning_id=actor['conditioning_id'], trained_from=[]), self.assertRaises(ValueError):
                confirm()
        self.assertEqual(confirm()['decision'], 'PROMOTE')

    def test_bad_evidence(self):
        for change in (dict(bank_checked_against_training_seeds=False), dict(bank_unchecked_reasons=['missing']),
                       dict(refused_games=1), dict(games=[]), dict(bank_sha256='f'*64)):
            with patch.dict(self.rows[0], change), self.assertRaises(ValueError):
                self.run_gate()
        for g in self.rows[0]['games'][:2]:
            g[0] = 99
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            self.run_gate()
        for g in self.rows[0]['games'][:2]:
            g[0] = 0
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'missing paired'):
            self.run_gate()


class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hashlib
        import numpy as np
        from gpu_engine import mixture_actor as actor, mixture_evaluation
        from pokezero import mixture_runtime, rulesets
        from tests import test_multimeta_segments_and_eval as fixtures

        cls.actor, cls.evaluation = actor, mixture_evaluation
        # Use the existing registered trunk and January fork, with small weight tensors.
        fixtures.SegmentedPlanTests.setUpClass.__func__(cls)
        cls.recipe['specialize']['parent']['checkpoint_sha256'] = 'a'*64
        cls.launches = fixtures.builder.write(cls.recipe, cls.runs, cls.profile, cls.shared, cls.root / 'resolved')
        cls.latest = rulesets.get('gen3rb-2027-01')
        cls.history = rulesets.get('gen3rb-2025-06')
        cls.token = fixtures.FORMATS[fixtures.JUNE]
        cls.real_shapes = staticmethod(actor.v5_model.shapes)
        cls.enterClassContext(patch.object(actor.v5_model, 'shapes', lambda c, **kw: {
            'weight': (3,), 'value_centers': (c.value_bins,)}))
        cls.pins = {}
        cls.paths = []
        lineage = []
        for role, name, plan, value in [('parent', 'trunk', cls.trunk, -2.), ('child', 'specialize', cls.child, 3.)]:
            launch = cls.launches[name]
            path = cls.root / (role + '.npz')
            cls.paths.append(path)
            edges = np.linspace(-1, 1, plan.model.value_bins + 1, dtype=np.float32)
            weights = dict(weight=np.full(3, value, np.float32), value_centers=(edges[:-1] + edges[1:]) / 2)
            if plan.mixture_calc:
                from pokezero import v5_calc_model
                weights.update({k: np.full(shape, value, np.float32)
                                for k, shape in v5_calc_model.parameter_shapes(plan.model.width).items()})
            metadata = dict(schema=actor.ARCHIVE_SCHEMA, model=plan.model.metadata(),
                            training_identity=mixture_runtime.training_identity(plan), trained_from=lineage,
                            self_moves=bool(plan.self_moves), tensor_sha256=actor._digests(weights),
                            parameter_count=sum(x.size for x in weights.values()), torch_source_sha256=actor.v5_model.TORCH_SOURCE_SHA256,
                            contract_source_sha256=actor.v5_model.CONTRACT_SOURCE_SHA256,
                            source_contract_sha256=actor.v5_model._sha(actor.contract.contract_descriptor()), **actor._FIELDS)
            metadata['checkpoint_sha256'] = ('a' if role == 'parent' else 'b') * 64
            if role == 'child':
                metadata['parent_checkpoint_sha256'] = cls.pins['parent']['checkpoint_sha256']
            if plan.set_posterior_law is not None:
                from pokezero.mixture_layers import fields, calc_fields
                metadata.update(calc_fields(plan))
                metadata.update(fields(plan.set_source_mixture, plan.mechanics_revision, plan.set_posterior_law),
                                schema=actor.LAW_SCHEMA, checkpoint_metadata_sha256='c' * 64)
            actor.mixtures.write_declaration(metadata, plan.set_source_mixture)
            actor.mechanics.write_declaration(metadata, plan.mechanics_revision)
            result = actor._write(path, metadata, weights)
            cls.pins[role] = dict(declaration=launch['declaration'], runtime=launch['runtime'], plan_arm='B0',
                                  checkpoint_sha256=metadata['checkpoint_sha256'],
                                  archive_sha256=result['weights_archive_sha256'])
            lineage = [mixture_runtime.ancestor_identity(json.loads(Path(launch['declaration']['path']).read_bytes()))]
        record = cls.root / 'resolved' / 'launch.json'
        cls.pins['child']['launch'] = dict(path=str(record), sha256=hashlib.sha256(record.read_bytes()).hexdigest())
        cls.out = cls.root / 'derived.npz'
        cls.meta = actor.export_wise_ft(*cls.paths, cls.out, **cls.pins, alpha=.6)
        cls.side = dict(archive=dict(path=str(cls.out), sha256=cls.meta['weights_archive_sha256']),
                        wise_ft=dict(**cls.pins, alpha=.6), conditioning_id='live/latest')

    def test_float32_and_buffers(self):
        import numpy as np
        blend = self.actor.interpolate
        a = dict(x=np.array([2, -1], np.float32), y=np.array([3], np.int32))
        b = dict(a, x=np.array([1, 4], np.float32))
        for alpha in (.6, .8):
            got = blend(a, b, alpha)
            self.assertEqual(got['x'].dtype, np.float32)
            np.testing.assert_array_equal(got['x'], np.float32(1-alpha)*a['x'] + np.float32(alpha)*b['x'])
            np.testing.assert_array_equal(got['y'], a['y'])
        for alpha, expected in [(0., a), (1., b)]:
            for key, tensor in blend(a, b, alpha).items():
                np.testing.assert_array_equal(tensor, expected[key])
            with self.assertRaisesRegex(ValueError, 'strictly'):
                self.actor.export_wise_ft(*self.paths, self.out, **self.pins, alpha=alpha)
            with self.assertRaisesRegex(ValueError, 'strictly'):
                self.actor.load_wise_ft(self.out, expected_archive_sha256=self.side['archive']['sha256'],
                                        **self.pins, alpha=alpha)
        for alpha in (False, -.1, 1.1, '0.6', float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                blend(a, b, alpha)
        for bad in ({}, dict(b, x=b['x'][:1]), dict(b, x=b['x'].astype(float)), dict(b, y=a['y']+1)):
            with self.assertRaises(ValueError):
                blend(a, bad, .6)

    def test_checked_load_and_tampering(self):
        import numpy as np
        digest = self.side['archive']['sha256']
        params, meta, _, _ = self.actor.load_wise_ft(self.out, expected_archive_sha256=digest, **self.side['wise_ft'])
        np.testing.assert_allclose(params['weight'], 1., atol=2e-7)
        for role in self.pins:
            self.assertEqual(meta['wise_ft'][role]['archive_sha256'], self.pins[role]['archive_sha256'])
        with self.assertRaises(ValueError):
            self.actor.load(self.out, plan=self.child, expected_archive_sha256=digest, expected_checkpoint_sha256='b'*64)
        for key in ('parent', 'child'):
            with patch.dict(self.pins[key], archive_sha256='f'*64), self.assertRaises(ValueError):
                self.evaluation.load_side(self.side, self.latest, role='candidate')
        for change in (dict(archive=dict(self.side['archive'], sha256='f'*64)),
                       dict(wise_ft=dict(self.side['wise_ft'], alpha=.8))):
            with self.assertRaises(ValueError):
                self.evaluation.load_side(dict(self.side, **change), self.latest, role='candidate')

    def test_wrong_cut_same_trunk(self):
        # Same declaration and runtime, different checkpoint of that trunk.
        import hashlib
        import numpy as np
        alternate = self.root / 'earlier.npz'
        with np.load(self.paths[0], allow_pickle=False) as archive:
            metadata = json.loads(archive['metadata_json'].tobytes())
            params = {k: archive[k] for k in archive.files if k != 'metadata_json'}
        params['weight'] += 1
        metadata.update(checkpoint_sha256='9'*64, tensor_sha256=self.actor._digests(params))
        digest = self.actor._write(alternate, metadata, params)['weights_archive_sha256']
        wrong = dict(self.pins['parent'], checkpoint_sha256='9'*64, archive_sha256=digest)
        pins = dict(self.pins, parent=wrong)
        with self.assertRaisesRegex(ValueError, 'parent checkpoint'):
            self.actor.export_wise_ft(alternate, self.paths[1], self.out, **pins, alpha=.6)
        with self.assertRaisesRegex(ValueError, 'parent checkpoint'):
            self.actor.load_wise_ft(self.out, expected_archive_sha256=self.side['archive']['sha256'], **pins, alpha=.6)

        launch = json.loads(Path(pins['child']['launch']['path']).read_bytes())
        record = launch['specialize']
        record['parent']['checkpoint_sha256'] = wrong['checkpoint_sha256']
        argv = record['argv']
        argv[argv.index('--cooldown-parent-sha256') + 1] = wrong['checkpoint_sha256']
        swapped = self.root / 'alternate.json'
        swapped.write_text(json.dumps(launch))
        pins['child'] = dict(pins['child'], launch=dict(path=str(swapped),
                             sha256=hashlib.sha256(swapped.read_bytes()).hexdigest()))
        with self.assertRaisesRegex(ValueError, 'parent checkpoint differs from child archive'):
            self.actor.export_wise_ft(alternate, self.paths[1], self.root / 'refused.npz', **pins, alpha=.6)
        with self.assertRaisesRegex(ValueError, 'parent checkpoint differs from child archive'):
            self.actor.load_wise_ft(self.out, expected_archive_sha256=self.side['archive']['sha256'], **pins, alpha=.6)
        parent, child = self.raw_sides(pins, (alternate, self.paths[1]))
        trunk = self.evaluation.load_side(parent, self.latest, role='opponent').identity()
        self.assertEqual(trunk['checkpoint_sha256'], record['parent']['checkpoint_sha256'])
        with self.assertRaisesRegex(ValueError, 'parent checkpoint differs from child archive'):
            self.evaluation.load_side(child, self.latest, role='candidate')

    def test_missing_archive_cut(self):
        import numpy as np
        for path in (self.paths[1], self.out):
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive['metadata_json'].tobytes())
                params = {k: archive[k] for k in archive.files if k != 'metadata_json'}
            del metadata['parent_checkpoint_sha256']
            missing = self.root / ('missing-' + path.name)
            digest = self.actor._write(missing, metadata, params)['weights_archive_sha256']
            if path == self.out:
                with self.assertRaisesRegex(ValueError, 'missing its parent checkpoint'):
                    self.actor.load_wise_ft(missing, expected_archive_sha256=digest, **self.side['wise_ft'])
                continue
            pins = dict(self.pins, child=dict(self.pins['child'], archive_sha256=digest))
            with self.assertRaisesRegex(ValueError, 'missing its parent checkpoint'):
                self.actor.export_wise_ft(self.paths[0], missing, self.root / 'refused.npz', **pins, alpha=.6)
            _, child = self.raw_sides(pins, (self.paths[0], missing))
            with self.assertRaisesRegex(ValueError, 'missing its parent checkpoint'):
                self.evaluation.load_side(child, self.latest, role='candidate')

    def test_missing_or_conflicting_cut(self):
        from types import SimpleNamespace
        child = dict(self.pins['child'])
        child.pop('launch')
        with self.assertRaisesRegex(ValueError, 'cut is missing'):
            self.actor.load_wise_ft(self.out, expected_archive_sha256=self.side['archive']['sha256'],
                                    parent=self.pins['parent'], child=child, alpha=.6)
        base = self.meta['wise_ft']['parent']
        frozen = SimpleNamespace(parent_identity=base['identity']['declaration_identity'],
                                 parent_checkpoint_sha256='9'*64)
        plan = SimpleNamespace(opponent_pool=SimpleNamespace(frozen_ancestors=frozen))
        with self.assertRaisesRegex(ValueError, 'parent checkpoint'):
            self.actor._check_cut(plan, base, dict(self.meta['wise_ft']['child']), self.pins['child']['launch'], self.meta)

    def test_incompatible_sources(self):
        from types import SimpleNamespace
        source = self.actor._source
        left = source(self.pins['parent'])
        right = source({k: v for k, v in self.pins['child'].items() if k != 'launch'})
        fork, pin, options = right
        for bad in [(fork, pin, dict(options, revision='0'*40)),
                    (SimpleNamespace(plan=fork.plan, vocabulary={}), pin, options)]:
            with patch.object(self.actor, '_source', side_effect=[left, bad]), self.assertRaisesRegex(ValueError, 'incompatible'):
                self.actor.export_wise_ft(*self.paths, self.out, **self.pins, alpha=.6)

    def raw_sides(self, pins, paths):
        ancestor = {k: pins['parent'][k] for k in self.evaluation.ANCESTOR_KEYS}
        parent, child = dict(pins['parent']), dict(pins['child'])
        for side, path in zip((parent, child), paths):
            side.update(archive=dict(path=str(path), sha256=side.pop('archive_sha256')),
                        conditioning_id='live/latest', ancestors=[] if side is parent else [ancestor])
        return parent, child

    def test_raw_evaluation_parent_binding(self):
        parent, child = self.raw_sides(self.pins, self.paths)
        trunk = self.evaluation.load_side(parent, self.latest, role='candidate').identity()
        fork = self.evaluation.load_side(child, self.latest, role='candidate').identity()
        self.assertEqual(fork['trained_from'], [trunk['ancestor_identity']])
        self.assertEqual(fork['parent_checkpoint_sha256'], trunk['checkpoint_sha256'])
        self.assertEqual(fork['archive_parent_checkpoint_sha256'], trunk['checkpoint_sha256'])
        child.pop('launch')
        unpinned = self.evaluation.load_side(child, self.latest, role='candidate').identity()
        self.assertNotIn('parent_checkpoint_sha256', unpinned)
        self.assertEqual(unpinned['archive_parent_checkpoint_sha256'], trunk['checkpoint_sha256'])

    def test_evaluation(self):
        actor = self.evaluation.load_side(self.side, self.latest, role='candidate')
        self.assertEqual(actor.identity()['wise_ft'], self.meta['wise_ft'])
        promotion._identity(actor.identity())
        self.assertEqual(actor.ancestors[0].plan, self.trunk)
        self.assertEqual(self.evaluation.bank_unchecked_reasons([actor], self.latest, (900000000, 900000001)), [])
        with self.assertRaises(ValueError):
            self.evaluation.load_side(dict(self.side, conditioning_id=self.token), self.latest, role='candidate')

    def test_registered_panel_and_unchecked_bank(self):
        from types import SimpleNamespace
        from gpu_engine import v2_engine_eval_runner as runner, v2_engine_evaluation as scoring
        header = self.pins['parent']['declaration']
        document = dict(schema=self.evaluation.SCHEMA, ruleset=self.latest.name, set_source_root=str(self.root),
                        constructor_metadata=header, bank=header, plan_bank={}, panel=[0, 1],
                        max_requests=2, candidate=self.side, opponent='max_damage')
        cells = [scoring.Cell(0, 7, seat, ('a', 'b')) for seat in (0, 1)]
        outcomes = [scoring.Terminal(7, 0, 1, False, 2), scoring.Terminal(7, 1, 2, True, None)]
        self.enterContext(patch.object(runner, '_bank_slice', return_value=([{}], 0, (900000000, 900000001))))
        self.enterContext(patch.object(runner, '_declared_schedule', return_value=cells))
        self.enterContext(patch.object(runner, '_declared_decode', return_value=(None, None)))
        self.enterContext(patch.object(self.evaluation, 'build_world', return_value=SimpleNamespace(metadata={}, show={})))
        self.enterContext(patch.object(self.evaluation, 'make_match', return_value=(None, None)))
        play = self.enterContext(patch.object(runner, '_play', return_value=outcomes))
        receipt = self.evaluation.evaluate(document, batch_size=2)
        self.assertEqual(receipt['inference'], promotion.INFERENCE)
        self.assertEqual(receipt['result']['score'], .25)
        self.assertTrue(receipt['bank_checked_against_training_seeds'])
        play.return_value = outcomes[:1]
        with self.assertRaisesRegex(ValueError, 'missing terminals'):
            self.evaluation.evaluate(document, batch_size=2)
        with patch.object(self.evaluation, 'bank_unchecked_reasons', return_value=['missing']), \
                self.assertRaisesRegex(ValueError, 'checked bank'):
            self.evaluation.evaluate(document, batch_size=2)

    def test_cpu_serving_matches_candidate_request(self):
        from dataclasses import replace
        from types import SimpleNamespace
        import jax
        import jax.numpy as jnp
        import numpy as np
        from gpu_engine import engine_device_observation as encoder, engine_device_trackers as trackers
        from gpu_engine import v2_engine_evaluation_device as device, v5_model
        from gpu_engine.v2_collector import condition_observation
        from pokezero import mixture_serving as serving, shared_gen3_vocab as vocab
        from tests.test_gpu_engine_device_observation import DeviceObservationTests

        self.enterContext(jax.default_device(jax.devices('cpu')[0]))
        DeviceObservationTests.setUpClass()
        fixture = DeviceObservationTests()
        state, _, seats, _ = fixture.facts(b=3)
        state = state._replace(species=state.species.at[:, :, 2].set(3))
        public = trackers.initialize(state)
        # Seat zero's first canonical switch targets physical slot 2, seat one's
        # second targets slot 0. Active slot 1 is absent from dispatch lanes.
        order = jnp.array([1, 2, 0, 3, 4, 5], jnp.int32)
        public = public._replace(own_order=jnp.broadcast_to(order, public.own_order.shape))
        legal = jnp.zeros((3, 2, 9), bool).at[0, 0, 5].set(True).at[1, 1, 4].set(True)
        legal = legal.at[2, 0, :2].set(True).at[2, 0, 4:6].set(True)
        world = SimpleNamespace(engine=None, tables={True: fixture.tables, False: fixture.tables})
        self.enterContext(patch.object(serving.mechanics_guard, 'require_admitted_tables'))
        self.enterContext(patch.object(self.evaluation, 'build_world', return_value=world))

        # Read the actual derived side and its format binding, substituting only
        # a small dense model for the archive fixture's three-element tensor.
        config = replace(self.child.model, width=8, attention_heads=2, expert_width=12, layers=1,
                         value_hidden=(10, 12), category_vocab_size=max(self.shared.size, fixture.catalog.vocabulary.size))
        rng = np.random.default_rng(18)
        params = {k: jnp.asarray(rng.normal(0, .2, size=shape), jnp.float32)
                  for k, shape in self.real_shapes(config).items()}
        params['category_embedding.weight'] = params['category_embedding.weight'].at[0].set(0)
        inputs = (state, public, seats, legal, jnp.arange(3), jnp.zeros(3, jnp.int32))
        logits = []
        for target, token in [(self.latest, 'live/latest'), (self.history, 'unknown'), (self.history, self.token)]:
            side = dict(self.side, conditioning_id=token)
            loaded = self.evaluation.load_side(side, target, role='candidate')
            plan = SimpleNamespace(model=config, run_id=loaded.plan.run_id, pool_sha256=loaded.plan.pool_sha256,
                                   set_source_mixture=loaded.plan.set_source_mixture, self_moves=loaded.plan.self_moves)
            small = replace(loaded, params=params, plan=plan)
            with patch.object(self.evaluation, 'load_side', return_value=small):
                bound = serving.bind(expected=None, ruleset=target.name, side=side, set_source_root=str(self.root),
                                     constructor_metadata=self.pins['child']['declaration'])
            with patch.object(v5_model, 'shapes', self.real_shapes):
                # Independently follow the candidate tick in make_conditioned_batch.
                obs = device._observe(state, public, seats, legal, fixture.tables)
                row = self.shared.format_row(token)
                obs = condition_observation(obs, jnp.full(3, row, jnp.int32))
                out = v5_model.forward(params, encoder.actor_inputs(obs), config, compute_dtype='float32')
                action, valid = device._choose(out, obs)
                physical = encoder.map_actions(obs, state, seats, action)
                with patch.object(device, '_choose', wraps=device._choose) as choose:
                    dispatch, accepted = bound.choose(*inputs)
                    served, view = choose.call_args.args
                np.testing.assert_array_equal(view.categorical_ids[:, vocab.FORMAT_TOKEN, vocab.FORMAT_COLUMN], [row]*3)
                np.testing.assert_array_equal(view.legal_action_mask, obs.legal_action_mask)
                np.testing.assert_array_equal(view.switch_targets, [[2, 0, 3, 4, 5]]*3)
                np.testing.assert_array_equal(served.policy_logits, out.policy_logits)
                np.testing.assert_array_equal(action[:2], [4, 5])
                np.testing.assert_array_equal(physical[:2], [5, 4])
                self.assertTrue(bool(legal[2, 0, physical[2]]))
                np.testing.assert_array_equal(dispatch, physical)
                np.testing.assert_array_equal(accepted, valid)
                self.assertTrue(bool(accepted.all()))
                logits.append(out.policy_logits)
                self.assertFalse(bool(bound.choose(state, public, seats, jnp.zeros_like(legal), *inputs[-2:])[1].any()))
        for i, left in enumerate(logits):
            for right in logits[:i]:
                self.assertFalse(np.array_equal(left, right))

    def test_serving(self):
        from types import SimpleNamespace
        from pokezero import mixture_serving as serving
        with self.assertRaises(ValueError):
            self.actor.mixtures.refuse_actor_export(self.meta, context='test')
        header = self.side['wise_ft']['parent']['declaration']
        self.enterContext(patch.object(serving.mechanics_guard, 'require_admitted_tables'))
        world = SimpleNamespace(engine='engine', tables={bool(self.child.self_moves): 'tables'})
        with patch.object(self.evaluation, 'build_world', return_value=world):
            for i, (target, token) in enumerate([(self.latest, 'live/latest'), (self.history, 'unknown'),
                                                  (self.history, self.token)]):
                options = dict(ruleset=target.name, side=dict(self.side, conditioning_id=token),
                               constructor_metadata=header, set_source_root=str(self.root))
                path = self.root / f'contract{i}.json'
                actor = serving.export(path, **options)
                self.assertEqual(actor.contract['format_row'], self.shared.format_row(token))
                rebound = serving.bind(expected=json.loads(path.read_bytes()), **options)
                self.assertEqual(rebound.contract, actor.contract)
                with self.assertRaises(ValueError):
                    serving.bind(expected=dict(actor.contract, action_count=10), **options)
            for token in (None, 'live/latest', 'invalid'):
                with self.assertRaises(ValueError):
                    serving.bind(expected=None, **dict(options, side=dict(self.side, conditioning_id=token)))
