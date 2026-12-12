"""Registered scoring entrance: authored stores, synthetic predictions and mutations only."""
import hashlib
import tempfile
import unittest

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_metrics as metrics
from gpu_engine import v5_reply_scoring as scoring, v5_reply_struggle as struggle

CHECKPOINT = 'f' * 64
# 80 human validation games: 30 at 1600, 15 at 1300, 15 at 900, 20 unrated; one archive validation
# game; training games; one human hold-out game.
GAMES = ((('human', 'train', 12, 1300.), ('fp', 'train', 9, 0.))
         + tuple(('human', 'validation', 12, r) for r in [1600.] * 30 + [1300.] * 15 + [900.] * 15 + [0.] * 20)
         + (('fp', 'validation', 7, 0.), ('human', 'holdout', 12, 1600.)))
STRUGGLE_DECISION = 2      # the authored locked row in every game: annotated established Struggle-only


def annotation_entries(dataset, roles, *, drop_game=None, drop_row=False):
    doc = dataset.read(); out = {}
    for game in doc['games']:
        if game['origin'] != 'human' or game['role'] not in roles or game['ordinal'] == drop_game:
            continue
        rows = []
        n = next(g[2] for i, g in enumerate(GAMES) if i == game['ordinal'])
        for i in range(n):
            if drop_row and i == 0:
                continue
            rid = c.row_id(game['game_id'], i % 2, i, 0)
            if i == STRUGGLE_DECISION:
                rows.append((rid, 'struggle_only', 'switch' if game['ordinal'] % 2 else 'struggle'))
            else:
                rows.append((rid, 'ordinary', 'move'))
        rows.append((c.row_id(game['game_id'], 0, 99, 0), 'unknown', 'struggle'))   # a refused, uncertain decision
        out[game['ordinal']] = rows
    return out


def pinned(raw):
    return raw, hashlib.sha256(raw).hexdigest()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import v5_reply_c_fixtures as fx
        except ImportError:
            from tests import v5_reply_c_fixtures as fx
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = fx.build_store(cls.tmp.name, CHECKPOINT, GAMES)
        cls.dataset = cls.env['dataset']
        recon = cls.env['expected_binding']['resources']['reconstruction_sha256']
        raw = struggle.build(cls.dataset, annotation_entries(cls.dataset, ('validation', 'holdout')),
                             roles=['validation', 'holdout'], reconstruction=recon)
        cls.annotation_raw, cls.annotation_sha = pinned(raw)
        cls.annotation = struggle.load(raw, expected_sha256=cls.annotation_sha, dataset_sha256=cls.dataset.sha256,
                                       role='validation')
        cls.roster = cls.open('validation')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def open(cls, role):
        return scoring.open_roster(cls.env['store'], store_sha256=cls.env['store_sha256'],
                                   dataset_sha256=cls.env['dataset_sha256'],
                                   expected_binding=cls.env['expected_binding'], role=role)

    def artifact(self, logits=None, *, roster=None, model='arm', mode='unknown', order=None, rows=None, absent=(),
                 role=None, dataset=None, store=None, model_sha=None):
        roster = roster or self.roster
        ids = np.array(roster.columns['row_id'])
        if logits is None:
            logits = np.random.default_rng(len(model)).normal(size=(len(ids), 9))
        idx = np.arange(len(ids)) if rows is None else np.asarray(rows)
        if order is not None:
            idx = idx[order]
        raw = scoring.prediction_artifact(model=model, model_sha256=model_sha or hashlib.sha256(model.encode()).hexdigest(),
                                          mode=mode, role=role or roster.role,
                                          dataset_sha256=dataset or roster.dataset_sha256,
                                          store_sha256=store or roster.store_sha256, row_id=ids[idx],
                                          logits=np.asarray(logits)[idx], absent=absent)
        return pinned(raw)

    def bind(self, *args, roster=None, **kw):
        raw, sha = self.artifact(*args, roster=roster, **kw)
        return scoring.bind(roster or self.roster, raw, expected_sha256=sha)


class RosterTests(Base):
    def test_roster_derives_replay_and_deal_units(self):
        r = self.roster
        human = r.origin == 'human'
        for g in np.unique(r.columns['game'][human]):
            keys = set(r.cluster[r.columns['game'] == g])
            self.assertEqual(keys, {'replay:' + r.game_ids[int(g)]})     # both seats of one replay: one unit
        fp = ~human
        self.assertTrue(all(k.startswith('deal:') for k in r.cluster[fp]))
        self.assertEqual(len(np.unique(r.cluster[human])), 80)

    def test_wrong_role_refused(self):
        with self.assertRaises(ValueError):
            self.open('train')
        with self.assertRaises(ValueError):
            self.open('excluded')

    def test_cluster_spanning_two_battle_seeds_refused(self):
        declared = self.dataset.read()
        fp = [g for g in declared['games'] if g['origin'] == 'fp']
        bad = dict(declared, clusters=[dict(declared['clusters'][0],
                                            seeds=[[1, 2], [3, 4]])] + declared['clusters'][1:])
        with self.assertRaises(ValueError):
            scoring._deal_keys(bad)
        self.assertTrue(fp)
        good = scoring._deal_keys(declared)
        self.assertEqual(good[fp[0]['ordinal']], 'deal:%d' % fp[0]['seed'][0])

    def test_forged_roster_refused(self):
        forged = object.__new__(scoring.Roster)
        raw, sha = self.artifact()
        with self.assertRaises(ValueError):
            scoring.bind(forged, raw, expected_sha256=sha)


class BindingTests(Base):
    def test_predictions_bind_by_row_identity_not_order(self):
        logits = np.random.default_rng(3).normal(size=(len(self.roster), 9))
        a = self.bind(logits, model='arm')
        shuffled = np.random.default_rng(4).permutation(len(self.roster))
        b = self.bind(logits, model='arm', order=shuffled)
        np.testing.assert_array_equal(a.logits, b.logits)

    def test_mutations_refused(self):
        n = len(self.roster)
        foreign = np.array(self.roster.columns['row_id']).copy(); foreign[0, 0] ^= 1
        raw = scoring.prediction_artifact(model='x', model_sha256='1' * 64, mode='unknown', role='validation',
                                          dataset_sha256=self.roster.dataset_sha256, store_sha256=self.roster.store_sha256,
                                          row_id=foreign, logits=np.zeros((n, 9)))
        cases = dict(
            foreign_row=pinned(raw),
            missing_rows=self.artifact(rows=np.arange(n - 1)),
            duplicate_row=self.artifact(rows=np.r_[np.arange(n), 0]),
            wrong_role=self.artifact(role='holdout'),
            wrong_dataset=self.artifact(dataset='2' * 64),
            wrong_store=self.artifact(store='3' * 64),
            nonfinite=self.artifact(np.full((n, 9), np.nan)),
            absent_and_predicted=self.artifact(absent=[(np.array(self.roster.columns['row_id'][0]).tobytes().hex(), 'x')]))
        for name, (raw, sha) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                scoring.bind(self.roster, raw, expected_sha256=sha)
        raw, sha = self.artifact()
        with self.assertRaises(ValueError):
            scoring.bind(self.roster, raw, expected_sha256='0' * 64)

    def test_declared_absence_is_explicit_and_leaves_common_rows(self):
        n = len(self.roster)
        missing = np.array(self.roster.columns['row_id'][5]).tobytes().hex()
        part = self.bind(rows=np.r_[np.arange(5), np.arange(6, n)], absent=[(missing, 'not_reconstructed')], model='ctl')
        full = self.bind(model='arm')
        plan = scoring.freeze_plan(self.roster, self.annotation, dict(arm=full, ctl=part))
        result = scoring.score(self.roster, self.annotation, plan, dict(arm=full, ctl=part))
        self.assertEqual(result['coverage']['absent']['ctl'], dict(rows=1, causes={'not_reconstructed': 1}))
        primary_all = next(cell for cell in plan.cells if cell['kind'] == 'all')['index']
        self.assertNotIn(5, primary_all)


class StruggleTests(Base):
    def test_struggle_rows_excluded_everywhere_and_reported_on_their_own_line(self):
        a, b = self.bind(model='a'), self.bind(model='b')
        plan = scoring.freeze_plan(self.roster, self.annotation, dict(a=a, b=b))
        result = scoring.score(self.roster, self.annotation, plan, dict(a=a, b=b), contrasts=[('a', 'b')])
        decision = np.asarray(self.roster.columns['decision']); human = self.roster.origin == 'human'
        excluded = set(np.flatnonzero(human & (decision == STRUGGLE_DECISION)))
        for cell in plan.cells:
            self.assertFalse(excluded & set(cell['index'].tolist()), cell['kind'])
        line = result['struggle_state']
        self.assertEqual(line['rows'], 80)               # one established Struggle-only full label per game
        self.assertEqual(line['replays'], 80)
        self.assertEqual(set(line['models']), {'a', 'b', 'uniform_legal'})
        self.assertTrue(all(v['coverage'] == 80 for v in line['models'].values()))
        census = line['annotation_census']
        self.assertEqual(census['established_struggle_only_switch'], 40)
        self.assertEqual(census['labelled_struggle_unestablished'], 80)
        self.assertEqual(census['uncertain_availability'], 80)
        self.assertEqual(result['coverage']['struggle_state_excluded'], 80)

    def test_incomplete_or_foreign_annotation_refused(self):
        recon = self.env['expected_binding']['resources']['reconstruction_sha256']
        with self.assertRaises(ValueError):          # a declared game missing
            struggle.build(self.dataset, annotation_entries(self.dataset, ('validation',), drop_game=3),
                           roles=['validation'], reconstruction=recon)
        with self.assertRaises(ValueError):          # from another reconstruction route
            struggle.build(self.dataset, annotation_entries(self.dataset, ('validation',)), roles=['validation'],
                           reconstruction='9' * 64)
        raw = struggle.build(self.dataset, annotation_entries(self.dataset, ('validation',), drop_row=True),
                             roles=['validation'], reconstruction=recon)
        thin = struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=self.dataset.sha256,
                             role='validation')
        a = self.bind(model='a')
        with self.assertRaises(ValueError):          # a scored row without an annotation
            scoring.freeze_plan(self.roster, thin, dict(a=a))
        for kw in (dict(dataset_sha256='4' * 64, role='validation'), dict(dataset_sha256=self.dataset.sha256, role='train')):
            with self.assertRaises(ValueError):
                struggle.load(self.annotation_raw, expected_sha256=self.annotation_sha, **kw)
        with self.assertRaises(ValueError):
            struggle.load(self.annotation_raw + b'x', expected_sha256=self.annotation_sha,
                          dataset_sha256=self.dataset.sha256, role='validation')

    def test_availability_never_uses_the_label(self):
        req = lambda *moves: {'active': [{'moves': [dict(id=i, pp=p, disabled=d) for i, p, d in moves]}]}
        self.assertEqual(struggle.availability(req(('struggle', 1, False)), ()), 'struggle_only')
        self.assertEqual(struggle.availability(req(('tackle', 1, False)), ()), 'ordinary')
        self.assertEqual(struggle.availability(req(('tackle', 0, True), ('surf', 3, False)), ()), 'ordinary')
        self.assertEqual(struggle.availability(None, ('pressure_lane_ambiguous',)), 'unknown')
        self.assertEqual(struggle.availability({'forceSwitch': [True]}, ()), 'ordinary')
        with self.assertRaises(ValueError):
            struggle.availability(req(('struggle', 1, False), ('tackle', 1, False)), ())
        self.assertTrue(struggle.in_union('struggle_only', 'switch'))
        self.assertTrue(struggle.in_union('unknown', 'struggle'))
        self.assertFalse(struggle.in_union('ordinary', 'switch'))
        self.assertEqual([struggle.label_kind(x) for x in (None, 'move struggle', 'switch abra', 'move surf')],
                         ['censored', 'struggle', 'switch', 'move'])

    def test_human_game_annotation_keys_match_store_row_identity(self):
        game = self.dataset.read()['games'][2]
        decisions = [dict(decision=0, imputation=0, seat='p1', kind='move', causes=(),
                          request={'active': [{'moves': [dict(id='struggle', pp=1, disabled=False)]}]}),
                     dict(decision=1, imputation=0, seat='p2', kind='move', causes=('choice_lock_uncertain',), request=None),
                     dict(decision=2, imputation=0, seat='p1', kind='switch', causes=(), request={'forceSwitch': [True]})]
        out = struggle.annotate_human_game(decisions, game, {0: 'switch abra', 1: 'move struggle', 2: 'switch abra'})
        self.assertEqual(out[0], (c.row_id(game['game_id'], 0, 0, 0), 'struggle_only', 'switch'))
        self.assertEqual(out[1][1:], ('unknown', 'struggle'))
        self.assertEqual(out[2][1:], ('ordinary', 'switch'))
        with self.assertRaises(ValueError):
            struggle.annotate_human_game(decisions, game, {0: 'switch abra'})


class PlanAndMetricTests(Base):
    def test_merged_cells_are_computed_on_merged_masks_for_every_arm(self):
        a, b = self.bind(model='a'), self.bind(model='b')
        plan = scoring.freeze_plan(self.roster, self.annotation, dict(a=a, b=b))
        result = scoring.score(self.roster, self.annotation, plan, dict(a=a, b=b))
        turns = [cell for cell in plan.cells if cell['kind'] == 'turn']
        self.assertEqual([cell['labels'] for cell in turns], [['1_3', '4_9', '10_19'], ['20_plus']])
        self.assertTrue(all(cell['sufficient'] for cell in turns))
        self.assertEqual([cell['rows'] for cell in turns], [240, 400])
        ratings = [cell for cell in plan.cells if cell['kind'] == 'rating']
        self.assertEqual([cell['labels'] for cell in ratings], [['below_1200', '1200_1499'], ['1500_plus'], ['unrated']])
        self.assertEqual([cell['sufficient'] for cell in ratings], [True, True, False])
        self.assertEqual(plan.original['turn']['10_19'], dict(rows=80, clusters=80))
        self.assertTrue(any(cell['kind'] == 'rating_by_turn' for cell in plan.cells))
        # independent recomputation of the merged turn cell from roster columns
        cols = self.roster.columns
        human = self.roster.origin == 'human'
        full = (np.asarray(cols['censor']) == 0) & human & (np.asarray(cols['decision']) != STRUGGLE_DECISION)
        mask = full & (np.asarray(cols['turn']) <= 19)
        for name, bound in (('a', a), ('b', b)):
            probs = metrics.probabilities(bound.logits[mask], cols['legal_action_mask'][mask])
            expected = metrics.metrics(probs, cols['label'][mask])
            got = next(cell for cell in result['models'][name]['cells']
                       if cell['kind'] == 'turn' and cell['labels'] == ['1_3', '4_9', '10_19'])
            self.assertEqual(got['n'], 240)
            self.assertAlmostEqual(got['nll'], expected['nll'], places=12)
            self.assertAlmostEqual(got['switch_error_pp'], expected['switch_error_pp'], places=10)
            self.assertAlmostEqual(got['ece'], expected['ece'], places=12)
        # same masks for every arm
        for ca, cb in zip(result['models']['a']['cells'], result['models']['b']['cells']):
            self.assertEqual((ca['kind'], ca['labels'], ca['n']), (cb['kind'], cb['labels'], cb['n']))

    def test_calibrated_synthetic_predictor_has_known_switch_frequency(self):
        cols = self.roster.columns
        label = np.asarray(cols['label']); legal = np.asarray(cols['legal_action_mask'])
        logits = np.where(legal, 0., -30.)
        logits[np.arange(len(label)), np.clip(label, 0, 8)] = 30.       # certain of the label
        oracle = self.bind(logits, model='oracle')
        plan = scoring.freeze_plan(self.roster, self.annotation, dict(oracle=oracle))
        result = scoring.score(self.roster, self.annotation, plan, dict(oracle=oracle))
        for cell in result['models']['oracle']['cells']:
            if cell['n']:
                self.assertLess(abs(cell['switch_error_pp']), 1e-9)
                self.assertLess(cell['nll'], 1e-9)
                if cell['kind'] == 'turn':
                    self.assertFalse(cell['switch_error_flag'])

    def test_paired_contrast_uses_internal_arrays_and_replay_units(self):
        a, b = self.bind(model='a'), self.bind(model='b')
        plan = scoring.freeze_plan(self.roster, self.annotation, dict(a=a, b=b))
        result = scoring.score(self.roster, self.annotation, plan, dict(a=a, b=b), contrasts=[('a', 'b')],
                               holm_family=['a - b'], replicates=200)
        take = next(cell for cell in plan.cells if cell['kind'] == 'all')['index']
        cols = self.roster.columns
        pa = metrics.probabilities(a.logits[take], cols['legal_action_mask'][take])
        pb = metrics.probabilities(b.logits[take], cols['legal_action_mask'][take])
        expected = metrics.paired_cluster_difference(pa, pb, cols['label'][take], left_rows=cols['row_id'][take],
                                                     right_rows=cols['row_id'][take], clusters=self.roster.cluster[take],
                                                     replicates=200)
        self.assertEqual(result['paired']['a - b']['primary'], expected)
        self.assertEqual(expected['clusters'], 80)
        self.assertEqual(len(result['holm']['adjusted']), 1)
        with self.assertRaises(ValueError):
            scoring.score(self.roster, self.annotation, plan, dict(a=a, b=b), contrasts=[('a', 'b')],
                          holm_family=['b - a'])

    def test_plan_is_bound_to_model_set_and_roster(self):
        a, b = self.bind(model='a'), self.bind(model='b')
        plan = scoring.freeze_plan(self.roster, self.annotation, dict(a=a))
        with self.assertRaises(ValueError):
            scoring.score(self.roster, self.annotation, plan, dict(a=a, b=b))
        forged = object.__new__(scoring.Plan)
        with self.assertRaises(ValueError):
            scoring.score(self.roster, self.annotation, forged, dict(a=a))

    def test_archive_rows_refused_without_their_own_annotation(self):
        a = self.bind(model='a')
        with self.assertRaises(ValueError):
            scoring.freeze_plan(self.roster, self.annotation, dict(a=a), origin='fp')


class TemperatureTests(Base):
    def test_temperature_only_from_verified_validation(self):
        a = self.bind(model='a')
        t = scoring.fit_validation_temperature(self.roster, a, annotation=self.annotation)
        self.assertTrue(.5 <= t.value <= 2.)
        hold = self.open('holdout')
        annotation = struggle.load(self.annotation_raw, expected_sha256=self.annotation_sha,
                                   dataset_sha256=self.dataset.sha256, role='holdout')
        h = self.bind(model='a', roster=hold)
        with self.assertRaises(ValueError):                  # temperature from a non-validation input
            scoring.fit_validation_temperature(hold, h, annotation=annotation)
        plan = scoring.freeze_plan(hold, annotation, dict(a=h))
        applied = scoring.score(hold, annotation, plan, dict(a=h), temperatures=dict(a=t))
        self.assertEqual(applied['models']['a']['temperature'], t.value)
        other = self.bind(model='other', roster=hold)
        plan2 = scoring.freeze_plan(hold, annotation, dict(other=other))
        with self.assertRaises(ValueError):                  # temperature of another model
            scoring.score(hold, annotation, plan2, dict(other=other), temperatures=dict(other=t))
        forged = object.__new__(scoring.Temperature)
        with self.assertRaises(ValueError):
            scoring.score(hold, annotation, plan, dict(a=h), temperatures=dict(a=forged))
        self.assertFalse(hasattr(metrics, 'fit_temperature'))


if __name__ == '__main__':
    unittest.main()
