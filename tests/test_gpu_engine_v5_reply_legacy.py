"""Checked legacy producers (deployed incumbent, matched control) on an authored store with an authored cache.

Every expectation is recomputed independently: the incumbent's from the authored cache rows directly, the
control's from track 4's own ``population()`` + ``columns()`` (whose whole-block bench permutation the
producer must reproduce for validation rows)."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from gpu_engine import human_reply_train as hr, v5_reply_contract as c, v5_reply_control as vc
from gpu_engine import v5_reply_legacy as legacy, v5_reply_scoring as scoring, v5_reply_views as views

try:
    import test_gpu_engine_v5_reply_scoring as base_tests
except ImportError:
    from tests import test_gpu_engine_v5_reply_scoring as base_tests

PARTIAL_CODES = [views.CENSORS.index(k) for k in vc.PARTIAL]


def unit_base(seed=0):
    import torch
    from pokezero import neural_policy as neural
    config = neural.TransformerPolicyConfig(policy_id='unit', window_size=1, categorical_vocab_size=64,
        token_type_vocab_size=16, categorical_feature_count=41, numeric_feature_count=132, token_count=23,
        embedding_dim=16, transformer_layers=1, attention_heads=4, feedforward_dim=32, dropout=0.,
        observation_schema_version='pokezero.observation.v4', value_activation='tanh', transition_token_budget=0,
        category_vocab=tuple('unit%04d' % i for i in range(47)), category_oov_buckets=16)
    torch.manual_seed(seed)
    return neural.EntityTokenTransformerPolicy(config).eval()


def wrapper_state(base, seed):
    import torch
    HumanReply, _ = hr.build(torch)
    model = HumanReply(copy.deepcopy(base), bands=True, history=False, events=32, ignore_gender=True)
    torch.manual_seed(seed)
    with torch.no_grad():
        model.band.normal_(0, .5)
    return model.state_dict()


def row_inputs(seed):
    rng = np.random.default_rng(seed)
    cat = rng.integers(1, 60, size=(23, 41)).astype(np.int32)
    cat[17:22, 3] = 40 + np.arange(5)                       # positional switch slot ids
    num = rng.normal(scale=.5, size=(23, 132)).astype(np.float32)
    num[:, 34:36] = 0
    tt = rng.integers(0, 16, size=23).astype(np.int16)
    return dict(categorical_ids=cat, numeric_features=num, token_type_ids=tt, attention_mask=np.ones(23, bool))


def to_cache(legal, label, position):
    """The authored cache cell for an original row at ``position``: shuffle_bench's lane and label moves."""
    perm = legacy.permutation(position)
    cl = np.array(legal, bool, copy=True); cl[4:] = np.asarray(legal)[4 + perm]
    lab = int(label)
    if lab >= 4:
        lab = 4 + int(np.argsort(perm)[lab - 4])
    return cl, lab, perm


def forward(base, state, inputs, band=0):
    import torch
    hr.set_exact(torch)
    HumanReply, _ = hr.build(torch)
    model = HumanReply(copy.deepcopy(base), bands=True, history=False, events=32, ignore_gender=True)
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(inputs['categorical_ids'].astype(np.int64)),
                     torch.as_tensor(inputs['numeric_features'].astype(np.float32)),
                     torch.as_tensor(inputs['token_type_ids'].astype(np.int64)),
                     torch.as_tensor(inputs['attention_mask'].astype(bool)),
                     band=torch.full((len(inputs['categorical_ids']),), band, dtype=torch.long)).numpy()


class PermutationTest(unittest.TestCase):
    def test_per_position_permutation_is_shuffle_bench_and_inverts(self):
        n = 40
        legal = np.ones((n, 9), bool); legal[:, 4:] = np.random.default_rng(1).random((n, 5)) < .7; legal[:, 4] = True
        label = np.array([4 + int(np.flatnonzero(legal[i, 4:])[-1]) for i in range(n)])
        orig_legal, orig_label = legal.copy(), label.copy()
        cat = np.zeros((n, 23, 41), np.int32); cat[:, 17:22, 3] = 40 + np.arange(5)
        arrays = dict(categorical_ids=cat, numeric_features=np.zeros((n, 23, 132), np.float32),
                      token_type_ids=np.zeros((n, 23), np.int16), attention_mask=np.ones((n, 23), bool),
                      legal=legal, label=label)
        perm = hr.shuffle_bench(arrays, 0)
        for p in range(n):
            np.testing.assert_array_equal(legacy.permutation(p), perm[p])
            np.testing.assert_array_equal(legacy.unpermute_legal(arrays['legal'][p], perm[p]), orig_legal[p])
            self.assertEqual(legacy.unpermute_label(arrays['label'][p], perm[p]), orig_label[p])
        model = np.arange(9, dtype=np.float32)[None].repeat(n, 0)
        out = legacy.unpermute_logits(model, perm)
        for p in range(n):          # the model's lane for original switch slot s is 4 + inv[s]
            inv = np.argsort(perm[p])
            for s in range(5):
                self.assertEqual(out[p, 4 + s], 4 + inv[s])


class LegacyBase(base_tests.Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.dir = tempfile.TemporaryDirectory()
        root = Path(cls.dir.name)
        cls.base_model = unit_base()
        cls.base_file = root/'base.pt'; cls.base_file.write_bytes(b'authored base checkpoint')
        cls.base_sha = hashlib.sha256(cls.base_file.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()
        super().tearDownClass()

    def load_base(self, path, sha):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
            raise scoring.ScoringError('base checkpoint differs from its binding')
        return copy.deepcopy(self.base_model)

    def patched(self):
        return mock.patch.object(legacy, '_load_base', self.load_base)


class IncumbentTest(LegacyBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        root = Path(cls.dir.name)
        probe = cls.open(cls, [base_tests.coverage('probe')])
        r = probe.rows()
        human = np.flatnonzero(r['origin'] == 'human')
        games = sorted({int(g) for g in r['game'][human]})
        cls.none_game = games[-1]                                     # never cached
        cached_games = games[:-1]
        cols = {k: [] for k in legacy.CACHE_COLUMNS}
        cls.planted, cls.position_of = {}, {}
        position = 0
        first, second = cached_games[0], cached_games[1]
        pool = [i for i in human if r['game'][i] in cached_games and r['game'][i] != second]
        cls.absent = pool[0]
        cls.label_differs = next(i for i in pool if i != cls.absent and 0 <= r['label'][i] < 4
                                 and r['legal_action_mask'][i][:4].sum() >= 2)
        used = {cls.absent, cls.label_differs}
        cls.legal_differs = next(i for i in pool if i not in used and not r['legal_action_mask'][i].all())
        used.add(cls.legal_differs)
        cls.split_differs = next(i for i in pool if i not in used)
        cls.ambiguous = [i for i in human if r['game'][i] == second][0]
        source_index = {g['ordinal']: g['source_index'] for g in cls.dataset.read()['games']}
        for g in reversed(cached_games):                               # cache order differs from session order
            for i in [j for j in human if r['game'][j] == g]:
                if i == cls.absent:
                    continue
                copies = 2 if i == cls.ambiguous else 1
                for _ in range(copies):
                    legal = r['legal_action_mask'][i].copy()
                    label = int(r['label'][i])
                    if i == cls.label_differs:
                        label = int([x for x in np.flatnonzero(legal[:4]) if x != label][0])
                    if i == cls.legal_differs:
                        legal[np.flatnonzero(~legal)[0]] = True
                    partial = int(r['censor'][i]) in PARTIAL_CODES
                    cl, lab, _perm = to_cache(legal, label, position)
                    x = row_inputs(1000 + position)
                    for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
                        cols[k].append(x[k])
                    cols['legal'].append(cl); cols['label'].append(lab if label >= 0 else -1)
                    cols['partial'].append(partial); cols['replay'].append(source_index[g])
                    cols['seat'].append(int(r['seat'][i])); cols['turn'].append(int(r['turn'][i]))
                    cols['kind'].append(int(r['kind'][i])); cols['split'].append(0 if i == cls.split_differs else 1)
                    cls.position_of[r['row_id'][i].tobytes()] = position
                    position += 1
        cache = root/'cache'; cache.mkdir()
        files = {}
        for k, v in cols.items():
            np.save(cache/f'{k}.npy', np.stack(v) if np.ndim(v[0]) else np.asarray(v))
            files[k] = hashlib.sha256((cache/f'{k}.npy').read_bytes()).hexdigest()
        fx = cls.fx
        source = root/'source.jsonl'
        source.write_text(''.join(json.dumps(fx.human_source(g, base_tests.GAMES[g][3])) + '\n' for g in cached_games))
        cls.inventory = legacy.CacheInventory(dict(v11=dict(directory=cache, files=files,
            source=(source, hashlib.sha256(source.read_bytes()).hexdigest()))))
        cls.game_tags = {g: 'v11' for g in cached_games}; cls.game_tags[cls.none_game] = None
        raw = legacy.incumbent_keymap(probe, cls.inventory, game_tags=cls.game_tags)
        cls.keymap = (raw, hashlib.sha256(raw).hexdigest())
        cls.state = wrapper_state(cls.base_model, 5)
        cls.human_pt = root/'human.pt'
        torch.save(dict(base_checkpoint=str(cls.base_file), base_checkpoint_sha256=cls.base_sha,
                        wrapper=dict(bands=True, history=False, events=32, ignore_gender=True), state_dict=cls.state),
                   cls.human_pt)
        cls.human_sha = hashlib.sha256(cls.human_pt.read_bytes()).hexdigest()
        cls.report = root/'report.json'
        cls.report.write_text(json.dumps(dict(saved=dict(sha256=cls.human_sha))))
        cls.report_sha = hashlib.sha256(cls.report.read_bytes()).hexdigest()
        cls.cache_cols = {k: np.stack(v) if np.ndim(v[0]) else np.asarray(v) for k, v in cols.items()}

    def coverage(self, mode='unknown', sha=None, keymap=None):
        keymap = keymap or self.keymap
        raw = legacy.incumbent_coverage(keymap[0], expected_sha256=keymap[1], model_sha256=sha or self.human_sha, mode=mode)
        return raw, hashlib.sha256(raw).hexdigest()

    def session(self, **kw):
        return self.open([self.coverage(**kw)], purpose='registered')

    def produce(self, session, **kw):
        import torch
        args = dict(participant=scoring.DEPLOYED_INCUMBENT, human_pt=(self.human_pt, self.human_sha),
                    report=(self.report, self.report_sha), inventory=self.inventory, keymap=self.keymap, mode='unknown',
                    torch=torch, batch_size=64)
        args.update(kw)
        with self.patched():
            return legacy.produce_incumbent(session, **args)

    def test_keymap_declares_every_unjoinable_row_with_its_cause(self):
        doc = legacy.read_keymap(*self.keymap[:1], expected_sha256=self.keymap[1])
        r = self.open([base_tests.coverage('p')]).rows()
        hexid = lambda i: r['row_id'][i].tobytes().hex()
        self.assertEqual(doc['skips'][hexid(self.absent)], 'absent_from_legacy_cache')
        self.assertEqual(doc['skips'][hexid(self.label_differs)], 'legacy_label_differs')
        self.assertEqual(doc['skips'][hexid(self.legal_differs)], 'legacy_legal_differs')
        self.assertEqual(doc['skips'][hexid(self.split_differs)], 'legacy_split_differs')
        self.assertEqual(doc['skips'][hexid(self.ambiguous)], 'legacy_key_ambiguous')
        none_rows = np.flatnonzero((r['origin'] == 'human') & (r['game'] == self.none_game))
        self.assertTrue(all(doc['skips'][hexid(i)] == 'absent_from_legacy_cache' for i in none_rows))
        human = int((r['origin'] == 'human').sum())
        self.assertEqual(len(doc['entries']) + len(doc['skips']), human)
        self.assertEqual(len(doc['skips']), 5 + len(none_rows))

    def test_registered_incumbent_predictions_equal_its_own_cached_inputs(self):
        session = self.session()
        raw = self.produce(session)
        bound = scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(bound.producer, 'legacy-incumbent-cache')
        self.assertEqual(bound.manifest['model_sha256'], self.human_sha)
        r = session.rows()
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        covered = [i for i in np.flatnonzero(r['origin'] == 'human') if r['row_id'][i].tobytes().hex() in doc['entries']]
        positions = [self.position_of[r['row_id'][i].tobytes()] for i in covered]
        inputs = {k: self.cache_cols[k][positions] for k in ('categorical_ids', 'numeric_features', 'token_type_ids',
                                                             'attention_mask')}
        model = forward(self.base_model, self.state, inputs)
        expected = model.copy()
        for row, p in enumerate(positions):          # undo the cache's permutation lane by lane
            perm = legacy.permutation(p)
            for j in range(5):
                expected[row, 4 + perm[j]] = model[row, 4 + j]
        np.testing.assert_array_equal(bound.logits()[covered], expected)
        self.assertTrue(np.isnan(bound.logits()[[i for i in np.flatnonzero(r['origin'] == 'human') if i not in covered]]).all())

    def test_permuted_outputs_are_refused(self):
        session = self.session()
        raw = self.produce(session)
        from gpu_engine.v5_reply_data import read_arrays
        import io
        arrays = read_arrays(raw)
        arrays['logits'] = arrays['logits'][np.random.default_rng(0).permutation(len(arrays['logits']))].copy()
        buffer = io.BytesIO(); np.savez(buffer, **arrays); tampered = buffer.getvalue()
        with self.assertRaises(ValueError):
            scoring.bind(session, tampered, expected_sha256=hashlib.sha256(tampered).hexdigest())
        r = session.rows()
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        covered = [i for i in np.flatnonzero(r['origin'] == 'human') if r['row_id'][i].tobytes().hex() in doc['entries']]
        good = scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest()).logits()[covered]
        shuffled = good[np.random.default_rng(1).permutation(len(good))]
        serial = scoring.serialize_arrays(session, participant=scoring.DEPLOYED_INCUMBENT, row_id=r['row_id'][covered],
                                          logits=shuffled)
        with self.assertRaises(ValueError):          # independently ordered outputs cannot enter a registered session
            scoring.bind(session, serial, expected_sha256=hashlib.sha256(serial).hexdigest())

    def test_foreign_checkpoint_is_refused(self):
        foreign = self.session(sha=hashlib.sha256(b'another arm').hexdigest())
        with self.assertRaises(ValueError) as caught:
            self.produce(foreign)
        self.assertIn('model digest', str(caught.exception))
        with self.assertRaises(ValueError):          # the pinned checkpoint bytes differ
            self.produce(self.session(), human_pt=(self.human_pt, hashlib.sha256(b'x').hexdigest()))
        bad_report = Path(self.dir.name)/'bad-report.json'
        bad_report.write_text(json.dumps(dict(saved=dict(sha256='0' * 64))))
        with self.assertRaises(ValueError):          # checkpoint differs from its report
            self.produce(self.session(), report=(bad_report, hashlib.sha256(bad_report.read_bytes()).hexdigest()))

    def test_wrong_served_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.produce(self.session(), mode='1500_plus')
        foul = self.session(mode='foulplay')
        with self.assertRaises(ValueError):
            self.produce(foul, mode='foulplay')
        band = self.session(mode='1500_plus')
        raw = self.produce(band, mode='1500_plus')            # a declared band mode is served with its band
        self.assertEqual(json.loads(np.load(__import__('io').BytesIO(raw))['header'].tobytes())['export']['band'],
                         hr.BANDS.index('1500_plus'))

    def test_row_joined_by_position_is_refused(self):
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        by_position = dict(doc)
        ordered = sorted(doc['entries'])
        positions = sorted(p for _t, p in doc['entries'].values())
        by_position['entries'] = {rid: ['v11', p] for rid, p in zip(ordered, positions)}   # zip, not identity
        self.assertNotEqual(by_position['entries'], doc['entries'])
        raw = c.canonical(by_position); pinned = (raw, hashlib.sha256(raw).hexdigest())
        session = self.open([self.coverage(keymap=pinned)], purpose='registered')
        with self.assertRaises(ValueError) as caught:
            self.produce(session, keymap=pinned)
        self.assertIn('differs from the session row', str(caught.exception))

    def test_coverage_or_store_that_differs_from_the_key_map_is_refused(self):
        complete = self.open([(lambda raw: (raw, hashlib.sha256(raw).hexdigest()))(scoring.coverage_declaration(
            name=scoring.DEPLOYED_INCUMBENT, model_sha256=self.human_sha, mode='unknown', kind='legacy-incumbent'))],
            purpose='registered')
        with self.assertRaises(ValueError):
            self.produce(complete)
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        other = dict(doc, header=dict(doc['header'], store_sha256='0' * 64))
        raw = c.canonical(other)
        with self.assertRaises(ValueError):
            self.produce(self.session(), keymap=(raw, hashlib.sha256(raw).hexdigest()))


class ControlTest(LegacyBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        from gpu_engine import v5_reply_store as store
        env, fx = cls.env, cls.fx
        declared = cls.dataset.read()
        cls.sources = {g['ordinal']: c.canonical(fx.human_source(g['ordinal'], base_tests.GAMES[g['ordinal']][3]))
                       for g in declared['games'] if g['origin'] == 'human'}
        cls.roster = frozenset(g['game_id'] for g in declared['games'] if g['origin'] == 'human' and g['role'] == 'validation')
        snapshot = store.load_store(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                    expected_binding=env['expected_binding'], purpose='fit')
        try:
            with mock.patch.object(vc, 'reconstruct', cls.fake_reconstruct):
                rows, census = vc.population(snapshot, cls.sources, tables=None, model=None, validation_roster=cls.roster)
        finally:
            snapshot.close()
        cls.arrays = vc.columns(rows)                      # track 4's own finalization of the whole block
        cls.state = wrapper_state(cls.base_model, 9)
        cls.binding = dict(base_checkpoint_sha256=cls.base_sha, extractor_sha256='e' * 64, source_commit='0' * 40,
                           store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                           manifest_sha256=census['fitting_receipt']['manifest_sha256'],
                           roster_sha256=census['roster_sha256'], rows_sha256=census['rows_sha256'], schema=vc.SCHEMA,
                           recipe=vc.RECIPE, population_sha256=vc.population_sha256(cls.arrays),
                           pinned_roster_sha256=census['roster_sha256'], diagnostic=None)
        cls.control_raw = cls.control(cls.binding, cls.state)
        cls.control_sha = hashlib.sha256(cls.control_raw).hexdigest()

    @staticmethod
    def control(binding, state, registered=True):
        import io
        import torch
        buffer = io.BytesIO()
        torch.save(dict(schema=vc.SCHEMA, binding=binding, registered=registered, state_dict=state,
                        wrapper=dict(bands=True, history=False, events=32, ignore_gender=True)), buffer)
        return buffer.getvalue()

    @staticmethod
    def fake_reconstruct(tables, model, row, admitted):
        out = []
        for a in admitted:
            x = row_inputs(int(a['replay']) * 1000 + int(a['decision']) * 2 + int(a['seat']))
            censor = views.CENSORS[int(a['censor'])]
            out.append(dict(x, legal=np.asarray(a['obs']['legal_action_mask'], bool), label=int(a['label']),
                            partial=censor in vc.PARTIAL, censor=int(a['censor']), replay=int(a['replay']),
                            seat=int(a['seat']), turn=int(a['turn']), kind=int(a['kind']), imputation=0,
                            decision=int(a['decision']), rating=float(a['rating'])))
        return out, {}

    def session(self, sha=None, mode='unknown', names=(scoring.HUMAN_CONTROL,)):
        decl = []
        for name in names:
            raw = scoring.coverage_declaration(name=name, model_sha256=sha or self.control_sha, mode=mode,
                                               kind='matched-control')
            decl.append((raw, hashlib.sha256(raw).hexdigest()))
        return self.open(decl, purpose='registered')

    def produce(self, session, **kw):
        import torch
        args = dict(participant=scoring.HUMAN_CONTROL, control_pt=(self.control_raw, self.control_sha),
                    expected_binding=self.binding, base_checkpoint=self.base_file, sources=self.sources, tables=None,
                    model=None, mode='unknown', torch=torch, batch_size=64)
        args.update(kw)
        with self.patched(), mock.patch.object(vc, 'reconstruct', self.fake_reconstruct):
            return legacy.produce_control(session, **args)

    def test_validation_rows_carry_the_trainers_bench_order(self):
        session = self.session()
        raw = self.produce(session)
        bound = scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(bound.producer, 'matched-control-population')
        r = session.rows()
        human = np.flatnonzero(r['origin'] == 'human')
        index = {x.tobytes(): j for j, x in enumerate(self.arrays['row_id'])}
        sel = [index[r['row_id'][i].tobytes()] for i in human]
        self.assertTrue((self.arrays['role'][sel] == 1).all())
        inputs = {k: self.arrays[k][sel] for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask')}
        model = forward(self.base_model, self.state, inputs)
        expected = model.copy()
        for row, j in enumerate(sel):
            perm = self.arrays['bench_perm'][j]
            expected[row, 4 + perm] = model[row, 4:]
        np.testing.assert_array_equal(bound.logits()[human], expected)

    def test_foreign_control_checkpoint_or_binding_is_refused(self):
        with self.assertRaises(ValueError):
            self.produce(self.session(sha=hashlib.sha256(b'another control').hexdigest()))
        with self.assertRaises(ValueError):          # binding differs from the separately pinned one
            self.produce(self.session(), expected_binding=dict(self.binding, recipe=dict(vc.RECIPE, seed=1)))
        other = dict(self.binding, store_sha256='0' * 64)
        raw = self.control(other, self.state)
        sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):          # fitted on another store
            self.produce(self.session(sha=sha), control_pt=(raw, sha), expected_binding=other)
        moved = dict(self.binding, rows_sha256='0' * 64)
        raw = self.control(moved, self.state)
        sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):          # a block order that is not this store's
            self.produce(self.session(sha=sha), control_pt=(raw, sha), expected_binding=moved)
        raw = self.control(self.binding, self.state, registered=False)
        sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):          # a diagnostic control cannot be scored as registered
            self.produce(self.session(sha=sha), control_pt=(raw, sha))

    def test_wrong_served_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.produce(self.session(), mode='unrated')
        with self.assertRaises(ValueError):
            self.produce(self.session(mode='foulplay'), mode='foulplay')

    def test_fresh_order_is_shuffle_bench_over_rows_sorted_by_row_id_and_feeds_the_sensitivity_line(self):
        names = (scoring.HUMAN_CONTROL, legacy.CONTROL_FRESH_ORDER)
        session = self.session(names=names)
        bounds = {}
        for name, order in zip(names, ('population', 'fresh')):
            raw = self.produce(session, participant=name, order=order)
            bounds[name] = scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
            header = json.loads(np.load(__import__('io').BytesIO(raw))['header'].tobytes())
            self.assertEqual(header['export']['order'], order)
            if order == 'fresh':
                fresh_record = header['export']['order_record']
        with self.assertRaises(ValueError):          # the population participant cannot be produced in fresh order
            self.produce(session, participant=scoring.HUMAN_CONTROL, order='fresh')
        with self.assertRaises(ValueError):
            self.produce(session, participant=legacy.CONTROL_FRESH_ORDER, order='population')
        # independent: shuffle_bench over the redacted validation rows of columns(), restored to unshuffled, sorted by id
        r = session.rows()
        human = np.flatnonzero(r['origin'] == 'human')
        index = {x.tobytes(): j for j, x in enumerate(self.arrays['row_id'])}
        ids = sorted(r['row_id'][i].tobytes() for i in human)
        sel = [index[k] for k in ids]
        restored = {}
        for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
            x = self.arrays[k][sel].copy()
            perm = self.arrays['bench_perm'][sel]; inv = np.argsort(perm, 1); rows = np.arange(len(sel))[:, None]
            for base in (hr.BENCH, hr.SWITCHES):
                x[:, base:base + 5] = self.arrays[k][sel][rows, base + inv]
            if k == 'categorical_ids':
                x[:, hr.SWITCHES:hr.SWITCHES + 5, hr.SLOT_ID_COL] = self.arrays[k][sel][:, hr.SWITCHES:hr.SWITCHES + 5,
                                                                                           hr.SLOT_ID_COL]
            restored[k] = x
        legal = np.stack([legacy.unpermute_legal(self.arrays['legal'][j], self.arrays['bench_perm'][j]) for j in sel])
        label = np.asarray([legacy.unpermute_label(self.arrays['label'][j], self.arrays['bench_perm'][j])
                            if self.arrays['label'][j] >= 0 else -1 for j in sel])
        arrays = dict(restored, legal=legal, label=label)
        fresh_perm = hr.shuffle_bench(arrays, 0)
        self.assertEqual(fresh_record['sorted_row_ids_sha256'], hashlib.sha256(b''.join(ids)).hexdigest())
        self.assertEqual(fresh_record['bench_perm_sha256'],
                         hashlib.sha256(np.ascontiguousarray(fresh_perm.astype(np.int64)).tobytes()).hexdigest())
        model = forward(self.base_model, self.state, arrays)
        expected = model.copy()
        for row in range(len(ids)):
            expected[row, 4 + fresh_perm[row]] = model[row, 4:]
        at = {r['row_id'][i].tobytes(): i for i in human}
        got = bounds[legacy.CONTROL_FRESH_ORDER].logits()[[at[k] for k in ids]]
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-5)
        line = legacy.bench_order_sensitivity(session, bounds, replicates=50)
        self.assertTrue(line['descriptive'] and line['selects_nothing'])
        self.assertIn('mean', line['primary'])
        with self.assertRaises(ValueError):          # needs both orders of one checkpoint
            legacy.bench_order_sensitivity(session, {scoring.HUMAN_CONTROL: bounds[scoring.HUMAN_CONTROL]})

    def test_wrong_source_bytes_are_refused(self):
        sources = dict(self.sources)
        first = sorted(o for o in sources if self.dataset.read()['games'][o]['role'] == 'validation')[0]
        sources[first] = sources[first] + b' '
        with self.assertRaises(ValueError):
            self.produce(self.session(), sources=sources)


if __name__ == '__main__':
    unittest.main()
