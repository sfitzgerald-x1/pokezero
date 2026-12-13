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
from gpu_engine import v5_reply_legacy as legacy, v5_reply_metrics as metrics, v5_reply_scoring as scoring, v5_reply_views as views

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
    with legacy._exact(torch):
        return _forward(base, state, inputs, band, torch)


def _forward(base, state, inputs, band, torch):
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


def move_request(lanes=4, **change):
    moves = [dict(id='m%d' % k, pp=5, maxpp=5, disabled=False) for k in range(lanes)]
    for k, entry in change.get('moves', {}).items():
        moves[k].update(entry)
    active = dict(moves=moves, **change.get('flags', {}))
    return {'active': [active]}


class IncumbentTest(LegacyBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        root = Path(cls.dir.name)
        probe = cls.open(cls, [base_tests.coverage('probe')])
        r = probe.rows()
        cls.r = r
        human = np.flatnonzero(r['origin'] == 'human')
        games = sorted({int(g) for g in r['game'][human]})
        cls.none_game = games[-1]                                     # never cached
        cached_games = games[:-1]
        second = cached_games[1]
        pool = [int(i) for i in human if r['game'][i] in cached_games and r['game'][i] != second]
        used = set()

        def take(pred):
            i = next(i for i in pool if i not in used and pred(i))
            used.add(i)
            return i
        full_move = lambda i: 0 <= r['label'][i] < 4 and r['kind'][i] == 0
        plain = lambda i: full_move(i) and r['decision'][i] != base_tests.STRUGGLE_DECISION
        illegal_move = lambda i: not r['legal_action_mask'][i][:4].all()
        illegal_switch = lambda i: not r['legal_action_mask'][i][4:].all()
        cls.absent = take(lambda i: True)
        cls.label_differs = take(lambda i: plain(i) and r['legal_action_mask'][i][:4].sum() >= 2)
        cls.split_differs = take(lambda i: True)
        cls.outside = take(lambda i: plain(i) and r['legal_action_mask'][i].sum() >= 2)
        cls.pp_row = take(lambda i: plain(i) and illegal_move(i))
        cls.restricted_row = take(lambda i: plain(i) and illegal_move(i))
        cls.other_row = take(lambda i: plain(i) and illegal_move(i))
        cls.trap_row = take(lambda i: plain(i) and illegal_switch(i))
        cls.struggle_row = take(lambda i: r['decision'][i] == base_tests.STRUGGLE_DECISION and r['kind'][i] == 0
                                and illegal_move(i))
        cls.ambiguous = [int(i) for i in human if r['game'][i] == second][0]
        lane = lambda i, lo, hi: int(next(j for j in range(lo, hi) if not r['legal_action_mask'][i][j]))
        cls.extra_lane = {cls.pp_row: lane(cls.pp_row, 0, 4), cls.restricted_row: lane(cls.restricted_row, 0, 4),
                          cls.other_row: lane(cls.other_row, 0, 4), cls.trap_row: lane(cls.trap_row, 4, 9),
                          cls.struggle_row: lane(cls.struggle_row, 0, 4)}
        requests = {}
        key = lambda i: (int(r['decision'][i]), int(r['seat'][i]))
        for i, req in ((cls.pp_row, move_request(moves={cls.extra_lane[cls.pp_row]: dict(pp=0, disabled=True)})),
                       (cls.restricted_row, move_request(moves={cls.extra_lane[cls.restricted_row]: dict(disabled=True)})),
                       (cls.other_row, move_request()),
                       (cls.trap_row, move_request(flags=dict(trapped=True))),
                       (cls.struggle_row, {'active': [dict(moves=[dict(id='struggle', pp=1, maxpp=1, disabled=False)])]})):
            requests.setdefault(int(r['game'][i]), {})[key(i)] = (req, ())
        cls.requests = requests
        cols = {k: [] for k in legacy.CACHE_COLUMNS}
        cls.position_of = {}
        position = 0
        source_index = {g['ordinal']: g['source_index'] for g in cls.dataset.read()['games']}
        for g in reversed(cached_games):                               # cache order differs from session order
            for i in [int(j) for j in human if r['game'][j] == g]:
                if i == cls.absent:
                    continue
                for _ in range(2 if i == cls.ambiguous else 1):
                    legal = r['legal_action_mask'][i].copy()
                    label = int(r['label'][i])
                    if i == cls.label_differs:
                        label = int([x for x in np.flatnonzero(legal[:4]) if x != label][0])
                    if i in cls.extra_lane:
                        legal[cls.extra_lane[i]] = True
                    if i == cls.outside:
                        legal[label] = False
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
        source.write_text(''.join(json.dumps(base_tests.human_source(g, base_tests.GAMES[g][3])) + '\n' for g in cached_games))
        cls.cache_dir, cls.cache_files, cls.source = cache, files, source
        cls.wanted = dict(v11=[source_index[g] for g in cached_games])
        cls.inventory = legacy.CacheInventory(dict(v11=dict(directory=cache, files=files,
            source=(source, hashlib.sha256(source.read_bytes()).hexdigest()))), wanted=cls.wanted)
        cls.game_tags = {g: 'v11' for g in cached_games}; cls.game_tags[cls.none_game] = None
        raw = legacy.incumbent_keymap(probe, cls.inventory, game_tags=cls.game_tags, requests=cls.requests)
        cls.authored_keymap = (raw, hashlib.sha256(raw).hexdigest())
        # the checked route: frozen_requests stood in by the authored evidence (the real route runs on cluster data)
        with mock.patch.object(legacy, 'frozen_requests', lambda tables, dataset, g, src: cls.requests.get(g, {})):
            raw = legacy.incumbent_keymap(probe, cls.inventory, game_tags=cls.game_tags, tables=object(),
                                          sources={g: b'' for g in cached_games})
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

    def session(self, purpose='registered', others=(), **kw):
        keymap = kw.get('keymap') or self.keymap
        return self.open([self.coverage(**kw)] + [base_tests.coverage(n) for n in others], purpose=purpose,
                         incumbent_keymap=keymap)

    def produce(self, session, **kw):
        import torch
        args = dict(participant=scoring.DEPLOYED_INCUMBENT, human_pt=(self.human_pt, self.human_sha),
                    report=(self.report, self.report_sha), inventory=self.inventory, keymap=self.keymap, mode='unknown',
                    torch=torch, batch_size=64)
        args.update(kw)
        with self.patched():
            return legacy.produce_incumbent(session, **args)

    def bound(self, session, **kw):
        raw = self.produce(session, **kw)
        return scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def hexid(self, i):
        return self.r['row_id'][i].tobytes().hex()

    def test_mask_differing_rows_join_with_their_request_cause(self):
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        cause = lambda i: doc['entries'][self.hexid(i)][3]
        self.assertEqual(cause(self.pp_row), 'corrected_move_availability')
        self.assertIn('pp_exhausted', doc['entries'][self.hexid(self.pp_row)][4][0])
        self.assertEqual(cause(self.restricted_row), 'corrected_move_availability')
        self.assertIn('restricted', doc['entries'][self.hexid(self.restricted_row)][4][0])
        self.assertEqual(cause(self.trap_row), 'trapping_evidence')
        self.assertEqual(cause(self.struggle_row), 'struggle_state_representation')
        self.assertEqual(cause(self.other_row), 'other')
        self.assertIn('usable_in_v5_request', doc['entries'][self.hexid(self.other_row)][4][0])
        self.assertEqual(doc['skips'][self.hexid(self.absent)], 'absent_from_legacy_cache')
        self.assertEqual(doc['skips'][self.hexid(self.label_differs)], 'legacy_label_differs')
        self.assertEqual(doc['skips'][self.hexid(self.split_differs)], 'legacy_split_differs')
        self.assertEqual(doc['skips'][self.hexid(self.ambiguous)], 'legacy_key_ambiguous')
        self.assertEqual(doc['skips'][self.hexid(self.outside)], scoring.LABEL_OUTSIDE)
        r = self.r
        none_rows = np.flatnonzero((r['origin'] == 'human') & (r['game'] == self.none_game))
        self.assertTrue(all(doc['skips'][self.hexid(i)] == 'absent_from_legacy_cache' for i in none_rows))
        self.assertEqual(len(doc['skips']), 5 + len(none_rows))
        differing = {rid for rid, e in doc['entries'].items() if e[3] != 'agree'}
        self.assertEqual(differing, {self.hexid(i) for i in self.extra_lane})

    def test_incumbent_scored_on_its_own_inputs_and_served_masks(self):
        session = self.session()
        bound = self.bound(session)
        self.assertEqual(bound.producer, 'legacy-incumbent-cache')
        r = session.rows()
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        covered = [i for i in np.flatnonzero(r['origin'] == 'human') if r['row_id'][i].tobytes().hex() in doc['entries']]
        self.assertTrue(set(self.extra_lane) <= set(covered))      # a mask-differing row joins under the primary join
        positions = [self.position_of[r['row_id'][i].tobytes()] for i in covered]
        inputs = {k: self.cache_cols[k][positions] for k in ('categorical_ids', 'numeric_features', 'token_type_ids',
                                                             'attention_mask')}
        model = forward(self.base_model, self.state, inputs)
        expected = model.copy(); served = np.zeros((len(covered), 9), bool)
        for row, p in enumerate(positions):
            perm = legacy.permutation(p)
            expected[row, 4 + perm] = model[row, 4:]
            served[row] = legacy.unpermute_legal(self.cache_cols['legal'][p], perm)
        np.testing.assert_array_equal(bound.logits()[covered], expected)
        np.testing.assert_array_equal(bound.served_legal()[covered], served)
        for i in self.extra_lane:
            self.assertFalse(np.array_equal(bound.served_legal()[i], r['legal_action_mask'][i]))
        self.assertTrue(np.isnan(bound.logits()[[i for i in np.flatnonzero(r['origin'] == 'human') if i not in covered]]).all())

    def contrast_session(self):
        session = self.session(purpose='synthetic', others=('cand', 'ctl'))
        bounds = dict(cand=self.produce_synthetic(session, 'cand', 1.), ctl=self.produce_synthetic(session, 'ctl', -1.))
        bounds[scoring.DEPLOYED_INCUMBENT] = self.bound(session)
        return session, bounds

    def produce_synthetic(self, session, name, sign):
        raw = scoring.produce_predictions(session, participant=name,
                                          forward=lambda b: sign * base_tests.forward(b), batch_size=64)
        return scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_label_outside_the_served_mask_is_excluded_for_both_sides_and_counted(self):
        session, bounds = self.contrast_session()
        r = session.rows()
        primary = set(r['primary'].tolist())
        self.assertIn(self.outside, primary)          # the incumbent never shrinks the primary rows
        population = scoring.incumbent_population(session)
        self.assertEqual(population['label_outside'], 1)
        self.assertEqual(population['excluded_both_sides'], {scoring.LABEL_OUTSIDE: 1})
        self.assertFalse(population['stop'])
        pair = scoring.paired_diagnostic(session, bounds, 'cand', scoring.DEPLOYED_INCUMBENT, replicates=20)
        skipped = {int(i) for i in r['primary'] if self.hexid(int(i)) in
                   legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])['skips']}
        self.assertEqual(pair['rows'], len(primary - skipped))
        self.assertEqual(pair['incumbent_population']['label_outside'], 1)
        self.assertIn(scoring.LABEL_OUTSIDE, pair['declared_skips'][scoring.DEPLOYED_INCUMBENT]['causes'])
        plain = scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20)
        self.assertEqual(plain['rows'], len(primary))  # new model vs control keeps every primary row
        self.assertEqual(scoring.incumbent_population(session, other='cand')['label_outside'], 1)
        result = scoring.score(session, bounds)
        self.assertEqual(result['models'][scoring.DEPLOYED_INCUMBENT]['rows'], len(primary) - len(skipped))

    def test_stop_above_half_a_percent(self):
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        r = self.r
        primary_ids = {self.hexid(int(i)) for i in self.open([base_tests.coverage('p')]).rows()['primary']}
        moved = sorted(rid for rid, e in doc['entries'].items() if rid in primary_ids and e[3] == 'agree')[:10]
        stopped = dict(doc, entries={k: v for k, v in doc['entries'].items() if k not in moved},
                       skips=dict(doc['skips'], **{k: scoring.LABEL_OUTSIDE for k in moved}))
        raw = c.canonical(stopped); km = (raw, hashlib.sha256(raw).hexdigest())
        session = self.open([self.coverage(keymap=km), base_tests.coverage('cand')], incumbent_keymap=km)
        with self.assertRaises(ValueError) as caught:          # the STOP of the cand - incumbent contrast
            scoring.incumbent_population(session, other='cand')
        self.assertIn('STOP', str(caught.exception))
        self.assertTrue(scoring.incumbent_population(session)['descriptive'])   # the incumbent alone: descriptive
        bounds = dict(cand=self.produce_synthetic(session, 'cand', 1.))
        bounds[scoring.DEPLOYED_INCUMBENT] = self.bound(session, keymap=km)
        with self.assertRaises(ValueError) as caught:      # no comparison is computed
            scoring.paired_diagnostic(session, bounds, 'cand', scoring.DEPLOYED_INCUMBENT, replicates=20)
        self.assertIn('STOP', str(caught.exception))
        with self.assertRaises(ValueError):
            scoring.incumbent_sensitivity(session, bounds, 'cand', replicates=20)

    def test_strict_join_sensitivity_splits_corrected_rows_by_cause(self):
        session, bounds = self.contrast_session()
        line = scoring.incumbent_sensitivity(session, bounds, 'cand', replicates=20)
        self.assertTrue(line['descriptive'] and line['selects_nothing'])
        by = line['corrected_request_rows']
        self.assertEqual(by['corrected_move_availability']['rows'], 2)
        self.assertEqual(by['trapping_evidence']['rows'], 1)
        self.assertEqual(by['other']['rows'], 1)
        self.assertEqual(by['struggle_state_representation']['rows'], 0)   # union rows are not primary rows
        self.assertEqual(line['strict_join_rows'], line['primary_join_rows'] - 4)
        self.assertEqual(line['strict_join_rows'] + sum(v['rows'] for v in by.values()), line['primary_join_rows'])
        for cause in ('corrected_move_availability', 'trapping_evidence', 'other'):
            self.assertTrue(all(np.isfinite(v) for v in by[cause]['loss'].values()))
        self.assertIn('mean', line['strict'])
        struggle = line['struggle_state_cause']                  # its own counted line on eligible union rows
        self.assertEqual(struggle['rows'], 1)
        self.assertGreaterEqual(struggle['union_rows'], 1)
        self.assertTrue(all(np.isfinite(v) for v in struggle['loss'].values()))
        self.assertIn('not model-only skill', line.get('effect', ''))
        pair = scoring.paired_diagnostic(session, bounds, 'cand', scoring.DEPLOYED_INCUMBENT, replicates=20)
        self.assertIn('total served-system and builder effect', pair.get('effect', ''))
        self.assertNotIn('effect', scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20))

    def guarded_inventory(self, holdout_game_index):
        """A copy of the cache with one cached game's rows in the hold-out split, built with every column read
        logged (column, rows): the split-only read must come first and no hold-out row's other columns are read."""
        import shutil
        d = Path(tempfile.mkdtemp(dir=self.dir.name, prefix='cache-'))
        for k in legacy.CACHE_COLUMNS:
            shutil.copy(self.cache_dir/f'{k}.npy', d/f'{k}.npy')
        split = np.load(d/'split.npy'); replay = np.load(d/'replay.npy')
        held = np.flatnonzero(replay == holdout_game_index)
        split[held] = 2; np.save(d/'split.npy', split)
        files = {k: hashlib.sha256((d/f'{k}.npy').read_bytes()).hexdigest() for k in legacy.CACHE_COLUMNS}
        log = []
        real = legacy._memmap

        class Guard:
            def __init__(self, mm, name):
                self.mm, self.name = mm, name

            def __len__(self):
                return len(self.mm)

            def __array__(self, dtype=None, copy=None):
                log.append((self.name, None)); return np.asarray(self.mm)

            def __getitem__(self, idx):
                log.append((self.name, np.asarray(idx).copy())); return self.mm[idx]
        with mock.patch.object(legacy, '_memmap', lambda f: Guard(real(f), Path(f.name).stem)):
            inventory = legacy.CacheInventory(dict(v11=dict(directory=d, files=files,
                source=(self.source, hashlib.sha256(self.source.read_bytes()).hexdigest()))), wanted=self.wanted)
        return inventory, set(held.tolist()), log

    def test_hold_out_rows_are_never_decoded(self):
        """PREREG 11:49 entry, item 10, and the reviewer's synthetic split-2 read."""
        game = sorted(g for g, t in self.game_tags.items() if t is not None)[0]
        index = self.dataset.read()['games'][game]['source_index']
        inventory, held, log = self.guarded_inventory(index)
        self.assertTrue(held)
        self.assertEqual(log[0], ('split', None))                   # the split-only read comes first, alone
        for name, rows in log[1:]:
            self.assertIsNotNone(rows, f'{name} read whole')
            if name != 'replay':                                    # identity only for hold-out rows
                self.assertFalse(set(np.asarray(rows).ravel().tolist()) & held, f'hold-out rows of {name} decoded')
        for p in held:                                              # the synthetic split-2 read is refused
            with self.assertRaises(ValueError):
                inventory.row('v11', p, ('label', 'legal'))
        self.assertTrue(inventory.holdout_game('v11', index))
        probe = self.open([base_tests.coverage('probe')])
        raw = legacy.incumbent_keymap(probe, inventory, game_tags=self.game_tags, requests=self.requests)
        doc = legacy.read_keymap(raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        r = self.r
        for i in np.flatnonzero((r['origin'] == 'human') & (r['game'] == game)):
            self.assertEqual(doc['skips'][self.hexid(int(i))], 'legacy_split_differs')

    def test_the_cache_snapshot_is_immutable_and_bound_before_prediction(self):
        """The reviewer's in-memory swap of feature rows under an unchanged digest is refused."""
        with self.assertRaises(AttributeError):
            self.inventory._rows = {}
        session = self.session()
        inventory = legacy.CacheInventory(dict(v11=dict(directory=self.cache_dir, files=self.cache_files,
            source=(self.source, hashlib.sha256(self.source.read_bytes()).hexdigest()))), wanted=self.wanted)
        self.assertEqual(inventory.sha256, self.inventory.sha256)
        features = inventory._rows['v11']['numeric_features']
        features.setflags(write=True)
        features[[0, 1]] = features[[1, 0]]                       # swap two rows' features in memory
        with self.assertRaises(ValueError) as caught:
            self.produce(session, inventory=inventory)
        self.assertIn('snapshot', str(caught.exception))
        changed = Path(self.dir.name)/'source-changed.jsonl'
        changed.write_bytes(self.source.read_bytes() + b'\n')
        with self.assertRaises(ValueError):                         # the source is read once, against its pin
            legacy.CacheInventory(dict(v11=dict(directory=self.cache_dir, files=self.cache_files,
                source=(changed, hashlib.sha256(self.source.read_bytes()).hexdigest()))), wanted=self.wanted)

    def test_a_registered_session_binds_a_frozen_route_key_map_before_prediction(self):
        with self.assertRaises(ValueError) as caught:              # no key map bound
            self.open([self.coverage()], purpose='registered')
        self.assertIn('binds the incumbent key map', str(caught.exception))
        with self.assertRaises(ValueError) as caught:              # authored request evidence
            self.open([self.coverage(keymap=self.authored_keymap)], purpose='registered',
                      incumbent_keymap=self.authored_keymap)
        self.assertIn('frozen route', str(caught.exception))
        with self.assertRaises(ValueError):                         # authored evidence from a registered session
            legacy.incumbent_keymap(self.session(), self.inventory, game_tags=self.game_tags, requests=self.requests)
        session = self.session()
        self.assertEqual(session._state['incumbent_binding']['keymap_sha256'], self.keymap[1])
        with self.assertRaises(ValueError) as caught:              # production with another key map than the bound one
            self.produce(session, keymap=self.authored_keymap)
        self.assertIn('did not bind this key map', str(caught.exception))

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
        arrays = read_arrays(raw)
        arrays['legal'] = arrays['legal'][::-1].copy()          # served masks moved to other rows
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
        with self.assertRaises(ValueError):
            scoring.bind(session, serial, expected_sha256=hashlib.sha256(serial).hexdigest())

    def test_foreign_checkpoint_is_refused(self):
        foreign = self.session(sha=hashlib.sha256(b'another arm').hexdigest())
        with self.assertRaises(ValueError) as caught:
            self.produce(foreign)
        self.assertIn('model digest', str(caught.exception))
        with self.assertRaises(ValueError):
            self.produce(self.session(), human_pt=(self.human_pt, hashlib.sha256(b'x').hexdigest()))
        bad_report = Path(self.dir.name)/'bad-report.json'
        bad_report.write_text(json.dumps(dict(saved=dict(sha256='0' * 64))))
        with self.assertRaises(ValueError):
            self.produce(self.session(), report=(bad_report, hashlib.sha256(bad_report.read_bytes()).hexdigest()))

    def test_wrong_served_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.produce(self.session(), mode='1500_plus')
        with self.assertRaises(ValueError):
            self.produce(self.session(mode='foulplay'), mode='foulplay')
        raw = self.produce(self.session(mode='1500_plus'), mode='1500_plus')
        self.assertEqual(json.loads(np.load(__import__('io').BytesIO(raw))['header'].tobytes())['export']['band'],
                         hr.BANDS.index('1500_plus'))

    def test_row_joined_by_position_is_refused(self):
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        ordered = sorted(doc['entries'])
        values = sorted(doc['entries'].values(), key=lambda e: e[1])
        by_position = dict(doc, entries={rid: v for rid, v in zip(ordered, values)})   # zip, not identity
        self.assertNotEqual(by_position['entries'], doc['entries'])
        raw = c.canonical(by_position); pinned = (raw, hashlib.sha256(raw).hexdigest())
        with self.assertRaises(ValueError) as caught:
            self.produce(self.session(keymap=pinned), keymap=pinned)
        self.assertIn('differs from the session row', str(caught.exception))

    def test_coverage_or_store_that_differs_from_the_key_map_is_refused(self):
        complete = [(lambda raw: (raw, hashlib.sha256(raw).hexdigest()))(scoring.coverage_declaration(
            name=scoring.DEPLOYED_INCUMBENT, model_sha256=self.human_sha, mode='unknown', kind='legacy-incumbent'))]
        with self.assertRaises(ValueError) as caught:      # coverage that is not the key map's is refused at open
            self.open(complete, purpose='registered', incumbent_keymap=self.keymap)
        self.assertIn('declared coverage differs from the key map', str(caught.exception))
        unbound = self.open(complete)                       # a synthetic session that never bound the key map
        with self.assertRaises(ValueError) as caught:
            self.produce(unbound)
        self.assertIn('did not bind this key map', str(caught.exception))
        doc = legacy.read_keymap(self.keymap[0], expected_sha256=self.keymap[1])
        other = dict(doc, header=dict(doc['header'], store_sha256='0' * 64))
        raw = c.canonical(other)
        with self.assertRaises(ValueError):
            self.produce(self.session(), keymap=(raw, hashlib.sha256(raw).hexdigest()))

    def test_temperature_families_rows_digests_and_refusals(self):
        session, bounds = self.contrast_session()
        temps = scoring.fit_validation_temperatures(session, bounds)
        r = session.rows()
        primary = r['primary']
        inc_rows = scoring._family_rows(session._state, 'incumbent')
        self.assertEqual(sorted(temps['primary']), ['cand', 'ctl'])          # the incumbent plays no part
        self.assertEqual(sorted(temps['incumbent']), sorted(['cand', 'ctl', scoring.DEPLOYED_INCUMBENT]))
        digest = lambda rows: scoring._sha_arrays(r['row_id'][rows])
        for t in temps['primary'].values():
            self.assertEqual((t.family, t.rows, t.rows_sha256), ('primary', len(primary), digest(primary)))
        for t in temps['incumbent'].values():
            self.assertEqual((t.family, t.rows, t.rows_sha256), ('incumbent', len(inc_rows), digest(inc_rows)))
        self.assertLess(len(inc_rows), len(primary))
        self.assertEqual(set(temps['comparison']), {'cand', 'ctl'})
        kw = dict(temperatures=temps, calibration_session=session.identity)
        a = scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20, **kw)
        self.assertEqual(a['temperature_family'], 'primary')
        self.assertEqual(a['temperatures']['cand'], temps['primary']['cand'].value)
        b = scoring.paired_diagnostic(session, bounds, 'cand', scoring.DEPLOYED_INCUMBENT, replicates=20, **kw)
        self.assertEqual(b['temperature_family'], 'incumbent')
        self.assertEqual(b['temperatures']['cand'], temps['incumbent']['cand'].value)
        swapped = dict(temps, primary=temps['incumbent'])            # a temperature from the wrong family
        with self.assertRaises(ValueError) as caught:               # only a verified set is accepted at all
            scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20, temperatures=swapped,
                                      calibration_session=session.identity)
        self.assertIn('verified validation fit', str(caught.exception))
        forged = object.__new__(scoring.TemperatureSet)               # a set whose family holds another family's values
        fams = dict(temps._families, primary=dict(temps._families['incumbent']))
        for key, value in (('_families', fams), ('_session', temps.session),
                           ('_identity', scoring._tset_identity(fams, temps.session)), ('_token', temps._token)):
            object.__setattr__(forged, key, value)
        with self.assertRaises(ValueError) as caught:
            scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20, temperatures=forged,
                                      calibration_session=session.identity)
        self.assertIn('another contrast family', str(caught.exception))
        object.__setattr__(forged, '_identity', temps.identity)        # an altered set under the original identity
        with self.assertRaises(ValueError) as caught:
            scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20, temperatures=forged,
                                      calibration_session=session.identity)
        self.assertIn('differs from its identity', str(caught.exception))
        swapped = dict(temps, incumbent=dict(temps['incumbent'], cand=temps['primary']['cand']))
        with self.assertRaises(ValueError):
            scoring.paired_diagnostic(session, bounds, 'cand', scoring.DEPLOYED_INCUMBENT, replicates=20,
                                      temperatures=swapped, calibration_session=session.identity)
        other = self.session(purpose='synthetic', others=('cand', 'ctl', 'extra'))
        o_bounds = dict(cand=self.produce_synthetic(other, 'cand', 1.), ctl=self.produce_synthetic(other, 'ctl', -1.),
                        extra=self.produce_synthetic(other, 'extra', 1.))
        o_bounds[scoring.DEPLOYED_INCUMBENT] = self.bound(other)
        o_temps = scoring.fit_validation_temperatures(other, o_bounds)
        with self.assertRaises(ValueError):                         # another session's row set
            scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20, temperatures=o_temps,
                                      calibration_session=session.identity)
        result = scoring.score(session, bounds, **kw)
        self.assertEqual(list(result)[0], 'temperature_flags')       # first page
        self.assertEqual(result['participants'][scoring.DEPLOYED_INCUMBENT]['temperature'],
                         temps['incumbent'][scoring.DEPLOYED_INCUMBENT].value)
        self.assertEqual(result['temperatures']['comparison'], temps['comparison'])

    def test_two_percent_temperature_flag(self):
        flagged = scoring.temperature_comparison(dict(a=1.0, b=1.0), dict(a=1.025, b=1.019))
        self.assertTrue(flagged['a']['flag']); self.assertFalse(flagged['b']['flag'])
        self.assertAlmostEqual(flagged['a']['difference'], .025)
        session = self.session(purpose='synthetic', others=('cand', 'ctl'))
        r = session.rows()
        hidden = {r['row_id'][i].tobytes() for i in np.flatnonzero(r['game'] == self.none_game)}

        def overconfident(batch):                    # mid-grid calibrated, but confidently wrong only on rows
            legal = np.asarray(batch['legal_action_mask']); label = np.asarray(batch['label'])   # the incumbent lacks
            out = np.where(legal, 0., -30.).astype(np.float32)
            full = np.flatnonzero(label >= 0); out[full, label[full]] += 2.
            for k, rid in enumerate(batch['row_id']):
                if rid.tobytes() in hidden:
                    legal = np.flatnonzero(batch['legal_action_mask'][k]); wrong = [x for x in legal if x != batch['label'][k]]
                    if wrong and batch['label'][k] >= 0:
                        out[k] = -20.; out[k, wrong[0]] = 20.
            return out
        raw = scoring.produce_predictions(session, participant='cand', forward=overconfident, batch_size=64)
        bounds = dict(cand=scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest()),
                      ctl=self.produce_synthetic(session, 'ctl', -1.))
        bounds[scoring.DEPLOYED_INCUMBENT] = self.bound(session)
        temps = scoring.fit_validation_temperatures(session, bounds)
        self.assertIn('cand', temps['flags'])
        result = scoring.score(session, bounds, temperatures=temps, calibration_session=session.identity)
        self.assertIn('cand', result['temperature_flags'])           # reported; nothing stops
        scoring.paired_diagnostic(session, bounds, 'cand', 'ctl', replicates=20, temperatures=temps,
                                  calibration_session=session.identity)

    def test_mask_cause_classifier(self):
        legal = np.array([1, 1, 0, 0, 1, 1, 0, 0, 0], bool)
        served = legal.copy(); served[2] = True
        self.assertEqual(legacy.mask_cause(legal, legal, None, ())[0], 'agree')
        self.assertEqual(legacy.mask_cause(legal, served, move_request(moves={2: dict(pp=0)}), ())[0],
                         'corrected_move_availability')
        self.assertEqual(legacy.mask_cause(legal, served, move_request(), ())[0], 'other')
        self.assertEqual(legacy.mask_cause(legal, served, None, ('refused',))[0], 'other')
        trap = legal.copy(); trap[6] = True
        self.assertEqual(legacy.mask_cause(legal, trap, move_request(flags=dict(maybeTrapped=True)), ())[0],
                         'trapping_evidence')
        both = served.copy(); both[6] = True
        cause, details = legacy.mask_cause(legal, both, move_request(moves={2: dict(pp=0)}, flags=dict(trapped=True)), ())
        self.assertEqual(cause, 'other'); self.assertEqual(len(details), 2)
        fewer = legal.copy(); fewer[1] = False
        self.assertEqual(legacy.mask_cause(legal, fewer, move_request(), ())[0], 'other')


class ControlTest(LegacyBase):
    """Track 4's v2 control.pt: signature, pinned record, roster, and the rebuilt control block."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch
        from gpu_engine import v5_reply_store as store
        env, fx = cls.env, cls.fx
        root = Path(cls.dir.name)
        declared = cls.dataset.read()
        cls.source_docs = {g['ordinal']: c.canonical(base_tests.human_source(g['ordinal'], base_tests.GAMES[g['ordinal']][3]))
                           for g in declared['games'] if g['origin'] == 'human'}
        sources = lambda ordinal: cls.source_docs.get(ordinal)
        roster = sorted(g['game_id'] for g in declared['games'] if g['origin'] == 'human' and g['role'] == 'validation')
        cls.roster = root/'roster.json'; cls.roster.write_bytes(json.dumps(roster).encode())
        cls.roster_pin = root/'roster-pin.json'      # the Captain's roster pin document (authored here)
        cls.roster_pin.write_bytes(json.dumps(dict(roster_sha256=vc.roster_sha256(roster), games=len(roster))).encode())
        cls.build_head = base_tests.Base.build_pin(env)  # the session's registered BUILD pin (bytes, digest)
        cls.extractor = root/'extractor.bin'; cls.extractor.write_bytes(b'authored extractor')
        snapshot = store.load_store(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                    expected_binding=env['expected_binding'], purpose='fit')
        receipt = snapshot.fitting_receipt()
        cls.pins, cls.pins_sha = cls.write_pins(root/'pins.json', env, receipt, roster)
        record = vc.read_pins(cls.pins, cls.pins_sha)
        try:
            with mock.patch.object(vc, 'reconstruct', cls.fake_reconstruct):
                cls.arrays, census = vc.materialize(snapshot, sources, tables=None, model=None,
                                                    roster=vc.read_roster(cls.roster, record, cls.roster_pin))
        finally:
            snapshot.close()
        cls.state = wrapper_state(cls.base_model, 9)
        from gpu_engine import v5_reply_train as fit
        cls.signature = dict(schema=vc.SIGNATURE_SCHEMA, mode='registered', registered=True, pins_sha256=cls.pins_sha,
                             recipe=dict(vc.RECIPE), diagnostic=None,
                             build=fit.require_build_head(env['expected_binding'], build_pin=cls.build_head[0],
                                                          build_pin_sha256=cls.build_head[1]),
                             rows_sha256=census['rows_sha256'], population_sha256=census['population_sha256'],
                             validation_sha256=census['validation_sha256'], roles=census['roles'],
                             archive_rows_not_consumed=census['archive_rows_not_consumed'], fitting_receipt=receipt)
        val = np.flatnonzero(cls.arrays['role'] == 1)
        HumanReply, embed_tokens = hr.build(torch)
        net = HumanReply(copy.deepcopy(cls.base_model), bands=True, history=False, events=32, ignore_gender=True)
        net.load_state_dict(cls.state)
        with legacy._exact(torch):         # the trainer's stored served-mode (band 0) predictions, agreed routine
            cls.val, cls.stored = legacy._block_probabilities(net, torch, cls.arrays, 0)
        cls.true_legal = np.asarray(cls.arrays['legal'])[cls.val]
        cls.runs = {}
        cls.control_raw = cls.control(cls.signature, cls.state)
        cls.control_sha = hashlib.sha256(cls.control_raw).hexdigest()

    @classmethod
    def write_pins(cls, path, env, receipt, roster, **change):
        doc = dict(schema=vc.PINS_SCHEMA,
                   store=dict(store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                              manifest_sha256=receipt['manifest_sha256'], binding=env['expected_binding']),
                   roster=dict(file_sha256=hashlib.sha256(cls.roster.read_bytes()).hexdigest(),
                               membership_sha256=vc.roster_sha256(roster), games=len(roster),
                               pin_document_sha256=hashlib.sha256(cls.roster_pin.read_bytes()).hexdigest()),
                   extractor_sha256=hashlib.sha256(cls.extractor.read_bytes()).hexdigest(),
                   base_checkpoint_sha256=cls.base_sha, source_archive_sha256=cls.FIT_ARCHIVE[1],
                   build_pin_sha256=cls.build_head[1])
        doc.update(change)
        path.write_bytes(json.dumps(doc).encode())
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def control(cls, signature, state, registered=True, schema=None, predictions=None):
        """control.pt v4 and its run directory: a complete generation holding the selected model, its own-band
        validation predictions and (in selected.pt, digest in the document) its served-mode predictions (default: the
        exact CPU forward), published with the trainer's own publisher."""
        import io
        import tempfile as tf
        import torch
        from gpu_engine import v5_reply_train as fit
        predictions = cls.stored if predictions is None else predictions
        buffer = io.BytesIO(); np.save(buffer, np.ascontiguousarray(predictions, np.float32), allow_pickle=False)
        npy = buffer.getvalue()
        run = Path(tf.mkdtemp(dir=cls.dir.name, prefix='run-'))
        served_sha = hashlib.sha256(npy).hexdigest()
        document = dict(schema=fit.GENERATION_SCHEMA, signature=signature, signature_sha256=c.sha(signature), step=6,
                        complete=True, best=dict(step=0, val_nll=1.0), history=[], applied_lr={}, previous=None,
                        served_predictions_sha256=served_sha)
        selected = dict(model=state, step=0, served_predictions=torch.from_numpy(np.frombuffer(npy, np.uint8).copy()))
        digest = fit.publish_generation(run, document, {'state.pt': fit._torch_bytes(dict()),
                                                        'selected.pt': fit._torch_bytes(selected),
                                                        'predictions.npy': npy})
        buffer = io.BytesIO()
        torch.save(dict(schema=schema or vc.SCHEMA, signature=signature, registered=registered, state_dict=state,
                        generation_sha256=digest, predictions_sha256=hashlib.sha256(npy).hexdigest(),
                        served_predictions_sha256=served_sha,
                        wrapper=dict(bands=True, history=False, events=32, ignore_gender=True)), buffer)
        raw = buffer.getvalue()
        cls.runs[hashlib.sha256(raw).hexdigest()] = run
        return raw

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
        return out

    def load_base(self, path, pins):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != pins['base_checkpoint_sha256']:
            raise vc.ControlError('base trunk differs from its pin')
        return copy.deepcopy(self.base_model)

    def load_encoder(self, extractor, pins, **_kw):
        if hashlib.sha256(Path(extractor).read_bytes()).hexdigest() != pins['extractor_sha256']:
            raise vc.ControlError('extractor differs from its pin')
        return None, None

    def session(self, sha=None, mode='unknown', names=(scoring.HUMAN_CONTROL,), purpose='registered'):
        decl = []
        for name in names:
            raw = scoring.coverage_declaration(name=name, model_sha256=sha or self.control_sha, mode=mode,
                                               kind='matched-control')
            decl.append((raw, hashlib.sha256(raw).hexdigest()))
        return self.open(decl, purpose=purpose)

    def produce(self, session, **kw):
        import torch
        control_pt = kw.pop('control_pt', (self.control_raw, self.control_sha))
        args = dict(participant=scoring.HUMAN_CONTROL, control_pt=control_pt, run=self.runs.get(control_pt[1]), pins=self.pins,
                    pins_sha256=self.pins_sha, roster=self.roster, roster_pin=self.roster_pin,
                    sources=lambda o: self.source_docs.get(o),
                    base_checkpoint=self.base_file,
                    extractor=self.extractor, mode='unknown', torch=torch, batch_size=64)
        args.update(kw)
        with mock.patch.object(vc, 'reconstruct', self.fake_reconstruct), \
                mock.patch.object(vc, 'load_base', self.load_base), mock.patch.object(vc, 'load_encoder', self.load_encoder):
            return legacy.produce_control(session, **args)

    def signed(self, **change):
        raw = self.control(dict(self.signature, **change), self.state)
        return raw, hashlib.sha256(raw).hexdigest()

    def test_validation_rows_carry_the_trainers_bench_order(self):
        session = self.session()
        raw = self.produce(session)
        bound = scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(bound.producer, 'matched-control-population')
        header = json.loads(np.load(__import__('io').BytesIO(raw))['header'].tobytes())
        self.assertEqual(header['export']['validation_sha256'], self.signature['validation_sha256'])
        r = session.rows()
        human = np.flatnonzero(r['origin'] == 'human')
        index = {x.tobytes(): j for j, x in enumerate(self.arrays['row_id'])}
        sel = [index[r['row_id'][i].tobytes()] for i in human]
        self.assertTrue((self.arrays['role'][sel] == 1).all())
        inputs = {k: self.arrays[k][sel] for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask')}
        model = forward(self.base_model, self.state, inputs)
        expected = model.copy()
        for row, j in enumerate(sel):
            expected[row, 4 + self.arrays['bench_perm'][j]] = model[row, 4:]
        legal = r['legal_action_mask'][human]                         # scored = track 4's routine's probabilities
        np.testing.assert_allclose(metrics.log_probabilities(bound.logits()[human], legal),
                                   metrics.log_probabilities(expected, legal), rtol=0, atol=1e-5)
        self.assertTrue(header['export']['served_predictions_reproduced_bytes'])   # the stored bytes, reproduced
        tol = header['export']['served_tolerance']
        self.assertTrue(tol['passed'] and tol['scored_forward'])
        self.assertLessEqual(tol['max_legal_log_probability_difference'], 1e-6)
        self.assertEqual((tol['max_legal_probability_difference'], tol['legal_argmax_disagreements'], tol['underflow_rows'],
                          tol['logit_bound']), (0., 0, 0, None))
        self.assertEqual(bound.tolerance, tol)                         # carried through binding
        result = scoring.score(session, {scoring.HUMAN_CONTROL: bound})
        self.assertEqual(result['served_tolerance'][scoring.HUMAN_CONTROL], tol)   # and into the score
        self.assertEqual(header['export']['device'], 'cpu: recompute of the selected model')
        self.assertEqual(bound.device, 'cpu: recompute of the selected model')

    def perturbed(self, change):
        stored = self.stored.copy(); change(stored)
        raw = self.control(self.signature, self.state, predictions=stored)
        return raw, hashlib.sha256(raw).hexdigest()

    def lane(self, smallest):
        p = np.where(self.true_legal, self.stored, np.nan)
        flat = np.nanargmin(p) if smallest else np.nanargmax(p)
        return np.unravel_index(flat, p.shape)

    def assert_served(self, change, *, exceeds):
        raw, sha = self.perturbed(change)
        if exceeds is None:
            out = self.produce(self.session(sha=sha), control_pt=(raw, sha))
            return json.loads(np.load(__import__('io').BytesIO(out))['header'].tobytes())['export']['served_tolerance']
        with self.assertRaises(ValueError) as caught:
            self.produce(self.session(sha=sha), control_pt=(raw, sha))
        self.assertIn('served tolerance', str(caught.exception))
        return json.loads(str(caught.exception).split('tolerance: ', 1)[1])

    def test_served_tolerance_refuses_just_over_the_log_probability_bound(self):
        r, k = self.lane(smallest=True)
        p = float(self.stored[r, k]); self.assertLess(p * (np.exp(2e-4) - 1), 1e-5)
        def change(x): x[r, k] = np.float32(p * np.exp(2e-4))
        got = self.assert_served(change, exceeds='log-probability')
        self.assertGreater(got['max_legal_log_probability_difference'], 1e-4)
        self.assertLessEqual(got['max_legal_probability_difference'], 1e-5)
        self.assertEqual(got['legal_argmax_disagreements'], 0)

    def big_pair(self):
        """A row and two legal lanes both above 0.12: shifting 1.1e-5 of mass between them exceeds the probability
        bound after the scorer's normalisation while every log-probability moves by under 1e-4."""
        for r in range(len(self.stored)):
            lanes = [int(k) for k in np.flatnonzero(self.true_legal[r]) if self.stored[r, k] > .12]
            if len(lanes) >= 2:
                return r, lanes[0], lanes[1]
        self.fail('no row with two legal lanes above 0.12')

    def test_served_tolerance_refuses_just_over_the_probability_bound(self):
        r, a, b = self.big_pair()
        pa, pb = float(self.stored[r, a]), float(self.stored[r, b])
        def change(x): x[r, a] = np.float32(pa + 1.1e-5); x[r, b] = np.float32(pb - 1.1e-5)
        got = self.assert_served(change, exceeds='probability')
        self.assertGreater(got['max_legal_probability_difference'], 1e-5)
        self.assertLessEqual(got['max_legal_log_probability_difference'], 1e-4)

    def test_served_tolerance_refuses_one_legal_argmax_disagreement(self):
        # The smallest flip: the row whose two most likely legal lanes are closest, moved just past their midpoint.
        gaps = []
        for r in np.flatnonzero(self.true_legal.sum(-1) >= 2):
            legal = np.flatnonzero(self.true_legal[r]); top, runner = legal[np.argsort(-self.stored[r, legal])[:2]]
            gaps.append((float(self.stored[r, top] - self.stored[r, runner]), int(r), int(top), int(runner)))
        _, r, top, runner = min(gaps)
        mid = (float(self.stored[r, top]) + float(self.stored[r, runner])) / 2
        def change(x): x[r, top], x[r, runner] = np.float32(mid - 1e-6), np.float32(mid + 1e-6)
        got = self.assert_served(change, exceeds='argmax')
        self.assertEqual(got['legal_argmax_disagreements'], 1)

    def test_served_tolerance_passes_just_under_every_bound(self):
        rs, ks = self.lane(smallest=True); rl, kl = self.lane(smallest=False)
        ps, pl = float(self.stored[rs, ks]), float(self.stored[rl, kl])
        def change(x):
            x[rs, ks] = np.float32(ps * np.exp(5e-5)); x[rl, kl] = np.float32(pl + 5e-6)
        got = self.assert_served(change, exceeds=None)
        self.assertTrue(got['passed'])
        self.assertGreater(got['max_legal_log_probability_difference'], 0.)
        self.assertLessEqual(got['max_legal_log_probability_difference'], 1e-4)
        self.assertGreater(got['max_legal_probability_difference'], 0.)
        self.assertLessEqual(got['max_legal_probability_difference'], 1e-5)

    def test_generation_must_be_the_one_control_pt_names(self):
        shifted = self.stored.copy(); shifted[0, int(np.flatnonzero(self.true_legal[0])[0])] += np.float32(1e-7)
        other = self.control(self.signature, self.state, predictions=shifted)
        with self.assertRaises(ValueError) as caught:   # another run's generation for this control.pt
            self.produce(self.session(), run=self.runs[hashlib.sha256(other).hexdigest()])
        self.assertIn('generation differs', str(caught.exception))
        with self.assertRaises(ValueError):             # no run directory at all
            self.produce(self.session(), run=Path(self.dir.name)/'missing-run')

    @staticmethod
    def tolerance(probs, stored, legal):
        """The bound as the producer measures it: both sides emitted, then the scorer's own normalisation."""
        return legacy.served_tolerance(legacy._emitted_logs(probs, legal), legacy._emitted_logs(stored, legal), legal,
                                       underflow_rows=legacy._underflow_rows(probs, stored, legal),
                                       scored_forward=True, band=0)

    def test_served_tolerance_function(self):
        import warnings
        legal = np.array([[1, 1, 0, 0, 1, 0, 0, 0, 0]], bool)
        a = np.array([[.5, .3, 0, 0, .2, 0, 0, 0, 0]]); b = a.copy(); b[0, 2] = .9     # illegal lanes never count
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertTrue(self.tolerance(a, b, legal)['passed'])
        self.assertEqual([str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)], [])   # legal lanes only
        b = a.copy(); b[0, 0] = .5 + 2e-5; b[0, 1] = .3 - 2e-5
        out = self.tolerance(a, b, legal)
        self.assertFalse(out['passed']); self.assertAlmostEqual(out['max_legal_probability_difference'], 2e-5)
        a = np.array([[.5000004, .4999996, 0, 0, 0, 0, 0, 0, 0]]); b = a[:, [1, 0, 2, 3, 4, 5, 6, 7, 8]]
        legal2 = np.array([[1, 1, 0, 0, 0, 0, 0, 0, 0]], bool)
        out = self.tolerance(a, b, legal2)                        # a near-tie: only the argmax bound is exceeded
        self.assertFalse(out['passed']); self.assertEqual(out['legal_argmax_disagreements'], 1)
        self.assertLess(out['max_legal_probability_difference'], 1e-5)
        self.assertLess(out['max_legal_log_probability_difference'], 1e-4)
        self.assertEqual(out['bounds'], dict(max_legal_log_probability_difference=1e-4,
                                             max_legal_probability_difference=1e-5, legal_argmax_disagreements=0))
        self.assertIsNone(out['logit_bound'])                     # the trainer stores probabilities, not logits
        a = np.array([[.5, .3, 0, 0, .2, 0, 0, 0, 0]]); b = a.copy(); b[0, 4] = 0.; b[0, 0] = .7
        under = self.tolerance(a, b, legal)                       # the stored side underflows on a legal lane
        self.assertFalse(under['passed']); self.assertEqual(under['underflow_rows'], 1)
        tiny = np.array([[1 - 1e-40, 1e-40, 0, 0, 0, 0, 0, 0, 0]])
        out = self.tolerance(tiny, tiny, legal2)                  # both sides underflow on a legal lane
        self.assertFalse(out['passed']); self.assertEqual(out['underflow_rows'], 1)   # never counted equal
        legal3 = np.array([[1, 1, 1, 0, 0, 0, 0, 0, 0]], bool)    # the reviewer's near tie, float32
        p = np.zeros((1, 9), np.float32); p[0, :3] = [0.3333333, 0.33333334, 0.3333333]
        self.assertEqual(int(np.argmax(np.where(legal3, metrics.log_probabilities(legacy._emitted_logs(p, legal3), legal3),
                                                -np.inf))), 1)   # the emitted bytes keep the argmax the scorer sees
        f32 = np.full(p.shape, -1e4, np.float32)                  # a lossy float32 emission would tie at lane 0
        f32[legal3] = np.log(p[legal3]).astype(np.float32)       # (logs of legal lanes only: no log of zero)
        self.assertEqual(int(np.argmax(np.where(legal3, metrics.log_probabilities(f32, legal3), -np.inf))), 0)
        q = p.copy(); q[0, :3] = [0.33333334, 0.3333333, 0.3333333]
        out = self.tolerance(p, q, legal3)                        # the stored argmax differs: refused on what is scored
        self.assertFalse(out['passed']); self.assertEqual(out['legal_argmax_disagreements'], 1)

    def test_near_tie_bound_is_measured_through_the_real_producer_binding_and_score(self):
        """Reviewer's case: probabilities [0.3333333, 0.33333334, 0.3333333] on three legal lanes."""
        val = self.val
        rows = [r for r in range(len(val)) if self.true_legal[r].sum() == 3]
        self.assertTrue(rows)
        r = rows[0]
        lanes = np.flatnonzero(self.true_legal[r])
        tie = self.stored.copy(); tie[r] = 0.
        tie[r, lanes] = np.array([0.3333333, 0.33333334, 0.3333333], np.float32)
        raw = self.control(self.signature, self.state, predictions=tie)
        sha = hashlib.sha256(raw).hexdigest()
        session = self.session(sha=sha)
        with mock.patch.object(vc, 'served_predictions', lambda *a, **k: tie.copy()):
            out = self.produce(session, control_pt=(raw, sha))
        bound = scoring.bind(session, out, expected_sha256=hashlib.sha256(out).hexdigest())
        tol = bound.tolerance
        self.assertTrue(tol['passed'] and tol['scored_forward']); self.assertEqual(tol['legal_argmax_disagreements'], 0)
        rr = session.rows()
        i = next(k for k in range(len(rr['row_id'])) if rr['row_id'][k].tobytes() == self.arrays['row_id'][val[r]].tobytes())
        perm = self.arrays['bench_perm'][val[r]]
        top = int(lanes[1])
        top = top if top < 4 else 4 + int(perm[top - 4])                # the stored argmax in the session's lane order
        scored = metrics.log_probabilities(bound.logits()[i:i + 1], rr['legal_action_mask'][i:i + 1])
        self.assertEqual(int(np.argmax(np.where(rr['legal_action_mask'][i], scored[0], -np.inf))), top)
        result = scoring.score(session, {scoring.HUMAN_CONTROL: bound})
        self.assertEqual(result['served_tolerance'][scoring.HUMAN_CONTROL], tol)
        flipped = tie.copy(); flipped[r, lanes] = np.array([0.33333334, 0.3333333, 0.3333333], np.float32)
        raw2 = self.control(self.signature, self.state, predictions=flipped)
        sha2 = hashlib.sha256(raw2).hexdigest()
        with mock.patch.object(vc, 'served_predictions', lambda *a, **k: tie.copy()):
            with self.assertRaises(ValueError) as caught:               # the stored near tie points elsewhere
                self.produce(self.session(sha=sha2), control_pt=(raw2, sha2))
        self.assertEqual(json.loads(str(caught.exception).split('tolerance: ', 1)[1])['legal_argmax_disagreements'], 1)
        copy_ = bound.tolerance; copy_['bounds']['max_legal_probability_difference'] = 1.   # reads are deep copies
        self.assertEqual(bound.tolerance['bounds']['max_legal_probability_difference'], 1e-5)

    def test_wrong_validation_digest_is_refused(self):
        raw, sha = self.signed(validation_sha256='0' * 64)
        with self.assertRaises(ValueError) as caught:
            self.produce(self.session(sha=sha), control_pt=(raw, sha))
        self.assertIn('validation_sha256', str(caught.exception))
        raw, sha = self.signed(rows_sha256='0' * 64)
        with self.assertRaises(ValueError):          # another block order
            self.produce(self.session(sha=sha), control_pt=(raw, sha))

    def test_wrong_pins_digest_is_refused(self):
        other, other_sha = self.write_pins(Path(self.dir.name)/'other-pins.json', self.env,
                                           self.signature['fitting_receipt'], json.loads(self.roster.read_bytes()),
                                           source_archive_sha256='6' * 64)
        with self.assertRaises(ValueError) as caught:   # the supplied record is not the one the control was fitted under
            self.produce(self.session(), pins=other, pins_sha256=other_sha)
        self.assertIn('another pinned record', str(caught.exception))
        with self.assertRaises(ValueError):             # the record's bytes differ from the supplied digest
            self.produce(self.session(), pins=other, pins_sha256=self.pins_sha)

    def test_control_of_another_build_head_is_refused(self):
        raw, sha = self.signed(build=dict(self.signature['build'], build_pin_sha256='0' * 64))
        with self.assertRaises(ValueError) as caught:
            self.produce(self.session(sha=sha), control_pt=(raw, sha))
        self.assertIn('BUILD head', str(caught.exception))
        raw, sha = self.signed(build=dict(self.signature['build'], purpose='diagnostic'))
        with self.assertRaises(ValueError):
            self.produce(self.session(sha=sha), control_pt=(raw, sha))

    def test_control_from_another_fit_source_archive_is_refused(self):
        other, other_sha = self.write_pins(Path(self.dir.name)/'fit-pins.json', self.env, self.signature['fitting_receipt'],
                                           json.loads(self.roster.read_bytes()), source_archive_sha256='6' * 64)
        raw, sha = self.signed(pins_sha256=other_sha)
        with self.assertRaises(ValueError) as caught:
            self.produce(self.session(sha=sha), control_pt=(raw, sha), pins=other, pins_sha256=other_sha)
        self.assertIn('FIT source archive', str(caught.exception))

    def test_a_registered_session_needs_the_bound_on_the_scored_predictions(self):
        raw = self.produce(self.session(mode='1500_plus', purpose='synthetic'), mode='1500_plus')
        tol = json.loads(np.load(__import__('io').BytesIO(raw))['header'].tobytes())['export']['served_tolerance']
        self.assertFalse(tol['scored_forward']); self.assertTrue(tol['passed'])  # bounded on the band-0 forward only
        session = self.session(mode='1500_plus')
        raw = self.produce(session, mode='1500_plus')
        with self.assertRaises(ValueError) as caught:
            scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertIn('scored predictions', str(caught.exception))

    def test_sixteen_byte_row_ids_are_refused(self):
        with self.assertRaises(ValueError):
            legacy.check_row_ids(np.zeros((3, 16), np.uint8))
        with self.assertRaises(ValueError):
            legacy.check_row_ids(np.zeros((3, 32), np.int8))
        legacy.check_row_ids(np.zeros((3, 32), np.uint8))
        census = dict(rows_sha256=self.signature['rows_sha256'], population_sha256=self.signature['population_sha256'],
                      validation_sha256=self.signature['validation_sha256'])
        truncated = dict(self.arrays, row_id=np.ascontiguousarray(self.arrays['row_id'][:, :16]))
        with mock.patch.object(vc, 'materialize', lambda *a, **k: (truncated, census)):
            with self.assertRaises(ValueError) as caught:
                self.produce(self.session())
        self.assertIn('32 bytes', str(caught.exception))

    def test_foreign_control_checkpoint_is_refused(self):
        with self.assertRaises(ValueError):             # another checkpoint than the declared participant
            self.produce(self.session(sha=hashlib.sha256(b'another control').hexdigest()))
        raw = self.control(self.signature, self.state, schema='pokezero.reply.matched-control.v3')
        sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):             # not the v4 contract (no band-0 served predictions)
            self.produce(self.session(sha=sha), control_pt=(raw, sha))
        raw, sha = self.signed(fitting_receipt=dict(self.signature['fitting_receipt'], dataset_sha256='0' * 64))
        with self.assertRaises(ValueError):             # fitted on another store
            self.produce(self.session(sha=sha), control_pt=(raw, sha))
        raw = self.control(dict(self.signature, mode='diagnostic', registered=False), self.state, registered=False)
        sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(ValueError):             # a diagnostic control is not scored as registered
            self.produce(self.session(sha=sha), control_pt=(raw, sha))

    def test_wrong_served_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.produce(self.session(), mode='unrated')
        with self.assertRaises(ValueError):
            self.produce(self.session(mode='foulplay'), mode='foulplay')

    def test_wrong_source_bytes_are_refused(self):
        docs = dict(self.source_docs)
        first = sorted(o for o in docs if self.dataset.read()['games'][o]['role'] == 'validation')[0]
        docs[first] = docs[first] + b' '
        with self.assertRaises(ValueError):
            self.produce(self.session(), sources=lambda o: docs.get(o))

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
        with self.assertRaises(ValueError):
            self.produce(session, participant=scoring.HUMAN_CONTROL, order='fresh')
        r = session.rows()
        human = np.flatnonzero(r['origin'] == 'human')
        index = {x.tobytes(): j for j, x in enumerate(self.arrays['row_id'])}
        ids = sorted(r['row_id'][i].tobytes() for i in human)
        sel = [index[k] for k in ids]
        restored = {}
        for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
            x = self.arrays[k][sel].copy()
            inv = np.argsort(self.arrays['bench_perm'][sel], 1); rows = np.arange(len(sel))[:, None]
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
        np.testing.assert_allclose(bounds[legacy.CONTROL_FRESH_ORDER].logits()[[at[k] for k in ids]], expected,
                                   rtol=0, atol=1e-5)
        line = legacy.bench_order_sensitivity(session, bounds, replicates=50)
        self.assertTrue(line['descriptive'] and line['selects_nothing'])
        self.assertIn('mean', line['primary'])


if __name__ == '__main__':
    unittest.main()
