"""Registered scoring session: authored stores, synthetic predictions and the reviewer's triggers as mutations."""
import hashlib
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from gpu_engine import v5_reply_contract as c, v5_reply_metrics as metrics
from gpu_engine import v5_reply_scoring as scoring, v5_reply_struggle as struggle

CHECKPOINT = 'f' * 64
STRUGGLE_DECISION = 2      # the authored locked row of every game: established Struggle-only
RATINGS = [1600.] * 30 + [1300.] * 15 + [900.] * 15 + [0.] * 20
GAMES = ((('human', 'train', 12, 1300.), ('fp', 'train', 9, 0.))
         + tuple(('human', 'validation', 12, r) for r in RATINGS) + (('fp', 'validation', 12, 0.),))
MIXED = GAMES + (('human', 'holdout', 12, 1600.),)
# A second, disjoint test population: the same validation design at later ordinals (other game identities).
GAMES_B = tuple(('human', 'train', 2, 1300.) for _ in range(len(GAMES))) + GAMES


def fixtures():
    try:
        import v5_reply_c_fixtures as fx
    except ImportError:
        from tests import v5_reply_c_fixtures as fx
    return fx


class FakeTables:
    """Authored reconstruction resources; their identity is what the declaration binds."""
    def __init__(self, pp=15):
        self.source = types.SimpleNamespace(metadata=types.SimpleNamespace(source_hash='0123456789abcdef'),
                                            move_metadata={'surf': {'pp': pp}}, species_metadata={'abra': {'t': 1}})
        self.dex = {'surf': {'pp': pp}}
        self.gen = {'gen': 3}; self.gender = {'abra': 'N'}; self.universes = {}


RESOURCES = None


def resources():
    global RESOURCES
    if RESOURCES is None:
        RESOURCES = struggle.table_identity(FakeTables())
    return RESOURCES


def human_source(i, rating):
    """An authored human source document whose digests a declaration can bind (no real replay)."""
    log = '\n'.join(['|player|p1|a|', '|player|p2|b|', '|turn|1', f'|authored|{i}'])
    return dict(id=f'game-{i}', index=100 + i, vintage='strict', rating=rating, log=log)


def default_fp_codes(ordinal, values):
    """The shared fixture's request annotation: ordinary availability, the label's own kind."""
    return ['ow00000' if label >= 4 else 'om00000' for label in values['label']]


REFUSED_CAUSE = 'archive_simulator_rejected_recorded_choice'


def build(tmp, games=GAMES, mutate=None, fp_codes=default_fp_codes, refused=()):
    """A fit-capable calculator-off store from the shared fixture primitives, with track 3's additions kept in
    this module (the shared fixture is not changed): the reconstruction-resource identities of
    :class:`FakeTables`, every human game bound to :func:`human_source`, and an optional ``mutate(ordinal,
    values)`` of the authored rows before sealing (a second store generation with the same row identities).
    Foul Play records of the replay-bound declaration carry the request annotation ``fp_codes(ordinal, values)``,
    sealed as the shared fixture does (a test-only stand-in for the entrance's verified child result). Ordinals in
    ``refused`` (games declared with no rows) are committed as verified whole-game refusals with a counted cause."""
    from pathlib import Path as _Path
    from gpu_engine import v5_reply_data as data, v5_reply_prepare as prep, v5_reply_store as store
    fx = fixtures()
    tmp = _Path(tmp)
    view = fx.binding(CHECKPOINT)
    view = dict(view, resources=dict(view['resources'], **resources()))
    doc = fx.declaration(view, games).read()
    for entry in doc['games']:
        if entry['origin'] == 'human':
            source = human_source(entry['ordinal'], games[entry['ordinal']][3])
            entry.update(source_sha256=hashlib.sha256(source['log'].encode()).hexdigest(),
                         canonical_sha256=c.human_content(source['log']),
                         input_sha256=hashlib.sha256(c.canonical(source)).hexdigest())
    raw = c.canonical(doc)
    dataset = data.Dataset(raw, hashlib.sha256(raw).hexdigest(), view)
    build_dir = tmp/'build'
    for ordinal, (_, role, n, rating) in enumerate(games):
        values = fx.rows(dataset, ordinal, n, rating, seed=ordinal)
        if mutate is not None:
            mutate(ordinal, values)
        execution = dict(schema='pokezero.reply.prepared-source.v1', source_archive_sha256=view['source_archive_sha256'],
                         resources_sha256=c.sha(view['resources']), target=None,
                         inputs_sha256=data.array_digest(values), outputs_sha256=data.array_digest(values))
        token = None
        game = dataset._declared['games'][ordinal]
        if data.fp_annotated(dataset._declared, game):
            columns = prep.annotation_columns(fp_codes(ordinal, values))
            execution['annotations'] = prep._annotation(columns, values)
            token = object()
            prep._VERIFIED_RESULTS[token] = {ordinal: prep.result_digest(ordinal, game['game_id'], values, columns)}
        census, status = fx.census(values), 'excluded' if role in fx.NON_FIT_EXCLUDED else 'accepted'
        if ordinal in refused:
            assert n == 0
            census, status = dict(census, attempted=3, discarded=3, causes={REFUSED_CAUSE: 3}), 'refused'
        try:
            prepared = prep._seal(values, dataset=dataset, ordinal=ordinal, census=census, status=status,
                                  execution=execution, verified=token)
        finally:
            prep._VERIFIED_RESULTS.pop(token, None)
        data.save_prepared(build_dir, prepared, dataset=dataset)
    manifest_sha256 = data.publish_manifest(build_dir, dataset=dataset)
    store_sha256 = store.materialize(build_dir/'manifest.json', tmp/'store', dataset=dataset,
                                     manifest_sha256=manifest_sha256)
    return dict(store=tmp/'store', store_sha256=store_sha256, dataset_sha256=dataset.sha256,
                manifest_sha256=manifest_sha256, expected_binding=view, dataset=dataset)


def authored_route(fx, dataset, ordinal, games=GAMES):
    """Frozen-route stand-in for one authored game: decisions and raw points matching its stored rows."""
    doc = dataset.read(); game = doc['games'][ordinal]
    n, rating = games[ordinal][2], games[ordinal][3]
    values = fx.rows(dataset, ordinal, n, rating, seed=ordinal)
    decisions, points = [], []
    for i in range(n):
        seat = 'p%d' % (i % 2 + 1)
        forced = bool(values['kind'][i] == 1)
        if values['censor'][i] != 0:
            raw, censor = 'move surf', 'cant'
        elif values['label'][i] >= 4:
            raw, censor = 'switch abra', 'none'
        else:
            raw, censor = ('move struggle' if i == STRUGGLE_DECISION else 'move surf'), 'none'
        if forced:
            request = {'forceSwitch': [True]}
        elif i == STRUGGLE_DECISION:
            request = {'active': [{'moves': [dict(id='struggle', pp=1, disabled=False)]}]}
        else:
            request = {'active': [{'moves': [dict(id='surf', pp=5, disabled=False)]}]}
        decisions.append(dict(request=request, causes=(), end=0, seat=seat, kind='switch' if forced else 'move',
                              label=raw if censor == 'none' else None, censor=censor, turn=int(values['turn'][i]),
                              decision=i, imputation=0))
        points.append((0, seat, 'switch' if forced else 'move', raw, False, censor, int(values['turn'][i])))
    for j, (raw, causes) in enumerate((('move struggle', ('pressure_lane_ambiguous',)), ('move surf', ('choice_lock_uncertain',)))):
        decisions.append(dict(request=None, causes=causes, end=0, seat='p1', kind='move', label=raw, censor='none',
                              turn=99, decision=n + j, imputation=0))
        points.append((0, 'p1', 'move', raw, False, 'none', 99))
    return decisions, points, game


def prepared(fx, dataset, ordinal, tables=None, during=None, rating=None, games=GAMES):
    decisions, points, game = authored_route(fx, dataset, ordinal, games)

    class Seq(list):
        pass
    seq = Seq(decisions); seq.lines = ['|authored']

    def fake_decisions(tables_, source, imputations):
        if during is not None:
            during(tables_)
        return seq
    source_raw = c.canonical(human_source(ordinal, games[ordinal][3] if rating is None else rating))
    with mock.patch('gpu_engine.v5_reply_views.human_decisions', fake_decisions), \
            mock.patch('gpu_engine.g3rb_views.decisions', lambda lines: points):
        return struggle.annotate_source(tables or FakeTables(), dataset, ordinal, source_raw)


def validation_ordinals(dataset, origin='human'):
    return [g['ordinal'] for g in dataset.read()['games'] if g['role'] == 'validation' and g['origin'] == origin]


def registered_annotation(fx, dataset, games=GAMES):
    raw = struggle.publish(dataset, [prepared(fx, dataset, o, games=games) for o in validation_ordinals(dataset)],
                           origin='human')
    return raw, hashlib.sha256(raw).hexdigest()


def fp_annotation(dataset):
    fx = fixtures(); entries = {}
    for o in validation_ordinals(dataset, 'fp'):
        game = dataset.read()['games'][o]; n = GAMES[o][2]
        label = fx.rows(dataset, o, n, GAMES[o][3], seed=o)['label']
        entries[o] = [(c.row_id(game['game_id'], i % 2, i, 0), 'struggle_only' if i == STRUGGLE_DECISION else 'ordinary',
                       'switch' if label[i] >= 4 else ('struggle' if i == STRUGGLE_DECISION else 'move'), i % 2, 1 + 3 * i,
                       'switch' if i % 6 == 1 else 'move', i) for i in range(n)]
    raw = struggle.diagnostic_build(dataset, entries, origin='fp')
    return raw, hashlib.sha256(raw).hexdigest()


def coverage(name, *, mode='unknown', kind='synthetic', skips=(), model_sha256=None):
    raw = scoring.coverage_declaration(name=name, model_sha256=model_sha256 or hashlib.sha256(name.encode()).hexdigest(),
                                       mode=mode, kind=kind, skips=list(skips))
    return raw, hashlib.sha256(raw).hexdigest()


def forward(batch):
    """A row-wise synthetic predictor: the output depends only on the row's identity."""
    return (np.asarray(batch['row_id'][:, :9], np.float32) / 64.) - 2.


def oracle(batch):
    legal = np.asarray(batch['legal_action_mask']); label = np.asarray(batch['label'])
    out = np.where(legal, 0., -30.).astype(np.float32)
    full = label >= 0
    out[np.flatnonzero(full), label[full]] = 30.
    return out


FIT_RUNS = {}


FIT_IDENTITY = {}
FIT_ARCHIVES = {}


def fit_archive(commit):
    """(path, sha256) of a gzipped tar of this tree's Python sources that records ``commit`` in its pax global
    header, as ``git archive`` of a commit does. ``commit=None`` records none."""
    if commit not in FIT_ARCHIVES:
        import tarfile
        from gpu_engine.v5_reply_worker import tree_root
        root = tree_root()
        path = Path(tempfile.mkdtemp(prefix='fit-source-'))/'source.tgz'
        headers = {} if commit is None else {'comment': commit}
        with tarfile.open(path, 'w:gz', format=tarfile.PAX_FORMAT, pax_headers=headers) as archive:
            for top in ('gpu_engine', 'src', 'tests'):
                for file in sorted((root/top).rglob('*.py')):
                    if '__pycache__' not in file.parts:
                        archive.add(file, arcname=file.relative_to(root).as_posix(), recursive=False)
        FIT_ARCHIVES[commit] = (path, hashlib.sha256(path.read_bytes()).hexdigest())
    return FIT_ARCHIVES[commit]      # the session heads a genuine fit carries: its BUILD record and FIT source archive digest


def fit_run(mode='registered', arm='H-v5', build=None, archive=None):
    """A completed fit run directory (trainer's own generation publisher) whose signature has ``mode``, ``arm``,
    its BUILD record and its worker's FIT source archive: what the producer verifies. Returns (directory, digest)."""
    build = FIT_IDENTITY.get('build') if build is None else build
    archive = FIT_IDENTITY.get('archive') if archive is None else archive
    key = (mode, arm, c.sha(build), archive)
    if key not in FIT_RUNS:
        import io as _io
        from gpu_engine import v5_reply_train as fit
        directory = tempfile.mkdtemp(prefix='fit-run-')
        buffer = _io.BytesIO(); np.save(buffer, np.zeros((2, 9), np.float32), allow_pickle=False)
        document = dict(schema=fit.GENERATION_SCHEMA, signature=dict(mode=mode, arm=dict(name=arm), build=build,
                                                                     worker=dict(source_archive_sha256=archive)),
                        step=4, complete=True, best=dict(step=2, score=1.5))
        digest = fit.publish_generation(directory, document, {
            'state.pt': fit._torch_bytes(dict()), 'selected.pt': fit._torch_bytes(dict(model={}, step=2, score=1.5)),
            'predictions.npy': buffer.getvalue()})
        FIT_RUNS[key] = (directory, digest)
    return FIT_RUNS[key]


class FakeServed:
    """A loaded served export's interface: its receipt (whose canonical digest is the export digest) and forward."""
    kind = 'v5-reply'

    def __init__(self, mode, fn=forward, arm='H-v5', archive='9', purpose='registered', fit_mode='registered',
                 generation=None):
        self.receipt = dict(opponent_type=mode, archive_sha256=archive * 64, arm=arm, purpose=purpose, mode=fit_mode,
                            generation_sha256=generation or fit_run('registered', 'H-v5')[1])
        self._fn = fn

    @property
    def sha256(self):
        return c.sha(self.receipt)

    def policy_logits(self, rows):
        return self._fn(rows)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = fixtures()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = build(cls.tmp.name)
        cls.dataset = cls.env['dataset']
        cls.annotation = registered_annotation(cls.fx, cls.dataset)
        raw = struggle.diagnostic_build(cls.dataset, {o: [e + () for e in prepared(cls.fx, cls.dataset, o).entries]
                                                      for o in validation_ordinals(cls.dataset)}, origin='human')
        cls.diagnostic_annotation = (raw, hashlib.sha256(raw).hexdigest())
        from gpu_engine import v5_reply_train as fit
        cls.FIT_ARCHIVE = fit_archive('b' * 40)
        cls.FIT_HEAD = dict(commit='b' * 40, source_archive_sha256=cls.FIT_ARCHIVE[1])
        pin = cls.build_pin(cls.env)
        FIT_IDENTITY.update(build=fit.require_build_head(cls.env['expected_binding'], build_pin=pin[0], build_pin_sha256=pin[1]),
                            archive=cls.FIT_ARCHIVE[1])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def build_pin(env, archive=None, purpose='registered', commit='a' * 40):
        """An authored BUILD-head pin record for ``env``'s store (the Captain fixes the real one)."""
        raw = c.canonical(dict(schema='pokezero.reply.build-pin.v2', purpose=purpose, build_commit=commit,
                               build_source_archive_sha256=archive or env['expected_binding']['source_archive_sha256'],
                               closure_table_sha256='e' * 64))
        return raw, hashlib.sha256(raw).hexdigest()


    @classmethod
    def pins_file(cls, pin_sha256):
        """The Captain's registered pins file naming ``pin_sha256`` (authored here)."""
        path = Path(tempfile.mkdtemp(prefix='pins-'))/'registered-pins.json'
        path.write_bytes(c.canonical(dict(schema='pokezero.reply.registered-pins.v1', registered_build_pin_sha256=pin_sha256)))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def open(self, participants, *, env=None, purpose='synthetic', annotation=None, origin='human', legacy=None, heads=None,
             incumbent_keymap=None):
        env = env or self.env
        if heads is None:
            heads = purpose == 'registered'
        pin = self.build_pin(env) if heads else (None, None)
        kw = dict(build_pin=pin[0], build_pin_sha256=pin[1])
        if heads and purpose == 'registered':
            pins = self.pins_file(pin[1])
            kw = dict(build_pin=pin[0], registered_pins=pins[0], registered_pins_sha256=pins[1],
                      fit_source_archive=self.FIT_ARCHIVE)
        return scoring.open_session(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                    expected_binding=env['expected_binding'], annotation=annotation or self.annotation,
                                    participants=participants, purpose=purpose, origin=origin, legacy=legacy,
                                    fit_head=self.FIT_HEAD if heads else None, incumbent_keymap=incumbent_keymap, **kw)

    def produce(self, session, name, fn=forward, served=None):
        run = fit_run()[0] if served is not None and session.purpose == 'registered' else None
        raw = scoring.produce_predictions(session, participant=name, forward=None if served else fn, served=served,
                                          batch_size=64, fit_run=run)
        return scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def rows(self, session, **select):
        r = session.rows()
        mask = r['origin'] == 'human'
        for k, v in select.items():
            mask &= r[k] == v
        return r, np.flatnonzero(mask)


class BoundaryTests(Base):
    def test_holdout_membership_refused_before_the_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            mixed = build(tmp, MIXED)
            ds = mixed['dataset']
            with mock.patch('gpu_engine.v5_reply_store.snapshot', side_effect=AssertionError('snapshot acquired')):
                with self.assertRaises(ValueError) as caught:
                    self.open([coverage('a')], env=mixed)
            self.assertIn('hold-out', str(caught.exception))
            with self.assertRaises(ValueError):      # the annotation entrances refuse it too
                prepared(self.fx, ds, validation_ordinals(ds)[0])
            with self.assertRaises(ValueError):
                struggle.diagnostic_build(ds, {}, origin='human')
            with mock.patch('gpu_engine.v5_reply_store.load_store', side_effect=ValueError('snapshot acquired')):
                with self.assertRaises(ValueError) as caught:  # the sealed-annotation reader refuses it before the snapshot
                    struggle.read_sealed_fp(mixed['store'], store_sha256=mixed['store_sha256'],
                                            dataset_sha256=mixed['dataset_sha256'], expected_binding=mixed['expected_binding'])
            self.assertIn('hold-out', str(caught.exception))

    def test_session_is_immutable_and_exposes_copies(self):
        session = self.open([coverage('a')])
        with self.assertRaises(AttributeError):
            session.purpose = 'registered'
        with self.assertRaises(AttributeError):
            session._state = {}
        identity = session.identity
        rows = session.rows()
        rows['unit'][:] = 'replay:other'; rows['label'][:] = 0           # reporting misuse of the copies
        plan = session.plan(); plan[0]['index'][:] = 0; plan[0]['sufficient'] = True
        bound = self.produce(session, 'a')
        logits = bound.logits(); logits[:] = 0
        result = scoring.score(session, dict(a=bound))
        self.assertEqual(session.identity, identity)
        self.assertEqual(result['session'], identity)
        fresh = scoring.score(session, dict(a=self.produce(session, 'a')))
        self.assertEqual(result['models'], fresh['models'])

    def test_results_are_detached_and_derived_masks_are_in_the_identity(self):
        """Reviewer trigger (finding 4): returned label lists and the derived scope/full masks."""
        session = self.open([coverage('a'), coverage('b')])
        bounds = dict(a=self.produce(session, 'a'), b=self.produce(session, 'b'))
        identity = session.identity
        result = scoring.score(session, bounds)
        result['models']['a']['cells'][0]['labels'].append('edited')
        paired = scoring.paired_diagnostic(session, bounds, 'a', 'b', replicates=20)
        for band in paired['sufficient_rating_cells']:
            band['labels'].append('edited')
        self.assertTrue(paired['sufficient_rating_cells'])
        self.assertEqual(session.identity, identity)
        again = scoring.score(session, bounds)
        self.assertEqual(again['models']['a']['cells'][0]['labels'], session.plan()[0]['labels'])
        self.assertNotIn('edited', again['models']['b']['cells'][0]['labels'])
        for name in ('scope', 'full'):
            with self.subTest(mask=name):
                fresh = self.open([coverage('a'), coverage('b')])
                b2 = dict(a=self.produce(fresh, 'a'), b=self.produce(fresh, 'b'))
                mask = fresh._state[name]; mask.setflags(write=True)
                mask[np.flatnonzero(mask)[0]] = False                   # in-process edit of a derived mask
                with self.assertRaises(ValueError) as caught:
                    scoring.score(fresh, b2)
                self.assertIn('differs from its identity', str(caught.exception))

    def test_registered_sessions_need_the_build_head_and_record_both_heads(self):
        part = [coverage('H-v5', kind='v5-export', model_sha256=FakeServed('unknown').sha256)]
        env = self.env

        def registered(pin, pins=None, **kw):
            pins = pins or self.pins_file(pin[1])
            args = dict(build_pin=pin[0], registered_pins=pins[0], registered_pins_sha256=pins[1],
                        fit_source_archive=self.FIT_ARCHIVE, fit_head=self.FIT_HEAD)
            args.update(kw)
            return scoring.open_session(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                        expected_binding=env['expected_binding'], annotation=self.annotation, participants=part,
                                        purpose='registered', **args)
        import os
        before = sorted(os.walk(env['store']))
        with mock.patch('gpu_engine.v5_reply_store.snapshot', side_effect=AssertionError('snapshot acquired')):
            with self.assertRaises(ValueError) as caught:      # registered without a pin
                self.open(part, purpose='registered', heads=False)
            self.assertIn('pins file', str(caught.exception))
            with self.assertRaises(ValueError) as caught:      # an authority but no pin bytes
                registered((None, None), pins=self.pins_file(self.build_pin(env)[1]))
            self.assertIn('BUILD-head pin', str(caught.exception))
            with self.assertRaises(ValueError) as caught:      # a store built by another head
                registered(self.build_pin(env, archive='0' * 64))
            self.assertIn('different build source archive', str(caught.exception))
            pin = self.build_pin(env)
            with self.assertRaises(ValueError) as caught:      # missing authority: no pins file
                registered(pin, registered_pins=None, registered_pins_sha256=None, build_pin_sha256=pin[1])
            self.assertIn('pins file', str(caught.exception))
            other = self.build_pin(env, commit='c' * 40)        # another valid registered pin (another build commit)
            with self.assertRaises(ValueError) as caught:      # the pins file authorizes another registered pin
                registered(pin, pins=self.pins_file(other[1]))
            self.assertIn('digest', str(caught.exception))
            with self.assertRaises(ValueError) as caught:      # a caller digest may only repeat the authority
                registered(pin, build_pin_sha256=other[1])
            self.assertIn("Captain's registered build pin", str(caught.exception))
            path, sha = self.pins_file(pin[1])
            path.write_bytes(c.canonical(dict(schema='pokezero.reply.registered-pins.v1', registered_build_pin_sha256=pin[1],
                                              extra=1)))
            with self.assertRaises(ValueError):                 # the pins file must be exactly the two fields
                registered(pin, pins=(path, hashlib.sha256(path.read_bytes()).hexdigest()))
            with self.assertRaises(ValueError) as caught:      # a diagnostic-purpose pin in a registered session
                registered(self.build_pin(env, purpose='diagnostic'))
            self.assertIn('diagnostic', str(caught.exception))
            with self.assertRaises(ValueError):                 # a pins file in a synthetic session
                pins = self.pins_file(pin[1])
                scoring.open_session(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                     expected_binding=env['expected_binding'], annotation=self.annotation,
                                     participants=[coverage('a')], purpose='synthetic', build_pin=pin[0],
                                     build_pin_sha256=pin[1], registered_pins=pins[0], registered_pins_sha256=pins[1])
        self.assertEqual(sorted(os.walk(env['store'])), before)   # nothing written in any refused case
        repeated = registered(pin, build_pin_sha256=pin[1])      # a caller digest may repeat the authority
        self.assertEqual(repeated.heads['build']['build_pin_sha256'], pin[1])
        session = self.open(part, purpose='registered')
        heads = session.heads
        self.assertEqual(heads['build']['purpose'], 'registered')
        self.assertEqual(heads['build']['build_commit'], 'a' * 40)
        self.assertEqual(heads['build']['closure_table_sha256'], 'e' * 64)
        self.assertEqual(heads['fit'], dict(self.FIT_HEAD, verified=True))
        with self.assertRaises(ValueError) as caught:          # FIT is a checked value: no verified archive
            registered(pin, fit_source_archive=None)
        self.assertIn('verifies its FIT source archive', str(caught.exception))
        with self.assertRaises(ValueError) as caught:          # the FIT head names another archive than the verified one
            registered(pin, fit_head=dict(self.FIT_HEAD, source_archive_sha256='f' * 64))
        self.assertIn('another source archive', str(caught.exception))
        with self.assertRaises(ValueError) as caught:          # an all-zero commit with a genuine archive
            registered(pin, fit_head=dict(self.FIT_HEAD, commit='0' * 40))
        self.assertIn('claims another commit', str(caught.exception))
        silent = fit_archive(None)                             # an archive that records no commit binds none
        with self.assertRaises(ValueError) as caught:
            registered(pin, fit_source_archive=silent, fit_head=dict(self.FIT_HEAD, source_archive_sha256=silent[1]))
        self.assertIn('claims another commit', str(caught.exception))
        from gpu_engine import v5_reply_train as fit             # the record is track 1's require_build_head's own
        raw, sha = self.build_pin(env)
        self.assertEqual(heads['build'], fit.require_build_head(env['expected_binding'], build_pin=raw, build_pin_sha256=sha))
        self.assertFalse(any(hasattr(scoring, n) for n in ('_require_build_head_stub', '_registered_build_pin_sha256_stub')))
        synthetic = self.open([coverage('a')])
        self.assertEqual(synthetic.heads, dict(build=None, fit=None))
        recorded = self.open([coverage('a')], heads=True)       # recorded when present for synthetic sessions
        diag = self.build_pin(env, purpose='diagnostic')
        allowed = scoring.open_session(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                       expected_binding=env['expected_binding'], annotation=self.annotation,
                                       participants=[coverage('a')], purpose='synthetic', build_pin=diag[0],
                                       build_pin_sha256=diag[1])
        self.assertEqual(allowed.heads['build']['purpose'], 'diagnostic')   # a diagnostic pin is fine when synthetic
        self.assertNotEqual(recorded.identity, synthetic.identity)
        result = scoring.score(recorded, dict(a=self.produce(recorded, 'a')))
        self.assertEqual(result['heads'], recorded.heads)

    def test_deal_unit_and_tested_cluster_fallback(self):
        declared = self.dataset.read()
        bad = dict(declared, clusters=[dict(declared['clusters'][0], seeds=[[1, 2], [3, 4]])] + declared['clusters'][1:])
        with self.assertRaises(ValueError):
            scoring._deal_keys(bad)                  # the active guard
        keys = scoring._deal_keys(bad, cluster_fallback=True)
        member = next(g for g in declared['games'] if g['split_group'] == declared['clusters'][0]['id'])
        self.assertEqual(keys[member['ordinal']], 'cluster:' + declared['clusters'][0]['id'])
        good = scoring._deal_keys(declared)
        fp = next(g for g in declared['games'] if g['origin'] == 'fp')
        self.assertEqual(good[fp['ordinal']], 'deal:%d' % fp['seed'][0])


class PredictionTests(Base):
    def test_registered_predictions_come_only_from_the_checked_producer(self):
        session = self.open([coverage('H-v5', kind='v5-export', model_sha256=FakeServed('unknown').sha256)],
                            purpose='registered')
        r = session.rows(); covered = np.flatnonzero(r['origin'] == 'human')
        ids = r['row_id'][covered]
        outputs = forward(dict(row_id=ids))
        permuted = outputs[np.random.default_rng(0).permutation(len(outputs))]   # independently permuted outputs
        raw = scoring.serialize_arrays(session, participant='H-v5', row_id=ids, logits=permuted)
        with self.assertRaises(ValueError):
            scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        raw = scoring.produce_predictions(session, participant='H-v5', served=FakeServed('unknown'), batch_size=50, fit_run=fit_run()[0])
        ok = scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(ok.producer, 'served-export')
        np.testing.assert_array_equal(ok.logits()[covered], outputs)
        from gpu_engine.v5_reply_data import read_arrays
        import io
        arrays = read_arrays(raw); arrays['logits'] = arrays['logits'][::-1].copy()     # permuted after production
        buffer = io.BytesIO(); np.savez(buffer, **arrays); tampered = buffer.getvalue()
        with self.assertRaises(ValueError):
            scoring.bind(session, tampered, expected_sha256=hashlib.sha256(tampered).hexdigest())
        with self.assertRaises(ValueError):          # served mode differs from the manifest
            scoring.produce_predictions(session, participant='H-v5', served=FakeServed('foulplay'), fit_run=fit_run()[0])
        with self.assertRaises(ValueError):          # a synthetic callable cannot produce a registered artifact
            scoring.produce_predictions(session, participant='H-v5', forward=forward)

    def test_the_served_export_is_the_declared_model(self):
        """Reviewer trigger (finding 1): two genuine same-mode exports must not stand in for each other."""
        declared = FakeServed('unknown')
        session = self.open([coverage('H-v5', kind='v5-export', model_sha256=declared.sha256)], purpose='registered')
        for other in (FakeServed('unknown', archive='8'),               # another export of the same arm and mode
                      FakeServed('unknown', arm='U-v5'),                # another arm
                      FakeServed('unknown', purpose='diagnostic'),      # a diagnostic export
                      FakeServed('unknown', fit_mode='diagnostic')):    # an export of a diagnostic fit
            with self.subTest(receipt=other.receipt), self.assertRaises(ValueError):
                scoring.produce_predictions(session, participant='H-v5', served=other, batch_size=50, fit_run=fit_run()[0])
        unrelated = self.open([coverage('H-v5', kind='v5-export', model_sha256='0' * 64)], purpose='registered')
        with self.assertRaises(ValueError):          # an unrelated declared digest refuses
            scoring.produce_predictions(unrelated, participant='H-v5', served=declared, batch_size=50, fit_run=fit_run()[0])
        # binding rechecks the export record: an artifact whose export names another export is refused
        from gpu_engine.v5_reply_data import read_arrays
        import io
        raw = scoring.produce_predictions(session, participant='H-v5', served=declared, batch_size=50, fit_run=fit_run()[0])
        arrays = read_arrays(raw)
        header = c.document(arrays['header'].tobytes())
        for change in (dict(export_sha256='8' * 64), dict(arm='U-v5'), dict(purpose='diagnostic'), dict(opponent_type='foulplay')):
            forged = dict(header, export=dict(header['export'], **change))
            buffer = io.BytesIO(); np.savez(buffer, **dict(arrays, header=np.frombuffer(c.canonical(forged), np.uint8)))
            tampered = buffer.getvalue()
            with self.subTest(change=change), self.assertRaises(ValueError):
                scoring.bind(session, tampered, expected_sha256=hashlib.sha256(tampered).hexdigest())
        self.assertEqual(scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest()).producer, 'served-export')
        synthetic = self.open([coverage('H-v5', kind='v5-export', model_sha256=FakeServed('unknown', purpose='diagnostic',
                                                                                          fit_mode='diagnostic').sha256)])
        ok = scoring.produce_predictions(synthetic, participant='H-v5', batch_size=50,
                                         served=FakeServed('unknown', purpose='diagnostic', fit_mode='diagnostic'))
        scoring.bind(synthetic, ok, expected_sha256=hashlib.sha256(ok).hexdigest())   # diagnostic exports: synthetic only

    def test_registered_fit_mode_comes_from_the_verified_generation(self):
        """The fit mode is read with v5_reply_train.selected_state(..., mode='registered'), not from the receipt."""
        run, digest = fit_run('diagnostic', 'H-v5')
        served = FakeServed('unknown', generation=digest)             # the receipt claims a registered fit
        session = self.open([coverage('H-v5', kind='v5-export', model_sha256=served.sha256)], purpose='registered')
        with self.assertRaises(ValueError) as caught:
            scoring.produce_predictions(session, participant='H-v5', served=served, batch_size=50, fit_run=run)
        self.assertIn('another mode', str(caught.exception))
        with self.assertRaises(ValueError):                           # no fit run at all
            scoring.produce_predictions(session, participant='H-v5', served=served, batch_size=50)
        other_arm, digest = fit_run('registered', 'U-v5')
        served = FakeServed('unknown', generation=digest)
        session = self.open([coverage('H-v5', kind='v5-export', model_sha256=served.sha256)], purpose='registered')
        with self.assertRaises(ValueError):                           # the verified fit is another arm
            scoring.produce_predictions(session, participant='H-v5', served=served, batch_size=50, fit_run=other_arm)

    def test_uniform_legal_is_reserved(self):
        with self.assertRaises(ValueError):
            coverage('uniform_legal')

    def test_legacy_participants_need_their_own_producer_and_synthetic_ones_a_synthetic_session(self):
        session = self.open([coverage('matched-control', kind='matched-control')], purpose='registered')
        with self.assertRaises(ValueError):
            scoring.produce_predictions(session, participant='matched-control', forward=forward)
        with self.assertRaises(ValueError):
            self.open([coverage('a')], purpose='registered')

    def test_registered_session_refuses_a_diagnostic_annotation(self):
        with self.assertRaises(ValueError):
            self.open([coverage('H-v5', kind='v5-export', model_sha256=FakeServed('unknown').sha256)], purpose='registered',
                      annotation=self.diagnostic_annotation)

    def test_predictions_for_another_session_or_store_generation_are_refused(self):
        a = self.open([coverage('a')])
        raw = scoring.produce_predictions(a, participant='a', forward=forward)
        b = self.open([coverage('a'), coverage('b')])
        with self.assertRaises(ValueError):
            scoring.bind(b, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
        validation = set(validation_ordinals(self.dataset))

        changed = []

        def relabel(ordinal, values):           # same row identities, one changed move label
            if changed or ordinal not in validation:
                return
            for i in range(len(values['label'])):
                lanes = np.flatnonzero(values['legal_action_mask'][i, :4])
                if i != STRUGGLE_DECISION and values['censor'][i] == 0 and values['label'][i] < 4 and len(lanes) >= 2:
                    values['label'][i] = next(int(x) for x in lanes if x != values['label'][i])
                    changed.append((ordinal, i))
                    return
        with tempfile.TemporaryDirectory() as tmp:
            gen2 = build(tmp, mutate=relabel)
            self.assertEqual(len(changed), 1)
            ann2 = registered_annotation(self.fx, gen2['dataset'])
            second = self.open([coverage('a')], env=gen2, annotation=ann2)
            self.assertTrue(np.array_equal(a.rows()['row_id'], second.rows()['row_id']))
            self.assertNotEqual(a.identity, second.identity)
            with self.assertRaises(ValueError):
                scoring.bind(second, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
            bound = scoring.bind(a, raw, expected_sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaises(ValueError):
                scoring.score(second, dict(a=bound))

    def test_participant_under_another_name_or_mode_is_refused(self):
        session = self.open([coverage('a'), coverage('b', mode='1500_plus')])
        a, b = self.produce(session, 'a'), self.produce(session, 'b')
        with self.assertRaises(ValueError):
            scoring.score(session, dict(a=b, b=a))
        other = self.open([coverage('a', mode='1500_plus')])
        raw = scoring.produce_predictions(session, participant='a', forward=forward)
        with self.assertRaises(ValueError):
            scoring.bind(other, raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_coverage_declarations_are_strict(self):
        r = self.open([coverage('a')]).rows()
        rid = r['row_id'][0].tobytes().hex()
        for skips in ([(rid, 'Not An Identifier')], [(rid, 7)], [(rid, '')], [(rid, 'x'), (rid, 'y')], [('00', 'x')]):
            with self.subTest(skips=skips), self.assertRaises(ValueError):
                coverage('c', skips=skips)
        fp_row = r['row_id'][r['origin'] == 'fp'][0].tobytes().hex()
        with self.assertRaises(ValueError):          # a skip outside the scored roster
            self.open([coverage('c', skips=[(fp_row, 'not_reconstructed')])])
        with self.assertRaises(ValueError):          # coverage changes the session: old predictions refused
            self.open([coverage('a'), coverage('a')])


class AnnotationResourceTests(Base):
    def test_stale_dex_or_changed_tables_refused_before_and_after_reconstruction(self):
        o = validation_ordinals(self.dataset)[0]
        with self.assertRaises(ValueError) as caught:
            prepared(self.fx, self.dataset, o, tables=FakeTables(pp=16))
        self.assertIn('dex_sha256', str(caught.exception))

        def mutate(tables):
            tables.dex['surf']['pp'] = 99
        with self.assertRaises(ValueError):
            prepared(self.fx, self.dataset, o, during=mutate)

    def test_registered_annotations_only_from_this_datasets_prepared_records(self):
        records = [prepared(self.fx, self.dataset, o) for o in validation_ordinals(self.dataset)]
        with tempfile.TemporaryDirectory() as tmp:
            other = build(tmp, GAMES[:2] + tuple(('human', 'validation', 12, 900.) for _ in RATINGS) + GAMES[-1:])
            foreign = prepared(self.fx, other['dataset'], records[0].context['ordinal'], rating=900.)
        with self.assertRaises(ValueError):          # copied foreign-game record
            struggle.publish(self.dataset, [foreign] + records[1:], origin='human')
        with self.assertRaises(ValueError):          # raw tuples cannot publish a registered annotation
            struggle.publish(self.dataset, [records[0].entries] + records[1:], origin='human')
        with self.assertRaises(ValueError):          # one game missing
            struggle.publish(self.dataset, records[1:], origin='human')
        with self.assertRaises(ValueError):
            struggle.PreparedAnnotation(b'', b'', None)
        raw = struggle.publish(self.dataset, records, origin='human')
        ann = struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=self.dataset.sha256,
                            origin='human')
        self.assertTrue(ann.registered)
        with self.assertRaises(ValueError):
            struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=self.dataset.sha256,
                          origin='fp')

    def test_annotation_disagreeing_with_stored_rows_is_refused(self):
        entries = {o: [e for e in prepared(self.fx, self.dataset, o).entries] for o in validation_ordinals(self.dataset)}
        first = validation_ordinals(self.dataset)[0]
        entries[first] = [(e[0], 'unknown') + e[2:] if e[6] == 0 else e for e in entries[first]]   # admitted row 'unknown'
        raw = struggle.diagnostic_build(self.dataset, entries, origin='human')
        with self.assertRaises(ValueError) as caught:
            self.open([coverage('a')], annotation=(raw, hashlib.sha256(raw).hexdigest()))
        self.assertIn('admitted_unknown', str(caught.exception))

    def test_availability_never_uses_the_label(self):
        req = lambda *moves: {'active': [{'moves': [dict(id=i, pp=p, disabled=d) for i, p, d in moves]}]}
        self.assertEqual(struggle.availability(req(('struggle', 1, False)), ()), 'struggle_only')
        self.assertEqual(struggle.availability(req(('tackle', 0, True), ('surf', 3, False)), ()), 'ordinary')
        self.assertEqual(struggle.availability(None, ('pressure_lane_ambiguous',)), 'unknown')
        with self.assertRaises(ValueError):
            struggle.availability(req(('struggle', 1, False), ('tackle', 1, False)), ())
        server = lambda *moves: {'active': [{'moves': [dict(id=i, **({'disabled': d} if d is not None else {}))
                                                      for i, d in moves]}]}
        self.assertEqual(struggle.server_request_availability(server(('struggle', None))), 'struggle_only')
        self.assertEqual(struggle.server_request_availability(server(('recharge', None))), 'ordinary')
        self.assertEqual(struggle.server_request_availability(server(('surf', 'Disable'), ('tackle', False))), 'ordinary')
        self.assertEqual(struggle.server_request_availability({'forceSwitch': [True]}), 'ordinary')
        self.assertEqual(struggle.fp_label_kind(server(('struggle', None)), 0), 'struggle')
        self.assertEqual(struggle.fp_label_kind(server(('struggle', None)), 5), 'switch')

    def test_archive_entries_keyed_like_the_store(self):
        only = {'active': [{'moves': [dict(id='struggle')]}]}
        ordinary = {'active': [{'moves': [dict(id='surf'), dict(id='tackle')]}]}
        rounds = [dict(seats=['p1', 'p2'], requests=dict(p1=ordinary, p2=only), turn=1),
                  dict(seats=['p1'], requests=dict(p1=ordinary), turn=1),
                  dict(seats=['p1', 'p2'], requests=dict(p1=only, p2=only), turn=2)]
        bundle = dict(manifest=dict(fp_seat='p2'), opponent_moves=[dict(round=0, action=6), dict(round=2, action=0)])
        out = struggle.fp_entries(bundle, dict(game_id='fp:g'), rounds)
        self.assertEqual(out, [(c.row_id('fp:g', 1, 0, 0), 'struggle_only', 'switch', 1, 1, 'move', 0),
                               (c.row_id('fp:g', 1, 2, 0), 'struggle_only', 'struggle', 1, 2, 'move', 2)])
        with self.assertRaises(ValueError):
            struggle.fp_entries(dict(bundle, opponent_moves=bundle['opponent_moves'][:1]), dict(game_id='fp:g'), rounds)

    def test_foul_play_annotation_never_replays_of_its_own(self):
        """No replay route of its own: the entrance refuses before reading any source, bundle or environment."""
        touched = []
        with mock.patch('gpu_engine.fp_journal_archive.load_replay_bundle', lambda *a: touched.append('bundle')), \
                mock.patch('gpu_engine.v5_fp_archive_views.make_env', lambda *a, **k: touched.append('env')):
            for args in ((self.dataset, 0, b'{}'), (self.dataset, 0, b'{}', object(), lambda b: object())):
                with self.assertRaises(ValueError) as caught:
                    struggle.annotate_fp_source(*args)
                self.assertIn('read_sealed_fp', str(caught.exception))
        self.assertEqual(touched, [])
        self.assertFalse(hasattr(struggle, 'capture_fp_rounds') or hasattr(struggle, '_Recorder'))


class ScoreTests(Base):
    def test_merged_cells_are_computed_on_merged_masks_for_every_participant(self):
        session = self.open([coverage('a'), coverage('b', mode='1500_plus')])
        a, b = self.produce(session, 'a'), self.produce(session, 'b', fn=lambda x: -forward(x))
        result = scoring.score(session, dict(a=a, b=b))
        plan = session.plan()
        turns = [x for x in plan if x['kind'] == 'turn']
        self.assertEqual([x['labels'] for x in turns], [['1_3', '4_9', '10_19'], ['20_plus']])
        self.assertEqual([x['rows'] for x in turns], [240, 400])
        ratings = [x for x in plan if x['kind'] == 'rating']
        self.assertEqual([x['labels'] for x in ratings], [['below_1200', '1200_1499'], ['1500_plus'], ['unrated']])
        self.assertEqual([x['sufficient'] for x in ratings], [True, True, False])
        self.assertTrue(any(x['kind'] == 'rating_by_turn' for x in plan))
        r = session.rows()
        mask = (r['origin'] == 'human') & (r['censor'] == 0) & (r['decision'] != STRUGGLE_DECISION) & (r['turn'] <= 19)
        for name, bound in (('a', a), ('b', b)):
            probs = metrics.probabilities(bound.logits()[mask], r['legal_action_mask'][mask])
            expected = metrics.metrics(probs, r['label'][mask])
            got = next(x for x in result['models'][name]['cells'] if x['labels'] == ['1_3', '4_9', '10_19'])
            self.assertEqual(got['n'], 240)
            self.assertAlmostEqual(got['nll'], expected['nll'], places=12)
            self.assertAlmostEqual(got['ece'], expected['ece'], places=12)
            self.assertAlmostEqual(got['switch_error_pp'], expected['switch_error_pp'], places=10)

    def test_calibrated_synthetic_predictor_has_known_switch_frequency(self):
        session = self.open([coverage('oracle')])
        result = scoring.score(session, dict(oracle=self.produce(session, 'oracle', fn=oracle)))
        for cell in result['models']['oracle']['cells']:
            if cell['n']:
                self.assertLess(abs(cell['switch_error_pp']), 1e-9)
                self.assertLess(cell['nll'], 1e-9)

    def test_skips_struggle_coverage_census_and_legacy_join(self):
        probe = self.open([coverage('a')])
        r, union_rows = self.rows(probe, decision=STRUGGLE_DECISION)
        _, other = self.rows(probe, decision=0)
        skips = [(r['row_id'][union_rows[0]].tobytes().hex(), 'absent_from_legacy_cache'),
                 (r['row_id'][other[0]].tobytes().hex(), 'not_reconstructed')]
        ids = [r['row_id'][i].tobytes() for i in np.flatnonzero(r['origin'] == 'human') if i != union_rows[0]]
        raw = struggle.legacy_membership(self.dataset, ids, games=validation_ordinals(self.dataset), source='authored')
        legacy = (raw, hashlib.sha256(raw).hexdigest())
        session = self.open([coverage('arm'), coverage('ctl', skips=skips)], legacy=legacy)
        arm, ctl = self.produce(session, 'arm'), self.produce(session, 'ctl')
        result = scoring.score(session, dict(arm=arm, ctl=ctl))
        want = dict(rows=2, causes={'absent_from_legacy_cache': 1, 'not_reconstructed': 1})
        self.assertEqual(result['participants']['ctl']['declared_skips'], want)
        self.assertEqual(result['models']['ctl']['declared_skips'], want)
        line = result['struggle_state']
        self.assertEqual(line['eligible_full_label'], 80)
        self.assertEqual(line['own_coverage']['arm']['covered'], 80)
        self.assertEqual(line['own_coverage']['ctl']['covered'], 79)
        self.assertEqual(line['own_coverage']['ctl']['skipped'], dict(rows=1, causes={'absent_from_legacy_cache': 1}))
        self.assertEqual(line['shared']['rows'], 79)
        census = line['census']
        self.assertEqual(census['union'], 160)                      # 80 admitted + 80 refused labelled
        self.assertEqual(census['union_not_in_roster'], 80)
        self.assertEqual(census['uncertain_outside_union'], 80)
        self.assertEqual(census['established_struggle_only_switch'], int((r['label'][union_rows] >= 4).sum()))
        self.assertEqual(census['legacy_cache']['union_never_held'], 81)   # 80 refused + the one skipped row
        pair = scoring.paired_diagnostic(session, dict(arm=arm, ctl=ctl), 'arm', 'ctl', replicates=50)
        self.assertEqual(pair['declared_skips']['ctl'], dict(rows=1, causes={'not_reconstructed': 1}))   # eligible rows
        self.assertEqual(result['participants']['ctl']['eligible_skips'], dict(rows=1, causes={'not_reconstructed': 1}))
        self.assertEqual(result['census']['rows']['eligible'], session.census()['rows']['eligible'])

    def test_empty_primary_intersection_is_explicit(self):
        r = self.open([coverage('a')]).rows()
        human = np.flatnonzero(r['origin'] == 'human')
        skips = [(r['row_id'][i].tobytes().hex(), 'not_reconstructed') for i in human]
        session = self.open([coverage('a'), coverage('b', skips=skips)])
        self.assertFalse(session.empty)                 # the eligible base never depends on any participant's skips
        bounds = dict(a=self.produce(session, 'a'), b=self.produce(session, 'b'))
        result = scoring.score(session, bounds)
        self.assertEqual(result['models']['b']['rows'], 0)
        self.assertEqual(result['models']['a']['rows'], session.census()['rows']['eligible'])
        pair = scoring.paired_diagnostic(session, bounds, 'a', 'b')   # the a - b contrast is empty: counted, undefined
        self.assertTrue(pair['primary']['undefined'])
        self.assertEqual((pair['primary']['reason'], pair['rows'], pair['primary']['p_improvement'],
                          pair['primary']['ci90']), ('empty contrast rows', 0, None, None))

    def test_foul_play_session_with_its_own_annotation(self):
        with self.assertRaises(ValueError):          # a human annotation cannot score archive rows
            self.open([coverage('a', mode='foulplay')], origin='fp')
        session = self.open([coverage('a', mode='foulplay'), coverage('b', mode='foulplay')], origin='fp',
                            annotation=fp_annotation(self.dataset))
        result = scoring.score(session, dict(a=self.produce(session, 'a'), b=self.produce(session, 'b')))
        self.assertEqual(result['origin'], 'fp')
        self.assertFalse(any(x['kind'] in ('rating', 'rating_by_turn') for x in session.plan()))
        r = session.rows()
        self.assertTrue(all(u.startswith('deal:') for u in r['unit'][r['primary']]))
        self.assertEqual(result['struggle_state']['eligible_full_label'], 1)


class TemperatureTests(Base):
    def test_identical_rows_for_every_participant_and_bound_to_their_session(self):
        probe = self.open([coverage('a')])
        r, rows0 = self.rows(probe, decision=0)
        skip = [(r['row_id'][rows0[0]].tobytes().hex(), 'absent_from_legacy_cache')]
        partial = self.open([coverage('a'), coverage('ctl', skips=skip)])
        with self.assertRaises(ValueError) as caught:        # calibration requires complete coverage of its rows
            scoring.fit_validation_temperatures(partial, dict(a=self.produce(partial, 'a'), ctl=self.produce(partial, 'ctl')))
        self.assertIn('complete coverage', str(caught.exception))
        session = self.open([coverage('a'), coverage('ctl')])
        a, ctl = self.produce(session, 'a'), self.produce(session, 'ctl')
        temps = scoring.fit_validation_temperatures(session, dict(a=a, ctl=ctl))
        self.assertNotIn('incumbent', temps)                 # no deployed incumbent: one family only
        prim = temps['primary']
        self.assertEqual(prim['a'].rows, prim['ctl'].rows)
        self.assertEqual(prim['a'].rows, session.census()['rows']['eligible'])
        with self.assertRaises(AttributeError):              # the set and its temperatures are immutable
            temps._families = {}
        self.assertEqual(temps.report()['flags'], [])
        self.assertEqual(prim['a'].family, 'primary')
        with self.assertRaises(ValueError):          # every participant or none
            scoring.fit_validation_temperatures(session, dict(a=a))
        result = scoring.score(session, dict(a=a, ctl=ctl), temperatures=temps, calibration_session=session.identity)
        self.assertEqual(result['participants']['a']['temperature'], prim['a'].value)
        with self.assertRaises(ValueError):          # no separately pinned calibration identity
            scoring.score(session, dict(a=a, ctl=ctl), temperatures=temps)
        other = self.open([coverage('a'), coverage('ctl'), coverage('z')])  # a second legitimate validation session
        o_temps = scoring.fit_validation_temperatures(other, dict(a=self.produce(other, 'a'), ctl=self.produce(other, 'ctl'),
                                                                  z=self.produce(other, 'z')))
        with self.assertRaises(ValueError):
            scoring.score(session, dict(a=a, ctl=ctl), temperatures=o_temps, calibration_session=session.identity)
        with self.assertRaises(ValueError):
            scoring.score(session, dict(a=a, ctl=ctl), temperatures=dict(primary=dict(a=prim['a'], ctl=object())),
                          calibration_session=session.identity)
        self.assertFalse(hasattr(metrics, 'fit_temperature'))


class CalibrationTests(Base):
    def test_temperatures_never_cross_session_purpose_or_participant_kind(self):
        """Reviewer trigger (finding 3): a synthetic calibration session with matching identifiers."""
        served = FakeServed('unknown')
        part = [coverage('H-v5', kind='v5-export', model_sha256=served.sha256)]
        reg = self.open(part, purpose='registered')
        rb = {'H-v5': self.produce(reg, 'H-v5', served=served)}
        syn = self.open(part)                                            # same name, digest, mode and kind; synthetic
        sb = {'H-v5': self.produce(syn, 'H-v5', served=served)}
        crossed = scoring.fit_validation_temperatures(syn, sb)
        with self.assertRaises(ValueError) as caught:
            scoring.score(reg, rb, temperatures=crossed, calibration_session=syn.identity)
        self.assertIn('purpose', str(caught.exception))
        other_kind = self.open([coverage('H-v5', model_sha256=served.sha256)])   # kind synthetic, same name/digest/mode
        ok_kind = scoring.fit_validation_temperatures(other_kind, {'H-v5': self.produce(other_kind, 'H-v5')})
        with self.assertRaises(ValueError) as caught:
            scoring.score(syn, sb, temperatures=ok_kind, calibration_session=other_kind.identity)
        self.assertIn('another participant', str(caught.exception))
        own = scoring.fit_validation_temperatures(reg, rb)
        result = scoring.score(reg, rb, temperatures=own, calibration_session=reg.identity)
        self.assertEqual(result['participants']['H-v5']['temperature'], own['primary']['H-v5'].value)
        self.assertEqual(own['primary']['H-v5'].purpose, 'registered')


class CoverageTests(Base):
    """Rule (b), PREREG 11:49 entry, item 11: coverage, STOP and support per contrast from the eligible base."""

    def incumbent_bound(self, session, name=scoring.DEPLOYED_INCUMBENT):
        r = session.rows(); p = next(q for q in session._state['participants'] if q['name'] == name)
        covered = np.flatnonzero(session._state['scope'] & ~p['skip_rows'])
        raw = scoring.serialize_arrays(session, participant=name, row_id=r['row_id'][covered],
                                       logits=np.zeros((len(covered), 9), np.float32))
        return scoring.bind(session, raw, expected_sha256=hashlib.sha256(raw).hexdigest())

    def test_an_unrelated_participant_never_changes_a_contrast_or_its_stop(self):
        r = self.open([coverage('a')]).rows()
        elig = [int(i) for i in r['primary']]
        hexid = lambda i: r['row_id'][i].tobytes().hex()
        k = int(len(elig) * scoring.STOP_FRACTION) + 1                 # just over 0.5% of the base
        outside, b_row = elig[:k], elig[k]
        out_row = outside[0]
        inc = coverage(scoring.DEPLOYED_INCUMBENT, kind='legacy-incumbent',
                       skips=[(hexid(i), scoring.LABEL_OUTSIDE) for i in outside])
        session = self.open([coverage('A'), coverage('B', skips=[(hexid(b_row), 'not_reconstructed')]),
                             coverage('Z', skips=[(hexid(i), 'not_reconstructed') for i in outside + [b_row]]), inc])
        st = session._state
        rows_ab, record = scoring._contrast(st, 'A', 'B')
        self.assertIsNone(record)
        self.assertEqual(len(rows_ab), len(elig) - 1)          # only B's own skip: Z's never touches A - B
        self.assertIn(out_row, rows_ab.tolist()); self.assertNotIn(b_row, rows_ab.tolist())
        self.assertEqual(session.census()['rows']['eligible'], len(elig))   # the base ignores every skip
        with self.assertRaises(ValueError) as caught:          # A - incumbent: k outside of len(elig) > 0.5%
            scoring._contrast(st, 'A', scoring.DEPLOYED_INCUMBENT)
        self.assertIn('STOP', str(caught.exception))
        _, a_inc = scoring._contrast(st, 'A', scoring.DEPLOYED_INCUMBENT, stop=False)
        self.assertEqual((a_inc['label_outside'], a_inc['otherwise_common']), (k, len(elig)))
        rows_z, z_inc = scoring._contrast(st, 'Z', scoring.DEPLOYED_INCUMBENT)   # Z covers none of those rows
        # the denominator is Z's own coverage of the base: Z also skips b_row, which the incumbent covers
        self.assertEqual((z_inc['label_outside'], z_inc['otherwise_common'], z_inc['stop']), (0, len(elig) - k - 1, False))
        self.assertEqual(len(rows_z), len(elig) - k - 1)
        alone = scoring.incumbent_population(session)          # the incumbent alone: a descriptive line only
        self.assertTrue(alone['descriptive'] and alone['stop'])
        self.assertEqual((alone['label_outside'], alone['otherwise_common']), (k, len(elig)))
        z_only = self.open([coverage('Z', skips=[(hexid(i), 'not_reconstructed') for i in outside + [b_row]]), inc])
        z_bounds = dict(Z=self.produce(z_only, 'Z'), **{scoring.DEPLOYED_INCUMBENT: self.incumbent_bound(z_only)})
        try:                                                   # Z - incumbent is under 0.5%: nothing stops
            z_result = scoring.score(z_only, z_bounds)
        except ValueError as error:
            self.fail(f'a STOP on the incumbent alone stopped a contrast under 0.5%: {error}')
        self.assertTrue(z_result['incumbent_alone']['stop'] and z_result['incumbent_alone']['descriptive'])
        bounds = {n: self.produce(session, n) for n in ('A', 'B', 'Z')}
        bounds[scoring.DEPLOYED_INCUMBENT] = self.incumbent_bound(session)
        with self.assertRaises(ValueError) as caught:          # score enforces every incumbent STOP first
            scoring.score(session, bounds)
        self.assertIn('STOP', str(caught.exception))
        pair = scoring.paired_diagnostic(session, bounds, 'A', 'B', replicates=50)
        self.assertEqual(pair['rows'], len(elig) - 1)
        lone = self.open([coverage('A'), inc])
        lone_bounds = dict(A=self.produce(lone, 'A'), **{scoring.DEPLOYED_INCUMBENT: self.incumbent_bound(lone)})
        with self.assertRaises(ValueError) as caught:          # and temperature fitting enforces it too
            scoring.fit_validation_temperatures(lone, lone_bounds)
        self.assertIn('STOP', str(caught.exception))

    def test_support_is_rechecked_after_each_contrasts_filtering(self):
        probe = self.open([coverage('a')])
        r = probe.rows()
        n = len(r['primary'])
        with mock.patch.object(metrics, 'MIN_ROWS', n), mock.patch.object(metrics, 'MIN_CLUSTERS', 1):
            plain = self.open([coverage('A'), coverage('C')])
            frozen = {tuple(x['labels']): x for x in plain.plan() if x['kind'] == 'rating'}
            skips = [(r['row_id'][int(x['index'][0])].tobytes().hex(), 'not_reconstructed')
                     for x in self.open([coverage('A')]).plan() if x['kind'] == 'rating']
            skips = sorted(set(skips))
            session = self.open([coverage('A'), coverage('B', skips=skips)])
            self.assertTrue(next(x for x in session.plan() if x['kind'] == 'all')['sufficient'])   # n rows frozen
            bounds = dict(A=self.produce(session, 'A'), B=self.produce(session, 'B'))
            result = scoring.score(session, bounds)
            b_all = next(x for x in result['models']['B']['cells'] if x['kind'] == 'all')
            a_all = next(x for x in result['models']['A']['cells'] if x['kind'] == 'all')
            self.assertTrue(b_all['frozen_sufficient']); self.assertFalse(b_all['sufficient'])
            self.assertTrue(a_all['sufficient'])
            pair = scoring.paired_diagnostic(session, bounds, 'A', 'B', replicates=50)
            self.assertFalse(pair['primary']['support']['sufficient'])
        largest = max(frozen.values(), key=lambda x: (x['rows'], x['clusters']))
        self.assertGreaterEqual(largest['clusters'], 2)
        with mock.patch.object(metrics, 'MIN_ROWS', largest['rows']), mock.patch.object(metrics, 'MIN_CLUSTERS', 1):
            session = self.open([coverage('A'), coverage('B', skips=skips)])
            cells = {tuple(x['labels']): x for x in session.plan() if x['kind'] == 'rating'}
            self.assertTrue(cells[tuple(largest['labels'])]['sufficient'])   # frozen sufficient ...
            bounds = dict(A=self.produce(session, 'A'), B=self.produce(session, 'B'))
            pair = scoring.paired_diagnostic(session, bounds, 'A', 'B', replicates=50)
            self.assertEqual(pair['sufficient_rating_cells'], [])          # ... insufficient after B's filtering
            again = next(x for x in pair['insufficient_rating_cells'] if x['labels'] == largest['labels'])
            self.assertTrue(again['frozen_sufficient']); self.assertEqual(again['rows'], largest['rows'] - 1)
            plain_pair = scoring.paired_diagnostic(plain_session := self.open([coverage('A'), coverage('C')]),
                                                   dict(A=self.produce(plain_session, 'A'), C=self.produce(plain_session, 'C')),
                                                   'A', 'C', replicates=50)
            self.assertIn(largest['labels'], [x['labels'] for x in plain_pair['sufficient_rating_cells']])


class BindingTests(Base):
    """Rule (f): snapshots of the caller's values, the loaded declaration and the fits' own heads."""

    def test_the_binding_is_a_snapshot_taken_before_any_check(self):
        from gpu_engine import v5_reply_train as fit
        import json as _json
        env = self.env
        caller = _json.loads(_json.dumps(env['expected_binding']))
        real = fit.require_build_head

        def racing(binding, **kw):
            out = real(binding, **kw)
            caller['source_archive_sha256'] = '0' * 64      # the caller's dict changes after the BUILD check
            return out
        pin = self.build_pin(env)
        with mock.patch.object(fit, 'require_build_head', racing):
            try:
                session = scoring.open_session(env['store'], store_sha256=env['store_sha256'],
                                               dataset_sha256=env['dataset_sha256'], expected_binding=caller,
                                               annotation=self.annotation, participants=[coverage('a')],
                                               purpose='synthetic', build_pin=pin[0], build_pin_sha256=pin[1])
            except ValueError as error:
                self.fail(f'the session read the caller\'s changed binding instead of its snapshot: {error}')
        self.assertEqual(session._state['binding'], env['expected_binding'])
        self.assertEqual(caller['source_archive_sha256'], '0' * 64)
        real_read = scoring._read_scalars

        def other_view(*a, **k):
            dataset, declared, columns, statuses = real_read(*a, **k)
            declared = dict(declared, binding=dict(declared['binding'], source_archive_sha256='0' * 64))
            return dataset, declared, columns, statuses
        with mock.patch.object(scoring, '_read_scalars', other_view):
            with self.assertRaises(ValueError) as caught:
                self.open([coverage('a')], heads=True)
        self.assertIn('loaded declaration', str(caught.exception))
        def with_qualification(q):
            return scoring.open_session(env['store'], store_sha256=env['store_sha256'],
                                        dataset_sha256=env['dataset_sha256'], expected_binding=env['expected_binding'],
                                        annotation=self.annotation, participants=[coverage('a')], purpose='synthetic',
                                        qualification=q)
        evidence = bytearray(b'qualification evidence')
        with self.assertRaises(ValueError):                    # mutable evidence is refused, not kept by reference
            with_qualification(evidence)
        kept = with_qualification(bytes(evidence))
        self.assertIs(type(kept._state['qualification']), bytes)
        self.assertNotEqual(kept.identity, with_qualification(None).identity)   # its raw digest is in the identity
        self.assertNotEqual(kept.identity, with_qualification(b'other evidence').identity)

    def test_a_registered_fit_must_carry_the_sessions_build_and_fit_heads(self):
        served = FakeServed('unknown')
        session = self.open([coverage('H-v5', kind='v5-export', model_sha256=served.sha256)], purpose='registered')
        for change, message in ((dict(build=dict(FIT_IDENTITY['build'], build_commit='c' * 40)), 'another BUILD head'),
                                (dict(archive='0' * 64), 'another FIT source archive')):
            run, digest = fit_run('registered', 'H-v5', **change)
            other = FakeServed('unknown', generation=digest)
            s2 = self.open([coverage('H-v5', kind='v5-export', model_sha256=other.sha256)], purpose='registered')
            with self.assertRaises(ValueError) as caught:
                scoring.produce_predictions(s2, participant='H-v5', served=other, batch_size=50, fit_run=run)
            self.assertIn(message, str(caught.exception))
        self.produce(session, 'H-v5', served=served)            # the matching fit is produced


def sealed_codes(ordinal, values):
    """Authored request annotations: on the validation Foul Play game one Struggle-only row, two inconsistent rows
    and one row with request flags; every other row as the shared fixture writes it."""
    codes = default_fp_codes(ordinal, values)
    if GAMES[ordinal][:2] != ('fp', 'validation'):
        return codes
    label = values['label']
    w = lambda i, move: 'w' if label[i] >= 4 else move
    codes[STRUGGLE_DECISION] = 's' + w(STRUGGLE_DECISION, 's') + '00000'
    codes[3] = 'i' + w(3, 's') + '00000'
    codes[4] = 'i' + w(4, 'm') + '00000'
    codes[5] = 'o' + w(5, 'm') + '20110'
    return codes


class SealedAnnotationTests(Base):
    """The Foul Play annotation read from the store's sealed request annotations (validation rows only)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp_s = tempfile.TemporaryDirectory()
        cls.env_s = build(cls.tmp_s.name, fp_codes=sealed_codes)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_s.cleanup()
        super().tearDownClass()

    def read(self, env=None, **kw):
        env = env or self.env_s
        return struggle.read_sealed_fp(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                       expected_binding=env['expected_binding'], **kw)

    def expected(self):
        """Independent count from the authored codes and rows."""
        ds = self.env_s['dataset']; (o,) = validation_ordinals(ds, 'fp')
        values = self.fx.rows(ds, o, GAMES[o][2], GAMES[o][3], seed=o)
        codes = sealed_codes(o, values)
        avail = [k[0] for k in codes]; kind = [k[1] for k in codes]
        union = [a in 'si' or k == 's' for a, k in zip(avail, kind)]
        return o, values, codes, dict(decisions=len(codes), union=sum(union), inconsistent=avail.count('i'),
                                      established_struggle_only=avail.count('s'), labelled_struggle=kind.count('s'),
                                      inconsistent_switch=sum(a == 'i' and k == 'w' for a, k in zip(avail, kind)),
                                      established_struggle_only_switch=sum(a == 's' and k == 'w' for a, k in zip(avail, kind)))

    def test_reader_joins_sealed_annotations_to_validation_rows(self):
        raw, census = self.read()
        o, values, codes, want = self.expected()
        self.assertEqual({k: census['union'][k] for k in want}, want)
        self.assertEqual(want['inconsistent'], 2)
        self.assertEqual(census['union']['uncertain_availability'], 0)
        records = len(GAMES)
        self.assertEqual((census['fp_annotated'], census['human_unannotated'], census['records']),
                         (sum(g[0] == 'fp' for g in GAMES), sum(g[0] == 'human' for g in GAMES), records))
        self.assertEqual(census['request_flags'], dict(move_disabled=1, move_pp_zero=0, pp_omitted=1, trapped=1,
                                                       maybe_trapped=0))
        ann = struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(),
                            dataset_sha256=self.env_s['dataset_sha256'], origin='fp')
        self.assertFalse(ann.registered)
        self.assertEqual(ann.header['evidence']['route'], struggle.SEALED_ROUTE)
        self.assertEqual(ann.header['evidence']['store_sha256'], self.env_s['store_sha256'])
        avail, kind, union = ann.lookup(values['row_id'])
        names = dict(o='ordinary', s='struggle_only', i='inconsistent')
        self.assertEqual([struggle.AVAILABILITY[a] for a in avail], [names[k[0]] for k in codes])
        self.assertEqual(union.tolist(), [k[0] in 'si' or k[1] == 's' for k in codes])

    def test_inconsistent_rows_are_in_the_session_union_for_every_participant(self):
        raw, census = self.read()
        session = self.open([coverage('a', mode='foulplay'), coverage('b', mode='foulplay')], env=self.env_s,
                            origin='fp', annotation=(raw, hashlib.sha256(raw).hexdigest()))
        _, _, _, want = self.expected()
        got = session.census()['annotation']['union']
        self.assertEqual((got['union'], got['inconsistent']), (want['union'], want['inconsistent']))
        rows = session.rows()
        scope = rows['origin'] == 'fp'
        self.assertEqual(int(rows['union'][scope].sum()), want['union'])
        self.assertEqual(scoring.score(session, dict(a=self.produce(session, 'a'), b=self.produce(session, 'b')))['origin'], 'fp')

    def test_reader_annotation_is_diagnostic_and_registered_foul_play_stays_refused(self):
        try:
            raw, _ = self.read()
        except ValueError as error:
            self.fail(f'the reader must return a diagnostic annotation: {error}')
        with self.assertRaises(ValueError) as caught:
            self.open([coverage('a', mode='foulplay', kind='v5-export')], env=self.env_s, origin='fp',
                      purpose='registered', annotation=(raw, hashlib.sha256(raw).hexdigest()))
        self.assertIn('Foul Play', str(caught.exception))

    def test_inconsistent_availability_is_foul_play_only(self):
        ds = self.env_s['dataset']
        entries = {o: [e + () for e in prepared(self.fx, ds, o).entries] for o in validation_ordinals(ds)}
        o = validation_ordinals(ds)[0]
        entries[o][0] = (entries[o][0][0], 'inconsistent') + tuple(entries[o][0][2:])
        raw = struggle.diagnostic_build(ds, entries, origin='human')
        with self.assertRaises(ValueError) as caught:
            struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=ds.sha256, origin='human')
        self.assertIn('Foul Play request annotation value only', str(caught.exception))

    def test_reader_refuses_a_rejoined_or_misplaced_annotation(self):
        """The reader rechecks the sealed annotation against the rows it decoded, not only B's verifier."""
        from gpu_engine import v5_reply_store as store
        real = store.Snapshot.batch

        def shifted(snap, role, indices):           # the snapshot hands back another record's rows
            out = real(snap, role, indices)
            return {k: v[::-1].copy() for k, v in out.items()}
        with mock.patch.object(store.Snapshot, 'batch', shifted):
            with self.assertRaises(ValueError):
                self.read()
        roles = []

        def recorded(snap, role, indices):
            roles.append(role)
            return real(snap, role, indices)
        with mock.patch.object(store.Snapshot, 'batch', recorded):
            self.read()
        self.assertEqual(set(roles), {'validation'})   # only validation rows are ever decoded

    def test_reader_requires_the_annotation_on_every_foul_play_record(self):
        from gpu_engine import v5_reply_store as store
        real = store.Snapshot.records

        def stripped(snap):
            records = real.fget(snap)
            for r in records:
                r['execution'].pop('annotations', None)
            return records
        with mock.patch.object(store.Snapshot, 'records', property(stripped)):
            with self.assertRaises(ValueError) as caught:
                self.read()
        self.assertIn('every Foul Play record', str(caught.exception))

    def test_reader_refuses_an_annotation_on_a_human_record(self):
        from gpu_engine import v5_reply_store as store
        real = store.Snapshot.records

        def added(snap):
            records = real.fget(snap)
            fp = next(r for r in records if 'annotations' in r['execution'])
            for r in records:
                r['execution'].setdefault('annotations', fp['execution']['annotations'])
            return records
        with mock.patch.object(store.Snapshot, 'records', property(added)):
            with self.assertRaises(ValueError) as caught:
                self.read()
        self.assertIn('no human record', str(caught.exception))


GAMES_R = GAMES + (('fp', 'validation', 0, 0.), ('fp', 'validation', 0, 0.))
REFUSED_FP, EMPTY_FP = len(GAMES), len(GAMES) + 1


class RefusedGameCensusTests(Base):
    """A verified Foul Play refusal is counted (never inferred from zero rows), apart from an accepted empty game."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp_r = tempfile.TemporaryDirectory()
        cls.env_r = build(cls.tmp_r.name, GAMES_R, refused=(REFUSED_FP,))

    @classmethod
    def tearDownClass(cls):
        cls.tmp_r.cleanup()
        super().tearDownClass()

    def read(self):
        env = self.env_r
        return struggle.read_sealed_fp(env['store'], store_sha256=env['store_sha256'], dataset_sha256=env['dataset_sha256'],
                                       expected_binding=env['expected_binding'])

    def open_fp(self, annotation):
        return self.open([coverage('a', mode='foulplay')], env=self.env_r, origin='fp', annotation=annotation)

    def test_refused_and_accepted_empty_games_in_the_header_and_the_session_census(self):
        raw, census = self.read()
        ann = struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(),
                            dataset_sha256=self.env_r['dataset_sha256'], origin='fp')
        header = ann.header
        self.assertEqual((header['refused_games'], header['refused_ordinals']), (1, [REFUSED_FP]))
        self.assertEqual((header['accepted_empty_games'], header['accepted_empty_ordinals']), (1, [EMPTY_FP]))
        self.assertEqual((census['refused_games'], census['accepted_empty_games'], census['accepted_games_with_rows']),
                         (1, 1, 1))
        session = self.open_fp((raw, hashlib.sha256(raw).hexdigest()))
        got = session.census()
        self.assertEqual((got['annotation']['refused_games'], got['annotation']['accepted_empty_games']), (1, 1))
        self.assertEqual({k: got['games'][k] for k in ('declared_validation_of_origin', 'committed_records',
                                                       'accepted_with_rows', 'accepted_empty', 'refused', 'scored')},
                         dict(declared_validation_of_origin=3, committed_records=3, accepted_with_rows=1,
                              accepted_empty=1, refused=1, scored=1))

    def test_a_sealed_annotation_whose_game_census_differs_from_the_store_is_refused(self):
        real = struggle._game_counts
        with mock.patch.object(struggle, '_game_counts', lambda refused, empty: real([], empty)):
            raw, _ = self.read()                  # a reader that loses the refusal
        with self.assertRaises(ValueError) as caught:
            self.open_fp((raw, hashlib.sha256(raw).hexdigest()))
        self.assertIn('game census differs', str(caught.exception))

    def test_authored_and_human_annotations_count_refusals_apart_from_empty_games(self):
        ds = self.dataset
        entries = {o: [e + () for e in prepared(self.fx, ds, o).entries] for o in validation_ordinals(ds)}
        refused, empty = validation_ordinals(ds)[:2]
        entries[refused] = []; entries[empty] = []
        raw = struggle.diagnostic_build(ds, entries, origin='human', refused=[refused])
        header = struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=ds.sha256,
                               origin='human').header
        self.assertEqual((header['refused_ordinals'], header['accepted_empty_ordinals']), ([refused], [empty]))
        with self.assertRaises(ValueError):       # an authored refusal holds no entries
            struggle.diagnostic_build(ds, dict(entries, **{}), origin='human', refused=[validation_ordinals(ds)[2]])
        reg = struggle.load(self.annotation[0], expected_sha256=self.annotation[1], dataset_sha256=ds.sha256,
                            origin='human').header      # the registered human annotation: every game reconstructed
        self.assertEqual((reg['refused_games'], reg['accepted_empty_games']), (0, 0))
        # published from prepared records: a frozen-route refusal and an empty reconstruction are counted apart
        from gpu_engine import v5_reply_views as views

        class Seq(list):
            pass
        empty_seq = Seq(); empty_seq.lines = []

        def record(o, fake):
            with mock.patch('gpu_engine.v5_reply_views.human_decisions', fake):
                return struggle.annotate_source(FakeTables(), ds, o, c.canonical(human_source(o, GAMES[o][3])))
        records = [record(refused, mock.Mock(side_effect=views.ViewError('authored refusal'))),
                   record(empty, lambda *a, **k: empty_seq)]
        records += [prepared(self.fx, ds, o) for o in validation_ordinals(ds) if o not in (refused, empty)]
        try:
            raw = struggle.publish(ds, records, origin='human')
        except ValueError as error:
            self.fail(f'an empty accepted game is not a refusal: {error}')
        header = struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=ds.sha256,
                               origin='human').header
        self.assertEqual((header['refused_ordinals'], header['accepted_empty_ordinals']), ([refused], [empty]))
        session = self.open([coverage('a')])
        self.assertEqual((session.census()['games']['refused'], session.census()['games']['accepted_empty']), (0, 0))

    def test_load_refuses_a_game_census_that_does_not_add_up(self):
        raw, _ = self.read()
        header, arrays = struggle._read(raw, hashlib.sha256(raw).hexdigest(), struggle.COLUMNS)
        for change in (dict(refused_games=0), dict(refused_ordinals=[]), dict(accepted_empty_ordinals=[REFUSED_FP]),
                       dict(refused_ordinals=[int(arrays['game'][0])], refused_games=1)):
            import io
            bad = dict(header, **change)
            buffer = io.BytesIO()
            np.savez(buffer, **dict({k: arrays[k] for k in struggle.COLUMNS},
                                    header=np.frombuffer(c.canonical(bad), np.uint8)))
            out = buffer.getvalue()
            with self.assertRaises(ValueError, msg=str(change)):
                struggle.load(out, expected_sha256=hashlib.sha256(out).hexdigest(),
                              dataset_sha256=self.env_r['dataset_sha256'], origin='fp')


class FoulPlayDisabledTests(Base):
    """PREREG 11:49 entry, item 12: genuine Foul Play scoring is disabled until the pinned-store rebuild; synthetic
    excepted."""

    def test_genuine_foul_play_is_refused_everywhere_and_synthetic_runs(self):
        with self.assertRaises(ValueError) as caught:
            self.open([coverage('a', mode='foulplay', kind='v5-export')], origin='fp', purpose='registered',
                      annotation=fp_annotation(self.dataset))
        self.assertIn('Foul Play', str(caught.exception))
        with self.assertRaises(ValueError):                    # publishing from persisted records
            struggle.publish(self.dataset, [], origin='fp')
        header = dict(schema=struggle.SCHEMA, registered=True, origin='fp', dataset_sha256=self.dataset.sha256,
                      roles=list(struggle.ANNOTATION_ROLES), games=validation_ordinals(self.dataset, 'fp'),
                      evidence=dict(route='persisted'), rows=1, refused_games=0)
        game = self.dataset.read()['games'][validation_ordinals(self.dataset, 'fp')[0]]
        raw = struggle._pack(header, [(c.row_id(game['game_id'], 0, 0, 0), 'ordinary', 'move', 0, 1, 'move', 0,
                                       game['ordinal'])])
        with self.assertRaises(ValueError):                    # loading a persisted registered Foul Play annotation
            struggle.load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=self.dataset.sha256,
                          origin='fp')
        context = c.canonical(dict(token_sha256=hashlib.sha256(b'[]').hexdigest(), origin='fp', rows=0))
        with self.assertRaises(ValueError):                    # restoring a persisted Foul Play record
            struggle.restore_prepared(context, b'[]')
        session = self.open([coverage('a', mode='foulplay'), coverage('b', mode='foulplay')], origin='fp',
                            annotation=fp_annotation(self.dataset))
        self.assertEqual(scoring.score(session, dict(a=self.produce(session, 'a'), b=self.produce(session, 'b')))['origin'], 'fp')


class ReportTests(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tmp_b = tempfile.TemporaryDirectory()
        cls.env_b = build(cls.tmp_b.name, GAMES_B)
        cls.annotation_b = registered_annotation(cls.fx, cls.env_b['dataset'], GAMES_B)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_b.cleanup()
        super().tearDownClass()

    def participants(self, mode='unknown', control_kind='synthetic', extra=()):
        return ([coverage(a, mode=mode) for a in scoring.HUMAN_ARMS]
                + [coverage(scoring.HUMAN_CONTROL, kind=control_kind), coverage(scoring.DEPLOYED_INCUMBENT)]
                + [coverage(x) for x in extra])

    def make_test_session(self, env=None, annotation=None, **kw):
        session = self.open(self.participants(**kw), env=env, annotation=annotation)
        return session, {p['name']: self.produce(session, p['name']) for p in session.participants()}

    @staticmethod
    def pin(session):
        return dict(dataset_sha256=session.dataset_sha256, store_sha256=session.store_sha256,
                    population_sha256=session.population_sha256)

    def two_tests(self, **kw):
        a = self.make_test_session(**kw)
        b = self.make_test_session(env=self.env_b, annotation=self.annotation_b, **kw)
        return dict(human_test_1=a, human_test_2=b), dict(human_test_1=self.pin(a[0]), human_test_2=self.pin(b[0]))

    def test_registered_human_family_lives_in_the_outer_assembler(self):
        tests, pins = self.two_tests()
        report = scoring.registered_report('human', tests, test_pins=pins)
        self.assertEqual(report['family_size'], 8)
        self.assertEqual((report['replicates'], report['seed'], report['alpha']), (2000, 0, .10))
        self.assertFalse(report['registered'])       # synthetic sessions, no hold-out loader: structure only
        self.assertEqual(report['status'], 'STRUCTURAL-ONLY')
        self.assertIn('no hold-out test loader: sessions are validation-only', report['structural_only_reasons'])
        self.assertTrue(all('holm_adjusted' in x and 'secondary_deployed_incumbent' in x for x in report['contrasts']))
        self.assertEqual(sorted({x['contrast'] for x in report['contrasts']}),
                         sorted(f'{a} - {scoring.HUMAN_CONTROL}' for a in scoring.HUMAN_ARMS))
        with self.assertRaises(ValueError):          # one test is not the family
            scoring.registered_report('human', dict(list(tests.items())[:1]), test_pins=dict(list(pins.items())[:1]))
        wrong = self.make_test_session(env=self.env_b, annotation=self.annotation_b, mode='1500_plus')
        with self.assertRaises(ValueError):          # arms not in the unknown served mode
            scoring.registered_report('human', dict(tests, human_test_2=wrong), test_pins=dict(pins, human_test_2=self.pin(wrong[0])))

    def test_an_insufficient_contrast_counts_with_p_one_and_is_never_significant(self):
        """PREREG 11:49 entry, item 11 (19:33 UTC): no adjusted p-value, Holm at the registered size with p = 1."""
        tests, pins = self.two_tests()
        real = scoring._paired

        def thin(st, bounds, candidate, reference, **kw):
            out = real(st, bounds, candidate, reference, **kw)
            if candidate == 'FP-v5' and reference == scoring.HUMAN_CONTROL and st['dataset_sha256'] == pins['human_test_1']['dataset_sha256']:
                out['primary'] = dict(out['primary'], p_improvement=.001,      # a small p, which must not be used
                                      support=dict(out['primary']['support'], sufficient=False))
            return out
        with mock.patch.object(scoring, '_paired', thin), mock.patch.object(metrics, 'holm', wraps=metrics.holm) as holm:
            report = scoring.registered_report('human', tests, test_pins=pins)
        fed = list(holm.call_args.args[0])
        self.assertEqual(len(fed), 8)                               # the family never shrinks
        self.assertEqual(fed[[x['insufficient'] for x in report['contrasts']].index(True)], 1.)
        self.assertEqual(report['family_size'], 8)
        flagged = [x for x in report['contrasts'] if x['insufficient']]
        self.assertEqual(len(flagged), 1)
        self.assertEqual((flagged[0]['holm_adjusted'], flagged[0]['holm_rejected'], flagged[0]['holm_input_p']),
                         (None, False, 1.))
        self.assertIn('insufficient', flagged[0]['flag'])
        inputs = [x['holm_input_p'] for x in report['contrasts']]
        expected = metrics.holm(inputs, alpha=.10)['adjusted']
        for x, adjusted in zip(report['contrasts'], expected):
            if not x['insufficient']:
                self.assertEqual(x['holm_adjusted'], adjusted)     # every other p adjusted at the full size 8
        self.assertTrue(all('served_tolerance' in v and 'incumbent_alone' in v for v in report['sessions'].values()))

    def skipped_session(self, env, annotation, skips, *, origin='human', mode='unknown'):
        """A family session whose participants declare ``skips`` ({name: row filter over eligible rows})."""
        probe = self.open([coverage('probe', mode=mode)], env=env, annotation=annotation, origin=origin)
        r = probe.rows(); elig = [int(i) for i in r['primary']]
        names = list(scoring.HUMAN_ARMS) + ([scoring.HUMAN_CONTROL, scoring.DEPLOYED_INCUMBENT] if origin == 'human'
                                            else [scoring.FP_REFERENCE])
        parts = [coverage(n, mode=mode, skips=[(r['row_id'][i].tobytes().hex(), 'not_reconstructed')
                                               for i in elig if skips.get(n, lambda i, r: False)(i, r)])
                 for n in names]
        session = self.open(parts, env=env, annotation=annotation, origin=origin)
        return session, {p['name']: self.produce(session, p['name']) for p in session.participants()}

    def test_an_undefined_bootstrap_takes_its_holm_slot_in_the_human_family(self):
        """Fewer than two clusters, or no rows: a counted insufficient entry, p = 1 into Holm at size 8."""
        def one_replay(i, r):
            first = r['game'][r['primary'][0]]
            return r['game'][i] != first
        skips = {'FP-v5': one_replay, 'H-v5': lambda i, r: True}
        a = self.skipped_session(None, None, skips)
        b = self.skipped_session(self.env_b, self.annotation_b, skips)
        try:
            report = scoring.registered_report('human', dict(human_test_1=a, human_test_2=b),
                                               test_pins=dict(human_test_1=self.pin(a[0]), human_test_2=self.pin(b[0])))
        except ValueError as error:
            self.fail(f'an undefined contrast aborted the family: {error}')
        self.assertEqual(report['family_size'], 8)
        by = {(x['test'], x['contrast'].split(' - ')[0]): x for x in report['contrasts']}
        for test in ('human_test_1', 'human_test_2'):
            for arm, reason in (('FP-v5', 'fewer than two clusters'), ('H-v5', 'empty contrast rows')):
                x = by[(test, arm)]
                self.assertTrue(x['insufficient'] and x['primary']['undefined'])
                self.assertEqual(x['primary']['reason'], reason)
                self.assertEqual((x['primary']['ci90'], x['primary']['p_improvement'], x['holm_adjusted'],
                                  x['holm_rejected'], x['holm_input_p']), (None, None, None, False, 1.))
            self.assertIsNotNone(by[(test, 'U-v5')]['primary']['ci90'])        # the rest of the family is kept
        with self.assertRaises(ValueError):                                     # the bootstrap's own refusal stays
            metrics.paired_cluster_difference(np.zeros((2, 9)) + np.log(1 / 9), np.zeros((2, 9)) + np.log(1 / 9),
                                              np.zeros(2, np.int64), left_rows=np.zeros((2, 32), np.uint8) + np.arange(2)[:, None].astype(np.uint8),
                                              right_rows=np.zeros((2, 32), np.uint8) + np.arange(2)[:, None].astype(np.uint8),
                                              clusters=np.array(['c', 'c']))

    def test_an_undefined_bootstrap_takes_its_holm_slot_in_the_foul_play_family(self):
        """The validation store holds one Foul Play deal: every contrast has one cluster; one arm has no rows."""
        session, bounds = self.skipped_session(None, fp_annotation(self.dataset), {'U-v5': lambda i, r: True},
                                               origin='fp', mode='foulplay')
        try:
            report = scoring.registered_report('fp', dict(fp_test=(session, bounds)),
                                               test_pins=dict(fp_test=self.pin(session)))
        except ValueError as error:
            self.fail(f'an undefined contrast aborted the family: {error}')
        self.assertEqual(report['family_size'], 4)
        reasons = {x['contrast'].split(' - ')[0]: x['primary']['reason'] for x in report['contrasts']}
        self.assertEqual(reasons['U-v5'], 'empty contrast rows')
        self.assertTrue(all(reasons[a] == 'fewer than two clusters' for a in scoring.HUMAN_ARMS if a != 'U-v5'))
        self.assertTrue(all(x['holm_adjusted'] is None and x['holm_rejected'] is False and x['holm_input_p'] == 1.
                            for x in report['contrasts']))

    def test_the_same_population_twice_is_refused(self):
        """Reviewer trigger (finding 2): one validation session under two keys."""
        a = self.make_test_session()
        again = self.make_test_session()
        with self.assertRaises(ValueError) as caught:
            scoring.registered_report('human', dict(human_test_1=a, human_test_2=again),
                                      test_pins=dict(human_test_1=self.pin(a[0]), human_test_2=self.pin(again[0])))
        self.assertIn('twice', str(caught.exception))
        tests, pins = self.two_tests()
        with self.assertRaises(ValueError):          # a session that is not its pinned test
            scoring.registered_report('human', tests, test_pins=dict(pins, human_test_2=pins['human_test_1']))
        with self.assertRaises(ValueError):          # no pins
            scoring.registered_report('human', tests, test_pins={})

    def test_the_participant_set_is_exact_and_identical_across_tests(self):
        """Reviewer triggers (finding 2): extra participants, different candidates across tests."""
        tests, pins = self.two_tests()
        extra = self.make_test_session(env=self.env_b, annotation=self.annotation_b, extra=('Z-v5',))
        with self.assertRaises(ValueError):          # an extra participant changing common coverage
            scoring.registered_report('human', dict(tests, human_test_2=extra), test_pins=dict(pins, human_test_2=self.pin(extra[0])))
        session = self.open([coverage(a, model_sha256=hashlib.sha256(b'other ' + a.encode()).hexdigest())
                             for a in scoring.HUMAN_ARMS] + [coverage(scoring.HUMAN_CONTROL), coverage(scoring.DEPLOYED_INCUMBENT)],
                            env=self.env_b, annotation=self.annotation_b)
        other = (session, {p['name']: self.produce(session, p['name']) for p in session.participants()})
        with self.assertRaises(ValueError) as caught:  # different candidate models across tests
            scoring.registered_report('human', dict(tests, human_test_2=other), test_pins=dict(pins, human_test_2=self.pin(session)))
        self.assertIn('differ across', str(caught.exception))

    def test_each_role_comes_only_from_its_own_kind_and_producer(self):
        """Reviewer trigger (finding 2): a v5 export NAMED matched-control is refused."""
        def session_with(env, annotation):
            served = FakeServed('unknown', arm=scoring.HUMAN_CONTROL)
            parts = ([coverage(a) for a in scoring.HUMAN_ARMS]
                     + [coverage(scoring.HUMAN_CONTROL, kind='v5-export', model_sha256=served.sha256),
                        coverage(scoring.DEPLOYED_INCUMBENT)])
            session = self.open(parts, env=env, annotation=annotation)
            bounds = {p['name']: self.produce(session, p['name']) for p in session.participants()
                      if p['name'] != scoring.HUMAN_CONTROL}
            bounds[scoring.HUMAN_CONTROL] = self.produce(session, scoring.HUMAN_CONTROL, served=served)
            return session, bounds
        a = session_with(None, None); b = session_with(self.env_b, self.annotation_b)
        with self.assertRaises(ValueError) as caught:
            scoring.registered_report('human', dict(human_test_1=a, human_test_2=b),
                                      test_pins=dict(human_test_1=self.pin(a[0]), human_test_2=self.pin(b[0])))
        self.assertIn('matched-control participant', str(caught.exception))
        self.assertEqual(scoring.REFERENCE_KIND['fp'], None)     # no Foul Play reference producer: fails closed

    def test_reference_and_incumbent_must_be_in_the_registered_served_mode(self):
        """Residual (review item 6): a known-band reference beside generic arms."""
        def with_mode(env, annotation, who):
            parts = ([coverage(a) for a in scoring.HUMAN_ARMS]
                     + [coverage(scoring.HUMAN_CONTROL, mode='1500_plus' if who == 'control' else 'unknown'),
                        coverage(scoring.DEPLOYED_INCUMBENT, mode='1500_plus' if who == 'incumbent' else 'unknown')])
            session = self.open(parts, env=env, annotation=annotation)
            return session, {p['name']: self.produce(session, p['name']) for p in session.participants()}
        for who in ('control', 'incumbent'):
            a = with_mode(None, None, who); b = with_mode(self.env_b, self.annotation_b, who)
            with self.assertRaises(ValueError) as caught:
                scoring.registered_report('human', dict(human_test_1=a, human_test_2=b),
                                          test_pins=dict(human_test_1=self.pin(a[0]), human_test_2=self.pin(b[0])))
            self.assertIn('registered served mode', str(caught.exception))

    def test_one_calibration_policy_and_pin_per_family(self):
        tests, pins = self.two_tests()
        a_session, a_bounds = tests['human_test_1']
        tset = scoring.fit_validation_temperatures(a_session, a_bounds)
        mixed = dict(tests, human_test_1=(a_session, a_bounds, tset, a_session.identity))
        with self.assertRaises(ValueError) as caught:          # calibrated beside uncalibrated
            scoring.registered_report('human', mixed, test_pins=pins)
        self.assertIn('calibration policy', str(caught.exception))
        b_session, b_bounds = tests['human_test_2']
        other = scoring.fit_validation_temperatures(b_session, b_bounds)
        with self.assertRaises(ValueError):                    # two different pins
            scoring.registered_report('human', dict(mixed, human_test_2=(b_session, b_bounds, other, b_session.identity)),
                                      test_pins=pins)
        report = scoring.registered_report('human', tests, test_pins=pins)
        self.assertEqual(report['calibration_policy'], ['uncalibrated', None])
        self.assertIn('never compared', report['calibration_note'])


if __name__ == '__main__':
    unittest.main()
