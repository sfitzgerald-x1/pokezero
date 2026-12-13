"""Registered scoring entrance for reply-model comparisons: one immutable scoring session.

The array helpers in ``v5_reply_metrics`` trust their caller. This module does
not. Its only checked entrance, :func:`open_session`, builds a
:class:`ScoringSession` that privately owns detached copies of everything a
comparison depends on, under one identity digest:

- the dataset, store and role, with the ordered row identities;
- the target and legal-mask columns and the other scored scalars;
- the resampling unit of every row, derived here: the canonical replay for
  humans, and the deal (battle seed, both seats and every collector replay
  together) for Foul Play;
- the Struggle-state annotation, and optionally the legacy-cache membership;
- every participant's manifest (name, model digest, served mode, producer
  kind) with its declared coverage: skips are declared row by row with a cause;
- the frozen cell plan with its per-cell memberships.

Every consumer (prediction binding, temperature fitting, scoring, the
registered report) rechecks that identity and sees only copies.

Chronology. Participants declare coverage before any prediction exists; the
session freezes the plan from coverage alone. Predictions are produced against
the session identity, which already commits to the plan, and are refused if
they name another session. The plan therefore cannot depend on prediction values.

Scope and rules (pre-registration, 09:10 UTC):
- Validation only. Any declaration with protected hold-out membership is
  refused before the store's snapshot is acquired. The hold-out loader is
  deferred.
- The eligible base is the scored origin's full labels outside the
  Struggle-state union, frozen with its cells before any coverage is read.
  Each contrast's rows, its 0.5% STOP denominator and its support are built
  from that base and the two sides' own declared coverage only (PREREG 11:49
  entry, item 11). Every table carries each participant's skips by cause.
- Temperatures: one frozen policy and pin per contrast family; calibration
  requires complete coverage of the family's frozen rows by every member.
- Genuine Foul Play scoring is disabled until its Struggle annotation is
  rebuilt from the pinned store's sealed request annotations and pinned (item 12).
- Registered predictions come only from the checked producer, which pairs each
  batch's row identities with the served export's outputs for that same batch.
  The array serializer is for synthetic sessions only.
- The registered Holm families, 2,000 replicates and seed 0 live in the outer
  report assembler; per-session paired values are diagnostic.

It never changes a stored row, the fitting population or the trainer's objective.
"""
from __future__ import annotations

import collections
import functools
import hashlib
import io
import json
import re
import sys

import numpy as np

from . import v5_reply_contract as c, v5_reply_metrics as m, v5_reply_struggle as s

SESSION_SCHEMA = 'pokezero.reply.scoring-session.v1'
COVERAGE_SCHEMA = 'pokezero.reply.coverage.v1'
PREDICTION_SCHEMA = 'pokezero.reply.predictions.v3'   # logits as float64: no lossy round trip
REPORT_SCHEMA = 'pokezero.reply.registered-report.v1'
ROLE = 'validation'
PURPOSES = ('registered', 'synthetic')
ORIGINS = ('human', 'fp')
KINDS = ('v5-export', 'legacy-incumbent', 'matched-control', 'synthetic')
PRODUCERS = ('served-export', 'legacy-incumbent-cache', 'matched-control-population', 'synthetic-callable',
             'array-serializer')
SECONDARY_KINDS = ('legacy-incumbent',)   # scored on its own rows; never shrinks the primary intersection
LABEL_OUTSIDE = 'label_outside_incumbent_served_mask'
STOP_FRACTION = .005
MASK_CAUSES = ('agree', 'corrected_move_availability', 'trapping_evidence', 'struggle_state_representation', 'other')
CHECKED_PRODUCER = {'v5-export': 'served-export', 'legacy-incumbent': 'legacy-incumbent-cache',
                    'matched-control': 'matched-control-population'}   # the only producer registered sessions accept
TYPES = ('unknown', 'unrated', 'below_1200', '1200_1499', '1500_plus', 'foulplay')   # v5_reply_model.TYPES
NAME = re.compile('[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}')
RESERVED_NAMES = ('uniform_legal',)       # the session's own reference row; never a declared participant
CAUSE = re.compile('[a-z][a-z0-9_]{0,63}')
MAX_ROWS = 4_000_000
MAX_BYTES = 512 * 1024 * 1024
CHUNK = 4096
DEGRADATION_NATS = .005
SWITCH_FLAG_PP = 2.
REGISTERED_REPLICATES = 2000
REGISTERED_SEED = 0
HOLM_ALPHA = .10
HUMAN_ARMS = ('FP-v5', 'H-v5', 'U-v5', 'U6-v5')
HUMAN_CONTROL = 'matched-control'
CONTROL_FRESH_ORDER = 'matched-control-fresh-order'   # the validation-only bench-order sensitivity participant
DEPLOYED_INCUMBENT = 'deployed-incumbent'
FP_REFERENCE = 'incumbent-fp'
RESAMPLING_UNITS = dict(
    human='canonical replay (both seats together)',
    fp='deal: battle seed with both seats and every collector replay together')
SCALARS = ('row_id', 'label', 'legal_action_mask', 'censor', 'forced', 'locked', 'rating', 'turn', 'opponent_type',
           'game', 'imputation', 'seat', 'decision', 'kind')
_TOKEN = object()


class ScoringError(ValueError):
    """Unverified, misaligned or unregistered scoring input."""


def require(ok, message):
    if not ok:
        raise ScoringError(message)


def entrance(fn):
    @functools.wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ScoringError:
            raise
        except (c.DatasetError, s.AnnotationError, m.MetricError) as error:
            raise ScoringError(f'{fn.__name__}: {error}') from error
        except ValueError as error:
            reply = sys.modules.get(__package__ + '.v5_reply_model')     # track 1's checks (require_build_head, ...)
            if reply is not None and isinstance(error, reply.ReplyError):
                raise ScoringError(f'{fn.__name__}: {error}') from error
            raise ScoringError(f'invalid scoring input: {fn.__name__}: {type(error).__name__}') from error
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
            raise ScoringError(f'invalid scoring input: {fn.__name__}: {type(error).__name__}') from error
    return checked


def _sha_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(c.canonical([a.dtype.str, list(a.shape)])); h.update(a.tobytes())
    return h.hexdigest()


def _frozen(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# ---- resampling units --------------------------------------------------------------------------------------------

def _deal_keys(declared, *, cluster_fallback=False):
    """Resampling unit of every declared game.

    Human games resample by canonical replay. Archive games resample by deal:
    the battle seed, which B already forbids in two declared clusters. A
    declared cluster spanning several battle seeds is refused while
    ``cluster_fallback`` is off (the active guard; the frozen full declaration
    has none). With it on, such a cluster resamples as one coarser unit.
    """
    unit_of_cluster = {}
    for cluster in declared['clusters']:
        battles = sorted({int(pair[0]) for pair in cluster['seeds']})
        if len(battles) == 1:
            unit_of_cluster[cluster['id']] = 'deal:%d' % battles[0]
        else:
            require(cluster_fallback, 'declared seed cluster spans several battle seeds; registered deal unit differs')
            unit_of_cluster[cluster['id']] = 'cluster:' + cluster['id']
    keys = {}
    for game in declared['games']:
        if game['origin'] == 'fp':
            unit = unit_of_cluster.get(game['split_group'])
            require(unit is not None, 'archive game outside the declared clusters')
            if unit.startswith('deal:'):
                require(int(game['seed'][0]) == int(unit[5:]), 'archive game seed differs from its deal')
            keys[game['ordinal']] = unit
        else:
            require(game['split_group'] == game['game_id'], 'human pairing unit must be the canonical replay')
            keys[game['ordinal']] = 'replay:' + game['game_id']
    return keys


# ---- the BUILD head (Captain's two-head ruling, 15:09 UTC) --------------------------------------------------------

BUILD_HEAD_KEYS = ('build_pin_sha256', 'purpose', 'build_commit', 'build_source_archive_sha256', 'closure_table_sha256')


def _require_build_head(binding, *, build_pin, build_pin_sha256, purpose):
    """Track 1's ``v5_reply_train.require_build_head`` before any snapshot. A registered session refuses a
    diagnostic-purpose pin."""
    from . import v5_reply_train as fit
    head = fit.require_build_head(binding, build_pin=build_pin, build_pin_sha256=build_pin_sha256)
    require(type(head) is dict and set(head) == set(BUILD_HEAD_KEYS) and head['build_pin_sha256'] == build_pin_sha256,
            'build-head check returned an unexpected record')
    if purpose == 'registered':
        require(head['purpose'] == 'registered', 'a registered session refuses a diagnostic-purpose BUILD pin')
    return dict(head)


def _registered_build_pin_sha256(pins_file, pins_file_sha256):
    from . import v5_reply_train as fit
    return fit.registered_build_pin_sha256(pins_file, pins_file_sha256)


def _selected_state(out, *, generation_sha256, mode):
    """Track 1's ``v5_reply_train.selected_state``: the verified generation must have been fitted in ``mode``."""
    from . import v5_reply_train as fit
    return fit.selected_state(out, generation_sha256=generation_sha256, mode=mode)


FIT_HEAD_KEYS = ('commit', 'source_archive_sha256')


def _archive_commit(raw):
    """The commit a source archive records itself: ``git archive`` of a commit writes its id in the pax global
    header (``comment``). None when the archive records none."""
    import tarfile
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
            archive.next()
            commit = archive.pax_headers.get('comment')
    except (tarfile.TarError, OSError, EOFError):
        return None
    return commit if type(commit) is str and re.fullmatch('[0-9a-f]{40}', commit) else None


def _fit_head(value, source_archive, purpose):
    """The FIT head as a checked value. ``source_archive`` is ``(path, sha256)`` of the code that fits and scores;
    ``v5_reply_worker.SourceArchive`` verifies the archive's bytes, every member against the executing tree and
    every imported project module. A registered session requires it; the caller's ``{commit,
    source_archive_sha256}`` must name the verified archive, and its commit must be the one the archive records
    itself (the pax ``comment`` of ``git archive``). A synthetic session may record an unverified head."""
    if value is None and source_archive is None and purpose != 'registered':
        return None
    require(type(value) is dict and set(value) == set(FIT_HEAD_KEYS) and type(value['commit']) is str
            and re.fullmatch('[0-9a-f]{40}', value['commit']) is not None, 'FIT head: its commit and source archive')
    c.digest(value['source_archive_sha256'])
    verified = False
    if source_archive is not None:
        require(type(source_archive) in (tuple, list) and len(source_archive) == 2, 'FIT source archive is (path, sha256)')
        from . import v5_reply_worker as worker
        archive = worker.SourceArchive(source_archive[0], c.digest(source_archive[1]))
        require(archive.sha256 == value['source_archive_sha256'], 'the FIT head names another source archive than the verified one')
        raw = c.pinned_bytes(source_archive[0], limit=worker.MAX_SOURCE_ARCHIVE, expected=archive.sha256)
        require(_archive_commit(raw) == value['commit'],
                'the FIT head claims another commit than the one its verified source archive records')
        verified = True
    require(verified or purpose != 'registered', 'a registered session verifies its FIT source archive')
    return dict(commit=value['commit'], source_archive_sha256=value['source_archive_sha256'], verified=verified)


# ---- coverage declarations --------------------------------------------------------------------------------------

def coverage_declaration(*, name, model_sha256, mode, kind, skips=()):
    """A participant's manifest and declared skips, made before any prediction exists."""
    require(type(name) is str and NAME.fullmatch(name) is not None, 'participant name required')
    require(name not in RESERVED_NAMES, 'participant name is reserved: ' + name)
    c.digest(model_sha256)
    require(mode in TYPES and kind in KINDS, 'served mode and participant kind required')
    rows = []
    for item in skips:
        require(type(item) in (list, tuple) and len(item) == 2, 'skip is a row identity and a cause')
        rid, cause = item
        require(type(rid) is str and re.fullmatch('[0-9a-f]{64}', rid) is not None, 'skip row identity required')
        require(type(cause) is str and CAUSE.fullmatch(cause) is not None, 'skip cause must be a lowercase identifier')
        rows.append([rid, cause])
    rows.sort()
    require(len({r[0] for r in rows}) == len(rows), 'duplicate skip')
    return c.canonical(dict(schema=COVERAGE_SCHEMA, name=name, model_sha256=model_sha256, mode=mode, kind=kind,
                            skips=rows))


def _read_coverage(raw, sha256):
    require(type(raw) is bytes and len(raw) <= MAX_BYTES and hashlib.sha256(raw).hexdigest() == c.digest(sha256),
            'coverage declaration digest differs from its pin')
    doc = c.document(raw, max_bytes=c.MAX_INVENTORY)
    c.keys(doc, ('schema', 'name', 'model_sha256', 'mode', 'kind', 'skips'))
    require(doc['schema'] == COVERAGE_SCHEMA, 'coverage schema differs')
    require(coverage_declaration(name=doc['name'], model_sha256=doc['model_sha256'], mode=doc['mode'],
                                 kind=doc['kind'], skips=doc['skips']) == raw, 'non-canonical coverage declaration')
    return doc


# ---- the session ------------------------------------------------------------------------------------------------

class ScoringSession:
    """Immutable verified scoring state; only :func:`open_session` constructs it."""
    __slots__ = ('_state', '_identity', '_token')

    def __setattr__(self, *_):
        raise AttributeError('scoring sessions are immutable')

    @property
    def identity(self): return self._identity
    @property
    def purpose(self): return self._state['purpose']
    @property
    def origin(self): return self._state['origin']
    @property
    def role(self): return ROLE
    @property
    def empty(self): return not len(self._state['primary'])
    @property
    def population_sha256(self):
        """Digest of the scored rows (the scored origin's row identities in session order): a test pin."""
        return self._state['population_sha256']
    @property
    def dataset_sha256(self): return self._state['dataset_sha256']
    @property
    def heads(self): return c.document(c.canonical(self._state['heads']))
    @property
    def store_sha256(self): return self._state['store_sha256']

    def participants(self):
        return [dict(_manifest(p), skips=dict(p['skip_counts'])) for p in self._state['participants']]

    def rows(self):
        """Copies of the scored scalars, the resampling units and the masks."""
        st = self._state
        out = {k: np.array(v) for k, v in st['columns'].items()}
        out.update(unit=np.array(st['unit']), origin=np.array(st['origin_rows']), union=np.array(st['union']),
                   primary=np.array(st['primary']))
        return out

    def plan(self):
        return [dict(c.document(c.canonical({k: v for k, v in cell.items() if k != 'index'})),
                     index=np.array(cell['index'])) for cell in self._state['cells']]

    def census(self):
        return c.document(c.canonical(self._state['census']))


def _session_identity(st):
    cols = st['columns']
    doc = dict(schema=SESSION_SCHEMA, purpose=st['purpose'], origin=st['origin'], role=ROLE,
               dataset_sha256=st['dataset_sha256'], store_sha256=st['store_sha256'],
               binding_sha256=c.sha(st['binding']), directory=st['directory'], heads=st['heads'],
               declared_sha256=hashlib.sha256(st['declared_raw']).hexdigest(),
               expected_target=st['expected_target'],
               qualification_sha256=None if st['qualification'] is None else hashlib.sha256(st['qualification']).hexdigest(),
               scope=_sha_arrays(st['scope']), full=_sha_arrays(st['full']), eligible=_sha_arrays(st['eligible']),
               population_sha256=st['population_sha256'],
               columns={k: _sha_arrays(cols[k]) for k in sorted(cols)},
               unit=hashlib.sha256('\n'.join(st['unit'].tolist()).encode()).hexdigest(),
               origin_rows=hashlib.sha256('\n'.join(st['origin_rows'].tolist()).encode()).hexdigest(),
               annotation_sha256=st['annotation'].sha256, union=_sha_arrays(st['union']),
               legacy_sha256=st['legacy']['sha256'] if st['legacy'] else None,
               incumbent_binding=st['incumbent_binding'],
               participants=[dict({k: v for k, v in p.items() if k not in ('skip_rows', 'skip_causes')},
                                  skip_rows=_sha_arrays(p['skip_rows']),
                                  skip_causes=sorted([int(i), cc] for i, cc in p['skip_causes'].items()))
                             for p in st['participants']],
               primary=_sha_arrays(st['primary']),
               cells=[dict({k: v for k, v in cell.items() if k != 'index'}, index=_sha_arrays(cell['index']))
                      for cell in st['cells']],
               census=st['census'])
    return hashlib.sha256(c.canonical(doc)).hexdigest()


def _check(session):
    require(isinstance(session, ScoringSession) and getattr(session, '_token', None) is _TOKEN,
            'a scoring session opened through the checked entrance is required')
    require(_session_identity(session._state) == session._identity, 'scoring session state differs from its identity')
    return session._state


def _read_scalars(directory, *, store_sha256, dataset_sha256, expected_binding, expected_target, qualification):
    """Refuse protected hold-out membership before B's snapshot, then read the validation scalars."""
    from . import v5_reply_data as data, v5_reply_store as store
    from pathlib import Path
    directory = Path(directory)
    record = c.document(c.pinned_bytes(directory/'store.json', limit=4096, expected=store_sha256))
    require(record.get('dataset_sha256') == dataset_sha256, 'store dataset binding differs')
    dataset = data.load_dataset(directory/'dataset.json', expected_sha256=dataset_sha256,
                                expected_binding=expected_binding)
    s.refuse_protected(dataset)        # before any snapshot acquisition
    source = store.load_store(directory, store_sha256=store_sha256, dataset_sha256=dataset_sha256,
                              expected_binding=expected_binding, purpose='inspect',
                              expected_target=expected_target, qualification=qualification)
    try:
        n = source.count(ROLE)
        require(0 < n <= MAX_ROWS, 'nonempty bounded validation role required')
        parts = {k: [] for k in SCALARS}
        for lo in range(0, n, CHUNK):
            batch = source.batch(ROLE, np.arange(lo, min(n, lo + CHUNK)))
            for k in SCALARS:
                parts[k].append(np.array(batch[k]))
        columns = {k: np.concatenate(v) for k, v in parts.items()}
        declared = source.dataset._declared
        # each validation record's verified status (B's verifier: a refused record has no rows and a cause)
        statuses = tuple((int(r['ordinal']), r['status'], int(r['rows'])) for r in source.records if r['split'] == ROLE)
    finally:
        source.close()
    return dataset, declared, columns, statuses


@entrance
def open_session(directory, *, store_sha256, dataset_sha256, expected_binding, annotation, participants,
                 purpose='registered', origin='human', legacy=None, expected_target=None, qualification=None,
                 build_pin=None, build_pin_sha256=None, registered_pins=None, registered_pins_sha256=None, fit_head=None,
                 fit_source_archive=None, incumbent_keymap=None):
    """The checked entrance: verified rows, units, annotation, coverage and the frozen cell plan.

    Two heads (Captain's ruling, 15:09 UTC). BUILD: ``build_pin`` (bytes, at most 4 KiB) with its digest is
    checked by ``v5_reply_train.require_build_head`` BEFORE
    the store snapshot is taken: the store's binding must name the pinned build source archive. A registered session refuses a
    diagnostic-purpose pin, and resolves its expected pin digest ONLY from the Captain's registered pins file
    (``registered_pins`` with ``registered_pins_sha256``, read once by ``v5_reply_train.registered_build_pin_sha256``):
    a caller digest may only repeat it. A synthetic session that passes a pins file is refused. FIT: ``fit_head``
    ``{commit, source_archive_sha256}`` names the code that fits and scores; ``fit_source_archive`` ``(path,
    sha256)`` is verified against the executing tree (:func:`_fit_head`). Both heads are required (FIT verified)
    for registered sessions, recorded when present for synthetic ones, and enter the session identity and every
    report with the closure-table digest. Producers check each fitted model's own BUILD and FIT identities
    against these heads.

    Binding (rule f): ``expected_binding`` and ``expected_target`` are copied once, before any check, and only the
    copies are used; the LOADED declaration's binding must equal the copy and name the BUILD head's archive.
    ``qualification`` is raw evidence bytes, kept as bytes; the identity holds their digest.

    Deployed incumbent (PREREG 11:49 entry, item 10): ``incumbent_keymap`` ``(raw, sha256)`` binds the incumbent's
    key map, and through its header the checked cache snapshot and the request-evidence digest, into the session
    before any prediction; the incumbent's declared coverage must be exactly the key map's. Required for a
    registered session with an incumbent, whose key map must come from the frozen route.

    Genuine Foul Play scoring is disabled (PREREG 11:49 entry, item 12) until the Foul Play Struggle annotation is
    rebuilt from the pinned store's sealed request annotations (``struggle.read_sealed_fp``) and pinned: a registered
    Foul Play session is refused.

    Coverage (rule b, PREREG item 11): the session freezes the eligible base (full labels of the scored origin
    outside the Struggle-state union) and its cells. Coverage, the 0.5% STOP and support are then built per
    contrast from that base and each side's declared coverage; no participant's skips touch another contrast.

    ``annotation`` and each of ``participants`` (and optional ``legacy``) are
    ``(raw bytes, pinned sha256)`` pairs. ``participants`` are coverage
    declarations; no prediction is read here.
    """
    require(purpose in PURPOSES and origin in ORIGINS, 'explicit session purpose and scored origin required')
    require(not (purpose == 'registered' and origin == 'fp'),
            'genuine Foul Play scoring is disabled until the Foul Play Struggle annotation is rebuilt from the pinned '
            "store's sealed request annotations and pinned")
    # one detached snapshot of each caller value, before any check; only the snapshots are used from here on
    binding = c.document(c.canonical(expected_binding))
    target = None if expected_target is None else c.document(c.canonical(expected_target))
    require(qualification is None or type(qualification) is bytes, 'qualification evidence is raw bytes')
    qualification = None if qualification is None else bytes(qualification)
    del expected_binding, expected_target
    build = None
    if purpose == 'registered':
        require(registered_pins is not None and registered_pins_sha256 is not None,
                'a registered session takes its BUILD-pin digest from the Captain\'s registered pins file')
        authority = _registered_build_pin_sha256(registered_pins, registered_pins_sha256)
        require(build_pin_sha256 is None or build_pin_sha256 == authority,
                'the supplied build-pin digest is not the Captain\'s registered build pin')
        build_pin_sha256 = authority
    else:
        require(registered_pins is None and registered_pins_sha256 is None,
                'the registered pins file is for registered sessions only')
    if build_pin is not None or build_pin_sha256 is not None or purpose == 'registered':
        require(build_pin is not None and build_pin_sha256 is not None, 'registered sessions require the BUILD-head pin')
        build = _require_build_head(binding, build_pin=build_pin, build_pin_sha256=build_pin_sha256,
                                    purpose=purpose)
    fit = _fit_head(fit_head, fit_source_archive, purpose)
    dataset, declared, columns, statuses = _read_scalars(directory, store_sha256=store_sha256, dataset_sha256=dataset_sha256,
                                               expected_binding=binding, expected_target=target,
                                               qualification=qualification)
    require(c.canonical(declared['binding']) == c.canonical(binding), 'the loaded declaration binds another view')
    if build is not None:
        require(declared['binding']['source_archive_sha256'] == build['build_source_archive_sha256'],
                'the loaded declaration was built from another source archive than the BUILD head')
    n = len(columns['label'])
    require(len({r.tobytes() for r in columns['row_id']}) == n, 'duplicate roster row')
    for ordinal in np.unique(columns['game']):
        game = declared['games'][int(ordinal)]
        require(game['role'] == ROLE and game['imputations'] == 1, 'scored row from another role or reconstruction')
    require((columns['imputation'] == 0).all(), 'scoring requires one reconstruction per decision')
    keys = _deal_keys(declared)
    origin_rows = np.array([declared['games'][int(g)]['origin'] for g in columns['game']])
    unit = np.array([keys[int(g)] for g in columns['game']])
    scope = origin_rows == origin
    require(scope.any(), 'no rows of the scored origin')
    # annotation: complete on every scored row, and consistent with the stored rows
    raw, sha = annotation
    ann = s.load(raw, expected_sha256=sha, dataset_sha256=dataset_sha256, origin=origin)
    require(ann.registered or purpose == 'synthetic', 'registered sessions need a registered (prepared) annotation')
    require(not (ann.registered and origin == 'fp'), s.FP_DISABLED)
    games = sorted({int(g) for g in columns['game'][scope]})
    require(set(games) <= set(ann.header['games']), 'Struggle annotation does not cover every scored game')
    # the game census from the store's verified records, never inferred from a zero row count
    mine = [(o, st_, n_) for o, st_, n_ in statuses if declared['games'][o]['origin'] == origin]
    committed = dict(accepted_with_rows=sorted(o for o, st_, n_ in mine if st_ == 'accepted' and n_),
                     accepted_empty=sorted(o for o, st_, n_ in mine if st_ == 'accepted' and not n_),
                     refused=sorted(o for o, st_, n_ in mine if st_ == 'refused'))
    require(committed['accepted_with_rows'] == games, 'scored games differ from the accepted records with rows')
    if ann.header['evidence'].get('route') == s.SEALED_ROUTE:   # read from these very records: must agree exactly
        require(ann.header['evidence'].get('store_sha256') == store_sha256
                and ann.header['refused_ordinals'] == committed['refused']
                and ann.header['accepted_empty_ordinals'] == committed['accepted_empty'],
                "sealed annotation's game census differs from the store's verified records")
    avail, kind, union_scope = ann.lookup(columns['row_id'][scope])
    legal_moves = columns['legal_action_mask'][scope][:, :4].sum(-1)
    label = columns['label'][scope]; full_scope = columns['censor'][scope] == 0
    consistency = dict(
        admitted_unknown=int((avail == s.AVAILABILITY.index('unknown')).sum()),
        struggle_only_not_one_move_lane=int(((avail == s.AVAILABILITY.index('struggle_only')) & (legal_moves != 1)).sum()),
        switch_kind_with_move_label=int(((kind == s.LABEL_KINDS.index('switch')) & full_scope & (label < 4)).sum()),
        struggle_kind_with_switch_label=int(((kind == s.LABEL_KINDS.index('struggle')) & full_scope & (label >= 4)).sum()))
    require(not any(consistency.values()), f'annotation disagrees with the stored rows: {consistency}')
    union = np.zeros(n, bool); union[scope] = union_scope
    # participants: manifests and declared coverage
    require(type(participants) in (list, tuple) and participants, 'participant coverage declarations required')
    index = {r.tobytes(): i for i, r in enumerate(columns['row_id'])}
    parts, names = [], set()
    for raw_p, sha_p in participants:
        doc = _read_coverage(raw_p, sha_p)
        require(doc['name'] not in names, 'duplicate participant name')
        names.add(doc['name'])
        require(purpose == 'synthetic' or doc['kind'] != 'synthetic', 'synthetic participants only in synthetic sessions')
        skip_rows = np.zeros(n, bool); causes = collections.Counter(); cause_of = {}
        for rid, cause in doc['skips']:
            i = index.get(bytes.fromhex(rid))
            require(i is not None and scope[i], 'declared skip outside the scored roster')
            skip_rows[i] = True; causes[cause] += 1; cause_of[int(i)] = cause
        parts.append(dict(name=doc['name'], model_sha256=doc['model_sha256'], mode=doc['mode'], kind=doc['kind'],
                          secondary=doc['kind'] in SECONDARY_KINDS, coverage_sha256=sha_p, skip_counts=dict(sorted(causes.items())), skip_rows=_frozen(skip_rows),
                          skip_causes=cause_of))
    parts.sort(key=lambda p: p['name'])
    incumbent_binding = _bind_keymap(incumbent_keymap, parts, columns, scope, purpose, dataset_sha256, store_sha256)
    leg = None
    if legacy is not None:
        leg = s.load_legacy_membership(legacy[0], expected_sha256=legacy[1], dataset_sha256=dataset_sha256)
        require(set(games) <= set(leg['games']), 'legacy membership does not cover every scored game')
    full = m.decision_mask(dict(label=columns['label'], legal_action_mask=columns['legal_action_mask'],
                                censor=columns['censor']))
    # the eligible base: frozen before, and independent of, any participant's coverage
    eligible = scope & full & ~union
    primary = np.flatnonzero(eligible)
    cells, original = _freeze_cells(columns, unit, primary, origin)
    roster_ids = frozenset(index)
    census = dict(
        rows=dict(role=n, by_origin=dict(collections.Counter(origin_rows.tolist())), scope=int(scope.sum()),
                  scope_full_label=int((scope & full).sum()),
                  scope_partial=int((scope & np.isin(columns['censor'],
                                                     [c.CENSORS.index(k) for k in c.PARTIAL_CENSORS])).sum()),
                  union_full_label=int((scope & full & union).sum()),
                  eligible=int(len(primary)), eligible_units=int(len(np.unique(unit[primary]))) if len(primary) else 0,
                  coverage={p['name']: int((eligible & ~p['skip_rows']).sum()) for p in parts}),
        games=dict(scored=len(games), declared_validation_of_origin=sum(
            1 for g in declared['games'] if g['role'] == ROLE and g['origin'] == origin),
            committed_records=len(mine), accepted_with_rows=len(committed['accepted_with_rows']),
            accepted_empty=len(committed['accepted_empty']), refused=len(committed['refused'])),
        annotation=dict(sha256=ann.sha256, registered=ann.registered, refused_games=ann.header['refused_games'],
                        accepted_empty_games=ann.header['accepted_empty_games'],
                        union=ann.census(games, roster_ids=roster_ids, legacy=leg['ids'] if leg else None)),
        store_consistency=consistency, original_cell_counts=original, resampling_unit=RESAMPLING_UNITS[origin],
        empty_primary=not len(primary))
    st = dict(purpose=purpose, origin=origin, dataset_sha256=dataset_sha256, store_sha256=store_sha256,
              heads=dict(build=build, fit=fit),
              population_sha256=_sha_arrays(columns['row_id'][scope]),
              binding=binding, directory=str(directory),
              declared_raw=c.canonical(declared),
              expected_target=target, qualification=qualification,
              columns={k: _frozen(v) for k, v in columns.items()}, unit=_frozen(unit), origin_rows=_frozen(origin_rows),
              scope=_frozen(scope), full=_frozen(full), union=_frozen(union), eligible=_frozen(eligible),
              primary=_frozen(primary),
              annotation=ann, legacy=leg, participants=tuple(parts), cells=tuple(cells), census=census,
              incumbent_binding=incumbent_binding)
    session = object.__new__(ScoringSession)
    object.__setattr__(session, '_state', st)
    object.__setattr__(session, '_identity', _session_identity(st))
    object.__setattr__(session, '_token', _TOKEN)
    return session


def _bind_keymap(keymap, parts, columns, scope, purpose, dataset_sha256, store_sha256):
    secondary = [p for p in parts if p['secondary']]
    if keymap is None:
        require(not (purpose == 'registered' and secondary),
                'a registered session binds the incumbent key map before any prediction')
        return None
    require(len(secondary) == 1, 'a key map binds exactly one deployed incumbent participant')
    from . import v5_reply_legacy as lg
    raw, sha = keymap
    doc = lg.read_keymap(raw, expected_sha256=sha)
    head = doc['header']
    take = np.flatnonzero(scope)
    require(head['dataset_sha256'] == dataset_sha256 and head['store_sha256'] == store_sha256 and head['role'] == ROLE
            and head['rows'] == len(take) and head['scope_rows_sha256'] == lg._scalars_sha256(columns, take),
            'key map was built for another store or rows')
    require(purpose == 'synthetic' or head['evidence'] == 'frozen-route',
            'a registered session accepts only a key map whose request evidence came through the frozen route')
    inc = secondary[0]
    declared = {columns['row_id'][i].tobytes().hex(): cause for i, cause in inc['skip_causes'].items()}
    require(declared == doc['skips'] and set(doc['entries']) == {columns['row_id'][i].tobytes().hex() for i in take
                                                                  if not inc['skip_rows'][i]},
            'the incumbent\'s declared coverage differs from the key map')
    return dict(keymap_sha256=c.digest(sha), inventory_sha256=head['inventory_sha256'],
                requests_sha256=head['requests_sha256'], evidence=head['evidence'], participant=inc['name'])


def _freeze_cells(columns, unit, take, origin):
    """Registered support cells on the primary rows (rating-by-turn: turn merge inside each rating cell)."""
    groups = unit[take]
    turn = {k: v[take] for k, v in m.turn_buckets(columns['turn']).items()}
    band = {k: v[take] for k, v in m.rating_bands(columns['rating']).items()}
    turn_label = np.full(len(take), '', object); band_label = np.full(len(take), '', object)
    for k, v in turn.items(): turn_label[v] = k
    for k, v in band.items(): band_label[v] = k
    cells, original = [], {}

    def add(kind, labels, mask):
        rows = int(mask.sum()); clusters = int(len(np.unique(groups[mask]))) if rows else 0
        cells.append(dict(kind=kind, labels=list(labels), index=_frozen(take[mask]), rows=rows, clusters=clusters,
                          sufficient=rows >= m.MIN_ROWS and clusters >= m.MIN_CLUSTERS))
    if not len(take):
        return cells, original
    legal = columns['legal_action_mask'][take]; forced = columns['forced'][take]
    add('all', ['all'], np.ones(len(take), bool))
    add('contested', ['contested'], legal.sum(-1) > 1)
    add('forced_switch', ['forced_switch'], forced)
    add('ordinary', ['ordinary'], ~forced & ~columns['locked'][take])
    merged_turn = m.supported_adjacent_cells(turn_label, groups, list(m.TURN_BUCKETS))
    original['turn'] = merged_turn['original']
    for cell in merged_turn['cells']:
        add('turn', cell['labels'], np.isin(turn_label, cell['labels']))
    if origin != 'human':
        return cells, original        # rating bands are a human stratum
    rated = [k for k in m.RATING_BANDS if k != 'unrated']
    rated_mask = np.isin(band_label, rated)
    merged_band = m.supported_adjacent_cells(band_label[rated_mask], groups[rated_mask], rated)
    original['rating'] = dict(merged_band['original'], unrated=dict(
        rows=int((band_label == 'unrated').sum()), clusters=int(len(np.unique(groups[band_label == 'unrated'])))))
    rating_cells = [cell['labels'] for cell in merged_band['cells']] + [['unrated']]
    for labels in rating_cells:
        add('rating', labels, np.isin(band_label, labels))
    original['rating_by_turn'] = {}
    for labels in rating_cells:
        inside = np.isin(band_label, labels)
        merged = m.supported_adjacent_cells(turn_label[inside], groups[inside], list(m.TURN_BUCKETS))
        original['rating_by_turn']['+'.join(labels)] = merged['original']
        for cell in merged['cells']:
            add('rating_by_turn', ['+'.join(labels)] + ['turn:' + t for t in cell['labels']],
                inside & np.isin(turn_label, cell['labels']))
    return cells, original


def _declared(st):
    """A copy of the verified declaration the session was opened on."""
    return c.document(st['declared_raw'], max_string=1 << 20, max_bytes=c.MAX_INVENTORY)


def _participant(st, name):
    for p in st['participants']:
        if p['name'] == name:
            return p
    raise ScoringError('participant not declared in this session: ' + str(name))


# ---- predictions ------------------------------------------------------------------------------------------------

def _pack_predictions(header, row_id, logits, served=None):
    """``served``: the incumbent producer's per-row served legal mask and mask-difference cause code."""
    buffer = io.BytesIO()
    extra = {} if served is None else dict(legal=np.ascontiguousarray(served[0], bool),
                                            mask_cause=np.ascontiguousarray(served[1], np.int8))
    np.savez(buffer, header=np.frombuffer(c.canonical(header), np.uint8), row_id=np.ascontiguousarray(row_id, np.uint8),
             logits=np.ascontiguousarray(logits, np.float64), **extra)
    return buffer.getvalue()


def _manifest(p):
    return dict(name=p['name'], model_sha256=p['model_sha256'], mode=p['mode'], kind=p['kind'],
                coverage_sha256=p['coverage_sha256'])


@entrance
def produce_predictions(session, *, participant, served=None, forward=None, batch_size=512, fit_run=None):
    """The checked producer: each batch's row identities with the model output for that same batch.

    A ``v5-export`` participant is served through ``served`` (a loaded served
    reply): its export receipt must carry the participant's served mode, and its
    export digest is the participant's model digest. A ``synthetic``
    participant passes a ``forward`` callable and is accepted only by synthetic
    sessions. The store is re-read through the same validation-only route and
    must reproduce the session's verified scalars exactly.
    """
    st = _check(session)
    p = _participant(st, participant)
    require(type(batch_size) is int and 1 <= batch_size <= 4096, 'bounded batch size required')
    if p['kind'] == 'v5-export':
        require(served is not None and forward is None and getattr(served, 'kind', None) == 'v5-reply',
                'a v5-export participant is produced from its served export')
        receipt = served.receipt
        export = dict(export_sha256=c.sha(receipt), archive_sha256=receipt['archive_sha256'], arm=receipt['arm'],
                      opponent_type=receipt['opponent_type'], purpose=receipt['purpose'], fit_mode=receipt['mode'],
                      device=_served_device())
        if st['purpose'] == 'registered':
            # the fit mode is read from the verified generation the export names, never trusted from the receipt
            require(fit_run is not None, 'a registered v5 participant needs its fit run for the mode check')
            document, _selected, _predictions = _selected_state(fit_run, generation_sha256=receipt['generation_sha256'],
                                                                mode='registered')
            signature = document['signature']
            require(signature['arm']['name'] == p['name'], 'the verified fit is another arm')
            # the fit's own BUILD and FIT identities, from the verified generation, against the session's heads
            require(c.canonical(signature.get('build')) == c.canonical(st['heads']['build']),
                    'the verified fit was built on another BUILD head than the session\'s')
            require(type(signature.get('worker')) is dict
                    and signature['worker'].get('source_archive_sha256') == st['heads']['fit']['source_archive_sha256'],
                    'the verified fit ran from another FIT source archive than the session\'s')
            export['generation_sha256'] = receipt['generation_sha256']
        _check_export(st, p, 'served-export', export)
        producer, run = 'served-export', served.policy_logits
    elif p['kind'] == 'synthetic':
        require(callable(forward) and served is None, 'a synthetic participant is produced from a forward callable')
        producer, run, export = 'synthetic-callable', forward, dict(SYNTHETIC_EXPORT)
    else:
        raise ScoringError('legacy participants are produced by v5_reply_legacy.produce_incumbent / produce_control')
    from . import v5_reply_store as store
    source = store.load_store(st['directory'], store_sha256=st['store_sha256'], dataset_sha256=st['dataset_sha256'],
                              expected_binding=st['binding'], purpose='inspect',
                              expected_target=st['expected_target'], qualification=st['qualification'])
    try:
        n = source.count(ROLE)
        require(n == len(st['columns']['label']), 'store role differs from the session')
        covered = np.flatnonzero(st['scope'] & ~p['skip_rows'])
        ids, outputs, batches = [], [], []
        for lo in range(0, len(covered), batch_size):
            idx = covered[lo:lo + batch_size]
            batch = source.batch(ROLE, idx)
            for k in SCALARS:
                require(np.array_equal(batch[k], st['columns'][k][idx]), 'store rows differ from the session: ' + k)
            # the served float32 outputs, converted to float64 (same values; the bytes are not the native float32 bytes)
            logits = np.array(np.asarray(run(batch), np.float32), dtype=np.float64)
            require(logits.shape == (len(idx), 9) and np.isfinite(logits).all(), 'finite batch-aligned outputs required')
            rid = np.array(batch['row_id'], np.uint8)
            batches.append(dict(rows=len(idx), sha256=_sha_arrays(rid, logits)))
            ids.append(rid); outputs.append(logits)
    finally:
        source.close()
    header = dict(schema=PREDICTION_SCHEMA, session=session.identity, participant=_manifest(p), producer=producer,
                  export=export, batches=batches, rows=int(sum(b['rows'] for b in batches)))
    return _pack_predictions(header, np.concatenate(ids) if ids else np.zeros((0, 32), np.uint8),
                             np.concatenate(outputs) if outputs else np.zeros((0, 9), np.float64))


def _served_device():
    import jax
    return f'{jax.default_backend()}: the qualified served program'


SYNTHETIC_EXPORT = dict(device='synthetic')


def _check_export(st, p, producer, export):
    """The export record must be the participant's own model, arm, served mode and (in a registered session)
    registered purpose: checked at production and again at binding, so two genuine same-mode exports can never
    stand in for each other."""
    require(type(export) is dict, 'export record required')
    if producer == 'served-export':
        keys = ('export_sha256', 'archive_sha256', 'arm', 'opponent_type', 'purpose', 'fit_mode', 'device')
        c.keys(export, keys + (('generation_sha256',) if st['purpose'] == 'registered' else ()))
        require(export['export_sha256'] == p['model_sha256'], 'served export differs from the participant\'s declared export digest')
        require(export['arm'] == p['name'], 'served export is another arm than the participant')
        require(export['opponent_type'] == p['mode'], 'served mode differs from the participant manifest')
        if st['purpose'] == 'registered':
            require(export['purpose'] == 'registered' and export['fit_mode'] == 'registered',
                    'a registered session scores only registered exports of registered fits')
    elif producer in ('legacy-incumbent-cache', 'matched-control-population'):
        require(export.get('checkpoint_sha256') == p['model_sha256'], 'legacy model differs from the participant\'s declared digest')
        require(export.get('served_mode') == p['mode'], 'served mode differs from the participant manifest')
        if producer == 'matched-control-population' and st['purpose'] == 'registered':
            require(export.get('mode') == 'registered', 'a registered session scores only the registered control')
    else:
        require(export == SYNTHETIC_EXPORT, 'synthetic artifacts carry no export identity')


@entrance
def serialize_arrays(session, *, participant, row_id, logits):
    """Generic array serializer for synthetic fixtures; refused by registered sessions."""
    st = _check(session)
    p = _participant(st, participant)
    row_id = np.ascontiguousarray(row_id, np.uint8); logits = np.ascontiguousarray(logits, np.float64)
    require(row_id.ndim == 2 and row_id.shape[1] == 32 and logits.shape == (len(row_id), 9), 'aligned arrays required')
    header = dict(schema=PREDICTION_SCHEMA, session=session.identity, participant=_manifest(p), producer='array-serializer',
                  export=dict(SYNTHETIC_EXPORT), batches=[dict(rows=len(row_id), sha256=_sha_arrays(row_id, logits))], rows=len(row_id))
    return _pack_predictions(header, row_id, logits)


class Bound:
    """Predictions verified against one session; only :func:`bind` constructs it."""
    __slots__ = ('_session', '_manifest', '_sha256', '_logits', '_producer', '_legal', '_mask_cause', '_device',
                 '_tolerance', '_token')

    def __setattr__(self, *_):
        raise AttributeError('bound predictions are immutable')

    def served_legal(self):
        """The participant's own served legal masks (the incumbent's cached masks), or None for the session's."""
        return None if self._legal is None else np.array(self._legal)

    def mask_causes(self):
        return None if self._mask_cause is None else np.array(self._mask_cause)

    @property
    def manifest(self): return dict(self._manifest)
    @property
    def sha256(self): return self._sha256
    @property
    def producer(self): return self._producer
    @property
    def device(self): return self._device
    @property
    def tolerance(self):
        """The served-tolerance maxima of a recomputed participant (the matched control), carried from production."""
        return None if self._tolerance is None else c.document(c.canonical(self._tolerance))

    def logits(self):
        return np.array(self._logits)


@entrance
def bind(session, raw, *, expected_sha256):
    """Verify a prediction artifact against the session, its participant manifest and coverage, and its batches."""
    st = _check(session)
    from .v5_reply_data import read_arrays
    require(type(raw) is bytes and len(raw) <= MAX_BYTES and hashlib.sha256(raw).hexdigest() == c.digest(expected_sha256),
            'prediction artifact digest differs from its pin')
    arrays = read_arrays(raw)
    header = c.document(arrays['header'].tobytes())
    served = header.get('producer') == 'legacy-incumbent-cache'
    require(set(arrays) == {'header', 'row_id', 'logits'} | ({'legal', 'mask_cause'} if served else set())
            and arrays['header'].dtype == np.uint8, 'complete prediction columns required')
    c.keys(header, ('schema', 'session', 'participant', 'producer', 'export', 'batches', 'rows'))
    require(header['schema'] == PREDICTION_SCHEMA, 'prediction schema differs')
    require(header['session'] == session.identity, 'predictions were produced for another scoring session')
    p = _participant(st, header['participant'].get('name'))
    require(header['participant'] == _manifest(p), 'prediction manifest differs from the declared participant')
    require(header['producer'] in PRODUCERS, 'unknown prediction producer')
    if p['kind'] in CHECKED_PRODUCER and header['producer'] != 'array-serializer':
        require(header['producer'] == CHECKED_PRODUCER[p['kind']], 'prediction producer differs from the participant kind')
    if st['purpose'] == 'registered':
        require(p['kind'] in CHECKED_PRODUCER and header['producer'] == CHECKED_PRODUCER[p['kind']],
                'registered sessions accept only checked producer predictions')
    _check_export(st, p, header['producer'], header['export'])
    row_id, logits = arrays['row_id'], arrays['logits']
    n = header['rows']
    require(type(n) is int and row_id.dtype == np.uint8 and row_id.shape == (n, 32) and logits.dtype == np.float64
            and logits.shape == (n, 9) and np.isfinite(logits).all(), 'finite row-aligned predictions required')
    extras = ()
    if served:
        legal, cause = arrays['legal'], arrays['mask_cause']
        require(legal.dtype == np.bool_ and legal.shape == (n, 9) and legal.any(-1).all() and cause.dtype == np.int8
                and cause.shape == (n,) and ((cause >= 0) & (cause < len(MASK_CAUSES))).all(),
                'served masks and causes required')
        extras = (legal, cause)
    lo = 0
    for b in header['batches']:
        c.keys(b, ('rows', 'sha256'))
        require(type(b['rows']) is int and b['rows'] > 0, 'nonempty batches required')
        require(_sha_arrays(row_id[lo:lo + b['rows']], logits[lo:lo + b['rows']],
                            *(x[lo:lo + b['rows']] for x in extras)) == b['sha256'],
                'prediction batch differs from its production record')
        lo += b['rows']
    require(lo == n, 'batch records do not cover the artifact')
    covered = np.flatnonzero(st['scope'] & ~p['skip_rows'])
    require(np.array_equal(row_id, st['columns']['row_id'][covered]),
            'predicted rows differ from the participant\'s declared coverage in session order')
    aligned = np.full((len(st['columns']['label']), 9), np.nan)
    aligned[covered] = logits
    own_legal = own_cause = None
    if served:
        label = st['columns']['label'][covered]
        full = label >= 0
        require(legal[np.flatnonzero(full), label[full]].all() and legal[~full, :4].any(-1).all(),
                'a covered row\'s label lies outside the incumbent\'s served mask; it must be a declared skip')
        own_legal = np.zeros((len(st['columns']['label']), 9), bool); own_legal[covered] = legal
        own_cause = np.full(len(st['columns']['label']), -1, np.int8); own_cause[covered] = cause
        own_legal, own_cause = _frozen(own_legal), _frozen(own_cause)
    tolerance = None
    if header['producer'] == 'matched-control-population':
        tolerance = _check_tolerance(st, header['export'].get('served_tolerance'), p['name'])
    out = object.__new__(Bound)
    for name, value in (('_session', session.identity), ('_manifest', _manifest(p)), ('_sha256', expected_sha256),
                        ('_logits', _frozen(aligned)), ('_producer', header['producer']), ('_legal', own_legal),
                        ('_mask_cause', own_cause), ('_tolerance', tolerance),
                        ('_device', str(header['export']['device'])), ('_token', _TOKEN)):
        object.__setattr__(out, name, value)
    return out


TOLERANCE_KEYS = ('rows', 'max_legal_log_probability_difference', 'max_legal_probability_difference',
                  'legal_argmax_disagreements', 'underflow_rows', 'bounds', 'passed', 'scored_forward', 'logit_bound',
                  'stored', 'band')
SERVED_TOLERANCE = dict(max_legal_log_probability_difference=1e-4, max_legal_probability_difference=1e-5,
                        legal_argmax_disagreements=0)


def _check_tolerance(st, record, participant):
    """The control's served-tolerance record (PREREG 11:49 entry, item 9) as carried by its artifact: the three
    maxima, the registered bounds, and whether they bound the predictions actually scored."""
    require(type(record) is dict and set(record) == set(TOLERANCE_KEYS), 'served-tolerance record required')
    require(record['bounds'] == SERVED_TOLERANCE, 'served tolerance bounds differ from the registered ones')
    ok = (record['underflow_rows'] == 0 and record['legal_argmax_disagreements'] == 0
          and record['max_legal_log_probability_difference'] <= SERVED_TOLERANCE['max_legal_log_probability_difference']
          and record['max_legal_probability_difference'] <= SERVED_TOLERANCE['max_legal_probability_difference'])
    require(record['passed'] is ok and ok, 'the control is outside the registered served tolerance')
    require(record['logit_bound'] is None, 'no logit bound is claimed: the trainer stores probabilities')
    if st['purpose'] == 'registered' and participant != CONTROL_FRESH_ORDER:
        require(record['scored_forward'] is True and record['stored'] == 'served_predictions.npy',
                'a registered session needs the bound on the scored predictions (the band-0 stored predictions)')
    return c.document(c.canonical(record))


def _bounds(st, session, bounds):
    require(type(bounds) is dict and bounds, 'named bound predictions required')
    for name, b in bounds.items():
        require(isinstance(b, Bound) and getattr(b, '_token', None) is _TOKEN and b._session == session.identity,
                'predictions bound to this session are required')
        require(b._manifest == _manifest(_participant(st, name)), 'a participant was passed under another name or manifest')
    return bounds


# ---- coverage per contrast (rule b, PREREG 11:49 entry, item 11) ------------------------------------------------

def _cause_mask(st, p, cause):
    out = np.zeros(len(st['columns']['label']), bool)
    for i, cc in p['skip_causes'].items():
        if cc == cause:
            out[i] = True
    return out


def _secondary_participant(st):
    found = [p for p in st['participants'] if p['secondary']]
    require(len(found) <= 1, 'at most one secondary (deployed incumbent) participant')
    return found[0] if found else None


def _incumbent_record(st, inc, base):
    """The deployed incumbent over ``base`` (the other side's coverage of the eligible base). A row whose label lies
    outside the incumbent's served mask is excluded for BOTH sides with a counted cause; the STOP denominator is the
    rows of ``base`` otherwise common to the contrast (rule of 11:48 UTC)."""
    outside = base & _cause_mask(st, inc, LABEL_OUTSIDE)
    otherwise = base & (~inc['skip_rows'] | outside)
    n_out, n_other = int(outside.sum()), int(otherwise.sum())
    fraction = n_out / n_other if n_other else 0.
    other_skips = collections.Counter(inc['skip_causes'][int(i)] for i in np.flatnonzero(base & inc['skip_rows'] & ~outside))
    return dict(rows=int((base & ~inc['skip_rows']).sum()), otherwise_common=n_other, label_outside=n_out,
                label_outside_fraction=fraction, stop=fraction > STOP_FRACTION,
                excluded_both_sides={LABEL_OUTSIDE: n_out}, other_incumbent_skips=dict(sorted(other_skips.items())))


def _require_no_stop(record, where):
    require(not record['stop'], f'STOP ({where}): {record["label_outside"]} of {record["otherwise_common"]} rows '
            f'({record["label_outside_fraction"]:.4%}) have a label outside the incumbent\'s served mask, above '
            f'{STOP_FRACTION:.1%}; no comparison computed')


def _contrast(st, a, b, *, stop=True):
    """Rows of one contrast: the eligible base minus the two sides' own declared skips (and, with the deployed
    incumbent, its label rule), with the contrast's own STOP record. No other participant changes them."""
    require(a != b, 'a contrast compares two participants')
    pa, pb = _participant(st, a), _participant(st, b)
    secondary = [p for p in (pa, pb) if p['secondary']]
    require(len(secondary) <= 1, 'a contrast between two secondary participants is not registered')
    base = st['eligible']
    if not secondary:
        return np.flatnonzero(base & ~pa['skip_rows'] & ~pb['skip_rows']), None
    inc = secondary[0]
    other = pb if inc is pa else pa
    cover = base & ~other['skip_rows']
    record = dict(_incumbent_record(st, inc, cover), other_side_skips=_skips(other, base))
    if stop:
        _require_no_stop(record, f'{a} - {b}')
    return np.flatnonzero(cover & ~inc['skip_rows']), record


def _support(groups, index):
    rows = int(len(index)); clusters = int(len(np.unique(groups[index]))) if rows else 0
    return dict(rows=rows, clusters=clusters, sufficient=rows >= m.MIN_ROWS and clusters >= m.MIN_CLUSTERS)


def incumbent_population(session, name=None, *, other=None):
    """The deployed incumbent's contrast population and exclusions against ``other``; raises STOP above the 0.5%
    bound of THAT contrast. Without ``other``: the incumbent alone on the eligible base, a DESCRIPTIVE line only
    (PREREG 11:49 entry, item 11, 19:33 UTC: the STOP is per contrast only); it never stops anything."""
    st = _check(session)
    p = _participant(st, name or DEPLOYED_INCUMBENT)
    require(p['secondary'], 'not a secondary (deployed incumbent) participant')
    if other is None:
        return _incumbent_alone(st, p)
    return _contrast(st, other, p['name'])[1]


def _incumbent_alone(st, inc):
    record = _incumbent_record(st, inc, st['eligible'])
    return dict(record, descriptive=True, line='the incumbent alone on the eligible base: label-outside rate '
                                               '(descriptive; the 0.5% STOP applies per contrast only)')


def _require_no_incumbent_stop(st):
    """Every incumbent contrast the session can form, checked before anything is computed (per contrast only)."""
    inc = _secondary_participant(st)
    if inc is None:
        return
    for q in st['participants']:
        if not q['secondary']:
            _contrast(st, q['name'], inc['name'])


# ---- temperatures -----------------------------------------------------------------------------------------------

class Temperature:
    """A validation temperature of one contrast family; only :func:`fit_validation_temperatures` constructs it."""
    __slots__ = ('_value', '_manifest', '_session', '_purpose', '_origin', '_family', '_rows', '_rows_sha256', '_token')

    def __setattr__(self, *_):
        raise AttributeError('temperatures are immutable')

    @property
    def value(self): return self._value
    @property
    def session(self): return self._session
    @property
    def family(self): return self._family
    @property
    def purpose(self): return self._purpose
    @property
    def rows(self): return self._rows
    @property
    def rows_sha256(self): return self._rows_sha256
    @property
    def manifest(self): return dict(self._manifest)


TEMPERATURE_FAMILIES = ('primary', 'incumbent')
TEMPERATURE_FLAG_RELATIVE = .02
CALIBRATION_NOTE = ('each contrast is calibrated within its own family; the two families are fitted on different '
                    'frozen rows, so contrasts of different families are not identically calibrated and are never '
                    'compared as if they were')


def _tset_identity(families, session):
    return c.sha(dict(session=session, families={f: {k: [t._value, t._manifest, t._rows, t._rows_sha256, t._family,
                                                         t._session, t._purpose, t._origin]
                                                     for k, t in sorted(v.items())} for f, v in sorted(families.items())}))


class TemperatureSet:
    """Every temperature of one calibration session: one frozen policy and pin for each family. Only
    :func:`fit_validation_temperatures` constructs it; comparisons and flags are derived from its checked values."""
    __slots__ = ('_families', '_session', '_identity', '_token')

    def __setattr__(self, *_):
        raise AttributeError('temperature sets are immutable')

    @property
    def session(self): return self._session
    @property
    def identity(self): return self._identity

    def families(self):
        return tuple(sorted(self._families))

    def family(self, name):
        return dict(self._families.get(name, {}))

    def comparison(self):
        return temperature_comparison({k: t._value for k, t in self._families.get('primary', {}).items()},
                                      {k: t._value for k, t in self._families.get('incumbent', {}).items()})

    def flags(self):
        return sorted(k for k, v in self.comparison().items() if v['flag'])

    # read-only mapping view: 'primary' / 'incumbent' (copies), and the derived 'comparison' and 'flags'
    def keys(self):
        return tuple(sorted(self._families)) + ('comparison', 'flags')

    def __contains__(self, key):
        return key in self.keys()

    def __getitem__(self, key):
        if key == 'comparison':
            return self.comparison()
        if key == 'flags':
            return self.flags()
        require(key in self._families, 'no such temperature family: ' + str(key))
        return self.family(key)

    def report(self):
        return dict(policy='calibrated', calibration_session=self._session, temperature_set=self._identity,
                    families={f: {k: dict(value=t._value, rows=t._rows, rows_sha256=t._rows_sha256)
                                  for k, t in sorted(self._families.get(f, {}).items())} for f in TEMPERATURE_FAMILIES},
                    comparison=self.comparison(), flags=self.flags(), note=CALIBRATION_NOTE)


def _checked_tset(tset):
    require(isinstance(tset, TemperatureSet) and getattr(tset, '_token', None) is _TOKEN,
            'temperatures must come from a verified validation fit')
    require(_tset_identity(tset._families, tset._session) == tset._identity, 'temperature set differs from its identity')
    return tset


def _family_rows(st, family):
    """Frozen calibration rows of a contrast family (rule of 12:21 UTC): ``primary`` is the eligible base;
    ``incumbent`` is the eligible rows the deployed incumbent covers after the label rule. The STOP is checked per
    contrast by the fit (each member against the incumbent), never on the incumbent alone."""
    require(family in TEMPERATURE_FAMILIES, 'temperature family required')
    if family == 'primary':
        return st['primary']
    inc = _secondary_participant(st)
    require(inc is not None, 'no deployed incumbent in this session')
    return np.flatnonzero(st['eligible'] & ~inc['skip_rows'])


def _family_members(st, family):
    return [p['name'] for p in st['participants'] if family == 'incumbent' or not p['secondary']]


def temperature_comparison(primary, incumbent):
    """Per model with both: the two values, their difference and relative difference; flagged above 2%.
    Descriptive: the families are fitted on different frozen rows."""
    out = {}
    for name in sorted(set(primary) & set(incumbent)):
        a, b = float(primary[name]), float(incumbent[name])
        rel = abs(b - a) / a
        out[name] = dict(primary=a, incumbent=b, difference=b - a, relative=rel, flag=rel > TEMPERATURE_FLAG_RELATIVE)
    return out


@entrance
def fit_validation_temperatures(session, bounds):
    """Fixed-grid temperatures per contrast family, each model over its own mask, as one :class:`TemperatureSet`.

    ``primary``: every participant except the deployed incumbent, on the eligible base. ``incumbent`` (when the
    session has one): every participant, incumbent included, on the eligible rows the incumbent covers after the
    label rule (its 0.5% STOP enforced here). Calibration requires COMPLETE coverage of the family's frozen rows by
    every member; a member that skips one of them is refused, never fitted on fewer rows. Each temperature is bound
    to the session, its purpose and origin, the participant's full manifest and the digest of its row set.

    The original common-row rule (one temperature per model on identical frozen validation rows) is exactly the
    primary family; the 12:21 UTC ruling adds the incumbent family, the same rule on the incumbent-covered rows,
    used only for contrasts with the incumbent.
    """
    st = _check(session)
    bounds = _bounds(st, session, bounds)
    require(sorted(bounds) == [p['name'] for p in st['participants']], 'temperatures are fitted for every participant')
    require(len(st['primary']), 'no eligible validation rows')
    cols = st['columns']
    families = {}
    _require_no_incumbent_stop(st)        # every incumbent contrast's own STOP, before any temperature is fitted
    for family in ['primary'] + (['incumbent'] if _secondary_participant(st) is not None else []):
        take = _family_rows(st, family)
        require(len(take), f'no {family}-family calibration rows')
        digest = _sha_arrays(cols['row_id'][take])
        families[family] = {}
        for name in _family_members(st, family):
            p = _participant(st, name)
            require(not p['skip_rows'][take].any(),
                    f'calibration requires complete coverage of the {family}-family frozen rows: {name} skips '
                    f'{int(p["skip_rows"][take].sum())} of them')
            b = bounds[name]
            require(np.isfinite(b._logits[take]).all(), f'{name} has no prediction on a calibration row')
            own = cols['legal_action_mask'] if b._legal is None else b._legal
            data = dict(label=cols['label'][take], legal_action_mask=own[take], censor=cols['censor'][take])
            t = object.__new__(Temperature)
            for key, value in (('_value', float(m._fit_temperature(b._logits[take], data))), ('_manifest', b.manifest),
                               ('_session', session.identity), ('_purpose', st['purpose']), ('_origin', st['origin']),
                               ('_family', family), ('_rows', int(len(take))),
                               ('_rows_sha256', digest), ('_token', _TOKEN)):
                object.__setattr__(t, key, value)
            families[family][name] = t
    out = object.__new__(TemperatureSet)
    for key, value in (('_families', families), ('_session', session.identity),
                       ('_identity', _tset_identity(families, session.identity)), ('_token', _TOKEN)):
        object.__setattr__(out, key, value)
    return out


def _family_temperatures(st, session, bounds, temperatures, calibration_session, family, names):
    """Values for ``names`` from the ``family`` of a verified :class:`TemperatureSet`: this family, the separately
    pinned calibration session, the participant's manifest and, on the calibration session itself, the row-set
    digest. Without temperatures every value is 1 (the uncalibrated policy)."""
    if temperatures is None:
        require(calibration_session is None, 'a calibration pin without temperatures')
        return {name: 1. for name in names}
    tset = _checked_tset(temperatures)
    require(type(calibration_session) is str and re.fullmatch('[0-9a-f]{64}', calibration_session) is not None
            and calibration_session == tset._session, 'a separately pinned calibration session identity is required')
    fam = tset._families.get(family)
    require(type(fam) is dict and set(names) <= set(fam), f'{family}-family temperatures for every model required')
    digest = None
    if calibration_session == session.identity:
        digest = _sha_arrays(st['columns']['row_id'][_family_rows(st, family)])
    out = {}
    for name in names:
        t = fam[name]
        require(isinstance(t, Temperature) and getattr(t, '_token', None) is _TOKEN,
                'temperature must come from a verified validation fit')
        require(t._family == family, 'a temperature from another contrast family is refused')
        require(t._session == calibration_session, 'temperature was fitted on another validation session')
        require(digest is None or t._rows_sha256 == digest, 'temperature row set differs from its family\'s rows')
        require(t._purpose == st['purpose'] and t._origin == st['origin'],
                'a temperature fitted in another session purpose or origin is refused')
        man = bounds[name].manifest
        require(all(t._manifest[k] == man[k] for k in ('name', 'model_sha256', 'mode', 'kind')),
                'temperature was fitted for another participant')
        out[name] = t._value
    return out


def _temperature_report(temperatures, calibration_session):
    if temperatures is None:
        return dict(policy='uncalibrated', calibration_session=None, note=CALIBRATION_NOTE)
    return _checked_tset(temperatures).report()


def _policy(temperatures, calibration_session):
    """The calibration policy and pin a family must share across its tests."""
    if temperatures is None:
        return ('uncalibrated', None)
    return ('calibrated', _checked_tset(temperatures).identity, calibration_session)


# ---- per-session scoring (diagnostic) ---------------------------------------------------------------------------

def _metrics(probs, logps, label, index):
    """Exact NLL from the masked log-softmax (never a clipped probability), with the count of rows the former
    1e-300 clip would have bound."""
    if not len(index):
        return dict(n=0)
    out = m.metrics(probs[index], label[index], log_probs=logps[index])
    out['clip_bound_rows'] = m.clip_bound_rows(logps[index], label[index])
    return out


def _describe(probs, logps, label, groups, legal, index):
    out = _metrics(probs, logps, label, index)
    out['clusters'] = int(len(np.unique(groups[index]))) if len(index) else 0
    contested = index[legal[index].sum(-1) > 1] if len(index) else index
    out['contested'] = _metrics(probs, logps, label, contested)
    return out


def _probabilities(st, bounds, temps):
    """Each participant's probabilities over its OWN legal mask: the session's corrected mask, or the deployed
    incumbent's served (cached) mask."""
    cols = st['columns']; legal = cols['legal_action_mask']
    full_rows = np.flatnonzero(st['full'] & st['scope'])
    probs, logps = {}, {}
    for name, b in bounds.items():
        require(name not in RESERVED_NAMES, 'participant name is reserved: ' + name)
        p = np.full((len(cols['label']), 9), np.nan); lp = np.full((len(cols['label']), 9), np.nan)
        rows = full_rows[np.isfinite(b._logits[full_rows]).all(-1)]
        own = legal if b._legal is None else b._legal
        lp[rows] = m.log_probabilities(b._logits[rows], own[rows], temps[name])
        p[rows] = np.exp(lp[rows])
        probs[name], logps[name] = p, lp
    u = np.full((len(cols['label']), 9), np.nan); ul = np.full((len(cols['label']), 9), np.nan)
    ul[full_rows] = m.log_probabilities(np.zeros((len(full_rows), 9)), legal[full_rows])
    u[full_rows] = np.exp(ul[full_rows])
    probs['uniform_legal'], logps['uniform_legal'] = u, ul
    return probs, logps


def _skips(p, rows=None):
    causes = collections.Counter(cause for i, cause in p['skip_causes'].items() if rows is None or rows[i])
    return dict(rows=sum(causes.values()), causes=dict(sorted(causes.items())))


def _session_temperatures(st, session, bounds, temperatures, calibration_session):
    primary_names = [p['name'] for p in st['participants'] if not p['secondary']]
    secondary_names = [p['name'] for p in st['participants'] if p['secondary']]
    temps = _family_temperatures(st, session, bounds, temperatures, calibration_session, 'primary', primary_names)
    if secondary_names:
        temps.update(_family_temperatures(st, session, bounds, temperatures, calibration_session, 'incumbent',
                                          secondary_names))
    return temps


@entrance
def score(session, bounds, *, temperatures=None, calibration_session=None):
    """Descriptive metrics for every participant on the session's frozen cells, each on its OWN coverage of the
    eligible base, with support rechecked after that filtering (a diagnostic per-session table). Every incumbent
    contrast's 0.5% STOP is checked before anything is computed.

    Registered contrasts, families and multiplicity are assembled only by :func:`registered_report`.
    """
    st = _check(session)
    bounds = _bounds(st, session, bounds)
    require(sorted(bounds) == [p['name'] for p in st['participants']], 'every declared participant must be scored')
    _require_no_incumbent_stop(st)
    temps = _session_temperatures(st, session, bounds, temperatures, calibration_session)
    report_t = _temperature_report(temperatures, calibration_session)
    cols = st['columns']; label = cols['label']; legal = cols['legal_action_mask']; groups = st['unit']
    base = dict(temperature_flags=report_t.get('flags', []),
                heads=session.heads,
                devices={name: b.device for name, b in sorted(bounds.items())},
                served_tolerance={name: b.tolerance for name, b in sorted(bounds.items()) if b.tolerance is not None},
                incumbent_alone=(_incumbent_alone(st, _secondary_participant(st))
                                 if _secondary_participant(st) is not None else None),
                schema=SESSION_SCHEMA, session=session.identity, purpose=st['purpose'], origin=st['origin'], role=ROLE,
                dataset_sha256=st['dataset_sha256'], store_sha256=st['store_sha256'],
                resampling_unit=RESAMPLING_UNITS[st['origin']], census=session.census(),
                participants={p['name']: dict(_manifest(p), declared_skips=_skips(p),
                                              eligible_skips=_skips(p, st['eligible']),
                                              prediction_sha256=bounds[p['name']].sha256, temperature=temps[p['name']])
                              for p in st['participants']},
                temperatures=report_t,
                eligible_population='full labels of the scored origin outside the Struggle-state union; each '
                                    'participant scored on its own coverage of it')
    if not len(st['primary']):
        return dict(base, empty_primary=True, models=None, struggle_state=None)
    probs, logps = _probabilities(st, bounds, temps)
    models = {}
    for name, p in probs.items():
        part = next((q for q in st['participants'] if q['name'] == name), None)
        cover = st['eligible'] & ~part['skip_rows'] if part is not None else np.array(st['eligible'])
        cells = []
        for cell in st['cells']:
            index = cell['index'][cover[cell['index']]]
            support = _support(groups, index)
            d = dict(kind=cell['kind'], labels=list(cell['labels']), frozen_sufficient=cell['sufficient'],
                     sufficient=bool(cell['sufficient'] and support['sufficient']),
                     **_describe(p, logps[name], label, groups, legal, index))
            if cell['kind'] == 'turn' and d['sufficient']:
                d['switch_error_flag'] = abs(d['switch_error_pp']) > SWITCH_FLAG_PP
            cells.append(d)
        scored = np.flatnonzero(cover)
        models[name] = dict(cells=cells, declared_skips=_skips(part) if part else dict(rows=0, causes={}),
                            secondary=bool(part['secondary']) if part else False, rows=int(len(scored)),
                            scored_rows_sha256=_sha_arrays(cols['row_id'][scored], p[scored]))
    # Struggle state: own coverage, the shared descriptive line, and the full census
    eligible = st['scope'] & st['full'] & st['union']
    common = np.ones(len(label), bool)
    for q in st['participants']:
        common &= ~q['skip_rows']
    shared = np.flatnonzero(eligible & common)
    own = {}
    for q in st['participants']:
        rows = np.flatnonzero(eligible & ~q['skip_rows'])
        own[q['name']] = dict(covered=int(len(rows)), eligible=int(eligible.sum()), skipped=_skips(q, eligible),
                              metrics=_metrics(probs[q['name']], logps[q['name']], label, rows))
    struggle = dict(eligible_full_label=int(eligible.sum()), own_coverage=own,
                    shared=dict(rows=int(len(shared)), units=int(len(np.unique(groups[shared]))) if len(shared) else 0,
                                line='descriptive: Struggle-state rows every participant covers',
                                models={k: _metrics(v, logps[k], label, shared) for k, v in probs.items()}),
                    census=session.census()['annotation']['union'])
    return dict(base, empty_primary=False, models=models, struggle_state=struggle)


@entrance
def paired_diagnostic(session, bounds, candidate, reference, *, replicates=200, seed=0, temperatures=None,
                      calibration_session=None):
    """Unadjusted per-session paired difference (candidate minus reference NLL); diagnostic only."""
    st = _check(session)
    bounds = _bounds(st, session, bounds)
    temps = _contrast_temperatures(st, session, bounds, candidate, reference, temperatures, calibration_session)
    return _paired(st, bounds, candidate, reference, replicates=replicates, seed=seed, temps=temps)


def _contrast_temperatures(st, session, bounds, candidate, reference, temperatures, calibration_session):
    """Like for like: the incumbent family for a contrast with the deployed incumbent, else the primary family."""
    family = 'incumbent' if any(_participant(st, n)['secondary'] for n in (candidate, reference)) else 'primary'
    values = _family_temperatures(st, session, bounds, temperatures, calibration_session, family, [candidate, reference])
    return dict(values, family=family)


INCUMBENT_EFFECT = ('total served-system and builder effect: each model on its own served inputs and legal mask; '
                    'not model-only skill')


def _paired(st, bounds, candidate, reference, *, replicates, seed, rows=None, temps=None):
    require(candidate in bounds and reference in bounds and candidate != reference, 'contrast names unknown')
    take, population = _contrast(st, candidate, reference)
    if rows is not None:
        take = rows
    temps = temps or {candidate: 1., reference: 1., 'family': None}
    cols = st['columns']; ids = cols['row_id'][take]; groups = st['unit']
    support = _support(groups, take)          # first: the bootstrap is defined only from two clusters on
    if support['clusters'] < 2:
        # undefined: a counted insufficient entry with no interval and no inferential p-value; in the registered
        # family it takes its Holm slot with p = 1 (PREREG 11:49 entry, item 11)
        out = dict(primary=dict(mean=None, ci90=None, p_improvement=None, clusters=support['clusters'],
                                decisions=support['rows'], support=support, undefined=True,
                                reason='empty contrast rows' if not support['rows'] else 'fewer than two clusters'),
                   sufficient_rating_cells=[], insufficient_rating_cells=[],
                   declared_skips={q['name']: _skips(q, st['eligible']) for q in st['participants']
                                   if q['name'] in (candidate, reference)},
                   rows=int(len(take)), clip_bound_rows=None, incumbent_population=population,
                   temperature_family=temps['family'], temperatures={candidate: temps[candidate], reference: temps[reference]})
        if population is not None:
            out['effect'] = INCUMBENT_EFFECT
        return out
    _, logps = _probabilities(st, {k: bounds[k] for k in (candidate, reference)},
                              {candidate: temps[candidate], reference: temps[reference]})
    primary = m.paired_cluster_difference(logps[candidate][take], logps[reference][take], cols['label'][take],
                                          left_rows=ids, right_rows=ids, clusters=groups[take],
                                          replicates=replicates, seed=seed)
    primary['support'] = support
    bands, unsupported = [], []
    inside = np.zeros(len(cols['label']), bool); inside[take] = True
    for cell in st['cells']:
        if cell['kind'] != 'rating':
            continue
        i = cell['index'][inside[cell['index']]]
        support = _support(groups, i)          # rechecked after the contrast's own filtering
        if cell['sufficient'] and support['sufficient']:
            rid = cols['row_id'][i]
            d = m.paired_cluster_difference(logps[candidate][i], logps[reference][i], cols['label'][i], left_rows=rid,
                                            right_rows=rid, clusters=groups[i], replicates=replicates, seed=seed)
            bands.append(dict(labels=list(cell['labels']), degradation_flag=d['mean'] > DEGRADATION_NATS,
                              support=support, **d))
        else:
            unsupported.append(dict(labels=list(cell['labels']), frozen_sufficient=cell['sufficient'], **support))
    skips = {q['name']: _skips(q, st['eligible']) for q in st['participants'] if q['name'] in (candidate, reference)}
    clip = {k: m.clip_bound_rows(logps[k][take], cols['label'][take]) for k in (candidate, reference)}
    out = dict(primary=primary, sufficient_rating_cells=bands, insufficient_rating_cells=unsupported,
               declared_skips=skips, rows=int(len(take)), clip_bound_rows=clip,
               incumbent_population=population, temperature_family=temps['family'],
               temperatures={candidate: temps[candidate], reference: temps[reference]})
    if population is not None:
        out['effect'] = INCUMBENT_EFFECT
    return out


@entrance
def incumbent_sensitivity(session, bounds, other, *, incumbent=None, replicates=REGISTERED_REPLICATES,
                          seed=REGISTERED_SEED, temperatures=None, calibration_session=None):
    """Descriptive lines beside an incumbent contrast (PREREG 11:49 entry, item 11). Selects nothing.

    - Strict and differing causes PARTITION the contrast's joined primary rows: the strict join (served mask equal
      to the corrected mask) with its paired difference, and each corrected-request cause with counts and each
      model's loss over its own mask.
    - A separate counted line covers the Struggle-state representation cause on the eligible Struggle-union rows
      both sides cover (full labels; never primary rows), with counts and each model's loss.
    The contrast is the total served-system and builder effect, not model-only skill."""
    st = _check(session)
    bounds = _bounds(st, session, bounds)
    incumbent = incumbent or DEPLOYED_INCUMBENT
    require(_participant(st, incumbent)['secondary'] and bounds[incumbent]._mask_cause is not None,
            'checked incumbent predictions required')
    rows, population = _contrast(st, other, incumbent)
    cause = bounds[incumbent]._mask_cause
    strict = rows[cause[rows] == 0]
    temps = _contrast_temperatures(st, session, bounds, other, incumbent, temperatures, calibration_session)
    _, logps = _probabilities(st, {k: bounds[k] for k in (other, incumbent)}, {other: temps[other], incumbent: temps[incumbent]})
    label = st['columns']['label']; groups = st['unit']

    def line(idx):
        return dict(rows=int(len(idx)), units=int(len(np.unique(groups[idx]))) if len(idx) else 0,
                    loss={k: (float(np.mean(-logps[k][idx, label[idx]])) if len(idx) else None) for k in (other, incumbent)})
    by_cause = {name: line(rows[cause[rows] == code]) for code, name in enumerate(MASK_CAUSES[1:], start=1)}
    require(len(strict) + sum(v['rows'] for v in by_cause.values()) == len(rows) and (cause[rows] >= 0).all(),
            'strict and differing causes must partition the joined primary rows')
    p_other, p_inc = _participant(st, other), _participant(st, incumbent)
    union_rows = np.flatnonzero(st['scope'] & st['full'] & st['union'] & ~p_other['skip_rows'] & ~p_inc['skip_rows'])
    struggle_cause = MASK_CAUSES.index('struggle_state_representation')
    struggle = dict(line='Struggle-state representation cause on eligible Struggle-union rows both sides cover '
                         '(descriptive; never primary rows)', descriptive=True,
                    union_rows=int(len(union_rows)), **line(union_rows[cause[union_rows] == struggle_cause]))
    strict_result = (_paired(st, bounds, other, incumbent, replicates=replicates, seed=seed, rows=strict,
                             temps=temps)['primary']
                     if len(strict) and len(np.unique(groups[strict])) >= 2 else None)
    return dict(line='strict-join sensitivity (served mask equal to the corrected mask)', descriptive=True,
                selects_nothing=True, contrast=f'{other} - {incumbent}', effect=INCUMBENT_EFFECT,
                primary_join_rows=int(len(rows)), strict_join_rows=int(len(strict)), strict=strict_result,
                corrected_request_rows=by_cause, partition_of_primary_join=True,
                struggle_state_cause=struggle, incumbent_population=population, temperature_family=temps['family'])


# ---- the registered report assembler ----------------------------------------------------------------------------

FAMILY_REFERENCE = dict(human=HUMAN_CONTROL, fp=FP_REFERENCE)
FAMILY_MODE = dict(human='unknown', fp='foulplay')
FAMILY_TESTS = dict(human=2, fp=1)
FAMILY_SIZE = dict(human=8, fp=4)        # the registered Holm family sizes; never shrunk
REFERENCE_KIND = dict(human='matched-control', fp=None)   # no checked producer exists for the Foul Play reference


def _expected_kinds(family, names):
    kinds = {a: 'v5-export' for a in HUMAN_ARMS}
    kinds[FAMILY_REFERENCE[family]] = REFERENCE_KIND[family]
    if family == 'human' and DEPLOYED_INCUMBENT in names:
        kinds[DEPLOYED_INCUMBENT] = 'legacy-incumbent'
    return kinds


@entrance
def registered_report(family, tests, *, test_pins):
    """The registered contrast family across its test sessions, with Holm, 2,000 replicates and seed 0.

    ``family='human'``: exactly two human test sessions; in each, the four arms in the unknown served mode minus
    the matched control (eight contrasts); the deployed incumbent, when present, beside each contrast outside the
    family. ``family='fp'``: one Foul Play session; the four arms in the Foul Play mode minus the incumbent Foul
    Play reply (four contrasts).

    The assembler refuses the wrong experiment rather than reporting it:
    - ``test_pins`` maps each test key to its independently pinned identity (dataset, store and scored-population
      digests); every session must equal its pin, the pins must be distinct and the tests' scored rows disjoint.
    - The participant set is exactly the family's (arms, reference, optional deployed incumbent), identical in
      every test (name, model digest, served mode, kind); each participant has the kind its role requires and its
      predictions come from that kind's checked producer. In a synthetic session a participant may instead be
      ``synthetic``.
    - ``registered`` is True only when every test is a registered hold-out session, every participant is genuine
      and produced by its checked producer, and the family's reference has a checked producer. This build has no
      hold-out test loader (sessions are validation-only) and no Foul Play reference producer, so every report it
      assembles is STRUCTURAL-ONLY, with the reasons listed.
    """
    require(family in FAMILY_TESTS, 'registered family required')
    require(type(tests) is dict and len(tests) == FAMILY_TESTS[family], 'the registered test sessions required')
    require(type(test_pins) is dict and set(test_pins) == set(tests), 'one independent pin per test session required')
    tests = {k: (tuple(v) + (None, None))[:4] for k, v in tests.items()}   # (session, bounds[, temperatures, calibration])
    structural = set()
    pins_seen, sessions_seen, rows_seen, roster = set(), set(), {}, None
    reference, mode = FAMILY_REFERENCE[family], FAMILY_MODE[family]
    for test, (session, bounds, _t, _c) in sorted(tests.items()):       # identities, then every STOP, before comparing
        st = _check(session)
        pin = test_pins[test]
        require(type(pin) is dict and set(pin) == {'dataset_sha256', 'store_sha256', 'population_sha256'},
                'test pin is the dataset, store and scored-population digests')
        require(all(pin[k] == st[k] for k in pin), f'test session {test} differs from its pin')
        key = c.sha(pin)
        require(key not in pins_seen and session.identity not in sessions_seen, 'the same test population twice')
        pins_seen.add(key); sessions_seen.add(session.identity)
        ids = {r.tobytes() for r in st['columns']['row_id'][st['scope']]}
        require(all(not (ids & other) for other in rows_seen.values()), 'test populations overlap')
        rows_seen[test] = ids
        require(st['origin'] == family, 'session origin differs from the family')
        names = {p['name']: p for p in st['participants']}
        expected = _expected_kinds(family, names)
        require(set(names) == set(expected), 'the participant set must be exactly the family\'s')
        manifests = sorted((p['name'], p['model_sha256'], p['mode'], p['kind']) for p in st['participants'])
        require(roster is None or manifests == roster, 'the participants differ across the family\'s tests')
        roster = manifests
        bounds = _bounds(st, session, bounds)
        require(set(bounds) == set(names), 'every declared participant must be scored')
        for name, p in names.items():
            want = expected[name]
            if p['kind'] == 'synthetic':
                require(st['purpose'] == 'synthetic', 'synthetic participants only in synthetic sessions')
                structural.add('synthetic participants')
            else:
                require(want is not None and p['kind'] == want, f'{name} must be a {want} participant')
                require(bounds[name].producer == CHECKED_PRODUCER[p['kind']],
                        f'{name} must come from the {CHECKED_PRODUCER[p["kind"]]} producer')
        require(all(names[a]['mode'] == mode for a in HUMAN_ARMS), 'registered arms must be in the registered served mode')
        require(names[reference]['mode'] == mode, 'the family reference must be in the registered served mode')
        if DEPLOYED_INCUMBENT in names:
            require(names[DEPLOYED_INCUMBENT]['mode'] == mode, 'the deployed incumbent must be in the registered served mode')
        if st['purpose'] != 'registered':
            structural.add('synthetic sessions')
        if ROLE != 'holdout':
            structural.add('no hold-out test loader: sessions are validation-only')
        if REFERENCE_KIND[family] is None:
            structural.add('no checked producer for the Foul Play reference')
        if st['heads']['build'] is None or st['heads']['fit'] is None:
            structural.add('no BUILD/FIT heads recorded')
        # every contrast's own rows and STOP, before anything is compared
        for arm in HUMAN_ARMS:
            _contrast(st, arm, reference)
        _require_no_incumbent_stop(st)
    policies = {_policy(v[2], v[3]) for v in tests.values()}
    require(len(policies) == 1, 'the family\'s tests must share one frozen calibration policy and pin '
                                '(no mixed pins; no calibrated beside uncalibrated tests)')
    contrasts, pvalues, sessions, flags = [], [], {}, {}
    for test, (session, bounds, temperatures, calibration) in sorted(tests.items()):
        st = _check(session)
        bounds = _bounds(st, session, bounds)
        tkw = dict(temperatures=temperatures, calibration_session=calibration)
        if temperatures is not None:
            flags[test] = _checked_tset(temperatures).flags()
        names = {p['name']: p for p in st['participants']}
        sessions[test] = dict(session=session.identity, pin=dict(test_pins[test]), heads=session.heads,
                              census=session.census(),
                              purpose=st['purpose'], devices={name: b.device for name, b in sorted(bounds.items())},
                              served_tolerance={name: b.tolerance for name, b in sorted(bounds.items())
                                                if b.tolerance is not None},
                              incumbent_alone=(_incumbent_alone(st, names[DEPLOYED_INCUMBENT])
                                               if DEPLOYED_INCUMBENT in names and names[DEPLOYED_INCUMBENT]['secondary']
                                               else None),
                              temperatures=_temperature_report(temperatures, calibration))
        if family == 'human' and DEPLOYED_INCUMBENT in names:
            sessions[test]['control_minus_incumbent'] = _paired(
                st, bounds, reference, DEPLOYED_INCUMBENT, replicates=REGISTERED_REPLICATES, seed=REGISTERED_SEED,
                temps=_contrast_temperatures(st, session, bounds, reference, DEPLOYED_INCUMBENT, **tkw))
            sessions[test]['control_minus_incumbent_sensitivity'] = (
                incumbent_sensitivity(session, bounds, reference, **tkw) if names[DEPLOYED_INCUMBENT]['secondary'] else None)
        for arm in HUMAN_ARMS:
            result = _paired(st, bounds, arm, reference, replicates=REGISTERED_REPLICATES, seed=REGISTERED_SEED,
                             temps=_contrast_temperatures(st, session, bounds, arm, reference, **tkw))
            entry = dict(test=test, contrast=f'{arm} - {reference}', **result)
            if family == 'human' and DEPLOYED_INCUMBENT in names:
                entry['secondary_deployed_incumbent'] = _paired(
                    st, bounds, arm, DEPLOYED_INCUMBENT, replicates=REGISTERED_REPLICATES, seed=REGISTERED_SEED,
                    temps=_contrast_temperatures(st, session, bounds, arm, DEPLOYED_INCUMBENT, **tkw))
                entry['secondary_deployed_incumbent_sensitivity'] = (
                    incumbent_sensitivity(session, bounds, arm, **tkw) if names[DEPLOYED_INCUMBENT]['secondary'] else None)
            sufficient = bool(result['primary']['support']['sufficient'])
            entry['insufficient'] = not sufficient
            contrasts.append(entry)
            # PREREG 11:49 entry, item 11 (19:33 UTC): an insufficient contrast enters Holm with p = 1 at the
            # registered family size, gets no adjusted p-value and can never be significant
            pvalues.append(result['primary']['p_improvement'] if sufficient else 1.)
    require(len(contrasts) == FAMILY_SIZE[family], 'the registered family size is fixed')
    holm = m.holm(pvalues, alpha=HOLM_ALPHA)
    for entry, adjusted, rejected in zip(contrasts, holm['adjusted'], holm['rejected']):
        if entry['insufficient']:
            entry.update(holm_adjusted=None, holm_rejected=False, holm_input_p=1., flag='insufficient: not tested')
        else:
            entry.update(holm_adjusted=adjusted, holm_rejected=rejected, holm_input_p=entry['primary']['p_improvement'])
    status = 'registered' if not structural else 'STRUCTURAL-ONLY'
    heads = {c.canonical(_check(v[0])['heads']).decode() for v in tests.values()}
    require(len(heads) == 1, 'the family\'s tests were built or scored at different heads')
    return dict(status=status, structural_only_reasons=sorted(structural), heads=json.loads(next(iter(heads))),
                temperature_flags=flags, calibration_policy=list(next(iter(policies))), calibration_note=CALIBRATION_NOTE,
                schema=REPORT_SCHEMA,
                family=family, registered=not structural, contrasts=contrasts, family_size=len(contrasts),
                replicates=REGISTERED_REPLICATES, seed=REGISTERED_SEED, alpha=HOLM_ALPHA, sessions=sessions,
                resampling_unit=RESAMPLING_UNITS[family])
