"""Struggle-state comparison annotation, keyed by the stable reply row identity.

The dataset store does not record whether a decision's pre-decision request
offered Struggle alone, and a single legal move lane is not evidence of it
(Choice, Encore and other locks look the same). This module rebuilds that fact
from the same reconstruction evidence that produced the rows, as a separately
pinned artifact. It never changes a stored row, a training target or the
fitting population.

Each annotated decision records:
- availability from the pre-decision request alone: ``ordinary``,
  ``struggle_only`` or ``unknown`` (a refused request is never promoted by its
  eventual label);
- the kind of its raw label: ``struggle``, ``switch``, ``move`` or ``censored``;
- its decision key (seat, turn, kind, ordinal) for membership joins.

The comparison union is every decision labelled Struggle together with every
decision whose request is established Struggle-only, including switches.

Registered annotations are published only from :class:`PreparedAnnotation`
records, which only the two annotation entrances construct:

- human games: the frozen reconstruction of the pre-decision request. The
  identity of the actual source, dex and reconstruction tables is recomputed
  against the dataset's declared binding before and after reconstruction;
- Foul Play games: the actual server request, captured while the archive
  replay is verified by the archive view's own route.

Both entrances, and publication, refuse a declaration that has protected
hold-out membership. Hand-authored tuples can only make a diagnostic
annotation, which registered scoring refuses.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
import re

import numpy as np

from . import v5_reply_contract as c

SCHEMA = 'pokezero.reply.struggle-annotation.v3'
LEGACY_SCHEMA = 'pokezero.reply.legacy-cache-membership.v1'
ORIGINS = ('human', 'fp')
AVAILABILITY = ('ordinary', 'struggle_only', 'unknown')
LABEL_KINDS = ('struggle', 'switch', 'move', 'censored')
DECISION_KINDS = ('move', 'switch')
PROTECTED_ROLES = ('holdout',)
ANNOTATION_ROLES = ('validation',)
MAX_ROWS = 4_000_000
MAX_BYTES = 512 * 1024 * 1024
COLUMNS = ('row_id', 'availability', 'label_kind', 'game', 'seat', 'turn', 'kind', 'decision')
_TOKEN = object()


class AnnotationError(ValueError):
    """Malformed, incomplete, foreign or unverified Struggle-state annotation."""


def require(ok, message):
    if not ok:
        raise AnnotationError(message)


def refuse_protected(dataset):
    """No annotation or registered scoring entrance may open a declaration with hold-out membership."""
    require(not any(g['role'] in PROTECTED_ROLES for g in dataset._declared['games']),
            'declaration has protected hold-out membership; validation-only entrance')


# ---- classification (request evidence only) ---------------------------------------------------------------------

def label_kind(raw_label):
    if raw_label is None:
        return 'censored'
    require(type(raw_label) is str, 'raw label text required')
    if raw_label == 'move struggle':
        return 'struggle'
    if raw_label.startswith('switch '):
        return 'switch'
    require(raw_label.startswith('move '), 'unknown raw label form')
    return 'move'


def availability(request, causes):
    """Struggle-only availability of a reconstructed request; ``unknown`` when refused."""
    if causes:
        return 'unknown'
    require(isinstance(request, dict), 'reconstructed request required')
    if request.get('forceSwitch'):
        return 'ordinary'
    entries = request['active'][0]['moves']
    require(type(entries) is list and entries, 'request move lanes required')
    for entry in entries:
        require(type(entry.get('disabled', False)) is bool and type(entry.get('pp')) is int,
                'typed request move lane required')
    usable = [m for m in entries if not m.get('disabled', False) and m['pp'] > 0]
    only = len(usable) == 1 and usable[0]['id'] == 'struggle'
    require(only or not any(m['id'] == 'struggle' for m in entries), 'mixed Struggle request')
    return 'struggle_only' if only else 'ordinary'


def server_request_availability(request):
    """Struggle-only availability of an actual server request (its lanes may omit PP)."""
    require(isinstance(request, dict), 'server request required')
    if any(request.get('forceSwitch') or ()):
        return 'ordinary'
    entries = request['active'][0]['moves']
    require(type(entries) is list and entries, 'request move lanes required')
    for entry in entries:
        require(type(entry.get('id')) is str and type(entry.get('disabled', False)) in (bool, str),
                'typed request move lane required')
    usable = [m['id'] for m in entries if not m.get('disabled', False)]
    only = usable == ['struggle']
    require(only or not any(m['id'] == 'struggle' for m in entries), 'mixed Struggle request')
    return 'struggle_only' if only else 'ordinary'


def fp_label_kind(request, action):
    """Kind of a recorded archive choice; the request names the move in the chosen lane."""
    require(type(action) is int and 0 <= action < 9, 'recorded action index required')
    if action >= 4:
        return 'switch'
    entries = request['active'][0]['moves']
    require(action < len(entries), 'recorded move lane absent from its request')
    return 'struggle' if entries[action]['id'] == 'struggle' else 'move'


def in_union(avail, kind):
    return kind == 'struggle' or avail == 'struggle_only'


# ---- prepared records -------------------------------------------------------------------------------------------

@dataclass(frozen=True, init=False)
class PreparedAnnotation:
    """Immutable output of one annotation entrance for one declared game."""
    _context: bytes
    _entries: bytes
    _token: object

    def __init__(self, *args, **kwargs):
        raise AnnotationError('prepared annotations come only from the annotation entrances')

    @property
    def context(self):
        return c.document(self._context)

    @property
    def entries(self):
        return [(bytes.fromhex(e[0]),) + tuple(e[1:]) for e in json.loads(self._entries)]

    def __reduce__(self):
        # Records cross process boundaries (parallel annotation) as their sealed bytes;
        # restoration re-verifies that the context's digest binds exactly these entries.
        return (_restore, (self._context, self._entries))


def _restore(context_raw, entries_raw):
    context = c.document(context_raw)
    require(type(entries_raw) is bytes and hashlib.sha256(entries_raw).hexdigest() == context.get('token_sha256')
            and context.get('rows') == len(json.loads(entries_raw)), 'prepared record bytes differ from their seal')
    out = object.__new__(PreparedAnnotation)
    object.__setattr__(out, '_entries', entries_raw)
    object.__setattr__(out, '_token', _TOKEN)
    object.__setattr__(out, '_context', context_raw)
    return out


def restore_prepared(context_raw, entries_raw):
    """Re-open a prepared record persisted by an annotation run (bytes as sealed)."""
    return _restore(context_raw, entries_raw)


def _seal(*, dataset, game, origin, evidence, entries, refused, source_evidence=None):
    """``evidence`` is the route identity every record of one annotation shares;
    ``source_evidence`` holds this game's own pins."""
    rows = []
    for rid, avail, kind, seat, turn, dkind, decision in entries:
        require(type(rid) is bytes and len(rid) == 32 and avail in AVAILABILITY and kind in LABEL_KINDS
                and seat in (0, 1) and type(turn) is int and turn >= 0 and dkind in DECISION_KINDS
                and type(decision) is int and decision >= 0, 'typed annotation entry required')
        rows.append([rid.hex(), avail, kind, seat, turn, dkind, decision])
    out = object.__new__(PreparedAnnotation)
    entries_raw = c.canonical(rows)
    object.__setattr__(out, '_entries', entries_raw)
    object.__setattr__(out, '_token', _TOKEN)
    object.__setattr__(out, '_context', c.canonical(dict(
        token_sha256=hashlib.sha256(entries_raw).hexdigest(), dataset_sha256=dataset.sha256,
        ordinal=game['ordinal'], game_id=game['game_id'], origin=origin, input_sha256=game['input_sha256'],
        evidence=evidence, source_evidence=source_evidence, refused=refused, rows=len(rows))))
    return out


def _resource_value(value):
    from .v5_reply_prepare import _resource_value as reduce
    return reduce(value)


def table_identity(tables):
    """Recompute the actual reconstruction resources, as B's preparation identity does."""
    source = tables.source.metadata.source_hash
    require(type(source) is str and re.fullmatch('[0-9a-f]{16}', source) is not None,
            'native pinned reconstruction source hash required')
    return dict(source_sha256=c.sha({'pinned_source_hash': source}), dex_sha256=c.sha(_resource_value(tables.dex)),
                reconstruction_sha256=c.sha(_resource_value(dict(gen=tables.gen, gender=tables.gender,
                    universes={k: asdict(v) for k, v in tables.universes.items()},
                    move_metadata=tables.source.move_metadata, species_metadata=tables.source.species_metadata))))


def _check_tables(tables, binding):
    actual = table_identity(tables)
    declared = {k: binding['resources'][k] for k in actual}
    require(actual == declared, 'reconstruction resources differ from the declared binding: '
            + ', '.join(k for k in actual if actual[k] != declared[k]))
    return actual


def _declared_game(dataset, ordinal, origin, source_raw):
    refuse_protected(dataset)
    declared = dataset._declared
    c.integer(ordinal, high=len(declared['games'])-1)
    game = declared['games'][ordinal]
    require(game['origin'] == origin and game['role'] in ANNOTATION_ROLES, 'validation game of this origin required')
    require(type(source_raw) is bytes and hashlib.sha256(source_raw).hexdigest() == game['input_sha256'],
            'consumed source metadata differs from declaration')
    return game, c.document(source_raw, max_string=16*1024*1024)


def human_entries(decisions, game, raw_labels):
    """Annotation entries for every candidate decision of one human game (pure)."""
    out = []
    for d in decisions:
        require(type(d['decision']) is int and d['decision'] in raw_labels, 'raw label for every candidate required')
        require(type(d['imputation']) is int and 0 <= d['imputation'] < game['imputations'],
                'candidate imputation outside declaration')
        require(d['imputation'] == 0, 'annotation covers the single scored reconstruction')
        seat = int(d['seat'][1]) - 1
        raw = raw_labels[d['decision']]
        if d['kind'] == 'move':
            kind, avail = label_kind(raw), availability(d['request'], d['causes'])
        else:
            kind = 'switch' if raw is not None else 'censored'
            avail = 'unknown' if d['causes'] else 'ordinary'
        out.append((c.row_id(game['game_id'], seat, d['decision'], 0), avail, kind, seat, int(d['turn']),
                    d['kind'], int(d['decision'])))
    return out


def annotate_source(tables, dataset, ordinal, source_raw):
    """Prepared annotation of one declared human validation game through the frozen route."""
    from . import v5_reply_views as views
    game, source = _declared_game(dataset, ordinal, 'human', source_raw)
    require(source['id'] == game['native_id'] and source['index'] == game['source_index']
            and type(source['log']) is str
            and hashlib.sha256(source['log'].encode()).hexdigest() == game['source_sha256']
            and c.human_content(source['log']) == game['canonical_sha256'], 'human replay content or identity differs')
    binding = dataset._declared['binding']
    before = _check_tables(tables, binding)
    try:
        decisions = views.human_decisions(tables, source, imputations=game['imputations'])
        refused = None
    except views.ViewError as error:
        decisions, refused = [], str(getattr(error, 'cause', None) or error)
    after = _check_tables(tables, binding)
    require(before == after, 'reconstruction resources changed during annotation')
    entries = []
    if decisions:
        points = views.human.decisions(decisions.lines)
        raw = {i: (lab if cen == 'none' else None) for i, (_e, _s, _k, lab, _l, cen, _t) in enumerate(points)}
        entries = human_entries(decisions, game, raw)
    return _seal(dataset=dataset, game=game, origin='human', entries=entries, refused=refused,
                 evidence=dict(route='frozen-reconstruction', resources=before))


class _Recorder:
    """Delegating replay environment that snapshots each round's requests, wire lines and log position."""

    def __init__(self, env):
        object.__setattr__(self, '_env', env)
        object.__setattr__(self, 'rounds', [])

    def __getattr__(self, name):
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)

    def requested_players(self):
        seats = self._env.requested_players()
        self.rounds.append(dict(
            seats=list(seats),
            requests={seat: json.loads(json.dumps(self._env._latest_requests[seat])) for seat in seats},
            wires={seat: self._env.last_request.get(seat) for seat in seats},
            log_position=len(self._env.protocol_lines), turn=int(getattr(self._env, '_latest_turn', 0) or 0)))
        return seats


def capture_fp_rounds(env, bundle):
    """Verify a whole archive game by exact replay, returning every round's actual requests and the log."""
    from . import v5_fp_archive_views as replay
    recorder = _Recorder(env)
    replay.verify_replay_bundle(recorder, bundle)
    require(len(recorder.rounds) == bundle['game']['decision_rounds'], 'one captured request set per replay round')
    return recorder.rounds, list(env.protocol_lines)


def fp_entries(bundle, game, rounds):
    """Annotation entries for every Foul Play decision of one archive game (pure)."""
    foe = bundle['manifest']['fp_seat']
    journal = {entry['round']: entry for entry in bundle['opponent_moves']}
    out = []
    for round_index, snap in enumerate(rounds):
        if foe not in snap['seats']:
            continue
        entry = journal.get(round_index)
        require(entry is not None, 'archive decision without a journal entry')
        request = snap['requests'][foe]
        forced = any(request.get('forceSwitch') or ())
        out.append((c.row_id(game['game_id'], int(foe[1]) - 1, round_index, 0), server_request_availability(request),
                    fp_label_kind(request, entry['action']), int(foe[1]) - 1,
                    int(snap.get('turn', 0)), 'switch' if forced else 'move', round_index))
    require(len(out) == len(journal), 'every journal decision must be a replayed Foul Play round')
    return out


def annotate_fp_source(dataset, ordinal, source_raw, environment, make_env, *, keep_evidence=False):
    """Prepared annotation of one declared archive validation game from its actual replay requests.

    The replay must run under the replay environment the dataset binds (``v5_reply_prepare.ReplayEnvironment``,
    the B5 API): the declaration's ``resources.replay_environment`` is required, ``environment`` is the verified
    binding, and ``make_env(bundle)`` returns an environment created by ``environment.make_env``. The live bridge
    process is required to carry the declared identity before replay and to be the same process afterwards, and
    the identity is recorded in the record's evidence, so an unbound replay cannot produce an annotation.
    ``make_env``'s environment is closed here. With ``keep_evidence`` the captured rounds and protocol log are
    returned beside the record, for agreement checks.
    """
    from . import fp_journal_archive as archive, v5_reply_prepare as prep, v5_reply_views as views
    game, source = _declared_game(dataset, ordinal, 'fp', source_raw)
    require(source['game_id'] == game['native_id'] and source['cluster_index'] == game['source_index']
            and source['split'] == game['role'] and [source['battle_seed'], source['fp_seed']] == game['seed']
            and source['journal_file_sha256'] == game['source_sha256']
            and source.get('trajectory_sha256') == game['trajectory_sha256'], 'archive content, trajectory or seed differs')
    resources = dataset._declared['binding']['resources']
    require('replay_environment' in resources, 'archive replay annotation requires a declared replay environment')
    expected = c.replay_environment(c.document(c.canonical(resources['replay_environment'])))
    require(type(environment) is prep.ReplayEnvironment, 'verified replay environment required')
    bundle = archive.load_replay_bundle(source)
    env = make_env(bundle)
    try:
        process = environment.require_env(env, expected)
        try:
            rounds, log = capture_fp_rounds(env, bundle)
            refused = None
        except views.ViewError as error:     # the archive view refuses the game: it has no rows
            environment.require_process(env, expected, process)
            rounds, log, refused = None, None, str(getattr(error, 'cause', None) or error)
        except Exception as error:
            # The bound simulator rejects a recorded choice during exact replay (the registered trapped-switch
            # rejection only): no request evidence exists past that point, so the game is a counted refusal with
            # no annotated rows; scoring refuses any stored row lacking an annotation.
            environment.require_process(env, expected, process)
            if not prep.simulator_rejection(error):
                raise
            rounds, log, refused = None, None, 'archive_replay_simulator_rejected: ' + str(error)[:160]
        else:
            environment.require_process(env, expected, process)
    finally:
        env.close()
    entries = fp_entries(bundle, game, rounds) if rounds is not None else []
    record = _seal(dataset=dataset, game=game, origin='fp', entries=entries, refused=refused,
                   evidence=dict(route='archive-replay-server-request', replay_environment=expected),
                   source_evidence=dict(base_config_sha256=bundle['manifest']['base_config_sha256'],
                                        journal_file_sha256=source['journal_file_sha256']))
    return (record, dict(rounds=rounds, log=log, bundle=bundle)) if keep_evidence else record


# ---- publication and loading ------------------------------------------------------------------------------------

def _pack(header, rows):
    arrays = dict(header=np.frombuffer(c.canonical(header), np.uint8),
                  row_id=np.stack([np.frombuffer(r[0], np.uint8) for r in rows]) if rows else np.zeros((0, 32), np.uint8),
                  availability=np.asarray([AVAILABILITY.index(r[1]) for r in rows], np.int8),
                  label_kind=np.asarray([LABEL_KINDS.index(r[2]) for r in rows], np.int8),
                  game=np.asarray([r[7] for r in rows], np.int64),
                  seat=np.asarray([r[3] for r in rows], np.int8), turn=np.asarray([r[4] for r in rows], np.int64),
                  kind=np.asarray([DECISION_KINDS.index(r[5]) for r in rows], np.int8),
                  decision=np.asarray([r[6] for r in rows], np.int64))
    require(0 < len(rows) <= MAX_ROWS, 'bounded nonempty annotation required')
    require(len({r[0] for r in rows}) == len(rows), 'duplicate annotated decision')
    buffer = io.BytesIO(); np.savez(buffer, **arrays)
    return buffer.getvalue()


def _wanted(dataset, origin):
    refuse_protected(dataset)
    require(origin in ORIGINS, 'annotation origin required')
    return sorted(g['ordinal'] for g in dataset._declared['games'] if g['role'] in ANNOTATION_ROLES and g['origin'] == origin)


def publish(dataset, records, *, origin):
    """The registered annotation of every declared validation game of ``origin``, from prepared records only."""
    wanted = _wanted(dataset, origin)
    by_ordinal = {}
    for record in records:
        require(isinstance(record, PreparedAnnotation) and getattr(record, '_token', None) is _TOKEN,
                'registered annotations are published only from prepared records')
        ctx = record.context
        require(ctx['dataset_sha256'] == dataset.sha256 and ctx['origin'] == origin
                and hashlib.sha256(record._entries).hexdigest() == ctx['token_sha256'],
                'prepared record belongs to another dataset or origin')
        game = dataset._declared['games'][ctx['ordinal']]
        require(ctx['game_id'] == game['game_id'] and ctx['input_sha256'] == game['input_sha256'],
                'prepared record names a foreign game')
        require(ctx['ordinal'] not in by_ordinal, 'duplicate prepared record')
        by_ordinal[ctx['ordinal']] = record
    require(sorted(by_ordinal) == wanted, 'annotation must cover exactly the declared validation games of its origin')
    rows = []
    evidence = {}
    for ordinal in wanted:
        ctx = by_ordinal[ordinal].context
        evidence.setdefault(c.canonical(ctx['evidence']).decode(), []).append(ordinal)
        for e in by_ordinal[ordinal].entries:
            rid, avail, kind, seat, turn, dkind, decision = e
            game = dataset._declared['games'][ordinal]
            require(rid == c.row_id(game['game_id'], seat, decision, 0), 'annotated row identity differs from its key')
            rows.append((rid, avail, kind, seat, turn, dkind, decision, ordinal))
    require(len(evidence) == 1, 'every record of one annotation must share one evidence identity')
    if origin == 'fp':
        bound = dataset._declared['binding']['resources'].get('replay_environment')
        require(bound is not None and json.loads(next(iter(evidence))).get('replay_environment') == bound,
                'a Foul Play annotation must record the replay environment its dataset binds')
    header = dict(schema=SCHEMA, registered=True, origin=origin, dataset_sha256=dataset.sha256, roles=list(ANNOTATION_ROLES),
                  games=wanted, evidence=json.loads(next(iter(evidence))), rows=len(rows),
                  refused_games=sum(1 for r in by_ordinal.values() if r.context['refused']))
    return _pack(header, rows)


def diagnostic_build(dataset, entries_by_ordinal, *, origin):
    """Hand-authored tuples for fixtures; marked diagnostic, refused by registered scoring."""
    wanted = _wanted(dataset, origin)
    require(sorted(entries_by_ordinal) == wanted, 'annotation must cover exactly the declared validation games of its origin')
    rows = [tuple(e) + (o,) for o in wanted for e in entries_by_ordinal[o]]
    header = dict(schema=SCHEMA, registered=False, origin=origin, dataset_sha256=dataset.sha256,
                  roles=list(ANNOTATION_ROLES), games=wanted, evidence=dict(route='authored-diagnostic'),
                  rows=len(rows), refused_games=0)
    return _pack(header, rows)


def _read(raw, expected_sha256, names):
    from .v5_reply_data import read_arrays
    require(type(raw) is bytes and len(raw) <= MAX_BYTES and hashlib.sha256(raw).hexdigest() == c.digest(expected_sha256),
            'artifact digest differs from its pin')
    try:
        arrays = read_arrays(raw)
    except c.DatasetError as error:
        raise AnnotationError('unreadable bounded artifact') from error
    require(set(arrays) == set(names) | {'header'}, 'complete artifact columns required')
    try:
        header = c.document(arrays['header'].tobytes())
    except c.DatasetError as error:
        raise AnnotationError('malformed artifact header') from error
    require(arrays['header'].dtype == np.uint8 and type(header) is dict, 'artifact header required')
    return header, arrays


class Annotation:
    """A verified annotation; construct only through :func:`load`. All state is private."""
    __slots__ = ('_sha256', '_header', '_index', '_cols', '_token')

    def __setattr__(self, *_):
        raise AttributeError('annotations are immutable')

    @property
    def sha256(self): return self._sha256
    @property
    def header(self): return c.document(self._header)
    @property
    def registered(self): return c.document(self._header)['registered'] is True

    def lookup(self, row_ids):
        """(availability, label kind, union) arrays for each row; refuses an unannotated row."""
        idx = []
        for r in np.asarray(row_ids):
            i = self._index.get(r.tobytes())
            require(i is not None, 'scoring row absent from the Struggle annotation')
            idx.append(i)
        idx = np.asarray(idx, np.int64)
        avail, kind = self._cols['availability'][idx], self._cols['label_kind'][idx]
        union = (kind == LABEL_KINDS.index('struggle')) | (avail == AVAILABILITY.index('struggle_only'))
        return avail.copy(), kind.copy(), union

    def _select(self, games):
        return np.isin(self._cols['game'], [int(g) for g in games])

    def census(self, games, *, roster_ids=frozenset(), legacy=None):
        """The full union census of ``games``: admitted or not, with optional legacy-cache membership."""
        take = self._select(games)
        a, k = self._cols['availability'][take], self._cols['label_kind'][take]
        ids = self._cols['row_id'][take]
        struggle = k == LABEL_KINDS.index('struggle'); only = a == AVAILABILITY.index('struggle_only')
        unknown = a == AVAILABILITY.index('unknown'); union = struggle | only
        in_roster = np.array([r.tobytes() in roster_ids for r in ids], bool) if len(ids) else np.zeros(0, bool)
        out = dict(decisions=int(take.sum()), union=int(union.sum()), labelled_struggle=int(struggle.sum()),
                   labelled_struggle_established=int((struggle & only).sum()),
                   labelled_struggle_unestablished=int((struggle & ~only).sum()),
                   labelled_struggle_unestablished_unknown=int((struggle & unknown).sum()),
                   established_struggle_only=int(only.sum()),
                   established_struggle_only_switch=int((only & (k == LABEL_KINDS.index('switch'))).sum()),
                   established_struggle_only_not_labelled=int((only & ~struggle).sum()),
                   uncertain_availability=int(unknown.sum()), uncertain_outside_union=int((unknown & ~struggle).sum()),
                   union_in_roster=int((union & in_roster).sum()), union_not_in_roster=int((union & ~in_roster).sum()))
        if legacy is not None:
            held = np.array([r.tobytes() in legacy for r in ids], bool) if len(ids) else np.zeros(0, bool)
            out.update(legacy_cache=dict(
                union_held=int((union & held).sum()), union_never_held=int((union & ~held).sum()),
                established_struggle_only_never_held=int((only & ~held).sum()),
                uncertain_outside_union_held=int((unknown & ~struggle & held).sum())))
        return out


def load(raw, *, expected_sha256, dataset_sha256, origin):
    """Verify an annotation's pin, bounded layout, dataset, origin and validation scope."""
    header, arrays = _read(raw, expected_sha256, COLUMNS)
    require(header.get('schema') == SCHEMA and header.get('origin') == origin and type(header.get('registered')) is bool,
            'annotation schema or origin differs')
    require(header.get('dataset_sha256') == dataset_sha256, 'annotation belongs to another dataset')
    require(header.get('roles') == list(ANNOTATION_ROLES), 'annotation must cover the validation role only')
    n = header.get('rows')
    dtypes = dict(row_id=np.uint8, availability=np.int8, label_kind=np.int8, game=np.int64, seat=np.int8,
                  turn=np.int64, kind=np.int8, decision=np.int64)
    require(type(n) is int and arrays['row_id'].shape == (n, 32)
            and all(arrays[k].dtype == d for k, d in dtypes.items())
            and all(arrays[k].shape == (n,) for k in COLUMNS if k != 'row_id'), 'aligned typed annotation columns required')
    require(((arrays['availability'] >= 0) & (arrays['availability'] < len(AVAILABILITY))).all()
            and ((arrays['label_kind'] >= 0) & (arrays['label_kind'] < len(LABEL_KINDS))).all()
            and ((arrays['kind'] >= 0) & (arrays['kind'] < len(DECISION_KINDS))).all(), 'annotation codes out of range')
    require(set(np.unique(arrays['game']).tolist()) <= set(header['games']), 'annotated game outside header')
    index = {r.tobytes(): i for i, r in enumerate(arrays['row_id'])}
    require(len(index) == n, 'duplicate annotated decision')
    out = object.__new__(Annotation)
    cols = {k: np.array(arrays[k]) for k in COLUMNS}
    for v in cols.values():
        v.setflags(write=False)
    for name, value in (('_sha256', expected_sha256), ('_header', c.canonical(header)), ('_index', index),
                        ('_cols', cols), ('_token', _TOKEN)):
        object.__setattr__(out, name, value)
    return out


# ---- legacy-cache membership (for the Struggle line's never-held count) -----------------------------------------

def legacy_membership(dataset, row_ids, *, games, source):
    """Pinned set of annotated decisions present in the incumbent's legacy cache, for ``games``."""
    refuse_protected(dataset)
    require(type(source) is str and 0 < len(source) <= 256, 'membership source description required')
    games = sorted(int(g) for g in games)
    ids = [bytes(r) for r in row_ids]
    require(len(set(ids)) == len(ids), 'duplicate membership row')
    header = dict(schema=LEGACY_SCHEMA, dataset_sha256=dataset.sha256, games=games, source=source, rows=len(ids))
    buffer = io.BytesIO()
    np.savez(buffer, header=np.frombuffer(c.canonical(header), np.uint8),
             row_id=np.stack([np.frombuffer(r, np.uint8) for r in ids]) if ids else np.zeros((0, 32), np.uint8))
    return buffer.getvalue()


def load_legacy_membership(raw, *, expected_sha256, dataset_sha256):
    header, arrays = _read(raw, expected_sha256, ('row_id',))
    require(header.get('schema') == LEGACY_SCHEMA and header.get('dataset_sha256') == dataset_sha256,
            'legacy membership belongs to another dataset')
    require(arrays['row_id'].dtype == np.uint8 and arrays['row_id'].shape == (header.get('rows'), 32),
            'typed membership rows required')
    return dict(sha256=expected_sha256, games=tuple(header['games']), ids=frozenset(r.tobytes() for r in arrays['row_id']))
