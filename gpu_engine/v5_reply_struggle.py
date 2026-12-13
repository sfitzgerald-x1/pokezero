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
# 'inconsistent' (Foul Play only): the request offered Struggle beside another usable move. Counted in the union,
# never refused (PREREG 22:45; the B7 request annotation's `i`). Appended so earlier codes keep their values.
AVAILABILITY = ('ordinary', 'struggle_only', 'unknown', 'inconsistent')
UNION_AVAILABILITY = ('struggle_only', 'inconsistent')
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
    return kind == 'struggle' or avail in UNION_AVAILABILITY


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


FP_DISABLED = ('registered Foul Play Struggle annotations are disabled until rebuilt from the pinned store\'s sealed '
               'request annotations (read_sealed_fp) and pinned (PREREG 11:49 entry, item 12)')


def _restore(context_raw, entries_raw):
    context = c.document(context_raw)
    require(context.get('origin') != 'fp', FP_DISABLED)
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


def annotate_fp_source(dataset, ordinal, source_raw, *args, **kwargs):
    """Prepared annotation of one archive game from a caller's own replay: REFUSED, always.

    The only archive replay route is B's closed batch entrance (``v5_reply_prepare.prepare_archive_batch``), which
    replays in an isolated child and seals each Foul Play record's request annotation in the committed record.
    Track 3 never replays: the Foul Play Struggle annotation is read from those sealed records by
    :func:`read_sealed_fp`. This entrance never constructs or touches a replay environment."""
    raise AnnotationError('Foul Play Struggle annotations are read from the store\'s sealed request annotations '
                          '(read_sealed_fp); no other replay route is accepted')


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
    """The registered annotation of every declared validation game of ``origin``, from prepared records only.
    Foul Play is refused: its annotation is read from the store's sealed request annotations (read_sealed_fp) and
    stays diagnostic until rebuilt from the pinned store and pinned (item 12)."""
    require(origin != 'fp', FP_DISABLED)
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
    refused = [o for o in wanted if by_ordinal[o].context['refused']]
    empty = [o for o in wanted if not by_ordinal[o].context['refused'] and not by_ordinal[o].context['rows']]
    header = dict(schema=SCHEMA, registered=True, origin=origin, dataset_sha256=dataset.sha256, roles=list(ANNOTATION_ROLES),
                  games=wanted, evidence=json.loads(next(iter(evidence))), rows=len(rows),
                  **_game_counts(refused, empty))
    return _pack(header, rows)


def _game_counts(refused, empty):
    """The header's game census: refused games (a verified refusal, never inferred from zero rows) and accepted
    games with no rows, counted separately and named by ordinal."""
    refused, empty = sorted(int(o) for o in refused), sorted(int(o) for o in empty)
    require(not set(refused) & set(empty), 'a game is either refused or accepted')
    return dict(refused_games=len(refused), refused_ordinals=refused, accepted_empty_games=len(empty),
                accepted_empty_ordinals=empty)


def diagnostic_build(dataset, entries_by_ordinal, *, origin, refused=()):
    """Hand-authored tuples for fixtures; marked diagnostic, refused by registered scoring. ``refused`` names the
    authored refused games (each with no entries); every other game without entries is an accepted empty game."""
    wanted = _wanted(dataset, origin)
    require(sorted(entries_by_ordinal) == wanted, 'annotation must cover exactly the declared validation games of its origin')
    require(set(refused) <= set(wanted) and all(not entries_by_ordinal[o] for o in refused),
            'an authored refused game is a declared game without entries')
    rows = [tuple(e) + (o,) for o in wanted for e in entries_by_ordinal[o]]
    header = dict(schema=SCHEMA, registered=False, origin=origin, dataset_sha256=dataset.sha256,
                  roles=list(ANNOTATION_ROLES), games=wanted, evidence=dict(route='authored-diagnostic'),
                  rows=len(rows), **_game_counts(refused, [o for o in wanted if not entries_by_ordinal[o]
                                                            and o not in set(refused)]))
    return _pack(header, rows)


# ---- the Foul Play annotation from the store's sealed request annotations (B7/B8) --------------------------------

SEALED_ROUTE = 'sealed-request-annotation'
SEALED_AVAILABILITY = dict(o='ordinary', s='struggle_only', i='inconsistent')
SEALED_KIND = dict(w='switch', s='struggle', m='move')
REQUEST_FLAGS = ('move_disabled', 'move_pp_zero', 'pp_omitted', 'trapped', 'maybe_trapped')


def read_sealed_fp(directory, *, store_sha256, dataset_sha256, expected_binding, expected_target=None,
                   qualification=None):
    """The Foul Play Struggle annotation, read from the store's sealed request annotations: validation rows only.

    Since B7 every committed Foul Play record of a replay-bound inventory carries the request annotation the replay
    child derived from the request it actually sent (``execution['annotations']``, covered by the record's
    content digest and checked by B's verifier on every load). This reader:

    - refuses protected hold-out membership in the declaration BEFORE the store snapshot is taken;
    - requires the annotation on every Foul Play record and on no human record (record documents only, any role);
    - reads each validation Foul Play record's own rows through the snapshot (``batch('validation', ...)``; no
      other role's rows are ever decoded), re-checks the annotation against those rows
      (``data.check_fp_annotation``), and joins it to them by ``row_ids_sha256`` and by each row's stable id;
    - maps availability ``o/s/i`` to ordinary / struggle_only / inconsistent (counted in the union, never refused)
      and chosen_kind ``w/s/m`` to switch / struggle / move. Request availability decides; the label never does.

    Returns ``(annotation bytes, census)``. The annotation covers exactly the declared validation Foul Play games,
    carries the store's pins as its evidence and is marked diagnostic (``registered=False``): registered Foul Play
    scoring stays refused (FP_DISABLED) until it is rebuilt from the pinned store and pinned."""
    from pathlib import Path
    from . import v5_reply_data as data, v5_reply_store as store
    directory = Path(directory)
    dataset = data.load_dataset(directory/'dataset.json', expected_sha256=dataset_sha256, expected_binding=expected_binding)
    refuse_protected(dataset)          # before any snapshot acquisition
    wanted = _wanted(dataset, 'fp')
    snap = store.load_store(directory, store_sha256=store_sha256, dataset_sha256=dataset_sha256,
                            expected_binding=expected_binding, purpose='inspect', expected_target=expected_target,
                            qualification=qualification)
    try:
        declared = snap.dataset._declared
        records = snap.records
        presence = dict(fp_annotated=0, human_unannotated=0)
        for r in records:
            game = declared['games'][r['ordinal']]
            annotated = type(r['execution']) is dict and 'annotations' in r['execution']
            require(annotated == data.fp_annotated(declared, game) == (game['origin'] == 'fp'),
                    'the sealed request annotation must be on every Foul Play record and on no human record')
            presence['fp_annotated' if annotated else 'human_unannotated'] += 1
        by_ordinal, start, refused, empty = {}, 0, [], []
        flags = {k: 0 for k in REQUEST_FLAGS}
        for r in records:
            if r['split'] != ANNOTATION_ROLES[0]:
                continue
            ordinal = r['ordinal']; game = declared['games'][ordinal]
            stop = start + r['rows']
            if game['origin'] != 'fp':
                start = stop
                continue
            rows = snap.batch(ANNOTATION_ROLES[0], np.arange(start, stop)) if r['rows'] else None
            start = stop
            sealed = r['execution']['annotations']
            require(r['status'] in ('accepted', 'refused'), 'a validation record is accepted or refused')
            if r['status'] == 'refused':           # a verified whole-game refusal (B's verifier: no rows, a cause)
                refused.append(ordinal)
            if rows is None:
                require(all(sealed[k] == '' for k in data.FP_ANNOTATION_CODES), 'annotation of an empty record holds rows')
                if r['status'] == 'accepted':
                    empty.append(ordinal)          # accepted with no decision rows: counted separately
                by_ordinal[ordinal] = []
                continue
            require(r['status'] == 'accepted', 'a refused record holds rows')
            require((rows['game'] == ordinal).all() and (rows['imputation'] == 0).all(),
                    'validation rows of another game or reconstruction')
            data.check_fp_annotation(sealed, rows)
            require(sealed['row_ids_sha256'] == hashlib.sha256(np.ascontiguousarray(rows['row_id']).tobytes()).hexdigest(),
                    'sealed annotation is joined to other rows')
            out = []
            for j in range(r['rows']):
                rid = rows['row_id'][j].tobytes(); seat = int(rows['seat'][j]); decision = int(rows['decision'][j])
                require(rid == c.row_id(game['game_id'], seat, decision, 0), 'stored row identity differs from its key')
                out.append((rid, SEALED_AVAILABILITY[sealed['availability'][j]], SEALED_KIND[sealed['chosen_kind'][j]],
                            seat, int(rows['turn'][j]), DECISION_KINDS[int(rows['kind'][j])], decision))
                for k in REQUEST_FLAGS:
                    flags[k] += sealed[k][j] != '0'
            by_ordinal[ordinal] = out
        require(start == snap.count(ANNOTATION_ROLES[0]), 'validation rows differ from their records')
        require(sorted(by_ordinal) == wanted, 'every declared validation Foul Play game requires its committed record')
        header = dict(schema=SCHEMA, registered=False, origin='fp', dataset_sha256=dataset.sha256,
                      roles=list(ANNOTATION_ROLES), games=wanted,
                      evidence=dict(route=SEALED_ROUTE, store_sha256=store_sha256, manifest_sha256=snap.manifest_sha256,
                                    annotation_schema=data.FP_ANNOTATION_SCHEMA),
                      rows=sum(len(v) for v in by_ordinal.values()), **_game_counts(refused, empty))
        raw = _pack(header, [tuple(e) + (o,) for o in wanted for e in by_ordinal[o]])
    finally:
        snap.close()
    ann = load(raw, expected_sha256=hashlib.sha256(raw).hexdigest(), dataset_sha256=dataset.sha256, origin='fp')
    census = dict(presence, records=len(records), validation_games=len(wanted), request_flags=flags,
                  refused_games=len(refused), accepted_empty_games=len(empty),
                  accepted_games_with_rows=len(wanted) - len(refused) - len(empty), union=ann.census(wanted))
    return raw, census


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
        union = (kind == LABEL_KINDS.index('struggle')) | np.isin(avail, [AVAILABILITY.index(a) for a in UNION_AVAILABILITY])
        return avail.copy(), kind.copy(), union

    def _select(self, games):
        return np.isin(self._cols['game'], [int(g) for g in games])

    def census(self, games, *, roster_ids=frozenset(), legacy=None):
        """The full union census of ``games``: admitted or not, with optional legacy-cache membership."""
        take = self._select(games)
        a, k = self._cols['availability'][take], self._cols['label_kind'][take]
        ids = self._cols['row_id'][take]
        struggle = k == LABEL_KINDS.index('struggle'); only = a == AVAILABILITY.index('struggle_only')
        unknown = a == AVAILABILITY.index('unknown'); mixed = a == AVAILABILITY.index('inconsistent')
        union = struggle | only | mixed
        in_roster = np.array([r.tobytes() in roster_ids for r in ids], bool) if len(ids) else np.zeros(0, bool)
        out = dict(decisions=int(take.sum()), union=int(union.sum()), labelled_struggle=int(struggle.sum()),
                   labelled_struggle_established=int((struggle & only).sum()),
                   labelled_struggle_unestablished=int((struggle & ~only).sum()),
                   labelled_struggle_unestablished_unknown=int((struggle & unknown).sum()),
                   established_struggle_only=int(only.sum()),
                   established_struggle_only_switch=int((only & (k == LABEL_KINDS.index('switch'))).sum()),
                   established_struggle_only_not_labelled=int((only & ~struggle).sum()),
                   inconsistent=int(mixed.sum()), inconsistent_labelled_struggle=int((mixed & struggle).sum()),
                   inconsistent_switch=int((mixed & (k == LABEL_KINDS.index('switch'))).sum()),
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
    require(not (header['registered'] and origin == 'fp'), FP_DISABLED)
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
    require(origin == 'fp' or not (arrays['availability'] == AVAILABILITY.index('inconsistent')).any(),
            'inconsistent availability is a Foul Play request annotation value only')
    require(set(np.unique(arrays['game']).tolist()) <= set(header['games']), 'annotated game outside header')
    counts = {k: header.get(k) for k in ('refused_games', 'refused_ordinals', 'accepted_empty_games', 'accepted_empty_ordinals')}
    require(all(type(counts[k]) is list and all(type(o) is int for o in counts[k]) and counts[k] == sorted(set(counts[k]))
                for k in ('refused_ordinals', 'accepted_empty_ordinals'))
            and counts['refused_games'] == len(counts['refused_ordinals'])
            and counts['accepted_empty_games'] == len(counts['accepted_empty_ordinals'])
            and set(counts['refused_ordinals']) <= set(header['games'])
            and set(counts['accepted_empty_ordinals']) <= set(header['games'])
            and not set(counts['refused_ordinals']) & set(counts['accepted_empty_ordinals']),
            'annotation game census (refused and accepted-empty games) required')
    require(not np.isin(arrays['game'], counts['refused_ordinals'] + counts['accepted_empty_ordinals']).any(),
            'a refused or accepted-empty game holds annotated rows')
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
