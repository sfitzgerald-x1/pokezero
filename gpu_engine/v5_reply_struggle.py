"""Struggle-state comparison annotation, keyed by the stable reply row identity.

The dataset store does not record whether a decision's reconstructed request
offered Struggle alone, and a single legal move lane is not evidence of it
(Choice, Encore and other locks look the same). This module therefore rebuilds
that fact from the same reconstruction route and inputs that produced the
rows. The result is a separately pinned artifact. It never changes a stored
row, a training target or the fitting population.

Each annotated decision records:
- availability from the pre-decision request alone: ``ordinary``,
  ``struggle_only`` or ``unknown`` (a refused request is never promoted by its
  eventual label);
- the kind of its raw label: ``struggle``, ``switch``, ``move`` or ``censored``.

The comparison union is every decision labelled Struggle together with every
decision whose request is established Struggle-only, including switches.
Scoring applies the same union to every model.
"""
from __future__ import annotations

import hashlib
import io
import json

import numpy as np

from . import v5_reply_contract as c

SCHEMA = 'pokezero.reply.struggle-annotation.v1'
AVAILABILITY = ('ordinary', 'struggle_only', 'unknown')
LABEL_KINDS = ('struggle', 'switch', 'move', 'censored')
MAX_ROWS = 4_000_000


class AnnotationError(ValueError):
    """Malformed, incomplete or foreign Struggle-state annotation."""


def require(ok, message):
    if not ok:
        raise AnnotationError(message)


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
    """Struggle-only availability from the request alone; ``unknown`` when refused."""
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


def in_union(avail, kind):
    return kind == 'struggle' or avail == 'struggle_only'


def annotate_human_game(decisions, game, raw_labels):
    """Annotate every candidate decision of one declared human game.

    ``decisions`` is the frozen route's candidate sequence for the game's
    declared imputations; ``raw_labels`` maps a decision ordinal to the raw label
    before any censoring (``None`` when the raw decision carries no choice).
    """
    require(game['origin'] == 'human', 'human game declaration required')
    out = []
    for d in decisions:
        require(type(d['decision']) is int and d['decision'] in raw_labels, 'raw label for every candidate required')
        require(type(d['imputation']) is int and 0 <= d['imputation'] < game['imputations'],
                'candidate imputation outside declaration')
        seat = int(d['seat'][1]) - 1
        kind = label_kind(raw_labels[d['decision']]) if d['kind'] == 'move' else (
            'switch' if raw_labels[d['decision']] is not None else 'censored')
        avail = availability(d['request'], d['causes']) if d['kind'] == 'move' else (
            'unknown' if d['causes'] else 'ordinary')
        out.append((c.row_id(game['game_id'], seat, d['decision'], d['imputation']), avail, kind))
    return out


def annotate_source(tables, dataset, ordinal, source_raw):
    """Annotate one declared human game from its pinned source bytes through the frozen route.

    The source checks are the preparation's own: the consumed metadata digest,
    native identity, source index, raw log digest and canonical content.
    """
    from . import v5_reply_views as views
    declared = dataset._declared
    c.integer(ordinal, high=len(declared['games'])-1)
    game = declared['games'][ordinal]
    require(game['origin'] == 'human', 'human game required')
    require(type(source_raw) is bytes and hashlib.sha256(source_raw).hexdigest() == game['input_sha256'],
            'consumed source metadata differs from declaration')
    source = c.document(source_raw, max_string=16*1024*1024)
    require(source['id'] == game['native_id'] and source['index'] == game['source_index']
            and type(source['log']) is str
            and hashlib.sha256(source['log'].encode()).hexdigest() == game['source_sha256']
            and c.human_content(source['log']) == game['canonical_sha256'], 'human replay content or identity differs')
    try:
        decisions = views.human_decisions(tables, source, imputations=game['imputations'])
    except views.ViewError:
        return []          # a refused game emits no rows; nothing can be scored from it
    points = views.human.decisions(decisions.lines)
    raw = {i: (label if censor == 'none' else None) for i, (_e, _s, _k, label, _l, censor, _t) in enumerate(points)}
    return annotate_human_game(decisions, game, raw)


def build(dataset, entries_by_ordinal, *, roles, reconstruction):
    """Assemble the pinned artifact from per-game annotations.

    ``entries_by_ordinal`` must contain every declared human game of ``roles``,
    and nothing else. ``reconstruction`` names the frozen route that produced
    the evidence; it must equal the dataset binding's reconstruction pin.
    """
    declared = dataset._declared
    require(type(roles) in (list, tuple) and roles and set(roles) <= {'validation', 'holdout'}
            and len(set(roles)) == len(roles), 'scoring roles required')
    require(reconstruction == declared['binding']['resources']['reconstruction_sha256'],
            'annotation must come from the dataset reconstruction route')
    wanted = sorted(g['ordinal'] for g in declared['games'] if g['role'] in roles and g['origin'] == 'human')
    require(sorted(entries_by_ordinal) == wanted, 'annotation must cover exactly the declared human games of its roles')
    ids, avail, kinds, ordinals = [], [], [], []
    for ordinal in wanted:
        for rid, a, k in entries_by_ordinal[ordinal]:
            ids.append(np.frombuffer(rid, np.uint8)); avail.append(AVAILABILITY.index(a)); kinds.append(LABEL_KINDS.index(k))
            ordinals.append(ordinal)
    require(0 < len(ids) <= MAX_ROWS, 'bounded nonempty annotation required')
    arrays = dict(row_id=np.stack(ids), availability=np.asarray(avail, np.int8), label_kind=np.asarray(kinds, np.int8),
                  game=np.asarray(ordinals, np.int64))
    require(len({r.tobytes() for r in arrays['row_id']}) == len(ids), 'duplicate annotated decision')
    header = dict(schema=SCHEMA, dataset_sha256=dataset.sha256, roles=list(roles), games=wanted,
                  reconstruction_sha256=reconstruction, rows=len(ids))
    buffer = io.BytesIO()
    np.savez(buffer, header=np.frombuffer(c.canonical(header), np.uint8), **arrays)
    return buffer.getvalue()


class Annotation:
    """A verified annotation; construct only through :func:`load`."""
    __slots__ = ('sha256', 'header', '_index', '_avail', '_kind', '_game')

    def lookup(self, row_ids):
        """(availability, label kind, union) for each row; refuses an unannotated row."""
        idx = []
        for r in np.asarray(row_ids):
            i = self._index.get(r.tobytes())
            require(i is not None, 'scoring row absent from the Struggle annotation')
            idx.append(i)
        idx = np.asarray(idx, np.int64)
        avail, kind = self._avail[idx], self._kind[idx]
        union = (kind == LABEL_KINDS.index('struggle')) | (avail == AVAILABILITY.index('struggle_only'))
        return avail, kind, union

    def census(self, games):
        """Union and uncertain counts over all annotated decisions of ``games`` (admitted or not)."""
        games = set(int(g) for g in games)
        take = np.isin(self._game, list(games)) if games else np.zeros(len(self._avail), bool)
        a, k = self._avail[take], self._kind[take]
        struggle = k == LABEL_KINDS.index('struggle')
        only = a == AVAILABILITY.index('struggle_only')
        unknown = a == AVAILABILITY.index('unknown')
        return dict(decisions=int(take.sum()), union=int((struggle | only).sum()), labelled_struggle=int(struggle.sum()),
                    established_struggle_only=int(only.sum()),
                    established_struggle_only_switch=int((only & (k == LABEL_KINDS.index('switch'))).sum()),
                    labelled_struggle_unestablished=int((struggle & unknown).sum()),
                    uncertain_availability=int(unknown.sum()))


def load(raw, *, expected_sha256, dataset_sha256, role):
    """Verify an annotation's pin, schema, dataset and role scope."""
    require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == c.digest(expected_sha256),
            'annotation digest differs from its pin')
    try:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            require(set(z.files) == {'header', 'row_id', 'availability', 'label_kind', 'game'},
                    'complete annotation columns required')
            header = json.loads(z['header'].tobytes())
            arrays = {k: z[k] for k in ('row_id', 'availability', 'label_kind', 'game')}
    except (OSError, ValueError, KeyError) as error:
        raise AnnotationError('unreadable annotation') from error
    require(type(header) is dict and header.get('schema') == SCHEMA, 'annotation schema differs')
    require(header.get('dataset_sha256') == dataset_sha256, 'annotation belongs to another dataset')
    require(role in header.get('roles', ()), 'annotation does not cover the scoring role')
    n = header.get('rows')
    require(type(n) is int and arrays['row_id'].shape == (n, 32) and arrays['row_id'].dtype == np.uint8
            and all(arrays[k].shape == (n,) for k in ('availability', 'label_kind', 'game')),
            'aligned annotation columns required')
    require(((arrays['availability'] >= 0) & (arrays['availability'] < len(AVAILABILITY))).all()
            and ((arrays['label_kind'] >= 0) & (arrays['label_kind'] < len(LABEL_KINDS))).all(),
            'annotation codes out of range')
    require(set(np.unique(arrays['game']).tolist()) <= set(header['games']), 'annotated game outside header')
    index = {r.tobytes(): i for i, r in enumerate(arrays['row_id'])}
    require(len(index) == n, 'duplicate annotated decision')
    out = object.__new__(Annotation)
    out.sha256 = expected_sha256; out.header = header; out._index = index
    out._avail = arrays['availability'].astype(np.int64); out._kind = arrays['label_kind'].astype(np.int64)
    out._game = arrays['game']
    return out
