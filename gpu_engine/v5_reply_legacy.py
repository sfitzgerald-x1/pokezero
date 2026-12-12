"""Checked prediction producers for the two legacy participants: the deployed incumbent and the matched control.

Both give the guarantees of the v5 served-export producer (``v5_reply_scoring.produce_predictions``):
the row identities of each batch travel with the model outputs computed from that same batch; the
artifact names the session identity, the participant manifest and its served mode; the model artifact
digest (the file bytes) must equal the participant's declared model digest; every batch carries a digest.
Neither producer ever joins a model input to a session row by position.

Deployed incumbent (rule of 11:48 UTC). It is scored as it was served: on its own cached inputs and its
own cached legal mask. A pinned key map joins its cached rows to the session's rows from identity columns
only: the game's source document (tag, source index, replay id and content digest), then (seat, turn,
request kind) inside that game, refused when ambiguous on either side; a joined row must agree on its
label (full label, or the partial flag), after undoing the cache's recorded seed-0 bench permutation. Mask
agreement is NOT required. A row whose label lies outside the incumbent's served mask cannot be scored
for it and is a declared skip (``label_outside_incumbent_served_mask``), excluded from its contrasts for
both sides. Every other row whose served mask differs from the corrected mask carries a cause established
from the v5 pre-decision request (:func:`mask_cause`), for the strict-join sensitivity line. Skips are
declared before any prediction exists (:func:`incumbent_coverage`); at production every join is rechecked
cell by cell, so a key map built by position or for another store is refused.

Integrity and hold-out (PREREG 11:49 entry, item 10). The cache is read once into an immutable checked snapshot
(:class:`CacheInventory`): whole files are hashed, the split column is read first and alone, and no hold-out row's
label, mask or features is ever decoded. The key map's request evidence comes from the frozen route, and the key map
(binding the snapshot digest and the evidence digest) is bound into the scoring session before any prediction.

Matched control. Its inputs are the control's own population (track 4, ``v5_reply_control``): the
``columns()`` arrays whose population and row digests are bound into the registered control binding. A
validation row keeps exactly the bench permutation the trainer selected on (its position in the whole
control block). Rows are taken by verified row identity; each scored row's legal mask and target must
equal the session's after undoing that permutation.

Outputs are emitted as float64 in the store's lane order (move lanes unchanged, switch lanes mapped back through the
permutation, ``out[4 + perm[j]] = model[4 + j]``): the incumbent's raw logits (its float32 forward, converted to
float64: the same values, not the native float32 bytes); the control's float64 logs of the probabilities of track 4's
served-mode routine. The session scores exactly the emitted float64 artifact.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from . import v5_reply_contract as c, v5_reply_metrics as m, v5_reply_scoring as sc

KEYMAP_SCHEMA = 'pokezero.reply.legacy-keymap.v2'
CACHE_COLUMNS = ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal', 'label', 'partial',
                 'replay', 'seat', 'turn', 'kind', 'split')
# The incumbent cache's split codes: 0 train, 1 validation (hash split; 55,182 v11 rows, checked on the real cache),
# 2 strict test. The incumbent's hold-out is scored by its original procedure: these same load_views(shuffle_seed=0)
# cache rows with their slice of the cache permutation (rule of 11:05 UTC). Scoring sessions are validation-only
# until the hold-out release, so the 'holdout' code is unreachable here and must be rechecked at that release.
SPLIT_CODE = {'validation': 1, 'holdout': 2}
CONTROL_ORDERS = ('population', 'fresh')
CONTROL_FRESH_ORDER = sc.CONTROL_FRESH_ORDER   # the validation-only bench-order sensitivity participant
MOVES, SLOTS = 4, 5
CAUSES = ('absent_from_legacy_cache', 'legacy_key_ambiguous', 'legacy_split_differs', 'legacy_label_differs',
          sc.LABEL_OUTSIDE)
MASK_CAUSES = sc.MASK_CAUSES


def require(ok, message):
    sc.require(ok, message)


def permutation(position):
    """The seed-0 bench permutation a cache (or control block) assigned to the row at ``position``."""
    rng = np.random.default_rng(0)
    rng.bit_generator.advance(int(position) * SLOTS)
    return np.argsort(rng.random(SLOTS))


def unpermute_legal(legal, perm):
    out = np.array(legal, bool, copy=True)
    out[MOVES + perm] = np.asarray(legal, bool)[MOVES:MOVES + SLOTS]
    return out


def unpermute_label(label, perm):
    label = int(label)
    return MOVES + int(perm[label - MOVES]) if label >= MOVES else label


def unpermute_logits(logits, perms):
    """Store lane order from model lanes: ``out[:, 4 + perm[j]] = logits[:, 4 + j]`` (dtype kept)."""
    logits = np.asarray(logits)
    out = logits.copy()
    rows = np.arange(len(logits))[:, None]
    out[rows, MOVES + perms] = logits[:, MOVES:MOVES + SLOTS]
    return out


def _session_rows(session):
    st = sc._check(session)
    cols = st['columns']
    take = np.flatnonzero(st['scope'])
    return st, cols, take


def _scalars_sha256(cols, take):
    return sc._sha_arrays(*(cols[k][take] for k in ('row_id', 'game', 'seat', 'turn', 'kind', 'label', 'censor',
                                                    'legal_action_mask')))


def _agree(cols, i, legal, label, partial):
    """Cause when a legacy row's (unpermuted) target or legal mask differs from the session row, else None."""
    from . import v5_reply_views as views
    b_partial = views.CENSORS[int(cols['censor'][i])] in ('cant', 'fainted_before_acting', 'executed_move_substituted')
    b_label = int(cols['label'][i])
    if b_label >= 0:
        if partial or int(label) != b_label:
            return 'legacy_label_differs'
    elif not (b_partial and partial):
        return 'legacy_label_differs'
    if not np.array_equal(np.asarray(legal, bool), np.asarray(cols['legal_action_mask'][i], bool)):
        return 'legacy_legal_differs'
    return None


def _labels_agree(cols, i, label, partial):
    from . import v5_reply_views as views
    b_partial = views.CENSORS[int(cols['censor'][i])] in ('cant', 'fainted_before_acting', 'executed_move_substituted')
    b_label = int(cols['label'][i])
    return (not partial and int(label) == b_label) if b_label >= 0 else (b_partial and partial)


def _label_inside(cols, i, legal):
    label = int(cols['label'][i])
    return bool(legal[label]) if label >= 0 else bool(np.asarray(legal)[:MOVES].any())


# ---- deployed incumbent: cache inventory and key map --------------------------------------------------------------

class CacheInventory:
    """An immutable, checked snapshot of the pinned incumbent caches (PREREG 11:49 entry, item 10).

    ``tags``: {tag: dict(directory=Path, files={column: sha256}, source=(path, sha256))}; ``wanted``: {tag: source
    indices of the scored games}. Each column file is opened ONCE: hashed from that handle (whole-file hashing is
    allowed), its ``split`` column read first and alone, and only non-hold-out rows of the wanted games are then
    copied (never a hold-out row's label, mask or features), after which every file is hashed again from the same
    handle. The pinned source document is read in one pass of one handle: the whole file is hashed and only lines of
    the wanted indices are parsed. Nothing public is mutable; :meth:`verify` recomputes the snapshot digest, which the
    key map (and through it the scoring session) binds before any prediction."""
    __slots__ = ('_tags', '_rows', '_index', '_position', '_identities', '_holdout', '_sha256')

    def __setattr__(self, *_):
        raise AttributeError('the incumbent cache inventory is immutable')

    def __init__(self, tags, *, wanted):
        require(type(tags) is dict and tags and type(wanted) is dict, 'pinned cache tags and wanted games required')
        spec_out, rows, index, position, identities, holdout = {}, {}, {}, {}, {}, {}
        for tag, spec in sorted(tags.items()):
            require(set(spec['files']) == set(CACHE_COLUMNS), 'every cache column must be pinned')
            want = sorted({int(x) for x in wanted.get(tag, ())})
            handles = {k: open(Path(spec['directory'])/f'{k}.npy', 'rb') for k in CACHE_COLUMNS}
            try:
                for k, f in handles.items():
                    require(_handle_sha256(f) == c.digest(spec['files'][k]), f'cache column differs from its pin: {tag}/{k}')
                maps = {k: _memmap(f) for k, f in handles.items()}
                n = len(maps['split'])
                require(all(len(a) == n for a in maps.values()), 'cache columns are not aligned')
                split = np.array(maps['split'])                     # the split-only read, first and alone
                kept = np.flatnonzero(split != SPLIT_CODE['holdout'])
                held = np.flatnonzero(split == SPLIT_CODE['holdout'])
                replay_kept = np.array(maps['replay'][kept])
                # identity only (the game's source index) of hold-out rows: never their label, mask or features
                holdout[tag] = sorted(set(np.array(maps['replay'][held]).tolist()) & set(want)) if len(held) else []
                sel = kept[np.isin(replay_kept, want)]
                rows[tag] = {k: sc._frozen(np.array(maps[k][sel])) for k in CACHE_COLUMNS}
                del maps
                for k, f in handles.items():                       # the same bytes after the copy
                    require(_handle_sha256(f) == c.digest(spec['files'][k]), f'cache column changed while read: {tag}/{k}')
            finally:
                for f in handles.values():
                    f.close()
            position[tag] = sc._frozen(sel.astype(np.int64))
            index[tag] = {}
            for local, (p, r) in enumerate(zip(sel.tolist(), rows[tag]['replay'].tolist())):
                index[tag].setdefault(int(r), []).append((int(p), local))
            src_path, src_sha = spec['source']
            identities[tag] = _source_identities(Path(src_path), c.digest(src_sha), set(want))
            spec_out[tag] = dict(directory=str(spec['directory']), files=dict(sorted(spec['files'].items())),
                                 source=[str(src_path), src_sha], wanted=want)
        for name, value in (('_tags', spec_out), ('_rows', rows), ('_index', index), ('_position', position),
                            ('_identities', identities), ('_holdout', holdout)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, '_sha256', self._digest())

    def _digest(self):
        h = hashlib.sha256(c.canonical(dict(tags=self._tags, holdout=self._holdout,
                                            identities={t: {str(k): list(v) for k, v in sorted(d.items())}
                                                        for t, d in sorted(self._identities.items())},
                                            index={t: {str(k): v for k, v in sorted(d.items())}
                                                   for t, d in sorted(self._index.items())})))
        for tag in sorted(self._rows):
            h.update(sc._sha_arrays(self._position[tag], *(self._rows[tag][k] for k in CACHE_COLUMNS)).encode())
        return h.hexdigest()

    @property
    def sha256(self):
        return self._sha256

    @property
    def tags(self):
        return c.document(c.canonical(self._tags))

    def verify(self):
        """The snapshot's digest, recomputed from its current contents; refused if anything changed in memory."""
        require(self._digest() == self._sha256, 'the incumbent cache snapshot differs from its identity')
        return self._sha256

    def positions(self, tag, replay):
        return np.array([p for p, _ in self._index[tag].get(int(replay), ())], np.int64)

    def holdout_game(self, tag, replay):
        return int(replay) in self._holdout[tag]

    def identity(self, tag, source_index):
        return self._identities[tag].get(int(source_index))

    def row(self, tag, position, columns):
        """Copies of a snapshot row's columns. A position outside the snapshot (any hold-out row) is refused."""
        loc = np.flatnonzero(self._position[tag] == int(position))
        require(len(loc) == 1, 'cache row outside the checked snapshot (hold-out rows are never decoded)')
        j = int(loc[0])
        out = {k: np.array(self._rows[tag][k][j]) for k in columns}
        require(int(self._rows[tag]['split'][j]) != SPLIT_CODE['holdout'], 'hold-out cache rows are never decoded')
        return out


def _handle_sha256(f):
    f.seek(0)
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1 << 24), b''):
        h.update(block)
    return h.hexdigest()


def _memmap(f):
    """A read-only map of an opened .npy file (bounded header; no pickles)."""
    f.seek(0)
    version = np.lib.format.read_magic(f)
    require(version in ((1, 0), (2, 0)), 'unsupported .npy version')
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = reader(f)
    require(not dtype.hasobject and not fortran, 'plain C-order arrays required')
    return np.memmap(f, dtype=dtype, mode='r', offset=f.tell(), shape=shape, order='C')


_INDEX = re.compile(rb'(?<!\\)"index"\s*:\s*(-?\d+)')


def _source_identities(path, sha256, want):
    """{source index: (replay id, log sha256)} for the wanted indices, from ONE pass over one handle: every byte is
    hashed; only lines whose index is wanted are parsed. Refused unless the whole file is the pinned one."""
    out, h = {}, hashlib.sha256()
    with open(path, 'rb') as f:
        for line in f:
            h.update(line)
            if not any(int(x) in want for x in _INDEX.findall(line)):
                continue
            row = json.loads(line)
            if int(row['index']) in want:
                out[int(row['index'])] = (row['id'], hashlib.sha256(str(row['log']).encode()).hexdigest())
    require(h.hexdigest() == sha256, 'cache source differs from its pin')
    return out


def _lanes(request):
    if request is None or any(request.get('forceSwitch') or ()) or not request.get('active'):
        return None, {}
    active = request['active'][0]
    return active.get('moves') or [], {k: active[k] for k in ('trapped', 'maybeTrapped') if active.get(k)}


def mask_cause(store_legal, served_legal, request, causes):
    """Cause of a served-mask difference, from the v5 pre-decision request evidence: (cause, details).

    ``corrected_move_availability``: every lane the incumbent offered and v5 does not is a move whose v5 lane
    has no PP left (``pp_exhausted``) or is restricted with PP left (``restricted``: choice lock, Encore,
    Disable, Torment, Taunt). ``trapping_evidence``: every such lane is a switch and the v5 request carries
    public trapping evidence. ``struggle_state_representation``: v5 establishes a Struggle-only state.
    ``other``: anything else, named in the details.
    """
    from . import v5_reply_struggle as s
    store_legal, served = np.asarray(store_legal, bool), np.asarray(served_legal, bool)
    if np.array_equal(store_legal, served):
        return 'agree', []
    if causes or request is None:
        return 'other', ['v5_request_unavailable']
    moves, flags = _lanes(request)
    if moves is not None and s.availability(request, ()) == 'struggle_only':
        return 'struggle_state_representation', ['v5_struggle_only']
    kinds, details = set(), []
    for j in np.flatnonzero(store_legal != served):
        j = int(j)
        if store_legal[j]:
            kinds.add('other'); details.append(f'lane{j}:offered_by_v5_not_incumbent'); continue
        if j < MOVES:
            entry = moves[j] if moves is not None and j < len(moves) else None
            if entry is None:
                kinds.add('other'); details.append(f'lane{j}:absent_from_v5_request')
            elif entry.get('pp') == 0:
                kinds.add('move'); details.append(f'lane{j}:pp_exhausted')
            elif entry.get('disabled'):
                kinds.add('move'); details.append(f'lane{j}:restricted')
            else:
                kinds.add('other'); details.append(f'lane{j}:usable_in_v5_request')
        else:
            if flags:
                kinds.add('trap'); details.append(f'lane{j}:' + '+'.join(sorted(flags)))
            else:
                kinds.add('other'); details.append(f'lane{j}:switch_without_trap_evidence')
    if kinds == {'move'}:
        return 'corrected_move_availability', details
    if kinds == {'trap'}:
        return 'trapping_evidence', details
    return 'other', details


def frozen_requests(tables, dataset, ordinal, source_raw):
    """{(decision, seat): (request, causes)} of one declared human game through the frozen route, with the
    reconstruction resources rechecked against the declared binding before and after."""
    from . import v5_reply_struggle as s, v5_reply_views as views
    game, source = s._declared_game(dataset, ordinal, 'human', source_raw)
    binding = dataset._declared['binding']
    before = s._check_tables(tables, binding)
    try:
        decisions = views.human_decisions(tables, source, imputations=game['imputations'])
    except views.ViewError:
        decisions = []
    require(s._check_tables(tables, binding) == before, 'reconstruction resources changed during reconstruction')
    return {(int(d['decision']), int(d['seat'][1]) - 1): (d['request'], tuple(d['causes'])) for d in decisions
            if d['imputation'] == 0}


def _evidence_sha256(requests):
    return c.sha({str(g): {f'{d}:{s}': [req, list(causes)] for (d, s), (req, causes) in sorted(v.items())}
                  for g, v in sorted(requests.items())})


@sc.entrance
def incumbent_keymap(session, inventory, *, game_tags, tables=None, sources=None, requests=None):
    """The pinned join of the session's rows to the incumbent's cached rows, from identity columns only.

    ``game_tags`` maps each scored game ordinal to the cache tag of its source (or None when the game was
    never in an incumbent cache). The game's replay id and content are checked against that tag's source
    document at its declared index (read by the checked inventory). Rows are joined by (seat, turn, request kind)
    inside the game; a key shared by two session rows or two cached rows is ambiguous and skipped. A game whose
    cached rows are hold-out rows is skipped whole (``legacy_split_differs``) without decoding them.

    The evidence for each served-mask difference is the v5 pre-decision request. The checked route rebuilds it
    here through :func:`frozen_requests` from ``tables`` and ``sources`` ({ordinal: source bytes});
    ``requests`` (authored) is accepted only from a synthetic session and marks the key map ``authored``. The
    header binds the inventory snapshot and the evidence digest; a registered session binds the key map before
    any prediction and accepts only the frozen route.
    """
    st, cols, take = _session_rows(session)
    require(isinstance(inventory, CacheInventory), 'a pinned incumbent cache inventory is required')
    inventory_sha256 = inventory.verify()
    games = sorted({int(g) for g in cols['game'][take]})
    require(all(g in game_tags for g in games), 'every scored game needs a declared cache tag (or None)')
    declared = sc._declared(st)       # game identity is checked against the tag's pinned source document
    cached_games = [g for g in games if game_tags[g] is not None]
    if requests is None:
        require(tables is not None and type(sources) is dict, 'the frozen route needs the tables and the source documents')
        from . import v5_reply_data as data
        dataset = data.Dataset(st['declared_raw'], hashlib.sha256(st['declared_raw']).hexdigest(), st['binding'])
        require(dataset.sha256 == st['dataset_sha256'], 'session declaration differs from its dataset')
        requests = {g: frozen_requests(tables, dataset, g, sources[g]) for g in cached_games}
        evidence = 'frozen-route'
    else:
        require(tables is None and sources is None and st['purpose'] == 'synthetic',
                'authored request evidence is for synthetic sessions only')
        evidence = 'authored'
    entries, skips = {}, {}
    split = SPLIT_CODE[sc.ROLE]
    for g in games:
        rows = take[cols['game'][take] == g]
        tag = game_tags[g]
        game = declared['games'][g]
        if tag is None:
            for i in rows:
                skips[cols['row_id'][i].tobytes().hex()] = 'absent_from_legacy_cache'
            continue
        require(tag in inventory.tags, 'unknown cache tag')
        if inventory.holdout_game(tag, game['source_index']):
            for i in rows:                                 # hold-out cache rows: never decoded
                skips[cols['row_id'][i].tobytes().hex()] = 'legacy_split_differs'
            continue
        ident = inventory.identity(tag, game['source_index'])
        require(ident is not None and ident[0] == game['native_id'] and ident[1] == game['source_sha256'],
                'game identity differs from its cache tag source document')
        positions = inventory.positions(tag, game['source_index'])
        cached = {}
        for p in positions:
            r = inventory.row(tag, p, ('seat', 'turn', 'kind'))
            cached.setdefault((int(r['seat']), int(r['turn']), int(r['kind'])), []).append(int(p))
        keyed = {}
        for i in rows:
            keyed.setdefault((int(cols['seat'][i]), int(cols['turn'][i]), int(cols['kind'][i])), []).append(int(i))
        for key, members in keyed.items():
            for i in members:
                rid = cols['row_id'][i].tobytes().hex()
                hits = cached.get(key, [])
                if len(members) > 1 or len(hits) > 1:
                    skips[rid] = 'legacy_key_ambiguous'; continue
                if not hits:
                    skips[rid] = 'absent_from_legacy_cache'; continue
                p = hits[0]
                r = inventory.row(tag, p, ('split', 'legal', 'label', 'partial'))
                if int(r['split']) != split:
                    skips[rid] = 'legacy_split_differs'; continue
                perm = permutation(p)
                served = unpermute_legal(r['legal'], perm)
                if not _labels_agree(cols, i, unpermute_label(r['label'], perm) if int(r['label']) >= 0 else -1,
                                     bool(r['partial'])):
                    skips[rid] = 'legacy_label_differs'; continue
                if not _label_inside(cols, i, served):
                    skips[rid] = sc.LABEL_OUTSIDE; continue
                request, causes = requests.get(g, {}).get((int(cols['decision'][i]), int(cols['seat'][i])), (None, ('absent',)))
                cause, details = mask_cause(cols['legal_action_mask'][i], served, request, causes)
                entries[rid] = [tag, p, ''.join('1' if x else '0' for x in served), cause, details]
    header = dict(schema=KEYMAP_SCHEMA, dataset_sha256=st['dataset_sha256'], store_sha256=st['store_sha256'],
                  role=sc.ROLE, inventory_sha256=inventory_sha256, scope_rows_sha256=_scalars_sha256(cols, take),
                  game_tags={str(g): game_tags[g] for g in games}, rows=len(take), evidence=evidence,
                  requests_sha256=_evidence_sha256(requests))
    return c.canonical(dict(header=header, entries=dict(sorted(entries.items())), skips=dict(sorted(skips.items()))))


def read_keymap(raw, *, expected_sha256):
    require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == c.digest(expected_sha256),
            'key map digest differs from its pin')
    doc = c.document(raw, max_bytes=c.MAX_INVENTORY)
    c.keys(doc, ('header', 'entries', 'skips'))
    require(doc['header'].get('schema') == KEYMAP_SCHEMA, 'key map schema differs')
    require(doc['header'].get('evidence') in ('frozen-route', 'authored'), 'key map evidence route required')
    c.digest(doc['header'].get('requests_sha256')); c.digest(doc['header'].get('inventory_sha256'))
    require(all(cause in CAUSES for cause in doc['skips'].values()), 'unknown key-map skip cause')
    require(not set(doc['entries']) & set(doc['skips']), 'a row cannot be both joined and skipped')
    require(all(len(e) == 5 and e[3] in MASK_CAUSES and len(e[2]) == 9 for e in doc['entries'].values()),
            'key-map entries carry the served mask and its cause')
    return doc


def incumbent_coverage(keymap_raw, *, expected_sha256, model_sha256, mode, name=sc.DEPLOYED_INCUMBENT):
    """The incumbent's coverage declaration: exactly the key map's skips, made before any prediction."""
    doc = read_keymap(keymap_raw, expected_sha256=expected_sha256)
    return sc.coverage_declaration(name=name, model_sha256=model_sha256, mode=mode, kind='legacy-incumbent',
                                   skips=sorted([rid, cause] for rid, cause in doc['skips'].items()))


# ---- shared: legacy model loading and forward ------------------------------------------------------------------------

def _band(mode):
    from . import human_reply_train as hr
    require(mode in hr.BANDS, 'legacy human reply models serve a human band mode only (not foulplay)')
    return hr.BANDS.index(mode)


def _forward(model, torch, inputs, band, batch):
    """Raw 9-lane logits of a HumanReply in the store's input layout, one forward per batch."""
    out = []
    with torch.no_grad():
        for lo in range(0, len(inputs['label']), batch):
            sl = slice(lo, lo + batch)
            cat = torch.as_tensor(np.ascontiguousarray(inputs['categorical_ids'][sl]).astype(np.int64))
            num = torch.as_tensor(np.ascontiguousarray(inputs['numeric_features'][sl]).astype(np.float32))
            tt = torch.as_tensor(np.ascontiguousarray(inputs['token_type_ids'][sl]).astype(np.int64))
            att = torch.as_tensor(np.ascontiguousarray(inputs['attention_mask'][sl]).astype(bool))
            b = torch.full((len(cat),), band, dtype=torch.long)
            out.append(model(cat, num, tt, att, band=b).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 9), np.float32)


def _load_base(base_path, base_sha256):
    from pokezero.neural_policy import checkpoint_file_sha256, load_transformer_checkpoint
    require(checkpoint_file_sha256(base_path) == c.digest(base_sha256), 'base checkpoint differs from its binding')
    base, _ = load_transformer_checkpoint(str(base_path), map_location='cpu')
    return base


def _build(torch, base_path, base_sha256, wrapper, state_dict):
    return _build_on(torch, _load_base(base_path, base_sha256), wrapper, state_dict)


class _exact:
    """The incumbent's exact numerics (``human_reply_train.set_exact``) for one forward, restoring the
    process-global settings afterwards so other consumers keep their own (the attention fast path included)."""

    def __init__(self, torch):
        self.torch = torch

    def __enter__(self):
        from . import human_reply_train as hr
        t = self.torch
        self.saved = (t.backends.mha.get_fastpath_enabled(), t.backends.cuda.matmul.allow_tf32,
                      t.backends.cudnn.allow_tf32, t.get_float32_matmul_precision())
        hr.set_exact(t)
        return self

    def __exit__(self, *exc):
        t = self.torch
        fast, tf32, cudnn, precision = self.saved
        t.backends.mha.set_fastpath_enabled(fast); t.backends.cuda.matmul.allow_tf32 = tf32
        t.backends.cudnn.allow_tf32 = cudnn; t.set_float32_matmul_precision(precision)
        return False


SERVED_TOLERANCE = dict(sc.SERVED_TOLERANCE)
SERVED_STORED = 'served_predictions.npy'   # carried in the complete generation's selected.pt
CONTROL_V4_KEYS = ('schema', 'signature', 'registered', 'state_dict', 'generation_sha256', 'predictions_sha256',
                   'wrapper', 'served_predictions_sha256')


def _block_probabilities(net, torch, arrays, band):
    """The selected model's validation probabilities over the control block, by track 4's ONE implementation:
    ``v5_reply_control.served_predictions`` (``human_reply_train.predict(..., band=0, size=2048)`` over one
    ``hr.Store`` of the whole finalized block, validation rows in block order) -- the routine whose output the trainer
    stored. A band other than the served band 0 is diagnostic only (never bounded as scored) and uses the same
    ``predict`` with that band. Returns (validation positions, float32 probabilities in the block's lane order)."""
    from . import human_reply_train as hr, v5_reply_control as vc
    val = np.flatnonzero(np.asarray(arrays['role']) == vc.ROLE_CODES.index('validation'))
    _, embed_tokens = hr.build(torch)
    store = hr.Store(arrays, torch, 'cpu')
    if band == vc.SERVED_BAND:
        probs = vc.served_predictions(net, store, val, torch, embed_tokens)
    else:
        probs = hr.predict(net, store, val, torch, embed_tokens, band=band, size=vc.SERVED_PREDICT_SIZE)
    return val, np.ascontiguousarray(np.asarray(probs, np.float32))


def _npy(array):
    buffer = io.BytesIO(); np.save(buffer, np.ascontiguousarray(array, np.float32), allow_pickle=False)
    return buffer.getvalue()


def _emitted_logs(probs, legal):
    """The control's emitted outputs: float64 logs of the routine's float32 probabilities on the legal lanes (the
    scorer's masked log-softmax of them returns those probabilities, renormalised; the artifact is float64, not the
    routine's float32 bytes), and a finite placeholder on illegal lanes, which are never scored."""
    p = np.asarray(probs, np.float64)
    return np.where(legal, np.log(np.maximum(p, np.finfo(np.float64).tiny)), -1e4)


def served_tolerance(emitted, stored_emitted, legal, *, underflow_rows, scored_forward, band):
    """The registered served tolerance (PREREG 11:49 entry, item 9), measured on WHAT IS SCORED: ``emitted`` are the
    emitted bytes in the session's lane order and ``stored_emitted`` the trainer's stored served-mode predictions put
    through the same emission; both are run through the scorer's own normalisation
    (``v5_reply_metrics.log_probabilities``) over the session's legal mask:

    - max |legal log-probability difference| <= 1e-4;
    - max |legal probability difference| <= 1e-5;
    - zero legal-argmax disagreements (the scorer's argmax: the first largest legal lane).

    ``underflow_rows`` (rows where either side's probability on a legal lane is below float32's smallest normal) are
    refused, never counted equal. No logit bound is claimed: the trainer stores probabilities, not logits.
    ``scored_forward`` records whether these are the predictions actually scored (same forward, band and order)."""
    emitted, stored_emitted, legal = (np.asarray(emitted, np.float64), np.asarray(stored_emitted, np.float64),
                                      np.asarray(legal, bool))
    require(emitted.shape == stored_emitted.shape == legal.shape and emitted.ndim == 2 and emitted.shape[1] == 9,
            'stored validation predictions differ in shape from the emitted ones')
    require(np.isfinite(emitted).all() and np.isfinite(stored_emitted).all() and legal.any(-1).all(),
            'finite emitted and stored predictions over a legal mask required')
    if len(emitted):
        scored, reference = m.log_probabilities(emitted, legal), m.log_probabilities(stored_emitted, legal)
    else:
        scored = reference = np.zeros((0, 9))
    dlog = np.zeros(scored.shape); dprob = np.zeros(scored.shape)      # legal lanes only (illegal lanes are -inf)
    dlog[legal] = np.abs(scored[legal] - reference[legal])
    dprob[legal] = np.abs(np.exp(scored[legal]) - np.exp(reference[legal]))
    masked = lambda x: np.where(legal, x, -np.inf)
    disagree = int((np.argmax(masked(scored), -1) != np.argmax(masked(reference), -1)).sum()) if len(scored) else 0
    out = dict(rows=int(len(emitted)), max_legal_log_probability_difference=float(dlog.max()) if dlog.size else 0.,
               max_legal_probability_difference=float(dprob.max()) if dprob.size else 0.,
               legal_argmax_disagreements=disagree, underflow_rows=int(underflow_rows), bounds=dict(SERVED_TOLERANCE),
               scored_forward=bool(scored_forward), logit_bound=None, stored=SERVED_STORED, band=int(band))
    out['passed'] = bool(out['underflow_rows'] == 0 and disagree == 0
                         and out['max_legal_log_probability_difference'] <= SERVED_TOLERANCE['max_legal_log_probability_difference']
                         and out['max_legal_probability_difference'] <= SERVED_TOLERANCE['max_legal_probability_difference'])
    return out


def _underflow_rows(probs, stored, legal):
    tiny = float(np.finfo(np.float32).tiny)
    return int((np.asarray(legal, bool) & ((np.asarray(probs, np.float64) < tiny)
                                           | (np.asarray(stored, np.float64) < tiny))).any(-1).sum())


def read_selected_generation(run, saved, torch):
    """The trainer's final generation for this control.pt: its digest, completion, signature and selected model,
    and its stored SERVED-mode (band 0) validation predictions, each checked against control.pt v4."""
    from . import v5_reply_train as fit
    require(isinstance(run, (str, Path)) and (Path(run)/fit.POINTER).is_file(), 'the control run directory is required')
    try:
        document, files, digest = fit.read_generation(run)
    except (OSError, ValueError) as error:
        raise sc.ScoringError(f'control run generation unreadable: {type(error).__name__}') from error
    require(digest == saved['generation_sha256'], 'control run generation differs from control.pt')
    require(document.get('complete') is True and document.get('best') is not None, 'control run is not complete')
    require(c.canonical(document['signature']) == c.canonical(saved['signature']), 'generation signature differs from control.pt')
    require(hashlib.sha256(files['predictions.npy']).hexdigest() == saved['predictions_sha256'],
            'stored predictions differ from control.pt')
    selected = torch.load(io.BytesIO(files['selected.pt']), map_location='cpu', weights_only=False)
    # the complete generation's selected.pt carries the exact .npy bytes of the served-mode predictions as a uint8
    # tensor; the generation document carries their digest (track 4, control.pt v4)
    require(type(selected) is dict and 'served_predictions' in selected
            and document.get('served_predictions_sha256') == saved['served_predictions_sha256'],
            'the complete generation does not bind the served-mode predictions of control.pt')
    raw = bytes(selected['served_predictions'].cpu().numpy().tobytes())
    require(hashlib.sha256(raw).hexdigest() == saved['served_predictions_sha256'],
            'the generation\'s stored served-mode predictions differ from control.pt')
    state = saved['state_dict']
    require(set(selected['model']) == set(state) and all(torch.equal(selected['model'][k].cpu(), state[k].cpu()) for k in state),
            'the selected model in the generation differs from control.pt')
    stored = np.load(io.BytesIO(raw), allow_pickle=False)
    require(stored.dtype == np.float32 and stored.ndim == 2 and stored.shape[1] == 9, 'stored predictions must be float32 [n, 9]')
    return stored


def _build_on(torch, base, wrapper, state_dict):
    from . import human_reply_train as hr
    require(wrapper.get('history') is False, 'history wrappers have no checked producer')
    HumanReply, _embed = hr.build(torch)
    model = HumanReply(base, bands=wrapper['bands'], history=False, events=wrapper['events'],
                       ignore_gender=wrapper.get('ignore_gender', False))
    model.load_state_dict(state_dict, strict=True)
    if wrapper.get('ignore_gender', False):
        require(hr.gender_columns_zero(model), 'gender-blind model has nonzero gender columns')
    model.eval()
    return model


def _served_band(wrapper, mode):
    band = _band(mode)
    require(wrapper['bands'] is True or band == 0, 'a wrapper without bands serves the unknown mode only')
    return band


def _checked_participant(st, participant, kind, artifact_raw, mode):
    p = sc._participant(st, participant)
    require(p['kind'] == kind, f'participant is not a {kind} participant')
    require(type(artifact_raw) is bytes and hashlib.sha256(artifact_raw).hexdigest() == p['model_sha256'],
            'model artifact differs from the participant\'s declared model digest')
    require(mode == p['mode'], 'served mode differs from the participant manifest')
    return p


def _emit(session, st, p, producer, export, ids, logits, batch_size, served=None):
    """The artifact: batch digests over exactly the emitted (float64) bytes."""
    sc._check_export(st, p, producer, export)
    logits = np.ascontiguousarray(logits, np.float64)
    batches = []
    for lo in range(0, len(ids), batch_size):
        extra = () if served is None else tuple(x[lo:lo + batch_size] for x in served)
        batches.append(dict(rows=int(len(ids[lo:lo + batch_size])),
                            sha256=sc._sha_arrays(ids[lo:lo + batch_size], logits[lo:lo + batch_size], *extra)))
    header = dict(schema=sc.PREDICTION_SCHEMA, session=session.identity, participant=sc._manifest(p), producer=producer,
                  export=export, batches=batches, rows=int(len(ids)))
    return sc._pack_predictions(header, ids if len(ids) else np.zeros((0, 32), np.uint8),
                                logits if len(logits) else np.zeros((0, 9), np.float32), served=served)


# ---- deployed incumbent producer ---------------------------------------------------------------------------------------

@sc.entrance
def produce_incumbent(session, *, participant, human_pt, report, inventory, keymap, mode, torch, batch_size=512):
    """Incumbent predictions from its own cached inputs, joined to the session's rows by the pinned key map.

    ``human_pt`` and ``report`` are ``(path, sha256)`` pins of the arm's checkpoint file and report; the
    checkpoint file digest is the participant's model digest. ``keymap`` is ``(raw, sha256)``.
    """
    st, cols, take = _session_rows(session)
    from pathlib import Path
    raw = Path(human_pt[0]).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == c.digest(human_pt[1]), 'incumbent checkpoint differs from its pin')
    p = _checked_participant(st, participant, 'legacy-incumbent', raw, mode)
    report_raw = Path(report[0]).read_bytes()
    require(hashlib.sha256(report_raw).hexdigest() == c.digest(report[1]), 'incumbent report differs from its pin')
    from pokezero.neural_policy import checkpoint_file_sha256
    require(checkpoint_file_sha256(human_pt[0]) == json.loads(report_raw)['saved']['sha256'],
            'incumbent checkpoint differs from its report')
    bound = st['incumbent_binding']
    require(bound is not None and bound['keymap_sha256'] == c.digest(keymap[1]),
            'the session did not bind this key map before prediction')
    doc = read_keymap(keymap[0], expected_sha256=keymap[1])
    head = doc['header']
    require(isinstance(inventory, CacheInventory) and inventory.verify() == bound['inventory_sha256'],
            'the incumbent cache snapshot differs from the one the session bound')
    require(head['dataset_sha256'] == st['dataset_sha256'] and head['store_sha256'] == st['store_sha256']
            and head['role'] == sc.ROLE and head['rows'] == len(take)
            and head['scope_rows_sha256'] == _scalars_sha256(cols, take), 'key map was built for another store or rows')
    require(head['inventory_sha256'] == bound['inventory_sha256'], 'key map names another cache inventory')
    covered = take[~p['skip_rows'][take]]
    declared = {k: v for k, v in doc['skips'].items()}
    for i in take:
        rid = cols['row_id'][i].tobytes().hex()
        require((rid in declared) == bool(p['skip_rows'][i]) and (rid in doc['entries']) != bool(p['skip_rows'][i]),
                'participant coverage differs from the key map')
        if p['skip_rows'][i]:
            require(p['skip_causes'][int(i)] == declared[rid], 'declared skip cause differs from the key map')
    split = SPLIT_CODE[sc.ROLE]
    games_declared = sc._declared(st)['games']
    gather = {k: [] for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask')}
    perms, served_masks, causes = [], [], []
    for i in covered:                                      # every join is rechecked cell by cell
        rid = cols['row_id'][i].tobytes().hex()
        tag, pos, served_bits, cause, _details = doc['entries'][rid]
        game = games_declared[int(cols['game'][i])]
        require(head['game_tags'].get(str(int(cols['game'][i]))) == tag, 'key map tag differs for this game')
        r = inventory.row(tag, pos, CACHE_COLUMNS)
        require(int(r['replay']) == int(game['source_index']) and int(r['seat']) == int(cols['seat'][i])
                and int(r['turn']) == int(cols['turn'][i]) and int(r['kind']) == int(cols['kind'][i])
                and int(r['split']) == split, 'cached row identity differs from the session row')
        perm = permutation(pos)
        served = unpermute_legal(r['legal'], perm)
        require(_labels_agree(cols, i, unpermute_label(r['label'], perm) if int(r['label']) >= 0 else -1,
                              bool(r['partial'])), 'cached row label differs from the session row')
        require(''.join('1' if x else '0' for x in served) == served_bits and _label_inside(cols, i, served)
                and (cause == 'agree') == bool(np.array_equal(served, cols['legal_action_mask'][i])),
                'cached served mask differs from the key map')
        for k in gather:
            gather[k].append(r[k])
        perms.append(perm); served_masks.append(served); causes.append(MASK_CAUSES.index(cause))
    inputs = {k: (np.stack(v) if v else np.zeros((0,), np.float32)) for k, v in gather.items()}
    inputs['label'] = np.zeros(len(covered))
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    band = _served_band(saved['wrapper'], mode)
    with _exact(torch):
        model = _build(torch, saved['base_checkpoint'], saved['base_checkpoint_sha256'], saved['wrapper'], saved['state_dict'])
        logits = _forward(model, torch, inputs, band, batch_size) if len(covered) else np.zeros((0, 9), np.float32)
    logits = unpermute_logits(logits, np.stack(perms)) if len(covered) else logits
    require(np.isfinite(logits).all(), 'nonfinite incumbent output')
    ids = np.ascontiguousarray(cols['row_id'][covered], np.uint8)
    require(inventory.verify() == bound['inventory_sha256'], 'the incumbent cache snapshot changed during production')
    export = dict(model='deployed-incumbent', checkpoint_sha256=p['model_sha256'], served_mode=mode, report_sha256=report[1],
                  base_checkpoint_sha256=saved['base_checkpoint_sha256'], inventory_sha256=bound['inventory_sha256'],
                  keymap_sha256=keymap[1], band=band, served_mask='incumbent cached mask (rule of 11:48 UTC)',
                  device='cpu: forward of the incumbent on its cached inputs',
                  inputs='incumbent cached views, seed-0 bench order undone')
    served = (np.stack(served_masks) if served_masks else np.zeros((0, 9), bool),
              np.asarray(causes, np.int8))
    return _emit(session, st, p, 'legacy-incumbent-cache', export, ids, logits, batch_size, served=served)


# ---- matched control producer (track 4 v2 contract) ------------------------------------------------------------------

ROW_ID_BYTES = 32       # v5_reply_contract.row_id: B's sha256 row identity; never truncated


def check_row_ids(row_id):
    """Independently of the control module: exactly B's representation, 2-D uint8 with 32 bytes per row."""
    require(isinstance(row_id, np.ndarray) and row_id.dtype == np.uint8 and row_id.ndim == 2
            and row_id.shape[1] == ROW_ID_BYTES, 'row identities must be 2-D uint8 with 32 bytes per row')
    return row_id


def _unshuffled(arrays, j):
    """A finalized control row with its seed-0 bench order undone (redacted, float32), for a fresh order."""
    from . import human_reply_train as hr
    perm = np.asarray(arrays['bench_perm'][j]); inv = np.argsort(perm)
    out = {}
    for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
        x = np.array(arrays[k][j], copy=True)
        for base in (hr.BENCH, hr.SWITCHES):
            x[base:base + hr.SLOTS] = np.asarray(arrays[k][j])[base + inv]
        if k == 'categorical_ids':
            x[hr.SWITCHES:hr.SWITCHES + hr.SLOTS, hr.SLOT_ID_COL] = np.asarray(arrays[k][j])[hr.SWITCHES:hr.SWITCHES + hr.SLOTS,
                                                                                            hr.SLOT_ID_COL]
        out[k] = x
    label = int(arrays['label'][j])
    out.update(legal=unpermute_legal(arrays['legal'][j], perm), label=unpermute_label(label, perm) if label >= 0 else -1,
               partial=bool(arrays['partial'][j]))
    return out


def sorted_bench_order(rows_by_id):
    """``human_reply_train.shuffle_bench(arrays, 0)`` over redacted rows sorted by row id (bytes ascending).

    The registered hold-out rule for the control (11:05 UTC) and the validation-only fresh-order sensitivity.
    Returns the finalized rows keyed by row id and the digests of the sorted id list and the permutation."""
    from . import human_reply_train as hr
    ids = sorted(rows_by_id)
    if not ids:
        return {}, dict(sorted_row_ids_sha256=hashlib.sha256(b'').hexdigest(), bench_perm_sha256=None)
    rows = [rows_by_id[k] for k in ids]
    arrays = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in ('categorical_ids', 'numeric_features',
                                                                       'token_type_ids', 'attention_mask', 'legal')}
    arrays['label'] = np.asarray([r['label'] for r in rows], np.int64)
    perm = np.asarray(hr.shuffle_bench(arrays, 0), np.int64)
    out = {}
    for j, k in enumerate(ids):
        out[k] = {name: arrays[name][j] for name in ('categorical_ids', 'numeric_features', 'token_type_ids',
                                                      'attention_mask', 'legal')}
        out[k].update(label=int(arrays['label'][j]), partial=rows[j]['partial'], perm=perm[j])
    return out, dict(sorted_row_ids_sha256=hashlib.sha256(b''.join(ids)).hexdigest(),
                     bench_perm_sha256=hashlib.sha256(np.ascontiguousarray(perm).tobytes()).hexdigest())


@sc.entrance
def produce_control(session, *, participant, control_pt, run, pins, pins_sha256, roster, roster_pin, sources, base_checkpoint,
                    mode, torch, extractor=None, showdown_root=None, node=None, encoder=None, order='population',
                    batch_size=512):
    """Matched-control predictions on exactly the inputs it was selected on (track 4's v3 ``control.pt``).

    - ``control_pt`` is ``(raw bytes, sha256)``; its digest is the participant's model digest. Its
      ``signature`` must name ``pins_sha256``, the pinned-record digest supplied here (fixed by the Captain).
    - ``pins`` is that record's path; ``v5_reply_control.read_pins`` verifies it against ``pins_sha256``. Its
      store pins must be the session's store and dataset; ``roster`` is read against its roster pins and
      ``roster_pin`` (the Captain's roster pin document) against ``pin_document_sha256``.
    - BUILD head: in a registered session the control's signature ``build`` (``require_build_head``'s record at
      fit time) and the pinned record's ``build_pin_sha256`` must both be the session's registered BUILD pin.
    - The whole train-then-validation control block is rebuilt from the session store's fit snapshot through
      ``v5_reply_control.materialize`` (frozen A's requests, the incumbent's encoder, its finalization), and
      its row order, population and validation digests must equal the signature's before any scoring.
    - Row identities are checked to be B's 32-byte ids here, independently of the control module, and
      every scored row is taken by verified row identity; its target and legal mask must equal the session's
      after the trainer's bench order is undone.
    - The encoder is ``v5_reply_control.load_encoder(extractor, pins, ...)`` (extractor digest and tables
      checked against the pins); ``encoder=(tables, model)`` is accepted only in a synthetic session.
    - ``order='fresh'`` is the validation-only sensitivity (shuffle_bench over the rows sorted by row id),
      produced only for ``CONTROL_FRESH_ORDER``.
    - Served tolerance (PREREG 11:49 entry, item 9): the control is scored on the CPU recompute of its selected
      model by track 4's own served-mode routine (``v5_reply_control.served_predictions``, band 0). ``run`` is the
      control's run directory; its complete generation (digest, signature, selected model and the served-mode
      predictions carried in ``selected.pt``) must be the one ``control.pt`` v4 names. The bound is measured on the
      EMITTED bytes of every validation row as the scorer normalises them, against the stored served-mode
      predictions put through the same emission and normalisation (:func:`served_tolerance`): above 1e-4 legal
      log-probability, 1e-5 legal probability, any legal-argmax disagreement or any underflow the producer refuses
      and nothing is scored; the three maxima travel with the predictions either way. The trainer stores
      validation predictions only, none for hold-out rows, so the bound applies to validation only.
    """
    from . import v5_reply_control as vc, v5_reply_store as store
    st, cols, take = _session_rows(session)
    raw, sha = control_pt
    require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == c.digest(sha), 'control checkpoint differs from its pin')
    p = _checked_participant(st, participant, 'matched-control', raw, mode)
    require(order in CONTROL_ORDERS, 'control bench order required')
    require((order == 'fresh') == (participant == CONTROL_FRESH_ORDER),
            'the fresh bench order is produced only for the sensitivity participant, the population order otherwise')
    saved = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    require(type(saved) is dict and set(saved) == set(CONTROL_V4_KEYS) and saved['schema'] == vc.SCHEMA
            and saved['schema'].endswith('.v4'),
            'not a v4 matched-control checkpoint (the band-0 served-mode predictions digest is required)')
    c.digest(saved['served_predictions_sha256'])
    signature = saved['signature']
    require(type(signature) is dict and signature.get('schema') == vc.SIGNATURE_SCHEMA, 'control signature required')
    require(signature['pins_sha256'] == c.digest(pins_sha256), 'control was fitted under another pinned record')
    require(bool(saved['registered']) == bool(signature['registered']) == (signature['mode'] == 'registered'),
            'control registration differs from its signature')
    record = vc.read_pins(pins, pins_sha256)
    if st['purpose'] == 'registered':
        require(signature['mode'] == 'registered', 'a registered session scores only the registered control')
        head, head_fit = st['heads']['build'], st['heads']['fit']
        require(type(signature.get('build')) is dict and signature['build'].get('purpose') == 'registered'
                and signature['build'].get('build_pin_sha256') == head['build_pin_sha256']
                and record['build_pin_sha256'] == head['build_pin_sha256'],
                'the control was fitted on a store of another BUILD head than the session\'s')
        require(record['source_archive_sha256'] == head_fit['source_archive_sha256'],
                'the control was fitted from another FIT source archive than the session\'s')
    s_pins = record['store']
    require(s_pins['store_sha256'] == st['store_sha256'] and s_pins['dataset_sha256'] == st['dataset_sha256']
            and s_pins['binding'] == st['binding'], 'the control was fitted on another store')
    require(signature['fitting_receipt']['dataset_sha256'] == st['dataset_sha256']
            and signature['fitting_receipt']['manifest_sha256'] == s_pins['manifest_sha256'],
            'control fitting receipt differs from the session store')
    validation_roster = vc.read_roster(roster, record, roster_pin)
    if encoder is None:
        tables, model = vc.load_encoder(extractor, record, showdown_root=showdown_root, node=node)
    else:
        require(st['purpose'] == 'synthetic', 'a registered session loads the encoder from its pins')
        tables, model = encoder
    snapshot = store.load_store(st['directory'], store_sha256=st['store_sha256'], dataset_sha256=st['dataset_sha256'],
                                expected_binding=st['binding'], purpose='fit', expected_target=st['expected_target'],
                                qualification=st['qualification'])
    try:
        arrays, census = vc.materialize(snapshot, sources, tables=tables, model=model, roster=validation_roster)
    finally:
        snapshot.close()
    check_row_ids(arrays['row_id'])
    for name in ('rows_sha256', 'population_sha256', 'validation_sha256'):
        require(census[name] == signature[name], f'rebuilt control block differs from the signature: {name}')
    require(vc.validation_sha256(arrays) == signature['validation_sha256'], 'rebuilt validation rows differ from the signature')
    declared = sc._declared(st)
    for j in np.flatnonzero(arrays['role'] == vc.ROLE_CODES.index(sc.ROLE)):
        game = declared['games'][int(arrays['game'][j])]
        require(arrays['row_id'][j].tobytes() == c.row_id(game['game_id'], arrays['seat'][j], arrays['decision'][j], 0),
                'control row identity differs from B\'s stable row identity')
    check_row_ids(np.asarray(cols['row_id']))
    index = {r.tobytes(): j for j, r in enumerate(arrays['row_id'])}
    require(len(index) == len(arrays['row_id']), 'duplicate control row')
    covered = take[~p['skip_rows'][take]]
    sel = []
    for i in covered:
        j = index.get(cols['row_id'][i].tobytes())
        require(j is not None, 'covered session row absent from the control block')
        require(int(arrays['role'][j]) == vc.ROLE_CODES.index(sc.ROLE), 'control row role differs from the session')
        sel.append(int(j))
    order_record = None
    if order == 'population':
        rows_in = []
        for j in sel:
            perm = np.asarray(arrays['bench_perm'][j], np.int64)
            label = int(arrays['label'][j])
            rows_in.append(dict({k: arrays[k][j] for k in ('categorical_ids', 'numeric_features', 'token_type_ids',
                                                           'attention_mask', 'legal')},
                                label=label, partial=bool(arrays['partial'][j]), perm=perm))
    else:
        found, order_record = sorted_bench_order({arrays['row_id'][j].tobytes(): _unshuffled(arrays, j) for j in sel})
        rows_in = [found[arrays['row_id'][j].tobytes()] for j in sel]
    for i, r in zip(covered, rows_in):
        require(_agree(cols, i, unpermute_legal(r['legal'], r['perm']),
                       unpermute_label(r['label'], r['perm']) if r['label'] >= 0 else -1, r['partial']) is None,
                'control row target or legal mask differs from the session row')
    inputs = {k: (np.stack([r[k] for r in rows_in]) if rows_in else np.zeros(0))
              for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask')}
    inputs['label'] = np.zeros(len(rows_in))
    base = vc.load_base(base_checkpoint, record)
    band = _served_band(saved['wrapper'], mode)
    stored = read_selected_generation(run, saved, torch)
    served_band = vc.SERVED_BAND
    with _exact(torch):
        net = _build_on(torch, base, saved['wrapper'], saved['state_dict'])
        # ONE call of track 4's routine in the scored band; the bound is on its output when that is the stored band
        val, block_probs = _block_probabilities(net, torch, arrays, band)
        block_legal = np.asarray(arrays['legal'], bool)[val]
        val_perms = np.asarray(arrays['bench_perm'], np.int64)[val]
        session_legal = unpermute_logits(block_legal.astype(np.float64), val_perms) > .5   # the session's lane order
        # the emitted bytes of every validation row of the block, in the session's lane order
        emitted = unpermute_logits(_emitted_logs(block_probs, block_legal), val_perms)
        scored_forward = order == 'population' and band == served_band
        bound_probs = block_probs if band == served_band else _block_probabilities(net, torch, arrays, served_band)[1]
        bound_emitted = emitted if band == served_band else unpermute_logits(_emitted_logs(bound_probs, block_legal),
                                                                              val_perms)
        require(len(stored) == len(val), 'stored served-mode predictions differ in rows from the validation block')
        reproduced = hashlib.sha256(_npy(bound_probs)).hexdigest() == saved['served_predictions_sha256']
        tolerance = served_tolerance(bound_emitted, unpermute_logits(_emitted_logs(stored, block_legal), val_perms),
                                     session_legal, underflow_rows=_underflow_rows(bound_probs, stored, block_legal),
                                     scored_forward=scored_forward, band=served_band)
        require(tolerance['passed'], 'control outside the registered served tolerance: '
                + json.dumps({k: tolerance[k] for k in ('max_legal_log_probability_difference',
                                                        'max_legal_probability_difference', 'legal_argmax_disagreements',
                                                        'underflow_rows', 'rows')}))
        perms = np.stack([r['perm'] for r in rows_in]).astype(np.int64) if rows_in else np.zeros((0, SLOTS), np.int64)
        if order == 'population':
            position = np.searchsorted(val, np.asarray(sel, np.int64))
            require(np.array_equal(val[position], np.asarray(sel, np.int64)), 'scored rows outside the validation block')
            logits = np.array(emitted[position], np.float64)     # exactly the bytes the bound was measured on
        else:
            raw = _forward(net, torch, inputs, band, batch_size) if rows_in else np.zeros((0, 9), np.float32)
            logits = np.asarray(unpermute_logits(raw, perms) if rows_in else raw, np.float64)
    require(np.isfinite(logits).all(), 'nonfinite control output')
    out_ids = np.ascontiguousarray(cols['row_id'][covered], np.uint8)
    export = dict(model='matched-control', checkpoint_sha256=sha, served_mode=mode, signature_sha256=c.sha(signature),
                  pins_sha256=signature['pins_sha256'], mode=signature['mode'], rows_sha256=signature['rows_sha256'],
                  population_sha256=signature['population_sha256'], validation_sha256=signature['validation_sha256'],
                  band=band, order=order, order_record=order_record, generation_sha256=saved['generation_sha256'],
                  predictions_sha256=saved['predictions_sha256'], served_predictions_sha256=saved['served_predictions_sha256'],
                  served_tolerance=tolerance, served_predictions_reproduced_bytes=bool(reproduced),
                  served_tolerance_scope='validation rows only (the trainer stores no hold-out predictions)',
                  device='cpu: recompute of the selected model',
                  bench_perm_sha256=hashlib.sha256(np.ascontiguousarray(perms).tobytes()).hexdigest(),
                  inputs='control block rebuilt through v5_reply_control.materialize; '
                         + ('trainer block bench order' if order == 'population'
                            else 'seed-0 shuffle over rows sorted by row id') + ' undone')
    return _emit(session, st, p, 'matched-control-population', export, out_ids, logits, batch_size)


@sc.entrance
def bench_order_sensitivity(session, bounds, *, replicates=sc.REGISTERED_REPLICATES, seed=sc.REGISTERED_SEED):
    """Validation-only descriptive line: the control under a fresh seed-0 shuffle minus under its population
    permutation, one replay-clustered paired NLL difference on the session's primary rows. Selects nothing."""
    st = sc._check(session)
    require(sc.ROLE == 'validation', 'the bench-order sensitivity is validation-only')
    bounds = sc._bounds(st, session, bounds)
    require(sc.HUMAN_CONTROL in bounds and CONTROL_FRESH_ORDER in bounds, 'both control orders required')
    for name in (sc.HUMAN_CONTROL, CONTROL_FRESH_ORDER):
        require(bounds[name].producer == 'matched-control-population', 'checked control predictions required')
    require(bounds[sc.HUMAN_CONTROL].manifest['model_sha256'] == bounds[CONTROL_FRESH_ORDER].manifest['model_sha256']
            and bounds[sc.HUMAN_CONTROL].manifest['mode'] == bounds[CONTROL_FRESH_ORDER].manifest['mode'],
            'the sensitivity compares one control checkpoint and mode under two bench orders')
    result = sc._paired(st, bounds, CONTROL_FRESH_ORDER, sc.HUMAN_CONTROL, replicates=replicates, seed=seed)
    return dict(line='control bench-order sensitivity (fresh seed-0 shuffle minus population permutation)',
                descriptive=True, selects_nothing=True, role=sc.ROLE, session=session.identity,
                primary=result['primary'], declared_skips=result['declared_skips'])
