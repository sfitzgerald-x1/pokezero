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

Matched control. Its inputs are the control's own population (track 4, ``v5_reply_control``): the
``columns()`` arrays whose population and row digests are bound into the registered control binding. A
validation row keeps exactly the bench permutation the trainer selected on (its position in the whole
control block). Rows are taken by verified row identity; each scored row's legal mask and target must
equal the session's after undoing that permutation.

For both, outputs are raw 9-lane logits in the store's lane order: move lanes unchanged, switch lanes
mapped back through the permutation (``logits[4 + perm[j]] = model[4 + j]``). The session scores them.
"""
from __future__ import annotations

import hashlib
import io
import json

import numpy as np

from . import v5_reply_contract as c, v5_reply_scoring as sc

KEYMAP_SCHEMA = 'pokezero.reply.legacy-keymap.v1'
CACHE_COLUMNS = ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal', 'label', 'partial',
                 'replay', 'seat', 'turn', 'kind', 'split')
# The incumbent cache's split codes: 0 train, 1 validation (hash split; 55,182 v11 rows, checked on the real cache),
# 2 strict test. The incumbent's hold-out is scored by its original procedure: these same load_views(shuffle_seed=0)
# cache rows with their slice of the cache permutation (rule of 11:05 UTC). Scoring sessions are validation-only
# until the hold-out release, so the 'holdout' code is unreachable here and must be rechecked at that release.
SPLIT_CODE = {'validation': 1, 'holdout': 2}
CONTROL_ORDERS = ('population', 'fresh')
CONTROL_FRESH_ORDER = 'matched-control-fresh-order'   # the validation-only bench-order sensitivity participant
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
    """Store lane order from model lanes: ``out[:, 4 + perm[j]] = logits[:, 4 + j]``."""
    logits = np.asarray(logits, np.float32)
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
    """Pinned incumbent caches by tag: column files, each verified against its digest once, opened read-only."""

    def __init__(self, tags):
        """``tags``: {tag: dict(directory=Path, files={column: sha256}, source=(path, sha256))}."""
        from pathlib import Path
        require(type(tags) is dict and tags, 'pinned cache tags required')
        self.tags, self.arrays, self.index = {}, {}, {}
        for tag, spec in sorted(tags.items()):
            require(set(spec['files']) == set(CACHE_COLUMNS), 'every cache column must be pinned')
            arrays = {}
            for column, sha in spec['files'].items():
                path = Path(spec['directory'])/f'{column}.npy'
                require(_file_sha256(path) == c.digest(sha), f'cache column differs from its pin: {tag}/{column}')
                arrays[column] = np.load(path, mmap_mode='r', allow_pickle=False)
            n = len(arrays['label'])
            require(all(len(a) == n for a in arrays.values()), 'cache columns are not aligned')
            src_path, src_sha = spec['source']
            require(_file_sha256(Path(src_path)) == c.digest(src_sha), f'cache source differs from its pin: {tag}')
            replay = np.asarray(arrays['replay'])
            order = np.argsort(replay, kind='stable')
            keys, starts = np.unique(replay[order], return_index=True)
            bounds = list(starts) + [len(order)]
            self.index[tag] = {int(k): order[bounds[j]:bounds[j + 1]] for j, k in enumerate(keys)}
            self.arrays[tag] = arrays
            self.tags[tag] = dict(directory=str(spec['directory']), files=dict(sorted(spec['files'].items())),
                                  source=[str(src_path), src_sha])
        self.sha256 = c.sha(self.tags)

    def positions(self, tag, replay):
        return self.index[tag].get(int(replay), np.zeros(0, np.int64))

    def row(self, tag, position, columns):
        return {k: np.asarray(self.arrays[tag][k][int(position)]) for k in columns}


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def source_identities(sources, wanted):
    """{(tag, source index): (replay id, log sha256)} for the wanted indices of each pinned tag source (jsonl)."""
    out = {}
    for tag, (path, _sha) in sources.items():
        want = {int(i) for t, i in wanted if t == tag}
        if not want:
            continue
        with open(path) as f:
            for text in f:
                row = json.loads(text)
                index = int(row['index'])
                if index in want:
                    out[(tag, index)] = (row['id'], hashlib.sha256(str(row['log']).encode()).hexdigest())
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


@sc.entrance
def incumbent_keymap(session, inventory, *, game_tags, requests):
    """The pinned join of the session's rows to the incumbent's cached rows, from identity columns only.

    ``game_tags`` maps each scored game ordinal to the cache tag of its source (or None when the game was
    never in an incumbent cache). The game's replay id and content are checked against that tag's source
    document at its declared index. Rows are joined by (seat, turn, request kind) inside the game; a key
    shared by two session rows or two cached rows is ambiguous and skipped. ``requests`` maps a game
    ordinal to :func:`frozen_requests` output, the evidence for each served-mask difference.
    """
    st, cols, take = _session_rows(session)
    require(isinstance(inventory, CacheInventory), 'a pinned incumbent cache inventory is required')
    games = sorted({int(g) for g in cols['game'][take]})
    require(all(g in game_tags for g in games), 'every scored game needs a declared cache tag (or None)')
    declared = sc._declared(st)       # game identity is checked against the tag's pinned source document
    lookups = [(game_tags[g], declared['games'][g]['source_index']) for g in games if game_tags[g] is not None]
    identities = source_identities({t: tuple(inventory.tags[t]['source']) for t in inventory.tags}, lookups)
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
        ident = identities.get((tag, int(game['source_index'])))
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
                  role=sc.ROLE, inventory_sha256=inventory.sha256, scope_rows_sha256=_scalars_sha256(cols, take),
                  game_tags={str(g): game_tags[g] for g in games}, rows=len(take))
    return c.canonical(dict(header=header, entries=dict(sorted(entries.items())), skips=dict(sorted(skips.items()))))


def read_keymap(raw, *, expected_sha256):
    require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == c.digest(expected_sha256),
            'key map digest differs from its pin')
    doc = c.document(raw, max_bytes=c.MAX_INVENTORY)
    c.keys(doc, ('header', 'entries', 'skips'))
    require(doc['header'].get('schema') == KEYMAP_SCHEMA, 'key map schema differs')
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
    from . import human_reply_train as hr
    require(wrapper.get('history') is False, 'history wrappers have no checked producer')
    hr.set_exact(torch)
    base = _load_base(base_path, base_sha256)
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
    doc = read_keymap(keymap[0], expected_sha256=keymap[1])
    head = doc['header']
    require(head['dataset_sha256'] == st['dataset_sha256'] and head['store_sha256'] == st['store_sha256']
            and head['role'] == sc.ROLE and head['rows'] == len(take)
            and head['scope_rows_sha256'] == _scalars_sha256(cols, take), 'key map was built for another store or rows')
    require(isinstance(inventory, CacheInventory) and head['inventory_sha256'] == inventory.sha256,
            'key map names another cache inventory')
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
    model = _build(torch, saved['base_checkpoint'], saved['base_checkpoint_sha256'], saved['wrapper'], saved['state_dict'])
    band = _served_band(saved['wrapper'], mode)
    logits = _forward(model, torch, inputs, band, batch_size) if len(covered) else np.zeros((0, 9), np.float32)
    logits = unpermute_logits(logits, np.stack(perms)) if len(covered) else logits
    require(np.isfinite(logits).all(), 'nonfinite incumbent output')
    ids = np.ascontiguousarray(cols['row_id'][covered], np.uint8)
    export = dict(model='deployed-incumbent', checkpoint_sha256=p['model_sha256'], report_sha256=report[1],
                  base_checkpoint_sha256=saved['base_checkpoint_sha256'], inventory_sha256=inventory.sha256,
                  keymap_sha256=keymap[1], band=band, served_mask='incumbent cached mask (rule of 11:48 UTC)',
                  inputs='incumbent cached views, seed-0 bench order undone')
    served = (np.stack(served_masks) if served_masks else np.zeros((0, 9), bool),
              np.asarray(causes, np.int8))
    return _emit(session, st, p, 'legacy-incumbent-cache', export, ids, logits, batch_size, served=served)


# ---- matched control producer ------------------------------------------------------------------------------------------

def _human_block(snapshot, declared):
    """The control block's human rows in the trainer's order: train then validation; per role, games by first
    appearance, each game's rows in store order (``v5_reply_control.population``). Returns per role a list of
    (ordinal, store row indices) and the concatenated row identities and role codes."""
    from . import v5_reply_control as vc
    order, ids, roles = {}, [], []
    for code, role in enumerate(vc.ROLE_CODES):
        n = snapshot.count(role)
        game, rid = [], []
        for lo in range(0, n, sc.CHUNK):
            part = snapshot.batch(role, np.arange(lo, min(n, lo + sc.CHUNK), dtype=np.int64))
            game.append(np.asarray(part['game'])); rid.append(np.asarray(part['row_id'], np.uint8))
        game = np.concatenate(game) if game else np.zeros(0, np.int64)
        rid = np.concatenate(rid) if rid else np.zeros((0, 32), np.uint8)
        seen = []
        for ordinal in sorted(set(game.tolist()), key=lambda o: int(np.flatnonzero(game == o)[0])):
            if declared['games'][int(ordinal)]['origin'] != 'human':
                continue
            rows = np.flatnonzero(game == ordinal)
            seen.append((int(ordinal), rows))
            ids.append(rid[rows]); roles.append(np.full(len(rows), code, np.int64))
        order[role] = seen
    return order, (np.concatenate(ids) if ids else np.zeros((0, 32), np.uint8)), (np.concatenate(roles) if roles else np.zeros(0, np.int64))


def _redacted(value):
    """Row-local part of ``v5_reply_control.columns``: float32 and own-credit redaction (no bench order yet)."""
    from . import human_reply_train as hr, v5_reply_control as vc, v5_reply_views as frozen
    a = {k: np.array(value[k]) for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal')}
    a['numeric_features'] = a['numeric_features'].astype(np.float32)[None]
    hr.redact_own_credit(a['numeric_features'])
    a['numeric_features'] = a['numeric_features'][0]
    label = int(value['label'])
    partial = (int(value['censor']) in [frozen.CENSORS.index(k) for k in vc.PARTIAL]
               and bool(np.asarray(value['legal'])[:MOVES].any()) and label < 0)
    require(partial == bool(value['partial']), 'partial target differs from the three registered classes')
    a.update(label=label, partial=partial)
    return a


def _finalize(value, position):
    """``v5_reply_control.columns`` for one row at its control-block position: the redacted row with the seed-0
    bench permutation of that position (``human_reply_train.shuffle_bench`` draws row by row)."""
    from . import human_reply_train as hr
    r = _redacted(value)
    a = {k: np.asarray(r[k])[None].copy() for k in ('categorical_ids', 'numeric_features', 'token_type_ids',
                                                     'attention_mask', 'legal')}
    perm = permutation(position)
    rows = np.arange(1)[:, None]
    ids = a['categorical_ids'][:, hr.SWITCHES:hr.SWITCHES + hr.SLOTS, hr.SLOT_ID_COL].copy()
    for key in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
        for base in (hr.BENCH, hr.SWITCHES):
            a[key][:, base:base + hr.SLOTS] = a[key][rows, base + perm[None]]
    a['categorical_ids'][:, hr.SWITCHES:hr.SWITCHES + hr.SLOTS, hr.SLOT_ID_COL] = ids
    a['legal'][:, MOVES:] = a['legal'][rows, MOVES + perm[None]]
    label = r['label']
    if label >= MOVES:
        label = MOVES + int(np.argsort(perm)[label - MOVES])
    out = {k: v[0] for k, v in a.items()}
    out.update(label=label, partial=r['partial'], perm=perm)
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
def produce_control(session, *, participant, control_pt, expected_binding, base_checkpoint, sources, tables, model, mode,
                    torch, order='population', batch_size=512):
    """Matched-control predictions on the inputs it was selected on, joined to the session by verified row identity.

    ``control_pt`` is the control's ``(raw bytes, sha256)``; its digest is the participant's model digest.
    ``expected_binding`` is the separately pinned full binding, compared in full. The control block's order
    is re-derived from the session store's fit snapshot and must reproduce the binding's row digest; each
    scored validation game is re-encoded through ``v5_reply_control.reconstruct`` (sources: ``{ordinal: exact
    declared bytes}``; ``tables`` and ``model`` as for the control's own population) and finalized at its
    block position, so a validation row carries exactly the bench order the trainer selected on.

    ``order='fresh'`` is the validation-only sensitivity: the same rows under ``shuffle_bench(arrays, 0)``
    applied to them sorted by row id (the hold-out rule), produced for the ``CONTROL_FRESH_ORDER`` participant.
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
    require(saved.get('schema') == vc.SCHEMA, 'not a matched-control checkpoint')
    require(c.canonical(saved['binding']) == c.canonical(expected_binding),
            'control binding differs from the pinned registered binding')
    binding = saved['binding']
    if st['purpose'] == 'registered':
        require(saved['registered'] is True and binding.get('diagnostic') is None,
                'a registered session scores only the registered control')
    require(binding['store_sha256'] == st['store_sha256'] and binding['dataset_sha256'] == st['dataset_sha256'],
            'the control was fitted on another store')
    declared = sc._declared(st)
    snapshot = store.load_store(st['directory'], store_sha256=st['store_sha256'], dataset_sha256=st['dataset_sha256'],
                                expected_binding=st['binding'], purpose='fit', expected_target=st['expected_target'],
                                qualification=st['qualification'])
    try:
        block, ids, roles = _human_block(snapshot, declared)
        require(vc.rows_sha256(ids, roles) == binding['rows_sha256'], 'control block order differs from its binding')
        n_train = int((roles == 0).sum())
        covered = take[~p['skip_rows'][take]]
        want = {cols['row_id'][i].tobytes(): int(i) for i in covered}
        found, position = {}, n_train
        for ordinal, rows in block[sc.ROLE]:
            part = snapshot.batch(sc.ROLE, rows.astype(np.int64))
            keys = [part['row_id'][k].tobytes() for k in range(len(rows))]
            if any(k in want for k in keys):
                game = declared['games'][ordinal]
                source = sources.get(ordinal)
                require(type(source) is bytes and hashlib.sha256(source).hexdigest() == game['input_sha256'],
                        'exact declared human source bytes required')
                admitted = []
                for k in range(len(rows)):
                    item = {name: part[name][k] for name in c.SCALARS}
                    item['obs'] = {'legal_action_mask': part['legal_action_mask'][k]}
                    admitted.append(item)
                corrected, _ = vc.reconstruct(tables, model, json.loads(source), admitted)
                require(len(corrected) == len(rows), 'row dropped')
                for k, value in enumerate(corrected):
                    if keys[k] in want:
                        require(c.row_id(game['game_id'], value['seat'], value['decision'], 0) == keys[k],
                                'stable row identity differs')
                        found[keys[k]] = _finalize(value, position + k) if order == 'population' else _redacted(value)
            position += len(rows)
    finally:
        snapshot.close()
    require(set(found) == set(want), 'a covered session row is absent from the control block')
    order_record = None
    if order == 'fresh':
        found, order_record = sorted_bench_order(found)
    rows_in = [found[cols['row_id'][i].tobytes()] for i in covered]
    for i, r in zip(covered, rows_in):
        require(_agree(cols, i, unpermute_legal(r['legal'], r['perm']),
                       unpermute_label(r['label'], r['perm']) if r['label'] >= 0 else -1, r['partial']) is None,
                'control row target or legal mask differs from the session row')
    inputs = {k: (np.stack([r[k] for r in rows_in]) if rows_in else np.zeros(0))
              for k in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask')}
    inputs['label'] = np.zeros(len(rows_in))
    net = _build(torch, base_checkpoint, binding['base_checkpoint_sha256'], saved['wrapper'], saved['state_dict'])
    band = _served_band(saved['wrapper'], mode)
    logits = _forward(net, torch, inputs, band, batch_size) if rows_in else np.zeros((0, 9), np.float32)
    logits = unpermute_logits(logits, np.stack([r['perm'] for r in rows_in])) if rows_in else logits
    require(np.isfinite(logits).all(), 'nonfinite control output')
    out_ids = np.ascontiguousarray(cols['row_id'][covered], np.uint8)
    perms = np.stack([r['perm'] for r in rows_in]).astype(np.int64) if rows_in else np.zeros((0, SLOTS), np.int64)
    export = dict(model='matched-control', checkpoint_sha256=sha, binding_sha256=c.sha(binding),
                  registered=bool(saved['registered']), rows_sha256=binding['rows_sha256'], band=band, order=order,
                  bench_perm_sha256=hashlib.sha256(np.ascontiguousarray(perms).tobytes()).hexdigest(),
                  order_record=order_record,
                  inputs='control route re-encoded; ' + ('trainer block bench order' if order == 'population'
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
