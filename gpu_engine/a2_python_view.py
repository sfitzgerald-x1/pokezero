"""The Python ledger view (P) of the December observation-parity check.

P is the production owner-side Python encoder (`pokezero.live_protocol_actor.PythonBackend`: the incremental
`pokezero.showdown` parser backed by `pokezero.belief`), fed ONE seat's own channel and its own request: the same
owner lines, request and requested seats that the wire owning fold (W) receives. It is compared with W on all of the
model tokens it writes (0-22).

- `PythonOwner(readers, owner_side, case)`: one owning stream. `feed(lines)` takes that seat's channel lines since the
  previous boundary (requests excluded); `view(request)` ingests the seat's request and returns the five model
  tensors plus the request's switch targets. Any exception refuses the stream with `PRefused`, and the refusal is
  sticky: every later `feed` or `view` raises the first refusal again. There is no fallback.
- `compare_PW(p_view, w_view)`: every differing cell on tokens 0-22, in the shared `first_diffs` shape.
  Exact, except at most one float32 ULP on the four cumulative writers (`encoder_parity_policy`).
- `ColumnLedger`: per column, the mismatched cells and the first coordinate (`pw_columns.json`).
- `facts_P(owner, view, identity)`: P's per-reader public facts (`a2_records.PublicFacts`).
"""
import hashlib
import json
import zlib

import numpy as np

from . import a2_records

TOKENS = 23
VIEW_SHAPES = dict(numeric_features=((TOKENS, 132), np.float32), categorical_ids=((TOKENS, 41), np.int32),
                   token_type_ids=((TOKENS,), np.int32), attention_mask=((TOKENS,), np.bool_),
                   legal_action_mask=((9,), np.bool_), switch_targets=((5,), np.int32))
# Comparison order; a first difference is reported in this order.
FIELDS = ('admitted', 'token_type_ids', 'attention_mask', 'legal_action_mask', 'switch_targets',
          'categorical_ids', 'numeric_features')
PER_TOKEN = ('token_type_ids', 'attention_mask')
PER_LANE = ('legal_action_mask', 'switch_targets')


class PRefused(Exception):
    """P could not produce a view. `reason` is the first refusal of the stream (sticky)."""
    def __init__(self, reason):
        super().__init__(reason.get('reason', 'P refused'))
        self.reason = dict(reason)


def _owner(owner_side):
    if type(owner_side) is not int or owner_side not in (0, 1):
        raise ValueError('absolute owning side 0 or 1 required')
    return 'p%d' % (owner_side + 1)


def _bindings(readers, python_config):
    """(contract, python_config) from the runner's prepared readers, or from an explicit pair."""
    if python_config is None:
        contract, python_config = readers.contract, readers.python_config
    else:
        contract = readers
    from pokezero.live_protocol_actor import ActorContract
    if type(contract) is not ActorContract:
        raise ValueError('the runner\'s actor contract is required')
    return contract, python_config


class PythonOwner:
    """One owning stream of the production Python encoder over a seat's own channel."""

    def __init__(self, readers, owner_side, case, *, python_config=None):
        self.owner_side, self.owner, self.case = owner_side, _owner(owner_side), str(case)
        self.refusal = None
        self.step = None
        self.history = []
        self.prefix = hashlib.sha256()
        self.request_line = None
        self.request_count = 0
        self.views = 0
        self.battle_id = 'a2-%s-%s' % (self.case, self.owner)
        self.stream_id = zlib.crc32(self.battle_id.encode()) & 0x7fffffff or 1
        self.backend = None
        try:
            from pokezero.live_protocol_actor import PythonBackend
            self.contract, config = _bindings(readers, python_config)
            self.backend = PythonBackend(self.contract, config=config, battle_id=self.battle_id,
                                         owner=self.owner, stream_id=self.stream_id)
        except Exception as error:
            self._record(error, 'construct')

    # -- refusal -------------------------------------------------------------------------------------------------
    def _record(self, error, stage):
        if self.refusal is None:
            self.refusal = dict(source='PYTHON_OWNER', stage=stage, first_step=self.step,
                                reason=type(error).__name__ + ': ' + str(error)[:2000])

    def _refuse(self, error, stage):
        self._record(error, stage)
        raise PRefused(self.refusal)

    def _check(self):
        if self.refusal is not None:
            raise PRefused(self.refusal)

    # -- feeding -------------------------------------------------------------------------------------------------
    def _ingest(self, lines):
        for line in lines:
            self.prefix.update((line + '\n').encode())
        self.history.extend(lines)
        self.backend.ingest(tuple(lines))

    def feed(self, lines, *, step=None):
        """The seat's own channel lines since the previous boundary. Requests are excluded (see `view`)."""
        self._check()
        if step is not None:
            self.step = step
        try:
            if not isinstance(lines, (list, tuple)):
                raise ValueError('literal owner lines required')
            for line in lines:
                if type(line) is not str or not line.startswith('|') or '\n' in line or '\r' in line:
                    raise ValueError('literal single owner protocol lines required')
                if line.startswith('|request|'):
                    raise ValueError('requests enter through view(request), never the public lines')
            if lines:
                self._ingest(list(lines))
        except PRefused:
            raise
        except Exception as error:
            self._refuse(error, 'feed')

    # -- viewing -------------------------------------------------------------------------------------------------
    def view(self, request, *, step=None):
        """P's view at a boundary where this seat is requested: the request is ingested after the public delta
        (once per distinct request), then the production encoder runs. Returns a dict of VIEW_SHAPES arrays plus
        `admitted` (True). A seat with no request, or a `wait` request, has no view (ValueError, not a refusal)."""
        self._check()
        if step is not None:
            self.step = step
        requested, _, _, _ = a2_records.sim_seat(request)
        if not requested:
            raise ValueError('no view for a seat that is not requested')
        try:
            from pokezero.live_protocol_actor import OwnerSnapshot
            line = '|request|' + json.dumps(request)
            if line != self.request_line:
                self._ingest([line])
                self.request_line = line
                self.request_count += 1
            snapshot = OwnerSnapshot(self.contract.namespace, self.battle_id, self.owner, 0, self.stream_id, 0,
                                     tuple(self.history), self.prefix.hexdigest(), self.request_count, line)
            observation, targets = self.backend.encode(snapshot)
            result = {}
            for name, (shape, dtype) in VIEW_SHAPES.items():
                value = np.asarray(targets if name == 'switch_targets' else getattr(observation, name))
                if value.shape != shape:
                    raise ValueError('Python view %s has shape %s, not %s' % (name, value.shape, shape))
                if dtype is np.int32 and (value.dtype.kind not in 'iu' or np.any(value < -1) or np.any(value >= 2**31)):
                    raise ValueError('Python view %s is not an int32 id array' % name)
                if dtype is np.bool_ and value.dtype.kind not in 'bui':
                    raise ValueError('Python view %s is not a mask' % name)
                # numeric: the model input is float32; non-finite values stay visible to compare_PW
                result[name] = value.astype(dtype)
            result['admitted'] = True
            self.views += 1
            return result
        except PRefused:
            raise
        except Exception as error:
            self._refuse(error, 'view')

    def metadata(self):
        return dict(owner=self.owner, case=self.case, prefix_sha256=self.prefix.hexdigest(),
                    request_count=self.request_count, views=self.views,
                    refusal=None if self.refusal is None else dict(self.refusal))

    def close(self):
        if self.backend is not None:
            self.backend.close()


# -- comparison ----------------------------------------------------------------------------------------------------
def _scalar(value):
    value = value.item() if hasattr(value, 'item') else value
    if isinstance(value, float) and not np.isfinite(value):
        return repr(value)          # rows are written with allow_nan=False
    return value


def compare_PW(p_view, w_view):
    """Every differing cell between P and W on tokens 0-22, as `first_diffs` entries
    {view_pair:'PW', field, token, column, p, w}. Per-token 1-D fields carry the token and column None; the lane
    fields (legal_action_mask [9], switch_targets [5]) carry token None and the lane index as column; `admitted`
    carries neither. Numeric cells are float32-exact except the four cumulative writers (at most one ULP); a
    non-finite cell on either side is always a difference."""
    from .encoder_parity_policy import compare_numeric
    diffs = []

    def add(field, token, column, p, w):
        diffs.append(dict(view_pair='PW', field=field, token=token, column=column, p=_scalar(p), w=_scalar(w)))

    p_admit, w_admit = bool(p_view.get('admitted')), bool(w_view.get('admitted'))
    if p_admit != w_admit:
        add('admitted', None, None, p_admit, w_admit)
        return diffs
    for field in FIELDS[1:]:
        shape, dtype = VIEW_SHAPES[field]
        p = np.asarray(p_view[field])
        w = np.asarray(w_view[field])
        if field not in PER_LANE:
            w = w[:TOKENS]
        if p.shape != shape or w.shape != shape:
            raise ValueError('%s: P %s and W %s, %s required' % (field, p.shape, w.shape, shape))
        if field == 'numeric_features':
            bad, _ = compare_numeric(p.astype(np.float32), w.astype(np.float32))
        else:
            bad = p.astype(dtype) != w.astype(dtype)
        for index in np.argwhere(bad):
            index = tuple(int(i) for i in index)
            if field in PER_TOKEN:
                add(field, index[0], None, p[index], w[index])
            elif field in PER_LANE:
                add(field, None, index[0], p[index], w[index])
            else:
                add(field, index[0], index[1], p[index], w[index])
    return diffs


def column_name(field, column):
    """The NUMERIC_* / CATEGORY_* name of a v4 column, or None."""
    names = _column_names()
    return names.get((field, column))


_NAMES = None


def _column_names():
    global _NAMES
    if _NAMES is None:
        from pokezero import showdown as reference
        names = {}
        numeric = []
        for key in dir(reference):
            value = getattr(reference, key)
            if type(value) is not int:
                continue
            if key.startswith('NUMERIC_'):
                try:
                    numeric.append((reference.v4_numeric_index(value), key[8:]))
                except (KeyError, ValueError, IndexError):
                    pass
            elif key.startswith('CATEGORY_') and 0 <= value < 41:
                names.setdefault(('categorical_ids', value), key[9:])
        for index, name in sorted(numeric, key=lambda x: (x[0], x[1].endswith('_OFFSET'), x[1])):
            names.setdefault(('numeric_features', index), name)
        _NAMES = names
    return _NAMES


class ColumnLedger:
    """Per (field, column): mismatched cells and the first coordinate seen, over every compared decision."""

    def __init__(self):
        self.rows = {}

    def add(self, case, step, seat, diffs):
        for d in diffs:
            key = (d['field'], d['column'])
            row = self.rows.get(key)
            if row is None:
                row = self.rows[key] = dict(field=d['field'], column=d['column'], name=None, mismatched_cells=0,
                                            first=dict(case=case, step=step, seat=seat, token=d['token'],
                                                       p=d['p'], w=d['w']))
            row['mismatched_cells'] += 1

    def document(self):
        rows = []
        for key in sorted(self.rows, key=lambda k: (FIELDS.index(k[0]), -1 if k[1] is None else k[1])):
            row = dict(self.rows[key])
            if row['field'] in ('numeric_features', 'categorical_ids'):
                row['name'] = column_name(row['field'], row['column'])
            rows.append(row)
        return dict(schema='pokezero.a2.pw_columns.v1', columns=rows)


# -- public facts --------------------------------------------------------------------------------------------------
def _toid(name):
    return ''.join(ch for ch in str(name or '').lower() if ch.isalnum())


def _columns():
    from pokezero import showdown as s
    v4 = s.v4_numeric_index
    return dict(pp=[v4(s.NUMERIC_OPP_MOVE_PP_OFFSET + i) for i in range(s.BELIEF_MOVE_BUCKET_COUNT)],
                pp_valid=[v4(s.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + i) for i in range(s.BELIEF_MOVE_BUCKET_COUNT)],
                item_held=v4(s.NUMERIC_ITEM_HELD), sleep=[v4(s.NUMERIC_SLEEP_TURNS), v4(s.NUMERIC_REST_SLEEP),
                                                           v4(s.NUMERIC_WAKE_KNOWN)],
                present=v4(s.NUMERIC_PRESENT), move_pp=v4(s.NUMERIC_MOVE_PP_FRACTION),
                primary=s.CATEGORY_PRIMARY, moves=s.CATEGORY_BELIEF_MOVE_OFFSET, buckets=s.BELIEF_MOVE_BUCKET_COUNT)


def facts_P(owner, view, identity):
    """P's public facts at one boundary, as `a2_records.PublicFacts` (reader 'P', observer = the owner's seat).

    `owner` is the PythonOwner whose `view` this is; `identity` carries `physical_species`: ((6 toids), (6 toids)),
    the stable authored order per side, onto which P's Pokemon are mapped by species. Facts come from the production
    belief ledger P encodes from (`PublicBattleBeliefEngine`) and from P's own model columns. A refused owner gives
    facts with only the refusal."""
    observer = owner.owner_side
    empty = (None,) * 6
    if owner.refusal is not None or view is None:
        return a2_records.PublicFacts('P', observer, empty, empty, (None,) * 4,
                                      dict(reason=owner.refusal['reason'] if owner.refusal else 'NO_VIEW',
                                           first_step=owner.refusal['first_step'] if owner.refusal else None))
    c = _columns()
    vocab = owner.backend.env.config.category_vocab
    law = owner.contract.set_posterior_law is not None
    numeric = np.asarray(view['numeric_features']); categorical = np.asarray(view['categorical_ids'])
    beliefs = owner.backend.env._belief_engine.resolved_player_view(owner.owner)
    physical_species = identity['physical_species']

    def token_of(species, tokens):
        code = vocab.encode('species:' + species)
        for t in tokens:
            if numeric[t, c['present']] and int(categorical[t, c['primary']]) == code:
                return t
        return None

    def mon(belief, side, tokens, role):
        species = _toid(belief.species)
        order = [_toid(x) for x in physical_species[side]]
        if species not in order:
            return None, None
        physical = order.index(species)
        shown = _toid(belief.transform_species) if belief.transformed and belief.transform_species else species
        t = token_of(shown, tokens)
        uses = dict(belief.move_uses)
        moves = tuple((_toid(m), int(uses.get(m, uses.get(_toid(m), 0)))) for m in belief.revealed_moves)
        pp_cols, pp_valid = [], []
        for move, _ in moves:
            index = None
            if t is not None:
                code = vocab.encode('belief:possible_move:' + move)
                hits = [i for i in range(c['buckets']) if int(categorical[t, c['moves'] + i]) == code]
                index = hits[0] if hits else None
            pp_cols.append(None if index is None else float(numeric[t, c['pp'][index]]))
            pp_valid.append(None if index is None else bool(numeric[t, c['pp_valid'][index]]))
        copied = tuple(m for m, _ in moves) if belief.transformed else ()
        item_held = float(numeric[t, c['item_held']]) if (t is not None and role == 'opponent' and law) else None
        sleep_cols = tuple(float(numeric[t, k]) for k in c['sleep']) if t is not None else (None, None, None)
        facts = a2_records.MonFacts(
            physical=physical, species=species, moves=moves, pp_cols=tuple(pp_cols), pp_valid_cols=tuple(pp_valid),
            copied_slots=copied, item_held_col=item_held, shown_item=_toid(belief.revealed_item),
            item_removed=bool(belief.item_removed), knocked_mark=None,
            sleep_raw=(int(belief.sleep_turns), int(belief.sleep_skipped_turns), bool(belief.rest_sleep), 0),
            sleep_cols=sleep_cols, status=str(belief.status or ''))
        return physical, facts

    def side_facts(pokemon, side, tokens, role):
        out = [None] * 6
        for belief in pokemon:
            physical, facts = mon(belief, side, tokens, role)
            if physical is not None:
                out[physical] = facts
        return tuple(out)

    own = side_facts(beliefs.self_pokemon, observer, range(1, 7), 'self')
    opponent = side_facts(beliefs.opponent_pokemon, 1 - observer, range(7, 13), 'opponent')
    lanes = tuple(float(numeric[t, c['move_pp']]) if numeric[t, c['present']] else None for t in range(13, 17))
    fields = dict(reader='P', observer=observer, opponent=opponent, own=own, own_move_pp_fraction=lanes, refusal=None)
    if 'active' in a2_records.PublicFacts._fields:
        fields['active'] = None
    return a2_records.PublicFacts(**fields)
