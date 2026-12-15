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
- `facts_P(owner, view, physical_species, catalog, ...)`: P's per-reader public facts (`a2_records.PublicFacts`).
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


# The runner's lifecycle file (p_lifecycle.jsonl): every PythonOwner event as it happens; None: kept in memory only.
LIFECYCLE_SINK = {'stream': None}


def _config_sha(config):
    """Content digest of the Python owner's configuration (a2_digest over its lowered fields); None if unhashable."""
    from . import a2_digest
    try:
        return a2_digest.digest('python_config', a2_digest.lower(config))
    except Exception:
        return None


class PythonOwner:
    """One owning stream of the production Python encoder over a seat's own channel."""

    def __init__(self, readers, owner_side, case, *, python_config=None, allow_undeclared=False):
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
        from .a2_python_constructed import consuming, install_dex_probe
        install_dex_probe()
        # The ordered lifecycle of this stream (replay contract): init, then feed / request / view in call order,
        # refuse once, every later call on the refused stream, and close. lifecycle_sha256() digests it.
        self.lifecycle = []
        config_sha = None
        try:
            from pokezero import live_protocol_actor
            # The comparison's reference-only Python view where the tree has one (it alone may encode under a declared
            # set-posterior law, and no actor can take it); the production backend otherwise.
            PythonBackend = getattr(live_protocol_actor, 'PythonReferenceBackend', live_protocol_actor.PythonBackend)
            self.contract, config = _bindings(readers, python_config)
            if not allow_undeclared:
                # P reads the declared set source W and D read: a plain configuration would load the checkout's own
                # default source instead.
                from pokezero import local_showdown
                declared = getattr(local_showdown, 'DeclaredSourceConfig', None)
                if declared is None or not any(base is declared for base in type(config).__mro__):
                    raise ValueError('the Python view requires a DeclaredSourceConfig (the declared set source)')
            config_sha = _config_sha(config)
            with consuming(self):
                self.backend = PythonBackend(self.contract, config=config, battle_id=self.battle_id,
                                             owner=self.owner, stream_id=self.stream_id)
            from .a2_python_constructed import instrument_env
            instrument_env(self)
        except Exception as error:
            self._record(error, 'construct')
        self._event(dict(event='init', case=self.case, owner=self.owner, battle_id=self.battle_id,
                                   stream_id=self.stream_id, config_sha256=config_sha,
                                   refused=self.refusal is not None))

    # -- refusal -------------------------------------------------------------------------------------------------
    def _record(self, error, stage):
        if self.refusal is None:
            self.refusal = dict(source='PYTHON_OWNER', stage=stage, first_step=self.step,
                                reason=type(error).__name__ + ': ' + str(error)[:2000])

    def _refuse(self, error, stage):
        first = self.refusal is None
        self._record(error, stage)
        if first:
            self._event(dict(event='refuse', stage=stage, step=self.step, reason=self.refusal['reason']))
        raise PRefused(self.refusal)

    def _check(self, call, step):
        if self.refusal is not None:
            self._event(dict(event='refused_' + call, step=step))
            raise PRefused(self.refusal)

    # -- feeding -------------------------------------------------------------------------------------------------
    def _ingest(self, lines):
        for line in lines:
            self.prefix.update((line + '\n').encode())
        self.history.extend(lines)
        self.backend.ingest(tuple(lines))

    def feed(self, lines, *, step=None):
        """The seat's own channel lines since the previous boundary. Requests are excluded (see `view`)."""
        self._check('feed', step)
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
                from .a2_python_constructed import consuming
                with consuming(self):
                    self._ingest(list(lines))
            self._event(dict(event='feed', step=self.step, lines=len(lines),
                                       prefix_sha256=self.prefix.hexdigest()))
        except PRefused:
            raise
        except Exception as error:
            self._refuse(error, 'feed')

    # -- viewing -------------------------------------------------------------------------------------------------
    def view(self, request, *, step=None):
        """P's view at a boundary where this seat is requested: the request is ingested after the public delta
        (once per distinct request), then the production encoder runs. Returns a dict of VIEW_SHAPES arrays plus
        `admitted` (True). A seat with no request, or a `wait` request, has no view (ValueError, not a refusal)."""
        self._check('view', step)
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
                self._event(dict(event='request', step=self.step, request_count=self.request_count,
                                           request_sha256=hashlib.sha256(line.encode()).hexdigest()))
            snapshot = OwnerSnapshot(self.contract.namespace, self.battle_id, self.owner, 0, self.stream_id, 0,
                                     tuple(self.history), self.prefix.hexdigest(), self.request_count, line)
            from .a2_python_constructed import consuming
            with consuming(self):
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
            from .a2_digest import leaves_digest
            self._event(dict(event='view', step=self.step,
                                       view_sha256=leaves_digest({k: v for k, v in result.items() if k != 'admitted'})))
            return result
        except PRefused:
            raise
        except Exception as error:
            self._refuse(error, 'view')

    def metadata(self):
        return dict(owner=self.owner, case=self.case, prefix_sha256=self.prefix.hexdigest(),
                    request_count=self.request_count, views=self.views,
                    refusal=None if self.refusal is None else dict(self.refusal),
                    battle_id=self.battle_id, stream_id=self.stream_id,
                    lifecycle_events=len(self.lifecycle), lifecycle_sha256=self.lifecycle_sha256())

    def _event(self, event):
        """Append one lifecycle event; with a sink set (LIFECYCLE_SINK['stream'], a text file the runner opens), also
        write it at once as a JSON line keyed by (case, owner, seq)."""
        self.lifecycle.append(event)
        stream = LIFECYCLE_SINK['stream']
        if stream is not None:
            stream.write(json.dumps(dict(event, case=self.case, owner=self.owner, seq=len(self.lifecycle) - 1),
                                    sort_keys=True, separators=(',', ':')) + '\n')

    def lifecycle_sha256(self):
        from .a2_digest import json_digest
        return json_digest(self.lifecycle)

    def close(self):
        self._event(dict(event='close', step=self.step))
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
    {view_pair:'PW', field, token, column, p, w}. 1-D fields carry their index (the token, or the lane of
    legal_action_mask [9] / switch_targets [5]) as `token` and column None, as the D-W entries do; `admitted`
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
                add(field, index[0], None, p[index], w[index])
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
            key = (d['field'], d['column'] if d['field'] in ('numeric_features', 'categorical_ids') else d['token'])
            row = self.rows.get(key)
            if row is None:
                row = self.rows[key] = dict(field=d['field'], column=key[1], name=None, mismatched_cells=0,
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


def _mon_dict(belief, *, transform_key):
    """One belief-ledger Pokemon as the carry dictionary a2_facts reads (the same keys the device and fold readers
    give it). P keeps no pending sleep-cant counter and no copied-slot ledger: they read 0 and ()."""
    from .a2_wire import canonical_move
    uses = {_toid(m): int(n) for m, n in belief.move_uses}
    return dict(species=_toid(belief.transform_species) if transform_key and belief.transformed and belief.transform_species
                else _toid(belief.species),
                ledger_species=_toid(belief.species),
                transformed=bool(belief.transformed),
                transform_species=_toid(belief.transform_species) if belief.transform_species else '',
                moves=tuple((canonical_move(m), uses.get(_toid(m), 0)) for m in belief.revealed_moves),
                shown_item=_toid(belief.revealed_item), item_removed=bool(belief.item_removed),
                sleep_turns=int(belief.sleep_turns), sleep_skipped_turns=int(belief.sleep_skipped_turns),
                rest_sleep=bool(belief.rest_sleep), sleep_cant_pending=0, status=str(belief.status or ''))


def _copied(belief, moves, side, by_side, observer, request):
    """The moves a transformed Pokemon holds as copies, as the simulator decides them (its current move slots that are
    not its base slots): the reader's moves that belong to the Transform target's moveset. Transform itself, the move
    the transformer used, is a base slot and never a copy. The target is the other side's Pokemon of the recorded
    transform species: its revealed moves, and for the observer's own Pokemon its request moves."""
    if not (belief.transformed and belief.transform_species):
        return ()
    from .a2_wire import canonical_move, request_species
    target = _toid(belief.transform_species)
    known = set()
    for other in by_side[1 - side]:
        if _toid(other.species) == target:
            known.update(canonical_move(m) for m in other.revealed_moves)
    if 1 - side == observer and request is not None:
        for i, entry in enumerate(request['side']['pokemon']):
            if request_species(request, i) == target:
                known.update(canonical_move(m) for m in entry.get('moves', ()))
    return tuple(m for m, _ in moves if m != 'transform' and m in known)


def facts_P(owner, view, physical_species, catalog, *, item_held_written, refusal=None, legal=None, request=None,
            base_moves=None):
    """P's PublicFacts for the owner's seat at one boundary: carry facts from the production belief ledger P encodes
    from (`PublicBattleBeliefEngine.resolved_player_view`, the parser's volatiles, Encore count and Sleep Clause
    victims), model columns and legal action identities from P's own 23-token view (never a posterior tail; refuses
    any view with != 23 tokens).
    - When `view is None` (e.g. a PW waiting seat) and P is not refused, emits `kind='carry'` from P's retained state
      without fabricating a NO_VIEW refusal.
    - When `view is not None`, emits `kind='view'` with all 16 raw move buckets, emitted CATEGORY_SECONDARY status
      token, unique token-to-physical mapping, and per-reader decoded legal action identities. Own retained carry
      status is never overwritten from the request."""
    from . import a2_facts as F
    observer = owner.owner_side
    kind = 'view' if view is not None else 'carry'
    if refusal is None and owner.refusal is not None:
        refusal = dict(reason=owner.refusal['reason'], first_step=owner.refusal['first_step'])
    if refusal is not None:
        return a2_records.PublicFacts('P', observer, (None,) * 6, (None,) * 6, F.own_move_pp_fraction(None),
                                      refusal, kind=kind)
    if owner.backend is None:
        return a2_records.PublicFacts('P', observer, (None,) * 6, (None,) * 6, F.own_move_pp_fraction(None),
                                      dict(reason='NO_BACKEND', first_step=owner.step), kind=kind)
    if view is not None and np.asarray(view['numeric_features']).shape[0] != TOKENS:
        raise ValueError(f'P emits exactly {TOKENS} tokens and no posterior tail, got '
                         f"{np.asarray(view['numeric_features']).shape[0]}")
    env = owner.backend.env
    parser = env._parser
    beliefs = env._belief_engine.resolved_player_view(owner.owner)
    slots = {observer: owner.owner, 1 - observer: 'p%d' % (2 - observer)}
    by_side = {observer: beliefs.self_pokemon, 1 - observer: beliefs.opponent_pokemon}
    # The ledger's Knock Off mark (the simulator's itemKnockedOff, kept for the battle) where this tree's ledger keeps
    # one; None where it keeps none.
    knocked = getattr(env._belief_engine, '_knocked_off', None)
    sides, side_views, own_carries = [], [], {}
    for side in (0, 1):
        opponent = side != observer
        tokens = F.OPP_TOKENS if opponent else F.OWN_TOKENS
        out = [None] * 6
        mons, active_slot = [], None
        for k, belief in enumerate(by_side[side]):
            carry = _mon_dict(belief, transform_key=False)
            mons.append(carry)
            if belief.active:
                active_slot = k
            physical = F.physical_index(physical_species, side, carry['species'])
            token, ambiguous = F.resolve_token(view, catalog, tokens, carry['species'], carry)
            moves = tuple((m, n) for m, n in carry['moves'])
            pp, valid, held, sleep, buckets, status_token = F._view_columns_for(
                view, catalog, token, moves, opponent=opponent, item_held_written=item_held_written)
            copied = _copied(belief, moves, side, by_side, observer, request)
            if not opponent and 0 <= physical < 6:
                own_carries[physical] = dict(transformed=bool(belief.transformed),
                                             transform_species=_toid(belief.transform_species))
            if 0 <= physical < 6 and out[physical] is None:
                out[physical] = a2_records.MonFacts(
                    physical, carry['species'], moves, pp, valid, copied, held, carry['shown_item'],
                    carry['item_removed'], None if knocked is None else belief.key in knocked,
                    (carry['sleep_turns'], carry['sleep_skipped_turns'], carry['rest_sleep'], 0), sleep, carry['status'],
                    move_buckets=buckets, status_token=status_token, token=token, token_ambiguous=ambiguous,
                    carry_present=True,
                )
        sides.append(tuple(F._check_unique_tokens(out)))
        slot = slots[side]
        victims = parser.induced_sleep_victims.get(slots[1 - side], set())   # victims the OTHER side induced
        holder_key = env._belief_engine.sleep_clause_holders.get(slots[1 - side])
        holder = -1
        victim_flags = [False] * len(mons)
        for k, carry in enumerate(mons):
            if '%s:%s' % (slot, carry['ledger_species']) in victims:
                victim_flags[k] = True
            if holder_key is not None and holder_key == '%s:%s' % (slot, carry['ledger_species']):
                holder = k
        active = None
        if active_slot is not None:
            active = dict(volatiles=tuple(sorted(_toid(v) for v in parser.volatiles.get(slot, ()))),
                          encore_turns=int(parser.encore_elapsed.get(slot, 0)) if 'encore' in parser.volatiles.get(slot, ()) else 0)
        side_views.append(dict(mons=mons, active=active, active_slot=active_slot,
                               side=dict(active_slot=active_slot, sleep_clause_holder=holder,
                                         sleep_clause_victims=tuple(victim_flags))))
    # a2_facts.sleep_clause reads side x's holder as the holder for INDUCING side x (an opponent slot); P stores the
    # holder by inducing side as the victim's key, so swap the holder entries into that convention.
    clause_views = [dict(v, side=dict(v['side'])) for v in side_views]
    for x in (0, 1):
        clause_views[x]['side']['sleep_clause_holder'] = side_views[1 - x]['side']['sleep_clause_holder']
    if view is not None and request is not None:
        sides[observer] = tuple(F._own_from_request(sides[observer], request, observer, physical_species, view, catalog,
                                                    item_held_written, base_moves, carries=own_carries))
    own_legal = (F.decode_legal_actions(view, catalog, switch_target_species=F.own_token_species(view, catalog))
                 if view is not None else ())
    actives = tuple(F.active_facts(side_views[side], view, catalog,
                                   F.OWN_TOKENS if side == observer else F.OPP_TOKENS,
                                   own_legal if side == observer else ()) for side in (0, 1))
    return a2_records.PublicFacts('P', observer, sides[1 - observer], sides[observer], F.own_move_pp_fraction(view),
                                  None, actives, F.sleep_clause(clause_views, physical_species), kind=kind)
