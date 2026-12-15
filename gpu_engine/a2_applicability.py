"""Frozen applicability predicates of the simulator anchors (A2 extension 3; stdlib only).

Every anchored cell, and the classification of every cell that is not compared with an expected value, is a pure
function of:
  - the simulator side of the Boundaries of one case, observed in step order: `Boundary.battle` (the December
    simulator's `State.serializeBattle`, including its `log`), `Boundary.requests` and `Boundary.physical_species`;
  - the reader capability manifest (`reader_capabilities.json`: which reader retains which fact);
  - which readers delivered facts at the boundary (a refused reader is accounted as a refusal, not here).
Nothing reads a reader's values. The anchor module (`a2_anchors.py`) emits exactly the cells `cells()` enumerates, and
the evaluator recomputes the same set from this module independently of the anchor code; the two must be equal.

Classifications (only these; any other non-ok cell is a failure):
  - `excluded` copied_slot: a PP cell whose move is a simulator copy: a `virtual` move slot now (Transform, Mimic),
    or, by the log, a move declared while its user was transformed or the move a Mimic copied (extension 1 item 5:
    copied slots only, never the Pokemon or its other slots);
  - `excluded` undetermined_possession: S-ITEM.possession of an opponent Pokemon no item of which was ever named on
    the public log and which carries no knocked-off mark (extension 1 item 5: possession only);
  - `UNANCHORED_SIMULATOR` wake_known_candidate_set: WAKE_KNOWN of an opponent asleep from Rest whose ability no
    protocol line on the OBSERVER's channel has revealed (extension 3 item 1; a `|split|` secret line with an empty
    shared line reaches only its own side). Deterministic WAKE_KNOWN cells ARE anchored: not asleep 0,
    induced sleep 0, own Rest 1, opponent Rest with a revealed ability 1;
  - `NOT_REPRESENTED` reader_keeps_no_mark: S-ITEM.knocked for a reader whose capability manifest says it keeps no
    knocked-off mark (extension 3 item 2). Its possession, history and strip cells stay anchored;
  - `omitted` terminal: a model-column cell (own S-PP.effective, S-SLEEP.normalized) at the terminal boundary, where
    there is no observation (the reviewer's own-PP ruling, item 1).
A request move without PP fields (recharge, Struggle, a charge lock; extension 1 item 7) is not a cell: there is no
PP to compare, so it is skipped by rule, not excluded.

Cells (role = the Pokemon's side relative to the observer):
  - S-PP.effective and S-PP.raw, key `move:<id>`, opponent role: every base move of a publicly seen opponent that the
    log has declared for it (a `|move|` line naming it, called moves included), plus each declared move that is or
    was a copy (excluded);
  - S-PP.effective, own role, only for the readers whose frozen manifest writes the own-token PP columns
    (self_moves): every real base move of every own Pokemon, fainted members included, plus current copies
    (excluded), comparing the exact own PP column (fraction, and validity wherever the manifest writes it) only. There is no own S-PP.raw: the own observation holds no public
    charge ledger, and the owner's channel omits the opposing Gen 3 Pressure charge, announced to the holder's side
    only (data/mods/gen3/abilities.ts:183-187), so the owner's raw charges are a named unobservable;
  - S-PP.own_fraction, key `lane:<i>:<id>`: every move of the seat's request that carries pp and maxpp, when the
    request has `active` and is not `wait`/`forceSwitch`;
  - S-ITEM.possession, .removed, .revealed (key `item`): every publicly seen opponent; S-ITEM.knocked the same, per
    reader by capability;
  - S-SLEEP.raw (key `carry`): every asleep own Pokemon and asleep seen opponent;
  - S-SLEEP.normalized, keys SLEEP_TURNS, REST_SLEEP, WAKE_KNOWN: every own Pokemon and every seen opponent at every
    boundary (0 when not asleep).
At the terminal boundary (`battle.ended`: no request, no observation) the model-column cells, own S-PP.effective and
S-SLEEP.normalized, are classified `omitted` with reason `terminal` (a boundary kind: listed and counted, never
passed); S-PP.own_fraction has no cell there (no request); the opponent S-PP.effective and S-ITEM.possession
cells compare the ledger and the removed flag but no model column.
"""
import re

ANCHORS = ('S-PP.effective', 'S-PP.raw', 'S-PP.own_fraction', 'S-ITEM.possession', 'S-ITEM.removed', 'S-ITEM.knocked',
           'S-ITEM.revealed', 'S-SLEEP.raw', 'S-SLEEP.normalized', 'S-STATUS.token')
ANCHORED = 'anchored'
CLASSIFICATIONS = {
    'copied_slot': 'excluded',
    'undetermined_possession': 'excluded',
    'wake_known_candidate_set': 'UNANCHORED_SIMULATOR',
    'reader_keeps_no_mark': 'NOT_REPRESENTED',
    'terminal': 'omitted',
}
READERS = ('D', 'W', 'P')
STATUSES = ('ok', 'fail', 'excluded', 'UNANCHORED_SIMULATOR', 'NOT_REPRESENTED', 'omitted')
SLEEP_COLUMNS = ('SLEEP_TURNS', 'REST_SLEEP', 'WAKE_KNOWN')


def toid(text):
    return re.sub(r'[^a-z0-9]', '', str(text or '').lower())


def move_key(text):
    """One identity for a move across the simulator's slot ids, its log names and reader ids."""
    key = toid(text)
    if key.startswith('hiddenpower'):
        return 'hiddenpower'
    if key.startswith('return') and key[6:].isdigit():
        return 'return'
    if key.startswith('frustration') and key[11:].isdigit():
        return 'frustration'
    return key


def ident(text):
    """'p1a: Name' -> (side, name), else None (a side ident 'p1: player' is not a Pokemon)."""
    m = re.match(r'^p([12])[a-z]: ?(.*)$', str(text or '').strip())
    return (int(m.group(1)) - 1, m.group(2).strip()) if m else None


def attr(parts, prefix):
    for p in parts:
        if p.startswith(prefix):
            return p[len(prefix):].strip()
    return None


def step_lines(log, with_visibility=False):
    """The lines of a slice of the simulator log, split on '|'. A `|split|pN` block keeps its secret line and drops the
    shared duplicate (sim/battle.ts extractChannelMessages); the two differ only in the HP display. With
    with_visibility, each line comes as (parts, only_side): only_side is the side index N-1 of a `|split|pN` block whose
    shared line is empty (sim/battle.ts:3158-3166 addSplit without a shared part: only that side's channel receives the
    line, e.g. Gen 3 Pressure, data/mods/gen3/abilities.ts:183-187), else None (every channel sees it)."""
    out, skip = [], 0
    for i, line in enumerate(log):
        if skip:
            skip -= 1
            continue
        if line.startswith('|split|'):
            if i + 1 < len(log):
                shared = log[i + 2] if i + 2 < len(log) else ''
                only = int(line[len('|split|p'):]) - 1 if not shared.strip('|') else None
                out.append((log[i + 1].split('|'), only))
            skip = 2
            continue
        out.append((line.split('|'), None))
    return out if with_visibility else [parts for parts, _ in out]


class Mon:
    """One simulator Pokemon at one boundary, by stable physical index."""
    __slots__ = ('side', 'physical', 'raw', 'species', 'name')

    def __init__(self, side, physical, raw):
        self.side, self.physical, self.raw = side, physical, raw
        s = raw.get('set') or {}
        self.species = toid(s.get('species'))
        self.name = (s.get('name') or s.get('species') or '').strip()

    def get(self, key, default=None):
        return self.raw.get(key, default)

    @property
    def active(self):
        return bool(self.raw.get('isActive'))

    @property
    def status(self):
        return self.raw.get('status') or ''

    @property
    def ability(self):
        return toid(self.raw.get('ability'))

    @property
    def rest_sleep(self):
        """Asleep from Rest: data/moves.ts:14991-14992 sets startTime = 3; Gen 3 induced sleep never sets startTime
        (data/mods/gen3/conditions.ts:5-15)."""
        return self.status == 'slp' and (self.raw.get('statusState') or {}).get('startTime') == 3

    def slots(self):
        """(base slots, copied move keys). Base: baseMoveSlots when serialized (sim/state.ts serializePokemon writes
        them only when they differ from moveSlots), else moveSlots, without virtual slots. Copied: every virtual move
        slot (Transform's and Mimic's copies), and every current slot of a transformed Pokemon."""
        current = self.raw.get('moveSlots') or []
        base = self.raw.get('baseMoveSlots') or current
        copied = {move_key(ms.get('id')) for ms in current if ms.get('virtual')}
        if self.raw.get('transformed'):
            copied |= {move_key(ms.get('id')) for ms in current}
        return [ms for ms in base if not ms.get('virtual')], copied


def map_mons(battle, physical_species):
    """[[Mon x6], [Mon x6]] in the stable physical order (the authored team index, the engine's physical slot).
    Matched by the retained authored index `pzIndex` when the driver set one, else by species (unique under Species
    Clause). An ambiguous or incomplete mapping refuses."""
    out = []
    for side in range(2):
        rows = battle['sides'][side]['pokemon']
        names = [toid(x) for x in physical_species[side]]
        placed = [None] * len(names)
        for raw in rows:
            species = toid((raw.get('set') or {}).get('species'))
            if raw.get('pzIndex') is not None:
                index = int(raw['pzIndex'])
            else:
                hits = [i for i, n in enumerate(names) if n == species]
                if len(hits) != 1:
                    raise ValueError(f'physical identity of {species!r} on side {side} is not unique')
                index = hits[0]
            if not 0 <= index < len(names) or names[index] != species or placed[index] is not None:
                raise ValueError(f'physical identity of {species!r} on side {side} does not map')
            placed[index] = Mon(side, index, raw)
        if any(m is None for m in placed):
            raise ValueError(f'side {side}: incomplete physical mapping')
        out.append(placed)
    return out


def parse_events(lines, mons):
    """Ordered events of one step, from step_lines(..., with_visibility=True) pairs (or bare parts lists).
    ('ability', holder, only_side) carries the side whose channel alone saw it (None: every channel). ('arrive', mon, kind), ('move', mon, move, target, extra parts), ('cant_slp', mon),
    ('status_slp', mon, from_rest), ('cure_slp', mon), ('faint', mon), ('transform', mon), ('item', holder, item),
    ('ability', holder), ('pp_event', mon or None, move or None)."""
    names = [{m.name: m for m in mons[s]} for s in range(2)]

    def mon_of(text):
        found = ident(text)
        if found is None:
            return None
        m = names[found[0]].get(found[1])
        if m is None:
            raise ValueError(f'log names an unknown Pokemon {text!r}')
        return m
    out = []
    for entry in lines:
        parts, only = entry if isinstance(entry, tuple) else (entry, None)
        if len(parts) < 3:
            continue
        kind, args = parts[1], parts[2:]
        subject = mon_of(args[0]) if ident(args[0]) else None
        if kind in ('switch', 'drag', 'replace'):
            out.append(('arrive', subject, kind))
        elif kind == 'move' and len(args) >= 2:
            target = mon_of(args[2]) if len(args) > 2 and ident(args[2]) else None
            out.append(('move', subject, move_key(args[1]), target, args[3:]))
        elif kind == 'cant' and len(args) >= 2 and args[1] == 'slp':
            out.append(('cant_slp', subject))
        elif kind == '-status' and len(args) >= 2 and args[1] == 'slp':
            out.append(('status_slp', subject, attr(args[2:], '[from] move:') == 'Rest'))
        elif kind == '-curestatus' and len(args) >= 2 and args[1] == 'slp':
            out.append(('cure_slp', subject))
        elif kind == 'faint':
            out.append(('faint', subject))
        elif kind == '-transform':
            out.append(('transform', subject))
        elif kind == '-start' and len(args) >= 3 and args[1] in ('Mimic', 'move: Mimic'):
            out.append(('mimic', subject, move_key(args[2])))
        elif kind in ('-item', '-enditem') and len(args) >= 2:
            source = attr(args[2:], '[from] move:')
            out.append(('item', subject, toid(args[1]), kind, source))
            if toid(args[1]) == 'leppaberry':
                out.append(('pp_event', subject, None))
        elif kind == '-activate' and len(args) >= 3 and args[1] in ('move: Spite', 'move: Grudge'):
            out.append(('pp_event', subject if args[1] == 'move: Spite' else None, move_key(args[2])))
        # an ability revealed by a protocol line about its holder: -ability|X|Name (no [from]); an "ability: Name"
        # field of -activate/cant about X; a "[from] ability: Name" attribution on a line about X with no [of].
        if kind == '-ability' and len(args) >= 2 and not attr(args[2:], '[from]') and subject is not None:
            out.append(('ability', subject, only))
        elif kind in ('-activate', 'cant') and len(args) >= 2 and args[1].startswith('ability: ') and subject is not None:
            out.append(('ability', subject, only))
        elif subject is not None and attr(args[1:], '[from] ability:') is not None and attr(args[1:], '[of]') is None:
            out.append(('ability', subject, only))
        # an item named by attribution on a line about its holder ([of] names the holder when present)
        if kind not in ('-item', '-enditem'):
            item_name = attr(args[1:], '[from] item:')
            if item_name is None and kind == '-activate' and len(args) >= 2 and args[1].startswith('item: '):
                item_name = args[1][len('item: '):]
            if item_name is not None and subject is not None:
                of = attr(args[1:], '[of]')
                holder = mon_of(of) if of and ident(of) else subject
                out.append(('item', holder, toid(item_name), 'attr', None))
                if toid(item_name) == 'leppaberry':
                    out.append(('pp_event', holder, None))
    return out


class History:
    """Public facts of one case accumulated from the simulator log, boundary by boundary (pure in the Boundaries)."""

    def __init__(self):
        self.cursor = 0
        self.step = None
        self.seen = set()            # (side, physical) that appeared on the field
        self.item_named = {}         # (side, physical) -> last item id named for it on the log
        self.ability_revealed = set()   # (observer, side, physical): revealed on that observer's channel
        self.declared = {}           # (side, physical) -> set of move keys named by its |move| lines
        self.ever_copied = {}        # (side, physical) -> moves declared while transformed, or copied by Mimic
        self.transformed_now = set()
        self.active = [None, None]
        self.mons = None
        self.events = []
        self.asleep = {}             # (side, physical) -> asleep from Rest, by the -status / -curestatus slp lines
        self.frozen_sleep = {}       # (side, physical) -> asleep from Rest, for a member that fainted asleep

    def frozen_rest(self, m):
        """For a member that fainted asleep: whether that sleep was Rest's (its sleep values are held at their
        pre-faint value, by the registered rule for fainted members); None for every other member."""
        if not (m.raw.get('fainted') or m.status == 'fnt'):
            return None
        return self.frozen_sleep.get((m.side, m.physical))

    def update(self, b):
        """Advance to boundary b; returns (mons, events of the step that ended at b). Everything kept here is read
        from the log, so a fresh History fed one boundary (whose log runs from the battle's start) equals one fed every
        boundary in order."""
        if self.step is not None and b.step <= self.step:
            raise ValueError('boundaries must be observed in increasing step order')
        mons = map_mons(b.battle, b.physical_species)
        log = b.battle.get('log') or []
        if len(log) < self.cursor:
            raise ValueError('simulator log shrank between boundaries')
        events = parse_events(step_lines(log[self.cursor:], with_visibility=True), mons)
        self.cursor = len(log)
        for ev in events:
            m = ev[1] if len(ev) > 1 else None
            if m is None:
                continue
            key = (m.side, m.physical)
            if ev[0] == 'arrive':
                self.seen.add(key)
                self.transformed_now = {k for k in self.transformed_now
                                        if k[0] != m.side or k == key} - {key}
                self.active[m.side] = key
            elif ev[0] == 'faint':
                self.transformed_now.discard(key)
                if key in self.asleep:
                    self.frozen_sleep[key] = self.asleep.pop(key)
            elif ev[0] == 'status_slp':
                self.asleep[key] = bool(ev[2])
            elif ev[0] == 'cure_slp':
                self.asleep.pop(key, None)
            elif ev[0] == 'transform':
                self.transformed_now.add(key)
            elif ev[0] == 'mimic':
                self.ever_copied.setdefault(key, set()).add(ev[2])
            elif ev[0] == 'item':
                self.item_named[key] = ev[2]
            elif ev[0] == 'ability':
                for observer in ((0, 1) if ev[2] is None else (ev[2],)):
                    self.ability_revealed.add((observer,) + key)
            elif ev[0] == 'move' and ev[2] != 'struggle':
                self.declared.setdefault(key, set()).add(ev[2])
                if key in self.transformed_now:
                    self.ever_copied.setdefault(key, set()).add(ev[2])
        self.mons, self.events, self.step = mons, events, b.step
        return mons, events

    def copied(self, m):
        """Move keys that are or were simulator copies for m: its virtual slots now, plus the log's copies."""
        return m.slots()[1] | self.ever_copied.get((m.side, m.physical), set())

    def determined(self, m):
        """Possession is publicly determined: an item of this Pokemon was named on the log, or it carries the
        knocked-off mark (a public Knock Off)."""
        return self.possession_reason(m) is None

    def possession_reason(self, m):
        """None when possession is determined, else its exclusion reason: the named unobservable 'no item of this
        Pokemon has been named on the public log and it carries no knocked-off mark'."""
        key = (m.side, m.physical)
        if key in self.item_named or bool(m.get('itemKnockedOff')):
            return None
        return 'undetermined_possession'


def keeps_mark(capabilities, reader):
    """Whether the reader capability manifest says this reader retains a knocked-off mark."""
    if capabilities is None:
        raise ValueError('the reader capability manifest is required')
    entry = (capabilities.get('readers') or {}).get(reader)
    if entry is None:
        raise ValueError(f'reader {reader!r} missing from the capability manifest')
    return bool(entry.get('knocked_mark'))


def wake_known(history, m, role, observer):
    """(classification, expected) of WAKE_KNOWN for Pokemon m seen by `observer` (`role` relative to it). The ability
    counts as revealed only when a line on THIS observer's channel revealed it. A member that fainted asleep holds
    its pre-faint value: it is judged as asleep at the faint (History.frozen_rest)."""
    frozen = history.frozen_rest(m)
    rest = m.rest_sleep if m.status == 'slp' else bool(frozen)
    if not rest:
        return ANCHORED, 0.0
    if frozen is not None and role == 'own':
        return ANCHORED, 0.0     # an own fainted member's encoded sleep columns are cleared (gated on alive)
    if role == 'own':
        return ANCHORED, 1.0
    if (observer, m.side, m.physical) in history.ability_revealed:
        return ANCHORED, 1.0
    return 'wake_known_candidate_set', None


def pseudo_move(request_move):
    return not isinstance(request_move.get('pp'), (int, float)) or not request_move.get('maxpp')


def cells(history, b, capabilities, own_pp_readers, readers=READERS):
    """Every cell of boundary b (after history.update(b)): dicts with observer, side, physical, role, anchor, key,
    classification (ANCHORED or a CLASSIFICATIONS reason) and the readers it covers. own_pp_readers: the readers whose
    frozen manifest writes the own-token PP columns (manifest.writes('own', 'numeric', 'OPP_MOVE_PP_OFFSET', R), i.e. the
    recipe's self_moves); it is required, never defaulted."""
    if own_pp_readers is None:
        raise ValueError('own_pp_readers (from the frozen manifest) is required')
    mons = history.mons
    readers = tuple(readers)
    own_pp = tuple(r for r in readers if r in tuple(own_pp_readers))
    terminal = is_terminal(b)
    out = []

    def add(observer, side, physical, anchor, key, classification=ANCHORED, covers=readers):
        out.append(dict(observer=observer, side=side, physical=physical, role='own' if side == observer else 'opponent',
                        anchor=anchor, key=key, classification=classification, readers=tuple(covers)))
    for observer in range(2):
        for side in range(2):
            role = 'own' if side == observer else 'opponent'
            for m in mons[side]:
                key = (side, m.physical)
                if role == 'opponent' and key not in history.seen:
                    continue
                # S-PP
                base, copied = m.slots()
                base_ids = {move_key(ms.get('id')) for ms in base}
                ever = history.copied(m)
                if role == 'own':
                    ids = set(base_ids) | copied
                else:
                    ids = history.declared.get(key, set()) & (base_ids | ever)
                for mk in sorted(ids):
                    cls = 'copied_slot' if (mk in copied or (mk in ever and mk not in base_ids)) else ANCHORED
                    if role == 'opponent':
                        add(observer, side, m.physical, 'S-PP.effective', 'move:' + mk, cls)
                        add(observer, side, m.physical, 'S-PP.raw', 'move:' + mk, cls)
                    elif own_pp:
                        add(observer, side, m.physical, 'S-PP.effective', 'move:' + mk,
                            'terminal' if terminal and cls == ANCHORED else cls, own_pp)
                # S-SLEEP
                if m.status == 'slp' or history.frozen_rest(m) is not None:
                    add(observer, side, m.physical, 'S-SLEEP.raw', 'carry')
                for column in SLEEP_COLUMNS:
                    cls = wake_known(history, m, role, observer)[0] if column == 'WAKE_KNOWN' else ANCHORED
                    add(observer, side, m.physical, 'S-SLEEP.normalized', column,
                        'terminal' if terminal and cls == ANCHORED else cls)
                # the categorical status token (a model column: omitted at the terminal boundary)
                add(observer, side, m.physical, 'S-STATUS.token', 'status', 'terminal' if terminal else ANCHORED)
                # S-ITEM (opponent only)
                if role == 'opponent':
                    add(observer, side, m.physical, 'S-ITEM.possession', 'item',
                        history.possession_reason(m) or ANCHORED)
                    add(observer, side, m.physical, 'S-ITEM.removed', 'item')
                    keep = tuple(r for r in readers if keeps_mark(capabilities, r))
                    lack = tuple(r for r in readers if not keeps_mark(capabilities, r))
                    if keep:
                        add(observer, side, m.physical, 'S-ITEM.knocked', 'item', ANCHORED, keep)
                    if lack:
                        add(observer, side, m.physical, 'S-ITEM.knocked', 'item', 'reader_keeps_no_mark', lack)
                    add(observer, side, m.physical, 'S-ITEM.revealed', 'item')
        request = b.requests[observer] if b.requests else None
        if request and not request.get('wait') and not request.get('forceSwitch') and request.get('active'):
            active = next((m for m in mons[observer] if m.active), None)
            copied = active.slots()[1] if active is not None else set()
            for lane, mv in enumerate(request['active'][0].get('moves') or []):
                if pseudo_move(mv):
                    continue        # no PP field: skipped by rule (extension 1 item 7), not a cell
                mk = move_key(mv.get('id') or mv.get('move'))
                cls = 'copied_slot' if mk in copied else ANCHORED
                add(observer, observer, active.physical if active is not None else None, 'S-PP.own_fraction',
                    f'lane:{lane}:{mk}', cls)
    return out


def is_terminal(b):
    """The terminal boundary (the battle has ended): there is no request and no observation, so it has no
    model-visible column cells (S-SLEEP.normalized, S-PP.own_fraction, the PP fraction and ITEM_HELD columns); its
    carry-level cells stay. A boundary kind, not an outcome."""
    return bool(b.battle.get('ended'))


def status_of(classification):
    """The anchor row status of a classified cell."""
    return CLASSIFICATIONS[classification]


def own_pp_readers_from(manifest):
    """The readers whose frozen manifest writes the own-token PP columns: manifest.writes(role, kind, name, reader)."""
    return tuple(r for r in READERS if manifest.writes('own', 'numeric', 'OPP_MOVE_PP_OFFSET', r))


def enumerate_cells(boundary, capabilities, own_pp_readers):
    """The evaluator's entry point: every CLASSIFIED cell of ONE boundary (the JSON form of a2_records.Boundary, or the
    Boundary itself; own_pp_readers as own_pp_readers_from(manifest)), as [{observer, side, physical, anchor, key, reader, reason, status}], one per reader. Pure in
    the boundary: its serialized battle carries the simulator log from the battle's start."""
    if isinstance(boundary, dict):
        boundary = _BoundaryView(boundary)
    history = History()
    history.update(boundary)
    out = []
    for c in cells(history, boundary, capabilities, own_pp_readers):
        if c['classification'] == ANCHORED:
            continue
        for reader in c['readers']:
            out.append(dict(observer=c['observer'], side=c['side'], physical=c['physical'], anchor=c['anchor'],
                            key=c['key'], reader=reader, reason=c['classification'],
                            status=status_of(c['classification'])))
    return out


class _BoundaryView:
    """Attribute access over a Boundary's JSON form (only the simulator-side fields are read)."""

    def __init__(self, d):
        self.step = d['step']
        self.battle = d['battle']
        self.requests = tuple(d.get('requests') or (None, None))
        self.physical_species = tuple(tuple(x) for x in d['physical_species'])
