"""Field anchors beyond PP, item and sleep, for the December observation-parity check (stdlib only).

Each anchor is read from the simulator's own serialized battle and the seat's own request ONLY. It is compared
separately with each reader's public facts (D, W and P; see a2_records), so an error that two readers share is still
seen. This module imports no fold, hook, encoder or simulator module; a test enforces that.

Anchors (rows use a2_records.SCHEMA_ANCHOR, one row per anchored cell):

- S-ENCORE.legal: while a seat's active Pokemon is encored and the seat has an ordinary move request, the request's
  enabled moves ('move:<id>' for every entry that is not disabled). Compared with the move part of each reader's
  legal identities on the seat's own side (D: Boundary.dev_legal, the identities of the emitted training row; W and P:
  ActiveFacts.legal). Self-check: the simulator's Encore restricts the request to the encored move
  (data/moves.ts encore.condition.onDisableMove), unless the request is a single lock pseudo-move.
- S-ENCORE.elapsed: the PUBLIC elapsed count, from the simulator's public log lines alone: '|-start|<side>|Encore'
  sets it to 0, every '|turn|' adds 1, and '|-end|<side>|Encore', a switch, a drag or a faint of that side ends it.
  Compared with the carry's encore_turns (key 'carry') and with the ENCORE_TURNS column (key 'column', the column is
  min(1, elapsed/6): Gen 3 Encore lasts 3..6 turns, data/mods/gen3/moves.ts encore.condition.durationCallback).
  The simulator's private remaining duration is never read. Self-check: the active Pokemon holds the 'encore'
  volatile exactly when the public count is running.
- S-ENCORE.present: the 'encore' volatile in each reader's public volatile names, against the same public state.
- S-FORECAST.forme: for an active, untransformed Castform, the PRIMARY species token. Forecast formes are out of the
  category vocabulary and the encoder keeps the base species token (src/pokezero/showdown.py, the PRIMARY write in
  the per-Pokemon token encoder: "retyped formes are OOV for the species vocab"), so the expectation is the simulator's
  baseSpecies; the simulator's current forme is recorded in the row as 'sim_forme'.
- S-FORECAST.types: that Castform's current types from the simulator, against TYPE_1/TYPE_2 (key 'column') and the
  carry's live types (key 'carry'). A transformed Castform is excluded (the Transform witnesses cover it).

Row accounting for S-ENCORE.elapsed: rows are written while an Encore runs and at the first live boundary after it
ends. On every other live boundary each reader must show 0 (carry and column) and no 'encore' volatile; those cells are
counted, a mismatch is written as a 'fail' row, and finish() writes ONE summary row per case,
'S-ENCORE.elapsed.zero_checked', with the number of cells checked and of mismatches.

Values are compared exactly: identities as strings, the carry count as an int, the column as a float32 value.
"""
import struct

from .a2_records import READERS, SCHEMA_ANCHOR, sim_seat

ANCHORS = ('S-ENCORE.legal', 'S-ENCORE.elapsed', 'S-ENCORE.present', 'S-ENCORE.elapsed.zero_checked',
           'S-FORECAST.forme', 'S-FORECAST.types')
ENCORE_CAP = 6                      # Gen 3 Encore lasts at most 6 turns: the column is min(1, elapsed/6)
LOCK_MOVES = ('recharge', 'struggle')
SELF_CHECK = 'ANCHOR_RULE_SELF_CHECK'
FORECAST_BASE = 'castform'


def toid(name):
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


def move_identity(move_id):
    """'move:<id>' for a request move id; Hidden Power's typed ids collapse onto 'hiddenpower'."""
    move_id = toid(move_id)
    return 'move:' + ('hiddenpower' if move_id.startswith('hiddenpower') else move_id)


def species_id(value):
    """toid of a serialized species: '[Species:castformsunny]', a name, or a dict with 'id'/'name'."""
    if isinstance(value, dict):
        value = value.get('id') or value.get('name') or ''
    text = str(value or '')
    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1]
        if ':' in text:
            text = text.split(':', 1)[1]
    return toid(text)


def f32(value):
    """The float32 value of a number (the model columns are float32)."""
    return struct.unpack('<f', struct.pack('<f', float(value)))[0]


def encore_column(elapsed):
    return f32(min(1.0, f32(elapsed) / f32(ENCORE_CAP)))


def public_lines(lines):
    """The public (spectator) view of raw battle-log lines: a '|split|pN' marker is followed by the secret line and the
    shared line, and only the shared line is public (sim/battle.ts extractChannelMessages, channel 0); an empty shared
    line is dropped."""
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not isinstance(line, str):
            raise ValueError('battle-log lines must be strings')
        if line.startswith('|split|p') and i + 2 < len(lines):
            if lines[i + 2]:
                out.append(lines[i + 2])
            i += 3
            continue
        if line:
            out.append(line)
        i += 1
    return out


def _ident_side(ident):
    """0 or 1 from a protocol identity 'p1a: Name' / 'p2: Name'; None otherwise."""
    text = str(ident)
    if len(text) >= 2 and text[0] == 'p' and text[1] in '12':
        return int(text[1]) - 1
    return None


def _effect_id(text):
    text = str(text)
    if ':' in text:
        text = text.split(':', 1)[1]
    return toid(text)


def _active(battle, side):
    """The live active Pokemon of a side in the serialized battle, or None (no active, fainted or awaiting a switch)."""
    sides = battle.get('sides') or ()
    if side >= len(sides) or not sides[side]:
        return None
    rows = sides[side].get('pokemon') or ()
    if not rows:
        return None
    mon = rows[0]
    if mon.get('isActive') is False or mon.get('fainted') or not mon.get('hp'):
        return None
    return mon


def _physical(boundary, side, mon):
    """The stable physical index of a Pokemon from Boundary.physical_species; -1 when its species is not unique."""
    species = toid((mon.get('set') or {}).get('species', '')) or species_id(mon.get('baseSpecies'))
    order = tuple(boundary.physical_species[side]) if boundary.physical_species else ()
    hits = [i for i, name in enumerate(order) if name == species]
    return hits[0] if len(hits) == 1 else -1


def _types(mon):
    names = [toid(t) for t in (mon.get('types') or ())]
    names = (names + ['', ''])[:2]
    return names


def _plain(value):
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


class _Missing:
    def __init__(self, why):
        self.why = why


class MoreAnchorTracker:
    """One per case (bridge pair or witness case); stateful across that case's boundaries, which must be observed in
    step order. observe() returns the anchor rows of one boundary; finish() returns the case's summary row."""

    def __init__(self, case, manifest=None, *, readers=READERS, fault=None, source_tree=None):
        self.case = case
        self.manifest = manifest
        self.readers = tuple(readers)
        if any(r not in READERS for r in self.readers):
            raise ValueError(f'unknown reader in {self.readers!r}')
        self.fault = fault
        self.source_tree = source_tree
        self._cursor = 0
        self._last_line = None
        self._last_step = None
        self._source = None
        self._encore = [None, None]          # public elapsed count per side; None when no Encore runs
        self._ended = [False, False]         # an Encore ended since the last live boundary of that side
        self._zero_checked = 0
        self._zero_mismatches = 0
        self._zero_by_reader = {r: [0, 0] for r in self.readers}
        self._finished = False

    # ---- public log ------------------------------------------------------------------------------------------
    def _feed(self, log):
        if not isinstance(log, list):
            raise ValueError("the boundary's serialized battle carries no log list")
        if len(log) < self._cursor or (self._cursor and log[self._cursor - 1] != self._last_line):
            raise ValueError(f'{self.case}: the battle log does not extend the previous boundary\'s log')
        fresh = log[self._cursor:]
        self._cursor = len(log)
        if log:
            self._last_line = log[-1]
        for line in public_lines(fresh):
            parts = line.split('|')
            kind = parts[1] if len(parts) > 1 else ''
            if kind == 'turn':
                for s in (0, 1):
                    if self._encore[s] is not None:
                        self._encore[s] += 1
            elif kind in ('-start', '-end') and len(parts) > 3 and _effect_id(parts[3]) == 'encore':
                side = _ident_side(parts[2])
                if side is None:
                    raise ValueError(f'unreadable Encore identity in {line!r}')
                if kind == '-start':
                    self._encore[side] = 0
                else:
                    self._end(side)
            elif kind in ('switch', 'drag', 'faint') and len(parts) > 2:
                side = _ident_side(parts[2])
                if side is not None:
                    self._end(side)

    def _end(self, side):
        if self._encore[side] is not None:
            self._ended[side] = True
        self._encore[side] = None

    # ---- reader values -----------------------------------------------------------------------------------------
    def _facts(self, b, reader, observer):
        facts = b.facts.get(reader) if isinstance(b.facts, dict) else None
        if facts is None:
            return _Missing('no facts')
        pf = facts[observer]
        if pf is None:
            return _Missing('no facts')
        if getattr(pf, 'refusal', None):
            return _Missing('refused')
        return pf

    def _active_fact(self, b, reader, observer, side):
        pf = self._facts(b, reader, observer)
        if isinstance(pf, _Missing):
            return pf
        active = getattr(pf, 'active', None)
        if active is None:
            return _Missing('no active facts')
        fact = active[side]
        if fact is None:
            return _Missing('no active facts for the side')
        return fact

    def _row(self, b, anchor, observer, side, physical, key, expected, got, *, equal, status=None, reason='', **extra):
        """One anchor row. got maps each reader to its value or a _Missing; equal(expected, value) decides a match."""
        values, failing, missing = {}, [], []
        for reader in READERS:
            if status is not None or reader not in self.readers:
                values[reader] = None
                continue
            value = got.get(reader, _Missing('not read'))
            if isinstance(value, _Missing):
                values[reader] = None
                missing.append(f'{reader}: {value.why}')
            else:
                values[reader] = _plain(value)
                if not equal(expected, value):
                    failing.append(reader)
        if status is None:
            status = 'ok' if not failing and not missing else 'fail'
            notes = []
            if failing:
                notes.append('differs: ' + ','.join(failing))
            if missing:
                notes.append('missing: ' + '; '.join(missing))
            reason = '; '.join(notes + ([reason] if reason else []))
        row = dict(schema=SCHEMA_ANCHOR, source=b.source, case=b.case, step=b.step, fault=self.fault,
                   source_tree=self.source_tree, observer=observer, side=side, physical=physical, anchor=anchor,
                   key=key, expected=_plain(expected), status=status, reason=reason, failing=failing,
                   missing=[m.split(':', 1)[0] for m in missing])
        row.update(values)
        row.update(extra)
        return row

    # ---- comparisons ---------------------------------------------------------------------------------------------
    @staticmethod
    def _eq_int(expected, value):
        return type(value) is int and value == expected

    @staticmethod
    def _eq_f32(expected, value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and f32(value) == expected

    @staticmethod
    def _eq_exact(expected, value):
        return _plain(value) == _plain(expected)

    def _reader_values(self, b, observer, side, pick):
        out = {}
        for reader in self.readers:
            fact = self._active_fact(b, reader, observer, side)
            out[reader] = fact if isinstance(fact, _Missing) else pick(fact)
        return out

    @staticmethod
    def _pick(field):
        def pick(fact):
            value = getattr(fact, field, None)
            return _Missing(f'{field} not provided') if value is None else value
        return pick

    @staticmethod
    def _pick_present(fact):
        volatiles = getattr(fact, 'volatiles', None)
        if volatiles is None:
            return _Missing('volatiles not provided')
        return 'encore' in tuple(volatiles)

    @staticmethod
    def _pick_legal_moves(fact):
        legal = getattr(fact, 'legal', None)
        if legal is None:
            return _Missing('legal not provided')
        return sorted(x for x in legal if str(x).startswith('move:'))

    # ---- one boundary --------------------------------------------------------------------------------------------
    def observe(self, b):
        if self._finished:
            raise ValueError(f'{self.case}: observe after finish')
        if b.case != self.case:
            raise ValueError(f'boundary of case {b.case!r} given to the tracker of {self.case!r}')
        if self._source is None:
            self._source = b.source
        elif b.source != self._source:
            raise ValueError(f'{self.case}: source changed from {self._source!r} to {b.source!r}')
        if self._last_step is not None and b.step <= self._last_step:
            raise ValueError(f'{self.case}: steps must increase ({self._last_step} then {b.step})')
        self._last_step = b.step
        battle = b.battle if isinstance(b.battle, dict) else {}
        self._feed(battle.get('log'))
        rows = []
        for side in (0, 1):
            mon = _active(battle, side)
            if mon is None:
                continue                            # no live active: nothing is anchored on this side here
            physical = _physical(b, side, mon)
            rows += self._encore_rows(b, side, mon, physical)
            rows += self._forecast_rows(b, side, mon, physical)
        return rows

    def _encore_rows(self, b, side, mon, physical):
        rows = []
        count = self._encore[side]
        volatiles = mon.get('volatiles') or {}
        sim_encored = 'encore' in volatiles
        if sim_encored != (count is not None):
            rows.append(self._row(b, 'S-ENCORE.elapsed', side, side, physical, 'self_check', count, {},
                                  equal=self._eq_exact, status='fail',
                                  reason=f'{SELF_CHECK}: simulator encore volatile {sim_encored}, public count {count}'))
        if count is not None:
            self._ended[side] = False
            rows += self._elapsed_rows(b, side, physical, count, phase='running')
            rows += self._legal_rows(b, side, mon, physical, volatiles.get('encore') if sim_encored else None)
        elif self._ended[side]:
            self._ended[side] = False
            rows += self._elapsed_rows(b, side, physical, 0, phase='reset')
        else:
            rows += self._zero_check(b, side, physical)
        return rows

    def _elapsed_rows(self, b, side, physical, count, *, phase):
        rows = []
        present = count is not None and phase == 'running'
        for observer in (0, 1):
            rows.append(self._row(b, 'S-ENCORE.elapsed', observer, side, physical, 'carry', count,
                                  self._reader_values(b, observer, side, self._pick('encore_elapsed')),
                                  equal=self._eq_int, phase=phase))
            rows.append(self._row(b, 'S-ENCORE.elapsed', observer, side, physical, 'column', encore_column(count),
                                  self._reader_values(b, observer, side, self._pick('encore_col')),
                                  equal=self._eq_f32, phase=phase))
            rows.append(self._row(b, 'S-ENCORE.present', observer, side, physical, 'volatile:encore', present,
                                  self._reader_values(b, observer, side, self._pick_present),
                                  equal=self._eq_exact, phase=phase))
        return rows

    def _zero_check(self, b, side, physical):
        """No Encore runs on this side: every reader must show 0 / 0.0 / no volatile. Counted; mismatches are rows."""
        rows = []
        checks = (('S-ENCORE.elapsed', 'carry', 0, self._pick('encore_elapsed'), self._eq_int),
                  ('S-ENCORE.elapsed', 'column', 0.0, self._pick('encore_col'), self._eq_f32),
                  ('S-ENCORE.present', 'volatile:encore', False, self._pick_present, self._eq_exact))
        for observer in (0, 1):
            for anchor, key, expected, pick, equal in checks:
                got = self._reader_values(b, observer, side, pick)
                bad = False
                for reader in self.readers:
                    self._zero_checked += 1
                    self._zero_by_reader[reader][0] += 1
                    value = got[reader]
                    if isinstance(value, _Missing) or not equal(expected, value):
                        bad = True
                        self._zero_mismatches += 1
                        self._zero_by_reader[reader][1] += 1
                if bad:
                    rows.append(self._row(b, anchor, observer, side, physical, key, expected, got, equal=equal,
                                          phase='zero_check'))
        return rows

    def _legal_rows(self, b, side, mon, physical, encore_state):
        request = b.requests[side] if b.requests else None
        requested, _wait, forced, kind = sim_seat(request)
        if not requested or forced or kind != 'active':
            return []
        active = (request.get('active') or [None])[0] or {}
        moves = active.get('moves') or []
        expected = sorted({move_identity(m.get('id') or m.get('move')) for m in moves if not m.get('disabled')})
        rows = []
        encored = move_identity((encore_state or {}).get('move', '')) if isinstance(encore_state, dict) else None
        slot_ids = {move_identity(s.get('id', '')) for s in (mon.get('moveSlots') or ()) if isinstance(s, dict)}
        # A lock (a locked or charging move, recharge, Struggle) offers one entry without PP fields (sim/pokemon.ts
        # getMoves, getRequestData); Encore's restriction does not show through it.
        lock = len(moves) == 1 and ('pp' not in moves[0] or toid(moves[0].get('id') or '') in LOCK_MOVES)
        if encored and encored in slot_ids and not lock and expected != [encored]:
            rows.append(self._row(b, 'S-ENCORE.legal', side, side, physical, 'self_check', [encored], {},
                                  equal=self._eq_exact, status='fail',
                                  reason=f'{SELF_CHECK}: request enables {expected}, Encore holds {encored}'))
        got = {}
        for reader in self.readers:
            if reader == 'D':
                if not (b.dev_rows and b.dev_rows[side]):
                    got['D'] = _Missing('no training row for the seat')
                else:
                    got['D'] = sorted(x for x in b.dev_legal[side] if str(x).startswith('move:'))
            else:
                fact = self._active_fact(b, reader, side, side)
                got[reader] = fact if isinstance(fact, _Missing) else self._pick_legal_moves(fact)
        rows.append(self._row(b, 'S-ENCORE.legal', side, side, physical, 'request_moves', expected, got,
                              equal=self._eq_exact, lock=bool(lock)))
        return rows

    def _forecast_rows(self, b, side, mon, physical):
        if species_id(mon.get('baseSpecies')) != FORECAST_BASE:
            return []
        sim_forme = species_id(mon.get('species'))
        rows = []
        if mon.get('transformed'):
            for observer in (0, 1):
                for anchor, key in (('S-FORECAST.forme', 'PRIMARY'), ('S-FORECAST.types', 'column'),
                                    ('S-FORECAST.types', 'carry')):
                    rows.append(self._row(b, anchor, observer, side, physical, key, None, {}, equal=self._eq_exact,
                                          status='excluded', reason='transformed Castform: covered by the Transform '
                                          'witnesses', sim_forme=sim_forme))
            return rows
        types = _types(mon)
        for observer in (0, 1):
            rows.append(self._row(b, 'S-FORECAST.forme', observer, side, physical, 'PRIMARY', FORECAST_BASE,
                                  self._reader_values(b, observer, side, self._pick('species_forme')),
                                  equal=self._eq_exact, sim_forme=sim_forme))
            rows.append(self._row(b, 'S-FORECAST.types', observer, side, physical, 'column', types,
                                  self._reader_values(b, observer, side, self._pick('types')),
                                  equal=self._eq_exact, sim_forme=sim_forme))
            rows.append(self._row(b, 'S-FORECAST.types', observer, side, physical, 'carry', types,
                                  self._reader_values(b, observer, side, self._pick('carry_types')),
                                  equal=self._eq_exact, sim_forme=sim_forme))
        return rows

    # ---- end of case ---------------------------------------------------------------------------------------------
    def finish(self):
        """The case's one 'S-ENCORE.elapsed.zero_checked' row. Call once, after the case's last boundary."""
        if self._finished:
            raise ValueError(f'{self.case}: finish called twice')
        self._finished = True
        status = 'ok' if self._zero_mismatches == 0 else 'fail'
        row = dict(schema=SCHEMA_ANCHOR, source=self._source, case=self.case, step=self._last_step, fault=self.fault,
                   source_tree=self.source_tree, observer=None, side=None, physical=None,
                   anchor='S-ENCORE.elapsed.zero_checked', key='cells', expected=0, status=status,
                   reason='' if status == 'ok' else f'{self._zero_mismatches} cells differ from 0',
                   checked=self._zero_checked, mismatches=self._zero_mismatches,
                   by_reader={r: dict(checked=c, mismatches=m) for r, (c, m) in self._zero_by_reader.items()})
        for reader in READERS:
            row[reader] = None if reader not in self.readers else self._zero_by_reader[reader][1]
        return [row]
